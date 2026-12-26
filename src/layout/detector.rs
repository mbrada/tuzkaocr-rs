//! Detektor layoutu – port `tuzkaocr/layout/detector.py`.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;

use super::large_text::apply_large_text;
use super::postprocess::{CH_ASC, CH_BASE, CH_DESC, maps_to_regions};
use super::textsize::estimate_line_height;
use super::{Point, Region};
use crate::cv::{self, Mat};
use crate::error::{Error, Result};
use crate::numpy;
use crate::runtime::{build_session, shared_environment};

const DOWNSAMPLE: usize = 3;
const MAX_ORIGINAL_WIDTH: usize = 1500;
const MAX_SIDE: usize = 1536;
const WIDE_ASPECT: f64 = 1.2;
const GUTTER_RATIO: f64 = 0.25;
const MIN_SCALED_WIDTH: f64 = 300.0;
const MAX_SCALED_PIXELS: f64 = 6.0e6;
const MIN_BASELINE_PIXELS: usize = 50;
const TEXT_HEIGHT_GAIN: f64 = 1.07;
const TEXT_HEIGHT_MIN_CONF: f64 = 0.3;
const TEXT_HEIGHT_MIN_WIDTH_FRAC: f64 = 0.006;
const TEXT_HEIGHT_RECHECK: f64 = 5.0 / 3.0;

/// Způsob řazení regionů.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReadingOrder {
    /// Pásy podle y, uvnitř podle x (`reading_order="basic"`).
    Basic,
    /// Sloupce, linky a osiřelé řádky (`reading_order="columns"`, výchozí pro tisk).
    Columns,
}

/// Nastavení detektoru; výchozí hodnoty odpovídají doméně tisk.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutOptions {
    pub threads: usize,
    pub cpu_mem_arena: bool,
    /// Pořadí řádků uvnitř regionu po sloupcích (rukopisy).
    pub column_split: bool,
    pub reading_order: ReadingOrder,
    /// Druhý průchod pro velký text (titulky).
    pub large_text: bool,
    /// Cílová výška řádku v mapách pro adaptivní zmenšení stránky (`layout_line_height`);
    /// `None` nebo 0 = pevné zmenšení 3×, jinak 4–64.
    pub line_height: Option<f64>,
}

impl LayoutOptions {
    /// Kontrola rozsahů jako `Config.__post_init__` upstreamu.
    pub fn validate(&self) -> Result<()> {
        match self.line_height {
            Some(v) if v != 0.0 && !(4.0..=64.0).contains(&v) => {
                Err(Error::InvalidInput("layout_line_height musí být 0 nebo v rozsahu 4–64".into()))
            }
            _ => Ok(()),
        }
    }
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Domain::Print.layout_options()
    }
}

/// Vestavěné domény upstreamu a jejich nastavení layoutu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Print,
    Kramarky,
    Handwritten,
}

impl Domain {
    /// Soubor modelu layoutu.
    pub fn layout_model(self) -> &'static str {
        match self {
            Domain::Print => "dec-B-v2.onnx",
            Domain::Kramarky => "dec-B-v1k.onnx",
            Domain::Handwritten => "dec-B-v2h.onnx",
        }
    }

    /// Soubor modelu rozpoznávání řádků.
    pub fn ocr_model(self) -> &'static str {
        match self {
            Domain::Print => "rec-E-v7.onnx",
            Domain::Kramarky => "rec-E-v4k7.onnx",
            Domain::Handwritten => "rec-I-v2.onnx",
        }
    }

    /// Nastavení layoutu jako `build_domain_config` (mimo tisk bez adaptivního zmenšení,
    /// velkého textu a řazení po sloupcích).
    pub fn layout_options(self) -> LayoutOptions {
        let print = self == Domain::Print;
        LayoutOptions {
            threads: 4,
            cpu_mem_arena: true,
            column_split: self == Domain::Handwritten,
            reading_order: if print { ReadingOrder::Columns } else { ReadingOrder::Basic },
            large_text: print,
            line_height: print.then_some(12.0),
        }
    }
}

/// Výsledek detekce: regiony v pořadí čtení a měřítko map vůči původnímu obrázku.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub regions: Vec<Region>,
    /// Souřadnice v `regions` × `img_scale` = pixely původního obrázku.
    pub img_scale: f64,
}

/// Mapy detektoru (`H×W×5`), měřítko a šedotónová verze vstupu ve stejném rozlišení.
pub(crate) type Maps = (Mat<f32>, f64, Mat<u8>);

/// Detektor layoutu nad modelem `dec-B`.
pub struct LayoutDetector {
    session: Mutex<Session>,
    input: String,
    needs_sigmoid: bool,
    opts: LayoutOptions,
    model_path: PathBuf,
}

impl LayoutDetector {
    /// Načte model se sdíleným prostředím ONNX Runtime.
    pub fn from_file(model_path: impl AsRef<Path>, opts: &LayoutOptions) -> Result<Self> {
        Self::new_in(&shared_environment()?, model_path, opts)
    }

    /// Načte model v zadaném prostředí ONNX Runtime.
    pub fn new_in(env: &Environment, model_path: impl AsRef<Path>, opts: &LayoutOptions) -> Result<Self> {
        let path = model_path.as_ref();
        let session = build_session(env, path, opts.threads, opts.cpu_mem_arena)?;
        let input = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| Error::Model { path: path.to_path_buf(), reason: "model nemá vstup".into() })?;
        let mut det = Self {
            session: Mutex::new(session),
            input,
            needs_sigmoid: false,
            opts: opts.clone(),
            model_path: path.to_path_buf(),
        };
        det.needs_sigmoid = det.probe_sigmoid()?;
        Ok(det)
    }

    pub fn options(&self) -> &LayoutOptions {
        &self.opts
    }

    /// Volby jdou měnit mezi stránkami bez nového načtení modelu. `threads` a `cpu_mem_arena`
    /// se používají jen při načtení, jejich pozdější změna nic neudělá.
    pub fn options_mut(&mut self) -> &mut LayoutOptions {
        &mut self.opts
    }

    /// Soubor modelu, ze kterého se detektor načetl.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    fn probe_sigmoid(&self) -> Result<bool> {
        let dummy = vec![0f32; 3 * 64 * 64];
        let (out, _, _) = self.run_raw(&dummy, 64, 64)?;
        let ch = &out[2 * 64 * 64..5 * 64 * 64];
        let min = ch.iter().copied().fold(f32::INFINITY, f32::min);
        let max = ch.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        Ok(min < -0.001 || max > 1.001)
    }

    /// Spustí model na tenzoru `[1, 3, h, w]` a vrátí výstup `[1, C, h, w]`.
    fn run_raw(&self, tensor: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, usize, usize)> {
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let input = TensorRef::from_array_view(([1usize, 3, h, w], tensor))?;
        let outputs = session.run(ort::inputs![self.input.as_str() => input])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        if shape.len() != 4 || shape[0] != 1 || shape[2] as usize != h || shape[3] as usize != w {
            return Err(Error::InvalidInput(format!("neočekávaný tvar map {shape:?}")));
        }
        Ok((data.to_vec(), shape[1] as usize, h))
    }

    /// Mapy pro obraz v rozlišení, ve kterém ho dostal model (`img_ds`).
    fn run_maps(&self, img: &Mat<u8>) -> Result<Mat<f32>> {
        let (hd, wd) = (img.height, img.width);
        let hp = hd + (32 - hd % 32) % 32;
        let wp = wd + (32 - wd % 32) % 32;
        let plane = hp * wp;
        let mut tensor = vec![0f32; 3 * plane];
        for y in 0..hp {
            let row = img.row(y.min(hd - 1));
            for x in 0..wp {
                let px = &row[x.min(wd - 1) * 3..x.min(wd - 1) * 3 + 3];
                for c in 0..3 {
                    tensor[c * plane + y * wp + x] = f32::from(px[c]) / 255.0;
                }
            }
        }
        let (out, channels, _) = self.run_raw(&tensor, hp, wp)?;
        if channels < 5 {
            return Err(Error::InvalidInput(format!("model vrací {channels} map, čekám 5")));
        }
        let mut maps = Mat::new(wd, hd, 5);
        for y in 0..hd {
            for x in 0..wd {
                for c in 0..5 {
                    let mut v = out[c * plane + y * wp + x];
                    if self.needs_sigmoid && (2..5).contains(&c) {
                        v = 1.0 / (numpy::exp_f32(-v) + 1.0);
                    }
                    maps.data[(y * wd + x) * 5 + c] = v;
                }
            }
        }
        Ok(maps)
    }

    /// `get_maps`: pevné zmenšení (`downsample`, výchozí 3).
    pub(crate) fn maps(&self, img: &Mat<u8>, downsample: Option<usize>) -> Result<Maps> {
        let orig_h = img.height;
        let mut src = img.clone();
        if src.width > MAX_ORIGINAL_WIDTH {
            let pre = MAX_ORIGINAL_WIDTH as f64 / src.width as f64;
            let h = ((src.height as f64 * pre) as usize).max(1);
            src = cv::resize::resize(&src, MAX_ORIGINAL_WIDTH, h, cv::resize::Interpolation::Area);
        }
        let ds = downsample.filter(|&d| d > 0).unwrap_or(DOWNSAMPLE);
        let mut ds_img = cv::resize::resize(
            &src,
            (src.width / ds).max(1),
            (src.height / ds).max(1),
            cv::resize::Interpolation::Area,
        );
        if ds_img.width.max(ds_img.height) > MAX_SIDE {
            let scale = MAX_SIDE as f64 / ds_img.width.max(ds_img.height) as f64;
            let w = ((ds_img.width as f64 * scale) as usize).max(1);
            let h = ((ds_img.height as f64 * scale) as usize).max(1);
            ds_img = cv::resize::resize(&ds_img, w, h, cv::resize::Interpolation::Area);
        }
        let img_scale = orig_h as f64 / ds_img.height as f64;
        let maps = self.run_maps(&ds_img)?;
        Ok((maps, img_scale, cv::color::bgr_to_gray(&ds_img)))
    }

    /// `get_maps_at_width`: zmenšení na zadanou šířku.
    pub(crate) fn maps_at_width(&self, img: &Mat<u8>, width: usize) -> Result<Maps> {
        let (ow, oh) = (img.width, img.height);
        let height = (numpy::py_round((oh * width) as f64 / ow as f64)).max(1) as usize;
        let resized = if (width, height) == (ow, oh) {
            img.clone()
        } else {
            cv::resize::resize(img, width, height, cv::resize::Interpolation::Area)
        };
        let maps = self.run_maps(&resized)?;
        Ok((maps, oh as f64 / height as f64, cv::color::bgr_to_gray(&resized)))
    }

    /// `text_line_height`: výška řádku v pixelech původního obrázku.
    fn text_line_height(&self, img: &Mat<u8>) -> Result<Option<f64>> {
        let (est, conf) = estimate_line_height(&cv::color::bgr_to_gray(img));
        let min_height = TEXT_HEIGHT_MIN_WIDTH_FRAC * img.width as f64;
        if est.is_finite() && est >= min_height && conf >= TEXT_HEIGHT_MIN_CONF {
            return Ok(Some(est * TEXT_HEIGHT_GAIN));
        }
        let (maps, img_scale, _) = self.maps(img, Some(1))?;
        Ok(median_line_height(&maps).map(|h| h * img_scale))
    }

    /// Detekce layoutu stránky v pořadí BGR (`Mat` se 3 kanály, jako `cv2.imread`).
    pub fn detect(&self, img: &Mat<u8>) -> Result<Layout> {
        self.detect_with(img, None)
    }

    /// Detekce s pevným zmenšením (`downsample`); vypíná adaptivní zmenšení i velký text.
    pub fn detect_with(&self, img: &Mat<u8>, downsample: Option<usize>) -> Result<Layout> {
        self.opts.validate()?;
        if img.channels != 3 {
            return Err(Error::InvalidInput(format!("detektor čeká obraz BGR se 3 kanály, má {}", img.channels)));
        }
        if img.width == 0 || img.height == 0 {
            return Err(Error::InvalidInput("prázdný obrázek".into()));
        }
        let (ow, oh) = (img.width, img.height);
        if ow as f64 > oh as f64 * WIDE_ASPECT && has_central_gutter(img) {
            return self.detect_split(img, downsample);
        }
        let mut found: Option<Maps> = None;
        if let (Some(line_height), None) = (self.opts.line_height.filter(|&v| v != 0.0), downsample)
            && let Some(page_lh) = self.text_line_height(img)?.filter(|&v| v != 0.0)
        {
            let width = scaled_width(ow, oh, page_lh, line_height);
            let mut m = self.maps_at_width(img, width)?;
            if let Some(seen) = median_line_height(&m.0)
                && seen > TEXT_HEIGHT_RECHECK * line_height
            {
                let width = scaled_width(ow, oh, seen * m.1, line_height);
                m = self.maps_at_width(img, width)?;
            }
            found = Some(m);
        }
        let (maps, img_scale, gray) = match found {
            Some(m) => m,
            None => self.maps(img, downsample)?,
        };
        let columns = self.opts.reading_order == ReadingOrder::Columns;
        let mut regions = maps_to_regions(&maps, Some(&gray), self.opts.column_split, columns);
        if self.opts.large_text && downsample.is_none() {
            regions = apply_large_text(self, img, regions, &maps, &gray, img_scale, columns)?;
        }
        Ok(Layout { regions, img_scale })
    }

    /// `_detect_split`: dvojstrana se hřbetem uprostřed se zpracuje po polovinách.
    fn detect_split(&self, img: &Mat<u8>, downsample: Option<usize>) -> Result<Layout> {
        let (w, h) = (img.width, img.height);
        let mid = w / 2;
        let ds = downsample.filter(|&d| d > 0).unwrap_or(DOWNSAMPLE);
        let columns = self.opts.reading_order == ReadingOrder::Columns;

        let (lmaps, _, lgray) = self.maps(&img.crop(0, 0, mid, h), downsample)?;
        let mut left = maps_to_regions(&lmaps, Some(&lgray), self.opts.column_split, columns);
        let (rmaps, _, rgray) = self.maps(&img.crop(mid, 0, w - mid, h), downsample)?;
        let mut right = maps_to_regions(&rmaps, Some(&rgray), self.opts.column_split, columns);

        let wide = w > MAX_ORIGINAL_WIDTH;
        let pre = if wide { MAX_ORIGINAL_WIDTH as f64 / w as f64 } else { 1.0 };
        let fw = if wide { (w as f64 * pre) as usize } else { w };
        let fh = ((h as f64 * pre) as usize).max(1);
        let mut fwd = (fw / ds).max(1);
        let mut fhd = (fh / ds).max(1);
        if fhd.max(fwd) > MAX_SIDE {
            let s = MAX_SIDE as f64 / fhd.max(fwd) as f64;
            fhd = ((fhd as f64 * s) as usize).max(1);
            fwd = ((fwd as f64 * s) as usize).max(1);
        }
        let img_scale = h as f64 / fhd as f64;
        let half = fwd as f64 / 2.0;
        let sx_l = half / lmaps.width as f64;
        let sy_l = fhd as f64 / lmaps.height as f64;
        let sx_r = half / rmaps.width as f64;
        let sy_r = fhd as f64 / rmaps.height as f64;
        for r in &mut left {
            transform(r, sx_l, sy_l, 0.0);
        }
        for r in &mut right {
            transform(r, sx_r, sy_r, half);
        }
        left.extend(right);
        Ok(Layout { regions: left, img_scale })
    }
}

fn transform(region: &mut Region, sx: f64, sy: f64, x_off: f64) {
    let t = |p: &mut Point| {
        p.x = p.x * sx + x_off;
        p.y *= sy;
    };
    region.polygon.iter_mut().for_each(t);
    for ln in &mut region.lines {
        ln.baseline.iter_mut().for_each(t);
        ln.polygon.iter_mut().for_each(t);
        ln.heights = (ln.heights.0 * sy, ln.heights.1 * sy);
    }
}

/// `_median_line_height`: medián výšky (asc + desc) na pixelech účaří.
fn median_line_height(maps: &Mat<f32>) -> Option<f64> {
    let mut hs: Vec<f32> = maps
        .data
        .chunks_exact(maps.channels)
        .filter(|px| px[CH_BASE] > 0.5)
        .map(|px| px[CH_ASC] + px[CH_DESC])
        .collect();
    if hs.len() <= MIN_BASELINE_PIXELS {
        return None;
    }
    Some(f64::from(numpy::median(&mut hs)))
}

/// `_scaled_width`: šířka, při které bude řádek vysoký `target` pixelů.
fn scaled_width(w: usize, h: usize, line_height: f64, target: f64) -> usize {
    let (wf, hf) = (w as f64, h as f64);
    let mut width = wf * target / line_height;
    width = width.min((MAX_SCALED_PIXELS * wf / hf).powf(0.5));
    width = width.min(wf).max(MIN_SCALED_WIDTH.min(wf));
    (numpy::py_round(width)).max(1) as usize
}

/// `_has_central_gutter`: prázdný svislý pruh uprostřed široké stránky.
fn has_central_gutter(img: &Mat<u8>) -> bool {
    let g = cv::color::bgr_to_gray(img);
    let (w, h) = (g.width, g.height);
    if w < 10 {
        return false;
    }
    let mut counts = vec![0usize; w];
    for y in 0..h {
        for (c, &v) in counts.iter_mut().zip(g.row(y)) {
            if v < 128 {
                *c += 1;
            }
        }
    }
    let ink: Vec<f64> = counts.iter().map(|&c| c as f64 / h as f64).collect();
    let k = 3usize.max(w / 200);
    let ker = vec![1.0 / k as f64; k];
    let ink = numpy::convolve_same(&ink, &ker);
    let (a, b) = ((0.05 * w as f64) as usize, (0.95 * w as f64) as usize);
    let med = numpy::median(&mut ink[a..b].to_vec()) + 1e-6;
    let (c0, c1) = ((0.42 * w as f64) as usize, (0.58 * w as f64) as usize);
    let min = ink[c0..c1].iter().copied().fold(f64::INFINITY, f64::min);
    min < GUTTER_RATIO * med
}
