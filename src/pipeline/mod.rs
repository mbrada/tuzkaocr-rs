//! Zpracování celé stránky – port `PageProcessor` z `tuzkaocr/pipeline.py`.
//!
//! [`PageProcessor::process`] provede detekci layoutu, vyřízne a narovná řádky, rozpozná je,
//! volitelně potlačí prosvítající text z rubu a výsledek složí do bloků s řádky a slovy
//! v souřadnicích původního obrázku. Orientace stránky a klasifikace rolí bloků zatím
//! port nemá (upstream je má ve výchozím nastavení vypnuté).

mod crop;
mod showthrough;

pub use crop::{
    LineCrop, TARGET_H, contrast_stats, contrast_stretch, extract_crop, pitch_calibrate, stretch_crop,
};
pub use showthrough::{filter_lines, ink_contrast};

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

use crate::ctc::{LineResult, WordSpan};
use crate::cv::Mat;
use crate::cv::color::{bgr_to_gray, gray_to_bgr};
use crate::cv::warp::{Matrix3, perspective_transform};
use crate::error::{Error, Result};
use crate::layout::{Domain, Layout, LayoutDetector};
use crate::numpy;
use crate::recognizer::{Recognizer, RecognizerOptions};

/// Krok výstupu rozpoznávacího modelu ve sloupcích výřezu (`_BACKBONE_STRIDE`).
pub const BACKBONE_STRIDE: usize = 2;

/// Znaky, které na konci slova značí rozdělení slova (`alto.HYPHEN_CHARS`).
pub const HYPHEN_CHARS: &str = "-\u{2010}\u{2011}\u{00ad}\u{00ac}=\u{2e17}";

/// Úprava kontrastu před rozpoznáváním (`TUZKAOCR_CONTRAST`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Contrast {
    /// Bez úprav (výchozí).
    #[default]
    Off,
    /// Roztažení jasu celé stránky (inkoust → 0, papír → 255) před layoutem i rozpoznáním.
    On,
    /// Jako `On`, ale jen pro stránky se světlým inkoustem (0,5. percentil nad `contrast_ink`).
    Auto,
    /// Roztažení jasu každého výřezu řádku zvlášť.
    Line,
}

/// Nastavení zpracování stránky (podmnožina upstream `Config`, která se týká pipeline).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PageOptions {
    /// Násobek výšky řádku při vyřezávání (`height_scale`, 0,1–10).
    pub height_scale: f64,
    /// Prodloužení výřezu na obou koncích jako podíl jeho výšky (`crop_endpoint_ext`).
    pub crop_endpoint_ext: f64,
    pub contrast: Contrast,
    /// Práh tmavosti inkoustu pro [`Contrast::Auto`] (`contrast_ink`).
    pub contrast_ink: f64,
    /// Potlačení prosvítajícího textu z rubu (`showthrough`).
    pub showthrough: bool,
}

impl Default for PageOptions {
    fn default() -> Self {
        Domain::Print.page_options()
    }
}

impl Domain {
    /// Nastavení pipeline jako `build_domain_config` upstreamu.
    pub fn page_options(self) -> PageOptions {
        PageOptions {
            height_scale: 1.0,
            crop_endpoint_ext: if self == Domain::Handwritten { 0.3 } else { 0.0 },
            contrast: Contrast::Off,
            contrast_ink: 120.0,
            showthrough: self == Domain::Print,
        }
    }
}

/// Obdélník v pixelech stránky.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct BBox {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Rozpoznané slovo.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Word {
    pub text: String,
    pub bbox: BBox,
    /// Průměrná jistota znaků (chybí, pokud model nevrátil jistotu pro každý znak).
    pub conf: Option<f64>,
    /// Jistota jednotlivých znaků.
    pub char_conf: Vec<f32>,
    /// U slova končícího spojovníkem obdélníky kmene a spojovníku (pro ALTO `HYP`).
    pub hyphen: Option<(BBox, BBox)>,
}

/// Rozpoznaný řádek.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Line {
    pub text: String,
    pub bbox: BBox,
    /// Průměrná jistota znaků řádku.
    pub conf: f64,
    pub words: Vec<Word>,
    /// Čtyřúhelník výřezu ve stránce (levý horní, pravý horní, pravý dolní, levý dolní).
    pub polygon: Vec<(f64, f64)>,
    /// Účaří v pixelech stránky.
    pub baseline: Vec<(f64, f64)>,
}

/// Blok textu (region layoutu, ve kterém se něco přečetlo).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Block {
    pub lines: Vec<Line>,
    /// Konvexní obal regionu v pixelech stránky.
    pub polygon: Option<Vec<(i32, i32)>>,
}

/// Předzpracování, které pipeline provedla (pro metadata výstupu).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Preprocessing {
    /// Jas stránky roztažen z rozsahu `low` (inkoust) – `median` (papír) na 0–255.
    PageContrast { low: f64, median: f64 },
    /// Jas každého výřezu řádku roztažen zvlášť.
    LineContrast,
}

/// Výsledek zpracování stránky.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Page {
    pub width: usize,
    pub height: usize,
    /// Bloky v pořadí čtení.
    pub blocks: Vec<Block>,
    /// Průměrná jistota neprázdných řádků.
    pub mean_conf: f64,
    /// Měřítko map detektoru vůči stránce.
    pub img_scale: f64,
    pub preprocessing: Option<Preprocessing>,
}

impl Page {
    /// Prostý text: řádky bloku pod sebou, bloky oddělené prázdným řádkem (`_blocks_to_text`).
    pub fn text(&self) -> String {
        let mut parts: Vec<&str> = Vec::new();
        for block in &self.blocks {
            parts.extend(block.lines.iter().map(|l| l.text.as_str()));
            parts.push("");
        }
        let joined = parts.join("\n");
        format!("{}\n", joined.trim_end())
    }

    /// Počet řádků ve všech blocích.
    pub fn line_count(&self) -> usize {
        self.blocks.iter().map(|b| b.lines.len()).sum()
    }
}

/// Výřezy řádků stránky v pořadí regionů a řádků (vynechané řádky chybí).
#[derive(Clone, Debug, Default)]
pub struct CroppedLines {
    /// Výřezy předané rozpoznávači.
    pub crops: Vec<LineCrop>,
    /// U [`Contrast::Line`] výřez před roztažením kontrastu (na měření prosvítání).
    pub inks: Vec<Option<Mat<u8>>>,
    /// Index regionu layoutu každého výřezu.
    pub regions: Vec<usize>,
    /// Účaří každého výřezu v pixelech stránky.
    pub baselines: Vec<Vec<(f64, f64)>>,
}

impl CroppedLines {
    pub fn len(&self) -> usize {
        self.crops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.crops.is_empty()
    }
}

/// Mezivýsledky rozpoznávání (pro ladění a testy shody s upstreamem).
#[derive(Clone, Debug)]
pub struct Recognition {
    pub layout: Layout,
    pub lines: CroppedLines,
    /// Přečtení před potlačením prosvítání.
    pub raw_results: Vec<LineResult>,
    /// Konečná přečtení (po potlačení prosvítání, je-li zapnuté).
    pub results: Vec<LineResult>,
    pub mean_conf: f64,
}

/// Výřezy všech řádků layoutu (část `_recognize_pass` před rozpoznáním).
/// `img` je stránka BGR, ze které se layout počítal.
pub fn crop_lines(img: &Mat<u8>, layout: &Layout, opts: &PageOptions) -> CroppedLines {
    let hs = opts.height_scale;
    let scale = layout.img_scale;
    let mut out = CroppedLines::default();
    for (ri, region) in layout.regions.iter().enumerate() {
        let heights = pitch_calibrate(&region.lines);
        for (line, &(asc, desc)) in region.lines.iter().zip(&heights) {
            let Some(mut crop) = extract_crop(img, &line.baseline, asc * hs, desc * hs, scale, opts.crop_endpoint_ext)
            else {
                continue;
            };
            if line.large {
                crop = stretch_crop(&crop);
            }
            let mut ink = None;
            if opts.contrast == Contrast::Line {
                let (low, median) = contrast_stats(&crop.gray, false);
                let stretched = contrast_stretch(&crop.gray, low, median);
                ink = Some(std::mem::replace(&mut crop.gray, stretched));
            }
            out.crops.push(crop);
            out.inks.push(ink);
            out.regions.push(ri);
            out.baselines.push(line.baseline.iter().map(|p| (p.x * scale, p.y * scale)).collect());
        }
    }
    out
}

/// Průměrná jistota řádků s neprázdným textem.
pub fn mean_confidence(results: &[LineResult]) -> f64 {
    let confs: Vec<f64> = results.iter().filter(|r| !r.text.trim().is_empty()).map(|r| r.confidence).collect();
    if confs.is_empty() { 0.0 } else { numpy::mean(&confs) }
}

/// Stránka připravená pro layout: BGR, případně s roztaženým kontrastem.
#[derive(Clone, Debug)]
pub struct PreparedPage<'a> {
    pub image: Cow<'a, Mat<u8>>,
    /// Jas inkoustu a papíru (`low`, `median`), pokud se kontrast stránky upravoval.
    pub contrast: Option<(f64, f64)>,
}

/// Převod na BGR a kontrast celé stránky (`contrast` on/auto) jako v `PageProcessor._run`.
/// Při úpravě kontrastu přijde stránka o barvu (šedotónová zopakovaná do tří kanálů).
pub fn prepare_page<'a>(img: &'a Mat<u8>, opts: &PageOptions) -> Result<PreparedPage<'a>> {
    if img.width == 0 || img.height == 0 {
        return Err(Error::InvalidInput("prázdný obrázek".into()));
    }
    let image: Cow<'a, Mat<u8>> = match img.channels {
        3 => Cow::Borrowed(img),
        1 => Cow::Owned(gray_to_bgr(img)),
        n => {
            return Err(Error::InvalidInput(format!(
                "stránka musí být BGR (3 kanály) nebo šedotónová, má {n} kanálů"
            )));
        }
    };
    if !matches!(opts.contrast, Contrast::On | Contrast::Auto) {
        return Ok(PreparedPage { image, contrast: None });
    }
    let gray = bgr_to_gray(&image);
    let (low, median) = contrast_stats(&gray, true);
    if opts.contrast == Contrast::Auto && low <= opts.contrast_ink {
        return Ok(PreparedPage { image, contrast: None });
    }
    let stretched = gray_to_bgr(&contrast_stretch(&gray, low, median));
    Ok(PreparedPage { image: Cow::Owned(stretched), contrast: Some((low, median)) })
}

/// Engine pro zpracování stránek: detektor layoutu + rozpoznávač řádků.
pub struct PageProcessor {
    detector: LayoutDetector,
    recognizer: Recognizer,
    options: PageOptions,
}

impl PageProcessor {
    pub fn new(detector: LayoutDetector, recognizer: Recognizer, options: PageOptions) -> Self {
        Self { detector, recognizer, options }
    }

    /// Načte modely vestavěné domény z adresáře (`dec-B-*.onnx`, `rec-*.onnx`, `vocab.json`)
    /// s výchozím počtem vláken.
    pub fn for_domain(models_dir: impl AsRef<Path>, domain: Domain) -> Result<Self> {
        Self::for_domain_with(models_dir, domain, &RecognizerOptions::default())
    }

    /// Jako [`for_domain`](Self::for_domain); vlákna a arena alokátor z `rec_opts` platí
    /// i pro detektor layoutu.
    pub fn for_domain_with(models_dir: impl AsRef<Path>, domain: Domain, rec_opts: &RecognizerOptions) -> Result<Self> {
        let dir = models_dir.as_ref();
        let mut layout_opts = domain.layout_options();
        layout_opts.threads = rec_opts.threads;
        layout_opts.cpu_mem_arena = rec_opts.cpu_mem_arena;
        let detector = LayoutDetector::from_file(dir.join(domain.layout_model()), &layout_opts)?;
        let recognizer = Recognizer::from_files(dir.join(domain.ocr_model()), dir.join("vocab.json"), rec_opts)?;
        Ok(Self::new(detector, recognizer, domain.page_options()))
    }

    pub fn detector(&self) -> &LayoutDetector {
        &self.detector
    }

    pub fn recognizer(&self) -> &Recognizer {
        &self.recognizer
    }

    pub fn options(&self) -> &PageOptions {
        &self.options
    }

    pub fn options_mut(&mut self) -> &mut PageOptions {
        &mut self.options
    }

    /// Zpracuje stránku v pořadí BGR (3 kanály, jako `cv2.imdecode`) nebo šedotónovou.
    pub fn process(&self, img: &Mat<u8>) -> Result<Page> {
        let prepared = prepare_page(img, &self.options)?;
        let rec = self.recognize(&prepared.image)?;
        let preprocessing = match prepared.contrast {
            Some((low, median)) if median - low > 8.0 => Some(Preprocessing::PageContrast { low, median }),
            _ if self.options.contrast == Contrast::Line && !rec.lines.is_empty() => Some(Preprocessing::LineContrast),
            _ => None,
        };
        let blocks = assemble_blocks(&rec.layout, &rec.lines, &rec.results);
        Ok(Page {
            width: img.width,
            height: img.height,
            blocks,
            mean_conf: rec.mean_conf,
            img_scale: rec.layout.img_scale,
            preprocessing,
        })
    }

    /// Zpracuje obrázek z crate `image`.
    pub fn process_image(&self, img: &image::DynamicImage) -> Result<Page> {
        self.process(&crate::cv::color::bgr_from_image(img))
    }

    /// Layout, výřezy a rozpoznání řádků (`_layout_pass`, `_recognize_pass` a
    /// `_filter_showthrough`) nad stránkou BGR.
    pub fn recognize(&self, img: &Mat<u8>) -> Result<Recognition> {
        let layout = self.detector.detect(img)?;
        let lines = crop_lines(img, &layout, &self.options);
        let grays: Vec<Mat<u8>> = lines.crops.iter().map(|c| c.gray.clone()).collect();
        let raw_results = if grays.is_empty() { Vec::new() } else { self.recognizer.run_lines_mat(&grays)? };
        let results = if self.options.showthrough && !grays.is_empty() {
            let measure: Vec<&Mat<u8>> =
                lines.inks.iter().zip(&grays).map(|(ink, g)| ink.as_ref().unwrap_or(g)).collect();
            filter_lines(&self.recognizer, &grays, &measure, &raw_results, BACKBONE_STRIDE)?
        } else {
            raw_results.clone()
        };
        let mean_conf = mean_confidence(&results);
        Ok(Recognition { layout, lines, raw_results, results, mean_conf })
    }
}

/// `_assemble_blocks`: řádky s neprázdným textem seskupené po regionech, souřadnice
/// řádků a slov přepočtené z výřezů do stránky.
pub fn assemble_blocks(layout: &Layout, lines: &CroppedLines, results: &[LineResult]) -> Vec<Block> {
    let mut by_region: BTreeMap<usize, Vec<Line>> = BTreeMap::new();
    for (i, r) in results.iter().enumerate() {
        if r.text.trim().is_empty() {
            continue;
        }
        let crop = &lines.crops[i];
        let crop_w = crop.gray.width as i64;
        let m = &crop.m;
        let h = TARGET_H as i64;
        let bbox = bbox_from_quad(0, 0, crop_w, h, m);
        let cw = crop_w as f64;
        let polygon = perspective_transform(&[(0.0, 0.0), (cw, 0.0), (cw, h as f64), (0.0, h as f64)], m);
        let words = r.words.iter().map(|span| word(span, crop_w, m)).collect();
        by_region.entry(lines.regions[i]).or_default().push(Line {
            text: r.text.clone(),
            bbox,
            conf: r.confidence,
            words,
            polygon,
            baseline: lines.baselines[i].clone(),
        });
    }
    let scale = layout.img_scale;
    by_region
        .into_iter()
        .map(|(ri, lines)| {
            let polygon = layout
                .regions
                .get(ri)
                .map(|r| &r.polygon)
                .filter(|p| !p.is_empty())
                .map(|p| {
                    p.iter()
                        .map(|q| (numpy::py_round(q.x * scale) as i32, numpy::py_round(q.y * scale) as i32))
                        .collect()
                });
            Block { lines, polygon }
        })
        .collect()
}

fn word(span: &WordSpan, crop_w: i64, m: &Matrix3) -> Word {
    let stride = BACKBONE_STRIDE as i64;
    let h = TARGET_H as i64;
    let x1 = span.t_start as i64 * stride;
    let x2 = ((span.t_end as i64 + 1) * stride).min(crop_w);
    let bbox = bbox_from_quad(x1, 0, x2, h, m);
    let n_chars = span.text.chars().count();
    let conf = (!span.char_conf.is_empty() && span.char_conf.len() == n_chars)
        .then(|| numpy::mean_f64(span.char_conf.iter().map(|&c| f64::from(c))));
    let char_conf = if conf.is_some() { span.char_conf.clone() } else { Vec::new() };
    let hyphen = (n_chars > 1
        && span.text.chars().last().is_some_and(|c| HYPHEN_CHARS.contains(c))
        && span.char_ts.len() == n_chars)
        .then(|| {
            let x0 = x1;
            let last = *span.char_ts.last().expect("neprázdné char_ts") as i64;
            let xh = (last * stride).min(crop_w);
            let xh = xh.max(x0 + 1).min((x0 + 1).max(x2 - 1));
            (bbox_from_quad(x0, 0, xh, h, m), bbox_from_quad(xh, 0, (xh + 1).max(x2), h, m))
        });
    Word { text: span.text.clone(), bbox, conf, char_conf, hyphen }
}

/// `_bbox_from_quad`: obdélník výřezu `(x1, y1)–(x2, y2)` převedený do stránky a obalený
/// celočíselným obdélníkem.
fn bbox_from_quad(x1: i64, y1: i64, x2: i64, y2: i64, m: &Matrix3) -> BBox {
    let (x1, y1, x2, y2) = (x1 as f64, y1 as f64, x2 as f64, y2 as f64);
    let pts = perspective_transform(&[(x1, y1), (x2, y1), (x2, y2), (x1, y2)], m);
    let min_x = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_x = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let max_y = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let (x0, y0) = (min_x.floor() as i32, min_y.floor() as i32);
    let (x1, y1) = (max_x.ceil() as i32, max_y.ceil() as i32);
    BBox { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}
