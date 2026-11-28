//! Klasifikátor rolí řádků – port `tuzkaocr/layout/role.py` (model `role-H5`).
//!
//! Každý řádek dostane roli (běžný text, nadpis, živé záhlaví, zápatí, číslo stránky) podle
//! výřezu 256 × 32 px a 21 příznaků z textu, polohy na stránce a sousedních řádků. Role se
//! promítnou do výstupu ALTO (`StructureTag`, okraje stránky) a PAGE XML (typ regionu).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;

use crate::cv::Mat;
use crate::cv::color::bgr_to_gray;
use crate::cv::resize::{Interpolation, resize};
use crate::error::{Error, Result};
use crate::numpy;
use crate::pipeline::{Block, Role};
use crate::py;
use crate::runtime::{build_session, shared_environment};

/// Výchozí soubor modelu (`TUZKAOCR_ROLE_MODEL`).
pub const ROLE_MODEL: &str = "role-H5.onnx";
/// Výška a šířka výřezu řádku pro model.
pub const CROP_H: usize = 32;
pub const CROP_W: usize = 256;
/// Počet příznaků řádku.
pub const N_FEATURES: usize = 21;
/// Pořadí tříd modelu.
pub const CLASSES: [Role; 5] = [Role::Body, Role::Heading, Role::Header, Role::Footer, Role::PageNumber];

/// Minimální pravděpodobnost role jiné než běžný text (`TAU`); pod ní zůstane běžný text.
pub fn threshold(role: Role) -> f32 {
    match role {
        Role::Body => 0.0,
        Role::PageNumber => 0.5,
        _ => 0.6,
    }
}

/// `_NUM_RX` (`^[\dIVXLCDM.\-–—\s]+$` s `re.I`): číslo stránky arabskými nebo římskými číslicemi.
fn is_number_like(t: &str) -> bool {
    !t.is_empty()
        && t.chars().all(|c| {
            py::is_decimal(c) || py::is_space(c) || "IVXLCDMivxlcdm.-\u{2013}\u{2014}\u{130}\u{131}".contains(c)
        })
}

/// `_text_features`: délka, počet slov, podíl číslic a velkých písmen, číslo, koncová interpunkce.
pub fn text_features(text: &str) -> [f64; 6] {
    let t = py::strip(text);
    let n = t.chars().count();
    let w = py::split(t).count();
    let alpha: Vec<char> = t.chars().filter(|&c| py::is_alpha(c)).collect();
    let dig = t.chars().filter(|&c| py::is_digit(c)).count();
    let up = alpha.iter().filter(|&&c| py::is_upper(c)).count();
    let last_punct = t.chars().last().is_some_and(|c| ".:!?".contains(c));
    [
        n.min(80) as f64 / 80.0,
        w.min(20) as f64 / 20.0,
        dig as f64 / n.max(1) as f64,
        up as f64 / alpha.len().max(1) as f64,
        if is_number_like(t) { 1.0 } else { 0.0 },
        if last_punct { 1.0 } else { 0.0 },
    ]
}

/// Vstupy modelu pro řádky stránky.
#[derive(Clone, Debug, Default)]
pub struct RoleInputs {
    /// Výřezy 256 × 32 px (šedotónové).
    pub crops: Vec<Mat<u8>>,
    /// Příznaky řádků ve float32.
    pub features: Vec<[f32; N_FEATURES]>,
    /// (blok, řádek) každého výřezu.
    pub refs: Vec<(usize, usize)>,
    /// Řádky, jejichž výřez je prázdný (dostanou roli běžného textu).
    pub empty: Vec<(usize, usize)>,
}

/// Rozsah řezu `a[start:end]` v Pythonu pro `start >= 0`.
fn py_slice(start: i64, end: i64, len: usize) -> (usize, usize) {
    let len = len as i64;
    let end = if end < 0 { (end + len).max(0) } else { end.min(len) };
    let start = start.min(len);
    (start as usize, end.max(start) as usize)
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    lo.max(hi.min(v))
}

/// Výřezy a příznaky řádků (první část `classify_blocks`). `page` je vzpřímená stránka
/// (BGR nebo šedotónová), ve které jsou souřadnice řádků.
pub fn role_inputs(blocks: &[Block], page: &Mat<u8>) -> RoleInputs {
    let gray = if page.channels == 3 { bgr_to_gray(page) } else { page.clone() };
    let (pw, ph) = (gray.width as f64, gray.height as f64);
    let mut out = RoleInputs::default();
    let mut heights: Vec<f64> = blocks.iter().flat_map(|b| &b.lines).map(|l| f64::from(l.bbox.height.max(1))).collect();
    if heights.is_empty() {
        return out;
    }
    let medh = numpy::median(&mut heights);
    for (bi, block) in blocks.iter().enumerate() {
        let lines = &block.lines;
        let nl = lines.len();
        for (li, line) in lines.iter().enumerate() {
            let b = line.bbox;
            let (x, y, w, h) = (i64::from(b.x), i64::from(b.y), i64::from(b.width), i64::from(b.height));
            let (y0, y1) = py_slice(y.max(0), y + h, gray.height);
            let (x0, x1) = py_slice(x.max(0), x + w, gray.width);
            if y1 <= y0 || x1 <= x0 {
                out.empty.push((bi, li));
                continue;
            }
            let mut crop = Mat::new(x1 - x0, y1 - y0, 1);
            for (r, yy) in (y0..y1).enumerate() {
                crop.row_mut(r).copy_from_slice(&gray.row(yy)[x0..x1]);
            }
            let pv = li.checked_sub(1).map(|i| lines[i].bbox);
            let nx = lines.get(li + 1).map(|l| l.bbox);
            let (xf, yf, wf, hf) = (x as f64, y as f64, w as f64, h as f64);
            let ph_ = pv.map_or(h, |p| i64::from(p.height));
            let nh = nx.map_or(h, |n| i64::from(n.height));
            let pw_ = pv.map_or(w, |p| i64::from(p.width));
            let ga = pv.map_or(2.0, |p| (yf - f64::from(p.y + p.height)) / medh);
            let gb = nx.map_or(2.0, |n| (f64::from(n.y) - (yf + hf)) / medh);
            let ctx = [
                clamp(hf / ph_.max(1) as f64, 0.0, 4.0) / 4.0,
                clamp(hf / nh.max(1) as f64, 0.0, 4.0) / 4.0,
                clamp(ga, 0.0, 5.0) / 5.0,
                clamp(gb, 0.0, 5.0) / 5.0,
                clamp(wf / pw_.max(1) as f64, 0.0, 3.0) / 3.0,
                if li == 0 { 1.0 } else { 0.0 },
                if li == nl - 1 { 1.0 } else { 0.0 },
            ];
            let (cx, cy) = (xf + wf / 2.0, yf + hf / 2.0);
            let geom = [
                cy / ph,
                cx / pw,
                wf / pw,
                hf / medh / 4.0,
                if cy < 0.12 * ph { 1.0 } else { 0.0 },
                if cy > 0.88 * ph { 1.0 } else { 0.0 },
                li as f64 / nl.max(1) as f64,
                if nl == 1 { 1.0 } else { 0.0 },
            ];
            let mut feats = [0f32; N_FEATURES];
            for (f, v) in feats.iter_mut().zip(text_features(&line.text).iter().chain(&geom).chain(&ctx)) {
                *f = *v as f32;
            }
            out.crops.push(resize(&crop, CROP_W, CROP_H, Interpolation::Area));
            out.features.push(feats);
            out.refs.push((bi, li));
        }
    }
    out
}

/// Role z logitů modelu (softmax ve float32, práh [`threshold`]).
pub fn roles_from_logits(logits: &[f32], n: usize) -> Vec<Role> {
    let k = CLASSES.len();
    (0..n)
        .map(|i| {
            let row = &logits[i * k..(i + 1) * k];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
            let e: Vec<f32> = row.iter().map(|&v| numpy::exp_f32(v - max)).collect();
            let sum = numpy::sum(&e);
            let probs: Vec<f32> = e.iter().map(|&v| v / sum).collect();
            let mut best = 0;
            for j in 1..k {
                if probs[j] > probs[best] {
                    best = j;
                }
            }
            let role = CLASSES[best];
            if role != Role::Body && probs[best] < threshold(role) { Role::Body } else { role }
        })
        .collect()
}

/// Klasifikátor rolí nad modelem `role-H5`.
pub struct RoleClassifier {
    session: Mutex<Session>,
    model_path: PathBuf,
}

impl RoleClassifier {
    /// Načte model se sdíleným prostředím ONNX Runtime.
    pub fn from_file(model_path: impl AsRef<Path>, threads: usize, cpu_mem_arena: bool) -> Result<Self> {
        Self::new_in(&shared_environment()?, model_path, threads, cpu_mem_arena)
    }

    pub fn new_in(
        env: &Environment,
        model_path: impl AsRef<Path>,
        threads: usize,
        cpu_mem_arena: bool,
    ) -> Result<Self> {
        let path = model_path.as_ref();
        let session = build_session(env, path, threads, cpu_mem_arena)?;
        let names: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
        if !(names.contains(&"crop") && names.contains(&"feats")) {
            return Err(Error::Model { path: path.to_path_buf(), reason: "model nemá vstupy crop a feats".into() });
        }
        Ok(Self { session: Mutex::new(session), model_path: path.to_path_buf() })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Logity `[n, 5]` pro vstupy z [`role_inputs`].
    pub fn logits(&self, inputs: &RoleInputs) -> Result<Vec<f32>> {
        let n = inputs.crops.len();
        let plane = CROP_H * CROP_W;
        let mut crop = Vec::with_capacity(n * plane);
        for c in &inputs.crops {
            crop.extend(c.data.iter().map(|&v| (f32::from(v) / 255.0 - 0.5) / 0.5));
        }
        let feats: Vec<f32> = inputs.features.iter().flatten().copied().collect();
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let crop = TensorRef::from_array_view(([n, 1, CROP_H, CROP_W], &crop[..]))?;
        let feats = TensorRef::from_array_view(([n, N_FEATURES], &feats[..]))?;
        let outputs = session.run(ort::inputs!["crop" => crop, "feats" => feats])?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
        if data.len() != n * CLASSES.len() {
            return Err(Error::Model { path: self.model_path.clone(), reason: "neočekávaný tvar logitů".into() });
        }
        Ok(data.to_vec())
    }

    /// `classify_blocks`: nastaví [`Line::role`](crate::Line::role) všem řádkům.
    pub fn classify(&self, blocks: &mut [Block], page: &Mat<u8>) -> Result<()> {
        let inputs = role_inputs(blocks, page);
        for &(bi, li) in &inputs.empty {
            blocks[bi].lines[li].role = Some(Role::Body);
        }
        if inputs.refs.is_empty() {
            return Ok(());
        }
        let logits = self.logits(&inputs)?;
        for (&(bi, li), role) in inputs.refs.iter().zip(roles_from_logits(&logits, inputs.refs.len())) {
            blocks[bi].lines[li].role = Some(role);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_of_text() {
        let f = text_features("  XII. ");
        assert_eq!(f, [4.0 / 80.0, 1.0 / 20.0, 0.0, 1.0, 1.0, 1.0]);
        let f = text_features("Kapitola 12: Žně");
        assert_eq!(f[2], 2.0 / 16.0);
        assert_eq!(f[3], 2.0 / 11.0);
        assert_eq!(f[4], 0.0);
        assert_eq!(text_features(""), [0.0; 6]);
    }

    #[test]
    fn python_slices() {
        assert_eq!(py_slice(0, -20, 100), (0, 80));
        assert_eq!(py_slice(5, 500, 100), (5, 100));
        assert_eq!(py_slice(50, 10, 100), (50, 50));
    }
}
