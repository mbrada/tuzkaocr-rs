//! Klasifikátor orientace stránky – port `tuzkaocr/orientation.py` (model `orient-A`).
//!
//! Model dostane stránku zmenšenou do čtverce 320 × 320 (doplněnou mediánem jasu) a vrátí
//! pravděpodobnosti, že je potřeba ji otočit o 0, 90, 180 nebo 270° proti směru
//! hodinových ručiček, aby byla vzpřímená. Rozhodování mezi úhly (ověření zkušebním
//! rozpoznáním) dělá [`PageProcessor`](crate::PageProcessor).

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
use crate::runtime::{build_session, shared_environment};

/// Výchozí soubor modelu (`TUZKAOCR_ORIENTATION_MODEL`).
pub const ORIENTATION_MODEL: &str = "orient-A.onnx";
/// Strana čtverce, do kterého se stránka zmenší.
pub const IMAGE_SIZE: usize = 320;
/// Úhly odpovídající třídám modelu.
pub const CLASS_ANGLES: [u32; 4] = [0, 90, 180, 270];

/// Předpověď klasifikátoru.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientationPrediction {
    /// Úhel otočení proti směru hodinových ručiček do vzpřímené polohy.
    pub angle: u32,
    /// Pravděpodobnost vybrané třídy.
    pub confidence: f64,
    /// Pravděpodobnosti tříd v pořadí [`CLASS_ANGLES`].
    pub probabilities: [f64; 4],
}

/// `gray_median`: medián jasu z histogramu (průměr dolního a horního mediánu).
pub fn gray_median(page: &Mat<u8>) -> u8 {
    let mut hist = [0f32; 256];
    for &v in &page.data {
        hist[v as usize] += 1.0;
    }
    let mut cumulative = [0f32; 256];
    let mut acc = 0f32;
    for (c, &h) in cumulative.iter_mut().zip(&hist) {
        acc += h;
        *c = acc;
    }
    let count = page.data.len();
    let search = |v: usize| cumulative.partition_point(|&c| c < v as f32);
    let lower = search(count.div_ceil(2));
    let upper = search(count / 2 + 1);
    numpy::py_round((lower + upper) as f64 / 2.0) as u8
}

/// `preprocess_page`: tenzor `[1, 1, 320, 320]` z šedotónové nebo BGR stránky.
pub fn preprocess_page(page: &Mat<u8>) -> Result<Vec<f32>> {
    if page.width == 0 || page.height == 0 {
        return Err(Error::InvalidInput("prázdná stránka".into()));
    }
    let gray = match page.channels {
        1 => page.clone(),
        3 => {
            let same = page.data.as_chunks::<3>().0.iter().all(|p| p[0] == p[1] && p[0] == p[2]);
            if same {
                Mat::from_vec(page.width, page.height, 1, page.data.iter().step_by(3).copied().collect())
            } else {
                bgr_to_gray(page)
            }
        }
        n => {
            return Err(Error::InvalidInput(format!("čekám šedotónovou nebo BGR stránku, má {n} kanálů")));
        }
    };
    let (h, w) = (gray.height, gray.width);
    let scale = IMAGE_SIZE as f64 / h.max(w) as f64;
    let rh = (numpy::py_round(h as f64 * scale) as usize).clamp(1, IMAGE_SIZE);
    let rw = (numpy::py_round(w as f64 * scale) as usize).clamp(1, IMAGE_SIZE);
    let resized = resize(&gray, rw, rh, Interpolation::Area);
    let fill = gray_median(&resized);
    let mut fitted = vec![fill; IMAGE_SIZE * IMAGE_SIZE];
    let top = (IMAGE_SIZE - rh) / 2;
    let left = (IMAGE_SIZE - rw) / 2;
    for y in 0..rh {
        let start = (top + y) * IMAGE_SIZE + left;
        fitted[start..start + rw].copy_from_slice(resized.row(y));
    }
    Ok(fitted.into_iter().map(|v| f32::from(v) / 255.0).collect())
}

/// Klasifikátor orientace nad modelem `orient-A`.
pub struct OrientationClassifier {
    session: Mutex<Session>,
    input: String,
    model_path: PathBuf,
}

impl OrientationClassifier {
    /// Načte model se sdíleným prostředím ONNX Runtime (jedno vlákno jako upstream).
    pub fn from_file(model_path: impl AsRef<Path>) -> Result<Self> {
        Self::new_in(&shared_environment()?, model_path)
    }

    pub fn new_in(env: &Environment, model_path: impl AsRef<Path>) -> Result<Self> {
        let path = model_path.as_ref();
        let session = build_session(env, path, 1, true)?;
        let input = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| Error::Model { path: path.to_path_buf(), reason: "model nemá vstup".into() })?;
        Ok(Self { session: Mutex::new(session), input, model_path: path.to_path_buf() })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Logity tříd pro tenzor z [`preprocess_page`].
    pub fn logits(&self, tensor: &[f32]) -> Result<[f32; 4]> {
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let input = TensorRef::from_array_view(([1usize, 1, IMAGE_SIZE, IMAGE_SIZE], tensor))?;
        let outputs = session.run(ort::inputs![self.input.as_str() => input])?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
        data.get(..4)
            .and_then(|d| <[f32; 4]>::try_from(d).ok())
            .ok_or_else(|| Error::Model { path: self.model_path.clone(), reason: "model nevrací 4 třídy".into() })
    }

    /// `OrientationClassifier.predict`.
    pub fn predict(&self, page: &Mat<u8>) -> Result<OrientationPrediction> {
        let logits = self.logits(&preprocess_page(page)?)?;
        Ok(prediction_from_logits(&logits))
    }
}

/// Softmax ve float64 a nejpravděpodobnější třída (první při shodě).
pub fn prediction_from_logits(logits: &[f32; 4]) -> OrientationPrediction {
    let l = logits.map(f64::from);
    let max = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p = l.map(|v| (v - max).exp());
    let sum = numpy::sum(&p);
    for v in &mut p {
        *v /= sum;
    }
    let mut best = 0;
    for i in 1..4 {
        if p[i] > p[best] {
            best = i;
        }
    }
    OrientationPrediction { angle: CLASS_ANGLES[best], confidence: p[best], probabilities: p }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_histogram() {
        let m = Mat::from_vec(4, 1, 1, vec![10u8, 20, 30, 40]);
        // dolní medián 20, horní 30 → round(25) = 25 (zaokrouhlení na sudou nepadne)
        assert_eq!(gray_median(&m), 25);
        let m = Mat::from_vec(3, 1, 1, vec![1u8, 2, 9]);
        assert_eq!(gray_median(&m), 2);
        let m = Mat::from_vec(2, 1, 1, vec![1u8, 2]);
        assert_eq!(gray_median(&m), 2); // round(1.5) = 2
    }
}
