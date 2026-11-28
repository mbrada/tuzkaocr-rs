//! Detekce jazyka textu stránky – port `tuzkaocr/lang.py` (model `lang-A-v1.npz`).
//!
//! Lineární klasifikátor nad hashovanými znakovými n-gramy (3–5) a podílem typických slov
//! a diakritiky jednotlivých jazyků. Jazyk se zapisuje do ALTO (`LANG`, profil NDK) a PAGE
//! XML (`primaryLanguage`). Krátké texty (pod 25 slov nebo pod 8 různých slov) a texty
//! v jiném jazyce dávají `None`.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use unicode_normalization::UnicodeNormalization;

use crate::error::{Error, Result};
use crate::npz::{NpyArray, read_npz};
use crate::numpy;
use crate::py;

/// Výchozí soubor modelu (`TUZKAOCR_LANG_MODEL`).
pub const LANG_MODEL: &str = "lang-A-v1.npz";
pub const MIN_TOKENS: usize = 25;
pub const MIN_DISTINCT_TOKENS: usize = 8;
/// Třída pro jazyky mimo podporované.
pub const OTHER: &str = "other";

const NGRAM_MIN: usize = 3;
const NGRAM_MAX: usize = 5;
const PRIME: u64 = 1_000_003;
const MIX1: u64 = 0xFF51_AFD7_ED55_8CCD;
const MIX2: u64 = 0xC4CE_B9FE_1A85_EC53;

/// `normalize`: NFKC, `casefold()` a bílé znaky sloučené do jedné mezery.
pub fn normalize(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    py::split(&py::casefold(&nfkc)).collect::<Vec<_>>().join(" ")
}

/// `tokenize`: souvislé úseky písmen (`[^\W\d_]+`).
pub fn tokenize(normalized: &str) -> Vec<&str> {
    normalized.split(|c: char| !py::is_word_letter(c)).filter(|t| !t.is_empty()).collect()
}

fn avalanche(mut v: u64) -> u64 {
    v ^= v >> 33;
    v = v.wrapping_mul(MIX1);
    v ^= v >> 33;
    v = v.wrapping_mul(MIX2);
    v ^ (v >> 33)
}

/// `_ngram_unit`: normované četnosti hashovaných n-gramů.
fn ngram_unit(normalized: &str, n_features: usize) -> Vec<f32> {
    let mut out = vec![0f32; n_features];
    let codes: Vec<u64> = normalized.chars().map(|c| u64::from(c as u32)).collect();
    let mask = (n_features - 1) as u64;
    let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
    for n in NGRAM_MIN..=NGRAM_MAX {
        if codes.len() < n {
            continue;
        }
        let salt = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for window in codes.windows(n) {
            let rolling = window.iter().fold(0u64, |acc, &c| acc.wrapping_mul(PRIME).wrapping_add(c));
            *counts.entry(avalanche(rolling.wrapping_add(salt)) & mask).or_default() += 1;
        }
    }
    if counts.is_empty() {
        return out;
    }
    // součet čtverců celých čísel je ve float32 přesný (dokud nepřesáhne 2^24)
    let dot: u64 = counts.values().map(|&c| c * c).sum();
    let norm = (dot as f32).sqrt();
    for (&i, &c) in &counts {
        out[i as usize] = if norm > 0.0 { c as f32 / norm } else { c as f32 };
    }
    out
}

/// Detektor jazyka nad modelem `lang-A`.
pub struct LanguageDetector {
    classes: Vec<String>,
    n_features: usize,
    threshold: f64,
    /// Váhy `[n_features + 2·tříd, tříd]` (int8 × měřítko sloupce).
    weights: Vec<f32>,
    bias: Vec<f32>,
    words: Vec<HashSet<String>>,
    marks: Vec<HashSet<char>>,
    path: PathBuf,
}

impl LanguageDetector {
    /// Načte model z `.npz`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let err = |reason: String| Error::Model { path: path.to_path_buf(), reason };
        let arrays = read_npz(path)?;
        let get = |key: &str| arrays.get(key).ok_or_else(|| err(format!("chybí pole {key}")));
        fn wrap<T>(r: std::result::Result<T, String>, key: &str, path: &Path) -> Result<T> {
            r.map_err(|e| Error::Model { path: path.to_path_buf(), reason: format!("{key}: {e}") })
        }
        let classes = wrap(get("classes")?.strings(), "classes", path)?;
        let n_features = *wrap(get("n_features")?.i64s(), "n_features", path)?
            .first()
            .ok_or_else(|| err("prázdné n_features".into()))?;
        let threshold = f64::from(
            *wrap(get("threshold")?.f32s(), "threshold", path)?
                .first()
                .ok_or_else(|| err("prázdný threshold".into()))?,
        );
        let raw: &NpyArray = get("weights")?;
        let w = wrap(raw.i8s(), "weights", path)?;
        let scales = wrap(get("scales")?.f32s(), "scales", path)?;
        let bias = wrap(get("bias")?.f32s(), "bias", path)?;
        let lexicon = wrap(get("lexicon")?.strings(), "lexicon", path)?.into_iter().next().unwrap_or_default();
        let k = classes.len();
        if n_features <= 0 || !(n_features as usize).is_power_of_two() {
            return Err(err(format!("n_features musí být mocnina dvou, je {n_features}")));
        }
        let n_features = n_features as usize;
        let expected = n_features + 2 * k;
        if raw.shape != [expected, k] || scales.len() != k || bias.len() != k {
            return Err(err(format!("čekám váhy {expected} × {k}, jsou {:?}", raw.shape)));
        }
        let weights = w.iter().enumerate().map(|(i, &v)| f32::from(v) * scales[i % k]).collect();

        let lex: serde_json::Value = serde_json::from_str(&lexicon).map_err(|e| err(format!("lexicon: {e}")))?;
        let languages: Vec<String> =
            serde_json::from_value(lex["languages"].clone()).map_err(|e| err(format!("lexicon: {e}")))?;
        if languages != classes {
            return Err(err("jazyky lexikonu neodpovídají třídám modelu".into()));
        }
        let list = |field: &str, name: &str| -> Result<Vec<String>> {
            serde_json::from_value(lex[field][name].clone()).map_err(|e| err(format!("lexicon.{field}.{name}: {e}")))
        };
        let mut words = Vec::with_capacity(k);
        let mut marks = Vec::with_capacity(k);
        for name in &classes {
            words.push(list("words", name)?.into_iter().collect());
            marks.push(list("marks", name)?.iter().flat_map(|m| m.chars()).collect());
        }
        Ok(Self { classes, n_features, threshold, weights, bias, words, marks, path: path.to_path_buf() })
    }

    pub fn model_path(&self) -> &Path {
        &self.path
    }

    /// Kódy jazyků v pořadí tříd modelu (`cs`, `de`, …, `other`).
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// `_lexicon_unit`: podíl typických slov a znaků každého jazyka, normovaný.
    fn lexicon_unit(&self, tokens: &[&str]) -> Vec<f32> {
        let k = self.classes.len();
        let mut out = vec![0f32; 2 * k];
        if tokens.is_empty() {
            return out;
        }
        let joined: Vec<char> = tokens.iter().flat_map(|t| t.chars()).collect();
        for i in 0..k {
            let hits = tokens.iter().filter(|t| self.words[i].contains(**t)).count();
            out[i] = (hits as f64 / tokens.len() as f64) as f32;
            if !joined.is_empty() {
                let marks = joined.iter().filter(|c| self.marks[i].contains(c)).count();
                out[k + i] = (marks as f64 / joined.len() as f64) as f32;
            }
        }
        let norm = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32;
        if norm > 0.0 {
            for v in &mut out {
                *v /= norm;
            }
        }
        out
    }

    /// Pravděpodobnosti tříd pro normalizovaný text a jeho slova.
    pub fn probabilities(&self, normalized: &str, tokens: &[&str]) -> Vec<f32> {
        let k = self.classes.len();
        let mut vector = ngram_unit(normalized, self.n_features);
        vector.extend(self.lexicon_unit(tokens));
        let mut acc = vec![0f64; k];
        for (row, &v) in vector.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            for (a, &w) in acc.iter_mut().zip(&self.weights[row * k..(row + 1) * k]) {
                *a += f64::from(v) * f64::from(w);
            }
        }
        let scored: Vec<f32> = acc.iter().zip(&self.bias).map(|(&a, &b)| a as f32 + b).collect();
        let max = scored.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = scored.iter().map(|&s| numpy::exp_f32(s - max)).collect();
        let sum = numpy::sum(&e);
        e.iter().map(|&v| v / sum).collect()
    }

    /// `detect`: kód jazyka, nebo `None` pro krátký text či jiný jazyk.
    pub fn detect(&self, text: &str) -> Option<&str> {
        let normalized = normalize(text);
        let tokens = tokenize(&normalized);
        let distinct: HashSet<&str> = tokens.iter().copied().collect();
        if tokens.len() < MIN_TOKENS || distinct.len() < MIN_DISTINCT_TOKENS {
            return None;
        }
        let probs = self.probabilities(&normalized, &tokens);
        let mut top = 0;
        for i in 1..probs.len() {
            if probs[i] > probs[top] {
                top = i;
            }
        }
        let name = self.classes[top].as_str();
        (name != OTHER && f64::from(probs[top]) >= self.threshold).then_some(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_and_tokenize() {
        let n = normalize("  Straße\u{a0}ﬁx  Ⅻ 12ab_cd ");
        assert_eq!(n, "strasse fix xii 12ab_cd");
        assert_eq!(tokenize(&n), ["strasse", "fix", "xii", "ab", "cd"]);
    }
}
