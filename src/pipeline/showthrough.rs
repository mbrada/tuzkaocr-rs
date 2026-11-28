//! Potlačení prosvítajícího textu z rubové strany – port `tuzkaocr/showthrough.py`.
//!
//! Řádek s výrazně nižším kontrastem než medián stránky se zahodí, pokud ho model přečte
//! s vyšší jistotou zrcadlově převrácený. Stejně se testují slabé skupiny slov na koncích
//! řádků.

use crate::ctc::LineResult;
use crate::cv::Mat;
use crate::error::Result;
use crate::numpy::{self, HistU8};
use crate::recognizer::Recognizer;

const LINE_REL: f64 = 0.5;
const WORD_REL: f64 = 0.4;
const WORD_LOCAL: f64 = 0.6;
const WORD_PAD: usize = 1;
const MIN_RUN_CHARS: usize = 2;

/// Rozdíl 90. a 3. percentilu jasu (`ink_contrast`).
pub fn ink_contrast(gray: &Mat<u8>) -> f64 {
    let hist = HistU8::new(gray.data.iter().copied());
    hist.percentile(90.0) - hist.percentile(3.0)
}

/// `str.isalnum()` Pythonu pro znaky slovníku (písmena a číslice; kombinační znaménka ne).
pub(crate) fn has_alnum(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

pub(crate) fn alnum_count(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// Sloupce výřezu pokrývající časové kroky `t_start..=t_end` s okrajem (`_span`).
fn span(gray: &Mat<u8>, t_start: usize, t_end: usize, stride: usize) -> Mat<u8> {
    let x0 = t_start.saturating_sub(WORD_PAD) * stride;
    let x1 = ((t_end + 1 + WORD_PAD) * stride).min(gray.width);
    if x0 >= x1 {
        return Mat::new(0, gray.height, gray.channels);
    }
    gray.crop(x0, 0, x1 - x0, gray.height)
}

fn word_contrast(gray: &Mat<u8>, word: &crate::ctc::WordSpan, stride: usize) -> Option<f64> {
    if !has_alnum(&word.text) {
        return None;
    }
    let crop = span(gray, word.t_start, word.t_end, stride);
    (!crop.data.is_empty()).then(|| ink_contrast(&crop))
}

/// Slabá slova (index, kontrast) a kotva (kontrast, index), pokud se našla.
type EdgeRun = (Vec<(usize, f64)>, Option<(f64, usize)>);

/// `_edge_run`: slabá slova od kraje až po první dost kontrastní („kotvu").
fn edge_run(
    gray: &Mat<u8>,
    words: &[crate::ctc::WordSpan],
    order: impl Iterator<Item = usize>,
    limit: f64,
    stride: usize,
) -> EdgeRun {
    let mut faint = Vec::new();
    for i in order {
        let Some(c) = word_contrast(gray, &words[i], stride) else {
            continue;
        };
        if c >= limit {
            return (faint, Some((c, i)));
        }
        faint.push((i, c));
    }
    (Vec::new(), None)
}

/// `_edge_runs`: skupiny slabých slov na levém a pravém konci řádku.
fn edge_runs(gray: &Mat<u8>, words: &[crate::ctc::WordSpan], limit: f64, stride: usize) -> Vec<Vec<usize>> {
    let n = words.len();
    let (left, left_anchor) = edge_run(gray, words, 0..n, limit, stride);
    let Some((left_c, lo)) = left_anchor else {
        return Vec::new();
    };
    let (right, right_anchor) = edge_run(gray, words, (lo..n).rev(), limit, stride);
    let mut runs = Vec::new();
    for (run, anchor) in [(left, Some(left_c)), (right, right_anchor.map(|a| a.0))] {
        let Some(anchor) = anchor else { continue };
        let mut idx: Vec<usize> = run.iter().filter(|&&(_, c)| c < WORD_LOCAL * anchor).map(|&(i, _)| i).collect();
        idx.sort_unstable();
        if idx.iter().map(|&i| alnum_count(&words[i].text)).sum::<usize>() >= MIN_RUN_CHARS {
            runs.push(idx);
        }
    }
    runs
}

fn flip(gray: &Mat<u8>) -> Mat<u8> {
    let mut out = gray.clone();
    for y in 0..gray.height {
        out.row_mut(y).reverse();
    }
    out
}

/// `filter_lines`: `grays` jsou výřezy předané rozpoznávači, `measure` výřezy pro měření
/// kontrastu (před roztažením kontrastu), `results` jejich přečtení.
pub fn filter_lines(
    recognizer: &Recognizer,
    grays: &[Mat<u8>],
    measure: &[&Mat<u8>],
    results: &[LineResult],
    stride: usize,
) -> Result<Vec<LineResult>> {
    let mut out = results.to_vec();
    let live_text = |r: &LineResult| !r.text.trim().is_empty();
    let contrast: Vec<f64> = measure
        .iter()
        .zip(results)
        .map(|(g, r)| if live_text(r) { ink_contrast(g) } else { 0.0 })
        .collect();
    let mut live: Vec<f64> = contrast.iter().zip(results).filter(|(_, r)| live_text(r)).map(|(&c, _)| c).collect();
    if live.is_empty() {
        return Ok(out);
    }
    let median = numpy::median(&mut live);

    let faint: Vec<usize> = (0..results.len())
        .filter(|&i| has_alnum(&results[i].text) && contrast[i] < LINE_REL * median)
        .collect();
    if !faint.is_empty() {
        let flipped: Vec<Mat<u8>> = faint.iter().map(|&i| flip(&grays[i])).collect();
        let reads = recognizer.run_lines_mat(&flipped)?;
        for (&i, rev) in faint.iter().zip(&reads) {
            if rev.confidence > results[i].confidence {
                out[i] = LineResult { text: String::new(), words: Vec::new(), confidence: results[i].confidence };
            }
        }
    }

    let mut candidates: Vec<(usize, Vec<usize>, Mat<u8>)> = Vec::new();
    for (i, r) in out.iter().enumerate() {
        if !live_text(r) {
            continue;
        }
        for idx in edge_runs(measure[i], &r.words, WORD_REL * median, stride) {
            let t0 = idx.iter().map(|&j| r.words[j].t_start).min().expect("neprázdná skupina");
            let t1 = idx.iter().map(|&j| r.words[j].t_end).max().expect("neprázdná skupina");
            let seg = span(&grays[i], t0, t1, stride);
            candidates.push((i, idx, seg));
        }
    }
    if candidates.is_empty() {
        return Ok(out);
    }
    let mut segments: Vec<Mat<u8>> = candidates.iter().map(|c| c.2.clone()).collect();
    segments.extend(candidates.iter().map(|c| flip(&c.2)));
    let reads = recognizer.run_lines_mat(&segments)?;
    let n = candidates.len();
    let mut cut: Vec<Vec<usize>> = vec![Vec::new(); out.len()];
    for (k, (i, idx, _)) in candidates.iter().enumerate() {
        if reads[n + k].confidence > reads[k].confidence {
            cut[*i].extend(idx);
        }
    }
    for (i, idx) in cut.iter().enumerate() {
        if idx.is_empty() {
            continue;
        }
        let kept: Vec<_> = out[i].words.iter().enumerate().filter(|(j, _)| !idx.contains(j)).map(|(_, w)| w.clone()).collect();
        let text = kept.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        out[i] = LineResult { text, words: kept, confidence: out[i].confidence };
    }
    Ok(out)
}
