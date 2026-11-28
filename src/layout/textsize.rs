//! Odhad výšky řádku textu z obrázku – port `tuzkaocr/layout/textsize.py`.
//!
//! Kombinuje výšku malých písmen (modus výšek komponent), výšku slov a periodu
//! řádků z autokorelace vodorovných profilů.

use crate::cv::{self, Mat};
use crate::numpy;

const WORK_W: usize = 1200;
const FINE_W_MIN: f64 = 1600.0;
const FINE_BELOW: f64 = 7.0;
const FINE_AREA: f64 = 1000.0 * 1500.0;
const MIN_H: usize = 4;
const C_XH: f64 = 2.019;
const C_WORD: f64 = 1.309;
const C_WORD_P25: f64 = 1.403;
const C_PITCH: f64 = 0.918;
const LO_PITCH: f64 = 0.501;

/// Mezivýsledky odhadu (`features` v upstreamu), v pixelech původního obrázku.
#[derive(Clone, Debug, PartialEq)]
pub struct TextSize {
    pub scale: f64,
    pub n_cc: usize,
    pub xh: f64,
    pub word: f64,
    pub word_p25: f64,
    pub pitch: f64,
}

fn resize_w(g: &Mat<u8>, w: usize) -> (Mat<u8>, f64) {
    if g.width <= w {
        return (g.clone(), 1.0);
    }
    let s = w as f64 / g.width as f64;
    let mut src = g.clone();
    while src.width >= 2 * w {
        src = cv::resize::pyr_down(&src);
    }
    let h = (numpy::py_round(g.height as f64 * s)).max(1) as usize;
    (cv::resize::resize(&src, w, h, cv::resize::Interpolation::Area), s)
}

fn binarise(g: &Mat<u8>) -> Mat<u8> {
    let k = 15usize.max((g.width.min(g.height) / 40) | 1);
    let small = cv::resize::resize_scale(
        g,
        0.25f64.max(1.0 / g.width as f64),
        0.25f64.max(1.0 / g.height as f64),
        cv::resize::Interpolation::Area,
    );
    let ks = 5usize.max((k / 4) | 1);
    let bg = cv::morph::dilate(&small, ks, ks);
    let bg = cv::filter::box_filter_u8(&bg, ks, ks, cv::Border::Reflect101);
    let bg = cv::resize::resize(&bg, g.width, g.height, cv::resize::Interpolation::Linear);
    let bg = bg.map(|v| v.max(1));
    let norm = cv::divide_scaled(g, &bg, 255.0);
    let t = cv::threshold::otsu_threshold(&norm).min(200);
    norm.map(|v| u8::from(v < t))
}

fn log_mode(vals: &[usize]) -> f64 {
    const BW: f64 = 0.06;
    let lv: Vec<f64> = vals.iter().map(|&v| (v as f64).ln()).collect();
    let step = BW / 4.0;
    let min = lv.iter().copied().fold(f64::INFINITY, f64::min);
    let max = lv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = min - 3.0 * BW;
    let n = ((max + 3.0 * BW - lo) / step) as usize + 1;
    let mut hist = vec![0.0f64; n];
    for &l in &lv {
        let idx = (((l - lo) / step) as i64).clamp(0, n as i64 - 1) as usize;
        hist[idx] += 1.0;
    }
    let ker: Vec<f64> = (-12..=12).map(|i| (-0.5 * (f64::from(i) / 4.0).powi(2)).exp()).collect();
    let sm = numpy::convolve_same(&hist, &ker);
    let mut j = 0;
    for (i, &v) in sm.iter().enumerate() {
        if v > sm[j] {
            j = i;
        }
    }
    (lo + j as f64 * step).exp()
}

fn xheight(b: &Mat<u8>) -> (f64, usize) {
    let (h_img, w_img) = (b.height as f64, b.width as f64);
    let cc = cv::ccl::connected_components(b);
    let hk: Vec<usize> = cc.stats[1..]
        .iter()
        .filter(|s| {
            let (w, h) = (s.width as f64, s.height as f64);
            let fill = s.area as f64 / (s.width * s.height).max(1) as f64;
            s.height >= MIN_H
                && h <= h_img / 15.0
                && w <= w_img / 10.0
                && w <= 4.0 * h
                && w * 8.0 >= h
                && fill > 0.12
                && fill < 0.95
        })
        .map(|s| s.height)
        .collect();
    if hk.len() < 20 {
        return (f64::NAN, hk.len());
    }
    (log_mode(&hk), hk.len())
}

fn word_heights(b: &Mat<u8>, xh: f64) -> (f64, f64) {
    let kw = 3i64.max(numpy::py_round(xh * 0.9)) as usize;
    let sm = cv::morph::dilate(b, kw, 1);
    let cc = cv::ccl::connected_components(&sm);
    let mut hk: Vec<f64> = cc.stats[1..]
        .iter()
        .filter(|s| {
            let h = s.height as f64;
            h >= xh * 0.9 && h <= xh * 5.0 && s.width as f64 >= 2.0 * h
        })
        .map(|s| s.height as f64)
        .collect();
    if hk.len() < 5 {
        return (f64::NAN, f64::NAN);
    }
    let med = numpy::median(&mut hk.clone());
    (med, numpy::percentile(&mut hk, 25.0))
}

fn pitch(b: &Mat<u8>) -> f64 {
    const STRIPS: usize = 6;
    let (h, w) = (b.height, b.width);
    let lo = 5usize;
    let hi = 8usize.max((h / 6).min(w / 8));
    if h <= lo {
        return f64::NAN;
    }
    let mut acc = vec![0.0f64; hi + 1];
    for i in 0..STRIPS {
        let (c0, c1) = (w * i / STRIPS, w * (i + 1) / STRIPS);
        let prof: Vec<f64> = (0..h)
            .map(|y| b.row(y)[c0..c1].iter().map(|&v| u32::from(v)).sum::<u32>() as f64)
            .collect();
        let smooth = cv::filter::blur_column_f64(&prof, (hi * 2) | 1);
        let prof: Vec<f64> = prof.iter().zip(&smooth).map(|(p, s)| p - s).collect();
        let sq: Vec<f64> = prof.iter().map(|v| v * v).collect();
        let e = numpy::sum(&sq);
        if e <= 0.0 {
            continue;
        }
        // irfft(|rfft(prof, 2H)|²)[:hi+1] je lineární autokorelace
        for (k, a) in acc.iter_mut().enumerate() {
            if k >= h {
                break;
            }
            let r: f64 = (0..h - k).map(|t| prof[t] * prof[t + k]).sum();
            *a += r / e;
        }
    }
    let seg = &acc[lo..=hi];
    if seg.len() < 3 || !seg.iter().any(|&v| v > 0.0) {
        return f64::NAN;
    }
    let mut jmax = 0;
    for (i, &v) in seg.iter().enumerate() {
        if v > seg[jmax] {
            jmax = i;
        }
    }
    let peak = (1..seg.len() - 1)
        .find(|&k| seg[k] >= seg[k - 1] && seg[k] >= seg[k + 1] && seg[k] >= 0.6 * seg[jmax]);
    let j = peak.unwrap_or(jmax);
    let mut off = 0.0;
    if 0 < j && j < seg.len() - 1 {
        let d = seg[j - 1] - 2.0 * seg[j] + seg[j + 1];
        if d != 0.0 {
            off = 0.5 * (seg[j - 1] - seg[j + 1]) / d;
        }
    }
    (lo + j) as f64 + off
}

/// `features`: znaky velikosti textu šedotónového obrázku.
pub fn features(g: &Mat<u8>) -> TextSize {
    let w0 = g.width;
    let (mut gs, mut s) = resize_w(g, WORK_W);
    let mut b = binarise(&gs);
    let (mut xh, mut ncc) = xheight(&b);
    if xh.is_finite() && xh < FINE_BELOW && w0 as f64 > gs.width as f64 * 1.2 {
        s = 1.0;
        while w0 as f64 * s / 2.0 >= FINE_W_MIN {
            s /= 2.0;
        }
        let h0 = g.height;
        let side = (FINE_AREA.sqrt() / s) as usize;
        let cw = w0.min(side);
        let ch = h0.min((FINE_AREA / s / s / cw as f64) as usize);
        let (x0, y0) = ((w0 - cw) / 2, (h0 - ch) / 2);
        gs = g.crop(x0, y0, cw, ch);
        while gs.width as f64 > cw as f64 * s * 1.5 {
            gs = cv::resize::pyr_down(&gs);
        }
        s = gs.width as f64 / cw as f64;
        b = binarise(&gs);
        (xh, ncc) = xheight(&b);
    }
    let (word, word_p25) = if xh.is_finite() { word_heights(&b, xh) } else { (f64::NAN, f64::NAN) };
    let p = pitch(&b);
    TextSize {
        scale: s,
        n_cc: ncc,
        xh: xh / s,
        word: word / s,
        word_p25: word_p25 / s,
        pitch: p / s,
    }
}

/// `combine`: odhad výšky řádku a jeho spolehlivost.
pub fn combine(f: &TextSize) -> (f64, f64) {
    let mut cues: Vec<f64> = [f.xh * C_XH, f.word * C_WORD, f.word_p25 * C_WORD_P25]
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let p = f.pitch;
    if cues.is_empty() {
        return if p.is_finite() { (p * C_PITCH, 0.1) } else { (f64::NAN, 0.0) };
    }
    let cmax = cues.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cmin = cues.iter().copied().fold(f64::INFINITY, f64::min);
    let size = cues.len();
    let mut est = numpy::median(&mut cues);
    if p.is_finite() {
        est = est.max(LO_PITCH * p);
    }
    let spread = if size > 1 { (cmax / cmin).ln() } else { 0.7 };
    let conf = (-spread / 0.3).exp() * (size as f64 / 3.0);
    (est, conf)
}

/// `estimate_line_height`: (odhad výšky řádku v pixelech, spolehlivost).
pub fn estimate_line_height(gray: &Mat<u8>) -> (f64, f64) {
    combine(&features(gray))
}
