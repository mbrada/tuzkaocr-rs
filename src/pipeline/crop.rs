//! Výřezy řádků a úpravy kontrastu – `_extract_crop`, `stretch_crop`, `_pitch_calibrate`,
//! `_contrast_stats` a `_contrast_stretch` z upstreamu.

use crate::cv::color::bgr_to_gray;
use crate::cv::resize::{Interpolation, resize};
use crate::cv::warp::{Matrix3, fit_line_l2, get_perspective_transform, matmul3, pad_columns, warp_perspective};
use crate::cv::Mat;
use crate::layout::{Point, TextLine};
use crate::numpy::{self, HistU8};

/// Výška výřezu, kterou čekají rozpoznávací modely (`_TARGET_H`).
pub const TARGET_H: usize = 40;

/// Horizontální natažení výřezu velkého textu (`large_text.STRETCH`).
const STRETCH: f64 = 1.3;
/// Okraj přidaný na oba konce výřezu velkého textu jako podíl výšky (`large_text.END_PAD`).
const END_PAD: f64 = 0.1;

/// Výřez řádku připravený pro rozpoznávání.
#[derive(Clone, Debug, PartialEq)]
pub struct LineCrop {
    /// Šedotónový výřez vysoký [`TARGET_H`] pixelů.
    pub gray: Mat<u8>,
    /// Matice ze souřadnic výřezu do pixelů stránky.
    pub m: Matrix3,
}

/// `_extract_crop`: narovnaný výřez řádku podél proložené přímky účaří.
///
/// `baseline` je v souřadnicích map, `ds` jejich měřítko vůči stránce (`img_scale`),
/// `asc`/`desc` výška nad a pod účařím v pixelech map. Vrací `None` pro řádek bez bodů
/// nebo s výřezem menším než 2×2 px.
pub fn extract_crop(
    img: &Mat<u8>,
    baseline: &[Point],
    asc: f64,
    desc: f64,
    ds: f64,
    endpoint_ext: f64,
) -> Option<LineCrop> {
    if baseline.is_empty() {
        return None;
    }
    let pts: Vec<(f64, f64)> = baseline.iter().map(|p| (p.x * ds, p.y * ds)).collect();
    let asc_px = py_max(3.0, asc) * ds;
    let desc_px = py_max(2.0, desc) * ds;
    let total_h = asc_px + desc_px;

    let (mut vx, mut vy, cx, cy) = if pts.len() >= 2 {
        let p32: Vec<(f32, f32)> = pts.iter().map(|&(x, y)| (x as f32, y as f32)).collect();
        let l = fit_line_l2(&p32);
        (f64::from(l[0]), f64::from(l[1]), f64::from(l[2]), f64::from(l[3]))
    } else {
        (1.0, 0.0, pts[0].0, pts[0].1)
    };
    if vx < 0.0 {
        vx = -vx;
        vy = -vy;
    }

    let (x0, y0) = pts[0];
    let (x1, y1) = pts[pts.len() - 1];
    let line_w = ((x1 - x0).hypot(y1 - y0) as i64).max(1);
    let norm = py_max(1e-9, vx.hypot(vy));
    let (dx, dy) = (vx / norm, vy / norm);
    let (px, py) = (dy, -dx);
    let half_w = line_w as f64 / 2.0 + endpoint_ext * total_h;

    let src = [
        ((cx - half_w * dx + asc_px * px) as f32, (cy - half_w * dy + asc_px * py) as f32),
        ((cx + half_w * dx + asc_px * px) as f32, (cy + half_w * dy + asc_px * py) as f32),
        ((cx + half_w * dx - desc_px * px) as f32, (cy + half_w * dy - desc_px * py) as f32),
        ((cx - half_w * dx - desc_px * px) as f32, (cy - half_w * dy - desc_px * py) as f32),
    ];
    let dst_h = numpy::py_round(total_h);
    let dst_w = numpy::py_round(line_w as f64 + 2.0 * endpoint_ext * total_h);
    if dst_h < 2 || dst_w < 2 {
        // OpenCV by pro nulový rozměr vzalo velikost celé stránky; výřez menší než 2 px
        // upstream stejně zahodí.
        return None;
    }
    let (dw, dh) = (dst_w as f32, dst_h as f32);
    let dst = [(0.0, 0.0), (dw, 0.0), (dw, dh), (0.0, dh)];

    let m = get_perspective_transform(&dst, &src);
    let m_fwd = get_perspective_transform(&src, &dst);
    let crop = warp_perspective(img, &m_fwd, dst_w as usize, dst_h as usize);

    let scale = TARGET_H as f64 / crop.height as f64;
    let new_w = ((crop.width as f64 * scale) as usize).max(1);
    let crop = resize(&crop, new_w, TARGET_H, Interpolation::Area);
    let gray = if crop.channels == 1 { crop } else { bgr_to_gray(&crop) };

    let inv = 1.0 / scale;
    let s = [inv, 0.0, 0.0, 0.0, inv, 0.0, 0.0, 0.0, 1.0];
    Some(LineCrop { gray, m: matmul3(&m, &s) })
}

/// `stretch_crop` z `large_text.py`: výřez velkého textu se natáhne na šířku 1,3× a na oba
/// konce se přidá okraj v barvě pozadí (95. percentil).
pub fn stretch_crop(crop: &LineCrop) -> LineCrop {
    let gray = &crop.gray;
    let w = numpy::py_round(gray.width as f64 * STRETCH).max(1) as usize;
    let k = w as f64 / gray.width as f64;
    let resized = resize(gray, w, gray.height, Interpolation::Linear);
    let p = numpy::py_round(END_PAD * resized.height as f64).max(0) as usize;
    let value = HistU8::new(resized.data.iter().copied()).percentile(95.0) as u8;
    let padded = pad_columns(&resized, p, p, value);
    let diag = [1.0 / k, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let shift = [1.0, 0.0, -(p as f64), 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    LineCrop { gray: padded, m: matmul3(&matmul3(&crop.m, &diag), &shift) }
}

/// `_pitch_calibrate`: příliš nízké řádky (ascender pod 70 % mediánu rozestupu účaří)
/// se zvětší. Vrací upravené výšky ve stejném pořadí jako `lines`.
pub fn pitch_calibrate(lines: &[TextLine]) -> Vec<(f64, f64)> {
    let mut heights: Vec<(f64, f64)> = lines.iter().map(|l| l.heights).collect();
    if lines.len() < 3 {
        return heights;
    }
    let mut ys: Vec<f64> = lines
        .iter()
        .filter(|l| !l.baseline.is_empty())
        .map(|l| numpy::mean_f64(l.baseline.iter().map(|p| p.y)))
        .collect();
    if ys.len() < 2 {
        return heights;
    }
    ys.sort_by(f64::total_cmp);
    let mut pitches: Vec<f64> = ys.windows(2).map(|w| w[1] - w[0]).collect();
    let median_pitch = numpy::median(&mut pitches);
    for h in &mut heights {
        let asc = h.0;
        if asc > 0.0 && asc < 0.70 * median_pitch {
            let scale = 0.70 * median_pitch / asc;
            *h = (asc * scale, h.1 * scale);
        }
    }
    heights
}

/// `_contrast_stats`: 0,5. percentil (inkoust) a medián (papír) šedotónového obrazu.
/// S `downsample` se velký obraz nejdřív proředí na zhruba 65 536 pixelů.
pub fn contrast_stats(gray: &Mat<u8>, downsample: bool) -> (f64, f64) {
    assert_eq!(gray.channels, 1);
    let size = gray.width * gray.height;
    let hist = if downsample && size > 65536 {
        let step = (size as f64 / 65536.0).sqrt().ceil() as usize;
        HistU8::new(
            (0..gray.height)
                .step_by(step)
                .flat_map(|y| gray.row(y).iter().step_by(step).copied()),
        )
    } else {
        HistU8::new(gray.data.iter().copied())
    };
    (hist.percentile(0.5), hist.percentile(50.0))
}

/// `_contrast_stretch`: lineární roztažení hodnot `low..median` na `0..255` (ve float32).
/// Při rozdílu do 8 úrovní zůstane obraz beze změny.
pub fn contrast_stretch(gray: &Mat<u8>, low: f64, median: f64) -> Mat<u8> {
    if median - low <= 8.0 {
        return gray.clone();
    }
    let lo = low as f32;
    let s = (255.0 / (median - low)) as f32;
    gray.map(|v| ((f32::from(v) - lo) * s).clamp(0.0, 255.0) as u8)
}

/// Pythonovské `max(a, b)`: při shodě nebo NaN vrací první argument.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
