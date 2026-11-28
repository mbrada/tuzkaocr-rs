//! `cv::resize` (INTER_AREA, INTER_LINEAR) a `cv::pyrDown` pro `uint8`.

use super::{Border, Mat, border_interpolate, cv_round, saturate_u8_f32, saturate_u8_i32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    Area,
}

/// `cv2.resize(src, (dw, dh), interpolation=...)`.
pub fn resize(src: &Mat<u8>, dw: usize, dh: usize, interp: Interpolation) -> Mat<u8> {
    assert!(dw > 0 && dh > 0, "cílová velikost musí být kladná");
    if dw == src.width && dh == src.height {
        return src.clone();
    }
    let inv_sx = dw as f64 / src.width as f64;
    let inv_sy = dh as f64 / src.height as f64;
    hal_resize(src, dw, dh, inv_sx, inv_sy, interp)
}

/// `cv2.resize(src, None, fx=fx, fy=fy, interpolation=...)`.
pub fn resize_scale(src: &Mat<u8>, fx: f64, fy: f64, interp: Interpolation) -> Mat<u8> {
    let dw = cv_round(src.width as f64 * fx).max(0) as usize;
    let dh = cv_round(src.height as f64 * fy).max(0) as usize;
    assert!(dw > 0 && dh > 0, "cílová velikost musí být kladná");
    if dw == src.width && dh == src.height {
        return src.clone();
    }
    hal_resize(src, dw, dh, fx, fy, interp)
}

fn hal_resize(
    src: &Mat<u8>,
    dw: usize,
    dh: usize,
    inv_sx: f64,
    inv_sy: f64,
    mut interp: Interpolation,
) -> Mat<u8> {
    let scale_x = 1.0 / inv_sx;
    let scale_y = 1.0 / inv_sy;
    let iscale_x = cv_round(scale_x);
    let iscale_y = cv_round(scale_y);
    let is_area_fast = (scale_x - f64::from(iscale_x)).abs() < f64::EPSILON
        && (scale_y - f64::from(iscale_y)).abs() < f64::EPSILON;

    if interp == Interpolation::Linear && is_area_fast && iscale_x == 2 && iscale_y == 2 {
        interp = Interpolation::Area;
    }
    if interp == Interpolation::Area && scale_x >= 1.0 && scale_y >= 1.0 {
        if is_area_fast {
            return area_fast(src, dw, dh, iscale_x as usize, iscale_y as usize);
        }
        return area_generic(src, dw, dh, scale_x, scale_y);
    }
    linear_generic(src, dw, dh, scale_x, scale_y, inv_sx, inv_sy, interp == Interpolation::Area)
}

/// `resizeAreaFast_`: celočíselný poměr zmenšení.
fn area_fast(src: &Mat<u8>, dw: usize, dh: usize, sx: usize, sy: usize) -> Mat<u8> {
    let cn = src.channels;
    let area = sx * sy;
    let scale = 1.0f32 / area as f32;
    let swidth = src.width * cn;
    let dwidth = dw * cn;
    let dwidth1 = (src.width / sx) * cn;
    // ResizeAreaFastVec: pro 2×2 a 1/3/4 kanály zaokrouhluje (součet + 2) >> 2
    let fast_mode = sx == 2 && sy == 2 && matches!(cn, 1 | 3 | 4);
    let xofs = |e: usize| (e / cn) * sx * cn + e % cn;

    let mut dst = Mat::new(dw, dh, cn);
    for dy in 0..dh {
        let sy0 = dy * sy;
        let drow = &mut dst.data[dy * dwidth..(dy + 1) * dwidth];
        if sy0 >= src.height {
            drow.fill(0);
            continue;
        }
        let w = if sy0 + sy <= src.height { dwidth1 } else { 0 };
        if fast_mode {
            let r0 = src.row(sy0);
            let r1 = src.row(sy0 + 1);
            for (e, d) in drow.iter_mut().enumerate().take(w) {
                let i = xofs(e);
                let s = u32::from(r0[i]) + u32::from(r0[i + cn]) + u32::from(r1[i]) + u32::from(r1[i + cn]);
                *d = ((s + 2) >> 2) as u8;
            }
        } else {
            for (e, d) in drow.iter_mut().enumerate().take(w) {
                let i = xofs(e);
                let mut s: i32 = 0;
                for r in 0..sy {
                    let row = src.row(sy0 + r);
                    for c in 0..sx {
                        s += i32::from(row[i + c * cn]);
                    }
                }
                *d = saturate_u8_f32(s as f32 * scale);
            }
        }
        for (e, d) in drow.iter_mut().enumerate().skip(w) {
            let sx0 = xofs(e);
            let mut s: i32 = 0;
            let mut count = 0;
            'rows: for r in 0..sy {
                if sy0 + r >= src.height {
                    break 'rows;
                }
                let row = src.row(sy0 + r);
                for c in 0..sx {
                    let x = sx0 + c * cn;
                    if x >= swidth {
                        break;
                    }
                    s += i32::from(row[x]);
                    count += 1;
                }
            }
            *d = if count == 0 { 0 } else { saturate_u8_f32(s as f32 / count as f32) };
        }
    }
    dst
}

#[derive(Clone, Copy)]
struct Decimate {
    di: usize,
    si: usize,
    alpha: f32,
}

/// `computeResizeAreaTab`.
fn area_tab(ssize: usize, dsize: usize, cn: usize, scale: f64) -> Vec<Decimate> {
    let mut tab = Vec::with_capacity(ssize * 2);
    let ss = ssize as i64;
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(ss - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(Decimate {
                di: dx * cn,
                si: (sx1 - 1) as usize * cn,
                alpha: ((sx1 as f64 - fsx1) / cell_width) as f32,
            });
        }
        for sx in sx1..sx2 {
            tab.push(Decimate {
                di: dx * cn,
                si: sx as usize * cn,
                alpha: (1.0 / cell_width) as f32,
            });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            tab.push(Decimate {
                di: dx * cn,
                si: sx2 as usize * cn,
                alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width) as f32,
            });
        }
    }
    tab
}

/// `ResizeArea_Invoker<uchar, float>`: obecný (neceločíselný) poměr zmenšení.
fn area_generic(src: &Mat<u8>, dw: usize, dh: usize, scale_x: f64, scale_y: f64) -> Mat<u8> {
    let cn = src.channels;
    let xtab = area_tab(src.width, dw, cn, scale_x);
    let ytab = area_tab(src.height, dh, 1, scale_y);
    let dwidth = dw * cn;
    let mut dst = Mat::new(dw, dh, cn);
    let mut buf = vec![0f32; dwidth];
    let mut sum = vec![0f32; dwidth];
    let store = |sum: &[f32], dst: &mut Mat<u8>, dy: usize| {
        for (d, &s) in dst.row_mut(dy).iter_mut().zip(sum) {
            *d = saturate_u8_f32(s);
        }
    };
    let mut prev_dy = ytab[0].di;
    for e in &ytab {
        let row = src.row(e.si);
        buf.fill(0.0);
        for k in &xtab {
            for c in 0..cn {
                buf[k.di + c] += f32::from(row[k.si + c]) * k.alpha;
            }
        }
        if e.di != prev_dy {
            store(&sum, &mut dst, prev_dy);
            for (s, &b) in sum.iter_mut().zip(&buf) {
                *s = e.alpha * b;
            }
            prev_dy = e.di;
        } else {
            for (s, &b) in sum.iter_mut().zip(&buf) {
                *s += e.alpha * b;
            }
        }
    }
    store(&sum, &mut dst, prev_dy);
    dst
}

const COEF_BITS: i32 = 11;
const COEF_SCALE: f32 = (1 << COEF_BITS) as f32;

fn saturate_i16_f32(v: f32) -> i16 {
    v.round_ties_even().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

/// `resizeGeneric_` s `HResizeLinear<uchar,int,short>` a `VResizeLinear<uchar,int,short>`.
#[allow(clippy::too_many_arguments)]
fn linear_generic(
    src: &Mat<u8>,
    dw: usize,
    dh: usize,
    scale_x: f64,
    scale_y: f64,
    inv_sx: f64,
    inv_sy: f64,
    area_mode: bool,
) -> Mat<u8> {
    let cn = src.channels;
    let sw = src.width as i32;
    let sh = src.height as i32;
    let mut xmax = dw;
    let mut xofs = vec![0usize; dw * cn];
    let mut alpha = vec![0i16; dw * cn * 2];
    for dx in 0..dw {
        let (mut sx, mut fx);
        if !area_mode {
            let f = ((dx as f64 + 0.5) * scale_x - 0.5) as f32;
            sx = f.floor() as i32;
            fx = f - sx as f32;
        } else {
            sx = (dx as f64 * scale_x).floor() as i32;
            fx = ((dx + 1) as f64 - f64::from(sx + 1) * inv_sx) as f32;
            fx = if fx <= 0.0 { 0.0 } else { fx - fx.floor() };
        }
        if sx < 0 {
            fx = 0.0;
            sx = 0;
        }
        if sx + 1 >= sw {
            xmax = xmax.min(dx);
            if sx >= sw - 1 {
                fx = 0.0;
                sx = sw - 1;
            }
        }
        let a0 = saturate_i16_f32((1.0 - fx) * COEF_SCALE);
        let a1 = saturate_i16_f32(fx * COEF_SCALE);
        for k in 0..cn {
            let e = dx * cn + k;
            xofs[e] = sx as usize * cn + k;
            alpha[e * 2] = a0;
            alpha[e * 2 + 1] = a1;
        }
    }

    let dwidth = dw * cn;
    let xmax_e = xmax * cn;
    let hresize = |row: &[u8], out: &mut [i32]| {
        for e in 0..dwidth {
            let sx = xofs[e];
            out[e] = if e < xmax_e {
                i32::from(row[sx]) * i32::from(alpha[e * 2]) + i32::from(row[sx + cn]) * i32::from(alpha[e * 2 + 1])
            } else {
                i32::from(row[sx]) * (1 << COEF_BITS)
            };
        }
    };

    let mut dst = Mat::new(dw, dh, cn);
    let mut rows = [vec![0i32; dwidth], vec![0i32; dwidth]];
    let mut prev_sy = [-1i32, -1];
    for dy in 0..dh {
        let (sy, fy);
        if !area_mode {
            let f = ((dy as f64 + 0.5) * scale_y - 0.5) as f32;
            let s = f.floor() as i32;
            sy = s;
            fy = f - s as f32;
        } else {
            let s = (dy as f64 * scale_y).floor() as i32;
            let mut f = ((dy + 1) as f64 - f64::from(s + 1) * inv_sy) as f32;
            f = if f <= 0.0 { 0.0 } else { f - f.floor() };
            sy = s;
            fy = f;
        }
        let b0 = saturate_i16_f32((1.0 - fy) * COEF_SCALE);
        let b1 = saturate_i16_f32(fy * COEF_SCALE);
        let want = [sy.clamp(0, sh - 1), (sy + 1).clamp(0, sh - 1)];
        // znovupoužití už spočtených řádků jako v resizeGeneric_Invoker
        let mut next: [Option<Vec<i32>>; 2] = [None, None];
        for (k, &w) in want.iter().enumerate() {
            if let Some(j) = (0..2).find(|&j| prev_sy[j] == w) {
                next[k] = Some(rows[j].clone());
            }
        }
        for (k, &w) in want.iter().enumerate() {
            rows[k] = match next[k].take() {
                Some(r) => r,
                None => {
                    let mut r = vec![0i32; dwidth];
                    hresize(src.row(w as usize), &mut r);
                    r
                }
            };
            prev_sy[k] = w;
        }
        vresize(&rows[0], &rows[1], b0, b1, dst.row_mut(dy));
    }
    dst
}

/// Svislá interpolace `VResizeLinear<uchar, int, short>`.
///
/// Vektorová větev (`VResizeLinearVec_32s8u`) zaokrouhluje jinak než skalární
/// `FixedPtCast`: posune vstup o 4 bity, vezme horní polovinu součinu a nakonec
/// zaokrouhlí o 2 bity. Proti `cv2` 4.10 (opencv-python, x86-64) sedí tento vzorec
/// pro všechny prvky řádku včetně konce, který není násobkem šířky registru
/// (ověřeno na šířkách 8–690 v tests/fixtures/cv).
fn vresize(s0: &[i32], s1: &[i32], b0: i16, b1: i16, dst: &mut [u8]) {
    let pack = |v: i32| (v >> 4).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    for ((d, &a), &b) in dst.iter_mut().zip(s0).zip(s1) {
        let t0 = (pack(a) * i32::from(b0)) >> 16;
        let t1 = (pack(b) * i32::from(b1)) >> 16;
        let t = i32::from((t0 as i16).wrapping_add(t1 as i16));
        *d = saturate_u8_i32((t + 2) >> 2);
    }
}

/// `cv2.pyrDown` (Gaussovo jádro 5×5, BORDER_REFLECT_101).
pub fn pyr_down(src: &Mat<u8>) -> Mat<u8> {
    let cn = src.channels;
    let dw = src.width.div_ceil(2);
    let dh = src.height.div_ceil(2);
    let dwidth = dw * cn;
    const W: [i32; 5] = [1, 4, 6, 4, 1];
    let tab: Vec<[usize; 5]> = (0..dw)
        .map(|x| {
            std::array::from_fn(|i| border_interpolate(2 * x as isize + i as isize - 2, src.width, Border::Reflect101))
        })
        .collect();
    let hrows: Vec<Vec<i32>> = (0..src.height)
        .map(|y| {
            let row = src.row(y);
            let mut out = vec![0i32; dwidth];
            for (x, t) in tab.iter().enumerate() {
                for c in 0..cn {
                    out[x * cn + c] = (0..5).map(|i| W[i] * i32::from(row[t[i] * cn + c])).sum();
                }
            }
            out
        })
        .collect();
    let mut dst = Mat::new(dw, dh, cn);
    for y in 0..dh {
        let rs: [usize; 5] =
            std::array::from_fn(|i| border_interpolate(2 * y as isize + i as isize - 2, src.height, Border::Reflect101));
        let out = dst.row_mut(y);
        for (e, d) in out.iter_mut().enumerate() {
            let v: i32 = (0..5).map(|i| W[i] * hrows[rs[i]][e]).sum();
            *d = saturate_u8_i32((v + 128) >> 8);
        }
    }
    dst
}
