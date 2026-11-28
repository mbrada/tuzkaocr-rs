//! `cv::boxFilter` / `cv::blur`.

use super::{Border, Mat, border_interpolate, saturate_u8_i32};

/// Normalizovaný box filtr `kw × kh` pro jednokanálový `uint8` (`cv2.blur`,
/// `cv2.boxFilter(..., normalize=True)`), kotva uprostřed.
pub fn box_filter_u8(src: &Mat<u8>, kw: usize, kh: usize, border: Border) -> Mat<u8> {
    assert_eq!(src.channels, 1);
    let (w, h) = (src.width, src.height);
    let (ax, ay) = ((kw / 2) as isize, (kh / 2) as isize);
    let xmap: Vec<usize> = (0..w + kw - 1)
        .map(|i| border_interpolate(i as isize - ax, w, border))
        .collect();
    // vodorovné součty pro všechny (i okrajové) řádky
    let hsum: Vec<Vec<i32>> = (0..h)
        .map(|y| {
            let row = src.row(y);
            let mut out = vec![0i32; w];
            let mut s: i32 = xmap[..kw].iter().map(|&i| i32::from(row[i])).sum();
            out[0] = s;
            for x in 1..w {
                s += i32::from(row[xmap[x + kw - 1]]) - i32::from(row[xmap[x - 1]]);
                out[x] = s;
            }
            out
        })
        .collect();
    let area = (kw * kh) as i64;
    let mut dst = Mat::new(w, h, 1);
    let ymap: Vec<usize> = (0..h + kh - 1)
        .map(|i| border_interpolate(i as isize - ay, h, border))
        .collect();
    let mut col = vec![0i64; w];
    for &yy in &ymap[..kh] {
        for (c, &v) in col.iter_mut().zip(&hsum[yy]) {
            *c += i64::from(v);
        }
    }
    for y in 0..h {
        if y > 0 {
            let (add, sub) = (&hsum[ymap[y + kh - 1]], &hsum[ymap[y - 1]]);
            for x in 0..w {
                col[x] += i64::from(add[x]) - i64::from(sub[x]);
            }
        }
        for (d, &s) in dst.row_mut(y).iter_mut().zip(&col) {
            *d = saturate_u8_i32(round_div(s, area) as i32);
        }
    }
    dst
}

/// `round(s / area)` se zaokrouhlením na sudou (OpenCV násobí převrácenou hodnotou
/// a `cvRound`; pro lichou plochu shoda nemůže nastat a výsledek je stejný).
fn round_div(s: i64, area: i64) -> i64 {
    let q = s.div_euclid(area);
    let r = s.rem_euclid(area);
    match (2 * r).cmp(&area) {
        std::cmp::Ordering::Less => q,
        std::cmp::Ordering::Greater => q + 1,
        std::cmp::Ordering::Equal => q + (q & 1),
    }
}

/// `cv2.blur(col, (1, k))` pro sloupcový vektor float64 (BORDER_REFLECT_101).
/// Kopíruje průběžný součet `ColumnSum<double, double>` včetně pořadí operací.
pub fn blur_column_f64(src: &[f64], k: usize) -> Vec<f64> {
    let n = src.len();
    assert!(k % 2 == 1 && n > 0);
    let anchor = (k / 2) as isize;
    let rows: Vec<f64> = (0..n + k - 1)
        .map(|i| src[border_interpolate(i as isize - anchor, n, Border::Reflect101)])
        .collect();
    let scale = 1.0 / k as f64;
    let mut sum = 0.0f64;
    for &v in &rows[..k - 1] {
        sum += v;
    }
    let mut out = Vec::with_capacity(n);
    for y in 0..n {
        let s0 = sum + rows[y + k - 1];
        out.push(s0 * scale);
        sum = s0 - rows[y];
    }
    out
}
