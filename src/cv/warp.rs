//! Perspektivní transformace: `cv::getPerspectiveTransform`, `cv::warpPerspective`
//! (INTER_LINEAR, BORDER_REPLICATE), `cv::perspectiveTransform` a `cv::fitLine` (DIST_L2).
//!
//! Matice 3×3 jsou řádkově uložené `[f64; 9]` jako v OpenCV.

use super::Mat;

/// Matice perspektivní transformace (řádkově, `m[8]` je obvykle 1).
pub type Matrix3 = [f64; 9];

/// `cv::getPerspectiveTransform(src, dst)` (DECOMP_LU): matice, která zobrazí body `src`
/// na `dst`. Body jsou float32 jako v OpenCV; součiny v pravé části soustavy se počítají
/// ve float32 (`-src.x*dst.x`), soustava 8×8 se řeší Gaussovou eliminací `hal::LU64f`.
pub fn get_perspective_transform(src: &[(f32, f32); 4], dst: &[(f32, f32); 4]) -> Matrix3 {
    let mut a = [[0f64; 8]; 8];
    let mut b = [0f64; 8];
    for i in 0..4 {
        let (sx, sy) = src[i];
        let (dx, dy) = dst[i];
        a[i][0] = f64::from(sx);
        a[i + 4][3] = f64::from(sx);
        a[i][1] = f64::from(sy);
        a[i + 4][4] = f64::from(sy);
        a[i][2] = 1.0;
        a[i + 4][5] = 1.0;
        a[i][6] = f64::from(-(sx * dx));
        a[i][7] = f64::from(-(sy * dx));
        a[i + 4][6] = f64::from(-(sx * dy));
        a[i + 4][7] = f64::from(-(sy * dy));
        b[i] = f64::from(dx);
        b[i + 4] = f64::from(dy);
    }
    let mut m = [0f64; 9];
    // Singulární soustava v OpenCV nechá výsledek nedefinovaný; tady zůstanou nuly.
    if lu_solve(&mut a, &mut b) {
        m[..8].copy_from_slice(&b);
    }
    m[8] = 1.0;
    m
}

/// `LUImpl<double>` z `core/src/matrix_decomp.cpp` pro jednu pravou stranu.
fn lu_solve<const N: usize>(a: &mut [[f64; N]; N], b: &mut [f64; N]) -> bool {
    let eps = f64::EPSILON * 100.0;
    for i in 0..N {
        let mut k = i;
        for j in i + 1..N {
            if a[j][i].abs() > a[k][i].abs() {
                k = j;
            }
        }
        if a[k][i].abs() < eps {
            return false;
        }
        if k != i {
            // OpenCV prohazuje jen sloupce od i dál; sloupce vlevo už se nečtou.
            a.swap(i, k);
            b.swap(i, k);
        }
        let d = -1.0 / a[i][i];
        for j in i + 1..N {
            let (top, bottom) = a.split_at_mut(j);
            let (pivot_row, row) = (&top[i], &mut bottom[0]);
            let alpha = row[i] * d;
            for (x, &p) in row[i + 1..].iter_mut().zip(&pivot_row[i + 1..]) {
                *x += alpha * p;
            }
            b[j] += alpha * b[i];
        }
    }
    for i in (0..N).rev() {
        let mut s = b[i];
        for k in i + 1..N {
            s -= a[i][k] * b[k];
        }
        b[i] = s / a[i][i];
    }
    true
}

/// `cv::invert` matice 3×3 float64 (DECOMP_LU, tj. přes determinant). `None` pro singulární.
pub fn invert3(m: &Matrix3) -> Option<Matrix3> {
    let s = |y: usize, x: usize| m[y * 3 + x];
    let det = s(0, 0) * (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1))
        - s(0, 1) * (s(1, 0) * s(2, 2) - s(1, 2) * s(2, 0))
        + s(0, 2) * (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0));
    if det == 0.0 {
        return None;
    }
    let d = 1.0 / det;
    Some([
        (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1)) * d,
        (s(0, 2) * s(2, 1) - s(0, 1) * s(2, 2)) * d,
        (s(0, 1) * s(1, 2) - s(0, 2) * s(1, 1)) * d,
        (s(1, 2) * s(2, 0) - s(1, 0) * s(2, 2)) * d,
        (s(0, 0) * s(2, 2) - s(0, 2) * s(2, 0)) * d,
        (s(0, 2) * s(1, 0) - s(0, 0) * s(1, 2)) * d,
        (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0)) * d,
        (s(0, 1) * s(2, 0) - s(0, 0) * s(2, 1)) * d,
        (s(0, 0) * s(1, 1) - s(0, 1) * s(1, 0)) * d,
    ])
}

/// Součin matic 3×3 `a @ b` po prvcích v pořadí numpy (bez FMA).
pub fn matmul3(a: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut out = [0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            out[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    out
}

const INTER_BITS: i32 = 5;
const INTER_TAB_SIZE: i32 = 1 << INTER_BITS;
const INTER_REMAP_COEF_BITS: i32 = 15;
const INTER_REMAP_COEF_SCALE: i32 = 1 << INTER_REMAP_COEF_BITS;

/// `BilinearTab_i` z `initInterTab2D(INTER_LINEAR, true)`: váhy čtyř sousedů pro každý
/// z 32×32 zlomků pixelu, součet vždy 32768.
fn bilinear_table() -> &'static [[i32; 4]; (INTER_TAB_SIZE * INTER_TAB_SIZE) as usize] {
    static TABLE: std::sync::OnceLock<[[i32; 4]; (INTER_TAB_SIZE * INTER_TAB_SIZE) as usize]> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let scale = 1.0f32 / INTER_TAB_SIZE as f32;
        let tab1: Vec<[f32; 2]> = (0..INTER_TAB_SIZE)
            .map(|i| {
                let x = i as f32 * scale;
                [1.0 - x, x]
            })
            .collect();
        let mut table = [[0i32; 4]; (INTER_TAB_SIZE * INTER_TAB_SIZE) as usize];
        for i in 0..INTER_TAB_SIZE as usize {
            for j in 0..INTER_TAB_SIZE as usize {
                let e = &mut table[i * INTER_TAB_SIZE as usize + j];
                let mut isum = 0;
                for k1 in 0..2 {
                    for k2 in 0..2 {
                        let v = tab1[i][k1] * tab1[j][k2];
                        // saturate_cast<short>(float)
                        let q = (v * INTER_REMAP_COEF_SCALE as f32).round_ties_even().clamp(-32768.0, 32767.0) as i32;
                        e[k1 * 2 + k2] = q;
                        isum += q;
                    }
                }
                // Korekce součtu: OpenCV hledá maximum mezi prvky (1,1) a dalšími třemi,
                // které už patří následujícímu (ještě nevyplněnému, tedy nulovému) záznamu,
                // takže upravuje vždy prvek (1,1). Nastává jen pro zlomek (0,0).
                let diff = isum - INTER_REMAP_COEF_SCALE;
                if diff != 0 {
                    e[3] -= diff;
                }
            }
        }
        table
    })
}

/// `cv2.warpPerspective(src, m, (dw, dh), flags=INTER_LINEAR, borderMode=BORDER_REPLICATE)`
/// pro `uint8` s libovolným počtem kanálů. `m` je dopředná matice (zdroj → cíl), uvnitř se
/// invertuje stejně jako v OpenCV bez `WARP_INVERSE_MAP`.
pub fn warp_perspective(src: &Mat<u8>, m: &Matrix3, dw: usize, dh: usize) -> Mat<u8> {
    let inv = invert3(m).unwrap_or([0.0; 9]);
    warp_perspective_inverse(src, &inv, dw, dh)
}

/// Jako [`warp_perspective`], ale s inverzní maticí (cíl → zdroj), tj. `WARP_INVERSE_MAP`.
pub fn warp_perspective_inverse(src: &Mat<u8>, m: &Matrix3, dw: usize, dh: usize) -> Mat<u8> {
    let cn = src.channels;
    let mut dst = Mat::new(dw, dh, cn);
    if dw == 0 || dh == 0 || src.width == 0 || src.height == 0 {
        return dst;
    }
    let table = bilinear_table();
    // Rozdělení na bloky jako ve WarpPerspectiveInvoker: souřadnice se počítají od začátku
    // bloku (X0 + M[0]*x1), takže na šířce bloku závisí zaokrouhlení.
    const BLOCK_SZ: usize = 32;
    // Na výšce bloku výsledek nezávisí (řádek vstupuje do výpočtu jako celé číslo).
    let bw0 = (BLOCK_SZ * BLOCK_SZ / (BLOCK_SZ / 2).min(dh)).min(dw);

    let (sw, sh) = (src.width as i32, src.height as i32);
    let sstride = src.stride();
    let clip = |v: i32, n: i32| if v >= 0 { if v < n { v } else { n - 1 } } else { 0 };
    for y in 0..dh {
        let row = dst.row_mut(y);
        let mut x = 0;
        while x < dw {
            let bw = bw0.min(dw - x);
            let yf = y as f64;
            let xf = x as f64;
            let x0 = m[0] * xf + m[1] * yf + m[2];
            let y0 = m[3] * xf + m[4] * yf + m[5];
            let w0 = m[6] * xf + m[7] * yf + m[8];
            for x1 in 0..bw {
                let x1f = x1 as f64;
                let mut w = w0 + m[6] * x1f;
                w = if w != 0.0 { INTER_TAB_SIZE as f64 / w } else { 0.0 };
                let fx = ((x0 + m[0] * x1f) * w).clamp(i32::MIN as f64, i32::MAX as f64);
                let fy = ((y0 + m[3] * x1f) * w).clamp(i32::MIN as f64, i32::MAX as f64);
                let ix = sat_round_i32(fx);
                let iy = sat_round_i32(fy);
                // saturate_cast<short>(X >> INTER_BITS)
                let sx = (ix >> INTER_BITS).clamp(-32768, 32767);
                let sy = (iy >> INTER_BITS).clamp(-32768, 32767);
                let alpha = ((iy & (INTER_TAB_SIZE - 1)) * INTER_TAB_SIZE + (ix & (INTER_TAB_SIZE - 1))) as usize;
                let wt = &table[alpha];
                let sx0 = clip(sx, sw) as usize;
                let sx1 = clip(sx + 1, sw) as usize;
                let sy0 = clip(sy, sh) as usize;
                let sy1 = clip(sy + 1, sh) as usize;
                let r0 = &src.data[sy0 * sstride..];
                let r1 = &src.data[sy1 * sstride..];
                let out = &mut row[(x + x1) * cn..(x + x1 + 1) * cn];
                for (k, o) in out.iter_mut().enumerate() {
                    let v = i32::from(r0[sx0 * cn + k]) * wt[0]
                        + i32::from(r0[sx1 * cn + k]) * wt[1]
                        + i32::from(r1[sx0 * cn + k]) * wt[2]
                        + i32::from(r1[sx1 * cn + k]) * wt[3];
                    *o = ((v + (1 << (INTER_REMAP_COEF_BITS - 1))) >> INTER_REMAP_COEF_BITS).clamp(0, 255) as u8;
                }
            }
            x += bw;
        }
    }
    dst
}

/// `saturate_cast<int>(double)`: zaokrouhlení na nejbližší (při shodě na sudou) se saturací.
#[inline]
fn sat_round_i32(v: f64) -> i32 {
    v.round_ties_even().clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

/// `cv2.perspectiveTransform` pro body float64. OpenCV tuto funkci volá z kódu
/// přeloženého pro AVX2+FMA, kde překladač slučuje první součin se součtem
/// (`fma(x, m0, y*m1) + m2`); stejně se to počítá i tady.
pub fn perspective_transform(points: &[(f64, f64)], m: &Matrix3) -> Vec<(f64, f64)> {
    let eps = f64::from(f32::EPSILON);
    points
        .iter()
        .map(|&(x, y)| {
            let w = x.mul_add(m[6], y * m[7]) + m[8];
            if w.abs() > eps {
                let w = 1.0 / w;
                (
                    (x.mul_add(m[0], y * m[1]) + m[2]) * w,
                    (x.mul_add(m[3], y * m[4]) + m[5]) * w,
                )
            } else {
                (0.0, 0.0)
            }
        })
        .collect()
}

/// `cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)` pro 2D body float32:
/// vrací `(vx, vy, x0, y0)`. Součiny se počítají ve float32, součty ve float64 a úhel
/// přes `atan2`, `cosf` a `sinf` systémové knihovny jako v `fitLine2D_wods`.
pub fn fit_line_l2(points: &[(f32, f32)]) -> [f32; 4] {
    assert!(!points.is_empty(), "fitLine potřebuje aspoň jeden bod");
    let (mut x, mut y, mut x2, mut y2, mut xy) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for &(px, py) in points {
        x += f64::from(px);
        y += f64::from(py);
        x2 += f64::from(px * px);
        y2 += f64::from(py * py);
        xy += f64::from(px * py);
    }
    let w = f64::from(points.len() as f32);
    x /= w;
    y /= w;
    x2 /= w;
    y2 /= w;
    xy /= w;
    let dx2 = x2 - x * x;
    let dy2 = y2 - y * y;
    let dxy = xy - x * y;
    let t = (2.0 * dxy).atan2(dx2 - dy2) as f32 / 2.0;
    [t.cos(), t.sin(), x as f32, y as f32]
}

/// `cv2.copyMakeBorder(src, 0, 0, left, right, cv2.BORDER_CONSTANT, value=value)`.
pub fn pad_columns(src: &Mat<u8>, left: usize, right: usize, value: u8) -> Mat<u8> {
    let cn = src.channels;
    let w = src.width + left + right;
    let mut dst = Mat::filled(w, src.height, cn, value);
    for y in 0..src.height {
        dst.row_mut(y)[left * cn..(left + src.width) * cn].copy_from_slice(src.row(y));
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_sums() {
        let t = bilinear_table();
        assert_eq!(t[0], [32767, 0, 0, 1]);
        for e in t.iter() {
            assert_eq!(e.iter().sum::<i32>(), INTER_REMAP_COEF_SCALE);
        }
    }

    #[test]
    fn identity_warp() {
        let src = Mat::from_vec(5, 4, 1, (0..20u8).collect());
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(warp_perspective(&src, &id, 5, 4).data, src.data);
    }

    #[test]
    fn transform_roundtrip() {
        let src = [(10.0, 20.0), (110.0, 22.0), (109.0, 52.0), (9.0, 50.0)];
        let dst = [(0.0, 0.0), (100.0, 0.0), (100.0, 30.0), (0.0, 30.0)];
        let m = get_perspective_transform(&src, &dst);
        let pts: Vec<(f64, f64)> = src.iter().map(|&(x, y)| (f64::from(x), f64::from(y))).collect();
        for (p, d) in perspective_transform(&pts, &m).iter().zip(dst) {
            assert!((p.0 - f64::from(d.0)).abs() < 1e-9 && (p.1 - f64::from(d.1)).abs() < 1e-9);
        }
    }
}
