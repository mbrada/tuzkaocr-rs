//! Numericky věrné náhrady funkcí numpy 2.x, na kterých závisí upstream.
//!
//! Upstream počítá část postprocessingu ve float32 přes numpy. To má vlastní SIMD
//! implementace `exp`, `sin` a `cos`, které se od `libm` liší o 1–2 ulp, a sčítá
//! párově (pairwise). Bitová shoda s Pythonem vyžaduje přesně tytéž algoritmy.

#![allow(clippy::excessive_precision)]

// Konstanty z numpy/_core/src/umath/npy_simd_data.h a loops_trigonometric.dispatch.cpp.
const MAGIC: f32 = f32::from_bits(0x4b40_0000); // 0x1.8p23: zaokrouhlení na celé číslo
const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b);
const EXP_XMAX: f32 = f32::from_bits(0x42b1_7218); // 88.72283935546875
const EXP_XMIN: f32 = f32::from_bits(0xc2cf_f1b5); // -103.97208404541015625
const EXP_C1: f32 = f32::from_bits(0xbf31_7200);
const EXP_C2: f32 = f32::from_bits(0xb5bf_be8e);
const EXP_P0: f32 = f32::from_bits(0x3f80_0000);
const EXP_P1: f32 = f32::from_bits(0x3f39_cbd5);
const EXP_P2: f32 = f32::from_bits(0x3e7d_4c58);
const EXP_P3: f32 = f32::from_bits(0x3d51_7d8c);
const EXP_P4: f32 = f32::from_bits(0x3bdd_7159);
const EXP_P5: f32 = f32::from_bits(0x3a05_3dd8);
const EXP_Q0: f32 = 1.0;
const EXP_Q1: f32 = f32::from_bits(0xbe8c_6857);
const EXP_Q2: f32 = f32::from_bits(0x3cb0_e832);

const TWO_OVER_PI: f32 = f32::from_bits(0x3f22_f983);
const PIO2_HIGH: f32 = f32::from_bits(0xbfc9_0fd8);
const PIO2_MED: f32 = f32::from_bits(0xb4a8_885a);
const PIO2_LOW: f32 = f32::from_bits(0xa7c2_34c4);
const COS8: f32 = f32::from_bits(0x37cc_730b);
const COS6: f32 = f32::from_bits(0xbab6_036e);
const COS4: f32 = f32::from_bits(0x3d2a_aa9e);
const COS2: f32 = f32::from_bits(0xbf00_0000);
const COS0: f32 = f32::from_bits(0x3f80_0000);
const SIN9: f32 = f32::from_bits(0x363e_9dde);
const SIN7: f32 = f32::from_bits(0xb950_35dd);
const SIN5: f32 = f32::from_bits(0x3c08_88cd);
const SIN3: f32 = f32::from_bits(0xbe2a_aaab);

/// `numpy.exp` pro float32 (jádro `simd_exp_FLOAT` pro AVX2/AVX512F).
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= EXP_XMAX {
        return f32::INFINITY;
    }
    if x <= EXP_XMIN {
        return 0.0;
    }
    let q = (x * LOG2E + MAGIC) - MAGIC;
    let mut r = q.mul_add(EXP_C1, x);
    r = q.mul_add(EXP_C2, r);
    r = q.mul_add(0.0, r);
    let mut num = EXP_P5.mul_add(r, EXP_P4);
    num = num.mul_add(r, EXP_P3);
    num = num.mul_add(r, EXP_P2);
    num = num.mul_add(r, EXP_P1);
    num = num.mul_add(r, EXP_P0);
    let mut den = EXP_Q2.mul_add(r, EXP_Q1);
    den = den.mul_add(r, EXP_Q0);
    let poly = num / den;
    scalef(poly, q)
}

/// `poly * 2^q` stejně jako `fma_scalef_ps` (sčítání exponentů, denormály dělením).
fn scalef(poly: f32, q: f32) -> f32 {
    const MIN_Q: f32 = -125.0;
    if q <= MIN_Q {
        let diff = 0.0 - (q - MIN_Q);
        let shift = diff.round_ties_even() as i32;
        let two_power = if (0..32).contains(&shift) { 1i32 << shift } else { 0 };
        let scaled = add_exponent(poly, MIN_Q);
        scaled / two_power as f32
    } else {
        add_exponent(poly, q)
    }
}

fn add_exponent(poly: f32, q: f32) -> f32 {
    let e = (q.round_ties_even() as i32).wrapping_shl(23);
    f32::from_bits((poly.to_bits() as i32).wrapping_add(e) as u32)
}

/// `numpy.sin` pro float32 (Highway jádro `simd_sincos_f32`).
pub fn sin_f32(x: f32) -> f32 {
    sincos_f32(x, false)
}

/// `numpy.cos` pro float32 (Highway jádro `simd_sincos_f32`).
pub fn cos_f32(x: f32) -> f32 {
    sincos_f32(x, true)
}

fn sincos_f32(x: f32, cos: bool) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let max_cody = if cos { 71476.0625 } else { 117435.992 };
    if x.abs() > max_cody {
        // numpy tu volá libc
        return if cos { x.cos() } else { x.sin() };
    }
    let q = (x * TWO_OVER_PI + MAGIC) - MAGIC;
    let mut r = q.mul_add(PIO2_HIGH, x);
    r = q.mul_add(PIO2_MED, r);
    r = q.mul_add(PIO2_LOW, r);
    let r2 = r * r;

    let mut c = COS8.mul_add(r2, COS6);
    c = c.mul_add(r2, COS4);
    c = c.mul_add(r2, COS2);
    c = c.mul_add(r2, COS0);

    let mut s = SIN9.mul_add(r2, SIN7);
    s = s.mul_add(r2, SIN5);
    s = s.mul_add(r2, SIN3);
    s = s.mul_add(r2, 0.0);
    s = s.mul_add(r, r);

    let mut iq = q.round_ties_even() as i32;
    if cos {
        iq = iq.wrapping_add(1);
    }
    let v = if iq & 1 == 0 { s } else { c };
    if iq & 2 == 2 { 0.0 - v } else { v }
}

/// Sčítání pro float typy tak, jak ho dělá `numpy.add.reduce` (pairwise, bloky po 128,
/// osm průběžných součtů).
pub trait NpFloat:
    Copy
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    const ZERO: Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl NpFloat for f32 {
    const ZERO: Self = 0.0;
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl NpFloat for f64 {
    const ZERO: Self = 0.0;
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// `numpy.sum` jednorozměrného (nebo souvislého) pole.
pub fn sum<T: NpFloat>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        let mut res = T::ZERO;
        for &v in a {
            res = res + v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        sum(&a[..n2]) + sum(&a[n2..])
    }
}

/// `numpy.mean` (součet / počet ve stejném typu).
pub fn mean<T: NpFloat>(a: &[T]) -> T {
    sum(a) / T::from_f64(a.len() as f64)
}

/// `numpy.mean` posloupnosti hodnot (např. Python seznam souřadnic) jako float64.
pub fn mean_f64<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let v: Vec<f64> = values.into_iter().collect();
    mean(&v)
}

fn sort_floats<T: NpFloat>(a: &mut [T]) {
    a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
}

/// `numpy.median` (pole se seřadí na místě). Pro sudý počet průměr dvou prostředních
/// hodnot ve stejném typu.
pub fn median<T: NpFloat>(a: &mut [T]) -> T {
    assert!(!a.is_empty(), "medián prázdného pole");
    sort_floats(a);
    let n = a.len();
    if n % 2 == 1 {
        a[n / 2]
    } else {
        (a[n / 2 - 1] + a[n / 2]) / T::from_f64(2.0)
    }
}

/// `numpy.percentile(a, q)` s lineární interpolací (pole se seřadí na místě).
/// Váha se počítá ve float64 a do typu pole se převádí až při interpolaci,
/// přesně jako `_lerp` v numpy.
pub fn percentile<T: NpFloat>(a: &mut [T], q: f64) -> T {
    assert!(!a.is_empty(), "percentil prázdného pole");
    sort_floats(a);
    let n = a.len();
    let vi = (n - 1) as f64 * (q / 100.0);
    let (lo, hi, gamma) = if vi >= (n - 1) as f64 {
        (n - 1, n - 1, vi + 1.0)
    } else {
        let lo = vi.floor();
        (lo as usize, lo as usize + 1, vi - lo)
    };
    let (a0, b0) = (a[lo], a[hi]);
    let diff = b0 - a0;
    if gamma >= 0.5 {
        b0 - diff * T::from_f64(1.0 - gamma)
    } else {
        a0 + diff * T::from_f64(gamma)
    }
}

/// Histogram hodnot `uint8` pro opakované `numpy.percentile` bez řazení.
/// Celočíselné pole numpy interpoluje ve float64, výsledek je tedy `f64`.
#[derive(Clone, Debug)]
pub struct HistU8 {
    counts: [usize; 256],
    n: usize,
}

impl HistU8 {
    pub fn new(values: impl IntoIterator<Item = u8>) -> Self {
        let mut counts = [0usize; 256];
        let mut n = 0;
        for v in values {
            counts[v as usize] += 1;
            n += 1;
        }
        Self { counts, n }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// k-tá nejmenší hodnota (od nuly).
    fn kth(&self, k: usize) -> u8 {
        let mut seen = 0;
        for (v, &c) in self.counts.iter().enumerate() {
            seen += c;
            if seen > k {
                return v as u8;
            }
        }
        255
    }

    /// `numpy.percentile(a, q)` pro pole `uint8` (lineární interpolace).
    pub fn percentile(&self, q: f64) -> f64 {
        assert!(self.n > 0, "percentil prázdného pole");
        let n = self.n;
        let vi = (n - 1) as f64 * (q / 100.0);
        let (lo, hi, gamma) = if vi >= (n - 1) as f64 {
            (n - 1, n - 1, vi + 1.0)
        } else {
            let lo = vi.floor();
            (lo as usize, lo as usize + 1, vi - lo)
        };
        let a0 = f64::from(self.kth(lo));
        let b0 = f64::from(self.kth(hi));
        let diff = b0 - a0;
        if gamma >= 0.5 { b0 - diff * (1.0 - gamma) } else { a0 + diff * gamma }
    }
}

/// `numpy.quantile(a, q)` – totéž jako [`percentile`] s `q` v intervalu 0..1.
pub fn quantile<T: NpFloat>(a: &mut [T], q: f64) -> T {
    assert!(!a.is_empty(), "kvantil prázdného pole");
    sort_floats(a);
    let n = a.len();
    let vi = (n - 1) as f64 * q;
    let (lo, hi, gamma) = if vi >= (n - 1) as f64 {
        (n - 1, n - 1, vi + 1.0)
    } else {
        let lo = vi.floor();
        (lo as usize, lo as usize + 1, vi - lo)
    };
    let (a0, b0) = (a[lo], a[hi]);
    let diff = b0 - a0;
    if gamma >= 0.5 {
        b0 - diff * T::from_f64(1.0 - gamma)
    } else {
        a0 + diff * T::from_f64(gamma)
    }
}

/// Indexy `numpy.linspace(0, n - 1, k).astype(int)`.
pub fn linspace_indices(n: usize, k: usize) -> Vec<usize> {
    linspace(0.0, (n - 1) as f64, k).into_iter().map(|v| v as usize).collect()
}

/// `numpy.linspace(start, stop, num)` (s koncovým bodem).
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut out: Vec<f64> = if step == 0.0 {
        (0..num).map(|i| (i as f64 / div) * delta + start).collect()
    } else {
        (0..num).map(|i| i as f64 * step + start).collect()
    };
    out[num - 1] = stop;
    out
}

/// `numpy.interp(x, xp, fp)` pro vzestupně seřazené `xp`.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    assert!(n > 0 && n == fp.len());
    if n == 1 {
        return fp[0];
    }
    if x.is_nan() {
        return x;
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x < xp[0] {
        return fp[0];
    }
    // poslední index j s xp[j] <= x
    let j = xp.partition_point(|&v| v <= x) - 1;
    if j == n - 1 {
        return fp[j];
    }
    if x == xp[j] {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut res = slope * (x - xp[j]) + fp[j];
    if res.is_nan() {
        res = slope * (x - xp[j + 1]) + fp[j + 1];
        if res.is_nan() && fp[j] == fp[j + 1] {
            res = fp[j];
        }
    }
    res
}

/// `np.convolve(a, v, mode="same")`.
pub fn convolve_same(a: &[f64], v: &[f64]) -> Vec<f64> {
    let (na, nv) = (a.len(), v.len());
    let full: Vec<f64> = (0..na + nv - 1)
        .map(|k| {
            let lo = k.saturating_sub(nv - 1);
            let hi = k.min(na - 1);
            (lo..=hi).map(|i| a[i] * v[k - i]).sum()
        })
        .collect();
    let (long, short) = (na.max(nv), na.min(nv));
    let off = (short - 1) / 2;
    full[off..off + long].to_vec()
}

/// Pythonovské `round(x)` (zaokrouhlení na sudou) převedené na celé číslo.
pub fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_matches_reference_points() {
        assert_eq!(exp_f32(0.0), 1.0);
        assert!((exp_f32(1.0) - std::f32::consts::E).abs() <= f32::EPSILON * 4.0);
        assert_eq!(exp_f32(100.0), f32::INFINITY);
        assert_eq!(exp_f32(-200.0), 0.0);
    }

    #[test]
    fn sincos_close_to_libm() {
        for i in -200..200 {
            let x = i as f32 * 0.037;
            assert!((sin_f32(x) - x.sin()).abs() < 1e-6, "sin {x}");
            assert!((cos_f32(x) - x.cos()).abs() < 1e-6, "cos {x}");
        }
    }

    #[test]
    fn percentile_and_median() {
        let mut a = [3.0f64, 1.0, 2.0, 8.0];
        assert_eq!(percentile(&mut a, 25.0), 1.75);
        assert_eq!(median(&mut a), 2.5);
        let mut b = [5.0f32];
        assert_eq!(percentile(&mut b, 70.0), 5.0);
    }

    #[test]
    fn linspace_endpoint() {
        assert_eq!(linspace_indices(25, 3), vec![0, 12, 24]);
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn interp_edges() {
        let xp = [0.0, 1.0, 1.0, 3.0];
        let fp = [0.0, 10.0, 20.0, 40.0];
        assert_eq!(interp(-1.0, &xp, &fp), 0.0);
        assert_eq!(interp(1.0, &xp, &fp), 20.0);
        assert_eq!(interp(2.0, &xp, &fp), 30.0);
        assert_eq!(interp(5.0, &xp, &fp), 40.0);
    }
}
