//! Bitově přesné náhrady operací OpenCV 4.10 (balík `opencv-python`), které používá
//! upstream detekce layoutu.
//!
//! Každá funkce kopíruje konkrétní cestu kódu OpenCV včetně zaokrouhlování a pevné
//! řádové čárky (u `resize` i rozdíly mezi SIMD a skalární větví). Shoda se ověřuje
//! testy proti výstupům `cv2` v `tests/fixtures/cv`.

pub mod ccl;
pub mod color;
pub mod draw;
pub mod filter;
pub mod hull;
pub mod morph;
pub mod resize;
pub mod rotate;
pub mod threshold;
pub mod warp;

/// Obraz uložený po řádcích s prokládanými kanály (jako `cv::Mat`).
#[derive(Clone, Debug, PartialEq)]
pub struct Mat<T> {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<T>,
}

impl<T: Copy + Default> Mat<T> {
    pub fn new(width: usize, height: usize, channels: usize) -> Self {
        Self::filled(width, height, channels, T::default())
    }

    pub fn filled(width: usize, height: usize, channels: usize, value: T) -> Self {
        Self {
            width,
            height,
            channels,
            data: vec![value; width * height * channels],
        }
    }

    pub fn from_vec(width: usize, height: usize, channels: usize, data: Vec<T>) -> Self {
        assert_eq!(data.len(), width * height * channels, "délka dat neodpovídá rozměrům");
        Self {
            width,
            height,
            channels,
            data,
        }
    }

    /// Počet prvků na řádek (`width * channels`).
    #[inline]
    pub fn stride(&self) -> usize {
        self.width * self.channels
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[T] {
        let s = self.stride();
        &self.data[y * s..(y + 1) * s]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        let s = self.stride();
        &mut self.data[y * s..(y + 1) * s]
    }

    /// Hodnota prvního kanálu pixelu.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> T {
        self.data[(y * self.width + x) * self.channels]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: T) {
        let i = (y * self.width + x) * self.channels;
        self.data[i] = v;
    }

    /// Výřez `[x0, x0 + w) × [y0, y0 + h)` jako nová matice.
    pub fn crop(&self, x0: usize, y0: usize, w: usize, h: usize) -> Self {
        assert!(x0 + w <= self.width && y0 + h <= self.height, "výřez mimo obraz");
        let cn = self.channels;
        let mut data = Vec::with_capacity(w * h * cn);
        for y in y0..y0 + h {
            data.extend_from_slice(&self.row(y)[x0 * cn..(x0 + w) * cn]);
        }
        Self::from_vec(w, h, cn, data)
    }

    /// Převede prvky jinou funkcí (stejné rozměry).
    pub fn map<U: Copy + Default>(&self, f: impl Fn(T) -> U) -> Mat<U> {
        Mat {
            width: self.width,
            height: self.height,
            channels: self.channels,
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }
}

/// Režimy okrajů OpenCV, které upstream používá.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Border {
    /// `BORDER_REPLICATE`: `aaa|abcd|ddd`
    Replicate,
    /// `BORDER_REFLECT_101` (výchozí): `cb|abcd|cb`
    Reflect101,
}

/// `cv::borderInterpolate`.
pub fn border_interpolate(p: isize, len: usize, border: Border) -> usize {
    let n = len as isize;
    if (0..n).contains(&p) {
        return p as usize;
    }
    match border {
        Border::Replicate => p.clamp(0, n - 1) as usize,
        Border::Reflect101 => {
            if n == 1 {
                return 0;
            }
            let mut p = p;
            loop {
                if p < 0 {
                    p = -p;
                } else {
                    p = n - 1 - (p - n) - 1;
                }
                if (0..n).contains(&p) {
                    return p as usize;
                }
            }
        }
    }
}

/// `cvRound` pro double: zaokrouhlení na nejbližší, při shodě na sudou.
#[inline]
pub fn cv_round(v: f64) -> i32 {
    v.round_ties_even() as i32
}

/// `saturate_cast<uchar>(float)`.
#[inline]
pub fn saturate_u8_f32(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// `saturate_cast<uchar>(int)`.
#[inline]
pub fn saturate_u8_i32(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `cv2.divide(a, b, scale=scale)` pro `uint8` (počítá se ve float32, dělení nulou dává 0).
pub fn divide_scaled(a: &Mat<u8>, b: &Mat<u8>, scale: f64) -> Mat<u8> {
    assert_eq!((a.width, a.height, a.channels), (b.width, b.height, b.channels));
    let s = scale as f32;
    let data = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&x, &y)| if y == 0 { 0 } else { saturate_u8_f32(f32::from(x) * s / f32::from(y)) })
        .collect();
    Mat::from_vec(a.width, a.height, a.channels, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect101() {
        let r: Vec<usize> = (-3..8).map(|p| border_interpolate(p, 5, Border::Reflect101)).collect();
        assert_eq!(r, vec![3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]);
        let r: Vec<usize> = (-2..7).map(|p| border_interpolate(p, 5, Border::Replicate)).collect();
        assert_eq!(r, vec![0, 0, 0, 1, 2, 3, 4, 4, 4]);
    }
}
