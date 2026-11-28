//! Prahování (`cv2.threshold` s Otsuovou metodou, `cv2.adaptiveThreshold`).

use super::filter::box_filter_u8;
use super::{Border, Mat};

/// Otsuův práh obrazu `uint8` (`getThreshVal_Otsu`).
pub fn otsu_threshold(src: &Mat<u8>) -> u8 {
    let mut h = [0u32; 256];
    for &v in &src.data {
        h[v as usize] += 1;
    }
    let scale = 1.0 / src.data.len() as f64;
    let mut mu = 0.0f64;
    for (i, &c) in h.iter().enumerate() {
        mu += i as f64 * f64::from(c);
    }
    mu *= scale;
    let (mut mu1, mut q1) = (0.0f64, 0.0f64);
    let (mut max_sigma, mut max_val) = (0.0f64, 0u8);
    let eps = f64::from(f32::EPSILON);
    for (i, &c) in h.iter().enumerate() {
        let p_i = f64::from(c) * scale;
        mu1 *= q1;
        q1 += p_i;
        let q2 = 1.0 - q1;
        if q1.min(q2) < eps || q1.max(q2) > 1.0 - eps {
            continue;
        }
        mu1 = (mu1 + i as f64 * p_i) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i as u8;
        }
    }
    max_val
}

/// `cv2.adaptiveThreshold(src, max_value, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, block, delta)`.
pub fn adaptive_threshold_mean_inv(src: &Mat<u8>, max_value: u8, block: usize, delta: f64) -> Mat<u8> {
    let mean = box_filter_u8(src, block, block, Border::Replicate);
    let idelta = delta.floor() as i32;
    let data = src
        .data
        .iter()
        .zip(&mean.data)
        .map(|(&s, &m)| if i32::from(s) - i32::from(m) <= -idelta { max_value } else { 0 })
        .collect();
    Mat::from_vec(src.width, src.height, 1, data)
}
