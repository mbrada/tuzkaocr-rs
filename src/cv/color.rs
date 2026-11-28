//! `cv::cvtColor` pro převody, které upstream používá.

use super::Mat;

// RGB2Gray<uchar> v color_rgb.simd.hpp: koeficienty s posunem 15 bitů.
const BY15: u32 = 3735;
const GY15: u32 = 19235;
const RY15: u32 = 9798;
const SHIFT: u32 = 15;

/// `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` (i pro BGRA).
pub fn bgr_to_gray(src: &Mat<u8>) -> Mat<u8> {
    assert!(src.channels == 3 || src.channels == 4, "očekávám BGR obraz");
    let data = src
        .data
        .chunks_exact(src.channels)
        .map(|p| {
            let v = u32::from(p[0]) * BY15 + u32::from(p[1]) * GY15 + u32::from(p[2]) * RY15;
            ((v + (1 << (SHIFT - 1))) >> SHIFT) as u8
        })
        .collect();
    Mat::from_vec(src.width, src.height, 1, data)
}

/// `cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)`.
pub fn gray_to_bgr(src: &Mat<u8>) -> Mat<u8> {
    assert_eq!(src.channels, 1);
    let data = src.data.iter().flat_map(|&v| [v, v, v]).collect();
    Mat::from_vec(src.width, src.height, 3, data)
}

/// Převod obrázku z crate `image` na BGR `Mat` (jako `cv2.imdecode(..., IMREAD_COLOR)`:
/// šedotónový se zopakuje do tří kanálů, alfa kanál se zahodí).
pub fn bgr_from_image(img: &image::DynamicImage) -> Mat<u8> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let data = rgb.into_raw().chunks_exact(3).flat_map(|p| [p[2], p[1], p[0]]).collect();
    Mat::from_vec(w as usize, h as usize, 3, data)
}
