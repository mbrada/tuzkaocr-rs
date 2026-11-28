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

/// Převod obrázku z crate `image` na BGR `Mat` jako `cv2.imdecode(..., IMREAD_COLOR)`:
/// šedotónový se zopakuje do tří kanálů a alfa kanál se zahodí. 16bitové hodnoty se
/// převádějí zaokrouhlením `v / 257` (tak to dělá OpenCV u TIFF); PNG načtené přes
/// [`read_bgr`] se zkracuje na horní bajt jako v libpng.
pub fn bgr_from_image(img: &image::DynamicImage) -> Mat<u8> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let data = rgb.into_raw().as_chunks::<3>().0.iter().flat_map(|p| [p[2], p[1], p[0]]).collect();
    Mat::from_vec(w as usize, h as usize, 3, data)
}

/// Načte obrázek ze souboru jako BGR (`cv2.imdecode(..., IMREAD_COLOR)`): formát podle
/// obsahu (PNG, JPEG, TIFF), otočení podle EXIF orientace.
///
/// Bitově stejné pixely jako OpenCV dávají bezeztrátové formáty; JPEG dekóduje crate
/// `image` jinou implementací než libjpeg-turbo v OpenCV, takže se pixely mohou lišit
/// o jednotku jasu.
pub fn read_bgr(path: impl AsRef<std::path::Path>) -> crate::Result<Mat<u8>> {
    use image::{DynamicImage as D, ImageDecoder};
    let path = path.as_ref();
    let io_err = |source: std::io::Error| crate::Error::Io { path: path.to_path_buf(), source };
    let err = |source: image::ImageError| crate::Error::Image { path: path.to_path_buf(), source };
    let reader = image::ImageReader::open(path).map_err(io_err)?.with_guessed_format().map_err(io_err)?;
    let is_png = reader.format() == Some(image::ImageFormat::Png);
    let mut decoder = reader.into_decoder().map_err(err)?;
    let orientation = decoder.orientation().map_err(err)?;
    let mut img = D::from_decoder(decoder).map_err(err)?;
    img.apply_orientation(orientation);
    let wide = matches!(img, D::ImageLuma16(_) | D::ImageLumaA16(_) | D::ImageRgb16(_) | D::ImageRgba16(_));
    if is_png && wide {
        // libpng: png_set_strip_16 (horní bajt)
        let rgb = img.to_rgb16();
        let (w, h) = rgb.dimensions();
        let data = rgb
            .into_raw()
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [(p[2] >> 8) as u8, (p[1] >> 8) as u8, (p[0] >> 8) as u8])
            .collect();
        return Ok(Mat::from_vec(w as usize, h as usize, 3, data));
    }
    Ok(bgr_from_image(&img))
}
