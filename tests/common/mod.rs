//! Pomocné funkce sdílené integračními testy.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use tuzka_engine::cv::Mat;

pub mod pipeline;

pub fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Načte PNG jako `Mat<u8>`: šedotónové jako 1 kanál, barevné v pořadí BGR (jako cv2.imread).
pub fn load_png_u8(path: &Path) -> Mat<u8> {
    let img = image::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    match img {
        image::DynamicImage::ImageLuma8(g) => {
            let (w, h) = g.dimensions();
            Mat::from_vec(w as usize, h as usize, 1, g.into_raw())
        }
        other => {
            let rgb = other.to_rgb8();
            let (w, h) = rgb.dimensions();
            let data = rgb.into_raw().chunks_exact(3).flat_map(|p| [p[2], p[1], p[0]]).collect();
            Mat::from_vec(w as usize, h as usize, 3, data)
        }
    }
}

/// Načte 16bitové šedotónové PNG.
pub fn load_png_u16(path: &Path) -> Mat<u16> {
    let img = image::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let g = img.to_luma16();
    let (w, h) = g.dimensions();
    Mat::from_vec(w as usize, h as usize, 1, g.into_raw())
}

/// Minimální čtečka formátu .npy (little-endian, C pořadí) pro float32/float64.
pub enum Npy {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

pub fn load_npy(path: &Path) -> (Vec<usize>, Npy) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "{} není .npy", path.display());
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12),
    };
    let header = std::str::from_utf8(&bytes[start..start + header_len]).expect("hlavička npy");
    assert!(header.contains("'fortran_order': False"), "jen C pořadí");
    let shape_str = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).expect("shape");
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().expect("rozměr"))
        .collect();
    let data = &bytes[start + header_len..];
    if header.contains("'<f4'") {
        (shape, Npy::F32(data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()))
    } else if header.contains("'<f8'") {
        (shape, Npy::F64(data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()))
    } else {
        panic!("nepodporovaný dtype v {}: {header}", path.display());
    }
}

pub fn load_npy_f32(path: &Path) -> Vec<f32> {
    match load_npy(path).1 {
        Npy::F32(v) => v,
        Npy::F64(_) => panic!("{} není float32", path.display()),
    }
}

pub fn load_npy_f64(path: &Path) -> Vec<f64> {
    match load_npy(path).1 {
        Npy::F64(v) => v,
        Npy::F32(_) => panic!("{} není float64", path.display()),
    }
}

/// CRC-32 (IEEE, jako `zlib.crc32`).
pub fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}
