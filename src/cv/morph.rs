//! Morfologie s obdélníkovým jádrem (`cv2.dilate`, `cv2.erode`, `cv2.morphologyEx`).
//!
//! Výchozí okraj OpenCV pro morfologii pixely mimo obraz ignoruje. Kotva je
//! `(kw / 2, kh / 2)`, jádro se nezrcadlí ani u dilatace (sudé šířky jsou tedy posunuté
//! stejně jako v OpenCV).

use super::Mat;

fn morph<T: Copy + Default + Ord>(src: &Mat<T>, kw: usize, kh: usize, max: bool) -> Mat<T> {
    assert_eq!(src.channels, 1);
    let (w, h) = (src.width, src.height);
    let pick = |a: T, b: T| if max { a.max(b) } else { a.min(b) };
    let (ax, ay) = ((kw / 2) as isize, (kh / 2) as isize);
    let range = |c: usize, a: isize, k: usize, len: usize| {
        let lo = (c as isize - a).max(0) as usize;
        let hi = ((c as isize - a + k as isize).min(len as isize)) as usize;
        lo..hi
    };
    let mut tmp = Mat::new(w, h, 1);
    for y in 0..h {
        let row = src.row(y);
        let out = tmp.row_mut(y);
        for (x, o) in out.iter_mut().enumerate() {
            let mut r = range(x, ax, kw, w);
            let first = row[r.next().expect("jádro zasahuje do obrazu")];
            *o = r.fold(first, |acc, i| pick(acc, row[i]));
        }
    }
    let mut dst = Mat::new(w, h, 1);
    for y in 0..h {
        let mut r = range(y, ay, kh, h);
        let first = r.next().expect("jádro zasahuje do obrazu");
        dst.row_mut(y).copy_from_slice(tmp.row(first));
        for yy in r {
            let (src_row, dst_row) = (tmp.row(yy).to_vec(), dst.row_mut(y));
            for (d, s) in dst_row.iter_mut().zip(src_row) {
                *d = pick(*d, s);
            }
        }
    }
    dst
}

/// `cv2.dilate(src, np.ones((kh, kw)))` / obdélníkový strukturní prvek `(kw, kh)`.
pub fn dilate<T: Copy + Default + Ord>(src: &Mat<T>, kw: usize, kh: usize) -> Mat<T> {
    morph(src, kw, kh, true)
}

/// `cv2.erode` s obdélníkovým jádrem.
pub fn erode<T: Copy + Default + Ord>(src: &Mat<T>, kw: usize, kh: usize) -> Mat<T> {
    morph(src, kw, kh, false)
}

/// `cv2.morphologyEx(src, cv2.MORPH_OPEN, rect(kw, kh))`.
pub fn open<T: Copy + Default + Ord>(src: &Mat<T>, kw: usize, kh: usize) -> Mat<T> {
    dilate(&erode(src, kw, kh), kw, kh)
}

/// Svislé maximum přes `k` řádků (`scipy.ndimage.grey_dilation(size=(k, 1))`) pro float32.
/// Režim `reflect` dává pro maximum totéž jako ignorování pixelů mimo obraz.
pub fn vertical_max_f32(src: &Mat<f32>, k: usize) -> Mat<f32> {
    assert_eq!(src.channels, 1);
    let (w, h) = (src.width, src.height);
    let a = (k / 2) as isize;
    let mut dst = Mat::new(w, h, 1);
    for y in 0..h {
        let lo = (y as isize - a).max(0) as usize;
        let hi = ((y as isize - a + k as isize).min(h as isize)) as usize;
        let out = dst.row_mut(y);
        out.copy_from_slice(src.row(lo));
        for yy in lo + 1..hi {
            for (o, &v) in out.iter_mut().zip(src.row(yy)) {
                // np.maximum: NaN se šíří, jinak větší hodnota
                if v > *o || v.is_nan() {
                    *o = v;
                }
            }
        }
    }
    dst
}
