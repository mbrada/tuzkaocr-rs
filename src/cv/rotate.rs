//! `np.rot90` pro obrazy.

use super::Mat;

/// `np.rot90(img, k)`: otočení o `k × 90°` proti směru hodinových ručiček.
pub fn rot90<T: Copy + Default>(src: &Mat<T>, k: u32) -> Mat<T> {
    let (w, h, cn) = (src.width, src.height, src.channels);
    match k % 4 {
        0 => src.clone(),
        2 => {
            let mut dst = Mat::new(w, h, cn);
            for y in 0..h {
                let s = src.row(h - 1 - y);
                let d = dst.row_mut(y);
                for x in 0..w {
                    let (si, di) = ((w - 1 - x) * cn, x * cn);
                    d[di..di + cn].copy_from_slice(&s[si..si + cn]);
                }
            }
            dst
        }
        k => {
            // výsledek má rozměry h × w; k = 1: dst[i][j] = src[j][w-1-i], k = 3: src[h-1-j][i]
            let mut dst = Mat::new(h, w, cn);
            for i in 0..w {
                let d = dst.row_mut(i);
                for j in 0..h {
                    let (sx, sy) = if k == 1 { (w - 1 - i, j) } else { (i, h - 1 - j) };
                    let si = (sy * w + sx) * cn;
                    d[j * cn..(j + 1) * cn].copy_from_slice(&src.data[si..si + cn]);
                }
            }
            dst
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy() {
        // np.rot90(np.arange(6).reshape(2, 3), k)
        let m = Mat::from_vec(3, 2, 1, (0u8..6).collect());
        assert_eq!(rot90(&m, 1).data, [2, 5, 1, 4, 0, 3]);
        assert_eq!((rot90(&m, 1).width, rot90(&m, 1).height), (2, 3));
        assert_eq!(rot90(&m, 2).data, [5, 4, 3, 2, 1, 0]);
        assert_eq!(rot90(&m, 3).data, [3, 0, 4, 1, 5, 2]);
        assert_eq!(rot90(&rot90(&m, 1), 3), m);
    }
}
