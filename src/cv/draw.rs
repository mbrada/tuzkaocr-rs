//! `cv2.line(img, p0, p1, color, thickness)` pro 8-okolí (LINE_8), bez subpixelového posunu.

use super::{Mat, cv_round};

const XY_SHIFT: i64 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// Nakreslí úsečku zadané tloušťky do jednokanálového obrazu (kopie `ThickLine`).
pub fn line(img: &mut Mat<u8>, p0: (i64, i64), p1: (i64, i64), color: u8, thickness: i64) {
    assert_eq!(img.channels, 1);
    assert!(thickness > 1, "tenké čáry upstream nepoužívá");
    let mut p0 = (p0.0 << XY_SHIFT, p0.1 << XY_SHIFT);
    let p1 = (p1.0 << XY_SHIFT, p1.1 << XY_SHIFT);
    let inv = 1.0 / XY_ONE as f64;
    let dx = (p0.0 - p1.0) as f64 * inv;
    let dy = (p1.1 - p0.1) as f64 * inv;
    let r = dx * dx + dy * dy;
    let odd = thickness & 1;
    let thick = thickness << (XY_SHIFT - 1);
    if r.abs() > f64::EPSILON {
        let r = (thick as f64 + odd as f64 * XY_ONE as f64 * 0.5) / r.sqrt();
        let dp = (i64::from(cv_round(dy * r)), i64::from(cv_round(dx * r)));
        let pts = [
            (p0.0 + dp.0, p0.1 + dp.1),
            (p0.0 - dp.0, p0.1 - dp.1),
            (p1.0 - dp.0, p1.1 - dp.1),
            (p1.0 + dp.0, p1.1 + dp.1),
        ];
        fill_convex_poly(img, &pts, color);
    }
    let radius = (thick + (XY_ONE >> 1)) >> XY_SHIFT;
    for _ in 0..2 {
        let center = ((p0.0 + (XY_ONE >> 1)) >> XY_SHIFT, (p0.1 + (XY_ONE >> 1)) >> XY_SHIFT);
        circle_filled(img, center, radius, color);
        p0 = p1;
    }
}

fn hline(img: &mut Mat<u8>, y: i64, x1: i64, x2: i64, color: u8) {
    if x1 > x2 {
        return;
    }
    let row = img.row_mut(y as usize);
    for v in &mut row[x1 as usize..=x2 as usize] {
        *v = color;
    }
}

/// `FillConvexPoly` s `shift = XY_SHIFT`, `line_type = 8`.
fn fill_convex_poly(img: &mut Mat<u8>, v: &[(i64, i64)], color: u8) {
    let npts = v.len();
    let (w, h) = (img.width as i64, img.height as i64);
    let shift = XY_SHIFT;
    let delta = (1i64 << shift) >> 1;
    let delta1 = XY_ONE >> 1;
    let delta2 = XY_ONE >> 1;
    let mut p0 = v[npts - 1];
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].0, v[0].0, v[0].1, v[0].1);
    let mut imin = 0usize;
    for (i, &p) in v.iter().enumerate() {
        if p.1 < ymin {
            ymin = p.1;
            imin = i;
        }
        ymax = ymax.max(p.1);
        xmax = xmax.max(p.0);
        xmin = xmin.min(p.0);
        line2(img, p0, p, color);
        p0 = p;
    }
    let xmin = (xmin + delta) >> shift;
    let xmax = (xmax + delta) >> shift;
    let ymin = (ymin + delta) >> shift;
    let mut ymax = (ymax + delta) >> shift;
    if npts < 3 || xmax < 0 || ymax < 0 || xmin >= w || ymin >= h {
        return;
    }
    ymax = ymax.min(h - 1);

    #[derive(Clone, Copy)]
    struct Edge {
        idx: usize,
        di: usize,
        x: i64,
        dx: i64,
        ye: i64,
    }
    let mut edge = [
        Edge { idx: imin, di: 1, x: -XY_ONE, dx: 0, ye: ymin },
        Edge { idx: imin, di: npts - 1, x: -XY_ONE, dx: 0, ye: ymin },
    ];
    let mut edges = npts as i64;
    let mut y = ymin;
    loop {
        for e in &mut edge {
            if y >= e.ye {
                let mut idx0 = e.idx;
                let di = e.di;
                let mut idx = idx0 + di;
                if idx >= npts {
                    idx -= npts;
                }
                loop {
                    let go = edges > 0;
                    edges -= 1;
                    if !go {
                        break;
                    }
                    let ty = (v[idx].1 + delta) >> shift;
                    if ty > y {
                        let xs = v[idx0].0;
                        let xe = v[idx].0;
                        e.ye = ty;
                        e.dx = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                        e.x = xs;
                        e.idx = idx;
                        break;
                    }
                    idx0 = idx;
                    idx += di;
                    if idx >= npts {
                        idx -= npts;
                    }
                }
            }
        }
        if edges < 0 {
            break;
        }
        if y >= 0 {
            let (left, right) = if edge[0].x > edge[1].x { (1, 0) } else { (0, 1) };
            let mut xx1 = (edge[left].x + delta1) >> XY_SHIFT;
            let mut xx2 = (edge[right].x + delta2) >> XY_SHIFT;
            if xx2 >= 0 && xx1 < w {
                xx1 = xx1.max(0);
                xx2 = xx2.min(w - 1);
                hline(img, y, xx1, xx2, color);
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
        y += 1;
        if y > ymax {
            break;
        }
    }
}

/// `clipLine(Size2l, Point2l&, Point2l&)`.
fn clip_line(size: (i64, i64), p1: &mut (i64, i64), p2: &mut (i64, i64)) -> bool {
    let (right, bottom) = (size.0 - 1, size.1 - 1);
    if size.0 <= 0 || size.1 <= 0 {
        return false;
    }
    let code = |p: (i64, i64)| {
        i32::from(p.0 < 0) + i32::from(p.0 > right) * 2 + i32::from(p.1 < 0) * 4 + i32::from(p.1 > bottom) * 8
    };
    let (mut c1, mut c2) = (code(*p1), code(*p2));
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            p1.0 += ((a - p1.1) as f64 * (p2.0 - p1.0) as f64 / (p2.1 - p1.1) as f64) as i64;
            p1.1 = a;
            c1 = i32::from(p1.0 < 0) + i32::from(p1.0 > right) * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            p2.0 += ((a - p2.1) as f64 * (p2.0 - p1.0) as f64 / (p2.1 - p1.1) as f64) as i64;
            p2.1 = a;
            c2 = i32::from(p2.0 < 0) + i32::from(p2.0 > right) * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                p1.1 += ((a - p1.0) as f64 * (p2.1 - p1.1) as f64 / (p2.0 - p1.0) as f64) as i64;
                p1.0 = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                p2.1 += ((a - p2.0) as f64 * (p2.1 - p1.1) as f64 / (p2.0 - p1.0) as f64) as i64;
                p2.0 = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// `Line2`: úsečka v pevné řádové čárce (XY_SHIFT) pro jednokanálový obraz.
fn line2(img: &mut Mat<u8>, mut pt1: (i64, i64), mut pt2: (i64, i64), color: u8) {
    let (w, h) = (img.width as i64, img.height as i64);
    if !clip_line((w << XY_SHIFT, h << XY_SHIFT), &mut pt1, &mut pt2) {
        return;
    }
    let mut dx = pt2.0 - pt1.0;
    let mut dy = pt2.1 - pt1.1;
    let j: i64 = if dx < 0 { -1 } else { 0 };
    let ax = (dx ^ j) - j;
    let i: i64 = if dy < 0 { -1 } else { 0 };
    let ay = (dy ^ i) - i;
    let (x_step, y_step, ecount);
    if ax > ay {
        dy = (dy ^ j) - j;
        if j != 0 {
            std::mem::swap(&mut pt1, &mut pt2);
        }
        x_step = XY_ONE;
        y_step = dy * XY_ONE / (ax | 1);
        ecount = (pt2.0 - pt1.0) >> XY_SHIFT;
    } else {
        dx = (dx ^ i) - i;
        if i != 0 {
            std::mem::swap(&mut pt1, &mut pt2);
        }
        x_step = dx * XY_ONE / (ay | 1);
        y_step = XY_ONE;
        ecount = (pt2.1 - pt1.1) >> XY_SHIFT;
    }
    pt1.0 += XY_ONE >> 1;
    pt1.1 += XY_ONE >> 1;
    let mut put = |x: i64, y: i64| {
        if 0 <= x && x < w && 0 <= y && y < h {
            img.data[(y * w + x) as usize] = color;
        }
    };
    put((pt2.0 + (XY_ONE >> 1)) >> XY_SHIFT, (pt2.1 + (XY_ONE >> 1)) >> XY_SHIFT);
    let mut ecount = ecount;
    if ax > ay {
        pt1.0 >>= XY_SHIFT;
        while ecount >= 0 {
            put(pt1.0, pt1.1 >> XY_SHIFT);
            pt1.0 += 1;
            pt1.1 += y_step;
            ecount -= 1;
        }
    } else {
        pt1.1 >>= XY_SHIFT;
        while ecount >= 0 {
            put(pt1.0 >> XY_SHIFT, pt1.1);
            pt1.0 += x_step;
            pt1.1 += 1;
            ecount -= 1;
        }
    }
    let _ = x_step;
}

/// `Circle(..., fill=1)`.
fn circle_filled(img: &mut Mat<u8>, center: (i64, i64), radius: i64, color: u8) {
    let (w, h) = (img.width as i64, img.height as i64);
    let (cx, cy) = center;
    let (mut err, mut dx, mut dy, mut plus, mut minus) = (0i64, radius, 0i64, 1i64, (radius << 1) - 1);
    let inside = cx >= radius && cx < w - radius && cy >= radius && cy < h - radius;
    while dx >= dy {
        let (y11, y12, y21, y22) = (cy - dy, cy + dy, cy - dx, cy + dx);
        let (mut x11, mut x12, mut x21, mut x22) = (cx - dx, cx + dx, cx - dy, cx + dy);
        if inside {
            hline(img, y11, x11, x12, color);
            hline(img, y12, x11, x12, color);
            hline(img, y21, x21, x22, color);
            hline(img, y22, x21, x22, color);
        } else if x11 < w && x12 >= 0 && y21 < h && y22 >= 0 {
            x11 = x11.max(0);
            x12 = x12.min(w - 1);
            if (0..h).contains(&y11) {
                hline(img, y11, x11, x12, color);
            }
            if (0..h).contains(&y12) {
                hline(img, y12, x11, x12, color);
            }
            if x21 < w && x22 >= 0 {
                x21 = x21.max(0);
                x22 = x22.min(w - 1);
                if (0..h).contains(&y21) {
                    hline(img, y21, x21, x22, color);
                }
                if (0..h).contains(&y22) {
                    hline(img, y22, x21, x22, color);
                }
            }
        }
        dy += 1;
        err += plus;
        plus += 2;
        let mask = i64::from(err <= 0) - 1;
        err -= minus & mask;
        dx += mask;
        minus -= mask & 2;
    }
}
