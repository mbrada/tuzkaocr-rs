//! Geometrické pomocné funkce sdílené postprocessingem, pořadím čtení a velkým textem.

use super::{Point, TextLine};
use crate::cv::hull::convex_hull;
use crate::numpy;

/// `max(1.0, asc + desc)` (`_lh`, `_h` v upstreamu).
pub fn line_height(ln: &TextLine) -> f64 {
    (ln.heights.0 + ln.heights.1).max(1.0)
}

/// `float(np.mean([p[1] for p in ln.baseline]))`, pro prázdné účaří 0.
pub fn line_center_y(ln: &TextLine) -> f64 {
    if ln.baseline.is_empty() {
        return 0.0;
    }
    numpy::mean_f64(ln.baseline.iter().map(|p| p.y))
}

/// `(min x, max x)` účaří.
pub fn line_x_range(ln: &TextLine) -> (f64, f64) {
    if ln.baseline.is_empty() {
        return (0.0, 0.0);
    }
    let xs = ln.baseline.iter().map(|p| p.x);
    (xs.clone().fold(f64::INFINITY, f64::min), xs.fold(f64::NEG_INFINITY, f64::max))
}

/// `(min y, max y)` účaří.
pub fn line_y_range(ln: &TextLine) -> (f64, f64) {
    let ys = ln.baseline.iter().map(|p| p.y);
    (ys.clone().fold(f64::INFINITY, f64::min), ys.fold(f64::NEG_INFINITY, f64::max))
}

/// `_geom`: (min x, max x, střed y) účaří.
pub fn geom(ln: &TextLine) -> (f64, f64, f64) {
    let (x0, x1) = line_x_range(ln);
    (x0, x1, line_center_y(ln))
}

/// `_box`: obdélník řádku z účaří a výšek.
pub fn line_box(ln: &TextLine) -> (f64, f64, f64, f64) {
    let (x0, x1, cy) = geom(ln);
    (x0, cy - ln.heights.0, x1, cy + ln.heights.1)
}

/// `_baseline_to_polygon_normal`: obrys řádku posunutím účaří po normále (float32 jako numpy).
pub fn baseline_to_polygon(points: &[Point], asc: f64, desc: f64) -> Vec<Point> {
    let asc = asc.max(1.0);
    let desc = desc.max(1.0);
    if points.len() < 2 {
        let Point { x, y } = points[0];
        let (a, d) = (asc.trunc(), desc.trunc());
        return vec![
            Point::new(x - 2.0, y - a),
            Point::new(x + 2.0, y - a),
            Point::new(x + 2.0, y + d),
            Point::new(x - 2.0, y + d),
        ];
    }
    let pts: Vec<(f32, f32)> = points.iter().map(|p| (p.x as f32, p.y as f32)).collect();
    let n = pts.len();
    let mut diffs: Vec<(f32, f32)> = pts.windows(2).map(|w| (w[1].0 - w[0].0, w[1].1 - w[0].1)).collect();
    diffs.push(diffs[n - 2]);
    let half_pi = std::f64::consts::FRAC_PI_2 as f32;
    let (asc32, desc32) = (asc as f32, desc as f32);
    let mut up = Vec::with_capacity(n);
    let mut down = Vec::with_capacity(n);
    for (p, d) in pts.iter().zip(&diffs) {
        let angle = half_pi + d.1.atan2(d.0);
        let (c, s) = (numpy::cos_f32(angle), numpy::sin_f32(angle));
        up.push((p.0 - c * asc32, p.1 - s * asc32));
        down.push((p.0 + c * desc32, p.1 + s * desc32));
    }
    up.iter()
        .chain(down.iter().rev())
        .map(|&(x, y)| Point::new(f64::from(x.round_ties_even()), f64::from(y.round_ties_even())))
        .collect()
}

/// `_region_hull` / `hull`: konvexní obal obrysů řádků (celočíselné souřadnice).
pub fn region_hull(lines: &[TextLine]) -> Vec<Point> {
    let pts: Vec<Point> = lines.iter().flat_map(|ln| ln.polygon.iter().copied()).collect();
    if pts.len() < 3 {
        return pts;
    }
    let pts32: Vec<(f32, f32)> = pts.iter().map(|p| (p.x as f32, p.y as f32)).collect();
    convex_hull(&pts32)
        .into_iter()
        .map(|(x, y)| Point::new(f64::from(x).trunc(), f64::from(y).trunc()))
        .collect()
}

/// `_resample_baseline`: medián y pro každé x, pak nejvýš `max_pts` rovnoměrně
/// rozložených bodů. Vstupní body musí být v pořadí, v jakém je má upstream
/// (stabilní řazení podle x zachová jejich pořadí).
pub fn resample_baseline(xs: &[f64], ys: &[f64], max_pts: usize) -> Option<Vec<Point>> {
    if xs.is_empty() {
        return None;
    }
    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap());
    let mut ux = Vec::new();
    let mut uy = Vec::new();
    let mut i = 0;
    while i < order.len() {
        let x = xs[order[i]];
        let mut j = i;
        let mut group = Vec::new();
        while j < order.len() && xs[order[j]] == x {
            group.push(ys[order[j]]);
            j += 1;
        }
        ux.push(x);
        uy.push(numpy::median(&mut group));
        i = j;
    }
    let n = ux.len();
    if n < 2 {
        return None;
    }
    let k = (n / 10).min(max_pts).max(2);
    Some(
        numpy::linspace_indices(n, k)
            .into_iter()
            .map(|s| Point::new(ux[s].trunc(), uy[s].round_ties_even()))
            .collect(),
    )
}
