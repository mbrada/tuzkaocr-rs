//! Z map detektoru řádky a regiony – port `tuzkaocr/layout/postprocess.py`.

use super::geom::{
    baseline_to_polygon, line_center_y, line_height, line_x_range, region_hull, resample_baseline,
};
use super::reading_order;
use super::{Point, Region, TextLine};
use crate::cv::{self, Mat};
use crate::numpy;

/// Kanály map detektoru.
pub const CH_ASC: usize = 0;
pub const CH_DESC: usize = 1;
pub const CH_BASE: usize = 2;
pub const CH_END: usize = 3;
pub const CH_SEP: usize = 4;

/// Jeden kanál map `H×W×5` jako samostatná matice.
pub fn channel(maps: &Mat<f32>, c: usize) -> Mat<f32> {
    let data = maps.data.chunks_exact(maps.channels).map(|px| px[c]).collect();
    Mat::from_vec(maps.width, maps.height, 1, data)
}

/// `np.maximum(maps[:, :, 4], 0)`.
pub fn separator_map(maps: &Mat<f32>) -> Mat<f32> {
    channel(maps, CH_SEP).map(|v| if v < 0.0 { 0.0 } else { v })
}

/// `ndi.convolve(x, np.ones((3, 3), np.float32) / 9.0)` (režim `reflect`, součet ve float64).
fn mean3x3(src: &Mat<f32>) -> Mat<f32> {
    let (w, h) = (src.width, src.height);
    let weight = f64::from(1.0f32 / 9.0);
    let clamp = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let mut out = Mat::new(w, h, 1);
    for y in 0..h {
        let rows = [clamp(y as isize - 1, h), y, clamp(y as isize + 1, h)];
        for x in 0..w {
            let cols = [clamp(x as isize - 1, w), x, clamp(x as isize + 1, w)];
            let mut acc = 0.0f64;
            for &yy in &rows {
                let row = src.row(yy);
                for &xx in &cols {
                    acc += weight * f64::from(row[xx]);
                }
            }
            out.data[y * w + x] = acc as f32;
        }
    }
    out
}

/// `_extract_lines`: účaří z mapy účaří po potlačení nemaximálních hodnot.
pub fn extract_lines(maps: &Mat<f32>) -> Vec<TextLine> {
    const THRESHOLD: f32 = 0.25;
    let (w, h) = (maps.width, maps.height);
    let asc_map = cv::morph::vertical_max_f32(&channel(maps, CH_ASC), 5);
    let desc_map = cv::morph::vertical_max_f32(&channel(maps, CH_DESC), 5);
    let base = mean3x3(&channel(maps, CH_BASE));
    let dil = cv::morph::vertical_max_f32(&base, 5);
    let ends = channel(maps, CH_END);
    let eps = 1e-6f32;
    let mut binary = Mat::<u8>::new(w, h, 1);
    let mut any = false;
    for i in 0..w * h {
        let b = base.data[i];
        let nms = if b >= dil.data[i] - eps { b } else { b * 0.0 };
        if nms - ends.data[i] > THRESHOLD {
            binary.data[i] = 1;
            any = true;
        }
    }
    if !any {
        return Vec::new();
    }
    let dilated = cv::morph::dilate(&binary, 3, 3);
    let cc = cv::ccl::connected_components(&dilated);

    // body účaří seskupené podle štítku; uvnitř skupiny v pořadí po řádcích
    let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); cc.count];
    for y in 0..h {
        for x in 0..w {
            if binary.data[y * w + x] != 0 {
                groups[cc.labels.data[y * w + x] as usize].push((x, y));
            }
        }
    }

    let mut lines = Vec::new();
    for pts in groups.iter().filter(|g| !g.is_empty()) {
        if pts.len() <= 5 {
            continue;
        }
        let xs: Vec<f64> = pts.iter().map(|p| p.0 as f64).collect();
        let ys: Vec<f64> = pts.iter().map(|p| p.1 as f64).collect();
        let Some(mut baseline) = resample_baseline(&xs, &ys, 10) else {
            continue;
        };
        let last = baseline.len() - 1;
        if baseline[last].x - baseline[0].x < 5.0 {
            continue;
        }
        baseline[0].x = (baseline[0].x - 2.0).max(0.0);
        baseline[last].x = (baseline[last].x + 2.0).min((w - 1) as f64);
        let mut ascs: Vec<f32> = pts.iter().map(|&(x, y)| asc_map.data[y * w + x].max(0.0)).collect();
        let mut descs: Vec<f32> = pts.iter().map(|&(x, y)| desc_map.data[y * w + x].max(0.0)).collect();
        let asc = f64::from(numpy::percentile(&mut ascs, 50.0));
        let desc = f64::from(numpy::percentile(&mut descs, 50.0));
        let polygon = baseline_to_polygon(&baseline, asc, desc);
        lines.push(TextLine {
            baseline,
            polygon,
            heights: (asc, desc),
            large: false,
        });
    }
    lines
}

fn find(parent: &mut [usize], mut a: usize) -> usize {
    while parent[a] != a {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    a
}

/// Skupiny prvků podle kořene union-findu v pořadí prvního výskytu (jako `defaultdict`).
fn groups_in_order(parent: &mut [usize]) -> Vec<Vec<usize>> {
    let n = parent.len();
    let mut slot: Vec<Option<usize>> = vec![None; n];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        let r = find(parent, i);
        match slot[r] {
            Some(g) => groups[g].push(i),
            None => {
                slot[r] = Some(groups.len());
                groups.push(vec![i]);
            }
        }
    }
    groups
}

/// Maximum výřezu float32 matice.
fn window_max(m: &Mat<f32>, y0: usize, y1: usize, x0: usize, x1: usize) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for y in y0..y1 {
        for &v in &m.row(y)[x0..x1] {
            if v > best {
                best = v;
            }
        }
    }
    best
}

/// `_merge_line_fragments`: spojí kousky jednoho řádku, mezi kterými není oddělovač.
pub fn merge_line_fragments(lines: Vec<TextLine>, sep: &Mat<f32>) -> Vec<TextLine> {
    const GAP_FACTOR: f64 = 1.5;
    const SEP_GATE: f32 = 0.2;
    let n = lines.len();
    if n < 2 {
        return lines;
    }
    let (w, h) = (sep.width as i64, sep.height as i64);
    struct Item {
        x0: f64,
        x1: f64,
        cy: f64,
        h: f64,
    }
    let it: Vec<Item> = lines
        .iter()
        .map(|ln| {
            let (x0, x1) = line_x_range(ln);
            Item {
                x0,
                x1,
                cy: line_center_y(ln),
                h: (ln.heights.0 + ln.heights.1).max(1.0),
            }
        })
        .collect();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| (it[a].cy, it[a].x0).partial_cmp(&(it[b].cy, it[b].x0)).unwrap());
    for ii in 0..n {
        let i = order[ii];
        for &j in &order[ii + 1..] {
            let (a, b) = (&it[i], &it[j]);
            if b.cy - a.cy > a.h.max(b.h) {
                break;
            }
            let hh = 0.5 * (a.h + b.h);
            if (a.cy - b.cy).abs() > 0.6 * hh {
                continue;
            }
            let (lo, hi) = if a.x0 <= b.x0 { (a, b) } else { (b, a) };
            let gap = hi.x0 - lo.x1;
            if gap < -0.5 * hh || gap > GAP_FACTOR * hh {
                continue;
            }
            let gx0 = lo.x1.min(hi.x0).trunc() as i64;
            let gx1 = (lo.x1.max(hi.x0) + 1.0).trunc() as i64;
            let cy = (0.5 * (a.cy + b.cy)).trunc() as i64;
            let half = (0.5 * hh).trunc() as i64;
            let (ry0, ry1) = ((cy - half).max(0), (cy + half + 1).min(h));
            let (gx0, gx1) = (gx0.max(0), gx1.min(w));
            if gx1 > gx0
                && ry1 > ry0
                && window_max(sep, ry0 as usize, ry1 as usize, gx0 as usize, gx1 as usize) > SEP_GATE
            {
                continue;
            }
            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
            parent[ri] = rj;
        }
    }

    let groups = groups_in_order(&mut parent);
    let mut lines: Vec<Option<TextLine>> = lines.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(groups.len());
    for grp in groups {
        if grp.len() == 1 {
            out.push(lines[grp[0]].take().expect("řádek použit jednou"));
            continue;
        }
        let (xs, ys): (Vec<f64>, Vec<f64>) = grp
            .iter()
            .flat_map(|&g| lines[g].as_ref().unwrap().baseline.iter().map(|p| (p.x, p.y)))
            .unzip();
        let Some(bl) = resample_baseline(&xs, &ys, 10) else {
            // max() vrací první z nejširších
            let mut best = grp[0];
            for &g in &grp[1..] {
                if it[g].x1 - it[g].x0 > it[best].x1 - it[best].x0 {
                    best = g;
                }
            }
            out.push(lines[best].take().unwrap());
            continue;
        };
        let asc = numpy::mean_f64(grp.iter().map(|&g| lines[g].as_ref().unwrap().heights.0));
        let desc = numpy::mean_f64(grp.iter().map(|&g| lines[g].as_ref().unwrap().heights.1));
        let polygon = baseline_to_polygon(&bl, asc, desc);
        out.push(TextLine {
            baseline: bl,
            polygon,
            heights: (asc, desc),
            large: false,
        });
    }
    out
}

/// `_separator_penalty`: průměrná síla oddělovače podél účaří posunutého o `shift`.
fn separator_penalty(baseline: &[Point], shift: f64, x1: f64, x2: f64, sep: &Mat<f32>) -> f64 {
    let (w, h) = (sep.width as i64, sep.height as i64);
    let dy = numpy::py_round(shift);
    let pts: Vec<(i64, i64)> = baseline
        .iter()
        .map(|p| (p.x as i32 as i64, (i64::from(p.y as i32) + dy).clamp(0, h - 1)))
        .collect();
    let px_min = pts.iter().map(|p| p.0).min().unwrap();
    let px_max = pts.iter().map(|p| p.0).max().unwrap();
    let py_min = pts.iter().map(|p| p.1).min().unwrap();
    let py_max = pts.iter().map(|p| p.1).max().unwrap();
    let x_min = (px_min.min(x1 as i64) - 2).max(0);
    let x_max = (px_max.max(x2 as i64) + 2).min(w);
    let y_min = (py_min - 1).max(0);
    let y_max = (py_max + 2).min(h);
    if x_max - x_min < 2 || y_max - y_min < 2 {
        return 0.0;
    }
    let (cw, ch) = ((x_max - x_min) as usize, (y_max - y_min) as usize);
    let mut mask = Mat::<u8>::new(cw, ch, 1);
    for k in 0..pts.len().saturating_sub(1) {
        let a = (pts[k].0 - x_min, pts[k].1 - y_min);
        let b = (pts[k + 1].0 - x_min, pts[k + 1].1 - y_min);
        cv::draw::line(&mut mask, a, b, 1, 3);
    }
    let xs0 = (x1 as i64 - x_min).max(0);
    let xs1 = (cw as i64).min(x2 as i64 - x_min);
    if xs1 <= xs0 {
        return 0.0;
    }
    let (xs0, xs1) = (xs0 as usize, xs1 as usize);
    let mut prod = Vec::with_capacity(ch * (xs1 - xs0));
    for y in 0..ch {
        let srow = &sep.row(y_min as usize + y)[x_min as usize..x_max as usize];
        let mrow = mask.row(y);
        for x in xs0..xs1 {
            prod.push(f32::from(mrow[x]) * srow[x]);
        }
    }
    f64::from(numpy::sum(&prod)) / (x2 - x1).max(1.0)
}

/// `_pair_penalty`: síla oddělovače mezi dvěma řádky nad sebou.
fn pair_penalty(li: &TextLine, lj: &TextLine, sep: &Mat<f32>) -> f64 {
    let (ai0, ai1) = line_x_range(li);
    let (aj0, aj1) = line_x_range(lj);
    let x1 = ai0.max(aj0);
    let x2 = ai1.min(aj1);
    if x2 - x1 <= 5.0 {
        return 1.0;
    }
    let (p1, p2) = if line_center_y(li) < line_center_y(lj) {
        (
            separator_penalty(&li.baseline, li.heights.1, x1, x2, sep),
            separator_penalty(&lj.baseline, -lj.heights.0, x1, x2, sep),
        )
    } else {
        (
            separator_penalty(&li.baseline, -li.heights.0, x1, x2, sep),
            separator_penalty(&lj.baseline, lj.heights.1, x1, x2, sep),
        )
    };
    p1.max(p2)
}

/// Stabilní řazení řádků podle středu účaří.
pub fn sort_by_center_y(lines: &mut [TextLine]) {
    lines.sort_by(|a, b| line_center_y(a).partial_cmp(&line_center_y(b)).unwrap());
}

/// `_cluster_regions`: řádky nad sebou bez oddělovače mezi nimi tvoří region.
fn cluster_regions(lines: Vec<TextLine>, sep: &Mat<f32>) -> Vec<Vec<TextLine>> {
    const PARAGRAPH_THRESHOLD: f64 = 0.25;
    let n = lines.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![lines];
    }
    let mut sorted = lines;
    sort_by_center_y(&mut sorted);
    let cys: Vec<f64> = sorted.iter().map(line_center_y).collect();
    let xr: Vec<(f64, f64)> = sorted.iter().map(line_x_range).collect();
    let mut tot_h: Vec<f64> = sorted.iter().map(line_height).collect();
    let max_vgap = 3.0 * numpy::median(&mut tot_h);
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        let (xi0, xi1) = xr[i];
        for j in i + 1..n {
            if cys[j] - cys[i] > max_vgap {
                break;
            }
            let (xj0, xj1) = xr[j];
            if xi1.min(xj1) - xi0.max(xj0) <= 5.0 {
                continue;
            }
            if pair_penalty(&sorted[i], &sorted[j], sep) < PARAGRAPH_THRESHOLD {
                let (ra, rb) = (find(&mut parent, i), find(&mut parent, j));
                if ra != rb {
                    parent[ra] = rb;
                }
            }
        }
    }
    let groups = groups_in_order(&mut parent);
    let mut slots: Vec<Option<TextLine>> = sorted.into_iter().map(Some).collect();
    groups
        .into_iter()
        .map(|g| g.into_iter().map(|i| slots[i].take().unwrap()).collect())
        .collect()
}

/// `_column_order`: pořadí řádků regionu, který obsahuje víc sloupců (rukopisy).
fn column_order(group: &[TextLine]) -> Option<Vec<usize>> {
    if group.len() < 6 {
        return None;
    }
    let xr: Vec<(f64, f64)> = group.iter().map(line_x_range).collect();
    let x0 = xr.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
    let x1 = xr.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
    let width = x1 - x0;
    if width < 40.0 {
        return None;
    }
    let mut heights: Vec<f64> = group.iter().map(line_height).collect();
    let median_h = numpy::median(&mut heights);
    let spanning: Vec<bool> = xr.iter().map(|r| r.1 - r.0 > 0.7 * width).collect();
    let narrow: Vec<usize> = (0..group.len()).filter(|&i| !spanning[i]).collect();
    if narrow.len() < 6 {
        return None;
    }

    let mut ys: Vec<(f64, f64, usize)> = narrow
        .iter()
        .map(|&i| {
            let (a, b) = super::geom::line_y_range(&group[i]);
            (a, b, i)
        })
        .collect();
    ys.sort_by(|a, b| (a.0, a.1).partial_cmp(&(b.0, b.1)).unwrap());
    let mut overlapping = vec![false; group.len()];
    for a in 0..ys.len() {
        for b in a + 1..ys.len() {
            if ys[b].0 > ys[a].1 {
                break;
            }
            overlapping[ys[a].2] = true;
            overlapping[ys[b].2] = true;
        }
    }
    let n_overlap = overlapping.iter().filter(|&&v| v).count();
    if (n_overlap as f64) < 0.6 * narrow.len() as f64 {
        return None;
    }

    let center = |i: usize| 0.5 * (xr[i].0 + xr[i].1);
    let mut centers: Vec<(f64, usize)> = narrow.iter().map(|&i| (center(i), i)).collect();
    centers.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let gap_thr = (1.5 * median_h).max(0.08 * width);
    let mut clusters: Vec<Vec<(f64, usize)>> = vec![vec![centers[0]]];
    for &c in &centers[1..] {
        if c.0 - clusters.last().unwrap().last().unwrap().0 > gap_thr {
            clusters.push(Vec::new());
        }
        clusters.last_mut().unwrap().push(c);
    }
    let min_size = 3f64.max(0.15 * narrow.len() as f64);
    clusters.retain(|c| c.len() as f64 >= min_size);
    if clusters.len() < 2 {
        return None;
    }
    let mut col_idx: Vec<Option<usize>> = vec![None; group.len()];
    for (ci, cl) in clusters.iter().enumerate() {
        for &(_, i) in cl {
            col_idx[i] = Some(ci);
        }
    }
    let assigned = col_idx.iter().filter(|c| c.is_some()).count();
    if (assigned as f64) < 0.8 * narrow.len() as f64 {
        return None;
    }
    let spans: Vec<(f64, f64)> = clusters
        .iter()
        .map(|cl| {
            let lo = cl.iter().map(|&(_, i)| xr[i].0).fold(f64::INFINITY, f64::min);
            let hi = cl.iter().map(|&(_, i)| xr[i].1).fold(f64::NEG_INFINITY, f64::max);
            (lo, hi)
        })
        .collect();
    for w in spans.windows(2) {
        let ((a0, a1), (b0, b1)) = (w[0], w[1]);
        let inter = (a1.min(b1) - b0.max(a0)).max(0.0);
        if inter > 0.4 * (a1 - a0).min(b1 - b0).max(1.0) {
            return None;
        }
    }
    let cluster_means: Vec<f64> = clusters.iter().map(|cl| numpy::mean_f64(cl.iter().map(|c| c.0))).collect();
    let col_of = |i: usize| -> usize {
        if let Some(c) = col_idx[i] {
            return c;
        }
        let c = center(i);
        let mut best = 0;
        for ci in 1..clusters.len() {
            if (cluster_means[ci] - c).abs() < (cluster_means[best] - c).abs() {
                best = ci;
            }
        }
        best
    };

    let mut ordered_y: Vec<usize> = (0..group.len()).collect();
    ordered_y.sort_by(|&a, &b| line_center_y(&group[a]).partial_cmp(&line_center_y(&group[b])).unwrap());
    let mut band = 0i64;
    let mut key: Vec<(i64, i64, f64)> = vec![(0, 0, 0.0); group.len()];
    for &i in &ordered_y {
        let cy = line_center_y(&group[i]);
        if spanning[i] {
            band += 1;
            key[i] = (band, -1, cy);
            band += 1;
        } else {
            key[i] = (band, col_of(i) as i64, cy);
        }
    }
    let mut out: Vec<usize> = (0..group.len()).collect();
    out.sort_by(|&a, &b| key[a].partial_cmp(&key[b]).unwrap());
    Some(out)
}

/// `_assemble_regions`.
fn assemble_regions(groups: Vec<Vec<TextLine>>, column_split: bool) -> Vec<Region> {
    let mut regions = Vec::new();
    for group in groups {
        if group.is_empty() {
            continue;
        }
        let ordered: Vec<TextLine> = match column_split.then(|| column_order(&group)).flatten() {
            Some(order) => {
                let mut slots: Vec<Option<TextLine>> = group.into_iter().map(Some).collect();
                order.into_iter().map(|i| slots[i].take().unwrap()).collect()
            }
            None => {
                let mut g = group;
                sort_by_center_y(&mut g);
                g
            }
        };
        let polygon = region_hull(&ordered);
        regions.push(Region { lines: ordered, polygon });
    }
    regions
}

/// `_split_bridged_columns`: rozdělí region přes dva sloupce podél svislého oddělovače.
fn split_bridged_columns(region: Region, sep: &Mat<f32>) -> Vec<Region> {
    const MIN_SIDE_LINES: usize = 3;
    const MAX_BRIDGE_FRAC: f64 = 0.25;
    let lines = &region.lines;
    let (w, h) = (sep.width as i64, sep.height as i64);
    if lines.len() < 2 * MIN_SIDE_LINES {
        return vec![region];
    }
    let xr: Vec<(f64, f64)> = lines.iter().map(line_x_range).collect();
    let xmin = xr.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
    let xmax = xr.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
    let ys = lines.iter().flat_map(|ln| ln.baseline.iter().map(|p| p.y));
    let ymin = ys.clone().fold(f64::INFINITY, f64::min);
    let ymax = ys.fold(f64::NEG_INFINITY, f64::max);
    let width = xmax - xmin;
    if width < 0.55 * w as f64 || width < 2.0 {
        return vec![region];
    }
    let (y0, y1) = ((ymin as i64).max(0), (ymax as i64 + 1).min(h));
    let (cx0, cx1) = ((xmin as i64).max(0), (xmax as i64 + 1).min(w));
    if y1 - y0 < 2 || cx1 - cx0 < 4 {
        return vec![region];
    }
    // sep[y0:y1, cx0:cx1].sum(axis=0): po sloupcích, postupně přes řádky
    let ncols = (cx1 - cx0) as usize;
    let mut prof: Vec<f32> = sep.row(y0 as usize)[cx0 as usize..cx1 as usize].to_vec();
    for y in y0 + 1..y1 {
        for (p, &v) in prof.iter_mut().zip(&sep.row(y as usize)[cx0 as usize..cx1 as usize]) {
            *p += v;
        }
    }
    let lo = (0.25 * ncols as f64) as usize;
    let hi = (0.75 * ncols as f64) as usize;
    if hi < lo + 2 {
        return vec![region];
    }
    let mut gi = lo;
    for i in lo..hi {
        if prof[i] > prof[gi] {
            gi = i;
        }
    }
    let peak = f64::from(prof[gi]);
    let med = f64::from(numpy::median(&mut prof.clone())) + 1e-6;
    let col_h = (y1 - y0) as f64;
    if peak < 0.12 * col_h || peak < 4.0 * med {
        return vec![region];
    }
    let g = (cx0 + gi as i64) as f64;
    let margin = 0.02 * width;
    let mut side = vec![0u8; lines.len()];
    let (mut nl, mut nr, mut nb) = (0, 0, 0);
    for (i, &(a, b)) in xr.iter().enumerate() {
        if b <= g + margin {
            side[i] = 0;
            nl += 1;
        } else if a >= g - margin {
            side[i] = 1;
            nr += 1;
        } else {
            side[i] = 2;
            nb += 1;
        }
    }
    if nl < MIN_SIDE_LINES || nr < MIN_SIDE_LINES || nb as f64 > MAX_BRIDGE_FRAC * lines.len() as f64 {
        return vec![region];
    }
    let mut buckets: [Vec<TextLine>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (ln, s) in region.lines.into_iter().zip(side) {
        buckets[s as usize].push(ln);
    }
    buckets
        .into_iter()
        .filter(|g| !g.is_empty())
        .map(|mut g| {
            sort_by_center_y(&mut g);
            let polygon = region_hull(&g);
            Region { lines: g, polygon }
        })
        .collect()
}

/// `_region_bbox`.
fn region_bbox(r: &Region) -> (f64, f64, f64, f64) {
    let pts: Vec<Point> = if !r.polygon.is_empty() {
        r.polygon.clone()
    } else {
        r.lines.iter().flat_map(|ln| ln.polygon.iter().copied()).collect()
    };
    if pts.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let xs = pts.iter().map(|p| p.x);
    let ys = pts.iter().map(|p| p.y);
    (
        xs.clone().fold(f64::INFINITY, f64::min),
        ys.clone().fold(f64::INFINITY, f64::min),
        xs.fold(f64::NEG_INFINITY, f64::max),
        ys.fold(f64::NEG_INFINITY, f64::max),
    )
}

/// `_order_regions`: základní pořadí čtení (pásy podle y, uvnitř sloupce podle x).
/// Vrací permutaci indexů.
pub fn order_regions_basic(regions: &[&Region]) -> Vec<usize> {
    if regions.is_empty() {
        return Vec::new();
    }
    let bboxes: Vec<(f64, f64, f64, f64)> = regions.iter().map(|r| region_bbox(r)).collect();
    let mut order: Vec<usize> = (0..regions.len()).collect();
    order.sort_by(|&a, &b| bboxes[a].1.partial_cmp(&bboxes[b].1).unwrap());
    let mut bands: Vec<Vec<usize>> = Vec::new();
    for i in order {
        let (y0, y1) = (bboxes[i].1, bboxes[i].3);
        let mut placed = false;
        for band in bands.iter_mut() {
            let by0 = band.iter().map(|&k| bboxes[k].1).fold(f64::INFINITY, f64::min);
            let by1 = band.iter().map(|&k| bboxes[k].3).fold(f64::NEG_INFINITY, f64::max);
            let ov = y1.min(by1) - y0.max(by0);
            if ov > 0.5 * (y1 - y0).min(by1 - by0).max(1.0) {
                band.push(i);
                placed = true;
                break;
            }
        }
        if !placed {
            bands.push(vec![i]);
        }
    }
    let mut out = Vec::with_capacity(regions.len());
    for mut band in bands {
        let mut widths: Vec<f64> = band.iter().map(|&i| bboxes[i].2 - bboxes[i].0).collect();
        widths.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_w = widths[widths.len() / 2].max(1.0);
        let cx = |i: usize| (bboxes[i].0 + bboxes[i].2) / 2.0;
        let mut by_x = band.clone();
        by_x.sort_by(|&a, &b| cx(a).partial_cmp(&cx(b)).unwrap());
        let mut col_of = std::collections::HashMap::new();
        let mut col = 0usize;
        let mut prev: Option<f64> = None;
        for &i in &by_x {
            let c = cx(i);
            if let Some(p) = prev
                && c - p > 0.5 * med_w
            {
                col += 1;
            }
            col_of.insert(i, col);
            prev = Some(c);
        }
        band.sort_by(|&a, &b| (col_of[&a], bboxes[a].1).partial_cmp(&(col_of[&b], bboxes[b].1)).unwrap());
        out.extend(band);
    }
    out
}

/// Seřadí regiony podle permutace.
pub fn permute(regions: Vec<Region>, order: &[usize]) -> Vec<Region> {
    let mut slots: Vec<Option<Region>> = regions.into_iter().map(Some).collect();
    order.iter().map(|&i| slots[i].take().expect("permutace")).collect()
}

/// `order_page_regions`.
pub fn order_page_regions(
    regions: Vec<Region>,
    sep: &Mat<f32>,
    gray: Option<&Mat<u8>>,
    columns: bool,
) -> Vec<Region> {
    if columns {
        return reading_order::order_page(regions, sep, gray);
    }
    let refs: Vec<&Region> = regions.iter().collect();
    let order = order_regions_basic(&refs);
    permute(regions, &order)
}

/// `maps_to_regions`: celý postprocessing map na regiony v pořadí čtení.
pub fn maps_to_regions(maps: &Mat<f32>, gray: Option<&Mat<u8>>, column_split: bool, columns: bool) -> Vec<Region> {
    let lines = extract_lines(maps);
    if lines.is_empty() {
        return Vec::new();
    }
    let sep = separator_map(maps);
    let lines = merge_line_fragments(lines, &sep);
    let groups = cluster_regions(lines, &sep);
    let regions = assemble_regions(groups, column_split);
    let regions: Vec<Region> = regions.into_iter().flat_map(|r| split_bridged_columns(r, &sep)).collect();
    order_page_regions(regions, &sep, gray, columns)
}
