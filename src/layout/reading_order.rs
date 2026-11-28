//! Pořadí čtení po sloupcích – port `tuzkaocr/layout/reading_order.py`.

use super::geom::{line_center_y, line_height, line_x_range, region_hull};
use super::postprocess::{order_regions_basic, permute};
use super::{Region, TextLine};
use crate::cv::{self, Mat};
use crate::numpy;

const SHRINK: f64 = 0.35;
const SHRINK_Y: f64 = 0.3;
const RULE_SPAN: f64 = 0.6;
const RULE_MIN_LEN: f64 = 0.1;
const RULE_THR: f32 = 0.3;
const RULE_INNER_SPAN: f64 = 0.4;
const RULE_CHAIN_DY: f64 = 0.4;
const RULE_CHAIN_DX: f64 = 1.5;
const RULE_GUTTER_DX: f64 = 5.0;
const RULE_WAVE: usize = 3;
const ROW_DY: f64 = 0.8;
const SINGLE_LINE_STRIP: f64 = 2.0;
const TEXT_PAGE: f64 = 0.9;
const ORPHAN_MAX_LINES: usize = 2;
const ORPHAN_PITCH: f64 = 1.6;
const ORPHAN_ALIGN: f64 = 0.6;
const ORPHAN_LH: (f64, f64) = (0.8, 1.25);
const INDENT: f64 = 0.3;
const LARGE: f64 = 3.0;

/// Vodorovná linka: (y, x0, x1).
type Rule = (f64, f64, f64);

fn median_f64(mut v: Vec<f64>) -> f64 {
    numpy::median(&mut v)
}

fn baselines(r: &Region) -> Vec<f64> {
    if r.lines.is_empty() {
        return vec![0.0];
    }
    r.lines.iter().map(line_center_y).collect()
}

fn line_band(ln: &TextLine) -> (f64, f64) {
    let cy = line_center_y(ln);
    (cy - ln.heights.0, cy + ln.heights.1)
}

fn bbox(r: &Region) -> (f64, f64, f64, f64) {
    let pts: Vec<_> = if r.lines.is_empty() {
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

fn gaps(intervals: &[(f64, f64)], lo: f64) -> Vec<(f64, f64)> {
    let mut sorted = intervals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut out = Vec::new();
    let mut cur = lo;
    for (a, b) in sorted {
        if a > cur {
            out.push((cur, a));
        }
        cur = cur.max(b);
    }
    out
}

fn segments_to_rules(segs: &[Rule], lh: f64, chain_dx: f64) -> Vec<Rule> {
    let mut segs = segs.to_vec();
    segs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let mut chains: Vec<Rule> = Vec::new();
    for (y, x0, x1) in segs {
        match chains
            .iter_mut()
            .find(|c| (c.0 - y).abs() <= RULE_CHAIN_DY * lh && x0 - c.2 <= chain_dx * lh)
        {
            Some(c) => {
                c.0 = 0.5 * (c.0 + y);
                c.2 = c.2.max(x1);
            }
            None => chains.push((y, x0, x1)),
        }
    }
    chains
}

fn long_runs(binary: &Mat<u8>, lh: f64) -> Vec<Rule> {
    let k = 15usize.max((RULE_MIN_LEN * binary.width as f64) as usize);
    let opened = cv::morph::open(binary, k, 1);
    let cc = cv::ccl::connected_components(&opened);
    cc.stats[1..]
        .iter()
        .filter(|s| s.width >= k && s.height as f64 <= 3f64.max(0.6 * lh))
        .map(|s| (s.y as f64 + s.height as f64 / 2.0, s.x as f64, (s.x + s.width) as f64))
        .collect()
}

/// `np.polyfit(x, y, 1)` (nejmenší čtverce; numpy řeší přes SVD, výsledek se liší
/// nejvýš v posledních bitech).
fn polyfit1(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
    }
    let slope = if sxx == 0.0 { 0.0 } else { sxy / sxx };
    (slope, my - slope * mx)
}

struct Profile {
    rule: Rule,
    slope: f64,
    intercept: f64,
}

fn profile_rule(
    binary: &Mat<u8>,
    labels: &Mat<u32>,
    component: u32,
    stats: cv::ccl::Stats,
    lh: f64,
    min_length: usize,
) -> Option<Profile> {
    let (x, y, width, height) = (stats.x, stats.y, stats.width, stats.height);
    if width < min_length || height as f64 > (3.0 * lh).max(0.06 * width as f64) {
        return None;
    }
    let mut counts = vec![0usize; width];
    let mut wsum = vec![0usize; width];
    for r in 0..height {
        let row = &labels.row(y + r)[x..x + width];
        for (c, &l) in row.iter().enumerate() {
            if l == component {
                counts[c] += 1;
                wsum[c] += r;
            }
        }
    }
    let occupied = counts.iter().filter(|&&c| c > 0).count();
    if (occupied as f64 / width as f64) < 0.95 {
        return None;
    }
    let columns: Vec<f64> = (0..width).filter(|&c| counts[c] > 0).map(|c| c as f64).collect();
    let centers: Vec<f64> = (0..width)
        .filter(|&c| counts[c] > 0)
        .map(|c| wsum[c] as f64 / counts[c] as f64)
        .collect();
    let (slope, intercept) = polyfit1(&columns, &centers);
    let mut residual: Vec<f64> = columns
        .iter()
        .zip(&centers)
        .map(|(&c, &v)| (v - (slope * c + intercept)).abs())
        .collect();
    if slope.abs() > 0.04 || numpy::quantile(&mut residual, 0.95) > 2f64.max(0.25 * lh) {
        return None;
    }
    let mut dcent: Vec<f64> = centers.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    if dcent.is_empty() || numpy::quantile(&mut dcent, 0.95) > 1f64.max(0.15 * lh) {
        return None;
    }
    let radius = 3i64.max((0.6 * lh).ceil() as i64);
    let h = binary.height as i64;
    let mut thickness: Vec<f64> = Vec::with_capacity(columns.len());
    for (&c, &cen) in columns.iter().zip(&centers) {
        let base = (y as f64 + cen).round_ties_even() as i64;
        let col = x + c as usize;
        let mut t = 0u32;
        for off in -radius..=radius {
            let r = base + off;
            if (0..h).contains(&r) {
                t += u32::from(binary.data[r as usize * binary.width + col]);
            }
        }
        thickness.push(f64::from(t));
    }
    let thr = 3f64.max(0.6 * lh);
    let thick_frac = thickness.iter().filter(|&&t| t > thr).count() as f64 / thickness.len() as f64;
    if numpy::quantile(&mut thickness.clone(), 0.95) > thr {
        return None;
    }
    if thick_frac > 0.025 {
        return None;
    }
    let mut c = centers.clone();
    let med = numpy::median(&mut c);
    Some(Profile {
        rule: (y as f64 + med + 0.5, x as f64, (x + width) as f64),
        slope,
        intercept: y as f64 + intercept - slope * x as f64,
    })
}

fn join_profile_runs(binary: &Mat<u8>, mut profiles: Vec<Profile>, lh: f64, chain_dx: f64, local_length: usize) -> Vec<Rule> {
    let max_gap = chain_dx * lh;
    let radius = 2i64.max((0.2 * lh).ceil() as i64);
    let h = binary.height as i64;
    profiles.sort_by(|a, b| a.rule.1.partial_cmp(&b.rule.1).unwrap());
    let mut chains: Vec<Profile> = Vec::new();
    for p in profiles {
        let (rule, slope, intercept) = (p.rule, p.slope, p.intercept);
        let mut merged = false;
        for chain in chains.iter_mut() {
            let (old, old_slope, old_intercept) = (chain.rule, chain.slope, chain.intercept);
            let gap = rule.1 - old.2;
            if gap < 0.0 || gap > max_gap + 2.0 * local_length as f64 || (slope - old_slope).abs() > 0.01 {
                continue;
            }
            let midpoint = 0.5 * (old.2 + rule.1);
            if ((slope - old_slope) * midpoint + intercept - old_intercept).abs() > 2f64.max(0.2 * lh) {
                continue;
            }
            let (old_width, width) = (old.2 - old.1, rule.2 - rule.1);
            let cs = (old_slope * old_width + slope * width) / (old_width + width);
            let ci = (old_intercept * old_width + intercept * width) / (old_width + width);
            let (c0, c1) = (old.2 as i64, rule.1 as i64);
            if c1 > c0 {
                let mut unsupported = 0usize;
                for col in c0..c1 {
                    let row = (cs * col as f64 + ci).round_ties_even() as i64;
                    let supported = (-radius..=radius).any(|off| {
                        let r = row + off;
                        (0..h).contains(&r) && binary.data[r as usize * binary.width + col as usize] != 0
                    });
                    if !supported {
                        unsupported += 1;
                    }
                }
                if unsupported as f64 > max_gap {
                    continue;
                }
            }
            let (x0, x1) = (old.1, rule.2);
            let center = cs * (x0 + x1 - 1.0) * 0.5 + ci + 0.5;
            *chain = Profile {
                rule: (center, x0, x1),
                slope: cs,
                intercept: ci,
            };
            merged = true;
            break;
        }
        if !merged {
            chains.push(Profile { rule, slope, intercept });
        }
    }
    chains.into_iter().map(|c| c.rule).collect()
}

fn profile_runs(binary: &Mat<u8>, lh: f64, chain_dx: f64) -> Vec<Rule> {
    let width = binary.width;
    let min_length = 15usize.max((RULE_MIN_LEN * width as f64) as usize);
    let local_length = 15usize.max((2.0 * lh) as usize).max(min_length / 4);
    let opened = cv::morph::open(binary, local_length, 1);
    let cc = cv::ccl::connected_components(&opened);
    let rules: Vec<Profile> = (1..cc.count)
        .filter_map(|c| profile_rule(binary, &cc.labels, c as u32, cc.stats[c], lh, min_length))
        .collect();
    join_profile_runs(binary, rules, lh, chain_dx, local_length)
}

/// `detect_rules`: vodorovné linky ze šedotónového obrazu (nebo z mapy oddělovačů).
fn detect_rules(sep: Option<&Mat<f32>>, lh: f64, gray: Option<&Mat<u8>>, chain_dx: f64) -> Vec<Rule> {
    if let Some(g) = gray {
        let binary = cv::threshold::adaptive_threshold_mean_inv(g, 1, 31, 15.0);
        let mut segs = long_runs(&binary, lh);
        for rule in profile_runs(&binary, lh, chain_dx) {
            let dup = segs.iter().any(|old| {
                (rule.0 - old.0).abs() <= 1.0 && rule.2.min(old.2) - rule.1.max(old.1) >= 0.9 * (rule.2 - rule.1)
            });
            if !dup {
                segs.push(rule);
            }
        }
        let mut rules = segments_to_rules(&segs, lh, chain_dx);
        if RULE_WAVE > 1 {
            let wavy = long_runs(&cv::morph::dilate(&binary, 1, RULE_WAVE), lh);
            let mut all = segs.clone();
            all.extend(wavy);
            rules.extend(
                segments_to_rules(&all, lh, chain_dx)
                    .into_iter()
                    .filter(|r| r.2 - r.1 >= RULE_SPAN * g.width as f64),
            );
        }
        return rules;
    }
    let Some(sep) = sep else {
        return Vec::new();
    };
    let binary = sep.map(|v| u8::from(v > RULE_THR));
    segments_to_rules(&long_runs(&binary, lh), lh, chain_dx)
}

type Box4 = (f64, f64, f64, f64);

struct Page<'a> {
    regions: &'a [Region],
    boxes: Vec<Box4>,
    sbox: Vec<Box4>,
    lh: f64,
    large: Vec<bool>,
    rules: Vec<Rule>,
    text_page: bool,
}

impl<'a> Page<'a> {
    fn new(regions: &'a [Region], rules: Vec<Rule>) -> Self {
        let boxes: Vec<Box4> = regions.iter().map(bbox).collect();
        let lhs: Vec<f64> = regions.iter().flat_map(|r| r.lines.iter().map(line_height)).collect();
        let lh = if lhs.is_empty() { 10.0 } else { median_f64(lhs) };
        let mut sbox = Vec::with_capacity(regions.len());
        let mut large = vec![false; regions.len()];
        for (k, (r, &(x0, y0, x1, y1))) in regions.iter().zip(&boxes).enumerate() {
            let mut rlh = if r.lines.is_empty() {
                lh
            } else {
                median_f64(r.lines.iter().map(line_height).collect())
            };
            if rlh >= LARGE * lh {
                large[k] = true;
            } else {
                rlh = lh;
            }
            let sx = (SHRINK * lh).min(0.25 * (x1 - x0));
            let sy = (SHRINK_Y * rlh).min(0.25 * (y1 - y0));
            sbox.push((x0 + sx, y0 + sy, x1 - sx, y1 - sy));
        }
        let mut page = Page {
            regions,
            boxes,
            sbox,
            lh,
            large,
            rules,
            text_page: false,
        };
        let all: Vec<usize> = (0..regions.len()).collect();
        page.text_page = page.body_fraction(&all) >= TEXT_PAGE;
        page
    }

    fn extent(&self, s: &[usize]) -> Box4 {
        let mut e = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &i in s {
            let b = self.boxes[i];
            e = (e.0.min(b.0), e.1.min(b.1), e.2.max(b.2), e.3.max(b.3));
        }
        e
    }

    fn all(&self) -> Vec<usize> {
        (0..self.regions.len()).collect()
    }

    fn ygaps(&self, s: &[usize]) -> Vec<(f64, f64)> {
        let iv: Vec<(f64, f64)> = s.iter().map(|&i| (self.sbox[i].1, self.sbox[i].3)).collect();
        let lo = iv.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
        gaps(&iv, lo)
    }

    fn xgaps(&self, s: &[usize]) -> Vec<(f64, f64)> {
        let iv: Vec<(f64, f64)> = s.iter().map(|&i| (self.sbox[i].0, self.sbox[i].2)).collect();
        let lo = iv.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
        gaps(&iv, lo)
    }

    fn cx(&self, i: usize) -> f64 {
        0.5 * (self.sbox[i].0 + self.sbox[i].2)
    }

    fn cy(&self, i: usize) -> f64 {
        0.5 * (self.sbox[i].1 + self.sbox[i].3)
    }

    fn split_by(&self, s: &[usize], cuts: &[f64], key: impl Fn(usize) -> f64) -> Vec<Vec<usize>> {
        let mut groups = vec![Vec::new(); cuts.len() + 1];
        for &i in s {
            let v = key(i);
            groups[cuts.iter().filter(|&&c| v > c).count()].push(i);
        }
        groups.into_iter().filter(|g| !g.is_empty()).collect()
    }

    fn split_y(&self, s: &[usize], cuts: &[f64]) -> Vec<Vec<usize>> {
        self.split_by(s, cuts, |i| self.cy(i))
    }

    fn split_x(&self, s: &[usize], cuts: &[f64]) -> Vec<Vec<usize>> {
        self.split_by(s, cuts, |i| self.cx(i))
    }

    fn order(&self, s: &[usize]) -> Vec<usize> {
        if s.len() <= 1 {
            return s.to_vec();
        }
        match self.cut(s) {
            Some(parts) if parts.len() >= 2 => parts.iter().flat_map(|p| self.order(p)).collect(),
            _ => self.fallback(s),
        }
    }

    fn cut(&self, s: &[usize]) -> Option<Vec<Vec<usize>>> {
        let (x0, y0, x1, y1) = self.extent(s);
        let yg = self.ygaps(s);
        let hard: Vec<f64> = self
            .rules
            .iter()
            .filter(|r| r.2.min(x1) - r.1.max(x0) >= RULE_SPAN * (x1 - x0) && self.cuttable(s, r.0, r.1, r.2))
            .map(|r| r.0)
            .collect();
        if !hard.is_empty() {
            let parts = self.split_y(s, &hard);
            if parts.len() > 1 {
                return Some(parts);
            }
        }
        if self.text_page
            && let Some(under) = self.under_the_line(s)
        {
            return Some(under);
        }
        if let Some(head) = self.masthead_header(s) {
            return Some(head);
        }
        if !yg.is_empty() {
            let cuts: Vec<f64> = yg.iter().map(|(a, b)| 0.5 * (a + b)).collect();
            let strips = self.split_y(s, &cuts);
            let mut groups: Vec<Vec<usize>> = vec![strips[0].clone()];
            let mut k = 1;
            while k < strips.len() {
                let cur = groups.last().unwrap().clone();
                let st = &strips[k];
                if self.mergeable(&cur) && self.mergeable(st) && self.same_columns(&cur, st, false) {
                    groups.last_mut().unwrap().extend_from_slice(st);
                    k += 1;
                    continue;
                }
                let mut j = k;
                while j < strips.len() && self.single_row(&strips[j]) {
                    j += 1;
                }
                let rows: Vec<usize> = strips[k..j].iter().flatten().copied().collect();
                if !rows.is_empty() && j < strips.len() && self.mergeable(&cur) && self.mergeable(&strips[j]) {
                    let mut both = cur.clone();
                    both.extend_from_slice(&strips[j]);
                    if self.same_columns(&cur, &strips[j], true) && self.within_columns(&rows, &both) {
                        let last = groups.last_mut().unwrap();
                        last.extend_from_slice(&rows);
                        last.extend_from_slice(&strips[j]);
                        k = j + 1;
                        continue;
                    }
                }
                groups.push(st.clone());
                k += 1;
            }
            if groups.len() > 1 {
                return Some(self.rule_first(s, groups));
            }
        }
        let xg = self.xgaps(s);
        if xg.is_empty() {
            return None;
        }
        let inner: Vec<&Rule> = self
            .rules
            .iter()
            .filter(|r| y0 + self.lh < r.0 && r.0 < y1 - self.lh && r.2 - r.1 >= RULE_INNER_SPAN * (x1 - x0))
            .collect();
        let free: Vec<(f64, f64)> = xg
            .iter()
            .copied()
            .filter(|g| {
                let m = 0.5 * (g.0 + g.1);
                !inner.iter().any(|r| r.1 <= m && m <= r.2)
            })
            .collect();
        let use_gaps = if free.is_empty() { &xg } else { &free };
        let cuts: Vec<f64> = use_gaps.iter().map(|(a, b)| 0.5 * (a + b)).collect();
        Some(self.rule_first(s, self.split_x(s, &cuts)))
    }

    fn masthead_header(&self, s: &[usize]) -> Option<Vec<Vec<usize>>> {
        let (x0, y0, x1, _) = self.extent(s);
        if y0 > self.extent(&self.all()).1 + self.lh {
            return None;
        }
        let mean_base = |i: usize| numpy::mean_f64(baselines(&self.regions[i]));
        let top: Vec<usize> = s
            .iter()
            .copied()
            .filter(|&i| self.boxes[i].1 <= y0 + self.lh && self.one_row(i))
            .collect();
        if top.len() < 2 {
            return None;
        }
        let y_ref = median_f64(top.iter().map(|&i| mean_base(i)).collect());
        let row: Vec<usize> = s
            .iter()
            .copied()
            .filter(|&i| self.one_row(i) && (mean_base(i) - y_ref).abs() < ROW_DY * self.lh)
            .collect();
        if row.len() < 2 {
            return None;
        }
        let rx0 = row.iter().map(|&i| self.boxes[i].0).fold(f64::INFINITY, f64::min);
        let rx1 = row.iter().map(|&i| self.boxes[i].2).fold(f64::NEG_INFINITY, f64::max);
        if rx1 - rx0 < RULE_SPAN * (x1 - x0) {
            return None;
        }
        let ry1 = row.iter().map(|&i| self.boxes[i].3).fold(f64::NEG_INFINITY, f64::max);
        let has_large = s.iter().any(|&i| {
            let b = self.boxes[i];
            self.large[i] && ry1 - self.lh <= b.1 && b.1 <= ry1 + 0.5 * (b.3 - b.1)
        });
        if !has_large {
            return None;
        }
        let head: Vec<usize> = s
            .iter()
            .copied()
            .filter(|&i| !self.large[i] && self.boxes[i].1 < ry1 - 0.5 * self.lh)
            .collect();
        let rest: Vec<usize> = s.iter().copied().filter(|i| !head.contains(i)).collect();
        (!head.is_empty() && !rest.is_empty()).then(|| vec![head, rest])
    }

    fn one_row(&self, i: usize) -> bool {
        let ys = baselines(&self.regions[i]);
        let max = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min = ys.iter().copied().fold(f64::INFINITY, f64::min);
        max - min < ROW_DY * self.lh
    }

    fn rule_first(&self, s: &[usize], parts: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        if !self.text_page {
            return parts;
        }
        let (x0, y0, x1, y1) = self.extent(s);
        let mut rank = vec![0usize; self.regions.len()];
        for (k, p) in parts.iter().enumerate() {
            for &i in p {
                rank[i] = k;
            }
        }
        let mut rules = self.rules.clone();
        rules.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (ry, rx0, rx1) in rules {
            if !(y0 + self.lh < ry && ry < y1 - self.lh && rx1.min(x1) - rx0.max(x0) >= RULE_SPAN * (x1 - x0)) {
                continue;
            }
            let inside: Vec<usize> = s.iter().copied().filter(|&i| rx0 <= self.cx(i) && self.cx(i) <= rx1).collect();
            let above: Vec<usize> = inside.iter().copied().filter(|&i| self.sbox[i].3 <= ry).collect();
            let below: Vec<usize> = inside.iter().copied().filter(|&i| self.sbox[i].1 >= ry).collect();
            if !above.iter().any(|&a| below.iter().any(|&b| rank[b] < rank[a])) {
                continue;
            }
            let low: Vec<usize> = inside.iter().copied().filter(|&i| self.cy(i) > ry).collect();
            let rest: Vec<usize> = s.iter().copied().filter(|i| !low.contains(i)).collect();
            if !low.is_empty() && !rest.is_empty() {
                return vec![rest, low];
            }
        }
        parts
    }

    fn cuttable(&self, s: &[usize], ry: f64, rx0: f64, rx1: f64) -> bool {
        let cross = self.crossing(s, ry);
        if cross.is_empty() {
            return true;
        }
        if !cross.iter().all(|&i| self.small(i) || !self.straddles(i, ry)) {
            return false;
        }
        if self.text_page {
            return true;
        }
        let (px0, _, px1, _) = self.extent(&self.all());
        if rx1.min(px1) - rx0.max(px0) < RULE_SPAN * (px1 - px0) {
            return false;
        }
        let below: Vec<usize> = s
            .iter()
            .copied()
            .filter(|&i| rx0 <= self.cx(i) && self.cx(i) <= rx1 && self.cy(i) > ry)
            .collect();
        !below.is_empty() && self.body_fraction(&below) >= TEXT_PAGE
    }

    fn straddles(&self, i: usize, y: f64) -> bool {
        let bands: Vec<(f64, f64)> = self.regions[i].lines.iter().map(line_band).collect();
        bands.iter().any(|b| b.1 <= y) && bands.iter().any(|b| b.0 >= y)
    }

    fn crossing(&self, s: &[usize], y: f64) -> Vec<usize> {
        s.iter().copied().filter(|&i| self.sbox[i].1 < y && y < self.sbox[i].3).collect()
    }

    fn small(&self, i: usize) -> bool {
        self.regions[i].lines.len() <= ORPHAN_MAX_LINES
    }

    fn body_fraction(&self, s: &[usize]) -> f64 {
        let lhs: Vec<f64> = s.iter().flat_map(|&i| self.regions[i].lines.iter().map(line_height)).collect();
        if lhs.is_empty() {
            return 0.0;
        }
        let body = lhs
            .iter()
            .filter(|&&v| ORPHAN_LH.0 * self.lh <= v && v <= ORPHAN_LH.1 * self.lh)
            .count();
        body as f64 / lhs.len() as f64
    }

    fn under_the_line(&self, s: &[usize]) -> Option<Vec<Vec<usize>>> {
        let (x0, y0, x1, y1) = self.extent(s);
        let mut rules = self.rules.clone();
        rules.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (ry, rx0, rx1) in rules {
            if !(0.5 * (y0 + y1) < ry && ry < y1 - self.lh && rx1 - rx0 >= RULE_INNER_SPAN * (x1 - x0)) {
                continue;
            }
            let inside = |i: usize| rx0 <= self.cx(i) && self.cx(i) <= rx1;
            let cross = self.crossing(s, ry);
            if !cross.iter().any(|&i| !inside(i) && !self.small(i)) {
                continue;
            }
            if cross.iter().any(|&i| inside(i) && !self.small(i)) {
                continue;
            }
            let below: Vec<usize> = s.iter().copied().filter(|&i| inside(i) && self.cy(i) > ry).collect();
            let above: Vec<usize> = s.iter().copied().filter(|&i| inside(i) && !below.contains(&i)).collect();
            if above.is_empty()
                || !self.xgaps(&above).iter().any(|(a, b)| {
                    let m = 0.5 * (a + b);
                    rx0 < m && m < rx1
                })
            {
                continue;
            }
            let rest: Vec<usize> = s.iter().copied().filter(|i| !below.contains(i)).collect();
            if !below.is_empty() && !rest.is_empty() {
                return Some(vec![rest, below]);
            }
        }
        None
    }

    fn same_columns(&self, a: &[usize], b: &[usize], strict: bool) -> bool {
        let ga = self.xgaps(a);
        let gb = self.xgaps(b);
        let mut ab = a.to_vec();
        ab.extend_from_slice(b);
        let gu = self.xgaps(&ab);
        if gu.len() < 1.max(ga.len().min(gb.len())) {
            return false;
        }
        let mids: Vec<f64> = gu.iter().map(|u| 0.5 * (u.0 + u.1)).collect();
        if strict {
            let shorter = if ga.len() <= gb.len() { &ga } else { &gb };
            if !shorter.iter().all(|g| mids.iter().any(|&m| g.0 <= m && m <= g.1)) {
                return false;
            }
        }
        for g in ga.iter().chain(&gb) {
            if mids.iter().filter(|&&m| g.0 <= m && m <= g.1).count() > 1 {
                return false;
            }
        }
        true
    }

    fn single_row(&self, s: &[usize]) -> bool {
        let (_, y0, _, y1) = self.extent(s);
        if s.iter().all(|&i| self.regions[i].lines.len() <= 1) || (y1 - y0) <= SINGLE_LINE_STRIP * self.lh {
            return true;
        }
        let lines: Vec<&TextLine> = s.iter().flat_map(|&i| self.regions[i].lines.iter()).collect();
        let ys: Vec<f64> = lines.iter().map(|ln| line_center_y(ln)).collect();
        let max = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min = ys.iter().copied().fold(f64::INFINITY, f64::min);
        max - min < ROW_DY * median_f64(lines.iter().map(|ln| line_height(ln)).collect())
    }

    fn mergeable(&self, s: &[usize]) -> bool {
        !self.xgaps(s).is_empty() && !self.single_row(s)
    }

    fn within_columns(&self, rows: &[usize], c: &[usize]) -> bool {
        let mids: Vec<f64> = self.xgaps(c).iter().map(|(a, b)| 0.5 * (a + b)).collect();
        rows.iter()
            .all(|&i| !mids.iter().any(|&m| self.sbox[i].0 < m && m < self.sbox[i].2))
    }

    fn fallback(&self, s: &[usize]) -> Vec<usize> {
        let refs: Vec<&Region> = s.iter().map(|&i| &self.regions[i]).collect();
        order_regions_basic(&refs).into_iter().map(|k| s[k]).collect()
    }
}

/// `order_regions`: rekurzivní dělení stránky podle mezer a linek.
fn order_regions(regions: Vec<Region>, sep: Option<&Mat<f32>>, gray: Option<&Mat<u8>>) -> Vec<Region> {
    if regions.len() <= 1 {
        return regions;
    }
    let lhs: Vec<f64> = regions.iter().flat_map(|r| r.lines.iter().map(line_height)).collect();
    let lh = if lhs.is_empty() { 10.0 } else { median_f64(lhs) };
    let text = Page::new(&regions, Vec::new()).text_page;
    let rules = detect_rules(sep, lh, gray, if text { RULE_GUTTER_DX } else { RULE_CHAIN_DX });
    let order = {
        let page = Page::new(&regions, rules);
        page.order(&page.all())
    };
    permute(regions, &order)
}

struct LineStats {
    ys: Vec<f64>,
    x0: f64,
    x0body: f64,
    x1: f64,
    lh: f64,
    pitch: f64,
}

fn line_stats(r: &Region) -> LineStats {
    let mut ys: Vec<f64> = r.lines.iter().map(line_center_y).collect();
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let xr: Vec<(f64, f64)> = r.lines.iter().map(line_x_range).collect();
    let lh = median_f64(r.lines.iter().map(line_height).collect());
    let pitch = if ys.len() >= 2 {
        median_f64(ys.windows(2).map(|w| w[1] - w[0]).collect())
    } else {
        lh
    };
    LineStats {
        x0: xr.iter().map(|v| v.0).fold(f64::INFINITY, f64::min),
        x0body: median_f64(xr.iter().map(|v| v.0).collect()),
        x1: xr.iter().map(|v| v.1).fold(f64::NEG_INFINITY, f64::max),
        lh,
        pitch: pitch.max(0.8 * lh),
        ys,
    }
}

fn rule_between(sa: &LineStats, sb: &LineStats, rules: &[Rule]) -> bool {
    let (a_last, b_first) = (*sa.ys.last().unwrap(), sb.ys[0]);
    rules
        .iter()
        .any(|&(ry, rx0, rx1)| a_last < ry && ry < b_first && rx1.min(sb.x1) - rx0.max(sb.x0) > 0.0)
}

fn first_line_of_next(b: usize, st: &[Option<LineStats>], absorbed: &[bool]) -> bool {
    let sb = st[b].as_ref().unwrap();
    let b_last = *sb.ys.last().unwrap();
    for (c, sc) in st.iter().enumerate() {
        let Some(sc) = sc else { continue };
        if c == b || absorbed[c] {
            continue;
        }
        let dy = sc.ys[0] - b_last;
        if !(0.0 < dy && dy <= ORPHAN_PITCH * sc.pitch) {
            continue;
        }
        if sb.x1.min(sc.x1) - sb.x0.max(sc.x0) < 0.5 * (sb.x1 - sb.x0) {
            continue;
        }
        if sb.x0 > sc.x0body + INDENT * sc.lh {
            return true;
        }
    }
    false
}

/// `attach_orphans`: připojí osiřelé poslední řádky odstavce k regionu nad nimi.
fn attach_orphans(mut regions: Vec<Region>, rules: &[Rule]) -> Vec<Region> {
    let n = regions.len();
    if n < 2 {
        return regions;
    }
    let mut st: Vec<Option<LineStats>> = regions
        .iter()
        .map(|r| (!r.lines.is_empty()).then(|| line_stats(r)))
        .collect();
    let first_y = |s: &Option<LineStats>| s.as_ref().map_or(0.0, |s| s.ys[0]);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| first_y(&st[a]).partial_cmp(&first_y(&st[b])).unwrap());
    let mut absorbed = vec![false; n];
    for b in order {
        if st[b].is_none() || regions[b].lines.len() > ORPHAN_MAX_LINES {
            continue;
        }
        let sb = st[b].as_ref().unwrap();
        let mut best: Option<(usize, f64)> = None;
        for a in 0..n {
            let Some(sa) = st[a].as_ref() else { continue };
            if a == b || absorbed[a] || regions[a].lines.len() < 2 {
                continue;
            }
            let dy = sb.ys[0] - sa.ys.last().unwrap();
            if !(0.5 * sa.pitch <= dy && dy <= ORPHAN_PITCH * sa.pitch) {
                continue;
            }
            if (sb.x0 - sa.x0body).abs() > ORPHAN_ALIGN * sa.lh {
                continue;
            }
            if sb.x1 > sa.x1 + 0.5 * sa.lh {
                continue;
            }
            if !(ORPHAN_LH.0 * sa.lh <= sb.lh && sb.lh <= ORPHAN_LH.1 * sa.lh) {
                continue;
            }
            if rule_between(sa, sb, rules) {
                continue;
            }
            if best.is_none_or(|(_, d)| dy < d) {
                best = Some((a, dy));
            }
        }
        let Some((best, _)) = best else { continue };
        if first_line_of_next(b, &st, &absorbed) {
            continue;
        }
        let moved = regions[b].lines.clone();
        regions[best].lines.extend(moved);
        regions[best].polygon = region_hull(&regions[best].lines);
        st[best] = Some(line_stats(&regions[best]));
        absorbed[b] = true;
    }
    regions
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !absorbed[*i])
        .map(|(_, r)| r)
        .collect()
}

fn gray_for<'a>(sep: &Mat<f32>, gray: Option<&'a Mat<u8>>) -> Option<&'a Mat<u8>> {
    gray.filter(|g| g.width == sep.width && g.height == sep.height)
}

/// `order_page`: připojení osiřelých řádků a pořadí čtení po sloupcích.
pub fn order_page(regions: Vec<Region>, sep: &Mat<f32>, gray: Option<&Mat<u8>>) -> Vec<Region> {
    let gray = gray_for(sep, gray);
    let lhs: Vec<f64> = regions.iter().flat_map(|r| r.lines.iter().map(line_height)).collect();
    let lh = if lhs.is_empty() { 10.0 } else { median_f64(lhs) };
    let rules = detect_rules(Some(sep), lh, gray, RULE_CHAIN_DX);
    let regions = attach_orphans(regions, &rules);
    order_regions(regions, Some(sep), gray)
}

/// `reorder_page`: jen pořadí čtení (bez připojování osiřelých řádků).
pub fn reorder_page(regions: Vec<Region>, sep: &Mat<f32>, gray: Option<&Mat<u8>>) -> Vec<Region> {
    order_regions(regions, Some(sep), gray_for(sep, gray))
}
