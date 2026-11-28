//! Velký text (titulky) druhým, hrubším průchodem detektoru – port
//! `tuzkaocr/layout/large_text.py`.

use super::detector::LayoutDetector;
use super::geom::{baseline_to_polygon, geom, line_box, line_height, region_hull};
use super::postprocess::{extract_lines, merge_line_fragments, order_regions_basic, permute, separator_map};
use super::reading_order::reorder_page;
use super::{Point, Region, TextLine};
use crate::cv::{self, Mat};
use crate::error::Result;
use crate::numpy;

const TRIGGER: f64 = 4.0;
const CAND_MIN: f64 = 3.0;
const GLYPH_W: (f64, f64) = (0.1, 3.0);
const GLYPH_FILL: f64 = 0.15;
const GLYPH_ALIGN: f64 = 0.25;
const GLYPH_GAP: f64 = 2.0;
const GLYPH_MAX: f64 = 0.25;
const GLYPH_MIN: usize = 3;
const GROW: f64 = 1.4;
const COARSE_TARGET: f64 = 40.0;
const F_MIN: f64 = 2.5;
const F_MAX: f64 = 8.0;
const MIN_COARSE_W: usize = 160;
const FRAG_REL: f64 = 0.4;
const FRAG_MED: f64 = 3.0;
const FRAG_MAX: f64 = 1.3;
const EDGE_MARGIN: f64 = 0.1;
const INK_FRAC: f64 = 0.02;
const INK_GAP: f64 = 0.35;
const COVER_MAX: f64 = 0.7;
const SMALL_MAX: f64 = 0.5;
const MERGE_DY: f64 = 0.3;
const MERGE_GAP: f64 = 1.5;
const PAD: f64 = 0.08;
const ASC_PAD: f64 = 0.25;
const BASELINE_PTS: usize = 9;

type Glyph = (f64, f64, f64, f64);

fn scale_line(ln: &TextLine, k: f64) -> TextLine {
    let s = |p: &Point| Point::new(p.x * k, p.y * k);
    TextLine {
        baseline: ln.baseline.iter().map(s).collect(),
        polygon: ln.polygon.iter().map(s).collect(),
        heights: (ln.heights.0 * k, ln.heights.1 * k),
        large: false,
    }
}

fn merge_candidates(mut cands: Vec<TextLine>) -> Vec<TextLine> {
    cands.sort_by(|a, b| geom(a).0.partial_cmp(&geom(b).0).unwrap());
    let mut out: Vec<TextLine> = Vec::new();
    for c in cands {
        if let Some(p) = out.last() {
            let (_, px1, pcy) = geom(p);
            let (cx0, _, ccy) = geom(&c);
            let h = 0.5 * (line_height(p) + line_height(&c));
            if (pcy - ccy).abs() <= MERGE_DY * h && cx0 - px1 <= MERGE_GAP * h {
                let mut bl: Vec<Point> = p.baseline.iter().chain(&c.baseline).copied().collect();
                bl.sort_by(|a, b| (a.x, a.y).partial_cmp(&(b.x, b.y)).unwrap());
                let asc = p.heights.0.max(c.heights.0);
                let desc = p.heights.1.max(c.heights.1);
                let polygon = baseline_to_polygon(&bl, asc, desc);
                *out.last_mut().unwrap() = TextLine {
                    baseline: bl,
                    polygon,
                    heights: (asc, desc),
                    large: false,
                };
                continue;
            }
        }
        out.push(c);
    }
    out
}

fn inside(fine: &[&TextLine], x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<usize> {
    fine.iter()
        .enumerate()
        .filter(|(_, ln)| {
            let (fx0, fx1, fcy) = geom(ln);
            let cx = 0.5 * (fx0 + fx1);
            x0 <= cx && cx <= x1 && y0 <= fcy && fcy <= y1
        })
        .map(|(i, _)| i)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn ink_extend(gray: &Mat<u8>, cy: f64, asc: f64, x0: f64, x1: f64, lo: f64, hi: f64, h: f64) -> (f64, f64) {
    let (gw, gh) = (gray.width as i64, gray.height as i64);
    let r0 = (cy - 0.8 * asc).max(0.0).trunc() as i64;
    let r1 = cy.min(gh as f64).trunc() as i64;
    if r1 - r0 < 2 {
        return (x0, x1);
    }
    let band: Vec<f32> = (r0..r1)
        .flat_map(|y| gray.row(y as usize).iter().map(|&v| f32::from(v)))
        .collect();
    let p5 = f64::from(numpy::percentile(&mut band.clone(), 5.0));
    let p95 = f64::from(numpy::percentile(&mut band.clone(), 95.0));
    let thr = (0.5 * (p5 + p95)) as f32;
    let rows = (r1 - r0) as usize;
    let ink: Vec<bool> = (0..gw as usize)
        .map(|x| {
            let n = (0..rows).filter(|&r| band[r * gw as usize + x] < thr).count();
            n as f64 / rows as f64 > INK_FRAC
        })
        .collect();
    let gap = 1i64.max((INK_GAP * h).trunc() as i64);
    let lo = (lo.trunc() as i64).max(0);
    let hi = (hi.trunc() as i64).min(gw - 1);
    let walk = |x: i64, step: i64, stop: i64| -> i64 {
        let (mut last, mut run, mut x) = (x, 0, x + step);
        while if step < 0 { x >= stop } else { x <= stop } {
            if ink[x as usize] {
                last = x;
                run = 0;
            } else {
                run += 1;
                if run > gap {
                    break;
                }
            }
            x += step;
        }
        last
    };
    let clip = |v: f64| v.max(lo as f64).min(hi as f64).trunc() as i64;
    let nx0 = walk(clip(x0), -1, lo);
    let nx1 = walk(clip(x1), 1, hi);
    (x0.min(nx0 as f64), x1.max(nx1 as f64))
}

fn glyphs(gray: &Mat<u8>, fine: &[&TextLine], med: f64) -> Vec<Glyph> {
    let t = cv::threshold::otsu_threshold(gray);
    let binary = gray.map(|v| u8::from(v <= t));
    let cc = cv::ccl::connected_components(&binary);
    let cen: Vec<(f64, f64)> = fine
        .iter()
        .map(|ln| {
            let (a, b, cy) = geom(ln);
            (0.5 * (a + b), cy)
        })
        .collect();
    let gh = gray.height as f64;
    let mut cand: Vec<Glyph> = Vec::new();
    for s in &cc.stats[1..] {
        let (x, y, w, h, area) = (s.x as f64, s.y as f64, s.width as f64, s.height as f64, s.area as f64);
        if !(TRIGGER * med <= h && h <= GLYPH_MAX * gh) {
            continue;
        }
        if !(GLYPH_W.0 * h <= w && w <= GLYPH_W.1 * h) || area < GLYPH_FILL * w * h {
            continue;
        }
        if cen.iter().any(|&(cx, cy)| x <= cx && cx <= x + w && y <= cy && cy <= y + h) {
            continue;
        }
        cand.push((x, y, x + w, y + h));
    }
    let aligned = |a: &Glyph, b: &Glyph| {
        let (ha, hb) = (a.3 - a.1, b.3 - b.1);
        let gap = a.0.max(b.0) - a.2.min(b.2);
        (a.3 - b.3).abs() <= GLYPH_ALIGN * ha.max(hb)
            && 0.5 <= ha / hb
            && ha / hb <= 2.0
            && gap <= GLYPH_GAP * ha.max(hb)
    };
    (0..cand.len())
        .filter(|&i| (0..cand.len()).any(|j| i != j && aligned(&cand[i], &cand[j])))
        .map(|i| cand[i])
        .collect()
}

fn coarse_candidates(lines: Vec<TextLine>, med: f64, fine: &[&TextLine]) -> Vec<TextLine> {
    let big: Vec<&TextLine> = fine.iter().copied().filter(|ln| line_height(ln) >= TRIGGER * med).collect();
    let keep = |c: &TextLine| {
        if line_height(c) >= TRIGGER * med {
            return true;
        }
        if line_height(c) < CAND_MIN * med {
            return false;
        }
        let (x0, y0, x1, y1) = line_box(c);
        !inside(&big, x0, y0, x1, y1).is_empty()
    };
    merge_candidates(lines.into_iter().filter(|c| keep(c)).collect())
}

fn accept(cand: &TextLine, fine: &[&TextLine], med: f64, gray: &Mat<u8>, glyphs: &[Glyph]) -> Option<(f64, f64, Vec<usize>)> {
    let (mut x0, y0, mut x1, y1) = line_box(cand);
    let hc = line_height(cand);
    let cy = geom(cand).2;
    let ins = inside(fine, x0, y0, x1, y1);
    let big_h = (FRAG_REL * hc).max(FRAG_MED * med);
    let big: Vec<usize> = ins.iter().copied().filter(|&i| line_height(fine[i]) >= big_h).collect();
    let (bx0, bx1);
    if !big.is_empty() {
        let mut hs: Vec<f64> = big.iter().map(|&i| line_height(fine[i])).collect();
        if numpy::median(&mut hs) > FRAG_MAX * hc {
            return None;
        }
        bx0 = big.iter().map(|&i| geom(fine[i]).0).fold(f64::INFINITY, f64::min);
        bx1 = big.iter().map(|&i| geom(fine[i]).1).fold(f64::NEG_INFINITY, f64::max);
    } else {
        let gl: Vec<&Glyph> = glyphs
            .iter()
            .filter(|b| {
                let (cx, cy) = (0.5 * (b.0 + b.2), 0.5 * (b.1 + b.3));
                x0 <= cx && cx <= x1 && y0 <= cy && cy <= y1 && b.3 - b.1 >= FRAG_REL * hc
            })
            .collect();
        if gl.len() < GLYPH_MIN {
            return None;
        }
        bx0 = gl.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
        bx1 = gl.iter().map(|b| b.2).fold(f64::NEG_INFINITY, f64::max);
    }
    let (mut lo, mut hi) = (-1e18f64, 1e18f64);
    for ln in fine {
        let (fx0, fx1, fcy) = geom(ln);
        if line_height(ln) >= big_h || !(y0 <= fcy && fcy <= y1) {
            continue;
        }
        if fx1 <= bx0 {
            lo = lo.max(fx1);
        } else if fx0 >= bx1 {
            hi = hi.min(fx0);
        }
    }
    let margin = EDGE_MARGIN * hc;
    lo += margin;
    hi -= margin;
    x0 = x0.max(lo).max(-1e17);
    x1 = x1.min(hi);
    x0 = x0.min(bx0);
    x1 = x1.max(bx1);
    (x0, x1) = ink_extend(gray, cy, cand.heights.0, x0, x1, lo.max(0.0), hi.min(1e9), hc);
    let w = (x1 - x0).max(1.0);
    let ins = inside(fine, x0, y0, x1, y1);
    let big: Vec<usize> = ins.iter().copied().filter(|&i| line_height(fine[i]) >= big_h).collect();
    let small: Vec<usize> = ins.iter().copied().filter(|i| !big.contains(i)).collect();
    let mut ivs: Vec<(f64, f64)> = big
        .iter()
        .map(|&i| {
            let (a, b, _) = geom(fine[i]);
            (x0.max(a), x1.min(b))
        })
        .collect();
    ivs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (mut cover, mut cur) = (0.0f64, -1e18f64);
    for (a, b) in ivs {
        let a = a.max(cur);
        if b > a {
            cover += b - a;
        }
        cur = cur.max(b);
    }
    if big.len() < 2 && cover / w >= COVER_MAX {
        return None;
    }
    let small_w: f64 = small.iter().fold(0.0, |acc, &i| {
        let (a, b, _) = geom(fine[i]);
        acc + (b - a)
    });
    if small_w > SMALL_MAX * w {
        return None;
    }
    Some((x0, x1, ins))
}

fn overlap(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    let iw = a.2.min(b.2) - a.0.max(b.0);
    let ih = a.3.min(b.3) - a.1.max(b.1);
    if iw <= 0.0 || ih <= 0.0 {
        return 0.0;
    }
    let small = ((a.2 - a.0) * (a.3 - a.1)).min((b.2 - b.0) * (b.3 - b.1));
    iw * ih / small.max(1e-6)
}

struct Selected {
    cand: TextLine,
    x0: f64,
    x1: f64,
    inside: Vec<usize>,
}

fn select(mut cands: Vec<TextLine>, fine: &[&TextLine], med: f64, gray: &Mat<u8>, glyphs: &[Glyph]) -> Vec<Selected> {
    cands.sort_by(|a, b| line_height(b).partial_cmp(&line_height(a)).unwrap());
    let mut out: Vec<Selected> = Vec::new();
    for c in cands {
        let Some((x0, x1, ins)) = accept(&c, fine, med, gray, glyphs) else {
            continue;
        };
        let (_, y0, _, y1) = line_box(&c);
        let clash = out.iter().any(|s| {
            let (_, ay0, _, ay1) = line_box(&s.cand);
            overlap((x0, y0, x1, y1), (s.x0, ay0, s.x1, ay1)) > 0.5
        });
        if clash {
            continue;
        }
        out.push(Selected { cand: c, x0, x1, inside: ins });
    }
    out
}

fn clip_baseline(bl: &[Point], x0: f64, x1: f64) -> Vec<Point> {
    let mut pts: Vec<(f64, f64)> = bl.iter().map(|p| (p.x, p.y)).collect();
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = pts.iter().map(|p| p.1).collect();
    numpy::linspace(x0, x1, BASELINE_PTS)
        .into_iter()
        .map(|x| {
            let y = numpy::interp(x, &xs, &ys);
            Point::new(x.round_ties_even(), y.round_ties_even())
        })
        .collect()
}

/// `apply_large_text`.
#[allow(clippy::too_many_arguments)]
pub fn apply_large_text(
    detector: &LayoutDetector,
    img: &Mat<u8>,
    regions: Vec<Region>,
    maps: &Mat<f32>,
    gray: &Mat<u8>,
    img_scale: f64,
    columns: bool,
) -> Result<Vec<Region>> {
    let fine: Vec<&TextLine> = regions.iter().flat_map(|r| r.lines.iter()).collect();
    if fine.len() < 3 {
        return Ok(regions);
    }
    let med = numpy::median(&mut fine.iter().map(|ln| line_height(ln)).collect::<Vec<_>>());
    let mut trig: Vec<f64> = fine
        .iter()
        .map(|ln| line_height(ln))
        .filter(|&h| h >= TRIGGER * med)
        .collect();
    let glyphs = glyphs(gray, &fine, med);
    if trig.is_empty() && glyphs.len() >= GLYPH_MIN {
        trig = glyphs.iter().map(|b| (b.3 - b.1) / GROW).collect();
    }
    if trig.is_empty() {
        return Ok(regions);
    }
    let f = (GROW * numpy::median(&mut trig) / COARSE_TARGET).clamp(F_MIN, F_MAX);
    let wf = maps.width;
    let mut wc = numpy::py_round(wf as f64 / f) as usize;
    if wc < MIN_COARSE_W {
        wc = wf.min(MIN_COARSE_W);
    }
    let (cmaps, cscale, _) = detector.maps_at_width(img, wc)?;
    let k = cscale / img_scale;
    let clines = extract_lines(&cmaps);
    let clines = merge_line_fragments(clines, &separator_map(&cmaps));
    let cands: Vec<TextLine> = clines.iter().map(|ln| scale_line(ln, k)).collect();
    let cands = coarse_candidates(cands, med, &fine);

    let selected = select(cands, &fine, med, gray, &glyphs);
    // řádky, které velký text pohltil, jako (region, řádek)
    let index: Vec<(usize, usize)> = regions
        .iter()
        .enumerate()
        .flat_map(|(ri, r)| (0..r.lines.len()).map(move |li| (ri, li)))
        .collect();
    let mut drop = vec![false; index.len()];
    let mut new_regions = Vec::new();
    for s in &selected {
        for &i in &s.inside {
            drop[i] = true;
        }
        let c = &s.cand;
        let (asc, desc) = (c.heights.0 * (1.0 + ASC_PAD), c.heights.1 * (1.0 + PAD));
        let hc = line_height(c);
        let bl = clip_baseline(&c.baseline, s.x0 - PAD * hc, s.x1 + PAD * hc);
        let polygon = baseline_to_polygon(&bl, asc, desc)
            .into_iter()
            .map(|p| Point::new(p.x.trunc(), p.y.trunc()))
            .collect();
        let ln = TextLine {
            baseline: bl,
            polygon,
            heights: (asc, desc),
            large: true,
        };
        let polygon = region_hull(std::slice::from_ref(&ln));
        new_regions.push(Region { lines: vec![ln], polygon });
    }
    if new_regions.is_empty() {
        return Ok(regions);
    }
    let mut kept = Vec::new();
    for (ri, r) in regions.into_iter().enumerate() {
        let total = r.lines.len();
        let lines: Vec<TextLine> = r
            .lines
            .iter()
            .enumerate()
            .filter(|(li, _)| {
                let flat = index.iter().position(|&p| p == (ri, *li)).unwrap();
                !drop[flat]
            })
            .map(|(_, ln)| ln.clone())
            .collect();
        if lines.is_empty() {
            continue;
        }
        if lines.len() != total {
            let polygon = region_hull(&lines);
            kept.push(Region { lines, polygon });
        } else {
            kept.push(r);
        }
    }
    kept.extend(new_regions);
    if columns {
        return Ok(reorder_page(kept, &separator_map(maps), Some(gray)));
    }
    let refs: Vec<&Region> = kept.iter().collect();
    let order = order_regions_basic(&refs);
    Ok(permute(kept, &order))
}
