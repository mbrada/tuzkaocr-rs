//! Volba orientace stránky a převod výsledků z vzpřímené stránky zpět do původní
//! (`_probe_score`, `_choose_probe_angle`, `_add_space_boxes`, `_map_blocks_back`).

use std::collections::BTreeMap;

use super::{BBox, Block, Space};
use crate::ctc::LineResult;
use crate::numpy;

/// Minimální počet znaků, aby se skóre úhlu bralo vážně.
const MIN_PROBE_CHARS: usize = 30;
/// O kolik musí jiný úhel překonat vzpřímenou stránku.
const PROBE_MARGIN: f64 = 0.05;

/// `_probe_score`: průměrná jistota znaků vážená délkou slov a počet znaků.
/// Počítá se z přečtení před potlačením prosvítání.
pub fn probe_score(results: &[LineResult]) -> (f64, usize) {
    let mut weighted = 0.0;
    let mut chars = 0usize;
    for r in results {
        for w in &r.words {
            let count = w.text.chars().count();
            if count == 0 {
                continue;
            }
            let conf = if w.char_conf.is_empty() {
                r.confidence
            } else {
                numpy::mean_f64(w.char_conf.iter().map(|&c| f64::from(c)))
            };
            weighted += conf * count as f64;
            chars += count;
        }
    }
    (if chars > 0 { weighted / chars as f64 } else { 0.0 }, chars)
}

/// `_choose_probe_angle`: úhel s nejlepším skóre; jiný než 0° jen s náskokem aspoň 0,05.
pub fn choose_probe_angle(scores: &BTreeMap<u32, (f64, usize)>) -> u32 {
    let key = |&(score, chars): &(f64, usize)| if chars >= MIN_PROBE_CHARS { score } else { 0.0 };
    let mut best = None;
    for (&angle, s) in scores {
        if best.is_none_or(|(_, b)| key(s) > b) {
            best = Some((angle, key(s)));
        }
    }
    let Some((best_angle, best_score)) = best else { return 0 };
    let upright = scores.get(&0).map_or(0.0, key);
    if best_angle != 0 && best_score - upright < PROBE_MARGIN - 1e-12 { 0 } else { best_angle }
}

/// `_add_space_boxes`: mezery mezi sousedními slovy řádku (ve vzpřímené stránce).
pub(crate) fn add_space_boxes(blocks: &[Block]) -> Vec<Vec<Vec<BBox>>> {
    blocks
        .iter()
        .map(|block| {
            block
                .lines
                .iter()
                .map(|line| {
                    line.words
                        .windows(2)
                        .map(|pair| {
                            let x = pair[0].bbox.x + pair[0].bbox.width;
                            let right = x.max(pair[1].bbox.x);
                            BBox { x, y: line.bbox.y, width: right - x, height: line.bbox.height }
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// `_rotate_rect_back`: obdélník z vzpřímené stránky do původní (`w`×`h`), která se
/// otáčela o `angle` proti směru hodinových ručiček.
pub fn rotate_rect_back(b: BBox, page_w: i32, page_h: i32, angle: u32) -> BBox {
    let BBox { x, y, width, height } = b;
    match angle {
        90 => BBox { x: page_w - y - height, y: x, width: height, height: width },
        180 => BBox { x: page_w - x - width, y: page_h - y - height, width, height },
        270 => BBox { x: y, y: page_h - x - width, width: height, height: width },
        _ => b,
    }
}

/// `_rotate_point_back`.
pub fn rotate_point_back(p: (f64, f64), page_w: i32, page_h: i32, angle: u32) -> (f64, f64) {
    let (x, y) = p;
    let (w, h) = (f64::from(page_w), f64::from(page_h));
    match angle {
        90 => (w - 1.0 - y, x),
        180 => (w - 1.0 - x, h - 1.0 - y),
        270 => (y, h - 1.0 - x),
        _ => p,
    }
}

/// `_add_space_boxes` + `_map_blocks_back`: souřadnice bloků, řádků, slov a mezer
/// z vzpřímené stránky do původní; obdélník řádku ve vzpřímené stránce zůstane
/// v [`Line::upright_bbox`](super::Line::upright_bbox).
pub fn map_blocks_back(blocks: &mut [Block], page_w: usize, page_h: usize, angle: u32) {
    if angle == 0 {
        return;
    }
    let spaces = add_space_boxes(blocks);
    let (w, h) = (page_w as i32, page_h as i32);
    let rect = |b: BBox| rotate_rect_back(b, w, h, angle);
    let point = |p: (f64, f64)| rotate_point_back(p, w, h, angle);
    for (block, block_spaces) in blocks.iter_mut().zip(spaces) {
        if let Some(poly) = &mut block.polygon {
            for p in poly.iter_mut() {
                let (x, y) = point((f64::from(p.0), f64::from(p.1)));
                *p = (x as i32, y as i32);
            }
        }
        block.rotation = Some(((360 - angle) % 360) as i32);
        for (line, line_spaces) in block.lines.iter_mut().zip(block_spaces) {
            line.upright_bbox = Some(line.bbox);
            line.bbox = rect(line.bbox);
            for p in line.polygon.iter_mut().chain(line.baseline.iter_mut()) {
                *p = point(*p);
            }
            for word in &mut line.words {
                word.bbox = rect(word.bbox);
                if let Some((stem, hyp)) = &mut word.hyphen {
                    *stem = rect(*stem);
                    *hyp = rect(*hyp);
                }
            }
            line.spaces = line_spaces
                .into_iter()
                .map(|s| {
                    let r = rect(s);
                    Space { x: r.x, y: r.y, width: r.width }
                })
                .collect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_choice() {
        let mut s = BTreeMap::new();
        s.insert(0, (0.80, 100));
        s.insert(90, (0.84, 100));
        assert_eq!(choose_probe_angle(&s), 0);
        s.insert(90, (0.86, 100));
        assert_eq!(choose_probe_angle(&s), 90);
        s.insert(0, (0.95, 10)); // málo znaků → skóre 0
        s.insert(90, (0.04, 100));
        assert_eq!(choose_probe_angle(&s), 0);
        s.insert(90, (0.06, 100));
        assert_eq!(choose_probe_angle(&s), 90);
    }

    #[test]
    fn rect_roundtrip() {
        let b = BBox { x: 10, y: 20, width: 30, height: 40 };
        // vzpřímená stránka 200×100 vznikla otočením původní 100×200 o 90° doleva
        assert_eq!(rotate_rect_back(b, 100, 200, 90), BBox { x: 40, y: 10, width: 40, height: 30 });
        assert_eq!(rotate_rect_back(b, 100, 200, 180), BBox { x: 60, y: 140, width: 30, height: 40 });
        assert_eq!(rotate_rect_back(b, 100, 200, 270), BBox { x: 20, y: 160, width: 40, height: 30 });
    }
}
