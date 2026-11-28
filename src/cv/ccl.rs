//! `cv2.connectedComponentsWithStats(binary, connectivity=8)`.
//!
//! OpenCV pro 8-okolí používá algoritmus Spaghetti, který prochází obraz po blocích
//! 2×2. Všechny pixely bloku jsou navzájem 8-sousedé, takže pořadí výsledných štítků
//! odpovídá pořadí prvního bloku komponenty při průchodu po řádcích bloků. Tady se
//! komponenty najdou union-findem a pak se přečíslují podle stejného klíče.

use super::Mat;

/// Statistiky komponenty (sloupce `CC_STAT_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub area: usize,
}

/// Výsledek: počet štítků (včetně pozadí 0), mapa štítků a statistiky (index 0 = pozadí).
pub struct Components {
    pub count: usize,
    pub labels: Mat<u32>,
    pub stats: Vec<Stats>,
}

fn find(parent: &mut [u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        let p = parent[a as usize];
        parent[a as usize] = parent[p as usize];
        a = p;
    }
    a
}

/// Komponenty nenulových pixelů s 8-okolím.
pub fn connected_components(src: &Mat<u8>) -> Components {
    assert_eq!(src.channels, 1);
    let (w, h) = (src.width, src.height);
    let mut prov = vec![0u32; w * h];
    let mut parent: Vec<u32> = vec![0];
    for y in 0..h {
        for x in 0..w {
            if src.data[y * w + x] == 0 {
                continue;
            }
            let mut label = 0u32;
            let mut neighbours = [0u32; 4];
            let mut nn = 0;
            if y > 0 {
                let up = (y - 1) * w;
                if x > 0 && prov[up + x - 1] != 0 {
                    neighbours[nn] = prov[up + x - 1];
                    nn += 1;
                }
                if prov[up + x] != 0 {
                    neighbours[nn] = prov[up + x];
                    nn += 1;
                }
                if x + 1 < w && prov[up + x + 1] != 0 {
                    neighbours[nn] = prov[up + x + 1];
                    nn += 1;
                }
            }
            if x > 0 && prov[y * w + x - 1] != 0 {
                neighbours[nn] = prov[y * w + x - 1];
                nn += 1;
            }
            for &n in &neighbours[..nn] {
                let r = find(&mut parent, n);
                if label == 0 {
                    label = r;
                } else if r != label {
                    let (lo, hi) = if r < label { (r, label) } else { (label, r) };
                    parent[hi as usize] = lo;
                    label = lo;
                }
            }
            if label == 0 {
                label = parent.len() as u32;
                parent.push(label);
            }
            prov[y * w + x] = label;
        }
    }

    // klíč komponenty: první blok 2×2 v pořadí (řádek bloků, sloupec bloků)
    let n_prov = parent.len();
    let mut key = vec![(usize::MAX, usize::MAX); n_prov];
    for y in 0..h {
        for x in 0..w {
            let p = prov[y * w + x];
            if p == 0 {
                continue;
            }
            let r = find(&mut parent, p) as usize;
            let k = (y / 2, x / 2);
            if k < key[r] {
                key[r] = k;
            }
        }
    }
    let mut roots: Vec<usize> = (1..n_prov).filter(|&i| parent[i] as usize == i).collect();
    roots.sort_by_key(|&r| key[r]);
    let mut final_label = vec![0u32; n_prov];
    for (i, &r) in roots.iter().enumerate() {
        final_label[r] = i as u32 + 1;
    }
    let count = roots.len() + 1;

    let mut labels = Mat::new(w, h, 1);
    let mut bounds = vec![(usize::MAX, usize::MAX, 0usize, 0usize, 0usize); count];
    for y in 0..h {
        for x in 0..w {
            let p = prov[y * w + x];
            let l = if p == 0 { 0 } else { final_label[find(&mut parent, p) as usize] };
            labels.data[y * w + x] = l;
            let b = &mut bounds[l as usize];
            b.0 = b.0.min(x);
            b.1 = b.1.min(y);
            b.2 = b.2.max(x);
            b.3 = b.3.max(y);
            b.4 += 1;
        }
    }
    let stats = bounds
        .iter()
        .map(|&(x0, y0, x1, y1, area)| {
            if area == 0 {
                Stats { x: 0, y: 0, width: 0, height: 0, area: 0 }
            } else {
                Stats { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1, area }
            }
        })
        .collect();
    Components { count, labels, stats }
}
