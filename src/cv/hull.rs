//! `cv2.convexHull` pro body float32 (Sklanskyho algoritmus z convhull.cpp),
//! včetně pořadí a počátečního bodu výstupu.

/// Konvexní obal bodů (proti směru hodinových ručiček v obrazových souřadnicích,
/// `clockwise=False`). Vrací body v pořadí, v jakém je vrací OpenCV.
pub fn convex_hull(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let total = points.len();
    if total == 0 {
        return Vec::new();
    }
    // CHullCmpPoints: x, pak y, pak adresa (tj. původní index)
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&a, &b| {
        let (pa, pb) = (points[a], points[b]);
        pa.0.partial_cmp(&pb.0)
            .unwrap()
            .then(pa.1.partial_cmp(&pb.1).unwrap())
            .then(a.cmp(&b))
    });
    let p = |i: usize| points[order[i]];
    let (mut miny_ind, mut maxy_ind) = (0usize, 0usize);
    for i in 1..total {
        let y = p(i).1;
        if p(miny_ind).1 > y {
            miny_ind = i;
        }
        if p(maxy_ind).1 < y {
            maxy_ind = i;
        }
    }

    let mut hullbuf: Vec<usize> = Vec::with_capacity(total);
    if p(0) == p(total - 1) {
        hullbuf.push(order[0]);
    } else {
        let mut stack = vec![0usize; total + 2];
        // horní polovina
        let tl_count = sklansky(&p, 0, maxy_ind as isize, &mut stack[..], -1, 1);
        let tl: Vec<usize> = stack[..tl_count].to_vec();
        let tr_count = sklansky(&p, total as isize - 1, maxy_ind as isize, &mut stack[tl_count..], -1, -1);
        let tr: Vec<usize> = stack[tl_count..tl_count + tr_count].to_vec();
        // clockwise == false: prohodit
        let (tl, tr) = (tr, tl);
        for &i in &tl[..tl.len().saturating_sub(1)] {
            hullbuf.push(order[i]);
        }
        for i in (1..tr.len()).rev() {
            hullbuf.push(order[tr[i]]);
        }
        let stop_idx: Option<usize> = if tr.len() > 2 {
            Some(tr[1])
        } else if tl.len() > 2 {
            Some(tl[tl.len() - 2])
        } else {
            None
        };

        // dolní polovina
        let bl_count = sklansky(&p, 0, miny_ind as isize, &mut stack[..], 1, -1);
        let mut bl: Vec<usize> = stack[..bl_count].to_vec();
        let br_count = sklansky(&p, total as isize - 1, miny_ind as isize, &mut stack[bl_count..], 1, 1);
        let mut br: Vec<usize> = stack[bl_count..bl_count + br_count].to_vec();
        if let Some(stop) = stop_idx {
            let check = if bl.len() > 2 {
                Some(bl[1])
            } else if bl.len() + br.len() > 2 {
                Some(br[2 - bl.len()])
            } else {
                None
            };
            if let Some(c) = check
                && (c == stop || p(c) == p(stop))
            {
                bl.truncate(2);
                br.truncate(2);
            }
        }
        for &i in &bl[..bl.len().saturating_sub(1)] {
            hullbuf.push(order[i]);
        }
        for i in (1..br.len()).rev() {
            hullbuf.push(order[br[i]]);
        }

        rotate_to_monotone(&mut hullbuf);
    }
    hullbuf.iter().map(|&i| points[i]).collect()
}

/// Cyklický posun výstupu, aby indexy tvořily rostoucí/klesající posloupnost.
fn rotate_to_monotone(hullbuf: &mut Vec<usize>) {
    let nout = hullbuf.len();
    if nout < 3 {
        return;
    }
    let (mut min_idx, mut max_idx, mut lt) = (0usize, 0usize, 0usize);
    for i in 1..nout {
        let idx = hullbuf[i];
        lt += usize::from(hullbuf[i - 1] < idx);
        if lt > 1 && lt + 2 <= i {
            break;
        }
        if idx < hullbuf[min_idx] {
            min_idx = i;
        }
        if idx > hullbuf[max_idx] {
            max_idx = i;
        }
    }
    let mmdist = max_idx.abs_diff(min_idx);
    if (mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt + 2 >= nout) {
        let ascending = (max_idx + 1) % nout == min_idx;
        let i0 = if ascending { min_idx } else { max_idx };
        if i0 > 0 {
            let mut out = Vec::with_capacity(nout);
            let mut j = i0;
            let mut complete = true;
            for i in 0..nout {
                let curr = hullbuf[j];
                out.push(curr);
                let next_j = if j + 1 < nout { j + 1 } else { 0 };
                let next = hullbuf[next_j];
                if i < nout - 1 && (ascending != (curr < next)) {
                    complete = false;
                    break;
                }
                j = next_j;
            }
            if complete {
                *hullbuf = out;
            }
        }
    }
}

fn sign_f32(v: f32) -> i32 {
    i32::from(v > 0.0) - i32::from(v < 0.0)
}

fn sign_f64(v: f64) -> i32 {
    i32::from(v > 0.0) - i32::from(v < 0.0)
}

/// `Sklansky_<float, double>`; indexy jsou pozice v seřazeném poli.
fn sklansky(
    p: &impl Fn(usize) -> (f32, f32),
    start: isize,
    end: isize,
    stack: &mut [usize],
    nsign: i32,
    sign2: i32,
) -> usize {
    let at = |i: isize| p(i as usize);
    let incr: isize = if end > start { 1 } else { -1 };
    let (mut pprev, mut pcur) = (start, start + incr);
    let mut pnext = pcur + incr;
    let mut stacksize: usize = 3;
    if start == end || at(start) == at(end) {
        stack[0] = start as usize;
        return 1;
    }
    stack[0] = pprev as usize;
    stack[1] = pcur as usize;
    stack[2] = pnext as usize;
    let end = end + incr;
    while pnext != end {
        let cury = at(pcur).1;
        let nexty = at(pnext).1;
        let by = nexty - cury;
        if sign_f32(by) != nsign {
            let ax = at(pcur).0 - at(pprev).0;
            let bx = at(pnext).0 - at(pcur).0;
            let ay = cury - at(pprev).1;
            let convexity = f64::from(ay) * f64::from(bx) - f64::from(ax) * f64::from(by);
            if sign_f64(convexity) == sign2 && (ax != 0.0 || ay != 0.0) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[stacksize] = pnext as usize;
                stacksize += 1;
            } else if pprev == start {
                pcur = pnext;
                stack[1] = pcur as usize;
                pnext += incr;
                stack[2] = pnext as usize;
            } else {
                stack[stacksize - 2] = pnext as usize;
                pcur = pprev;
                pprev = stack[stacksize - 4] as isize;
                stacksize -= 1;
            }
        } else {
            pnext += incr;
            stack[stacksize - 1] = pnext as usize;
        }
    }
    stacksize - 1
}
