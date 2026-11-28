//! ALTO 4.4 – port `build_alto` z `tuzkaocr/alto.py` (profily NDK a základní).

use std::collections::{BTreeMap, BTreeSet};

use super::xml::Element;
use super::{AltoProfile, Software, XmlOptions, iso_timestamp, physical_page_number, sanitize_xml_id, xml_safe};
use crate::error::{Error, Result};
use crate::pipeline::{BBox, HYPHEN_CHARS, Page, Role, Space};
use crate::py;

type Rect = (i64, i64, i64, i64);

/// `_clip_rect`: obdélník oříznutý do stránky s minimální velikostí.
fn clip_rect(x: i64, y: i64, w: i64, h: i64, page_w: i64, page_h: i64, min_size: i64) -> Rect {
    let x1 = x + min_size.max(w);
    let y1 = y + min_size.max(h);
    let left = x.max(0).min(page_w - min_size);
    let top = y.max(0).min(page_h - min_size);
    let right = x1.max(left + min_size).min(page_w);
    let bottom = y1.max(top + min_size).min(page_h);
    (left, top, right - left, bottom - top)
}

fn clip_bbox(b: BBox, page_w: i64, page_h: i64) -> Rect {
    clip_rect(i64::from(b.x), i64::from(b.y), i64::from(b.width), i64::from(b.height), page_w, page_h, 1)
}

struct NWord {
    text: String,
    rect: Rect,
    conf: Option<f64>,
    char_conf: Option<Vec<f64>>,
    stem: Option<Rect>,
    hyp: Option<Rect>,
}

struct NLine<'a> {
    rect: Rect,
    role: Option<Role>,
    words: Vec<NWord>,
    spaces: &'a [Space],
    style: Option<BBox>,
}

impl NLine<'_> {
    fn style_x(&self) -> i64 {
        self.style.map_or(self.rect.0, |s| i64::from(s.x))
    }
    fn style_y(&self) -> i64 {
        self.style.map_or(self.rect.1, |s| i64::from(s.y))
    }
    fn style_w(&self) -> i64 {
        self.style.map_or(self.rect.2, |s| i64::from(s.width))
    }
    fn style_h(&self) -> i64 {
        self.style.map_or(self.rect.3, |s| i64::from(s.height))
    }
}

struct NBlock<'a> {
    index: usize,
    lines: Vec<NLine<'a>>,
    rect: Rect,
    role: Option<Role>,
    polygon: Option<Vec<(i64, i64)>>,
    rotation: Option<i32>,
}

/// `_block_role`: převažující role řádků (při shodě abecedně první), `None` pro běžný text.
pub(super) fn block_role(roles: impl Iterator<Item = Option<Role>>) -> Option<Role> {
    let mut counts: BTreeMap<&'static str, (usize, Role)> = BTreeMap::new();
    for role in roles {
        let role = role.unwrap_or(Role::Body);
        counts.entry(role.as_str()).or_insert((0, role)).0 += 1;
    }
    let mut best: Option<(usize, Role)> = None;
    for &(n, role) in counts.values() {
        if best.is_none_or(|(b, _)| n > b) {
            best = Some((n, role));
        }
    }
    best.map(|(_, r)| r).filter(|&r| r != Role::Body)
}

fn normalize_blocks(page: &Page, page_w: i64, page_h: i64) -> Vec<NBlock<'_>> {
    let mut out = Vec::new();
    for (index, block) in page.blocks.iter().enumerate() {
        let polygon =
            block.polygon.as_ref().filter(|p| !p.is_empty()).map(|p| {
                p.iter().map(|&(x, y)| (i64::from(x).clamp(0, page_w), i64::from(y).clamp(0, page_h))).collect()
            });
        let mut lines = Vec::new();
        for line in &block.lines {
            let words: Vec<NWord> = line
                .words
                .iter()
                .map(|w| {
                    let text = xml_safe(&w.text);
                    let char_conf = (!w.char_conf.is_empty())
                        .then(|| w.char_conf.iter().map(|&p| f64::from(p)).collect::<Vec<_>>())
                        .filter(|c| c.len() == text.chars().count());
                    NWord {
                        rect: clip_bbox(w.bbox, page_w, page_h),
                        conf: w.conf,
                        char_conf,
                        stem: w.hyphen.map(|(s, _)| clip_bbox(s, page_w, page_h)),
                        hyp: w.hyphen.map(|(_, h)| clip_bbox(h, page_w, page_h)),
                        text,
                    }
                })
                .filter(|w| !w.text.is_empty())
                .collect();
            if words.is_empty() {
                continue;
            }
            lines.push(NLine {
                rect: clip_bbox(line.bbox, page_w, page_h),
                role: line.role,
                words,
                spaces: &line.spaces,
                style: line.upright_bbox,
            });
        }
        if lines.is_empty() {
            continue;
        }
        let left = lines.iter().map(|l| l.rect.0).min().expect("neprázdné");
        let top = lines.iter().map(|l| l.rect.1).min().expect("neprázdné");
        let right = lines.iter().map(|l| l.rect.0 + l.rect.2).max().expect("neprázdné");
        let bottom = lines.iter().map(|l| l.rect.1 + l.rect.3).max().expect("neprázdné");
        let role = block_role(lines.iter().map(|l| l.role));
        out.push(NBlock {
            index,
            rect: (left, top, (right - left).max(1), (bottom - top).max(1)),
            role,
            lines,
            polygon,
            rotation: block.rotation,
        });
    }
    out
}

/// `_partition_page`: tisková plocha a bloky živého záhlaví, zápatí a těla.
fn partition_page(blocks: &[NBlock], page_w: i64, page_h: i64) -> (Rect, Vec<usize>, Vec<usize>, Vec<usize>) {
    if blocks.is_empty() {
        return ((0, 0, page_w, page_h), vec![], vec![], vec![]);
    }
    let role_aware = blocks.iter().any(|b| b.role.is_some());
    let mut top: BTreeSet<usize> =
        (0..blocks.len()).filter(|&i| role_aware && blocks[i].role == Some(Role::Header)).collect();
    let mut bottom: BTreeSet<usize> = (0..blocks.len())
        .filter(|&i| role_aware && matches!(blocks[i].role, Some(Role::Footer | Role::PageNumber)))
        .collect();
    let mut body: Vec<usize> = (0..blocks.len()).filter(|i| !top.contains(i) && !bottom.contains(i)).collect();
    if body.is_empty() {
        top.clear();
        bottom.clear();
        body = (0..blocks.len()).collect();
    }
    for _ in 0..=blocks.len() {
        let first = body.iter().map(|&i| blocks[i].rect.1).min().expect("neprázdné tělo");
        let last = body.iter().map(|&i| blocks[i].rect.1 + blocks[i].rect.3).max().expect("neprázdné tělo");
        let mut demoted: Vec<usize> =
            top.iter().copied().filter(|&i| blocks[i].rect.1 + blocks[i].rect.3 > first).collect();
        demoted.extend(bottom.iter().copied().filter(|&i| blocks[i].rect.1 < last));
        if demoted.is_empty() {
            break;
        }
        for i in demoted {
            top.remove(&i);
            bottom.remove(&i);
            body.push(i);
        }
        body.sort_unstable();
    }
    let px = body.iter().map(|&i| blocks[i].rect.0).min().expect("neprázdné tělo");
    let py = body.iter().map(|&i| blocks[i].rect.1).min().expect("neprázdné tělo");
    let pw = (body.iter().map(|&i| blocks[i].rect.0 + blocks[i].rect.2).max().expect("neprázdné tělo") - px).max(1);
    let ph = (body.iter().map(|&i| blocks[i].rect.1 + blocks[i].rect.3).max().expect("neprázdné tělo") - py).max(1);
    ((px, py, pw, ph), top.into_iter().collect(), bottom.into_iter().collect(), body)
}

/// `_line_pitch`: medián rozestupů horních okrajů řádků bloku.
fn line_pitch(block: &NBlock) -> Option<f64> {
    let mut tops: Vec<i64> = block.lines.iter().map(NLine::style_y).collect();
    tops.sort_unstable();
    let mut gaps: Vec<i64> = tops.windows(2).filter(|p| p[1] > p[0]).map(|p| p[1] - p[0]).collect();
    py::median_i64(&mut gaps)
}

fn em_px(line: &NLine, pitch: Option<f64>) -> f64 {
    let height = line.style_h() as f64;
    match pitch {
        Some(p) if p != 0.0 => height.min(p),
        _ => height,
    }
}

fn font_size(em: f64, dpi: u32) -> f64 {
    (em * 72.0 / f64::from(dpi.max(1))).max(1.0)
}

fn font_bucket(em: f64, dpi: u32) -> i64 {
    ((font_size(em, dpi) + 0.5) as i64).max(1)
}

/// `_align_of`: zarovnání bloku podle levých a pravých okrajů řádků.
fn align_of(block: &NBlock) -> &'static str {
    let lines = &block.lines;
    let lefts: Vec<f64> = lines.iter().map(|l| l.style_x() as f64).collect();
    let rights: Vec<f64> = lines.iter().map(|l| (l.style_x() + l.style_w()) as f64).collect();
    if lines.len() < 2 {
        return "Left";
    }
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tol = (0.02 * (max(&rights) - min(&lefts))).max(2.0);
    let left_edges = if lines.len() >= 3 && lefts[0] > min(&lefts[1..]) + tol { &lefts[1..] } else { &lefts[..] };
    let right_edges = if lines.len() >= 3 { &rights[..rights.len() - 1] } else { &rights[..] };
    let flush_left = max(left_edges) - min(left_edges) <= tol;
    let flush_right = max(right_edges) - min(right_edges) <= tol;
    match (flush_left, flush_right) {
        (true, true) => "Block",
        (true, false) => "Left",
        (false, true) => "Right",
        _ => {
            let centers: Vec<f64> = lefts.iter().zip(&rights).map(|(l, r)| (l + r) / 2.0).collect();
            if max(&centers) - min(&centers) <= tol { "Center" } else { "Left" }
        }
    }
}

struct Styles {
    /// Velikost písma (zaokrouhlená) → ID `TS<n>` a průměrná velikost; sestupně.
    text: Vec<(i64, String, f64)>,
    aligns: Vec<&'static str>,
    pitches: Vec<Option<f64>>,
    dpi: Option<u32>,
}

impl Styles {
    fn text_id(&self, bucket: i64) -> &str {
        &self.text.iter().find(|t| t.0 == bucket).expect("známá velikost").1
    }

    fn paragraph(&self, bi: usize) -> String {
        format!("PS_{}", self.aligns[bi])
    }

    fn line(&self, line: &NLine, bi: usize) -> String {
        match self.dpi.filter(|_| !self.text.is_empty()) {
            None => self.paragraph(bi),
            Some(dpi) => self.text_id(font_bucket(em_px(line, self.pitches[bi]), dpi)).to_string(),
        }
    }

    fn block(&self, block: &NBlock, bi: usize) -> String {
        let paragraph = self.paragraph(bi);
        let Some(dpi) = self.dpi.filter(|_| !self.text.is_empty()) else { return paragraph };
        let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
        for line in &block.lines {
            *counts.entry(font_bucket(em_px(line, self.pitches[bi]), dpi)).or_default() += 1;
        }
        // max(sorted(counts, reverse=True), key=counts.get): při shodě větší písmo
        let mut best: Option<(i64, usize)> = None;
        for (&bucket, &n) in counts.iter().rev() {
            if best.is_none_or(|(_, b)| n > b) {
                best = Some((bucket, n));
            }
        }
        format!("{} {paragraph}", self.text_id(best.expect("blok s řádky").0))
    }
}

/// `_collect_styles`.
fn collect_styles(blocks: &[NBlock], dpi: Option<u32>) -> Option<Styles> {
    if blocks.is_empty() {
        return None;
    }
    let pitches: Vec<Option<f64>> = blocks.iter().map(line_pitch).collect();
    let mut buckets: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    if let Some(dpi) = dpi {
        for (block, &pitch) in blocks.iter().zip(&pitches) {
            for line in &block.lines {
                let em = em_px(line, pitch);
                buckets.entry(font_bucket(em, dpi)).or_default().push(font_size(em, dpi));
            }
        }
    }
    let text = buckets
        .iter()
        .rev()
        .enumerate()
        .map(|(rank, (&bucket, sizes))| {
            (bucket, format!("TS{}", rank + 1), py::sum(sizes.iter().copied()) / sizes.len() as f64)
        })
        .collect();
    Some(Styles { text, aligns: blocks.iter().map(align_of).collect(), pitches, dpi })
}

/// `_keep_hyphen`: spojovník zůstane u čísel, před velkým písmenem a u slov se spojovníkem.
fn keep_hyphen(head: &str, tail: &str) -> bool {
    let (Some(h), Some(t)) = (head.chars().last(), tail.chars().next()) else { return false };
    py::is_digit(h) || py::is_digit(t) || py::is_upper(t) || head.chars().any(|c| HYPHEN_CHARS.contains(c))
}

type Subs = BTreeMap<(usize, usize), (&'static str, String, String)>;

/// `_plan_hyphenation`: slova rozdělená na konci řádku (`HypPart1`/`HypPart2`) a spojovníky.
fn plan_hyphenation(block: &NBlock) -> (Subs, BTreeMap<usize, char>) {
    let lines = &block.lines;
    let mut candidates: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    for li in 0..lines.len().saturating_sub(1) {
        let (current, following) = (&lines[li], &lines[li + 1]);
        let last = &current.words.last().expect("řádek se slovy").text;
        let Some(hyphen) = last.chars().last() else { continue };
        if last.chars().count() < 2 || !HYPHEN_CHARS.contains(hyphen) {
            continue;
        }
        let head = &last[..last.len() - hyphen.len_utf8()];
        let tail = &following.words[0].text;
        match tail.chars().next() {
            Some(c) if !HYPHEN_CHARS.contains(c) => {}
            _ => continue,
        }
        if !head.chars().any(py::is_alpha) {
            continue;
        }
        let height = current.rect.3.max(1) as f64;
        let gap = (following.rect.1 - current.rect.1) as f64;
        if !(0.5 * height <= gap && gap <= 3.0 * height) {
            continue;
        }
        let joined = format!("{head}{}{tail}", if keep_hyphen(head, tail) { "-" } else { "" });
        candidates.insert(li, (head.to_string(), tail.clone(), joined));
    }
    let mut unsupported: BTreeSet<usize> = candidates
        .keys()
        .copied()
        .filter(|li| candidates.contains_key(&(li + 1)) && lines[li + 1].words.len() == 1)
        .collect();
    unsupported.extend(unsupported.clone().into_iter().map(|li| li + 1));
    let mut subs = Subs::new();
    let mut hyphens = BTreeMap::new();
    for (&li, (head, tail, joined)) in &candidates {
        if unsupported.contains(&li) {
            continue;
        }
        let words = &lines[li].words;
        subs.insert((li, words.len() - 1), ("HypPart1", head.clone(), joined.clone()));
        subs.insert((li + 1, 0), ("HypPart2", tail.clone(), joined.clone()));
        hyphens.insert(li, words.last().expect("řádek se slovy").text.chars().last().expect("spojovník"));
    }
    (subs, hyphens)
}

/// `_cc_value`: jistota znaků jako číslice 0 (jistě) až 9.
fn cc_value(char_conf: Option<&[f64]>, content: &str) -> Option<String> {
    let cc = char_conf.filter(|c| !c.is_empty() && c.len() == content.chars().count())?;
    Some(cc.iter().map(|&p| char::from(b'0' + ((1.0 - p) * 9.0 + 0.5).clamp(0.0, 9.0) as u8)).collect())
}

/// `_wc_value`.
fn wc_value(conf: f64) -> String {
    format!("{:.2}", conf.clamp(0.0, 1.0))
}

fn rect_attrs(el: &mut Element, r: Rect) {
    el.attrs([
        ("HPOS", r.0.to_string()),
        ("VPOS", r.1.to_string()),
        ("WIDTH", r.2.to_string()),
        ("HEIGHT", r.3.to_string()),
    ]);
}

struct Ids {
    ndk: bool,
    tb: usize,
    tl: usize,
    st: usize,
    sp: usize,
}

impl Ids {
    fn block(&mut self, bi: usize) -> String {
        self.tb += 1;
        if self.ndk { format!("P1_TB{:04}", self.tb) } else { format!("block_{bi}") }
    }
    fn line(&mut self, bi: usize, li: usize) -> String {
        self.tl += 1;
        if self.ndk { format!("P1_TL{:04}", self.tl) } else { format!("line_{bi}_{li}") }
    }
    fn string(&mut self, bi: usize, li: usize, wi: usize) -> String {
        self.st += 1;
        if self.ndk { format!("P1_ST{:04}", self.st) } else { format!("word_{bi}_{li}_{wi}") }
    }
    fn space(&mut self) -> String {
        self.sp += 1;
        format!("P1_SP{:04}", self.sp)
    }
}

struct Ctx<'a> {
    ndk: bool,
    ids: Ids,
    styles: Option<&'a Styles>,
    language: Option<&'a str>,
    role_tags: &'a [Role],
    page_w: i64,
    page_h: i64,
}

fn emit_string(parent: &mut Element, word: &NWord, id: String, subs: Option<&(&str, String, String)>, ctx: &Ctx) {
    let mut content = word.text.clone();
    let mut rect = word.rect;
    let mut char_conf: Option<Vec<f64>> = word.char_conf.clone();
    let mut conf = word.conf;
    if let Some((kind, c, _)) = subs {
        content = c.clone();
        if *kind == "HypPart1" {
            if let Some(stem) = word.stem {
                rect = stem;
            }
            if let Some(cc) = char_conf.as_mut() {
                cc.pop();
                if !cc.is_empty() {
                    conf = Some(py::sum(cc.iter().copied()) / cc.len() as f64);
                }
            }
        }
    }
    let s = parent.sub("String");
    s.attr("ID", id).attr("CONTENT", content.as_str());
    rect_attrs(s, rect);
    if ctx.ndk {
        let cc = char_conf.as_deref().filter(|c| !c.is_empty());
        if conf.is_none()
            && let Some(cc) = cc
        {
            conf = Some(py::sum(cc.iter().copied()) / cc.len() as f64);
        }
        if let Some(conf) = conf {
            s.attr("WC", wc_value(conf));
        }
        if let Some(cc) = cc_value(cc, &content) {
            s.attr("CC", cc);
        }
        if let Some(lang) = ctx.language {
            s.attr("LANG", lang);
        }
        if let Some((kind, _, joined)) = subs {
            s.attr("SUBS_TYPE", *kind).attr("SUBS_CONTENT", joined.as_str());
        }
    }
}

fn emit_text_block(parent: &mut Element, block: &NBlock, bi_style: usize, ctx: &mut Ctx) {
    let bi = block.index;
    let tb = parent.sub("TextBlock");
    tb.attr("ID", ctx.ids.block(bi));
    if ctx.ndk
        && let Some(styles) = ctx.styles
    {
        tb.attr("STYLEREFS", styles.block(block, bi_style));
    }
    rect_attrs(tb, block.rect);
    if ctx.ndk
        && let Some(lang) = ctx.language
    {
        tb.attr("LANG", lang);
    }
    if let Some(rot) = block.rotation {
        tb.attr("ROTATION", rot.to_string());
    }
    if ctx.ndk
        && let Some(poly) = &block.polygon
    {
        let points: Vec<String> = poly.iter().map(|(x, y)| format!("{x},{y}")).collect();
        tb.sub("Shape").sub("Polygon").attr("POINTS", points.join(" "));
    }
    let (subs, hyphens) = if ctx.ndk { plan_hyphenation(block) } else { Default::default() };
    for (li, line) in block.lines.iter().enumerate() {
        let tl = tb.sub("TextLine");
        tl.attr("ID", ctx.ids.line(bi, li));
        if ctx.ndk
            && let Some(styles) = ctx.styles
        {
            tl.attr("STYLEREFS", styles.line(line, bi_style));
        }
        rect_attrs(tl, line.rect);
        if ctx.ndk
            && let Some(lang) = ctx.language
        {
            tl.attr("LANG", lang);
        }
        if let Some(role) = line.role.filter(|r| ctx.role_tags.contains(r)) {
            tl.attr("TAGREFS", format!("ROLE_{}", role.as_str()));
        }
        let words = &line.words;
        for (wi, word) in words.iter().enumerate() {
            let id = ctx.ids.string(bi, li, wi);
            emit_string(tl, word, id, subs.get(&(li, wi)), ctx);
            if wi == words.len() - 1 {
                continue;
            }
            if !ctx.ndk {
                tl.sub("SP");
                continue;
            }
            let (left, top, width) = match line.spaces.get(wi) {
                Some(s) => (i64::from(s.x), i64::from(s.y), i64::from(s.width)),
                None => {
                    let left = word.rect.0 + word.rect.2;
                    (left, line.rect.1, words[wi + 1].rect.0 - left)
                }
            };
            let hpos = left.clamp(0, ctx.page_w);
            let sp_id = ctx.ids.space();
            tl.sub("SP").attrs([
                ("ID", sp_id),
                ("HPOS", hpos.to_string()),
                ("VPOS", top.clamp(0, ctx.page_h).to_string()),
                ("WIDTH", width.clamp(0, ctx.page_w - hpos).to_string()),
            ]);
        }
        if let Some(&hyphen) = hyphens.get(&li) {
            let hyp = tl.sub("HYP");
            hyp.attr("CONTENT", hyphen.to_string());
            if let Some(r) = words.last().and_then(|w| w.hyp) {
                hyp.attrs([("HPOS", r.0.to_string()), ("VPOS", r.1.to_string()), ("WIDTH", r.2.to_string())]);
            }
        }
    }
}

fn processing_software<'a>(parent: &'a mut Element, software: &Software) -> &'a mut Element {
    let el = parent.sub("processingSoftware");
    el.sub_text("softwareCreator", "tuzkaocr");
    el.sub_text("softwareName", xml_safe(&software.name()));
    el.sub_text("softwareVersion", software.version.as_str());
    el
}

/// ALTO 4.4 stránky jako `build_alto` upstreamu. Jazyk se bere z `opts.language`
/// (bez detekce; tu dělá [`PageProcessor::alto`](crate::PageProcessor::alto)).
pub fn build_alto(page: &Page, opts: &XmlOptions, software: &Software) -> Result<String> {
    let ndk = opts.profile == AltoProfile::Ndk;
    if opts.physical_img_nr == Some(0) {
        return Err(Error::InvalidInput("physical_img_nr musí být kladné".into()));
    }
    if page.width < 1 || page.height < 1 {
        return Err(Error::InvalidInput(format!(
            "rozměry stránky musí být kladné, jsou {}x{}",
            page.width, page.height
        )));
    }
    let (page_w, page_h) = (page.width as i64, page.height as i64);
    let language = opts.language.as_deref().filter(|l| !l.is_empty());
    let agency = opts.agency.as_deref().map(py::strip).filter(|a| !a.is_empty());

    let mut alto = Element::new("alto");
    alto.attrs([
        ("xmlns", "http://www.loc.gov/standards/alto/ns-v4#".to_string()),
        ("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance".to_string()),
        (
            "xsi:schemaLocation",
            "http://www.loc.gov/standards/alto/ns-v4# http://www.loc.gov/standards/alto/v4/alto-4-4.xsd".to_string(),
        ),
        ("SCHEMAVERSION", "4.4".to_string()),
    ]);
    let desc = alto.sub("Description");
    desc.sub_text("MeasurementUnit", "pixel");
    let source_file = Some(opts.source_file()).filter(|s| !s.is_empty());
    let source_identifier = opts.source_identifier.as_deref().filter(|s| !s.is_empty());
    if ndk && (source_file.is_some() || source_identifier.is_some()) {
        let source = desc.sub("sourceImageInformation");
        if let Some(f) = source_file {
            source.sub_text("fileName", xml_safe(f));
        }
        if let Some(i) = source_identifier {
            source.sub_text("fileIdentifier", xml_safe(i));
        }
    }
    let timestamp = iso_timestamp(opts.created(), !ndk);
    if ndk {
        for (i, step) in page.preprocessing.iter().enumerate() {
            let (description, settings) = step.describe();
            let p = desc.sub("Processing");
            p.attr("ID", format!("IdPreOperation{}", i + 1));
            p.sub_text("processingCategory", "preOperation");
            p.sub_text("processingDateTime", timestamp.as_str());
            if let Some(a) = agency {
                p.sub_text("processingAgency", xml_safe(a));
            }
            p.sub_text("processingStepDescription", xml_safe(&description));
            p.sub_text("processingStepSettings", xml_safe(&settings));
            processing_software(p, software);
        }
        let steps = software.layout.iter().map(|l| ("IdLayout", "layout", l)).chain([(
            "IdRecognition",
            "recognition",
            &software.recognition,
        )]);
        for (id, description, model) in steps {
            let p = desc.sub("Processing");
            p.attr("ID", id);
            p.sub_text("processingCategory", "contentGeneration");
            p.sub_text("processingDateTime", timestamp.as_str());
            if let Some(a) = agency {
                p.sub_text("processingAgency", xml_safe(a));
            }
            p.sub_text("processingStepDescription", description);
            let sw = processing_software(p, software);
            let mut app = format!("{description} model {}", xml_safe(model));
            if let Some(d) = software.domain.as_deref().filter(|d| !d.is_empty()) {
                app.push(' ');
                app.push_str(&xml_safe(d));
            }
            sw.sub_text("applicationDescription", app);
        }
    } else {
        let steps = software.layout.iter().map(|l| ("IdLayout", "layout", l)).chain([(
            "IdRecognition",
            "recognition",
            &software.recognition,
        )]);
        for (id, description, model) in steps {
            let legacy = desc.sub("OCRProcessing");
            legacy.attr("ID", id);
            let step = legacy.sub("ocrProcessingStep");
            step.sub_text("processingDateTime", timestamp.as_str());
            step.sub_text("processingStepDescription", description);
            let sw = step.sub("processingSoftware");
            sw.sub_text("softwareCreator", "tuzkaocr");
            sw.sub_text("softwareName", model.as_str());
            if let Some(port) = software.port.as_deref().filter(|p| !p.is_empty()) {
                sw.sub_text("applicationDescription", xml_safe(port));
            }
        }
    }

    let blocks = normalize_blocks(page, page_w, page_h);
    let styles = if ndk { collect_styles(&blocks, opts.effective_dpi(page.width)) } else { None };
    if let Some(st) = &styles {
        let el = alto.sub("Styles");
        for (_, id, size) in &st.text {
            let ts = el.sub("TextStyle");
            ts.attr("ID", id.as_str());
            if let Some(family) = opts.font_family.as_deref().map(py::strip).filter(|f| !f.is_empty()) {
                ts.attr("FONTFAMILY", xml_safe(family));
            }
            ts.attr("FONTSIZE", format!("{size:.1}"));
        }
        let aligns: BTreeSet<&str> = st.aligns.iter().copied().collect();
        for align in aligns {
            el.sub("ParagraphStyle").attr("ID", format!("PS_{align}")).attr("ALIGN", align);
        }
    }
    let mut role_tags: Vec<Role> = Vec::new();
    for line in blocks.iter().flat_map(|b| &b.lines) {
        if let Some(role) = line.role.filter(|&r| r != Role::Body && !role_tags.contains(&r)) {
            role_tags.push(role);
        }
    }
    if !role_tags.is_empty() {
        let tags = alto.sub("Tags");
        for role in &role_tags {
            tags.sub("StructureTag").attr("ID", format!("ROLE_{}", role.as_str())).attr("LABEL", role.as_str());
        }
    }

    let layout = alto.sub("Layout");
    let pg = layout.sub("Page");
    pg.attr("ID", if ndk { "P1".to_string() } else { sanitize_xml_id(opts.page_id(), "page") });
    pg.attr("WIDTH", page_w.to_string()).attr("HEIGHT", page_h.to_string());
    let physical = opts
        .physical_img_nr
        .or_else(|| if ndk { source_file.and_then(physical_page_number) } else { None })
        .unwrap_or(1);
    pg.attr("PHYSICAL_IMG_NR", physical.to_string());
    if ndk {
        if let Some(lang) = language {
            pg.attr("LANG", lang);
        }
        let confidence = page.mean_conf.clamp(0.0, 1.0);
        pg.attr("ACCURACY", format!("{:.2}", confidence * 100.0));
        pg.attr("PC", format!("{confidence:.4}"));
    }

    let ((px, py_, pw, ph), top, bottom, body) = partition_page(&blocks, page_w, page_h);
    let mut ctx = Ctx {
        ndk,
        ids: Ids { ndk, tb: 0, tl: 0, st: 0, sp: 0 },
        styles: styles.as_ref(),
        language,
        role_tags: &role_tags,
        page_w,
        page_h,
    };
    let emit_into = |parent: &mut Element, members: &[usize], ctx: &mut Ctx| {
        for &i in members {
            emit_text_block(parent, &blocks[i], i, ctx);
        }
    };
    if ndk {
        let margins: [(&str, &str, Rect, &[usize]); 4] = [
            ("TopMargin", "TM", clip_rect(0, 0, page_w, py_, page_w, page_h, 0), &top),
            ("LeftMargin", "LM", clip_rect(0, py_, px, ph, page_w, page_h, 0), &[]),
            ("RightMargin", "RM", clip_rect(px + pw, py_, page_w - (px + pw), ph, page_w, page_h, 0), &[]),
            ("BottomMargin", "BM", clip_rect(0, py_ + ph, page_w, page_h - (py_ + ph), page_w, page_h, 0), &bottom),
        ];
        for (tag, code, rect, members) in margins {
            let el = pg.sub(tag);
            el.attr("ID", format!("P1_{code}0001"));
            rect_attrs(el, rect);
            emit_into(el, members, &mut ctx);
        }
    }
    let ps = pg.sub("PrintSpace");
    if ndk {
        ps.attr("ID", "P1_PS0001");
        rect_attrs(ps, (px, py_, pw, ph));
        emit_into(ps, &body, &mut ctx);
    } else {
        rect_attrs(ps, (0, 0, page_w, page_h));
        let all: Vec<usize> = (0..blocks.len()).collect();
        emit_into(ps, &all, &mut ctx);
    }

    alto.indent("  ");
    Ok(format!("<?xml version=\"1.0\" ?>\n{}\n", alto.serialize()))
}
