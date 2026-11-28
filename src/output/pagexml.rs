//! PAGE XML 2019 – port `build_page_xml` z `tuzkaocr/pagexml.py`.

use super::alto::block_role;
use super::xml::Element;
use super::{Software, XmlOptions, iso_timestamp, xml_safe};
use crate::error::{Error, Result};
use crate::numpy::py_round;
use crate::pipeline::{BBox, Page, Role, Word};
use crate::py;

const PAGE_NS: &str = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15";

fn region_type(role: Option<Role>) -> &'static str {
    match role {
        Some(Role::Heading) => "heading",
        Some(Role::Header) => "header",
        Some(Role::Footer) => "footer",
        Some(Role::PageNumber) => "page-number",
        _ => "paragraph",
    }
}

fn language_name(code: &str) -> Option<&'static str> {
    Some(match code {
        "cs" => "Czech",
        "de" => "German",
        "en" => "English",
        "sk" => "Slovak",
        "pl" => "Polish",
        "la" => "Latin",
        _ => return None,
    })
}

/// `_points`: body zaokrouhlené a oříznuté do stránky, bez opakování; `None` pod 2 body.
fn points(pts: impl IntoIterator<Item = (f64, f64)>, page_w: i64, page_h: i64) -> Option<String> {
    let mut clipped: Vec<(i64, i64)> = Vec::new();
    for (x, y) in pts {
        let p = (py_round(x).clamp(0, page_w - 1), py_round(y).clamp(0, page_h - 1));
        if clipped.last() != Some(&p) {
            clipped.push(p);
        }
    }
    if clipped.len() > 1 && clipped.first() == clipped.last() {
        clipped.pop();
    }
    if clipped.len() < 2 {
        return None;
    }
    Some(clipped.iter().map(|(x, y)| format!("{x},{y}")).collect::<Vec<_>>().join(" "))
}

/// `_rect_points`.
fn rect_points(x: f64, y: f64, w: f64, h: f64, page_w: i64, page_h: i64) -> String {
    let (x1, y1) = (x + w.max(1.0), y + h.max(1.0));
    points([(x, y), (x1, y), (x1, y1), (x, y1)], page_w, page_h).unwrap_or_else(|| "0,0 1,1".into())
}

fn box_points(b: BBox, page_w: i64, page_h: i64) -> String {
    rect_points(f64::from(b.x), f64::from(b.y), f64::from(b.width), f64::from(b.height), page_w, page_h)
}

fn conf_attr(v: f64) -> String {
    format!("{:.4}", v.clamp(0.0, 1.0))
}

fn text_equiv(parent: &mut Element, text: String, conf: Option<f64>) {
    let eq = parent.sub("TextEquiv");
    if let Some(c) = conf {
        eq.attr("conf", conf_attr(c));
    }
    eq.sub_text("Unicode", text);
}

/// `_word_conf`.
fn word_conf(w: &Word) -> Option<f64> {
    w.conf.or_else(|| {
        (!w.char_conf.is_empty()).then(|| py::sum(w.char_conf.iter().map(|&c| f64::from(c))) / w.char_conf.len() as f64)
    })
}

fn polygon_points(pts: &[(f64, f64)], page_w: i64, page_h: i64) -> Option<String> {
    if pts.is_empty() { None } else { points(pts.iter().copied(), page_w, page_h) }
}

/// PAGE XML stránky jako `build_page_xml` upstreamu. Jazyk se bere z `opts.language`.
pub fn build_page_xml(page: &Page, opts: &XmlOptions, software: &Software) -> Result<String> {
    if page.width < 1 || page.height < 1 {
        return Err(Error::InvalidInput(format!(
            "rozměry stránky musí být kladné, jsou {}x{}",
            page.width, page.height
        )));
    }
    let (page_w, page_h) = (page.width as i64, page.height as i64);
    let mut root = Element::new("PcGts");
    root.attrs([
        ("xmlns", PAGE_NS.to_string()),
        ("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance".to_string()),
        ("xsi:schemaLocation", format!("{PAGE_NS} {PAGE_NS}/pagecontent.xsd")),
    ]);
    let timestamp = iso_timestamp(opts.created(), false);
    let meta = root.sub("Metadata");
    meta.sub_text("Creator", xml_safe(&software.creator()));
    meta.sub_text("Created", timestamp.as_str());
    meta.sub_text("LastChange", timestamp.as_str());
    let items = software
        .layout
        .iter()
        .map(|l| ("layout", l.as_str()))
        .chain([("recognition", software.recognition.as_str())])
        .chain(software.domain.iter().filter(|d| !d.is_empty()).map(|d| ("domain", d.as_str())));
    for (name, value) in items {
        meta.sub("MetadataItem").attrs([
            ("type", "processingStep".to_string()),
            ("name", name.to_string()),
            ("value", xml_safe(value)),
        ]);
    }

    let pg = root.sub("Page");
    pg.attrs([
        ("imageFilename", xml_safe(Some(opts.source_file()).filter(|s| !s.is_empty()).unwrap_or(opts.page_id()))),
        ("imageWidth", page_w.to_string()),
        ("imageHeight", page_h.to_string()),
    ]);
    if let Some(name) = opts.language.as_deref().and_then(language_name) {
        pg.attr("primaryLanguage", name);
    }

    let regions: Vec<_> = page
        .blocks
        .iter()
        .filter_map(|block| {
            let lines: Vec<_> = block
                .lines
                .iter()
                .filter_map(|line| {
                    let words: Vec<&Word> = line.words.iter().filter(|w| !xml_safe(&w.text).is_empty()).collect();
                    (!words.is_empty()).then_some((line, words))
                })
                .collect();
            (!lines.is_empty()).then_some((block, lines))
        })
        .collect();
    if !regions.is_empty() {
        let group = pg.sub("ReadingOrder").sub("OrderedGroup");
        group.attr("id", "ro_1");
        for ri in 0..regions.len() {
            group.sub("RegionRefIndexed").attr("index", ri.to_string()).attr("regionRef", format!("r{:04}", ri + 1));
        }
    }
    for (ri, (block, lines)) in regions.iter().enumerate() {
        let region_id = format!("r{:04}", ri + 1);
        let region = pg.sub("TextRegion");
        region.attrs([
            ("id", region_id.clone()),
            ("custom", format!("readingOrder {{index:{ri};}}")),
            ("type", region_type(block_role(lines.iter().map(|(l, _)| l.role))).to_string()),
        ]);
        let mut region_points = block
            .polygon
            .as_ref()
            .filter(|p| !p.is_empty())
            .and_then(|p| points(p.iter().map(|&(x, y)| (f64::from(x), f64::from(y))), page_w, page_h));
        if region_points.as_ref().is_none_or(|p| p.matches(' ').count() < 2) {
            let left = lines.iter().map(|(l, _)| l.bbox.x).min().expect("neprázdné");
            let top = lines.iter().map(|(l, _)| l.bbox.y).min().expect("neprázdné");
            let right = lines.iter().map(|(l, _)| l.bbox.x + l.bbox.width).max().expect("neprázdné");
            let bottom = lines.iter().map(|(l, _)| l.bbox.y + l.bbox.height).max().expect("neprázdné");
            region_points = Some(rect_points(
                f64::from(left),
                f64::from(top),
                f64::from(right - left),
                f64::from(bottom - top),
                page_w,
                page_h,
            ));
        }
        region.sub("Coords").attr("points", region_points.expect("body regionu"));

        let mut region_text = Vec::new();
        for (li, (line, words)) in lines.iter().enumerate() {
            let line_id = format!("{region_id}_l{:04}", li + 1);
            let mut custom = format!("readingOrder {{index:{li};}}");
            if let Some(role) = line.role.filter(|&r| r != Role::Body) {
                custom.push_str(&format!(" structure {{type:{};}}", role.as_str()));
            }
            let tl = region.sub("TextLine");
            tl.attr("id", line_id.as_str()).attr("custom", custom);
            let line_points = polygon_points(&line.polygon, page_w, page_h)
                .filter(|p| p.matches(' ').count() >= 2)
                .unwrap_or_else(|| box_points(line.bbox, page_w, page_h));
            tl.sub("Coords").attr("points", line_points);
            if let Some(baseline) = polygon_points(&line.baseline, page_w, page_h) {
                tl.sub("Baseline").attr("points", baseline);
            }
            for (wi, word) in words.iter().enumerate() {
                let w = tl.sub("Word");
                w.attr("id", format!("{line_id}_w{:04}", wi + 1));
                w.sub("Coords").attr("points", box_points(word.bbox, page_w, page_h));
                text_equiv(w, xml_safe(&word.text), word_conf(word));
            }
            let source = if line.text.is_empty() {
                words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
            } else {
                line.text.clone()
            };
            let text = py::strip(&xml_safe(&source)).to_string();
            text_equiv(tl, text.clone(), Some(line.conf));
            region_text.push(text);
        }
        text_equiv(region, region_text.join("\n"), None);
    }

    root.indent("  ");
    Ok(format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n{}\n", root.serialize()))
}
