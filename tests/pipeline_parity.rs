//! Shoda pipeline stránky s upstream TuzkaOCR (Python).
//!
//! Referenční výstupy vyrábí `tools/gen_pipeline_fixtures.py` do adresářů podle domény
//! (`print`, `kramarky`, `handwritten`) a variant nastavení (`print-contrast-*`). Testy jsou
//! ve třech úrovních:
//! - `crops`: příprava stránky a výřezy řádků z referenčního layoutu – bez ONNX Runtime,
//!   vždy bitově přesně;
//! - `blocks`: sestavení bloků, slov a textu z referenčních přečtení – bez ONNX Runtime;
//! - `page_*`: celá stránka přes modely. S feature `load-dynamic` a ONNX Runtime z Python
//!   wheelu (viz README) bitově přesně, jinak jen s malou chybovostí textu.

mod common;

use std::path::{Path, PathBuf};

use serde_json::Value;
use tuzka_engine::cv::Mat;
use tuzka_engine::cv::color::bgr_from_image;
use tuzka_engine::layout::{Layout, Point, Region, TextLine};
use tuzka_engine::pipeline::{
    BBox, Block, Contrast, CroppedLines, Page, PageOptions, PageProcessor, Preprocessing, assemble_blocks,
    contrast_stats, crop_lines, mean_confidence, prepare_page,
};
use tuzka_engine::cv::color::bgr_to_gray;
use tuzka_engine::{Domain, LineResult, RecognizerOptions, WordSpan};

const STRICT: bool = cfg!(feature = "load-dynamic");

fn models_dir() -> PathBuf {
    std::env::var_os("TUZKA_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("models"))
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .unwrap()
}

/// Případ: adresář (doména nebo varianta), stránka, reference.
struct Case {
    dir: String,
    name: String,
    v: Value,
}

impl Case {
    fn label(&self) -> String {
        format!("{}/{}", self.dir, self.name)
    }

    fn domain(&self) -> Domain {
        match self.v["domain"].as_str().unwrap() {
            "print" => Domain::Print,
            "kramarky" => Domain::Kramarky,
            "handwritten" => Domain::Handwritten,
            other => panic!("neznámá doména {other}"),
        }
    }

    /// Varianta s jiným než výchozím nastavením domény.
    fn is_variant(&self) -> bool {
        self.dir != self.v["domain"].as_str().unwrap()
    }
}

fn all_cases() -> Vec<Case> {
    let root = common::fixtures_dir().join("pipeline");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("{}: {e}", root.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    let mut out = Vec::new();
    for dir in dirs {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect();
        paths.sort();
        for p in paths {
            out.push(Case {
                dir: dir.file_name().unwrap().to_string_lossy().into_owned(),
                name: p.file_stem().unwrap().to_string_lossy().into_owned(),
                v: read_json(&p),
            });
        }
    }
    assert!(out.len() >= 12, "chybí fixtures v {}", root.display());
    out
}

fn points(v: &Value) -> Vec<Point> {
    v.as_array().unwrap().iter().map(|p| Point::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap())).collect()
}

fn parse_regions(v: &Value) -> Vec<Region> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| Region {
            polygon: points(&r["polygon"]),
            lines: r["lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| TextLine {
                    baseline: points(&l["baseline"]),
                    polygon: points(&l["polygon"]),
                    heights: (l["heights"][0].as_f64().unwrap(), l["heights"][1].as_f64().unwrap()),
                    large: l["large"].as_bool().unwrap(),
                })
                .collect(),
        })
        .collect()
}

/// Layout, ze kterého upstream vyřezával: u variant uložený ve fixture, jinak referenční
/// layout domény z tests/fixtures/layout.
fn reference_layout(case: &Case) -> Layout {
    let img_scale = case.v["img_scale"].as_f64().unwrap();
    if !case.v["regions"].is_null() {
        return Layout { regions: parse_regions(&case.v["regions"]), img_scale };
    }
    let path = common::fixtures_dir().join("layout").join(&case.dir).join(format!("{}.json", case.name));
    let v = read_json(&path);
    assert_eq!(v["img_scale"].as_f64().unwrap(), img_scale, "{}: img_scale", path.display());
    Layout { regions: parse_regions(&v["regions"]), img_scale }
}

fn page_image(v: &Value) -> Mat<u8> {
    let path = common::fixtures_dir().join("pages").join(v["page"].as_str().unwrap());
    bgr_from_image(&image::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

fn options(v: &Value) -> PageOptions {
    let s = &v["settings"];
    PageOptions {
        height_scale: s["height_scale"].as_f64().unwrap(),
        crop_endpoint_ext: s["crop_endpoint_ext"].as_f64().unwrap(),
        contrast: match s["contrast"].as_str().unwrap() {
            "off" => Contrast::Off,
            "on" => Contrast::On,
            "auto" => Contrast::Auto,
            "line" => Contrast::Line,
            other => panic!("neznámý kontrast {other}"),
        },
        contrast_ink: s["contrast_ink"].as_f64().unwrap(),
        showthrough: s["showthrough"].as_bool().unwrap(),
    }
}

fn result(v: &Value) -> LineResult {
    LineResult {
        text: v["text"].as_str().unwrap().to_owned(),
        confidence: v["conf"].as_f64().unwrap(),
        words: v["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| WordSpan {
                text: w[0].as_str().unwrap().to_owned(),
                t_start: w[1].as_u64().unwrap() as usize,
                t_end: w[2].as_u64().unwrap() as usize,
                char_ts: w[3].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as usize).collect(),
                char_conf: w[4].as_array().unwrap().iter().map(|b| f32::from_bits(b.as_u64().unwrap() as u32)).collect(),
            })
            .collect(),
    }
}

fn raw_results(v: &Value) -> Vec<LineResult> {
    v["raw_results"].as_array().unwrap().iter().map(result).collect()
}

fn final_results(v: &Value) -> Vec<LineResult> {
    let mut out = raw_results(v);
    for (k, r) in v["showthrough_changes"].as_object().unwrap() {
        out[k.parse::<usize>().unwrap()] = result(r);
    }
    out
}

/// První rozdíl výřezů proti referenci (prázdný řetězec = shoda).
fn crops_diff(got: &CroppedLines, v: &Value) -> String {
    let exp = v["crops"].as_array().unwrap();
    if got.len() != exp.len() {
        return format!("{} výřezů vs {}", got.len(), exp.len());
    }
    for (i, (c, e)) in got.crops.iter().zip(exp).enumerate() {
        let size = [e["size"][0].as_u64().unwrap() as usize, e["size"][1].as_u64().unwrap() as usize];
        if [c.gray.width, c.gray.height] != size {
            return format!("výřez {i}: rozměr {}×{} vs {}×{}", c.gray.width, c.gray.height, size[0], size[1]);
        }
        if got.regions[i] != e["region"].as_u64().unwrap() as usize {
            return format!("výřez {i}: region {} vs {}", got.regions[i], e["region"]);
        }
        let m: Vec<f64> = e["m"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        if c.m.as_slice() != m.as_slice() {
            return format!("výřez {i}: matice {:?} vs {m:?}", c.m);
        }
        let crc = common::crc32(&c.gray.data);
        if u64::from(crc) != e["crc"].as_u64().unwrap() {
            return format!("výřez {i} ({}×{}): pixely se liší (CRC {crc} vs {})", size[0], size[1], e["crc"]);
        }
        let ink = got.inks[i].as_ref().map(|g| u64::from(common::crc32(&g.data)));
        if ink != e["ink_crc"].as_u64() {
            return format!("výřez {i}: výřez před kontrastem {ink:?} vs {}", e["ink_crc"]);
        }
    }
    String::new()
}

fn bbox(v: &Value, at: usize) -> BBox {
    BBox {
        x: v[at].as_i64().unwrap() as i32,
        y: v[at + 1].as_i64().unwrap() as i32,
        width: v[at + 2].as_i64().unwrap() as i32,
        height: v[at + 3].as_i64().unwrap() as i32,
    }
}

/// První rozdíl bloků proti referenci. `layout` slouží ke kontrole účaří řádků.
fn blocks_diff(got: &[Block], v: &Value, lines: Option<&CroppedLines>) -> String {
    let exp = v["blocks"].as_array().unwrap();
    if got.len() != exp.len() {
        return format!("{} bloků vs {}", got.len(), exp.len());
    }
    let mut crop_idx = 0;
    for (bi, (b, e)) in got.iter().zip(exp).enumerate() {
        let poly = e["polygon"].as_array().map(|p| {
            p.iter().map(|q| (q[0].as_i64().unwrap() as i32, q[1].as_i64().unwrap() as i32)).collect::<Vec<_>>()
        });
        if b.polygon != poly {
            return format!("blok {bi}: obrys {:?} vs {poly:?}", b.polygon);
        }
        let el = e["lines"].as_array().unwrap();
        if b.lines.len() != el.len() {
            return format!("blok {bi}: {} řádků vs {}", b.lines.len(), el.len());
        }
        for (li, (l, x)) in b.lines.iter().zip(el).enumerate() {
            let at = format!("blok {bi} řádek {li}");
            if l.text != x["text"].as_str().unwrap() {
                return format!("{at}: text {:?} vs {:?}", l.text, x["text"]);
            }
            if l.bbox != bbox(&x["bbox"], 0) {
                return format!("{at}: obdélník {:?} vs {}", l.bbox, x["bbox"]);
            }
            if l.conf != x["conf"].as_f64().unwrap() {
                return format!("{at}: jistota {} vs {}", l.conf, x["conf"]);
            }
            let poly: Vec<(f64, f64)> = x["polygon"]
                .as_array()
                .unwrap()
                .iter()
                .map(|q| (q[0].as_f64().unwrap(), q[1].as_f64().unwrap()))
                .collect();
            if l.polygon != poly {
                return format!("{at}: čtyřúhelník {:?} vs {poly:?}", l.polygon);
            }
            if let Some(lines) = lines {
                // řádek odpovídá některému z dalších výřezů (prázdné řádky se přeskakují)
                while crop_idx < lines.len() && lines.baselines[crop_idx] != l.baseline {
                    crop_idx += 1;
                }
                if crop_idx == lines.len() {
                    return format!("{at}: účaří neodpovídá žádnému výřezu");
                }
                crop_idx += 1;
            }
            let ew = x["words"].as_array().unwrap();
            if l.words.len() != ew.len() {
                return format!("{at}: {} slov vs {}", l.words.len(), ew.len());
            }
            for (wi, (w, y)) in l.words.iter().zip(ew).enumerate() {
                let at = format!("{at} slovo {wi}");
                if w.text != y[0].as_str().unwrap() {
                    return format!("{at}: text {:?} vs {}", w.text, y[0]);
                }
                if w.bbox != bbox(y, 1) {
                    return format!("{at} {:?}: obdélník {:?} vs {y}", w.text, w.bbox);
                }
                if w.conf != y[5].as_f64() {
                    return format!("{at}: jistota {:?} vs {}", w.conf, y[5]);
                }
                let hyp = y[6].as_array().map(|h| (bbox(&h[0], 0), bbox(&h[1], 0)));
                if w.hyphen != hyp {
                    return format!("{at} {:?}: dělení {:?} vs {:?}", w.text, w.hyphen, hyp);
                }
            }
        }
    }
    String::new()
}

/// Příprava stránky (kontrast) a výřezy podle referenčního layoutu.
fn crop_case(case: &Case) -> Result<(Layout, CroppedLines, Mat<u8>), String> {
    let v = &case.v;
    let opts = options(v);
    let img = page_image(v);
    let prepared = prepare_page(&img, &opts).unwrap();
    if let Some(stats) = v["page_contrast"].as_array() {
        let exp = (stats[0].as_f64().unwrap(), stats[1].as_f64().unwrap());
        let got = contrast_stats(&bgr_to_gray(&img), true);
        if got != exp {
            return Err(format!("statistiky kontrastu {got:?} vs {exp:?}"));
        }
        let applied = opts.contrast == Contrast::On || exp.0 > opts.contrast_ink;
        if prepared.contrast != applied.then_some(exp) {
            return Err(format!("úprava kontrastu {:?}, čekáno {applied}", prepared.contrast));
        }
    }
    let layout = reference_layout(case);
    let lines = crop_lines(&prepared.image, &layout, &opts);
    let page = prepared.image.into_owned();
    Ok((layout, lines, page))
}

#[test]
fn crops() {
    let mut failures = Vec::new();
    for case in all_cases() {
        let diff = match crop_case(&case) {
            Ok((_, lines, _)) => {
                let d = crops_diff(&lines, &case.v);
                eprintln!("{}: {} výřezů{}", case.label(), lines.len(), if d.is_empty() { ", přesně".into() } else { format!(", {d}") });
                d
            }
            Err(e) => e,
        };
        if !diff.is_empty() {
            failures.push(format!("{}: {diff}", case.label()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn blocks() {
    let mut failures = Vec::new();
    let mut showthrough_changes = 0;
    for case in all_cases() {
        let v = &case.v;
        let (layout, lines, img) = match crop_case(&case) {
            Ok(x) => x,
            Err(e) => {
                failures.push(format!("{}: {e}", case.label()));
                continue;
            }
        };
        let results = final_results(v);
        showthrough_changes += v["showthrough_changes"].as_object().unwrap().len();
        assert_eq!(results.len(), lines.len(), "{}: počet přečtení", case.label());
        let blocks = assemble_blocks(&layout, &lines, &results);
        let mut diff = blocks_diff(&blocks, v, Some(&lines));
        let mean_conf = mean_confidence(&results);
        if diff.is_empty() && mean_conf != v["mean_conf"].as_f64().unwrap() {
            diff = format!("průměrná jistota {mean_conf} vs {}", v["mean_conf"]);
        }
        let page = Page {
            width: img.width,
            height: img.height,
            blocks,
            mean_conf,
            img_scale: layout.img_scale,
            preprocessing: None,
        };
        if diff.is_empty() && page.text() != v["text"].as_str().unwrap() {
            diff = "prostý text se liší".into();
        }
        eprintln!("{}: {} bloků{}", case.label(), page.blocks.len(), if diff.is_empty() { ", přesně".into() } else { format!(", {diff}") });
        if !diff.is_empty() {
            failures.push(format!("{}: {diff}", case.label()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(showthrough_changes > 0, "fixtures nepokrývají potlačení prosvítání");
}

/// Očekávané předzpracování podle `pre_operations` upstreamu.
fn expected_preprocessing(v: &Value) -> Option<Preprocessing> {
    let ops = v["pre_operations"].as_array().unwrap();
    let kinds: Vec<&str> = ops.iter().map(|op| op[0].as_str().unwrap()).collect();
    if kinds.iter().any(|k| k.starts_with("page contrast")) {
        let s = v["page_contrast"].as_array().unwrap();
        return Some(Preprocessing::PageContrast { low: s[0].as_f64().unwrap(), median: s[1].as_f64().unwrap() });
    }
    if kinds.iter().any(|k| k.starts_with("contrast of each text line")) {
        return Some(Preprocessing::LineContrast);
    }
    None
}

/// Levenshteinova vzdálenost po znacích.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + usize::from(ca != cb));
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn check_pages(variants: bool, domain: Option<Domain>) {
    let dir = models_dir();
    let mut processors: Vec<(Domain, PageProcessor)> = Vec::new();
    let mut failures = Vec::new();
    for case in all_cases() {
        if case.is_variant() != variants || domain.is_some_and(|d| d != case.domain()) {
            continue;
        }
        let d = case.domain();
        let needed = [d.layout_model(), d.ocr_model(), "vocab.json"];
        if let Some(missing) = needed.iter().find(|f| !dir.join(f).exists()) {
            assert!(std::env::var_os("TUZKA_REQUIRE_MODELS").is_none(), "chybí model {missing}");
            eprintln!("přeskakuji {}: chybí {missing} (tools/fetch_models.sh)", case.label());
            continue;
        }
        if !processors.iter().any(|(pd, _)| *pd == d) {
            let proc = PageProcessor::for_domain_with(&dir, d, &RecognizerOptions::default()).unwrap();
            processors.push((d, proc));
        }
        let proc = &mut processors.iter_mut().find(|(pd, _)| *pd == d).unwrap().1;
        let v = &case.v;
        let opts = options(v);
        if !case.is_variant() {
            assert_eq!(proc.options(), &opts, "{}: nastavení domény neodpovídá upstreamu", case.label());
        }
        *proc.options_mut() = opts;
        let page = proc.process(&page_image(v)).unwrap();
        let text = page.text();
        let exp_text = v["text"].as_str().unwrap();
        let cer = edit_distance(&text, exp_text) as f64 / exp_text.chars().count().max(1) as f64;
        let mut exact = blocks_diff(&page.blocks, v, None);
        if exact.is_empty() && page.mean_conf != v["mean_conf"].as_f64().unwrap() {
            exact = format!("průměrná jistota {} vs {}", page.mean_conf, v["mean_conf"]);
        }
        if exact.is_empty() && text != exp_text {
            exact = "prostý text se liší".into();
        }
        let pre = expected_preprocessing(v);
        if page.preprocessing != pre {
            exact = format!("předzpracování {:?} vs {pre:?}", page.preprocessing);
        }
        eprintln!(
            "{}: {} řádků (ref {}), CER {:.3} %{}",
            case.label(),
            page.line_count(),
            v["blocks"].as_array().unwrap().iter().map(|b| b["lines"].as_array().unwrap().len()).sum::<usize>(),
            cer * 100.0,
            if exact.is_empty() { ", přesně".to_string() } else { format!(", první rozdíl: {exact}") }
        );
        if STRICT {
            if !exact.is_empty() {
                failures.push(format!("{}: {exact}", case.label()));
            }
        } else if cer > 0.01 || page.preprocessing != pre {
            failures.push(format!("{}: CER {cer:.4}, předzpracování {:?}", case.label(), page.preprocessing));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn page_print() {
    check_pages(false, Some(Domain::Print));
}

#[test]
fn page_kramarky() {
    check_pages(false, Some(Domain::Kramarky));
}

#[test]
fn page_handwritten() {
    check_pages(false, Some(Domain::Handwritten));
}

#[test]
fn page_variants() {
    check_pages(true, None);
}
