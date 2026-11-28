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

use common::pipeline::*;
use serde_json::Value;
use tuzka_engine::pipeline::{Block, CroppedLines, Page, PageProcessor, assemble_blocks, mean_confidence};
use tuzka_engine::{Domain, RecognizerOptions};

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

#[test]
fn crops() {
    let mut failures = Vec::new();
    for case in all_cases() {
        let diff = match crop_case(&case) {
            Ok((_, lines, _)) => {
                let d = crops_diff(&lines, &case.v);
                eprintln!(
                    "{}: {} výřezů{}",
                    case.label(),
                    lines.len(),
                    if d.is_empty() { ", přesně".into() } else { format!(", {d}") }
                );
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
            orientation: Default::default(),
            preprocessing: Vec::new(),
        };
        if diff.is_empty() && page.text() != v["text"].as_str().unwrap() {
            diff = "prostý text se liší".into();
        }
        eprintln!(
            "{}: {} bloků{}",
            case.label(),
            page.blocks.len(),
            if diff.is_empty() { ", přesně".into() } else { format!(", {diff}") }
        );
        if !diff.is_empty() {
            failures.push(format!("{}: {diff}", case.label()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(showthrough_changes > 0, "fixtures nepokrývají potlačení prosvítání");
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
        let line_count = page.line_count();
        let ref_lines =
            v["blocks"].as_array().unwrap().iter().map(|b| b["lines"].as_array().unwrap().len()).sum::<usize>();
        eprintln!(
            "{}: {line_count} řádků (ref {ref_lines}), CER {:.3} %{}",
            case.label(),
            cer * 100.0,
            if exact.is_empty() { ", přesně".to_string() } else { format!(", první rozdíl: {exact}") }
        );
        if STRICT {
            if !exact.is_empty() {
                failures.push(format!("{}: {exact}", case.label()));
            }
        } else if cer > common::cpu_tolerance(0.01) || page.preprocessing != pre || line_count != ref_lines {
            failures.push(format!(
                "{}: CER {cer:.4}, {line_count} řádků (ref {ref_lines}), předzpracování {:?}",
                case.label(),
                page.preprocessing
            ));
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
