//! Shoda výstupů milníku 4 s upstream TuzkaOCR: ALTO, PAGE XML, detekce jazyka, role řádků
//! a orientace stránky.
//!
//! Referenční data vyrábí `tools/gen_output_fixtures.py` (tests/fixtures/output,
//! tests/fixtures/orientation, tests/fixtures/lang). Testy bez ONNX Runtime skládají
//! stránku z referenčních přečtení (jako `pipeline_parity::blocks`) a ověřují XML, vstupy
//! klasifikátorů, převod souřadnic otočené stránky a jazyk bitově přesně. Testy s modely
//! jsou s feature `load-dynamic` a ONNX Runtime z Python wheelu přesné, jinak tolerantní.

mod common;

use std::path::PathBuf;
use std::time::{Duration, UNIX_EPOCH};

use common::pipeline::*;
use serde_json::Value;
use tuzka_engine::cv::Mat;
use tuzka_engine::cv::rotate::rot90;
use tuzka_engine::lang::{LANG_MODEL, LanguageDetector, normalize, tokenize};
use tuzka_engine::orientation::{ORIENTATION_MODEL, OrientationClassifier, preprocess_page};
use tuzka_engine::output::{AltoProfile, Software, UPSTREAM_VERSION, XmlOptions, alto, pagexml};
use tuzka_engine::pipeline::{
    BBox, OrientationMethod, OrientationMode, Page, PageOrientation, PageProcessor, Preprocessing, Role,
    assemble_blocks, map_blocks_back, prepare_page,
};
use tuzka_engine::role::{ROLE_MODEL, RoleClassifier, role_inputs, roles_from_logits};
use tuzka_engine::{Domain, RecognizerOptions};

fn output_fixture(case: &Case) -> Option<Value> {
    let path = common::fixtures_dir().join("output").join(&case.dir).join(format!("{}.json", case.name));
    path.exists().then(|| read_json(&path))
}

/// Stránka složená z referenčního layoutu a přečtení (bez ONNX Runtime) a připravený obraz.
fn reference_page(case: &Case) -> (Page, Mat<u8>) {
    let v = &case.v;
    let (layout, lines, img) = crop_case(case).unwrap_or_else(|e| panic!("{}: {e}", case.label()));
    let blocks = assemble_blocks(&layout, &lines, &final_results(v));
    let page = Page {
        width: img.width,
        height: img.height,
        blocks,
        mean_conf: v["mean_conf"].as_f64().unwrap(),
        img_scale: layout.img_scale,
        orientation: PageOrientation::default(),
        preprocessing: expected_preprocessing(v),
    };
    (page, img)
}

fn xml_options(o: &Value, profile: AltoProfile, language: Option<&str>) -> XmlOptions {
    let t = &o["timestamp"];
    XmlOptions {
        profile,
        page_id: o["page_id"].as_str().map(String::from),
        source_file: o["source_file"].as_str().map(String::from),
        dpi: o["dpi"].as_u64().map(|d| d as u32),
        language: language.map(String::from),
        timestamp: Some(UNIX_EPOCH + Duration::new(t[0].as_u64().unwrap(), t[1].as_u64().unwrap() as u32 * 1000)),
        ..XmlOptions::default()
    }
}

fn software(v: &Value) -> Software {
    Software {
        recognition: v["software"]["recognition"].as_str().unwrap().into(),
        layout: v["software"]["layout"].as_str().map(String::from),
        version: UPSTREAM_VERSION.into(),
        domain: None,
        port: None,
    }
}

/// Porovná XML s otiskem `[crc32, délka]`; při rozdílu ho uloží do target/test-output.
fn check_xml(xml: &str, exp: &Value, label: &str, failures: &mut Vec<String>) {
    let crc = u64::from(common::crc32(xml.as_bytes()));
    let len = xml.len() as u64;
    if crc == exp[0].as_u64().unwrap() && len == exp[1].as_u64().unwrap() {
        return;
    }
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-output");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{}.xml", label.replace('/', "_")));
    std::fs::write(&path, xml).unwrap();
    failures.push(format!(
        "{label}: XML se liší ({len} B vs {} B), uloženo do {} – porovnejte s tools/gen_output_fixtures.py --dump",
        exp[1],
        path.display()
    ));
}

fn build_all(page: &Page, o: &Value, prefix: &str, alto_basic: bool, failures: &mut Vec<String>) {
    let sw = software(o);
    let lang = o["language"].as_str();
    let ndk = alto::build_alto(page, &xml_options(&o["options"], AltoProfile::Ndk, lang), &sw).unwrap();
    check_xml(&ndk, &o["alto_ndk"], &format!("{prefix}.alto_ndk"), failures);
    if alto_basic {
        let basic = alto::build_alto(page, &xml_options(&o["options"], AltoProfile::Basic, None), &sw).unwrap();
        check_xml(&basic, &o["alto_basic"], &format!("{prefix}.alto_basic"), failures);
    }
    let pxml = pagexml::build_page_xml(page, &xml_options(&o["options"], AltoProfile::Ndk, lang), &sw).unwrap();
    check_xml(&pxml, &o["page_xml"], &format!("{prefix}.page_xml"), failures);
}

fn role_name(s: &str) -> Role {
    match s {
        "body" => Role::Body,
        "heading" => Role::Heading,
        "header" => Role::Header,
        "footer" => Role::Footer,
        "page_number" => Role::PageNumber,
        other => panic!("neznámá role {other}"),
    }
}

#[test]
fn alto_and_page_xml() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for case in all_cases() {
        let Some(o) = output_fixture(&case) else { continue };
        let (page, _) = reference_page(&case);
        let before = failures.len();
        build_all(&page, &o, &case.label(), true, &mut failures);
        if let Some(m) = o.get("meta_variant") {
            let sw = software(&o);
            let mut opts = xml_options(&o["options"], AltoProfile::Ndk, m["language"].as_str());
            opts.source_file = m["source_file"].as_str().map(String::from);
            opts.source_identifier = m["source_identifier"].as_str().map(String::from);
            opts.agency = m["agency"].as_str().map(String::from);
            opts.font_family = m["font_family"].as_str().map(String::from);
            opts.page_width_mm = m["page_width_mm"].as_f64();
            opts.dpi = None;
            let ndk = alto::build_alto(&page, &opts, &sw).unwrap();
            check_xml(&ndk, &m["alto_ndk"], &format!("{}.meta.alto_ndk", case.label()), &mut failures);
            let pxml = pagexml::build_page_xml(&page, &opts, &sw).unwrap();
            check_xml(&pxml, &m["page_xml"], &format!("{}.meta.page_xml", case.label()), &mut failures);
        }
        eprintln!("{}: {}", case.label(), if failures.len() == before { "přesně" } else { "rozdíl" });
        checked += 1;
    }
    assert!(checked >= 12, "chybí fixtures v tests/fixtures/output");
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn role_inputs_and_outputs() {
    let mut failures = Vec::new();
    let mut roles_seen = std::collections::BTreeSet::new();
    for case in all_cases() {
        let Some(o) = output_fixture(&case) else { continue };
        let (mut page, img) = reference_page(&case);
        let inputs = role_inputs(&page.blocks, &img);
        let exp = o["roles"]["lines"].as_array().unwrap();
        let n_lines = page.line_count();
        assert_eq!(exp.len(), n_lines, "{}: počet řádků", case.label());
        let mut diff = String::new();
        let mut refs = inputs.refs.iter().zip(&inputs.crops).zip(&inputs.features);
        let mut li = 0;
        for (bi, block) in page.blocks.iter().enumerate() {
            for (lj, _) in block.lines.iter().enumerate() {
                let e = &exp[li];
                li += 1;
                if e[1].is_null() {
                    if !inputs.empty.contains(&(bi, lj)) && diff.is_empty() {
                        diff = format!("řádek {bi}/{lj}: čekám prázdný výřez");
                    }
                    continue;
                }
                let Some(((&r, crop), feats)) = refs.next() else {
                    diff = format!("řádek {bi}/{lj}: chybí výřez");
                    break;
                };
                let tensor: Vec<u8> =
                    crop.data.iter().flat_map(|&v| ((f32::from(v) / 255.0 - 0.5) / 0.5).to_le_bytes()).collect();
                let feats_exp: Vec<u32> = e[2].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u32).collect();
                let feats_got: Vec<u32> = feats.iter().map(|f| f.to_bits()).collect();
                if !diff.is_empty() {
                    continue;
                }
                if r != (bi, lj) {
                    diff = format!("řádek {bi}/{lj}: pořadí výřezů {r:?}");
                } else if u64::from(common::crc32(&tensor)) != e[1].as_u64().unwrap() {
                    diff = format!("řádek {bi}/{lj}: výřez 256×32 se liší");
                } else if feats_got != feats_exp {
                    let got: Vec<f32> = feats.to_vec();
                    let want: Vec<f32> = feats_exp.iter().map(|&b| f32::from_bits(b)).collect();
                    diff = format!("řádek {bi}/{lj}: příznaky {got:?} vs {want:?}");
                } else {
                    let logits: Vec<f32> =
                        e[3].as_array().unwrap().iter().map(|b| f32::from_bits(b.as_u64().unwrap() as u32)).collect();
                    let role = roles_from_logits(&logits, 1)[0];
                    if role != role_name(e[0].as_str().unwrap()) {
                        diff = format!("řádek {bi}/{lj}: role z logitů {role:?} vs {}", e[0]);
                    }
                }
            }
        }
        // výstupy s referenčními rolemi
        let mut li = 0;
        for block in &mut page.blocks {
            for line in &mut block.lines {
                let role = role_name(exp[li][0].as_str().unwrap());
                roles_seen.insert(role);
                line.role = Some(role);
                li += 1;
            }
        }
        let before = failures.len();
        let mut ro = o["roles"].clone();
        for key in ["software", "options", "language"] {
            ro[key] = o[key].clone();
        }
        build_all(&page, &ro, &format!("{}.roles", case.label()), false, &mut failures);
        if !diff.is_empty() {
            failures.push(format!("{}: {diff}", case.label()));
        }
        eprintln!(
            "{}: {} řádků{}",
            case.label(),
            n_lines,
            if failures.len() == before && diff.is_empty() { ", přesně" } else { ", rozdíl" }
        );
    }
    assert!(roles_seen.len() >= 2, "fixtures pokrývají jen role {roles_seen:?}");
    assert!(failures.is_empty(), "{failures:#?}");
}

fn models_available(files: &[&str]) -> bool {
    let dir = models_dir();
    if let Some(missing) = files.iter().find(|f| !dir.join(f).exists()) {
        assert!(std::env::var_os("TUZKA_REQUIRE_MODELS").is_none(), "chybí model {missing}");
        eprintln!("přeskakuji: chybí {missing} (tools/fetch_models.sh)");
        return false;
    }
    true
}

#[test]
fn role_model() {
    if !models_available(&[ROLE_MODEL]) {
        return;
    }
    let clf = RoleClassifier::from_file(models_dir().join(ROLE_MODEL), 4, true).unwrap();
    let (mut total, mut differ) = (0usize, 0usize);
    let mut failures = Vec::new();
    for case in all_cases() {
        let Some(o) = output_fixture(&case) else { continue };
        let (page, img) = reference_page(&case);
        let inputs = role_inputs(&page.blocks, &img);
        if inputs.refs.is_empty() {
            continue;
        }
        let logits = clf.logits(&inputs).unwrap();
        let roles = roles_from_logits(&logits, inputs.refs.len());
        let exp: Vec<&Value> = o["roles"]["lines"].as_array().unwrap().iter().filter(|e| !e[1].is_null()).collect();
        let mut exact = true;
        for (i, e) in exp.iter().enumerate() {
            let want: Vec<u32> = e[3].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u32).collect();
            let got: Vec<u32> = logits[i * 5..i * 5 + 5].iter().map(|f| f.to_bits()).collect();
            exact &= got == want;
            total += 1;
            if roles[i] != role_name(e[0].as_str().unwrap()) {
                differ += 1;
            }
        }
        eprintln!("{}: logity {}", case.label(), if exact { "přesně" } else { "se liší" });
        if STRICT && !exact {
            failures.push(format!("{}: logity se liší", case.label()));
        }
    }
    eprintln!("role: {differ} z {total} řádků se liší");
    assert!(failures.is_empty(), "{failures:#?}");
    if STRICT {
        assert_eq!(differ, 0);
    } else {
        assert!(differ * 50 <= total, "role se liší u {differ} z {total} řádků");
    }
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|b| f32::from_bits(b.as_u64().unwrap() as u32)).collect()
}

#[test]
fn language() {
    if !models_available(&[LANG_MODEL]) {
        return;
    }
    let det = LanguageDetector::from_file(models_dir().join(LANG_MODEL)).unwrap();
    let mut failures = Vec::new();
    let check = |label: &str, text: &str, lang: Option<&str>, probs: &Value, failures: &mut Vec<String>| {
        let got = det.detect(text);
        if got != lang {
            failures.push(format!("{label}: jazyk {got:?} vs {lang:?}"));
        }
        if !probs.is_null() {
            let n = normalize(text);
            let t = tokenize(&n);
            let p = det.probabilities(&n, &t);
            let want = f32s(probs);
            let max_diff = p.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            if max_diff > 1e-5 {
                failures.push(format!("{label}: pravděpodobnosti {p:?} vs {want:?}"));
            }
        }
        eprintln!("{label}: {got:?}");
    };
    let samples = read_json(&common::fixtures_dir().join("lang/samples.json"));
    let mut langs = std::collections::BTreeSet::new();
    for (i, s) in samples.as_array().unwrap().iter().enumerate() {
        let text = s["text"].as_str().unwrap();
        assert_eq!(normalize(text), s["normalized"].as_str().unwrap(), "vzorek {i}: normalizace");
        let tokens: Vec<&str> = s["tokens"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
        assert_eq!(tokenize(&normalize(text)), tokens, "vzorek {i}: slova");
        langs.insert(s["language"].as_str().unwrap_or("-").to_string());
        check(&format!("vzorek {i}"), text, s["language"].as_str(), &s["probs"], &mut failures);
    }
    assert!(langs.len() >= 7, "vzorky pokrývají jen {langs:?}");
    for case in all_cases() {
        let Some(o) = output_fixture(&case) else { continue };
        check(&case.label(), case.v["text"].as_str().unwrap(), o["language"].as_str(), &o["lang_probs"], &mut failures);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

// --- orientace ---------------------------------------------------------------------------

fn orientation_cases() -> Vec<(String, Value)> {
    let dir = common::fixtures_dir().join("orientation");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();
    assert!(paths.len() >= 4, "chybí fixtures v {}", dir.display());
    paths.iter().map(|p| (p.file_stem().unwrap().to_string_lossy().into_owned(), read_json(p))).collect()
}

fn rotated_page(v: &Value) -> Mat<u8> {
    let path = common::fixtures_dir().join("pages").join(v["page"].as_str().unwrap());
    let img = tuzka_engine::cv::color::bgr_from_image(&image::open(&path).unwrap());
    rot90(&img, v["rot90_k"].as_u64().unwrap() as u32)
}

fn method(s: &str) -> OrientationMethod {
    match s {
        "off" => OrientationMethod::Off,
        "classifier" => OrientationMethod::Classifier,
        "probe" => OrientationMethod::Probe,
        "recheck" => OrientationMethod::Recheck,
        other => panic!("neznámá metoda {other}"),
    }
}

fn bbox4(v: &Value) -> BBox {
    BBox {
        x: v[0].as_i64().unwrap() as i32,
        y: v[1].as_i64().unwrap() as i32,
        width: v[2].as_i64().unwrap() as i32,
        height: v[3].as_i64().unwrap() as i32,
    }
}

/// První rozdíl bloků otočené stránky proti referenci.
fn rotated_blocks_diff(page: &Page, v: &Value) -> String {
    let exp = v["blocks"].as_array().unwrap();
    if page.blocks.len() != exp.len() {
        return format!("{} bloků vs {}", page.blocks.len(), exp.len());
    }
    for (bi, (b, e)) in page.blocks.iter().zip(exp).enumerate() {
        let poly = e["polygon"].as_array().map(|p| {
            p.iter().map(|q| (q[0].as_i64().unwrap() as i32, q[1].as_i64().unwrap() as i32)).collect::<Vec<_>>()
        });
        if b.polygon != poly {
            return format!("blok {bi}: obrys {:?} vs {poly:?}", b.polygon);
        }
        if b.rotation.map(i64::from) != e["rotation"].as_i64() {
            return format!("blok {bi}: otočení {:?} vs {}", b.rotation, e["rotation"]);
        }
        let el = e["lines"].as_array().unwrap();
        if b.lines.len() != el.len() {
            return format!("blok {bi}: {} řádků vs {}", b.lines.len(), el.len());
        }
        for (li, (l, x)) in b.lines.iter().zip(el).enumerate() {
            let at = format!("blok {bi} řádek {li}");
            if l.text != x["text"].as_str().unwrap() {
                return format!("{at}: text {:?} vs {}", l.text, x["text"]);
            }
            if l.bbox != bbox4(&x["bbox"]) {
                return format!("{at}: obdélník {:?} vs {}", l.bbox, x["bbox"]);
            }
            let upright = (!x["upright"].is_null()).then(|| bbox4(&x["upright"]));
            if l.upright_bbox != upright {
                return format!("{at}: vzpřímený obdélník {:?} vs {}", l.upright_bbox, x["upright"]);
            }
            if l.role.map(|r| r.as_str()) != x["role"].as_str() {
                return format!("{at}: role {:?} vs {}", l.role, x["role"]);
            }
            let spaces: Vec<[i64; 3]> = x["spaces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| [s[0].as_i64().unwrap(), s[1].as_i64().unwrap(), s[2].as_i64().unwrap()])
                .collect();
            let got: Vec<[i64; 3]> = l.spaces.iter().map(|s| [s.x.into(), s.y.into(), s.width.into()]).collect();
            if got != spaces {
                return format!("{at}: mezery {got:?} vs {spaces:?}");
            }
            let ew = x["words"].as_array().unwrap();
            if l.words.len() != ew.len() {
                return format!("{at}: {} slov vs {}", l.words.len(), ew.len());
            }
            for (wi, (w, y)) in l.words.iter().zip(ew).enumerate() {
                let wb = BBox {
                    x: y[1].as_i64().unwrap() as i32,
                    y: y[2].as_i64().unwrap() as i32,
                    width: y[3].as_i64().unwrap() as i32,
                    height: y[4].as_i64().unwrap() as i32,
                };
                let hyp = y[5].as_array().map(|h| (bbox4(&h[0]), bbox4(&h[1])));
                if w.text != y[0].as_str().unwrap() || w.bbox != wb || w.hyphen != hyp {
                    return format!("{at} slovo {wi}: {:?} {:?} {:?} vs {y}", w.text, w.bbox, w.hyphen);
                }
            }
        }
    }
    if page.text() != v["text"].as_str().unwrap() {
        return "prostý text se liší".into();
    }
    String::new()
}

fn expected_orientation(v: &Value) -> PageOrientation {
    let o = &v["orientation"];
    PageOrientation {
        angle: o["angle"].as_u64().unwrap() as u32,
        confidence: o["confidence"].as_f64(),
        classifier_confidence: o["classifier_confidence"].as_f64(),
        method: method(o["method"].as_str().unwrap()),
        recheck: o["recheck"].as_bool().unwrap(),
    }
}

fn orientation_xml(page: &Page, v: &Value, label: &str, failures: &mut Vec<String>) {
    let sw = software(v);
    // jazyk určil upstream z textu; v testu bez modelu se bere z fixture
    let language = v["language"].as_str();
    let ndk = alto::build_alto(page, &xml_options(&v["options"], AltoProfile::Ndk, language), &sw).unwrap();
    check_xml(&ndk, &v["alto_ndk"], &format!("orientation/{label}.alto_ndk"), failures);
    let pxml = pagexml::build_page_xml(page, &xml_options(&v["options"], AltoProfile::Ndk, language), &sw).unwrap();
    check_xml(&pxml, &v["page_xml"], &format!("orientation/{label}.page_xml"), failures);
}

#[test]
fn orientation_inputs_and_mapping() {
    let mut failures = Vec::new();
    let cases = all_cases();
    for (name, v) in orientation_cases() {
        let img = rotated_page(&v);
        let size = [img.width as u64, img.height as u64];
        assert_eq!(
            size.as_slice(),
            v["image_size"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect::<Vec<_>>()
        );
        let tensor: Vec<u8> = preprocess_page(&img).unwrap().iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut diff = String::new();
        if u64::from(common::crc32(&tensor)) != v["tensor_crc"].as_u64().unwrap() {
            diff = "vstup klasifikátoru orientace se liší".into();
        }
        let logits: [f32; 4] = f32s(&v["logits"]).try_into().unwrap();
        let pred = tuzka_engine::orientation::prediction_from_logits(&logits);
        if diff.is_empty() && Some(pred.confidence) != v["orientation"]["classifier_confidence"].as_f64() {
            diff =
                format!("jistota klasifikátoru {} vs {}", pred.confidence, v["orientation"]["classifier_confidence"]);
        }
        // převod souřadnic: bloky vzpřímené stránky = bloky základního případu pipeline
        if let Some(base) = v["base_case"].as_str()
            && diff.is_empty()
        {
            let case = cases.iter().find(|c| c.label() == base).unwrap_or_else(|| panic!("chybí případ {base}"));
            let (mut page, _) = reference_page(case);
            let angle = v["orientation"]["angle"].as_u64().unwrap() as u32;
            map_blocks_back(&mut page.blocks, img.width, img.height, angle);
            page.width = img.width;
            page.height = img.height;
            page.mean_conf = v["mean_conf"].as_f64().unwrap();
            page.orientation = expected_orientation(&v);
            page.preprocessing = if angle != 0 { vec![Preprocessing::Rotation { angle }] } else { vec![] };
            diff = rotated_blocks_diff(&page, &v);
            if diff.is_empty() {
                let before = failures.len();
                orientation_xml(&page, &v, &name, &mut failures);
                if failures.len() != before {
                    diff = "XML se liší".into();
                }
            }
        }
        eprintln!("{name}: {}", if diff.is_empty() { "přesně".into() } else { diff.clone() });
        if !diff.is_empty() {
            failures.push(format!("{name}: {diff}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn orientation_pages() {
    let d = Domain::Print;
    if !models_available(&[d.layout_model(), d.ocr_model(), "vocab.json", ORIENTATION_MODEL, ROLE_MODEL, LANG_MODEL]) {
        return;
    }
    let mut proc = PageProcessor::for_domain_with(models_dir(), d, &RecognizerOptions::default()).unwrap();
    // reference je z upstreamu, bez označení Rust portu
    proc.software_mut().port = None;
    let base = proc.options().clone();
    let mut failures = Vec::new();
    for (name, v) in orientation_cases() {
        let s = &v["settings"];
        let mut opts = base.clone();
        opts.orientation = OrientationMode::Auto;
        opts.orientation_threshold = s["orientation_threshold"].as_f64().unwrap();
        opts.orientation_probe = s["orientation_probe"].as_str().unwrap() == "on";
        opts.orientation_recheck = s["orientation_recheck"].as_str().unwrap() == "on";
        opts.orientation_recheck_conf = s["orientation_recheck_conf"].as_f64().unwrap();
        opts.orientation_recheck_chars = s["orientation_recheck_chars"].as_u64().unwrap() as usize;
        opts.contrast = serde_json::from_value(s["contrast"].clone()).unwrap();
        opts.roles = v["roles"].as_bool().unwrap();
        *proc.options_mut() = opts;
        let img = rotated_page(&v);
        let page = proc.process(&img).unwrap();
        let want = expected_orientation(&v);
        let text = page.text();
        let exp_text = v["text"].as_str().unwrap();
        let cer = edit_distance(&text, exp_text) as f64 / exp_text.chars().count().max(1) as f64;
        let mut exact = String::new();
        if page.orientation != want {
            exact = format!("orientace {:?} vs {want:?}", page.orientation);
        }
        if exact.is_empty() {
            exact = rotated_blocks_diff(&page, &v);
        }
        if exact.is_empty() && page.mean_conf != v["mean_conf"].as_f64().unwrap() {
            exact = format!("průměrná jistota {} vs {}", page.mean_conf, v["mean_conf"]);
        }
        let pre: Vec<(String, String)> = page.preprocessing.iter().map(Preprocessing::describe).collect();
        let pre_exp: Vec<(String, String)> = v["pre_operations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_str().unwrap().into(), p[1].as_str().unwrap().into()))
            .collect();
        if exact.is_empty() && pre != pre_exp {
            exact = format!("předzpracování {pre:?} vs {pre_exp:?}");
        }
        if exact.is_empty() {
            let opts = |profile| {
                let mut o = xml_options(&v["options"], profile, None);
                o.language = None;
                o
            };
            let mut xml_failures = Vec::new();
            check_xml(
                &proc.alto(&page, &opts(AltoProfile::Ndk)).unwrap(),
                &v["alto_ndk"],
                &format!("orientation/{name}.full.alto_ndk"),
                &mut xml_failures,
            );
            check_xml(
                &proc.page_xml(&page, &opts(AltoProfile::Ndk)).unwrap(),
                &v["page_xml"],
                &format!("orientation/{name}.full.page_xml"),
                &mut xml_failures,
            );
            if let Some(f) = xml_failures.first() {
                exact = f.clone();
            }
        }
        eprintln!(
            "{name}: úhel {} ({:?}), CER {:.3} %{}",
            page.orientation.angle,
            page.orientation.method,
            cer * 100.0,
            if exact.is_empty() { ", přesně".to_string() } else { format!(", první rozdíl: {exact}") }
        );
        if STRICT {
            if !exact.is_empty() {
                failures.push(format!("{name}: {exact}"));
            }
        } else if page.orientation.angle != want.angle
            || page.orientation.method != want.method
            || cer > common::cpu_tolerance(0.01)
        {
            failures.push(format!(
                "{name}: úhel {} ({:?}) vs {want:?}, CER {cer:.4}",
                page.orientation.angle, page.orientation.method
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn orientation_classifier_model() {
    if !models_available(&[ORIENTATION_MODEL]) {
        return;
    }
    let clf = OrientationClassifier::from_file(models_dir().join(ORIENTATION_MODEL)).unwrap();
    let mut failures = Vec::new();
    for (name, v) in orientation_cases() {
        let img = rotated_page(&v);
        let logits = clf.logits(&preprocess_page(&img).unwrap()).unwrap();
        let want = f32s(&v["logits"]);
        let max_diff = logits.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{name}: logity {logits:?}, max. rozdíl {max_diff:e}");
        if (STRICT && max_diff != 0.0) || max_diff > 1e-3 {
            failures.push(format!("{name}: logity {logits:?} vs {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn options_validation() {
    // engine s líně načítanými modely jde sdílet mezi vlákny
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PageProcessor>();
    let mut opts = Domain::Print.page_options();
    opts.orientation_threshold = 1.5;
    assert!(opts.validate().is_err());
    let img = Mat::<u8>::filled(10, 10, 3, 255);
    let prepared = prepare_page(&img, &Domain::Print.page_options()).unwrap();
    assert_eq!(prepared.image.width, 10);
}

/// Výchozí `Software` uvádí ve výstupu, že jde o Rust port.
#[test]
fn rust_port_label() {
    let cases = read_json(&common::fixtures_dir().join("output/synthetic.json"));
    let page = synthetic_page(&cases[0]);
    let sw = Software { recognition: "rec-E-v7".into(), layout: Some("dec-B-v2".into()), ..Software::default() };
    let label = format!("Rust port tuzka-engine {}", env!("CARGO_PKG_VERSION"));
    let ndk = alto::build_alto(&page, &XmlOptions::default(), &sw).unwrap();
    assert!(ndk.contains(&format!("<softwareName>TuzkaOCR ({label})</softwareName>")), "{ndk}");
    assert!(ndk.contains("<softwareVersion>1.11.1</softwareVersion>"));
    let basic =
        alto::build_alto(&page, &XmlOptions { profile: AltoProfile::Basic, ..XmlOptions::default() }, &sw).unwrap();
    let compact: String = basic.lines().map(str::trim).collect();
    assert!(compact.contains(&format!(
        "<softwareName>rec-E-v7</softwareName><applicationDescription>{label}</applicationDescription>"
    )));
    let pxml = pagexml::build_page_xml(&page, &XmlOptions::default(), &sw).unwrap();
    assert!(pxml.contains(&format!("<Creator>TuzkaOCR 1.11.1 ({label})</Creator>")), "{pxml}");
}

/// `read_image_dpi` nad PNG (`pHYs`), JPEG (JFIF v palcích i cm, EXIF) a TIFF.
#[test]
fn image_dpi() {
    let dir = common::fixtures_dir().join("dpi");
    let expected = read_json(&dir.join("expected.json"));
    let mut found = 0;
    for (name, want) in expected.as_object().unwrap() {
        let got = tuzka_engine::output::read_image_dpi(dir.join(name));
        assert_eq!(got.map(u64::from), want.as_u64(), "{name}");
        found += usize::from(got.is_some());
    }
    assert!(found >= 6, "vzorky DPI nepokrývají formáty");
}

// --- syntetické bloky ---------------------------------------------------------------------

fn synthetic_page(c: &Value) -> Page {
    let pairs = |v: &Value| -> Vec<(f64, f64)> {
        v.as_array().unwrap().iter().map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap())).collect()
    };
    let word = |w: &Value| tuzka_engine::Word {
        text: w[0].as_str().unwrap().into(),
        bbox: BBox {
            x: w[1].as_i64().unwrap() as i32,
            y: w[2].as_i64().unwrap() as i32,
            width: w[3].as_i64().unwrap() as i32,
            height: w[4].as_i64().unwrap() as i32,
        },
        conf: w[5].as_f64(),
        char_conf: f32s(&w[6]),
        hyphen: (!w[7].is_null()).then(|| (bbox4(&w[7]), bbox4(&w[8]))),
    };
    let line = |l: &Value| tuzka_engine::Line {
        text: l["text"].as_str().unwrap().into(),
        bbox: bbox4(&l["bbox"]),
        conf: l["conf"].as_f64().unwrap(),
        words: l["words"].as_array().unwrap().iter().map(word).collect(),
        polygon: pairs(&l["polygon"]),
        baseline: pairs(&l["baseline"]),
        role: l["role"].as_str().map(role_name),
        upright_bbox: (!l["upright"].is_null()).then(|| bbox4(&l["upright"])),
        spaces: l["spaces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| tuzka_engine::Space {
                x: s[0].as_i64().unwrap() as i32,
                y: s[1].as_i64().unwrap() as i32,
                width: s[2].as_i64().unwrap() as i32,
            })
            .collect(),
    };
    let blocks = c["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| tuzka_engine::Block {
            polygon: b["polygon"]
                .as_array()
                .map(|p| p.iter().map(|q| (q[0].as_i64().unwrap() as i32, q[1].as_i64().unwrap() as i32)).collect()),
            rotation: b["rotation"].as_i64().map(|r| r as i32),
            lines: b["lines"].as_array().unwrap().iter().map(line).collect(),
        })
        .collect();
    let preprocessing = c["preprocessing"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| match p["kind"].as_str().unwrap() {
            "rotation" => Preprocessing::Rotation { angle: p["angle"].as_u64().unwrap() as u32 },
            "page_contrast" => {
                Preprocessing::PageContrast { low: p["low"].as_f64().unwrap(), median: p["median"].as_f64().unwrap() }
            }
            "line_contrast" => Preprocessing::LineContrast,
            other => panic!("neznámé předzpracování {other}"),
        })
        .collect();
    Page {
        width: c["width"].as_u64().unwrap() as usize,
        height: c["height"].as_u64().unwrap() as usize,
        blocks,
        mean_conf: c["mean_conf"].as_f64().unwrap(),
        img_scale: 1.0,
        orientation: PageOrientation::default(),
        preprocessing,
    }
}

/// Ručně sestavené bloky s okrajovými případy (dělení slov, role a okraje stránky, ořez,
/// zakázané znaky, styly, otočený blok, prázdná stránka) – bez ONNX Runtime.
#[test]
fn synthetic_blocks() {
    let cases = read_json(&common::fixtures_dir().join("output/synthetic.json"));
    let mut failures = Vec::new();
    for c in cases.as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let page = synthetic_page(c);
        let sw = &c["software"];
        let software = Software {
            recognition: sw["recognition"].as_str().unwrap().into(),
            layout: sw["layout"].as_str().map(String::from),
            version: sw["version"].as_str().unwrap().into(),
            domain: sw["domain"].as_str().map(String::from),
            port: None,
        };
        let t = &c["timestamp"];
        let opts = |profile| XmlOptions {
            profile,
            page_id: c["page_id"].as_str().map(String::from),
            source_file: c["source_file"].as_str().map(String::from),
            source_identifier: c["source_identifier"].as_str().map(String::from),
            physical_img_nr: c["physical_img_nr"].as_u64().map(|n| n as u32),
            dpi: c["dpi"].as_u64().map(|d| d as u32),
            language: c["language"].as_str().map(String::from),
            agency: c["agency"].as_str().map(String::from),
            font_family: c["font_family"].as_str().map(String::from),
            timestamp: Some(UNIX_EPOCH + Duration::new(t[0].as_u64().unwrap(), t[1].as_u64().unwrap() as u32 * 1000)),
            ..XmlOptions::default()
        };
        let before = failures.len();
        for (fmt, profile) in [("alto_ndk", AltoProfile::Ndk), ("alto_basic", AltoProfile::Basic)] {
            let xml = alto::build_alto(&page, &opts(profile), &software).unwrap();
            check_xml(&xml, &c[fmt], &format!("synthetic/{name}.{fmt}"), &mut failures);
        }
        let xml = pagexml::build_page_xml(&page, &opts(AltoProfile::Ndk), &software).unwrap();
        check_xml(&xml, &c["page_xml"], &format!("synthetic/{name}.page_xml"), &mut failures);
        eprintln!("{name}: {}", if failures.len() == before { "přesně" } else { "rozdíl" });
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
