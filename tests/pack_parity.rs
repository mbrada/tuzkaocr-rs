//! Shoda doménových balíčků s upstream TuzkaOCR (`tuzkaocr/domains.py`).
//!
//! Referenční data vyrábí `tools/gen_pack_fixtures.py` (tests/fixtures/packs). Případy
//! manifestu a registru se rozbalí do dočasného adresáře a porovná se, zda se balíček
//! načte a s jakými údaji, případně že selže. Balíčky ze skutečných modelů se sestaví
//! z adresáře modelů (pevné odkazy) a zpracuje se s nimi stránka.

mod common;

use std::path::{Path, PathBuf};

use common::pipeline::{STRICT, edit_distance, models_dir, read_json};
use serde_json::{Map, Value, json};
use tuzka_engine::cv::color::bgr_from_image;
use tuzka_engine::domains::{DomainPack, DomainRegistry, PackSettings, PackState, domain_name};
use tuzka_engine::layout::ReadingOrder;
use tuzka_engine::output::{AltoProfile, XmlOptions};
use tuzka_engine::pipeline::OrientationMode;
use tuzka_engine::{PageProcessor, RecognizerOptions};

fn packs_dir() -> PathBuf {
    common::fixtures_dir().join("packs")
}

/// Čistý dočasný adresář pro test.
fn tmp(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("packs").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(unix)]
fn symlink(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).unwrap();
    true
}

#[cfg(not(unix))]
fn symlink(_: &Path, _: &Path) -> bool {
    false
}

fn write_files(dir: &Path, files: &Value) {
    std::fs::create_dir_all(dir).unwrap();
    for (name, text) in files.as_object().unwrap() {
        if let Some(t) = text.as_str() {
            std::fs::write(dir.join(name), t).unwrap();
        }
    }
}

/// Vytvoří případ v `root`; `None`, pokud ho platforma neumí (symbolické odkazy).
fn materialize(case: &Value, root: &Path) -> Option<PathBuf> {
    let name = case["name"].as_str().unwrap();
    let path = root.join(name);
    match case["kind"].as_str().unwrap() {
        "tpack" => Some(packs_dir().join(name)),
        "entry-symlink" => symlink(&root.join(case["target"].as_str().unwrap()), &path).then_some(path),
        _ => {
            write_files(&path, &case["files"]);
            if let Some(link) = case["symlink"].as_str() {
                let real = format!("_{link}");
                std::fs::rename(path.join(link), path.join(&real)).unwrap();
                if !symlink(Path::new(&real), &path.join(link)) {
                    return None;
                }
            }
            Some(path)
        }
    }
}

fn settings_json(s: &PackSettings) -> Value {
    let mut m = Map::new();
    let on_off = |b: bool| json!(if b { "on" } else { "off" });
    if let Some(v) = s.orientation {
        m.insert("orientation".into(), json!(if v == OrientationMode::Auto { "auto" } else { "off" }));
    }
    if let Some(v) = s.orientation_threshold {
        m.insert("orientation_threshold".into(), json!(v));
    }
    if let Some(v) = s.orientation_probe {
        m.insert("orientation_probe".into(), on_off(v));
    }
    if let Some(v) = s.orientation_recheck {
        m.insert("orientation_recheck".into(), on_off(v));
    }
    if let Some(v) = s.contrast {
        m.insert("contrast".into(), serde_json::to_value(v).unwrap());
    }
    if let Some(v) = s.contrast_ink {
        m.insert("contrast_ink".into(), json!(v));
    }
    if let Some(v) = s.reading_order {
        m.insert("reading_order".into(), json!(if v == ReadingOrder::Columns { "columns" } else { "basic" }));
    }
    if let Some(v) = s.height_scale {
        m.insert("height_scale".into(), json!(v));
    }
    for (key, v) in
        [("large_text", s.large_text), ("adaptive_downsample", s.adaptive_downsample), ("showthrough", s.showthrough)]
    {
        if let Some(v) = v {
            m.insert(key.into(), json!(v));
        }
    }
    Value::Object(m)
}

fn pack_json(p: &DomainPack) -> Value {
    json!({
        "ok": true,
        "name": p.name, "version": p.version, "title": p.title, "base": domain_name(p.base),
        "default": p.default, "requires": p.requires, "description": p.description,
        "author": p.author, "license": p.license,
        "models": {"ocr": p.models.ocr, "vocab": p.models.vocab, "layout": p.models.layout},
        "settings": settings_json(&p.settings),
        "sha256": p.sha256,
    })
}

#[test]
fn manifest_cases() {
    let cases = read_json(&packs_dir().join("manifest.json"));
    let root = tmp("manifest");
    let cache = tmp("manifest-cache");
    let mut failures = Vec::new();
    let mut checked = 0;
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let Some(path) = materialize(case, &root) else {
            eprintln!("{name}: přeskočeno (symbolické odkazy)");
            continue;
        };
        let exp = &case["expected"];
        let got = DomainPack::open_with_cache(&path, &cache);
        let ok = exp["ok"].as_bool().unwrap();
        match (&got, ok) {
            (Ok(p), true) => {
                let mut want = exp.clone();
                want.as_object_mut().unwrap().remove("error");
                if pack_json(p) != want {
                    failures.push(format!("{name}: {} vs {want}", pack_json(p)));
                }
                if name == "ok-full" && p.warnings.len() != 2 {
                    failures.push(format!("{name}: upozornění {:?}", p.warnings));
                }
            }
            (Err(_), false) => {}
            (Ok(_), false) => failures.push(format!("{name}: načetl se, upstream hlásí {}", exp["error"])),
            (Err(e), true) => failures.push(format!("{name}: {e}, upstream ho načte")),
        }
        eprintln!(
            "{name}: {}",
            match &got {
                Ok(_) => "načten".to_string(),
                Err(e) => e.to_string(),
            }
        );
        checked += 1;
    }
    assert!(checked >= 60, "chybí případy");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `.tpack` se rozbalí jen jednou (značka `.complete` s otiskem).
#[test]
fn tpack_cache_reused() {
    let cache = tmp("reuse-cache");
    let a = DomainPack::open_with_cache(packs_dir().join("tpack-deflate.tpack"), &cache).unwrap();
    let marker = a.path.join(".complete");
    let before = std::fs::metadata(&marker).unwrap().modified().unwrap();
    let b = DomainPack::open_with_cache(packs_dir().join("tpack-deflate.tpack"), &cache).unwrap();
    assert_eq!(a.path, b.path);
    assert_eq!(std::fs::metadata(&marker).unwrap().modified().unwrap(), before);
    assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 1, "v mezipaměti zůstal dočasný adresář");
}

fn state_name(s: PackState) -> &'static str {
    match s {
        PackState::Ok => "ok",
        PackState::Skipped => "skipped",
        PackState::Error => "error",
    }
}

fn statuses_json(reg: &DomainRegistry) -> Value {
    Value::Array(
        reg.statuses()
            .iter()
            .map(|s| {
                json!({
                    "source": s.source.file_name().unwrap().to_string_lossy(),
                    "name": s.name, "version": s.version, "title": s.title, "base": s.base,
                    "ocr_model": s.ocr_model, "default": s.default, "status": state_name(s.state),
                })
            })
            .collect(),
    )
}

#[test]
fn registry() {
    let scenarios = read_json(&packs_dir().join("registry.json"));
    let cache = tmp("registry-cache");
    let mut failures = Vec::new();
    for (name, sc) in scenarios.as_object().unwrap() {
        let dir = tmp(&format!("registry-{name}"));
        for (entry, e) in sc["entries"].as_object().unwrap() {
            match e["kind"].as_str().unwrap() {
                "tpack" => {
                    std::fs::copy(packs_dir().join(e["copy"].as_str().unwrap()), dir.join(entry)).unwrap();
                }
                "file" => std::fs::write(dir.join(entry), "poznámka").unwrap(),
                _ => write_files(&dir.join(entry), &e["files"]),
            }
        }
        let scan = DomainRegistry::scan_with_cache(&dir, &cache);
        let exp = &sc["scan"];
        match (&scan, exp["ok"].as_bool().unwrap()) {
            (Ok(reg), true) => {
                let got = json!({"ok": true, "default": reg.default_name(), "names": reg.names(), "statuses": statuses_json(reg)});
                if &got != exp {
                    failures.push(format!("{name}: {got} vs {exp}"));
                }
            }
            (Err(_), false) => {}
            (Ok(_), false) => failures.push(format!("{name}: načetl se, upstream hlásí {}", exp["error"])),
            (Err(e), true) => failures.push(format!("{name}: {e}")),
        }
        let check = DomainRegistry::check(&dir, &cache);
        let got =
            json!({"errors": check.errors().len(), "default": check.default_name(), "statuses": statuses_json(&check)});
        if got != sc["check"] {
            failures.push(format!("{name} (kontrola): {got} vs {}", sc["check"]));
        }
        eprintln!(
            "{name}: {}",
            match &scan {
                Ok(r) => format!("výchozí {}", r.default_name()),
                Err(e) => e.to_string(),
            }
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Balíček ze skutečných modelů v dočasném adresáři; `None` bez modelů.
fn build_pack(name: &str, case: &Value) -> Option<PathBuf> {
    let models = models_dir();
    let files = case["files"].as_object().unwrap();
    if let Some(missing) = files.values().map(|v| v.as_str().unwrap()).find(|f| !models.join(f).exists()) {
        assert!(std::env::var_os("TUZKA_REQUIRE_MODELS").is_none(), "chybí model {missing}");
        eprintln!("přeskakuji {name}: chybí {missing}");
        return None;
    }
    let root = tmp(&format!("page-{name}"));
    let dir = root.join(name);
    std::fs::create_dir(&dir).unwrap();
    for (dst, src) in files {
        let src = models.join(src.as_str().unwrap());
        if std::fs::hard_link(&src, dir.join(dst)).is_err() {
            std::fs::copy(&src, dir.join(dst)).unwrap();
        }
    }
    std::fs::write(dir.join("domain.json"), serde_json::to_string_pretty(&case["manifest"]).unwrap()).unwrap();
    Some(dir)
}

#[test]
fn pack_settings_and_pages() {
    let cases = read_json(&packs_dir().join("pages.json"));
    let mut failures = Vec::new();
    for (name, case) in cases.as_object().unwrap() {
        let Some(dir) = build_pack(name, case) else { continue };
        let pack = DomainPack::open(&dir).unwrap_or_else(|e| panic!("{name}: {e}"));
        // build_domain_config
        let c = &case["config"];
        let po = pack.page_options();
        let lo = pack.layout_options();
        let on = |k: &str| c[k].as_str() == Some("on");
        let got = json!({
            "height_scale": po.height_scale, "crop_endpoint_ext": po.crop_endpoint_ext,
            "contrast": serde_json::to_value(po.contrast).unwrap(), "contrast_ink": po.contrast_ink as i64,
            "showthrough": po.showthrough,
            "orientation": if po.orientation == OrientationMode::Auto { "auto" } else { "off" },
            "orientation_threshold": po.orientation_threshold,
            "probe": po.orientation_probe, "recheck": po.orientation_recheck,
            "column_split": lo.column_split,
            "reading_order": if lo.reading_order == ReadingOrder::Columns { "columns" } else { "basic" },
            "large_text": lo.large_text, "line_height": lo.line_height,
        });
        let want = json!({
            "height_scale": c["height_scale"], "crop_endpoint_ext": c["crop_endpoint_ext"],
            "contrast": c["contrast"], "contrast_ink": c["contrast_ink"], "showthrough": c["showthrough"],
            "orientation": c["orientation"], "orientation_threshold": c["orientation_threshold"],
            "probe": on("orientation_probe"), "recheck": on("orientation_recheck"),
            "column_split": c["column_split"], "reading_order": c["reading_order"],
            "large_text": c["large_text"],
            "line_height": if c["adaptive_downsample"].as_bool().unwrap() { c["layout_line_height"].clone() } else { Value::Null },
        });
        if got != want {
            failures.push(format!("{name}: nastavení {got} vs {want}"));
        }
        assert_eq!(
            pack.software_version(),
            format!("1.11.1+{}.{}", c["domain_name"].as_str().unwrap(), c["domain_version"].as_str().unwrap())
        );
        let reg = DomainRegistry::scan_with_cache(dir.parent().unwrap(), &tmp(&format!("page-{name}-cache"))).unwrap();
        assert_eq!(reg.default_name(), case["default_domain"].as_str().unwrap(), "{name}: výchozí doména");

        let d = pack.base;
        let base_files = ["vocab.json", "orient-A.onnx", "lang-A-v1.npz", d.layout_model()];
        if base_files.iter().any(|f| !models_dir().join(f).exists()) {
            continue;
        }
        let mut proc = PageProcessor::for_pack(models_dir(), &pack, &RecognizerOptions::default()).unwrap();
        proc.software_mut().port = None;
        let path = common::fixtures_dir().join("pages").join(case["page"].as_str().unwrap());
        let page = proc.process(&bgr_from_image(&image::open(&path).unwrap())).unwrap();
        let text = page.text();
        let exp_text = case["text"].as_str().unwrap();
        let cer = edit_distance(&text, exp_text) as f64 / exp_text.chars().count().max(1) as f64;
        let o = &case["options"];
        let t = &o["timestamp"];
        let opts = XmlOptions {
            profile: AltoProfile::Ndk,
            page_id: o["page_id"].as_str().map(String::from),
            source_file: o["source_file"].as_str().map(String::from),
            dpi: o["dpi"].as_u64().map(|d| d as u32),
            timestamp: Some(
                std::time::UNIX_EPOCH
                    + std::time::Duration::new(t[0].as_u64().unwrap(), t[1].as_u64().unwrap() as u32 * 1000),
            ),
            ..XmlOptions::default()
        };
        let crc = |xml: String| json!([common::crc32(xml.as_bytes()), xml.len()]);
        let alto = crc(proc.alto(&page, &opts).unwrap());
        let pxml = crc(proc.page_xml(&page, &opts).unwrap());
        let exact = text == exp_text && alto == case["alto_ndk"] && pxml == case["page_xml"];
        eprintln!("{name}: CER {:.3} %, {}", cer * 100.0, if exact { "přesně" } else { "XML nebo text se liší" });
        if (STRICT && !exact) || cer > common::cpu_tolerance(0.01) {
            failures.push(format!(
                "{name}: CER {cer:.4}, ALTO {alto} vs {}, PAGE {pxml} vs {}",
                case["alto_ndk"], case["page_xml"]
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
