//! Shoda detekce layoutu s upstream TuzkaOCR (Python).
//!
//! Referenční výstupy vyrábí `tools/gen_layout_fixtures.py`. S feature `load-dynamic`
//! a stejnou knihovnou ONNX Runtime jako upstream (viz README) se vyžaduje přesná shoda
//! všech souřadnic; s jiným buildem runtime jen shoda řádků v toleranci.

mod common;

use std::path::{Path, PathBuf};

use serde_json::Value;
use tuzka_engine::cv::color::bgr_from_image;
use tuzka_engine::layout::{Domain, Layout, LayoutDetector, LayoutOptions, Point, ReadingOrder};

const STRICT: bool = cfg!(feature = "load-dynamic");

fn models_dir() -> PathBuf {
    std::env::var_os("TUZKA_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("models"))
}

fn points(v: &Value) -> Vec<Point> {
    v.as_array().unwrap().iter().map(|p| Point::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap())).collect()
}

struct ExpectedLine {
    baseline: Vec<Point>,
    polygon: Vec<Point>,
    heights: (f64, f64),
    large: bool,
}

struct ExpectedRegion {
    polygon: Vec<Point>,
    lines: Vec<ExpectedLine>,
}

fn expected_regions(v: &Value) -> Vec<ExpectedRegion> {
    v["regions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| ExpectedRegion {
            polygon: points(&r["polygon"]),
            lines: r["lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| ExpectedLine {
                    baseline: points(&l["baseline"]),
                    polygon: points(&l["polygon"]),
                    heights: (l["heights"][0].as_f64().unwrap(), l["heights"][1].as_f64().unwrap()),
                    large: l["large"].as_bool().unwrap(),
                })
                .collect(),
        })
        .collect()
}

/// První rozdíl proti referenci (prázdný řetězec = přesná shoda).
fn exact_diff(got: &Layout, exp: &[ExpectedRegion], img_scale: f64) -> String {
    if got.img_scale != img_scale {
        return format!("img_scale {} vs {}", got.img_scale, img_scale);
    }
    if got.regions.len() != exp.len() {
        return format!("{} regionů vs {}", got.regions.len(), exp.len());
    }
    for (ri, (g, e)) in got.regions.iter().zip(exp).enumerate() {
        if g.lines.len() != e.lines.len() {
            return format!("region {ri}: {} řádků vs {}", g.lines.len(), e.lines.len());
        }
        for (li, (gl, el)) in g.lines.iter().zip(&e.lines).enumerate() {
            if gl.baseline != el.baseline {
                return format!("region {ri} řádek {li}: účaří {:?} vs {:?}", gl.baseline, el.baseline);
            }
            if gl.heights != el.heights {
                return format!("region {ri} řádek {li}: výšky {:?} vs {:?}", gl.heights, el.heights);
            }
            if gl.polygon != el.polygon {
                return format!("region {ri} řádek {li}: obrys {:?} vs {:?}", gl.polygon, el.polygon);
            }
            if gl.large != el.large {
                return format!("region {ri} řádek {li}: large {} vs {}", gl.large, el.large);
            }
        }
        if g.polygon != e.polygon {
            return format!("region {ri}: obal {:?} vs {:?}", g.polygon, e.polygon);
        }
    }
    String::new()
}

/// Podíl referenčních řádků, ke kterým existuje řádek s účařím do `tol` pixelů map
/// (počátek, konec i střed), a zda sedí pořadí čtení spárovaných řádků.
fn loose_match(got: &Layout, exp: &[ExpectedRegion], tol: f64) -> (f64, f64) {
    let ends = |b: &[Point]| {
        let n = b.len();
        (b[0], b[n - 1], b[n / 2])
    };
    let close = |a: Point, b: Point| (a.x - b.x).abs() <= tol && (a.y - b.y).abs() <= tol;
    let got_lines: Vec<(Point, Point, Point)> =
        got.regions.iter().flat_map(|r| r.lines.iter().map(|l| ends(&l.baseline))).collect();
    let mut matched = Vec::new();
    let mut total = 0;
    for el in exp.iter().flat_map(|r| r.lines.iter()) {
        total += 1;
        let (a, b, c) = ends(&el.baseline);
        if let Some(i) = got_lines.iter().position(|&(x, y, z)| close(a, x) && close(b, y) && close(c, z)) {
            matched.push(i);
        }
    }
    let in_order = matched.windows(2).filter(|w| w[0] < w[1]).count();
    let order = if matched.len() < 2 { 1.0 } else { in_order as f64 / (matched.len() - 1) as f64 };
    (matched.len() as f64 / total.max(1) as f64, order)
}

fn run_domain(domain: Domain, dir_name: &str) {
    let model = models_dir().join(domain.layout_model());
    if !model.exists() {
        assert!(std::env::var_os("TUZKA_REQUIRE_MODELS").is_none(), "chybí model {}", model.display());
        eprintln!("přeskakuji {dir_name}: chybí {} (tools/fetch_models.sh)", model.display());
        return;
    }
    let detector = LayoutDetector::from_file(&model, &domain.layout_options()).unwrap();
    let fixtures = common::fixtures_dir();
    let mut cases: Vec<PathBuf> = std::fs::read_dir(fixtures.join("layout").join(dir_name))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    cases.sort();
    assert!(!cases.is_empty());
    let mut failures = Vec::new();
    for case in cases {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&case).unwrap()).unwrap();
        let page = fixtures.join("pages").join(v["page"].as_str().unwrap());
        let img = bgr_from_image(&image::open(&page).unwrap());
        let got = detector.detect(&img).unwrap();
        let exp = expected_regions(&v);
        let name = case.file_stem().unwrap().to_string_lossy().into_owned();
        let exact = exact_diff(&got, &exp, v["img_scale"].as_f64().unwrap());
        let (found, order) = loose_match(&got, &exp, 2.0);
        let n_exp: usize = exp.iter().map(|r| r.lines.len()).sum();
        let n_got: usize = got.regions.iter().map(|r| r.lines.len()).sum();
        eprintln!(
            "{dir_name}/{name}: {} regionů / {n_got} řádků (ref {} / {n_exp}), shoda řádků {:.1} %, pořadí {:.1} %{}",
            got.regions.len(),
            exp.len(),
            found * 100.0,
            order * 100.0,
            if exact.is_empty() { ", přesně".to_string() } else { format!(", první rozdíl: {exact}") }
        );
        if STRICT {
            if !exact.is_empty() {
                failures.push(format!("{name}: {exact}"));
            }
        } else if found < 0.95 || order < 0.95 {
            failures.push(format!("{name}: shoda řádků {found:.3}, pořadí {order:.3}"));
        }
    }
    assert!(failures.is_empty(), "{dir_name}: {failures:#?}");
}

/// Volby změněné za běhu dají stejný layout jako detektor, který s nimi vznikl.
#[test]
fn options_change_without_reload() {
    let model = models_dir().join(Domain::Print.layout_model());
    if !model.exists() {
        assert!(std::env::var_os("TUZKA_REQUIRE_MODELS").is_none(), "chybí model {}", model.display());
        return;
    }
    // Dva sloupce s mezerou mezi odstavci ve stejné výšce: po sloupcích se čte celý levý
    // sloupec, základní pořadí sloupce střídá.
    let page = image::open(common::fixtures_dir().join("pages/synth-dejavu-2col.png")).unwrap().to_rgb8();
    let (w, h) = page.dimensions();
    let mut spaced = image::RgbImage::from_pixel(w, h + 60, *page.get_pixel(2, 2));
    image::imageops::replace(&mut spaced, &image::imageops::crop_imm(&page, 0, 0, w, h / 2).to_image(), 0, 0);
    let bottom = image::imageops::crop_imm(&page, 0, h / 2, w, h - h / 2).to_image();
    image::imageops::replace(&mut spaced, &bottom, 0, i64::from(h / 2 + 60));
    let img = bgr_from_image(&spaced.into());
    let base = Domain::Print.layout_options();
    let mut detector = LayoutDetector::from_file(&model, &base).unwrap();
    let default = detector.detect(&img).unwrap();
    let variants = [
        LayoutOptions { reading_order: ReadingOrder::Basic, ..base.clone() },
        LayoutOptions { line_height: None, ..base.clone() },
        LayoutOptions { line_height: Some(20.0), large_text: false, column_split: true, ..base.clone() },
    ];
    for opts in variants {
        *detector.options_mut() = opts.clone();
        let changed = detector.detect(&img).unwrap();
        assert_ne!(changed, default, "{opts:?}");
        assert_eq!(changed, LayoutDetector::from_file(&model, &opts).unwrap().detect(&img).unwrap(), "{opts:?}");
    }
    detector.options_mut().line_height = Some(2.0);
    assert!(detector.detect(&img).is_err());
    *detector.options_mut() = base;
    assert_eq!(detector.detect(&img).unwrap(), default);
}

#[test]
fn print() {
    run_domain(Domain::Print, "print");
}

#[test]
fn kramarky() {
    run_domain(Domain::Kramarky, "kramarky");
}

#[test]
fn handwritten() {
    run_domain(Domain::Handwritten, "handwritten");
}
