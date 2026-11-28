//! Bitová shoda primitiv v `tuzka_engine::cv` a `tuzka_engine::numpy` s OpenCV a numpy.
//! Referenční data vyrábí `tools/gen_cv_fixtures.py`; modely nejsou potřeba.

mod common;

use serde_json::Value;
use tuzka_engine::cv::{self, Mat};
use tuzka_engine::numpy;

use common::{fixtures_dir, load_npy_f32, load_npy_f64, load_png_u8, load_png_u16};

fn diff_count(a: &Mat<u8>, b: &Mat<u8>) -> String {
    if (a.width, a.height, a.channels) != (b.width, b.height, b.channels) {
        return format!("rozměry {}×{}×{} vs {}×{}×{}", a.width, a.height, a.channels, b.width, b.height, b.channels);
    }
    let bad: Vec<usize> = (0..a.data.len()).filter(|&i| a.data[i] != b.data[i]).collect();
    if bad.is_empty() {
        return String::new();
    }
    let i = bad[0];
    let px = i / a.channels;
    format!(
        "{} rozdílných prvků, první na x={} y={} c={}: {} vs {}",
        bad.len(),
        px % a.width,
        px / a.width,
        i % a.channels,
        a.data[i],
        b.data[i]
    )
}

#[test]
fn opencv_and_numpy_primitives() {
    let dir = fixtures_dir().join("cv");
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    let img = |v: &Value| load_png_u8(&dir.join(v.as_str().unwrap()));
    let unscale = |m: Mat<u8>, case: &Value| match case.get("scale").and_then(Value::as_u64) {
        Some(s) => m.map(|v| (u64::from(v) / s) as u8),
        None => m,
    };
    let num = |v: &Value| v.as_f64().unwrap();
    let uint = |v: &Value| v.as_u64().unwrap() as usize;

    let mut failures = Vec::new();
    let mut passed = 0;
    for case in meta["cases"].as_array().unwrap() {
        let op = case["op"].as_str().unwrap();
        let label =
            format!("{op} {}", case.get("output").or(case.get("input")).map(|v| v.to_string()).unwrap_or_default());
        let result: String = match op {
            "bgr2gray" => diff_count(&cv::color::bgr_to_gray(&img(&case["input"])), &img(&case["output"])),
            "resize_area" | "resize_linear" => {
                let interp = if op == "resize_area" {
                    cv::resize::Interpolation::Area
                } else {
                    cv::resize::Interpolation::Linear
                };
                let out = cv::resize::resize(&img(&case["input"]), uint(&case["width"]), uint(&case["height"]), interp);
                diff_count(&out, &img(&case["output"]))
            }
            "resize_area_scale" => {
                let out = cv::resize::resize_scale(
                    &img(&case["input"]),
                    num(&case["fx"]),
                    num(&case["fy"]),
                    cv::resize::Interpolation::Area,
                );
                diff_count(&out, &img(&case["output"]))
            }
            "pyr_down" => diff_count(&cv::resize::pyr_down(&img(&case["input"])), &img(&case["output"])),
            "blur" => {
                let k = uint(&case["k"]);
                let out = cv::filter::box_filter_u8(&img(&case["input"]), k, k, cv::Border::Reflect101);
                diff_count(&out, &img(&case["output"]))
            }
            "adaptive_threshold" => {
                let out = cv::threshold::adaptive_threshold_mean_inv(
                    &img(&case["input"]),
                    1,
                    uint(&case["block"]),
                    num(&case["delta"]),
                );
                diff_count(&out, &unscale(img(&case["output"]), case))
            }
            "otsu" => {
                let t = cv::threshold::otsu_threshold(&img(&case["input"]));
                if f64::from(t) == num(&case["threshold"]) {
                    String::new()
                } else {
                    format!("práh {t} vs {}", case["threshold"])
                }
            }
            "divide" => {
                let out = cv::divide_scaled(&img(&case["input"]), &img(&case["divisor"]), num(&case["scale"]));
                diff_count(&out, &img(&case["output"]))
            }
            "dilate" | "erode" | "open" => {
                let src = unscale(img(&case["input"]), case);
                let (kw, kh) = (uint(&case["kw"]), uint(&case["kh"]));
                let out = match op {
                    "dilate" => cv::morph::dilate(&src, kw, kh),
                    "erode" => cv::morph::erode(&src, kw, kh),
                    _ => cv::morph::open(&src, kw, kh),
                };
                diff_count(&out, &unscale(img(&case["output"]), case))
            }
            "components" => {
                let src = unscale(img(&case["input"]), case);
                let cc = cv::ccl::connected_components(&src);
                let expected = load_png_u16(&dir.join(case["labels"].as_str().unwrap()));
                let mut msg = String::new();
                if cc.count != uint(&case["count"]) {
                    msg = format!("počet {} vs {}", cc.count, case["count"]);
                } else if let Some(i) =
                    (0..expected.data.len()).find(|&i| cc.labels.data[i] != u32::from(expected.data[i]))
                {
                    msg = format!(
                        "štítek na x={} y={}: {} vs {}",
                        i % src.width,
                        i / src.width,
                        cc.labels.data[i],
                        expected.data[i]
                    );
                } else {
                    for (l, s) in case["stats"].as_array().unwrap().iter().enumerate().skip(1) {
                        let s: Vec<usize> = s.as_array().unwrap().iter().map(uint).collect();
                        let got = cc.stats[l];
                        if [got.x, got.y, got.width, got.height, got.area] != s[..] {
                            msg = format!("statistiky štítku {l}: {got:?} vs {s:?}");
                            break;
                        }
                    }
                }
                msg
            }
            "convex_hull" => {
                let mut bad = Vec::new();
                for (i, set) in case["sets"].as_array().unwrap().iter().enumerate() {
                    let pts: Vec<(f32, f32)> = set["points"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| (num(&p[0]) as f32, num(&p[1]) as f32))
                        .collect();
                    let expected: Vec<(f32, f32)> = set["hull"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| (num(&p[0]) as f32, num(&p[1]) as f32))
                        .collect();
                    let got = cv::hull::convex_hull(&pts);
                    if got != expected {
                        bad.push(format!("sada {i}: {got:?} vs {expected:?}"));
                    }
                }
                bad.join("; ")
            }
            "thick_line" => {
                let mut bad = Vec::new();
                for (i, set) in case["sets"].as_array().unwrap().iter().enumerate() {
                    let (w, h) = (uint(&set["size"][0]), uint(&set["size"][1]));
                    let mut mask = Mat::new(w, h, 1);
                    let p = |v: &Value| (v[0].as_i64().unwrap(), v[1].as_i64().unwrap());
                    cv::draw::line(&mut mask, p(&set["p0"]), p(&set["p1"]), 1, 3);
                    let mut expected = Mat::new(w, h, 1);
                    for px in set["pixels"].as_array().unwrap() {
                        expected.set(uint(&px[0]), uint(&px[1]), 1u8);
                    }
                    let d = diff_count(&mask, &expected);
                    if !d.is_empty() {
                        bad.push(format!("čára {i} {:?}->{:?} v {w}×{h}: {d}", p(&set["p0"]), p(&set["p1"])));
                    }
                }
                bad.join("; ")
            }
            "blur_column" => {
                let src = load_npy_f64(&dir.join(case["input"].as_str().unwrap()));
                let expected = load_npy_f64(&dir.join(case["output"].as_str().unwrap()));
                let got = cv::filter::blur_column_f64(&src, uint(&case["k"]));
                let bad = got.iter().zip(&expected).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                if bad == 0 { String::new() } else { format!("{bad} rozdílných hodnot") }
            }
            "numpy_unary" => {
                let x = load_npy_f32(&dir.join(case["input"].as_str().unwrap()));
                let expected = load_npy_f32(&dir.join(case["output"].as_str().unwrap()));
                let f: fn(f32) -> f32 = match case["func"].as_str().unwrap() {
                    "exp" => numpy::exp_f32,
                    "sin" => numpy::sin_f32,
                    _ => numpy::cos_f32,
                };
                let bad: Vec<usize> = (0..x.len()).filter(|&i| f(x[i]).to_bits() != expected[i].to_bits()).collect();
                if bad.is_empty() {
                    String::new()
                } else {
                    let i = bad[0];
                    format!("{} rozdílů, např. f({}) = {} vs {}", bad.len(), x[i], f(x[i]), expected[i])
                }
            }
            "warp_perspective" => {
                let quad = |v: &Value| -> [(f32, f32); 4] {
                    std::array::from_fn(|i| (num(&v[i][0]) as f32, num(&v[i][1]) as f32))
                };
                let m = cv::warp::get_perspective_transform(&quad(&case["src"]), &quad(&case["dst"]));
                let expected: Vec<f64> = case["m"].as_array().unwrap().iter().map(num).collect();
                if m.as_slice() != expected.as_slice() {
                    format!("matice {m:?} vs {expected:?}")
                } else {
                    let out = cv::warp::warp_perspective(
                        &img(&case["input"]),
                        &m,
                        uint(&case["width"]),
                        uint(&case["height"]),
                    );
                    diff_count(&out, &img(&case["output"]))
                }
            }
            "perspective_transform" => {
                let mut bad = Vec::new();
                for (i, set) in case["sets"].as_array().unwrap().iter().enumerate() {
                    let m: [f64; 9] = std::array::from_fn(|k| num(&set["m"][k]));
                    let pts: Vec<(f64, f64)> =
                        set["points"].as_array().unwrap().iter().map(|p| (num(&p[0]), num(&p[1]))).collect();
                    let exp: Vec<(f64, f64)> =
                        set["out"].as_array().unwrap().iter().map(|p| (num(&p[0]), num(&p[1]))).collect();
                    let got = cv::warp::perspective_transform(&pts, &m);
                    if got != exp {
                        bad.push(format!("sada {i}: {got:?} vs {exp:?}"));
                    }
                }
                bad.join("; ")
            }
            "fit_line" => {
                let mut bad = Vec::new();
                for (i, set) in case["sets"].as_array().unwrap().iter().enumerate() {
                    let pts: Vec<(f32, f32)> = set["points"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| (num(&p[0]) as f32, num(&p[1]) as f32))
                        .collect();
                    let exp: Vec<f32> = set["line"].as_array().unwrap().iter().map(|v| num(v) as f32).collect();
                    let got = cv::warp::fit_line_l2(&pts);
                    // Úhel přímky jde přes sinf/cosf systémové knihovny jako v OpenCV; reference
                    // jsou z glibc, knihovna MSVC se může lišit v posledním bitu.
                    let max_ulps = if cfg!(target_env = "msvc") { 1 } else { 0 };
                    if got.iter().zip(&exp).any(|(g, e)| (g.to_bits() as i64 - e.to_bits() as i64).abs() > max_ulps)
                        || got.len() != exp.len()
                    {
                        bad.push(format!("sada {i} ({} bodů): {got:?} vs {exp:?}", pts.len()));
                    }
                }
                bad.join("; ")
            }
            "percentile_u8" => {
                let mut bad = Vec::new();
                for (i, set) in case["sets"].as_array().unwrap().iter().enumerate() {
                    let values: Vec<u8> =
                        set["values"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
                    let hist = numpy::HistU8::new(values.iter().copied());
                    for (q, exp) in set["q"].as_array().unwrap().iter().zip(set["out"].as_array().unwrap()) {
                        let got = hist.percentile(num(q));
                        if got.to_bits() != num(exp).to_bits() {
                            bad.push(format!("sada {i} q={q}: {got} vs {exp}"));
                        }
                    }
                }
                bad.join("; ")
            }
            other => format!("neznámá operace {other}"),
        };
        if result.is_empty() {
            passed += 1;
        } else {
            failures.push(format!("{label}: {result}"));
        }
    }
    eprintln!("prošlo {passed} případů, selhalo {}", failures.len());
    for f in &failures {
        eprintln!("  {f}");
    }
    assert!(failures.is_empty(), "{} případů nesedí s OpenCV/numpy", failures.len());
}
