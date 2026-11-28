//! Detekce layoutu stránky; vypíše regiony a řádky jako JSON v pixelech původního
//! obrázku a volitelně uloží náhled s vykreslenými řádky.
//!
//!     cargo run --release --example layout -- --model models/dec-B-v2.onnx \
//!         [--domain print|kramarky|handwritten] [--overlay nahled.png] stranka.png

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use image::{Rgb, RgbImage};
use tuzka_engine::cv::color::bgr_from_image;
use tuzka_engine::layout::{Domain, LayoutDetector, Point};

fn main() -> ExitCode {
    let mut model = None;
    let mut domain = Domain::Print;
    let mut overlay = None;
    let mut page = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = args.next().map(PathBuf::from),
            "--overlay" => overlay = args.next().map(PathBuf::from),
            "--domain" => {
                domain = match args.next().as_deref() {
                    Some("print") => Domain::Print,
                    Some("kramarky") => Domain::Kramarky,
                    Some("handwritten") => Domain::Handwritten,
                    other => {
                        eprintln!("neznámá doména {other:?}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            _ => page = Some(PathBuf::from(arg)),
        }
    }
    let (Some(model), Some(page)) = (model, page) else {
        eprintln!(
            "použití: layout --model dec-B-v2.onnx [--domain print|kramarky|handwritten] [--overlay out.png] STRÁNKA"
        );
        return ExitCode::FAILURE;
    };
    match run(&model, domain, &page, overlay.as_ref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("chyba: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(
    model: &PathBuf,
    domain: Domain,
    page: &PathBuf,
    overlay: Option<&PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let detector = LayoutDetector::from_file(model, &domain.layout_options())?;
    let img = image::open(page)?;
    let bgr = bgr_from_image(&img);
    let start = Instant::now();
    let layout = detector.detect(&bgr)?;
    eprintln!("detekce {:.0} ms", start.elapsed().as_secs_f64() * 1000.0);

    let s = layout.img_scale;
    let pts = |v: &[Point]| -> Vec<[f64; 2]> { v.iter().map(|p| [p.x * s, p.y * s]).collect() };
    let regions: Vec<_> = layout
        .regions
        .iter()
        .map(|r| {
            serde_json::json!({
                "polygon": pts(&r.polygon),
                "lines": r.lines.iter().map(|l| serde_json::json!({
                    "baseline": pts(&l.baseline),
                    "polygon": pts(&l.polygon),
                    "heights": [l.heights.0 * s, l.heights.1 * s],
                    "large": l.large,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    println!("{}", serde_json::to_string(&serde_json::json!({ "regions": regions }))?);

    if let Some(path) = overlay {
        let mut canvas: RgbImage = img.to_rgb8();
        for (ri, r) in layout.regions.iter().enumerate() {
            let hue = [Rgb([220, 40, 40]), Rgb([30, 120, 220]), Rgb([20, 160, 60]), Rgb([200, 120, 0])][ri % 4];
            draw_polyline(&mut canvas, &r.polygon, s, Rgb([120, 120, 120]), true);
            for l in &r.lines {
                draw_polyline(&mut canvas, &l.polygon, s, hue, true);
                draw_polyline(&mut canvas, &l.baseline, s, hue, false);
            }
        }
        canvas.save(path)?;
    }
    Ok(())
}

fn draw_polyline(img: &mut RgbImage, pts: &[Point], scale: f64, color: Rgb<u8>, closed: bool) {
    let n = pts.len();
    let segments = if closed { n } else { n.saturating_sub(1) };
    for i in 0..segments {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let (x0, y0, x1, y1) = (a.x * scale, a.y * scale, b.x * scale, b.y * scale);
        let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as usize;
        for k in 0..=steps {
            let t = k as f64 / steps as f64;
            let (x, y) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
            if x >= 0.0 && y >= 0.0 && (x as u32) < img.width() && (y as u32) < img.height() {
                img.put_pixel(x as u32, y as u32, color);
            }
        }
    }
}
