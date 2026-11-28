//! OCR celé stránky: layout, výřezy řádků, rozpoznání a potlačení prosvítání.
//! Vypíše prostý text (výchozí) nebo JSON s bloky, řádky a slovy v pixelech obrázku.
//!
//!     cargo run --release --example ocr -- [--models models] \
//!         [--domain print|kramarky|handwritten] [--contrast off|on|auto|line] \
//!         [--no-showthrough] [--threads 4] [--json] stranka.png [další.jpg …]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use tuzka_engine::cv::color::read_bgr;
use tuzka_engine::{Contrast, Domain, PageProcessor, RecognizerOptions};

struct Args {
    models: PathBuf,
    domain: Domain,
    contrast: Option<Contrast>,
    showthrough: Option<bool>,
    threads: usize,
    json: bool,
    pages: Vec<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        models: PathBuf::from("models"),
        domain: Domain::Print,
        contrast: None,
        showthrough: None,
        threads: 4,
        json: false,
        pages: Vec::new(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--models" => a.models = it.next().ok_or("--models bez hodnoty")?.into(),
            "--domain" => {
                a.domain = match it.next().as_deref() {
                    Some("print") => Domain::Print,
                    Some("kramarky") => Domain::Kramarky,
                    Some("handwritten") => Domain::Handwritten,
                    other => return Err(format!("neznámá doména {other:?}")),
                }
            }
            "--contrast" => {
                a.contrast = Some(match it.next().as_deref() {
                    Some("off") => Contrast::Off,
                    Some("on") => Contrast::On,
                    Some("auto") => Contrast::Auto,
                    Some("line") => Contrast::Line,
                    other => return Err(format!("neznámý kontrast {other:?}")),
                })
            }
            "--no-showthrough" => a.showthrough = Some(false),
            "--showthrough" => a.showthrough = Some(true),
            "--threads" => {
                a.threads = it.next().and_then(|v| v.parse().ok()).ok_or("--threads čeká číslo")?;
            }
            "--json" => a.json = true,
            s if s.starts_with("--") => return Err(format!("neznámý přepínač {s}")),
            _ => a.pages.push(arg.into()),
        }
    }
    if a.pages.is_empty() {
        return Err("chybí stránka".into());
    }
    Ok(a)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            eprintln!(
                "použití: ocr [--models DIR] [--domain print|kramarky|handwritten] \
                 [--contrast off|on|auto|line] [--no-showthrough] [--threads N] [--json] STRÁNKA…"
            );
            return ExitCode::FAILURE;
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("chyba: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let rec_opts = RecognizerOptions { threads: args.threads, ..RecognizerOptions::default() };
    let start = Instant::now();
    let mut proc = PageProcessor::for_domain_with(&args.models, args.domain, &rec_opts)?;
    if let Some(c) = args.contrast {
        proc.options_mut().contrast = c;
    }
    if let Some(s) = args.showthrough {
        proc.options_mut().showthrough = s;
    }
    eprintln!("modely načteny za {:.0} ms", start.elapsed().as_secs_f64() * 1000.0);

    for path in &args.pages {
        let img = read_bgr(path)?;
        let start = Instant::now();
        let page = proc.process(&img)?;
        eprintln!(
            "{}: {} bloků, {} řádků, jistota {:.4}, {:.0} ms",
            path.display(),
            page.blocks.len(),
            page.line_count(),
            page.mean_conf,
            start.elapsed().as_secs_f64() * 1000.0
        );
        if args.json {
            println!("{}", serde_json::to_string(&page)?);
        } else {
            print!("{}", page.text());
        }
    }
    Ok(())
}
