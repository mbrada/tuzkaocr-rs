//! OCR celé stránky: orientace, layout, výřezy řádků, rozpoznání, potlačení prosvítání a role.
//! Vypíše prostý text (výchozí), ALTO, PAGE XML nebo JSON s bloky, řádky a slovy.
//!
//!     cargo run --release --example ocr -- [--models models] \
//!         [--domain print|kramarky|handwritten] [--contrast off|on|auto|line] \
//!         [--no-showthrough] [--orientation] [--roles] [--threads 4] \
//!         [--format txt|alto|page|json] [--profile ndk|basic] [--lang cs] [--dpi 300] \
//!         [--out ADRESÁŘ] stranka.png [další.jpg …]
//!
//! S `--out` se výsledek každé stránky uloží do souboru `<název>.txt`, `.alto.xml`,
//! `.page.xml` nebo `.json`, jinak se vypíše na standardní výstup.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use tuzka_engine::cv::color::read_bgr;
use tuzka_engine::{AltoProfile, Contrast, Domain, OrientationMode, PageProcessor, RecognizerOptions, XmlOptions};

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Txt,
    Alto,
    Page,
    Json,
}

struct Args {
    models: PathBuf,
    domain: Domain,
    contrast: Option<Contrast>,
    showthrough: Option<bool>,
    orientation: bool,
    roles: bool,
    threads: usize,
    format: Format,
    profile: AltoProfile,
    lang: Option<String>,
    dpi: Option<u32>,
    out: Option<PathBuf>,
    pages: Vec<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        models: PathBuf::from("models"),
        domain: Domain::Print,
        contrast: None,
        showthrough: None,
        orientation: false,
        roles: false,
        threads: 4,
        format: Format::Txt,
        profile: AltoProfile::Ndk,
        lang: None,
        dpi: None,
        out: None,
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
            "--orientation" => a.orientation = true,
            "--roles" => a.roles = true,
            "--threads" => {
                a.threads = it.next().and_then(|v| v.parse().ok()).ok_or("--threads čeká číslo")?;
            }
            "--format" => {
                a.format = match it.next().as_deref() {
                    Some("txt") => Format::Txt,
                    Some("alto") => Format::Alto,
                    Some("page") => Format::Page,
                    Some("json") => Format::Json,
                    other => return Err(format!("neznámý formát {other:?}")),
                }
            }
            "--json" => a.format = Format::Json,
            "--profile" => {
                a.profile = match it.next().as_deref() {
                    Some("ndk") => AltoProfile::Ndk,
                    Some("basic") => AltoProfile::Basic,
                    other => return Err(format!("neznámý profil {other:?}")),
                }
            }
            "--lang" => a.lang = Some(it.next().ok_or("--lang bez hodnoty")?),
            "--dpi" => a.dpi = Some(it.next().and_then(|v| v.parse().ok()).ok_or("--dpi čeká číslo")?),
            "--out" => a.out = Some(it.next().ok_or("--out bez hodnoty")?.into()),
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
                 [--contrast off|on|auto|line] [--no-showthrough] [--orientation] [--roles] \
                 [--threads N] [--format txt|alto|page|json] [--profile ndk|basic] [--lang KÓD] \
                 [--dpi N] [--out DIR] STRÁNKA…"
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
    let opts = proc.options_mut();
    if let Some(c) = args.contrast {
        opts.contrast = c;
    }
    if let Some(s) = args.showthrough {
        opts.showthrough = s;
    }
    if args.orientation {
        opts.orientation = OrientationMode::Auto;
    }
    opts.roles = args.roles;
    eprintln!("modely načteny za {:.0} ms", start.elapsed().as_secs_f64() * 1000.0);
    if let Some(dir) = &args.out {
        std::fs::create_dir_all(dir)?;
    }

    for path in &args.pages {
        let img = read_bgr(path)?;
        let start = Instant::now();
        let page = proc.process(&img)?;
        let mut xml_opts = XmlOptions::for_file(path);
        xml_opts.profile = args.profile;
        xml_opts.language = args.lang.clone();
        if args.dpi.is_some() {
            xml_opts.dpi = args.dpi;
        }
        let (content, ext) = match args.format {
            Format::Txt => (page.text(), "txt"),
            Format::Alto => (proc.alto(&page, &xml_opts)?, "alto.xml"),
            Format::Page => (proc.page_xml(&page, &xml_opts)?, "page.xml"),
            Format::Json => (serde_json::to_string(&page)? + "\n", "json"),
        };
        eprintln!(
            "{}: {} bloků, {} řádků, jistota {:.4}, orientace {}°, {:.0} ms",
            path.display(),
            page.blocks.len(),
            page.line_count(),
            page.mean_conf,
            page.orientation.angle,
            start.elapsed().as_secs_f64() * 1000.0
        );
        match &args.out {
            Some(dir) => {
                let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                std::fs::write(dir.join(format!("{stem}.{ext}")), content)?;
            }
            None => print!("{content}"),
        }
    }
    Ok(())
}
