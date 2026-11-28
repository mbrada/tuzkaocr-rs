//! Rozpozná výřezy řádků (PNG, výška 40 px) a vypíše text.
//!
//!     cargo run --release --example recognize -- --model models/rec-E-v7.onnx \
//!         --vocab models/vocab.json tests/fixtures/recognizer/print/synth-garamond-1col/*.png
//!
//! S `--json` vypíše místo textu JSON s textem, confidence, stylem stránky a pro každý
//! časový krok argmax a maximum softmaxu (ladění shody s upstreamem).

use std::path::PathBuf;
use std::process::ExitCode;

use tuzka_engine::{GrayImage, Recognizer, RecognizerOptions, ctc::argmax_and_pmax};

fn main() -> ExitCode {
    let mut model = None;
    let mut vocab = None;
    let mut json = false;
    let mut images = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = args.next().map(PathBuf::from),
            "--vocab" => vocab = args.next().map(PathBuf::from),
            "--json" => json = true,
            _ => images.push(PathBuf::from(arg)),
        }
    }
    let (Some(model), Some(vocab)) = (model, vocab) else {
        eprintln!("použití: recognize --model MODEL.onnx --vocab vocab.json [--json] ŘÁDEK.png…");
        return ExitCode::FAILURE;
    };

    match run(&model, &vocab, &images, json) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("chyba: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(
    model: &PathBuf,
    vocab: &PathBuf,
    images: &[PathBuf],
    json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let rec = Recognizer::from_files(model, vocab, &RecognizerOptions::default())?;
    let crops = images
        .iter()
        .map(|p| Ok(image::open(p)?.into_luma8()))
        .collect::<Result<Vec<GrayImage>, image::ImageError>>()?;

    let logits = rec.run_lines_logits(&crops)?;
    if !json {
        for l in &logits {
            println!("{}", l.decode(rec.vocab()).text);
        }
        return Ok(());
    }

    let lines: Vec<_> = images
        .iter()
        .zip(&logits)
        .map(|(path, l)| {
            let r = l.decode(rec.vocab());
            let (argmax, pmax): (Vec<usize>, Vec<f32>) =
                (0..l.time).map(|t| argmax_and_pmax(l.row(t))).unzip();
            serde_json::json!({
                "image": path.file_name().map(|n| n.to_string_lossy()),
                "text": r.text,
                "confidence": r.confidence,
                "argmax": argmax,
                "pmax": pmax,
            })
        })
        .collect();
    let out = serde_json::json!({ "page_style": rec.page_style(&crops)?, "lines": lines });
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
