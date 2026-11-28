//! Shoda rozpoznávače s upstream TuzkaOCR (Python + onnxruntime).
//!
//! Referenční data vyrábí `tools/gen_fixtures.py`, modely `tools/fetch_models.sh`.
//! Bez modelů se test přeskočí; s `TUZKA_REQUIRE_MODELS=1` místo toho selže.
//!
//! Režimy:
//! - **přísný** (feature `load-dynamic`): očekává se stejná knihovna ONNX Runtime jako
//!   při generování referencí (`ORT_DYLIB_PATH` na `libonnxruntime` z Python wheelu stejné
//!   verze). Pak musí sedět text, slova, argmax v každém kroku a pravděpodobnosti na 1e-5.
//! - **tolerantní** (výchozí `download-binaries`): jiné sestavení ONNX Runtime počítá
//!   kvantizované modely nepatrně jinak a page-style model `rec-I` to zesiluje.
//!   Hlídá se chybovost na znak a podíl rozdílných kroků.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use tuzka_engine::{GrayImage, Recognizer, RecognizerOptions, Vocab, ctc::argmax_and_pmax};

const STRICT: bool = cfg!(feature = "load-dynamic");
/// Přísný režim: odchylka maxima softmaxu a stylu (reference jsou zaokrouhlené na 6 míst).
const STRICT_PROB_TOLERANCE: f32 = 1e-5;
/// Tolerantní režim: max. chybovost na znak a podíl kroků s jiným argmaxem.
const LOOSE_MAX_CER: f64 = 0.005;
const LOOSE_MAX_ARGMAX_RATE: f64 = 0.005;

#[derive(Deserialize)]
struct Expected {
    upstream_version: String,
    ocr_model: String,
    vocab: String,
    max_width: u32,
    page_style: Option<Vec<f32>>,
    lines: Vec<ExpectedLine>,
}

#[derive(Deserialize)]
struct ExpectedLine {
    image: String,
    width: u32,
    text: String,
    confidence: f64,
    words: Vec<ExpectedWord>,
    argmax: Vec<usize>,
    pmax: Vec<f32>,
}

#[derive(Deserialize)]
struct ExpectedWord {
    text: String,
    t_start: usize,
    t_end: usize,
    char_ts: Vec<usize>,
}

#[derive(Default)]
struct Stats {
    lines: usize,
    chars: usize,
    edits: usize,
    text_mismatches: Vec<(String, String, String)>,
    word_mismatches: usize,
    steps: usize,
    argmax_mismatches: usize,
    max_pmax_diff: f32,
    max_conf_diff: f64,
    max_style_diff: f32,
}

fn models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("TUZKA_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("models"));
    if dir.join("vocab.json").is_file() {
        return Some(dir);
    }
    if std::env::var_os("TUZKA_REQUIRE_MODELS").is_some() {
        panic!(
            "modely nejsou v {} (spusťte tools/fetch_models.sh)",
            dir.display()
        );
    }
    eprintln!(
        "PŘESKOČENO: modely nejsou v {} (spusťte tools/fetch_models.sh)",
        dir.display()
    );
    None
}

fn check_domain(domain: &str) {
    let Some(models) = models_dir() else { return };
    let fixtures = std::env::var_os("TUZKA_RECOGNIZER_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/recognizer"))
        .join(domain);
    let mut pages: Vec<PathBuf> = std::fs::read_dir(&fixtures)
        .unwrap_or_else(|e| panic!("{}: {e}", fixtures.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("expected.json").is_file())
        .collect();
    pages.sort();
    assert!(
        !pages.is_empty(),
        "žádná referenční data v {}",
        fixtures.display()
    );

    let mut recognizer: Option<(String, Recognizer)> = None;
    let mut stats = Stats::default();
    for page in &pages {
        let expected: Expected =
            serde_json::from_str(&std::fs::read_to_string(page.join("expected.json")).unwrap())
                .unwrap();
        if recognizer
            .as_ref()
            .is_none_or(|(model, _)| *model != expected.ocr_model)
        {
            let opts = RecognizerOptions {
                max_width: expected.max_width,
                ..Default::default()
            };
            let vocab = Vocab::from_file(models.join(&expected.vocab)).unwrap();
            let rec = Recognizer::new(models.join(&expected.ocr_model), vocab, &opts).unwrap();
            recognizer = Some((expected.ocr_model.clone(), rec));
        }
        let rec = &recognizer.as_ref().unwrap().1;

        let crops: Vec<GrayImage> = expected
            .lines
            .iter()
            .map(|l| {
                let img = image::open(page.join(&l.image)).unwrap().into_luma8();
                assert_eq!(img.width(), l.width);
                img
            })
            .collect();

        if let Some(exp_style) = &expected.page_style {
            let style = rec
                .page_style(&crops)
                .unwrap()
                .expect("page-style model má vrátit styl");
            for (a, b) in style.iter().zip(exp_style) {
                stats.max_style_diff = stats.max_style_diff.max((a - b).abs());
            }
        }

        let logits = rec.run_lines_logits(&crops).unwrap();
        for (exp, logits) in expected.lines.iter().zip(&logits) {
            stats.lines += 1;
            let result = logits.decode(rec.vocab());
            stats.chars += exp.text.chars().count();
            stats.edits += levenshtein(&exp.text, &result.text);
            if result.text != exp.text {
                let name = format!(
                    "{}/{}",
                    page.file_name().unwrap().to_string_lossy(),
                    exp.image
                );
                stats
                    .text_mismatches
                    .push((name, exp.text.clone(), result.text.clone()));
            }
            stats.max_conf_diff = stats
                .max_conf_diff
                .max((result.confidence - exp.confidence).abs());
            let words_match = result.words.len() == exp.words.len()
                && result.words.iter().zip(&exp.words).all(|(a, b)| {
                    a.text == b.text
                        && a.t_start == b.t_start
                        && a.t_end == b.t_end
                        && a.char_ts == b.char_ts
                });
            if !words_match {
                stats.word_mismatches += 1;
            }

            assert_eq!(
                logits.time,
                exp.argmax.len(),
                "{}: jiný počet časových kroků",
                exp.image
            );
            for t in 0..logits.time {
                let (idx, pmax) = argmax_and_pmax(logits.row(t));
                stats.steps += 1;
                if idx != exp.argmax[t] {
                    stats.argmax_mismatches += 1;
                }
                stats.max_pmax_diff = stats.max_pmax_diff.max((pmax - exp.pmax[t]).abs());
            }
        }
        eprintln!(
            "{domain}/{}: upstream {}",
            page.file_name().unwrap().to_string_lossy(),
            expected.upstream_version
        );
    }

    let cer = stats.edits as f64 / stats.chars.max(1) as f64;
    let argmax_rate = stats.argmax_mismatches as f64 / stats.steps.max(1) as f64;
    eprintln!(
        "{domain} [{}]: řádků {}, nesedí text {} (CER {:.3} %), nesedí slova {}, kroků {}, nesedí argmax {}, \
         max |Δpmax| {:.2e}, max |Δconf| {:.2e}, max |Δstyle| {:.2e}",
        if STRICT { "přísně" } else { "tolerantně" },
        stats.lines,
        stats.text_mismatches.len(),
        cer * 100.0,
        stats.word_mismatches,
        stats.steps,
        stats.argmax_mismatches,
        stats.max_pmax_diff,
        stats.max_conf_diff,
        stats.max_style_diff,
    );
    for (name, exp, got) in stats.text_mismatches.iter().take(10) {
        eprintln!("  {name}\n    python: {exp:?}\n    rust:   {got:?}");
    }

    if STRICT {
        assert!(
            stats.text_mismatches.is_empty(),
            "{domain}: text nesedí na {} řádcích",
            stats.text_mismatches.len()
        );
        assert_eq!(stats.word_mismatches, 0, "{domain}: nesedí hranice slov");
        assert_eq!(stats.argmax_mismatches, 0, "{domain}: nesedí argmax");
        assert!(
            stats.max_pmax_diff < STRICT_PROB_TOLERANCE,
            "{domain}: odchylka pmax {}",
            stats.max_pmax_diff
        );
        assert!(
            stats.max_style_diff < STRICT_PROB_TOLERANCE,
            "{domain}: odchylka stylu {}",
            stats.max_style_diff
        );
    } else {
        assert!(
            cer <= LOOSE_MAX_CER,
            "{domain}: CER {:.3} % proti upstreamu",
            cer * 100.0
        );
        assert!(
            argmax_rate <= LOOSE_MAX_ARGMAX_RATE,
            "{domain}: jiný argmax v {:.3} % kroků",
            argmax_rate * 100.0
        );
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let next = (diag + usize::from(ca != cb))
                .min(row[j] + 1)
                .min(row[j + 1] + 1);
            diag = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

#[test]
fn print() {
    check_domain("print");
}

#[test]
fn kramarky() {
    check_domain("kramarky");
}

#[test]
fn handwritten() {
    check_domain("handwritten");
}
