//! # tuzka-engine
//!
//! Rust port enginu [TuzkaOCR](https://github.com/moravianlibrary/TuzkaOCR) (Moravská zemská
//! knihovna v Brně) pro vložení do nativních aplikací na Linuxu a Windows.
//!
//! Stav: hotové je rozpoznávání textových řádků ([`Recognizer`]) včetně page-style modelů
//! pro rukopis. Detekce layoutu, výřezy řádků a výstup ALTO/PAGE XML následují.
//!
//! ```no_run
//! use tuzka_engine::{Recognizer, RecognizerOptions};
//!
//! let rec = Recognizer::from_files("models/rec-E-v7.onnx", "models/vocab.json", &RecognizerOptions::default())?;
//! let crop = image::open("line.png").unwrap().into_luma8(); // výška 40 px
//! println!("{}", rec.run_line(&crop)?.text);
//! # Ok::<(), tuzka_engine::Error>(())
//! ```

pub mod ctc;
pub mod error;
pub mod recognizer;
pub mod runtime;
pub mod vocab;

pub use ctc::{LineResult, WordSpan};
pub use error::{Error, Result};
pub use image::GrayImage;
pub use recognizer::{LINE_HEIGHT, LineLogits, Recognizer, RecognizerOptions};
pub use runtime::shared_environment;
pub use vocab::Vocab;
