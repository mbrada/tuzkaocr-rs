//! # tuzka-engine
//!
//! Rust port enginu [TuzkaOCR](https://github.com/moravianlibrary/TuzkaOCR) (Moravská zemská
//! knihovna v Brně) pro vložení do nativních aplikací na Linuxu a Windows.
//!
//! Stav: hotová je detekce layoutu ([`LayoutDetector`]: řádky, regiony a pořadí čtení)
//! a rozpoznávání textových řádků ([`Recognizer`]) včetně page-style modelů pro rukopis.
//! Výřezy řádků ze stránky a výstup ALTO/PAGE XML následují.
//!
//! ```no_run
//! use tuzka_engine::{Domain, LayoutDetector, Recognizer, RecognizerOptions, cv};
//!
//! let page = image::open("stranka.png").unwrap();
//! let detector = LayoutDetector::from_file("models/dec-B-v2.onnx", &Domain::Print.layout_options())?;
//! let layout = detector.detect(&cv::color::bgr_from_image(&page))?;
//! for region in &layout.regions {
//!     println!("region s {} řádky", region.lines.len());
//! }
//!
//! let rec = Recognizer::from_files("models/rec-E-v7.onnx", "models/vocab.json", &RecognizerOptions::default())?;
//! let crop = image::open("line.png").unwrap().into_luma8(); // výška 40 px
//! println!("{}", rec.run_line(&crop)?.text);
//! # Ok::<(), tuzka_engine::Error>(())
//! ```
//!
//! Moduly [`cv`] a [`numpy`] obsahují bitově přesné náhrady operací OpenCV a numpy, na
//! kterých upstream závisí; díky nim dává port stejné výsledky jako Python.

pub mod ctc;
pub mod cv;
pub mod error;
pub mod layout;
pub mod numpy;
pub mod recognizer;
pub mod runtime;
pub mod vocab;

pub use ctc::{LineResult, WordSpan};
pub use error::{Error, Result};
pub use layout::{Domain, Layout, LayoutDetector, LayoutOptions, ReadingOrder, Region, TextLine};
pub use image::GrayImage;
pub use recognizer::{LINE_HEIGHT, LineLogits, Recognizer, RecognizerOptions};
pub use runtime::shared_environment;
pub use vocab::Vocab;
