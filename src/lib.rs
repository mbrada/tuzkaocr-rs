//! # tuzka-engine
//!
//! Rust port enginu [TuzkaOCR](https://github.com/moravianlibrary/TuzkaOCR) (Moravská zemská
//! knihovna v Brně) pro vložení do nativních aplikací na Linuxu a Windows.
//!
//! Hlavní vstup je [`PageProcessor`]: detekce layoutu ([`LayoutDetector`]), narovnané výřezy
//! řádků, rozpoznání ([`Recognizer`], včetně page-style modelů pro rukopis), potlačení
//! prosvítání a výsledek jako bloky, řádky a slova se souřadnicemi ([`Page`]).
//! Orientace stránky, role bloků a výstup ALTO/PAGE XML následují.
//!
//! ```no_run
//! use tuzka_engine::{Domain, PageProcessor, cv};
//!
//! let engine = PageProcessor::for_domain("models", Domain::Print)?;
//! let page = engine.process(&cv::color::read_bgr("stranka.png")?)?;
//! print!("{}", page.text());
//! for line in page.blocks.iter().flat_map(|b| &b.lines) {
//!     println!("{:?} {:.3} {}", line.bbox, line.conf, line.text);
//! }
//! # Ok::<(), tuzka_engine::Error>(())
//! ```
//!
//! Jednotlivé kroky jdou použít i samostatně:
//!
//! ```no_run
//! use tuzka_engine::{Domain, LayoutDetector, Recognizer, RecognizerOptions, cv};
//!
//! let detector = LayoutDetector::from_file("models/dec-B-v2.onnx", &Domain::Print.layout_options())?;
//! let layout = detector.detect(&cv::color::read_bgr("stranka.png")?)?;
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
pub mod pipeline;
pub mod recognizer;
pub mod runtime;
pub mod vocab;

pub use ctc::{LineResult, WordSpan};
pub use error::{Error, Result};
pub use layout::{Domain, Layout, LayoutDetector, LayoutOptions, ReadingOrder, Region, TextLine};
pub use pipeline::{BBox, Block, Contrast, Line, Page, PageOptions, PageProcessor, Word};
pub use image::GrayImage;
pub use recognizer::{LINE_HEIGHT, LineLogits, Recognizer, RecognizerOptions};
pub use runtime::shared_environment;
pub use vocab::Vocab;
