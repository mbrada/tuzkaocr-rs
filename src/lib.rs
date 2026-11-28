//! # tuzka-engine
//!
//! Rust port enginu [TuzkaOCR](https://github.com/moravianlibrary/TuzkaOCR) (Moravská zemská
//! knihovna v Brně) pro vložení do nativních aplikací na Linuxu a Windows.
//!
//! Hlavní vstup je [`PageProcessor`]: orientace stránky ([`OrientationClassifier`]), detekce
//! layoutu ([`LayoutDetector`]), narovnané výřezy řádků, rozpoznání ([`Recognizer`], včetně
//! page-style modelů pro rukopis), potlačení prosvítání, role řádků ([`RoleClassifier`])
//! a výsledek jako bloky, řádky a slova se souřadnicemi ([`Page`]). Ten jde převést na
//! ALTO nebo PAGE XML ([`output`]) s jazykem určeným z textu ([`LanguageDetector`]).
//! Vlastní modely a nastavení přinášejí doménové balíčky ([`domains`]).
//!
//! ```no_run
//! use tuzka_engine::{Domain, OrientationMode, PageProcessor, XmlOptions, cv};
//!
//! let mut engine = PageProcessor::for_domain("models", Domain::Print)?;
//! engine.options_mut().orientation = OrientationMode::Auto;
//! let page = engine.process(&cv::color::read_bgr("stranka.png")?)?;
//! print!("{}", page.text());
//! for line in page.blocks.iter().flat_map(|b| &b.lines) {
//!     println!("{:?} {:.3} {}", line.bbox, line.conf, line.text);
//! }
//! let alto = engine.alto(&page, &XmlOptions::for_file("stranka.png"))?;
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
//! Moduly [`cv`], [`numpy`] a [`py`] obsahují bitově přesné náhrady operací OpenCV, numpy
//! a Pythonu (vlastnosti znaků Unicode, `sum()`), na kterých upstream závisí; díky nim dává
//! port stejné výsledky jako Python.

pub mod ctc;
pub mod cv;
pub mod domains;
pub mod error;
pub mod lang;
pub mod layout;
mod npz;
pub mod numpy;
pub mod orientation;
pub mod output;
pub mod pipeline;
pub mod py;
pub mod recognizer;
pub mod role;
pub mod runtime;
pub mod vocab;
mod zip;

pub use ctc::{LineResult, WordSpan};
pub use domains::{DomainPack, DomainRegistry};
pub use error::{Error, Result};
pub use layout::{Domain, Layout, LayoutDetector, LayoutOptions, ReadingOrder, Region, TextLine};
pub use lang::LanguageDetector;
pub use orientation::OrientationClassifier;
pub use output::{AltoProfile, Software, XmlOptions};
pub use pipeline::{
    BBox, Block, Contrast, Line, OrientationMethod, OrientationMode, Page, PageOptions, PageOrientation,
    PageProcessor, Preprocessing, Role, Space, Word,
};
pub use role::RoleClassifier;
pub use image::GrayImage;
pub use recognizer::{LINE_HEIGHT, LineLogits, Recognizer, RecognizerOptions};
pub use runtime::shared_environment;
pub use vocab::Vocab;
