//! Detekce layoutu stránky – port `tuzkaocr/layout`.
//!
//! [`LayoutDetector`] spustí model `dec-B` (mapy účaří, výšek, konců řádků a oddělovačů)
//! a z map sestaví řádky a regiony v pořadí čtení. Souřadnice jsou v pixelech map;
//! do souřadnic původního obrázku se převádějí násobením `img_scale` z [`Layout`].

mod detector;
mod geom;
mod large_text;
mod postprocess;
mod reading_order;
mod textsize;

pub use detector::{Domain, Layout, LayoutDetector, LayoutOptions, ReadingOrder};
pub use textsize::{TextSize, estimate_line_height};

/// Bod v souřadnicích map. Upstream většinou pracuje s celými čísly, ale některé cesty
/// (rozdělená dvojstrana, velký text) vracejí desetinné souřadnice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Textový řádek: účaří, obrys a výška nad/pod účařím.
#[derive(Clone, Debug, PartialEq)]
pub struct TextLine {
    pub baseline: Vec<Point>,
    pub polygon: Vec<Point>,
    /// (ascender, descender) v pixelech map.
    pub heights: (f64, f64),
    /// Řádek nalezený druhým, hrubším průchodem pro velký text (titulky).
    pub large: bool,
}

/// Region (blok textu) s řádky v pořadí čtení a konvexním obalem.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Region {
    pub lines: Vec<TextLine>,
    pub polygon: Vec<Point>,
}
