//! Výstup ALTO XML a PAGE XML – port `tuzkaocr/alto.py` a `tuzkaocr/pagexml.py`.
//!
//! [`alto::build_alto`] a [`pagexml::build_page_xml`] převedou [`Page`](crate::Page) na
//! XML znak po znaku shodné s upstreamem (až na čas vytvoření, který jde nastavit
//! v [`XmlOptions::timestamp`]). [`PageProcessor::alto`](crate::PageProcessor::alto)
//! a [`PageProcessor::page_xml`](crate::PageProcessor::page_xml) navíc doplní názvy modelů
//! a určí jazyk textu.

pub mod alto;
pub mod pagexml;
mod xml;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use unicode_normalization::UnicodeNormalization;

/// Verze upstreamu TuzkaOCR, se kterou je port shodný; uvádí se jako verze software
/// ve výstupu (`softwareVersion`, `Creator`).
pub const UPSTREAM_VERSION: &str = "1.11.1";

/// Profil ALTO (`TUZKAOCR_ALTO_PROFILE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AltoProfile {
    /// Profil Národní digitální knihovny: styly, jistoty slov a znaků, jazyk, dělení slov,
    /// okraje stránky, předzpracování (výchozí).
    #[default]
    Ndk,
    /// Základní ALTO 4.4 jen se souřadnicemi a textem.
    Basic,
}

/// Označení Rust portu ve výstupu (`Rust port tuzka-engine <verze>`).
pub fn rust_port_label() -> String {
    format!("Rust port tuzka-engine {}", env!("CARGO_PKG_VERSION"))
}

/// Software a modely uváděné v metadatech výstupu.
///
/// Výchozí hodnota uvádí, že výstup vytvořil Rust port: ALTO má `softwareName`
/// „TuzkaOCR (Rust port tuzka-engine 0.1.0)“ (v základním profilu `applicationDescription`)
/// a PAGE XML `Creator` „TuzkaOCR 1.11.1 (Rust port tuzka-engine 0.1.0)“. S `port: None`
/// je výstup znak po znaku stejný jako z upstreamu.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Software {
    /// Rozpoznávací model (upstream `software_name`, např. `rec-E-v7`).
    pub recognition: String,
    /// Model layoutu (např. `dec-B-v2`).
    pub layout: Option<String>,
    /// Verze software (`softwareVersion`, v PAGE XML `Creator`).
    pub version: String,
    /// Popis doménového balíčku (`domain <název> <verze>`).
    pub domain: Option<String>,
    /// Označení portu připojené k názvu software ([`rust_port_label`]); `None` = jako upstream.
    pub port: Option<String>,
}

impl Default for Software {
    fn default() -> Self {
        Self {
            recognition: "tuzkaocr".into(),
            layout: None,
            version: UPSTREAM_VERSION.into(),
            domain: None,
            port: Some(rust_port_label()),
        }
    }
}

impl Software {
    /// Název software pro ALTO `softwareName` (`TuzkaOCR`, s portem v závorce).
    pub(crate) fn name(&self) -> String {
        match self.port.as_deref().filter(|p| !p.is_empty()) {
            Some(port) => format!("TuzkaOCR ({port})"),
            None => "TuzkaOCR".into(),
        }
    }

    /// Tvůrce pro PAGE XML `Creator` (`TuzkaOCR <verze>`, s portem v závorce).
    pub(crate) fn creator(&self) -> String {
        match self.port.as_deref().filter(|p| !p.is_empty()) {
            Some(port) => format!("TuzkaOCR {} ({port})", self.version),
            None => format!("TuzkaOCR {}", self.version),
        }
    }
}

/// Údaje o zdroji a nastavení výstupu (parametry `build_alto` / `build_page_xml` a volby
/// `TUZKAOCR_ALTO_*`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XmlOptions {
    pub profile: AltoProfile,
    /// Identifikátor stránky (výchozí `page`; upstream bere název souboru bez přípony).
    pub page_id: Option<String>,
    /// Název zdrojového obrázku (výchozí `page_id`).
    pub source_file: Option<String>,
    /// Identifikátor zdroje (ALTO `fileIdentifier`).
    pub source_identifier: Option<String>,
    /// Pořadí stránky (`PHYSICAL_IMG_NR`); bez něj číslo na konci názvu souboru, jinak 1.
    pub physical_img_nr: Option<u32>,
    /// Rozlišení obrázku pro velikost písma (`TUZKAOCR_ALTO_DPI` nebo z obrázku).
    pub dpi: Option<u32>,
    /// Šířka stránky v mm pro odhad rozlišení, když `dpi` chybí (`TUZKAOCR_ALTO_PAGE_WIDTH_MM`).
    pub page_width_mm: Option<f64>,
    /// Jazyk textu (`TUZKAOCR_ALTO_LANG`); `PageProcessor` ho bez něj určí z textu.
    pub language: Option<String>,
    /// Instituce (`processingAgency`).
    pub agency: Option<String>,
    /// Písmo pro `TextStyle` (`FONTFAMILY`).
    pub font_family: Option<String>,
    /// Čas vytvoření (výchozí aktuální čas).
    pub timestamp: Option<SystemTime>,
}

impl XmlOptions {
    /// Volby pro stránku ze souboru jako `process_file` upstreamu: `page_id` je název bez
    /// přípony, `source_file` název souboru a `dpi` rozlišení uložené v obrázku.
    pub fn for_file(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        Self {
            page_id: path.file_stem().map(|s| s.to_string_lossy().into_owned()),
            source_file: path.file_name().map(|s| s.to_string_lossy().into_owned()),
            dpi: read_image_dpi(path),
            ..Self::default()
        }
    }

    pub(crate) fn page_id(&self) -> &str {
        self.page_id.as_deref().unwrap_or("page")
    }

    pub(crate) fn source_file(&self) -> &str {
        self.source_file.as_deref().unwrap_or_else(|| self.page_id())
    }

    /// Rozlišení pro styly: `dpi`, jinak odhad z šířky stránky.
    pub(crate) fn effective_dpi(&self, page_width: usize) -> Option<u32> {
        self.dpi.filter(|&d| d > 0).or_else(|| self.page_width_mm.and_then(|mm| dpi_from_page_width(page_width, mm)))
    }

    pub(crate) fn created(&self) -> SystemTime {
        self.timestamp.unwrap_or_else(SystemTime::now)
    }
}

/// `_models.display_name`: název modelu bez přípony a bez `.int8`/`.fp32`/`.fp16`.
pub fn display_name(path: &Path) -> String {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    for suffix in [".int8", ".fp32", ".fp16"] {
        if let Some(s) = stem.strip_suffix(suffix) {
            return s.to_string();
        }
    }
    stem
}

/// `_xml_safe`: odstraní znaky, které XML nepovoluje, a zalomení nahradí mezerou.
pub(crate) fn xml_safe(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut in_break = false;
    for c in value.chars() {
        let legal = matches!(c, '\t' | '\n' | '\r') || (c >= ' ' && c != '\u{fffe}' && c != '\u{ffff}');
        if !legal {
            continue;
        }
        if matches!(c, '\t' | '\n' | '\r') {
            if !in_break {
                out.push(' ');
            }
            in_break = true;
        } else {
            out.push(c);
            in_break = false;
        }
    }
    out
}

/// `sanitize_xml_id`: `"{prefix}_{value}"` upravené na platné XML ID.
pub fn sanitize_xml_id(value: &str, prefix: &str) -> String {
    let candidate = format!("{prefix}_{value}");
    let safe = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
    let mut chars = candidate.chars();
    if chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && chars.all(safe) {
        return candidate;
    }
    let folded: String = candidate.nfkd().filter(char::is_ascii).collect();
    let mut sanitized = String::with_capacity(folded.len());
    let mut in_unsafe = false;
    for c in folded.chars() {
        if safe(c) {
            sanitized.push(c);
            in_unsafe = false;
        } else if !in_unsafe {
            sanitized.push('_');
            in_unsafe = true;
        }
    }
    let mut sanitized = sanitized.trim_matches(['.', '-']).to_string();
    if sanitized.is_empty() {
        sanitized = format!("{prefix}_value");
    }
    if !sanitized.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
        sanitized = format!("{prefix}_{sanitized}");
    }
    sanitized
}

/// `physical_page_number`: číslo na konci názvu souboru (bez přípony), nejvýš pětimístné.
pub fn physical_page_number(source_name: &str) -> Option<u32> {
    let name = source_name.replace('\\', "/");
    let mut stem = name.rsplit('/').next().unwrap_or("");
    if let Some(i) = stem.rfind('.') {
        stem = &stem[..i];
    }
    // `$` v `re` sedí i před koncovým zalomením řádku
    let stem = stem.strip_suffix('\n').unwrap_or(stem);
    let digits: Vec<u32> = stem.chars().rev().map_while(crate::py::decimal_value).collect();
    if digits.is_empty() || digits.len() > 5 {
        return None;
    }
    let value = digits.iter().rev().fold(0u32, |acc, &d| acc * 10 + d);
    (value >= 1).then_some(value)
}

/// Čas jako `datetime.isoformat()` v UTC (`2026-01-02T03:04:05+00:00`), volitelně
/// s mikrosekundami (vynechají se, když jsou nulové, stejně jako v Pythonu).
pub(crate) fn iso_timestamp(t: SystemTime, micros: bool) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant: civil_from_days
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let (h, m, s) = (rem / 3600, rem % 3600 / 60, rem % 60);
    let us = d.subsec_micros();
    let frac = if micros && us != 0 { format!(".{us:06}") } else { String::new() };
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}{frac}+00:00")
}

const MIN_DPI: u32 = 1;
const MIN_DECLARED_DPI: u32 = 100;
const MAX_DPI: u32 = 20_000;

/// `_plausible`: zaokrouhlené rozlišení v rozumném rozsahu.
fn plausible(value: Option<f64>, minimum: u32) -> Option<u32> {
    let v = value.filter(|&v| v > 0.0)?;
    let dpi = crate::numpy::py_round(v);
    (i64::from(minimum)..=i64::from(MAX_DPI)).contains(&dpi).then_some(dpi as u32)
}

/// `dpi_from_page_width`: rozlišení z šířky obrázku v pixelech a stránky v mm.
pub fn dpi_from_page_width(pixel_width: usize, page_width_mm: f64) -> Option<u32> {
    if pixel_width < 1 || page_width_mm <= 0.0 {
        return None;
    }
    plausible(Some(pixel_width as f64 / (page_width_mm / 25.4)), MIN_DPI)
}

/// `read_image_dpi`: rozlišení uložené v JPEG (JFIF, EXIF), PNG (`pHYs`) nebo TIFF;
/// hodnoty pod 100 dpi se ignorují.
pub fn read_image_dpi(path: impl AsRef<Path>) -> Option<u32> {
    let mut f = File::open(path).ok()?;
    let declared = declared_dpi(&mut f).ok().flatten()?;
    plausible(Some(f64::from(declared)), MIN_DECLARED_DPI)
}

fn read_up_to<R: Read>(r: &mut R, n: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(n);
    r.take(n as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

fn declared_dpi<R: Read + Seek>(f: &mut R) -> std::io::Result<Option<u32>> {
    let sig = read_up_to(f, 8)?;
    if sig.starts_with(b"\xff\xd8") {
        return jpeg_dpi(f);
    }
    if sig == b"\x89PNG\r\n\x1a\n" {
        return png_dpi(f);
    }
    if sig.starts_with(b"II*\x00") || sig.starts_with(b"MM\x00*") {
        return tiff_dpi(f, 0);
    }
    Ok(None)
}

fn tiff_dpi<R: Read + Seek>(f: &mut R, base: u64) -> std::io::Result<Option<u32>> {
    f.seek(SeekFrom::Start(base))?;
    let header = read_up_to(f, 8)?;
    if header.len() < 8 {
        return Ok(None);
    }
    let little = match &header[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Ok(None),
    };
    let number = |raw: &[u8]| -> u64 {
        if little {
            raw.iter().rev().fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
        } else {
            raw.iter().fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
        }
    };
    f.seek(SeekFrom::Start(base + number(&header[4..8])))?;
    let count = read_up_to(f, 2)?;
    if count.len() < 2 {
        return Ok(None);
    }
    let entries = read_up_to(f, number(&count) as usize * 12)?;
    let mut unit = 2;
    let mut pointers: Vec<(u64, u64)> = Vec::new();
    let mut offset = 0;
    while offset + 12 <= entries.len() {
        let e = &entries[offset..offset + 12];
        let (tag, kind) = (number(&e[0..2]), number(&e[2..4]));
        if tag == 0x0128 && kind == 3 {
            unit = number(&e[8..10]);
        } else if (tag == 0x011A || tag == 0x011B) && kind == 5 {
            match pointers.iter_mut().find(|(t, _)| *t == tag) {
                Some(p) => p.1 = number(&e[8..12]),
                None => pointers.push((tag, number(&e[8..12]))),
            }
        }
        offset += 12;
    }
    if unit == 1 {
        return Ok(None);
    }
    let mut x_res = None;
    let mut y_res = None;
    for (tag, pointer) in pointers {
        f.seek(SeekFrom::Start(base + pointer))?;
        let rational = read_up_to(f, 8)?;
        if rational.len() < 8 {
            continue;
        }
        let den = number(&rational[4..8]);
        if den != 0 {
            let value = number(&rational[0..4]) as f64 / den as f64;
            if tag == 0x011A { x_res = Some(value) } else { y_res = Some(value) }
        }
    }
    // `resolutions.get(X) or resolutions.get(Y)`: nulové X se přeskočí
    let Some(value) = x_res.filter(|&v| v != 0.0).or(y_res) else { return Ok(None) };
    Ok(plausible(Some(if unit == 2 { value } else { value * 2.54 }), MIN_DPI))
}

fn jpeg_dpi<R: Read + Seek>(f: &mut R) -> std::io::Result<Option<u32>> {
    f.seek(SeekFrom::Start(2))?;
    let mut jfif = None;
    loop {
        let marker = read_up_to(f, 2)?;
        if marker.len() < 2 || marker[0] != 0xFF {
            return Ok(jfif);
        }
        let code = marker[1];
        if code == 0xDA || code == 0xD9 {
            return Ok(jfif);
        }
        if code == 0x01 || (0xD0..=0xD8).contains(&code) {
            continue;
        }
        let length = read_up_to(f, 2)?;
        if length.len() < 2 {
            return Ok(jfif);
        }
        let Some(length) = (u64::from(u16::from_be_bytes([length[0], length[1]]))).checked_sub(2) else {
            return Ok(jfif);
        };
        let payload = f.stream_position()?;
        let header = read_up_to(f, length.min(16) as usize)?;
        if code == 0xE0 && header.starts_with(b"JFIF\x00") && header.len() >= 12 {
            let density = f64::from(u16::from_be_bytes([header[8], header[9]]));
            match header[7] {
                1 => jfif = plausible(Some(density), MIN_DPI),
                2 => jfif = plausible(Some(density * 2.54), MIN_DPI),
                _ => {}
            }
        } else if code == 0xE1
            && header.starts_with(b"Exif\x00\x00")
            && let Some(dpi) = tiff_dpi(f, payload + 6)?
        {
            return Ok(Some(dpi));
        }
        f.seek(SeekFrom::Start(payload + length))?;
    }
}

fn png_dpi<R: Read + Seek>(f: &mut R) -> std::io::Result<Option<u32>> {
    f.seek(SeekFrom::Start(8))?;
    loop {
        let header = read_up_to(f, 8)?;
        if header.len() < 8 {
            return Ok(None);
        }
        let length = u32::from_be_bytes(header[0..4].try_into().expect("4 bajty"));
        let kind = &header[4..8];
        if kind == b"pHYs" {
            let chunk = read_up_to(f, length.min(9) as usize)?;
            if chunk.len() < 9 || chunk[8] != 1 {
                return Ok(None);
            }
            let ppm = u32::from_be_bytes(chunk[0..4].try_into().expect("4 bajty"));
            return Ok(plausible(Some(f64::from(ppm) * 0.0254), MIN_DPI));
        }
        if kind == b"IDAT" || kind == b"IEND" {
            return Ok(None);
        }
        f.seek(SeekFrom::Current(i64::from(length) + 4))?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_match_upstream() {
        assert_eq!(xml_safe("a\u{1}b\t\r\nc\u{fffe}"), "ab c");
        assert_eq!(sanitize_xml_id("strana_01", "page"), "page_strana_01");
        assert_eq!(sanitize_xml_id("Žluťoučký kůň", "page"), "page_Zlutoucky_kun");
        assert_eq!(sanitize_xml_id("--", "page"), "page_--");
        assert_eq!(physical_page_number("scan/0012.tif"), Some(12));
        assert_eq!(physical_page_number("C:\\x\\p123456.png"), None);
        assert_eq!(physical_page_number("page0"), None);
        assert_eq!(physical_page_number("titul"), None);
        assert_eq!(display_name(Path::new("models/rec-E-v7.int8.onnx")), "rec-E-v7");
        let t = UNIX_EPOCH + std::time::Duration::new(1_767_323_045, 123_456_000);
        assert_eq!(iso_timestamp(t, false), "2026-01-02T03:04:05+00:00");
        assert_eq!(iso_timestamp(t, true), "2026-01-02T03:04:05.123456+00:00");
        assert_eq!(dpi_from_page_width(2480, 210.0), Some(300));
    }
}
