//! Doménové balíčky – port `tuzkaocr/domains.py`.
//!
//! Balíček (`.tpack` nebo složka s `domain.json`) přináší vlastní rozpoznávací model se
//! slovníkem, volitelně model layoutu a nastavení. Vychází z vestavěné domény (`base`),
//! jejíž nastavení přebírá a přepisuje vlastními hodnotami. [`DomainPack::open`] manifest
//! zkontroluje stejně jako upstream (formát, název, verze, požadovaná verze TuzkaOCR,
//! bezpečné názvy souborů, SHA-256 všech souborů) a `.tpack` rozbalí do mezipaměti.
//! [`DomainRegistry`] načte všechny balíčky z adresáře a vybere výchozí doménu.
//!
//! ```no_run
//! use tuzka_engine::PageProcessor;
//! use tuzka_engine::domains::DomainPack;
//!
//! let pack = DomainPack::open("domains/sk-theses.tpack")?;
//! let engine = PageProcessor::for_pack("models", &pack, &Default::default())?;
//! # Ok::<(), tuzka_engine::Error>(())
//! ```

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::layout::{Domain, LayoutOptions, ReadingOrder};
use crate::output::UPSTREAM_VERSION;
use crate::pipeline::{Contrast, OrientationMode, PageOptions};

/// Názvy vyhrazené vestavěným doménám.
pub const BUILTIN_NAMES: [&str; 5] = ["default", "print", "printed", "kramarky", "handwritten"];
/// Vestavěné domény, ze kterých může balíček vycházet.
pub const BUILTIN_DOMAIN_NAMES: [&str; 3] = ["print", "kramarky", "handwritten"];
/// Zrušené domény: název, verze zrušení, náhrada.
pub const RETIRED_DOMAINS: [(&str, &str, &str); 1] = [("kurrent", "1.11.0", "handwritten")];
/// Nastavení, která smí balíček měnit.
pub const SETTING_NAMES: [&str; 11] = [
    "orientation",
    "orientation_threshold",
    "orientation_probe",
    "orientation_recheck",
    "contrast",
    "contrast_ink",
    "reading_order",
    "height_scale",
    "large_text",
    "adaptive_downsample",
    "showthrough",
];
/// Největší povolená velikost rozbaleného `.tpack`.
pub const MAX_PACK_BYTES: u64 = 500 * 1024 * 1024;
/// Největší povolený počet souborů v `.tpack`.
pub const MAX_PACK_MEMBERS: usize = 128;

/// Zpráva o zrušené doméně (`retired_domain_message`).
pub fn retired_domain_message(name: &str) -> Option<String> {
    RETIRED_DOMAINS.iter().find(|r| r.0 == name).map(|(name, version, replacement)| {
        format!(
            "doména {name:?} byla zrušena v TuzkaOCR {version}; použijte {replacement:?}, která čte stejný materiál"
        )
    })
}

fn builtin(name: &str) -> Option<Domain> {
    match name {
        "print" => Some(Domain::Print),
        "kramarky" => Some(Domain::Kramarky),
        "handwritten" => Some(Domain::Handwritten),
        _ => None,
    }
}

/// Název vestavěné domény (`print`, `kramarky`, `handwritten`).
pub fn domain_name(d: Domain) -> &'static str {
    match d {
        Domain::Print => "print",
        Domain::Kramarky => "kramarky",
        Domain::Handwritten => "handwritten",
    }
}

/// Modely balíčku (názvy souborů uvnitř balíčku).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackModels {
    pub ocr: String,
    pub vocab: String,
    /// Model layoutu; bez něj se použije model základní domény.
    pub layout: Option<String>,
}

/// Nastavení z `settings` v `domain.json`; chybějící hodnoty dědí ze základní domény.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackSettings {
    pub orientation: Option<OrientationMode>,
    pub orientation_threshold: Option<f64>,
    pub orientation_probe: Option<bool>,
    pub orientation_recheck: Option<bool>,
    pub contrast: Option<Contrast>,
    pub contrast_ink: Option<i64>,
    pub reading_order: Option<ReadingOrder>,
    pub height_scale: Option<f64>,
    pub large_text: Option<bool>,
    pub adaptive_downsample: Option<bool>,
    pub showthrough: Option<bool>,
}

impl PackSettings {
    /// `_validate_settings`: typy jako `_coerce_setting` a rozsahy jako `Config`.
    fn parse(v: &Value) -> std::result::Result<Self, String> {
        let obj = v.as_object().ok_or("settings musí být objekt")?;
        let mut s = PackSettings::default();
        for (name, value) in obj {
            if !SETTING_NAMES.contains(&name.as_str()) {
                return Err(format!("neznámé nastavení {name:?}"));
            }
            let boolean = || value.as_bool().ok_or(format!("nastavení {name} musí být true/false"));
            let number =
                || value.as_f64().filter(|_| value.is_number()).ok_or(format!("nastavení {name} musí být číslo"));
            let string = || value.as_str().ok_or(format!("nastavení {name} musí být řetězec"));
            let on_off = |what: &str| match string()? {
                "on" => Ok(true),
                "off" => Ok(false),
                other => Err(format!("neplatné nastavení: {what} musí být 'on' nebo 'off', je {other:?}")),
            };
            match name.as_str() {
                "orientation" => {
                    s.orientation = Some(match string()? {
                        "off" => OrientationMode::Off,
                        "auto" => OrientationMode::Auto,
                        other => {
                            return Err(format!(
                                "neplatné nastavení: orientation musí být 'off' nebo 'auto', je {other:?}"
                            ));
                        }
                    })
                }
                "orientation_threshold" => s.orientation_threshold = Some(number()?),
                "orientation_probe" => s.orientation_probe = Some(on_off("orientation_probe")?),
                "orientation_recheck" => s.orientation_recheck = Some(on_off("orientation_recheck")?),
                "contrast" => {
                    s.contrast = Some(match string()? {
                        "off" => Contrast::Off,
                        "on" => Contrast::On,
                        "auto" => Contrast::Auto,
                        "line" => Contrast::Line,
                        other => return Err(format!("neplatné nastavení: contrast {other:?}")),
                    })
                }
                "contrast_ink" => {
                    s.contrast_ink = Some(value.as_i64().ok_or(format!("nastavení {name} musí být celé číslo"))?)
                }
                "reading_order" => {
                    s.reading_order = Some(match string()? {
                        "columns" => ReadingOrder::Columns,
                        "basic" => ReadingOrder::Basic,
                        other => return Err(format!("neplatné nastavení: reading_order {other:?}")),
                    })
                }
                "height_scale" => s.height_scale = Some(number()?),
                "large_text" => s.large_text = Some(boolean()?),
                "adaptive_downsample" => s.adaptive_downsample = Some(boolean()?),
                "showthrough" => s.showthrough = Some(boolean()?),
                _ => unreachable!("název ověřen výše"),
            }
        }
        // rozsahy hlídá Config.__post_init__ po dosazení nastavení
        let mut opts = Domain::Print.page_options();
        s.apply_page(&mut opts);
        opts.validate().map_err(|e| format!("neplatné nastavení: {e}"))?;
        Ok(s)
    }

    /// Přepíše volby pipeline hodnotami z balíčku.
    pub fn apply_page(&self, o: &mut PageOptions) {
        if let Some(v) = self.orientation {
            o.orientation = v;
        }
        if let Some(v) = self.orientation_threshold {
            o.orientation_threshold = v;
        }
        if let Some(v) = self.orientation_probe {
            o.orientation_probe = v;
        }
        if let Some(v) = self.orientation_recheck {
            o.orientation_recheck = v;
        }
        if let Some(v) = self.contrast {
            o.contrast = v;
        }
        if let Some(v) = self.contrast_ink {
            o.contrast_ink = v as f64;
        }
        if let Some(v) = self.height_scale {
            o.height_scale = v;
        }
        if let Some(v) = self.showthrough {
            o.showthrough = v;
        }
    }

    /// Přepíše volby detektoru layoutu hodnotami z balíčku.
    pub fn apply_layout(&self, o: &mut LayoutOptions) {
        if let Some(v) = self.reading_order {
            o.reading_order = v;
        }
        if let Some(v) = self.large_text {
            o.large_text = v;
        }
        if let Some(v) = self.adaptive_downsample {
            // upstream: adaptivní zmenšení s layout_line_height 12
            o.line_height = v.then_some(12.0);
        }
    }
}

/// Načtený a zkontrolovaný doménový balíček (`PackMetadata`).
#[derive(Clone, Debug, PartialEq)]
pub struct DomainPack {
    pub name: String,
    pub version: String,
    pub title: String,
    pub description: String,
    /// Vestavěná doména, ze které balíček vychází.
    pub base: Domain,
    /// Balíček se hlásí jako výchozí doména.
    pub default: bool,
    /// Požadovaná verze TuzkaOCR (`requires_tuzkaocr`, `*` = libovolná).
    pub requires: String,
    pub models: PackModels,
    pub settings: PackSettings,
    /// Kontrolní součty souborů (název → SHA-256).
    pub sha256: BTreeMap<String, String>,
    /// Složka se soubory balíčku (u `.tpack` rozbalená kopie v mezipaměti).
    pub path: PathBuf,
    /// Původní cesta (složka nebo `.tpack`).
    pub source: PathBuf,
    pub author: String,
    pub license: String,
    /// Upozornění (neznámé klíče v `domain.json`).
    pub warnings: Vec<String>,
}

fn pack_error(source: &Path, reason: impl Into<String>) -> Error {
    Error::DomainPack { path: source.to_path_buf(), reason: reason.into() }
}

/// `_version_tuple`: verze `X.Y.Z` (číslice libovolné desítkové soustavy jako `\d` v Pythonu).
fn version_tuple(v: &str) -> std::result::Result<[u64; 3], String> {
    let parts: Vec<&str> = v.split('.').collect();
    let parse = |p: &str| -> Option<u64> {
        if p.is_empty() {
            return None;
        }
        p.chars().try_fold(0u64, |acc, c| acc.checked_mul(10)?.checked_add(u64::from(crate::py::decimal_value(c)?)))
    };
    match parts.as_slice() {
        [a, b, c] => match (parse(a), parse(b), parse(c)) {
            (Some(a), Some(b), Some(c)) => Ok([a, b, c]),
            _ => Err(format!("nepodporovaná verze {v:?}; čekám X.Y.Z")),
        },
        _ => Err(format!("nepodporovaná verze {v:?}; čekám X.Y.Z")),
    }
}

/// `_check_requires`: rozsah verzí oddělený čárkami (`>=1.10.0, <2.0.0`).
fn check_requires(requirement: &Value, current: &str) -> std::result::Result<(), String> {
    let req = requirement
        .as_str()
        .filter(|r| !crate::py::strip(r).is_empty())
        .ok_or("requires_tuzkaocr musí být neprázdný rozsah verzí")?;
    let cur = version_tuple(current)?;
    for clause in req.split(',').map(crate::py::strip) {
        let (op, rest) = [">=", "<=", "==", ">", "<", "="]
            .iter()
            .find_map(|op| clause.strip_prefix(op).map(|r| (*op, r)))
            .ok_or(format!("nepodporovaná podmínka requires_tuzkaocr {clause:?}"))?;
        let target_text = rest.trim_start_matches(crate::py::is_space);
        if target_text.chars().any(crate::py::is_space) {
            return Err(format!("nepodporovaná podmínka requires_tuzkaocr {clause:?}"));
        }
        let target =
            version_tuple(target_text).map_err(|_| format!("nepodporovaná podmínka requires_tuzkaocr {clause:?}"))?;
        let ok = match op {
            ">=" => cur >= target,
            "<=" => cur <= target,
            ">" => cur > target,
            "<" => cur < target,
            _ => cur == target,
        };
        if !ok {
            return Err(format!("TuzkaOCR {current} nesplňuje requires_tuzkaocr {req}"));
        }
    }
    Ok(())
}

/// `_plain_filename`: název souboru přímo v balíčku (bez cesty).
fn plain_filename(value: &Value, field: &str) -> std::result::Result<String, String> {
    let v = value.as_str().filter(|v| !v.is_empty()).ok_or(format!("models.{field} musí být název souboru"))?;
    let unsafe_name = v.contains(['/', '\\']) || v.contains("..") || v == "." || (cfg!(windows) && v.contains(':'));
    if unsafe_name {
        return Err(format!("models.{field} musí být prostý název souboru v balíčku"));
    }
    Ok(v.to_string())
}

fn is_sha256(v: &str) -> bool {
    v.len() == 64 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// SHA-256 souboru jako šestnáctkový řetězec.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Adresář mezipaměti pro rozbalené `.tpack` (`TUZKAOCR_PACK_CACHE`, jinak
/// `<temp>/tuzkaocr-packs`).
pub fn default_pack_cache() -> Result<PathBuf> {
    match std::env::var_os("TUZKAOCR_PACK_CACHE") {
        None => Ok(std::env::temp_dir().join("tuzkaocr-packs")),
        Some(v) if v.is_empty() => Err(Error::InvalidInput("TUZKAOCR_PACK_CACHE nesmí být prázdné".into())),
        Some(v) => Ok(expand_user(Path::new(&v))),
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

fn expand_user(p: &Path) -> PathBuf {
    match p.strip_prefix("~") {
        Ok(rest) => home_dir().map_or_else(|| p.to_path_buf(), |h| h.join(rest)),
        Err(_) => p.to_path_buf(),
    }
}

/// `_pack_directory`: složka balíčku; `.tpack` se rozbalí do `cache/<sha256[:16]>`.
fn pack_directory(source: &Path, cache: &Path) -> std::result::Result<PathBuf, String> {
    let meta = fs::symlink_metadata(source).map_err(|e| format!("nelze číst balíček: {e}"))?;
    if meta.file_type().is_symlink() {
        return Err("položka balíčku nesmí být symbolický odkaz".into());
    }
    if meta.is_dir() {
        return Ok(source.to_path_buf());
    }
    let is_tpack = source.extension().is_some_and(|e| e.to_string_lossy().to_lowercase() == "tpack");
    if !is_tpack {
        return Err("balíček musí být složka nebo soubor .tpack".into());
    }
    let digest = sha256_file(source).map_err(|e| format!("nelze číst balíček: {e}"))?;
    let target = cache.join(&digest[..16]);
    let marker = target.join(".complete");
    if marker.is_file() && fs::read_to_string(&marker).is_ok_and(|m| m.trim() == digest) {
        return Ok(target);
    }
    let bytes = fs::read(source).map_err(|e| format!("nelze rozbalit .tpack: {e}"))?;
    let extract = |e: String| format!("nelze rozbalit .tpack: {e}");
    let entries = crate::zip::entries(&bytes).map_err(extract)?;
    if entries.len() > MAX_PACK_MEMBERS {
        return Err(format!("zip má {} položek; nejvýš {MAX_PACK_MEMBERS}", entries.len()));
    }
    let mut total = 0u64;
    for e in &entries {
        let n = &e.name;
        if n.is_empty() || n.contains(['/', '\\']) || n.contains("..") || n == "." || (cfg!(windows) && n.contains(':'))
        {
            return Err(if e.is_dir() {
                format!("v .tpack nejsou povolené podadresáře: {n:?}")
            } else {
                format!("nebezpečná položka zipu {n:?}")
            });
        }
        if e.is_symlink() {
            return Err(format!("v .tpack nejsou povolené symbolické odkazy: {n:?}"));
        }
        total += e.size;
    }
    if total > MAX_PACK_BYTES {
        return Err(format!("rozbalená velikost {total} B překračuje limit {MAX_PACK_BYTES} B"));
    }
    fs::create_dir_all(cache).map_err(|e| extract(e.to_string()))?;
    let temp = cache.join(format!(".{}-{}", &digest[..16], std::process::id()));
    let write_all = || -> std::result::Result<(), String> {
        let _ = fs::remove_dir_all(&temp);
        fs::create_dir(&temp).map_err(|e| e.to_string())?;
        for e in &entries {
            let data = crate::zip::read(&bytes, e)?;
            fs::write(temp.join(&e.name), data).map_err(|err| err.to_string())?;
        }
        fs::write(temp.join(".complete"), &digest).map_err(|e| e.to_string())?;
        if target.exists() {
            fs::remove_dir_all(&target).map_err(|e| e.to_string())?;
        }
        fs::rename(&temp, &target).map_err(|e| e.to_string())
    };
    write_all().map_err(|e| {
        let _ = fs::remove_dir_all(&temp);
        extract(e)
    })?;
    Ok(target)
}

impl DomainPack {
    /// Načte a zkontroluje balíček (složku nebo `.tpack`); `.tpack` se rozbalí do
    /// [`default_pack_cache`].
    pub fn open(source: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache(source, &default_pack_cache()?)
    }

    /// Jako [`open`](Self::open) s vlastním adresářem mezipaměti pro `.tpack`.
    pub fn open_with_cache(source: impl AsRef<Path>, cache: &Path) -> Result<Self> {
        let source = source.as_ref();
        Self::read_manifest(source, cache).map_err(|reason| pack_error(source, reason))
    }

    /// `_read_manifest`.
    fn read_manifest(source: &Path, cache: &Path) -> std::result::Result<Self, String> {
        let dir = pack_directory(source, cache)?;
        let manifest = dir.join("domain.json");
        if fs::symlink_metadata(&manifest).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err("domain.json nesmí být symbolický odkaz".into());
        }
        let text = match fs::read(&manifest) {
            Ok(b) => String::from_utf8(b).map_err(|_| "nelze načíst domain.json: není UTF-8".to_string())?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err("chybí domain.json".into()),
            Err(e) => return Err(format!("nelze načíst domain.json: {e}")),
        };
        let raw: Value = serde_json::from_str(&text).map_err(|e| format!("nelze načíst domain.json: {e}"))?;
        let obj = raw.as_object().ok_or("domain.json musí obsahovat objekt")?;
        const ALLOWED: [&str; 13] = [
            "format",
            "name",
            "version",
            "title",
            "description",
            "base",
            "default",
            "requires_tuzkaocr",
            "models",
            "settings",
            "sha256",
            "author",
            "license",
        ];
        let mut warnings: Vec<String> = obj
            .keys()
            .filter(|k| !ALLOWED.contains(&k.as_str()))
            .map(|k| format!("neznámý klíč domain.json {k:?}"))
            .collect();
        warnings.sort();
        if obj.get("format").is_none_or(|f| f.as_u64() != Some(1)) {
            return Err("format musí být 1".into());
        }
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| {
                let mut c = n.chars();
                c.next().is_some_and(|f| f.is_ascii_lowercase())
                    && (2..=32).contains(&n.len())
                    && c.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '-')
            })
            .ok_or("name musí odpovídat ^[a-z][a-z0-9_-]{1,31}$")?
            .to_string();
        if BUILTIN_NAMES.contains(&name.as_str()) {
            return Err(format!("název {name:?} je vyhrazen vestavěné doméně"));
        }
        if let Some(msg) = retired_domain_message(&name) {
            return Err(format!("název {name:?} je vyhrazen: {msg}"));
        }
        let version = obj.get("version").and_then(Value::as_str).unwrap_or("").to_string();
        version_tuple(&version)?;
        let title = obj
            .get("title")
            .and_then(Value::as_str)
            .filter(|t| !crate::py::strip(t).is_empty())
            .ok_or("title musí být neprázdný řetězec")?
            .to_string();
        let base_value = obj.get("base").and_then(Value::as_str);
        if let Some(msg) = base_value.and_then(retired_domain_message) {
            return Err(format!("základ {:?} už není k dispozici: {msg}", base_value.unwrap_or_default()));
        }
        let base = base_value.and_then(builtin).ok_or(format!("base musí být jedna z {BUILTIN_DOMAIN_NAMES:?}"))?;
        let default = obj.get("default").and_then(Value::as_bool).ok_or("default musí být true/false")?;
        let requires_value = obj.get("requires_tuzkaocr").cloned().unwrap_or(Value::String("*".into()));
        if requires_value != Value::String("*".into()) {
            check_requires(&requires_value, UPSTREAM_VERSION)?;
        }
        let requires = requires_value.as_str().unwrap_or("*").to_string();
        let models = obj.get("models").and_then(Value::as_object).ok_or("models musí být objekt")?;
        let mut unknown: Vec<&String> =
            models.keys().filter(|k| !["ocr", "vocab", "layout"].contains(&k.as_str())).collect();
        unknown.sort();
        if let Some(k) = unknown.first() {
            return Err(format!("neznámý klíč models {k:?}"));
        }
        if !models.contains_key("ocr") || !models.contains_key("vocab") {
            return Err("models.ocr a models.vocab jsou povinné".into());
        }
        let models = PackModels {
            ocr: plain_filename(&models["ocr"], "ocr")?,
            vocab: plain_filename(&models["vocab"], "vocab")?,
            layout: match models.get("layout") {
                None | Some(Value::Null) => None,
                Some(v) => Some(plain_filename(v, "layout")?),
            },
        };
        let settings = PackSettings::parse(obj.get("settings").unwrap_or(&Value::Object(Default::default())))?;
        let checksums = obj.get("sha256").and_then(Value::as_object).ok_or("sha256 musí být objekt")?;
        for file in [Some(&models.ocr), Some(&models.vocab), models.layout.as_ref()].into_iter().flatten() {
            if !checksums.contains_key(file) {
                return Err(format!("chybí sha256 pro {file}"));
            }
        }
        let mut sha256 = BTreeMap::new();
        for (file, value) in checksums {
            let digest = value
                .as_str()
                .filter(|v| is_sha256(v))
                .ok_or(format!("sha256 pro {file:?} musí být 64 malých šestnáctkových znaků"))?;
            plain_filename(&Value::String(file.clone()), "sha256")?;
            sha256.insert(file.clone(), digest.to_string());
        }
        let style = crate::recognizer::style_model_path(Path::new(&models.ocr));
        let style_name = style.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if dir.join(&style_name).exists() && !checksums.contains_key(&style_name) {
            return Err(format!("chybí sha256 pro model stylu {style_name}"));
        }
        // _check_files: v pořadí položek sha256 v domain.json
        for (file, value) in checksums {
            let path = dir.join(file);
            let meta = fs::symlink_metadata(&path);
            if meta.as_ref().map_or(true, |m| m.file_type().is_symlink() || !m.is_file()) {
                return Err(format!("chybí soubor {file}"));
            }
            let actual = sha256_file(&path).map_err(|e| format!("nelze číst {file}: {e}"))?;
            if Some(actual.as_str()) != value.as_str() {
                return Err(format!("nesedí sha256 souboru {file}"));
            }
        }
        for file in [Some(&models.ocr), Some(&models.vocab), models.layout.as_ref()].into_iter().flatten() {
            if !dir.join(file).is_file() {
                return Err(format!("chybí soubor {file}"));
            }
        }
        let text_field = |key: &str| obj.get(key).and_then(Value::as_str).unwrap_or("").to_string();
        Ok(Self {
            name,
            version,
            title,
            description: text_field("description"),
            base,
            default,
            requires,
            models,
            settings,
            sha256,
            path: dir,
            source: source.to_path_buf(),
            author: text_field("author"),
            license: text_field("license"),
            warnings,
        })
    }

    /// Rozpoznávací model balíčku.
    pub fn ocr_model_path(&self) -> PathBuf {
        self.path.join(&self.models.ocr)
    }

    /// Slovník balíčku.
    pub fn vocab_path(&self) -> PathBuf {
        self.path.join(&self.models.vocab)
    }

    /// Model layoutu: z balíčku, jinak model základní domény v `models_dir`.
    pub fn layout_model_path(&self, models_dir: &Path) -> PathBuf {
        match &self.models.layout {
            Some(l) => self.path.join(l),
            None => models_dir.join(self.base.layout_model()),
        }
    }

    /// Volby pipeline: základní doména přepsaná nastavením balíčku (`build_domain_config`).
    pub fn page_options(&self) -> PageOptions {
        let mut o = self.base.page_options();
        self.settings.apply_page(&mut o);
        o
    }

    /// Volby detektoru layoutu: základní doména přepsaná nastavením balíčku.
    pub fn layout_options(&self) -> LayoutOptions {
        let mut o = self.base.layout_options();
        self.settings.apply_layout(&mut o);
        o
    }

    /// Verze uváděná ve výstupu (`combined_version`): `1.11.1+<název>.<verze>`.
    pub fn software_version(&self) -> String {
        format!("{UPSTREAM_VERSION}+{}.{}", self.name, self.version)
    }

    /// Popis balíčku ve výstupu: `domain <název> <verze>`.
    pub fn output_description(&self) -> String {
        format!("domain {} {}", self.name, self.version)
    }
}

/// Stav balíčku v registru.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackState {
    /// Načtený a použitelný.
    Ok,
    /// Vadný, přeskočený (běžné načtení).
    Skipped,
    /// Vadný (kontrola balíčků).
    Error,
}

/// Údaje o jednom balíčku v adresáři (`PackStatus`); u vadných balíčků z toho, co šlo přečíst.
#[derive(Clone, Debug, PartialEq)]
pub struct PackStatus {
    pub source: PathBuf,
    pub name: Option<String>,
    pub version: Option<String>,
    pub title: Option<String>,
    pub base: Option<String>,
    pub ocr_model: Option<String>,
    pub default: bool,
    pub state: PackState,
    pub reason: Option<String>,
}

/// Vybraná doména: vestavěná nebo z balíčku.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DomainRef<'a> {
    Builtin(Domain),
    Pack(&'a DomainPack),
}

impl DomainRef<'_> {
    /// Název domény.
    pub fn name(&self) -> &str {
        match self {
            DomainRef::Builtin(d) => domain_name(*d),
            DomainRef::Pack(p) => &p.name,
        }
    }
}

/// Vestavěné domény a balíčky z adresáře (`DomainRegistry`).
///
/// Na rozdíl od upstreamu se při načtení nezkouší otevřít modely výchozího balíčku;
/// vadný model se projeví až při vytvoření [`PageProcessor`](crate::PageProcessor).
#[derive(Clone, Debug, Default)]
pub struct DomainRegistry {
    packs: Vec<DomainPack>,
    statuses: Vec<PackStatus>,
    errors: Vec<String>,
    default_name: String,
}

impl DomainRegistry {
    /// Jen vestavěné domény.
    pub fn builtin() -> Self {
        Self { default_name: "print".into(), ..Self::default() }
    }

    /// Načte balíčky z adresáře jako upstream: vadné balíčky přeskočí (se stavem
    /// [`PackState::Skipped`]), ale chybu vrátí pro vadný výchozí balíček, duplicitní
    /// názvy a více výchozích balíčků. Neexistující adresář = žádné balíčky.
    pub fn scan(dir: impl AsRef<Path>) -> Result<Self> {
        Self::load(dir.as_ref(), false, &default_pack_cache()?)
    }

    /// Jako [`scan`](Self::scan) s vlastní mezipamětí pro `.tpack`.
    pub fn scan_with_cache(dir: impl AsRef<Path>, cache: &Path) -> Result<Self> {
        Self::load(dir.as_ref(), false, cache)
    }

    /// Kontrola balíčků (`--check-domains`): nikdy neselže, chyby jsou v [`errors`](Self::errors).
    pub fn check(dir: impl AsRef<Path>, cache: &Path) -> Self {
        Self::load(dir.as_ref(), true, cache).expect("kontrola nevrací chybu")
    }

    /// Registr z prostředí jako upstream: adresář [`default_domains_dir`] a výchozí doména
    /// z `TUZKAOCR_DEFAULT_DOMAIN`.
    pub fn from_env() -> Result<Self> {
        let mut reg = match default_domains_dir() {
            Some(dir) => Self::scan(dir)?,
            None => Self::builtin(),
        };
        if let Some(name) = std::env::var_os("TUZKAOCR_DEFAULT_DOMAIN") {
            reg.set_default(&name.to_string_lossy())?;
        }
        Ok(reg)
    }

    fn load(dir: &Path, check: bool, cache: &Path) -> Result<Self> {
        let mut reg = Self::builtin();
        if dir.is_dir() {
            reg.load_directory(dir, check, cache)?;
        }
        reg.validate_duplicates(check, dir)?;
        let defaults: Vec<&PackStatus> =
            reg.statuses.iter().filter(|s| s.state == PackState::Ok && s.default).collect();
        if defaults.len() == 1 {
            reg.default_name = defaults[0].name.clone().unwrap_or_default();
        }
        Ok(reg)
    }

    fn load_directory(&mut self, dir: &Path, check: bool, cache: &Path) -> Result<()> {
        let mut entries: Vec<PathBuf> = match fs::read_dir(dir) {
            Ok(rd) => rd.filter_map(|e| e.ok().map(|e| e.path())).collect(),
            Err(e) => {
                if check {
                    self.errors.push(format!("{}: nelze projít adresář domén: {e}", dir.display()));
                }
                return Ok(());
            }
        };
        let file_name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        entries.sort_by_key(|p| crate::py::casefold(&file_name(p)));
        for source in entries {
            let fname = file_name(&source);
            if fname.starts_with('.') {
                continue;
            }
            let is_tpack =
                source.is_file() && source.extension().is_some_and(|e| e.to_string_lossy().to_lowercase() == "tpack");
            let is_dir_pack = source.is_dir() && source.join("domain.json").is_file();
            if !is_tpack && !is_dir_pack {
                continue;
            }
            let mut status = PackStatus {
                source: source.clone(),
                name: None,
                version: None,
                title: None,
                base: None,
                ocr_model: None,
                default: false,
                state: PackState::Skipped,
                reason: None,
            };
            // údaje pro výpis i z vadného balíčku
            if let Ok(pdir) = pack_directory(&source, cache)
                && let Ok(text) = fs::read_to_string(pdir.join("domain.json"))
                && let Ok(Value::Object(raw)) = serde_json::from_str::<Value>(&text)
            {
                let s = |k: &str| raw.get(k).and_then(Value::as_str).map(String::from);
                status.name = s("name");
                status.version = s("version");
                status.title = s("title");
                status.base = s("base");
                status.ocr_model =
                    raw.get("models").and_then(|m| m.get("ocr")).and_then(Value::as_str).map(String::from);
                status.default = raw.get("default") == Some(&Value::Bool(true));
            }
            match DomainPack::read_manifest(&source, cache) {
                Ok(pack) => {
                    status.name = Some(pack.name.clone());
                    status.version = Some(pack.version.clone());
                    status.title = Some(pack.title.clone());
                    status.base = Some(domain_name(pack.base).into());
                    status.ocr_model = Some(pack.models.ocr.clone());
                    status.default = pack.default;
                    status.state = PackState::Ok;
                    self.packs.push(pack);
                }
                Err(reason) => {
                    status.state = if check { PackState::Error } else { PackState::Skipped };
                    status.reason = Some(reason.clone());
                    if check {
                        self.errors.push(format!("{fname}: {reason}"));
                    } else if status.default {
                        return Err(pack_error(
                            &source,
                            format!("výchozí doménový balíček {fname} je vadný: {reason}"),
                        ));
                    }
                }
            }
            self.statuses.push(status);
        }
        Ok(())
    }

    fn validate_duplicates(&mut self, check: bool, dir: &Path) -> Result<()> {
        let fname = |s: &PackStatus| s.source.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let valid: Vec<usize> = (0..self.statuses.len()).filter(|&i| self.statuses[i].state == PackState::Ok).collect();
        let mut errors = Vec::new();
        let mut problem = std::collections::BTreeSet::new();
        let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for &i in &valid {
            by_name.entry(self.statuses[i].name.clone().unwrap_or_default()).or_default().push(i);
        }
        // pořadí jako slovník v Pythonu: podle prvního výskytu
        let mut names: Vec<(&String, &Vec<usize>)> = by_name.iter().collect();
        names.sort_by_key(|(_, v)| v[0]);
        for (name, copies) in names {
            if copies.len() > 1 {
                errors.push(format!(
                    "duplicitní název domény {name:?} v {} a {}",
                    fname(&self.statuses[copies[0]]),
                    fname(&self.statuses[copies[1]])
                ));
                problem.extend(copies.iter().copied());
            }
        }
        let defaults: Vec<usize> = valid.iter().copied().filter(|&i| self.statuses[i].default).collect();
        if defaults.len() > 1 {
            errors.push(format!(
                "více výchozích doménových balíčků: {} a {}",
                fname(&self.statuses[defaults[0]]),
                fname(&self.statuses[defaults[1]])
            ));
            problem.extend(defaults.iter().copied());
        }
        if errors.is_empty() {
            return Ok(());
        }
        if !check {
            return Err(pack_error(dir, errors.join("; ")));
        }
        let joined = errors.join("; ");
        self.errors.extend(errors);
        for i in problem {
            self.statuses[i].state = PackState::Error;
            self.statuses[i].reason = Some(joined.clone());
        }
        let ok_names: Vec<String> =
            self.statuses.iter().filter(|s| s.state == PackState::Ok).filter_map(|s| s.name.clone()).collect();
        self.packs.retain(|p| ok_names.contains(&p.name));
        Ok(())
    }

    /// Nastaví výchozí doménu (`TUZKAOCR_DEFAULT_DOMAIN`): `print` (i `""`, `default`,
    /// `printed`), vestavěnou doménu nebo načtený balíček.
    pub fn set_default(&mut self, name: &str) -> Result<()> {
        if ["", "default", "print", "printed"].contains(&name) {
            self.default_name = "print".into();
            return Ok(());
        }
        if builtin(name).is_some() || self.pack(name).is_some() {
            self.default_name = name.into();
            return Ok(());
        }
        let reason = match retired_domain_message(name) {
            Some(msg) => format!("TUZKAOCR_DEFAULT_DOMAIN={name:?}: {msg}"),
            None => format!("TUZKAOCR_DEFAULT_DOMAIN={name:?} není načtená doména"),
        };
        Err(Error::InvalidInput(reason))
    }

    /// Název výchozí domény.
    pub fn default_name(&self) -> &str {
        &self.default_name
    }

    /// Načtené balíčky.
    pub fn packs(&self) -> &[DomainPack] {
        &self.packs
    }

    /// Balíček podle názvu.
    pub fn pack(&self, name: &str) -> Option<&DomainPack> {
        self.packs.iter().find(|p| p.name == name)
    }

    /// Stav všech balíčků v adresáři (načtených i vadných).
    pub fn statuses(&self) -> &[PackStatus] {
        &self.statuses
    }

    /// Chyby z kontroly ([`check`](Self::check)).
    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    /// Názvy domén: vestavěné (včetně `default` a `printed`) a seřazené balíčky.
    pub fn names(&self) -> Vec<String> {
        let mut packs: Vec<String> = self.packs.iter().map(|p| p.name.clone()).collect();
        packs.sort();
        BUILTIN_NAMES.iter().map(|s| s.to_string()).chain(packs).collect()
    }

    /// Doména podle názvu (`resolve`): `None`, `""` a `default` = výchozí doména,
    /// `print` a `printed` = vždy vestavěný tisk.
    pub fn resolve(&self, name: Option<&str>) -> Result<DomainRef<'_>> {
        let name = match name {
            None | Some("") | Some("default") => self.default_name.as_str(),
            Some("print" | "printed") => return Ok(DomainRef::Builtin(Domain::Print)),
            Some(n) => n,
        };
        if let Some(d) = builtin(name) {
            return Ok(DomainRef::Builtin(d));
        }
        self.pack(name).map(DomainRef::Pack).ok_or_else(|| {
            let msg = retired_domain_message(name)
                .unwrap_or_else(|| format!("neznámá doména {name:?}; dostupné: {}", self.names().join(", ")));
            Error::InvalidInput(msg)
        })
    }
}

/// Adresář doménových balíčků jako upstream: `TUZKAOCR_DOMAINS_DIR` (prázdná hodnota =
/// žádný), jinak `$XDG_DATA_HOME/tuzkaocr/domains` nebo `~/.local/share/tuzkaocr/domains`.
pub fn default_domains_dir() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("TUZKAOCR_DOMAINS_DIR") {
        return (!v.is_empty()).then(|| expand_user(Path::new(&v)));
    }
    let data_home = match std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        Some(x) => expand_user(Path::new(&x)),
        None => home_dir()?.join(".local").join("share"),
    };
    Some(data_home.join("tuzkaocr").join("domains"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_and_requirements() {
        assert_eq!(version_tuple("1.11.1").unwrap(), [1, 11, 1]);
        assert_eq!(version_tuple("١.٢.٣").unwrap(), [1, 2, 3]);
        assert!(version_tuple("1.2").is_err() && version_tuple("1.2.x").is_err() && version_tuple("1..2").is_err());
        let req = |s: &str| check_requires(&Value::String(s.into()), "1.11.1");
        assert!(req(">=1.10.0, <2.0.0").is_ok());
        assert!(req("==1.11.1").is_ok() && req("=1.11.1").is_ok() && req(">= 1.11.1").is_ok());
        assert!(req(">1.11.1").is_err() && req("<1.11.1").is_err());
        assert!(req("~1.0.0").is_err() && req("").is_err() && req(">=1.0").is_err());
        assert!(check_requires(&Value::Null, "1.11.1").is_err());
    }

    #[test]
    fn filenames() {
        let f = |s: &str| plain_filename(&Value::String(s.into()), "ocr");
        assert!(f("rec.onnx").is_ok());
        assert!(f("a/b.onnx").is_err() && f("a\\b").is_err() && f("..x").is_err() && f(".").is_err() && f("").is_err());
        assert!(plain_filename(&Value::Bool(true), "ocr").is_err());
    }
}
