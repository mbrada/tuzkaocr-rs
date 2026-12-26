//! Zpracování celé stránky – port `PageProcessor` z `tuzkaocr/pipeline.py`.
//!
//! [`PageProcessor::process`] volitelně určí orientaci stránky a otočí ji, provede detekci
//! layoutu, vyřízne a narovná řádky, rozpozná je, volitelně potlačí prosvítající text
//! z rubu a přiřadí řádkům role a výsledek složí do bloků s řádky a slovy v souřadnicích
//! původního obrázku. Výstup ALTO a PAGE XML dělá modul [`output`](crate::output).

mod crop;
mod orient;
mod showthrough;

pub use crop::{LineCrop, TARGET_H, contrast_stats, contrast_stretch, extract_crop, pitch_calibrate, stretch_crop};
pub use orient::{choose_probe_angle, map_blocks_back, probe_score, rotate_point_back, rotate_rect_back};
pub use showthrough::{filter_lines, ink_contrast};

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::ctc::{LineResult, WordSpan};
use crate::cv::Mat;
use crate::cv::color::{bgr_to_gray, gray_to_bgr};
use crate::cv::rotate::rot90;
use crate::cv::warp::{Matrix3, perspective_transform};
use crate::domains::{DomainPack, DomainRef};
use crate::error::{Error, Result};
use crate::lang::{LANG_MODEL, LanguageDetector};
use crate::layout::{Domain, Layout, LayoutDetector, LayoutOptions};
use crate::numpy;
use crate::orientation::{CLASS_ANGLES, ORIENTATION_MODEL, OrientationClassifier};
use crate::output::{Software, XmlOptions};
use crate::recognizer::{Recognizer, RecognizerOptions};
use crate::role::{ROLE_MODEL, RoleClassifier};

/// Krok výstupu rozpoznávacího modelu ve sloupcích výřezu (`_BACKBONE_STRIDE`).
pub const BACKBONE_STRIDE: usize = 2;

/// Znaky, které na konci slova značí rozdělení slova (`alto.HYPHEN_CHARS`).
pub const HYPHEN_CHARS: &str = "-\u{2010}\u{2011}\u{00ad}\u{00ac}=\u{2e17}";

/// Úprava kontrastu před rozpoznáváním (`TUZKAOCR_CONTRAST`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Contrast {
    /// Bez úprav (výchozí).
    #[default]
    Off,
    /// Roztažení jasu celé stránky (inkoust → 0, papír → 255) před layoutem i rozpoznáním.
    On,
    /// Jako `On`, ale jen pro stránky se světlým inkoustem (0,5. percentil nad `contrast_ink`).
    Auto,
    /// Roztažení jasu každého výřezu řádku zvlášť.
    Line,
}

/// Určení orientace stránky (`TUZKAOCR_ORIENTATION`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OrientationMode {
    /// Stránka se bere tak, jak je (výchozí).
    #[default]
    Off,
    /// Orientaci odhadne klasifikátor `orient-A`, nejisté případy ověří zkušební rozpoznání.
    Auto,
}

/// Nastavení zpracování stránky (podmnožina upstream `Config`, která se týká pipeline).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PageOptions {
    /// Násobek výšky řádku při vyřezávání (`height_scale`, 0,1–10).
    pub height_scale: f64,
    /// Prodloužení výřezu na obou koncích jako podíl jeho výšky (`crop_endpoint_ext`).
    pub crop_endpoint_ext: f64,
    pub contrast: Contrast,
    /// Práh tmavosti inkoustu pro [`Contrast::Auto`] (`contrast_ink`).
    pub contrast_ink: f64,
    /// Potlačení prosvítajícího textu z rubu (`showthrough`).
    pub showthrough: bool,
    /// Určení orientace stránky (`orientation`).
    pub orientation: OrientationMode,
    /// Pod touto jistotou klasifikátoru se zkusí rozpoznat všechny čtyři úhly
    /// (`orientation_threshold`, 0–1).
    pub orientation_threshold: f64,
    /// Ověřovat nejistou nebo otočenou předpověď zkušebním rozpoznáním (`orientation_probe`).
    pub orientation_probe: bool,
    /// Po rozpoznání s nízkou jistotou zkusit ještě ostatní úhly (`orientation_recheck`).
    pub orientation_recheck: bool,
    /// Jistota znaků, pod kterou se dělá dodatečná kontrola (`orientation_recheck_conf`).
    pub orientation_recheck_conf: f64,
    /// Minimální počet znaků pro dodatečnou kontrolu (`orientation_recheck_chars`).
    pub orientation_recheck_chars: usize,
    /// Klasifikace rolí řádků modelem `role-H5` (`role_classifier`).
    pub roles: bool,
}

impl Default for PageOptions {
    fn default() -> Self {
        Domain::Print.page_options()
    }
}

impl PageOptions {
    /// Kontrola rozsahů jako `Config.__post_init__` upstreamu.
    pub fn validate(&self) -> Result<()> {
        let bad = |what: &str| Err(Error::InvalidInput(what.to_string()));
        if !(0.1..=10.0).contains(&self.height_scale) {
            return bad("height_scale musí být v rozsahu 0,1–10");
        }
        if !(0.0..=1.0).contains(&self.orientation_threshold) {
            return bad("orientation_threshold musí být v rozsahu 0–1");
        }
        if !(0.0..=1.0).contains(&self.orientation_recheck_conf) {
            return bad("orientation_recheck_conf musí být v rozsahu 0–1");
        }
        if self.orientation_recheck_chars == 0 {
            return bad("orientation_recheck_chars musí být kladné");
        }
        if self.contrast_ink < 0.0 {
            return bad("contrast_ink nesmí být záporné");
        }
        Ok(())
    }
}

impl Domain {
    /// Nastavení pipeline jako `build_domain_config` upstreamu.
    pub fn page_options(self) -> PageOptions {
        PageOptions {
            height_scale: 1.0,
            crop_endpoint_ext: if self == Domain::Handwritten { 0.3 } else { 0.0 },
            contrast: Contrast::Off,
            contrast_ink: 120.0,
            showthrough: self == Domain::Print,
            orientation: OrientationMode::Off,
            orientation_threshold: 0.9,
            orientation_probe: true,
            orientation_recheck: false,
            orientation_recheck_conf: 0.8,
            orientation_recheck_chars: 200,
            roles: false,
        }
    }
}

/// Role řádku podle klasifikátoru rolí.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Běžný text.
    Body,
    /// Nadpis.
    Heading,
    /// Živé záhlaví stránky.
    Header,
    /// Zápatí.
    Footer,
    /// Číslo stránky.
    PageNumber,
}

impl Role {
    /// Název role jako v upstreamu (`body`, `heading`, `header`, `footer`, `page_number`).
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Body => "body",
            Role::Heading => "heading",
            Role::Header => "header",
            Role::Footer => "footer",
            Role::PageNumber => "page_number",
        }
    }
}

/// Mezera mezi slovy (ALTO `SP`), jen u otočených stránek.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Space {
    pub x: i32,
    pub y: i32,
    pub width: i32,
}

/// Jak se určila orientace stránky.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OrientationMethod {
    /// Orientace se neurčovala.
    #[default]
    Off,
    /// Předpověď klasifikátoru bez ověření.
    Classifier,
    /// Zkušební rozpoznání v kandidátních úhlech.
    Probe,
    /// Dodatečná kontrola všech úhlů po rozpoznání s nízkou jistotou.
    Recheck,
}

/// Orientace stránky (upstream `orientation_*` v metadatech).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct PageOrientation {
    /// Úhel, o který se stránka otočila proti směru hodinových ručiček do vzpřímené polohy.
    pub angle: u32,
    /// Jistota zvoleného úhlu (klasifikátoru, nebo skóre zkušebního rozpoznání).
    pub confidence: Option<f64>,
    /// Jistota předpovědi klasifikátoru.
    pub classifier_confidence: Option<f64>,
    pub method: OrientationMethod,
    /// Proběhla dodatečná kontrola všech úhlů.
    pub recheck: bool,
}

/// Obdélník v pixelech stránky.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct BBox {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Rozpoznané slovo.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Word {
    pub text: String,
    pub bbox: BBox,
    /// Průměrná jistota znaků (chybí, pokud model nevrátil jistotu pro každý znak).
    pub conf: Option<f64>,
    /// Jistota jednotlivých znaků.
    pub char_conf: Vec<f32>,
    /// U slova končícího spojovníkem obdélníky kmene a spojovníku (pro ALTO `HYP`).
    pub hyphen: Option<(BBox, BBox)>,
}

/// Rozpoznaný řádek.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Line {
    pub text: String,
    pub bbox: BBox,
    /// Průměrná jistota znaků řádku.
    pub conf: f64,
    pub words: Vec<Word>,
    /// Čtyřúhelník výřezu ve stránce (levý horní, pravý horní, pravý dolní, levý dolní).
    pub polygon: Vec<(f64, f64)>,
    /// Účaří v pixelech stránky.
    pub baseline: Vec<(f64, f64)>,
    /// Role řádku (jen se zapnutým klasifikátorem rolí).
    pub role: Option<Role>,
    /// Obdélník řádku ve vzpřímené stránce, pokud se stránka před rozpoznáním otáčela
    /// (upstream `style_hpos` …; ALTO z něj odvozuje velikost písma a zarovnání).
    pub upright_bbox: Option<BBox>,
    /// Mezery mezi slovy u otočené stránky (upstream `spaces`); jinak prázdné a ALTO
    /// je dopočítá z obdélníků slov.
    pub spaces: Vec<Space>,
}

/// Blok textu (region layoutu, ve kterém se něco přečetlo).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Block {
    pub lines: Vec<Line>,
    /// Konvexní obal regionu v pixelech stránky.
    pub polygon: Option<Vec<(i32, i32)>>,
    /// Otočení textu bloku ve stupních (ALTO `ROTATION`), pokud se stránka otáčela.
    pub rotation: Option<i32>,
}

/// Předzpracování, které pipeline provedla (pro metadata výstupu).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Preprocessing {
    /// Stránka otočena o `angle` stupňů proti směru hodinových ručiček do vzpřímené polohy.
    Rotation { angle: u32 },
    /// Jas stránky roztažen z rozsahu `low` (inkoust) – `median` (papír) na 0–255.
    PageContrast { low: f64, median: f64 },
    /// Jas každého výřezu řádku roztažen zvlášť.
    LineContrast,
}

impl Preprocessing {
    /// Popis a nastavení kroku pro ALTO `preOperation` (texty jako upstream).
    pub fn describe(&self) -> (String, String) {
        match *self {
            Preprocessing::Rotation { angle } => (
                "page image rotated upright before layout analysis and recognition; \
                 coordinates refer to the original image"
                    .into(),
                format!("rotation {angle} degrees counterclockwise"),
            ),
            Preprocessing::PageContrast { low, median } => (
                "page contrast stretched before layout analysis and recognition".into(),
                format!("gray levels {low:.0} (ink) to {median:.0} (paper) stretched to 0-255"),
            ),
            Preprocessing::LineContrast => (
                "contrast of each text line image stretched before recognition".into(),
                "per-line gray levels from the darkest ink to the median background stretched to 0-255".into(),
            ),
        }
    }
}

/// Výsledek zpracování stránky.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Page {
    pub width: usize,
    pub height: usize,
    /// Bloky v pořadí čtení.
    pub blocks: Vec<Block>,
    /// Průměrná jistota neprázdných řádků.
    pub mean_conf: f64,
    /// Měřítko map detektoru vůči (vzpřímené) stránce.
    pub img_scale: f64,
    /// Orientace stránky.
    pub orientation: PageOrientation,
    /// Provedené předzpracování v pořadí (otočení, úprava kontrastu).
    pub preprocessing: Vec<Preprocessing>,
}

impl Page {
    /// Prostý text: řádky bloku pod sebou, bloky oddělené prázdným řádkem (`_blocks_to_text`).
    pub fn text(&self) -> String {
        let mut parts: Vec<&str> = Vec::new();
        for block in &self.blocks {
            parts.extend(block.lines.iter().map(|l| l.text.as_str()));
            parts.push("");
        }
        let joined = parts.join("\n");
        format!("{}\n", joined.trim_end())
    }

    /// Počet řádků ve všech blocích.
    pub fn line_count(&self) -> usize {
        self.blocks.iter().map(|b| b.lines.len()).sum()
    }
}

/// Výřezy řádků stránky v pořadí regionů a řádků (vynechané řádky chybí).
#[derive(Clone, Debug, Default)]
pub struct CroppedLines {
    /// Výřezy předané rozpoznávači.
    pub crops: Vec<LineCrop>,
    /// U [`Contrast::Line`] výřez před roztažením kontrastu (na měření prosvítání).
    pub inks: Vec<Option<Mat<u8>>>,
    /// Index regionu layoutu každého výřezu.
    pub regions: Vec<usize>,
    /// Účaří každého výřezu v pixelech stránky.
    pub baselines: Vec<Vec<(f64, f64)>>,
}

impl CroppedLines {
    pub fn len(&self) -> usize {
        self.crops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.crops.is_empty()
    }
}

/// Mezivýsledky rozpoznávání (pro ladění a testy shody s upstreamem).
#[derive(Clone, Debug)]
pub struct Recognition {
    pub layout: Layout,
    pub lines: CroppedLines,
    /// Přečtení před potlačením prosvítání.
    pub raw_results: Vec<LineResult>,
    /// Konečná přečtení (po potlačení prosvítání, je-li zapnuté).
    pub results: Vec<LineResult>,
    pub mean_conf: f64,
}

/// Výřezy všech řádků layoutu (část `_recognize_pass` před rozpoznáním).
/// `img` je stránka BGR, ze které se layout počítal.
pub fn crop_lines(img: &Mat<u8>, layout: &Layout, opts: &PageOptions) -> CroppedLines {
    let hs = opts.height_scale;
    let scale = layout.img_scale;
    let mut out = CroppedLines::default();
    for (ri, region) in layout.regions.iter().enumerate() {
        let heights = pitch_calibrate(&region.lines);
        for (line, &(asc, desc)) in region.lines.iter().zip(&heights) {
            let Some(mut crop) = extract_crop(img, &line.baseline, asc * hs, desc * hs, scale, opts.crop_endpoint_ext)
            else {
                continue;
            };
            if line.large {
                crop = stretch_crop(&crop);
            }
            let mut ink = None;
            if opts.contrast == Contrast::Line {
                let (low, median) = contrast_stats(&crop.gray, false);
                let stretched = contrast_stretch(&crop.gray, low, median);
                ink = Some(std::mem::replace(&mut crop.gray, stretched));
            }
            out.crops.push(crop);
            out.inks.push(ink);
            out.regions.push(ri);
            out.baselines.push(line.baseline.iter().map(|p| (p.x * scale, p.y * scale)).collect());
        }
    }
    out
}

/// Průměrná jistota řádků s neprázdným textem.
pub fn mean_confidence(results: &[LineResult]) -> f64 {
    let confs: Vec<f64> = results.iter().filter(|r| !r.text.trim().is_empty()).map(|r| r.confidence).collect();
    if confs.is_empty() { 0.0 } else { numpy::mean(&confs) }
}

/// Stránka připravená pro layout: BGR, případně s roztaženým kontrastem.
#[derive(Clone, Debug)]
pub struct PreparedPage<'a> {
    pub image: Cow<'a, Mat<u8>>,
    /// Jas inkoustu a papíru (`low`, `median`), pokud se kontrast stránky upravoval.
    pub contrast: Option<(f64, f64)>,
}

/// Převod na BGR a kontrast celé stránky (`contrast` on/auto) jako v `PageProcessor._run`.
/// Při úpravě kontrastu přijde stránka o barvu (šedotónová zopakovaná do tří kanálů).
pub fn prepare_page<'a>(img: &'a Mat<u8>, opts: &PageOptions) -> Result<PreparedPage<'a>> {
    if img.width == 0 || img.height == 0 {
        return Err(Error::InvalidInput("prázdný obrázek".into()));
    }
    let image: Cow<'a, Mat<u8>> = match img.channels {
        3 => Cow::Borrowed(img),
        1 => Cow::Owned(gray_to_bgr(img)),
        n => {
            return Err(Error::InvalidInput(format!("stránka musí být BGR (3 kanály) nebo šedotónová, má {n} kanálů")));
        }
    };
    if !matches!(opts.contrast, Contrast::On | Contrast::Auto) {
        return Ok(PreparedPage { image, contrast: None });
    }
    let gray = bgr_to_gray(&image);
    let (low, median) = contrast_stats(&gray, true);
    if opts.contrast == Contrast::Auto && low <= opts.contrast_ink {
        return Ok(PreparedPage { image, contrast: None });
    }
    let stretched = gray_to_bgr(&contrast_stretch(&gray, low, median));
    Ok(PreparedPage { image: Cow::Owned(stretched), contrast: Some((low, median)) })
}

/// Jeden průchod stránkou v dané orientaci.
struct Pass {
    /// Otočená stránka (u úhlu 0 se používá připravená stránka bez kopie).
    rotated: Option<Mat<u8>>,
    rec: Recognition,
    blocks: Vec<Block>,
}

/// Engine pro zpracování stránek: detektor layoutu + rozpoznávač řádků; klasifikátory
/// orientace a rolí a detektor jazyka se načtou z adresáře modelů, až budou potřeba.
pub struct PageProcessor {
    detector: LayoutDetector,
    recognizer: Recognizer,
    options: PageOptions,
    models_dir: Option<PathBuf>,
    threads: usize,
    cpu_mem_arena: bool,
    orientation: OnceLock<OrientationClassifier>,
    roles: OnceLock<RoleClassifier>,
    lang: OnceLock<LanguageDetector>,
    software: Software,
}

impl PageProcessor {
    /// Engine z načtených modelů. Pro orientaci, role a detekci jazyka je potřeba nastavit
    /// adresář modelů ([`with_models_dir`](Self::with_models_dir)) nebo modely předat přímo.
    pub fn new(detector: LayoutDetector, recognizer: Recognizer, options: PageOptions) -> Self {
        let software = Software {
            recognition: crate::output::display_name(recognizer.model_path()),
            layout: Some(crate::output::display_name(detector.model_path())),
            ..Software::default()
        };
        let threads = detector.options().threads;
        let cpu_mem_arena = detector.options().cpu_mem_arena;
        Self {
            detector,
            recognizer,
            options,
            models_dir: None,
            threads,
            cpu_mem_arena,
            orientation: OnceLock::new(),
            roles: OnceLock::new(),
            lang: OnceLock::new(),
            software,
        }
    }

    /// Načte modely vestavěné domény z adresáře (`dec-B-*.onnx`, `rec-*.onnx`, `vocab.json`)
    /// s výchozím počtem vláken.
    pub fn for_domain(models_dir: impl AsRef<Path>, domain: Domain) -> Result<Self> {
        Self::for_domain_with(models_dir, domain, &RecognizerOptions::default())
    }

    /// Jako [`for_domain`](Self::for_domain); vlákna a arena alokátor z `rec_opts` platí
    /// i pro detektor layoutu a klasifikátor rolí.
    pub fn for_domain_with(models_dir: impl AsRef<Path>, domain: Domain, rec_opts: &RecognizerOptions) -> Result<Self> {
        let dir = models_dir.as_ref();
        let mut layout_opts = domain.layout_options();
        layout_opts.threads = rec_opts.threads;
        layout_opts.cpu_mem_arena = rec_opts.cpu_mem_arena;
        let detector = LayoutDetector::from_file(dir.join(domain.layout_model()), &layout_opts)?;
        let recognizer = Recognizer::from_files(dir.join(domain.ocr_model()), dir.join("vocab.json"), rec_opts)?;
        Ok(Self::new(detector, recognizer, domain.page_options()).with_models_dir(dir))
    }

    /// Engine pro doménový balíček: rozpoznávač a slovník z balíčku, model layoutu
    /// z balíčku nebo ze základní domény v `models_dir`, nastavení základní domény přepsané
    /// balíčkem (`build_domain_config`). Modely orientace, rolí a jazyka se berou
    /// z `models_dir`; výstup uvádí verzi `1.11.1+<balíček>.<verze>` a popis balíčku.
    pub fn for_pack(models_dir: impl AsRef<Path>, pack: &DomainPack, rec_opts: &RecognizerOptions) -> Result<Self> {
        let dir = models_dir.as_ref();
        let mut layout_opts = pack.layout_options();
        layout_opts.threads = rec_opts.threads;
        layout_opts.cpu_mem_arena = rec_opts.cpu_mem_arena;
        let detector = LayoutDetector::from_file(pack.layout_model_path(dir), &layout_opts)?;
        let recognizer = Recognizer::from_files(pack.ocr_model_path(), pack.vocab_path(), rec_opts)?;
        let mut proc = Self::new(detector, recognizer, pack.page_options()).with_models_dir(dir);
        proc.software.version = pack.software_version();
        proc.software.domain = Some(pack.output_description());
        Ok(proc)
    }

    /// Engine pro doménu z [`DomainRegistry`](crate::domains::DomainRegistry)
    /// (vestavěnou nebo balíček).
    pub fn for_domain_ref(
        models_dir: impl AsRef<Path>,
        domain: DomainRef<'_>,
        rec_opts: &RecognizerOptions,
    ) -> Result<Self> {
        match domain {
            DomainRef::Builtin(d) => Self::for_domain_with(models_dir, d, rec_opts),
            DomainRef::Pack(p) => Self::for_pack(models_dir, p, rec_opts),
        }
    }

    /// Adresář, ze kterého se při první potřebě načtou `orient-A.onnx`, `role-H5.onnx`
    /// a `lang-A-v1.npz`.
    pub fn with_models_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.models_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Použije zadaný klasifikátor orientace místo načtení z adresáře modelů.
    pub fn set_orientation_classifier(&mut self, classifier: OrientationClassifier) {
        self.orientation = OnceLock::from(classifier);
    }

    /// Použije zadaný klasifikátor rolí místo načtení z adresáře modelů.
    pub fn set_role_classifier(&mut self, classifier: RoleClassifier) {
        self.roles = OnceLock::from(classifier);
    }

    /// Použije zadaný detektor jazyka místo načtení z adresáře modelů.
    pub fn set_language_detector(&mut self, detector: LanguageDetector) {
        self.lang = OnceLock::from(detector);
    }

    pub fn detector(&self) -> &LayoutDetector {
        &self.detector
    }

    pub fn recognizer(&self) -> &Recognizer {
        &self.recognizer
    }

    pub fn options(&self) -> &PageOptions {
        &self.options
    }

    pub fn options_mut(&mut self) -> &mut PageOptions {
        &mut self.options
    }

    /// Volby detektoru layoutu (pořadí čtení, velký text, zmenšení stránky).
    pub fn layout_options(&self) -> &LayoutOptions {
        self.detector.options()
    }

    /// Volby detektoru layoutu ke změně mezi stránkami; viz [`LayoutDetector::options_mut`].
    pub fn layout_options_mut(&mut self) -> &mut LayoutOptions {
        self.detector.options_mut()
    }

    /// Údaje o software a modelech pro metadata ALTO a PAGE XML.
    pub fn software(&self) -> &Software {
        &self.software
    }

    pub fn software_mut(&mut self) -> &mut Software {
        &mut self.software
    }

    fn model_file(&self, name: &str) -> Result<PathBuf> {
        self.models_dir.as_ref().map(|d| d.join(name)).ok_or_else(|| {
            Error::InvalidInput(format!(
                "model {name} není načtený a PageProcessor nemá adresář modelů (with_models_dir)"
            ))
        })
    }

    /// Klasifikátor orientace (při prvním použití se načte `orient-A.onnx`).
    pub fn orientation_classifier(&self) -> Result<&OrientationClassifier> {
        if let Some(c) = self.orientation.get() {
            return Ok(c);
        }
        let c = OrientationClassifier::from_file(self.model_file(ORIENTATION_MODEL)?)?;
        Ok(self.orientation.get_or_init(|| c))
    }

    /// Klasifikátor rolí (při prvním použití se načte `role-H5.onnx`).
    pub fn role_classifier(&self) -> Result<&RoleClassifier> {
        if let Some(c) = self.roles.get() {
            return Ok(c);
        }
        let c = RoleClassifier::from_file(self.model_file(ROLE_MODEL)?, self.threads, self.cpu_mem_arena)?;
        Ok(self.roles.get_or_init(|| c))
    }

    /// Detektor jazyka (při prvním použití se načte `lang-A-v1.npz`).
    pub fn language_detector(&self) -> Result<&LanguageDetector> {
        if let Some(d) = self.lang.get() {
            return Ok(d);
        }
        let d = LanguageDetector::from_file(self.model_file(LANG_MODEL)?)?;
        Ok(self.lang.get_or_init(|| d))
    }

    /// Jazyk textu (`cs`, `de`, `en`, `sk`, `pl`, `la`), nebo `None` u krátkého textu
    /// či jiného jazyka.
    pub fn detect_language(&self, text: &str) -> Result<Option<String>> {
        Ok(self.language_detector()?.detect(text).map(str::to_string))
    }

    /// Jazyk pro výstup: `opts.language`, jinak detekce z textu stránky.
    fn output_language(&self, page: &Page, opts: &XmlOptions) -> Result<Option<String>> {
        match opts.language.as_deref().map(crate::py::strip).filter(|l| !l.is_empty()) {
            Some(l) => Ok(Some(l.to_string())),
            None => self.detect_language(&page.text()),
        }
    }

    /// ALTO XML stránky. U profilu NDK se jazyk bez `opts.language` určí z textu.
    pub fn alto(&self, page: &Page, opts: &XmlOptions) -> Result<String> {
        let mut opts = opts.clone();
        opts.language = match opts.profile {
            crate::output::AltoProfile::Ndk => self.output_language(page, &opts)?,
            crate::output::AltoProfile::Basic => None,
        };
        crate::output::alto::build_alto(page, &opts, &self.software)
    }

    /// PAGE XML stránky. Jazyk se bez `opts.language` určí z textu.
    pub fn page_xml(&self, page: &Page, opts: &XmlOptions) -> Result<String> {
        let mut opts = opts.clone();
        opts.language = self.output_language(page, &opts)?;
        crate::output::pagexml::build_page_xml(page, &opts, &self.software)
    }

    /// Zpracuje stránku v pořadí BGR (3 kanály, jako `cv2.imdecode`) nebo šedotónovou.
    pub fn process(&self, img: &Mat<u8>) -> Result<Page> {
        let opts = &self.options;
        opts.validate()?;
        let prepared = prepare_page(img, opts)?;
        let run = |angle: u32| -> Result<Pass> {
            let rotated = (angle != 0).then(|| rot90(&prepared.image, angle / 90));
            let rec = self.recognize(rotated.as_ref().unwrap_or(&prepared.image))?;
            let blocks = assemble_blocks(&rec.layout, &rec.lines, &rec.results);
            Ok(Pass { rotated, rec, blocks })
        };
        let scores = |runs: &BTreeMap<u32, Pass>| -> BTreeMap<u32, (f64, usize)> {
            runs.iter().map(|(&a, p)| (a, probe_score(&p.rec.raw_results))).collect()
        };
        let mut runs: BTreeMap<u32, Pass> = BTreeMap::new();
        let mut fully_probed = false;
        let mut orientation = PageOrientation::default();
        match opts.orientation {
            OrientationMode::Off => {
                runs.insert(0, run(0)?);
            }
            OrientationMode::Auto => {
                let pred = self.orientation_classifier()?.predict(img)?;
                orientation.classifier_confidence = Some(pred.confidence);
                let unsure = pred.confidence < opts.orientation_threshold;
                if opts.orientation_probe && (unsure || pred.angle != 0) {
                    let candidates: Vec<u32> = if unsure { CLASS_ANGLES.to_vec() } else { vec![0, pred.angle] };
                    for &a in &candidates {
                        if let Entry::Vacant(e) = runs.entry(a) {
                            e.insert(run(a)?);
                        }
                    }
                    fully_probed = candidates.len() == CLASS_ANGLES.len();
                    let s = scores(&runs);
                    orientation.angle = choose_probe_angle(&s);
                    orientation.confidence = Some(s[&orientation.angle].0);
                    orientation.method = OrientationMethod::Probe;
                } else {
                    runs.insert(pred.angle, run(pred.angle)?);
                    orientation.angle = pred.angle;
                    orientation.confidence = Some(pred.confidence);
                    orientation.method = OrientationMethod::Classifier;
                }
            }
        }
        if opts.orientation == OrientationMode::Auto && opts.orientation_recheck && !fully_probed {
            let (conf, chars) = probe_score(&runs[&orientation.angle].rec.raw_results);
            if conf < opts.orientation_recheck_conf && chars >= opts.orientation_recheck_chars {
                for a in CLASS_ANGLES {
                    if let Entry::Vacant(e) = runs.entry(a) {
                        e.insert(run(a)?);
                    }
                }
                let s = scores(&runs);
                orientation.angle = choose_probe_angle(&s);
                orientation.confidence = Some(s[&orientation.angle].0);
                orientation.method = OrientationMethod::Recheck;
                orientation.recheck = true;
            }
        }
        let angle = orientation.angle;
        let pass = runs.remove(&angle).expect("průchod zvoleného úhlu");
        drop(runs);

        let mut preprocessing = Vec::new();
        if angle != 0 {
            preprocessing.push(Preprocessing::Rotation { angle });
        }
        match prepared.contrast {
            Some((low, median)) if median - low > 8.0 => {
                preprocessing.push(Preprocessing::PageContrast { low, median })
            }
            _ if opts.contrast == Contrast::Line && !pass.rec.lines.is_empty() => {
                preprocessing.push(Preprocessing::LineContrast)
            }
            _ => {}
        }
        let mut blocks = pass.blocks;
        if opts.roles {
            self.role_classifier()?.classify(&mut blocks, pass.rotated.as_ref().unwrap_or(&prepared.image))?;
        }
        map_blocks_back(&mut blocks, img.width, img.height, angle);
        Ok(Page {
            width: img.width,
            height: img.height,
            blocks,
            mean_conf: pass.rec.mean_conf,
            img_scale: pass.rec.layout.img_scale,
            orientation,
            preprocessing,
        })
    }

    /// Zpracuje obrázek z crate `image`.
    pub fn process_image(&self, img: &image::DynamicImage) -> Result<Page> {
        self.process(&crate::cv::color::bgr_from_image(img))
    }

    /// Layout, výřezy a rozpoznání řádků (`_layout_pass`, `_recognize_pass` a
    /// `_filter_showthrough`) nad stránkou BGR.
    pub fn recognize(&self, img: &Mat<u8>) -> Result<Recognition> {
        let layout = self.detector.detect(img)?;
        let lines = crop_lines(img, &layout, &self.options);
        let grays: Vec<Mat<u8>> = lines.crops.iter().map(|c| c.gray.clone()).collect();
        let raw_results = if grays.is_empty() { Vec::new() } else { self.recognizer.run_lines_mat(&grays)? };
        let results = if self.options.showthrough && !grays.is_empty() {
            let measure: Vec<&Mat<u8>> =
                lines.inks.iter().zip(&grays).map(|(ink, g)| ink.as_ref().unwrap_or(g)).collect();
            filter_lines(&self.recognizer, &grays, &measure, &raw_results, BACKBONE_STRIDE)?
        } else {
            raw_results.clone()
        };
        let mean_conf = mean_confidence(&results);
        Ok(Recognition { layout, lines, raw_results, results, mean_conf })
    }
}

/// `_assemble_blocks`: řádky s neprázdným textem seskupené po regionech, souřadnice
/// řádků a slov přepočtené z výřezů do stránky.
pub fn assemble_blocks(layout: &Layout, lines: &CroppedLines, results: &[LineResult]) -> Vec<Block> {
    let mut by_region: BTreeMap<usize, Vec<Line>> = BTreeMap::new();
    for (i, r) in results.iter().enumerate() {
        if r.text.trim().is_empty() {
            continue;
        }
        let crop = &lines.crops[i];
        let crop_w = crop.gray.width as i64;
        let m = &crop.m;
        let h = TARGET_H as i64;
        let bbox = bbox_from_quad(0, 0, crop_w, h, m);
        let cw = crop_w as f64;
        let polygon = perspective_transform(&[(0.0, 0.0), (cw, 0.0), (cw, h as f64), (0.0, h as f64)], m);
        let words = r.words.iter().map(|span| word(span, crop_w, m)).collect();
        by_region.entry(lines.regions[i]).or_default().push(Line {
            text: r.text.clone(),
            bbox,
            conf: r.confidence,
            words,
            polygon,
            baseline: lines.baselines[i].clone(),
            role: None,
            upright_bbox: None,
            spaces: Vec::new(),
        });
    }
    let scale = layout.img_scale;
    by_region
        .into_iter()
        .map(|(ri, lines)| {
            let polygon = layout.regions.get(ri).map(|r| &r.polygon).filter(|p| !p.is_empty()).map(|p| {
                p.iter().map(|q| (numpy::py_round(q.x * scale) as i32, numpy::py_round(q.y * scale) as i32)).collect()
            });
            Block { lines, polygon, rotation: None }
        })
        .collect()
}

fn word(span: &WordSpan, crop_w: i64, m: &Matrix3) -> Word {
    let stride = BACKBONE_STRIDE as i64;
    let h = TARGET_H as i64;
    let x1 = span.t_start as i64 * stride;
    let x2 = ((span.t_end as i64 + 1) * stride).min(crop_w);
    let bbox = bbox_from_quad(x1, 0, x2, h, m);
    let n_chars = span.text.chars().count();
    let conf = (!span.char_conf.is_empty() && span.char_conf.len() == n_chars)
        .then(|| numpy::mean_f64(span.char_conf.iter().map(|&c| f64::from(c))));
    let char_conf = if conf.is_some() { span.char_conf.clone() } else { Vec::new() };
    let hyphen = (n_chars > 1
        && span.text.chars().last().is_some_and(|c| HYPHEN_CHARS.contains(c))
        && span.char_ts.len() == n_chars)
        .then(|| {
            let x0 = x1;
            let last = *span.char_ts.last().expect("neprázdné char_ts") as i64;
            let xh = (last * stride).min(crop_w);
            let xh = xh.max(x0 + 1).min((x0 + 1).max(x2 - 1));
            (bbox_from_quad(x0, 0, xh, h, m), bbox_from_quad(xh, 0, (xh + 1).max(x2), h, m))
        });
    Word { text: span.text.clone(), bbox, conf, char_conf, hyphen }
}

/// `_bbox_from_quad`: obdélník výřezu `(x1, y1)–(x2, y2)` převedený do stránky a obalený
/// celočíselným obdélníkem.
fn bbox_from_quad(x1: i64, y1: i64, x2: i64, y2: i64, m: &Matrix3) -> BBox {
    let (x1, y1, x2, y2) = (x1 as f64, y1 as f64, x2 as f64, y2 as f64);
    let pts = perspective_transform(&[(x1, y1), (x2, y1), (x2, y2), (x1, y2)], m);
    let min_x = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_x = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let max_y = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let (x0, y0) = (min_x.floor() as i32, min_y.floor() as i32);
    let (x1, y1) = (max_x.ceil() as i32, max_y.ceil() as i32);
    BBox { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}
