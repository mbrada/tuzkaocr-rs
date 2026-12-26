# tuzka-engine

[![CI](https://github.com/mbrada/tuzkaocr-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/mbrada/tuzkaocr-rs/actions/workflows/ci.yml)

Rust port enginu [TuzkaOCR](https://github.com/moravianlibrary/TuzkaOCR) (Moravská zemská knihovna
v Brně) jako knihovna pro nativní aplikace na Linuxu a Windows. Inference běží přes
[`ort`](https://ort.pyke.io/) (ONNX Runtime), stejný runtime jako v Python verzi.

Port sleduje upstream na revizi uvedené v [`tools/upstream.txt`](tools/upstream.txt)
(TuzkaOCR 1.11.1).

## Stav

| Část upstreamu | Stav |
|---|---|
| Rozpoznávání řádků (`ocr/recognizer.py`): plain i page-style modely, greedy CTC, slova a confidence | ✅ hotovo, ověřeno proti Pythonu |
| Detekce layoutu (`layout/detector.py`, `postprocess.py`, `reading_order.py`, `large_text.py`, `textsize.py`): řádky, regiony, linky, velký text, dvojstrany, pořadí čtení | ✅ hotovo, se stejným ONNX Runtime bitově shodné s Pythonem |
| Pipeline stránky (`pipeline.py`): narovnané výřezy řádků, velký text, kontrast (`off`/`on`/`auto`/`line`), potlačení prosvítání (`showthrough.py`), bloky, řádky a slova se souřadnicemi a jistotou, prostý text | ✅ hotovo, se stejným ONNX Runtime bitově shodné s Pythonem |
| Orientace stránky (`orientation.py`, zkušební rozpoznání a dodatečná kontrola v `pipeline.py`), role řádků (`layout/role.py`), detekce jazyka (`lang.py`) | ✅ hotovo, se stejným ONNX Runtime bitově shodné s Pythonem |
| Výstup ALTO 4.4 (profily NDK a základní, `alto.py`) a PAGE XML (`pagexml.py`), rozlišení z obrázku (`images.py`) | ✅ hotovo, XML znak po znaku shodné s Pythonem |
| Doménové balíčky (`domains.py`): `domain.json` ve složce i `.tpack`, kontrola manifestu a SHA-256, registr balíčků a výchozí doména | ✅ hotovo, kontrola i zpracování s balíčkem shodné s Pythonem |

## Použití

Celá stránka (orientace, layout, výřezy řádků, rozpoznání, potlačení prosvítání, role):

```rust
use tuzka_engine::{Domain, PageProcessor, cv};

let engine = PageProcessor::for_domain("models", Domain::Print)?;
let page = engine.process(&cv::color::read_bgr("stranka.png")?)?;
print!("{}", page.text());
for block in &page.blocks {
    for line in &block.lines {
        println!("{:?} {:.3} {}", line.bbox, line.conf, line.text);
        for word in &line.words {
            println!("  {:?} {}", word.bbox, word.text);
        }
    }
}
```

Souřadnice ve výsledku jsou v pixelech vstupního obrázku. Řádek má obdélník, čtyřúhelník
výřezu, účaří a jistotu, slovo obdélník, jistotu (i po znacích) a u slov končících
spojovníkem zvlášť obdélník kmene a spojovníku. `Page` i jeho části jdou serializovat přes
serde. `PageProcessor::for_domain` načte modely domény z adresáře (`dec-B-*.onnx`,
`rec-*.onnx`, `vocab.json`) a nastaví vše jako upstream. Kontrast, potlačení prosvítání,
`height_scale` a další volby jsou v `options_mut()`, pořadí čtení, velký text a zmenšení
stránky pro layout v `layout_options_mut()`, vlákna v `for_domain_with`. Volby jdou měnit mezi
stránkami bez nového načtení modelů.

`cv::color::read_bgr` načte PNG, JPEG nebo TIFF a otočí ho podle EXIF jako `cv2.imdecode`.
PNG a TIFF (i 16bitové) dává bitově stejně jako OpenCV. JPEG dekóduje crate `image` jinak než
libjpeg-turbo v OpenCV (pixely se liší nejvýš o 1), takže se text může lišit v ojedinělých
znacích. Kdo potřebuje přesnou shodu i u JPEG, může dekódovat sám a předat `Mat` v pořadí BGR.

Orientace, role a výstup ALTO / PAGE XML:

```rust
use tuzka_engine::{AltoProfile, Domain, OrientationMode, PageProcessor, XmlOptions, cv};

let mut engine = PageProcessor::for_domain("models", Domain::Print)?;
engine.options_mut().orientation = OrientationMode::Auto; // orient-A.onnx + zkušební rozpoznání
engine.options_mut().roles = true;                        // role-H5.onnx
let page = engine.process(&cv::color::read_bgr("strana_0012.tif")?)?;
println!("otočeno o {}° ({:?})", page.orientation.angle, page.orientation.method);

let opts = XmlOptions::for_file("strana_0012.tif"); // název, DPI z obrázku, PHYSICAL_IMG_NR 12
std::fs::write("strana_0012.alto.xml", engine.alto(&page, &opts)?)?;
std::fs::write("strana_0012.page.xml", engine.page_xml(&page, &opts)?)?;
let basic = XmlOptions { profile: AltoProfile::Basic, ..opts };
std::fs::write("strana_0012.basic.xml", engine.alto(&page, &basic)?)?;
```

Volby odpovídají proměnným `TUZKAOCR_*` upstreamu a mají stejné výchozí hodnoty: orientace
a role jsou vypnuté, `orientation_threshold` 0,9, zkušební rozpoznání zapnuté, dodatečná
kontrola vypnutá. Modely orientace, rolí a jazyka (`orient-A.onnx`, `role-H5.onnx`,
`lang-A-v1.npz`) se načtou z adresáře modelů až při prvním použití; jdou předat i hotové
(`set_orientation_classifier` atd.). U otočené stránky jsou souřadnice ve výsledku
v původním obrázku, obdélník řádku ve vzpřímené stránce je v `Line::upright_bbox` a bloky
mají `rotation` (ALTO `ROTATION`).

`engine.alto` a `engine.page_xml` doplní názvy modelů a jazyk: bez `XmlOptions::language` ho
určí detektor jazyka z textu stránky (čeština, slovenština, němčina, angličtina, polština,
latina; u krátkých textů a jiných jazyků nic). Čistě převod bez modelů dělají
`output::alto::build_alto` a `output::pagexml::build_page_xml`. Profil NDK obsahuje styly
písma (s rozlišením z obrázku nebo `XmlOptions::dpi`), jistoty slov a znaků, dělení slov
na konci řádku (`HYP`, `SUBS_CONTENT`), okraje stránky s živým záhlavím a zápatím podle rolí
a záznam o předzpracování.

Výstup uvádí, že ho vytvořil Rust port: ALTO má `softwareName` „TuzkaOCR (Rust port
tuzka-engine 0.1.0)“ (v základním profilu `applicationDescription`), PAGE XML `Creator`
„TuzkaOCR 1.11.1 (Rust port tuzka-engine 0.1.0)“. Jako `softwareVersion` zůstává verze
upstreamu, se kterou jsou výsledky shodné (s balíčkem `1.11.1+<balíček>.<verze>`). S
`engine.software_mut().port = None` je výstup znak po znaku stejný jako z Pythonu.

Upstream při zpracování souboru dává klasifikátoru orientace obrázek načtený rovnou
v šedi (`cv2.IMREAD_GRAYSCALE`), port převádí načtenou stránku (`cvtColor`). U barevných
JPEG a PNG se tak vstup klasifikátoru může nepatrně lišit; u šedotónových obrázků je stejný.

### Doménové balíčky

Balíček (`.tpack` nebo složka s `domain.json`) přináší vlastní rozpoznávací model se
slovníkem, volitelně model layoutu a nastavení, a vychází z vestavěné domény (formát
popisuje [dokumentace upstreamu](https://github.com/moravianlibrary/TuzkaOCR/blob/main/docs/custom-domains.md)):

```rust
use tuzka_engine::{PageProcessor, RecognizerOptions};
use tuzka_engine::domains::{DomainPack, DomainRegistry};

// jeden balíček přímo
let pack = DomainPack::open("sk-theses.tpack")?;
let engine = PageProcessor::for_pack("models", &pack, &RecognizerOptions::default())?;

// nebo všechny balíčky z adresáře domén a výběr podle názvu jako v upstreamu
let registry = DomainRegistry::from_env()?; // TUZKAOCR_DOMAINS_DIR, ~/.local/share/tuzkaocr/domains
let engine = PageProcessor::for_domain_ref("models", registry.resolve(Some("sk-theses"))?, &RecognizerOptions::default())?;
```

Kontrola je stejná jako v upstreamu: formát, název, verze, požadovaná verze TuzkaOCR
(`requires_tuzkaocr` se porovnává s 1.11.1), bezpečné názvy souborů, typy a rozsahy
nastavení, SHA-256 všech souborů včetně modelu stylu u page-style rozpoznávačů. `.tpack` se
rozbalí do mezipaměti (`TUZKAOCR_PACK_CACHE`, jinak `<temp>/tuzkaocr-packs`) jen jednou;
archiv s podadresáři, symbolickými odkazy, nebezpečnými názvy, více než 128 soubory nebo
přes 500 MB se odmítne. Registr přeskočí vadné balíčky, ale chybu vrátí u vadného výchozího
balíčku, duplicitních názvů a více výchozích balíčků; `DomainRegistry::check` je
obdoba `--check-domains`. Na rozdíl od upstreamu registr při načtení nezkouší otevřít modely
výchozího balíčku; vadný model se ohlásí až při vytvoření `PageProcessor`. Archivy umí port
rozbalit metodami stored a deflate (tak je vytváří Python i běžné nástroje).

Detekce layoutu (souřadnice jsou v pixelech map detektoru, do původního obrázku se
převádějí násobením `layout.img_scale`):

```rust
use tuzka_engine::{Domain, LayoutDetector, cv};

let page = image::open("stranka.png")?;
let detector = LayoutDetector::from_file("models/dec-B-v2.onnx", &Domain::Print.layout_options())?;
let layout = detector.detect(&cv::color::bgr_from_image(&page))?;
for region in &layout.regions {
    for line in &region.lines {
        println!("{:?}", line.baseline);
    }
}
```

`Domain::layout_options()` nastaví totéž co upstream pro danou doménu: tisk adaptivně
zmenšuje stránku podle odhadnuté výšky textu, hledá velký text (titulky) a řadí po
sloupcích s ohledem na linky; krámárky a rukopis používají pevné zmenšení a jednoduché
pořadí, rukopis navíc řadí řádky uvnitř regionu po sloupcích.

Rozpoznání řádků:

```rust
use tuzka_engine::{Recognizer, RecognizerOptions};

let rec = Recognizer::from_files("models/rec-E-v7.onnx", "models/vocab.json", &RecognizerOptions::default())?;
let crop = image::open("line.png")?.into_luma8(); // výřez řádku, výška 40 px
let line = rec.run_line(&crop)?;
println!("{} ({:.3})", line.text, line.confidence);
```

U page-style modelu (`rec-I-v2`, doména rukopis) předávejte do `run_lines` všechny řádky
stránky najednou, protože styl se průměruje přes celou stránku.

Příklady z příkazové řádky:

```bash
# OCR stránky: prostý text, s --json bloky, řádky a slova
cargo run --release --example ocr -- --models models --domain print tests/fixtures/pages/synth-news-3col.png

# ALTO (NDK) s orientací a rolemi do adresáře vystup/ (strana_0012.alto.xml …)
cargo run --release --example ocr -- --orientation --roles --format alto --out vystup skeny/*.tif

# s doménovým balíčkem ze souboru, nebo nainstalovaným (seznam: --list-domains)
cargo run --release --example ocr -- --pack sk-theses.tpack --format alto stranka.png
cargo run --release --example ocr -- --domain sk-theses --format page stranka.png

# layout jako JSON v pixelech obrázku, s náhledem
cargo run --release --example layout -- --model models/dec-B-v2.onnx --overlay nahled.png \
    tests/fixtures/pages/synth-news-3col.png

# rozpoznání výřezů řádků
cargo run --release --example recognize -- --model models/rec-E-v7.onnx --vocab models/vocab.json \
    tests/fixtures/recognizer/print/synth-garamond-1col/*.png
```

### Proč vlastní náhrady OpenCV a numpy

Postprocessing upstreamu stojí na OpenCV (`resize`, morfologie, komponenty, konvexní
obal, kreslení čar, `fitLine`, `warpPerspective`), numpy a scipy. Aby port dával stejné řádky, je potřeba kopírovat
i jejich numerické detaily: pevnou řádovou čárku a SIMD zaokrouhlování v `cv2.resize`,
pořadí štítků algoritmu Spaghetti v `connectedComponents`, tabulky vah a dělení na bloky
ve `warpPerspective`, FMA v `perspectiveTransform` (OpenCV ji volá z kódu pro AVX2),
vlastní `exp`/`sin`/`cos` numpy pro float32 (liší se od `libm` o 1–2 ulp), párové sčítání
numpy a podobně.
Moduly `cv` a `numpy` to dělají bez závislosti na OpenCV a každé primitivum je
ověřené proti `cv2` 4.10 a numpy 2.5 (`tests/cv_parity.rs`).

Podobně výstup a role závisí na Pythonu samotném: `str.isalpha()`, `isdigit()`, `isupper()`,
`casefold()` a třídy znaků `re` stojí na jiných vlastnostech Unicode než metody `char`
v Rustu, `sum()` od Pythonu 3.12 sčítá kompenzovaně a XML se serializuje přes
`xml.etree.ElementTree`. Modul `py` proto používá tabulky vygenerované z Pythonu 3.12
(`tools/gen_unicode_tables.py`) a XML se skládá vlastním malým stromem se stejným
odsazováním a escapováním.

Bitová shoda je ověřená na Linuxu x86_64 s AVX2. Upstream sám počítá na jiném CPU nebo
s OpenCV přeloženým jiným překladačem (Windows) některé mezivýsledky jinak (FMA,
`sinf`/`cosf` systémové knihovny), takže tam se obdélník slova může v ojedinělých
případech lišit o pixel.

## Modely a licence

Kód je pod Apache 2.0 (viz `LICENSE`, `NOTICE`), stejně jako upstream. **Modely TuzkaOCR jsou
pod CC BY-NC-SA 4.0, smí se tedy používat jen nekomerčně**, a proto nejsou v repozitáři:

```bash
tools/fetch_models.sh              # stáhne modely z připnutého upstream commitu a ověří SHA-256
tools/fetch_models.sh --from DIR   # nebo je zkopíruje z lokálního checkoutu TuzkaOCR
```

Aplikace, která modely přibalí, je dál šíří. Pro komerční nasazení je potřeba dohoda s MZK
(kontakty v [README upstreamu](https://github.com/moravianlibrary/TuzkaOCR#contact)).

## ONNX Runtime: dvě varianty buildu

| Feature | Co dělá | Kdy |
|---|---|---|
| `download-binaries` (výchozí) | při buildu stáhne a přilinkuje ONNX Runtime 1.31 sestavený od pyke | pohodlný vývoj, jedna binárka |
| `load-dynamic` | načte `libonnxruntime.so` / `onnxruntime.dll` za běhu z `ORT_DYLIB_PATH` | distribuce s oficiálním buildem Microsoftu, bitová shoda s Pythonem |

Na verzi a sestavení runtime záleží víc, než by se čekalo. Modely jsou kvantované
(`rec-E` staticky, `rec-I` dynamicky) a různé buildy ONNX Runtime je počítají nepatrně jinak:

- se **stejnou knihovnou jako Python** (`load-dynamic` + `libonnxruntime.so.1.25.1` z wheelu
  `onnxruntime==1.25.1`) sedí na všech referenčních řádcích text, slova, argmax ve všech
  64 136 časových krocích a pravděpodobnosti na 10⁻⁶;
- s výchozím **pyke buildem 1.31** sedí text na 100 % řádků, ale confidence se liší až o 0,05
  (`rec-E`) a u rukopisného `rec-I-v2` se hranice slov posunou na 9 z 23 řádků.

`rec-I-v2` je citlivý i v Pythonu samotném: už přepnutí úrovně grafových optimalizací změní
argmax ve 21 krocích.

## Testy

```bash
cargo test --release                       # unit testy, primitiva, tolerantní testy shody

# přísný test shody: stejná knihovna ONNX Runtime jako při generování referencí
ORT_DYLIB_PATH=/cesta/k/venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.25.1 \
    cargo test --release --no-default-features --features load-dynamic
```

Přísný test vyžaduje přesnou shodu: u rozpoznávání text, slova a argmax ve všech časových
krocích, u layoutu všechny souřadnice, výšky, obrysy, obaly a pořadí regionů, u celé
stránky všechny bloky, řádky, slova, obdélníky, jistoty a text. Tolerantní test (výchozí
build) chce u layoutu aspoň 95 % řádků na stejném místě (±2 px map) ve stejném pořadí a
u celé stránky chybovost textu do 1 %; na referenčních stránkách s ORT 1.31 od pyke sedí
100 % řádků i pořadí a text je shodný, liší se jen výšky řádků v řádu 1e-6 a jistoty.

Výřezy řádků a sestavení bloků se testují i bez ONNX Runtime (z referenčního layoutu a
přečtení), takže `cargo test` hlídá bitovou shodu této části s jakýmkoli buildem.

Výstupy milníku 4 (`tests/output_parity.rs`) se testují stejně: ALTO (oba profily) a PAGE
XML všech referenčních stránek, výstupy s rolemi, ručně sestavené okrajové případy (dělení
slov, okraje stránky, ořez, zakázané znaky, styly, prázdná stránka), vstupy klasifikátorů
rolí a orientace, převod souřadnic otočené stránky, detekce jazyka a rozlišení z hlaviček
obrázků vždy bitově přesně bez ONNX Runtime. S modely se ověřují logity rolí a orientace
a celé zpracování otočených stránek (zkušební rozpoznání, plné zkoušení úhlů, dodatečná
kontrola, kontrast, role) včetně ALTO a PAGE XML; v přísném režimu přesně, ve výchozím
buildu musí sedět úhel, metoda, role a text.

Doménové balíčky (`tests/pack_parity.rs`) se ověřují na 77 případech manifestu (správné
i vadné složky a archivy) a 6 adresářích s více balíčky proti upstream `_read_manifest`
a `DomainRegistry`, bez modelů. S modely se sestaví dva balíčky ze skutečných modelů (tisk
s vlastním nastavením, rukopis s page-style modelem a vlastním layoutem) a porovná se
nastavení podle `build_domain_config`, text a v přísném režimu přesně ALTO a PAGE XML.

Bez modelů se testy shody přeskočí (s `TUZKA_REQUIRE_MODELS=1` selžou). Jiný adresář modelů:
`TUZKA_MODELS_DIR`, jiné referenční výstupy rozpoznávání: `TUZKA_RECOGNIZER_FIXTURES`.
Test primitiv (`cv_parity`) modely nepotřebuje.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) při každém pushi a pull requestu
spouští:
- `cargo fmt --check`, clippy pro obě varianty buildu a rustdoc, vše bez varování;
- výchozí testy na Linuxu i Windows s modely staženými přes `tools/fetch_models.sh`
  (uložené v cache);
- přísný test shody: na runneru nejdřív vygeneruje reference upstreamovým TuzkaOCR
  (verze z `tools/requirements-fixtures.txt`) a pak port porovná s ONNX Runtime 1.25.1
  z Python wheelu. Na procesoru stejné třídy, jako je ten, na kterém vznikly commitnuté
  reference, navíc ověří, že se z generátorů vytvoří znovu bajt po bajtu;
- překlad s nejnižší podporovanou verzí Rustu (`rust-version`).

**Reference závisí na procesoru.** Commitnuté reference vznikly na x86-64 s AVX2, bez
AVX-512 a VNNI. Na procesorech s AVX-512 nebo VNNI vybírá ONNX Runtime jiná jádra, i pro
int8 operace kvantovaných modelů. Stejné výřezy pak dají v Pythonu i v portu jiný text,
na referenčních stránkách s chybovostí až v jednotkách procent (u stránky s prosvítáním
bez potlačení i víc). Tolerantní testy proto na takovém procesoru porovnají text jen hrubě
(do 50 %) a dál přesně kontrolují strukturu: polohy řádků z layoutu, úhly a metody
orientace, počty řádků, předzpracování a nastavení balíčků. Přísný test na takovém stroji
vyžaduje reference vygenerované na něm (postup níže). Detekci přebije
`TUZKA_REFERENCE_CPU=1` nebo `0`.

### Referenční data

- `tests/fixtures/pages/` obsahuje syntetické stránky vygenerované skriptem `tools/make_pages.py`
  (deterministické, licenčně čisté): jeden a dva sloupce textu, novinovou stránku s titulkem,
  linkami a třemi sloupci, dvojstranu se hřbetem, stránku s prosvítajícím zrcadlovým textem
  z rubu, vybledlou stránku se světlým inkoustem a stránku s textem zarovnaným do bloku,
  dělením slov, slokou na střed, podpisem vpravo, živým záhlavím a číslem stránky.
- `tests/fixtures/recognizer/<doména>/<stránka>/` obsahuje výřezy řádků z upstream pipeline
  a očekávané výstupy rozpoznávání (`tools/gen_fixtures.py`).
- `tests/fixtures/layout/<doména>/<stránka>.json` obsahuje regiony a řádky z upstream
  detektoru a stopu mezikroků (`tools/gen_layout_fixtures.py`, s `--dump DIR` uloží i mapy
  detektoru pro ladění).
- `tests/fixtures/pipeline/<doména nebo varianta>/<stránka>.json` obsahuje výřezy řádků
  (rozměr, CRC32, matice), přečtení před a po potlačení prosvítání, bloky se slovy a text
  z upstream `PageProcessor` (`tools/gen_pipeline_fixtures.py`). Varianty `print-contrast-*`
  pokrývají úpravy kontrastu.
- `tests/fixtures/output/<doména nebo varianta>/<stránka>.json` obsahuje otisky (CRC32,
  délka) ALTO a PAGE XML z upstream `PageProcessor.process`, jazyk, vstupy a logity
  klasifikátoru rolí po řádcích a otisky výstupů s rolemi; `output/synthetic.json` ručně
  sestavené okrajové případy, `orientation/` otočené stránky a `lang/` a `dpi/` vzorky pro
  detekci jazyka a čtení rozlišení (`tools/gen_output_fixtures.py`, s `--dump DIR` uloží
  i samotná XML). Čas vytvoření je ve výstupech pevný.
- `tests/fixtures/packs/` obsahuje případy doménových balíčků s výsledky upstreamu
  (`manifest.json`, `registry.json`, malé `.tpack`) a balíčky ze skutečných modelů
  s otisky výstupů (`pages.json`); `tools/gen_pack_fixtures.py`.
- `tests/fixtures/cv/` obsahuje vstupy a výstupy `cv2`/numpy pro test primitiv
  (`tools/gen_cv_fixtures.py`).

```bash
UPSTREAM="tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)"
for script in gen_fixtures gen_layout_fixtures gen_pipeline_fixtures gen_output_fixtures gen_pack_fixtures gen_cv_fixtures; do
    uv run --no-project --python 3.12 --with-requirements tools/requirements-fixtures.txt \
        --with "$UPSTREAM" python tools/$script.py
done
```

Při přechodu na novější upstream stačí změnit `tools/upstream.txt`, přegenerovat reference
a pustit testy.
