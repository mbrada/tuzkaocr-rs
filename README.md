# tuzka-engine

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
| Orientace stránky, role bloků, detekce jazyka | ⏳ další krok |
| Výstup ALTO / PAGE XML, doménové balíčky | ⏳ |

## Použití

Celá stránka (layout, výřezy řádků, rozpoznání, potlačení prosvítání):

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
`height_scale` a další volby jsou v `options_mut()`, vlákna v `for_domain_with`.

`cv::color::read_bgr` načte PNG, JPEG nebo TIFF a otočí ho podle EXIF jako `cv2.imdecode`.
PNG a TIFF (i 16bitové) dává bitově stejně jako OpenCV. JPEG dekóduje crate `image` jinak než
libjpeg-turbo v OpenCV (pixely se liší nejvýš o 1), takže se text může lišit v ojedinělých
znacích. Kdo potřebuje přesnou shodu i u JPEG, může dekódovat sám a předat `Mat` v pořadí BGR.

Orientaci stránky (upstream `orientation=auto`) a role bloků port zatím nemá; upstream je má
ve výchozím nastavení vypnuté.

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

Bez modelů se testy shody přeskočí (s `TUZKA_REQUIRE_MODELS=1` selžou). Jiný adresář modelů:
`TUZKA_MODELS_DIR`, jiné referenční výstupy rozpoznávání: `TUZKA_RECOGNIZER_FIXTURES`.
Test primitiv (`cv_parity`) modely nepotřebuje.

### Referenční data

- `tests/fixtures/pages/` obsahuje syntetické stránky vygenerované skriptem `tools/make_pages.py`
  (deterministické, licenčně čisté): jeden a dva sloupce textu, novinovou stránku s titulkem,
  linkami a třemi sloupci, dvojstranu se hřbetem, stránku s prosvítajícím zrcadlovým textem
  z rubu a vybledlou stránku se světlým inkoustem.
- `tests/fixtures/recognizer/<doména>/<stránka>/` obsahuje výřezy řádků z upstream pipeline
  a očekávané výstupy rozpoznávání (`tools/gen_fixtures.py`).
- `tests/fixtures/layout/<doména>/<stránka>.json` obsahuje regiony a řádky z upstream
  detektoru a stopu mezikroků (`tools/gen_layout_fixtures.py`, s `--dump DIR` uloží i mapy
  detektoru pro ladění).
- `tests/fixtures/pipeline/<doména nebo varianta>/<stránka>.json` obsahuje výřezy řádků
  (rozměr, CRC32, matice), přečtení před a po potlačení prosvítání, bloky se slovy a text
  z upstream `PageProcessor` (`tools/gen_pipeline_fixtures.py`). Varianty `print-contrast-*`
  pokrývají úpravy kontrastu.
- `tests/fixtures/cv/` obsahuje vstupy a výstupy `cv2`/numpy pro test primitiv
  (`tools/gen_cv_fixtures.py`).

```bash
UPSTREAM="tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)"
for script in gen_fixtures gen_layout_fixtures gen_pipeline_fixtures gen_cv_fixtures; do
    uv run --no-project --python 3.12 --with "$UPSTREAM" python tools/$script.py
done
```

Při přechodu na novější upstream stačí změnit `tools/upstream.txt`, přegenerovat reference
a pustit testy.
