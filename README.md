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
| Výřezy řádků, pipeline stránky (`pipeline.py`), kontrast, prosvítání (`showthrough.py`) | ⏳ další krok |
| Orientace stránky, role bloků, detekce jazyka | ⏳ |
| Výstup ALTO / PAGE XML / text, doménové balíčky | ⏳ |

## Použití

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
# layout jako JSON v pixelech obrázku, s náhledem
cargo run --release --example layout -- --model models/dec-B-v2.onnx --overlay nahled.png \
    tests/fixtures/pages/synth-news-3col.png

# rozpoznání výřezů řádků
cargo run --release --example recognize -- --model models/rec-E-v7.onnx --vocab models/vocab.json \
    tests/fixtures/recognizer/print/synth-garamond-1col/*.png
```

### Proč vlastní náhrady OpenCV a numpy

Postprocessing upstreamu stojí na OpenCV (`resize`, morfologie, komponenty, konvexní
obal, kreslení čar), numpy a scipy. Aby port dával stejné řádky, je potřeba kopírovat
i jejich numerické detaily: pevnou řádovou čárku a SIMD zaokrouhlování v `cv2.resize`,
pořadí štítků algoritmu Spaghetti v `connectedComponents`, vlastní `exp`/`sin`/`cos`
numpy pro float32 (liší se od `libm` o 1–2 ulp), párové sčítání numpy a podobně.
Moduly `cv` a `numpy` to dělají bez závislosti na OpenCV a každé primitivum je
ověřené proti `cv2` 4.10 a numpy 2.5 (`tests/cv_parity.rs`).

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
krocích, u layoutu všechny souřadnice, výšky, obrysy, obaly a pořadí regionů. Tolerantní
test (výchozí build) chce u layoutu aspoň 95 % řádků na stejném místě (±2 px map) ve
stejném pořadí; na referenčních stránkách s ORT 1.31 od pyke sedí 100 % řádků i pořadí,
liší se jen výšky řádků v řádu 1e-6.

Bez modelů se testy shody přeskočí (s `TUZKA_REQUIRE_MODELS=1` selžou). Jiný adresář modelů:
`TUZKA_MODELS_DIR`, jiné referenční výstupy rozpoznávání: `TUZKA_RECOGNIZER_FIXTURES`.
Test primitiv (`cv_parity`) modely nepotřebuje.

### Referenční data

- `tests/fixtures/pages/` obsahuje syntetické stránky vygenerované skriptem `tools/make_pages.py`
  (deterministické, licenčně čisté): jeden a dva sloupce textu, novinovou stránku s titulkem,
  linkami a třemi sloupci a dvojstranu se hřbetem.
- `tests/fixtures/recognizer/<doména>/<stránka>/` obsahuje výřezy řádků z upstream pipeline
  a očekávané výstupy rozpoznávání (`tools/gen_fixtures.py`).
- `tests/fixtures/layout/<doména>/<stránka>.json` obsahuje regiony a řádky z upstream
  detektoru a stopu mezikroků (`tools/gen_layout_fixtures.py`, s `--dump DIR` uloží i mapy
  detektoru pro ladění).
- `tests/fixtures/cv/` obsahuje vstupy a výstupy `cv2`/numpy pro test primitiv
  (`tools/gen_cv_fixtures.py`).

```bash
UPSTREAM="tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)"
for script in gen_fixtures gen_layout_fixtures gen_cv_fixtures; do
    uv run --no-project --python 3.12 --with "$UPSTREAM" python tools/$script.py
done
```

Při přechodu na novější upstream stačí změnit `tools/upstream.txt`, přegenerovat reference
a pustit testy.
