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
| Detekce layoutu (`layout/detector.py`, `postprocess.py`, `reading_order.py`, `large_text.py`, `textsize.py`) | ⏳ další krok |
| Výřezy řádků, pipeline stránky (`pipeline.py`), kontrast, prosvítání (`showthrough.py`) | ⏳ |
| Orientace stránky, role bloků, detekce jazyka | ⏳ |
| Výstup ALTO / PAGE XML / text, doménové balíčky | ⏳ |

## Použití

```rust
use tuzka_engine::{Recognizer, RecognizerOptions};

let rec = Recognizer::from_files("models/rec-E-v7.onnx", "models/vocab.json", &RecognizerOptions::default())?;
let crop = image::open("line.png")?.into_luma8(); // výřez řádku, výška 40 px
let line = rec.run_line(&crop)?;
println!("{} ({:.3})", line.text, line.confidence);
```

U page-style modelu (`rec-I-v2`, doména rukopis) předávejte do `run_lines` všechny řádky
stránky najednou, protože styl se průměruje přes celou stránku.

Příklad z příkazové řádky:

```bash
cargo run --release --example recognize -- --model models/rec-E-v7.onnx --vocab models/vocab.json \
    tests/fixtures/recognizer/print/synth-garamond-1col/*.png
```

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
cargo test --release                       # unit testy + tolerantní test shody (CER, argmax)

# přísný test shody: stejná knihovna ONNX Runtime jako při generování referencí
ORT_DYLIB_PATH=/cesta/k/venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.25.1 \
    cargo test --release --no-default-features --features load-dynamic
```

Bez modelů se test shody přeskočí (s `TUZKA_REQUIRE_MODELS=1` selže). Jiný adresář modelů:
`TUZKA_MODELS_DIR`, jiné referenční výstupy: `TUZKA_RECOGNIZER_FIXTURES`.

### Referenční data

- `tests/fixtures/pages/` obsahuje syntetické stránky vygenerované skriptem `tools/make_pages.py`
  (deterministické, licenčně čisté).
- `tests/fixtures/recognizer/<doména>/<stránka>/` obsahuje výřezy řádků z upstream pipeline
  a očekávané výstupy, které vyrábí `tools/gen_fixtures.py`:

```bash
uv run --no-project --python 3.12 \
    --with "tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)" \
    python tools/gen_fixtures.py
```

Při přechodu na novější upstream stačí změnit `tools/upstream.txt`, přegenerovat reference
a pustit testy.
