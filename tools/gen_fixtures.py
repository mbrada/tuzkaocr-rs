"""Vygeneruje referenční data pro testy shody Rust portu s upstream TuzkaOCR (Python).

Pro každou vestavěnou doménu a každou stránku z tests/fixtures/pages pustí upstream
detekci layoutu a rozpoznávání řádků a uloží:

  tests/fixtures/recognizer/<doména>/<stránka>/NNN.png   výřez řádku (40 px, šedotónový)
  tests/fixtures/recognizer/<doména>/<stránka>/expected.json
      text, slova s časovými indexy a confidence, a pro každý časový krok
      argmax a maximum softmaxu (pmax) – na tom se měří numerická shoda inference.

Upstream je připnutý na commit v tools/upstream.txt:

    uv run --no-project --python 3.12 \
        --with "tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)" \
        python tools/gen_fixtures.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import tuzkaocr
import tuzkaocr.ocr.recognizer as rec_mod
from tuzkaocr.config import Config
from tuzkaocr.domains import build_domain_config, builtin_domains
from tuzkaocr.images import decode_image_path
from tuzkaocr.pipeline import PageProcessor

# Výřezy se liší podle domény (jiný layout model a okraje), takže každá stránka navíc
# přidává ~100 PNG. Tisk testujeme na textových stránkách, ostatní domény na jedné;
# novinová stránka a dvojstrana slouží jen testům layoutu.
DOMAIN_PAGES = {
    "print": ("synth-dejavu-2col", "synth-garamond-1col"),
    "kramarky": ("synth-garamond-1col",),
    "handwritten": ("synth-garamond-1col",),
}

_captured: list[dict] = []
_original_greedy_ctc = rec_mod._greedy_ctc


def _capturing_greedy_ctc(logits: np.ndarray, chars):
    m = logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits - m)
    probs /= probs.sum(axis=-1, keepdims=True)
    _captured.append({
        "argmax": logits.argmax(axis=-1).astype(int).tolist(),
        "pmax": [round(float(p), 6) for p in probs.max(axis=-1)],
    })
    return _original_greedy_ctc(logits, chars)


rec_mod._greedy_ctc = _capturing_greedy_ctc


def _wrap_style_session(recognizer) -> list[np.ndarray] | None:
    session = getattr(recognizer, "style_session", None)
    if session is None:
        return None
    outputs: list[np.ndarray] = []
    original_run = session.run

    def run(output_names, feeds, *args, **kwargs):
        result = original_run(output_names, feeds, *args, **kwargs)
        outputs.append(np.array(result[0], copy=True))
        return result

    session.run = run
    return outputs


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=Path, default=root / "tests/fixtures/pages")
    parser.add_argument("--out", type=Path, default=root / "tests/fixtures/recognizer")
    args = parser.parse_args()

    base = Config(orientation="off", contrast="off", showthrough=False,
                  role_classifier=False, line_workers=1, ocr_threads=4, device="cpu")
    pages = sorted(args.pages.glob("*.png"))
    for domain_name, only in DOMAIN_PAGES.items():
        cfg = build_domain_config(base, builtin_domains(base)[domain_name])
        proc = PageProcessor(cfg)
        style_outputs = _wrap_style_session(proc.recognizer)
        for page_path in pages:
            if only is not None and page_path.stem not in only:
                continue
            _captured.clear()
            if style_outputs is not None:
                style_outputs.clear()
            img = decode_image_path(page_path)
            lp = proc._layout_pass(img)
            chosen = proc._recognize_pass(img, cfg.height_scale, lp)
            crops = [d.gray for d in chosen["line_data"]]
            results = chosen["results"]
            assert len(_captured) == len(results) == len(crops), "zachycení logitů nesedí"

            page_style = None
            if style_outputs and len(crops) >= 2:
                order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
                page_style = np.concatenate([style_outputs[i] for i in order], axis=0).mean(axis=0)
                page_style = [round(float(v), 6) for v in page_style]

            out_dir = args.out / domain_name / page_path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            for old in out_dir.glob("*.png"):
                old.unlink()
            lines = []
            for index, (crop, result, cap) in enumerate(zip(crops, results, _captured)):
                name = f"{index:03d}.png"
                cv2.imwrite(str(out_dir / name), crop)
                lines.append({
                    "image": name,
                    "width": int(crop.shape[1]),
                    "text": result.text,
                    "confidence": round(float(result.confidence), 6),
                    "words": [{
                        "text": w.text,
                        "t_start": int(w.t_start),
                        "t_end": int(w.t_end),
                        "char_ts": [int(t) for t in w.char_ts],
                        "char_conf": [round(float(c), 6) for c in w.char_conf],
                    } for w in result.words],
                    **cap,
                })
            expected = {
                "upstream_version": tuzkaocr.__version__,
                "domain": domain_name,
                "ocr_model": Path(cfg.ocr_model).name,
                "vocab": Path(cfg.vocab).name,
                "max_width": cfg.max_width,
                "page": page_path.name,
                "page_style": page_style,
                "lines": lines,
            }
            (out_dir / "expected.json").write_text(
                json.dumps(expected, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            print(f"{domain_name}/{page_path.stem}: {len(lines)} řádků")


if __name__ == "__main__":
    main()
