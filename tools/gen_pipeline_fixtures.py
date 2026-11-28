"""Vygeneruje referenční výstupy pipeline stránky pro testy shody Rust portu s upstreamem.

Pro každou vestavěnou doménu a každou stránku z tests/fixtures/pages pustí upstream
`PageProcessor` (orientace a role vypnuté, ostatní nastavení podle domény) a uloží

  tests/fixtures/pipeline/<doména>/<stránka>.json
      výřezy řádků (rozměr, CRC32 pixelů, matice do stránky, region),
      přečtení řádků před potlačením prosvítání a změny po něm,
      výsledné bloky (řádky, slova jako [text, x, y, šířka, výška, jistota, dělení],
      obdélníky, jistoty) a prostý text.

Layout, ze kterého se vyřezávalo, se kontroluje proti tests/fixtures/layout (musí sedět).
Varianty s jiným nastavením (VARIANTS, např. kontrast) jdou do
tests/fixtures/pipeline/<varianta>/ a layout mají uložený přímo ve fixture.
S `--dump DIR` se výřezy uloží i jako PNG (ladění, do repozitáře nepatří).

    uv run --no-project --python 3.12 \\
        --with "tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)" \\
        python tools/gen_pipeline_fixtures.py
"""
from __future__ import annotations

import argparse
import copy
import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

import tuzkaocr
from tuzkaocr.config import Config
from tuzkaocr.domains import build_domain_config, builtin_domains
from tuzkaocr.images import decode_image_path
from tuzkaocr.pipeline import PageProcessor, _blocks_to_text, _contrast_stats

_captured: dict = {}


def _num(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return float(v)


def _pts(points):
    return [[_num(x), _num(y)] for x, y in points]


def _f32_bits(v) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _crc(img: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(img).tobytes())


def _result_json(r):
    text, words, conf = r
    return {
        "text": text,
        "conf": _num(conf),
        "words": [[w.text, int(w.t_start), int(w.t_end), [int(t) for t in w.char_ts],
                   [_f32_bits(c) for c in w.char_conf]] for w in words],
    }


def _box(b):
    return [int(v) for v in b]


def _blocks_json(blocks):
    out = []
    for block in blocks:
        out.append({
            "polygon": _pts(block["polygon"]) if block.get("polygon") else None,
            "lines": [{
                "text": ln["transcription"],
                "bbox": [ln["hpos"], ln["vpos"], ln["width"], ln["height"]],
                "conf": _num(ln["conf"]),
                "polygon": _pts(ln["polygon"]),
                # účaří = účaří layoutu × img_scale (ověřuje se proti tests/fixtures/layout)
                "words": [[
                    w["text"], w["hpos"], w["vpos"], w["width"], w["height"],
                    _num(w["conf"]) if "conf" in w else None,
                    [_box(w["stem_box"]), _box(w["hyp_box"])] if "stem_box" in w else None,
                ] for w in ln["words"]],
            } for ln in block["lines"]],
        })
    return out


def _regions_json(regions):
    return [{
        "polygon": _pts(r.polygon),
        "lines": [{
            "baseline": _pts(ln.baseline),
            "polygon": _pts(ln.polygon),
            "heights": [_num(ln.heights[0]), _num(ln.heights[1])],
            "large": bool(ln.large),
        } for ln in r.lines],
    } for r in regions]


def _install_hooks():
    orig_layout = PageProcessor._layout_pass
    orig_rec = PageProcessor._recognize_pass
    orig_filter = PageProcessor._filter_showthrough

    def layout_pass(self, img_bgr):
        lp = orig_layout(self, img_bgr)
        _captured["regions"] = copy.deepcopy(lp["regions"])
        _captured["img_scale"] = lp["img_scale"]
        return lp

    def recognize_pass(self, img_bgr, hs, lp):
        chosen = orig_rec(self, img_bgr, hs, lp)
        _captured["chosen"] = chosen
        return chosen

    def filter_showthrough(self, chosen):
        out = orig_filter(self, chosen)
        _captured["filtered"] = out
        return out

    PageProcessor._layout_pass = layout_pass
    PageProcessor._recognize_pass = recognize_pass
    PageProcessor._filter_showthrough = filter_showthrough


# Varianty nastavení nad vybranými stránkami: název → (doména, změny Config, stránky).
# Kontrast `on`/`auto` mění obraz před layoutem, proto se layout ukládá přímo do fixture.
VARIANTS = {
    "print-contrast-auto": ("print", {"contrast": "auto"}, ["synth-faded", "synth-showthrough"]),
    "print-contrast-on": ("print", {"contrast": "on"}, ["synth-showthrough"]),
    "print-contrast-line": ("print", {"contrast": "line"}, ["synth-faded", "synth-showthrough"]),
}


def _run_case(proc, cfg, domain_name, page_path, out, layout_ref, dump, store_regions):
    _captured.clear()
    img = decode_image_path(page_path)
    img_h, img_w, blocks, mean_conf, img_scale, meta = proc._run(img)
    text = _blocks_to_text(blocks)

    regions = _regions_json(_captured["regions"])
    if layout_ref is not None:
        if not layout_ref.exists():
            raise SystemExit(f"chybí {layout_ref} (nejdřív tools/gen_layout_fixtures.py)")
        ref = json.loads(layout_ref.read_text(encoding="utf-8"))
        if ref["regions"] != json.loads(json.dumps(regions)):
            raise SystemExit(f"{out}: layout nesedí s {layout_ref}")

    chosen = _captured["chosen"]
    line_data = chosen["line_data"]
    raw = chosen["results"]
    final = _captured.get("filtered", chosen)["results"]
    changed = {str(i): _result_json(f) for i, (r, f) in enumerate(zip(raw, final))
               if tuple(r) != tuple(f)}
    if dump is not None:
        dump.mkdir(parents=True, exist_ok=True)
        for i, ld in enumerate(line_data):
            cv2.imwrite(str(dump / f"crop{i:03d}.png"), ld.gray)
    page_contrast = None
    if cfg.contrast in ("on", "auto"):
        page_contrast = [_num(v) for v in _contrast_stats(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                                          downsample=True)]
    expected = {
        "upstream_version": tuzkaocr.__version__,
        "domain": domain_name,
        "ocr_model": Path(cfg.ocr_model).name,
        "settings": {
            "height_scale": cfg.height_scale,
            "crop_endpoint_ext": cfg.crop_endpoint_ext,
            "contrast": cfg.contrast,
            "contrast_ink": cfg.contrast_ink,
            "showthrough": cfg.showthrough,
        },
        "page": page_path.name,
        "image_size": [int(img_w), int(img_h)],
        "img_scale": _num(img_scale),
        "page_contrast": page_contrast,
        "pre_operations": [list(op) for op in meta.get("pre_operations", [])],
        "regions": regions if store_regions else None,
        "crops": [{
            "region": int(ld.region_idx),
            "size": [int(ld.gray.shape[1]), int(ld.gray.shape[0])],
            "crc": _crc(ld.gray),
            "m": [_num(v) for v in np.asarray(ld.M, dtype=np.float64).ravel()],
            "ink_crc": _crc(ld.ink) if ld.ink is not None else None,
        } for ld in line_data],
        "raw_results": [_result_json(r) for r in raw],
        "showthrough_changes": changed,
        "mean_conf": _num(mean_conf),
        "blocks": _blocks_json(blocks),
        "text": text,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(expected, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    n_lines = sum(len(b["lines"]) for b in blocks)
    print(f"{out.parent.name}/{page_path.stem}: {len(line_data)} výřezů, {n_lines} řádků v "
          f"{len(blocks)} blocích, změny prosvítáním {len(changed)}, "
          f"conf {mean_conf:.4f}, {out.stat().st_size // 1024} kB")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=Path, default=root / "tests/fixtures/pages")
    parser.add_argument("--layout", type=Path, default=root / "tests/fixtures/layout")
    parser.add_argument("--out", type=Path, default=root / "tests/fixtures/pipeline")
    parser.add_argument("--dump", type=Path, help="adresář pro výřezy jako PNG (ladění)")
    parser.add_argument("--only", nargs="*", help="jen tyto stránky (bez přípony)")
    parser.add_argument("--domains", nargs="*", default=["print", "kramarky", "handwritten"])
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    args = parser.parse_args()

    _install_hooks()
    base = Config(orientation="off", role_classifier=False, line_workers=1, ocr_threads=4,
                  device="cpu")
    pages = sorted(args.pages.glob("*.png"))
    for domain_name in args.domains:
        cfg = build_domain_config(base, builtin_domains(base)[domain_name])
        proc = PageProcessor(cfg)
        for page_path in pages:
            if args.only and page_path.stem not in args.only:
                continue
            _run_case(proc, cfg, domain_name, page_path,
                      args.out / domain_name / f"{page_path.stem}.json",
                      args.layout / domain_name / f"{page_path.stem}.json",
                      args.dump / domain_name / page_path.stem if args.dump else None,
                      store_regions=False)
    for name in args.variants:
        domain_name, overrides, variant_pages = VARIANTS[name]
        cfg = build_domain_config(base, builtin_domains(base)[domain_name],
                                  explicit_overrides=overrides)
        proc = PageProcessor(cfg)
        for stem in variant_pages:
            if args.only and stem not in args.only:
                continue
            _run_case(proc, cfg, domain_name, args.pages / f"{stem}.png",
                      args.out / name / f"{stem}.json", None,
                      args.dump / name / stem if args.dump else None,
                      store_regions=True)


if __name__ == "__main__":
    main()
