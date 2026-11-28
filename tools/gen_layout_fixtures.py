"""Vygeneruje referenční výstupy detekce layoutu pro testy shody Rust portu s upstreamem.

Pro každou vestavěnou doménu a každou stránku z tests/fixtures/pages pustí upstream
`LayoutDetector.detect` se stejným nastavením jako `PageProcessor._layout_pass` a uloží

  tests/fixtures/layout/<doména>/<stránka>.json
      regiony v pořadí čtení (polygon, řádky s baseline, polygonem a výškami),
      img_scale a stopu mezikroků (odhad výšky textu, rozměry map, počty řádků).

S `--dump DIR` navíc uloží mapy detektoru (.npy) a šedotónové obrázky, ze kterých se
počítal postprocessing – slouží k ladění, do repozitáře nepatří.

    uv run --no-project --python 3.12 \\
        --with "tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)" \\
        python tools/gen_layout_fixtures.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tuzkaocr
import tuzkaocr.layout.detector as det_mod
import tuzkaocr.layout.postprocess as post_mod
from tuzkaocr import _models
from tuzkaocr.config import Config
from tuzkaocr.domains import build_domain_config, builtin_domains
from tuzkaocr.images import decode_image_path
from tuzkaocr.layout.detector import LayoutDetector

_trace: dict = {}
_dump_dir: Path | None = None


def _num(v):
    """int zůstane int, float se uloží přesně (repr Pythonu je round-trip)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return float(v)


def _pts(points):
    return [[_num(x), _num(y)] for x, y in points]


def _region_json(region):
    return {
        "polygon": _pts(region.polygon),
        "lines": [{
            "baseline": _pts(ln.baseline),
            "polygon": _pts(ln.polygon),
            "heights": [_num(ln.heights[0]), _num(ln.heights[1])],
            "large": bool(ln.large),
        } for ln in region.lines],
    }


def _install_hooks():
    orig_estimate = det_mod.estimate_line_height

    def estimate(img):
        est, conf = orig_estimate(img)
        _trace["text_height"] = {"estimate": _num(est), "confidence": _num(conf)}
        return est, conf

    det_mod.estimate_line_height = estimate

    def wrap_maps(name):
        orig = getattr(LayoutDetector, name)

        def wrapped(self, img_bgr, *args, **kwargs):
            maps, scale, gray = orig(self, img_bgr, *args, **kwargs)
            calls = _trace.setdefault("maps", [])
            calls.append({
                "call": name,
                "arg": _num(args[0]) if args and args[0] is not None else None,
                "input": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
                "size": [int(maps.shape[1]), int(maps.shape[0])],
                "img_scale": _num(scale),
            })
            if _dump_dir is not None:
                idx = len(calls) - 1
                np.save(_dump_dir / f"maps{idx}.npy", maps)
                np.save(_dump_dir / f"gray{idx}.npy", gray)
            return maps, scale, gray

        setattr(LayoutDetector, name, wrapped)

    wrap_maps("get_maps")
    wrap_maps("get_maps_at_width")

    orig_extract = post_mod._extract_lines

    def extract(maps, *args, **kwargs):
        lines = orig_extract(maps, *args, **kwargs)
        _trace.setdefault("extracted_lines", []).append(len(lines))
        return lines

    post_mod._extract_lines = extract
    # large_text si _extract_lines importuje přímo
    import tuzkaocr.layout.large_text as large_mod
    large_mod._extract_lines = extract


def main() -> None:
    global _dump_dir
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=Path, default=root / "tests/fixtures/pages")
    parser.add_argument("--out", type=Path, default=root / "tests/fixtures/layout")
    parser.add_argument("--dump", type=Path, help="adresář pro mapy a mezivýsledky (ladění)")
    parser.add_argument("--only", nargs="*", help="jen tyto stránky (bez přípony)")
    args = parser.parse_args()

    _install_hooks()
    base = Config(orientation="off", contrast="off", showthrough=False,
                  role_classifier=False, line_workers=1, ocr_threads=4, device="cpu")
    pages = sorted(args.pages.glob("*.png"))
    for domain_name in ("print", "kramarky", "handwritten"):
        cfg = build_domain_config(base, builtin_domains(base)[domain_name])
        detector = LayoutDetector(
            str(_models.resolve(cfg.layout_model)), device="cpu", threads=cfg.ocr_threads,
            cpu_mem_arena=cfg.cpu_mem_arena, column_split=cfg.column_split,
            reading_order=cfg.reading_order, large_text=cfg.large_text,
        )
        line_height = (cfg.layout_line_height
                       if cfg.adaptive_downsample and cfg.layout_line_height > 0 else None)
        for page_path in pages:
            if args.only and page_path.stem not in args.only:
                continue
            _trace.clear()
            if args.dump is not None:
                _dump_dir = args.dump / domain_name / page_path.stem
                _dump_dir.mkdir(parents=True, exist_ok=True)
            img = decode_image_path(page_path)
            regions, img_scale = detector.detect(img, None, line_height=line_height)
            expected = {
                "upstream_version": tuzkaocr.__version__,
                "domain": domain_name,
                "layout_model": Path(cfg.layout_model).name,
                "settings": {
                    "line_height": line_height,
                    "column_split": cfg.column_split,
                    "reading_order": cfg.reading_order,
                    "large_text": cfg.large_text,
                },
                "page": page_path.name,
                "image_size": [int(img.shape[1]), int(img.shape[0])],
                "img_scale": _num(img_scale),
                "trace": dict(_trace),
                "regions": [_region_json(r) for r in regions],
            }
            out = args.out / domain_name / f"{page_path.stem}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(expected, ensure_ascii=False, separators=(",", ":")) + "\n",
                           encoding="utf-8")
            n_lines = sum(len(r.lines) for r in regions)
            print(f"{domain_name}/{page_path.stem}: {len(regions)} regionů, {n_lines} řádků, "
                  f"stopa {json.dumps(_trace, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
