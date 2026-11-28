"""Vygeneruje referenční data pro doménové balíčky (port `tuzkaocr/domains.py`).

  tests/fixtures/packs/manifest.json
      případy balíčků (soubory složky jako text, nebo odkaz na .tpack) a výsledek upstream
      `_read_manifest`: načtené údaje, nebo chyba.
  tests/fixtures/packs/*.tpack
      malé archivy pro rozbalování (stored, deflate, nebezpečné položky, poškozené CRC).
  tests/fixtures/packs/registry.json
      adresáře s více balíčky a výsledek `DomainRegistry` (běžné načtení i kontrola).
  tests/fixtures/packs/pages.json
      balíčky ze skutečných modelů (kopie modelů z balíčku tuzkaocr), nastavení podle
      `build_domain_config` a otisky ALTO a PAGE XML stránky zpracované s balíčkem.

Modely v balíčcích jsou jen falešné soubory; upstream je při kontrole manifestu nenačítá.
U registru se nezkouší otevřít rozpoznávač výchozího balíčku (port to nedělá, chyba se
projeví až při vytvoření PageProcessor).

    uv run --no-project --python 3.12 \\
        --with "tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)" \\
        python tools/gen_pack_fixtures.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/fixtures/packs"
CACHE = Path(tempfile.mkdtemp(prefix="tuzka-pack-cache-"))
os.environ["TUZKAOCR_PACK_CACHE"] = str(CACHE)
os.environ.pop("TUZKAOCR_DEFAULT_DOMAIN", None)

import tuzkaocr.domains as domains  # noqa: E402
from tuzkaocr import _models  # noqa: E402
from tuzkaocr.config import Config  # noqa: E402

domains.validate_pack_recognizer = lambda pack: None
BASE = Config(orientation="off", role_classifier=False, line_workers=1, ocr_threads=4, device="cpu")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


FILES = {"rec.onnx": "falešný rozpoznávací model\n", "vocab.json": "{\"chars\": []}\n",
         "layout.onnx": "falešný model layoutu\n", "rec-I.style.onnx": "falešný model stylu\n",
         "rec-I.onnx": "falešný page-style model\n"}


def manifest(**over) -> dict:
    m = {
        "format": 1, "name": "sbirka-mzk", "version": "1.2.0", "title": "Sbírka MZK",
        "base": "print", "default": False,
        "models": {"ocr": "rec.onnx", "vocab": "vocab.json"},
        "sha256": {n: sha(FILES[n].encode()) for n in ("rec.onnx", "vocab.json")},
    }
    for k, v in over.items():
        if v is _DROP:
            m.pop(k, None)
        else:
            m[k] = v
    return m


_DROP = object()


def files_for(m, extra=()) -> dict:
    names = sorted({"rec.onnx", "vocab.json", *extra})
    return {n: FILES[n] for n in names}


def dir_case(name, m, files=None, raw=None, symlink=None) -> dict:
    text = raw if raw is not None else json.dumps(m, ensure_ascii=False, indent=1)
    return {"name": name, "kind": "dir", "files": {**(files if files is not None else files_for(m)),
                                                   "domain.json": text}, "symlink": symlink}


def manifest_cases() -> list:
    sh = lambda n: sha(FILES[n].encode())  # noqa: E731
    full_settings = {"orientation": "auto", "orientation_threshold": 0.75, "orientation_probe": "off",
                     "orientation_recheck": "on", "contrast": "line", "contrast_ink": 90,
                     "reading_order": "basic", "height_scale": 1.25, "large_text": False,
                     "adaptive_downsample": False, "showthrough": False}
    c = [
        dir_case("ok-minimal", manifest()),
        dir_case("ok-full", manifest(
            description="Vlastní model", author="MZK", license="CC BY-NC-SA 4.0", foo=1, bar=None,
            requires_tuzkaocr=">=1.10.0, <2.0.0", settings=full_settings, base="kramarky", default=True,
            models={"ocr": "rec.onnx", "vocab": "vocab.json", "layout": "layout.onnx"},
            sha256={n: sh(n) for n in ("rec.onnx", "vocab.json", "layout.onnx")}),
            files=files_for(None, ["layout.onnx"])),
        dir_case("ok-sidecar", manifest(
            models={"ocr": "rec-I.onnx", "vocab": "vocab.json"}, base="handwritten",
            sha256={n: sh(n) for n in ("rec-I.onnx", "vocab.json", "rec-I.style.onnx")}),
            files={n: FILES[n] for n in ("rec-I.onnx", "vocab.json", "rec-I.style.onnx")}),
        dir_case("ok-int-for-float", manifest(settings={"height_scale": 2, "orientation_threshold": 1})),
        dir_case("ok-unicode-version", manifest(version="١.٢.٣")),
        dir_case("ok-requires-eq", manifest(requires_tuzkaocr="==1.11.1")),
        dir_case("ok-requires-star", manifest(requires_tuzkaocr="*")),
        dir_case("ok-layout-null", manifest(models={"ocr": "rec.onnx", "vocab": "vocab.json", "layout": None})),
        dir_case("ok-extra-checksum", manifest(sha256={n: sh(n) for n in ("rec.onnx", "vocab.json", "layout.onnx")}),
                 files=files_for(None, ["layout.onnx"])),
        dir_case("err-format-2", manifest(format=2)),
        dir_case("err-format-true", manifest(format=True)),
        dir_case("err-format-float", None, raw=json.dumps(manifest()).replace('"format": 1', '"format": 1.0')),
        dir_case("err-format-missing", manifest(format=_DROP)),
        dir_case("err-name-builtin", manifest(name="print")),
        dir_case("err-name-printed", manifest(name="printed")),
        dir_case("err-name-retired", manifest(name="kurrent")),
        dir_case("err-name-regex", manifest(name="Sbirka")),
        dir_case("err-name-short", manifest(name="s")),
        dir_case("err-name-long", manifest(name="s" + "a" * 32)),
        dir_case("ok-name-32", manifest(name="s" + "a" * 31)),
        dir_case("err-version", manifest(version="1.2")),
        dir_case("err-version-type", manifest(version=1)),
        dir_case("err-title", manifest(title="  ")),
        dir_case("err-title-missing", manifest(title=_DROP)),
        dir_case("err-base", manifest(base="printed")),
        dir_case("err-base-retired", manifest(base="kurrent")),
        dir_case("err-base-list", manifest(base=["print"])),
        dir_case("err-default", manifest(default="yes")),
        dir_case("err-requires", manifest(requires_tuzkaocr=">=2.0.0")),
        dir_case("err-requires-syntax", manifest(requires_tuzkaocr="~1.0.0")),
        dir_case("err-requires-null", manifest(requires_tuzkaocr=None)),
        dir_case("err-requires-empty", manifest(requires_tuzkaocr=" ")),
        dir_case("err-models-type", manifest(models=["rec.onnx"])),
        dir_case("err-models-unknown", manifest(models={"ocr": "rec.onnx", "vocab": "vocab.json", "style": "x"})),
        dir_case("err-models-vocab-missing", manifest(models={"ocr": "rec.onnx"})),
        dir_case("err-models-parent", manifest(models={"ocr": "../rec.onnx", "vocab": "vocab.json"})),
        dir_case("err-models-slash", manifest(models={"ocr": "a/rec.onnx", "vocab": "vocab.json"})),
        dir_case("err-models-backslash", manifest(models={"ocr": "a\\rec.onnx", "vocab": "vocab.json"})),
        dir_case("err-models-empty", manifest(models={"ocr": "", "vocab": "vocab.json"})),
        dir_case("err-settings-type", manifest(settings=["x"])),
        dir_case("err-settings-null", manifest(settings=None)),
        dir_case("err-settings-unknown", manifest(settings={"orientation_recheck_conf": 0.5})),
        dir_case("err-settings-bool", manifest(settings={"showthrough": "yes"})),
        dir_case("err-settings-int", manifest(settings={"contrast_ink": 1.5})),
        dir_case("err-settings-int-bool", manifest(settings={"contrast_ink": True})),
        dir_case("err-settings-float-bool", manifest(settings={"height_scale": True})),
        dir_case("err-settings-height", manifest(settings={"height_scale": 20})),
        dir_case("err-settings-threshold", manifest(settings={"orientation_threshold": 1.5})),
        dir_case("err-settings-contrast", manifest(settings={"contrast": "max"})),
        dir_case("err-settings-probe", manifest(settings={"orientation_probe": "yes"})),
        dir_case("err-settings-orientation", manifest(settings={"orientation": "on"})),
        dir_case("err-settings-reading", manifest(settings={"reading_order": "rows"})),
        dir_case("err-settings-ink-negative", manifest(settings={"contrast_ink": -1})),
        dir_case("err-sha-type", manifest(sha256=["x"])),
        dir_case("err-sha-missing", manifest(sha256={"rec.onnx": sh("rec.onnx")})),
        dir_case("err-sha-upper", manifest(sha256={"rec.onnx": sh("rec.onnx").upper(), "vocab.json": sh("vocab.json")})),
        dir_case("err-sha-short", manifest(sha256={"rec.onnx": sh("rec.onnx")[:63], "vocab.json": sh("vocab.json")})),
        dir_case("err-sha-filename", manifest(sha256={"rec.onnx": sh("rec.onnx"), "vocab.json": sh("vocab.json"),
                                                      "a/b": sh("rec.onnx")})),
        dir_case("err-sha-mismatch", manifest(sha256={"rec.onnx": sh("vocab.json"), "vocab.json": sh("vocab.json")})),
        dir_case("err-sha-file-missing", manifest(sha256={n: sh(n) for n in ("rec.onnx", "vocab.json", "layout.onnx")})),
        dir_case("err-sidecar", manifest(models={"ocr": "rec-I.onnx", "vocab": "vocab.json"},
                                         sha256={n: sh(n) for n in ("rec-I.onnx", "vocab.json")}),
                 files={n: FILES[n] for n in ("rec-I.onnx", "vocab.json", "rec-I.style.onnx")}),
        dir_case("err-no-manifest", None, files=files_for(None), raw=None) | {"files": files_for(None)},
        dir_case("err-manifest-list", None, raw="[1, 2]"),
        dir_case("err-manifest-json", None, raw="{\"format\": 1,"),
        dir_case("err-manifest-symlink", manifest(), symlink="domain.json"),
        dir_case("err-model-symlink", manifest(), symlink="rec.onnx"),
        {"name": "err-entry-symlink", "kind": "entry-symlink", "target": "ok-minimal"},
    ]
    # tpack
    for name in ("tpack-stored.tpack", "tpack-deflate.tpack", "tpack-upper.TPACK", "err-tpack-dir.tpack",
                 "err-tpack-nested.tpack", "err-tpack-symlink.tpack", "err-tpack-dotdot.tpack",
                 "err-tpack-many.tpack", "err-tpack-crc.tpack", "err-tpack-garbage.tpack",
                 "err-tpack-bad-manifest.tpack", "err-suffix.zip"):
        c.append({"name": name, "kind": "tpack"})
    return c


def write_tpacks() -> None:
    m = manifest(name="sbirka-tpack")
    good = {"domain.json": json.dumps(m, ensure_ascii=False), **files_for(m)}

    def make(name, entries, method=zipfile.ZIP_STORED):
        path = OUT / name
        with zipfile.ZipFile(path, "w", compression=method) as z:
            for item in entries:
                if isinstance(item, zipfile.ZipInfo):
                    z.writestr(item, b"x")
                else:
                    # Pevný čas a práva jako u writestr(název), aby archivy byly reprodukovatelné.
                    n, data = item
                    info = zipfile.ZipInfo(n, date_time=(2026, 1, 1, 0, 0, 0))
                    info.compress_type = method
                    info.external_attr = (0o40775 << 16 | 0x10) if n.endswith("/") else (0o600 << 16)
                    z.writestr(info, data.encode() if isinstance(data, str) else data)
        return path

    make("tpack-stored.tpack", good.items())
    make("tpack-deflate.tpack", good.items(), zipfile.ZIP_DEFLATED)
    make("tpack-upper.TPACK", good.items(), zipfile.ZIP_DEFLATED)
    make("err-tpack-dir.tpack", [*good.items(), ("sub/", "")])
    make("err-tpack-nested.tpack", [*good.items(), ("sub/x.txt", "x")])
    link = zipfile.ZipInfo("odkaz")
    link.external_attr = (0o120777 << 16)
    make("err-tpack-symlink.tpack", [*good.items(), link])
    make("err-tpack-dotdot.tpack", [*good.items(), ("..x", "x")])
    make("err-tpack-many.tpack", [*good.items(), *[(f"f{i:03d}", "x") for i in range(126)]])
    path = make("err-tpack-crc.tpack", good.items())
    data = bytearray(path.read_bytes())
    pos = data.find("falešný rozpoznávací".encode())
    data[pos] ^= 0x20
    path.write_bytes(bytes(data))
    (OUT / "err-tpack-garbage.tpack").write_bytes(b"PK\x03\x04 tohle neni zip")
    make("err-tpack-bad-manifest.tpack", [("domain.json", "{"), *files_for(m).items()])
    make("err-suffix.zip", good.items())


def materialize(case: dict, root: Path) -> Path:
    path = root / case["name"]
    if case["kind"] == "tpack":
        shutil.copy(OUT / case["name"], path)
        return path
    if case["kind"] == "entry-symlink":
        path.symlink_to(root / case["target"], target_is_directory=True)
        return path
    path.mkdir(parents=True)
    for n, text in case["files"].items():
        if text is not None:
            (path / n).write_text(text, encoding="utf-8")
    if case.get("symlink"):
        target = path / case["symlink"]
        real = path / f"_{case['symlink']}"
        target.rename(real)
        target.symlink_to(real.name)
    return path


def pack_json(meta) -> dict:
    return {
        "name": meta.name, "version": meta.version, "title": meta.title, "base": meta.base,
        "default": meta.default, "requires": meta.requires_tuzkaocr, "description": meta.description,
        "author": meta.author, "license": meta.license, "models": dict(meta.models),
        "settings": dict(meta.settings), "sha256": dict(meta.sha256),
    }


def run_manifest_cases() -> None:
    cases = manifest_cases()
    root = Path(tempfile.mkdtemp(prefix="tuzka-packs-"))
    for case in cases:
        if case["name"] == "err-no-manifest":
            case["files"] = {k: v for k, v in case["files"].items() if k != "domain.json"}
    for case in cases:
        src = materialize(case, root)
        try:
            _, meta = domains._read_manifest(src, BASE)
            case["expected"] = {"ok": True, **pack_json(meta)}
        except Exception as exc:  # noqa: BLE001 – upstream hlásí i TypeError
            case["expected"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"{case['name']}: {'ok' if case['expected']['ok'] else case['expected']['error']}")
    (OUT / "manifest.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")


def registry_scenarios() -> dict:
    def pack(name, default=False, **over):
        m = manifest(name=name, default=default, **over)
        return {"kind": "dir", "files": {**files_for(m), "domain.json": json.dumps(m)}}

    broken = lambda default: {"kind": "dir", "files": {**files_for(None), "domain.json": json.dumps(  # noqa: E731
        manifest(name="vadny", default=default, version="x"))}}
    return {
        "ok": {"A-hlavni": pack("hlavni", default=True), "b-dalsi.tpack": {"kind": "tpack", "copy": "tpack-stored.tpack"},
               "c-vadny": broken(False), ".skryty": pack("skryty"), "poznamky.txt": {"kind": "file"},
               "d-bez-manifestu": {"kind": "dir", "files": {"x.txt": "x"}}},
        "no-default": {"a": pack("prvni"), "b": pack("druhy")},
        "duplicate": {"a": pack("stejny"), "b": pack("stejny")},
        "two-defaults": {"a": pack("prvni", default=True), "b": pack("druhy", default=True)},
        "bad-default": {"a": pack("prvni"), "b": broken(True)},
        "empty": {},
    }


def materialize_registry(entries: dict, root: Path) -> None:
    root.mkdir(parents=True)
    for name, e in entries.items():
        if e["kind"] == "tpack":
            shutil.copy(OUT / e["copy"], root / name)
        elif e["kind"] == "file":
            (root / name).write_text("poznámka", encoding="utf-8")
        else:
            (root / name).mkdir()
            for n, text in e["files"].items():
                (root / name / n).write_text(text, encoding="utf-8")


def status_json(s) -> dict:
    return {"source": s.source.name, "name": s.name, "version": s.version, "title": s.title,
            "base": s.base, "ocr_model": s.ocr_model, "default": s.default, "status": s.status}


def run_registry() -> None:
    out = {}
    root = Path(tempfile.mkdtemp(prefix="tuzka-registry-"))
    for name, entries in registry_scenarios().items():
        d = root / name
        materialize_registry(entries, d)
        result = {"entries": entries}
        try:
            reg = domains.DomainRegistry(BASE, directory=d)
            result["scan"] = {"ok": True, "default": reg.default_name, "names": reg.names(),
                              "statuses": [status_json(s) for s in reg.pack_statuses]}
        except Exception as exc:  # noqa: BLE001
            result["scan"] = {"ok": False, "error": str(exc)}
        reg = domains.DomainRegistry(BASE, directory=d, check=True)
        result["check"] = {"errors": len(reg.errors), "default": reg.default_name,
                           "statuses": [status_json(s) for s in reg.pack_statuses]}
        out[name] = result
        print(f"registr {name}: {result['scan'].get('default', result['scan'].get('error'))}, "
              f"kontrola {result['check']['errors']} chyb")
    (OUT / "registry.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# Balíčky ze skutečných modelů: název → (manifest bez sha256, soubory balíčku → model, stránka)
PAGE_PACKS = {
    "mzk-tisk": ({"format": 1, "name": "mzk-tisk", "version": "1.0.0", "title": "MZK tisk",
                  "base": "print", "default": True, "requires_tuzkaocr": ">=1.11.0",
                  "models": {"ocr": "rec-mzk.onnx", "vocab": "vocab.json"},
                  "settings": {"contrast": "on", "showthrough": False}},
                 {"rec-mzk.onnx": "rec-E-v7.onnx", "vocab.json": "vocab.json"}, "synth-showthrough"),
    "rukopis-test": ({"format": 1, "name": "rukopis-test", "version": "0.3.1", "title": "Rukopisy",
                      "base": "handwritten", "default": False,
                      "models": {"ocr": "rec-hw.onnx", "vocab": "vocab.json", "layout": "layout-hw.onnx"},
                      "settings": {"height_scale": 1.1, "large_text": True}},
                     {"rec-hw.onnx": "rec-I-v2.onnx", "rec-hw.style.onnx": "rec-I-v2.style.onnx",
                      "vocab.json": "vocab.json", "layout-hw.onnx": "dec-B-v2h.onnx"}, "synth-garamond-1col"),
}


def run_page_packs() -> None:
    import gen_output_fixtures as gof  # pevný čas a mezipaměť _run
    from tuzkaocr.images import decode_image_path
    from tuzkaocr.pipeline import PageProcessor

    out = {}
    root = Path(tempfile.mkdtemp(prefix="tuzka-page-packs-"))
    for name, (m, files, page) in PAGE_PACKS.items():
        d = root / name
        d.mkdir()
        for dst, src in files.items():
            shutil.copy(_models.resolve(src), d / dst)
        m = {**m, "sha256": {dst: sha((d / dst).read_bytes()) for dst in files}}
        (d / "domain.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        reg = domains.DomainRegistry(BASE, directory=root)
        domain = reg.resolve(name)
        cfg = domains.build_domain_config(BASE, domain)
        proc = PageProcessor(cfg)
        img = decode_image_path(ROOT / "tests/fixtures/pages" / f"{page}.png")
        common = dict(page_id=page, source_file=f"{page}.png", dpi=gof.DPI)
        alto = proc.process(img, fmt="alto", profile="ndk", **common)
        pxml = proc.process(img, fmt="page", **common)
        text = proc.process(img, fmt="txt", **common)
        out[name] = {
            "manifest": m, "files": files, "page": f"{page}.png",
            "config": {k: getattr(cfg, k) for k in (
                "height_scale", "crop_endpoint_ext", "contrast", "contrast_ink", "showthrough",
                "orientation", "orientation_threshold", "orientation_probe", "orientation_recheck",
                "column_split", "reading_order", "large_text", "adaptive_downsample",
                "layout_line_height", "domain_name", "domain_version")},
            "default_domain": reg.default_name,
            "options": {"dpi": gof.DPI, "page_id": page, "source_file": f"{page}.png",
                        "timestamp": [int(gof.FIXED_TIME.timestamp()), gof.FIXED_TIME.microsecond]},
            "text": text, "alto_ndk": gof._digest(alto), "page_xml": gof._digest(pxml),
        }
        shutil.rmtree(d)
        gof._run_cache.clear()
        print(f"balíček {name}: {len(text.splitlines())} řádků textu, verze "
              f"{domains.combined_version(cfg.domain_name, cfg.domain_version)}")
    (OUT / "pages.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_tpacks()
    run_manifest_cases()
    run_registry()
    run_page_packs()
    shutil.rmtree(CACHE, ignore_errors=True)


if __name__ == "__main__":
    main()
