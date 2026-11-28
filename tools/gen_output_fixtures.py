"""Vygeneruje referenční výstupy milníku 4: ALTO, PAGE XML, jazyk, role a orientaci.

Pro každý případ z tests/fixtures/pipeline (doména nebo varianta + stránka) pustí upstream
`PageProcessor.process` se stejným nastavením a uloží

  tests/fixtures/output/<případ>/<stránka>.json
      jazyk a pravděpodobnosti detektoru jazyka, CRC32 a délku ALTO (profil NDK
      i základní) a PAGE XML, vstupy a logity klasifikátoru rolí po řádcích a CRC32
      výstupů s rolemi.

a pro otočené stránky (ORIENTATION_CASES)

  tests/fixtures/orientation/<název>.json
      tenzor a logity klasifikátoru orientace, skóre zkušebního rozpoznání, zvolený úhel,
      bloky v souřadnicích otočené stránky, text a CRC32 ALTO a PAGE XML.

a vzorky textů v podporovaných i jiných jazycích pro detektor jazyka

  tests/fixtures/lang/samples.json

a ručně sestavené bloky s okrajovými případy (dělení slov, role, ořez, zakázané znaky,
styly, prázdná stránka) převedené upstream `build_alto` / `build_page_xml`

  tests/fixtures/output/synthetic.json

a malé obrázky s rozlišením v hlavičce (PNG, JPEG s JFIF i EXIF, TIFF) s výsledkem
upstream `read_image_dpi` v tests/fixtures/dpi.

Čas vytvoření ve výstupu je pevný (FIXED_TIME). S `--dump DIR` se XML uloží i jako soubory
(ladění, do repozitáře nepatří).

    uv run --no-project --python 3.12 \\
        --with "tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)" \\
        python tools/gen_output_fixtures.py
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import struct
import zlib
from pathlib import Path

import numpy as np

import tuzkaocr
import tuzkaocr.alto
import tuzkaocr.pagexml
import tuzkaocr.pipeline as pipeline
from tuzkaocr import _models
from tuzkaocr.config import Config
from tuzkaocr.domains import build_domain_config, builtin_domains
from tuzkaocr.images import decode_image_path
from tuzkaocr.lang import normalize, tokenize, MIN_TOKENS, MIN_DISTINCT_TOKENS
from tuzkaocr.layout.role import RoleClassifier
from tuzkaocr.orientation import OrientationClassifier
from tuzkaocr.pipeline import PageProcessor, _blocks_to_text

FIXED_TIME = _dt.datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=_dt.timezone.utc)
DPI = 300
# Stránka, u které se navíc zkouší metadata ALTO/PAGE (agentura, písmo, šířka, jazyk).
META_CASE = "handwritten/synth-dejavu-2col"


class _FixedDatetime(_dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return FIXED_TIME if tz is not None else FIXED_TIME.replace(tzinfo=None)


tuzkaocr.alto.datetime = _FixedDatetime
tuzkaocr.pagexml.datetime = _FixedDatetime

# Mezipaměť `_run`: `process` se volá pro každý formát zvlášť, pipeline stačí pustit jednou.
_run_cache: dict = {}
_orig_run = PageProcessor._run


def _cached_run(self, img_bgr, **kwargs):
    assert all(not isinstance(v, np.ndarray) for v in kwargs.values())
    key = (id(self), id(img_bgr), tuple(sorted((k, v) for k, v in kwargs.items() if v is not None)))
    if key not in _run_cache:
        _run_cache[key] = _orig_run(self, img_bgr, **kwargs)
    return copy.deepcopy(_run_cache[key])


PageProcessor._run = _cached_run

# Skóre zkušebního rozpoznání při volbě úhlu.
_probe_calls: list = []
_orig_choose = pipeline._choose_probe_angle


def _choose(scores):
    _probe_calls.append({int(a): [float(s), int(n)] for a, (s, n) in scores.items()})
    return _orig_choose(scores)


pipeline._choose_probe_angle = _choose


class _SessionProxy:
    """Zachytí vstupy a výstupy ONNX session (klasifikátor rolí a orientace)."""

    def __init__(self, session):
        self.session = session
        self.calls = []

    def run(self, output_names, feeds, *args, **kwargs):
        out = self.session.run(output_names, feeds, *args, **kwargs)
        self.calls.append(({k: np.array(v) for k, v in feeds.items()}, [np.array(o) for o in out]))
        return out

    def __getattr__(self, name):
        return getattr(self.session, name)


def _f32_bits(v) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _digest(text: str) -> list:
    data = text.encode("utf-8")
    return [zlib.crc32(data), len(data)]


def _crc_f32(a: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(a, dtype="<f4").tobytes())


def _attach_proxies(proc: PageProcessor, cfg: Config) -> None:
    if proc._role is None:
        proc._role = RoleClassifier(str(_models.resolve(cfg.role_model)), threads=cfg.ocr_threads,
                                    cpu_mem_arena=cfg.cpu_mem_arena)
        proc._role.session = _SessionProxy(proc._role.session)
    if proc._orientation is None:
        proc._orientation = OrientationClassifier(cfg.orientation_model)
        proc._orientation.session = _SessionProxy(proc._orientation.session)


def _lang(proc: PageProcessor, text: str):
    language = proc._detect_language(text)
    normalized = normalize(text)
    tokens = tokenize(normalized)
    probs = None
    if len(tokens) >= MIN_TOKENS and len(set(tokens)) >= MIN_DISTINCT_TOKENS:
        probs = [_f32_bits(p) for p in proc._lang._probabilities(normalized, tokens)]
    return language, probs


def _outputs(proc, img, stem, dump, tag, **kwargs):
    """ALTO NDK, ALTO základní a PAGE XML přes upstream `process` (s pevným časem)."""
    common = dict(page_id=stem, source_file=f"{stem}.png", dpi=DPI, **kwargs)
    out = {
        "alto_ndk": proc.process(img, fmt="alto", profile="ndk", **common),
        "alto_basic": proc.process(img, fmt="alto", profile="basic", **common),
        "page_xml": proc.process(img, fmt="page", **common),
    }
    if dump is not None:
        dump.mkdir(parents=True, exist_ok=True)
        for name, xml in out.items():
            (dump / f"{stem}{tag}.{name}.xml").write_text(xml, encoding="utf-8")
    return {name: _digest(xml) for name, xml in out.items()}


def _role_lines(proc: PageProcessor, blocks: list) -> list:
    """Vstupy a výstup klasifikátoru rolí po řádcích (v pořadí bloků a řádků)."""
    feeds, outs = proc._role.session.calls[-1]
    crops, feats, logits = feeds["crop"], feeds["feats"], outs[0]
    out = []
    refs = iter(range(len(crops)))
    for ln in (ln for block in blocks for ln in block["lines"]):
        # řádky s prázdným výřezem upstream přeskočí (role body bez inference)
        if ln.get("_empty_crop"):
            out.append([ln["role"], None, None, None])
            continue
        i = next(refs)
        out.append([ln["role"], _crc_f32(crops[i, 0]), [_f32_bits(v) for v in feats[i]],
                    [_f32_bits(v) for v in logits[i]]])
    assert next(refs, None) is None, "počet řádků s výřezem nesedí s dávkou modelu"
    return out


_orig_classify = RoleClassifier.classify_blocks


def _classify(self, blocks, page_bgr):
    # označí řádky s prázdným výřezem, aby šly spárovat s dávkou modelu
    import cv2
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY) if page_bgr.ndim == 3 else page_bgr
    for b in blocks:
        for ln in b.get("lines", []):
            x, y, w, h = int(ln["hpos"]), int(ln["vpos"]), int(ln["width"]), int(ln["height"])
            ln["_empty_crop"] = gray[max(0, y):y + h, max(0, x):x + w].size == 0
    return _orig_classify(self, blocks, page_bgr)


RoleClassifier.classify_blocks = _classify


def _case(proc, cfg, src: Path, pages_dir: Path, out: Path, dump, extra_meta: bool) -> None:
    ref = json.loads(src.read_text(encoding="utf-8"))
    page_path = pages_dir / ref["page"]
    stem = page_path.stem
    img = decode_image_path(page_path)
    _attach_proxies(proc, cfg)

    img_h, img_w, blocks, mean_conf, img_scale, meta = proc._run(img, role_classifier=False)
    text = _blocks_to_text(blocks)
    if text != ref["text"]:
        raise SystemExit(f"{src}: text nesedí s fixture pipeline")
    language, probs = _lang(proc, text)
    result = {
        "upstream_version": tuzkaocr.__version__,
        "software": {
            "recognition": _models.display_name(proc._ocr_model_path),
            "layout": _models.display_name(proc._layout_model_path),
        },
        "options": {"dpi": DPI, "page_id": stem, "source_file": f"{stem}.png",
                    "timestamp": [int(FIXED_TIME.timestamp()), FIXED_TIME.microsecond]},
        "language": language,
        "lang_probs": probs,
        **_outputs(proc, img, stem, dump, "", role_classifier=False),
    }
    if extra_meta:
        meta_opts = dict(page_id=stem, source_file="strana_0042.tif", source_identifier="uuid:0042",
                         physical_img_nr=None, dpi=None, role_classifier=False)
        saved = (cfg.alto_agency, cfg.alto_fontfamily, cfg.alto_page_width_mm, cfg.alto_lang)
        cfg.alto_agency, cfg.alto_fontfamily, cfg.alto_page_width_mm, cfg.alto_lang = (
            " MZK <Brno> ", "Garamond & Co", 210.0, "la")
        alto = proc.process(img, fmt="alto", profile="ndk", **meta_opts)
        page = proc.process(img, fmt="page", **meta_opts)
        cfg.alto_agency, cfg.alto_fontfamily, cfg.alto_page_width_mm, cfg.alto_lang = saved
        result["meta_variant"] = {
            "source_file": "strana_0042.tif", "source_identifier": "uuid:0042",
            "agency": " MZK <Brno> ", "font_family": "Garamond & Co", "page_width_mm": 210.0,
            "language": "la", "alto_ndk": _digest(alto), "page_xml": _digest(page),
        }
        if dump is not None:
            (dump / f"{stem}.meta.alto_ndk.xml").write_text(alto, encoding="utf-8")
            (dump / f"{stem}.meta.page_xml.xml").write_text(page, encoding="utf-8")

    _, _, role_blocks, _, _, _ = proc._run(img, role_classifier=True)
    result["roles"] = {
        "lines": _role_lines(proc, role_blocks),
        **{k: v for k, v in _outputs(proc, img, stem, dump, ".roles", role_classifier=True).items()
           if k != "alto_basic"},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    roles = [ln[0] for ln in result["roles"]["lines"]]
    counts = {r: roles.count(r) for r in sorted(set(roles))}
    print(f"{out.parent.name}/{stem}: jazyk {language}, role {counts}, "
          f"{out.stat().st_size // 1024} kB")


# Otočené stránky: název → (stránka, k pro np.rot90 vstupu, změny Config, role, základní případ).
# Vstup = np.rot90(stránka, k); upstream ho má otočit o (-90·k) mod 360 zpět. Základní případ
# je fixture pipeline, jejíž bloky vzniknou ze stejné vzpřímené stránky (test bez ONNX Runtime).
ORIENTATION_CASES = {
    "dejavu-rot90": ("synth-dejavu-2col", 3, {}, False, "print/synth-dejavu-2col"),
    "dejavu-rot180": ("synth-dejavu-2col", 2, {}, False, "print/synth-dejavu-2col"),
    "dejavu-rot270": ("synth-dejavu-2col", 1, {}, False, "print/synth-dejavu-2col"),
    "dejavu-upright": ("synth-dejavu-2col", 0, {}, False, "print/synth-dejavu-2col"),
    "news-rot90-roles": ("synth-news-3col", 3, {}, True, None),
    "faded-rot270-fullprobe": ("synth-faded", 1, {"orientation_threshold": 1.0}, False,
                               "print/synth-faded"),
    "garamond-recheck": ("synth-garamond-1col", 0,
                         {"orientation_probe": "off", "orientation_recheck": "on",
                          "orientation_recheck_conf": 0.999, "orientation_recheck_chars": 30},
                         False, "print/synth-garamond-1col"),
    "showthrough-rot180-contrast": ("synth-showthrough", 2, {"contrast": "on"}, False, None),
}


def _box(b):
    return [int(v) for v in b]


def _orientation_case(base: Config, name: str, pages_dir: Path, out_dir: Path, dump) -> None:
    stem, k, overrides, roles, base_case = ORIENTATION_CASES[name]
    cfg = build_domain_config(base, builtin_domains(base)["print"],
                              explicit_overrides={"orientation": "auto", **overrides})
    proc = PageProcessor(cfg)
    _attach_proxies(proc, cfg)
    page = decode_image_path(pages_dir / f"{stem}.png")
    img = np.ascontiguousarray(np.rot90(page, k))
    _probe_calls.clear()
    img_h, img_w, blocks, mean_conf, img_scale, meta = proc._run(img, role_classifier=roles)
    feeds, outs = proc._orientation.session.calls[-1]
    tensor = feeds[proc._orientation.input_name]
    logits = outs[0][0]
    xml = {
        "alto_ndk": proc.process(img, fmt="alto", profile="ndk", page_id=f"{stem}-{name}",
                                 source_file=f"{name}.png", dpi=DPI, role_classifier=roles),
        "page_xml": proc.process(img, fmt="page", page_id=f"{stem}-{name}",
                                 source_file=f"{name}.png", dpi=DPI, role_classifier=roles),
    }
    if dump is not None:
        dump.mkdir(parents=True, exist_ok=True)
        for fmt, content in xml.items():
            (dump / f"{name}.{fmt}.xml").write_text(content, encoding="utf-8")
    result = {
        "upstream_version": tuzkaocr.__version__,
        "page": f"{stem}.png",
        "rot90_k": k,
        "settings": {key: getattr(cfg, key) for key in (
            "orientation", "orientation_threshold", "orientation_probe", "orientation_recheck",
            "orientation_recheck_conf", "orientation_recheck_chars", "contrast")},
        "roles": roles,
        "base_case": base_case,
        "image_size": [int(img_w), int(img_h)],
        "tensor_crc": _crc_f32(tensor),
        "logits": [_f32_bits(v) for v in logits],
        "probe_scores": _probe_calls[:],
        "orientation": {
            "angle": int(meta["orientation_angle"]),
            "confidence": meta["orientation_confidence"],
            "classifier_confidence": meta["orientation_classifier_confidence"],
            "method": meta["orientation_method"],
            "recheck": bool(meta["orientation_recheck"]),
        },
        "pre_operations": [list(op) for op in meta["pre_operations"]],
        "mean_conf": float(mean_conf),
        "options": {"dpi": DPI, "page_id": f"{stem}-{name}", "source_file": f"{name}.png",
                    "timestamp": [int(FIXED_TIME.timestamp()), FIXED_TIME.microsecond]},
        "blocks": [{
            "polygon": [[int(x), int(y)] for x, y in b["polygon"]] if b.get("polygon") else None,
            "rotation": b.get("rotation"),
            "lines": [{
                "text": ln["transcription"],
                "bbox": [ln["hpos"], ln["vpos"], ln["width"], ln["height"]],
                "upright": [ln["style_hpos"], ln["style_vpos"], ln["style_width"], ln["style_height"]]
                if "style_hpos" in ln else None,
                "role": ln.get("role"),
                "spaces": [[s["hpos"], s["vpos"], s["width"]] for s in ln.get("spaces", [])],
                "words": [[w["text"], w["hpos"], w["vpos"], w["width"], w["height"],
                           [_box(w["stem_box"]), _box(w["hyp_box"])] if "stem_box" in w else None]
                          for w in ln["words"]],
            } for ln in b["lines"]],
        } for b in blocks],
        "text": _blocks_to_text(blocks),
        "language": proc._detect_language(_blocks_to_text(blocks)),
        "software": {
            "recognition": _models.display_name(proc._ocr_model_path),
            "layout": _models.display_name(proc._layout_model_path),
        },
        **{fmt: _digest(content) for fmt, content in xml.items()},
    }
    out = out_dir / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    o = result["orientation"]
    print(f"orientace {name}: úhel {o['angle']} ({o['method']}), klasifikátor "
          f"{np.argmax(logits) * 90}° s jistotou {o['classifier_confidence']:.4f}, "
          f"{out.stat().st_size // 1024} kB")


# Vzorky pro detektor jazyka (vlastní texty; poslední jsou krátké nebo opakující se → None).
LANG_SAMPLES = [
    "Na kraji vesnice stál starý mlýn, ke kterému vedla úzká cesta mezi poli. Mlynář tam žil se "
    "svou ženou a dvěma syny, kteří mu každý den pomáhali s prací. V zimě, když řeka zamrzla, "
    "sedávali večer u kamen a vyprávěli si příběhy o dávných časech, o vodnících a o pokladech "
    "ukrytých pod kořeny vrb.",
    "Na konci dediny stál starý mlyn, ku ktorému viedla úzka cesta pomedzi polia. Mlynár tam žil "
    "so svojou ženou a dvoma synmi, ktorí mu každý deň pomáhali pri práci. V zime, keď rieka "
    "zamrzla, sedávali večer pri peci a rozprávali si príbehy o dávnych časoch a o pokladoch "
    "ukrytých pod koreňmi vŕb.",
    "Am Rande des Dorfes stand eine alte Mühle, zu der ein schmaler Weg zwischen den Feldern "
    "führte. Der Müller lebte dort mit seiner Frau und zwei Söhnen, die ihm jeden Tag bei der "
    "Arbeit halfen. Im Winter, wenn der Fluss zugefroren war, saßen sie abends am Ofen und "
    "erzählten sich Geschichten aus alten Zeiten.",
    "At the edge of the village stood an old mill, reached by a narrow path between the fields. "
    "The miller lived there with his wife and two sons, who helped him with the work every day. "
    "In winter, when the river froze, they would sit by the stove in the evening and tell each "
    "other stories of old times.",
    "Na skraju wsi stał stary młyn, do którego prowadziła wąska droga między polami. Młynarz "
    "mieszkał tam z żoną i dwoma synami, którzy codziennie pomagali mu w pracy. Zimą, gdy rzeka "
    "zamarzała, siadali wieczorem przy piecu i opowiadali sobie historie o dawnych czasach i o "
    "skarbach ukrytych pod korzeniami wierzb.",
    "In extremo vico stabat vetus mola, ad quam angusta via inter agros ducebat. Molitor ibi cum "
    "uxore et duobus filiis habitabat, qui eum cotidie in opere adiuvabant. Hieme, cum flumen "
    "gelu concretum erat, vesperi ad focum sedebant et fabulas de temporibus antiquis inter se "
    "narrabant.",
    "Au bord du village se dressait un vieux moulin, auquel menait un chemin étroit entre les "
    "champs. Le meunier y vivait avec sa femme et ses deux fils, qui l'aidaient chaque jour dans "
    "son travail. En hiver, quand la rivière gelait, ils s'asseyaient le soir près du poêle et se "
    "racontaient des histoires d'autrefois.",
    "KAPITOLA XII.  Roku 1848 ſe ſtalo, že ﬁlosof Jan Neruda přišel do Prahy; Straße, Ⅻ, ½ "
    "a mnoho dalších znaků:\tčísla 12ab_cd, ²³ a slova jako je, se, že, který, která, které, "
    "také, již, nebo, aby, jeho, při, pro, ve, ale, tak, pak.",
    "Krátký text o mlýně.",
    "mlýn " * 40,
]


def _lang_samples(out: Path) -> None:
    from tuzkaocr.lang import LanguageDetector
    det = LanguageDetector(_models.resolve(Config().lang_model))
    samples = []
    for text in LANG_SAMPLES:
        normalized = normalize(text)
        tokens = tokenize(normalized)
        probs = None
        if len(tokens) >= MIN_TOKENS and len(set(tokens)) >= MIN_DISTINCT_TOKENS:
            probs = [_f32_bits(p) for p in det._probabilities(normalized, tokens)]
        samples.append({"text": text, "normalized": normalized, "tokens": tokens,
                        "language": det.detect(text), "probs": probs})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(samples, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("jazyky vzorků:", [s["language"] for s in samples])


# --- syntetické bloky -------------------------------------------------------------------

PRE_TEXT = {
    "rotation": lambda op: (
        "page image rotated upright before layout analysis and recognition; "
        "coordinates refer to the original image",
        f"rotation {op['angle']} degrees counterclockwise"),
    "page_contrast": lambda op: (
        "page contrast stretched before layout analysis and recognition",
        f"gray levels {op['low']:.0f} (ink) to {op['median']:.0f} (paper) stretched to 0-255"),
    "line_contrast": lambda op: (
        "contrast of each text line image stretched before recognition",
        "per-line gray levels from the darkest ink to the median background "
        "stretched to 0-255"),
}


def _f32(v: float) -> float:
    return float(np.float32(v))


def _word(text, x, y, w, h, conf=True, cc=None, hyp=False):
    """Slovo jako v JSON fixture: [text, x, y, w, h, jistota, bity char_conf, kmen, spojovník]."""
    n = len(text)
    if cc is not None:
        char_conf = [_f32(c) for c in cc]
    elif conf:
        char_conf = [_f32(0.99 - 0.07 * (i % 4)) for i in range(n)]
    else:
        char_conf = []
    word_conf = float(np.mean(char_conf)) if char_conf and len(char_conf) == n else None
    stem = hypb = None
    if hyp:
        stem, hypb = [x, y, w - 6, h], [x + w - 6, y, 6, h]
    return [text, x, y, w, h, word_conf, [_f32_bits(c) for c in char_conf], stem, hypb]


def _line(words, x, y, w, h, *, role=None, upright=None, spaces=None, polygon=None, baseline=None,
          conf=0.97, text=None):
    return {
        "text": text if text is not None else " ".join(wd[0] for wd in words),
        "bbox": [x, y, w, h], "conf": conf, "role": role, "upright": upright,
        "spaces": spaces or [],
        "polygon": polygon if polygon is not None else [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        "baseline": baseline if baseline is not None else [[x, y + h * 0.8], [x + w, y + h * 0.8]],
        "words": words,
    }


def _text_line(texts, x, y, h=30, gap=12, **kw):
    words, cx = [], x
    for t in texts:
        w = 14 * len(t) + 4
        words.append(_word(t, cx, y, w, h, hyp=t.endswith(("-", "\u00ac"))))
        cx += w + gap
    return _line(words, x, y, cx - gap - x, h, **kw)


def _block(lines, polygon=None, rotation=None):
    return {"polygon": polygon, "rotation": rotation, "lines": lines}


def _styled(x, y, sizes, align, n_words=3):
    lines = []
    for i, h in enumerate(sizes):
        words = [f"slovo{j}" for j in range(n_words)]
        w = _text_line(words, x, y, h=h)["bbox"][2]
        if align == "right":
            shift = 600 - w
        elif align == "center":
            shift = (600 - w) // 2
        else:
            shift = 30 if (align == "indent" and i == 0) else 0
        lines.append(_text_line(words, x + shift, y, h=h))
        y += int(h * 1.4) + (3 if i % 2 else 0)
    return _block(lines)


def _synthetic_cases() -> list:
    hy = [
        _text_line(["Velký", "mlý-"], 100, 100),
        _text_line(["nář", "šel"], 100, 140),
        _text_line(["Brno-"], 100, 180),
        _text_line(["Žabovřesky", "a"], 100, 220),
        _text_line(["rok", "18-"], 100, 260),
        _text_line(["48", "byl"], 100, 300),
        _text_line(["severo-vý-"], 100, 340),
        _text_line(["chodní", "vítr"], 100, 380),
        _text_line(["x", "mo-"], 100, 420),
        _text_line(["-ře", "y"], 100, 460),
        _text_line(["kon-"], 100, 500),
        _text_line(["ti-"], 100, 540),
        _text_line(["nent", "je"], 100, 580),
        _text_line(["dlou-"], 100, 620),
        _text_line(["hý", "skok"], 100, 760),
        _text_line(["ab\u00ac"], 100, 800),
        _text_line(["cd", "ef"], 100, 840),
        _text_line(["a-"], 100, 880),
        _text_line(["4b", "c"], 100, 920),
        _text_line(["ř-"], 100, 960),
        _text_line(["Q", "r"], 100, 1000),
    ]
    roles_blocks = [
        _block([_text_line(["KRONIKA"], 300, 40, role="header")]),
        _block([
            _text_line(["Nadpis", "kapitoly"], 300, 130, h=48, role="heading"),
            _text_line(["Text", "první", "řádky"], 100, 200),
            _text_line(["text", "druhé", "řádky"], 100, 240, role="body"),
            _text_line(["text", "třetí"], 100, 280, role="footer"),
        ], polygon=[[90, 120], [900, 120], [900, 400], [90, 400]]),
        # záhlaví zasahující do těla se přesune do těla
        _block([_text_line(["Živé", "záhlaví"], 500, 190, role="header")]),
        _block([_text_line(["Poznámka", "pod", "čarou"], 100, 1200, role="footer"),
                _text_line(["druhá", "poznámka"], 100, 1240, role="footer")]),
        _block([_text_line(["37"], 480, 1330, role="page_number")]),
    ]
    only_header = [
        _block([_text_line(["Jen", "záhlaví"], 100, 100, role="header")]),
        _block([_text_line(["Číslo"], 100, 900, role="page_number"),
                _text_line(["7"], 100, 940, role="page_number")]),
    ]
    nasty = [
        _block([
            _line([_word("a\x01b&<>\"'", -30, -5, 120, 30), _word("\x02", 100, -5, 10, 30),
                   _word("tab\there", 120, -5, 90, 30, cc=[0.5, 0.25]),
                   _word("konec", 950, 0, 200, 30, conf=False)],
                  -30, -5, 1200, 30, polygon=[[0, 0], [5, 0]], baseline=[],
                  text="a\x01b&<> tab\there konec"),
            _line([_word("Žluťoučký", 100, 60, 150, 30), _word("kůň", 262, 60, 60, 30)],
                  100, 60, 222, 30,
                  polygon=[[100.4, 60.5], [322.5, 60.5], [322.5, 90.5], [100.5, 90.5], [100.4, 60.5]],
                  baseline=[[100.2, 85.0], [100.4, 85.4]], text=""),
        ], polygon=[[-20, -10], [1500, -10], [1500, 300], [-20, 300], [-20, -10]]),
        _block([_text_line(["dva", "body"], 400, 500)], polygon=[[10, 10], [20, 20]]),
        _block([_line([_word("\x03", 100, 700, 10, 30)], 100, 700, 10, 30)]),
    ]
    rotated = [
        _block([
            _line([_word("otočený", 860, 100, 30, 120), _word("text", 860, 232, 30, 60)],
                  860, 100, 30, 192, upright=[100, 100, 192, 30],
                  spaces=[[860, 220, 12], [-5, 2000, 5000]]),
            _line([_word("další", 820, 100, 30, 80), _word("řádek", 820, 192, 30, 90),
                   _word("zde", 820, 294, 30, 50)], 820, 100, 30, 244,
                  upright=[100, 140, 244, 30], spaces=[[820, 180, 12]]),
        ], polygon=[[899, 100], [899, 600], [700, 600], [700, 100]], rotation=270),
    ]
    justify = _styled(100, 900, [26, 26, 26], "justify", n_words=4)
    for line in justify["lines"]:
        line["bbox"][2] = 640
    styles = [
        _styled(100, 100, [30, 30, 30, 30], "indent"),
        _styled(100, 330, [44, 44, 30, 30], "left"),
        # sloka na střed (šířky 88, 160, 288 px) a podpis vpravo (88, 132 px)
        _block([_text_line(["krátký"], 456, 560), _text_line(["delší", "řádek"], 420, 600),
                _text_line(["nejdelší", "řádek", "sloky"], 356, 640)]),
        _block([_text_line(["Podpis"], 612, 760), _text_line(["Jan", "Novák"], 568, 800)]),
        justify,
    ]
    meta = {"software": {"recognition": "rec-E-v7", "layout": "dec-B-v2", "version": "1.11.1",
                         "domain": None},
            "page_id": "strana", "source_file": "strana.png", "source_identifier": None,
            "physical_img_nr": None, "dpi": 300, "language": "cs", "agency": None,
            "font_family": None}

    def case(name, width, height, mean_conf, preprocessing, blocks, **over):
        return {"name": name, "width": width, "height": height, "mean_conf": mean_conf,
                "preprocessing": preprocessing, "blocks": blocks, **meta, **over}

    return [
        case("hyphenation", 1000, 1400, 0.95, [], [_block(hy)]),
        case("roles", 1000, 1400, 0.9123456, [{"kind": "page_contrast", "low": 12.5, "median": 200.5}],
             roles_blocks, language=None),
        case("only-header", 1000, 1400, 0.5, [{"kind": "line_contrast"}], only_header, dpi=None),
        case("nasty", 1200, 1000, 1.2, [], nasty, page_id="Strana č. 5/ü",
             source_file="C:\\scan\\0007.TIF", source_identifier="uuid:<&>", physical_img_nr=9,
             language="de", agency=" MZK & spol. ", font_family="Old \"Style\"",
             software={"recognition": "rec-X", "layout": None, "version": "1.11.1+mzk.1.0.0",
                       "domain": "domain mzk 1.0.0"}),
        case("rotated", 1000, 700, 0.0, [{"kind": "rotation", "angle": 90},
                                         {"kind": "page_contrast", "low": 3.0, "median": 211.0}],
             rotated, language="xx"),
        case("styles", 1000, 1400, 0.99, [], styles, font_family="Garamond"),
        case("empty", 500, 600, 0.0, [], [], language=None, source_file="12345.png"),
    ]


def _upstream_blocks(case: dict) -> list:
    blocks = []
    for b in case["blocks"]:
        lines = []
        for ln in b["lines"]:
            words = []
            for t, x, y, w, h, conf, cc_bits, stem, hyp in ln["words"]:
                word = {"text": t, "hpos": x, "vpos": y, "width": w, "height": h}
                if conf is not None:
                    word["conf"] = conf
                if cc_bits:
                    word["char_conf"] = [struct.unpack("<f", struct.pack("<I", c))[0] for c in cc_bits]
                if stem is not None:
                    word["stem_box"], word["hyp_box"] = tuple(stem), tuple(hyp)
                words.append(word)
            line = {"transcription": ln["text"], "hpos": ln["bbox"][0], "vpos": ln["bbox"][1],
                    "width": ln["bbox"][2], "height": ln["bbox"][3], "conf": ln["conf"],
                    "words": words, "polygon": [tuple(p) for p in ln["polygon"]],
                    "baseline": [tuple(p) for p in ln["baseline"]]}
            if ln["role"] is not None:
                line["role"] = ln["role"]
            if ln["upright"] is not None:
                (line["style_hpos"], line["style_vpos"], line["style_width"],
                 line["style_height"]) = ln["upright"]
            if ln["spaces"]:
                line["spaces"] = [{"hpos": x, "vpos": y, "width": w} for x, y, w in ln["spaces"]]
            lines.append(line)
        block = {"lines": lines}
        if b["polygon"] is not None:
            block["polygon"] = [tuple(p) for p in b["polygon"]]
        if b["rotation"] is not None:
            block["rotation"] = b["rotation"]
        blocks.append(block)
    return blocks


def _synthetic(out: Path, dump) -> None:
    from tuzkaocr.alto import build_alto
    from tuzkaocr.pagexml import build_page_xml
    cases = _synthetic_cases()
    for case in cases:
        blocks = _upstream_blocks(case)
        sw = case["software"]
        pre = [PRE_TEXT[op["kind"]](op) for op in case["preprocessing"]]
        source_file = case["source_file"] if case["source_file"] is not None else case["page_id"]
        common = dict(software_name=sw["recognition"], layout_name=sw["layout"],
                      software_version=sw["version"], domain_description=sw["domain"])
        alto_kwargs = dict(
            common, source_file=source_file, source_identifier=case["source_identifier"],
            page_confidence=case["mean_conf"], physical_img_nr=case["physical_img_nr"],
            pre_operations=pre, language=case["language"], dpi=case["dpi"],
            agency=(case["agency"] or "").strip() or None,
            font_family=(case["font_family"] or "").strip() or None)
        xml = {
            "alto_ndk": build_alto(case["page_id"], case["height"], case["width"], blocks,
                                   profile="ndk", **alto_kwargs),
            "alto_basic": build_alto(case["page_id"], case["height"], case["width"], blocks,
                                     profile="basic", **alto_kwargs),
            "page_xml": build_page_xml(case["page_id"], case["height"], case["width"], blocks,
                                       source_file=source_file, language=case["language"], **common),
        }
        case["timestamp"] = [int(FIXED_TIME.timestamp()), FIXED_TIME.microsecond]
        for fmt, content in xml.items():
            case[fmt] = _digest(content)
            if dump is not None:
                dump.mkdir(parents=True, exist_ok=True)
                (dump / f"synthetic-{case['name']}.{fmt}.xml").write_text(content, encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print("syntetické bloky:", [c["name"] for c in cases])


def _dpi_samples(out_dir: Path) -> None:
    """Malé obrázky s rozlišením v hlavičce a výsledek upstream `read_image_dpi`."""
    import io

    from PIL import Image
    from tuzkaocr.images import read_image_dpi

    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", (8, 8), 200)
    files = {}

    def save(name, **kw):
        buf = io.BytesIO()
        img.save(buf, **kw)
        files[name] = bytearray(buf.getvalue())

    save("png-300.png", format="PNG", dpi=(300, 300))
    save("png-72.png", format="PNG", dpi=(72, 72))
    save("png-none.png", format="PNG")
    save("jfif-400.jpg", format="JPEG", dpi=(400, 400))
    save("jfif-cm.jpg", format="JPEG", dpi=(400, 400))
    jf = files["jfif-cm.jpg"]
    assert jf[6:11] == b"JFIF\x00"
    jf[13] = 2                     # jednotky: body na cm
    jf[14:16] = (118).to_bytes(2, "big")
    jf[16:18] = (118).to_bytes(2, "big")
    exif = Image.Exif()
    exif[0x011A] = 600
    exif[0x011B] = 600
    exif[0x0128] = 2
    save("exif-600.jpg", format="JPEG", dpi=(72, 72), exif=exif.tobytes())
    exif_cm = Image.Exif()
    exif_cm[0x011B] = 120
    exif_cm[0x0128] = 3
    save("exif-cm-y.jpg", format="JPEG", exif=exif_cm.tobytes())
    save("tiff-254.tif", format="TIFF", dpi=(254, 254))
    save("tiff-cm.tif", format="TIFF", resolution=100, resolution_unit=3)
    save("tiff-none-unit.tif", format="TIFF", resolution=300, resolution_unit=1)
    files["text.txt"] = bytearray(b"nejde o obrazek")
    expected = {}
    for name, data in files.items():
        (out_dir / name).write_bytes(bytes(data))
        expected[name] = read_image_dpi(out_dir / name)
    (out_dir / "expected.json").write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n",
                                          encoding="utf-8")
    print("dpi:", expected)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=Path, default=root / "tests/fixtures/pages")
    parser.add_argument("--pipeline", type=Path, default=root / "tests/fixtures/pipeline")
    parser.add_argument("--out", type=Path, default=root / "tests/fixtures/output")
    parser.add_argument("--orientation-out", type=Path, default=root / "tests/fixtures/orientation")
    parser.add_argument("--dump", type=Path, help="adresář pro XML (ladění)")
    parser.add_argument("--only", nargs="*", help="jen tyto případy (např. print/synth-faded)")
    parser.add_argument("--lang-out", type=Path, default=root / "tests/fixtures/lang/samples.json")
    parser.add_argument("--skip-orientation", action="store_true")
    args = parser.parse_args()

    _lang_samples(args.lang_out)
    _synthetic(args.out / "synthetic.json", args.dump / "synthetic" if args.dump else None)
    _dpi_samples(root / "tests/fixtures/dpi")

    # stejné nastavení jako tools/gen_pipeline_fixtures.py
    from gen_pipeline_fixtures import VARIANTS  # noqa: E402

    base = Config(orientation="off", role_classifier=False, line_workers=1, ocr_threads=4,
                  device="cpu")
    for case_dir in sorted(p for p in args.pipeline.iterdir() if p.is_dir()):
        name = case_dir.name
        if name in VARIANTS:
            domain_name, overrides, _ = VARIANTS[name]
            cfg = build_domain_config(base, builtin_domains(base)[domain_name],
                                      explicit_overrides=overrides)
        else:
            cfg = build_domain_config(base, builtin_domains(base)[name])
        proc = None
        for src in sorted(case_dir.glob("*.json")):
            if args.only and f"{name}/{src.stem}" not in args.only:
                continue
            proc = proc or PageProcessor(cfg)
            _case(proc, cfg, src, args.pages, args.out / name / src.name,
                  args.dump / name if args.dump else None, extra_meta=f"{name}/{src.stem}" == META_CASE)
        _run_cache.clear()
    if not args.skip_orientation:
        for name in ORIENTATION_CASES:
            if args.only and name not in args.only:
                continue
            _orientation_case(base, name, args.pages, args.orientation_out,
                              args.dump / "orientation" if args.dump else None)
            _run_cache.clear()


if __name__ == "__main__":
    main()
