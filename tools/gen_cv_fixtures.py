"""Vygeneruje referenční výstupy OpenCV a numpy pro testy primitiv v src/cv a src/numpy.rs.

Vstupy jsou deterministické (výřezy syntetických stránek a náhodná data s pevným
seedem), výstupy počítá stejná verze opencv-python a numpy jako upstream TuzkaOCR:

    uv run --no-project --python 3.12 \\
        --with "tuzkaocr @ git+https://github.com/moravianlibrary/TuzkaOCR@$(cut -d' ' -f1 tools/upstream.txt)" \\
        python tools/gen_cv_fixtures.py

Obrazy uint8 se ukládají jako PNG, mapy komponent jako 16bitové PNG, float pole jako .npy
a ostatní (prahy, konvexní obaly) do cases.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/fixtures/cv"
rng = np.random.default_rng(20251128)
cases: list[dict] = []


def save_png(name: str, img: np.ndarray) -> str:
    cv2.imwrite(str(OUT / name), img)
    back = cv2.imread(str(OUT / name), cv2.IMREAD_UNCHANGED)
    assert back is not None and np.array_equal(back, img), name
    return name


def save_npy(name: str, arr: np.ndarray) -> str:
    np.save(OUT / name, np.ascontiguousarray(arr))
    return name


def add(op: str, **kw):
    cases.append({"op": op, **kw})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()

    page = cv2.imread(str(ROOT / "tests/fixtures/pages/synth-dejavu-2col.png"), cv2.IMREAD_COLOR)
    news = cv2.imread(str(ROOT / "tests/fixtures/pages/synth-news-3col.png"), cv2.IMREAD_COLOR)
    bgr = page[300:457, 200:401].copy()            # 201 × 157
    bgr_even = bgr[:156, :198].copy()              # 198 × 156 (dělitelné 2 i 3)
    rand_bgr = rng.integers(0, 256, (83, 97, 3), dtype=np.uint8)
    save_png("bgr.png", bgr)
    save_png("bgr_even.png", bgr_even)
    save_png("rand_bgr.png", rand_bgr)

    # --- barvy
    for name in ("bgr.png", "rand_bgr.png"):
        src = cv2.imread(str(OUT / name), cv2.IMREAD_COLOR)
        out = save_png(f"gray_{name}", cv2.cvtColor(src, cv2.COLOR_BGR2GRAY))
        add("bgr2gray", input=name, output=out)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    save_png("gray.png", gray)
    rand_gray = rng.integers(0, 256, (61, 77), dtype=np.uint8)
    save_png("rand_gray.png", rand_gray)

    # --- resize INTER_AREA (obecný i celočíselný poměr, 1 i 3 kanály)
    area_cases = [
        ("bgr.png", 67, 52), ("bgr.png", 150, 128), ("bgr.png", 64, 150), ("bgr.png", 201, 100),
        ("bgr_even.png", 66, 52), ("bgr_even.png", 99, 78), ("bgr_even.png", 49, 39), ("bgr_even.png", 150, 127),
        ("gray.png", 120, 103), ("gray.png", 150, 128), ("gray.png", 33, 17),
        ("rand_gray.png", 38, 30), ("rand_gray.png", 25, 20), ("rand_bgr.png", 48, 41),
    ]
    for name, w, h in area_cases:
        src = cv2.imread(str(OUT / name), cv2.IMREAD_UNCHANGED)
        out = save_png(f"area_{Path(name).stem}_{w}x{h}.png", cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA))
        add("resize_area", input=name, width=w, height=h, output=out)
    for name, f in (("gray.png", 0.25), ("rand_gray.png", 0.25), ("bgr.png", 0.25), ("gray.png", 0.5)):
        src = cv2.imread(str(OUT / name), cv2.IMREAD_UNCHANGED)
        res = cv2.resize(src, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        out = save_png(f"areaf_{Path(name).stem}_{f}.png", res)
        add("resize_area_scale", input=name, fx=f, fy=f, output=out)

    # --- resize INTER_LINEAR (zvětšení jako v _binarise)
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    save_png("small.png", small)
    for w, h in ((201, 157), (17, 9), (40, 33), (8, 70), (25, 25), (75, 64), (200, 155), (151, 130), (209, 160)):
        out = save_png(f"linear_small_{w}x{h}.png", cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR))
        add("resize_linear", input="small.png", width=w, height=h, output=out)
    out = save_png("linear_bgr_230x170.png", cv2.resize(bgr, (230, 170), interpolation=cv2.INTER_LINEAR))
    add("resize_linear", input="bgr.png", width=230, height=170, output=out)
    out = save_png("linear_gray_261x157.png", cv2.resize(gray, (261, 157), interpolation=cv2.INTER_LINEAR))
    add("resize_linear", input="gray.png", width=261, height=157, output=out)

    # --- pyrDown
    for name in ("gray.png", "bgr.png", "rand_gray.png"):
        src = cv2.imread(str(OUT / name), cv2.IMREAD_UNCHANGED)
        out = save_png(f"pyr_{name}", cv2.pyrDown(src))
        add("pyr_down", input=name, output=out)

    # --- blur, adaptivní práh, Otsu, dělení
    for k in (5, 7, 3):
        out = save_png(f"blur{k}.png", cv2.blur(gray, (k, k)))
        add("blur", input="gray.png", k=k, output=out)
    out = save_png("blur5_rand.png", cv2.blur(rand_gray, (5, 5)))
    add("blur", input="rand_gray.png", k=5, output=out)
    for name in ("gray.png", "rand_gray.png"):
        src = cv2.imread(str(OUT / name), cv2.IMREAD_UNCHANGED)
        res = cv2.adaptiveThreshold(src, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
        out = save_png(f"adapt_{name}", res * 255)
        add("adaptive_threshold", input=name, block=31, delta=15.0, output=out, scale=255)

    otsu_inputs = {"gray.png": gray, "rand_gray.png": rand_gray}
    news_gray = cv2.cvtColor(news[60:460, 100:700], cv2.COLOR_BGR2GRAY)
    otsu_inputs["news_gray.png"] = news_gray
    save_png("news_gray.png", news_gray)
    for i in range(6):
        # málo úrovní, hodně shod – citlivé na pořadí a remízy
        img = (rng.integers(0, 4, (40, 50)) * rng.integers(20, 60)).astype(np.uint8)
        img[rng.random(img.shape) < 0.3] = 255 - i
        name = f"otsu_rand{i}.png"
        save_png(name, img)
        otsu_inputs[name] = img
    for name, img in otsu_inputs.items():
        t, _ = cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)
        add("otsu", input=name, threshold=float(t))

    bg = np.maximum(cv2.blur(gray, (7, 7)), 1)
    save_png("divisor.png", bg)
    out = save_png("divide.png", cv2.divide(gray, bg, scale=255))
    add("divide", input="gray.png", divisor="divisor.png", scale=255.0, output=out)

    # --- morfologie
    binary = (rng.random((70, 90)) < 0.08).astype(np.uint8)
    binary[20:24, 5:80] = 1
    save_png("binary.png", binary * 255)
    for kw, kh in ((3, 3), (4, 1), (5, 1), (1, 3), (6, 1)):
        k = np.ones((kh, kw), np.uint8)
        out = save_png(f"dilate_{kw}x{kh}.png", cv2.dilate(binary, k) * 255)
        add("dilate", input="binary.png", kw=kw, kh=kh, output=out, scale=255)
        out = save_png(f"erode_{kw}x{kh}.png", cv2.erode(binary, k) * 255)
        add("erode", input="binary.png", kw=kw, kh=kh, output=out, scale=255)
        rect = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        out = save_png(f"open_{kw}x{kh}.png", cv2.morphologyEx(binary, cv2.MORPH_OPEN, rect) * 255)
        add("open", input="binary.png", kw=kw, kh=kh, output=out, scale=255)

    # --- komponenty
    comp_inputs = {"binary.png": binary}
    text_bin = (gray < 128).astype(np.uint8)
    save_png("text_bin.png", text_bin * 255)
    comp_inputs["text_bin.png"] = text_bin
    big = (cv2.cvtColor(news, cv2.COLOR_BGR2GRAY)[150:750, 100:900] < 140).astype(np.uint8)
    save_png("big_bin.png", big * 255)
    comp_inputs["big_bin.png"] = big
    for name, img in comp_inputs.items():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
        assert n < 65536
        out = save_png(f"labels_{name}", labels.astype(np.uint16))
        add("components", input=name, count=int(n), labels=out, stats=stats[:, :5].astype(int).tolist(), scale=255)

    # --- konvexní obal (body float32, i duplicity a kolineární body)
    hulls = []
    for i in range(60):
        n = int(rng.integers(1, 60))
        pts = rng.integers(0, 40, (n, 2)).astype(np.float32)
        if i % 5 == 0 and n > 3:
            pts[n // 2] = pts[0]
        if i % 7 == 0:
            pts[:, 1] = 7.0  # všechny na jedné přímce
        h = cv2.convexHull(pts)
        hulls.append({"points": pts.tolist(), "hull": h.reshape(-1, 2).tolist()})
    add("convex_hull", sets=hulls)

    # --- silná čára (cv2.line, tloušťka 3)
    lines = []
    for i in range(50):
        w, h = int(rng.integers(3, 40)), int(rng.integers(3, 25))
        p0 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        if i % 9 == 0:
            p1 = p0
        mask = np.zeros((h, w), np.uint8)
        cv2.line(mask, p0, p1, color=1, thickness=3)
        lines.append({"size": [w, h], "p0": list(p0), "p1": list(p1),
                      "pixels": [[int(x), int(y)] for y, x in zip(*np.nonzero(mask))]})
    add("thick_line", sets=lines)

    # --- sloupcový blur float64
    for i, (n, k) in enumerate(((50, 17), (300, 101), (9, 3), (120, 41))):
        prof = rng.integers(0, 600, n).astype(np.float64)
        save_npy(f"prof{i}.npy", prof)
        res = cv2.blur(prof.reshape(-1, 1), (1, k)).ravel()
        add("blur_column", input=f"prof{i}.npy", k=k, output=save_npy(f"prof{i}_blur.npy", res))

    # --- numpy float32 exp/sin/cos
    x = np.concatenate([rng.uniform(-30, 30, 4000), rng.uniform(-110, 95, 500),
                        rng.uniform(-4, 4, 2000)]).astype(np.float32)
    save_npy("np_x.npy", x)
    save_npy("np_exp.npy", np.exp(x))
    ang = np.concatenate([rng.uniform(-7, 7, 3000), np.pi / 2 + rng.uniform(-0.5, 0.5, 2000)]).astype(np.float32)
    ang = (np.float32(np.pi / 2) + ang).astype(np.float32)
    save_npy("np_ang.npy", ang)
    save_npy("np_sin.npy", np.sin(ang))
    save_npy("np_cos.npy", np.cos(ang))
    add("numpy_unary", input="np_x.npy", func="exp", output="np_exp.npy")
    add("numpy_unary", input="np_ang.npy", func="sin", output="np_sin.npy")
    add("numpy_unary", input="np_ang.npy", func="cos", output="np_cos.npy")

    # --- perspektiva (výřezy řádků): getPerspectiveTransform + warpPerspective
    #     (INTER_LINEAR, BORDER_REPLICATE) i s rohy mimo obraz a silným zvětšením
    for i in range(13):
        name = ["bgr.png", "gray.png", "rand_bgr.png", "rand_gray.png"][i % 4]
        src = cv2.imread(str(OUT / name), cv2.IMREAD_UNCHANGED)
        h, w = src.shape[:2]
        if i == 12:  # malý kousek obrazu zvětšený na velký výřez
            quad = np.array([[40, 30], [47, 31], [46, 36], [39, 35]], np.float32)
            dw, dh = 150, 90
        else:
            base = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            quad = (base + rng.uniform(-0.35, 0.35, (4, 2)) * [w, h]).astype(np.float32)
            dw, dh = int(rng.integers(10, 140)), int(rng.integers(8, 90))
        dst = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], np.float32)
        m = cv2.getPerspectiveTransform(quad, dst)
        out = cv2.warpPerspective(src, m, (dw, dh), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        add("warp_perspective", input=name, src=quad.tolist(), dst=dst.tolist(),
            m=m.ravel().tolist(), width=dw, height=dh, output=save_png(f"warp{i}.png", out))

    # --- perspectiveTransform bodů float64
    sets = []
    for _ in range(80):
        m = rng.normal(size=9) * np.array([1, 0.1, 500, 0.1, 1, 300, 1e-4, 1e-4, 1])
        pts = rng.uniform(0, 3000, (4, 1, 2))
        out = cv2.perspectiveTransform(pts, m.reshape(3, 3))
        sets.append({"m": m.tolist(), "points": pts.reshape(-1, 2).tolist(),
                     "out": out.reshape(-1, 2).tolist()})
    add("perspective_transform", sets=sets)

    # --- fitLine DIST_L2 (účaří řádků)
    sets = []
    for _ in range(100):
        n = int(rng.integers(1, 30))
        x = np.sort(rng.uniform(0, 3000, n))
        y = rng.uniform(0, 3000) + rng.uniform(-0.2, 0.2) * x + rng.normal(size=n) * 3
        pts = np.stack([x, y], 1).astype(np.float32)
        line = cv2.fitLine(pts.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        sets.append({"points": pts.tolist(), "line": line.tolist()})
    add("fit_line", sets=sets)

    # --- resize INTER_AREA se zvětšením (nízké řádky na výšku 40) a jen vodorovný LINEAR
    for name, w, h in (("gray.png", 150, 200), ("bgr.png", 230, 180), ("rand_gray.png", 50, 90),
                       ("bgr.png", 100, 300)):
        src = cv2.imread(str(OUT / name), cv2.IMREAD_UNCHANGED)
        out = save_png(f"area_{Path(name).stem}_{w}x{h}.png",
                       cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA))
        add("resize_area", input=name, width=w, height=h, output=out)
    out = save_png("linear_gray_261x157_h.png",
                   cv2.resize(gray, (261, gray.shape[0]), interpolation=cv2.INTER_LINEAR))
    add("resize_linear", input="gray.png", width=261, height=int(gray.shape[0]), output=out)

    # --- numpy.percentile nad uint8 (kontrast, prosvítání)
    sets = []
    for i in range(40):
        n = int(rng.integers(1, 500))
        levels = int(rng.integers(2, 257))
        a = rng.integers(0, levels, n).astype(np.uint8)
        qs = [0.5, 3.0, 50.0, 90.0, 95.0, float(rng.uniform(0, 100))]
        sets.append({"values": a.tolist(), "q": qs, "out": [float(np.percentile(a, q)) for q in qs]})
    add("percentile_u8", sets=sets)

    meta = {"opencv": cv2.__version__, "numpy": np.__version__, "cases": cases}
    (OUT / "cases.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"{len(cases)} případů, {total / 1024:.0f} kB")


if __name__ == "__main__":
    main()
