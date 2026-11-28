"""Vygeneruje syntetické „naskenované“ stránky pro referenční testy.

Stránky jsou deterministické (pevný seed) a licenčně čisté: text je z vlastní hlavy,
fonty jsou systémové (EB Garamond, DejaVu Serif). Výsledné PNG se commitují do
tests/fixtures/pages, takže fonty jsou potřeba jen při regeneraci.

    uv run --no-project --with pillow --with numpy python tools/make_pages.py tests/fixtures/pages
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = {
    "garamond": "/usr/share/fonts/truetype/ebgaramond/EBGaramond12-Regular.ttf",
    "dejavu": "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
}

TEXT = (
    "Na samém kraji města stál starý mlýn, k němuž vedla úzká cesta mezi vrbami. "
    "Mlynář byl člověk přísný, ale spravedlivý; každé ráno vstával před svítáním, "
    "obcházel náhon a poslouchal, jak voda šumí pod kolem. V zimě, když řeka zamrzla, "
    "sedávala celá rodina u kamen a dědeček vyprávěl o časech, kdy se ještě jezdilo "
    "do Brna na trh s obilím. Děti poslouchaly s otevřenými ústy a ptaly se na loupežníky, "
    "na vodníka i na to, proč má mlýnské kolo právě dvaadvacet lopatek. Roku 1847 přišla "
    "velká povodeň, která strhla most i polovinu zahrady; škoda činila přes 300 zlatých. "
    "Teprve po letech se podařilo vše opravit, a to jen díky pomoci sousedů z Ořechova, "
    "Žabovřesk a Řečkovic. Čtenáři nechť prominou, že se zde nezmiňujeme o všech "
    "podrobnostech — kronika z té doby je neúplná a mnohé listy jsou dávno ztraceny."
)


def wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_page(font_path: str, size_px: int, columns: int, seed: int,
                width: int = 1500, height: int = 2100) -> Image.Image:
    rng = random.Random(seed)
    page = Image.new("L", (width, height), 236)
    draw = ImageDraw.Draw(page)
    title_font = ImageFont.truetype(font_path, int(size_px * 1.9))
    font = ImageFont.truetype(font_path, size_px)

    margin = 120
    draw.text((margin, margin), "O starém mlýně", font=title_font, fill=25)
    top = margin + int(size_px * 3.5)
    gutter = 70
    col_w = (width - 2 * margin - (columns - 1) * gutter) // columns
    line_h = int(size_px * 1.45)
    paragraphs = [TEXT, TEXT[::-1].split(". ", 1)[0][::-1] + ". " + TEXT[:400]]
    for col in range(columns):
        x0 = margin + col * (col_w + gutter)
        y = top
        for paragraph in paragraphs:
            for line in wrap(draw, paragraph, font, col_w):
                if y + line_h > height - margin:
                    break
                draw.text((x0 + rng.randint(-1, 1), y), line, font=font, fill=rng.randint(15, 45))
                y += line_h
            y += line_h // 2

    page = page.rotate(rng.uniform(-0.8, 0.8), resample=Image.BICUBIC, fillcolor=236)
    page = page.filter(ImageFilter.GaussianBlur(0.6))
    # Řídké skvrny místo plošného šumu: drží PNG malé a pořád ruší binarizaci.
    gen = np.random.default_rng(seed)
    noise = np.where(gen.random((height, width)) < 0.01,
                     gen.choice([-60.0, -30.0, 20.0], (height, width)), 0.0)
    arr = np.clip(np.asarray(page, dtype=np.float32) + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, np.clip(arr.astype(np.int16) - 4, 0, 255).astype(np.uint8),
                    np.clip(arr.astype(np.int16) - 14, 0, 255).astype(np.uint8)], axis=-1)
    return Image.fromarray(rgb, "RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("synth-garamond-1col", "garamond", 34, 1, 11),
        ("synth-dejavu-2col", "dejavu", 25, 2, 12),
    ]
    for name, font, size, columns, seed in specs:
        render_page(FONTS[font], size, columns, seed).save(args.out_dir / f"{name}.png", optimize=True)
        print(f"{name}.png")


if __name__ == "__main__":
    main()
