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
    "garamond-bold": "/usr/share/fonts/truetype/ebgaramond/EBGaramond12-Bold.ttf",
    "dejavu": "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "dejavu-bold": "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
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


def _scan_finish(page: Image.Image, seed: int, paper: int) -> Image.Image:
    """Lehké pootočení, rozmazání a řídké skvrny; výsledek zůstává šedotónový (menší PNG)."""
    rng = random.Random(seed)
    page = page.rotate(rng.uniform(-0.5, 0.5), resample=Image.BICUBIC, fillcolor=paper)
    page = page.filter(ImageFilter.GaussianBlur(0.6))
    gen = np.random.default_rng(seed)
    w, h = page.size
    noise = np.where(gen.random((h, w)) < 0.006, gen.choice([-60.0, -30.0, 20.0], (h, w)), 0.0)
    arr = np.clip(np.asarray(page, dtype=np.float32) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "L")


def _column_text(draw, x0, y, y_max, width, font, line_h, paragraphs, rng) -> int:
    for paragraph in paragraphs:
        for line in wrap(draw, paragraph, font, width):
            if y + line_h > y_max:
                return y
            draw.text((x0, y), line, font=font, fill=rng.randint(15, 45))
            y += line_h
        y += line_h // 3
    return y


def render_news(seed: int, width: int = 1500, height: int = 2100) -> Image.Image:
    """Novinová stránka: velký titulek, řádek s datem, linky, tři sloupce se svislými linkami
    a vodorovná linka mezi články v prostředním sloupci (velký text, linky, pořadí čtení)."""
    rng = random.Random(seed)
    paper = 232
    page = Image.new("L", (width, height), paper)
    draw = ImageDraw.Draw(page)
    margin = 90
    masthead = ImageFont.truetype(FONTS["dejavu-bold"], 120)
    small = ImageFont.truetype(FONTS["dejavu"], 20)
    head = ImageFont.truetype(FONTS["dejavu-bold"], 30)
    body = ImageFont.truetype(FONTS["dejavu"], 21)

    title = "Moravský věstník"
    tw = draw.textlength(title, font=masthead)
    draw.text(((width - tw) / 2, margin), title, font=masthead, fill=20)
    y = margin + 165
    draw.line([(margin, y), (width - margin, y)], fill=30, width=2)
    y += 12
    draw.text((margin, y), "Ročník XII.", font=small, fill=30)
    date = "V Brně, v sobotu dne 3. května 1899"
    draw.text(((width - draw.textlength(date, font=small)) / 2, y), date, font=small, fill=30)
    price = "Číslo 18. Cena 4 kr."
    draw.text((width - margin - draw.textlength(price, font=small), y), price, font=small, fill=30)
    y += 38
    draw.line([(margin, y), (width - margin, y)], fill=25, width=5)
    top = y + 30

    gutter = 46
    columns = 3
    col_w = (width - 2 * margin - (columns - 1) * gutter) // columns
    line_h = int(21 * 1.42)
    bottom = height - margin
    headings = ["Z městské rady", "Povodeň na Svratce", "Drobné zprávy"]
    texts = [TEXT, TEXT[300:] + " " + TEXT[:300], TEXT[150:] + " " + TEXT[:150]]
    for col in range(columns):
        x0 = margin + col * (col_w + gutter)
        if col:
            gx = x0 - gutter // 2
            draw.line([(gx, top), (gx, bottom)], fill=40, width=2)
        draw.text((x0, top), headings[col], font=head, fill=20)
        y = top + 52
        sentences = texts[col].split(". ")
        paras = [". ".join(sentences[:4]) + ".", ". ".join(sentences[4:]), texts[col]]
        if col == 1:
            y = _column_text(draw, x0, y, top + 900, col_w, body, line_h, paras[:2], rng)
            y += 14
            draw.line([(x0 + 40, y), (x0 + col_w - 40, y)], fill=30, width=3)
            y += 24
            draw.text((x0, y), "Divadlo", font=head, fill=20)
            y += 52
        _column_text(draw, x0, y, bottom, col_w, body, line_h, paras if col != 1 else paras[1:], rng)
    return _scan_finish(page, seed, paper)


def render_spread(seed: int, width: int = 2600, height: int = 1800) -> Image.Image:
    """Dvojstrana: dvě stránky vedle sebe s prázdným hřbetem uprostřed (dělení stránky)."""
    rng = random.Random(seed)
    paper = 228
    page = Image.new("L", (width, height), paper)
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONTS["garamond"], 30)
    head = ImageFont.truetype(FONTS["garamond-bold"], 44)
    line_h = int(30 * 1.4)
    half = width // 2
    margin, inner = 110, 150
    for side in range(2):
        x0 = side * half + (margin if side == 0 else inner)
        col_w = half - margin - inner
        y = margin
        if side == 0:
            draw.text((x0, y), "Kapitola I.", font=head, fill=25)
            y += 80
        paras = [TEXT[side * 200:] + " " + TEXT[:side * 200], TEXT]
        _column_text(draw, x0, y, height - margin - 60, col_w, font, line_h, paras, rng)
        number = str(14 + side)
        nx = x0 + (col_w - draw.textlength(number, font=font)) / 2
        draw.text((nx, height - margin - 20), number, font=font, fill=35)
    # tmavší stín ve hřbetu, jak ho dělá skener
    shade = np.asarray(page, dtype=np.float32)
    xs = np.arange(width, dtype=np.float32)
    shade -= 18.0 * np.exp(-((xs - half) / 40.0) ** 2)[None, :]
    page = Image.fromarray(np.clip(shade, 0, 255).astype(np.uint8), "L")
    return _scan_finish(page, seed, paper)


VERSO = (
    "Když se v pondělí ráno rozezněly zvony, sešli se rychtáři v hostinci pod lípou "
    "a radili se, kolik dříví bude třeba na novou lávku. Kovář slíbil železné kramle, "
    "tesař trámy a hostinský pivo pro všechny, kdo přiloží ruku k dílu. Práce šla "
    "rychle, neboť počasí přálo a nikdo se nechtěl dát zahanbit před ostatními."
)


def render_showthrough(seed: int, width: int = 1100, height: int = 1400) -> Image.Image:
    """Stránka s prosvítajícím zrcadlovým textem z rubu: slabé řádky mezi odstavci a pod
    textem, slabá slova za koncem odstavců (zahození celých řádků i slov na okraji)."""
    rng = random.Random(seed)
    paper = 230
    font = ImageFont.truetype(FONTS["garamond"], 30)
    line_h = int(30 * 1.5)
    margin = 100
    col_w = width - 2 * margin

    # rub: běžný text na stejných účařích, který se pak zrcadlí a ztlumí
    verso = Image.new("L", (width, height), 255)
    vdraw = ImageDraw.Draw(verso)
    y = margin
    for line in wrap(vdraw, (VERSO + " ") * 4, font, col_w):
        if y + line_h > height - margin:
            break
        vdraw.text((margin, y), line, font=font, fill=0)
        y += line_h
    verso = verso.transpose(Image.FLIP_LEFT_RIGHT)

    # líc; rub je vidět v prázdných řádcích a pod textem, za koncem prvního a posledního
    # odstavce silněji. Za druhým odstavcem je světlá poznámka tužkou.
    page = Image.new("L", (width, height), paper)
    draw = ImageDraw.Draw(page)
    strength = np.zeros((height, width), dtype=np.float32)
    y = margin
    paragraphs = [TEXT[:330], TEXT[330:640], TEXT[640:]]
    for k, paragraph in enumerate(paragraphs):
        lines = wrap(draw, paragraph, font, col_w)
        for j, line in enumerate(lines):
            draw.text((margin, y), line, font=font, fill=rng.randint(20, 40))
            if j == len(lines) - 1:
                end = int(margin + draw.textlength(line + " ", font=font))
                if k == 1:
                    draw.text((end, y), "viz list 12", font=font, fill=150)
                else:
                    strength[y:y + line_h, end:] = 120.0 if k == 0 else 160.0
            y += line_h
        strength[y:y + line_h, :] = 62.0
        y += line_h
    strength[y:, :] = 62.0
    recto = np.asarray(page, dtype=np.float32)
    ink = 1.0 - np.asarray(verso, dtype=np.float32) / 255.0
    mixed = np.minimum(recto, paper - strength * ink)
    return _scan_finish(Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8), "L"), seed, paper)


def render_faded(seed: int, width: int = 1100, height: int = 1400) -> Image.Image:
    """Vybledlá stránka se světlým inkoustem (kontrast stránky `on`/`auto`)."""
    rng = random.Random(seed)
    paper = 214
    page = Image.new("L", (width, height), paper)
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONTS["dejavu"], 24)
    head = ImageFont.truetype(FONTS["dejavu-bold"], 34)
    line_h = int(24 * 1.45)
    margin = 100
    draw.text((margin, margin), "Kronika obce", font=head, fill=150)
    y = margin + 70
    for line in wrap(draw, TEXT + " " + TEXT[:500], font, width - 2 * margin):
        if y + line_h > height - margin:
            break
        draw.text((margin, y), line, font=font, fill=rng.randint(140, 160))
        y += line_h
    return _scan_finish(page, seed, paper)


JUSTIFIED = (
    "Když se na jaře roku 1902 začalo s opravou kostelní věže, sešli se všichni měšťané "
    "na náměstí a dlouho se radili, kdo ponese náklady. Starosta navrhoval, aby se peníze "
    "vybraly od jednotlivých cechů, kdežto farář doporučoval veřejnou sbírku. Nakonec "
    "zvítězil návrh obecního písaře, který spočítal, že celková oprava v letech 1902-1903 "
    "bude stát přibližně čtyřicet tisíc korun a že polovinu uhradí zemský výbor. Stavební "
    "práce převzal mistr "
    "zednický z Brna-Žabovřesk, osvědčený řemeslník, jenž předtím opravoval také radnici "
    "a několik měšťanských domů v Křenové ulici."
)

JUSTIFIED_2 = (
    "Po dokončení stavby uspořádali obyvatelé slavnost, při níž zazněly nové zvony a "
    "dětský pěvecký sbor přednesl několik písní. Kronikář zaznamenal, že se slavnosti "
    "zúčastnilo nejméně dva tisíce lidí, mezi nimi i hosté z Brna, Olomouce a Kroměříže, "
    "a že večerní ohňostroj byl vidět až z protějších kopců nad řekou Svratkou."
)

STANZA = ["Zvony zvoní nad městem,", "nad střechami a věží,", "ať se každý potěší."]

_VOWELS = set("aeiouyáéíóúůýěAEIOUYÁÉÍÓÚŮÝĚ")


def _split_points(word: str) -> list[int]:
    """Místa pro rozdělení slova: za samohláskou před souhláskou (aspoň 3 znaky z každé
    strany), u složenin za spojovníkem."""
    points = [i + 1 for i, c in enumerate(word) if c == "-" and 2 <= i < len(word) - 3]
    if any(c.isdigit() for c in word):
        return points
    core = word.rstrip(".,;:")
    for i in range(3, len(core) - 2):
        if core[i - 1] in _VOWELS and core[i] not in _VOWELS and core[i].isalpha():
            points.append(i)
    return sorted(set(points))


def _justified_lines(draw, text: str, font, width: int, indent: int) -> list[tuple[list[str], int]]:
    """Řádky odstavce (slova, odsazení) s dělením slov na konci řádku."""
    words = text.split()
    space = draw.textlength(" ", font=font)
    lines: list[tuple[list[str], int]] = []
    current: list[str] = []
    offset = indent
    while words:
        word = words.pop(0)
        trial = " ".join(current + [word])
        if draw.textlength(trial, font=font) + offset <= width:
            current.append(word)
            continue
        rest = width - offset - (draw.textlength(" ".join(current), font=font) + space if current else 0)
        for k in reversed(_split_points(word)):
            head = word[:k] if word[k - 1] == "-" else word[:k] + "-"
            if draw.textlength(head, font=font) <= rest:
                current.append(head)
                words.insert(0, word[k:])
                break
        else:
            words.insert(0, word)
        lines.append((current, offset))
        current, offset = [], 0
    if current:
        lines.append((current, offset))
    return lines


def render_justified(seed: int, width: int = 1100, height: int = 1500) -> Image.Image:
    """Odstavce zarovnané do bloku s dělením slov a odsazením prvního řádku, nadpis a sloka
    na střed, podpis vpravo, živé záhlaví a číslo stránky (styly a dělení v ALTO, role)."""
    rng = random.Random(seed)
    paper = 232
    page = Image.new("L", (width, height), paper)
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONTS["dejavu"], 26)
    small = ImageFont.truetype(FONTS["dejavu"], 20)
    head = ImageFont.truetype(FONTS["dejavu-bold"], 40)
    line_h = int(26 * 1.5)

    def centered(y, text, f, fill):
        draw.text(((width - draw.textlength(text, font=f)) / 2, y), text, font=f, fill=fill)

    centered(55, "KRONIKA MĚSTA BRNA", small, 60)
    centered(140, "Kapitola třetí", head, 25)
    y = 230
    # okraje odstavců zvolené tak, aby se na koncích řádků dělila slova (i „1902-1903“)
    for paragraph, margin in ((JUSTIFIED, 156), (JUSTIFIED_2, 150)):
        col_w = width - 2 * margin
        lines = _justified_lines(draw, paragraph, font, col_w, indent=45)
        for j, (words, offset) in enumerate(lines):
            x = margin + offset
            last = j == len(lines) - 1
            widths = [draw.textlength(w, font=font) for w in words]
            gap = draw.textlength(" ", font=font)
            if not last and len(words) > 1:
                gap = (col_w - offset - sum(widths)) / (len(words) - 1)
            fill = rng.randint(15, 40)
            for w, wd in zip(words, widths):
                draw.text((x, y), w, font=font, fill=fill)
                x += wd + gap
            y += line_h
        y += line_h // 2
        if paragraph is JUSTIFIED:
            y += line_h // 2
            for verse in STANZA:
                centered(y, verse, font, rng.randint(15, 40))
                y += line_h
            y += line_h
    y += line_h
    for text in ("V Brně dne 12. března 1903", "Jan Novák, kronikář"):
        draw.text((width - 150 - draw.textlength(text, font=font), y), text, font=font,
                  fill=rng.randint(15, 40))
        y += line_h
    centered(height - 90, "37", small, 40)
    return _scan_finish(page, seed, paper)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--only", nargs="*", help="vygeneruje jen zadané stránky")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pages = {
        "synth-garamond-1col": lambda: render_page(FONTS["garamond"], 34, 1, 11),
        "synth-dejavu-2col": lambda: render_page(FONTS["dejavu"], 25, 2, 12),
        "synth-news-3col": lambda: render_news(13),
        "synth-spread": lambda: render_spread(14),
        "synth-showthrough": lambda: render_showthrough(15),
        "synth-faded": lambda: render_faded(16),
        "synth-justified": lambda: render_justified(17),
    }
    for name, render in pages.items():
        if args.only and name not in args.only:
            continue
        render().save(args.out_dir / f"{name}.png", optimize=True)
        print(f"{name}.png")


if __name__ == "__main__":
    main()
