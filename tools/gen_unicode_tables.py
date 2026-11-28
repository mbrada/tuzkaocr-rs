"""Vygeneruje src/py/tables.rs: vlastnosti znaků, jak je vidí metody `str` v Pythonu.

Upstream rozhoduje o znacích přes `str.isalpha()`, `isdigit()`, `isupper()`, `casefold()`,
`split()` a regulární výrazy `re` (`\\w`, `\\d`). Rust `char::is_alphabetic()` apod. stojí
na jiných vlastnostech Unicode (např. Alphabetic místo kategorie L*), takže port používá
tabulky vygenerované přímo z Pythonu. Spouštět stejnou verzí Pythonu, jakou běží upstream
(3.12, Unicode 15.0):

    uv run --no-project --python 3.12 python tools/gen_unicode_tables.py
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "src" / "py" / "tables.rs"
MAX = sys.maxunicode + 1


def ranges(pred) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for cp in range(MAX):
        hit = pred(chr(cp))
        if hit and start is None:
            start = cp
        elif not hit and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, MAX - 1))
    return out


def table(name: str, doc: str, pred) -> str:
    rs = ranges(pred)
    body = "\n".join(
        "    " + " ".join(f"(0x{a:X}, 0x{b:X})," for a, b in rs[i:i + 6])
        for i in range(0, len(rs), 6)
    )
    return f"/// {doc}\npub(super) static {name}: [(u32, u32); {len(rs)}] = [\n{body}\n];\n"


def casefold_table() -> str:
    # Jen znaky, u kterých se casefold() liší od lower(); jinak stačí char::to_lowercase.
    rows = []
    for cp in range(MAX):
        c = chr(cp)
        if c.casefold() != c.lower():
            rows.append((cp, c.casefold()))
    body = "\n".join(
        f"    (0x{cp:X}, \"{''.join(f'\\u{{{ord(ch):X}}}' for ch in folded)}\"),"
        for cp, folded in rows
    )
    return ("/// Znaky, jejichž `str.casefold()` se liší od `str.lower()`.\n"
            f"pub(super) static CASEFOLD: [(u32, &str); {len(rows)}] = [\n{body}\n];\n")


def check_decimal_runs() -> None:
    # py::decimal_value počítá hodnotu z pozice v řadě; Unicode zaručuje řady 0–9
    for a, b in ranges(str.isdecimal):
        for cp in range(a, b + 1):
            assert unicodedata.decimal(chr(cp)) == (cp - a) % 10, hex(cp)


def main() -> None:
    check_decimal_runs()
    parts = [
        "// Vygenerováno skriptem tools/gen_unicode_tables.py "
        f"(Python {sys.version.split()[0]}, Unicode {unicodedata.unidata_version}). Neupravovat ručně.\n",
        table("ALPHA", "`str.isalpha()`: kategorie Lu, Ll, Lt, Lm, Lo.", str.isalpha),
        table("DECIMAL", "`str.isdecimal()`: kategorie Nd (`\\d` v `re`).", str.isdecimal),
        table("DIGIT", "`str.isdigit()`: Numeric_Type Digit nebo Decimal.", str.isdigit),
        table("NUMERIC", "`str.isnumeric()`.", str.isnumeric),
        table("UPPER", "`str.isupper()` pro jeden znak (odvozená vlastnost Uppercase).",
              lambda c: c.isupper()),
        table("SPACE", "`str.isspace()` (bílé znaky pro `split()` a `strip()`).", str.isspace),
        casefold_table(),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"zapsáno {OUT}")


if __name__ == "__main__":
    main()
