//! Sémantika Pythonu, na které závisí výstupy upstreamu: metody `str` (`isalpha`, `isdigit`,
//! `isupper`, `casefold`, `split`, `strip`), třídy znaků `re` a vestavěné `sum()` pro
//! `float` (od Pythonu 3.12 kompenzované sčítání).
//!
//! Vlastnosti znaků jsou z tabulek vygenerovaných z Pythonu 3.12 (Unicode 15.0) skriptem
//! `tools/gen_unicode_tables.py`, protože Rust `char::is_alphabetic()` apod. používá jiné
//! vlastnosti Unicode (např. římské číslice `Ⅻ` jsou pro Rust písmena, pro Python ne).

#[rustfmt::skip] // generovaný soubor, tools/gen_unicode_tables.py
mod tables;

fn contains(table: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    table
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `str.isalpha()` pro jeden znak (kategorie L*).
pub fn is_alpha(c: char) -> bool {
    contains(&tables::ALPHA, c)
}

/// `str.isdecimal()` pro jeden znak (kategorie Nd, `\d` v `re`).
pub fn is_decimal(c: char) -> bool {
    contains(&tables::DECIMAL, c)
}

/// Hodnota desítkové číslice kategorie Nd (`int()` v Pythonu přijme kteroukoli).
/// Číslice Nd tvoří v Unicode souvislé řady 0–9, takže stačí pozice v řadě.
pub fn decimal_value(c: char) -> Option<u32> {
    let cp = c as u32;
    tables::DECIMAL.iter().find(|&&(lo, hi)| lo <= cp && cp <= hi).map(|&(lo, _)| (cp - lo) % 10)
}

/// `str.isdigit()` pro jeden znak.
pub fn is_digit(c: char) -> bool {
    contains(&tables::DIGIT, c)
}

/// `str.isnumeric()` pro jeden znak.
pub fn is_numeric(c: char) -> bool {
    contains(&tables::NUMERIC, c)
}

/// `str.isalnum()` pro jeden znak.
pub fn is_alnum(c: char) -> bool {
    is_alpha(c) || is_numeric(c)
}

/// `str.isupper()` pro jeden znak.
pub fn is_upper(c: char) -> bool {
    contains(&tables::UPPER, c)
}

/// `str.isspace()` pro jeden znak.
pub fn is_space(c: char) -> bool {
    contains(&tables::SPACE, c)
}

/// Znak třídy `[^\W\d_]` v `re` (písmeno nebo číselný znak, který není desítková číslice).
pub fn is_word_letter(c: char) -> bool {
    is_alnum(c) && !is_decimal(c) && c != '_'
}

/// `str.casefold()`.
pub fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match tables::CASEFOLD.binary_search_by_key(&(c as u32), |&(cp, _)| cp) {
            Ok(i) => out.push_str(tables::CASEFOLD[i].1),
            Err(_) => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// `str.split()` bez argumentů (dělení podle bílých znaků Pythonu, prázdné části vynechá).
pub fn split(s: &str) -> impl Iterator<Item = &str> {
    s.split(is_space).filter(|p| !p.is_empty())
}

/// `str.strip()` bez argumentů.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// Vestavěné `sum()` nad čísly `float` v Pythonu 3.12+ (Neumaierovo kompenzované sčítání,
/// začíná celočíselnou nulou). Prázdný vstup dává 0.
pub fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = values.into_iter();
    let Some(first) = it.next() else { return 0.0 };
    let mut total = 0.0 + first;
    let mut comp = 0.0f64;
    for x in it {
        let t = total + x;
        if total.abs() >= x.abs() {
            comp += (total - t) + x;
        } else {
            comp += (x - t) + total;
        }
        total = t;
    }
    if comp != 0.0 && comp.is_finite() {
        total += comp;
    }
    total
}

/// `statistics.median` nad celými čísly.
pub fn median_i64(values: &mut [i64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    let n = values.len();
    Some(if n % 2 == 1 { values[n / 2] as f64 } else { (values[n / 2 - 1] + values[n / 2]) as f64 / 2.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_classes() {
        assert!(is_alpha('ž') && is_alpha('Ω') && !is_alpha('Ⅻ') && !is_alpha('1'));
        assert!('Ⅻ'.is_alphabetic());
        assert!(is_digit('²') && !is_decimal('²') && is_decimal('٣'));
        assert!(is_numeric('½') && !is_digit('½'));
        assert!(is_upper('Ž') && !is_upper('ǅ') && !is_upper('ž'));
        assert!(is_space('\u{1f}') && is_space('\u{a0}') && !is_space('\u{200b}'));
        assert!(is_word_letter('ř') && is_word_letter('²') && !is_word_letter('7') && !is_word_letter('_'));
        assert_eq!(decimal_value('7'), Some(7));
        assert_eq!(decimal_value('٣'), Some(3));
        assert_eq!(decimal_value('x'), None);
        assert!(tables::DECIMAL.iter().all(|&(lo, hi)| (hi - lo + 1) % 10 == 0));
    }

    #[test]
    fn casefold_matches_python() {
        assert_eq!(casefold("Straße ſ ΣΑΣ ﬁ İ"), "strasse s σασ fi i\u{307}");
        assert_eq!(casefold("Žluťoučký KŮŇ"), "žluťoučký kůň");
    }

    #[test]
    fn python_sum() {
        assert_eq!(sum([0.1, 0.2, 0.3]), 0.6);
        assert_eq!(sum([1e16, 1.0, -1e16]), 1.0);
        assert_eq!(sum(std::iter::empty()), 0.0);
        assert_eq!(sum([-0.0]).to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn split_strip() {
        assert_eq!(split(" a\u{1c}b  c\n").collect::<Vec<_>>(), ["a", "b", "c"]);
        assert_eq!(strip("\u{1f} x \u{3000}"), "x");
    }
}
