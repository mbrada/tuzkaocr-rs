//! Čtení archivů ZIP (`.npz`, doménové balíčky `.tpack`): centrální adresář včetně zip64,
//! metody stored a deflate, kontrola CRC32. Názvy bez příznaku UTF-8 se dekódují z CP437
//! jako v Pythonu (`zipfile`).

use std::io::Read;

/// Položka centrálního adresáře.
#[derive(Clone, Debug)]
pub(crate) struct ZipEntry {
    pub name: String,
    method: u16,
    flags: u16,
    crc32: u32,
    compressed_size: u64,
    pub size: u64,
    local_offset: u64,
    /// Horních 16 bitů: unixová práva a typ souboru.
    pub external_attr: u32,
}

impl ZipEntry {
    /// `ZipInfo.is_dir()`.
    pub fn is_dir(&self) -> bool {
        self.name.ends_with('/')
    }

    /// Symbolický odkaz podle unixového typu souboru v `external_attr`.
    pub fn is_symlink(&self) -> bool {
        (self.external_attr >> 16) & 0o170000 == 0o120000
    }
}

fn u16_at(b: &[u8], i: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?))
}

fn u64_at(b: &[u8], i: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(i..i + 8)?.try_into().ok()?))
}

/// Horní polovina kódové stránky 437 (jak ji používá `zipfile`).
const CP437_HIGH: &str = "ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜ¢£¥₧ƒáíóúñÑªº¿⌐¬½¼¡«»░▒▓│┤╡╢╖╕╣║╗╝╜╛┐└┴┬├─┼╞╟╚╔╩╦╠═╬╧╨╤╥╙╘╒╓╫╪┘┌█▄▌▐▀αßΓπΣσµτΦΘΩδ∞φε∩≡±≥≤⌠⌡÷≈°∙·√ⁿ²■\u{a0}";

fn decode_name(raw: &[u8], utf8: bool) -> Result<String, String> {
    if utf8 {
        return String::from_utf8(raw.to_vec()).map_err(|_| "název položky není UTF-8".into());
    }
    let high: Vec<char> = CP437_HIGH.chars().collect();
    Ok(raw.iter().map(|&b| if b < 0x80 { char::from(b) } else { high[usize::from(b - 0x80)] }).collect())
}

/// Položky centrálního adresáře v pořadí archivu.
pub(crate) fn entries(b: &[u8]) -> Result<Vec<ZipEntry>, String> {
    const EOCD: u32 = 0x0605_4b50;
    let bad = || "poškozený zip".to_string();
    if b.len() < 22 {
        return Err(bad());
    }
    let start = b.len().saturating_sub(22 + 65535);
    let eocd = (start..=b.len() - 22).rev().find(|&i| u32_at(b, i) == Some(EOCD)).ok_or_else(bad)?;
    let mut count = u64::from(u16_at(b, eocd + 10).ok_or_else(bad)?);
    let mut offset = u64::from(u32_at(b, eocd + 16).ok_or_else(bad)?);
    if offset == 0xFFFF_FFFF || count == 0xFFFF {
        // zip64: lokátor těsně před EOCD ukazuje na zip64 EOCD
        let loc = eocd.checked_sub(20).ok_or_else(bad)?;
        if u32_at(b, loc) != Some(0x0706_4b50) {
            return Err(bad());
        }
        let rec = usize::try_from(u64_at(b, loc + 8).ok_or_else(bad)?).map_err(|_| bad())?;
        count = u64_at(b, rec + 32).ok_or_else(bad)?;
        offset = u64_at(b, rec + 48).ok_or_else(bad)?;
    }
    let mut out = Vec::new();
    let mut p = usize::try_from(offset).map_err(|_| bad())?;
    for _ in 0..count {
        if u32_at(b, p) != Some(0x0201_4b50) {
            return Err(bad());
        }
        let flags = u16_at(b, p + 8).ok_or_else(bad)?;
        let method = u16_at(b, p + 10).ok_or_else(bad)?;
        let crc32 = u32_at(b, p + 16).ok_or_else(bad)?;
        let mut compressed_size = u64::from(u32_at(b, p + 20).ok_or_else(bad)?);
        let mut size = u64::from(u32_at(b, p + 24).ok_or_else(bad)?);
        let name_len = usize::from(u16_at(b, p + 28).ok_or_else(bad)?);
        let extra_len = usize::from(u16_at(b, p + 30).ok_or_else(bad)?);
        let comment_len = usize::from(u16_at(b, p + 32).ok_or_else(bad)?);
        let external_attr = u32_at(b, p + 38).ok_or_else(bad)?;
        let mut local_offset = u64::from(u32_at(b, p + 42).ok_or_else(bad)?);
        let raw_name = b.get(p + 46..p + 46 + name_len).ok_or_else(bad)?;
        let name = decode_name(raw_name, flags & 0x800 != 0)?;
        let extra = b.get(p + 46 + name_len..p + 46 + name_len + extra_len).ok_or_else(bad)?;
        let mut e = 0;
        while e + 4 <= extra.len() {
            let id = u16_at(extra, e).ok_or_else(bad)?;
            let len = usize::from(u16_at(extra, e + 2).ok_or_else(bad)?);
            if id == 1 {
                let mut q = e + 4;
                for field in [&mut size, &mut compressed_size, &mut local_offset] {
                    if *field == 0xFFFF_FFFF {
                        *field = u64_at(extra, q).ok_or_else(bad)?;
                        q += 8;
                    }
                }
            }
            e += 4 + len;
        }
        out.push(ZipEntry { name, method, flags, crc32, compressed_size, size, local_offset, external_attr });
        p += 46 + name_len + extra_len + comment_len;
    }
    Ok(out)
}

/// Rozbalená data položky (stored nebo deflate) se zkontrolovaným CRC32.
pub(crate) fn read(b: &[u8], entry: &ZipEntry) -> Result<Vec<u8>, String> {
    let bad = || format!("{}: poškozený zip", entry.name);
    if entry.flags & 1 != 0 {
        return Err(format!("{}: šifrované položky nejsou podporované", entry.name));
    }
    let l = usize::try_from(entry.local_offset).map_err(|_| bad())?;
    if u32_at(b, l) != Some(0x0403_4b50) {
        return Err(bad());
    }
    let start =
        l + 30 + usize::from(u16_at(b, l + 26).ok_or_else(bad)?) + usize::from(u16_at(b, l + 28).ok_or_else(bad)?);
    let len = usize::try_from(entry.compressed_size).map_err(|_| bad())?;
    let raw = b.get(start..start + len).ok_or_else(bad)?;
    let size = usize::try_from(entry.size).map_err(|_| bad())?;
    let data = match entry.method {
        0 => raw.to_vec(),
        8 => {
            let mut out = Vec::with_capacity(size);
            flate2::read::DeflateDecoder::new(raw)
                .take(entry.size + 1)
                .read_to_end(&mut out)
                .map_err(|e| format!("{}: {e}", entry.name))?;
            out
        }
        m => return Err(format!("{}: metoda komprese {m} není podporovaná (jen stored a deflate)", entry.name)),
    };
    if data.len() != size {
        return Err(format!("{}: nesedí velikost rozbalených dat", entry.name));
    }
    if crc32fast::hash(&data) != entry.crc32 {
        return Err(format!("{}: nesedí CRC32", entry.name));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cp437_names() {
        assert_eq!(decode_name(b"abc", false).unwrap(), "abc");
        assert_eq!(decode_name(&[0x80, 0xE1, 0xFF], false).unwrap(), "Çß\u{a0}");
        assert_eq!(CP437_HIGH.chars().count(), 128);
        assert!(decode_name(&[0xC3, 0x28], true).is_err());
    }
}
