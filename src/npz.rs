//! Čtení archivů `.npz` (zip s poli `.npy`) bez komprese, jak je ukládá `np.savez`.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Error, Result};

/// Pole z `.npy`: popis typu (`descr`), tvar a surová data v pořadí C.
#[derive(Clone, Debug)]
pub(crate) struct NpyArray {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl NpyArray {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    fn check(&self, descr: &[&str]) -> std::result::Result<(), String> {
        if descr.contains(&self.descr.as_str()) {
            Ok(())
        } else {
            Err(format!("čekám typ {descr:?}, je {}", self.descr))
        }
    }

    pub fn f32s(&self) -> std::result::Result<Vec<f32>, String> {
        self.check(&["<f4"])?;
        Ok(self.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bajty"))).collect())
    }

    pub fn i8s(&self) -> std::result::Result<Vec<i8>, String> {
        self.check(&["|i1", "<i1"])?;
        Ok(self.data.iter().map(|&b| b as i8).collect())
    }

    pub fn i64s(&self) -> std::result::Result<Vec<i64>, String> {
        self.check(&["<i8"])?;
        Ok(self.data.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().expect("8 bajtů"))).collect())
    }

    /// Řetězce typu `<U<n>` (UTF-32, doplněné nulami).
    pub fn strings(&self) -> std::result::Result<Vec<String>, String> {
        let width: usize = self
            .descr
            .strip_prefix("<U")
            .and_then(|w| w.parse().ok())
            .ok_or_else(|| format!("čekám řetězce <U, je {}", self.descr))?;
        if width == 0 {
            return Ok(vec![String::new(); self.len()]);
        }
        self.data
            .chunks_exact(width * 4)
            .map(|item| {
                item.chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().expect("4 bajty")))
                    .take_while(|&cp| cp != 0)
                    .map(|cp| char::from_u32(cp).ok_or_else(|| format!("neplatný znak U+{cp:X}")))
                    .collect()
            })
            .collect()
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

/// Načte všechna pole z `.npz` (klíč bez přípony `.npy`).
pub(crate) fn read_npz(path: &Path) -> Result<HashMap<String, NpyArray>> {
    let bytes = std::fs::read(path).map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
    let err = |reason: String| Error::Model { path: path.to_path_buf(), reason };
    parse_zip(&bytes).map_err(err)
}

fn parse_zip(b: &[u8]) -> std::result::Result<HashMap<String, NpyArray>, String> {
    const EOCD: u32 = 0x0605_4b50;
    let bad = || "poškozený zip".to_string();
    let start = b.len().saturating_sub(22 + 65535);
    let eocd = (start..=b.len().saturating_sub(22)).rev().find(|&i| u32_at(b, i) == Some(EOCD)).ok_or_else(bad)?;
    let mut entries = u64::from(u16_at(b, eocd + 10).ok_or_else(bad)?);
    let mut offset = u64::from(u32_at(b, eocd + 16).ok_or_else(bad)?);
    if offset == 0xFFFF_FFFF || entries == 0xFFFF {
        // zip64: lokátor těsně před EOCD ukazuje na zip64 EOCD
        let loc = eocd.checked_sub(20).ok_or_else(bad)?;
        let rec = u64_at(b, loc + 8).ok_or_else(bad)? as usize;
        entries = u64_at(b, rec + 32).ok_or_else(bad)?;
        offset = u64_at(b, rec + 48).ok_or_else(bad)?;
    }
    let mut out = HashMap::new();
    let mut p = offset as usize;
    for _ in 0..entries {
        if u32_at(b, p) != Some(0x0201_4b50) {
            return Err(bad());
        }
        let method = u16_at(b, p + 10).ok_or_else(bad)?;
        let mut csize = u64::from(u32_at(b, p + 20).ok_or_else(bad)?);
        let mut usize_ = u64::from(u32_at(b, p + 24).ok_or_else(bad)?);
        let name_len = u16_at(b, p + 28).ok_or_else(bad)? as usize;
        let extra_len = u16_at(b, p + 30).ok_or_else(bad)? as usize;
        let comment_len = u16_at(b, p + 32).ok_or_else(bad)? as usize;
        let mut local = u64::from(u32_at(b, p + 42).ok_or_else(bad)?);
        let name = std::str::from_utf8(b.get(p + 46..p + 46 + name_len).ok_or_else(bad)?).map_err(|_| bad())?;
        let extra = b.get(p + 46 + name_len..p + 46 + name_len + extra_len).ok_or_else(bad)?;
        let mut e = 0;
        while e + 4 <= extra.len() {
            let id = u16_at(extra, e).ok_or_else(bad)?;
            let size = u16_at(extra, e + 2).ok_or_else(bad)? as usize;
            if id == 1 {
                let mut q = e + 4;
                for field in [&mut usize_, &mut csize, &mut local] {
                    if *field == 0xFFFF_FFFF {
                        *field = u64_at(extra, q).ok_or_else(bad)?;
                        q += 8;
                    }
                }
            }
            e += 4 + size;
        }
        if method != 0 || csize != usize_ {
            return Err(format!("{name}: komprimovaná data nejsou podporovaná (uložte přes np.savez)"));
        }
        let l = local as usize;
        if u32_at(b, l) != Some(0x0403_4b50) {
            return Err(bad());
        }
        let data_start = l + 30 + u16_at(b, l + 26).ok_or_else(bad)? as usize + u16_at(b, l + 28).ok_or_else(bad)? as usize;
        let data = b.get(data_start..data_start + usize_ as usize).ok_or_else(bad)?;
        let key = name.strip_suffix(".npy").unwrap_or(name).to_string();
        out.insert(key, parse_npy(data).map_err(|e| format!("{name}: {e}"))?);
        p += 46 + name_len + extra_len + comment_len;
    }
    Ok(out)
}

/// Hodnota klíče ve slovníku hlavičky `.npy` (`'descr': '<f4', ...`).
fn header_value<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let start = header.find(&format!("'{key}':"))? + key.len() + 3;
    let rest = header[start..].trim_start();
    let end = if rest.starts_with('(') {
        rest.find(')')? + 1
    } else if let Some(r) = rest.strip_prefix('\'') {
        r.find('\'')? + 2
    } else {
        rest.find([',', '}'])?
    };
    Some(rest[..end].trim())
}

fn parse_npy(d: &[u8]) -> std::result::Result<NpyArray, String> {
    if d.get(..6) != Some(b"\x93NUMPY") {
        return Err("chybí hlavička NUMPY".into());
    }
    let (hlen, hstart) = match d.get(6) {
        Some(1) => (u16_at(d, 8).ok_or("krátká hlavička")? as usize, 10),
        Some(2 | 3) => (u32_at(d, 8).ok_or("krátká hlavička")? as usize, 12),
        _ => return Err("neznámá verze .npy".into()),
    };
    let header = std::str::from_utf8(d.get(hstart..hstart + hlen).ok_or("krátká hlavička")?).map_err(|_| "hlavička není UTF-8")?;
    let descr = header_value(header, "descr").ok_or("chybí descr")?.trim_matches('\'').to_string();
    if header_value(header, "fortran_order") != Some("False") {
        return Err("pole v pořadí Fortran není podporované".into());
    }
    let shape_text = header_value(header, "shape").ok_or("chybí shape")?;
    let shape = shape_text
        .trim_matches(|c| c == '(' || c == ')')
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("neplatný tvar {shape_text}")))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let item = match descr.as_str() {
        "|i1" | "<i1" | "|u1" => 1,
        "<f4" | "<i4" => 4,
        "<f8" | "<i8" => 8,
        u if u.starts_with("<U") => 4 * u[2..].parse::<usize>().map_err(|_| format!("neplatný typ {u}"))?,
        other => return Err(format!("nepodporovaný typ {other}")),
    };
    let n: usize = shape.iter().product();
    let data = d.get(hstart + hlen..hstart + hlen + n * item).ok_or("málo dat")?.to_vec();
    Ok(NpyArray { descr, shape, data })
}
