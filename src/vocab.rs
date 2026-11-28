//! Slovník znaků rozpoznávače (`vocab.json`). Index 0 v logitech je CTC blank,
//! znak `characters[i]` odpovídá třídě `i + 1`.

use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct Vocab {
    chars: Vec<String>,
}

#[derive(Deserialize)]
struct VocabFile {
    characters: Vec<String>,
}

impl Vocab {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io {
            path: path.to_owned(),
            source,
        })?;
        let file: VocabFile = serde_json::from_str(&text).map_err(|source| Error::Json {
            path: path.to_owned(),
            source,
        })?;
        Ok(Self::new(file.characters))
    }

    pub fn new(chars: Vec<String>) -> Self {
        Self { chars }
    }

    /// Znaky bez CTC blanku.
    pub fn chars(&self) -> &[String] {
        &self.chars
    }

    /// Počet tříd, které slovník pokrývá (znaky + blank).
    pub fn class_count(&self) -> usize {
        self.chars.len() + 1
    }
}
