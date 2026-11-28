use std::path::PathBuf;

/// Chyby enginu.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("ONNX Runtime: {0}")]
    Ort(#[from] ort::Error),

    #[error("nelze číst {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("neplatný JSON v {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("nelze načíst obrázek {path}: {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },

    /// Model neodpovídá očekávání (chybějící vstup, nesedí počet tříd se slovníkem, …).
    #[error("model {path}: {reason}")]
    Model { path: PathBuf, reason: String },

    /// Vadný doménový balíček (manifest, kontrolní součty, rozbalení `.tpack`).
    #[error("doménový balíček {}: {reason}", path.display())]
    DomainPack { path: PathBuf, reason: String },

    /// Neplatný vstup od volajícího (např. výřez řádku nemá výšku 40 px).
    #[error("neplatný vstup: {0}")]
    InvalidInput(String),
}

impl From<ort::Error<ort::session::builder::SessionBuilder>> for Error {
    fn from(err: ort::Error<ort::session::builder::SessionBuilder>) -> Self {
        Error::Ort(err.into())
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
