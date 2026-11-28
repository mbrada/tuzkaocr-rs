//! Rozpoznávání textových řádků – port `tuzkaocr/ocr/recognizer.py`.
//!
//! Podporuje oba typy modelů upstreamu:
//! - **plain** (`rec-E-*`, `rec-H-*`): vstup `image` `[1, 1, 40, W]`, výstup logity `[1, T, C]`;
//! - **page-style** (`rec-I-*`): k modelu patří `*.style.onnx`, který z každého řádku spočítá
//!   vektor stylu; jejich průměr přes stránku se předá rozpoznávači jako `style` + `has_style`.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use image::GrayImage;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::{TensorRef, ValueType};

use crate::ctc::{LineResult, greedy_ctc};
use crate::cv::Mat;
use crate::error::{Error, Result};
use crate::vocab::Vocab;

/// Výška výřezu řádku, kterou modely očekávají.
pub const LINE_HEIGHT: u32 = 40;

#[derive(Debug, Clone)]
pub struct RecognizerOptions {
    /// Vlákna ONNX Runtime uvnitř jedné inference (`intra_op_num_threads`).
    pub threads: usize,
    /// Počet řádků zpracovávaných souběžně; každý worker má vlastní session.
    pub workers: usize,
    /// Širší výřezy se zprava oříznou (upstream `MAX_WIDTH`, výchozí 3400).
    pub max_width: u32,
    /// Arena alokátor CPU (upstream `CPU_MEM_ARENA`).
    pub cpu_mem_arena: bool,
}

impl Default for RecognizerOptions {
    fn default() -> Self {
        Self {
            threads: 4,
            workers: 4,
            max_width: 3400,
            cpu_mem_arena: true,
        }
    }
}

/// Surové logity jednoho řádku, tvar `[time, classes]`.
#[derive(Debug, Clone)]
pub struct LineLogits {
    pub time: usize,
    pub classes: usize,
    pub data: Vec<f32>,
}

impl LineLogits {
    pub fn row(&self, t: usize) -> &[f32] {
        &self.data[t * self.classes..(t + 1) * self.classes]
    }

    pub fn decode(&self, vocab: &Vocab) -> LineResult {
        greedy_ctc(&self.data, self.classes, vocab.chars())
    }
}

enum Kind {
    Plain {
        sessions: Vec<Mutex<Session>>,
        input: String,
    },
    PageStyle {
        sessions: Vec<Mutex<Session>>,
        style_sessions: Vec<Mutex<Session>>,
        style_dim: usize,
    },
}

pub struct Recognizer {
    vocab: Vocab,
    max_width: u32,
    kind: Kind,
    model_path: PathBuf,
}

impl Recognizer {
    /// Načte model i slovník ze souborů. Typ modelu (plain / page-style) se pozná podle vstupů.
    pub fn from_files(
        model_path: impl AsRef<Path>,
        vocab_path: impl AsRef<Path>,
        opts: &RecognizerOptions,
    ) -> Result<Self> {
        Self::new(model_path, Vocab::from_file(vocab_path)?, opts)
    }

    pub fn new(
        model_path: impl AsRef<Path>,
        vocab: Vocab,
        opts: &RecognizerOptions,
    ) -> Result<Self> {
        Self::new_in(
            &crate::runtime::shared_environment()?,
            model_path,
            vocab,
            opts,
        )
    }

    /// Jako [`new`](Self::new), ale v zadaném prostředí ONNX Runtime.
    pub fn new_in(
        env: &Environment,
        model_path: impl AsRef<Path>,
        vocab: Vocab,
        opts: &RecognizerOptions,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();
        let workers = opts.workers.max(1);
        let mut sessions = (0..workers)
            .map(|_| build_session(env, model_path, opts).map(Mutex::new))
            .collect::<Result<Vec<_>>>()?;

        let first = sessions[0].get_mut().expect("nová session");
        let input_names: Vec<&str> = first.inputs().iter().map(|i| i.name()).collect();
        let is_page_style = input_names.contains(&"style") && input_names.contains(&"has_style");

        let kind = if is_page_style {
            let style_path = style_model_path(model_path);
            if !style_path.is_file() {
                return Err(model_error(
                    model_path,
                    format!(
                        "page-style rozpoznávač vyžaduje model stylu {}; oba soubory musí být spolu",
                        style_path.display()
                    ),
                ));
            }
            let mut style_sessions = (0..workers)
                .map(|_| build_session(env, &style_path, opts).map(Mutex::new))
                .collect::<Result<Vec<_>>>()?;
            let style_dim = static_last_dim(style_sessions[0].get_mut().expect("nová session"), 0)
                .ok_or_else(|| {
                    model_error(
                        &style_path,
                        "model stylu nemá statickou dimenzi výstupu".into(),
                    )
                })?;
            let classes = match static_last_dim(first, 0) {
                Some(c) => c,
                None => {
                    let image = vec![0f32; (LINE_HEIGHT * 32) as usize];
                    let style = vec![0f32; style_dim];
                    run_page_style(first, &image, 32, &style, 0.0)?.classes
                }
            };
            validate_class_count(classes, model_path, &vocab)?;
            Kind::PageStyle {
                sessions,
                style_sessions,
                style_dim,
            }
        } else {
            let input = first
                .inputs()
                .first()
                .ok_or_else(|| model_error(model_path, "model nemá žádný vstup".into()))?
                .name()
                .to_owned();
            let classes = match static_last_dim(first, 0) {
                Some(c) => c,
                None => {
                    let image = vec![0f32; (LINE_HEIGHT * 32) as usize];
                    run_plain(first, &input, &image, LINE_HEIGHT as usize, 32)?.classes
                }
            };
            validate_class_count(classes, model_path, &vocab)?;
            Kind::Plain { sessions, input }
        };

        Ok(Self {
            vocab,
            max_width: opts.max_width,
            kind,
            model_path: model_path.to_path_buf(),
        })
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Soubor modelu, ze kterého se rozpoznávač načetl.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn is_page_style(&self) -> bool {
        matches!(self.kind, Kind::PageStyle { .. })
    }

    /// Rozpozná řádky jedné stránky. U page-style modelu záleží na tom, že jsou předány
    /// všechny řádky stránky najednou – styl se průměruje přes ně.
    pub fn run_lines(&self, crops: &[GrayImage]) -> Result<Vec<LineResult>> {
        Ok(self
            .run_lines_logits(crops)?
            .iter()
            .map(|l| l.decode(&self.vocab))
            .collect())
    }

    /// Jako [`run_lines`](Self::run_lines) pro šedotónové výřezy typu [`Mat`] (1 kanál).
    pub fn run_lines_mat(&self, crops: &[Mat<u8>]) -> Result<Vec<LineResult>> {
        let imgs = crops
            .iter()
            .map(|c| {
                if c.channels != 1 {
                    return Err(Error::InvalidInput(format!(
                        "výřez řádku musí být šedotónový, má {} kanály",
                        c.channels
                    )));
                }
                GrayImage::from_raw(c.width as u32, c.height as u32, c.data.clone())
                    .ok_or_else(|| Error::InvalidInput("nekonzistentní rozměry výřezu".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        self.run_lines(&imgs)
    }

    pub fn run_line(&self, crop: &GrayImage) -> Result<LineResult> {
        Ok(self.run_lines(std::slice::from_ref(crop))?.remove(0))
    }

    /// Jako [`run_lines`](Self::run_lines), ale vrátí logity (např. pro vlastní dekodér).
    pub fn run_lines_logits(&self, crops: &[GrayImage]) -> Result<Vec<LineLogits>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        match &self.kind {
            Kind::Plain { sessions, input } => {
                let inputs = crops
                    .iter()
                    .map(|c| prepare(c, self.max_width, false))
                    .collect::<Result<Vec<_>>>()?;
                parallel_map(sessions, &inputs, |session, p| {
                    run_plain(session, input, &p.data, p.height, p.width)
                })
            }
            Kind::PageStyle {
                sessions,
                style_dim,
                ..
            } => {
                let inputs = crops
                    .iter()
                    .map(|c| prepare(c, self.max_width, true))
                    .collect::<Result<Vec<_>>>()?;
                let (style, has_style) = match self.page_style_prepared(&inputs)? {
                    Some(style) => (style, 1.0),
                    None => (vec![0f32; *style_dim], 0.0),
                };
                parallel_map(sessions, &inputs, |session, p| {
                    let mut logits = run_page_style(session, &p.data, p.width, &style, has_style)?;
                    logits.time = logits.time.min(p.width.div_ceil(2));
                    logits.data.truncate(logits.time * logits.classes);
                    Ok(logits)
                })
            }
        }
    }

    /// Vektor stylu stránky (průměr stylů řádků), nebo `None`, když má stránka méně než
    /// 2 řádky nebo model styl nepoužívá.
    pub fn page_style(&self, crops: &[GrayImage]) -> Result<Option<Vec<f32>>> {
        if !self.is_page_style() {
            return Ok(None);
        }
        let inputs = crops
            .iter()
            .map(|c| prepare(c, self.max_width, true))
            .collect::<Result<Vec<_>>>()?;
        self.page_style_prepared(&inputs)
    }

    fn page_style_prepared(&self, inputs: &[Prepared]) -> Result<Option<Vec<f32>>> {
        let Kind::PageStyle {
            style_sessions,
            style_dim,
            ..
        } = &self.kind
        else {
            return Ok(None);
        };
        if inputs.len() < 2 {
            return Ok(None);
        }
        let styles = parallel_map(style_sessions, inputs, run_style)?;
        // Upstream sčítá styly seřazené podle šířky (stabilně) ve float32 a dělí počtem.
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_by_key(|&i| inputs[i].width);
        let mut acc = vec![0f32; *style_dim];
        for i in order {
            if styles[i].len() != *style_dim {
                return Err(Error::InvalidInput(format!(
                    "model stylu vrátil {} hodnot místo {style_dim}",
                    styles[i].len()
                )));
            }
            for (a, v) in acc.iter_mut().zip(&styles[i]) {
                *a += v;
            }
        }
        let n = inputs.len() as f32;
        Ok(Some(acc.into_iter().map(|a| a / n).collect()))
    }
}

/// Výřez převedený na `f32` v rozsahu 0–1, oříznutý na `max_width`.
struct Prepared {
    height: usize,
    width: usize,
    data: Vec<f32>,
}

fn prepare(crop: &GrayImage, max_width: u32, require_line_height: bool) -> Result<Prepared> {
    if crop.width() == 0 || crop.height() == 0 {
        return Err(Error::InvalidInput("prázdný výřez řádku".into()));
    }
    if require_line_height && crop.height() != LINE_HEIGHT {
        return Err(Error::InvalidInput(format!(
            "výřez řádku musí mít výšku {LINE_HEIGHT} px, má {}",
            crop.height()
        )));
    }
    let stride = crop.width() as usize;
    let width = crop.width().min(max_width) as usize;
    let height = crop.height() as usize;
    let raw = crop.as_raw();
    let mut data = Vec::with_capacity(width * height);
    for y in 0..height {
        data.extend(
            raw[y * stride..y * stride + width]
                .iter()
                .map(|&v| f32::from(v) / 255.0),
        );
    }
    Ok(Prepared {
        height,
        width,
        data,
    })
}

fn run_plain(
    session: &mut Session,
    input: &str,
    data: &[f32],
    height: usize,
    width: usize,
) -> Result<LineLogits> {
    let image = TensorRef::from_array_view(([1usize, 1, height, width], data))?;
    let outputs = session.run(ort::inputs![input => image])?;
    extract_logits(&outputs[0])
}

fn run_page_style(
    session: &mut Session,
    data: &[f32],
    width: usize,
    style: &[f32],
    has_style: f32,
) -> Result<LineLogits> {
    let image = TensorRef::from_array_view(([1usize, 1, LINE_HEIGHT as usize, width], data))?;
    let style = TensorRef::from_array_view(([1usize, style.len()], style))?;
    let has_style = [has_style];
    let has_style = TensorRef::from_array_view(([1usize], &has_style[..]))?;
    let outputs =
        session.run(ort::inputs!["image" => image, "style" => style, "has_style" => has_style])?;
    extract_logits(&outputs[0])
}

fn run_style(session: &mut Session, p: &Prepared) -> Result<Vec<f32>> {
    let image = TensorRef::from_array_view((
        [1usize, 1, LINE_HEIGHT as usize, p.width],
        p.data.as_slice(),
    ))?;
    let lengths = [p.width.div_ceil(2) as i64];
    let lengths = TensorRef::from_array_view(([1usize], &lengths[..]))?;
    let outputs = session.run(ort::inputs!["image" => image, "lengths" => lengths])?;
    let (_, values) = outputs[0].try_extract_tensor::<f32>()?;
    Ok(values.to_vec())
}

fn extract_logits(value: &ort::value::DynValue) -> Result<LineLogits> {
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    if shape.len() != 3 || shape[0] != 1 {
        return Err(Error::InvalidInput(format!(
            "neočekávaný tvar logitů {shape:?}"
        )));
    }
    let (time, classes) = (shape[1] as usize, shape[2] as usize);
    Ok(LineLogits {
        time,
        classes,
        data: data[..time * classes].to_vec(),
    })
}

fn build_session(env: &Environment, path: &Path, opts: &RecognizerOptions) -> Result<Session> {
    crate::runtime::build_session(env, path, opts.threads, opts.cpu_mem_arena)
}

fn static_last_dim(session: &Session, output: usize) -> Option<usize> {
    match session.outputs().get(output)?.dtype() {
        ValueType::Tensor { shape, .. } => {
            shape.last().copied().filter(|&d| d > 0).map(|d| d as usize)
        }
        _ => None,
    }
}

fn validate_class_count(classes: usize, model_path: &Path, vocab: &Vocab) -> Result<()> {
    if classes > vocab.class_count() {
        return Err(model_error(
            model_path,
            format!(
                "model očekává {classes} tříd, slovník pokrývá {} ({} znaků + CTC blank); použijte slovník dodaný s modelem",
                vocab.class_count(),
                vocab.chars().len()
            ),
        ));
    }
    Ok(())
}

/// `rec-I-v2.onnx` → `rec-I-v2.style.onnx` (zachová přípony `.int8` / `.fp32`).
pub fn style_model_path(model_path: &Path) -> PathBuf {
    let name = model_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    for suffix in [".int8.onnx", ".fp32.onnx", ".onnx"] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return model_path.with_file_name(format!("{stem}.style{suffix}"));
        }
    }
    model_path.with_file_name(format!("{name}.style.onnx"))
}

fn model_error(path: &Path, reason: String) -> Error {
    Error::Model {
        path: path.to_owned(),
        reason,
    }
}

/// Zpracuje `items` paralelně; každé vlákno si drží jednu session z poolu a bere si
/// další položky z fronty, takže nerovnoměrně dlouhé řádky se rozloží rovnoměrně.
fn parallel_map<T, R, F>(pool: &[Mutex<Session>], items: &[T], f: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&mut Session, &T) -> Result<R> + Sync,
{
    let workers = pool.len().min(items.len());
    if workers <= 1 {
        let mut session = pool[0].lock().unwrap_or_else(|e| e.into_inner());
        return items.iter().map(|item| f(&mut session, item)).collect();
    }

    let next = AtomicUsize::new(0);
    let (next, f) = (&next, &f);
    let partial: Vec<Result<Vec<(usize, R)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = pool[..workers]
            .iter()
            .map(|slot| {
                scope.spawn(move || {
                    let mut session = slot.lock().unwrap_or_else(|e| e.into_inner());
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items.len() {
                            return Ok(done);
                        }
                        done.push((i, f(&mut session, &items[i])?));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("vlákno rozpoznávače spadlo"))
            .collect()
    });

    let mut out: Vec<Option<R>> = items.iter().map(|_| None).collect();
    for chunk in partial {
        for (i, r) in chunk? {
            out[i] = Some(r);
        }
    }
    Ok(out
        .into_iter()
        .map(|r| r.expect("každá položka zpracována"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_path() {
        assert_eq!(
            style_model_path(Path::new("m/rec-I-v2.onnx")),
            PathBuf::from("m/rec-I-v2.style.onnx")
        );
        assert_eq!(
            style_model_path(Path::new("rec.int8.onnx")),
            PathBuf::from("rec.style.int8.onnx")
        );
        assert_eq!(
            style_model_path(Path::new("rec.bin")),
            PathBuf::from("rec.bin.style.onnx")
        );
    }
}
