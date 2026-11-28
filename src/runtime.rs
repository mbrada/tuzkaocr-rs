//! Sdílené prostředí ONNX Runtime.

use std::sync::Mutex;

use ort::environment::Environment;

use crate::error::Result;

static SHARED: Mutex<Option<Environment>> = Mutex::new(None);

/// Vrátí sdílené prostředí ONNX Runtime; při prvním volání ho vytvoří.
/// Aplikace, které si prostředí konfigurují samy (globální thread pool, logování),
/// ho mohou předat přímo do `*::new_in`.
pub fn shared_environment() -> Result<Environment> {
    let mut guard = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("tuzka-engine")
        .with_telemetry(false)
        .build()?;
    *guard = Some(env.clone());
    Ok(env)
}
