//! Sdílené prostředí ONNX Runtime.

use std::path::Path;
use std::sync::Mutex;

use ort::environment::Environment;
use ort::ep::CPU;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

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

/// CPU session se stejným nastavením jako upstream (`intra_op = threads`,
/// `inter_op = threads / 2`, plné grafové optimalizace).
pub(crate) fn build_session(env: &Environment, path: &Path, threads: usize, cpu_mem_arena: bool) -> Result<Session> {
    let threads = threads.max(1);
    Ok(Session::builder(env)?
        .with_execution_providers([CPU::default().with_arena_allocator(cpu_mem_arena).build()])?
        .with_optimization_level(GraphOptimizationLevel::All)?
        .with_intra_threads(threads)?
        .with_inter_threads((threads / 2).max(1))?
        .commit_from_file(path)?)
}
