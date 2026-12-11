//! C ABI for the iOS app: runs **`Yowie-2B`** (`yowie-2b.bin`) on a dedicated Metal 4
//! thread and reports throughput, lazy vision state, and physical memory footprint (jetsam budget) as JSON.

use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::sync::{Mutex, PoisonError, mpsc};
use std::time::Instant;

use nano_engine::model::NanoEngine;
use nano_engine::sampler::SamplingParams;
use nano_metal::memory::{budget, usage};

const YOWIE_FILE: &str = "yowie-2b.bin";
const IOS_DEFAULT_MAX_TOKENS: usize = 32_768;

type Slot = Option<(String, Box<NanoEngine>)>;
type Job = Box<dyn FnOnce(&mut Slot) + Send>;

/// Jobs for the single thread that owns the Metal engine.
static WORKER: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);

fn on_engine_thread<R: Send + 'static>(
    job: impl FnOnce(&mut Slot) -> R + Send + 'static,
) -> Option<R> {
    let (reply, result) = mpsc::channel();
    let mut worker = WORKER.lock().unwrap_or_else(PoisonError::into_inner);
    let jobs = worker.get_or_insert_with(|| {
        let (jobs, inbox) = mpsc::channel::<Job>();
        std::thread::spawn(move || {
            let mut slot = None;
            for job in inbox {
                job(&mut slot);
            }
        });
        jobs
    });
    jobs.send(Box::new(move |slot| {
        let _ = reply.send(job(slot));
    }))
    .ok()?;
    drop(worker);
    result.recv().ok()
}

/// Physical memory footprint (MiB) and page-ins so far.
fn memory() -> serde_json::Value {
    usage().map_or(serde_json::Value::Null, |u| {
        serde_json::json!({
            "footprint_mib": u.footprint >> 20,
            "peak_mib": u.peak_footprint >> 20,
            "page_ins": u.page_ins,
        })
    })
}

fn resolve_model_path(model_dir: &str) -> std::path::PathBuf {
    let direct = Path::new(model_dir).join(YOWIE_FILE);
    if direct.exists() {
        direct
    } else {
        let nested = Path::new(model_dir).join("yowie-2b").join(YOWIE_FILE);
        if nested.exists() { nested } else { direct }
    }
}

/// Open `yowie-2b.bin` inside `model_dir` once (or reopen when `model_dir` changes).
fn engine<'a>(slot: &'a mut Slot, model_dir: &str) -> nano_engine::Result<&'a mut NanoEngine> {
    if slot.as_ref().is_none_or(|(dir, _)| dir != model_dir) {
        *slot = None;
        let yowie_path = resolve_model_path(model_dir);
        let loaded = Box::new(NanoEngine::open(&yowie_path)?);
        *slot = Some((model_dir.to_owned(), loaded));
    }
    slot.as_mut()
        .map(|(_, engine)| engine.as_mut())
        .ok_or_else(|| nano_engine::Error::InvalidArgument("engine not open".into()))
}

fn run(
    slot: &mut Slot,
    model_dir: &str,
    prompt: &str,
    image: Option<&str>,
    max_tokens: usize,
) -> nano_engine::Result<serde_json::Value> {
    let start = Instant::now();
    let engine = engine(slot, model_dir)?;
    let open_ms = start.elapsed().as_secs_f64() * 1e3;
    let before = memory();
    let run_start = Instant::now();

    let params = SamplingParams::default();
    let report = if let Some(img_rel) = image {
        let bytes = std::fs::read(Path::new(model_dir).join(img_rel))?;
        engine.generate_multimodal(&bytes, prompt, max_tokens, params)?
    } else {
        let formatted = NanoEngine::format_chat_prompt(prompt);
        let ids = engine.encode_text(&formatted)?;
        engine.generate_ids(&ids, max_tokens, params)?
    };
    let after = memory();
    Ok(serde_json::json!({
        "model": "yowie-2b",
        "device": engine.device_name(),
        "ane": engine.ane_status(),
        "loop_depth": engine.loop_depth(),
        "has_mtp": engine.has_mtp(),
        "has_lt2": engine.has_lt2(),
        "vision_loaded": engine.vision_loaded(),
        "hot_kv_capacity": engine.memory_profile().hot_kv_capacity,
        "budget_mib": budget() >> 20,
        "open_ms": open_ms,
        "run_ms": run_start.elapsed().as_secs_f64() * 1e3,
        "memory": { "before": before, "after": after },
        "report": report,
    }))
}

/// Run one prompt against `yowie-2b.bin` in `model_dir` and return a JSON report to release
/// with `nano_ai_free`. `image_path` (relative to `model_dir`, may be null) attaches an image.
///
/// # Safety
///
/// `model_dir` and `prompt` must be valid NUL-terminated strings; `image_path` may be null.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nano_ai_run(
    model_dir: *const c_char,
    prompt: *const c_char,
    image_path: *const c_char,
    max_tokens: u32,
) -> *mut c_char {
    // SAFETY: caller passes NUL-terminated C strings (`image_path` may be null).
    let (dir, prompt, image) = unsafe {
        (
            CStr::from_ptr(model_dir).to_string_lossy().into_owned(),
            CStr::from_ptr(prompt).to_string_lossy().into_owned(),
            (!image_path.is_null())
                .then(|| CStr::from_ptr(image_path).to_string_lossy().into_owned()),
        )
    };
    let json = on_engine_thread(move |slot| {
        run(
            slot,
            &dir,
            &prompt,
            image.as_deref(),
            if max_tokens == 0 {
                IOS_DEFAULT_MAX_TOKENS
            } else {
                max_tokens as usize
            },
        )
        .unwrap_or_else(|e| serde_json::json!({ "error": e.to_string(), "memory": memory() }))
    })
    .unwrap_or_else(|| serde_json::json!({ "error": "engine thread stopped" }));
    CString::new(json.to_string()).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Warm-open `Yowie-2B` in `model_dir` ahead of user submission.
///
/// `_typed` is reserved and currently unused: Swift passes the prompt text typed so
/// far, but warming only opens the engine — it does not prefill any of that text
/// (the next `nano_ai_run` still prefills the full prompt). Do not rely on prefill.
///
/// # Safety
///
/// `model_dir` must be a valid NUL-terminated string. `_typed` may be null or a
/// valid NUL-terminated string; its contents are ignored.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nano_ai_warm(model_dir: *const c_char, _typed: *const c_char) -> bool {
    // SAFETY: caller passes NUL-terminated C strings.
    let dir = unsafe { CStr::from_ptr(model_dir).to_string_lossy().into_owned() };
    on_engine_thread(move |slot| engine(slot, &dir).is_ok()).unwrap_or(false)
}

/// Release a JSON report returned by `nano_ai_run`.
///
/// # Safety
///
/// `report` must come from `nano_ai_run` (or be null) and not be used afterwards.
#[expect(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nano_ai_free(report: *mut c_char) {
    if !report.is_null() {
        // SAFETY: `report` was produced by `CString::into_raw` in `nano_ai_run`.
        drop(unsafe { CString::from_raw(report) });
    }
}
