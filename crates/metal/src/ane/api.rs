//! `AppleNeuralEngine` framework resolution and shared primitives.

use std::ffi::{CStr, CString, c_char, c_void};

use std::panic::AssertUnwindSafe;

use std::path::PathBuf;

use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use objc2::rc::{Retained, autoreleasepool};

use objc2::runtime::{AnyClass, AnyObject, Sel};

use objc2::msg_send;

use objc2_foundation::NSError;

use crate::Error;

const FRAMEWORK: &CStr =
    c"/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
const RTLD_NOW: i32 = 2;
const CS_DARWIN_USER_CACHE_DIR: i32 = 65_538;
pub(super) const QOS: u32 = 0x15;
pub(super) const PIXEL_FP16: u32 = 0x4c30_3068;
pub(super) const PIXEL_INT8: u32 = 0x4c30_3038;
pub(super) const PAGE: usize = 16_384;

#[expect(unsafe_code)]
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn confstr(name: i32, buffer: *mut c_char, length: usize) -> usize;
}

pub(super) fn ane_error(message: impl Into<String>) -> Error {
    Error::NeuralEngine(message.into())
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(super) struct Shared<T: ?Sized>(pub(super) Retained<T>);

#[expect(unsafe_code, clippy::non_send_fields_in_send_ty)]
unsafe impl<T: ?Sized> Send for Shared<T> {}
#[expect(unsafe_code)]
unsafe impl<T: ?Sized> Sync for Shared<T> {}

const SIGNATURES: &[(&str, bool, &str, &str)] = &[
    ("_ANEModel", true, "modelAtURL:key:", "@@:@@"),
    ("_ANEModel", false, "modelAttributes", "@@:"),
    ("_ANEClient", true, "sharedConnection", "@@:"),
    (
        "_ANEClient",
        false,
        "compileModel:options:qos:error:",
        "B@:@@I^@",
    ),
    ("_ANEClient", false, "compiledModelExistsFor:", "B@:@"),
    ("_ANEClient", false, "purgeCompiledModel:", "v@:@"),
    (
        "_ANEClient",
        false,
        "loadModel:options:qos:error:",
        "B@:@@I^@",
    ),
    (
        "_ANEClient",
        false,
        "unloadModel:options:qos:error:",
        "B@:@@I^@",
    ),
    (
        "_ANEClient",
        false,
        "evaluateWithModel:options:request:qos:error:",
        "B@:@@@I^@",
    ),
    (
        "_ANEIOSurfaceObject",
        true,
        "objectWithIOSurface:",
        "@@:^{__IOSurface=}",
    ),
    (
        "_ANERequest",
        true,
        "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:",
        "@@:@@@@@@@@@",
    ),
    ("_ANERequest", false, "setCompletionHandler:", "v@:@?"),
    (
        "_ANESharedWaitEvent",
        true,
        "waitEventWithValue:sharedEvent:eventType:",
        "@@:Q@Q",
    ),
    (
        "_ANESharedSignalEvent",
        true,
        "signalEventWithValue:symbolIndex:eventType:sharedEvent:",
        "@@:QIq@",
    ),
    (
        "_ANESharedEvents",
        true,
        "sharedEventsWithSignalEvents:waitEvents:",
        "@@:@@",
    ),
];

pub(super) struct Api {
    pub(super) client: Shared<AnyObject>,
    pub(super) model: &'static AnyClass,
    pub(super) surface: &'static AnyClass,
    pub(super) request: &'static AnyClass,
    pub(super) events: &'static AnyClass,
    pub(super) signal_event: &'static AnyClass,
    pub(super) wait_event: &'static AnyClass,
}

fn class(name: &str) -> Result<&'static AnyClass, String> {
    let name = CString::new(name).map_err(|error| error.to_string())?;
    AnyClass::get(&name)
        .ok_or_else(|| format!("AppleNeuralEngine lacks {}", name.to_string_lossy()))
}

#[expect(unsafe_code)]
fn check_signatures() -> Result<(), String> {
    for &(class_name, class_method, selector, expected) in SIGNATURES {
        let class = class(class_name)?;
        let name = CString::new(selector).map_err(|error| error.to_string())?;
        let sel = Sel::register(&name);
        let kind = if class_method { '+' } else { '-' };
        let method = if class_method {
            class.class_method(sel)
        } else {
            class.instance_method(sel)
        }
        .ok_or_else(|| format!("AppleNeuralEngine lacks {kind}[{class_name} {selector}]"))?;
        let encoding = unsafe {
            let raw = objc2::ffi::method_getTypeEncoding(method);
            if raw.is_null() {
                String::new()
            } else {
                CStr::from_ptr(raw).to_string_lossy().into_owned()
            }
        };
        let stripped = encoding
            .chars()
            .filter(|c| !c.is_ascii_digit())
            .collect::<String>();
        if stripped != expected {
            return Err(format!(
                "AppleNeuralEngine changed {kind}[{class_name} {selector}]: {stripped}"
            ));
        }
    }
    Ok(())
}

#[expect(unsafe_code)]
fn resolve() -> Result<Api, String> {
    if unsafe { dlopen(FRAMEWORK.as_ptr(), RTLD_NOW) }.is_null() {
        let reason = unsafe {
            let raw = dlerror();
            if raw.is_null() {
                "unknown error".to_owned()
            } else {
                CStr::from_ptr(raw).to_string_lossy().into_owned()
            }
        };
        return Err(format!("AppleNeuralEngine does not load: {reason}"));
    }
    check_signatures()?;
    let client_class = class("_ANEClient")?;
    let client = catch("_ANEClient sharedConnection", || {
        let client: Option<Retained<AnyObject>> =
            unsafe { msg_send![client_class, sharedConnection] };
        client
    })
    .map_err(|error| error.to_string())?
    .ok_or_else(|| "no _ANEClient shared connection".to_owned())?;
    Ok(Api {
        client: Shared(client),
        model: class("_ANEModel")?,
        surface: class("_ANEIOSurfaceObject")?,
        request: class("_ANERequest")?,
        events: class("_ANESharedEvents")?,
        signal_event: class("_ANESharedSignalEvent")?,
        wait_event: class("_ANESharedWaitEvent")?,
    })
}

static API: LazyLock<Result<Api, String>> = LazyLock::new(|| autoreleasepool(|_| resolve()));

pub(super) fn api() -> Result<&'static Api, Error> {
    API.as_ref().map_err(|reason| ane_error(reason.clone()))
}

#[must_use]
pub fn unavailable() -> Option<String> {
    api().err().map(|error| match error {
        Error::NeuralEngine(reason) => reason,
        other => other.to_string(),
    })
}

pub(super) fn catch<R>(what: &str, body: impl FnOnce() -> R) -> crate::Result<R> {
    objc2::exception::catch(AssertUnwindSafe(body)).map_err(|exception| {
        let reason = exception.map_or_else(|| "nil".to_owned(), |e| format!("{e:?}"));
        ane_error(format!("{what} raised {reason}"))
    })
}

pub(super) fn error_text(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

#[must_use]
pub fn fnv1a(bytes: &[u8], seed: u64) -> u64 {
    bytes.iter().fold(seed, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
    })
}

pub const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;

/// Per-user cache directory: `confstr(_CS_DARWIN_USER_CACHE_DIR)` on macOS; sandboxed iOS apps
/// get no such directory, so they use their container's `Library/Caches`.
#[expect(unsafe_code)]
pub fn user_cache_dir() -> crate::Result<PathBuf> {
    let mut buffer = vec![0 as c_char; 1024];
    let written = unsafe { confstr(CS_DARWIN_USER_CACHE_DIR, buffer.as_mut_ptr(), buffer.len()) };
    if written > 0 && written <= buffer.len() {
        let path = unsafe { CStr::from_ptr(buffer.as_ptr()) };
        return Ok(PathBuf::from(path.to_string_lossy().into_owned()));
    }
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join("Library/Caches"))
        .ok_or_else(|| ane_error("no DARWIN_USER_CACHE_DIR or HOME"))
}
