//! ANE program compilation (MIL) and binding/evaluation.

use std::ffi::{CStr, c_char};

use std::path::{Path, PathBuf};

use std::sync::{Arc, Mutex, mpsc};

use std::time::{Duration, Instant};

use objc2::rc::{Retained, autoreleasepool};

use block2::RcBlock;
use objc2::runtime::{AnyObject, Bool, ProtocolObject};

use objc2::{msg_send, sel};
use objc2_metal::MTLSharedEvent;

use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use super::api::{
    Api, FNV_OFFSET, QOS, Shared, ane_error, api, catch, error_text, fnv1a, lock, user_cache_dir,
};

use super::surface::Surface;

struct Procedure {
    name: String,
    inputs: Vec<String>,
    input_symbols: Vec<u32>,
    output_symbol: u32,
}

struct ProgramInner {
    model: Shared<AnyObject>,
    _url: Shared<AnyObject>,
    _key: Shared<AnyObject>,
}

impl Drop for ProgramInner {
    #[expect(unsafe_code)]
    fn drop(&mut self) {
        let model = Shared(self.model.0.clone());
        let _ = on_service_thread("ANE unload", Duration::from_secs(10), move || {
            let model = model;
            let api = api()?;
            catch("ANE unload", || {
                let _: Result<(), Retained<NSError>> = unsafe {
                    msg_send![&*api.client.0, unloadModel: &*model.0, options: &*NSDictionary::<NSString, AnyObject>::new(), qos: QOS, error: _]
                };
            })
        });
    }
}

fn on_service_thread<R: Send + 'static>(
    what: &'static str,
    limit: Duration,
    body: impl FnOnce() -> crate::Result<R> + Send + 'static,
) -> crate::Result<R> {
    static SERVICE: Mutex<()> = Mutex::new(());
    let (sender, receiver) = mpsc::channel();
    std::thread::Builder::new()
        .name("ane-service".into())
        .spawn(move || {
            let _serial = lock(&SERVICE);
            let result = autoreleasepool(|_| body());
            let _ = sender.send(result);
        })
        .map_err(|error| ane_error(format!("{what}: {error}")))?;
    receiver.recv_timeout(limit).map_err(|_| {
        ane_error(format!(
            "{what} did not finish within {} s",
            limit.as_secs()
        ))
    })?
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> crate::Result<()> {
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if std::fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    let write = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temporary = path.with_extension(format!("tmp-{}-{write}", std::process::id()));
    std::fs::write(&temporary, bytes)?;
    std::fs::rename(&temporary, path)?;
    Ok(())
}

#[derive(Clone, Debug)]
pub struct ProgramReport {
    pub cached: bool,
    pub recompiled: bool,
    pub compile: Duration,
    pub load: Duration,
    pub directory: PathBuf,
}

pub struct Program {
    inner: Arc<ProgramInner>,
    procedures: Arc<Vec<Procedure>>,
    report: ProgramReport,
}

struct Loaded {
    model: Shared<AnyObject>,
    url: Shared<AnyObject>,
    key: Shared<AnyObject>,
    procedures: Vec<Procedure>,
    cached: bool,
    recompiled: bool,
    compile: Duration,
    load: Duration,
}

#[expect(unsafe_code)]
fn object_for_key(dictionary: &AnyObject, key: &str) -> Option<Retained<AnyObject>> {
    let key = NSString::from_str(key);
    unsafe { msg_send![dictionary, objectForKey: &*key] }
}

#[expect(unsafe_code)]
fn array_items(array: &AnyObject) -> Vec<Retained<AnyObject>> {
    let count: usize = unsafe { msg_send![array, count] };
    (0..count)
        .filter_map(|index| {
            let item: Option<Retained<AnyObject>> =
                unsafe { msg_send![array, objectAtIndex: index] };
            item
        })
        .collect()
}

#[expect(unsafe_code)]
fn number(object: &AnyObject) -> u32 {
    unsafe { msg_send![object, unsignedIntValue] }
}

#[expect(unsafe_code)]
fn string(object: &AnyObject) -> String {
    unsafe {
        let raw: *const c_char = msg_send![object, UTF8String];
        if raw.is_null() {
            String::new()
        } else {
            CStr::from_ptr(raw).to_string_lossy().into_owned()
        }
    }
}

#[expect(unsafe_code)]
fn describe(model: &AnyObject) -> crate::Result<Vec<Procedure>> {
    let missing = || ane_error("the ANE model does not describe its procedures");
    let attributes: Option<Retained<AnyObject>> = unsafe { msg_send![model, modelAttributes] };
    let attributes = attributes.ok_or_else(missing)?;
    let description = object_for_key(&attributes, "ANEFModelDescription").ok_or_else(missing)?;
    let symbols = object_for_key(&description, "kANEFModelInputSymbolsArrayKey")
        .map(|array| array_items(&array))
        .ok_or_else(missing)?;
    let names =
        object_for_key(&description, "kANEFModelProcedureNameToIDMapKey").ok_or_else(missing)?;
    let entries = object_for_key(&description, "ANEFModelProcedures")
        .map(|array| array_items(&array))
        .ok_or_else(missing)?;
    let mut procedures = (0..entries.len())
        .map(|_| Procedure {
            name: String::new(),
            inputs: Vec::new(),
            input_symbols: Vec::new(),
            output_symbol: 0,
        })
        .collect::<Vec<_>>();
    let keys: Option<Retained<AnyObject>> = unsafe { msg_send![&*names, allKeys] };
    for key in keys.map_or_default(|keys| array_items(&keys)) {
        let id = object_for_key(&names, &string(&key)).map(|id| number(&id));
        let procedure = id
            .and_then(|id| procedures.get_mut(id as usize))
            .ok_or_else(|| ane_error("ANE procedure id out of range"))?;
        procedure.name = string(&key);
    }
    for entry in entries {
        let id = object_for_key(&entry, "ANEFModelProcedureID")
            .map(|id| number(&id))
            .ok_or_else(missing)?;
        let procedure = procedures
            .get_mut(id as usize)
            .ok_or_else(|| ane_error("ANE procedure id out of range"))?;
        let outputs = object_for_key(&entry, "ANEFModelOutputSymbolIndexArray")
            .map_or_default(|array| array_items(&array));
        let [output] = outputs.as_slice() else {
            return Err(ane_error("ANE procedure with other than one output"));
        };
        procedure.output_symbol = number(output);
        for symbol in object_for_key(&entry, "ANEFModelInputSymbolIndexArray")
            .map_or_default(|array| array_items(&array))
        {
            let index = number(&symbol);
            let name = symbols
                .get(index as usize)
                .ok_or_else(|| ane_error("ANE input symbol out of range"))?;
            procedure.input_symbols.push(index);
            procedure.inputs.push(string(name));
        }
    }
    Ok(procedures)
}

#[expect(unsafe_code)]
fn compile_and_load(directory: &Path, key: &str) -> crate::Result<Loaded> {
    let api = api()?;
    let url =
        NSURL::fileURLWithPath_isDirectory(&NSString::from_str(&directory.to_string_lossy()), true);
    let key = NSString::from_str(key);
    let model = catch("_ANEModel modelAtURL:key:", || {
        let model: Option<Retained<AnyObject>> =
            unsafe { msg_send![api.model, modelAtURL: &*url, key: &*key] };
        model
    })?
    .ok_or_else(|| ane_error("_ANEModel modelAtURL:key: returned nil"))?;
    let options = NSDictionary::from_slices(
        &[
            &*NSString::from_str("kANEFModelType"),
            &*NSString::from_str("kANEFNetPlistFilenameKey"),
        ],
        &[
            &*NSString::from_str("kANEFModelMIL"),
            &*NSString::from_str("model.mil"),
        ],
    );
    let empty = NSDictionary::<NSString, AnyObject>::new();
    let client = &*api.client.0;
    let compile = || -> crate::Result<()> {
        catch("ANE compile", || {
            let result: Result<(), Retained<NSError>> = unsafe {
                msg_send![client, compileModel: &*model, options: &*options, qos: QOS, error: _]
            };
            result
        })?
        .map_err(|error| ane_error(format!("ANE compile failed: {}", error_text(&error))))
    };
    let load = || -> crate::Result<Result<(), String>> {
        catch("ANE load", || {
            let result: Result<(), Retained<NSError>> = unsafe {
                msg_send![client, loadModel: &*model, options: &*empty, qos: QOS, error: _]
            };
            result.map_err(|error| error_text(&error))
        })
    };
    let started = Instant::now();
    let cached = catch("ANE compiledModelExistsFor", || {
        let exists: bool = unsafe { msg_send![client, compiledModelExistsFor: &*model] };
        exists
    })?;
    if !cached {
        compile()?;
    }
    let compile_time = started.elapsed();
    let started = Instant::now();
    let recompiled = if let Err(reason) = load()? {
        eprintln!("ane: load failed ({reason}); purging and recompiling");
        catch("ANE purge", || {
            let (): () = unsafe { msg_send![client, purgeCompiledModel: &*model] };
        })?;
        compile()?;
        load()?.map_err(|reason| ane_error(format!("ANE load failed: {reason}")))?;
        true
    } else {
        false
    };
    let load_time = started.elapsed();
    let procedures = catch("ANE modelAttributes", || describe(&model))??;
    Ok(Loaded {
        model: Shared(model),
        url: Shared(Retained::into_super(url).into()),
        key: Shared(Retained::into_super(key).into()),
        procedures,
        cached: cached && !recompiled,
        recompiled,
        compile: compile_time,
        load: load_time,
    })
}

impl Program {
    pub fn compile(mil: &str, blob: &[u8], tag: &str, limit: Duration) -> crate::Result<Self> {
        api()?;
        let key = format!("{:016x}", fnv1a(blob, fnv1a(mil.as_bytes(), FNV_OFFSET)));
        let tag_dir = user_cache_dir()?.join(tag);
        let directory = tag_dir.join(&key);
        std::fs::create_dir_all(&directory)?;
        // Each MIL/weights revision gets a new key; drop the stale ones so the cache stays one entry.
        if let Ok(entries) = std::fs::read_dir(&tag_dir) {
            for entry in entries.flatten() {
                if entry.file_name() != key.as_str() {
                    let _ = std::fs::remove_dir_all(entry.path());
                }
            }
        }
        write_if_changed(&directory.join("model.mil"), mil.as_bytes())?;
        write_if_changed(&directory.join("weights.bin"), blob)?;
        let path = directory.clone();
        let loaded = on_service_thread("ANE compile/load", limit, move || {
            compile_and_load(&path, &key)
        })?;
        Ok(Self {
            inner: Arc::new(ProgramInner {
                model: loaded.model,
                _url: loaded.url,
                _key: loaded.key,
            }),
            procedures: Arc::new(loaded.procedures),
            report: ProgramReport {
                cached: loaded.cached,
                recompiled: loaded.recompiled,
                compile: loaded.compile,
                load: loaded.load,
                directory,
            },
        })
    }

    #[must_use]
    pub const fn report(&self) -> &ProgramReport {
        &self.report
    }

    #[must_use]
    pub fn procedure(&self, name: &str) -> Option<usize> {
        self.procedures
            .iter()
            .position(|procedure| procedure.name == name)
    }

    #[must_use]
    pub fn inputs(&self, index: usize) -> &[String] {
        self.procedures
            .get(index)
            .map_or(&[], |procedure| procedure.inputs.as_slice())
    }

    #[expect(unsafe_code)]
    pub fn bind(
        &self,
        index: usize,
        inputs: &[&Surface],
        output: &Surface,
    ) -> crate::Result<Binding> {
        let api = api()?;
        let procedure = self
            .procedures
            .get(index)
            .ok_or_else(|| ane_error("ANE bind: no such procedure"))?;
        if inputs.len() != procedure.inputs.len() {
            return Err(ane_error("ANE bind: input count mismatch"));
        }
        autoreleasepool(|_| {
            let wrap = |surface: &Surface| -> crate::Result<Retained<AnyObject>> {
                catch("_ANEIOSurfaceObject objectWithIOSurface:", || {
                    let object: Option<Retained<AnyObject>> =
                        unsafe { msg_send![api.surface, objectWithIOSurface: surface.raw()] };
                    object
                })?
                .ok_or_else(|| ane_error("_ANEIOSurfaceObject returned nil"))
            };
            let objects = inputs
                .iter()
                .map(|surface| wrap(surface))
                .collect::<crate::Result<Vec<_>>>()?;
            let indices = procedure
                .input_symbols
                .iter()
                .map(|&symbol| NSNumber::new_u32(symbol))
                .collect::<Vec<_>>();
            Ok(Binding {
                inputs: Shared(NSArray::from_retained_slice(&objects)),
                input_indices: Shared(NSArray::from_retained_slice(&indices)),
                outputs: Shared(NSArray::from_retained_slice(&[wrap(output)?])),
                output_indices: Shared(NSArray::from_retained_slice(&[NSNumber::new_u32(
                    procedure.output_symbol,
                )])),
                procedure: Shared(NSNumber::new_usize(index)),
                program: Arc::clone(&self.inner),
            })
        })
    }
}

pub struct Binding {
    inputs: Shared<NSArray<AnyObject>>,
    input_indices: Shared<NSArray<NSNumber>>,
    outputs: Shared<NSArray<AnyObject>>,
    output_indices: Shared<NSArray<NSNumber>>,
    procedure: Shared<NSNumber>,
    program: Arc<ProgramInner>,
}

impl Binding {
    #[expect(unsafe_code)]
    fn request(&self, api: &Api, events: Option<&AnyObject>) -> crate::Result<Retained<AnyObject>> {
        let none: Option<&AnyObject> = None;
        catch("_ANERequest creation", || {
            let request: Option<Retained<AnyObject>> = unsafe {
                msg_send![
                    api.request,
                    requestWithInputs: &*self.inputs.0,
                    inputIndices: &*self.input_indices.0,
                    outputs: &*self.outputs.0,
                    outputIndices: &*self.output_indices.0,
                    weightsBuffer: none,
                    perfStats: none,
                    procedureIndex: &*self.procedure.0,
                    sharedEvents: events,
                    transactionHandle: none
                ]
            };
            request
        })?
        .ok_or_else(|| ane_error("ANE request creation failed"))
    }

    #[expect(unsafe_code)]
    pub fn evaluate(&self) -> crate::Result<Duration> {
        let api = api()?;
        autoreleasepool(|_| {
            let request = self.request(api, None)?;
            let empty = NSDictionary::<NSString, AnyObject>::new();
            let started = Instant::now();
            catch("ANE evaluate", || {
                let result: Result<(), Retained<NSError>> = unsafe {
                    msg_send![&*api.client.0, evaluateWithModel: &*self.program.model.0, options: &*empty, request: &*request, qos: QOS, error: _]
                };
                result
            })?
            .map_err(|error| ane_error(format!("ANE evaluate failed: {}", error_text(&error))))?;
            Ok(started.elapsed())
        })
    }

    #[expect(unsafe_code)]
    pub(super) fn enqueue(
        &self,
        wait_event: &ProtocolObject<dyn MTLSharedEvent>,
        wait: u64,
        signal_event: &ProtocolObject<dyn MTLSharedEvent>,
        signal: u64,
        done: Box<dyn FnOnce(bool) + Send>,
    ) -> crate::Result<()> {
        let api = api()?;
        let wait_object: &AnyObject = wait_event.as_ref();
        let signal_object: &AnyObject = signal_event.as_ref();
        let port = sel!(eventPort);
        if !wait_object.class().responds_to(port) || !signal_object.class().responds_to(port) {
            return Err(ane_error(
                "the Metal shared event has no eventPort (Metal API validation on?)",
            ));
        }
        autoreleasepool(|_| {
            let signal_entry = catch("_ANESharedSignalEvent", || {
                let entry: Option<Retained<AnyObject>> = unsafe {
                    msg_send![api.signal_event, signalEventWithValue: signal, symbolIndex: 0_u32, eventType: 0_i64, sharedEvent: signal_object]
                };
                entry
            })?
            .ok_or_else(|| ane_error("ANE signal event creation failed"))?;
            let wait_entry = catch("_ANESharedWaitEvent", || {
                let entry: Option<Retained<AnyObject>> = unsafe {
                    msg_send![api.wait_event, waitEventWithValue: wait, sharedEvent: wait_object, eventType: 0_u64]
                };
                entry
            })?
            .ok_or_else(|| ane_error("ANE wait event creation failed"))?;
            let signals = NSArray::from_retained_slice(&[signal_entry]);
            let waits = NSArray::from_retained_slice(&[wait_entry]);
            let events = catch("_ANESharedEvents", || {
                let events: Option<Retained<AnyObject>> = unsafe {
                    msg_send![api.events, sharedEventsWithSignalEvents: &*signals, waitEvents: &*waits]
                };
                events
            })?
            .ok_or_else(|| ane_error("ANE shared events creation failed"))?;
            let request = self.request(api, Some(&events))?;
            let done = Mutex::new(Some(done));
            let handler = RcBlock::new(move |success: Bool, _error: *mut AnyObject| {
                let once = lock(&done).take();
                if let Some(done) = once {
                    done(success.as_bool());
                }
            });
            catch("ANE setCompletionHandler:", || {
                let (): () = unsafe { msg_send![&*request, setCompletionHandler: &*handler] };
            })?;
            let empty = NSDictionary::<NSString, AnyObject>::new();
            catch("ANE evaluate (async)", || {
                let result: Result<(), Retained<NSError>> = unsafe {
                    msg_send![&*api.client.0, evaluateWithModel: &*self.program.model.0, options: &*empty, request: &*request, qos: QOS, error: _]
                };
                result
            })?
            .map_err(|error| {
                ane_error(format!("ANE evaluate (async) failed: {}", error_text(&error)))
            })
        })
    }
}
