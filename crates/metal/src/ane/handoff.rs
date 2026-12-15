//! GPU/ANE ordering via `MTLSharedEvent` handoff with watchdog.

use std::collections::HashMap;

use std::ptr::NonNull;

use std::sync::{Arc, Condvar, Mutex, PoisonError};

use std::time::{Duration, Instant};

use block2::RcBlock;

use objc2::runtime::ProtocolObject;

use objc2_metal::{MTLDevice, MTLSharedEvent, MTLSharedEventListener};

use crate::context::MetalContext;

use super::api::{Shared, ane_error, lock};

use super::program::Binding;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Queued,
    Started(Instant),
    Succeeded,
    Failed,
}

struct HandoffInner {
    ready_value: u64,
    done_value: u64,
    jobs: HashMap<u64, Phase>,
    next_job: u64,
    outstanding: usize,
    retired: Option<String>,
    stop: bool,
    deadline: Option<Instant>,
}

struct HandoffState {
    ready: Shared<ProtocolObject<dyn MTLSharedEvent>>,
    done: Shared<ProtocolObject<dyn MTLSharedEvent>>,
    listener: Shared<MTLSharedEventListener>,
    bound: Duration,
    inner: Mutex<HandoffInner>,
    changed: Condvar,
}

impl HandoffState {
    fn retire_locked(&self, inner: &mut HandoffInner, why: &str) {
        if inner.retired.is_none() {
            inner.retired = Some(why.to_owned());
        }
        if self.ready.0.signaledValue() < inner.ready_value {
            self.ready.0.setSignaledValue(inner.ready_value);
        }
        if self.done.0.signaledValue() < inner.done_value {
            self.done.0.setSignaledValue(inner.done_value);
        }
        self.changed.notify_all();
    }

    fn report(&self, job: u64, ok: bool) {
        let mut inner = lock(&self.inner);
        inner.outstanding = inner.outstanding.saturating_sub(1);
        let phase = inner.jobs.get(&job).copied();
        if matches!(phase, Some(Phase::Queued | Phase::Started(_))) {
            if ok {
                inner.jobs.insert(job, Phase::Succeeded);
            } else {
                inner.jobs.insert(job, Phase::Failed);
                self.retire_locked(&mut inner, "a Neural Engine evaluation failed");
            }
        }
        drop(inner);
        self.changed.notify_all();
    }

    fn watch(&self) {
        let mut inner = lock(&self.inner);
        loop {
            if inner.stop {
                return;
            }
            let now = Instant::now();
            let mut earliest: Option<Instant> = None;
            let mut expired = false;
            for phase in inner.jobs.values_mut() {
                if let Phase::Started(started) = *phase {
                    let deadline = started + self.bound;
                    if deadline <= now {
                        *phase = Phase::Failed;
                        expired = true;
                    } else {
                        earliest = Some(earliest.map_or(deadline, |e| e.min(deadline)));
                    }
                }
            }
            if expired {
                let why = format!(
                    "a Neural Engine evaluation did not complete within {} ms",
                    self.bound.as_millis()
                );
                self.retire_locked(&mut inner, &why);
            }
            match inner.deadline {
                Some(deadline) if deadline <= now => {
                    inner.deadline = None;
                    self.retire_locked(&mut inner, "a Neural Engine chunk passed its deadline");
                }
                Some(deadline) => earliest = Some(earliest.map_or(deadline, |e| e.min(deadline))),
                None => {}
            }
            inner = match earliest {
                Some(deadline) => {
                    self.changed
                        .wait_timeout(inner, deadline.saturating_duration_since(now))
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
                None => self
                    .changed
                    .wait(inner)
                    .unwrap_or_else(PoisonError::into_inner),
            };
        }
    }
}

pub struct Handoff {
    state: Arc<HandoffState>,
    watchdog: Option<std::thread::JoinHandle<()>>,
}

impl Handoff {
    pub fn new(context: &MetalContext, bound: Duration) -> crate::Result<Self> {
        let event = || {
            context
                .device()
                .newSharedEvent()
                .map(Shared)
                .ok_or_else(|| ane_error("newSharedEvent returned nil"))
        };
        let ready = event()?;
        let done = event()?;
        let inner = HandoffInner {
            ready_value: ready.0.signaledValue(),
            done_value: done.0.signaledValue(),
            jobs: HashMap::new(),
            next_job: 0,
            outstanding: 0,
            retired: None,
            stop: false,
            deadline: None,
        };
        let state = Arc::new(HandoffState {
            ready,
            done,
            listener: Shared(MTLSharedEventListener::sharedListener()),
            bound,
            inner: Mutex::new(inner),
            changed: Condvar::new(),
        });
        let watched = Arc::clone(&state);
        let watchdog = std::thread::Builder::new()
            .name("ane-watchdog".into())
            .spawn(move || watched.watch())
            .map_err(|error| ane_error(format!("watchdog thread: {error}")))?;
        Ok(Self {
            state,
            watchdog: Some(watchdog),
        })
    }

    #[must_use]
    pub fn ready_event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.state.ready.0
    }

    #[must_use]
    pub fn done_event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.state.done.0
    }

    #[must_use]
    pub fn next_ready(&self) -> u64 {
        let mut inner = lock(&self.state.inner);
        inner.ready_value += 1;
        if inner.retired.is_some() && self.state.ready.0.signaledValue() < inner.ready_value {
            self.state.ready.0.setSignaledValue(inner.ready_value);
        }
        inner.ready_value
    }

    #[must_use]
    pub fn next_done(&self) -> u64 {
        let mut inner = lock(&self.state.inner);
        inner.done_value += 1;
        if inner.retired.is_some() && self.state.done.0.signaledValue() < inner.done_value {
            self.state.done.0.setSignaledValue(inner.done_value);
        }
        inner.done_value
    }

    #[expect(unsafe_code)]
    pub fn queue(&self, binding: &Binding, ready: u64, done: u64) {
        let state = &self.state;
        let job = {
            let mut inner = lock(&state.inner);
            inner.next_job += 1;
            let job = inner.next_job;
            if inner.retired.is_some() {
                inner.jobs.insert(job, Phase::Failed);
                return;
            }
            inner.jobs.insert(job, Phase::Queued);
            inner.outstanding += 1;
            job
        };
        let reporter = Arc::clone(state);
        let started = binding.enqueue(
            &state.ready.0,
            ready,
            &state.done.0,
            done,
            Box::new(move |ok| reporter.report(job, ok)),
        );
        if let Err(error) = started {
            let mut inner = lock(&state.inner);
            inner.outstanding = inner.outstanding.saturating_sub(1);
            inner.jobs.insert(job, Phase::Failed);
            let why = format!("a Neural Engine evaluation could not start: {error}");
            state.retire_locked(&mut inner, &why);
            drop(inner);
            return;
        }
        let watched = Arc::clone(state);
        let notify = RcBlock::new(
            move |_event: NonNull<ProtocolObject<dyn MTLSharedEvent>>, _value: u64| {
                let mut inner = lock(&watched.inner);
                let Some(phase @ Phase::Queued) = inner.jobs.get_mut(&job) else {
                    return;
                };
                *phase = Phase::Started(Instant::now());
                drop(inner);
                watched.changed.notify_all();
            },
        );
        unsafe {
            state.ready.0.notifyListener_atValue_block(
                &state.listener.0,
                ready,
                RcBlock::as_ptr(&notify),
            );
        }
    }

    pub fn finish(&self) -> bool {
        let state = &self.state;
        let mut inner = lock(&state.inner);
        inner.deadline = None;
        let settled = |inner: &HandoffInner| {
            inner.jobs.values().any(|phase| *phase == Phase::Failed)
                || inner.jobs.values().all(|phase| *phase == Phase::Succeeded)
        };
        let deadline = Instant::now() + state.bound;
        while !settled(&inner) {
            let now = Instant::now();
            if now >= deadline {
                let why = format!(
                    "a Neural Engine evaluation did not report within {} ms of its command",
                    state.bound.as_millis()
                );
                state.retire_locked(&mut inner, &why);
                break;
            }
            inner = state
                .changed
                .wait_timeout(inner, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        let ok =
            inner.retired.is_none() && inner.jobs.values().all(|phase| *phase == Phase::Succeeded);
        inner.jobs.clear();
        ok
    }
}

impl Drop for Handoff {
    fn drop(&mut self) {
        let state = &self.state;
        let mut inner = lock(&state.inner);
        state.retire_locked(&mut inner, "the handoff ended");
        let deadline = Instant::now() + state.bound;
        while inner.outstanding > 0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            inner = state
                .changed
                .wait_timeout(inner, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        inner.stop = true;
        state.changed.notify_all();
        drop(inner);
        if let Some(watchdog) = self.watchdog.take() {
            let _ = watchdog.join();
        }
    }
}
