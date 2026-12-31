use std::{
    collections::{hash_map::Entry, HashMap},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

use parking_lot::Mutex;
use tokio::sync::{oneshot, watch};
use tonic::Status;

#[cfg(test)]
thread_local! {
    static ONESHOT_CREATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_oneshot_creation() {
    ONESHOT_CREATIONS.with(|count| count.set(count.get() + 1));
}

/// Why a registered request's stream is being cancelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CancelReason {
    Abort,
    /// The stream ends with a status, never with a completion the caller could read as a short
    /// answer.
    Shutdown,
}

pub(crate) const SHUTDOWN_MESSAGE: &str =
    "servicer shutting down: the engine went away before the request completed";

/// The Python servicer package's `warmup.py` builds these ids (its tests pin the form); while
/// readiness is held, only these are admitted.
pub(crate) const WARMUP_REQUEST_ID_PREFIX: &str = "smg-warmup-";

pub(crate) fn is_warmup_request_id(request_id: &str, nonce: Option<&str>) -> bool {
    let Some(rest) = request_id.strip_prefix(WARMUP_REQUEST_ID_PREFIX) else {
        return false;
    };
    let ordinal = match nonce {
        Some(nonce) => match rest
            .strip_prefix(nonce)
            .and_then(|rest| rest.strip_prefix('-'))
        {
            Some(ordinal) => ordinal,
            None => return false,
        },
        None => rest,
    };
    !ordinal.is_empty() && ordinal.bytes().all(|b| b.is_ascii_digit())
}

type RegistryEntry = (u64, oneshot::Sender<CancelReason>);

/// Why registering a realtime session in [`RequestRegistry`] failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SessionRegisterError {
    Draining,
    WarmingUp,
    Duplicate,
}

#[derive(Default)]
struct RegistryTables {
    requests: HashMap<Arc<str>, RegistryEntry>,
    /// Long-lived realtime sessions share the drain, warm-up, and shutdown boundaries with unary
    /// requests without inflating `len()` or `active()` and without colliding with `Abort` ids.
    sessions: HashMap<Arc<str>, RegistryEntry>,
    next_generation: u64,
}

/// The generation tells an id reused after an abort apart from the stream that first registered it.
pub(crate) struct RequestRegistry {
    entries: Mutex<RegistryTables>,
    draining: AtomicBool,
    warming: AtomicBool,
    shutting_down: AtomicBool,
    warmup_nonce: Option<String>,
    active: AtomicUsize,
    shutdown_epoch: watch::Sender<u64>,
}

impl Default for RequestRegistry {
    fn default() -> Self {
        let (shutdown_epoch, _) = watch::channel(0);
        Self {
            entries: Mutex::default(),
            draining: AtomicBool::new(false),
            warming: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            warmup_nonce: None,
            active: AtomicUsize::new(0),
            shutdown_epoch,
        }
    }
}

pub(crate) struct Registration {
    registry: Arc<RequestRegistry>,
    request_id: Arc<str>,
    generation: u64,
    counted: bool,
}

impl Drop for Registration {
    fn drop(&mut self) {
        if self.counted {
            self.registry.active.fetch_sub(1, Ordering::AcqRel);
        }
        let mut tables = self.registry.entries.lock();
        if let Entry::Occupied(entry) = tables.requests.entry(Arc::clone(&self.request_id)) {
            if entry.get().0 == self.generation {
                entry.remove();
            }
        }
    }
}

pub(crate) struct SessionRegistration {
    registry: Arc<RequestRegistry>,
    session_id: Arc<str>,
    generation: u64,
}

impl Drop for SessionRegistration {
    fn drop(&mut self) {
        let mut tables = self.registry.entries.lock();
        if let Entry::Occupied(entry) = tables.sessions.entry(Arc::clone(&self.session_id)) {
            if entry.get().0 == self.generation {
                entry.remove();
            }
        }
    }
}

impl RequestRegistry {
    pub(crate) fn with_warmup_nonce(warmup_nonce: Option<String>) -> Self {
        Self {
            warmup_nonce,
            ..Self::default()
        }
    }

    /// Register before the engine submit, so an `Abort` landing in the gap finds the entry.
    pub(crate) fn register(
        self: &Arc<Self>,
        request_id: &str,
    ) -> Result<(Registration, oneshot::Receiver<CancelReason>), Status> {
        self.register_as(request_id, true)
    }

    pub(crate) fn register_uncounted(
        self: &Arc<Self>,
        request_id: &str,
    ) -> Result<(Registration, oneshot::Receiver<CancelReason>), Status> {
        self.register_as(request_id, false)
    }

    /// Register a long-lived realtime session against the shared drain, warm-up, and shutdown
    /// boundaries without incrementing unary `active()` or `len()`.
    pub(crate) fn register_session(
        self: &Arc<Self>,
        session_id: &str,
    ) -> Result<(SessionRegistration, oneshot::Receiver<CancelReason>), SessionRegisterError> {
        let mut guard = self.entries.lock();
        if self.draining.load(Ordering::Acquire) {
            return Err(SessionRegisterError::Draining);
        }
        if self.warming.load(Ordering::Acquire) {
            return Err(SessionRegisterError::WarmingUp);
        }
        let tables = &mut *guard;
        let session_id: Arc<str> = Arc::from(session_id);
        match tables.sessions.entry(Arc::clone(&session_id)) {
            Entry::Occupied(_) => Err(SessionRegisterError::Duplicate),
            Entry::Vacant(slot) => {
                #[cfg(test)]
                note_oneshot_creation();
                let (cancel_tx, cancel_rx) = oneshot::channel();
                let generation = tables.next_generation;
                tables.next_generation = generation.wrapping_add(1);
                slot.insert((generation, cancel_tx));
                drop(guard);
                Ok((
                    SessionRegistration {
                        registry: Arc::clone(self),
                        session_id,
                        generation,
                    },
                    cancel_rx,
                ))
            }
        }
    }

    /// Subscribe to `cancel_all` broadcasts for streams still waiting to receive `OpenSession`.
    pub(crate) fn shutdown_receiver(&self) -> watch::Receiver<u64> {
        self.shutdown_epoch.subscribe()
    }

    pub(crate) fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    fn register_as(
        self: &Arc<Self>,
        request_id: &str,
        counted: bool,
    ) -> Result<(Registration, oneshot::Receiver<CancelReason>), Status> {
        let mut guard = self.entries.lock();
        let tables = &mut *guard;
        let draining = self.draining.load(Ordering::Acquire);
        let warming = self.warming.load(Ordering::Acquire)
            && !is_warmup_request_id(request_id, self.warmup_nonce.as_deref());
        if draining || warming {
            if tables.requests.contains_key(request_id) {
                return Err(Status::already_exists(format!(
                    "request {request_id} is already in flight"
                )));
            }
            return Err(Status::unavailable(if draining {
                "servicer is draining"
            } else {
                "servicer is warming up"
            }));
        }
        let request_id: Arc<str> = Arc::from(request_id);
        match tables.requests.entry(Arc::clone(&request_id)) {
            Entry::Occupied(_) => Err(Status::already_exists(format!(
                "request {request_id} is already in flight"
            ))),
            Entry::Vacant(slot) => {
                #[cfg(test)]
                note_oneshot_creation();
                let (cancel_tx, cancel_rx) = oneshot::channel();
                let generation = tables.next_generation;
                tables.next_generation = generation.wrapping_add(1);
                slot.insert((generation, cancel_tx));
                if counted {
                    self.active.fetch_add(1, Ordering::AcqRel);
                }
                drop(guard);
                Ok((
                    Registration {
                        registry: Arc::clone(self),
                        request_id,
                        generation,
                        counted,
                    },
                    cancel_rx,
                ))
            }
        }
    }

    /// Serialize admission with the drain boundary: once closed, a zero active count cannot
    /// race with a newly admitted request.
    pub(crate) fn set_accepting(&self, accepting: bool) {
        let _entries = self.entries.lock();
        self.draining.store(!accepting, Ordering::Release);
        if accepting {
            self.shutting_down.store(false, Ordering::Release);
        }
    }

    pub(crate) fn is_accepting(&self) -> bool {
        !self.draining.load(Ordering::Acquire)
    }

    pub(crate) fn is_warming(&self) -> bool {
        self.warming.load(Ordering::Acquire)
    }

    /// Serialize admission with the warm-up boundary: the entries lock is held while the flag
    /// flips.
    pub(crate) fn set_warming(&self, warming: bool) {
        let _entries = self.entries.lock();
        self.warming.store(warming, Ordering::Release);
    }

    /// Count of request lifetimes, including aborted streams still unwinding (the map alone
    /// loses their entries before cleanup). The health probe is outside this count.
    pub(crate) fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "keeps the crate-internal abort signature unchanged across servicer callers"
    )]
    pub(crate) fn abort(&self, request_ids: &[String]) -> Result<usize, Status> {
        let mut tables = self.entries.lock();
        let mut found = 0;
        for request_id in request_ids {
            if let Some((_, cancel)) = tables.requests.remove(request_id.as_str()) {
                let _ = cancel.send(CancelReason::Abort);
                found += 1;
            }
        }
        Ok(found)
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "keeps the crate-internal cancel_all signature unchanged across servicer callers"
    )]
    pub(crate) fn cancel_all(&self) -> Result<(), crate::ServicerError> {
        let mut tables = self.entries.lock();
        for (_, (_, cancel)) in tables.requests.drain() {
            let _ = cancel.send(CancelReason::Shutdown);
        }
        for (_, (_, cancel)) in tables.sessions.drain() {
            let _ = cancel.send(CancelReason::Shutdown);
        }
        self.shutting_down.store(true, Ordering::Release);
        self.shutdown_epoch
            .send_modify(|epoch| *epoch = epoch.wrapping_add(1));
        Ok(())
    }

    pub(crate) fn len(&self) -> u32 {
        u32::try_from(self.entries.lock().requests.len()).unwrap_or(u32::MAX)
    }
}

#[cfg(test)]
#[path = "../tests/unit/requests/tests.rs"]
mod tests;
