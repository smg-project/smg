use std::{
    collections::{HashMap, VecDeque},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use futures::stream::Stream;
use tokio::sync::oneshot;
use tonic::Status;

use crate::stream::Choices;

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

/// The generation tells an id reused after an abort apart from the stream that first registered it.
#[derive(Default)]
pub(crate) struct RequestRegistry {
    entries: Mutex<HashMap<Arc<str>, RegistryEntry>>,
    generation: AtomicU64,
    draining: AtomicBool,
    warming: AtomicBool,
    warmup_nonce: Option<String>,
    active: AtomicUsize,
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
        if let Ok(mut entries) = self.registry.entries.lock() {
            if entries
                .get(&self.request_id)
                .is_some_and(|(generation, _)| *generation == self.generation)
            {
                entries.remove(&self.request_id);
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

    fn register_as(
        self: &Arc<Self>,
        request_id: &str,
        counted: bool,
    ) -> Result<(Registration, oneshot::Receiver<CancelReason>), Status> {
        let (cancel_tx, cancel_rx) = oneshot::channel();
        let generation = self.generation.fetch_add(1, Ordering::Relaxed);
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| Status::internal("request registry is poisoned"))?;
        if entries.contains_key(request_id) {
            return Err(Status::already_exists(format!(
                "request {request_id} is already in flight"
            )));
        }
        if self.draining.load(Ordering::Acquire) {
            return Err(Status::unavailable("servicer is draining"));
        }
        if self.warming.load(Ordering::Acquire)
            && !is_warmup_request_id(request_id, self.warmup_nonce.as_deref())
        {
            return Err(Status::unavailable("servicer is warming up"));
        }
        let request_id: Arc<str> = Arc::from(request_id);
        entries.insert(Arc::clone(&request_id), (generation, cancel_tx));
        if counted {
            self.active.fetch_add(1, Ordering::AcqRel);
        }
        drop(entries);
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

    /// Serialize admission with the drain boundary: once closed, a zero active count cannot
    /// race with a newly admitted request.
    pub(crate) fn set_accepting(&self, accepting: bool) {
        let _entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        self.draining.store(!accepting, Ordering::Release);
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
        let _entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        self.warming.store(warming, Ordering::Release);
    }

    /// Count of request lifetimes, including aborted streams still unwinding (the map alone
    /// loses their entries before cleanup). The health probe is outside this count.
    pub(crate) fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    pub(crate) fn abort(&self, request_ids: &[String]) -> Result<usize, Status> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| Status::internal("request registry is poisoned"))?;
        let mut found = 0;
        for request_id in request_ids {
            if let Some((_, cancel)) = entries.remove(request_id.as_str()) {
                let _ = cancel.send(CancelReason::Abort);
                found += 1;
            }
        }
        Ok(found)
    }

    pub(crate) fn cancel_all(&self) -> Result<(), crate::ServicerError> {
        let mut entries = crate::lock(&self.entries)?;
        for (_, (_, cancel)) in entries.drain() {
            let _ = cancel.send(CancelReason::Shutdown);
        }
        Ok(())
    }

    pub(crate) fn len(&self) -> u32 {
        self.entries
            .lock()
            .map(|entries| u32::try_from(entries.len()).unwrap_or(u32::MAX))
            .unwrap_or(0)
    }
}

/// A choice of a request's stream as a shutdown sees it: it may already hold its terminal
/// (the engine finished it on the tick before, or a stop string matched, and the `Complete`
/// waits for the next poll), still be open, or have ended.
pub(crate) trait HeldTerminal {
    type Response;
    /// Takes the terminal this choice already holds; `None` if still open (left as it is)
    /// or already ended.
    fn finished(&mut self) -> Option<Self::Response>;
    /// Whether the choice is neither ended nor holding its terminal.
    fn is_open(&self) -> bool;
}

/// What a shutdown yields for a request's choices, in this order: every terminal a choice
/// already holds, then whether a choice was still open (only then does the stream end with a
/// status), then the choices are dropped (which aborts the engine side). Taking the
/// terminals first keeps the completion of a request the engine finished on the tick before.
pub(crate) fn settle_shutdown<C: HeldTerminal + Stream + Unpin>(
    choices: &mut Choices<C>,
) -> (VecDeque<C::Response>, bool) {
    let finished = choices
        .iter_mut()
        .filter_map(HeldTerminal::finished)
        .collect();
    let cut = choices.iter().any(HeldTerminal::is_open);
    choices.clear();
    (finished, cut)
}

#[cfg(test)]
#[path = "../tests/unit/requests/tests.rs"]
mod tests;
