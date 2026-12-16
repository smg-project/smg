//! The class of a request's latest prefill or single-worker pick, carried from
//! the cache-aware decision that made it to the stream that answers from that
//! worker, where `smg_selection_time_to_first_token_seconds` files the answer's first token
//! under it.
//!
//! The gRPC pipeline runs each request inside `scope`. A cache-aware
//! decision notes its pick (`note`); an attempt's dispatch metadata takes
//! the class of the pick its own worker came from (`class_for`), so a pick
//! made for another worker (a declined prefill, an encoder, an earlier
//! attempt) is never read as this attempt's.

use std::{cell::RefCell, future::Future, sync::Arc};

use smg_worker::identity::basic::Worker;

/// One pick's class, as `smg_selection_decisions_total` labels it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PickClass {
    /// The selection policy that decided (`cache-aware-default`).
    pub selection: &'static str,
    /// The pick against the deepest prefix the decision read; see [`outcome`].
    pub outcome: &'static str,
}

/// No worker the decision read holds a prefix of the request.
pub const MISS: &str = "miss";
/// The pick holds the deepest prefix the decision read.
pub const DEEPEST_HOLDER: &str = "deepest_holder";
/// The pick holds a shorter prefix than the deepest the decision read.
pub const SHALLOWER_HOLDER: &str = "shallower_holder";
/// The pick holds no prefix of the request, as the decision read every holder.
pub const NON_HOLDER: &str = "non_holder";
/// The pick is not among the deepest holders the decision gathered, and the
/// decision read no depth of its own: it may hold a shorter prefix or none,
/// or as deep a one where the gather drew a sample of many tied holders.
pub const NOT_DEEPEST: &str = "not_deepest";

/// The outcome of a pick that holds `held` of the request's prefix, where the
/// deepest any worker the decision read holds is `deepest` (both in one
/// unit, as the tree or the KV index held them at the decision).
/// `every_holder_read` says the decision read each holder's own depth;
/// without it a pick outside the deepest holders whose depth it did not read
/// (`held` at zero) is [`NOT_DEEPEST`], not a [`NON_HOLDER`].
pub fn outcome(held: f64, deepest: f64, every_holder_read: bool) -> &'static str {
    if deepest <= 0.0 {
        MISS
    } else if held >= deepest {
        DEEPEST_HOLDER
    } else if held > 0.0 {
        SHALLOWER_HOLDER
    } else if every_holder_read {
        NON_HOLDER
    } else {
        NOT_DEEPEST
    }
}

/// The request's latest pick: the worker it chose and its class.
struct Noted {
    worker: Arc<dyn Worker>,
    class: PickClass,
}

tokio::task_local! {
    static LATEST: RefCell<Option<Noted>>;
}

/// Run `future` with a slot for the picks it makes. Not an `async fn`: that
/// would keep `future` as its argument beside the scope that holds it, twice
/// its size in the box the pipeline allocates per request.
pub(crate) fn scope<F: Future>(future: F) -> impl Future<Output = F::Output> {
    LATEST.scope(RefCell::new(None), future)
}

/// Note `worker` as the request's latest pick, of class `class`; outside a
/// scope, nothing.
pub(crate) fn note(worker: &Arc<dyn Worker>, class: PickClass) {
    let _ = LATEST.try_with(|latest| {
        *latest.borrow_mut() = Some(Noted {
            worker: Arc::clone(worker),
            class,
        });
    });
}

/// Forget the request's latest pick, as a retry's reselection starts.
pub(crate) fn clear() {
    let _ = LATEST.try_with(|latest| latest.borrow_mut().take());
}

/// Run `pick` and keep the request's latest pick as it was before: for a pick
/// that never answers the request's prompt (an encoder).
pub(crate) fn kept<R>(pick: impl FnOnce() -> R) -> R {
    let before = LATEST
        .try_with(|latest| latest.borrow_mut().take())
        .ok()
        .flatten();
    let picked = pick();
    let _ = LATEST.try_with(|latest| *latest.borrow_mut() = before);
    picked
}

/// The class of the request's latest pick where it chose `worker`. The class
/// is the attempt's, not one admission pass's: a later pass that lands on
/// the same worker without a cache-aware decision (a relaxed pair) reads the
/// class of the pick an earlier pass of the attempt made for it.
pub(crate) fn class_for(worker: &dyn Worker) -> Option<PickClass> {
    LATEST
        .try_with(|latest| {
            latest
                .borrow()
                .as_ref()
                .filter(|noted| noted.worker.url() == worker.url())
                .map(|noted| noted.class)
        })
        .ok()
        .flatten()
}

#[cfg(test)]
#[path = "../../tests/unit/policies/selection_tag/tests.rs"]
mod tests;
