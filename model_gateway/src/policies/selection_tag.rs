//! The class of a request's latest cache-aware pick, carried to the stream that answers from that
//! worker for `smg_selection_time_to_first_token_seconds`.

use std::{cell::RefCell, future::Future, sync::Arc};

use smg_worker::identity::basic::Worker;

/// One pick's class, as `smg_selection_decisions_total` labels it.
/// Tree routing can infer holders from recent mesh dispatches without confirming KV residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PickClass {
    pub selection: &'static str,
    pub outcome: &'static str,
}

/// No worker the decision read holds a prefix of the request.
pub const MISS: &str = "miss";
/// The pick matches the deepest indexed or predicted prefix the decision read.
pub const DEEPEST_HOLDER: &str = "deepest_holder";
/// The pick holds a shorter prefix than the deepest the decision read.
pub const SHALLOWER_HOLDER: &str = "shallower_holder";
/// The pick holds no prefix of the request, as the decision read every holder.
pub const NON_HOLDER: &str = "non_holder";
/// The pick is not among the deepest holders gathered and its own depth was not read: it may hold
/// a shorter prefix, none, or as deep a one where the gather sampled many tied holders.
pub const NOT_DEEPEST: &str = "not_deepest";

/// The outcome label of a pick that holds `held` of the request's prefix, where `deepest` is the
/// longest prefix any worker the decision read holds, in the unit of `held`.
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

struct Noted {
    worker: Arc<dyn Worker>,
    class: PickClass,
}

tokio::task_local! {
    static LATEST: RefCell<Option<Noted>>;
}

/// Not an `async fn`: that would keep `future` beside the scope, doubling its size in the
/// per-request box.
pub(crate) fn scope<F: Future>(future: F) -> impl Future<Output = F::Output> {
    LATEST.scope(RefCell::new(None), future)
}

pub(crate) fn note(worker: &Arc<dyn Worker>, class: PickClass) {
    let _ = LATEST.try_with(|latest| {
        *latest.borrow_mut() = Some(Noted {
            worker: Arc::clone(worker),
            class,
        });
    });
}

pub(crate) fn clear() {
    let _ = LATEST.try_with(|latest| latest.borrow_mut().take());
}

pub(crate) fn kept<R>(pick: impl FnOnce() -> R) -> R {
    let before = LATEST
        .try_with(|latest| latest.borrow_mut().take())
        .ok()
        .flatten();
    let picked = pick();
    let _ = LATEST.try_with(|latest| *latest.borrow_mut() = before);
    picked
}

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
