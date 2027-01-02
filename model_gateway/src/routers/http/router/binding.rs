//! Resolve the winner and its registration in the same publication.

#[cfg(test)]
use std::future::Future;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use smg_worker::{
    dispatch::{DispatchGate, DispatchHandoff},
    http_dispatch::{HttpDispatch, MissingHttpDispatch},
    identity::basic::Worker,
};

use super::{placement, ModelWorkerSnapshot, RelaySource, RoutingPool, WorkerRegistry};

#[cfg(test)]
tokio::task_local! {
    static BEFORE_RESERVE: std::cell::RefCell<Option<Box<dyn FnOnce() + Send>>>;
}

#[cfg(test)]
pub(super) fn before_reserve<R>(
    hook: impl FnOnce() + Send + 'static,
    future: impl Future<Output = R>,
) -> impl Future<Output = R> {
    BEFORE_RESERVE.scope(std::cell::RefCell::new(Some(Box::new(hook))), future)
}

#[derive(Debug)]
pub(super) struct HttpSelection<T> {
    target: T,
    dispatch: HttpDispatch,
    replay_vetoed: AtomicBool,
}

pub(super) fn bind_placement(
    snapshot: &ModelWorkerSnapshot,
    placed: placement::Placed,
) -> Result<HttpSelection<placement::Placed>, MissingHttpDispatch> {
    let dispatch = snapshot.routing().http_dispatch_for(placed.worker())?;
    Ok(HttpSelection::new(placed, dispatch))
}

pub(super) fn regular_at(
    fleet: &ModelWorkerSnapshot,
    position: usize,
) -> Result<HttpSelection<Arc<dyn Worker>>, MissingHttpDispatch> {
    let worker = fleet
        .pool(RoutingPool::HttpRegular)
        .get(position)
        .ok_or(MissingHttpDispatch)?;
    let dispatch = fleet.routing().http_dispatch_at(position)?;
    Ok(HttpSelection::new(Arc::clone(worker), dispatch))
}

/// A shadow keeps its original binding for the send and late outcome accounting.
pub(crate) struct CopyDispatch(pub(super) HttpSelection<placement::Placed>);

impl CopyDispatch {
    pub(crate) fn bind(
        snapshot: &ModelWorkerSnapshot,
        placed: placement::Placed,
    ) -> Result<Self, &'static str> {
        bind_placement(snapshot, placed)
            .map(Self)
            .map_err(|_| "worker_changed")
    }

    pub(crate) fn placed(&self) -> &placement::Placed {
        self.0.target()
    }

    pub(crate) fn is_current(&self, registry: &WorkerRegistry) -> bool {
        registry.is_current_http_dispatch(self.placed().worker(), &self.0.dispatch)
    }

    pub(crate) fn record_outcome(&self, registry: &WorkerRegistry, status: u16) -> Option<()> {
        let worker = self.placed().worker();
        registry
            .with_current_http_dispatch(worker, &self.0.dispatch, || worker.record_outcome(status))
    }
}

#[derive(Clone, Debug)]
pub(super) struct Fenced;

impl<T> HttpSelection<T> {
    fn new(target: T, dispatch: &HttpDispatch) -> Self {
        Self {
            target,
            dispatch: dispatch.clone(),
            replay_vetoed: AtomicBool::new(false),
        }
    }

    pub(super) fn target(&self) -> &T {
        &self.target
    }

    pub(super) fn tracked_gate(&self) -> Option<&Arc<DispatchGate>> {
        match &self.dispatch {
            HttpDispatch::Tracked(gate) => Some(gate),
            _ => None,
        }
    }

    pub(super) fn closed(&self) -> bool {
        self.tracked_gate().is_some_and(|gate| !gate.is_accepting())
    }

    /// Only a published exemption can admit a send without a handoff.
    pub(super) fn reserve(&self) -> Result<Option<DispatchHandoff>, Fenced> {
        #[cfg(test)]
        if let Ok(Some(hook)) = BEFORE_RESERVE.try_with(std::cell::RefCell::take) {
            hook();
        }
        match &self.dispatch {
            HttpDispatch::Tracked(gate) => Arc::clone(gate).try_reserve().map(Some).ok_or(Fenced),
            HttpDispatch::Exempt => Ok(None),
            _ => Err(Fenced),
        }
    }

    /// Record only an actual replay veto, not a later fence racing a wire error.
    pub(super) fn reserve_replay(&self) -> Result<Option<DispatchHandoff>, Fenced> {
        self.reserve()
            .inspect_err(|_| self.replay_vetoed.store(true, Ordering::Relaxed))
    }

    pub(super) fn replay_vetoed(&self) -> bool {
        self.replay_vetoed.load(Ordering::Relaxed)
    }
}

impl HttpSelection<placement::Placed> {
    pub(super) fn relay_source(&self, model_id: &str, route: &'static str) -> RelaySource {
        RelaySource::new(model_id, route, Arc::clone(self.target.worker()))
    }
}
