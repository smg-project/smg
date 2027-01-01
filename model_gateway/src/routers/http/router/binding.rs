//! The only constructors resolve both the winner and its binding in the same publication.

use std::{sync::Arc, time::Duration};

use smg_worker::{
    http_dispatch::{HttpDispatch, HttpDispatchHandoff, HttpDrainState, MissingHttpDispatch},
    identity::basic::Worker,
};
use tokio::sync::broadcast::error::RecvError;

use super::{
    placement, InferencePoolScope, ModelWorkerSnapshot, RelaySource, RoutingPool, WorkerRegistry,
    WorkerRegistryExt,
};

#[derive(Debug)]
pub(super) struct HttpSelection<T> {
    target: T,
    dispatch: HttpDispatch,
}

pub(super) fn bind_placement(
    snapshot: &ModelWorkerSnapshot,
    placed: placement::Placed,
) -> Result<HttpSelection<placement::Placed>, MissingHttpDispatch> {
    let pool = RoutingPool::HttpRegular;
    let routing = snapshot.routing();
    let position = routing
        .pool_member_index(pool)
        .and_then(|index| index.position_of(snapshot.pool(pool), placed.worker()))
        .ok_or(MissingHttpDispatch)?;
    Ok(HttpSelection {
        target: placed,
        dispatch: routing.http_dispatch_at(position).cloned()?,
    })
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
    Ok(HttpSelection {
        target: Arc::clone(worker),
        dispatch: dispatch.clone(),
    })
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

#[derive(Debug)]
pub(super) struct Fenced;

impl<T> HttpSelection<T> {
    pub(super) fn target(&self) -> &T {
        &self.target
    }

    /// Only a published exemption can admit a send without a handoff.
    pub(super) fn reserve(&self) -> Result<Option<HttpDispatchHandoff>, Fenced> {
        match &self.dispatch {
            HttpDispatch::Tracked(gate) => Arc::clone(gate).try_reserve().map(Some).ok_or(Fenced),
            HttpDispatch::Exempt => Ok(None),
            _ => Err(Fenced),
        }
    }

    #[cold]
    pub(super) async fn can_reselect(
        &self,
        registry: &WorkerRegistry,
        model: &str,
        scope: Option<&InferencePoolScope>,
        previous: &Arc<dyn Worker>,
    ) -> bool {
        self.after_fence(registry, model, previous, || {
            registry
                .get_routing_snapshot(model)
                .pool(RoutingPool::HttpRegular)
                .iter()
                .any(|worker| {
                    !Arc::ptr_eq(worker, previous)
                        && worker.is_healthy()
                        && scope.is_none_or(|pool| pool.accepts(worker.as_ref()))
                })
                .then_some(())
        })
        .await
        .is_some()
    }

    /// A replacement closes its gate before publication. Use the route's own
    /// selection rule both before and after waiting for the new generation.
    #[cold]
    pub(super) async fn after_fence<R>(
        &self,
        registry: &WorkerRegistry,
        model: &str,
        previous: &Arc<dyn Worker>,
        alternative: impl Fn() -> Option<R>,
    ) -> Option<R> {
        let HttpDispatch::Tracked(gate) = &self.dispatch else {
            return None;
        };
        if let Some(found) = alternative() {
            return Some(found);
        }
        let pool = RoutingPool::HttpRegular;
        if matches!(gate.state(), HttpDrainState::Superseded) {
            let mut changes = registry.subscribe_events();
            let still_published = || {
                let snapshot = registry.get_routing_snapshot(model);
                let routing = snapshot.routing();
                routing.pool_member_index(pool)
                    .and_then(|index| index.position_of(snapshot.pool(pool), previous))
                    .and_then(|pos| routing.http_dispatch_at(pos).ok())
                    .is_some_and(|dispatch| matches!(dispatch, HttpDispatch::Tracked(current) if Arc::ptr_eq(current, gate)))
            };
            // Never wait out a drain or block indefinitely on an interrupted publisher.
            let _ = tokio::time::timeout(Duration::from_millis(250), async {
                while still_published() {
                    if matches!(changes.recv().await, Err(RecvError::Closed)) {
                        break;
                    }
                }
            })
            .await;
            return alternative();
        }
        None
    }

    #[cfg(test)]
    pub(super) fn tracked_gate(&self) -> Option<&Arc<smg_worker::http_dispatch::HttpDispatchGate>> {
        match &self.dispatch {
            HttpDispatch::Tracked(gate) => Some(gate),
            _ => None,
        }
    }
}

impl HttpSelection<placement::Placed> {
    pub(super) fn relay_source(&self, model_id: &str, route: &'static str) -> RelaySource {
        RelaySource::new(model_id, route, Arc::clone(self.target.worker()))
    }
}
