//! The only constructors resolve both the winner and its binding in the same publication.

use std::{sync::Arc, time::Duration};

use smg_worker::{
    http_dispatch::{HttpDispatch, HttpDispatchHandoff, HttpDrainState, MissingHttpDispatch},
    identity::basic::Worker,
};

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

    /// Only a failed reservation may take this path. A replacement closes the old
    /// gate before it publishes. Subscribe before checking the generation so a
    /// concurrent commit (including a batched one) cannot miss our waiter.
    #[cold]
    pub(super) async fn can_reselect(
        &self,
        registry: &WorkerRegistry,
        model: &str,
        scope: Option<&InferencePoolScope>,
        previous: &Arc<dyn Worker>,
    ) -> bool {
        let HttpDispatch::Tracked(gate) = &self.dispatch else {
            return false;
        };
        let pool = RoutingPool::HttpRegular;
        let alternative = || {
            registry
                .get_routing_snapshot(model)
                .pool(pool)
                .iter()
                .any(|worker| {
                    !Arc::ptr_eq(worker, previous)
                        && worker.is_healthy()
                        && scope.is_none_or(|pool| pool.accepts(worker.as_ref()))
                })
        };
        if alternative() {
            return true;
        }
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
                    if matches!(
                        changes.recv().await,
                        Err(tokio::sync::broadcast::error::RecvError::Closed)
                    ) {
                        break;
                    }
                }
            })
            .await;
            return alternative();
        }
        false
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
