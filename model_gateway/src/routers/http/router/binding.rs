//! The only constructors resolve both the winner and its binding in the same publication.

use std::sync::Arc;

use smg_worker::{
    http_dispatch::{HttpDispatch, HttpDispatchHandoff, MissingHttpDispatch},
    identity::basic::Worker,
};

use super::{placement, ModelWorkerSnapshot, RelaySource, RoutingPool};

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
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
        }
    }

    #[cfg(test)]
    pub(super) fn tracked_gate(&self) -> Option<&Arc<smg_worker::http_dispatch::HttpDispatchGate>> {
        match &self.dispatch {
            HttpDispatch::Tracked(gate) => Some(gate),
            HttpDispatch::Exempt => None,
        }
    }
}

impl HttpSelection<placement::Placed> {
    pub(super) fn relay_source(&self, model_id: &str, route: &'static str) -> RelaySource {
        RelaySource::new(model_id, route, Arc::clone(self.target.worker()))
    }
}
