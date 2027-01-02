//! Binding for a position in a published regular HTTP pool.

use std::sync::Arc;

use super::DispatchGate;
use crate::{identity::basic::Worker, registry::RoutingPool};

pub(in crate::registry) fn tracks(worker: &dyn Worker) -> bool {
    RoutingPool::HttpRegular.matches(worker) && !RoutingPool::External.matches(worker)
}

/// Admission rule captured with the selected worker.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum HttpDispatch {
    /// Each send must reserve on the gate issued to this registration.
    Tracked(Arc<DispatchGate>),
    /// An external provider in the regular HTTP pool is not tracked.
    Exempt,
}

impl HttpDispatch {
    pub(in crate::registry) fn matches(&self, current: Option<&Arc<DispatchGate>>) -> bool {
        match (self, current) {
            (Self::Tracked(selected), Some(live)) => Arc::ptr_eq(selected, live),
            (Self::Exempt, None) => true,
            _ => false,
        }
    }
}

/// A missing binding does not authorize a send.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("missing HTTP dispatch binding")]
pub struct MissingHttpDispatch;
