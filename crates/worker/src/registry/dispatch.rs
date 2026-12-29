//! Dispatch bindings belong to live registrations, not to the runtime shared by replacements.

use std::sync::Arc;

pub mod http;

pub(super) use self::http::HttpDispatchColumn;
use self::http::{HttpDispatchGate, HttpDispatchSlots};
use super::{FleetUpdate, Generation, Publication, RegisteredWorker, Worker, WorkerStatus};

/// Ownership handed to the downstream response. The edge can move it to a
/// replacement body or drop it, but cannot fork another transport owner.
#[derive(Debug)]
#[must_use = "hold until response delivery ends"]
pub struct Delivery {
    _owner: http::HttpDispatchPermit,
}

impl From<http::HttpDispatchPermit> for Delivery {
    fn from(permit: http::HttpDispatchPermit) -> Self {
        Self { _owner: permit }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Dispatch {
    Untracked,
    Http(Arc<HttpDispatchGate>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BindingChange {
    Unchanged,
    Retired,
}

impl Dispatch {
    pub(super) fn for_worker<G: Generation>(worker: &dyn Worker, update: &mut FleetUpdate) -> Self {
        if !G::publication().is_routed() {
            return Self::Untracked;
        }
        HttpDispatchGate::for_regular_worker(worker, || update.next_registration_revision())
            .map_or(Self::Untracked, Self::Http)
    }

    /// The caller holds the worker mutation lock, but no gate lock spans the status write.
    pub(super) fn apply_transition(&self, next: WorkerStatus, publish: impl FnOnce()) -> bool {
        if let Self::Http(gate) = self {
            if next != WorkerStatus::Draining {
                return gate.resume_after(publish);
            }
            gate.pause();
        }
        publish();
        true
    }

    /// In-place refreshes keep the existing binding. Only retiring a binding
    /// requires a recoverable publication if a snapshot builder unwinds.
    pub(super) fn prepare_replacement(
        &self,
        same_handle: bool,
        status: WorkerStatus,
    ) -> BindingChange {
        if let Self::Http(gate) = self {
            if !same_handle {
                gate.supersede();
                return BindingChange::Retired;
            }
            if status == WorkerStatus::Draining {
                gate.pause();
            }
        }
        BindingChange::Unchanged
    }

    pub(super) fn is_fenced(&self) -> bool {
        matches!(self, Self::Http(gate) if gate.is_fenced())
    }

    pub(super) fn fence(&self) {
        if let Self::Http(gate) = self {
            gate.fence();
        }
    }
}

/// Bindings follow the same edits as membership. A missing binding invalidates the column,
/// never the worker list. A batch that unwinds can publish the same projection again.
#[derive(Debug)]
pub(super) struct DispatchProjection {
    http_regular: Option<HttpDispatchSlots>,
}

impl DispatchProjection {
    pub(super) fn new<G: Generation>() -> Self {
        Self {
            http_regular: G::publication()
                .is_routed()
                .then_some(HttpDispatchSlots::AllExempt(0)),
        }
    }

    pub(super) fn from_generation<G: Generation>(previous: &G) -> Self {
        Self {
            http_regular: G::publication()
                .routing(previous)
                .and_then(HttpDispatchSlots::from_snapshot),
        }
    }

    pub(super) fn push_member(&mut self, row: &RegisteredWorker) {
        if let Some(slots) = &mut self.http_regular {
            if slots.push_member(row).is_err() {
                self.http_regular = None;
            }
        }
    }

    pub(super) fn remove_member(&mut self, members: &[Arc<dyn Worker>], index: usize) {
        if let Some(slots) = &mut self.http_regular {
            slots.remove_member(members, index);
        }
    }

    pub(super) fn finish_http_regular(&mut self, pool_len: usize) -> Option<HttpDispatchColumn> {
        self.http_regular.as_mut()?.finish(pool_len)
    }
}

#[cfg(test)]
mod tests;
