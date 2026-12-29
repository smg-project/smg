//! Dispatch bindings belong to live registrations, not to the runtime shared by replacements.

use std::sync::Arc;

pub mod http;

pub(super) use self::http::HttpDispatchColumn;
use self::http::{HttpDispatchGate, HttpDispatchSlots};
use super::{FleetUpdate, Generation, Publication, RegisteredWorker, Worker, WorkerStatus};

#[derive(Debug, Clone)]
pub(super) enum Dispatch {
    Untracked,
    Http(Arc<HttpDispatchGate>),
}

impl Dispatch {
    pub(super) fn for_worker<G: Generation>(worker: &dyn Worker, update: &mut FleetUpdate) -> Self {
        G::publication()
            .on_routed(|| {
                HttpDispatchGate::for_regular_worker(worker, || update.next_registration_revision())
                    .map(Self::Http)
            })
            .unwrap_or(Self::Untracked)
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

    /// A refresh of the same live handle keeps its binding. A distinct successor never does.
    pub(super) fn prepare_replacement(&self, same_handle: bool, status: WorkerStatus) -> bool {
        match self {
            Self::Untracked => false,
            Self::Http(gate) if same_handle => {
                if status == WorkerStatus::Draining {
                    gate.pause();
                }
                true
            }
            Self::Http(gate) => {
                gate.supersede();
                false
            }
        }
    }

    pub(super) fn http_fenced(&self) -> bool {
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
            http_regular: G::publication().on_routed(|| Some(HttpDispatchSlots::AllExempt(0))),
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
