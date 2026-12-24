//! Project registration bindings into regular HTTP pool order.

use std::sync::Arc;

use super::{HttpDispatch, MissingHttpDispatch};
use crate::registry::{dispatch::Dispatch, RegisteredWorker, RoutingPool, RoutingSnapshot, Worker};

/// A slot array is unnecessary when every member is explicitly exempt.
#[derive(Debug, Clone)]
pub(in crate::registry) enum HttpDispatchColumn {
    AllExempt,
    Slots(Arc<[HttpDispatch]>),
}

/// Staged dispatch bindings in regular HTTP pool order.
#[derive(Debug)]
pub(in crate::registry::dispatch) enum HttpDispatchSlots {
    /// Every member is exempt; keep only the member count.
    AllExempt(usize),
    /// Immutable slots that can be reused without copying until membership changes.
    Shared(Arc<[HttpDispatch]>),
    /// Mutable slots for membership edits, frozen or collapsed to a count on build.
    Edited(Vec<HttpDispatch>),
}

impl HttpDispatchSlots {
    pub fn from_snapshot(snapshot: &RoutingSnapshot) -> Option<Self> {
        match snapshot.http_dispatch.as_ref()? {
            HttpDispatchColumn::AllExempt => Some(Self::AllExempt(
                snapshot.pool(RoutingPool::HttpRegular).len(),
            )),
            HttpDispatchColumn::Slots(slots) => Some(Self::Shared(Arc::clone(slots))),
        }
    }

    pub fn push_member(&mut self, row: &RegisteredWorker) -> Result<(), MissingHttpDispatch> {
        if !RoutingPool::HttpRegular.matches(row.worker.as_ref()) {
            return Ok(());
        }
        let binding = match &row.dispatch {
            Dispatch::Http(gate) => HttpDispatch::Tracked(Arc::clone(gate)),
            Dispatch::Untracked if RoutingPool::External.matches(row.worker.as_ref()) => {
                if let Self::AllExempt(count) = self {
                    *count += 1;
                    return Ok(());
                }
                HttpDispatch::Exempt
            }
            Dispatch::Untracked => return Err(MissingHttpDispatch),
        };
        match self {
            Self::Edited(slots) => slots.push(binding),
            Self::AllExempt(count) => {
                let mut slots = Vec::with_capacity(*count + 1);
                slots.resize(*count, HttpDispatch::Exempt);
                slots.push(binding);
                *self = Self::Edited(slots);
            }
            Self::Shared(previous) => {
                let mut slots = Vec::with_capacity(previous.len() + 1);
                slots.extend_from_slice(previous);
                slots.push(binding);
                *self = Self::Edited(slots);
            }
        }
        Ok(())
    }

    pub fn remove_member(&mut self, members: &[Arc<dyn Worker>], index: usize) {
        if !RoutingPool::HttpRegular.matches(members[index].as_ref()) {
            return;
        }
        // In a mixed model, HTTP pool positions omit workers on other transports and roles.
        let position = |len| {
            if len == members.len() {
                index
            } else {
                members[..index]
                    .iter()
                    .filter(|w| RoutingPool::HttpRegular.matches(w.as_ref()))
                    .count()
            }
        };
        match self {
            Self::AllExempt(count) => *count -= 1,
            Self::Shared(previous) => {
                let at = position(previous.len());
                let mut slots = Vec::with_capacity(previous.len());
                slots.extend_from_slice(&previous[..at]);
                slots.extend_from_slice(&previous[at + 1..]);
                *self = Self::Edited(slots);
            }
            Self::Edited(slots) => {
                slots.remove(position(slots.len()));
            }
        }
    }

    pub fn finish(&mut self, pool_len: usize) -> Option<HttpDispatchColumn> {
        if let Self::Edited(slots) = self {
            *self = if slots
                .iter()
                .all(|slot| matches!(slot, HttpDispatch::Exempt))
            {
                Self::AllExempt(slots.len())
            } else {
                Self::Shared(std::mem::take(slots).into())
            };
        }
        match self {
            Self::AllExempt(count) if *count == pool_len => Some(HttpDispatchColumn::AllExempt),
            Self::Shared(slots) if slots.len() == pool_len => {
                Some(HttpDispatchColumn::Slots(Arc::clone(slots)))
            }
            _ => None,
        }
    }
}
