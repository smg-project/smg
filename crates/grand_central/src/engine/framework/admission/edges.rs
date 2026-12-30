//! Logs the loss and return of the last counted worker once per load limit, and no loss between two
//! worker lists; an empty encoder pool closes nothing and has a separate warning.

use std::sync::atomic::Ordering::Relaxed;

use tracing::{info, warn};

use super::{DeferredPayloads, LoadLimitRule, LoadLimits, UNLISTED};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Said {
    stale: bool,
    idle: bool,
    counted_once: bool,
}

impl Said {
    pub(super) fn is_stale(self) -> bool {
        self.stale
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Edge {
    Stale,
    /// The load limit reads the encoders' pool, which holds no list with a
    /// worker: it counts no worker, and closes nothing.
    Idle,
    Fresh,
}

impl LoadLimits {
    pub(super) fn edges(
        &self,
        said: &mut [Said],
        between_lists: impl Fn(usize) -> bool,
        mut each: impl FnMut(&LoadLimitRule, Edge),
    ) {
        for ((rule, counted), said) in self.limits().zip(said) {
            if self.counts_nothing(rule) {
                continue;
            }
            let stale = counted.load(Relaxed) == 0;
            if stale && between_lists(rule.pool) {
                continue;
            }
            said.counted_once |= !stale;
            let idle = stale && rule.pool == Self::ENCODERS && self.encoders_absent();
            let unlisted = self.members[rule.pool].load(Relaxed) & !UNLISTED < 2;
            if stale && !idle && unlisted && !said.counted_once {
                continue;
            }
            if (stale, idle) != (said.stale, said.idle) {
                (said.stale, said.idle) = (stale, idle);
                let edge = match (stale, idle) {
                    (_, true) => Edge::Idle,
                    (true, false) => Edge::Stale,
                    (false, false) => Edge::Fresh,
                };
                each(rule, edge);
            }
        }
    }

    pub(super) fn say(
        &self,
        said: &mut [Said],
        between_lists: impl Fn(usize) -> bool,
        admission: &str,
        model: &str,
        payloads: &mut DeferredPayloads,
    ) {
        let room = self.number();
        self.edges(said, between_lists, |rule, edge| {
            let (role, load_limit) = (rule.role, rule.index);
            let emit = || match edge {
            Edge::Stale => warn!(
                %admission,
                %model,
                room,
                %role,
                load_limit,
                "an admission's load limit counts no worker: it measures no capacity"
            ),
            Edge::Idle => warn!(
                %admission,
                %model,
                room,
                %role,
                load_limit,
                "an admission's load limit of the encoders has no list with a worker: it closes nothing"
            ),
            Edge::Fresh => info!(
                %admission,
                %model,
                room,
                %role,
                load_limit,
                "an admission's load limit counts a worker again"
            ),
            };
            let _ = super::caught(emit, payloads);
        });
    }

    pub(super) fn say_retired(&self, said: &mut [Said], admission: &str, model: &str) {
        let room = self.number();
        for ((rule, _), said) in self.limits().zip(said) {
            if said.stale {
                said.stale = false;
                said.idle = false;
                let (role, load_limit) = (rule.role, rule.index);
                info!(
                    %admission,
                    %model,
                    room,
                    %role,
                    load_limit,
                    "an admission's load limit is retired: no list names the model"
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/edges/tests.rs"]
pub(crate) mod tests;
