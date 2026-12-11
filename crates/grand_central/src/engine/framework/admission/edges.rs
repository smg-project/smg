//! The log lines of an admission's load limits: one at an edge, and
//! none at a request.
//!
//! An operator acts on one turn of a load limit: it counts no worker. No
//! worker of its pool can be routed to, or none has a fresh report where
//! the load limit reads one, so no worker of the pool has room and its
//! requests wait. The turn is said once, by the restate that finds the
//! load limit other than as it was said last ([`LoadLimits::say`]): at a
//! load report, at a change of a pool's lists and at the upkeep's pass.
//! The worker that the load limit counts again is said once too.
//!
//! A worker that stands over its mark is said by no line: a load limit
//! judges each worker by itself, and the series of an admission tell what
//! its workers hold and how many requests it holds.
//!
//! A load limit that counts nothing in its host has no turn to say: one
//! that reads a report, under a host that hears none
//! ([`LoadLimits::counts_nothing`]). A host that asks a controller is such
//! a host, and no line is written of that load limit there.
//!
//! A load limit of the encoders whose pool holds no list with a worker counts
//! no worker and closes nothing ([`LoadLimits::encoders_absent`]). It has a
//! warning of its own: where its first worker is counted, the load limit
//! is said as it is found.
//!
//! A load limit that was never said stands as one that counts a worker,
//! so a start that finds every load limit so says nothing. An applied
//! spec's engine starts each load limit anew: a load limit that the spec
//! before left with no counted worker is said again where the new engine
//! finds it so.

use std::sync::atomic::Ordering::Relaxed;

use tracing::{info, warn};

use super::{LoadLimitRule, LoadLimits};

/// What the log last said of one load limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Said {
    /// It counted no worker.
    stale: bool,
    /// It closed nothing: a load limit of the encoders whose pool held no list
    /// with a worker.
    idle: bool,
}

/// One turn of a load limit since it was said last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Edge {
    /// The load limit counts no worker: nobody of its pool has room.
    Stale,
    /// The load limit reads the encoders' pool, which holds no list with a
    /// worker: it counts no worker, and closes nothing.
    Idle,
    /// The load limit counts a worker again.
    Fresh,
}

impl LoadLimits {
    /// Tells `each` every turn of a load limit since `said`, with the load
    /// limit's rule, and writes into `said` what stands now. A load limit
    /// that counts no worker is told once, and so is the worker it counts
    /// again. A load limit of the encoders whose pool holds no list with a
    /// worker closes nothing ([`Self::encoders_absent`]): that turn is told
    /// in its own word.
    pub(super) fn edges(&self, said: &mut [Said], mut each: impl FnMut(&LoadLimitRule, Edge)) {
        for ((rule, counted), said) in self.limits().zip(said) {
            // A load limit that counts nothing in this host has no turn to
            // tell: `said` keeps what stood.
            if self.counts_nothing(rule) {
                continue;
            }
            let stale = counted.load(Relaxed) == 0;
            let idle = stale && rule.pool == Self::ENCODERS && self.encoders_absent();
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

    /// Writes one log line for each turn of a load limit of `admission`
    /// over `model`'s pool since `said` ([`Self::edges`]): a warning where
    /// the load limit counts no worker, in its own words where such a load
    /// limit closes nothing, and a line of information where it counts a
    /// worker again. Each names the admission, the model and the load
    /// limit.
    pub(super) fn say(&self, said: &mut [Said], admission: &str, model: &str) {
        self.edges(said, |rule, edge| {
            let (role, load_limit) = (rule.role, rule.index);
            match edge {
            Edge::Stale => warn!(
                %admission,
                %model,
                %role,
                load_limit,
                "an admission's load limit counts no worker: no worker has capacity under it"
            ),
            Edge::Idle => warn!(
                %admission,
                %model,
                %role,
                load_limit,
                "an admission's load limit of the encoders has no list with a worker: it closes nothing"
            ),
            Edge::Fresh => info!(
                %admission,
                %model,
                %role,
                load_limit,
                "an admission's load limit counts a worker again"
            ),
            }
        });
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/edges/tests.rs"]
pub(crate) mod tests;
