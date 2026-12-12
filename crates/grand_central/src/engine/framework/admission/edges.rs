//! The log lines of an admission's load limits: one at an edge, and
//! none at a request.
//!
//! An operator acts on two turns of a load limit. It counts no worker and
//! stands crossed: no worker of its pool can be routed to, or none has a
//! fresh report where the load limit reads one. Or its use reaches its ceiling,
//! and later falls to its reopen mark. Each turn is said once, by the
//! restate that finds the load limit other than as it was said last
//! ([`LoadLimits::say`]): at a load report, at a change of a pool's lists and
//! at the upkeep's pass.
//!
//! A load limit that counts nothing in its host has no turn to say: one
//! that reads a report, under a host that hears none
//! ([`LoadLimits::counts_nothing`]). A host that asks a controller is such
//! a host, and no line is written of that load limit there.
//!
//! Under queues that reserve a share, a load limit crosses and
//! clears for the bands under a reserve by their own ceiling. Each such turn
//! has a line of its own, in its own words: it states that ceiling, and the
//! least band of the entry whose reserve the bands stand under. The line of
//! a load limit's whole ceiling stays as it reads with no reserve.
//!
//! The warning of a load limit that counts no worker is its crossing's word.
//! No crossing is said beside it. That crossing ends with the load limit's
//! first counted worker, and the load limit is read against its ceiling there.
//! Under its ceiling its clearing is said behind the worker's return. At
//! its ceiling it stands crossed on, and its clearing is said where its
//! use falls to its reopen mark.
//!
//! A load limit of the encoders whose pool holds no list with a worker counts
//! no worker and closes nothing ([`LoadLimits::encoders_absent`]). It has a
//! warning of its own, and no word of a crossing stands for it: where its
//! first worker is counted, the load limit is said as it is found.
//!
//! A request that finds a load limit at its ceiling marks it crossed and
//! says nothing. The next restate says it, within the upkeep's second,
//! where the load limit still stands crossed then. A load limit that was
//! never said stands as open over a pool that counts a worker, so a start
//! that finds every load limit so says nothing. An applied spec's engine
//! starts each load limit anew: a load limit the spec before left crossed
//! is said again where the new engine finds it so, and is not said to clear
//! where the new engine finds it open.

use std::sync::atomic::Ordering::Relaxed;

use tracing::{info, warn};

use super::{crossed_for, LoadLimitRule, LoadLimits};

/// What the log last said of one load limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Said {
    /// It counted no worker.
    stale: bool,
    /// The levels it stood crossed for, one bit a level: by its use, or
    /// for the lack of a worker.
    crossed: u32,
    /// It closed nothing: a load limit of the encoders whose pool held no list
    /// with a worker.
    idle: bool,
}

/// One turn of a load limit since it was said last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Edge {
    /// The load limit counts no worker, and stands crossed for it.
    Stale,
    /// The load limit reads the encoders' pool, which holds no list with a
    /// worker: it counts no worker, and closes nothing.
    Idle,
    /// The load limit counts a worker again.
    Fresh,
    /// The load limit crossed, at this use and this ceiling.
    Crossed(f64, f64),
    /// The load limit cleared, at this use and this ceiling.
    Cleared(f64, f64),
    /// The load limit crossed for the bands under a reserve: at this use
    /// and their ceiling, under the entry whose least band is the third.
    CrossedUnder(f64, f64, i32),
    /// The load limit cleared for the bands under a reserve, as
    /// [`Self::CrossedUnder`] states it.
    ClearedUnder(f64, f64, i32),
}

impl LoadLimits {
    /// Tells `each` every turn of a load limit since `said`, with the load
    /// limit's rule, and writes into `said` what
    /// stands now. A load limit that counts no worker stands crossed, and
    /// that turn alone is told of it: its use is judged again where it
    /// counts a worker, and its clearing is told there or later. A load
    /// limit of the encoders whose pool holds no list with a worker closes
    /// nothing ([`Self::encoders_absent`]): that turn is told in its own
    /// word, and is no crossing.
    ///
    /// Under entries that reserve a share a load limit crosses and clears
    /// for each level of bands by the level's own ceiling
    /// ([`BandEntries::ceiling_of`]): each such turn is told, the highest
    /// level's first, with that ceiling. A level under a reserve is told in
    /// its own word, with the least band of the entry over it
    /// ([`BandEntries::floor_over`]).
    ///
    /// [`BandEntries::ceiling_of`]: super::BandEntries::ceiling_of
    /// [`BandEntries::floor_over`]: super::BandEntries::floor_over
    pub(super) fn edges(&self, said: &mut [Said], mut each: impl FnMut(&LoadLimitRule, Edge)) {
        let entries = &self.hold.entries;
        for ((rule, sums), said) in self.rules.iter().zip(&self.sums).zip(said) {
            // A load limit that counts nothing in this host has no turn to
            // tell: `said` keeps what stood.
            if self.counts_nothing(rule) {
                continue;
            }
            let stale = sums.workers.load(Relaxed) == 0;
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
            // The word of a load limit that counts no worker is its crossing's,
            // for every level, save where the load limit closes nothing.
            if stale && !idle {
                said.crossed = entries.every_level();
            }
            let crossed = sums.crossed.load(Relaxed);
            if stale || crossed == said.crossed {
                continue;
            }
            let turned = crossed ^ said.crossed;
            said.crossed = crossed;
            let (used, ceiling) = self.used(rule, sums);
            for level in 0..entries.levels() {
                let bit = crossed_for(level);
                if turned & bit == 0 {
                    continue;
                }
                let ceiling = entries.ceiling_of(level, ceiling);
                let edge = match (entries.floor_over(level), crossed & bit == 0) {
                    (None, true) => Edge::Cleared(used, ceiling),
                    (None, false) => Edge::Crossed(used, ceiling),
                    (Some(under), true) => Edge::ClearedUnder(used, ceiling, under),
                    (Some(under), false) => Edge::CrossedUnder(used, ceiling, under),
                };
                each(rule, edge);
            }
        }
    }

    /// Writes one log line for each turn of a load limit of `admission`
    /// over `model`'s pool since `said` ([`Self::edges`]): a warning where
    /// the load limit counts no worker, in its own words where such a load
    /// limit closes nothing, and a line of information for every other
    /// turn. Each names the admission, the model and the load limit, and a
    /// crossing and a clearing state the use and the ceiling. A turn for the
    /// bands under a reserve has its own words, and states the least band of
    /// the entry over them as `under`.
    pub(super) fn say(&self, said: &mut [Said], admission: &str, model: &str) {
        self.edges(said, |rule, edge| {
            let (role, load_limit) = (rule.role, rule.index);
            match edge {
            Edge::Stale => warn!(
                %admission,
                %model,
                %role,
                load_limit,
                "an admission's load limit counts no worker: it stands crossed"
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
            Edge::Crossed(used, ceiling) => info!(
                %admission,
                %model,
                %role,
                load_limit,
                used,
                ceiling,
                "an admission's load limit crossed"
            ),
            Edge::Cleared(used, ceiling) => info!(
                %admission,
                %model,
                %role,
                load_limit,
                used,
                ceiling,
                "an admission's load limit cleared"
            ),
            Edge::CrossedUnder(used, ceiling, under) => info!(
                %admission,
                %model,
                %role,
                load_limit,
                used,
                ceiling,
                under,
                "an admission's load limit crossed for the bands under a reserve"
            ),
            Edge::ClearedUnder(used, ceiling, under) => info!(
                %admission,
                %model,
                %role,
                load_limit,
                used,
                ceiling,
                under,
                "an admission's load limit cleared for the bands under a reserve"
            ),
            }
        });
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/edges/tests.rs"]
pub(crate) mod tests;
