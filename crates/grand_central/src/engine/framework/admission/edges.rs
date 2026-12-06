//! The log lines of an admission's pressure lines: one at an edge, and
//! none at a request.
//!
//! An operator acts on two turns of a line. It counts no worker and
//! stands crossed: no worker of its pool can be routed to, or none has a
//! fresh report where the line reads one. Or its use reaches its limit,
//! and later falls to its reopen mark. Each turn is said once, by the
//! restate that finds the line other than as it was said last
//! ([`Lines::say`]): at a load report, at a change of a pool's lists and
//! at the upkeep's pass.
//!
//! The warning of a line that counts no worker is its crossing's word.
//! No crossing is said beside it. That crossing ends with the line's
//! first counted worker, and the line is read against its limit there.
//! Under its limit its clearing is said behind the worker's return. At
//! its limit it stands crossed on, and its clearing is said where its
//! use falls to its reopen mark.
//!
//! A line of the encoders whose pool holds no list with a worker counts
//! no worker and closes nothing ([`Lines::encoders_absent`]). It has a
//! warning of its own, and no word of a crossing stands for it: where its
//! first worker is counted, the line is said as it is found.
//!
//! A request that finds a line at its limit marks it crossed and says
//! nothing. The next restate says it, within the upkeep's second, where
//! the line still stands crossed then. A line that was never said stands
//! as open over a pool that counts a worker, so a start that finds every
//! line so says nothing. An applied spec's engine starts each line anew:
//! a line the spec before left crossed is said again where the new engine
//! finds it so, and is not said to clear where the new engine finds it
//! open.

use std::sync::atomic::Ordering::Relaxed;

use tracing::{info, warn};

use super::Lines;

/// What the log last said of one line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Said {
    /// It counted no worker.
    stale: bool,
    /// It stood crossed: by its use, or for the lack of a worker.
    crossed: bool,
    /// It closed nothing: a line of the encoders whose pool held no list
    /// with a worker.
    idle: bool,
}

/// One turn of a line since it was said last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Edge {
    /// The line counts no worker, and stands crossed for it.
    Stale,
    /// The line reads the encoders' pool, which holds no list with a
    /// worker: it counts no worker, and closes nothing.
    Idle,
    /// The line counts a worker again.
    Fresh,
    /// The line crossed, at this use and this limit.
    Crossed(f64, f64),
    /// The line cleared, at this use and this limit.
    Cleared(f64, f64),
}

impl Lines {
    /// Tells `each` every turn of a line since `said`, by the line's
    /// place in its admission's list, and writes into `said` what stands
    /// now. A line that counts no worker stands crossed, and that turn
    /// alone is told of it: its use is judged again where it counts a
    /// worker, and its clearing is told there or later. A line of the
    /// encoders whose pool holds no list with a worker closes nothing
    /// ([`Self::encoders_absent`]): that turn is told in its own word,
    /// and is no crossing.
    pub(super) fn edges(&self, said: &mut [Said], mut each: impl FnMut(usize, Edge)) {
        let lines = self.rules.iter().zip(&self.sums).zip(said).enumerate();
        for (line, ((rule, sums), said)) in lines {
            let stale = sums.workers.load(Relaxed) == 0;
            let idle = stale && rule.pool == Self::ENCODERS && self.encoders_absent();
            if (stale, idle) != (said.stale, said.idle) {
                (said.stale, said.idle) = (stale, idle);
                let edge = match (stale, idle) {
                    (_, true) => Edge::Idle,
                    (true, false) => Edge::Stale,
                    (false, false) => Edge::Fresh,
                };
                each(line, edge);
            }
            // The word of a line that counts no worker is its crossing's,
            // save where the line closes nothing.
            said.crossed |= stale && !idle;
            let crossed = sums.crossed.load(Relaxed);
            if stale || crossed == said.crossed {
                continue;
            }
            said.crossed = crossed;
            let (used, limit) = self.used(rule, sums);
            let edge = if crossed {
                Edge::Crossed(used, limit)
            } else {
                Edge::Cleared(used, limit)
            };
            each(line, edge);
        }
    }

    /// Writes one log line for each turn of a line of `admission` over
    /// `model`'s pool since `said` ([`Self::edges`]): a warning where the
    /// line counts no worker, in its own words where such a line closes
    /// nothing, and a line of information for every other turn. Each
    /// names the admission, the model and the line, and a crossing and a
    /// clearing state the use and the limit.
    pub(super) fn say(&self, said: &mut [Said], admission: &str, model: &str) {
        self.edges(said, |line, edge| match edge {
            Edge::Stale => warn!(
                %admission,
                %model,
                line,
                "an admission's line counts no worker: it stands crossed"
            ),
            Edge::Idle => warn!(
                %admission,
                %model,
                line,
                "an admission's line of the encoders has no list with a worker: it closes nothing"
            ),
            Edge::Fresh => info!(
                %admission,
                %model,
                line,
                "an admission's line counts a worker again"
            ),
            Edge::Crossed(used, limit) => info!(
                %admission,
                %model,
                line,
                used,
                limit,
                "an admission's line crossed"
            ),
            Edge::Cleared(used, limit) => info!(
                %admission,
                %model,
                line,
                used,
                limit,
                "an admission's line cleared"
            ),
        });
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/edges/tests.rs"]
pub(crate) mod tests;
