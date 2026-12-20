//! Every count moves in a group's tick alone: no request, no routing decision and no pushed record
//! adds to one.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::port::PollMode;
use crate::metrics::writers::Metrics;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FetchFailure {
    Transport,
    Answer,
    Deadline,
    NoLoad,
    Unsupported,
    Client,
}

/// Fetches that brought no report, by reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FailureTotals {
    pub transport: u64,
    /// Includes a body past the size the monitor reads.
    pub answer: u64,
    pub deadline: u64,
    pub no_load: u64,
    pub unsupported: u64,
    /// Not the engine's failure.
    pub client: u64,
}

/// The numbers stand through a stop and a start of the monitor: they are the monitor's, not one
/// run's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PollTotals {
    pub polls: u64,
    pub fallbacks: u64,
    pub suppressed: u64,
    pub poll_failures: FailureTotals,
    pub scrapes: u64,
    pub scrape_failures: FailureTotals,
    pub rows: u64,
    pub values_dropped: u64,
}

#[derive(Debug, Default)]
struct Failures([AtomicU64; 6]);

impl Failures {
    fn count(&self, reason: FetchFailure) {
        let at = match reason {
            FetchFailure::Transport => 0,
            FetchFailure::Answer => 1,
            FetchFailure::Deadline => 2,
            FetchFailure::NoLoad => 3,
            FetchFailure::Unsupported => 4,
            FetchFailure::Client => 5,
        };
        self.0[at].fetch_add(1, Relaxed);
    }

    fn totals(&self) -> FailureTotals {
        let [transport, answer, deadline, no_load, unsupported, client] =
            [0, 1, 2, 3, 4, 5].map(|at: usize| self.0[at].load(Relaxed));
        FailureTotals {
            transport,
            answer,
            deadline,
            no_load,
            unsupported,
            client,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct PollCounts {
    polls: AtomicU64,
    fallbacks: AtomicU64,
    suppressed: AtomicU64,
    poll_failures: Failures,
    scrapes: AtomicU64,
    scrape_failures: Failures,
    rows: AtomicU64,
    values_dropped: AtomicU64,
}

impl PollCounts {
    pub(crate) fn decided(&self, url: &str, mode: PollMode, on_connection: bool) {
        Metrics::record_engine_load_poll(url, mode.as_str());
        if on_connection {
            let count = match mode {
                PollMode::Poll => &self.polls,
                PollMode::Fallback => &self.fallbacks,
                PollMode::Suppressed => &self.suppressed,
            };
            count.fetch_add(1, Relaxed);
        }
    }

    pub(crate) fn fetched<T>(&self, over_http: bool, outcome: &Result<T, FetchFailure>) {
        match (over_http, outcome) {
            (true, Ok(_)) => {
                self.scrapes.fetch_add(1, Relaxed);
            }
            (true, Err(reason)) => self.scrape_failures.count(*reason),
            (false, Ok(_)) => {}
            (false, Err(reason)) => self.poll_failures.count(*reason),
        }
    }

    pub(crate) fn published(&self, rows: usize) {
        self.rows.fetch_add(rows as u64, Relaxed);
    }

    pub(crate) fn dropped(&self, url: &str, values: usize) {
        Metrics::record_engine_load_values_dropped(url, values);
        self.values_dropped.fetch_add(values as u64, Relaxed);
    }

    /// The counts as they stand: each number is read by itself, so a read beside a tick may hold
    /// one count of the tick and not the next.
    pub(crate) fn totals(&self) -> PollTotals {
        PollTotals {
            polls: self.polls.load(Relaxed),
            fallbacks: self.fallbacks.load(Relaxed),
            suppressed: self.suppressed.load(Relaxed),
            poll_failures: self.poll_failures.totals(),
            scrapes: self.scrapes.load(Relaxed),
            scrape_failures: self.scrape_failures.totals(),
            rows: self.rows.load(Relaxed),
            values_dropped: self.values_dropped.load(Relaxed),
        }
    }
}
