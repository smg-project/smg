//! Count at most one failure per plugin per decision across bindings and pair sides on a thread.
//! [`Unit::stream_failed`] counts stream failures separately. [`Unit::leave`] shares the latency
//! thresholds. gRPC never arms the deciding thread because its CPU time cannot measure remote work.

use std::{
    cell::{Cell, RefCell},
    time::Instant,
};

use parking_lot::Mutex;
use thread_local::ThreadLocal;

use super::runtime::RECONNECT_PAUSE;
use crate::plugins::shared::{
    breaker::{Breaker, Latency, Recorded},
    config::BreakerSpec,
    Budget, Part,
};

#[derive(Debug)]
pub(crate) struct Unit {
    name: &'static str,
    breaker: Breaker,
    latency: ThreadLocal<RefCell<Latency>>,
    /// Per decision on this thread, total round-trip charges and frame budgets in microseconds.
    part: ThreadLocal<Cell<(Part, u64, u64)>>,
    outage: Mutex<Option<Instant>>,
}

impl Unit {
    pub(crate) fn new(name: &'static str, spec: BreakerSpec) -> Self {
        Self {
            name,
            breaker: Breaker::new(spec),
            latency: ThreadLocal::new(),
            part: ThreadLocal::new(),
            outage: Mutex::new(None),
        }
    }

    /// Returns true if the plugin already failed this decision on this thread.
    /// In that case fall back without sending a frame or counting another failure.
    pub(crate) fn enter(&self, decision: u64) -> bool {
        let cell = self.part.get_or_default();
        let (mut part, charged, frames) = cell.get();
        let (charged, frames) = if part.is_of(decision) {
            (charged, frames)
        } else {
            (0, 0)
        };
        let failed = part.open(decision);
        cell.set((part, charged, frames));
        failed
    }

    /// Report the failure even outside a decision, but mark only an open decision.
    /// If this plugin fails one side of a pair, skip its in-flight answer for the other side.
    pub(crate) fn fail(&self, now_micros: u64) {
        let cell = self.part.get_or_default();
        let (mut part, charged, frames) = cell.get();
        part.fail();
        cell.set((part, charged, frames));
        self.report(now_micros);
    }

    /// Report a failure without marking a decision, as for a broken stream.
    pub(crate) fn report(&self, now_micros: u64) {
        if self.breaker.failure(now_micros) {
            self.opened("failures");
        }
    }

    /// Pass the stream's failure time as `at`. Decisions may retry that stream no sooner than
    /// [`RECONNECT_PAUSE`] (100 ms) later, regardless of breaker settings. Apply may retry at once.
    /// To count a restart once across threads, report at most one failure per pause from the last
    /// report's `at` across the plugin's `Decide` streams, including retries at apply.
    pub(crate) fn stream_failed(&self, at: Instant, now: impl FnOnce() -> u64) {
        let mut counted = self.outage.lock();
        if counted.is_some_and(|last| at.saturating_duration_since(last) < RECONNECT_PAUSE) {
            return;
        }
        *counted = Some(at);
        drop(counted);
        self.report(now());
    }

    /// A failure stays marked until this thread opens the plugin for another decision.
    pub(crate) fn failed_in(&self, decision: u64) -> bool {
        let (part, _, _) = self.part.get_or_default().get();
        part.failed_in(decision)
    }

    /// For latency, exclude host stalls. Charge the full round trip for a reply, even a late one.
    /// For a miss, charge [`Budget::grant_missed`], which can be less than the frame sent if
    /// the decision budget ended the wait early. Charge at least one microsecond either way.
    /// Compare against the plugin's full frame even when the grant was shorter.
    pub(crate) fn charge(&self, decision: u64, micros: u64, frame_micros: u64) {
        let cell = self.part.get_or_default();
        let (part, charged, frames) = cell.get();
        if part.is_of(decision) {
            cell.set((
                part,
                charged.saturating_add(micros),
                frames.saturating_add(frame_micros),
            ));
        }
    }

    /// The plugin's spend so far in this thread's decision, in microseconds.
    pub(crate) fn charged(&self, decision: u64) -> u64 {
        let (part, charged, _) = self.part.get_or_default().get();
        if part.is_of(decision) {
            charged
        } else {
            0
        }
    }

    /// At the last close, sample the plugin's total charge for this decision on this thread
    /// against its summed frames capped at the initial budget ([`Budget::sample_frame`]).
    /// Skip a zero charge or frame. A window made up of misses at the plugin's own limit exceeds
    /// the median threshold even for unread misses. A slow window opens a closed breaker.
    pub(crate) fn leave(&self, decision: u64, budget: &Budget, now: impl FnOnce() -> u64) {
        let cell = self.part.get_or_default();
        let (mut part, charged, frames) = cell.get();
        let last = part.close(decision);
        cell.set((part, charged, frames));
        if !last || charged == 0 {
            return;
        }
        let sample = u32::try_from(charged).unwrap_or(u32::MAX);
        let frame = budget.sample_frame(frames);
        let recorded = self
            .latency
            .get_or(|| RefCell::new(Latency::new()))
            .borrow_mut()
            .record(sample, frame);
        if recorded == Recorded::SlowWindow && self.breaker.slow(now()) {
            self.opened("latency");
        }
    }

    /// Warn once per opening with the same text and fields as the WebAssembly host.
    /// All of this plugin's stages fall back during the cool-down.
    fn opened(&self, rule: &'static str) {
        tracing::warn!(
            plugin = self.name,
            rule,
            cooldown_micros = self.breaker.cooldown_micros(),
            "the plugin's breaker opened: its stages take their fallback for the cool-down"
        );
    }

    pub(crate) fn is_open(&self, now_micros: u64) -> bool {
        self.breaker.is_open(now_micros)
    }

    pub(crate) fn opens(&self) -> u64 {
        self.breaker.opens()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/grpc/unit/tests.rs"]
mod tests;
