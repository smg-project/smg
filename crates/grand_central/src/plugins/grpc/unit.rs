//! gRPC never arms the deciding thread because its CPU time cannot measure remote work.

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
    name: Box<str>,
    breaker: Breaker,
    latency: ThreadLocal<RefCell<Latency>>,
    /// Per decision on this thread, total round-trip charges and frame budgets in microseconds.
    part: ThreadLocal<Cell<(Part, u64, u64)>>,
    outage: Mutex<Option<Instant>>,
}

impl Unit {
    pub(crate) fn new(name: impl Into<Box<str>>, spec: BreakerSpec) -> Self {
        Self {
            name: name.into(),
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

    pub(crate) fn fail(&self, now_micros: u64) {
        let cell = self.part.get_or_default();
        let (mut part, charged, frames) = cell.get();
        part.fail();
        cell.set((part, charged, frames));
        self.report(now_micros);
    }

    pub(crate) fn report(&self, now_micros: u64) {
        if self.breaker.failure(now_micros) {
            self.opened("failures");
        }
    }

    /// Decisions may retry the stream no sooner than [`RECONNECT_PAUSE`] after `at`; report at most
    /// one failure per pause across the plugin's `Decide` streams.
    pub(crate) fn stream_failed(&self, at: Instant, now: impl FnOnce() -> u64) {
        let mut counted = self.outage.lock();
        if counted.is_some_and(|last| at.saturating_duration_since(last) < RECONNECT_PAUSE) {
            return;
        }
        *counted = Some(at);
        drop(counted);
        self.report(now());
    }

    pub(crate) fn failed_in(&self, decision: u64) -> bool {
        let (part, _, _) = self.part.get_or_default().get();
        part.failed_in(decision)
    }

    /// Charge the full round trip for a reply, even a late one; for a miss, charge
    /// [`Budget::grant_missed`], which can be less than the frame sent.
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

    pub(crate) fn charged(&self, decision: u64) -> u64 {
        let (part, charged, _) = self.part.get_or_default().get();
        if part.is_of(decision) {
            charged
        } else {
            0
        }
    }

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
    fn opened(&self, rule: &'static str) {
        tracing::warn!(
            plugin = &*self.name,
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
