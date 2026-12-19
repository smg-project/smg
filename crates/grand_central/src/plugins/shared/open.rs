//! Decision identity and budget shared across plugin kinds.

#[cfg(feature = "controller")]
use std::time::{Duration, Instant};
use std::{
    cell::{RefCell, RefMut},
    sync::Arc,
};

use thread_local::ThreadLocal;

use super::breaker::Latency;
#[cfg(feature = "controller")]
use super::config::FrameBudget;
use crate::engine::framework::{self, DecisionScope};

/// Build all plugin runtimes on a deciding host over one `OpenDecisions`, even across
/// overlapping engine builds. All plugins, bindings and sides of a decision share its number
/// and remaining budget; under two `OpenDecisions` each numbers and budgets it independently.
/// Open and close each decision on the same thread; the engine decides synchronously. Host
/// stages must never nest decisions there: a nested open joins the outer decision's count and
/// budget, and a plugin bound in both sees the outer view until the inner decision closes it.
#[derive(Debug, Default)]
pub struct OpenDecisions {
    /// `thread_local` recycles thread IDs. An idle cell has no opens, so the new thread's
    /// first open takes the next number.
    threads: ThreadLocal<RefCell<Budget>>,
}

impl OpenDecisions {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub(crate) fn on_this_thread(&self) -> RefMut<'_, Budget> {
        self.threads.get_or_default().borrow_mut()
    }
}

/// All kinds ask here what a call may spend, in microseconds. Once a decision or standalone call
/// has its budget, only [`Budget::draw`] writes the remainder, downward to zero. Replacing the
/// whole budget ([`OpenDecisions::on_this_thread`], `&mut Budget`) resets number and opens too.
#[derive(Debug, Default)]
pub(crate) struct Budget {
    remaining_micros: u64,
    seed_micros: u64,
    /// Per-thread key for [`Part`]. Zero until a decision opens, then never zero.
    number: u64,
    opens: u32,
}

impl Budget {
    /// Outside a decision (lifecycle events, destructors): own bound, no decision number. The zero
    /// seed makes [`Self::own_bound`] true, so running out counts against the plugin alone.
    #[cfg(feature = "wasm")]
    pub(crate) fn alone(micros: u32) -> Self {
        Self {
            remaining_micros: u64::from(micros),
            ..Self::default()
        }
    }

    /// Call for each binding that opens, each side of a pair included. The first open numbers the
    /// decision and seeds its budget from the request. Each kind must keep the returned number.
    pub(crate) fn open(&mut self, budget_micros: u32) -> u64 {
        self.opens += 1;
        if self.opens == 1 {
            self.seed(budget_micros);
            self.number = self.number.wrapping_add(1).max(1);
        }
        self.number
    }

    pub(crate) fn close(&mut self) {
        self.opens = self.opens.saturating_sub(1);
    }

    fn seed(&mut self, micros: u32) {
        self.remaining_micros = u64::from(micros);
        self.seed_micros = u64::from(micros);
    }

    pub(crate) fn draw(&mut self, micros: u64) {
        self.remaining_micros = self.remaining_micros.saturating_sub(micros);
    }

    pub(crate) fn is_spent(&self) -> bool {
        self.remaining_micros == 0
    }

    /// Fuel (`cap`) and time (`frame_micros`) may have different limits; each is capped by the
    /// remainder in its own units, `fuel_per_micro` converting. Zero fuel means no call.
    #[cfg(feature = "wasm")]
    pub(crate) fn grant_call(
        &self,
        cap: u64,
        frame_micros: u32,
        fuel_per_micro: u64,
    ) -> (u64, u32) {
        (
            cap.min(self.fuel(fuel_per_micro)),
            frame_micros.min(self.remaining_micros_u32()),
        )
    }

    /// For indivisible work outside a call, draw the whole frame or nothing. Check before
    /// rebuilding an instance at shadow close: the request waits though the shadow answer is only
    /// counted.
    #[cfg(feature = "wasm")]
    pub(crate) fn take_whole(&mut self, frame_micros: u32) -> bool {
        let frame = u64::from(frame_micros);
        let holds = self.remaining_micros >= frame;
        if holds {
            self.draw(frame);
        }
        holds
    }

    /// The gRPC frame capped at the remainder, then the remainder to report, in microseconds.
    /// Send no frame if the remainder is zero.
    #[cfg(feature = "controller")]
    pub(crate) fn grant_frame(&self, frame: FrameBudget) -> (u32, u32) {
        let left = self.remaining_micros_u32();
        (frame.frame_micros(left), left)
    }

    /// The earlier of the frame deadline and the end of the remaining budget, from `started`.
    #[cfg(feature = "controller")]
    pub(crate) fn grant_wait(&self, started: Instant, deadline: Instant) -> Instant {
        deadline.min(started + Duration::from_micros(self.remaining_micros))
    }

    /// Ask only for an unanswered frame after a missed wait, before drawing it. The grant covers
    /// the time from send to wait start (`before_micros`) plus the remainder, up to the frame sent.
    #[cfg(feature = "controller")]
    pub(crate) fn grant_missed(&self, frame_micros: u32, before_micros: u64) -> u64 {
        u64::from(frame_micros).min(before_micros.saturating_add(self.remaining_micros))
    }

    /// The remainder fits both frame and wire because it starts as a `u32` and only falls.
    fn remaining_micros_u32(&self) -> u32 {
        u32::try_from(self.remaining_micros).unwrap_or(u32::MAX)
    }

    #[cfg(feature = "wasm")]
    fn fuel(&self, fuel_per_micro: u64) -> u64 {
        self.remaining_micros.saturating_mul(fuel_per_micro)
    }

    /// All kinds must use this test alone to decide whose bound a call exhausted. A run-out is the
    /// plugin's own if it got its whole frame, or its prior spend in this decision plus the full
    /// grant reached the initial budget. A partial frame short of that by even one microsecond
    /// means another plugin drew time or the host held a call of this plugin: no plugin failure.
    /// WebAssembly checks `whole_frame` against the frame under the request budget, gRPC against
    /// the plugin's own frame. They agree because a grant of the entire budget reaches the seed
    /// even under a wider frame.
    pub(crate) fn own_bound(
        &self,
        whole_frame: bool,
        spent_micros: u64,
        granted_micros: u64,
    ) -> bool {
        whole_frame || reaches_the_budget(spent_micros, granted_micros, self.seed_micros)
    }

    /// Pass the full frame sum required by [`Latency::frame`].
    pub(crate) fn sample_frame(&self, frames_micros: u64) -> u32 {
        Latency::frame(self.seed_micros, frames_micros)
    }
}

fn reaches_the_budget(spent_micros: u64, granted_micros: u64, seed_micros: u64) -> bool {
    spent_micros.saturating_add(granted_micros) >= seed_micros
}

/// Guard each plugin open before its first step. The engine closes only scopes whose open
/// returned, but plugins mark the phase open and count the decision up front, so an
/// interrupted open must call the same close path to undo both.
pub(crate) struct HalfOpen<'a, S: DecisionScope> {
    scope: &'a S,
    returned: bool,
}

impl<'a, S: DecisionScope> HalfOpen<'a, S> {
    pub(crate) fn new(scope: &'a S) -> Self {
        Self {
            scope,
            returned: false,
        }
    }

    pub(crate) fn returned(&mut self) {
        self.returned = true;
    }

    /// Letting a second panic escape during unwinding would abort the process. Contain it in
    /// cleanup so the host sees the original panic even if close stops early.
    #[cold]
    #[inline(never)]
    fn undo(&self) {
        framework::contained(|| self.scope.close());
    }
}

impl<S: DecisionScope> Drop for HalfOpen<'_, S> {
    fn drop(&mut self) {
        if !self.returned {
            self.undo();
        }
    }
}

/// One part per plugin and thread, kept alongside the plugin's time. It identifies decisions by
/// number alone, so its numbers must come from the same [`OpenDecisions`]. Match each
/// [`Budget::open`] for this plugin. After the plugin fails, later opens of that decision
/// bypass it on both sides of a pair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Part {
    number: u64,
    opens: u32,
    failed: bool,
}

impl Part {
    /// Check before opening so the plugin resets its own time when the decision changes.
    pub(crate) fn is_of(&self, number: u64) -> bool {
        self.number == number
    }

    /// Returns true if the plugin already failed this decision.
    pub(crate) fn open(&mut self, number: u64) -> bool {
        if self.number != number {
            *self = Self {
                number,
                opens: 0,
                failed: false,
            };
        }
        self.opens = self.opens.saturating_add(1);
        self.failed
    }

    /// A failure outside a decision, such as a lifecycle failure, marks no decision.
    pub(crate) fn fail(&mut self) {
        if self.opens != 0 {
            self.failed = true;
        }
    }

    /// The mark survives the last close until this thread opens the plugin under a new number.
    pub(crate) fn failed_in(&self, number: u64) -> bool {
        self.number == number && self.failed
    }

    /// True on the plugin's last close, when to sample charges with [`Budget::sample_frame`].
    pub(crate) fn close(&mut self, number: u64) -> bool {
        if self.number != number {
            return false;
        }
        self.opens = self.opens.saturating_sub(1);
        self.opens == 0
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/shared/open/tests.rs"]
mod tests;
