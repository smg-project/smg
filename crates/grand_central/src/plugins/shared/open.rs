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
/// overlapping engine builds. Each thread starts with no decision. All plugins, bindings
/// and sides of a decision share its number and remaining budget. If a decision opens plugins
/// under two `OpenDecisions`, each numbers and budgets it independently.
///
/// Open and close each decision on the same thread. The engine decides synchronously.
/// Host stages must never nest decisions on that thread. Nested opens join the outer decision's
/// count and budget. A plugin bound in both sees the outer view until the inner decision closes it.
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

/// All kinds ask here what a call may spend in microseconds. Once a decision or standalone call
/// has its budget, only [`Budget::draw`] writes the remainder. It can only decrease, down to zero.
/// Replacing the entire budget via [`OpenDecisions::on_this_thread`] or any `&mut Budget`
/// also replaces the decision number and open count.
#[derive(Debug, Default)]
pub(crate) struct Budget {
    remaining_micros: u64,
    seed_micros: u64,
    /// Per-thread key for [`Part`]. Zero until a decision opens, then never zero.
    number: u64,
    opens: u32,
}

impl Budget {
    /// Calls outside a decision, such as lifecycle events and destructors, have their
    /// own bound and no decision number in the frame. The zero seed makes
    /// [`Self::own_bound`] true, so running out counts against the plugin alone.
    #[cfg(feature = "wasm")]
    pub(crate) fn alone(micros: u32) -> Self {
        Self {
            remaining_micros: u64::from(micros),
            ..Self::default()
        }
    }

    /// Call for each binding that opens, including on each side of a pair. The first open
    /// numbers the decision and seeds its budget from the request. Each kind must keep
    /// the returned number, the only way to obtain it.
    pub(crate) fn open(&mut self, budget_micros: u32) -> u64 {
        self.opens += 1;
        if self.opens == 1 {
            self.seed(budget_micros);
            self.number = self.number.wrapping_add(1).max(1);
        }
        self.number
    }

    /// After the last close, the next open starts a new decision.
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

    /// A spent budget gives an open or call no frame.
    pub(crate) fn is_spent(&self) -> bool {
        self.remaining_micros == 0
    }

    /// Use this grant to bound WebAssembly calls without reading the remainder directly.
    /// Fuel (`cap`) and time (`frame_micros`) may have different limits. Each grant is capped
    /// by the remainder in its own units, using `fuel_per_micro` for fuel. Zero fuel means no call.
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
    /// rebuilding a WebAssembly instance at shadow close because the request waits even
    /// though the shadow answer is only counted.
    #[cfg(feature = "wasm")]
    pub(crate) fn take_whole(&mut self, frame_micros: u32) -> bool {
        let frame = u64::from(frame_micros);
        let holds = self.remaining_micros >= frame;
        if holds {
            self.draw(frame);
        }
        holds
    }

    /// Returns the gRPC frame capped at the remainder, then the remainder to report to the
    /// plugin, both in microseconds. Send no frame if the remainder is zero.
    #[cfg(feature = "controller")]
    pub(crate) fn grant_frame(&self, frame: FrameBudget) -> (u32, u32) {
        let left = self.remaining_micros_u32();
        (frame.frame_micros(left), left)
    }

    /// Limit the wait to the earlier of the frame deadline and the time the remaining budget
    /// runs out, measured from the start of the wait (`started`).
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

    /// All kinds must use this test alone to decide whose bound a call exhausted.
    /// A run-out is the plugin's own if it got its whole frame or its prior spend in this
    /// decision plus the full grant reached the initial budget. If the frame was partial and
    /// the sum fell short by even one microsecond, another plugin drew time or the host held
    /// a call of this plugin. Exhausting that grant spends the budget without a plugin failure.
    ///
    /// WebAssembly checks `whole_frame` against the frame under the request budget.
    /// gRPC checks against the plugin's own frame. Both agree because a grant of the
    /// entire budget reaches the seed even under a wider frame.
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

/// Guard each plugin open before its first step. The engine closes only scopes whose
/// open returned. Plugins mark the phase open and count the decision up front, so an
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

    /// The open returned: the scope's close is the engine's from here.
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

/// Keep one part per plugin and thread alongside the plugin's time. A part identifies
/// decisions by number alone, so its numbers must come from the same [`OpenDecisions`].
/// Match each [`Budget::open`] for this plugin. After it fails, bypass it on later opens
/// of the same decision, including the other side of a pair.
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

    /// On the plugin's last close (`true`), sample any charges using [`Budget::sample_frame`].
    /// A different decision number closes nothing.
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
