//! Stage and lifecycle calls have no host handle. When the host names a decider with
//! [`DecisionSlot::enter`], its state (such as a WebAssembly instance) follows the turn
//! across threads. Stages and plugins can read [`DecisionSlot::acting`] but must not enter.
//!
//! The controller sends a model's requests to the same decider. Its thread enters for each.
//! A lease event runs as the decider that owns the lease file, under that file's turn.
//! Another thread may take that turn while the decider waits for a request. Calls under
//! one name must never overlap.
//!
//! ```
//! use smg_grand_central::engine::DecisionSlot;
//!
//! // The holder of the third decider's turn: a decision made here, and a
//! // lease's event told here, reach what that decider keeps.
//! let turn = DecisionSlot::new(2).enter();
//! assert_eq!(DecisionSlot::acting(), Some(DecisionSlot::new(2)));
//! drop(turn);
//! assert_eq!(DecisionSlot::acting(), None);
//! ```

use std::{
    cell::{Cell, RefCell},
    marker::PhantomData,
};

thread_local! {
    /// The decider the thread acts as: the name of its newest live guard.
    static ACTING: Cell<Option<DecisionSlot>> = const { Cell::new(None) };
    /// The thread's live guards, oldest first, each by its number and name.
    static LIVE: RefCell<Vec<(u64, DecisionSlot)>> = const { RefCell::new(Vec::new()) };
}

/// A host-assigned decider number, limited to [`DecisionSlot::COUNT`] distinct slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecisionSlot(u8);

impl DecisionSlot {
    /// How many deciders a host can name.
    pub const COUNT: usize = 1 << u8::BITS;

    #[must_use]
    pub const fn new(number: u8) -> Self {
        Self(number)
    }

    #[must_use]
    pub const fn number(self) -> u8 {
        self.0
    }

    /// Enter before deciding or applying a lease event. Keep the guard for exactly the turn.
    /// Guards may drop in any order. The newest live guard names the thread, even when renewed
    /// by assignment. Dropping the only remaining guard clears the name.
    ///
    /// Once the thread's guard list is destroyed, a thread-local destructor can still enter a
    /// slot. Dropping any guard then clears the name because older guards are no longer known.
    #[must_use = "the thread acts as the decider only while the guard lives"]
    pub fn enter(self) -> DecisionSlotGuard {
        let number = LIVE
            .try_with(|live| {
                let mut live = live.borrow_mut();
                let number = live.last().map_or(0, |(newest, _)| newest + 1);
                live.push((number, self));
                number
            })
            .unwrap_or(0);
        ACTING.set(Some(self));
        DecisionSlotGuard {
            number,
            thread: PhantomData,
        }
    }

    /// Returns `None` if the host named no decider. Each thread then acts as its own decider.
    #[must_use]
    pub fn acting() -> Option<Self> {
        ACTING.get()
    }
}

/// The guard from [`DecisionSlot::enter`] must stay on its thread. Drop it before a wait
/// that may resume elsewhere.
///
/// ```compile_fail
/// fn sent<T: Send>(_: T) {}
/// sent(smg_grand_central::engine::DecisionSlot::new(0).enter());
/// ```
#[derive(Debug)]
pub struct DecisionSlotGuard {
    /// Numbers must be unique within the thread's list, assuming no `u64` wrap on renewal.
    /// After the list is destroyed, the fallback zero is never read.
    number: u64,
    /// A raw pointer is not `Send`, so the guard is not.
    thread: PhantomData<*const ()>,
}

impl Drop for DecisionSlotGuard {
    fn drop(&mut self) {
        let left = LIVE.try_with(|live| {
            let mut live = live.borrow_mut();
            if let Some(at) = live.iter().rposition(|(number, _)| *number == self.number) {
                live.remove(at);
            }
            live.last().map(|(_, name)| *name)
        });
        ACTING.set(left.ok().flatten());
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/decision_slot/tests.rs"]
mod tests;
