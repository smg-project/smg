//! The rate limits of a request whose host picks its worker without this engine.

use std::time::Instant;

use super::{
    admitted::charge_keeping, call::Call, made::Made, place::picked, request::PlaceRequest,
    unplaced::Unplaced, InProcess,
};
use crate::engine::framework::{
    admission::FIRST,
    limits::{true_up, Charged, EndCounts},
};

/// What limits of tokens charged a request by [`InProcess::charge`]. Dropped, the charge stands.
#[derive(Debug)]
#[must_use = "a good end corrects the charge to the tokens it states"]
pub struct TokenCharge {
    engine: &'static InProcess,
    applied: u64,
    charged: Charged,
}

impl TokenCharge {
    /// Corrects the charge to what a good end states; `tokens_cached` is a part of `tokens_in`.
    /// Behind a spec applied since, the charge stands, as that of a request sent to a worker does.
    pub fn correct(self, tokens_in: u32, tokens_out: u32, tokens_cached: u32) {
        let document = self.engine.in_force();
        if document.applied != self.applied {
            return;
        }
        let Some(admitted) = document.spec.engine().admitted() else {
            return;
        };
        let (limits, by_kind) = admitted.trued_at(self.charged.admission());
        let counts = EndCounts {
            tokens_in,
            tokens_out,
            tokens_cached,
        };
        let now = || self.engine.clock.micros(Instant::now());
        true_up(limits, by_kind, self.charged, counts, false, now);
    }
}

impl InProcess {
    /// Whether the spec in force states a rate limit: a host asks it ahead of making a request for
    /// [`Self::charge`].
    #[must_use]
    pub fn limits_rates(&self) -> bool {
        self.in_force().charges
    }

    /// Charges `request` in the rate limits of the admission that its binding names, and picks no
    /// worker: the admission's hold and load limits are not asked. `size` is the body's own size,
    /// asked only where a limit counts tokens; `None` where none charged them.
    ///
    /// # Errors
    ///
    /// The refusal of a limit in `enforce` ([`Unplaced::refusal`]).
    pub fn charge(
        &'static self,
        request: &PlaceRequest<'_>,
        size: impl FnOnce() -> u32,
    ) -> Result<Option<TokenCharge>, Unplaced> {
        let document = self.in_force();
        let own = self.under(&document);
        let call = Call::default();
        let made = Made::asked(own, request, &call);
        let facts = made.matched_whole(&document.spec);
        let engine = document.spec.engine();
        let counts_tokens = engine.admitted().is_some_and(|admitted| {
            let at = engine.binding_position_of(&facts, facts.phase);
            at.is_some_and(|at| admitted.trues_at(at))
        });
        let tokens = if counts_tokens { size() } else { 0 };
        let now = Instant::now();
        match charge_keeping(own, &facts, tokens, FIRST, Some(&made), None, now) {
            Ok(charged) => Ok(charged.any().then_some(TokenCharge {
                engine: self,
                applied: document.applied,
                charged,
            })),
            Err(refused) => picked(&refused)
                .map(|_| None)
                .inspect_err(|unplaced| self.count_unplaced(unplaced)),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/charge/tests.rs"]
mod tests;
