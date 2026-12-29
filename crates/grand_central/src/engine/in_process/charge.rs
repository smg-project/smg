//! The rate limits of a request whose host picks its worker without this engine.

use std::time::Instant;

use super::{
    admitted::charge_keeping,
    call::Call,
    made::Made,
    place::picked,
    request::{PlaceRequest, Prompt},
    unplaced::Unplaced,
    InProcess,
};
use crate::engine::{framework::admission::FIRST, view::RequestFacts};

impl InProcess {
    /// Whether the spec in force states a rate limit: a host asks it ahead of making a request for
    /// [`Self::charge`].
    #[must_use]
    pub fn limits_rates(&self) -> bool {
        self.in_force().charges
    }

    /// Charges `request` in the rate limits of its binding's admission, and picks no worker: no hold
    /// or load limit is asked, and nothing corrects the charge. One spec answers the whole call:
    /// `prompt` is asked where a decision for the model may read its size, and `size` (the body's)
    /// where the binding's admission counts tokens.
    ///
    /// # Errors
    ///
    /// The refusal of a limit in `enforce` ([`Unplaced::refusal`]), or the engine's own fault.
    pub fn charge<'a>(
        &self,
        request: &mut PlaceRequest<'a>,
        prompt: impl FnOnce() -> Prompt<'a>,
        size: impl FnOnce() -> u32,
    ) -> Result<(), Unplaced> {
        let document = self.in_force();
        let (own, spec) = (self.under(&document), &document.spec);
        let engine = spec.engine();
        if spec.needs().prompt_size && engine.needs_for(request.model, request.phase()).prompt_size
        {
            request.prompt = prompt();
        }
        let (request, call) = (&*request, Call::default());
        let made = Made::asked(own, request, &call);
        let charged = self.caught(|| {
            let facts = RequestFacts {
                attempt: request.attempt,
                tried: request.tried,
                ..made.matched_whole(spec)
            };
            let counting = engine.admitted().filter(|admitted| admitted.trues_up());
            let counts = counting.is_some_and(|admitted| {
                let at = engine.binding_position_of(&facts, facts.phase);
                at.is_some_and(|at| admitted.trues_at(at))
            });
            let tokens = if counts { size() } else { 0 };
            let now = Instant::now();
            Ok(charge_keeping(
                own,
                &facts,
                tokens,
                FIRST,
                Some(&made),
                None,
                now,
            ))
        });
        match charged.map_err(Unplaced::Refused)? {
            Ok(_) => Ok(()),
            Err(refused) => picked(&refused)
                .map(|_| ())
                .inspect_err(|unplaced| self.count_unplaced(unplaced)),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/charge/tests.rs"]
mod tests;
