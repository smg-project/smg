//! The rate limits of a request whose host picks its worker without this engine.

use std::cell::Cell;

use super::{
    admitted::charge_sizing,
    call::Call,
    made::Made,
    place::picked,
    request::{PlaceRequest, Prompt},
    unplaced::Unplaced,
    InProcess,
};
use crate::engine::view::RequestFacts;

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
        // Set while the host sizes the body: a panic raised then is the host's own.
        let asking = Cell::new(false);
        let sized = || {
            asking.set(true);
            let tokens = size();
            asking.set(false);
            tokens
        };
        let charged = self.caught_asking(&asking, || {
            let facts = RequestFacts {
                attempt: request.attempt,
                tried: request.tried,
                ..made.matched_whole(spec)
            };
            Ok(charge_sizing(own, &facts, sized, &made))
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
