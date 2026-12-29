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
    /// `prompt` is asked where it reads a prompt's size, `size` (the body's) where it limits tokens.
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
        if spec.needs().prompt_size {
            request.prompt = prompt();
        }
        let tokens = if spec.limits_tokens() { size() } else { 0 };
        let (request, call) = (&*request, Call::default());
        let made = Made::asked(own, request, &call);
        let charged = self.caught(|| {
            let facts = RequestFacts {
                attempt: request.attempt,
                tried: request.tried,
                ..made.matched_whole(spec)
            };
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
