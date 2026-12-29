//! The rate limits of a request whose host picks its worker without this engine.

use std::{cell::Cell, time::Instant};

use super::{
    admitted::charge_sizing,
    call::Call,
    made::Made,
    place::picked,
    request::{PlaceRequest, Prompt},
    unplaced::Unplaced,
    InProcess,
};
use crate::engine::{
    framework::limits::{true_up, Charged, EndCounts},
    view::RequestFacts,
};

/// What limits of tokens charged a request. It stands until [`InProcess::correct`] says better, and
/// dropping it gives nothing back.
#[derive(Debug, PartialEq, Eq)]
pub struct TokenCharge {
    applied: u64,
    charged: Charged,
}

impl InProcess {
    /// Whether the spec in force states a rate limit: a host asks it ahead of making a request for
    /// [`Self::charge`].
    #[must_use]
    pub fn limits_rates(&self) -> bool {
        self.in_force().charges
    }

    /// Charges `request` in the rate limits of its binding's admission, and picks no worker: no hold
    /// or load limit is asked. `None` where no limit counts tokens. One spec answers the whole call:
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
    ) -> Result<Option<TokenCharge>, Unplaced> {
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
            Ok(charged) => Ok(charged.any().then_some(TokenCharge {
                applied: document.applied,
                charged,
            })),
            Err(refused) => picked(&refused)
                .map(|_| None)
                .inspect_err(|unplaced| self.count_unplaced(unplaced)),
        }
    }

    /// Corrects `charge` by one finished call of its request: the first takes the place of the
    /// estimate, unless an earlier road charged that, and each further one is added. `cached` is a
    /// part of `input`. Behind a spec applied since, the charge stands, as a worker's request's does.
    pub fn correct(&self, charge: &mut TokenCharge, input: u32, output: u32, cached: u32) {
        let document = self.in_force();
        let admitted = document.spec.engine().admitted();
        let Some(admitted) = admitted.filter(|_| document.applied == charge.applied) else {
            return;
        };
        // Set ahead of the settlement: a fault in it cannot give back twice.
        let charged = charge.charged;
        charge.charged = charged.next_call();
        let (limits, by_kind) = admitted.trued_at(charged.admission());
        let counts = EndCounts {
            tokens_in: input,
            tokens_out: output,
            tokens_cached: cached,
        };
        let now = || self.clock.micros(Instant::now());
        self.word_caught(|| true_up(limits, by_kind, charged, counts, false, now));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/charge/tests.rs"]
mod tests;
