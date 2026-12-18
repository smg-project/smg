//! String-stop matching on the decoded output: what an engine that sees
//! token ids only cannot do, so the servicer that owns the tokenizer does.

use std::sync::Arc;

use llm_tokenizer::{
    stop::{StopRules, StopSequenceConfig, StopSequenceDecoder},
    traits::Tokenizer,
};
use tonic::Status;

/// A request's string stops, built once: every choice gets a matcher of its
/// own over them ([`Self::decoder`]). Visible (included-in-output) stops only
/// change the text the Router trims; the servicer only needs the match itself.
pub(crate) struct RequestStops {
    tokenizer: Arc<dyn Tokenizer>,
    rules: StopRules,
    skip_special_tokens: bool,
}

impl RequestStops {
    /// The rules of `stops`, or `None` when the request carries no string
    /// stops.
    pub(crate) fn new(
        tokenizer: Option<&Arc<dyn Tokenizer>>,
        stops: &[String],
        skip_special_tokens: bool,
    ) -> Result<Option<Self>, Status> {
        if stops.is_empty() {
            return Ok(None);
        }
        let Some(tokenizer) = tokenizer else {
            return Err(Status::failed_precondition(
                "string `stop` sequences need the model tokenizer, which this servicer could not \
                 load; start it with a local tokenizer directory",
            ));
        };
        let mut config = StopSequenceConfig::default();
        for stop in stops {
            config = config.with_stop_sequence(stop.clone());
        }
        #[cfg(test)]
        RULE_BUILDS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(stops.to_vec());
        Ok(Some(Self {
            tokenizer: Arc::clone(tokenizer),
            rules: StopRules::new(config),
            skip_special_tokens,
        }))
    }

    /// One choice's matcher: a decode state of its own over the request's
    /// rules, which it copies, not rebuilds.
    pub(crate) fn decoder(&self) -> StopSequenceDecoder {
        StopSequenceDecoder::for_stop_matching_with_rules(
            Arc::clone(&self.tokenizer),
            self.rules.clone(),
            self.skip_special_tokens,
        )
    }
}

/// Every stop list this test binary built rules for, one entry a build: a
/// case counts its own request's builds by a stop list no other case sends.
#[cfg(test)]
static RULE_BUILDS: std::sync::Mutex<Vec<Vec<String>>> = std::sync::Mutex::new(Vec::new());

/// How many times this test binary built the rules of `stops`.
#[cfg(test)]
pub(crate) fn rule_builds(stops: &[String]) -> usize {
    RULE_BUILDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .filter(|built| built.as_slice() == stops)
        .count()
}

/// One choice's stop matcher: feeds generated tokens to the decoder and
/// honours `min_tokens` the way vLLM does (string stops are only checked
/// once the output exceeds it, so a match inside that window is dropped;
/// the matcher keeps its decode context and the matched text's tail, so a
/// stop that ends past the window still matches).
pub(crate) struct StopMatcher {
    decoder: Option<StopSequenceDecoder>,
    min_tokens: u32,
    generated: u32,
    /// Where the decoder puts the text it releases; the matcher only wants
    /// the match, so the buffer is cleared before every token.
    text: String,
}

impl StopMatcher {
    pub(crate) fn new(decoder: Option<StopSequenceDecoder>, min_tokens: u32) -> Self {
        Self {
            decoder,
            min_tokens,
            generated: 0,
            text: String::new(),
        }
    }

    /// Feed this tick's tokens; the matched stop string when one matched.
    pub(crate) fn feed(&mut self, token_ids: &[u32]) -> Result<Option<String>, Status> {
        let Some(decoder) = self.decoder.as_mut() else {
            self.generated = self
                .generated
                .saturating_add(u32::try_from(token_ids.len()).unwrap_or(u32::MAX));
            return Ok(None);
        };
        for &token in token_ids {
            self.generated = self.generated.saturating_add(1);
            self.text.clear();
            decoder
                .process_token_into(token, &mut self.text)
                .map_err(|error| {
                    Status::internal(format!("incremental detokenization failed: {error}"))
                })?;
            if !decoder.is_stopped() {
                continue;
            }
            if self.generated <= self.min_tokens {
                decoder.resume();
                continue;
            }
            // Only string sequences are registered on the decoder, so a stop
            // always names its matched string.
            return Ok(Some(decoder.matched_stop().unwrap_or_default().to_string()));
        }
        Ok(None)
    }
}

#[cfg(test)]
#[path = "../tests/unit/stop_match/tests.rs"]
mod tests;
