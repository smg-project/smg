//! String-stop matching on the decoded output, which an engine that sees token ids only cannot do.

use std::sync::Arc;

use llm_tokenizer::{
    stop::{StopRules, StopSequenceConfig, StopSequenceDecoder},
    traits::Tokenizer,
};
use tonic::Status;

pub(crate) struct RequestStops {
    tokenizer: Arc<dyn Tokenizer>,
    rules: StopRules,
    skip_special_tokens: bool,
}

impl RequestStops {
    /// `None` when the request carries no non-empty string stops.
    pub(crate) fn new(
        tokenizer: Option<&Arc<dyn Tokenizer>>,
        stops: &[String],
        skip_special_tokens: bool,
    ) -> Result<Option<Self>, Status> {
        if stops.iter().all(String::is_empty) {
            return Ok(None);
        }
        let Some(tokenizer) = tokenizer else {
            return Err(Status::failed_precondition(
                "string `stop` sequences need the model tokenizer, which this servicer could not \
                 load; start it with a local tokenizer directory",
            ));
        };
        let mut config = StopSequenceConfig::default();
        for stop in stops.iter().filter(|stop| !stop.is_empty()) {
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

    pub(crate) fn decoder(&self) -> StopSequenceDecoder {
        StopSequenceDecoder::for_stop_matching_with_rules(
            Arc::clone(&self.tokenizer),
            self.rules.clone(),
            self.skip_special_tokens,
        )
    }
}

/// A test case counts its own builds by a stop list no other case sends.
#[cfg(test)]
static RULE_BUILDS: std::sync::Mutex<Vec<Vec<String>>> = std::sync::Mutex::new(Vec::new());

#[cfg(test)]
pub(crate) fn rule_builds(stops: &[String]) -> usize {
    RULE_BUILDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .filter(|built| built.as_slice() == stops)
        .count()
}

/// Honours `min_tokens` as vLLM does: a string-stop match inside that window is dropped, but the
/// decode context is kept so a stop ending past the window still matches.
pub(crate) struct StopMatcher {
    decoder: Option<StopSequenceDecoder>,
    min_tokens: u32,
    generated: u32,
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
            return Ok(Some(decoder.matched_stop().unwrap_or_default().to_string()));
        }
        Ok(None)
    }
}

#[cfg(test)]
#[path = "../tests/unit/stop_match/tests.rs"]
mod tests;
