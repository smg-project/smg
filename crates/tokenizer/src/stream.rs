// src/tokenizer/stream.rs

use std::sync::Arc;

use anyhow::Result;

use crate::{
    sequence::Sequence,
    traits::{self, TokenIdType},
};

/// The prompt ids a stream decodes behind: the text of its first token
/// depends on the tokens before it.
pub(crate) const INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET: usize = 5;

/// DecodeStream will keep the state necessary to produce individual chunks of
/// strings given an input stream of token_ids
///
/// Each step is the step of a [`Sequence`]: the tokenizer's own incremental
/// decoder where it has one, else its window step. Both read a window of the
/// last ids alone, so a run of ids that add no text (special tokens the
/// stream skips, bytes that never complete a character) costs each id its
/// own step, not a decode of the run so far.
///
/// The decode of the last prompt ids is text already sent: the first token
/// streams what the decode gains behind it, with the leading space it has
/// behind the prompt; a stream that ends while a character the prompt left
/// open is still open decodes its own tokens alone, as a text of their own.
/// A character the prompt leaves open streams whole where the first tokens
/// complete it, except behind the default step of the trait where the
/// tokenizer renders a cut sequence as one replacement character. Where the
/// last prompt ids render no text (a space byte the decoder strips off the
/// start of a text), their byte run stays open as well: a later byte that
/// leaves it invalid streams one replacement character for each of its
/// bytes, the prompt's among them, as the decode of the whole text reads.
pub struct DecodeStream {
    /// The incremental decode of the stream, seeded with the end of the
    /// prompt.
    sequence: Sequence,

    /// Every id of the stream, the prompt's first: what [`Self::tokens`]
    /// hands out.
    all_token_ids: Vec<TokenIdType>,
}

impl DecodeStream {
    pub fn new(
        tokenizer: Arc<dyn traits::Tokenizer>,
        prompt_token_ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> Self {
        let context = prompt_token_ids
            .len()
            .saturating_sub(INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET);
        Self {
            sequence: Sequence::behind_context(
                tokenizer,
                prompt_token_ids[context..].to_vec(),
                skip_special_tokens,
            ),
            all_token_ids: prompt_token_ids.to_vec(),
        }
    }

    /// Step appends a token_id to the internal state and tries to produce a text chunk.
    /// Returning `None` means the given id is not enough to produce a chunk.
    #[inline]
    pub fn step(&mut self, id: TokenIdType) -> Result<Option<String>> {
        self.all_token_ids.push(id);
        let text = self.sequence.append_token(id)?;
        Ok((!text.is_empty()).then_some(text))
    }

    /// Process multiple tokens at once
    pub fn step_batch(&mut self, token_ids: &[u32]) -> Result<Vec<String>> {
        // Pre-allocate with capacity - most tokens produce output
        let mut chunks = Vec::with_capacity(token_ids.len());

        for &token_id in token_ids {
            if let Some(text) = self.step(token_id)? {
                chunks.push(text);
            }
        }

        Ok(chunks)
    }

    /// End the stream, returning complete text still held by the decoder.
    pub fn flush(&mut self) -> Result<Option<String>> {
        let remaining = self.sequence.finish()?;
        Ok((!remaining.is_empty()).then_some(remaining))
    }

    /// Get all tokens processed so far
    pub fn tokens(&self) -> &[u32] {
        &self.all_token_ids
    }
}
