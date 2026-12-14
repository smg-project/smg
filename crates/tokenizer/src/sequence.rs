use std::sync::Arc;

use anyhow::Result;

use crate::{
    byte_fallback::byte_token,
    byte_level::cut_start,
    traits::{DecodeStep, IncrementalDecoder, TokenIdType, Tokenizer as TokenizerTrait},
};

/// Maintains state for an ongoing sequence of tokens and their decoded text.
///
/// Mirrors the design of the native `DecodeStream` in the HuggingFace `tokenizers`
/// crate but works through the `dyn Tokenizer` trait so it supports all backends
/// (HuggingFace, Tiktoken, Mock).
///
/// Key design decisions (matching native `DecodeStream`):
/// - **Token draining**: consumed tokens are drained from the buffer after each
///   successful step, keeping memory bounded regardless of generation length.
/// - **Prefix caching**: the decoded prefix string is cached between calls,
///   avoiding a redundant `decode()` on the next step.
pub struct Sequence {
    /// The tokenizer used for encoding/decoding
    tokenizer: Arc<dyn TokenizerTrait>,

    /// Sliding window of token ids needed for correct incremental decoding.
    /// Consumed tokens are drained after each successful step.
    token_ids: Vec<TokenIdType>,

    /// Total number of tokens ever appended (does NOT reset on drain).
    /// Used by callers that need the logical sequence length.
    total_tokens: usize,

    /// Index within `token_ids` that marks the start of the "prefix" window.
    /// Everything before this has already been decoded and can be drained.
    prefix_index: usize,

    /// Cached decoded prefix string from the previous successful step.
    /// On the next call we skip one `decode()` by reusing this.
    cached_prefix: String,

    /// Whether to skip special tokens when decoding
    skip_special_tokens: bool,
    /// The backend's own per-stream decoder, when it has one. Then
    /// `token_ids`, `prefix_index` and `cached_prefix` stay unused.
    incremental: Option<Box<dyn IncrementalDecoder>>,
    eager_stop_matching: bool,
    /// Steps and finishes whose decode no longer started with the emitted text
    /// and streamed a best-effort remainder instead (see [`DecodeStep`]).
    prefix_mismatches: u32,
}

/// Complete bytes a stream would release if it ended at this token.
#[derive(Default)]
pub(crate) struct HeldText {
    decoder: Option<Box<dyn IncrementalDecoder>>,
    text: String,
    recent: [TokenIdType; 1 + char::MAX.len_utf8()],
    window_len: usize,
    window_bytes: usize,
    complete_bytes: usize,
    fallback: FallbackRun,
}

// ByteFallback replaces each pending byte of an invalid run. Already
// emitted text stays as sent, and EOF drops an unfinished character.
#[derive(Default)]
struct FallbackRun {
    bytes: usize,
    tail: [u8; char::MAX.len_utf8()],
    tail_len: usize,
    invalid: bool,
    stripped: bool,
}

impl FallbackRun {
    fn push(&mut self, byte: u8) {
        self.bytes += 1;
        self.tail[self.tail_len] = byte;
        self.tail_len += 1;
        let end = cut_start(&self.tail[..self.tail_len]);
        self.invalid |= std::str::from_utf8(&self.tail[..end]).is_err();
        self.tail.copy_within(end..self.tail_len, 0);
        self.tail_len -= end;
    }

    fn text_len(&self, closed: bool) -> usize {
        let complete = if closed {
            self.bytes
        } else {
            self.bytes - self.tail_len
        };
        if self.invalid || (closed && self.tail_len != 0) {
            complete * char::REPLACEMENT_CHARACTER.len_utf8()
        } else {
            complete - usize::from(self.stripped)
        }
    }
}

impl HeldText {
    pub(crate) fn clear(&mut self) {
        self.window_len = 0;
        self.window_bytes = 0;
        self.complete_bytes = 0;
        self.fallback = FallbackRun::default();
    }

    pub(crate) fn through(&mut self, seq: &Sequence, id: TokenIdType) -> Result<usize> {
        if seq.tokenizer.uses_byte_fallback() {
            return self.through_fallback(seq, id);
        }
        if seq.incremental.is_some() && self.decoder.is_none() {
            self.decoder = seq.tokenizer.incremental_decoder(seq.skip_special_tokens);
        }
        let mut finished = |ids: &[TokenIdType]| -> Result<usize> {
            if let Some(decoder) = &mut self.decoder {
                decoder.reset();
                self.text.clear();
                for &token in ids {
                    decoder.step_into(token, &mut self.text)?;
                }
                decoder.finish_into(&mut self.text)?;
                return Ok(self.text.len());
            }
            let step = seq.tokenizer.finish_decode(
                &mut ids.to_vec(),
                &mut String::new(),
                &mut 0,
                seq.skip_special_tokens,
            )?;
            Ok(step.into_text().len())
        };

        // Keep one token for spacing and at most one unfinished character.
        if self.window_len == 0 && seq.prefix_index > 0 {
            self.recent[0] = seq.token_ids[seq.prefix_index - 1];
            self.window_len = 1;
            self.window_bytes = finished(&self.recent[..1])?;
        }
        self.recent[self.window_len] = id;
        let end = finished(&self.recent[..=self.window_len])?;
        // Two copies of a UTF-8 lead cannot both be incomplete. Skipped
        // IDs must not displace the lead.
        if end == self.window_bytes && finished(&[id, id])? == 0 {
            return Ok(self.complete_bytes);
        }
        self.window_len += 1;
        if end != self.window_bytes || self.window_len == self.recent.len() {
            self.complete_bytes += end.saturating_sub(self.window_bytes);
            self.recent[0] = id;
            self.window_len = 1;
            self.window_bytes = finished(&[id])?;
        }
        Ok(self.complete_bytes)
    }

    fn through_fallback(&mut self, seq: &Sequence, id: TokenIdType) -> Result<usize> {
        let length = |ids: &[TokenIdType]| {
            seq.tokenizer
                .decode(ids, seq.skip_special_tokens)
                .map(|text| text.len())
        };
        let pair = length(&[id, id])?;
        if pair != 0 {
            let first =
                seq.prefix_index == 0 && self.complete_bytes == 0 && self.fallback.bytes == 0;
            if let Some(byte) = seq
                .tokenizer
                .id_to_token(id)
                .as_deref()
                .and_then(byte_token)
            {
                if first && byte == b' ' {
                    self.fallback.stripped = length(&[id])? == 0;
                }
                self.fallback.push(byte);
            } else {
                self.complete_bytes += self.fallback.text_len(true);
                self.fallback = FallbackRun::default();
                // A decoder can strip one leading space from the entire window.
                let single = length(&[id])?;
                self.complete_bytes += if first {
                    single
                } else {
                    pair.saturating_sub(single)
                };
            }
        }
        Ok(self.complete_bytes + self.fallback.text_len(false))
    }
}

impl std::fmt::Debug for Sequence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sequence")
            .field("tokenizer", &"Arc<dyn Tokenizer>")
            .field(
                "token_ids",
                &format_args!("{}", {
                    let token_ids = &self.token_ids;
                    if token_ids.len() <= 20 {
                        format!("{token_ids:?}")
                    } else {
                        let first_ten = &token_ids[..10];
                        let last_ten = &token_ids[token_ids.len() - 10..];
                        format!("{first_ten:?} ... {last_ten:?}")
                    }
                }),
            )
            .field("prefix_index", &self.prefix_index)
            .field("buffer_len", &self.token_ids.len())
            .field("total_tokens", &self.total_tokens)
            .finish()
    }
}

impl Sequence {
    /// Create a new empty sequence
    pub fn new(tokenizer: Arc<dyn TokenizerTrait>) -> Self {
        Self::new_with_options(tokenizer, false)
    }

    /// Create a new empty sequence with skip_special_tokens option
    pub fn new_with_options(tokenizer: Arc<dyn TokenizerTrait>, skip_special_tokens: bool) -> Self {
        Self {
            incremental: tokenizer.incremental_decoder(skip_special_tokens),
            eager_stop_matching: false,
            prefix_mismatches: 0,
            tokenizer,
            token_ids: Vec::new(),
            total_tokens: 0,
            prefix_index: 0,
            cached_prefix: String::new(),
            skip_special_tokens,
        }
    }

    pub(crate) fn for_stop_matching(
        tokenizer: Arc<dyn TokenizerTrait>,
        skip_special_tokens: bool,
    ) -> Self {
        let mut sequence = Self::new_with_options(tokenizer, skip_special_tokens);
        sequence.eager_stop_matching = true;
        sequence
    }

    /// Create a sequence with initial tokens
    pub fn with_tokens(tokenizer: Arc<dyn TokenizerTrait>, token_ids: Vec<TokenIdType>) -> Self {
        Self::with_tokens_and_options(tokenizer, token_ids, false)
    }

    /// Create a sequence with initial tokens and skip_special_tokens option
    pub fn with_tokens_and_options(
        tokenizer: Arc<dyn TokenizerTrait>,
        token_ids: Vec<TokenIdType>,
        skip_special_tokens: bool,
    ) -> Self {
        let len = token_ids.len();
        let mut incremental = tokenizer.incremental_decoder(skip_special_tokens);
        if let Some(decoder) = incremental.as_mut() {
            // Position the decoder after the seed tokens; their text is not
            // emitted. Fall back to the generic path if the backend objects.
            if token_ids.iter().any(|&id| decoder.step(id).is_err()) {
                incremental = None;
            }
        }
        Self {
            incremental,
            eager_stop_matching: false,
            prefix_mismatches: 0,
            tokenizer,
            token_ids,
            total_tokens: len,
            prefix_index: len,
            cached_prefix: String::new(),
            skip_special_tokens,
        }
    }

    /// Check if the sequence is empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_tokens == 0
    }

    /// Get the total number of tokens appended (logical length, not buffer size)
    #[inline]
    pub fn len(&self) -> usize {
        self.total_tokens
    }

    /// Clear the sequence
    pub fn clear(&mut self) {
        self.token_ids.clear();
        self.total_tokens = 0;
        self.prefix_index = 0;
        self.cached_prefix.clear();
        self.prefix_mismatches = 0;
        if let Some(decoder) = self.incremental.as_mut() {
            decoder.reset();
        }
    }

    /// Append text to the sequence by encoding it.
    ///
    /// WARNING: Do not mix `append_text()` and `append_token()` on the same
    /// instance. `append_text()` does not invalidate the incremental decode
    /// cache (`cached_prefix`/`prefix_index`), so subsequent `append_token()`
    /// calls would diff against stale state.
    ///
    /// Set `add_special_tokens` to `true` for embeddings, or `false` for chat completion
    /// where the chat template already handles special tokens.
    pub fn append_text(&mut self, input: &str, add_special_tokens: bool) -> Result<()> {
        let encoding = self.tokenizer.encode(input, add_special_tokens)?;
        let ids = encoding.token_ids();
        self.token_ids.extend(ids);
        self.total_tokens += ids.len();
        Ok(())
    }

    /// Append a single token to the sequence and return newly decoded text.
    ///
    /// When the tokenizer provides an [`IncrementalDecoder`] (HuggingFace
    /// tokenizers with a plain `ByteLevel` decoder: Qwen, Llama 3, GPT-2 style
    /// vocabularies; every tiktoken vocabulary), the token goes through it and
    /// `token_ids()` / `text()` do not track a decode window. Otherwise this delegates to
    /// `Decoder::decode_step`: HuggingFace's native `step_decode_stream` for
    /// its other decoders, the default double-decode algorithm for the rest;
    /// both drain the retained ids and cache the prefix internally.
    #[inline]
    pub fn append_token(&mut self, token_id: TokenIdType) -> Result<String> {
        if let Some(decoder) = self.incremental.as_mut() {
            let text = decoder.step(token_id)?;
            self.total_tokens += 1;
            return Ok(text);
        }
        Ok(self.step_generic(token_id)?.into_text())
    }

    /// [`append_token`](Self::append_token), with the newly decoded text
    /// appended to `out`; says whether there was any. A stream that collects
    /// its text in one buffer takes each token's text without a string per
    /// token: the backend's own decoder appends it, and so does the generic
    /// step where the backend writes it from its tables
    /// (`Decoder::decode_step_into`).
    #[inline]
    pub fn append_token_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        if let Some(decoder) = self.incremental.as_mut() {
            let appended = decoder.step_into(token_id, out)?;
            self.total_tokens += 1;
            return Ok(appended);
        }
        let step = self.tokenizer.decode_step_into(
            token_id,
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
            self.skip_special_tokens,
            self.eager_stop_matching,
            out,
        )?;
        self.total_tokens += 1;
        if step.prefix_mismatch {
            self.prefix_mismatches += 1;
        }
        Ok(step.appended)
    }

    /// One token through the generic algorithm (`Decoder::decode_step`), with
    /// the sequence's counters kept.
    fn step_generic(&mut self, token_id: TokenIdType) -> Result<DecodeStep> {
        let step = self.tokenizer.decode_step_reporting(
            token_id,
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
            self.skip_special_tokens,
            self.eager_stop_matching,
        )?;
        self.total_tokens += 1;
        if step.prefix_mismatch {
            self.prefix_mismatches += 1;
        }
        Ok(step)
    }

    /// Finish incremental decoding without inventing an extra token: the
    /// text the decoder still holds (a replacement character waiting for
    /// text after it or a complete character held with the bytes after it),
    /// dropping the bytes of a character the end cut short. That holds
    /// whatever ended the stream, a length limit or a stop token the stop
    /// decoder matched (the stop token never goes through the decoder, and a
    /// visible stop's own text follows the held text); a token the decoder
    /// does see after those bytes closes the character at its step, as the
    /// reference stream does.
    /// A seeded sequence that generated nothing releases nothing: what the
    /// decoder holds is the seed's, and the seed is prompt text.
    pub fn finish(&mut self) -> Result<String> {
        if let Some(decoder) = self.incremental.as_mut() {
            let mut text = String::new();
            // In this mode `token_ids` holds the seed alone and
            // `total_tokens` grows with every token appended after it.
            if self.total_tokens > self.token_ids.len() {
                decoder.finish_into(&mut text)?;
            } else {
                decoder.reset();
            }
            return Ok(text);
        }
        let step = self.tokenizer.finish_decode(
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
            self.skip_special_tokens,
        )?;
        if step.prefix_mismatch {
            self.prefix_mismatches += 1;
        }
        Ok(step.into_text())
    }

    /// How many steps or finishes of this sequence streamed a best-effort
    /// remainder because the decoder had rewritten text already emitted.
    #[inline]
    pub fn prefix_mismatches(&self) -> u32 {
        self.prefix_mismatches
    }

    /// Get a reference to the tokenizer
    #[inline]
    pub fn tokenizer(&self) -> &Arc<dyn TokenizerTrait> {
        &self.tokenizer
    }

    pub(crate) fn token_to_id(&self, text: &str) -> Option<TokenIdType> {
        self.tokenizer.token_to_id(text)
    }

    /// Decode one token in isolation under this stream's special-token policy.
    pub(crate) fn decode_token(&self, id: TokenIdType) -> Result<String> {
        self.tokenizer.decode(&[id], self.skip_special_tokens)
    }

    pub(crate) fn preserves_strings(
        &self,
        strings: &[String],
        stops_on: impl Fn(TokenIdType) -> bool,
    ) -> Result<bool> {
        if self.skip_special_tokens {
            for text in strings {
                let encoded = self.tokenizer.encode(text, false)?;
                let ids = encoded.token_ids();
                if matches!(ids, [id] if stops_on(*id)) {
                    continue;
                }
                if self.tokenizer.decode(ids, true)? != self.tokenizer.decode(ids, false)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Get the current token ids in the buffer (sliding window, not full history).
    /// Empty, apart from any seed tokens, when the tokenizer provides its own
    /// incremental decoder (see [`append_token`](Self::append_token)).
    #[inline]
    pub fn token_ids(&self) -> &[TokenIdType] {
        &self.token_ids
    }

    /// Decode the current buffer to text.
    ///
    /// WARNING: after `append_token()` calls, this only decodes the sliding
    /// window (retained tokens), not the full sequence history, and nothing
    /// at all when the tokenizer provides its own incremental decoder. Use the
    /// incremental return values from `append_token()` to build the full text.
    pub fn text(&self) -> Result<String> {
        self.tokenizer
            .decode(&self.token_ids, self.skip_special_tokens)
    }

    /// Get whether special tokens are skipped during decoding
    #[inline]
    pub fn skip_special_tokens(&self) -> bool {
        self.skip_special_tokens
    }
}

#[cfg(test)]
mod tests {
    use crate::{mock::MockTokenizer, *};

    #[test]
    fn test_sequence_new() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let seq = Sequence::new(tokenizer);
        assert!(seq.is_empty());
        assert_eq!(seq.len(), 0);
    }

    #[test]
    fn test_sequence_append_text() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        seq.append_text("Hello", false).unwrap();
        assert!(!seq.is_empty());

        let text = seq.text().unwrap();
        assert_eq!(text, "Hello");
    }

    #[test]
    fn test_sequence_append_token() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer.clone());

        // Start with an empty sequence and append token 1 ("Hello")
        let text1 = seq.append_token(1).unwrap();
        assert_eq!(text1, "Hello");

        // Now append token 2 ("world")
        // The mock tokenizer will decode [1, 2] as "Hello world" (with a space)
        let text2 = seq.append_token(2).unwrap();
        // The incremental text should be " world" (with the space that the mock tokenizer adds)
        assert_eq!(text2, " world");
    }

    #[test]
    fn append_token_into_takes_the_text_only_into_a_buffer_with_no_allocation() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        // A fresh string has nothing to keep: the step's text is taken as it is.
        let mut fresh = String::new();
        assert!(seq.append_token_into(1, &mut fresh).unwrap());
        assert_eq!(fresh, "Hello");

        // A cleared buffer kept for reuse keeps its capacity across the
        // tick's first token.
        let mut reused = String::with_capacity(256);
        reused.clear();
        assert!(seq.append_token_into(2, &mut reused).unwrap());
        assert_eq!(reused, " world");
        assert!(reused.capacity() >= 256);
    }

    #[test]
    fn test_sequence_clear() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        seq.append_text("Hello world", false).unwrap();
        assert!(!seq.is_empty());

        seq.clear();
        assert!(seq.is_empty());
        assert_eq!(seq.len(), 0);
    }

    #[test]
    fn test_sequence_debug() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        seq.append_text("Test", false).unwrap();
        let debug_str = format!("{seq:?}");
        assert!(debug_str.contains("Sequence"));
        assert!(debug_str.contains("total_tokens"));
    }

    #[test]
    fn test_sequence_token_drain() {
        // Verify that the token buffer stays bounded after many appends
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        // Append many tokens and accumulate decoded output
        let mut output = String::new();
        let mut all_token_ids = Vec::new();
        for i in 0..100 {
            let token_id = (i % 5) + 1; // cycle through mock tokens
            all_token_ids.push(token_id);
            let text = seq.append_token(token_id).unwrap();
            output.push_str(&text);
        }

        // Logical length should reflect all tokens
        assert_eq!(seq.len(), 100);

        // Buffer should be much smaller than 100 due to draining
        assert!(
            seq.token_ids().len() < 100,
            "Token buffer should be drained, but has {} entries",
            seq.token_ids().len()
        );

        // Accumulated output must match a full decode of all tokens
        let expected = seq.tokenizer().decode(&all_token_ids, false).unwrap();
        assert_eq!(
            output, expected,
            "Drained incremental output must match full decode"
        );
    }
}
