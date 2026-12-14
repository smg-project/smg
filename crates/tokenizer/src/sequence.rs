use std::{borrow::Cow, sync::Arc};

use anyhow::Result;
use tokenizers::{decoders::DecoderWrapper, Decoder as _};

use crate::{
    byte_fallback::byte_token,
    byte_level::cut_start,
    huggingface::remainder_after_rewrite,
    traits::{DecodeStep, IncrementalDecoder, TokenIdType, Tokenizer as TokenizerTrait},
    CachedTokenizer, HuggingFaceTokenizer,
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

/// A held token owns only the complete prefix that survives in the release.
/// The run mirrors the decoder's window: its emitted prefix, then the tokens
/// still pending past it. Record IDs as they arrive and decode a prefix only
/// when a boundary needs it, reading it as the live step does.
#[derive(Default)]
pub(crate) struct HeldText {
    first: usize,
    ids: Vec<TokenIdType>,
    prefix_ids: usize,
    prefix: String,
    decoder: Option<Box<dyn IncrementalDecoder>>,
    text: String,
}

impl HeldText {
    pub(crate) fn clear(&mut self) {
        self.ids.clear();
    }

    pub(crate) fn first(&self) -> Option<usize> {
        (!self.ids.is_empty()).then_some(self.first)
    }

    pub(crate) fn hold(&mut self, seq: &Sequence, id: TokenIdType) {
        // A rewrite can take the token into the emitted prefix with no text.
        if seq.incremental.is_none() && seq.prefix_index >= seq.token_ids.len() {
            self.ids.clear();
            return;
        }
        if self.ids.is_empty() {
            self.first = seq.len();
            self.prefix_ids = seq.prefix_index;
            self.ids
                .extend_from_slice(&seq.token_ids[..seq.prefix_index]);
            self.prefix.clone_from(&seq.cached_prefix);
        }
        self.ids.push(id);
    }

    pub(crate) fn through(
        &mut self,
        seq: &Sequence,
        token: usize,
        released: &str,
    ) -> Result<usize> {
        let end = self.prefix_ids + (token - self.first + 1);
        let ids = &self.ids[..end];
        if seq.incremental.is_some() && self.decoder.is_none() {
            self.decoder = seq.tokenizer.incremental_decoder(seq.skip_special_tokens);
        }
        if let Some(decoder) = &mut self.decoder {
            decoder.reset();
            self.text.clear();
            for &id in ids {
                decoder.step_into(id, &mut self.text)?;
            }
            decoder.finish_into(&mut self.text)?;
            return Ok(common_bytes(&self.text, released));
        }
        self.text = seq.complete_text(ids)?;
        let tail = seq.past_prefix(ids, self.prefix_ids, &self.prefix, &self.text)?;
        Ok(common_bytes(&tail, released))
    }

    pub(crate) fn token_at(
        &mut self,
        seq: &Sequence,
        released: &str,
        byte: usize,
        min_tokens: usize,
    ) -> Result<usize> {
        let Some(first) = self.first() else {
            return Ok(seq.len());
        };
        let mut start = first.max(min_tokens + 1);
        let mut end = seq.len();
        // Most matches are on the releasing token, or the first eligible
        // token of a long run. Probe those ends before splitting the run.
        if start >= end || self.through(seq, end - 1, released)? < byte {
            return Ok(end);
        }
        end -= 1;
        if start == end || self.through(seq, start, released)? >= byte {
            return Ok(start);
        }
        start += 1;
        while start < end {
            let middle = start + (end - start) / 2;
            if self.through(seq, middle, released)? < byte {
                start = middle + 1;
            } else {
                end = middle;
            }
        }
        Ok(end)
    }
}

fn common_bytes(prefix: &str, released: &str) -> usize {
    prefix
        .char_indices()
        .zip(released.chars())
        .find_map(|((at, a), b)| (a != b).then_some(at))
        .unwrap_or_else(|| prefix.len().min(released.len()))
}

// A Replace can make or unmake a byte token before ByteFallback, or
// rewrite its replacement characters afterwards. Cut at the stage that
// actually reads the bytes.
fn finish_fallback_chain(
    decoder: &DecoderWrapper,
    mut pieces: Vec<String>,
) -> tokenizers::Result<Vec<String>> {
    if let DecoderWrapper::Sequence(sequence) = decoder {
        for stage in sequence.get_decoders() {
            pieces = finish_fallback_chain(stage, pieces)?;
        }
        return Ok(pieces);
    }
    if matches!(decoder, DecoderWrapper::ByteFallback(_)) {
        let mut run: Vec<_> = pieces
            .iter()
            .rev()
            .map_while(|text| byte_token(text))
            .collect();
        run.reverse();
        pieces.truncate(pieces.len() - (run.len() - cut_start(&run)));
    }
    decoder.decode_chain(pieces)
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

    fn huggingface(&self) -> Option<&HuggingFaceTokenizer> {
        let mut tokenizer = self.tokenizer.as_ref();
        while let Some(cache) = tokenizer.as_any().downcast_ref::<CachedTokenizer>() {
            tokenizer = cache.inner().as_ref();
        }
        tokenizer.as_any().downcast_ref()
    }

    fn complete_text(&self, ids: &[TokenIdType]) -> Result<String> {
        if self.tokenizer.uses_byte_fallback() {
            if let Some(hf) = self.huggingface() {
                let pipeline = hf.tokenizers_pipeline();
                if let Some(decoder) = pipeline.get_decoder() {
                    let added = pipeline.get_added_vocabulary();
                    let pieces = ids
                        .iter()
                        .filter_map(|&id| pipeline.id_to_token(id))
                        .filter(|text| !self.skip_special_tokens || !added.is_special_token(text))
                        .collect();
                    return finish_fallback_chain(decoder, pieces)
                        .map(|pieces| pieces.concat())
                        .map_err(|e| {
                            anyhow::Error::msg(format!("Decoding held text failed: {e}"))
                        });
                }
            }
        }
        let step = self.tokenizer.finish_decode(
            &mut ids.to_vec(),
            &mut String::new(),
            &mut 0,
            self.skip_special_tokens,
        )?;
        Ok(step.into_text())
    }

    /// The text a window's `decoded` adds past the emitted `prefix`, read as
    /// the live step reads it when the decoder rewrote that prefix. Counts
    /// no recovery.
    fn past_prefix<'a>(
        &self,
        ids: &[TokenIdType],
        prefix_index: usize,
        prefix: &str,
        decoded: &'a str,
    ) -> Result<Cow<'a, str>> {
        if let Some(tail) = decoded.strip_prefix(prefix) {
            return Ok(Cow::Borrowed(tail));
        }
        if let Some(hf) = self.huggingface() {
            let start =
                hf.streamed_run_start(ids, prefix_index, self.skip_special_tokens, prefix)?;
            return Ok(Cow::Owned(
                remainder_after_rewrite(decoded, prefix, start).0,
            ));
        }
        let mut split = prefix.len().min(decoded.len());
        while !decoded.is_char_boundary(split) {
            split -= 1;
        }
        Ok(Cow::Borrowed(&decoded[split..]))
    }

    pub(crate) fn preserves_strings(
        &self,
        strings: &[String],
        markers: &[&str],
        stops_on: impl Fn(TokenIdType) -> bool,
    ) -> Result<bool> {
        for &marker in markers {
            let Some(id) = self.token_to_id(marker) else {
                return Ok(false);
            };
            if self.decode_token(id)? != marker {
                return Ok(false);
            }
        }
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
