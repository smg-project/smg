use std::sync::Arc;

use anyhow::Result;

use crate::{
    byte_fallback::ByteFallbackStream,
    cache::CachedTokenizer,
    huggingface::HuggingFaceTokenizer,
    traits::{DecodeStep, IncrementalDecoder, TokenIdType, Tokenizer as TokenizerTrait},
};

/// Wraps `Option<Box<ByteFallbackStream>>`; `Drop` hands `Some` to a cold out-of-line helper so
/// `drop_in_place::<DecoderSlot>` stays small enough to inline into `Sequence` for other families.
struct ColdByteFallback(Option<Box<ByteFallbackStream>>);

#[cold]
#[inline(never)]
fn drop_byte_fallback(stream: Box<ByteFallbackStream>) {
    drop(stream);
}

impl Drop for ColdByteFallback {
    #[inline]
    fn drop(&mut self) {
        if let Some(s) = self.0.take() {
            drop_byte_fallback(s);
        }
    }
}

/// Active per-stream decoder backing a [`Sequence`].
///
/// The generic `Window` (`None`) and [`ByteFallbackStream`] (`Some`) share the second variant, so
/// `rustc` niche-packs the discriminant into the fat pointer's non-null vtable word. That keeps
/// `size_of::<DecoderSlot>() == 16`, the size of `Option<Box<dyn IncrementalDecoder>>`, and
/// `Sequence` at 104 bytes with no extra fields or drop checks for other model families.
/// `Other(ColdByteFallback(None))` takes the generic window road.
enum DecoderSlot {
    Incremental(Box<dyn IncrementalDecoder>),
    Other(ColdByteFallback),
}

const _: () = assert!(size_of::<DecoderSlot>() == size_of::<Option<Box<dyn IncrementalDecoder>>>());

#[cfg(test)]
impl DecoderSlot {
    fn is_some(&self) -> bool {
        !matches!(self, Self::Other(ColdByteFallback(None)))
    }
}

/// Peels any [`CachedTokenizer`] layers via `as_any()` and builds a [`ByteFallbackStream`] when
/// `tokenizer` is a [`PieceTable`](crate::byte_fallback::PieceTable)-backed
/// [`HuggingFaceTokenizer`] eligible for direct streaming. `#[cold]` and `#[inline(never)]`:
/// families whose `sequence_decoder` returns `Some` never enter it.
#[cold]
#[inline(never)]
fn byte_fallback_stream(
    tokenizer: &Arc<dyn TokenizerTrait>,
    seed: &[TokenIdType],
    skip: bool,
    eager: bool,
) -> Option<Box<ByteFallbackStream>> {
    let mut current: &dyn TokenizerTrait = tokenizer.as_ref();
    let table = loop {
        let any = current.as_any();
        if let Some(hf) = any.downcast_ref::<HuggingFaceTokenizer>() {
            break hf.byte_fallback_pieces()?;
        }
        current = any.downcast_ref::<CachedTokenizer>()?.inner().as_ref();
    };
    if !table.supports_direct_stream() {
        return None;
    }
    let tail = match seed {
        [] => None,
        _ => Some(table.seeded_plain_tail(seed, skip)?),
    };
    let s = ByteFallbackStream::new(table.clone(), tokenizer.clone(), skip, eager, tail);
    Some(Box::new(s))
}

/// Maintains state for an ongoing sequence of tokens and their decoded text.
///
/// Mirrors the native `DecodeStream` of the HuggingFace `tokenizers` crate, but works through the
/// `dyn Tokenizer` trait so it supports all backends (HuggingFace, Tiktoken, Mock).
/// - **Token draining**: consumed tokens are drained after each successful step, which bounds
///   memory however long the generation runs.
/// - **Prefix caching**: the decoded prefix is cached between calls, saving one `decode()` a step.
pub struct Sequence {
    tokenizer: Arc<dyn TokenizerTrait>,

    /// Sliding window of token ids needed for incremental decoding; consumed ids are drained
    /// after each successful step.
    token_ids: Vec<TokenIdType>,

    /// Tokens ever appended; not reset on drain (the logical length).
    total_tokens: usize,

    /// Start of the prefix window in `token_ids`; ids before it are decoded and can be drained.
    prefix_index: usize,

    /// Decoded prefix of the previous successful step, reused to skip one `decode()`.
    cached_prefix: String,

    skip_special_tokens: bool,
    /// The per-stream decoder, if any. With a stream decoder (`Incremental` or `Other(Some)`),
    /// `token_ids` (apart from any seed), `prefix_index` and `cached_prefix` stay unused.
    incremental: DecoderSlot,
    eager_stop_matching: bool,
    /// Began from seed tokens: the window then holds only what followed the seed's set-up, and
    /// it ends through `Decoder::finish_decode` (else `finish_unseeded_decode`).
    seeded: bool,
    /// Steps and finishes whose decode no longer started with the emitted text and streamed a
    /// best-effort remainder instead (see [`DecodeStep`]).
    prefix_mismatches: u32,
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
    #[inline]
    pub fn new_with_options(tokenizer: Arc<dyn TokenizerTrait>, skip_special_tokens: bool) -> Self {
        Self::new_inner(tokenizer, skip_special_tokens, false)
    }

    #[inline]
    pub(crate) fn for_stop_matching(
        tokenizer: Arc<dyn TokenizerTrait>,
        skip_special_tokens: bool,
    ) -> Self {
        Self::new_inner(tokenizer, skip_special_tokens, true)
    }

    #[inline]
    fn new_inner(tokenizer: Arc<dyn TokenizerTrait>, skip: bool, eager: bool) -> Self {
        let incremental = match tokenizer.sequence_decoder(skip) {
            Some(decoder) => DecoderSlot::Incremental(decoder),
            None => DecoderSlot::Other(ColdByteFallback(byte_fallback_stream(
                &tokenizer,
                &[],
                skip,
                eager,
            ))),
        };
        Self {
            incremental,
            eager_stop_matching: eager,
            seeded: false,
            prefix_mismatches: 0,
            tokenizer,
            token_ids: Vec::new(),
            total_tokens: 0,
            prefix_index: 0,
            cached_prefix: String::new(),
            skip_special_tokens: skip,
        }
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
        // Non-empty seed tokens position the decoder; their text is not emitted. One match keeps
        // non-byte-fallback families from re-testing `Option` (`len != 0`).
        let incremental = match tokenizer.sequence_decoder(skip_special_tokens) {
            Some(mut decoder) => {
                if len != 0 && decoder.seed(&token_ids).is_err() {
                    DecoderSlot::Other(ColdByteFallback(None))
                } else {
                    DecoderSlot::Incremental(decoder)
                }
            }
            None => DecoderSlot::Other(ColdByteFallback(byte_fallback_stream(
                &tokenizer,
                &token_ids,
                skip_special_tokens,
                false,
            ))),
        };
        Self {
            incremental,
            eager_stop_matching: false,
            seeded: len > 0,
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
        self.seeded = false;
        match &mut self.incremental {
            DecoderSlot::Incremental(decoder) => decoder.reset(),
            DecoderSlot::Other(ColdByteFallback(Some(stream))) => stream.reset(),
            DecoderSlot::Other(ColdByteFallback(None)) => {}
        }
    }

    /// Append text to the sequence by encoding it.
    ///
    /// WARNING: do not mix `append_text()` and `append_token()` on one instance. `append_text()`
    /// does not invalidate the incremental decode cache (`cached_prefix`/`prefix_index`), so later
    /// `append_token()` calls would diff against stale state.
    ///
    /// `add_special_tokens`: `true` for embeddings, `false` for chat completion, where the chat
    /// template already handles special tokens.
    pub fn append_text(&mut self, input: &str, add_special_tokens: bool) -> Result<()> {
        let encoding = self.tokenizer.encode(input, add_special_tokens)?;
        let ids = encoding.token_ids();
        self.token_ids.extend(ids);
        self.total_tokens += ids.len();
        Ok(())
    }

    /// Append a single token to the sequence and return newly decoded text.
    ///
    /// The token goes through a stream decoder, and `token_ids()` / `text()` track no decode
    /// window (only any seed is retained), when the tokenizer provides an [`IncrementalDecoder`]
    /// (HuggingFace tokenizers with a plain `ByteLevel` decoder: Qwen, Llama 3, GPT-2 style
    /// vocabularies; every tiktoken vocabulary), or when `Sequence` installs the direct
    /// `ByteFallbackStream` for SentencePiece byte-fallback chains (Gemma 3, Gemma 4, Llama 2) on
    /// eligible vocabularies and seeds.
    /// Otherwise this delegates to `Decoder::decode_step`: HuggingFace's native
    /// `step_decode_stream` for its remaining decoders, the default double-decode algorithm for
    /// the rest; both drain the retained ids and cache the prefix internally.
    #[inline]
    pub fn append_token(&mut self, token_id: TokenIdType) -> Result<String> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
            let text = decoder.step(token_id)?;
            self.total_tokens += 1;
            return Ok(text);
        }
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            let text = stream.step(token_id)?;
            self.total_tokens += 1;
            return Ok(text);
        }
        Ok(self.step_generic(token_id)?.into_text())
    }

    /// [`append_token`](Self::append_token), with the newly decoded text appended to `out`; says
    /// whether there was any. A stream collecting its text in one buffer needs no string per
    /// token: the backend's own decoder appends it, and so does the generic step where the
    /// backend writes it from its tables (`Decoder::decode_step_into`).
    #[inline]
    pub fn append_token_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
            let appended = decoder.step_into(token_id, out)?;
            self.total_tokens += 1;
            return Ok(appended);
        }
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            let appended = stream.step_into(token_id, out)?;
            self.total_tokens += 1;
            return Ok(appended);
        }
        self.append_token_into_window(token_id, out)
    }

    #[cold]
    #[inline(never)]
    fn append_token_into_window(&mut self, id: TokenIdType, out: &mut String) -> Result<bool> {
        let step = self.tokenizer.decode_step_into(
            id,
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
            self.skip_special_tokens,
            self.eager_stop_matching,
            out,
        )?;
        self.total_tokens += 1;
        self.prefix_mismatches += u32::from(step.prefix_mismatch);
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

    /// Finish incremental decoding without inventing an extra token: returns the text the decoder
    /// still holds (a replacement character waiting for text after it, or a complete character
    /// held with the bytes after it) and drops the bytes of a character the end cut short.
    /// That holds whatever ended the stream, a length limit or a stop token the stop decoder
    /// matched (that token never goes through the decoder, and a visible stop's own text follows
    /// the held text). A token the decoder does see after those bytes closes the character at its
    /// step, as the reference stream does.
    /// A seeded sequence that generated nothing releases nothing: the decoder holds the seed's
    /// text, and the seed is prompt text.
    #[inline]
    pub fn finish(&mut self) -> Result<String> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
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
        self.finish_other()
    }

    #[cold]
    #[inline(never)]
    fn finish_other(&mut self) -> Result<String> {
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            return stream.finish();
        }
        let (ids, prefix, index) = (
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
        );
        let step = if self.seeded {
            self.tokenizer
                .finish_decode(ids, prefix, index, self.skip_special_tokens)?
        } else {
            self.tokenizer
                .finish_unseeded_decode(ids, prefix, index, self.skip_special_tokens)?
        };
        if step.prefix_mismatch {
            self.prefix_mismatches += 1;
        }
        Ok(step.into_text())
    }

    /// How many steps or finishes of this sequence streamed a best-effort
    /// remainder because the decoder had rewritten text already emitted.
    #[inline]
    pub fn prefix_mismatches(&self) -> u32 {
        match &self.incremental {
            DecoderSlot::Other(ColdByteFallback(Some(s))) => s.prefix_mismatches(),
            _ => self.prefix_mismatches,
        }
    }

    /// Active decode window length: the direct byte-fallback stream's live
    /// `BfWindow` when active, else `Sequence`'s own window buffer.
    #[inline]
    pub(crate) fn window_len(&self) -> usize {
        match &self.incremental {
            DecoderSlot::Other(ColdByteFallback(Some(s))) => s.window_len(),
            _ => self.token_ids.len(),
        }
    }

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

    /// Whether `Sequence` installed a direct stream decoder (`Incremental` or
    /// `ByteFallbackStream`) rather than falling back to the generic window.
    #[cfg(test)]
    pub(crate) fn has_direct_stream(&self) -> bool {
        self.incremental.is_some()
    }

    /// The token ids in the buffer (a sliding window, not the full history). With a direct stream
    /// decoder (the tokenizer's [`IncrementalDecoder`] or `ByteFallbackStream` on eligible
    /// vocabularies) only any seed tokens stay across `append_token*` and `finish()`: empty when
    /// unseeded, cleared by `clear()`.
    #[inline]
    pub fn token_ids(&self) -> &[TokenIdType] {
        &self.token_ids
    }

    /// Decode the current buffer to text.
    ///
    /// WARNING: after `append_token()` calls, this decodes only the sliding window (retained
    /// tokens), not the full history; with a direct stream decoder, only any retained seed (see
    /// [`token_ids`](Self::token_ids)). Build the full text from the return values of
    /// `append_token()`.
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

        // The mock tokenizer decodes [1, 2] as "Hello world", so the step yields " world".
        let text2 = seq.append_token(2).unwrap();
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
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        let mut output = String::new();
        let mut all_token_ids = Vec::new();
        for i in 0..100 {
            let token_id = (i % 5) + 1; // cycle through mock tokens
            all_token_ids.push(token_id);
            let text = seq.append_token(token_id).unwrap();
            output.push_str(&text);
        }

        assert_eq!(seq.len(), 100);

        assert!(
            seq.token_ids().len() < 100,
            "Token buffer should be drained, but has {} entries",
            seq.token_ids().len()
        );

        let expected = seq.tokenizer().decode(&all_token_ids, false).unwrap();
        assert_eq!(
            output, expected,
            "Drained incremental output must match full decode"
        );
    }

    #[test]
    fn empty_seed_takes_unseeded_road_and_matches_fresh_sequence() {
        struct NoSeedDecoder {
            inner: Vec<TokenIdType>,
        }

        impl IncrementalDecoder for NoSeedDecoder {
            fn step(&mut self, token_id: TokenIdType) -> Result<String> {
                self.inner.push(token_id);
                Ok(format!("t{token_id}"))
            }

            fn finish_into(&mut self, out: &mut String) -> Result<bool> {
                if self.inner.is_empty() {
                    return Ok(false);
                }
                out.push_str(":end");
                self.inner.clear();
                Ok(true)
            }

            fn reset(&mut self) {
                self.inner.clear();
            }

            fn seed(&mut self, _ids: &[TokenIdType]) -> Result<()> {
                panic!("empty seed must not call IncrementalDecoder::seed");
            }
        }

        struct WrapTokenizer(MockTokenizer);

        impl Encoder for WrapTokenizer {
            fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding> {
                self.0.encode(input, add_special_tokens)
            }
            fn encode_batch(
                &self,
                inputs: &[&str],
                add_special_tokens: bool,
            ) -> Result<Vec<Encoding>> {
                self.0.encode_batch(inputs, add_special_tokens)
            }
        }

        impl Decoder for WrapTokenizer {
            fn decode(
                &self,
                token_ids: &[TokenIdType],
                skip_special_tokens: bool,
            ) -> Result<String> {
                self.0.decode(token_ids, skip_special_tokens)
            }
            fn sequence_decoder(
                &self,
                _skip_special_tokens: bool,
            ) -> Option<Box<dyn IncrementalDecoder>> {
                Some(Box::new(NoSeedDecoder { inner: Vec::new() }))
            }
        }

        impl TokenizerTrait for WrapTokenizer {
            fn vocab_size(&self) -> usize {
                self.0.vocab_size()
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                self.0.get_special_tokens()
            }
            fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
                self.0.token_to_id(token)
            }
            fn id_to_token(&self, id: TokenIdType) -> Option<String> {
                self.0.id_to_token(id)
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let tokenizers: [Arc<dyn TokenizerTrait>; 2] = [
            Arc::new(MockTokenizer::new()),
            Arc::new(WrapTokenizer(MockTokenizer::new())),
        ];

        for tok in tokenizers {
            // `with_tokens` vs `new`
            let mut from_empty = Sequence::with_tokens(Arc::clone(&tok), Vec::new());
            let mut fresh = Sequence::new(Arc::clone(&tok));
            assert_eq!(from_empty.seeded, fresh.seeded);
            assert!(!from_empty.seeded);
            assert_eq!(from_empty.len(), fresh.len());
            assert_eq!(from_empty.prefix_index, fresh.prefix_index);
            assert_eq!(from_empty.skip_special_tokens, fresh.skip_special_tokens);
            assert_eq!(
                from_empty.incremental.is_some(),
                fresh.incremental.is_some()
            );
            for id in [1, 2, 3] {
                assert_eq!(
                    from_empty.append_token(id).unwrap(),
                    fresh.append_token(id).unwrap()
                );
            }
            assert_eq!(from_empty.finish().unwrap(), fresh.finish().unwrap());

            // `with_tokens_and_options` vs `new_with_options` for both skip flags
            for skip in [false, true] {
                let mut from_empty =
                    Sequence::with_tokens_and_options(Arc::clone(&tok), Vec::new(), skip);
                let mut fresh = Sequence::new_with_options(Arc::clone(&tok), skip);
                assert_eq!(from_empty.seeded, fresh.seeded);
                assert!(!from_empty.seeded);
                assert_eq!(from_empty.len(), fresh.len());
                assert_eq!(from_empty.prefix_index, fresh.prefix_index);
                assert_eq!(from_empty.skip_special_tokens, fresh.skip_special_tokens);
                assert_eq!(
                    from_empty.incremental.is_some(),
                    fresh.incremental.is_some()
                );
                for id in [1, 2] {
                    assert_eq!(
                        from_empty.append_token(id).unwrap(),
                        fresh.append_token(id).unwrap()
                    );
                }
                assert_eq!(from_empty.finish().unwrap(), fresh.finish().unwrap());
            }
        }
    }
}
