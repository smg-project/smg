use std::sync::Arc;

use anyhow::Result;

use crate::traits::{DecodeStep, IncrementalDecoder, TokenIdType, Tokenizer as TokenizerTrait};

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
    /// The replacement characters the context of a stream rendered for the
    /// ids its window keeps pending ([`Self::behind_context`]): text sent
    /// already, taken off the first text the steps or the end release.
    held: String,
    /// The ids [`Self::held`] stands for and the first ids stepped behind
    /// them that render text, [`OPEN_IDS`] at most: they tell a character
    /// those ids completed from a replacement character sent already.
    open: Vec<TokenIdType>,
    /// How many ids of [`Self::open`] the context left pending.
    pending: usize,
}

/// How many ids behind the pending ones are kept to read whether they
/// completed a character: a character holds four bytes at most, so three
/// ids behind a pending one complete it.
const OPEN_IDS: usize = 3;

/// Whether `text` is one replacement character for each of `ids` ids.
fn replacement_run(text: &str, ids: usize) -> bool {
    ids > 0
        && text.len() == ids * '\u{FFFD}'.len_utf8()
        && text.chars().all(|character| character == '\u{FFFD}')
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
            held: String::new(),
            open: Vec::new(),
            pending: 0,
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
        Self::seeded(tokenizer, token_ids, skip_special_tokens).0
    }

    /// [`Self::with_tokens_and_options`], with the bytes of text the
    /// backend's own decoder made final over the seed: what the seed's
    /// decode holds beyond them, the decoder still keeps back.
    fn seeded(
        tokenizer: Arc<dyn TokenizerTrait>,
        token_ids: Vec<TokenIdType>,
        skip_special_tokens: bool,
    ) -> (Self, usize) {
        let len = token_ids.len();
        let mut incremental = tokenizer.incremental_decoder(skip_special_tokens);
        let mut settled = 0;
        if let Some(decoder) = incremental.as_mut() {
            // Position the decoder after the seed tokens; their text is not
            // emitted. Fall back to the generic path if the backend objects.
            let stepped = token_ids.iter().try_fold(0, |bytes, &id| {
                decoder.step(id).map(|text| bytes + text.len())
            });
            match stepped {
                Ok(bytes) => settled = bytes,
                Err(_) => incremental = None,
            }
        }
        let sequence = Self {
            incremental,
            eager_stop_matching: false,
            prefix_mismatches: 0,
            tokenizer,
            token_ids,
            total_tokens: len,
            prefix_index: len,
            cached_prefix: String::new(),
            held: String::new(),
            open: Vec::new(),
            pending: 0,
            skip_special_tokens,
        };
        (sequence, settled)
    }

    /// A sequence behind the prompt context of a [`crate::DecodeStream`]:
    /// the context's decode is text already sent, whatever it ends in, so
    /// the first token streams what the decode gains behind it. A sequence
    /// of [`Self::with_tokens`] holds the bytes of a character its seed
    /// leaves open as text still to come, and starts behind a seed of whole
    /// byte-token characters as at the start of a text; a stream does
    /// neither: its first token keeps the leading space it has behind the
    /// prompt, and a prompt byte reaches its text only in a character the
    /// prompt leaves open and the stream's own tokens complete.
    pub(crate) fn behind_context(
        tokenizer: Arc<dyn TokenizerTrait>,
        context: Vec<TokenIdType>,
        skip_special_tokens: bool,
    ) -> Self {
        let (mut sequence, settled) = Self::seeded(tokenizer, context, skip_special_tokens);
        // A context that renders nothing (or does not decode) leaves the
        // prefix empty: the first token is then the start of the text.
        let Ok(sent) = sequence
            .tokenizer
            .decode(&sequence.token_ids, skip_special_tokens)
        else {
            return sequence;
        };
        match sequence.incremental.take() {
            None => sequence.lay_prefix(sent),
            // The backend's own decoder stands behind the context; the text
            // of what it still keeps back of the context is sent as well.
            Some(decoder) => {
                let kept = sent.get(settled..).filter(|kept| !kept.is_empty());
                let decoder: Box<dyn IncrementalDecoder> = match kept {
                    Some(kept) => Box::new(BehindContext {
                        decoder,
                        sent: kept.to_owned(),
                    }),
                    None => decoder,
                };
                sequence.incremental = Some(decoder);
            }
        }
        sequence
    }

    /// The context's text `sent` behind the window step. Where the context
    /// ends in ids that render one replacement character each (bytes that
    /// stand in no character yet), those ids stand pending behind the text
    /// ahead of them, as the step's own tokens leave an open character: an
    /// id that completes it streams the character, and bytes that cannot
    /// become valid are lost where the step finds them lost behind its own
    /// tokens. Their replacement characters are text sent ([`Self::held`]).
    /// Whole byte-token characters at the head of such ids leave the window:
    /// a run of byte tokens decodes as one, so they would be sent again
    /// with the character a later byte completes behind them. Every other
    /// context is the prefix of the step as it stands.
    fn lay_prefix(&mut self, sent: String) {
        let Some((start, open, held, ahead)) = self.pending_run(&sent) else {
            self.cached_prefix = sent;
            return;
        };
        self.held = "\u{FFFD}".repeat(held);
        self.open = self.token_ids[open..].to_vec();
        self.pending = self.open.len();
        self.token_ids.drain(start..open);
        self.prefix_index = start;
        self.cached_prefix = ahead;
    }

    /// The ids at the end of the window that render one replacement
    /// character each in its text `sent`: where they start, where the open
    /// ones start behind the whole characters at their head, and the text
    /// ahead of them. `None` where the window ends in no such id, or where
    /// its text is not that text and one replacement character an id. An id
    /// that renders nothing (a special token the stream skips) counts for no
    /// character: the third number is how many of the open ids render. The
    /// walk decodes the window from every start: it is the context of a
    /// stream, a few ids ([`Self::behind_context`]).
    fn pending_run(&self, sent: &str) -> Option<(usize, usize, usize, String)> {
        if !sent.ends_with('\u{FFFD}') {
            return None;
        }
        let ids = &self.token_ids;
        let decode =
            |ids: &[TokenIdType]| self.tokenizer.decode(ids, self.skip_special_tokens).ok();
        let renders: Vec<bool> = ids
            .iter()
            .map(|&id| decode(&[id]).is_some_and(|text| !text.is_empty()))
            .collect();
        let rendering = |from: usize, to: usize| renders[from..to].iter().filter(|&&id| id).count();
        let (start, ahead) = (0..ids.len()).find_map(|start| {
            let run = decode(&ids[start..])?;
            if !replacement_run(&run, rendering(start, ids.len())) {
                return None;
            }
            let ahead = match start {
                0 => String::new(),
                _ => decode(&ids[..start])?,
            };
            (sent.strip_prefix(ahead.as_str()) == Some(run.as_str())).then_some((start, ahead))
        })?;
        let open = (start + 1..ids.len())
            .rev()
            .find(|&open| {
                decode(&ids[start..open])
                    .is_some_and(|whole| !replacement_run(&whole, rendering(start, open)))
            })
            .unwrap_or(start);
        Some((start, open, rendering(open, ids.len()), ahead))
    }

    /// Keeps `token_id` with the pending ids while fewer than [`OPEN_IDS`]
    /// ids that render text stand behind them.
    fn note_open(&mut self, token_id: TokenIdType) {
        if self.open.len() < self.pending + OPEN_IDS
            && self
                .tokenizer
                .decode(&[token_id], self.skip_special_tokens)
                .is_ok_and(|text| !text.is_empty())
        {
            self.open.push(token_id);
        }
    }

    /// Takes [`Self::held`] off `text[from..]`, the first text released
    /// behind the pending ids, where those ids are lost. Where they completed
    /// a character, a literal replacement character among them, the text
    /// holds that character whole and nothing is taken off.
    fn take_held(&mut self, text: &mut String, from: usize) {
        let open = std::mem::take(&mut self.open);
        if text[from..].starts_with('\u{FFFD}') && self.completed(&open) {
            self.held.clear();
            self.open.clear();
            self.pending = 0;
            return;
        }
        take_off(&mut self.held, text, from);
    }

    /// Whether the pending ids at the head of `open` completed a character
    /// with the ids behind them: the text of all of them is shorter than the
    /// replacement characters of the pending ids and the text of the ids
    /// behind them apart. Lost ids keep one replacement character each.
    fn completed(&self, open: &[TokenIdType]) -> bool {
        let decode =
            |ids: &[TokenIdType]| self.tokenizer.decode(ids, self.skip_special_tokens).ok();
        let Some((joint, behind)) = decode(open).zip(open.get(self.pending..).and_then(decode))
        else {
            return false;
        };
        joint.chars().count() < self.held.chars().count() + behind.chars().count()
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
        self.held.clear();
        self.open.clear();
        self.pending = 0;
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
        if !self.held.is_empty() {
            self.note_open(token_id);
        }
        let mut text = self.step_generic(token_id)?.into_text();
        if !self.held.is_empty() && !text.is_empty() {
            self.take_held(&mut text, 0);
        }
        Ok(text)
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
        if !self.held.is_empty() {
            self.note_open(token_id);
        }
        let from = out.len();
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
        if !self.held.is_empty() && step.appended {
            self.take_held(out, from);
            return Ok(out.len() > from);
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
        let mut text = step.into_text();
        if !self.held.is_empty() {
            self.take_held(&mut text, 0);
        }
        Ok(text)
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

/// The backend's decoder behind a stream's context that leaves it text to
/// keep back (the bytes of an open character, a replacement character that
/// waits for text): the context's decode rendered that text, so it is sent
/// and comes off the first text the decoder makes final, as far as the two
/// agree: where the stream's own tokens complete the open character, or the
/// end drops its bytes, the sent text ends in a replacement character that
/// text does not hold.
struct BehindContext {
    decoder: Box<dyn IncrementalDecoder>,
    /// The sent text the decoder still keeps back; empty once it left.
    sent: String,
}

/// Takes `sent`, text of a stream's context sent already, off `text[from..]`,
/// the first text released behind it, as far as the two agree by characters,
/// and leaves `sent` empty.
fn take_off(sent: &mut String, text: &mut String, from: usize) {
    let sent = std::mem::take(sent);
    let agreed: usize = text[from..]
        .chars()
        .zip(sent.chars())
        .take_while(|(new, old)| new == old)
        .map(|(new, _)| new.len_utf8())
        .sum();
    text.drain(from..from + agreed);
}

impl IncrementalDecoder for BehindContext {
    fn step(&mut self, token_id: TokenIdType) -> Result<String> {
        let mut text = self.decoder.step(token_id)?;
        if !self.sent.is_empty() && !text.is_empty() {
            take_off(&mut self.sent, &mut text, 0);
        }
        Ok(text)
    }

    fn finish_into(&mut self, out: &mut String) -> Result<bool> {
        let from = out.len();
        self.decoder.finish_into(out)?;
        take_off(&mut self.sent, out, from);
        Ok(out.len() > from)
    }

    fn reset(&mut self) {
        self.sent.clear();
        self.decoder.reset();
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
