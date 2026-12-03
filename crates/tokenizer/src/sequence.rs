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
    /// What a stream behind a context keeps of that context
    /// ([`Self::behind_context`]); a plain sequence carries none and steps
    /// behind one test of this field.
    behind: Option<Box<Behind>>,
}

/// The state of a [`Sequence`] behind the context of a stream, where the
/// text of that context ends in a replacement character or leaves ids
/// pending.
#[derive(Default)]
struct Behind {
    /// The replacement characters the context of a stream rendered for the
    /// ids its window keeps pending ([`Sequence::behind_context`]): text sent
    /// already, taken off the first text the steps or the end release.
    held: String,
    /// The ids [`Behind::held`] stands for and the first ids stepped behind
    /// them that render text, [`OPEN_IDS`] at most: they tell a character
    /// those ids completed from a replacement character sent already.
    open: Vec<TokenIdType>,
    /// How many ids of [`Self::open`] the context left pending.
    pending: usize,
    /// The ids stepped behind a context whose text ends in a replacement
    /// character, until the stream sends text: a stream that ends before it
    /// sent any reads them alone ([`Sequence::finish`]).
    own: Option<Vec<TokenIdType>>,
    /// The text of those ids while it ends in a replacement character: kept
    /// back until text follows that ends otherwise ([`keep_back`]).
    waiting: String,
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

/// Whether `id` renders text in a window of `tokenizer`: a special token
/// the stream skips and an id the vocabulary lacks render none, every
/// other id does. An id that renders nothing alone may still render in a
/// run, as a space byte does that a strip of the first space takes off a
/// text of its own; whether the stream skips it is read from the special
/// tokens, since a step of the decoder may take away the text of a special
/// token that is not skipped as well.
fn renders_in_window(
    tokenizer: &dyn TokenizerTrait,
    id: TokenIdType,
    skip_special_tokens: bool,
) -> bool {
    match tokenizer.decode(&[id], skip_special_tokens) {
        Ok(text) if !text.is_empty() => true,
        Ok(_) => tokenizer.id_to_token(id).is_some_and(|token| {
            let special = tokenizer.get_special_tokens();
            let named = [
                &special.bos_token,
                &special.eos_token,
                &special.unk_token,
                &special.sep_token,
                &special.pad_token,
                &special.cls_token,
                &special.mask_token,
            ];
            !skip_special_tokens
                || !named
                    .into_iter()
                    .flatten()
                    .chain(&special.additional_special_tokens)
                    .any(|name| *name == token)
        }),
        Err(_) => false,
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
            behind: None,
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
            behind: None,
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
            None => {
                if sent.ends_with('\u{FFFD}') {
                    sequence.behind = Some(Box::new(Behind {
                        own: Some(Vec::new()),
                        ..Behind::default()
                    }));
                }
                sequence.lay_prefix(sent);
            }
            // The backend's own decoder stands behind the context; the text
            // of what it still keeps back of the context is sent as well.
            Some(decoder) => {
                let kept = sent.get(settled..).filter(|kept| !kept.is_empty());
                let decoder: Box<dyn IncrementalDecoder> = match kept {
                    Some(kept) => Box::new(BehindContext {
                        decoder,
                        sent: kept.to_owned(),
                        own: Some(Vec::new()),
                        waiting: String::new(),
                        tokenizer: Arc::clone(&sequence.tokenizer),
                        skip_special_tokens,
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
    /// tokens. Their replacement characters are text sent ([`Behind::held`]).
    /// Whole byte-token characters at the head of such ids leave the window:
    /// a run of byte tokens decodes as one, so they would be sent again
    /// with the character a later byte completes behind them. Every other
    /// context is the prefix of the step as it stands.
    fn lay_prefix(&mut self, sent: String) {
        let Some((start, open, held, ahead)) = self.pending_run(&sent) else {
            self.cached_prefix = sent;
            return;
        };
        let behind = self.behind.get_or_insert_default();
        behind.held = "\u{FFFD}".repeat(held);
        behind.open = self.token_ids[open..].to_vec();
        behind.pending = behind.open.len();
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
        let (tokenizer, skip) = (self.tokenizer.as_ref(), self.skip_special_tokens);
        let renders: Vec<bool> = ids
            .iter()
            .map(|&id| renders_in_window(tokenizer, id, skip))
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
        let Some(behind) = self.behind.as_deref_mut() else {
            return;
        };
        if behind.open.len() < behind.pending + OPEN_IDS
            && renders_in_window(self.tokenizer.as_ref(), token_id, self.skip_special_tokens)
        {
            behind.open.push(token_id);
        }
    }

    /// Takes [`Behind::held`] off `text[from..]`, the first text released
    /// behind the pending ids, as far as the two agree: the replacement
    /// characters of pending ids that are lost. A literal replacement
    /// character the pending ids completed with the ids behind them
    /// ([`Self::completed_literal`]) is new text: only the characters of the
    /// pending ids ahead of it come off.
    fn take_held(&mut self, text: &mut String, from: usize) {
        let Some(behind) = self.behind.as_deref_mut() else {
            return;
        };
        let open = std::mem::take(&mut behind.open);
        let pending = std::mem::take(&mut behind.pending);
        let marks = text[from..]
            .chars()
            .take_while(|&character| character == '\u{FFFD}')
            .count();
        let ahead = self.completed_literal(&open, pending, marks, &text[from..]);
        let Some(behind) = self.behind.as_deref_mut() else {
            return;
        };
        if let Some(ahead) = ahead {
            behind.held.truncate(ahead * '\u{FFFD}'.len_utf8());
        }
        take_off(&mut behind.held, text, from);
    }

    /// How many replacement characters the pending ids at the head of `open`
    /// rendered ahead of a literal replacement character that the last of
    /// them completed with the ids behind them; `None` where they completed
    /// none. The ids of such a character render it alone, and without their
    /// last id one replacement character each, two ids at least: a decoder
    /// that renders a cut sequence an id at a time cannot render ids that
    /// are cut or lost as one character. The first of them renders a
    /// character: an id that renders nothing ahead of them (a special token
    /// the stream skips) is no id of the literal. The text itself must hold it: it
    /// begins with `marks` replacement characters, fewer than those ids
    /// render where the bytes behind them left their run no text. Where
    /// `text` begins with more, replacement characters of the stream may
    /// follow the literal, and its first id decides ([`Self::lost_first`]).
    /// A decoder that renders a cut sequence as one replacement character
    /// gives no such sign, and its text reads as the characters of the
    /// pending ids.
    fn completed_literal(
        &self,
        open: &[TokenIdType],
        pending: usize,
        marks: usize,
        text: &str,
    ) -> Option<usize> {
        let decode =
            |ids: &[TokenIdType]| self.tokenizer.decode(ids, self.skip_special_tokens).ok();
        let renders = |id: &TokenIdType| {
            renders_in_window(self.tokenizer.as_ref(), *id, self.skip_special_tokens)
        };
        let pending = pending.min(open.len());
        if marks == 0 {
            return None;
        }
        let heads = (0..pending).filter(|&head| renders(&open[head]));
        heads.into_iter().find_map(|head| {
            (pending + 1..=open.len()).find_map(|end| {
                let (cut, _) = open[head..end].split_at(end - head - 1);
                let rendering = cut.iter().filter(|id| renders(id)).count();
                let literal = decode(&open[head..end])? == "\u{FFFD}"
                    && rendering >= 2
                    && replacement_run(&decode(cut)?, rendering);
                literal
                    .then(|| decode(&open[..head]))
                    .flatten()
                    .map(|ahead| ahead.chars().count())
                    .filter(|&ahead| {
                        marks <= ahead + rendering
                            || !self.lost_first(open, pending, head, ahead, text)
                    })
            })
        })
    }

    /// Whether the id at `head` of `open` is lost in `text`, the first text
    /// released behind the pending ids, which begins with `ahead` replacement
    /// characters of the pending ids ahead of that id and with one more: a
    /// lost id renders a replacement character of its own, so the ids behind
    /// it (the pending ones, then every id of the stream: [`Behind::own`])
    /// render the same text less that character. Behind the first id of a
    /// character the text holds they render more of them. One decode of the
    /// ids of the stream, at its first release alone; where they are not
    /// kept, or do not decode, the id reads as lost.
    fn lost_first(
        &self,
        open: &[TokenIdType],
        pending: usize,
        head: usize,
        ahead: usize,
        text: &str,
    ) -> bool {
        let behind = self.behind.as_deref();
        let Some(own) = behind.and_then(|behind| behind.own.as_deref()) else {
            return true;
        };
        let rest = [&open[head + 1..pending], own].concat();
        let Ok(rest) = self.tokenizer.decode(&rest, self.skip_special_tokens) else {
            return true;
        };
        text.get((ahead + 1) * '\u{FFFD}'.len_utf8()..) == Some(rest.as_str())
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
        self.behind = None;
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
        if self.behind.is_some() {
            return self.append_token_behind(token_id);
        }
        Ok(self.step_generic(token_id)?.into_text())
    }

    /// Whether replacement characters of the context still stand as text
    /// sent ([`Behind::held`]).
    fn holds(&self) -> bool {
        self.behind
            .as_deref()
            .is_some_and(|behind| !behind.held.is_empty())
    }

    /// The ids a stream stepped while it sent no text yet, where its end
    /// would read them alone ([`Behind::own`]).
    fn own(&mut self) -> Option<&mut Vec<TokenIdType>> {
        self.behind
            .as_deref_mut()
            .and_then(|behind| behind.own.as_mut())
    }

    /// [`Self::append_token`] behind a context that left state
    /// ([`Self::behind`]): the generic step, with the text of the context
    /// taken off and replacement characters kept back.
    #[inline(never)]
    fn append_token_behind(&mut self, token_id: TokenIdType) -> Result<String> {
        if let Some(own) = self.own() {
            own.push(token_id);
        }
        if self.holds() {
            self.note_open(token_id);
        }
        let mut text = self.step_generic(token_id)?.into_text();
        if !text.is_empty() && self.holds() {
            self.take_held(&mut text, 0);
        }
        if let Some(behind) = self.behind.as_deref_mut() {
            if behind.own.is_some() {
                keep_back(&mut behind.own, &mut behind.waiting, &mut text, 0);
            }
        }
        Ok(text)
    }

    /// [`Self::append_token_into`] behind a context that left state
    /// ([`Self::behind`]).
    #[inline(never)]
    fn append_token_into_behind(
        &mut self,
        token_id: TokenIdType,
        out: &mut String,
    ) -> Result<bool> {
        if let Some(own) = self.own() {
            own.push(token_id);
        }
        if self.holds() {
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
        if step.appended && self.holds() {
            self.take_held(out, from);
        }
        if let Some(behind) = self.behind.as_deref_mut() {
            if behind.own.is_some() {
                return Ok(keep_back(&mut behind.own, &mut behind.waiting, out, from));
            }
        }
        Ok(out.len() > from)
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
        if self.behind.is_some() {
            return self.append_token_into_behind(token_id, out);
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
        let mut text = step.into_text();
        if let Some(mut own) = self.own().map(std::mem::take) {
            // Nothing left the stream behind its context: the end reads the
            // stream's own ids alone, as a stream read its end before it
            // read the context's open bytes.
            self.behind = None;
            let (mut prefix, mut index) = (String::new(), 0);
            text = self
                .tokenizer
                .finish_decode(&mut own, &mut prefix, &mut index, self.skip_special_tokens)?
                .into_text();
        }
        if self.holds() {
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
    /// incremental decoder (see [`append_token`](Self::append_token)). The
    /// window may leave out a special token the stream skips.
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
    /// The ids stepped until the stream sends text: a stream that ends
    /// before it sent any reads them alone.
    own: Option<Vec<TokenIdType>>,
    /// The text of those ids while it ends in a replacement character.
    waiting: String,
    tokenizer: Arc<dyn TokenizerTrait>,
    skip_special_tokens: bool,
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

/// The first text of a stream whose end would read its `own` ids alone,
/// called while `own` stands: `text[from..]` is kept back in `waiting`
/// while it ends in a replacement character, so such a stream that ends
/// there has sent nothing its end reads otherwise. The first text that ends
/// in anything else leaves behind the text kept back, and `own` is dropped.
/// Says whether text stands behind `from`.
fn keep_back(
    own: &mut Option<Vec<TokenIdType>>,
    waiting: &mut String,
    text: &mut String,
    from: usize,
) -> bool {
    if text.len() == from {
        return false;
    }
    if text.ends_with('\u{FFFD}') {
        waiting.push_str(&text[from..]);
        text.truncate(from);
        return false;
    }
    text.insert_str(from, waiting);
    waiting.clear();
    *own = None;
    true
}

impl IncrementalDecoder for BehindContext {
    fn step(&mut self, token_id: TokenIdType) -> Result<String> {
        if let Some(own) = self.own.as_mut() {
            own.push(token_id);
        }
        let mut text = self.decoder.step(token_id)?;
        if !self.sent.is_empty() && !text.is_empty() {
            take_off(&mut self.sent, &mut text, 0);
        }
        if self.own.is_some() {
            keep_back(&mut self.own, &mut self.waiting, &mut text, 0);
        }
        Ok(text)
    }

    fn finish_into(&mut self, out: &mut String) -> Result<bool> {
        let from = out.len();
        if let Some(mut own) = self.own.take() {
            // Nothing left the stream behind its context: the end reads the
            // stream's own ids alone, as a stream read its end before it
            // read the context's open bytes.
            self.sent.clear();
            self.waiting.clear();
            self.decoder.reset();
            let (mut prefix, mut index) = (String::new(), 0);
            let step = self.tokenizer.finish_decode(
                &mut own,
                &mut prefix,
                &mut index,
                self.skip_special_tokens,
            )?;
            out.push_str(&step.into_text());
            return Ok(out.len() > from);
        }
        self.decoder.finish_into(out)?;
        take_off(&mut self.sent, out, from);
        Ok(out.len() > from)
    }

    fn reset(&mut self) {
        self.sent.clear();
        self.own = None;
        self.waiting.clear();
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

    /// Renders every id as it comes: 0 a replacement character, any other
    /// id a letter.
    struct Eager;

    impl IncrementalDecoder for Eager {
        fn step(&mut self, token_id: TokenIdType) -> Result<String> {
            Ok(if token_id == 0 { "\u{FFFD}" } else { "a" }.to_owned())
        }

        fn reset(&mut self) {}
    }

    /// A decoder of the backend that sends a replacement character at once
    /// still sends none behind a context it keeps text of, until text that
    /// is none follows: the replacement characters leave with that text.
    #[test]
    fn behind_context_keeps_back_replacement_characters_of_its_decoder() {
        let mut stream = super::BehindContext {
            decoder: Box::new(Eager),
            sent: "\u{FFFD}".to_owned(),
            own: Some(Vec::new()),
            waiting: String::new(),
            tokenizer: Arc::new(MockTokenizer::new()),
            skip_special_tokens: false,
        };
        // The first replacement character is the one the context sent.
        assert_eq!(stream.step(0).unwrap(), "");
        assert_eq!(stream.step(0).unwrap(), "");
        assert_eq!(stream.step(0).unwrap(), "");
        assert_eq!(stream.own.as_deref(), Some(&[0, 0, 0][..]));
        assert_eq!(stream.step(1).unwrap(), "\u{FFFD}\u{FFFD}a");
        assert_eq!(stream.own, None);
        assert_eq!(stream.step(0).unwrap(), "\u{FFFD}");
    }
}
