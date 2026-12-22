use std::{collections::HashSet, ops::Range, sync::Arc};

use aho_corasick::{AhoCorasick, AhoCorasickKind, Input};
use anyhow::Result;

use crate::{
    sequence::Sequence,
    traits::{self, TokenIdType},
};

#[derive(Debug, Clone, PartialEq)]
pub enum SequenceDecoderOutput {
    Text(String),
    Held,
    Stopped,
    StoppedWithText(String),
}

/// What [`StopSequenceDecoder::process_token_into`] did with a token: the cases of
/// [`SequenceDecoderOutput`] without the text, which went to the caller's buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceDecoderStep {
    Text,
    /// Nothing was appended: the token's text is held as a possible stop
    /// sequence, or completes no character yet.
    Held,
    Stopped,
    /// A stop matched, with text appended: what came before a hidden stop,
    /// or a visible stop with its text.
    StoppedWithText,
}

impl SequenceDecoderStep {
    fn from_output(stopped: bool, appended: bool) -> Self {
        match (stopped, appended) {
            (false, false) => Self::Held,
            (false, true) => Self::Text,
            (true, false) => Self::Stopped,
            (true, true) => Self::StoppedWithText,
        }
    }

    /// Whether a stop matched on this token.
    pub fn stopped(self) -> bool {
        matches!(self, Self::Stopped | Self::StoppedWithText)
    }

    fn with_text(self, text: String) -> SequenceDecoderOutput {
        match self {
            Self::Text => SequenceDecoderOutput::Text(text),
            Self::Held => SequenceDecoderOutput::Held,
            Self::Stopped => SequenceDecoderOutput::Stopped,
            Self::StoppedWithText => SequenceDecoderOutput::StoppedWithText(text),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StopSequenceConfig {
    pub stop_tokens: HashSet<TokenIdType>,
    pub stop_sequences: Vec<String>,
    pub visible_stop_tokens: HashSet<TokenIdType>,
    pub visible_stop_sequences: Vec<String>,
}

impl StopSequenceConfig {
    pub fn with_stop_token(mut self, token_id: TokenIdType) -> Self {
        self.stop_tokens.insert(token_id);
        self
    }

    pub fn with_stop_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.stop_sequences.push(sequence.into());
        self
    }

    pub fn with_visible_stop_token(mut self, token_id: TokenIdType) -> Self {
        self.visible_stop_tokens.insert(token_id);
        self
    }

    pub fn with_visible_stop_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.visible_stop_sequences.push(sequence.into());
        self
    }
}

/// Built once per request and copied into each choice's decoder; a copy allocates nothing.
#[derive(Clone, Debug)]
pub struct StopRules {
    /// Patterns before this index are hidden stops; from it on, visible.
    visible_boundary_idx: usize,
    /// `None` without string stops. Behind one `Arc`: held inline, the first-bytes bitmap
    /// took the gateway's per-request context (it holds a decoder) one allocator class up.
    matcher: Option<Arc<Matcher>>,
    hidden_stop_ids: StopIds,
    visible_stop_ids: StopIds,
}

#[derive(Debug)]
struct Matcher {
    patterns: Vec<String>,
    automaton: AhoCorasick,
    /// The bytes a stop sequence begins with, one bit a byte value: text with
    /// none of them neither holds a stop sequence nor begins one.
    starts: [u64; 4],
}

impl StopRules {
    /// The rules of `config`: the automaton over its non-empty stop sequences, hidden first, and
    /// its stop token ids sorted.
    pub fn new(config: StopSequenceConfig) -> Self {
        let StopSequenceConfig {
            stop_tokens,
            stop_sequences,
            visible_stop_tokens,
            visible_stop_sequences,
        } = config;
        let mut patterns = stop_sequences;
        patterns.retain(|s| !s.is_empty());
        let visible_boundary_idx = patterns.len();
        patterns.extend(visible_stop_sequences.into_iter().filter(|s| !s.is_empty()));

        let aho_corasick = if patterns.is_empty() {
            None
        } else {
            Some(stop_automaton(&patterns))
        };

        let mut starts = [0; 4];
        for first in patterns.iter().filter_map(|pattern| pattern.bytes().next()) {
            starts[usize::from(first >> 6)] |= 1 << (first & 63);
        }

        let matcher = aho_corasick.map(|automaton| {
            Arc::new(Matcher {
                patterns,
                automaton,
                starts,
            })
        });

        Self {
            visible_boundary_idx,
            matcher,
            hidden_stop_ids: StopIds::new(&stop_tokens),
            visible_stop_ids: StopIds::new(&visible_stop_tokens),
        }
    }
}

const CHOSEN_KIND_STOP_BYTES: usize = 256;

/// Past [`CHOSEN_KIND_STOP_BYTES`] a contiguous NFA; if a build runs out of state ids, the
/// noncontiguous NFA. Every kind finds the same matches.
#[expect(
    clippy::expect_used,
    reason = "the noncontiguous NFA of pre-filtered non-empty patterns fails only where AhoCorasick::new fails"
)]
fn stop_automaton(patterns: &[String]) -> AhoCorasick {
    let stop_bytes: usize = patterns.iter().map(String::len).sum();
    let kind = (stop_bytes > CHOSEN_KIND_STOP_BYTES).then_some(AhoCorasickKind::ContiguousNFA);
    AhoCorasick::builder()
        .kind(kind)
        .build(patterns)
        .or_else(|_| {
            AhoCorasick::builder()
                .kind(Some(AhoCorasickKind::NoncontiguousNFA))
                .build(patterns)
        })
        .expect("Failed to build Aho-Corasick automaton")
}

pub struct StopSequenceDecoder {
    sequence: Sequence,
    rules: StopRules,
    jail_buffer: String,
    stopped: bool,
    /// Set only for string-sequence matches; token-level stops leave this `None`.
    matched_stop: Option<String>,
    /// Bytes decoded before string-stop buffering or filtering. Origins observed
    /// here remain valid when the jail releases their bytes on a later token.
    decoded_bytes: usize,
    pending_stop_marks: Vec<(usize, usize)>,
    resolved_stop_ranges: Vec<Range<usize>>,
    rest: Option<Box<Rest>>,
}

/// Follows the surrounding syntax so a literal delimiter, for example in
/// a tool argument, does not change where string stops apply.
pub trait StopContext: Send + Sync {
    /// Read through one possible boundary. Return the state after a transition
    /// (inside or outside), or `None` if the parser stayed in the same region.
    fn advance(&mut self, text: &str) -> Result<Option<bool>>;
    /// Restore the prompt's state.
    fn reset(&mut self);
}

struct Rest {
    open: Arc<str>,
    close: Arc<str>,
    starts_inside: bool,
    inside: bool,
    context: Option<Box<dyn StopContext>>,
    pending: String,
    // Pending text counts at the token whose step released it, where vLLM's
    // detokenizer counts it for min_tokens.
    token_ends: Vec<(usize, usize)>,
    matched_at: Option<usize>,
    min_tokens: usize,
    bytes_before_min: usize,
}

fn partial_marker(text: &str, marker: &str) -> usize {
    let longest = text.len().min(marker.len() - 1);
    (1..=longest)
        .rev()
        .find(|&len| text.as_bytes().ends_with(&marker.as_bytes()[..len]))
        .unwrap_or(0)
}

impl StopSequenceDecoder {
    pub fn new(
        tokenizer: Arc<dyn traits::Tokenizer>,
        config: StopSequenceConfig,
        skip_special_tokens: bool,
    ) -> Self {
        Self::with_rules(tokenizer, StopRules::new(config), skip_special_tokens)
    }

    /// A decoder over `rules` built once per request: each choice has its own decode state and
    /// jail; the automaton and stop ids are copied, not rebuilt.
    pub fn with_rules(
        tokenizer: Arc<dyn traits::Tokenizer>,
        rules: StopRules,
        skip_special_tokens: bool,
    ) -> Self {
        Self::with_sequence(
            Sequence::new_with_options(tokenizer, skip_special_tokens),
            rules,
        )
    }

    /// Observe stops at their generated-token position on the engine side.
    /// Client text uses `new`, which buffers byte runs for exact batch parity.
    pub fn for_stop_matching(
        tokenizer: Arc<dyn traits::Tokenizer>,
        config: StopSequenceConfig,
        skip_special_tokens: bool,
    ) -> Self {
        Self::for_stop_matching_with_rules(tokenizer, StopRules::new(config), skip_special_tokens)
    }

    /// [`Self::for_stop_matching`] over `rules` built once per request; as in [`Self::with_rules`],
    /// the automaton and stop ids are copied, not rebuilt.
    pub fn for_stop_matching_with_rules(
        tokenizer: Arc<dyn traits::Tokenizer>,
        rules: StopRules,
        skip_special_tokens: bool,
    ) -> Self {
        Self::with_sequence(
            Sequence::for_stop_matching(tokenizer, skip_special_tokens),
            rules,
        )
    }

    /// Whether this decoder omits special tokens from text.
    pub fn skip_special_tokens(&self) -> bool {
        self.sequence.skip_special_tokens()
    }

    /// The id of the vocabulary token `text`, or `None` when there is none; the decoder's state
    /// does not change.
    pub fn token_to_id(&self, text: &str) -> Option<TokenIdType> {
        self.sequence.token_to_id(text)
    }

    /// How many decode steps of this stream found the decoder had rewritten
    /// text already emitted and streamed a best-effort remainder instead.
    pub fn prefix_mismatches(&self) -> u32 {
        self.sequence.prefix_mismatches()
    }

    /// Tokens the incremental decoder currently holds in its window (the emitted prefix's tokens
    /// and the pending ones); a test of its bound.
    #[doc(hidden)]
    pub fn sequence_window_len(&self) -> usize {
        self.sequence.window_len()
    }

    #[cfg(test)]
    pub(crate) fn has_direct_stream(&self) -> bool {
        self.sequence.has_direct_stream()
    }

    fn with_sequence(sequence: Sequence, rules: StopRules) -> Self {
        StopSequenceDecoder {
            sequence,
            rules,
            jail_buffer: String::new(),
            stopped: false,
            matched_stop: None,
            decoded_bytes: 0,
            pending_stop_marks: Vec::new(),
            resolved_stop_ranges: Vec::new(),
            rest: None,
        }
    }

    /// Whether the request contains any nonempty string stops.
    pub fn has_string_stops(&self) -> bool {
        self.rules.matcher.is_some()
    }

    /// Decoded UTF-8 bytes observed so far, including bytes held for stop matching.
    pub fn decoded_bytes(&self) -> usize {
        self.decoded_bytes
    }

    /// Drains any stop-token byte ranges settled during recent `process_token_into_tracking` or
    /// `finish_into` calls, in `decoded_bytes` coordinates.
    pub fn drain_resolved_stop_ranges(&mut self) -> std::vec::Drain<'_, Range<usize>> {
        self.resolved_stop_ranges.drain(..)
    }

    /// Whether `token_id` is one of the request's stop token IDs, hidden or visible.
    pub fn stops_on_id(&self, token_id: TokenIdType) -> bool {
        self.rules.hidden_stop_ids.contains(token_id)
            || self.rules.visible_stop_ids.contains(token_id)
    }

    /// The nonempty string stops if every marker ID decodes exactly and filtering
    /// hides no part of a stop except one already enforced by ID.
    pub fn preserved_string_stops(&self, markers: &[&str]) -> Option<&[String]> {
        let patterns = self.rules.matcher.as_ref()?.patterns.as_slice();
        match self
            .sequence
            .preserves_strings(patterns, markers, |id| self.stops_on_id(id))
        {
            Ok(true) => Some(patterns),
            Ok(false) => None,
            Err(_) => {
                tracing::warn!(
                    "Could not verify stop strings and markers. String stops remain active during reasoning."
                );
                None
            }
        }
    }

    /// Set this before decoding; stop IDs always apply. A string stop counts only where the token
    /// whose step released its last character comes after the first `min_tokens`.
    pub fn rest_string_stops_in(
        &mut self,
        open: Arc<str>,
        close: Arc<str>,
        inside: bool,
        min_tokens: u32,
        context: Option<Box<dyn StopContext>>,
    ) {
        if self.has_string_stops() && !open.is_empty() && !close.is_empty() {
            self.rest = Some(Box::new(Rest {
                open,
                close,
                starts_inside: inside,
                inside,
                context,
                pending: String::new(),
                token_ends: Vec::new(),
                matched_at: None,
                min_tokens: min_tokens as usize,
                bytes_before_min: 0,
            }));
        }
    }

    /// Whether string stops rest between markers ([`Self::rest_string_stops_in`]).
    pub fn rests_string_stops(&self) -> bool {
        self.rest.is_some()
    }

    /// Generated tokens consumed, including a stop ID that bypassed decoding.
    pub fn tokens_read(&self) -> usize {
        self.sequence.len() + usize::from(self.stopped && self.matched_stop.is_none())
    }

    /// Includes the token that ended a stop; a later token may be needed to rule out an opener.
    pub fn tokens_resolved(&self) -> usize {
        self.rest
            .as_ref()
            .and_then(|rest| {
                rest.matched_at
                    .or_else(|| rest.token_ends.first().map(|&(_, token)| token))
            })
            .unwrap_or_else(|| self.tokens_read())
    }

    /// Only a *proper* stop prefix is held; a match ignored under `min_tokens` can still start a
    /// longer one.
    fn pending_match_len(&self) -> usize {
        let buf = self.jail_buffer.as_bytes();
        let Some(&last) = buf.last() else {
            return 0;
        };

        let mut longest = 0;
        for pattern in self
            .rules
            .matcher
            .iter()
            .flat_map(|matcher| matcher.patterns.iter())
        {
            let pat = pattern.as_bytes();
            let max_n = pat.len().saturating_sub(1).min(buf.len());
            for n in (longest + 1..=max_n).rev() {
                if pat[n - 1] != last {
                    continue;
                }
                // A prefix ending mid-character would split a multi-byte codepoint in the buffer.
                if pattern.is_char_boundary(n) && buf.ends_with(&pat[..n]) {
                    longest = n;
                    break;
                }
            }
        }
        longest
    }

    /// Process a single token: the text it releases, if any, as a string of its own.
    pub fn process_token(&mut self, token_id: TokenIdType) -> Result<SequenceDecoderOutput> {
        if !self.stopped
            && self.rules.matcher.is_none()
            && !self.rules.hidden_stop_ids.contains(token_id)
            && !self.rules.visible_stop_ids.contains(token_id)
        {
            let text = self.sequence.append_token(token_id)?;
            self.decoded_bytes += text.len();
            return Ok(if text.is_empty() {
                SequenceDecoderOutput::Held
            } else {
                SequenceDecoderOutput::Text(text)
            });
        }
        let mut text = String::new();
        Ok(self
            .process_token_into(token_id, &mut text)?
            .with_text(text))
    }

    /// When the call fails, `out` is as it was before the call.
    pub fn process_token_into(
        &mut self,
        token_id: TokenIdType,
        out: &mut String,
    ) -> Result<SequenceDecoderStep> {
        self.process_token_into_with_origin(token_id, out, None)
            .map(|(step, _)| step)
    }

    /// Processes `token_id` into `out`, returning `(step, prior_decoded_end)` where
    /// `prior_decoded_end` is the `decoded_bytes` boundary of bytes owned by earlier tokens.
    /// Settled stop ranges are queued for [`Self::drain_resolved_stop_ranges`].
    pub fn process_token_into_tracking(
        &mut self,
        token_id: TokenIdType,
        out: &mut String,
        is_stop: bool,
        atom: Option<&str>,
    ) -> Result<(SequenceDecoderStep, usize)> {
        if self.stopped {
            return Ok((SequenceDecoderStep::Stopped, self.decoded_bytes));
        }

        let hidden_stop = self.rules.hidden_stop_ids.contains(token_id);
        let visible_stop = self.rules.visible_stop_ids.contains(token_id);
        if hidden_stop || visible_stop {
            let stop_text = if visible_stop && !hidden_stop {
                Some(self.sequence.decode_token(token_id)?)
            } else {
                None
            };
            let before = out.len();
            let tail = self.finish_into(out)?;
            if tail.stopped() {
                return Ok((tail, self.decoded_bytes));
            }
            self.stopped = true;
            let prior_end = self.decoded_bytes;
            if let Some(stop_text) = stop_text {
                let origin = observe_atom(&mut self.decoded_bytes, &stop_text, atom);
                out.push_str(&stop_text);
                if is_stop {
                    self.resolved_stop_ranges
                        .push(origin.unwrap_or(prior_end..self.decoded_bytes));
                }
            } else if is_stop {
                self.resolved_stop_ranges.push(prior_end..prior_end);
            }
            let step = SequenceDecoderStep::from_output(true, out.len() != before || !hidden_stop);
            return Ok((step, prior_end));
        }

        let decoded_before = self.decoded_bytes;
        let mark_start = is_stop.then(|| self.sequence.pending_mark_pos());
        let mut resolved = Vec::new();

        if self.rules.matcher.is_none() {
            let before = out.len();
            let (appended, prior_in_step) = self.sequence.append_token_with_marks_into(
                token_id,
                &mut self.pending_stop_marks,
                &mut resolved,
                out,
            )?;
            let emitted = &out[before..];
            let origin = observe_atom(&mut self.decoded_bytes, emitted, atom);
            let prior_end = if emitted.is_empty() {
                self.record_empty_tracking(decoded_before, is_stop, mark_start, resolved);
                decoded_before
            } else {
                self.record_emitted_tracking(
                    decoded_before,
                    prior_in_step,
                    emitted.len(),
                    is_stop,
                    origin,
                    resolved,
                )
            };
            return Ok((SequenceDecoderStep::from_output(false, appended), prior_end));
        }

        if let Some(rest) = &mut self.rest {
            let before = rest.pending.len();
            let (appended, prior_in_step) = self.sequence.append_token_with_marks_into(
                token_id,
                &mut self.pending_stop_marks,
                &mut resolved,
                &mut rest.pending,
            )?;
            if !appended {
                self.record_empty_tracking(decoded_before, is_stop, mark_start, resolved);
                return Ok((SequenceDecoderStep::Held, decoded_before));
            }
            let emitted_len = rest.pending.len() - before;
            let origin = observe_atom(&mut self.decoded_bytes, &rest.pending[before..], atom);
            let prior_end = self.record_emitted_tracking(
                decoded_before,
                prior_in_step,
                emitted_len,
                is_stop,
                origin,
                resolved,
            );
            return Ok((self.release_scoped(out, false, before)?, prior_end));
        }

        let held = !self.jail_buffer.is_empty();
        let buffer = if held {
            &mut self.jail_buffer
        } else {
            &mut *out
        };
        let before = buffer.len();
        let (_, prior_in_step) = self.sequence.append_token_with_marks_into(
            token_id,
            &mut self.pending_stop_marks,
            &mut resolved,
            buffer,
        )?;
        let emitted_len = buffer.len() - before;
        let origin = observe_atom(&mut self.decoded_bytes, &buffer[before..], atom);
        let prior_end = if emitted_len > 0 {
            self.record_emitted_tracking(
                decoded_before,
                prior_in_step,
                emitted_len,
                is_stop,
                origin,
                resolved,
            )
        } else {
            self.record_empty_tracking(decoded_before, is_stop, mark_start, resolved);
            decoded_before
        };
        Ok((self.finish_jail_step(out, held, before)?, prior_end))
    }

    fn finish_jail_step(
        &mut self,
        out: &mut String,
        held: bool,
        before: usize,
    ) -> Result<SequenceDecoderStep> {
        if !held {
            let text = &out.as_bytes()[before..];
            let (patterns, bitmap) = match &self.rules.matcher {
                Some(matcher) => (matcher.patterns.as_slice(), &matcher.starts),
                None => (&[][..], &[0; 4]),
            };
            let starts = |byte: &u8| (bitmap[usize::from(byte >> 6)] >> (byte & 63)) & 1 == 1;
            let may_stop = text.iter().position(starts).is_some_and(|first| {
                (first..text.len()).any(|at| {
                    starts(&text[at])
                        && patterns.iter().any(|pattern| {
                            text[at..]
                                .iter()
                                .zip(pattern.as_bytes())
                                .all(|(a, b)| a == b)
                        })
                })
            });
            if !may_stop {
                return Ok(SequenceDecoderStep::from_output(false, !text.is_empty()));
            }
            self.jail_buffer.push_str(&out[before..]);
            out.truncate(before);
        }
        self.release_scoped(out, false, 0)
    }

    fn record_emitted_tracking(
        &mut self,
        decoded_before: usize,
        prior_in_step: usize,
        emitted_len: usize,
        is_stop: bool,
        origin: Option<Range<usize>>,
        resolved: Vec<Range<usize>>,
    ) -> usize {
        let mut prior_end = decoded_before + prior_in_step.min(emitted_len);
        for range in resolved {
            let abs = (decoded_before + range.start)..(decoded_before + range.end);
            prior_end = prior_end.max(abs.end);
            self.resolved_stop_ranges.push(abs);
        }
        if is_stop {
            self.resolved_stop_ranges
                .push(origin.unwrap_or(prior_end..self.decoded_bytes));
        }
        prior_end
    }

    fn record_empty_tracking(
        &mut self,
        decoded_before: usize,
        is_stop: bool,
        mark_start: Option<usize>,
        resolved: Vec<Range<usize>>,
    ) {
        for range in resolved {
            self.resolved_stop_ranges
                .push((decoded_before + range.start)..(decoded_before + range.end));
        }
        if is_stop {
            self.record_withheld_stop_mark(decoded_before, mark_start);
        }
    }

    fn record_withheld_stop_mark(&mut self, decoded_before: usize, mark_start: Option<usize>) {
        let mark_end = self.sequence.pending_mark_pos();
        if mark_end == 0 {
            self.resolved_stop_ranges
                .push(decoded_before..decoded_before);
        } else {
            let start = mark_start.unwrap_or(0).min(mark_end);
            self.pending_stop_marks.push((start, mark_end));
        }
    }

    /// Coordinates describe one prefix through its first stop (or reset); `resume` does not re-emit
    /// matched bytes, so rebase before using them as visible-output offsets.
    pub fn process_token_into_with_origin(
        &mut self,
        token_id: TokenIdType,
        out: &mut String,
        atom: Option<&str>,
    ) -> Result<(SequenceDecoderStep, Option<Range<usize>>)> {
        if self.stopped {
            return Ok((SequenceDecoderStep::Stopped, None));
        }

        let hidden_stop = self.rules.hidden_stop_ids.contains(token_id);
        let visible_stop = self.rules.visible_stop_ids.contains(token_id);
        if self.rules.matcher.is_none() && !hidden_stop && !visible_stop {
            let before = out.len();
            let appended = self.sequence.append_token_into(token_id, out)?;
            let step = SequenceDecoderStep::from_output(false, appended);
            let origin = observe_atom(&mut self.decoded_bytes, &out[before..], atom);
            return Ok((step, origin));
        }

        if hidden_stop || visible_stop {
            // The stop token never goes through the decoder; a string stop in the held text takes
            // precedence, and a visible stop's text is decoded before anything is appended to
            // `out`.
            let stop_text = if visible_stop && !hidden_stop {
                Some(self.sequence.decode_token(token_id)?)
            } else {
                None
            };
            let before = out.len();
            let tail = self.finish_into(out)?;
            if tail.stopped() {
                return Ok((tail, None));
            }
            self.stopped = true;
            let origin = if let Some(stop_text) = stop_text {
                let origin = observe_atom(&mut self.decoded_bytes, &stop_text, atom);
                out.push_str(&stop_text);
                origin
            } else {
                None
            };
            let step = SequenceDecoderStep::from_output(true, out.len() != before || !hidden_stop);
            return Ok((step, origin));
        }

        if let Some(rest) = &mut self.rest {
            let before = rest.pending.len();
            if !self
                .sequence
                .append_token_into(token_id, &mut rest.pending)?
            {
                return Ok((SequenceDecoderStep::Held, None));
            }
            let text = &rest.pending[before..];
            let origin = observe_atom(&mut self.decoded_bytes, text, atom);
            return Ok((self.release_scoped(out, false, before)?, origin));
        }

        let held = !self.jail_buffer.is_empty();
        let buffer = if held {
            &mut self.jail_buffer
        } else {
            &mut *out
        };
        let before = buffer.len();
        self.sequence.append_token_into(token_id, buffer)?;
        let origin = observe_atom(&mut self.decoded_bytes, &buffer[before..], atom);
        Ok((self.finish_jail_step(out, held, before)?, origin))
    }

    fn release_scoped(
        &mut self,
        out: &mut String,
        finish: bool,
        previous: usize,
    ) -> Result<SequenceDecoderStep> {
        let before = out.len();
        if let Some(mut rest) = self.rest.take() {
            let result = self.release_through_markers(&mut rest, out, finish, previous);
            self.rest = Some(rest);
            if let Err(error) = result {
                out.truncate(before);
                return Err(error);
            }
        } else {
            self.release(out, finish, 0);
        }
        Ok(SequenceDecoderStep::from_output(
            self.stopped,
            out.len() > before,
        ))
    }

    // Hold incomplete markers until the parser can classify them. A recognized
    // marker leaves intact on its last token, with no stop prefix held across it.
    fn release_through_markers(
        &mut self,
        rest: &mut Rest,
        out: &mut String,
        finish: bool,
        previous: usize,
    ) -> Result<()> {
        let released = rest.pending.len() - previous;
        let offset = self.decoded_bytes - released;
        if self.sequence.len() <= rest.min_tokens {
            rest.bytes_before_min = self.decoded_bytes;
        }
        let mut sent = if rest.inside { previous } else { 0 };
        let mut text = rest.pending.as_str();
        loop {
            let marker: &str = if rest.inside { &rest.close } else { &rest.open };
            let found = text.find(marker);
            let end = match found {
                Some(at) => at + marker.len(),
                None if finish => text.len(),
                None => text.len() - partial_marker(text, marker),
            };
            let piece = &text[..end];
            let inside_after = match &mut rest.context {
                Some(context) if !piece.is_empty() => {
                    context.advance(piece)?.unwrap_or(rest.inside)
                }
                _ if found.is_some() => !rest.inside,
                _ => rest.inside,
            };
            if rest.inside {
                // Even an incomplete close belongs to the thought. Give its
                // bytes to the reader on their own token for correct counts.
                let through = if found.is_some() { end } else { text.len() };
                out.push_str(&text[sent..through]);
                sent = 0;
            } else {
                // A stop can end before an opener, but cannot span it.
                let limit = if inside_after {
                    found.unwrap_or(end)
                } else {
                    end
                };
                let start = self.decoded_bytes - text.len() - self.jail_buffer.len();
                self.jail_buffer.push_str(&piece[..limit]);
                let ignored = rest.bytes_before_min.saturating_sub(start);
                let flush = inside_after || (finish && end == text.len());
                if let Some(end) = self.release(out, flush, ignored) {
                    let last = start + end;
                    rest.matched_at = if last <= offset {
                        rest.token_ends
                            .iter()
                            .find(|&&(byte, _)| byte >= last)
                            .map(|&(_, token)| token)
                    } else {
                        Some(self.sequence.len())
                    };
                    text = "";
                    break;
                }
                out.push_str(&piece[limit..]);
            }
            rest.inside = inside_after;
            text = &text[end..];
            if found.is_none() || text.is_empty() {
                break;
            }
        }
        let consumed = rest.pending.len() - text.len();
        if rest.inside || text.is_empty() {
            rest.token_ends.clear();
        } else {
            rest.token_ends
                .retain(|&(byte, _)| byte > self.decoded_bytes - text.len());
            if released > 0 {
                rest.token_ends
                    .push((self.decoded_bytes, self.sequence.len()));
            }
        }
        rest.pending.drain(..consumed);
        Ok(())
    }

    // Return the match's end in the jail, including a hidden stop.
    fn release(&mut self, out: &mut String, flush: bool, ignored: usize) -> Option<usize> {
        let Some(matcher) = &self.rules.matcher else {
            self.flush_into(out);
            return None;
        };

        // The jail keeps only a partial stop between steps. A suffix held
        // across min_tokens may itself contain an earlier, overlapping stop.
        let input = Input::new(&self.jail_buffer);
        let matched = if ignored == 0 {
            matcher.automaton.find(input)
        } else if ignored >= self.jail_buffer.len() {
            None
        } else {
            matcher
                .automaton
                .find_overlapping_iter(input)
                .find(|m| m.end() > ignored)
        };
        if let Some(mat) = matched {
            self.stopped = true;
            self.matched_stop = Some(self.jail_buffer[mat.start()..mat.end()].to_string());
            let is_visible = mat.pattern().as_usize() >= self.rules.visible_boundary_idx;
            let end = if is_visible { mat.end() } else { mat.start() };
            out.push_str(&self.jail_buffer[..end]);
            self.jail_buffer.clear();
            return Some(mat.end());
        }

        let held = if flush { 0 } else { self.pending_match_len() };
        let drain_to = self.jail_buffer.len() - held;
        if drain_to > 0 {
            out.push_str(&self.jail_buffer[..drain_to]);
            self.jail_buffer.replace_range(..drain_to, "");
        }
        None
    }

    /// Early-exits after a `Stopped` result; remaining tokens are not processed.
    pub fn process_tokens(
        &mut self,
        token_ids: &[TokenIdType],
    ) -> Result<Vec<SequenceDecoderOutput>> {
        let mut outputs = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            let output = self.process_token(token_id)?;
            let done = matches!(
                output,
                SequenceDecoderOutput::Stopped | SequenceDecoderOutput::StoppedWithText(_)
            );
            outputs.push(output);
            if done {
                break;
            }
        }
        Ok(outputs)
    }

    /// Flush any held text.
    pub fn flush(&mut self) -> SequenceDecoderOutput {
        let mut text = String::new();
        self.flush_into(&mut text).with_text(text)
    }

    /// Flush any held text to `out`. Returns `Held` if the buffer is empty.
    pub fn flush_into(&mut self, out: &mut String) -> SequenceDecoderStep {
        let before = out.len();
        out.push_str(&self.jail_buffer);
        self.jail_buffer.clear();
        if let Some(rest) = self.rest.as_mut().filter(|rest| !rest.inside) {
            out.push_str(&rest.pending);
            rest.pending.clear();
            rest.token_ends.clear();
        }
        SequenceDecoderStep::from_output(false, out.len() > before)
    }

    /// Finish token decoding, enforce stops on its tail, then release held text.
    pub fn finish(&mut self) -> Result<SequenceDecoderOutput> {
        let mut text = String::new();
        Ok(self.finish_into(&mut text)?.with_text(text))
    }

    /// [`finish`](Self::finish), with the text appended to `out`.
    pub fn finish_into(&mut self, out: &mut String) -> Result<SequenceDecoderStep> {
        if self.stopped {
            return Ok(SequenceDecoderStep::Held);
        }
        let base = self.decoded_bytes;
        let mut pending = String::new();
        let mut resolved = Vec::new();
        self.sequence.finish_with_marks_into(
            &mut self.pending_stop_marks,
            &mut resolved,
            &mut pending,
        )?;
        for range in resolved {
            self.resolved_stop_ranges
                .push((base + range.start)..(base + range.end));
        }
        self.decoded_bytes += pending.len();
        let previous = if let Some(rest) = &mut self.rest {
            let previous = rest.pending.len();
            rest.pending.push_str(&pending);
            previous
        } else {
            self.jail_buffer.push_str(&pending);
            0
        };
        self.release_scoped(out, true, previous)
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// `None` for token-level stops or when no stop has fired.
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    pub fn reset(&mut self) {
        self.jail_buffer.clear();
        self.sequence.clear();
        self.stopped = false;
        self.matched_stop = None;
        self.decoded_bytes = 0;
        self.pending_stop_marks.clear();
        self.resolved_stop_ranges.clear();
        if let Some(rest) = &mut self.rest {
            rest.inside = rest.starts_inside;
            rest.pending.clear();
            rest.token_ends.clear();
            rest.matched_at = None;
            rest.bytes_before_min = 0;
            if let Some(context) = &mut rest.context {
                context.reset();
            }
        }
    }

    /// Un-stop after a string match the caller does not count; unlike [`reset`](Self::reset), the
    /// decode context and the jailed tail of the match stay, and the match is not re-emitted.
    pub fn resume(&mut self) {
        if !self.stopped {
            return;
        }
        self.stopped = false;
        if let Some(rest) = &mut self.rest {
            rest.matched_at = None;
        }
        if let Some(matched) = self.matched_stop.take() {
            self.jail_buffer = matched;
            let pending = self.pending_match_len();
            let drain_to = self.jail_buffer.len() - pending;
            self.jail_buffer.drain(..drain_to);
        }
    }
}

/// Earlier held UTF-8 bytes may precede the atom; neither those bytes nor a later jail release
/// inherit this token's structural identity.
fn observe_atom(decoded_bytes: &mut usize, text: &str, atom: Option<&str>) -> Option<Range<usize>> {
    *decoded_bytes += text.len();
    atom.filter(|atom| !atom.is_empty() && text.ends_with(atom))
        .map(|atom| (*decoded_bytes - atom.len())..*decoded_bytes)
}

const INLINE_STOP_IDS: usize = 8;

#[derive(Clone, Debug)]
enum StopIds {
    Inline {
        len: usize,
        ids: [TokenIdType; INLINE_STOP_IDS],
    },
    Heap(Arc<[TokenIdType]>),
}

impl StopIds {
    fn new(ids: &HashSet<TokenIdType>) -> Self {
        if ids.len() <= INLINE_STOP_IDS {
            let mut inline = [0; INLINE_STOP_IDS];
            for (slot, &id) in inline.iter_mut().zip(ids) {
                *slot = id;
            }
            inline[..ids.len()].sort_unstable();
            Self::Inline {
                len: ids.len(),
                ids: inline,
            }
        } else {
            let mut sorted: Vec<TokenIdType> = ids.iter().copied().collect();
            sorted.sort_unstable();
            Self::Heap(sorted.into())
        }
    }

    fn contains(&self, id: TokenIdType) -> bool {
        let ids = match self {
            Self::Inline { len, ids } => &ids[..*len],
            Self::Heap(ids) => &ids[..],
        };
        ids.binary_search(&id).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, sync::Arc};

    use aho_corasick::{AhoCorasick, AhoCorasickKind};

    use super::{SequenceDecoderStep, StopIds, StopRules, INLINE_STOP_IDS};
    use crate::{
        mock::MockTokenizer, SequenceDecoderOutput, StopSequenceConfig, StopSequenceDecoder,
    };

    fn origin_decoder(config: StopSequenceConfig) -> StopSequenceDecoder {
        // Two synthetic IDs have the same decoded spelling; only 5000 is the
        // vocabulary atom the reader binds. No native model IDs are implied.
        let tokenizer = MockTokenizer::new().with_tokens(&[
            ("<|close|>", 5001),
            ("<|close|>", 5000),
            ("think", 5002),
            ("<|open|>", 5004),
            ("�", 5005),
            ("a<|open|>Hello<|close|>bHello tail", 5006),
            ("<|close|>Hello", 5007),
            ("<", 5008),
            ("Hi<", 5009),
        ]);
        StopSequenceDecoder::new(Arc::new(tokenizer), config, false)
    }

    mod rest;

    #[test]
    fn a_structural_origin_is_retained_before_stop_jail_release() {
        let mut decoder =
            origin_decoder(StopSequenceConfig::default().with_stop_sequence("<|close|> message"));
        let mut text = String::new();
        let (step, origin) = decoder
            .process_token_into_with_origin(5000, &mut text, Some("<|close|>"))
            .unwrap();
        assert_eq!(step, SequenceDecoderStep::Held);
        assert_eq!(origin, Some(0..9));
        assert!(text.is_empty());
        let (_, later) = decoder
            .process_token_into_with_origin(5002, &mut text, None)
            .unwrap();
        assert_eq!(text, "<|close|> think");
        assert_eq!(
            later, None,
            "the ordinary releasing token gains no structural authority"
        );
    }

    #[test]
    fn an_ordinary_held_lookalike_does_not_borrow_a_later_atoms_identity() {
        let mut decoder =
            origin_decoder(StopSequenceConfig::default().with_stop_sequence("<|close|> message"));
        let mut text = String::new();
        assert_eq!(
            decoder
                .process_token_into_with_origin(5001, &mut text, None)
                .unwrap()
                .1,
            None
        );
        let (_, actual) = decoder
            .process_token_into_with_origin(5000, &mut text, Some("<|close|>"))
            .unwrap();
        assert_eq!(actual, Some(10..19));
        assert_eq!(text, "<|close|> ");
        decoder
            .process_token_into_with_origin(5002, &mut text, None)
            .unwrap();
        assert_eq!(text, "<|close|> <|close|> think");
    }

    #[test]
    fn an_atoms_origin_excludes_released_replacement_character_bytes() {
        let mut decoder = origin_decoder(StopSequenceConfig::default());
        let mut text = String::new();
        decoder.process_token_into(5005, &mut text).unwrap();
        let (_, origin) = decoder
            .process_token_into_with_origin(5000, &mut text, Some("<|close|>"))
            .unwrap();
        assert_eq!(text, "� <|close|>");
        assert_eq!(origin, Some(4..13));
    }

    #[test]
    fn a_hidden_stop_never_claims_an_old_literal_released_by_its_flush() {
        let mut decoder = origin_decoder(
            StopSequenceConfig::default()
                .with_stop_sequence("<|close|> message")
                .with_stop_token(5000),
        );
        let mut text = String::new();
        decoder
            .process_token_into_with_origin(5001, &mut text, None)
            .unwrap();
        let (_, origin) = decoder
            .process_token_into_with_origin(5000, &mut text, Some("<|close|>"))
            .unwrap();
        assert_eq!(text, "<|close|>");
        assert_eq!(origin, None);
    }

    #[test]
    fn a_visible_stop_only_claims_its_separately_decoded_spelling() {
        let mut decoder = origin_decoder(
            StopSequenceConfig::default()
                .with_stop_sequence("<|close|> message")
                .with_visible_stop_token(5000),
        );
        let mut text = String::new();
        decoder
            .process_token_into_with_origin(5001, &mut text, None)
            .unwrap();
        let (_, origin) = decoder
            .process_token_into_with_origin(5000, &mut text, Some("<|close|>"))
            .unwrap();
        assert_eq!(text, "<|close|><|close|>");
        assert_eq!(origin, Some(9..18));
    }

    #[test]
    fn an_earlier_string_stop_prevents_a_visible_stop_origin() {
        let mut decoder = origin_decoder(
            StopSequenceConfig::default()
                .with_stop_sequence("�")
                .with_visible_stop_token(5000),
        );
        let mut text = String::new();
        decoder
            .process_token_into_with_origin(5005, &mut text, None)
            .unwrap();
        let (_, origin) = decoder
            .process_token_into_with_origin(5000, &mut text, Some("<|close|>"))
            .unwrap();
        assert!(text.is_empty());
        assert_eq!(origin, None);
    }

    #[test]
    fn resetting_the_decoder_resets_origin_coordinates() {
        let mut decoder = origin_decoder(StopSequenceConfig::default());
        decoder.process_token(1).unwrap();
        decoder.reset();
        let (_, origin) = decoder
            .process_token_into_with_origin(5000, &mut String::new(), Some("<|close|>"))
            .unwrap();
        assert_eq!(origin, Some(0..9));
    }

    #[test]
    fn atomic_origins_follow_real_byte_fallback_decoding_without_crediting_utf_prefixes() {
        use tokenizers::{
            decoders::{byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as Chain},
            models::bpe::{Merges, Vocab, BPE},
            AddedToken, DecoderWrapper, Tokenizer as Hf,
        };
        let pieces = [
            "<unk>",
            "<0xC3>",
            "<0xA9>",
            "<0xF0>",
            "<0x9F>",
            "<0x8C>",
            "<0x8D>",
            "�",
            "<|close|>",
        ];
        let mut vocab = Vocab::default();
        for (id, text) in pieces.iter().enumerate() {
            vocab.insert((*text).into(), id as u32);
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".into())
            .build()
            .unwrap();
        let mut tokenizer = Hf::new(model);
        let chain: Vec<DecoderWrapper> = vec![ByteFallback::new().into(), Fuse::new().into()];
        tokenizer.with_decoder(Some(Chain::new(chain)));
        tokenizer
            .add_special_tokens([AddedToken::from("<|close|>", true)])
            .unwrap();
        let tokenizer = Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(tokenizer));
        for prefix in [
            vec![1, 2],
            vec![3, 4, 5, 6],
            vec![3, 4],
            vec![7],
            vec![7, 1],
        ] {
            let mut observed = StopSequenceDecoder::new(
                tokenizer.clone(),
                StopSequenceConfig::default().with_stop_sequence("<|close|>message"),
                false,
            );
            let mut raw =
                StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), false);
            let mut visible = String::new();
            let mut decoded = String::new();
            for id in prefix.into_iter().chain([8]) {
                raw.process_token_into(id, &mut decoded).unwrap();
                let (_, origin) = observed
                    .process_token_into_with_origin(
                        id,
                        &mut visible,
                        (id == 8).then_some("<|close|>"),
                    )
                    .unwrap();
                if id == 8 {
                    assert!(decoded.ends_with("<|close|>"));
                    assert_eq!(origin, Some((decoded.len() - 9)..decoded.len()));
                } else {
                    assert_eq!(origin, None);
                }
            }
            raw.finish_into(&mut decoded).unwrap();
            observed.finish_into(&mut visible).unwrap();
            assert_eq!(visible, decoded);
        }
    }

    #[test]
    fn test_stop_token_detection() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_token(999); // <eos> token

        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let result = decoder.process_token(1).unwrap(); // "Hello"
        assert!(matches!(result, SequenceDecoderOutput::Text(_)));

        let result = decoder.process_token(999).unwrap(); // <eos>
        assert_eq!(result, SequenceDecoderOutput::Stopped);

        let result = decoder.process_token(2).unwrap();
        assert_eq!(result, SequenceDecoderOutput::Stopped);
    }

    #[test]
    fn test_visible_stop_token() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_visible_stop_token(999);

        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let result = decoder.process_token(999).unwrap();
        assert!(matches!(result, SequenceDecoderOutput::StoppedWithText(_)));
    }

    #[test]
    fn test_incremental_decoding_no_repetition() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default();
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let mut outputs = Vec::new();

        let result = decoder.process_token(1).unwrap();
        if let SequenceDecoderOutput::Text(text) = result {
            outputs.push(text.clone());
        }

        let result = decoder.process_token(2).unwrap();
        if let SequenceDecoderOutput::Text(text) = result {
            outputs.push(text.clone());
        }

        let result = decoder.process_token(3).unwrap();
        if let SequenceDecoderOutput::Text(text) = result {
            outputs.push(text.clone());
        }

        assert_eq!(outputs.len(), 3);

        for i in 0..outputs.len() {
            for j in i + 1..outputs.len() {
                assert!(!outputs[j].contains(&outputs[i]));
            }
        }
    }

    #[test]
    fn test_stop_sequence_detection() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("test");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        decoder.process_token(1).unwrap(); // "Hello"
        decoder.process_token(2).unwrap(); // "world"

        let result = decoder.process_token(3).unwrap(); // "test"

        assert!(matches!(
            result,
            SequenceDecoderOutput::Stopped | SequenceDecoderOutput::StoppedWithText(_)
        ));
    }

    #[test]
    fn test_matched_stop_reports_matched_string() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("test");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(decoder.matched_stop(), None);

        decoder.process_token(1).unwrap(); // "Hello"
        decoder.process_token(2).unwrap(); // "world"
        assert_eq!(decoder.matched_stop(), None);

        decoder.process_token(3).unwrap(); // "test"
        assert_eq!(decoder.matched_stop(), Some("test"));

        decoder.reset();
        assert_eq!(decoder.matched_stop(), None);
    }

    #[test]
    fn test_matched_stop_none_for_token_stop() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_token(999);
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let result = decoder.process_token(999).unwrap();
        assert_eq!(result, SequenceDecoderOutput::Stopped);
        assert_eq!(decoder.matched_stop(), None);
    }

    #[test]
    fn test_flush_returns_pending_partial_match() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(
            decoder.process_token(1).unwrap(), // "Hello"
            SequenceDecoderOutput::Held,
            "a proper prefix of the stop sequence must be withheld"
        );

        assert_eq!(
            decoder.flush(),
            SequenceDecoderOutput::Text("Hello".to_string())
        );
        assert_eq!(decoder.flush(), SequenceDecoderOutput::Held);
    }

    #[test]
    fn test_text_that_cannot_match_is_emitted_immediately() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("NEVER_MATCH");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(
            decoder.process_token(1).unwrap(),
            SequenceDecoderOutput::Text("Hello".to_string())
        );

        assert_eq!(decoder.flush(), SequenceDecoderOutput::Held);
    }

    #[test]
    fn test_control_token_is_not_sliced_by_the_jail() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("<|im_end|>");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(
            decoder.process_token(1001).unwrap(),
            SequenceDecoderOutput::Text("<|im_start|>".to_string())
        );
        assert_eq!(
            decoder.flush(),
            SequenceDecoderOutput::Held,
            "no fragment of the control token may be left for an unparsed flush"
        );
        assert!(!decoder.is_stopped());
    }

    #[test]
    fn test_partial_match_is_released_when_it_diverges() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(
            decoder.process_token(1).unwrap(),
            SequenceDecoderOutput::Held
        );

        let out = decoder.process_token(3).unwrap();
        assert_eq!(out, SequenceDecoderOutput::Text("Hello test".to_string()));
        assert_eq!(decoder.flush(), SequenceDecoderOutput::Held);
    }

    #[test]
    fn a_stop_that_begins_past_the_first_candidate_byte_is_held() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("lo world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(
            decoder.process_token(1).unwrap(),
            SequenceDecoderOutput::Text("Hel".to_string())
        );
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert_eq!(decoder.matched_stop(), Some("lo world"));
    }

    #[test]
    fn test_reset_functionality() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_token(999);
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        decoder.process_token(1).unwrap();
        decoder.process_token(999).unwrap();
        assert!(decoder.is_stopped());

        decoder.reset();
        assert!(!decoder.is_stopped());

        let result = decoder.process_token(2).unwrap();
        assert!(matches!(result, SequenceDecoderOutput::Text(_)));
    }

    #[test]
    fn resume_keeps_the_decode_context_and_the_matched_tail() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("world world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Held
        );
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert_eq!(decoder.matched_stop(), Some("world world"));

        decoder.resume();
        assert!(!decoder.is_stopped());
        assert_eq!(decoder.matched_stop(), None);
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert_eq!(decoder.matched_stop(), Some("world world"));

        decoder.reset();
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Held
        );
    }

    #[test]
    fn test_visible_stop_sequence() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_visible_stop_sequence("world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        decoder.process_token(1).unwrap();

        let result = decoder.process_token(2).unwrap();

        if let SequenceDecoderOutput::StoppedWithText(text) = result {
            assert!(text.contains("world"));
        } else {
            panic!("Expected StoppedWithText with visible stop sequence");
        }
    }

    #[test]
    fn test_multiple_tokens_processing() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default();
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let results = decoder.process_tokens(&[1, 2, 3]).unwrap();

        assert_eq!(results.len(), 3);

        for result in results {
            assert!(matches!(
                result,
                SequenceDecoderOutput::Text(_) | SequenceDecoderOutput::Held
            ));
        }
    }

    #[test]
    fn test_stop_sequence_spanning_multiple_tokens() {
        let tokenizer = Arc::new(MockTokenizer::new());

        let config = StopSequenceConfig::default().with_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let result1 = decoder.process_token(1).unwrap();
        assert!(
            matches!(result1, SequenceDecoderOutput::Held),
            "Expected Held while jail buffer is a prefix of the stop sequence, got {result1:?}"
        );
        assert!(
            !decoder.is_stopped(),
            "Decoder should not be stopped after a partial match"
        );

        let result2 = decoder.process_token(2).unwrap();
        assert_eq!(
            result2,
            SequenceDecoderOutput::Stopped,
            "Expected Stopped when jail buffer matches the hidden stop sequence"
        );
        assert!(
            decoder.is_stopped(),
            "Decoder should be stopped after the full stop sequence match"
        );

        let result3 = decoder.process_token(3).unwrap();
        assert_eq!(result3, SequenceDecoderOutput::Stopped);
    }

    #[test]
    fn test_visible_stop_sequence_spanning_multiple_tokens() {
        let tokenizer = Arc::new(MockTokenizer::new());

        let config = StopSequenceConfig::default().with_visible_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let result1 = decoder.process_token(1).unwrap();
        assert!(
            matches!(result1, SequenceDecoderOutput::Held),
            "Expected Held for partial visible stop sequence match, got {result1:?}"
        );

        let result2 = decoder.process_token(2).unwrap();
        match &result2 {
            SequenceDecoderOutput::StoppedWithText(text) => {
                assert!(
                    text.contains("Hello world"),
                    "Visible stop output should contain the full stop sequence, got: {text:?}"
                );
            }
            other => panic!("Expected StoppedWithText for visible stop sequence, got {other:?}"),
        }
        assert!(decoder.is_stopped());
    }

    #[test]
    fn test_stop_sequence_spanning_tokens_with_preceding_text() {
        let tokenizer = Arc::new(MockTokenizer::new());

        let config = StopSequenceConfig::default().with_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        let mut emitted = String::new();
        let mut stopped = false;
        for token in [3u32, 1, 2] {
            match decoder.process_token(token).unwrap() {
                SequenceDecoderOutput::Text(t) => emitted.push_str(&t),
                SequenceDecoderOutput::StoppedWithText(t) => {
                    emitted.push_str(&t);
                    stopped = true;
                }
                SequenceDecoderOutput::Stopped => stopped = true,
                SequenceDecoderOutput::Held => {}
            }
        }

        assert!(
            stopped,
            "the stop sequence spanning tokens should have fired"
        );
        assert_eq!(
            emitted, "test ",
            "everything before the hidden stop sequence is emitted, and nothing more"
        );
        assert_eq!(
            decoder.flush(),
            SequenceDecoderOutput::Held,
            "a completed stop must leave nothing jailed for an unparsed flush"
        );
        assert!(decoder.is_stopped());
        assert!(
            !emitted.contains("Hello world"),
            "the hidden stop sequence must not appear in the output, got: {emitted:?}"
        );
    }

    #[test]
    fn a_multibyte_character_that_begins_a_stop_is_held_at_a_tokens_end() {
        let tokenizer = Arc::new(MockTokenizer::new().with_tokens(&[("aΔ", 5000)]));
        let config = StopSequenceConfig::default().with_stop_sequence("Δ world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(
            decoder.process_token(5000).unwrap(),
            SequenceDecoderOutput::Text("a".to_string())
        );
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert_eq!(decoder.matched_stop(), Some("Δ world"));
    }

    #[test]
    fn process_token_into_appends_what_process_token_returns() {
        fn kind(output: &SequenceDecoderOutput) -> SequenceDecoderStep {
            match output {
                SequenceDecoderOutput::Text(_) => SequenceDecoderStep::Text,
                SequenceDecoderOutput::Held => SequenceDecoderStep::Held,
                SequenceDecoderOutput::Stopped => SequenceDecoderStep::Stopped,
                SequenceDecoderOutput::StoppedWithText(_) => SequenceDecoderStep::StoppedWithText,
            }
        }
        fn text(output: SequenceDecoderOutput) -> String {
            match output {
                SequenceDecoderOutput::Text(text)
                | SequenceDecoderOutput::StoppedWithText(text) => text,
                _ => String::new(),
            }
        }
        let configs = [
            StopSequenceConfig::default().with_stop_token(999),
            StopSequenceConfig::default().with_visible_stop_token(999),
            StopSequenceConfig::default().with_stop_sequence("Hello world"),
            StopSequenceConfig::default().with_visible_stop_sequence("Hello world"),
            StopSequenceConfig::default().with_stop_sequence("world world"),
            StopSequenceConfig::default().with_stop_sequence("NEVER_MATCH"),
            StopSequenceConfig::default()
                .with_stop_sequence("test")
                .with_stop_token(999),
        ];
        let ids = [3, 1, 2, 1, 3, 999, 1];
        for config in configs {
            let tokenizer = Arc::new(MockTokenizer::new());
            let mut owned = StopSequenceDecoder::new(tokenizer.clone(), config.clone(), false);
            let mut appending = StopSequenceDecoder::new(tokenizer, config.clone(), false);
            let mut owned_text = String::new();
            let mut appended = String::new();
            for &id in &ids {
                let output = owned.process_token(id).unwrap();
                let step = appending.process_token_into(id, &mut appended).unwrap();
                assert_eq!(step, kind(&output), "{config:?}: token {id}");
                owned_text.push_str(&text(output));
                assert_eq!(appended, owned_text, "{config:?}: after token {id}");
                assert_eq!(
                    appending.is_stopped(),
                    owned.is_stopped(),
                    "{config:?}: token {id}"
                );
            }
            let output = owned.finish().unwrap();
            let step = appending.finish_into(&mut appended).unwrap();
            assert_eq!(step, kind(&output), "{config:?}: finish");
            owned_text.push_str(&text(output));
            assert_eq!(appended, owned_text, "{config:?}: after finish");
            assert_eq!(appending.matched_stop(), owned.matched_stop(), "{config:?}");
        }
    }

    #[test]
    fn stop_ids_answer_membership_inline_and_on_the_heap() {
        let few: HashSet<u32> = [7, 3, 11].into_iter().collect();
        let ids = StopIds::new(&few);
        assert!(matches!(ids, StopIds::Inline { len: 3, .. }));
        assert!(ids.contains(3) && ids.contains(7) && ids.contains(11));
        assert!(!ids.contains(0) && !ids.contains(5) && !ids.contains(12));

        let none = StopIds::new(&HashSet::new());
        assert!(matches!(none, StopIds::Inline { len: 0, .. }));
        assert!(!none.contains(0));

        let many: HashSet<u32> = (0..=INLINE_STOP_IDS as u32).map(|i| i * 10).collect();
        let ids = StopIds::new(&many);
        assert!(matches!(ids, StopIds::Heap(_)));
        assert!(ids.contains(0) && ids.contains(INLINE_STOP_IDS as u32 * 10));
        assert!(!ids.contains(5));
    }

    #[test]
    fn the_stop_automaton_is_bounded_by_the_stop_bytes() {
        let automaton = |stops: &[String]| {
            let config = stops
                .iter()
                .fold(StopSequenceConfig::default(), |config, stop| {
                    config.with_stop_sequence(stop.as_str())
                });
            let rules = StopRules::new(config);
            let matcher = rules.matcher.as_deref().expect("non-empty stop sequences");
            matcher.automaton.clone()
        };
        // Every character below U+00C0: 256 bytes of UTF-8 text that hold 193 byte values.
        let block: String = (0..0xc0).filter_map(char::from_u32).collect();
        assert_eq!(block.len(), 256);

        let chosen = AhoCorasick::new([block.as_str()]).expect("one stop sequence");
        assert_eq!(
            automaton(std::slice::from_ref(&block)).kind(),
            chosen.kind()
        );
        assert_eq!(
            automaton(&[format!("{block}0")]).kind(),
            AhoCorasickKind::ContiguousNFA
        );

        let stops: Vec<String> = (0..4)
            .map(|index| format!("{index}{}", block.repeat(3)))
            .collect();
        let stop_bytes: usize = stops.iter().map(String::len).sum();
        let automaton_bytes = automaton(&stops).memory_usage();
        assert!(
            automaton_bytes <= 64 * stop_bytes,
            "{automaton_bytes} bytes of automaton for {stop_bytes} stop bytes"
        );
    }

    #[test]
    fn tracking_resolves_deferred_stops_and_prior_bytes_across_decoders() {
        // 1. Metaspace (TokenTextStream): deferred "z" EOS followed by "last".
        let ms_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {"\u{2581}": 0, "<unk>": 1, "z\u{FFFD}": 4, "last": 6}
            },
            "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true}
        });
        let ms_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(ms_file.path(), serde_json::to_vec(&ms_def).unwrap()).unwrap();
        let ms_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(ms_file.path().to_str().unwrap()).unwrap(),
        );
        let mut ms_dec = StopSequenceDecoder::new(ms_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        let (_, p0) = ms_dec
            .process_token_into_tracking(4, &mut out, true, Some("z\u{FFFD}"))
            .unwrap();
        assert!(out.is_empty() && p0 == 0);
        let (_, p1) = ms_dec
            .process_token_into_tracking(6, &mut out, false, None)
            .unwrap();
        assert_eq!(out, "z\u{FFFD}last");
        assert_eq!(p1, 4);
        assert_eq!(
            ms_dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..4]
        );

        // 2. ByteLevel: [0xC3, "h"], [0xC3, "©h"], [0xC3, "hÃ", "©"], and [p_c3, ba9_fffd]+finish.
        let bl_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": {
                    "\u{00C3}": 0,
                    "\u{00A9}": 1,
                    "h": 2,
                    "\u{00A9}h": 3,
                    "h\u{00C3}": 4,
                    "p\u{00C3}": 5,
                    "\u{00A9}\u{00EF}\u{00BF}\u{00BD}": 6
                },
                "merges": []
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
        });
        let bl_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(bl_file.path(), serde_json::to_vec(&bl_def).unwrap()).unwrap();
        let bl_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(bl_file.path().to_str().unwrap()).unwrap(),
        );
        for (ids, finish, expected_text, expected_range, expected_prior) in [
            (vec![0u32, 2], false, "\u{FFFD}h", 0..3, 3usize),
            (vec![0, 3], false, "éh", 0..2, 2),
            (vec![0, 4, 1], false, "\u{FFFD}hé", 0..3, 4),
            (vec![5, 6], true, "pé\u{FFFD}", 0..3, 0),
        ] {
            let mut dec =
                StopSequenceDecoder::new(bl_tok.clone(), StopSequenceConfig::default(), false);
            let mut out = String::new();
            let mut last_prior = 0;
            for (idx, &id) in ids.iter().enumerate() {
                let (_, prior) = dec
                    .process_token_into_tracking(id, &mut out, idx == 0, None)
                    .unwrap();
                last_prior = prior;
            }
            if finish {
                dec.finish_into(&mut out).unwrap();
            }
            assert_eq!(out, expected_text, "ids={ids:?}");
            assert_eq!(
                dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
                vec![expected_range],
                "ids={ids:?}"
            );
            if !finish {
                assert_eq!(last_prior, expected_prior, "ids={ids:?}");
            }
        }

        // 3. ByteFallback: literal U+FFFD [7, 7] + finish, plus <think>é</think> vs <think></think>.
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), serde_json::json!(0));
        for byte in 0u32..=255 {
            vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 1));
        }
        vocab.insert("\u{FFFD}".into(), serde_json::json!(257));
        vocab.insert("<think>".into(), serde_json::json!(258));
        vocab.insert("</think>".into(), serde_json::json!(259));
        let bf_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}
        });
        let bf_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(bf_file.path(), serde_json::to_vec(&bf_def).unwrap()).unwrap();
        let bf_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(bf_file.path().to_str().unwrap()).unwrap(),
        );
        let mut bf_dec =
            StopSequenceDecoder::new(bf_tok.clone(), StopSequenceConfig::default(), false);
        let mut out = String::new();
        bf_dec
            .process_token_into_tracking(257, &mut out, true, Some("\u{FFFD}"))
            .unwrap();
        bf_dec
            .process_token_into_tracking(257, &mut out, false, None)
            .unwrap();
        bf_dec.finish_into(&mut out).unwrap();
        assert_eq!(out, "\u{FFFD}\u{FFFD}");
        assert_eq!(
            bf_dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..3]
        );

        let mut bf_dec =
            StopSequenceDecoder::new(bf_tok.clone(), StopSequenceConfig::default(), false);
        let mut out = String::new();
        bf_dec
            .process_token_into_tracking(258, &mut out, false, None)
            .unwrap();
        bf_dec
            .process_token_into_tracking(0xC3 + 1, &mut out, false, None)
            .unwrap();
        let (_, prior_e) = bf_dec
            .process_token_into_tracking(0xA9 + 1, &mut out, false, None)
            .unwrap();
        assert_eq!(prior_e, "<think>".len());

        let mut bf_dec = StopSequenceDecoder::new(bf_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        bf_dec
            .process_token_into_tracking(258, &mut out, false, None)
            .unwrap();
        bf_dec
            .process_token_into_tracking(0xEF + 1, &mut out, false, None)
            .unwrap();
        bf_dec
            .process_token_into_tracking(0xBF + 1, &mut out, false, None)
            .unwrap();
        bf_dec
            .process_token_into_tracking(0xBD + 1, &mut out, false, None)
            .unwrap();
        let (_, prior_close) = bf_dec
            .process_token_into_tracking(259, &mut out, false, None)
            .unwrap();
        assert_eq!(prior_close, "<think>\u{FFFD}".len());

        // 4. ByteFallback invalid-run compaction [129, 129, 130 (EOS), 129] -> 6..9.
        let mut bf_dec = StopSequenceDecoder::new(
            Arc::new(
                crate::HuggingFaceTokenizer::from_file(bf_file.path().to_str().unwrap()).unwrap(),
            ),
            StopSequenceConfig::default(),
            false,
        );
        let mut out = String::new();
        for (idx, &id) in [129u32, 129, 130, 129].iter().enumerate() {
            bf_dec
                .process_token_into_tracking(id, &mut out, idx == 2, None)
                .unwrap();
        }
        assert_eq!(out, "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}");
        assert_eq!(
            bf_dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![6..9]
        );

        // 5. ByteFallback prefix recovery [98 ('a'), 196 (<0xC3>), 257 (EOS), 260 ('de')].
        let mut vocab_de = serde_json::Map::new();
        vocab_de.insert("[UNK]".into(), serde_json::json!(0));
        for byte in 0u32..=255 {
            vocab_de.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 1));
        }
        vocab_de.insert("\u{FFFD}".into(), serde_json::json!(257));
        vocab_de.insert("<think>".into(), serde_json::json!(258));
        vocab_de.insert("</think>".into(), serde_json::json!(259));
        vocab_de.insert("de".into(), serde_json::json!(260));
        let bf_de_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab_de},
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}
        });
        let bf_de_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(bf_de_file.path(), serde_json::to_vec(&bf_de_def).unwrap()).unwrap();
        let bf_de_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(bf_de_file.path().to_str().unwrap()).unwrap(),
        );
        let mut bf_dec =
            StopSequenceDecoder::new(bf_de_tok.clone(), StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [98u32, 196, 257, 260].iter().enumerate() {
            bf_dec
                .process_token_into_tracking(id, &mut out, idx == 2, None)
                .unwrap();
        }
        assert_eq!(out, "a\u{FFFD}\u{FFFD}de");
        assert_eq!(
            bf_dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![4..7]
        );

        // 6. ByteFallback EOS inside valid U+FFFD [240, 192 (EOS), 190, 258 ('<think>')] -> 0..3.
        let mut bf_dec = StopSequenceDecoder::new(bf_de_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [240u32, 192, 190, 258].iter().enumerate() {
            bf_dec
                .process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "\u{FFFD}<think>");
        assert_eq!(
            bf_dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..3]
        );

        // 7. Generic window leading empty EOS [200_012, 102..=105] -> "tail", stop 0..0.
        struct EmptyLeadingTok(crate::traits::SpecialTokens);
        impl crate::traits::Encoder for EmptyLeadingTok {
            fn encode(&self, _: &str, _: bool) -> anyhow::Result<crate::traits::Encoding> {
                Ok(crate::traits::Encoding::Plain(Vec::new()))
            }
            fn encode_batch(
                &self,
                texts: &[&str],
                _: bool,
            ) -> anyhow::Result<Vec<crate::traits::Encoding>> {
                Ok(vec![
                    crate::traits::Encoding::Plain(Vec::new());
                    texts.len()
                ])
            }
        }
        impl crate::traits::Decoder for EmptyLeadingTok {
            fn decode(&self, ids: &[crate::TokenIdType], _: bool) -> anyhow::Result<String> {
                Ok(ids
                    .iter()
                    .filter_map(|&id| match id {
                        102 => Some("t"),
                        103 => Some("a"),
                        104 => Some("i"),
                        105 => Some("l"),
                        _ => None,
                    })
                    .collect())
            }
        }
        impl crate::traits::Tokenizer for EmptyLeadingTok {
            fn vocab_size(&self) -> usize {
                106
            }
            fn get_special_tokens(&self) -> &crate::traits::SpecialTokens {
                &self.0
            }
            fn token_to_id(&self, _: &str) -> Option<crate::TokenIdType> {
                None
            }
            fn id_to_token(&self, _: crate::TokenIdType) -> Option<String> {
                None
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let lead_tok: Arc<dyn crate::traits::Tokenizer> =
            Arc::new(EmptyLeadingTok(crate::traits::SpecialTokens::default()));
        let mut lead_dec = StopSequenceDecoder::new(lead_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        let mut prior_at_t = 0;
        for (idx, &id) in [200_012u32, 102, 103, 104, 105].iter().enumerate() {
            let (_, prior) = lead_dec
                .process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
            if idx == 1 {
                prior_at_t = prior;
            }
        }
        assert_eq!(out, "tail");
        assert_eq!(prior_at_t, 0);
        assert_eq!(
            lead_dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..0]
        );
    }

    #[test]
    fn tracking_handles_generic_byte_chains_strip_skipped_bytes_gaps_and_finish_cut() {
        // 1. Sequence([ByteLevel, Fuse]) generic window: [0 (EOS), 3] -> "éh", stop 0..2;
        //    and [0xEF, 0xBF (EOS), 0xBD, "é"] -> "\u{FFFD}é", stop 0..3.
        let seq_bl_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": {
                    "\u{00C3}": 0,
                    "\u{00A9}h": 3,
                    "\u{00EF}": 4,
                    "\u{00BF}": 5,
                    "\u{00BD}": 6,
                    "\u{00C3}\u{00A9}": 7
                },
                "merges": []
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    {"type": "Fuse"}
                ]
            }
        });
        let seq_bl_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(seq_bl_file.path(), serde_json::to_vec(&seq_bl_def).unwrap()).unwrap();
        let seq_bl_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(seq_bl_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(seq_bl_tok.clone(), StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [0u32, 3].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "éh");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..2]
        );

        let mut dec = StopSequenceDecoder::new(seq_bl_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [4u32, 5, 6, 7].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "\u{FFFD}é");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..3]
        );

        // 2. ByteFallback + Fuse + Strip(" ", 1, 0): [33, 196 (EOS), 170, 260] -> "éde", stop 0..2.
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), serde_json::json!(0));
        for byte in 0u32..=255 {
            vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 1));
        }
        vocab.insert("de".into(), serde_json::json!(260));
        let strip_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            }
        });
        let strip_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(strip_file.path(), serde_json::to_vec(&strip_def).unwrap()).unwrap();
        let strip_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(strip_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(strip_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [33u32, 196, 170, 260].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "éde");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..2]
        );

        // 3. Special byte token <0x81> skipped (skip_special_tokens = true): [1, 131 (EOS), 99] -> "xa", stop 1..1.
        let mut sp_vocab = serde_json::Map::new();
        sp_vocab.insert("[UNK]".into(), serde_json::json!(0));
        sp_vocab.insert("x".into(), serde_json::json!(1));
        for byte in 0u32..=255 {
            sp_vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 2));
        }
        let sp_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{
                "id": 0x81 + 2, "content": "<0x81>", "special": true, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false
            }],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": sp_vocab},
            "decoder": {"type": "ByteFallback"}
        });
        let sp_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(sp_file.path(), serde_json::to_vec(&sp_def).unwrap()).unwrap();
        let sp_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(sp_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(sp_tok, StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [1u32, 131, 99].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "xa");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![1..1]
        );

        // 4. Finish tail cut with skipped EOS: [241, 193, 191, 258 (EOS), 241, 193, 191, 197].
        let mut cut_vocab = serde_json::Map::new();
        cut_vocab.insert("[UNK]".into(), serde_json::json!(0));
        cut_vocab.insert("x".into(), serde_json::json!(1));
        for byte in 0u32..=255 {
            cut_vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 2));
        }
        cut_vocab.insert("<eos>".into(), serde_json::json!(258));
        let cut_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{
                "id": 258, "content": "<eos>", "special": true, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false
            }],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": cut_vocab},
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}
        });
        let cut_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(cut_file.path(), serde_json::to_vec(&cut_def).unwrap()).unwrap();
        let cut_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(cut_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(cut_tok.clone(), StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [241u32, 193, 191, 258, 241, 193, 191, 197]
            .iter()
            .enumerate()
        {
            dec.process_token_into_tracking(id, &mut out, idx == 3, None)
                .unwrap();
        }
        dec.finish_into(&mut out).unwrap();
        assert_eq!(out, "\u{FFFD}\u{FFFD}");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![3..3]
        );

        // 5. Many repeated skipped EOS marks in an invalid run resolve linearly without rescanning.
        let mut dec =
            StopSequenceDecoder::new(cut_tok.clone(), StopSequenceConfig::default(), true);
        let mut out = String::new();
        dec.process_token_into_tracking(1, &mut out, false, None)
            .unwrap();
        dec.process_token_into_tracking(130, &mut out, false, None)
            .unwrap();
        for _ in 0..500 {
            dec.process_token_into_tracking(258, &mut out, true, None)
                .unwrap();
        }
        for _ in 0..3 {
            dec.process_token_into_tracking(130, &mut out, false, None)
                .unwrap();
        }
        assert_eq!(out, "x\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}");
        let ranges: Vec<_> = dec.drain_resolved_stop_ranges().collect();
        assert_eq!(ranges.len(), 500);
        assert!(ranges.iter().all(|r| *r == (4..4)), "{:?}", &ranges[..3]);

        // 6. Gapped ByteFallback vocab with absent ID 2 inside UTF-8 '€': [70 (EOS), 71, 2, 72, 1].
        let gap_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "x": 1, "<0xE2>": 70, "<0x82>": 71, "<0xAC>": 72}
            },
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}
        });
        let gap_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(gap_file.path(), serde_json::to_vec(&gap_def).unwrap()).unwrap();
        let gap_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(gap_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(gap_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [70u32, 71, 2, 72, 1].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "€x");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..3]
        );

        // 7. Trailing Strip("x", 0, 1): [121 ('x', EOS), 98 ('a')] -> "xa", stop 0..1.
        let mut strip_x_vocab = serde_json::Map::new();
        strip_x_vocab.insert("[UNK]".into(), serde_json::json!(0));
        for byte in 0u32..=255 {
            strip_x_vocab.insert(format!("<0x{byte:02X}>"), serde_json::json!(byte + 1));
        }
        strip_x_vocab.insert("\u{FFFD}".into(), serde_json::json!(257));
        strip_x_vocab.insert("de".into(), serde_json::json!(260));
        let strip_x_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": "x", "start": 0, "stop": 1}
                ]
            }
        });
        let strip_x_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            strip_x_file.path(),
            serde_json::to_vec(&strip_x_def).unwrap(),
        )
        .unwrap();
        let strip_x_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(strip_x_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(strip_x_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [121u32, 98].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "xa");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..1]
        );

        // 8. Post-Fuse Replace("\u{FFFD}", "ok\u{FFFD}"): [129 (EOS), 260] -> "ok\u{FFFD}de", stop 0..5.
        let repl_fffd_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"String": "\u{FFFD}"}, "content": "ok\u{FFFD}"}
                ]
            }
        });
        let repl_fffd_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            repl_fffd_file.path(),
            serde_json::to_vec(&repl_fffd_def).unwrap(),
        )
        .unwrap();
        let repl_fffd_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(repl_fffd_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(repl_fffd_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [129u32, 260].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "ok\u{FFFD}de");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..5]
        );

        // 9. ByteLevel + Fuse + Replace("é", ""): [0 (EOS), 3] -> "ñ", stop 0..0.
        let bl_del_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": {"\u{00C3}": 0, "\u{00A9}\u{00C3}\u{00B1}": 3},
                "merges": []
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"String": "é"}, "content": ""}
                ]
            }
        });
        let bl_del_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(bl_del_file.path(), serde_json::to_vec(&bl_del_def).unwrap()).unwrap();
        let bl_del_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(bl_del_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(bl_del_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [0u32, 3].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "ñ");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..0]
        );

        // 10. Repeated [129, 257] x 4096 + [260] resolves in one linear pass without quadratic memory.
        let linear_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}
        });
        let linear_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(linear_file.path(), serde_json::to_vec(&linear_def).unwrap()).unwrap();
        let linear_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(linear_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(linear_tok.clone(), StopSequenceConfig::default(), false);
        let mut out = String::new();
        for _ in 0..4096 {
            dec.process_token_into_tracking(129, &mut out, false, None)
                .unwrap();
            dec.process_token_into_tracking(257, &mut out, false, None)
                .unwrap();
        }
        let tracked_before = crate::huggingface::tracked_owner_bytes();
        let rendered_before = crate::huggingface::rendered_ids();
        let (_, prior) = dec
            .process_token_into_tracking(260, &mut out, false, None)
            .unwrap();
        let tracked_delta = crate::huggingface::tracked_owner_bytes() - tracked_before;
        let rendered_delta = crate::huggingface::rendered_ids() - rendered_before;
        assert_eq!(out.len(), 4096 * 6 + 2);
        assert_eq!(prior, 4096 * 6);
        assert_eq!(
            tracked_delta,
            out.len() as u64,
            "final window resolution must allocate O(output) owners, not quadratic prefixes"
        );
        assert!(
            rendered_delta <= (4096 * 2 + 1) * 3,
            "expected linear window render, got {rendered_delta} rendered IDs"
        );

        // 11. Single-char CJK ByteFallback flush without marks returns prior == 0 on fast path.
        let mut dec = StopSequenceDecoder::new(linear_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        let tracked_before = crate::huggingface::tracked_owner_bytes();
        let mut prior = 0;
        for &id in &[0xE4u32 + 1, 0xB8 + 1, 0xAD + 1] {
            let (_, p) = dec
                .process_token_into_tracking(id, &mut out, false, None)
                .unwrap();
            prior = p;
        }
        assert_eq!(out, "中");
        assert_eq!(prior, 0);
        assert_eq!(
            crate::huggingface::tracked_owner_bytes() - tracked_before,
            0,
            "single-char CJK flush with no marks must skip provenance allocation"
        );

        // 12. Multi-token Fuse -> Replace("midtail", "mid tail") with skipped EOS: [1, 2 (EOS), 6].
        let mt_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"String": "midtail"}, "content": "mid tail"}
                ]
            }
        });
        let mt_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(mt_file.path(), serde_json::to_vec(&mt_def).unwrap()).unwrap();
        let mt_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(mt_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(mt_tok, StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [1u32, 2, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "mid tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![3..3]
        );

        // 13. Zero-width regex lookahead `Regex("(?=d)") -> "+"`: [257 (EOS), 260] -> "\u{FFFD}+de", stop 0..3.
        let zw_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?=d)"}, "content": "+"}
                ]
            }
        });
        let zw_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(zw_file.path(), serde_json::to_vec(&zw_def).unwrap()).unwrap();
        let zw_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(zw_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(zw_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [257u32, 260].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "\u{FFFD}+de");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..3]
        );

        // 14. Sequence([WordPiece]) with skipped EOS before empty token 7: [1, 2 (EOS), 7] -> "mid ", stop 3..3.
        let seq_wp_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [{"type": "WordPiece", "prefix": "##", "cleanup": true}]
            }
        });
        let seq_wp_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(seq_wp_file.path(), serde_json::to_vec(&seq_wp_def).unwrap()).unwrap();
        let seq_wp_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(seq_wp_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(seq_wp_tok, StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [1u32, 2, 7].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "mid ");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![3..3]
        );

        // 15. Sparse Tiktoken parity with dense incremental decoder: [5 (EOS), 3, 0] -> " éa", stop 0..3.
        let model = "YQ== 0\nYg== 1\nww== 2\nqQ== 3\n77+9 4\nIMM= 5\n";
        let dense_dir = tempfile::tempdir().unwrap();
        std::fs::write(dense_dir.path().join("tiktoken.model"), model).unwrap();
        std::fs::write(
            dense_dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {"6": {"content": "[EOS]", "special": true}}}"#,
        )
        .unwrap();
        let sparse_dir = tempfile::tempdir().unwrap();
        std::fs::write(sparse_dir.path().join("tiktoken.model"), model).unwrap();
        std::fs::write(
            sparse_dir.path().join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {"6": {"content": "[EOS]", "special": true}, "100000000": {"content": "[FAR]", "special": true}}}"#,
        )
        .unwrap();
        let dense_tok: Arc<dyn crate::traits::Tokenizer> =
            Arc::new(crate::TiktokenTokenizer::from_dir(dense_dir.path()).unwrap());
        let sparse_tok: Arc<dyn crate::traits::Tokenizer> =
            Arc::new(crate::TiktokenTokenizer::from_dir(sparse_dir.path()).unwrap());
        assert!(dense_tok.incremental_decoder(false).is_some());
        assert!(sparse_tok.incremental_decoder(false).is_none());
        assert!(
            sparse_tok
                .decode_window_owners(&crate::traits::WindowOwnersQuery {
                    ids: &[7],
                    prefix_index: 0,
                    prefix: "",
                    emitted: "",
                    skip_special_tokens: false,
                    finish: None,
                    query_boundaries: None,
                })
                .is_none(),
            "sparse Tiktoken decode_window_owners must return None on unknown IDs instead of panicking"
        );
        for tok in [dense_tok, sparse_tok] {
            let mut dec = StopSequenceDecoder::new(tok, StopSequenceConfig::default(), false);
            let mut out = String::new();
            for (idx, &id) in [5u32, 3, 0].iter().enumerate() {
                dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                    .unwrap();
            }
            assert_eq!(out, " éa");
            assert_eq!(
                dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
                vec![0..3]
            );
        }

        // 16. Finish truncation populates pending_dense for all original pending boundaries (0..=4).
        let cut_owners = cut_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &[241, 193, 191, 197],
                prefix_index: 0,
                prefix: "",
                emitted: "\u{FFFD}",
                skip_special_tokens: true,
                finish: Some(true),
                query_boundaries: None,
            })
            .expect("cut owners");
        assert_eq!(cut_owners.pending_dense, vec![0, 1, 2, 3, 3]);

        // 17. Skipped EOS inside multibyte char matches between ByteLevel and Sequence([ByteLevel, Fuse]).
        for decoder_json in [
            serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}),
            serde_json::json!({
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    {"type": "Fuse"}
                ]
            }),
        ] {
            let def = serde_json::json!({
                "version": "1.0",
                "added_tokens": [{"id": 2, "content": "<eos>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}],
                "model": {
                    "type": "BPE",
                    "vocab": {"\u{00C3}": 0, "<eos>": 2, "\u{00A9}h": 3},
                    "merges": []
                },
                "decoder": decoder_json
            });
            let f = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(f.path(), serde_json::to_vec(&def).unwrap()).unwrap();
            let tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
                crate::HuggingFaceTokenizer::from_file(f.path().to_str().unwrap()).unwrap(),
            );
            let mut dec = StopSequenceDecoder::new(tok, StopSequenceConfig::default(), true);
            let mut out = String::new();
            for (idx, &id) in [0u32, 2, 3].iter().enumerate() {
                dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                    .unwrap();
            }
            assert_eq!(out, "éh");
            assert_eq!(
                dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
                vec![0..2]
            );
        }

        // 18. CTC duplicate elimination keeps first occurrence's ownership: [4, 2 (EOS), 4, 6] -> 6..6.
        let ctc_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "mid": 1, "[S]": 2, "end\u{FFFD}": 4, "tail": 6}
            },
            "decoder": {"type": "CTC", "pad_token": "<pad>", "word_delimiter_token": "|", "cleanup": true}
        });
        let ctc_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(ctc_file.path(), serde_json::to_vec(&ctc_def).unwrap()).unwrap();
        let ctc_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(ctc_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(ctc_tok, StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [4u32, 2, 4, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "end\u{FFFD}tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![6..6]
        );

        // 19. Zero-width regex probes stay linear: 0 probes inside one token, O(1) bytes per
        //     cross-token boundary (`a`, `d`, `a`, `d`, ...).
        let mut zw_long_vocab = serde_json::Map::new();
        zw_long_vocab.insert("[UNK]".into(), serde_json::json!(0));
        zw_long_vocab.insert("a".into(), serde_json::json!(1));
        zw_long_vocab.insert("d".into(), serde_json::json!(2));
        zw_long_vocab.insert("\u{FFFD}".into(), serde_json::json!(257));
        zw_long_vocab.insert("ad".repeat(2000), serde_json::json!(260));
        let zw_long_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": zw_long_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?=d)"}, "content": "+"}
                ]
            }
        });
        let zw_long_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            zw_long_file.path(),
            serde_json::to_vec(&zw_long_def).unwrap(),
        )
        .unwrap();
        let zw_long_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(zw_long_file.path().to_str().unwrap()).unwrap(),
        );
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let mut dec =
            StopSequenceDecoder::new(zw_long_tok.clone(), StopSequenceConfig::default(), false);
        let mut out = String::new();
        dec.process_token_into_tracking(257, &mut out, true, None)
            .unwrap();
        dec.process_token_into_tracking(260, &mut out, false, None)
            .unwrap();
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        assert_eq!(out.len(), 3 + 2000 * 3);
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..3]
        );
        assert_eq!(
            probes_after - probes_before,
            0,
            "same-owner insertions must skip regex boundary probes"
        );
        assert_eq!(renders_after - renders_before, 0);

        let mut split_ids = vec![257u32];
        for _ in 0..500 {
            split_ids.push(1);
            split_ids.push(2);
        }
        let split_expected = format!("\u{FFFD}{}", "a+d".repeat(500));
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let split_owners = zw_long_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &split_ids,
                prefix_index: 0,
                prefix: "",
                emitted: &split_expected,
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("split owners");
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        assert_eq!(split_owners.byte_owners.len(), split_expected.len());
        assert_eq!(probes_after - probes_before, 500);
        assert_eq!(renders_after - renders_before, 500);
        for k in 0..500 {
            assert_eq!(
                split_owners.byte_owners[4 + 3 * k],
                split_owners.byte_owners[5 + 3 * k],
                "the `+` before each `d` renders only with that `d`, so it belongs to it"
            );
        }

        let mixed_lb_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": zw_long_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?<=x)|(?=d)|\\s+"}, "content": "+"}
                ]
            }
        });
        let mixed_lb_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            mixed_lb_file.path(),
            serde_json::to_vec(&mixed_lb_def).unwrap(),
        )
        .unwrap();
        let mixed_lb_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(mixed_lb_file.path().to_str().unwrap()).unwrap(),
        );
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let mixed_owners = mixed_lb_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &split_ids,
                prefix_index: 0,
                prefix: "",
                emitted: &split_expected,
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("mixed lookbehind split owners");
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        assert_eq!(mixed_owners.byte_owners, split_owners.byte_owners);
        assert_eq!(probes_after - probes_before, 500);
        assert_eq!(renders_after - renders_before, 500);

        let keep_out_split_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": zw_long_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?=d)|\\s+\\K"}, "content": "+"}
                ]
            }
        });
        let keep_out_split_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            keep_out_split_file.path(),
            serde_json::to_vec(&keep_out_split_def).unwrap(),
        )
        .unwrap();
        let keep_out_split_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(keep_out_split_file.path().to_str().unwrap())
                .unwrap(),
        );
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let keep_out_split_owners = keep_out_split_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &split_ids,
                prefix_index: 0,
                prefix: "",
                emitted: &split_expected,
                skip_special_tokens: false,
                finish: None,
                query_boundaries: Some(&[0, 1]),
            })
            .expect("keep_out split owners");
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        assert_eq!(
            keep_out_split_owners.byte_owners.len(),
            split_expected.len()
        );
        assert_eq!(
            probes_after - probes_before,
            0,
            "query_boundaries must skip keep-out probes on non-query split boundaries"
        );
        assert_eq!(renders_after - renders_before, 0);
        let keep_out_full_owners = keep_out_split_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &split_ids,
                prefix_index: 0,
                prefix: "",
                emitted: &split_expected,
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("keep_out full owners");
        for cut in [0usize, 1usize] {
            let start_filtered = keep_out_split_owners
                .byte_owners
                .partition_point(|&(_, end)| (end as usize) <= cut);
            let start_full = keep_out_full_owners
                .byte_owners
                .partition_point(|&(_, end)| (end as usize) <= cut);
            let end_filtered = keep_out_split_owners
                .byte_owners
                .partition_point(|&(start, _)| (start as usize) < cut);
            let end_full = keep_out_full_owners
                .byte_owners
                .partition_point(|&(start, _)| (start as usize) < cut);
            assert_eq!(start_filtered, start_full);
            assert_eq!(end_filtered, end_full);
        }

        // Standalone word boundary `\b` with every cut queried: one probe per cross-token insertion,
        // each resolved against a single left-side render of its boundary.
        let wb_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "-a": 1, "-": 2}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "\\b"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let wb_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(wb_file.path(), serde_json::to_vec(&wb_def).unwrap()).unwrap();
        let wb_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(wb_file.path().to_str().unwrap()).unwrap(),
        );
        let mut wb_ids = vec![1u32; 500];
        wb_ids.push(2);
        let wb_cuts: Vec<usize> = (0..=wb_ids.len()).collect();
        let wb_expected = format!("{}-", "-\u{FFFD}a\u{FFFD}".repeat(500));
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let wb_owners = wb_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &wb_ids,
                prefix_index: 0,
                prefix: "",
                emitted: &wb_expected,
                skip_special_tokens: false,
                finish: None,
                query_boundaries: Some(&wb_cuts),
            })
            .expect("word boundary owners");
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        assert_eq!(wb_owners.byte_owners.len(), wb_expected.len());
        assert_eq!(probes_after - probes_before, 500);
        assert_eq!(renders_after - renders_before, 500);
        assert_eq!(wb_owners.byte_owners[0..8], [(0, 1); 8]);
        assert_eq!(wb_owners.byte_owners[8..16], [(1, 2); 8]);

        // 20. Extended-mode regex comment `(?x)z # comment` keeps provenance tracking active.
        let comment_re_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": {"\u{00C3}": 0, "\u{00A9}h": 3},
                "merges": []
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?x)z # comment"}, "content": ""}
                ]
            }
        });
        let comment_re_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            comment_re_file.path(),
            serde_json::to_vec(&comment_re_def).unwrap(),
        )
        .unwrap();
        let comment_re_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(comment_re_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(comment_re_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [0u32, 3].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "éh");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..2]
        );

        // 21. Regex matching empty input (`\A|(?=d)`) attributes second `+` to following token.
        let empty_alt_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "\\A|(?=d)"}, "content": "+"}
                ]
            }
        });
        let empty_alt_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            empty_alt_file.path(),
            serde_json::to_vec(&empty_alt_def).unwrap(),
        )
        .unwrap();
        let empty_alt_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(empty_alt_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(empty_alt_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [257u32, 260].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "+\u{FFFD}+de");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..4]
        );

        // 22. WordPiece cleanup `" ' " -> "'"` keeps apostrophe's owner across skipped EOS.
        let wp_clean_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "I": 1, "[S]": 2, " ": 3, "' m": 4}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "WordPiece", "prefix": "##", "cleanup": true},
                    {"type": "Strip", "content": " ", "start": 0, "stop": 1}
                ]
            }
        });
        let wp_clean_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            wp_clean_file.path(),
            serde_json::to_vec(&wp_clean_def).unwrap(),
        )
        .unwrap();
        let wp_clean_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(wp_clean_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(wp_clean_tok, StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [1u32, 3, 2, 4].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 2, None)
                .unwrap();
        }
        assert_eq!(out, "I'm");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![1..1]
        );

        // 23. Keep-out regex `mid\K` preserves full left context; `mid\K(?=t)` stays with right.
        let keep_out_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "mid\\K"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let keep_out_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            keep_out_file.path(),
            serde_json::to_vec(&keep_out_def).unwrap(),
        )
        .unwrap();
        let keep_out_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(keep_out_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(keep_out_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "mid\u{FFFD}tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..6]
        );

        let keep_out_la_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "mid\\K(?=t)"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let keep_out_la_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            keep_out_la_file.path(),
            serde_json::to_vec(&keep_out_la_def).unwrap(),
        )
        .unwrap();
        let keep_out_la_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(keep_out_la_file.path().to_str().unwrap())
                .unwrap(),
        );
        let keep_out_la_owners = keep_out_la_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &[1, 6],
                prefix_index: 0,
                prefix: "",
                emitted: "mid\u{FFFD}tail",
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("keep_out_la owners");
        assert_eq!(keep_out_la_owners.byte_owners[0..3], [(0, 1); 3]);
        assert_eq!(keep_out_la_owners.byte_owners[3..6], [(1, 2); 3]);

        // 24. Lookbehind with consuming suffix `(?<!.)d?|(?=d)` keeps second `+` with continuation.
        let lb_opt_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?<!.)d?|(?=d)"}, "content": "+"}
                ]
            }
        });
        let lb_opt_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(lb_opt_file.path(), serde_json::to_vec(&lb_opt_def).unwrap()).unwrap();
        let lb_opt_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(lb_opt_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(lb_opt_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [257u32, 260].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "+\u{FFFD}+de");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..4]
        );

        // 25. Two-sided lookaround `(?<=\u{FFFD})(?=d)` needs both sides, so `+` belongs to continuation.
        let two_sided_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?<=\u{FFFD})(?=d)"}, "content": "+"}
                ]
            }
        });
        let two_sided_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            two_sided_file.path(),
            serde_json::to_vec(&two_sided_def).unwrap(),
        )
        .unwrap();
        let two_sided_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(two_sided_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(two_sided_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [257u32, 260].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "\u{FFFD}+de");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..3]
        );

        let lb_only_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": strip_x_vocab},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?<=\u{FFFD})"}, "content": "+"}
                ]
            }
        });
        let lb_only_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            lb_only_file.path(),
            serde_json::to_vec(&lb_only_def).unwrap(),
        )
        .unwrap();
        let lb_only_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(lb_only_file.path().to_str().unwrap()).unwrap(),
        );
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let lb_only_owners = lb_only_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &[257, 260],
                prefix_index: 0,
                prefix: "",
                emitted: "\u{FFFD}+de",
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("lb_only owners");
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        assert_eq!(probes_after - probes_before, 1);
        assert_eq!(renders_after - renders_before, 1);
        assert_eq!(lb_only_owners.byte_owners[0..4], [(0, 1); 4]);
        assert_eq!(lb_only_owners.byte_owners[4..6], [(1, 2); 2]);

        // 26. Alternation `e|end.\K|(?=t)` preserves winning `e` match instead of end-anchored `\K`.
        let keep_out_alt_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "e|end.\\K|(?=t)"}, "content": "+"}
                ]
            }
        });
        let keep_out_alt_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            keep_out_alt_file.path(),
            serde_json::to_vec(&keep_out_alt_def).unwrap(),
        )
        .unwrap();
        let keep_out_alt_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(keep_out_alt_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(keep_out_alt_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [4u32, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "+nd\u{FFFD}+tail"); // codespell:ignore nd
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..6]
        );

        // 27. Match-start anchor `(?=d)|(?<=d)\G` keeps iterator cursor so EOS owns both `\u{FFFD}`.
        let match_anchor_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?=d)|(?<=d)\\G"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let match_anchor_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            match_anchor_file.path(),
            serde_json::to_vec(&match_anchor_def).unwrap(),
        )
        .unwrap();
        let match_anchor_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(match_anchor_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(match_anchor_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "mi\u{FFFD}d\u{FFFD}tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..9]
        );

        // 28. Lookahead-uncovered consuming match `(?=ab)|a|(?<=a)` verifies hit on full prefix.
        let la_uncover_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "a": 1, "b": 2}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?=ab)|a|(?<=a)"}, "content": "+"}
                ]
            }
        });
        let la_uncover_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            la_uncover_file.path(),
            serde_json::to_vec(&la_uncover_def).unwrap(),
        )
        .unwrap();
        let la_uncover_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(la_uncover_file.path().to_str().unwrap())
                .unwrap(),
        );
        let la_uncover_owners = la_uncover_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &[1, 2],
                prefix_index: 0,
                prefix: "",
                emitted: "+a+b",
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("la_uncover owners");
        assert_eq!(la_uncover_owners.byte_owners[0..2], [(0, 1); 2]);
        assert_eq!(la_uncover_owners.byte_owners[2..4], [(1, 2); 2]);

        // 29. Chained regex replacements replay preceding stages on the token prefix so
        // `Replace(/m(?=id$)/, "\u{FFFD}") -> Replace(/mi(?=d$)|m|id\K/, "\u{FFFD}")` keeps
        // the trailing `\u{FFFD}` with EOS (`0..8`) instead of leaking it into continuation.
        let chained_re_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "m(?=id$)"}, "content": "\u{FFFD}"},
                    {"type": "Replace", "pattern": {"Regex": "mi(?=d$)|m|id\\K"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let chained_re_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            chained_re_file.path(),
            serde_json::to_vec(&chained_re_def).unwrap(),
        )
        .unwrap();
        let chained_re_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(chained_re_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(chained_re_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "\u{FFFD}id\u{FFFD}tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..8]
        );

        // 30. Lengthened prefix replay `Replace(/mid$/, "mid\u{FFFD}") -> Replace(/mid\K/, "+")`
        // matches the insertion at byte 3 (`mid+`) instead of requiring end-of-replayed-text.
        let lengthen_re_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "mid$"}, "content": "mid\u{FFFD}"},
                    {"type": "Replace", "pattern": {"Regex": "mid\\K"}, "content": "+"}
                ]
            }
        });
        let lengthen_re_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            lengthen_re_file.path(),
            serde_json::to_vec(&lengthen_re_def).unwrap(),
        )
        .unwrap();
        let lengthen_re_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(lengthen_re_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec =
            StopSequenceDecoder::new(lengthen_re_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "mid+tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..4]
        );

        // 31. Intermediate Replace stages keep exact owners whenever a later Replace may replay.
        let inter_cut_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "mid\\K"}, "content": "x"},
                    {"type": "Replace", "pattern": {"String": "end\u{FFFD}tail"}, "content": "tail"},
                    {"type": "Replace", "pattern": {"Regex": "x\\K"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let inter_cut_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            inter_cut_file.path(),
            serde_json::to_vec(&inter_cut_def).unwrap(),
        )
        .unwrap();
        let inter_cut_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(inter_cut_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(inter_cut_tok, StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [1u32, 4, 2, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 2, None)
                .unwrap();
        }
        assert_eq!(out, "midx\u{FFFD}tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![7..7]
        );

        // 32. Replay selects pieces by source range and treats a CTC-removed piece as absent.
        let ctc_drop_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "p": 1, "<0x61>": 2, "<0x62>": 3}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Replace", "pattern": {"Regex": "a$"}, "content": "<pad>"},
                    {"type": "CTC", "pad_token": "<pad>", "word_delimiter_token": "|", "cleanup": false},
                    {"type": "Replace", "pattern": {"Regex": "p\\K|(?=b)"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let ctc_drop_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            ctc_drop_file.path(),
            serde_json::to_vec(&ctc_drop_def).unwrap(),
        )
        .unwrap();
        let ctc_drop_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(ctc_drop_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(ctc_drop_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 2, 3].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "p\u{FFFD}a\u{FFFD}b");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![4..5]
        );

        // 33. Four chained Replace(/(?=a)|$/, "\u{FFFD}") stages over 512 held, marked `a` tokens
        // resolve in one tagged run plus at most one left-side render per boundary (no reruns).
        let deep_chain_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "a": 1}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?=a)|$"}, "content": "\u{FFFD}"},
                    {"type": "Replace", "pattern": {"Regex": "(?=a)|$"}, "content": "\u{FFFD}"},
                    {"type": "Replace", "pattern": {"Regex": "(?=a)|$"}, "content": "\u{FFFD}"},
                    {"type": "Replace", "pattern": {"Regex": "(?=a)|$"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let deep_chain_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            deep_chain_file.path(),
            serde_json::to_vec(&deep_chain_def).unwrap(),
        )
        .unwrap();
        let deep_chain_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(deep_chain_file.path().to_str().unwrap())
                .unwrap(),
        );
        let reruns_before = crate::tracked_decode::zero_width_reruns();
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let mut dec =
            StopSequenceDecoder::new(deep_chain_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for _ in 0..512 {
            dec.process_token_into_tracking(1, &mut out, true, None)
                .unwrap();
        }
        dec.finish_into(&mut out).unwrap();
        let reruns_after = crate::tracked_decode::zero_width_reruns();
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        let ranges: Vec<_> = dec.drain_resolved_stop_ranges().collect();
        assert_eq!(ranges.len(), 512);
        assert_eq!(ranges[0], 0..25);
        assert_eq!(ranges[1], 25..38);
        assert_eq!(ranges[511].end, out.len());
        assert_eq!(reruns_after - reruns_before, 0);
        assert!(
            probes_after - probes_before <= 512 * 4,
            "expected at most one probe per stage and boundary, got {}",
            probes_after - probes_before
        );
        assert!(
            renders_after - renders_before <= 512,
            "expected at most one left-side render per boundary, got {}",
            renders_after - renders_before
        );

        // 34. A character spanning EOS and the next token (`é`, owned by both) leaves an insertion
        //     only the continuation triggers to the continuation: `[0 (EOS), 3]` -> `é+h`, stop 0..2.
        let span_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": {"\u{00C3}": 0, "\u{00A9}h": 3},
                "merges": []
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"String": "z"}, "content": "q"},
                    {"type": "Replace", "pattern": {"Regex": "(?=h)"}, "content": "+"}
                ]
            }
        });
        let span_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(span_file.path(), serde_json::to_vec(&span_def).unwrap()).unwrap();
        let span_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(span_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(span_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [0u32, 3].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "é+h");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..2]
        );

        let mid_tail_vocab = serde_json::json!({
            "##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7
        });
        let mid_tail_tok = |decoders: serde_json::Value| -> Arc<dyn crate::traits::Tokenizer> {
            let def = serde_json::json!({
                "version": "1.0",
                "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
                "model": {
                    "type": "WordPiece",
                    "unk_token": "[UNK]",
                    "continuing_subword_prefix": "##",
                    "max_input_chars_per_word": 100,
                    "vocab": mid_tail_vocab.clone()
                },
                "decoder": {"type": "Sequence", "decoders": decoders}
            });
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), serde_json::to_vec(&def).unwrap()).unwrap();
            Arc::new(crate::HuggingFaceTokenizer::from_file(file.path().to_str().unwrap()).unwrap())
        };

        // 35. A later stage that normalizes earlier text (`Mid` -> `mid`) still credits EOS with the
        //     insertion it renders alone (`mid\u{FFFD}`): stop 0..6.
        let normalize_tok = mid_tail_tok(serde_json::json!([
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "mid$"}, "content": "Mid"},
            {"type": "Replace", "pattern": {"Regex": "(?<=id)"}, "content": "\u{FFFD}"},
            {"type": "Replace", "pattern": {"String": "M"}, "content": "m"}
        ]));
        let mut dec = StopSequenceDecoder::new(normalize_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        assert_eq!(out, "mid\u{FFFD}tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..6]
        );

        // 36. CTC drops EOS's duplicate `aX`, so EOS alone renders nothing new: the `+` before `b`
        //     belongs to the continuation, and only EOS's `a` is in its stop (3..4).
        let ctc_dup_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "aX": 1, "<0x61>": 2, "<0x62>": 3}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "Replace", "pattern": {"Regex": "a$"}, "content": "aX"},
                    {"type": "CTC", "pad_token": "<pad>", "word_delimiter_token": "|", "cleanup": false},
                    {"type": "Replace", "pattern": {"Regex": "(?=[Xb])"}, "content": "+"}
                ]
            }
        });
        let ctc_dup_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            ctc_dup_file.path(),
            serde_json::to_vec(&ctc_dup_def).unwrap(),
        )
        .unwrap();
        let ctc_dup_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(ctc_dup_file.path().to_str().unwrap()).unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(ctc_dup_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 2, 3].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "a+Xa+b");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![3..4]
        );

        // 37. Pieces that merge only on release (`b</w>` becomes `<0x62>` and joins a byte run)
        //     still credit EOS with the `b\K` insertion it renders alone (`ab\u{FFFD}`): stop 1..5.
        let bpe_merge_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "<0x61>": 1, "b</w>": 2, "<0x63>": 3}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "BPEDecoder", "suffix": "</w>"},
                    {"type": "Replace", "pattern": {"String": "b "}, "content": "<0x62>"},
                    {"type": "ByteFallback"},
                    {"type": "Replace", "pattern": {"Regex": "b\\K"}, "content": "\u{FFFD}"}
                ]
            }
        });
        let bpe_merge_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            bpe_merge_file.path(),
            serde_json::to_vec(&bpe_merge_def).unwrap(),
        )
        .unwrap();
        let bpe_merge_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(bpe_merge_file.path().to_str().unwrap())
                .unwrap(),
        );
        let mut dec = StopSequenceDecoder::new(bpe_merge_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 2, 3].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "ab\u{FFFD}c");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![1..5]
        );

        // 38. Sparse queries stay linear behind a trailing literal Replace: only the two insertions
        //     at the queried EOS boundary are probed, sharing one left-side render.
        let sparse_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "a": 1, "b": 2}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "(?=a)|$"}, "content": "\u{FFFD}"},
                    {"type": "Replace", "pattern": {"Regex": "(?=a)|$"}, "content": "\u{FFFD}"},
                    {"type": "Replace", "pattern": {"String": "z"}, "content": "q"}
                ]
            }
        });
        let sparse_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(sparse_file.path(), serde_json::to_vec(&sparse_def).unwrap()).unwrap();
        let sparse_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(sparse_file.path().to_str().unwrap()).unwrap(),
        );
        let mut sparse_ids = vec![2u32];
        sparse_ids.extend(std::iter::repeat_n(1u32, 511));
        let sparse_expected = format!("b{}\u{FFFD}\u{FFFD}", "\u{FFFD}\u{FFFD}a".repeat(511));
        let (probes_before, renders_before) = crate::tracked_decode::zero_width_probe_stats();
        let sparse_owners = sparse_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &sparse_ids,
                prefix_index: 0,
                prefix: "",
                emitted: &sparse_expected,
                skip_special_tokens: false,
                finish: Some(true),
                query_boundaries: Some(&[0, 1]),
            })
            .expect("sparse owners");
        let (probes_after, renders_after) = crate::tracked_decode::zero_width_probe_stats();
        assert_eq!(probes_after - probes_before, 2);
        assert_eq!(renders_after - renders_before, 1);
        assert_eq!(sparse_owners.byte_owners[0..7], [(0, 1); 7]);
        assert_eq!(sparse_owners.byte_owners[7], (1, 2));

        // 39. A later consuming Replace that merges an insertion with a neighbor (`+t` -> `T`,
        //     `d+` -> `D`) is decided by rerunning the chain, still against the left-side render.
        let reruns_before = crate::tracked_decode::zero_width_reruns();
        let merge_right_tok = mid_tail_tok(serde_json::json!([
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "(?=t)"}, "content": "+"},
            {"type": "Replace", "pattern": {"String": "+t"}, "content": "T"}
        ]));
        let merge_right = merge_right_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &[1, 6],
                prefix_index: 0,
                prefix: "",
                emitted: "midTail",
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("merge_right owners");
        assert_eq!(merge_right.byte_owners[0..3], [(0, 1); 3]);
        assert_eq!(merge_right.byte_owners[3], (1, 2));
        let merge_left_tok = mid_tail_tok(serde_json::json!([
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "mid\\K"}, "content": "+"},
            {"type": "Replace", "pattern": {"String": "d+"}, "content": "D"}
        ]));
        let merge_left = merge_left_tok
            .decode_window_owners(&crate::traits::WindowOwnersQuery {
                ids: &[1, 6],
                prefix_index: 0,
                prefix: "",
                emitted: "miDtail",
                skip_special_tokens: false,
                finish: None,
                query_boundaries: None,
            })
            .expect("merge_left owners");
        assert_eq!(merge_left.byte_owners[0..3], [(0, 1); 3]);
        assert_eq!(merge_left.byte_owners[3], (1, 2));
        assert_eq!(
            crate::tracked_decode::zero_width_reruns() - reruns_before,
            2
        );

        // 40. An unchecked insertion (`X`, between `b` and `c`) that is the right neighbor of a
        //     checked one (`Y`) is resolved exactly before it sets `Y`'s render boundary, so sparse
        //     cuts give the same EOS boundaries as the unfiltered run.
        let neighbor_def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "a": 1, "b": 2, "c": 3}
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"Regex": "b\\K"}, "content": "X"},
                    {"type": "Replace", "pattern": {"String": "b"}, "content": ""},
                    {"type": "Replace", "pattern": {"Regex": "(?=X)"}, "content": "Y"}
                ]
            }
        });
        let neighbor_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            neighbor_file.path(),
            serde_json::to_vec(&neighbor_def).unwrap(),
        )
        .unwrap();
        let neighbor_tok: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::HuggingFaceTokenizer::from_file(neighbor_file.path().to_str().unwrap()).unwrap(),
        );
        let neighbor_owners = |query_boundaries: Option<&[usize]>| {
            neighbor_tok
                .decode_window_owners(&crate::traits::WindowOwnersQuery {
                    ids: &[1, 2, 3],
                    prefix_index: 0,
                    prefix: "",
                    emitted: "aYXc",
                    skip_special_tokens: false,
                    finish: None,
                    query_boundaries,
                })
                .expect("neighbor owners")
                .byte_owners
        };
        let sparse = neighbor_owners(Some(&[0, 1]));
        let full = neighbor_owners(None);
        assert_eq!(full, vec![(0, 1), (1, 2), (1, 2), (2, 3)]);
        for cut in [0usize, 1] {
            assert_eq!(
                sparse.partition_point(|&(_, end)| (end as usize) <= cut),
                full.partition_point(|&(_, end)| (end as usize) <= cut)
            );
            assert_eq!(
                sparse.partition_point(|&(start, _)| (start as usize) < cut),
                full.partition_point(|&(start, _)| (start as usize) < cut)
            );
        }

        // 41. Streamed with a skipped EOS: `[end\u{FFFD}, [S] (EOS), mid, end\u{FFFD}, tail]` keeps
        //     the `+` that only the continuation renders on the continuation side (stop 6..6).
        let skipped_neighbor_tok = mid_tail_tok(serde_json::json!([
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "mid\\K"}, "content": "x\u{FFFD}"},
            {"type": "Replace", "pattern": {"String": "mid"}, "content": ""},
            {"type": "Replace", "pattern": {"Regex": "(?=x)"}, "content": "+"}
        ]));
        let mut dec =
            StopSequenceDecoder::new(skipped_neighbor_tok, StopSequenceConfig::default(), true);
        let mut out = String::new();
        for (idx, &id) in [4u32, 2, 1, 4, 6].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 1, None)
                .unwrap();
        }
        assert_eq!(out, "end\u{FFFD}+x\u{FFFD}end\u{FFFD}tail");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![6..6]
        );

        // 42. Tokens a decoder deletes between an insertion's neighbors (`end\u{FFFD}tail`) stay out
        //     of its render: EOS alone renders `mid+\u{FFFD}`, so its stop keeps `+\u{FFFD}` (0..7).
        let gap_tok = mid_tail_tok(serde_json::json!([
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "(?<=tail)"}, "content": "X\u{FFFD}"},
            {"type": "Replace", "pattern": {"String": "end\u{FFFD}tail"}, "content": ""},
            {"type": "Replace", "pattern": {"String": "mide"}, "content": "Mide"}, // codespell:ignore mide
            {"type": "Replace", "pattern": {"Regex": "(?<=id)"}, "content": "+\u{FFFD}"}
        ]));
        let mut dec = StopSequenceDecoder::new(gap_tok, StopSequenceConfig::default(), false);
        let mut out = String::new();
        for (idx, &id) in [1u32, 4, 6, 4].iter().enumerate() {
            dec.process_token_into_tracking(id, &mut out, idx == 0, None)
                .unwrap();
        }
        dec.finish_into(&mut out).unwrap();
        assert_eq!(out, "mid+\u{FFFD}X\u{FFFD}end\u{FFFD}");
        assert_eq!(
            dec.drain_resolved_stop_ranges().collect::<Vec<_>>(),
            vec![0..7]
        );
    }
}
