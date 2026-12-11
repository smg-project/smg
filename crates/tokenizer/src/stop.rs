use std::{collections::HashSet, ops::Range, sync::Arc};

use aho_corasick::{AhoCorasick, AhoCorasickKind, Input};
use anyhow::Result;

use crate::{
    sequence::Sequence,
    traits::{self, TokenIdType},
};

/// Output from the sequence decoder
#[derive(Debug, Clone, PartialEq)]
pub enum SequenceDecoderOutput {
    /// Normal text output
    Text(String),
    /// Text is being held due to partial stop sequence match
    Held,
    /// Stop sequence matched (hidden - not included in output)
    Stopped,
    /// Stop sequence matched with text (visible - included in output)
    StoppedWithText(String),
}

/// What [`StopSequenceDecoder::process_token_into`] did with a token: the
/// cases of [`SequenceDecoderOutput`] without the text, which went to the
/// caller's buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceDecoderStep {
    /// Text was appended to the buffer.
    Text,
    /// Nothing was appended: the token's text is held as a possible stop
    /// sequence, or completes no character yet.
    Held,
    /// A stop matched; nothing was appended for it (a hidden stop).
    Stopped,
    /// A stop matched, with text appended: what came before a hidden stop,
    /// or a visible stop with its text.
    StoppedWithText,
}

impl SequenceDecoderStep {
    /// Whether a stop matched on this token.
    pub fn stopped(self) -> bool {
        matches!(self, Self::Stopped | Self::StoppedWithText)
    }

    /// The owned form, with the text the step appended.
    fn with_text(self, text: String) -> SequenceDecoderOutput {
        match self {
            Self::Text => SequenceDecoderOutput::Text(text),
            Self::Held => SequenceDecoderOutput::Held,
            Self::Stopped => SequenceDecoderOutput::Stopped,
            Self::StoppedWithText => SequenceDecoderOutput::StoppedWithText(text),
        }
    }
}

/// Configuration for stop sequences
#[derive(Debug, Clone, Default)]
pub struct StopSequenceConfig {
    /// Token IDs that trigger a stop
    pub stop_tokens: HashSet<TokenIdType>,
    /// String sequences that trigger a stop
    pub stop_sequences: Vec<String>,
    /// Token IDs for visible stops (included in output)
    pub visible_stop_tokens: HashSet<TokenIdType>,
    /// String sequences for visible stops (included in output)
    pub visible_stop_sequences: Vec<String>,
}

impl StopSequenceConfig {
    /// Builder pattern - add a stop token
    pub fn with_stop_token(mut self, token_id: TokenIdType) -> Self {
        self.stop_tokens.insert(token_id);
        self
    }

    /// Builder pattern - add a stop sequence
    pub fn with_stop_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.stop_sequences.push(sequence.into());
        self
    }

    /// Builder pattern - add a visible stop token
    pub fn with_visible_stop_token(mut self, token_id: TokenIdType) -> Self {
        self.visible_stop_tokens.insert(token_id);
        self
    }

    /// Builder pattern - add a visible stop sequence
    pub fn with_visible_stop_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.visible_stop_sequences.push(sequence.into());
        self
    }
}

/// What a request's stop parameters compile to: the string stops' automaton with the boundary
/// between its hidden and visible patterns, the patterns the jail's partial-match check reads,
/// and the stop token ids sorted for the check per token. Built once per request
/// ([`StopRules::new`]) and copied into each of its choices' decoders
/// ([`StopSequenceDecoder::with_rules`]): a copy allocates nothing, since the patterns and the
/// automaton share their tables behind reference counts and the ids live inline or behind one
/// more; the automaton's build and the ids' sort are paid once.
#[derive(Clone, Debug)]
pub struct StopRules {
    /// Index boundary: patterns [0..visible_boundary_idx) are hidden,
    /// patterns [visible_boundary_idx..) are visible
    visible_boundary_idx: usize,
    /// What the string stops are matched by, `None` without them, behind one
    /// shared pointer: held inline, the first bytes' bitmap took the
    /// gateway's per-request context, which holds a decoder, one allocator
    /// class up.
    matcher: Option<Arc<Matcher>>,
    /// The config's hidden stop token ids, sorted: every token is checked
    /// against them, and a search of a few sorted ids costs no hashing.
    hidden_stop_ids: StopIds,
    /// The config's visible stop token ids, sorted.
    visible_stop_ids: StopIds,
}

/// The matcher of the string stop sequences.
#[derive(Debug)]
struct Matcher {
    /// The stop sequences the automaton was built from, hidden then visible.
    patterns: Vec<String>,
    /// Aho-Corasick automaton for O(N) stop sequence matching
    automaton: AhoCorasick,
    /// The bytes a stop sequence begins with, one bit a byte value: text with
    /// none of them neither holds a stop sequence nor begins one.
    starts: [u64; 4],
}

impl StopRules {
    /// The rules of `config`: the automaton over its non-empty stop sequences,
    /// hidden first, and its stop token ids sorted.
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

/// The stop bytes in all up to which the automaton is the kind the library
/// chooses: for a few sequences a DFA, which holds about one row a stop byte,
/// each row as wide as the byte classes of the sequences rounded up to a power
/// of two (at most 256 entries). The stop lists of most requests are a few
/// short sequences, far under it.
const CHOSEN_KIND_STOP_BYTES: usize = 256;

/// The automaton over `patterns`: up to [`CHOSEN_KIND_STOP_BYTES`] in all,
/// the kind `AhoCorasick::new` chooses; past it, a contiguous NFA, whose size
/// follows the bytes of the patterns whatever byte values they hold. Where a
/// build runs out of state ids, the noncontiguous NFA is built, as the
/// automatic choice of the library builds it there. Every kind finds the same
/// matches.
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

/// Decoder that handles stop sequences
pub struct StopSequenceDecoder {
    /// Sequence for incremental decoding (replaces token_buffer + offsets)
    sequence: Sequence,
    /// The request's stop rules, this decoder's own copy ([`Self::with_rules`]).
    rules: StopRules,
    /// Buffer for partial matches (the "jail")
    jail_buffer: String,
    /// Whether we've stopped
    stopped: bool,
    /// The string stop sequence that triggered the stop, if any. Set only for
    /// string-sequence matches; token-level stops leave this `None`.
    matched_stop: Option<String>,
    /// Bytes decoded before string-stop buffering or filtering. Origins observed
    /// here remain valid when the jail releases their bytes on a later token.
    decoded_bytes: usize,
    /// Where the string stops rest, if anywhere
    /// ([`Self::rest_string_stops_between`]).
    rest: Option<Rest>,
}

/// The span of a stream over which a decoder's string stops rest: a thought,
/// behind the `open` token up to and with the `close` token, that only
/// whitespace stands ahead of since the stream's start or the last close. An
/// `open` token behind other text is text like any other.
#[derive(Clone, Copy, Debug)]
struct Rest {
    open: TokenIdType,
    close: TokenIdType,
    /// Whether the stream starts within the span, which a reset restores.
    starts_inside: bool,
    /// Whether the next token falls within the span.
    inside: bool,
    /// Whether an `open` token opens the span: at the stream's start, which a
    /// reset restores, and behind the close, until text other than
    /// whitespace is read.
    may_open: bool,
}

impl Rest {
    /// Whether `token_id` falls within the span; the span ends behind its close.
    /// An `open` token that opens it is not within it: its text, with any text
    /// the decoder released ahead of it, meets the string stops, and the span
    /// opens behind it.
    fn holds(&mut self, token_id: TokenIdType) -> bool {
        if self.inside {
            self.inside = token_id != self.close;
            self.may_open = !self.inside;
            return true;
        }
        if self.may_open && token_id == self.open {
            self.inside = true;
        }
        false
    }

    /// Notes the text of a token read outside the span: text other than
    /// whitespace ends the stretch where an `open` token opens the span.
    fn reads(&mut self, text: &str) {
        self.may_open &= text.chars().all(char::is_whitespace);
    }
}

impl StopSequenceDecoder {
    /// Create a new stop sequence decoder
    pub fn new(
        tokenizer: Arc<dyn traits::Tokenizer>,
        config: StopSequenceConfig,
        skip_special_tokens: bool,
    ) -> Self {
        Self::with_rules(tokenizer, StopRules::new(config), skip_special_tokens)
    }

    /// A decoder over `rules` built once for the request: a choice's decoder
    /// beside another choice's, with a decode state and a jail of its own and
    /// the request's automaton and stop ids copied, not rebuilt.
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

    /// [`Self::for_stop_matching`] over `rules` built once for the request: a
    /// choice's matcher beside another choice's, with a decode state of its own
    /// and the request's automaton and stop ids copied, not rebuilt.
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

    /// Resolve a vocabulary atom without changing the decoder's state.
    pub fn token_to_id(&self, text: &str) -> Option<TokenIdType> {
        self.sequence.tokenizer().token_to_id(text)
    }

    /// How many decode steps of this stream found the decoder had rewritten
    /// text already emitted and streamed a best-effort remainder instead.
    pub fn prefix_mismatches(&self) -> u32 {
        self.sequence.prefix_mismatches()
    }

    /// Tokens the incremental decoder currently holds in its window (the
    /// emitted prefix's tokens and the pending ones); a test of its bound.
    #[doc(hidden)]
    pub fn sequence_window_len(&self) -> usize {
        self.sequence.token_ids().len()
    }

    fn with_sequence(sequence: Sequence, rules: StopRules) -> Self {
        StopSequenceDecoder {
            sequence,
            rules,
            jail_buffer: String::new(),
            stopped: false,
            matched_stop: None,
            decoded_bytes: 0,
            rest: None,
        }
    }

    /// Lets the string stops rest between two token ids: behind `open` up to
    /// and with `close`, each token's text is released as it is decoded, with
    /// no string stop matched in it and none of it held, and behind `close` the
    /// string stops match again; the text of `open`, with any text the decoder
    /// released ahead of it, meets them. The span is a thought that only whitespace
    /// stands ahead of: it opens where the stream starts within it (`inside`,
    /// as [`reset`](Self::reset) restores it) or on an `open` token with no
    /// text but whitespace ahead of it since the stream's start or the last
    /// `close`; an `open` token behind other text, as where a call's arguments
    /// write it, is text like any other. Stop token ids end the stream
    /// wherever they stand, and a decoder without string stops is not changed.
    /// Said before the first token.
    pub fn rest_string_stops_between(
        &mut self,
        open: TokenIdType,
        close: TokenIdType,
        inside: bool,
    ) {
        self.rest = Some(Rest {
            open,
            close,
            starts_inside: inside,
            inside,
            may_open: true,
        });
    }

    /// Byte length of the longest suffix of the jail buffer that is a *proper*
    /// prefix of some stop sequence.
    ///
    /// That suffix is the only part of the buffer that can still grow into a stop
    /// sequence once more tokens arrive; everything before it can never take part
    /// in a match. A full-length match is excluded because the Aho-Corasick scan
    /// has already ruled one out by the time this runs.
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
            // Only proper prefixes count, and only ones longer than the best so far.
            let max_n = pat.len().saturating_sub(1).min(buf.len());
            for n in (longest + 1..=max_n).rev() {
                // Cheap necessary condition first: the prefix has to end on the
                // byte the buffer ends on, which skips most of the comparisons.
                if pat[n - 1] != last {
                    continue;
                }
                // A prefix ending mid-character would split a multi-byte codepoint
                // in the buffer, so only consider character-aligned prefixes.
                if pattern.is_char_boundary(n) && buf.ends_with(&pat[..n]) {
                    longest = n;
                    break;
                }
            }
        }
        longest
    }

    /// Process a single token: the text it releases, if any, as a string of
    /// its own. [`process_token_into`](Self::process_token_into) appends it
    /// to a buffer of the caller's instead.
    pub fn process_token(&mut self, token_id: TokenIdType) -> Result<SequenceDecoderOutput> {
        if !self.stopped
            && self.rules.matcher.is_none()
            && !self.rules.hidden_stop_ids.contains(token_id)
            && !self.rules.visible_stop_ids.contains(token_id)
        {
            // The common path of the appending form, in its owned shape: the
            // decoder's own string for the token (one exact allocation, as
            // before the appending form existed) rather than an empty string
            // grown by appending into it.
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

    /// Process a single token, appending the text it releases to `out`.
    ///
    /// Says what the token did (text released, held, a stop matched, a stop
    /// matched with text released before or with it); the text itself is in
    /// `out`, after what was there. A stream appends its tokens' text to one
    /// buffer this way, with no string per token. When the call fails, `out`
    /// is as it was: nothing is appended before the last step that can fail.
    pub fn process_token_into(
        &mut self,
        token_id: TokenIdType,
        out: &mut String,
    ) -> Result<SequenceDecoderStep> {
        self.process_token_into_with_origin(token_id, out, None)
            .map(|(step, _)| step)
    }

    /// Decode as [`Self::process_token_into`], observing an optional vocabulary
    /// atom supplied only for its actual token ID. Its range is measured before
    /// stop filtering, independently of the token-count spans a caller builds.
    /// A hidden stop never produces an origin. A string stop may hide a range;
    /// only ranges whose bytes are subsequently released can affect parsing.
    /// Coordinates describe one prefix through its first stop (or reset).
    /// `resume` deliberately does not re-emit matched bytes; a consumer that
    /// resumes must not reuse these as visible-output offsets without rebasing.
    /// The gateway's Symphony reader never resumes a stopped decoder.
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
            // The common path: no string stops and not a stop token, so the
            // decoded text goes out as it is, with no jail to run.
            let before = out.len();
            let step = if self.sequence.append_token_into(token_id, out)? {
                SequenceDecoderStep::Text
            } else {
                SequenceDecoderStep::Held
            };
            let origin = observe_atom(&mut self.decoded_bytes, &out[before..], atom);
            return Ok((step, origin));
        }
        // Under string stops: whether the token falls where they rest.
        let resting = self.rest.as_mut().is_some_and(|rest| rest.holds(token_id));
        if resting && !hidden_stop && !visible_stop {
            // The token's text goes out as it is, as under no string stops.
            // Text held as the start of a stop when the span opens, behind its
            // opener, can no longer grow into one: it goes out ahead of the
            // token's text.
            let before = out.len();
            let decoded = self.sequence.append_token_into(token_id, out)?;
            let origin = observe_atom(&mut self.decoded_bytes, &out[before..], atom);
            if self.jail_buffer.is_empty() {
                let step = if decoded {
                    SequenceDecoderStep::Text
                } else {
                    SequenceDecoderStep::Held
                };
                return Ok((step, origin));
            }
            out.insert_str(before, &self.jail_buffer);
            self.jail_buffer.clear();
            return Ok((SequenceDecoderStep::Text, origin));
        }
        if hidden_stop || visible_stop {
            // A stop token ends the stream for the text held before it, which
            // is released as the stream's end releases it (a character the
            // stop cut short as `Sequence::finish` renders it); a string stop
            // within that text takes precedence. The stop token itself never
            // goes through the decoder: a visible stop's own text is decoded
            // on its own first (the steps that can fail run before anything
            // is appended to `out`) and follows the held text.
            let stop_text = if visible_stop && !hidden_stop {
                Some(
                    self.sequence
                        .tokenizer()
                        .decode(&[token_id], self.sequence.skip_special_tokens())?,
                )
            } else {
                None
            };
            let before = out.len();
            let pending = self.sequence.finish()?;
            self.decoded_bytes += pending.len();
            self.jail_buffer.push_str(&pending);
            // Where the string stops rest, the held text is matched against none.
            let tail = if resting {
                self.flush_into(out)
            } else {
                self.release(out)
            };
            if self.stopped {
                return Ok((tail, None));
            }
            out.push_str(&self.jail_buffer);
            self.jail_buffer.clear();
            self.stopped = true;
            let origin = if let Some(stop_text) = stop_text {
                let origin = observe_atom(&mut self.decoded_bytes, &stop_text, atom);
                out.push_str(&stop_text);
                origin
            } else {
                None
            };
            let step = if out.len() == before && hidden_stop {
                SequenceDecoderStep::Stopped
            } else {
                SequenceDecoderStep::StoppedWithText
            };
            return Ok((step, origin));
        }

        // Under string stops the token's text goes through the jail. With
        // nothing held, text that agrees with no stop sequence at any
        // position, as far as the text goes, would leave the jail whole: it
        // is decoded into `out` and stays there. The automaton's entry and
        // the jail's two copies cost more than the token's own decode.
        let held = !self.jail_buffer.is_empty();
        let buffer = if held {
            &mut self.jail_buffer
        } else {
            &mut *out
        };
        let before = buffer.len();
        self.sequence.append_token_into(token_id, buffer)?;
        let origin = observe_atom(&mut self.decoded_bytes, &buffer[before..], atom);
        if let Some(rest) = &mut self.rest {
            rest.reads(&buffer[before..]);
        }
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
                let step = if text.is_empty() {
                    SequenceDecoderStep::Held
                } else {
                    SequenceDecoderStep::Text
                };
                return Ok((step, origin));
            }
            self.jail_buffer.push_str(&out[before..]);
            out.truncate(before);
        }
        Ok((self.release(out), origin))
    }

    /// Appends to `out` what the jail can let go: everything up to a string
    /// stop (with the stop itself when it is visible), or everything but the
    /// longest suffix that is still a partial stop sequence.
    fn release(&mut self, out: &mut String) -> SequenceDecoderStep {
        // Token-only fast path: no string stops means no jail is needed.
        let Some(matcher) = &self.rules.matcher else {
            if self.jail_buffer.is_empty() {
                return SequenceDecoderStep::Held;
            }
            out.push_str(&self.jail_buffer);
            self.jail_buffer.clear();
            return SequenceDecoderStep::Text;
        };

        // Check for stop sequences using Aho-Corasick. The jail only ever retains a
        // proper prefix of some pattern, so the buffer is bounded by
        // `longest_pattern + one token of text` and scanning it whole is cheap.
        if let Some(mat) = matcher.automaton.find(Input::new(&self.jail_buffer)) {
            self.stopped = true;
            self.matched_stop = Some(self.jail_buffer[mat.start()..mat.end()].to_string());
            let is_visible = mat.pattern().as_usize() >= self.rules.visible_boundary_idx;
            // A visible stop sequence is included in the output, a hidden
            // one excluded.
            let end = if is_visible { mat.end() } else { mat.start() };
            out.push_str(&self.jail_buffer[..end]);
            self.jail_buffer.clear();
            return if end == 0 {
                SequenceDecoderStep::Stopped
            } else {
                SequenceDecoderStep::StoppedWithText
            };
        }

        // Withhold only the longest suffix that is still a *partial* stop sequence.
        // Everything before it can never take part in a match, so emit it now
        // rather than trailing the stream by the length of the longest stop word.
        let drain_to = self.jail_buffer.len() - self.pending_match_len();
        if drain_to > 0 {
            out.push_str(&self.jail_buffer[..drain_to]);
            self.jail_buffer.replace_range(..drain_to, "");
            return SequenceDecoderStep::Text;
        }

        // The whole buffer is a partial stop sequence — hold it.
        SequenceDecoderStep::Held
    }

    /// Process multiple tokens.
    ///
    /// Early-exits after a `Stopped` result — remaining tokens are not processed.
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

    /// Flush any held text. Returns `Held` if the buffer is empty.
    pub fn flush(&mut self) -> SequenceDecoderOutput {
        let mut text = String::new();
        self.flush_into(&mut text).with_text(text)
    }

    /// Flush any held text to `out`. Returns `Held` if the buffer is empty.
    pub fn flush_into(&mut self, out: &mut String) -> SequenceDecoderStep {
        if self.jail_buffer.is_empty() {
            return SequenceDecoderStep::Held;
        }
        out.push_str(&self.jail_buffer);
        self.jail_buffer.clear();
        SequenceDecoderStep::Text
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
        let pending = self.sequence.finish()?;
        self.decoded_bytes += pending.len();
        self.jail_buffer.push_str(&pending);
        if self.rest.is_some_and(|rest| rest.inside) {
            return Ok(self.flush_into(out));
        }
        Ok(match self.release(out) {
            SequenceDecoderStep::Text => {
                self.flush_into(out);
                SequenceDecoderStep::Text
            }
            SequenceDecoderStep::Held => self.flush_into(out),
            stopped => stopped,
        })
    }

    /// Check if decoding has stopped
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// The string stop sequence that triggered the stop, if a string sequence
    /// matched. `None` for token-level stops or when no stop has fired.
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// Reset the decoder state
    pub fn reset(&mut self) {
        self.jail_buffer.clear();
        self.sequence.clear();
        self.stopped = false;
        self.matched_stop = None;
        self.decoded_bytes = 0;
        if let Some(rest) = &mut self.rest {
            rest.inside = rest.starts_inside;
            rest.may_open = true;
        }
    }

    /// Un-stop after a string match the caller does not count (the serving engine checks
    /// stop strings only past `min_tokens`). Unlike [`reset`](Self::reset),
    /// the decode context stays, so the next token decodes with its leading
    /// space or byte context, and the tail of the matched text that could
    /// begin a later stop stays jailed, so a stop ending past the boundary
    /// still matches. The matched text was already reported as the stop and
    /// is not re-emitted.
    pub fn resume(&mut self) {
        if !self.stopped {
            return;
        }
        self.stopped = false;
        if let Some(matched) = self.matched_stop.take() {
            self.jail_buffer = matched;
            let pending = self.pending_match_len();
            let drain_to = self.jail_buffer.len() - pending;
            self.jail_buffer.drain(..drain_to);
        }
    }
}

/// An atomic token's spelling ends the newly decoded bytes. Earlier held UTF-8
/// bytes may precede it; neither those bytes nor a later jail release inherit
/// this token's structural identity.
fn observe_atom(decoded_bytes: &mut usize, text: &str, atom: Option<&str>) -> Option<Range<usize>> {
    *decoded_bytes += text.len();
    atom.filter(|atom| !atom.is_empty() && text.ends_with(atom))
        .map(|atom| (*decoded_bytes - atom.len())..*decoded_bytes)
}

/// How many stop token ids a decoder keeps inline: the vocabulary's
/// end-of-sequence ids and a request's stop token ids are a handful.
const INLINE_STOP_IDS: usize = 8;

/// A set of token ids kept sorted, for a membership check per generated
/// token without hashing; a handful of ids live inline, more behind a shared
/// reference, so a copy of the set allocates nothing either way.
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
        ]);
        StopSequenceDecoder::new(Arc::new(tokenizer), config, false)
    }

    /// Feeds `ids` and says where the stream stopped, if it did, with the text.
    fn fed(decoder: &mut StopSequenceDecoder, ids: &[u32]) -> (Option<usize>, String) {
        let mut text = String::new();
        for (at, &id) in ids.iter().enumerate() {
            if decoder.process_token_into(id, &mut text).unwrap().stopped() {
                return (Some(at), text);
            }
        }
        (None, text)
    }

    #[test]
    fn a_string_stop_rests_between_the_two_ids_and_matches_behind_the_close() {
        let mut decoder = origin_decoder(StopSequenceConfig::default().with_stop_sequence("Hello"));
        decoder.rest_string_stops_between(5004, 5000, false);
        let (stopped, text) = fed(&mut decoder, &[5004, 1, 5000, 2, 1, 2]);
        assert_eq!(
            stopped,
            Some(4),
            "the stop behind the close ends the stream"
        );
        assert_eq!(text, "<|open|> Hello <|close|> world ");
        assert_eq!(decoder.matched_stop(), Some("Hello"));

        // Before the opener the stop matches as it does with no span.
        decoder.reset();
        assert_eq!(fed(&mut decoder, &[1, 5004]).0, Some(0));
    }

    #[test]
    fn a_stream_that_starts_inside_leaves_at_the_close_and_a_reset_starts_it_inside_again() {
        let mut decoder = origin_decoder(StopSequenceConfig::default().with_stop_sequence("Hello"));
        decoder.rest_string_stops_between(5004, 5000, true);
        let (stopped, text) = fed(&mut decoder, &[1, 5000, 1]);
        assert_eq!(stopped, Some(2));
        assert_eq!(text, "Hello <|close|> ");

        decoder.reset();
        assert_eq!(
            fed(&mut decoder, &[1, 2]),
            (None, "Hello world".to_string())
        );
    }

    #[test]
    fn an_opener_behind_text_opens_no_span() {
        let mut decoder = origin_decoder(StopSequenceConfig::default().with_stop_sequence("Hello"));
        decoder.rest_string_stops_between(5004, 5000, false);
        assert_eq!(
            fed(&mut decoder, &[3, 5004, 1]).0,
            Some(2),
            "behind text the opener is text"
        );
        decoder.reset();
        assert_eq!(
            fed(&mut decoder, &[5, 3, 5004, 1]).0,
            Some(3),
            "behind whitespace and text the opener is text"
        );
        decoder.reset();
        assert_eq!(
            fed(&mut decoder, &[5004, 1, 5000, 3, 5004, 1]).0,
            Some(5),
            "behind the close and text, as where a call's arguments write it, the opener is text"
        );
    }

    #[test]
    fn an_opener_that_only_whitespace_stands_ahead_of_opens_the_span() {
        let mut decoder = origin_decoder(StopSequenceConfig::default().with_stop_sequence("Hello"));
        decoder.rest_string_stops_between(5004, 5000, false);
        assert_eq!(
            fed(&mut decoder, &[5, 5004, 1, 5000, 1]).0,
            Some(4),
            "behind whitespace at the stream's start the opener opens the span"
        );
        decoder.reset();
        assert_eq!(
            fed(&mut decoder, &[5004, 1, 5000, 5004, 1, 5000, 1]).0,
            Some(6),
            "right behind the close the opener opens the span again"
        );

        // A second thought behind the one the stream starts in.
        let mut decoder = origin_decoder(StopSequenceConfig::default().with_stop_sequence("Hello"));
        decoder.rest_string_stops_between(5004, 5000, true);
        let (stopped, text) = fed(&mut decoder, &[2, 5000, 5, 5, 5004, 1, 5000, 1]);
        assert_eq!(
            stopped,
            Some(7),
            "behind the close and whitespace the opener opens the span"
        );
        assert_eq!(text, "world <|close|>     <|open|> Hello <|close|> ");
    }

    #[test]
    fn whitespace_held_as_the_start_of_a_stop_goes_out_where_the_span_opens() {
        let mut decoder =
            origin_decoder(StopSequenceConfig::default().with_stop_sequence(" Hello"));
        decoder.rest_string_stops_between(5004, 5000, false);
        let mut text = String::new();
        assert_eq!(
            decoder.process_token_into(5, &mut text).unwrap(),
            SequenceDecoderStep::Held
        );
        assert_eq!(
            decoder.process_token_into(5004, &mut text).unwrap(),
            SequenceDecoderStep::Text
        );
        assert_eq!(text, "  <|open|>");
        assert_eq!(fed(&mut decoder, &[1, 5000, 1]).0, Some(2));
    }

    #[test]
    fn text_the_decoder_withholds_ahead_of_an_opener_meets_the_string_stops() {
        // The decoder withholds a lone replacement character until the next
        // token: the opener behind it releases both, and the stop matches.
        let mut decoder = origin_decoder(StopSequenceConfig::default().with_stop_sequence("�"));
        decoder.rest_string_stops_between(5004, 5000, true);
        assert_eq!(fed(&mut decoder, &[5000, 5005, 5004, 1]).0, Some(2));
    }

    #[test]
    fn a_stop_token_ends_the_stream_where_the_string_stops_rest() {
        let mut decoder = origin_decoder(
            StopSequenceConfig::default()
                .with_stop_sequence("Hello")
                .with_stop_token(2),
        );
        decoder.rest_string_stops_between(5004, 5000, true);
        let (stopped, text) = fed(&mut decoder, &[1, 2, 5000]);
        assert_eq!(stopped, Some(1));
        assert_eq!(text, "Hello");
    }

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

        // Process tokens before stop
        let result = decoder.process_token(1).unwrap(); // "Hello"
        assert!(matches!(result, SequenceDecoderOutput::Text(_)));

        // Process stop token
        let result = decoder.process_token(999).unwrap(); // <eos>
        assert_eq!(result, SequenceDecoderOutput::Stopped);

        // Further tokens should also return Stopped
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
        // This test verifies the critical fix: no repeated output
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default();
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        // Process tokens one by one and collect outputs
        let mut outputs = Vec::new();

        // Token 1: "Hello"
        let result = decoder.process_token(1).unwrap();
        if let SequenceDecoderOutput::Text(text) = result {
            outputs.push(text.clone());
        }

        // Token 2: "world"
        let result = decoder.process_token(2).unwrap();
        if let SequenceDecoderOutput::Text(text) = result {
            outputs.push(text.clone());
        }

        // Token 3: "test"
        let result = decoder.process_token(3).unwrap();
        if let SequenceDecoderOutput::Text(text) = result {
            outputs.push(text.clone());
        }

        // CRITICAL: Each output should be unique (no accumulation)
        // The fix ensures we only output NEW text, not accumulated text
        assert_eq!(outputs.len(), 3);

        for i in 0..outputs.len() {
            for j in i + 1..outputs.len() {
                // No output should contain another (no accumulation)
                assert!(!outputs[j].contains(&outputs[i]));
            }
        }
    }

    #[test]
    fn test_stop_sequence_detection() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("test");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        // Process "Hello world"
        decoder.process_token(1).unwrap(); // "Hello"
        decoder.process_token(2).unwrap(); // "world"

        // Process "test" which should trigger stop
        let result = decoder.process_token(3).unwrap(); // "test"

        // Should stop when we hit "test"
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

        // No match yet.
        assert_eq!(decoder.matched_stop(), None);

        decoder.process_token(1).unwrap(); // "Hello"
        decoder.process_token(2).unwrap(); // "world"
        assert_eq!(decoder.matched_stop(), None);

        // "test" triggers the string stop; the matched string is captured.
        decoder.process_token(3).unwrap(); // "test"
        assert_eq!(decoder.matched_stop(), Some("test"));

        // Reset clears it.
        decoder.reset();
        assert_eq!(decoder.matched_stop(), None);
    }

    #[test]
    fn test_matched_stop_none_for_token_stop() {
        // A token-id stop is not a string match, so matched_stop stays None.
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
        // "Hello" is a proper prefix of the stop sequence, so it must be held
        // back: the next token could complete the match.
        let config = StopSequenceConfig::default().with_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        assert_eq!(
            decoder.process_token(1).unwrap(), // "Hello"
            SequenceDecoderOutput::Held,
            "a proper prefix of the stop sequence must be withheld"
        );

        // The stream ended without completing the match, so flush releases it.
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

        // No suffix of "Hello" can grow into "NEVER_MATCH", so nothing is jailed
        // and the text goes out with the token that produced it.
        assert_eq!(
            decoder.process_token(1).unwrap(),
            SequenceDecoderOutput::Text("Hello".to_string())
        );

        // Nothing is left behind for the caller to flush unparsed at end of stream.
        assert_eq!(decoder.flush(), SequenceDecoderOutput::Held);
    }

    #[test]
    fn test_control_token_is_not_sliced_by_the_jail() {
        let tokenizer = Arc::new(MockTokenizer::new());
        // A stop sequence long enough to span a control token, and sharing its
        // "<|" opening. This is the shape that leaked: the jail used to retain
        // the last `len(stop)` bytes unconditionally, so a control token landing
        // on that boundary was cut in half and its tail escaped through `flush()`.
        let config = StopSequenceConfig::default().with_stop_sequence("<|im_end|>");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        // "<|im_start|>" cannot become "<|im_end|>" — no suffix of it is a prefix
        // of the stop sequence — so it must be emitted whole and at once.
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

        // "Hello" looks like the start of the stop sequence — hold it.
        assert_eq!(
            decoder.process_token(1).unwrap(),
            SequenceDecoderOutput::Held
        );

        // "test" makes the match impossible; the held text must come back out
        // in full rather than being dropped or trimmed.
        let out = decoder.process_token(3).unwrap();
        assert_eq!(out, SequenceDecoderOutput::Text("Hello test".to_string()));
        assert_eq!(decoder.flush(), SequenceDecoderOutput::Held);
    }

    #[test]
    fn a_stop_that_begins_past_the_first_candidate_byte_is_held() {
        let tokenizer = Arc::new(MockTokenizer::new());
        // In "Hello" the first 'l' ("llo") disagrees with the stop; the second
        // ("lo") agrees as far as the text goes and must be held.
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

        // Process and stop
        decoder.process_token(1).unwrap();
        decoder.process_token(999).unwrap();
        assert!(decoder.is_stopped());

        // Reset should clear everything
        decoder.reset();
        assert!(!decoder.is_stopped());

        // Should be able to process again
        let result = decoder.process_token(2).unwrap();
        assert!(matches!(result, SequenceDecoderOutput::Text(_)));
    }

    #[test]
    fn resume_keeps_the_decode_context_and_the_matched_tail() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let config = StopSequenceConfig::default().with_stop_sequence("world world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);
        // "world": a partial match, held.
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Held
        );
        // "world world": the (hidden) stop.
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert_eq!(decoder.matched_stop(), Some("world world"));

        decoder.resume();
        assert!(!decoder.is_stopped());
        assert_eq!(decoder.matched_stop(), None);
        // The next token decodes as " world" (its context is kept) and
        // completes a stop that began inside the dropped match.
        assert_eq!(
            decoder.process_token(2).unwrap(),
            SequenceDecoderOutput::Stopped
        );
        assert_eq!(decoder.matched_stop(), Some("world world"));

        // A full reset starts a new sequence instead: "world", held.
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

        // Process "Hello"
        decoder.process_token(1).unwrap();

        // Process "world" - should include it in output
        let result = decoder.process_token(2).unwrap();

        if let SequenceDecoderOutput::StoppedWithText(text) = result {
            // Should include "world" in the output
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

        // Process multiple tokens at once
        let results = decoder.process_tokens(&[1, 2, 3]).unwrap();

        // Should get results for each token
        assert_eq!(results.len(), 3);

        // Each result should be Text (no stops configured)
        for result in results {
            assert!(matches!(
                result,
                SequenceDecoderOutput::Text(_) | SequenceDecoderOutput::Held
            ));
        }
    }

    /// Test that the jail buffer correctly handles a stop sequence that arrives
    /// across 2+ tokens.  The MockTokenizer decodes token 1 as "Hello" and
    /// token 2's incremental contribution as " world", so the jail buffer
    /// progressively becomes "Hello" then "Hello world".
    ///
    /// With stop sequence "Hello world":
    ///   - Token 1: jail = "Hello" — partial prefix match → Held (or Text of
    ///     the portion before the potential match, which is empty here)
    ///   - Token 2: jail = "Hello world" — full match → Stopped
    #[test]
    fn test_stop_sequence_spanning_multiple_tokens() {
        let tokenizer = Arc::new(MockTokenizer::new());

        // "Hello world" spans token 1 ("Hello") and token 2 (" world")
        let config = StopSequenceConfig::default().with_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        // Token 1 ("Hello"): The jail buffer now contains "Hello".
        // "Hello" is a prefix of stop sequence "Hello world", so the text
        // must be held — we should NOT see it emitted as Text yet.
        let result1 = decoder.process_token(1).unwrap();
        assert!(
            matches!(result1, SequenceDecoderOutput::Held),
            "Expected Held while jail buffer is a prefix of the stop sequence, got {result1:?}"
        );
        assert!(
            !decoder.is_stopped(),
            "Decoder should not be stopped after a partial match"
        );

        // Token 2 (" world"): The jail buffer now contains "Hello world",
        // which fully matches the stop sequence. The decoder should stop.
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

        // Any further tokens should also return Stopped
        let result3 = decoder.process_token(3).unwrap();
        assert_eq!(result3, SequenceDecoderOutput::Stopped);
    }

    /// Same as above but with a *visible* stop sequence.  When the stop
    /// sequence "Hello world" is visible, the matched text should be included
    /// in the output via StoppedWithText.
    #[test]
    fn test_visible_stop_sequence_spanning_multiple_tokens() {
        let tokenizer = Arc::new(MockTokenizer::new());

        let config = StopSequenceConfig::default().with_visible_stop_sequence("Hello world");
        let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

        // Token 1 ("Hello"): partial match, should be held
        let result1 = decoder.process_token(1).unwrap();
        assert!(
            matches!(result1, SequenceDecoderOutput::Held),
            "Expected Held for partial visible stop sequence match, got {result1:?}"
        );

        // Token 2 (" world"): completes "Hello world" — visible stop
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

    /// Test a stop sequence that spans 3 tokens, with preceding text that
    /// should be emitted before the jailed portion.
    ///
    /// Tokens: 3 ("test"), 1 ("Hello"), 2 ("world")
    /// Stop sequence: "Hello world" (11 bytes)
    ///
    /// Only a suffix that is a proper prefix of the stop sequence is withheld,
    /// so text flows out as soon as it can no longer be part of a match:
    ///   - Token 3: "test" cannot start "Hello world"           → Text("test")
    ///   - Token 1: jail = " Hello", holds "Hello"              → Text(" ")
    ///   - Token 2: jail = "Hello world" — Aho-Corasick matches → Stopped
    ///
    /// The caller sees "test " either way; the difference is that it arrives
    /// with the tokens that produced it instead of trailing the stream.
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

        // "aΔ" ends in the stop's first character: "a" goes out and the two
        // bytes of "Δ" are held.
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

    /// The append form and the owned form of every step agree on the text and on what
    /// each token did, over token stops, hidden and visible string stops, a stop that
    /// spans tokens and holds a partial match, and one that never matches.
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
        // "test", "Hello", "world", "Hello", "test", <eos>, "Hello"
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
}
