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
    // Byte ends and token counts while decoding or an opener delays matching.
    token_ends: Vec<(usize, usize)>,
    delayed: Vec<(usize, String)>,
    matched_at: Option<usize>,
    min_tokens: usize,
    // A possible marker can delay matching bytes until after the token floor.
    bytes_before_min: usize,
}

fn partial_marker(text: &str, marker: &str) -> usize {
    let longest = text.len().min(marker.len() - 1);
    (1..=longest)
        .rev()
        .find(|&len| text.as_bytes().ends_with(&marker.as_bytes()[..len]))
        .unwrap_or(0)
}

impl Rest {
    // Only complete spellings before the current token belong to earlier
    // tokens. Separate byte tokens can instead join into one new character.
    fn note_delayed(&mut self, seq: &Sequence, id: Option<u32>, before: usize, decoded: usize) {
        let text = &self.pending[before..];
        let spelling = |id| {
            seq.tokenizer()
                .decode(&[id], seq.skip_special_tokens())
                .ok()
        };
        if !self.inside && text.is_empty() && id.is_some() {
            if let Some(held) = id.and_then(spelling).filter(|held| !held.is_empty()) {
                self.delayed.push((seq.len(), held));
            }
            return;
        }
        if self.delayed.is_empty() {
            return;
        }
        let mut prefix = match id {
            Some(id) => spelling(id)
                .and_then(|own| text.strip_suffix(&own))
                .unwrap_or_default(),
            None => text,
        };
        let mut byte = decoded - text.len();
        for (token, held) in self.delayed.drain(..) {
            if let Some((_, tail)) = prefix.split_once(&held) {
                byte += prefix.len() - tail.len();
                self.token_ends.push((byte, token));
                if token <= self.min_tokens {
                    self.bytes_before_min = byte;
                }
                prefix = tail;
            }
        }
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

    /// Skip string matches from each opener through its close, inclusive.
    /// The token IDs name the spellings. Output may spell either across tokens.
    /// Set this before decoding. Stop IDs always apply. Reset restores `inside`.
    pub fn rest_string_stops_between(
        &mut self,
        open: TokenIdType,
        close: TokenIdType,
        inside: bool,
    ) {
        let tokenizer = self.sequence.tokenizer();
        if let (Some(open), Some(close)) =
            (tokenizer.id_to_token(open), tokenizer.id_to_token(close))
        {
            self.rest_string_stops_in(open.into(), close.into(), inside, 0, None);
        }
    }

    /// The nonempty string stops, if skipping special tokens loses none
    /// of their text. Otherwise the worker must keep matching them.
    pub fn preserved_string_stops(&self) -> Option<&[String]> {
        let patterns = &self.rules.matcher.as_ref()?.patterns;
        let tokenizer = self.sequence.tokenizer();
        if self.skip_special_tokens() {
            for stop in patterns {
                let encoded = tokenizer.encode(stop, false).ok()?;
                let ids = encoded.token_ids();
                if tokenizer.decode(ids, true).ok()? != tokenizer.decode(ids, false).ok()? {
                    return None;
                }
            }
        }
        Some(patterns)
    }

    /// Use the parser's boundaries in the decoded text. A string stop must end
    /// past the first `min_tokens` generated tokens, even if it starts earlier.
    pub fn rest_string_stops_in(
        &mut self,
        open: Arc<str>,
        close: Arc<str>,
        inside: bool,
        min_tokens: u32,
        context: Option<Box<dyn StopContext>>,
    ) {
        if self.rules.matcher.is_some() && !open.is_empty() && !close.is_empty() {
            self.rest = Some(Box::new(Rest {
                open,
                close,
                starts_inside: inside,
                inside,
                context,
                pending: String::new(),
                token_ends: Vec::new(),
                delayed: Vec::new(),
                matched_at: None,
                min_tokens: min_tokens as usize,
                bytes_before_min: 0,
            }));
        }
    }

    /// Generated tokens consumed, including a stop ID that bypassed decoding.
    pub fn tokens_read(&self) -> usize {
        self.sequence.len() + usize::from(self.stopped && self.matched_stop.is_none())
    }

    /// How many tokens may be scored, including the one that ended a stop.
    /// A later token may be needed to rule out an opener.
    pub fn tokens_resolved(&self) -> usize {
        self.rest
            .as_ref()
            .and_then(|rest| {
                rest.matched_at
                    .or_else(|| rest.token_ends.first().map(|&(_, token)| token))
                    .or_else(|| rest.delayed.first().map(|(token, _)| *token))
            })
            .unwrap_or_else(|| self.tokens_read())
    }

    /// Byte length of the longest suffix of the jail buffer that is a *proper*
    /// prefix of some stop sequence.
    ///
    /// That suffix is the only part of the buffer that can still grow into a stop
    /// sequence once more tokens arrive; everything before it can never take part
    /// in a match. A match ignored under `min_tokens` can still start a longer one.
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
    /// is as it was before the call.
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
            let before = out.len();
            let appended = self.sequence.append_token_into(token_id, out)?;
            let step = SequenceDecoderStep::from_output(false, appended);
            let origin = observe_atom(&mut self.decoded_bytes, &out[before..], atom);
            return Ok((step, origin));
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
            self.sequence
                .append_token_into(token_id, &mut rest.pending)?;
            let text = &rest.pending[before..];
            let origin = observe_atom(&mut self.decoded_bytes, text, atom);
            rest.note_delayed(&self.sequence, Some(token_id), before, self.decoded_bytes);
            return Ok((self.release_scoped(out, false, before)?, origin));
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
                let step = SequenceDecoderStep::from_output(false, !text.is_empty());
                return Ok((step, origin));
            }
            self.jail_buffer.push_str(&out[before..]);
            out.truncate(before);
        }
        Ok((self.release_scoped(out, false, 0)?, origin))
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
                    rest.matched_at = rest
                        .token_ends
                        .iter()
                        .find(|&&(byte, _)| byte >= start + end)
                        .map(|&(_, token)| token);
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
            if rest.pending.len() > previous {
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
            // A visible stop sequence is included in the output, a hidden
            // one excluded.
            let end = if is_visible { mat.end() } else { mat.start() };
            out.push_str(&self.jail_buffer[..end]);
            self.jail_buffer.clear();
            return Some(mat.end());
        }

        // Withhold only the longest suffix that is still a *partial* stop sequence.
        // Everything before it can never take part in a match, so emit it now
        // rather than trailing the stream by the length of the longest stop word.
        let held = if flush { 0 } else { self.pending_match_len() };
        let drain_to = self.jail_buffer.len() - held;
        if drain_to > 0 {
            out.push_str(&self.jail_buffer[..drain_to]);
            self.jail_buffer.replace_range(..drain_to, "");
        }
        None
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
        let pending = self.sequence.finish()?;
        self.decoded_bytes += pending.len();
        let previous = if let Some(rest) = &mut self.rest {
            let previous = rest.pending.len();
            rest.pending.push_str(&pending);
            rest.note_delayed(&self.sequence, None, previous, self.decoded_bytes);
            previous
        } else {
            self.jail_buffer.push_str(&pending);
            0
        };
        self.release_scoped(out, true, previous)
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
            rest.pending.clear();
            rest.token_ends.clear();
            rest.matched_at = None;
            rest.delayed.clear();
            rest.bytes_before_min = 0;
            if let Some(context) = &mut rest.context {
                context.reset();
            }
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
            ("a<|open|>Hello<|close|>bHello tail", 5006),
            ("<|close|>Hello", 5007),
            ("<", 5008),
            ("Hi<", 5009),
        ]);
        StopSequenceDecoder::new(Arc::new(tokenizer), config, false)
    }

    /// Feeds `ids` and says where the stream stopped, if it did, with the text.
    fn fed(decoder: &mut StopSequenceDecoder, ids: &[u32]) -> (Option<usize>, String) {
        let mut text = String::new();
        for (at, &id) in ids.iter().enumerate() {
            let step = decoder.process_token_into(id, &mut text).expect("token");
            if step.stopped() {
                return (Some(at), text);
            }
        }
        (None, text)
    }

    #[test]
    fn string_stops_apply_only_outside_each_decoded_thought_and_reset_to_the_prompt() {
        for (inside, ids) in [
            (false, &[1][..]),
            (false, &[5004, 1, 5000, 2, 1]),
            (false, &[5, 5004, 1, 5000, 1]),
            (false, &[3, 5004, 1, 5000, 1]),
            (false, &[5006]),
            (true, &[1, 5000, 1]),
            (true, &[1, 5001, 1]),
            (true, &[1, 5007]),
            (false, &[5004, 1, 5000, 5004, 1, 5000, 1]),
            (true, &[2, 5000, 5, 5, 5004, 1, 5000, 1]),
        ] {
            let (_, plain) = fed(&mut origin_decoder(StopSequenceConfig::default()), ids);
            let (expected, _) = plain.rsplit_once("Hello").expect("last stop in the answer");
            let mut decoder =
                origin_decoder(StopSequenceConfig::default().with_stop_sequence("Hello"));
            decoder.rest_string_stops_between(5004, 5000, inside);
            let (at, text) = fed(&mut decoder, ids);
            assert_eq!(at, Some(ids.len() - 1), "{ids:?}");
            assert_eq!(text, expected, "{ids:?}");
            assert_eq!(decoder.matched_stop(), Some("Hello"));

            decoder.reset();
            assert_eq!(fed(&mut decoder, &[1, 2]).0, (!inside).then_some(0));
        }
    }

    #[test]
    fn string_stops_match_before_the_opener_and_cannot_hold_any_of_it() {
        use SequenceDecoderStep::{Stopped, StoppedWithText, Text};

        for (stop, prefix, expected, released) in [
            ("<", &[][..], Text, "<|open|>"),
            ("<", &[5000], Text, " <|open|>"),
            ("open", &[5000], Text, " <|open|>"),
            (">END", &[5000], Text, " <|open|>"),
            ("  <", &[5], Text, "  <|open|>"),
            (" Hello", &[5], Text, "  <|open|>"),
            ("  ", &[5], Stopped, ""),
            ("�", &[5000, 5005], StoppedWithText, " "),
            ("� <", &[5000, 5005], Text, " � <|open|>"),
            ("<", &[3], Text, " <|open|>"),
        ] {
            let mut decoder = origin_decoder(
                StopSequenceConfig::default()
                    .with_stop_sequence(stop)
                    .with_stop_sequence("Hello"),
            );
            decoder.rest_string_stops_between(5004, 5000, prefix.first() == Some(&5000));
            let (stopped, mut text) = fed(&mut decoder, prefix);
            assert_eq!(stopped, None, "{stop:?}");
            let before = text.len();
            let marker = "<|open|>";
            let (step, origin) = decoder
                .process_token_into_with_origin(5004, &mut text, Some(marker))
                .expect("opener");
            assert_eq!(
                (step, &text[before..]),
                (expected, released),
                "{stop:?} {prefix:?}"
            );
            if expected.stopped() {
                assert_eq!(decoder.matched_stop(), Some(stop));
            } else {
                assert_eq!(origin, Some(text.len() - marker.len()..text.len()));
                assert_eq!(fed(&mut decoder, &[1, 5000, 1]).0, Some(2), "{stop:?}");
            }
        }
    }

    #[test]
    fn a_delayed_stop_belongs_to_the_token_that_wrote_it() {
        for (ids, stop_id) in [
            (&[5000, 5005, 5004][..], false),
            (&[5000, 5005, 5004], true),
            (&[5000, 5005, 2], false),
            (&[5000, 5005, 5005, 5004], false),
        ] {
            let mut config = StopSequenceConfig::default().with_visible_stop_sequence("�");
            if stop_id {
                config = config.with_stop_token(5004);
            }
            let mut decoder = origin_decoder(config);
            decoder.rest_string_stops_between(5004, 5000, true);
            let (stopped, text) = fed(&mut decoder, ids);
            assert_eq!(stopped, Some(ids.len() - 1));
            assert_eq!(text, "<|close|> �");
            assert_eq!(decoder.matched_stop(), Some("�"));
            assert_eq!(decoder.tokens_resolved(), 2);
        }
    }

    #[test]
    fn a_possible_close_releases_its_bytes_on_their_own_steps() {
        for stop in ["<", "Hi", "Hello"] {
            let mut decoder =
                origin_decoder(StopSequenceConfig::default().with_stop_sequence(stop));
            decoder.rest_string_stops_between(5004, 5000, true);
            assert_eq!(fed(&mut decoder, &[5009]), (None, "Hi<".into()), "{stop}");
            assert_eq!(fed(&mut decoder, &[5000]), (None, " <|close|>".into()));
            assert_eq!(decoder.finish().expect("end"), SequenceDecoderOutput::Held);
        }
    }

    fn with_minimum(config: StopSequenceConfig, min_tokens: u32) -> StopSequenceDecoder {
        let mut decoder = origin_decoder(config);
        let (open, close) = ("<|open|>".into(), "<|close|>".into());
        decoder.rest_string_stops_in(open, close, false, min_tokens, None);
        decoder
    }

    #[test]
    fn an_incomplete_opener_is_answer_text_at_the_end_of_the_stream() {
        for (stop, min_tokens, text, matched) in [
            ("<", 0, "Hi", Some("<")),
            ("<", 1, "Hi<", None),
            ("i<", 0, "H", Some("i<")),
            ("i<more", 0, "Hi<", None),
        ] {
            let config = StopSequenceConfig::default().with_stop_sequence(stop);
            let mut decoder = with_minimum(config, min_tokens);
            let mut out = String::new();
            decoder.process_token_into(5009, &mut out).expect("token");
            let step = decoder.finish_into(&mut out).expect("end");
            assert_eq!(out, text, "{stop} at {min_tokens}");
            assert_eq!(step.stopped(), matched.is_some());
            assert_eq!(decoder.matched_stop(), matched);
            decoder.reset();
            let (_, mut flushed) = fed(&mut decoder, &[5009]);
            decoder.flush_into(&mut flushed);
            assert_eq!(flushed, "Hi<");
        }
    }

    #[test]
    fn only_a_match_ending_past_the_minimum_can_stop_the_stream() {
        for (min_tokens, ids, expected, matched) in [
            (0, &[5008, 2][..], "", "<"),
            (1, &[5008, 2, 1], "< world ", "Hello"),
            (1, &[5005, 2, 1], "� world ", "Hello"),
            (1, &[5005, 5005, 2, 1], "� ", "�"),
            (1, &[1, 2, 1], "", "Hello world"),
            (2, &[1, 2, 1], "Hello world ", "Hello"),
        ] {
            let config = StopSequenceConfig::default()
                .with_stop_sequence("<")
                .with_stop_sequence("�")
                .with_stop_sequence("Hello")
                .with_stop_sequence("Hello world");
            let mut decoder = with_minimum(config, min_tokens);
            for _ in 0..2 {
                let (at, text) = fed(&mut decoder, ids);
                assert!(at.is_some(), "no stop at {min_tokens} for {ids:?}");
                assert_eq!(text, expected);
                assert_eq!(decoder.matched_stop(), Some(matched));
                decoder.reset();
            }
        }
    }

    #[test]
    fn a_stop_token_ends_the_stream_where_the_string_stops_rest() {
        for (stop_id, at, expected) in [
            (5004, 0, ""),
            (2, 2, "<|open|> Hello"),
            (5000, 3, "<|open|> Hello world"),
        ] {
            let mut decoder = origin_decoder(
                StopSequenceConfig::default()
                    .with_stop_sequence("Hello")
                    .with_stop_token(stop_id),
            );
            decoder.rest_string_stops_between(5004, 5000, false);
            let (stopped, text) = fed(&mut decoder, &[5004, 1, 2, 5000]);
            assert_eq!(stopped, Some(at));
            assert_eq!(decoder.tokens_read(), at + 1);
            assert_eq!(text, expected);
            assert_eq!(decoder.matched_stop(), None);
        }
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
