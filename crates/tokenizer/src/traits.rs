use std::{
    collections::{hash_map::DefaultHasher, HashMap},
    hash::{Hash, Hasher},
    ops::Range,
};

use anyhow::Result;
use tokenizers::{decoders::DecoderWrapper, Decoder as _, Tokenizer as HfTokenizer};

use crate::{
    byte_fallback::byte_token,
    byte_level::{cut_start, push_token_bytes},
    chat_template::{
        ChatTemplateContentFormat, ChatTemplateParams, ThinkingKeyName, ThinkingToggle,
    },
    decode_activity::note_prefix_mismatch,
    encoders::kimi_k3_xtml::PendingIds,
    python_chat::PythonChatRenderer,
};

pub type TokenIdType = u32;

type EncodeFn = Box<dyn FnOnce(&[u32]) -> Result<Encoding> + Send + 'static>;

/// Run where `encode(&text, false)` would run. Wrappers must forward the job
/// to preserve control boundaries and any separate parser replay text.
#[must_use = "run the job where you would encode the prompt text"]
pub struct EncodeJob {
    encode: EncodeFn,
    generation_prefix: Option<PendingIds>,
    pub(crate) replay: Option<Box<str>>,
}

impl EncodeJob {
    pub(crate) fn new(f: impl FnOnce() -> Result<Encoding> + Send + 'static) -> Self {
        Self::with_prefix(None, move |_| f())
    }

    pub(crate) fn with_prefix(
        generation_prefix: Option<PendingIds>,
        f: impl FnOnce(&[u32]) -> Result<Encoding> + Send + 'static,
    ) -> Self {
        Self {
            generation_prefix,
            encode: Box::new(f),
            replay: None,
        }
    }

    /// Runs the deferred encode and returns the prompt's encoding.
    pub fn run(self) -> Result<Encoding> {
        (self.encode)(self.generation_prefix.as_deref().unwrap_or_default())
    }
}

impl std::fmt::Debug for EncodeJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EncodeJob")
    }
}

/// How the active renderer expects media content to reach its template.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MediaHandling {
    #[default]
    Preprocess,
    TemplateText,
    TextOnly,
}

/// Historical tool-call argument handling before chat-template rendering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolCallArgumentsPolicy {
    /// Parse JSON object strings and replace non-object or missing arguments with `{}`.
    #[default]
    StrictJson,
    /// Official GLM templates iterate over argument keys. Parse JSON object strings,
    /// treat missing, null or blank arguments as `{}`, and preserve other non-object
    /// values as `{"arguments": value}` so the template can render them.
    GlmObjectFallback,
}

/// Historical tool-call argument policies keyed by whether a request declares `tools`, matching
/// the template slot chosen at render time (`default`/`processor` vs named `tool_use`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ToolCallArgumentsPolicies {
    pub without_tools: ToolCallArgumentsPolicy,
    pub with_tools: ToolCallArgumentsPolicy,
}

impl ToolCallArgumentsPolicies {
    /// Apply the same argument policy to requests with and without `tools`.
    pub const fn uniform(policy: ToolCallArgumentsPolicy) -> Self {
        Self {
            without_tools: policy,
            with_tools: policy,
        }
    }

    /// Return `None` to forward arguments verbatim. Official GLM templates
    /// always need an object, even beside a `tool_use` template that takes
    /// raw text. Other slots keep the renderer's existing raw argument rule.
    pub fn normalization(
        self,
        has_tools: bool,
        raw_tool_call_arguments: bool,
    ) -> Option<ToolCallArgumentsPolicy> {
        let policy = if has_tools {
            self.with_tools
        } else {
            self.without_tools
        };
        match policy {
            ToolCallArgumentsPolicy::GlmObjectFallback => Some(policy),
            ToolCallArgumentsPolicy::StrictJson => (!raw_tool_call_arguments).then_some(policy),
        }
    }
}

/// One message of a chat request as [`Tokenizer::rendered_tool_result_order`] reads it, one per
/// message in request order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolTurn<'a> {
    /// An assistant message with a `tool_calls` list, an empty one too; one without a list is
    /// `Other`.
    Calls(Vec<&'a str>),
    Result(&'a str),
    User,
    Other,
}

/// Byte range of a trusted control token inside a message's string `content`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlSpan {
    /// Index into the `messages` slice passed to the render call.
    pub message: usize,
    /// Byte range in raw `messages[message]["content"]` before marks are stripped.
    pub range: Range<usize>,
}

/// Renderer behaviours the gateway mirrors when it prepares a request, so the rendered prompt and
/// the request handling never disagree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RendererCapabilities {
    pub media_handling: MediaHandling,
    pub enable_thinking_alias: bool,
    /// The renderer takes a `thinking_mode` of `"thinking"` or `"chat"` ahead
    /// of its thinking key (DeepSeek-V4.1's chat templates).
    pub thinking_mode_words: bool,
    /// The renderer continues a trailing assistant message itself; the gateway must keep the
    /// message instead of popping it into a text prefix.
    pub native_assistant_continuation: bool,
    /// Whether the renderer ordinarily takes arguments as written. A named
    /// pair reports the `tool_use` template's answer here.
    pub raw_tool_call_arguments: bool,
    /// [`ToolCallArgumentsPolicies::normalization`] combines the renderer's raw
    /// argument flag with the selected template's object requirement.
    pub tool_call_arguments_policies: ToolCallArgumentsPolicies,
    /// A `system` message after the first renders as bare text with no role marker, so on the
    /// Messages path the gateway renders one past the leading run of system messages as a user turn
    /// at its position.
    pub leading_system_only: bool,
    pub json_requires_separate_reasoning: bool,
    pub json_requires_empty_assistant_prefix: bool,
}

impl RendererCapabilities {
    /// For a JSON response, fails when the renderer needs `separate_reasoning` and it is false, or
    /// when `assistant_prefix` is nonempty and the renderer cannot continue it.
    pub fn validate_json_response(
        self,
        separate_reasoning: bool,
        assistant_prefix: Option<&str>,
    ) -> Result<()> {
        anyhow::ensure!(
            !self.json_requires_separate_reasoning || separate_reasoning,
            "JSON response formats require separate_reasoning=true"
        );
        anyhow::ensure!(
            !self.json_requires_empty_assistant_prefix
                || assistant_prefix.is_none_or(str::is_empty),
            "JSON response formats cannot continue a nonempty assistant message"
        );
        Ok(())
    }
}

/// How the `text` of a [`ChatTemplateOutput`] becomes token ids.
#[derive(Debug)]
pub enum PromptEncoding {
    FromText,
    /// Run the job to preserve token boundaries. If the parser needs the replay
    /// text, call [`PromptEncoding::take_replay`] first.
    Deferred(EncodeJob),
}

impl PromptEncoding {
    /// Exact channel tokens inserted by the renderer before any assistant prefill.
    pub fn generation_prefix_ids(&self) -> Option<&[u32]> {
        match self {
            Self::FromText => None,
            Self::Deferred(job) => job
                .generation_prefix
                .as_deref()
                .filter(|ids| !ids.is_empty()),
        }
    }

    /// Take the parser's view of the final turn when the flat text would replay
    /// literal spellings as control tokens. The model still receives the original IDs.
    pub fn take_replay(&mut self) -> Option<Box<str>> {
        match self {
            Self::FromText => None,
            Self::Deferred(job) => job.replay.take(),
        }
    }
}

/// The applied chat template: the flat prompt string plus how to encode it.
#[derive(Debug)]
pub struct ChatTemplateOutput {
    pub text: String,
    pub encoding: PromptEncoding,
    /// Prompt tokens the provider does not bill (K3's response-channel stub); 0 for flat renderers.
    pub unbilled_prompt_tokens: u32,
    /// The prompt ends inside the final message, kept and left open as
    /// `continue_final_message` asks. False when that was not asked for, and
    /// when a template could not continue the message and its text follows
    /// the generation prompt instead: the completion then starts wherever
    /// that prompt leaves it, inside a reasoning block it opens for one.
    pub continued_final_message: bool,
    /// The prompt is rendered for generation, as `add_generation_prompt: true`
    /// renders it: the renderer's generation header follows the last turn
    /// where its reference writes one. False when the request asked for no
    /// header and the renderer honoured it, and when the final message was
    /// continued instead. A renderer with an encoder of its own writes the
    /// header whatever the request asked, as the engines' own encoders do,
    /// and reports true; the reasoning decisions read this rather than the
    /// request, since nothing opens a reasoning block without the header.
    pub generation_prompt: bool,
}

/// Turns text into token ids, one input or a batch.
pub trait Encoder: Send + Sync {
    fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding>;
    fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>>;
}

/// Per-stream state that turns generated token ids into text one at a time.
pub trait IncrementalDecoder: Send + Sync {
    /// Returns empty text when the token only extends a multi-byte character or is skipped.
    fn step(&mut self, token_id: TokenIdType) -> Result<String>;

    /// Appends the text that became final to `out` and returns whether there was any (none when the
    /// token only extends a multi-byte character or is skipped).
    fn step_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        let text = self.step(token_id)?;
        out.push_str(&text);
        Ok(!text.is_empty())
    }

    /// Drops an incomplete trailing character; invalid bytes that are not a character prefix still
    /// render as replacement characters.
    fn finish_into(&mut self, out: &mut String) -> Result<bool> {
        let _ = out;
        Ok(false)
    }

    /// Forget all state, as for a new stream.
    fn reset(&mut self);

    /// A decoder using the default may release seed-held text at `finish_into`, so a caller that
    /// may finish without stepping calls `reset()`; on error the decoder is left reset.
    fn seed(&mut self, ids: &[TokenIdType]) -> Result<()> {
        let mut discard = String::new();
        for &id in ids {
            discard.clear();
            if let Err(err) = self.step_into(id, &mut discard) {
                self.reset();
                return Err(err);
            }
        }
        Ok(())
    }
}

/// What one incremental decode step, or finishing a sequence, produced.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DecodeStep {
    /// Newly decoded text; `None` while the step holds an incomplete character.
    pub text: Option<String>,
    /// `text` is then the best-effort remainder: nothing already emitted is retracted.
    pub prefix_mismatch: bool,
}

impl DecodeStep {
    /// The step's text, empty when it held.
    pub fn into_text(self) -> String {
        self.text.unwrap_or_default()
    }
}

/// Whether one incremental decode step appended text to the caller's buffer, and whether it
/// reported a [`DecodeStep::prefix_mismatch`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AppendedStep {
    pub appended: bool,
    pub prefix_mismatch: bool,
}

pub(crate) fn append_step_text(text: Option<String>, out: &mut String) -> bool {
    match text {
        Some(text) if !text.is_empty() => {
            if out.capacity() == 0 {
                *out = text;
            } else {
                out.push_str(&text);
            }
            true
        }
        _ => false,
    }
}

pub(crate) fn past_emitted(decoded: &str, prefix: &str) -> DecodeStep {
    let (text, prefix_mismatch) = match decoded.strip_prefix(prefix) {
        Some(rest) => (rest.to_string(), false),
        None => {
            let common = decoded
                .char_indices()
                .zip(prefix.chars())
                .find(|((_, a), b)| a != b)
                .map_or_else(|| decoded.len().min(prefix.len()), |((index, _), _)| index);
            note_prefix_mismatch(false);
            (decoded[common..].to_string(), true)
        }
    };
    DecodeStep {
        text: (!text.is_empty()).then_some(text),
        prefix_mismatch,
    }
}

/// Token boundaries survive only where the ordered decoder stages preserve them.
pub struct DecoderChain<'a> {
    tokenizer: &'a HfTokenizer,
    before: Vec<&'a DecoderWrapper>,
    bytes: Option<&'a DecoderWrapper>,
    after: Vec<&'a DecoderWrapper>,
    pattern_chars: String,
    lone_strip_patterns: Option<String>,
}

impl<'a> DecoderChain<'a> {
    /// `None` without a decoder, or when a stage after the byte stage is not
    /// `Fuse`, a leading `Strip` or a `Replace` of nonempty literal runs. With
    /// no byte stage, the stages after the leading replacements may instead be
    /// one `WordPiece`, `CTC` or `Metaspace`. Scores cannot follow another chain.
    pub fn new(tokenizer: &'a HfTokenizer) -> Option<Self> {
        fn flatten<'a>(step: &'a DecoderWrapper, steps: &mut Vec<&'a DecoderWrapper>) {
            if let DecoderWrapper::Sequence(sequence) = step {
                for step in sequence.get_decoders() {
                    flatten(step, steps);
                }
            } else {
                steps.push(step);
            }
        }

        let mut before = Vec::new();
        flatten(tokenizer.get_decoder()?, &mut before);
        let is_bytes = |step: &DecoderWrapper| {
            matches!(
                step,
                DecoderWrapper::ByteFallback(_) | DecoderWrapper::ByteLevel(_)
            )
        };
        let replaces = |step: &DecoderWrapper| matches!(step, DecoderWrapper::Replace(_));
        let index = match before.iter().position(|step| is_bytes(step)) {
            Some(index) => index,
            None => before.iter().take_while(|step| replaces(step)).count(),
        };
        let mut after = before.split_off(index);
        let bytes = after
            .first()
            .is_some_and(|step| is_bytes(step))
            .then(|| after.remove(0));
        let pattern_chars = match after.as_slice() {
            [DecoderWrapper::WordPiece(_)
            | DecoderWrapper::CTC(_)
            | DecoderWrapper::Metaspace(_)]
                if bytes.is_none() =>
            {
                Some(String::new())
            }
            _ => after.iter().try_fold(String::new(), |mut patterns, step| {
                match step {
                    DecoderWrapper::Fuse(_) => {}
                    DecoderWrapper::Strip(rule) if rule.stop == 0 => patterns.push(rule.content),
                    DecoderWrapper::Replace(_) => {
                        patterns.push_str(&Self::replacement_chars(step)?);
                    }
                    _ => return None,
                }
                Some(patterns)
            }),
        }?;
        let lone_strip_patterns = Self::lone_strip_patterns(bytes, &after);
        Some(Self {
            tokenizer,
            before,
            bytes,
            after,
            pattern_chars,
            lone_strip_patterns,
        })
    }

    fn lone_strip_patterns(
        bytes: Option<&DecoderWrapper>,
        after: &[&DecoderWrapper],
    ) -> Option<String> {
        let mut joined = matches!(bytes, Some(DecoderWrapper::ByteLevel(_)));
        let mut strips = 0;
        let mut patterns = String::new();
        for step in after {
            match step {
                DecoderWrapper::Fuse(_) => joined = true,
                DecoderWrapper::Strip(rule)
                    if joined
                        && patterns.is_empty()
                        && (rule.start, rule.stop) == (1, 0)
                        && rule.content.is_ascii() =>
                {
                    strips += 1;
                }
                DecoderWrapper::Replace(_) => patterns.push_str(&Self::replacement_chars(step)?),
                _ => return None,
            }
        }
        (strips == 1).then_some(patterns)
    }

    fn replacement_chars(step: &DecoderWrapper) -> Option<String> {
        let rule = serde_json::to_value(step).ok()?;
        let pattern = &rule["pattern"];
        if let Some(literal) = pattern["String"].as_str() {
            return (!literal.is_empty()).then(|| literal.to_owned());
        }
        let regex = pattern["Regex"].as_str()?;
        let plain = |ch: char| ch.is_alphanumeric() || matches!(ch, ' ' | '+');
        regex
            .split('|')
            .all(|run| !run.is_empty() && run.chars().all(plain))
            .then(|| regex.replace(['+', '|'], ""))
    }

    /// The piece of `id` as it enters the byte stage.
    fn spelling(&self, id: TokenIdType, first: bool) -> Option<String> {
        let mut piece = self.tokenizer.id_to_token(id)?;
        for step in &self.before {
            let pieces = match step {
                DecoderWrapper::Metaspace(_) if !first => vec![String::new(), piece],
                DecoderWrapper::Metaspace(_)
                | DecoderWrapper::Replace(_)
                | DecoderWrapper::Strip(_) => vec![piece],
                _ => return None,
            };
            piece = step.decode_chain(pieces).ok()?.pop()?;
        }
        Some(piece)
    }

    /// The bytes the piece of `id` carries into the byte stage at its position.
    pub fn raw_bytes(&self, id: TokenIdType, first: bool) -> Option<Vec<u8>> {
        let stage = self.bytes?;
        let piece = self.spelling(id, first)?;
        Some(match stage {
            DecoderWrapper::ByteFallback(_) => match byte_token(&piece) {
                Some(byte) => vec![byte],
                None => piece.into_bytes(),
            },
            _ => {
                let mut bytes = Vec::new();
                push_token_bytes(&piece, &mut bytes);
                bytes
            }
        })
    }

    /// Whether a ByteLevel stage, dropping the unfinished final character of `raw`, cuts inside one
    /// of the tokens whose byte lengths are `lengths`; false without a ByteLevel stage.
    pub fn end_cuts_token(&self, raw: &[u8], lengths: &[usize]) -> bool {
        if !matches!(self.bytes, Some(DecoderWrapper::ByteLevel(_))) {
            return false;
        }
        let mut kept = cut_start(raw);
        for &length in lengths {
            if kept < length {
                return kept > 0;
            }
            kept -= length;
        }
        false
    }

    /// Whether a pending window ending with `id` still ends in U+FFFD that no later stage can
    /// change, so the window can skip another render.
    pub fn holds_after_prefix(&self, id: TokenIdType) -> bool {
        if self.pattern_chars.contains(char::REPLACEMENT_CHARACTER) {
            return false;
        }
        let Some(piece) = self.spelling(id, false) else {
            return false;
        };
        match self.bytes {
            Some(DecoderWrapper::ByteLevel(_)) => {
                let mut bytes = Vec::new();
                push_token_bytes(&piece, &mut bytes);
                cut_start(&bytes) < bytes.len() || bytes.ends_with("�".as_bytes())
            }
            Some(DecoderWrapper::ByteFallback(_)) => piece.ends_with('�'),
            None => match self.after.as_slice() {
                [step @ (DecoderWrapper::WordPiece(_) | DecoderWrapper::Metaspace(_))] => step
                    .decode_chain(vec![String::new(), piece])
                    .is_ok_and(|text| text.last().is_some_and(|s| s.ends_with('�'))),
                _ => false,
            },
            _ => false,
        }
    }

    /// The part of the raw bytes of `ids` that every later stage leaves in place after `window`.
    pub fn preserved_range(
        &self,
        window: impl Iterator<Item = TokenIdType> + Clone,
        ids: impl IntoIterator<Item = TokenIdType>,
        pending: &[u8],
        raw: &[u8],
    ) -> Option<Range<usize>> {
        let bytes = self.bytes?;
        let joined;
        let text = String::from_utf8_lossy(if pending.is_empty() {
            raw
        } else {
            joined = [pending, raw].concat();
            &joined
        });
        let writes_replacement = matches!(bytes, DecoderWrapper::ByteFallback(_));
        let untouched = |patterns: &str| {
            !(writes_replacement && patterns.contains(char::REPLACEMENT_CHARACTER))
                && !text.chars().any(|ch| patterns.contains(ch))
        };
        if untouched(&self.pattern_chars) {
            return Some(0..raw.len());
        }
        if self.lone_strip_patterns.as_deref().is_some_and(untouched)
            && window
                .clone()
                .enumerate()
                .any(|(i, id)| self.spelling(id, i == 0).is_some_and(|s| !s.is_empty()))
        {
            return Some(0..raw.len());
        }
        let mut spellings = window
            .enumerate()
            .map(|(i, id)| self.spelling(id, i == 0))
            .collect::<Option<Vec<_>>>()?;
        // An empty window renders no piece: `Strip` panics on an empty one.
        let mut alone = if spellings.is_empty() {
            Vec::new()
        } else {
            bytes.decode_chain(spellings.clone()).ok()?
        };
        for id in ids {
            spellings.push(self.spelling(id, spellings.is_empty())?);
        }
        let mut pieces = bytes.decode_chain(spellings).ok()?;
        let fuse = |pieces: &[String]| match pieces {
            [] => Vec::new(),
            _ => vec![pieces.concat()],
        };
        let mut kept = 0..raw.len();
        let mut suffix = 0..text.len();
        for step in &self.after {
            let (next, next_alone) = match step {
                DecoderWrapper::Fuse(_) => (fuse(&pieces), fuse(&alone)),
                DecoderWrapper::Strip(_) | DecoderWrapper::Replace(_) => (
                    step.decode_chain(pieces.clone()).ok()?,
                    step.decode_chain(alone.clone()).ok()?,
                ),
                _ => return None,
            };
            let unchanged =
                matches!(step, DecoderWrapper::Fuse(_)) || (next == pieces && next_alone == alone);
            match (step, pieces.as_slice(), next.as_slice()) {
                _ if unchanged => {}
                (DecoderWrapper::Strip(rule), [whole], [_])
                    if pending.is_empty() && *whole == text[suffix.clone()] =>
                {
                    let front = whole
                        .chars()
                        .take(rule.start)
                        .take_while(|&ch| ch == rule.content)
                        .map(char::len_utf8)
                        .sum::<usize>();
                    if !raw[kept.clone()].starts_with(&whole.as_bytes()[..front]) {
                        return None;
                    }
                    kept.start += front;
                    suffix.start += front;
                }
                _ if Self::preserves_suffix(
                    &pieces,
                    &next,
                    &text[suffix.clone()],
                    [alone.last(), next_alone.last()],
                ) => {}
                _ => return None,
            }
            pieces = next;
            alone = next_alone;
        }
        Some(kept)
    }

    fn preserves_suffix(
        pieces: &[String],
        next: &[String],
        mut suffix: &str,
        [alone, alone_next]: [Option<&String>; 2],
    ) -> bool {
        for (before, after) in pieces.iter().zip(next).rev() {
            if suffix.is_empty() {
                return true;
            }
            if let Some(rest) = suffix.strip_suffix(before.as_str()) {
                if before != after {
                    return false;
                }
                suffix = rest;
            } else {
                let (Some(prefix), Some(expected)) =
                    (before.strip_suffix(suffix), after.strip_suffix(suffix))
                else {
                    return false;
                };
                let alone_next = alone_next.map_or("", String::as_str);
                return alone
                    .map_or("", String::as_str)
                    .strip_prefix(prefix)
                    .is_some_and(|rest| alone_next.strip_prefix(expected) == Some(rest));
            }
        }
        suffix.is_empty()
    }

    /// How many pending ByteFallback bytes the byte token `id` completes into a character, one
    /// retained id each; 0 when it completes none.
    pub fn pending_tokens(&self, pending: &[u8], id: TokenIdType) -> usize {
        if pending.is_empty() || !matches!(self.bytes, Some(DecoderWrapper::ByteFallback(_))) {
            return 0;
        }
        let Some(byte) = self.spelling(id, false).as_deref().and_then(byte_token) else {
            return 0;
        };
        if std::str::from_utf8(&[pending, &[byte]].concat()).is_ok() {
            pending.len()
        } else {
            0
        }
    }

    /// For each of `ids`, one stretch of the stream, the latest index a window ending there may
    /// begin at and still decode as the stream does; `None` while there is no such index.
    pub fn window_starts(&self, ids: &[TokenIdType]) -> Vec<Option<usize>> {
        let patterns = self.pattern_chars.as_str();
        let joins = |ch: char| patterns.contains(ch);
        let positional = self
            .before
            .iter()
            .any(|step| matches!(step, DecoderWrapper::Metaspace(_)));
        let mut starts = Vec::with_capacity(ids.len());
        let mut latest = None;
        let mut unfinished = Vec::new();
        let mut from = 0;
        for (index, &id) in ids.iter().enumerate() {
            let piece = self.spelling(id, index == 0).unwrap_or_default();
            let restart =
                if positional && index > 0 && self.spelling(id, true).as_ref() != Some(&piece) {
                    index - 1
                } else {
                    index
                };
            match self.bytes {
                Some(DecoderWrapper::ByteLevel(_)) => {
                    let carried = unfinished.len();
                    let mut bytes = std::mem::take(&mut unfinished);
                    push_token_bytes(&piece, &mut bytes);
                    let mut offset = 0;
                    for chunk in bytes.utf8_chunks() {
                        for (at, ch) in chunk.valid().char_indices() {
                            if !joins(ch) {
                                latest = Some(if offset + at < carried { from } else { restart });
                            }
                        }
                        offset += chunk.valid().len();
                        let invalid = chunk.invalid();
                        let open = offset + invalid.len() == bytes.len()
                            && std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none());
                        if open {
                            if offset >= carried {
                                from = restart;
                            }
                            unfinished = invalid.to_vec();
                        }
                        offset += invalid.len();
                    }
                }
                Some(DecoderWrapper::ByteFallback(_)) if byte_token(&piece).is_some() => {}
                _ => {
                    if piece.chars().any(|ch| !joins(ch)) {
                        latest = Some(restart);
                    }
                }
            }
            starts.push(latest);
        }
        starts
    }
}

/// Turns token ids back into text, whole or one generated token at a time.
pub trait Decoder: Send + Sync {
    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String>;

    /// Bytes of one sampled token, where the decoder has a byte-level vocabulary.
    /// An empty slice denotes a skipped special token.
    fn decoded_token_bytes(&self, _id: TokenIdType, _skip_special_tokens: bool) -> Option<&[u8]> {
        None
    }

    /// Whether the configured decoder contains ByteFallback byte-run buffering.
    fn uses_byte_fallback(&self) -> bool {
        false
    }

    /// `None` for a special or added token, an unknown id, or a vocabulary whose pieces are not raw
    /// bytes.
    fn token_bytes(&self, _token_id: TokenIdType) -> Option<Vec<u8>> {
        None
    }

    /// A decoder whose final text no longer starts with what it emitted reports `prefix_mismatch`
    /// and returns the remainder instead of failing.
    fn finish_decode(
        &self,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<DecodeStep> {
        let step = if ids.len() <= *prefix_index {
            DecodeStep::default()
        } else {
            past_emitted(&self.decode(ids, skip_special_tokens)?, prefix)
        };
        ids.clear();
        prefix.clear();
        *prefix_index = 0;
        Ok(step)
    }

    /// `finish_decode` for a window that has held every id since the stream began (no seed tokens).
    /// A decoder that wraps another and forwards `finish_decode` to it forwards this method too.
    fn finish_unseeded_decode(
        &self,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<DecodeStep> {
        self.finish_decode(ids, prefix, prefix_index, skip_special_tokens)
    }

    /// Called once per generated token with the stream's `ids`, `prefix` and `prefix_index`;
    /// returns the text that became final, `None` while the step adds no complete text.
    fn decode_step(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<Option<String>> {
        if prefix.is_empty() && !ids.is_empty() {
            let new_prefix = self.decode(ids, skip_special_tokens)?;
            if !new_prefix.ends_with('�') {
                *prefix = new_prefix;
                *prefix_index = ids.len();
            }
        }

        ids.push(token_id);
        let string = self.decode(ids, skip_special_tokens)?;

        if string.len() > prefix.len() && !string.ends_with('�') {
            let mut split_at = prefix.len();
            while !string.is_char_boundary(split_at) && split_at > 0 {
                split_at -= 1;
            }

            let new_text = string[split_at..].to_string();

            let new_prefix_len = ids.len() - *prefix_index;
            ids.drain(..*prefix_index);
            *prefix_index = new_prefix_len;
            *prefix = self.decode(ids, skip_special_tokens)?;

            Ok(Some(new_text))
        } else {
            Ok(None)
        }
    }

    /// Unlike client output, this must observe a stop at its original generated-token count.
    fn decode_step_eager(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<Option<String>> {
        self.decode_step(token_id, ids, prefix, prefix_index, skip_special_tokens)
    }

    /// [`decode_step`](Self::decode_step), or [`decode_step_eager`](Self::decode_step_eager) when
    /// `eager` is set, with a report of whether the backend recovered from a rewritten prefix.
    fn decode_step_reporting(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
        eager: bool,
    ) -> Result<DecodeStep> {
        let text = if eager {
            self.decode_step_eager(token_id, ids, prefix, prefix_index, skip_special_tokens)?
        } else {
            self.decode_step(token_id, ids, prefix, prefix_index, skip_special_tokens)?
        };
        Ok(DecodeStep {
            text,
            prefix_mismatch: false,
        })
    }

    /// [`decode_step_reporting`](Self::decode_step_reporting), with the step's text appended to
    /// `out` instead of returned in a string of its own.
    #[expect(clippy::too_many_arguments)]
    fn decode_step_into(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
        eager: bool,
        out: &mut String,
    ) -> Result<AppendedStep> {
        let step = self.decode_step_reporting(
            token_id,
            ids,
            prefix,
            prefix_index,
            skip_special_tokens,
            eager,
        )?;
        Ok(AppendedStep {
            appended: append_step_text(step.text, out),
            prefix_mismatch: step.prefix_mismatch,
        })
    }

    /// Each token must decode the same wherever it stands in the stream; `None` means callers use
    /// `decode_step`.
    fn incremental_decoder(
        &self,
        skip_special_tokens: bool,
    ) -> Option<Box<dyn IncrementalDecoder>> {
        let _ = skip_special_tokens;
        None
    }

    /// It may depend on a token's position, so callers that replay context windows must use
    /// [`incremental_decoder`](Self::incremental_decoder).
    #[inline]
    fn sequence_decoder(&self, skip_special_tokens: bool) -> Option<Box<dyn IncrementalDecoder>> {
        self.incremental_decoder(skip_special_tokens)
    }
}

/// A model's encoder and decoder together, with its vocabulary, special tokens and chat template.
pub trait Tokenizer: Encoder + Decoder {
    fn vocab_size(&self) -> usize;
    fn get_special_tokens(&self) -> &SpecialTokens;
    fn token_to_id(&self, token: &str) -> Option<TokenIdType>;
    fn id_to_token(&self, id: TokenIdType) -> Option<String>;

    /// The tokenizer as `Any`, so a caller can downcast it to its concrete type.
    fn as_any(&self) -> &dyn std::any::Any;

    /// The `response_template` object of `tokenizer_config.json`, if any.
    fn response_template(&self) -> Option<&serde_json::Value> {
        None
    }

    /// The async Python renderer of a registered checkpoint without a native or Jinja renderer;
    /// `None` when none is loaded.
    fn python_chat_renderer(&self) -> Option<&PythonChatRenderer> {
        None
    }

    /// Whether starting the Python chat renderer failed, so a registration could retry it.
    fn python_chat_startup_failed(&self) -> bool {
        false
    }

    fn apply_chat_template(
        &self,
        _messages: &[serde_json::Value],
        _params: ChatTemplateParams,
    ) -> Result<String> {
        Err(anyhow::anyhow!(
            "Chat template not supported by this tokenizer"
        ))
    }

    /// Renders as `apply_chat_template` does, with `assistant_prefix` appended when given, and
    /// says how to encode the result.
    fn apply_chat_template_with_encoding(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        let continued_final_message = params.continue_final_message;
        let generation_prompt_unless_continued = params.generation_prompt_unless_continued();
        let mut text = self.apply_chat_template(messages, params)?;
        if let Some(prefix) = assistant_prefix {
            text.push_str(prefix);
        }
        Ok(ChatTemplateOutput {
            text,
            encoding: PromptEncoding::FromText,
            unbilled_prompt_tokens: 0,
            continued_final_message,
            generation_prompt: generation_prompt_unless_continued && !continued_final_message,
        })
    }

    /// [`Self::apply_chat_template_with_encoding`] on messages the caller hands over.
    fn apply_chat_template_with_encoding_owned(
        &self,
        messages: Vec<serde_json::Value>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        self.apply_chat_template_with_encoding(&messages, params, assistant_prefix)
    }

    /// [`Self::apply_chat_template_with_encoding_owned`] with trusted control spans.
    /// Applied and validated (bounds, UTF-8 boundaries, non-overlapping, solely
    /// control tokens) only on marked Jinja templates; unmarked templates, native
    /// renderers, and this default ignore `control_spans` without checking them.
    /// Offsets index raw string `content` before control marks are stripped.
    fn apply_chat_template_with_encoding_and_controls(
        &self,
        messages: Vec<serde_json::Value>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
        control_spans: &[ControlSpan],
    ) -> Result<ChatTemplateOutput> {
        let _ = control_spans;
        self.apply_chat_template_with_encoding_owned(messages, params, assistant_prefix)
    }

    fn chat_template_content_format(&self) -> ChatTemplateContentFormat {
        ChatTemplateContentFormat::default()
    }

    /// The content format of the template a request renders through, which can differ by whether
    /// the request declares tools.
    fn chat_template_content_format_for_request(
        &self,
        has_tools: bool,
    ) -> ChatTemplateContentFormat {
        let _ = has_tools;
        self.chat_template_content_format()
    }

    /// Whether the template selected for `tools` (`None`, `Some(0)`, or `Some(n)`) refuses several calls in one message.
    fn one_call_a_message(&self, tools: Option<usize>) -> bool {
        let _ = tools;
        false
    }

    /// `None` when the renderer's role rewrites and merge leave the request order. `tools` is
    /// `None` without a tools list and `Some(0)` for an empty one, which picks the with-tools
    /// template; the places of merged messages whose media reach no prompt are left out.
    fn rendered_message_order(&self, roles: &[&str], tools: Option<usize>) -> Option<Vec<usize>> {
        let _ = (roles, tools);
        None
    }

    /// `None` unless the renderer writes each run of tool results in the order of the last
    /// `tool_calls` list ahead of it (a run behind an empty list stays) and that moves a message.
    fn rendered_tool_result_order(&self, turns: &[ToolTurn<'_>]) -> Option<Vec<usize>> {
        let _ = turns;
        None
    }

    /// Get the thinking toggle support for this template.
    fn thinking_toggle(&self) -> ThinkingToggle {
        ThinkingToggle::None
    }

    /// The variable name the template uses for the thinking toggle.
    fn thinking_key_name(&self) -> Option<ThinkingKeyName> {
        None
    }

    /// `chat_template_kwargs.reasoning_effort` values that switch this
    /// tokenizer's renderer into thinking mode. Empty for renderers that
    /// don't interpret the kwarg natively.
    fn native_reasoning_effort_values(&self) -> &'static [&'static str] {
        &[]
    }

    /// `chat_template_kwargs.reasoning_effort` values that switch this tokenizer's renderer out of
    /// thinking mode.
    fn native_reasoning_effort_off_values(&self) -> &'static [&'static str] {
        &[]
    }

    /// Whether the template injects `<think>` in the generation prompt.
    fn think_in_prefill(&self) -> bool {
        false
    }

    /// Whether the generation prompt leaves a `<think>` block open; a closed `<think></think>`
    /// makes `think_in_prefill` true and this false.
    fn prefill_opens_think_block(&self) -> bool {
        self.think_in_prefill()
    }

    /// Renderer behaviours the gateway mirrors when it prepares a request.
    fn renderer_capabilities(&self) -> RendererCapabilities {
        RendererCapabilities::default()
    }

    /// Whether the Messages API must pass its explicit thinking toggle in the renderer's boolean
    /// kwarg, so that it takes precedence over the renderer's native reasoning effort.
    fn messages_thinking_overrides_effort(&self) -> bool {
        false
    }

    /// Whether a caller must hand the renderer an empty `tool_calls` list rather than drop it:
    /// true where [`Self::rendered_tool_result_order`] resets on an empty `ToolTurn::Calls`
    /// (DeepSeek V4 and V4.1, whose renderers reset only where the key is present).
    fn keeps_empty_tool_calls(&self) -> bool {
        false
    }

    /// `true` where the answer is not known; the gateway leaves out a kwarg the renderer never
    /// reads.
    fn template_reads(&self, _name: &str) -> bool {
        true
    }

    /// The gateway arms its reasoning parser from the same answer; `None` means the gateway's
    /// generic resolution applies.
    fn native_thinking_mode(
        &self,
        _template_kwargs: Option<&HashMap<String, serde_json::Value>>,
        _thinking: Option<bool>,
    ) -> Option<bool> {
        None
    }

    fn set_chat_template(&mut self, _template: String) -> Result<()> {
        Err(anyhow::anyhow!(
            "set_chat_template is not supported by this tokenizer"
        ))
    }

    /// A multimodal placeholder token can lie past the vocabulary; a vocabulary whose size leaves
    /// added tokens out overrides this. `None` for an empty vocabulary.
    fn max_token_id(&self) -> Option<TokenIdType> {
        self.vocab_size()
            .checked_sub(1)
            .map(|id| TokenIdType::try_from(id).unwrap_or(TokenIdType::MAX))
    }

    /// EOS token IDs for stop detection.
    fn eos_token_ids(&self) -> &[TokenIdType] {
        &[]
    }

    /// A cache that splits text at special tokens must not split inside one of these, since a
    /// special token can be a substring of a longer added token.
    fn added_token_strings(&self) -> Vec<String> {
        Vec::new()
    }

    /// A cache that splits text at special tokens does not split at any of these, whatever a
    /// configuration calls them.
    fn added_tokens_after_normalization(&self) -> Vec<String> {
        Vec::new()
    }
}

/// The result of encoding text; every variant gives its token ids.
#[derive(Debug, Clone)]
pub enum Encoding {
    Hf(Box<tokenizers::tokenizer::Encoding>),
    Plain(Vec<TokenIdType>),
    Tiktoken(Vec<TokenIdType>),
}

impl Encoding {
    /// Returns a reference to token IDs - zero-copy operation.
    #[inline]
    pub fn token_ids(&self) -> &[TokenIdType] {
        match self {
            Encoding::Hf(inner) => inner.get_ids(),
            Encoding::Plain(inner) => inner,
            Encoding::Tiktoken(inner) => inner,
        }
    }

    /// The token ids, moved out of the encoding without a copy except for `Hf`, which copies them.
    pub fn into_token_ids(self) -> Vec<TokenIdType> {
        match self {
            Encoding::Hf(inner) => inner.get_ids().to_vec(),
            Encoding::Plain(inner) | Encoding::Tiktoken(inner) => inner,
        }
    }

    /// Get a hash of the token IDs for caching purposes.
    pub fn get_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }
}

impl Hash for Encoding {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Encoding::Hf(inner) => inner.get_ids().hash(state),
            Encoding::Plain(inner) => inner.hash(state),
            Encoding::Tiktoken(inner) => inner.hash(state),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpecialTokens {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unk_token: Option<String>,
    pub sep_token: Option<String>,
    pub pad_token: Option<String>,
    pub cls_token: Option<String>,
    pub mask_token: Option<String>,
    pub additional_special_tokens: Vec<String>,
}

impl SpecialTokens {
    pub(crate) fn contains(&self, text: &str) -> bool {
        [
            &self.bos_token,
            &self.eos_token,
            &self.unk_token,
            &self.sep_token,
            &self.pad_token,
            &self.cls_token,
            &self.mask_token,
        ]
        .into_iter()
        .flatten()
        .chain(&self.additional_special_tokens)
        .any(|token| token == text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_fallback_reads_the_normalized_spelling_after_replacements() {
        use tokenizers::{models::wordlevel::WordLevel, normalizers::Lowercase, AddedToken};

        let mut tokenizer = HfTokenizer::new(WordLevel::default());
        tokenizer
            .with_normalizer(Some(Lowercase))
            .expect("lowercase");
        tokenizer
            .add_special_tokens([AddedToken::from("<0XC3>", true).normalized(true)])
            .expect("added token");
        let id = tokenizer.token_to_id("<0XC3>").expect("token id");
        assert_eq!(tokenizer.id_to_token(id).as_deref(), Some("<0xc3>"));
        for (pattern, expected) in [("<0xc3>", "ok�".as_bytes()), ("<0XC3>", &[0xc3][..])] {
            let decoder: DecoderWrapper = serde_json::from_value(serde_json::json!({
                "type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": pattern}, "content": "ok�"},
                    {"type": "ByteFallback"}
                ]
            }))
            .expect("decoder");
            tokenizer.with_decoder(Some(decoder));
            let chain = DecoderChain::new(&tokenizer).expect("a decoder");
            assert_eq!(chain.raw_bytes(id, true).as_deref(), Some(expected));
        }
    }

    #[test]
    fn a_window_starts_where_the_latest_unjoinable_character_begins() {
        use serde_json::json;

        let vocab = [
            "Ã", "©Ã", "©", "Hello", "x", " world", "<0xC3>", "<0xA9>", "p", "[UNK]", "a▁",
        ];
        let vocab: serde_json::Map<_, _> = vocab
            .iter()
            .enumerate()
            .map(|(id, piece)| (piece.to_string(), json!(id)))
            .collect();
        let replace = |pattern, content| json!({"type": "Replace", "pattern": {"String": pattern}, "content": content});
        let byte_level = json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
        });
        let fallback = json!({"type": "ByteFallback"});
        let strip = json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
        let metaspace =
            json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"});
        let wordpiece = json!({"type": "WordPiece", "prefix": "##", "cleanup": true});
        let ctc = json!({
            "type": "CTC", "pad_token": "<pad>", "word_delimiter_token": "|", "cleanup": true
        });
        let each_piece = vec![Some(0), Some(1), Some(2)];
        for (decoders, ids, expected) in [
            (json!([wordpiece]), vec![3, 4, 5], each_piece.clone()),
            (json!([ctc]), vec![3, 4, 5], each_piece),
            (
                json!([byte_level, replace("t", "�")]),
                vec![0, 1, 1, 1, 2],
                vec![None, Some(0), Some(1), Some(2), Some(3)],
            ),
            (
                json!([byte_level, {"type": "Replace", "pattern": {"Regex": "t+|z+"}, "content": "X"}]),
                vec![0, 1, 1, 1, 2],
                vec![None, Some(0), Some(1), Some(2), Some(3)],
            ),
            (
                json!([byte_level, replace("é", "e")]),
                vec![0, 1, 2],
                vec![None, None, None],
            ),
            (
                json!([replace("x", ""), {"type": "Fuse"}, strip]),
                vec![3, 4, 5],
                vec![Some(0), Some(0), Some(2)],
            ),
            (
                json!([fallback, {"type": "Fuse"}]),
                vec![6, 7, 8, 6],
                vec![None, None, Some(2), Some(2)],
            ),
            (
                json!([metaspace, fallback, {"type": "Fuse"}, replace("ab", "X")]),
                vec![8, 10, 10, 4],
                vec![Some(0), Some(0), Some(1), Some(3)],
            ),
            (
                json!([metaspace, byte_level, replace("ab", "X")]),
                vec![8, 10, 10, 4],
                vec![Some(0), Some(0), Some(1), Some(3)],
            ),
        ] {
            let definition = json!({
                "version": "1.0", "added_tokens": [],
                "decoder": {"type": "Sequence", "decoders": decoders},
                "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab}
            });
            let tokenizer: HfTokenizer = definition.to_string().parse().expect("a tokenizer");
            let chain = DecoderChain::new(&tokenizer).expect("a decoder");
            assert_eq!(chain.window_starts(&ids), expected, "{decoders}");
        }
    }

    #[test]
    fn only_the_stages_the_scores_can_follow_build_a_chain() {
        use serde_json::json;

        let byte_level = json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
        });
        let fallback = json!({"type": "ByteFallback"});
        let regex =
            |pattern| json!({"type": "Replace", "pattern": {"Regex": pattern}, "content": "X"});
        let strip =
            |start, stop| json!({"type": "Strip", "content": " ", "start": start, "stop": stop});
        let metaspace =
            json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"});
        for (decoders, followed) in [
            (json!([byte_level, strip(0, 1)]), false),
            (json!([fallback, {"type": "Fuse"}, strip(1, 1)]), false),
            (json!([byte_level, regex("a.b")]), false),
            (json!([byte_level, regex("^a$|z")]), false),
            (json!([fallback, regex("^a$"), {"type": "Fuse"}]), false),
            (json!([fallback, metaspace]), false),
            (json!([byte_level, fallback]), false),
            (json!([metaspace, {"type": "Fuse"}]), false),
            (json!([{"type": "BPEDecoder", "suffix": "</w>"}]), false),
            (json!([byte_level, regex("t+|z+")]), true),
            (json!([fallback, {"type": "Fuse"}, strip(1, 0)]), true),
            (json!([regex("t"), metaspace]), true),
        ] {
            let definition = json!({
                "version": "1.0", "added_tokens": [],
                "decoder": {"type": "Sequence", "decoders": decoders},
                "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0}}
            });
            let tokenizer: HfTokenizer = definition.to_string().parse().expect("a tokenizer");
            assert_eq!(
                DecoderChain::new(&tokenizer).is_some(),
                followed,
                "{decoders}"
            );
        }
    }

    #[test]
    fn only_a_suffix_that_must_stay_incomplete_can_skip_a_render() {
        use serde_json::json;

        let byte_level = json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
        });
        let replace = |pattern| json!({"type": "Replace", "pattern": pattern, "content": "X"});
        for (decoders, holds) in [
            (
                json!([byte_level, replace(json!({"String": "t"}))]),
                vec![0, 1, 3],
            ),
            (
                json!([byte_level, replace(json!({"Regex": "t+"}))]),
                vec![0, 1, 3],
            ),
            (json!([byte_level, replace(json!({"String": "�"}))]), vec![]),
            (json!([{"type": "ByteFallback"}, {"type": "Fuse"}]), vec![3]),
            (
                json!([{"type": "WordPiece", "prefix": "##", "cleanup": true}]),
                vec![3],
            ),
        ] {
            let definition = json!({
                "version": "1.0", "added_tokens": [],
                "decoder": {"type": "Sequence", "decoders": decoders},
                "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {
                    "Ã": 0, "©Ã": 1, "©": 2, "x�": 3, "<0xC3>": 4, "[UNK]": 5
                }}
            });
            let tokenizer: HfTokenizer = definition.to_string().parse().expect("a tokenizer");
            let chain = DecoderChain::new(&tokenizer).expect("a decoder");
            let held: Vec<_> = (0..6).filter(|&id| chain.holds_after_prefix(id)).collect();
            assert_eq!(held, holds, "{decoders}");
        }
    }

    #[test]
    fn an_encoding_that_owns_its_ids_hands_them_out_without_a_copy() {
        for owned in [Encoding::Plain, Encoding::Tiktoken] {
            let ids = vec![7u32, 8, 9];
            let buffer = ids.as_ptr();
            let taken = owned(ids).into_token_ids();
            assert_eq!(taken, [7, 8, 9]);
            assert_eq!(taken.as_ptr(), buffer, "the vector moved, not copied");
        }
    }
}
