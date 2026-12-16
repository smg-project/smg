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
    python_chat::PythonChatRenderer,
};

/// Type alias for token IDs
pub type TokenIdType = u32;

/// An encode a renderer prepared while applying the chat template but left
/// for the caller to run. Built only inside this crate.
///
/// Run it exactly where `encode(&text, false)` would otherwise run: the caller
/// picks the thread, so the work goes through the same offload as a flat
/// encode. A flat encode of the prompt text does not reproduce these ids.
/// Wrappers that implement `Tokenizer` over another tokenizer must forward
/// `apply_chat_template_with_encoding` so the job survives.
#[must_use = "run it where you would encode the prompt text; a flat encode yields different ids"]
pub struct EncodeJob(Box<dyn FnOnce() -> Result<Encoding> + Send + 'static>);

impl EncodeJob {
    pub(crate) fn new(f: impl FnOnce() -> Result<Encoding> + Send + 'static) -> Self {
        Self(Box::new(f))
    }

    /// Perform the encode.
    pub fn run(self) -> Result<Encoding> {
        (self.0)()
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
    /// Resolve and preprocess media using the model's multimodal configuration.
    #[default]
    Preprocess,
    /// The template renders media as plain text. Preserve authored content order
    /// and skip media processing; the resulting prompt needs only text tokenization.
    TemplateText,
    /// Accept text conversations only.
    TextOnly,
}

/// The model family a checkpoint declares in its `config.json`, for the
/// families a caller reads beyond the renderer in use: a checkpoint of a
/// family with a native renderer can render through a chat template instead
/// (its own, or one the operator sets) and is still that family. More
/// families may be named later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckpointFamily {
    /// DeepSeek V4: the `DeepseekV4ForCausalLM` architecture.
    DeepseekV4,
    /// DeepSeek V4.1: the `DeepseekV41ForCausalLM` architecture, or the
    /// `deepseek_v41` model type.
    DeepseekV41,
}

/// One message of a chat request, as a renderer reads it to write the tool
/// results of a turn in the order of their calls: what
/// [`Tokenizer::rendered_tool_result_order`] is asked with, one a message, in
/// request order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolTurn<'a> {
    /// An assistant message with a `tool_calls` list, an empty one too: the
    /// ids of its calls, in the order of the list.
    Calls(Vec<&'a str>),
    /// A tool message: the id of the call it answers (`tool_call_id`).
    Result(&'a str),
    /// A user message.
    User,
    /// Any other message, an assistant message without a `tool_calls` list
    /// among them.
    Other,
}

/// What renders a checkpoint's chat prompts: the model's own prompt encoder,
/// where the tokenizer has a port of it (DeepSeek V3.2, V4 and V4.1,
/// Inkling2, GLM-5.3, Kimi K2.5 and K3), or the Jinja chat template.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRenderer {
    /// The model's own prompt encoder where the tokenizer has one, the chat
    /// template otherwise. For DeepSeek's checkpoints the encoder is what
    /// DeepSeek's API serves.
    #[default]
    Auto,
    /// The model's own prompt encoder; a checkpoint without one is refused.
    Encoder,
    /// The Jinja chat template (the checkpoint's, or the one given in its
    /// place), even where the tokenizer has the model's encoder; a checkpoint
    /// without a template is refused.
    Template,
}

impl ChatRenderer {
    /// Every value, in the order `--help` lists them.
    pub const ALL: [Self; 3] = [Self::Auto, Self::Encoder, Self::Template];

    /// The value as the configuration and the command line spell it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Encoder => "encoder",
            Self::Template => "template",
        }
    }
}

impl std::fmt::Display for ChatRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ChatRenderer {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|renderer| renderer.as_str() == value)
            .ok_or_else(|| format!("{value:?} is not a chat renderer: auto, encoder or template"))
    }
}

/// Renderer behaviours the gateway mirrors when it prepares a request, so
/// the rendered prompt and the request handling never disagree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RendererCapabilities {
    /// Resolved when the renderer is loaded or its template is replaced.
    pub media_handling: MediaHandling,
    /// The renderer reads `enable_thinking` as an alias of its thinking key.
    pub enable_thinking_alias: bool,
    /// The renderer takes a `thinking_mode` of `"thinking"` or `"chat"` ahead
    /// of its thinking key (DeepSeek-V4.1's chat templates).
    pub thinking_mode_words: bool,
    /// With `add_generation_prompt` false and `continue_final_message` set
    /// the renderer continues a trailing assistant message itself (no EOS, no
    /// generation header); the gateway must keep the message instead of
    /// popping it into a text prefix.
    pub native_assistant_continuation: bool,
    /// The renderer parses tool-call `arguments` strings itself with the
    /// reference's tolerance (non-object and double-encoded values), or its
    /// template writes them as the text the request sent (a template that
    /// concatenates them cannot render an object); the gateway must forward
    /// them as written instead of pre-parsing them.
    pub raw_tool_call_arguments: bool,
    /// The renderer's reference writes a turn of its own for user and
    /// developer messages only: a `system` message after the first renders
    /// as bare text with no role marker, glued to the text before it (the
    /// assistant header after it follows the reference's own rule, not the
    /// message's role). On the Messages path the gateway renders a
    /// `system`-role message sent inside `messages[]` past the leading run
    /// of system messages (the system prompt, which every renderer writes,
    /// whether it came as the top-level `system` or as the first messages)
    /// as a user turn at its position for such a renderer; elsewhere the
    /// message is forwarded in place, for the templates that render a
    /// system turn anywhere.
    pub leading_system_only: bool,
    /// JSON constraints require reasoning outside the response body.
    pub json_requires_separate_reasoning: bool,
    /// JSON constraints start at an empty assistant body, not a partial value.
    pub json_requires_empty_assistant_prefix: bool,
}

impl RendererCapabilities {
    /// Validate reasoning separation and the optional continued assistant text
    /// for a JSON response. Return an error for an unsupported combination.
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
    /// `encode(&text, false)` is the prompt's encoding (every flat renderer).
    FromText,
    /// The renderer prepared the encode itself: run the job instead of
    /// encoding `text` (renderers whose ids are not a function of the text).
    Deferred(EncodeJob),
}

/// The applied chat template: the flat prompt string plus how to encode it.
#[derive(Debug)]
pub struct ChatTemplateOutput {
    /// The flat prompt, for logs, routing, and `original_text`.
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

/// Core encoding trait - separate from decoding for modularity
pub trait Encoder: Send + Sync {
    fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding>;
    fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>>;
}

/// Per-stream state that turns generated token ids into text one at a time.
///
/// Implementations own whatever they need (pending bytes, a decode window)
/// and must produce the text that became complete during the stream. A
/// character for which the stream ends before all of its bytes arrive is not
/// emitted.
pub trait IncrementalDecoder: Send + Sync {
    /// Feed one token; returns the text that became final with it (empty when
    /// the token only extends a multi-byte character or is skipped).
    fn step(&mut self, token_id: TokenIdType) -> Result<String>;

    /// Feed one token; appends the text that became final with it to `out`
    /// and says whether there was any (none when the token only extends a
    /// multi-byte character or is skipped). The default goes through
    /// [`step`](Self::step); a decoder that has the text at hand appends it
    /// without a string of its own per token.
    fn step_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        let text = self.step(token_id)?;
        out.push_str(&text);
        Ok(!text.is_empty())
    }

    /// The stream's end: appends complete text the decoder still holds and
    /// drops an incomplete trailing character. Invalid bytes that are not a
    /// character prefix still render as replacement characters. Says whether
    /// anything was appended. The default is for a decoder that holds nothing
    /// back between steps.
    fn finish_into(&mut self, out: &mut String) -> Result<bool> {
        let _ = out;
        Ok(false)
    }

    /// Forget all state, as for a new stream.
    fn reset(&mut self);
}

/// What one incremental decode step, or finishing a sequence, produced.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DecodeStep {
    /// Newly decoded text; `None` while the step holds an incomplete character.
    pub text: Option<String>,
    /// The decoder chain rewrote text that was already emitted (an invalid byte
    /// collapsed a byte run, a replacement spanned the emitted boundary). `text`
    /// is then the best-effort remainder: nothing already emitted is retracted.
    pub prefix_mismatch: bool,
}

impl DecodeStep {
    /// The step's text, empty when it held.
    pub fn into_text(self) -> String {
        self.text.unwrap_or_default()
    }
}

/// What one incremental decode step appended into the caller's buffer, and
/// the report the step makes ([`DecodeStep::prefix_mismatch`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AppendedStep {
    /// The step appended text; `false` while it holds an incomplete character.
    pub appended: bool,
    /// As [`DecodeStep::prefix_mismatch`].
    pub prefix_mismatch: bool,
}

/// Appends a step's text to `out`, or hands the string itself over when `out`
/// has no allocation yet (a cleared buffer kept for reuse, a stream's delta or
/// the stop jail, keeps its capacity and is appended to); whether there was
/// any.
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

/// What a window's end releases: `decoded`, the window's text, past the
/// emitted `prefix`; or, when the decode no longer starts with the emitted
/// text, what follows their common prefix, reported as a rewritten prefix
/// (nothing already emitted is retracted).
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
    /// A character outside this set cannot join a later replacement.
    pattern_chars: String,
    /// Replacement characters, where one leading strip comes ahead of them all.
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
        // The first byte stage splits the chain; without one, the leading
        // replacements spell each piece on its own.
        let index = match before.iter().position(|step| is_bytes(step)) {
            Some(index) => index,
            None => before.iter().take_while(|step| replaces(step)).count(),
        };
        let mut after = before.split_off(index);
        let bytes = after
            .first()
            .is_some_and(|step| is_bytes(step))
            .then(|| after.remove(0));
        // Each of these rewrites a piece on its own, cleanup included.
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

    /// One ASCII strip of the first character takes it from any window that spells one.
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

    /// Literal runs, their positive repetitions and nonempty alternatives
    /// cannot cross a character outside their alphabet. Other regexes keep context.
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

    /// ByteLevel drops an unfinished final character before later rewrites.
    /// A cut between pieces can omit whole tokens without splitting one.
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

    /// A pending window can skip another render if it still ends in U+FFFD
    /// and no later step can change that suffix.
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

    /// The part of the raw bytes of `ids` that every later stage leaves in place
    /// after `window`. A stage that changes the window or the window with `ids`
    /// must keep that part intact at the end and change what precedes it as it
    /// changes the window alone; a strip cuts only where the window renders nothing.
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
        // ByteFallback turns every byte of an invalid run into U+FFFD, the
        // candidate's own included; ByteLevel renders a valid character as itself.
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

    /// Whether a stage keeps `suffix` intact at the end, piece by piece, and
    /// changes the text before it as it changes the window's own last piece,
    /// leaving the rest of that piece (its unfinished character) alone.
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

    /// Only a continuation can take an unfinished ByteFallback character
    /// out of the replay prefix. Each pending byte has one retained id.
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

    /// Where a decode window may begin for each of `ids`, one stretch of the
    /// stream: at the first piece of the latest character up to it that no
    /// later stage can join with what follows, and that a window from there
    /// decodes as the stream does. A byte run's characters do not count: a
    /// later byte can still turn the run into replacement characters.
    pub fn window_starts(&self, ids: &[TokenIdType]) -> Vec<Option<usize>> {
        let patterns = self.pattern_chars.as_str();
        let joins = |ch: char| patterns.contains(ch);
        let positional = self
            .before
            .iter()
            .any(|step| matches!(step, DecoderWrapper::Metaspace(_)));
        let mut starts = Vec::with_capacity(ids.len());
        let mut latest = None;
        // The bytes of the unfinished character a byte-level window ends in,
        // and the piece its first byte came from.
        let mut unfinished = Vec::new();
        let mut from = 0;
        for (index, &id) in ids.iter().enumerate() {
            let piece = self.spelling(id, index == 0).unwrap_or_default();
            // Keep a predecessor when making this piece first would change its spelling.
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

/// Core decoding trait - can be implemented independently
pub trait Decoder: Send + Sync {
    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String>;

    /// Whether the configured decoder contains ByteFallback byte-run buffering.
    fn uses_byte_fallback(&self) -> bool {
        false
    }

    /// The exact bytes an ordinary token adds to decoded output, for a
    /// vocabulary of byte strings. `None` for a special or added token, an
    /// unknown id, or a vocabulary whose pieces are not raw bytes.
    fn token_bytes(&self, _token_id: TokenIdType) -> Option<Vec<u8>> {
        None
    }

    /// Release text buffered by incremental decoding at end of input. A
    /// decoder whose final text no longer starts with what it emitted reports
    /// `prefix_mismatch` and returns the remainder instead of failing. The
    /// default releases what [`decode_step`](Self::decode_step) holds: the
    /// window's decode past the emitted prefix, and leaves the window empty.
    /// A decoder backed by raw bytes overrides this so it can distinguish an
    /// incomplete suffix from invalid bytes or a literal replacement
    /// character (see [`IncrementalDecoder::finish_into`]).
    fn finish_decode(
        &self,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<DecodeStep> {
        // Nothing past the emitted text: a stream that ended on a settled
        // token, or a seeded sequence that generated nothing.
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

    /// [`finish_decode`](Self::finish_decode) for a stream whose window has
    /// held every id since it began (a [`Sequence`](crate::Sequence) made
    /// without seed tokens): a decoder may read the last byte run of such a
    /// window more closely than of one that holds only a stream's tail. The
    /// default is [`finish_decode`](Self::finish_decode). A decoder that
    /// wraps another and forwards `finish_decode` to it forwards this method
    /// too.
    fn finish_unseeded_decode(
        &self,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<DecodeStep> {
        self.finish_decode(ids, prefix, prefix_index, skip_special_tokens)
    }

    /// Incremental decode step — called once per generated token.
    ///
    /// Maintains mutable state (`ids`, `prefix`, `prefix_index`) across calls to
    /// produce incremental text output. The default implementation uses the
    /// double-decode algorithm (decode prefix, decode prefix+new, diff).
    ///
    /// HuggingFace overrides this with its own copy of that algorithm run on the
    /// concrete tokenizer (no trait-method overhead for the two `decode()`
    /// calls) which, where the decode no longer starts with the emitted text,
    /// emits the remainder instead of failing (see
    /// [`decode_step_reporting`](Self::decode_step_reporting) for the report).
    fn decode_step(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<Option<String>> {
        // Recompute prefix if empty (first call or after incomplete UTF-8)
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
            // Find char-safe split point
            let mut split_at = prefix.len();
            while !string.is_char_boundary(split_at) && split_at > 0 {
                split_at -= 1;
            }

            let new_text = string[split_at..].to_string();

            // Drain consumed tokens and cache new prefix for next call
            let new_prefix_len = ids.len() - *prefix_index;
            ids.drain(..*prefix_index);
            *prefix_index = new_prefix_len;
            *prefix = self.decode(ids, skip_special_tokens)?;

            Ok(Some(new_text))
        } else {
            Ok(None)
        }
    }

    /// Eager text observation for engine-side stop matching. Unlike client
    /// output, this must observe a stop at its original generated-token count.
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

    /// [`decode_step`](Self::decode_step) (or the eager variant) with the
    /// step's diagnostics: a backend that recovers from a rewritten prefix
    /// reports it here. The default reports nothing.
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

    /// [`decode_step_reporting`](Self::decode_step_reporting), with the
    /// step's text appended to `out` instead of returned in a string of its
    /// own: a stream that collects its text in one buffer takes each token's
    /// text without a string per token. The default appends the reporting
    /// step's text; a backend whose step can write the text straight from its
    /// tables overrides it.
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

    /// A dedicated per-stream decoder, when the backend has a cheaper
    /// algorithm than [`decode_step`](Self::decode_step) (byte-level BPE
    /// vocabularies do). `None`, the default, means callers use `decode_step`.
    fn incremental_decoder(
        &self,
        skip_special_tokens: bool,
    ) -> Option<Box<dyn IncrementalDecoder>> {
        let _ = skip_special_tokens;
        None
    }
}

/// Combined tokenizer trait
pub trait Tokenizer: Encoder + Decoder {
    fn vocab_size(&self) -> usize;
    fn get_special_tokens(&self) -> &SpecialTokens;
    fn token_to_id(&self, token: &str) -> Option<TokenIdType>;
    fn id_to_token(&self, id: TokenIdType) -> Option<String>;

    /// Enable downcasting to concrete types
    fn as_any(&self) -> &dyn std::any::Any;

    /// The `response_template` object of `tokenizer_config.json`, if any.
    ///
    /// The value is kept verbatim. Parser selection decides whether it
    /// describes a supported output format.
    fn response_template(&self) -> Option<&serde_json::Value> {
        None
    }

    /// The family the checkpoint declares in its `config.json`, whatever
    /// renderer renders its prompts. `None` for a tokenizer loaded without
    /// that file and for a family [`CheckpointFamily`] does not name.
    fn checkpoint_family(&self) -> Option<CheckpointFamily> {
        None
    }

    /// The async renderer loaded from a registered checkpoint without a native or Jinja renderer.
    fn python_chat_renderer(&self) -> Option<&PythonChatRenderer> {
        None
    }

    /// Whether a registration could retry a failed attempt to start Python.
    fn python_chat_startup_failed(&self) -> bool {
        false
    }

    /// Apply chat template to messages. Default returns an error for tokenizers without template support.
    fn apply_chat_template(
        &self,
        _messages: &[serde_json::Value],
        _params: ChatTemplateParams,
    ) -> Result<String> {
        Err(anyhow::anyhow!(
            "Chat template not supported by this tokenizer"
        ))
    }

    /// `apply_chat_template` plus how to encode the result, with the optional
    /// `continue_final_message` prefill applied. The default appends the
    /// prefill to the flat rendering and reports [`PromptEncoding::FromText`];
    /// renderers whose ids are not a function of the text override it and
    /// hand back a deferred encode instead. The default reports a requested
    /// `continue_final_message` as honored, and the generation header as
    /// `add_generation_prompt` asked for it; renderers that can fall back
    /// from a continuation, or write the header whatever was asked, override
    /// this to report what they did.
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

    /// [`Self::apply_chat_template_with_encoding`] on messages the caller
    /// hands over. A renderer that shapes the messages before it renders
    /// them (the Jinja renderer gives an OpenAI-format template every string
    /// content as a one-item text part list) shapes them in place instead of
    /// copying every message; the default renders the slice as borrowed.
    fn apply_chat_template_with_encoding_owned(
        &self,
        messages: Vec<serde_json::Value>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        self.apply_chat_template_with_encoding(&messages, params, assistant_prefix)
    }

    /// Get the content format expected by the chat template.
    fn chat_template_content_format(&self) -> ChatTemplateContentFormat {
        ChatTemplateContentFormat::default()
    }

    /// The content format of the template a request renders through, by
    /// whether the request declares tools: a checkpoint can ship one template
    /// for requests with tools and another for those without (see
    /// `ChatTemplateState::content_format_for_tools`), and the request's
    /// message content takes the shape of the one that renders it. The
    /// default template's format for a tokenizer with one template.
    fn chat_template_content_format_for_request(
        &self,
        has_tools: bool,
    ) -> ChatTemplateContentFormat {
        let _ = has_tools;
        self.chat_template_content_format()
    }

    /// The places of the request messages whose media the prompt holds, in
    /// the order the prompt holds them, for messages with these `roles`
    /// rendered through the template of the request. The answer plays the
    /// role rewrites of a renderer and the merge they end in, and no other
    /// move: `None` when those leave the request order.
    ///
    /// `tools` is how many tools the request declares. `None`, a request
    /// that declares none, renders through the template of a request
    /// without tools. `Some(0)`, a declared list that holds no tool, renders
    /// through the template of a request with tools (a declared list picks
    /// it, as `has_tools` of
    /// [`Self::chat_template_content_format_for_request`]), and a renderer
    /// that hands its template the tools as one more message hands it none.
    /// `Some` of a count above zero renders through that template with that
    /// message, which the answer plays at its place.
    ///
    /// A renderer hands a template with no branch for a role that message as
    /// a `system` message, and then merges the system messages into one at
    /// the front when one stands behind the first place. The merged message
    /// keeps the texts of its messages alone: where each message reaches the
    /// template as one string, its media are written in that text and so
    /// stand first, in the order of the merged texts; where the content
    /// stays a parts list, the media of a merged message reach no prompt and
    /// their places are left out. A renderer that moves messages another way
    /// (one that writes a run of tool results in the order of their calls,
    /// say) is not played: the answer keeps those messages in request order.
    /// A caller that pairs the media of a request with the placeholders of
    /// its prompt walks the messages by this answer.
    fn rendered_message_order(&self, roles: &[&str], tools: Option<usize>) -> Option<Vec<usize>> {
        let _ = (roles, tools);
        None
    }

    /// The places of a chat request's messages in the order the rendered
    /// prompt holds them, under a renderer that writes the tool results of a
    /// turn in the order of the calls they answer, whatever order the request
    /// lists them in. `turns` describes the messages, one a message, in
    /// request order. `None` when the renderer makes no such move, and when
    /// the move leaves this request in request order.
    ///
    /// The answer holds every place once. The tool messages of a run (the
    /// user and tool messages that stand between two messages of any other
    /// role) change places among themselves, by the rank of the call each
    /// answers in the last `tool_calls` list ahead of the run; one that
    /// answers no call of that list ranks with its first call, and equal
    /// ranks keep their request order. A run behind an empty list, or behind
    /// no list, stays as it is. Every other message keeps its place.
    ///
    /// This is the move [`Self::rendered_message_order`] leaves out: a caller
    /// that pairs the media of a request with the placeholders of its prompt
    /// asks here where that answer is `None`.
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

    /// `chat_template_kwargs.reasoning_effort` values that switch this
    /// tokenizer's renderer out of thinking mode. Empty when the renderer
    /// has no such word of its own (the protocol-level `none`/`minimal`
    /// still apply).
    fn native_reasoning_effort_off_values(&self) -> &'static [&'static str] {
        &[]
    }

    /// Whether the template injects `<think>` in the generation prompt.
    fn think_in_prefill(&self) -> bool {
        false
    }

    /// Whether the generation prompt opens a `<think>` block it does not
    /// close, so a completion starts inside reasoning. Stricter than
    /// `think_in_prefill`: a template that writes an empty, closed
    /// `<think></think>` (a non-thinking template) injects the tag but opens
    /// nothing. Arms the reasoning parser of a template without a thinking
    /// switch.
    fn prefill_opens_think_block(&self) -> bool {
        self.think_in_prefill()
    }

    /// Renderer behaviours the gateway mirrors when it prepares a request.
    fn renderer_capabilities(&self) -> RendererCapabilities {
        RendererCapabilities::default()
    }

    /// Whether Messages must project its explicit thinking toggle into the
    /// renderer's boolean kwarg to give it precedence over native effort.
    /// This does not change Chat or the renderer's own precedence rules.
    fn messages_thinking_overrides_effort(&self) -> bool {
        false
    }

    /// Whether the renderer reads the template kwarg `name`. The gateway hands
    /// a request's controls to the template as kwargs (`tool_choice`,
    /// `response_format`) and leaves out one the renderer never reads: it
    /// could not reach the prompt. `true` where the answer is not known.
    fn template_reads(&self, _name: &str) -> bool {
        true
    }

    /// The thinking mode this tokenizer's renderer renders for the template
    /// kwargs and the request-level toggle it is handed
    /// ([`ChatTemplateParams::template_kwargs`] and
    /// [`ChatTemplateParams::thinking`]), for a renderer that resolves the
    /// mode by its own rule rather than through the template's toggle key.
    /// The gateway arms its reasoning parser from the same answer, so the
    /// prompt and the parser never disagree. `None`: the renderer has no
    /// rule of its own and the gateway's generic resolution applies.
    fn native_thinking_mode(
        &self,
        _template_kwargs: Option<&HashMap<String, serde_json::Value>>,
        _thinking: Option<bool>,
    ) -> Option<bool> {
        None
    }

    /// Set or override the chat template.
    ///
    /// Returns an error if the template fails to parse or the tokenizer
    /// does not support chat templates.
    fn set_chat_template(&mut self, _template: String) -> Result<()> {
        Err(anyhow::anyhow!(
            "set_chat_template is not supported by this tokenizer"
        ))
    }

    /// Render chat prompts with `renderer`, chosen once, right after the
    /// tokenizer loads ([`ChatRenderer::Auto`] keeps what the load picked).
    /// Refuses [`ChatRenderer::Encoder`] for a checkpoint the tokenizer has
    /// no encoder for and [`ChatRenderer::Template`] for one without a chat
    /// template. The default answers a tokenizer that renders through its
    /// template alone.
    fn select_chat_renderer(&mut self, renderer: ChatRenderer) -> Result<()> {
        match renderer {
            ChatRenderer::Auto | ChatRenderer::Template => Ok(()),
            ChatRenderer::Encoder => Err(anyhow::anyhow!(
                "chat renderer `encoder`: this tokenizer has no prompt encoder of the model's own"
            )),
        }
    }

    /// The largest id the tokenizer knows, added tokens included, as vLLM's
    /// `tokenizer.max_token_id` reads it: a multimodal placeholder token can
    /// lie past the model's vocabulary, so the ids an engine's frontend admits
    /// are bounded by the larger of the two. The default reads it off
    /// [`Self::vocab_size`], which suits a vocabulary that counts every id;
    /// one whose size leaves its added tokens out overrides it. `None` for an
    /// empty vocabulary.
    fn max_token_id(&self) -> Option<TokenIdType> {
        self.vocab_size()
            .checked_sub(1)
            .map(|id| TokenIdType::try_from(id).unwrap_or(TokenIdType::MAX))
    }

    /// EOS token IDs for stop detection.
    ///
    /// Merged from `config.json` and `generation_config.json` (eos_token_id, int or list).
    /// Models can have multiple EOS tokens (e.g., Llama 3: end_of_text + eom_id + eot_id).
    fn eos_token_ids(&self) -> &[TokenIdType] {
        &[]
    }

    /// The added tokens that are not special and are extracted from the raw
    /// text, in the same pass as the special tokens (`normalized: false`):
    /// strings the tokenizer takes whole before pre-tokenization. A cache
    /// that splits text at special tokens must not split inside one of these
    /// (a special token can be a substring of a longer added token), so it
    /// matches them too, as text that is never a boundary. The added tokens
    /// matched after normalization, on the pieces that pass leaves, are not
    /// listed: they can never take a raw-pass token's place. Empty when a
    /// tokenizer has none.
    fn added_token_strings(&self) -> Vec<String> {
        Vec::new()
    }

    /// The added tokens, special or not, that are matched after
    /// normalization rather than on the raw text (`normalized: true`). A
    /// cache that splits text at special tokens does not split at any of
    /// these, whatever a configuration calls them (a BOS or EOS named there
    /// can be such a token): where they are extracted depends on the
    /// normalized text and on the other tokens of that pass. Empty when a
    /// tokenizer has none.
    fn added_tokens_after_normalization(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Contains the results of tokenizing text: token IDs, string tokens, and their spans
#[derive(Debug, Clone)]
pub enum Encoding {
    /// Hugging Face
    Hf(Box<tokenizers::tokenizer::Encoding>),
    /// Plain token ID vector
    Plain(Vec<TokenIdType>),
    /// Tiktoken (for GPT models) - now uses u32 in tiktoken-rs 0.7.0
    Tiktoken(Vec<TokenIdType>),
}

impl Encoding {
    /// Returns a reference to token IDs - zero-copy operation
    #[inline]
    pub fn token_ids(&self) -> &[TokenIdType] {
        match self {
            Encoding::Hf(inner) => inner.get_ids(),
            Encoding::Plain(inner) => inner,
            Encoding::Tiktoken(inner) => inner,
        }
    }

    /// The token ids, taken out of the encoding: the vector itself for the
    /// encodings that own one (the direct and tiktoken paths, and every
    /// exact-cache hit), a copy for the library's own encoding, which keeps
    /// its ids behind a borrow.
    pub fn into_token_ids(self) -> Vec<TokenIdType> {
        match self {
            Encoding::Hf(inner) => inner.get_ids().to_vec(),
            Encoding::Plain(inner) | Encoding::Tiktoken(inner) => inner,
        }
    }

    /// Get a hash of the token IDs for caching purposes
    pub fn get_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }
}

/// Hash implementation for Encoding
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

    /// A window keeps the context needed to reproduce its last unjoinable character.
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
