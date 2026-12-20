//! The `tekken.json` vocabulary file: a byte-level BPE in the tiktoken form (base64 token
//! bytes with their ranks, the merges implied by the rank order), its own split pattern, and its
//! special tokens in a block of ids below the ranks.
//!
//! The reader hands the tiktoken backend what a `tiktoken.model` hands it, laid out as the
//! file's reference reader lays it out:
//! - an id is a rank plus `default_num_special_tokens`;
//! - the vocabulary is cut at `default_vocab_size - default_num_special_tokens`;
//! - a special id the file does not name up to that count is a `<SPECIAL_{n}>` filler.
//!
//! The file's own encoder prepends `<s>` on request and frames nothing else, which the backend
//! applies under `add_special_tokens`.
//!
//! The file's own reader never matches a special token's spelling in text: it writes a request's
//! control tokens structurally and BPE-encodes every request string as plain text. The backend
//! renders a chat template to text and recognizes the spellings in it, so the loader asks for the
//! backend's structural form (see `TiktokenTokenizer::controls`): the templates are compiled with
//! the spellings marked, and the render tells the template's control tokens from the same
//! spelling typed into a message, which stays text, as the reference reads it. The flat `encode`
//! reads a spelling as its token, as the checkpoint's conversion does; the tests
//! `a_control_spelling_typed_into_a_message_stays_text` and
//! `encode_reads_a_special_spelling_as_its_token` pin the two readings.

use std::{borrow::Cow, collections::HashMap, path::Path};

use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::{tiktoken::RankFile, traits::TokenIdType};

/// The layout's file name in a checkpoint directory.
pub(crate) const FILE_NAME: &str = "tekken.json";

/// The spellings the reference reader looks its sentence markers up by.
pub(crate) const BOS: &str = "<s>";
pub(crate) const EOS: &str = "</s>";
pub(crate) const UNK: &str = "<unk>";
pub(crate) const PAD: &str = "<pad>";

/// The split pattern of pre-v15 files (one digit at a time). A test proves it against the own
/// encoder (`tiktoken_rs`), so a load with it skips that check (see `SHIPPED_PATTERNS` in `tiktoken.rs`).
pub(crate) const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The split pattern of v15 files: runs of numbers cut into right-aligned groups of three. The native
/// encoder accepts it and the load skips the `CoreBPE` check (see `SHIPPED_PATTERNS` in `tiktoken.rs`).
pub(crate) const V15_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The most special ids a configuration may name: a bound of this reader, beyond the reference
/// reader's checks. A load keeps a slot for each; the files in use name 1,000.
const MAX_SPECIAL_TOKENS: usize = 1 << 16;

/// The special tokens of a file that lists none: the reference reader's
/// list for the versions up to v7, which predate the `special_tokens` block.
const DEPRECATED_SPECIAL_TOKENS: [&str; 20] = [
    UNK,
    BOS,
    EOS,
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    PAD,
    "[IMG_BREAK]",
    "[IMG_END]",
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
];

/// Whether `path` names a file of the layout, by the reference reader's
/// rule: `tekken` in the name and the `.json` suffix.
pub(crate) fn is_tekken_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.contains("tekken") && name.ends_with(".json"))
}

/// Whether `dir` ships the layout's file.
pub(crate) fn has_tekken_file(dir: &Path) -> bool {
    dir.join(FILE_NAME).is_file()
}

/// The file as written: the configuration block, the ranked tokens, the
/// special tokens, and (for v15+) the model-settings builder; the image and
/// audio blocks are not read here.
#[derive(Deserialize)]
struct File<'a> {
    config: Config,
    #[serde(borrow)]
    vocab: Vec<Token<'a>>,
    #[serde(default)]
    special_tokens: Option<Vec<SpecialToken>>,
    /// Kept as its source text and parsed only where the native v15 renderer
    /// is selected ([`model_settings_builder`]): no other render or encode
    /// reads it, and the typed read there refuses a repeated key.
    #[serde(default)]
    model_settings_builder: Option<Box<RawValue>>,
}

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    #[serde(default)]
    version: Option<String>,
}

/// The `model_settings_builder` block of a v15 `tekken.json`: which fields
/// `[MODEL_SETTINGS]` accepts, their allowed values, and their defaults. As
/// the reference's models (`extra="forbid"`), it refuses a field it does not
/// know, which the renderer would leave out of `[MODEL_SETTINGS]`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelSettingsBuilder {
    #[serde(default)]
    pub(crate) reasoning_effort: Option<ReasoningEffortBuilder>,
    #[serde(default)]
    pub(crate) json_schema: Option<JsonSchemaBuilder>,
}

/// The reference's `ReasoningEffort` names, the values a reasoning-effort
/// builder may list.
const REASONING_EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The reference's `ValidatorType` names, the kinds a builder may declare.
const BUILDER_KINDS: [&str; 2] = ["enum", "json_schema"];

impl ModelSettingsBuilder {
    fn validate(&self) -> Result<()> {
        let kinds = [
            self.reasoning_effort.as_ref().map(|re| re.kind.as_str()),
            self.json_schema.as_ref().map(|js| js.kind.as_str()),
        ];
        if let Some(kind) = kinds
            .into_iter()
            .flatten()
            .find(|kind| !BUILDER_KINDS.contains(kind))
        {
            bail!("model_settings_builder names an unknown builder type {kind:?}");
        }
        if let Some(re) = &self.reasoning_effort {
            if let Some(value) = re
                .values
                .iter()
                .find(|value| !REASONING_EFFORTS.contains(&value.as_str()))
            {
                bail!("model_settings_builder.reasoning_effort lists {value:?}, which is not a reasoning effort");
            }
            if !re.accepts_none {
                bail!("model_settings_builder.reasoning_effort must accept none");
            }
            let Some(default) = &re.default else {
                bail!("model_settings_builder.reasoning_effort must declare a default");
            };
            for (i, value) in re.values.iter().enumerate() {
                if re.values[..i].contains(value) {
                    bail!("model_settings_builder.reasoning_effort repeats value {value:?}");
                }
            }
            if !re.values.contains(default) {
                bail!(
                    "model_settings_builder.reasoning_effort default {default:?} is not in {:?}",
                    re.values
                );
            }
        }
        // The reference's `JSONSchemaBuilder` is `accepts_none: false` with no
        // default; the renderer writes no other.
        if let Some(js) = &self.json_schema {
            if js.accepts_none {
                bail!("model_settings_builder.json_schema cannot accept none");
            }
            if js.default.is_some() {
                bail!("model_settings_builder.json_schema cannot set a default");
            }
        }
        Ok(())
    }
}

/// The enum builder for `reasoning_effort` in `model_settings_builder`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReasoningEffortBuilder {
    /// The builder's kind, `"enum"` when left out as the reference's default
    /// is; `validate` refuses a name outside `BUILDER_KINDS`, the reference's
    /// `ValidatorType`, and the read refuses `null`. Nothing else reads it.
    #[serde(default = "enum_kind", rename = "type")]
    pub(crate) kind: String,
    /// `true` when left out, as the reference's default is.
    #[serde(default = "accepts_none_by_default")]
    pub(crate) accepts_none: bool,
    #[serde(default)]
    pub(crate) default: Option<String>,
    #[serde(default)]
    pub(crate) values: Vec<String>,
}

fn enum_kind() -> String {
    "enum".to_string()
}

fn json_schema_kind() -> String {
    "json_schema".to_string()
}

fn accepts_none_by_default() -> bool {
    true
}

/// The JSON schema builder for `json_schema` in `model_settings_builder`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct JsonSchemaBuilder {
    /// The builder's kind, `"json_schema"` when left out as the reference's
    /// default is; `validate` refuses a name outside `BUILDER_KINDS`, the
    /// reference's `ValidatorType`, and the read refuses `null`. Nothing else
    /// reads it.
    #[serde(default = "json_schema_kind", rename = "type")]
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) accepts_none: bool,
    #[serde(default)]
    pub(crate) default: Option<serde_json::Value>,
}

/// A ranked token; its `token_str` is a rendering of the bytes, null where
/// they are not UTF-8, and is not read.
#[derive(Deserialize)]
struct Token<'a> {
    rank: u32,
    // Borrowed from the file's text; owned only where the writer escaped a
    // character.
    #[serde(borrow)]
    token_bytes: Cow<'a, str>,
}

/// A special token; its `is_control` flag reaches neither the encoder nor
/// the decoder of the reference reader and is not read.
#[derive(Deserialize)]
struct SpecialToken {
    rank: u32,
    token_str: String,
}

/// What the file gives the tokenizer.
pub(crate) struct Vocabulary {
    /// The tokens in rank order, each with its id: the rank plus the
    /// special-token count.
    pub(crate) ranks: RankFile,
    /// The split pattern the ranks were trained under.
    pub(crate) pattern: String,
    /// Special token spellings to id: the file's list, and a filler for
    /// every id of the block it leaves unnamed.
    pub(crate) specials: HashMap<String, TokenIdType>,
    /// The `config.version` field (e.g. `"v13"`, `"v15"`), when present.
    pub(crate) version: Option<String>,
    /// The `model_settings_builder` block's source text, when present and not
    /// null; [`model_settings_builder`] reads it.
    pub(crate) model_settings_builder: Option<Box<RawValue>>,
}

impl Vocabulary {
    pub(crate) fn special(&self, spelling: &str) -> Option<TokenIdType> {
        self.specials.get(spelling).copied()
    }
}

pub(crate) fn read(path: &Path) -> Result<Vocabulary> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    // One UTF-8 check of the whole file. A file that is not UTF-8 is read from its bytes: bad
    // bytes in a place the reader skips do not stop the load.
    let file: File = match std::str::from_utf8(&bytes) {
        Ok(text) => match written_layout(text) {
            Some(file) => Ok(file),
            None => serde_json::from_str(text),
        },
        Err(_) => serde_json::from_slice(&bytes),
    }
    .with_context(|| format!("{} is not a tekken vocabulary file", path.display()))?;
    vocabulary(file).with_context(|| format!("{} is not a valid tekken vocabulary", path.display()))
}

/// The file whose ranked tokens are written as the reference writer writes them: objects of
/// `rank` (a plain integer), `token_bytes` (a string without an escape) and `token_str` (a
/// string or null), in that order. The array is walked here, for speed; the text around it goes
/// through the JSON reader with `[]` in its place. `None` for any other shape and for a text
/// the JSON reader would refuse: the caller hands it the whole file, so the result and every
/// error are the JSON reader's.
fn written_layout(text: &str) -> Option<File<'_>> {
    let mut walk = Walk { text, at: 0 };
    walk.take(b"{")?;
    loop {
        walk.take(b"\"")?;
        let key = walk.plain_string()?;
        walk.take(b":")?;
        walk.space();
        if key == "vocab" {
            break;
        }
        walk.skip_value()?;
        walk.take(b",")?;
    }
    let start = walk.at;
    walk.take(b"[")?;
    let mut vocab = Vec::new();
    if walk.take(b"]").is_none() {
        // A writer repeats the text between two values byte for byte: walked token by token
        // once, compared after that.
        let mut seams = [None; 3];
        walk.take(b"{")?;
        walk.take(b"\"rank\"")?;
        walk.take(b":")?;
        loop {
            let rank = walk.integer()?;
            walk.seam(&mut seams[0], |walk| {
                walk.take(b",")?;
                walk.take(b"\"token_bytes\"")?;
                walk.take(b":")?;
                walk.take(b"\"")
            })?;
            let token_bytes = Cow::Borrowed(walk.plain_string()?);
            walk.seam(&mut seams[1], |walk| {
                walk.take(b",")?;
                walk.take(b"\"token_str\"")?;
                walk.take(b":")
            })?;
            if walk.take(b"\"").is_some() {
                walk.skipped_string()?;
            } else {
                walk.take(b"null")?;
            }
            vocab.push(Token { rank, token_bytes });
            let next = walk.seam(&mut seams[2], |walk| {
                walk.take(b"}")?;
                walk.take(b",")?;
                walk.take(b"{")?;
                walk.take(b"\"rank\"")?;
                walk.take(b":")
            });
            if next.is_none() {
                break;
            }
        }
        walk.take(b"}")?;
        walk.take(b"]")?;
    }
    let around = [text.get(..start)?, "[]", text.get(walk.at..)?].concat();
    let File {
        config,
        special_tokens,
        model_settings_builder,
        ..
    } = serde_json::from_str(&around).ok()?;
    Some(File {
        config,
        vocab,
        special_tokens,
        model_settings_builder,
    })
}

/// A position in the file's text for [`written_layout`]. Every method
/// answers `None` where the JSON reader would refuse the text, or might.
struct Walk<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Walk<'a> {
    fn rest(&self) -> &'a [u8] {
        self.text.as_bytes().get(self.at..).unwrap_or_default()
    }

    fn space(&mut self) {
        let space = |byte: &&u8| matches!(byte, b' ' | b'\n' | b'\r' | b'\t');
        self.at += self.rest().iter().take_while(space).count();
    }

    /// Passes `token` and the white space in front of it.
    fn take(&mut self, token: &[u8]) -> Option<()> {
        self.space();
        self.rest()
            .starts_with(token)
            .then(|| self.at += token.len())
    }

    /// Passes the text between two values: by a compare where `seam`, the
    /// text `tokens` passed at this place last, stands here again, else by
    /// `tokens`.
    fn seam(
        &mut self,
        seam: &mut Option<&'a [u8]>,
        tokens: impl Fn(&mut Self) -> Option<()>,
    ) -> Option<()> {
        let (from, rest) = (self.at, self.rest());
        match *seam {
            Some(seam) if rest.starts_with(seam) => self.at += seam.len(),
            _ => {
                if tokens(self).is_none() {
                    self.at = from;
                    return None;
                }
                *seam = rest.get(..self.at - from);
            }
        }
        Some(())
    }

    /// The rest of a string that has no escape; ends past its quote.
    fn plain_string(&mut self) -> Option<&'a str> {
        let rest = self.rest();
        let len = rest
            .iter()
            .position(|byte| matches!(byte, b'"' | b'\\' | 0..=0x1f))?;
        let string = self.text.get(self.at..self.at + len)?;
        (rest.get(len) == Some(&b'"')).then(|| {
            self.at += len + 1;
            string
        })
    }

    /// Passes the rest of a string that is not read, its escapes checked as
    /// the JSON reader checks them.
    fn skipped_string(&mut self) -> Option<()> {
        let bytes = self.text.as_bytes();
        let mut at = self.at;
        loop {
            match *bytes.get(at)? {
                b'"' => break,
                b'\\' => match *bytes.get(at + 1)? {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => at += 2,
                    b'u' => {
                        // The code unit of the four hex digits at `at`.
                        let unit = |at: usize| {
                            let hex = bytes.get(at..at + 4)?;
                            hex.iter().try_fold(0u32, |unit, &digit| {
                                Some((unit << 4) | char::from(digit).to_digit(16)?)
                            })
                        };
                        at += match unit(at + 2)? {
                            // A high half right before a low half is one character to every
                            // version of the JSON reader; whether any other half is an error
                            // is its rule, and it changed between its versions.
                            0xD800..=0xDBFF
                                if matches!(bytes.get(at + 6..at + 8), Some(b"\\u"))
                                    && matches!(unit(at + 8), Some(0xDC00..=0xDFFF)) =>
                            {
                                12
                            }
                            0xD800..=0xDFFF => return None,
                            _ => 6,
                        };
                    }
                    _ => return None,
                },
                0..=0x1f => return None,
                _ => at += 1,
            }
        }
        self.at = at + 1;
        Some(())
    }

    /// A number of digits alone, without a leading zero, that fits a rank.
    fn integer(&mut self) -> Option<u32> {
        self.space();
        let rest = self.rest();
        let digits = rest.iter().take_while(|byte| byte.is_ascii_digit()).count();
        let number = rest.get(..digits)?;
        if number.is_empty() || (digits > 1 && number.first() == Some(&b'0')) {
            return None;
        }
        self.at += digits;
        number.iter().try_fold(0u32, |value, digit| {
            value.checked_mul(10)?.checked_add(u32::from(digit - b'0'))
        })
    }

    /// Passes a value in front of the array; the JSON reader checks it
    /// when it reads the text around the array.
    fn skip_value(&mut self) -> Option<()> {
        let mut depth = 0usize;
        loop {
            match *self.rest().first()? {
                b',' | b'}' | b']' if depth == 0 => return Some(()),
                b'"' => {
                    self.at += 1;
                    self.skipped_string()?;
                    continue;
                }
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth -= 1,
                _ => {}
            }
            self.at += 1;
        }
    }
}

/// The ids by their token. A token the file lists twice is refused here,
/// where the map is built, as the reference reader refuses it.
pub(crate) fn by_token(tokens: &RankFile) -> Result<FxHashMap<&[u8], TokenIdType>> {
    let mut ranks = FxHashMap::with_capacity_and_hasher(tokens.ranks.len(), Default::default());
    for (index, (token, id)) in tokens.tokens().enumerate() {
        if ranks.insert(token, id).is_some() {
            bail!("token {index} repeats an earlier token's bytes");
        }
    }
    Ok(ranks)
}

/// The vocabulary of a parsed file, checked as the reference reader checks
/// it: the ranks in order, the first 256 tokens the single bytes, the
/// special tokens distinct and inside their block ([`by_token`] refuses a
/// token listed twice).
fn vocabulary(file: File<'_>) -> Result<Vocabulary> {
    let File {
        config,
        vocab,
        special_tokens,
        model_settings_builder,
    } = file;
    // The builder is a v15 block: a file of another version that holds one
    // is refused by presence alone. Its shape is read only where the native
    // v15 renderer is selected ([`model_settings_builder`]).
    if model_settings_builder.is_some() && !is_v15(config.version.as_deref()) {
        bail!(
            "model_settings_builder is not supported for version {:?}",
            config.version
        );
    }
    let num_special = config.default_num_special_tokens;
    let Some(inner) = config.default_vocab_size.checked_sub(num_special) else {
        bail!(
            "default_vocab_size {} is below default_num_special_tokens {num_special}",
            config.default_vocab_size
        );
    };
    if vocab.len() < inner {
        bail!(
            "the vocabulary lists {} tokens, the configuration needs {inner}",
            vocab.len()
        );
    }
    if config.pattern.is_empty() {
        bail!("the configuration has no split pattern");
    }
    let offset = TokenIdType::try_from(num_special)
        .context("default_num_special_tokens does not fit an id")?;
    if num_special > MAX_SPECIAL_TOKENS {
        bail!(
            "default_num_special_tokens {num_special} is above the bound of {MAX_SPECIAL_TOKENS}"
        );
    }
    // Four characters of base64 decode to three bytes at the most.
    let bytes = vocab
        .iter()
        .take(inner)
        .map(|token| token.token_bytes.len().div_ceil(4) * 3)
        .sum();
    let mut ranks = RankFile::with_capacity(inner, bytes);
    for (index, token) in vocab.into_iter().take(inner).enumerate() {
        let rank = u32::try_from(index).context("more ranks than ids")?;
        if token.rank != rank {
            bail!(
                "token {index} carries rank {}: the ranks are not in order",
                token.rank
            );
        }
        let start = ranks.bytes.len();
        STANDARD
            .decode_vec(token.token_bytes.as_bytes(), &mut ranks.bytes)
            .with_context(|| format!("token {index}: token_bytes is not base64"))?;
        if u8::try_from(index).is_ok_and(|byte| ranks.bytes[start..] != [byte]) {
            bail!("token {index} is not the byte {index:#04x}");
        }
        let id = rank
            .checked_add(offset)
            .context("an id past the id range")?;
        ranks.end_token(id)?;
    }
    let listed: Vec<SpecialToken> = match special_tokens {
        Some(listed) => listed,
        None if version_at_most_v7(config.version.as_deref()) => DEPRECATED_SPECIAL_TOKENS
            .iter()
            .zip(0u32..)
            .map(|(spelling, rank)| SpecialToken {
                rank,
                token_str: (*spelling).to_owned(),
            })
            .collect(),
        None => bail!(
            "the file lists no special tokens and its version {:?} ships them in the file",
            config.version
        ),
    };
    let mut specials: HashMap<String, TokenIdType> = HashMap::with_capacity(num_special);
    let mut named = vec![false; num_special];
    for special in listed {
        if special.token_str.is_empty() {
            bail!("special id {} has an empty spelling", special.rank);
        }
        let Some(slot) = named.get_mut(special.rank as usize) else {
            bail!(
                "special token {:?} has rank {} past the {num_special} special ids",
                special.token_str,
                special.rank
            );
        };
        if std::mem::replace(slot, true) {
            bail!("special id {} is named twice", special.rank);
        }
        if specials
            .insert(special.token_str.clone(), special.rank)
            .is_some()
        {
            bail!("special token {:?} is listed twice", special.token_str);
        }
    }
    for id in named
        .iter()
        .zip(0u32..)
        .filter_map(|(&named, id)| (!named).then_some(id))
    {
        if specials.insert(format!("<SPECIAL_{id}>"), id).is_some() {
            bail!("<SPECIAL_{id}> is listed under another id and is id {id}'s filler");
        }
    }
    Ok(Vocabulary {
        ranks,
        pattern: config.pattern,
        specials,
        version: config.version,
        model_settings_builder,
    })
}

/// The `model_settings_builder` block of a file whose chat prompts the native
/// v15 renderer writes, checked as `mistral_common`'s models check it, and in
/// two ways stricter than the reference, so that a fault shows at startup:
/// - A missing block is refused, as the renderer writes `[MODEL_SETTINGS]`
///   from it. The reference loads such a file and refuses every chat render.
/// - A repeated key is refused. The reference reads the file with
///   `json.load`, which keeps the key's last value.
pub(crate) fn model_settings_builder(raw: Option<&RawValue>) -> Result<ModelSettingsBuilder> {
    let raw = raw.context("a v15 file needs a model_settings_builder block")?;
    let builder: ModelSettingsBuilder = serde_json::from_str(raw.get())
        .context("model_settings_builder is malformed or repeats a key")?;
    builder.validate()?;
    Ok(builder)
}

/// Whether `version` is the v15 tekken format (`"v15"`), the one that may
/// hold `model_settings_builder` and that the native Mistral v15 encoder
/// renders when the checkpoint ships no chat template.
pub(crate) fn is_v15(version: Option<&str>) -> bool {
    version == Some("v15")
}

/// Whether a file version predates the `special_tokens` block (`v1` to
/// `v7`); an unreadable version does not.
fn version_at_most_v7(version: Option<&str>) -> bool {
    version
        .and_then(|version| version.strip_prefix('v'))
        .and_then(|number| number.parse::<u32>().ok())
        .is_some_and(|number| number <= 7)
}

/// A small vocabulary of the layout for the loader tests: a special block, the 256 bytes, then
/// the merges `he`, `ll`, `hell`, `hello`, so `hello` is one id and ` hello` the space byte's
/// id and that one.
#[cfg(test)]
pub(crate) mod testing {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    use serde_json::{json, Value};

    pub(crate) const MERGES: [&str; 4] = ["he", "ll", "hell", "hello"];

    /// The file text: the 256 bytes and `merges` ranked in order, `specials`
    /// as `(rank, spelling)`, with the configured sizes.
    pub(crate) fn tekken_json(
        merges: &[&str],
        specials: Option<&[(u32, &str)]>,
        num_special: usize,
        vocab_size: usize,
        version: &str,
    ) -> String {
        let bytes = (0u8..=255).map(|byte| vec![byte]);
        let vocab: Vec<Value> = bytes
            .chain(merges.iter().map(|merge| merge.as_bytes().to_vec()))
            .enumerate()
            .map(|(rank, token)| {
                json!({
                    "rank": rank,
                    "token_bytes": STANDARD.encode(&token),
                    "token_str": String::from_utf8(token).ok(),
                })
            })
            .collect();
        let mut file = json!({
            "config": {
                "pattern": super::PATTERN,
                "num_vocab_tokens": vocab.len(),
                "default_vocab_size": vocab_size,
                "default_num_special_tokens": num_special,
                "version": version,
            },
            "vocab": vocab,
        });
        if let Some(specials) = specials {
            file["special_tokens"] = specials
                .iter()
                .map(|(rank, spelling)| {
                    json!({"rank": rank, "token_str": spelling, "is_control": true})
                })
                .collect();
        }
        file.to_string()
    }

    /// `<unk>`, `<s>`, `</s>` and the four merges: ids 0..=2 the specials,
    /// 3..=258 the bytes, 259..=262 the merges, `vocab_size` 263.
    pub(crate) fn minimal() -> String {
        tekken_json(
            &MERGES,
            Some(&[(0, "<unk>"), (1, "<s>"), (2, "</s>")]),
            3,
            263,
            "v13",
        )
    }

    /// A directory holding `tekken.json` with `text`.
    pub(crate) fn dir_with(text: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(super::FILE_NAME), text).unwrap();
        dir
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use super::{testing, *};
    use crate::{
        chat_template::{ChatTemplateParams, TemplateFailure},
        sequence::Sequence,
        tiktoken::TiktokenTokenizer,
        traits::{Decoder, Encoder, PromptEncoding, Tokenizer},
    };

    fn load(dir: &Path) -> TiktokenTokenizer {
        TiktokenTokenizer::from_tekken_file(&dir.join(FILE_NAME))
            .unwrap_or_else(|e| panic!("the file does not load: {e:#}"))
    }

    fn ids(tokenizer: &TiktokenTokenizer, text: &str, add_special_tokens: bool) -> Vec<u32> {
        tokenizer
            .encode(text, add_special_tokens)
            .unwrap()
            .token_ids()
            .to_vec()
    }

    #[test]
    fn the_ids_are_the_ranks_offset_by_the_special_block() {
        let dir = testing::dir_with(&testing::minimal());
        let tokenizer = load(dir.path());
        assert_eq!(tokenizer.vocab_size(), 263);
        assert_eq!(ids(&tokenizer, "hello", false), [262]);
        // ` hello` is one piece of the pattern: the space byte, then the merge.
        assert_eq!(ids(&tokenizer, "hello hello", false), [262, 35, 262]);
        assert_eq!(tokenizer.token_to_id("hello"), Some(262));
        assert_eq!(tokenizer.id_to_token(262).as_deref(), Some("hello"));
        assert_eq!(tokenizer.token_to_id("<s>"), Some(1));
        assert_eq!(tokenizer.token_to_id("</s>"), Some(2));
        assert_eq!(
            tokenizer.get_special_tokens().bos_token.as_deref(),
            Some("<s>")
        );
        assert_eq!(
            tokenizer.get_special_tokens().eos_token.as_deref(),
            Some("</s>")
        );
        assert_eq!(
            tokenizer.get_special_tokens().unk_token.as_deref(),
            Some("<unk>")
        );
        assert_eq!(tokenizer.get_special_tokens().pad_token, None);
        assert_eq!(tokenizer.eos_token_ids(), [2]);
    }

    /// `add_special_tokens` is the file's own frame: BOS first, nothing after.
    #[test]
    fn the_flag_prepends_bos_and_nothing_else() {
        let dir = testing::dir_with(&testing::minimal());
        let tokenizer = load(dir.path());
        assert_eq!(ids(&tokenizer, "hello", true), [1, 262]);
        assert_eq!(ids(&tokenizer, "", true), [1]);
        assert!(ids(&tokenizer, "", false).is_empty());
        let batch = tokenizer
            .encode_batch(&["hello", "hello hello"], true)
            .unwrap();
        assert_eq!(batch[0].token_ids(), [1, 262]);
        assert_eq!(batch[1].token_ids(), [1, 262, 35, 262]);
    }

    /// The flat `encode` reads a special spelling as its token, as the checkpoint's conversion
    /// does; the render is where a typed spelling stays text (the structural tests below).
    #[test]
    fn encode_reads_a_special_spelling_as_its_token() {
        let dir = testing::dir_with(&testing::minimal());
        let tokenizer = load(dir.path());
        assert_eq!(ids(&tokenizer, "<s>hello</s>", false), [1, 262, 2]);
        assert_eq!(ids(&tokenizer, "<s>hello</s>", true), [1, 1, 262, 2]);
    }

    /// `skip_special_tokens` drops every id of the block, a filler included;
    /// without it the spelling is rendered, as the reference's KEEP policy.
    #[test]
    fn decode_keeps_or_drops_the_whole_special_block() {
        let two_named = testing::tekken_json(
            &testing::MERGES,
            Some(&[(0, "<unk>"), (1, "<s>")]),
            3,
            263,
            "v13",
        );
        let dir = testing::dir_with(&two_named);
        let tokenizer = load(dir.path());
        assert_eq!(tokenizer.id_to_token(2).as_deref(), Some("<SPECIAL_2>"));
        assert_eq!(tokenizer.token_to_id("<SPECIAL_2>"), Some(2));
        assert_eq!(
            tokenizer.decode(&[1, 262, 35, 262, 2], false).unwrap(),
            "<s>hello hello<SPECIAL_2>"
        );
        assert_eq!(
            tokenizer.decode(&[1, 262, 35, 262, 2], true).unwrap(),
            "hello hello"
        );
        // The per-stream decoder follows the same flag.
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
        for (skip, expected) in [(false, "<s>hello hello<SPECIAL_2>"), (true, "hello hello")] {
            let mut sequence = Sequence::new_with_options(Arc::clone(&tokenizer), skip);
            let mut streamed = String::new();
            for id in [1, 262, 35, 262, 2] {
                streamed.push_str(&sequence.append_token(id).unwrap());
            }
            streamed.push_str(&sequence.finish().unwrap());
            assert_eq!(streamed, expected, "skip {skip}");
        }
    }

    /// Bytes that are no token of their own round-trip through the byte
    /// ranks, a character split across ids included.
    #[test]
    fn text_outside_the_merges_round_trips_through_the_bytes() {
        let dir = testing::dir_with(&testing::minimal());
        let tokenizer = load(dir.path());
        let text = "héllo, wörld 🙂";
        let encoded = ids(&tokenizer, text, false);
        // Byte ids throughout, except the `ll` merge (rank 257, id 260).
        assert!(
            encoded
                .iter()
                .all(|&id| (3..259).contains(&id) || id == 260),
            "{encoded:?}"
        );
        assert!(encoded.contains(&260), "{encoded:?}");
        assert_eq!(tokenizer.decode(&encoded, false).unwrap(), text);
        // A stream releases a character only once its bytes are all in.
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
        let mut sequence = Sequence::new_with_options(Arc::clone(&tokenizer), false);
        let pieces: Vec<String> = encoded
            .iter()
            .map(|&id| sequence.append_token(id).unwrap())
            .collect();
        assert_eq!(pieces.concat() + &sequence.finish().unwrap(), text);
        assert!(
            pieces
                .iter()
                .all(|piece| piece.is_empty()
                    || piece.chars().all(|c| c != char::REPLACEMENT_CHARACTER)),
            "{pieces:?}"
        );
    }

    /// The vocabulary is cut at `default_vocab_size - default_num_special_tokens`.
    #[test]
    fn the_vocabulary_is_cut_at_the_configured_size() {
        let longer = testing::tekken_json(
            &["he", "ll", "hell", "hello", "hellox"],
            Some(&[(0, "<unk>"), (1, "<s>"), (2, "</s>")]),
            3,
            263,
            "v13",
        );
        let dir = testing::dir_with(&longer);
        let tokenizer = load(dir.path());
        assert_eq!(tokenizer.vocab_size(), 263);
        assert_eq!(tokenizer.token_to_id("hellox"), None);
        assert_eq!(ids(&tokenizer, "hellox", false), [262, 123]);
    }

    /// A file without the block (the layout's early versions) takes the
    /// reference reader's list; a later version without it is refused.
    #[test]
    fn a_file_without_the_special_block_takes_the_reference_list_up_to_v7() {
        let early = testing::tekken_json(&testing::MERGES, None, 20, 280, "v3");
        let dir = testing::dir_with(&early);
        let tokenizer = load(dir.path());
        assert_eq!(tokenizer.token_to_id("<s>"), Some(1));
        assert_eq!(tokenizer.token_to_id("[INST]"), Some(3));
        assert_eq!(tokenizer.token_to_id("[TOOL_CONTENT]"), Some(19));
        assert_eq!(ids(&tokenizer, "hello", true), [1, 279]);

        let later = testing::tekken_json(&testing::MERGES, None, 20, 280, "v13");
        let dir = testing::dir_with(&later);
        let Err(error) = read(&dir.path().join(FILE_NAME)) else {
            panic!("a later version without the block loaded");
        };
        assert!(
            format!("{error:#}").contains("lists no special tokens"),
            "{error:#}"
        );
    }

    /// The reader skips a ranked token's `token_str`: a byte that is not UTF-8 there does not
    /// stop the load; in a field it reads, the file is refused.
    #[test]
    fn a_file_that_is_not_utf8_where_the_reader_skips_still_loads() {
        let text = testing::minimal();
        let dir = testing::dir_with(&text);
        let path = dir.path().join(FILE_NAME);
        let whole = read(&path).unwrap().ranks;

        let mut bytes = text.clone().into_bytes();
        bytes[text.find("\"token_str\":\"A\"").unwrap() + 13] = 0xff;
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(read(&path).unwrap().ranks, whole);

        let mut bytes = text.clone().into_bytes();
        bytes[text.find("\"token_bytes\":\"QQ==\"").unwrap() + 15] = 0xff;
        std::fs::write(&path, &bytes).unwrap();
        let Err(error) = read(&path) else {
            panic!("a token whose bytes are not UTF-8 loaded");
        };
        assert!(
            format!("{error:#}").contains("is not a tekken vocabulary file"),
            "{error:#}"
        );
    }

    /// The walk over the ranked tokens reads the vocabulary the JSON reader reads; a token
    /// written any other way sends the file to the JSON reader, which reads or refuses it.
    #[test]
    fn the_walk_reads_the_ranked_tokens_as_the_json_reader_does() {
        let compact = testing::minimal();
        let edit = |from: &str, to: &str| {
            let text = compact.replacen(from, to, 1);
            assert_ne!(text, compact, "{from} is not in the file");
            text
        };
        let value: serde_json::Value = serde_json::from_str(&compact).unwrap();
        // A file, and whether the walk takes it.
        let files = [
            (compact.clone(), true),
            (serde_json::to_string_pretty(&value).unwrap(), true),
            (edit(r#""\u0007""#, r#""\ud83d\ude00""#), true),
            (edit(r#""\u0007""#, r#""\ud83d""#), false),
            (edit(r#""\u0007""#, "\"\u{7}\""), false),
            (
                edit(
                    r#""rank":7,"token_bytes":"Bw==""#,
                    r#""token_bytes":"Bw==","rank":7"#,
                ),
                false,
            ),
            (edit(r#""rank":7,"#, r#""rank":07,"#), false),
            (edit(r#""rank":7,"#, r#""rank":7.0,"#), false),
            (edit(r#""rank":7,"#, r#""rank":4294967296,"#), false),
            (edit(r#""Bw==""#, r#""Bw=\u003d""#), false),
            (edit(r#""hello"}]"#, r#""hello"},]"#), false),
        ];
        for (row, (text, walked)) in files.into_iter().enumerate() {
            assert_eq!(written_layout(&text).is_some(), walked, "row {row}");
            let loaded = read(&testing::dir_with(&text).path().join(FILE_NAME));
            match (loaded, serde_json::from_str::<File>(&text)) {
                (Ok(loaded), Ok(file)) => {
                    let parsed = vocabulary(file).unwrap();
                    assert_eq!(loaded.ranks, parsed.ranks, "row {row}");
                    assert_eq!(loaded.specials, parsed.specials, "row {row}");
                    assert_eq!(loaded.pattern, parsed.pattern, "row {row}");
                }
                (Err(loaded), Err(parsed)) => {
                    let loaded = format!("{loaded:#}");
                    assert!(loaded.ends_with(&parsed.to_string()), "row {row}: {loaded}");
                }
                (loaded, _) => panic!("row {row}: one reader refuses (read: {})", loaded.is_ok()),
            }
        }
    }

    #[test]
    fn the_reader_refuses_a_file_whose_layout_breaks_the_rules() {
        let refused = |text: String, reason: &str| {
            let dir = testing::dir_with(&text);
            let Err(error) = read(&dir.path().join(FILE_NAME)) else {
                panic!("a file that breaks the rules loaded ({reason})");
            };
            assert!(format!("{error:#}").contains(reason), "{error:#}");
        };
        let minimal = testing::minimal();
        refused(
            minimal.replacen("\"rank\":256", "\"rank\":257", 1),
            "not in order",
        );
        // Byte 0x61 (`a`) rewritten as `b`.
        refused(
            minimal.replacen("\"token_bytes\":\"YQ==\"", "\"token_bytes\":\"Yg==\"", 1),
            "is not the byte",
        );
        refused(
            testing::tekken_json(
                &testing::MERGES,
                Some(&[(0, "<unk>"), (0, "<s>")]),
                3,
                263,
                "v13",
            ),
            "named twice",
        );
        refused(
            testing::tekken_json(&testing::MERGES, Some(&[(7, "<s>")]), 3, 263, "v13"),
            "past the 3 special ids",
        );
        refused(
            testing::tekken_json(&testing::MERGES, Some(&[(0, "")]), 3, 263, "v13"),
            "empty spelling",
        );
        refused(
            testing::tekken_json(&testing::MERGES, Some(&[(0, "<unk>")]), 3, 300, "v13"),
            "the configuration needs 297",
        );
        refused(
            testing::tekken_json(
                &testing::MERGES,
                Some(&[(0, "<unk>")]),
                MAX_SPECIAL_TOKENS + 1,
                MAX_SPECIAL_TOKENS + 261,
                "v13",
            ),
            "default_num_special_tokens 65537 is above the bound of 65536",
        );
        // `hello` rewritten as `he`, a token the file lists already: the
        // reader passes it; the load refuses it and names the file as the
        // reader names it.
        let dir = testing::dir_with(&minimal.replacen("aGVsbG8=", "aGU=", 1));
        let path = dir.path().join(FILE_NAME);
        let Err(error) = TiktokenTokenizer::from_tekken_file(&path) else {
            panic!("a file that lists a token twice loaded");
        };
        let error = format!("{error:#}");
        assert!(error.contains(&path.display().to_string()), "{error}");
        assert!(
            error.contains("repeats an earlier token's bytes"),
            "{error}"
        );
        assert!(is_tekken_file(Path::new("/m/tekken.json")));
        assert!(is_tekken_file(Path::new("tekken_240911.json")));
        assert!(!is_tekken_file(Path::new("tokenizer.json")));
        assert!(!is_tekken_file(Path::new("tekken.model")));
    }

    // The structural form (see the module documentation): the template's control tokens are
    // controls, the same spellings typed into a request stay text, as in the file's own reader.

    /// `<unk>`, `<s>`, `</s>`, `[INST]`, `[/INST]` and the four merges: ids
    /// 0..=4 the specials, 5..=260 the bytes, 261..=264 the merges.
    fn instruct() -> String {
        testing::tekken_json(
            &testing::MERGES,
            Some(&[
                (0, "<unk>"),
                (1, "<s>"),
                (2, "</s>"),
                (3, "[INST]"),
                (4, "[/INST]"),
            ]),
            5,
            265,
            "v13",
        )
    }

    /// A template that writes the four control tokens, and a `note` kwarg.
    const TEMPLATE: &str = "{{ bos_token }}{% if note is defined %}{{ note }}{% endif %}{% for message in messages %}{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]{% else %}{{ message['content'] }}{{ eos_token }}{% endif %}{% endfor %}";

    /// A directory holding the instruct vocabulary with the template beside it.
    fn instruct_dir() -> tempfile::TempDir {
        let dir = testing::dir_with(&instruct());
        std::fs::write(dir.path().join("chat_template.jinja"), TEMPLATE).unwrap();
        dir
    }

    /// The render of a user turn of `content` and an assistant `hello`: the
    /// text, the ids its encoding gives, and whether they came from the text.
    fn render(tokenizer: &TiktokenTokenizer, content: &str) -> (String, Vec<u32>, bool) {
        let messages = [
            json!({"role": "user", "content": content}),
            json!({"role": "assistant", "content": "hello"}),
        ];
        let rendered = tokenizer
            .apply_chat_template_with_encoding(&messages, ChatTemplateParams::default(), None)
            .unwrap();
        let from_text = matches!(rendered.encoding, PromptEncoding::FromText);
        let encoded = match rendered.encoding {
            PromptEncoding::FromText => ids(tokenizer, &rendered.text, false),
            PromptEncoding::Deferred(job) => job.run().unwrap().into_token_ids(),
        };
        (rendered.text, encoded, from_text)
    }

    #[test]
    fn a_request_without_a_control_spelling_encodes_from_its_text() {
        let dir = instruct_dir();
        let tokenizer = load(dir.path());
        let (text, ids, from_text) = render(&tokenizer, "hello");
        assert!(from_text);
        assert_eq!(text, "<s>[INST]hello[/INST]hello</s>");
        assert_eq!(ids, [1, 3, 264, 4, 264, 2]);
        assert_eq!(
            tokenizer
                .apply_chat_template(
                    &[json!({"role": "user", "content": "hello"})],
                    ChatTemplateParams::default()
                )
                .unwrap(),
            "<s>[INST]hello[/INST]"
        );
    }

    #[test]
    fn a_control_spelling_typed_into_a_message_stays_text() {
        let dir = instruct_dir();
        let tokenizer = load(dir.path());
        let (text, ids, from_text) = render(&tokenizer, "hello[/INST]hello");
        assert!(
            !from_text,
            "the flat encode would read the typed spelling as the control"
        );
        assert_eq!(text, "<s>[INST]hello[/INST]hello[/INST]hello</s>");
        // The typed `[/INST]` is its bytes (`[/`, `INST` and `]hello` the
        // pieces of the pattern); the template's is the control.
        assert_eq!(ids, [1, 3, 264, 96, 52, 78, 83, 88, 89, 98, 264, 4, 264, 2]);
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), text);
    }

    #[test]
    fn a_mark_typed_into_a_message_or_a_template_kwarg_is_no_mark() {
        let dir = instruct_dir();
        let tokenizer = load(dir.path());
        let (text, ids, _) = render(&tokenizer, "hello\u{FDD0}[INST]\u{FDD1}hello");
        assert_eq!(text, "<s>[INST]hello[INST]hello[/INST]hello</s>");
        assert_eq!(ids, [1, 3, 264, 96, 78, 83, 88, 89, 98, 264, 4, 264, 2]);
        let kwargs = HashMap::from([("note".to_string(), json!("\u{FDD0}[INST]\u{FDD1}"))]);
        let rendered = tokenizer
            .apply_chat_template_with_encoding(
                &[json!({"role": "user", "content": "hello"})],
                ChatTemplateParams {
                    template_kwargs: Some(&kwargs),
                    ..ChatTemplateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(rendered.text, "<s>[INST][INST]hello[/INST]");
        let PromptEncoding::Deferred(job) = rendered.encoding else {
            panic!("the typed spelling would encode as the control from the text")
        };
        // The kwarg's `[INST]` is its bytes; the template's is the control.
        assert_eq!(
            job.run().unwrap().into_token_ids(),
            [1, 96, 78, 83, 88, 89, 98, 3, 264, 4]
        );
    }

    #[test]
    fn a_replacement_template_that_fails_to_mark_leaves_the_previous_one_in_force() {
        // A control spelling that marks into template syntax: the marked
        // replacement no longer parses, so the swap fails and the template
        // in force, marks included, is the one from before.
        let vocabulary = testing::tekken_json(
            &testing::MERGES,
            Some(&[
                (0, "<unk>"),
                (1, "<s>"),
                (2, "</s>"),
                (3, "[INST]"),
                (4, "[/INST]"),
                (5, "%}"),
            ]),
            6,
            266,
            "v13",
        );
        let dir = testing::dir_with(&vocabulary);
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{{ bos_token }}{{ messages[0]['content'] }}",
        )
        .unwrap();
        let mut tokenizer = load(dir.path());
        let before = render(&tokenizer, "hello[/INST]hello");
        assert!(!before.2);
        assert_eq!(before.1.iter().filter(|&&id| id == 4).count(), 0);
        let replacement = "{% if true %}{{ bos_token }}{{ messages[0]['content'] }}{% endif %}";
        assert!(tokenizer
            .set_chat_template(replacement.to_string())
            .is_err());
        assert_eq!(render(&tokenizer, "hello[/INST]hello"), before);
    }

    #[test]
    fn a_control_marking_compile_failure_is_not_a_chat_template_load_error() {
        use crate::chat_template::ChatTemplateLoadError;

        let vocabulary = testing::tekken_json(
            &testing::MERGES,
            Some(&[
                (0, "<unk>"),
                (1, "<s>"),
                (2, "</s>"),
                (3, "[INST]"),
                (4, "[/INST]"),
                (5, "%}"),
            ]),
            6,
            266,
            "v13",
        );
        let dir = testing::dir_with(&vocabulary);
        let tekken_path = dir.path().join(FILE_NAME);
        let valid_tpl = dir.path().join("valid.jinja");
        std::fs::write(&valid_tpl, "{% if true %}hello{% endif %}").unwrap();
        let marking_err = TiktokenTokenizer::from_tekken_file_with_chat_template(
            &tekken_path,
            valid_tpl.to_str(),
        )
        .err()
        .expect("control-token marking breaks valid template syntax");
        assert!(
            !marking_err.is::<ChatTemplateLoadError>(),
            "marking failure should not classify as ChatTemplateLoadError: {marking_err}"
        );

        let invalid_tpl = dir.path().join("invalid.jinja");
        std::fs::write(&invalid_tpl, "{% broken").unwrap();
        let load_err = TiktokenTokenizer::from_tekken_file_with_chat_template(
            &tekken_path,
            invalid_tpl.to_str(),
        )
        .err()
        .expect("broken Jinja syntax fails to load");
        assert!(
            load_err.is::<ChatTemplateLoadError>(),
            "original template compile failure must classify as ChatTemplateLoadError: {load_err}"
        );
    }

    #[test]
    fn a_replaced_template_renders_under_the_structural_form_too() {
        let dir = instruct_dir();
        let mut tokenizer = load(dir.path());
        tokenizer
            .set_chat_template(TEMPLATE.replace("[INST]", "[INST] "))
            .unwrap();
        let (text, ids, from_text) = render(&tokenizer, "hello[/INST]hello");
        assert!(!from_text);
        assert_eq!(text, "<s>[INST] hello[/INST]hello[/INST]hello</s>");
        assert_eq!(ids.iter().filter(|&&id| id == 4).count(), 1);
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), text);
    }

    #[test]
    fn v15_reads_version_model_settings_builder_and_digit_grouping_on_native_path() {
        let mut value: serde_json::Value = serde_json::from_str(&testing::tekken_json(
            &["12", "23", "34", "234", "56", "567"],
            Some(&[(0, "<unk>"), (1, "<s>"), (2, "</s>")]),
            3,
            265,
            "v15",
        ))
        .unwrap();
        value["config"]["pattern"] = V15_PATTERN.into();
        value["model_settings_builder"] = json!({
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "high",
                "values": ["low", "high", "max"]
            },
            "json_schema": {
                "type": "json_schema",
                "accepts_none": false,
                "default": null
            }
        });
        let text = value.to_string();
        assert!(
            written_layout(&text).is_some(),
            "v15 file with model_settings_builder should still use written_layout"
        );
        let dir = testing::dir_with(&text);
        let vocab = read(&dir.path().join(FILE_NAME)).unwrap();
        assert_eq!(vocab.version.as_deref(), Some("v15"));
        let builder = model_settings_builder(vocab.model_settings_builder.as_deref())
            .expect("model_settings_builder");
        let re = builder.reasoning_effort.as_ref().expect("reasoning_effort");
        assert!(re.accepts_none);
        assert_eq!(re.default.as_deref(), Some("high"));
        assert_eq!(re.values, vec!["low", "high", "max"]);
        assert!(builder.json_schema.is_some());

        let tokenizer = load(dir.path());
        assert!(tokenizer.uses_native_encoder());
        // `1234567` splits right-aligned into `1` + `234` + `567` under V15_PATTERN
        // (`1` is byte 0x31 -> id 52; `234` is merge 3 -> id 262; `567` is merge 5 -> id 264).
        assert_eq!(ids(&tokenizer, "1234567", false), [52, 262, 264]);
        // `12345` splits into `12` + `345` (`12` is merge 0 -> id 259; `34` is merge 2 -> id 261; `5` is byte 0x35 -> id 56).
        assert_eq!(ids(&tokenizer, "12345", false), [259, 261, 56]);
    }

    #[test]
    fn model_settings_builder_refuses_what_the_reference_refuses() {
        let pre_v15 = testing::dir_with(
            &json!({
                "config": serde_json::from_str::<serde_json::Value>(&testing::minimal())
                    .unwrap()["config"],
                "vocab": [],
                "model_settings_builder": {}
            })
            .to_string(),
        );
        let err = read(&pre_v15.path().join(FILE_NAME))
            .err()
            .expect("pre-v15 with model_settings_builder must fail");
        assert!(format!("{err:#}").contains("not supported"), "{err:#}");

        let make_v15 = |builder: serde_json::Value| {
            model_settings_builder(Some(&serde_json::value::to_raw_value(&builder).unwrap()))
                .expect_err("invalid model_settings_builder must fail")
        };

        let unknown_effort = make_v15(json!({
            "reasoning_effort": {"type": "enum", "default": "turbo", "values": ["turbo"]}
        }));
        assert!(
            format!("{unknown_effort:#}").contains("not a reasoning effort"),
            "{unknown_effort:#}"
        );
        let unknown_kind = make_v15(json!({
            "reasoning_effort": {"type": "fast", "default": "high", "values": ["high"]}
        }));
        assert!(
            format!("{unknown_kind:#}").contains("unknown builder type"),
            "{unknown_kind:#}"
        );

        let null_kind = make_v15(json!({
            "reasoning_effort": {"type": null, "default": "high", "values": ["high"]}
        }));
        assert!(
            format!("{null_kind:#}").contains("invalid type: null"),
            "{null_kind:#}"
        );

        let bad_default = make_v15(json!({
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "medium",
                "values": ["low", "high", "max"]
            }
        }));
        assert!(
            format!("{bad_default:#}").contains("is not in"),
            "{bad_default:#}"
        );

        let dup_value = make_v15(json!({
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "high",
                "values": ["high", "high"]
            }
        }));
        assert!(
            format!("{dup_value:#}").contains("repeats value"),
            "{dup_value:#}"
        );

        let unknown_field = make_v15(json!({
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "high",
                "values": ["high"]
            },
            "verbosity": {"type": "enum", "values": ["low"]}
        }));
        assert!(
            format!("{unknown_field:#}").contains("unknown field"),
            "{unknown_field:#}"
        );

        for (json_schema, refusal) in [
            (
                json!({"type": "json_schema", "accepts_none": true, "default": null}),
                "cannot accept none",
            ),
            (
                json!({"type": "json_schema", "accepts_none": false, "default": {}}),
                "cannot set a default",
            ),
        ] {
            let err = make_v15(json!({ "json_schema": json_schema }));
            assert!(format!("{err:#}").contains(refusal), "{err:#}");
        }
    }

    /// A v15 file the native renderer would render, without a
    /// `model_settings_builder` block or with a null one, is refused at load.
    #[test]
    fn a_v15_file_without_a_model_settings_builder_is_refused() {
        for builder in [None, Some(serde_json::Value::Null)] {
            let mut v: serde_json::Value = serde_json::from_str(&testing::minimal()).unwrap();
            v["config"]["version"] = "v15".into();
            if let Some(builder) = builder {
                v["model_settings_builder"] = builder;
            }
            let dir = testing::dir_with(&v.to_string());
            let err = TiktokenTokenizer::from_tekken_file(&dir.path().join(FILE_NAME))
                .err()
                .expect("a v15 file without model_settings_builder must fail");
            assert!(
                format!("{err:#}").contains("needs a model_settings_builder"),
                "{err:#}"
            );
        }
    }

    /// A builder that repeats a key is refused where the native renderer
    /// reads it, as a typed read refuses it, not read with the last value.
    #[test]
    fn a_builder_that_repeats_a_key_is_refused() {
        let mut v: serde_json::Value = serde_json::from_str(&testing::minimal()).unwrap();
        v["config"]["version"] = "v15".into();
        v["model_settings_builder"] = "BUILDER".into();
        let text = v.to_string().replace(
            r#""BUILDER""#,
            r#"{"reasoning_effort": {"type": "enum", "accepts_none": true, "values": ["low", "high"], "default": "low", "default": "high"}}"#,
        );
        let dir = testing::dir_with(&text);
        let err = TiktokenTokenizer::from_tekken_file(&dir.path().join(FILE_NAME))
            .err()
            .expect("a builder with a repeated key must fail");
        assert!(format!("{err:#}").contains("duplicate field"), "{err:#}");
    }

    /// `reasoning_effort.accepts_none` is `true` when left out, as the
    /// reference's default is.
    #[test]
    fn reasoning_effort_accepts_none_when_the_key_is_left_out() {
        let builder = model_settings_builder(Some(
            &serde_json::value::to_raw_value(&json!({
                "reasoning_effort": {"type": "enum", "default": "high", "values": ["high"]}
            }))
            .unwrap(),
        ))
        .unwrap();
        assert!(
            builder
                .reasoning_effort
                .expect("reasoning_effort")
                .accepts_none
        );
    }

    /// A v15 file beside a chat template renders through the template, and
    /// loads without a `model_settings_builder` block, which only the native
    /// renderer reads.
    #[test]
    fn a_v15_file_beside_a_chat_template_renders_through_the_template() {
        let mut value: serde_json::Value = serde_json::from_str(&instruct()).unwrap();
        value["config"]["version"] = "v15".into();
        let dir = testing::dir_with(&value.to_string());
        std::fs::write(dir.path().join("chat_template.jinja"), TEMPLATE).unwrap();
        let tokenizer = load(dir.path());
        let (text, _, _) = render(&tokenizer, "hi");
        assert_eq!(text, "<s>[INST]hi[/INST]hello</s>");
    }

    /// A template set on a v15 checkpoint loaded without one renders as the
    /// same template given at load does, not through the native renderer.
    #[test]
    fn a_template_set_on_a_v15_checkpoint_replaces_the_native_renderer() {
        let mut value: serde_json::Value = serde_json::from_str(&instruct()).unwrap();
        value["config"]["version"] = "v15".into();
        value["model_settings_builder"] = json!({});
        let dir = testing::dir_with(&value.to_string());
        let mut tokenizer = load(dir.path());
        let messages = [json!({"role": "user", "content": "hi"})];
        // Native: the vocabulary names no [SYSTEM_PROMPT] and the like.
        assert!(tokenizer
            .apply_chat_template_with_encoding(&messages, ChatTemplateParams::default(), None)
            .is_err());
        tokenizer.set_chat_template(TEMPLATE.to_string()).unwrap();

        let beside = testing::dir_with(&value.to_string());
        std::fs::write(beside.path().join("chat_template.jinja"), TEMPLATE).unwrap();
        let at_load = load(beside.path());
        assert_eq!(render(&tokenizer, "hi"), render(&at_load, "hi"));
        assert_eq!(render(&tokenizer, "hi").0, "<s>[INST]hi[/INST]hello</s>");
    }

    /// A v15 file that names none of a control the renderer writes loads, and
    /// its render fails rather than write the control as text.
    #[test]
    fn a_v15_render_fails_on_a_control_the_file_does_not_name() {
        let mut value: serde_json::Value = serde_json::from_str(&testing::tekken_json(
            &["12"],
            Some(&[(0, "<unk>"), (1, "<s>"), (2, "</s>")]),
            3,
            260,
            "v15",
        ))
        .unwrap();
        value["config"]["pattern"] = V15_PATTERN.into();
        value["model_settings_builder"] = json!({});
        let dir = testing::dir_with(&value.to_string());
        let tokenizer = load(dir.path());
        let messages = [json!({"role": "user", "content": "hello"})];
        let err = tokenizer
            .apply_chat_template_with_encoding(&messages, ChatTemplateParams::default(), None)
            .expect_err("a render without [INST] must fail");
        assert!(
            format!("{err:#}").contains("names no [INST] special token"),
            "{err:#}"
        );
        assert!(TemplateFailure::is(&err), "{err:#}");
    }
}
