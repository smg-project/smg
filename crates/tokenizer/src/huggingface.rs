use std::{
    borrow::Cow,
    collections::HashMap,
    ops::Range,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

use anyhow::{Error, Result};
use serde::{Deserialize, Serialize};
use tokenizers::{
    decoders::{
        byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as DecoderSequence,
        strip::Strip, DecoderWrapper,
    },
    models::{
        bpe::{Vocab, BPE},
        ModelWrapper,
    },
    normalizers::{unicode::NFC, NormalizerWrapper, Replace},
    pre_tokenizers::{
        byte_level::ByteLevel,
        metaspace::{Metaspace, PrependScheme},
        sequence::Sequence,
        split::{Split, SplitPattern},
        PreTokenizerWrapper,
    },
    processors::template::TemplateProcessing,
    tokenizer::{SplitDelimiterBehavior, Tokenizer as HfTokenizer},
    AddedToken, AddedVocabulary, Decoder as _, Model,
};
use tracing::{debug, info, warn};

#[cfg(feature = "tokenizers-v1")]
use crate::v1::V1Encoder;
use crate::{
    byte_fallback::{byte_token, PieceTable},
    byte_level::{
        cut_start, decoder_kind, push_token_bytes, ByteLevelIncremental, ByteLevelTable, TextIndex,
        UnknownId,
    },
    chat_template::{
        load_chat_template_from_file, ChatTemplateContentFormat, ChatTemplateParams,
        ChatTemplateState, ConfigChatTemplates, ThinkingKeyName, ThinkingToggle, WideOwnedMessage,
    },
    decode_activity::note_prefix_mismatch,
    encode_path::{self, EncodePath},
    encoders::{
        deepseek_v32, deepseek_v4, deepseek_v41, ends_with_generation_header, glm53, inkling2,
        marks, tool_results_in_call_order, truthy, PromptSegment, RendererProfile, TemplateAnswers,
    },
    eos::{load_eos_token_ids, with_tokenizer_eos},
    factory::{discover_chat_template_in_dir, processor_chat_template},
    native::{Added, AddedTokens, ControlMatcher, NativeEncoder},
    python_chat::PythonChatRenderer,
    token_text::{TokenTextStream, TokenTextTable},
    traits::{
        append_step_text, AppendedStep, ChatTemplateOutput, ControlSpan, DecodeStep, Decoder,
        EncodeJob, Encoder, Encoding, IncrementalDecoder, MediaHandling, PromptEncoding,
        RendererCapabilities, SpecialTokens, TokenIdType, Tokenizer as TokenizerTrait, ToolTurn,
    },
    unigram::{UnigramEncoder, UnigramLoadError},
    word_cache::{LateBoundModel, Listing, LoadingTokenizer, ModelView, ReadBpe, TokenizerOf},
    wordpiece::WordPieceEncoder,
};

mod deepseek_v31;
mod glm;

#[derive(Debug, Clone, Copy)]
enum Renderer {
    Jinja,
    DeepseekV32,
    DeepseekV4,
    DeepseekV41(deepseek_v41::EffortTable),
    Glm53(glm53::Template),
    Inkling2,
}

impl Renderer {
    /// The answers of a renderer with its own encoder (see
    /// [`RendererProfile`]); the Jinja renderer answers from the template.
    fn profile(self) -> Option<RendererProfile> {
        match self {
            // GLM keeps the active template's switchless thinking contract.
            Self::Jinja | Self::Glm53(_) => None,
            Self::DeepseekV32 => Some(deepseek_v32::PROFILE),
            Self::DeepseekV4 => Some(deepseek_v4::PROFILE),
            Self::DeepseekV41(_) => Some(deepseek_v41::PROFILE),
            Self::Inkling2 => Some(inkling2::PROFILE),
        }
    }
}

/// HuggingFace tokenizer wrapper
pub struct HuggingFaceTokenizer {
    /// The `tokenizers` pipeline and the direct encode path, shared with the
    /// deferred encode of a prompt rendered by segments.
    core: Arc<EncoderCore>,
    special_tokens: SpecialTokens,
    chat_template: ChatTemplateState,
    /// Raw `response_template` from the sibling tokenizer_config.json.
    response_template: Option<serde_json::Value>,
    /// EOS token IDs from config.json + generation_config.json
    eos_token_ids: Vec<TokenIdType>,
    /// Which renderer applies chat templates for this model.
    renderer: Renderer,
    /// Checkpoint identity and media policy resolved when binding the template.
    glm: Option<glm::Checkpoint>,
    media_handling: MediaHandling,
    /// Checkpoint identity of the V3 architecture family, resolved when the
    /// template is bound (see `deepseek_v31`).
    deepseek_v31: Option<deepseek_v31::Checkpoint>,
    /// Whether the active template gets the request's tools as a system
    /// message block it does not write itself (the V3.1 template, see
    /// `deepseek_v31`); resolved with the template and refreshed when the
    /// template is replaced.
    tools_block: bool,
    /// What that renderer answers around a render when it has an encoder of
    /// its own ([`Renderer::profile`]), built once with it.
    profile: Option<RendererProfile>,
    /// Bytes per id, when the decoder is a plain `ByteLevel` (see `byte_level`).
    byte_level: Option<Arc<ByteLevelTable>>,
    /// Text per id, when the decoder is the sentencepiece-style chain with
    /// byte fallback (see `byte_fallback`): the streaming step's window
    /// decodes read it instead of running the `tokenizers` decode.
    pieces: Option<Arc<PieceTable>>,
    /// Text per id as a first and as a later token, when the decoder reads
    /// tokens one at a time (`WordPiece`, `Metaspace`; see `token_text`),
    /// built at load so that no request pays for it: full and window decodes
    /// read it instead of running the `tokenizers` decode. `None` for
    /// another decoder.
    token_texts: Option<Arc<TokenTextTable>>,
    /// Constructor for [`Decoder::sequence_decoder`], chosen once at load time
    /// so every family dispatches in one indirect tail call without branching
    /// on unrelated tables.
    sequence_stream: SequenceStreamFn,
    /// The opt-in v1 pipeline, when the choice took it (then the core's
    /// `native` is `None`).
    #[cfg(feature = "tokenizers-v1")]
    v1: Option<V1Encoder>,
    has_byte_fallback: bool,
    /// The byte each `<0xHH>` token stands for, indexed by id (see
    /// [`byte_fallback_values`]); empty unless the decoder has ByteFallback.
    byte_fallback_values: Vec<Option<u8>>,
    /// Whether an unseeded stream's end reads its trailing byte run through
    /// the decoder's stages ahead of ByteFallback (see
    /// [`end_reads_through_stages`]).
    end_reads_through_stages: bool,
    /// Whether the file marks a byte token special (see
    /// [`marks_byte_token_special`]): only then can a stream skip a byte
    /// token.
    byte_token_marked_special: bool,
    /// The checkpoint ships the family's own vocabulary file beside the
    /// conversion (`tekken.json`): the file's own reader, the family's
    /// reference library, writes the control tokens of a request
    /// structurally and BPE-encodes every request string as plain text, so a
    /// control spelling typed inside a message stays text there. The
    /// conversion's added-token matcher reads the same spelling as the
    /// control token wherever it stands, so the render tells the two apart
    /// for such a checkpoint (see `apply_chat_template_with_encoding`).
    structural_controls: bool,
    /// The special tokens between the marks, for the marked template's
    /// context (`Some` with `structural_controls` or once a template that
    /// builds its control spellings was marked, read while the template is
    /// marked).
    special_tokens_marked: Option<SpecialTokens>,
    /// The ids, in order, of the added tokens that keep their id where a
    /// request types them, under templates marked for the control spellings
    /// they build (see [`EncoderCore::kept`]); `None` when there is none,
    /// and for any other template. They count where the template renders
    /// the prompt: a renderer with an encoder of its own writes controls
    /// no template holds.
    kept: Option<Box<[u32]>>,
}

/// Load-time constructor for [`Decoder::sequence_decoder`].
type SequenceStreamFn = fn(&HuggingFaceTokenizer, bool) -> Option<Box<dyn IncrementalDecoder>>;

fn no_sequence_stream(_: &HuggingFaceTokenizer, _: bool) -> Option<Box<dyn IncrementalDecoder>> {
    None
}

fn byte_level_sequence_stream(
    tokenizer: &HuggingFaceTokenizer,
    skip_special_tokens: bool,
) -> Option<Box<dyn IncrementalDecoder>> {
    tokenizer.incremental_decoder(skip_special_tokens)
}

#[cold]
fn token_text_sequence_stream(
    tokenizer: &HuggingFaceTokenizer,
    skip_special_tokens: bool,
) -> Option<Box<dyn IncrementalDecoder>> {
    let table = tokenizer.token_texts.as_ref()?;
    Some(Box::new(TokenTextStream::new(
        Arc::clone(table),
        skip_special_tokens,
    )))
}

fn sequence_stream_for(
    byte_level: Option<&Arc<ByteLevelTable>>,
    token_texts: Option<&Arc<TokenTextTable>>,
) -> SequenceStreamFn {
    if byte_level.is_some() {
        byte_level_sequence_stream
    } else if token_texts.is_some() {
        token_text_sequence_stream
    } else {
        no_sequence_stream
    }
}

/// Logs, once per load, which path a tokenizer's full decode takes: the
/// byte-level table (a `ByteLevel` decoder), the piece table (byte fallback),
/// the token-text table (a `WordPiece` or `Metaspace` decoder), or
/// `tokenizers` itself, with the decoder kind that kept the tables out.
fn log_decode_path(tokenizer: &HfTokenizer, byte_level: bool, pieces: bool, token_texts: bool) {
    let path = if byte_level {
        "byte-level table"
    } else if pieces {
        "piece table"
    } else if token_texts {
        "token-text table"
    } else {
        "tokenizers"
    };
    if byte_level || pieces || token_texts {
        tracing::info!(path, "tokenizer decode path");
    } else {
        tracing::info!(
            path,
            declined = %decoder_kind(tokenizer.get_decoder()),
            "tokenizer decode path (the tables take a ByteLevel decoder, the chain \
             [Replace U+2581 -> space] ByteFallback Fuse [Strip one leading space], \
             or a WordPiece or Metaspace decoder)"
        );
    }
}

fn has_byte_fallback(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteFallback(_) => true,
        DecoderWrapper::Sequence(sequence) => sequence.get_decoders().iter().any(has_byte_fallback),
        _ => false,
    }
}

fn has_byte_level(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteLevel(_) => true,
        DecoderWrapper::Sequence(sequence) => sequence.get_decoders().iter().any(has_byte_level),
        _ => false,
    }
}

/// Decode a chain at end of input, dropping bytes after its last complete
/// character before the byte-level decoder turns them into U+FFFD.
fn finish_byte_level_chain(
    decoder: &DecoderWrapper,
    mut tokens: Vec<String>,
) -> tokenizers::Result<Vec<String>> {
    match decoder {
        DecoderWrapper::Sequence(sequence) => {
            for decoder in sequence.get_decoders() {
                tokens = finish_byte_level_chain(decoder, tokens)?;
            }
            Ok(tokens)
        }
        DecoderWrapper::ByteLevel(_) => {
            let mut bytes = Vec::new();
            for token in tokens {
                push_token_bytes(&token, &mut bytes);
            }
            let end = cut_start(&bytes);
            Ok(vec![String::from_utf8_lossy(&bytes[..end]).into_owned()])
        }
        _ => decoder.decode_chain(tokens),
    }
}

/// Pending byte tokens from which a ByteFallback run can be lost: a valid
/// character has at most four bytes, a complete one streams at once.
const LOST_RUN_BYTES: usize = 4;

/// The byte each `<0xHH>` token of a ByteFallback vocabulary stands for,
/// indexed by id: the streaming step reads it per token, so it is a table
/// rather than a vocabulary lookup and a parse. Empty for other vocabularies.
/// Found by asking the pipeline for every spelling the `ByteFallback`
/// decoder reads (`<0x`, two characters it parses as a byte, `>`) rather
/// than by walking the vocabulary: the loader keeps no copy of it, and the
/// table reaches the last byte token's id wherever the file put it (past a
/// gap in the ids, or among the added tokens past the model's size). Where
/// every token reaches `ByteFallback` as its decode spelling
/// ([`spelling_reaches_byte_fallback`]), every added token's entry is then
/// set from that spelling (`simple_id_to_token`), which is what the decode
/// reads: the probe asks by content, and the spelling can differ from the
/// content (a normalized token's normalized text, kept too for a token the
/// load re-adds as not normalized). An added token whose spelling is a byte
/// on an id past the probe's table and at or past [`id_table_limit`] of the
/// vocabulary's `tokens` gets no entry, as the probe gave it none: the
/// spelling never sizes the table by an id the file names. On any other
/// chain the table is the probe by content alone.
fn byte_fallback_values<M: Model>(
    tokenizer: &TokenizerOf<M>,
    has_byte_fallback: bool,
    tokens: usize,
) -> Vec<Option<u8>> {
    if !has_byte_fallback {
        return Vec::new();
    }
    // The characters `from_str_radix` reads in a byte's two places: a hex
    // digit of either case, and a leading sign.
    const PLACES: &[u8] = b"0123456789abcdefABCDEF+";
    let mut values = Vec::new();
    for &high in PLACES {
        for &low in PLACES {
            let text = format!("<0x{}{}>", char::from(high), char::from(low));
            let Some(byte) = byte_token(&text) else {
                continue;
            };
            let Some(index) = tokenizer
                .token_to_id(&text)
                .and_then(|id| usize::try_from(id).ok())
            else {
                continue;
            };
            if values.len() <= index {
                values.resize(index + 1, None);
            }
            values[index] = Some(byte);
        }
    }
    if !tokenizer
        .get_decoder()
        .is_some_and(spelling_reaches_byte_fallback)
    {
        return values;
    }
    let added = tokenizer.get_added_vocabulary();
    for &id in added.get_added_tokens_decoder().keys() {
        let Ok(index) = usize::try_from(id) else {
            continue;
        };
        let byte = added
            .simple_id_to_token(id)
            .and_then(|spelling| byte_token(&spelling));
        if values.len() <= index {
            if byte.is_none() {
                continue;
            }
            if index >= id_table_limit(tokens) {
                continue;
            }
            values.resize(index + 1, None);
        }
        values[index] = byte;
    }
    values
}

/// The most ids the byte table may hold for an entry an added token's
/// spelling adds past the probe's: four per token the vocabulary holds (the
/// model's and the added ones), and 65,536 more: at 2 bytes an entry, some
/// 8 bytes a token and 128 KiB.
fn id_table_limit(tokens: usize) -> usize {
    tokens.saturating_mul(4).saturating_add(1 << 16)
}

/// Whether every token reaches the decoder's `ByteFallback` as its decode
/// spelling: the decoder is `ByteFallback`, or a sequence whose first
/// `ByteFallback` stands at its top level behind nothing but the marker
/// `Replace` (U+2581 to a space), the one stage the piece table also takes
/// ahead of it. That `Replace` leaves a byte spelling as it is and makes
/// none: a `<0xHH>` spelling holds neither U+2581 nor a space, and a
/// spelling it changes holds a space after it. Any other stage ahead of
/// `ByteFallback` can make or unmake a byte spelling.
fn spelling_reaches_byte_fallback(decoder: &DecoderWrapper) -> bool {
    let DecoderWrapper::Sequence(sequence) = decoder else {
        return matches!(decoder, DecoderWrapper::ByteFallback(_));
    };
    let marker = serde_json::json!(
        {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}
    );
    for decoder in sequence.get_decoders() {
        match decoder {
            DecoderWrapper::ByteFallback(_) => return true,
            DecoderWrapper::Replace(_)
                if serde_json::to_value(decoder).is_ok_and(|value| value == marker) => {}
            _ => return false,
        }
    }
    false
}

/// Whether a stream's end reads its trailing byte run through the decoder's
/// own stages ahead of `ByteFallback` (see
/// [`HuggingFaceTokenizer::cut_tail_through_stages`]): the decoder is a
/// sequence whose first top-level `ByteFallback` stands behind `Replace` and
/// `Strip` stages only, not the marker alone (there the table already reads
/// each id's spelling, see [`spelling_reaches_byte_fallback`]), and behind
/// it are none, `Fuse`, or `Fuse` then `Strip(" ", 1, 0)`, which keep the
/// text `ByteFallback` makes of a run.
fn end_reads_through_stages(decoder: &DecoderWrapper) -> bool {
    let DecoderWrapper::Sequence(sequence) = decoder else {
        return false;
    };
    let decoders = sequence.get_decoders();
    let Some(at) = decoders
        .iter()
        .position(|decoder| matches!(decoder, DecoderWrapper::ByteFallback(_)))
    else {
        return false;
    };
    let ahead_kept = decoders[..at]
        .iter()
        .all(|stage| matches!(stage, DecoderWrapper::Replace(_) | DecoderWrapper::Strip(_)));
    let behind_kept = match &decoders[at + 1..] {
        [] | [DecoderWrapper::Fuse(_)] => true,
        [DecoderWrapper::Fuse(_), last] => is_leading_space_strip(last),
        _ => false,
    };
    ahead_kept && behind_kept && !spelling_reaches_byte_fallback(decoder)
}

/// Whether `decoder` is `Strip(" ", 1, 0)`: one leading space of each token
/// it reads goes.
fn is_leading_space_strip(decoder: &DecoderWrapper) -> bool {
    let strip = serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
    serde_json::to_value(decoder).is_ok_and(|value| value == strip)
}

/// Whether the file marks a byte token special: an id of `values` (see
/// [`byte_fallback_values`]) whose decode spelling the added vocabulary
/// calls special. Only in such a file can a stream that skips special tokens skip a
/// byte token, so the streaming step asks its skip test of a byte only
/// there. Read once at load: every byte behind a lost run would pay it.
fn marks_byte_token_special<M: Model>(tokenizer: &TokenizerOf<M>, values: &[Option<u8>]) -> bool {
    let added = tokenizer.get_added_vocabulary();
    added.get_added_tokens_decoder().keys().any(|&id| {
        usize::try_from(id).is_ok_and(|index| matches!(values.get(index), Some(Some(_))))
            && added
                .simple_id_to_token(id)
                .is_some_and(|spelling| added.is_special_token(&spelling))
    })
}

pub(crate) const QWEN2_PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
struct AddedTokenConfig {
    /// Missing or null in the file is the empty text: no token, as the
    /// reference's binding reads it.
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    normalized: Option<bool>,
    #[serde(default)]
    special: bool,
}

/// The model of `settings` over a listed vocabulary and its merges' operands
/// in rank order, as the crate's builder makes it of the file, with a cache
/// of `words` words: the model of a section whose read listed the vocabulary
/// and built none.
fn bpe_of(
    settings: &BPE,
    listing: &Listing,
    merges: impl Iterator<Item = [u32; 2]>,
    words: usize,
) -> Option<BPE> {
    let text = |id: u32| listing.get(id).unwrap_or_default().to_owned();
    let vocab: Vocab = (0..listing.len()).map(|id| (text(id), id)).collect();
    let merges: Vec<(String, String)> = merges.map(|[a, b]| (text(a), text(b))).collect();
    let mut builder = BPE::builder()
        .fuse_unk(settings.fuse_unk)
        .byte_fallback(settings.byte_fallback)
        .ignore_merges(settings.ignore_merges)
        .vocab_and_merges(vocab, merges);
    if let Some(dropout) = settings.dropout {
        builder = builder.dropout(dropout);
    }
    if let Some(token) = &settings.unk_token {
        builder = builder.unk_token(token.clone());
    }
    if let Some(prefix) = &settings.continuing_subword_prefix {
        builder = builder.continuing_subword_prefix(prefix.clone());
    }
    if let Some(suffix) = &settings.end_of_word_suffix {
        builder = builder.end_of_word_suffix(suffix.clone());
    }
    let mut model = builder.build().ok()?;
    // A builder told zero words makes a model with no cache; the model read
    // from a file has one a caller may resize, so the bound is set as there.
    model.resize_cache(words);
    Some(model)
}

/// The encoders a tokenizer may serve an encode with before `tokenizers`
/// itself, chosen once per load by [`DirectEncoders::choose`].
struct DirectEncoders {
    #[cfg(feature = "tokenizers-v1")]
    v1: Option<V1Encoder>,
    native: Option<NativeEncoder>,
    wordpiece: Option<Box<WordPieceEncoder>>,
    unigram: Option<UnigramEncoder>,
}

impl DirectEncoders {
    /// The first path, in order of preference, that takes `tokenizer`: the
    /// opt-in v1 pipeline (behind its feature), the direct byte-level
    /// encoder, the direct WordPiece encoder, the direct Unigram encoder,
    /// else none and `tokenizers` encodes. Returns an error when a Unigram
    /// tokenizer's precompiled character map is corrupt on its header or on
    /// an ASCII lookup ([`UnigramLoadError::CorruptCharsmap`]) rather than
    /// falling back to `tokenizers`; a map corrupt only on a non-ASCII
    /// candidate declines like an unsupported configuration. The choice is
    /// logged once, with the reasons the paths before it declined, and
    /// counted per path ([`encode_path::encode_path_loads`]).
    fn choose<M: Model + ModelView + Serialize>(tokenizer: &TokenizerOf<M>) -> Result<Self> {
        #[cfg(feature = "tokenizers-v1")]
        let v1_declined = match V1Encoder::from_tokenizer(
            tokenizer,
            HuggingFaceTokenizer::BPE_WORDS_CACHED_PER_THREAD,
        ) {
            Ok(v1) => {
                encode_path::note_load(EncodePath::V1);
                tracing::info!(path = %EncodePath::V1, "tokenizer encode path");
                return Ok(Self {
                    v1: Some(v1),
                    native: None,
                    wordpiece: None,
                    unigram: None,
                });
            }
            Err(declined) => declined,
        };
        // Each direct encoder declines first a model kind that is not its
        // own, so a tokenizer all three decline is logged with the reason of
        // the encoder whose kind it is.
        let (native, wordpiece, unigram, path, native_declined) =
            match NativeEncoder::from_tokenizer(tokenizer) {
                Ok(native) => (Some(native), None, None, EncodePath::Native, None),
                Err(byte_level) => match WordPieceEncoder::from_tokenizer(tokenizer) {
                    Ok(wordpiece) => (
                        None,
                        Some(Box::new(wordpiece)),
                        None,
                        EncodePath::Native,
                        None,
                    ),
                    Err(wordpiece) => match UnigramEncoder::from_tokenizer(tokenizer) {
                        Ok(unigram) => (None, None, Some(unigram), EncodePath::Native, None),
                        Err(UnigramLoadError::CorruptCharsmap(reason)) => {
                            return Err(Error::msg(format!(
                                "Failed to load tokenizer: invalid precompiled character map: {reason}"
                            )));
                        }
                        Err(UnigramLoadError::Declined(unigram)) => {
                            let declined = match tokenizer.get_model().wrapper() {
                                ModelWrapper::WordPiece(_) => wordpiece.to_string(),
                                ModelWrapper::Unigram(_) => unigram.to_string(),
                                _ => byte_level.to_string(),
                            };
                            (None, None, None, EncodePath::Tokenizers, Some(declined))
                        }
                    },
                },
            };
        encode_path::note_load(path);
        // The opt-in pipeline is for BPE tokenizers: one of those it declines
        // is worth a warning (the opt-in did not take where it could have);
        // any other model kind was never its business.
        #[cfg(feature = "tokenizers-v1")]
        if matches!(tokenizer.get_model().wrapper(), ModelWrapper::BPE(_)) {
            tracing::warn!(
                path = %path,
                v1_declined = %v1_declined,
                native_declined = native_declined.as_deref(),
                "the opt-in tokenizers v1 pipeline declined this BPE tokenizer; its encodes take the next path"
            );
        } else {
            tracing::info!(
                path = %path,
                v1_declined = %v1_declined,
                native_declined = native_declined.as_deref(),
                "tokenizer encode path (the opt-in v1 pipeline takes BPE models only)"
            );
        }
        #[cfg(not(feature = "tokenizers-v1"))]
        tracing::info!(
            path = %path,
            native_declined = native_declined.as_deref(),
            "tokenizer encode path"
        );
        Ok(Self {
            #[cfg(feature = "tokenizers-v1")]
            v1: None,
            native,
            wordpiece,
            unigram,
        })
    }

    /// Words the `tokenizers` model may cache per thread: none behind the
    /// direct encode path (`native`), whose own piece cache, owned by the
    /// encoder and freed with it, answers in front of the model for every
    /// piece of up to 16 KiB (`LONG_PIECE_MAX_BYTES`: the short ones by
    /// count, the long ones, a paragraph in a script without word spaces
    /// say, within a byte budget; a longer piece is merged on every encode),
    /// else
    /// [`HuggingFaceTokenizer::BPE_WORDS_CACHED_PER_THREAD`]. The model's
    /// cache outlives the model: it is a thread-local the crate never
    /// clears, so every thread that encoded with a tokenizer the gateway
    /// dropped (an unload, a re-registration, a reload) kept the words it
    /// had cached for it, half a MB per thread per dropped tokenizer. The
    /// piece cache is owned by the encoder and freed with it.
    fn bpe_words_cached(&self) -> usize {
        if self.native.is_some() {
            0
        } else {
            HuggingFaceTokenizer::BPE_WORDS_CACHED_PER_THREAD
        }
    }

    /// Reads the vocabulary into the direct encoder's seed: an entry's ids
    /// from the path's own tables, the model asked only where the path has
    /// none (see `NativeEncoder::seed_vocabulary`).
    fn seed_native(
        &mut self,
        model: &ModelWrapper,
        listing: Option<&Listing>,
        walk: Option<Box<[[u32; 3]]>>,
    ) {
        if let Some(native) = &mut self.native {
            native.seed_vocabulary(model, listing, walk);
        }
    }

    /// Whether the direct encoder's seed walks the file's merges (see
    /// `NativeEncoder::walks_merges`), asked while the read is at hand.
    fn walks_merges(&self, read: Option<&ReadBpe>) -> bool {
        self.native
            .as_ref()
            .is_some_and(|native| native.walks_merges(read))
    }
}

/// What an encode runs on, shared between the wrapper and the deferred
/// encode of a prompt rendered by segments (an [`EncodeJob`] outlives the
/// borrow of the wrapper that prepared it).
struct EncoderCore {
    tokenizer: HfTokenizer,
    /// The direct encode path for byte-level BPE tokenizers of the common
    /// shape (see `native`), when [`DirectEncoders::choose`] took it;
    /// `None` keeps every encode in `tokenizers`.
    native: Option<NativeEncoder>,
    /// The crate's direct WordPiece encoder (see `wordpiece`), when
    /// [`DirectEncoders::choose`] took it for a tokenizer `native` does
    /// not serve.
    wordpiece: Option<Box<WordPieceEncoder>>,
    /// The crate's direct Unigram encoder (see `unigram`), when
    /// [`DirectEncoders::choose`] took it for a tokenizer neither encoder
    /// above serves.
    unigram: Option<UnigramEncoder>,
    /// Every added token, special or not, as one leftmost-longest matcher
    /// over the raw text, built on first use (only a renderer with an
    /// encoder of its own asks, and the load of a template that builds its
    /// control spellings; a vocabulary can carry tens of thousands of added
    /// tokens, which any other Jinja-rendered model never pays for); `None`
    /// for a vocabulary without added tokens. It tells whether the flat
    /// encode of a prompt rendered by segments would cut out exactly the
    /// renderer's control tokens.
    added: OnceLock<Option<Box<ControlMatcher>>>,
    /// `tokenizer` without its added vocabulary, built on first use: the
    /// plain segments the direct path declines are encoded by it, every
    /// spelling in them as text.
    plain: OnceLock<HfTokenizer>,
    /// [`Self::plain`] for a plain segment after a control, under a
    /// `Metaspace` pre-tokenizer that prepends the word marker at the start
    /// of the text only: the same pipeline with the scheme `never`, built on
    /// first use (see [`Self::plain_tokenizer`]).
    plain_after_control: OnceLock<HfTokenizer>,
    /// Whether the pipeline matches an added token after normalization,
    /// read on first use (see [`Self::matches_after_normalization`]).
    matches_after_normalization: OnceLock<bool>,
    /// The largest id of the vocabulary, added tokens included, read on
    /// first use (see `max_token_id`): the model's part from
    /// [`Self::model_max_id`] where the load read it, else a walk of the
    /// whole vocabulary.
    max_token_id: OnceLock<Option<TokenIdType>>,
    /// One past the largest id where the ids have no gap, read on first use
    /// (see `dense_end`).
    dense_end: OnceLock<Option<TokenIdType>>,
    /// The ids the model answered for with a token, a bit an id, filled as
    /// streams meet them (see `model_ids`).
    model_ids: OnceLock<Box<[AtomicU64]>>,
    /// The model's largest id as the load's one-pass read of the file saw
    /// it (`ReadBpe::max_id`); `None` for a tokenizer built elsewhere.
    model_max_id: Option<TokenIdType>,
    /// What answers for the model of `tokenizer` where the load built none:
    /// that model is then empty.
    vocabulary: Option<Vocabulary>,
    /// `tokenizer` with its model built, at the first ask of
    /// [`Self::pipeline`] where the load built none. Boxed: a tokenizer
    /// nobody asks holds a pointer for it.
    whole: OnceLock<Box<HfTokenizer>>,
    flagged_added_mask: OnceLock<u8>,
}

/// The vocabulary of a BPE section whose model the load did not build (one
/// that says `byte_fallback`, on the sentencepiece path, whose encode and
/// decode read the crate's own tables): the read's listing and the ids by
/// their text.
struct Vocabulary {
    listing: Arc<Listing>,
    index: Arc<TextIndex>,
    /// The added tokens the index does not answer with their own id (one
    /// past the listing, one on a model id of another text): looked up
    /// first, as the added vocabulary is. Empty as a rule.
    shadow: HashMap<String, u32>,
}

impl EncoderCore {
    fn new(
        tokenizer: HfTokenizer,
        native: Option<NativeEncoder>,
        wordpiece: Option<Box<WordPieceEncoder>>,
        unigram: Option<UnigramEncoder>,
        vocabulary: Option<Vocabulary>,
        model_max_id: Option<TokenIdType>,
    ) -> Self {
        Self {
            tokenizer,
            native,
            wordpiece,
            unigram,
            added: OnceLock::new(),
            plain: OnceLock::new(),
            plain_after_control: OnceLock::new(),
            matches_after_normalization: OnceLock::new(),
            max_token_id: OnceLock::new(),
            dense_end: OnceLock::new(),
            model_ids: OnceLock::new(),
            model_max_id,
            vocabulary,
            whole: OnceLock::new(),
            flagged_added_mask: OnceLock::new(),
        }
    }

    /// The id of `token`, an added token first, as the pipeline looks it up.
    fn token_to_id(&self, token: &str) -> Option<u32> {
        let Some(vocabulary) = &self.vocabulary else {
            return self.tokenizer.token_to_id(token);
        };
        if let Some(&id) = vocabulary.shadow.get(token) {
            return Some(id);
        }
        vocabulary.index.get(&*vocabulary.listing, token.as_bytes())
    }

    /// The pipeline with its model: the one held, or, where the load built
    /// no model, a copy with the model built of the listing and the direct
    /// path's merges, once, at the first ask.
    fn pipeline(&self) -> &HfTokenizer {
        let Some(vocabulary) = &self.vocabulary else {
            return &self.tokenizer;
        };
        self.whole.get_or_init(|| {
            // The load keeps a vocabulary in the model's place on the
            // sentencepiece path alone, whose merges resolve in its listing:
            // a model that does not build here is a broken load, and says so.
            let built = match (
                self.tokenizer.get_model(),
                self.native
                    .as_ref()
                    .and_then(NativeEncoder::sentencepiece_pairs_by_rank),
            ) {
                (ModelWrapper::BPE(settings), Some(merges)) => {
                    bpe_of(settings, &vocabulary.listing, merges.into_iter(), 0)
                }
                _ => None,
            };
            let mut whole = Box::new(self.tokenizer.clone());
            match built {
                Some(model) => {
                    whole.with_model(model);
                }
                None => tracing::error!(
                    "a listed vocabulary's model does not build: the pipeline holds an empty one"
                ),
            }
            whole
        })
    }

    /// Whether `text` is one added token of the vocabulary, special or not:
    /// a lookup, where [`Self::added`] would build its matcher.
    fn is_added(&self, text: &str) -> bool {
        self.tokenizer
            .get_added_vocabulary()
            .get_vocab()
            .contains_key(text)
    }

    /// The added tokens of the vocabulary, special or not: each spelling,
    /// and whether its entry carries a flag under which the flat encode
    /// reads more than the spelling or none of it (the token takes the
    /// whitespace beside it, or matches only as a whole word), or reads it
    /// in a later pass (the token is matched after normalization).
    fn added_entries(&self) -> impl Iterator<Item = (&str, bool)> {
        self.tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .values()
            .map(|token| {
                let flagged = token.lstrip || token.rstrip || token.single_word || token.normalized;
                (token.content.as_str(), flagged)
            })
    }

    /// The ids, in order, of the added tokens that keep their id where a
    /// request types them under templates that hold `written` between
    /// marks: the ones the vocabulary does not flag special, that the
    /// templates write nowhere as a control, and that the flat encode reads
    /// alone and as they stand (no flag on the entry, as in
    /// [`Self::added_entries`]). `None` when there is none.
    ///
    /// A checkpoint with its own vocabulary file keeps none: that file's
    /// reader encodes every request string as plain text, so the reference
    /// reads no added token a request types. A template that builds its
    /// spellings has no such reader beside it. Its reference is the flat
    /// encode, which reads every added token a request types as its token,
    /// and a request types some on purpose (the place holder of an image).
    /// So there only what the templates write and what the vocabulary flags
    /// special is taken as a control; any other added token reads as the
    /// flat encode reads it.
    fn kept(&self, written: &[String]) -> Option<Box<[u32]>> {
        let mut kept: Vec<u32> = self
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| {
                let flagged = token.special
                    || token.lstrip
                    || token.rstrip
                    || token.single_word
                    || token.normalized;
                !flagged && !written.contains(&token.content)
            })
            .map(|(&id, _)| id)
            .collect();
        kept.sort_unstable();
        (!kept.is_empty()).then(|| kept.into_boxed_slice())
    }

    fn control_matcher(&self) -> Option<&ControlMatcher> {
        self.added
            .get_or_init(|| {
                let added: Vec<Added> = self
                    .tokenizer
                    .get_added_vocabulary()
                    .get_vocab()
                    .iter()
                    .map(|(content, &id)| Added::plain(content.clone(), id))
                    .collect();
                ControlMatcher::build(&added)
                    .unwrap_or_else(|declined| {
                        debug!(%declined, "no matcher over the added tokens; prompts rendered by segments are encoded by segments");
                        None
                    })
                    .map(Box::new)
            })
            .as_deref()
    }

    /// The matcher over the added vocabulary, built on first use.
    fn added(&self) -> Option<&AddedTokens> {
        self.control_matcher().map(ControlMatcher::added)
    }

    /// Whether the pipeline matches an added token after normalization: an
    /// entry says so, and the normalizer is more than an empty sequence.
    /// The flat encode then reads as that token a text the normalizer turns
    /// into its spelling, which the matcher of [`Self::added`], a reader of
    /// the raw text, passes. A prompt rendered by segments is encoded by
    /// segments under such a pipeline: there the text is its characters.
    /// A template that builds its control spellings stays as it is under
    /// it (see `ChatTemplateState::mark_built_controls`).
    fn matches_after_normalization(&self) -> bool {
        *self.matches_after_normalization.get_or_init(|| {
            let normalizes = match self.tokenizer.get_normalizer() {
                None => false,
                Some(NormalizerWrapper::Sequence(steps)) => !steps.as_ref().is_empty(),
                Some(_) => true,
            };
            normalizes
                && self
                    .tokenizer
                    .get_added_vocabulary()
                    .get_added_tokens_decoder()
                    .values()
                    .any(|token| token.normalized)
        })
    }

    /// Whether the flat encode of `text` cuts out exactly the added tokens at
    /// `controls` (the renderer's control tokens, in order): then it is the
    /// segment encode and the text can be encoded as text, through every
    /// path and cache a flat encode takes. False when another added-token
    /// spelling occurs in the text (one a client typed), or a control is no
    /// added token of this vocabulary. Reads raw text: callers must rule out
    /// normalized added tokens ([`Self::matches_after_normalization`]) and
    /// flagged controls ([`Self::has_flagged_control`]) first.
    fn flat_encode_is_segment_encode(&self, text: &str, controls: &[Range<usize>]) -> bool {
        match self.control_matcher() {
            Some(matcher) => matcher.ranges_equal(text, controls),
            None => controls.is_empty(),
        }
    }

    fn has_flagged_control(
        &self,
        text: &str,
        controls: &[Range<usize>],
        check_normalized: bool,
    ) -> bool {
        let mask = *self.flagged_added_mask.get_or_init(|| {
            self.tokenizer
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .values()
                .fold(0u8, |m, t| {
                    m | u8::from(t.lstrip || t.rstrip || t.single_word)
                        | (u8::from(t.normalized) << 1)
                })
        });
        let need = 1 | (u8::from(check_normalized) << 1);
        if mask & need == 0 {
            return false;
        }
        let decoder = self
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder();
        controls.iter().any(|range| {
            self.token_to_id(&text[range.clone()])
                .and_then(|id| decoder.get(&id))
                .is_some_and(|t| {
                    t.lstrip || t.rstrip || t.single_word || (check_normalized && t.normalized)
                })
        })
    }

    #[inline]
    fn can_encode_from_text(
        &self,
        text: &str,
        controls: &[Range<usize>],
        check_normalized: bool,
        kept: Option<&[u32]>,
    ) -> bool {
        !self.matches_after_normalization()
            && !self.has_flagged_control(text, controls, check_normalized)
            && match kept {
                Some(kept) => self
                    .added()
                    .is_some_and(|added| marks::flat_encode_keeps(added, kept, text, controls)),
                None => self.flat_encode_is_segment_encode(text, controls),
            }
    }

    /// The ids of a prompt rendered by segments: each control segment as
    /// the id of its spelling, the plain text between two controls through
    /// the pre-tokenizer and the model as one text with no added token cut
    /// out of it (the family's reference library encodes the plain regions
    /// of a prompt the same way). A control spelling the vocabulary has no
    /// token for is text, joined with the plain text around it so that its
    /// pieces merge with their neighbours as the flat encode merged them.
    fn encode_segments(&self, segments: &[PromptSegment]) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(segments.iter().map(|s| s.text.len() / 3 + 1).sum());
        let mut plain = String::new();
        for segment in segments {
            let control = segment
                .allow_special
                .then(|| self.token_to_id(&segment.text))
                .flatten();
            match control {
                Some(id) => {
                    if !plain.is_empty() {
                        self.encode_plain(&plain, ids.is_empty(), &mut ids)?;
                        plain.clear();
                    }
                    ids.push(id);
                }
                None => {
                    if segment.allow_special {
                        debug!(token = %segment.text, "a control token the vocabulary lacks is encoded as text");
                    }
                    plain.push_str(&segment.text);
                }
            }
        }
        if !plain.is_empty() {
            self.encode_plain(&plain, ids.is_empty(), &mut ids)?;
        }
        Ok(ids)
    }

    /// Appends the ids of `text` with every spelling in it encoded as text:
    /// the direct path without its added-token cut, else (an input it
    /// declines, or no direct path) `tokenizers` without the added
    /// vocabulary, as the region at the start of the prompt (`at_start`) or
    /// after a control. The opt-in v1 pipeline has no such mode and is
    /// passed by.
    fn encode_plain(&self, text: &str, at_start: bool, ids: &mut Vec<u32>) -> Result<()> {
        if let Some(native) = &self.native {
            match native.encode_plain(Some(self.tokenizer.get_model()), text, at_start) {
                Ok(plain) => {
                    ids.extend(plain);
                    return Ok(());
                }
                Err(fallback) => encode_path::note_fallback(fallback),
            }
        }
        let encoding = self
            .plain_tokenizer(at_start)
            .encode_fast(text, false)
            .map_err(|e| Error::msg(format!("Encoding failed: {e}")))?;
        ids.extend_from_slice(encoding.get_ids());
        Ok(())
    }

    /// The pipeline without its added vocabulary, cloned once on first use:
    /// as loaded for a region at the start of the prompt; for a region after
    /// a control, under a `Metaspace` pre-tokenizer that prepends the word
    /// marker at the start of the text only (the scheme `first`), the same
    /// with the scheme `never`, which is how the flat encode treats a split
    /// that does not start the text.
    fn plain_tokenizer(&self, at_start: bool) -> &HfTokenizer {
        let plain_of = || {
            let mut plain = self.pipeline().clone();
            plain.with_added_vocabulary(AddedVocabulary::new());
            plain
        };
        let after_control = match self.tokenizer.get_pre_tokenizer() {
            Some(PreTokenizerWrapper::Metaspace(metaspace))
                if !at_start && metaspace.get_prepend_scheme() == PrependScheme::First =>
            {
                Some(Metaspace::new(
                    metaspace.get_replacement(),
                    PrependScheme::Never,
                    metaspace.get_split(),
                ))
            }
            _ => None,
        };
        match after_control {
            None => self.plain.get_or_init(plain_of),
            Some(never) => self.plain_after_control.get_or_init(|| {
                let mut plain = plain_of();
                plain.with_pre_tokenizer(Some(never));
                plain
            }),
        }
    }
}

/// What a configured token the pipeline cannot place on its declared id
/// means to the loader (the rule is on `add_config_tokens`).
#[derive(Clone, Copy)]
enum MisplacedToken {
    /// The configuration is the only source of the added tokens
    /// (vocab.json + merges.txt): the load fails, as it always has.
    RefusesTheLoad,
    /// tokenizer.json holds the model's added tokens; the configuration's
    /// special tokens ride along where they fit, and one that does not is
    /// left out with a warning, as every configured token was before this
    /// path read the configuration. A token declared `special: false` that
    /// the file lacks is never added here: it stays text.
    IsLeftOut,
}

impl HuggingFaceTokenizer {
    /// The direct encoder, for the crate's tests of what a load built.
    #[cfg(all(test, not(feature = "tokenizers-v1")))]
    pub(crate) fn native_encoder(&self) -> Option<&NativeEncoder> {
        self.core.native.as_ref()
    }

    /// The path this tokenizer's encodes take, chosen at load (see
    /// [`EncodePath`]).
    pub fn encode_path(&self) -> EncodePath {
        #[cfg(feature = "tokenizers-v1")]
        if self.v1.is_some() {
            return EncodePath::V1;
        }
        if self.core.native.is_some()
            || self.core.wordpiece.is_some()
            || self.core.unigram.is_some()
        {
            EncodePath::Native
        } else {
            EncodePath::Tokenizers
        }
    }

    /// Whether this tokenizer uses the opt-in tokenizers v1 encode pipeline.
    /// Unsupported configurations retain the existing encode path.
    pub fn uses_v1_encoder(&self) -> bool {
        self.encode_path() == EncodePath::V1
    }

    /// The `tokenizers` pipeline behind this tokenizer, as loaded: the
    /// vocabulary and stages of `tokenizer.json`, with the post-processor
    /// the configuration prescribes when `tokenizer_config.json` sets
    /// `add_bos_token` or `add_eos_token`, and with the file's `truncation`
    /// and `padding` blocks cleared (both rules are on [`Self::from_file`]).
    /// A cross-check of the crate's ids against the `tokenizers` crate
    /// compares with this pipeline, which adds the same special tokens on
    /// request, or with `add_special_tokens` off, where it and
    /// `tokenizer.json` read alone agree once that file's blocks are cleared
    /// too.
    ///
    /// A BPE section that says `byte_fallback` is loaded without the model
    /// of the `tokenizers` crate where the crate's own tables run every
    /// encode and decode. There the first call builds that model (its
    /// vocabulary maps and its merge map, a good part of what a load costs),
    /// once, and the tokenizer holds it from then on. On a file that lists
    /// a merge twice, the model built there numbers its merges without the
    /// gap; every encode and its written form are those of the file's model.
    pub fn tokenizers_pipeline(&self) -> &HfTokenizer {
        self.core.pipeline()
    }

    /// The vocabulary's size with the added tokens, as `get_vocab_size(true)`
    /// of [`Self::tokenizers_pipeline`]: the model's size and the added
    /// tokens whose text is no token of the model. The tokenizer's own
    /// tables answer; nothing is built.
    pub fn vocab_size_with_added_tokens(&self) -> usize {
        let Some(vocabulary) = &self.core.vocabulary else {
            return self.core.tokenizer.get_vocab_size(true);
        };
        let added = self.core.tokenizer.get_added_vocabulary().get_vocab();
        let outside = added
            .keys()
            .filter(|text| {
                vocabulary
                    .index
                    .get(&*vocabulary.listing, text.as_bytes())
                    .is_none()
            })
            .count();
        vocabulary.listing.len() as usize + outside
    }

    /// Create a tokenizer from a HuggingFace tokenizer JSON file.
    ///
    /// Special tokens on request: an encode with `add_special_tokens` set
    /// adds what the checkpoint's configuration prescribes, not only what
    /// `tokenizer.json` holds. When the sibling `tokenizer_config.json` sets
    /// `add_bos_token` or `add_eos_token` to `true`, the loader replaces the
    /// file's post-processor with the template `{bos} $A {eos}` (each end as
    /// configured, when its token is in the vocabulary), the one the
    /// `transformers` Llama-style fast tokenizer classes install at load
    /// (`update_post_processor`), so the ids are those the serving engine's
    /// tokenizer produces. A checkpoint whose `tokenizer.json` carries a
    /// plain `ByteLevel` post-processor while its configuration says
    /// `add_bos_token: true` therefore gets the configured BOS prepended on
    /// request, where the `tokenizers` crate reading `tokenizer.json` alone
    /// adds nothing; without the flag the ids are the file's in both.
    /// Nothing changes unless one of the two is an explicit `true` (with
    /// `add_bos_token` unset and `add_eos_token: true`, the BOS stays when
    /// the file's post-processor already adds tokens). A cross-check against
    /// the `tokenizers` crate compares with [`Self::tokenizers_pipeline`],
    /// the same post-processor, or with the flag off.
    ///
    /// The file's `truncation` and `padding` blocks do not apply: they are
    /// the defaults the serving engine's tokenizer keeps for a call that asks
    /// to truncate or pad, and a plain encode runs with both off, so a prompt
    /// longer than the block's `max_length` encodes to its whole id list here
    /// as there.
    pub fn from_file(file_path: &str) -> Result<Self> {
        // Try to auto-discover chat template if not explicitly provided
        let path = Path::new(file_path);
        let chat_template_path = path.parent().and_then(discover_chat_template_in_dir);
        Self::from_file_with_chat_template(file_path, chat_template_path.as_deref())
    }

    /// Create a tokenizer from a HuggingFace tokenizer JSON file with an
    /// optional chat template; the special-token rule of [`Self::from_file`]
    /// applies.
    pub fn from_file_with_chat_template(
        file_path: &str,
        chat_template_path: Option<&str>,
    ) -> Result<Self> {
        // The two steps of the library's `from_file`, with the text of the
        // file kept for a second read of its model section.
        let tokenizer = {
            let failed =
                |e: &dyn std::fmt::Display| Error::msg(format!("Failed to load tokenizer: {e}"));
            let content = std::fs::read_to_string(file_path).map_err(|e| failed(&e))?;
            let mut tokenizer: LoadingTokenizer =
                serde_json::from_str(&content).map_err(|e| failed(&e))?;
            // A Unigram section the library's reader took has that reader's
            // scores: the section is read once more, for the scores the
            // reference reads.
            if tokenizer.get_model().rescore() {
                let model = crate::unigram_scores::of_file(&content).map_err(|e| failed(&e))?;
                tokenizer.with_model(LateBoundModel::from(model));
            }
            tokenizer
        };
        Self::from_built_tokenizer(tokenizer, Path::new(file_path), chat_template_path)
    }

    /// Create a Qwen2-compatible byte-level BPE tokenizer from a Hugging Face
    /// directory containing `vocab.json`, `merges.txt`, and
    /// `tokenizer_config.json` but no `tokenizer.json`, with an optional
    /// explicit chat template. The special-token rule of [`Self::from_file`]
    /// applies to the configuration here too.
    pub fn from_vocab_and_merges_dir_with_chat_template(
        dir: &Path,
        chat_template_path: Option<&str>,
    ) -> Result<Self> {
        let tokenizer = Self::build_qwen2_bpe_tokenizer(dir)?;
        // Shared initialization only needs this path to locate sibling config
        // files. The file itself intentionally does not exist in this layout.
        let logical_tokenizer_path = dir.join("tokenizer.json");
        Self::from_built_tokenizer(tokenizer, &logical_tokenizer_path, chat_template_path)
    }

    fn build_qwen2_bpe_tokenizer(dir: &Path) -> Result<LoadingTokenizer> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let config_path = dir.join("tokenizer_config.json");

        let config_content = std::fs::read_to_string(&config_path).map_err(|error| {
            Error::msg(format!("Failed to read {}: {error}", config_path.display()))
        })?;
        let config: serde_json::Value = serde_json::from_str(&config_content).map_err(|error| {
            Error::msg(format!(
                "Failed to parse {}: {error}",
                config_path.display()
            ))
        })?;
        let tokenizer_class = config
            .get("tokenizer_class")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                Error::msg(format!(
                    "{} is missing tokenizer_class; cannot infer vocab.json + merges.txt semantics",
                    config_path.display()
                ))
            })?;
        if !matches!(tokenizer_class, "Qwen2Tokenizer" | "Qwen2TokenizerFast") {
            return Err(Error::msg(format!(
                "Unsupported vocab.json + merges.txt tokenizer_class '{tokenizer_class}' in {}",
                config_path.display()
            )));
        }

        let vocab_path_str = vocab_path.to_str().ok_or_else(|| {
            Error::msg(format!("Tokenizer path is not valid UTF-8: {vocab_path:?}"))
        })?;
        let merges_path_str = merges_path.to_str().ok_or_else(|| {
            Error::msg(format!(
                "Tokenizer path is not valid UTF-8: {merges_path:?}"
            ))
        })?;
        let bpe = BPE::builder()
            .files(vocab_path_str.to_string(), merges_path_str.to_string())
            .build()
            .map_err(|error| Error::msg(format!("Failed to build Qwen2 BPE model: {error}")))?;
        let mut tokenizer = LoadingTokenizer::new(LateBoundModel::from(ModelWrapper::BPE(bpe)));

        tokenizer
            .with_normalizer(Some(NFC))
            .map_err(|error| Error::msg(format!("Failed to configure NFC normalizer: {error}")))?;
        let split = Split::new(
            SplitPattern::Regex(QWEN2_PRETOKENIZE_REGEX.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|error| Error::msg(format!("Failed to build Qwen2 pre-tokenizer: {error}")))?;
        let add_prefix_space = config
            .get("add_prefix_space")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let byte_level = ByteLevel::default()
            .add_prefix_space(add_prefix_space)
            .use_regex(false);
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            PreTokenizerWrapper::Split(split),
            PreTokenizerWrapper::ByteLevel(byte_level),
        ])));
        tokenizer.with_decoder(Some(ByteLevel::default()));
        tokenizer.with_post_processor(Some(ByteLevel::default().trim_offsets(false)));

        let (added_tokens, unread) = Self::config_added_tokens(&config, &config_path);
        // The configuration is the only source of the added tokens here: an
        // entry that does not read refuses the load, as it always has.
        if let Some(unread) = unread.into_iter().next() {
            return Err(Error::msg(unread));
        }
        Self::add_config_tokens(
            &mut tokenizer,
            &added_tokens,
            MisplacedToken::RefusesTheLoad,
        )?;

        Ok(tokenizer)
    }

    /// The added tokens `tokenizer_config.json` declares (`added_tokens_decoder`:
    /// the id, the content and the matching flags of each), sorted by id, and
    /// the entries that do not read (a key that is not an id, a shape the
    /// parser rejects), each as the error text that names it. The file names
    /// a token's normalization or leaves it to the `transformers` default (a
    /// special token raw, any other normalized). What an entry that does not
    /// read means is the caller's: the vocab.json + merges.txt path refuses
    /// the load, the tokenizer.json path leaves that entry out.
    fn config_added_tokens(
        config: &serde_json::Value,
        config_path: &Path,
    ) -> (Vec<(u32, AddedToken)>, Vec<String>) {
        let mut added_tokens = Vec::new();
        let mut unread = Vec::new();
        if let Some(decoder) = config
            .get("added_tokens_decoder")
            .and_then(serde_json::Value::as_object)
        {
            for (raw_id, raw_token) in decoder {
                let id = match raw_id.parse::<u32>() {
                    Ok(id) => id,
                    Err(error) => {
                        unread.push(format!(
                            "Invalid added token ID '{raw_id}' in {}: {error}",
                            config_path.display()
                        ));
                        continue;
                    }
                };
                let entry: AddedTokenConfig = match serde_json::from_value(raw_token.clone()) {
                    Ok(entry) => entry,
                    Err(error) => {
                        unread.push(format!(
                            "Invalid added token {raw_id} in {}: {error}",
                            config_path.display()
                        ));
                        continue;
                    }
                };
                let content = entry.content.unwrap_or_default();
                if content.is_empty() {
                    // No text is no token: the pipeline's add ignores it, and so
                    // does the placement below.
                    warn!(
                        config_id = id,
                        "tokenizer_config.json declares an added token without text; ignored"
                    );
                    continue;
                }
                let normalized = entry.normalized.unwrap_or(!entry.special);
                let token = AddedToken::from(content, entry.special)
                    .single_word(entry.single_word)
                    .lstrip(entry.lstrip)
                    .rstrip(entry.rstrip)
                    .normalized(normalized);
                added_tokens.push((id, token));
            }
        }
        added_tokens.sort_unstable_by_key(|(id, _)| *id);
        (added_tokens, unread)
    }

    /// Adds the configuration's tokens the pipeline lacks, each on the id the
    /// configuration names. `transformers` and the engine's tokenizer read
    /// `tokenizer_config.json`'s tokens on top of `tokenizer.json`'s, so a
    /// token only the configuration declares (a checkpoint's audio or
    /// speech controls, say) is a token of the model: without it the text
    /// encodes as plain pieces, its id decodes to nothing, and the gateway's
    /// bound reads the id as unknown. The configuration is read against the
    /// pipeline's added tokens, as `transformers` reads it, not against the
    /// model's table: a token already added on its id is left as it is; one
    /// added under another id keeps the pipeline's id (the two files
    /// disagree: the file wins, as it does for `transformers`, whose adds
    /// reuse an existing id) and is noted; a token the table holds as a plain
    /// piece goes through the add and keeps the table's id, which makes it
    /// an added token (matched whole, dropped by a skip-special decode) as
    /// the configuration says. The pipeline assigns new ids in order past
    /// the highest it holds (or from the table's size), so where a token
    /// would land is known before the add; one that would land elsewhere
    /// than declared is what `misplaced` says: refused where the
    /// configuration is the only source of the ids, left out with a
    /// warning on the tokenizer.json path, where the file's tokens stand
    /// and the configuration's extras ride along where they fit (a
    /// checkpoint that declares `</think>` on an id the table holds for
    /// another piece loads as it always did, that token as text). A table
    /// with holes can hold a piece on the next free id itself: on the
    /// tokenizer.json path a token that would land there is left out the
    /// same way, with a warning that names the piece. On the
    /// tokenizer.json path a token the configuration declares
    /// `special: false` and the file lacks stays text, as it was before
    /// this path read the block. It takes no id, and the pipeline fills
    /// ids in order, so once such a token is skipped on the next free id
    /// every special token declared past it is left out too, each with a
    /// warning that names the text token. Returns how many tokens were
    /// added.
    fn add_config_tokens<M: Model>(
        tokenizer: &mut TokenizerOf<M>,
        config_tokens: &[(u32, AddedToken)],
        misplaced: MisplacedToken,
    ) -> Result<usize> {
        let table = u32::try_from(tokenizer.get_vocab_size(false))
            .map_err(|_| Error::msg("the model's table exceeds the u32 id range"))?;
        let added = tokenizer.get_added_vocabulary();
        let mut next_id = added
            .get_added_tokens_decoder()
            .keys()
            .max()
            .map_or(table, |max| if *max >= table { max + 1 } else { table });
        let mut missing: Vec<(u32, AddedToken)> = Vec::new();
        // The contents queued for the add so far, on the ids they will take: the
        // pipeline's add reads its own map token by token, so a content declared
        // twice is held on the first id by the time the second is added.
        let mut queued: HashMap<&str, u32> = HashMap::new();
        // The text token the tokenizer.json path skipped on the next free id.
        // That id stays empty, so no new token declared past it can be placed.
        let mut text_on_next_id: Option<&str> = None;
        for (id, token) in config_tokens {
            match added.get_vocab().get(&token.content) {
                Some(held) if held == id => {}
                Some(held) => {
                    warn!(
                        token = %token.content,
                        config_id = id,
                        pipeline_id = held,
                        "tokenizer_config.json and the pipeline disagree on an added token's id; the pipeline's id stands"
                    );
                }
                None => {
                    // A piece the table holds keeps the table's id, a content queued
                    // earlier keeps the id it was queued under, a new token takes
                    // the next one.
                    let table_id = tokenizer.token_to_id(&token.content);
                    let queued_id = queued.get(token.content.as_str()).copied();
                    let is_new = table_id.is_none() && queued_id.is_none();
                    let lands_on = queued_id.or(table_id).unwrap_or(next_id);
                    if !token.special && matches!(misplaced, MisplacedToken::IsLeftOut) {
                        // Stays text; one the add would have put on the next
                        // free id leaves that id empty.
                        if is_new && lands_on == *id {
                            text_on_next_id = Some(token.content.as_str());
                        }
                        continue;
                    }
                    if lands_on != *id {
                        match misplaced {
                            MisplacedToken::RefusesTheLoad => {
                                return Err(Error::msg(format!(
                                    "Added token '{}' expected ID {id}, got Some({lands_on}); non-contiguous explicit added-token IDs are unsupported",
                                    token.content
                                )));
                            }
                            MisplacedToken::IsLeftOut => {
                                match text_on_next_id.filter(|_| is_new) {
                                    Some(text_token) => warn!(
                                        token = %token.content,
                                        config_id = id,
                                        would_land_on = lands_on,
                                        text_token = %text_token,
                                        "tokenizer_config.json declares a special token past a `special: false` token that tokenizer.json lacks; the text token is not added, so its id stays empty and the special token is left out, as tokenizer.json alone reads it"
                                    ),
                                    None => warn!(
                                        token = %token.content,
                                        config_id = id,
                                        would_land_on = lands_on,
                                        "tokenizer_config.json declares an added token on an id the pipeline cannot place; the token is left out, as tokenizer.json alone reads it"
                                    ),
                                }
                                continue;
                            }
                        }
                    }
                    // A table with holes can hold another piece on the next free
                    // id: a token added there would take that piece's decode.
                    if is_new && matches!(misplaced, MisplacedToken::IsLeftOut) {
                        if let Some(piece) = tokenizer.get_model().id_to_token(lands_on) {
                            warn!(
                                token = %token.content,
                                config_id = id,
                                table_piece = %piece,
                                "tokenizer_config.json declares a special token on an id the model's table holds for another piece; the token is left out, as tokenizer.json alone reads it"
                            );
                            continue;
                        }
                    }
                    if is_new {
                        next_id += 1;
                        text_on_next_id = None;
                    }
                    queued.insert(token.content.as_str(), lands_on);
                    missing.push((*id, token.clone()));
                }
            }
        }
        if missing.is_empty() {
            return Ok(0);
        }
        tokenizer
            .add_tokens(missing.iter().map(|(_, token)| token.clone()))
            .map_err(|error| Error::msg(format!("Failed to add configured tokens: {error}")))?;
        for (expected_id, token) in &missing {
            let actual_id = tokenizer.token_to_id(&token.content);
            if actual_id != Some(*expected_id) {
                return Err(Error::msg(format!(
                    "Added token '{}' expected ID {expected_id}, got {actual_id:?}; non-contiguous explicit added-token IDs are unsupported",
                    token.content
                )));
            }
        }
        info!(
            added = missing.len(),
            "added the tokens tokenizer_config.json declares that the pipeline did not hold"
        );
        Ok(missing.len())
    }

    /// Settles the added tokens matched after normalization whose normalized
    /// spellings are equal: a letter and its compatibility form under an
    /// NFKC normalizer, for instance. `tokenizers` matches those tokens with
    /// an automaton of their normalized spellings built from a hash map it
    /// iterates in a per-process order, and between equal spellings the
    /// first wins, so the id such a text encodes to changes from one
    /// process to the next. Here the member spelled as the normalized form
    /// itself (the letter) keeps the normalized match, which every text
    /// whose normalized form holds the spelling then encodes to; the lowest
    /// id keeps it when no member spells the form. Each other member (a
    /// compatibility form) is re-added matched on the raw text
    /// (`normalized: false`), where its own spelling alone reaches it. The
    /// raw match comes before normalization, so such a spelling in a text is
    /// cut ahead of any longer normalized token that would have spanned it:
    /// the one reading that changes beyond the choice of id, and it is
    /// confined to the compatibility forms, never to the letter plain text
    /// holds. Decoding is untouched: every id keeps its token. Returns how
    /// many tokens were re-added; a vocabulary without such a group is left
    /// as it is.
    fn settle_normalized_added_token_ties<M: Model>(
        tokenizer: &mut TokenizerOf<M>,
    ) -> tokenizers::Result<usize> {
        if tokenizer.get_normalizer().is_none() {
            return Ok(0);
        }
        let added = tokenizer.get_added_vocabulary();
        let tokens = added.get_added_tokens_decoder();
        // The ids of every normalized spelling, `simple_id_to_token` being
        // the spelling the automaton holds: the normalized form where it
        // differs from the content.
        let mut ids_of_spelling: HashMap<String, Vec<u32>> = HashMap::new();
        for (&id, token) in tokens {
            if token.normalized {
                let spelling = added
                    .simple_id_to_token(id)
                    .unwrap_or_else(|| token.content.clone());
                ids_of_spelling.entry(spelling).or_default().push(id);
            }
        }
        let mut demoted: Vec<AddedToken> = Vec::new();
        for (spelling, mut ids) in ids_of_spelling {
            if ids.len() < 2 {
                continue;
            }
            ids.sort_unstable();
            let kept = ids
                .iter()
                .copied()
                .find(|id| {
                    tokens
                        .get(id)
                        .is_some_and(|token| token.content == spelling)
                })
                .unwrap_or(ids[0]);
            demoted.extend(ids.iter().filter(|&&id| id != kept).filter_map(|id| {
                let mut token = tokens.get(id)?.clone();
                token.normalized = false;
                Some(token)
            }));
        }
        if demoted.is_empty() {
            return Ok(0);
        }
        // A token re-added under a content the vocabulary holds keeps its id;
        // the two automatons are rebuilt once, after the whole batch.
        let settled = demoted.len();
        tokenizer.add_tokens(demoted)?;
        info!(
            settled,
            "added tokens with one normalized spelling: the letter keeps the normalized match, the \
             compatibility forms match their own spelling raw"
        );
        Ok(settled)
    }

    /// Bind checkpoint metadata, the active template, and its cached renderer policy.
    fn from_built_tokenizer(
        mut tokenizer: LoadingTokenizer,
        tokenizer_path: &Path,
        chat_template_path: Option<&str>,
    ) -> Result<Self> {
        // The file's `truncation` and `padding` blocks are the defaults the
        // engine's tokenizer keeps for a call that asks to truncate or pad; a
        // plain encode runs with both off (the rule is on `from_file`).
        // Cleared before the encode path is chosen, so the direct encoders
        // decline nothing for a block that no longer applies. `None` passes
        // the stride check `with_truncation` runs on a block.
        tokenizer.with_truncation(None).map_err(|error| {
            Error::msg(format!(
                "Failed to load tokenizer: the truncation block did not clear: {error}"
            ))
        })?;
        tokenizer.with_padding(None);

        // Load tokenizer_config.json once for chat template, add_bos/eos, and special tokens
        let config_result = Self::load_chat_template_and_config(&tokenizer_path.to_string_lossy());
        // The class the configuration names decides the pipeline of a
        // Llama-class checkpoint (the rule is on `llama_class_pipeline`).
        Self::llama_class_pipeline(&mut tokenizer, tokenizer_path.parent(), &config_result);
        // The configuration's special tokens the file lacks join the pipeline
        // before the ties settle and the encode path is chosen (the rule is
        // on `add_config_tokens`).
        Self::add_config_tokens(
            &mut tokenizer,
            &config_result.added_tokens,
            MisplacedToken::IsLeftOut,
        )
        .map_err(|error| {
            Error::msg(format!(
                "Failed to load tokenizer: the configuration's added tokens did not apply: {error}"
            ))
        })?;
        // Two added tokens matched after normalization can share one
        // normalized spelling, and which of them `tokenizers` matches changes
        // from process to process. Settled before the encode path is chosen
        // (the rule is on `settle_normalized_added_token_ties`).
        Self::settle_normalized_added_token_ties(&mut tokenizer).map_err(|error| {
            Error::msg(format!(
                "Failed to load tokenizer: the added tokens with one normalized spelling did not settle: {error}"
            ))
        })?;

        let mut chat_template_str = config_result.chat_template;
        let mut tool_use_template = config_result.tool_use_chat_template;
        let response_template = config_result.response_template;
        let add_bos_token = config_result.add_bos_token;
        let add_eos_token = config_result.add_eos_token;

        // Special tokens: the config's (a null is none), else a guess among the added special tokens
        let special_tokens = Self::extract_special_tokens(&tokenizer, &config_result.config_tokens);

        if let Some(template_path) = chat_template_path {
            chat_template_str = load_chat_template_from_file(template_path)?;
            // A template file stands alone: transformers' `chat_template.jinja`
            // replaces the configuration's templates, named ones included.
            tool_use_template = None;
        }

        // The processor's legacy template file beside the tokenizer, for the
        // requests without tools (the rule is on `processor_chat_template`).
        let processor_template =
            processor_chat_template(tokenizer_path.parent(), chat_template_path);

        // The configuration's special tokens on request (the rule is on
        // `from_file`): an explicit `add_bos_token` / `add_eos_token` of
        // true replaces the file's post-processor with the template the
        // `transformers` Llama-style fast classes install at load
        // (`update_post_processor`); nothing changes unless one is true.
        let needs_eos = add_eos_token == Some(true);
        let needs_bos = match add_bos_token {
            Some(true) => true,
            Some(false) => false,
            // Not set: preserve existing behavior from tokenizer.json
            None => needs_eos && Self::tokenizer_adds_special_tokens(&tokenizer),
        };

        if needs_bos || needs_eos {
            if let Some(post_processor) =
                Self::build_post_processor(needs_bos, needs_eos, &special_tokens, &tokenizer)
            {
                debug!(needs_bos, needs_eos, "Configured post_processor");
                tokenizer.with_post_processor(Some(post_processor));
            }
        }

        // Load merged EOS token IDs from config.json + generation_config.json,
        // plus the tokenizer's own eos_token (structured-output grammars end on it).
        let eos_token_ids = with_tokenizer_eos(
            tokenizer_path
                .parent()
                .map(load_eos_token_ids)
                .unwrap_or_default(),
            special_tokens
                .eos_token
                .as_deref()
                .and_then(|token| tokenizer.token_to_id(token)),
        );

        // Detect a custom Python-encoder model from config.json::architectures.
        let renderer = tokenizer_path
            .parent()
            .map(|dir| detect_renderer_from_config(dir, chat_template_str.is_some()))
            .unwrap_or(Renderer::Jinja);

        if matches!(renderer, Renderer::Inkling2) {
            let added = tokenizer.get_added_tokens_decoder();
            for &(token, id) in inkling2::SPECIAL_TOKENS {
                if tokenizer.token_to_id(token) != Some(id)
                    || !added.get(&id).is_some_and(|token| token.special)
                {
                    anyhow::bail!("Inkling2 requires checkpoint special token {token} at ID {id}");
                }
            }
        }

        let mut encoders = DirectEncoders::choose(&tokenizer)?;
        let model_max_id = tokenizer.get_model().read().and_then(|read| read.max_id);
        let listing = tokenizer
            .get_model()
            .read()
            .and_then(|read| read.tokens.clone());
        // Asked while the read's merges are at hand: the read goes with the
        // file's model.
        let walk = encoders.walks_merges(tokenizer.get_model().read());
        // The ids by their text where the section read listed the vocabulary
        // and built no model (`word_cache`). A path other than the
        // sentencepiece one runs the model: it is built here, of the listing
        // and the read's merges.
        let mut unbuilt = tokenizer
            .get_model()
            .read()
            .and_then(|read| read.index.clone());
        let mut walked = None;
        let sentencepiece = encoders
            .native
            .as_ref()
            .is_some_and(NativeEncoder::is_sentencepiece);
        if unbuilt.is_some() && !sentencepiece {
            let model = tokenizer.get_model();
            let built = match (
                model.wrapper(),
                listing.as_deref(),
                model
                    .read()
                    .map(|read| read.pairs.get())
                    .as_deref()
                    .and_then(Option::as_deref),
            ) {
                (ModelWrapper::BPE(settings), Some(listing), Some(pairs)) => bpe_of(
                    settings,
                    listing,
                    pairs.iter().map(|&[a, b, _]| [a, b]),
                    HuggingFaceTokenizer::BPE_WORDS_CACHED_PER_THREAD,
                ),
                _ => None,
            };
            let built = built.ok_or_else(|| anyhow::anyhow!("the model does not build"))?;
            // The seed's walk reads the merges after the read is gone.
            walked = walk
                .then(|| model.read().and_then(|read| read.pairs.take()))
                .flatten();
            tokenizer.with_model(LateBoundModel::from(ModelWrapper::BPE(built)));
            unbuilt = None;
        }
        let has_byte_fallback = tokenizer.get_decoder().is_some_and(has_byte_fallback);
        let model_tokens = listing.as_deref().map_or_else(
            || tokenizer.get_model().get_vocab_size(),
            |listing| listing.len() as usize,
        );
        let byte_fallback_values = byte_fallback_values(
            &tokenizer,
            has_byte_fallback,
            model_tokens + tokenizer.get_added_vocabulary().len(),
        );
        let byte_token_marked_special = marks_byte_token_special(&tokenizer, &byte_fallback_values);
        let end_reads_through_stages = has_byte_fallback
            && tokenizer
                .get_decoder()
                .is_some_and(end_reads_through_stages);
        // The bound rides on the file's model into the built tokenizer: no
        // copy of the model (see `word_cache`).
        tokenizer.get_model().bound(encoders.bpe_words_cached());
        if walk && walked.is_none() {
            walked = tokenizer
                .get_model()
                .read()
                .and_then(|read| read.pairs.take());
        }
        let tokenizer = HfTokenizer::from(tokenizer);
        encoders.seed_native(tokenizer.get_model(), listing.as_deref(), walked);
        let glm = tokenizer_path.parent().and_then(glm::Checkpoint::load);
        let renderer = glm
            .as_ref()
            .and_then(|checkpoint| checkpoint.renderer(chat_template_str.as_deref()))
            .map(Renderer::Glm53)
            .unwrap_or(renderer);
        let mut chat_template = ChatTemplateState::from_checkpoint(
            ConfigChatTemplates {
                default: chat_template_str,
                tool_use: tool_use_template,
            },
            processor_template,
        )?;
        let media_handling = glm.as_ref().map_or_else(Default::default, |checkpoint| {
            checkpoint.media_handling(&chat_template, &special_tokens)
        });
        let deepseek_v31 = tokenizer_path
            .parent()
            .and_then(deepseek_v31::Checkpoint::load);
        let tools_block =
            deepseek_v31.is_some() && deepseek_v31::Checkpoint::renders_tools_block(&chat_template);
        let byte_level =
            ByteLevelTable::build_with_max_id(&tokenizer, model_max_id, listing.as_deref());
        let pieces = PieceTable::build_with_max_id(&tokenizer, model_max_id, listing.as_deref())
            .map(|t| t.with_bytes(&byte_fallback_values));
        let token_texts =
            TokenTextTable::build_with_max_id(&tokenizer, model_max_id, listing.as_deref());
        log_decode_path(
            &tokenizer,
            byte_level.is_some(),
            pieces.is_some(),
            token_texts.is_some(),
        );
        // On the sentencepiece path with a piece table, a model that was not
        // built is never built: the listing and its index answer in its
        // place. Anywhere else a decode runs the model, and it is built here.
        let mut tokenizer = tokenizer;
        let mut vocabulary = None;
        if let (Some(listing), Some(index)) = (&listing, unbuilt) {
            if pieces.is_some() && !tokenizer.get_decoder().is_some_and(has_byte_level) {
                let shadow = tokenizer
                    .get_added_vocabulary()
                    .get_vocab()
                    .iter()
                    .filter(|(text, &id)| index.get(&**listing, text.as_bytes()) != Some(id))
                    .map(|(text, &id)| (text.clone(), id))
                    .collect();
                vocabulary = Some(Vocabulary {
                    listing: Arc::clone(listing),
                    index,
                    shadow,
                });
            } else {
                let merges = encoders
                    .native
                    .as_ref()
                    .and_then(NativeEncoder::sentencepiece_pairs_by_rank)
                    .unwrap_or_default();
                let built = match tokenizer.get_model() {
                    ModelWrapper::BPE(settings) => bpe_of(settings, listing, merges.into_iter(), 0),
                    _ => None,
                };
                tokenizer
                    .with_model(built.ok_or_else(|| anyhow::anyhow!("the model does not build"))?);
            }
        }
        let core = Arc::new(EncoderCore::new(
            tokenizer,
            encoders.native,
            encoders.wordpiece,
            encoders.unigram,
            vocabulary,
            model_max_id,
        ));
        let structural_controls = tokenizer_path
            .parent()
            .is_some_and(|dir| dir.join("tekken.json").is_file());
        let mut kept = None;
        let special_tokens_marked = if structural_controls {
            if let Some(controls) = core.added() {
                chat_template.mark_controls(controls)?;
            }
            Some(marks::marked_special_tokens(&special_tokens))
        } else {
            // A template that builds its control spellings says so itself
            // (see `ChatTemplateState::mark_built_controls`).
            chat_template
                .mark_built_controls(
                    &|text: &str| core.is_added(text),
                    || core.added_entries(),
                    || core.added(),
                    &|| !core.matches_after_normalization(),
                    &special_tokens,
                )
                .map(|written| {
                    kept = core.kept(&written);
                    marks::marked_special_tokens(&special_tokens)
                })
        };
        if let Some(native) = &core.native {
            native.rehearse(Some(core.tokenizer.get_model()));
        }
        let sequence_stream = sequence_stream_for(byte_level.as_ref(), token_texts.as_ref());
        Ok(HuggingFaceTokenizer {
            byte_level,
            pieces,
            token_texts,
            sequence_stream,
            #[cfg(feature = "tokenizers-v1")]
            v1: encoders.v1,
            core,
            special_tokens,
            chat_template,
            glm,
            media_handling,
            deepseek_v31,
            tools_block,
            response_template,
            eos_token_ids,
            profile: renderer.profile(),
            renderer,
            has_byte_fallback,
            byte_fallback_values,
            end_reads_through_stages,
            byte_token_marked_special,
            structural_controls,
            special_tokens_marked,
            kept,
        })
    }

    /// The text of a window of the stream (a handful of ids): a walk of the
    /// piece table or the token-text table when the vocabulary has one, else
    /// the `tokenizers` decode.
    fn window_decode(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String> {
        #[cfg(test)]
        count_rendered(ids.len());
        if let Some(table) = &self.pieces {
            return Ok(table.render(ids, skip_special_tokens));
        }
        if let Some(table) = self.token_texts() {
            return Ok(table.render(ids, skip_special_tokens));
        }
        self.decode(ids, skip_special_tokens)
    }

    /// [`Self::window_decode`] appended to `out`, the tables writing into its
    /// capacity (`run` holds a byte run of the piece table until it closes);
    /// nothing is appended when the decode fails.
    fn window_decode_into(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
        out: &mut String,
        run: &mut Vec<u8>,
    ) -> Result<()> {
        #[cfg(test)]
        count_rendered(ids.len());
        if let Some(table) = &self.pieces {
            table.render_into(ids, skip_special_tokens, out, run);
        } else if let Some(table) = self.token_texts() {
            table.render_into(ids, skip_special_tokens, out);
        } else {
            out.push_str(&self.decode(ids, skip_special_tokens)?);
        }
        Ok(())
    }

    /// Whether `id` adds nothing to a window's text wherever it stands in
    /// it: a special token the stream skips, or an id the vocabulary has no
    /// token for. Every window render drops both before a piece is read (the
    /// tables by their own mark, the `tokenizers` decode by the added
    /// vocabulary and by its lookup of the id). A byte-level vocabulary
    /// answers no: its streams do not step through a window.
    // Inlined by request: with its second caller (the lost-run check) the
    // compiler stopped inlining it into the window step, a call of 12
    // instructions for every skipped special token of a run. The vocabulary
    // no table reads answers out of line for the same reason: with that
    // answer in this body the table arms lost their inline form again.
    #[inline]
    fn skipped_in_window(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        #[cfg(test)]
        count_skip_test();
        if let Some(table) = &self.pieces {
            return table.skips(id, skip_special_tokens);
        }
        if let Some(table) = self.token_texts() {
            return table.skips(id, skip_special_tokens);
        }
        self.skipped_without_table(id, skip_special_tokens)
    }

    /// [`Self::skipped_in_window`] of a vocabulary no table reads. One read
    /// of the added vocabulary answers for an id it holds (skipped where the
    /// stream skips special tokens and its decode spelling is special); only
    /// an id it does not hold asks whether the model has a token for it.
    #[cold]
    #[inline(never)]
    fn skipped_without_table(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        if self.byte_level.is_some() {
            return false;
        }
        let added = self.core.tokenizer.get_added_vocabulary();
        match added.get_added_tokens_decoder().get(&id) {
            Some(_) => skip_special_tokens && self.added_spelling_is_special(id),
            None => self.model_has_no_token(id),
        }
    }

    /// Whether a window's text ends in a replacement character whenever `id`
    /// is its last id: a token whose own text ends in one, by the table the
    /// window renders from. A vocabulary without a table answers no (its
    /// decoder chain decides what a token's text becomes), and so does a
    /// byte token (what its run renders depends on the run).
    fn ends_window_in_replacement(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        if let Some(table) = &self.pieces {
            return table.ends_in_replacement(id, skip_special_tokens);
        }
        if let Some(table) = self.token_texts() {
            return table.ends_in_replacement(id, skip_special_tokens);
        }
        false
    }

    /// The window's end through a decoder chain that contains ByteLevel: the
    /// same chain as `decode`, except that its incomplete final bytes are
    /// removed before their lossy conversion. Other decoder kinds use the
    /// regular window decode.
    fn finish_window_decode(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> Result<String> {
        let Some(decoder) = self
            .core
            .tokenizer
            .get_decoder()
            .filter(|decoder| has_byte_level(decoder))
        else {
            return self.window_decode(ids, skip_special_tokens);
        };
        let added = self.core.tokenizer.get_added_vocabulary();
        let tokens: Vec<String> = ids
            .iter()
            .filter_map(|&id| self.core.pipeline().id_to_token(id))
            .filter(|token| !skip_special_tokens || !added.is_special_token(token))
            .collect();
        finish_byte_level_chain(decoder, tokens)
            .map(|tokens| tokens.concat())
            .map_err(|error| Error::msg(format!("Decoding failed: {error}")))
    }

    /// The packed byte-fallback piece table (see `byte_fallback`); `None` when
    /// the decoder chain is not the one `PieceTable` serves.
    pub(crate) fn byte_fallback_pieces(&self) -> Option<&Arc<PieceTable>> {
        self.pieces.as_ref()
    }

    /// The token-text table (see `token_text`); `None` for a decoder it does
    /// not read.
    fn token_texts(&self) -> Option<&Arc<TokenTextTable>> {
        self.token_texts.as_ref()
    }

    /// The byte table (see [`byte_fallback_values`]), for tests.
    #[cfg(test)]
    pub(crate) fn byte_table(&self) -> &[Option<u8>] {
        &self.byte_fallback_values
    }

    /// The byte a ByteFallback byte token (`<0xHH>`) stands for.
    fn byte_fallback_value(&self, token_id: TokenIdType) -> Option<u8> {
        usize::try_from(token_id)
            .ok()
            .and_then(|index| self.byte_fallback_values.get(index).copied().flatten())
    }

    /// The end of a stream (`Decoder::finish_decode`); `unseeded` for one
    /// whose window has held every id since it began (see
    /// `Decoder::finish_unseeded_decode`), where a trailing run may be read
    /// through the decoder's stages ahead of ByteFallback
    /// ([`Self::cut_tail_through_stages`]).
    fn finish_stream(
        &self,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        unseeded: bool,
        skip_special_tokens: bool,
    ) -> Result<DecodeStep> {
        if !self.has_byte_fallback && ids.len() <= *prefix_index {
            // Nothing held past the emitted text: a window without byte runs
            // holds only while its decode ends in an incomplete character.
            ids.clear();
            prefix.clear();
            *prefix_index = 0;
            return Ok(DecodeStep::default());
        }
        if prefix.is_empty() && ids.len() == *prefix_index {
            // A seeded sequence that generated nothing: the seed is prompt text.
            ids.clear();
            *prefix_index = 0;
            return Ok(DecodeStep::default());
        }
        if self.has_byte_fallback {
            // The byte tokens of a character the end cut short come off the
            // window: the end releases the text before them and nothing for
            // the character, as every stream end drops an incomplete
            // trailing character (see `IncrementalDecoder::finish_into`);
            // the window's decode would render the whole byte run around
            // them as replacement characters, rewriting text already sent.
            let held = (*prefix_index).min(ids.len());
            let through_stages = (unseeded && self.end_reads_through_stages)
                .then(|| {
                    self.cut_tail_through_stages(&ids[held..], &ids[..held], skip_special_tokens)
                })
                .flatten();
            let cut =
                through_stages.unwrap_or_else(|| self.cut_tail(&ids[held..], skip_special_tokens));
            ids.truncate(ids.len() - cut);
        }
        let decoded = self.finish_window_decode(ids, skip_special_tokens)?;
        let (pending, prefix_mismatch) = match decoded.strip_prefix(prefix.as_str()) {
            Some(pending) => (pending.to_string(), false),
            None => {
                let run_start =
                    self.streamed_run_start(ids, *prefix_index, skip_special_tokens, prefix)?;
                let (pending, byte_run) = remainder_after_rewrite(&decoded, prefix, run_start);
                debug!(
                    emitted = prefix.len(),
                    decoded = decoded.len(),
                    byte_run,
                    "end-of-input decode no longer starts with the emitted text; streaming the remainder"
                );
                note_prefix_mismatch(byte_run);
                (pending, true)
            }
        };
        ids.clear();
        prefix.clear();
        *prefix_index = 0;
        Ok(DecodeStep {
            text: (!pending.is_empty()).then_some(pending),
            prefix_mismatch,
        })
    }

    /// The byte `ByteFallback` reads in each of `ids`, through the decoder's
    /// own stages ahead of it (on a chain where
    /// [`end_reads_through_stages`] holds: `Replace` and `Strip` stages, which
    /// map each token to one): `None` for a special token the decode skips,
    /// else the byte of what those stages make of the id's decode spelling,
    /// if any. `None` in all where an id has no token or a stage fails.
    #[cold]
    #[inline(never)]
    fn bytes_through_stages(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> Option<Vec<Option<Option<u8>>>> {
        let Some(DecoderWrapper::Sequence(sequence)) = self.core.tokenizer.get_decoder() else {
            return None;
        };
        let decoders = sequence.get_decoders();
        let at = decoders
            .iter()
            .position(|decoder| matches!(decoder, DecoderWrapper::ByteFallback(_)))?;
        let mut kept = Vec::new();
        let mut spellings = Vec::new();
        for (index, &id) in ids.iter().enumerate() {
            if skip_special_tokens && self.spelled_special(id) {
                continue;
            }
            kept.push(index);
            spellings.push(self.core.pipeline().id_to_token(id)?);
        }
        for stage in &decoders[..at] {
            spellings = stage.decode_chain(spellings).ok()?;
        }
        let mut bytes = vec![None; ids.len()];
        for (index, spelling) in kept.into_iter().zip(&spellings) {
            bytes[index] = Some(byte_token(spelling));
        }
        Some(bytes)
    }

    /// How many ids at the end of `held` (the window's ids past the emitted
    /// text, `emitted` the ids before them) are a character the end cut
    /// short, by the bytes `ByteFallback` reads through the stages ahead of
    /// it ([`Self::bytes_through_stages`]) rather than by the table, which
    /// reads each id's content. `None`, and the table reads, where an id in
    /// `held` has no token (the decode joins bytes across it), or where the
    /// trailing run reaches the start of `held` and may go on before it (the
    /// last emitted id is a byte, a skipped special token or an id with no
    /// token, or nothing was emitted).
    fn cut_tail_through_stages(
        &self,
        held: &[TokenIdType],
        emitted: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> Option<usize> {
        let view = self.bytes_through_stages(held, skip_special_tokens)?;
        let start = view
            .iter()
            .rposition(|entry| matches!(entry, Some(None)))
            .map_or(0, |index| index + 1);
        if start == 0 {
            let &before = emitted.last()?;
            let before_is_text = self
                .bytes_through_stages(&[before], skip_special_tokens)
                .is_some_and(|view| matches!(view[0], Some(None)));
            if !before_is_text {
                return None;
            }
        }
        let run: Vec<(usize, u8)> = (start..view.len())
            .filter_map(|index| Some((index, view[index]??)))
            .collect();
        let bytes: Vec<u8> = run.iter().map(|&(_, byte)| byte).collect();
        let cut_bytes = bytes.len() - cut_start(&bytes);
        if cut_bytes == 0 {
            return Some(0);
        }
        Some(held.len() - run[run.len() - cut_bytes].0)
    }

    /// How many ids at the end of `held` (the window's ids past the emitted
    /// text) are a character the stream's end cut short: the byte tokens of
    /// a trailing sequence that is the valid start of a character and nothing
    /// more (`cut_start`), with a skipped special token among or after them,
    /// which renders nothing (a skipped special byte token is no byte of the
    /// sequence). Zero when the held run ends on a complete
    /// character or on an invalid sequence, which the full decode's
    /// replacement characters stand for.
    fn cut_tail(&self, held: &[TokenIdType], skip_special_tokens: bool) -> usize {
        let run_start = held
            .iter()
            .rposition(|&id| !self.byte_fallback_piece(id, skip_special_tokens))
            .map_or(0, |index| index + 1);
        let run = &held[run_start..];
        // The bytes the decode reads: a skipped special token is none, a
        // special byte token among them too. Special as the render calls it,
        // by the token's decode spelling: a normalized special `<0xBD>` that
        // decodes as `<0xbd>` is a byte the render reads.
        let byte = |id| {
            if skip_special_tokens && self.spelled_special(id) {
                None
            } else {
                self.byte_fallback_value(id)
            }
        };
        let bytes: Vec<u8> = run.iter().filter_map(|&id| byte(id)).collect();
        let mut cut_bytes = bytes.len() - cut_start(&bytes);
        let mut cut = 0;
        for &id in run.iter().rev() {
            if cut_bytes == 0 {
                break;
            }
            if byte(id).is_some() {
                cut_bytes -= 1;
            }
            cut += 1;
        }
        cut
    }

    /// Whether the window is a lost byte run: every id a byte token rendered
    /// as its own replacement character (a valid run renders fewer characters
    /// than it has ids, a literal U+FFFD is three ids for one), nothing
    /// pending. The cheap conditions come first: on a valid run this is one
    /// `ends_with`. The characters are compared as bytes: behind the length
    /// test the prefix is whole groups of three.
    fn tainted_run(&self, ids: &[TokenIdType], prefix: &str, prefix_index: usize) -> bool {
        // U+FFFD as its three bytes.
        const REPLACEMENT: [u8; 3] = [0xEF, 0xBF, 0xBD];
        let (groups, _) = prefix.as_bytes().as_chunks::<3>();
        prefix.ends_with('\u{FFFD}')
            && prefix_index == ids.len()
            && prefix_index > 0
            && prefix.len() == prefix_index * REPLACEMENT.len()
            && groups.iter().all(|group| *group == REPLACEMENT)
            && self.byte_fallback_value(ids[prefix_index - 1]).is_some()
    }

    /// Whether an id is a byte token (`<0xHH>`, read from the id-indexed
    /// table) or, when special tokens are skipped, a special token: the ids a
    /// byte run's window holds besides its text.
    fn byte_fallback_piece(&self, token_id: TokenIdType, skip_special_tokens: bool) -> bool {
        self.byte_fallback_value(token_id).is_some()
            || (skip_special_tokens && self.spelled_special(token_id))
    }

    /// Whether `id` is a special token as every decode calls one, by its
    /// decode spelling: the piece table's kind where it reads the
    /// vocabulary, else the added vocabulary's special set asked of the
    /// spelling. Never the file's raw flag: a normalized special token whose
    /// normalized spelling is ordinary text, or an ordinary byte token, is
    /// kept by the decode.
    /// On every chain, one with a stage ahead of `ByteFallback` too: a
    /// special token is dropped before the decoder chain runs.
    fn spelled_special(&self, id: TokenIdType) -> bool {
        if let Some(table) = &self.pieces {
            return table.is_special(id);
        }
        self.core
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .contains_key(&id)
            && self.added_spelling_is_special(id)
    }

    /// Whether the decode spelling of `id`, an added token, is special.
    #[cold]
    #[inline(never)]
    fn added_spelling_is_special(&self, id: TokenIdType) -> bool {
        let added = self.core.tokenizer.get_added_vocabulary();
        added
            .simple_id_to_token(id)
            .is_some_and(|spelling| added.is_special_token(&spelling))
    }

    /// Whether the model has no token for `id`, an id the added vocabulary
    /// does not hold: every decode drops such an id. Asked where no table
    /// reads the vocabulary, so the load built the model (a listing stands
    /// in for one only beside a piece table). The model's lookup makes the
    /// token's text, so a token's id asks it once a tokenizer: without a gap
    /// every id under [`Self::dense_end`] has a token and none from it on,
    /// and elsewhere a set remembers the ids the model answered for
    /// ([`Self::model_ids`]). An id the set does not reach and an id without
    /// a token ask the model every time; for an id without a token the
    /// lookup makes no text.
    fn model_has_no_token(&self, id: TokenIdType) -> bool {
        debug_assert!(self.core.vocabulary.is_none(), "no table, yet no model");
        if let Some(end) = self.dense_end() {
            return id >= end;
        }
        let slot = usize::try_from(id).ok().and_then(|id| {
            let word = self.model_ids().get(id / 64)?;
            Some((word, id % 64))
        });
        if slot.is_some_and(|(word, bit)| (word.load(Ordering::Relaxed) >> bit) & 1 == 1) {
            return false;
        }
        #[cfg(test)]
        count_model_lookup();
        let has_token = self.core.tokenizer.get_model().id_to_token(id).is_some();
        if let (true, Some((word, bit))) = (has_token, slot) {
            word.fetch_or(1 << bit, Ordering::Relaxed);
        }
        !has_token
    }

    /// The ids the model answered for with a token, a bit an id, filled as
    /// streams meet them: nothing walks the vocabulary. Zeroed on first use,
    /// up to the model's largest id where the load read it, else up to the
    /// count of the model's tokens and the added tokens, which ids without a
    /// gap stay under. Empty where the largest id is more than 64 times the
    /// count of tokens: a set over little but gaps, whose ids ask the model
    /// every time instead.
    fn model_ids(&self) -> &[AtomicU64] {
        self.core.model_ids.get_or_init(|| {
            let tokenizer = &self.core.tokenizer;
            let tokens = tokenizer.get_model().get_vocab_size();
            let ids = match self.core.model_max_id {
                Some(largest) => usize::try_from(largest)
                    .ok()
                    .filter(|largest| largest / 64 <= tokens)
                    .map_or(0, |largest| largest + 1),
                None => {
                    let added = tokenizer.get_added_vocabulary();
                    tokens + added.get_added_tokens_decoder().len()
                }
            };
            (0..ids.div_ceil(64)).map(|_| AtomicU64::new(0)).collect()
        })
    }

    /// One past the largest id where every id up to the largest has a token,
    /// `None` where the ids have a gap; read on first use. Counted, not
    /// walked: the model's tokens and the added tokens it does not hold fill
    /// the ids up to the largest exactly when no id is left out. Two texts
    /// on one id can only hide a gap, and an id in a hidden gap answers as a
    /// token: the step then takes it through the window, as every decode
    /// allows. `None` too where the load read no largest id (a tokenizer
    /// built elsewhere): only a copy of the whole vocabulary would tell it,
    /// and [`Self::model_ids`] answers for such a tokenizer without one.
    fn dense_end(&self) -> Option<TokenIdType> {
        *self.core.dense_end.get_or_init(|| {
            self.core.model_max_id?;
            let end = self.max_token_id()?.checked_add(1)?;
            let tokenizer = &self.core.tokenizer;
            let model = tokenizer.get_model();
            let outside = tokenizer
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .keys()
                .filter(|&&id| model.id_to_token(id).is_none())
                .count();
            (usize::try_from(end).ok()? == model.get_vocab_size() + outside).then_some(end)
        })
    }

    /// The text of `id` as the file spells it: an added token's content
    /// (the pipeline's own lookup answers a normalized added token in the
    /// normalizer's spelling, which `token_to_id` does not map back), else
    /// the model's piece.
    fn token_text(&self, id: TokenIdType) -> Option<String> {
        self.core
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .get(&id)
            .map(|token| token.content.clone())
            .or_else(|| match &self.core.vocabulary {
                None => self.core.tokenizer.get_model().id_to_token(id),
                Some(vocabulary) => vocabulary.listing.get(id).map(str::to_owned),
            })
    }

    /// Encodes a Llama-class checkpoint as its reference class does.
    ///
    /// `transformers` builds the tokenizer of a checkpoint whose
    /// `tokenizer_config.json` names `LlamaTokenizer` (or the `Fast`
    /// spelling) from the file's vocabulary and merges with a pipeline of
    /// its own: no normalizer, and a `Metaspace` pre-tokenizer whose prepend
    /// scheme the configuration selects (`add_prefix_space: false`: the word
    /// marker is prepended nowhere; `legacy: true`: before every split;
    /// otherwise at the start of the text only). The serving engines load
    /// their tokenizer through that class, so those are the ids a prompt
    /// gets. A `tokenizer.json` converted the legacy way keeps instead a
    /// `Prepend` normalizer, which puts the word marker before every split
    /// (after every special token too) and into the pattern of every added
    /// token matched after normalization, so that a marker such as
    /// `</think>` is found only behind a space, and takes the space with it.
    /// For a file of that legacy shape the loader installs the class's
    /// pipeline (no normalizer, the `Metaspace` pre-tokenizer, and the
    /// class's decoder, which strips the one leading space of the decoded
    /// text only where the marker is prepended) over the file's vocabulary,
    /// added tokens and post-processor; any other file stays as it is.
    ///
    /// The class is read from `tokenizer_config.json`, as the reference reads
    /// it, before any `config.json`: a checkpoint shipped as the tokenizer's
    /// files alone, with no `config.json` or none that says a `model_type`,
    /// is the class's, and so is one whose `config.json` names a model type
    /// the reference leaves to the named class (`llama`, `minicpm`, `zamba2`,
    /// and every type it has no tokenizer class of its own for). A
    /// `config.json` that names a model type the reference reads as its file
    /// ([`REFERENCE_READS_AS_FILE`]: `phi3`, `llava`, `mistral`, ...) keeps
    /// the file.
    fn llama_class_pipeline(
        tokenizer: &mut LoadingTokenizer,
        dir: Option<&Path>,
        config: &TokenizerConfigResult,
    ) {
        if !matches!(
            config.tokenizer_class.as_deref(),
            Some("LlamaTokenizer" | "LlamaTokenizerFast")
        ) {
            return;
        }
        if dir
            .and_then(model_type_from_config)
            .is_some_and(|model_type| reference_reads_as_file(&model_type))
        {
            return;
        }
        if tokenizer.get_pre_tokenizer().is_some()
            || !is_legacy_prepend_normalizer(tokenizer.get_normalizer())
        {
            return;
        }
        let add_prefix_space = config.add_prefix_space.unwrap_or(true);
        let scheme = match (add_prefix_space, config.legacy.unwrap_or(false)) {
            (false, _) => PrependScheme::Never,
            (true, true) => PrependScheme::Always,
            (true, false) => PrependScheme::First,
        };
        let class = config.tokenizer_class.as_deref().unwrap_or_default();
        // The class's decoder: the word marker as a space, the byte pieces,
        // the pieces fused, and the one leading space of the whole text off
        // only where the pre-tokenizer prepended the marker. A legacy file's
        // chain always ends in that `Strip`, which with `add_prefix_space:
        // false` would take the space a text starts with.
        let marker = match Replace::new("\u{2581}", " ") {
            Ok(marker) => marker,
            Err(error) => {
                warn!(class, %error, "the file's pipeline stays: the class's decoder did not build");
                return;
            }
        };
        let mut decoder: Vec<DecoderWrapper> = vec![
            marker.into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
        ];
        if add_prefix_space {
            decoder.push(Strip::new(' ', 1, 0).into());
        }
        // A failure here leaves the checkpoint on the legacy file pipeline,
        // which this function exists to replace: said at `warn!`.
        if let Err(error) = tokenizer.with_normalizer(None::<NormalizerWrapper>) {
            warn!(class, %error, "the file's pipeline stays: the added vocabulary did not refresh without the normalizer");
            return;
        }
        tokenizer.with_pre_tokenizer(Some(Metaspace::new('\u{2581}', scheme, false)));
        tokenizer.with_decoder(Some(DecoderSequence::new(decoder)));
        debug!(
            ?scheme,
            add_prefix_space,
            "Llama-class pipeline: no normalizer, a Metaspace pre-tokenizer, the class's decoder"
        );
    }

    /// Check if the tokenizer's post_processor adds special tokens (e.g., BOS)
    fn tokenizer_adds_special_tokens<M: Model>(tokenizer: &TokenizerOf<M>) -> bool {
        tokenizer
            .encode("", true)
            .map(|enc| !enc.get_ids().is_empty())
            .unwrap_or(false)
    }

    /// Build a TemplateProcessing post_processor (matches Python transformers' update_post_processor)
    /// Template format: "{bos}:0 $A:0 {eos}:0" with optional BOS/EOS based on config
    fn build_post_processor<M: Model>(
        add_bos_token: bool,
        add_eos_token: bool,
        special_tokens: &SpecialTokens,
        tokenizer: &TokenizerOf<M>,
    ) -> Option<TemplateProcessing> {
        // Build template string exactly like Python:
        // single = f"{(bos + ':0 ') if add_bos_token else ''}$A:0{(' ' + eos + ':0') if add_eos_token else ''}"
        let mut template = String::with_capacity(32);
        let mut tokens = Vec::with_capacity(2);

        if add_bos_token {
            let bos = special_tokens.bos_token.as_ref()?;
            let bos_id = tokenizer.token_to_id(bos)?;
            template.push_str(bos);
            template.push_str(":0 ");
            tokens.push((bos.clone(), bos_id));
        }

        template.push_str("$A:0");

        if add_eos_token {
            let eos = special_tokens.eos_token.as_ref()?;
            let eos_id = tokenizer.token_to_id(eos)?;
            template.push(' ');
            template.push_str(eos);
            template.push_str(":0");
            tokens.push((eos.clone(), eos_id));
        }

        TemplateProcessing::builder()
            .try_single(template.as_str())
            .ok()?
            .special_tokens(tokens)
            .build()
            .ok()
    }

    /// Words the `tokenizers` BPE model keeps in its per-thread cache when
    /// every encode runs in `tokenizers`. The crate's default is 10,000 for
    /// every thread that ever encodes, and the gateway encodes on each of its
    /// runtime and blocking threads, so the caches of one model grew with the
    /// thread count (a few MB per thread) instead of settling. The cache
    /// fills first-come and never evicts, so a thread keeps the first
    /// thousand distinct words it sees, which in practice catches the
    /// frequent ones.
    pub(crate) const BPE_WORDS_CACHED_PER_THREAD: usize = 1024;

    /// Sizes the per-thread word cache of a built tokenizer's BPE model to
    /// `words` ([`DirectEncoders::bpe_words_cached`]); other model kinds have
    /// none. A built tokenizer hands out its model by shared reference only,
    /// so this installs a copy of the model with the bound: the price of a
    /// tokenizer handed over built ([`Self::from_tokenizer`]). The loaders
    /// read a file into a [`LoadingTokenizer`] and bound its model in place
    /// instead (see `word_cache`).
    fn bound_bpe_cache(tokenizer: &mut HfTokenizer, words: usize) {
        let bounded = match tokenizer.get_model() {
            ModelWrapper::BPE(bpe) => {
                let mut bpe = bpe.clone();
                bpe.resize_cache(words);
                Some(bpe)
            }
            _ => None,
        };
        if let Some(bpe) = bounded {
            tokenizer.with_model(ModelWrapper::BPE(bpe));
        }
    }

    /// Create from an existing HuggingFace tokenizer.
    ///
    /// # Panics
    ///
    /// Panics if the tokenizer's precompiled character map cannot be read or
    /// holds a corrupt entry on a single-byte ASCII (including `\r`) or
    /// `"\r\n"` lookup (one `tokenizers` itself would panic on at the first
    /// text holding it). Use a fallible loader such as [`Self::from_file`] or
    /// [`crate::create_tokenizer_from_file`] to receive this as an error
    /// instead.
    pub fn from_tokenizer(mut tokenizer: HfTokenizer) -> Self {
        #[expect(
            clippy::panic,
            reason = "infallible constructor matches the library's load-time panic on a corrupt precompiled character map"
        )]
        let mut encoders = DirectEncoders::choose(&tokenizer).unwrap_or_else(|err| panic!("{err}"));
        Self::bound_bpe_cache(&mut tokenizer, encoders.bpe_words_cached());
        encoders.seed_native(tokenizer.get_model(), None, None);
        let special_tokens = Self::extract_special_tokens(&tokenizer, &ConfigTokens::default());
        let has_byte_fallback = tokenizer.get_decoder().is_some_and(has_byte_fallback);
        let byte_fallback_values = byte_fallback_values(
            &tokenizer,
            has_byte_fallback,
            tokenizer.get_vocab_size(false) + tokenizer.get_added_vocabulary().len(),
        );
        let byte_token_marked_special = marks_byte_token_special(&tokenizer, &byte_fallback_values);
        let end_reads_through_stages = has_byte_fallback
            && tokenizer
                .get_decoder()
                .is_some_and(end_reads_through_stages);
        let byte_level = ByteLevelTable::build(&tokenizer);
        let pieces = PieceTable::build(&tokenizer).map(|t| t.with_bytes(&byte_fallback_values));
        let token_texts = TokenTextTable::build(&tokenizer);
        log_decode_path(
            &tokenizer,
            byte_level.is_some(),
            pieces.is_some(),
            token_texts.is_some(),
        );
        let core = EncoderCore::new(
            tokenizer,
            encoders.native,
            encoders.wordpiece,
            encoders.unigram,
            None,
            None,
        );
        if let Some(native) = &core.native {
            native.rehearse(Some(core.tokenizer.get_model()));
        }
        let sequence_stream = sequence_stream_for(byte_level.as_ref(), token_texts.as_ref());
        HuggingFaceTokenizer {
            byte_level,
            pieces,
            token_texts,
            sequence_stream,
            #[cfg(feature = "tokenizers-v1")]
            v1: encoders.v1,
            core: Arc::new(core),
            special_tokens,
            chat_template: ChatTemplateState::empty(),
            response_template: None,
            eos_token_ids: Vec::new(), // No directory path in from_tokenizer
            renderer: Renderer::Jinja,
            glm: None,
            media_handling: Default::default(),
            deepseek_v31: None,
            tools_block: false,
            profile: None,
            has_byte_fallback,
            byte_fallback_values,
            end_reads_through_stages,
            byte_token_marked_special,
            structural_controls: false,
            special_tokens_marked: None,
            kept: None,
        }
    }

    /// The special tokens: the configuration's where it names them, with a
    /// guess among the file's added special tokens standing in only for a
    /// token the configuration does not mention.
    ///
    /// The rule is `transformers`': a special token is what
    /// `tokenizer_config.json` sets (`"bos_token": "<|begin_of_text|>"`, a
    /// string or the added-token object), an explicit `null` is the
    /// checkpoint saying it has no such token (the attribute stays unset,
    /// whatever the tokenizer class's default; a template's `{{ bos_token }}`
    /// then renders nothing), and only a key the file leaves out falls back
    /// to the class's own default (`<s>` for the Llama classes, none for the
    /// Qwen2 class). The loader has no class table: the guess that stands in
    /// for the default looks the usual spellings up among the added tokens
    /// the file marks special, where a declared special token lives, never in
    /// the plain vocabulary, where a byte-level BPE may hold the text `<s>`
    /// as an ordinary piece.
    fn extract_special_tokens<M: Model>(
        tokenizer: &TokenizerOf<M>,
        config_tokens: &ConfigTokens,
    ) -> SpecialTokens {
        // The added tokens the file marks special (`<|im_start|>` and the
        // like): the only tokens a guess may name.
        let additional_special_tokens: Vec<String> = tokenizer
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_id, token)| token.special)
            .map(|(_id, token)| token.content.clone())
            .collect();

        let find_token = |patterns: &[&str]| -> Option<String> {
            patterns
                .iter()
                .find(|pattern| {
                    additional_special_tokens
                        .iter()
                        .any(|token| token == *pattern)
                })
                .map(|pattern| (*pattern).to_string())
        };

        SpecialTokens {
            bos_token: config_tokens
                .bos_token
                .or_guess(|| find_token(&["<s>", "<|startoftext|>", "<BOS>", "[CLS]"])),
            eos_token: config_tokens
                .eos_token
                .or_guess(|| find_token(&["</s>", "<|endoftext|>", "<EOS>", "[SEP]"])),
            unk_token: config_tokens
                .unk_token
                .or_guess(|| find_token(&["<unk>", "<UNK>", "[UNK]"])),
            sep_token: find_token(&["[SEP]", "<sep>", "<SEP>"]),
            pad_token: config_tokens
                .pad_token
                .or_guess(|| find_token(&["<pad>", "<PAD>", "[PAD]"])),
            cls_token: find_token(&["[CLS]", "<cls>", "<CLS>"]),
            mask_token: find_token(&["[MASK]", "<mask>", "<MASK>"]),
            additional_special_tokens,
        }
    }

    /// Load chat template, special token settings, and token strings from tokenizer_config.json.
    /// Reads the file once and extracts everything needed by the tokenizer constructor.
    fn load_chat_template_and_config(tokenizer_path: &str) -> TokenizerConfigResult {
        (|| {
            let path = Path::new(tokenizer_path);
            let config_path = path.parent()?.join("tokenizer_config.json");

            if !config_path.exists() {
                return None;
            }

            let content = std::fs::read_to_string(&config_path).ok()?;
            let config: serde_json::Value = serde_json::from_str(&content).ok()?;

            // The chat template(s) from the parsed config (avoid re-reading the file)
            let templates = ConfigChatTemplates::read(config.get("chat_template"));
            // Kept raw; parser selection validates it.
            let response_template = config.get("response_template").cloned();

            let add_bos_token = config.get("add_bos_token").and_then(|v| v.as_bool());
            let add_eos_token = config.get("add_eos_token").and_then(|v| v.as_bool());
            let tokenizer_class = config
                .get("tokenizer_class")
                .and_then(|v| v.as_str())
                .map(String::from);
            let legacy = config.get("legacy").and_then(|v| v.as_bool());
            let add_prefix_space = config.get("add_prefix_space").and_then(|v| v.as_bool());

            let config_tokens = ConfigTokens {
                bos_token: ConfigToken::read(&config, "bos_token"),
                eos_token: ConfigToken::read(&config, "eos_token"),
                unk_token: ConfigToken::read(&config, "unk_token"),
                pad_token: ConfigToken::read(&config, "pad_token"),
            };
            // tokenizer.json holds the model's added tokens, so an entry of
            // the configuration that does not read is left out and the rest
            // of the block applies: the file loads as it did before this path
            // read the block. Which of the entries that read are added is on
            // `add_config_tokens`.
            let (added_tokens, unread) = Self::config_added_tokens(&config, &config_path);
            for unread in &unread {
                warn!("{unread}; the entry is left out");
            }

            Some(TokenizerConfigResult {
                chat_template: templates.default,
                tool_use_chat_template: templates.tool_use,
                response_template,
                add_bos_token,
                add_eos_token,
                tokenizer_class,
                legacy,
                add_prefix_space,
                config_tokens,
                added_tokens,
            })
        })()
        .unwrap_or_default()
    }

    /// The Jinja renderer, with this tokenizer's special tokens unless the
    /// caller passed its own. The flag says whether the prompt continues the
    /// final message (see `ChatTemplateState::apply_with_continuation`).
    /// Messages the caller handed over stay its own down to the template
    /// (see `ChatTemplateState::apply_messages`).
    fn apply_jinja(
        &self,
        messages: Cow<'_, [serde_json::Value]>,
        params: ChatTemplateParams,
    ) -> Result<(String, bool)> {
        self.apply_jinja_with_controls(messages, params, &[])
    }

    /// Marks only validated `control_spans` on a marked Jinja template; strips every other string.
    fn apply_jinja_with_controls(
        &self,
        messages: Cow<'_, [serde_json::Value]>,
        params: ChatTemplateParams,
        control_spans: &[ControlSpan],
    ) -> Result<(String, bool)> {
        let marked_jinja = self.chat_template.marked();
        let (messages, inputs) = marks::TemplateInputs::new(
            messages,
            &params,
            self.special_tokens_marked.as_ref().filter(|_| marked_jinja),
            &self.special_tokens,
            if marked_jinja { control_spans } else { &[] },
            marked_jinja.then(|| self.core.added()).flatten(),
        )?;
        let params = inputs.split(params);
        // A template that writes nothing for the request's tools gets them
        // as a system message block (the V3.1 template, see `deepseek_v31`).
        let with_block = self
            .tools_block
            .then(|| deepseek_v31::messages_with_tools_block(&messages, params.tools))
            .flatten();
        let messages = with_block.map_or(messages, Cow::Owned);
        self.chat_template
            .apply_messages(messages, params, WideOwnedMessage::Lazy)
    }

    /// Plain Jinja and GLM renderers encode from their flat text. Inkling2
    /// emits typed segments and DeepSeek V3.2 emits flat text with control
    /// spans directly; marked Jinja, DeepSeek V4, and DeepSeek V4.1 render
    /// marked control tokens (`encoders::marks`) and select `FromText` or
    /// `Deferred` segment encoding so request text cannot forge a control.
    fn apply_with_encoding(
        &self,
        messages: Cow<'_, [serde_json::Value]>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        // The Jinja and GLM renderers say whether they continued the final
        // message or appended its text after the generation prompt; their
        // header is the flag they rendered under (the template's
        // `add_generation_prompt` variable is that flag: the render context
        // keeps the field's value over a `template_kwargs` entry of that name).
        let generation_prompt_unless_continued = params.generation_prompt_unless_continued();
        let (mut text, continued_final_message) = match self.renderer {
            Renderer::Jinja if !self.chat_template.marked() => {
                self.apply_jinja(messages, params)?
            }
            Renderer::Glm53(template) => self.apply_glm53(&messages, params, template)?,
            Renderer::Inkling2 => {
                return self.apply_inkling2_with_encoding(&messages, params, assistant_prefix)
            }
            Renderer::DeepseekV32 => {
                return self.apply_deepseek_v32_with_encoding(&messages, &params, assistant_prefix)
            }
            _ => return self.apply_marked_with_encoding(messages, params, assistant_prefix, &[]),
        };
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

    fn apply_glm53(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
        template: glm53::Template,
    ) -> Result<(String, bool)> {
        // MiniJinja permits kwargs to replace the base context. Preserve that
        // uncommon API escape hatch rather than silently ignoring an override.
        if params.template_kwargs.is_some_and(|kwargs| {
            ["messages", "tools", "add_generation_prompt"]
                .iter()
                .any(|key| kwargs.contains_key(*key))
        }) {
            self.apply_jinja(Cow::Borrowed(messages), params)
        } else {
            glm53::render(messages, params, template)
        }
    }
}

/// The special tokens as `tokenizer_config.json` gives them.
#[derive(Default)]
struct ConfigTokens {
    bos_token: ConfigToken,
    eos_token: ConfigToken,
    unk_token: ConfigToken,
    pad_token: ConfigToken,
}

/// One special token of `tokenizer_config.json`: the key may be left out,
/// set to `null`, or carry the token (a string, or the added-token object
/// whose `content` is the string). The three read apart because they mean
/// three things to `transformers` (see
/// [`HuggingFaceTokenizer::extract_special_tokens`]).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
enum ConfigToken {
    /// The key is not in the file: the tokenizer class's own default
    /// applies, which the loader's guess stands in for.
    #[default]
    Unmentioned,
    /// The key is `null`: the checkpoint has no such token.
    Null,
    /// The configured token.
    Set(String),
}

impl ConfigToken {
    /// `key` as the parsed `tokenizer_config.json` holds it. A value of
    /// another shape (neither a string, an object with a string `content`,
    /// nor `null`) reads as unmentioned, as it did before the three were
    /// told apart.
    fn read(config: &serde_json::Value, key: &str) -> Self {
        match config.get(key) {
            None => Self::Unmentioned,
            Some(serde_json::Value::Null) => Self::Null,
            Some(serde_json::Value::String(token)) => Self::Set(token.clone()),
            Some(value) => value
                .get("content")
                .and_then(serde_json::Value::as_str)
                .map_or(Self::Unmentioned, |token| Self::Set(token.to_string())),
        }
    }

    /// The token, with `guess` standing in only where the configuration
    /// does not mention it: a configured token is itself, a `null` is none.
    fn or_guess(&self, guess: impl FnOnce() -> Option<String>) -> Option<String> {
        match self {
            Self::Set(token) => Some(token.clone()),
            Self::Null => None,
            Self::Unmentioned => guess(),
        }
    }
}

/// Result of parsing tokenizer_config.json.
#[derive(Default)]
struct TokenizerConfigResult {
    chat_template: Option<String>,
    /// The `tool_use` entry of a named-template list (see `ConfigChatTemplates`).
    tool_use_chat_template: Option<String>,
    response_template: Option<serde_json::Value>,
    add_bos_token: Option<bool>,
    add_eos_token: Option<bool>,
    /// The `transformers` class the checkpoint names for its tokenizer.
    tokenizer_class: Option<String>,
    /// The Llama classes' `legacy` flag (the prepend scheme of their
    /// pre-tokenizer).
    legacy: Option<bool>,
    /// `add_prefix_space`, when the configuration sets it.
    add_prefix_space: Option<bool>,
    config_tokens: ConfigTokens,
    /// The tokens of the `added_tokens_decoder` block, by id (see
    /// `config_added_tokens`).
    added_tokens: Vec<(u32, AddedToken)>,
}

/// `model_type` of the checkpoint's `config.json` in `dir`, if the file is
/// there and says one.
fn model_type_from_config(dir: &Path) -> Option<String> {
    let content = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&content).ok()?;
    value.get("model_type")?.as_str().map(String::from)
}

/// The model types whose checkpoints `transformers` reads as their
/// `tokenizer.json` although `tokenizer_config.json` names the Llama class:
/// the types it lists as carrying a wrong class on the Hub, and the ones it
/// registers to a plain or Mistral backend (its 5.22.1 tables, sorted). For
/// every other type, registered to a class of its own or to none, the named
/// class builds the pipeline, so a type missing here reads as the reference
/// reads a type it does not know.
const REFERENCE_READS_AS_FILE: &[&str] = &[
    "EvollaModel",
    "arctic",
    "aria",
    "beam",
    "bigbird_pegasus",
    "camembertv2-base",
    "canary",
    "chatlm",
    "cohere_asr",
    "ernie4_5",
    "ernie4_5_moe",
    "flex_olmo",
    "fuyu",
    "glm",
    "glm4",
    "glm4_moe",
    "glm4_moe_lite",
    "glm4v",
    "glm4v_moe",
    "glm_image",
    "glmasr",
    "got_ocr2",
    "gpt_bigcode",
    "gradium_phonon_tts",
    "granite",
    "granitemoe",
    "granitemoehybrid",
    "granitemoeshared",
    "h2ovl_chat",
    "hyperclovax",
    "hyperclovax_vision_v2",
    "hyperclovax_vlm",
    "internlm2",
    "jamba",
    "kimi_k25",
    "kimi_linear",
    "kosmos-2",
    "llava",
    "llava_next",
    "mimo_v2_flash",
    "minicpm3",
    "minicpm_ocr",
    "minicpmv",
    "minicpmv4_6",
    "minicpmv4_7",
    "minimax_m2",
    "ministral",
    "ministral3",
    "mistral",
    "mistral3",
    "mistral_large4",
    "mixtral",
    "modernbert",
    "modernbert-decoder",
    "molmo",
    "molmo2",
    "nemo_speechlm",
    "nemotron",
    "nvfp4",
    "nystromformer",
    "olmo2",
    "olmo3",
    "olmo_hybrid",
    "opencua",
    "openvla",
    "paddleocr_vl",
    "pegasus_x",
    "persimmon",
    "phi3",
    "phi3_v",
    "phimoe",
    "pix2struct",
    "pixtral",
    "pocket_tts",
    "qwen2",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "siglip2",
    "smolvlm",
    "stablelm",
    "step3_vl",
    "umt5",
    "vipllava",
    "voxtral",
    "voxtral_realtime",
    "xlm-roberta-xl",
];

/// Whether the reference reads a Llama-class checkpoint of `model_type` as
/// its file ([`REFERENCE_READS_AS_FILE`]).
fn reference_reads_as_file(model_type: &str) -> bool {
    REFERENCE_READS_AS_FILE.binary_search(&model_type).is_ok()
}

/// Whether `normalizer` is the one a legacy conversion of a sentencepiece
/// vocabulary writes: a sequence that prepends the word marker U+2581 and
/// then only replaces the space by that marker. A file that replaces
/// anything else is not that conversion, and keeps its own pipeline.
fn is_legacy_prepend_normalizer(normalizer: Option<&NormalizerWrapper>) -> bool {
    let Some(NormalizerWrapper::Sequence(sequence)) = normalizer else {
        return false;
    };
    let mut steps = sequence.as_ref().iter();
    matches!(steps.next(), Some(NormalizerWrapper::Prepend(prepend)) if prepend.prepend == "\u{2581}")
        && steps.all(is_legacy_space_replace)
}

/// Whether `step` is the legacy conversion's `Replace`: the one space by the
/// word marker. `tokenizers` keeps the pattern private, so it is read through
/// the step's own serialized form (`{"String": " "}`), once, at load time.
fn is_legacy_space_replace(step: &NormalizerWrapper) -> bool {
    let NormalizerWrapper::Replace(replace) = step else {
        return false;
    };
    replace.content == "\u{2581}"
        && serde_json::to_value(replace)
            .ok()
            .and_then(|value| value.get("pattern").cloned())
            .is_some_and(|pattern| pattern == serde_json::json!({"String": " "}))
}

impl HuggingFaceTokenizer {
    /// The Unigram arm of `encode`. Never inlined: with the Unigram encoder
    /// inlined there, `encode` came out longer, and a WordPiece encode,
    /// which returns above this arm, took three to five instructions more
    /// per token at identical work. As a call, the arms above pay nothing
    /// for it and a Unigram encode pays the call.
    #[inline(never)]
    fn encode_unigram(
        &self,
        unigram: &UnigramEncoder,
        input: &str,
        add_special_tokens: bool,
    ) -> Option<Encoding> {
        unigram
            .encode(&self.core.tokenizer, input, add_special_tokens)
            .map(Encoding::Plain)
    }
}

impl Encoder for HuggingFaceTokenizer {
    fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding> {
        #[cfg(feature = "tokenizers-v1")]
        if let Some(v1) = &self.v1 {
            return v1.encode(input, add_special_tokens);
        }
        // The direct path frames the ids itself on a request for special
        // tokens (what the post-processor it read at load adds). An input it
        // gives up is counted and encoded by `tokenizers`, in the form that
        // skips the offsets of every token in the original text: nothing
        // reads them (an `Encoding` gives out its ids), and the ids are those
        // of the full form.
        if let Some(native) = &self.core.native {
            match native.encode(
                Some(self.core.tokenizer.get_model()),
                input,
                add_special_tokens,
            ) {
                Ok(ids) => return Ok(Encoding::Plain(ids)),
                Err(fallback) => encode_path::note_fallback(fallback),
            }
        }
        // The direct WordPiece encoder gives the ids alone, as the path
        // above does, and gives up no input: a tokenizer it does not
        // reproduce it declined at load. It is made only for a tokenizer
        // whose model is WordPiece, so the model here is always the one it
        // reads the pieces from.
        if let Some(wordpiece) = &self.core.wordpiece {
            if let ModelWrapper::WordPiece(model) = self.core.tokenizer.get_model().wrapper() {
                return Ok(Encoding::Plain(wordpiece.encode(
                    model,
                    input,
                    add_special_tokens,
                )));
            }
        }
        // The direct Unigram encoder gives the ids alone too. It reads the
        // character map and the pieces from the tokenizer at every encode
        // and checks the kind of each, not the map or the pieces: the
        // tokenizer is the one it was made from. It returns nothing when a
        // kind is another, and the encode then runs in `tokenizers`.
        if let Some(unigram) = &self.core.unigram {
            if let Some(encoding) = self.encode_unigram(unigram, input, add_special_tokens) {
                return Ok(encoding);
            }
        }
        self.core
            .pipeline()
            .encode_fast(input, add_special_tokens)
            .map_err(|e| Error::msg(format!("Encoding failed: {e}")))
            .map(|encoding| Encoding::Hf(Box::new(encoding)))
    }

    fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
        #[cfg(feature = "tokenizers-v1")]
        if let Some(v1) = &self.v1 {
            return v1.encode_batch(inputs, add_special_tokens);
        }
        // A batch takes the path a single input takes: the direct encoder when
        // the vocabulary has one (an input it declines goes through the
        // `tokenizers` path on its own), so a batch never runs on the model
        // whose word cache the direct encoder replaced. The loop is serial on
        // the calling thread (the `tokenizers` batch fanned out with rayon):
        // the gateway reaches a batch through `CachedTokenizer::encode_batch`,
        // which fans out over `encode` itself.
        if self.core.native.is_some()
            || self.core.wordpiece.is_some()
            || self.core.unigram.is_some()
        {
            return inputs
                .iter()
                .map(|input| self.encode(input, add_special_tokens))
                .collect();
        }
        self.core
            .pipeline()
            .encode_batch_fast(inputs.to_vec(), add_special_tokens)
            .map_err(|e| Error::msg(format!("Batch encoding failed: {e}")))
            .map(|encodings| {
                encodings
                    .into_iter()
                    .map(|e| Encoding::Hf(Box::new(e)))
                    .collect()
            })
    }
}

impl HuggingFaceTokenizer {
    /// One step of the HF `step_decode_stream` algorithm over this tokenizer's
    /// `TokenizerImpl`: `ids` holds the tokens of the emitted `prefix` (the
    /// first `prefix_index`) and the tokens still pending; the step emits the
    /// decode's growth beyond the prefix once it no longer ends in an
    /// incomplete character. Where the native function fails because the
    /// decode no longer starts with the prefix (an invalid byte collapsed a
    /// ByteFallback run whose characters were already streamed, a `Replace`
    /// step spanned the boundary), this emits the remainder past the rewritten
    /// text instead, keeps streaming, and reports the recovery.
    /// `count` says whether a recovery goes into the process-wide totals:
    /// the sequence paths and `finish_decode` count, the raw `decode_step` /
    /// `decode_step_eager` calls do not (the gateway replays an output with
    /// them for token accounting, which no client sees).
    fn step_decode_lenient(
        &self,
        new_ids: &[TokenIdType],
        skip_special_tokens: bool,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        count: bool,
    ) -> Result<DecodeStep> {
        let mut text = String::new();
        let step = self.step_decode_lenient_into(
            new_ids,
            skip_special_tokens,
            ids,
            prefix,
            prefix_index,
            count,
            &mut text,
        )?;
        Ok(match step {
            Some(prefix_mismatch) => DecodeStep {
                text: Some(text),
                prefix_mismatch,
            },
            None => DecodeStep::default(),
        })
    }

    /// [`Self::step_decode_lenient`] with the step's text appended to `out`:
    /// `Some` with the prefix mismatch where the step has text (a rewrite's
    /// may be empty), `None` where it holds. The windows render into the
    /// buffers of the thread's [`WindowScratch`], the new prefix into the
    /// stream's own. Out of line, like its caller [`Self::full_step_into`]:
    /// inlined, its buffers would cost the held and lost-run arms there.
    #[expect(clippy::too_many_arguments)]
    #[inline(never)]
    fn step_decode_lenient_into(
        &self,
        new_ids: &[TokenIdType],
        skip_special_tokens: bool,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        count: bool,
        out: &mut String,
    ) -> Result<Option<bool>> {
        if let [id] = *new_ids {
            if self.skipped_in_window(id, skip_special_tokens) && !step_renders_every_token() {
                // A skipped special token and an id with no token render
                // nothing, so this step's decode is the last step's: held
                // then, held now. With text emitted from the window the full
                // step does nothing but take the id, which it takes here
                // without the two renders: a run of such ids costs each its
                // push, not the window so far.
                if !prefix.is_empty() {
                    ids.push(id);
                    return Ok(None);
                }
                // In front of a stream's first id it stands for nothing in
                // any later decode, and the window stays empty.
                if ids.is_empty() {
                    return Ok(None);
                }
            }
            if !prefix.is_empty()
                && self.ends_window_in_replacement(id, skip_special_tokens)
                && !step_renders_every_token()
            {
                // The token's own text ends in a replacement character, so
                // the window's text ends in one with it: the full step
                // renders the window, holds it as a possibly incomplete
                // character and returns with the id taken and nothing else
                // changed. Taken here without the render, a run of such
                // tokens costs each its push, not the window so far.
                ids.push(id);
                return Ok(None);
            }
        }
        let mut scratch = ScratchHold::take();
        let WindowScratch { text: string, run } = &mut scratch.0;
        if prefix.is_empty() && !ids.is_empty() {
            // The prefix is empty, so the window renders into it, which
            // stays empty where that text ends in an incomplete character.
            self.window_decode_into(ids, skip_special_tokens, prefix, run)?;
            if prefix.ends_with('\u{FFFD}') {
                prefix.clear();
            } else {
                *prefix_index = ids.len();
            }
        }
        let token_id = new_ids.last().copied();
        ids.extend_from_slice(new_ids);
        self.window_decode_into(ids, skip_special_tokens, string, run)?;
        if string.ends_with('\u{FFFD}') {
            return Ok(None);
        }
        let rewritten = match string.strip_prefix(prefix.as_str()) {
            Some("") => return Ok(None),
            Some(_) => None,
            None => {
                let run_start =
                    self.streamed_run_start(ids, *prefix_index, skip_special_tokens, prefix)?;
                let (rest, byte_run) = remainder_after_rewrite(string, prefix, run_start);
                debug!(
                    ?token_id,
                    emitted = prefix.len(),
                    decoded = string.len(),
                    byte_run,
                    "decode no longer starts with the emitted text; streaming the remainder"
                );
                if count {
                    note_prefix_mismatch(byte_run);
                }
                Some(rest)
            }
        };
        // The window past the emitted ids renders behind the step's text in
        // the same buffer and becomes the prefix once it rendered.
        let step_end = string.len();
        let new_prefix_index = ids.len() - *prefix_index;
        ids.drain(..*prefix_index);
        self.window_decode_into(ids, skip_special_tokens, string, run)?;
        let emitted = prefix.len();
        prefix.clear();
        prefix.push_str(&string[step_end..]);
        *prefix_index = new_prefix_index;
        let prefix_mismatch = rewritten.is_some();
        match rewritten {
            Some(rest) => out.push_str(&rest),
            None => out.push_str(&string[emitted..step_end]),
        }
        Ok(Some(prefix_mismatch))
    }
}

/// The bound of what a thread keeps between its decode steps: the capacity
/// of the two buffers of its [`WindowScratch`] together.
const WINDOW_SCRATCH_KEPT: usize = 1024;

/// The buffers a full decode step renders its windows into, kept by the
/// thread between steps so that a step allocates nothing for them: the
/// windows' text and the bytes of an open byte run. A window that grew them
/// past [`WINDOW_SCRATCH_KEPT`] bytes frees them with its step, so a thread
/// holds at most that much between steps, and a thread that takes no full
/// step holds nothing.
#[derive(Default)]
struct WindowScratch {
    text: String,
    run: Vec<u8>,
}

thread_local! {
    /// This thread's [`WindowScratch`] between decode steps.
    static WINDOW_SCRATCH: std::cell::Cell<WindowScratch> = const {
        std::cell::Cell::new(WindowScratch {
            text: String::new(),
            run: Vec::new(),
        })
    };
}

/// A step's hold of its thread's [`WindowScratch`], put back cleared when
/// the step ends, on every return.
struct ScratchHold(WindowScratch);

impl ScratchHold {
    /// The thread's buffers; new empty ones while the thread's locals are
    /// torn down.
    fn take() -> Self {
        Self(
            WINDOW_SCRATCH
                .try_with(std::cell::Cell::take)
                .unwrap_or_default(),
        )
    }
}

impl Drop for ScratchHold {
    fn drop(&mut self) {
        let WindowScratch { text, run } = &mut self.0;
        if text.capacity() + run.capacity() <= WINDOW_SCRATCH_KEPT {
            text.clear();
            run.clear();
            let scratch = std::mem::take(&mut self.0);
            // Fails only while the thread's locals are torn down, where the
            // buffers drop instead.
            let _ = WINDOW_SCRATCH.try_with(|kept| kept.set(scratch));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The lookups of the model this thread's skip tests made (see
    /// `model_has_no_token`): what a unit test counts to tell that ids with
    /// no gap ask the model nothing.
    static MODEL_LOOKUPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The ids the window renders of this thread read: the decode work a
    /// unit test counts, with the harness running each test on a thread of
    /// its own.
    static RENDERED_IDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Whether the window step of this thread renders for every token.
    static RENDERS_EVERY_TOKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The skip tests of this thread (`skipped_in_window`): what a unit test
    /// counts to tell which tokens a step asks.
    static SKIP_TESTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Total owner bytes constructed by `decode_window_owners` on this thread.
    static TRACKED_OWNER_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts `bytes` of tracked window ownership built on this thread.
#[cfg(test)]
fn count_tracked_owner_bytes(bytes: usize) {
    TRACKED_OWNER_BYTES.with(|count| count.set(count.get() + bytes as u64));
}

/// Total owner bytes built by `decode_window_owners` on this thread so far.
#[cfg(test)]
pub(crate) fn tracked_owner_bytes() -> u64 {
    TRACKED_OWNER_BYTES.with(std::cell::Cell::get)
}

/// Counts one skip test on this thread.
#[cfg(test)]
fn count_skip_test() {
    SKIP_TESTS.with(|count| count.set(count.get() + 1));
}

/// The skip tests this thread asked so far.
#[cfg(test)]
pub(crate) fn skip_tests() -> u64 {
    SKIP_TESTS.with(std::cell::Cell::get)
}

/// Counts `ids` read by a window render on this thread.
#[cfg(test)]
fn count_rendered(ids: usize) {
    RENDERED_IDS.with(|count| count.set(count.get() + ids as u64));
}

/// The ids this thread's window renders read so far.
#[cfg(test)]
pub(crate) fn rendered_ids() -> u64 {
    RENDERED_IDS.with(std::cell::Cell::get)
}

/// Counts one lookup of the model by a skip test on this thread.
#[cfg(test)]
fn count_model_lookup() {
    MODEL_LOOKUPS.with(|count| count.set(count.get() + 1));
}

/// The lookups of the model this thread's skip tests made so far.
#[cfg(test)]
pub(crate) fn model_lookups() -> u64 {
    MODEL_LOOKUPS.with(std::cell::Cell::get)
}

/// Makes the window step of this thread render for every token (`true`), the
/// step a skipped special token's short way is compared with, or take the
/// short way again (`false`).
#[cfg(test)]
pub(crate) fn render_every_token(on: bool) {
    RENDERS_EVERY_TOKEN.with(|every| every.set(on));
}

/// Whether the window step renders for every token: only where a unit test
/// asked for the step the short way is compared with.
#[cfg(test)]
fn step_renders_every_token() -> bool {
    RENDERS_EVERY_TOKEN.with(std::cell::Cell::get)
}

/// Whether the window step renders for every token: never outside the unit
/// tests.
#[cfg(not(test))]
const fn step_renders_every_token() -> bool {
    false
}

/// The part of `decoded` that follows what `emitted` already covers, when the
/// decoder chain rewrote `emitted`. The common character prefix is skipped, up
/// to `run_start`, where the text streamed from the open ByteFallback run
/// begins in `emitted`; beyond it, a run collapsed by an invalid byte decodes
/// to one replacement character per byte, so one such character is skipped
/// for every byte of the emitted characters (the second value says that
/// applied). The run's own characters are never matched by equality: a
/// literal U+FFFD streamed from the run stands for its three bytes, and the
/// collapsed run holds three replacement characters for it, not one. Nothing
/// already emitted is retracted: a reader sees the emitted text, then the
/// remainder as the batch decode would end.
///
/// Cold: it runs only when the decode no longer starts with the emitted text
/// (an invalid byte collapsed a run), never on the step's regular path, and
/// it is kept out of that path's text.
#[cold]
#[inline(never)]
fn remainder_after_rewrite(decoded: &str, emitted: &str, run_start: usize) -> (String, bool) {
    let common = decoded
        .char_indices()
        .zip(emitted.chars())
        .find(|((_, a), b)| a != b)
        .map_or_else(|| decoded.len().min(emitted.len()), |((index, _), _)| index)
        .min(run_start);
    let rewritten_bytes = emitted.len() - common;
    let rest = &decoded[common..];
    let replacement_run = rest.chars().take_while(|&c| c == '\u{FFFD}').count();
    if rewritten_bytes > 0 && replacement_run >= rewritten_bytes {
        let skip = '\u{FFFD}'.len_utf8() * rewritten_bytes;
        (rest[skip..].to_string(), true)
    } else {
        (rest.to_string(), false)
    }
}

impl HuggingFaceTokenizer {
    /// Where the text streamed from the open ByteFallback run begins in
    /// `prefix`, the emitted text of `ids[..prefix_index]`: the length of the
    /// text the ids before the run's first byte piece decode to; `prefix.len()`
    /// when the emitted ids end in no byte piece, or the vocabulary has none.
    /// Cold, like [`remainder_after_rewrite`], which both of its callers (the
    /// step and the end-of-input path) call right after it, on the rewrite path only.
    #[cold]
    #[inline(never)]
    fn streamed_run_start(
        &self,
        ids: &[TokenIdType],
        prefix_index: usize,
        skip_special_tokens: bool,
        prefix: &str,
    ) -> Result<usize> {
        if !self.has_byte_fallback {
            return Ok(prefix.len());
        }
        let emitted = &ids[..prefix_index.min(ids.len())];
        let stable_end = emitted
            .iter()
            .rposition(|&id| !self.byte_fallback_piece(id, skip_special_tokens))
            .map_or(0, |index| index + 1);
        if stable_end == emitted.len() {
            return Ok(prefix.len());
        }
        // The start is used as a byte index into the emitted text and into the
        // decode it is aligned with: it has to be a boundary of both, which
        // holds when the stable text is a prefix of the emitted text. A decoder
        // step that spans the boundary (a `Replace` after the fuse) breaks
        // that, and the alignment then covers the whole emitted text, as it
        // did before the run's start was known.
        let stable = self.window_decode(&emitted[..stable_end], skip_special_tokens)?;
        Ok(if prefix.starts_with(stable.as_str()) {
            stable.len()
        } else {
            prefix.len()
        })
    }

    /// The client-visible step (see [`Decoder::decode_step`]): a seeded
    /// sequence's prompt is decode context, never emitted; a ByteFallback run
    /// streams each complete character as it closes; `eager` is the
    /// engine-side observer's path. `count` says whether a recovery goes into
    /// the process-wide totals (the reporting step counts, the raw step does
    /// not).
    #[expect(clippy::too_many_arguments)]
    fn client_step(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
        eager: bool,
        count: bool,
    ) -> Result<DecodeStep> {
        Ok(
            match self.stepped(
                token_id,
                ids,
                prefix,
                prefix_index,
                skip_special_tokens,
                eager,
            )? {
                Stepped::Piece(text) => DecodeStep {
                    text: Some(text.to_owned()),
                    prefix_mismatch: false,
                },
                Stepped::Full => {
                    let mut text = String::new();
                    match self.full_step_into(
                        token_id,
                        ids,
                        prefix,
                        prefix_index,
                        skip_special_tokens,
                        eager,
                        count,
                        &mut text,
                    )? {
                        FullStep::Written { prefix_mismatch } => DecodeStep {
                            text: Some(text),
                            prefix_mismatch,
                        },
                        FullStep::Step(step) => step,
                    }
                }
                Stepped::Step(step) => step,
            },
        )
    }

    /// One token through the step algorithm, with its text where the step
    /// found it: a plain piece borrowed from the piece table, the step as a
    /// rarer path made it, or a marker that the window step is owed, which
    /// each caller runs into its own buffer ([`Self::full_step_into`]). The
    /// one algorithm behind [`Self::client_step`] and
    /// `Decoder::decode_step_into`, inlined into both: called, the step came
    /// back through the enum and every plain piece paid a frame that kept the
    /// arguments of the window step.
    #[inline(always)]
    fn stepped(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
        eager: bool,
    ) -> Result<Stepped<'_>> {
        // Ids a lost run's window keeps: at most four and the latest byte.
        const TAINTED_WINDOW: usize = LOST_RUN_BYTES + 1;
        // A seeded sequence (every id so far is seed, nothing pending): its prompt
        // text is context, never emitted. With pending ids behind the prefix
        // (a skipped special token followed by an open byte run) the step
        // algorithm's own prefix bookkeeping applies instead.
        if self.has_byte_fallback
            && !eager
            && prefix.is_empty()
            && *prefix_index > 0
            && *prefix_index == ids.len()
        {
            let prefill = self.window_decode(&ids[..*prefix_index], skip_special_tokens)?;
            let stable_seed_end = ids[..*prefix_index]
                .iter()
                .rposition(|&id| !self.byte_fallback_piece(id, skip_special_tokens))
                .map_or(0, |index| index + 1);
            if prefill.ends_with('\u{FFFD}') {
                // Keep an unfinished seed byte run as decode context, but
                // suppress the stable prompt text before it.
                *prefix_index = stable_seed_end;
                *prefix = self.window_decode(&ids[..*prefix_index], skip_special_tokens)?;
            } else if stable_seed_end < *prefix_index {
                // A completed seed run is prompt text. Start new bytes at
                // its boundary so later invalid bytes cannot rewrite it.
                ids.truncate(stable_seed_end);
                *prefix_index = stable_seed_end;
                *prefix = self.window_decode(ids, skip_special_tokens)?;
            } else {
                *prefix = prefill;
            }
        }
        let lost_run =
            self.has_byte_fallback && !eager && self.tainted_run(ids, prefix, *prefix_index);
        let lost_byte = lost_run && self.byte_fallback_value(token_id).is_some();
        if lost_run
            && (!lost_byte || self.byte_token_marked_special)
            && self.skipped_in_window(token_id, skip_special_tokens)
        {
            // A special token the stream skips renders nothing and does not
            // split the run in the decode. It leaves no id in the window, so
            // the window stays the lost run and the bytes behind the token
            // stream as they do without it. A byte token is asked only where
            // the file marks one special (there the stream can skip a byte
            // token, which renders nothing either): in every other file a
            // byte behind a lost run goes on without the skip test.
            return Ok(Stepped::Step(DecodeStep::default()));
        }
        if lost_byte {
            // A run that cannot become valid any more renders as one
            // replacement character per byte whatever follows: stream that
            // character now, without a decode. The window keeps the bytes that
            // made the run lost (its first ids) and the latest byte: its decode
            // stays one replacement character per id whatever follows, and
            // the window stays a handful of ids.
            if ids.len() >= TAINTED_WINDOW {
                ids.pop();
                prefix.pop();
            }
            ids.push(token_id);
            prefix.push('\u{FFFD}');
            *prefix_index = ids.len();
            return Ok(Stepped::Step(DecodeStep {
                text: Some('\u{FFFD}'.to_string()),
                prefix_mismatch: false,
            }));
        }
        if let Some(table) = &self.pieces {
            // Nothing pending and a plain piece: the window's text grows by
            // exactly this piece's text (the leading-space strip touched the
            // window's first piece, which this one is not), so it streams at
            // once, borrowed from the table, and becomes the window on its
            // own, where the strip applies to it: the prefix the full step
            // would record, written without a render.
            if *prefix_index == ids.len() && !prefix.is_empty() && !prefix.ends_with('\u{FFFD}') {
                if let Some(text) = table.plain_text(token_id, skip_special_tokens) {
                    ids.clear();
                    ids.push(token_id);
                    prefix.clear();
                    prefix.push_str(table.at_window_start(text));
                    *prefix_index = 1;
                    return Ok(Stepped::Piece(text));
                }
            }
        }
        if let Some(table) = self.token_texts() {
            // Nothing pending and a plain token after a kept one: the window's
            // text grows by exactly this token's text, which streams at once,
            // borrowed from the table; the token on its own becomes the
            // window, with its first-token text as the prefix the full step
            // would record.
            if *prefix_index == ids.len() && !prefix.is_empty() && !prefix.ends_with('\u{FFFD}') {
                if let Some((text, first)) = table.step_texts(token_id, skip_special_tokens) {
                    ids.clear();
                    ids.push(token_id);
                    prefix.clear();
                    prefix.push_str(first);
                    *prefix_index = 1;
                    return Ok(Stepped::Piece(text));
                }
            }
        }
        Ok(Stepped::Full)
    }

    /// The window step [`Self::stepped`] left owed: its text appended to
    /// `out`, or the step a held window or a lost byte run made. Kept out of
    /// line, so the plain-piece arms of its callers keep the frame of a step
    /// that renders nothing.
    #[expect(clippy::too_many_arguments)]
    #[inline(never)]
    fn full_step_into(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
        eager: bool,
        count: bool,
        out: &mut String,
    ) -> Result<FullStep> {
        if let Some(prefix_mismatch) = self.step_decode_lenient_into(
            &[token_id],
            skip_special_tokens,
            ids,
            prefix,
            prefix_index,
            count,
            out,
        )? {
            return Ok(FullStep::Written { prefix_mismatch });
        }
        if self.has_byte_fallback && !eager {
            // Held. A valid character has at most four bytes and a complete
            // one streams at once, so four pending byte tokens are a run that
            // cannot become valid any more, unless they hold a literal U+FFFD
            // (`EF BF BD`: a valid character whose decode ends in the
            // replacement character, so the step holds it): the pending bytes
            // must also fail UTF-8 at a definite position. A valid run reaches
            // four pending bytes only through such a literal, so on a valid
            // run this is one comparison per held step. A lost run's decoder
            // renders every byte of it as a replacement character: stream
            // those for the pending bytes now (the characters already sent
            // stay as sent).
            let pending = ids.len() - *prefix_index;
            if pending >= LOST_RUN_BYTES && self.byte_fallback_value(token_id).is_some() {
                let lost = self.lost_pending_run(
                    token_id,
                    ids,
                    prefix,
                    prefix_index,
                    skip_special_tokens,
                    count,
                );
                if let Some(lost) = lost {
                    return Ok(FullStep::Step(lost));
                }
            }
        }
        Ok(FullStep::Step(DecodeStep::default()))
    }

    /// The pending bytes of a held step as a lost run: where they fail
    /// UTF-8 at a definite position the window becomes the invalid
    /// sequence with the byte that proved it, and the step is one
    /// replacement character per pending byte. `None` where the pending
    /// bytes can still become valid. Out of line: only a fourth pending
    /// byte asks, and inlined its two skip tests cost every step of
    /// [`Self::stepped`] a register.
    #[inline(never)]
    fn lost_pending_run(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
        count: bool,
    ) -> Option<DecodeStep> {
        // A special token the window skips and an id with no token
        // render nothing and do not split the run (the decode drops
        // them first): the pending bytes are read without them, and
        // four bytes make the run. A token that is no byte adds
        // none, so only a byte asks.
        let bytes: Option<Vec<u8>> = ids[*prefix_index..]
            .iter()
            .filter(|&&id| !self.skipped_in_window(id, skip_special_tokens))
            .map(|&id| self.byte_fallback_value(id))
            .collect();
        let lost = bytes
            .as_deref()
            .filter(|bytes| bytes.len() >= LOST_RUN_BYTES)
            .and_then(|bytes| {
                let error = std::str::from_utf8(bytes).err()?;
                Some((bytes.len(), error.valid_up_to(), error.error_len()?))
            });
        let (pending, valid_up_to, error_len) = lost?;
        // The batch decode rewrites characters already sent only
        // when they belong to this run (the emitted text ends in a
        // byte token) and are not its replacement characters
        // already (a lost run with a skipped special token behind
        // it): that rewrite is the recovery the totals count, and
        // only the reporting step counts it.
        let rewritten = *prefix_index > 0
            && self.byte_fallback_value(ids[*prefix_index - 1]).is_some()
            && !self.tainted_run(&ids[..*prefix_index], prefix, *prefix_index);
        if rewritten {
            debug!(
                token_id,
                emitted = prefix.len(),
                pending,
                "an invalid byte collapsed a byte run already streamed; streaming its replacement characters"
            );
        }
        let replacements: String = "\u{FFFD}".repeat(pending);
        // The window keeps the invalid sequence and the byte that
        // proved it so (at most four ids): their decode is one
        // replacement character per id whatever bytes follow. The
        // skipped ids among the pending ones leave it first.
        let emitted = *prefix_index;
        let mut seen = 0;
        ids.retain(|&id| {
            seen += 1;
            seen <= emitted || !self.skipped_in_window(id, skip_special_tokens)
        });
        ids.drain(..*prefix_index + valid_up_to);
        ids.truncate(error_len + 1);
        *prefix = "\u{FFFD}".repeat(ids.len());
        *prefix_index = ids.len();
        if rewritten && count {
            note_prefix_mismatch(true);
        }
        Some(DecodeStep {
            text: Some(replacements),
            prefix_mismatch: rewritten,
        })
    }
}

/// What a step gave ([`HuggingFaceTokenizer::stepped`]): a plain piece's text,
/// borrowed from the piece table; the window step, owed to the caller's
/// buffer ([`HuggingFaceTokenizer::full_step_into`]); or the step as the full
/// algorithm made it.
enum Stepped<'t> {
    Piece(&'t str),
    Full,
    Step(DecodeStep),
}

/// What the window step gave ([`HuggingFaceTokenizer::full_step_into`]): its
/// text, appended to the buffer it was given (empty in a rewrite that adds
/// nothing), or the step as a held window or a lost byte run made it.
enum FullStep {
    Written { prefix_mismatch: bool },
    Step(DecodeStep),
}

impl Decoder for HuggingFaceTokenizer {
    fn uses_byte_fallback(&self) -> bool {
        self.has_byte_fallback
    }

    fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String> {
        // A byte-level vocabulary decodes through the table its streams use:
        // whole tokens appended as text and the other bytes converted per
        // run, in place of the `tokenizers` decoder chain over every piece.
        if let Some(table) = &self.byte_level {
            return Ok(table.decode(token_ids, skip_special_tokens));
        }
        // A sentencepiece-style vocabulary with byte fallback decodes through
        // its piece table, as its streaming windows do: one pass over the ids
        // in place of the `tokenizers` decoder chain over every piece.
        if let Some(table) = &self.pieces {
            return Ok(table.render(token_ids, skip_special_tokens));
        }
        // A vocabulary whose decoder reads tokens one at a time (WordPiece,
        // Metaspace) decodes through its token-text table: one pass over the
        // ids in place of a string per token and the decoder's passes over
        // each.
        if let Some(table) = self.token_texts() {
            return Ok(table.render(token_ids, skip_special_tokens));
        }
        self.core
            .pipeline()
            .decode(token_ids, skip_special_tokens)
            .map_err(|e| Error::msg(format!("Decoding failed: {e}")))
    }

    /// Native incremental decode (the raw step: a recovery here is not counted,
    /// see `Self::step_decode_lenient`): the algorithm of the HF `step_decode_stream`
    /// (hold while the decode ends in an incomplete character, emit what grew
    /// beyond the emitted prefix), run through the concrete `TokenizerImpl`
    /// rather than `dyn Decoder` dispatch, and lenient when the decoder chain
    /// rewrites text already emitted (see `Self::step_decode_lenient`).
    ///
    /// A ByteFallback vocabulary streams the complete characters of a byte run
    /// as they close, like the serving engines' own detokenizers; only an
    /// incomplete trailing sequence waits. Batch decoding would turn a run
    /// with an invalid byte into one replacement character per byte, including
    /// the characters already streamed: those stay as streamed and the rest of
    /// the run follows the batch text (reported as a `byte_run` recovery by
    /// `decode_step_reporting`; this raw step does not count it).
    fn decode_step(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<Option<String>> {
        self.client_step(
            token_id,
            ids,
            prefix,
            prefix_index,
            skip_special_tokens,
            false,
            false,
        )
        .map(|step| step.text)
    }

    fn decode_step_eager(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<Option<String>> {
        Ok(self
            .step_decode_lenient(
                &[token_id],
                skip_special_tokens,
                ids,
                prefix,
                prefix_index,
                false,
            )?
            .text)
    }

    fn decode_step_reporting(
        &self,
        token_id: TokenIdType,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
        eager: bool,
    ) -> Result<DecodeStep> {
        self.client_step(
            token_id,
            ids,
            prefix,
            prefix_index,
            skip_special_tokens,
            eager,
            true,
        )
    }

    /// The reporting step with its text appended to `out`: a plain piece on a
    /// vocabulary with a piece table goes from the table into the buffer, and
    /// a window step renders into buffers its thread keeps and appends its
    /// text, so a stream allocates nothing per token once they are warm.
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
        Ok(
            match self.stepped(
                token_id,
                ids,
                prefix,
                prefix_index,
                skip_special_tokens,
                eager,
            )? {
                Stepped::Piece(text) => {
                    out.push_str(text);
                    AppendedStep {
                        appended: true,
                        prefix_mismatch: false,
                    }
                }
                Stepped::Full => {
                    let before = out.len();
                    match self.full_step_into(
                        token_id,
                        ids,
                        prefix,
                        prefix_index,
                        skip_special_tokens,
                        eager,
                        true,
                        out,
                    )? {
                        FullStep::Written { prefix_mismatch } => AppendedStep {
                            appended: out.len() > before,
                            prefix_mismatch,
                        },
                        FullStep::Step(step) => AppendedStep {
                            appended: append_step_text(step.text, out),
                            prefix_mismatch: step.prefix_mismatch,
                        },
                    }
                }
                Stepped::Step(step) => AppendedStep {
                    appended: append_step_text(step.text, out),
                    prefix_mismatch: step.prefix_mismatch,
                },
            },
        )
    }

    /// Byte-level vocabularies decode each id to fixed bytes, so one stream
    /// needs only a pending-bytes buffer instead of two decodes per token.
    fn incremental_decoder(
        &self,
        skip_special_tokens: bool,
    ) -> Option<Box<dyn IncrementalDecoder>> {
        let table = self.byte_level.as_ref()?;
        Some(Box::new(ByteLevelIncremental::new(
            Arc::clone(table),
            skip_special_tokens,
            UnknownId::Drop,
        )))
    }

    fn sequence_decoder(&self, skip_special_tokens: bool) -> Option<Box<dyn IncrementalDecoder>> {
        (self.sequence_stream)(self, skip_special_tokens)
    }

    fn decode_window_owners(
        &self,
        query: &crate::traits::WindowOwnersQuery<'_>,
    ) -> Option<crate::traits::WindowOwners> {
        let ids = query.ids;
        let held = query.prefix_index.min(ids.len());
        let skip_special_tokens = query.skip_special_tokens;
        let finish = query.finish;
        let emitted = query.emitted;
        let active_ids = match finish {
            Some(unseeded) if self.has_byte_fallback => {
                let pending = &ids[held..];
                let through_stages = (unseeded && self.end_reads_through_stages)
                    .then(|| {
                        self.cut_tail_through_stages(pending, &ids[..held], skip_special_tokens)
                    })
                    .flatten();
                let cut =
                    through_stages.unwrap_or_else(|| self.cut_tail(pending, skip_special_tokens));
                &ids[..ids.len() - cut]
            }
            _ => ids,
        };
        let seeded_prefix;
        let prefix = if query.prefix.is_empty() && held > 0 {
            seeded_prefix = self.decode(&ids[..held], skip_special_tokens).ok()?;
            seeded_prefix.as_str()
        } else {
            query.prefix
        };
        let full_pending_boundaries = ids.len().saturating_sub(held) + 1;
        let (full_text, full_owners, mut pending_dense, base_dense) =
            if let Some(table) = &self.pieces {
                table.render_tracked(active_ids, held, skip_special_tokens)
            } else {
                let added = self.core.tokenizer.get_added_vocabulary();
                let mut pieces = Vec::with_capacity(active_ids.len());
                let mut pending_dense = Vec::with_capacity(full_pending_boundaries);
                let mut dense = 0u32;
                let mut base_dense = 0u32;
                for (tok_idx, &id) in active_ids.iter().enumerate() {
                    if tok_idx == held {
                        base_dense = dense;
                        pending_dense.push(0);
                    }
                    let Some(token) = self.core.pipeline().id_to_token(id) else {
                        if tok_idx >= held {
                            pending_dense.push(dense - base_dense);
                        }
                        continue;
                    };
                    if skip_special_tokens && added.is_special_token(&token) {
                        if tok_idx >= held {
                            pending_dense.push(dense - base_dense);
                        }
                        continue;
                    }
                    let own = (dense, dense + 1);
                    dense += 1;
                    if tok_idx >= held {
                        pending_dense.push(dense - base_dense);
                    }
                    pieces.push(crate::tracked_decode::TrackedPiece::new(token, own));
                }
                if pending_dense.is_empty() {
                    base_dense = dense;
                    pending_dense.push(0);
                }
                let abs_cuts: Option<Vec<u32>> = query.query_boundaries.map(|bounds| {
                    let tail = pending_dense.last().copied().unwrap_or(0);
                    let mut cuts = Vec::with_capacity(bounds.len() + 1);
                    cuts.push(base_dense);
                    for &k in bounds {
                        let rel = pending_dense.get(k).copied().unwrap_or(tail);
                        cuts.push(base_dense + rel);
                    }
                    cuts.sort_unstable();
                    cuts.dedup();
                    cuts
                });
                let (text, owners) = crate::tracked_decode::decode_chain_tracked(
                    self.core.tokenizer.get_decoder(),
                    pieces,
                    finish.is_some(),
                    abs_cuts.as_deref(),
                )?;
                (text, owners, pending_dense, base_dense)
            };
        let tail_dense = pending_dense.last().copied().unwrap_or(0);
        pending_dense.resize(full_pending_boundaries, tail_dense);
        let skip_bytes = if full_text.starts_with(prefix) {
            prefix.len()
        } else {
            let run_start = self
                .streamed_run_start(active_ids, held, skip_special_tokens, prefix)
                .ok()?;
            let (rest, _) = remainder_after_rewrite(&full_text, prefix, run_start);
            full_text.len() - rest.len()
        };
        if &full_text[skip_bytes..] == emitted {
            let byte_owners: Vec<(u32, u32)> = full_owners[skip_bytes..]
                .iter()
                .map(|&(s, e)| (s.saturating_sub(base_dense), e.saturating_sub(base_dense)))
                .collect();
            #[cfg(test)]
            count_tracked_owner_bytes(byte_owners.len());
            return Some(crate::traits::WindowOwners {
                byte_owners,
                pending_dense,
            });
        }
        if self.has_byte_fallback && emitted.len().is_multiple_of(3) {
            let (chunks, _) = emitted.as_bytes().as_chunks::<3>();
            if chunks.iter().all(|c| *c == [0xEF, 0xBF, 0xBD]) {
                let mut byte_owners = Vec::with_capacity(emitted.len());
                let mut lost_dense = Vec::with_capacity(full_pending_boundaries);
                let mut dense = 0u32;
                lost_dense.push(0);
                for &id in &active_ids[held..] {
                    if !self.skipped_in_window(id, skip_special_tokens)
                        && self.byte_fallback_value(id).is_some()
                    {
                        byte_owners.extend(std::iter::repeat_n((dense, dense + 1), 3));
                        dense += 1;
                    }
                    lost_dense.push(dense);
                }
                lost_dense.resize(full_pending_boundaries, dense);
                if byte_owners.len() == emitted.len() {
                    #[cfg(test)]
                    count_tracked_owner_bytes(byte_owners.len());
                    return Some(crate::traits::WindowOwners {
                        byte_owners,
                        pending_dense: lost_dense,
                    });
                }
            }
        }
        None
    }

    fn finish_decode(
        &self,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<DecodeStep> {
        self.finish_stream(ids, prefix, prefix_index, false, skip_special_tokens)
    }

    fn finish_unseeded_decode(
        &self,
        ids: &mut Vec<TokenIdType>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip_special_tokens: bool,
    ) -> Result<DecodeStep> {
        self.finish_stream(ids, prefix, prefix_index, true, skip_special_tokens)
    }
}

/// A marked prompt: owned for Jinja/V4, or a per-thread scratch hold for V4.1.
enum MarkedPrompt {
    Owned(String),
    Scratch(crate::encoders::PromptScratchHold),
}

impl std::ops::Deref for MarkedPrompt {
    type Target = str;

    fn deref(&self) -> &str {
        match self {
            Self::Owned(text) => text,
            Self::Scratch(hold) => hold,
        }
    }
}

impl MarkedPrompt {
    fn push_str(&mut self, suffix: &str) {
        match self {
            Self::Owned(text) => text.push_str(suffix),
            Self::Scratch(hold) => hold.buf().push_str(suffix),
        }
    }
}

impl HuggingFaceTokenizer {
    /// Marked prompt for marked Jinja, DeepSeek V4, and DeepSeek V4.1
    /// (DeepSeek V3.2 emits control spans directly).
    fn render_marked(
        &self,
        messages: Cow<'_, [serde_json::Value]>,
        params: ChatTemplateParams,
    ) -> Result<(MarkedPrompt, bool)> {
        self.render_marked_with_controls(messages, params, None, &[])
    }

    /// [`Self::render_marked`] with trusted `control_spans` (marked Jinja only), for a caller that
    /// appends `assistant_prefix` after the render; DeepSeek V4 reads whether one follows.
    fn render_marked_with_controls(
        &self,
        messages: Cow<'_, [serde_json::Value]>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
        control_spans: &[ControlSpan],
    ) -> Result<(MarkedPrompt, bool)> {
        match self.renderer {
            // The template compiled marked: whether it continued the final
            // message comes with the render.
            Renderer::Jinja if self.chat_template.marked() => self
                .apply_jinja_with_controls(messages, params, control_spans)
                .map(|(marked, continued)| (MarkedPrompt::Owned(marked), continued)),
            Renderer::Jinja
            | Renderer::Glm53(_)
            | Renderer::Inkling2
            | Renderer::DeepseekV32 => Err(Error::msg(
                "the Jinja, GLM, Inkling2 and DeepSeek V3.2 renderers render no marked prompt here",
            )),
            Renderer::DeepseekV4 => {
                apply_deepseek_v4(&messages, &params, assistant_prefix.is_some())
                    .map(|marked| (MarkedPrompt::Owned(marked), false))
            }
            Renderer::DeepseekV41(table) => apply_deepseek_v41(messages, &params, table)
                .map(|hold| (MarkedPrompt::Scratch(hold), false)),
        }
    }

    /// Direct-span path for DeepSeek V3.2; kept out of line so
    /// `apply_with_encoding`'s prologue stays small for other renderers.
    #[inline(never)]
    fn apply_deepseek_v32_with_encoding(
        &self,
        messages: &[serde_json::Value],
        params: &ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        // V3.2 writes the header inside user/developer/tool renders before any
        // trailing system text, so the final message's role decides.
        let (mut spans, last_is_assistant) =
            apply_deepseek_v32_spans(messages, params, assistant_prefix.map_or(0, str::len))?;
        if let Some(prefix) = assistant_prefix {
            // Request text: a mark a client wrote into it is no mark.
            spans.push_str(&marks::strip(prefix));
        }
        let encoding =
            if self
                .core
                .can_encode_from_text(spans.text(), spans.controls(), false, None)
            {
                PromptEncoding::FromText
            } else {
                let segments = marks::segments_from_spans(spans.text(), spans.controls());
                let core = Arc::clone(&self.core);
                PromptEncoding::Deferred(EncodeJob::new(move || {
                    core.encode_segments(&segments).map(Encoding::Plain)
                }))
            };
        Ok(ChatTemplateOutput {
            text: spans.into_text(),
            encoding,
            unbilled_prompt_tokens: 0,
            continued_final_message: false,
            generation_prompt: !last_is_assistant,
        })
    }

    /// The prompt of a renderer with an encoder of its own, encoded by
    /// segments (see `apply_chat_template_with_encoding`).
    fn apply_marked_with_encoding(
        &self,
        messages: Cow<'_, [serde_json::Value]>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
        control_spans: &[ControlSpan],
    ) -> Result<ChatTemplateOutput> {
        // The native encoders but V4 (`apply_deepseek_v4`) read neither flag, as the engines' own
        // encoders do, and the flags report what the renderer wrote: a continuation by
        // the V4.1 encoder alone, on a trailing assistant message, when the
        // request asks (`wo_eos`; V4 closes it with EOS); the header read from
        // the marked render for V4 and V4.1 (their encoders' final transition,
        // after their own preprocessing).
        let generation_prompt_unless_continued = params.generation_prompt_unless_continued();
        let specials = params.special_tokens.unwrap_or(&self.special_tokens);
        let continued_by_encoder = matches!(self.renderer, Renderer::DeepseekV41(_))
            && continues_final_assistant_message(&messages, &params);
        let (mut marked, continued_by_template) =
            self.render_marked_with_controls(messages, params, assistant_prefix, control_spans)?;
        let continued_final_message = continued_by_encoder || continued_by_template;
        let generation_prompt = match self.renderer {
            Renderer::DeepseekV4 | Renderer::DeepseekV41(_) => ends_with_generation_header(&marked),
            // The template's header is the flag it rendered under.
            Renderer::Jinja => generation_prompt_unless_continued && !continued_final_message,
            // No marked prompt: `render_marked` refused above.
            Renderer::DeepseekV32 | Renderer::Glm53(_) | Renderer::Inkling2 => false,
        };
        if let Some(prefix) = assistant_prefix {
            // Request text: a mark a client wrote into it is no mark.
            marked.push_str(&marks::strip(prefix));
        }
        let (text, controls) = marks::flatten(&marked)?;
        // Under templates marked for the spellings they build, a typed added
        // token of `kept` is cut out by the flat encode and by the segment
        // encode alike. The kept tokens are the templates' own: they count
        // where the template renders the prompt.
        let kept = self
            .kept
            .as_deref()
            .filter(|_| matches!(self.renderer, Renderer::Jinja));
        // The matchers read the raw text: under a pipeline that matches an
        // added token after normalization the prompt is encoded by segments.
        let flat_encode_is_segment_encode = self.core.can_encode_from_text(
            &text,
            &controls,
            matches!(self.renderer, Renderer::Jinja),
            kept,
        );
        let encoding = if flat_encode_is_segment_encode {
            PromptEncoding::FromText
        } else {
            let mut segments = marks::segments(&marked)?;
            if matches!(self.renderer, Renderer::Jinja) {
                if let Some((idx, bad)) = segments.iter().enumerate().find(|(_, s)| {
                    s.allow_special
                        && (self.core.token_to_id(&s.text).is_none()
                            || (!self.core.is_added(&s.text) && !specials.contains(&s.text)))
                }) {
                    return Err(Error::msg(format!(
                        "marked control segment {idx} ({} bytes) does not match a control token",
                        bad.text.len()
                    )));
                }
            }
            if let (Some(kept), Some(added)) = (kept, self.core.added()) {
                segments = marks::with_kept(segments, added, kept);
            }
            let core = Arc::clone(&self.core);
            PromptEncoding::Deferred(EncodeJob::new(move || {
                core.encode_segments(&segments).map(Encoding::Plain)
            }))
        };
        Ok(ChatTemplateOutput {
            text,
            encoding,
            unbilled_prompt_tokens: 0,
            continued_final_message,
            generation_prompt,
        })
    }
}

impl HuggingFaceTokenizer {
    /// The Inkling2 prompt, encoded by its typed segments: each structural
    /// token as its checkpoint ID, each text payload as ordinary text in which
    /// a structural spelling stays text. The returned text is diagnostic only:
    /// a flat re-encode cannot tell caller text from structural tokens.
    fn apply_inkling2_with_encoding(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        let continued_final_message =
            inkling2::continues_final_message(messages, &params, assistant_prefix)?;
        let segments = inkling2::render(messages, &params, assistant_prefix)?;
        let text = segments.iter().map(inkling2::Segment::text).collect();
        // Text payloads always sit between two structural tokens, so the
        // segment encode never joins two payloads into one text.
        let segments: Vec<PromptSegment> = segments
            .into_iter()
            .map(|segment| match segment {
                inkling2::Segment::Special(text, _) => PromptSegment::control(text),
                inkling2::Segment::Text(text) => PromptSegment::text(text),
            })
            .collect();
        let core = Arc::clone(&self.core);
        Ok(ChatTemplateOutput {
            text,
            encoding: PromptEncoding::Deferred(EncodeJob::new(move || {
                core.encode_segments(&segments).map(Encoding::Plain)
            })),
            unbilled_prompt_tokens: 0,
            continued_final_message,
            // The renderer writes no generation header: every rendered prompt
            // is ready for generation unless it continues the final message.
            generation_prompt: !continued_final_message,
        })
    }

    /// The template questions, answered by the profile or by the template.
    fn template_answers(&self) -> TemplateAnswers<'_> {
        TemplateAnswers {
            profile: self.profile.as_ref(),
            template: &self.chat_template,
        }
    }

    pub(crate) fn missing_chat_renderer(&self) -> Option<&ChatTemplateState> {
        (matches!(self.renderer, Renderer::Jinja) && !self.chat_template.has_jinja())
            .then_some(&self.chat_template)
    }
}

impl TokenizerTrait for HuggingFaceTokenizer {
    fn vocab_size(&self) -> usize {
        match &self.core.vocabulary {
            None => self.core.tokenizer.get_vocab_size(false),
            Some(vocabulary) => vocabulary.listing.len() as usize,
        }
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        &self.special_tokens
    }

    /// The pipeline's own tables answer (the added vocabulary, then the
    /// model); the loader keeps no copy of the vocabulary.
    fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
        self.core.token_to_id(token)
    }

    /// The file's spelling of the id's token (an added token's content, else
    /// the model's piece), which `token_to_id` maps back to the id.
    fn id_to_token(&self, id: TokenIdType) -> Option<String> {
        self.token_text(id)
    }

    /// The largest id of the vocabulary, the model's and the added tokens'
    /// alike, as vLLM reads it (the maximum over `get_vocab()`, and at least
    /// `vocab_size - 1`): [`Self::vocab_size`] counts the model's entries
    /// and leaves the added tokens out, and a multimodal placeholder is often
    /// one of them, or an id far past a sparse vocabulary's count. Read once,
    /// on first use. The model's part is the largest id the load's read of
    /// the file saw, where it read one (a byte-fallback BPE whose model the
    /// load did not build included); only a tokenizer built elsewhere walks
    /// the whole vocabulary for it.
    fn max_token_id(&self) -> Option<TokenIdType> {
        *self.core.max_token_id.get_or_init(|| {
            let counted = self
                .vocab_size()
                .checked_sub(1)
                .map(|id| TokenIdType::try_from(id).unwrap_or(TokenIdType::MAX));
            crate::byte_level::max_token_id(&self.core.tokenizer, self.core.model_max_id)
                .max(counted)
        })
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn response_template(&self) -> Option<&serde_json::Value> {
        self.response_template.as_ref()
    }

    fn eos_token_ids(&self) -> &[TokenIdType] {
        &self.eos_token_ids
    }

    fn added_token_strings(&self) -> Vec<String> {
        self.core
            .tokenizer
            .get_added_tokens_decoder()
            .values()
            .filter(|token| !token.special && !token.normalized)
            .map(|token| token.content.clone())
            .collect()
    }

    fn added_tokens_after_normalization(&self) -> Vec<String> {
        self.core
            .tokenizer
            .get_added_tokens_decoder()
            .values()
            .filter(|token| token.normalized)
            .map(|token| token.content.clone())
            .collect()
    }

    fn apply_chat_template(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
    ) -> Result<String> {
        match self.renderer {
            Renderer::Jinja if !self.chat_template.marked() => self
                .apply_jinja(Cow::Borrowed(messages), params)
                .map(|(text, _)| text),
            Renderer::Glm53(template) => self
                .apply_glm53(messages, params, template)
                .map(|(text, _)| text),
            Renderer::Inkling2 => Ok(inkling2::render(messages, &params, None)?
                .iter()
                .map(inkling2::Segment::text)
                .collect()),
            Renderer::DeepseekV32 => {
                apply_deepseek_v32_spans(messages, &params, 0).map(|(spans, _)| spans.into_text())
            }
            _ => self
                .render_marked(Cow::Borrowed(messages), params)
                .map(|(marked, _)| marks::strip(&marked).into_owned()),
        }
    }

    fn python_chat_renderer(&self) -> Option<&PythonChatRenderer> {
        self.chat_template.python_chat_renderer()
    }

    fn python_chat_startup_failed(&self) -> bool {
        self.chat_template.python_chat_startup_failed()
    }

    fn apply_chat_template_with_encoding(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        self.apply_with_encoding(Cow::Borrowed(messages), params, assistant_prefix)
    }

    fn apply_chat_template_with_encoding_owned(
        &self,
        messages: Vec<serde_json::Value>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> Result<ChatTemplateOutput> {
        self.apply_with_encoding(Cow::Owned(messages), params, assistant_prefix)
    }

    fn apply_chat_template_with_encoding_and_controls(
        &self,
        messages: Vec<serde_json::Value>,
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
        control_spans: &[ControlSpan],
    ) -> Result<ChatTemplateOutput> {
        if matches!(self.renderer, Renderer::Jinja) && self.chat_template.marked() {
            return self.apply_marked_with_encoding(
                Cow::Owned(messages),
                params,
                assistant_prefix,
                control_spans,
            );
        }
        self.apply_with_encoding(Cow::Owned(messages), params, assistant_prefix)
    }

    fn chat_template_content_format(&self) -> ChatTemplateContentFormat {
        self.template_answers().content_format()
    }

    fn chat_template_content_format_for_request(
        &self,
        has_tools: bool,
    ) -> ChatTemplateContentFormat {
        self.template_answers().content_format_for_tools(has_tools)
    }

    fn rendered_message_order(&self, roles: &[&str], tools: Option<usize>) -> Option<Vec<usize>> {
        let has_tools = tools.is_some();
        let rewrites = match self.renderer {
            // The tools block `apply_jinja` hands one template as a system
            // message is one more message of the merge: the answer for a
            // request whose list holds a tool plays it at its place
            // (`deepseek_v31::rendered_message_order`). An empty list gets
            // no block (`deepseek_v31::messages_with_tools_block`), so the
            // template it picks answers alone.
            Renderer::Jinja if self.tools_block && tools.is_some_and(|count| count > 0) => {
                return deepseek_v31::rendered_message_order(&self.chat_template, roles);
            }
            Renderer::Jinja => return self.chat_template.rendered_message_order(roles, has_tools),
            Renderer::Glm53(_) => glm53::SYSTEM_REWRITES,
            // These renderers run no such rewrite: they merge nothing.
            Renderer::DeepseekV32
            | Renderer::DeepseekV4
            | Renderer::DeepseekV41(_)
            | Renderer::Inkling2 => return None,
        };
        let media_in_text = self.chat_template_content_format_for_request(has_tools)
            == ChatTemplateContentFormat::String;
        crate::chat_template::rendered_message_order(roles, rewrites, media_in_text)
    }

    fn rendered_tool_result_order(&self, turns: &[ToolTurn<'_>]) -> Option<Vec<usize>> {
        match self.renderer {
            Renderer::DeepseekV32 => deepseek_v32::rendered_tool_result_order(turns),
            Renderer::DeepseekV4 | Renderer::DeepseekV41(_) => tool_results_in_call_order(turns),
            _ => None,
        }
    }

    fn thinking_toggle(&self) -> ThinkingToggle {
        self.template_answers().thinking_toggle()
    }

    fn thinking_key_name(&self) -> Option<ThinkingKeyName> {
        self.template_answers().thinking_key_name()
    }

    fn native_reasoning_effort_values(&self) -> &'static [&'static str] {
        self.template_answers().native_reasoning_effort_values()
    }

    fn native_reasoning_effort_off_values(&self) -> &'static [&'static str] {
        self.template_answers().native_reasoning_effort_off_values()
    }

    fn think_in_prefill(&self) -> bool {
        self.template_answers().think_in_prefill()
    }

    fn prefill_opens_think_block(&self) -> bool {
        self.template_answers().prefill_opens_think_block()
    }

    /// The profile's, or the Jinja template's with the media handling resolved
    /// for this checkpoint.
    fn renderer_capabilities(&self) -> RendererCapabilities {
        self.template_answers()
            .renderer_capabilities(self.media_handling)
    }

    fn messages_thinking_overrides_effort(&self) -> bool {
        matches!(self.renderer, Renderer::DeepseekV41(_))
    }

    fn native_thinking_mode(
        &self,
        template_kwargs: Option<&HashMap<String, serde_json::Value>>,
        thinking: Option<bool>,
    ) -> Option<bool> {
        self.template_answers()
            .native_thinking_mode(template_kwargs, thinking)
    }

    fn template_reads(&self, name: &str) -> bool {
        self.template_answers().template_reads(name)
    }

    /// Refresh media handling and the tools block only after a replacement
    /// template compiles successfully.
    fn set_chat_template(&mut self, template: String) -> Result<()> {
        let glm_renderer = self
            .glm
            .as_ref()
            .and_then(|checkpoint| checkpoint.renderer(Some(&template)));
        let controls = self
            .structural_controls
            .then(|| self.core.added())
            .flatten();
        self.chat_template.replace_marked(template, controls)?;
        // Without the vocabulary file the new template is judged as the
        // checkpoint's own was at load: one that builds its control spellings
        // is marked, any other renders plain.
        let core = &self.core;
        if !self.structural_controls {
            let written = self.chat_template.mark_built_controls(
                &|text: &str| core.is_added(text),
                || core.added_entries(),
                || core.added(),
                &|| !core.matches_after_normalization(),
                &self.special_tokens,
            );
            self.kept = written.as_deref().and_then(|written| core.kept(written));
            if written.is_some() && self.special_tokens_marked.is_none() {
                self.special_tokens_marked =
                    Some(marks::marked_special_tokens(&self.special_tokens));
            }
        }
        if self.glm.is_some() {
            self.renderer = glm_renderer.map_or(Renderer::Jinja, Renderer::Glm53);
            self.profile = self.renderer.profile();
        }
        self.media_handling = self
            .glm
            .as_ref()
            .map_or_else(Default::default, |checkpoint| {
                checkpoint.media_handling(&self.chat_template, &self.special_tokens)
            });
        self.tools_block = self.deepseek_v31.is_some()
            && deepseek_v31::Checkpoint::renders_tools_block(&self.chat_template);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Renderer detection (config.json::architectures)
// ---------------------------------------------------------------------------
/// Inspect the sibling `config.json` to decide which chat-template renderer to
/// use. A missing or malformed file falls back to [`Renderer::Jinja`] without
/// erroring (debug-logged), preserving backward compatibility for every model
/// not in the architecture list. The architecture alone decides, as it does
/// in vLLM's and SGLang's servers: a checkpoint with the model's encoder
/// renders with it whatever chat template it carries or is given. GLM-5.3
/// is decided beside this, by its architecture and its active template.
/// `has_chat_template` (the checkpoint's configuration, a template file
/// beside it, or the operator's) only names the case worth a warning: the
/// DeepSeek V4 checkpoints ship no template, so a V4-architecture checkpoint
/// with one (`HuggingFaceTB/nanowhale-100m`, which writes DeepSeek-V3's turn
/// format) may have been trained on it.
fn detect_renderer_from_config(dir: &Path, has_chat_template: bool) -> Renderer {
    let path = dir.join("config.json");
    if !path.exists() {
        return Renderer::Jinja;
    }
    let content = match std::fs::read_to_string(&path) {
        Ok(c) => c,
        Err(err) => {
            debug!(?err, ?path, "config.json unreadable; using Jinja renderer");
            return Renderer::Jinja;
        }
    };
    let value: serde_json::Value = match serde_json::from_str(&content) {
        Ok(v) => v,
        Err(err) => {
            debug!(?err, ?path, "config.json malformed; using Jinja renderer");
            return Renderer::Jinja;
        }
    };
    let architectures = value.get("architectures").and_then(|v| v.as_array());
    let arch_strs: Vec<&str> = architectures
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    if arch_strs.contains(&"DeepseekV32ForCausalLM") {
        debug!(?path, "selected DeepseekV32 chat-template renderer");
        return Renderer::DeepseekV32;
    }
    // Checked before the V4 arm below: V4.1 ships its own architecture name,
    // but some checkpoints identify themselves only via `model_type`.
    let model_type = value.get("model_type").and_then(|v| v.as_str());
    // Looped checkpoints (`inkling2_loop`) render the same chats.
    if arch_strs.contains(&"Inkling2ForConditionalGeneration")
        || arch_strs.contains(&"Inkling2LoopForConditionalGeneration")
        || matches!(model_type, Some("inkling2" | "inkling2_loop"))
    {
        debug!(?path, "selected Inkling2 typed renderer");
        return Renderer::Inkling2;
    }
    if arch_strs.contains(&"DeepseekV41ForCausalLM") || model_type == Some("deepseek_v41") {
        let table = detect_dsv41_effort_table(dir);
        debug!(?path, ?table, "selected DeepseekV41 chat-template renderer");
        return Renderer::DeepseekV41(table);
    }
    if arch_strs.contains(&"DeepseekV4ForCausalLM") {
        if has_chat_template {
            warn!(
                ?path,
                "DeepseekV4 architecture with a chat template: the V4 encoder renders its \
                 prompts, not the template"
            );
        }
        debug!(?path, "selected DeepseekV4 chat-template renderer");
        return Renderer::DeepseekV4;
    }
    Renderer::Jinja
}

/// Pick the effort table of a V4.1 checkpoint from its shipped
/// `encoding/encoding.py` (`config.json` and `tokenizer_config.json` are the
/// same across the revisions). Without it (a tokenizer directory streamed
/// from a worker carries no `encoding/`), the rescaled table the checkpoint
/// carries today, which its chat template writes too.
fn detect_dsv41_effort_table(dir: &Path) -> deepseek_v41::EffortTable {
    match std::fs::read_to_string(dir.join("encoding").join("encoding.py")) {
        Ok(source) => deepseek_v41::EffortTable::detect_from_encoder_source(&source),
        Err(_) => deepseek_v41::EffortTable::Rescaled,
    }
}

// ---------------------------------------------------------------------------
// DeepSeek V3.2 / V4 dispatch shims
// ---------------------------------------------------------------------------
/// Derive the V3.2 thinking mode. The native encoder bypasses
/// `ChatTemplateState::apply`, so this is where the resolved thinking preference
/// is consumed. An explicit `template_kwargs["thinking"]` wins, then the
/// engine's `enable_thinking` alias; otherwise fall back to `params.thinking`
/// (resolved from `reasoning_effort` / Anthropic `ThinkingConfig`) — same
/// precedence as the Jinja path and as the gateway's parser arming. The
/// engine's tokenizer wrapper ORs the two keys; `thinking` wins here when both
/// are present, as it does in the parser arming and in the V4 shim, so the
/// prompt and the parser agree (a contradictory pair renders chat mode here
/// where the engine would think). Default off, matching the
/// `ThinkingKeyName::Thinking` / `DefaultOff` contract reported here.
fn derive_thinking_mode(params: &ChatTemplateParams) -> deepseek_v32::ThinkingMode {
    if explicit_thinking(params).unwrap_or(false) {
        deepseek_v32::ThinkingMode::Thinking
    } else {
        deepseek_v32::ThinkingMode::Chat
    }
}

/// Explicit thinking preference: the `thinking` kwarg, else its
/// `enable_thinking` alias ([`explicit_thinking_kwarg`]), else
/// `params.thinking`.
fn explicit_thinking(params: &ChatTemplateParams) -> Option<bool> {
    explicit_thinking_kwarg(params).or(params.thinking)
}

/// Per DeepSeek's encoding README, preserve all reasoning when request-level
/// `tools` are non-empty or a system message declares `tools`; otherwise drop
/// earlier reasoning. `deepseek_v32::render_into` enforces the same guard on
/// borrowed `request_tools`.
fn resolve_drop_thinking(
    messages: &[serde_json::Value],
    request_tools: Option<&[serde_json::Value]>,
) -> bool {
    request_tools.is_none_or(<[_]>::is_empty)
        && !messages.iter().any(|m| {
            m.get("role").and_then(|r| r.as_str()) == Some("system")
                && m.get("tools")
                    .and_then(|t| t.as_array())
                    .is_some_and(|arr| !arr.is_empty())
        })
}
/// The request's `response_format` (the gateway's `template_kwargs` entry) as
/// the DeepSeek V4 and V4.1 encoders read one: a JSON schema's own `schema`,
/// and, where `json_object_as_schema` holds (V4.1), `{"type": "json_object"}`
/// for a JSON object, as DeepSeek's API renders them. `None` for any other
/// format, which the output constraint enforces alone, and for a schema the
/// encoders would write nothing for (`{}`), so no message is added for it.
fn deepseek_response_format(
    params: &ChatTemplateParams,
    json_object_as_schema: bool,
) -> Option<serde_json::Value> {
    let format = params.template_kwargs?.get("response_format")?;
    let schema = match format.get("type")?.as_str()? {
        "json_object" if json_object_as_schema => serde_json::json!({ "type": "json_object" }),
        "json_schema" => format.get("json_schema")?.get("schema")?.clone(),
        _ => return None,
    };
    truthy(&schema).then_some(schema)
}

/// Attach `tools` and the request's `response_format` to a leading system
/// message (an empty one put first when needed), mirroring the wrapper step in
/// one engine's `tokenizers/deepseek_v32.py` and another engine's V4 serving
/// path, for `apply_deepseek_v4` (V3.2 does it inside `deepseek_v32::render_into`).
/// Returns `None` when no rewrite is needed so callers borrow the input slice.
fn inject_tools_and_response_format(
    messages: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    response_format: Option<serde_json::Value>,
) -> Option<Vec<serde_json::Value>> {
    let tools = tools.filter(|tools| !tools.is_empty());
    if tools.is_none() && response_format.is_none() {
        return None;
    }
    let mut owned: Vec<serde_json::Value> = messages.to_vec();
    let first_role = owned
        .first()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str());
    if first_role != Some("system") {
        owned.insert(0, serde_json::json!({ "role": "system", "content": "" }));
    }
    if let Some(obj) = owned[0].as_object_mut() {
        if let Some(tools) = tools {
            obj.insert("tools".into(), serde_json::Value::Array(tools.to_vec()));
        }
        if let Some(response_format) = response_format {
            obj.insert("response_format".into(), response_format);
        }
    }
    Some(owned)
}

fn apply_deepseek_v32_spans(
    messages: &[serde_json::Value],
    params: &ChatTemplateParams,
    prefix_reserve: usize,
) -> Result<(marks::SpanPrompt, bool)> {
    // Request tools ride on the leading system turn inside `render_spans`
    // without cloning; no request `response_format` because DeepSeek's API,
    // whose prompt that block follows, does not serve V3.2.
    let request_tools = params.tools.filter(|tools| !tools.is_empty());
    let thinking_mode = derive_thinking_mode(params);
    let encode_params = deepseek_v32::EncodeParams {
        add_default_bos_token: true,
        drop_thinking: resolve_drop_thinking(messages, request_tools),
    };
    deepseek_v32::render_spans(
        messages,
        request_tools,
        thinking_mode,
        &encode_params,
        prefix_reserve,
    )
    .map_err(|e| match e {
        deepseek_v32::DsEncodingError::InvalidToolMessages { index, context } => {
            Error::new(crate::chat_template::IndexedMessageError {
                prefix: "DeepSeek V3.2 encode failed",
                index,
                context,
            })
        }
        other => Error::msg(format!("DeepSeek V3.2 encode failed: {other}")),
    })
}
/// The V3.2 and V4 shims' explicit thinking toggle: `template_kwargs["thinking"]`,
/// else the engine's `enable_thinking` alias (the gateway reads the two keys
/// in the same order when it arms the reasoning parser, see
/// `renderer_capabilities`).
fn explicit_thinking_kwarg(params: &ChatTemplateParams) -> Option<bool> {
    let kwargs = params.template_kwargs?;
    kwargs
        .get("thinking")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| {
            kwargs
                .get("enable_thinking")
                .and_then(serde_json::Value::as_bool)
        })
}

/// DeepSeek V4 chat-template shim, rendering the prompt of the engine's own
/// server (its `tokenizers/deepseek_v4.py`) with the effort read as DeepSeek's
/// API reads it: thinking is on unless the request says otherwise, and a
/// thinking prompt carries the `high` effort unless `reasoning_effort` names
/// another level. A request's JSON schema (`response_format`) is written after the tools, and the
/// assistant headers where `deepseek_v4::opens_a_turn` puts them, as DeepSeek's API writes both.
///
/// The thinking mode mirrors the gateway's parser-arming precedence
/// (`resolve_thinking_pref` in `model_gateway/src/routers/grpc/utils/parsers.rs`),
/// so the rendered prompt and the arming decision agree on every request:
/// 1. an explicit `thinking` / `enable_thinking` kwarg decides;
/// 2. else the `reasoning_effort` kwarg: `"none"` switches thinking off (the
///    renderer's off word), any level keeps it on (any other value is
///    refused);
/// 3. else `params.thinking` (the gateway's projection of the typed
///    `thinking.type` toggle, else `Some(false)` for a `none`/`minimal`
///    effective `reasoning_effort`);
/// 4. else on ([`ThinkingToggle::DefaultOn`]).
///
/// `reasoning_effort` maps as DeepSeek's API maps it: `max` is the top level,
/// `low` and its compatibility name `minimal` the bottom one (which renders
/// no prefix), `high`, `medium`, `xhigh` and an absent value `high`, `ultra`
/// `max`, and any other value is refused (the engine instead reads `medium`
/// as the bottom level and any other string as `high`). Which text a level renders is
/// the table the engine's copy of the encoder carries for every V4
/// checkpoint, whatever the checkpoint's own `encoding/encoding_dsv4.py`
/// says: the engine never reads it, so neither does this renderer.
///
/// Deliberate divergence from the engine's Python renderer: there `reasoning_effort: "none"`
/// forces chat mode even over an explicit `thinking: true`. Here the explicit
/// toggle wins, because the gateway arms the reasoning parser from the
/// explicit toggle first, and rendering chat mode for that contradictory
/// input would have the armed parser swallow the whole answer as reasoning.
fn apply_deepseek_v4(
    messages: &[serde_json::Value],
    params: &ChatTemplateParams,
    appends_prefix: bool,
) -> Result<String> {
    // A developer message reaches the encoder as written, as the engine's
    // renderer hands it to its tokenizer wrapper (no developer-to-system
    // rewrite on this path): the encoder drops one before the last user turn
    // with the thinking and renders it as a user turn otherwise. The
    // request's tools ride on the system message the wrapper step attaches
    // them to. (The gateway's Responses path is unlike the chat path here: it
    // folds a developer item into the system prompt before any renderer sees
    // the conversation, so the drop is the chat path's alone.)
    // The request's JSON schema goes after the tools, as DeepSeek's API
    // writes it. A JSON object does not: the API answers one on V4 with a
    // sentence of its own rather than the encoder's block, so it writes
    // nothing here, as before.
    let owned = inject_tools_and_response_format(
        messages,
        params.tools,
        deepseek_response_format(params, false),
    );
    let msgs: &[serde_json::Value] = owned.as_deref().unwrap_or(messages);
    let drop_thinking = resolve_drop_thinking(msgs, None);
    // DeepSeek's API's reading: `none` is non-thinking mode, the encoder's
    // `low`, `high` and `max` are levels, and the names it accepts for
    // compatibility read as `minimal` -> `low`, `medium` and `xhigh` -> `high`,
    // `ultra` -> `max`. Any other value is refused, as the API refuses it.
    let effort_kwarg = params
        .template_kwargs
        .and_then(|k| k.get("reasoning_effort"))
        .filter(|value| !value.is_null());
    let (effort_mode, requested_effort) = match effort_kwarg.map(|v| (v, v.as_str())) {
        None => (None, None),
        Some((_, Some("none"))) => (Some(false), None),
        Some((_, Some("minimal" | "low"))) => (Some(true), Some(deepseek_v4::ReasoningEffort::Low)),
        Some((_, Some("medium" | "high" | "xhigh"))) => {
            (Some(true), Some(deepseek_v4::ReasoningEffort::High))
        }
        Some((_, Some("max" | "ultra"))) => (Some(true), Some(deepseek_v4::ReasoningEffort::Max)),
        Some((value, _)) => {
            return Err(Error::msg(format!(
                "DeepSeek V4 reasoning_effort invalid: {value}, should be one of none, \
                 minimal, low, medium, high, xhigh, max or ultra"
            )));
        }
    };
    let thinking_on = explicit_thinking_kwarg(params)
        .or(effort_mode)
        .or(params.thinking)
        .unwrap_or(true);
    let (thinking_mode, reasoning_effort) = if thinking_on {
        (
            deepseek_v32::ThinkingMode::Thinking,
            requested_effort.or(Some(deepseek_v4::ReasoningEffort::High)),
        )
    } else {
        (deepseek_v32::ThinkingMode::Chat, None)
    };
    let encode_params = deepseek_v4::EncodeParams {
        add_default_bos_token: true,
        drop_thinking,
        reasoning_effort,
    };
    // The engine's ending (no header after a final assistant message, none alone) stays under
    // `add_generation_prompt: false` and before a prefix the gateway appends in thinking mode,
    // where the header would open the thought around it (the API writes `<think></think>` first).
    let add_generation_prompt = params.add_generation_prompt
        && !(appends_prefix && thinking_mode == deepseek_v32::ThinkingMode::Thinking);
    let msgs = owned.map_or(Cow::Borrowed(messages), Cow::Owned);
    deepseek_v4::render_messages(msgs, thinking_mode, &encode_params, add_generation_prompt)
        .map_err(|e| Error::msg(format!("DeepSeek V4 encode failed: {e}")))
}

// ---------------------------------------------------------------------------
// DeepSeek V4.1 dispatch shim
// ---------------------------------------------------------------------------

/// A V4.1 boolean template kwarg (`thinking`, `drop_thinking`): `None` when
/// absent or JSON `null`; a present value that isn't a JSON boolean is an
/// error naming the key and the value. Unlike V3.2/V4's [`explicit_thinking`],
/// which silently ignores a wrongly typed value.
fn boolean_kwarg_v41(params: &ChatTemplateParams, key: &str) -> Result<Option<bool>> {
    match params.template_kwargs.and_then(|k| k.get(key)) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(Error::msg(format!(
            "DeepSeek V4.1: template_kwargs[\"{key}\"] must be a boolean, got {other}"
        ))),
    }
}

/// V4.1's explicit thinking toggle: `template_kwargs["thinking"]` (the key
/// this tokenizer reports through `thinking_key_name()`) or the engine's
/// `enable_thinking` alias, both read with the strict [`boolean_kwarg_v41`]
/// rule. The gateway reads the same two keys when it arms the reasoning
/// parser (`renderer_capabilities().enable_thinking_alias`), so the prompt
/// and the parser never disagree; both present and different is an error.
fn explicit_thinking_v41(params: &ChatTemplateParams) -> Result<Option<bool>> {
    let thinking = boolean_kwarg_v41(params, "thinking")?;
    let alias = boolean_kwarg_v41(params, "enable_thinking")?;
    match (thinking, alias) {
        (Some(a), Some(b)) if a != b => Err(Error::msg(format!(
            "DeepSeek V4.1: template_kwargs[\"thinking\"] = {a} and \
             template_kwargs[\"enable_thinking\"] = {b} disagree"
        ))),
        (Some(value), _) | (None, Some(value)) => Ok(Some(value)),
        (None, None) => Ok(None),
    }
}

/// Whether the conversation ends on an assistant message: the one shape the
/// native encoders write no generation header for (closed with EOS, or
/// continued); V4 writes one there when the request asks for it.
fn final_message_is_assistant(messages: &[serde_json::Value]) -> bool {
    messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("assistant")
}

/// Whether a render continues its final message natively: asked to, and the
/// final message is an assistant one (the only shape the V4.1 encoder
/// continues, as `wo_eos` on that message).
fn continues_final_assistant_message(
    messages: &[serde_json::Value],
    params: &ChatTemplateParams,
) -> bool {
    params.continue_final_message && final_message_is_assistant(messages)
}

/// DeepSeek V4.1 chat-template shim. Order: resolve `reasoning_effort` ->
/// resolve the thinking mode -> `drop_thinking` -> stamp `wo_eos` on a
/// trailing assistant message when `continue_final_message` asks -> encode,
/// the encoder rendering the request's tools on the first system message (the
/// engine's rule) and the request's response format after them, or, without
/// tools, on a system message at the very start (DeepSeek's API's rule).
///
/// `continue_final_message` with a trailing assistant message is the
/// encoder's `wo_eos` route (no EOS, no generation header). The gateway sends
/// it for a trailing assistant turn because
/// `renderer_capabilities().native_assistant_continuation` is declared, and
/// does not arm the reasoning parser for that shape: the message is rendered
/// past its `</think>`, so the completion starts in content mode.
/// `add_generation_prompt` is not read: the engine's own encoder reads neither
/// flag and writes the generation header whatever the request asked, so the
/// render reports the header it wrote (`ChatTemplateOutput::generation_prompt`)
/// and the gateway's reasoning decisions follow that rather than the request.
///
/// The shim reads the merged template kwargs, so an explicit
/// `chat_template_kwargs.reasoning_effort` wins over the projected top-level
/// `reasoning_effort` (SMG's global contract; the engine prefers the top-level
/// field — a divergence only on contradictory requests).
///
/// The thinking mode mirrors the gateway's parser-arming precedence
/// (`resolve_thinking_pref` in `model_gateway/src/routers/grpc/utils/parsers.rs`)
/// so the rendered prompt and the arming decision agree on every request
/// shape:
/// 1. an explicit `template_kwargs["thinking"]` boolean decides;
/// 2. else the `reasoning_effort` kwarg: `"none"` (DeepSeek's API's switch to
///    non-thinking mode) switches thinking off, and every other value it
///    takes switches it on: an effort name of
///    [`deepseek_v41::NATIVE_EFFORT_VALUES`] (`minimal` included, which the
///    API reads as `low`). An integer budget, which the checkpoint's encoder
///    reads, is refused as the API refuses it, whichever field carries it;
/// 3. else `params.thinking` (the gateway's projection of the typed
///    `thinking.type` toggle, else the protocol's reading of the effective
///    `reasoning_effort`);
/// 4. else on ([`ThinkingToggle::DefaultOn`]).
///
/// Deliberate divergence from the engine's Python renderer: there `reasoning_effort: "none"`
/// forces chat mode even over an explicit `thinking: true`. Here the explicit
/// toggle wins, because the gateway arms the reasoning parser from the
/// explicit toggle first, and rendering chat mode for that contradictory input
/// would have the armed parser swallow the whole answer as reasoning. The
/// switch value never reaches `parse_reasoning_effort` (which rejects it, as
/// the reference does) and leaves the effort unset, so a thinking-mode prompt
/// carries the default budget.
fn apply_deepseek_v41(
    mut messages: Cow<'_, [serde_json::Value]>,
    params: &ChatTemplateParams,
    effort_table: deepseek_v41::EffortTable,
) -> Result<crate::encoders::PromptScratchHold> {
    // A developer message reaches the encoder as written, as the engine's
    // renderer hands it to its tokenizer wrapper (no developer-to-system
    // rewrite on this path, see `apply_deepseek_v4`); the request's tools
    // go to the encoder as they stand, and it renders them on the first
    // system message. The request's response format goes to the encoder
    // too, which writes it as the `## Response Format:` block after the
    // tools on that same message, or, without tools, on a system message at
    // the very start, as DeepSeek's API renders it; the output constraint
    // still enforces it.
    let response_format = deepseek_response_format(params, true);

    let effort_kwarg = params
        .template_kwargs
        .and_then(|k| k.get("reasoning_effort"));
    let effort_name = effort_kwarg.and_then(serde_json::Value::as_str);
    // `"none"` is DeepSeek's API's switch to non-thinking mode, not a level.
    let effort_is_none = effort_name == Some("none");
    // DeepSeek's API takes an effort name alone: a JSON number, and the
    // string the gateway makes of a top-level one, is refused as the API
    // refuses it, though the checkpoint's encoder reads an integer as a budget.
    let reasoning_effort = match effort_kwarg {
        Some(value) if !effort_is_none && !value.is_null() => Some(
            value
                .as_str()
                .and_then(|_| deepseek_v41::parse_reasoning_effort(value).ok().flatten())
                .ok_or_else(|| {
                    Error::msg(format!(
                        "DeepSeek V4.1 reasoning_effort invalid: {value}, should be one of none, \
                         minimal, low, medium, high, xhigh, max or ultra"
                    ))
                })?,
        ),
        _ => None,
    };
    // The effort kwarg's opinion on the mode (step 2 above): `none` switches
    // thinking off and every name it takes switches it on. The gateway arms
    // the parser by the same rule (`native_effort_thinking` for a renderer
    // that declares its off word).
    let effort_mode = if effort_is_none {
        Some(false)
    } else {
        reasoning_effort.is_some().then_some(true)
    };
    let thinking_on = explicit_thinking_v41(params)?
        .or(effort_mode)
        .or(params.thinking)
        .unwrap_or(true);
    let thinking_mode = if thinking_on {
        deepseek_v32::ThinkingMode::Thinking
    } else {
        deepseek_v32::ThinkingMode::Chat
    };

    let drop_thinking = boolean_kwarg_v41(params, "drop_thinking")?.unwrap_or(true);

    // `continue_final_message` with a trailing assistant message reaches the
    // encoder as `wo_eos` on that message: no EOS, no generation header. That
    // is the only shape wired; `add_generation_prompt` alone is not read, as
    // the engine's own encoder reads neither flag: with any other shape the
    // generation header is written where the conversation takes one (V3.2
    // reads neither flag either; V4 reads `add_generation_prompt` alone).
    let continues_final_assistant_message = continues_final_assistant_message(&messages, params);
    if continues_final_assistant_message {
        if let Some(obj) = messages
            .to_mut()
            .last_mut()
            .and_then(serde_json::Value::as_object_mut)
        {
            obj.insert("wo_eos".into(), serde_json::Value::Bool(true));
        }
    }

    let encode_params = deepseek_v41::EncodeParams {
        add_default_bos_token: true,
        drop_thinking,
        reasoning_effort,
        effort_table,
    };
    deepseek_v41::render_messages(
        messages,
        params.tools,
        response_format,
        thinking_mode,
        &encode_params,
    )
    .map_err(|e| Error::msg(format!("DeepSeek V4.1 encode failed: {e}")))
}

#[cfg(test)]
mod tests;
