use rustc_hash::FxHashMap;
use tiktoken_rs::CoreBPE;
use tokenizers::{
    decoders::{
        byte_fallback::ByteFallback, byte_level::ByteLevel as ByteLevelDecoder, fuse::Fuse,
        sequence::Sequence as DecoderSequence, strip::Strip,
    },
    models::{
        bpe::{Merges, Vocab, BPE},
        wordlevel::WordLevel,
    },
    normalizers::{
        unicode::{NFC, NFD, NFKC},
        NormalizerWrapper, Prepend, Replace, Sequence as NormalizerSequence,
    },
    pre_tokenizers::{
        byte_level::ByteLevel as ByteLevelPreTokenizer,
        digits::Digits,
        metaspace::{Metaspace, PrependScheme},
        punctuation::Punctuation,
        sequence::Sequence,
        split::{Split, SplitPattern},
        PreTokenizerWrapper,
    },
    processors::{
        bert::BertProcessing,
        byte_level::ByteLevel as ByteLevelProcessor,
        sequence::Sequence as ProcessorSequence,
        template::{SpecialToken, TemplateProcessing},
        PostProcessorWrapper,
    },
    AddedToken, AddedVocabulary, DecoderWrapper, OffsetReferential, OffsetType, PreTokenizedString,
    PreTokenizer, SplitDelimiterBehavior, Tokenizer as HfTokenizer,
};
use unicode_normalization_alignments::{is_nfc_quick, IsNormalized};

use super::{
    sentencepiece::{CharSymbols, MERGE_SCRATCH_SYMBOLS, WORD_MARKER},
    short_pieces::{ShortPieceKey, ShortPieceTable, MIN_SLOTS},
    *,
};
use crate::{
    encode_path::{encode_fallbacks, EncodeFallbacks, EncodePath},
    huggingface::HuggingFaceTokenizer,
    kimi_k2_tokenizer::KIMI_K2_PATTERN,
    word_cache::Pairs,
};

const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const JOINED_LETTER_RUNS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";
const CL100K: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DIGITS: &str = r"\p{N}{1,3}";
const PUNCTUATION_RUNS: &str = r#"[\(\)\[\]\{\}]|([!"\#\$%\&'\*\+,\-\./:;<=>\?\\\^_`\|\~])\1*"#;

const LINE_BREAK_RUNS: &str = r"(?:\r?\n)+(?!\r?\n)";
const CJK: &str = "[一-龥぀-ゟ゠-ヿ]+";
const DEEPSEEK: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
const CASED: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const POSSESSIVE_CLITIC_CLASS: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
const CLITIC_CLASS: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s";
const JOINED_LETTERS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const NUMBER_GROUPS: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DIGIT_GROUPS: &str = r"\d{1,3}(?=(?:\d{3})*\b)";
const WIDE_DIGIT_GROUPS: &str = r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}";
const DIGIT_GROUP_HEAD: &str = r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)";
const DIGIT_GROUPS_FROM_THE_START: &str = r"\A\p{Nd}{3}|\G\p{Nd}{3}";
const SCRIPT_RUNS: &str = r"(?:[\u4E00-\u9FFF\u3040-\u309F\u30A0-\u30FF\u3400-\u4DBF\uf900-\uFAFF\uFF65-\uFF9F\u2F00-\u2FDF]+|[\u0E00-\u0E7F]+|[\u0E80-\u0EFF]+|[\u1780-\u17FF]+|[\u1000-\u109F\uAA60-\uAA7F\uA9E0-\uA9FF]+|[\uAC00-\uD7AF\u1100-\u11FF]+)";

const POOL: &[char] = &[
    'a',
    'b',
    'e',
    'd',
    'l',
    'm',
    'r',
    's',
    't',
    'v',
    'A',
    'E',
    'L',
    'S',
    'T',
    'Z',
    'ſ',
    'ß',
    'é',
    'Ö',
    'ǅ',
    'ʰ',
    'ª',
    '0',
    '1',
    '9',
    '٣',
    '๒',
    '²',
    '½',
    ' ',
    '\t',
    '\n',
    '\r',
    '\u{0B}',
    '\u{85}',
    '\u{A0}',
    '\u{2003}',
    '\u{3000}',
    '\'',
    '"',
    ',',
    '.',
    '-',
    '/',
    '_',
    '~',
    '[',
    ']',
    '\\',
    '^',
    '`',
    '{',
    '|',
    '}',
    '<',
    '>',
    '!',
    '(',
    ')',
    '€',
    '→',
    '¿',
    '«',
    '…',
    '、',
    '\u{2E43}',
    '\u{166D}',
    '\u{301}',
    '\u{93E}',
    '\u{E31}',
    '\u{E48}',
    '\u{9BE}',
    'ก',
    'ข',
    'ा',
    'क',
    'ب',
    'я',
    'Я',
    'α',
    'Ω',
    '中',
    '文',
    '龥',
    'あ',
    'ん',
    'ア',
    'ー',
    '한',
    '😀',
    '👍',
    '\u{1F3FD}',
    '\u{200D}',
    '\u{FE0F}',
    '\u{FFFD}',
    '\u{0}',
    '\u{7F}',
];

pub(super) fn pseudo_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn random_text(state: &mut u64, len: usize, added: &[&str]) -> String {
    let mut text = String::new();
    for _ in 0..len {
        let roll = pseudo_random(state);
        if !added.is_empty() && roll.is_multiple_of(11) {
            let token = added[(roll / 11) as usize % added.len()];
            if roll.is_multiple_of(3) {
                let half = token
                    .char_indices()
                    .nth(token.chars().count() / 2)
                    .map_or(token.len(), |(i, _)| i);
                text.push_str(&token[..half]);
            } else {
                text.push_str(token);
            }
        } else {
            text.push(POOL[(roll % POOL.len() as u64) as usize]);
        }
    }
    text
}

fn model(state: &mut u64, ignore_merges: bool) -> BPE {
    let alphabet: Vec<char> = {
        let table = bytes_char();
        let mut chars: Vec<char> = table.to_vec();
        chars.sort_unstable();
        chars
    };
    let mut vocab = Vocab::default();
    for ch in &alphabet {
        let next = vocab.len() as u32;
        vocab.insert(ch.to_string(), next);
    }
    let mut merges = Merges::new();
    let table = bytes_char();
    let corpus = random_text(state, 4000, &[]);
    let mapped: String = corpus.bytes().map(|b| table[usize::from(b)]).collect();
    let chars: Vec<char> = mapped.chars().collect();
    let mut seen = std::collections::HashSet::new();
    for pair in chars.windows(2) {
        let (a, b) = (pair[0].to_string(), pair[1].to_string());
        if a == " " || b == " " || !seen.insert((a.clone(), b.clone())) {
            continue;
        }
        let merged = format!("{a}{b}");
        if vocab.contains_key(&merged) {
            continue;
        }
        let next = vocab.len() as u32;
        vocab.insert(merged, next);
        merges.push((a, b));
        if merges.len() >= 600 {
            break;
        }
    }
    for (a, b) in [
        ("Ġt", "h"),
        ("Ġth", "e"),
        ("ĠT", "he"),
        ("Ã", "©"),
        ("ð", "Ł"),
    ] {
        if vocab.contains_key(a) && vocab.contains_key(b) {
            let merged = format!("{a}{b}");
            if !vocab.contains_key(&merged) {
                let next = vocab.len() as u32;
                vocab.insert(merged, next);
                merges.push((a.to_string(), b.to_string()));
            }
        }
    }
    BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(ignore_merges)
        .build()
        .expect("bpe")
}

fn split(pattern: &str, behavior: SplitDelimiterBehavior, invert: bool) -> PreTokenizerWrapper {
    PreTokenizerWrapper::Split(
        Split::new(SplitPattern::Regex(pattern.to_owned()), behavior, invert).expect("split"),
    )
}

fn byte_level(use_regex: bool) -> PreTokenizerWrapper {
    PreTokenizerWrapper::ByteLevel(
        ByteLevelPreTokenizer::default()
            .add_prefix_space(false)
            .use_regex(use_regex),
    )
}

struct Shape {
    name: &'static str,
    normalizer: Normalizer,
    pre_tokenizers: Vec<PreTokenizerWrapper>,
    ignore_merges: bool,
    special: &'static [&'static str],
    added: &'static [(&'static str, bool)],
    stripped: &'static [(&'static str, bool, bool, bool)],
}

fn shapes() -> Vec<Shape> {
    vec![
        Shape {
            name: "qwen3.5",
            normalizer: Normalizer::Nfc,
            pre_tokenizers: vec![
                split(QWEN35, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &[
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<think>",
                "</think>",
            ],
            added: &[("<tool_call>", false), ("</tool_call>", false)],
            stripped: &[],
        },
        Shape {
            name: "cl100k-ignore-merges",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(CL100K, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: true,
            special: &["<|endoftext|>", "[gMASK]", "<sop>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "three-splits",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(DIGITS, SplitDelimiterBehavior::Isolated, false),
                split(CJK, SplitDelimiterBehavior::Isolated, false),
                split(DEEPSEEK, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &[
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜User｜>",
            ],
            added: &[("<｜tool▁call▁begin｜>", true), ("<｜fim▁hole｜>", true)],
            stripped: &[],
        },
        Shape {
            name: "inverted-removed",
            normalizer: Normalizer::Nfc,
            pre_tokenizers: vec![
                split(CASED, SplitDelimiterBehavior::Removed, true),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|im_start|>", "<|im_end|>", "[e~[", "]~b]"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "removed-literal",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Split(
                    Split::new(
                        SplitPattern::String(" ".to_owned()),
                        SplitDelimiterBehavior::Removed,
                        false,
                    )
                    .expect("split"),
                ),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "byte-level-regex",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![byte_level(true)],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "nfc-then-joined-letter-runs",
            normalizer: Normalizer::Nfc,
            pre_tokenizers: vec![
                split(JOINED_LETTER_RUNS, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["[|endofturn|]", "[|tool|]"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "merged-line-breaks-then-cl100k",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(
                    LINE_BREAK_RUNS,
                    SplitDelimiterBehavior::MergedWithNext,
                    false,
                ),
                split(CL100K, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|fim_prefix|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "merged-line-breaks-then-cl100k-then-digits-over-the-image",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(
                    LINE_BREAK_RUNS,
                    SplitDelimiterBehavior::MergedWithNext,
                    false,
                ),
                split(CL100K, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
                PreTokenizerWrapper::Digits(Digits::new(false)),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|fim_prefix|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "possessive-clitic-class",
            normalizer: Normalizer::Nfc,
            pre_tokenizers: vec![
                split(
                    POSSESSIVE_CLITIC_CLASS,
                    SplitDelimiterBehavior::Isolated,
                    false,
                ),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &[
                "<|startoftext|>",
                "<|endoftext|>",
                "[gMASK]",
                "<|role_end|>",
            ],
            added: &[("<tool_call>", false), ("<think>", false)],
            stripped: &[],
        },
        Shape {
            name: "clitic-class",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(CLITIC_CLASS, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: true,
            special: &[
                "<|startoftext|>",
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
            ],
            added: &[("<think>", false), ("<|tool_call_start|>", false)],
            stripped: &[],
        },
        Shape {
            name: "digits-then-byte-level-regex",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Digits(Digits::new(true)),
                byte_level(true),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "nfkc-digits-then-byte-level-regex",
            normalizer: Normalizer::Nfkc,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Digits(Digits::new(true)),
                byte_level(true),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            added: &[("\u{FB01}le", true), ("<tool_call>", false)],
            stripped: &[],
        },
        Shape {
            name: "digit-runs-then-anchored-digit-stages",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Digits(Digits::new(false)),
                split(WIDE_DIGIT_GROUPS, SplitDelimiterBehavior::Isolated, false),
                split(DIGIT_GROUP_HEAD, SplitDelimiterBehavior::Isolated, false),
                split(
                    DIGIT_GROUPS_FROM_THE_START,
                    SplitDelimiterBehavior::Isolated,
                    false,
                ),
                split(SCRIPT_RUNS, SplitDelimiterBehavior::Isolated, false),
                split(DEEPSEEK, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            added: &[("<think>", false)],
            stripped: &[],
        },
        Shape {
            name: "punctuation-runs-then-a-split-after-the-map",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Punctuation(Punctuation::new(
                    SplitDelimiterBehavior::Contiguous,
                )),
                split(TEKKEN, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
                split("[0-9]", SplitDelimiterBehavior::Isolated, false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "end-anchored-splits",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(r"[\r\n]", SplitDelimiterBehavior::Isolated, false),
                split(r"\s?[A-Za-z]+", SplitDelimiterBehavior::Isolated, false),
                split(r"\s?[!-/:-~]+", SplitDelimiterBehavior::Isolated, false),
                split(r"\s+$", SplitDelimiterBehavior::Isolated, false),
                split(CJK, SplitDelimiterBehavior::Isolated, false),
                PreTokenizerWrapper::Digits(Digits::new(true)),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "number-groups-in-the-cased-template",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(NUMBER_GROUPS, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            added: &[("<think>", false)],
            stripped: &[],
        },
        Shape {
            name: "digit-groups-then-cased-template",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(DIGIT_GROUPS, SplitDelimiterBehavior::Isolated, false),
                split(CASED, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "removed-literal-then-digits-then-byte-level-regex",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Split(
                    Split::new(
                        SplitPattern::String("-".to_owned()),
                        SplitDelimiterBehavior::Removed,
                        false,
                    )
                    .expect("split"),
                ),
                PreTokenizerWrapper::Digits(Digits::new(true)),
                byte_level(true),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[("<tool_call>", false)],
            stripped: &[],
        },
        Shape {
            name: "repeated-punctuation-then-digits-then-byte-level-regex",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(PUNCTUATION_RUNS, SplitDelimiterBehavior::Isolated, false),
                PreTokenizerWrapper::Digits(Digits::new(true)),
                byte_level(true),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "digit-runs",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Digits(Digits::new(false)),
                split(CL100K, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "joined-letters",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(JOINED_LETTERS, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|begin_of_text|>", "<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "punctuation-each-then-byte-level-regex",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Punctuation(Punctuation::new(
                    SplitDelimiterBehavior::Isolated,
                )),
                byte_level(true),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "punctuation-then-byte-level-regex-then-digits",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Punctuation(Punctuation::new(
                    SplitDelimiterBehavior::Contiguous,
                )),
                byte_level(true),
                PreTokenizerWrapper::Digits(Digits::new(true)),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "punctuation-then-byte-level-regex-then-digit-runs-then-threes",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                PreTokenizerWrapper::Punctuation(Punctuation::new(
                    SplitDelimiterBehavior::Contiguous,
                )),
                byte_level(true),
                PreTokenizerWrapper::Digits(Digits::new(false)),
                split("[0-9][0-9][0-9]", SplitDelimiterBehavior::Isolated, false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[],
            stripped: &[],
        },
        Shape {
            name: "normalized-words",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(CL100K, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            added: &[
                ("foo bar", true),
                ("### Instruction", true),
                ("<tool_call>", false),
            ],
            stripped: &[],
        },
        Shape {
            name: "stripped-sentinels",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(CL100K, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &["<|endoftext|>"],
            added: &[("<think>", false)],
            stripped: &[
                ("<|end|>", false, true, true),
                ("<|user|>", false, true, false),
                ("<|dummy_0|>", true, true, false),
            ],
        },
    ]
}

fn tokenizer_of(shape: &Shape, state: &mut u64) -> HfTokenizer {
    let mut tokenizer = HfTokenizer::new(model(state, shape.ignore_merges));
    let normalizer = match shape.normalizer {
        Normalizer::None => None,
        Normalizer::Nfc => Some(NormalizerWrapper::NFC(NFC)),
        Normalizer::Nfkc => Some(NormalizerWrapper::NFKC(NFKC)),
    };
    tokenizer.with_normalizer(normalizer).expect("normalizer");
    let pre = if shape.pre_tokenizers.len() == 1 {
        shape.pre_tokenizers[0].clone()
    } else {
        PreTokenizerWrapper::Sequence(Sequence::new(shape.pre_tokenizers.clone()))
    };
    tokenizer.with_pre_tokenizer(Some(pre));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    tokenizer.with_post_processor(Some(ByteLevelProcessor::default().trim_offsets(false)));
    tokenizer
        .add_special_tokens(shape.special.iter().map(|s| AddedToken::from(*s, true)))
        .expect("special tokens");
    tokenizer
        .add_tokens(
            shape
                .added
                .iter()
                .map(|(s, normalized)| AddedToken::from(*s, false).normalized(*normalized))
                .chain(shape.stripped.iter().map(|(s, lstrip, rstrip, special)| {
                    AddedToken::from(*s, *special)
                        .lstrip(*lstrip)
                        .rstrip(*rstrip)
                })),
        )
        .expect("added tokens");
    tokenizer
}

fn seeded(tokenizer: &HfTokenizer) -> NativeEncoder {
    let mut native = NativeEncoder::from_tokenizer(tokenizer).expect("native path");
    native.seed_vocabulary(tokenizer.get_model(), None, None);
    native
}

#[test]
fn every_shape_gets_a_native_path() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer);
        assert!(
            native.is_ok(),
            "{}: {:?}",
            shape.name,
            native.as_ref().err()
        );
        let expected_stages = shape
            .pre_tokenizers
            .iter()
            .filter(|p| {
                matches!(
                    p,
                    PreTokenizerWrapper::Split(_)
                        | PreTokenizerWrapper::Digits(_)
                        | PreTokenizerWrapper::Punctuation(_)
                ) || matches!(p, PreTokenizerWrapper::ByteLevel(byte_level) if byte_level.use_regex)
            })
            .count();
        assert_eq!(
            native.expect("native").stages.len(),
            expected_stages,
            "{}",
            shape.name
        );
    }
}

#[test]
fn a_byte_without_a_token_leaves_its_pieces_to_the_model() {
    let mut state = 0xB17E_0000_0000_0001u64;
    let shape = &shapes()[0];
    let mut tokenizer = tokenizer_of(shape, &mut state);
    let gone = bytes_char()[0x0B].to_string();
    let mut model = serde_json::to_value(tokenizer.get_model()).expect("the model as JSON");
    let vocab = model["vocab"].as_object_mut().expect("the vocabulary");
    assert!(vocab.remove(&gone).is_some(), "the byte's token was there");
    let merges = model["merges"].as_array_mut().expect("the merges");
    merges.retain(|merge| match merge {
        Value::Array(pair) => pair.iter().all(|part| part.as_str() != Some(&gone)),
        Value::String(line) => line.split(' ').all(|part| part != gone),
        _ => true,
    });
    // Read back from text: the model's reader borrows its strings.
    let model = serde_json::to_string(&model).expect("the model as text");
    tokenizer.with_model(serde_json::from_str::<BPE>(&model).expect("a model without it"));
    let native = seeded(&tokenizer);
    assert!(native
        .merges
        .as_ref()
        .is_some_and(|table| table.lacks_a_token_for(b"\x0b")));
    for text in [
        "plain words here",
        "a\u{b}b",
        " \u{b} \u{b}\u{b}x",
        "tabs\tand\u{b}more words",
    ] {
        let reference = tokenizer
            .encode(text, false)
            .expect("encode")
            .get_ids()
            .to_vec();
        let ids = native
            .encode(Some(tokenizer.get_model()), text, false)
            .unwrap_or_else(|fallback| panic!("declined {text:?} as {fallback:?}"));
        assert_eq!(ids, reference, "{text:?}");
    }
}

#[test]
fn shapes_outside_the_path_are_declined() {
    let mut state = 0x1234_5678_9ABC_DEF1u64;
    let base = &shapes()[0];
    let declined = |tokenizer: &HfTokenizer| {
        NativeEncoder::from_tokenizer(tokenizer)
            .expect_err("declined")
            .to_string()
    };
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(QWEN35, SplitDelimiterBehavior::Isolated, false),
        PreTokenizerWrapper::ByteLevel(ByteLevelPreTokenizer::default().add_prefix_space(true)),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        "the pre-tokenizer has no ByteLevel without a prefix space"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::NFD(NFD)))
        .expect("normalizer");
    assert_eq!(
        declined(&tokenizer),
        "normalizer NFD (only NFC, NFKC or none)"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(QWEN35, SplitDelimiterBehavior::MergedWithPrevious, false),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        "Split behavior Some(\"MergedWithPrevious\") with invert Some(false) (only Isolated, \
             Removed, Removed inverted, or MergedWithNext)"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        PreTokenizerWrapper::Punctuation(Punctuation::new(SplitDelimiterBehavior::Removed)),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        "Punctuation behavior Some(\"Removed\") (only Isolated or Contiguous)"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer
        .add_special_tokens([AddedToken::from("<pad>", true).single_word(true)])
        .expect("special token");
    assert_eq!(
        declined(&tokenizer),
        "added token \"<pad>\" with single_word, or without content"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer
        .add_special_tokens([AddedToken::from("<pad>", true).lstrip(true).rstrip(true)])
        .expect("special token");
    assert!(NativeEncoder::from_tokenizer(&tokenizer).is_ok());
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(r"\w+|\s+", SplitDelimiterBehavior::Isolated, false),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        r"a split pattern outside the supported regex subset: \w+|\s+"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(
            DIGIT_GROUPS_FROM_THE_START,
            SplitDelimiterBehavior::Isolated,
            false,
        ),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        r"a first split pattern anchored to its text (\A, \z or \G)"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        PreTokenizerWrapper::Digits(Digits::new(false)),
        split(
            r"\A[a-z]+|\G\p{Nd}{3}",
            SplitDelimiterBehavior::Isolated,
            false,
        ),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        r"a split pattern anchored to its text (\A, \z or \G) over more than decimal digits"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(
            r"\p{Nd}{1,2}(?=\p{Nd}{3}+\z)",
            SplitDelimiterBehavior::Isolated,
            false,
        ),
        split(DEEPSEEK, SplitDelimiterBehavior::Isolated, false),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        r"a first split pattern anchored to its text (\A, \z or \G)"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(r"[a-z]+", SplitDelimiterBehavior::Isolated, false),
        split(DIGIT_GROUP_HEAD, SplitDelimiterBehavior::Isolated, false),
        split(DEEPSEEK, SplitDelimiterBehavior::Isolated, false),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        r"a split pattern anchored to its text (\A, \z or \G) without a Digits split before it"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(
            r"[a]+(?![ ][b])| [a-z]+",
            SplitDelimiterBehavior::Isolated,
            false,
        ),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        r"a split pattern outside the supported regex subset: [a]+(?![ ][b])| [a-z]+"
    );
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_post_processor(Some(BertProcessing::new(
        ("[SEP]".to_owned(), 1),
        ("[CLS]".to_owned(), 2),
    )));
    assert_eq!(
        declined(&tokenizer),
        "post-processor BertProcessing (only ByteLevel, TemplateProcessing or none)"
    );
    let tokenizer = HfTokenizer::new(WordLevel::default());
    assert_eq!(declined(&tokenizer), "the model is not BPE");
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(None::<PreTokenizerWrapper>);
    assert_eq!(
        declined(&tokenizer),
        "no pre-tokenizer (the path needs a ByteLevel without a prefix space)"
    );
}

/// `unicode::DIGIT` must lie inside `unicode::STD_NUMERIC`; the two tables regenerate on different
/// triggers.
#[test]
fn every_engine_decimal_digit_is_numeric() {
    for &(lo, hi) in unicode::DIGIT {
        for code in lo..=hi {
            let c = char::from_u32(code).expect("a scalar value");
            assert!(c.is_numeric(), "U+{code:04X}");
        }
    }
}

#[test]
fn the_digits_stage_holds_what_is_numeric_accepts() {
    let stage = NativeEncoder::split_stage(&serde_json::json!(
        {"type": "Digits", "individual_digits": true}
    ))
    .expect("the digits stage");
    let mut text = String::new();
    for code in 0..=0x10FFFFu32 {
        let Some(c) = char::from_u32(code) else {
            continue;
        };
        text.clear();
        text.push(c);
        let native = stage.pattern.find_iter(&text).next() == Some((0, text.len()));
        assert_eq!(native, c.is_numeric(), "U+{code:04X}");
    }
}

#[test]
fn digits_the_engine_table_lacks_are_cut_apart_before_a_merge_across_them() {
    let mut state = 0xD161_7000_0000_0001u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "digits-then-byte-level-regex")
        .expect("the shape");
    let mut tokenizer = tokenizer_of(&shape, &mut state);
    let table = bytes_char();
    let mut vocab = Vocab::default();
    let mut alphabet: Vec<char> = table.to_vec();
    alphabet.sort_unstable();
    for ch in alphabet {
        let id = vocab.len() as u32;
        vocab.insert(ch.to_string(), id);
    }
    let (a, b) = (table[0xA0].to_string(), table[0xF0].to_string());
    let id = vocab.len() as u32;
    vocab.insert(format!("{a}{b}"), id);
    let merges: Merges = vec![(a, b)];
    tokenizer.with_model(
        BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .expect("bpe"),
    );
    let native = seeded(&tokenizer);
    for text in [
        "\u{11DE0}\u{11DE1}",
        "x\u{11DE0}\u{11DE1}y",
        "\u{11DE0} \u{11DE1}",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            native.encode(Some(tokenizer.get_model()), text, false),
            Ok(reference.get_ids().to_vec()),
            "{text:?}"
        );
    }
}

#[test]
fn the_punctuation_stage_holds_what_the_reference_cuts_on() {
    let stage = NativeEncoder::split_stage(&serde_json::json!(
        {"type": "Punctuation", "behavior": "Isolated"}
    ))
    .expect("the punctuation stage");
    let reference = Punctuation::new(SplitDelimiterBehavior::Isolated);
    let edges = unicode::PUNCTUATION
        .iter()
        .copied()
        .chain(
            unicode::REFERENCE_PUNCTUATION
                .iter()
                .map(|&(start, end)| (u32::from(start), u32::from(end))),
        )
        .flat_map(|(start, end)| [start.saturating_sub(1), start, end, end + 1])
        .filter(|&code| code > 0xFFFF);
    let mut text = String::new();
    for code in (0..=0xFFFFu32).chain(edges) {
        let Some(c) = char::from_u32(code) else {
            continue;
        };
        text.clear();
        text.push(c);
        let native = stage.pattern.find_iter(&text).next() == Some((0, text.len()));
        let mut split = PreTokenizedString::from(format!("a{c}a").as_str());
        reference.pre_tokenize(&mut split).expect("the reference");
        let cuts = split
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .len()
            == 3;
        assert_eq!(native, cuts, "U+{code:04X}");
    }
}

#[test]
fn stripped_added_tokens_take_their_whitespace_as_tokenizers_does() {
    let mut state = 0x57A1_57A1_0000_0001u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "stripped-sentinels")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let id = |s: &str| tokenizer.token_to_id(s).expect("an added token");
    let ids = |s: &str| {
        tokenizer
            .encode(s, false)
            .expect("tokenizers encodes")
            .get_ids()
            .to_vec()
    };
    let cases: [(&str, Vec<u32>); 7] = [
        (
            "a <|end|> b",
            [ids("a "), vec![id("<|end|>")], ids("b")].concat(),
        ),
        (
            "a \u{3000}<|dummy_0|>\t\n b",
            [ids("a"), vec![id("<|dummy_0|>")], ids("b")].concat(),
        ),
        (
            "<|end|> \u{A0}<|dummy_0|> x",
            [vec![id("<|end|>"), id("<|dummy_0|>")], ids("x")].concat(),
        ),
        (" <|dummy_0|> ", vec![id("<|dummy_0|>")]),
        ("<|end|>", vec![id("<|end|>")]),
        (
            "a <think> b",
            [ids("a "), vec![id("<think>")], ids(" b")].concat(),
        ),
        (
            "x <|user|><|end|>  <|user|>",
            [
                ids("x "),
                vec![id("<|user|>"), id("<|end|>"), id("<|user|>")],
            ]
            .concat(),
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(ids(text), expected, "the reference on {text:?}");
        assert_eq!(
            native.encode(Some(model), text, false),
            Ok(expected),
            "{text:?}"
        );
    }
}

/// The library's matcher panics when a neighbour's whitespace runs past a whitespace token under
/// `lstrip`, so there is no reference to compare against.
#[test]
fn a_whitespace_token_inside_a_neighbors_whitespace_emits_no_id() {
    let mut state = 0x57A1_57A1_0000_0002u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "stripped-sentinels")
        .expect("the shape");
    let shape = Shape {
        name: "stripped-sentinels-with-a-space",
        stripped: &[
            ("<|user|>", false, true, false),
            ("\u{2003}", true, false, false),
        ],
        ..shape
    };
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let id = |s: &str| tokenizer.token_to_id(s).expect("an added token");
    let ids = |s: &str| {
        tokenizer
            .encode(s, false)
            .expect("tokenizers encodes")
            .get_ids()
            .to_vec()
    };
    let cases: [(&str, Vec<u32>); 2] = [
        ("<|user|>\u{2003}", vec![id("<|user|>")]),
        (
            "x\u{2003}y",
            [ids("x"), vec![id("\u{2003}")], ids("y")].concat(),
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(ids(text), expected, "the reference on {text:?}");
        assert_eq!(
            native.encode(Some(model), text, false),
            Ok(expected),
            "{text:?}"
        );
    }
    assert_eq!(
        native.encode(Some(model), "<|user|>\u{2003} \u{2003}x", false),
        Ok([vec![id("<|user|>")], ids("x")].concat())
    );
}

#[test]
fn compatibility_characters_spell_out_under_nfkc_as_the_library_does() {
    let mut state = 0x4E46_4B43_0000_0001u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "nfkc-digits-then-byte-level-regex")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    for text in [
        "\u{FB01}ne \u{BD} \u{2460} \u{FF2B} \u{1E9B} \u{212A}",
        "\u{FF28}\u{FF49}\u{3000}\u{FF57}\u{FF4F}\u{FF52}\u{FF4C}\u{FF44} \u{B2}\u{B3}",
        "plain ascii, 123 and \u{6F22}\u{5B57}",
        "e\u{301}\u{FB01}",
        "<|im_start|>\u{FB01}<|im_end|>",
        "file \u{FB01}le <tool_call>\u{FB01}le profile",
        "\u{FB01}LE <tool_call>file<|im_end|>",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            native.encode(Some(tokenizer.get_model()), text, false),
            Ok(reference.get_ids().to_vec()),
            "{text:?}"
        );
    }
}

#[test]
fn the_cut_check_keeps_its_span_lists_in_the_threads_scratch() {
    let mut state = 0x5C5C_A11A_0000_0002u64;
    let shape = Shape {
        name: "prose-for-the-cut-check",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(r"\s", SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let prose = "the pool cuts a long text at a space before a letter ".repeat(2_000);
    assert!(native.cut_spans.get().is_none());
    let cut = native.stable_cut(&prose, PARALLEL_CHUNK_BYTES);
    assert!(cut.is_some());
    let room = |native: &NativeEncoder| -> Vec<usize> {
        native
            .cut_spans
            .get()
            .expect("this thread's scratch")
            .borrow()
            .iter()
            .map(Vec::capacity)
            .collect()
    };
    let grown = room(&native);
    assert!(grown.iter().all(|&slots| slots > 0), "{grown:?}");
    assert_eq!(native.stable_cut(&prose, PARALLEL_CHUNK_BYTES), cut);
    assert_eq!(room(&native), grown);
    assert!(
        native.piece_cache.get().is_none(),
        "the search gave the thread a cache"
    );
}

#[test]
fn a_blob_grows_the_cut_checks_lists_past_the_cap_and_the_search_gives_them_back() {
    let mut state = 0x5C5C_A11A_0000_0003u64;
    let shape = Shape {
        name: "digits-and-prose-for-the-cut-check",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(r"[0-9,]|\s", SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let prose = "the pool cuts a long text at a space before a letter ".repeat(600);
    let blob: String = (0..7_000).map(|i| format!("{},", i % 1_000)).collect();
    let text = format!("{prose}{blob} {prose}");
    assert!(prose.len() < PARALLEL_CHUNK_BYTES && prose.len() + blob.len() > PARALLEL_CHUNK_BYTES);
    let room = |native: &NativeEncoder| -> Vec<usize> {
        native
            .cut_spans
            .get()
            .expect("this thread's scratch")
            .borrow()
            .iter()
            .map(Vec::capacity)
            .collect()
    };
    let cut = native.stable_cut(&text, PARALLEL_CHUNK_BYTES);
    assert_eq!(cut, Some(prose.len() + blob.len()));
    let given_back = room(&native);
    assert!(
        given_back[0] == 0 && given_back[1] == 0 && given_back[2] <= CUT_SPANS_KEPT,
        "{given_back:?}"
    );
    assert!(native.stable_cut(&prose, 0).is_some());
    let grown = room(&native);
    assert!(
        grown
            .iter()
            .all(|&slots| slots > 0 && slots <= CUT_SPANS_KEPT),
        "{grown:?}"
    );
    assert!(native.stable_cut(&prose, 0).is_some());
    assert_eq!(room(&native), grown);
}

#[test]
fn an_end_anchored_chain_keeps_a_long_text_whole() {
    let mut state = 0xE4DA_4C40_0000_0001u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "end-anchored-splits")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    assert!(native.end_anchored);
    let text = long_text(&mut state, &[], 2 * PARALLEL_MIN_BYTES) + "the end   ";
    assert_eq!(native.stable_cut(&text, PARALLEL_CHUNK_BYTES), None);
    let reference = tokenizer.encode(text.as_str(), false).expect("encode");
    for parallel in [false, true] {
        assert_eq!(
            native.encode_with(Some(tokenizer.get_model()), &text, parallel, false),
            Ok(reference.get_ids().to_vec()),
            "parallel {parallel}"
        );
    }
}

#[test]
fn a_stage_after_the_byte_level_reads_the_image() {
    let mut state = 0x1A6E_0000_0000_0001u64;
    for name in [
        "punctuation-then-byte-level-regex-then-digits",
        "punctuation-then-byte-level-regex-then-digit-runs-then-threes",
    ] {
        let shape = shapes()
            .into_iter()
            .find(|shape| shape.name == name)
            .expect("the shape");
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = seeded(&tokenizer);
        assert_eq!(native.mapped_from, Some(2), "{name}");
        for text in [
            "x\u{BC}y",
            "a\u{B2}b\u{B3}c",
            "\u{B9}\u{B2}\u{B3}",
            "1\u{BD}2",
            "\u{4E32}",
            "\u{4E39}\u{4E3C}",
            "price 1234 units",
            "abc12345678def",
            "a\u{B2} 123 \u{BC}",
            "\u{E52}\u{E53}",
            "tab\there",
            "x, y; 1,234.5 (\u{BE})!",
            "<|endoftext|>\u{BC}<|endoftext|>",
        ] {
            let reference = tokenizer.encode(text, false).expect("encode");
            for parallel in [false, true] {
                assert_eq!(
                    native.encode_with(Some(tokenizer.get_model()), text, parallel, false),
                    Ok(reference.get_ids().to_vec()),
                    "{name}: {text:?} parallel {parallel}"
                );
            }
        }
        let text = long_text(&mut state, &[], 2 * PARALLEL_MIN_BYTES);
        assert_eq!(
            native.stable_cut(&text, PARALLEL_CHUNK_BYTES),
            None,
            "{name}"
        );
        let reference = tokenizer.encode(text.as_str(), false).expect("encode");
        for parallel in [false, true] {
            assert_eq!(
                native.encode_with(Some(tokenizer.get_model()), &text, parallel, false),
                Ok(reference.get_ids().to_vec()),
                "{name}: parallel {parallel}"
            );
        }
    }
    let base = &shapes()[0];
    for (pattern, behavior, invert, anchored) in [
        (r"\p{N}", SplitDelimiterBehavior::Isolated, false, false),
        (r"[a-z]+$", SplitDelimiterBehavior::Isolated, false, true),
        (r"\p{N}", SplitDelimiterBehavior::Removed, false, false),
        (r"\p{N}", SplitDelimiterBehavior::Removed, true, false),
    ] {
        let mut tokenizer = tokenizer_of(base, &mut state);
        tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
            byte_level(false),
            split(pattern, behavior, invert),
        ]))));
        let native = seeded(&tokenizer);
        assert_eq!(
            native.mapped_from,
            Some(0),
            "{pattern} {behavior:?} {invert}"
        );
        assert_eq!(
            native.end_anchored, anchored,
            "{pattern} {behavior:?} {invert}"
        );
        for text in [
            "abc\ndef",
            "x\u{B2}\n",
            "abc",
            "ab1c2 d\u{BD}e",
            "x\u{BC}y\n\n",
            "\u{4E32}\n\u{4E39}",
            "12 ab\nAB cd",
            "tab\there\n",
            "\n",
            "",
        ] {
            let reference = tokenizer.encode(text, false).expect("encode");
            for parallel in [false, true] {
                assert_eq!(
                    native.encode_with(Some(tokenizer.get_model()), text, parallel, false),
                    Ok(reference.get_ids().to_vec()),
                    "{pattern} {behavior:?} {invert}: {text:?} parallel {parallel}"
                );
            }
        }
    }

    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        byte_level(false),
        PreTokenizerWrapper::Digits(Digits::new(false)),
        split(DIGIT_GROUP_HEAD, SplitDelimiterBehavior::Isolated, false),
        split(
            DIGIT_GROUPS_FROM_THE_START,
            SplitDelimiterBehavior::Isolated,
            false,
        ),
    ]))));
    let native = seeded(&tokenizer);
    assert_eq!(native.mapped_from, Some(0));
    let from = native.mapped_from.expect("the map");
    let table = bytes_char();
    let pre_tokenizer = tokenizer.get_pre_tokenizer().expect("the pre-tokenizer");
    let mut image = String::new();
    for text in [
        "12345\u{4E32}678901",
        "1234567\u{B2}890",
        "\u{B9}2345",
        "1234567",
        "12 345\n6789",
    ] {
        let mut split = PreTokenizedString::from(text);
        pre_tokenizer
            .pre_tokenize(&mut split)
            .expect("the reference");
        let theirs: Vec<String> = split
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(piece, _, _)| piece.to_owned())
            .collect();
        let mut ours = Vec::new();
        native.staged_pieces_mapping(from, text, &mut image, |raw: &[u8]| {
            ours.push(
                raw.iter()
                    .map(|&b| table[usize::from(b)])
                    .collect::<String>(),
            );
        });
        assert!(theirs.len() >= 2, "{text:?} is cut");
        assert_eq!(
            ours, theirs,
            "anchored digit stages: the pieces of {text:?}"
        );
        let reference = tokenizer.encode(text, false).expect("encode");
        for parallel in [false, true] {
            assert_eq!(
                native.encode_with(Some(tokenizer.get_model()), text, parallel, false),
                Ok(reference.get_ids().to_vec()),
                "anchored digit stages: {text:?} parallel {parallel}"
            );
        }
    }
}

#[test]
fn digit_groups_are_cut_from_the_end_of_a_run_as_the_library_does() {
    let mut state = 0xD161_7C40_0000_0001u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "digit-groups-then-cased-template")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    let mut texts: Vec<String> = [
        "1234 ",
        "123456",
        "1234abc",
        "12,345,678.90",
        "1 000 000",
        "\u{663}\u{664}\u{665}\u{666} ",
        "1\u{2460}",
        "x1_",
        "99\n",
        "7",
        "2026-11-12",
        "abc1234",
        "123\u{200D}x",
        "123_456",
        "a 1000000 b",
        "\u{663}\u{664}\u{665}\u{666}\u{667}\u{668}\u{669} \u{661}\u{662}\u{663}",
        "3.14159265358979",
    ]
    .iter()
    .map(|text| (*text).to_owned())
    .collect();
    let runs: String = (1..=12)
        .map(|n| format!("{} {}a {}_ ", "9".repeat(n), "8".repeat(n), "7".repeat(n)))
        .collect();
    texts.push(runs.clone());
    texts.push(runs.repeat(1 + 2 * PARALLEL_MIN_BYTES / runs.len()));
    for text in &texts {
        let reference = tokenizer.encode(text.as_str(), false).expect("encode");
        for parallel in [false, true] {
            assert_eq!(
                native.encode_with(Some(tokenizer.get_model()), text, parallel, false),
                Ok(reference.get_ids().to_vec()),
                "{text:?} parallel {parallel}"
            );
        }
    }
}

#[test]
fn a_removed_split_drops_its_matches_as_the_library_does() {
    let mut state = 0x5245_4D4F_5645_4401u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "removed-literal-then-digits-then-byte-level-regex")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    for text in [
        "the-final--countdown",
        "-lead and trail-",
        "---",
        "a-1-b 22-33\n-<tool_call>-x",
        "<|endoftext|>-",
        "no match at all",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            native.encode(Some(tokenizer.get_model()), text, false),
            Ok(reference.get_ids().to_vec()),
            "{text:?}"
        );
    }
}

#[test]
fn a_joined_letter_run_encodes_as_the_library_does() {
    let mut state = 0x4A4F_494E_4544_5201u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "nfc-then-joined-letter-runs")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    for text in [
        "hello world",
        "hello  world",
        "h\u{e9}llo w\u{f6}rld, c\u{327}a va",
        "ab\u{301} c\u{301}d a \u{301}b",
        "x1 y2 z 33 words",
        "one two\nthree four",
        "[|endofturn|] a b [|tool|]c d",
        "it's a dog's life",
        "no",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            native.encode(Some(tokenizer.get_model()), text, false),
            Ok(reference.get_ids().to_vec()),
            "{text:?}"
        );
    }
}

#[test]
fn a_space_joined_run_is_never_cut_by_the_pool() {
    let mut state = 0x4A4F_494E_4544_5203u64;
    let one_run = format!("a{}", " b".repeat(40_000));
    let prose = {
        let words = "lorem ipsum dolor sit amet ".repeat(4_000);
        format!("{words}word, then more {words}end")
    };
    let double_space = format!("{}  b{}", "c".repeat(31_767), " b".repeat(20_000));
    let newline_space = format!("{}\n b{}", "c".repeat(32_000), " b".repeat(20_000));
    let period_prose = "lorem ipsum dolor sit amet consectetur.  ".repeat(3_000);
    let indented = "    lorem ipsum dolor sit amet\n".repeat(4_000);
    let digit_space = format!("{}1 b{}", "c".repeat(31_000), " b".repeat(20_000));
    let comma_space = format!("{}, b{}", "c".repeat(31_000), " b".repeat(20_000));
    let prefix_run = format!("{}x {}", "z".repeat(31_767), "a ".repeat(20_000));
    let prefix_opt = format!(
        "{}x {}c {}",
        "z".repeat(31_767),
        "a".repeat(230),
        "a ".repeat(20_000)
    );
    let letter_space = "abc ".repeat(20_000);
    let long_alternative = format!("{}{}", "z".repeat(31_768), " a".repeat(20_000));
    let lookahead_at_the_end = format!("! {} ", "a".repeat(1_000)).repeat(120);
    for (index, pattern) in [
        r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+| \p{L}",
        r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+| ?\p{L}+|\s+",
        JOINED_LETTER_RUNS,
        r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}+ ?| ?\p{L}+|\s+",
        r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|[^\s\p{L}\p{N}]+ ?| ?\p{L}+|\s+",
        r"x (?:ab*(?: ab*)*)+| a[ a]{998}| (?:ab*(?: ab*)*)+",
        r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+| ?\p{L}+|\p{N}? |\s+",
        r" [ ac]{999}|x? a+|(?:ab*(?: ab*)*)+",
        r"\p{L}+ ?| ?\p{L}+|\s+",
        r" [ a]{1999}| [ a]{999}| a",
        r" a{1000}(?!\s)|a+",
    ]
    .into_iter()
    .enumerate()
    {
        let shape = Shape {
            name: "space-joined-run",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![
                split(pattern, SplitDelimiterBehavior::Isolated, false),
                byte_level(false),
            ],
            ignore_merges: false,
            special: &[],
            added: &[],
            stripped: &[],
        };
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
        for text in [
            one_run.as_str(),
            prose.as_str(),
            double_space.as_str(),
            newline_space.as_str(),
            period_prose.as_str(),
            indented.as_str(),
            digit_space.as_str(),
            comma_space.as_str(),
            prefix_run.as_str(),
            prefix_opt.as_str(),
            letter_space.as_str(),
            long_alternative.as_str(),
            lookahead_at_the_end.as_str(),
        ] {
            let whole: Vec<String> = {
                let mut out = Vec::new();
                native.staged_pieces(text, |piece| out.push(piece.to_owned()));
                out
            };
            let mut chunked = Vec::new();
            let units = native.units(text, true, true);
            for unit in units.as_slice() {
                let Segment::Text(chunk) = unit else {
                    panic!("no added tokens in this text");
                };
                native.staged_pieces(chunk, |piece| chunked.push(piece.to_owned()));
            }
            assert_eq!(chunked, whole, "pattern {index}: a cut split a piece");
            let pooled = native
                .encode_with(Some(tokenizer.get_model()), text, true, false)
                .expect("pooled");
            let serial = native
                .encode_with(Some(tokenizer.get_model()), text, false, false)
                .expect("serial");
            assert_eq!(pooled, serial, "pattern {index}: the pool changed the ids");
            let reference = tokenizer
                .encode(text, false)
                .expect("encode")
                .get_ids()
                .to_vec();
            assert_eq!(pooled, reference, "pattern {index}: against the reference");
        }
    }
}

#[test]
fn a_cut_window_begins_where_a_whitespace_run_begins_under_a_fixed_count_alternative() {
    let text = format!(
        "{}{}{} b{}",
        "z".repeat(32_067),
        " ".repeat(601),
        "a".repeat(100),
        "z".repeat(40_000)
    );
    for (index, (pattern, behavior)) in [
        (r"\s{2}| a{100}(?!\s)| b", SplitDelimiterBehavior::Removed),
        (
            r"\s{2}| a{100}(?!\s)| b|\s+",
            SplitDelimiterBehavior::Isolated,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut state = 0x4649_5845_4432_5553u64;
        let shape = Shape {
            name: "fixed-count-whitespace",
            normalizer: Normalizer::None,
            pre_tokenizers: vec![split(pattern, behavior, false), byte_level(false)],
            ignore_merges: false,
            special: &[],
            added: &[],
            stripped: &[],
        };
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
        let whole: Vec<String> = {
            let mut out = Vec::new();
            native.staged_pieces(&text, |piece| out.push(piece.to_owned()));
            out
        };
        let mut chunked = Vec::new();
        let units = native.units(&text, true, true);
        for unit in units.as_slice() {
            let Segment::Text(chunk) = unit else {
                panic!("no added tokens in this text");
            };
            native.staged_pieces(chunk, |piece| chunked.push(piece.to_owned()));
        }
        assert_eq!(chunked, whole, "case {index}: a cut split a piece");
        let pooled = native
            .encode_with(Some(tokenizer.get_model()), &text, true, false)
            .expect("pooled");
        let serial = native
            .encode_with(Some(tokenizer.get_model()), &text, false, false)
            .expect("serial");
        assert_eq!(pooled, serial, "case {index}: the pool changed the ids");
        let reference = tokenizer
            .encode(text.as_str(), false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert_eq!(pooled, reference, "case {index}: against the reference");
    }
}

#[test]
fn a_whitespace_run_past_a_chunk_before_a_candidate_refuses_the_cut() {
    let mut state = 0x5245_4143_4852_554Eu64;
    let shape = Shape {
        name: "long-whitespace",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(r"\s", SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let spaces = PARALLEL_CHUNK_BYTES + CUT_CHECK_REACH;
    let text = format!("{}a b{}", " ".repeat(spaces), "z".repeat(40_000));
    assert_eq!(
        native.window_start(&text, spaces + 1),
        None,
        "a window begun at the text's start, the whole run inside it"
    );
    let units = native.units(&text, true, true);
    assert_eq!(units.as_slice().len(), 1, "the text stays one unit");
    let pooled = native
        .encode_with(Some(tokenizer.get_model()), &text, true, false)
        .expect("pooled");
    let serial = native
        .encode_with(Some(tokenizer.get_model()), &text, false, false)
        .expect("serial");
    assert_eq!(pooled, serial, "the pool changed the ids");
    let reference = tokenizer
        .encode(text.as_str(), false)
        .expect("encode")
        .get_ids()
        .to_vec();
    assert_eq!(pooled, reference, "against the reference");
    let run = CUT_CHECK_REACH / 2;
    let within = format!(
        "{}{}a b{}",
        "z".repeat(40_000),
        " ".repeat(run),
        "z".repeat(40_000)
    );
    assert_eq!(
        native.window_start(&within, 40_000 + run + 1),
        Some(40_000),
        "a run within a chunk: the window begins at its start"
    );
}

#[test]
fn a_space_free_stretch_past_a_chunk_around_a_candidate_refuses_the_cut() {
    let mut state = 0x5354_5245_5443_4821u64;
    let line_breaks = Shape {
        name: "long-line-breaks",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(r"\s", SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let tokenizer = tokenizer_of(&line_breaks, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let stretch = PARALLEL_CHUNK_BYTES + CUT_CHECK_REACH;
    let before = format!("{}a b{}", "\n".repeat(stretch), "z".repeat(40_000));
    assert_eq!(
        native.window_start(&before, stretch + 1),
        None,
        "a window begun at the text's start, the stretch inside it"
    );
    let after = format!("{}a b{}", "z".repeat(40_000), "\n".repeat(stretch));
    assert_eq!(
        native.window_end(&after, 40_001),
        None,
        "a window ended at the text's end, the stretch inside it"
    );
    for text in [&before, &after] {
        let units = native.units(text, true, true);
        assert_eq!(units.as_slice().len(), 1, "the text stays one unit");
        let pooled = native
            .encode_with(Some(tokenizer.get_model()), text, true, false)
            .expect("pooled");
        let serial = native
            .encode_with(Some(tokenizer.get_model()), text, false, false)
            .expect("serial");
        assert_eq!(pooled, serial, "the pool changed the ids");
        let reference = tokenizer
            .encode(text.as_str(), false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert_eq!(pooled, reference, "against the reference");
    }
    let digits = Shape {
        name: "long-digits",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(r"\p{N}", SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let tokenizer = tokenizer_of(&digits, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let text = format!("{}a b{}", "1".repeat(stretch), "z".repeat(40_000));
    assert_eq!(
        native.window_start(&text, stretch + 1),
        None,
        "digits: a window begun at the text's start"
    );
    let run = PARALLEL_CHUNK_BYTES / 2;
    let within = format!(
        "{} {}a b{}",
        "z".repeat(40_000),
        "\n".repeat(run),
        "z".repeat(40_000)
    );
    assert_eq!(
        native.window_start(&within, 40_000 + run + 2),
        Some(40_000),
        "a stretch within a chunk: the window begins at the space before it"
    );
}

#[test]
fn a_space_free_stretch_longer_than_a_chunk_keeps_the_cuts_of_the_prose_after_it() {
    let mut state = 0x5441_494C_4355_5453u64;
    let shape = Shape {
        name: "stretch-then-prose",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(r"\s", SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let stretch = "\n".repeat(PARALLEL_CHUNK_BYTES + CUT_CHECK_REACH);
    let prose = "the pool cuts a long text at a space before a letter ".repeat(2_000);
    for text in [
        format!("{stretch}{prose}"),
        format!("{}{stretch}{prose}", &prose[..40_000]),
    ] {
        let units = native.units(&text, true, true);
        let longest = units
            .as_slice()
            .iter()
            .map(|unit| match unit {
                Segment::Text(text) => text.len(),
                Segment::Added(_) => 0,
            })
            .max()
            .unwrap_or(0);
        assert!(
            units.as_slice().len() > 1 && longest <= 3 * PARALLEL_CHUNK_BYTES,
            "{} units, the longest {longest} bytes: the stretch ended the cutting",
            units.as_slice().len()
        );
        let pooled = native
            .encode_with(Some(tokenizer.get_model()), &text, true, false)
            .expect("pooled");
        let serial = native
            .encode_with(Some(tokenizer.get_model()), &text, false, false)
            .expect("serial");
        assert_eq!(pooled, serial, "the pool changed the ids");
        let reference = tokenizer
            .encode(text.as_str(), false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert_eq!(pooled, reference, "against the reference");
    }
}

#[test]
fn a_later_stage_runs_over_the_earlier_stage_pieces_of_the_cut_window() {
    let mut state = 0x5354_4147_4544_0001u64;
    let cases: [(Vec<PreTokenizerWrapper>, String); 4] = [
        (
            vec![
                split("aa", SplitDelimiterBehavior::Isolated, false),
                split(r" [ a]{999}", SplitDelimiterBehavior::Isolated, false),
            ],
            format!(
                "{}{}  aa{}z {}",
                "z".repeat(31_768),
                " a".repeat(115),
                " a".repeat(883),
                "z".repeat(40_000)
            ),
        ),
        (
            vec![
                split(r"[ a]{999}", SplitDelimiterBehavior::Isolated, false),
                split(" a", SplitDelimiterBehavior::Isolated, false),
            ],
            format!(
                "{}{}z {}",
                "z".repeat(31_968),
                " a".repeat(1_000),
                "z".repeat(40_000)
            ),
        ),
        (
            vec![
                split(
                    r"[a-z]+ [a-z]+|[0-9]+",
                    SplitDelimiterBehavior::Isolated,
                    false,
                ),
                split(r" ?[a-z]+", SplitDelimiterBehavior::Isolated, false),
            ],
            "12ab cd ef. ".repeat(8_000),
        ),
        (
            vec![split(
                r"[a-z]+ ?[a-z]*",
                SplitDelimiterBehavior::Removed,
                false,
            )],
            "12ab cd. ".repeat(10_000),
        ),
    ];
    for (index, (splits, text)) in cases.into_iter().enumerate() {
        let mut pre_tokenizers = splits;
        pre_tokenizers.push(byte_level(false));
        let shape = Shape {
            name: "stacked-stages",
            normalizer: Normalizer::None,
            pre_tokenizers,
            ignore_merges: false,
            special: &[],
            added: &[],
            stripped: &[],
        };
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
        let whole: Vec<String> = {
            let mut out = Vec::new();
            native.staged_pieces(&text, |piece| out.push(piece.to_owned()));
            out
        };
        let mut chunked = Vec::new();
        for unit in native.units(&text, true, true).as_slice() {
            let Segment::Text(chunk) = unit else {
                panic!("no added tokens in this text");
            };
            native.staged_pieces(chunk, |piece| chunked.push(piece.to_owned()));
        }
        assert_eq!(chunked, whole, "case {index}: a cut split a piece");
        let pooled = native
            .encode_with(Some(tokenizer.get_model()), &text, true, false)
            .expect("pooled");
        let serial = native
            .encode_with(Some(tokenizer.get_model()), &text, false, false)
            .expect("serial");
        assert_eq!(pooled, serial, "case {index}: the pool changed the ids");
        let reference = tokenizer
            .encode(text.as_str(), false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert_eq!(pooled, reference, "case {index}: against the reference");
    }
}

#[test]
fn sparse_spaces_keep_the_pool_cuts_without_a_joined_run() {
    let mut state = 0x5350_4152_5345_0001u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "cl100k-ignore-merges")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let text = format!("{} ", "x".repeat(2_099)).repeat(48);
    let units = native.units(&text, true, true);
    assert!(
        units.as_slice().len() > 1,
        "{} unit: the sparse spaces lost the cuts",
        units.as_slice().len()
    );
    let pooled = native
        .encode_with(Some(tokenizer.get_model()), &text, true, false)
        .expect("pooled");
    let serial = native
        .encode_with(Some(tokenizer.get_model()), &text, false, false)
        .expect("serial");
    assert_eq!(pooled, serial, "the pool changed the ids");
    let reference = tokenizer
        .encode(text.as_str(), false)
        .expect("encode")
        .get_ids()
        .to_vec();
    assert_eq!(pooled, reference, "against the reference");
}

#[test]
fn a_merged_with_next_split_glues_each_match_to_the_text_after_it() {
    let mut state = 0x4D45_5247_4544_4E01u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "merged-line-breaks-then-cl100k")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    for text in [
        "one\ntwo\r\nthree\rfour",
        "\n\nlead and trail\n",
        "\r\n\r\n\n",
        "\r",
        "a\n1\r\nb 22\n\n33 <|fim_prefix|>\nx",
        "<|endoftext|>\r\n",
        "    indented\n\tcode\n\n",
        "no break at all",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            native.encode(Some(tokenizer.get_model()), text, false),
            Ok(reference.get_ids().to_vec()),
            "{text:?}"
        );
    }
}

#[test]
fn number_groups_are_cut_from_the_end_of_a_run_as_the_library_does() {
    let mut state = 0x9E5F_0A2B_0000_0003u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "number-groups-in-the-cased-template")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    let mut texts: Vec<String> = [
        "1234 ",
        "123456",
        "1234abc",
        "12,345,678.90",
        "1 000 000",
        "x\u{B2}\u{B3}\u{B9}\u{2070}",
        "\u{2160}\u{2161}\u{2162}\u{2163}\u{2164} ",
        "1\u{B2}3\u{BD}",
        "\u{2460}\u{2461}",
        "\u{663}\u{664}\u{665}\u{666} ",
        "\u{663}\u{664}\u{665}\u{666}\u{667}\u{668}\u{669} \u{661}\u{662}\u{663}",
        "1\u{2460}",
        "x1_",
        "99\n",
        "7",
        "007",
        "2026-11-12",
        "v1.2.3",
        "abc1234",
        "Hello2World 3rdPlace",
        "123\u{200D}x",
        "123_456",
        "a 1000000 b",
        "3.14159265358979",
        "\u{BD}\u{BD}\u{BD}\u{BD} \u{2167}\u{2168}",
    ]
    .iter()
    .map(|text| (*text).to_owned())
    .collect();
    let runs: String = (1..=12)
        .map(|n| {
            format!(
                "{} {}a {}_ {}\u{B2} ",
                "9".repeat(n),
                "8".repeat(n),
                "7".repeat(n),
                "\u{2461}".repeat(n)
            )
        })
        .collect();
    texts.push(runs.clone());
    texts.push(runs.repeat(1 + 2 * PARALLEL_MIN_BYTES / runs.len()));
    for text in &texts {
        let reference = tokenizer.encode(text.as_str(), false).expect("encode");
        for parallel in [false, true] {
            assert_eq!(
                native.encode_with(Some(tokenizer.get_model()), text, parallel, false),
                Ok(reference.get_ids().to_vec()),
                "{text:?} parallel {parallel}"
            );
        }
    }
}

#[test]
fn a_batch_takes_the_direct_path_input_by_input() {
    use crate::traits::{Encoder, Encoding};
    let mut state = 0x5A5A_1234_5678_9ABCu64;
    for shape in shapes() {
        let tokenizer = HuggingFaceTokenizer::from_tokenizer(tokenizer_of(&shape, &mut state));
        let added: Vec<&str> = shape.special.to_vec();
        let mut texts: Vec<String> = (0..8)
            .map(|round| random_text(&mut state, 1 + round * 5, &added))
            .collect();
        if shape.normalizer != Normalizer::None {
            texts.insert(texts.len() / 2, "e\u{301}\u{FB01}".to_string());
        }
        let inputs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let batch = tokenizer.encode_batch(&inputs, false).expect(shape.name);
        assert_eq!(batch.len(), inputs.len(), "{}", shape.name);
        for (input, encoding) in inputs.iter().zip(&batch) {
            let single = tokenizer.encode(input, false).expect("encode");
            assert_eq!(
                encoding.token_ids(),
                single.token_ids(),
                "{}: {input:?}",
                shape.name
            );
            assert!(
                matches!(encoding, Encoding::Plain(_)),
                "{}: the batch left the direct path for {input:?}",
                shape.name
            );
        }
    }
}

fn long_text(state: &mut u64, added: &[&str], bytes: usize) -> String {
    let mut text = String::with_capacity(bytes + 64);
    while text.len() < bytes {
        let words = 1 + (pseudo_random(state) % 12) as usize;
        text.push_str(&random_text(state, words, added));
        text.push(' ');
        text.push_str(
            ["word", "Wort", "parole", "palabra", "slovo"][(pseudo_random(state) % 5) as usize],
        );
        if pseudo_random(state).is_multiple_of(7) {
            text.push_str(" 12345 ");
        }
    }
    text
}

#[test]
fn anchored_digit_stages_cut_digit_runs_as_the_library_does() {
    let mut state = 0xA11C_0DE5_0000_0001u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "digit-runs-then-anchored-digit-stages")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let model = tokenizer.get_model();
    let reference = |text: &str| {
        tokenizer
            .encode(text, false)
            .expect("encode")
            .get_ids()
            .to_vec()
    };
    let digits = "0123456789".repeat(160);
    let mut long = String::new();
    for len in [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 509, 510, 511, 512, 513, 1019, 1020, 1021, 1022,
        1531,
    ] {
        let run = &digits[..len];
        let arabic = "\u{663}".repeat(len);
        for text in [
            run.to_owned(),
            format!("total {run} units"),
            format!("{run}\n{run}"),
            format!("x{run}, {run}."),
            format!("{run}\u{B2} {arabic}"),
            format!("{arabic}\u{2460}{run}"),
        ] {
            assert_eq!(
                native.encode(Some(model), &text, false),
                Ok(reference(&text)),
                "{len} digits in {:?}",
                &text[..text.len().min(32)]
            );
            long.push_str(&text);
            long.push_str(" word ");
        }
    }
    while long.len() < 4 * PARALLEL_CHUNK_BYTES {
        long.push_str(&long_text(&mut state, &[], PARALLEL_CHUNK_BYTES));
        long.push_str(&digits[..1 + (pseudo_random(&mut state) % 1100) as usize]);
    }
    let units = native.units(&long, true, true);
    assert!(
        units.as_slice().len() > 2,
        "{} units",
        units.as_slice().len()
    );
    let pooled = native
        .encode_with(Some(model), &long, true, false)
        .expect("pooled");
    let serial = native
        .encode_with(Some(model), &long, false, false)
        .expect("serial");
    assert_eq!(pooled, serial, "the pool changed the ids");
    assert_eq!(pooled, reference(&long), "against the reference");
}

#[test]
fn a_long_text_encodes_the_same_on_the_pool_as_in_one_piece() {
    let mut state = 0x5A5A_1234_5678_9ABCu64;
    let pools = [3, 7].map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
    });
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
        let added: Vec<&str> = shape
            .special
            .iter()
            .copied()
            .chain(shape.added.iter().map(|(s, _)| *s))
            .chain(shape.stripped.iter().map(|(s, _, _, _)| *s))
            .collect();
        let mut compared = 0;
        for round in 0..3 {
            let text = if round < 2 {
                long_text(&mut state, &added, 3 * PARALLEL_MIN_BYTES)
            } else {
                let piece = long_text(&mut state, &[], 3 * PARALLEL_MIN_BYTES / 8);
                [piece.as_str(); 3].join(&format!(" {} ", added.first().unwrap_or(&"")))
            };
            let units = native.units(&text, true, true).as_slice().len();
            assert!(
                units >= 4,
                "{}: {units} units for {} bytes",
                shape.name,
                text.len()
            );
            assert!(
                round < 2 || units < 7,
                "{}: {units} units, every thread has its own",
                shape.name
            );
            let pooled = native
                .encode_with(Some(tokenizer.get_model()), &text, true, false)
                .expect("pooled");
            let serial = native
                .encode_with(Some(tokenizer.get_model()), &text, false, false)
                .expect("serial");
            compared += 1;
            assert_eq!(pooled, serial, "{}: the pool changed the ids", shape.name);
            for pool in &pools {
                for ids in pool.broadcast(|_| {
                    native.encode_with(Some(tokenizer.get_model()), &text, true, false)
                }) {
                    assert_eq!(
                        ids.expect("pooled"),
                        serial,
                        "{}: {} callers at once",
                        shape.name,
                        pool.current_num_threads()
                    );
                }
            }
            let reference = tokenizer
                .encode(text.as_str(), false)
                .expect("encode")
                .get_ids()
                .to_vec();
            assert_eq!(pooled, reference, "{}: against the reference", shape.name);
        }
        assert!(
            compared >= 2,
            "{}: {compared} long texts compared",
            shape.name
        );
    }
}

#[test]
fn a_pool_thread_takes_its_own_unit_of_a_long_text_first() {
    use std::sync::{Barrier, Mutex};
    let tokenizer = tokenizer_of(&shapes()[0], &mut 0x5A5A_1234_5678_9ABC);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let model = tokenizer.get_model();
    let text = "xy ".repeat(24 << 10) + "я";
    assert_eq!(native.units(&text, true, true).as_slice().len(), 2);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("pool");
    let (met, reading) = (Barrier::new(2), Mutex::new(()));
    let last_was_ascii = pool.broadcast(|context| {
        if context.index() == 0 {
            met.wait();
            // Waits until thread 1 has encoded, so this thread takes no unit of the text.
            drop(reading.lock());
            return false;
        }
        let _held = reading.lock();
        met.wait();
        let ids = native.encode_with(Some(model), &text, true, false);
        ids.expect("pooled");
        native.thread_piece_cache().borrow().unit_ascii
    });
    assert!(last_was_ascii[1], "thread 1 read the second unit first");
}

#[test]
fn added_tokens_are_found_where_the_unanchored_search_finds_them() {
    let sets: [(&[&str], bool); 8] = [
        (&["<a>", "<ab>", "<abc>", "<|x|>", "<"], false),
        (&["<a>", "<ab>", "/t", "[b]"], true),
        (&["<a>", "ed", "eda"], true),
        (&["aaaab", "c"], false),
        (
            &[
                "<a>",
                "<ab>",
                "<abc>",
                "<\u{FF5C}x\u{FF5C}>",
                "<\u{FF5C}xy\u{FF5C}>",
                "\u{FF5C}x\u{FF5C}",
                "</t>",
                "<t>",
            ],
            true,
        ),
        (&["\u{FF5C}x\u{FF5C}", "\u{FF0C}", "\u{4E2D}\u{6587}"], true),
        (
            &[
                "\t\t",
                "\t\t\t",
                "\n\n",
                "\n\n\n",
                "<a>",
                "[b]",
                "\u{2581}\u{2581}",
                "\u{2581}\u{2581}\u{2581}",
            ],
            true,
        ),
        (
            &["<a>", "\u{4E2D}", "\u{0416}a", "\u{00E9}", "e\u{FF5C}"],
            true,
        ),
    ];
    let parts = [
        "<a>",
        "<ab>",
        "<abc>",
        "<|x|>",
        "<",
        "<a",
        "<ab",
        "</t>",
        "<t>",
        "<t",
        "</tx",
        "/t",
        "/",
        "//",
        "<u3>",
        "<u1",
        "<\u{FF5C}x",
        "<\u{FF5C}x\u{FF5C}>",
        "<\u{FF5C}xy\u{FF5C}>",
        "\u{FF5C}",
        "\u{FF5C}x",
        "\u{FF5C}x\u{FF5C}",
        "\u{FF0C}",
        "[b]",
        "[",
        "\t",
        "\t\t",
        "\t\t\t\t",
        "\n",
        "\n\n",
        "\n\n\n\n",
        "\u{2581}",
        "\u{2581}\u{2581}",
        "\u{2581}\u{2581}\u{2581}\u{2581}",
        "\u{201C}",
        "\u{4E2D}",
        "\u{4E2D}\u{6587}",
        "\u{6587}",
        "\u{0416}",
        "\u{0416}a",
        "\u{00E9}",
        "e\u{FF5C}",
        "xyz",
        " ",
        "a",
        "e",
        "abing",
        "ab",
        "ing",
        "zaed",
        "ed",
        "qa",
        "<\u{FF5C}call_07__a_tail\u{FF5C}>",
        "<\u{FF5C}call_07__b_tail\u{FF5C}>",
        "<\u{FF5C}call_07__",
        "\u{FF5C}end\u{FF5C}",
    ];
    let letter = |i: usize| (b'a' + (i % 26) as u8) as char;
    let words_one: Vec<String> = (0..70)
        .map(|i| format!("{}{}ing", letter(i), letter(i / 26)))
        .collect();
    let words_two: Vec<String> = (0..60)
        .flat_map(|i| {
            [
                format!("{}{}ing", letter(i), letter(i / 26)),
                format!("{}{}ed", letter(i), letter(i / 26)),
            ]
        })
        .collect();
    let tags: Vec<String> = (0..16).map(|i| format!("<u{i}>")).collect();
    let declined: Vec<&str> = ["\t", "\t\t", "\n", "\n\n", "[b]", "\u{2581}\u{2581}"]
        .into_iter()
        .chain(tags.iter().map(String::as_str))
        .collect();
    let calls = bar_fenced_calls();
    let mut all: Vec<(Vec<&str>, bool)> = sets
        .iter()
        .map(|(tokens, by_prefixes)| (tokens.to_vec(), *by_prefixes))
        .collect();
    all.push((words_one.iter().map(String::as_str).collect(), false));
    all.push((words_two.iter().map(String::as_str).collect(), false));
    all.push((declined, true));
    all.push((calls.iter().map(String::as_str).collect(), true));
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut fast_sets = 0usize;
    for (tokens, by_prefixes) in &all {
        let list: Vec<Added> = tokens
            .iter()
            .enumerate()
            .map(|(i, token)| Added::plain((*token).to_owned(), 1000 + i as u32))
            .collect();
        let added = AddedTokens::build(&list)
            .expect("the tokens form an automaton")
            .expect("a non-empty set");
        assert_eq!(added.prefixes.is_some(), *by_prefixes, "{tokens:?}");
        let matcher = ControlMatcher::build(&list)
            .expect("the tokens form an automaton")
            .expect("a non-empty set");
        let fast_before = RANGES_EQUAL_FAST_CALLS.with(Cell::get);
        let reference = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(tokens)
            .expect("the reference automaton");
        for round in 0..3000 {
            let text: String = (0..1 + round % 12)
                .map(|_| parts[(pseudo_random(&mut state) % parts.len() as u64) as usize])
                .collect();
            let expected: Vec<(Range<usize>, usize)> = reference
                .find_iter(&text)
                .map(|found| (found.range(), found.pattern().as_usize()))
                .collect();
            assert_eq!(
                added.matches(&text).collect::<Vec<_>>(),
                expected,
                "{tokens:?} on {text:?}"
            );
            assert!(
                added
                    .ranges(&text)
                    .eq(expected.iter().map(|(range, _)| range.clone())),
                "{tokens:?} on {text:?}"
            );
            let spans: Vec<Range<usize>> =
                expected.iter().map(|(range, _)| range.clone()).collect();
            assert!(
                matcher.ranges_equal(&text, &spans),
                "{tokens:?} on {text:?}"
            );
            for skip in 0..spans.len() {
                let mut fewer = spans.clone();
                fewer.remove(skip);
                assert!(
                    !matcher.ranges_equal(&text, &fewer),
                    "{tokens:?} on {text:?} without {skip}"
                );
            }
        }
        if matcher.fast.is_some() {
            assert!(
                RANGES_EQUAL_FAST_CALLS.with(Cell::get) >= fast_before + 3000,
                "{tokens:?} must exercise ranges_equal fast path"
            );
            fast_sets += 1;
        }
    }
    assert!(
        fast_sets >= 2,
        "seeded loop must cover fast-path vocabularies"
    );
}

fn bar_fenced_calls() -> Vec<String> {
    let letter = |i: usize| (b'a' + i as u8) as char;
    (0..40)
        .map(|i| {
            format!(
                "<\u{FF5C}call_{:02}__{}_tail\u{FF5C}>",
                i % 20,
                letter(i / 20)
            )
        })
        .chain(["\u{FF5C}end\u{FF5C}".to_owned()])
        .collect()
}

#[test]
fn the_added_tokens_prefixes_fit_the_narrow_searcher_where_they_stay_long() {
    let chosen = |tokens: Vec<String>| {
        let list: Vec<Added> = tokens
            .into_iter()
            .enumerate()
            .map(|(i, token)| Added::plain(token, 1000 + i as u32))
            .collect();
        let picked = Prefixes::chosen(&list).map(|prefixes| {
            let longest = prefixes.iter().map(|prefix| prefix.len()).max();
            (prefixes.len(), longest.unwrap_or(0))
        });
        picked
    };
    let letter = |i: usize| (b'a' + i as u8) as char;
    assert_eq!(chosen(bar_fenced_calls()), Some((21, 13)));
    let reserved = |count: usize| -> Vec<String> {
        (0..count)
            .map(|i| format!("<|reserved_tok{}{}|>", letter(i / 8), i % 8))
            .collect()
    };
    assert_eq!(chosen(reserved(32)), Some((32, 16)));
    assert_eq!(chosen(reserved(33)), Some((5, 15)));
    let tools: Vec<String> = (0..40)
        .map(|i| format!("<tool_{}{}_and_a_long_tail>", i % 10, letter(i / 10)))
        .collect();
    assert_eq!(chosen(tools), Some((40, 16)));
    let words: Vec<String> = (0..70)
        .map(|i| format!("{}{}ing", letter(i % 26), letter(i / 26)))
        .collect();
    assert_eq!(chosen(words), None);
}

thread_local! {
    pub(super) static FIRST_BYTES_FALLBACK_CALLS: Cell<usize> = const { Cell::new(0) };
    pub(super) static RANGES_EQUAL_FAST_CALLS: Cell<usize> = const { Cell::new(0) };
    pub(super) static RANGES_EQUAL_FALLBACK_CALLS: Cell<usize> = const { Cell::new(0) };
    pub(super) static RANGES_EQUAL_PREFIX_NFA_CALLS: Cell<usize> = const { Cell::new(0) };
}

fn deepseek_shaped_added(extra: &[&str]) -> Vec<Added> {
    let base = [
        "<｜begin▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
        "｜DSML｜",
    ];
    base.into_iter()
        .chain(extra.iter().copied())
        .enumerate()
        .map(|(i, s)| Added::plain(s.to_owned(), 1000 + i as u32))
        .collect()
}

#[test]
fn non_ascii_two_byte_first_bytes_and_max_inner_boundary() {
    let tokens = deepseek_shaped_added(&[]);
    let matcher = ControlMatcher::build(&tokens)
        .expect("build")
        .expect("non-empty");
    assert!(matches!(
        matcher.added.prefixes,
        Some(Prefixes {
            searcher: Search::Packed(_)
        })
    ));
    let fast = matcher.fast.as_ref().expect("control fast path");
    assert_eq!(fast.first_bytes.bytes, [0x3C, 0xEF, 0xEF]);

    let text = "a，。？！｜b｜DSML｜c<think>d";
    let dsml_start = text.find("｜DSML｜").expect("dsml");
    let think_start = text.find("<think>").expect("think");
    let two_spans = [
        dsml_start..dsml_start + "｜DSML｜".len(),
        think_start..think_start + "<think>".len(),
    ];
    assert!(matcher.ranges_equal(text, &two_spans));
    assert!(!matcher.ranges_equal(text, &two_spans[..1]));
    assert!(!matcher.ranges_equal(text, &two_spans[1..]));
    assert!(!matcher.ranges_equal("x<｜DSML｜y", &[]));
    assert!(!matcher.ranges_equal("｜｜DSML｜", &[]));

    let three_lead_tokens = deepseek_shaped_added(&["[TOOL]"]);
    let three_matcher = ControlMatcher::build(&three_lead_tokens)
        .expect("build three leads")
        .expect("non-empty");
    let three_fast = three_matcher.fast.as_ref().expect("three-lead fast path");
    assert_eq!(three_fast.first_bytes.bytes, [0x3C, 0x5B, 0xEF]);
    let clean_three = "<｜User｜>mid[TOOL]tail｜DSML｜";
    let three_spans: Vec<Range<usize>> = three_matcher.added.ranges(clean_three).collect();
    assert_eq!(three_spans.len(), 3);
    assert!(three_matcher.ranges_equal(clean_three, &three_spans));
    for forged in ["<think>", "[TOOL]", "｜DSML｜"] {
        let with_forged = format!("<｜User｜>gap{forged}end<｜Assistant｜>");
        let outer = [
            0.."<｜User｜>".len(),
            with_forged.len() - "<｜Assistant｜>".len()..with_forged.len(),
        ];
        assert!(
            !three_matcher.ranges_equal(&with_forged, &outer),
            "three-lead gap must reject forged {forged}"
        );
    }
    assert!(!three_matcher.ranges_equal("[｜DSML｜", &[]));

    let at_inner = deepseek_shaped_added(&["<｜DSML｜x>"]);
    assert!(NonAsciiFirstBytes::of(&at_inner).is_some());
    let over_inner = deepseek_shaped_added(&["<｜DSML｜DSML｜>"]);
    assert!(NonAsciiFirstBytes::of(&over_inner).is_none());

    let short_cp = deepseek_shaped_added(&["｜OTHER｜"]);
    assert!(NonAsciiFirstBytes::of(&short_cp).is_none());

    let with_empty = deepseek_shaped_added(&[""]);
    assert!(NonAsciiFirstBytes::of(&with_empty).is_none());

    let one_lead = vec![
        Added::plain("<bos>".into(), 1),
        Added::plain("<eos>".into(), 2),
    ];
    assert!(NonAsciiFirstBytes::of(&one_lead).is_none());
    let two_ascii = vec![
        Added::plain("<a1>".into(), 1),
        Added::plain("[b2]".into(), 2),
    ];
    assert!(NonAsciiFirstBytes::of(&two_ascii).is_none());
    let four_leads_non_ascii = vec![
        Added::plain("<a1>".into(), 1),
        Added::plain("[b2]".into(), 2),
        Added::plain("/c3/".into(), 3),
        Added::plain("｜DSML｜".into(), 4),
    ];
    assert!(NonAsciiFirstBytes::of(&four_leads_non_ascii).is_none());
}

#[test]
fn non_ascii_first_bytes_hands_over_at_fallback_threshold_without_changing_matches() {
    let tokens = deepseek_shaped_added(&[]);
    let matcher = ControlMatcher::build(&tokens)
        .expect("build")
        .expect("non-empty");

    let under = format!("{}<think>", "<a".repeat(7));
    let under_spans: Vec<Range<usize>> = matcher.added.ranges(&under).collect();
    let fb0 = FIRST_BYTES_FALLBACK_CALLS.with(Cell::get);
    assert!(matcher.ranges_equal(&under, &under_spans));
    assert_eq!(FIRST_BYTES_FALLBACK_CALLS.with(Cell::get), fb0);

    let under_anchored = format!("{}<think>", "<t".repeat(7));
    let under_anc_spans: Vec<Range<usize>> = matcher.added.ranges(&under_anchored).collect();
    let fb1 = FIRST_BYTES_FALLBACK_CALLS.with(Cell::get);
    assert!(matcher.ranges_equal(&under_anchored, &under_anc_spans));
    assert_eq!(FIRST_BYTES_FALLBACK_CALLS.with(Cell::get), fb1);

    for (label, case) in [
        ("8_lt_a", format!("{}<think>tail", "<a".repeat(8))),
        ("8_lt_run", format!("{}<｜User｜>", "<".repeat(8))),
        ("8_anchored_gap", format!("{}<think>", "<t".repeat(8))),
        (
            "8_anchored_trailing",
            format!("<think>{}end", "<t".repeat(8)),
        ),
        ("8_non_ascii", format!("{}｜DSML｜", "｜x".repeat(8))),
        ("8_eof_lt", format!("{}<", "<a".repeat(8))),
        (
            "4_plus_4_across_gaps",
            format!(
                "{}<｜User｜>{}<｜Assistant｜>",
                "<t".repeat(4),
                "<t".repeat(4)
            ),
        ),
    ] {
        let true_spans: Vec<Range<usize>> = matcher.added.ranges(&case).collect();
        let fb_before = FIRST_BYTES_FALLBACK_CALLS.with(Cell::get);
        assert!(
            matcher.ranges_equal(&case, &true_spans),
            "{label}: true spans must pass"
        );
        assert!(
            FIRST_BYTES_FALLBACK_CALLS.with(Cell::get) > fb_before,
            "{label}: 8 misses must hand over to Packed fallback"
        );
        if !true_spans.is_empty() {
            assert!(
                !matcher.ranges_equal(&case, &true_spans[..true_spans.len() - 1]),
                "{label}: dropped span after handover must fail"
            );
        }
    }
}

fn naive_leftmost_longest(tokens: &[Added], text: &str) -> Vec<(Range<usize>, usize)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let mut best: Option<(usize, usize)> = None;
        for (idx, tok) in tokens.iter().enumerate() {
            let tb = tok.content.as_bytes();
            if bytes[pos..].starts_with(tb) && best.is_none_or(|(blen, _)| tb.len() > blen) {
                best = Some((tb.len(), idx));
            }
        }
        if let Some((len, idx)) = best {
            out.push((pos..pos + len, idx));
            pos += len;
        } else {
            pos += 1;
        }
    }
    out
}

#[test]
fn fast_added_gates_accept_and_refuse_every_boundary_condition() {
    use super::fast_added::FastBucketKind;
    let mk = |items: &[&str]| -> Vec<Added> {
        items
            .iter()
            .enumerate()
            .map(|(i, s)| Added::plain((*s).to_owned(), 100 + i as u32))
            .collect()
    };

    let three_leads = AddedTokens::build(&mk(&["<|a|>", "[B]", "/plain"]))
        .unwrap()
        .unwrap();
    let fast3 = three_leads.fast.as_ref().expect("3 first bytes accepted");
    assert_eq!(fast3.n_firsts, 3);
    assert!(matches!(fast3.buckets[0].1, FastBucketKind::Single(_, _)));
    assert!(matches!(fast3.buckets[1].1, FastBucketKind::Single(_, _)));
    assert!(matches!(fast3.buckets[2].1, FastBucketKind::Single(_, _)));

    let four_leads = AddedTokens::build(&mk(&["<|a|>", "[B]", "/c", "{d}"]))
        .unwrap()
        .unwrap();
    assert!(four_leads.fast.is_none());

    let gemma3_shaped = AddedTokens::build(&mk(&[
        "<pad>",
        "[MASK]",
        "\t\t",
        "\n\n",
        "\u{2581}\u{2581}",
    ]))
    .unwrap()
    .unwrap();
    assert!(gemma3_shaped.fast.is_none());
    assert!(matches!(
        AddedSlot::of(&mk(&[
            "<pad>",
            "[MASK]",
            "\t\t",
            "\n\n",
            "\u{2581}\u{2581}"
        ]))
        .unwrap(),
        AddedSlot::Automaton(_)
    ));
    assert!(matches!(
        AddedSlot::of(&mk(&["<|a|>", "[B]", "/plain"])).unwrap(),
        AddedSlot::Fast(_)
    ));
    assert!(matches!(AddedSlot::of(&[]).unwrap(), AddedSlot::None));

    let mut stripped = mk(&["<|a|>", "<|b|>"]);
    stripped[1].lstrip = true;
    assert!(AddedTokens::build(&stripped)
        .unwrap()
        .unwrap()
        .fast
        .is_none());
    let mut rstripped = mk(&["<|a|>", "<|b|>"]);
    rstripped[0].rstrip = true;
    assert!(AddedTokens::build(&rstripped)
        .unwrap()
        .unwrap()
        .fast
        .is_none());

    assert!(AddedTokens::build(&mk(&["<", "<|a|>"]))
        .unwrap()
        .unwrap()
        .fast
        .is_none());
    let len2 = AddedTokens::build(&mk(&["<>", "<|a|>"])).unwrap().unwrap();
    assert!(len2.fast.is_some());

    let internal_closer = AddedTokens::build(&mk(&["<a|>", "<a|>x>"]))
        .unwrap()
        .unwrap();
    assert!(internal_closer.fast.is_none());
    assert_eq!(
        internal_closer.matches("<a|>x>").collect::<Vec<_>>(),
        vec![(0..6, 1)]
    );
    let mut prefix_segs = Vec::new();
    let ic_slot = AddedSlot::of(&mk(&["<a|>", "<a|>x>"])).unwrap();
    assert!(matches!(ic_slot, AddedSlot::Automaton(_)));
    ic_slot.split("p<a|>x>q", |seg| match seg {
        Segment::Added(id) => prefix_segs.push((Some(id), "")),
        Segment::Text(t) => prefix_segs.push((None, t)),
    });
    assert_eq!(prefix_segs, vec![(None, "p"), (Some(101), ""), (None, "q")]);

    // Three distinct closing bytes disable Closed on that bucket.
    let three_closers = AddedTokens::build(&mk(&["<a:>", "<b:", "<c]"]))
        .unwrap()
        .unwrap();
    assert!(three_closers.fast.is_none());

    // Two closers without internal occurrences qualify as Closed (DeepSeek-shaped `<` + `0xef`).
    let ds = AddedTokens::build(&mk(&[
        "<｜User｜>",
        "<｜Assistant｜>",
        "<dsml:",
        "</dsml:",
        "｜DSML｜",
    ]))
    .unwrap()
    .unwrap();
    let ds_fast = ds.fast.as_ref().expect("DeepSeek-shaped set accepted");
    assert_eq!(ds_fast.n_firsts, 2);
    assert!(matches!(
        ds_fast.buckets[0].1,
        FastBucketKind::Closed(_, _, _, _)
    ));
    assert!(matches!(ds_fast.buckets[1].1, FastBucketKind::Single(_, _)));

    // A vocabulary whose bucket contains internal closers declines FastAdded cleanly.
    let mm = AddedTokens::build(&mk(&[
        "<fim_prefix>",
        "<fim_suffix>",
        "]~b]",
        "]<]speech[>[",
    ]))
    .unwrap()
    .unwrap();
    assert!(mm.fast.is_none());

    // Duplicate spelling retains the earliest pattern index.
    let dup = AddedTokens::build(&[
        Added::plain("<|dup|>".into(), 10),
        Added::plain("<|dup|>".into(), 20),
        Added::plain("<|other|>".into(), 30),
    ])
    .unwrap()
    .unwrap();
    assert_eq!(dup.tokens("<|dup|>").collect::<Vec<_>>(), vec![(0..7, 10)]);
}

fn split_segments_owned(added: &AddedTokens, text: &str) -> Vec<(Option<u32>, String)> {
    let mut out = Vec::new();
    let mut push = |seg| match seg {
        Segment::Added(id) => out.push((Some(id), String::new())),
        Segment::Text(t) => out.push((None, t.to_owned())),
    };
    if added.fast.is_some() {
        added.split_fast(text, &mut push);
    } else {
        added.emit_split(text, added.matches_automaton_from(text, 0), &mut push);
    }
    out
}

fn segments_from_matches(
    tokens: &[Added],
    text: &str,
    matches: &[(Range<usize>, usize)],
) -> Vec<(Option<u32>, String)> {
    let mut out = Vec::new();
    let mut cursor = 0;
    for (range, idx) in matches {
        if cursor < range.start {
            out.push((None, text[cursor..range.start].to_owned()));
        }
        out.push((Some(tokens[*idx].id), String::new()));
        cursor = range.end;
    }
    if cursor < text.len() {
        out.push((None, text[cursor..].to_owned()));
    }
    out
}

#[test]
fn fast_added_closed_table_rejects_hash_bucket_collision_differing_only_in_closer() {
    use super::fast_added::FastBucketKind;

    // Discover at runtime two 4-byte literals differing only in their closing delimiter (`>` vs `]`)
    // that share the same home slot under the built table's actual bucket mask.
    let probe_vocab = vec![
        Added::plain("<a1>".into(), 10),
        Added::plain("<b0]".into(), 20),
    ];
    let probe = AddedTokens::build(&probe_vocab).unwrap().unwrap();
    let mask = match &probe.fast.as_ref().unwrap().buckets[0].1 {
        FastBucketKind::Closed(_, _, _, table) => table.buckets.len() - 1,
        FastBucketKind::Single(_, _) => panic!("expected Closed bucket"),
    };
    let (present_key, colliding_key) = (b'a'..=b'z')
        .flat_map(|c1| (b'0'..=b'9').map(move |c2| (c1, c2)))
        .map(|(c1, c2)| {
            (
                format!("<{}{}>", c1 as char, c2 as char),
                format!("<{}{}]", c1 as char, c2 as char),
            )
        })
        .find(|(a, b)| {
            (FxBuildHasher.hash_one(a.as_bytes()) as usize & mask)
                == (FxBuildHasher.hash_one(b.as_bytes()) as usize & mask)
        })
        .expect("pigeonhole collision over 260 pairs for 4-slot mask");
    let other_closer = if present_key == "<b0>" {
        "<c0]".to_owned()
    } else {
        "<b0]".to_owned()
    };

    let absent_vocab = vec![
        Added::plain(present_key.clone(), 10),
        Added::plain(other_closer.clone(), 20),
    ];
    let absent = AddedTokens::build(&absent_vocab).unwrap().unwrap();
    assert!(absent.fast.is_some());
    let absent_input = format!("x{colliding_key}y{present_key}z{other_closer}");
    assert_eq!(
        absent.tokens(&absent_input).collect::<Vec<_>>(),
        vec![(6..10, 10), (11..15, 20)],
    );
    assert_eq!(
        split_segments_owned(&absent, &absent_input),
        vec![
            (None, format!("x{colliding_key}y")),
            (Some(10), String::new()),
            (None, "z".to_owned()),
            (Some(20), String::new()),
        ],
    );

    let both_vocab = vec![
        Added::plain(present_key.clone(), 10),
        Added::plain(colliding_key.clone(), 20),
    ];
    let both = AddedTokens::build(&both_vocab).unwrap().unwrap();
    let both_mask = match &both.fast.as_ref().unwrap().buckets[0].1 {
        FastBucketKind::Closed(_, _, _, table) => table.buckets.len() - 1,
        FastBucketKind::Single(_, _) => panic!("expected Closed bucket"),
    };
    assert_eq!(
        FxBuildHasher.hash_one(present_key.as_bytes()) as usize & both_mask,
        FxBuildHasher.hash_one(colliding_key.as_bytes()) as usize & both_mask,
    );
    let both_input = format!("{colliding_key}{present_key}");
    assert_eq!(
        both.tokens(&both_input).collect::<Vec<_>>(),
        vec![(0..4, 20), (4..8, 10)],
    );
    assert_eq!(
        split_segments_owned(&both, &both_input),
        vec![(Some(20), String::new()), (Some(10), String::new())],
    );
}

#[test]
fn fast_added_bounds_speculative_work_on_interleaved_long_candidates() {
    use super::fast_added::FastState;

    // 1. A Closed first candidate longer than the budget (60,001 B against 30,000 B) spends the
    // first-candidate allowance and hands over before any `ab` match, touching <= 3 * len bytes.
    let long_closed = format!("<{}>", "q".repeat(60_000));
    let closed_tokens = vec![
        Added::plain("<a>".into(), 1),
        Added::plain("ab".into(), 2),
        Added::plain(long_closed, 3),
    ];
    let closed_added = AddedTokens::build(&closed_tokens).unwrap().unwrap();
    let closed_fast = closed_added.fast.as_ref().unwrap();
    let closed_input = format!("{}>", "<ab".repeat(20_000));
    let mut state = FastState::default();
    let mut matched_bytes = 0usize;
    while let Some((range, _)) = closed_fast.next_match(&closed_input, &mut state) {
        matched_bytes += range.len();
    }
    assert!(state.handed_over);
    assert!(state.failed_work_bytes <= 2 * closed_input.len());
    assert!(
        state.failed_work_bytes + 2 * matched_bytes <= 3 * closed_input.len(),
        "touched {} bytes for {} input bytes",
        state.failed_work_bytes + 2 * matched_bytes,
        closed_input.len()
    );
    let got: Vec<_> = closed_added.matches(&closed_input).collect();
    assert_eq!(got.len(), 20_000);
    assert_eq!(got[0], (1..3, 1));
    assert_eq!(got[19_999], (59_998..60_000, 1));
    assert_eq!(
        got,
        closed_added
            .matches_automaton_from(&closed_input, 0)
            .collect::<Vec<_>>()
    );

    // 2. Interleaved medium-length candidates pin the `text.len() / 2` failed-work budget directly,
    // including misses whose home bucket is EMPTY (exercising the pre-hash `begin_work` guard).
    let med_tokens = vec![
        Added::plain("<a>".into(), 1),
        Added::plain(format!("<{}>", "q".repeat(120)), 2),
    ];
    let med_added = AddedTokens::build(&med_tokens).unwrap().unwrap();
    let med_fast = med_added.fast.as_ref().unwrap();
    let med_table = med_fast
        .buckets
        .iter()
        .find_map(|fast_added::FastBucket(_, kind)| match kind {
            fast_added::FastBucketKind::Closed(_, _, _, table) => Some(table),
            fast_added::FastBucketKind::Single(_, _) => None,
        })
        .expect("closed table");
    let med_mask = med_table.buckets.len() - 1;
    let empty_miss = (60usize..120)
        .map(|k| format!("<{}>", "q".repeat(k)))
        .find(|cand| {
            let slot = FxBuildHasher.hash_one(cand.as_bytes()) as usize & med_mask;
            med_table.buckets[slot] == u16::MAX
        })
        .expect("empty home slot exists at <= 2/3 load");
    let med_unit = format!("{empty_miss}<a>");
    let med_input = med_unit.repeat(64);
    let mut med_state = FastState::default();
    while med_fast.next_match(&med_input, &mut med_state).is_some() {}
    assert!(med_state.handed_over);
    assert_eq!(med_state.at % med_unit.len(), 0);
    assert!(med_state.failed_work_bytes <= med_input.len() / 2);
    assert_eq!(
        med_added.matches(&med_input).collect::<Vec<_>>(),
        med_added
            .matches_automaton_from(&med_input, 0)
            .collect::<Vec<_>>()
    );

    // 3. A Single first candidate longer than the budget (30,001 B against 30,000 B) spends the
    // first-candidate allowance and hands over at the first `cc` match (offset 1).
    let long_single = format!("{}z", "acc".repeat(10_000));
    let single_tokens = vec![Added::plain(long_single, 10), Added::plain("cc".into(), 20)];
    let single_added = AddedTokens::build(&single_tokens).unwrap().unwrap();
    let single_fast = single_added.fast.as_ref().unwrap();
    let single_input = "acc".repeat(20_000);
    let mut single_state = FastState::default();
    let mut single_matched_bytes = 0usize;
    while let Some((range, _)) = single_fast.next_match(&single_input, &mut single_state) {
        single_matched_bytes += range.len();
    }
    assert!(single_state.handed_over);
    assert!(single_state.failed_work_bytes <= single_input.len());
    assert!(
        single_state.failed_work_bytes + single_matched_bytes <= 3 * single_input.len(),
        "compared {} bytes for {} input bytes",
        single_state.failed_work_bytes + single_matched_bytes,
        single_input.len()
    );
    let single_got: Vec<_> = single_added.matches(&single_input).collect();
    assert_eq!(single_got.len(), 20_000);
    assert_eq!(single_got[0], (1..3, 1));
    assert_eq!(single_got[19_999], (59_998..60_000, 1));
    assert_eq!(
        single_got,
        single_added
            .matches_automaton_from(&single_input, 0)
            .collect::<Vec<_>>()
    );

    // 4. Budget exhaustion right before a valid token resumes at `start`, never `start + 1`:
    // 8 x 4 B = 32 B (`aaab`, kills floor 31) and 10 x 3 B = 30 B before 33 B (`aab`, kills 33).
    let edge_tokens = vec![Added::plain("aaab".into(), 1)];
    let edge_added = AddedTokens::build(&edge_tokens).unwrap().unwrap();
    let edge_fast = edge_added.fast.as_ref().unwrap();
    let edge_input = "aaaaaaaaaaab";
    let mut edge_state = FastState::default();
    assert_eq!(edge_fast.next_match(edge_input, &mut edge_state), None);
    assert!(edge_state.handed_over);
    assert_eq!(edge_state.at, 8);
    assert_eq!(edge_state.failed_work_bytes, 32);
    assert_eq!(
        edge_added.matches(edge_input).collect::<Vec<_>>(),
        vec![(8..12, 0)]
    );
    assert_eq!(
        edge_added.matches("aaaaaaab").collect::<Vec<_>>(),
        vec![(4..8, 0)]
    );

    let step3_tokens = vec![Added::plain("aab".into(), 1)];
    let step3_added = AddedTokens::build(&step3_tokens).unwrap().unwrap();
    let step3_fast = step3_added.fast.as_ref().unwrap();
    let step3_input = "aaaaaaaaaaaaab";
    let mut step3_state = FastState::default();
    assert_eq!(step3_fast.next_match(step3_input, &mut step3_state), None);
    assert!(step3_state.handed_over);
    assert_eq!(step3_state.at, 10);
    assert_eq!(step3_state.failed_work_bytes, 30);
    assert_eq!(
        step3_added.matches(step3_input).collect::<Vec<_>>(),
        vec![(11..14, 0)]
    );

    // 5. Short prompts whose valid token exceeds `max(text.len() / 2, HANDOVER_WORK_FLOOR)` (40 B
    // > 32 B on a 42 B prompt) still match on the fast path when no prior speculative work has
    // failed (`Closed` and `Single`), killing dropping `failed_work_bytes > 0` in `begin_work`.
    let long_first_tok = "<|text_post_train_reserved_special_000|>";
    let short_prompt = "<|text_post_train_reserved_special_000|>Hi";
    assert_eq!(long_first_tok.len(), 40);
    assert!(long_first_tok.len() > (short_prompt.len() / 2).max(fast_added::HANDOVER_WORK_FLOOR));
    for tokens in [
        vec![
            Added::plain(long_first_tok.into(), 1),
            Added::plain("<|User|>".into(), 2),
        ],
        vec![Added::plain(long_first_tok.into(), 1)],
    ] {
        let added = AddedTokens::build(&tokens).unwrap().unwrap();
        let fast = added.fast.as_ref().unwrap();
        let mut s = FastState::default();
        assert_eq!(fast.next_match(short_prompt, &mut s), Some((0..40, 0)));
        assert!(!s.handed_over, "first valid token must not hand over early");
        assert_eq!(s.failed_work_bytes, 0);
    }
}

#[test]
fn fast_added_bounds_collision_probe_comparisons() {
    use std::collections::HashMap;

    use super::fast_added::{FastBucket, FastBucketKind, FastState};

    let build_colliding_cluster = |cluster: usize, tok_len: usize| -> (Vec<Added>, String) {
        let cap = (cluster + cluster / 2 + 1).next_power_of_two().max(4);
        let mask = cap - 1;
        let prefix = format!("<{}", "q".repeat(tok_len - 10));
        let token = |i: &u64| format!("{prefix}{i:08x}>");
        let mut by_slot: HashMap<usize, Vec<u64>> = HashMap::new();
        for i in 0u64..10_000_000 {
            let slot = FxBuildHasher.hash_one(token(&i).as_bytes()) as usize & mask;
            let list = by_slot.entry(slot).or_default();
            list.push(i);
            if list.len() == cluster + 1 {
                let mut toks: Vec<String> = list.iter().map(token).collect();
                let absent = toks.pop().unwrap();
                let mut added: Vec<Added> = toks
                    .into_iter()
                    .enumerate()
                    .map(|(idx, content)| Added::plain(content, idx as u32 + 1))
                    .collect();
                added.push(Added::plain("ab".into(), 900_000));
                return (added, absent);
            }
        }
        panic!("no colliding cluster found for size {cluster}");
    };

    // Literal 32- and 64-entry clusters of 1,023-byte tokens, smaller clusters from 2 up, and the
    // format's longest 65,535-byte token (`u16::MAX`).
    for &(cluster, tok_len, reps, max_handover_at) in &[
        (2, 64, 16, 132),
        (16, 256, 32, 258),
        (24, 512, 24, 0),
        (32, 1023, 64, 1025),
        (64, 1023, 64, 0),
        (4, 65_535, 6, 0),
    ] {
        let (tokens, absent) = build_colliding_cluster(cluster, tok_len);
        let added = AddedTokens::build(&tokens).unwrap().unwrap();
        let fast = added.fast.as_ref().unwrap();
        let table = fast
            .buckets
            .iter()
            .find_map(|FastBucket(_, kind)| match kind {
                FastBucketKind::Closed(_, _, _, table) => Some(table),
                FastBucketKind::Single(_, _) => None,
            })
            .expect("closed table");
        // Verify the test fixture truly forms a contiguous colliding cluster of length >= cluster.
        let mask = table.buckets.len() - 1;
        let home = FxBuildHasher.hash_one(absent.as_bytes()) as usize & mask;
        let mut run = 0usize;
        while table.buckets[(home + run) & mask] != u16::MAX {
            run += 1;
        }
        assert!(run >= cluster, "expected cluster >= {cluster}, got {run}");

        let input = format!("{absent}ab").repeat(reps);
        let mut state = FastState::default();
        let mut matched_bytes = 0usize;
        while let Some((range, _)) = fast.next_match(&input, &mut state) {
            matched_bytes += range.len();
        }
        assert!(
            state.handed_over,
            "colliding cluster {cluster} x {tok_len} must trigger budget handover"
        );
        assert!(
            state.at <= max_handover_at,
            "cluster {cluster} handed over too late at {} (limit {max_handover_at})",
            state.at
        );
        assert!(
            state.failed_work_bytes <= input.len() / 2,
            "failed work {} exceeded half of input {}",
            state.failed_work_bytes,
            input.len()
        );
        assert!(state.failed_work_bytes + 2 * matched_bytes <= 3 * input.len());
        let got: Vec<_> = added.matches(&input).collect();
        let want: Vec<_> = added.matches_automaton_from(&input, 0).collect();
        assert_eq!(got.len(), reps);
        assert_eq!(got, want);
    }

    // Short-text floor: a genuine 14-byte tag behind an occupied unequal-length slot stays on the
    // fast path without handing over (kills removing `HANDOVER_WORK_FLOOR`).
    let tag = "<|end_of_msg|>";
    let tag_home = FxBuildHasher.hash_one(tag.as_bytes()) as usize & 3;
    let collider = (0u64..10_000)
        .map(|i| format!("<c{i:02}>"))
        .find(|cand| (FxBuildHasher.hash_one(cand.as_bytes()) as usize & 3) == tag_home)
        .expect("unequal-length slot collider");
    let tag_tokens = vec![Added::plain(collider, 1), Added::plain(tag.into(), 2)];
    let tag_added = AddedTokens::build(&tag_tokens).unwrap().unwrap();
    let tag_fast = tag_added.fast.as_ref().unwrap();
    let mut tag_state = FastState::default();
    assert_eq!(tag_fast.next_match(tag, &mut tag_state), Some((0..14, 1)));
    assert!(
        !tag_state.handed_over,
        "floor must keep collided short tag on fast scan"
    );
    assert_eq!(
        tag_state.failed_work_bytes, 1,
        "the tag must probe past exactly one unequal-length slot"
    );

    // Short hostile text still hands over at the 32-byte floor (kills raising floor to 1 MB).
    let (short_tokens, short_absent) = build_colliding_cluster(16, 12);
    let short_added = AddedTokens::build(&short_tokens).unwrap().unwrap();
    let short_fast = short_added.fast.as_ref().unwrap();
    let short_hostile = format!("{short_absent}ab").repeat(3);
    assert!(short_hostile.len() < 64);
    let mut short_state = FastState::default();
    while short_fast
        .next_match(&short_hostile, &mut short_state)
        .is_some()
    {}
    assert!(
        short_state.handed_over,
        "short hostile text must still hand over"
    );
    assert!(short_state.failed_work_bytes <= 32);
    assert_eq!(
        short_added.matches(&short_hostile).collect::<Vec<_>>(),
        short_added
            .matches_automaton_from(&short_hostile, 0)
            .collect::<Vec<_>>()
    );

    // Colliding hits must retain prior failed probe bytes so repeated deep hits still hand over.
    let hit_input = short_tokens[2].content.repeat(8);
    let mut hit_state = FastState::default();
    assert_eq!(
        short_fast.next_match(&hit_input, &mut hit_state),
        Some((0..12, 2))
    );
    assert_eq!(hit_state.failed_work_bytes, 24);
    assert_eq!(short_fast.next_match(&hit_input, &mut hit_state), None);
    assert!(hit_state.handed_over);
    assert_eq!(hit_state.at, 12);
    assert_eq!(hit_state.failed_work_bytes, 48);
    let hit_got: Vec<_> = short_added.matches(&hit_input).collect();
    let hit_want: Vec<_> = (0..8).map(|i| (i * 12..(i + 1) * 12, 2)).collect();
    assert_eq!(hit_got, hit_want);
}

#[test]
fn fast_added_miss_handover_switches_at_exact_miss_limit() {
    use super::fast_added::FastState;

    let ds_tokens = vec![
        Added::plain("<｜User｜>".into(), 1),
        Added::plain("<dsml:".into(), 2),
        Added::plain("｜DSML｜".into(), 3),
    ];
    let ds = AddedTokens::build(&ds_tokens).unwrap().unwrap();
    let probe_handover = |added: &AddedTokens, text: &str| -> bool {
        let f = added.fast.as_ref().unwrap();
        let mut st = FastState::default();
        while f.next_match(text, &mut st).is_some() {}
        st.handed_over
    };

    let p15_na = "\u{FF0C}a".repeat(15);
    let p15_asc = "<x".repeat(15);
    let under = format!("{p15_na}<｜User｜>{p15_asc}｜DSML｜");
    assert!(!probe_handover(&ds, &under));
    assert_eq!(
        ds.matches(&under).collect::<Vec<_>>(),
        naive_leftmost_longest(&ds_tokens, &under)
    );
    assert_eq!(
        split_segments_owned(&ds, &under),
        vec![
            (None, p15_na),
            (Some(1), String::new()),
            (None, p15_asc),
            (Some(3), String::new()),
        ]
    );

    let p16_na = "\u{FF0C}a".repeat(16);
    let at_na = format!("{p16_na}<｜User｜>中文，。？！<dsml:｜DSML｜<｜User｜>");
    assert!(probe_handover(&ds, &at_na));
    let got_a: Vec<_> = ds.matches(&at_na).collect();
    assert_eq!(got_a, naive_leftmost_longest(&ds_tokens, &at_na));
    assert_eq!(
        got_a,
        ds.matches_automaton_from(&at_na, 0).collect::<Vec<_>>()
    );
    assert_eq!(
        split_segments_owned(&ds, &at_na),
        vec![
            (None, p16_na),
            (Some(1), String::new()),
            (None, "中文，。？！".to_owned()),
            (Some(2), String::new()),
            (Some(3), String::new()),
            (Some(1), String::new()),
        ]
    );

    let p16_asc = "<|".repeat(16);
    let at_asc = format!("{p16_asc}<｜User｜>mid｜DSML｜");
    assert!(probe_handover(&ds, &at_asc));
    let got_asc: Vec<_> = ds.matches(&at_asc).collect();
    assert_eq!(got_asc, naive_leftmost_longest(&ds_tokens, &at_asc));
    assert_eq!(
        got_asc,
        ds.matches_automaton_from(&at_asc, 0).collect::<Vec<_>>()
    );
    assert_eq!(
        split_segments_owned(&ds, &at_asc),
        vec![
            (None, p16_asc),
            (Some(1), String::new()),
            (None, "mid".to_owned()),
            (Some(3), String::new()),
        ]
    );

    let p16_lt = "<".repeat(16);
    let adj = format!("{p16_lt}<｜User｜>");
    assert!(probe_handover(&ds, &adj));
    assert_eq!(
        ds.matches(&adj).collect::<Vec<_>>(),
        vec![(16..adj.len(), 0)]
    );
    assert_eq!(
        split_segments_owned(&ds, &adj),
        vec![(None, p16_lt), (Some(1), String::new())]
    );
}

#[test]
fn fast_added_matches_automaton_and_naive_oracle_across_adversarial_texts() {
    let mk = |items: &[&str]| -> Vec<Added> {
        items
            .iter()
            .enumerate()
            .map(|(i, s)| Added::plain((*s).to_owned(), 1000 + i as u32))
            .collect()
    };
    let vocabs: Vec<Vec<Added>> = vec![
        mk(&[
            "<|begin_of_text|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|eot_id|>",
        ]),
        mk(&["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]"]),
        mk(&[
            "<｜begin▁of▁sentence｜>",
            "<｜User｜>",
            "<dsml:",
            "</dsml:",
            "｜DSML｜",
        ]),
        mk(&["<|endoftext|>", "<|user|>", "[MASK]", "[gMASK]", "/plain"]),
        mk(&["<>", "<ax>", "<ab:", "<abc>", "<abe>"]),
        vec![
            Added::plain("<|a|>".into(), 1),
            Added::plain("<|a|>".into(), 2),
            Added::plain("<|ab|>".into(), 3),
        ],
    ];
    let atoms = [
        "<|im_start|>",
        "<|im_end|>",
        "<|im_sta",
        "im_start|>",
        "<|im_xstart|>",
        "<|<|im_start|>|>",
        "<>",
        "<:",
        "<",
        ">",
        ":",
        "[INST]",
        "[/INST]",
        "[",
        "]",
        "]<]speech[>[",
        "]~b]",
        "/plain",
        "/pl",
        "<｜User｜>",
        "<dsml:",
        "</dsml:",
        "｜DSML｜",
        "\u{FF5C}",
        "\u{FF01}",
        "plain ",
        "a>b<c",
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut total_hits = 0usize;
    for (v_idx, tokens) in vocabs.iter().enumerate() {
        let added = AddedTokens::build(tokens).unwrap().unwrap();
        assert!(added.fast.is_some(), "vocab={v_idx} must qualify");
        let fixed = [
            String::new(),
            "<".repeat(200),
            "<|".repeat(200),
            "<|a".repeat(100),
            "<|<|im_start|>|>｜DSML｜｜DSML｜<dsml:</dsml:[INST][/INST]/plain<".to_owned(),
            "<|a|><|ab|>".to_owned(),
            "no lead bytes at all here 1234567890".to_owned(),
            "trailing<".to_owned(),
            "trailing\u{FF5C}".to_owned(),
        ];
        for text in fixed.iter().map(String::as_str) {
            let got: Vec<_> = added.matches(text).collect();
            let auto: Vec<_> = added.matches_automaton_from(text, 0).collect();
            let naive = naive_leftmost_longest(tokens, text);
            assert_eq!(got, auto, "vocab={v_idx} automaton mismatch on {text:?}");
            assert_eq!(got, naive, "vocab={v_idx} naive mismatch on {text:?}");
            assert_eq!(
                split_segments_owned(&added, text),
                segments_from_matches(tokens, text, &naive),
                "vocab={v_idx} split mismatch on {text:?}"
            );
            total_hits += got.len();
        }
        for round in 0..2_500 {
            let parts = 1 + (round % 10);
            let mut text = String::new();
            for _ in 0..parts {
                let idx = (pseudo_random(&mut state) as usize) % atoms.len();
                text.push_str(atoms[idx]);
            }
            let got: Vec<_> = added.matches(&text).collect();
            let auto: Vec<_> = added.matches_automaton_from(&text, 0).collect();
            let naive = naive_leftmost_longest(tokens, &text);
            assert_eq!(
                got, auto,
                "vocab={v_idx} round={round} automaton mismatch on {text:?}"
            );
            assert_eq!(
                got, naive,
                "vocab={v_idx} round={round} naive mismatch on {text:?}"
            );
            assert_eq!(
                split_segments_owned(&added, &text),
                segments_from_matches(tokens, &text, &naive),
                "vocab={v_idx} round={round} split mismatch on {text:?}"
            );
            total_hits += got.len();
        }
    }
    let dup_added = AddedTokens::build(&vocabs[5]).unwrap().unwrap();
    assert_eq!(
        dup_added.matches("<|a|><|ab|>").collect::<Vec<_>>(),
        vec![(0..5, 0), (5..11, 2)]
    );
    assert_eq!(
        split_segments_owned(&dup_added, "<|a|><|ab|>"),
        vec![(Some(1), String::new()), (Some(3), String::new())]
    );
    assert!(
        total_hits > 5_000,
        "expected > 5,000 hits, got {total_hits}"
    );
}

#[test]
fn fast_added_two_set_preserves_raw_before_normalized_order_and_independent_handover() {
    // 1. Both Fast, Normalizer::None: raw `<a]` (256) is a prefix of normalized `<a]x:` (258).
    // Consulting raw first yields [256, b'x', b':', 259, 257]; reversed order would emit 258.
    let (hf_ff, enc_ff) = byte_level_two_set_tokenizer("null", &["<a]", "<r]"], &["<a]x:", "<n>"]);
    assert!(matches!(enc_ff.raw_added, AddedSlot::Fast(_)));
    assert!(matches!(enc_ff.normalized_added, AddedSlot::Fast(_)));
    assert_eq!(
        enc_ff
            .encode(Some(hf_ff.get_model()), "<a]x:<n><r]", false)
            .unwrap(),
        vec![256, 120, 58, 259, 257],
    );

    // 2. Both Fast, Normalizer::Nfc: raw `<\u{00E9}>` (256) and NFC-normalized `<e\u{0301}>` (258)
    // share `<\u{00E9}>`; raw `<p]` (257) prefixes `<p]q:` (259). Composed input hits raw
    // (256, 257); decomposed input misses raw and matches normalized (258) after NFC.
    let (hf_nfc, enc_nfc) = byte_level_two_set_tokenizer(
        r#"{"type":"NFC"}"#,
        &["<\u{00E9}>", "<p]"],
        &["<e\u{0301}>", "<p]q:"],
    );
    assert!(matches!(enc_nfc.raw_added, AddedSlot::Fast(_)));
    assert!(matches!(enc_nfc.normalized_added, AddedSlot::Fast(_)));
    assert_eq!(
        enc_nfc
            .encode(Some(hf_nfc.get_model()), "<\u{00E9}><p]q:", false)
            .unwrap(),
        vec![256, 257, 113, 58],
    );
    assert_eq!(
        enc_nfc
            .encode(Some(hf_nfc.get_model()), "<e\u{0301}>", false)
            .unwrap(),
        vec![258],
    );

    // 3. (Fast, Automaton): raw qualifies; normalized has internal closer `]` so uses Automaton.
    let (hf_fa, enc_fa) = byte_level_two_set_tokenizer("null", &["<a]"], &["<a]x]", "<b]"]);
    assert!(matches!(enc_fa.raw_added, AddedSlot::Fast(_)));
    assert!(matches!(enc_fa.normalized_added, AddedSlot::Automaton(_)));
    assert_eq!(
        enc_fa
            .encode(Some(hf_fa.get_model()), "<a]x]<b]", false)
            .unwrap(),
        vec![256, 120, 93, 258],
    );

    // 4. (Automaton, Fast): raw has 4 distinct lead bytes so uses Automaton; normalized is Fast.
    let (hf_af, enc_af) =
        byte_level_two_set_tokenizer("null", &["<a]", "[b]", "/c", "{d}"], &["<a]x:", "<n>"]);
    assert!(matches!(enc_af.raw_added, AddedSlot::Automaton(_)));
    assert!(matches!(enc_af.normalized_added, AddedSlot::Fast(_)));
    assert_eq!(
        enc_af
            .encode(Some(hf_af.get_model()), "<a]x:<n>", false)
            .unwrap(),
        vec![256, 120, 58, 261],
    );

    // 5. (Automaton, Automaton): both sets use Automaton; raw still wins at position 0.
    let (hf_aa, enc_aa) =
        byte_level_two_set_tokenizer("null", &["<a]", "[b]", "/c", "{d}"], &["<a]x]", "<b]"]);
    assert!(matches!(enc_aa.raw_added, AddedSlot::Automaton(_)));
    assert!(matches!(enc_aa.normalized_added, AddedSlot::Automaton(_)));
    assert_eq!(
        enc_aa
            .encode(Some(hf_aa.get_model()), "<a]x]<b]", false)
            .unwrap(),
        vec![256, 120, 93, 261],
    );

    // 6. Independent per-set handover: 16 raw misses hand raw over to automaton while still
    // matching raw `<a]` (256) before normalized; 15 raw misses + 15 normalized misses leave
    // neither set handed over when probed independently.
    let p16 = "<x".repeat(16);
    let handover_text = format!("{p16}<a]x:<n>");
    let mut expected_handover = Vec::new();
    for _ in 0..16 {
        expected_handover.extend_from_slice(&[60, 120]);
    }
    expected_handover.extend_from_slice(&[256, 120, 58, 259]);
    assert_eq!(
        enc_ff
            .encode(Some(hf_ff.get_model()), &handover_text, false)
            .unwrap(),
        expected_handover,
    );

    let (hf_ind, enc_ind) = byte_level_two_set_tokenizer("null", &["<a]"], &["[n>"]);
    let raw_15 = "<x".repeat(15);
    let norm_15 = "[x".repeat(15);
    let ind_text = format!("{raw_15}<a]{norm_15}[n>");
    let mut expected_ind = Vec::new();
    for _ in 0..15 {
        expected_ind.extend_from_slice(&[60, 120]);
    }
    expected_ind.push(256);
    for _ in 0..15 {
        expected_ind.extend_from_slice(&[91, 120]);
    }
    expected_ind.push(257);
    assert_eq!(
        enc_ind
            .encode(Some(hf_ind.get_model()), &ind_text, false)
            .unwrap(),
        expected_ind,
    );
    let AddedSlot::Fast(raw_toks) = &enc_ind.raw_added else {
        panic!("expected fast raw slot");
    };
    let AddedSlot::Fast(norm_toks) = &enc_ind.normalized_added else {
        panic!("expected fast normalized slot");
    };
    let mut raw_state = FastState::default();
    while raw_toks
        .fast
        .as_ref()
        .unwrap()
        .next_match(&ind_text, &mut raw_state)
        .is_some()
    {}
    let mut norm_state = FastState::default();
    while norm_toks
        .fast
        .as_ref()
        .unwrap()
        .next_match(&norm_15, &mut norm_state)
        .is_some()
    {}
    assert!(!raw_state.handed_over, "15 raw misses must not hand over");
    assert!(
        !norm_state.handed_over,
        "15 normalized misses must not hand over"
    );
}

fn byte_level_two_set_tokenizer(
    normalizer_json: &str,
    raw_tokens: &[&str],
    norm_tokens: &[&str],
) -> (HfTokenizer, NativeEncoder) {
    let mut base_bytes: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut base_chars = base_bytes.clone();
    let mut next_cp = 0u32;
    for byte in 0..256u32 {
        if !base_bytes.contains(&byte) {
            base_bytes.push(byte);
            base_chars.push(256 + next_cp);
            next_cp += 1;
        }
    }
    let mut pairs: Vec<(u32, u32)> = base_bytes.into_iter().zip(base_chars).collect();
    pairs.sort_by_key(|p| p.0);
    let vocab_entries: String = pairs
        .into_iter()
        .enumerate()
        .map(|(id, (_, cp))| {
            let key = serde_json::to_string(&char::from_u32(cp).unwrap().to_string()).unwrap();
            format!("{key}:{id}")
        })
        .collect::<Vec<_>>()
        .join(",");
    let mut added = Vec::new();
    let mut id = 256u32;
    for &content in raw_tokens {
        let esc = serde_json::to_string(content).unwrap();
        added.push(format!(
            r#"{{"id":{id},"content":{esc},"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#
        ));
        id += 1;
    }
    for &content in norm_tokens {
        let esc = serde_json::to_string(content).unwrap();
        added.push(format!(
            r#"{{"id":{id},"content":{esc},"single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":false}}"#
        ));
        id += 1;
    }
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":{normalizer_json},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}},"post_processor":null,"decoder":{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{vocab_entries}}},"merges":[]}}}}"#,
        added.join(",")
    );
    let hf = HfTokenizer::from_bytes(json.as_bytes()).expect("hf tokenizer");
    let native = NativeEncoder::from_tokenizer(&hf).expect("native encoder");
    (hf, native)
}

#[test]
fn merged_fast_accepts_deepseek_and_two_frame_shapes_with_automaton_slots() {
    let (hf_ds, enc_ds) = byte_level_two_set_tokenizer(
        "null",
        &["<｜begin｜>", "<｜box｜>", "｜DSML｜"],
        &["<dsml:", "<think>", "<｜User｜>"],
    );
    assert!(enc_ds.merged_fast.is_some());
    assert!(matches!(enc_ds.raw_added, AddedSlot::Automaton(_)));
    assert!(matches!(enc_ds.normalized_added, AddedSlot::Automaton(_)));
    let ds_cases: &[(&str, &[u32])] = &[
        ("plain", &[112, 108, 97, 105, 110]),
        (
            "<｜begin｜>hi<think>mid｜DSML｜<dsml:<｜User｜><｜box｜>",
            &[256, 104, 105, 260, 109, 105, 100, 258, 259, 261, 257],
        ),
        ("<x<｜box｜><dsml:｜DSML｜>", &[60, 120, 257, 259, 258, 62]),
    ];
    for &(sample, want_ids) in ds_cases {
        let got = enc_ds
            .encode(Some(hf_ds.get_model()), sample, false)
            .unwrap();
        assert_eq!(
            got, want_ids,
            "deepseek-shape literal mismatch on {sample:?}"
        );
        assert_eq!(
            got,
            hf_ds.encode(sample, false).unwrap().get_ids(),
            "deepseek-shape hf mismatch on {sample:?}"
        );
    }

    let (hf_two, mut enc_two) =
        byte_level_two_set_tokenizer("null", &["<r0>", "<r1>"], &["[n0]", "[n1]"]);
    assert!(enc_two.merged_fast.is_some());
    let sample = "a<r0>b[n1]c[n0]<r1>d";
    let got_two = enc_two
        .encode(Some(hf_two.get_model()), sample, false)
        .unwrap();
    assert_eq!(got_two, vec![97, 256, 98, 259, 99, 258, 257, 100]);
    assert_eq!(got_two, hf_two.encode(sample, false).unwrap().get_ids());

    // Exact lead-byte budget combinations: open_len + residuals <= MAX_FAST_FIRST_BYTES (3).
    let (_, enc_1o_2r) =
        byte_level_two_set_tokenizer("null", &["<r0>", "<r1>", "qq"], &["<n0>", "dd"]);
    assert!(enc_1o_2r.merged_fast.is_some());
    let (_, enc_2o_1r) =
        byte_level_two_set_tokenizer("null", &["<r0>", "<r1>", "qq"], &["[n0]", "[n1]"]);
    assert!(enc_2o_1r.merged_fast.is_some());

    // Poison merged IDs to prove `units` dispatches accepted vocabularies through `push_merged`.
    for id in &mut enc_two.merged_fast.as_mut().unwrap().ids {
        *id = 999;
    }
    let poisoned: Vec<u32> = enc_two
        .units("a<r0>b[n1]", false, true)
        .as_slice()
        .iter()
        .filter_map(|seg| match *seg {
            Segment::Added(id) => Some(id),
            Segment::Text(_) => None,
        })
        .collect();
    assert_eq!(poisoned, vec![999, 999]);
}

#[test]
fn merged_fast_refuses_every_overlap_and_box_boundary() {
    type RefusalCase = (
        &'static str,
        &'static str,
        &'static [&'static str],
        &'static [&'static str],
        &'static str,
    );
    let cases: &[RefusalCase] = &[
        (
            "interior-delim-closer",
            "null",
            &["<a:b>", "<r1>"],
            &["<c:", "<n1>"],
            "<a:b><c:",
        ),
        (
            "interior-delim-opener",
            "null",
            &["<a<b>", "<r1>"],
            &["<n0>", "<n1>"],
            "<a<b><n0>",
        ),
        (
            "residual-has-delim",
            "null",
            &["<r0>", "<r1>", "x<y"],
            &["<n0>", "<n1>"],
            "x<y<r0><n0>",
        ),
        (
            "residual-inside-framed-raw-in-norm",
            "null",
            &["<r0>", "<r1>", "mid"],
            &["<amid>", "<n1>"],
            "<amid>mid",
        ),
        (
            "residual-inside-framed-norm-in-raw",
            "null",
            &["<amid>", "<r1>"],
            &["<n0>", "<n1>", "mid"],
            "<amid>mid",
        ),
        (
            "residual-substring-raw-contains-norm",
            "null",
            &["<r0>", "<r1>", "abcd"],
            &["<n0>", "<n1>", "bc"],
            "abcd",
        ),
        (
            "residual-substring-norm-contains-raw",
            "null",
            &["<r0>", "<r1>", "bc"],
            &["<n0>", "<n1>", "abcd"],
            "abcd",
        ),
        (
            "three-closers-in-group",
            "null",
            &["<r0>", "<r1]"],
            &["<n0:", "<n1>"],
            "<r0><r1]<n0:",
        ),
        (
            "len-one-token",
            "null",
            &["<r0>", "<r1>", "x"],
            &["<n0>", "<n1>"],
            "<r0>x<n0>",
        ),
        (
            "one-byte-boundary-raw-left",
            "null",
            &["<r0>", "<r1>", "ab"],
            &["<n0>", "<n1>", "bc"],
            "abc",
        ),
        (
            "one-byte-boundary-norm-left",
            "null",
            &["<r0>", "<r1>", "bc"],
            &["<n0>", "<n1>", "ab"],
            "abc",
        ),
        (
            "two-byte-boundary-raw-left",
            "null",
            &["<r0>", "<r1>", "zab"],
            &["<n0>", "<n1>", "abw"],
            "zabw",
        ),
        (
            "two-byte-boundary-norm-left",
            "null",
            &["<r0>", "<r1>", "abw"],
            &["<n0>", "<n1>", "zab"],
            "zabw",
        ),
        (
            "one-opener-three-residuals",
            "null",
            &["<r0>", "<r1>", "qq", "ww"],
            &["<n0>", "<n1>", "dd"],
            "<r0>qqdd<n0>",
        ),
        (
            "two-openers-two-residuals",
            "null",
            &["<r0>", "<r1>", "qq"],
            &["[n0]", "[n1]", "dd"],
            "<r0>qqdd[n0]",
        ),
        ("no-opener-group", "null", &["<r0>"], &["[n0]"], "<r0>[n0]"),
        (
            "three-framed-groups",
            "null",
            &["<r0>", "<r1>", "[r2]", "[r3]"],
            &["{n0}", "{n1}"],
            "<r0>[r2]{n0}",
        ),
        (
            "open-equals-closer",
            "null",
            &["<r0>", "<r1>"],
            &[">n0<", ">n1<"],
            "<r0>>n0<",
        ),
        (
            "nfc-normalizer",
            r#"{"type":"NFC"}"#,
            &["<r0>", "<r1>"],
            &["<n0>", "<n1>"],
            "<r0><n0>",
        ),
    ];
    for &(label, norm_json, raw, norm, sample) in cases {
        let (hf, enc) = byte_level_two_set_tokenizer(norm_json, raw, norm);
        assert!(enc.merged_fast.is_none(), "case {label} must refuse merge");
        let want = hf.encode(sample, false).unwrap().get_ids().to_vec();
        let got = enc.encode(Some(hf.get_model()), sample, false).unwrap();
        assert_eq!(got, want, "refused case {label} parity mismatch");
    }

    // Direct verifier pins for checks also enforced downstream by `FastAdded::of`.
    assert!(!are_disjoint_framed_sets(
        &[
            Added::plain("<same>".into(), 1),
            Added::plain("<r1>".into(), 2)
        ],
        &[
            Added::plain("<same>".into(), 3),
            Added::plain("<n1>".into(), 4)
        ],
    ));
    assert!(!are_disjoint_framed_sets(
        &[
            Added::plain("<r0>".into(), 1),
            Added::plain("<r1]".into(), 2)
        ],
        &[
            Added::plain("<n0:".into(), 3),
            Added::plain("<n1>".into(), 4)
        ],
    ));
    assert!(!are_disjoint_framed_sets(
        &[
            Added::plain("<r0>".into(), 1),
            Added::plain("qq".into(), 2),
            Added::plain("ww".into(), 3),
        ],
        &[Added::plain("<n0>".into(), 4), Added::plain("dd".into(), 5)],
    ));
    assert!(!are_disjoint_framed_sets(
        &[
            Added::plain("<r0>".into(), 1),
            Added::plain("<r1>".into(), 2),
            Added::plain("qq".into(), 3),
        ],
        &[
            Added::plain("[n0]".into(), 4),
            Added::plain("[n1]".into(), 5),
            Added::plain("dd".into(), 6),
        ],
    ));

    // Exact thresholds: empty sets, min/max token bytes (1, 2, 96, 97), max tokens (2048, 2049),
    // both strip flags, and raw_framed > norm_framed orientation.
    assert!(!are_disjoint_framed_sets(
        &[],
        &[
            Added::plain("<n0>".into(), 1),
            Added::plain("<n1>".into(), 2),
        ],
    ));
    assert!(!are_disjoint_framed_sets(
        &[
            Added::plain("<r0>".into(), 1),
            Added::plain("<r1>".into(), 2),
        ],
        &[],
    ));
    assert!(!are_disjoint_framed_sets(
        &[Added::plain("<r0>".into(), 1), Added::plain("x".into(), 2)],
        &[Added::plain("<n0>".into(), 3)],
    ));
    assert!(are_disjoint_framed_sets(
        &[Added::plain("<>".into(), 1), Added::plain("<r1>".into(), 2)],
        &[Added::plain("<n0>".into(), 3)],
    ));
    let max_ok = format!("<{}>", "a".repeat(94));
    assert_eq!(max_ok.len(), 96);
    assert!(are_disjoint_framed_sets(
        &[Added::plain(max_ok, 1), Added::plain("<r1>".into(), 2)],
        &[Added::plain("<n0>".into(), 3)],
    ));
    let max_over = format!("<{}>", "a".repeat(95));
    assert_eq!(max_over.len(), 97);
    assert!(!are_disjoint_framed_sets(
        &[Added::plain(max_over, 1), Added::plain("<r1>".into(), 2)],
        &[Added::plain("<n0>".into(), 3)],
    ));
    let at_cap: Vec<Added> = (0..2_047)
        .map(|i| Added::plain(format!("<r{i}>"), i as u32))
        .collect();
    assert!(are_disjoint_framed_sets(
        &at_cap,
        &[Added::plain("<n0>".into(), 9999)],
    ));
    assert!(!are_disjoint_framed_sets(
        &at_cap[..4],
        &[
            Added::plain("<n0>".into(), 9998),
            Added::plain("<r0>".into(), 9999),
        ],
    ));
    let over_cap: Vec<Added> = (0..2_048)
        .map(|i| Added::plain(format!("<r{i}>"), i as u32))
        .collect();
    assert!(!are_disjoint_framed_sets(
        &over_cap,
        &[Added::plain("<n0>".into(), 9999)],
    ));
    for (lstrip, rstrip) in [(true, false), (false, true)] {
        let stripped = Added {
            content: "<r0>".into(),
            id: 1,
            lstrip,
            rstrip,
        };
        assert!(!are_disjoint_framed_sets(
            &[stripped, Added::plain("<r1>".into(), 2)],
            &[Added::plain("<n0>".into(), 3)],
        ));
    }
}

#[test]
fn merged_fast_handover_uses_two_automata_and_bounds_work_without_match_refill() {
    let (hf, mut enc) = byte_level_two_set_tokenizer(
        "null",
        &[
            "<｜begin｜>",
            "<｜place_holder_no_1234567890｜>",
            "｜DSML｜",
        ],
        &["<dsml:", "<think>"],
    );
    assert!(enc.merged_fast.is_some());
    assert!(matches!(enc.raw_added, AddedSlot::Automaton(_)));
    assert!(matches!(enc.normalized_added, AddedSlot::Automaton(_)));

    let miss_run = "<x".repeat(usize::from(fast_added::HANDOVER_MISS_LIMIT) + 2);
    let sample = format!("<｜begin｜><dsml:before{miss_run}<dsml:｜DSML｜<｜begin｜><think>after");
    let mut want_sample = vec![
        256,
        259,
        b'b' as u32,
        b'e' as u32,
        b'f' as u32,
        b'o' as u32,
        b'r' as u32,
        b'e' as u32,
    ];
    for _ in 0..usize::from(fast_added::HANDOVER_MISS_LIMIT) + 2 {
        want_sample.extend_from_slice(&[b'<' as u32, b'x' as u32]);
    }
    want_sample.extend_from_slice(&[
        259,
        258,
        256,
        260,
        b'a' as u32,
        b'f' as u32,
        b't' as u32,
        b'e' as u32,
        b'r' as u32,
    ]);
    let got_sample = enc.encode(Some(hf.get_model()), &sample, false).unwrap();
    assert_eq!(got_sample, want_sample);
    assert_eq!(
        got_sample,
        hf.encode(sample.as_str(), false).unwrap().get_ids()
    );

    let interleaved = "<｜<｜<｜<｜<｜<｜<dsml:".repeat(128);
    let mut state = FastState::default();
    let merged = enc.merged_fast.as_ref().unwrap();
    let mut pre_handover_matches = 0usize;
    while merged.fast.next_match(&interleaved, &mut state).is_some() {
        pre_handover_matches += 1;
    }
    assert!(
        state.handed_over && pre_handover_matches > 0,
        "interleaved matches must still trip the work budget without refilling"
    );
    assert!(state.failed_work_bytes <= interleaved.len() / 2);
    assert_eq!(
        enc.encode(Some(hf.get_model()), &interleaved, false)
            .unwrap(),
        hf.encode(interleaved.as_str(), false).unwrap().get_ids(),
    );

    // Work-budget handover with fewer than HANDOVER_MISS_LIMIT (16) misses total.
    let miss_33 = format!("<d{}>", "a".repeat(30));
    let budget_text = format!("{miss_33}{miss_33}{miss_33}<dsml:");
    let mut budget_state = FastState::default();
    assert!(merged
        .fast
        .next_match(&budget_text, &mut budget_state)
        .is_none());
    assert!(budget_state.handed_over);
    assert!(
        budget_state.failed_work_bytes > 0
            && budget_state.failed_work_bytes <= budget_text.len() / 2
    );
    let got_budget = enc
        .encode(Some(hf.get_model()), &budget_text, false)
        .unwrap();
    let mut want_budget: Vec<u32> = format!("{miss_33}{miss_33}{miss_33}")
        .bytes()
        .map(u32::from)
        .collect();
    want_budget.push(259);
    assert_eq!(got_budget, want_budget);
    assert_eq!(
        got_budget,
        hf.encode(budget_text.as_str(), false).unwrap().get_ids()
    );

    let merged_mut = enc.merged_fast.as_mut().unwrap();
    for id in &mut merged_mut.ids {
        *id = 999;
    }
    let split_ids = |text: &str| -> Vec<u32> {
        enc.units(text, false, true)
            .as_slice()
            .iter()
            .filter_map(|seg| match *seg {
                Segment::Added(id) => Some(id),
                Segment::Text(_) => None,
            })
            .collect()
    };
    let straddling = format!("<｜begin｜>{miss_run}<dsml:");
    assert_eq!(
        split_ids(&straddling),
        vec![999, 259],
        "units must serve pre-handover match via merged_fast and post-handover via automata"
    );
    let handover_at_start = format!("{miss_run}<｜begin｜>｜DSML｜<dsml:");
    assert_eq!(
        split_ids(&handover_at_start),
        vec![256, 258, 259],
        "post-handover matches must be served by raw_added and normalized_added automata"
    );

    let tag = "<|end_of_msg|>";
    let tag_home = FxBuildHasher.hash_one(tag.as_bytes()) as usize & 3;
    let collider = (0u64..10_000)
        .map(|i| format!("<c{i:02}>"))
        .find(|cand| (FxBuildHasher.hash_one(cand.as_bytes()) as usize & 3) == tag_home)
        .expect("unequal-length slot collider");
    let (_, floor_enc) = byte_level_two_set_tokenizer("null", &[collider.as_str()], &[tag]);
    let floor_merged = floor_enc.merged_fast.as_ref().expect("merged fast");
    let mut floor_state = FastState::default();
    assert_eq!(
        floor_merged.fast.next_match(tag, &mut floor_state),
        Some((0..14, 1))
    );
    assert!(!floor_state.handed_over);
    assert_eq!(floor_state.failed_work_bytes, 1);
}

#[test]
fn merged_fast_handover_resumes_both_automata_at_relative_offset() {
    let (_, mut enc) = byte_level_two_set_tokenizer("null", &["<r0>", "<r1>"], &["<n0>", "<n1>"]);
    enc.merged_fast = MergedFast::try_build(
        Normalizer::None,
        &[
            Added::plain("<z0>".into(), 900),
            Added::plain("<z1>".into(), 901),
        ],
        &[Added::plain("<y0>".into(), 902)],
    );
    #[derive(Debug, PartialEq)]
    enum Seg<'t> {
        Text(&'t str),
        Added(u32),
    }
    fn segments<'t>(e: &NativeEncoder, text: &'t str) -> Vec<Seg<'t>> {
        let units = e.units(text, false, true);
        units
            .as_slice()
            .iter()
            .map(|seg| match *seg {
                Segment::Text(s) => Seg::Text(s),
                Segment::Added(id) => Seg::Added(id),
            })
            .collect()
    }
    let added_ids = |text: &str| -> Vec<u32> {
        segments(&enc, text)
            .into_iter()
            .filter_map(|seg| match seg {
                Seg::Added(id) => Some(id),
                Seg::Text(_) => None,
            })
            .collect()
    };
    let miss15 = "<x".repeat(usize::from(fast_added::HANDOVER_MISS_LIMIT) - 1);

    // Miss #16 at byte 30 sets state.at = 31; raw/norm automata must skip byte 30 and resume at 31.
    assert_eq!(added_ids(&format!("{miss15}<r0><r1><n1>")), vec![257, 259]);
    assert_eq!(added_ids(&format!("{miss15}<n0><n1><r1>")), vec![259, 257]);
    assert_eq!(added_ids(&format!("{miss15}<<r1>")), vec![257]);
    assert_eq!(added_ids(&format!("{miss15}<<n1>")), vec![259]);
    let with_cursor = format!("<z0>{miss15}<<r1><n1>");
    assert_eq!(
        segments(&enc, &with_cursor),
        vec![
            Seg::Added(900),
            Seg::Text(&with_cursor[4..35]),
            Seg::Added(257),
            Seg::Added(259),
        ]
    );

    // Late handover after a long plain prefix preserves the full text gap and exact literal IDs.
    let (hf_late, enc_late) = byte_level_two_set_tokenizer(
        "null",
        &["<r>", "<r_long_padding_token_1234567890>"],
        &["<n>"],
    );
    assert!(enc_late.merged_fast.is_some());
    let late = format!("{}{}<r><n>", "a".repeat(200), "<x".repeat(16));
    assert_eq!(
        segments(&enc_late, &late),
        vec![Seg::Text(&late[..232]), Seg::Added(256), Seg::Added(258)]
    );
    let mut want_late = vec![b'a' as u32; 200];
    for _ in 0..16 {
        want_late.extend_from_slice(&[b'<' as u32, b'x' as u32]);
    }
    want_late.extend_from_slice(&[256, 258]);
    let got_late = enc_late
        .encode(Some(hf_late.get_model()), &late, false)
        .unwrap();
    assert_eq!(got_late, want_late);
    assert_eq!(
        got_late,
        hf_late.encode(late.as_str(), false).unwrap().get_ids()
    );

    // Exhaustive short-text handovers across lengths 4..=96 covering miss and budget triggers.
    let miss_long = format!("<r{}>", "q".repeat(28));
    for len in 4..=96usize {
        for pat in [
            format!("{}{}<r><n>", "p".repeat(len), "<x".repeat(16)),
            format!("<r>{}{}<n>", "p".repeat(len), "<x".repeat(16)),
            format!("<n>{}{}<r>", "p".repeat(len), "<x".repeat(16)),
            format!("{}{miss_long}{miss_long}<n><r>", "p".repeat(len % 32)),
        ] {
            let text = &pat[..pat.len().min(len + 64)];
            let got = enc_late
                .encode(Some(hf_late.get_model()), text, false)
                .unwrap();
            let want = hf_late.encode(text, false).unwrap().get_ids().to_vec();
            assert_eq!(
                got, want,
                "short handover mismatch at len={len} on {text:?}"
            );
        }
    }
}

#[test]
fn serial_stream_merged_fast_matches_materialized_on_edges_handover_declined_and_registries() {
    let materialized = |enc: &NativeEncoder,
                        model: Option<&ModelWrapper>,
                        text: &str,
                        at_start: bool|
     -> Result<Vec<u32>, Fallback> {
        let units = enc.units(text, false, true);
        let mut ids = Vec::new();
        let mut mapped = String::new();
        let mut cache = enc.piece_cache_for_text(text.len());
        enc.encode_serial(
            model,
            units.as_slice(),
            text.len() >= WORD_SCAN_MIN_BYTES,
            at_start,
            &mut mapped,
            &mut ids,
            &mut cache,
        )?;
        Ok(ids)
    };
    let streamed = |enc: &NativeEncoder,
                    model: Option<&ModelWrapper>,
                    text: &str|
     -> Result<Vec<u32>, Fallback> {
        let merged = enc.merged_fast.as_ref().expect("merged_fast");
        let mut ids = Vec::new();
        let mut cache = enc.piece_cache_for_text(text.len());
        enc.encode_serial_merged_fast(
            model,
            merged,
            text,
            text.len() >= WORD_SCAN_MIN_BYTES,
            &mut ids,
            &mut cache,
        )?;
        Ok(ids)
    };

    // 1. BPE merged_fast: edges, consecutive added, handover boundaries, waiting tail, framed.
    let (mut hf_bpe, _) = byte_level_two_set_tokenizer(
        "null",
        &["<bos>", "<eos>", "<r>", "<r_long_padding_token_1234567890>"],
        &["<n>"],
    );
    let bos_id = hf_bpe.token_to_id("<bos>").expect("<bos> id");
    let eos_id = hf_bpe.token_to_id("<eos>").expect("<eos> id");
    assert_ne!(bos_id, eos_id);
    hf_bpe.with_post_processor(Some(PostProcessorWrapper::Template(template(
        "<bos> $A <eos>",
        vec![
            SpecialToken::from(("<bos>".to_owned(), bos_id)),
            SpecialToken::from(("<eos>".to_owned(), eos_id)),
        ],
    ))));
    let enc_bpe = NativeEncoder::from_tokenizer(&hf_bpe).expect("framed merged_fast encoder");
    assert!(enc_bpe.merged_fast.is_some());
    assert_eq!(enc_bpe.frame.before, vec![bos_id]);
    assert_eq!(enc_bpe.frame.after, vec![eos_id]);
    let miss_lim = usize::from(fast_added::HANDOVER_MISS_LIMIT);
    let miss_long = format!("<r{}>", "q".repeat(28));
    let mut bpe_cases: Vec<String> = vec![
        String::new(),
        "hello world".into(),
        "<r>".into(),
        "<r><n><r>".into(),
        "<r>lead".into(),
        "tail<n>".into(),
        "ab<r>cd<n>ef".into(),
        format!("<r>{}tail words after last match", "w ".repeat(24)),
        format!("{}<r><n>", "<x".repeat(miss_lim - 1)),
        format!("{}<r><n>", "<x".repeat(miss_lim)),
        format!("{}<r><n>", "<x".repeat(miss_lim + 1)),
        format!("{}<<r><n>", "<x".repeat(miss_lim - 1)),
        format!("<r>{}<<r><n>", "<x".repeat(miss_lim - 1)),
        format!("{}<<n><r>", "<x".repeat(miss_lim - 1)),
        format!("<r>{}<n>tail", "<x".repeat(miss_lim - 1)),
        format!("<r>{}<n>tail", "<x".repeat(miss_lim)),
        format!("<r>{}<n>tail", "<x".repeat(miss_lim + 1)),
        format!("{miss_long}<r>end"),
        format!("{miss_long}{miss_long}<n>end"),
        format!("<r>{miss_long}{miss_long}<n>end"),
    ];
    let mut rng = 0x5EED_CAFE_1234_9876u64;
    let atoms = [
        "a",
        " ",
        "word",
        "<r>",
        "<n>",
        "<x",
        "<<",
        "123",
        "é",
        "中",
        "人工智能",
        "😀",
        "—",
    ];
    for _ in 0..256 {
        let mut s = String::new();
        for _ in 0..=((rng % 24) as usize) {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            s.push_str(atoms[(rng as usize) % atoms.len()]);
        }
        bpe_cases.push(s);
    }
    for text in &bpe_cases {
        let got = streamed(&enc_bpe, Some(hf_bpe.get_model()), text).unwrap();
        let want = materialized(&enc_bpe, Some(hf_bpe.get_model()), text, true).unwrap();
        assert_eq!(got, want, "bpe mismatch text={text:?}");
        let unframed = enc_bpe
            .encode_with(Some(hf_bpe.get_model()), text, false, false)
            .unwrap();
        let framed = enc_bpe
            .encode_with(Some(hf_bpe.get_model()), text, false, true)
            .unwrap();
        assert_eq!(
            unframed,
            hf_bpe.encode(text.as_str(), false).unwrap().get_ids(),
            "framed=false text={text:?}"
        );
        assert_eq!(
            framed,
            hf_bpe.encode(text.as_str(), true).unwrap().get_ids(),
            "framed=true text={text:?}"
        );
        assert_ne!(framed, unframed, "non-empty frame must change ids");
        assert_eq!(framed.first().copied(), Some(bos_id));
        assert_eq!(framed.last().copied(), Some(eos_id));
    }

    // 1b. Seeded waiting misses require `answer_rest` before return (text tail, added tail, cold).
    let (mut wait_tok, _) = waiting_fixture();
    wait_tok
        .add_special_tokens([AddedToken::from("<r>", true)])
        .unwrap();
    wait_tok
        .add_tokens([AddedToken::from("<n>", false).normalized(true)])
        .unwrap();
    let wait_enc = seeded(&wait_tok);
    assert!(wait_enc.misses_wait && wait_enc.merged_fast.is_some());
    for wait_sample in ["<r>xy ab xy ab xy ab", "xy ab xy ab <r>", "xy ab <r>"] {
        let wait_got = wait_enc
            .encode_with(Some(wait_tok.get_model()), wait_sample, false, false)
            .unwrap();
        let wait_want = wait_tok
            .encode(wait_sample, false)
            .unwrap()
            .get_ids()
            .to_vec();
        assert_eq!(wait_got, wait_want, "waiting tail sample={wait_sample:?}");
    }
    let handover_wait_samples = [
        format!("xy ab {}<r>", "<x".repeat(miss_lim)),
        format!("xy ab <r>xy ab {}<n>", "<x".repeat(miss_lim)),
    ];
    for wait_sample in &handover_wait_samples {
        let fresh_wait_enc = seeded(&wait_tok);
        assert!(fresh_wait_enc.misses_wait && fresh_wait_enc.merged_fast.is_some());
        let wait_got = fresh_wait_enc
            .encode_with(Some(wait_tok.get_model()), wait_sample, false, false)
            .unwrap();
        let wait_want = wait_tok
            .encode(wait_sample.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        assert_eq!(
            wait_got, wait_want,
            "cold handover waiting tail sample={wait_sample:?}"
        );
        let wait_mat = materialized(
            &fresh_wait_enc,
            Some(wait_tok.get_model()),
            wait_sample,
            true,
        )
        .unwrap();
        assert_eq!(
            wait_got, wait_mat,
            "cold handover waiting mat sample={wait_sample:?}"
        );
    }
    let cold_wait_enc = NativeEncoder::from_tokenizer(&wait_tok).expect("cold wait encoder");
    let cold_got = cold_wait_enc
        .encode_with(Some(wait_tok.get_model()), "xy ab <r>", false, false)
        .unwrap();
    let cold_want = wait_tok
        .encode("xy ab <r>", false)
        .unwrap()
        .get_ids()
        .to_vec();
    assert_eq!(cold_got, cold_want, "cold waiting tail before added token");

    // 2. Fallback::PieceDeclined matches materialized path on all 3 exits; next call starts clean.
    let mut decl_tok = byte_level_tokenizer_without_0x7f(Some("<unk>"), true, &["<r>"]);
    decl_tok
        .add_tokens([AddedToken::from("<n>", false).normalized(true)])
        .unwrap();
    let mut decl_enc = NativeEncoder::from_tokenizer(&decl_tok).expect("declined encoder");
    decl_enc.misses_wait = true;
    let decl_merged = decl_enc.merged_fast.as_ref().expect("merged_fast");
    let declined_samples = [
        "<r>xy ab !!!!!!!!!!!!!!!!!!!!\x7F<n>".to_string(),
        format!(
            "<r>{} xy ab !!!!!!!!!!!!!!!!!!!!\x7F",
            "<x".repeat(miss_lim)
        ),
        "<r>xy ab !!!!!!!!!!!!!!!!!!!!\x7F".to_string(),
    ];
    for sample in &declined_samples {
        let mut s_ids = Vec::new();
        let mut s_cache = PieceCache::with_share(decl_enc.piece_cache_share());
        let s_err = decl_enc.encode_serial_merged_fast(
            None,
            decl_merged,
            sample,
            false,
            &mut s_ids,
            &mut s_cache,
        );
        assert_eq!(s_err, Err(Fallback::PieceDeclined), "stream {sample:?}");

        let mut m_ids = Vec::new();
        let mut m_mapped = String::new();
        let units = decl_enc.units(sample, false, true);
        let mut m_cache = PieceCache::with_share(decl_enc.piece_cache_share());
        let m_err = decl_enc.encode_serial(
            None,
            units.as_slice(),
            false,
            true,
            &mut m_mapped,
            &mut m_ids,
            &mut m_cache,
        );
        assert_eq!(m_err, Err(Fallback::PieceDeclined), "mat {sample:?}");
        assert_eq!(s_ids, m_ids, "ids pushed before decline {sample:?}");
        assert!(!s_ids.is_empty(), "pre-decline ids pushed {sample:?}");
        assert_eq!(
            decl_enc.encode_with(None, sample, false, false),
            Err(Fallback::PieceDeclined),
            "encode_with error matches {sample:?}"
        );
        let clean = "<r>xy ab<n>";
        assert_eq!(
            decl_enc.encode_with(None, clean, false, false).unwrap(),
            decl_tok.encode(clean, false).unwrap().get_ids(),
            "next call after decline clears waiting via piece_cache_for_call"
        );
    }

    // 3. Registries (inside, last_long, threads, waiting) across 5 scenarios + 8 threads.
    let (hf_reg, mut enc_reg) = byte_level_two_set_tokenizer("null", &["<r>"], &["<n>"]);
    enc_reg.processors = 1;
    let reg_scenarios = [
        (
            "text_and_added",
            format!("<r>{}<n>", "xy ".repeat(READ_BACK_MIN_BYTES)),
            true,
        ),
        ("added_only", "<r><n>".repeat(READ_BACK_MIN_BYTES / 3), true),
        (
            "handover",
            format!(
                "<r>{}{}<n>tail",
                "xy ".repeat(READ_BACK_MIN_BYTES),
                "<x".repeat(miss_lim)
            ),
            true,
        ),
        ("short_below_read_back", "<r>xy ab<n>".to_string(), false),
    ];
    for (label, text, is_long) in &reg_scenarios {
        for (others, noted) in [(1usize, *is_long), (0usize, false)] {
            enc_reg.inside.store(others, Ordering::Relaxed);
            enc_reg.thread_piece_cache().borrow_mut().last_long = None;
            let got = enc_reg
                .encode_with(Some(hf_reg.get_model()), text, false, false)
                .unwrap();
            let want = materialized(&enc_reg, Some(hf_reg.get_model()), text, true).unwrap();
            assert_eq!(got, want, "registry {label}");
            let c = enc_reg.thread_piece_cache().borrow();
            assert_eq!(c.last_long.is_some(), noted, "{label} last_long {others}");
            assert!(c.waiting.is_empty(), "{label} waiting empty");
            drop(c);
            assert_eq!(
                enc_reg.inside.load(Ordering::Relaxed),
                others,
                "{label} inside"
            );
        }
    }
    let long_decl = format!(
        "<r>{}xy ab !!!!!!!!!!!!!!!!!!!!\x7F",
        "xy ".repeat(READ_BACK_MIN_BYTES)
    );
    assert_eq!(
        decl_enc.encode_with(None, &long_decl, false, false),
        Err(Fallback::PieceDeclined)
    );
    assert_eq!(
        decl_enc.inside.load(Ordering::Relaxed),
        0,
        "declined releases inside"
    );
    assert_eq!(
        decl_enc
            .encode_with(None, "<r>xy ab<n>", false, false)
            .unwrap(),
        decl_tok.encode("<r>xy ab<n>", false).unwrap().get_ids()
    );

    let enc_ref = &enc_reg;
    let hf_ref = &hf_reg;
    let barrier = std::sync::Barrier::new(8);
    let bar_ref = &barrier;
    let results = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..8usize {
            let s = format!("<r>thread {t} hello<n>world");
            let want = hf_ref.encode(s.as_str(), false).unwrap().get_ids().to_vec();
            handles.push(scope.spawn(move || {
                bar_ref.wait();
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    enc_ref.encode_with(Some(hf_ref.get_model()), &s, false, false)
                }));
                // Keep all 8 workers alive until each has registered: `thread_local` reuses
                // exited thread IDs, which would let a peer skip `threads.fetch_add`.
                bar_ref.wait();
                let seen_threads = enc_ref.threads.load(Ordering::Relaxed);
                (t, outcome, seen_threads, want)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    for (t, outcome, seen_threads, want) in results {
        let got = outcome
            .unwrap_or_else(|_| panic!("worker {t} panicked inside encode_with"))
            .unwrap_or_else(|e| panic!("worker {t} encode_with err: {e:?}"));
        assert_eq!(got, want, "worker {t} ids");
        assert_eq!(seen_threads, 9, "worker {t} concurrent threads registered");
    }
    assert_eq!(
        enc_reg.inside.load(Ordering::Relaxed),
        0,
        "8-thread inside=0"
    );
    assert_eq!(
        enc_reg.threads.load(Ordering::Relaxed),
        9,
        "main + 8 threads registered"
    );
}

#[test]
fn serial_stream_dispatch_guards_all_conditions() {
    // All 4 conditions for `encode_units_merged_fast`:
    // (1) !parallel, (2) merged_fast.is_some(), (3) Normalizer::None (no gaps),
    // (4) added-token entry (`encode_with`, not `encode_plain`).
    let long_cuttable = "<r>hello world <n>foo bar ".repeat((PARALLEL_MIN_BYTES / 26) + 16);
    assert!(long_cuttable.len() >= PARALLEL_MIN_BYTES);
    let tag_dense = "<r>a<n>b".repeat(INLINE_UNITS);

    #[derive(Clone, Copy)]
    enum Mode {
        AllTrueSerial,
        NegParallel,
        NegNoMergedFast,
        NegNormalizerGaps,
        NegEncodePlain,
    }
    let table = [
        ("all_true_serial", Mode::AllTrueSerial),
        ("neg_parallel", Mode::NegParallel),
        ("neg_no_merged_fast", Mode::NegNoMergedFast),
        ("neg_normalizer_gaps", Mode::NegNormalizerGaps),
        ("neg_encode_plain", Mode::NegEncodePlain),
    ];

    for (label, mode) in table {
        assert!(
            rayon::current_thread_index().is_none(),
            "{label}: test thread must not be a rayon pool worker"
        );
        MERGED_FAST_SERIAL_CALLS.with(|n| n.set(0));
        UNITS_MATERIALIZED.with(|n| n.set(0));
        match mode {
            Mode::AllTrueSerial => {
                let (hf, enc) = byte_level_two_set_tokenizer("null", &["<r>"], &["<n>"]);
                assert!(enc.merged_fast.is_some());
                assert_eq!(enc.normalizer, Normalizer::None);
                assert!(enc.chars.is_none());
                let got = enc
                    .encode_with(Some(hf.get_model()), &long_cuttable, false, false)
                    .unwrap();
                assert_eq!(
                    MERGED_FAST_SERIAL_CALLS.with(Cell::get),
                    1,
                    "{label}: must enter encode_units_merged_fast"
                );
                assert_eq!(
                    UNITS_MATERIALIZED.with(Cell::get),
                    0,
                    "{label}: must not materialize Units"
                );
                assert!(
                    enc.piece_cache.get().is_some(),
                    "{label}: serial streamed path must register caller cache"
                );
                assert_eq!(enc.callers.load(Ordering::Relaxed), 1, "{label}: callers");
                assert_eq!(enc.threads.load(Ordering::Relaxed), 1, "{label}: threads");
                assert_eq!(
                    got,
                    hf.encode(long_cuttable.as_str(), false).unwrap().get_ids(),
                    "{label}: ids"
                );
                let dense_got = enc
                    .encode_with(Some(hf.get_model()), &tag_dense, false, false)
                    .unwrap();
                assert_eq!(
                    MERGED_FAST_SERIAL_CALLS.with(Cell::get),
                    2,
                    "{label}: tag-dense input (> INLINE_UNITS) must stream"
                );
                assert_eq!(
                    UNITS_MATERIALIZED.with(Cell::get),
                    0,
                    "{label}: tag-dense input (> INLINE_UNITS) must not materialize Units"
                );
                assert_eq!(
                    dense_got,
                    hf.encode(tag_dense.as_str(), false).unwrap().get_ids(),
                    "{label}: tag-dense ids"
                );
            }
            Mode::NegParallel => {
                let (hf, enc) = byte_level_two_set_tokenizer("null", &["<r>"], &["<n>"]);
                assert!(enc.merged_fast.is_some());
                let got = enc
                    .encode_with(Some(hf.get_model()), &long_cuttable, true, false)
                    .unwrap();
                assert_eq!(
                    MERGED_FAST_SERIAL_CALLS.with(Cell::get),
                    0,
                    "{label}: parallel must not enter encode_units_merged_fast"
                );
                assert!(
                    enc.piece_cache.get().is_none(),
                    "{label}: parallel path must not run streamed serial on caller thread"
                );
                assert_eq!(
                    enc.callers.load(Ordering::Relaxed),
                    0,
                    "{label}: parallel path must register zero non-pool callers"
                );
                assert!(
                    enc.threads.load(Ordering::Relaxed) >= 1,
                    "{label}: rayon workers must execute parallel units"
                );
                assert_eq!(
                    got,
                    hf.encode(long_cuttable.as_str(), false).unwrap().get_ids(),
                    "{label}: ids"
                );
            }
            Mode::NegNoMergedFast => {
                let (hf, enc) = byte_level_two_set_tokenizer("null", &[], &[]);
                assert!(enc.merged_fast.is_none(), "{label}: no merged_fast matcher");
                let sample = "hello world foo bar";
                let got = enc
                    .encode_with(Some(hf.get_model()), sample, false, false)
                    .unwrap();
                assert_eq!(
                    MERGED_FAST_SERIAL_CALLS.with(Cell::get),
                    0,
                    "{label}: no merged_fast must not enter encode_units_merged_fast"
                );
                assert_eq!(
                    got,
                    hf.encode(sample, false).unwrap().get_ids(),
                    "{label}: ids"
                );
            }
            Mode::NegNormalizerGaps => {
                let (hf, enc) =
                    byte_level_two_set_tokenizer(r#"{"type":"NFC"}"#, &["<r>"], &["<n>"]);
                assert_ne!(enc.normalizer, Normalizer::None, "{label}: has normalizer");
                assert!(enc.merged_fast.is_none(), "{label}: normalizer disables");
                let gapped = "e\u{0301}<r>hello<n>";
                let got = enc
                    .encode_with(Some(hf.get_model()), gapped, false, false)
                    .unwrap();
                assert_eq!(
                    MERGED_FAST_SERIAL_CALLS.with(Cell::get),
                    0,
                    "{label}: gapped NFC must not enter encode_units_merged_fast"
                );
                assert_eq!(
                    got,
                    hf.encode(gapped, false).unwrap().get_ids(),
                    "{label}: gapped NFC ids"
                );
            }
            Mode::NegEncodePlain => {
                let (hf, enc) = byte_level_two_set_tokenizer("null", &["<r>"], &["<n>"]);
                assert!(enc.merged_fast.is_some());
                let sample = "<r>hello<n>";
                let plain = enc
                    .encode_plain(Some(hf.get_model()), sample, true)
                    .unwrap();
                assert_eq!(
                    MERGED_FAST_SERIAL_CALLS.with(Cell::get),
                    0,
                    "{label}: encode_plain must not enter encode_units_merged_fast"
                );
                let added = enc
                    .encode_with(Some(hf.get_model()), sample, false, false)
                    .unwrap();
                assert_ne!(
                    plain, added,
                    "{label}: encode_plain must not take merged_fast added-token stream"
                );
                let plain_mat = enc
                    .encode_units(Some(hf.get_model()), sample, false, false, false, true)
                    .unwrap();
                assert_eq!(plain, plain_mat, "{label}: matches plain encode_units");
            }
        }
    }
}

#[test]
fn ranges_equal_verifies_controls_gaps_prefixes_and_invalid_spans() {
    let tokens = deepseek_shaped_added(&[
        "<｜DSML｜",
        "<｜DSML｜call>",
        "<x",
        "<x<think>",
        "<a<｜User｜>",
    ]);
    let matcher = ControlMatcher::build(&tokens)
        .expect("build")
        .expect("non-empty");
    assert!(matcher.fast.is_some());

    let fast_before = RANGES_EQUAL_FAST_CALLS.with(Cell::get);
    let fb_before = RANGES_EQUAL_FALLBACK_CALLS.with(Cell::get);
    let pfx_before = RANGES_EQUAL_PREFIX_NFA_CALLS.with(Cell::get);

    let clean = "<｜User｜>hello<｜Assistant｜><think>";
    let true_spans: Vec<Range<usize>> = matcher.added.ranges(clean).collect();
    assert_eq!(true_spans.len(), 3);
    assert!(matcher.ranges_equal(clean, &true_spans));
    assert!(!matcher.ranges_equal(clean, &true_spans[..2]));
    let mut extra = true_spans.clone();
    extra.push(clean.len()..clean.len());
    assert!(!matcher.ranges_equal(clean, &extra));
    let mut shifted = true_spans.clone();
    shifted[1] = (shifted[1].start + 1)..shifted[1].end;
    assert!(!matcher.ranges_equal(clean, &shifted));
    assert!(!matcher.ranges_equal(clean, &[true_spans[1].clone(), true_spans[0].clone()]));
    assert!(!matcher.ranges_equal(clean, &[0..true_spans[0].end, 0..true_spans[0].end]));
    assert!(!matcher.ranges_equal("<think>", &[0..7, 0..7]));
    assert!(!matcher.ranges_equal(clean, std::slice::from_ref(&(0..clean.len() + 1))));
    // Byte 2 lies inside the 3-byte UTF-8 '｜' in `<｜User｜>`.
    assert!(!matcher.ranges_equal(clean, std::slice::from_ref(&(0..2))));

    let forged_mid = "<｜User｜>a<think>b<｜Assistant｜>";
    let outer = vec![
        0.."<｜User｜>".len(),
        forged_mid.len() - "<｜Assistant｜>".len()..forged_mid.len(),
    ];
    assert!(!matcher.ranges_equal(forged_mid, &outer));
    let forged_tail = "<｜User｜>ok｜DSML｜";
    assert!(!matcher.ranges_equal(forged_tail, std::slice::from_ref(&(0.."<｜User｜>".len()))));

    let cross = "x<a<｜User｜>";
    let user_start = cross.find("<｜User｜>").expect("user");
    assert!(!matcher.ranges_equal(cross, std::slice::from_ref(&(user_start..cross.len()))));

    let pfx_ok = "<｜DSML｜plain";
    assert!(matcher.ranges_equal(pfx_ok, std::slice::from_ref(&(0.."<｜DSML｜".len()))));
    let pfx_long = "<｜DSML｜call>";
    assert!(!matcher.ranges_equal(pfx_long, std::slice::from_ref(&(0.."<｜DSML｜".len()))));
    assert!(matcher.ranges_equal(pfx_long, std::slice::from_ref(&(0..pfx_long.len()))));
    let adj_text = "<x<think>";
    let adj_split = [0.."<x".len(), "<x".len()..adj_text.len()];
    assert!(!matcher.ranges_equal(adj_text, &adj_split));

    assert_eq!(RANGES_EQUAL_FAST_CALLS.with(Cell::get), fast_before + 16);
    assert_eq!(RANGES_EQUAL_FALLBACK_CALLS.with(Cell::get), fb_before);
    assert_eq!(
        RANGES_EQUAL_PREFIX_NFA_CALLS.with(Cell::get),
        pfx_before + 3
    );
}

#[test]
fn exact_controls_handles_collisions_wraparound_prefixes_and_extensions() {
    let mut tokens: Vec<Added> = (0..1000u32)
        .map(|i| Added::plain(format!("<｜place▁holder▁no▁{i}｜>"), 1000 + i))
        .collect();
    tokens.push(Added::plain("<｜place▁holder▁no▁0｜>ext".to_owned(), 2000));
    let cap = (tokens.len() + 2)
        .checked_mul(2)
        .unwrap()
        .next_power_of_two();
    let mask = cap - 1;
    let mut wrap_keys = 0u32;
    let mut probe = 0u32;
    while wrap_keys < 2 {
        let s = format!("<｜wrap_{probe}｜>");
        if FxBuildHasher.hash_one(s.as_bytes()) as usize & mask == mask {
            tokens.push(Added::plain(s, 3000 + wrap_keys));
            wrap_keys += 1;
        }
        probe += 1;
    }
    let exact = ExactControls::build(&tokens).expect("exact table");
    assert_eq!(exact.buckets.len(), cap);
    let mut collisions = 0usize;
    let mut wraparounds = 0usize;
    for token in &tokens {
        let key = token.content.as_bytes();
        let home = FxBuildHasher.hash_one(key) as usize & mask;
        let mut slot = home;
        let mut steps = 0usize;
        loop {
            let entry = exact.buckets[slot];
            assert_ne!(entry, ExactControls::EMPTY, "missing {token:?}");
            let (start, packed) = exact.spans[entry as usize];
            let len = (packed & !ExactControls::NON_PREFIX_BIT) as usize;
            if &exact.bytes[start as usize..start as usize + len] == key {
                break;
            }
            steps += 1;
            let next = (slot + 1) & mask;
            if next < slot {
                wraparounds += 1;
            }
            slot = next;
        }
        if steps > 0 {
            collisions += 1;
        }
        let expected_non_prefix = token.content != "<｜place▁holder▁no▁0｜>";
        assert_eq!(
            exact.get(key),
            Some(expected_non_prefix),
            "{}",
            token.content
        );
        assert_eq!(
            exact.get(&key[..key.len() - 1]),
            None,
            "prefix of {}",
            token.content
        );
        let ext = format!("{}x", token.content);
        assert_eq!(
            exact.get(ext.as_bytes()),
            None,
            "extension of {}",
            token.content
        );
    }
    assert!(collisions > 0, "1003 keys must exercise collision probing");
    assert!(
        wraparounds > 0,
        "two keys hashing to mask must wrap around bucket 0"
    );
}

#[test]
fn ranges_equal_falls_back_for_flagged_and_non_first_bytes_vocabularies() {
    let mut lstrip_tokens = deepseek_shaped_added(&[]);
    lstrip_tokens[1].lstrip = true;
    let lstrip_matcher = ControlMatcher::build(&lstrip_tokens)
        .expect("build")
        .expect("non-empty");
    assert!(lstrip_matcher.fast.is_none());

    let mut rstrip_tokens = deepseek_shaped_added(&[]);
    rstrip_tokens[1].rstrip = true;
    let rstrip_matcher = ControlMatcher::build(&rstrip_tokens)
        .expect("build")
        .expect("non-empty");
    assert!(rstrip_matcher.fast.is_none());

    let one_lead = ControlMatcher::build(&[
        Added::plain("<bos>".into(), 1),
        Added::plain("<eos>".into(), 2),
    ])
    .expect("build")
    .expect("non-empty");
    assert!(one_lead.fast.is_none());

    let fast_before = RANGES_EQUAL_FAST_CALLS.with(Cell::get);
    let fb_before = RANGES_EQUAL_FALLBACK_CALLS.with(Cell::get);

    let ltext = " <｜User｜>";
    let ltrue: Vec<Range<usize>> = lstrip_matcher.added.ranges(ltext).collect();
    assert_eq!(ltrue, vec![0..ltext.len()]);
    assert!(lstrip_matcher.ranges_equal(ltext, &ltrue));
    assert!(!lstrip_matcher.ranges_equal(ltext, std::slice::from_ref(&(1..ltext.len()))));

    let rtext = "<｜User｜> ";
    let rtrue: Vec<Range<usize>> = rstrip_matcher.added.ranges(rtext).collect();
    assert_eq!(rtrue, vec![0..rtext.len()]);
    assert!(rstrip_matcher.ranges_equal(rtext, &rtrue));

    assert!(one_lead.ranges_equal("<bos>hi<eos>", &[0..5, 7..12]));

    assert_eq!(RANGES_EQUAL_FAST_CALLS.with(Cell::get), fast_before);
    assert_eq!(RANGES_EQUAL_FALLBACK_CALLS.with(Cell::get), fb_before + 4);
}

#[test]
fn a_normalized_added_token_across_a_cut_stays_whole() {
    let mut state = 0x0F1E_2D3C_4B5A_6978u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "normalized-words")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let foo_bar = tokenizer.token_to_id("foo bar").expect("the added token");
    let mut text = "x".repeat(PARALLEL_CHUNK_BYTES + 5);
    text.push_str("foo bar");
    text.push_str(&long_text(&mut state, &[], 3 * PARALLEL_CHUNK_BYTES));
    let units = native.units(&text, true, true);
    let units = units.as_slice();
    assert!(
        units
            .iter()
            .any(|unit| matches!(unit, Segment::Added(id) if *id == foo_bar)),
        "the added token is a unit of its own ({} units)",
        units.len()
    );
    assert!(units.len() >= 4, "{} units", units.len());
    let pooled = native
        .encode_with(Some(tokenizer.get_model()), &text, true, false)
        .expect("pooled");
    let serial = native
        .encode_with(Some(tokenizer.get_model()), &text, false, false)
        .expect("serial");
    let reference = tokenizer
        .encode(text.as_str(), false)
        .expect("encode")
        .get_ids()
        .to_vec();
    assert_eq!(pooled, serial, "the pool changed the ids");
    assert_eq!(pooled, reference, "against the reference");
    assert!(pooled.contains(&foo_bar), "the token's id is in the ids");
}

#[test]
fn chunking_goes_on_past_a_stretch_without_candidates() {
    let mut state = 0x7E57_C0DE_0BAD_F00Du64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "cl100k-ignore-merges")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let mut text = "0.125, -3.5, 42, ".repeat(PARALLEL_CHUNK_BYTES / 8);
    assert!(text.len() > 2 * PARALLEL_CHUNK_BYTES);
    text.push_str(&long_text(&mut state, &[], 4 * PARALLEL_CHUNK_BYTES));
    let units = native.units(&text, true, true);
    let units = units.as_slice();
    assert!(
        units.len() > 2,
        "{} units: the prose after the table is chunked",
        units.len()
    );
    let pooled = native
        .encode_with(Some(tokenizer.get_model()), &text, true, false)
        .expect("pooled");
    let serial = native
        .encode_with(Some(tokenizer.get_model()), &text, false, false)
        .expect("serial");
    let reference = tokenizer
        .encode(text.as_str(), false)
        .expect("encode")
        .get_ids()
        .to_vec();
    assert_eq!(pooled, serial, "the pool changed the ids");
    assert_eq!(pooled, reference, "against the reference");
}

#[test]
fn stable_cuts_leave_the_pieces_as_they_are() {
    let mut state = 0x0BAD_CAFE_F00D_0001u64;
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
        let text = long_text(&mut state, &[], 2 * PARALLEL_MIN_BYTES);
        let text = normalize(&text, shape.normalizer, None).into_owned();
        let whole: Vec<String> = {
            let mut out = Vec::new();
            native.staged_pieces(&text, |piece| out.push(piece.to_owned()));
            out
        };
        let mut chunked = Vec::new();
        let units = native.units(&text, true, true);
        let units = units.as_slice();
        if native.end_anchored || native.mapped_from.is_some() {
            assert_eq!(
                units.len(),
                1,
                "{}: a cut under the end anchor or the image",
                shape.name
            );
            continue;
        }
        assert!(
            units.len() >= 2,
            "{}: no cut in {} bytes",
            shape.name,
            text.len()
        );
        for unit in units {
            let Segment::Text(chunk) = unit else {
                panic!("no added tokens in this text");
            };
            native.staged_pieces(chunk, |piece| chunked.push(piece.to_owned()));
        }
        assert_eq!(chunked, whole, "{}: a cut split a piece", shape.name);
    }
}

#[test]
fn ids_match_tokenizers_on_random_text_for_every_shape() {
    let mut state = 0x0F0F_1234_ABCD_9876u64;
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = seeded(&tokenizer);
        let added: Vec<&str> = shape
            .special
            .iter()
            .copied()
            .chain(shape.added.iter().map(|(s, _)| *s))
            .chain(shape.stripped.iter().map(|(s, _, _, _)| *s))
            .collect();
        for round in 0..2000 {
            let text = random_text(&mut state, 1 + round % 40, &added);
            let reference = tokenizer
                .encode(text.as_str(), false)
                .expect("encode")
                .get_ids()
                .to_vec();
            let ids = native
                .encode(Some(tokenizer.get_model()), &text, false)
                .unwrap_or_else(|fallback| {
                    panic!("{}: declined {text:?} as {fallback:?}", shape.name)
                });
            assert_eq!(ids, reference, "{}: {text:?}", shape.name);
        }
    }
}

#[test]
fn fixed_texts_match_tokenizers_for_every_shape() {
    let handed = "let x = a[1]; // one, two\n".repeat(64);
    let texts = [
        "",
        " ",
        "\n\n",
        "Hello, world!",
        "I'm testing: 12345\nsecond line.",
        "Cafe\u{301} 中文🙂 — naïve",
        "  leading  and trailing  ",
        "<|im_start|>assistant\nHello<|im_end|>",
        "<|im_start|>user\n<tool_call>{\"a\": 1}</tool_call><|im_end|>\n",
        "WE'LL see what IT'S worth; they'd know, I'VE heard, you're, he's, isn'T",
        "x'ſ y'ſ",
        "1234567890 ١٢٣ ๑๒๓๔",
        "日本語のテキスト、한국어 텍스트, 中文文本。",
        "ครับ ผม ชื่อ นาย คำ ไทย",
        "कृपया यह पढ़ें और समझें",
        "একটি নতুন প্রোগ্রাম 16টি",
        "ఒక కొత్త కార్యక్రమం",
        "يَتَلَقَّى مَرْحَبًا",
        "fn main() { println!(\"hi\"); }\n\n\n// done\r\n",
        "a\tb\u{A0}c\u{3000}d\u{2028}e",
        "<｜begin▁of▁sentence｜>hello<｜User｜>q<｜tool▁call▁begin｜>x<｜fim▁hole｜>",
        "[e~[hello]~b] and [e~ half",
        handed.as_str(),
    ];
    let mut state = 0x7777_1111_2222_3333u64;
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = seeded(&tokenizer);
        for text in texts {
            let reference = tokenizer
                .encode(text, false)
                .expect("encode")
                .get_ids()
                .to_vec();
            let ids = native
                .encode(Some(tokenizer.get_model()), text, false)
                .unwrap_or_else(|fallback| {
                    panic!("{}: declined {text:?} as {fallback:?}", shape.name)
                });
            assert_eq!(ids, reference, "{}: {text:?}", shape.name);
        }
    }
}

const LETTERS_ONLY: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn cluster_model(letter: &str, marks: &str) -> BPE {
    let table = bytes_char();
    let mut alphabet: Vec<char> = table.to_vec();
    alphabet.sort_unstable();
    let mut vocab = Vocab::default();
    for ch in alphabet {
        let next = vocab.len() as u32;
        vocab.insert(ch.to_string(), next);
    }
    let mut merges = Merges::new();
    let mut learn = |left: String, right: String| {
        let merged = format!("{left}{right}");
        if !vocab.contains_key(&merged) {
            let next = vocab.len() as u32;
            vocab.insert(merged.clone(), next);
            merges.push((left, right));
        }
        merged
    };
    let mut chain = |word: &str| {
        let mut mapped = word.bytes().map(|b| table[usize::from(b)].to_string());
        let mut token = mapped.next().expect("a non-empty word");
        for right in mapped {
            token = learn(token, right);
        }
        token
    };
    let letter = chain(letter);
    let marks = chain(marks);
    learn(letter, marks);
    BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .expect("bpe")
}

fn split_tokenizer(pattern: &str, model: BPE) -> HfTokenizer {
    let mut tokenizer = HfTokenizer::new(model);
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::NFC(NFC)))
        .expect("normalizer");
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(pattern, SplitDelimiterBehavior::Isolated, false),
        byte_level(false),
    ]))));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    tokenizer.with_post_processor(Some(ByteLevelProcessor::default().trim_offsets(false)));
    tokenizer
}

fn native_pieces(native: &NativeEncoder, text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    native.staged_pieces(text, |piece| pieces.push(piece.to_owned()));
    pieces
}

fn marks_stay_with_their_letter(letter: &str, marks: &str, sentence: &str) {
    let cluster = format!("{letter}{marks}");
    let model = || cluster_model(letter, marks);
    let with_marks = split_tokenizer(QWEN35, model());
    let letters_only = split_tokenizer(LETTERS_ONLY, model());
    let native_with_marks = NativeEncoder::from_tokenizer(&with_marks).expect("native path");
    let native_letters_only = NativeEncoder::from_tokenizer(&letters_only).expect("native path");
    assert_eq!(
        native_pieces(&native_with_marks, &cluster),
        std::slice::from_ref(&cluster)
    );
    assert_eq!(
        native_pieces(&native_letters_only, &cluster),
        [letter.to_owned(), marks.to_owned()]
    );
    let mut lengths = Vec::new();
    for (tokenizer, native) in [
        (&with_marks, &native_with_marks),
        (&letters_only, &native_letters_only),
    ] {
        for text in [cluster.as_str(), sentence] {
            let reference = tokenizer
                .encode(text, false)
                .expect("encode")
                .get_ids()
                .to_vec();
            let ids = native
                .encode(Some(tokenizer.get_model()), text, false)
                .expect("the native path takes NFC text");
            assert_eq!(ids, reference, "{text:?}");
        }
        lengths.push(
            native
                .encode(Some(tokenizer.get_model()), &cluster, false)
                .unwrap()
                .len(),
        );
    }
    assert_eq!(lengths, [1, 2], "{cluster:?}");
}

#[test]
fn bengali_marks_stay_with_their_letter() {
    marks_stay_with_their_letter("ট", "\u{9BF}", "একটি নতুন প্রোগ্রাম 16টি");
}

#[test]
fn telugu_marks_stay_with_their_letter() {
    marks_stay_with_their_letter("క", "\u{C3E}", "ఒక కొత్త కార్యక్రమం");
}

#[test]
fn thai_marks_stay_with_their_letter() {
    marks_stay_with_their_letter("น", "\u{E47}", "โปรแกรมใหม่หนึ่ง เน็ต");
}

#[test]
fn devanagari_marks_stay_with_their_letter() {
    marks_stay_with_their_letter("क", "\u{948}", "चाय कैसे बनाएँ");
}

#[test]
fn arabic_marks_stay_with_their_letter() {
    marks_stay_with_their_letter("ق", "\u{64E}\u{651}", "يَتَلَقَّى مَرْحَبًا");
}

#[test]
fn text_not_in_nfc_is_normalized_gap_by_gap_and_encoded_natively() {
    let mut state = 0x5555_6666_7777_8888u64;
    let shape = &shapes()[0];
    let mut tokenizer = tokenizer_of(shape, &mut state);
    tokenizer
        .add_special_tokens([AddedToken::from("USER", true)])
        .expect("special token");
    tokenizer
        .add_tokens([AddedToken::from("foo bar", false).normalized(true)])
        .expect("added token");
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let model = tokenizer.get_model();
    let user = tokenizer
        .token_to_id("USER")
        .expect("the special token's id");
    let foo_bar = tokenizer
        .token_to_id("foo bar")
        .expect("the added token's id");
    let cases = [
        "Cafe\u{301}",
        "a\u{323}\u{301}",
        "\u{1100}\u{1161}",
        "\u{AC00}\u{11A8}",
        "ก\u{E48}\u{E38}",
        "e<|im_start|>\u{301}x",
        "USER\u{301} and Cafe\u{301}<|im_end|>\u{301}",
        "\u{1100}<tool_call>\u{1161}",
        "e\u{301}foo bar",
        "foo bar\u{301}",
        "e\u{301}foo bar\u{301} and foo bar",
    ];
    let refused = [
        "plain words in NFC and Cafe\u{301}<|im_end|>e\u{301}",
        "plain words in NFC<|im_end|>Cafe\u{301} and e\u{301}",
        "ab<|im_end|>Cafe\u{301} and more plain words after it, e\u{301}",
        "ab<|im_end|>\u{6F22}\u{5B57} and Cafe\u{301}, then more plain words",
        "ab<|im_end|>\u{436}\u{436} and Cafe\u{301}, then more plain words",
        "ab<|im_end|>\u{301} and Cafe\u{301}<|im_start|>e\u{301}<|im_end|>",
        "plain<|im_end|>\u{6F22}\u{5B57}<|im_start|>\u{436}<|im_end|>Cafe\u{301} and e\u{301}",
        "x\u{436}<tool_call>y\u{301}z<|im_end|>a\u{323}\u{301}<|im_start|>x",
        "plain words<|im_end|><|im_start|>more words\u{E9}<|im_end|>e\u{301}",
        "<|im_start|>plain words in NFC and Cafe\u{301}",
        "plain words, \u{915}\u{94D}\u{93C} and ก\u{E48}\u{E38}<|im_end|>",
    ];
    for text in refused {
        assert!(!native.in_form(text), "{text:?} is refused by the check");
    }
    for text in cases.into_iter().chain(refused) {
        let reference = tokenizer.encode(text, false).expect("encode");
        let ids = native
            .encode(Some(model), text, false)
            .unwrap_or_else(|fallback| panic!("{text:?} declined as {fallback:?}"));
        assert_eq!(ids, reference.get_ids(), "{text:?}");
    }
    assert_eq!(
        native.encode(Some(model), "Cafe\u{301}", false),
        native.encode(Some(model), "Caf\u{E9}", false)
    );
    let ids = native
        .encode(Some(model), "USER\u{301}", false)
        .expect("ids");
    assert_eq!(ids.first(), Some(&user));
    assert!(native
        .encode(Some(model), "e\u{301}foo bar", false)
        .expect("ids")
        .contains(&foo_bar));
    assert!(!native
        .encode(Some(model), "foo bar\u{301}", false)
        .expect("ids")
        .contains(&foo_bar));
}

#[test]
fn text_that_leaves_nfc_after_raw_tokens_encodes_as_the_reference() {
    use unicode_normalization_alignments::is_nfc as library_is_nfc;

    let mut state = 0x0F1E_2D3C_4B5A_6978u64;
    let shape = &shapes()[0];
    let mut tokenizer = tokenizer_of(shape, &mut state);
    tokenizer
        .add_special_tokens([
            AddedToken::from("USER", true),
            AddedToken::from("\u{436}\u{436}", true),
        ])
        .expect("special tokens");
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let model = tokenizer.get_model();
    let pieces = [
        "plain words ",
        "x",
        "e",
        "\u{301}",
        "\u{323}",
        "\u{E9}",
        "\u{6F22}\u{5B57}",
        "\u{436}",
        "\u{E01}\u{E48}\u{E38}",
        "\u{915}\u{94D}\u{93C}",
        "\u{1100}\u{1161}",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "USER",
        "\u{436}\u{436}",
        "\n",
    ];
    let raw = [
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "USER",
        "\u{436}\u{436}",
    ];
    let (mut in_the_first_gap, mut in_a_later_gap) = (0, 0);
    for _ in 0..4000 {
        let len = 1 + (pseudo_random(&mut state) % 14) as usize;
        let text: String = (0..len)
            .map(|_| pieces[(pseudo_random(&mut state) % pieces.len() as u64) as usize])
            .collect();
        let mut gaps = Vec::new();
        let mut rest = text.as_str();
        while let Some((at, len)) = raw
            .iter()
            .filter_map(|token| rest.find(token).map(|at| (at, token.len())))
            .min()
        {
            gaps.push(&rest[..at]);
            rest = &rest[at + len..];
        }
        gaps.push(rest);
        match gaps
            .iter()
            .filter(|gap| !gap.is_empty())
            .position(|gap| !library_is_nfc(gap))
        {
            Some(0) => in_the_first_gap += 1,
            Some(_) => in_a_later_gap += 1,
            None => {}
        }
        let reference = tokenizer.encode(text.as_str(), false).expect("encode");
        let ids = native
            .encode(Some(model), &text, false)
            .unwrap_or_else(|fallback| panic!("{text:?} declined as {fallback:?}"));
        assert_eq!(ids, reference.get_ids(), "{text:?}");
    }
    assert!(
        in_the_first_gap >= 500 && in_a_later_gap >= 500,
        "{in_the_first_gap} not in NFC in the first gap, {in_a_later_gap} in a later one"
    );
}

#[test]
fn marks_and_compositions_newer_than_the_library_tables_read_as_the_library_does() {
    // `tokenizers` normalizes with Unicode 9.0 tables: a mark it does not know is a starter that
    // blocks composition, and an unknown pair never composes.
    let mut state = 0x7A7A_6B6B_5C5C_4D4Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let model = tokenizer.get_model();
    for text in [
        "a\u{899}\u{301}",
        "a\u{1DF9}\u{301}",
        "a\u{1DFA}\u{323}",
        "\u{16D63}\u{16D67}",
        "\u{1611E}\u{1611E}",
        "\u{11382}\u{113C9}",
        "a\u{898}\u{301}",
        "a\u{301}\u{899}",
        "<|im_start|>user\nCafe\u{301} a\u{899}\u{301} \u{16D63}\u{16D67}<|im_end|>\n",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        let ids = native
            .encode(Some(model), text, false)
            .unwrap_or_else(|fallback| panic!("{text:?} declined as {fallback:?}"));
        assert_eq!(ids, reference.get_ids(), "{text:?}");
    }
    assert_ne!(
        native.encode(Some(model), "a\u{899}\u{301}", false),
        native.encode(Some(model), "\u{E1}\u{899}", false)
    );
}

#[test]
fn the_normalization_check_and_copy_read_every_stretch_as_the_library_does() {
    use unicode_normalization_alignments::{is_nfc as library_is_nfc, is_nfkc as library_is_nfkc};
    let library_nfc = |text: &str| -> String { text.nfc().map(|(ch, _)| ch).collect() };
    let library_nfkc = |text: &str| -> String { text.nfkc().map(|(ch, _)| ch).collect() };
    let quick = NfcQuick::read();
    let pieces = [
        "a",
        "b",
        " ",
        "1234567",
        "12345678",
        "e",
        "\u{301}",
        "\u{323}",
        "\u{E9}",
        "\u{1EA1}",
        "ก",
        "\u{E48}",
        "\u{1100}",
        "\u{1161}",
        "\u{AC00}",
        "中文",
        "\u{4000}",
        "\u{9FFF}",
        "\u{3FFF}",
        "\u{A000}",
        "か",
        "\u{3099}",
        "\u{11A8}",
        "\u{FF76}",
        "、",
        "🙂",
        "\u{899}",
        "\u{FB01}",
        "\u{FF21}",
        "\u{FF0C}",
        "\u{212A}",
        "\u{1E9B}",
        "\u{2460}",
        "<|im_start|>",
        "\n",
    ];
    let mut state = 0x1357_9BDF_2468_ACE0u64;
    let (mut changed, mut respelled) = (0, 0);
    for _ in 0..3000 {
        let len = (pseudo_random(&mut state) % 9) as usize;
        let text: String = (0..len)
            .map(|_| pieces[(pseudo_random(&mut state) % pieces.len() as u64) as usize])
            .collect();
        let expected = library_nfc(&text);
        assert_eq!(
            is_normalized(&text, Normalizer::Nfc),
            library_is_nfc(&text),
            "{text:?}"
        );
        assert_eq!(
            quick.is_nfc(&text),
            library_is_nfc(&text),
            "{text:?} (quick)"
        );
        let composed = normalize(&text, Normalizer::Nfc, None);
        assert_eq!(composed.as_ref(), expected, "{text:?}");
        assert_eq!(
            matches!(composed, Cow::Borrowed(_)),
            text == expected,
            "{text:?}: borrowed only when nothing changed"
        );
        let with_quick = normalize(&text, Normalizer::Nfc, Some(&quick));
        assert_eq!(with_quick.as_ref(), expected, "{text:?} (quick)");
        assert_eq!(
            matches!(with_quick, Cow::Borrowed(_)),
            text == expected,
            "{text:?}: borrowed only when nothing changed (quick)"
        );
        let spelled = library_nfkc(&text);
        assert_eq!(
            is_normalized(&text, Normalizer::Nfkc),
            library_is_nfkc(&text),
            "{text:?} (NFKC)"
        );
        let compatible = normalize(&text, Normalizer::Nfkc, None);
        assert_eq!(compatible.as_ref(), spelled, "{text:?} (NFKC)");
        assert_eq!(
            matches!(compatible, Cow::Borrowed(_)),
            text == spelled,
            "{text:?}: borrowed only when nothing changed (NFKC)"
        );
        changed += usize::from(text != expected);
        respelled += usize::from(spelled != expected);
    }
    assert!(changed > 150, "{changed} of 3000 texts changed");
    assert!(
        respelled > 150,
        "{respelled} of 3000 texts spell differently under NFKC"
    );
    for (text, in_nfc) in [
        ("", true),
        ("plain ascii", true),
        ("\u{301}", true),
        ("\u{301}x", true),
        ("x\u{301}", true),
        ("e\u{301}", false),
        ("Cafe\u{301}", false),
        ("1234567e\u{301}", false),
        ("12345678e\u{301}", false),
        ("123456789e\u{301}", false),
        ("中文e\u{301}", false),
        ("中文", true),
        ("🙂", true),
        ("a\u{899}\u{301}", true),
        ("\u{1100}\u{1161} and \u{AC00}", false),
        ("漢\u{301}", true),
        ("a漢\u{301}", true),
        ("e\u{301}漢", false),
        ("漢e\u{301}", false),
        ("漢\u{3099}", true),
        ("漢か\u{3099}", false),
        ("漢が", true),
        ("漢字\u{AC00}\u{11A8}", false),
        ("漢字\u{AC01}\u{11A8}", true),
        ("\u{4000}\u{9FFF}", true),
        ("\u{3FFF}\u{A000}", true),
        ("abc漢字", true),
        ("漢字abc", true),
        ("漢字 and 漢字\u{323}\u{301}", true),
        ("漢字\u{301}\u{323}", false),
    ] {
        assert_eq!(is_normalized(text, Normalizer::Nfc), in_nfc, "{text:?}");
        assert_eq!(quick.is_nfc(text), in_nfc, "{text:?} (quick)");
        assert_eq!(
            normalize(text, Normalizer::Nfc, None).as_ref(),
            library_nfc(text),
            "{text:?}"
        );
        assert_eq!(
            normalize(text, Normalizer::Nfc, Some(&quick)).as_ref(),
            library_nfc(text),
            "{text:?} (quick)"
        );
        assert_eq!(
            is_normalized(text, Normalizer::Nfkc),
            library_is_nfkc(text),
            "{text:?} (NFKC)"
        );
        assert_eq!(
            normalize(text, Normalizer::Nfkc, None).as_ref(),
            library_nfkc(text),
            "{text:?} (NFKC)"
        );
    }
}

#[test]
fn every_shape_merges_its_misses_natively() {
    let mut state = 0x6666_7777_8888_9999u64;
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
        let table = native.merges.as_ref();
        assert!(table.is_some(), "{}", shape.name);
        assert_eq!(
            table.map(|table| table.ignore_merges),
            Some(shape.ignore_merges),
            "{}",
            shape.name
        );
    }
}

#[test]
fn a_model_the_merge_table_declines_keeps_the_path_through_the_model() {
    let mut state = 0x1212_3434_5656_7878u64;
    let shape = &shapes()[0];
    let mut tokenizer = tokenizer_of(shape, &mut state);
    let table = bytes_char();
    let mut vocab = Vocab::default();
    let mut alphabet: Vec<char> = table.to_vec();
    alphabet.sort_unstable();
    for ch in alphabet {
        for token in [ch.to_string(), format!("{ch}</w>")] {
            let id = vocab.len() as u32;
            vocab.insert(token, id);
        }
    }
    let mut merges = Merges::new();
    for (a, b) in [("a", "b"), ("b", "c"), ("ab", "c"), ("a", "bc")] {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            let id = vocab.len() as u32;
            vocab.insert(merged, id);
        }
        merges.push((a.to_owned(), b.to_owned()));
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .end_of_word_suffix("</w>".to_owned())
        .build()
        .expect("bpe");
    tokenizer.with_model(bpe);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    assert!(native.merges.is_none());
    for text in [
        "abc",
        "abcabc xabc",
        "cab abcd",
        "<|im_start|>abc<|im_end|>",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        assert_eq!(
            native.encode(Some(tokenizer.get_model()), text, false),
            Ok(reference.get_ids().to_vec()),
            "{text:?}"
        );
    }
}

#[test]
fn a_piece_the_model_declines_is_reported_after_the_work() {
    let mut state = 0x4444_3333_2222_1111u64;
    let shape = &shapes()[0];
    let mut tokenizer = tokenizer_of(shape, &mut state);
    let table = bytes_char();
    let mut vocab = Vocab::default();
    for ch in table.iter().filter(|&&ch| ch != table[0x7F]) {
        let id = vocab.len() as u32;
        vocab.insert(ch.to_string(), id);
    }
    let mut bpe = BPE::builder()
        .vocab_and_merges(vocab, Merges::new())
        .build()
        .expect("bpe");
    bpe.unk_token = Some("<unk>".to_owned());
    tokenizer.with_model(bpe);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    assert!(native
        .encode(Some(tokenizer.get_model()), "plain text", false)
        .is_ok());
    assert_eq!(
        native.encode(Some(tokenizer.get_model()), "plain text\u{7F}", false),
        Err(Fallback::PieceDeclined)
    );
    assert!(tokenizer.encode("plain text\u{7F}", false).is_err());
}

#[test]
fn an_input_the_direct_encoder_gives_up_is_counted_and_encoded_by_tokenizers() {
    use crate::traits::Encoder;
    let mut state = 0x8888_9999_AAAA_BBBBu64;
    let shape = &shapes()[0];
    let mut reference = tokenizer_of(shape, &mut state);
    let table = bytes_char();
    let mut vocab = Vocab::default();
    for ch in table.iter().filter(|&&ch| ch != table[0x7F]) {
        let id = vocab.len() as u32;
        vocab.insert(ch.to_string(), id);
    }
    let mut bpe = BPE::builder()
        .vocab_and_merges(vocab, Merges::new())
        .build()
        .expect("bpe");
    bpe.unk_token = Some("<unk>".to_owned());
    reference.with_model(bpe);
    let ours = HuggingFaceTokenizer::from_tokenizer(reference.clone());
    assert_eq!(ours.encode_path(), EncodePath::Native);
    let declined = |stats: &[EncodeFallbacks; 1]| {
        stats
            .iter()
            .find(|s| s.reason == "piece_declined")
            .map_or(0, |s| s.encodes)
    };
    let before = declined(&encode_fallbacks());
    for text in ["plain text\u{7F}", "\u{7F}", "a\u{7F}b"] {
        assert!(ours.encode(text, false).is_err(), "{text:?}");
        assert!(reference.encode(text, false).is_err(), "{text:?}");
    }
    assert!(declined(&encode_fallbacks()) >= before + 3);
}

#[test]
fn the_piece_cache_returns_the_same_ids() {
    let mut state = 0xABCD_EF01_2345_6789u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let text = "the same words the same words, again and again and again";
    let first = native
        .encode(Some(tokenizer.get_model()), text, false)
        .expect("ids");
    let second = native
        .encode(Some(tokenizer.get_model()), text, false)
        .expect("ids");
    assert_eq!(first, second);
    assert_eq!(
        first,
        tokenizer.encode(text, false).expect("encode").get_ids()
    );
}

#[test]
fn a_split_pattern_that_can_match_empty_declines_the_tokenizer() {
    let mut state = 0x2222_3333_4444_5555u64;
    let base = &shapes()[0];
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(r"\p{N}*|\s+", SplitDelimiterBehavior::Isolated, false),
        byte_level(false),
    ]))));
    if let Ok(native) = NativeEncoder::from_tokenizer(&tokenizer) {
        for text in ["ab1", "the same words 12"] {
            let reference = tokenizer.encode(text, false).expect("encode");
            assert_eq!(
                native.encode(Some(tokenizer.get_model()), text, false),
                Ok(reference.get_ids().to_vec()),
                "{text:?}"
            );
        }
    }
    assert!(NativeEncoder::from_tokenizer(&tokenizer).is_err());
}

#[test]
fn piece_caches_belong_to_their_encoder() {
    let mut state = 0x1357_9BDF_2468_ACE0u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let threads = 4;
    let barrier = std::sync::Barrier::new(threads);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let (native, barrier) = (&native, &barrier);
            scope.spawn(move || {
                native
                    .encode(Some(model), "the same words again", false)
                    .expect("ids");
                barrier.wait();
            });
        }
    });
    let caches: Vec<usize> = native
        .piece_cache
        .iter_mut()
        .map(|cache| cache.get_mut().short_entries())
        .collect();
    assert_eq!(caches.len(), threads, "{caches:?}");
    assert!(caches.iter().all(|&entries| entries > 0), "{caches:?}");
    drop(native);
}

fn raw_bytes(entry: &str) -> Option<Vec<u8>> {
    let table = bytes_char();
    entry
        .chars()
        .map(|c| table.iter().position(|&a| a == c).map(|b| b as u8))
        .collect()
}

#[test]
fn the_seed_holds_every_short_vocabulary_entry_with_the_models_ids() {
    let mut state = 0x5EED_5EED_5EED_5EEDu64;
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = seeded(&tokenizer);
        let model = tokenizer.get_model();
        let mut seeded = 0;
        for entry in tokenizer.get_vocab(false).keys() {
            let Some(key) = raw_bytes(entry).and_then(|bytes| ShortPieceKey::of(&bytes)) else {
                continue;
            };
            let expected: Vec<u32> = model
                .tokenize(entry)
                .expect("the model tokenizes its own entry")
                .iter()
                .map(|token| token.id)
                .collect();
            let mut ids = Vec::new();
            assert!(
                native.seed.ids_into(key, &mut ids),
                "{}: {entry:?} is not seeded",
                shape.name
            );
            assert_eq!(ids, expected, "{}: {entry:?}", shape.name);
            seeded += 1;
        }
        assert_eq!(native.seed.len(), seeded, "{}", shape.name);
        assert!(seeded > 256, "{}: {seeded}", shape.name);
    }
}

#[test]
fn the_seed_with_the_proof_holds_what_the_seed_without_it_holds() {
    let mut state = 0x5EED_5EED_5EED_5EEDu64;
    let mut proved = 0;
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let plain = seeded(&tokenizer);
        let merges = MergeTable::merges_of_model(tokenizer.get_model());
        let read = ReadBpe {
            pairs: Pairs::new(Some(merges.clone().into_boxed_slice())),
            max_id: None,
            dense: true,
            tokens: None,
            index: None,
        };
        let walk = plain.walks_merges(Some(&read));
        assert!(!(walk && shape.ignore_merges), "{}", shape.name);
        if !walk {
            continue;
        }
        proved += 1;
        let mut native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
        native.seed_vocabulary(tokenizer.get_model(), None, Some(merges.into_boxed_slice()));
        assert_eq!(native.seed.len(), plain.seed.len(), "{}", shape.name);
        assert_eq!(
            native.seed_covers_short_entries, plain.seed_covers_short_entries,
            "{}",
            shape.name
        );
        for entry in tokenizer.get_vocab(false).keys() {
            let Some(key) = raw_bytes(entry).and_then(|bytes| ShortPieceKey::of(&bytes)) else {
                continue;
            };
            let (mut with, mut without) = (Vec::new(), Vec::new());
            assert_eq!(
                native.seed.ids_into(key, &mut with),
                plain.seed.ids_into(key, &mut without),
                "{}: {entry:?}",
                shape.name
            );
            assert_eq!(with, without, "{}: {entry:?}", shape.name);
        }
    }
    assert!(proved > 0, "no shape reached the walk");
}

#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_load_walks_merges_in_learned_order_and_no_others() {
    let walks_on_load = |merges: &[(String, String)],
                         (ignore_merges, dropout): (bool, Option<f64>),
                         in_order: bool,
                         listed: bool| {
        let (mut vocab, _) = alphabet_vocab_for_files();
        for (a, b) in merges {
            let id = vocab.len();
            vocab.entry(format!("{a}{b}")).or_insert(id);
        }
        let mut entries: Vec<(String, usize)> = vocab.into_iter().collect();
        entries.sort_by_key(|&(_, id)| id);
        if !in_order {
            entries.reverse();
        }
        let vocab = entries
            .iter()
            .map(|(token, id)| format!("{}:{id}", Value::from(token.as_str())))
            .collect::<Vec<_>>()
            .join(",");
        let merges: Vec<String> = merges.iter().map(|(a, b)| format!("{a} {b}")).collect();
        let file = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
                "use_regex": true},
            "model": {"type": "BPE", "dropout": dropout, "unk_token": null,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": false, "byte_fallback": listed, "ignore_merges": ignore_merges,
                "vocab": "VOCAB"}
        })
        .to_string()
        .replace(
            "\"VOCAB\"",
            &format!("{{{vocab}}},\"merges\":{}", Value::from(merges)),
        );
        let dir = tempfile::TempDir::new().expect("a folder");
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, file).expect("written");
        let tokenizer =
            HuggingFaceTokenizer::from_file(path.to_str().expect("a path")).expect("loads");
        let native = tokenizer.native_encoder().expect("the direct path");
        assert_eq!(native.merges.is_some(), dropout.is_none_or(|p| p == 0.0));
        let walks = native
            .merges
            .as_ref()
            .map_or(0, |table| table.walks.load(Ordering::Relaxed));
        if walks > 0 {
            let reference = tokenizers::Tokenizer::from_file(&path).expect("the library loads it");
            let (mut whole, mut split) = (0, 0);
            let letters = entries.iter().filter(|(entry, _)| {
                entry.len() > 1 && entry.bytes().all(|byte| byte.is_ascii_lowercase())
            });
            for (entry, id) in letters {
                let Some(key) = ShortPieceKey::of(entry.as_bytes()) else {
                    continue;
                };
                let expected = reference.encode(entry.as_str(), false).expect("encodes");
                let mut ids = Vec::new();
                assert!(native.seed.ids_into(key, &mut ids), "{entry:?} is seeded");
                assert_eq!(ids, expected.get_ids(), "{entry:?}");
                if ids == [*id as u32] {
                    whole += 1;
                } else {
                    split += 1;
                }
            }
            assert!(
                whole > 0 && split > 0,
                "entries the merges form and entries they split: {whole} and {split}"
            );
        }
        walks
    };
    let learned = learned_merges_for_files(300);
    for (in_order, listed) in [(true, true), (true, false), (false, false)] {
        let case = format!("in order {in_order}, listed {listed}");
        let walks = |merges: &[(String, String)], settings| {
            walks_on_load(merges, settings, in_order, listed)
        };
        assert_eq!(walks(&learned, (false, None)), 1, "{case}");
        assert_eq!(walks(&learned, (false, Some(0.0))), 1, "dropout 0, {case}");
        let mut reversed = learned.clone();
        reversed.reverse();
        assert_eq!(walks(&reversed, (false, None)), 0, "reversed, {case}");
        assert_eq!(walks(&learned, (true, None)), 0, "ignore_merges, {case}");
        assert_eq!(walks(&learned, (false, Some(0.1))), 0, "dropout, {case}");
    }
}

#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn an_alias_on_a_proven_id_encodes_as_the_merge_of_its_own_bytes() {
    use std::collections::btree_map::Entry;

    let learned = learned_merges_for_files(300);
    let (mut vocab, _) = alphabet_vocab_for_files();
    let mut products = Vec::new();
    for (a, b) in &learned {
        let id = vocab.len();
        let joined = format!("{a}{b}");
        if let Entry::Vacant(slot) = vocab.entry(joined) {
            slot.insert(id);
            products.push(id);
        }
    }
    let aliases: Vec<String> = (0..40)
        .map(|k| format!("Q{}", (b'A' + (k % 26) as u8) as char) + &"Z".repeat(k / 26))
        .collect();
    for (alias, &id) in aliases.iter().zip(&products) {
        vocab.insert(alias.clone(), id);
    }
    let merges: Vec<String> = learned.iter().map(|(a, b)| format!("{a} {b}")).collect();
    let file = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
            "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": merges}
    })
    .to_string();
    let dir = tempfile::TempDir::new().expect("a folder");
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, file).expect("written");
    let path = path.to_str().expect("a path");
    let reference = tokenizers::Tokenizer::from_file(path).expect("the library loads it");
    let texts: Vec<String> = aliases
        .iter()
        .cloned()
        .chain(learned.iter().take(40).map(|(a, b)| format!("{a}{b}")))
        .chain([aliases.join(" ")])
        .collect();
    for round in 0..5 {
        let tokenizer = HuggingFaceTokenizer::from_file(path).expect("loads");
        for text in &texts {
            let ours = crate::traits::Encoder::encode(&tokenizer, text, false).expect("encodes");
            let theirs = reference.encode(text.as_str(), false).expect("encodes");
            assert_eq!(
                ours.token_ids(),
                theirs.get_ids(),
                "round {round}: {text:?}"
            );
        }
        let native = tokenizer.native_encoder().expect("the direct path");
        let table = native.merges.as_ref().expect("a merge table");
        assert_eq!(
            table.walks.load(Ordering::Relaxed),
            0,
            "round {round}: walked"
        );
    }
}

#[cfg(not(feature = "tokenizers-v1"))]
#[derive(Clone, Copy, Debug)]
enum SentencepieceFile {
    Learned,
    Unlisted,
    Reversed,
    Shuffled,
    Relisted,
    TwoMerges,
    Unreachable,
    AliasOnProduct,
    AliasOnCharacter,
    Holes,
}

#[cfg(not(feature = "tokenizers-v1"))]
fn sentencepiece_file(
    state: &mut u64,
    merges: usize,
    kind: SentencepieceFile,
) -> (
    String,
    std::collections::BTreeMap<String, u32>,
    Vec<(String, String)>,
) {
    use std::collections::btree_map;

    let mut vocab = std::collections::BTreeMap::new();
    let mut next = 0u32;
    let mut add = |vocab: &mut std::collections::BTreeMap<String, u32>, token: String| {
        if let btree_map::Entry::Vacant(slot) = vocab.entry(token) {
            slot.insert(next);
            next += 1;
        }
    };
    for token in ["<unk>", "<s>", "</s>"] {
        add(&mut vocab, token.to_owned());
    }
    for byte in 0..=255u8 {
        add(&mut vocab, format!("<0x{byte:02X}>"));
    }
    add(&mut vocab, WORD_MARKER.to_string());
    let text = random_text(state, merges * 12, &[]).replace(' ', "\u{2581}");
    for c in text.chars() {
        if !BYTE_FALLBACK_CHARS.contains(&c) {
            add(&mut vocab, c.to_string());
        }
    }
    let mut symbols: Vec<String> = text.chars().map(String::from).collect();
    let mut list: Vec<(String, String)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut tries = 0;
    while list.len() < merges && symbols.len() > 1 && tries < merges * 50 {
        tries += 1;
        let at = pseudo_random(state) as usize % (symbols.len() - 1);
        let (a, b) = (symbols[at].clone(), symbols[at + 1].clone());
        if !vocab.contains_key(&a) || !vocab.contains_key(&b) {
            continue;
        }
        let joined = format!("{a}{b}");
        if seen.insert((a.clone(), b.clone())) && !vocab.contains_key(&joined) {
            add(&mut vocab, joined.clone());
            list.push((a, b));
        }
        if vocab.contains_key(&joined) {
            symbols[at] = joined;
            symbols.remove(at + 1);
        }
    }
    let shuffle = |list: &mut Vec<(String, String)>, state: &mut u64| {
        for at in (1..list.len()).rev() {
            list.swap(at, pseudo_random(state) as usize % (at + 1));
        }
    };
    match kind {
        SentencepieceFile::Reversed => list.reverse(),
        SentencepieceFile::Shuffled => shuffle(&mut list, state),
        SentencepieceFile::Relisted => {
            for _ in 0..list.len() / 10 {
                let again = list[pseudo_random(state) as usize % list.len()].clone();
                list.push(again);
            }
        }
        SentencepieceFile::TwoMerges => {
            let products: Vec<(String, String)> = list.clone();
            for (a, b) in products {
                let mut chars = a.chars();
                let (Some(x), rest) = (chars.next(), chars.as_str()) else {
                    continue;
                };
                let tail = format!("{rest}{b}");
                if !rest.is_empty() && vocab.contains_key(&tail) {
                    list.push((x.to_string(), tail));
                }
            }
        }
        SentencepieceFile::Unreachable => {
            let products: Vec<String> = list.iter().map(|(a, b)| format!("{b}{a}")).collect();
            for joined in products.into_iter().take(40) {
                add(&mut vocab, joined);
            }
        }
        SentencepieceFile::AliasOnProduct => {
            for (k, (a, b)) in list.clone().iter().enumerate().take(30) {
                let id = vocab[&format!("{a}{b}")];
                vocab.insert(format!("QQ{k}"), id);
            }
        }
        SentencepieceFile::AliasOnCharacter => {
            let character = vocab
                .iter()
                .find(|(token, _)| token.chars().count() == 1 && !token.starts_with('<'))
                .map(|(_, &id)| id)
                .expect("a character's token");
            vocab.insert("QQ".to_owned(), character);
        }
        SentencepieceFile::Holes => {
            for id in vocab.values_mut() {
                if *id > 300 {
                    *id = *id * 2 + 1;
                }
            }
            let past = vocab.len() as u32 * 4;
            vocab.insert("QQ".to_owned(), past);
        }
        SentencepieceFile::Learned | SentencepieceFile::Unlisted => {}
    }
    let mut entries: Vec<(&String, &u32)> = vocab.iter().collect();
    entries.sort_by_key(|&(_, id)| *id);
    if matches!(kind, SentencepieceFile::Unlisted) {
        entries.reverse();
    }
    let vocab_text = entries
        .iter()
        .map(|(token, id)| format!("{}:{id}", Value::from(token.as_str())))
        .collect::<Vec<_>>()
        .join(",");
    let merges_text: Vec<String> = list.iter().map(|(a, b)| format!("{a} {b}")).collect();
    let file = sentencepiece_json(&vocab_text, &merges_text);
    (file, vocab, list)
}

#[cfg(not(feature = "tokenizers-v1"))]
fn sentencepiece_json(vocab_text: &str, merges_text: &[String]) -> String {
    serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "\u{2581}"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}]},
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>",
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": true, "byte_fallback": true, "vocab": "VOCAB"}
    })
    .to_string()
    .replace(
        "\"VOCAB\"",
        &format!("{{{vocab_text}}},\"merges\":{}", Value::from(merges_text)),
    )
}

#[cfg(not(feature = "tokenizers-v1"))]
fn assert_sentencepiece_loads_seed_as_main(count: usize) {
    use SentencepieceFile::*;
    let mut state = 0x5EED_5E7D_0000_0001u64;
    for kind in [
        Learned,
        Unlisted,
        Reversed,
        Shuffled,
        Relisted,
        TwoMerges,
        Unreachable,
        AliasOnProduct,
        AliasOnCharacter,
        Holes,
    ] {
        for round in 0..count {
            let merges = [40, 300, 900][round % 3];
            let (file, vocab, list) = sentencepiece_file(&mut state, merges, kind);
            let dir = tempfile::TempDir::new().expect("a folder");
            let path = dir.path().join("tokenizer.json");
            std::fs::write(&path, file).expect("written");
            let path = path.to_str().expect("a path");
            let tokenizer = HuggingFaceTokenizer::from_file(path).expect("loads");
            let native = tokenizer.native_encoder().expect("the direct path");
            let chars = native.chars.as_deref().expect("the sentencepiece path");
            let walked = chars.table().walks.load(Ordering::Relaxed);
            let one_spelling_an_id = !matches!(kind, AliasOnProduct | AliasOnCharacter | Holes);
            assert_eq!(
                walked,
                usize::from(one_spelling_an_id),
                "{kind:?} {round}: walks"
            );
            let reference = tokenizers::Tokenizer::from_file(path).expect("the library loads it");
            if !one_spelling_an_id {
                let aliases: Vec<String> = vocab
                    .keys()
                    .filter(|token| token.starts_with("QQ"))
                    .cloned()
                    .collect();
                let products: Vec<String> = list
                    .iter()
                    .take(40)
                    .map(|(a, b)| {
                        let joined = format!("{a}{b}");
                        joined
                            .strip_prefix(WORD_MARKER)
                            .unwrap_or(&joined)
                            .replace(WORD_MARKER, " ")
                    })
                    .collect();
                let joined_products = products
                    .iter()
                    .take(12)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ");
                let joined_aliases = aliases.join(" ");
                for text in aliases
                    .iter()
                    .chain(products.iter())
                    .chain([&joined_aliases, &joined_products])
                {
                    let ours =
                        crate::traits::Encoder::encode(&tokenizer, text, false).expect("encodes");
                    let theirs = reference.encode(text.as_str(), false).expect("encodes");
                    assert_eq!(
                        ours.token_ids(),
                        theirs.get_ids(),
                        "{kind:?} {round}: {text:?}"
                    );
                }
                continue;
            }
            let main = seeded(&reference);
            assert_eq!(native.seed.len(), main.seed.len(), "{kind:?} {round}");
            let pairs: Vec<[u32; 3]> = list
                .iter()
                .map(|(a, b)| [vocab[a], vocab[b], vocab[&format!("{a}{b}")]])
                .collect();
            let proven =
                NativeEncoder::proven_entries(chars.table(), Some(chars), &pairs, vocab.len());
            let mut held = 0;
            for (entry, &id) in &vocab {
                if proven.holds(id) {
                    held += 1;
                    let Some(key) = CharSymbols::entry_key(entry) else {
                        continue;
                    };
                    let mut mains = Vec::new();
                    assert!(main.seed.ids_into(key, &mut mains));
                    assert_eq!(mains, [id], "{kind:?} {round}: {entry:?} proven");
                }
            }
            if matches!(kind, Learned | Unlisted) {
                assert!(held > 0, "{kind:?} {round}: nothing proven");
            }
            for entry in vocab.keys() {
                let Some(key) = CharSymbols::entry_key(entry) else {
                    continue;
                };
                let (mut ours, mut mains) = (Vec::new(), Vec::new());
                assert_eq!(
                    native.seed.ids_into(key, &mut ours),
                    main.seed.ids_into(key, &mut mains),
                    "{kind:?} {round}: {entry:?}"
                );
                assert_eq!(ours, mains, "{kind:?} {round}: {entry:?}");
            }
        }
    }
}

#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_sentencepiece_load_seeds_every_entry_as_main_does() {
    assert_sentencepiece_loads_seed_as_main(6);
}

#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_sentencepiece_load_walks_from_whole_sample_merges_and_not_below() {
    use super::merge::WHOLE_SAMPLE;

    let mut base_vocab = std::collections::BTreeMap::new();
    let mut next = 0u32;
    let mut add = |vocab: &mut std::collections::BTreeMap<String, u32>, token: String| {
        vocab.entry(token).or_insert_with(|| {
            let id = next;
            next += 1;
            id
        });
    };
    for token in ["<unk>", "<s>", "</s>"] {
        add(&mut base_vocab, token.to_owned());
    }
    for byte in 0..=255u8 {
        add(&mut base_vocab, format!("<0x{byte:02X}>"));
    }
    add(&mut base_vocab, WORD_MARKER.to_string());
    let letters: Vec<char> = ('a'..='z').collect();
    for &c in &letters {
        add(&mut base_vocab, c.to_string());
    }
    let mut all_pairs: Vec<(String, String)> = Vec::new();
    for &a in &letters {
        for &b in &letters {
            if all_pairs.len() == WHOLE_SAMPLE + 1 {
                break;
            }
            all_pairs.push((a.to_string(), b.to_string()));
        }
    }
    assert_eq!(all_pairs.len(), WHOLE_SAMPLE + 1);

    for (count, expect_walk) in [
        (WHOLE_SAMPLE - 1, 0usize),
        (WHOLE_SAMPLE, 1),
        (WHOLE_SAMPLE + 1, 1),
    ] {
        let mut vocab = base_vocab.clone();
        let list = &all_pairs[..count];
        for (id, (a, b)) in (vocab.len() as u32..).zip(list.iter()) {
            vocab.insert(format!("{a}{b}"), id);
        }
        let mut entries: Vec<(&String, &u32)> = vocab.iter().collect();
        entries.sort_by_key(|&(_, v)| *v);
        let vocab_text = entries
            .iter()
            .map(|(t, v)| format!("{}:{v}", Value::from(t.as_str())))
            .collect::<Vec<_>>()
            .join(",");
        let merges_text: Vec<String> = list.iter().map(|(a, b)| format!("{a} {b}")).collect();
        let file = sentencepiece_json(&vocab_text, &merges_text);
        let dir = tempfile::TempDir::new().expect("a folder");
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, file).expect("written");
        let path_str = path.to_str().expect("a path");
        let tokenizer = HuggingFaceTokenizer::from_file(path_str).expect("loads");
        let native = tokenizer.native_encoder().expect("the direct path");
        let chars = native.chars.as_deref().expect("the sentencepiece path");
        assert_eq!(
            chars.table().walks.load(Ordering::Relaxed),
            expect_walk,
            "merges={count}"
        );
        let reference = tokenizers::Tokenizer::from_file(path_str).expect("the library loads it");
        let main = seeded(&reference);
        assert_eq!(native.seed.len(), main.seed.len(), "merges={count}");
        for entry in vocab.keys() {
            let Some(key) = CharSymbols::entry_key(entry) else {
                continue;
            };
            let (mut ours, mut mains) = (Vec::new(), Vec::new());
            assert_eq!(
                native.seed.ids_into(key, &mut ours),
                main.seed.ids_into(key, &mut mains),
                "merges={count} {entry:?}"
            );
            assert_eq!(ours, mains, "merges={count} {entry:?}");
        }
    }
}

#[cfg(not(feature = "tokenizers-v1"))]
fn alphabet_vocab_for_files() -> (std::collections::BTreeMap<String, usize>, Vec<char>) {
    let alphabet: Vec<char> = bytes_char().to_vec();
    let vocab = alphabet
        .iter()
        .enumerate()
        .map(|(byte, c)| (c.to_string(), byte))
        .collect();
    (vocab, alphabet)
}

#[cfg(not(feature = "tokenizers-v1"))]
fn learned_merges_for_files(count: usize) -> Vec<(String, String)> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut tokens: Vec<String> = (0..count * 40)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((b'a' + (state % 6) as u8) as char).to_string()
        })
        .collect();
    let mut seen = std::collections::HashSet::new();
    let mut list = Vec::new();
    let mut at = 0;
    while list.len() < count && tokens.len() > 1 {
        at = (at * 31 + 7) % (tokens.len() - 1);
        let (a, b) = (tokens[at].clone(), tokens[at + 1].clone());
        if seen.insert(format!("{a}{b}")) {
            list.push((a.clone(), b.clone()));
        }
        tokens[at] = format!("{a}{b}");
        tokens.remove(at + 1);
    }
    list
}

#[test]
fn the_sentencepiece_seed_holds_every_short_vocabulary_entry_with_the_models_ids() {
    let mut state = 0x5EED_5EED_5EED_5EEDu64;
    for shape in sentencepiece_shapes() {
        let tokenizer = sentencepiece_tokenizer(&shape, &mut state);
        let native = seeded(&tokenizer);
        let model = tokenizer.get_model();
        let mut seeded = 0;
        for entry in tokenizer.get_vocab(false).keys() {
            let Some(key) = CharSymbols::entry_key(entry) else {
                continue;
            };
            let expected: Vec<u32> = model
                .tokenize(entry)
                .expect("the model tokenizes its own entry")
                .iter()
                .map(|token| token.id)
                .collect();
            let mut ids = Vec::new();
            assert!(
                native.seed.ids_into(key, &mut ids),
                "{}: {entry:?} is not seeded",
                shape.name
            );
            assert_eq!(ids, expected, "{}: {entry:?}", shape.name);
            seeded += 1;
        }
        assert_eq!(native.seed.len(), seeded, "{}", shape.name);
        assert_eq!(seeded, tokenizer.get_vocab_size(false), "{}", shape.name);
    }
}

#[test]
fn an_entry_the_merges_do_not_reach_is_seeded_as_the_model_tokenizes_it() {
    for ignore_merges in [false, true] {
        let mut vocab = Vocab::default();
        for (id, c) in bytes_char().iter().enumerate() {
            vocab.insert(c.to_string(), id as u32);
        }
        let xy = vocab.len() as u32;
        vocab.insert("xy".to_owned(), xy);
        let xyz = vocab.len() as u32;
        vocab.insert("xyz".to_owned(), xyz);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
            .ignore_merges(ignore_merges)
            .build()
            .expect("bpe");
        let mut tokenizer = HfTokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(byte_level(true)));
        tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
        let native = seeded(&tokenizer);
        let model = tokenizer.get_model();
        let z = model.token_to_id("z").expect("z");
        let expected = if ignore_merges {
            vec![xyz]
        } else {
            vec![xy, z]
        };
        let mut ids = Vec::new();
        assert!(native
            .seed
            .ids_into(ShortPieceKey::of(b"xyz").expect("key"), &mut ids));
        assert_eq!(ids, expected, "ignore_merges {ignore_merges}");
        assert_eq!(
            tokenizer.encode("xyz", false).expect("encode").get_ids(),
            expected.as_slice(),
            "ignore_merges {ignore_merges}"
        );
        assert_eq!(
            native.encode(Some(model), "xyz", false),
            Ok(expected),
            "ignore_merges {ignore_merges}"
        );
    }
}

#[test]
fn a_seeded_entry_of_more_ids_than_an_entry_holds_goes_through_the_insert() {
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        vocab.insert(c.to_string(), id as u32);
    }
    let whole = vocab.len() as u32;
    vocab.insert("abcdef".to_owned(), whole);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, Vec::<(String, String)>::new())
        .build()
        .expect("bpe");
    let mut tokenizer = HfTokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(byte_level(true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let expected: Vec<u32> = "abcdef"
        .chars()
        .map(|c| model.token_to_id(&c.to_string()).expect("a byte's token"))
        .collect();
    let mut ids = Vec::new();
    assert!(native
        .seed
        .ids_into(ShortPieceKey::of(b"abcdef").expect("key"), &mut ids));
    assert_eq!(ids, expected, "the seed holds what the model gives");
    assert_eq!(
        native.encode(Some(model), "abcdef", false),
        Ok(expected.clone()),
        "the seed answered"
    );
    assert_eq!(
        native.encode(Some(model), "abcdef", false),
        Ok(expected),
        "the thread's table answered, from its own spill"
    );
    let caches: Vec<(usize, usize)> = native
        .piece_cache
        .iter_mut()
        .map(|cache| {
            let cache = cache.get_mut();
            (cache.packed.len(), cache.short.len())
        })
        .collect();
    assert_eq!(caches, [(1, 0)]);
}

#[test]
fn a_vocabulary_with_gaps_in_its_ids_keeps_the_whole_piece_lookup() {
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        vocab.insert(c.to_string(), id as u32);
    }
    vocab.insert("xy".to_owned(), 300);
    vocab.insert("xyz".to_owned(), 301);
    assert_eq!(vocab.len(), 258);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
        .ignore_merges(true)
        .build()
        .expect("bpe");
    let mut tokenizer = HfTokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(byte_level(true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let mut ids = Vec::new();
    assert!(!native
        .seed
        .ids_into(ShortPieceKey::of(b"xyz").expect("key"), &mut ids));
    assert!(!native.seed_covers_short_entries);
    assert_eq!(
        tokenizer.encode("xyz", false).expect("encode").get_ids(),
        [301]
    );
    assert_eq!(native.encode(Some(model), "xyz", false), Ok(vec![301]));
}

fn first_slot(piece: &str, slots: usize) -> usize {
    let key = ShortPieceKey::of(piece.as_bytes()).expect("a short piece");
    ShortPieceTable::hash_of(key) as usize & (slots - 1)
}

fn ignoring_merges(words: &[String]) -> (HfTokenizer, NativeEncoder) {
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        vocab.insert(c.to_string(), id as u32);
    }
    for word in std::iter::once("xy").chain(words.iter().map(String::as_str)) {
        let id = vocab.len() as u32;
        vocab.insert(word.to_owned(), id);
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
        .ignore_merges(true)
        .build()
        .expect("bpe");
    let mut tokenizer = HfTokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(byte_level(true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let native = seeded(&tokenizer);
    (tokenizer, native)
}

#[test]
fn a_short_entry_the_seed_refuses_keeps_the_whole_piece_lookup() {
    let slots = ShortPieceTable::slots_for(256 + 1 + PROBE_SLOTS);
    let home = first_slot("xyz", slots);
    let mut words: Vec<String> = (0..)
        .map(|i| letters(5, i))
        .filter(|word| first_slot(word, slots) == home)
        .take(PROBE_SLOTS - 1)
        .collect();
    words.push("xyz".to_owned());
    let (tokenizer, native) = ignoring_merges(&words);
    let xyz = (256 + words.len()) as u32;
    assert_eq!(native.seed.slots(), slots, "the pass's own table");
    let mut ids = Vec::new();
    assert!(!native
        .seed
        .ids_into(ShortPieceKey::of(b"xyz").expect("key"), &mut ids));
    assert_eq!(
        tokenizer.encode("xyz", false).expect("encode").get_ids(),
        [xyz]
    );
    assert_eq!(
        native.encode(Some(tokenizer.get_model()), "xyz", false),
        Ok(vec![xyz])
    );
    assert!(!native.seed_covers_short_entries);
}

#[test]
fn a_short_entry_the_fitted_seed_refuses_keeps_the_whole_piece_lookup() {
    const RUN: usize = 520;
    let grown = 4_096;
    let homes = [100, 100 + grown / 2];
    let mut runs = [Vec::new(), Vec::new()];
    for word in (0..).map(|i| letters(5, i)) {
        let slot = first_slot(&word, grown);
        let Some(run) = homes.iter().position(|&home| home == slot) else {
            continue;
        };
        if runs[run].len() < RUN {
            runs[run].push(word);
        }
        if runs.iter().all(|run| run.len() == RUN) {
            break;
        }
    }
    let [mut words, second] = runs;
    words.extend(second);
    let last = words.last().expect("pieces").clone();
    let id = (256 + words.len()) as u32;
    words.extend((0..240).map(|i| letters(17, i)));
    let (tokenizer, native) = ignoring_merges(&words);
    assert_eq!(ShortPieceTable::slots_for(256 + 1 + words.len()), grown);
    assert_eq!(native.seed.slots(), grown / 2, "the fitted table");
    let mut ids = Vec::new();
    assert!(!native
        .seed
        .ids_into(ShortPieceKey::of(last.as_bytes()).expect("key"), &mut ids));
    assert_eq!(
        tokenizer
            .encode(last.as_str(), false)
            .expect("encode")
            .get_ids(),
        [id]
    );
    assert_eq!(
        native.encode(Some(tokenizer.get_model()), &last, false),
        Ok(vec![id])
    );
    assert!(!native.seed_covers_short_entries);
}

#[test]
fn a_long_entry_the_merges_do_not_reach_is_its_own_id_under_ignore_merges() {
    let long = "abcdefghijklmnopqrst";
    let other = "abcdefghijklmnopqrsu";
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        vocab.insert(c.to_string(), id as u32);
    }
    let xy = vocab.len() as u32;
    vocab.insert("xy".to_owned(), xy);
    let entry = vocab.len() as u32;
    vocab.insert(long.to_owned(), entry);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
        .ignore_merges(true)
        .build()
        .expect("bpe");
    let mut tokenizer = HfTokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(byte_level(true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    assert!(native
        .long_entries
        .as_ref()
        .is_some_and(|filter| filter.may_hold(long.as_bytes())));
    assert_eq!(
        tokenizer.encode(long, false).expect("encode").get_ids(),
        [entry]
    );
    assert_eq!(native.encode(Some(model), long, false), Ok(vec![entry]));
    let merged: Vec<u32> = tokenizer
        .encode(other, false)
        .expect("encode")
        .get_ids()
        .to_vec();
    assert_eq!(merged.len(), other.len());
    assert_eq!(native.encode(Some(model), other, false), Ok(merged));
}

#[test]
fn a_vocabulary_with_gaps_in_its_ids_keeps_the_whole_piece_lookup_for_long_entries_too() {
    let long = "abcdefghijklmnopqrst";
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        vocab.insert(c.to_string(), id as u32);
    }
    vocab.insert("xy".to_owned(), 300);
    vocab.insert(long.to_owned(), 301);
    assert_eq!(vocab.len(), 258);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
        .ignore_merges(true)
        .build()
        .expect("bpe");
    let mut tokenizer = HfTokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(byte_level(true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    assert!(native.long_entries.is_none());
    assert_eq!(
        tokenizer.encode(long, false).expect("encode").get_ids(),
        [301]
    );
    assert_eq!(native.encode(Some(model), long, false), Ok(vec![301]));
}

#[test]
fn the_seed_answers_a_vocabulary_piece_before_the_model_does() {
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        vocab.insert(c.to_string(), id as u32);
    }
    let xy = vocab.len() as u32;
    vocab.insert("xy".to_owned(), xy);
    let xyz = vocab.len() as u32;
    vocab.insert("xyz".to_owned(), xyz);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
        .ignore_merges(true)
        .build()
        .expect("bpe");
    let mut merging = bpe.clone();
    merging.ignore_merges = false;
    let merging = ModelWrapper::BPE(merging);
    let mut tokenizer = HfTokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(byte_level(true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let mut native = seeded(&tokenizer);
    let z = merging.token_to_id("z").expect("z");
    let q = merging.token_to_id("q").expect("q");
    assert_eq!(
        merging
            .tokenize("xyz")
            .expect("tokenize")
            .iter()
            .map(|t| t.id)
            .collect::<Vec<_>>(),
        [xy, z],
        "the merging copy merges the entry"
    );
    assert_eq!(
        native.encode(Some(&merging), "xyz", false),
        Ok(vec![xyz]),
        "the seed answered"
    );
    assert_eq!(
        native.encode(Some(&merging), "xyz", false),
        Ok(vec![xyz]),
        "the thread tier answered"
    );
    assert_eq!(
        native.encode(Some(&merging), "xyq", false),
        Ok(vec![xy, q]),
        "the model answered"
    );
    let caches: Vec<(usize, usize)> = native
        .piece_cache
        .iter_mut()
        .map(|cache| {
            let cache = cache.get_mut();
            (cache.packed.len(), cache.short.len())
        })
        .collect();
    assert_eq!(caches, [(2, 0)]);
}

fn waiting_fixture() -> (HfTokenizer, NativeEncoder) {
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        vocab.insert(c.to_string(), id as u32);
    }
    let xy = vocab.len() as u32;
    vocab.insert("xy".to_owned(), xy);
    let ab = vocab.len() as u32;
    vocab.insert("ab".to_owned(), ab);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
        .build()
        .expect("bpe");
    let mut tokenizer = HfTokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(byte_level(true)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let native = seeded(&tokenizer);
    (tokenizer, native)
}

fn miss(native: &NativeEncoder, piece: &[u8], ids: &mut Vec<u32>, cache: &mut PieceCache) -> bool {
    let key = ShortPieceKey::of(piece).expect("a short piece");
    let vacancy = cache.packed.lookup(key, ids).expect("a miss");
    native.seeded(vacancy, ids, cache)
}

#[test]
fn a_miss_close_behind_another_waits_and_takes_its_id_at_its_hole() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let xy = model.token_to_id("xy").expect("xy");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7, 8, 9];
    cache.last_miss = 2;
    assert!(miss(&native, b"xy", &mut ids, &mut cache), "it waits");
    assert_eq!(ids, [7, 8, 9, 0], "a hole of one id");
    assert_eq!(cache.waiting.len(), 1);
    assert_eq!(
        cache.packed.len(),
        0,
        "nothing is learned before the answer"
    );
    ids.push(10);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, 8, 9, xy, 10]);
    assert!(cache.waiting.is_empty());
    assert_eq!(cache.packed.len(), 1, "the piece is learned");
    let key = ShortPieceKey::of(b"xy").expect("key");
    assert!(cache.packed.ids_into(key, &mut ids));
    assert_eq!(ids, [7, 8, 9, xy, 10, xy]);
}

#[test]
fn an_answer_of_several_ids_moves_only_the_ids_behind_its_hole() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"ab", &mut ids, &mut cache));
    ids.push(8);
    assert!(miss(&native, b"xy", &mut ids, &mut cache));
    assert!(miss(&native, b"xyq", &mut ids, &mut cache));
    ids.push(9);
    assert_eq!(ids, [7, 0, 8, 0, 0, 9]);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(
        ids,
        [7, id("a"), id("b"), 8, id("xy"), id("xy"), id("q"), 9]
    );
    assert_eq!(cache.packed.len(), 3);
}

#[test]
fn a_piece_that_waits_twice_takes_its_ids_at_both_holes() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xyq", &mut ids, &mut cache));
    assert!(miss(&native, b"xy", &mut ids, &mut cache));
    assert!(
        miss(&native, b"xyq", &mut ids, &mut cache),
        "not learned yet"
    );
    assert_eq!(ids, [7, 0, 0, 0]);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy"), id("q"), id("xy"), id("xy"), id("q")]);
    assert_eq!(cache.packed.len(), 2);
}

#[test]
fn a_seeded_piece_that_waits_twice_is_learned_once() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xy", &mut ids, &mut cache));
    assert!(miss(&native, b"q", &mut ids, &mut cache));
    assert!(
        miss(&native, b"xy", &mut ids, &mut cache),
        "not learned yet"
    );
    assert_eq!(ids, [7, 0, 0, 0]);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy"), id("q"), id("xy")]);
    assert_eq!(cache.packed.len(), 2);
}

#[test]
fn waiting_duplicates_and_empty_vacancies_skip_reprobing() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");

    {
        let mut cache = native.thread_piece_cache().borrow_mut();
        let mut ids = vec![7];
        cache.last_miss = 0;
        assert!(miss(&native, b"xy", &mut ids, &mut cache));
        assert!(miss(&native, b"q", &mut ids, &mut cache));
        assert!(miss(&native, b"xy", &mut ids, &mut cache));
        let seed_before = native.seed.probe_count();
        cache.packed.reset_probe_counts();
        native.answer_waiting(&mut ids, &mut cache);
        assert_eq!(ids, [7, id("xy"), id("q"), id("xy")]);
        assert_eq!(cache.packed.len(), 2);
        assert_eq!(
            native.seed.probe_count() - seed_before,
            2,
            "seeded duplicate must not probe seed a second time"
        );
        assert_eq!(
            cache.packed.probe_count(),
            0,
            "seeded batch without collisions must not re-probe packed"
        );
        assert_eq!(
            cache.packed.probed_inserts, 0,
            "seeded duplicate must not fall through to probing insert"
        );
    }

    {
        let mut cache = native.thread_piece_cache().borrow_mut();
        let share = cache.share;
        cache.packed.clear(share);
        cache.answered_clears = cache.clears;
        let mut ids = vec![7];
        cache.last_miss = 0;
        assert!(miss(&native, b"xyq", &mut ids, &mut cache));
        assert!(miss(&native, b"ab", &mut ids, &mut cache));
        assert!(miss(&native, b"xyq", &mut ids, &mut cache));
        let seed_before = native.seed.probe_count();
        cache.packed.reset_probe_counts();
        native.answer_waiting(&mut ids, &mut cache);
        assert_eq!(
            ids,
            [7, id("xy"), id("q"), id("a"), id("b"), id("xy"), id("q")]
        );
        assert_eq!(cache.packed.len(), 2);
        assert_eq!(
            native.seed.probe_count() - seed_before,
            2,
            "non-seeded duplicate must not probe seed a second time"
        );
        assert_eq!(
            cache.packed.probe_count(),
            0,
            "empty-vacancy non-seeded miss and its duplicate must skip packed.probe"
        );
        assert_eq!(cache.packed.probed_inserts, 0);
    }
}

#[test]
fn waiting_batch_of_one_answers_seeded_unseeded_and_earlier_cached_piece() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();

    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xy", &mut ids, &mut cache));
    assert_eq!(cache.waiting.len(), 1);
    cache.packed.reset_probe_counts();
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy")]);
    assert_eq!(cache.packed.probe_count(), 0);
    assert_eq!(cache.packed.probed_inserts, 0);

    let mut ids = vec![8];
    cache.last_miss = 0;
    assert!(miss(&native, b"xyq", &mut ids, &mut cache));
    assert_eq!(cache.waiting.len(), 1);
    let saved_vacancy = cache.waiting[0].vacancy;
    cache.packed.reset_probe_counts();
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [8, id("xy"), id("q")]);
    assert_eq!(cache.packed.probe_count(), 0);
    assert_eq!(cache.packed.probed_inserts, 0);

    cache.waiting.push(Waiting {
        vacancy: saved_vacancy,
        at: 1,
    });
    let mut ids = vec![9, 0];
    let seed_before = native.seed.probe_count();
    cache.packed.reset_probe_counts();
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [9, id("xy"), id("q")]);
    assert_eq!(native.seed.probe_count() - seed_before, 0);
    assert_eq!(cache.packed.probe_count(), 0);
}

#[test]
fn clear_while_waiting_forces_reprobe_of_displaced_vacancy() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mask = cache.packed.slots() - 1;

    let mut by_slot = FxHashMap::<usize, Vec<u8>>::default();
    let mut pair = None;
    for i in 0u32..10_000 {
        let piece = format!("c{i:04x}").into_bytes();
        let key = ShortPieceKey::of(&piece).expect("short key");
        let slot = ShortPieceTable::hash_of(key) as usize & mask;
        if let Some(prev) = by_slot.get(&slot) {
            if prev != &piece {
                pair = Some((prev.clone(), piece));
                break;
            }
        } else {
            by_slot.insert(slot, piece);
        }
    }
    let (a, b) = pair.expect("two pieces sharing a home slot");
    let share = cache.share;
    let a_key = ShortPieceKey::of(&a).expect("key a");
    let b_key = ShortPieceKey::of(&b).expect("key b");
    assert!(cache.packed.insert(a_key, &[id("a")], share));

    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, &b, &mut ids, &mut cache));
    assert_eq!(cache.waiting.len(), 1);
    cache.clear_short(share);
    native.answer_waiting(&mut ids, &mut cache);

    let expected: Vec<u32> = b
        .iter()
        .map(|&byte| id(std::str::from_utf8(&[byte]).expect("ascii")))
        .collect();
    assert_eq!(&ids[1..], expected.as_slice());
    let mut kept = Vec::new();
    assert!(
        cache.packed.ids_into(b_key, &mut kept),
        "re-probed piece must sit on its home probe path after clear"
    );
    assert_eq!(kept, expected);
}

#[test]
fn waiting_slot_collision_reprobes_instead_of_returning_wrong_entry() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mask = cache.packed.slots() - 1;

    let mut by_slot_tag = FxHashMap::<(usize, u8), Vec<u8>>::default();
    let mut pair = None;
    for i in 0u32..50_000 {
        let piece = format!("p{i:04x}").into_bytes();
        let key = ShortPieceKey::of(&piece).expect("short key");
        let h = ShortPieceTable::hash_of(key);
        let slot = h as usize & mask;
        let tag = (h >> 57) as u8 | 0x80;
        if let Some(prev) = by_slot_tag.get(&(slot, tag)) {
            if prev != &piece {
                pair = Some((prev.clone(), piece));
                break;
            }
        } else {
            by_slot_tag.insert((slot, tag), piece);
        }
    }
    let (a, b) = pair.expect("two pieces sharing slot and tag in 64 slots");
    let mut ids = vec![9];
    cache.last_miss = 0;
    assert!(miss(&native, &a, &mut ids, &mut cache));
    assert!(miss(&native, &b, &mut ids, &mut cache));
    assert!(miss(&native, &a, &mut ids, &mut cache));
    assert!(miss(&native, &b, &mut ids, &mut cache));
    cache.packed.reset_probe_counts();
    native.answer_waiting(&mut ids, &mut cache);

    let mut expected = vec![9];
    for piece in [&a, &b, &a, &b] {
        for &byte in piece {
            let buf = [byte];
            let s = std::str::from_utf8(&buf).expect("ascii");
            expected.push(id(s));
        }
    }
    assert_eq!(ids, expected, "colliding waiting pieces must keep own ids");
    assert_eq!(cache.packed.len(), 2);
    assert!(
        cache.packed.probe_count() > 0,
        "slot collision must fall back to packed.probe"
    );
}

#[test]
fn waiting_batch_across_table_growth_reprobes_after_mask_change() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    assert_eq!(cache.packed.slots(), 64);

    let share = cache.share;
    for i in 0u32..47 {
        let p = format!("f{i:03x}").into_bytes();
        let k = ShortPieceKey::of(&p).expect("key");
        assert!(cache.packed.insert(k, &[id("a")], share));
    }
    assert_eq!(cache.packed.slots(), 64);
    assert_eq!(cache.packed.len(), 47);

    let batch: [&[u8]; 6] = [b"xy", b"g01", b"g02", b"xy", b"g03", b"g01"];
    let mut ids = vec![5];
    cache.last_miss = 0;
    for p in batch {
        assert!(miss(&native, p, &mut ids, &mut cache));
    }
    cache.packed.reset_probe_counts();
    native.answer_waiting(&mut ids, &mut cache);

    assert!(
        cache.packed.slots() > 64,
        "batch must have grown cache.packed mid-batch"
    );
    assert!(
        cache.packed.probe_count() > 0,
        "mask change mid-batch must force packed re-probe"
    );
    let mut expected = vec![5];
    for p in batch {
        if p == b"xy" {
            expected.push(id("xy"));
        } else {
            for &byte in p {
                let buf = [byte];
                let s = std::str::from_utf8(&buf).expect("ascii");
                expected.push(id(s));
            }
        }
    }
    assert_eq!(
        ids, expected,
        "every piece across mid-batch grow keeps exact ids"
    );
}

#[test]
fn run_fits_refuses_one_sided_full_run_when_other_side_is_empty() {
    let slots = 4_096;
    let mask = slots - 1;
    let slot = 2_048;

    let mut right_full = vec![0u8; slots];
    for i in 1..PROBE_SLOTS {
        right_full[slot + i] = 0x81;
    }
    assert!(
        !run_fits(&right_full, mask, slot, PROBE_SLOTS),
        "empty left neighbor must not accept a full run on the right"
    );
    right_full[slot + PROBE_SLOTS - 1] = 0;
    assert!(run_fits(&right_full, mask, slot, PROBE_SLOTS));

    let mut left_full = vec![0u8; slots];
    for i in 1..PROBE_SLOTS {
        left_full[slot - i] = 0x81;
    }
    assert!(
        !run_fits(&left_full, mask, slot, PROBE_SLOTS),
        "empty right neighbor must not accept a full run on the left"
    );
    left_full[slot - (PROBE_SLOTS - 1)] = 0;
    assert!(run_fits(&left_full, mask, slot, PROBE_SLOTS));
}

#[test]
fn answers_of_several_ids_in_one_group_keep_their_own_ids() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xyq", &mut ids, &mut cache));
    ids.push(8);
    assert!(miss(&native, b"ab", &mut ids, &mut cache));
    ids.push(9);
    assert_eq!(ids, [7, 0, 8, 0, 9]);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy"), id("q"), 8, id("a"), id("b"), 9]);
    assert_eq!(cache.packed.len(), 2);
    for (piece, learned) in [
        (&b"xyq"[..], [id("xy"), id("q")]),
        (&b"ab"[..], [id("a"), id("b")]),
    ] {
        let key = ShortPieceKey::of(piece).expect("key");
        ids.clear();
        assert!(cache.packed.ids_into(key, &mut ids));
        assert_eq!(ids, learned);
    }
}

#[test]
fn a_waiting_piece_with_no_id_has_its_hole_closed() {
    let (tokenizer, mut native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    native.merges = None;
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xyq", &mut ids, &mut cache));
    assert!(miss(&native, b"ab", &mut ids, &mut cache));
    ids.push(8);
    assert!(miss(&native, b"xy", &mut ids, &mut cache));
    assert_eq!(ids, [7, 0, 0, 8, 0]);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("a"), id("b"), 8, id("xy")]);
}

#[test]
fn a_table_cleared_while_pieces_wait_answers_every_one_of_them() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    cache.share = 1;
    let mut ids = vec![7];
    cache.last_miss = 0;
    for piece in [&b"xy"[..], b"ab", b"xyq", b"q"] {
        assert!(miss(&native, piece, &mut ids, &mut cache));
    }
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(
        ids,
        [7, id("xy"), id("a"), id("b"), id("xy"), id("q"), id("q")]
    );
    assert_eq!(
        cache.packed.len(),
        1,
        "cleared at every piece after the first"
    );
}

#[test]
fn a_miss_that_stands_alone_is_answered_where_it_is_met() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let xy = model.token_to_id("xy").expect("xy");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7; WAITING_GAP + 1];
    cache.last_miss = 0;
    assert!(
        miss(&native, b"xy", &mut ids, &mut cache),
        "the seed answered"
    );
    assert_eq!(ids.len(), WAITING_GAP + 2);
    assert_eq!(ids.last(), Some(&xy));
    assert!(cache.waiting.is_empty());
    assert_eq!(cache.packed.len(), 1);
    cache.last_miss = 0;
    assert!(
        !miss(&native, b"xyq", &mut ids, &mut cache),
        "the slow call's"
    );
    assert_eq!(ids.len(), WAITING_GAP + 2, "no hole");
    assert!(cache.waiting.is_empty());
    assert!(
        miss(&native, b"ab", &mut ids, &mut cache),
        "close behind: it waits"
    );
    assert_eq!(cache.waiting.len(), 1);
}

#[test]
fn a_miss_far_behind_the_last_one_has_the_waiting_pieces_answered() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xy", &mut ids, &mut cache));
    assert_eq!(cache.waiting.len(), 1);
    ids.resize(ids.len() + WAITING_GAP + 1, 8);
    assert!(miss(&native, b"ab", &mut ids, &mut cache), "answered");
    assert!(cache.waiting.is_empty());
    let mut expected = vec![7, id("xy")];
    expected.resize(expected.len() + WAITING_GAP + 1, 8);
    expected.extend([id("a"), id("b")]);
    assert_eq!(ids, expected);
    assert_eq!(cache.packed.len(), 2, "both are learned");
}

#[test]
fn as_many_pieces_as_are_answered_together_are_answered_at_the_last() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    let words: Vec<String> = (0..WAITING_PIECES as u32).map(word).collect();
    let (last, waiting) = words.split_last().expect("words");
    for piece in waiting {
        assert!(miss(&native, piece.as_bytes(), &mut ids, &mut cache));
    }
    assert_eq!(cache.waiting.len(), WAITING_PIECES - 1);
    assert!(miss(&native, last.as_bytes(), &mut ids, &mut cache));
    assert!(cache.waiting.is_empty());
    let mut expected = vec![7];
    for piece in &words {
        expected.extend(model.tokenize(piece).expect("tokens").iter().map(|t| t.id));
    }
    assert_eq!(ids, expected);
}

#[test]
fn a_miss_does_not_wait_where_a_short_piece_may_need_the_model() {
    for (gone, ignore_merges) in [(Some(0x0B), false), (None, true)] {
        let mut vocab = Vocab::default();
        for (id, c) in bytes_char().iter().enumerate() {
            if Some(id) != gone {
                vocab.insert(c.to_string(), id as u32);
            }
        }
        vocab.insert("xy".to_owned(), 300);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
            .ignore_merges(ignore_merges)
            .build()
            .expect("bpe");
        let mut tokenizer = HfTokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(byte_level(true)));
        tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
        let native = seeded(&tokenizer);
        assert!(!native.misses_wait, "{gone:?} {ignore_merges}");
        let mut cache = native.thread_piece_cache().borrow_mut();
        let mut ids = vec![7, 8, 9];
        cache.last_miss = 2;
        assert!(
            !miss(&native, b"xy", &mut ids, &mut cache),
            "the slow call's"
        );
        assert_eq!(ids, [7, 8, 9], "no hole");
        assert!(cache.waiting.is_empty());
    }
}

#[test]
fn a_thread_whose_table_outgrew_its_reservation_does_not_wait() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(
        miss(&native, b"xy", &mut ids, &mut cache),
        "young: it waits"
    );
    assert_eq!(ids, [7, 0]);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy")]);
    let share = cache.share;
    let mut pieces = 0u32;
    while cache.packed.slots() <= THREAD_BACKING_SLOTS {
        let piece = format!("{pieces:07}");
        let key = ShortPieceKey::of(piece.as_bytes()).expect("key");
        assert!(cache.packed.insert(key, &[1], share));
        pieces += 1;
    }
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(
        miss(&native, b"ab", &mut ids, &mut cache),
        "the seed answered"
    );
    assert_eq!(ids, [7, id("a"), id("b")]);
    assert!(cache.waiting.is_empty());
}

#[test]
fn a_table_past_the_near_caches_answers_held_pieces_in_the_order_cut() {
    let mut state = 0x4153_4B5F_4148_4541u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "cl100k-ignore-merges")
        .expect("the shape");
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    {
        let mut cache = native.thread_piece_cache().borrow_mut();
        cache.packed = ShortPieceTable::for_entries(ASK_AHEAD_SLOTS);
        assert!(cache.packed.slots() > ASK_AHEAD_SLOTS);
    }
    let handed = "let x = a[1]; // one, two\n".repeat(64);
    let mixed: String = (0..600u32)
        .map(|item| {
            let head = if item.is_multiple_of(20) {
                "caf\u{e9} "
            } else {
                ""
            };
            format!("{head}item {item} costs {}, ", item * 37 % 1000)
        })
        .collect();
    let pattern = &native.stages[0].pattern;
    let left = pattern.for_each_match::<true, _>(&handed, false, |_, _| {});
    assert!(pattern.by_blocks(&handed[left..]).is_some());
    assert!(pattern.by_blocks(&mixed).is_some());
    for (cut, text) in [("handed over", handed), ("by blocks", mixed)] {
        let reference = tokenizer
            .encode(text.as_str(), false)
            .expect("encode")
            .get_ids()
            .to_vec();
        for lap in ["new text", "read again"] {
            let ids = native
                .encode_with(Some(tokenizer.get_model()), &text, false, false)
                .expect("serial");
            assert_eq!(ids, reference, "{cut}, {lap}");
        }
    }
}

fn callers_join(native: &NativeEncoder, callers: usize) {
    native.threads.store(callers, Ordering::Relaxed);
    native.callers.store(callers, Ordering::Relaxed);
}

#[test]
fn a_thread_that_has_cleared_takes_what_the_threads_have_merged() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let key = ShortPieceKey::of(b"xyq").expect("key");
    native.learned_pieces().learn(key, &[5, 6, 7]);
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(
        miss(&native, b"xyq", &mut ids, &mut cache),
        "young and close: it waits"
    );
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy"), id("q")], "a young thread merges");
    let share = cache.share;
    cache.clear_short(share);
    drop(cache);
    assert!(!native.piece_cache_for_call().shares);
    callers_join(&native, LEARNED_FROM_THREADS);
    let mut cache = native.piece_cache_for_call();
    assert!(cache.shares);
    let mut ids = vec![7; WAITING_GAP + 1];
    cache.last_miss = 0;
    assert!(
        miss(&native, b"xyq", &mut ids, &mut cache),
        "cleared: it waits, far behind the last miss"
    );
    assert_eq!(cache.waiting.len(), 1);
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids[WAITING_GAP + 1..], [5, 6, 7]);
    let mut kept = Vec::new();
    assert!(cache.packed.ids_into(key, &mut kept), "kept by the thread");
    assert_eq!(kept, [5, 6, 7]);
    assert_eq!(cache.asked, 1);
    assert_eq!(cache.of_use, 1);

    let hit_key = ShortPieceKey::of(b"xqz").expect("hit key");
    let miss_key = ShortPieceKey::of(b"ba").expect("miss key");
    native.learned_pieces().learn(hit_key, &[8, 9]);
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xqz", &mut ids, &mut cache));
    assert!(miss(&native, b"ba", &mut ids, &mut cache));
    cache.packed.reset_probe_counts();
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, 8, 9, id("b"), id("a")]);
    assert_eq!(
        cache.packed.probe_count(),
        0,
        "post-clear learned batch takes Empty -> fresh_vacancy without re-probing packed"
    );
    assert_eq!(cache.packed.probed_inserts, 0);
    assert_eq!(cache.asked, 3);
    assert_eq!(cache.of_use, 2);
    let mut hit_kept = Vec::new();
    assert!(cache.packed.ids_into(hit_key, &mut hit_kept));
    assert_eq!(hit_kept, [8, 9]);
    let part = native
        .learned_pieces()
        .read(miss_key)
        .expect("read lock released before learn");
    let entry = part
        .probe(miss_key)
        .ok()
        .expect("merged miss told to learned table");
    let mut told = Vec::new();
    part.append(entry, &mut told);
    assert_eq!(told, [id("b"), id("a")]);
}

#[test]
fn a_thread_that_has_cleared_tells_what_it_merges() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let share = cache.share;
    cache.clear_short(share);
    drop(cache);
    callers_join(&native, LEARNED_FROM_THREADS);
    let mut cache = native.piece_cache_for_call();
    let mut ids = vec![7];
    cache.last_miss = 0;
    for piece in [&b"xyq"[..], b"xy"] {
        assert!(miss(&native, piece, &mut ids, &mut cache));
    }
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy"), id("q"), id("xy")]);
    let learned = native.learned_pieces();
    let told = |piece: &[u8]| {
        let key = ShortPieceKey::of(piece).expect("key");
        let part = learned.read(key).expect("no writer");
        let mut ids = Vec::new();
        part.probe(key).ok().map(|entry| {
            part.append(entry, &mut ids);
            ids
        })
    };
    assert_eq!(told(b"xyq"), Some(vec![id("xy"), id("q")]));
    assert_eq!(told(b"xy"), None);
}

#[test]
fn a_thread_keeps_a_quarter_of_its_share_once_enough_threads_call() {
    let (_, native) = waiting_fixture();
    assert_eq!(native.piece_cache_for_call().share, PIECE_CACHE_CAPACITY);
    callers_join(&native, LEARNED_FROM_THREADS);
    assert_eq!(
        native.piece_cache_for_call().share,
        PIECE_CACHE_CAPACITY / GROWN_SHARE_PART
    );
    assert!(!native.piece_cache_for_call().shares, "it has not cleared");
    callers_join(&native, 1);
    native
        .thread_piece_cache()
        .borrow_mut()
        .clear_short(PIECE_CACHE_CAPACITY);
    assert_eq!(
        native.piece_cache_for_call().share,
        PIECE_CACHE_CAPACITY,
        "too few threads call"
    );
    callers_join(&native, LEARNED_FROM_THREADS);
    assert_eq!(
        native.piece_cache_for_call().share,
        PIECE_CACHE_CAPACITY / GROWN_SHARE_PART
    );
    assert!(
        native.learned.get().is_none(),
        "no table before the first ask"
    );
    assert_eq!(
        native.learned_pieces().entries(),
        LEARNED_FROM_THREADS * PIECE_CACHE_CAPACITY / 2
    );
    callers_join(&native, 16);
    assert_eq!(
        native.learned_pieces().entries(),
        LEARNED_FROM_THREADS * PIECE_CACHE_CAPACITY / 2
    );
}

#[test]
fn a_thread_keeps_its_whole_share_where_no_miss_asks_the_learned_table() {
    let mut state = 0x5EED_5EED_5EED_5EEDu64;
    let sentencepiece = sentencepiece_tokenizer(&sentencepiece_shapes()[0], &mut state);
    let mut vocab = Vocab::default();
    for (id, c) in bytes_char().iter().enumerate() {
        if id != 0x0B {
            vocab.insert(c.to_string(), id as u32);
        }
    }
    vocab.insert("xy".to_owned(), 300);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("x".to_owned(), "y".to_owned())])
        .build()
        .expect("bpe");
    let mut lacking = HfTokenizer::new(bpe);
    lacking.with_pre_tokenizer(Some(byte_level(true)));
    lacking.with_decoder(Some(ByteLevelDecoder::default()));
    let text: String = (0..2_000).map(|i| format!(" {}", word(i))).collect();
    for tokenizer in [&sentencepiece, &lacking] {
        let native = seeded(tokenizer);
        let model = tokenizer.get_model();
        assert!(!native.misses_wait);
        let few = native
            .encode_with(Some(model), &text, false, false)
            .expect("ids");
        callers_join(&native, LEARNED_FROM_THREADS);
        native
            .thread_piece_cache()
            .borrow_mut()
            .clear_short(PIECE_CACHE_CAPACITY);
        let cache = native.piece_cache_for_call();
        assert_eq!((cache.share, cache.shares), (PIECE_CACHE_CAPACITY, false));
        drop(cache);
        let many = native
            .encode_with(Some(model), &text, false, false)
            .expect("ids");
        assert_eq!(many, few);
        assert!(native.learned.get().is_none(), "no table is made");
    }
}

#[test]
fn a_long_text_reads_the_table_back_after_a_lost_processor() {
    let mut cache = PieceCache::with_share(1);
    let bytes = 8192;
    let given = READ_BACK_BASE + READ_BACK_PER_BYTE * 8192;
    let first = Instant::now();
    assert!(!cache.reads_back(first, bytes), "none before it");
    let at_once = first + given;
    assert!(!cache.reads_back(at_once, bytes), "it follows at once");
    let waited = at_once + given + Duration::from_micros(1);
    assert!(cache.reads_back(waited, bytes), "the thread waited");
    let rested = waited + READ_BACK_WITHIN;
    assert!(!cache.reads_back(rested, bytes), "the thread rested");

    let (tokenizer, mut native) = waiting_fixture();
    native.processors = 1;
    let text = "xy ".repeat(READ_BACK_MIN_BYTES);
    for (others, noted) in [(1, true), (0, false)] {
        native.inside.store(others, Ordering::Relaxed);
        native
            .encode(Some(tokenizer.get_model()), &text, false)
            .expect("ids");
        let last_long = native.thread_piece_cache().borrow().last_long;
        assert_eq!(last_long.is_some(), noted, "{others} more inside");
        assert_eq!(native.inside.load(Ordering::Relaxed), others);
    }
}

#[test]
fn threads_that_share_at_one_time_encode_as_a_young_thread_does() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let texts: Vec<String> = (0..20_000)
        .step_by(ASKS_JUDGED as usize / 2)
        .map(|from| {
            (from..from + ASKS_JUDGED / 2)
                .map(|i| format!(" {}", word(i)))
                .collect()
        })
        .collect();
    let young: Vec<Vec<u32>> = texts
        .iter()
        .map(|text| {
            native
                .encode_with(Some(model), text, false, false)
                .expect("ids")
        })
        .collect();
    let small = LearnedPieces::for_entries(64 * 64);
    assert!(native.learned.set(small).is_ok(), "no table yet");
    let threads = 2 * LEARNED_FROM_THREADS;
    let all_called = std::sync::Barrier::new(threads);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let share = native.piece_cache_for_call().share;
                all_called.wait();
                for _ in 0..2 {
                    for (text, young) in texts.iter().zip(&young) {
                        native.thread_piece_cache().borrow_mut().clear_short(share);
                        let ids = native
                            .encode_with(Some(model), text, false, false)
                            .expect("ids");
                        assert!(native.piece_cache_for_call().shares);
                        assert_eq!(&ids, young);
                    }
                }
            });
        }
    });
    let learned = native.learned_pieces();
    assert_eq!(learned.entries(), 64 * 64, "the table made by hand");
    let set_down = |i| {
        let key = ShortPieceKey::of(word(i).as_bytes()).expect("key");
        matches!(learned.read(key), Some(learned_pieces::PartRead::Full(_)))
    };
    assert!((0..2_000).all(set_down), "every part was set down");
}

#[test]
fn a_thread_that_has_cleared_encodes_as_it_did_before() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let text: String = (0..5_000).map(|i| format!(" {}", word(i))).collect();
    let young = native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    assert!(
        native.learned.get().is_none(),
        "a young thread asks nothing"
    );
    callers_join(&native, LEARNED_FROM_THREADS);
    for _ in 0..2 {
        {
            let mut cache = native.thread_piece_cache().borrow_mut();
            let share = cache.share;
            cache.clear_short(share);
        }
        let cleared = native
            .encode_with(Some(model), &text, false, false)
            .expect("ids");
        assert_eq!(cleared, young);
        assert!(native.learned.get().is_some(), "a cleared thread asked");
    }
}

#[test]
fn a_thread_the_learned_table_does_not_answer_rests_and_asks_again() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let words = |from: u32, len: usize| -> String {
        (from..from + len as u32)
            .map(|i| format!(" {}", word(i)))
            .collect()
    };
    let encode = |text: &str| {
        native
            .encode_with(Some(model), text, false, false)
            .expect("ids")
    };
    let few = words(20_000, 2 * ASKS_JUDGED as usize);
    let many = words(30_000, ASKS_RESTED);
    let again = words(40_000, 2 * ASKS_JUDGED as usize);
    let young = (encode(&few), encode(&many), encode(&again));
    callers_join(&native, LEARNED_FROM_THREADS);
    let clear = || {
        let mut cache = native.thread_piece_cache().borrow_mut();
        let share = cache.share;
        cache.clear_short(share);
    };
    clear();
    assert!(native.piece_cache_for_call().shares);
    assert_eq!(encode(&few), young.0);
    assert!(!native.piece_cache_for_call().shares, "the thread rests");
    assert_eq!(encode(&many), young.1);
    assert!(native.piece_cache_for_call().shares, "it asks again");
    assert_eq!(encode(&again), young.2);
    assert!(!native.piece_cache_for_call().shares, "it rests again");
    clear();
    assert!(native.piece_cache_for_call().shares, "a clear ends a rest");
}

#[test]
fn a_thread_rests_where_the_learned_table_answers_under_one_ask_in_two() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let spaced = |i: u32| format!(" {}", word(i));
    let encode = |text: &str| {
        native
            .encode_with(Some(model), text, false, false)
            .expect("ids")
    };
    let mixed = |held: u32, new: u32| -> String {
        (0..3 * ASKS_JUDGED)
            .map(|i| spaced(if i % 3 < held { 20_000 + i } else { new + i }))
            .collect()
    };
    let (most, third) = (mixed(2, 30_000), mixed(1, 40_000));
    let young = (encode(&most), encode(&third));
    callers_join(&native, LEARNED_FROM_THREADS);
    let clear = || {
        let mut cache = native.thread_piece_cache().borrow_mut();
        let share = cache.share;
        cache.clear_short(share);
    };
    for from in (20_000..20_000 + 3 * ASKS_JUDGED).step_by(ASKS_JUDGED as usize / 2) {
        clear();
        encode(
            &(from..from + ASKS_JUDGED / 2)
                .map(spaced)
                .collect::<String>(),
        );
    }
    clear();
    assert_eq!(encode(&most), young.0);
    assert!(native.piece_cache_for_call().shares, "two asks in three");
    clear();
    assert_eq!(encode(&third), young.1);
    assert!(!native.piece_cache_for_call().shares, "one ask in three");
}

#[test]
fn the_threads_of_a_pool_do_not_count_as_callers() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let short = " xy ab xyq";
    let width = 2 * LEARNED_FROM_THREADS;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(width)
        .build()
        .expect("a pool");
    native
        .encode_with(Some(model), short, false, false)
        .expect("ids");
    let joined = pool.broadcast(|_| native.piece_cache_for_call().share);
    assert_eq!(joined.len(), width);
    let threads = width + 1;
    assert_eq!(native.threads.load(Ordering::Relaxed), threads);
    assert_eq!(native.callers.load(Ordering::Relaxed), 1);
    let whole = PIECE_CACHE_TOTAL_CAPACITY / threads;
    assert_eq!(native.piece_cache_for_call().share, whole);
    native.thread_piece_cache().borrow_mut().clear_short(whole);
    assert!(
        !native.piece_cache_for_call().shares,
        "one caller, a wide pool: as it was"
    );
    assert!(pool
        .broadcast(|_| native.piece_cache_for_call().share)
        .iter()
        .all(|share| *share == whole));
    let more = LEARNED_FROM_THREADS - 1;
    let all_called = std::sync::Barrier::new(more);
    std::thread::scope(|scope| {
        for _ in 0..more {
            scope.spawn(|| {
                native
                    .encode_with(Some(model), short, false, false)
                    .expect("ids");
                all_called.wait();
            });
        }
    });
    let threads = threads + more;
    assert_eq!(native.threads.load(Ordering::Relaxed), threads);
    assert_eq!(native.callers.load(Ordering::Relaxed), LEARNED_FROM_THREADS);
    let quarter = PIECE_CACHE_TOTAL_CAPACITY / threads / GROWN_SHARE_PART;
    let cache = native.piece_cache_for_call();
    assert_eq!((cache.share, cache.shares), (quarter, true));
    drop(cache);
    assert!(pool
        .broadcast(|_| native.piece_cache_for_call().share)
        .iter()
        .all(|share| *share == quarter));
}

#[test]
fn callers_of_long_texts_alone_are_not_counted() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let mut state = 0x5EED_0000_0000_0008u64;
    let text = long_text(&mut state, &[], 2 * PARALLEL_MIN_BYTES);
    let one = native
        .encode_with(Some(model), &text, true, false)
        .expect("ids");
    let together = std::sync::Barrier::new(LEARNED_FROM_THREADS);
    std::thread::scope(|scope| {
        for _ in 0..LEARNED_FROM_THREADS {
            scope.spawn(|| {
                together.wait();
                let ids = native
                    .encode_with(Some(model), &text, true, false)
                    .expect("ids");
                assert!(ids == one, "a caller's ids are not those of one thread");
            });
        }
    });
    assert!(native.threads.load(Ordering::Relaxed) > 0);
    assert_eq!(native.callers.load(Ordering::Relaxed), 0);
    assert!(native.learned.get().is_none(), "no table is made");

    // Same invariant through the segmented PieceSession entry: opening a session that is
    // dropped unused (e.g. a single long checkpoint piece in tiktoken.rs) must never touch
    // thread caches or count callers, even on a one-thread pool.
    let (_unused_tok, unused_native) = waiting_fixture();
    let unused_share = unused_native.piece_cache_share();
    let unused_barrier = &std::sync::Barrier::new(LEARNED_FROM_THREADS);
    let unused_ref = &unused_native;
    let text_len = text.len();
    std::thread::scope(|scope| {
        for _ in 0..LEARNED_FROM_THREADS {
            scope.spawn(move || {
                unused_barrier.wait();
                let session = unused_ref.open_piece_session(text_len);
                drop(session);
            });
        }
    });
    assert_eq!(unused_native.threads.load(Ordering::Relaxed), 0);
    assert_eq!(unused_native.callers.load(Ordering::Relaxed), 0);
    assert_eq!(unused_native.piece_cache_share(), unused_share);

    // When the global pool has >1 worker, pool-only PieceSessions also leave callers at 0.
    if NativeEncoder::worth_the_pool(&text) {
        let (seg_tok, seg_native) = waiting_fixture();
        let seg_model = seg_tok.get_model();
        let seg_barrier = &std::sync::Barrier::new(LEARNED_FROM_THREADS);
        let seg_native_ref = &seg_native;
        let text_ref = text.as_str();
        let one_ref = one.as_slice();
        std::thread::scope(|scope| {
            for _ in 0..LEARNED_FROM_THREADS {
                scope.spawn(move || {
                    seg_barrier.wait();
                    let mut session = seg_native_ref.open_piece_session(text_ref.len());
                    let mut ids = Vec::new();
                    session
                        .encode_into(Some(seg_model), text_ref, true, true, &mut ids)
                        .expect("pool-only session encode_into");
                    assert_eq!(ids, one_ref, "pool-only session ids must match flat encode");
                });
            }
        });
        let pool_threads = seg_native.threads.load(Ordering::Relaxed);
        assert!(pool_threads > 0);
        let unquartered =
            (PIECE_CACHE_TOTAL_CAPACITY / pool_threads).clamp(1, PIECE_CACHE_CAPACITY);
        assert_eq!(
            seg_native.callers.load(Ordering::Relaxed),
            0,
            "pool-only PieceSessions must not count non-pool callers"
        );
        assert!(
            !seg_native.enough_callers(),
            "pool-only sessions must not trip enough_callers"
        );
        assert_eq!(
            seg_native.piece_cache_share(),
            unquartered,
            "cache share must stay unquartered"
        );
        assert!(seg_native.learned.get().is_none(), "no learned table made");
    }
}

#[test]
fn a_waiting_piece_is_merged_under_its_own_ascii_flag() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let piece = "x\u{e9}";
    let spelled: String = piece
        .bytes()
        .map(|b| native.alphabet[usize::from(b)])
        .collect();
    let mut expected = vec![7];
    expected.extend(
        model
            .tokenize(&spelled)
            .expect("tokens")
            .iter()
            .map(|t| t.id),
    );
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, piece.as_bytes(), &mut ids, &mut cache));
    cache.unit_ascii = true;
    native.answer_waiting(&mut ids, &mut cache);
    assert!(
        cache.unit_ascii,
        "the flag of the unit being encoded is as it was"
    );
    assert_eq!(ids, expected);
}

fn word(mut i: u32) -> String {
    let mut word = String::new();
    loop {
        word.push(char::from(b'a' + (i % 26) as u8));
        i /= 26;
        if i == 0 {
            return word;
        }
    }
}

#[test]
fn piece_caches_stay_within_their_bound_across_threads() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let threads = 24u32;
    let counted = 4_096;
    native.threads.store(counted, Ordering::Relaxed);
    let barrier = std::sync::Barrier::new(threads as usize);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (native, barrier) = (&native, &barrier);
            scope.spawn(move || {
                native.encode(Some(model), "warm", false).expect("ids");
                barrier.wait();
                let text: String = (0..15_000)
                    .map(|i| format!(" {}", word(i * threads + t)))
                    .collect();
                native
                    .encode_with(Some(model), &text, false, false)
                    .expect("ids");
            });
        }
    });
    assert_eq!(
        native.threads.load(Ordering::Relaxed),
        counted + threads as usize
    );
    let share = native.piece_cache_share();
    assert!(share < PIECE_CACHE_CAPACITY, "{share}");
    let long_share = native.long_piece_bytes_share();
    assert!(long_share < LONG_PIECE_BYTES_CAPACITY, "{long_share}");
    let caches: Vec<usize> = native
        .piece_cache
        .iter_mut()
        .map(|cache| cache.get_mut().short_entries())
        .collect();
    assert_eq!(caches.len(), threads as usize, "{caches:?}");
    assert!(
        caches.iter().all(|&entries| entries <= share),
        "share {share}, caches {caches:?}"
    );
    assert!(
        caches.iter().sum::<usize>() <= PIECE_CACHE_TOTAL_CAPACITY,
        "{caches:?}"
    );
    let slots: Vec<usize> = native
        .piece_cache
        .iter_mut()
        .map(|cache| cache.get_mut().packed.slots())
        .collect();
    assert!(
        slots
            .iter()
            .all(|&slots| slots <= ShortPieceTable::slots_for(share)),
        "share {share}, slots {slots:?}"
    );
}

#[test]
fn a_threads_packed_table_grows_with_use_and_follows_a_fallen_share() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let packed = |native: &mut NativeEncoder| -> (usize, usize) {
        let caches: Vec<(usize, usize)> = native
            .piece_cache
            .iter_mut()
            .map(|cache| {
                let packed = &cache.get_mut().packed;
                (packed.slots(), packed.len())
            })
            .collect();
        assert_eq!(caches.len(), 1, "{caches:?}");
        caches[0]
    };
    let short = native
        .encode(Some(model), "a few words", false)
        .expect("ids");
    let (slots, len) = packed(&mut native);
    assert_eq!(slots, MIN_SLOTS, "a short prompt grows nothing");
    assert!(len <= 4, "{len}");
    let text: String = (0..20_000).map(|i| format!(" {}", word(i))).collect();
    native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    let (slots, len) = packed(&mut native);
    assert!(len >= 20_000, "{len}");
    assert!(len < PIECE_CACHE_CAPACITY, "{len}");
    assert_eq!(slots, ShortPieceTable::slots_for(len));
    assert!(slots < ShortPieceTable::slots_for(PIECE_CACHE_CAPACITY));
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(share < len / 4, "{share} < {len} / 4");
    let more: String = (20_000..25_000).map(|i| format!(" {}", word(i))).collect();
    native
        .encode_with(Some(model), &more, false, false)
        .expect("ids");
    let (slots, len) = packed(&mut native);
    assert_eq!(slots, ShortPieceTable::slots_for(share));
    assert!(len <= share, "{len} <= {share}");
    assert_eq!(native.encode(Some(model), "a few words", false), Ok(short));
}

#[test]
fn a_thread_at_the_full_share_counts_its_packed_table_by_its_slots() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let model = tokenizer.get_model();
    for (threads, clears) in [(1, 0), (32, 1)] {
        let native = seeded(&tokenizer);
        let mut cache = native.thread_piece_cache().borrow_mut();
        native.threads.store(threads, Ordering::Relaxed);
        let share = native.piece_cache_share();
        for i in 0..=share as u32 {
            let key = ShortPieceKey::of(word(i).as_bytes()).expect("key");
            assert!(cache.packed.insert(key, &[1], share));
        }
        drop(cache);
        native
            .encode_with(Some(model), " one more piece", false, false)
            .expect("ids");
        let cache = native.thread_piece_cache().borrow();
        assert_eq!(cache.clears, clears, "{threads} threads");
    }
}

#[test]
fn a_thread_reads_the_merge_table_at_its_second_call_or_before_a_long_first_text() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let tokenizer = tokenizer_of(&shapes()[0], &mut state);
    let model = tokenizer.get_model();
    let native = seeded(&tokenizer);
    let left_after = |text: &str| {
        native
            .encode_with(Some(model), text, false, false)
            .expect("ids");
        native.thread_piece_cache().borrow().calls_to_read
    };
    assert_eq!(left_after(" one more piece"), 1, "the first call");
    assert_eq!(left_after(" one more piece"), 0, "the second call reads");
    let long = " one more piece".repeat(READ_AT_ONCE_BYTES / 15 + 1);
    let on_a_new_thread =
        std::thread::scope(|scope| scope.spawn(|| left_after(&long)).join().expect("a thread"));
    assert_eq!(on_a_new_thread, 0, "a long first text has the read first");
}

#[test]
fn a_rehearsal_reads_for_the_loading_thread_and_makes_no_cache_of_it() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let tokenizer = tokenizer_of(&shapes()[0], &mut state);
    let model = tokenizer.get_model();
    let mut native = seeded(&tokenizer);
    native.rehearse(Some(model));
    assert_eq!(native.threads.load(Ordering::Relaxed), 0);
    let (loader, read_at) = native.load_read.take().expect("the load's stamp");
    let fresh = read_at + Duration::from_secs(3600);
    native.load_read = OnceLock::from((loader, fresh));
    assert!(!native.load_read_holds(fresh + LOAD_READ_HOLDS), "later");
    let reads_after_two_calls = || {
        for _ in 0..2 {
            native
                .encode_with(Some(model), " one more piece", false, false)
                .expect("ids");
        }
        let merges = native.merges.as_ref().expect("a merge table");
        merges.reads.load(Ordering::Relaxed)
    };
    assert_eq!(reads_after_two_calls(), 1, "the load's read stands in");
    let elsewhere =
        std::thread::scope(|scope| scope.spawn(reads_after_two_calls).join().expect("a thread"));
    assert_eq!(elsewhere, 2, "another thread reads the table itself");
}

#[test]
fn a_thread_whose_share_fell_is_within_it_from_its_next_encode_on() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let entries = |native: &mut NativeEncoder| -> usize {
        native
            .piece_cache
            .iter_mut()
            .map(|cache| cache.get_mut().short_entries())
            .sum()
    };
    let head: String = (0..200).map(|i| format!(" {}", word(i))).collect();
    let text: String = (0..20_000).map(|i| format!(" {}", word(i))).collect();
    let before = native
        .encode_with(Some(model), &head, false, false)
        .expect("ids");
    native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    assert!(entries(&mut native) >= 20_000);
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(share < 20_000, "{share}");
    assert!(entries(&mut native) >= 20_000);
    let after = native
        .encode_with(Some(model), &head, false, false)
        .expect("ids");
    assert_eq!(after, before);
    let held = entries(&mut native);
    assert!(held <= share, "{held} <= {share}");
}

#[test]
fn a_thread_whose_packed_table_outgrew_its_share_cuts_it_back_at_its_next_encode() {
    let mut state = 0xF00D_CAFE_DEAD_BEEFu64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let slots = |native: &mut NativeEncoder| -> usize {
        native
            .piece_cache
            .iter_mut()
            .map(|cache| cache.get_mut().packed_slots())
            .sum()
    };
    let entries = |native: &mut NativeEncoder| -> usize {
        native
            .piece_cache
            .iter_mut()
            .map(|cache| cache.get_mut().short_entries())
            .sum()
    };
    let head: String = (0..200).map(|i| format!(" {}", word(i))).collect();
    let text: String = (0..20_000).map(|i| format!(" {}", word(i))).collect();
    let before = native
        .encode_with(Some(model), &head, false, false)
        .expect("ids");
    native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    let grown = slots(&mut native);
    native.threads.store(256, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(entries(&mut native) > share, "{share}");
    assert_eq!(
        native
            .encode_with(Some(model), &head, false, false)
            .expect("ids"),
        before
    );
    assert!(entries(&mut native) <= share);
    assert_eq!(slots(&mut native), grown);
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(entries(&mut native) <= share, "{share}");
    assert!(grown > ShortPieceTable::slots_for(share), "{grown} slots");
    assert_eq!(
        native
            .encode_with(Some(model), &head, false, false)
            .expect("ids"),
        before
    );
    let kept = slots(&mut native);
    assert!(
        kept <= ShortPieceTable::slots_for(share),
        "{kept} slots for a share of {share}"
    );
}

#[test]
fn a_thread_whose_map_outgrew_its_share_remakes_it_at_its_next_encode() {
    let mut state = 0xCAFE_F00D_BEEF_DEADu64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let capacity = |native: &mut NativeEncoder| -> usize {
        native
            .piece_cache
            .iter_mut()
            .map(|cache| cache.get_mut().map_capacity())
            .sum()
    };
    let entries = |native: &mut NativeEncoder| -> usize {
        native
            .piece_cache
            .iter_mut()
            .map(|cache| cache.get_mut().short_entries())
            .sum()
    };
    let head: String = (0..200).map(|i| format!(" {}", letters(20, i))).collect();
    let text: String = (0..20_000)
        .map(|i| format!(" {}", letters(20, i)))
        .collect();
    let before = native
        .encode_with(Some(model), &head, false, false)
        .expect("ids");
    native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    assert!(entries(&mut native) >= 20_000);
    let grown = capacity(&mut native);
    assert!(grown >= 20_000, "{grown}");
    native.threads.store(256, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(grown <= 2 * share, "{grown} for a share of {share}");
    assert_eq!(
        native
            .encode_with(Some(model), &head, false, false)
            .expect("ids"),
        before
    );
    assert!(entries(&mut native) <= share);
    assert_eq!(capacity(&mut native), grown);
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(entries(&mut native) <= share, "{share}");
    assert!(grown > 2 * share, "{grown} for a share of {share}");
    assert_eq!(
        native
            .encode_with(Some(model), &head, false, false)
            .expect("ids"),
        before
    );
    let kept = capacity(&mut native);
    assert!(kept <= 2 * share, "{kept} for a share of {share}");
}

fn letters(len: usize, i: u32) -> String {
    let mut text = word(i);
    while text.len() < len {
        text.push('X');
    }
    text
}

fn long_entry_bytes(piece: &[u8], ids: &[u32]) -> usize {
    LONG_PIECE_ENTRY_BYTES + piece.len() + size_of_val(ids)
}

fn long_pieces_past(share: usize) -> u32 {
    u32::try_from(share / (LONG_PIECE_ENTRY_BYTES + 80) + 1).expect("a count of pieces")
}

fn long_lines(pieces: u32) -> String {
    (0..pieces)
        .map(|i| format!("{}\n", letters(80, i)))
        .collect()
}

#[test]
fn pieces_of_sixteen_to_thirty_two_bytes_are_kept_by_their_id_count() {
    let tokenizer = split_tokenizer(QWEN35, cluster_model("abcd", "efgh"));
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let (mut fit, mut over) = (0, 0);
    let mut text = String::new();
    let mut pieces: Vec<String> = Vec::new();
    for words in 2..=3 {
        for extra in 0..=4 {
            pieces.push("abcdefgh".repeat(words) + &"vwxy"[..extra]);
        }
    }
    pieces.push("abcdefgh".repeat(4));
    pieces.extend((0..100u32).map(|i| letters(16 + i as usize % 17, i)));
    for piece in &pieces {
        let alone = tokenizer.encode(piece.as_str(), false).expect("encode");
        if alone.get_ids().len() <= 7 {
            fit += 1;
        } else {
            over += 1;
        }
        text.push_str(piece);
        text.push('\n');
    }
    assert!(
        fit > 0 && over > 0,
        "both tiers are exercised: {fit} fit, {over} over"
    );
    let reference = tokenizer.encode(text.as_str(), false).expect("encode");
    let first = native.encode(Some(model), &text, false).expect("ids");
    assert_eq!(first, reference.get_ids());
    {
        let cache = native
            .piece_cache
            .get()
            .expect("this thread's cache")
            .borrow();
        assert_eq!((cache.wide.len(), cache.short.len()), (fit, over));
    }
    assert_eq!(
        native.encode(Some(model), &text, false).expect("ids"),
        first
    );
}

#[test]
fn a_thread_whose_wide_table_outgrew_its_share_gives_it_back_at_its_next_encode() {
    let mut state = 0xFACE_B00C_0DD5_EED5u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let text = " a b c";
    let before = native
        .encode_with(Some(model), text, false, false)
        .expect("ids");
    for cache in &mut native.piece_cache {
        let cache = cache.get_mut();
        for i in 0..16_000u32 {
            let key = WideKey::of(letters(20, i).as_bytes()).expect("a key");
            assert!(cache.wide.insert(key, &[i, i + 1], cache.share));
        }
    }
    let slots = |native: &mut NativeEncoder| -> usize {
        native
            .piece_cache
            .iter_mut()
            .map(|cache| cache.get_mut().wide_slots())
            .sum()
    };
    let entries = |native: &mut NativeEncoder| -> usize {
        native
            .piece_cache
            .iter_mut()
            .map(|cache| cache.get_mut().short_entries())
            .sum()
    };
    let grown = slots(&mut native);
    assert_eq!(grown, 32_768);
    assert!(entries(&mut native) >= 16_000);
    native.threads.store(300, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(
        share < 16_000 && grown <= WidePieceTable::slots_for(share),
        "{share}"
    );
    assert_eq!(
        native
            .encode_with(Some(model), text, false, false)
            .expect("ids"),
        before
    );
    assert!(entries(&mut native) <= share);
    assert_eq!(slots(&mut native), grown);
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(grown > WidePieceTable::slots_for(share), "{share}");
    assert_eq!(
        native
            .encode_with(Some(model), text, false, false)
            .expect("ids"),
        before
    );
    assert_eq!(slots(&mut native), 0);
}

#[test]
fn a_wide_table_grows_within_the_share_and_keeps_the_threads_pieces() {
    let mut state = 0x5EED_0F5E_A7ED_CAFEu64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    native.threads.store(4_095, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert_eq!((share, WidePieceTable::slots_for(share)), (1_024, 2_048));
    let text = " a b c";
    let before = native
        .encode_with(Some(model), text, false, false)
        .expect("ids");
    for cache in &mut native.piece_cache {
        let cache = cache.get_mut();
        for i in 0..900u32 {
            let key = WideKey::of(letters(20, i).as_bytes()).expect("a key");
            assert!(cache.wide.insert(key, &[i, i + 1], share));
        }
        assert_eq!((cache.wide.len(), cache.wide_slots()), (900, 2_048));
    }
    assert_eq!(
        native
            .encode_with(Some(model), text, false, false)
            .expect("ids"),
        before
    );
    for cache in &mut native.piece_cache {
        let cache = cache.get_mut();
        assert_eq!((cache.wide.len(), cache.wide_slots()), (900, 2_048));
    }
}

#[test]
fn long_pieces_are_cached_by_their_bytes() {
    let mut state = 0x0BAD_F00D_1234_5678u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let short = letters(CACHED_PIECE_MAX_BYTES, 1);
    let long = letters(CACHED_PIECE_MAX_BYTES + 1, 2);
    let longest = letters(LONG_PIECE_MAX_BYTES, 3);
    let beyond = letters(LONG_PIECE_MAX_BYTES + 1, 4);
    let text = format!("{short}\n{long}\n{longest}\n{beyond}");
    let reference = tokenizer.encode(text.as_str(), false).expect("encode");
    let first = native.encode(Some(model), &text, false).expect("ids");
    assert_eq!(first, reference.get_ids());
    {
        let cache = native
            .piece_cache
            .get()
            .expect("this thread's cache")
            .borrow();
        assert!(cache.short.contains_key(short.as_bytes()));
        assert!(!cache.long.contains_key(short.as_bytes()));
        assert!(cache.long.contains_key(long.as_bytes()));
        assert!(cache.long.contains_key(longest.as_bytes()));
        assert!(!cache.long.contains_key(beyond.as_bytes()));
        assert!(!cache.short.contains_key(beyond.as_bytes()));
        assert_eq!(cache.long.len(), 2);
        let accounted: usize = cache
            .long
            .iter()
            .map(|(piece, ids)| long_entry_bytes(piece, ids))
            .sum();
        assert_eq!(cache.long_bytes, accounted);
    }
    let second = native.encode(Some(model), &text, false).expect("ids");
    assert_eq!(second, first);
    let cache = native
        .piece_cache
        .get()
        .expect("this thread's cache")
        .borrow();
    assert_eq!(cache.long.len(), 2);
    assert_eq!(
        cache.long_bytes,
        long_entry_bytes(long.as_bytes(), &cache.long[long.as_bytes()])
            + long_entry_bytes(longest.as_bytes(), &cache.long[longest.as_bytes()])
    );
}

#[test]
fn long_pieces_stay_within_their_byte_share() {
    let mut state = 0x7A7A_5B5B_3C3C_1D1Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let words = long_pieces_past(LONG_PIECE_BYTES_CAPACITY);
    native
        .encode_with(Some(model), &long_lines(words), false, false)
        .expect("ids");
    let share = native.long_piece_bytes_share();
    assert_eq!(share, LONG_PIECE_BYTES_CAPACITY);
    let cache = native
        .piece_cache
        .get()
        .expect("this thread's cache")
        .borrow();
    let accounted: usize = cache
        .long
        .iter()
        .map(|(piece, ids)| long_entry_bytes(piece, ids))
        .sum();
    assert_eq!(cache.long_bytes, accounted);
    assert!(cache.long_bytes <= share, "{} > {share}", cache.long_bytes);
    assert!(cache.long.len() < words as usize, "{}", cache.long.len());
    assert!(!cache.long.is_empty());
}

#[test]
fn a_text_of_two_to_eight_mebibytes_of_long_pieces_is_cached_whole() {
    let mut state = 0x6B6B_8A8A_A9A9_C8C8u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let words = long_pieces_past(2 << 20);
    let text = long_lines(words);
    let long = |native: &NativeEncoder| -> (usize, usize) {
        let cache = native
            .piece_cache
            .get()
            .expect("this thread's cache")
            .borrow();
        (cache.long.len(), cache.long_bytes)
    };
    let first = native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    let (entries, bytes) = long(&native);
    assert_eq!(entries, words as usize, "the tier was cleared");
    assert!(bytes > 2 << 20, "{bytes}");
    assert!(bytes < 8 << 20, "{bytes}");
    let again = native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    assert!(again == first, "the ids of the second pass differ");
    assert_eq!(long(&native), (entries, bytes), "a long piece missed");
}

#[test]
fn the_long_share_is_a_threads_bound_until_the_threads_share_the_total() {
    let mut state = 0x4F4F_6E6E_8D8D_ACACu64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let full = LONG_PIECE_BYTES_TOTAL / LONG_PIECE_BYTES_CAPACITY;
    for threads in [0, 1, full] {
        native.threads.store(threads, Ordering::Relaxed);
        let share = native.long_piece_bytes_share();
        assert_eq!(share, LONG_PIECE_BYTES_CAPACITY, "{threads} threads");
    }
    for threads in [full + 1, 2 * full, 64 * full, 4_096 * full] {
        native.threads.store(threads, Ordering::Relaxed);
        let share = native.long_piece_bytes_share();
        assert!(
            share < LONG_PIECE_BYTES_CAPACITY,
            "{share} at {threads} threads"
        );
        assert!(
            threads * share <= LONG_PIECE_BYTES_TOTAL,
            "{share} at {threads} threads"
        );
        assert!(
            threads * (share + 1) > LONG_PIECE_BYTES_TOTAL,
            "{share} at {threads} threads"
        );
    }
}

#[test]
fn long_pieces_stay_within_a_share_of_the_total() {
    let mut state = 0x5A5A_7979_9898_B7B7u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let counted = 64 * (LONG_PIECE_BYTES_TOTAL / LONG_PIECE_BYTES_CAPACITY);
    native.threads.store(counted, Ordering::Relaxed);
    let words = long_pieces_past(native.long_piece_bytes_share());
    native
        .encode_with(Some(model), &long_lines(words), false, false)
        .expect("ids");
    let threads = native.threads.load(Ordering::Relaxed);
    assert_eq!(threads, counted + 1);
    let share = native.long_piece_bytes_share();
    assert!(share < LONG_PIECE_BYTES_CAPACITY, "{share}");
    let cache = native
        .piece_cache
        .get()
        .expect("this thread's cache")
        .borrow();
    let accounted: usize = cache
        .long
        .iter()
        .map(|(piece, ids)| long_entry_bytes(piece, ids))
        .sum();
    assert_eq!(cache.long_bytes, accounted);
    assert!(cache.long_bytes <= share, "{} > {share}", cache.long_bytes);
    assert!(
        threads * cache.long_bytes <= LONG_PIECE_BYTES_TOTAL,
        "{} at {threads} threads",
        cache.long_bytes
    );
    assert!(cache.long.len() < words as usize, "{}", cache.long.len());
    assert!(!cache.long.is_empty());
}

#[test]
fn a_thread_whose_long_tier_outgrew_its_share_makes_it_anew_at_its_next_encode() {
    let mut state = 0x1D1D_3C3C_5B5B_7A7Au64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let held = |native: &NativeEncoder| -> usize {
        native
            .piece_cache
            .get()
            .expect("this thread's cache")
            .borrow()
            .long_held_bytes()
    };
    let head: String = (0..20).map(|i| format!("{}\n", letters(80, i))).collect();
    let text = long_lines(long_pieces_past(LONG_PIECE_BYTES_CAPACITY));
    let before = native.encode(Some(model), &head, false).expect("ids");
    native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    let share = native.long_piece_bytes_share();
    let grown = held(&native);
    assert!(grown <= 4 * share, "{grown} for a share of {share}");
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.long_piece_bytes_share();
    assert!(grown > 4 * share, "{grown} for a share of {share}");
    native.encode(Some(model), &word(1), false).expect("ids");
    let kept = held(&native);
    assert!(kept <= 4 * share, "{kept} for a share of {share}");
    assert_eq!(
        native.encode(Some(model), &head, false).expect("ids"),
        before
    );
}

#[test]
fn a_long_tier_made_anew_for_a_smaller_share_keeps_what_the_next_calls_add() {
    let mut state = 0x2E2E_4D4D_6C6C_8B8Bu64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let long = |native: &NativeEncoder| -> (usize, usize, usize) {
        let cache = native
            .piece_cache
            .get()
            .expect("this thread's cache")
            .borrow();
        (
            cache.long.len(),
            cache.long.capacity() * LONG_PIECE_ENTRY_BYTES,
            cache.long_held_bytes(),
        )
    };
    let text: String = (0..64).map(|i| format!("{}\n", letters(80, i))).collect();
    let before = native.encode(Some(model), &text, false).expect("ids");
    let fill = long_lines(long_pieces_past(LONG_PIECE_BYTES_CAPACITY));
    native
        .encode_with(Some(model), &fill, false, false)
        .expect("ids");
    let (_, slots, grown) = long(&native);
    native
        .threads
        .store(4 * LONG_PIECE_BYTES_TOTAL / slots - 1, Ordering::Relaxed);
    let share = native.long_piece_bytes_share();
    assert!(grown > 4 * share, "{grown} for a share of {share}");
    assert!(
        slots <= 4 * share && 4 * share - slots < share / 8,
        "{slots} of slots for a share of {share}"
    );
    assert_eq!(
        native.encode(Some(model), &text, false).expect("ids"),
        before
    );
    let (entries, _, held) = long(&native);
    assert!(held <= share, "{held} for a share of {share}");
    native
        .encode(Some(model), &letters(80, 777_777), false)
        .expect("ids");
    let (added, _, held) = long(&native);
    assert_eq!(added, entries + 1, "{held} for a share of {share}");
    assert_eq!(
        native.encode(Some(model), &text, false).expect("ids"),
        before
    );
    let (after, _, held) = long(&native);
    assert_eq!(after, entries + 1, "{held} for a share of {share}");
}

#[test]
fn text_in_nfc_takes_the_native_path_when_the_quick_check_is_unsure() {
    let mut state = 0x6666_7777_8888_9999u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    for text in [
        "কা",
        "क़ पढ़ें",
        "x\u{301}",
        "\u{11A8}",
        "<|im_start|>user\nครับ ผม ชื่อ นาย คำ ไทย, कृपया यह पढ़ें<|im_end|>\n",
    ] {
        assert_ne!(
            is_nfc_quick(text.chars()),
            IsNormalized::Yes,
            "{text:?}: the quick check should be unsure here"
        );
        let ids = native
            .encode(Some(tokenizer.get_model()), text, false)
            .unwrap_or_else(|fallback| {
                panic!("{text:?} is in NFC and must take the native path, not {fallback:?}")
            });
        assert_eq!(
            ids,
            tokenizer.encode(text, false).expect("encode").get_ids(),
            "{text:?}"
        );
    }
    for text in [
        "Cafe\u{301}",
        "a\u{323}\u{301}",
        "\u{1100}\u{1161}",
        "\u{AC00}\u{11A8}",
        "ก\u{E48}\u{E38}",
    ] {
        assert_eq!(
            native
                .encode(Some(tokenizer.get_model()), text, false)
                .unwrap_or_else(|fallback| panic!("{text:?} declined as {fallback:?}")),
            tokenizer.encode(text, false).expect("encode").get_ids(),
            "{text:?}"
        );
    }
}

fn template(single: &str, tokens: Vec<SpecialToken>) -> TemplateProcessing {
    TemplateProcessing::builder()
        .try_single(single)
        .expect("a single template")
        .special_tokens(tokens)
        .build()
        .expect("a template post-processor")
}

#[test]
fn a_template_post_processor_frames_the_ids_on_request() {
    let mut state = 0x1F2E_3D4C_5B6A_7988u64;
    let shape = &shapes()[0];
    let base = tokenizer_of(shape, &mut state);
    let id = |token: &str| base.token_to_id(token).expect("a special token's id");
    let (start, end, eot) = (id("<|im_start|>"), id("<|im_end|>"), id("<|endoftext|>"));
    let forms: [(&str, PostProcessorWrapper); 3] = [
        (
            "before and after",
            template(
                "<|im_start|> $A <|im_end|>",
                vec![("<|im_start|>", start).into(), ("<|im_end|>", end).into()],
            )
            .into(),
        ),
        (
            "byte-level then template",
            ProcessorSequence::new(vec![
                ByteLevelProcessor::default().trim_offsets(false).into(),
                template("<|endoftext|> $A", vec![("<|endoftext|>", eot).into()]).into(),
            ])
            .into(),
        ),
        (
            "a two-id token",
            template(
                "$A <|turn|>",
                vec![SpecialToken::new(
                    "<|turn|>".to_owned(),
                    vec![end, eot],
                    vec!["<|im_end|>".to_owned(), "<|endoftext|>".to_owned()],
                )
                .expect("two ids")],
            )
            .into(),
        ),
    ];
    let added: Vec<&str> = shape
        .special
        .iter()
        .copied()
        .chain(shape.added.iter().map(|(s, _)| *s))
        .chain(shape.stripped.iter().map(|(s, _, _, _)| *s))
        .collect();
    for (name, post_processor) in forms {
        let mut tokenizer = tokenizer_of(shape, &mut state);
        tokenizer.with_post_processor(Some(post_processor));
        let native = NativeEncoder::from_tokenizer(&tokenizer)
            .unwrap_or_else(|declined| panic!("{name}: {declined}"));
        let model = tokenizer.get_model();
        for round in 0..300 {
            let text = if round == 0 {
                String::new()
            } else {
                random_text(&mut state, 1 + round % 40, &added)
            };
            for add_special_tokens in [false, true] {
                let reference = tokenizer
                    .encode(text.as_str(), add_special_tokens)
                    .expect("encode");
                let ids = native
                    .encode(Some(model), &text, add_special_tokens)
                    .unwrap_or_else(|fallback| panic!("{name}: {text:?} declined as {fallback:?}"));
                assert_eq!(
                    ids,
                    reference.get_ids(),
                    "{name}: {text:?} with special tokens {add_special_tokens}"
                );
            }
        }
        let long = long_text(&mut state, &added, 3 * PARALLEL_MIN_BYTES);
        assert_eq!(
            native
                .encode_with(Some(model), &long, true, true)
                .expect("pooled"),
            tokenizer
                .encode(long.as_str(), true)
                .expect("encode")
                .get_ids(),
            "{name}: pooled"
        );
        assert_eq!(
            native
                .encode_plain(Some(model), "hello", true)
                .expect("plain"),
            native.encode(Some(model), "hello", false).expect("ids"),
            "{name}"
        );
    }
}

#[test]
fn a_template_before_the_byte_level_processor_frames_the_ids_too() {
    let mut state = 0x2A2B_2C2D_2E2F_3031u64;
    let shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "cl100k-ignore-merges")
        .expect("the shape");
    let mut tokenizer = tokenizer_of(&shape, &mut state);
    let id = |token: &str| tokenizer.token_to_id(token).expect("a special token's id");
    let (gmask, sop) = (id("[gMASK]"), id("<sop>"));
    tokenizer.with_post_processor(Some(ProcessorSequence::new(vec![
        template(
            "[gMASK] $A <sop>",
            vec![("[gMASK]", gmask).into(), ("<sop>", sop).into()],
        )
        .into(),
        ByteLevelProcessor::default().trim_offsets(true).into(),
    ])));
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    assert_eq!(
        native.frame,
        Frame {
            before: vec![gmask],
            after: vec![sop],
        }
    );
    for text in ["", "hello world", "x[gMASK]y<sop>"] {
        for add_special_tokens in [false, true] {
            assert_eq!(
                native
                    .encode(Some(tokenizer.get_model()), text, add_special_tokens)
                    .expect("ids"),
                tokenizer
                    .encode(text, add_special_tokens)
                    .expect("encode")
                    .get_ids(),
                "{text:?} with special tokens {add_special_tokens}"
            );
        }
    }
}

#[test]
fn template_shapes_outside_the_frame_are_declined() {
    use serde_json::json;
    let declined = |post_processor: Value| {
        NativeEncoder::frame_from(&post_processor)
            .expect_err("declined")
            .to_string()
    };
    let tokens = json!({
        "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]},
        "<none>": {"id": "<none>", "ids": [], "tokens": []},
    });
    let bos = json!({"SpecialToken": {"id": "<s>", "type_id": 0}});
    let none = json!({"SpecialToken": {"id": "<none>", "type_id": 0}});
    let a = json!({"Sequence": {"id": "A", "type_id": 0}});
    let b = json!({"Sequence": {"id": "B", "type_id": 1}});
    let template = |single: Vec<Value>| {
        json!({
            "type": "TemplateProcessing",
            "single": single,
            "pair": [bos, a, b],
            "special_tokens": tokens,
        })
    };
    assert_eq!(
        declined(template(vec![bos.clone()])),
        "a TemplateProcessing single template without one $A sequence"
    );
    assert_eq!(
        declined(template(vec![a.clone(), a.clone()])),
        "a TemplateProcessing single template without one $A sequence"
    );
    assert_eq!(
        declined(template(vec![a.clone(), b.clone()])),
        "a TemplateProcessing single template with a $B sequence"
    );
    assert_eq!(
        declined(template(vec![
            json!({"SpecialToken": {"id": "<unk>", "type_id": 0}}),
            a.clone(),
        ])),
        "a TemplateProcessing special token \"<unk>\" missing from its map"
    );
    assert_eq!(
        declined(json!({"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0]})),
        "post-processor RobertaProcessing (only ByteLevel, TemplateProcessing or none)"
    );
    // The library hands a sequence's special-token pieces to the next template unmerged; two take
    // its pair template, three hit a `todo!()` in `TemplateProcessing::process_encodings`.
    let two_templates = |first: Vec<Value>, second: Vec<Value>| {
        json!({
            "type": "Sequence",
            "processors": [template(first), template(second)],
        })
    };
    let after_pieces =
        "a post-processor sequence with a template after one with special-token pieces";
    assert_eq!(
        declined(two_templates(
            vec![bos.clone(), a.clone()],
            vec![a.clone(), bos.clone()]
        )),
        after_pieces
    );
    assert_eq!(
        declined(two_templates(vec![bos.clone(), a.clone()], vec![a.clone()])),
        after_pieces
    );
    assert_eq!(
        declined(two_templates(vec![a.clone(), none], vec![a.clone()])),
        after_pieces
    );
    assert_eq!(
        NativeEncoder::frame_from(&two_templates(
            vec![a.clone()],
            vec![a.clone(), bos.clone()]
        ))
        .expect("frame"),
        Frame {
            before: vec![],
            after: vec![1],
        }
    );
    assert_eq!(
        declined(json!({
            "type": "Sequence",
            "processors": [{"type": "Sequence", "processors": [template(vec![a.clone()])]}],
        })),
        "a post-processor sequence inside a sequence"
    );
    assert_eq!(
        declined(json!({
            "type": "Sequence",
            "processors": [{"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0]}],
        })),
        "post-processor RobertaProcessing in a sequence (only ByteLevel or TemplateProcessing)"
    );
    assert_eq!(
        NativeEncoder::frame_from(&template(vec![bos.clone(), a.clone()])).expect("frame"),
        Frame {
            before: vec![1],
            after: vec![],
        }
    );
    assert_eq!(
        NativeEncoder::frame_from(&json!({
            "type": "Sequence",
            "processors": [
                {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
                template(vec![a.clone(), bos.clone()]),
            ],
        }))
        .expect("frame"),
        Frame {
            before: vec![],
            after: vec![1],
        }
    );
}

#[test]
fn the_ideograph_run_is_exact_at_its_utf8_edges() {
    assert_eq!(ideograph_run("\u{4000}".as_bytes()), 3);
    assert_eq!(ideograph_run("\u{9FFF}".as_bytes()), 3);
    assert_eq!(ideograph_run("\u{3FFF}".as_bytes()), 0);
    assert_eq!(ideograph_run("\u{A000}".as_bytes()), 0);
    assert_eq!(ideograph_run("か".as_bytes()), 0);
    assert_eq!(ideograph_run("\u{AC00}".as_bytes()), 0);
    assert_eq!(ideograph_run("漢字か漢".as_bytes()), 6);
    assert_eq!(ideograph_run("漢字abc".as_bytes()), 6);
    assert_eq!(ideograph_run(&"漢".as_bytes()[1..]), 0);
    assert_eq!(checked_run("か漢".as_bytes()), 3);
    assert_eq!(checked_run("かな abc".as_bytes()), 6);
    assert_eq!(checked_run("\u{301}\u{3099}漢".as_bytes()), 5);
    assert_eq!(checked_run("漢".as_bytes()), 0);
    let text = "ab漢字e\u{301}か\u{3099}漢 x";
    let got: Vec<(usize, &str, bool)> = stretches(text).collect();
    assert_eq!(
        got,
        [
            (0, "ab", true),
            (2, "漢字", true),
            (8, "e\u{301}か\u{3099}", false),
            (17, "漢", true),
            (20, " x", true),
        ]
    );
}

#[test]
fn the_ideograph_range_is_settled_by_the_crates_own_tables() {
    use unicode_normalization_alignments::char::{
        canonical_combining_class, compose, decompose_canonical, decompose_compatible,
    };
    let quick = |ch: char| is_nfc_quick(std::iter::once(ch));
    let seconds: Vec<char> = (0..=0x10FFFFu32)
        .filter_map(char::from_u32)
        .filter(|&ch| quick(ch) == IsNormalized::Maybe)
        .collect();
    assert!(seconds.contains(&'\u{301}'));
    assert!(seconds.contains(&'\u{3099}'));
    assert!(seconds.contains(&'\u{11A8}'));
    assert_eq!(compose('e', '\u{301}'), Some('\u{E9}'));
    assert_eq!(compose('か', '\u{3099}'), Some('が'));
    assert_eq!(compose('\u{AC00}', '\u{11A8}'), Some('\u{AC01}'));
    let (mut walked, mut compositions) = (0usize, 0usize);
    for ch in '\u{4000}'..='\u{9FFF}' {
        walked += 1;
        assert_eq!(canonical_combining_class(ch), 0, "{ch:?}");
        let mut parts = Vec::new();
        decompose_canonical(ch, |part| parts.push(part));
        assert_eq!(parts, [ch], "{ch:?}");
        decompose_compatible(ch, |part| assert_eq!(part, ch, "{ch:?} (compatibility)"));
        assert_eq!(quick(ch), IsNormalized::Yes, "{ch:?}");
        compositions += seconds
            .iter()
            .filter(|&&second| compose(ch, second).is_some())
            .count();
    }
    assert_eq!(walked, 0x6000);
    assert_eq!(seconds.len(), 110);
    assert_eq!(compositions, 0);
}

#[test]
fn an_ascii_free_line_splits_into_its_pieces_in_one_pass() {
    let line = "漢字中文测试，漢字中文测试。".repeat(512);
    let got: Vec<(usize, &str, bool)> = stretches(&line).collect();
    assert_eq!(got.len(), 2048);
    let mut at = 0;
    for (start, stretch, settled) in &got {
        assert_eq!(*start, at);
        at += stretch.len();
        if *settled {
            assert_eq!(*stretch, "漢字中文测试");
        } else {
            assert!(*stretch == "，" || *stretch == "。", "{stretch:?}");
        }
    }
    assert_eq!(at, line.len());
    assert!(is_normalized(&line, Normalizer::Nfc));
    assert!(matches!(
        normalize(&line, Normalizer::Nfc, None),
        Cow::Borrowed(_)
    ));
    assert!(!is_normalized(&line, Normalizer::Nfkc));
    assert_eq!(
        normalize(&line, Normalizer::Nfkc, None).as_ref(),
        line.replace('，', ",")
    );
    assert_eq!(checked_run("，漢".as_bytes()), 3);
    assert_eq!(checked_run("，。、漢字".as_bytes()), 9);
    assert_eq!(checked_run("，。x".as_bytes()), 6);
    assert_eq!(checked_run("，。".as_bytes()), 6);
    assert_eq!(checked_run("x".as_bytes()), 0);
}

fn tiktoken_ranks(state: &mut u64, merges: usize, bytes_last: bool) -> FxHashMap<Vec<u8>, u32> {
    tiktoken_ranks_of(&random_text(state, 6000, &[]), merges, bytes_last)
}

fn tiktoken_ranks_of(corpus: &str, merges: usize, bytes_last: bool) -> FxHashMap<Vec<u8>, u32> {
    let mut symbols: Vec<Vec<u8>> = corpus.bytes().map(|b| vec![b]).collect();
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    let mut seen: std::collections::HashSet<Vec<u8>> = std::collections::HashSet::new();
    while tokens.len() < merges {
        let mut counts: FxHashMap<(Vec<u8>, Vec<u8>), usize> = FxHashMap::default();
        for pair in symbols.windows(2) {
            if pair[0] == b" " || pair[1] == b" " || pair[0] == b"\n" || pair[1] == b"\n" {
                continue;
            }
            *counts
                .entry((pair[0].clone(), pair[1].clone()))
                .or_default() += 1;
        }
        let Some(((a, b), _)) = counts
            .into_iter()
            .max_by_key(|((a, b), n)| (*n, std::cmp::Reverse((a.clone(), b.clone()))))
        else {
            break;
        };
        let token = [a.as_slice(), b.as_slice()].concat();
        if seen.insert(token.clone()) {
            tokens.push(token.clone());
        }
        let mut merged = Vec::with_capacity(symbols.len());
        let mut i = 0;
        while i < symbols.len() {
            if i + 1 < symbols.len() && symbols[i] == a && symbols[i + 1] == b {
                merged.push(token.clone());
                i += 2;
            } else {
                merged.push(symbols[i].clone());
                i += 1;
            }
        }
        symbols = merged;
    }
    let mut ranks = FxHashMap::default();
    let (byte_base, token_base) = if bytes_last {
        (tokens.len() as u32, 0)
    } else {
        (0, 256)
    };
    for byte in 0..=255u8 {
        ranks.insert(vec![byte], byte_base + u32::from(byte));
    }
    for (i, token) in tokens.into_iter().enumerate() {
        ranks.insert(token, token_base + i as u32);
    }
    ranks
}

#[test]
fn a_tiktoken_vocabulary_encodes_on_the_direct_path_as_its_own_encoder_does() {
    const SPECIALS: [&str; 4] = ["[BOS]", "[EOS]", "<|open|>", "<|reserved_token_1|>"];
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    for (pattern, bytes_last) in [
        (KIMI_K2_PATTERN, false),
        (KIMI_K2_PATTERN, true),
        (CL100K, false),
    ] {
        let ranks = tiktoken_ranks(&mut state, 600, bytes_last);
        let next = ranks.len() as u32 + 7;
        let specials: Vec<(String, u32)> = SPECIALS
            .iter()
            .enumerate()
            .map(|(i, special)| ((*special).to_owned(), next + i as u32))
            .collect();
        let native =
            NativeEncoder::from_ranks(&ranks, pattern, &specials).expect("the direct path");
        assert!(native.chain.is_none());
        assert_eq!(native.stages.len(), 1);
        let own = CoreBPE::new(ranks.clone(), specials.iter().cloned().collect(), pattern)
            .expect("the file's encoder");
        for round in 0..1500 {
            let text = random_text(&mut state, 1 + round % 48, &SPECIALS);
            assert_eq!(
                native.encode(None, &text, false),
                Ok(own.encode_with_special_tokens(&text)),
                "bytes last {bytes_last}: {text:?}"
            );
            assert_eq!(
                native.encode_plain(None, &text, true),
                Ok(own.encode_ordinary(&text)),
                "bytes last {bytes_last}, plain: {text:?}"
            );
        }
        let long = long_text(&mut state, &SPECIALS, 3 * PARALLEL_MIN_BYTES);
        assert_eq!(
            native.encode(None, &long, false),
            Ok(own.encode_with_special_tokens(&long))
        );
        assert_eq!(
            native.encode_plain(None, &long, true),
            Ok(own.encode_ordinary(&long))
        );
    }
}

#[test]
fn the_kimi_template_encodes_shaped_text_as_the_files_own_encoder_does() {
    const SPECIALS: [&str; 4] = ["[BOS]", "[EOS]", "<|im_end|>", "<|reserved_token_1|>"];
    const PARTS: &[&str] = &[
        "中", "中文", "汉字", "漢字", "㐀", "豈", "𠀀", "々", "〻", "〇", "〡", "⺀", "⿕", "あ",
        "ア", "ー", "。", "、", "a", "word", "Word", "WORD", "wORD", "iPhone", "McDonald", "HTTPd",
        "é", "É", "ß", "ſ", "ǅx", "ʰa", "я", "Я", "ก", "ा", "\u{301}", "1", "22", "333", "4444",
        "٣", "²", " ", "  ", "\t", "\n", "\n\n", "\r\n", "\u{A0}", "\u{3000}", ".", ",", "!", "?",
        "-", "(", ")", "\"", "/", "...", "，", "😀", "\u{200D}", "\u{FFFD}", "'", "'s", "'S", "'t",
        "'re", "'RE", "'ve", "'m", "'ll", "'LL", "'d", "'x", "’s", "中A", "A中", "a中b", "中1",
        "1〇", "〇1", "!⺀", "⺀!", "⺀a", " 中", "中 ", "中's", "中\n",
    ];
    let shaped = |state: &mut u64, parts: usize, specials: &[&str]| -> String {
        let mut text = String::new();
        for _ in 0..parts {
            let roll = pseudo_random(state);
            if !specials.is_empty() && roll.is_multiple_of(13) {
                let special = specials[(roll / 13) as usize % specials.len()];
                let cut = if roll.is_multiple_of(3) {
                    special.len() / 2
                } else {
                    special.len()
                };
                text.push_str(&special[..cut]);
            } else {
                text.push_str(PARTS[(roll % PARTS.len() as u64) as usize]);
            }
        }
        text
    };
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let ranks = tiktoken_ranks_of(&shaped(&mut state, 2500, &[]), 600, false);
    let next = ranks.len() as u32 + 7;
    let specials: Vec<(String, u32)> = SPECIALS
        .iter()
        .enumerate()
        .map(|(i, special)| ((*special).to_owned(), next + i as u32))
        .collect();
    let native =
        NativeEncoder::from_ranks(&ranks, KIMI_K2_PATTERN, &specials).expect("the direct path");
    assert!(native.stages[0].pattern.has_scanner());
    let own = CoreBPE::new(
        ranks.clone(),
        specials.iter().cloned().collect(),
        KIMI_K2_PATTERN,
    )
    .expect("the file's encoder");
    let same = |text: &str| {
        if text.is_empty() {
            return;
        }
        assert_eq!(
            native.encode(None, text, false),
            Ok(own.encode_with_special_tokens(text)),
            "{text:?}"
        );
        assert_eq!(
            native.encode_plain(None, text, true),
            Ok(own.encode_ordinary(text)),
            "plain: {text:?}"
        );
    };
    for round in 0..2000 {
        let text = shaped(&mut state, 1 + round % 40, &SPECIALS);
        same(&text);
        if round % 16 == 0 {
            for (cut, _) in text.char_indices() {
                same(&text[..cut]);
                same(&text[cut..]);
            }
        }
    }
    let mut long = String::new();
    while long.len() < 3 * PARALLEL_MIN_BYTES {
        long.push_str(&shaped(&mut state, 24, &SPECIALS));
        long.push(' ');
    }
    same(&long);
}

const BYTE_FALLBACK_CHARS: &[char] = &['😀', '👍', '\u{1F3FD}', 'Ω', 'ǅ', '\u{0}', '\u{7F}'];

const SENTENCEPIECE_ADDED: &[(&str, bool)] = &[("<think>", false), ("[note]", true)];

fn sentencepiece_model(state: &mut u64) -> BPE {
    sentencepiece_model_with(state, true)
}

fn sentencepiece_model_with(state: &mut u64, tab_byte_token: bool) -> BPE {
    let mut vocab = Vocab::default();
    let add = |vocab: &mut Vocab, token: String| {
        if !vocab.contains_key(&token) {
            let id = vocab.len() as u32;
            vocab.insert(token, id);
        }
    };
    for token in ["<unk>", "<s>", "</s>"] {
        add(&mut vocab, token.to_owned());
    }
    for byte in (0..=255u8).filter(|&byte| tab_byte_token || byte != b'\t') {
        add(&mut vocab, format!("<0x{byte:02X}>"));
    }
    add(&mut vocab, WORD_MARKER.to_string());
    for &c in POOL {
        if c != ' ' && !BYTE_FALLBACK_CHARS.contains(&c) {
            add(&mut vocab, c.to_string());
        }
    }
    let corpus = random_text(state, 4000, &[]).replace(' ', "\u{2581}");
    let chars: Vec<char> = corpus.chars().collect();
    let mut merges = Merges::new();
    let mut seen = std::collections::HashSet::new();
    for pair in chars.windows(2) {
        let (a, b) = (pair[0].to_string(), pair[1].to_string());
        if !vocab.contains_key(&a)
            || !vocab.contains_key(&b)
            || !seen.insert((a.clone(), b.clone()))
        {
            continue;
        }
        let merged = format!("{a}{b}");
        if vocab.contains_key(&merged) {
            continue;
        }
        add(&mut vocab, merged);
        merges.push((a, b));
        if merges.len() >= 600 {
            break;
        }
    }
    for (a, b) in [
        ("\u{2581}t", "h"),
        ("\u{2581}th", "e"),
        ("t", "he"),
        ("\u{2581}", "the"),
        ("\u{2581}the", "\u{2581}"),
        ("e", "d"),
    ] {
        if vocab.contains_key(a) && vocab.contains_key(b) {
            let merged = format!("{a}{b}");
            if !vocab.contains_key(&merged) {
                add(&mut vocab, merged);
                merges.push((a.to_owned(), b.to_owned()));
            }
        }
    }
    BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true)
        .unk_token("<unk>".to_owned())
        .fuse_unk(true)
        .build()
        .expect("a byte-fallback BPE")
}

struct SentencepieceShape {
    name: &'static str,
    replace: bool,
    sequence: bool,
    split: bool,
    metaspace: Option<PrependScheme>,
    prepend: bool,
    bos: bool,
    tab_byte_token: bool,
}

fn sentencepiece_shapes() -> Vec<SentencepieceShape> {
    vec![
        SentencepieceShape {
            name: "replace-split",
            replace: true,
            sequence: false,
            split: true,
            metaspace: None,
            prepend: false,
            bos: true,
            tab_byte_token: true,
        },
        SentencepieceShape {
            name: "replace",
            replace: true,
            sequence: false,
            split: false,
            metaspace: None,
            prepend: false,
            bos: false,
            tab_byte_token: true,
        },
        SentencepieceShape {
            name: "metaspace-first",
            replace: false,
            sequence: false,
            split: false,
            metaspace: Some(PrependScheme::First),
            prepend: false,
            bos: true,
            tab_byte_token: true,
        },
        SentencepieceShape {
            name: "metaspace-always",
            replace: false,
            sequence: false,
            split: false,
            metaspace: Some(PrependScheme::Always),
            prepend: false,
            bos: false,
            tab_byte_token: true,
        },
        SentencepieceShape {
            name: "metaspace-never",
            replace: false,
            sequence: false,
            split: false,
            metaspace: Some(PrependScheme::Never),
            prepend: false,
            bos: false,
            tab_byte_token: true,
        },
        SentencepieceShape {
            name: "replace-in-sequence",
            replace: true,
            sequence: true,
            split: false,
            metaspace: None,
            prepend: false,
            bos: true,
            tab_byte_token: true,
        },
        SentencepieceShape {
            name: "prepend-replace",
            replace: true,
            sequence: true,
            split: false,
            metaspace: None,
            prepend: true,
            bos: true,
            tab_byte_token: true,
        },
        SentencepieceShape {
            name: "replace-without-the-tab-byte-token",
            replace: true,
            sequence: false,
            split: false,
            metaspace: None,
            prepend: false,
            bos: false,
            tab_byte_token: false,
        },
    ]
}

fn sentencepiece_tokenizer(shape: &SentencepieceShape, state: &mut u64) -> HfTokenizer {
    let mut tokenizer = HfTokenizer::new(sentencepiece_model_with(state, shape.tab_byte_token));
    if shape.replace {
        let replace = Replace::new(" ", "\u{2581}").expect("a Replace normalizer");
        let normalizer: NormalizerWrapper = if shape.prepend {
            NormalizerSequence::new(vec![
                Prepend::new("\u{2581}".to_owned()).into(),
                replace.into(),
            ])
            .into()
        } else if shape.sequence {
            NormalizerSequence::new(vec![replace.into()]).into()
        } else {
            replace.into()
        };
        tokenizer
            .with_normalizer(Some(normalizer))
            .expect("normalizer");
    }
    if shape.split {
        tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Split(
            Split::new(
                SplitPattern::String(" ".to_owned()),
                SplitDelimiterBehavior::MergedWithPrevious,
                false,
            )
            .expect("split"),
        )));
    }
    if let Some(scheme) = shape.metaspace {
        tokenizer.with_pre_tokenizer(Some(Metaspace::new('\u{2581}', scheme, false)));
    }
    let mut decoder: Vec<DecoderWrapper> = vec![
        Replace::new("\u{2581}", " ")
            .expect("a Replace decoder")
            .into(),
        ByteFallback::new().into(),
        Fuse::new().into(),
    ];
    if shape.prepend
        || shape
            .metaspace
            .is_some_and(|scheme| scheme != PrependScheme::Never)
    {
        decoder.push(Strip::new(' ', 1, 0).into());
    }
    tokenizer.with_decoder(Some(DecoderSequence::new(decoder)));
    if shape.bos {
        let bos = tokenizer.get_model().token_to_id("<s>").expect("<s>");
        tokenizer.with_post_processor(Some(template("<s> $A", vec![("<s>", bos).into()])));
    }
    tokenizer
        .add_special_tokens([
            AddedToken::from("<s>", true),
            AddedToken::from("</s>", true),
            AddedToken::from("<|strip|>", true)
                .lstrip(true)
                .rstrip(true),
        ])
        .expect("special tokens");
    tokenizer
        .add_tokens(
            SENTENCEPIECE_ADDED
                .iter()
                .filter(|(_, normalized)| !(shape.prepend && *normalized))
                .map(|(s, normalized)| AddedToken::from(*s, false).normalized(*normalized)),
        )
        .expect("added tokens");
    tokenizer
}

fn sentencepiece_added() -> Vec<&'static str> {
    ["<s>", "</s>", "<|strip|>"]
        .into_iter()
        .chain(SENTENCEPIECE_ADDED.iter().map(|(s, _)| *s))
        .collect()
}

fn plain_tokenizer(tokenizer: &HfTokenizer, at_start: bool) -> HfTokenizer {
    let mut plain = tokenizer.clone();
    plain.with_added_vocabulary(AddedVocabulary::new());
    if let Some(PreTokenizerWrapper::Metaspace(metaspace)) = tokenizer.get_pre_tokenizer() {
        if !at_start && metaspace.get_prepend_scheme() == PrependScheme::First {
            plain.with_pre_tokenizer(Some(Metaspace::new(
                metaspace.get_replacement(),
                PrependScheme::Never,
                metaspace.get_split(),
            )));
        }
    }
    plain
}

#[test]
fn every_sentencepiece_shape_gets_a_native_path() {
    let mut state = 0x5EED_5EED_5EED_5EEDu64;
    for shape in sentencepiece_shapes() {
        let tokenizer = sentencepiece_tokenizer(&shape, &mut state);
        let native = NativeEncoder::from_tokenizer(&tokenizer);
        assert!(
            native.is_ok(),
            "{}: {:?}",
            shape.name,
            native.as_ref().err()
        );
        let native = native.expect("native");
        assert!(native.chars.is_some(), "{}", shape.name);
        assert!(
            native.stages.is_empty() && native.merges.is_none(),
            "{}",
            shape.name
        );
    }
}

#[test]
fn a_byte_level_vocabulary_with_the_byte_fallback_flag_keeps_its_path() {
    let mut state = 0xB17E_1E7E_1F1A_6000u64;
    for shape in shapes() {
        let mut tokenizer = tokenizer_of(&shape, &mut state);
        let mut model = model(&mut state, shape.ignore_merges);
        model.byte_fallback = true;
        tokenizer.with_model(model);
        let native = NativeEncoder::from_tokenizer(&tokenizer)
            .unwrap_or_else(|declined| panic!("{}: {declined}", shape.name));
        assert!(
            native.chars.is_none() && !native.stages.is_empty(),
            "{}",
            shape.name
        );
    }
}

#[test]
fn ids_match_tokenizers_on_random_text_for_every_sentencepiece_shape() {
    let mut state = 0x0DD5_EED1_2345_6789u64;
    let added = sentencepiece_added();
    for shape in sentencepiece_shapes() {
        let tokenizer = sentencepiece_tokenizer(&shape, &mut state);
        let native = seeded(&tokenizer);
        let model = tokenizer.get_model();
        for round in 0..300 {
            let mut text = random_text(&mut state, 1 + round % 90, &added);
            match round % 5 {
                1 => text.insert(0, ' '),
                2 => text.insert(0, '\u{2581}'),
                3 => text.insert_str(0, "<s>"),
                _ => {}
            }
            for special in [false, true] {
                let expected = tokenizer
                    .encode(text.as_str(), special)
                    .expect("tokenizers encodes")
                    .get_ids()
                    .to_vec();
                assert_eq!(
                    native.encode(Some(model), &text, special),
                    Ok(expected.clone()),
                    "{}: {text:?} (special {special})",
                    shape.name
                );
                assert_eq!(
                    native.encode(Some(model), &text, special),
                    Ok(expected),
                    "{}: {text:?} again",
                    shape.name
                );
            }
        }
    }
}

#[test]
fn a_sentencepiece_miss_waits_only_on_a_far_seed() {
    let mut state = 0x5EA7_ED0F_A125_EED5u64;
    let tokenizer = sentencepiece_tokenizer(&sentencepiece_shapes()[0], &mut state);
    let model = tokenizer.get_model();
    let mut far = seeded(&tokenizer);
    assert!(far.seed.slots() <= NEAR_SEED_SLOTS);
    // A test vocabulary's seed is near: an empty table of far size stands in.
    far.seed = ShortPieceTable::for_entries(NEAR_SEED_SLOTS);
    let mut cache = far.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    let key = ShortPieceKey::of(b" zq").expect("a short piece");
    let vacancy = cache.packed.lookup(key, &mut ids).expect("a miss");
    assert!(
        far.seeded_raw(vacancy, &mut ids, &mut cache),
        "far: it waits"
    );
    assert_eq!(ids, [7, 0]);
    assert_eq!(cache.waiting.len(), 1);
    far.answer_waiting(&mut ids, &mut cache);
    let mut expected = vec![7];
    expected.extend(
        model
            .tokenize(&format!("{WORD_MARKER}zq"))
            .expect("the model tokenizes")
            .iter()
            .map(|token| token.id),
    );
    assert_eq!(ids, expected, "the character-symbol merge answers");

    let near = seeded(&tokenizer);
    let mut cache = near.thread_piece_cache().borrow_mut();
    let mut ids = vec![7];
    cache.last_miss = 0;
    let vacancy = cache.packed.lookup(key, &mut ids).expect("a miss");
    assert!(
        !near.seeded_raw(vacancy, &mut ids, &mut cache),
        "near: it answers in place"
    );
    assert_eq!(ids, [7]);
    assert!(cache.waiting.is_empty());
}

#[test]
fn fixed_texts_match_tokenizers_for_every_sentencepiece_shape() {
    let mut state = 0xF1DE_D5EE_D000_0001u64;
    for shape in sentencepiece_shapes() {
        let tokenizer = sentencepiece_tokenizer(&shape, &mut state);
        let native = seeded(&tokenizer);
        let model = tokenizer.get_model();
        for text in [
            "",
            " ",
            "  ",
            "\u{2581}",
            "the",
            " the",
            "the the  the",
            "<s>the</s> the<think> the [note]the",
            "the\u{2581}the",
            "ed\n\nthe\tthe\r\n",
            "中文 字 😀 the Ω",
            "e\u{301}d \u{E31}\u{E48}",
            "123 ٣ ² the",
            "a\u{0}b\u{7F}c",
            "the\u{2581}",
            "\u{2581}\u{2581}the",
            &"1".repeat(257),
        ] {
            for special in [false, true] {
                let expected = tokenizer
                    .encode(text, special)
                    .expect("tokenizers encodes")
                    .get_ids()
                    .to_vec();
                assert_eq!(
                    native.encode(Some(model), text, special),
                    Ok(expected),
                    "{}: {text:?} (special {special})",
                    shape.name
                );
            }
        }
    }
}

#[test]
fn plain_segments_match_tokenizers_without_its_added_vocabulary_for_every_sentencepiece_shape() {
    let mut state = 0x7A1E_5EED_0000_0001u64;
    let added = sentencepiece_added();
    for shape in sentencepiece_shapes() {
        let tokenizer = sentencepiece_tokenizer(&shape, &mut state);
        let native = seeded(&tokenizer);
        let model = tokenizer.get_model();
        for at_start in [true, false] {
            let plain = plain_tokenizer(&tokenizer, at_start);
            assert_eq!(
                native.encode_plain(Some(model), "", at_start),
                Ok(Vec::new()),
                "{}: empty (at_start {at_start})",
                shape.name
            );
            let mut cases = Vec::with_capacity(121);
            cases.push((String::new(), Vec::new()));
            for round in 0..120 {
                let mut text = random_text(&mut state, 1 + round % 60, &added);
                if round % 3 == 1 {
                    text.insert(0, ' ');
                }
                let expected = plain
                    .encode(text.as_str(), false)
                    .expect("tokenizers encodes")
                    .get_ids()
                    .to_vec();
                assert_eq!(
                    native.encode_plain(Some(model), &text, at_start),
                    Ok(expected.clone()),
                    "{}: {text:?} (at_start {at_start})",
                    shape.name
                );
                cases.push((text, expected));
            }
            {
                let mut ids = vec![7];
                let mut session = native.open_piece_session(1 << 12);
                for (text, expected) in &cases {
                    let from = ids.len();
                    session
                        .encode_into(Some(model), text, false, at_start, &mut ids)
                        .expect("session ids");
                    assert_eq!(
                        &ids[from..],
                        expected.as_slice(),
                        "session {}: {text:?} (at_start {at_start})",
                        shape.name
                    );
                }
            }
        }
    }
}

#[test]
fn a_long_sentencepiece_text_encodes_the_same_on_the_pool_as_in_one_piece() {
    let mut state = 0x1017_5EED_C0FF_EE00u64;
    let added = sentencepiece_added();
    for shape in sentencepiece_shapes() {
        let tokenizer = sentencepiece_tokenizer(&shape, &mut state);
        let native = seeded(&tokenizer);
        let model = tokenizer.get_model();
        for special in [false, true] {
            let text = long_text(&mut state, &added, 3 * PARALLEL_MIN_BYTES);
            let units = native.units(&text, true, true).as_slice().len();
            assert!(units >= 4, "{}: {units} units", shape.name);
            let reference = tokenizer
                .encode(text.as_str(), special)
                .expect("tokenizers encodes")
                .get_ids()
                .to_vec();
            assert_eq!(
                native.encode_with(Some(model), &text, false, special),
                Ok(reference.clone()),
                "{}: in one piece",
                shape.name
            );
            assert_eq!(
                native.encode_with(Some(model), &text, true, special),
                Ok(reference),
                "{}: on the pool",
                shape.name
            );
        }
    }
}

#[test]
fn the_sentencepiece_pieces_end_at_every_cut_under_each_alignment_to_a_block() {
    let mut state = 0x0B10_C5EA_4064_5EEDu64;
    let model = ModelWrapper::BPE(sentencepiece_model(&mut state));
    let chars = CharSymbols::from_model(&model, Marker::Never, None).expect("the path takes it");
    let text = random_text(&mut state, 200, &[]);
    let mut cuts_between_blocks = 0;
    for from in 0..64 {
        let text = &text.as_bytes()[from..];
        let mut pieces = Vec::new();
        chars.pieces(text, |start, end| pieces.push((start, end)));
        let mut cut = Vec::new();
        let mut start = 0;
        for end in (1..=text.len()).filter(|&p| p == text.len() || chars.cuts_at(text, p)) {
            cut.push((start, end));
            start = end;
        }
        assert_eq!(pieces, cut, "from byte {from}");
        cuts_between_blocks += usize::from(chars.cuts_at(text, 65));
    }
    assert!(cuts_between_blocks > 0);
}

fn assert_the_raw_merge_is_the_models(model: &ModelWrapper, chars: &CharSymbols, piece: &str) {
    let formed = piece.replace(' ', &WORD_MARKER.to_string());
    let expected: Vec<u32> = if formed.is_empty() {
        Vec::new()
    } else {
        let tokens = model.tokenize(&formed).expect("the model tokenizes it");
        tokens.iter().map(|token| token.id).collect()
    };
    let (mut symbols, mut raw_ids, mut formed_ids) = (Vec::new(), Vec::new(), Vec::new());
    chars.merge_raw(piece, &mut symbols, &mut raw_ids);
    chars.merge(&formed, &mut symbols, &mut formed_ids);
    assert_eq!(raw_ids, expected, "raw {piece:?}");
    assert_eq!(formed_ids, expected, "formed {formed:?}");
}

#[test]
fn a_raw_piece_merges_to_the_ids_of_its_text_in_the_vocabularys_form() {
    let mut state = 0x5EED_0FA5_FACE_0001u64;
    let model = ModelWrapper::BPE(sentencepiece_model(&mut state));
    let chars = CharSymbols::from_model(&model, Marker::Never, None).expect("the path takes it");
    for piece in [
        " the cat",
        "x",
        "",
        "  ",
        "\u{2581}y z",
        "a\tb c",
        " \n ",
        "a\u{2009}b c",
        "\u{1680}a b",
        "a\u{2028} b",
        "a\u{a0}b",
    ] {
        assert_the_raw_merge_is_the_models(&model, &chars, piece);
    }
    let (mut spaces, mut tabs, mut newlines, mut fallbacks) = (0, 0, 0, 0);
    for len in 1..400 {
        let mut piece = random_text(&mut state, len % 40 + 1, &[]);
        if len % 3 == 0 {
            piece.insert(0, WORD_MARKER);
        }
        spaces += piece.matches(' ').count();
        tabs += piece.matches('\t').count();
        newlines += piece.matches('\n').count();
        fallbacks += piece
            .chars()
            .filter(|&c| c != ' ' && model.token_to_id(&c.to_string()).is_none())
            .count();
        assert_the_raw_merge_is_the_models(&model, &chars, &piece);
    }
    assert!(
        spaces > 0 && tabs > 0 && newlines > 0 && fallbacks > 0,
        "{spaces} spaces, {tabs} tabs, {newlines} newlines, {fallbacks} fallbacks"
    );
}

#[test]
fn a_raw_piece_merges_as_the_model_does_over_hostile_vocabularies() {
    let hostile = |marker: bool, spaced: bool, stride: u32, aliases: bool| {
        let mut vocab = Vocab::default();
        let mut merges = Merges::new();
        let mut next = 0;
        let mut add = |vocab: &mut Vocab, token: &str| {
            vocab.insert(token.to_owned(), next * stride);
            next += 1;
        };
        add(&mut vocab, "<unk>");
        for byte in 0..=255u8 {
            add(&mut vocab, &format!("<0x{byte:02X}>"));
        }
        for token in ["a", "b", "c", "\u{e9}"] {
            add(&mut vocab, token);
        }
        let mut pairs = vec![("a", "b"), ("ab", "c")];
        if marker {
            add(&mut vocab, "\u{2581}");
            pairs.extend([("\u{2581}", "ab"), ("\u{2581}ab", "c"), ("c", "\u{2581}")]);
        }
        if spaced {
            add(&mut vocab, " ");
            pairs.extend([("a", " "), ("a ", "b")]);
        }
        for (left, right) in pairs {
            let product = format!("{left}{right}");
            add(&mut vocab, &product);
            merges.push((left.to_owned(), right.to_owned()));
        }
        if stride > 1 {
            vocab.insert("abc".to_owned(), 1_000_000);
        }
        if aliases {
            vocab.insert("q".to_owned(), vocab["\u{e9}"]);
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .byte_fallback(true)
            .unk_token("<unk>".to_owned())
            .fuse_unk(true)
            .build()
            .expect("a byte-fallback BPE");
        ModelWrapper::BPE(bpe)
    };
    let alphabet = [
        'a',
        'b',
        'c',
        'd',
        'q',
        ' ',
        WORD_MARKER,
        '\u{e9}',
        '\t',
        '\u{4e2d}',
    ];
    let mut state = 0x5EED_0FA5_FACE_0002u64;
    let pieces: Vec<String> = (0..300)
        .map(|len| {
            (0..len % 24)
                .map(|_| alphabet[(pseudo_random(&mut state) % alphabet.len() as u64) as usize])
                .collect()
        })
        .collect();
    for (marker, spaced, stride, aliases) in [
        (false, false, 1, false),
        (true, true, 1, false),
        (true, false, 3, false),
        (true, true, 1, true),
    ] {
        let model = hostile(marker, spaced, stride, aliases);
        let chars =
            CharSymbols::from_model(&model, Marker::Never, None).expect("the path takes it");
        for piece in &pieces {
            assert_the_raw_merge_is_the_models(&model, &chars, piece);
        }
    }
}

#[test]
fn a_tiktoken_vocabulary_outside_the_path_declines() {
    let mut state = 0x1234_5678_9ABC_DEF1u64;
    let ranks = tiktoken_ranks(&mut state, 50, false);
    let declined = |ranks: &FxHashMap<Vec<u8>, u32>, pattern: &str, specials: &[(String, u32)]| {
        NativeEncoder::from_ranks(ranks, pattern, specials)
            .expect_err("declined")
            .to_string()
    };
    assert_eq!(
        declined(&ranks, r"\w+|\s+", &[]),
        r"a split pattern outside the supported regex subset: \w+|\s+"
    );
    // The end anchor parses, but the file's own encoder reads it as the end
    // of the text only, where the subset reads it before a newline too.
    assert_eq!(
        declined(&ranks, r"[a-z]+|\s+$|\s", &[]),
        r"a split pattern with the end anchor, which the file's own encoder reads as the end of the text only: [a-z]+|\s+$|\s"
    );
    assert!(NativeEncoder::from_ranks(&ranks, r"[a-z]+|\s", &[]).is_ok());
    // The word boundary in the digit-grouping lookahead reads the Hugging Face engine's word class,
    // not the one the file's own encoder reads.
    assert_eq!(
        declined(&ranks, r"\d{1,3}(?=(?:\d{3})*\b)|[a-z]+|\s", &[]),
        r"a split pattern with the digit-grouping lookahead, whose word boundary the file's own encoder reads with another word class: \d{1,3}(?=(?:\d{3})*\b)|[a-z]+|\s"
    );
    assert_eq!(
        declined(&ranks, r"\A[a-z]+|\G\d{3}|\s", &[]),
        r"a split pattern anchored to its text (\A, \z or \G): \A[a-z]+|\G\d{3}|\s"
    );
    assert_eq!(
        declined(&ranks, r"\d(?=\d{3}+\z)|[a-z]+|\s", &[]),
        r"a split pattern anchored to its text (\A, \z or \G): \d(?=\d{3}+\z)|[a-z]+|\s"
    );
    // A `+` after a bare interval is a repeat to the tokenizers engine but a possessive mark to the
    // file's own encoder.
    assert_eq!(
        declined(&ranks, r"\p{N}(?=\p{N}{3}+(?!\p{N}))|[a-z]+|\s", &[]),
        r"a split pattern with a `+` after a bare interval, which the file's own encoder reads as a possessive mark: \p{N}(?=\p{N}{3}+(?!\p{N}))|[a-z]+|\s"
    );
    assert!(
        NativeEncoder::from_ranks(&ranks, r"\p{N}(?=(?:\p{N}{3})+(?!\p{N}))|[a-z]+|\s", &[])
            .is_ok()
    );
    assert_eq!(
        declined(&ranks, KIMI_K2_PATTERN, &[(String::new(), 9)]),
        "special token \"\" without content"
    );
    assert_eq!(
        declined(
            &ranks,
            KIMI_K2_PATTERN,
            &[
                ("<|b|>".to_owned(), 300),
                ("<|a|>".to_owned(), 301),
                ("<|a|>x".to_owned(), 302),
            ]
        ),
        "special token \"<|a|>\" is a prefix of \"<|a|>x\""
    );
    let mut incomplete = ranks.clone();
    incomplete.remove([0x7Fu8].as_slice());
    assert_eq!(
        declined(&incomplete, KIMI_K2_PATTERN, &[]),
        "byte 0x7f has no token"
    );
    assert!(NativeEncoder::from_ranks(&ranks, KIMI_K2_PATTERN, &[]).is_ok());
}

fn fixture_texts() -> Vec<String> {
    let Ok(root) = std::env::var("BELLWETHER_FIXTURES") else {
        return Vec::new();
    };
    let mut texts = Vec::new();
    let models =
        std::fs::read_dir(&root).unwrap_or_else(|e| panic!("BELLWETHER_FIXTURES={root}: {e}"));
    for model in models.flatten() {
        for kind in ["render", "parse"] {
            let Ok(files) = std::fs::read_dir(model.path().join(kind)) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                if path.extension().and_then(|extension| extension.to_str()) != Some("jsonl") {
                    continue;
                }
                let content = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                for (number, line) in content.lines().enumerate() {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let case: Value = serde_json::from_str(line).unwrap_or_else(|e| {
                        panic!(
                            "{} line {}: not a JSON case: {e}",
                            path.display(),
                            number + 1
                        )
                    });
                    if let Some(text) = case
                        .get("reference")
                        .and_then(|reference| reference.get("text"))
                        .and_then(Value::as_str)
                    {
                        if !text.is_empty() {
                            texts.push(text.to_owned());
                        }
                    }
                }
            }
        }
    }
    assert!(
        !texts.is_empty(),
        "BELLWETHER_FIXTURES={root}: no render or parse case with a text under it"
    );
    texts
}

fn fuzz_rounds() -> usize {
    std::env::var("SCANNER_FUZZ_ROUNDS").map_or(3000, |rounds| {
        rounds
            .parse()
            .unwrap_or_else(|e| panic!("SCANNER_FUZZ_ROUNDS={rounds}: not a count: {e}"))
    })
}

fn random_code_point(state: &mut u64) -> char {
    loop {
        let roll = pseudo_random(state);
        let code = match roll % 4 {
            0 => (roll >> 2) % 0x80,
            1 | 2 => (roll >> 2) % 0x1_0000,
            _ => (roll >> 2) % 0x11_0000,
        };
        if let Some(c) = char::from_u32(code as u32) {
            return c;
        }
    }
}

fn fuzz_text(state: &mut u64, fixtures: &[String]) -> String {
    let roll = pseudo_random(state);
    match roll % 3 {
        1 => {
            let len = 1 + (roll / 3) as usize % 24;
            (0..len).map(|_| random_code_point(state)).collect()
        }
        2 if !fixtures.is_empty() => {
            let chars: Vec<char> = fixtures[(roll / 3) as usize % fixtures.len()]
                .chars()
                .collect();
            let start = pseudo_random(state) as usize % chars.len();
            let end = (start + 1 + pseudo_random(state) as usize % 64).min(chars.len());
            let mut window = chars[start..end].to_vec();
            let at = pseudo_random(state) as usize % window.len();
            window[at] = random_code_point(state);
            window.into_iter().collect()
        }
        _ => random_text(state, 1 + (roll / 3) as usize % 48, &[]),
    }
}

pub(super) fn staged(stages: &[Stage], text: &str) -> Vec<(usize, usize)> {
    fn walk(stages: &[Stage], text: &str, offset: usize, out: &mut Vec<(usize, usize)>) {
        if text.is_empty() {
            return;
        }
        let Some((stage, rest)) = stages.split_first() else {
            out.push((offset, offset + text.len()));
            return;
        };
        let (gaps, matches) = match stage.pieces.walk() {
            Walk::Merged => {
                let mut merged = None;
                for (start, _) in stage.pattern.find_iter(text) {
                    match merged {
                        Some(from) => walk(rest, &text[from..start], offset + from, out),
                        None if start > 0 => walk(rest, &text[..start], offset, out),
                        None => {}
                    }
                    merged = Some(start);
                }
                let from = merged.unwrap_or(0);
                walk(rest, &text[from..], offset + from, out);
                return;
            }
            Walk::Apart { gaps, matches } => (gaps, matches),
        };
        let mut cursor = 0;
        for (start, end) in stage.pattern.find_iter(text) {
            if gaps && cursor < start {
                walk(rest, &text[cursor..start], offset + cursor, out);
            }
            if matches {
                walk(rest, &text[start..end], offset + start, out);
            }
            cursor = end;
        }
        if gaps && cursor < text.len() {
            walk(rest, &text[cursor..], offset + cursor, out);
        }
    }
    let mut out = Vec::new();
    walk(stages, text, 0, &mut out);
    out
}

fn scanner_differential(patterns: &[&str]) {
    let fixtures = fixture_texts();
    let rounds = fuzz_rounds();
    let mut state = 0x7F4A_7C15_9E37_79B9u64;
    for pattern in patterns {
        let parsed = Pattern::parse(pattern).expect("parses");
        assert!(parsed.has_scanner(), "{pattern}");
        let program = parsed.program_only();
        let check = |text: &str| {
            let expected = program.find_iter(text).collect::<Vec<_>>();
            assert_eq!(
                parsed.find_iter(text).collect::<Vec<_>>(),
                expected,
                "pattern {pattern:?} text {text:?}"
            );
            for words in [false, true] {
                let mut each = Vec::new();
                let stopped = parsed
                    .for_each_match::<false, _>(text, words, |start, end| each.push((start, end)));
                assert_eq!(
                    (&each, stopped),
                    (&expected, text.len()),
                    "for_each_match words={words}: pattern {pattern:?} text {text:?}"
                );
            }
            if text.is_ascii() {
                let mut each = Vec::new();
                let stopped = parsed
                    .for_each_match::<true, _>(text, false, |start, end| each.push((start, end)));
                if stopped < text.len() {
                    let rest = &text[stopped..];
                    let reader = parsed.by_blocks(rest).expect("a reader by blocks");
                    reader.for_each_match(rest, false, |start, end| {
                        each.push((stopped + start, stopped + end));
                    });
                }
                assert_eq!(
                    each, expected,
                    "for_each_match of an all-ASCII text: pattern {pattern:?} text {text:?}"
                );
            }
        };
        for text in &fixtures {
            check(text);
        }
        for _ in 0..rounds {
            let text = fuzz_text(&mut state, &fixtures);
            check(&text);
            let ascii: String = text.chars().filter(char::is_ascii).collect();
            check(&ascii);
            let runs: String = ascii
                .chars()
                .flat_map(|c| std::iter::repeat_n(c, 1 + pseudo_random(&mut state) as usize % 12))
                .collect();
            check(&runs);
            if !ascii.is_empty() {
                let long = block::HEAD + block::MIN_BYTES;
                check(&ascii.repeat(1 + long / ascii.len()));
            }
        }
    }
}

#[test]
fn the_gpt4_template_scanner_cuts_the_fixture_and_fuzz_texts_as_its_program_does() {
    scanner_differential(&[CL100K, QWEN35]);
}

#[test]
fn the_cased_template_scanner_cuts_the_fixture_and_fuzz_texts_as_its_program_does() {
    scanner_differential(&[CASED, TEKKEN]);
}

#[test]
fn the_byte_level_scanner_cuts_the_fixture_and_fuzz_texts_as_its_program_does() {
    let parsed = Pattern::parse(BYTE_LEVEL_PATTERN).expect("parses");
    let program = parsed.program_only();
    let fixtures = fixture_texts();
    let mut state = 0x7F4A_7C15_9E37_79B9u64;
    let check = |text: &str| {
        let scanned = parsed.split_matches(text).expect("the split's scanner");
        assert_eq!(
            scanned.collect::<Vec<_>>(),
            program.find_iter(text).collect::<Vec<_>>(),
            "text {text:?}"
        );
    };
    for text in &fixtures {
        check(text);
    }
    for _ in 0..fuzz_rounds() {
        check(&fuzz_text(&mut state, &fixtures));
    }
}

#[test]
fn the_walk_with_the_byte_level_scanner_cuts_as_the_stage_programs_do() {
    const HOLES: &str = "ab|ac|[ab]?[bc]+|[cd]?[de]+|[ef]?[fg]+|[gh]+(?![hi])|[hi]+";
    let with_holes = |name: &'static str, behavior: SplitDelimiterBehavior| Shape {
        name,
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(DIGITS, SplitDelimiterBehavior::Isolated, false),
            split(HOLES, behavior, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let named = |name: &str| {
        shapes()
            .into_iter()
            .find(|shape| shape.name == name)
            .expect("the shape")
    };
    let fixtures = fixture_texts();
    let mut state = 0x5350_4C49_5400_0001u64;
    for shape in [
        named("digits-then-byte-level-regex"),
        named("punctuation-each-then-byte-level-regex"),
        named("punctuation-then-byte-level-regex-then-digits"),
        named("punctuation-then-byte-level-regex-then-digit-runs-then-threes"),
        with_holes(
            "digits-then-a-split-with-holes",
            SplitDelimiterBehavior::Isolated,
        ),
        with_holes(
            "digits-then-a-removed-split-with-holes",
            SplitDelimiterBehavior::Removed,
        ),
    ] {
        let name = shape.name;
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = seeded(&tokenizer);
        assert!(native.byte_split, "{name}");
        let mut by_programs = seeded(&tokenizer);
        for stage in &mut by_programs.stages {
            stage.pattern = stage.pattern.program_only();
        }
        assert!(
            !by_programs
                .stages
                .iter()
                .any(|stage| stage.pattern.has_byte_split()),
            "{name}"
        );
        let check = |text: &str| {
            let mut spans = Vec::new();
            native.piece_spans(text, &mut spans);
            assert_eq!(
                spans,
                staged(&by_programs.stages, text),
                "{name}: text {text:?}"
            );
            if let Some(from) = native.mapped_from {
                let (mut image, mut ours, mut theirs) = (String::new(), Vec::new(), Vec::new());
                native.staged_pieces_mapping(from, text, &mut image, |raw: &[u8]| {
                    ours.push(raw.to_vec());
                });
                by_programs.staged_pieces_mapping(from, text, &mut image, |raw: &[u8]| {
                    theirs.push(raw.to_vec());
                });
                assert_eq!(ours, theirs, "{name}: over the image; text {text:?}");
            }
        };
        for text in &fixtures {
            check(text);
        }
        for _ in 0..fuzz_rounds() {
            check(&fuzz_text(&mut state, &fixtures));
        }
    }
}

#[test]
fn the_chain_scanner_cuts_the_fixture_and_fuzz_texts_as_its_stage_programs_do() {
    let stages: Vec<Stage> = [DIGITS, CJK, DEEPSEEK]
        .iter()
        .map(|pattern| Stage {
            pattern: Pattern::parse(pattern).expect("parses"),
            pieces: Pieces::MatchesAndGaps,
            digits: false,
        })
        .collect();
    let scanner = chain::Scanner::recognize(&stages).expect("the chain takes the scanner");
    let programs: Vec<Stage> = stages
        .iter()
        .map(|stage| Stage {
            pattern: stage.pattern.program_only(),
            pieces: stage.pieces,
            digits: stage.digits,
        })
        .collect();
    let fixtures = fixture_texts();
    let rounds = fuzz_rounds();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let check = |text: &str| {
        let expected = staged(&programs, text);
        for words in [false, true] {
            let mut ours = Vec::new();
            scanner.pieces(text, words, &mut |start, end| ours.push((start, end)));
            assert_eq!(ours, expected, "words {words} text {text:?}");
        }
    };
    for text in &fixtures {
        check(text);
    }
    for _ in 0..rounds {
        check(&fuzz_text(&mut state, &fixtures));
    }
}

#[test]
fn a_tab_without_its_byte_token_encodes_as_the_library_does() {
    let mut state = 0x7AB0_09B1_0000_0007u64;
    let shape = sentencepiece_shapes()
        .into_iter()
        .find(|shape| shape.name == "replace-without-the-tab-byte-token")
        .expect("the shape");
    let tokenizer = sentencepiece_tokenizer(&shape, &mut state);
    assert!(
        tokenizer.get_model().token_to_id("<0x09>").is_none()
            && tokenizer.get_model().token_to_id("\t").is_some(),
        "the vocabulary lacks the tab's byte token and holds the tab"
    );
    let native = seeded(&tokenizer);
    let mut texts: Vec<String> = [
        "\t",
        "a\tb",
        "\t\t\t",
        "the\tend",
        " \t ",
        "the the\tthe",
        "\u{E9}\t\u{4E2D}",
        "\u{1F600}\t\u{1F44D}",
        "x\t\n",
        "<think>\tnote",
        "[note]\t",
        "\u{7F}\t\u{0}",
    ]
    .iter()
    .map(|text| (*text).to_owned())
    .collect();
    let long: String = texts.concat().repeat(1 + PARALLEL_MIN_BYTES / 40);
    texts.push(long);
    for text in &texts {
        let reference = tokenizer.encode(text.as_str(), false).expect("encode");
        for parallel in [false, true] {
            assert_eq!(
                native.encode_with(Some(tokenizer.get_model()), text, parallel, false),
                Ok(reference.get_ids().to_vec()),
                "{text:?} parallel {parallel}"
            );
        }
    }
}

#[test]
fn sentencepiece_shapes_outside_the_path_are_declined() {
    let mut state = 0xDEC1_1DED_5EED_0001u64;
    let shapes = sentencepiece_shapes();
    let declined = |tokenizer: &HfTokenizer| {
        NativeEncoder::from_tokenizer(tokenizer)
            .expect_err("declined")
            .to_string()
    };
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::NFC(NFC)))
        .expect("normalizer");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with a normalizer other than Replace(space, marker), alone \
         or after Prepend(marker), or none"
    );
    let replace =
        || NormalizerWrapper::from(Replace::new(" ", "\u{2581}").expect("a Replace normalizer"));
    let prepend = |text: &str| NormalizerWrapper::from(Prepend::new(text.to_owned()));
    for steps in [
        vec![prepend("\u{2581}"), replace(), NormalizerWrapper::NFC(NFC)],
        vec![prepend(" "), replace()],
        vec![replace(), prepend("\u{2581}")],
        vec![replace(), NormalizerWrapper::NFC(NFC)],
    ] {
        let mut tokenizer = sentencepiece_tokenizer(&shapes[1], &mut state);
        tokenizer
            .with_normalizer(Some(NormalizerSequence::new(steps)))
            .expect("normalizer");
        assert_eq!(
            declined(&tokenizer),
            "a byte-fallback vocabulary with a normalizer other than Replace(space, marker), \
             alone or after Prepend(marker), or none"
        );
    }
    let prepended = shapes
        .iter()
        .position(|shape| shape.prepend)
        .expect("the prepend shape");
    let mut tokenizer = sentencepiece_tokenizer(&shapes[prepended], &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Split(
        Split::new(
            SplitPattern::String(" ".to_owned()),
            SplitDelimiterBehavior::MergedWithPrevious,
            false,
        )
        .expect("split"),
    )));
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with the pre-tokenizer Split under the Prepend normalizer \
         (the path takes that normalizer with none)"
    );
    let mut tokenizer = sentencepiece_tokenizer(&shapes[prepended], &mut state);
    tokenizer
        .add_tokens([AddedToken::from("[note]", false).normalized(true)])
        .expect("added token");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with an added token matched after the Prepend normalizer"
    );
    let mut tokenizer = sentencepiece_tokenizer(&shapes[1], &mut state);
    tokenizer
        .with_normalizer(None::<NormalizerWrapper>)
        .expect("normalizer");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with neither a Replace normalizer nor a Metaspace \
         pre-tokenizer"
    );
    let mut tokenizer = sentencepiece_tokenizer(&shapes[2], &mut state);
    tokenizer.with_pre_tokenizer(Some(Metaspace::new('\u{2581}', PrependScheme::First, true)));
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with the pre-tokenizer Metaspace (only none or a Split on \
         the space after the Replace normalizer, or Metaspace without split)"
    );
    let mut tokenizer = sentencepiece_tokenizer(&shapes[1], &mut state);
    tokenizer.with_pre_tokenizer(Some(Metaspace::new(
        '\u{2581}',
        PrependScheme::Never,
        false,
    )));
    assert!(declined(&tokenizer)
        .starts_with("a byte-fallback vocabulary with the pre-tokenizer Metaspace"));
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Split(
        Split::new(
            SplitPattern::String("\n".to_owned()),
            SplitDelimiterBehavior::MergedWithPrevious,
            false,
        )
        .expect("split"),
    )));
    assert!(
        declined(&tokenizer).starts_with("a byte-fallback vocabulary with the pre-tokenizer Split")
    );
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .add_tokens([AddedToken::from("end of text", false).normalized(true)])
        .expect("added token");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with an added token matched after the Replace normalizer \
         that holds a space or the word marker, or takes the whitespace beside it"
    );
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .add_tokens([AddedToken::from("<x>", false).normalized(true).rstrip(true)])
        .expect("added token");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with an added token matched after the Replace normalizer \
         that holds a space or the word marker, or takes the whitespace beside it"
    );
    let mut tokenizer = sentencepiece_tokenizer(&shapes[2], &mut state);
    tokenizer
        .add_tokens([
            AddedToken::from("end of text", false).normalized(true),
            AddedToken::from("<x>", false).normalized(true).rstrip(true),
        ])
        .expect("added tokens");
    assert!(NativeEncoder::from_tokenizer(&tokenizer).is_ok());
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .add_tokens([AddedToken::from("<x>", true).rstrip(true)])
        .expect("added token");
    assert!(NativeEncoder::from_tokenizer(&tokenizer).is_ok());
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    let mut model = sentencepiece_model(&mut state);
    model.ignore_merges = true;
    tokenizer.with_model(model);
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with ignore_merges (the whole text is looked up)"
    );
    let small = |extra: &[&str], drop: &str| {
        let mut vocab = Vocab::default();
        for token in ["<unk>", "a", "b", "\u{2581}"]
            .into_iter()
            .chain(
                (0..=255u8)
                    .map(|byte| format!("<0x{byte:02X}>"))
                    .collect::<Vec<_>>()
                    .iter()
                    .map(String::as_str),
            )
            .chain(extra.iter().copied())
        {
            if token != drop {
                let id = vocab.len() as u32;
                vocab.insert(token.to_owned(), id);
            }
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".to_owned())
            .build()
            .expect("a small byte-fallback BPE");
        let mut tokenizer = HfTokenizer::new(model);
        tokenizer
            .with_normalizer(Some(
                Replace::new(" ", "\u{2581}").expect("a Replace normalizer"),
            ))
            .expect("normalizer");
        tokenizer
    };
    assert_eq!(declined(&small(&[], "<0x7F>")), "byte 0x7f has no token");
    assert!(NativeEncoder::from_tokenizer(&small(&["\t"], "<0x09>")).is_ok());
    assert_eq!(declined(&small(&[], "<0x09>")), "byte 0x09 has no token");
    assert_eq!(
        declined(&small(&["\t"], "<0xE2>")),
        "byte 0xe2 has no token"
    );
    assert_eq!(
        declined(&small(&["a<0x41>"], "")),
        "the token \"a<0x41>\" spells a byte token inside it"
    );
    assert!(NativeEncoder::from_tokenizer(&small(&["ab"], "")).is_ok());
    for token in [
        "<0x41>b",
        "ba<0x41>",
        "<<0x41>",
        "<0<0x41>",
        "<0x4a>",
        "<0x4",
        "<0x",
        "\u{2581}<0x41>",
        "<0x41><0x42>",
        "<0x123>",
        "<0xG1>",
    ] {
        assert_eq!(
            declined(&small(&[token], "")),
            format!("the token {token:?} spells a byte token inside it"),
            "{token:?}"
        );
    }
    for token in ["<s>", "<", "<0", "x<0", "a<b", "<0X41>", "0x41>", "<<"] {
        let tokenizer = small(&[token], "");
        assert!(
            NativeEncoder::from_tokenizer(&tokenizer).is_ok(),
            "{token:?}"
        );
        let chars = CharSymbols::from_model(tokenizer.get_model(), Marker::Never, None)
            .expect("the path takes it");
        assert!(
            (1..token.len()).all(|p| !chars.cuts_at(token.as_bytes(), p)),
            "{token:?}"
        );
    }
}

#[test]
fn a_long_uncut_piece_leaves_the_thread_a_bounded_scratch() {
    let mut vocab = Vocab::default();
    let add = |vocab: &mut Vocab, token: String| {
        if !vocab.contains_key(&token) {
            let id = vocab.len() as u32;
            vocab.insert(token, id);
        }
    };
    add(&mut vocab, "<unk>".to_owned());
    for byte in 0..=255u8 {
        add(&mut vocab, format!("<0x{byte:02X}>"));
    }
    for token in [
        "\u{4e2d}",
        "\u{6587}",
        "\u{4e2d}\u{6587}",
        "\u{6587}\u{4e2d}",
    ] {
        add(&mut vocab, token.to_owned());
    }
    let merges: Merges = vec![
        ("\u{4e2d}".to_owned(), "\u{6587}".to_owned()),
        ("\u{6587}".to_owned(), "\u{4e2d}".to_owned()),
    ];
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true)
        .unk_token("<unk>".to_owned())
        .build()
        .expect("a byte-fallback BPE");
    let mut tokenizer = HfTokenizer::new(model);
    tokenizer
        .with_normalizer(Some(
            Replace::new(" ", "\u{2581}").expect("a Replace normalizer"),
        ))
        .expect("normalizer");
    let native = seeded(&tokenizer);
    let text = "\u{4e2d}\u{6587}".repeat(4 * MERGE_SCRATCH_SYMBOLS);
    assert_eq!(
        native.units(&text, true, true).as_slice().len(),
        1,
        "nothing cuts the text"
    );
    let expected = tokenizer
        .encode(text.as_str(), false)
        .expect("tokenizers encodes")
        .get_ids()
        .to_vec();
    assert_eq!(
        native.encode(Some(tokenizer.get_model()), &text, false),
        Ok(expected)
    );
    let scratch = native.thread_piece_cache().borrow().symbols.capacity();
    assert!(
        scratch <= MERGE_SCRATCH_SYMBOLS,
        "the thread kept a scratch of {scratch} symbols"
    );
}

#[test]
fn long_uncut_pieces_bound_scratch_on_every_raw_merge_road() {
    let mut vocab = Vocab::default();
    let add = |vocab: &mut Vocab, token: String| {
        if !vocab.contains_key(&token) {
            let id = vocab.len() as u32;
            vocab.insert(token, id);
        }
    };
    add(&mut vocab, "<unk>".to_owned());
    for byte in 0..=255u8 {
        add(&mut vocab, format!("<0x{byte:02X}>"));
    }
    for token in [
        "\u{2581}",
        "a",
        "b",
        "ab",
        "ba",
        "\u{4e2d}",
        "\u{6587}",
        "\u{4e2d}\u{6587}",
        "\u{6587}\u{4e2d}",
    ] {
        add(&mut vocab, token.to_owned());
    }
    let merges: Merges = vec![
        ("a".to_owned(), "b".to_owned()),
        ("b".to_owned(), "a".to_owned()),
        ("\u{4e2d}".to_owned(), "\u{6587}".to_owned()),
        ("\u{6587}".to_owned(), "\u{4e2d}".to_owned()),
    ];
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true)
        .unk_token("<unk>".to_owned())
        .build()
        .expect("a byte-fallback BPE");
    let mut tokenizer = HfTokenizer::new(model);
    tokenizer
        .with_normalizer(Some(
            Replace::new(" ", "\u{2581}").expect("a Replace normalizer"),
        ))
        .expect("normalizer");
    let native = seeded(&tokenizer);
    let chars = native.chars.as_deref().expect("sentencepiece chars");

    let long_cjk = "\u{4e2d}\u{6587}".repeat(4 * MERGE_SCRATCH_SYMBOLS);
    assert!(long_cjk.len() > 2 * PARALLEL_CHUNK_BYTES);
    assert!(
        (1..long_cjk.len()).all(|p| !chars.cuts_at(long_cjk.as_bytes(), p)),
        "nothing cuts the CJK text"
    );
    assert_eq!(native.units(&long_cjk, true, true).as_slice().len(), 1);
    let exp_cjk = tokenizer
        .encode(long_cjk.as_str(), false)
        .expect("hf cjk")
        .get_ids()
        .to_vec();
    assert_eq!(
        native.encode(Some(tokenizer.get_model()), &long_cjk, false),
        Ok(exp_cjk)
    );
    let cap_non_ascii = native.thread_piece_cache().borrow().symbols.capacity();
    assert!(
        cap_non_ascii <= MERGE_SCRATCH_SYMBOLS,
        "merge_raw_non_ascii kept {cap_non_ascii} symbols"
    );

    let long_ascii = "ab".repeat(10 * MERGE_SCRATCH_SYMBOLS);
    assert!(long_ascii.len() > 2 * PARALLEL_CHUNK_BYTES);
    assert!(
        (1..long_ascii.len()).all(|p| !chars.cuts_at(long_ascii.as_bytes(), p)),
        "nothing cuts the ASCII text"
    );
    assert_eq!(native.units(&long_ascii, true, true).as_slice().len(), 1);
    let exp_ascii = tokenizer
        .encode(long_ascii.as_str(), false)
        .expect("hf ascii")
        .get_ids()
        .to_vec();
    assert_eq!(
        native.encode(Some(tokenizer.get_model()), &long_ascii, false),
        Ok(exp_ascii.clone())
    );
    let cap_ascii_vec = native.thread_piece_cache().borrow().symbols.capacity();
    assert!(
        cap_ascii_vec <= MERGE_SCRATCH_SYMBOLS,
        "merge_raw_ascii_or_mixed_vec kept {cap_ascii_vec} symbols"
    );

    let mut scratch = Vec::new();
    let mut out = Vec::new();
    chars.merge_raw_bytes(long_ascii.as_bytes(), &mut scratch, &mut out);
    assert_eq!(out, exp_ascii);
    assert!(
        scratch.capacity() <= MERGE_SCRATCH_SYMBOLS,
        "merge_raw_bytes long-ASCII kept {} symbols",
        scratch.capacity()
    );

    out.clear();
    chars.merge(&long_cjk, &mut scratch, &mut out);
    assert!(
        scratch.capacity() <= MERGE_SCRATCH_SYMBOLS,
        "merge (merge_chars) kept {} symbols",
        scratch.capacity()
    );
}

#[test]
fn a_failed_run_before_a_character_that_never_comes_is_left_behind() {
    use std::time::{Duration, Instant};
    let mut state = 0x4641_494C_4544_5255u64;
    let shape = Shape {
        name: "byte-level-then-letter-run-before-a-bang",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            byte_level(false),
            split(r"\p{L}+!", SplitDelimiterBehavior::Isolated, false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let tokenizer = tokenizer_of(&shape, &mut state);
    let native = seeded(&tokenizer);
    let from = native.mapped_from.expect("the map");
    let table = bytes_char();
    let pre_tokenizer = tokenizer.get_pre_tokenizer().expect("the pre-tokenizer");
    let mut image = String::new();
    for n in [8192usize, 32768, 131072] {
        for text in [
            "a".repeat(n),
            format!("{}!", "a".repeat(n - 1)),
            "ab cd ".repeat(n / 6),
            format!("{}!{}", "ab cd ".repeat(n / 12), "ab cd ".repeat(n / 12)),
        ] {
            let mut split = PreTokenizedString::from(text.as_str());
            pre_tokenizer
                .pre_tokenize(&mut split)
                .expect("the reference");
            let theirs: Vec<String> = split
                .get_splits(OffsetReferential::Original, OffsetType::Byte)
                .into_iter()
                .map(|(piece, _, _)| piece.to_owned())
                .collect();
            let mut ours = Vec::new();
            let started = Instant::now();
            native.staged_pieces_mapping(from, &text, &mut image, |raw: &[u8]| {
                ours.push(
                    raw.iter()
                        .map(|&b| table[usize::from(b)])
                        .collect::<String>(),
                );
            });
            let took = started.elapsed();
            assert_eq!(
                ours,
                theirs,
                "the pieces of {} bytes of {:?}",
                text.len(),
                &text[..8]
            );
            let reference = tokenizer.encode(text.as_str(), false).expect("encode");
            assert_eq!(
                native.encode(Some(tokenizer.get_model()), &text, false),
                Ok(reference.get_ids().to_vec()),
                "{} bytes of {:?}",
                text.len(),
                &text[..8]
            );
            assert!(
                took < Duration::from_secs(2),
                "{} bytes of {:?} took {took:?} to cut",
                text.len(),
                &text[..8]
            );
        }
    }
}

#[test]
fn the_search_past_a_failed_run_cuts_as_the_reference_does() {
    let patterns = [
        (r"\p{L}+!", true, true),
        (r"\p{L}+a", true, true),
        (r"\p{L}{1,3}!", true, true),
        (r"[a-z]+b", true, true),
        (r"\p{N}+\.", true, true),
        (r"\p{L}++!", true, true),
        (r" ?\p{L}+", true, false),
        (r"[\p{L}.]+!", true, true),
    ];
    let alphabet: Vec<char> = "ab c!a.1\n\u{E9}".chars().collect();
    let fixed = ["!ab!", "1a!", ".aa!a!", "ab!", "a!!b!", "\u{E9}!a"];
    let mut state = 0x5345_4152_4348_0001u64;
    let random = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    let table = bytes_char();
    let mut ran = 0;
    for (pattern, loads_first, loads_after) in patterns {
        for mapped in [false, true] {
            let loads = if mapped { loads_after } else { loads_first };
            let pre_tokenizers = if mapped {
                vec![
                    byte_level(false),
                    split(pattern, SplitDelimiterBehavior::Isolated, false),
                ]
            } else {
                vec![
                    split(pattern, SplitDelimiterBehavior::Isolated, false),
                    byte_level(false),
                ]
            };
            let shape = Shape {
                name: "class-run-before-a-character",
                normalizer: Normalizer::None,
                pre_tokenizers,
                ignore_merges: false,
                special: &[],
                added: &[],
                stripped: &[],
            };
            let tokenizer = tokenizer_of(&shape, &mut state);
            let mut native = match NativeEncoder::from_tokenizer(&tokenizer) {
                Ok(native) => {
                    assert!(
                        loads,
                        "{pattern} mapped {mapped} loads where the table says it declines"
                    );
                    native
                }
                Err(declined) => {
                    assert!(!loads, "{pattern} mapped {mapped} declined: {declined}");
                    continue;
                }
            };
            ran += 1;
            native.seed_vocabulary(tokenizer.get_model(), None, None);
            let pre_tokenizer = tokenizer.get_pre_tokenizer().expect("the pre-tokenizer");
            let mut image = String::new();
            for i in 0..300 {
                let text: String = if let Some(fixed) = fixed.get(i) {
                    (*fixed).to_owned()
                } else {
                    let len = (random(&mut state) % 25) as usize;
                    (0..len)
                        .map(|_| alphabet[(random(&mut state) % alphabet.len() as u64) as usize])
                        .collect()
                };
                let mut split = PreTokenizedString::from(text.as_str());
                pre_tokenizer
                    .pre_tokenize(&mut split)
                    .expect("the reference");
                let theirs: Vec<String> = split
                    .get_splits(OffsetReferential::Original, OffsetType::Byte)
                    .into_iter()
                    .map(|(piece, _, _)| piece.to_owned())
                    .collect();
                if let Some(from) = native.mapped_from {
                    let mut ours = Vec::new();
                    native.staged_pieces_mapping(from, &text, &mut image, |raw: &[u8]| {
                        ours.push(
                            raw.iter()
                                .map(|&b| table[usize::from(b)])
                                .collect::<String>(),
                        );
                    });
                    assert_eq!(
                        ours, theirs,
                        "{pattern} after the map: the pieces of {text:?}"
                    );
                }
                let reference = tokenizer.encode(text.as_str(), false).expect("encode");
                for parallel in [false, true] {
                    assert_eq!(
                        native.encode_with(Some(tokenizer.get_model()), &text, parallel, false),
                        Ok(reference.get_ids().to_vec()),
                        "{pattern} mapped {mapped}: {text:?} parallel {parallel}"
                    );
                }
            }
        }
    }
    assert_eq!(ran, 15, "the rows that ran");
}

#[test]
fn image_stages_whose_pattern_rescans_a_run_are_declined() {
    let mut state = 0x5245_5343_414E_0001u64;
    let shape_of = |pre_tokenizers: Vec<PreTokenizerWrapper>| Shape {
        name: "a-run-anywhere-but-first",
        normalizer: Normalizer::None,
        pre_tokenizers,
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    for pattern in [
        r" ?\p{L}+!",
        r"\p{L}+!|\p{N}+",
        r"\p{L}\p{L}*!",
        r"[a-z]\p{L}+!",
        r"\p{L}*\p{N}+!",
        r"(?:[!]?\p{L}){3,}",
        r"(?:[!]?\p{L}){100000,}",
        BYTE_LEVEL_PATTERN,
    ] {
        let stage = || split(pattern, SplitDelimiterBehavior::Isolated, false);
        let after = tokenizer_of(&shape_of(vec![byte_level(false), stage()]), &mut state);
        assert_eq!(
            NativeEncoder::from_tokenizer(&after)
                .expect_err("declined")
                .to_string(),
            "a pre-tokenizer stage over the byte-level image whose pattern rescans a run from every start",
            "{pattern} after the map"
        );
        let before = tokenizer_of(&shape_of(vec![stage(), byte_level(false)]), &mut state);
        assert!(
            NativeEncoder::from_tokenizer(&before).is_ok(),
            "{pattern} before the map"
        );
    }
    let leading = tokenizer_of(
        &shape_of(vec![
            byte_level(false),
            split(r"\p{L}+!", SplitDelimiterBehavior::Isolated, false),
        ]),
        &mut state,
    );
    assert!(
        NativeEncoder::from_tokenizer(&leading).is_ok(),
        "a leading run after the map"
    );
}

#[test]
fn a_merged_with_next_stage_over_the_image_is_declined() {
    let mut state = 0x4D45_5247_4544_0001u64;
    let shape_of = |pre_tokenizers: Vec<PreTokenizerWrapper>| Shape {
        name: "merged-with-next-over-the-image",
        normalizer: Normalizer::None,
        pre_tokenizers,
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    };
    let stage = || split(r"\p{N}+", SplitDelimiterBehavior::MergedWithNext, false);
    let after = tokenizer_of(&shape_of(vec![byte_level(false), stage()]), &mut state);
    assert_eq!(
        NativeEncoder::from_tokenizer(&after)
            .expect_err("declined")
            .to_string(),
        "a merged-with-next pre-tokenizer stage over the byte-level image"
    );
    let before = tokenizer_of(&shape_of(vec![stage(), byte_level(false)]), &mut state);
    assert!(
        NativeEncoder::from_tokenizer(&before).is_ok(),
        "a merged-with-next stage before the map"
    );
    let loads = tokenizer_of(
        &shape_of(vec![
            byte_level(false),
            split("[!]+", SplitDelimiterBehavior::MergedWithNext, false),
        ]),
        &mut state,
    );
    let native = NativeEncoder::from_tokenizer(&loads)
        .expect("a merged-with-next stage within printable ASCII after the map");
    for text in ["a! b!!c", "!a!", "ab", "! !"] {
        assert_eq!(
            native.encode(Some(loads.get_model()), text, false),
            Ok(loads
                .encode(text, false)
                .expect("encode")
                .get_ids()
                .to_vec()),
            "{text:?} through the merged pieces over the raw text"
        );
    }
}

#[test]
fn a_unit_opens_as_ascii_up_to_one_byte_in_eight_of_its_head() {
    let ascii = "a".repeat(ASCII_HEAD_BYTES);
    let cyrillic = "\u{436}".repeat(ASCII_HEAD_BYTES / 16);
    assert!(NativeEncoder::opens_as_ascii(""));
    assert!(NativeEncoder::opens_as_ascii(&ascii));
    assert!(NativeEncoder::opens_as_ascii(&format!("{cyrillic}{ascii}")));
    assert!(!NativeEncoder::opens_as_ascii(&format!(
        "\u{436}{cyrillic}{ascii}"
    )));
    assert!(NativeEncoder::opens_as_ascii(&format!(
        "{ascii}{cyrillic}{cyrillic}"
    )));
    assert!(NativeEncoder::opens_as_ascii(&format!(
        "{}\u{436}",
        "a".repeat(ASCII_HEAD_BYTES - 1)
    )));
    assert!(NativeEncoder::opens_as_ascii("abcdefg"));
    assert!(!NativeEncoder::opens_as_ascii("abcde\u{e9}"));
    assert!(!NativeEncoder::opens_as_ascii("abcdefgh\u{e9}"));
}

#[test]
fn a_piece_without_an_opening_byte_is_final_before_its_image() {
    let mut state = 0x494D_4147_4546_494Cu64;
    let random = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    let table = bytes_char();
    let listed = [
        "punctuation-then-byte-level-regex-then-digits",
        "punctuation-then-byte-level-regex-then-digit-runs-then-threes",
    ];
    let mut cases: Vec<Shape> = shapes()
        .into_iter()
        .filter(|shape| listed.contains(&shape.name))
        .collect();
    assert_eq!(cases.len(), listed.len());
    cases.push(Shape {
        name: "byte-level-then-digit-runs-then-bangs",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            byte_level(false),
            PreTokenizerWrapper::Digits(Digits::new(false)),
            split("!+", SplitDelimiterBehavior::Isolated, false),
        ],
        ignore_merges: false,
        special: &[],
        added: &[],
        stripped: &[],
    });
    let alphabet: Vec<char> = "ab z0189!,.\u{B2}\u{BC}\u{E9}\u{4E32}\u{4E39}\u{E52} \n"
        .chars()
        .collect();
    let fixed = [
        "word",
        "two words",
        "a1",
        "1a",
        "a1b",
        "12345",
        "a!b",
        "!!1!!",
        "x\u{B2}",
        "caf\u{E9}",
        "\u{4E32}\u{4E39}",
        "price 1234 units!",
        "tab\there 7\n",
    ];
    for shape in &cases {
        let name = shape.name;
        let tokenizer = tokenizer_of(shape, &mut state);
        let native = seeded(&tokenizer);
        let from = native.mapped_from.expect("the map");
        let opens = native.image_opens.as_deref().expect("the opening bytes");
        for byte in [b'0', b'7', 0xB2, 0xBC] {
            assert!(opens[usize::from(byte)], "{name}: {byte:#x}");
        }
        for byte in [b'a', b' ', 0xA9, 0xC3, 0xE4] {
            assert!(!opens[usize::from(byte)], "{name}: {byte:#x}");
        }
        assert_eq!(opens[usize::from(b'!')], name.ends_with("bangs"), "{name}");
        let mut full = seeded(&tokenizer);
        full.image_opens = None;
        let pre_tokenizer = tokenizer.get_pre_tokenizer().expect("the pre-tokenizer");
        let mut image = String::new();
        let mut texts: Vec<String> = fixed.iter().map(|text| (*text).to_owned()).collect();
        for _ in 0..300 {
            let len = 1 + (random(&mut state) % 24) as usize;
            texts.push(
                (0..len)
                    .map(|_| alphabet[(random(&mut state) % alphabet.len() as u64) as usize])
                    .collect(),
            );
        }
        for text in &texts {
            let mut split = PreTokenizedString::from(text.as_str());
            pre_tokenizer
                .pre_tokenize(&mut split)
                .expect("the reference");
            let theirs: Vec<String> = split
                .get_splits(OffsetReferential::Original, OffsetType::Byte)
                .into_iter()
                .map(|(piece, _, _)| piece.to_owned())
                .collect();
            let mut ours = Vec::new();
            native.staged_pieces_mapping(from, text, &mut image, |raw: &[u8]| {
                ours.push(
                    raw.iter()
                        .map(|&b| table[usize::from(b)])
                        .collect::<String>(),
                );
            });
            let mut walked = Vec::new();
            full.staged_pieces_mapping(from, text, &mut image, |raw: &[u8]| {
                walked.push(
                    raw.iter()
                        .map(|&b| table[usize::from(b)])
                        .collect::<String>(),
                );
            });
            assert_eq!(ours, walked, "{name}: the full walk's pieces of {text:?}");
            assert_eq!(ours, theirs, "{name}: the reference's pieces of {text:?}");
        }
    }
}

#[test]
fn the_run_bound_refuses_the_stores_a_walk_slot_by_slot_refuses() {
    fn walked(tags: &[u8], mask: usize, slot: usize) -> bool {
        let mut taken = 1;
        let mut at = slot;
        loop {
            at = at.wrapping_sub(1) & mask;
            if tags[at] == 0 {
                break;
            }
            taken += 1;
            if taken == PROBE_SLOTS {
                return false;
            }
        }
        at = slot;
        loop {
            at = (at + 1) & mask;
            if tags[at] == 0 {
                return true;
            }
            taken += 1;
            if taken == PROBE_SLOTS {
                return false;
            }
        }
    }
    fn same(tags: &[u8], slot: usize) {
        let mask = tags.len() - 1;
        let len = tags.iter().filter(|&&tag| tag != 0).count();
        let want = walked(tags, mask, slot);
        assert_eq!(
            run_fits(tags, mask, slot, len),
            want,
            "slot {slot}, {len} entries"
        );
        assert_eq!(
            run_fits(tags, mask, slot, PROBE_SLOTS),
            want,
            "slot {slot}, walked"
        );
    }
    let slots = 4_096;
    let mask = slots - 1;
    let edges = [
        0,
        1,
        6,
        7,
        8,
        9,
        2_047,
        slots - 9,
        slots - 8,
        slots - 2,
        slots - 1,
    ];
    let sides = [
        0,
        1,
        7,
        8,
        9,
        PROBE_SLOTS - 10,
        PROBE_SLOTS - 2,
        PROBE_SLOTS - 1,
        PROBE_SLOTS,
    ];
    for slot in edges {
        for behind in sides {
            let near = PROBE_SLOTS.saturating_sub(behind);
            for ahead in [
                0,
                1,
                8,
                near.saturating_sub(2),
                near.saturating_sub(1),
                near,
            ] {
                let mut tags = vec![0u8; slots];
                for i in 1..=behind {
                    tags[slot.wrapping_sub(i) & mask] = (i % 255) as u8 + 1;
                }
                for i in 1..=ahead {
                    tags[(slot + i) & mask] = (i % 255) as u8 + 1;
                }
                tags[slot] = 0;
                same(&tags, slot);
            }
        }
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for slots in [8, 16, 64, 1_024, 2_048] {
        for _ in 0..4 {
            let mut tags = vec![0u8; slots];
            for _ in 0..slots / 4 * 3 - 1 {
                let at = next() as usize & (slots - 1);
                tags[at] = (next() % 255) as u8 + 1;
            }
            for (slot, &tag) in tags.iter().enumerate() {
                if tag == 0 {
                    same(&tags, slot);
                }
            }
        }
    }
}

#[test]
fn which_walks_ask_by_the_folded_forms() {
    let mut state = 0x5C0F_E000_0000_0001u64;
    let mixed: String = (0..600u32)
        .map(|item| {
            let head = if item.is_multiple_of(20) {
                "Caf\u{e9} "
            } else {
                ""
            };
            format!("{head}Item {item} costs {}, ", item * 37 % 1000)
        })
        .collect();
    let ascii = "Plain words, then more words: 12345 and Words In Capitals. ".repeat(40);
    let mut total = Walks::NONE_YET;
    let mut again = [0usize; Walks::COUNT];
    for shape in shapes() {
        let tokenizer = tokenizer_of(&shape, &mut state);
        let native = seeded(&tokenizer);
        Walks::reset();
        for asked_ahead in [false, true] {
            if asked_ahead {
                let mut cache = native.thread_piece_cache().borrow_mut();
                cache.packed = ShortPieceTable::for_entries(ASK_AHEAD_SLOTS);
                assert!(cache.packed.slots() > ASK_AHEAD_SLOTS);
            }
            for text in [&mixed, &ascii] {
                for second in [false, true] {
                    let before = Walks::counted();
                    assert!(native
                        .encode_with(Some(tokenizer.get_model()), text, false, false)
                        .is_ok());
                    if second {
                        let after = Walks::counted();
                        for (walk, compares) in again.iter_mut().enumerate() {
                            *compares += after.folded_compares[walk] - before.folded_compares[walk];
                        }
                    }
                }
            }
        }
        let counted = Walks::counted();
        for (walk, name) in [
            (Walks::NONE, "a walk not tagged"),
            (Walks::CASED_ASKED_AHEAD, "the cased walk that asks ahead"),
        ] {
            assert_eq!(
                (counted.folded_reads[walk], counted.folded_compares[walk]),
                (0, 0),
                "{}: {name} asked by the folded forms",
                shape.name
            );
        }
        assert_eq!(
            counted.folded_compares[Walks::UNCASED_ASKED_AHEAD],
            0,
            "{}: the uncased walk that asks ahead compared by the folded compare",
            shape.name
        );
        for walk in 0..Walks::COUNT {
            total.units[walk] += counted.units[walk];
            total.folded_reads[walk] += counted.folded_reads[walk];
            total.in_window_reads[walk] += counted.in_window_reads[walk];
            total.split_reads[walk] += counted.split_reads[walk];
            total.folded_compares[walk] += counted.folded_compares[walk];
        }
    }
    assert!(
        total.units[1..].iter().all(|&units| units > 0),
        "every tagged walk is reached: {:?}",
        total.units
    );
    for (walk, name) in [
        (Walks::SINGLE_STAGE, "encode_single_stage"),
        (Walks::UNCASED_BLOCKS, "the uncased block walk"),
        (Walks::CASED_BLOCKS, "the cased block walk"),
        (Walks::CHAIN, "the chain"),
    ] {
        assert!(
            total.folded_reads[walk] > 0 && again[walk] > 0,
            "{name} reads by the folded form and compares by it on a text encoded before: \
             {total:?}, second encodes {again:?}"
        );
    }
    assert!(
        total.in_window_reads[Walks::CASED_BLOCKS] > 0
            && total.in_window_reads[Walks::UNCASED_BLOCKS] == 0
            && total.folded_reads[Walks::CASED_BLOCKS]
                == total.in_window_reads[Walks::CASED_BLOCKS],
        "only cased blocks take in_window and never at_folded on misses: {total:?}"
    );
    assert!(
        total.folded_reads[Walks::UNCASED_ASKED_AHEAD] > 0,
        "the uncased walk that asks ahead reads by the folded form: {total:?}"
    );
    for walk in 0..Walks::COUNT {
        if walk != Walks::CHAIN {
            assert_eq!(
                total.split_reads[walk], 0,
                "only the chain walk takes in_window_split (walk {walk}): {total:?}"
            );
        }
    }
}

#[test]
fn single_stage_blocks_in_place_tail_edge_long_words_and_declined() {
    let mut state = 0x5C0F_E000_0000_1257u64;
    let cased_shape = Shape {
        name: "cased-blocks-inplace",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(CASED, SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &["<|endoftext|>"],
        added: &[],
        stripped: &[],
    };
    let uncased_shape = shapes()
        .into_iter()
        .find(|s| s.name == "cl100k-ignore-merges")
        .expect("cl100k shape");
    let prefix = "Alpha beta Gamma delta 12345 foo/bar don't stop. ".repeat(14);
    assert!(prefix.len() >= block::MIN_BYTES);

    for (walk, shape) in [
        (Walks::CASED_BLOCKS, &cased_shape),
        (Walks::UNCASED_BLOCKS, &uncased_shape),
    ] {
        let tok = tokenizer_of(shape, &mut state);
        let nat = seeded(&tok);
        let check = |label: &str, text: &str| -> Walks {
            let want = tok.encode(text, false).expect("ref").get_ids().to_vec();
            let mut last = Walks::NONE_YET;
            for pass in 0..2 {
                Walks::reset();
                let got = nat
                    .encode_with(Some(tok.get_model()), text, false, false)
                    .expect("native");
                assert_eq!(got, want, "{} {label} pass={pass}", shape.name);
                let w = Walks::counted();
                assert!(
                    w.units[walk] > 0
                        && w.folded_reads[walk] > 0
                        && (walk != Walks::CASED_BLOCKS
                            || w.folded_reads[walk] == w.in_window_reads[walk]),
                    "{} {label} must use block walk without folded misses: {w:?}",
                    shape.name
                );
                last = w;
            }
            last
        };
        // Every single-piece length 1..=48 ending at every offset 0..=20 from the unit's end.
        let letters = "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuv";
        let pad = " 12345678901234567890";
        for len in 1..=48 {
            for off in 0..=20 {
                let text = format!("{prefix}\n{}{}", &letters[..len], &pad[..off]);
                let w = check(&format!("tail_len{len}_off{off}"), &text);
                if walk == Walks::CASED_BLOCKS {
                    assert_eq!(
                        w.in_window_longs[walk],
                        usize::from(len > SHORT_PIECE_MAX_BYTES),
                        "len={len} off={off} must stay one piece across the 15/16-byte split"
                    );
                    if off == 0 && len == SHORT_PIECE_MAX_BYTES {
                        assert_eq!(
                            w.in_window_edges[walk], 1,
                            "15-byte piece at off=0 must cross the tail-edge arm"
                        );
                    }
                    if off == 1 && len == SHORT_PIECE_MAX_BYTES {
                        assert_eq!(
                            w.in_window_edges[walk], 1,
                            "15-byte piece at off=1 stays in-window; only the pad hits tail-edge"
                        );
                    }
                    if off == 0 && len == SHORT_PIECE_MAX_BYTES + 1 {
                        assert_eq!(
                            w.in_window_edges[walk], 0,
                            "16-byte piece at off=0 must take the long arm, not the tail-edge arm"
                        );
                    }
                }
            }
        }
        // Mixed case, non-ASCII scripts, and a >4-token short piece hitting the spill table.
        for (label, tail) in [
            ("mixed_case", " Hello hello HELLO HeLLo World world WORLD!"),
            (
                "non_ascii",
                " שלום עולם العربية 한국어 日本語 😀👍🏽 TailWord",
            ),
            (
                "spill_short_piece",
                " qzxvjwkp qzxvjwkp qzxvjwkp trailing words here",
            ),
        ] {
            check(label, &format!("{prefix}{tail}"));
            if label == "spill_short_piece" && walk == Walks::CASED_BLOCKS {
                assert!(
                    nat.thread_piece_cache().borrow().packed.spill_len() > 0,
                    "spill_short_piece must populate the spill table"
                );
            }
        }
        // Fixed-seed sweep around block edges and mixed lengths.
        let frags = [
            "Hello ",
            "hello ",
            "CamelCaseWord ",
            "supercalifragilisticexpialidocious ",
            "12345 ",
            "a/b/c ",
            "don't ",
            "caf\u{e9} ",
            "שלום ",
            "한국어 ",
            "\n  ",
        ];
        for i in 0..80 {
            let mut s = prefix.clone();
            for _ in 0..(4 + (pseudo_random(&mut state) % 16) as usize) {
                s.push_str(frags[(pseudo_random(&mut state) as usize) % frags.len()]);
            }
            check(&format!("seeded_{i}"), &s);
        }
    }

    // Cold unseeded cased encode must populate `packed` via the vacancy without re-probing.
    let cold_tok = tokenizer_of(&cased_shape, &mut state);
    let cold_nat = NativeEncoder::from_tokenizer(&cold_tok).expect("native");
    let cold_sample = format!(
        "{prefix} Hello hello HELLO qzxvjwkp qzxvjwkp {}",
        "a".repeat(20)
    );
    let cold_want = cold_tok
        .encode(cold_sample.as_str(), false)
        .expect("ref")
        .get_ids()
        .to_vec();
    let cold_got = cold_nat
        .encode_with(Some(cold_tok.get_model()), &cold_sample, false, false)
        .expect("native");
    assert_eq!(cold_got, cold_want, "unseeded cold cased encode parity");
    {
        let cache = cold_nat.thread_piece_cache().borrow();
        assert_eq!(
            cache.packed.len(),
            17,
            "unseeded cold cased encode must populate packed via vacancy"
        );
        assert_eq!(
            cache.packed.probed_inserts, 0,
            "unseeded cold cased encode must reuse vacancy without re-inserting"
        );
        assert_eq!(
            cache.packed.probe_count(),
            0,
            "unseeded cold cased encode must reuse vacancy without re-probing"
        );
    }

    // Declined piece (missing 0x7F) on in-window, tail-edge, and >16-byte long pieces.
    let table = bytes_char();
    let mut vocab = Vocab::default();
    for ch in table.iter().filter(|&&c| c != table[0x7F]) {
        let id = vocab.len() as u32;
        vocab.insert(ch.to_string(), id);
    }
    let mut bpe = BPE::builder()
        .vocab_and_merges(vocab, Merges::new())
        .build()
        .expect("bpe");
    bpe.unk_token = Some("<unk>".to_owned());
    let mut declined_tok = tokenizer_of(&cased_shape, &mut state);
    declined_tok.with_model(bpe);
    let declined_nat = NativeEncoder::from_tokenizer(&declined_tok).expect("native");
    for (label, sample, want_longs, want_edge) in [
        (
            "in_window",
            format!("{prefix} bad\u{7F} trailing words here"),
            0,
            None,
        ),
        ("tail_edge", format!("{prefix} bad\u{7F}"), 0, Some(true)),
        (
            "long_word",
            format!("{prefix} x\u{7F}{}", "a".repeat(20)),
            1,
            Some(false),
        ),
    ] {
        Walks::reset();
        let mut out = Vec::new();
        assert_eq!(
            declined_nat.open_piece_session(sample.len()).encode_into(
                Some(declined_tok.get_model()),
                &sample,
                false,
                true,
                &mut out,
            ),
            Err(Fallback::PieceDeclined),
            "{label} must report PieceDeclined"
        );
        assert!(out.is_empty(), "{label} must push no ids on PieceDeclined");
        let w = Walks::counted();
        assert_eq!(
            w.in_window_longs[Walks::CASED_BLOCKS],
            want_longs,
            "{label} long-arm count mismatch: {w:?}"
        );
        if let Some(edge) = want_edge {
            assert_eq!(
                w.in_window_edges[Walks::CASED_BLOCKS] > 0,
                edge,
                "{label} tail-edge arm mismatch: {w:?}"
            );
        }
    }
}

#[test]
fn cased_ascii_lean_road_gates_and_handoff_at_512_bytes() {
    let mut state = 0x5C0F_E000_0000_0042u64;
    let cased_shape = Shape {
        name: "cased-single",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(CASED, SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &["<|endoftext|>"],
        added: &[],
        stripped: &[],
    };
    let uncased_shape = shapes()
        .into_iter()
        .find(|s| s.name == "cl100k-ignore-merges")
        .expect("cl100k shape");

    let cased_tok = tokenizer_of(&cased_shape, &mut state);
    let cased_nat = seeded(&cased_tok);
    let uncased_tok = tokenizer_of(&uncased_shape, &mut state);
    let uncased_nat = seeded(&uncased_tok);

    let run = |label: &str, tok: &tokenizers::Tokenizer, nat: &NativeEncoder, text: &str| {
        let want = tok
            .encode(text, false)
            .expect("reference encode")
            .get_ids()
            .to_vec();
        Walks::reset();
        CASED_ASCII_UNITS.with(|n| n.set(0));
        CASED_GENERAL_UNITS.with(|n| n.set(0));
        let got = nat
            .encode_with(Some(tok.get_model()), text, false, false)
            .expect("native encode");
        assert_eq!(got, want, "ids diverged on {label} (len={})", text.len());
        (
            CASED_ASCII_UNITS.with(Cell::get),
            CASED_GENERAL_UNITS.with(Cell::get),
            Walks::counted(),
        )
    };

    let (ascii_units, general_units, walks) = run("empty", &cased_tok, &cased_nat, "");
    assert_eq!(ascii_units, 0, "empty input must emit no units");
    assert_eq!(general_units, 0, "empty input must emit no general units");
    assert_eq!(walks.units[Walks::CASED_BLOCKS], 0);
    assert_eq!(walks.units[Walks::CASED_ASKED_AHEAD], 0);

    let base_ascii = "Hello, world! It's 123 and we're testing. ".repeat(16);
    let len_511 = &base_ascii[..block::MIN_BYTES - 1];
    let len_512 = &base_ascii[..block::MIN_BYTES];
    let len_513 = &base_ascii[..block::MIN_BYTES + 1];

    let (u511, g511, w511) = run("ascii_511", &cased_tok, &cased_nat, len_511);
    assert_eq!(u511, 1, "511-byte ASCII cased unit must take lean path");
    assert_eq!(g511, 0, "511-byte ASCII cased unit must not enter general");
    assert_eq!(w511.units[Walks::CASED_BLOCKS], 0);
    assert_eq!(w511.units[Walks::CASED_ASKED_AHEAD], 0);

    for (len, s) in [(512, len_512), (513, len_513)] {
        let (u, g, w) = run(&format!("ascii_{len}"), &cased_tok, &cased_nat, s);
        assert_eq!(u, 0, "{len}-byte ASCII cased unit must hand off to blocks");
        assert_eq!(g, 0, "{len}-byte ASCII cased unit must not enter general");
        assert_eq!(
            w.units[Walks::CASED_BLOCKS],
            1,
            "{len}-byte ASCII cased unit must run cased block road"
        );
        assert_eq!(
            w.units[Walks::CASED_ASKED_AHEAD],
            0,
            "{len}-byte ASCII cased unit must not run asked-ahead road"
        );
    }

    let non_ascii_stretched = format!("{}é", "a".repeat(block::MIN_BYTES));
    let (u_str, g_str, w_str) = run(
        "non_ascii_ge_512_with_stretch",
        &cased_tok,
        &cased_nat,
        &non_ascii_stretched,
    );
    assert_eq!(
        u_str, 0,
        ">=512-byte stretched non-ASCII unit must never take cased ASCII lean path"
    );
    assert_eq!(
        g_str, 0,
        ">=512-byte stretched non-ASCII unit hands off to cased blocks"
    );
    assert_eq!(w_str.units[Walks::CASED_BLOCKS], 1);
    assert_eq!(w_str.units[Walks::CASED_ASKED_AHEAD], 0);
    assert_eq!(w_str.units[Walks::SINGLE_STAGE], 0);

    let non_ascii_no_stretch = "aé".repeat(200);
    let (u_ns, g_ns, w_ns) = run(
        "non_ascii_ge_512_without_stretch",
        &cased_tok,
        &cased_nat,
        &non_ascii_no_stretch,
    );
    assert_eq!(
        u_ns, 0,
        ">=512-byte unstretched non-ASCII unit must never take cased ASCII lean path"
    );
    assert_eq!(
        g_ns, 1,
        ">=512-byte unstretched non-ASCII unit must enter general cased matcher"
    );
    assert_eq!(w_ns.units[Walks::CASED_BLOCKS], 0);
    assert_eq!(w_ns.units[Walks::CASED_ASKED_AHEAD], 0);
    assert_eq!(w_ns.units[Walks::SINGLE_STAGE], 1);

    for non_ascii in ["\u{0080}", "é", "中"] {
        for sample in [
            format!("{non_ascii}hello world 123"),
            format!("hello {non_ascii} world 123"),
            format!("hello world 123{non_ascii}"),
        ] {
            let (u, g, w) = run(&sample, &cased_tok, &cased_nat, &sample);
            assert_eq!(
                u, 0,
                "non-ASCII sample {sample:?} must never take cased ASCII lean path"
            );
            assert_eq!(
                g, 1,
                "non-ASCII sample {sample:?} must enter general cased matcher"
            );
            assert_eq!(
                w.units[Walks::SINGLE_STAGE],
                1,
                "non-ASCII sample {sample:?} must run single-stage general path"
            );
        }
    }

    let adjacent = "Hello world!<|endoftext|>H\u{00e9}llo world!<|endoftext|>we're ok";
    let (u_adj, g_adj, w_adj) = run("adjacent_mixed", &cased_tok, &cased_nat, adjacent);
    assert_eq!(
        u_adj, 2,
        "only the two pure-ASCII units around added tokens may take cased ASCII lean path"
    );
    assert_eq!(
        g_adj, 1,
        "the non-ASCII unit between added tokens must enter general cased matcher"
    );
    assert_eq!(w_adj.units[Walks::SINGLE_STAGE], 3);

    let (u_unc, g_unc, w_unc) = run("uncased_511", &uncased_tok, &uncased_nat, len_511);
    assert_eq!(
        u_unc, 0,
        "uncased family must never take cased ASCII lean path"
    );
    assert_eq!(g_unc, 0, "uncased family must never enter cased matcher");
    assert_eq!(w_unc.units[Walks::SINGLE_STAGE], 1);

    let kimi_shape = Shape {
        name: "kimi-run-single",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(KIMI_K2_PATTERN, SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &["<|endoftext|>"],
        added: &[],
        stripped: &[],
    };
    let kimi_tok = tokenizer_of(&kimi_shape, &mut state);
    let kimi_nat = seeded(&kimi_tok);
    let (uk_a, gk_a, _) = run("kimi_ascii", &kimi_tok, &kimi_nat, "Hello, it's 123");
    assert_eq!(
        uk_a, 1,
        "pure-ASCII Kimi unit must take cased ASCII lean path"
    );
    assert_eq!(
        gk_a, 0,
        "pure-ASCII Kimi unit must not enter general matcher"
    );
    for (label, sample) in [
        (
            "kimi_han",
            "人工智能技术在自然语言处理与大规模语言模型推理领域取得了显著进展。",
        ),
        (
            "kimi_mixed",
            "Hello 人工智能 inference 12345 — don't stop, it's fast.",
        ),
    ] {
        let (u, g, w) = run(label, &kimi_tok, &kimi_nat, sample);
        assert_eq!(u, 0, "Kimi {label} must never take cased ASCII lean path");
        assert_eq!(
            g, 1,
            "Kimi {label} with Role::Run must enter the unchanged general cased matcher"
        );
        assert_eq!(w.units[Walks::SINGLE_STAGE], 1, "Kimi {label} single-stage");
    }
    let kimi_adj = "人工智能<|endoftext|>Hello world!<|endoftext|>模型推理";
    let (uk_adj, gk_adj, wk_adj) = run("kimi_adjacent", &kimi_tok, &kimi_nat, kimi_adj);
    assert_eq!(
        uk_adj, 1,
        "only pure-ASCII unit in Kimi adjacent takes lean path"
    );
    assert_eq!(
        gk_adj, 2,
        "both Han units in Kimi adjacent enter general matcher"
    );
    assert_eq!(wk_adj.units[Walks::SINGLE_STAGE], 3);

    let non_tiling_pat = CASED
        .replace(r"[^\r\n\p{L}\p{N}]?", r"[^\r\n\p{L}\p{N}_]?")
        .replace(r"[^\s\p{L}\p{N}]+", r"[^\s\p{L}\p{N}_]+");
    let non_tiling_shape = Shape {
        name: "cased-non-tiling",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(&non_tiling_pat, SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &["<|endoftext|>"],
        added: &[],
        stripped: &[],
    };
    let nt_tok = tokenizer_of(&non_tiling_shape, &mut state);
    let nt_nat = seeded(&nt_tok);
    for sample in ["_hello_world_", "___lead", "tail___", "___"] {
        let (u, g, _) = run(sample, &nt_tok, &nt_nat, sample);
        assert_eq!(
            u, 1,
            "non-tiling ASCII cased sample {sample:?} must take cased ASCII lean path"
        );
        assert_eq!(
            g, 0,
            "non-tiling ASCII sample must not enter general matcher"
        );
    }
    for (len, s) in [(511, len_511), (512, len_512), (513, len_513)] {
        let (u, g, w) = run(&format!("non_blocks_ascii_{len}"), &nt_tok, &nt_nat, s);
        assert_eq!(
            u, 1,
            "{len}-byte ASCII unit without blocks must stay on cased ASCII lean path"
        );
        assert_eq!(
            g, 0,
            "{len}-byte ASCII unit without blocks must not enter general matcher"
        );
        assert_eq!(w.units[Walks::CASED_BLOCKS], 0);
        assert_eq!(w.units[Walks::CASED_ASKED_AHEAD], 0);
        assert_eq!(w.units[Walks::SINGLE_STAGE], 1);
    }
}

#[test]
fn cased_ascii_lean_reports_piece_declined_on_match_gap_and_tail() {
    let mut state = 0x5C0F_E000_0000_0077u64;
    let table = bytes_char();
    let without_byte = |drop_byte: u8| {
        let mut vocab = Vocab::default();
        for ch in table
            .iter()
            .filter(|&&ch| ch != table[usize::from(drop_byte)])
        {
            let id = vocab.len() as u32;
            vocab.insert(ch.to_string(), id);
        }
        let mut bpe = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .build()
            .expect("bpe");
        bpe.unk_token = Some("<unk>".to_owned());
        bpe
    };

    let cased_shape = Shape {
        name: "cased-declined",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(CASED, SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &["<|endoftext|>"],
        added: &[],
        stripped: &[],
    };
    let mut cased_tok = tokenizer_of(&cased_shape, &mut state);
    cased_tok.with_model(without_byte(0x7F));
    let cased_nat = NativeEncoder::from_tokenizer(&cased_tok).expect("native path");

    CASED_ASCII_UNITS.with(|n| n.set(0));
    CASED_GENERAL_UNITS.with(|n| n.set(0));
    let ok_ids = cased_nat
        .encode(Some(cased_tok.get_model()), "plain text", false)
        .expect("ASCII without missing byte succeeds");
    assert_eq!(
        ok_ids,
        cased_tok
            .encode("plain text", false)
            .expect("reference encode")
            .get_ids()
    );
    assert_eq!(CASED_ASCII_UNITS.with(Cell::get), 1);
    assert_eq!(CASED_GENERAL_UNITS.with(Cell::get), 0);

    CASED_ASCII_UNITS.with(|n| n.set(0));
    CASED_GENERAL_UNITS.with(|n| n.set(0));
    assert_eq!(
        cased_nat.encode(Some(cased_tok.get_model()), "plain text\u{7F}", false),
        Err(Fallback::PieceDeclined),
        "declined piece on cased ASCII lean path must return PieceDeclined"
    );
    assert_eq!(CASED_ASCII_UNITS.with(Cell::get), 1);
    assert_eq!(CASED_GENERAL_UNITS.with(Cell::get), 0);
    assert!(cased_tok.encode("plain text\u{7F}", false).is_err());

    CASED_ASCII_UNITS.with(|n| n.set(0));
    CASED_GENERAL_UNITS.with(|n| n.set(0));
    assert_eq!(
        cased_nat.encode(Some(cased_tok.get_model()), "plain text\u{7F}é", false),
        Err(Fallback::PieceDeclined),
        "general path must also return PieceDeclined for missing byte"
    );
    assert_eq!(CASED_ASCII_UNITS.with(Cell::get), 0);
    assert_eq!(CASED_GENERAL_UNITS.with(Cell::get), 1);

    let non_tiling_pat = CASED
        .replace(r"[^\r\n\p{L}\p{N}]?", r"[^\r\n\p{L}\p{N}_]?")
        .replace(r"[^\s\p{L}\p{N}]+", r"[^\s\p{L}\p{N}_]+");
    let gap_shape = Shape {
        name: "cased-non-tiling-declined",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(&non_tiling_pat, SplitDelimiterBehavior::Isolated, false),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &["<|endoftext|>"],
        added: &[],
        stripped: &[],
    };
    let mut gap_tok = tokenizer_of(&gap_shape, &mut state);
    gap_tok.with_model(without_byte(b'_'));
    let gap_nat = NativeEncoder::from_tokenizer(&gap_tok).expect("native gap path");

    for (label, sample) in [("interior_gap", "a_b"), ("trailing_gap", "ab_")] {
        CASED_ASCII_UNITS.with(|n| n.set(0));
        CASED_GENERAL_UNITS.with(|n| n.set(0));
        assert_eq!(
            gap_nat.encode(Some(gap_tok.get_model()), sample, false),
            Err(Fallback::PieceDeclined),
            "{label} ({sample:?}) must report PieceDeclined on cased ASCII lean path"
        );
        assert_eq!(CASED_ASCII_UNITS.with(Cell::get), 1);
        assert_eq!(CASED_GENERAL_UNITS.with(Cell::get), 0);
        assert!(gap_tok.encode(sample, false).is_err());
    }

    let removed_gap_shape = Shape {
        name: "cased-non-tiling-removed",
        normalizer: Normalizer::None,
        pre_tokenizers: vec![
            split(&non_tiling_pat, SplitDelimiterBehavior::Removed, true),
            byte_level(false),
        ],
        ignore_merges: false,
        special: &["<|endoftext|>"],
        added: &[],
        stripped: &[],
    };
    let rem_tok = tokenizer_of(&removed_gap_shape, &mut state);
    let rem_nat = seeded(&rem_tok);
    for sample in ["a_b", "_a_b_", "ab_"] {
        CASED_ASCII_UNITS.with(|n| n.set(0));
        CASED_GENERAL_UNITS.with(|n| n.set(0));
        let got = rem_nat
            .encode_with(Some(rem_tok.get_model()), sample, false, false)
            .expect("removed-gap ASCII encode");
        let want = rem_tok
            .encode(sample, false)
            .expect("reference removed-gap encode")
            .get_ids()
            .to_vec();
        assert_eq!(got, want, "removed-gap ids diverged on {sample:?}");
        assert_eq!(CASED_ASCII_UNITS.with(Cell::get), 1);
        assert_eq!(CASED_GENERAL_UNITS.with(Cell::get), 0);
    }
}

#[test]
fn chain_walk_splits_window_long_and_edge_keys() {
    let mut state = 0x5C0F_E000_0000_1257u64;
    let chain_shape = shapes()
        .into_iter()
        .find(|shape| shape.name == "three-splits")
        .expect("three-splits chain shape");
    let tokenizer = tokenizer_of(&chain_shape, &mut state);
    let native = seeded(&tokenizer);

    let encode_and_check = |text: &str| {
        let expected = tokenizer
            .encode(text, false)
            .expect("reference encode")
            .get_ids()
            .to_vec();
        Walks::reset();
        for _ in 0..2 {
            let got = native
                .encode_with(Some(tokenizer.get_model()), text, false, false)
                .expect("native encode");
            assert_eq!(got, expected, "reference ID mismatch on len={}", text.len());
        }
        Walks::counted()
    };

    let hebrew = format!(
        "{} supercalifragilistic hi",
        "שלום עולם בדיקה של טקסט בעברית ".repeat(8)
    );
    let he_counts = encode_and_check(&hebrew);
    assert_eq!(
        (
            he_counts.chain_block_words,
            he_counts.chain_block_non_words,
            he_counts.chain_as_words,
            he_counts.chain_as_ascii,
            he_counts.chain_as_non_words,
        ),
        (0, 0, 0, 0, 2),
        "non-ASCII template prose must run pieces_as::<false> only: {he_counts:?}"
    );
    assert!(
        he_counts.split_hits[Walks::CHAIN] > 0
            && he_counts.split_longs[Walks::CHAIN] > 0
            && he_counts.split_edges[Walks::CHAIN] > 0
            && he_counts.folded_compares[Walks::CHAIN] > 0,
        "non-ASCII template prose must exercise Hit/Long/Edge + folded compare: {he_counts:?}"
    );

    let hello_counts = encode_and_check("hello");
    assert_eq!(
        (
            hello_counts.chain_block_words,
            hello_counts.chain_block_non_words,
            hello_counts.chain_as_words,
            hello_counts.chain_as_ascii,
            hello_counts.chain_as_non_words,
        ),
        (0, 0, 2, 2, 0),
        "short 5-byte ASCII unit must run pieces_as::<true, true> only: {hello_counts:?}"
    );
    let mixed_counts = encode_and_check("hello world caf\u{e9}");
    assert_eq!(
        (
            mixed_counts.chain_block_words,
            mixed_counts.chain_block_non_words,
            mixed_counts.chain_as_words,
            mixed_counts.chain_as_ascii,
            mixed_counts.chain_as_non_words,
        ),
        (0, 0, 2, 0, 0),
        "unit with one non-ASCII byte must take general road: {mixed_counts:?}"
    );
    assert!(
        hello_counts.split_edges[Walks::CHAIN] > 0 && hello_counts.split_hits[Walks::CHAIN] == 0,
        "short 5-byte unit must take Edge via in_window_split: {hello_counts:?}"
    );
    let short_long_counts = encode_and_check("one two supercalifragilistic ok");
    assert_eq!(
        (
            short_long_counts.chain_block_words,
            short_long_counts.chain_block_non_words,
            short_long_counts.chain_as_words,
            short_long_counts.chain_as_non_words,
        ),
        (0, 0, 2, 0),
        "short ASCII unit under block threshold must run pieces_as::<true> only: {short_long_counts:?}"
    );
    assert!(
        short_long_counts.split_hits[Walks::CHAIN] > 0
            && short_long_counts.split_longs[Walks::CHAIN] > 0
            && short_long_counts.split_edges[Walks::CHAIN] > 0
            && short_long_counts.folded_compares[Walks::CHAIN] > 0,
        "short ASCII unit must exercise Hit/Long/Edge via in_window_split: {short_long_counts:?}"
    );

    let late = format!(
        "{}{}",
        "я".repeat(block::SAMPLE / 2),
        "word ".repeat(block::MIN_BYTES)
    );
    assert!(late.len() >= block::SAMPLE);
    let late_counts = encode_and_check(&late);
    assert_eq!(
        (
            late_counts.chain_block_words,
            late_counts.chain_block_non_words,
            late_counts.chain_as_words,
            late_counts.chain_as_non_words,
        ),
        (0, 2, 0, 0),
        "late-ASCII non-word unit must run pieces_by_blocks::<false> once per encode: {late_counts:?}"
    );
    assert!(
        late_counts.split_hits[Walks::CHAIN] > 0
            && late_counts.split_longs[Walks::CHAIN] > 0
            && late_counts.split_edges[Walks::CHAIN] > 0
            && late_counts.folded_compares[Walks::CHAIN] > 0,
        "late-ASCII non-word block unit must exercise Hit/Long/Edge via in_window_split: {late_counts:?}"
    );

    let long_ascii = "Plain words and longer vocabulary runs for block scanning. ".repeat(16);
    let u511_counts = encode_and_check(&long_ascii[..block::MIN_BYTES - 1]);
    assert_eq!(
        (u511_counts.chain_block_words, u511_counts.chain_as_ascii),
        (0, 2),
        "511-byte pure-ASCII unit must take ASCII road: {u511_counts:?}"
    );
    let block_counts = encode_and_check(&long_ascii[..block::MIN_BYTES]);
    assert_eq!(
        (
            block_counts.chain_block_words,
            block_counts.chain_block_non_words,
            block_counts.chain_as_words,
            block_counts.chain_as_ascii,
            block_counts.chain_as_non_words,
        ),
        (2, 0, 0, 0, 0),
        "512-byte ASCII unit must hand off to pieces_by_blocks::<true>: {block_counts:?}"
    );
    assert!(
        block_counts.folded_reads[Walks::CHAIN] > 0
            && block_counts.split_reads[Walks::CHAIN] == 0
            && block_counts.folded_compares[Walks::CHAIN] > 0,
        "block-words chain walk must keep in_window (not in_window_split): {block_counts:?}"
    );
}

/// Builds a regex-splitting `ByteLevel` HuggingFace tokenizer whose vocabulary holds every byte
/// except `0x7F` (ids `0..=255`), so `"ok \x7F"` writes `"ok"` before declining `" \x7F"`.
/// When `unk_in_vocab` is true, `unk_token` is inserted at id `256`; `specials` start at id `257`.
pub(crate) fn byte_level_tokenizer_without_0x7f(
    unk_token: Option<&str>,
    unk_in_vocab: bool,
    specials: &[&str],
) -> tokenizers::Tokenizer {
    use tokenizers::{
        decoders::byte_level::ByteLevel as HfByteLevelDecoder,
        models::bpe::{Merges, Vocab, BPE},
        pre_tokenizers::byte_level::ByteLevel as HfByteLevelPre,
        AddedToken, Tokenizer as HfTokenizer,
    };

    let mut vocab = Vocab::default();
    let mut next_escape = 0x100u32;
    for b in 0u8..=255 {
        let ch = if (b'!'..=b'~').contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b)
        {
            char::from(b)
        } else {
            let c = char::from_u32(next_escape).expect("valid escape scalar");
            next_escape += 1;
            c
        };
        if b != 0x7F {
            vocab.insert(ch.to_string(), u32::from(b));
        }
    }
    if let Some(unk) = unk_token.filter(|_| unk_in_vocab) {
        vocab.insert(unk.to_owned(), 256);
    }
    for (idx, sp) in specials.iter().enumerate() {
        vocab.insert((*sp).to_owned(), 257 + idx as u32);
    }
    let mut builder = BPE::builder().vocab_and_merges(vocab, Merges::new());
    if let Some(unk) = unk_token.filter(|_| unk_in_vocab) {
        builder = builder.unk_token(unk.to_owned());
    }
    let mut bpe = builder.build().expect("byte-level BPE");
    bpe.unk_token = unk_token.map(str::to_owned);
    let mut hf = HfTokenizer::new(bpe);
    hf.with_pre_tokenizer(Some(HfByteLevelPre::new(false, true, true)));
    hf.with_decoder(Some(HfByteLevelDecoder::new(false, true, true)));
    if !specials.is_empty() {
        let added: Vec<AddedToken> = specials
            .iter()
            .map(|sp| AddedToken::from(*sp, true))
            .collect();
        let _ = hf.add_special_tokens(added);
    }
    hf
}

#[test]
fn piece_session_waiting_pieces_clear_on_rollback_at_all_positions() {
    let hf = byte_level_tokenizer_without_0x7f(Some("<unk>"), true, &["<|sp|>"]);
    let mut native = NativeEncoder::from_tokenizer(&hf).unwrap();
    native.misses_wait = true;

    let declining_seg = "ab cd<|sp|>!!!!!!!!!!!!!!!!!!!!\x7F";
    let declining_fallback: Vec<u32> = [
        &[97u32, 98, 32, 99, 100, 257][..],
        &[33u32; 20][..],
        &[256u32][..],
    ]
    .concat();
    let cases: [(&str, [&str; 3], Vec<u32>); 3] = [
        (
            "first",
            [declining_seg, "xy", "zw"],
            [&declining_fallback[..], &[120, 121, 122, 119]].concat(),
        ),
        (
            "middle",
            ["xy", declining_seg, "zw"],
            [&[120, 121][..], &declining_fallback[..], &[122, 119]].concat(),
        ),
        (
            "last",
            ["xy", "zw", declining_seg],
            [&[120, 121, 122, 119][..], &declining_fallback[..]].concat(),
        ),
    ];
    for (pos, segs, want) in cases {
        let mut ids = Vec::with_capacity(64);
        let mut session = native.open_piece_session(64);
        for seg in segs {
            let prefix_len = ids.len();
            if session
                .encode_into(None, seg, true, false, &mut ids)
                .is_err()
            {
                assert_eq!(
                    ids.len(),
                    prefix_len,
                    "added=true else-loop rollback at {pos} must leave prefix intact"
                );
                assert!(
                    native.thread_piece_cache().borrow().waiting.is_empty(),
                    "added=true else-loop rollback at {pos} must clear cache.waiting"
                );
                ids.extend_from_slice(&declining_fallback);
            }
        }
        assert_eq!(ids, want, "added=true else-loop final ids at {pos}");
    }
}

#[test]
fn piece_session_parallel_branch_preserves_added_and_at_start() {
    let mut state = 0x5049_4543_4553_4553u64;
    let shape = sentencepiece_shapes()
        .into_iter()
        .find(|s| s.name == "metaspace-first")
        .expect("metaspace-first shape");
    let hf = sentencepiece_tokenizer(&shape, &mut state);
    let native = seeded(&hf);

    let long_plain = "a ".repeat(40_000);
    let long_added = format!("{}<|strip|> {}", "a ".repeat(20_000), "a ".repeat(20_000));
    assert!(
        native.units(&long_plain, true, false).as_slice().len() >= 2,
        "long_plain must cut into >= 2 units so encode_units takes its parallel branch"
    );
    assert!(
        native.units(&long_added, true, true).as_slice().len() >= 2,
        "long_added must cut into >= 2 units so encode_units takes its parallel branch"
    );

    let plain_start = plain_tokenizer(&hf, true);
    let plain_mid = plain_tokenizer(&hf, false);
    let ref_long_plain_start = plain_start
        .encode(long_plain.as_str(), false)
        .expect("hf plain start")
        .get_ids()
        .to_vec();
    let ref_long_plain_mid = plain_mid
        .encode(long_plain.as_str(), false)
        .expect("hf plain mid")
        .get_ids()
        .to_vec();
    assert_ne!(
        ref_long_plain_start, ref_long_plain_mid,
        "metaspace-first must distinguish at_start=true from at_start=false"
    );
    let ref_long_added_true = hf
        .encode(long_added.as_str(), false)
        .expect("hf added true")
        .get_ids()
        .to_vec();
    let ref_long_added_false = plain_mid
        .encode(long_added.as_str(), false)
        .expect("hf added false")
        .get_ids()
        .to_vec();
    assert_ne!(
        ref_long_added_true, ref_long_added_false,
        "<|strip|> must split when added=true and stay literal text when added=false"
    );

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");
    pool.install(|| {
        assert!(NativeEncoder::worth_the_pool(&long_plain));
        assert!(NativeEncoder::worth_the_pool(&long_added));
        for (label, text, added, at_start, want) in [
            (
                "long_plain_at_start",
                long_plain.as_str(),
                false,
                true,
                &ref_long_plain_start,
            ),
            (
                "long_plain_mid",
                long_plain.as_str(),
                false,
                false,
                &ref_long_plain_mid,
            ),
            (
                "long_added_true",
                long_added.as_str(),
                true,
                true,
                &ref_long_added_true,
            ),
            (
                "long_added_false",
                long_added.as_str(),
                false,
                false,
                &ref_long_added_false,
            ),
        ] {
            let mut ids = Vec::new();
            let mut session = native.open_piece_session(text.len() + 4);
            session
                .encode_into(Some(hf.get_model()), "hi", false, false, &mut ids)
                .expect("warm cache borrow before parallel handoff");
            let prefix = ids.len();
            session
                .encode_into(Some(hf.get_model()), text, added, at_start, &mut ids)
                .expect("parallel encode_into");
            assert_eq!(&ids[prefix..], want.as_slice(), "parallel {label}");
        }
    });

    let short = "hello <|strip|> world";
    for (label, added, at_start, want) in [
        (
            "short_added_start",
            true,
            true,
            hf.encode(short, false).expect("hf").get_ids().to_vec(),
        ),
        (
            "short_plain_start",
            false,
            true,
            plain_start
                .encode(short, false)
                .expect("hf")
                .get_ids()
                .to_vec(),
        ),
        (
            "short_plain_mid",
            false,
            false,
            plain_mid
                .encode(short, false)
                .expect("hf")
                .get_ids()
                .to_vec(),
        ),
    ] {
        let mut ids = Vec::new();
        let mut session = native.open_piece_session(short.len());
        session
            .encode_into(Some(hf.get_model()), short, added, at_start, &mut ids)
            .expect("leaf encode_into");
        assert_eq!(ids, want, "leaf {label}");
    }
}

#[test]
fn piece_session_pool_handoff_releases_inside_guard_at_64kib() {
    let (hf, mut native) = waiting_fixture();
    native.processors = 1;
    let model = hf.get_model();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");
    pool.install(|| {
        for len in [
            PARALLEL_MIN_BYTES - 1,
            PARALLEL_MIN_BYTES,
            PARALLEL_MIN_BYTES + 1,
        ] {
            let text = "a".repeat(len);
            if len == PARALLEL_MIN_BYTES {
                assert!(NativeEncoder::worth_the_pool(&text));
                assert_eq!(
                    native.units(&text, true, false).as_slice().len(),
                    1,
                    "64 KiB plain ASCII qualifies for pool handoff yet stays one unit"
                );
            }
            let mut ids = Vec::new();
            let mut session = native.open_piece_session(len + 16);
            assert_eq!(
                native.inside.load(Ordering::Relaxed),
                0,
                "open_piece_session must not increment inside before first serial piece"
            );
            session
                .encode_into(Some(model), "hi", false, true, &mut ids)
                .expect("warm serial piece");
            assert_eq!(native.inside.load(Ordering::Relaxed), 1);
            session
                .encode_into(Some(model), &text, false, false, &mut ids)
                .expect("boundary piece");
            if len >= PARALLEL_MIN_BYTES {
                assert_eq!(
                    native.inside.load(Ordering::Relaxed),
                    0,
                    "pool handoff must release the session's inside guard (len={len})"
                );
                assert!(
                    native.piece_cache_for_call().last_long.is_none(),
                    "single-thread handoff at len={len} must not see self as contention"
                );
                // Resuming serial work re-acquires the inside guard once.
                session
                    .encode_into(Some(model), "ok", false, false, &mut ids)
                    .expect("resume serial");
                assert_eq!(native.inside.load(Ordering::Relaxed), 1);
            } else {
                assert_eq!(native.inside.load(Ordering::Relaxed), 1);
            }
            drop(session);
            assert_eq!(native.inside.load(Ordering::Relaxed), 0);
        }
    });
}

#[test]
fn piece_session_resume_does_not_repeat_calls_to_read_or_reads_back() {
    // Resuming serial work after a rollback releases the borrow must not decrement
    // `calls_to_read` a second time for the same prompt.
    let hf_dec = byte_level_tokenizer_without_0x7f(Some("<missing>"), false, &[]);
    let dec = NativeEncoder::from_tokenizer(&hf_dec).unwrap();
    dec.piece_cache_for_call().calls_to_read = 5;
    {
        let mut ids = Vec::new();
        let mut session = dec.open_piece_session(128);
        session
            .encode_into(Some(hf_dec.get_model()), "ok", false, true, &mut ids)
            .expect("first serial decrements calls_to_read once");
        assert!(session
            .encode_into(Some(hf_dec.get_model()), "ok \x7F", false, false, &mut ids)
            .is_err());
        session
            .encode_into(Some(hf_dec.get_model()), "ok", false, false, &mut ids)
            .expect("resumed serial must not decrement calls_to_read again");
    }
    assert_eq!(
        dec.piece_cache_for_call().calls_to_read,
        4,
        "calls_to_read must decrement at most once per PieceSession"
    );

    // Resuming serial work after a rollback on a long prompt must release `inside` on rollback,
    // re-acquire it on resume, and not invoke `reads_back` (updating `last_long`) a second time.
    let mut dec_rb = NativeEncoder::from_tokenizer(&hf_dec).unwrap();
    dec_rb.processors = 1;
    {
        let mut ids = Vec::new();
        let mut session = dec_rb.open_piece_session(READ_BACK_MIN_BYTES + 64);
        session
            .encode_into(Some(hf_dec.get_model()), "ok", false, true, &mut ids)
            .expect("first serial clears last_long when uncontended");
        assert!(session
            .encode_into(Some(hf_dec.get_model()), "ok \x7F", false, false, &mut ids)
            .is_err());
        assert_eq!(
            dec_rb.inside.load(Ordering::Relaxed),
            0,
            "rollback must release the contention guard"
        );
        // Simulate another active encoder before resuming serial work on the same session:
        // the guard is re-acquired, while the read-back choice runs only on the first acquisition.
        let _other = Inside(&dec_rb.inside);
        dec_rb.inside.fetch_add(1, Ordering::Relaxed);
        session
            .encode_into(Some(hf_dec.get_model()), "ok", false, false, &mut ids)
            .expect("resumed serial skips second reads_back");
        assert_eq!(
            dec_rb.inside.load(Ordering::Relaxed),
            2,
            "resumed serial encode must re-acquire the contention guard alongside _other"
        );
    }
    assert_eq!(
        dec_rb.inside.load(Ordering::Relaxed),
        0,
        "every contention guard taken by the session must be released on drop"
    );
    assert!(
        dec_rb.piece_cache_for_call().last_long.is_none(),
        "reads_back must run at most once per PieceSession"
    );
}
