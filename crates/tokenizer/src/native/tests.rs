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
/// Three files' split pattern: a letter run with its marks, words joined by
/// single spaces, as one piece.
const JOINED_LETTER_RUNS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";
const CL100K: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DIGITS: &str = r"\p{N}{1,3}";
/// A parse family's punctuation stage: a bracket, or a capturing group of one
/// punctuation character read back at once (a run of it).
const PUNCTUATION_RUNS: &str = r#"[\(\)\[\]\{\}]|([!"\#\$%\&'\*\+,\-\./:;<=>\?\\\^_`\|\~])\1*"#;

/// A line-break stage: runs of `\n` or `\r\n`, each taken whole with the text
/// after it under `MergedWithNext`.
const LINE_BREAK_RUNS: &str = r"(?:\r?\n)+(?!\r?\n)";
const CJK: &str = "[一-龥぀-ゟ゠-ヿ]+";
const DEEPSEEK: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
const CASED: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The clitic group as a letter class with the apostrophe outside it, and
/// possessive runs (`?+`, `++`).
const POSSESSIVE_CLITIC_CLASS: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
/// The same clitic class with greedy runs, a digit cap and a one-space
/// last alternative.
const CLITIC_CLASS: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s";
/// A letter run whose class is written as an alternation of single
/// characters, the joiners as code-point escapes.
const JOINED_LETTERS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The cased template without the clitic group and with one digit at a
/// time.
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The cased template whose number rule cuts a run of the numbers (the
/// decimal digits and the other numerals) into groups of three from its
/// end, the lookahead closed by a negative lookahead over the numbers,
/// and a run of one or two beside it.
const NUMBER_GROUPS: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The digit-grouping split before the cased template: a digit run is cut
/// into groups of three from its end, the first group taking the
/// remainder.
const DIGIT_GROUPS: &str = r"\d{1,3}(?=(?:\d{3})*\b)";
/// The digit stages of a 200k byte-level family, between its `Digits` split
/// and its letter template: a digit run cut into pieces of at most 510 from
/// its end, a piece's first one or two digits cut off when groups of three
/// fill the rest, then groups of three from the piece's start. `\A`, `\z`
/// and `\G` read the bounds of the piece a stage runs over and where the
/// search in it began. Then the family's runs of several scripts.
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
    // Punctuation beyond ASCII, for the `Punctuation` shapes: two code
    // points where the reference's set and the engine's category differ
    // (U+2E43 only in the category, U+166D only in the set).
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

/// Random text from the pool, with added tokens dropped in now and then
/// (whole, and cut so only a prefix of one appears).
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

/// A byte-level BPE over the whole alphabet with merges for the pairs
/// that occur in a corpus of pool text, so pieces really do merge.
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
    // A few longer merges on top of the pairs.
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
    /// Added tokens with `lstrip` / `rstrip`: content, lstrip, rstrip, and
    /// whether the token is special (matched on the raw text; a plain one
    /// is matched after normalization).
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
        // A lone `Removed` split before a `ByteLevel` without its regex: the
        // gaps alone, under the generic walk (the single-stage loop takes a
        // stage whose pieces are its matches). The literal is the space: the
        // stage matches at every space, so the chunking sweeps find their
        // cuts there (a lone stage that never matches at a space leaves a
        // long text one unit).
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
        // The NFC normalizer, the split whose second alternative is the joined
        // letter run (words joined by single spaces as one piece), and the
        // `ByteLevel` without its regex: the chain of a family's files.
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
        // A line-break stage with `MergedWithNext` (each run of line breaks
        // glued to the text after it), the cl100k-style regex, and the
        // `ByteLevel` without its regex: the chain of a code family's files.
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
        // The same chain with a `Digits` split after the map: the
        // merged-with-next stage walks the raw text, the digit stage the
        // byte-level image of each piece.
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
        // `Digits` before the `ByteLevel` with its own regex: every numeric
        // character its own piece, the rest cut by the byte-level pattern.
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
        // NFKC before the `Digits` stage and the `ByteLevel`: compatibility
        // characters spell out first (a circled digit becomes a digit the
        // stage then cuts).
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
        // `Digits` runs, the three anchored digit stages over them, the runs
        // of several scripts, the letter template with its own symbols, and
        // the `ByteLevel` map without its regex.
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
        // `Punctuation` runs, the cased template, the `ByteLevel` map, and a
        // split on ASCII digits after the map (the reference cuts the mapped
        // text, the native path the raw text, at the same places).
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
        // Five `Split` stages before `Digits` and a `ByteLevel` without its
        // regex, the fourth anchored at the end (`\s+$`, a whitespace run
        // that ends its piece): the pieces are cut stage by stage and the
        // anchor reads each piece's end.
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
        // The cased template with the number rule that cuts a run of the
        // numbers into groups of three from its end, and a `ByteLevel`
        // without its regex: a numeral beyond the decimal digits (a
        // superscript, a fraction, a Roman numeral) counts in the run.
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
        // The digit-grouping split before the cased template and a
        // `ByteLevel` without its regex: a digit run is cut into groups of
        // three from its end, the first group taking the remainder, and a
        // run that meets a word character stays whole for the template.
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
        // A literal split with `Removed` first (the first stage of a parse
        // family's chain): its matches are dropped, the pieces on either
        // side of one stay apart through the later stages and the model,
        // and two adjacent matches leave no piece between them. The dash is
        // in the random texts' pool, so the sweeps cut at it.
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
        // A punctuation stage written as a capturing group read back at once
        // (a run of one repeated character), before `Digits` and the
        // `ByteLevel` with its regex: each run is one piece, as the engine
        // cuts it.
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
        // `Digits` in runs before a split and the `ByteLevel`.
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
        // `Punctuation` one character at a time, then the `ByteLevel` with
        // its own regex.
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
        // A `Digits` after the `ByteLevel` map (a `Punctuation` before it):
        // the digits stage runs over the byte-level image, where the map's
        // Latin-1 numerics (six bytes beyond ASCII, inside multi-byte
        // characters too) are numeric, each a piece of its own.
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
        // The same with digit runs, and a split of three digits after them.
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
        // Added tokens with a space inside, matched after normalization
        // (the default of `add_tokens`): a cut at that space would turn
        // the token into pieces.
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
        // Added tokens that take the whitespace beside them (`rstrip`, and
        // `lstrip` with `rstrip`), as the reference's matcher widens them.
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

/// The native encoder of `tokenizer` with its seed read, as the loaders
/// build it.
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

/// A vocabulary without a token for one byte (some files lack one for a
/// byte no text of theirs holds) keeps its merge table: the pieces that
/// hold the byte are the model's, every other piece merges in the table.
#[test]
fn a_byte_without_a_token_leaves_its_pieces_to_the_model() {
    let mut state = 0xB17E_0000_0000_0001u64;
    let shape = &shapes()[0];
    let mut tokenizer = tokenizer_of(shape, &mut state);
    // The vertical tab's token taken out, with every merge that names it
    // (a vocabulary without the byte's token has none).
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
    // Prefix space.
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(QWEN35, SplitDelimiterBehavior::Isolated, false),
        PreTokenizerWrapper::ByteLevel(ByteLevelPreTokenizer::default().add_prefix_space(true)),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        "the pre-tokenizer has no ByteLevel without a prefix space"
    );
    // A normalizer other than NFC or NFKC.
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::NFD(NFD)))
        .expect("normalizer");
    assert_eq!(
        declined(&tokenizer),
        "normalizer NFD (only NFC, NFKC or none)"
    );
    // A split behaviour the path does not reproduce.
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
    // A punctuation behaviour the path does not reproduce.
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        PreTokenizerWrapper::Punctuation(Punctuation::new(SplitDelimiterBehavior::Removed)),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        "Punctuation behavior Some(\"Removed\") (only Isolated or Contiguous)"
    );
    // An added token with single_word; one with lstrip and rstrip is taken.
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
    // A regex outside the subset.
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        split(r"\w+|\s+", SplitDelimiterBehavior::Isolated, false),
        byte_level(false),
    ]))));
    assert_eq!(
        declined(&tokenizer),
        r"a split pattern outside the supported regex subset: \w+|\s+"
    );
    // A pattern anchored to its text in the first stage (a unit of the pool
    // would be its text), and one over more than digits after a stage (the
    // pool's cut check runs it over a window, not over pieces).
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
    // The `\z` that ends a digit-grouping lookahead is an anchor as the bare
    // one is; and an anchored stage after a stage other than `Digits` (a gap
    // of that stage holding digits can end at a unit's end, where the text
    // goes on).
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
    // A two-character lookahead after a class run: it would read past the
    // end of a pool unit where the whole text reads on.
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
    // A post-processor of another kind, and a model that is not BPE.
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
    // No pre-tokenizer at all.
    let mut tokenizer = tokenizer_of(base, &mut state);
    tokenizer.with_pre_tokenizer(None::<PreTokenizerWrapper>);
    assert_eq!(
        declined(&tokenizer),
        "no pre-tokenizer (the path needs a ByteLevel without a prefix space)"
    );
}

/// `NativeEncoder::check_anchors` accepts an anchored digit stage after a
/// `Digits` split because every decimal digit of the engine (`\p{Nd}`,
/// `unicode::DIGIT`, the engine's tables) is numeric to the split
/// (`unicode::STD_NUMERIC`, the toolchain's); the two tables regenerate on
/// different triggers, so the inclusion is pinned here.
#[test]
fn every_engine_decimal_digit_is_numeric() {
    for &(lo, hi) in unicode::DIGIT {
        for code in lo..=hi {
            let c = char::from_u32(code).expect("a scalar value");
            assert!(c.is_numeric(), "U+{code:04X}");
        }
    }
}

/// The `Digits` stage holds exactly what `char::is_numeric` accepts, the
/// reference's test, over every scalar value: the toolchain's numeric set,
/// not the engine's `\p{N}` (another Unicode version); a toolchain bump that
/// widens the set fails here, not in the ids.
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

/// Two numeric characters the regex engine's `\p{N}` table lacks (U+11DE0
/// and U+11DE1, numeric to the toolchain), with a merge across their
/// boundary in the vocabulary: the reference's `Digits` under
/// `individual_digits` cuts between them, so the merge never applies, and
/// the native stage cuts there too.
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
    // The last byte of U+11DE0 and the first byte of U+11DE1, merged.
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

/// The punctuation stage holds exactly the characters the reference's
/// `Punctuation` pre-tokenizer cuts on: every code point of the Basic
/// Multilingual Plane, and both edges of every range of the engine's `\p{P}`
/// table and of the reference's set beyond it (the two sets differ, and the
/// stage follows the reference).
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

/// Added tokens with `lstrip` / `rstrip` take the whitespace beside them, as
/// the reference's matcher widens them: the whitespace is in no id, the
/// whitespace between an `rstrip` token and an `lstrip` token goes to the
/// first, a token at the text's start or end takes what is there, and an
/// unflagged token beside whitespace leaves it to the text.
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

/// A whitespace token under `lstrip` whose match a stripped neighbour's
/// widening took whole emits no id, as the library drops the empty split it
/// makes of it, where the same token standing on its own is one id. Its
/// shape stands apart from the shape set: the random texts hold that
/// character, and the library's own matcher panics on a text where a
/// neighbour's whitespace runs past such a token (a split whose start passes
/// its end), so there is nothing to compare against there; the native path
/// answers, the empty range leaving the matcher's clamp where it was, so a
/// later token's widening reaches into no earlier range.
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
    // The first token's `rstrip` takes all the whitespace, past both em
    // spaces; the library's matcher panics on this text, the native path
    // emits the token and the text after the whitespace.
    assert_eq!(
        native.encode(Some(model), "<|user|>\u{2003} \u{2003}x", false),
        Ok([vec![id("<|user|>")], ids("x")].concat())
    );
}

#[test]
fn compatibility_characters_spell_out_under_nfkc_as_the_library_does() {
    // The NFKC shape on texts NFC leaves as they are: a ligature, fullwidth
    // forms and an ideographic space, a circled digit (a digit after
    // normalization, which the `Digits` stage then cuts), the Kelvin sign
    // and a long s with a dot above (composed again once the s spells out),
    // beside a text in NFKC already, a mark to compose, an added token with
    // a ligature right after it, and the normalized added token in both its
    // spellings next to the raw one (the library spells it `file` at load
    // and matches it on `file` and on the ligature).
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

/// The cut check's three span lists are the calling thread's scratch,
/// apart from its piece cache: they grow at the thread's first search and
/// keep their room through the next, the cut the same, and the search
/// gives the thread no piece cache (a thread is counted when it encodes).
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

/// A window over a long blob under a digit split grows the cut check's
/// lists to thousands of spans; the search gives such lists back once it is
/// done (`CUT_SPANS_KEPT`), and prose regrows them to tens at the next.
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
    // The first candidate past the chunk follows the blob; its window reaches
    // back through the blob, one span per digit and comma.
    let cut = native.stable_cut(&text, PARALLEL_CHUNK_BYTES);
    assert_eq!(cut, Some(prose.len() + blob.len()));
    // The window's list and the one before the candidate grew past the cap
    // and are given back; the one after it (prose) stays within the cap.
    let given_back = room(&native);
    assert!(
        given_back[0] == 0 && given_back[1] == 0 && given_back[2] <= CUT_SPANS_KEPT,
        "{given_back:?}"
    );
    // Prose alone: the lists hold tens of spans and stay.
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
    // `\s+$` reads the end of the text it runs over: a cut for the thread
    // pool would put a false end inside the text, so an end-anchored chain
    // takes no stable cut and a long text is one unit, with the ids of the
    // whole however the caller asks for it.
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

/// A stage after the `ByteLevel` map whose pattern reads beyond printable
/// ASCII (a `Digits`, each digit or each run a piece, with a split of three
/// digits after it in one shape) runs over each piece's byte-level image, as
/// the reference runs it: the Latin-1 numerics the map makes of six bytes
/// beyond ASCII are pieces of their own, inside a multi-byte character too,
/// so a piece is not always a whole character; the native path's ids are
/// the reference's on such texts, serial and pooled, and a long text stays
/// one unit (the cut check reads the raw text).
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
    // The two configurations whose decline rows went with this change, on
    // the direct path now: a regex `Split` after the `ByteLevel` that reads
    // beyond ASCII through the engine's `\p{N}`, and one with the end
    // anchor, where `end_anchored` and `mapped_from` both hold (over the
    // image `$` holds only at an image piece's end: a `\n` is `Ċ` there);
    // then the first again with its pieces dropped (`Removed`) and with its
    // gaps dropped (`Removed` inverted): the image walk skips the dropped
    // span and its raw cursor still advances over it, which in the CJK
    // texts is a byte inside a character.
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

    // A `Digits` after the map with the anchored digit stages after it:
    // `\A`, `\z` and `\G` read the bounds of each image piece (a piece can
    // start with an image numeric outside `Nd`, the `\u{B2}` of `\u{4E32}`).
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
    // The ids alone would not tell a skipped anchored stage from a run one
    // (the pool's merges join no two of the digits `2` to `8`), so the
    // pieces are compared too, as the reference cuts them, in the image's
    // alphabet (a cut inside a three-byte character is no `str`).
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
    // The digit-grouping shape on runs of every length up to twelve beside
    // spaces, letters, punctuation, a mark, an underscore, a joiner and
    // digits of another script, and on a long text of such runs, whole and
    // through the pool.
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
    // The removed-literal shape on texts with the literal between words,
    // twice in a row, at both ends, alone, next to a digit, a line break
    // and an added token, and absent.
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
    // The joined-letter-run shape on texts with words joined by single
    // spaces, two spaces, marks after letters and after a space, digits and
    // punctuation between words, a line break, and an added token.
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

/// A letter run joined by spaces can span the pool's cut candidates, and a
/// window started at one of its joins would read the space by another
/// alternative (` \p{L}` at once; ` ?\p{L}+` after a comma, where the run
/// does not restart), part from the whole text's pieces and approve a cut
/// inside the run; so would a window begun at a space a whitespace run took
/// (the text lands on the letter after it, where the run begins, the window
/// reads ` b` instead), or at a space some other alternative reads after
/// the character before it inside one match (`\p{N}+ ?` takes `1 `,
/// `[^\s\p{L}\p{N}]+ ?` takes `, `, a literal prefix takes `x `, an optional
/// digit or prefix before the space the same; the text lands on the letter
/// after the space the same way): the check starts its
/// window at a space after a character that is neither whitespace, nor one
/// a run reaches the space from, nor one such an alternative reads before a
/// space, and refuses a candidate without one in reach; a pattern without
/// a joined run whose letter run reads an optional space takes the same
/// guarded start. The patterns, the family's, five with such an alternative
/// and the one without a run, on a text that is one run, on prose with a
/// comma, on runs after two spaces and after a line break with a space, on
/// prose joined by a period and two spaces, on lines indented by four
/// spaces, on runs after `1 `, after `, `, after a literal prefix and after
/// an optional one, and on single-spaced words: the pool's units hold the
/// whole text's pieces, and the pool's ids are the serial encode's and the
/// library's.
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

/// A whitespace run of odd length under a fixed-count whitespace alternative
/// (`\s{2}`): the text leaves one space before the letters after the run,
/// which a window begun inside the run at the other parity would not, and a
/// space-led alternative with a lookahead at its end (` a{100}(?!\s)`) reads
/// that space one way inside the text and another at a unit's end. The cut
/// check's window begins where the run begins, as the text's match loop
/// does, so the pool's units hold the text's pieces and the pool's ids are
/// the serial encode's and the library's, under a split that removes its
/// matches as under one that keeps them.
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

/// A whitespace run longer than a chunk before a candidate: the window
/// would begin at the run's start, however far back, and under a
/// whitespace split the check would collect one span per space over it, so
/// the candidate has no window and the search skips it instead; the text,
/// with no other candidate, stays one unit, its pool ids the serial
/// encode's and the library's; a run within a chunk keeps its cut, the
/// window begun at the run's start.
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

/// A stretch without a space longer than a chunk before or after a
/// candidate (line breaks under a whitespace split, digits under a digit
/// split: one piece per byte, one span each in the check): the window
/// would begin at the stretch's start or end at its end, however far, so
/// the candidate has no window and the search skips it instead; the text,
/// with no other candidate, stays one unit, its pool ids the serial
/// encode's and the library's; a stretch within a chunk keeps its cut, the
/// window begun at the space before it.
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

/// A stretch without a space longer than a chunk, followed by prose: the
/// candidates in the first window of prose after it have no window within
/// the reach (their walks back meet the stretch) and would end the search
/// if they counted as rejections, the whole tail one unit; skipped, the
/// search cuts at the first candidate past that window, so the prose keeps
/// its pool cuts, before such a stretch and after it, with the pooled ids
/// the serial encode's and the library's.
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
    // Stacked stages around a cut candidate, each case a chain of splits
    // (the byte level after them) and a text: two isolated stages whose
    // later one begins its match where the earlier one's piece ends (the
    // cut check ran it from the window's start instead); two whose later
    // one splits the earlier one's match on the candidate, where the next
    // unit's first stage begins inside that match (the check read the text
    // before the candidate on its own and nothing from it on); and a
    // dropped match the next unit begins inside the same way.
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

/// When no stage reads a space after a non-whitespace character inside one
/// match (the shape's before-space classes are whitespace alone), the cut
/// check's window starts at the nearest space back that begins a whitespace
/// run, within a chunk of the candidate: a text whose spaces stand further
/// apart than the check's reach keeps its pool cuts, and the pool's ids are
/// the serial encode's and the library's.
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
    // The merged-line-breaks shape on texts with line breaks between words,
    // runs of them, a lone `\r` (no match), breaks at both ends, alone,
    // next to digits, indentation and an added token, and absent.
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
    // The number-grouping rule inside the cased template on runs of the
    // decimal digits of two scripts and of the other numerals, alone and
    // mixed, of every length up to twelve, beside spaces, letters,
    // punctuation, a mark, an underscore and a joiner, whole and through
    // the pool.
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
        // Under a normalizer, one input not in its form sits in the middle
        // of the batch (a mark to compose under either form, a ligature to
        // spell out under NFKC): it is normalized and encoded on the direct
        // path like its neighbors.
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

/// A text long enough for the pool, with spaces, words, digits, CJK and
/// added tokens, so that stable cuts exist and the units are several.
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

/// The anchored digit stages cut digit runs as the library does: runs of
/// every length around the stages' group sizes, in the digits of two scripts
/// and beside the other numbers the `Digits` split takes with them, in one
/// piece; and a long text of such runs on the thread pool, whose units are
/// cut between the first stage's pieces, so a later stage sees the same piece
/// bounds (`\A`, `\z`) and search starts (`\G`) in a unit as in the whole.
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
    // Two pools for the whole test: every thread of each calls at once.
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
            // The third text has a handful of units, which the threads take
            // as their own: fewer than the larger pool has threads. The
            // others have thousands.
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

/// Unit k of a long text is pool thread k's own: a thread takes its own unit
/// before a free one. Thread 0 of a pool of two is held while thread 1 reads
/// both units of a text whose second unit alone is not ASCII: the unit thread
/// 1 read last is the first.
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
    // Thread 1 holds `reading` from before the two meet until it returns or
    // unwinds, and thread 0 waits for it inside its own callback: it can
    // neither take a unit nor outlast a panic of thread 1.
    let (met, reading) = (Barrier::new(2), Mutex::new(()));
    let last_was_ascii = pool.broadcast(|context| {
        if context.index() == 0 {
            met.wait();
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

/// The added-token search through the tokens' prefixes finds what the
/// automaton's unanchored leftmost-longest search finds: the same ranges and
/// the same tokens, on texts made of the tokens, their prefixes, other text
/// and characters sharing a token's first bytes; for a set of one first byte
/// (the automaton's own search), one with `/t` (the split search, from a
/// text's second lone slash on), one of two first bytes with the common one
/// last (`ed`), one whose token holds two places of the search past its
/// start (`aaaab`: the automaton's own search again), one with a token in
/// fullwidth bars among `<` tokens (the chain shape), one of tokens beyond
/// ASCII only,
/// one with more than three first bytes (tab and newline runs, `<`, `[` and
/// runs of a mark beyond ASCII), one whose prefixes stand whole (every
/// token shorter than the prefix length), one the library declines as it
/// stands (one-byte tab and newline tokens among twenty-two prefixes: the
/// tokens' five first bytes stand in), two sets of added words whose
/// prefixes would be under the floor (they keep the automaton's search),
/// and one cut to thirteen-byte prefixes for the narrow searcher.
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
    // Sets of added words: the prefixes that fit are one byte (70 words with
    // distinct two-byte prefixes) or two bytes (60 pairs sharing one), under
    // the floor, so both keep the automaton's own search.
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
    // A set the library declines as it stands (one-byte tab and newline
    // tokens among twenty-two prefixes): the tokens' five first bytes stand
    // in, and the anchored automaton decides at each.
    let tags: Vec<String> = (0..16).map(|i| format!("<u{i}>")).collect();
    let declined: Vec<&str> = ["\t", "\t\t", "\n", "\n\n", "[b]", "\u{2581}\u{2581}"]
        .into_iter()
        .chain(tags.iter().map(String::as_str))
        .collect();
    // A set cut to thirteen-byte prefixes for the narrow searcher: a hit
    // names its token less closely, and the anchored automaton still decides.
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
        }
    }
}

/// Forty-one added tokens, most fenced in fullwidth bars: twenty-one
/// distinct prefixes of thirteen bytes, forty-one of sixteen.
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

/// The prefixes an added-token set is searched by: the longest of at most
/// thirty-two when they keep eight bytes or more (the library then takes
/// its narrow searcher), else the longest of at most sixty-four.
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
    // Forty-one prefixes of sixteen bytes, twenty-one of thirteen: cut to
    // the narrow searcher's count.
    assert_eq!(chosen(bar_fenced_calls()), Some((21, 13)));
    // Thirty-two prefixes of sixteen bytes fit as they stand; a
    // thirty-third cuts them to the fifteen bytes that five share.
    let reserved = |count: usize| -> Vec<String> {
        (0..count)
            .map(|i| format!("<|reserved_tok{}{}|>", letter(i / 8), i % 8))
            .collect()
    };
    assert_eq!(chosen(reserved(32)), Some((32, 16)));
    assert_eq!(chosen(reserved(33)), Some((5, 15)));
    // Forty prefixes that only seven bytes would bring under thirty-two:
    // too short to name a token, so the wide searcher keeps all sixteen.
    let tools: Vec<String> = (0..40)
        .map(|i| format!("<tool_{}{}_and_a_long_tail>", i % 10, letter(i / 10)))
        .collect();
    assert_eq!(chosen(tools), Some((40, 16)));
    // Seventy words with distinct two-byte prefixes: nothing of three
    // bytes fits, and the set keeps the automaton's own search.
    let words: Vec<String> = (0..70)
        .map(|i| format!("{}{}ing", letter(i % 26), letter(i / 26)))
        .collect();
    assert_eq!(chosen(words), None);
}

/// An added token matched after normalization whose inner space is the
/// first cut candidate past the chunk size: it comes out as a unit of its
/// own before any cut, so the pooled ids are the one-piece ids.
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
    // No candidate before the token (letters only), the token's space as
    // the first candidate past the chunk size, then text enough for cuts.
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

/// A stretch without a cut candidate (a table of numbers: spaces before
/// digits, never before a letter) longer than two chunks, then prose: the
/// search goes on past the stretch and the prose is chunked.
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
        // An end-anchored chain takes no cut, nor does one with a stage over
        // the byte-level image: the text stays one unit (see
        // `an_end_anchored_chain_keeps_a_long_text_whole` and
        // `a_stage_after_the_byte_level_reads_the_image`).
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
    // One all-ASCII unit that opens as short pieces: the lean scan leaves it
    // at a piece's end and the encoder hands the rest to the block pass.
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

/// The letters-only split of the Qwen2 family, under which a combining
/// mark (`\p{M}`) starts a new piece; the Qwen3.5-family files carry
/// [`QWEN35`], whose `[\p{L}\p{M}]+` keeps a letter and its marks together.
const LETTERS_ONLY: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A byte-level BPE that learned `letter` and `marks` byte by byte and
/// then their merge, the way a vocabulary that keeps letters and marks
/// together holds a cluster: the letter, the marks and the cluster are
/// tokens, and the cluster is reached only from the other two.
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

/// An NFC byte-level tokenizer over `model` with one split `pattern`.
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

/// The pieces the native pre-tokenizer cuts `text` into.
fn native_pieces(native: &NativeEncoder, text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    native.staged_pieces(text, |piece| pieces.push(piece.to_owned()));
    pieces
}

/// A letter followed by its combining `marks` is one piece under a split
/// that admits marks, and so one token when the vocabulary has it, and two
/// pieces and two tokens under the letters-only split: the native path
/// follows the file's pattern either way and gives `tokenizers`' ids on
/// the cluster and on `sentence`.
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
    // A special token (matched on the raw text) whose last letter would
    // compose with a mark after it, and a token matched after normalization
    // whose last letter would too.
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
        // "e" + combining acute composes under NFC.
        "Cafe\u{301}",
        // Marks reorder, then compose.
        "a\u{323}\u{301}",
        // Hangul jamo compose into a syllable.
        "\u{1100}\u{1161}",
        "\u{AC00}\u{11A8}",
        // Thai marks reorder.
        "ก\u{E48}\u{E38}",
        // A mark right after a raw token: cut first, the mark stays alone.
        "e<|im_start|>\u{301}x",
        "USER\u{301} and Cafe\u{301}<|im_end|>\u{301}",
        // A raw token that is not special.
        "\u{1100}<tool_call>\u{1161}",
        // A token matched after normalization: found after a composed
        // letter, not found when the mark composes with its last letter.
        "e\u{301}foo bar",
        "foo bar\u{301}",
        "e\u{301}foo bar\u{301} and foo bar",
    ];
    let refused = [
        // Text in NFC, then the first stretch that is not: inside the first
        // gap, inside a later gap that starts at an ASCII letter, at an
        // ideograph or at another character, after a raw token that starts
        // the text, and with gaps after it.
        "plain words in NFC and Cafe\u{301}<|im_end|>e\u{301}",
        "plain words in NFC<|im_end|>Cafe\u{301} and e\u{301}",
        "ab<|im_end|>Cafe\u{301} and more plain words after it, e\u{301}",
        "ab<|im_end|>\u{6F22}\u{5B57} and Cafe\u{301}, then more plain words",
        "ab<|im_end|>\u{436}\u{436} and Cafe\u{301}, then more plain words",
        "ab<|im_end|>\u{301} and Cafe\u{301}<|im_start|>e\u{301}<|im_end|>",
        // Gaps in NFC before the one that holds the first stretch that is
        // not: each ends at a raw token, after ASCII, an ideograph or
        // another character, or at a token that is not ASCII.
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
    // The ids are those of the normalized text.
    assert_eq!(
        native.encode(Some(model), "Cafe\u{301}", false),
        native.encode(Some(model), "Caf\u{E9}", false)
    );
    // The raw token is cut before normalization: a mark after it never
    // composes with its last letter (normalizing the whole text first
    // would turn "USER" + acute into "USEŔ" and lose the token).
    let ids = native
        .encode(Some(model), "USER\u{301}", false)
        .expect("ids");
    assert_eq!(ids.first(), Some(&user));
    // The token matched after normalization sees the normalized gap: the
    // composed last letter is no longer its spelling.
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
    // Gaps between raw tokens in NFC and out of it, in every order, so
    // that the first stretch not in NFC falls in the first gap or in a
    // later one: the ids are the reference's whichever way each gap is
    // read.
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
        // The gaps of the text, cut at the leftmost raw token each time,
        // and the first of them not in NFC. A text the check refuses whole
        // can have every gap in NFC (a mark after a raw token composes
        // with the token's last letter in the unsplit text): it counts as
        // neither kind.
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
    // Both kinds are read: texts whose first gap is not in NFC, and texts
    // with a gap in NFC before the first one that is not.
    assert!(
        in_the_first_gap >= 500 && in_a_later_gap >= 500,
        "{in_the_first_gap} not in NFC in the first gap, {in_a_later_gap} in a later one"
    );
}

#[test]
fn marks_and_compositions_newer_than_the_library_tables_read_as_the_library_does() {
    // `tokenizers` normalizes with the Unicode 9.0 tables: a mark they do
    // not know is a starter to them, which blocks a composition across it,
    // and a pair they do not know never composes. A newer crate's tables
    // compose both, and the ids would be those of other bytes.
    let mut state = 0x7A7A_6B6B_5C5C_4D4Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = NativeEncoder::from_tokenizer(&tokenizer).expect("native path");
    let model = tokenizer.get_model();
    for text in [
        // A letter, a mark from Unicode 14 (U+0899, combining class 220 in
        // the current tables), an acute: the current tables compose the
        // acute with the letter across the mark.
        "a\u{899}\u{301}",
        // The same with marks from Unicode 10 and 14 (U+1DF9, U+1DFA).
        "a\u{1DF9}\u{301}",
        "a\u{1DFA}\u{323}",
        // Pairs the current tables compose into one Unicode 16 character
        // (Kirat Rai, Gurung Khema, Tulu-Tigalari).
        "\u{16D63}\u{16D67}",
        "\u{1611E}\u{1611E}",
        "\u{11382}\u{113C9}",
        // Where both tables agree: a mark of class 230 blocks the acute in
        // both, and an acute right after the letter composes in both.
        "a\u{898}\u{301}",
        "a\u{301}\u{899}",
        // In a prompt, next to a raw added token.
        "<|im_start|>user\nCafe\u{301} a\u{899}\u{301} \u{16D63}\u{16D67}<|im_end|>\n",
    ] {
        let reference = tokenizer.encode(text, false).expect("encode");
        let ids = native
            .encode(Some(model), text, false)
            .unwrap_or_else(|fallback| panic!("{text:?} declined as {fallback:?}"));
        assert_eq!(ids, reference.get_ids(), "{text:?}");
    }
    // The ids are those of the text's own bytes, not of the composed form.
    assert_ne!(
        native.encode(Some(model), "a\u{899}\u{301}", false),
        native.encode(Some(model), "\u{E1}\u{899}", false)
    );
}

#[test]
fn the_normalization_check_and_copy_read_every_stretch_as_the_library_does() {
    // The stretch-wise check and copy against the library's crate run over
    // the whole text, on texts that put non-ASCII runs at the start, at the
    // end, right after one ASCII character, across the eight-byte steps of
    // the scan, next to each other, and nowhere; for NFKC, compatibility
    // characters among them (a ligature, a fullwidth letter and comma, the
    // Kelvin sign, a long s with a dot above that composes again once the
    // s spells out, a circled digit).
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
    // The shapes by name: ASCII alone, a run at the start, a mark after a
    // letter it composes with or not, the letter at an eight-byte step, a
    // run already in NFC next to one that is not.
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
        // Ideographs: a mark after one composes with nothing, a kana or a
        // syllable after one composes as it would alone, runs at the edges.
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
    // A model that marks the end of a word: the table declines the model,
    // the path stays, and its misses take the model's own merge.
    let mut state = 0x1212_3434_5656_7878u64;
    let shape = &shapes()[0];
    let mut tokenizer = tokenizer_of(shape, &mut state);
    let table = bytes_char();
    let mut vocab = Vocab::default();
    let mut alphabet: Vec<char> = table.to_vec();
    alphabet.sort_unstable();
    for ch in alphabet {
        // The word-final form too, so the model keeps a word's last
        // character and the merges below fire inside the longer words.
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
    // A model that marks the end of a word: the table declines it, the
    // model merges every piece.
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
    // A vocabulary without the character for byte 0x7F whose `unk_token`
    // is not in it either: `tokenizers` fails such a piece, and so does
    // this path, once the pieces before it have been tokenized.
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
    // The model of `a_piece_the_model_declines_is_reported_after_the_work`:
    // no character for byte 0x7F and no `unk_token` in the vocabulary.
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
    // The count applies to the direct path: with the v1 feature on, the
    // shape's split pattern is one the pipeline declines today.
    assert_eq!(ours.encode_path(), EncodePath::Native);
    let declined = |stats: &[EncodeFallbacks; 1]| {
        stats
            .iter()
            .find(|s| s.reason == "piece_declined")
            .map_or(0, |s| s.encodes)
    };
    let before = declined(&encode_fallbacks());
    for text in ["plain text\u{7F}", "\u{7F}", "a\u{7F}b"] {
        // The piece fails the `tokenizers` encode too: the error is its.
        assert!(ours.encode(text, false).is_err(), "{text:?}");
        assert!(reference.encode(text, false).is_err(), "{text:?}");
    }
    // Three inputs left the direct path here; other tests may add theirs.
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
    // `\p{N}*` matches empty between letters, and the engine splits there.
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
    // Each thread that encodes gets its own cache, held by the encoder
    // rather than by the thread, so a removed tokenizer frees all of them.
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

/// The raw bytes a vocabulary entry stands for, back through the byte-level
/// alphabet; `None` for an entry with a character outside it.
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

/// The seed with what the walk proves of the merges holds what the seed
/// without it holds, entry for entry: a proven entry is seeded with its own
/// id, which the merge of its bytes gives too. Under `ignore_merges` the
/// walk is not run.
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

/// A load walks the file's merges once where they are in learned order, and
/// only there: the merges are taken out of the file's read before the model
/// that holds the read moves into the built tokenizer. A reversed list, a
/// list under `ignore_merges` and a model with merge dropout (which gets no
/// seed) are not walked at all. A walked load seeds each entry with the ids
/// `tokenizers` encodes it to: its own id where the merges form it, the
/// merge of its bytes where an earlier merge cuts across it. (The v1
/// pipeline, behind its feature, takes these files before the direct
/// encoder.)
#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_load_walks_merges_in_learned_order_and_no_others() {
    // `listed`: `byte_fallback` written before the vocabulary, which is in
    // id order: the section's read lists it and builds no model, and the
    // loader builds one of the read's merges (the branch that takes the
    // merges before that model replaces the read). Else the model is built
    // as the section is read, the vocabulary in id order or not.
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
        // The vocabulary before the merges, as files write them: the read
        // resolves the merges to ids as it meets them.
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
        // A model with merge dropout has no merge table on this path.
        assert_eq!(native.merges.is_some(), dropout.is_none_or(|p| p == 0.0));
        let walks = native
            .merges
            .as_ref()
            .map_or(0, |table| table.walks.load(Ordering::Relaxed));
        if walks > 0 {
            let reference = tokenizers::Tokenizer::from_file(&path).expect("the library loads it");
            let (mut whole, mut split) = (0, 0);
            // Two letters or more: a single letter is its byte's token,
            // seeded with its own id whatever the merges form.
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

/// A vocabulary that gives one id two spellings is not walked: the seed
/// reads a proven id's spelling back by id, and that could be the alias,
/// which would take the product's id instead of the merge of its own bytes.
/// Each alias (two letters no merge joins) on the first 40 products encodes
/// to its two letters' ids, as in `tokenizers`; the model reads either
/// spelling back for an aliased id, so the file is loaded five times. The
/// test compares encoded ids, so it fails without the dense gate whether or
/// not debug assertions are on (with them, the seed's check panics first).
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

/// How a generated sentencepiece file departs from a trainer's.
#[cfg(not(feature = "tokenizers-v1"))]
#[derive(Clone, Copy, Debug)]
enum SentencepieceFile {
    /// Merges in learned order, the vocabulary in id order.
    Learned,
    /// The vocabulary written out of id order (the model is built as the
    /// section is read rather than listed).
    Unlisted,
    /// The merges reversed.
    Reversed,
    /// The merges shuffled.
    Shuffled,
    /// Earlier pairs listed again at the end (the table keeps a pair at its
    /// later rank).
    Relisted,
    /// A second merge for an entry an earlier merge forms (`x` + `yz` for
    /// `xy` + `z`).
    TwoMerges,
    /// Entries no merge forms, among them spellings of merged halves.
    Unreachable,
    /// A second spelling on the id of a merge's product.
    AliasOnProduct,
    /// A second spelling on the id of a character's token.
    AliasOnCharacter,
    /// Ids with holes and one past the vocabulary's length.
    Holes,
}

/// A sentencepiece-style file: byte tokens, the marker and the characters
/// of a random marked text as tokens (but `BYTE_FALLBACK_CHARS`, which fall
/// back to their bytes), merges learned over that text (each joins two
/// neighbors of the text as merged so far), then `kind`'s departure. The
/// Llama class's pipeline. Returns the file, its vocabulary and its merges.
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

/// A Llama-class sentencepiece `tokenizer.json` with the given vocabulary
/// entries and merges.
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

/// A sentencepiece file's load walks the merges on a dense vocabulary with
/// one spelling an id and every id below its length, and on no other (an
/// alias on a product or on a character's token, or holes). For every dense
/// kind, every entry is seeded with the ids main's road seeds it with (the
/// merge of its characters over the table, read from the library's model of
/// the same file), every proven entry is seeded as itself on main's road,
/// and a list in learned order proves some. For alias and hole kinds, no
/// walk runs and representative encoded ids match the library's model.
/// `count` files a departure.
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
                // Not walked: the load runs main's seed. Compare encoded ids
                // against the library rather than reverse-lookup seed entries
                // (an aliased id has two spellings).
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
            // What the load's walk proves of the file's merges: each proven
            // entry is seeded as itself on main's road too, and a list in
            // learned order proves some.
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
                    // A proven entry past the key's length is not seeded.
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

/// The sentencepiece load walks the merges from exactly `WHOLE_SAMPLE` merges
/// on and declines below it (`WHOLE_SAMPLE - 1`); at each boundary length the
/// seeded table equals the unwalked seed.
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

/// The byte-level alphabet as vocabulary entries: each byte's character
/// under its byte as id.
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

/// `count` merges learned over a stream of a few letters, in learned order.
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

/// The sentencepiece seed holds every short vocabulary entry with the ids
/// the model gives it (the pass merges the entry's symbols over the
/// character-symbol table instead of asking the model), and nothing else.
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
        // Every synthetic entry is space-free and at most 15 raw bytes, so
        // the key takes them all: the seeded count is the vocabulary's.
        assert_eq!(seeded, tokenizer.get_vocab_size(false), "{}", shape.name);
    }
}

#[test]
fn an_entry_the_merges_do_not_reach_is_seeded_as_the_model_tokenizes_it() {
    // The vocabulary has "xyz" but the merges make only "xy": the model
    // tokenizes its own entry as two ids under the merges and as itself under
    // `ignore_merges`; the seed holds what the model gives, either way, and
    // so does the encode.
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
    // The vocabulary has "abcdef" and no merge reaches it: the model
    // tokenizes its own entry as six ids, more than a table's entry holds
    // inline, so the seed keeps them in its spill. A thread's table cannot
    // take that entry as a copy (the spill is the seed's own): the ids go
    // through the insert into the thread's spill, and the second encode
    // reads them from there.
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
    // The seed reads the ids `0..vocab_size`: with "xy" at 300 and "xyz" at
    // 301 in a vocabulary of 258 entries both lie beyond it, so the seed does
    // not cover the short entries and the whole-piece lookup of
    // `ignore_merges` stays on; "xyz" is then its own entry, as the model
    // says, where the lookup skipped would give the merge's two ids.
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

/// The first slot of `piece` in a seed table of `slots` slots.
fn first_slot(piece: &str, slots: usize) -> usize {
    let key = ShortPieceKey::of(piece.as_bytes()).expect("a short piece");
    ShortPieceTable::hash_of(key) as usize & (slots - 1)
}

/// A byte-level BPE whose entries are the 256 byte characters, then "xy"
/// (its one merge), then `words`, each at the next id, that gives a whole
/// entry its own id (`ignore_merges`); and its native encoder, seeded.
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
    // Every id of `0..vocab_size` is an entry, but "xyz" comes after
    // `PROBE_SLOTS - 1` entries with its first slot in the table the seed
    // grows into: its insert would make a run of `PROBE_SLOTS` taken slots,
    // so the seed refuses it and does not cover the short entries. The
    // whole-piece lookup of `ignore_merges` stays on and "xyz" is its own
    // entry, where the lookup skipped would give the merge's two ids.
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
    // The entries longer than a key bring the vocabulary to a size that
    // lets the seed grow to 4,096 slots, where the pass takes every short
    // entry: two runs of 520 pieces, 2,048 slots apart. The short entries
    // then fit in 2,048 slots, and the table made anew there stores them in
    // slot order with both runs on one first slot: the last pieces of the
    // second would make a run of `PROBE_SLOTS` taken slots and are refused.
    // The seed holds fewer entries than the pass took, so it does not cover
    // the short entries, and the last piece is its own entry by the
    // whole-piece lookup.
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
    // A 20-byte entry the merges never build lies past the seed's keys: the
    // whole-piece lookup of `ignore_merges` finds it, and the filter over
    // the long entries, built from the bytes the pass read back from the
    // alphabet, must admit the bytes the piece arrives with. A 20-byte piece
    // that is no entry merges (to its bytes here: no merge reaches it).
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
    // As above with the long entry at 301, past the 258 ids the seed's pass
    // reads: the pass did not read every entry, so there is no filter and
    // the lookup stays for long pieces as for short ones.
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
    // The encoder is built over a model with `ignore_merges` on, so its seed
    // holds "xyz" as the entry's own id; the encode then runs over a copy of
    // the model with `ignore_merges` off, which merges "xyz" into two ids.
    // A vocabulary word is answered by the seed (the entry's id), a piece the
    // vocabulary lacks by the model; both land in the thread's packed tier.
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

/// A byte-level encoder for the tests of the waiting pieces: "xy" is an
/// entry the one merge reaches (one id from the seed), "ab" an entry no
/// merge reaches (the seed holds the two ids the model gives it), and "xyq"
/// is no entry (merged into two ids).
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

/// Probes the thread's table for `piece`, a piece it does not hold, and
/// hands the miss to `NativeEncoder::seeded`, as the probe of a piece does.
fn miss(native: &NativeEncoder, piece: &[u8], ids: &mut Vec<u32>, cache: &mut PieceCache) -> bool {
    let key = ShortPieceKey::of(piece).expect("a short piece");
    let vacancy = cache.packed.lookup(key, ids).expect("a miss");
    native.seeded(vacancy, ids, cache)
}

/// A miss close behind another takes a hole of one id and waits; the answer
/// writes the seed's id into the hole, and the thread's table has learned
/// the piece.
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

/// An answer that is not one id moves the ids behind its own hole and
/// leaves the holes before it where they are: the seed's two ids of an
/// entry no merge reaches, and the two ids of a merged piece.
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

/// A piece met twice while it waits takes its ids at both holes: the later
/// hole's answer is learned, and the earlier hole reads it from the
/// thread's table, so the piece is merged once.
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

/// A piece the seed holds that is met twice while it waits is learned once:
/// the later hole's answer takes the vacancy, and the earlier hole's copy
/// reads it directly from that slot with no `keep` and no insert.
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

/// Waiting duplicates (both seeded and merged) read directly from their
/// vacancy slot without probing `seed` or `cache.packed` a second time, and
/// non-seeded first misses whose vacancy slot is still empty skip re-probing
/// `cache.packed` as well.
#[test]
fn waiting_duplicates_and_empty_vacancies_skip_reprobing() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");

    // 1. Seeded duplicate: ["xy", "q", "xy"] -> seed probed twice (not 3x),
    //    packed probed 0x inside answer_waiting, 0 probing inserts.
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

    // 2. Non-seeded duplicate + first miss: ["xyq", "ab", "xyq"] ->
    //    packed probed 0x inside answer_waiting; seed probed 2x (not 3x).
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

/// A batch of one waiting piece answers a seeded piece, an unseeded piece,
/// and a piece whose slot was already filled by an earlier batch without
/// running a multi-piece prefetch or re-probing `cache.packed`.
#[test]
fn waiting_batch_of_one_answers_seeded_unseeded_and_earlier_cached_piece() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();

    // 1. Batch of one seeded piece: answered and kept without packed.probe.
    let mut ids = vec![7];
    cache.last_miss = 0;
    assert!(miss(&native, b"xy", &mut ids, &mut cache));
    assert_eq!(cache.waiting.len(), 1);
    cache.packed.reset_probe_counts();
    native.answer_waiting(&mut ids, &mut cache);
    assert_eq!(ids, [7, id("xy")]);
    assert_eq!(cache.packed.probe_count(), 0);
    assert_eq!(cache.packed.probed_inserts, 0);

    // 2. Batch of one unseeded piece: merged and stored without packed.probe.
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

    // 3. Batch of one reusing the saved vacancy from step 2: answered from
    //    VacancyState::Hit without seed or packed probe (proves step 2 stored it).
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

/// A clear while a displaced vacancy waits forces re-probing in
/// `answer_waiting`, so the entry lands on its key's probe path instead of
/// at an off-path slot past an empty home slot.
#[test]
fn clear_while_waiting_forces_reprobe_of_displaced_vacancy() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mask = cache.packed.slots() - 1;

    // Find two distinct non-seeded pieces with the same home slot.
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

    // Queue `b` while `a` occupies their shared home slot: `b`'s vacancy is
    // displaced past home, then clear the table while `b` is still waiting.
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

/// Two distinct waiting pieces whose home slot (and, where found, 7-bit tag)
/// collide in `cache.packed` take `VacancyState::Other` on the colliding
/// entry and re-probe instead of returning the wrong cached entry.
#[test]
fn waiting_slot_collision_reprobes_instead_of_returning_wrong_entry() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    let mask = cache.packed.slots() - 1;

    // Find two distinct non-seeded pieces with the exact same home slot AND
    // the exact same 7-bit tag in the 64-slot table (so even a tag-only check
    // without key equality would return the wrong entry!).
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

/// When `cache.packed` grows mid-batch (changing `mask`), earlier waiting
/// pieces carry stale vacancies from the smaller table and must fall back
/// through `VacancyState::Other` to re-probe the grown table accurately.
#[test]
fn waiting_batch_across_table_growth_reprobes_after_mask_change() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let mut cache = native.thread_piece_cache().borrow_mut();
    assert_eq!(cache.packed.slots(), 64);

    // Fill 47 of 64 slots (one below 64 * 3 / 4 = 48 fill bound), so the first
    // insert in the batch fits at 64 slots and the second triggers `grow()`.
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

/// [`run_fits`] must require an empty slot within eight slots on BOTH sides
/// for its fast path: a run of [`PROBE_SLOTS`] - 1 taken slots on one side
/// alone (with the opposite neighbor empty) must still be refused.
#[test]
fn run_fits_refuses_one_sided_full_run_when_other_side_is_empty() {
    let slots = 4_096;
    let mask = slots - 1;
    let slot = 2_048;

    // Right side has PROBE_SLOTS - 1 taken slots; left neighbor is empty.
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

    // Left side has PROBE_SLOTS - 1 taken slots; right neighbor is empty.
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

/// The answers of one group that are not one id wait in the scratch list
/// for the one pass, each with its own ids: a piece merged after the seed
/// gave the two ids of a later hole is placed and learned with its own.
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

/// An answer of no id closes its hole, and the other pieces take their ids
/// where they belong. No encoder that waits gives such an answer (its table
/// has a token for every byte): here the merge table is taken away.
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

/// A thread at its share clears its table when it learns a piece. The
/// pieces that still wait are answered all the same: each asks the table as
/// it is at its own answer.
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

/// A miss far behind the last one stands alone: the seed answers it where
/// it is met and nothing waits; a piece the seed does not hold is left to
/// the slow call, with no hole. The miss close behind it waits.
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

/// A miss far behind the last one, while pieces wait, waits with them and
/// has them all answered there, itself the last of them.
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

/// As many pieces as are answered together are answered at the last of
/// them, and the answer gives each piece the ids the model gives it.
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

/// The waiting pieces are answered with no model at hand, so a miss waits
/// only where the table merges every short piece. Where it lacks a byte's
/// token, and where `ignore_merges` keeps the whole-piece lookup (a
/// vocabulary with gaps in its ids), a miss close behind another takes no
/// hole: it is left to the slow call, which has the model.
#[test]
fn a_miss_does_not_wait_where_a_short_piece_may_need_the_model() {
    for (gone, ignore_merges) in [(Some(0x0B), false), (None, true)] {
        let mut vocab = Vocab::default();
        for (id, c) in bytes_char().iter().enumerate() {
            if Some(id) != gone {
                vocab.insert(c.to_string(), id as u32);
            }
        }
        // Beyond the ids the seed reads: the seed does not hold it.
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

/// A young thread's close miss waits. A thread whose table has outgrown its
/// reservation has its misses answered where they are met, however close
/// together they come.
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

/// A thread whose table is past [`ASK_AHEAD_SLOTS`] holds the pieces of a
/// unit cut by blocks and answers them [`ASK_AHEAD`] at a time, in the
/// order they were cut, also where the lean scan hands the rest of a unit
/// over: new text and the same text read again take the library's ids.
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
    // All ASCII: the lean scan leaves it to the block pass at a piece's end.
    let handed = "let x = a[1]; // one, two\n".repeat(64);
    // Stretches of ASCII, so the unit is cut by blocks; not all ASCII, so
    // the lean scan does not take it.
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
    // Both texts reach the block pass, or no piece is held.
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

/// `callers` threads have called `native`, none of them a thread of a pool.
fn callers_join(native: &NativeEncoder, callers: usize) {
    native.threads.store(callers, Ordering::Relaxed);
    native.callers.store(callers, Ordering::Relaxed);
}

/// A thread that has cleared its table asks what the threads have merged
/// before it merges a piece: its miss waits however far behind the last
/// one it falls, takes the learned ids and keeps the piece in its own
/// table. A thread that has not cleared merges the piece and asks nothing.
#[test]
fn a_thread_that_has_cleared_takes_what_the_threads_have_merged() {
    let (tokenizer, native) = waiting_fixture();
    let model = tokenizer.get_model();
    let id = |token: &str| model.token_to_id(token).expect("a token");
    let key = ShortPieceKey::of(b"xyq").expect("key");
    // Ids no merge gives tell the learned table's answer from a merge.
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
    // Cleared, but too few threads call: as a young thread.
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

    // Next batch after the clear (`answered_clears == clears`): reaches the
    // learned table through `VacancyState::Empty` -> seed miss -> `fresh_vacancy`
    // without re-probing `cache.packed`.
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

/// What a thread that has cleared has to merge it tells the learned table;
/// what the seed answered is the seed's and is not told.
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

/// A thread keeps its whole share while fewer than `LEARNED_FROM_THREADS`
/// threads call and a quarter of it from then on, whether it has cleared
/// or not; only a thread that has cleared shares what it merges.
/// The learned table is made at the first ask, for twice what the threads
/// that have encoded by then keep themselves, and threads that join later
/// share it as it was made.
#[test]
fn a_thread_keeps_a_quarter_of_its_share_once_enough_threads_call() {
    let (_, native) = waiting_fixture();
    assert_eq!(native.piece_cache_for_call().share, PIECE_CACHE_CAPACITY);
    // Enough threads: a quarter, for a thread that has not cleared too.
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

/// Only a miss that waits asks the learned table. The sentencepiece path
/// waits by its own rule on a far seed with `misses_wait` off, so its threads
/// do not share; a byte-level table that lacks a byte's token does not wait.
/// However many threads call, each keeps its whole share, one that has
/// cleared merges for itself and encodes as it did, and no learned table is
/// made.
#[test]
fn a_thread_keeps_its_whole_share_where_no_miss_asks_the_learned_table() {
    let mut state = 0x5EED_5EED_5EED_5EEDu64;
    let sentencepiece = sentencepiece_tokenizer(&sentencepiece_shapes()[0], &mut state);
    // A byte-level vocabulary with no token for the vertical tab.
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

/// A long text has the thread's table read back only when the one before
/// it started longer ago than that one is given to encode, and within the
/// band: not the first, not one that follows at once, not one after a rest.
/// A long text is noted for the next one only while more threads are
/// inside a long text than there are processors, and it leaves the count
/// when it returns.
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

/// Threads that share at one time encode as a young thread does: sixteen
/// threads encode the same texts of many distinct pieces through a learned
/// table small enough that every part of it fills and is set down while
/// they read it and write to it. Each clears before every text, and a text
/// holds fewer pieces than the asks a thread judges (`ASKS_JUDGED`), so no
/// thread rests and each tells the table all it merges.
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
    // 64 entries a part: the pieces of the texts fill each many times over.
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

/// The ids of a text do not depend on who merged its pieces: a thread that
/// has cleared encodes it as it did before, the first time, when it tells
/// the learned table what it merges, and the second, when it is told.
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

/// A thread the learned table does not answer rests, though the table takes
/// what the thread tells it: after the asks it judges it shares no more and
/// encodes as a young thread does; it asks again once it has merged
/// `ASKS_RESTED` pieces by itself, and at once after a clear.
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
    // No ask is of use: the table holds none of the words, and takes them.
    assert_eq!(encode(&few), young.0);
    assert!(!native.piece_cache_for_call().shares, "the thread rests");
    assert_eq!(encode(&many), young.1);
    assert!(native.piece_cache_for_call().shares, "it asks again");
    assert_eq!(encode(&again), young.2);
    assert!(!native.piece_cache_for_call().shares, "it rests again");
    clear();
    assert!(native.piece_cache_for_call().shares, "a clear ends a rest");
}

/// A thread rests where the learned table answers under one ask in two, and
/// not where it answers more: of words the table holds and words nobody has
/// merged, one held in three rests the thread and two in three do not.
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
    // Three words for each ask a thread judges: `held` of every three are
    // of the words from 20,000 on, the others of those from `new` on.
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
    // The table holds the words from 20,000 on: a thread that clears before
    // it has asked `ASKS_JUDGED` times judges nothing and tells all it
    // merges.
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

/// The threads of a pool, which encode the cuts of a caller's long text, do
/// not count toward `LEARNED_FROM_THREADS`: behind one caller a pool of any
/// width leaves the encoder as it was, the whole share and nothing shared.
/// The eighth thread that calls turns the rule on, for the threads of the
/// pool too.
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
    // This thread calls with a text it encodes itself, so it is counted,
    // and every thread of the pool encodes for it.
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
    // Seven more threads call, each alive until all of them have: a thread
    // that had ended could hand its place to the next.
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

/// Nor is a caller counted whose every text is long enough to be cut for
/// the pool: the pool's threads take the piece caches and the caller takes
/// none. Eight such callers at one time leave the encoder as it was: no
/// caller is counted, no learned table is made, and each of them gets the
/// ids one thread gets.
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
    // The pool's threads encoded every cut and took the piece caches.
    assert!(native.threads.load(Ordering::Relaxed) > 0);
    assert_eq!(native.callers.load(Ordering::Relaxed), 0);
    assert!(native.learned.get().is_none(), "no table is made");
}

/// A waiting piece is merged under its own flag, not the flag of the unit
/// being encoded when its answer comes, and that unit's flag is as it was.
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

/// Distinct words for distinct `i`: distinct pieces.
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
    // The encoder counts 4,096 threads already, as a gateway with many
    // runtime and blocking threads would: each thread's share is a thousand
    // pieces, which its 15,000 distinct words exceed many times over.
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
                // On this thread, not the pool: the test is about the
                // caches the encoding threads hold.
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
    // Every thread joined before any table grew, so none has more slots
    // than its share takes.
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

/// A thread's packed table starts with the fewest slots, grows with the
/// distinct pieces the thread meets up to its share, and is cut back to the
/// slots of a smaller share (threads joined since it grew) when it is
/// cleared.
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
    // More distinct pieces than the bound of 16,384 the cache had (a text of
    // 32k tokens cleared it on every pass), fewer than the share: the table
    // grows to the slots they take and keeps every one of them.
    let text: String = (0..20_000).map(|i| format!(" {}", word(i))).collect();
    native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    let (slots, len) = packed(&mut native);
    assert!(len >= 20_000, "{len}");
    assert!(len < PIECE_CACHE_CAPACITY, "{len}");
    assert_eq!(slots, ShortPieceTable::slots_for(len));
    assert!(slots < ShortPieceTable::slots_for(PIECE_CACHE_CAPACITY));
    // Threads join (the share falls to a fifth of the entries held): the
    // clear at the next piece makes the table anew for the new share, and
    // the thread's pieces are answered as before.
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

/// At the full share a thread counts its packed table by its slots, apart
/// from its wide table and its map: it keeps a share of packed pieces and
/// one more, at the start of a call and when it learns the next. Under a
/// share cut for more threads the one count over the three tiers clears
/// them, as it did.
#[test]
fn a_thread_at_the_full_share_counts_its_packed_table_by_its_slots() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let model = tokenizer.get_model();
    // The threads counted, and the clears of a thread that holds a share of
    // packed pieces and one more, and learns the next.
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

/// A thread's second call reads the merge table through; its first does
/// not, unless its text has `READ_AT_ONCE_BYTES`.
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

/// A load's rehearsal encodes on a cache of its own (the loading thread,
/// which may never encode, counts toward no thread's share), and its read
/// of the merge table stands in for the loading thread's own while it is
/// fresh, and for no other thread's.
#[test]
fn a_rehearsal_reads_for_the_loading_thread_and_makes_no_cache_of_it() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let tokenizer = tokenizer_of(&shapes()[0], &mut state);
    let model = tokenizer.get_model();
    let mut native = seeded(&tokenizer);
    native.rehearse(Some(model));
    assert_eq!(native.threads.load(Ordering::Relaxed), 0);
    // The load's stamp an hour ahead: fresh whatever the pace of the test.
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

/// A thread whose share fell (threads joined) since it last read it is
/// within the new share from the start of its next encode call, with no
/// miss in that call.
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
    // Threads join: the share falls below what this thread holds, which it
    // keeps until its next encode.
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert!(share < 20_000, "{share}");
    assert!(entries(&mut native) >= 20_000);
    // The next encode call, of pieces the thread has all met, starts within
    // the share and answers as before.
    let after = native
        .encode_with(Some(model), &head, false, false)
        .expect("ids");
    assert_eq!(after, before);
    let held = entries(&mut native);
    assert!(held <= share, "{held} <= {share}");
}

/// A thread's packed table grown for an earlier share keeps its slots
/// through a clear at the bound; once the share fell below them (threads
/// joined) the thread's next encode call cuts the table back to the slots
/// of the share, entries within it or not.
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
    // Threads join: the share falls below the entries, and the clear at the
    // start of the next call keeps the slots, which still serve the share.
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
    // More threads join: the entries are within the new share, the slots are
    // not; the next call makes the table anew for the share.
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

/// A thread's map of the 16-to-64-byte pieces grown for an earlier share
/// keeps its buckets through a clear at the bound (the map's own clear
/// keeps the allocation); once the share fell below half its capacity
/// (threads joined) the thread's next encode call makes the map anew for
/// the share, entries within it or not.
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
    // Pieces of 21 bytes (a space and twenty letters): the map tier.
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
    // Threads join: the share falls below the entries; the clear at the
    // start of the next call keeps the buckets, which still serve the share.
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
    // More threads join: the entries are within the new share, the buckets
    // are more than twice it; the next call makes the map anew for the share.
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

/// `len` letters, distinct for distinct `i`: one piece of `len` bytes
/// under the byte-level split (letters only, no space). The padding is
/// a letter `word` never uses, so no two differ only in where it starts.
fn letters(len: usize, i: u32) -> String {
    let mut text = word(i);
    while text.len() < len {
        text.push('X');
    }
    text
}

/// What the long tier accounts for one entry.
fn long_entry_bytes(piece: &[u8], ids: &[u32]) -> usize {
    LONG_PIECE_ENTRY_BYTES + piece.len() + size_of_val(ids)
}

/// How many distinct long pieces of 80 bytes take more than `share` bytes
/// of the long tier whatever their ids are: an entry takes at least its
/// piece and its slot.
fn long_pieces_past(share: usize) -> u32 {
    u32::try_from(share / (LONG_PIECE_ENTRY_BYTES + 80) + 1).expect("a count of pieces")
}

/// That many distinct long pieces of 80 bytes, one a line.
fn long_lines(pieces: u32) -> String {
    (0..pieces)
        .map(|i| format!("{}\n", letters(80, i)))
        .collect()
}

/// A piece of 16 to 32 bytes is kept in the wide table when its ids fit an
/// entry and in the map when they do not: every first sight stores the piece
/// in one of the two, and a second encode reads the same ids.
#[test]
fn pieces_of_sixteen_to_thirty_two_bytes_are_kept_by_their_id_count() {
    // A model whose merges build `abcdefgh` whole: a piece of that word
    // repeated has an id for every eight bytes.
    let tokenizer = split_tokenizer(QWEN35, cluster_model("abcd", "efgh"));
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    let (mut fit, mut over) = (0, 0);
    let mut text = String::new();
    // Pieces that fit an entry: the word two to four times over, and up to
    // four letters no merge holds after it. Pieces that do not: letters
    // with a padding no merge holds, an id a byte.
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
        // Newlines split the pieces.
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

/// A thread's wide table grown for an earlier share keeps its slots through
/// the clear of a share they still serve and gives them back at the
/// thread's next encode once the share takes fewer (threads joined), as its
/// packed table is cut back and its map made anew.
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
    // Sixteen thousand pieces of 20 bytes, stored as first sights store them.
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
    // Threads join: the entries pass the share, whose slots these still are;
    // the clear at the start of the next call keeps them.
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
    // More threads join: the share takes fewer slots; the next call gives
    // the table's back.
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

/// A thread at a steady share keeps its pieces from one encode to the next
/// while its wide table grows: the table stops at the share's slots, so the
/// next call finds nothing to cut back (a table grown by four past them had
/// every count-bounded tier cleared at each call).
#[test]
fn a_wide_table_grows_within_the_share_and_keeps_the_threads_pieces() {
    let mut state = 0x5EED_0F5E_A7ED_CAFEu64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let mut native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    // 4,095 threads counted before this one, whose first encode makes them
    // 4,096: a share of 1,024 pieces, whose slots are 2,048.
    native.threads.store(4_095, Ordering::Relaxed);
    let share = native.piece_cache_share();
    assert_eq!((share, WidePieceTable::slots_for(share)), (1_024, 2_048));
    let text = " a b c";
    let before = native
        .encode_with(Some(model), text, false, false)
        .expect("ids");
    // Nine hundred pieces, stored as first sights store them: past the 768
    // at which a table of 1,024 slots grows.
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
    // Newlines split the words without joining a space to them.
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
    // The second encode is answered from the cache: the same ids, and
    // the cache as it was.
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
    // Distinct long pieces worth more than the share of a thread that
    // encodes alone, which is the whole bound of a thread.
    let words = long_pieces_past(LONG_PIECE_BYTES_CAPACITY);
    // On this thread, not the pool: the test reads this thread's cache.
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

/// A thread's long tier holds a text whose long pieces take more than
/// 2 MiB, the bound before `LONG_PIECE_BYTES_CAPACITY` grew, and less than
/// the 8 MiB it is now: one pass keeps every piece, and a second pass
/// finds each in the cache, so it adds nothing (a long piece that misses
/// is added to `long_bytes` when it is kept). The sizes are written out
/// here, where the other tests of the tier take theirs from the constants.
#[test]
fn a_text_of_two_to_eight_mebibytes_of_long_pieces_is_cached_whole() {
    let mut state = 0x6B6B_8A8A_A9A9_C8C8u64;
    let shape = &shapes()[0];
    let tokenizer = tokenizer_of(shape, &mut state);
    let native = seeded(&tokenizer);
    let model = tokenizer.get_model();
    // More than 2 MiB whatever the ids are, and under 8 MiB even were
    // every byte of a piece an id (432 bytes an entry then).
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
    // On this thread, not the pool: the test reads this thread's cache.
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

/// The two bounds of the long tier, by their constants: a thread's share is
/// `LONG_PIECE_BYTES_CAPACITY` while the total holds that for every thread
/// that encodes, and more threads share `LONG_PIECE_BYTES_TOTAL`, all of it
/// and never more among them.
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

/// A thread among more threads than hold the full bound each stays within
/// its share of the total, which is under the bound of a thread.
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
    // On this thread, not the pool: the test reads this thread's cache.
    native
        .encode_with(Some(model), &long_lines(words), false, false)
        .expect("ids");
    // This thread counts from its first encode on: the share it kept to
    // is the total among one thread more.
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

/// A thread's long tier grown under an earlier share keeps its map's slots
/// through an eviction at the bound (four times the share at most); once
/// the share fell below a quarter of what the tier holds (threads joined)
/// the thread's next encode call makes the tier anew.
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
    // On this thread, not the pool: the test reads this thread's cache.
    native
        .encode_with(Some(model), &text, false, false)
        .expect("ids");
    let share = native.long_piece_bytes_share();
    let grown = held(&native);
    assert!(grown <= 4 * share, "{grown} for a share of {share}");
    // Threads join: the share falls far below a quarter of what the tier
    // holds (its slots alone are more); the next call makes the tier anew,
    // the ids as before.
    native.threads.store(1_024, Ordering::Relaxed);
    let share = native.long_piece_bytes_share();
    assert!(grown > 4 * share, "{grown} for a share of {share}");
    // A call that meets no long piece: only the check at the call's start
    // can make the tier anew (a miss would, through the eviction).
    native.encode(Some(model), &word(1), false).expect("ids");
    let kept = held(&native);
    assert!(kept <= 4 * share, "{kept} for a share of {share}");
    assert_eq!(
        native.encode(Some(model), &head, false).expect("ids"),
        before
    );
}

/// A long tier made anew for a smaller share keeps what the calls after
/// it add: the check at a call's start counts the entries and the empty
/// slots, and a clear in place would have kept a map grown under the wider
/// share to just under the bound, over it again with its first entries
/// back and emptied at every call.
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
    // On this thread, not the pool: the test reads this thread's cache.
    native
        .encode_with(Some(model), &fill, false, false)
        .expect("ids");
    let (_, slots, grown) = long(&native);
    // Threads join until four times the share is just above the map's
    // slots: the tier holds more than that, and a clear in place would keep
    // the slots and leave the share's payload no room under the bound.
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
    // The text's pieces are within the share. One more long piece, then the
    // text again: the tier keeps the text's entries through both calls (a
    // clear would take them, and the text's pieces would miss) and adds the
    // one.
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
    // Marks the quick check cannot vouch for, on text that is already in
    // NFC: a Bengali vowel sign, a Devanagari nukta (its composition is
    // excluded), an acute on a letter with no precomposed form, a lone
    // Hangul trailing consonant, a prompt in Thai and Hindi.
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
    // Not in NFC: composition or reordering changes the text; the path
    // normalizes it and the ids are those `tokenizers` gives.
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

/// `post_processor` built from a single template and its special tokens.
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
    // A token before and one after; the byte-level processor in front of
    // a template, the form the Llama-3-class files carry; a special token
    // standing for two ids.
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
        // The pooled encode frames the whole result once.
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
        // The plain encode of a segment never frames.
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
    // The frame the file reader of `tokenizers` takes as it is but the
    // library's builder would refuse: the body dropped, the body twice, a
    // second sequence, a token outside the map.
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
    // A template after one with special-token pieces: the library hands
    // that one's pieces to the next unmerged (two take its pair template,
    // three hit a `todo!()` in `TemplateProcessing::process_encodings`),
    // whether the next adds ids or not, and a piece with an empty id list
    // is a piece too; a template of `$A` alone passes one encoding through
    // and may come before one that adds.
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
    // A sequence inside a sequence, and a member of another kind.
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
    // The shapes taken: the Llama-3-class form, and a pair template that
    // is never read.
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
    // U+4000 is E4 80 80, U+9FFF is E9 BF BF; U+3FFF (E3 BF BF) and U+A000
    // (EA 80 80) are outside, as are the kana under E3 and the Hangul
    // syllables under EA..=ED. A continuation byte never starts a run.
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
    // The stretches of a mixed text: settled runs on their own, the ASCII
    // character before a run of other characters kept with it.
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
    // Every code point of U+4000..=U+9FFF, read from the tables the native
    // path normalizes with: combining class 0, no canonical and no
    // compatibility decomposition, the quick check's Yes (so not the second
    // element of any composition: those are the quick check's Maybe, by its
    // definition), and no composition with any possible second element
    // after it. The candidate second elements are every code point the
    // quick check calls Maybe; three known compositions outside the range
    // show the walk sees them; the counts are asserted at the end.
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
    // The counts of the walk: the range, the crate's Maybe set (Unicode 9.0
    // tables), and no composition between them.
    assert_eq!(walked, 0x6000);
    assert_eq!(seconds.len(), 110);
    assert_eq!(compositions, 0);
}

#[test]
fn an_ascii_free_line_splits_into_its_pieces_in_one_pass() {
    // Chinese prose with full-width punctuation and no ASCII at all: every
    // mark is a checked stretch on its own and every run of ideographs a
    // settled one. `checked_run` ends at the first ASCII or ideograph lead
    // byte; scanning the whole non-ASCII run first and trimming it to the
    // first ideograph read the rest of the line again for every mark.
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
    // The full-width comma spells as "," under NFKC: the line is not in that
    // form, and the ideograph runs around every comma are copied as they are.
    assert!(!is_normalized(&line, Normalizer::Nfkc));
    assert_eq!(
        normalize(&line, Normalizer::Nfkc, None).as_ref(),
        line.replace('，', ",")
    );
    // The checked run ends at an ideograph, at an ASCII byte, or at the end.
    assert_eq!(checked_run("，漢".as_bytes()), 3);
    assert_eq!(checked_run("，。、漢字".as_bytes()), 9);
    assert_eq!(checked_run("，。x".as_bytes()), 6);
    assert_eq!(checked_run("，。".as_bytes()), 6);
    assert_eq!(checked_run("x".as_bytes()), 0);
}

/// A tiktoken vocabulary over the pool: the 256 bytes and `merges` tokens
/// learnt from a corpus by the byte-pair rule (the most frequent adjacent
/// pair inside a word becomes the next token), the byte tokens ranked
/// first or, as in a file whose byte tokens are not its first lines, last.
fn tiktoken_ranks(state: &mut u64, merges: usize, bytes_last: bool) -> FxHashMap<Vec<u8>, u32> {
    tiktoken_ranks_of(&random_text(state, 6000, &[]), merges, bytes_last)
}

/// [`tiktoken_ranks`] learnt from `corpus`.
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

/// A tiktoken vocabulary rides the direct path as the file's own encoder
/// encodes it: the Kimi template with the byte tokens first and last, and
/// the cl100k template; special tokens cut out of the raw text (`encode`)
/// or read as text (`encode_plain`); random text of every pool character
/// with the specials sprinkled in, short, and long enough for the thread
/// pool; against `tiktoken_rs::CoreBPE` over the same ranks.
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

/// The Kimi template on the direct path cuts shaped text as the file's own
/// encoder does. The direct path reads the template's matches by the scanner
/// of the cased template behind its opening run; the file's encoder runs the
/// pattern itself. The vocabulary is learnt from text of the same parts, so
/// tokens span the edges the template cuts at (an ideograph and the letter,
/// the digit or the mark beside it, a radical and the punctuation beside
/// it): a piece cut elsewhere merges to other ids. The parts are every class
/// the template tells apart: ideographs of the plane and above it, the Han
/// characters that are no letters (iteration marks, numerals, radicals),
/// kana and CJK punctuation, letter runs of every case structure with
/// marks, digits, white space and line ends, punctuation, the clitics in
/// both cases, and those side by side, with the special tokens among them,
/// whole and cut. One text in sixteen is encoded again cut at every
/// character, from the start and to the end, and one is long enough for
/// the thread pool.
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
                // Whole, or cut so that only a prefix of it stands.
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

/// Characters of the pool the sentencepiece vocabulary below has no token
/// for: they fall to their bytes' tokens.
const BYTE_FALLBACK_CHARS: &[char] = &['😀', '👍', '\u{1F3FD}', 'Ω', 'ǅ', '\u{0}', '\u{7F}'];

/// Added tokens of the sentencepiece shapes: one matched on the raw text,
/// one after normalization.
const SENTENCEPIECE_ADDED: &[(&str, bool)] = &[("<think>", false), ("[note]", true)];

/// A sentencepiece-style BPE with byte fallback: `<unk>`, the sentinels,
/// the 256 byte tokens, the word marker, one token per other character of
/// the pool but [`BYTE_FALLBACK_CHARS`], and merges for the pairs of a
/// corpus of pool text with its spaces as markers (as a trainer leaves
/// them), so pieces merge and the marker merges with the words it starts;
/// one merge joins a word to the marker after it, so a token spans a word
/// boundary.
fn sentencepiece_model(state: &mut u64) -> BPE {
    sentencepiece_model_with(state, true)
}

/// [`sentencepiece_model`] with or without the tab's byte token (`<0x09>`;
/// the tab itself stays a token, as every other pool character is).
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

/// The pipelines of the byte-fallback families: the marker by a `Replace`
/// normalizer with the no-op `Split` behind it (the Gemma class) or alone,
/// or by the Llama class's `Metaspace` under each prepend scheme.
struct SentencepieceShape {
    name: &'static str,
    replace: bool,
    /// The `Replace` as the one step of a `Sequence`, as some files write it.
    sequence: bool,
    split: bool,
    metaspace: Option<PrependScheme>,
    /// A `Prepend` of the marker before the `Replace`, in a `Sequence`: the
    /// legacy conversion's shape.
    prepend: bool,
    /// The post-processor frames the ids with `<s>`.
    bos: bool,
    /// The vocabulary holds the tab's byte token (`<0x09>`); without it
    /// the tab, a token of its own, never falls back to the byte.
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
        // The `Replace` shape over a vocabulary without the tab's byte
        // token: the tab is a token of its own, so the fallback never
        // spells its byte.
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
            // A sentinel that takes the whitespace on both sides, raw (so
            // it stays native on every shape): the sweeps match it after a
            // space and before one, and place the marker after it.
            AddedToken::from("<|strip|>", true)
                .lstrip(true)
                .rstrip(true),
        ])
        .expect("special tokens");
    // Under the `Prepend` an added token matched after normalization is
    // declined: that shape takes the raw ones alone.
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

/// The spellings [`random_text`] drops into a text of a sentencepiece shape.
fn sentencepiece_added() -> Vec<&'static str> {
    ["<s>", "</s>", "<|strip|>"]
        .into_iter()
        .chain(SENTENCEPIECE_ADDED.iter().map(|(s, _)| *s))
        .collect()
}

/// The plain tokenizer the segment encode falls back to: the pipeline
/// without its added vocabulary, and after a control under `Metaspace`
/// `First` the scheme `Never` (as `huggingface` builds it).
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

/// A byte-level vocabulary whose file sets `byte_fallback` keeps the
/// byte-level path: the shape decides, not the flag.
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
            // Texts that start with a space, a marker or an added token read
            // the prepend rule.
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
                // Again, from the thread's piece cache.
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

/// A sentencepiece miss of a young thread close behind another waits only on
/// a far seed (`NEAR_SEED_SLOTS`): there it takes a hole and is answered from
/// its character symbols; on the near seed it is answered where it is met.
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
            // A unit with no cut (the byte token `<0x11>` bridges `1` to `1`),
            // long enough for the walk that encodes the marker's piece first.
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
            // An empty segment: no marker, as `tokenizers` drops the empty
            // split before its pre-tokenizer.
            assert_eq!(
                native.encode_plain(Some(model), "", at_start),
                Ok(Vec::new()),
                "{}: empty (at_start {at_start})",
                shape.name
            );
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
                    Ok(expected),
                    "{}: {text:?} (at_start {at_start})",
                    shape.name
                );
            }
        }
    }
}

/// A long text of a sentencepiece shape encodes the same on the pool as in
/// one piece: the chunks after the first get no word marker under any
/// scheme, and the cuts between them cross no merge.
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

/// The walk tests the pairs of a text 64 at a time: under every alignment
/// of the text to those blocks the pieces end at its cuts, the cut between
/// the last pair of a block and the first of the next too.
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

/// Asserts that `chars` merges the raw `piece` to the ids `model` gives the
/// piece in the vocabulary's form (each space the word marker), and that
/// `CharSymbols::merge` gives that form the same ids.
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

/// A piece the sentencepiece path merges is read from its raw text, a space
/// as the word marker: its ids are those the model gives its text in the
/// vocabulary's form, and those `CharSymbols::merge` gives that text, over
/// fixed pieces (an empty one, spaces alone, a marker of its own, a tab and
/// a newline beside a space, and four spaces that are not U+0020, which stay
/// themselves) and random pieces, every third led by a marker. The random
/// pieces are checked to hold spaces, tabs, newlines and characters that
/// fall back to their bytes.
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

/// The raw merge agrees with the model on byte-fallback vocabularies a file
/// may hold though no trainer writes them, each built in memory: one with no
/// token for the bare marker (the marker falls back to its bytes), one with
/// a space token and tokens that hold a space (no space reaches the merge),
/// one with holes in its ids and an id past its length, and one whose
/// character `q` shares its id with `\u{e9}`. The alias is on a token no
/// merge takes; an alias on a merge's token is not covered here.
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
    // The digit-grouping lookahead parses, but its word boundary reads the
    // Hugging Face engine's word class, not the one the file's own encoder
    // reads (`1234²` would cut apart).
    assert_eq!(
        declined(&ranks, r"\d{1,3}(?=(?:\d{3})*\b)|[a-z]+|\s", &[]),
        r"a split pattern with the digit-grouping lookahead, whose word boundary the file's own encoder reads with another word class: \d{1,3}(?=(?:\d{3})*\b)|[a-z]+|\s"
    );
    // The anchors parse, but this path's one stage runs over a unit of the
    // pool as over the text between two specials.
    assert_eq!(
        declined(&ranks, r"\A[a-z]+|\G\d{3}|\s", &[]),
        r"a split pattern anchored to its text (\A, \z or \G): \A[a-z]+|\G\d{3}|\s"
    );
    assert_eq!(
        declined(&ranks, r"\d(?=\d{3}+\z)|[a-z]+|\s", &[]),
        r"a split pattern anchored to its text (\A, \z or \G): \d(?=\d{3}+\z)|[a-z]+|\s"
    );
    // A `+` after a bare interval inside the lookahead: a repeat of the
    // interval to the tokenizers engine, a possessive mark to this file's
    // own; the grouped repeat means the same to both and stays.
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

/// The texts of the fixture tree the repository's fixture tests read, when
/// `BELLWETHER_FIXTURES` names an unpacked one: the reference text of every
/// render and parse case (`<model>/render/*.jsonl`, `<model>/parse/*.jsonl`).
/// Empty without the variable, so the tests that read them hold the scanners
/// against the fuzz inputs alone; with it, a tree that cannot be read, a line
/// that is not a JSON case or a tree without texts fails the test instead of
/// passing it on the fuzz inputs alone.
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

/// How many fuzz inputs the scanner differentials draw: `SCANNER_FUZZ_ROUNDS`
/// when set (the long runs are opt-in; it must be a count), else three
/// thousand.
fn fuzz_rounds() -> usize {
    std::env::var("SCANNER_FUZZ_ROUNDS").map_or(3000, |rounds| {
        rounds
            .parse()
            .unwrap_or_else(|e| panic!("SCANNER_FUZZ_ROUNDS={rounds}: not a count: {e}"))
    })
}

/// A random code point: ASCII a quarter of the time, the Basic Multilingual
/// Plane half of it, any plane the rest.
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

/// A fuzz input for the scanners: pool text, random code points of every
/// plane, or a window of a fixture text with one character changed.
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

/// The pieces of `stages` applied in turn by their match ranges, as byte
/// ranges: the walk the encoder made before the scanners.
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

/// Holds the scanner of each of `patterns` against the pattern's program:
/// the same match ranges on every fixture text, on the fuzz inputs and on
/// three all-ASCII forms of each fuzz input.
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
                // Where the lean scan left, the block pass reads the rest,
                // as the encoder does.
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
            // Nearly every fuzz text holds a character beyond ASCII, so the
            // all-ASCII walk gets texts of its own: the text's ASCII
            // characters, and those with each one repeated up to twelve
            // times, which makes letter runs and space runs longer than the
            // eight bytes the lean scan tests in line.
            let ascii: String = text.chars().filter(char::is_ascii).collect();
            check(&ascii);
            let runs: String = ascii
                .chars()
                .flat_map(|c| std::iter::repeat_n(c, 1 + pseudo_random(&mut state) as usize % 12))
                .collect();
            check(&runs);
            // Long enough that the lean scan may leave for the block pass
            // anywhere in its head (`block::MIN_BYTES` bytes past `block::HEAD`).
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
    // The walk over a pipeline's stages reaches this scanner, the pattern's
    // iterator does not: it is held against the program through its own.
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

/// The walk cuts a pipeline that holds the byte-level split, which it
/// matches by the scanner, as the same stages cut it by their programs: the
/// same final pieces on every fixture text and fuzz input, and the same
/// pieces over the image where stages follow the map. Two pipelines hold a
/// split of the same form whose classes leave characters to no alternative,
/// its matches kept and removed: there the walk owes the text between two
/// matches and after the last.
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
    // The byte-fallback shape whose vocabulary lacks the tab's byte token:
    // the tab is a token of its own, so a tab anywhere (alone, in runs,
    // beside words, spaces, characters that fall back to their bytes and
    // added tokens) encodes to the same ids, serial and pooled, and a long
    // text as one unit.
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
    // A normalizer other than the Replace.
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::NFC(NFC)))
        .expect("normalizer");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with a normalizer other than Replace(space, marker), alone \
         or after Prepend(marker), or none"
    );
    // The Replace in a Sequence with another step: the one-step sequence and
    // the Prepend of the marker before the Replace are the sequences the
    // path takes; another step, another prepended text or the two steps in
    // the other order are not.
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
    // A pre-tokenizer under the Prepend, and an added token matched after it.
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
    // Neither the Replace nor a Metaspace.
    let mut tokenizer = sentencepiece_tokenizer(&shapes[1], &mut state);
    tokenizer
        .with_normalizer(None::<NormalizerWrapper>)
        .expect("normalizer");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with neither a Replace normalizer nor a Metaspace \
         pre-tokenizer"
    );
    // A Metaspace that splits, and one under the Replace.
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
    // A Split on something else behind the Replace.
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
    // An added token with a space, matched after the Replace.
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .add_tokens([AddedToken::from("end of text", false).normalized(true)])
        .expect("added token");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with an added token matched after the Replace normalizer \
         that holds a space or the word marker, or takes the whitespace beside it"
    );
    // A token that takes the whitespace beside it, matched after the Replace:
    // its strip would take a raw space the reference sees as the marker.
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .add_tokens([AddedToken::from("<x>", false).normalized(true).rstrip(true)])
        .expect("added token");
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with an added token matched after the Replace normalizer \
         that holds a space or the word marker, or takes the whitespace beside it"
    );
    // The same tokens under Metaspace are matched on the same text either
    // way, the normalized `<x>` with its strip among them.
    let mut tokenizer = sentencepiece_tokenizer(&shapes[2], &mut state);
    tokenizer
        .add_tokens([
            AddedToken::from("end of text", false).normalized(true),
            AddedToken::from("<x>", false).normalized(true).rstrip(true),
        ])
        .expect("added tokens");
    assert!(NativeEncoder::from_tokenizer(&tokenizer).is_ok());
    // A raw token that strips is matched on the raw text on both sides.
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    tokenizer
        .add_tokens([AddedToken::from("<x>", true).rstrip(true)])
        .expect("added token");
    assert!(NativeEncoder::from_tokenizer(&tokenizer).is_ok());
    // ignore_merges.
    let mut tokenizer = sentencepiece_tokenizer(&shapes[0], &mut state);
    let mut model = sentencepiece_model(&mut state);
    model.ignore_merges = true;
    tokenizer.with_model(model);
    assert_eq!(
        declined(&tokenizer),
        "a byte-fallback vocabulary with ignore_merges (the whole text is looked up)"
    );
    // A byte token missing, and a token that spells one inside it.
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
    // The tab's byte token missing: the tab as a token of its own never
    // falls back, so the path stays; without the tab token, or for a byte
    // beyond ASCII (inside any character that is no token), it declines.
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
    // A spelling anywhere in a token declines: at its start, its end, after
    // a `<` or a `<0` that starts none, in lower-case hex, cut short, and a
    // `<0x` with no digits; a token that holds `<` and `<0` but no `<0x`
    // stays, as does a byte token's spelling in the other case (`<0X41>`).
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
        // The walk that notes `<0` bridges every pair of the token, those
        // after the note too: a kept token has no cut inside it.
        let chars = CharSymbols::from_model(tokenizer.get_model(), Marker::Never, None)
            .expect("the path takes it");
        assert!(
            (1..token.len()).all(|p| !chars.cuts_at(token.as_bytes(), p)),
            "{token:?}"
        );
    }
}

/// A piece no vocabulary token cuts can be the whole text: the thread's
/// scratch list of initial symbols grows to it for the merge and is handed
/// back afterwards, so a thread keeps `MERGE_SCRATCH_SYMBOLS` of scratch,
/// not the longest piece it ever met.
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
    // Every adjacent pair of bytes of the text is in a vocabulary token, so
    // the text is one piece, merged on this thread.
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

/// Every SentencePiece raw-merge road that can grow the scratch vector past
/// `MERGE_SCRATCH_SYMBOLS` shrinks it back when the vocabulary carries the
/// word marker (`merge_raw_non_ascii`, `merge_raw_ascii_or_mixed_vec`,
/// `merge_raw_bytes` on long ASCII, and `merge` / `merge_chars`).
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

    // 1. `merge_raw_non_ascii`: uncut CJK piece (> 2 * PARALLEL_CHUNK_BYTES) with marker in vocab.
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

    // 2. `merge_raw_ascii_or_mixed_vec`: uncut ASCII piece (> 2 * PARALLEL_CHUNK_BYTES)
    //    with marker in vocab so `units` actually runs the cut search and every
    //    interior byte pair is proven bridged.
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

    // 3. `merge_raw_bytes` long-ASCII road and `merge` (`merge_chars`) directly.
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

/// A greedy class run before a character that never comes used to cost half
/// the square of the run's length: each start inside the run scanned to its
/// end and failed, and the search moved on by one character. Over the
/// byte-level image a space maps to a letter, so an ordinary text is one run
/// of letters to `\p{L}+!`, and 128 KiB took minutes where the reference
/// takes milliseconds. The search now leaves a failed run behind.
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
            // Minutes before the skip at this size; milliseconds with it. The
            // bound leaves room for a loaded machine and a debug build.
            assert!(
                took < Duration::from_secs(2),
                "{} bytes of {:?} took {took:?} to cut",
                text.len(),
                &text[..8]
            );
        }
    }
}

/// The skip changes no result: class-run patterns before a character the run
/// may or may not reach, bounded and unbounded, as the first stage over the
/// raw text and as a stage after the map over the image, on fixed and random
/// short texts, pieces and ids against the reference. The table says where
/// each pattern loads and every row asserts it, so a row that stops loading
/// fails instead of running nothing; after the map an optional prefix before
/// the run would rescan the run from every start and is declined at load.
#[test]
fn the_search_past_a_failed_run_cuts_as_the_reference_does() {
    // (pattern, loads as a first stage, loads after the map)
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
    // A start outside the run (a `!`, a digit, a stop before the letters)
    // must not skip the letters after it, so a few texts are fixed.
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

/// A stage over the image whose program holds an unbounded run anywhere but
/// first would rescan an ordinary text's run of letters from every start
/// (the search passes over a failed run only when the program opens with
/// it), so it is declined at load; the same shapes before the map load, as
/// does a leading run after it. The byte-level split as such a stage answers
/// by its program, whatever matches it, and is declined with them.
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
    // The last two open with a unit run, which no start skip covers: one
    // that falls short of its minimum is rescanned from every start.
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
    // Within printable ASCII after the map the stage loads: no stage reads
    // outside the image's alphabet, so the stages run over the raw text,
    // where the merged pieces are the reference's.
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
    // 32 bytes beyond ASCII in a full head: one in eight.
    let cyrillic = "\u{436}".repeat(ASCII_HEAD_BYTES / 16);
    assert!(NativeEncoder::opens_as_ascii(""));
    assert!(NativeEncoder::opens_as_ascii(&ascii));
    assert!(NativeEncoder::opens_as_ascii(&format!("{cyrillic}{ascii}")));
    assert!(!NativeEncoder::opens_as_ascii(&format!(
        "\u{436}{cyrillic}{ascii}"
    )));
    // Only the head is read, and by bytes: it may end inside a character.
    assert!(NativeEncoder::opens_as_ascii(&format!(
        "{ascii}{cyrillic}{cyrillic}"
    )));
    assert!(NativeEncoder::opens_as_ascii(&format!(
        "{}\u{436}",
        "a".repeat(ASCII_HEAD_BYTES - 1)
    )));
    // Under eight bytes, and in the bytes after the last whole word, a byte
    // beyond ASCII counts as any other.
    assert!(NativeEncoder::opens_as_ascii("abcdefg"));
    assert!(!NativeEncoder::opens_as_ascii("abcde\u{e9}"));
    assert!(!NativeEncoder::opens_as_ascii("abcdefgh\u{e9}"));
}

/// A piece that holds no byte whose image a stage over the image can begin
/// a match with is final before its image is built (`image_opens`). Its
/// pieces are the full walk's and the reference's: on the two listed shapes
/// with digit stages over the image and on one with two opening classes
/// there (digit runs, then runs of `!`, the whole unit one piece). The
/// texts: words without an opening byte, with one at either end and inside,
/// with the bytes beyond ASCII whose image is numeric, and random ones over
/// such an alphabet.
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

/// [`run_fits`] refuses the stores a walk of one slot a step out of the
/// empty slot both ways refuses, which ends at the count of
/// [`PROBE_SLOTS`]: on runs that end on both sides of the count, across the
/// end of the table and at every offset of a word of eight tags, and on
/// random tables at the fill bound; with the true entry count and with one
/// that sends every store through the walk.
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

/// Which byte-level walks in [`shapes()`] ask by the folded key read and
/// compare, counted where they run (`ShortPieceKey::at_folded`,
/// `ShortPieceKey::in_window`, `Entry::holds`): over every byte-level shape,
/// on an all-ASCII text and on one whose units go by blocks, each encoded
/// twice, with the thread's table as it grows and again past
/// [`ASK_AHEAD_SLOTS`]. `encode_single_stage`, the uncased block walk, and the
/// chain walk read by the folded form and, on a text they have encoded before,
/// compare by `Entry::holds`; the uncased walk that asks ahead reads by the
/// folded form and compares by the masked compare; the cased block walk, the
/// cased walk that asks ahead, and every untagged byte-level walk do neither
/// (SentencePiece units are not in `shapes()`, and their untagged
/// `tokenize_raw_piece` loop reads by `in_window` and compares by `lookup`).
/// Every tagged walk is reached.
#[test]
fn which_walks_ask_by_the_folded_forms() {
    let mut state = 0x5C0F_E000_0000_0001u64;
    // Stretches of ASCII, so a unit is cut by blocks; not all ASCII, so
    // the lean scan does not take it.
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
    // The compares of second encodes alone: a text's words are in the
    // thread's table by then, so a probe that finds one compares.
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
            (Walks::CASED_BLOCKS, "the cased block walk"),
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
        (Walks::CHAIN, "the chain"),
    ] {
        assert!(
            total.folded_reads[walk] > 0 && again[walk] > 0,
            "{name} reads by the folded form and compares by it on a text encoded before: \
             {total:?}, second encodes {again:?}"
        );
    }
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

/// Pins all four `chain::Scanner` loop entries (`pieces_by_blocks::<true>`,
/// `pieces_by_blocks::<false>`, `pieces_as::<true>`, and `pieces_as::<false>`),
/// their reader choice (`in_window` vs `in_window_split`), every `WindowKey`
/// arm (`Hit`, `Long` `>= 16` bytes, `Edge`), and reference ID parity against
/// `tokenizers`.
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

    // 1. Non-ASCII template prose (`pieces_as::<false>`, once per encode) with
    //    a >= 16-byte word (`Long`), short pieces (`Hit`), and tail (`Edge`).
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
            he_counts.chain_as_non_words,
        ),
        (0, 0, 0, 2),
        "non-ASCII template prose must run pieces_as::<false> only: {he_counts:?}"
    );
    assert!(
        he_counts.split_hits[Walks::CHAIN] > 0
            && he_counts.split_longs[Walks::CHAIN] > 0
            && he_counts.split_edges[Walks::CHAIN] > 0
            && he_counts.folded_compares[Walks::CHAIN] > 0,
        "non-ASCII template prose must exercise Hit/Long/Edge + folded compare: {he_counts:?}"
    );

    // 2. Short ASCII word-scan units (`pieces_as::<true>`, once per encode):
    //    `"hello"` (pure `Edge`) and a short unit with a >= 16-byte word
    //    (`Hit`, `Long`, `Edge`).
    let hello_counts = encode_and_check("hello");
    assert_eq!(
        (
            hello_counts.chain_block_words,
            hello_counts.chain_block_non_words,
            hello_counts.chain_as_words,
            hello_counts.chain_as_non_words,
        ),
        (0, 0, 2, 0),
        "short 5-byte ASCII unit must run pieces_as::<true> only: {hello_counts:?}"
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

    // 3. Non-word block path (`pieces_by_blocks::<false>`, once per encode):
    //    6,656-byte late-ASCII fixture (Cyrillic head -> `words == false`,
    //    ASCII tail accepted by `by_blocks`, and the Cyrillic head plus first
    //    `word` form a 4,100-byte `Long` run).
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

    // 4. Long ASCII block-words input (`pieces_by_blocks::<true>`, once per
    //    encode) stays on `ShortPieceKey::in_window` (`split_reads == 0`).
    let long_ascii = "Plain words and longer vocabulary runs for block scanning. ".repeat(16);
    let block_counts = encode_and_check(&long_ascii);
    assert_eq!(
        (
            block_counts.chain_block_words,
            block_counts.chain_block_non_words,
            block_counts.chain_as_words,
            block_counts.chain_as_non_words,
        ),
        (2, 0, 0, 0),
        "long ASCII unit over block threshold must run pieces_by_blocks::<true> only: {block_counts:?}"
    );
    assert!(
        block_counts.folded_reads[Walks::CHAIN] > 0
            && block_counts.split_reads[Walks::CHAIN] == 0
            && block_counts.folded_compares[Walks::CHAIN] > 0,
        "block-words chain walk must keep in_window (not in_window_split): {block_counts:?}"
    );
}
