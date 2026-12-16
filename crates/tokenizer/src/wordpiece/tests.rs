//! The direct WordPiece encoder against `tokenizers` itself, on a small
//! tokenizer built in the test: every flag set of the normalizer over texts
//! that reach each of its rules, every code point, the frame, the added
//! tokens, the bound on a word, and the configurations the encoder declines.

use std::cmp::Ordering;

use serde_json::{json, Map, Value};
use tokenizers::{
    normalizers::bert::BertNormalizer, pre_tokenizers::bert::BertPreTokenizer, NormalizedString,
    Normalizer, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer,
};
use unicode_normalization_alignments::char::{canonical_combining_class, decompose_canonical};

use super::{
    classes, is_cjk, known, unicode_matches, WordPieceEncoder, Work, BUILT_UNICODE, ENDED_WORDS,
    HANGUL, MAX_ADDED, WORK,
};
use crate::{
    encode_path::EncodePath,
    huggingface::HuggingFaceTokenizer,
    traits::{Encoder, Encoding},
};

/// Whether `c` is in `class`, a sorted list of inclusive ranges.
fn in_class(class: &[(u32, u32)], c: char) -> bool {
    let c = u32::from(c);
    class
        .binary_search_by(|&(first, last)| {
            if last < c {
                Ordering::Less
            } else if first > c {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// What `clean_text` removes, by the class of `classes`: NUL, the
/// replacement character, and the library's control characters (the three
/// it counts as whitespace apart).
fn removed(c: char) -> bool {
    in_class(classes::REMOVED, c)
}

/// The flags of the normalizer.
#[derive(Debug, Clone, Copy)]
struct Flags {
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: Option<bool>,
    lowercase: bool,
}

/// The flags of an uncased tokenizer: marks go with the lowercase.
const UNCASED: Flags = Flags {
    clean_text: true,
    handle_chinese_chars: true,
    strip_accents: None,
    lowercase: true,
};

/// The flags of a cased tokenizer.
const CASED: Flags = Flags {
    clean_text: true,
    handle_chinese_chars: true,
    strip_accents: Some(false),
    lowercase: false,
};

/// The added tokens, at the ids 0 to 4.
const SPECIAL: &[&str] = &["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];

/// Pieces beyond the single letters: whole words, continuations,
/// punctuation, and what the rules leave of the characters in `TEXTS`.
const WORDS: &[&str] = &[
    "hello",
    "world",
    "un",
    "##aff",
    "##able",
    "##s",
    "##llo",
    ",",
    ".",
    "!",
    "?",
    "[",
    "]",
    "#",
    "'",
    "-",
    "$",
    "\u{bf}",
    "\u{2014}",
    "\u{4e2d}",
    "\u{6587}",
    "\u{e9}",
    "##\u{e9}",
    "\u{df}",
    "##\u{df}",
    "##\u{301}",
    "##\u{307}",
    "##\u{327}",
    "\u{1f600}",
    "\u{1100}",
    "##\u{1161}",
    "##\u{302e}",
    "##\u{1d165}",
    "##\u{1d16d}",
];

/// Each of these is a piece both as the start of a word and inside one.
const LETTERS: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

/// Texts that reach every rule of the normalizer and of the cut.
const TEXTS: &[&str] = &[
    "",
    " ",
    "   ",
    "hello world",
    "Hello, World!",
    "HELLO",
    "unaffable unaffables",
    "helloworld",
    "a.b,c!?",
    "it's",
    "[CLS] hello [SEP]",
    "hello[MASK]world",
    "[mask] [UNK] [PAD][PAD]",
    "[ CLS ]",
    "#hello ##llo ###",
    "a\tb\nc\r\nd",
    // Spaces beyond ASCII.
    "a\u{a0}b\u{2003}c\u{3000}d",
    // Control characters, two of them whitespace to other readers.
    "a\u{85}b\u{1c}c\u{7f}d\u{1}e",
    "\0a\0",
    "a\u{fffd}b",
    // Format characters.
    "a\u{200b}b\u{200d}c\u{ad}d\u{feff}e",
    // A letter with its mark in one character, then in two.
    "h\u{e9}llo he\u{301}llo",
    // Two marks in both orders.
    "e\u{301}\u{327} e\u{327}\u{301}",
    // A removed character between two marks, then a kept one.
    "e\u{301}\0\u{327} e\u{301}a\u{327}",
    // A mark with no letter.
    "\u{301}",
    // A capital that lowercases to two characters; a titlecase digraph.
    "\u{130}stanbul \u{1c5}",
    "stra\u{df}e STRASSE",
    // A sign that decomposes to a letter and a mark.
    "\u{212b}",
    // Ideographs, alone and inside words, in three of their blocks.
    "\u{4e2d}\u{6587}\u{5b57}",
    "hello\u{4e2d}world\u{6587}",
    "\u{3400}\u{20000}\u{f900}",
    // A syllable that decomposes to two pieces of the vocabulary.
    "\u{ac00}",
    // Marks the strip keeps, which the decomposition sorts by their class:
    // two of them in both orders, beside a mark it strips, and after a
    // letter whose own mark it strips.
    "x\u{1d16d}\u{1d165} x\u{1d165}\u{1d16d}",
    "x\u{302e}\u{302a}\u{1d165} x\u{1d165}\u{302e}",
    "x\u{e9}\u{1d16d}\u{301}\u{1d165}",
    "\u{1d15f}\u{1d16d}\u{e9} \u{e9}\u{1d16d}\u{1d15f}",
    // Spacing and nonspacing marks of one script.
    "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}",
    "\u{bf}qu\u{e9}?",
    "a\u{2014}b\u{2026}",
    // Fullwidth letters and punctuation.
    "\u{ff48}\u{ff45}\u{ff4c}\u{ff4c}\u{ff4f}\u{ff01}",
    "$5 ^ ` ~ + = < > |",
    "\u{1f600} a\u{1f600}b",
    "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}",
    // Unassigned, private use, the last code point.
    "x\u{e0000}y\u{f0000}z\u{10ffff}",
];

/// The vocabulary: each piece once, its id the count of those before it.
fn vocabulary() -> Map<String, Value> {
    let mut vocabulary = Map::new();
    let pieces = SPECIAL
        .iter()
        .chain(WORDS)
        .map(|piece| (*piece).to_owned())
        .chain(
            LETTERS
                .chars()
                .flat_map(|c| [c.to_string(), format!("##{c}")]),
        );
    for piece in pieces {
        if !vocabulary.contains_key(&piece) {
            let id = vocabulary.len();
            vocabulary.insert(piece, json!(id));
        }
    }
    vocabulary
}

/// A tokenizer file of the shape the encoder takes, under `flags`.
fn definition(flags: Flags) -> Value {
    let added: Vec<Value> = SPECIAL
        .iter()
        .enumerate()
        .map(|(id, content)| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": flags.clean_text,
            "handle_chinese_chars": flags.handle_chinese_chars,
            "strip_accents": flags.strip_accents,
            "lowercase": flags.lowercase,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 1}},
            ],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]},
            },
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": vocabulary(),
        },
    })
}

/// `definition(flags)` with more added tokens behind the special ones, at
/// the ids that follow the vocabulary.
fn with_added(flags: Flags, contents: &[&str]) -> Value {
    let mut definition = definition(flags);
    let first = vocabulary().len();
    let added = definition["added_tokens"]
        .as_array_mut()
        .expect("the added tokens are a list");
    for (at, content) in contents.iter().enumerate() {
        added.push(json!({
            "id": first + at,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        }));
    }
    definition
}

/// The library's tokenizer of `definition`.
fn library(definition: &Value) -> Tokenizer {
    definition
        .to_string()
        .parse()
        .expect("the definition is a tokenizer")
}

/// The library's tokenizer of `definition` and the crate's over the same.
fn pair(definition: &Value) -> (Tokenizer, HuggingFaceTokenizer) {
    let library = library(definition);
    let ours = HuggingFaceTokenizer::from_tokenizer(library.clone());
    (library, ours)
}

fn library_ids(library: &Tokenizer, text: &str, special: bool) -> Vec<u32> {
    library
        .encode(text, special)
        .expect("the library encodes")
        .get_ids()
        .to_vec()
}

/// The crate's ids of `text`, which must come from the direct encoder.
fn direct_ids(ours: &HuggingFaceTokenizer, text: &str, special: bool) -> Vec<u32> {
    match ours.encode(text, special).expect("the crate encodes") {
        Encoding::Plain(ids) => ids,
        other => panic!("{text:?} left the direct encoder: {other:?}"),
    }
}

/// The reason the encoder declines `definition`, if it does.
fn declined(definition: &Value) -> Option<String> {
    WordPieceEncoder::from_tokenizer(&*library(definition))
        .err()
        .map(|declined| declined.to_string())
}

#[test]
fn every_flag_set_encodes_as_the_library_does() {
    // A word at the model's bound, one past it, and one past it in
    // characters that take two bytes each.
    let long = [
        "x".repeat(100),
        "x".repeat(101),
        format!("{} hello", "\u{e9}".repeat(101)),
    ];
    for flags in every_flag_set() {
        let (library, ours) = pair(&definition(flags));
        assert_eq!(ours.encode_path(), EncodePath::Native, "{flags:?}");
        let texts = TEXTS.iter().copied().chain(long.iter().map(String::as_str));
        for text in texts {
            for special in [false, true] {
                assert_eq!(
                    direct_ids(&ours, text, special),
                    library_ids(&library, text, special),
                    "{text:?} under {flags:?}, special tokens {special}"
                );
            }
        }
    }
}

/// Every code point between two letters under the uncased and the cased
/// rule sets, through the whole encode, the pieces included, against the
/// library's ids. Ids show a difference only where it changes a cut or a
/// piece of the small vocabulary: a word that leaves the vocabulary is the
/// unknown token whatever character it holds, so a character that comes
/// out as another letter outside the vocabulary passes here
/// (`every_code_point_leaves_the_words_of_the_library_under_every_rule_set`
/// compares the words).
#[test]
fn every_code_point_encodes_as_the_library_does() {
    every_code_point_under(UNCASED);
    every_code_point_under(CASED);
}

/// The same walk under all 16 rule sets a tokenizer file can ask for.
#[test]
#[ignore = "walks every code point under all 16 rule sets, about 45 s in a debug build; run with --ignored"]
fn every_code_point_encodes_as_the_library_does_under_every_rule_set() {
    every_rule_set().for_each(every_code_point_under);
}

/// Every code point between two letters under `flags`, 256 to a text,
/// and one at a time where a text differs.
fn every_code_point_under(flags: Flags) {
    const CHUNK: u32 = 256;
    let (library, ours) = pair(&definition(flags));
    for first in (0..=0x10_FFFF).step_by(CHUNK as usize) {
        let chunk: Vec<char> = (first..first + CHUNK).filter_map(char::from_u32).collect();
        let text: String = chunk.iter().flat_map(|&c| ['x', c, 'y', ' ']).collect();
        if direct_ids(&ours, &text, false) == library_ids(&library, &text, false) {
            continue;
        }
        for &c in &chunk {
            let one = format!("x{c}y");
            assert_eq!(
                direct_ids(&ours, &one, false),
                library_ids(&library, &one, false),
                "U+{:04X} under {flags:?}",
                u32::from(c)
            );
        }
        panic!("the code points from U+{first:04X} differ only together under {flags:?}");
    }
}

/// The 16 rule sets a tokenizer file can ask for (an unset `strip_accents`
/// takes the lowercase's value, so it is one of these).
fn every_rule_set() -> impl Iterator<Item = Flags> {
    every_flag_set().filter(|flags| flags.strip_accents.is_some())
}

/// The 24 flag sets a tokenizer file can write: the 16 rule sets, and the
/// eight that leave `strip_accents` unset.
fn every_flag_set() -> impl Iterator<Item = Flags> {
    (0..24u8).map(|bits| Flags {
        clean_text: bits & 1 != 0,
        handle_chinese_chars: bits & 2 != 0,
        lowercase: bits & 4 != 0,
        strip_accents: [None, Some(false), Some(true)][usize::from(bits >> 3)],
    })
}

/// The words the crate's encoder ends on `text`, each behind a line feed,
/// into `words`, whose buffer it reuses.
fn direct_words(ours: &HuggingFaceTokenizer, text: &str, words: &mut String) {
    words.clear();
    ENDED_WORDS.set(Some(std::mem::take(words)));
    direct_ids(ours, text, false);
    *words = ENDED_WORDS.take().expect("the words were collected");
}

/// Whether the library's pre-tokenizer sets each code point apart, by the
/// class of `classes` (held to the pre-tokenizer itself by
/// `every_code_point_leaves_the_words_of_the_library_under_every_rule_set`).
fn punctuation_of_every_code_point() -> Vec<bool> {
    (0..=0x10_FFFF)
        .map(|code| char::from_u32(code).is_some_and(punctuation))
        .collect()
}

/// The words the library's normalizer leaves of `text`, cut as its
/// pre-tokenizer cuts (a whitespace ends a word, a character of
/// `punctuation` is a word of its own), each behind a line feed, into
/// `words`.
fn library_words(normalizer: BertNormalizer, punctuation: &[bool], text: &str, words: &mut String) {
    words.clear();
    let mut normalized = NormalizedString::from(text);
    normalizer
        .normalize(&mut normalized)
        .expect("the normalizer runs");
    let mut in_word = false;
    for c in normalized.get().chars() {
        if c.is_whitespace() {
            in_word = false;
        } else if punctuation[u32::from(c) as usize] {
            words.push('\n');
            words.push(c);
            in_word = false;
        } else {
            if !in_word {
                words.push('\n');
            }
            words.push(c);
            in_word = true;
        }
    }
}

/// The words the library's pre-tokenizer cuts `text` into, each behind a
/// line feed, into `words`.
fn pre_tokenized_words(text: &str, words: &mut String) {
    words.clear();
    let mut split = PreTokenizedString::from(text);
    BertPreTokenizer
        .pre_tokenize(&mut split)
        .expect("the pre-tokenizer runs");
    for (word, _, _) in split.get_splits(OffsetReferential::Original, OffsetType::Byte) {
        words.push('\n');
        words.push_str(word);
    }
}

/// A code point between two letters, behind a space: a word that the
/// character's answer joins, cuts or leaves whole.
fn between_letters(c: char, text: &mut String) {
    text.push('x');
    text.push(c);
    text.push('y');
    text.push(' ');
}

/// A code point after a letter and before U+1D165, a mark the strip keeps
/// of a high class (216): where the code point leaves a mark of a higher
/// class, the decomposition sorts U+1D165 before it, which no entry that
/// answers the code point alone can say.
fn before_a_high_mark(c: char, text: &mut String) {
    text.push('x');
    text.push(c);
    text.push('\u{1d165}');
    text.push('y');
    text.push(' ');
}

/// The mark `before_a_low_mark` writes: U+11446, which the strip keeps, of
/// class 7, the lowest class of any mark the strip keeps
/// (`no_kept_mark_is_of_a_lower_class_than_the_low_mark`).
const LOW_MARK: char = '\u{11446}';

/// A code point after a letter and before `LOW_MARK`, which the
/// decomposition sorts before any mark of a higher class the code point
/// leaves, a virama of class 9 among them.
fn before_a_low_mark(c: char, text: &mut String) {
    text.push('x');
    text.push(c);
    text.push(LOW_MARK);
    text.push('y');
    text.push(' ');
}

/// A form the walk writes a code point in.
type Form = fn(char, &mut String);

/// The forms the walk writes each code point in.
const FORMS: [Form; 3] = [between_letters, before_a_high_mark, before_a_low_mark];

/// The text of the `count` code points from `first`, each in `form`, into
/// `text`.
fn chunk_text(first: u32, count: u32, form: Form, text: &mut String) {
    text.clear();
    for c in (first..first + count).filter_map(char::from_u32) {
        form(c, text);
    }
}

/// Every code point from U+0000 to U+10FFFF under `flags`, each in `form`:
/// the words the encoder ends against the words the library's normalizer
/// leaves, cut by `punctuation`.
fn every_code_point_leaves_the_words_of_the_library_under(
    flags: Flags,
    form: Form,
    punctuation: &[bool],
) {
    const CHUNK: u32 = 0x1000;
    let normalizer = BertNormalizer::new(
        flags.clean_text,
        flags.handle_chinese_chars,
        flags.strip_accents,
        flags.lowercase,
    );
    let (_, encoder) = pair(&definition(flags));
    let (mut text, mut ours, mut theirs) = (String::new(), String::new(), String::new());
    for first in (0..=0x10_FFFF).step_by(CHUNK as usize) {
        chunk_text(first, CHUNK, form, &mut text);
        direct_words(&encoder, &text, &mut ours);
        library_words(normalizer, punctuation, &text, &mut theirs);
        if ours == theirs {
            continue;
        }
        for code in first..first + CHUNK {
            chunk_text(code, 1, form, &mut text);
            direct_words(&encoder, &text, &mut ours);
            library_words(normalizer, punctuation, &text, &mut theirs);
            assert_eq!(ours, theirs, "U+{code:04X} in {text:?} under {flags:?}");
        }
        panic!("the code points from U+{first:04X} differ only together under {flags:?}");
    }
}

/// `LOW_MARK` is a mark the strip keeps, and no mark the strip keeps is of
/// a lower class: a mark of a class from 1 to 6 after a code point could
/// move before a class-7 mark the code point leaves, which the form of
/// `before_a_low_mark` would not show. Fails with the code point when the
/// decomposition's data gains such a mark.
#[test]
fn no_kept_mark_is_of_a_lower_class_than_the_low_mark() {
    let kept = |c: char| !in_class(classes::NONSPACING_MARK, c);
    let low = canonical_combining_class(LOW_MARK);
    assert_eq!(low, 7);
    assert!(kept(LOW_MARK));
    for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
        let class = canonical_combining_class(c);
        assert!(
            class == 0 || class >= low || !kept(c),
            "U+{:04X} is kept and of class {class}",
            u32::from(c)
        );
    }
}

/// Every code point from U+0000 to U+10FFFF under each of the 16 rule
/// sets, in each of the three forms of `FORMS`: `x{c}y`, `x{c}\u{1d165}y`
/// and `x{c}\u{11446}y`, each behind a space. The words the encoder ends
/// (the table's answer where it holds the character, the general path or
/// the rules where it does not) are compared with the words the library's
/// normalizer leaves, cut as its pre-tokenizer cuts; and, once, the
/// pre-tokenizer itself on every code point between two letters, which
/// holds that cut. A word's text decides its ids under any vocabulary. The
/// first form checks what each character leaves; the two with a kept mark
/// after it check that a character the table answers alone (by its entry,
/// or as one of `known::ALONE_IN_RUN` before a byte of ASCII) is one the
/// canonical order cannot move past a mark of either class (216, and 7,
/// the lowest of the marks the strip keeps). A table that
/// parts from the library, through a dependency that moves the Unicode
/// data or a rule of the normalizer, or through an entry, a block or a
/// list of `known` edited by hand, fails here with the code point and the
/// rule set. A surrogate is no `char` and never reaches the encoder (lossy
/// decoding makes it U+FFFD). The rule sets and forms run on threads of
/// their own.
#[test]
fn every_code_point_leaves_the_words_of_the_library_under_every_rule_set() {
    let punctuation = punctuation_of_every_code_point();
    // The pre-tokenizer first, then each rule set in each form.
    let jobs: Vec<Option<(Flags, Form)>> = std::iter::once(None)
        .chain(
            every_rule_set().flat_map(|flags| FORMS.iter().map(move |&form| Some((flags, form)))),
        )
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(jobs.len()));
    std::thread::scope(|scope| {
        for thread in 0..threads {
            let (jobs, punctuation) = (&jobs, &punctuation);
            scope.spawn(move || {
                for job in jobs.iter().skip(thread).step_by(threads) {
                    match *job {
                        None => the_pre_tokenizer_cuts_as_the_class_says(punctuation),
                        Some((flags, form)) => {
                            every_code_point_leaves_the_words_of_the_library_under(
                                flags,
                                form,
                                punctuation,
                            );
                        }
                    }
                }
            });
        }
    });
}

/// The library's pre-tokenizer on every code point between two letters,
/// against the cut `library_words` makes with `punctuation`.
fn the_pre_tokenizer_cuts_as_the_class_says(punctuation: &[bool]) {
    const CHUNK: u32 = 0x1000;
    let (mut text, mut ours, mut theirs) = (String::new(), String::new(), String::new());
    let none = BertNormalizer::new(false, false, Some(false), false);
    for first in (0..=0x10_FFFF).step_by(CHUNK as usize) {
        chunk_text(first, CHUNK, between_letters, &mut text);
        library_words(none, punctuation, &text, &mut ours);
        pre_tokenized_words(&text, &mut theirs);
        if ours == theirs {
            continue;
        }
        for code in first..first + CHUNK {
            chunk_text(code, 1, between_letters, &mut text);
            library_words(none, punctuation, &text, &mut ours);
            pre_tokenized_words(&text, &mut theirs);
            assert_eq!(
                ours, theirs,
                "U+{code:04X}: the pre-tokenizer against the class"
            );
        }
        panic!("the code points from U+{first:04X} differ only together");
    }
}

/// Under every flag set, the texts of `TEXTS` and every code point from
/// U+0080 to U+30FF, where most blocks the table of `known` holds stand,
/// in one text, as ids: the flag sets its entries are for read them from
/// the table, the others by the rules.
#[test]
fn every_flag_set_encodes_the_scripts_of_the_table_as_the_library_does() {
    let mut text = TEXTS.join(" ");
    text.extend(
        (0x80..0x3100)
            .filter_map(char::from_u32)
            .flat_map(|c| [c, 'x', c, ' ']),
    );
    for flags in every_flag_set() {
        let (library, ours) = pair(&definition(flags));
        assert_eq!(
            direct_ids(&ours, &text, false),
            library_ids(&library, &text, false),
            "under {flags:?}"
        );
    }
}

/// What an uncased normalizer and the pre-tokenizer make of `c` alone, as
/// an entry of the table of `known`, read off the library.
fn known_entry_of(c: char) -> u32 {
    if removed(c) {
        return known::REMOVED;
    }
    if c.is_whitespace() {
        return known::SPACE;
    }
    let mut in_place = true;
    let mut parts = Vec::new();
    decompose_canonical(c, |part| {
        in_place &=
            canonical_combining_class(part) == 0 || in_class(classes::NONSPACING_MARK, part);
        parts.push(part);
    });
    let uncased = BertNormalizer::new(false, false, Some(true), true);
    let left: Vec<char> = normalized(uncased, c.encode_utf8(&mut [0; 4]))
        .chars()
        .collect();
    let general = match left[..] {
        [one] if in_place && one.is_whitespace() => known::GENERAL,
        [one] if in_place && punctuation(one) => return known::ALONE | u32::from(one),
        [one] if in_place => return known::JOINS | u32::from(one),
        [] if in_place => return known::JOINS,
        _ => known::GENERAL,
    };
    // Alone in its run, it leaves its decomposition where the library does
    // and every part joins the word; without the strip it leaves itself, so
    // it must have no case either.
    let starters = canonical_combining_class(c) == 0
        && parts
            .iter()
            .all(|&part| canonical_combining_class(part) == 0);
    let joins = |part: &char| !part.is_whitespace() && !punctuation(*part);
    if starters {
        known::STARTERS
    } else if left == parts && left.iter().all(joins) && joins(&c) && c.to_lowercase().eq([c]) {
        known::ALONE_IN_RUN
    } else {
        general
    }
}

/// Whether `c` has none of the properties a rule reads: no class, a
/// starter with no decomposition and no case, so that every rule set leaves
/// it as itself. A character `clean_text` removes or a whitespace has one,
/// and an ideograph or a Hangul syllable, which the encoder answers by
/// rule, is not counted here.
fn plain(c: char) -> bool {
    let mut parts = Vec::new();
    decompose_canonical(c, |part| parts.push(part));
    !removed(c)
        && !c.is_whitespace()
        && !punctuation(c)
        && !in_class(classes::NONSPACING_MARK, c)
        && canonical_combining_class(c) == 0
        && parts == [c]
        && c.to_lowercase().eq([c])
}

/// A character the encoder answers by rule when the table does not hold it.
fn by_rule(c: char) -> bool {
    is_cjk(c) || HANGUL.contains(&u32::from(c))
}

/// Whether the class says the pre-tokenizer sets `c` apart (the encoder
/// asks the table of `known` first).
fn punctuation(c: char) -> bool {
    in_class(classes::PUNCTUATION, c)
}

/// The entry the classes alone give `c`, which the lists of `known` amend.
fn known_default_of(c: char) -> u32 {
    if removed(c) {
        known::REMOVED
    } else if c.is_whitespace() {
        known::SPACE
    } else if in_class(classes::NONSPACING_MARK, c) {
        known::JOINS
    } else if punctuation(c) {
        known::ALONE | u32::from(c)
    } else {
        known::JOINS | u32::from(c)
    }
}

/// The characters beyond ASCII the table of `known` holds.
fn held() -> impl Iterator<Item = char> {
    (0x80..=0x10_FFFF)
        .filter_map(char::from_u32)
        .filter(|&c| known::entry(c).is_some())
}

#[test]
fn the_known_table_is_what_the_library_makes() {
    for c in held() {
        let mut classes = 0;
        if in_class(classes::NONSPACING_MARK, c) {
            classes |= known::MARK;
        }
        if punctuation(c) {
            classes |= known::PUNCTUATION;
        }
        assert_eq!(
            known::classes_of(c),
            Some(classes),
            "U+{:04X}",
            u32::from(c)
        );
        assert_eq!(
            known::entry(c),
            Some(known_entry_of(c)),
            "U+{:04X}",
            u32::from(c)
        );
    }
}

/// Every entry of the table goes to exactly one place in the pass: it is
/// removed, or one of the three entries the pass names before `leave`
/// (`known::GENERAL`, `known::ALONE_IN_RUN`, `known::STARTERS`, which go
/// on to the general path), or of a kind `leave` decodes (`known::JOINS`,
/// `known::ALONE`). A kind added to `known` without a place in the pass
/// fails here with the code point.
#[test]
fn every_entry_goes_to_one_place_in_the_pass() {
    for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
        let Some(entry) = known::entry(c) else {
            continue;
        };
        let removed = known::is_removed(entry);
        let named = [known::GENERAL, known::ALONE_IN_RUN, known::STARTERS].contains(&entry);
        let left = matches!(entry & !known::CHAR_MASK, known::JOINS | known::ALONE);
        let places = [removed, named, left]
            .into_iter()
            .filter(|&place| place)
            .count();
        assert_eq!(places, 1, "U+{:04X}, entry {entry:#X}", u32::from(c));
    }
}

/// The table is what lets the encoder skip the class searches under
/// `clean_text`: every removed character and every whitespace is in a block
/// it holds, and no ideograph `handle_chinese_chars` sets apart is. Without
/// `clean_text` the encoder takes a character `clean_text` would remove as
/// it stands (a whitespace ends the word) and a whitespace as the end of
/// the word, under every other flag: each is so under every normalizer
/// without `clean_text`, alone.
#[test]
fn the_table_holds_every_removed_character_and_whitespace() {
    let normalizers: Vec<BertNormalizer> =
        [(false, false), (false, true), (true, false), (true, true)]
            .into_iter()
            .map(|(strip, lowercase)| BertNormalizer::new(false, false, Some(strip), lowercase))
            .collect();
    for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
        if removed(c) || c.is_whitespace() {
            assert!(known::entry(c).is_some(), "U+{:04X}", u32::from(c));
            assert_eq!(canonical_combining_class(c), 0, "U+{:04X}", u32::from(c));
            for &normalizer in &normalizers {
                let left = normalized(normalizer, c.encode_utf8(&mut [0; 4]));
                if c.is_whitespace() {
                    assert!(
                        !left.is_empty() && left.chars().all(char::is_whitespace),
                        "U+{:04X}",
                        u32::from(c)
                    );
                } else {
                    assert_eq!(left, c.to_string(), "U+{:04X}", u32::from(c));
                    assert!(!punctuation(c), "U+{:04X}", u32::from(c));
                }
            }
        }
        if is_cjk(c) {
            assert!(known::entry(c).is_none(), "U+{:04X}", u32::from(c));
        }
    }
}

/// A character of a block the table does not hold has none of the
/// properties a rule reads (`plain`), unless the encoder answers it by
/// rule: what lets a miss of the table push the character as it stands.
/// The properties come from the crates the library calls, not from the
/// library; `every_code_point_leaves_the_words_of_the_library_under_every_rule_set`
/// holds the misses to the library itself.
#[test]
fn a_character_the_table_does_not_hold_is_itself() {
    for c in (0x80..=0x10_FFFF).filter_map(char::from_u32) {
        if known::entry(c).is_none() && !by_rule(c) {
            assert!(plain(c), "U+{:04X}", u32::from(c));
        }
    }
}

/// The ideographs and the syllables the encoder answers by rule: an
/// ideograph outside the compatibility blocks has no decomposition, no case
/// and is no punctuation; a syllable decomposes to the jamo of the rule.
#[test]
fn ideographs_and_syllables_are_what_the_rules_make_of_them() {
    for c in (0..=0x10_FFFF)
        .filter_map(char::from_u32)
        .filter(|&c| is_cjk(c))
    {
        if matches!(u32::from(c), 0xF900..=0xFAFF | 0x2F800..=0x2FA1F) {
            let mut parts = Vec::new();
            decompose_canonical(c, |part| parts.push(part));
            assert!(
                parts.len() == 1 && (parts[0] == c || is_cjk(parts[0])),
                "U+{:04X}",
                u32::from(c)
            );
            continue;
        }
        let mut parts = Vec::new();
        decompose_canonical(c, |part| parts.push(part));
        assert_eq!(parts, [c]);
        assert!(c.to_lowercase().eq([c]) && !punctuation(c) && !c.is_whitespace());
    }
    let uncased = BertNormalizer::new(false, false, Some(true), true);
    let cased = BertNormalizer::new(false, false, Some(false), false);
    for c in HANGUL.filter_map(char::from_u32) {
        let index = u32::from(c) - HANGUL.start();
        let mut jamo: String = [0x1100 + index / 588, 0x1161 + index % 588 / 28]
            .into_iter()
            .filter_map(char::from_u32)
            .collect();
        if !index.is_multiple_of(28) {
            jamo.extend(char::from_u32(0x11A7 + index % 28));
        }
        let mut utf8 = [0; 4];
        assert_eq!(normalized(uncased, c.encode_utf8(&mut utf8)), jamo);
        assert_eq!(normalized(cased, c.encode_utf8(&mut utf8)), c.to_string());
    }
}

/// The words the encoder ends on `text` against those the library's
/// normalizer and pre-tokenizer leave, under each of the 16 rule sets.
fn words_are_the_library_s(text: &str) {
    let punctuation = punctuation_of_every_code_point();
    let (mut ours, mut theirs) = (String::new(), String::new());
    for flags in every_rule_set() {
        let normalizer = BertNormalizer::new(
            flags.clean_text,
            flags.handle_chinese_chars,
            flags.strip_accents,
            flags.lowercase,
        );
        let (_, encoder) = pair(&definition(flags));
        direct_words(&encoder, text, &mut ours);
        library_words(normalizer, &punctuation, text, &mut theirs);
        assert_eq!(ours, theirs, "{text:?} under {flags:?}");
    }
}

/// Marks the strip keeps, which the decomposition sorts by their class,
/// compared as words (a word's text decides its ids under any vocabulary,
/// where the ids of the small vocabulary are the unknown token either
/// way). U+1D16D (class 226) and U+1D165 (216) on both sides of a removed
/// character: the general run goes on past it, so the two marks swap. The
/// decomposition of U+1D15F, U+1D158 U+1D165 (216), before U+1B44 (9): the
/// order puts U+1B44 between them.
#[test]
fn kept_marks_are_sorted_as_the_library_sorts_them() {
    let across_removed = "x\u{1d16d}\u{200b}\u{1d165}";
    let after_decomposition = "\u{1d15f}\u{1b44}";
    for text in [after_decomposition, across_removed] {
        words_are_the_library_s(text);
    }
    let (_, uncased) = pair(&definition(UNCASED));
    let mut words = String::new();
    direct_words(&uncased, across_removed, &mut words);
    assert_eq!(words, "\nx\u{1d165}\u{1d16d}");
    direct_words(&uncased, after_decomposition, &mut words);
    assert_eq!(words, "\n\u{1d158}\u{1b44}\u{1d165}");
}

/// The work of one encode on this thread.
fn work_of(ours: &HuggingFaceTokenizer, text: &str) -> Work {
    WORK.with(|work| work.set(Work::default()));
    direct_ids(ours, text, false);
    WORK.with(|work| work.get())
}

/// The work the encoder spends, counted: text of ASCII reads no table and
/// runs no general path; a removed character or a whitespace, alone, in a
/// run or inside a word, is one read of the table (through either of its
/// accessors) and no general run; a
/// character whose entry says what it leaves (one of `known::ALONE_IN_RUN`
/// alone in its run), a syllable, an ideograph and a character of a block
/// the table does not hold run no general path; a character whose
/// decomposition holds a mark the strip keeps runs one. A change that
/// brings back such work fails here. It counts work, not time: what a read
/// of the table costs is the instruction counts' to show.
#[test]
fn the_counted_work_is_what_each_kind_of_character_needs() {
    let (_, uncased) = pair(&definition(UNCASED));
    let (_, cased) = pair(&definition(CASED));
    let (_, kept) = pair(&definition(Flags {
        clean_text: false,
        ..UNCASED
    }));
    let english = "The quick brown fox, it said, jumps over 13 lazy dogs!\n";
    for text in ["", "a", "sixteen bytes ab", english] {
        assert_eq!(work_of(&kept, text), Work::default(), "{text:?}");
    }
    // Without `clean_text`, a lone whitespace or a character it would
    // remove is answered by the table too.
    for text in ["\u{85}", "\u{a0}", "\u{200b}", "\u{3000}", "x\u{ad}y"] {
        assert_eq!(work_of(&kept, text).general_runs, 0, "{text:?}");
    }
    for ours in [&uncased, &cased] {
        for text in ["", "a", "sixteen bytes ab", english] {
            assert_eq!(work_of(ours, text), Work::default(), "{text:?}");
        }
        for (text, chars) in [
            ("\u{200b}".repeat(65), 65),
            ("\u{ad}".to_owned(), 1),
            ("\u{85}".to_owned(), 1),
            ("\u{a0}".to_owned(), 1),
            ("\u{3000}\u{2003}\u{feff}".to_owned(), 3),
            ("ab\u{200b}cd\u{a0}ef\u{ad}gh".to_owned(), 3),
        ] {
            let work = work_of(ours, &text);
            assert_eq!(
                work,
                Work {
                    table_reads: chars,
                    general_runs: 0,
                },
                "{text:?}"
            );
        }
    }
    for c in held().filter(|&c| known::entry(c) != Some(known::GENERAL)) {
        let work = work_of(&uncased, &format!("x{c}y"));
        assert_eq!(work.general_runs, 0, "U+{:04X}", u32::from(c));
    }
    for text in ["\u{d55c}\u{ad6d}\u{c5b4}", "\u{4e2d}\u{6587}", "x\u{ac00}y"] {
        assert_eq!(work_of(&uncased, text).general_runs, 0, "{text:?}");
    }
    // A character of a block the table does not hold, alone and with a
    // removed character between two of them.
    for ours in [&uncased, &cased, &kept] {
        for text in [
            "\u{1230}\u{120b}\u{121d}",
            "\u{1230}\u{200b}\u{120b}\u{ad}\u{121d}",
        ] {
            assert_eq!(work_of(ours, text).general_runs, 0, "{text:?}");
        }
    }
    // A sign the table holds that leaves one letter (the angstrom sign), and
    // one whose decomposition holds starters alone.
    for text in ["\u{212b}a", "x\u{9cb}\u{9cb}y"] {
        assert_eq!(work_of(&uncased, text).general_runs, 0, "{text:?}");
    }
    // A character that decomposes to a mark the strip keeps takes the
    // general run, which goes on past a removed character.
    let work = work_of(&uncased, "\u{1d15e}\u{200b}\u{e9}\u{301}");
    assert_eq!(work.general_runs, 1);
    // Every read of the table, by kind. Under the strip and the lowercase a
    // character the table answers is one read. Without the lowercase the
    // cut reads the class of punctuation of what it is handed, so a
    // character the table holds is read twice: once for its entry, once in
    // the cut. A decomposition of starters reads the class of mark of each
    // part and the cut each part it keeps; a general run reads, for each
    // character, whether it ends the run, and for each part of the
    // decomposition the class of mark and, where it is kept, punctuation.
    let reads = [
        (&uncased, "\u{e9}", 1),
        (&uncased, "\u{e9}\u{e9}\u{e9}\u{e9}", 4),
        (&uncased, "\u{2014}", 1),
        (&uncased, "\u{1230}", 1),
        (&uncased, "\u{4e2d}", 1),
        (&uncased, "\u{ac00}", 1),
        (&uncased, "x\u{9cb}y", 5),
        (&uncased, "\u{1d15e}\u{200b}\u{e9}\u{301}", 12),
        (&kept, "\u{1d15e}\u{200b}\u{e9}\u{301}", 11),
        (&cased, "\u{e9}", 2),
        (&cased, "\u{e9}\u{e9}\u{e9}\u{e9}", 8),
        (&cased, "\u{2014}", 2),
        (&cased, "\u{1230}", 1),
        (&cased, "\u{1d15e}\u{200b}\u{e9}\u{301}", 7),
    ];
    for (ours, text, table_reads) in reads {
        assert_eq!(work_of(ours, text).table_reads, table_reads, "{text:?}");
    }
}

#[test]
fn a_word_is_cut_longest_piece_first_and_framed_on_request() {
    let (library, ours) = pair(&definition(UNCASED));
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    assert_eq!(
        direct_ids(&ours, "unaffable", false),
        [id("un"), id("##aff"), id("##able")]
    );
    assert_eq!(
        direct_ids(&ours, "Hello, worlds!", true),
        [
            id("[CLS]"),
            id("hello"),
            id(","),
            id("world"),
            id("##s"),
            id("!"),
            id("[SEP]")
        ]
    );
    // No piece continues the word with this letter: the word is unknown
    // whole, the piece that started it included.
    assert_eq!(
        direct_ids(&ours, "hello\u{3b1} hello", false),
        [id("[UNK]"), id("hello")]
    );
}

/// Words longer than every piece, around pieces of 16 to 21 bytes that
/// start and continue a word (the longest of each kind is the bound past
/// which the model's map is not asked), are cut as the library cuts them,
/// with the characters beyond ASCII that a cut may fall beside.
#[test]
fn words_past_the_longest_piece_of_each_kind_are_cut_as_the_library_cuts_them() {
    const LONG: [&str; 5] = [
        "abcdefghijklmnop",
        "abcdefghijklmnopq",
        "abcdefghijklmnopqrstu",
        "##qrstuvwxyzabcdefg",
        "##\u{3b1}\u{3b2}\u{3b3}\u{3b4}\u{3b5}\u{3b6}\u{3b7}",
    ];
    let mut definition = definition(UNCASED);
    let vocab = definition["model"]["vocab"]
        .as_object_mut()
        .expect("the vocabulary is a map");
    for piece in LONG.iter().copied().chain(["\u{3b1}", "##\u{3b1}"]) {
        let id = vocab.len();
        vocab.insert(piece.to_owned(), json!(id));
    }
    let (library, ours) = pair(&definition);
    let mut words = Vec::new();
    for start in [
        "",
        "abcdefghijklmnop",
        "abcdefghijklmnopq",
        "abcdefghijklmnopqrstu",
        "x",
    ] {
        for rest in [
            "",
            "qrstuvwxyzabcdefg",
            "qrstuvwxyzabcdefgh",
            "rstuvwxyzabcdefghij",
            "\u{3b1}\u{3b2}\u{3b3}\u{3b4}\u{3b5}\u{3b6}\u{3b7}",
            "\u{3b1}\u{3b2}\u{3b3}\u{3b4}\u{3b5}\u{3b6}\u{3b7}\u{3b8}",
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        ] {
            words.push(format!("{start}{rest}"));
        }
    }
    for len in 1..=40 {
        words.push("abcdefghijklmnopqrstuvwxyz0123456789abcd"[..len].to_owned());
    }
    let text = words.join(" ");
    let ids = library_ids(&library, &text, false);
    assert!(
        LONG.iter()
            .all(|piece| ids.contains(&library.token_to_id(piece).expect("a piece"))),
        "every long piece is met"
    );
    assert_eq!(direct_ids(&ours, &text, false), ids);
    for word in &words {
        assert_eq!(
            direct_ids(&ours, word, false),
            library_ids(&library, word, false),
            "{word:?}"
        );
    }
}

#[test]
fn a_word_at_the_bound_is_cut_and_one_past_it_is_unknown() {
    let (library, ours) = pair(&definition(UNCASED));
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    let mut at_the_bound = vec![id("x")];
    at_the_bound.resize(100, id("##x"));
    assert_eq!(direct_ids(&ours, &"x".repeat(100), false), at_the_bound);
    assert_eq!(direct_ids(&ours, &"x".repeat(101), false), [id("[UNK]")]);
}

#[test]
fn an_added_token_is_cut_from_the_raw_text_as_it_stands() {
    let (library, ours) = pair(&definition(UNCASED));
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    assert_eq!(
        direct_ids(&ours, "hello[MASK]world", false),
        [id("hello"), id("[MASK]"), id("world")]
    );
    // The token is matched before the text is lowercased, so its lowercase
    // spelling is three words.
    assert_eq!(
        direct_ids(&ours, "[mask]", false),
        [id("["), id("m"), id("##a"), id("##s"), id("##k"), id("]")]
    );
    // A token at each end of the text, two in a row, a start that no token
    // finishes, and a token behind a run beyond ASCII, between two marks
    // and between two removed characters.
    let texts = [
        "[CLS]",
        "[CLS][SEP]",
        "[PAD]hello[PAD]",
        "[",
        "[[CLS]",
        "[CLS",
        "[CLS][",
        "x[SE[SEP]y",
        "[SEP ]",
        "a[b]c",
        "h\u{e9}[SEP]\u{e9}",
        "e\u{301}[MASK]\u{327}",
        "\u{4e2d}[UNK]\u{6587}",
        "a\u{1}[PAD]\u{1}b",
    ];
    for flags in [UNCASED, CASED] {
        let (library, ours) = pair(&definition(flags));
        for text in texts {
            for special in [false, true] {
                assert_eq!(
                    direct_ids(&ours, text, special),
                    library_ids(&library, text, special),
                    "{text:?} under {flags:?}, special tokens {special}"
                );
            }
        }
    }
}

#[test]
fn added_tokens_are_cut_leftmost_first_and_longest_first() {
    // Two tokens that start alike, one of them the start of the other; one
    // that starts inside them; one that starts with a letter and is a piece
    // too; one that starts with a space.
    let (library, ours) = pair(&with_added(UNCASED, &["<a", "<ab", "b>", "hello", " ."]));
    assert_eq!(ours.encode_path(), EncodePath::Native);
    let id = |token: &str| {
        library
            .token_to_id(token)
            .expect("a token of the tokenizer")
    };
    // The longest of the tokens that stand at one place.
    assert_eq!(direct_ids(&ours, "<abc", false), [id("<ab"), id("c")]);
    // The leftmost token: the one that starts inside it is text.
    assert_eq!(direct_ids(&ours, "<ab>", false), [id("<ab"), id("[UNK]")]);
    // A start no token finishes is a character of its class, and the next
    // byte is asked in its turn.
    assert_eq!(direct_ids(&ours, "<b>", false), [id("[UNK]"), id("b>")]);
    // A token is cut inside a word.
    assert_eq!(direct_ids(&ours, "ahello", false), [id("a"), id("hello")]);
    assert_eq!(
        direct_ids(&ours, "hellohello", false),
        [id("hello"), id("hello")]
    );
    let texts = [
        "<a",
        "<ab",
        "<abc",
        "<ab>",
        "<abb>",
        "<b>",
        "<a<ab<abb>",
        "a<ab>b",
        "<",
        "b",
        "b>b>",
        "hello",
        "Hello",
        "hell",
        "hellos",
        "ahello",
        "hellohello",
        "x .",
        " . .",
        ". .",
        "a .b>",
        "h\u{e9}<ab\u{e9}",
    ];
    for text in texts {
        for special in [false, true] {
            assert_eq!(
                direct_ids(&ours, text, special),
                library_ids(&library, text, special),
                "{text:?}, special tokens {special}"
            );
        }
    }
}

#[test]
fn a_set_of_added_tokens_the_pass_does_not_cut_is_declined() {
    // A token that starts beyond ASCII, one that starts with a byte the
    // normalizer removes, and one token more than the encoder tries.
    let many: Vec<String> = (SPECIAL.len()..=MAX_ADDED)
        .map(|n| format!("<{n}>"))
        .collect();
    let many: Vec<&str> = many.iter().map(String::as_str).collect();
    for (contents, reason) in [
        (&["\u{e9}t\u{e9}"][..], "does not start"),
        (&["\u{1}x"][..], "does not start"),
        (&many[..], "more than"),
    ] {
        let declined = declined(&with_added(UNCASED, contents));
        assert!(
            declined
                .as_deref()
                .is_some_and(|text| text.contains(reason)),
            "the added tokens {contents:?}: {declined:?}"
        );
    }
    // As many tokens as the encoder tries are taken.
    let (library, ours) = pair(&with_added(UNCASED, &many[1..]));
    assert_eq!(ours.encode_path(), EncodePath::Native);
    for text in ["<5><32>x<6", "<31><32", "a<10>b<6>"] {
        assert_eq!(
            direct_ids(&ours, text, true),
            library_ids(&library, text, true),
            "{text:?}"
        );
    }
    // Where the normalizer keeps the control characters, a token that
    // starts with one is taken.
    let kept = Flags {
        clean_text: false,
        ..UNCASED
    };
    let (library, ours) = pair(&with_added(kept, &["\u{1}x"]));
    assert_eq!(ours.encode_path(), EncodePath::Native);
    for text in ["a\u{1}xb", "\u{1}", "\u{1}y \u{1}x"] {
        assert_eq!(
            direct_ids(&ours, text, true),
            library_ids(&library, text, true),
            "{text:?}"
        );
    }
}

#[test]
fn the_frame_is_what_the_post_processor_adds() {
    let template = definition(UNCASED);
    let mut pair_processor = definition(UNCASED);
    pair_processor["post_processor"] =
        json!({"type": "BertProcessing", "sep": ["[SEP]", 3], "cls": ["[CLS]", 2]});
    let mut none = definition(UNCASED);
    none["post_processor"] = Value::Null;
    for (name, definition) in [
        ("a template", template),
        ("the pair processor", pair_processor),
        ("no post-processor", none),
    ] {
        let (library, ours) = pair(&definition);
        for special in [false, true] {
            assert_eq!(
                direct_ids(&ours, "hello world", special),
                library_ids(&library, "hello world", special),
                "{name}, special tokens {special}"
            );
        }
    }
}

#[test]
fn a_batch_encodes_as_each_text_alone() {
    let (library, ours) = pair(&definition(UNCASED));
    let batch = ours
        .encode_batch(TEXTS, true)
        .expect("the crate encodes a batch");
    assert_eq!(batch.len(), TEXTS.len());
    for (text, encoding) in TEXTS.iter().zip(&batch) {
        assert!(matches!(encoding, Encoding::Plain(_)), "{text:?}");
        assert_eq!(
            encoding.token_ids(),
            library_ids(&library, text, true),
            "{text:?}"
        );
    }
}

#[test]
fn a_configuration_the_encoder_does_not_reproduce_is_declined_with_its_reason() {
    let blocks = [
        (
            "truncation",
            json!({"direction": "Right", "max_length": 8, "strategy": "LongestFirst", "stride": 0}),
            "truncation",
        ),
        (
            "padding",
            json!({
                "strategy": "BatchLongest",
                "direction": "Right",
                "pad_to_multiple_of": null,
                "pad_id": 0,
                "pad_type_id": 0,
                "pad_token": "[PAD]",
            }),
            "padding",
        ),
        ("normalizer", json!({"type": "NFC"}), "normalizer"),
        ("normalizer", Value::Null, "normalizer"),
        (
            "pre_tokenizer",
            json!({"type": "Whitespace"}),
            "pre-tokenizer",
        ),
        (
            "post_processor",
            json!({"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}),
            "post-processor",
        ),
    ];
    for (block, value, reason) in blocks {
        let mut definition = definition(UNCASED);
        definition[block] = value;
        let declined = declined(&definition);
        assert!(
            declined
                .as_deref()
                .is_some_and(|text| text.contains(reason)),
            "a {block} block: {declined:?}"
        );
    }
    // A token the library matches after normalization is not cut from the
    // raw text as it stands.
    let mut definition = definition(UNCASED);
    definition["added_tokens"][4]["normalized"] = json!(true);
    let declined = declined(&definition);
    assert!(
        declined
            .as_deref()
            .is_some_and(|text| text.contains("added token")),
        "a normalized added token: {declined:?}"
    );
}

#[test]
fn a_declined_tokenizer_encodes_in_the_library_as_before() {
    let mut definition = definition(UNCASED);
    definition["pre_tokenizer"] = json!({"type": "Whitespace"});
    let (library, ours) = pair(&definition);
    assert_eq!(ours.encode_path(), EncodePath::Tokenizers);
    let encoding = ours
        .encode("Hello, worlds!", true)
        .expect("the crate encodes");
    assert!(matches!(encoding, Encoding::Hf(_)));
    assert_eq!(
        encoding.token_ids(),
        library_ids(&library, "Hello, worlds!", true)
    );
}

/// The table serves a build under the Unicode versions it was read under,
/// and no other: another release of the standard library's tables or of
/// the decomposition declines.
#[test]
fn the_table_serves_only_the_unicode_versions_it_was_read_under() {
    assert_eq!(
        known::BUILT,
        known::UNICODE,
        "print the lists of known.rs again"
    );
    assert!(unicode_matches(known::BUILT, known::UNICODE).is_ok());
    let (major, minor, update) = known::UNICODE.std;
    let other_std = known::Unicode {
        std: (major, minor + 1, update),
        ..known::UNICODE
    };
    let (major, minor, update) = known::UNICODE.normalization;
    let other_normalization = known::Unicode {
        normalization: (major + 1, minor, update),
        ..known::UNICODE
    };
    for built in [other_std, other_normalization] {
        let declined = unicode_matches(built, known::UNICODE).expect_err("another version");
        assert!(declined.to_string().contains("Unicode"), "{declined}");
    }
    // This build takes the direct encoder.
    let (_, ours) = pair(&definition(UNCASED));
    assert_eq!(ours.encode_path(), EncodePath::Native);
}

/// A load that sees other Unicode versions than the table's declines, and
/// encodes in the library: under every flag set, the texts of `TEXTS` with
/// and without the added tokens, as the library does.
#[test]
fn a_load_under_other_unicode_versions_encodes_in_the_library() {
    let (major, minor, update) = known::UNICODE.std;
    BUILT_UNICODE.set(Some(known::Unicode {
        std: (major + 1, minor, update),
        ..known::UNICODE
    }));
    let pairs: Vec<_> = every_flag_set()
        .map(|flags| (flags, pair(&definition(flags))))
        .collect();
    BUILT_UNICODE.set(None);
    for (flags, (library, ours)) in pairs {
        assert_eq!(ours.encode_path(), EncodePath::Tokenizers, "{flags:?}");
        for text in TEXTS {
            for special in [false, true] {
                let encoding = ours.encode(text, special).expect("the crate encodes");
                assert!(matches!(encoding, Encoding::Hf(_)), "{flags:?}");
                assert_eq!(
                    encoding.token_ids(),
                    library_ids(&library, text, special),
                    "{text:?} under {flags:?}, special tokens {special}"
                );
            }
        }
    }
}

/// The code points `accepts` holds, as inclusive ranges.
fn ranges_where(mut accepts: impl FnMut(char) -> bool) -> Vec<(u32, u32)> {
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
        if !accepts(c) {
            continue;
        }
        let code = u32::from(c);
        match ranges.last_mut() {
            Some((_, last)) if *last + 1 == code => *last = code,
            _ => ranges.push((code, code)),
        }
    }
    ranges
}

/// What the library's normalizer leaves of `text`.
fn normalized(normalizer: BertNormalizer, text: &str) -> String {
    let mut normalized = NormalizedString::from(text);
    normalizer
        .normalize(&mut normalized)
        .expect("the normalizer runs");
    normalized.get().to_owned()
}

/// Prints the tables of `classes.rs`, each class read off the library
/// itself one character at a time: what its normalizer removes under
/// `clean_text`, what it drops under `strip_accents`, and what its
/// pre-tokenizer sets apart.
///
/// Run: `cargo test -p llm-tokenizer --lib wordpiece::tests::print_the_class_tables -- --ignored --nocapture`
/// and replace the tables of the file with the output between the markers.
#[test]
#[ignore = "prints the tables of wordpiece/classes.rs"]
#[expect(clippy::print_stdout)]
fn print_the_class_tables() {
    let clean = BertNormalizer::new(true, false, Some(false), false);
    let strip = BertNormalizer::new(false, false, Some(true), false);
    let removed = ranges_where(|c| normalized(clean, &format!("a{c}b")) == "ab");
    let marks = ranges_where(|c| normalized(strip, c.encode_utf8(&mut [0; 4])).is_empty());
    let punctuation = ranges_where(|c| {
        let mut text = PreTokenizedString::from(format!("a{c}b"));
        BertPreTokenizer
            .pre_tokenize(&mut text)
            .expect("the pre-tokenizer runs");
        text.get_splits(OffsetReferential::Original, OffsetType::Byte)
            .len()
            == 3
    });
    let tables = [
        (
            "REMOVED",
            "What `clean_text` removes: NUL, the replacement character and the\n/// library's control characters.",
            removed,
        ),
        (
            "NONSPACING_MARK",
            "The marks `strip_accents` drops after the decomposition.",
            marks,
        ),
        (
            "PUNCTUATION",
            "What the pre-tokenizer sets apart as a word of its own.",
            punctuation,
        ),
    ];
    println!("\n// BEGIN");
    for (name, doc, ranges) in tables {
        println!("/// {doc}");
        println!("pub(super) const {name}: &[(u32, u32)] = &[");
        for (first, last) in ranges {
            println!("    (0x{first:04X}, 0x{last:04X}),");
        }
        println!("];");
        println!();
    }
    println!("// END");
}

/// The text of `known.rs` below its marker, read off the library: the
/// blocks the table holds beyond those with a removed character or a
/// whitespace (each block with a character beyond ASCII the library does
/// not leave as itself under some rule set, the ideographs and the
/// syllables apart), and, for every character beyond ASCII in a block the
/// table holds, where what an uncased normalizer and the pre-tokenizer make
/// of it alone (`known_entry_of`) is not what its classes give
/// (`known_default_of`). It reads the table of `known` nowhere, so it
/// prints what the table should be, not what it is.
fn known_lists() -> String {
    let mut more_blocks: Vec<u32> = (0x80..=0x10_FFFF)
        .filter_map(char::from_u32)
        .filter(|&c| !removed(c) && !c.is_whitespace() && !by_rule(c) && !plain(c))
        .map(|c| u32::from(c) >> 8)
        .collect();
    more_blocks.dedup();
    let mut held_blocks = vec![false; 0x1100];
    for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
        if removed(c) || c.is_whitespace() {
            held_blocks[(u32::from(c) >> 8) as usize] = true;
        }
    }
    for &block in &more_blocks {
        held_blocks[block as usize] = true;
    }
    let (mut joins, mut alone) = (Vec::new(), Vec::new());
    let (mut general, mut alone_in_run, mut starters) = (Vec::new(), Vec::new(), Vec::new());
    let held = (0x80..=0x10_FFFF)
        .filter_map(char::from_u32)
        .filter(|&c| held_blocks[(u32::from(c) >> 8) as usize]);
    for c in held {
        let entry = known_entry_of(c);
        if entry == known_default_of(c) {
            continue;
        }
        let (kind, to) = (entry & !known::CHAR_MASK, entry & known::CHAR_MASK);
        let code = u32::from(c);
        match kind {
            known::JOINS => joins.push(format!("(0x{code:04X}, 0x{to:04X}),")),
            known::ALONE => alone.push(format!("(0x{code:04X}, 0x{to:04X}),")),
            known::ALONE_IN_RUN => alone_in_run.push(format!("0x{code:04X},")),
            known::STARTERS => starters.push(format!("0x{code:04X},")),
            _ => general.push(format!("0x{code:04X},")),
        }
    }
    let more_blocks: Vec<String> = more_blocks
        .iter()
        .map(|block| format!("0x{block:02X},"))
        .collect();
    let lists = [
        (
            "JOINS_AS: &[(u32, u32)]",
            "The characters that leave one other character, which joins the word.",
            joins,
            5,
        ),
        (
            "ALONE_AS: &[(u32, u32)]",
            "The characters that leave one other character, a word of its own.",
            alone,
            5,
        ),
        (
            "TO_GENERAL: &[u32]",
            "The characters that take the general path.",
            general,
            10,
        ),
        (
            "ALONE_IN_RUN_AS: &[u32]",
            "The characters of the entry `ALONE_IN_RUN`.",
            alone_in_run,
            10,
        ),
        (
            "STARTERS_AS: &[u32]",
            "The characters of the entry `STARTERS`.",
            starters,
            10,
        ),
        (
            "MORE_BLOCKS: &[u32]",
            "The blocks with a character beyond ASCII the library does not leave as\n/// itself under some rule set (the ideographs and the syllables apart).",
            more_blocks,
            12,
        ),
    ];
    let mut text = String::new();
    for (name, doc, items, per_line) in lists {
        text.push_str(&format!(
            "\n/// {doc}\n#[rustfmt::skip]\nconst {name} = &[\n"
        ));
        for line in items.chunks(per_line) {
            text.push_str(&format!("    {}\n", line.join(" ")));
        }
        text.push_str("];\n");
    }
    let built = known::BUILT;
    text.push_str(&format!(
        "\n/// The Unicode versions the lists were read under.\n#[rustfmt::skip]\n\
         pub(super) const UNICODE: Unicode = Unicode {{ std: {:?}, normalization: {:?} }};\n",
        built.std, built.normalization
    ));
    text
}

/// The line in `known.rs` below which its generated lists stand.
const KNOWN_MARKER: &str = "// GENERATED: everything below this line.";

/// Whether `file`, a text of `known.rs`, holds `lists` below its marker:
/// line for line, so that a checkout with CRLF endings holds them too, and
/// without blank lines at either end of the generated part, so that what
/// is pasted below the marker may start or end with one or not.
fn holds_the_lists(file: &str, lists: &str) -> bool {
    let mut lines = file.lines();
    if !lines.any(|line| line == KNOWN_MARKER) {
        return false;
    }
    let trim = |lines: &[&str]| -> (usize, usize) {
        let first = lines
            .iter()
            .position(|line| !line.is_empty())
            .unwrap_or(lines.len());
        let last = lines
            .iter()
            .rposition(|line| !line.is_empty())
            .map_or(first, |at| at + 1);
        (first, last)
    };
    let ours: Vec<&str> = lines.collect();
    let theirs: Vec<&str> = lists.lines().collect();
    let ((a, b), (c, d)) = (trim(&ours), trim(&theirs));
    ours[a..b] == theirs[c..d]
}

/// `known.rs` below its marker is what `known_lists` prints from the
/// library, line for line: a dependency or a compiler that moves what the
/// library makes of a character, or an edit of the lists by hand, fails
/// here (print the lists again with `print_the_known_lists`).
#[test]
fn the_lists_of_known_are_what_the_library_makes() {
    assert!(
        holds_the_lists(include_str!("known.rs"), &known_lists()),
        "known.rs below its marker is not what the library makes; print it again with\n\
         cargo test -p llm-tokenizer --lib wordpiece::tests::print_the_known_lists -- --ignored --nocapture"
    );
}

/// The comparison of the lists reads lines: `known.rs` holds them with LF
/// and with CRLF endings, and with no blank line, one or two between the
/// marker and the lists (each layout is made here, whichever the file
/// has); with one entry changed, or without its marker, it does not. The
/// file is read with LF endings whichever this checkout has, so that the
/// CRLF text made of it here is one.
#[test]
fn the_lists_of_known_compare_line_for_line() {
    let file = include_str!("known.rs").replace("\r\n", "\n");
    let lists = known_lists();
    let marker_line = format!("\n{KNOWN_MARKER}\n");
    let (head, below) = file
        .split_once(&marker_line)
        .expect("known.rs has its marker line");
    let below = below.trim_start_matches('\n');
    for blank_lines in ["", "\n", "\n\n"] {
        let laid_out = format!("{head}{marker_line}{blank_lines}{below}");
        assert!(holds_the_lists(&laid_out, &lists), "LF, {blank_lines:?}");
        let crlf = laid_out.replace('\n', "\r\n");
        assert!(holds_the_lists(&crlf, &lists), "CRLF, {blank_lines:?}");
    }
    let changed = file.replacen("(0x0410, 0x0430)", "(0x0410, 0x0431)", 1);
    assert_ne!(changed, file, "known.rs maps U+0410 to U+0430");
    assert!(!holds_the_lists(&changed, &lists));
    assert!(!holds_the_lists(&changed.replace('\n', "\r\n"), &lists));
    assert!(!holds_the_lists(
        &file.replace(KNOWN_MARKER, "// moved"),
        &lists
    ));
}

/// Pure ASCII words, mixed-case ASCII words across the stack buffer edge,
/// ASCII punctuation runs, control and whitespace bytes, CJK ideographs,
/// alternate prefixes and unknown tokens, and `max_input_chars_per_word`
/// borders (including 0, 1, 5, 31, 32, 33) match `tokenizers` under every
/// normalizer rule set, both alone and in batches across eight threads.
#[test]
fn direct_ascii_punctuation_and_ideograph_roads_match_the_library() {
    let mut all_ascii_punct = String::new();
    for byte in 0x21u8..=0x7E {
        let ch = char::from(byte);
        if ch.is_ascii_punctuation() {
            all_ascii_punct.push(ch);
        }
    }
    let borders: Vec<String> = vec![
        String::new(),
        " ".into(),
        "a".into(),
        "A".into(),
        "hello world".into(),
        "Hello, World!".into(),
        "HELLO WORLD".into(),
        "hellO worlD".into(),
        "heLLo".into(),
        "hello,world".into(),
        "Hello,World!".into(),
        "a.b,c!d?e-f'g\"h:i;j/k(l)m[n]o{p}q".into(),
        all_ascii_punct.clone(),
        format!("prefix{all_ascii_punct}suffix"),
        "hello\u{00e9} world".into(),
        "Hello\u{00e9} World".into(),
        "a\u{0301} A\u{0301} cafe\u{0301} CAFE\u{0301}".into(),
        "hello\0world Hello\x01World foo\x1fbar\x7fbaz".into(),
        "a\tb\nc\rd\x0be\x0cf g".into(),
        "hello[MASK]world Hello[world [CLS]hello[SEP]".into(),
        "hello\u{4e2d}\u{6587}world Hello\u{f900}World".into(),
        "unaffable Unaffable UNAFFABLE unaffables".into(),
        "a".repeat(31),
        "a".repeat(32),
        "a".repeat(33),
        "A".repeat(31),
        "A".repeat(32),
        "A".repeat(33),
        format!("{}A", "a".repeat(30)),
        format!("{}A", "a".repeat(31)),
        format!("{}A", "a".repeat(32)),
        format!("{},{}", "A".repeat(31), "A".repeat(32)),
        format!("{} {}", "A".repeat(32), "A".repeat(33)),
        format!("{}\u{00e9}", "A".repeat(31)),
        format!("{}\0x", "A".repeat(31)),
        "x".repeat(99),
        "x".repeat(100),
        "x".repeat(101),
        "X".repeat(99),
        "X".repeat(100),
        "X".repeat(101),
        "a".repeat(2048),
    ];

    for flags in every_flag_set() {
        let mut def = definition(flags);
        // Distinct cased and uncased entries so skipping or wrongly applying
        // lowercase changes ids immediately.
        let vocab = def["model"]["vocab"].as_object_mut().expect("vocab map");
        let next = vocab.len() as u64;
        vocab.insert("Hello".into(), json!(next));
        vocab.insert("HELLO".into(), json!(next + 1));
        vocab.insert("World".into(), json!(next + 2));
        vocab.insert("hellO".into(), json!(next + 3));
        let (lib, ours) = pair(&def);
        assert_eq!(ours.encode_path(), EncodePath::Native, "{flags:?}");
        for text in &borders {
            for special in [false, true] {
                assert_eq!(
                    direct_ids(&ours, text, special),
                    library_ids(&lib, text, special),
                    "{text:?} under {flags:?}, special {special}"
                );
            }
        }
    }

    // Exact `max_input_chars_per_word` borders across 0, 1, 5, 31, 32, 33,
    // plus alternate continuation prefix and unknown token.
    for bound in [0usize, 1, 5, 31, 32, 33] {
        for (flags, prefix, unk) in [
            (UNCASED, "##", "[UNK]"),
            (CASED, "@@", "<unk>"),
            (
                Flags {
                    clean_text: false,
                    handle_chinese_chars: false,
                    strip_accents: Some(false),
                    lowercase: true,
                },
                "",
                "[UNK]",
            ),
        ] {
            let mut def = definition(flags);
            def["model"]["max_input_chars_per_word"] = json!(bound);
            def["model"]["continuing_subword_prefix"] = json!(prefix);
            def["model"]["unk_token"] = json!(unk);
            let vocab = def["model"]["vocab"].as_object_mut().expect("vocab map");
            let mut next = vocab.len() as u64;
            if !vocab.contains_key(unk) {
                vocab.insert(unk.into(), json!(next));
                next += 1;
            }
            if !prefix.is_empty() && prefix != "##" {
                for ch in ['a', 'b', 'x', 'o'] {
                    vocab.insert(format!("{prefix}{ch}"), json!(next));
                    next += 1;
                }
            }
            let (lib, ours) = pair(&def);
            assert_eq!(ours.encode_path(), EncodePath::Native);
            let mut cases = vec![
                String::new(),
                ".".into(),
                "a.b".into(),
                "\u{4e2d}".into(),
                "\u{f900}".into(),
            ];
            for len in [bound.saturating_sub(1), bound, bound + 1] {
                if len > 0 {
                    cases.push("a".repeat(len));
                    cases.push("A".repeat(len));
                    cases.push(format!("{}.", "a".repeat(len)));
                    cases.push(format!("{}.", "A".repeat(len)));
                    cases.push("\u{00e9}".repeat(len));
                    cases.push(format!("{}\0", "a".repeat(len)));
                }
            }
            for text in &cases {
                assert_eq!(
                    direct_ids(&ours, text, false),
                    library_ids(&lib, text, false),
                    "bound={bound} prefix={prefix:?} unk={unk:?} text={text:?}"
                );
            }
        }
    }

    // Eight-thread concurrent and batch encoding parity.
    let (lib, ours) = pair(&definition(UNCASED));
    let expected: Vec<Vec<u32>> = borders.iter().map(|t| library_ids(&lib, t, true)).collect();
    let batch = ours
        .encode_batch(
            &borders.iter().map(String::as_str).collect::<Vec<_>>(),
            true,
        )
        .expect("batch");
    let batch_ids: Vec<Vec<u32>> = batch.into_iter().map(Encoding::into_token_ids).collect();
    assert_eq!(batch_ids, expected);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for (text, want) in borders.iter().zip(&expected) {
                    assert_eq!(&direct_ids(&ours, text, true), want);
                }
            });
        }
    });
}

/// Covers the two borders of the direct ASCII road on an uncased model:
/// 1. Upper-case and mixed-case words of 32, 33, and 34 bytes (specifically
///    lowercase runs of 31, 32, and 33 bytes followed by an uppercase letter,
///    which test the `< 32` stack-buffer boundary without overflowing `[0u8; 32]`).
/// 2. Every one of the 32 ASCII punctuation marks (`0x21..=0x7E`, including `'~'`)
///    carrying a distinct non-`[UNK]` vocabulary id, both standalone and beside
///    ASCII words.
#[test]
fn uppercase_stack_buffer_borders_and_every_ascii_punctuation_match_the_library() {
    let mut def = definition(UNCASED);
    let vocab = def["model"]["vocab"].as_object_mut().expect("vocab map");
    let mut next = vocab.len() as u64;
    let mut punct_chars = Vec::new();
    for byte in 0x21u8..=0x7E {
        let ch = char::from(byte);
        if ch.is_ascii_punctuation() {
            punct_chars.push(ch);
            let s = ch.to_string();
            if !vocab.contains_key(&s) {
                vocab.insert(s, json!(next));
                next += 1;
            }
        }
    }
    assert_eq!(punct_chars.len(), 32, "expected 32 ASCII punctuation marks");
    // Distinct whole-word entries at 32, 33, and 34 lowercase 'a's so any
    // truncation or mis-split around the 32-byte stack buffer changes ids.
    for len in [32usize, 33, 34] {
        let word = "a".repeat(len);
        if !vocab.contains_key(&word) {
            vocab.insert(word, json!(next));
            next += 1;
        }
    }
    let (lib, ours) = pair(&def);
    assert_eq!(ours.encode_path(), EncodePath::Native);
    let unk = lib.token_to_id("[UNK]").expect("unk id");

    // Every one of the 32 ASCII punctuation marks resolves to its exact id (not [UNK]).
    for &ch in &punct_chars {
        let single = ch.to_string();
        let want = library_ids(&lib, &single, false);
        assert_ne!(want, vec![unk], "punctuation {ch:?} must be in vocab");
        assert_eq!(direct_ids(&ours, &single, false), want, "single {ch:?}");
        for sample in [
            format!("hello{ch}world"),
            format!("Hello{ch}World"),
            format!(" {ch} "),
            format!("{ch}{ch}"),
        ] {
            assert_eq!(
                direct_ids(&ours, &sample, false),
                library_ids(&lib, &sample, false),
                "punct sample {sample:?}"
            );
        }
    }

    // Upper-case and lowercase-prefix+upper-case words of 32, 33, and 34 bytes
    // on the uncased model.
    let upper_cases = [
        "A".repeat(32),
        "A".repeat(33),
        "A".repeat(34),
        format!("{}A", "a".repeat(31)),
        format!("{}A", "a".repeat(32)),
        format!("{}A", "a".repeat(33)),
        format!("{}Ab", "a".repeat(32)),
        format!("{}Ab", "a".repeat(33)),
        format!("{} {}", "A".repeat(33), "A".repeat(34)),
        format!("{}~{}", "a".repeat(33), "A".repeat(33)),
    ];
    for text in &upper_cases {
        for special in [false, true] {
            assert_eq!(
                direct_ids(&ours, text, special),
                library_ids(&lib, text, special),
                "upper border {text:?} special={special}"
            );
        }
    }
}

/// A one-byte ASCII word that the whole-word lookup has just missed leaves
/// the split no shorter prefix to try (`len == 0` in `pieces_from`): the word
/// is the unknown token, as in the library. The arm is reached from the
/// unchanged ASCII road (a control byte, which is a letter when `clean_text`
/// is off) and from the lowering buffer (an upper-case letter whose lower
/// form the vocabulary lacks).
#[test]
fn one_byte_word_missing_from_the_vocabulary_is_the_unknown_token() {
    let def = definition(Flags {
        clean_text: false,
        ..UNCASED
    });
    let (lib, ours) = pair(&def);
    assert_eq!(ours.encode_path(), EncodePath::Native);
    let unk = lib.token_to_id("[UNK]").expect("unk id");
    assert_eq!(library_ids(&lib, "\u{1}", false), vec![unk]);
    for text in ["\u{1}", "a \u{1}.", "\u{1} \u{1}", "\u{1}.", "b\u{1}"] {
        assert_eq!(
            direct_ids(&ours, text, false),
            library_ids(&lib, text, false),
            "{text:?}"
        );
    }

    // Without `q` (its id handed to a filler so the ids stay dense), `Q` is
    // lowered in the stack buffer, misses whole and has no shorter prefix.
    let mut def = definition(UNCASED);
    let vocab = def["model"]["vocab"].as_object_mut().expect("vocab map");
    let id = vocab.remove("q").expect("the fixture holds q");
    vocab.insert("qfiller".to_owned(), id);
    let (lib, ours) = pair(&def);
    assert_eq!(ours.encode_path(), EncodePath::Native);
    let unk = lib.token_to_id("[UNK]").expect("unk id");
    assert_eq!(library_ids(&lib, "Q", false), vec![unk]);
    for text in ["Q", "Q.", "q", "a Q b", "Q Q", "Qa"] {
        assert_eq!(
            direct_ids(&ours, text, false),
            library_ids(&lib, text, false),
            "{text:?}"
        );
    }
}

/// Prints the text of `known.rs` below its marker (`known_lists`), the
/// lists that amend what the classes give, read off the library.
///
/// Run: `cargo test -p llm-tokenizer --lib wordpiece::tests::print_the_known_lists -- --ignored --nocapture`
/// and replace everything below the file's marker line with the lines the
/// output holds between the lines `// BEGIN` and `// END`, not those two.
#[test]
#[ignore = "prints the lists of wordpiece/known.rs"]
#[expect(clippy::print_stdout)]
fn print_the_known_lists() {
    print!("\n// BEGIN\n{}// END\n", known_lists());
}
