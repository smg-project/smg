//! The direct Unigram encoder against `tokenizers` itself, on a small
//! tokenizer built in the test: the best path of a word and the paths of
//! equal score, characters no piece covers, the word marker, a character map
//! with an entry of every kind over every short text of the characters it
//! touches, the added tokens, the frame, and the configurations the encoder
//! declines.

use std::{cell::Cell, ops::RangeInclusive};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use tokenizers::{models::ModelWrapper, tokenizer::Model, Tokenizer};

use super::UnigramEncoder;
use crate::{
    encode_path::EncodePath,
    huggingface::HuggingFaceTokenizer,
    traits::{Encoder, Encoding},
};

/// The word marker.
const MARKER: &str = "\u{2581}";

/// The added tokens, at the ids 0 to 2. The last is the unknown piece.
const SPECIAL: &[&str] = &["<pad>", "</s>", "<unk>"];

/// The pieces behind the added tokens, each with its score. A letter costs
/// 2, so `ab`, `bc` and `abc` score as their letters do, and the marker
/// with `a` as the two apart: which of two paths of one score a word takes
/// is the library's rule. `ca` and the marker with `ab` score higher than
/// their parts, `aa` lower.
const PIECES: &[(&str, f64)] = &[
    ("\u{2581}", -2.0),
    ("a", -2.0),
    ("b", -2.0),
    ("c", -2.0),
    ("ab", -4.0),
    ("bc", -4.0),
    ("abc", -6.0),
    ("ca", -3.0),
    ("aa", -5.0),
    ("\u{2581}a", -4.0),
    ("\u{2581}ab", -5.0),
    // What the character map of `MAP` makes of its entries.
    ("x", -2.0),
    ("y", -2.0),
    ("z", -2.0),
    ("A", -2.0),
    ("\u{4e2d}", -3.0),
];

/// The entries of the character map, one of each kind: a control character
/// that becomes a space, a carriage return (one cluster with a line feed
/// after it), a character that takes the next one into its cluster, a
/// letter and its mark as one entry, a compatibility form, and a character
/// that goes.
const MAP: &[(&str, &str)] = &[
    ("\t", " "),
    ("\r", "x"),
    ("\u{600}", "y"),
    ("a\u{301}", "z"),
    ("\u{ff21}", "A"),
    ("\u{ad}", ""),
];

/// Texts that reach every step: nothing, whitespace of every kind and in
/// runs, control characters, marks and clusters, characters no piece
/// covers, the marker and the added tokens typed in the text.
const TEXTS: &[&str] = &[
    "",
    " ",
    "abc",
    "a b  c\tab\nbc\r\ncab",
    "  abc  ",
    "\u{a0}a\u{3000}b\u{2028}c",
    "a\u{1}b\u{7f}c",
    "a\u{301}b a\u{301}\u{301} \u{301}a",
    "\u{600}a \u{600}\u{600}b",
    "\u{ff21}\u{ff21}b \u{ad}a\u{ad}",
    "\u{4e2d}\u{6587} a\u{4e2d}b\u{6587}\u{6587}c",
    "\u{1f600} a\u{1f600}b \u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}",
    "\u{2581}a a\u{2581}b \u{2581}\u{2581} c\u{2581}",
    "a</s>b <pad> </s></s> <unk>c",
    "<pad",
    "x\u{e0000}y\u{10ffff}z",
];

/// A precompiled character map of `entries` (a text and what it becomes) as
/// a tokenizer file carries it (an entry may be any bytes, a part of a
/// character too): the size of the trie in bytes, the trie,
/// then the replacements, each ended by a zero byte. The trie is a double
/// array laid out the plain way: the node of every prefix of an entry has a
/// block of 256 units of its own, one for each byte that may follow it, and
/// the first unit of the block holds the place of the replacement when the
/// prefix is a whole entry.
fn character_map<K: AsRef<[u8]>>(entries: &[(K, &str)]) -> String {
    const HAS_VALUE: u32 = 1 << 8;
    const VALUE: u32 = 1 << 31;
    let unit_of = |value: usize| u32::try_from(value).expect("a small character map");
    // The prefixes, the empty one first: each is a node, and node `n` has
    // block `n + 1`.
    let mut prefixes: Vec<&[u8]> = vec![&[]];
    for (from, _) in entries {
        let from = from.as_ref();
        for end in 1..=from.len() {
            let prefix = &from[..end];
            if !prefixes.contains(&prefix) {
                prefixes.push(prefix);
            }
        }
    }
    let block_of = |prefix: &[u8]| {
        let node = prefixes
            .iter()
            .position(|known| *known == prefix)
            .expect("a prefix of an entry");
        256 * (node + 1)
    };
    let mut units = vec![0u32; 256 * (prefixes.len() + 1)];
    let mut replacements = Vec::new();
    for prefix in &prefixes {
        // The unit of a node lives in the block of its parent, at its last
        // byte, and the root at 0. It names that byte and, as an offset
        // from its own place, its block.
        let (at, byte) = match prefix.split_last() {
            None => (0, 0),
            Some((last, parent)) => (block_of(parent) + usize::from(*last), u32::from(*last)),
        };
        let block = block_of(prefix);
        units[at] = unit_of(at ^ block) << 10 | byte;
        if let Some((_, to)) = entries.iter().find(|(from, _)| from.as_ref() == *prefix) {
            units[at] |= HAS_VALUE;
            units[block] = VALUE | unit_of(replacements.len());
            replacements.extend_from_slice(to.as_bytes());
            replacements.push(0);
        }
    }
    let mut bytes = unit_of(units.len() * 4).to_le_bytes().to_vec();
    bytes.extend(units.iter().flat_map(|unit| unit.to_le_bytes()));
    bytes.extend(replacements);
    STANDARD.encode(bytes)
}

/// A tokenizer file of the shape the encoder takes.
fn definition() -> Value {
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
    let vocabulary: Vec<Value> = SPECIAL
        .iter()
        .map(|piece| json!([piece, 0.0]))
        .chain(PIECES.iter().map(|(piece, score)| json!([piece, score])))
        .collect();
    let metaspace = json!({
        "type": "Metaspace",
        "replacement": MARKER,
        "prepend_scheme": "always",
        "split": true,
    });
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "Precompiled", "precompiled_charsmap": character_map(MAP)},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [{"type": "WhitespaceSplit"}, metaspace.clone()],
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {
                "</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]},
            },
        },
        "decoder": metaspace,
        "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": vocabulary,
            "byte_fallback": false,
        },
    })
}

/// `definition()` with `value` at `place`, a JSON pointer.
fn changed(place: &str, value: Value) -> Value {
    let mut definition = definition();
    *definition
        .pointer_mut(place)
        .expect("a place of the definition") = value;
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
    UnigramEncoder::from_tokenizer(&*library(definition))
        .err()
        .map(|declined| declined.to_string())
}

/// Every text of up to `longest` of the `letters`, the empty one first.
fn texts_of(letters: &[&str], longest: usize) -> Vec<String> {
    let mut texts = vec![String::new()];
    let mut last = texts.clone();
    for _ in 0..longest {
        last = last
            .iter()
            .flat_map(|text| letters.iter().map(move |letter| format!("{text}{letter}")))
            .collect();
        texts.extend(last.iter().cloned());
    }
    texts
}

#[test]
fn a_word_takes_the_path_of_the_highest_score() {
    let (library, ours) = pair(&definition());
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    assert_eq!(ours.encode_path(), EncodePath::Native);
    // `bc` is the longest piece at `b`, and `b` with `ca` scores higher.
    assert_eq!(
        direct_ids(&ours, "bca", false),
        [id(MARKER), id("b"), id("ca")]
    );
    // The marker with `ab` scores higher than the marker and `abc`.
    assert_eq!(direct_ids(&ours, "abc", false), [id("\u{2581}ab"), id("c")]);
    // Of two paths of one score, the one whose last piece starts first.
    assert_eq!(direct_ids(&ours, "a", false), [id("\u{2581}a")]);
    assert_eq!(direct_ids(&ours, "bc", false), [id(MARKER), id("bc")]);
}

#[test]
fn every_short_word_encodes_as_the_library_does() {
    let (library, ours) = pair(&definition());
    for text in texts_of(&["a", "b", "c"], 7) {
        assert_eq!(
            direct_ids(&ours, &text, false),
            library_ids(&library, &text, false),
            "{text:?}"
        );
    }
}

#[test]
fn characters_no_piece_covers_are_one_unknown_piece() {
    let (library, ours) = pair(&definition());
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    assert_eq!(
        direct_ids(&ours, "a\u{6587}b", false),
        [id("\u{2581}a"), id("<unk>"), id("b")]
    );
    // Two in a row are one piece.
    assert_eq!(
        direct_ids(&ours, "a\u{6587}\u{1f600}b", false),
        [id("\u{2581}a"), id("<unk>"), id("b")]
    );
    // A word of them alone keeps its marker.
    assert_eq!(
        direct_ids(&ours, "\u{6587} \u{6587}", false),
        [id(MARKER), id("<unk>"), id(MARKER), id("<unk>")]
    );
}

#[test]
fn the_marker_starts_every_word_and_every_piece_after_a_marker() {
    let (library, ours) = pair(&definition());
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    // A run of whitespace of any kind ends a word once.
    assert_eq!(
        direct_ids(&ours, " a \u{3000}\n b ", false),
        [id("\u{2581}a"), id(MARKER), id("b")]
    );
    // A marker typed in the text starts a piece as the one before a word
    // does, and a word that starts with one gets no second.
    assert_eq!(
        direct_ids(&ours, "a\u{2581}b", false),
        [id("\u{2581}a"), id(MARKER), id("b")]
    );
    assert_eq!(direct_ids(&ours, "\u{2581}a", false), [id("\u{2581}a")]);
    assert_eq!(
        direct_ids(&ours, "\u{2581}\u{2581}", false),
        [id(MARKER), id(MARKER)]
    );
}

#[test]
fn the_character_map_changes_a_text_as_the_library_does() {
    let (library, ours) = pair(&definition());
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    // A carriage return and the line feed after it are one cluster, and
    // the entry of the first replaces both: the word goes on.
    assert_eq!(
        direct_ids(&ours, "a\r\nb", false),
        [id("\u{2581}a"), id("x"), id("b")]
    );
    assert_eq!(
        direct_ids(&ours, "a\rb\nb", false),
        [id("\u{2581}a"), id("x"), id("b"), id(MARKER), id("b")]
    );
    // The letter after this character is in its cluster and goes with it.
    assert_eq!(
        direct_ids(&ours, "\u{600}ab", false),
        [id(MARKER), id("y"), id("b")]
    );
    // A letter the map keeps alone is half of an entry with its mark.
    assert_eq!(
        direct_ids(&ours, "a\u{301}b", false),
        [id(MARKER), id("z"), id("b")]
    );
    assert_eq!(
        direct_ids(&ours, "\u{ff21}b a\tb", false),
        [
            id(MARKER),
            id("A"),
            id("b"),
            id("\u{2581}a"),
            id(MARKER),
            id("b")
        ]
    );
    // A character that goes leaves its neighbours one word.
    assert_eq!(direct_ids(&ours, "a\u{ad}b", false), [id("\u{2581}ab")]);
    let letters = [
        "a", "b", " ", "\t", "\r", "\n", "\u{301}", "\u{600}", "\u{ff21}", "\u{ad}",
    ];
    for text in texts_of(&letters, 4) {
        assert_eq!(
            direct_ids(&ours, &text, false),
            library_ids(&library, &text, false),
            "{text:?}"
        );
    }
}

#[test]
fn an_added_token_is_cut_from_the_raw_text_as_it_stands() {
    let (library, ours) = pair(&definition());
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    // The text after the token starts a word of its own.
    assert_eq!(
        direct_ids(&ours, "a</s>b", false),
        [id("\u{2581}a"), id("</s>"), id(MARKER), id("b")]
    );
    for text in [
        "</s>",
        "<pad></s>",
        "a <unk> b",
        "</s",
        "a\t</s>\u{301}",
        "\u{600}</s>a",
    ] {
        assert_eq!(
            direct_ids(&ours, text, true),
            library_ids(&library, text, true),
            "{text:?}"
        );
    }
}

#[test]
fn the_encoder_cuts_added_tokens_with_its_own_matcher() {
    let library = library(&definition());
    let Ok(encoder) = UnigramEncoder::from_tokenizer(&*library) else {
        panic!("the encoder takes the definition");
    };
    for text in ["a</s>b", "<pad></s>", "a <unk> b"] {
        assert_eq!(
            encoder.encode(&*library, text, true),
            Some(library_ids(&library, text, true)),
            "{text:?}"
        );
    }
}

#[test]
fn the_frame_is_what_the_post_processor_adds() {
    let template = definition();
    let none = changed("/post_processor", Value::Null);
    for (name, definition) in [("a template", template), ("no post-processor", none)] {
        let (library, ours) = pair(&definition);
        for special in [false, true] {
            for text in TEXTS {
                assert_eq!(
                    direct_ids(&ours, text, special),
                    library_ids(&library, text, special),
                    "{name}, special tokens {special}: {text:?}"
                );
            }
        }
    }
}

#[test]
fn a_word_longer_than_any_piece_encodes_as_the_library_does() {
    let (library, ours) = pair(&definition());
    let text = format!("{}\u{6587}{}", "abc".repeat(2000), "cab".repeat(2000));
    assert_eq!(
        direct_ids(&ours, &text, true),
        library_ids(&library, &text, true)
    );
}

#[test]
fn a_long_piece_is_asked_only_where_its_first_byte_stands() {
    // Pieces of 64, 65 and 300 bytes, all of `b`: the paths over them, and
    // of two paths of one score the one kept, are the library's.
    let mut definition = definition();
    let vocabulary = definition["model"]["vocab"]
        .as_array_mut()
        .expect("the vocabulary of the definition");
    for (len, score) in [(64, -7.0), (65, -8.0), (300, -9.0)] {
        vocabulary.push(json!(["b".repeat(len), score]));
    }
    let (library, ours) = pair(&definition);
    for len in [63, 64, 65, 66, 129, 299, 300, 301, 365, 664] {
        for text in ["b".repeat(len), format!("a{}c", "b".repeat(len))] {
            assert_eq!(
                direct_ids(&ours, &text, true),
                library_ids(&library, &text, true),
                "{len} of `b`"
            );
        }
    }
    // A word of `a` asks the model for the lengths that pieces with its
    // first bytes have (three with the marker's, three with `a`), not for
    // every length up to the longest piece.
    let Ok(encoder) = UnigramEncoder::from_tokenizer(&*library) else {
        panic!("the encoder takes the definition");
    };
    let ModelWrapper::Unigram(model) = library.get_model() else {
        panic!("the model of the definition is Unigram");
    };
    let word = format!("{MARKER}{}", "a".repeat(2000));
    let asked = Cell::new(0_usize);
    let (mut best, mut ids) = (Vec::new(), Vec::new());
    encoder.best_path(
        |text| {
            asked.set(asked.get() + 1);
            model.token_to_id(text)
        },
        &word,
        &mut best,
        &mut ids,
    );
    assert_eq!(ids, library_ids(&library, &word[MARKER.len()..], false));
    assert!(asked.get() <= 3 * 2001, "{} texts asked", asked.get());
}

#[test]
fn pieces_of_30_to_34_bytes_encode_as_the_library_does() {
    // Pieces of 30 to 34 bytes of `b`: where each starts, ends a word, and
    // ends one byte short of a word's end, the paths are the library's.
    let mut definition = definition();
    let vocabulary = definition["model"]["vocab"]
        .as_array_mut()
        .expect("the vocabulary of the definition");
    for (len, score) in [(30, -6.5), (31, -6.6), (32, -6.7), (33, -6.8), (34, -6.9)] {
        vocabulary.push(json!(["b".repeat(len), score]));
    }
    let (library, ours) = pair(&definition);
    for len in 28..=36 {
        for text in [
            "b".repeat(len),
            format!("a{}", "b".repeat(len)),
            format!("{}c", "b".repeat(len)),
        ] {
            assert_eq!(
                direct_ids(&ours, &text, true),
                library_ids(&library, &text, true),
                "{len} of `b`"
            );
        }
    }
}

#[test]
fn texts_of_one_kind_throughout_encode_as_the_library_does() {
    // One character, spaces alone, characters no piece covers, the marker,
    // and one piece over and over: each in a run of every length to 70.
    let (library, ours) = pair(&definition());
    for unit in ["a", " ", "\u{6587}", "\u{1f600}", MARKER, "ca", "abc"] {
        for count in 0..=70 {
            let text = unit.repeat(count);
            assert_eq!(
                direct_ids(&ours, &text, true),
                library_ids(&library, &text, true),
                "{count} of {unit:?}"
            );
        }
    }
}

#[test]
fn a_text_no_piece_of_its_length_starts_and_ends_like_is_not_asked() {
    // `aa` is a piece and `aaa` is not, nor any piece of three bytes that
    // starts with `a` and ends with `aa`: a word of `a` asks the model for
    // `a` and `aa` at each `a`, not for `aaa`.
    let library = library(&definition());
    let Ok(encoder) = UnigramEncoder::from_tokenizer(&*library) else {
        panic!("the encoder takes the definition");
    };
    let ModelWrapper::Unigram(model) = library.get_model() else {
        panic!("the model of the definition is Unigram");
    };
    let word = format!("{MARKER}{}", "a".repeat(2000));
    let asked = Cell::new(0_usize);
    let (mut best, mut ids) = (Vec::new(), Vec::new());
    encoder.best_path(
        |text| {
            asked.set(asked.get() + 1);
            model.token_to_id(text)
        },
        &word,
        &mut best,
        &mut ids,
    );
    assert_eq!(ids, library_ids(&library, &word[MARKER.len()..], false));
    assert!(asked.get() <= 2 * 2001, "{} texts asked", asked.get());
}

#[test]
fn a_run_of_unknown_characters_no_piece_starts_like_is_not_asked() {
    // No piece starts with the first byte of `文`: the run of them is one
    // unknown piece, and its text is not asked of the model.
    let library = library(&definition());
    let Ok(encoder) = UnigramEncoder::from_tokenizer(&*library) else {
        panic!("the encoder takes the definition");
    };
    let ModelWrapper::Unigram(model) = library.get_model() else {
        panic!("the model of the definition is Unigram");
    };
    let run = "\u{6587}".repeat(100);
    let word = format!("{MARKER}{run}");
    let asked = std::cell::RefCell::new(Vec::new());
    let (mut best, mut ids) = (Vec::new(), Vec::new());
    encoder.best_path(
        |text| {
            asked.borrow_mut().push(text.to_owned());
            model.token_to_id(text)
        },
        &word,
        &mut best,
        &mut ids,
    );
    assert_eq!(ids, library_ids(&library, &run, false));
    assert!(!asked.borrow().contains(&run), "{:?}", asked.borrow());
}

#[test]
fn every_piece_is_a_candidate_where_it_starts() {
    // Pieces of every first byte length, of 1 to 40 bytes and around 64,
    // 256 and 512 bytes, each of a mix of characters: none is turned away.
    let letters = ["a", "z", "\u{e9}", "\u{4e2d}", "\u{1f600}", MARKER];
    let mut pieces = Vec::new();
    for (at, first) in letters.iter().enumerate() {
        for len in (1..=40).chain([63, 64, 65, 255, 256, 257, 300, 511, 512, 513]) {
            let mut piece = String::from(*first);
            for letter in letters.iter().cycle().skip(at + 1) {
                if piece.len() >= len {
                    break;
                }
                piece.push_str(letter);
            }
            pieces.push(piece);
        }
    }
    let candidates = super::Candidates::of(pieces.iter().map(String::as_str));
    for piece in &pieces {
        assert!(candidates.may_be(piece.as_bytes()), "{piece:?}");
    }
}

#[test]
fn no_text_is_a_candidate_of_no_pieces() {
    // The empty piece adds nothing: no text of any length starts with it.
    let candidates = super::Candidates::of(["", ""].into_iter());
    for text in [
        "a",
        "ab",
        "abc",
        "a".repeat(32).as_str(),
        "a".repeat(300).as_str(),
    ] {
        assert!(!candidates.may_be(text.as_bytes()), "{text:?}");
    }
    assert!(!candidates.may_be(b""));
}

#[test]
fn a_long_text_may_be_a_piece_only_at_a_long_pieces_first_byte_and_length() {
    let text = |first: u8, len: usize| format!("{}{}", char::from(first), "a".repeat(len - 1));
    let pieces = [text(b'q', 33), text(b'q', 40), text(b'r', 36)];
    let candidates = super::Candidates::of(pieces.iter().map(String::as_str));
    assert_eq!(candidates.long, [(b'q', 33), (b'q', 40), (b'r', 36)]);
    for piece in &pieces {
        assert!(candidates.may_be(piece.as_bytes()), "{} bytes", piece.len());
    }
    // A text 256 bytes longer than a piece, with its first byte and its end,
    // has the piece's bit: only the lengths of the long pieces turn it away.
    for (first, len) in [(b'q', 33 + 256), (b'q', 40 + 256), (b'r', 36 + 256)] {
        let longer = text(first, len);
        assert!(candidates.may_end(first, longer.as_bytes()), "{len}");
        assert!(
            !candidates.may_be(longer.as_bytes()),
            "{first}, {len} bytes"
        );
    }
    // Lengths below, between and past those of a first byte's pieces, the
    // other first byte's lengths, and a first byte with no long piece: the
    // end test or the list turns each away.
    for (first, len) in [
        (b'q', 32),
        (b'q', 36),
        (b'r', 33),
        (b'q', 41),
        (b'r', 40),
        (b's', 33),
    ] {
        assert!(
            !candidates.may_be(text(first, len).as_bytes()),
            "{first}, {len} bytes"
        );
    }
    // A text whose end bit a piece of its first byte set (36 + 256 bytes),
    // at a length only the other first byte's long piece has: only the
    // first byte in the list turns it away.
    let pieces = [text(b'q', 36 + 256), text(b'r', 36)];
    let candidates = super::Candidates::of(pieces.iter().map(String::as_str));
    let other = text(b'q', 36);
    assert!(candidates.may_end(b'q', other.as_bytes()));
    assert!(!candidates.may_be(other.as_bytes()));
    // Sixty pieces of one length leave one pair, and no room for sixty.
    let same: Vec<String> = (0..60).map(|i| format!("q{i:039}")).collect();
    let candidates = super::Candidates::of(same.iter().map(String::as_str));
    assert_eq!(candidates.long, [(b'q', 40)]);
    assert!(candidates.long.capacity() < 60);
}

#[test]
fn two_texts_one_bit_of_the_key_apart_never_share_a_bit() {
    // The key is the first byte, the last two bytes and the length below
    // 256. A text one bit of the key away from a piece is turned away when
    // that piece is the only one, whichever bit it is.
    let (first, end, len) = (b'a', *b"bc", 3_usize);
    let bit = super::Candidates::end_bit(first, end, len);
    for flip in 0..8 {
        assert_ne!(
            super::Candidates::end_bit(first ^ 1 << flip, end, len),
            bit,
            "first byte, bit {flip}"
        );
        assert_ne!(
            super::Candidates::end_bit(first, [end[0] ^ 1 << flip, end[1]], len),
            bit,
            "next to last byte, bit {flip}"
        );
        assert_ne!(
            super::Candidates::end_bit(first, [end[0], end[1] ^ 1 << flip], len),
            bit,
            "last byte, bit {flip}"
        );
        assert_ne!(
            super::Candidates::end_bit(first, end, len ^ 1 << flip),
            bit,
            "length, bit {flip}"
        );
    }
    // For every key: the products of two keys one bit apart differ by the
    // multiplier shifted left by that bit, and texts whose products are that
    // far apart either way do not share their top bits.
    let below = u32::BITS - super::END_BITS.trailing_zeros();
    for key_bit in 0..u32::BITS {
        let apart = super::END_KEY_MULTIPLIER.wrapping_shl(key_bit);
        assert!(
            apart.min(apart.wrapping_neg()) >= 1 << below,
            "key bit {key_bit}"
        );
    }
    // Past 255 the length shares its bit with the one 256 shorter.
    assert_eq!(super::Candidates::end_bit(first, end, len + 256), bit);
    let candidates = super::Candidates::of(["abc"].into_iter());
    assert!(candidates.may_be(b"abc"));
    for text in ["abb", "abe", "acc", "bbc", "aabc", "Abc"] {
        assert!(
            !candidates.may_end(text.as_bytes()[0], text.as_bytes()),
            "{text:?}"
        );
    }
}

#[test]
fn a_run_of_unknown_characters_that_is_a_piece_is_that_piece() {
    // With every score 100 higher, two unknown characters (each the lowest
    // score less 10) outscore the piece `文文`: the path takes them, and
    // their run, asked of the model, is that piece.
    let mut definition = definition();
    let vocabulary = definition["model"]["vocab"]
        .as_array_mut()
        .expect("the vocabulary of the definition");
    vocabulary.push(json!(["\u{6587}\u{6587}", -3.0]));
    for entry in vocabulary.iter_mut() {
        entry[1] = json!(entry[1].as_f64().expect("a score") + 100.0);
    }
    let (library, ours) = pair(&definition);
    let id = |piece: &str| {
        library
            .token_to_id(piece)
            .expect("a piece of the vocabulary")
    };
    assert_eq!(library.token_to_id("\u{6587}"), None);
    let run = id("\u{6587}\u{6587}");
    for (text, expected) in [
        ("\u{6587}\u{6587}", vec![id(MARKER), run]),
        ("a\u{6587}\u{6587}", vec![id(MARKER), id("a"), run]),
        ("\u{6587}\u{6587}b", vec![id(MARKER), run, id("b")]),
        // A run of three is no piece.
        ("\u{6587}\u{6587}\u{6587}", vec![id(MARKER), id("<unk>")]),
    ] {
        assert_eq!(direct_ids(&ours, text, false), expected, "{text:?}");
        assert_eq!(library_ids(&library, text, false), expected, "{text:?}");
    }
}

#[test]
fn a_vocabulary_past_the_bits_of_the_set_lets_more_through_with_the_same_ids() {
    // 60,000 pieces of 3 to 24 letters that no piece of the definition
    // holds, more than the set has bits: most bits are set, texts that are
    // no piece get through and are asked of the model, and the ids are the
    // library's, of every piece and of other words.
    let mut seed = 0x2545_f491_u64;
    let mut next = move |below: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % below
    };
    let letters = b"DEFGHIJKLMNOPQRSTUVWdefghijklmnopqrstuvw";
    let mut word = |len: usize| -> String {
        (0..len)
            .map(|_| char::from(letters[next(letters.len() as u64) as usize]))
            .collect()
    };
    let mut pieces = std::collections::BTreeSet::new();
    for len in (3..=24).cycle() {
        if pieces.len() == 60_000 {
            break;
        }
        pieces.insert(word(len));
    }
    let mut definition = definition();
    let vocabulary = definition["model"]["vocab"]
        .as_array_mut()
        .expect("the vocabulary of the definition");
    for (at, piece) in pieces.iter().enumerate() {
        vocabulary.push(json!([piece, -8.0 - (at % 8) as f64]));
    }
    let (library, ours) = pair(&definition);
    let Ok(encoder) = UnigramEncoder::from_tokenizer(&*library) else {
        panic!("the encoder takes the definition");
    };
    let set: u32 = encoder
        .candidates
        .ends
        .iter()
        .map(|word| word.count_ones())
        .sum();
    assert!(pieces.len() > super::END_BITS);
    assert!(4 * set as usize > 3 * super::END_BITS, "{set} bits set");
    // Every piece alone outscores any split of it into two or more, so a
    // piece the set turned away would change its own ids.
    let texts: Vec<String> = (0..400)
        .map(|at| word(1 + at % 16))
        .chain(pieces.iter().cloned())
        .collect();
    let mut through = 0;
    for text in &texts {
        for from in 0..text.len() {
            for to in from + 2..=text.len() {
                let part = &text[from..to];
                if library.token_to_id(part).is_none() && encoder.candidates.may_be(part.as_bytes())
                {
                    through += 1;
                }
            }
        }
        assert_eq!(
            direct_ids(&ours, text, false),
            library_ids(&library, text, false),
            "{text:?}"
        );
    }
    assert!(through > 0, "no text that is no piece got through");
}

#[test]
fn no_text_is_a_candidate_of_an_empty_vocabulary() {
    let candidates = super::Candidates::of(std::iter::empty());
    for text in ["a", "ab", "abc", "a".repeat(300).as_str()] {
        let bytes = text.as_bytes();
        assert!(!candidates.may_be(bytes), "{text:?}");
        if bytes.len() >= 2 {
            assert!(!candidates.may_end(bytes[0], bytes), "{text:?}");
        }
    }
    assert!(!candidates.may_be(b""));
}

#[test]
fn pieces_longer_than_the_length_field_of_the_key_encode_as_the_library_does() {
    // The key keeps a length's low eight bits: pieces of 255 to 513 bytes
    // of `b` share bits with ones 256 shorter, and each is still found.
    let mut definition = definition();
    let vocabulary = definition["model"]["vocab"]
        .as_array_mut()
        .expect("the vocabulary of the definition");
    for len in [255, 256, 257, 288, 511, 512, 513] {
        vocabulary.push(json!(["b".repeat(len), -7.0]));
    }
    let (library, ours) = pair(&definition);
    for len in (28..=36).chain(250..=262).chain(284..=292).chain(505..=518) {
        for text in [
            "b".repeat(len),
            format!("a{}", "b".repeat(len)),
            format!("{}c", "b".repeat(len)),
        ] {
            assert_eq!(
                direct_ids(&ours, &text, true),
                library_ids(&library, &text, true),
                "{len} of `b`"
            );
        }
    }
}

#[test]
fn a_batch_encodes_as_each_text_alone() {
    let (library, ours) = pair(&definition());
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
    assert_eq!(declined(&definition()), None);
    let changes = [
        (
            "/truncation",
            json!({"direction": "Right", "max_length": 8, "strategy": "LongestFirst", "stride": 0}),
            "truncation",
        ),
        (
            "/padding",
            json!({
                "strategy": "BatchLongest",
                "direction": "Right",
                "pad_to_multiple_of": null,
                "pad_id": 0,
                "pad_type_id": 0,
                "pad_token": "<pad>",
            }),
            "padding",
        ),
        ("/normalizer", json!({"type": "NFKC"}), "normalizer"),
        ("/normalizer", Value::Null, "normalizer"),
        (
            "/pre_tokenizer",
            json!({"type": "WhitespaceSplit"}),
            "pre-tokenizer",
        ),
        (
            "/pre_tokenizer/pretokenizers/1/prepend_scheme",
            json!("first"),
            "pre-tokenizer",
        ),
        (
            "/pre_tokenizer/pretokenizers/1/split",
            json!(false),
            "pre-tokenizer",
        ),
        (
            "/post_processor",
            json!({"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}),
            "post-processor",
        ),
        ("/model/byte_fallback", json!(true), "bytes"),
        ("/model/unk_id", Value::Null, "unknown piece"),
        (
            "/model",
            json!({
                "type": "WordPiece",
                "unk_token": "<unk>",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"<pad>": 0, "</s>": 1, "<unk>": 2, "a": 3},
            }),
            "not Unigram",
        ),
        // A token the library matches after normalization is not cut from
        // the raw text as it stands.
        ("/added_tokens/0/normalized", json!(true), "added token"),
    ];
    for (place, value, reason) in changes {
        let declined = declined(&changed(place, value));
        assert!(
            declined
                .as_deref()
                .is_some_and(|text| text.contains(reason)),
            "{place}: {declined:?}"
        );
    }
}

#[test]
fn a_declined_tokenizer_encodes_in_the_library_as_before() {
    let definition = changed(
        "/pre_tokenizer/pretokenizers/1/prepend_scheme",
        json!("first"),
    );
    let (library, ours) = pair(&definition);
    assert_eq!(ours.encode_path(), EncodePath::Tokenizers);
    let encoding = ours.encode("abc bca", true).expect("the crate encodes");
    assert!(matches!(encoding, Encoding::Hf(_)));
    assert_eq!(encoding.token_ids(), library_ids(&library, "abc bca", true));
}

/// The ranges of the characters beyond ASCII that `UnigramEncoder::unit`
/// takes alone.
const ALONE: [RangeInclusive<u32>; 10] = [
    super::CJK_PUNCTUATION_FIRST..=super::CJK_PUNCTUATION_LAST,
    super::CJK_PUNCTUATION_MIDDLE_FIRST..=super::CJK_PUNCTUATION_MIDDLE_LAST,
    super::CJK_PUNCTUATION_END_FIRST..=super::CJK_PUNCTUATION_END_LAST,
    super::HIRAGANA_FIRST..=super::HIRAGANA_LAST,
    super::KANA_FIRST..=super::KANA_LAST,
    super::KATAKANA_EXTENSIONS_FIRST..=super::KATAKANA_EXTENSIONS_LAST,
    super::IDEOGRAPHS_EXTENSION_A_FIRST..=super::IDEOGRAPHS_EXTENSION_A_LAST,
    super::IDEOGRAPHS_FIRST..=super::IDEOGRAPHS_LAST,
    super::COMPATIBILITY_IDEOGRAPHS_FIRST..=super::COMPATIBILITY_IDEOGRAPHS_LAST,
    super::FULLWIDTH_FORMS_FIRST..=super::FULLWIDTH_FORMS_LAST,
];

/// Neighbors of every grapheme break class, two or more of each where the
/// class has them: carriage return, line feed, controls, marks that extend
/// a cluster (variation selectors, the ideographic ones, the CJK tone marks
/// and the kana voicing marks among them), the zero width joiner, regional
/// indicators, prepended marks, spacing marks, the Hangul jamo and
/// syllables, pictographs and their modifiers, Indic consonants and the
/// virama, letters, and the characters on each side of every range of
/// `ALONE`.
const NEIGHBORS: &[char] = &[
    '\r',
    '\n',
    'a',
    ' ',
    '\u{1}',
    '\u{85}',
    '\u{2028}',
    '\u{200b}',
    '\u{300}',
    '\u{301}',
    '\u{fe00}',
    '\u{fe0f}',
    '\u{e0100}',
    '\u{e01ef}',
    '\u{302a}',
    '\u{302f}',
    '\u{3099}',
    '\u{ff9e}',
    '\u{200c}',
    '\u{200d}',
    '\u{1f1e6}',
    '\u{1f1ff}',
    '\u{600}',
    '\u{110bd}',
    '\u{903}',
    '\u{e33}',
    '\u{1100}',
    '\u{a960}',
    '\u{1160}',
    '\u{d7b0}',
    '\u{11a8}',
    '\u{d7cb}',
    '\u{ac00}',
    '\u{ac01}',
    '\u{a9}',
    '\u{1f600}',
    '\u{1f3fb}',
    '\u{1f3ff}',
    '\u{915}',
    '\u{94d}',
    '\u{e9}',
    '\u{430}',
    '\u{2ff}',
    '\u{3000}',
    '\u{3029}',
    '\u{3030}',
    '\u{3031}',
    '\u{303c}',
    '\u{303d}',
    '\u{303e}',
    '\u{303f}',
    '\u{3040}',
    '\u{33ff}',
    '\u{3400}',
    '\u{4dbf}',
    '\u{4dc0}',
    '\u{4dff}',
    '\u{4e00}',
    '\u{9fff}',
    '\u{a000}',
    '\u{f8ff}',
    '\u{f900}',
    '\u{faff}',
    '\u{fb00}',
    '\u{ff00}',
    '\u{ff01}',
    '\u{ff60}',
    '\u{ff61}',
    '\u{1ffff}',
    '\u{20000}',
    '\u{3ffff}',
    '\u{40000}',
    '\u{10ffff}',
];

/// A character map with an entry for every first byte beyond ASCII and for
/// `a`, each a text of its own (`<e4>`, `<a>`): the library asks the map
/// for a cluster of under six bytes whole, by its first entry, so its
/// output names every such cluster that starts beyond ASCII or at `a`, and
/// a cut the segmenter would not make shows.
fn first_bytes_map() -> Value {
    let entries: Vec<(Vec<u8>, String)> = (0xC2u8..=0xF4)
        .map(|lead| (vec![lead], format!("<{lead:x}>")))
        .chain([(b"a".to_vec(), "<a>".to_owned())])
        .collect();
    let entries: Vec<(&[u8], &str)> = entries
        .iter()
        .map(|(from, to)| (from.as_slice(), to.as_str()))
        .collect();
    json!(character_map(&entries))
}

/// The character maps a normalization is compared under: the map of
/// [`first_bytes_map`]; entries of every answer for the characters of
/// `ALONE` (removed, one character, several, ASCII, a mark) and for bytes
/// of ASCII, a carriage return among them; two that remove or change a
/// line feed, each with an entry for a carriage return and a line feed
/// together; no entry at all; and one that changes only `U+9FFF`, the last
/// ideograph the walk behind `Admitted::cjk_ideographs_unchanged` visits,
/// into itself and a letter, beside an entry of two ideographs that no
/// cluster reaches: the walk must not admit it.
fn compared_maps() -> Vec<(&'static str, Value)> {
    let answers: &[(&str, &str)] = &[
        ("\u{3001}", ""),
        ("\u{4e00}", "\u{4e8c}\u{4e09}"),
        ("\u{4e2d}", "ab"),
        ("\u{9fff}", "\u{301}"),
        ("\u{3000}", " "),
        ("\u{f900}", "\u{8c48}"),
        ("\u{ff21}", "A"),
        ("\u{20000}", "\u{20001}\u{20001}"),
        ("\u{600}", "y"),
        ("\u{4e2d}\u{301}", "z"),
        ("\u{301}", "w"),
        ("\r", "x"),
        ("\t", " "),
    ];
    let line_feed_removed: &[(&str, &str)] = &[("\n", ""), ("\r\n", "q")];
    let line_feed_changed: &[(&str, &str)] = &[("\n", " \u{4e2d}"), ("\r\n", ""), ("\r", "x")];
    let empty: &[(&str, &str)] = &[];
    let late_ideograph_rewrite: &[(&str, &str)] =
        &[("\u{4e2d}\u{6587}", "CN"), ("\u{9fff}", "\u{9fff}x")];
    vec![
        ("first bytes", first_bytes_map()),
        ("answers", json!(character_map(answers))),
        ("line feed removed", json!(character_map(line_feed_removed))),
        ("line feed changed", json!(character_map(line_feed_changed))),
        ("empty", json!(character_map(empty))),
        (
            "late ideograph rewrite",
            json!(character_map(late_ideograph_rewrite)),
        ),
    ]
}

/// The direct encoder and the character map of `definition` with the
/// precompiled map `charsmap`.
fn with_map(charsmap: &Value) -> (UnigramEncoder, tokenizers::normalizers::Precompiled) {
    let mut definition = definition();
    definition["normalizer"]["precompiled_charsmap"] = charsmap.clone();
    let library = library(&definition);
    let encoder = UnigramEncoder::from_tokenizer(&*library).expect("the encoder takes the map");
    let Some(tokenizers::normalizers::NormalizerWrapper::Precompiled(map)) =
        library.get_normalizer()
    else {
        panic!("the normalizer is a precompiled map");
    };
    (encoder, map.clone())
}

/// Each code point of `characters` alone, doubled, after each neighbor and
/// before each, and, for `between`, between each two neighbors (the
/// `#[ignore]`d sweep runs that for the ends of the ranges): the encoder's
/// normalized text equals the library's over the whole text, under `map`.
fn compare_around(
    encoder: &UnigramEncoder,
    map: &tokenizers::normalizers::Precompiled,
    characters: impl Iterator<Item = char>,
    between: bool,
) {
    let mut out = String::new();
    let mut text = String::new();
    let mut check = |text: &str| {
        assert_eq!(
            encoder.normalized(map, text, &mut out),
            map.normalize_string(text),
            "{text:?}"
        );
    };
    for c in characters {
        text.clear();
        text.push(c);
        check(&text);
        text.push(c);
        check(&text);
        for &x in NEIGHBORS {
            text.clear();
            text.extend([x, c]);
            check(&text);
            text.clear();
            text.extend([c, x]);
            check(&text);
            if between {
                for &y in NEIGHBORS {
                    text.clear();
                    text.extend([x, c, y]);
                    check(&text);
                }
            }
        }
    }
}

/// The characters on each side of each end of every range of `ALONE`, two
/// on each side.
fn range_ends() -> impl Iterator<Item = char> {
    ALONE
        .into_iter()
        .flat_map(|range| [*range.start(), *range.end()])
        .flat_map(|end| end - 2..=end + 2)
        .filter_map(char::from_u32)
}

#[test]
fn each_range_end_beside_each_neighbor_maps_as_the_library_does() {
    // Each end of every range and the two characters on each side of it,
    // alone, doubled and beside each neighbor on each side; then an
    // ideograph, one with a mark after it, a carriage return and a
    // fullwidth form after every count of bytes of ASCII from 0 to 66, so
    // that they sit across the 16-, 32- and 64-byte places of a text. The
    // sweep of every code point, and random texts, is
    // `every_code_point_and_random_texts_map_as_the_library_does`.
    for (name, charsmap) in compared_maps() {
        let (encoder, map) = with_map(&charsmap);
        compare_around(&encoder, &map, range_ends(), false);
        let mut out = String::new();
        for count in 0..=66 {
            let text = format!(
                "{}\u{4e2d}\u{4e2d}\u{301}\r\u{ff21}a\u{3001}",
                "a".repeat(count)
            );
            assert_eq!(
                encoder.normalized(&map, &text, &mut out),
                map.normalize_string(&text),
                "{name}: {text:?}"
            );
        }
    }
}

/// What the library does with a code point just outside an end of a range
/// of `ALONE`, `TWO_BYTE_CANDIDATES`, or `PUNCT_CANDIDATES`.
#[derive(Clone, Copy, Debug)]
enum Out {
    /// It joins the byte before it: taking it alone would change the
    /// normalized text.
    Extend,
    /// It joins the byte after it (Unicode class Prepend).
    Prepend,
    /// It breaks after a preceding Prepend mark (Unicode class Control).
    Control,
    /// It is `Extended_Pictographic` (participates in GB11 ZWJ sequences).
    Pictographic,
    /// It is cut from the byte on each side, as the characters of the
    /// ranges are: leaving it out of the ranges gives up a gain and changes
    /// no text.
    Cut,
}

/// The code point before and after every range of `ALONE`, and what the
/// library does with it.
const OUTSIDE: &[(u32, Out)] = &[
    (0x2FFF, Out::Cut),
    (0x302A, Out::Extend),
    (0x3030, Out::Pictographic),
    (0x303D, Out::Pictographic),
    (0x3040, Out::Cut),
    (0x3097, Out::Cut),
    (0x309A, Out::Extend),
    (0x3100, Out::Cut),
    (0x31EF, Out::Cut),
    (0x3200, Out::Cut),
    (0x33FF, Out::Cut),
    (0x4DC0, Out::Cut),
    (0x4DFF, Out::Cut),
    (0xA000, Out::Cut),
    (0xF8FF, Out::Cut),
    (0xFB00, Out::Cut),
    (0xFF00, Out::Cut),
    (0xFF61, Out::Cut),
];

/// Every code point immediately before or after a range of
/// `TWO_BYTE_CANDIDATES`, and why it is outside.
const TWO_BYTE_OUTSIDE: &[(u32, Out)] = &[
    (0x00A0, Out::Cut),
    (0x00A9, Out::Pictographic),
    (0x00AD, Out::Control),
    (0x00AE, Out::Pictographic),
    (0x0300, Out::Extend),
    (0x036F, Out::Extend),
    (0x0483, Out::Extend),
    (0x0489, Out::Extend),
    (0x0590, Out::Cut),
    (0x05C7, Out::Extend),
    (0x0600, Out::Prepend),
    (0x0605, Out::Prepend),
    (0x0610, Out::Extend),
    (0x061A, Out::Extend),
    (0x061C, Out::Control),
    (0x064B, Out::Extend),
    (0x065F, Out::Extend),
    (0x0670, Out::Extend),
    (0x06D6, Out::Extend),
    (0x06ED, Out::Extend),
    (0x0700, Out::Cut),
];

/// Every code point immediately before or after a range of `PUNCT_CANDIDATES`,
/// and why it is outside.
const PUNCT_OUTSIDE: &[(u32, Out)] = &[
    (0x200F, Out::Control),
    (0x2028, Out::Control),
    (0x202E, Out::Control),
    (0x203C, Out::Pictographic),
    (0x2049, Out::Pictographic),
    (0x2060, Out::Control),
];

/// The property [`Admitted`] states, for every code point of every static and
/// map-checked candidate range: the library cuts it from a byte of ASCII on
/// each side and from a character of the ranges on each side, and none of the
/// ranges is `Extended_Pictographic`. Under `first_bytes_map`, the library
/// names each cluster of under six bytes by its first byte: `a c a` reads
/// `<a>`, `c`'s first byte and `<a>`, three clusters; U+0600 `c c` reads
/// U+0600's first byte and `c`'s; and `\u{a9}\u{200d}{c}` (`©` + ZWJ = 5 bytes
/// `<c2>`) reads `<c2><lead>` for ordinary code points whereas an
/// `Extended_Pictographic` joins into a 7- or 8-byte cluster and falls back
/// per character to `<c2><e2><lead>`. `OUTSIDE`, `TWO_BYTE_OUTSIDE`, and
/// `PUNCT_OUTSIDE` name every code point just outside each range.
#[test]
fn every_character_of_the_ranges_is_cut_from_its_neighbors() {
    let (_, map) = with_map(&first_bytes_map());
    let (empty_encoder, _) = with_map(&json!(character_map(&[] as &[(&str, &str)])));
    let name = |c: char| format!("<{:x}>", c.to_string().as_bytes()[0]);
    let check_range_set = |ranges: &[RangeInclusive<u32>], outside_table: &[(u32, Out)]| -> usize {
        let mut taken = 0;
        for range in ranges {
            for code in range.clone() {
                let c = char::from_u32(code).expect("the ranges hold scalar values");
                assert!(
                    empty_encoder.unit(c.to_string().as_bytes(), 0),
                    "{c:?} is taken alone on an empty map"
                );
                assert_eq!(
                    map.normalize_string(&format!("a{c}a")),
                    format!("<a>{}<a>", name(c)),
                    "{c:?} is cut from a byte of ASCII on each side"
                );
                assert_eq!(
                    map.normalize_string(&format!("\u{600}{c}{c}")),
                    format!("<d8>{}", name(c)),
                    "{c:?} is cut from itself and joins Prepend"
                );
                assert_eq!(
                    map.normalize_string(&format!("\u{a9}\u{200d}{c}")),
                    format!("<c2>{}", name(c)),
                    "{c:?} is not Extended_Pictographic"
                );
                taken += 1;
            }
        }
        let mut outside: Vec<u32> = ranges
            .iter()
            .flat_map(|range| [*range.start() - 1, *range.end() + 1])
            .collect();
        outside.sort_unstable();
        outside.dedup();
        let named: Vec<u32> = outside_table.iter().map(|&(code, _)| code).collect();
        assert_eq!(
            named, outside,
            "outside table names every code point beside a range"
        );
        for &(code, why) in outside_table {
            let c = char::from_u32(code).expect("a scalar value");
            let bytes = c.to_string();
            assert!(!empty_encoder.unit(bytes.as_bytes(), 0), "{c:?}");
            let read = map.normalize_string(&format!("a{c}a"));
            match why {
                Out::Extend => assert_eq!(read, "<a><a>", "{c:?} joins the a before it"),
                Out::Prepend => {
                    assert_eq!(
                        read,
                        format!("<a>{}", name(c)),
                        "{c:?} joins the a after it"
                    );
                }
                Out::Control => {
                    assert_eq!(read, format!("<a>{}<a>", name(c)), "{c:?} is cut");
                    assert_eq!(
                        map.normalize_string(&format!("\u{600}{c}{c}")),
                        format!("<d8>{}{}", name(c), name(c)),
                        "{c:?} is Control and breaks after Prepend"
                    );
                }
                Out::Pictographic => {
                    assert_eq!(read, format!("<a>{}<a>", name(c)), "{c:?} is cut");
                    assert_eq!(
                        map.normalize_string(&format!("\u{a9}\u{200d}{c}")),
                        format!("<c2><e2>{}", name(c)),
                        "{c:?} is Extended_Pictographic"
                    );
                }
                Out::Cut => assert_eq!(read, format!("<a>{}<a>", name(c)), "{c:?} is cut"),
            }
        }
        taken
    };
    assert_eq!(check_range_set(&ALONE, OUTSIDE), 28_451);
    assert_eq!(
        check_range_set(super::TWO_BYTE_CANDIDATES, TWO_BYTE_OUTSIDE),
        1_389
    );
    assert_eq!(check_range_set(super::PUNCT_CANDIDATES, PUNCT_OUTSIDE), 71);
}

#[test]
fn a_stretch_is_cut_only_after_its_taken_prefix() {
    // Two characters of the ranges (an ideograph, a fullwidth form whose
    // first byte is 0xEF, a CJK mark) with a neighbor of each kind before,
    // between and after them: none, ASCII, a carriage return, a letter
    // beyond ASCII, a prepended mark, the joiner, one and two regional
    // indicators, a Hangul L, a mark that extends, and U+FE0F, whose first
    // byte is 0xEF and which is not of the ranges.
    let around = [
        "",
        "a",
        "\r",
        "\u{e9}",
        "\u{600}",
        "\u{200d}",
        "\u{1f1e6}",
        "\u{1f1e6}\u{1f1e6}",
        "\u{1100}",
        "\u{301}",
        "\u{fe0f}",
    ];
    let characters = ["\u{4e2d}", "\u{ff21}", "\u{3001}"];
    let mut texts = Vec::new();
    for before in around {
        for first in characters {
            for between in around {
                for second in characters {
                    for after in around {
                        texts.push(format!("{before}{first}{between}{second}{after}"));
                    }
                }
            }
        }
    }
    // A run of 0 to 3 ideographs, then a character that ends the prefix:
    // one the segmenter joins to the ideograph before it (an extending
    // mark, the joiner, a variation selector, a kana voicing mark), one it
    // cuts from it (a letter beyond ASCII), a prepended mark, a carriage
    // return and a line feed in each order; then ideographs to the end.
    let ends = [
        "\u{301}", "\u{200d}", "\u{fe00}", "\u{3099}", "\u{e9}", "\u{600}", "\r\n", "\n\r", "\r",
    ];
    // Line feeds and carriage returns among ideographs and before and after
    // each neighbor, and after one to three bytes of ASCII.
    for x in NEIGHBORS {
        for text in [
            format!("\u{4e2d}\n{x}\u{6587}"),
            format!("\u{4e2d}{x}\n\u{6587}"),
            format!("\n{x}"),
            format!("{x}\n"),
            format!("\u{4e2d}\n\n{x}"),
            format!("\u{4e2d}\r\n{x}"),
            format!("\u{4e2d}\n\r{x}\u{6587}"),
        ] {
            texts.push(text);
        }
    }
    for kept in 1..=3 {
        texts.push(format!("\u{4e2d}{}\n\u{6587}\n", "a".repeat(kept)));
        texts.push(format!("\u{4e2d}{}\r\n\u{6587}", "a".repeat(kept)));
    }
    for count in 0..=3 {
        let run = "\u{4e2d}".repeat(count);
        for end in ends {
            texts.push(format!("{run}{end}"));
            texts.push(format!("{run}{end}\u{6587}\u{5b57}"));
            texts.push(format!("{run}a{end}\u{6587}"));
        }
    }
    for (name, charsmap) in compared_maps() {
        let (encoder, map) = with_map(&charsmap);
        let mut out = String::new();
        for text in &texts {
            assert_eq!(
                encoder.normalized(&map, text, &mut out),
                map.normalize_string(text),
                "{name}: {text:?}"
            );
        }
    }
}

#[test]
fn the_taken_prefix_ends_before_the_first_character_not_shown_alone() {
    let (empty, _) = with_map(&json!(character_map(&[] as &[(&str, &str)])));
    let (rewriting, _) = with_map(&json!(character_map(&[("\u{e9}", "e")])));
    let ideographs = "\u{4e2d}".repeat(5);
    let kana = "\u{304b}".repeat(20);
    let cases: [(&str, usize); 28] = [
        ("\u{4e2d}\u{6587}\u{5b57}", 9),
        // The last ideograph joins the mark after it; the walk does not go
        // on past the mark.
        ("\u{4e2d}\u{6587}\u{5b57}\u{301}\u{4e2d}", 6),
        ("\u{4e2d}\u{6587}\u{5b57}\u{d55c}", 6),
        ("\u{d55c}\u{4e2d}\u{6587}", 0),
        ("\u{4e2d}\u{d55c}", 0),
        // Admitted two-byte and General Punctuation characters are taken on an
        // empty map and back up by their own byte width before a stop.
        ("\u{4e2d}\u{e9}\u{201c}\u{201d}", 11),
        ("\u{e9}\u{430}\u{301}", 2),
        ("\u{201c}\u{2014}\u{301}", 3),
        ("\u{e9}\u{301}", 0),
        ("a\u{4e2d}b", 5),
        ("ab\u{301}", 1),
        ("\u{4e2d}a\u{301}", 3),
        // A carriage return is not taken, and ends the walk; a line feed
        // is taken whatever follows it.
        ("\u{4e2d}\r\n\u{6587}", 3),
        ("\r\u{4e2d}", 0),
        ("\n\u{4e2d}", 4),
        ("\u{4e2d}\n\u{6587}\n\n\u{5b57}", 12),
        ("\u{4e2d}\n\u{301}", 4),
        ("\u{4e2d}\n\u{d55c}", 4),
        ("\n\r\n", 1),
        // First bytes 0xE3, 0xE9 and 0xEF, and the code points beside them.
        ("\u{3000}", 3),
        ("\u{2fff}", 0),
        ("\u{9fff}", 3),
        ("\u{a000}", 0),
        ("\u{ff21}\u{ff22}\u{ff23}", 9),
        ("\u{fe0f}", 0),
        ("\u{9580}\u{9fa0}", 6),
        (&kana, 60),
        (&ideographs, 15),
    ];
    for (text, taken) in cases {
        assert_eq!(empty.taken(text.as_bytes()), taken, "{text:?}");
    }
    // On a map that rewrites U+00E9, U+00E9 stops the prefix walk.
    assert_eq!(
        rewriting.taken("\u{4e2d}\u{6587}\u{5b57}\u{e9}".as_bytes()),
        6
    );
    assert_eq!(rewriting.taken("\u{e9}\u{4e2d}".as_bytes()), 0);
    let joined = format!("{ideographs}\u{fe0f}{ideographs}");
    assert_eq!(empty.taken(joined.as_bytes()), 12);
}

/// Both the test-only [`UnigramEncoder::unit`] predicate and the production
/// inline dispatch inside [`UnigramEncoder::mapped`] agree with `ALONE`,
/// `TWO_BYTE_CANDIDATES`, and `PUNCT_CANDIDATES` on every Unicode scalar value
/// under an empty map, and `taken` agrees with both on each.
#[test]
fn unit_and_walk_agree_with_the_ranges_on_every_unicode_scalar_value() {
    let (empty, map) = with_map(&json!(character_map(&[] as &[(&str, &str)])));
    let mut buf = [0u8; 4];
    let mut pair = String::with_capacity(8);
    let mut out = String::new();
    for code in 0..=0x10_FFFFu32 {
        let Some(c) = char::from_u32(code) else {
            continue;
        };
        let utf8 = c.encode_utf8(&mut buf).as_bytes();
        let in_cjk = ALONE.iter().any(|range| range.contains(&code));
        assert_eq!(UnigramEncoder::alone(code), in_cjk, "U+{code:04X}");
        let in_two_byte = super::TWO_BYTE_CANDIDATES
            .iter()
            .any(|range| range.contains(&code));
        let in_punct = super::PUNCT_CANDIDATES
            .iter()
            .any(|range| range.contains(&code));
        let admitted_non_ascii = in_cjk || in_two_byte || in_punct;
        let expected = c.is_ascii() || admitted_non_ascii;
        assert_eq!(empty.unit(utf8, 0), expected, "U+{code:04X}");
        if !c.is_ascii() {
            let expected_len = if admitted_non_ascii { c.len_utf8() } else { 0 };
            assert_eq!(empty.taken(utf8), expected_len, "U+{code:04X}");
            pair.clear();
            pair.push('\u{4e2d}');
            pair.push(c);
            let want_taken = if admitted_non_ascii {
                3 + c.len_utf8()
            } else {
                0
            };
            assert_eq!(
                empty.taken(pair.as_bytes()),
                want_taken,
                "after ideograph: U+{code:04X}"
            );
            super::TAKEN_BYTES.with(|count| count.set(0));
            empty.mapped(&map, &pair, &mut out, 0);
            assert_eq!(
                super::TAKEN_BYTES.with(Cell::get),
                want_taken,
                "mapped's own dispatch after ideograph: U+{code:04X}"
            );
            assert_eq!(
                empty.normalized(&map, &pair, &mut out),
                map.normalize_string(&pair),
                "normalized after ideograph: U+{code:04X}"
            );
        }
    }
}

/// Every class of stopping character — alone after ASCII, after 0 and 1
/// walk-taken CJK characters (both sides of `SPLIT_UNITS`), after an
/// ideograph and an ASCII byte or line feed, and on a long stretch that
/// triggers `reserve` on a split — normalizes as the library does under
/// every map of `compared_maps`.
#[test]
fn stopping_classes_and_split_threshold_map_as_the_library_does() {
    let stops = [
        "\u{e9}",    // 0xC3 (Latin diacritic)
        "\u{e01}",   // 0xE0 (Thai)
        "\u{2014}",  // 0xE2 (em dash)
        "\u{302a}",  // 0xE3 excluded (tone mark, Extend)
        "\u{3030}",  // 0xE3 excluded (wavy dash, pictographic)
        "\u{303d}",  // 0xE3 excluded (part alternation mark)
        "\u{3099}",  // 0xE3 excluded (kana voicing mark)
        "\u{4dc0}",  // 0xE4 excluded (Yijing hexagram)
        "\u{d55c}",  // 0xED (Hangul)
        "\u{e000}",  // 0xEE (PUA)
        "\u{f8ff}",  // 0xEF excluded (PUA)
        "\u{fe0f}",  // 0xEF excluded (VS16)
        "\u{feff}",  // 0xEF excluded (BOM)
        "\u{ff00}",  // 0xEF excluded (unassigned)
        "\u{ff61}",  // 0xEF excluded (halfwidth punctuation)
        "\u{ff71}",  // 0xEF excluded (halfwidth katakana)
        "\u{ff9e}",  // 0xEF excluded (halfwidth voicing mark)
        "\u{1f600}", // 0xF0 (emoji)
        "\r",        // carriage return
    ];
    let mut texts = Vec::new();
    for stop in stops {
        // 0 walk-taken CJK before the stop: whole stretch to library.
        texts.push(format!("abc{stop} "));
        texts.push(format!("\u{4e2d}{stop} "));
        texts.push(format!("a\u{4e2d}{stop} "));
        // 1 walk-taken CJK before the stop (= SPLIT_UNITS): split prefix + rest.
        texts.push(format!("\u{4e2d}\u{6587}{stop} "));
        texts.push(format!("\u{4e2d}a{stop} "));
        texts.push(format!("\u{4e2d}\n{stop} "));
        texts.push(format!("a\u{4e2d}\u{6587}{stop}bc "));
        // Two stretches in one text, separated by a copied ASCII run.
        texts.push(format!("\u{4e2d}\u{6587} xyz abc{stop} "));
        texts.push(format!("abc{stop} xyz \u{4e2d}\u{6587}"));
        // Kept ASCII prefix before one CJK character and a stop (split keeps
        // the ASCII byte whose right neighbor is in `unit`).
        texts.push(format!("abc\u{4e2d}{stop}def"));
        texts.push(format!("abc\u{4e2d}{stop}def").repeat(4));
        // One and two kept ASCII bytes between stopping characters (stays in
        // the tight stopped scan without splitting the stretch).
        texts.push(format!("{stop}a{stop}b").repeat(8));
        texts.push(format!("{stop}ab{stop}cd").repeat(8));
    }
    // Carriage-return + line-feed stretches between every pair of kinds.
    for left in [
        "abc",
        "\u{4e2d}\u{6587}",
        "\u{e9}",
        "\u{d55c}",
        "\u{1f600}",
        "\u{ff71}",
    ] {
        for right in [
            "abc",
            "\u{4e2d}\u{6587}",
            "\u{e9}",
            "\u{d55c}",
            "\u{1f600}",
            "\u{ff71}",
        ] {
            texts.push(format!("{left}\r\n{right}\r\n{left}"));
        }
    }
    // Long stretch that splits (exercises `out.reserve` on the split path),
    // and stretches whose normal form expands past the input length.
    texts.push(format!("\u{4e2d}\u{6587}{}", "\u{e9}\u{f1} ".repeat(700)));
    texts.push(format!(
        "prefix \u{4e2d}\u{6587}{}",
        "\u{e9}\u{f1} ".repeat(700)
    ));
    for expanding in [
        "\u{e33}", "\u{fdfa}", "\u{bd}", "\u{338f}", "\u{2026}", "\u{fb03}",
    ] {
        texts.push(format!("\u{4e2d}\u{6587}{}", expanding.repeat(40)));
        texts.push(format!(
            "\u{4e2d}\u{6587}{} xyz \u{4e2d}\u{6587}{}",
            expanding.repeat(20),
            expanding.repeat(20)
        ));
    }
    // Stretch with no stopping character: walked whole.
    texts.push("\u{4e2d}\u{6587}\n\u{304b}\u{306a}\n\u{ff21}\u{ff60}\u{3400}\u{f900}".to_owned());

    let expanding_map: &[(&str, &str)] = &[
        ("\u{e33}", "\u{e4d}\u{e32}"),
        ("\u{fdfa}", "123456789012345678"),
        ("\u{bd}", " 1/2"),
        ("\u{338f}", "kg"),
        ("\u{2026}", "..."),
        ("\u{fb03}", "ffi"),
    ];
    let mut maps = compared_maps();
    maps.push(("expanding", json!(character_map(expanding_map))));

    for (name, charsmap) in maps {
        let (encoder, map) = with_map(&charsmap);
        let mut out = String::new();
        for text in &texts {
            assert_eq!(
                encoder.normalized(&map, text, &mut out),
                map.normalize_string(text),
                "{name}: {text:?}"
            );
        }
    }
}

/// Counts total bytes that `UnigramEncoder::taken` would walk across the
/// non-copied stretches of `text` under `encoder`. When `count_leading_kept_lf`
/// is false, a stretch starting with a single kept `\n` immediately before a
/// stopping non-ASCII byte (the sole case where a kept-LF map has `units == 0`
/// at the stop) is counted as 0 because `mapped` sends that stretch whole to
/// the library rather than checking `bytes[at - 1] == b'\n'` when `units == 0`.
fn expected_mapped_taken_bytes(
    encoder: &UnigramEncoder,
    text: &str,
    count_leading_kept_lf: bool,
) -> usize {
    let bytes = text.as_bytes();
    if bytes.iter().all(|&byte| encoder.keeps(byte)) {
        return 0;
    }
    let mut done = 0;
    let mut at = 0;
    let mut total = 0;
    let mut add_stretch = |stretch: &[u8]| {
        let k = encoder.taken(stretch);
        if !count_leading_kept_lf
            && k == 1
            && stretch.len() >= 2
            && stretch[0] == b'\n'
            && encoder.keeps(b'\n')
            && !encoder.unit(stretch, 1)
        {
            return;
        }
        total += k;
    };
    while at < bytes.len() {
        if !encoder.keeps(bytes[at]) {
            at += 1;
            continue;
        }
        let mut start = at;
        while at < bytes.len() && encoder.keeps(bytes[at]) {
            at += 1;
        }
        let mut end = at;
        if start > 0 && (bytes[start - 1] >= 0x80 || bytes[start - 1] == b'\r') {
            start += 1;
        }
        if end < bytes.len() && bytes[end] >= 0x80 {
            end -= 1;
        }
        if start < end {
            if done < start {
                add_stretch(&bytes[done..start]);
            }
            done = end;
        }
    }
    if done < bytes.len() {
        add_stretch(&bytes[done..]);
    }
    total
}

/// Every class that splits on the prefix walk — CJK `unit`, unkept `\n`,
/// kept `\n` after a counted character, unkept `\t` and ASCII controls,
/// map-changed ASCII, and kept ASCII before a CJK character — passes the
/// exact prefix to `map_taken` before a stopping character and normalizes
/// identically to the library.
#[test]
fn line_feed_and_every_split_class_splits_before_a_stop() {
    let unkept_ctrl: &[(&str, &str)] = &[
        ("\n", " "),
        ("\t", " "),
        ("\x01", ""),
        ("\r", " "),
        ("z", "Z"),
    ];
    let (enc_unkept, map_unkept) = with_map(&json!(character_map(unkept_ctrl)));
    let kept_lf: &[(&str, &str)] = &[("\t", " "), ("\x01", "")];
    let (enc_kept_lf, map_kept_lf) = with_map(&json!(character_map(kept_lf)));

    let cases: &[(&str, usize)] = &[
        ("\n\u{301}", 1),
        ("\n\u{302a}", 1),
        ("\n\n\n\n\u{302a}ab", 4),
        ("\t\t\u{301}", 1),
        ("\t\u{61}\u{301}", 1),
        ("\t\r", 1),
        ("\x01\x01\u{301}", 1),
        ("zz\u{301}", 1),
        ("z\r", 1),
        ("z\u{301}", 0),
        ("\u{4e2d}\u{6587}\u{301}", 3),
        ("abc\u{4e2d}\u{301}def", 1),
        ("abc\u{4e2d}\u{302a}def", 1),
        // Newly admitted two-byte and General Punctuation characters back up
        // by 2 and 3 bytes respectively before a stopping mark.
        ("\u{e9}\u{430}\u{301}", 2),
        ("abc\u{e9}\u{301}def", 1),
        ("\u{201c}\u{2014}\u{301}", 3),
        ("abc\u{201c}\u{301}def", 1),
    ];
    let mut out = String::new();
    for &(text, expected_taken) in cases {
        super::TAKEN_BYTES.with(|count| count.set(0));
        let got = enc_unkept.mapped(&map_unkept, text, &mut out, 0);
        let taken = super::TAKEN_BYTES.with(Cell::get);
        assert_eq!(taken, expected_taken, "taken bytes for {text:?}");
        let want = map_unkept.normalize_string(text);
        assert_eq!(got, want, "mapped: {text:?}");
        assert_eq!(
            enc_unkept.normalized(&map_unkept, text, &mut out),
            want,
            "normalized: {text:?}"
        );
    }

    // Kept \n after a counted character splits (taken_end preserves \n); a
    // lone kept \n before a stop still normalizes identically to the library.
    for &(text, expected_taken) in &[
        ("\u{4e2d}\n\u{301}", 4),
        ("\u{e9}\n\u{301}", 3),
        ("\u{201c}\n\u{301}", 4),
        ("\t\n\u{301}", 2),
        ("\n\u{301}", 0),
        ("abc\n\u{301}", 0),
        ("abc\n\u{302a}def", 0),
    ] {
        super::TAKEN_BYTES.with(|count| count.set(0));
        let got = enc_kept_lf.mapped(&map_kept_lf, text, &mut out, 0);
        let taken = super::TAKEN_BYTES.with(Cell::get);
        assert_eq!(taken, expected_taken, "kept-LF taken bytes for {text:?}");
        let want = map_kept_lf.normalize_string(text);
        assert_eq!(got, want, "kept-LF mapped: {text:?}");
        assert_eq!(
            enc_kept_lf.normalized(&map_kept_lf, text, &mut out),
            want,
            "kept-LF normalized: {text:?}"
        );
    }
}

/// `UnigramEncoder::mapped` takes the prefix `UnigramEncoder::taken` names
/// (with the kept-`\n` exception handled by `expected_mapped_taken_bytes`)
/// and normalizes identically to the library on every ordered pair and
/// triple of all eleven byte/character classes (kept ASCII, `\n`, unkept `\t`,
/// `\r`, admitted two-byte, admitted General Punctuation, CJK `unit`, and four
/// non-ASCII stops: 2-byte combining mark, excluded `0xE3`, excluded `0xEF`,
/// and 4-byte), with 0, 1, or 2 kept ASCII bytes between them (3,388 cases
/// across both an unkept-LF map and a kept-LF map).
#[test]
fn mapped_matches_taken_on_every_pair_and_triple_of_classes() {
    let classes = [
        "a",         // kept ASCII
        "\n",        // line feed
        "\t",        // unkept ASCII control (!= \r, != \n)
        "\r",        // carriage return
        "\u{e9}",    // admitted 2-byte unit (0xC3)
        "\u{201c}",  // admitted 3-byte General Punctuation unit (0xE2)
        "\u{4e2d}",  // CJK unit (0xE4)
        "\u{301}",   // 2-byte combining stop (0xCC)
        "\u{302a}",  // 3-byte excluded 0xE3 stop
        "\u{ff71}",  // 3-byte excluded 0xEF stop (halfwidth katakana)
        "\u{1f600}", // 4-byte stop (0xF0)
    ];
    let unkept_ctrl: &[(&str, &str)] = &[("\n", " "), ("\t", " "), ("\r", " ")];
    let kept_lf: &[(&str, &str)] = &[("\t", " ")];
    let encoders = [
        (
            "unkept-lf",
            with_map(&json!(character_map(unkept_ctrl))),
            true,
        ),
        ("kept-lf", with_map(&json!(character_map(kept_lf))), false),
    ];

    let mut out = String::new();
    let mut text = String::new();
    let mut cases = 0usize;
    for (name, (enc, map), count_leading_kept_lf) in &encoders {
        let mut check = |sample: &str| {
            cases += 1;
            super::TAKEN_BYTES.with(|count| count.set(0));
            let mapped_got = enc.mapped(map, sample, &mut out, 0);
            let actual_taken = super::TAKEN_BYTES.with(Cell::get);
            let expected_taken = expected_mapped_taken_bytes(enc, sample, *count_leading_kept_lf);
            assert_eq!(
                actual_taken, expected_taken,
                "{name}: taken mismatch for {sample:?}"
            );
            let want = map.normalize_string(sample);
            assert_eq!(mapped_got, want, "{name}: mapped {sample:?}");
            assert_eq!(
                enc.normalized(map, sample, &mut out),
                want,
                "{name}: normalized {sample:?}"
            );
        };
        for &a in &classes {
            for &b in &classes {
                for sep in ["", "x", "xy"] {
                    text.clear();
                    text.push_str(a);
                    text.push_str(sep);
                    text.push_str(b);
                    check(&text);
                }
                for &c in &classes {
                    text.clear();
                    text.push_str(a);
                    text.push_str(b);
                    text.push_str(c);
                    check(&text);
                }
            }
        }
    }
    assert_eq!(cases, 3388);
}

#[test]
fn every_short_text_of_neighbors_of_each_kind_maps_as_the_library_does() {
    // Every text of up to four characters from a letter, a carriage return
    // and a line feed, characters of the ranges, a mark that extends the
    // cluster before it, a prepended mark, the joiner and a kana voicing
    // mark: a pair the segmenter joins after a character of the ranges
    // appears with each neighbor before it.
    let letters = [
        "a", "\r", "\n", "\u{4e2d}", "\u{3001}", "\u{ff21}", "\u{301}", "\u{600}", "\u{200d}",
        "\u{3099}",
    ];
    let texts = texts_of(&letters, 4);
    for (name, charsmap) in compared_maps() {
        let (encoder, map) = with_map(&charsmap);
        let mut out = String::new();
        for text in &texts {
            assert_eq!(
                encoder.normalized(&map, text, &mut out),
                map.normalize_string(text),
                "{name}: {text:?}"
            );
        }
    }
}

/// A random text of up to 12 characters drawn from the neighbors, the
/// range ends, ASCII and any code point, by a fixed xorshift.
fn random_text(state: &mut u64, ends: &[char], text: &mut String) {
    let mut next = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    text.clear();
    let len = next() % 12 + 1;
    for _ in 0..len {
        let pick = next();
        let c = match pick % 4 {
            0 => NEIGHBORS[(pick >> 8) as usize % NEIGHBORS.len()],
            1 => ends[(pick >> 8) as usize % ends.len()],
            2 => char::from((pick >> 8) as u8 & 0x7F),
            _ => char::from_u32((pick >> 8) as u32 % 0x11_0000).unwrap_or('\u{4e00}'),
        };
        text.push(c);
    }
}

/// The whole sweep: every code point alone, doubled and beside each
/// neighbor, each end of the ranges between every two neighbors, and two
/// million random texts, under each map of
/// `compared_maps` and, where `UNIGRAM_CHARSMAP_FROM` names a tokenizer
/// file, under its precompiled map too. Run it with:
///
/// ```text
/// UNIGRAM_CHARSMAP_FROM=<tokenizer.json> cargo test -p llm-tokenizer --release --lib every_code_point_and_random -- --ignored
/// ```
#[test]
#[ignore = "the whole sweep runs for minutes; its command is in the doc"]
fn every_code_point_and_random_texts_map_as_the_library_does() {
    let mut maps = compared_maps();
    if let Some(path) = std::env::var_os("UNIGRAM_CHARSMAP_FROM") {
        let file: Value = serde_json::from_str(
            &std::fs::read_to_string(&path).expect("the tokenizer file reads"),
        )
        .expect("the tokenizer file is JSON");
        maps.push((
            "named file",
            file["normalizer"]["precompiled_charsmap"].clone(),
        ));
    }
    let ends: Vec<char> = range_ends().collect();
    for (name, charsmap) in maps {
        let (encoder, map) = with_map(&charsmap);
        compare_around(
            &encoder,
            &map,
            (0..=0x10_FFFF).filter_map(char::from_u32),
            false,
        );
        compare_around(&encoder, &map, range_ends(), true);
        let mut out = String::new();
        let mut text = String::new();
        let mut state = 0x2545_F491_4F6C_DD1D;
        for _ in 0..2_000_000 {
            random_text(&mut state, &ends, &mut text);
            assert_eq!(
                encoder.normalized(&map, &text, &mut out),
                map.normalize_string(&text),
                "{name}: {text:?}"
            );
        }
    }
}

#[test]
fn only_the_characters_of_the_ranges_are_taken_alone() {
    // A character at each end of every range is taken on an empty map, and
    // one beside each end is not, and neither is a neighbor outside the
    // ranges; a byte of ASCII is taken.
    let (empty, _) = with_map(&json!(character_map(&[] as &[(&str, &str)])));
    let inside = [
        '\u{a1}', '\u{a8}', '\u{aa}', '\u{ac}', '\u{af}', '\u{e9}', '\u{2ff}', '\u{370}',
        '\u{482}', '\u{48a}', '\u{58f}', '\u{5c8}', '\u{5ff}', '\u{606}', '\u{60f}', '\u{61b}',
        '\u{61d}', '\u{64a}', '\u{660}', '\u{66f}', '\u{671}', '\u{6d5}', '\u{6ee}', '\u{6ff}',
        '\u{2010}', '\u{201c}', '\u{201d}', '\u{2014}', '\u{2027}', '\u{202f}', '\u{203b}',
        '\u{203d}', '\u{2048}', '\u{204a}', '\u{205f}', '\u{3000}', '\u{3029}', '\u{3031}',
        '\u{303c}', '\u{303e}', '\u{303f}', '\u{3041}', '\u{3096}', '\u{309b}', '\u{30ff}',
        '\u{31f0}', '\u{31ff}', '\u{3400}', '\u{4dbf}', '\u{4e00}', '\u{9fff}', '\u{f900}',
        '\u{faff}', '\u{ff01}', '\u{ff60}', 'a', '\r', '\n', '\u{7f}',
    ];
    let outside = [
        '\u{80}',
        '\u{9f}',
        '\u{a0}',
        '\u{a9}',
        '\u{ad}',
        '\u{ae}',
        '\u{300}',
        '\u{301}',
        '\u{36f}',
        '\u{483}',
        '\u{489}',
        '\u{590}',
        '\u{591}',
        '\u{5c7}',
        '\u{600}',
        '\u{605}',
        '\u{610}',
        '\u{61c}',
        '\u{64b}',
        '\u{670}',
        '\u{6dd}',
        '\u{700}',
        '\u{2000}',
        '\u{200a}',
        '\u{200b}',
        '\u{200c}',
        '\u{200d}',
        '\u{200f}',
        '\u{2028}',
        '\u{202e}',
        '\u{203c}',
        '\u{2049}',
        '\u{2060}',
        '\u{206f}',
        '\u{20000}',
        '\u{3ffff}',
        '\u{2fff}',
        '\u{2e80}',
        '\u{302a}',
        '\u{302f}',
        '\u{3030}',
        '\u{303d}',
        '\u{3040}',
        '\u{3097}',
        '\u{3099}',
        '\u{309a}',
        '\u{3100}',
        '\u{31ef}',
        '\u{3200}',
        '\u{33ff}',
        '\u{4dc0}',
        '\u{4dff}',
        '\u{a000}',
        '\u{f8ff}',
        '\u{fb00}',
        '\u{ff00}',
        '\u{ff61}',
        '\u{1ffff}',
        '\u{40000}',
        '\u{1f600}',
        '\u{ac00}',
        '\u{10ffff}',
    ];
    let unit = |c: char| empty.unit(c.to_string().as_bytes(), 0);
    for c in inside {
        assert!(unit(c), "{c:?}");
    }
    for c in outside {
        assert!(!unit(c), "{c:?}");
    }
}

/// Every code point in `TWO_BYTE_CANDIDATES` and `PUNCT_CANDIDATES` normalizes
/// identically to the library alone and between every pair of neighbors
/// covering ASCII, space, CJK, combining mark, Hangul stop, admitted two-byte,
/// admitted General Punctuation, and stretch edges.
#[test]
fn every_admitted_two_byte_and_punctuation_code_point_matches_library_between_neighbors() {
    let neighbors = [
        "", "a", " ", "\u{4e2d}", "\u{301}", "\u{d55c}", "\u{e9}", "\u{201c}",
    ];
    let (encoder, map) = with_map(&json!(character_map(&[
        ("\u{a0}", " "),
        ("\u{2000}", " "),
        ("\u{2026}", "..."),
        ("\u{bc}", "1/4"),
        ("\u{301}", ""),
        ("e\u{301}", "\u{e9}"),
    ])));
    let mut out = String::new();
    let mut text = String::new();
    let mut checked = 0usize;
    for range in super::TWO_BYTE_CANDIDATES
        .iter()
        .chain(super::PUNCT_CANDIDATES.iter())
    {
        for code in range.clone() {
            let c = char::from_u32(code).expect("candidate is a scalar value");
            checked += 1;
            for left in neighbors {
                for right in neighbors {
                    text.clear();
                    text.push_str(left);
                    text.push(c);
                    text.push_str(right);
                    assert_eq!(
                        encoder.normalized(&map, &text, &mut out),
                        map.normalize_string(&text),
                        "U+{code:04X} in {text:?}"
                    );
                }
            }
        }
    }
    assert_eq!(checked, 1_460);
}

/// A model whose precompiled character map rewrites characters inside
/// `TWO_BYTE_CANDIDATES` or `PUNCT_CANDIDATES` (to another character, to
/// several, to nothing, or as folded spaces) does not admit those characters
/// into `Kept`, keeping them on the library's road with exact parity;
/// untouched characters in the same ranges remain admitted.
#[test]
fn map_rewriting_an_admitted_character_leaves_it_on_the_library_road() {
    let entries: &[(&str, &str)] = &[
        ("\u{e9}", "e"),         // rewrite to another character (Latin-1)
        ("\u{410}", "A"),        // rewrite to another character (Cyrillic)
        ("\u{201c}", "<<"),      // rewrite to several characters (General Punctuation)
        ("\u{2026}", "..."),     // NFKC ellipsis expansion
        ("\u{bc}", "1/4"),       // NFKC fraction expansion
        ("\u{3b1}", ""),         // rewrite to nothing (Greek)
        ("\u{a0}", " "),         // folded space (NBSP)
        ("\u{2000}", " "),       // folded space (EN QUAD)
        ("\u{200a}", " "),       // folded space (HAIR SPACE)
        ("e\u{301}", "\u{e9}"),  // decomposed Latin letter + combining acute
        ("\u{e9}\u{301}", "E"),  // precomposed letter + combining acute
        ("\u{5d0}\u{5b8}", "A"), // Hebrew letter + vowel point
        ("\u{627}\u{64e}", "A"), // Arabic letter + fatha
    ];
    let (encoder, map) = with_map(&json!(character_map(entries)));

    // Every rewritten character and folded space is rejected by `unit`.
    for rejected in [
        '\u{e9}', '\u{410}', '\u{201c}', '\u{2026}', '\u{bc}', '\u{3b1}', '\u{a0}', '\u{2000}',
        '\u{200a}', '\u{300}', '\u{301}', '\u{483}', '\u{5b8}', '\u{64e}', '\u{200c}', '\u{200d}',
        '\u{fe0f}',
    ] {
        assert!(
            !encoder.unit(rejected.to_string().as_bytes(), 0),
            "rewritten or excluded {rejected:?} must not be admitted"
        );
    }

    // Untouched characters in the same blocks remain admitted.
    for admitted in [
        '\u{e8}', '\u{411}', '\u{201d}', '\u{2014}', '\u{3b2}', '\u{5d0}', '\u{627}',
    ] {
        assert!(
            encoder.unit(admitted.to_string().as_bytes(), 0),
            "unchanged {admitted:?} should remain admitted"
        );
    }

    let mut out = String::new();
    for sample in [
        "r\u{e9}sum\u{e9} cr\u{e8}me",
        "re\u{301}sume\u{301} r\u{e9}\u{301}sum\u{e9}",
        "\u{410}\u{411}\u{412} \u{3b1}\u{3b2}\u{3b3}",
        "\u{201c}hello\u{201d}\u{2014}wait\u{2026} \u{bc}",
        "a\u{a0}b\u{2000}c\u{200a}d",
        "\u{5d0}\u{5b8}\u{5d1} \u{627}\u{64e}\u{628}",
        "a\u{200c}b\u{200d}c \u{4e2d}\u{fe0f}",
        "   \u{200b}abc\u{200d}   \u{202f}the\u{2026}   \u{a0}cr\u{e8}me\u{200b}\u{201d}",
    ] {
        assert_eq!(
            encoder.normalized(&map, sample, &mut out),
            map.normalize_string(sample),
            "parity failed for {sample:?}"
        );
    }
    // Mixed kept-ASCII + rejected 0xE2/0xC2 stops take zero bytes through map_taken.
    super::TAKEN_BYTES.with(|count| count.set(0));
    let got = encoder.normalized(&map, "   \u{200b}   \u{200d}   \u{a0}   \u{2026}", &mut out);
    assert_eq!(super::TAKEN_BYTES.with(Cell::get), 0);
    assert_eq!(
        got,
        map.normalize_string("   \u{200b}   \u{200d}   \u{a0}   \u{2026}")
    );
}

/// Corrupts the leaf replacement offset of `key` in a single-entry precompiled
/// character map to `bad_offset` (past the replacement blob or mid-character).
fn malformed_character_map(key: &str, replacement: &str, bad_offset: u32) -> Value {
    let encoded = character_map(&[(key, replacement)]);
    let mut raw = STANDARD.decode(encoded).expect("valid base64");
    let unit = |buf: &[u8], pos: usize| -> usize {
        u32::from_le_bytes(buf[4 + pos * 4..8 + pos * 4].try_into().expect("unit")) as usize
    };
    let mut pos = 0usize;
    let u0 = unit(&raw, pos);
    pos ^= (u0 >> 10) << ((u0 & (1 << 9)) >> 6);
    for &c in key.as_bytes() {
        pos ^= usize::from(c);
        let u = unit(&raw, pos);
        pos ^= (u >> 10) << ((u & (1 << 9)) >> 6);
    }
    let corrupted = (1u32 << 31) | bad_offset;
    raw[4 + pos * 4..8 + pos * 4].copy_from_slice(&corrupted.to_le_bytes());
    json!(STANDARD.encode(raw))
}

/// A malformed precompiled character map whose non-ASCII candidate replacement
/// offset points past the replacement blob or inside a multi-byte UTF-8
/// character declines to the fallback path so the tokenizer still loads and
/// encodes text that does not touch the corrupt key; valid maps agree with
/// `Precompiled::transform` across every probe.
#[test]
fn malformed_precompiled_map_declines_and_falls_back_for_ascii() {
    for (label, offset) in [("past blob", 999u32), ("mid character", 1u32)] {
        let mut def = definition();
        def["normalizer"]["precompiled_charsmap"] =
            malformed_character_map("\u{e9}", "\u{4e2d}", offset);
        let lib = library(&def);
        assert!(
            matches!(
                UnigramEncoder::from_tokenizer(&*lib),
                Err(super::UnigramLoadError::Declined(_))
            ),
            "{label}: corrupt non-ASCII candidate must decline rather than error or panic at load"
        );
        let tok = HuggingFaceTokenizer::from_tokenizer(lib.clone());
        let got = tok.encode("a b", false).expect("fallback encodes ASCII");
        let want = lib.encode("a b", false).expect("library encodes ASCII");
        assert_eq!(got.token_ids(), want.get_ids(), "{label}: ASCII ids match");

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&def).expect("json")).expect("write");
        let from_file = HuggingFaceTokenizer::from_file(path.to_str().expect("utf8 path"))
            .expect("corrupt non-ASCII key still loads from file");
        assert_eq!(
            from_file
                .encode("a b", false)
                .expect("file fallback encodes ASCII")
                .token_ids(),
            want.get_ids(),
            "{label}: from_file ASCII ids match"
        );
    }

    // Checked `Charsmap::transform` and `Charsmap::leaves_unchanged` agree with
    // `Precompiled::transform` on every ASCII byte and every candidate code
    // point for valid maps.
    for (name, charsmap) in compared_maps() {
        let (_, map) = with_map(&charsmap);
        let checked = super::Charsmap::from_precompiled(&map).expect("valid map parses");
        let mut buf = [0u8; 4];
        for byte in 0u8..128 {
            let text: &str = char::from(byte).encode_utf8(&mut buf);
            let lib_res = map.transform(text);
            assert_eq!(
                checked.transform(text).expect("valid ASCII"),
                lib_res,
                "{name}: ASCII {byte}"
            );
            assert_eq!(
                checked.leaves_unchanged(text).expect("valid ASCII"),
                lib_res.is_none_or(|to| to == text),
                "{name}: leaves_unchanged ASCII {byte}"
            );
        }
        for range in super::TWO_BYTE_CANDIDATES
            .iter()
            .chain(super::PUNCT_CANDIDATES.iter())
            .chain(super::CJK_3000_CANDIDATES.iter())
        {
            for code in range.clone() {
                let c = char::from_u32(code).expect("scalar");
                let text: &str = c.encode_utf8(&mut buf);
                let lib_res = map.transform(text);
                assert_eq!(
                    checked.transform(text).expect("valid candidate"),
                    lib_res,
                    "{name}: U+{code:04X}"
                );
                assert_eq!(
                    checked.leaves_unchanged(text).expect("valid candidate"),
                    lib_res.is_none_or(|to| to == text),
                    "{name}: leaves_unchanged U+{code:04X}"
                );
            }
        }
        let admitted = super::Admitted::of(&checked).expect("admitted");
        if admitted.cjk_ideographs_unchanged {
            for code in super::IDEOGRAPHS_FIRST..=super::IDEOGRAPHS_LAST {
                let c = char::from_u32(code).expect("scalar");
                let text: &str = c.encode_utf8(&mut buf);
                assert!(
                    map.transform(text).is_none_or(|to| to == text),
                    "{name}: cjk_ideographs_unchanged admitted rewritten U+{code:04X}"
                );
            }
        }
    }
}

/// A corrupt replacement offset on any ASCII lookup read at load (every single
/// ASCII byte including `\r`, and `"\r\n"`) or an OOB `\r -> \n` transition
/// must fail at load rather than deferring a panic into request handling:
/// fallible file and factory loaders return `Err`, and infallible
/// `from_tokenizer` panics at load with a message naming the character map.
#[test]
fn corrupt_ascii_precompiled_map_fails_at_load() {
    let panic_message = |payload: Box<dyn std::any::Any + Send>| -> String {
        if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else {
            String::new()
        }
    };

    for key in ["b", "\r", "\r\n"] {
        for (label, offset) in [("mid character", 1u32), ("past blob", 999u32)] {
            let mut def = definition();
            def["normalizer"]["precompiled_charsmap"] =
                malformed_character_map(key, "\u{4e2d}", offset);
            let lib = library(&def);
            assert!(
                matches!(
                    UnigramEncoder::from_tokenizer(&*lib),
                    Err(super::UnigramLoadError::CorruptCharsmap(_))
                ),
                "key={key:?} {label}: corrupt ASCII entry must report CorruptCharsmap"
            );

            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("tokenizer.json");
            std::fs::write(&path, serde_json::to_vec(&def).expect("json")).expect("write");
            let path_str = path.to_str().expect("utf8 path");
            let file_err = HuggingFaceTokenizer::from_file(path_str)
                .err()
                .expect("from_file must fail at load on corrupt ASCII charsmap");
            assert!(
                file_err.to_string().contains("precompiled character map"),
                "key={key:?} {label}: error names precompiled character map: {file_err}"
            );
            assert!(
                crate::create_tokenizer_from_file(path_str).is_err(),
                "key={key:?} {label}: create_tokenizer_from_file must fail at load"
            );

            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = HuggingFaceTokenizer::from_tokenizer(lib);
            }));
            let payload = panicked.expect_err("infallible from_tokenizer must panic at load");
            let msg = panic_message(payload);
            assert!(
                msg.contains("precompiled character map"),
                "key={key:?} {label}: panic message names precompiled character map: {msg:?}"
            );
        }
    }

    // A `\r` node whose child offset sends `\n` out of the trie fails at load.
    let mut raw = STANDARD
        .decode(character_map(&[("\r", "\r")]))
        .expect("valid base64");
    let trie_len = u32::from_le_bytes(raw[..4].try_into().expect("header")) as usize / 4;
    let u0 = u32::from_le_bytes(raw[4..8].try_into().expect("u0")) as usize;
    let root = (u0 >> 10) << ((u0 & (1 << 9)) >> 6);
    let cr_pos = root ^ usize::from(b'\r');
    let bad_off = ((trie_len + 64) ^ cr_pos) as u32;
    let bad_unit = (bad_off << 10) | u32::from(b'\r');
    raw[4 + cr_pos * 4..8 + cr_pos * 4].copy_from_slice(&bad_unit.to_le_bytes());
    let mut crlf_oob_def = definition();
    crlf_oob_def["normalizer"]["precompiled_charsmap"] = json!(STANDARD.encode(raw));
    let crlf_lib = library(&crlf_oob_def);
    assert!(
        matches!(
            UnigramEncoder::from_tokenizer(&*crlf_lib),
            Err(super::UnigramLoadError::CorruptCharsmap(_))
        ),
        "OOB \\r -> \\n transition must fail at load"
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&crlf_oob_def).expect("json")).expect("write");
    assert!(HuggingFaceTokenizer::from_file(path.to_str().expect("utf8 path")).is_err());

    // Healthy map with `\r -> \r` loads cleanly and still excludes `\r` from `kept`.
    let (cr_enc, _) = with_map(&json!(character_map(&[("\r", "\r"), ("\r\n", "\n")])));
    assert!(!cr_enc.keeps(b'\r'), "\\r is never kept");
}

/// Because `Precompiled::transform` uses only `results[0]` (the shortest
/// matching prefix leaf), a deeper leaf shadowed by a valid shorter leaf is
/// never sliced at request time: it must load cleanly and serve identically to
/// the library rather than triggering a false load refusal.
#[test]
fn shadowed_corrupt_deeper_leaf_loads_and_serves() {
    let corrupt_key_in_map = |entries: &[(&[u8], &str)], key: &[u8], bad_offset: u32| -> Value {
        let mut raw = STANDARD.decode(character_map(entries)).expect("base64");
        let unit = |buf: &[u8], pos: usize| -> usize {
            u32::from_le_bytes(buf[4 + pos * 4..8 + pos * 4].try_into().expect("unit")) as usize
        };
        let mut pos = 0usize;
        let u0 = unit(&raw, pos);
        pos ^= (u0 >> 10) << ((u0 & (1 << 9)) >> 6);
        for &c in key {
            pos ^= usize::from(c);
            let u = unit(&raw, pos);
            pos ^= (u >> 10) << ((u & (1 << 9)) >> 6);
        }
        let corrupted = (1u32 << 31) | bad_offset;
        raw[4 + pos * 4..8 + pos * 4].copy_from_slice(&corrupted.to_le_bytes());
        json!(STANDARD.encode(raw))
    };

    // 1. Valid `\r -> " "` shadows corrupt `\r\n` leaf (both mid-char and past-blob):
    //    `character_map` lays out the blob as ` \0中\0`, so offset 1 is the NUL
    //    terminator after ` ` (a valid empty replacement) while offset 3 hits
    //    continuation byte `0xB8` inside `中`.
    for offset in [3u32, 999u32] {
        let mut def = definition();
        def["normalizer"]["precompiled_charsmap"] =
            corrupt_key_in_map(&[(b"\r", " "), (b"\r\n", "\u{4e2d}")], b"\r\n", offset);
        let lib = library(&def);
        assert!(
            UnigramEncoder::from_tokenizer(&*lib).is_ok(),
            "shadowed corrupt \\r\\n (off={offset}) must load on Native road"
        );
        let tok = HuggingFaceTokenizer::from_tokenizer(lib.clone());
        for text in ["a\r\nb", "a\rb", "a b"] {
            assert_eq!(
                tok.encode(text, false).expect("crate").token_ids(),
                lib.encode(text, false).expect("lib").get_ids(),
                "shadowed \\r\\n parity on {text:?}"
            );
        }
    }

    // 2. Valid `a -> A` shadows corrupt `a\u{0301}` leaf, and an overlong
    //    unreachable continuation `a\xE0\x80\x80` does not block loading.
    //    Both blobs are `A\0中\0`, so offset 3 falls inside `中`.
    for (entries, bad_key, sample) in [
        (
            &[(b"a".as_slice(), "A"), ("a\u{0301}".as_bytes(), "\u{4e2d}")][..],
            "a\u{0301}".as_bytes(),
            "a a\u{0301} b",
        ),
        (
            &[
                (b"a".as_slice(), "A"),
                (b"a\xE0\x80\x80".as_slice(), "\u{4e2d}"),
            ][..],
            b"a\xE0\x80\x80".as_slice(),
            "a b",
        ),
    ] {
        let mut def = definition();
        def["normalizer"]["precompiled_charsmap"] = corrupt_key_in_map(entries, bad_key, 3);
        let lib = library(&def);
        assert!(UnigramEncoder::from_tokenizer(&*lib).is_ok());
        let tok = HuggingFaceTokenizer::from_tokenizer(lib.clone());
        assert_eq!(
            tok.encode(sample, false).expect("crate").token_ids(),
            lib.encode(sample, false).expect("lib").get_ids(),
        );
    }
}

/// A hostile 1,031-byte bushy cyclic double-array trie (`trie[0] = 0`,
/// `trie[c] = (c << 10) | c` for `c = 1..=255`) must execute only a bounded
/// number of unit reads at load (fixed 129 ASCII/CRLF lookups + 1,460 two-byte
/// and punctuation + 243 `U+30xx` candidate probes + up to 2,048 CJK range
/// reads, zero unbounded recursion).
#[test]
fn hostile_cyclic_trie_load_is_bounded() {
    let mut raw = Vec::with_capacity(4 + 256 * 4 + 3);
    raw.extend_from_slice(&(256u32 * 4).to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    for c in 1u32..=255 {
        raw.extend_from_slice(&((c << 10) | c).to_le_bytes());
    }
    raw.extend_from_slice(b"ok\0");
    assert_eq!(raw.len(), 1_031);

    let mut def = definition();
    def["normalizer"]["precompiled_charsmap"] = json!(STANDARD.encode(raw));
    let lib = library(&def);

    super::CHARS_TRIE_STEPS.with(|steps| steps.set(0));
    assert!(
        UnigramEncoder::from_tokenizer(&*lib).is_ok(),
        "cyclic trie with no leaves must load cleanly"
    );
    let steps = super::CHARS_TRIE_STEPS.with(Cell::get);
    assert!(
        steps <= 10_000,
        "load must stay O(probes) on hostile cyclic trie, got {steps} unit reads"
    );
}

/// A double-array trie walk that leaves the array returns an error from
/// `Charsmap::unit` instead of indexing `trie_raw` out of bounds: an ASCII-
/// reachable walk fails at load (`CorruptCharsmap` / `from_file` `Err` /
/// `from_tokenizer` panic), while a non-ASCII-only walk declines and loads.
#[test]
fn precompiled_map_oob_trie_walk_fails_at_load() {
    // One unit whose root offset (1) sends ASCII byte 2 to unit 3, past the
    // single-unit array. `UnigramEncoder::from_tokenizer` must return
    // `CorruptCharsmap` without panicking inside `Charsmap::unit`.
    let mut def = definition();
    def["normalizer"]["precompiled_charsmap"] = json!(STANDARD.encode([4u8, 0, 0, 0, 0, 4, 0, 0]));
    let lib = library(&def);
    assert!(
        matches!(
            UnigramEncoder::from_tokenizer(&*lib),
            Err(super::UnigramLoadError::CorruptCharsmap(_))
        ),
        "ASCII-reachable OOB trie walk must return CorruptCharsmap"
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&def).expect("json")).expect("write");
    assert!(
        HuggingFaceTokenizer::from_file(path.to_str().expect("utf8 path")).is_err(),
        "from_file must return Err at load on ASCII-reachable OOB trie"
    );
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = HuggingFaceTokenizer::from_tokenizer(lib);
    }));
    assert!(
        panicked.is_err(),
        "from_tokenizer must panic at load on ASCII-reachable OOB trie"
    );

    // 129 units: root offset 1 keeps every ASCII byte `0..128` in bounds
    // (`1 ^ b <= 127 < 129`) with no match, while non-ASCII lead `0xC2`
    // steps to `1 ^ 0xC2 = 195 >= 129`. Loads via fallback and encodes ASCII.
    let mut raw = Vec::with_capacity(4 + 129 * 4);
    raw.extend_from_slice(&(129u32 * 4).to_le_bytes());
    raw.extend_from_slice(&(1u32 << 10).to_le_bytes());
    raw.resize(4 + 129 * 4, 0);
    let mut non_ascii_def = definition();
    non_ascii_def["normalizer"]["precompiled_charsmap"] = json!(STANDARD.encode(raw));
    let non_ascii_lib = library(&non_ascii_def);
    assert!(
        matches!(
            UnigramEncoder::from_tokenizer(&*non_ascii_lib),
            Err(super::UnigramLoadError::Declined(_))
        ),
        "non-ASCII-only OOB trie walk must decline to fallback"
    );
    let tok = HuggingFaceTokenizer::from_tokenizer(non_ascii_lib.clone());
    assert_eq!(
        tok.encode("a b", false)
            .expect("fallback encodes")
            .token_ids(),
        non_ascii_lib
            .encode("a b", false)
            .expect("lib encodes")
            .get_ids()
    );
}

/// Checks every NUL boundary of `Charsmap::transform`: a replacement blob
/// without a trailing NUL (last byte non-NUL), a replacement whose terminating
/// NUL sits at the last byte of the blob, and input chunks ending in NUL.
#[test]
fn precompiled_map_nul_at_last_byte_and_unterminated_replacement() {
    // 1. Replacement blob with NO trailing NUL (last byte is part of the
    //    replacement text) across ASCII `kept`, two-byte, and General
    //    Punctuation `Admitted::of` roads, including replacements that merely
    //    start with the key followed by another byte.
    for (key, replacement, expect_same) in [
        ("b", "xy", false),
        ("b", "bx", false),
        ("b", "b", true),
        ("\u{e9}", "xy", false),
        ("\u{e9}", "\u{e9}x", false),
        ("\u{e9}", "\u{e9}", true),
        ("\u{2014}", "xy", false),
        ("\u{2014}", "\u{2014}x", false),
        ("\u{2014}", "\u{2014}", true),
    ] {
        let mut raw = STANDARD
            .decode(character_map(&[(key, replacement)]))
            .expect("valid base64");
        assert_eq!(raw.pop(), Some(0), "builder ends replacement blob with NUL");
        let charsmap_json = json!(STANDARD.encode(raw));
        let (encoder, map) = with_map(&charsmap_json);
        let checked = super::Charsmap::from_precompiled(&map).expect("unterminated blob parses");
        assert_eq!(
            checked.transform(key).expect("transform"),
            Some(replacement),
            "unterminated replacement for {key:?} must include its final byte"
        );
        assert_eq!(
            checked.transform(key).expect("transform"),
            map.transform(key)
        );
        assert_eq!(
            checked.leaves_unchanged(key).expect("leaves_unchanged"),
            expect_same,
            "unterminated leaves_unchanged for {key:?} -> {replacement:?}"
        );
        if key == "b" {
            assert_eq!(encoder.keeps(b'b'), expect_same);
        } else if key == "\u{e9}" {
            assert_eq!(encoder.admitted.keeps_two_byte(0xC3, 0xA9), expect_same);
        } else {
            assert_eq!(encoder.admitted.keeps_punct(0x80, 0x94), expect_same);
        }
    }

    // 2. Replacement whose terminating NUL is the very last byte of `norm`
    //    across ASCII `kept`, two-byte, and General Punctuation roads (both
    //    exact match and longer prefix match), plus input chunks with NUL at
    //    the start or last byte (`"\0"`, `"\0b"`, `"b\0"`).
    for (key, replacement, expect_same) in [
        ("b", "b", true),
        ("b", "bx", false),
        ("\u{e9}", "\u{e9}", true),
        ("\u{e9}", "\u{e9}x", false),
        ("\u{2014}", "\u{2014}", true),
        ("\u{2014}", "\u{2014}x", false),
    ] {
        let map_json = json!(character_map(&[(key, replacement)]));
        let (encoder, map) = with_map(&map_json);
        let checked = super::Charsmap::from_precompiled(&map).expect("valid map");
        assert_eq!(checked.norm.as_bytes().last(), Some(&0u8));
        assert_eq!(checked.transform(key).expect("key"), Some(replacement));
        assert_eq!(checked.transform(key).expect("key"), map.transform(key));
        assert_eq!(
            checked.leaves_unchanged(key).expect("leaves_unchanged"),
            expect_same
        );
        if key == "b" {
            assert_eq!(encoder.keeps(b'b'), expect_same);
        } else if key == "\u{e9}" {
            assert_eq!(encoder.admitted.keeps_two_byte(0xC3, 0xA9), expect_same);
        } else {
            assert_eq!(encoder.admitted.keeps_punct(0x80, 0x94), expect_same);
        }
    }

    // Embedded NUL in `chunk` when `norm` has two trailing NULs (`"b\0\0"`):
    // `Precompiled::transform("b\0")` stops at the first NUL (`Some("b") !=
    // "b\0"`), so `leaves_unchanged("b\0")` must return `false`.
    let mut double_nul = STANDARD
        .decode(character_map(&[("b", "b")]))
        .expect("valid base64");
    double_nul.push(0);
    let (_, double_nul_map) = with_map(&json!(STANDARD.encode(double_nul)));
    let double_nul_checked = super::Charsmap::from_precompiled(&double_nul_map).expect("valid map");
    assert_eq!(double_nul_map.transform("b\0"), Some("b"));
    assert!(!double_nul_checked
        .leaves_unchanged("b\0")
        .expect("embedded nul"));
    assert!(double_nul_checked.leaves_unchanged("b").expect("plain b"));

    let single = json!(character_map(&[("b", "xy")]));
    let (encoder, map) = with_map(&single);
    let checked = super::Charsmap::from_precompiled(&map).expect("valid map");
    assert_eq!(checked.norm.as_bytes().last(), Some(&0u8));
    assert_eq!(checked.transform("b").expect("b"), Some("xy"));
    assert_eq!(checked.transform("\0").expect("nul"), None);
    assert_eq!(checked.transform("\0b").expect("nul+b"), None);
    assert_eq!(checked.transform("b\0").expect("b+nul"), Some("xy"));
    assert_eq!(
        checked.transform("b\0").expect("b+nul"),
        map.transform("b\0")
    );
    assert!(checked.leaves_unchanged("\0").expect("nul"));
    assert!(!checked.leaves_unchanged("b\0").expect("b+nul"));
    assert!(!encoder.keeps(b'b'));

    let mut def = definition();
    def["normalizer"]["precompiled_charsmap"] = single;
    let lib = library(&def);
    let tok = HuggingFaceTokenizer::from_tokenizer(lib.clone());
    for input in ["\0", "a\0", "b\0", "a b\0"] {
        assert_eq!(
            tok.encode(input, false).expect("crate encodes").token_ids(),
            lib.encode(input, false).expect("lib encodes").get_ids(),
            "encode parity with trailing NUL on {input:?}"
        );
    }
}

/// Every non-ASCII candidate pointing at one shared multi-megabyte replacement
/// (even one whose prefix matches a candidate character) must be rejected in
/// O(1) bytes per candidate rather than scanning to the trailing NUL.
#[test]
fn hostile_shared_long_replacement_admission_is_bounded() {
    let mut units = vec![0u32; 768];
    units[0] = 256u32 << 10;
    for b in (0xC2u32..=0xDBu32).chain(std::iter::once(0xE2u32)) {
        let pos = 256usize ^ (b as usize);
        let off = (pos ^ 512) as u32;
        units[pos] = (off << 10) | (1u32 << 8) | b;
    }
    units[512] = 1u32 << 31;

    let mut raw = Vec::with_capacity(4 + units.len() * 4 + (1 << 20) + 4);
    raw.extend_from_slice(&((units.len() * 4) as u32).to_le_bytes());
    for u in units {
        raw.extend_from_slice(&u.to_le_bytes());
    }
    // Start with valid candidate `\u{00e9}` followed by 1 MiB of `'x'` before
    // the NUL: `\u{00e9}` matches its first two bytes and must still reject on
    // byte 2 without scanning the rest of the blob.
    raw.extend_from_slice("\u{00e9}".as_bytes());
    raw.resize(raw.len() + (1 << 20), b'x');
    raw.push(0);

    let mut def = definition();
    def["normalizer"]["precompiled_charsmap"] = json!(STANDARD.encode(raw));
    let lib = library(&def);

    super::CHARS_NORM_BYTES.with(|bytes| bytes.set(0));
    let encoder =
        UnigramEncoder::from_tokenizer(&*lib).expect("loads without scanning 1 MiB * 1460");
    let norm_bytes = super::CHARS_NORM_BYTES.with(Cell::get);
    // Worst-case `chunk.len() + 1` bound across all 1,389 two-byte and 71
    // three-byte punctuation candidates (ASCII is unmapped): 1,389 * 3 + 71 * 4 = 4,451.
    // Exact short-circuiting reads on the `"\u{00e9}x..."` (`[0xC3, 0xA9, b'x']`)
    // prefix: 1,325 lead-mismatch two-byte (1 B) + 63 second-byte-mismatch `0xC3`
    // (2 B) + 1 `\u{00e9}` prefix match rejecting on byte 2 (3 B) + 71 punctuation
    // lead-mismatch (1 B) = 1,525 bytes.
    const MAX_BOUNDED_BYTES: usize = 1_389 * 3 + 71 * 4;
    const EXACT_INSPECTED_BYTES: usize = 1_325 + 63 * 2 + 3 + 71;
    assert!(
        norm_bytes <= MAX_BOUNDED_BYTES,
        "admission must inspect at most {MAX_BOUNDED_BYTES} replacement bytes, got {norm_bytes}"
    );
    assert_eq!(
        norm_bytes, EXACT_INSPECTED_BYTES,
        "unexpected replacement byte count during hostile shared-replacement admission"
    );
    assert!(!encoder.admitted.keeps_two_byte(0xC3, 0xA9));
    assert!(!encoder.admitted.keeps_punct(0x80, 0x94));
}

/// Checks `Admitted::keeps_cjk`, zero-copy borrowing in `normalized()`,
/// `prefix_end` backup before joining marks, `U+3000` and kana voicing marks
/// (`U+3099`/`U+309A`), rewritten ideographs (`U+4E00`, `U+4E2D`, `U+9FFF`),
/// range borders (`U+4DFF`, `U+A000`), corrupt entries inside `0xE4..=0xE9`,
/// and bounded replacement reads on hostile long ideograph replacements.
#[test]
fn unchanged_cjk_zero_copy_and_rewritten_ideographs_match_library() {
    // 1. NFKC-like map: U+3000 -> " ", U+309B -> " \u{3099}", voicing mark
    //    composition (か + U+3099 -> が, は + U+309A -> ぱ), U+4DFF (just
    //    below U+4E00) rewritten, and ideographs U+4E00..=U+9FFF untouched.
    let nfkc_like = json!(character_map(&[
        ("\u{3000}", " "),
        ("\u{309b}", " \u{3099}"),
        ("\u{304b}\u{3099}", "\u{304c}"),
        ("\u{306f}\u{309a}", "\u{3071}"),
        ("\u{30ab}\u{3099}", "\u{30ac}"),
        ("\u{30cf}\u{309a}", "\u{30d1}"),
        ("\u{4e2d}\u{301}", "JOINED"),
        ("\u{304b}\u{301}", "KA"),
        ("\u{4dff}", "HEX"),
        ("\u{a000}", "YI"),
        ("\n", " "),
    ]));
    let (enc, map) = with_map(&nfkc_like);
    assert!(enc.admitted.cjk_ideographs_unchanged);
    assert!(
        !enc.admitted.keeps_cjk(0xE3, 0x80, 0x80),
        "U+3000 rewritten"
    );
    assert!(
        !enc.admitted.keeps_cjk(0xE3, 0x82, 0x9B),
        "U+309B rewritten"
    );
    assert!(!enc.admitted.keeps_cjk(0xE3, 0x82, 0x99), "U+3099 Extend");
    assert!(!enc.admitted.keeps_cjk(0xE3, 0x82, 0x9A), "U+309A Extend");
    assert!(enc.admitted.keeps_cjk(0xE3, 0x80, 0x82), "U+3002 unchanged");
    assert!(enc.admitted.keeps_cjk(0xE3, 0x81, 0x8B), "U+304B unchanged");
    assert!(enc.admitted.keeps_cjk(0xE4, 0xB8, 0x80), "U+4E00 unchanged");
    assert!(enc.admitted.keeps_cjk(0xE9, 0xBF, 0xBF), "U+9FFF unchanged");
    assert!(!enc.admitted.keeps_cjk(0xE4, 0xB7, 0xBF), "U+4DFF outside");

    // Zero-copy borrowing on unchanged text across ASCII, 2-byte, punct, kana,
    // CJK punctuation, and CJK ideographs.
    let mut out = String::new();
    for unchanged in [
        "hello world",
        "caf\u{e9} \u{41f}\u{440}\u{438}\u{432}\u{435}\u{442} \u{645}\u{631}\u{62d}\u{628}\u{627}",
        "\u{201c}\u{4e2d}\u{6587}\u{2014}\u{65e5}\u{672c}\u{8a9e}\u{3001}\u{3072}\u{3089}\u{304c}\u{306a}\u{30fb}\u{30ab}\u{30bf}\u{30ab}\u{30ca}\u{3002}\u{201d}",
        "\u{4e00}\u{4e2d}\u{9fff}",
    ] {
        out.clear();
        let got = enc.normalized(&map, unchanged, &mut out);
        assert_eq!(got, map.normalize_string(unchanged));
        assert!(
            std::ptr::eq(got.as_ptr(), unchanged.as_ptr()),
            "unchanged text must be borrowed zero-copy: {unchanged:?}"
        );
        assert!(out.is_empty());
    }

    // Rewritten/excluded characters, kana + voicing marks (both at start and
    // after a long unchanged CJK prefix so `prefix_end` backs up 3 bytes),
    // combining marks, ZWJ, variation selectors, and range borders must match
    // the library and copy into `out`.
    for changed in [
        "\u{3000}",
        "\u{4e2d}\u{3000}\u{6587}",
        "\u{304b}\u{3099}",
        "\u{4e2d}\u{6587}\u{304b}\u{3099}\u{65e5}\u{672c}",
        "\u{4e2d}\u{6587}\u{306f}\u{309a}\u{3002}",
        "\u{30ab}\u{3099}\u{30cf}\u{309a}",
        "\u{4e2d}\u{309b}\u{6587}",
        "\u{4e2d}\u{4dff}\u{6587}",
        "\u{4e2d}\u{a000}\u{6587}",
        "\u{4e2d}\u{301}",
        "\u{6587}\u{4e2d}\u{301}",
        "\u{4e2d}\u{304b}\u{301}\u{6587}",
        "\u{4e2d}\u{200d}\u{6587}",
        "\u{4e2d}\u{fe0f}",
        "\u{4e2d}\n\u{6587}",
        "abc\u{304b}\u{3099}def",
    ] {
        out.clear();
        let got = enc.normalized(&map, changed, &mut out);
        let want = map.normalize_string(changed);
        assert_eq!(got, want, "mismatch on {changed:?}");
        assert!(
            !std::ptr::eq(got.as_ptr(), changed.as_ptr()),
            "changed/excluded text must not borrow raw input: {changed:?}"
        );
    }

    // 2. Every U+3000..=U+30FF scalar alone and beside combining mark, ZWJ,
    //    variation selector, and kana voicing marks matches the library.
    let marks = [
        "", "a", "\u{301}", "\u{200d}", "\u{fe0f}", "\u{3099}", "\u{309a}",
    ];
    for code in 0x3000u32..=0x30FF {
        let c = char::from_u32(code).expect("scalar");
        for mark in marks {
            let sample = format!("\u{4e2d}{c}{mark}\u{6587}");
            let got = enc.normalized(&map, &sample, &mut out);
            assert_eq!(
                got,
                map.normalize_string(&sample),
                "U+{code:04X} + {mark:?}"
            );
        }
    }

    // 3. Rewritten CJK Unified Ideographs at the lowest (U+4E00), middle
    //    (U+4E2D), and highest (U+9FFF) code points clear
    //    `cjk_ideographs_unchanged` and match the library; an identity-mapped
    //    ideograph keeps `cjk_ideographs_unchanged == true`.
    for (key, rep, expect_unchanged) in [
        ("\u{4e00}", "ONE", false),
        ("\u{4e2d}", "MID", false),
        ("\u{9fff}", "END", false),
        ("\u{4e2d}", "\u{4e2d}", true),
    ] {
        let cmap = json!(character_map(&[(key, rep)]));
        let (re_enc, re_map) = with_map(&cmap);
        assert_eq!(
            re_enc.admitted.cjk_ideographs_unchanged, expect_unchanged,
            "key={key:?} rep={rep:?}"
        );
        let sample = format!("a\u{4e00}{key}\u{9fff}b");
        let got = re_enc.normalized(&re_map, &sample, &mut out);
        assert_eq!(got, re_map.normalize_string(&sample), "key={key:?}");
        assert_eq!(
            std::ptr::eq(got.as_ptr(), sample.as_ptr()),
            expect_unchanged,
            "zero-copy on key={key:?}"
        );
    }

    // 3b. Valid depth-1 (`b"\xE4"`) and depth-2 (`b"\xE4\xB8"`) prefix leaves
    //     inside the CJK lead/second-byte ranges clear `cjk_ideographs_unchanged`
    //     and match library IDs on an ideograph (`中` = E4 B8 AD) whose shortest
    //     prefix matches that leaf. A 6-byte multi-character key (`中文` -> "CN")
    //     with no depth-3 leaf keeps `cjk_ideographs_unchanged == true` because
    //     each ideograph is its own grapheme cluster.
    for (label, raw_key, rep, expect_unchanged, sample) in [
        ("depth1_e4", &b"\xE4"[..], "X", false, "a\u{4e2d}b"),
        ("depth2_e4b8", &b"\xE4\xB8"[..], "X", false, "a\u{4e2d}b"),
        (
            "non_leaf_depth3_pair",
            "\u{4e2d}\u{6587}".as_bytes(),
            "CN",
            true,
            "a\u{4e2d}\u{6587}b",
        ),
    ] {
        let cmap = json!(character_map(&[(raw_key, rep)]));
        let (penc, pmap) = with_map(&cmap);
        let mut pdef = definition();
        pdef["normalizer"]["precompiled_charsmap"] = cmap;
        let plib = library(&pdef);
        assert_eq!(
            penc.admitted.cjk_ideographs_unchanged, expect_unchanged,
            "{label}: cjk_ideographs_unchanged"
        );
        let got = penc.normalized(&pmap, sample, &mut out);
        assert_eq!(got, pmap.normalize_string(sample), "{label}: normalized");
        let wrapped = HuggingFaceTokenizer::from_tokenizer(plib.clone());
        assert_eq!(
            wrapped.encode(sample, false).expect(label).token_ids(),
            plib.encode(sample, false).expect(label).get_ids(),
            "{label}: token ids"
        );
    }

    // 3c. Exhausting the 2,048-unit range budget (32 identity keys spaced 0x40
    //     apart from U+9000, followed by U+9FFF -> "END") declines the fast
    //     road so the late rewrite still applies.
    let budget_keys: Vec<String> = (0u32..32)
        .map(|i| {
            char::from_u32(0x9000 + i * 0x40)
                .expect("ideograph")
                .to_string()
        })
        .collect();
    let budget_refs: Vec<(&str, &str)> = budget_keys
        .iter()
        .map(|k| (k.as_str(), k.as_str()))
        .chain(std::iter::once(("\u{9fff}", "END")))
        .collect();
    let budget_cmap = json!(character_map(&budget_refs));
    let (benc, bmap) = with_map(&budget_cmap);
    let mut bdef = definition();
    bdef["normalizer"]["precompiled_charsmap"] = budget_cmap;
    bdef["model"]["vocab"]
        .as_array_mut()
        .expect("vocab array")
        .push(json!(["END", -2.0]));
    let blib = library(&bdef);
    assert!(
        !benc.admitted.cjk_ideographs_unchanged,
        "exhausting the 2,048-unit range budget must decline CJK zero-copy admission"
    );
    let bsample = "a\u{9fff}b";
    assert_eq!(benc.normalized(&bmap, bsample, &mut out), "aENDb");
    assert_eq!(
        benc.normalized(&bmap, bsample, &mut out),
        bmap.normalize_string(bsample)
    );
    let bwrapped = HuggingFaceTokenizer::from_tokenizer(blib.clone());
    let got_enc = bwrapped.encode(bsample, false).expect("budget");
    assert_eq!(
        got_enc.token_ids(),
        blib.encode(bsample, false).expect("lib").get_ids()
    );
    assert_ne!(
        got_enc.token_ids(),
        bwrapped
            .encode("a\u{9ffe}b", false)
            .expect("unrewritten")
            .token_ids(),
        "rewritten U+9FFF -> END must produce distinct token ids from unrewritten <unk>"
    );

    // 3d. Absent lead bytes cost two unit loads each (root + lead byte): 12
    //     unit loads across 0xE4..=0xE9 on an ASCII-only map.
    let ascii_cmap = json!(character_map(&[("A", "a")]));
    let (_, ascii_pre) = with_map(&ascii_cmap);
    let amap = super::Charsmap::from_precompiled(&ascii_pre).expect("ascii map");
    let mut rbudget = 2_048usize;
    super::CHARS_TRIE_STEPS.with(|steps| steps.set(0));
    assert!(amap
        .three_byte_range_unchanged(0xE4, 0xB8..=0xBF, &mut rbudget)
        .expect("0xE4"));
    for b0 in 0xE5u8..=0xE9 {
        assert!(amap
            .three_byte_range_unchanged(b0, 0x80..=0xBF, &mut rbudget)
            .expect("0xE5..=0xE9"));
    }
    assert_eq!(
        super::CHARS_TRIE_STEPS.with(Cell::get),
        12,
        "six absent CJK lead bytes must perform 12 unit loads (root + lead each)"
    );

    // 4. Corrupt entries inside the kana and CJK ideograph ranges (mid-UTF-8
    //    offset, past-blob offset, and OOB trie leaf) decline cleanly via
    //    `UnigramLoadError::Declined`, the rule for every non-ASCII candidate:
    //    the tokenizer still loads and encodes unrelated ASCII.
    for (label, bad_map) in [
        (
            "mid_utf8_cjk",
            malformed_character_map("\u{4e2d}", "\u{4e2d}", 1),
        ),
        (
            "past_blob_cjk",
            malformed_character_map("\u{4e2d}", "x", 99),
        ),
        (
            "mid_utf8_kana",
            malformed_character_map("\u{304b}", "\u{4e2d}", 1),
        ),
    ] {
        let mut corrupt_def = definition();
        corrupt_def["normalizer"]["precompiled_charsmap"] = bad_map;
        let corrupt_lib = library(&corrupt_def);
        assert!(
            matches!(
                UnigramEncoder::from_tokenizer(&*corrupt_lib),
                Err(super::UnigramLoadError::Declined(_))
            ),
            "{label}: corrupt non-ASCII entry must decline to fallback"
        );
        let fallback = HuggingFaceTokenizer::from_tokenizer(corrupt_lib.clone());
        assert_eq!(
            fallback.encode("a b", false).expect("fallback").token_ids(),
            corrupt_lib.encode("a b", false).expect("lib").get_ids(),
            "{label}: fallback must encode unrelated ASCII"
        );
    }

    // OOB trie leaf reachable only on CJK lead byte `0xE4` (ASCII 0x00..=0x7F
    // stays valid): must decline via `Declined`, not fail load.
    let mut oob_units = vec![0u32; 512];
    oob_units[0] = 256u32 << 10;
    let p_e4 = 256usize ^ 0xE4;
    let bad_off = (p_e4 ^ 900) as u32; // base1 = 900 >= 512 (OOB leaf)
    oob_units[p_e4] = (bad_off << 10) | (1u32 << 8) | 0xE4;
    let mut oob_raw = Vec::with_capacity(4 + oob_units.len() * 4 + 2);
    oob_raw.extend_from_slice(&((oob_units.len() * 4) as u32).to_le_bytes());
    for u in oob_units {
        oob_raw.extend_from_slice(&u.to_le_bytes());
    }
    oob_raw.extend_from_slice(b"a\0");
    let mut oob_def = definition();
    oob_def["normalizer"]["precompiled_charsmap"] = json!(STANDARD.encode(oob_raw));
    let oob_lib = library(&oob_def);
    assert!(
        matches!(
            UnigramEncoder::from_tokenizer(&*oob_lib),
            Err(super::UnigramLoadError::Declined(_))
        ),
        "OOB CJK leaf must decline to fallback"
    );

    // 5. Hostile 1 MiB replacement on `U+4E2D` (`"\u{4e2d}x..."`): `three_byte_range_unchanged`
    //    must reject through `norm_byte` in at most 4 bytes, never scanning 1 MiB.
    let mut big_rep = String::with_capacity((1 << 20) + 4);
    big_rep.push('\u{4e2d}');
    for _ in 0..(1 << 20) {
        big_rep.push('x');
    }
    let big_cmap = json!(character_map(&[("\u{4e2d}", &big_rep)]));
    let mut big_def = definition();
    big_def["normalizer"]["precompiled_charsmap"] = big_cmap;
    let big_lib = library(&big_def);
    super::CHARS_NORM_BYTES.with(|bytes| bytes.set(0));
    let big_enc = UnigramEncoder::from_tokenizer(&*big_lib)
        .expect("loads without scanning 1 MiB CJK replacement");
    let big_bytes = super::CHARS_NORM_BYTES.with(Cell::get);
    assert!(
        !big_enc.admitted.cjk_ideographs_unchanged,
        "rewritten U+4E2D must clear cjk_ideographs_unchanged"
    );
    assert!(
        big_bytes <= 4,
        "three_byte_range_unchanged must read <= 4 bytes on prefix-matching 1 MiB replacement, got {big_bytes}"
    );
}
