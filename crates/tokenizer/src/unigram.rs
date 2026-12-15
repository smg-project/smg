//! The crate's direct encoder for Unigram tokenizers of the common shape.
//!
//! `tokenizers` runs such a tokenizer in passes over owned strings with an
//! alignment per byte (the precompiled character map, the whitespace split,
//! the word marker), and its model walks a trie of hash maps that hands
//! back an owned string for every piece it finds. This encoder does the
//! same steps on plain strings and finds the best path of each word in one
//! pass over its bytes: it asks the model's own map for every text that may
//! be a piece, and keeps the library's rule for paths of equal score and
//! for characters no piece covers. The character map is applied by the
//! library's own string function, to the stretches of a text it can change,
//! and asked directly for a character that is a cluster of its own.
//!
//! It takes a `Precompiled` normalizer alone, a `WhitespaceSplit` followed
//! by a `Metaspace` that marks every word and splits at the marker, a
//! `Unigram` model with an unknown piece, without sampling and without the
//! byte fallback, a template post-processor or none, and added tokens cut
//! from the raw text as they stand; it declines every other with a reason.

use tokenizers::{
    models::{unigram::Unigram, ModelWrapper},
    normalizers::{NormalizerWrapper, Precompiled},
    pre_tokenizers::{metaspace::PrependScheme, PreTokenizerWrapper},
    tokenizer::Model,
};

use crate::{
    encode_path::Declined,
    native::{Added, AddedTokens},
    word_cache::{ModelView, TokenizerOf},
    wordpiece::WordPieceEncoder,
};

/// No piece, no path.
const NONE: u32 = u32::MAX;
/// What the library takes from the lowest score for a character no piece
/// covers.
const UNKNOWN_PENALTY: f64 = 10.0;

/// The best path that ends at one byte of a word: its score, where its
/// last piece starts ([`NONE`]: no path ends here) and that piece's id.
#[derive(Clone, Copy)]
struct Best {
    score: f64,
    start: u32,
    id: u32,
}

/// CJK Symbols and Punctuation, up to the tone marks U+302A to U+302F
/// (class Extend).
const CJK_PUNCTUATION_FIRST: u32 = 0x3000;
const CJK_PUNCTUATION_LAST: u32 = 0x3029;

/// CJK Symbols and Punctuation after the tone marks, without the wavy dash
/// U+3030 (pictographic).
const CJK_PUNCTUATION_MIDDLE_FIRST: u32 = 0x3031;
const CJK_PUNCTUATION_MIDDLE_LAST: u32 = 0x303C;

/// CJK Symbols and Punctuation after the part alternation mark U+303D
/// (pictographic), to the end of the block.
const CJK_PUNCTUATION_END_FIRST: u32 = 0x303E;
const CJK_PUNCTUATION_END_LAST: u32 = 0x303F;

/// Hiragana, its assigned letters, up to the voicing marks U+3099 and
/// U+309A (class Extend).
const HIRAGANA_FIRST: u32 = 0x3041;
const HIRAGANA_LAST: u32 = 0x3096;

/// Hiragana after the voicing marks, and Katakana.
const KANA_FIRST: u32 = 0x309B;
const KANA_LAST: u32 = 0x30FF;

/// Katakana Phonetic Extensions.
const KATAKANA_EXTENSIONS_FIRST: u32 = 0x31F0;
const KATAKANA_EXTENSIONS_LAST: u32 = 0x31FF;

/// CJK Unified Ideographs Extension A.
const IDEOGRAPHS_EXTENSION_A_FIRST: u32 = 0x3400;
const IDEOGRAPHS_EXTENSION_A_LAST: u32 = 0x4DBF;

/// CJK Unified Ideographs.
const IDEOGRAPHS_FIRST: u32 = 0x4E00;
const IDEOGRAPHS_LAST: u32 = 0x9FFF;

/// CJK Compatibility Ideographs.
const COMPATIBILITY_IDEOGRAPHS_FIRST: u32 = 0xF900;
const COMPATIBILITY_IDEOGRAPHS_LAST: u32 = 0xFAFF;

/// Halfwidth and Fullwidth Forms, the fullwidth ones: up to the halfwidth
/// forms from U+FF61, whose kana voicing marks are of class Extend.
const FULLWIDTH_FORMS_FIRST: u32 = 0xFF01;
const FULLWIDTH_FORMS_LAST: u32 = 0xFF60;

/// Which texts may be pieces. A text is asked of the model only where some
/// piece has its first byte and its length and, for a text of more than one
/// character, its first byte, its last two bytes and its length. The second
/// test is a set of bits of a fixed size, one by a hash of those four for
/// every piece of two bytes or more: a text it turns away is no piece, and
/// one it lets through may still be none. A vocabulary with many more pieces
/// than the set has bits sets most of them, and then most texts are let
/// through and asked of the model: more asks, the same ids.
struct Candidates {
    /// Bit `len - 1` of `short[b]`: a piece of `len` bytes, up to
    /// [`SHORT_PIECE`], starts with byte `b`. Bit [`SHORT_PIECE`]: a longer
    /// one does.
    short: [u32; 256],
    /// The first byte and the length of each piece longer than
    /// [`SHORT_PIECE`] bytes, sorted, each pair once.
    long: Vec<(u8, u32)>,
    /// The bit of each piece of two bytes or more (see [`Candidates::end_bit`]).
    ends: Box<[u64; END_WORDS]>,
}

/// The longest piece whose length is a bit of its first byte's mask.
const SHORT_PIECE: usize = 31;
/// The bits of the set of [`Candidates`]: a power of two, so that a bit is
/// the top bits of one product ([`Candidates::end_bit`]), and 4 KB, so that
/// the set stays in the first-level cache beside the masks of `short`. A
/// vocabulary of `n` pieces sets at most `n` bits; the more bits are set,
/// the fewer texts are turned away.
const END_BITS: usize = 1 << 15;
/// The words of the set of bits of [`Candidates`].
const END_WORDS: usize = END_BITS / 64;
/// The odd multiplier of [`Candidates::end_bit`], a prime near 2^32 over the
/// golden ratio. Two keys one bit apart never share a bit: their products
/// differ by the multiplier shifted left, at least 2^17 either way, since no
/// 15 bits in a row of it are equal.
const END_KEY_MULTIPLIER: u32 = 0x9E37_79B1;

impl Candidates {
    /// The candidates of `pieces`, from one pass over them and with no sort
    /// of the vocabulary.
    fn of<'a>(pieces: impl Iterator<Item = &'a str>) -> Self {
        let mut short = [0u32; 256];
        let mut long = Vec::new();
        let mut ends = Box::new([0u64; END_WORDS]);
        for piece in pieces {
            let bytes = piece.as_bytes();
            let Some(&first) = bytes.first() else {
                continue;
            };
            match bytes.len() {
                len @ ..=SHORT_PIECE => short[usize::from(first)] |= 1 << (len - 1),
                len => {
                    short[usize::from(first)] |= 1 << SHORT_PIECE;
                    long.push((first, len as u32));
                }
            }
            if let Some(&end) = bytes.last_chunk::<2>() {
                let bit = Self::end_bit(first, end, bytes.len());
                ends[bit / 64] |= 1 << (bit % 64);
            }
        }
        long.sort_unstable();
        long.dedup();
        // One pair a long piece was pushed; only the distinct ones stay.
        long.shrink_to_fit();
        Self { short, long, ends }
    }

    /// The bit of a text of `len` bytes, two or more, that starts with
    /// `first` and ends with the two bytes `end`. The key holds the length's
    /// low eight bits, so lengths that differ by a multiple of 256 share a
    /// bit. The load sets, and the encode tests, the bit this one function
    /// gives, so a piece always finds its own bit set.
    fn end_bit(first: u8, end: [u8; 2], len: usize) -> usize {
        let key = u32::from(first) | u32::from(u16::from_le_bytes(end)) << 8 | (len as u32) << 24;
        // The product's top bits: together they depend on every bit of the
        // key, which its low bits do not.
        (key.wrapping_mul(END_KEY_MULTIPLIER) >> (u32::BITS - END_BITS.trailing_zeros())) as usize
    }

    /// Whether `text`, starting with `first`, may be a piece by its last two
    /// bytes: `false` when no piece of its length starts and ends as it
    /// does. A text of one byte is not tested.
    fn may_end(&self, first: u8, text: &[u8]) -> bool {
        debug_assert_eq!(
            text.first(),
            Some(&first),
            "the bit of a text is keyed by its own first byte"
        );
        let Some(&end) = text.last_chunk::<2>() else {
            return true;
        };
        let bit = Self::end_bit(first, end, text.len());
        self.ends[bit / 64] >> (bit % 64) & 1 != 0
    }

    /// Whether `text` may be a piece: `false` when no piece has its first
    /// byte and its length, or none of its length starts and ends as it does.
    fn may_be(&self, text: &[u8]) -> bool {
        let Some(&first) = text.first() else {
            return false;
        };
        let known = match text.len() {
            len @ ..=SHORT_PIECE => self.short[usize::from(first)] >> (len - 1) & 1 != 0,
            len => {
                u32::try_from(len).is_ok_and(|len| self.long.binary_search(&(first, len)).is_ok())
            }
        };
        known && self.may_end(first, text)
    }

    /// The pieces longer than [`SHORT_PIECE`] bytes that start with
    /// `first`, by ascending length.
    fn long(&self, first: u8) -> &[(u8, u32)] {
        let from = self.long.partition_point(|&(byte, _)| byte < first);
        let to = self.long.partition_point(|&(byte, _)| byte <= first);
        &self.long[from..to]
    }
}

/// The direct encoder of one Unigram tokenizer.
pub(crate) struct UnigramEncoder {
    /// The word marker of the `Metaspace` pre-tokenizer.
    marker: char,
    /// The matcher over the added tokens, none when the tokenizer has none.
    added: Option<AddedTokens>,
    /// The ids the post-processor puts before and after one sequence.
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    /// The score of each piece, by id.
    score: Vec<f64>,
    /// Which texts may be pieces, by their first and last bytes and length.
    candidates: Candidates,
    /// The id and the score of a character no piece covers.
    unknown: u32,
    unknown_score: f64,
    /// Which bytes of ASCII the character map leaves as they are.
    kept: [bool; 128],
}

impl UnigramEncoder {
    /// The encoder of `tokenizer`, or why it is not one this path
    /// reproduces.
    pub(crate) fn from_tokenizer<M: Model + ModelView>(
        tokenizer: &TokenizerOf<M>,
    ) -> Result<Self, Declined> {
        let ModelWrapper::Unigram(model) = tokenizer.get_model().wrapper() else {
            return Err(Declined::from("the model is not Unigram"));
        };
        if tokenizer.get_truncation().is_some() {
            return Err(Declined::from("truncation is configured"));
        }
        if tokenizer.get_padding().is_some() {
            return Err(Declined::from("padding is configured"));
        }
        let Some(NormalizerWrapper::Precompiled(normalizer)) = tokenizer.get_normalizer() else {
            return Err(Declined::from(
                "the normalizer is not a precompiled character map alone",
            ));
        };
        if model.byte_fallback() {
            return Err(Declined::from("the model falls back to bytes"));
        }
        if model.alpha.is_some_and(|alpha| alpha != 0.0) {
            return Err(Declined::from("the model samples its paths"));
        }
        let marker = Self::marker(tokenizer)?;
        let (prefix, suffix) = WordPieceEncoder::frame(tokenizer)?;
        let added = Self::added_tokens(tokenizer)?;
        // One pass over the pieces: the score of each, and what it adds to
        // the candidates.
        let mut score = Vec::with_capacity(model.get_vocab_size());
        let candidates = Candidates::of(model.iter().map(|(piece, piece_score)| {
            score.push(*piece_score);
            piece.as_str()
        }));
        Ok(Self {
            marker,
            added,
            prefix,
            suffix,
            unknown: Self::unknown(model)?,
            unknown_score: model.min_score - UNKNOWN_PENALTY,
            score,
            candidates,
            kept: Self::kept(normalizer),
        })
    }

    /// The matcher over the added tokens, none when the tokenizer has none.
    /// A token the library does not cut from the raw text as it stands (one
    /// it matches after normalization, at word edges only, or with the
    /// whitespace beside it) declines, and so do tokens no matcher can be
    /// built over. The encoder holds the matcher: an encode asks its caller
    /// for none.
    fn added_tokens<M: Model>(tokenizer: &TokenizerOf<M>) -> Result<Option<AddedTokens>, Declined> {
        let vocabulary = tokenizer.get_added_vocabulary();
        if vocabulary.get_encode_special_tokens() {
            return Err(Declined::from("encode_special_tokens is set"));
        }
        for token in vocabulary.get_added_tokens_decoder().values() {
            if token.single_word
                || token.lstrip
                || token.rstrip
                || token.normalized
                || token.content.is_empty()
            {
                return Err(Declined::from(format!(
                    "added token {:?} is not cut from the raw text as it stands",
                    token.content
                )));
            }
        }
        let tokens: Vec<Added> = vocabulary
            .get_vocab()
            .iter()
            .map(|(content, &id)| Added::plain(content.clone(), id))
            .collect();
        AddedTokens::build(&tokens)
    }

    /// Which bytes of ASCII the character map leaves as they are: the map
    /// is asked for each. A carriage return is never one: with a line feed
    /// after it, it is one cluster.
    fn kept(map: &Precompiled) -> [bool; 128] {
        let mut kept = [false; 128];
        for (byte, kept) in (0u8..).zip(kept.iter_mut()) {
            let c = char::from(byte);
            let mut buffer = [0; 4];
            let text: &str = c.encode_utf8(&mut buffer);
            *kept = c != '\r' && map.transform(text).is_none_or(|to| to == text);
        }
        kept
    }

    /// Whether the map leaves `byte` as it is, so that it is copied as it
    /// is: a byte of ASCII of [`Self::kept`].
    fn keeps(&self, byte: u8) -> bool {
        byte < 0x80 && self.kept[usize::from(byte)]
    }

    /// `text` as the character map leaves it. The map works one cluster at
    /// a time, and between two bytes of ASCII there is always a cluster
    /// boundary (a carriage return before a line feed apart). So a run of
    /// bytes the map keeps is copied as it is, and the rest is mapped by
    /// [`Self::stretch`]; a kept byte beside a character beyond ASCII goes
    /// with that character, for the two may be one cluster.
    fn normalized<'a>(&self, map: &Precompiled, text: &'a str, out: &'a mut String) -> &'a str {
        if text.bytes().all(|byte| self.keeps(byte)) {
            return text;
        }
        self.mapped(map, text, out)
    }

    /// `text`, which holds a byte the map may change, as the map leaves it:
    /// each run of bytes the map keeps copied, and [`Self::stretch`]
    /// writing the rest. `#[inline(never)]`: a text the map keeps whole
    /// pays its check in [`Self::normalized`] and nothing of this function.
    #[inline(never)]
    fn mapped<'a>(&self, map: &Precompiled, text: &'a str, out: &'a mut String) -> &'a str {
        let bytes = text.as_bytes();
        out.clear();
        let mut done = 0;
        let mut at = 0;
        while at < bytes.len() {
            if !self.keeps(bytes[at]) {
                at += 1;
                continue;
            }
            let mut start = at;
            while at < bytes.len() && self.keeps(bytes[at]) {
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
                    Self::stretch(map, &text[done..start], out);
                }
                out.push_str(&text[start..end]);
                done = end;
            }
        }
        if done < bytes.len() {
            Self::stretch(map, &text[done..], out);
        }
        out
    }

    /// `stretch` as the character map leaves it, written to `out`. The
    /// stretch starts at the start of a text or at a byte of ASCII, and
    /// ends so too. The library maps a stretch one grapheme cluster at a
    /// time. The map is asked for each character of the prefix
    /// [`Self::taken`] gives, as the library asks it for a cluster of one
    /// character, and the rest of the stretch goes to the library whole, in
    /// one call; a stretch with no such prefix goes to the library whole.
    fn stretch(map: &Precompiled, stretch: &str, out: &mut String) {
        let bytes = stretch.as_bytes();
        let taken = Self::taken(bytes);
        if taken == 0 {
            out.push_str(&map.normalize_string(stretch));
            return;
        }
        let mut at = 0;
        while at < taken {
            let end = if bytes[at] < 0x80 { at + 1 } else { at + 3 };
            let character = &stretch[at..end];
            out.push_str(map.transform(character).unwrap_or(character));
            at = end;
        }
        if taken < bytes.len() {
            out.push_str(&map.normalize_string(&stretch[taken..]));
        }
    }

    /// How many bytes from the start of `bytes`, a stretch, are taken one
    /// character at a time. A byte of ASCII other than a carriage return,
    /// or a character of three bytes for which [`Self::unit`] holds, is
    /// taken where the character after it is one for which [`Self::unit`]
    /// holds or the stretch ends; a line feed is taken whatever follows it,
    /// for the segmenter cuts after every line feed. The walk stops at the
    /// first character it does not take and does not go on past it. Each
    /// character taken has the stretch's start or a character taken before
    /// it on its left, and neither is a carriage return: a stretch never
    /// starts right after one, for [`Self::kept`] holds no carriage return
    /// and so a run copied as it is never ends with one. So, under the
    /// property [`Self::unit`] states and the test
    /// `every_character_of_the_ranges_is_cut_from_its_neighbors` checks,
    /// each character taken is a cluster of its own, and the end of the
    /// prefix is a place no cluster spans.
    fn taken(bytes: &[u8]) -> usize {
        let mut at = 0;
        while at < bytes.len() {
            let byte = bytes[at];
            let end = if byte < 0x80 {
                if byte == b'\r' {
                    break;
                }
                at + 1
            } else if Self::unit(bytes, at) {
                at + 3
            } else {
                break;
            };
            if end < bytes.len() && !Self::unit(bytes, end) && byte != b'\n' {
                break;
            }
            at = end;
        }
        at
    }

    /// Whether the character that starts at `at` of `bytes`, valid UTF-8,
    /// is a byte of ASCII or a character of the ranges from
    /// [`CJK_PUNCTUATION_FIRST`] to [`FULLWIDTH_FORMS_LAST`], each a part of
    /// the Unicode block its constant names: two such characters side by
    /// side are two clusters, a carriage return before a line feed apart.
    /// Characters of two and four bytes are not, planes 2 and 3 among them.
    /// The encoder relies on one property of the characters of the ranges:
    /// the library's grapheme segmenter cuts each of them from a byte of
    /// ASCII on either side and from a character of the ranges on either
    /// side, so one with such neighbors, or a stretch's edge, is a cluster
    /// of its own. Under the segmentation rules of Unicode that holds for
    /// the class Other, which every one of them has in the data of
    /// `unicode-segmentation` 1.13 (Unicode 17). The crate does not depend
    /// on `unicode-segmentation` and cannot read the version the library is
    /// built with: the test
    /// `every_character_of_the_ranges_is_cut_from_its_neighbors` holds every
    /// code point of the ranges to the property in every build. Hangul is
    /// not taken: its syllables join the jamo after them, and the ranges
    /// hold characters of the class Other only.
    fn unit(bytes: &[u8], at: usize) -> bool {
        let first = bytes[at];
        match first {
            ..0x80 => true,
            0xE3..=0xE9 | 0xEF => {
                let code = u32::from(first & 0x0F) << 12
                    | u32::from(bytes[at + 1] & 0x3F) << 6
                    | u32::from(bytes[at + 2] & 0x3F);
                Self::alone(code)
            }
            _ => false,
        }
    }

    /// Whether `code`, a code point of three bytes in UTF-8, is of the
    /// ranges [`Self::unit`] takes alone. The ideographs are asked first.
    fn alone(code: u32) -> bool {
        matches!(code, IDEOGRAPHS_FIRST..=IDEOGRAPHS_LAST)
            || matches!(
                code,
                IDEOGRAPHS_EXTENSION_A_FIRST..=IDEOGRAPHS_EXTENSION_A_LAST
                    | CJK_PUNCTUATION_FIRST..=CJK_PUNCTUATION_LAST
                    | CJK_PUNCTUATION_MIDDLE_FIRST..=CJK_PUNCTUATION_MIDDLE_LAST
                    | CJK_PUNCTUATION_END_FIRST..=CJK_PUNCTUATION_END_LAST
                    | HIRAGANA_FIRST..=HIRAGANA_LAST
                    | KANA_FIRST..=KANA_LAST
                    | KATAKANA_EXTENSIONS_FIRST..=KATAKANA_EXTENSIONS_LAST
                    | COMPATIBILITY_IDEOGRAPHS_FIRST..=COMPATIBILITY_IDEOGRAPHS_LAST
                    | FULLWIDTH_FORMS_FIRST..=FULLWIDTH_FORMS_LAST
            )
    }

    /// The id the model gives a character no piece covers: the model is
    /// asked for a character that is not a piece.
    fn unknown(model: &Unigram) -> Result<u32, Declined> {
        const PROBE: &str = "\u{10FFFE}";
        if model.token_to_id(PROBE).is_none() {
            if let Ok([token]) = model.tokenize(PROBE).as_deref() {
                return Ok(token.id);
            }
        }
        Err(Declined::from("the model names no unknown piece"))
    }

    /// The word marker, when the pre-tokenizer is a whitespace split and
    /// then a `Metaspace` that marks every word and splits at the marker.
    fn marker<M: Model>(tokenizer: &TokenizerOf<M>) -> Result<char, Declined> {
        let declined = || {
            Declined::from("the pre-tokenizer is not a whitespace split and then a Metaspace that marks every word")
        };
        let Some(PreTokenizerWrapper::Sequence(steps)) = tokenizer.get_pre_tokenizer() else {
            return Err(declined());
        };
        let [PreTokenizerWrapper::WhitespaceSplit(_), PreTokenizerWrapper::Metaspace(metaspace)] =
            steps.as_ref()
        else {
            return Err(declined());
        };
        if !matches!(metaspace.get_prepend_scheme(), PrependScheme::Always)
            || !metaspace.get_split()
        {
            return Err(declined());
        }
        Ok(metaspace.get_replacement())
    }

    /// The ids of `text`, framed by the post-processor's tokens on request.
    /// The character map and the pieces are read from `tokenizer`, the one
    /// this encoder was made from: the kind of its normalizer and of its
    /// model is checked, not the map or the pieces. `None` when a kind is
    /// another: the caller then encodes in `tokenizers`.
    pub(crate) fn encode<M: Model + ModelView>(
        &self,
        tokenizer: &TokenizerOf<M>,
        text: &str,
        add_special_tokens: bool,
    ) -> Option<Vec<u32>> {
        let Some(NormalizerWrapper::Precompiled(normalizer)) = tokenizer.get_normalizer() else {
            return None;
        };
        let ModelWrapper::Unigram(model) = tokenizer.get_model().wrapper() else {
            return None;
        };
        let mut ids =
            Vec::with_capacity(self.prefix.len() + text.len() / 3 + self.suffix.len() + 4);
        if add_special_tokens {
            ids.extend_from_slice(&self.prefix);
        }
        let mut piece = String::new();
        let mut best = Vec::new();
        let mut mapped = String::new();
        let mut span = |text: &str, ids: &mut Vec<u32>| {
            let normalized = self.normalized(normalizer, text, &mut mapped);
            self.words(model, normalized, &mut piece, &mut best, ids);
        };
        let mut from = 0;
        if let Some(added) = &self.added {
            for (range, id) in added.tokens(text) {
                span(&text[from..range.start], &mut ids);
                ids.push(id);
                from = range.end;
            }
        }
        span(&text[from..], &mut ids);
        if add_special_tokens {
            ids.extend_from_slice(&self.suffix);
        }
        Some(ids)
    }

    /// The pre-tokenizer and the model on a normalized span: a word ends at
    /// whitespace; the marker goes before a word that does not start with
    /// it; a piece starts at every marker; each piece gets its best path.
    fn words(
        &self,
        model: &Unigram,
        normalized: &str,
        piece: &mut String,
        best: &mut Vec<Best>,
        ids: &mut Vec<u32>,
    ) {
        for word in normalized.split(char::is_whitespace) {
            let mut rest = word;
            let mut marked = word.starts_with(self.marker);
            while !rest.is_empty() {
                piece.clear();
                piece.push(self.marker);
                if marked {
                    rest = &rest[self.marker.len_utf8()..];
                }
                marked = true;
                let end = rest.find(self.marker).unwrap_or(rest.len());
                piece.push_str(&rest[..end]);
                rest = &rest[end..];
                self.best_path(|text| model.token_to_id(text), piece, best, ids);
            }
        }
    }

    /// The ids of the best path over `word`, as the library's model finds
    /// it: from every character on, each piece that starts there offers the
    /// byte after it a path, and a byte keeps the first path of the highest
    /// score; a character that no piece of its own length covers is offered
    /// as unknown. Unknown pieces in a row are one piece: the piece of that
    /// text when there is one, the unknown piece otherwise. `piece_id` is
    /// the model's map: the id of the piece a text is, when it is one.
    fn best_path(
        &self,
        piece_id: impl Fn(&str) -> Option<u32>,
        word: &str,
        best: &mut Vec<Best>,
        ids: &mut Vec<u32>,
    ) {
        let bytes = word.as_bytes();
        best.clear();
        best.resize(
            bytes.len() + 1,
            Best {
                score: 0.0,
                start: NONE,
                id: NONE,
            },
        );
        let mut start = 0;
        while start < bytes.len() {
            let so_far = best[start].score;
            let char_len = match bytes[start] {
                0x00..=0x7F => 1,
                0x80..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xFF => 4,
            };
            let mut offer = |end: usize, id: u32, score: f64| {
                let target = &mut best[end];
                if target.start == NONE || score > target.score {
                    *target = Best {
                        score,
                        start: start as u32,
                        id,
                    };
                }
            };
            let mut covered = false;
            // Every piece that starts here: the model's own map is asked
            // for each text that is as long as some piece with this first
            // byte, ends within the word and between two characters, and
            // starts and ends as some piece of its length does. So one long
            // piece is one more text to ask where its first byte stands, not
            // a longer scan at every character.
            let first = bytes[start];
            // Bit `len - 1` for each short length, ascending, and bit
            // `SHORT_PIECE` for the long ones after them.
            let lengths = self.candidates.short[usize::from(first)];
            if lengths == 0 {
                // No piece starts with this byte.
                offer(start + char_len, self.unknown, self.unknown_score + so_far);
                start += char_len;
                continue;
            }
            let tail = &word[start..];
            // A refusal is never wrong: every piece set, at load, the bit that
            // `Candidates::end_bit` gives it, and the same function gives the
            // bit tested here, so a text the candidates turn away is no piece
            // and the model would answer `None`. A text they let through in
            // error is asked of the model, which answers `None`: it costs a
            // lookup, never an id. So the paths, and the ids, are the ones
            // every text asked would give. A text of one character is asked
            // as it is: whether it is a piece decides the unknown one.
            macro_rules! ask {
                ($len:expr) => {{
                    let len = $len;
                    if let Some(text) = tail.get(..len) {
                        if len == char_len || self.candidates.may_end(first, text.as_bytes()) {
                            if let Some(id) = piece_id(text) {
                                offer(start + len, id, self.score[id as usize] + so_far);
                                covered |= len == char_len;
                            }
                        }
                    }
                }};
            }
            let mut short = lengths & !(1 << SHORT_PIECE);
            while short != 0 {
                let len = short.trailing_zeros() as usize + 1;
                if len > tail.len() {
                    break;
                }
                ask!(len);
                short &= short - 1;
            }
            if lengths >> SHORT_PIECE != 0 && tail.len() > SHORT_PIECE {
                for &(_, len) in self.candidates.long(first) {
                    let len = len as usize;
                    if len > tail.len() {
                        break;
                    }
                    ask!(len);
                }
            }
            if !covered {
                offer(start + char_len, self.unknown, self.unknown_score + so_far);
            }
            start += char_len;
        }
        // The path is read from its end, so the ids come out last first. A
        // run of unknown pieces is asked of the model only where the
        // candidates let its text through: one they turn away is no piece.
        let run_id = |run: &str| {
            if self.candidates.may_be(run.as_bytes()) {
                piece_id(run).unwrap_or(self.unknown)
            } else {
                self.unknown
            }
        };
        let from = ids.len();
        let mut end = bytes.len();
        let mut unknown_end = None;
        while end > 0 {
            let last = best[end];
            if last.id == self.unknown {
                unknown_end.get_or_insert(end);
            } else {
                if let Some(run_end) = unknown_end.take() {
                    ids.push(run_id(&word[end..run_end]));
                }
                ids.push(last.id);
            }
            end = last.start as usize;
        }
        if let Some(run_end) = unknown_end {
            ids.push(run_id(&word[..run_end]));
        }
        ids[from..].reverse();
    }
}

#[cfg(test)]
mod tests;
