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

use base64::{engine::general_purpose::STANDARD, Engine as _};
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

/// Minimum characters counted by the scan (admitted characters beyond ASCII,
/// or unkept ASCII bytes other than a carriage return) seen before a stopping
/// character for [`UnigramEncoder::mapped`] to split a non-empty taken prefix
/// instead of handing the stretch whole to the library.
const SPLIT_UNITS: usize = 1;
// `mapped` reads `bytes[at - 1]` (and `bytes[at - 2]` when that byte is a
// UTF-8 continuation byte) only once a counted character stands before `at`.
const _: () = assert!(SPLIT_UNITS >= 1);

#[cfg(test)]
thread_local! {
    /// Bytes passed to [`UnigramEncoder::map_taken`] on the current thread,
    /// used by tests to verify that [`UnigramEncoder::mapped`] matches
    /// [`UnigramEncoder::taken`], apart from a stretch that opens with a kept
    /// line feed right before a stopping character.
    static TAKEN_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Double-array unit reads executed by [`Charsmap::unit`] on the current
    /// thread, used by tests to bound load-time trie work on hostile cyclic
    /// maps without depending on wall-clock timing.
    static CHARS_TRIE_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Replacement bytes read through [`Charsmap::norm_byte`] (and scanned by
    /// [`Charsmap::transform`]) on the current thread, used by tests to bound
    /// load-time equality checks on hostile shared long replacements without
    /// depending on wall-clock timing.
    static CHARS_NORM_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Second UTF-8 byte of a three-byte scalar value (`U+0800..=U+FFFF`).
const fn utf8_b1(code: u32) -> u8 {
    0x80 | ((code >> 6) & 0x3F) as u8
}

/// Third UTF-8 byte of a three-byte scalar value (`U+0800..=U+FFFF`).
const fn utf8_b2(code: u32) -> u8 {
    0x80 | (code & 0x3F) as u8
}

/// First scalar value covered by [`Admitted::two_byte`]: two-byte UTF-8 lead `0xC2`.
const TWO_BYTE_FIRST: u32 = 0x0080;
/// Last scalar value covered by [`Admitted::two_byte`]: end of the Arabic block
/// (`U+06FF`, UTF-8 lead `0xDB`).
const TWO_BYTE_LAST: u32 = 0x06FF;
/// First UTF-8 lead byte covered by [`Admitted::two_byte`].
const TWO_BYTE_FIRST_LEAD: u8 = 0xC2;
/// Last UTF-8 lead byte covered by [`Admitted::two_byte`].
const TWO_BYTE_LAST_LEAD: u8 = 0xDB;
/// 64-bit words of [`Admitted::two_byte`], one per UTF-8 lead byte `0xC2..=0xDB`.
const TWO_BYTE_WORDS: usize = (TWO_BYTE_LAST - TWO_BYTE_FIRST + 1) as usize / 64;

/// First scalar value covered by [`Admitted::punct`]: start of General Punctuation
/// (`U+2000`, UTF-8 `0xE2 0x80 0x80`).
const PUNCT_FIRST: u32 = 0x2000;

/// Two-byte BMP ranges (Latin-1, Latin Extended-A/B, IPA, Spacing Modifiers,
/// Greek and Coptic, Cyrillic and Supplement, Armenian, Hebrew letters, and
/// Arabic letters, punctuation and digits) whose every code point has Unicode
/// grapheme-break class Other and is not `Extended_Pictographic`. Excluded:
/// C1 controls (`U+0080..=U+009F`), `U+00A0` (no-break space), `U+00A9`/`U+00AE`
/// (pictographic), `U+00AD` (soft hyphen, Control), Combining Diacritical Marks
/// (`U+0300..=U+036F`), Cyrillic combining marks (`U+0483..=U+0489`), Hebrew
/// points (`U+0590..=U+05C7`), and Arabic Prepend/Control/Extend code points
/// (`U+0600..=U+0605`, `U+0610..=U+061A`, `U+061C`, `U+064B..=U+065F`,
/// `U+0670`, `U+06D6..=U+06ED`). Each code point is admitted for a loaded model
/// only when its own character map leaves that code point unchanged.
const TWO_BYTE_CANDIDATES: &[std::ops::RangeInclusive<u32>] = &[
    0x00A1..=0x00A8,
    0x00AA..=0x00AC,
    0x00AF..=0x02FF,
    0x0370..=0x0482,
    0x048A..=0x058F,
    0x05C8..=0x05FF,
    0x0606..=0x060F,
    0x061B..=0x061B,
    0x061D..=0x064A,
    0x0660..=0x066F,
    0x0671..=0x06D5,
    0x06EE..=0x06FF,
];

/// General Punctuation ranges whose every code point has Unicode grapheme-break
/// class Other and is not `Extended_Pictographic`. Excluded: folded spaces
/// (`U+2000..=U+200A`), `U+200B..=U+200F` (ZWSP/ZWNJ/ZWJ/LRM/RLM),
/// `U+2028..=U+202E` (Control), `U+203C`/`U+2049` (pictographic), and
/// `U+2060..=U+206F` (Control). Each code point is admitted for a loaded model
/// only when its own character map leaves that code point unchanged.
const PUNCT_CANDIDATES: &[std::ops::RangeInclusive<u32>] = &[
    0x2010..=0x2027,
    0x202F..=0x203B,
    0x203D..=0x2048,
    0x204A..=0x205F,
];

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

/// First scalar value covered by [`Admitted::cjk_3000`]: `U+3000`
/// (UTF-8 `0xE3 0x80 0x80`).
const CJK_3000_FIRST: u32 = 0x3000;

/// CJK punctuation and Kana candidate ranges inside `U+3000..=U+30FF` whose
/// every code point has Unicode grapheme-break class Other and is not
/// `Extended_Pictographic`. Excludes tone marks (`U+302A..=U+302F`), wavy dash
/// (`U+3030`), part alternation mark (`U+303D`), unassigned `U+3040` /
/// `U+3097..=U+3098`, and combining kana voicing marks (`U+3099..=U+309A`).
const CJK_3000_CANDIDATES: &[std::ops::RangeInclusive<u32>] = &[
    CJK_PUNCTUATION_FIRST..=CJK_PUNCTUATION_LAST,
    CJK_PUNCTUATION_MIDDLE_FIRST..=CJK_PUNCTUATION_MIDDLE_LAST,
    CJK_PUNCTUATION_END_FIRST..=CJK_PUNCTUATION_END_LAST,
    HIRAGANA_FIRST..=HIRAGANA_LAST,
    KANA_FIRST..=KANA_LAST,
];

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

/// Why [`UnigramEncoder::from_tokenizer`] did not build a direct encoder.
#[derive(Debug)]
pub(crate) enum UnigramLoadError {
    /// The tokenizer configuration falls outside the direct Unigram subset;
    /// callers fall back to the library pipeline.
    Declined(Declined),
    /// The `precompiled_charsmap` is corrupt on its header or on a lookup read
    /// at load for ASCII (`0x00..=0x7F`, including `\r`, and the sole
    /// multi-character ASCII grapheme `\r\n`). Callers fail at load rather than
    /// falling back and deferring a panic into request handling.
    CorruptCharsmap(String),
}

impl From<Declined> for UnigramLoadError {
    fn from(declined: Declined) -> Self {
        Self::Declined(declined)
    }
}

impl std::fmt::Display for UnigramLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Declined(declined) => std::fmt::Display::fmt(declined, f),
            Self::CorruptCharsmap(reason) => f.write_str(reason),
        }
    }
}

/// Checked view over a `spm_precompiled::Precompiled` binary charsmap
/// (`[trie_size: u32, trie: [u32; trie_size / 4], normalized: utf8]`).
///
/// Every double-array transition and replacement slice boundary is checked
/// before indexing, returning `Err` with a corruption reason instead of
/// panicking inside `spm_precompiled`.
struct Charsmap {
    trie_raw: Vec<u8>,
    trie_len: usize,
    norm: String,
}

impl Charsmap {
    /// Extracts and validates the header and UTF-8 replacement blob of `map`.
    fn from_precompiled(map: &Precompiled) -> Result<Self, String> {
        let value = serde_json::to_value(map)
            .map_err(|_| String::from("the precompiled character map cannot be serialized"))?;
        let encoded = value
            .get("precompiled_charsmap")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| String::from("the precompiled character map has no bytes"))?;
        let mut raw = STANDARD
            .decode(encoded)
            .map_err(|_| String::from("the precompiled character map is not valid base64"))?;
        let header: [u8; 4] = raw
            .get(..4)
            .and_then(|slice| slice.try_into().ok())
            .ok_or_else(|| String::from("the precompiled character map is truncated"))?;
        let trie_size = u32::from_le_bytes(header) as usize;
        let trie_len = trie_size / 4;
        let norm_start = trie_len
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(4))
            .ok_or_else(|| String::from("the precompiled character map header overflows"))?;
        if norm_start > raw.len() {
            return Err(String::from(
                "the precompiled character map trie is truncated",
            ));
        }
        let norm_bytes = raw.split_off(norm_start);
        let norm = String::from_utf8(norm_bytes).map_err(|_| {
            String::from("the precompiled character map replacements are not UTF-8")
        })?;
        Ok(Self {
            trie_raw: raw,
            trie_len,
            norm,
        })
    }

    /// Reads double-array unit `pos`, or `None` when `pos` is out of bounds.
    fn unit(&self, pos: usize) -> Option<usize> {
        #[cfg(test)]
        CHARS_TRIE_STEPS.with(|steps| steps.set(steps.get() + 1));
        if pos >= self.trie_len {
            return None;
        }
        let off = 4 + pos * 4;
        let bytes: [u8; 4] = self.trie_raw.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes) as usize)
    }

    /// Checked equivalent of `Precompiled::transform`'s trie walk and
    /// replacement-offset validation: returns `Ok(None)` when no prefix of
    /// `chunk` matches, `Ok(Some(index))` with a validated UTF-8 boundary
    /// offset in `0..=self.norm.len()`, or `Err` whenever the trie walk indexes
    /// past the array or the matched offset falls past the blob or inside a
    /// multi-byte UTF-8 character.
    fn lookup_offset(&self, chunk: &str) -> Result<Option<usize>, String> {
        let mut node_pos = 0usize;
        let mut unit = self
            .unit(node_pos)
            .ok_or_else(|| String::from("the precompiled character map trie is malformed"))?;
        node_pos ^= (unit >> 10) << ((unit & (1usize << 9)) >> 6);
        let mut first_result: Option<usize> = None;
        for &c in chunk.as_bytes() {
            if c == 0 {
                break;
            }
            node_pos ^= usize::from(c);
            unit = self
                .unit(node_pos)
                .ok_or_else(|| String::from("the precompiled character map trie is malformed"))?;
            if (unit & ((1usize << 31) | 0xFF)) != usize::from(c) {
                break;
            }
            node_pos ^= (unit >> 10) << ((unit & (1usize << 9)) >> 6);
            if (unit >> 8) & 1 == 1 {
                let leaf = self.unit(node_pos).ok_or_else(|| {
                    String::from("the precompiled character map trie leaf is out of bounds")
                })?;
                if first_result.is_none() {
                    first_result = Some(leaf & ((1usize << 31) - 1));
                }
            }
        }
        let Some(index) = first_result else {
            return Ok(None);
        };
        self.validate_offset(index).map(Some)
    }

    /// Validates that byte offset `index` lies within [`Self::norm`] on a UTF-8
    /// character boundary, matching `lookup_offset`'s check.
    fn validate_offset(&self, index: usize) -> Result<usize, String> {
        if index > self.norm.len() || !self.norm.is_char_boundary(index) {
            return Err(String::from(
                "the precompiled character map replacement offset is malformed",
            ));
        }
        Ok(index)
    }

    /// Whether the NUL- or EOF-terminated replacement at validated byte offset
    /// `index` equals `want`, inspecting at most `want.len() + 1` bytes via
    /// [`Self::norm_byte`].
    fn replacement_equals(&self, index: usize, want: &[u8]) -> Result<bool, String> {
        let index = self.validate_offset(index)?;
        if want.contains(&0) {
            return Ok(false);
        }
        // Every byte read goes through the counted `norm_byte`, so the test
        // count is what this comparison reads: up to the first mismatch, or
        // `want` and the byte after it.
        for (offset, &expected) in want.iter().enumerate() {
            if self.norm_byte(index + offset) != Some(expected) {
                return Ok(false);
            }
        }
        Ok(self
            .norm_byte(index + want.len())
            .is_none_or(|byte| byte == 0))
    }

    /// Whether the map leaves `chunk` unchanged (no prefix matches, or the
    /// matched NUL- or EOF-terminated replacement equals `chunk`), inspecting
    /// at most `chunk.len() + 1` bytes of the replacement blob.
    fn leaves_unchanged(&self, chunk: &str) -> Result<bool, String> {
        let Some(index) = self.lookup_offset(chunk)? else {
            return Ok(true);
        };
        self.replacement_equals(index, chunk.as_bytes())
    }

    /// Byte `pos` of the replacement blob, or `None` past its end.
    fn norm_byte(&self, pos: usize) -> Option<u8> {
        #[cfg(test)]
        CHARS_NORM_BYTES.with(|bytes| bytes.set(bytes.get() + 1));
        self.norm.as_bytes().get(pos).copied()
    }

    /// Checked equivalent of `Precompiled::transform` for tests that inspect
    /// the full matched replacement string.
    #[cfg(test)]
    fn transform(&self, chunk: &str) -> Result<Option<&str>, String> {
        let Some(index) = self.lookup_offset(chunk)? else {
            return Ok(None);
        };
        let norm_bytes = self.norm.as_bytes();
        let mut index2 = index;
        while index2 < norm_bytes.len() && norm_bytes[index2] != 0 {
            index2 += 1;
        }
        let inspected = index2 - index + usize::from(index2 < norm_bytes.len());
        CHARS_NORM_BYTES.with(|bytes| bytes.set(bytes.get() + inspected));
        self.norm
            .get(index..index2)
            .map(Some)
            .ok_or_else(|| String::from("the precompiled character map replacement is malformed"))
    }

    /// Whether every three-byte UTF-8 sequence `(b0, b1, b2)` with `b1` in
    /// `b1_range` and `b2` in `0x80..=0xBF` is left unchanged by this map.
    /// Walks the double-array trie through [`Self::unit`] and checks matched
    /// replacements through [`Self::validate_offset`] and
    /// [`Self::replacement_equals`] (at most 4 bytes via [`Self::norm_byte`]),
    /// so an absent lead byte finishes after two unit loads (root and lead
    /// byte; 12 unit loads across `0xE4..=0xE9` when all six lead bytes are
    /// absent) and a corrupt entry the walk reaches returns `Err` (which
    /// [`UnigramEncoder::from_tokenizer`] maps to [`UnigramLoadError::Declined`]
    /// like every other non-ASCII candidate). The walk stops at the first
    /// rewritten entry, depth-1/2 prefix leaf, or `budget` exhaustion (leaving
    /// the range on the library road), so entries past that point go unchecked.
    fn three_byte_range_unchanged(
        &self,
        b0: u8,
        b1_range: std::ops::RangeInclusive<u8>,
        budget: &mut usize,
    ) -> Result<bool, String> {
        let mut read_unit = |pos: usize, msg: &str| -> Result<Option<usize>, String> {
            if *budget == 0 {
                return Ok(None);
            }
            *budget -= 1;
            self.unit(pos).map(Some).ok_or_else(|| String::from(msg))
        };
        let Some(root_unit) = read_unit(0, "the precompiled character map trie is malformed")?
        else {
            return Ok(false);
        };
        let root_pos = (root_unit >> 10) << ((root_unit & (1usize << 9)) >> 6);
        let p1 = root_pos ^ usize::from(b0);
        let Some(u1) = read_unit(p1, "the precompiled character map trie is malformed")? else {
            return Ok(false);
        };
        if (u1 & ((1usize << 31) | 0xFF)) != usize::from(b0) {
            return Ok(true);
        }
        let base1 = p1 ^ ((u1 >> 10) << ((u1 & (1usize << 9)) >> 6));
        if (u1 >> 8) & 1 == 1 {
            let Some(leaf) = read_unit(
                base1,
                "the precompiled character map trie leaf is out of bounds",
            )?
            else {
                return Ok(false);
            };
            let _ = self.validate_offset(leaf & ((1usize << 31) - 1))?;
            return Ok(false);
        }
        for b1 in b1_range {
            let p2 = base1 ^ usize::from(b1);
            let Some(u2) = read_unit(p2, "the precompiled character map trie is malformed")? else {
                return Ok(false);
            };
            if (u2 & ((1usize << 31) | 0xFF)) != usize::from(b1) {
                continue;
            }
            let base2 = p2 ^ ((u2 >> 10) << ((u2 & (1usize << 9)) >> 6));
            if (u2 >> 8) & 1 == 1 {
                let Some(leaf) = read_unit(
                    base2,
                    "the precompiled character map trie leaf is out of bounds",
                )?
                else {
                    return Ok(false);
                };
                let _ = self.validate_offset(leaf & ((1usize << 31) - 1))?;
                return Ok(false);
            }
            for b2 in 0x80u8..=0xBF {
                let p3 = base2 ^ usize::from(b2);
                let Some(u3) = read_unit(p3, "the precompiled character map trie is malformed")?
                else {
                    return Ok(false);
                };
                if (u3 & ((1usize << 31) | 0xFF)) != usize::from(b2) {
                    continue;
                }
                if (u3 >> 8) & 1 == 1 {
                    let base3 = p3 ^ ((u3 >> 10) << ((u3 & (1usize << 9)) >> 6));
                    let Some(leaf) = read_unit(
                        base3,
                        "the precompiled character map trie leaf is out of bounds",
                    )?
                    else {
                        return Ok(false);
                    };
                    if !self.replacement_equals(leaf & ((1usize << 31) - 1), &[b0, b1, b2])? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

/// Non-ASCII characters in [`TWO_BYTE_CANDIDATES`], [`PUNCT_CANDIDATES`],
/// [`CJK_3000_CANDIDATES`], and CJK Unified Ideographs (`U+4E00..=U+9FFF`)
/// that the loaded model's precompiled map leaves unchanged.
///
/// Every admitted code point (across [`TWO_BYTE_CANDIDATES`],
/// [`PUNCT_CANDIDATES`], and [`UnigramEncoder::cjk_unit`]) has Unicode
/// grapheme-break class Other and is not `Extended_Pictographic` in
/// `unicode-segmentation` 1.13 (Unicode 17), so any two admitted characters
/// (or an admitted character beside ASCII, `\r\n` apart) are separate
/// clusters. The crate does not depend on `unicode-segmentation` and cannot
/// read the version the library is built with: the test
/// `every_character_of_the_ranges_is_cut_from_its_neighbors` holds every
/// candidate code point to that property in every build.
struct Admitted {
    /// Bitset over `U+0080..=U+06FF`, one 64-bit word per UTF-8 lead byte
    /// `0xC2..=0xDB`: bit `b1 & 0x3F` is set iff the code point belongs to
    /// [`TWO_BYTE_CANDIDATES`] and the map leaves it unchanged.
    two_byte: [u64; TWO_BYTE_WORDS],
    /// Bitset over `U+2000..=U+207F`, word 0 for `0xE2 0x80` and word 1 for
    /// `0xE2 0x81`: bit `b2 & 0x3F` is set iff the code point belongs to
    /// [`PUNCT_CANDIDATES`] and the map leaves it unchanged.
    punct: [u64; 2],
    /// Bitset over `U+3000..=U+30FF` (UTF-8 `0xE3 0x80..=0x83`): bit `b2 & 0x3F`
    /// is set iff the code point belongs to [`CJK_3000_CANDIDATES`] and the map
    /// leaves it unchanged.
    cjk_3000: [u64; 4],
    /// True when the loaded map leaves every CJK Unified Ideograph
    /// (`U+4E00..=U+9FFF`) unchanged.
    cjk_ideographs_unchanged: bool,
}

impl Admitted {
    /// Builds the admitted non-ASCII bitsets by querying `map` for each
    /// candidate range (walking the trie directly for `U+4E00..=U+9FFF`),
    /// returning `Err` if any reachable trie transition or replacement slice is
    /// malformed.
    fn of(map: &Charsmap) -> Result<Self, String> {
        const _: () = assert!(IDEOGRAPHS_FIRST == 0x4E00 && IDEOGRAPHS_LAST == 0x9FFF);
        let mut buffer = [0u8; 4];
        let mut two_byte = [0u64; TWO_BYTE_WORDS];
        for range in TWO_BYTE_CANDIDATES {
            for code in range.clone() {
                if let Some(c) = char::from_u32(code) {
                    let text: &str = c.encode_utf8(&mut buffer);
                    if map.leaves_unchanged(text)? {
                        let offset = (code - TWO_BYTE_FIRST) as usize;
                        two_byte[offset >> 6] |= 1u64 << (offset & 63);
                    }
                }
            }
        }
        let mut punct = [0u64; 2];
        for range in PUNCT_CANDIDATES {
            for code in range.clone() {
                if let Some(c) = char::from_u32(code) {
                    let text: &str = c.encode_utf8(&mut buffer);
                    if map.leaves_unchanged(text)? {
                        let offset = (code - PUNCT_FIRST) as usize;
                        punct[offset >> 6] |= 1u64 << (offset & 63);
                    }
                }
            }
        }
        let mut cjk_3000 = [0u64; 4];
        for range in CJK_3000_CANDIDATES {
            for code in range.clone() {
                if let Some(c) = char::from_u32(code) {
                    let text: &str = c.encode_utf8(&mut buffer);
                    if map.leaves_unchanged(text)? {
                        let offset = (code - CJK_3000_FIRST) as usize;
                        cjk_3000[offset >> 6] |= 1u64 << (offset & 63);
                    }
                }
            }
        }
        let mut range_budget = 2_048usize;
        let mut cjk_ideographs_unchanged =
            map.three_byte_range_unchanged(0xE4, 0xB8..=0xBF, &mut range_budget)?;
        if cjk_ideographs_unchanged {
            for b0 in 0xE5u8..=0xE9 {
                if !map.three_byte_range_unchanged(b0, 0x80..=0xBF, &mut range_budget)? {
                    cjk_ideographs_unchanged = false;
                    break;
                }
            }
        }
        Ok(Self {
            two_byte,
            punct,
            cjk_3000,
            cjk_ideographs_unchanged,
        })
    }

    /// Whether the two-byte UTF-8 sequence `(first, second)` is admitted.
    #[inline(always)]
    fn keeps_two_byte(&self, first: u8, second: u8) -> bool {
        (TWO_BYTE_FIRST_LEAD..=TWO_BYTE_LAST_LEAD).contains(&first)
            && (self.two_byte[usize::from(first - TWO_BYTE_FIRST_LEAD)] >> (second & 0x3F)) & 1 != 0
    }

    /// Whether the `0xE2` three-byte UTF-8 sequence `(0xE2, second, third)` is
    /// admitted.
    #[inline(always)]
    fn keeps_punct(&self, second: u8, third: u8) -> bool {
        (second & 0xFE) == 0x80 && (self.punct[usize::from(second & 1)] >> (third & 0x3F)) & 1 != 0
    }

    /// Whether the three-byte CJK/Kana sequence `(b0, b1, b2)` (`b0 >= 0xE3`)
    /// belongs to an admitted range proven unchanged by the loaded character
    /// map.
    #[inline(always)]
    fn keeps_cjk(&self, b0: u8, b1: u8, b2: u8) -> bool {
        const E9_IDEO_LAST_B0: u8 = 0xE0 | (IDEOGRAPHS_LAST >> 12) as u8;
        if self.cjk_ideographs_unchanged
            && ((0xE5..=E9_IDEO_LAST_B0).contains(&b0) || (b0 == 0xE4 && b1 >= 0xB8))
        {
            return true;
        }
        b0 == 0xE3
            && (0x80..=0x83).contains(&b1)
            && (self.cjk_3000[usize::from(b1 - 0x80)] >> (b2 & 0x3F)) & 1 != 0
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
    /// Admitted non-ASCII characters left unchanged by the loaded character map
    /// (two-byte BMP, General Punctuation, `U+3000..=U+30FF` punctuation/kana,
    /// and CJK Unified Ideographs `U+4E00..=U+9FFF`).
    admitted: Box<Admitted>,
}

impl UnigramEncoder {
    /// The encoder of `tokenizer`, or why it cannot be built: either
    /// [`UnigramLoadError::Declined`] when the configuration is outside this
    /// path's subset, or [`UnigramLoadError::CorruptCharsmap`] when the map
    /// header or an ASCII key entry is corrupt.
    pub(crate) fn from_tokenizer<M: Model + ModelView>(
        tokenizer: &TokenizerOf<M>,
    ) -> Result<Self, UnigramLoadError> {
        let ModelWrapper::Unigram(model) = tokenizer.get_model().wrapper() else {
            return Err(Declined::from("the model is not Unigram").into());
        };
        if tokenizer.get_truncation().is_some() {
            return Err(Declined::from("truncation is configured").into());
        }
        if tokenizer.get_padding().is_some() {
            return Err(Declined::from("padding is configured").into());
        }
        let Some(NormalizerWrapper::Precompiled(normalizer)) = tokenizer.get_normalizer() else {
            return Err(
                Declined::from("the normalizer is not a precompiled character map alone").into(),
            );
        };
        if model.byte_fallback() {
            return Err(Declined::from("the model falls back to bytes").into());
        }
        if model.alpha.is_some_and(|alpha| alpha != 0.0) {
            return Err(Declined::from("the model samples its paths").into());
        }
        let marker = Self::marker(tokenizer)?;
        let (prefix, suffix) = WordPieceEncoder::frame(tokenizer)?;
        let added = Self::added_tokens(tokenizer)?;
        let unknown = Self::unknown(model)?;
        // One pass over the pieces: the score of each, and what it adds to
        // the candidates.
        let mut score = Vec::with_capacity(model.get_vocab_size());
        let candidates = Candidates::of(model.iter().map(|(piece, piece_score)| {
            score.push(*piece_score);
            piece.as_str()
        }));
        let charsmap =
            Charsmap::from_precompiled(normalizer).map_err(UnigramLoadError::CorruptCharsmap)?;
        let kept = Self::kept(&charsmap).map_err(UnigramLoadError::CorruptCharsmap)?;
        let admitted = Box::new(
            Admitted::of(&charsmap)
                .map_err(|reason| UnigramLoadError::Declined(Declined::from(reason)))?,
        );
        Ok(Self {
            marker,
            added,
            prefix,
            suffix,
            unknown,
            unknown_score: model.min_score - UNKNOWN_PENALTY,
            score,
            candidates,
            kept,
            admitted,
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

    /// Which bytes of ASCII the character map leaves as they are: the map is
    /// asked for every single ASCII byte (including `\r`) and for `"\r\n"`, the
    /// sole multi-character ASCII grapheme cluster. A carriage return is never
    /// kept: with a line feed after it, it is one cluster.
    fn kept(map: &Charsmap) -> Result<[bool; 128], String> {
        let mut kept = [false; 128];
        for (byte, slot) in (0u8..).zip(kept.iter_mut()) {
            let c = char::from(byte);
            let mut buffer = [0; 4];
            let text: &str = c.encode_utf8(&mut buffer);
            let unchanged = map.leaves_unchanged(text)?;
            *slot = c != '\r' && unchanged;
        }
        let _ = map.lookup_offset("\r\n")?;
        Ok(kept)
    }

    /// Whether the map leaves `byte` as it is, so that it is copied as it
    /// is: a byte of ASCII of [`Self::kept`].
    fn keeps(&self, byte: u8) -> bool {
        byte < 0x80 && self.kept[usize::from(byte)]
    }

    /// `text` as the character map leaves it. Every character in [`Self::kept`]
    /// or proven unchanged in [`Admitted`] (two-byte BMP, General Punctuation,
    /// `U+3000..=U+30FF` punctuation/kana, and CJK Unified Ideographs) has
    /// grapheme-break class Other (or non-`\r` ASCII) and is not
    /// `Extended_Pictographic`, so a text made solely of such characters
    /// splits into single-character clusters that the map leaves untouched and
    /// is borrowed directly without copying into `out`. Pure kept ASCII finishes
    /// in the leading byte-iterator scan without loading [`Self::admitted`];
    /// any remaining text continues out of line in [`Self::normalized_from`].
    fn normalized<'a>(&self, map: &Precompiled, text: &'a str, out: &'a mut String) -> &'a str {
        let Some(at) = text.bytes().position(|byte| !self.keeps(byte)) else {
            return text;
        };
        self.normalized_from(map, text, out, at)
    }

    /// Continuation of [`Self::normalized`] starting at `at`, the first byte
    /// not in [`Self::kept`]: scans admitted non-ASCII and kept ASCII to return
    /// `text` zero-copy when every remaining character is unchanged, else hands
    /// `at` to [`Self::mapped`] without rescanning `text[..at]`.
    #[inline(never)]
    fn normalized_from<'a>(
        &self,
        map: &Precompiled,
        text: &'a str,
        out: &'a mut String,
        mut at: usize,
    ) -> &'a str {
        let bytes = text.as_bytes();
        let admitted = &*self.admitted;
        while at < bytes.len() {
            let b = bytes[at];
            if b < 0x80 {
                if !self.kept[usize::from(b)] {
                    return self.mapped(map, text, out, at);
                }
                at += 1;
                continue;
            }
            if b >= 0xE3 {
                if b < 0xF0 {
                    if let &[_, b1, b2, ..] = &bytes[at..] {
                        if admitted.keeps_cjk(b, b1, b2) {
                            at += 3;
                            continue;
                        }
                    }
                }
            } else if b < 0xE0 {
                if let &[_, b1, ..] = &bytes[at..] {
                    if admitted.keeps_two_byte(b, b1) {
                        at += 2;
                        continue;
                    }
                }
            } else if b == 0xE2 {
                if let &[_, b1, b2, ..] = &bytes[at..] {
                    if admitted.keeps_punct(b1, b2) {
                        at += 3;
                        continue;
                    }
                }
            }
            return self.mapped(map, text, out, at);
        }
        text
    }

    /// `text`, which holds a byte at `prefix_end` that [`Self::normalized`]
    /// did not prove unchanged, as the map leaves it: `text[..prefix_end]`
    /// holds only kept ASCII and unchanged admitted characters, so everything
    /// before `prefix_end` (or one character earlier when `bytes[prefix_end]`
    /// is non-ASCII and may join its neighbor) is copied once and never
    /// rescanned. Each run of bytes the map keeps is copied, and each stretch
    /// between runs is mapped according to what the scan saw in it. A stretch
    /// with no stopping character (neither a carriage return nor a character
    /// beyond ASCII outside [`Self::cjk_unit`] and [`Admitted`]) is mapped by
    /// [`Self::map_taken`], with no library call. A stretch with a stopping
    /// character after at least [`SPLIT_UNITS`] counted characters (an admitted
    /// character beyond ASCII, or an unkept ASCII byte other than a carriage
    /// return — line feeds, tabs, controls, and map-changed ASCII) and a
    /// non-empty taken prefix maps that prefix by [`Self::map_taken`] and hands
    /// the rest to the library in one call. Any other stretch with a stopping
    /// character goes to the library whole, scanned in a tight loop to the next
    /// copied run. Every character taken by [`Self::map_taken`] has the
    /// stretch's start or a taken character on its left (never a carriage
    /// return, for [`Self::kept`] holds none) and either a line feed's right
    /// edge, a byte of ASCII, an admitted character, or the stretch's end on
    /// its right, so under the grapheme-break Other property held by
    /// [`TWO_BYTE_CANDIDATES`], [`PUNCT_CANDIDATES`], and [`Self::cjk_unit`]
    /// each is a cluster of its own. `#[inline(never)]`: a text the map keeps
    /// whole pays its check in [`Self::normalized`] and nothing of this
    /// function.
    #[inline(never)]
    fn mapped<'a>(
        &self,
        map: &Precompiled,
        text: &'a str,
        out: &'a mut String,
        prefix_end: usize,
    ) -> &'a str {
        let bytes = text.as_bytes();
        out.clear();
        let mut done = if prefix_end == 0 {
            0
        } else if bytes[prefix_end] < 0x80 {
            prefix_end
        } else {
            let prev = bytes[prefix_end - 1];
            if prev < 0x80 {
                if prev == b'\n' {
                    prefix_end
                } else {
                    prefix_end - 1
                }
            } else if bytes[prefix_end - 2] >= 0xC0 {
                prefix_end - 2
            } else {
                prefix_end - 3
            }
        };
        if done > 0 {
            out.push_str(&text[..done]);
        }
        let mut at = done;
        // Whether `bytes[done..at]` has met a stopping character, how many
        // counted `unit` characters (admitted non-ASCII, or unkept ASCII
        // other than `\r`) appeared before it, and the byte offset where the
        // taken prefix ends when `stopped` is true and `units >= SPLIT_UNITS`.
        const E9_IDEO_LAST_B0: u8 = 0xE0 | (IDEOGRAPHS_LAST >> 12) as u8;
        let admitted = &*self.admitted;
        let mut units = 0usize;
        let mut taken_end = 0usize;
        let mut stopped = false;
        while at < bytes.len() {
            let byte = bytes[at];
            let step = if byte >= 0x80 {
                if (0xE5..=E9_IDEO_LAST_B0).contains(&byte) {
                    units += 1;
                    at += 3;
                    continue;
                }
                if byte >= 0xE3 {
                    if Self::cjk_unit(bytes, at) {
                        units += 1;
                        at += 3;
                        continue;
                    }
                    if byte < 0xF0 {
                        3
                    } else {
                        4
                    }
                } else if byte < 0xE0 {
                    if let &[_, b1, ..] = &bytes[at..] {
                        if admitted.keeps_two_byte(byte, b1) {
                            units += 1;
                            at += 2;
                            continue;
                        }
                    }
                    2
                } else {
                    if byte == 0xE2 {
                        if let &[_, b1, b2, ..] = &bytes[at..] {
                            if admitted.keeps_punct(b1, b2) {
                                units += 1;
                                at += 3;
                                continue;
                            }
                        }
                    }
                    3
                }
            } else if !self.keeps(byte) {
                if byte != b'\r' {
                    units += 1;
                    at += 1;
                    continue;
                }
                taken_end = at;
                1
            } else {
                // Kept ASCII run while not stopped; `bytes[at]` is already kept.
                // Kept inline with its twin in the stopped scan below so the scan
                // stays flat inside `mapped` without extra reloads; a mismatch
                // fails `mapped_matches_taken_on_every_pair_and_triple_of_classes`.
                let mut start = at;
                at += 1;
                let mut trim_end = 0usize;
                while at < bytes.len() {
                    let b = bytes[at];
                    if !self.keeps(b) {
                        trim_end = usize::from(b >= 0x80);
                        break;
                    }
                    at += 1;
                }
                let end = at - trim_end;
                if start > 0 && (bytes[start - 1] >= 0x80 || bytes[start - 1] == b'\r') {
                    start += 1;
                }
                if start < end {
                    if done < start {
                        self.map_taken(map, &text[done..start], out);
                    }
                    out.push_str(&text[start..end]);
                    done = end;
                    units = 0;
                }
                continue;
            };

            // Stopping character (`byte >= 0x80` not admitted, or `byte == b'\r'`).
            if byte >= 0x80 && units >= SPLIT_UNITS {
                let prev = bytes[at - 1];
                taken_end = if prev < 0x80 {
                    if prev == b'\n' {
                        at
                    } else {
                        at - 1
                    }
                } else if bytes[at - 2] >= 0xC0 {
                    at - 2
                } else {
                    at - 3
                };
            }
            at += step;

            // Tight scan to the next kept run once the stretch has stopped:
            // no per-byte `stopped` or `unit` checks until the stretch ends.
            stopped = true;
            while at < bytes.len() {
                if !self.keeps(bytes[at]) {
                    at += 1;
                    continue;
                }
                // Kept inline with its twin in the not-stopped path above so the
                // scan stays flat inside `mapped` without extra reloads; a mismatch
                // fails `mapped_matches_taken_on_every_pair_and_triple_of_classes`.
                let mut start = at;
                at += 1;
                let mut trim_end = 0usize;
                while at < bytes.len() {
                    let b = bytes[at];
                    if !self.keeps(b) {
                        trim_end = usize::from(b >= 0x80);
                        break;
                    }
                    at += 1;
                }
                let end = at - trim_end;
                if start > 0 && (bytes[start - 1] >= 0x80 || bytes[start - 1] == b'\r') {
                    start += 1;
                }
                if start < end {
                    debug_assert!(done < start, "a stopped stretch holds at least one stop");
                    // Kept inline with its twin in the end-of-text tail below so the
                    // scan stays flat inside `mapped` without extra reloads; a mismatch
                    // fails `line_feed_and_every_split_class_splits_before_a_stop`.
                    if units >= SPLIT_UNITS && taken_end > done {
                        let rest = map.normalize_string(&text[taken_end..start]);
                        out.reserve((taken_end - done) + rest.len());
                        self.map_taken(map, &text[done..taken_end], out);
                        out.push_str(&rest);
                    } else {
                        out.push_str(&map.normalize_string(&text[done..start]));
                    }
                    out.push_str(&text[start..end]);
                    done = end;
                    stopped = false;
                    units = 0;
                    break;
                }
            }
        }
        if done < bytes.len() {
            if !stopped {
                self.map_taken(map, &text[done..], out);
            // Kept inline with its twin in the stopped scan above so the scan
            // stays flat inside `mapped` without extra reloads; a mismatch fails
            // `mapped_matches_taken_on_every_pair_and_triple_of_classes`.
            } else if units >= SPLIT_UNITS && taken_end > done {
                let rest = map.normalize_string(&text[taken_end..]);
                out.reserve((taken_end - done) + rest.len());
                self.map_taken(map, &text[done..taken_end], out);
                out.push_str(&rest);
            } else {
                out.push_str(&map.normalize_string(&text[done..]));
            }
        }
        out
    }

    /// `stretch`, every character of which is a byte of ASCII or an admitted
    /// character of [`Admitted`] or [`Self::cjk_unit`] taken alone, as the
    /// character map leaves it, written to `out`. Runs of kept ASCII and
    /// unchanged characters proven in [`Admitted`] (two-byte BMP, General
    /// Punctuation, `U+3000..=U+30FF` punctuation/kana, and CJK Unified
    /// Ideographs) are copied in place without calling `map.transform`; unkept
    /// ASCII and remaining CJK characters query `map.transform`.
    fn map_taken(&self, map: &Precompiled, stretch: &str, out: &mut String) {
        let bytes = stretch.as_bytes();
        #[cfg(test)]
        TAKEN_BYTES.with(|count| count.set(count.get() + bytes.len()));
        let admitted = &*self.admitted;
        let mut at = 0;
        while at < bytes.len() {
            let byte = bytes[at];
            if byte >= 0xE3 && !admitted.keeps_cjk(byte, bytes[at + 1], bytes[at + 2]) {
                let character = &stretch[at..at + 3];
                out.push_str(map.transform(character).unwrap_or(character));
                at += 3;
            } else if byte < 0x80 && !self.kept[usize::from(byte)] {
                let character = &stretch[at..at + 1];
                out.push_str(map.transform(character).unwrap_or(character));
                at += 1;
            } else {
                let start = at;
                at += if byte < 0x80 {
                    1
                } else if byte < 0xE0 {
                    debug_assert!(
                        admitted.keeps_two_byte(byte, bytes[at + 1]),
                        "two-byte character in map_taken must be an admitted kept unit"
                    );
                    2
                } else if byte == 0xE2 {
                    debug_assert!(
                        admitted.keeps_punct(bytes[at + 1], bytes[at + 2]),
                        "General Punctuation character in map_taken must be an admitted kept unit"
                    );
                    3
                } else {
                    debug_assert!(
                        admitted.keeps_cjk(byte, bytes[at + 1], bytes[at + 2]),
                        "CJK character in map_taken must be an admitted kept unit"
                    );
                    3
                };
                while at < bytes.len() {
                    let next = bytes[at];
                    if next < 0x80 {
                        if !self.kept[usize::from(next)] {
                            break;
                        }
                        at += 1;
                    } else if next < 0xE0 {
                        debug_assert!(
                            admitted.keeps_two_byte(next, bytes[at + 1]),
                            "two-byte character in map_taken must be an admitted kept unit"
                        );
                        at += 2;
                    } else if next == 0xE2 {
                        debug_assert!(
                            admitted.keeps_punct(bytes[at + 1], bytes[at + 2]),
                            "General Punctuation character in map_taken must be an admitted kept unit"
                        );
                        at += 3;
                    } else if admitted.keeps_cjk(next, bytes[at + 1], bytes[at + 2]) {
                        at += 3;
                    } else {
                        break;
                    }
                }
                out.push_str(&stretch[start..at]);
            }
        }
    }

    /// How many bytes from the start of `bytes`, a stretch, are taken one
    /// character at a time: the prefix rule [`Self::mapped`] computes in
    /// one pass while finding stretches, except that a stretch which opens
    /// with a kept line feed right before a stopping character (no counted
    /// character before the stop) goes to the library whole.
    #[cfg(test)]
    fn taken(&self, bytes: &[u8]) -> usize {
        let mut at = 0;
        while at < bytes.len() {
            let byte = bytes[at];
            let end = if byte < 0x80 {
                if byte == b'\r' {
                    break;
                }
                at + 1
            } else {
                let len = self.non_ascii_unit_len(bytes, at);
                if len == 0 {
                    break;
                }
                at + len
            };
            if end < bytes.len() && !self.unit(bytes, end) && byte != b'\n' {
                break;
            }
            at = end;
        }
        at
    }

    /// Whether the three-byte character at `at` of `bytes` (`bytes[at] >= 0xE3`)
    /// belongs to the static CJK ranges from [`CJK_PUNCTUATION_FIRST`] to
    /// [`FULLWIDTH_FORMS_LAST`].
    #[inline(always)]
    fn cjk_unit(bytes: &[u8], at: usize) -> bool {
        const E3_PUNC_FIRST: u8 = utf8_b2(CJK_PUNCTUATION_FIRST);
        const E3_PUNC_LAST: u8 = utf8_b2(CJK_PUNCTUATION_LAST);
        const E3_MID_FIRST: u8 = utf8_b2(CJK_PUNCTUATION_MIDDLE_FIRST);
        const E3_MID_LAST: u8 = utf8_b2(CJK_PUNCTUATION_MIDDLE_LAST);
        const E3_END_FIRST: u8 = utf8_b2(CJK_PUNCTUATION_END_FIRST);
        const E3_END_LAST: u8 = utf8_b2(CJK_PUNCTUATION_END_LAST);
        const E3_HIRA_FIRST: u8 = utf8_b2(HIRAGANA_FIRST);
        const E3_HIRA_LAST: u8 = utf8_b2(HIRAGANA_LAST);
        const E3_KANA_FIRST: u8 = utf8_b2(KANA_FIRST);
        const E3_KANA_LAST_B1: u8 = utf8_b1(KANA_LAST);
        const E3_KATA_EXT_B1: u8 = utf8_b1(KATAKANA_EXTENSIONS_FIRST);
        const E3_KATA_EXT_FIRST: u8 = utf8_b2(KATAKANA_EXTENSIONS_FIRST);
        const E3_KATA_EXT_LAST: u8 = utf8_b2(KATAKANA_EXTENSIONS_LAST);
        const E3_EXT_A_B1: u8 = utf8_b1(IDEOGRAPHS_EXTENSION_A_FIRST);
        const E4_EXT_A_LAST_B1: u8 = utf8_b1(IDEOGRAPHS_EXTENSION_A_LAST);
        const E4_IDEO_FIRST_B1: u8 = utf8_b1(IDEOGRAPHS_FIRST);
        const E9_IDEO_LAST_B0: u8 = 0xE0 | (IDEOGRAPHS_LAST >> 12) as u8;
        const EF_COMPAT_FIRST_B1: u8 = utf8_b1(COMPATIBILITY_IDEOGRAPHS_FIRST);
        const EF_COMPAT_LAST_B1: u8 = utf8_b1(COMPATIBILITY_IDEOGRAPHS_LAST);
        const EF_FULL_FIRST_B1: u8 = utf8_b1(FULLWIDTH_FORMS_FIRST);
        const EF_FULL_FIRST_B2: u8 = utf8_b2(FULLWIDTH_FORMS_FIRST);
        const EF_FULL_LAST_B1: u8 = utf8_b1(FULLWIDTH_FORMS_LAST);
        const EF_FULL_LAST_B2: u8 = utf8_b2(FULLWIDTH_FORMS_LAST);

        match bytes[at] {
            0xE5..=E9_IDEO_LAST_B0 => true,
            0xE4 => {
                let b1 = bytes[at + 1];
                b1 <= E4_EXT_A_LAST_B1 || b1 >= E4_IDEO_FIRST_B1
            }
            0xE3 => {
                let b1 = bytes[at + 1];
                if b1 >= E3_EXT_A_B1 {
                    return true;
                }
                let b2 = bytes[at + 2];
                match b1 {
                    0x80 => {
                        (E3_PUNC_FIRST..=E3_PUNC_LAST).contains(&b2)
                            || (E3_MID_FIRST..=E3_MID_LAST).contains(&b2)
                            || (E3_END_FIRST..=E3_END_LAST).contains(&b2)
                    }
                    0x81 => b2 >= E3_HIRA_FIRST,
                    0x82 => b2 <= E3_HIRA_LAST || b2 >= E3_KANA_FIRST,
                    E3_KANA_LAST_B1 => true,
                    E3_KATA_EXT_B1 => (E3_KATA_EXT_FIRST..=E3_KATA_EXT_LAST).contains(&b2),
                    _ => false,
                }
            }
            0xEF => match bytes[at + 1] {
                EF_COMPAT_FIRST_B1..=EF_COMPAT_LAST_B1 => true,
                EF_FULL_FIRST_B1 => bytes[at + 2] >= EF_FULL_FIRST_B2,
                EF_FULL_LAST_B1 => bytes[at + 2] <= EF_FULL_LAST_B2,
                _ => false,
            },
            _ => false,
        }
    }

    /// UTF-8 byte length (2 or 3) of the non-ASCII character at `at` when
    /// this encoder admits it alone, or 0 when the character stops the walk.
    ///
    /// Admitted characters are:
    /// - code points in [`TWO_BYTE_CANDIDATES`] (`0xC2..=0xDB`),
    ///   [`PUNCT_CANDIDATES`] (`0xE2 0x80..=0x81`), [`CJK_3000_CANDIDATES`]
    ///   (`0xE3 0x80..=0x83`), and CJK Unified Ideographs (`U+4E00..=U+9FFF`)
    ///   that the loaded model's character map leaves unchanged (recorded in
    ///   [`Admitted`] and copied without calling `map.transform`); and
    /// - the remaining three-byte CJK ranges from [`CJK_PUNCTUATION_FIRST`] to
    ///   [`FULLWIDTH_FORMS_LAST`] (the rest of [`Self::cjk_unit`], mapped
    ///   through `map.transform`).
    ///
    /// Every admitted code point has Unicode grapheme-break class Other and is
    /// not `Extended_Pictographic` in `unicode-segmentation` 1.13 (Unicode 17),
    /// so any two admitted characters (or an admitted character beside ASCII,
    /// `\r\n` apart) are separate clusters. The test
    /// `every_character_of_the_ranges_is_cut_from_its_neighbors` holds every
    /// candidate code point to that property in every build.
    #[cfg(test)]
    #[inline]
    fn non_ascii_unit_len(&self, bytes: &[u8], at: usize) -> usize {
        let first = bytes[at];
        if first >= 0xE3 {
            if Self::cjk_unit(bytes, at) {
                3
            } else {
                0
            }
        } else if self.admitted.keeps_two_byte(first, bytes[at + 1]) {
            2
        } else if first == 0xE2 && self.admitted.keeps_punct(bytes[at + 1], bytes[at + 2]) {
            3
        } else {
            0
        }
    }

    /// Whether the character starting at `at` of `bytes`, valid UTF-8, is
    /// ASCII or admitted by [`Self::non_ascii_unit_len`].
    #[cfg(test)]
    #[inline]
    fn unit(&self, bytes: &[u8], at: usize) -> bool {
        bytes[at] < 0x80 || self.non_ascii_unit_len(bytes, at) != 0
    }

    /// Whether `code`, a code point beyond ASCII, belongs to the static
    /// CJK ranges taken unconditionally by [`Self::non_ascii_unit_len`].
    #[cfg(test)]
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
