//! The piece table of a sentencepiece-style vocabulary with byte fallback.
//!
//! Such a vocabulary decodes with `Replace(U+2581 -> " ")`, `ByteFallback`,
//! `Fuse` and, usually, `Strip(" ", 1, 0)`: a piece contributes its text with
//! the word marker turned into a space, a `<0xHH>` token one byte of a run
//! that renders as text when the run is valid UTF-8 and as one replacement
//! character per byte otherwise, `Fuse` joins, and `Strip` removes one leading
//! space of the whole text (a chain without the `Replace` keeps the marker,
//! one without the `Strip` the space). None of that depends on anything but the ids, so
//! the text of a stream's window (a handful of ids) is a table walk, where the
//! `tokenizers` decode materializes every token string and runs the chain.
//! The streaming step keeps its algorithm and gets its window decodes here.

use std::sync::Arc;

use tokenizers::Tokenizer as HfTokenizer;

use crate::{
    byte_level::max_token_id,
    traits::TokenIdType,
    word_cache::{decode_entries, Listing},
};

/// Flags packed into the low byte of [`Entry::flag_len`].
///
/// Ordered so:
/// - non-skipped tokens (`TEXT_*`, `BYTE`) sit below `SPECIAL_PLAIN`, giving
///   `skips` a single compare (`flag < SPECIAL_PLAIN`) on every text and byte
///   token without testing `skip_special_tokens`,
/// - special tokens are `flag.wrapping_sub(SPECIAL_PLAIN) < 3`, and
/// - settled plain packed entries sit adjacent at `TEXT_PLAIN` /
///   `SPECIAL_PLAIN`.
///
/// Overflow entries (`TEXT_OVERFLOW`, `SPECIAL_OVERFLOW`) store their index
/// into [`PieceTable::overflow`] in `start` and are read cold and out of line.
const TEXT_OVERFLOW: u8 = 0;
const TEXT_ODD: u8 = 1;
const BYTE: u8 = 2;
const TEXT_PLAIN: u8 = 3;
const SPECIAL_PLAIN: u8 = 4;
const SPECIAL_ODD: u8 = 5;
const SPECIAL_OVERFLOW: u8 = 6;
const ABSENT: u8 = 7;

/// Longest single piece byte length [`Entry`] encodes inline (24 bits, 16 MiB - 1).
const MAX_ENTRY_LEN: usize = 0xFF_FFFF;

/// One id's classification and store span (or byte value for `BYTE`, or side
/// index into [`PieceTable::overflow`] for `*_OVERFLOW`) packed into 8 bytes:
/// `flag_len` holds the flag in its low byte and the 24-bit byte length (or
/// byte value for `BYTE`) in its upper 24 bits; `start` holds the 32-bit start
/// offset in `text` (with `end <= u32::MAX`) or the overflow table index.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Entry {
    flag_len: u32,
    start: u32,
}

impl Entry {
    const ABSENT: Self = Self {
        flag_len: ABSENT as u32,
        start: 0,
    };

    #[inline(always)]
    const fn byte(value: u8) -> Self {
        Self {
            flag_len: (BYTE as u32) | ((value as u32) << 8),
            start: 0,
        }
    }

    fn try_text(flag: u8, start: usize, end: usize) -> Option<Self> {
        let len = end.checked_sub(start)?;
        if end > u32::MAX as usize || len > MAX_ENTRY_LEN {
            return None;
        }
        Some(Self {
            flag_len: (flag as u32) | ((len as u32) << 8),
            start: start as u32,
        })
    }

    fn overflow(special: bool, side_index: usize) -> Option<Self> {
        let idx = u32::try_from(side_index).ok()?;
        let flag = if special {
            SPECIAL_OVERFLOW
        } else {
            TEXT_OVERFLOW
        };
        Some(Self {
            flag_len: flag as u32,
            start: idx,
        })
    }

    #[inline(always)]
    const fn flag(self) -> u8 {
        self.flag_len as u8
    }

    #[inline(always)]
    const fn byte_value(self) -> u8 {
        (self.flag_len >> 8) as u8
    }

    #[inline(always)]
    const fn start(self) -> usize {
        self.start as usize
    }

    #[inline(always)]
    const fn len(self) -> usize {
        (self.flag_len >> 8) as usize
    }

    #[inline(always)]
    const fn span(self) -> std::ops::Range<usize> {
        let start = self.start();
        start..start + self.len()
    }

    #[inline(always)]
    const fn is_special(self) -> bool {
        self.flag().wrapping_sub(SPECIAL_PLAIN) < 3
    }

    #[inline(always)]
    const fn is_overflow(self) -> bool {
        self.flag() == TEXT_OVERFLOW || self.flag() == SPECIAL_OVERFLOW
    }
}

/// Per-id packed entry and text store for a vocabulary whose decoder chain is
/// the one this module describes (see [`PieceTable::build`]).
pub(crate) struct PieceTable {
    entries: Vec<Entry>,
    text: String,
    /// Full `(start, end)` spans for entries whose length exceeds 24 bits or
    /// whose store end passes `u32::MAX`; empty (0 bytes allocated) for all
    /// ordinary vocabularies.
    overflow: Box<[(usize, usize)]>,
    /// The chain ends in `Strip(" ", 1, 0)`: one leading space of the whole
    /// text goes.
    strips_leading_space: bool,
    /// Whether any special added token's decode spelling parses as `<0xHH>`.
    has_special_byte: bool,
}

const WORD_MARKER: char = '\u{2581}';

impl PieceTable {
    /// `None` unless the decoder is an optional `Replace(U+2581 -> " ")`,
    /// then `ByteFallback` and `Fuse`, then an optional `Strip(" ", 1, 0)`;
    /// any other chain keeps the `tokenizers` decode. Entries exceeding 24-bit
    /// inline length or 32-bit offsets spill into [`Self::overflow`] and are
    /// read cold and out of line.
    pub(crate) fn build(tokenizer: &HfTokenizer) -> Option<Arc<Self>> {
        Self::build_with_max_id(tokenizer, None, None)
    }

    /// [`Self::build`] with the model's largest id as the file's read saw
    /// it, when it did (see `byte_level::max_token_id`).
    pub(crate) fn build_with_max_id(
        tokenizer: &HfTokenizer,
        model_max_id: Option<u32>,
        listing: Option<&Listing>,
    ) -> Option<Arc<Self>> {
        Self::build_inner(
            tokenizer,
            model_max_id,
            listing,
            u32::MAX as usize,
            MAX_ENTRY_LEN,
        )
    }

    /// Test constructor with lowered inline limits to exercise overflow spans
    /// without gigabyte vocabularies.
    #[cfg(test)]
    pub(crate) fn build_with_limits(
        tokenizer: &HfTokenizer,
        max_end: usize,
        max_len: usize,
    ) -> Option<Arc<Self>> {
        Self::build_inner(tokenizer, None, None, max_end, max_len)
    }

    fn build_inner(
        tokenizer: &HfTokenizer,
        model_max_id: Option<u32>,
        listing: Option<&Listing>,
        max_end: usize,
        max_len: usize,
    ) -> Option<Arc<Self>> {
        let chain = serde_json::to_value(tokenizer.get_decoder()?).ok()?;
        let decoders = chain.get("decoders")?.as_array()?;
        let replace = serde_json::json!(
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}
        );
        let byte_fallback = serde_json::json!({"type": "ByteFallback"});
        let fuse = serde_json::json!({"type": "Fuse"});
        let strip = serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
        // An optional leading Replace, then ByteFallback and Fuse, then an
        // optional Strip: the chains the vocabularies of this kind ship.
        let rest = match decoders.as_slice() {
            [a, rest @ ..] if *a == replace => rest,
            rest => rest,
        };
        let replaces_marker = rest.len() != decoders.len();
        let strips_leading_space = match rest {
            [b, c] if *b == byte_fallback && *c == fuse => false,
            [b, c, d] if *b == byte_fallback && *c == fuse && *d == strip => true,
            _ => return None,
        };
        // Each id as the decode sees it: `id_to_token` (an added token
        // before a model piece that shares its id) and the added
        // vocabulary's own notion of special, as the byte-level table reads
        // it (`decode_entries`).
        let max_id = max_token_id(tokenizer, model_max_id)?;
        let ids = usize::try_from(max_id).ok()? + 1;
        let mut entries = Vec::with_capacity(ids);
        let mut text = String::with_capacity(ids * 4);
        let mut overflow = Vec::new();
        let mut has_special_byte = false;
        for entry in decode_entries(tokenizer, listing, max_id) {
            let packed = match entry {
                None => Entry::ABSENT,
                // A special byte token keeps its text so skipped vs kept
                // follows `skip_special_tokens`.
                Some((token, special)) => match byte_token(&token).filter(|_| !special) {
                    Some(byte) => Entry::byte(byte),
                    None => {
                        let start = text.len();
                        if !replaces_marker {
                            text.push_str(&token);
                        } else if let Some(rest) = token.strip_prefix(WORD_MARKER) {
                            text.push(' ');
                            if rest.as_bytes().contains(&0xE2) {
                                for ch in rest.chars() {
                                    text.push(if ch == WORD_MARKER { ' ' } else { ch });
                                }
                            } else {
                                text.push_str(rest);
                            }
                        } else if token.as_bytes().contains(&0xE2) {
                            for ch in token.chars() {
                                text.push(if ch == WORD_MARKER { ' ' } else { ch });
                            }
                        } else {
                            text.push_str(&token);
                        }
                        let end = text.len();
                        let len = end - start;
                        let bytes = &text.as_bytes()[start..end];
                        let is_special_byte =
                            special && len == 6 && byte_token(&text[start..end]).is_some();
                        has_special_byte |= is_special_byte;
                        if end <= max_end && len <= max_len {
                            let plain = !is_special_byte
                                && len > 0
                                && !bytes.ends_with(&[0xEF, 0xBF, 0xBD])
                                && !(strips_leading_space && len == 1 && bytes[0] == b' ');
                            let flag = match (special, plain) {
                                (false, true) => TEXT_PLAIN,
                                (false, false) => TEXT_ODD,
                                (true, true) => SPECIAL_PLAIN,
                                (true, false) => SPECIAL_ODD,
                            };
                            Entry::try_text(flag, start, end)?
                        } else {
                            let side_index = overflow.len();
                            overflow.push((start, end));
                            Entry::overflow(special, side_index)?
                        }
                    }
                },
            };
            entries.push(packed);
        }
        text.shrink_to_fit();
        Some(Arc::new(Self {
            entries,
            text,
            overflow: overflow.into_boxed_slice(),
            strips_leading_space,
            has_special_byte,
        }))
    }

    #[inline(always)]
    fn entry(&self, id: TokenIdType) -> Entry {
        self.entries
            .get(id as usize)
            .copied()
            .unwrap_or(Entry::ABSENT)
    }

    #[cold]
    #[inline(never)]
    fn overflow_text(&self, index: usize) -> &str {
        let Some(&(start, end)) = self.overflow.get(index) else {
            return "";
        };
        self.text.get(start..end).unwrap_or_default()
    }

    /// Reads a guaranteed-packed [`Entry`] directly without checking overflow.
    #[inline(always)]
    fn packed_text_of(&self, entry: Entry) -> &str {
        &self.text[entry.span()]
    }

    #[inline(always)]
    fn text_of(&self, entry: Entry) -> &str {
        if entry.is_overflow() {
            return self.overflow_text(entry.start());
        }
        self.packed_text_of(entry)
    }

    /// The text of `ids` as the vocabulary's decoder chain renders it.
    pub(crate) fn render(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> String {
        let mut out = String::with_capacity(ids.len() * 4);
        self.render_into(ids, skip_special_tokens, &mut out, &mut Vec::new());
        out
    }

    /// [`Self::render`] appended to `out`, with `run` (left empty) holding
    /// the bytes of a byte run until it closes: a decode step renders into
    /// buffers its thread keeps.
    pub(crate) fn render_into(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
        out: &mut String,
        run: &mut Vec<u8>,
    ) {
        let start = out.len();
        if !self.overflow.is_empty() {
            self.render_into_overflow(ids, skip_special_tokens, out, run);
        } else if skip_special_tokens {
            self.render_into_inner::<true, false>(ids, out, run);
        } else {
            self.render_into_inner::<false, false>(ids, out, run);
        }
        close_run(out, run);
        if self.strips_leading_space && out[start..].starts_with(' ') {
            out.remove(start);
        }
    }

    #[cold]
    #[inline(never)]
    fn render_into_overflow(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
        out: &mut String,
        run: &mut Vec<u8>,
    ) {
        if skip_special_tokens {
            self.render_into_inner::<true, true>(ids, out, run);
        } else {
            self.render_into_inner::<false, true>(ids, out, run);
        }
    }

    #[inline(always)]
    fn render_into_inner<const SKIP: bool, const OVERFLOW: bool>(
        &self,
        ids: &[TokenIdType],
        out: &mut String,
        run: &mut Vec<u8>,
    ) {
        let entries = self.entries.as_slice();
        for &id in ids {
            let entry = entries.get(id as usize).copied().unwrap_or(Entry::ABSENT);
            let flag = entry.flag();
            if flag == BYTE {
                run.push(entry.byte_value());
            } else if (SKIP && flag >= SPECIAL_PLAIN) || (!SKIP && flag == ABSENT) {
                continue;
            } else if !SKIP && flag >= SPECIAL_PLAIN {
                self.push_kept_special(entry, out, run);
            } else {
                if !run.is_empty() {
                    close_run(out, run);
                }
                let text = if OVERFLOW {
                    self.text_of(entry)
                } else {
                    self.packed_text_of(entry)
                };
                out.push_str(text);
            }
        }
    }

    /// A kept special token in [`Self::render_into`]: a byte of the run when
    /// its text is a `<0xHH>` token, else its text.
    #[cold]
    #[inline(never)]
    fn push_kept_special(&self, entry: Entry, out: &mut String, run: &mut Vec<u8>) {
        let text = self.text_of(entry);
        if let Some(byte) = byte_token(text) {
            run.push(byte);
        } else {
            if !run.is_empty() {
                close_run(out, run);
            }
            out.push_str(text);
        }
    }

    /// `text`, a piece's, as the window's first piece renders it: without its
    /// one leading space when the chain strips it (`Strip(" ", 1, 0)` over the
    /// whole text), as it is otherwise. [`Self::render`] of that piece alone.
    pub(crate) fn at_window_start<'t>(&self, text: &'t str) -> &'t str {
        if self.strips_leading_space {
            text.strip_prefix(' ').unwrap_or(text)
        } else {
            text
        }
    }

    /// The text `id` adds to a window that has nothing pending, when that is
    /// all a step needs to know: a plain piece (or a kept special token that
    /// is no byte token) with text that does not end in a replacement
    /// character, which the step algorithm would hold as a possibly
    /// incomplete character.
    pub(crate) fn plain_text(&self, id: TokenIdType, skip_special_tokens: bool) -> Option<&str> {
        let entry = self.entry(id);
        let flag = entry.flag();
        if flag == TEXT_PLAIN || (flag == SPECIAL_PLAIN && !skip_special_tokens) {
            return Some(self.packed_text_of(entry));
        }
        if flag == BYTE || flag == ABSENT || (skip_special_tokens && flag >= SPECIAL_PLAIN) {
            return None;
        }
        self.plain_text_slow(entry)
    }

    #[cold]
    #[inline(never)]
    fn plain_text_slow(&self, entry: Entry) -> Option<&str> {
        let text = self.text_of(entry);
        if entry.is_special() && self.has_special_byte && byte_token(text).is_some() {
            return None;
        }
        (!text.is_empty() && !text.ends_with('\u{FFFD}')).then_some(text)
    }

    /// Whether [`Self::render`] reads nothing for `id`, wherever it stands
    /// among the ids: a special token the decode strips under
    /// `skip_special_tokens`, or an id the vocabulary has no token for.
    pub(crate) fn skips(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        let floor = if skip_special_tokens {
            SPECIAL_PLAIN
        } else {
            ABSENT
        };
        self.entry(id).flag() >= floor
    }

    /// Whether `id` is a special token (its decode spelling is, a special
    /// byte token too): what the decode drops under `skip_special_tokens`.
    pub(crate) fn is_special(&self, id: TokenIdType) -> bool {
        self.entry(id).is_special()
    }

    /// Whether the text [`Self::render`] gives ends in a replacement
    /// character whenever `id` is the last of the ids: a piece of text (or a
    /// kept special token) whose own text ends in one. A byte token answers
    /// no: what its run renders depends on the run (a special one's text,
    /// its token, ends in `>`).
    pub(crate) fn ends_in_replacement(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        if !self.overflow.is_empty() {
            return self.ends_in_replacement_overflow(id, skip_special_tokens);
        }
        let entry = self.entry(id);
        let flag = entry.flag();
        (flag == TEXT_ODD || (flag == SPECIAL_ODD && !skip_special_tokens))
            && self.packed_text_of(entry).ends_with('\u{FFFD}')
    }

    #[cold]
    #[inline(never)]
    fn ends_in_replacement_overflow(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        let entry = self.entry(id);
        match entry.flag() {
            TEXT_ODD | TEXT_OVERFLOW => self.text_of(entry).ends_with('\u{FFFD}'),
            SPECIAL_ODD | SPECIAL_OVERFLOW if !skip_special_tokens => {
                self.text_of(entry).ends_with('\u{FFFD}')
            }
            _ => false,
        }
    }
}

/// The byte a `<0xHH>` token stands for, exactly as the `ByteFallback`
/// decoder reads it.
pub(crate) fn byte_token(token: &str) -> Option<u8> {
    (token.len() == 6 && token.starts_with("<0x") && token.ends_with('>'))
        .then(|| u8::from_str_radix(&token[3..5], 16).ok())
        .flatten()
}

/// A byte run ends: valid UTF-8 is its text, anything else one replacement
/// character per byte (the `ByteFallback` decoder's rule).
fn close_run(out: &mut String, run: &mut Vec<u8>) {
    if run.is_empty() {
        return;
    }
    match std::str::from_utf8(run) {
        Ok(text) => out.push_str(text),
        Err(_) => out.extend(std::iter::repeat_n('\u{FFFD}', run.len())),
    }
    run.clear();
}

#[cfg(test)]
pub(crate) mod tests {
    use tokenizers::{
        decoders::{
            byte_fallback::ByteFallback, byte_level::ByteLevel, fuse::Fuse, sequence::Sequence,
            strip::Strip,
        },
        models::bpe::{Merges, Vocab, BPE},
        normalizers::Replace,
        AddedToken, DecoderWrapper, Tokenizer as HfTokenizer,
    };

    use super::*;

    /// A small sentencepiece-style vocabulary: word pieces, the byte tokens of
    /// a CJK character and of a literal U+FFFD, a stray byte, a lone marker, a
    /// piece that ends in U+FFFD, and two special tokens.
    pub(crate) fn synthetic(strip: bool) -> HfTokenizer {
        let pieces = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "\u{2581}hello",
            "\u{2581}world",
            "he",
            "llo",
            "<0xE6>",
            "<0x97>",
            "<0xA5>",
            "<0xEF>",
            "<0xBF>",
            "<0xBD>",
            "<0xFF>",
            "<0x41>",
            "\u{2581}x\u{FFFD}",
            "\u{2581}a",
            "b",
        ];
        let mut vocab = Vocab::default();
        for (id, piece) in pieces.iter().enumerate() {
            vocab.insert((*piece).to_string(), id as u32);
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".into())
            .build()
            .expect("model");
        let mut tokenizer = HfTokenizer::new(model);
        let mut chain: Vec<DecoderWrapper> = vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
        ];
        if strip {
            chain.push(Strip::new(' ', 1, 0).into());
        }
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        tokenizer
            .add_special_tokens([
                AddedToken::from("<s>", true),
                AddedToken::from("</s>", true),
            ])
            .expect("specials");
        tokenizer
    }

    /// Ids drawn to make runs valid, incomplete and lost, with specials and
    /// text pieces in between.
    pub(crate) fn random_ids(state: &mut u64, len: usize) -> Vec<u32> {
        (0..len)
            .map(|_| {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let roll = (*state >> 33) % 100;
                match roll {
                    0..=44 => 8 + (roll % 8) as u32,  // byte tokens 8..=15
                    45..=49 => 1 + (roll % 2) as u32, // <s>, </s>
                    50..=52 => 3,                     // the lone marker
                    53..=54 => 16,                    // the piece ending in U+FFFD
                    55 => 999,                        // not in the vocabulary
                    _ => 4 + (roll % 4) as u32,       // word pieces 4..=7
                }
            })
            .collect()
    }

    /// Like [`random_ids`] without anything that loses a run: byte tokens come
    /// as whole characters (a CJK character, a literal U+FFFD), no stray byte.
    pub(crate) fn random_ids_without_lost_runs(state: &mut u64, len: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(len * 3);
        while ids.len() < len {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let roll = (*state >> 33) % 100;
            match roll {
                0..=29 => ids.extend([8, 9, 10]),
                30..=39 => ids.extend([11, 12, 13]),
                40..=44 => ids.push(1 + (roll % 2) as u32),
                45..=49 => ids.push(3),
                50..=54 => ids.push(16),
                _ => ids.push(4 + (roll % 4) as u32),
            }
        }
        ids
    }

    #[test]
    fn the_table_renders_what_the_decoder_chain_renders() {
        for strip in [false, true] {
            let tokenizer = synthetic(strip);
            let table = PieceTable::build(&tokenizer).expect("the shape is the supported one");
            assert_eq!(table.strips_leading_space, strip);
            let mut state = 0x2545_F491_4F6C_DD1Du64;
            for round in 0..2_000 {
                let ids = random_ids(&mut state, round % 9);
                for skip in [false, true] {
                    let want = tokenizer.decode(&ids, skip).expect("decode");
                    assert_eq!(table.render(&ids, skip), want, "ids {ids:?} skip {skip}");
                }
            }
        }
    }

    #[test]
    fn a_chain_without_the_replace_keeps_the_marker() {
        let mut tokenizer = synthetic(false);
        let chain: Vec<DecoderWrapper> = vec![ByteFallback::new().into(), Fuse::new().into()];
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        let table = PieceTable::build(&tokenizer).expect("ByteFallback + Fuse alone is supported");
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        for round in 0..500 {
            let ids = random_ids(&mut state, round % 7);
            assert_eq!(
                table.render(&ids, false),
                tokenizer.decode(&ids, false).expect("decode")
            );
        }
        assert_eq!(table.plain_text(4, false), Some("\u{2581}hello"));
    }

    #[test]
    fn plain_text_is_the_text_of_a_plain_piece_only() {
        let table = PieceTable::build(&synthetic(true)).expect("table");
        assert_eq!(table.plain_text(4, false), Some(" hello"));
        assert_eq!(table.plain_text(3, false), Some(" "));
        assert_eq!(table.plain_text(1, false), Some("<s>"));
        assert_eq!(
            table.plain_text(1, true),
            None,
            "a skipped special adds nothing"
        );
        assert_eq!(table.plain_text(8, false), None, "a byte token opens a run");
        assert_eq!(
            table.plain_text(16, false),
            None,
            "text ending in U+FFFD is held"
        );
        assert_eq!(table.plain_text(999, false), None);
    }

    #[test]
    fn other_decoder_chains_keep_the_tokenizers_decode() {
        let mut tokenizer = synthetic(true);
        let chain: Vec<DecoderWrapper> = vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
        ];
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        assert!(PieceTable::build(&tokenizer).is_none(), "no Fuse");
        let mut tokenizer = synthetic(true);
        let chain: Vec<DecoderWrapper> = vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
            Strip::new(' ', 1, 1).into(),
        ];
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        assert!(PieceTable::build(&tokenizer).is_none(), "a trailing strip");
        let mut tokenizer = synthetic(true);
        tokenizer.with_decoder(Some(ByteLevel::default()));
        assert!(
            PieceTable::build(&tokenizer).is_none(),
            "a byte-level decoder"
        );
    }
}
