//! A sentencepiece-style vocabulary with byte fallback on the native encode
//! path (Gemma, Llama 2 and their kin). Such a vocabulary has no `ByteLevel`
//! stage: the spaces of the text become the word marker U+2581 (a `Replace`
//! normalizer, alone or after a `Prepend` normalizer that puts the marker
//! before every text between added tokens, or the `Metaspace`
//! pre-tokenizer of the Llama class, which also prepends the marker by its
//! scheme), the text between two added tokens is one word of the model,
//! and the model's `merge_word` makes a symbol of each character the
//! vocabulary has and of each byte (`<0xHH>`) of one it has not, then
//! merges. This module gives that word pieces: a cut
//! between two adjacent bytes that no vocabulary token holds adjacent can
//! never be crossed by a merge (a merge's product is a vocabulary token, and
//! it would hold the pair), so the pieces merge on their own to the ids of
//! the whole, and the piece cache, the seed and the merge table of the
//! byte-level path serve them. The byte tokens take no part in any merge (a
//! vocabulary with a token that spells one inside it is declined), so the
//! cuts are read from the bytes of the tokens' own text. The scan runs over
//! the raw text, a space standing for the marker (the bridge table is built
//! in that form), and a piece is keyed in the caches by its raw bytes, so a
//! hit reads the text once and copies nothing; a piece met for the first
//! time is merged from its raw text too, a space read as the marker.

use tokenizers::{models::ModelWrapper, Model};

use super::{
    merge::{ByteTokens, MergeTable},
    short_pieces::ShortPieceKey,
};
use crate::{
    encode_path::Declined,
    word_cache::{entries_of, ModelView, ReadBpe},
};

/// The word marker of a sentencepiece vocabulary.
pub(super) const WORD_MARKER: char = '\u{2581}';
/// The marker's UTF-8 bytes.
const MARKER_BYTES: [u8; 3] = [0xE2, 0x96, 0x81];
/// No token for the character.
const NO_ID: u32 = u32::MAX;
/// Entries of the bridge table: one byte per pair of bytes, 64 KiB. From a
/// bit per pair (8 KiB) the gather of [`CharSymbols::pieces`] ran as many
/// instructions a token as the test it replaced; from a byte, 15 to 21 %
/// fewer (counted).
const BRIDGE_PAIRS: usize = 256 * 256;
/// Symbols kept on the stack for short raw pieces when the word marker has a
/// token: each ASCII byte emits one symbol and each multi-byte character emits
/// at most its byte length, so a piece of at most this many bytes needs no
/// scratch vector.
const STACK_SYMBOLS: usize = 32;
/// Symbols the thread's scratch list keeps between merges, 16 KiB: a piece
/// longer than this (a space-free text no vocabulary token cuts can be the
/// whole unit) hands its list back after the merge, so a thread holds this
/// much scratch, not the longest piece it ever met.
pub(super) const MERGE_SCRATCH_SYMBOLS: usize = 4_096;

/// Where the word marker is prepended: the `Metaspace` prepend scheme
/// (`Never` for a `Replace` normalizer too, which prepends nothing), or
/// the `Prepend` normalizer (`Every`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Marker {
    Never,
    /// Before the text that starts the input (byte 0), as `Metaspace` reads
    /// it from the split's original offset.
    First,
    /// Before every text between added tokens.
    Always,
    /// Before every text between added tokens, one that starts with a space
    /// or the marker too: the `Prepend` normalizer, which prepends to the
    /// whole normalized text where `Metaspace` prepends only to one that
    /// does not start with the marker.
    Every,
}

/// Flat open-addressed `(code << 32) | id` table for single-character tokens
/// beyond ASCII (`EMPTY = u64::MAX`, load at most 2/3). Every Unicode scalar
/// fits below `u32::MAX`, so no live entry collides with `EMPTY`.
struct BeyondTable {
    slots: Box<[u64]>,
    mask: usize,
    shift: u32,
}

impl BeyondTable {
    const EMPTY: u64 = u64::MAX;

    fn from_pairs(pairs: &[(u32, u32)]) -> Self {
        let cap = (pairs.len() + pairs.len() / 2 + 1)
            .next_power_of_two()
            .max(16);
        let mask = cap - 1;
        let shift = u32::BITS - cap.trailing_zeros();
        let mut slots = vec![Self::EMPTY; cap].into_boxed_slice();
        for &(code, id) in pairs {
            let mut at = (code.wrapping_mul(0x9E37_79B1) >> shift) as usize;
            loop {
                let cur = slots[at];
                if cur == Self::EMPTY || (cur >> 32) as u32 == code {
                    slots[at] = (u64::from(code) << 32) | u64::from(id);
                    break;
                }
                at = (at + 1) & mask;
            }
        }
        Self { slots, mask, shift }
    }

    #[inline(always)]
    fn get(&self, code: u32) -> u32 {
        let mut at = (code.wrapping_mul(0x9E37_79B1) >> self.shift) as usize;
        loop {
            let cur = self.slots[at];
            if (cur >> 32) as u32 == code {
                return cur as u32;
            }
            if cur == Self::EMPTY {
                return NO_ID;
            }
            at = (at + 1) & self.mask;
        }
    }

    fn values(&self) -> impl Iterator<Item = u32> + '_ {
        self.slots
            .iter()
            .copied()
            .filter(|&entry| entry != Self::EMPTY)
            .map(|entry| entry as u32)
    }

    fn bytes(&self) -> usize {
        size_of_val(&*self.slots)
    }
}

/// The symbols a piece of a byte-fallback vocabulary starts from, where its
/// text may be cut, and the merges; see the module documentation.
pub(super) struct CharSymbols {
    /// `true` at [`pair_entry`] of `prev` and `cur`: no piece cut goes between
    /// the raw bytes `prev` and `cur`: some vocabulary token holds them
    /// adjacent (a space read as the marker, its last byte before the cut and
    /// its first byte after it), or `cur` continues a UTF-8 character. Read
    /// from the tokens' text, then rewritten for the raw text by
    /// [`Self::bridge_raw_text`]. Placed first so the piece-cut loop reads it
    /// at offset zero.
    bridge: Box<[bool; BRIDGE_PAIRS]>,
    marker: Marker,
    /// The token of each ASCII character, [`NO_ID`] for none.
    ascii: [u32; 128],
    /// Direct initial symbol of each raw ASCII byte: `b' '` holds the word
    /// marker's token (or [`NO_ID`] if the vocabulary has none), and every
    /// other ASCII byte holds its character token or its byte-fallback token.
    raw_ascii: [u32; 128],
    /// The token of each other character the vocabulary has, by scalar value.
    beyond: BeyondTable,
    /// The model's merges over its own ids.
    merges: MergeTable,
}

impl CharSymbols {
    /// The tables of `model`'s vocabulary (a BPE with byte fallback), or why
    /// the vocabulary declines: `ignore_merges` (it looks the whole text up,
    /// which pieces cannot), merges the table cannot stand in for (the
    /// table's own declines, with the `<0xHH>` spelling of the byte tokens),
    /// a byte token missing for a byte the fallback could reach (one beyond
    /// ASCII, which may lie inside any character that is no token, or an
    /// ASCII one whose character is no token; an ASCII character that is a
    /// token never falls back, so its byte's token is not needed), a token
    /// that spells a byte token inside it (a merge could then cross a cut).
    ///
    /// `read` is what the file's one-pass read saw of the model: the merge
    /// table takes the merges from it, and the entries are read by id when
    /// it says the ids are the range of the vocabulary (else through the
    /// vocabulary map, as without a read); `None` for a model built in
    /// memory.
    pub(super) fn from_model<M: Model + ModelView>(
        model: &M,
        marker: Marker,
        read: Option<&ReadBpe>,
    ) -> Result<Self, Declined> {
        let ModelWrapper::BPE(bpe) = model.wrapper() else {
            return Err(Declined::from("the model is not BPE"));
        };
        if bpe.ignore_merges {
            return Err(Declined::from(
                "a byte-fallback vocabulary with ignore_merges (the whole text is looked up)",
            ));
        }
        let merges = MergeTable::from_model(model, ByteTokens::Hex, read)?;
        let mut symbols = Self {
            bridge: Box::new([false; BRIDGE_PAIRS]),
            marker,
            ascii: [NO_ID; 128],
            raw_ascii: [NO_ID; 128],
            beyond: BeyondTable::from_pairs(&[]),
            merges,
        };
        let mut beyond_pairs = Vec::new();
        for (id, token) in entries_of(bpe, read) {
            symbols.read_token(token.as_ref(), id, &mut beyond_pairs)?;
        }
        symbols.beyond = BeyondTable::from_pairs(&beyond_pairs);
        // A byte without a token: the fallback spells the bytes of a
        // character that is no token, so an ASCII byte whose character is
        // one is never reached (a character beyond ASCII holds no ASCII
        // byte); any other missing byte could be, and declines.
        for byte in 0..=255u8 {
            if symbols.merges.lacks_a_token_for_byte(byte)
                && !(byte.is_ascii() && symbols.ascii[usize::from(byte)] != NO_ID)
            {
                return Err(Declined::from(format!("byte {byte:#04x} has no token")));
            }
        }
        for byte in 0..128u8 {
            let id = symbols.ascii[usize::from(byte)];
            symbols.raw_ascii[usize::from(byte)] = if id == NO_ID {
                symbols.merges.byte_id(byte)
            } else {
                id
            };
        }
        symbols.raw_ascii[usize::from(b' ')] = symbols.beyond.get(u32::from(WORD_MARKER));
        symbols.bridge_raw_text();
        Ok(symbols)
    }

    /// Reads one vocabulary token: the pairs of bytes it holds adjacent, and
    /// the character it stands for when it is one.
    fn read_token(
        &mut self,
        token: &str,
        id: u32,
        beyond_pairs: &mut Vec<(u32, u32)>,
    ) -> Result<(), Declined> {
        // A token that holds `<0x` holds the pair `<0`: only such a token is
        // searched for a byte token's spelling.
        let mut spells = false;
        for pair in token.as_bytes().array_windows() {
            self.bridge[pair_entry(*pair)] = true;
            spells |= *pair == *b"<0";
        }
        if spells && token.contains("<0x") && !is_byte_token(token) {
            return Err(Declined::from(format!(
                "the token {token:?} spells a byte token inside it"
            )));
        }
        let mut chars = token.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            let code = u32::from(c);
            if code < 128 {
                self.ascii[code as usize] = id;
            } else {
                beyond_pairs.push((code, id));
            }
        }
        Ok(())
    }

    /// Rewrites the bridge table, read from the tokens' text, for the raw
    /// text the scan runs over: a space is the marker (what precedes a cut
    /// after a space is the marker's last byte, what follows a cut before
    /// one is its first byte), and no cut goes before a byte that continues
    /// a character.
    fn bridge_raw_text(&mut self) {
        let mut raw = Box::new([false; BRIDGE_PAIRS]);
        for prev in 0..=255u8 {
            for cur in 0..=255u8 {
                let before = if prev == b' ' { MARKER_BYTES[2] } else { prev };
                let after = if cur == b' ' { MARKER_BYTES[0] } else { cur };
                if is_continuation(cur) || self.bridged(before, after) {
                    raw[pair_entry([prev, cur])] = true;
                }
            }
        }
        self.bridge = raw;
    }

    /// The cache key of a vocabulary entry on this path: its text in the raw
    /// form (the marker as a space), when that is a short piece. An entry
    /// that holds a space of its own has no key: no text reaches it (a space
    /// of the text is the marker), and its raw form would be another entry's.
    pub(super) fn entry_key(entry: &str) -> Option<ShortPieceKey> {
        if entry.contains(' ') {
            return None;
        }
        if entry.contains(WORD_MARKER) {
            ShortPieceKey::of(entry.replace(WORD_MARKER, " ").as_bytes())
        } else {
            ShortPieceKey::of(entry.as_bytes())
        }
    }

    /// The merge table over the model's ids.
    pub(super) fn table(&self) -> &MergeTable {
        &self.merges
    }

    /// The tokens of the vocabulary's characters, the symbols a piece starts
    /// from where it has them: the leaves of the walk that proves entries
    /// whole (`MergeTable::tokens_merged_whole`).
    pub(super) fn char_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        let ascii = self.ascii.iter().copied().filter(|&id| id != NO_ID);
        ascii.chain(self.beyond.values())
    }

    /// Bytes the tables hold, for the load log.
    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>() + self.beyond.bytes() + size_of_val(&*self.bridge) + self.merges.bytes()
    }

    /// Merges the table holds.
    pub(super) fn merges(&self) -> usize {
        self.merges.merges()
    }

    /// The merges' operands in rank order ([`MergeTable::pairs_by_rank`]).
    pub(super) fn pairs_by_rank(&self) -> Vec<[u32; 2]> {
        self.merges.pairs_by_rank()
    }

    /// Bytes the vocabulary has no token for (none the fallback reaches,
    /// see [`Self::from_model`]), for the load log.
    pub(super) fn bytes_without_a_token(&self) -> usize {
        self.merges.missing_bytes()
    }

    /// Whether the word marker goes before a text: one that starts a text
    /// between added tokens (`starts_text`), under the `Always` scheme and
    /// the `Prepend` normalizer (`Every`); the one at the start of the
    /// input (`at_input_start`), under `First`.
    pub(super) fn prepends(&self, starts_text: bool, at_input_start: bool) -> bool {
        match self.marker {
            Marker::Never => false,
            Marker::Always | Marker::Every => starts_text,
            Marker::First => at_input_start,
        }
    }

    /// Whether the marker goes before a text that already starts with a
    /// space or the marker (the `Prepend` normalizer puts it there;
    /// `Metaspace` does not).
    pub(super) fn prepends_to_a_marked_text(&self) -> bool {
        self.marker == Marker::Every
    }

    /// Whether no cut goes between the raw bytes `prev` and `cur` (see the
    /// field).
    #[inline(always)]
    fn bridged(&self, prev: u8, cur: u8) -> bool {
        self.bridge[pair_entry([prev, cur])]
    }

    /// The token of `c`, or [`NO_ID`].
    #[inline(always)]
    fn char_id(&self, c: char) -> u32 {
        let code = u32::from(c);
        if code < 128 {
            self.ascii[code as usize]
        } else {
            self.beyond.get(code)
        }
    }

    /// Calls `f` with the start and end of each piece of the raw `text`:
    /// the text cut between two bytes it does not bridge (see the module
    /// documentation; a space reads as the marker). `f` is taken by value so
    /// that the per-piece work compiles into the loop.
    #[inline(always)]
    pub(super) fn pieces<F: FnMut(usize, usize)>(&self, text: &[u8], mut f: F) {
        let mut start = 0;
        // The answers of 64 pairs gathered as the bits of one word by a loop
        // with no branch, then one step per cut: a test and a branch per
        // pair follows the text, and took more than half of a token's missed
        // branches on text read a second time (counted).
        let mut tested = 0;
        while tested + 1 < text.len() {
            let rest = &text[tested..];
            let bridged = match rest.first_chunk::<{ u64::BITS as usize + 1 }>() {
                Some(block) => self.bridged_bits(block.array_windows()),
                // The bits past the last pair are no cuts.
                None => self.bridged_bits(rest.array_windows()) | (u64::MAX << (rest.len() - 1)),
            };
            let mut cuts = !bridged;
            while cuts != 0 {
                let at = tested + 1 + cuts.trailing_zeros() as usize;
                f(start, at);
                start = at;
                cuts &= cuts - 1;
            }
            tested += u64::BITS as usize;
        }
        if start < text.len() {
            f(start, text.len());
        }
    }

    /// The table's answers for up to 64 adjacent pairs as the bits of a
    /// word, the first pair's lowest.
    #[inline(always)]
    fn bridged_bits<'t>(&self, pairs: impl Iterator<Item = &'t [u8; 2]>) -> u64 {
        let mut bits = 0;
        for (bit, pair) in pairs.enumerate() {
            bits |= u64::from(self.bridge[pair_entry(*pair)]) << bit;
        }
        bits
    }

    /// Whether the raw text is cut at `p` (past its first byte, before its
    /// end): the bytes either side of it are not bridged.
    pub(super) fn cuts_at(&self, bytes: &[u8], p: usize) -> bool {
        !self.bridged(bytes[p - 1], bytes[p])
    }

    /// Appends the ids `piece` (normalized text) merges to: its initial
    /// symbols as the model's `merge_word` makes them, a character's token,
    /// else its bytes' tokens, written into `symbols` (a scratch list of the
    /// thread), then merged over the table. Out of line: the load's seed
    /// calls it from a closure that every family's load runs, and the body
    /// is not compiled into that closure.
    #[inline(never)]
    pub(super) fn merge(&self, piece: &str, symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        self.merge_chars(piece.chars(), symbols, ids);
    }

    /// [`Self::merge`] of a raw piece (valid UTF-8). Resolves ASCII bytes
    /// (including spaces mapped to the word marker) through `raw_ascii` and
    /// non-ASCII scalars through `beyond`. Out of line so cold merges stay
    /// out of the cache-hit path.
    #[inline(never)]
    pub(super) fn merge_raw(&self, piece: &str, symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        if piece.is_ascii() {
            self.merge_raw_ascii(piece.as_bytes(), symbols, ids);
            return;
        }
        self.merge_raw_str(piece, symbols, ids);
    }

    /// [`Self::merge_raw`] from raw piece bytes (such as bytes unpacked from a
    /// [`ShortPieceKey`]). Avoids UTF-8 validation on ASCII pieces.
    #[inline(never)]
    pub(super) fn merge_raw_bytes(&self, piece: &[u8], symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        if piece.is_ascii() {
            self.merge_raw_ascii(piece, symbols, ids);
            return;
        }
        let raw = String::from_utf8_lossy(piece);
        self.merge_raw_str(&raw, symbols, ids);
    }

    #[inline(always)]
    fn merge_raw_ascii(&self, bytes: &[u8], symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        if self.raw_ascii[usize::from(b' ')] == NO_ID {
            symbols.clear();
            for &b in bytes {
                let id = self.raw_ascii[usize::from(b)];
                if id == NO_ID {
                    for byte in MARKER_BYTES {
                        symbols.push(self.merges.byte_id(byte));
                    }
                } else {
                    symbols.push(id);
                }
            }
        } else {
            if bytes.len() <= STACK_SYMBOLS {
                let mut buf = [0u32; STACK_SYMBOLS];
                for (slot, &b) in buf.iter_mut().zip(bytes) {
                    *slot = self.raw_ascii[usize::from(b)];
                }
                self.merges.merge_symbols(&buf[..bytes.len()], ids);
                return;
            }
            symbols.clear();
            symbols.extend(bytes.iter().map(|&b| self.raw_ascii[usize::from(b)]));
        }
        self.merges.merge_symbols(symbols, ids);
        if symbols.capacity() > MERGE_SCRATCH_SYMBOLS {
            symbols.clear();
            symbols.shrink_to(MERGE_SCRATCH_SYMBOLS);
        }
    }

    #[inline(always)]
    fn merge_raw_str(&self, piece: &str, symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        if piece.len() <= STACK_SYMBOLS && self.raw_ascii[usize::from(b' ')] != NO_ID {
            let mut buf = [0u32; STACK_SYMBOLS];
            let mut n = 0usize;
            for c in piece.chars() {
                let code = u32::from(c);
                if code < 128 {
                    buf[n] = self.raw_ascii[code as usize];
                    n += 1;
                    continue;
                }
                let id = self.beyond.get(code);
                if id != NO_ID {
                    buf[n] = id;
                    n += 1;
                    continue;
                }
                let mut utf8 = [0u8; 4];
                for &byte in c.encode_utf8(&mut utf8).as_bytes() {
                    debug_assert!(
                        !self.merges.lacks_a_token_for_byte(byte),
                        "a byte without a token reached the fallback: {byte:#04x} in {c:?}"
                    );
                    buf[n] = self.merges.byte_id(byte);
                    n += 1;
                }
            }
            self.merges.merge_symbols(&buf[..n], ids);
            return;
        }
        symbols.clear();
        for c in piece.chars() {
            let code = u32::from(c);
            if code < 128 {
                let id = self.raw_ascii[code as usize];
                if id == NO_ID {
                    for byte in MARKER_BYTES {
                        symbols.push(self.merges.byte_id(byte));
                    }
                } else {
                    symbols.push(id);
                }
                continue;
            }
            let id = self.beyond.get(code);
            if id != NO_ID {
                symbols.push(id);
                continue;
            }
            let mut utf8 = [0u8; 4];
            for &byte in c.encode_utf8(&mut utf8).as_bytes() {
                debug_assert!(
                    !self.merges.lacks_a_token_for_byte(byte),
                    "a byte without a token reached the fallback: {byte:#04x} in {c:?}"
                );
                symbols.push(self.merges.byte_id(byte));
            }
        }
        self.merges.merge_symbols(symbols, ids);
        if symbols.capacity() > MERGE_SCRATCH_SYMBOLS {
            symbols.clear();
            symbols.shrink_to(MERGE_SCRATCH_SYMBOLS);
        }
    }

    /// The body of [`Self::merge`] and [`Self::merge_raw`], over the
    /// characters of a piece in the vocabulary's form.
    #[inline(always)]
    fn merge_chars(
        &self,
        chars: impl Iterator<Item = char>,
        symbols: &mut Vec<u32>,
        ids: &mut Vec<u32>,
    ) {
        symbols.clear();
        for c in chars {
            let id = self.char_id(c);
            if id != NO_ID {
                symbols.push(id);
                continue;
            }
            let mut utf8 = [0u8; 4];
            for &byte in c.encode_utf8(&mut utf8).as_bytes() {
                // The construction declines a missing byte the fallback
                // could reach (see `from_model`): one spelled here has a
                // token.
                debug_assert!(
                    !self.merges.lacks_a_token_for_byte(byte),
                    "a byte without a token reached the fallback: {byte:#04x} in {c:?}"
                );
                symbols.push(self.merges.byte_id(byte));
            }
        }
        self.merges.merge_symbols(symbols, ids);
        if symbols.capacity() > MERGE_SCRATCH_SYMBOLS {
            symbols.clear();
            symbols.shrink_to(MERGE_SCRATCH_SYMBOLS);
        }
    }
}

/// Whether `token` is one of the 256 `<0xHH>` byte tokens.
fn is_byte_token(token: &str) -> bool {
    token.len() == 6
        && token.starts_with("<0x")
        && token.ends_with('>')
        && token[3..5]
            .bytes()
            .all(|digit| digit.is_ascii_digit() || (b'A'..=b'F').contains(&digit))
}

/// Whether `byte` continues a UTF-8 character (no cut goes before it).
#[inline(always)]
fn is_continuation(byte: u8) -> bool {
    (0x80..0xC0).contains(&byte)
}

/// The entry of a pair of adjacent bytes in a bridge table: the pair as the
/// text holds it, read as one little-endian number, so the walk over a text
/// tests each pair with one load.
#[inline(always)]
fn pair_entry(pair: [u8; 2]) -> usize {
    usize::from(u16::from_le_bytes(pair))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_is_keyed_by_its_raw_form_and_one_with_a_space_of_its_own_has_none() {
        assert_eq!(
            CharSymbols::entry_key("\u{2581}the"),
            ShortPieceKey::of(b" the")
        );
        assert_eq!(
            CharSymbols::entry_key("\u{2581}the\u{2581}"),
            ShortPieceKey::of(b" the ")
        );
        assert_eq!(CharSymbols::entry_key("the"), ShortPieceKey::of(b"the"));
        assert_eq!(CharSymbols::entry_key(" the"), None);
        assert_eq!(CharSymbols::entry_key(&"\u{2581}".repeat(16)), None);
        assert!(CharSymbols::entry_key(&"\u{2581}".repeat(15)).is_some());
    }

    /// `char_tokens` yields the exact ids of the vocabulary's single-character
    /// tokens (ASCII and beyond, no byte tokens, no multi-character tokens, no
    /// shifted ids), and the walk with those leaves proves whole multi-character
    /// entries over both ASCII and non-ASCII characters without proving a
    /// non-whole entry whose id sits right after a leaf's id.
    #[test]
    fn char_tokens_are_the_exact_character_ids_and_shifted_ids_are_not_proven() {
        use tokenizers::models::bpe::{Merges, Vocab, BPE};

        let mut vocab = Vocab::default();
        let mut add = |token: String| -> u32 {
            let id = vocab.len() as u32;
            vocab.entry(token).or_insert(id);
            id
        };
        add("<unk>".to_owned());
        for byte in 0..=255u8 {
            add(format!("<0x{byte:02X}>"));
        }
        // Single-character tokens interleaved with non-whole multi-character
        // entries placed at `leaf_id + 1` so shifting leaf ids by one would
        // mark a non-whole entry as a leaf.
        let a = add("a".to_owned());
        let b = add("b".to_owned());
        let c = add("c".to_owned());
        let d = add("d".to_owned());
        let abcd = add("abcd".to_owned());
        assert_eq!(abcd, d + 1);
        let e_acute = add("é".to_owned());
        let bad_after_non_ascii = add("bad1".to_owned());
        assert_eq!(bad_after_non_ascii, e_acute + 1);
        let han = add("漢".to_owned());
        let marker = add(WORD_MARKER.to_string());
        let bc = add("bc".to_owned());
        let _ab = add("ab".to_owned());
        let _cd = add("cd".to_owned());
        let a_e = add("aé".to_owned());
        let e_han = add("é漢".to_owned());
        let m_a = add(format!("{WORD_MARKER}a"));

        // `(b, c)` ranks before `(a, b)` and `(c, d)`, so `"abcd"` merges to
        // `a bc d` rather than whole; `"aé"`, `"é漢"` and `"\u{2581}a"` merge whole.
        let merge_list = [
            ("b", "c"),
            ("a", "b"),
            ("c", "d"),
            ("ab", "cd"),
            ("a", "é"),
            ("é", "漢"),
            ("\u{2581}", "a"),
        ];
        let pairs: Vec<[u32; 3]> = merge_list
            .iter()
            .map(|&(l, r)| [vocab[l], vocab[r], vocab[&format!("{l}{r}")]])
            .collect();
        let merges: Merges = merge_list
            .iter()
            .map(|&(l, r)| (l.to_owned(), r.to_owned()))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .byte_fallback(true)
            .unk_token("<unk>".to_owned())
            .build()
            .expect("a byte-fallback BPE");
        let size = bpe.get_vocab_size();
        let model = ModelWrapper::BPE(bpe);
        let chars =
            CharSymbols::from_model(&model, Marker::Never, None).expect("the sentencepiece path");

        let mut got: Vec<u32> = chars.char_tokens().collect();
        got.sort_unstable();
        let mut expected = vec![a, b, c, d, e_acute, han, marker];
        expected.sort_unstable();
        assert_eq!(got, expected, "exact set of single-character leaf ids");

        let proven = chars
            .table()
            .tokens_merged_whole(&pairs, size, chars.char_tokens());
        for (name, id) in [("bc", bc), ("aé", a_e), ("é漢", e_han), ("\u{2581}a", m_a)] {
            assert!(proven.holds(id), "{name} should be proven whole");
        }
        assert!(
            !proven.holds(abcd),
            "non-whole entry at leaf_id + 1 must not be proven"
        );
        assert!(
            !proven.holds(bad_after_non_ascii),
            "unmerged entry after non-ASCII leaf must not be proven"
        );
        let (mut symbols, mut ids) = (Vec::new(), Vec::new());
        chars.merge("abcd", &mut symbols, &mut ids);
        assert_eq!(ids, [a, bc, d]);
    }
}
