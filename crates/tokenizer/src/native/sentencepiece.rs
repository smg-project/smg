//! A sentencepiece-style vocabulary with byte fallback on the native encode path (Gemma, Llama 2
//! and their kin). Such a vocabulary has no `ByteLevel` stage: the spaces of the text become the
//! word marker U+2581 (a `Replace` normalizer, alone or after a `Prepend` normalizer that puts the
//! marker before every text between added tokens, or the `Metaspace` pre-tokenizer of the Llama
//! class, which also prepends the marker by its scheme). The text between two added tokens is one
//! word of the model, and the model's `merge_word` makes a symbol of each character the vocabulary
//! has and of each byte (`<0xHH>`) of one it has not, then merges.
//!
//! This module gives that word pieces:
//! - A cut between two adjacent bytes that no vocabulary token holds adjacent can never be crossed
//!   by a merge (a merge's product is a vocabulary token, and it would hold the pair), so the
//!   pieces merge on their own to the ids of the whole; the piece cache, the seed and the merge
//!   table of the byte-level path serve them.
//! - The byte tokens take no part in any merge (a vocabulary with a token that spells one inside
//!   it is declined), so the cuts are read from the bytes of the tokens' own text.
//! - The scan runs over the raw text, a space standing for the marker (the bridge table is built
//!   in that form). A piece is keyed in the caches by its raw bytes, so a hit reads the text once
//!   and copies nothing; a piece met for the first time is merged from its raw text too.

use tokenizers::{models::ModelWrapper, Model};

use super::{
    merge::{ByteTokens, MergeTable},
    short_pieces::{ShortPieceKey, SHORT_PIECE_MAX_BYTES},
};
use crate::{
    encode_path::Declined,
    word_cache::{entries_of, ModelView, ReadBpe},
};

/// The word marker of a sentencepiece vocabulary.
pub(super) const WORD_MARKER: char = '\u{2581}';
const MARKER_BYTES: [u8; 3] = [0xE2, 0x96, 0x81];
/// No token for the character.
const NO_ID: u32 = u32::MAX;
/// Entries of the bridge table: one byte per pair of bytes, 64 KiB. Against a bit per pair (8 KiB)
/// the gather in [`CharSymbols::pieces`] ran 15 to 21 % fewer instructions a token (counted).
const BRIDGE_PAIRS: usize = 256 * 256;
/// Stack symbols for an all-ASCII raw piece of at most this many bytes when the marker has a
/// token; a piece with a byte beyond ASCII moves to the scratch vector at that byte.
const STACK_SYMBOLS: usize = 32;
/// Symbols the thread's scratch list keeps between merges, 16 KiB: a list grown past this is
/// shrunk back after the merge, so a thread holds this much, not its longest piece.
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
    /// Before every text between added tokens, also one that starts with a space or the marker:
    /// the `Prepend` normalizer (`Metaspace` skips one that starts with the marker).
    Every,
}

/// Flat open-addressed `(code << 32) | id` table for single-character tokens
/// beyond ASCII (`EMPTY = u64::MAX`, load at most 2/3). Every Unicode scalar
/// fits below `u32::MAX`, so no live entry collides with `EMPTY`.
struct BeyondTable {
    slots: Box<[u64]>,
    len: usize,
    shift: u32,
}

impl BeyondTable {
    const EMPTY: u64 = u64::MAX;

    fn new() -> Self {
        Self {
            slots: Box::default(),
            len: 0,
            shift: 0,
        }
    }

    fn insert(&mut self, code: u32, id: u32) {
        if self.slots.is_empty() || (self.len + 1) * 3 > self.slots.len() * 2 {
            let new_cap = (self.slots.len() * 2).max(16);
            self.grow(new_cap);
        }
        let mask = self.slots.len() - 1;
        let mut at = ((code.wrapping_mul(0x9E37_79B1) >> self.shift) as usize) & mask;
        loop {
            let cur = self.slots[at];
            if cur == Self::EMPTY {
                self.slots[at] = (u64::from(code) << 32) | u64::from(id);
                self.len += 1;
                return;
            }
            if (cur >> 32) as u32 == code {
                self.slots[at] = (u64::from(code) << 32) | u64::from(id);
                return;
            }
            at = (at + 1) & mask;
        }
    }

    fn grow(&mut self, new_cap: usize) {
        let mask = new_cap - 1;
        let shift = u32::BITS - new_cap.trailing_zeros();
        let mut next = vec![Self::EMPTY; new_cap].into_boxed_slice();
        for &entry in &self.slots {
            if entry == Self::EMPTY {
                continue;
            }
            let code = (entry >> 32) as u32;
            let mut at = ((code.wrapping_mul(0x9E37_79B1) >> shift) as usize) & mask;
            while next[at] != Self::EMPTY {
                at = (at + 1) & mask;
            }
            next[at] = entry;
        }
        self.slots = next;
        self.shift = shift;
    }

    #[cfg(test)]
    fn from_pairs(pairs: &[(u32, u32)]) -> Self {
        let cap = (pairs.len() + pairs.len() / 2 + 1)
            .next_power_of_two()
            .max(16);
        let mut table = Self::new();
        table.grow(cap);
        for &(code, id) in pairs {
            table.insert(code, id);
        }
        table
    }

    #[inline(always)]
    fn get(&self, code: u32) -> u32 {
        let len = self.slots.len();
        if len == 0 {
            return NO_ID;
        }
        let mask = len - 1;
        let mut at = ((code.wrapping_mul(0x9E37_79B1) >> self.shift) as usize) & mask;
        loop {
            let cur = self.slots[at];
            if (cur >> 32) as u32 == code {
                return cur as u32;
            }
            if cur == Self::EMPTY {
                return NO_ID;
            }
            at = (at + 1) & mask;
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
    /// The token of each ASCII character, [`NO_ID`] for none.
    ascii: [u32; 128],
    /// Initial symbol of each raw ASCII byte: `b' '` the word marker's token ([`NO_ID`] if none),
    /// any other byte its character token, else its byte-fallback token.
    raw_ascii: [u32; 128],
    /// The token of each other character the vocabulary has, by scalar value.
    beyond: BeyondTable,
    /// No cut goes between the raw bytes `prev`, `cur` (`true` at [`pair_entry`]): a token holds
    /// them adjacent, or `cur` continues a UTF-8 character. See [`Self::bridge_raw_text`].
    bridge: Box<[bool; BRIDGE_PAIRS]>,
    marker: Marker,
    /// The model's merges over its own ids.
    merges: MergeTable,
}

impl CharSymbols {
    /// The tables of `model`'s vocabulary (a BPE with byte fallback), or why it declines:
    /// - `ignore_merges` (it looks the whole text up, which pieces cannot);
    /// - merges the table cannot stand in for (its own declines, with the `<0xHH>` byte spelling);
    /// - a byte token missing for a byte the fallback could reach: any byte beyond ASCII (it may
    ///   lie inside a character that is no token) or an ASCII byte whose character is no token;
    /// - a token that spells a byte token inside it (a merge could then cross a cut).
    ///
    /// `read` is what the file's one-pass read saw of the model: the merge table takes the merges
    /// from it, and the entries are read by id when it says the ids are the range of the
    /// vocabulary (else through the vocabulary map); `None` for a model built in memory.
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
            ascii: [NO_ID; 128],
            raw_ascii: [NO_ID; 128],
            beyond: BeyondTable::new(),
            bridge: Box::new([false; BRIDGE_PAIRS]),
            marker,
            merges,
        };
        for (id, token) in entries_of(bpe, read) {
            symbols.read_token(token.as_ref(), id)?;
        }
        // The fallback spells the bytes of a character that is no token, so an ASCII byte whose
        // character is a token is never reached (a character beyond ASCII holds no ASCII byte);
        // any other missing byte could be, and declines.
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
    fn read_token(&mut self, token: &str, id: u32) -> Result<(), Declined> {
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
                self.beyond.insert(code, id);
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
        if entry.len() > SHORT_PIECE_MAX_BYTES * WORD_MARKER.len_utf8() || entry.contains(' ') {
            return None;
        }
        let Some((first, rest)) = entry.split_once(WORD_MARKER) else {
            return ShortPieceKey::of(entry.as_bytes());
        };
        let mut buf = [0u8; SHORT_PIECE_MAX_BYTES];
        buf.get_mut(..first.len())?
            .copy_from_slice(first.as_bytes());
        let mut n = first.len();
        for part in rest.split(WORD_MARKER) {
            let end = n + 1 + part.len();
            let dst = buf.get_mut(n..end)?;
            dst[0] = b' ';
            dst[1..].copy_from_slice(part.as_bytes());
            n = end;
        }
        ShortPieceKey::of(&buf[..n])
    }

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

    /// Whether no cut goes between the raw bytes `prev` and `cur` (see `bridge`).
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
        // The answers of 64 pairs are gathered as the bits of one word by a loop with no branch,
        // then one step per cut: a test and a branch per pair took more than half of a token's
        // missed branches on text read a second time (counted).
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
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return;
        }
        if self.raw_ascii[usize::from(b' ')] == NO_ID {
            self.merge_raw_no_marker(piece, symbols, ids);
            return;
        }
        // Decide before any stack buffer exists: a piece starting with a non-ASCII byte (or a
        // space before one, the common SentencePiece word shape) goes straight to the scratch
        // vector, with no stack buffer and no separate `is_ascii` scan.
        if bytes[0] < 0x80 && (bytes.len() == 1 || bytes[1] < 0x80) {
            if bytes.len() <= STACK_SYMBOLS {
                self.merge_raw_ascii_or_mixed_stack(piece, symbols, ids);
            } else {
                self.merge_raw_ascii_or_mixed_vec(piece, symbols, ids);
            }
            return;
        }
        self.merge_raw_non_ascii(piece, symbols, ids);
    }

    /// [`Self::merge_raw`] from raw piece bytes (such as bytes unpacked from a
    /// [`ShortPieceKey`]). Avoids UTF-8 validation on ASCII pieces.
    #[inline(never)]
    pub(super) fn merge_raw_bytes(&self, piece: &[u8], symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if self.raw_ascii[usize::from(b' ')] == NO_ID {
            let raw = String::from_utf8_lossy(piece);
            self.merge_raw_no_marker(&raw, symbols, ids);
            return;
        }
        if piece[0] < 0x80 && (piece.len() == 1 || piece[1] < 0x80) {
            if piece.len() <= STACK_SYMBOLS {
                self.merge_raw_bytes_stack(piece, symbols, ids);
                return;
            }
            if piece.is_ascii() {
                symbols.clear();
                symbols.extend(piece.iter().map(|&b| self.raw_ascii[usize::from(b)]));
                self.finish_symbols(symbols, ids);
                return;
            }
        }
        let raw = String::from_utf8_lossy(piece);
        self.merge_raw_non_ascii(&raw, symbols, ids);
    }

    #[inline(never)]
    fn merge_raw_ascii_or_mixed_stack(
        &self,
        piece: &str,
        symbols: &mut Vec<u32>,
        ids: &mut Vec<u32>,
    ) {
        let bytes = piece.as_bytes();
        let mut buf = [0u32; STACK_SYMBOLS];
        for (i, (slot, &b)) in buf.iter_mut().zip(bytes).enumerate() {
            if b >= 0x80 {
                symbols.clear();
                symbols.extend_from_slice(&buf[..i]);
                self.push_non_ascii(&piece[i..], symbols);
                self.finish_symbols(symbols, ids);
                return;
            }
            *slot = self.raw_ascii[usize::from(b)];
        }
        self.merges.merge_symbols(&buf[..bytes.len()], ids);
    }

    #[inline(never)]
    fn merge_raw_bytes_stack(&self, piece: &[u8], symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        let mut buf = [0u32; STACK_SYMBOLS];
        for (i, (slot, &b)) in buf.iter_mut().zip(piece).enumerate() {
            if b >= 0x80 {
                symbols.clear();
                symbols.extend_from_slice(&buf[..i]);
                let tail = String::from_utf8_lossy(&piece[i..]);
                self.push_non_ascii(&tail, symbols);
                self.finish_symbols(symbols, ids);
                return;
            }
            *slot = self.raw_ascii[usize::from(b)];
        }
        self.merges.merge_symbols(&buf[..piece.len()], ids);
    }

    #[inline(never)]
    fn merge_raw_ascii_or_mixed_vec(
        &self,
        piece: &str,
        symbols: &mut Vec<u32>,
        ids: &mut Vec<u32>,
    ) {
        let bytes = piece.as_bytes();
        symbols.clear();
        for (i, &b) in bytes.iter().enumerate() {
            if b >= 0x80 {
                self.push_non_ascii(&piece[i..], symbols);
                break;
            }
            symbols.push(self.raw_ascii[usize::from(b)]);
        }
        self.finish_symbols(symbols, ids);
    }

    #[inline(never)]
    fn merge_raw_non_ascii(&self, piece: &str, symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        symbols.clear();
        self.push_non_ascii(piece, symbols);
        self.finish_symbols(symbols, ids);
    }

    #[inline(always)]
    fn push_non_ascii(&self, piece: &str, symbols: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        let mut chars = piece.chars();
        let mut start = 0usize;
        while let Some(c) = chars.next() {
            let end = bytes.len() - chars.as_str().len();
            let code = u32::from(c);
            if code < 128 {
                symbols.push(self.raw_ascii[code as usize]);
            } else {
                let id = self.beyond.get(code);
                if id != NO_ID {
                    symbols.push(id);
                } else if let Some(raw) = bytes.get(start..end) {
                    for &byte in raw {
                        debug_assert!(
                            !self.merges.lacks_a_token_for_byte(byte),
                            "a byte without a token reached the fallback: {byte:#04x} in {c:?}"
                        );
                        symbols.push(self.merges.byte_id(byte));
                    }
                }
            }
            start = end;
        }
    }

    // Kept apart from `Self::merge_chars`: delegating through it probes `beyond` and runs
    // `encode_utf8` for every space, adding +0.97 insns/tok (+0.59 %) on 256 B and +2.77 (+2.73 %)
    // on 2 KB cold encodes of a no-marker `llama-2` vocabulary. Held equal to `push_non_ascii` and
    // `merge_chars` by `all_three_fallback_loops_agree_on_every_piece_class`.
    #[cold]
    #[inline(never)]
    fn merge_raw_no_marker(&self, piece: &str, symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        symbols.clear();
        let mut chars = piece.chars();
        let mut start = 0usize;
        while let Some(c) = chars.next() {
            let end = bytes.len() - chars.as_str().len();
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
            } else {
                let id = self.beyond.get(code);
                if id != NO_ID {
                    symbols.push(id);
                } else if let Some(raw) = bytes.get(start..end) {
                    for &byte in raw {
                        debug_assert!(
                            !self.merges.lacks_a_token_for_byte(byte),
                            "a byte without a token reached the fallback: {byte:#04x} in {c:?}"
                        );
                        symbols.push(self.merges.byte_id(byte));
                    }
                }
            }
            start = end;
        }
        self.finish_symbols(symbols, ids);
    }

    #[inline(always)]
    fn finish_symbols(&self, symbols: &mut Vec<u32>, ids: &mut Vec<u32>) {
        self.merges.merge_symbols(symbols, ids);
        if symbols.capacity() > MERGE_SCRATCH_SYMBOLS {
            symbols.clear();
            symbols.shrink_to(MERGE_SCRATCH_SYMBOLS);
        }
    }

    /// The body of [`Self::merge`], over the characters of a piece in the
    /// vocabulary's form.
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
                // `from_model` declines a missing byte the fallback could reach, so a byte
                // spelled here has a token.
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

    /// [`CharSymbols::entry_key`] matches `WORD_MARKER` to `' '` replacement across marker
    /// positions, 0/1/14/15/16/45/64 B edges, multi-byte boundaries, and 5k generated entries.
    #[test]
    fn an_entry_is_keyed_by_its_raw_form_and_one_with_a_space_of_its_own_has_none() {
        fn replaced_key(entry: &str) -> Option<ShortPieceKey> {
            if entry.contains(' ') {
                return None;
            }
            if entry.contains(WORD_MARKER) {
                ShortPieceKey::of(entry.replace(WORD_MARKER, " ").as_bytes())
            } else {
                ShortPieceKey::of(entry.as_bytes())
            }
        }

        let explicit = [
            String::new(),
            " ".to_owned(),
            "  ".to_owned(),
            " the".to_owned(),
            "\u{2581} ".to_owned(),
            " \u{2581}".to_owned(),
            "\u{2581}".to_owned(),
            "\u{2581}the".to_owned(),
            "a\u{2581}b".to_owned(),
            "the\u{2581}".to_owned(),
            "\u{2581}the\u{2581}".to_owned(),
            "a\u{2581}b\u{2581}c".to_owned(),
            format!("a{}{}", WORD_MARKER, "a".repeat(13)),
            format!("a{}{}", WORD_MARKER, "a".repeat(14)),
            "the".to_owned(),
            "a".to_owned(),
            "a".repeat(14),
            "a".repeat(15),
            "a".repeat(16),
            "a".repeat(64),
            format!("{}{}", WORD_MARKER, "a".repeat(13)),
            format!("{}{}", WORD_MARKER, "a".repeat(14)),
            format!("{}{}", WORD_MARKER, "a".repeat(15)),
            format!("{}{}", WORD_MARKER, "a".repeat(61)),
            format!("{}{}", "a".repeat(14), WORD_MARKER),
            format!("{}{}", "a".repeat(15), WORD_MARKER),
            format!("{}{}", "a".repeat(16), WORD_MARKER),
            "\u{2581}".repeat(14),
            "\u{2581}".repeat(15),
            "\u{2581}".repeat(16),
            format!("{}{}\u{00e9}", WORD_MARKER, "a".repeat(12)),
            format!("{}{}\u{00e9}", WORD_MARKER, "a".repeat(13)),
            format!("{}{}\u{4e2d}", WORD_MARKER, "a".repeat(11)),
            format!("{}{}\u{4e2d}", WORD_MARKER, "a".repeat(12)),
            format!("{}{}\u{1f600}", WORD_MARKER, "a".repeat(10)),
            format!("{}{}\u{1f600}", WORD_MARKER, "a".repeat(11)),
            format!("{}\u{00e9}", "a".repeat(13)),
            format!("{}\u{00e9}", "a".repeat(14)),
        ];
        for entry in &explicit {
            assert_eq!(
                CharSymbols::entry_key(entry),
                replaced_key(entry),
                "{entry:?}"
            );
        }
        assert_eq!(
            CharSymbols::entry_key("\u{2581}the"),
            ShortPieceKey::of(b" the")
        );
        assert_eq!(
            CharSymbols::entry_key("\u{2581}the\u{2581}"),
            ShortPieceKey::of(b" the ")
        );
        assert_eq!(CharSymbols::entry_key(" "), None);
        assert_eq!(CharSymbols::entry_key(&"\u{2581}".repeat(16)), None);
        assert!(CharSymbols::entry_key(&"\u{2581}".repeat(15)).is_some());
        assert!(
            CharSymbols::entry_key(&format!("a{}{}", WORD_MARKER, "a".repeat(13))).is_some()
        );
        assert_eq!(
            CharSymbols::entry_key(&format!("a{}{}", WORD_MARKER, "a".repeat(14))),
            None
        );

        let pieces = [
            "a",
            "xy",
            " ",
            "\u{2581}",
            "\u{00e9}",
            "\u{4e2d}",
            "\u{1f600}",
        ];
        let mut rng = 0x5EED_C0DE_1234_5678u64;
        for _ in 0..5_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let count = (rng as usize) % 24;
            let mut entry = String::new();
            for _ in 0..count {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                entry.push_str(pieces[(rng as usize) % pieces.len()]);
            }
            assert_eq!(
                CharSymbols::entry_key(&entry),
                replaced_key(&entry),
                "{entry:?}"
            );
        }
    }

    /// `char_tokens` yields exactly the single-character token ids; the walk with those leaves
    /// proves whole entries (ASCII or not), not a non-whole one whose id follows a leaf's.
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

    #[test]
    fn merge_raw_and_bytes_match_vocabulary_lookup_across_all_borders() {
        use tokenizers::{
            models::bpe::{Merges, Vocab, BPE},
            normalizers::Replace,
            AddedToken, Tokenizer as HfTokenizer,
        };

        use crate::{huggingface::HuggingFaceTokenizer, traits::Encoder};

        let build_vocab = |with_marker: bool| -> (Vocab, Merges) {
            let mut vocab = Vocab::default();
            let mut add = |token: &str| {
                let id = vocab.len() as u32;
                vocab.entry(token.to_owned()).or_insert(id);
            };
            add("<unk>");
            for byte in 0..=255u8 {
                add(&format!("<0x{byte:02X}>"));
            }
            // Literal ASCII space gets its own distinct id so reading spaces
            // from `ascii` instead of `raw_ascii` yields the wrong id.
            add(" ");
            for b in b'a'..=b'z' {
                add(&(b as char).to_string());
            }
            // Non-ASCII single-character tokens across 2-, 3-, and 4-byte UTF-8
            // (26 entries -> cap 64 in BeyondTable with multi-step probe chains).
            let non_ascii = [
                'é', 'è', 'ê', 'ñ', 'ß', 'Я', 'Ж', 'Ω', 'λ', 'ش', 'ع', 'א', '漢', '字', 'の', 'あ',
                '한', '글', 'क', 'ख', 'ก', 'ข', '€', '😀', '𐐷', '𝄞',
            ];
            for c in non_ascii {
                add(&c.to_string());
            }
            if with_marker {
                add(&WORD_MARKER.to_string());
            }
            let mut merge_list: Vec<(&str, &str)> = vec![
                ("a", "b"),
                ("c", "d"),
                ("é", "漢"),
                ("漢", "😀"),
                ("😀", "a"),
            ];
            if with_marker {
                merge_list.push(("\u{2581}", "a"));
                merge_list.push(("\u{2581}", "é"));
                merge_list.push(("\u{2581}", "漢"));
                merge_list.push(("\u{2581}", "😀"));
                merge_list.push(("\u{2581}", "\u{2581}"));
            }
            for &(l, r) in &merge_list {
                add(&format!("{l}{r}"));
            }
            let merges: Merges = merge_list
                .iter()
                .map(|&(l, r)| (l.to_owned(), r.to_owned()))
                .collect();
            (vocab, merges)
        };

        let reference_merge = |vocab: &Vocab, chars: &CharSymbols, piece: &str| -> Vec<u32> {
            let mut syms = Vec::new();
            for c in piece
                .chars()
                .map(|c| if c == ' ' { WORD_MARKER } else { c })
            {
                let s = c.to_string();
                if let Some(&id) = vocab.get(&s) {
                    syms.push(id);
                } else {
                    for &b in s.as_bytes() {
                        syms.push(vocab[&format!("<0x{b:02X}>")]);
                    }
                }
            }
            let mut ids = Vec::new();
            chars.table().merge_symbols(&syms, &mut ids);
            ids
        };

        for with_marker in [true, false] {
            let (vocab, merges) = build_vocab(with_marker);
            let bpe = BPE::builder()
                .vocab_and_merges(vocab.clone(), merges)
                .byte_fallback(true)
                .unk_token("<unk>".to_owned())
                .build()
                .expect("a byte-fallback BPE");
            let model = ModelWrapper::BPE(bpe);
            let chars = CharSymbols::from_model(&model, Marker::Never, None)
                .expect("the sentencepiece path");

            let mut cases: Vec<String> = vec![String::new(), " ".to_owned()];
            for &n in &[1usize, 2, 31, 32, 33, 4_096] {
                let sp = " ".repeat(n);
                cases.push(sp.clone());
                cases.push(format!("{sp}ab"));
                cases.push(format!("ab{sp}"));
                cases.push(format!("a{sp}b"));
            }
            for ch in [
                "é",
                "Я",
                "漢",
                "€",
                "\u{2581}",
                "😀",
                "𐐷",
                "\u{E000}",
                "\u{10FFFE}",
            ] {
                cases.push(format!("{ch} "));
                cases.push(format!(" {ch}"));
                cases.push(format!(" {ch} "));
                cases.push(format!("a{ch} b{ch}"));
            }
            // Exact stack-buffer border (31, 32, 33 symbols) for ASCII, spaces,
            // non-ASCII, and byte-fallback inputs (missing '!', '\x00', '\u{E000}').
            for &n in &[31usize, 32, 33] {
                cases.push("a".repeat(n));
                cases.push(format!(" {}", "a".repeat(n - 1)));
                cases.push("!".repeat(n));
                cases.push("\x00".repeat(n));
                cases.push("é".repeat(n));
                cases.push("漢".repeat(n));
                cases.push("😀".repeat(n));
                cases.push("\u{E000}".repeat(n));
                // Non-ASCII character straddling bytes 31..33
                cases.push(format!("{}é", "a".repeat(n - 2)));
                cases.push(format!("{}漢", "a".repeat(n - 3)));
                cases.push(format!("{}😀", "a".repeat(n - 4)));
                cases.push(format!("{}\u{E000}", "a".repeat(n - 3)));
            }
            // Every non-ASCII vocabulary token plus absent adjacent codepoints.
            for c in [
                'é', 'è', 'ê', 'ñ', 'ß', 'Я', 'Ж', 'Ω', 'λ', 'ش', 'ع', 'א', '漢', '字', 'の', 'あ',
                '한', '글', 'क', 'ख', 'ก', 'ข', '€', '😀', '𐐷', '𝄞',
            ] {
                cases.push(c.to_string());
                if let Some(next) = char::from_u32(u32::from(c) + 1) {
                    cases.push(format!(" {next} "));
                }
            }

            let mut scratch = Vec::new();
            for case in &cases {
                let expected = reference_merge(&vocab, &chars, case);
                let mut got_str = Vec::new();
                chars.merge_raw(case, &mut scratch, &mut got_str);
                assert_eq!(
                    got_str, expected,
                    "merge_raw mismatch (with_marker={with_marker}) on {case:?}"
                );
                let mut got_bytes = Vec::new();
                chars.merge_raw_bytes(case.as_bytes(), &mut scratch, &mut got_bytes);
                assert_eq!(
                    got_bytes, expected,
                    "merge_raw_bytes mismatch (with_marker={with_marker}) on {case:?}"
                );
            }

            // Malformed UTF-8 bytes fall back to lossy decoding safely.
            for bad in [
                &[0x80u8][..],
                &[b' ', 0xFF, b'a'][..],
                &[0xC2, b'a'][..],
                &[0xE2, 0x96][..],
            ] {
                let lossy = String::from_utf8_lossy(bad);
                let expected = reference_merge(&vocab, &chars, &lossy);
                let mut got = Vec::new();
                chars.merge_raw_bytes(bad, &mut scratch, &mut got);
                assert_eq!(
                    got, expected,
                    "merge_raw_bytes malformed fallback mismatch on {bad:?}"
                );
            }
        }

        // User-defined and added tokens beside spaces match HuggingFace end-to-end.
        let (vocab, merges) = build_vocab(true);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .byte_fallback(true)
            .unk_token("<unk>".to_owned())
            .build()
            .expect("a byte-fallback BPE");
        let mut hf = HfTokenizer::new(bpe);
        hf.with_normalizer(Some(Replace::new(" ", "\u{2581}").expect("replace")))
            .expect("normalizer");
        hf.add_tokens([AddedToken::from("<user>", false)])
            .expect("added token");
        hf.add_special_tokens([AddedToken::from("<|bos|>", true)])
            .expect("special token");
        let native = HuggingFaceTokenizer::from_tokenizer(hf.clone());
        crate::native::NativeEncoder::from_tokenizer(&hf).expect("native sentencepiece encoder");
        #[cfg(not(feature = "tokenizers-v1"))]
        assert_eq!(native.encode_path(), crate::encode_path::EncodePath::Native);
        for text in [
            "",
            " ",
            " <user> ",
            "<|bos|> ab <user> é 漢 😀",
            &format!(
                "{}<user>{}<|bos|>{}",
                " ".repeat(31),
                " ".repeat(32),
                " ".repeat(33)
            ),
        ] {
            let got = native
                .encode(text, false)
                .expect("native encode")
                .into_token_ids();
            let exp = hf.encode(text, false).expect("hf encode");
            assert_eq!(
                got.as_slice(),
                exp.get_ids(),
                "added-token mismatch on {text:?}"
            );
        }
    }

    #[test]
    fn beyond_table_wrap_collisions_borders_and_raw_ascii_extremes() {
        use tokenizers::models::bpe::{Merges, Vocab, BPE};

        let slot_of = |code: u32, shift: u32| (code.wrapping_mul(0x9E37_79B1) >> shift) as usize;
        let find_codes_at = |target_slot: usize, shift: u32, count: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(count);
            for code in 0x0080u32..=0x0010_FFFF {
                if char::from_u32(code).is_some() && slot_of(code, shift) == target_slot {
                    out.push(code);
                    if out.len() == count {
                        break;
                    }
                }
            }
            assert_eq!(
                out.len(),
                count,
                "enough Unicode scalars hash to slot {target_slot}"
            );
            out
        };

        // 1. Smallest tables: 0 entries and 1 entry (cap = 16, mask = 15, shift = 28).
        let empty = BeyondTable::from_pairs(&[]);
        assert_eq!(empty.slots.len(), 16);
        assert_eq!(empty.shift, 28);
        assert_eq!(empty.bytes(), 16 * size_of::<u64>());
        assert_eq!(empty.values().count(), 0);
        assert_eq!(empty.get(0x0080), NO_ID);
        assert_eq!(empty.get(0x0010_FFFF), NO_ID);
        assert_eq!(empty.get(u32::from(WORD_MARKER)), NO_ID);

        let one = BeyondTable::from_pairs(&[(0x0080, 77)]);
        assert_eq!(one.slots.len(), 16);
        assert_eq!(one.get(0x0080), 77);
        assert_eq!(one.get(0x0081), NO_ID);
        assert_eq!(one.values().collect::<Vec<_>>(), [77]);

        // 2. Last-slot hit, wrap past last slot, and collision ending in last slot
        // (kills P1: `(at + 1) % self.mask` and `at == self.mask => NO_ID`).
        let shift = 28u32;
        let last_slot = 15usize;
        let pen_slot = 14usize;
        let at_last = find_codes_at(last_slot, shift, 4);
        let at_pen = find_codes_at(pen_slot, shift, 3);

        // (a) Probe starts at last slot (15), hits in 15, and wraps through 0 and 1.
        let wrap_pairs = [(at_last[0], 101), (at_last[1], 102), (at_last[2], 103)];
        let wrap_tbl = BeyondTable::from_pairs(&wrap_pairs);
        assert_eq!(wrap_tbl.slots.len() - 1, last_slot);
        assert_eq!(
            wrap_tbl.slots[last_slot],
            (u64::from(at_last[0]) << 32) | 101
        );
        assert_eq!(wrap_tbl.slots[0], (u64::from(at_last[1]) << 32) | 102);
        assert_eq!(wrap_tbl.slots[1], (u64::from(at_last[2]) << 32) | 103);
        for &(code, id) in &wrap_pairs {
            assert_eq!(wrap_tbl.get(code), id, "wrap lookup failed for {code:#x}");
        }
        assert_eq!(
            wrap_tbl.get(at_last[3]),
            NO_ID,
            "miss starting at last slot"
        );

        // (b) Probe starts at penultimate slot (14) and ends in last slot (15).
        let end_last = BeyondTable::from_pairs(&[(at_pen[0], 201), (at_pen[1], 202)]);
        assert_eq!(end_last.slots[pen_slot], (u64::from(at_pen[0]) << 32) | 201);
        assert_eq!(
            end_last.slots[last_slot],
            (u64::from(at_pen[1]) << 32) | 202
        );
        assert_eq!(end_last.get(at_pen[0]), 201);
        assert_eq!(end_last.get(at_pen[1]), 202);
        assert_eq!(end_last.get(at_pen[2]), NO_ID);

        // 3. Full collision run (10 keys in a 16-slot table) wrapping from 14 through 15..7.
        let run11 = find_codes_at(pen_slot, shift, 11);
        let run_pairs: Vec<(u32, u32)> = run11[..10]
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, 300 + i as u32))
            .collect();
        let run_tbl = BeyondTable::from_pairs(&run_pairs);
        assert_eq!(run_tbl.slots.len(), 16);
        for &(code, id) in &run_pairs {
            assert_eq!(run_tbl.get(code), id, "collision run hit for {code:#x}");
        }
        assert_eq!(run_tbl.get(run11[10]), NO_ID, "collision run miss");
        assert_eq!(run_tbl.values().count(), 10);

        // 4. Duplicate key overwrite, boundary scalars U+0080 / U+FFFF / U+10FFFF,
        // and low-bit / high-id values near EMPTY (u64::MAX), including a colliding
        // entry whose low 32 bits equal u32::MAX - 1 / u32::MAX so a probe must step
        // past it without treating its low bits as EMPTY.
        let border_pairs = [
            (0x0080, 10),
            (0x0080, 0),                 // overwrite with id 0
            (0x0000_FFFF, u32::MAX - 1), // key matches EMPTY low 16 bits, id = u32::MAX - 1
            (0x0010_FFFF, 0x7FFF_FFFF),  // max Unicode scalar
            (at_pen[0], u32::MAX - 1),   // collides with at_pen[1], high low-32-bit payload
            (at_pen[1], 42),
        ];
        let border_tbl = BeyondTable::from_pairs(&border_pairs);
        assert_eq!(border_tbl.get(0x0080), 0);
        assert_eq!(border_tbl.get(0x0000_FFFF), u32::MAX - 1);
        assert_eq!(border_tbl.get(0x0010_FFFF), 0x7FFF_FFFF);
        assert_eq!(border_tbl.get(at_pen[0]), u32::MAX - 1);
        assert_eq!(border_tbl.get(at_pen[1]), 42);
        assert_eq!(border_tbl.get(0x0000_FFFE), NO_ID);
        assert_eq!(border_tbl.get(0x0010_FFFE), NO_ID);
        assert_eq!(border_tbl.values().count(), 5);

        // 5. All 128 raw_ascii bytes, U+0080 and U+10FFFF end-to-end through `from_model`,
        // `merge_raw` and `merge_raw_bytes`, with non-ASCII tokens in BeyondTable's last slot.
        let mut vocab = Vocab::default();
        let mut add = |token: &str| -> u32 {
            let id = vocab.len() as u32;
            vocab.entry(token.to_owned()).or_insert(id);
            id
        };
        add("<unk>");
        let mut byte_ids = [0u32; 256];
        for b in 0..=255u8 {
            byte_ids[usize::from(b)] = add(&format!("<0x{b:02X}>"));
        }
        // Present ASCII characters at exact 0x00, 0x20 (literal space), 'a', and 0x7F;
        // every other ASCII byte (0x01, '!', 0x7E, ...) must resolve via byte fallback.
        let nul_id = add("\x00");
        let lit_space_id = add(" ");
        let a_id = add("a");
        let del_id = add("\x7f");
        let marker_id = add(&WORD_MARKER.to_string());
        assert_ne!(lit_space_id, marker_id);

        // Place U+0080, U+FFFF, U+10FFFF, and the 3 last-slot colliding scalars
        // in the vocabulary (7 non-ASCII entries -> cap 16, mask 15, shift 28).
        let u80_id = add("\u{0080}");
        let uffff_id = add("\u{FFFF}");
        let umax_id = add("\u{10FFFF}");
        let last_ids: Vec<(char, u32)> = at_last[..3]
            .iter()
            .map(|&code| {
                let ch = char::from_u32(code).expect("valid scalar");
                (ch, add(&ch.to_string()))
            })
            .collect();
        let miss_last_ch = char::from_u32(at_last[3]).expect("valid scalar");

        let bpe = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".to_owned())
            .build()
            .expect("byte-fallback BPE");
        let model = ModelWrapper::BPE(bpe);
        let chars =
            CharSymbols::from_model(&model, Marker::Never, None).expect("sentencepiece path");
        assert_eq!(chars.beyond.slots.len() - 1, 15);

        let mut scratch = Vec::new();
        for b in 0..128u8 {
            let expected = match b {
                0x00 => nul_id,
                b' ' => marker_id,
                b'a' => a_id,
                0x7F => del_id,
                other => byte_ids[usize::from(other)],
            };
            let s = (b as char).to_string();
            let (mut g1, mut g2) = (Vec::new(), Vec::new());
            chars.merge_raw(&s, &mut scratch, &mut g1);
            chars.merge_raw_bytes(&[b], &mut scratch, &mut g2);
            assert_eq!(g1, [expected], "merge_raw ASCII byte {b:#04x}");
            assert_eq!(g2, [expected], "merge_raw_bytes ASCII byte {b:#04x}");
        }

        for &(ch, expected_id) in &[
            ('\u{0080}', u80_id),
            ('\u{FFFF}', uffff_id),
            ('\u{10FFFF}', umax_id),
            last_ids[0],
            last_ids[1],
            last_ids[2],
        ] {
            let piece = format!("\x7f {ch}\x00");
            let expected = [del_id, marker_id, expected_id, nul_id];
            let (mut g1, mut g2) = (Vec::new(), Vec::new());
            chars.merge_raw(&piece, &mut scratch, &mut g1);
            chars.merge_raw_bytes(piece.as_bytes(), &mut scratch, &mut g2);
            assert_eq!(g1, expected, "merge_raw border scalar {ch:?}");
            assert_eq!(g2, expected, "merge_raw_bytes border scalar {ch:?}");
        }

        // Absent scalar hashing to last slot falls back to its UTF-8 byte tokens.
        let mut utf8 = [0u8; 4];
        let miss_str = miss_last_ch.encode_utf8(&mut utf8);
        let expected_miss: Vec<u32> = miss_str
            .as_bytes()
            .iter()
            .map(|&b| byte_ids[usize::from(b)])
            .collect();
        let (mut g1, mut g2) = (Vec::new(), Vec::new());
        chars.merge_raw(miss_str, &mut scratch, &mut g1);
        chars.merge_raw_bytes(miss_str.as_bytes(), &mut scratch, &mut g2);
        assert_eq!(g1, expected_miss, "absent last-slot scalar merge_raw");
        assert_eq!(g2, expected_miss, "absent last-slot scalar merge_raw_bytes");
    }

    #[test]
    fn cjk_and_mixed_pieces_reaching_byte_fallback_match_library() {
        use tokenizers::{
            models::bpe::{Merges, Vocab, BPE},
            normalizers::Replace,
            Tokenizer as HfTokenizer,
        };

        use crate::{huggingface::HuggingFaceTokenizer, traits::Encoder};

        let mut vocab = Vocab::default();
        let mut add = |token: &str| {
            let id = vocab.len() as u32;
            vocab.entry(token.to_owned()).or_insert(id);
        };
        add("<unk>");
        for byte in 0..=255u8 {
            add(&format!("<0x{byte:02X}>"));
        }
        add(&WORD_MARKER.to_string());
        for b in b'a'..=b'z' {
            add(&(b as char).to_string());
        }
        // Only one CJK character ('中') is in the vocabulary; the remaining CJK,
        // Hangul, Thai, Devanagari, and emoji characters fall back to UTF-8 bytes.
        // Adding "ba" and "ab华" without merges keeps mixed pieces uncut across
        // `b|a` and `b|华`, reaching both `merge_raw_ascii_or_mixed_stack` (<= 32 B)
        // and `merge_raw_ascii_or_mixed_vec` (> 32 B) into `push_non_ascii`.
        add("中");
        add("ba");
        add("ab华");
        let merge_pairs = [("\u{2581}", "a"), ("a", "b")];
        for &(l, r) in &merge_pairs {
            add(&format!("{l}{r}"));
        }
        let merges: Merges = merge_pairs
            .iter()
            .map(|&(l, r)| (l.to_owned(), r.to_owned()))
            .collect();

        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .byte_fallback(true)
            .unk_token("<unk>".to_owned())
            .build()
            .expect("byte-fallback BPE");
        let mut hf = HfTokenizer::new(bpe);
        hf.with_normalizer(Some(Replace::new(" ", "\u{2581}").expect("replace")))
            .expect("normalizer");
        let direct = crate::native::NativeEncoder::from_tokenizer(&hf)
            .expect("native sentencepiece encoder");
        let chars = direct.chars.as_deref().expect("sentencepiece chars");
        let long_mixed = format!("{}华", "ab".repeat(18));
        assert!(long_mixed.len() > STACK_SYMBOLS);
        for uncut in ["ab华", long_mixed.as_str()] {
            assert!(
                (1..uncut.len()).all(|p| !chars.cuts_at(uncut.as_bytes(), p)),
                "mixed piece must stay uncut to reach push_non_ascii: {uncut:?}"
            );
        }
        let native = HuggingFaceTokenizer::from_tokenizer(hf.clone());
        #[cfg(not(feature = "tokenizers-v1"))]
        assert_eq!(native.encode_path(), crate::encode_path::EncodePath::Native);

        let mut cases: Vec<String> = vec![
            "华".to_owned(),
            "中".to_owned(),
            "中华人民共和国现代化".to_owned(),
            " 中华人民共和国现代化".to_owned(),
            "a华".to_owned(),
            "ab华".to_owned(),
            long_mixed,
            "abc中华人民共和国现代化".to_owned(),
            "华ab".to_owned(),
            "ab 华 cd 现代化".to_owned(),
            "한국어 ภาษาไทย हिन्दी 😀🚀".to_owned(),
            "ab한국어".to_owned(),
        ];
        for &n in &[1usize, 2, 8, 32, 33] {
            cases.push("华".repeat(n));
            cases.push(format!(" {}", "华".repeat(n)));
            cases.push(format!("ab{}", "华".repeat(n)));
        }
        for text in &cases {
            let exp = hf.encode(text.as_str(), false).expect("hf encode");
            let direct_got = direct
                .encode(Some(hf.get_model()), text, false)
                .expect("direct native encode");
            assert_eq!(
                direct_got.as_slice(),
                exp.get_ids(),
                "direct native byte-fallback mismatch on {text:?}"
            );
            let got = native
                .encode(text, false)
                .expect("native encode")
                .into_token_ids();
            assert_eq!(
                got.as_slice(),
                exp.get_ids(),
                "facade byte-fallback mismatch on {text:?}"
            );
        }
    }

    /// `merge_chars`, `push_non_ascii` and `merge_raw_no_marker` yield the same token ids across
    /// spaces, ASCII hits and misses, and 2/3/4-byte non-ASCII hits and byte-fallback misses.
    #[test]
    fn all_three_fallback_loops_agree_on_every_piece_class() {
        use tokenizers::models::bpe::{Merges, Vocab, BPE};

        let build = |with_marker: bool| -> CharSymbols {
            let mut vocab = Vocab::default();
            let mut add = |token: &str| {
                let id = vocab.len() as u32;
                vocab.entry(token.to_owned()).or_insert(id);
            };
            add("<unk>");
            for byte in 0..=255u8 {
                add(&format!("<0x{byte:02X}>"));
            }
            // Present ASCII subset ('a', 'b', literal ' '); '!' falls back to byte token.
            add(" ");
            add("a");
            add("b");
            // Present 2-, 3-, and 4-byte non-ASCII tokens; adjacent codepoints miss to bytes.
            for tok in ["é", "中", "😀"] {
                add(tok);
            }
            if with_marker {
                add(&WORD_MARKER.to_string());
            }
            let merge_pairs = [("a", "b"), ("é", "中"), ("中", "😀")];
            for &(l, r) in &merge_pairs {
                add(&format!("{l}{r}"));
            }
            let merges: Merges = merge_pairs
                .iter()
                .map(|&(l, r)| (l.to_owned(), r.to_owned()))
                .collect();
            let bpe = BPE::builder()
                .vocab_and_merges(vocab, merges)
                .byte_fallback(true)
                .unk_token("<unk>".to_owned())
                .build()
                .expect("byte-fallback BPE");
            let model = ModelWrapper::BPE(bpe);
            CharSymbols::from_model(&model, Marker::Never, None).expect("sentencepiece chars")
        };

        let long_ascii = "ab".repeat(20);
        let long_mixed = format!("{}华🚀!", "ab".repeat(20));
        let cases = [
            " ",
            " a!b ",
            "é中😀",
            " è华🚀 ",
            "abé中😀!è华🚀",
            " 中华人民共和国现代化",
            long_ascii.as_str(),
            long_mixed.as_str(),
        ];
        for with_marker in [true, false] {
            let chars = build(with_marker);
            let mut scratch = Vec::new();
            for piece in cases {
                let vocab_form = piece.replace(' ', &WORD_MARKER.to_string());
                let mut via_merge_chars = Vec::new();
                chars.merge(&vocab_form, &mut scratch, &mut via_merge_chars);

                let mut via_raw = Vec::new();
                chars.merge_raw(piece, &mut scratch, &mut via_raw);
                assert_eq!(
                    via_raw, via_merge_chars,
                    "merge_raw != merge_chars (with_marker={with_marker}) on {piece:?}"
                );

                let mut via_raw_bytes = Vec::new();
                chars.merge_raw_bytes(piece.as_bytes(), &mut scratch, &mut via_raw_bytes);
                assert_eq!(
                    via_raw_bytes, via_merge_chars,
                    "merge_raw_bytes != merge_chars (with_marker={with_marker}) on {piece:?}"
                );
            }
        }
    }
}
