//! Incremental detokenization for byte-level BPE vocabularies: each id's bytes are precomputed,
//! buffered, and emitted once their lossy decode no longer ends in U+FFFD.

use std::{
    borrow::Cow,
    hash::BuildHasher,
    ops::Range,
    sync::{Arc, LazyLock},
};

use anyhow::{anyhow, Result};
use rustc_hash::FxBuildHasher;
use tokenizers::{decoders::DecoderWrapper, Tokenizer as HfTokenizer};

use crate::{
    traits::{IncrementalDecoder, TokenIdType},
    word_cache::{decode_entries, Listing},
};

/// The 68 bytes that are not printable Latin-1 map to U+0100..=U+0143.
const ALPHABET_END: usize = 0x144;

/// GPT-2's `bytes_to_unicode`, inverted: byte value for each alphabet char.
/// Mirrors `tokenizers::pre_tokenizers::byte_level::bytes_char`.
static CHAR_BYTES: LazyLock<[Option<u8>; ALPHABET_END]> = LazyLock::new(|| {
    let mut table = [None; ALPHABET_END];
    let mut next_escape = 0x100u32;
    for byte in 0..=u8::MAX {
        let printable = (b'!'..=b'~').contains(&byte)
            || (0xA1..=0xAC).contains(&byte)
            || (0xAE..=0xFF).contains(&byte);
        let code = if printable {
            u32::from(byte)
        } else {
            next_escape += 1;
            next_escape - 1
        };
        table[code as usize] = Some(byte);
    }
    table
});

/// Ordered so `flag.wrapping_sub(TEXT) < fast_limit` tests eligibility, skip policy and empty
/// pending at once, and `flag >= SPECIAL_TEXT` catches specials and absent alike.
const OVERFLOW_BYTES: u8 = 0;
const OVERFLOW_TEXT: u8 = 1;
const BYTES: u8 = 2;
const TEXT: u8 = 3;
const SPECIAL_TEXT: u8 = 4;
const SPECIAL_BYTES: u8 = 5;
const OVERFLOW_SPECIAL_TEXT: u8 = 6;
const OVERFLOW_SPECIAL_BYTES: u8 = 7;
const ABSENT: u8 = 8;

const MAX_ENTRY_LEN: usize = 0xFF_FFFF;

#[inline(always)]
const fn active_limit(skip_special_tokens: bool) -> u8 {
    if skip_special_tokens {
        1
    } else {
        2
    }
}

/// Packed flags: bits 0..8 flag, 8..32 byte length, 32..64 store start (`start + len <= u32::MAX`);
/// for `OVERFLOW_*` flags bits 8..64 index [`ByteLevelTable::overflow`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct Entry(u64);

impl Entry {
    const ABSENT: Self = Self(ABSENT as u64);

    fn try_new(flag: u8, start: usize, end: usize) -> Option<Self> {
        let len = end.checked_sub(start)?;
        if u32::try_from(end).is_err() || len > MAX_ENTRY_LEN {
            return None;
        }
        Some(Self(
            u64::from(flag) | ((len as u64) << 8) | ((start as u64) << 32),
        ))
    }

    fn overflow(flag: u8, side_index: usize) -> Self {
        const MAX_OVERFLOW_INDEX: u64 = u64::MAX >> 8;
        debug_assert!(matches!(
            flag,
            OVERFLOW_BYTES | OVERFLOW_TEXT | OVERFLOW_SPECIAL_TEXT | OVERFLOW_SPECIAL_BYTES
        ));
        let idx = side_index as u64;
        assert!(
            idx <= MAX_OVERFLOW_INDEX,
            "byte-level overflow list exceeds 56-bit index"
        );
        Self(u64::from(flag) | (idx << 8))
    }

    #[inline(always)]
    const fn flag(self) -> u8 {
        self.0 as u8
    }

    #[inline(always)]
    const fn is_absent(self) -> bool {
        self.flag() == ABSENT
    }

    #[cfg(test)]
    #[inline(always)]
    const fn is_overflow(self) -> bool {
        self.flag().wrapping_sub(BYTES) >= 4 && self.flag() != ABSENT
    }

    #[inline(always)]
    const fn is_text(self) -> bool {
        matches!(
            self.flag(),
            OVERFLOW_TEXT | TEXT | SPECIAL_TEXT | OVERFLOW_SPECIAL_TEXT
        )
    }

    #[inline(always)]
    const fn is_special(self) -> bool {
        self.flag().wrapping_sub(SPECIAL_TEXT) < 4
    }

    #[inline(always)]
    const fn start(self) -> usize {
        (self.0 >> 32) as usize
    }

    #[inline(always)]
    const fn len(self) -> usize {
        ((self.0 as u32) >> 8) as usize
    }

    #[inline(always)]
    const fn overflow_index(self) -> usize {
        (self.0 >> 8) as usize
    }

    #[inline(always)]
    const fn span(self) -> Range<usize> {
        let start = self.start();
        start..start + self.len()
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum Piece<'a> {
    Text(&'a str),
    Bytes(&'a [u8]),
}

#[cfg(test)]
impl Piece<'_> {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Piece::Text(text) => text.as_bytes(),
            Piece::Bytes(bytes) => bytes,
        }
    }
}

#[derive(Default)]
pub(crate) struct ByteLevelTable {
    entries: Vec<Entry>,
    text: String,
    bytes: Vec<u8>,
    overflow: Box<[(usize, usize)]>,
    /// Every packed non-special `BYTES` span with `start < incomplete_end` is a valid UTF-8 prefix
    /// shorter than [`REREAD_PREFIX`] followed by an incomplete trailing character.
    incomplete_end: usize,
    incomplete_text: String,
}

pub(crate) fn max_token_id(tokenizer: &HfTokenizer, model_max_id: Option<u32>) -> Option<u32> {
    match model_max_id {
        Some(model) => {
            let added = tokenizer
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .keys()
                .copied()
                .max();
            Some(added.map_or(model, |added| added.max(model)))
        }
        None => tokenizer.get_vocab(true).values().copied().max(),
    }
}

pub(crate) struct ByteLevelTableBuilder {
    entries: Vec<Entry>,
    text: String,
    bytes: Vec<u8>,
    overflow: Vec<(usize, usize)>,
    incomplete_bytes: Vec<u8>,
    incomplete_text: String,
    other_byte_ids: Vec<u32>,
    overflow_byte_indices: Vec<usize>,
    #[cfg(test)]
    max_end: usize,
    #[cfg(test)]
    max_len: usize,
}

impl ByteLevelTableBuilder {
    pub(crate) fn with_capacity(ids: usize) -> Self {
        Self {
            entries: Vec::with_capacity(ids),
            text: String::with_capacity(ids * 4),
            bytes: Vec::new(),
            overflow: Vec::new(),
            incomplete_bytes: Vec::new(),
            incomplete_text: String::new(),
            other_byte_ids: Vec::new(),
            overflow_byte_indices: Vec::new(),
            #[cfg(test)]
            max_end: u32::MAX as usize,
            #[cfg(test)]
            max_len: MAX_ENTRY_LEN,
        }
    }

    #[cfg(test)]
    fn with_limits(ids: usize, max_end: usize, max_len: usize) -> Self {
        Self {
            max_end,
            max_len,
            ..Self::with_capacity(ids)
        }
    }

    #[cold]
    #[inline(never)]
    fn push_bytes(&mut self, bytes: &[u8], special: bool, incomplete_prefix: Option<usize>) {
        if let Some(prefix_len) = incomplete_prefix {
            let start = self.incomplete_bytes.len();
            let end = start + bytes.len();
            let within_limits = {
                #[cfg(test)]
                {
                    end <= self.max_end && bytes.len() <= self.max_len
                }
                #[cfg(not(test))]
                {
                    true
                }
            };
            if let Some(entry) = within_limits
                .then(|| Entry::try_new(BYTES, start, end))
                .flatten()
            {
                let tail_len = bytes.len() - prefix_len;
                debug_assert!((1..=3).contains(&tail_len));
                if let Ok(prefix) = std::str::from_utf8(&bytes[..prefix_len]) {
                    self.incomplete_text.push_str(prefix);
                    self.incomplete_text.push_str(&"   "[..tail_len]);
                    self.incomplete_bytes.extend_from_slice(bytes);
                    self.entries.push(entry);
                    return;
                }
            }
        }

        let start = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        let end = self.bytes.len();
        let (flag, overflow_flag) = if special {
            (SPECIAL_BYTES, OVERFLOW_SPECIAL_BYTES)
        } else {
            (BYTES, OVERFLOW_BYTES)
        };
        let within_limits = {
            #[cfg(test)]
            {
                end <= self.max_end && (end - start) <= self.max_len
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        let entry = within_limits
            .then(|| Entry::try_new(flag, start, end))
            .flatten()
            .unwrap_or_else(|| {
                let index = self.overflow.len();
                self.overflow.push((start, end));
                self.overflow_byte_indices.push(index);
                Entry::overflow(overflow_flag, index)
            });
        if entry.flag() == flag {
            self.other_byte_ids.push(self.entries.len() as u32);
        }
        self.entries.push(entry);
    }

    pub(crate) fn push(&mut self, bytes: &[u8], special: bool) {
        let text = match std::str::from_utf8(bytes) {
            Ok(text) => text,
            Err(e) => {
                let incomplete_prefix =
                    (!special && e.error_len().is_none() && e.valid_up_to() < REREAD_PREFIX)
                        .then_some(e.valid_up_to());
                self.push_bytes(bytes, special, incomplete_prefix);
                return;
            }
        };
        if !settled(text) {
            self.push_bytes(bytes, special, None);
            return;
        }
        let start = self.text.len();
        self.text.push_str(text);
        let end = self.text.len();
        let (flag, overflow_flag) = if special {
            (SPECIAL_TEXT, OVERFLOW_SPECIAL_TEXT)
        } else {
            (TEXT, OVERFLOW_TEXT)
        };
        let within_limits = {
            #[cfg(test)]
            {
                end <= self.max_end && (end - start) <= self.max_len
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        let entry = within_limits
            .then(|| Entry::try_new(flag, start, end))
            .flatten()
            .unwrap_or_else(|| {
                let index = self.overflow.len();
                self.overflow.push((start, end));
                Entry::overflow(overflow_flag, index)
            });
        self.entries.push(entry);
    }

    pub(crate) fn push_absent(&mut self) {
        self.entries.push(Entry::ABSENT);
    }

    pub(crate) fn finish(mut self) -> Arc<ByteLevelTable> {
        let incomplete_end = self.incomplete_bytes.len();
        if incomplete_end != 0 {
            self.incomplete_bytes.extend_from_slice(&self.bytes);
            self.bytes = self.incomplete_bytes;
            for id in self.other_byte_ids {
                let slot = &mut self.entries[id as usize];
                let flag = slot.flag();
                let new_start = slot.start() + incomplete_end;
                let new_end = new_start + slot.len();
                let within_limits = {
                    #[cfg(test)]
                    {
                        new_end <= self.max_end && slot.len() <= self.max_len
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                *slot = within_limits
                    .then(|| Entry::try_new(flag, new_start, new_end))
                    .flatten()
                    .unwrap_or_else(|| {
                        let index = self.overflow.len();
                        self.overflow.push((new_start, new_end));
                        let ov_flag = if flag == SPECIAL_BYTES {
                            OVERFLOW_SPECIAL_BYTES
                        } else {
                            OVERFLOW_BYTES
                        };
                        Entry::overflow(ov_flag, index)
                    });
            }
            for ov_idx in self.overflow_byte_indices {
                let span = &mut self.overflow[ov_idx];
                span.0 += incomplete_end;
                span.1 += incomplete_end;
            }
        }
        self.text.shrink_to_fit();
        self.bytes.shrink_to_fit();
        self.incomplete_text.shrink_to_fit();
        Arc::new(ByteLevelTable {
            entries: self.entries,
            text: self.text,
            bytes: self.bytes,
            overflow: self.overflow.into_boxed_slice(),
            incomplete_end,
            incomplete_text: self.incomplete_text,
        })
    }
}

pub(crate) fn decoder_kind(decoder: Option<&DecoderWrapper>) -> String {
    fn variant(decoder: &DecoderWrapper) -> String {
        let debug = format!("{decoder:?}");
        debug
            .split(['(', ' ', '{'])
            .next()
            .unwrap_or(debug.as_str())
            .to_owned()
    }
    match decoder {
        None => "none".to_owned(),
        Some(DecoderWrapper::Sequence(sequence)) => {
            let members: Vec<String> = sequence.get_decoders().iter().map(variant).collect();
            format!("Sequence({})", members.join(", "))
        }
        Some(decoder) => variant(decoder),
    }
}

impl ByteLevelTable {
    pub(crate) fn build(tokenizer: &HfTokenizer) -> Option<Arc<Self>> {
        Self::build_with_max_id(tokenizer, None, None)
    }

    pub(crate) fn build_with_max_id(
        tokenizer: &HfTokenizer,
        model_max_id: Option<u32>,
        listing: Option<&Listing>,
    ) -> Option<Arc<Self>> {
        if !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            return None;
        }
        let max_id = max_token_id(tokenizer, model_max_id)?;
        let mut table = ByteLevelTableBuilder::with_capacity(max_id as usize + 1);
        let mut bytes = Vec::new();
        for entry in decode_entries(tokenizer, listing, max_id) {
            match entry {
                Some((token, special)) => {
                    bytes.clear();
                    push_token_bytes(&token, &mut bytes);
                    table.push(&bytes, special);
                }
                None => table.push_absent(),
            }
        }
        Some(table.finish())
    }

    pub(crate) fn decode(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> String {
        self.concat(ids, skip_special_tokens, false)
            .unwrap_or_default()
            .0
    }

    const WINDOW: usize = 16;

    const CHUNK_IDS: usize = 8;

    fn decode_capacity(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> usize {
        if ids.len() <= Self::CHUNK_IDS {
            self.decoded_len(ids, skip_special_tokens)
        } else {
            ids.len().saturating_mul(4)
        }
    }

    #[inline(never)]
    fn decoded_len(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> usize {
        ids.iter()
            .filter_map(|&id| self.token_bytes(id))
            .filter(|(_, special)| !skip_special_tokens || !special)
            .map(|(token_bytes, _)| token_bytes.len())
            .sum()
    }

    /// `None` at the first id without an entry, before anything is rendered, so the caller decodes
    /// the whole sequence its own way; the bool reports a lossy conversion.
    pub(crate) fn decode_known(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> Option<(String, bool)> {
        self.concat(ids, skip_special_tokens, true)
    }

    #[inline(always)]
    fn concat(&self, ids: &[TokenIdType], skip: bool, known: bool) -> Option<(String, bool)> {
        let mut text = String::with_capacity(self.decode_capacity(ids, skip));
        let mut run = Vec::new();
        let mut lossy = false;
        for &id in ids {
            let Some(entry) = self.locate(id) else {
                if known {
                    return None;
                }
                continue;
            };
            let flag = entry.flag();
            if flag.wrapping_sub(TEXT) >= 2 {
                if skip && entry.is_special() {
                    continue;
                }
                if flag.wrapping_sub(BYTES) >= 4 {
                    self.push_overflow(entry, &mut run, &mut text, &mut lossy);
                    continue;
                }
                run.extend_from_slice(&self.bytes[entry.span()]);
                continue;
            }
            if skip && flag == SPECIAL_TEXT {
                continue;
            }
            let span = entry.span();
            if !run.is_empty() {
                lossy |= close_run(&mut run, &mut text);
            }
            let room = text.capacity() - text.len() >= Self::WINDOW;
            match self.text.get(span.start..span.start + Self::WINDOW) {
                Some(window) if room && span.len() <= Self::WINDOW => {
                    let end = text.len() + span.len();
                    text.push_str(window);
                    text.truncate(end);
                }
                _ => text.push_str(&self.text[span]),
            }
        }
        if !run.is_empty() {
            lossy |= close_run(&mut run, &mut text);
        }
        Some((text, lossy))
    }

    #[inline]
    fn locate(&self, id: TokenIdType) -> Option<Entry> {
        let entry = *self.entries.get(id as usize)?;
        (!entry.is_absent()).then_some(entry)
    }

    #[inline(always)]
    fn packed(&self, id: TokenIdType) -> Option<Entry> {
        self.entries.get(id as usize).copied()
    }

    #[cold]
    #[inline(never)]
    fn overflow_span(&self, entry: Entry) -> Range<usize> {
        debug_assert!(
            !entry.is_absent() && entry.flag().wrapping_sub(BYTES) >= 4,
            "overflow_span expects an OVERFLOW_* entry"
        );
        let (start, end) = self.overflow[entry.overflow_index()];
        start..end
    }

    #[cold]
    #[inline(never)]
    fn push_overflow(&self, entry: Entry, run: &mut Vec<u8>, text: &mut String, lossy: &mut bool) {
        let span = self.overflow_span(entry);
        if !entry.is_text() {
            run.extend_from_slice(&self.bytes[span]);
            return;
        }
        if !run.is_empty() {
            *lossy |= close_run(run, text);
        }
        text.push_str(&self.text[span]);
    }

    #[cold]
    #[inline(never)]
    fn overflow_bytes(&self, entry: Entry) -> &[u8] {
        let store = if entry.is_text() {
            self.text.as_bytes()
        } else {
            self.bytes.as_slice()
        };
        &store[self.overflow_span(entry)]
    }

    #[cfg(test)]
    #[inline]
    fn is_incomplete(&self, entry: Entry) -> bool {
        entry.flag() == BYTES && entry.start() < self.incomplete_end
    }

    /// Never [`Entry::ABSENT`]: its flag passes the overflow test below, and `overflow_index()`
    /// would read `overflow[0]`.
    #[inline]
    fn bytes_at(&self, entry: Entry) -> &[u8] {
        debug_assert!(!entry.is_absent(), "bytes_at expects a present entry");
        if entry.flag().wrapping_sub(BYTES) >= 4 {
            return self.overflow_bytes(entry);
        }
        let store = if entry.flag().wrapping_sub(TEXT) < 2 {
            self.text.as_bytes()
        } else {
            self.bytes.as_slice()
        };
        &store[entry.span()]
    }

    #[inline(always)]
    fn text_at(&self, entry: Entry) -> &str {
        &self.text[entry.span()]
    }

    #[inline(always)]
    fn overflow_text(&self, entry: Entry) -> &str {
        &self.text[self.overflow_span(entry)]
    }

    #[inline]
    pub(crate) fn token_bytes(&self, id: TokenIdType) -> Option<(&[u8], bool)> {
        let entry = self.locate(id)?;
        Some((self.bytes_at(entry), entry.is_special()))
    }

    #[cfg(test)]
    fn entry(&self, id: TokenIdType) -> Option<(Piece<'_>, bool)> {
        let entry = self.locate(id)?;
        let span = if entry.is_overflow() {
            self.overflow_span(entry)
        } else {
            entry.span()
        };
        let piece = if entry.is_text() {
            Piece::Text(&self.text[span])
        } else {
            Piece::Bytes(&self.bytes[span])
        };
        Some((piece, entry.is_special()))
    }
}

pub(crate) trait TextStore {
    fn ids(&self) -> u32;

    fn bytes_of(&self, id: u32) -> Option<&[u8]>;
}

impl TextStore for ByteLevelTable {
    fn ids(&self) -> u32 {
        self.entries.len() as u32
    }

    #[inline]
    fn bytes_of(&self, id: u32) -> Option<&[u8]> {
        self.token_bytes(id).map(|(bytes, _)| bytes)
    }
}

pub(crate) struct TextIndex {
    slots: Box<[u32]>,
    /// Bits of a slot the id takes are enough for the count of ids itself, so the id of all ones is
    /// never one of them and EMPTY is no slot's value.
    id_bits: u32,
}

impl TextIndex {
    const EMPTY: u32 = u32::MAX;

    pub(crate) fn build<S: TextStore>(store: &S) -> (Self, bool) {
        let ids = store.ids();
        let room = ids as usize + ids as usize / 2 + 1;
        let mut index = Self {
            slots: vec![Self::EMPTY; room].into_boxed_slice(),
            id_bits: u32::BITS - ids.leading_zeros(),
        };
        let mask = index.id_mask();
        let mut twice = false;
        for id in 0..ids {
            let Some(bytes) = store.bytes_of(id) else {
                continue;
            };
            let (mut at, tag) = index.place(bytes);
            loop {
                let slot = index.slots[at];
                if slot == Self::EMPTY {
                    index.slots[at] = tag | id;
                    break;
                }
                if slot & !mask == tag && store.bytes_of(slot & mask) == Some(bytes) {
                    twice = true;
                    break;
                }
                at = index.after(at);
            }
        }
        (index, twice)
    }

    pub(crate) fn get<S: TextStore>(&self, store: &S, bytes: &[u8]) -> Option<TokenIdType> {
        let (mut at, tag) = self.place(bytes);
        let mask = self.id_mask();
        loop {
            let slot = self.slots[at];
            if slot == Self::EMPTY {
                return None;
            }
            if slot & !mask == tag && store.bytes_of(slot & mask) == Some(bytes) {
                return Some(slot & mask);
            }
            at = self.after(at);
        }
    }

    fn id_mask(&self) -> u32 {
        u32::MAX.checked_shr(u32::BITS - self.id_bits).unwrap_or(0)
    }

    fn after(&self, at: usize) -> usize {
        if at + 1 == self.slots.len() {
            0
        } else {
            at + 1
        }
    }

    fn place(&self, bytes: &[u8]) -> (usize, u32) {
        let hash = FxBuildHasher
            .hash_one(bytes)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let at = ((hash >> 32) * self.slots.len() as u64) >> 32;
        let tag = (hash as u32).checked_shl(self.id_bits).unwrap_or(0);
        (at as usize, tag)
    }
}

/// Returns true when the conversion was lossy.
fn close_run(run: &mut Vec<u8>, text: &mut String) -> bool {
    let lossy = match std::str::from_utf8(run) {
        Ok(whole) => {
            text.push_str(whole);
            false
        }
        Err(_) => {
            text.push_str(&String::from_utf8_lossy(run));
            true
        }
    };
    run.clear();
    lossy
}

/// Falls back to the string's own UTF-8 when any char is outside the byte-level alphabet, as
/// `ByteLevel::decode_chain` treats added tokens.
pub(crate) fn push_token_bytes(token: &str, out: &mut Vec<u8>) {
    let start = out.len();
    for ch in token.chars() {
        let mapped = usize::try_from(u32::from(ch))
            .ok()
            .filter(|&code| code < ALPHABET_END)
            .and_then(|code| CHAR_BYTES[code]);
        match mapped {
            Some(byte) => out.push(byte),
            None => {
                out.truncate(start);
                out.extend_from_slice(token.as_bytes());
                return;
            }
        }
    }
}

/// Like [`push_token_bytes`], preserving each byte's token ownership range.
pub(crate) fn push_token_bytes_with_owners(
    token: &str,
    token_owners: &[(u32, u32)],
    out: &mut Vec<u8>,
    out_owners: &mut Vec<(u32, u32)>,
) {
    let start = out.len();
    for (byte_off, ch) in token.char_indices() {
        let mapped = usize::try_from(u32::from(ch))
            .ok()
            .filter(|&code| code < ALPHABET_END)
            .and_then(|code| CHAR_BYTES[code]);
        match mapped {
            Some(byte) => {
                out.push(byte);
                out_owners.push(token_owners[byte_off]);
            }
            None => {
                out.truncate(start);
                out_owners.truncate(start);
                out.extend_from_slice(token.as_bytes());
                out_owners.extend_from_slice(token_owners);
                return;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum UnknownId {
    Drop,
    Reject,
}

const MAX_SEED_FED: u64 = (1u64 << 56) - 1;

/// A shorter valid prefix before a split character stays unchecked so the completing token settles
/// in one `from_utf8` pass; a withheld run re-reads at most `REREAD_PREFIX - 1` bytes.
const REREAD_PREFIX: usize = 32;

#[repr(C)]
#[derive(Default)]
struct Withheld {
    bytes: Vec<u8>,
    /// Validated prefix length (`<=` [`cut_start`] of `bytes`), or the deferred
    /// Token 1 offset in `table.bytes` while `deferred_len != 0` (`bytes` empty).
    checked: usize,
    ends_replaced: bool,
    /// Sits in tail padding so `Default` zeroes it with `ends_replaced` and `seed_fed_lo` in one
    /// 8-byte store and [`ByteLevelIncremental`] stays 64 bytes.
    seed_fed_hi: [u8; 3],
    /// While `fed` equals the full 56-bit count, `finish_into` resets and releases nothing;
    /// rejected steps put `fed` back so only an accepted step ends suppression.
    seed_fed_lo: u32,
}

enum Settled<'a> {
    Pending,
    Valid(&'a str),
    Lossy,
}

impl Withheld {
    #[inline(always)]
    fn settled_str(&mut self, had_pending: impl FnOnce() -> bool) -> Settled<'_> {
        let rest = &self.bytes[self.checked..];
        match std::str::from_utf8(rest) {
            Ok(text) => {
                #[cfg(test)]
                count_validated(rest.len());
                let whole = rest.len() == self.bytes.len();
                self.checked = self.bytes.len();
                if !text.is_empty() {
                    self.ends_replaced = text.ends_with(char::REPLACEMENT_CHARACTER);
                }
                if self.checked == 0 || self.ends_replaced {
                    return Settled::Pending;
                }
                if whole {
                    Settled::Valid(text)
                } else {
                    Settled::Lossy
                }
            }
            Err(error) => {
                let valid = error.valid_up_to();
                let Some(invalid) = error.error_len() else {
                    #[cfg(test)]
                    count_validated(rest.len());
                    if valid != 0 && (valid >= REREAD_PREFIX || had_pending()) {
                        self.checked += valid;
                        self.ends_replaced = rest[..valid].ends_with("\u{FFFD}".as_bytes());
                    }
                    return Settled::Pending;
                };
                #[cfg(test)]
                count_validated(valid + invalid);
                self.checked += valid + invalid;
                self.ends_replaced = true;
                let tail = &rest[valid + invalid..];
                if tail.is_empty() {
                    return Settled::Pending;
                }
                if Self::settle_after_invalid(
                    tail,
                    self.bytes.len(),
                    &mut self.checked,
                    &mut self.ends_replaced,
                ) {
                    Settled::Lossy
                } else {
                    Settled::Pending
                }
            }
        }
    }

    #[cold]
    #[inline(always)]
    fn settle_after_invalid(
        mut rest: &[u8],
        total_len: usize,
        checked: &mut usize,
        ends_replaced: &mut bool,
    ) -> bool {
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    #[cfg(test)]
                    count_validated(rest.len());
                    *checked = total_len;
                    if !text.is_empty() {
                        *ends_replaced = text.ends_with(char::REPLACEMENT_CHARACTER);
                    }
                    return !*ends_replaced;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    let Some(invalid) = error.error_len() else {
                        #[cfg(test)]
                        count_validated(rest.len());
                        *checked += valid;
                        if valid != 0 {
                            *ends_replaced = rest[..valid].ends_with("\u{FFFD}".as_bytes());
                        }
                        return false;
                    };
                    #[cfg(test)]
                    count_validated(valid + invalid);
                    *checked += valid + invalid;
                    *ends_replaced = true;
                    rest = &rest[valid + invalid..];
                    if rest.is_empty() {
                        return false;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn settled(&mut self, had_pending: impl FnOnce() -> bool) -> bool {
        !matches!(self.settled_str(had_pending), Settled::Pending)
    }

    fn clear(&mut self) {
        self.bytes.clear();
        self.checked = 0;
        self.ends_replaced = false;
    }

    fn seed_fed(&self) -> u64 {
        u64::from(self.seed_fed_lo)
            | (u64::from(self.seed_fed_hi[0]) << 32)
            | (u64::from(self.seed_fed_hi[1]) << 40)
            | (u64::from(self.seed_fed_hi[2]) << 48)
    }

    #[inline(always)]
    fn record_seed_fed(&mut self, fed: u64) {
        let bytes = fed.to_le_bytes();
        self.seed_fed_lo = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        self.seed_fed_hi = [bytes[4], bytes[5], bytes[6]];
    }

    #[inline(always)]
    fn record_low_seed_fed(&mut self, fed: u32) {
        debug_assert_eq!(self.seed_fed_hi, [0; 3]);
        self.seed_fed_lo = fed;
    }

    /// Clears `ends_replaced` and all seven `seed_fed` bytes together so the compiler emits one
    /// 8-byte zero store when `bytes` is empty (where `ends_replaced` is already `false`).
    #[inline(always)]
    fn clear_empty_seed_fed(&mut self) {
        debug_assert!(self.bytes.is_empty() && !self.ends_replaced);
        self.ends_replaced = false;
        self.seed_fed_hi = [0; 3];
        self.seed_fed_lo = 0;
    }
}

pub(crate) struct ByteLevelIncremental {
    table: Arc<ByteLevelTable>,
    pending: Withheld,
    /// `0` while bytes are withheld or deferred, else `active_limit(skip_special_tokens)`.
    fast_limit: u8,
    skip_special_tokens: bool,
    unknown: UnknownId,
    fed: usize,
    reported: bool,
    deferred_len: u8,
    deferred_extra_len: u8,
    deferred_extra: [u8; 2],
}

impl ByteLevelIncremental {
    pub(crate) fn new(
        table: Arc<ByteLevelTable>,
        skip_special_tokens: bool,
        unknown: UnknownId,
    ) -> Self {
        Self {
            table,
            pending: Withheld::default(),
            fast_limit: active_limit(skip_special_tokens),
            skip_special_tokens,
            unknown,
            fed: 0,
            reported: false,
            deferred_len: 0,
            deferred_extra_len: 0,
            deferred_extra: [0; 2],
        }
    }

    #[inline(always)]
    fn materialize_deferred(&mut self) {
        let len = usize::from(self.deferred_len);
        if len != 0 {
            let start = self.pending.checked;
            self.pending
                .bytes
                .extend_from_slice(&self.table.bytes[start..start + len]);
            let extra_len = usize::from(self.deferred_extra_len);
            if extra_len != 0 {
                self.pending
                    .bytes
                    .extend_from_slice(&self.deferred_extra[..extra_len]);
                self.deferred_extra_len = 0;
            }
            self.pending.checked = 0;
            self.deferred_len = 0;
        }
    }
}

#[cfg(test)]
thread_local! {
    static VALIDATED_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_validated(bytes: usize) {
    VALIDATED_BYTES.with(|count| count.set(count.get() + bytes as u64));
}

#[cfg(test)]
pub(crate) fn validated_bytes() -> u64 {
    VALIDATED_BYTES.with(std::cell::Cell::get)
}

/// `DecodeStream` holds its window while its lossy decode ends in U+FFFD, literal or not; the
/// pending bytes are that window minus its emitted prefix, so this gives the same piece.
#[inline]
fn settled(text: &str) -> bool {
    !text.is_empty() && !text.ends_with(char::REPLACEMENT_CHARACTER)
}

/// Returns `bytes.len()` when the input ends on a complete character or an invalid sequence.
pub(crate) fn cut_start(bytes: &[u8]) -> usize {
    let mut index = 0;
    while index < bytes.len() {
        match std::str::from_utf8(&bytes[index..]) {
            Ok(_) => break,
            Err(error) => match error.error_len() {
                Some(invalid) => index += error.valid_up_to() + invalid,
                None => return index + error.valid_up_to(),
            },
        }
    }
    bytes.len()
}

#[inline(always)]
fn is_valid_utf8_second(lead: u8, second: u8) -> bool {
    match lead {
        0xE0 => (0xA0..=0xBF).contains(&second),
        0xED => (0x80..=0x9F).contains(&second),
        0xF0 => (0x90..=0xBF).contains(&second),
        0xF4 => (0x80..=0x8F).contains(&second),
        _ => (0x80..=0xBF).contains(&second),
    }
}

/// Byte length (`1..=3`) of the trailing incomplete UTF-8 sequence in an
/// incomplete piece below `incomplete_end`.
#[inline(always)]
fn trailing_lead_len(bytes: &[u8]) -> usize {
    let len = bytes.len();
    if bytes[len - 1] >= 0xC0 {
        1
    } else if len >= 2 && bytes[len - 2] >= 0xC0 {
        2
    } else {
        3
    }
}

#[cold]
#[inline(never)]
fn emit_deferred_with_rest(
    incomplete_text: &str,
    deferred_start: usize,
    prefix_len: usize,
    encoded: &str,
    rest: &[u8],
    out: &mut String,
) -> bool {
    if rest[rest.len() - 1] >= 0xC0 {
        return false;
    }
    #[cfg(test)]
    count_validated(rest.len());
    let Ok(suffix) = std::str::from_utf8(rest) else {
        return false;
    };
    if suffix.ends_with(char::REPLACEMENT_CHARACTER) {
        return false;
    }
    out.reserve(prefix_len + encoded.len() + suffix.len());
    if prefix_len != 0 {
        out.push_str(&incomplete_text[deferred_start..deferred_start + prefix_len]);
    }
    out.push_str(encoded);
    out.push_str(suffix);
    true
}

#[inline(always)]
fn emit_deferred_fixed<const N: usize>(
    incomplete_text: &str,
    first_token: &[u8],
    deferred_start: usize,
    prefix_len: usize,
    encoded: &str,
    rest: &[u8],
    out: &mut String,
) -> bool {
    debug_assert_eq!(encoded.len(), N);
    if rest.is_empty() {
        if prefix_len == 0 {
            out.push_str(encoded);
            return true;
        }
        if prefix_len == 1 && first_token[0].is_ascii() {
            out.reserve(1 + N);
            out.push(first_token[0] as char);
            out.push_str(encoded);
            return true;
        }
        out.reserve(prefix_len + N);
        out.push_str(&incomplete_text[deferred_start..deferred_start + prefix_len]);
        out.push_str(encoded);
        return true;
    }
    emit_deferred_with_rest(
        incomplete_text,
        deferred_start,
        prefix_len,
        encoded,
        rest,
        out,
    )
}

impl ByteLevelIncremental {
    /// Undoes the speculative `fed` increment so a rejected step keeps immediate-finish suppression
    /// intact.
    #[cold]
    #[inline(never)]
    fn reject_unknown<T>(&mut self, token_id: TokenIdType) -> Result<T> {
        self.fed -= 1;
        Err(anyhow!("unknown token id {token_id}"))
    }

    #[cold]
    #[inline(never)]
    fn push_overflow_text(&self, entry: Entry, out: &mut String) {
        out.push_str(self.table.overflow_text(entry));
    }

    #[cold]
    #[inline(never)]
    fn step_first_other(&mut self, entry: Entry, out: &mut String) -> bool {
        let flag = entry.flag();
        let bytes = if flag == BYTES || flag == SPECIAL_BYTES {
            &self.table.bytes[entry.span()]
        } else if flag.wrapping_sub(TEXT) < 2 {
            &self.table.text.as_bytes()[entry.span()]
        } else {
            if entry.is_text() {
                self.push_overflow_text(entry, out);
                return true;
            }
            self.table.overflow_bytes(entry)
        };
        debug_assert_eq!(self.deferred_len, 0, "deferred span before withhold_into");
        let emitted = withhold_into(
            &mut self.pending,
            &mut self.reported,
            self.fed,
            || false,
            bytes,
            out,
        );
        if emitted {
            self.fast_limit = active_limit(self.skip_special_tokens);
        } else if !self.pending.bytes.is_empty() {
            self.fast_limit = 0;
        }
        emitted
    }

    #[inline(always)]
    fn clear_deferred(&mut self) {
        self.pending.checked = 0;
        self.deferred_len = 0;
        self.deferred_extra_len = 0;
        self.fast_limit = active_limit(self.skip_special_tokens);
    }

    #[cold]
    #[inline(never)]
    fn step_withheld_fallback(&mut self, entry: Entry, out: &mut String) -> bool {
        self.materialize_deferred();
        let flag = entry.flag();
        let bytes = if flag == BYTES || flag == SPECIAL_BYTES {
            &self.table.bytes[entry.span()]
        } else if flag.wrapping_sub(TEXT) < 2 {
            &self.table.text.as_bytes()[entry.span()]
        } else {
            self.table.overflow_bytes(entry)
        };
        debug_assert_eq!(self.deferred_len, 0, "deferred span before withhold_into");
        let emitted = withhold_into(
            &mut self.pending,
            &mut self.reported,
            self.fed,
            || true,
            bytes,
            out,
        );
        if emitted {
            self.fast_limit = active_limit(self.skip_special_tokens);
        }
        emitted
    }

    #[cold]
    #[inline(never)]
    fn step_deferred_multi(&mut self, entry: Entry, out: &mut String) -> bool {
        let deferred_len = usize::from(self.deferred_len);
        let token_bytes = &self.table.bytes[entry.span()];
        let Some(&first_cont) = token_bytes.first() else {
            return self.step_withheld_fallback(entry, out);
        };
        if (first_cont & 0xC0) != 0x80 {
            return self.step_withheld_fallback(entry, out);
        }
        let deferred_start = self.pending.checked;
        let first_token = &self.table.bytes[deferred_start..deferred_start + deferred_len];
        let tail_len = if first_token[deferred_len - 1] >= 0xC0 {
            1usize
        } else {
            2usize
        };
        let lead = first_token[deferred_len - tail_len];
        let scalar_len = if lead < 0xF0 { 3usize } else { 4usize };
        let extra_len = usize::from(self.deferred_extra_len);
        let have = tail_len + extra_len;
        debug_assert!(have < scalar_len);
        let missing = scalar_len - have;
        if token_bytes.len() < missing {
            let second_ok = have > 1 || is_valid_utf8_second(lead, first_cont);
            let third_ok = token_bytes.len() == 1 || (token_bytes[1] & 0xC0) == 0x80;
            if second_ok && third_ok {
                self.deferred_extra[extra_len] = first_cont;
                if token_bytes.len() == 2 {
                    self.deferred_extra[extra_len + 1] = token_bytes[1];
                }
                self.deferred_extra_len = (extra_len + token_bytes.len()) as u8;
                return false;
            }
            return self.step_withheld_fallback(entry, out);
        }
        let codepoint = if scalar_len == 3 {
            let (second, third) = if have == 1 {
                if (token_bytes[1] & 0xC0) != 0x80 {
                    return self.step_withheld_fallback(entry, out);
                }
                (first_cont, token_bytes[1])
            } else {
                (self.deferred_extra[0], first_cont)
            };
            let value = (u32::from(lead & 0x0F) << 12)
                | (u32::from(second & 0x3F) << 6)
                | u32::from(third & 0x3F);
            if value >= 0x0800 {
                value
            } else {
                0xFFFD
            }
        } else {
            let (second, third, fourth) = if have == 1 {
                if (token_bytes[1] & 0xC0) != 0x80 || (token_bytes[2] & 0xC0) != 0x80 {
                    return self.step_withheld_fallback(entry, out);
                }
                (first_cont, token_bytes[1], token_bytes[2])
            } else if have == 2 {
                if (token_bytes[1] & 0xC0) != 0x80 {
                    return self.step_withheld_fallback(entry, out);
                }
                let second = if tail_len == 2 {
                    first_token[deferred_len - 1]
                } else {
                    self.deferred_extra[0]
                };
                (second, first_cont, token_bytes[1])
            } else {
                let (second, third) = if tail_len == 2 {
                    (first_token[deferred_len - 1], self.deferred_extra[0])
                } else {
                    (self.deferred_extra[0], self.deferred_extra[1])
                };
                (second, third, first_cont)
            };
            let value = (u32::from(lead & 0x07) << 18)
                | (u32::from(second & 0x3F) << 12)
                | (u32::from(third & 0x3F) << 6)
                | u32::from(fourth & 0x3F);
            if value >= 0x1_0000 {
                value
            } else {
                0xFFFD
            }
        };
        if codepoint != 0xFFFD {
            if let Some(ch) = char::from_u32(codepoint) {
                let mut encoded_buf = [0u8; 4];
                let encoded = ch.encode_utf8(&mut encoded_buf);
                let prefix_len = deferred_len - tail_len;
                let rest = &token_bytes[missing..];
                let emitted = if rest.is_empty() {
                    if prefix_len != 0 {
                        out.reserve(prefix_len + encoded.len());
                        out.push_str(
                            &self.table.incomplete_text
                                [deferred_start..deferred_start + prefix_len],
                        );
                    }
                    out.push_str(encoded);
                    true
                } else {
                    emit_deferred_with_rest(
                        &self.table.incomplete_text,
                        deferred_start,
                        prefix_len,
                        encoded,
                        rest,
                        out,
                    )
                };
                if emitted {
                    self.clear_deferred();
                    return true;
                }
            }
        }
        self.step_withheld_fallback(entry, out)
    }

    #[inline(never)]
    fn step_deferred_second(&mut self, entry: Entry, out: &mut String) -> bool {
        let deferred_len = usize::from(self.deferred_len);
        if deferred_len != 0 && entry.flag() == BYTES {
            if self.deferred_extra_len != 0 {
                return self.step_deferred_multi(entry, out);
            }
            let deferred_start = self.pending.checked;
            let first_token = &self.table.bytes[deferred_start..deferred_start + deferred_len];
            let last = first_token[deferred_len - 1];
            if last >= 0xE0
                || (last < 0xC0 && deferred_len >= 2 && first_token[deferred_len - 2] >= 0xF0)
            {
                return self.step_deferred_multi(entry, out);
            }
            let token_bytes = &self.table.bytes[entry.span()];
            if let Some(&first_cont) = token_bytes.first() {
                if (first_cont & 0xC0) == 0x80 {
                    let rest = &token_bytes[1..];
                    if last < 0xC0 && deferred_len >= 2 && first_token[deferred_len - 2] >= 0xC0 {
                        let lead = first_token[deferred_len - 2];
                        let codepoint = (u32::from(lead & 0x0F) << 12)
                            | (u32::from(last & 0x3F) << 6)
                            | u32::from(first_cont & 0x3F);
                        if let Some(ch) = char::from_u32(codepoint) {
                            if ch >= '\u{0800}' && ch != char::REPLACEMENT_CHARACTER {
                                let mut buf = [0u8; 3];
                                let encoded = ch.encode_utf8(&mut buf);
                                if emit_deferred_fixed::<3>(
                                    &self.table.incomplete_text,
                                    first_token,
                                    deferred_start,
                                    deferred_len - 2,
                                    encoded,
                                    rest,
                                    out,
                                ) {
                                    self.clear_deferred();
                                    return true;
                                }
                            }
                        }
                    } else if last >= 0xC0 {
                        let codepoint =
                            (u32::from(last & 0x1F) << 6) | u32::from(first_cont & 0x3F);
                        if let Some(ch) = char::from_u32(codepoint) {
                            if ch >= '\u{0080}' {
                                let mut buf = [0u8; 2];
                                let encoded = ch.encode_utf8(&mut buf);
                                if emit_deferred_fixed::<2>(
                                    &self.table.incomplete_text,
                                    first_token,
                                    deferred_start,
                                    deferred_len - 1,
                                    encoded,
                                    rest,
                                    out,
                                ) {
                                    self.clear_deferred();
                                    return true;
                                }
                            }
                        }
                    } else if deferred_len >= 3 {
                        let lead = first_token[deferred_len - 3];
                        let codepoint = (u32::from(lead & 0x07) << 18)
                            | (u32::from(first_token[deferred_len - 2] & 0x3F) << 12)
                            | (u32::from(last & 0x3F) << 6)
                            | u32::from(first_cont & 0x3F);
                        if let Some(ch) = char::from_u32(codepoint) {
                            if ch >= '\u{10000}' {
                                let mut buf = [0u8; 4];
                                let encoded = ch.encode_utf8(&mut buf);
                                if emit_deferred_fixed::<4>(
                                    &self.table.incomplete_text,
                                    first_token,
                                    deferred_start,
                                    deferred_len - 3,
                                    encoded,
                                    rest,
                                    out,
                                ) {
                                    self.clear_deferred();
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.step_withheld_fallback(entry, out)
    }

    #[inline(never)]
    fn step_withheld(&mut self, entry: Entry, out: &mut String) -> bool {
        debug_assert!(
            !entry.is_absent() && !(entry.is_special() && self.skip_special_tokens),
            "step_withheld expects an active token entry"
        );
        if self.fast_limit != 0 {
            if entry.flag() == BYTES {
                let start = entry.start();
                if start < self.table.incomplete_end {
                    let len = entry.len();
                    debug_assert!(
                        len > 0
                            && len <= u8::MAX as usize
                            && self.pending.bytes.is_empty()
                            && self.deferred_extra_len == 0
                    );
                    self.pending.checked = start;
                    self.deferred_len = len as u8;
                    self.fast_limit = 0;
                    return false;
                }
            }
            return self.step_first_other(entry, out);
        }
        self.step_deferred_second(entry, out)
    }

    #[inline(never)]
    fn step_owned_withheld(&mut self, entry: Entry) -> String {
        let mut out = String::new();
        self.step_withheld(entry, &mut out);
        out
    }
    #[cold]
    #[inline(never)]
    fn seed_entry(&mut self, entry: Entry, token_index: usize) {
        if self.fast_limit != 0 && entry.flag() == BYTES {
            let start = entry.start();
            if start < self.table.incomplete_end {
                let len = entry.len();
                debug_assert!(len > 0 && len <= u8::MAX as usize && self.pending.bytes.is_empty());
                self.pending.checked = start;
                self.deferred_len = len as u8;
                self.fast_limit = 0;
                return;
            }
        }
        self.materialize_deferred();
        let bytes = if entry.flag().wrapping_sub(BYTES) < 4 {
            let store = if entry.flag().wrapping_sub(TEXT) < 2 {
                self.table.text.as_bytes()
            } else {
                self.table.bytes.as_slice()
            };
            &store[entry.span()]
        } else {
            if self.pending.bytes.is_empty() && entry.is_text() {
                return;
            }
            self.table.overflow_bytes(entry)
        };
        debug_assert_eq!(self.deferred_len, 0, "deferred span before settled");
        self.pending.bytes.extend_from_slice(bytes);
        if self.pending.settled(|| self.fast_limit == 0) {
            if !self.reported && std::str::from_utf8(&self.pending.bytes).is_err() {
                self.reported = true;
                tracing::warn!(
                    token_index,
                    "invalid UTF-8 bytes in the token stream decoded to U+FFFD"
                );
            }
            self.pending.clear();
            self.fast_limit = active_limit(self.skip_special_tokens);
        } else if !self.pending.bytes.is_empty() {
            self.fast_limit = 0;
        }
    }

    #[cold]
    #[inline(never)]
    fn reject_unknown_seed(&mut self, id: TokenIdType) -> anyhow::Error {
        self.reset();
        anyhow!("unknown token id {id}")
    }

    #[cold]
    #[inline(never)]
    fn record_high_seed_fed(&mut self, seed_len: usize) -> Result<()> {
        let fed = self.fed as u64;
        if fed > MAX_SEED_FED {
            self.reset();
            return Err(anyhow!(
                "a {seed_len}-id seed leaves bytes withheld after {fed} tokens, past {MAX_SEED_FED}"
            ));
        }
        self.pending.record_seed_fed(fed);
        Ok(())
    }
}

/// Output UTF-8 byte offset in `String::from_utf8_lossy(raw)` corresponding to raw byte offset
/// `raw_mark`. When `raw_mark` falls strictly inside a multi-byte character, `inclusive` rounds up
/// to the end of that character while `!inclusive` rounds down to its start.
fn lossy_output_offset_at_raw(raw: &[u8], raw_mark: usize, inclusive: bool) -> usize {
    let target = raw_mark.min(raw.len());
    let mut raw_pos = 0;
    let mut out_pos = 0;
    while raw_pos < target {
        match std::str::from_utf8(&raw[raw_pos..]) {
            Ok(valid) => {
                let mut end = target - raw_pos;
                if !valid.is_char_boundary(end) {
                    if inclusive {
                        while end < valid.len() && !valid.is_char_boundary(end) {
                            end += 1;
                        }
                    } else {
                        while end > 0 && !valid.is_char_boundary(end) {
                            end -= 1;
                        }
                    }
                }
                return out_pos + end;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if raw_pos + valid_len >= target {
                    let valid =
                        std::str::from_utf8(&raw[raw_pos..raw_pos + valid_len]).unwrap_or("");
                    let mut end = target - raw_pos;
                    if !valid.is_char_boundary(end) {
                        if inclusive {
                            while end < valid.len() && !valid.is_char_boundary(end) {
                                end += 1;
                            }
                        } else {
                            while end > 0 && !valid.is_char_boundary(end) {
                                end -= 1;
                            }
                        }
                    }
                    return out_pos + end;
                }
                raw_pos += valid_len;
                out_pos += valid_len;
                let invalid_len = err.error_len().unwrap_or(raw.len() - raw_pos);
                let next_raw = raw_pos + invalid_len;
                if next_raw > target && !inclusive {
                    return out_pos;
                }
                raw_pos = next_raw;
                out_pos += '\u{FFFD}'.len_utf8();
            }
        }
    }
    out_pos
}

/// Returns `true` when settled text was appended to `out`, `false` while the run stays withheld.
#[inline(always)]
fn withhold_into(
    pending: &mut Withheld,
    reported: &mut bool,
    fed: usize,
    had_pending: impl FnOnce() -> bool,
    bytes: &[u8],
    out: &mut String,
) -> bool {
    pending.bytes.extend_from_slice(bytes);
    match pending.settled_str(had_pending) {
        Settled::Pending => return false,
        Settled::Valid(settled) => {
            out.push_str(settled);
            pending.clear();
            return true;
        }
        Settled::Lossy => {}
    }
    #[cfg(test)]
    count_validated(pending.bytes.len());
    match String::from_utf8_lossy(&pending.bytes) {
        Cow::Borrowed(settled) => out.push_str(settled),
        Cow::Owned(settled) => {
            if !*reported {
                *reported = true;
                tracing::warn!(
                    token_index = fed - 1,
                    "invalid UTF-8 bytes in the token stream decoded to U+FFFD"
                );
            }
            out.push_str(&settled);
        }
    }
    pending.clear();
    true
}

impl IncrementalDecoder for ByteLevelIncremental {
    fn step(&mut self, token_id: TokenIdType) -> Result<String> {
        self.fed += 1;
        let Some(entry) = self.table.packed(token_id) else {
            return match self.unknown {
                UnknownId::Drop => Ok(String::new()),
                UnknownId::Reject => self.reject_unknown(token_id),
            };
        };
        let flag = entry.flag();
        if flag.wrapping_sub(TEXT) < self.fast_limit {
            return Ok(self.table.text_at(entry).to_owned());
        }
        if flag >= SPECIAL_TEXT {
            if self.skip_special_tokens && flag != ABSENT {
                return Ok(String::new());
            }
            if flag == ABSENT {
                return match self.unknown {
                    UnknownId::Drop => Ok(String::new()),
                    UnknownId::Reject => self.reject_unknown(token_id),
                };
            }
        }
        Ok(self.step_owned_withheld(entry))
    }

    fn step_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        self.fed += 1;
        let Some(entry) = self.table.packed(token_id) else {
            return match self.unknown {
                UnknownId::Drop => Ok(false),
                UnknownId::Reject => self.reject_unknown(token_id),
            };
        };
        let flag = entry.flag();
        if flag.wrapping_sub(TEXT) < self.fast_limit {
            let text = self.table.text_at(entry);
            // Never taken, since only non-empty text enters the text store; kept because without it
            // the compiler spills registers around `push_str`.
            if text.is_empty() {
                return Ok(false);
            }
            out.push_str(text);
            return Ok(true);
        }
        if flag >= SPECIAL_TEXT {
            if self.skip_special_tokens && flag != ABSENT {
                return Ok(false);
            }
            if flag == ABSENT {
                return match self.unknown {
                    UnknownId::Drop => Ok(false),
                    UnknownId::Reject => self.reject_unknown(token_id),
                };
            }
        }
        Ok(self.step_withheld(entry, out))
    }

    fn finish_into(&mut self, out: &mut String) -> Result<bool> {
        if self.fast_limit != 0 {
            return Ok(false);
        }
        if self.fed as u64 == self.pending.seed_fed() {
            self.reset();
            return Ok(false);
        }
        let deferred_len = usize::from(self.deferred_len);
        if deferred_len != 0 {
            let deferred_start = self.pending.checked;
            let first_token = &self.table.bytes[deferred_start..deferred_start + deferred_len];
            let tail_len = trailing_lead_len(first_token);
            let prefix_len = deferred_len - tail_len;
            if prefix_len != 0 {
                out.push_str(
                    &self.table.incomplete_text[deferred_start..deferred_start + prefix_len],
                );
            }
            self.clear_deferred();
            return Ok(prefix_len != 0);
        }
        let end = cut_start(&self.pending.bytes);
        out.push_str(&String::from_utf8_lossy(&self.pending.bytes[..end]));
        self.pending.clear();
        self.fast_limit = active_limit(self.skip_special_tokens);
        Ok(end != 0)
    }

    fn reset(&mut self) {
        self.deferred_len = 0;
        self.deferred_extra_len = 0;
        self.pending.clear();
        self.pending.clear_empty_seed_fed();
        self.fast_limit = active_limit(self.skip_special_tokens);
        self.fed = 0;
        self.reported = false;
    }

    fn pending_mark_pos(&self) -> usize {
        if self.fast_limit != 0 || self.fed as u64 == self.pending.seed_fed() {
            return 0;
        }
        let deferred_len = usize::from(self.deferred_len);
        if deferred_len != 0 {
            return deferred_len + usize::from(self.deferred_extra_len);
        }
        self.pending.bytes.len()
    }

    fn step_with_marks_into(
        &mut self,
        token_id: TokenIdType,
        marks: &mut Vec<(usize, usize)>,
        resolved: &mut Vec<Range<usize>>,
        out: &mut String,
    ) -> Result<(bool, usize)> {
        if self.fast_limit != 0 {
            let appended = self.step_into(token_id, out)?;
            if appended && !marks.is_empty() {
                for _ in marks.drain(..) {
                    resolved.push(0..0);
                }
            }
            return Ok((appended, 0));
        }
        self.fed += 1;
        let Some(entry) = self.table.packed(token_id) else {
            return match self.unknown {
                UnknownId::Drop => Ok((false, 0)),
                UnknownId::Reject => self.reject_unknown(token_id).map(|()| (false, 0)),
            };
        };
        let flag = entry.flag();
        if flag >= SPECIAL_TEXT {
            if self.skip_special_tokens && flag != ABSENT {
                return Ok((false, 0));
            }
            if flag == ABSENT {
                return match self.unknown {
                    UnknownId::Drop => Ok((false, 0)),
                    UnknownId::Reject => self.reject_unknown(token_id).map(|()| (false, 0)),
                };
            }
        }
        self.materialize_deferred();
        let prev_raw_len = self.pending.bytes.len();
        let bytes = if flag == BYTES || flag == SPECIAL_BYTES {
            &self.table.bytes[entry.span()]
        } else if flag.wrapping_sub(TEXT) < 2 {
            &self.table.text.as_bytes()[entry.span()]
        } else {
            self.table.overflow_bytes(entry)
        };
        let before = out.len();
        self.pending.bytes.extend_from_slice(bytes);
        let emitted = match self.pending.settled_str(|| true) {
            Settled::Pending => false,
            Settled::Valid(text) => {
                out.push_str(text);
                true
            }
            Settled::Lossy => {
                #[cfg(test)]
                count_validated(self.pending.bytes.len());
                match String::from_utf8_lossy(&self.pending.bytes) {
                    Cow::Borrowed(text) => out.push_str(text),
                    Cow::Owned(text) => {
                        if !self.reported {
                            self.reported = true;
                            tracing::warn!(
                                token_index = self.fed - 1,
                                "invalid UTF-8 bytes in the token stream decoded to U+FFFD"
                            );
                        }
                        out.push_str(&text);
                    }
                }
                true
            }
        };
        if !emitted {
            return Ok((false, 0));
        }
        let emitted_len = out.len() - before;
        let prior =
            lossy_output_offset_at_raw(&self.pending.bytes, prev_raw_len, false).min(emitted_len);
        for (start_raw, end_raw) in marks.drain(..) {
            let s =
                lossy_output_offset_at_raw(&self.pending.bytes, start_raw, false).min(emitted_len);
            let e = lossy_output_offset_at_raw(&self.pending.bytes, end_raw, true)
                .min(emitted_len)
                .max(s);
            resolved.push(s..e);
        }
        self.pending.clear();
        self.fast_limit = active_limit(self.skip_special_tokens);
        Ok((true, prior))
    }

    fn finish_with_marks_into(
        &mut self,
        marks: &mut Vec<(usize, usize)>,
        resolved: &mut Vec<Range<usize>>,
        out: &mut String,
    ) -> Result<bool> {
        if self.fast_limit != 0 || self.fed as u64 == self.pending.seed_fed() {
            let had = self.finish_into(out)?;
            for _ in marks.drain(..) {
                resolved.push(0..0);
            }
            return Ok(had);
        }
        if marks.is_empty() {
            return self.finish_into(out);
        }
        self.materialize_deferred();
        let end = cut_start(&self.pending.bytes);
        let raw = &self.pending.bytes[..end];
        let before = out.len();
        out.push_str(&String::from_utf8_lossy(raw));
        let emitted_len = out.len() - before;
        for (start_raw, end_raw) in marks.drain(..) {
            let s = lossy_output_offset_at_raw(raw, start_raw, false).min(emitted_len);
            let e = lossy_output_offset_at_raw(raw, end_raw, true)
                .min(emitted_len)
                .max(s);
            resolved.push(s..e);
        }
        self.pending.clear();
        self.fast_limit = active_limit(self.skip_special_tokens);
        Ok(end != 0)
    }

    fn seed(&mut self, ids: &[TokenIdType]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let skip = self.skip_special_tokens;
        let reject = matches!(self.unknown, UnknownId::Reject);
        let base_fed = self.fed;
        for (offset, &id) in ids.iter().enumerate() {
            let Some(entry) = self.table.packed(id) else {
                if reject {
                    return Err(self.reject_unknown_seed(id));
                }
                continue;
            };
            let flag = entry.flag();
            if flag.wrapping_sub(TEXT) < self.fast_limit {
                continue;
            }
            if flag >= SPECIAL_TEXT {
                if skip && flag != ABSENT {
                    continue;
                }
                if flag == ABSENT {
                    if reject {
                        return Err(self.reject_unknown_seed(id));
                    }
                    continue;
                }
            }
            self.seed_entry(entry, base_fed + offset);
        }
        self.fed = base_fed + ids.len();
        if self.fast_limit != 0 {
            self.pending.clear_empty_seed_fed();
        } else if (self.fed as u64) <= u64::from(u32::MAX) {
            self.pending.record_low_seed_fed(self.fed as u32);
        } else {
            return self.record_high_seed_fed(ids.len());
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use tokenizers::{
        decoders::{byte_level::ByteLevel as ByteLevelDecoder, metaspace::Metaspace},
        models::bpe::{Merges, Vocab, BPE},
        pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer,
        AddedToken,
    };

    use super::*;
    use crate::traits::Decoder;

    impl ByteLevelIncremental {
        fn pending(&self) -> Vec<u8> {
            if self.deferred_len != 0 {
                let start = self.pending.checked;
                let base = &self.table.bytes[start..start + usize::from(self.deferred_len)];
                let extra_len = usize::from(self.deferred_extra_len);
                let mut combined = Vec::with_capacity(base.len() + extra_len);
                combined.extend_from_slice(base);
                combined.extend_from_slice(&self.deferred_extra[..extra_len]);
                return combined;
            }
            self.pending.bytes.clone()
        }

        fn checked_bytes(&self) -> usize {
            if self.deferred_len != 0 {
                0
            } else {
                self.pending.checked
            }
        }
    }

    pub(crate) const SPECIAL: &str = "<|im_end|>";
    const ADDED: &str = "<tool>";

    #[test]
    fn the_decode_walk_agrees_with_the_decode_lookups_with_and_without_the_listing() {
        use crate::word_cache::{decode_entries, Listing};
        let mut tokenizer = byte_level_tokenizer();
        let vocab: Vocab = tokenizer.get_vocab(false).into_iter().collect();
        let listing = Listing::of(&vocab).expect("a dense vocabulary lists");
        assert_eq!(listing.len() as usize, vocab.len());
        let model_token = listing.get(1).expect("a model token").to_owned();
        let long = format!("<{}>", "x".repeat(130));
        tokenizer
            .add_tokens([AddedToken::from(ADDED, false)])
            .expect("add token");
        tokenizer
            .add_special_tokens([
                AddedToken::from(model_token.as_str(), true),
                AddedToken::from(long.as_str(), true),
                AddedToken::from("<again>", true),
            ])
            .expect("add special tokens");
        tokenizer
            .add_tokens([AddedToken::from("<again>", false)])
            .expect("add the token again");
        let added = tokenizer.get_added_vocabulary();
        assert_eq!(tokenizer.token_to_id(&model_token), Some(1));
        assert!(added.is_special_token("<again>"));
        let again = tokenizer.token_to_id("<again>").expect("an id");
        assert!(!added.get_added_tokens_decoder()[&again].special);
        let model_max_id = Some(listing.len() - 1);
        let max_id = max_token_id(&tokenizer, model_max_id).expect("ids");
        assert!(
            max_id >= listing.len(),
            "the added tokens sit past the model's ids"
        );
        let expected: Vec<Option<(String, bool)>> = (0..=max_id)
            .map(|id| {
                let token = tokenizer.id_to_token(id)?;
                let special = added.is_special_token(&token);
                Some((token, special))
            })
            .collect();
        assert!(
            expected
                .iter()
                .flatten()
                .filter(|(_, special)| *special)
                .count()
                >= 3
        );
        for read in [Some(&listing), None] {
            let walked: Vec<Option<(String, bool)>> = decode_entries(&tokenizer, read, max_id)
                .map(|entry| entry.map(|(token, special)| (token.into_owned(), special)))
                .collect();
            assert_eq!(walked, expected, "listed: {}", read.is_some());
        }
        let listed = ByteLevelTable::build_with_max_id(&tokenizer, model_max_id, Some(&listing))
            .expect("a byte-level table");
        let swept = ByteLevelTable::build_with_max_id(&tokenizer, model_max_id, None)
            .expect("a byte-level table");
        for id in 0..=max_id + 1 {
            assert_eq!(listed.token_bytes(id), swept.token_bytes(id), "id {id}");
        }
    }

    fn alphabet() -> Vec<char> {
        let mut chars: Vec<(u8, char)> = CHAR_BYTES
            .iter()
            .enumerate()
            .filter_map(|(code, byte)| {
                byte.map(|b| (b, char::from_u32(code as u32).expect("alphabet char")))
            })
            .collect();
        chars.sort_unstable();
        chars.into_iter().map(|(_, c)| c).collect()
    }

    pub(crate) fn byte_level_tokenizer() -> HfTokenizer {
        byte_level_tokenizer_with(&[])
    }

    fn replacement_runs_tokenizer() -> HfTokenizer {
        byte_level_tokenizer_with(&[("ï¿½", "ï¿½"), ("ï¿½ï¿½", "ï¿½"), ("ï¿½ï¿½", "ï¿½ï¿½")])
    }

    fn byte_level_tokenizer_with(more_merges: &[(&str, &str)]) -> HfTokenizer {
        let mut vocab = Vocab::default();
        for (id, ch) in alphabet().into_iter().enumerate() {
            vocab.insert(ch.to_string(), id as u32);
        }
        let merge_pairs = [
            ("h", "e"),
            ("he", "l"),
            ("hel", "l"),
            ("hell", "o"),
            ("Ġ", "w"),
            ("Ġw", "o"),
            ("Ġwo", "r"),
            ("Ġwor", "l"),
            ("Ġworl", "d"),
            ("Ã", "©"),
            ("ð", "Ł"),
            ("Ġ", "à"),
            ("ï", "¿"),
            ("ï¿", "½"),
        ];
        let mut merges = Merges::new();
        for &(a, b) in merge_pairs.iter().chain(more_merges) {
            let merged = format!("{a}{b}");
            let next = vocab.len() as u32;
            vocab.insert(merged, next);
            merges.push((a.to_string(), b.to_string()));
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .expect("bpe");
        let mut tokenizer = HfTokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(ByteLevelPreTokenizer::default()));
        tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
        tokenizer
            .add_special_tokens([AddedToken::from(SPECIAL, true)])
            .expect("add special token");
        tokenizer
            .add_tokens([AddedToken::from(ADDED, false)])
            .expect("add token");
        tokenizer
    }

    fn stream(table: &Arc<ByteLevelTable>, ids: &[u32], skip: bool) -> (Vec<String>, Vec<u8>) {
        let mut dec = ByteLevelIncremental::new(Arc::clone(table), skip, UnknownId::Drop);
        let steps = ids.iter().map(|&id| dec.step(id).expect("step")).collect();
        (steps, dec.pending().to_vec())
    }

    pub(crate) fn byte_token(byte: u8) -> String {
        alphabet()
            .into_iter()
            .find(|&c| CHAR_BYTES[c as usize] == Some(byte))
            .expect("every byte has a char")
            .to_string()
    }

    pub(crate) fn bytes_of(tokenizer: &HfTokenizer, ids: &[u32], skip: bool) -> Vec<u8> {
        let added = tokenizer.get_added_tokens_decoder();
        ids.iter()
            .filter(|id| !(skip && added.get(id).is_some_and(|token| token.special)))
            .flat_map(|&id| {
                let token = tokenizer.id_to_token(id).expect("a vocabulary id");
                token
                    .chars()
                    .map(|c| CHAR_BYTES[c as usize].expect("a byte-level char"))
                    .collect::<Vec<u8>>()
            })
            .collect()
    }

    fn hf_steps(tokenizer: &HfTokenizer, ids: &[u32], skip: bool) -> Vec<String> {
        let mut window = Vec::new();
        let mut prefix = String::new();
        let mut prefix_index = 0;
        ids.iter()
            .map(|&id| {
                tokenizers::tokenizer::step_decode_stream(
                    tokenizer,
                    vec![id],
                    skip,
                    &mut window,
                    &mut prefix,
                    &mut prefix_index,
                )
                .expect("hf step")
                .unwrap_or_default()
            })
            .collect()
    }

    #[test]
    fn cut_start_finds_the_character_the_end_cut() {
        let kept: [&[u8]; 8] = [
            b"",
            b"abc",
            "\u{E9}".as_bytes(),
            &[0xA9],
            &[0xA9, 0xA9],
            &[0xED, 0xA0],
            "\u{FFFD}".as_bytes(),
            &[0xF0, 0x9F, 0x41],
        ];
        for bytes in kept {
            assert_eq!(cut_start(bytes), bytes.len(), "{bytes:02X?}");
        }
        let cut: [(&[u8], usize); 8] = [
            (&[0xC3], 0),
            (&[0x41, 0xC3], 1),
            (&[0xF0, 0x9F], 0),
            (&[0xF0, 0x9F, 0x98], 0),
            (&[0x20, 0xE0], 1),
            (&[0xA9, 0xF0, 0x9F], 1),
            (&[0xE0, 0xB5, 0x8D, 0xE0, 0xB4], 3),
            (&[0xEF, 0xBF, 0xBD, 0xE2, 0x80], 3),
        ];
        for (bytes, start) in cut {
            assert_eq!(cut_start(bytes), start, "{bytes:02X?}");
        }
    }

    #[test]
    fn alphabet_matches_tokenizers() {
        let ours: HashMap<char, u8> = alphabet()
            .into_iter()
            .map(|c| (c, CHAR_BYTES[c as usize].expect("mapped")))
            .collect();
        let theirs = ByteLevelPreTokenizer::alphabet();
        assert_eq!(ours.len(), 256);
        assert_eq!(theirs.len(), 256);
        for ch in theirs {
            assert!(ours.contains_key(&ch), "{ch:?} missing from our alphabet");
        }
        assert_eq!(ours[&'A'], b'A');
        assert_eq!(ours[&'\u{100}'], 0);
        assert_eq!(ours[&'\u{120}'], b' ');
    }

    #[test]
    fn whole_tokens_live_in_the_text_store_and_the_rest_in_the_byte_store() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("byte-level table");
        let id = |token: &str| tokenizer.token_to_id(token).expect(token);
        let is_text = |token: &str| {
            let (piece, _) = table.entry(id(token)).expect("in the vocabulary");
            matches!(piece, Piece::Text(_))
        };
        assert!(is_text("hello"));
        assert!(is_text("Ġworld"));
        assert!(is_text("Ã©"));
        assert!(is_text("a"));
        assert!(!is_text("ðŁ"));
        assert!(!is_text("Ġà"));
        assert!(!is_text("ï¿½"));
        for token in ["hello", "Ã©", "ðŁ", "ï¿½"] {
            let mut expected = Vec::new();
            push_token_bytes(token, &mut expected);
            let (piece, _) = table.entry(id(token)).expect("in the vocabulary");
            assert_eq!(piece.as_bytes(), expected.as_slice(), "{token}");
            let (bytes, _) = table.token_bytes(id(token)).expect("in the vocabulary");
            assert_eq!(bytes, expected.as_slice(), "{token}");
        }
        let mut dec = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        assert_eq!(dec.step(id("hello")).unwrap(), "hello");
        assert!(dec.pending().is_empty());
    }

    #[test]
    fn the_text_index_answers_every_byte_string_with_its_lowest_id() {
        let mut wrapped = false;
        for ids in 0..=64_u32 {
            let mut builder = ByteLevelTableBuilder::with_capacity(ids as usize);
            let mut lowest = HashMap::new();
            for id in 0..ids {
                if id % 5 == 4 {
                    builder.push_absent();
                    continue;
                }
                let pair = id / 2;
                let bytes = if pair % 2 == 0 {
                    format!("t{pair}").into_bytes()
                } else {
                    vec![0xFF, pair as u8]
                };
                builder.push(&bytes, false);
                lowest.entry(bytes).or_insert(id);
            }
            let table = builder.finish();
            let (index, _) = TextIndex::build(&*table);
            for (bytes, &id) in &lowest {
                assert_eq!(index.get(&*table, bytes), Some(id), "of {ids} ids");
                let at = index
                    .slots
                    .iter()
                    .position(|slot| slot & index.id_mask() == id);
                wrapped |= at.is_some_and(|at| at < index.place(bytes).0);
            }
            for miss in [&b""[..], b"t1", &[0xFF]] {
                assert_eq!(index.get(&*table, miss), None, "of {ids} ids");
            }
        }
        assert!(wrapped, "no probe went round the end of its slots");
    }

    #[test]
    fn only_byte_level_decoders_get_a_table() {
        let tokenizer = byte_level_tokenizer();
        assert!(ByteLevelTable::build(&tokenizer).is_some());
        let mut metaspace = byte_level_tokenizer();
        metaspace.with_decoder(Some(Metaspace::default()));
        assert!(ByteLevelTable::build(&metaspace).is_none());
        let mut none = byte_level_tokenizer();
        none.with_decoder(None::<ByteLevelDecoder>);
        assert!(ByteLevelTable::build(&none).is_none());
    }

    fn reference_step(
        dec: &mut ByteLevelIncremental,
        token_id: TokenIdType,
    ) -> Result<Option<String>> {
        let Some((piece, special)) = dec.table.entry(token_id) else {
            return match dec.unknown {
                UnknownId::Drop => {
                    dec.fed += 1;
                    Ok(None)
                }
                UnknownId::Reject => Err(anyhow!("unknown token id {token_id}")),
            };
        };
        dec.fed += 1;
        if dec.skip_special_tokens && special {
            return Ok(None);
        }
        if dec.pending.bytes.is_empty() {
            if let Piece::Text(text) = piece {
                return Ok(Some(text.to_owned()));
            }
        }
        dec.pending.bytes.extend_from_slice(piece.as_bytes());
        if !dec.pending.settled(|| dec.fast_limit == 0) {
            if !dec.pending.bytes.is_empty() {
                dec.fast_limit = 0;
            }
            return Ok(None);
        }
        let text = match String::from_utf8_lossy(&dec.pending.bytes) {
            Cow::Borrowed(settled) => settled.to_owned(),
            Cow::Owned(settled) => {
                if !dec.reported {
                    dec.reported = true;
                }
                settled
            }
        };
        dec.pending.clear();
        dec.fast_limit = active_limit(dec.skip_special_tokens);
        Ok(Some(text))
    }

    #[test]
    fn step_into_takes_the_token_whole_exactly_where_the_piece_is_it() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("byte-level table");
        let special = tokenizer.token_to_id(SPECIAL).expect("the special token");
        let hello = tokenizer.token_to_id("hello").expect("a whole token");
        let lead = tokenizer
            .token_to_id(&byte_token(0xE2))
            .expect("a lead byte");
        let two_byte_lead = tokenizer
            .token_to_id(&byte_token(0xC3))
            .expect("a two-byte lead");
        let last = table.ids() - 1;
        let state = |dec: &ByteLevelIncremental| {
            let expected_limit = if dec.pending().is_empty() {
                active_limit(dec.skip_special_tokens)
            } else {
                0
            };
            assert_eq!(dec.fast_limit, expected_limit);
            (
                dec.pending().to_vec(),
                dec.checked_bytes(),
                dec.pending.ends_replaced,
                dec.fed,
                dec.reported,
            )
        };
        let mut whole = 0;
        let (mut withheld, mut valid, mut lossy, mut dropped, mut rejected) = (0, 0, 0, 0, 0);
        for (skip, unknown, name) in [
            (false, UnknownId::Drop, "drop"),
            (true, UnknownId::Drop, "drop"),
            (false, UnknownId::Reject, "reject"),
        ] {
            for prefix in [
                &[][..],
                &[lead],
                &[two_byte_lead],
                &[special],
                &[hello],
                &[lead, lead],
            ] {
                for id in (0..=last + 1).chain([last + 2, u32::MAX]) {
                    let mut into = ByteLevelIncremental::new(Arc::clone(&table), skip, unknown);
                    let mut owned = ByteLevelIncremental::new(Arc::clone(&table), skip, unknown);
                    let mut reference =
                        ByteLevelIncremental::new(Arc::clone(&table), skip, unknown);
                    for &before in prefix {
                        let mut sink = String::new();
                        into.step_into(before, &mut sink).expect("a step");
                        owned.step(before).expect("a step");
                        reference_step(&mut reference, before).expect("a step");
                    }
                    let what = format!("id {id} after {prefix:?}, skip {skip}, {name}");
                    let from_table = into.pending().is_empty()
                        && matches!(table.entry(id), Some((Piece::Text(_), _)));
                    let mut out = String::from("before");
                    let validated = validated_bytes();
                    let got_into = into.step_into(id, &mut out);
                    let into_validated = validated_bytes() - validated;
                    let validated = validated_bytes();
                    let got_owned = owned.step(id);
                    let owned_validated = validated_bytes() - validated;
                    if from_table {
                        assert_eq!(into_validated, 0, "step_into validated: {what}");
                        assert_eq!(owned_validated, 0, "step validated: {what}");
                        whole += 1;
                    }
                    let held = reference.pending.bytes.len();
                    let expected = reference_step(&mut reference, id);
                    match (got_into, got_owned, expected) {
                        (Ok(appended), Ok(owned_text), Ok(expected_text)) => {
                            let expected_text = expected_text.unwrap_or_default();
                            if from_table {
                            } else if expected_text.contains('\u{FFFD}') {
                                lossy += 1;
                            } else if !expected_text.is_empty() {
                                valid += 1;
                            } else if reference.pending.bytes.len() > held {
                                withheld += 1;
                            } else {
                                dropped += 1;
                            }
                            assert_eq!(&out["before".len()..], expected_text, "{what}");
                            assert_eq!(appended, !expected_text.is_empty(), "{what}");
                            assert_eq!(owned_text, expected_text, "{what}");
                        }
                        (Err(err_into), Err(err_owned), Err(err_expected)) => {
                            rejected += 1;
                            assert_eq!(out, "before", "error mutated out: {what}");
                            assert_eq!(err_into.to_string(), err_expected.to_string(), "{what}");
                            assert_eq!(err_owned.to_string(), err_expected.to_string(), "{what}");
                        }
                        (a, b, c) => panic!("{what}: {a:?} / {b:?} against {c:?}"),
                    }
                    assert_eq!(state(&into), state(&reference), "into state: {what}");
                    assert_eq!(state(&owned), state(&reference), "owned state: {what}");
                }
            }
        }
        assert!(whole > 256, "{whole} whole tokens walked");
        for (kind, count) in [
            ("withheld", withheld),
            ("settled as valid text", valid),
            ("settled with a replacement", lossy),
            ("dropped", dropped),
            ("rejected", rejected),
        ] {
            assert!(count > 0, "no step of the sweep was {kind}");
        }
    }

    #[test]
    fn invalid_utf8_sets_reported_flag_once_per_stream() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("byte-level table");
        let stray = tokenizer
            .token_to_id(&byte_token(0x80))
            .expect("a continuation byte");
        let h = tokenizer.token_to_id("h").expect("h");

        for use_step_into in [true, false] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
            let mut out = String::new();
            let feed = |dec: &mut ByteLevelIncremental, out: &mut String, id: u32| {
                if use_step_into {
                    dec.step_into(id, out).expect("step_into");
                } else {
                    out.push_str(&dec.step(id).expect("step"));
                }
            };

            assert!(!dec.reported, "step_into={use_step_into}");
            feed(&mut dec, &mut out, h);
            assert!(
                !dec.reported,
                "valid token set reported: step_into={use_step_into}"
            );
            feed(&mut dec, &mut out, stray);
            assert!(
                !dec.reported,
                "unsettled byte set reported: step_into={use_step_into}"
            );
            feed(&mut dec, &mut out, h);
            assert!(
                dec.reported,
                "first settled invalid run left reported clear: step_into={use_step_into}"
            );
            assert_eq!(dec.fed, 3, "step_into={use_step_into}");
            feed(&mut dec, &mut out, stray);
            feed(&mut dec, &mut out, h);
            assert!(dec.reported, "step_into={use_step_into}");
            assert_eq!(dec.fed, 5, "step_into={use_step_into}");
            assert_eq!(out, "h\u{FFFD}h\u{FFFD}h", "step_into={use_step_into}");
        }
    }

    #[test]
    fn reset_clears_reported_flag_and_fed_counter() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("byte-level table");
        let stray = tokenizer
            .token_to_id(&byte_token(0x80))
            .expect("a continuation byte");
        let h = tokenizer.token_to_id("h").expect("h");

        for use_step_into in [true, false] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
            let feed_all = |dec: &mut ByteLevelIncremental, ids: &[u32]| {
                let mut out = String::new();
                for &id in ids {
                    if use_step_into {
                        dec.step_into(id, &mut out).expect("step_into");
                    } else {
                        out.push_str(&dec.step(id).expect("step"));
                    }
                }
                out
            };

            assert_eq!(feed_all(&mut dec, &[h, h, stray, h]), "hh\u{FFFD}h");
            assert!(dec.reported, "step_into={use_step_into}");
            assert_eq!(dec.fed, 4, "step_into={use_step_into}");

            dec.reset();
            assert!(
                !dec.reported,
                "reset kept reported=true: step_into={use_step_into}"
            );
            assert_eq!(dec.fed, 0, "reset kept fed: step_into={use_step_into}");

            assert_eq!(feed_all(&mut dec, &[stray, h]), "\u{FFFD}h");
            assert!(dec.reported, "step_into={use_step_into}");
            assert_eq!(dec.fed, 2, "step_into={use_step_into}");
        }
    }

    #[test]
    fn packed_entry_round_trips_at_limits_and_spills_past_them() {
        for flag in [BYTES, TEXT, SPECIAL_TEXT, SPECIAL_BYTES] {
            let at_max_len = Entry::try_new(flag, 0, MAX_ENTRY_LEN).expect("max length fits");
            assert_eq!(at_max_len.flag(), flag);
            assert_eq!(at_max_len.start(), 0);
            assert_eq!(at_max_len.len(), MAX_ENTRY_LEN);
            assert!(!at_max_len.is_overflow());
            assert!(Entry::try_new(flag, 0, MAX_ENTRY_LEN + 1).is_none());

            let start = (u32::MAX as usize) - 16;
            let at_max_end = Entry::try_new(flag, start, u32::MAX as usize).expect("u32::MAX fits");
            assert_eq!(at_max_end.flag(), flag);
            assert_eq!(at_max_end.start(), start);
            assert_eq!(at_max_end.len(), 16);
            assert!(!at_max_end.is_overflow());
            #[cfg(target_pointer_width = "64")]
            {
                assert!(Entry::try_new(flag, start, u32::MAX as usize + 1).is_none());
                assert!(
                    Entry::try_new(flag, u32::MAX as usize + 1, u32::MAX as usize + 2).is_none()
                );
            }
        }

        for flag in [
            OVERFLOW_BYTES,
            OVERFLOW_TEXT,
            OVERFLOW_SPECIAL_TEXT,
            OVERFLOW_SPECIAL_BYTES,
        ] {
            let ov = Entry::overflow(flag, 123_456);
            assert_eq!(ov.flag(), flag);
            assert!(ov.is_overflow());
            assert_eq!(ov.overflow_index(), 123_456);
            assert!(ov.flag().wrapping_sub(TEXT) >= 2);
        }

        for special in [false, true] {
            let mut text_over = ByteLevelTableBuilder::with_capacity(2);
            text_over.push(b"ok", false);
            text_over.push(&vec![b'a'; MAX_ENTRY_LEN + 1], special);
            let t = text_over.finish();
            assert_eq!(t.overflow.len(), 1);
            assert!(t.entries[1].is_overflow());
            assert_eq!(t.token_bytes(1).expect("id 1").0.len(), MAX_ENTRY_LEN + 1);
            assert_eq!(t.token_bytes(1).expect("id 1").1, special);

            let mut dec = ByteLevelIncremental::new(Arc::clone(&t), false, UnknownId::Drop);
            let mut out = String::new();
            let before_val = validated_bytes();
            assert!(dec.step_into(1, &mut out).expect("16 MiB overflow text"));
            assert_eq!(
                validated_bytes() - before_val,
                0,
                "16 MiB overflow text must not revalidate UTF-8, special={special}"
            );
            assert_eq!(
                dec.pending.bytes.capacity(),
                0,
                "16 MiB overflow text must not retain a pending buffer, special={special}"
            );
            assert_eq!(out.len(), MAX_ENTRY_LEN + 1);

            let mut byte_over = ByteLevelTableBuilder::with_capacity(2);
            byte_over.push(b"ok", false);
            let mut invalid = vec![b'a'; MAX_ENTRY_LEN + 1];
            invalid[0] = 0xFF;
            byte_over.push(&invalid, special);
            let b = byte_over.finish();
            assert_eq!(b.overflow.len(), 1);
            assert!(b.entries[1].is_overflow());
            assert_eq!(b.token_bytes(1).expect("id 1").0.len(), MAX_ENTRY_LEN + 1);
            assert_eq!(b.token_bytes(1).expect("id 1").1, special);

            let mut at_limit = ByteLevelTableBuilder::with_capacity(1);
            at_limit.push(&vec![b'x'; MAX_ENTRY_LEN], special);
            let table = at_limit.finish();
            assert!(table.overflow.is_empty());
            assert!(!table.entries[0].is_overflow());
            assert_eq!(table.token_bytes(0).expect("id 0").0.len(), MAX_ENTRY_LEN);
        }
    }

    #[test]
    fn oversized_entries_decode_and_stream_identically_to_packed_entries() {
        use std::any::Any;

        use crate::{
            sequence::Sequence,
            stop::{StopSequenceConfig, StopSequenceDecoder},
            traits::{Decoder, Encoder, Encoding, SpecialTokens, Tokenizer},
        };

        struct TableTok(Arc<ByteLevelTable>, SpecialTokens);
        impl Encoder for TableTok {
            fn encode(&self, _: &str, _: bool) -> Result<Encoding> {
                Err(anyhow!("unused in decode test"))
            }
            fn encode_batch(&self, _: &[&str], _: bool) -> Result<Vec<Encoding>> {
                Err(anyhow!("unused in decode test"))
            }
        }
        impl Decoder for TableTok {
            fn decode(&self, ids: &[TokenIdType], skip: bool) -> Result<String> {
                Ok(self.0.decode(ids, skip))
            }
            fn incremental_decoder(&self, skip: bool) -> Option<Box<dyn IncrementalDecoder>> {
                Some(Box::new(ByteLevelIncremental::new(
                    Arc::clone(&self.0),
                    skip,
                    UnknownId::Drop,
                )))
            }
        }
        impl Tokenizer for TableTok {
            fn vocab_size(&self) -> usize {
                self.0.ids() as usize
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                &self.1
            }
            fn token_to_id(&self, _: &str) -> Option<TokenIdType> {
                None
            }
            fn id_to_token(&self, _: TokenIdType) -> Option<String> {
                None
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }

        let items: [Option<(&[u8], bool)>; 10] = [
            Some((b"hi", false)),                                       // 0: packed TEXT
            Some((&[0xC3], false)),           // 1: packed BYTES (lead of 'é')
            Some((&[0xA9], false)),           // 2: packed BYTES (cont of 'é')
            Some((b"<|s|>", true)),           // 3: packed SPECIAL_TEXT
            None,                             // 4: ABSENT hole
            Some((b"OVER_TEXT_0", false)),    // 5: len-overflow TEXT (overflow[0])
            Some((b"<|OVER_SPEC_T|>", true)), // 6: len-overflow SPECIAL_TEXT (overflow[1])
            Some((&[0xC3, 0xA9, b'B', b'Y', b'T', b'E', 0xC3], false)), // 7: len-overflow BYTES ending in cut 0xC3 (overflow[2])
            Some((&[0xE2, 0x82, 0xAC, b'S', b'P', 0xFF, b'!'], true)), // 8: len-overflow SPECIAL_BYTES (overflow[3])
            Some((b"tail", false)), // 9: short token past store max_end=12 (overflow[4])
        ];

        let mut b_packed = ByteLevelTableBuilder::with_capacity(items.len());
        let mut b_over = ByteLevelTableBuilder::with_limits(items.len(), 12, 6);
        for item in items {
            match item {
                Some((bytes, sp)) => {
                    b_packed.push(bytes, sp);
                    b_over.push(bytes, sp);
                }
                None => {
                    b_packed.push_absent();
                    b_over.push_absent();
                }
            }
        }
        let packed = b_packed.finish();
        let over = b_over.finish();
        assert!(packed.overflow.is_empty());
        assert_eq!(over.overflow.len(), 5);
        for id in [5usize, 6, 7, 8, 9] {
            assert!(over.entries[id].is_overflow(), "id {id} must spill");
            assert!(
                over.entries[id].flag().wrapping_sub(TEXT) >= 2,
                "id {id} must never pass fast road"
            );
        }

        let (idx_over, _) = TextIndex::build(&*over);
        for (id, item) in items.iter().enumerate() {
            let id = id as u32;
            assert_eq!(over.token_bytes(id), packed.token_bytes(id));
            if let Some((bytes, _)) = item {
                assert_eq!(idx_over.get(&*over, bytes), Some(id));
            }
        }

        let streams: &[&[u32]] = &[
            &[0, 5, 6, 9, 0],
            &[5, 1, 6, 2, 9],
            &[0, 7, 2, 8, 9],
            &[6, 8, 5, 4, 99, 9],
            &[1, 5, 2, 7, 6, 2],
            &[7],
        ];
        let tok_packed: Arc<dyn Tokenizer> =
            Arc::new(TableTok(Arc::clone(&packed), SpecialTokens::default()));
        let tok_over: Arc<dyn Tokenizer> =
            Arc::new(TableTok(Arc::clone(&over), SpecialTokens::default()));

        for skip in [false, true] {
            for &ids in streams {
                assert_eq!(over.decode(ids, skip), packed.decode(ids, skip));

                let mut d_into_p =
                    ByteLevelIncremental::new(Arc::clone(&packed), skip, UnknownId::Drop);
                let mut d_into_o =
                    ByteLevelIncremental::new(Arc::clone(&over), skip, UnknownId::Drop);
                let mut d_own_o =
                    ByteLevelIncremental::new(Arc::clone(&over), skip, UnknownId::Drop);
                let mut seq_o = Sequence::new_with_options(Arc::clone(&tok_over), skip);
                let mut seq_p = Sequence::new_with_options(Arc::clone(&tok_packed), skip);
                let mut stop_o = StopSequenceDecoder::new(
                    Arc::clone(&tok_over),
                    StopSequenceConfig::default(),
                    skip,
                );
                let mut stop_p = StopSequenceDecoder::new(
                    Arc::clone(&tok_packed),
                    StopSequenceConfig::default(),
                    skip,
                );

                let (mut out_p, mut out_o, mut s_p, mut s_o, mut st_p, mut st_o) = (
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                );
                for &id in ids {
                    let bp = d_into_p.step_into(id, &mut out_p).unwrap();
                    let p0 = out_o.len();
                    let bo = d_into_o.step_into(id, &mut out_o).unwrap();
                    let own = d_own_o.step(id).unwrap();
                    assert_eq!(bo, bp, "skip={skip} ids={ids:?} id={id}");
                    assert_eq!(out_o, out_p, "step_into skip={skip} ids={ids:?} id={id}");
                    assert_eq!(
                        own,
                        &out_o[p0..],
                        "owned step skip={skip} ids={ids:?} id={id}"
                    );

                    assert_eq!(
                        seq_o.append_token_into(id, &mut s_o).unwrap(),
                        seq_p.append_token_into(id, &mut s_p).unwrap(),
                    );
                    assert_eq!(s_o, s_p);

                    stop_o.process_token_into(id, &mut st_o).unwrap();
                    stop_p.process_token_into(id, &mut st_p).unwrap();
                    assert_eq!(st_o, st_p);
                }
                assert_eq!(
                    d_into_o.finish_into(&mut out_o).unwrap(),
                    d_into_p.finish_into(&mut out_p).unwrap()
                );
                assert_eq!(out_o, out_p);
                assert_eq!(seq_o.finish().unwrap(), seq_p.finish().unwrap());
                stop_o.finish_into(&mut st_o).unwrap();
                stop_p.finish_into(&mut st_p).unwrap();
                assert_eq!(st_o, st_p);
                if ids == [7] {
                    assert_eq!(st_o, "\u{00E9}BYTE");
                }

                for k in 0..=ids.len() {
                    let (seed_ids, tail_ids) = ids.split_at(k);
                    let mut d_o =
                        ByteLevelIncremental::new(Arc::clone(&over), skip, UnknownId::Drop);
                    let mut d_p =
                        ByteLevelIncremental::new(Arc::clone(&packed), skip, UnknownId::Drop);
                    d_o.seed(seed_ids).unwrap();
                    d_p.seed(seed_ids).unwrap();
                    assert_eq!(
                        d_o.pending(),
                        d_p.pending(),
                        "seed pending skip={skip} ids={ids:?} k={k}"
                    );
                    assert_eq!(d_o.fed, d_p.fed);
                    assert_eq!(d_o.reported, d_p.reported);

                    let (mut o_out, mut p_out) = (String::new(), String::new());
                    for &id in tail_ids {
                        assert_eq!(
                            d_o.step_into(id, &mut o_out).unwrap(),
                            d_p.step_into(id, &mut p_out).unwrap(),
                            "seeded step skip={skip} ids={ids:?} k={k} id={id}"
                        );
                        assert_eq!(
                            o_out, p_out,
                            "seeded out skip={skip} ids={ids:?} k={k} id={id}"
                        );
                    }
                    assert_eq!(
                        d_o.finish_into(&mut o_out).unwrap(),
                        d_p.finish_into(&mut p_out).unwrap(),
                        "seeded finish skip={skip} ids={ids:?} k={k}"
                    );
                    assert_eq!(o_out, p_out);

                    let mut imm_o =
                        ByteLevelIncremental::new(Arc::clone(&over), skip, UnknownId::Drop);
                    imm_o.seed(seed_ids).unwrap();
                    let mut imm_out = String::new();
                    assert!(!imm_o.finish_into(&mut imm_out).unwrap());
                    assert!(imm_out.is_empty());
                }
            }

            let overflow_text_ids: &[u32] = if skip { &[5, 9] } else { &[5, 6, 9] };
            for &id in overflow_text_ids {
                let mut d_into =
                    ByteLevelIncremental::new(Arc::clone(&over), skip, UnknownId::Drop);
                let mut d_own = ByteLevelIncremental::new(Arc::clone(&over), skip, UnknownId::Drop);
                let mut d_seed =
                    ByteLevelIncremental::new(Arc::clone(&over), skip, UnknownId::Drop);
                let mut out = String::new();
                let v0 = validated_bytes();
                assert!(d_into.step_into(id, &mut out).unwrap());
                assert_eq!(validated_bytes() - v0, 0, "step_into validated id={id}");
                assert_eq!(d_into.pending.bytes.capacity(), 0, "step_into cap id={id}");
                let v1 = validated_bytes();
                let owned = d_own.step(id).unwrap();
                assert_eq!(validated_bytes() - v1, 0, "step validated id={id}");
                assert_eq!(d_own.pending.bytes.capacity(), 0, "step cap id={id}");
                assert_eq!(owned, out);
                let v2 = validated_bytes();
                d_seed.seed(&[id]).unwrap();
                assert_eq!(validated_bytes() - v2, 0, "seed validated id={id}");
                assert_eq!(d_seed.pending.bytes.capacity(), 0, "seed cap id={id}");
            }
        }
    }

    #[test]
    fn finish_into_restores_fast_road_for_reuse() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("byte-level table");
        let lead = tokenizer.token_to_id(&byte_token(0xE2)).expect("lead");
        let hello = tokenizer.token_to_id("hello").expect("hello");
        let special = tokenizer.token_to_id(SPECIAL).expect("special");

        for skip in [false, true] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(lead, &mut out).expect("lead"));
            assert_eq!(dec.fast_limit, 0);
            assert!(!dec.finish_into(&mut out).expect("finish drops cut lead"));
            assert_eq!(dec.fast_limit, active_limit(skip));
            assert!(dec.step_into(hello, &mut out).expect("hello after finish"));
            let sp = dec
                .step_into(special, &mut out)
                .expect("special after finish");
            assert_eq!(sp, !skip);
            assert_eq!(out, if skip { "hello" } else { "hello<|im_end|>" });
        }
    }

    #[test]
    fn text_streams_match_tokenizers_step_for_step() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let texts = [
            "hello world",
            "héllo wörld, naïve café",
            "emoji 😀 and 👍🏽 and ✨",
            "日本語のテキストと한국어",
            "tabs\tand\nnewlines\r\n",
            &format!("hello{SPECIAL} world {ADDED} done{SPECIAL}"),
            "",
        ];
        for text in texts {
            let ids = tokenizer
                .encode(text, false)
                .expect("encode")
                .get_ids()
                .to_vec();
            for skip in [false, true] {
                let (steps, pending) = stream(&table, &ids, skip);
                assert!(pending.is_empty(), "{text:?}: pending {pending:?}");
                assert_eq!(
                    steps,
                    hf_steps(&tokenizer, &ids, skip),
                    "{text:?} skip={skip}"
                );
                assert_eq!(
                    steps.concat(),
                    tokenizer.decode(&ids, skip).expect("decode"),
                    "{text:?} skip={skip}"
                );
            }
        }
    }

    #[test]
    fn arbitrary_id_streams_match_full_decode() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let vocab_len = tokenizer.get_vocab_size(true) as u32;
        let mut state = 0x9E37_79B9u32;
        for round in 0..400 {
            let len = 1 + round % 40;
            let ids: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    if state.is_multiple_of(50) {
                        vocab_len + state % 7
                    } else {
                        state % vocab_len
                    }
                })
                .collect();
            for skip in [false, true] {
                let (steps, pending) = stream(&table, &ids, skip);
                let full = tokenizer.decode(&ids, skip).expect("decode");
                let ours = steps.concat() + &String::from_utf8_lossy(&pending);
                assert_eq!(ours, full, "ids={ids:?} skip={skip}");
                assert_eq!(
                    steps,
                    hf_steps(&tokenizer, &ids, skip),
                    "ids={ids:?} skip={skip}"
                );
            }
        }
    }

    #[test]
    fn full_decode_matches_hf_at_byte_boundaries() {
        let mut tokenizer = byte_level_tokenizer();
        tokenizer
            .add_tokens([AddedToken::from("工具Ġ", false)])
            .expect("add Unicode token");
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let smg = crate::HuggingFaceTokenizer::from_tokenizer(tokenizer.clone());
        let special = tokenizer.token_to_id(SPECIAL).expect("special");
        let unicode = tokenizer.token_to_id("工具Ġ").expect("Unicode");
        for a in 0..256 {
            for b in 0..256 {
                for skip in [false, true] {
                    let ids = [a, special, b, u32::MAX, unicode];
                    let expected = tokenizer.decode(&ids, skip).expect("HF decode");
                    assert_eq!(table.decode(&ids, skip), expected, "{ids:?} {skip}");
                    assert_eq!(
                        Decoder::decode(&smg, &ids, skip).expect("SMG decode"),
                        expected
                    );
                }
            }
        }
        for ids in [vec![], vec![u32::MAX], vec![0xF0, 0x9F], vec![0xFF]] {
            assert_eq!(
                table.decode(&ids, false),
                tokenizer.decode(&ids, false).unwrap()
            );
        }
    }

    #[test]
    fn short_decode_is_sized_from_its_pieces() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let hello = tokenizer.token_to_id("hello").expect("hello");
        let world = tokenizer.token_to_id("Ġworld").expect("Ġworld");
        let special = tokenizer.token_to_id(SPECIAL).expect("special");
        for skip in [false, true] {
            let text = table.decode(&[hello, special, u32::MAX, world], skip);
            assert_eq!(text.capacity(), text.len(), "skip={skip}");
            let (text, _) = table
                .decode_known(&[hello, special, world], skip)
                .expect("every id known");
            assert_eq!(text.capacity(), text.len(), "decode_known skip={skip}");
        }
    }

    #[test]
    fn full_decode_drops_sparse_vocabulary_holes() {
        let model = BPE::builder()
            .vocab_and_merges(
                Vocab::from_iter([("a".to_owned(), 0), ("b".to_owned(), 2)]),
                vec![],
            )
            .build()
            .expect("sparse BPE");
        let mut tokenizer = HfTokenizer::new(model);
        tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
        let smg = crate::HuggingFaceTokenizer::from_tokenizer(tokenizer.clone());
        for skip in [false, true] {
            let ids = [0, 1, 2, u32::MAX];
            assert_eq!(
                Decoder::decode(&smg, &ids, skip).unwrap(),
                tokenizer.decode(&ids, skip).unwrap()
            );
        }
    }

    #[test]
    fn full_decode_preserves_non_byte_level_decoder() {
        let mut tokenizer = byte_level_tokenizer();
        tokenizer.with_decoder(Some(Metaspace::default()));
        let smg = crate::HuggingFaceTokenizer::from_tokenizer(tokenizer.clone());
        let ids = [b'h' as u32, b'e' as u32, u32::MAX];
        assert_eq!(
            Decoder::decode(&smg, &ids, false).unwrap(),
            tokenizer.decode(&ids, false).unwrap()
        );
    }

    #[test]
    fn split_character_is_withheld_until_complete() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let c3 = tokenizer.token_to_id("Ã").expect("C3");
        let a9 = tokenizer.token_to_id("©").expect("A9");
        let mut dec = ByteLevelIncremental::new(table, false, UnknownId::Drop);
        assert_eq!(dec.step(c3).expect("step"), "");
        assert_eq!(dec.pending(), [0xC3]);
        assert_eq!(dec.step(a9).expect("step"), "é");
        assert!(dec.pending().is_empty());
        assert_eq!(dec.step(a9).expect("step"), "");
        assert_eq!(dec.pending(), [0xA9]);
        let h = tokenizer.token_to_id("h").expect("h");
        assert_eq!(dec.step(h).expect("step"), "\u{FFFD}h");
        assert!(dec.pending().is_empty());
        dec.step(c3).expect("step");
        dec.reset();
        assert!(dec.pending().is_empty());
    }

    #[test]
    fn the_end_drops_cut_characters_and_renders_invalid_bytes() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let id = |token: &str| tokenizer.token_to_id(token).expect("token");
        let h = id("h");
        let cases: [(Vec<u32>, &str); 4] = [
            (vec![h, id("Ã")], "h"),
            (vec![h, id("Ġà"), id("¤")], "h "),
            (vec![h, id("ðŁ"), id(&byte_token(0x98))], "h"),
            (vec![h, id("©")], "h\u{FFFD}"),
        ];
        for (ids, text) in cases {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
            let mut out = String::new();
            for &id in &ids {
                dec.step_into(id, &mut out).expect("step");
            }
            assert_eq!(out, "h", "{ids:?}: the cut bytes are held");
            assert_eq!(dec.finish_into(&mut out).expect("finish"), text.len() > 1);
            assert_eq!(out, text, "{ids:?}");
            assert!(dec.pending().is_empty());
            assert!(!dec.finish_into(&mut out).expect("a second finish"));
            assert_eq!(out, text);
        }
    }

    #[test]
    fn the_end_drops_a_cut_character_and_keeps_complete_text() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let id = |token: &str| tokenizer.token_to_id(token).expect("token");
        let mut dec = ByteLevelIncremental::new(table, false, UnknownId::Drop);
        let mut out = String::new();

        assert!(dec.step_into(id("h"), &mut out).expect("step"));
        assert!(!dec.step_into(id("Ġà"), &mut out).expect("step"));
        assert_eq!(out, "h");
        assert!(dec.finish_into(&mut out).expect("finish"));
        assert_eq!(out, "h ");
        assert!(!out.contains(char::REPLACEMENT_CHARACTER));
    }

    #[test]
    fn withholds_exactly_what_the_reference_withholds() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let id = |token: &str| tokenizer.token_to_id(token).expect("token");
        let space_lead = id("Ġà");
        let (a4, be) = (id("¤"), id("¾"));
        let fffd = id("ï¿½");
        let h = id("h");
        let cases: [&[u32]; 4] = [
            &[space_lead, a4, be, h],
            &[fffd, h],
            &[h, fffd, fffd, h],
            &[a4, space_lead, a4, be],
        ];
        for ids in cases {
            for skip in [false, true] {
                let (steps, pending) = stream(&table, ids, skip);
                assert_eq!(
                    steps,
                    hf_steps(&tokenizer, ids, skip),
                    "ids={ids:?} skip={skip}"
                );
                let ours = steps.concat() + &String::from_utf8_lossy(&pending);
                assert_eq!(ours, tokenizer.decode(ids, skip).expect("decode"));
            }
        }
        let (steps, _) = stream(&table, &[space_lead, a4, be, h], false);
        assert_eq!(steps, ["", "", " ा", "h"]);
        let (steps, _) = stream(&table, &[fffd, h], false);
        assert_eq!(steps, ["", "\u{FFFD}h"]);
    }

    #[test]
    fn unknown_ids_are_dropped_or_rejected_as_asked() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let beyond = tokenizer.get_vocab_size(true) as u32 + 3;
        let h = tokenizer.token_to_id("h").expect("h");
        let mut drop = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        assert_eq!(drop.step(beyond).expect("dropped"), "");
        assert_eq!(drop.step(h).expect("step"), "h");
        let mut reject = ByteLevelIncremental::new(table, false, UnknownId::Reject);
        assert_eq!(reject.step(h).expect("step"), "h");
        let err = reject.step(beyond).expect_err("rejected");
        assert!(err.to_string().contains("unknown token id"), "{err}");
    }

    #[test]
    fn special_tokens_follow_the_skip_flag() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let special = tokenizer.token_to_id(SPECIAL).expect("special id");
        let added = tokenizer.token_to_id(ADDED).expect("added id");
        let mut keep = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        assert_eq!(keep.step(special).expect("step"), SPECIAL);
        assert_eq!(keep.step(added).expect("step"), ADDED);
        let mut skip = ByteLevelIncremental::new(table, true, UnknownId::Drop);
        assert_eq!(skip.step(special).expect("step"), "");
        assert_eq!(skip.step(added).expect("step"), ADDED);
    }

    #[test]
    fn step_into_appends_the_steps_text() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let texts = [
            "hello world",
            "café naïve",
            "日本語のテキストと한국어",
            "emoji 😀👍🏽",
            &format!("hello{SPECIAL} world {ADDED} done{SPECIAL}"),
        ];
        for text in texts {
            let ids = tokenizer
                .encode(text, false)
                .expect("encode")
                .get_ids()
                .to_vec();
            for skip in [false, true] {
                let (steps, pending) = stream(&table, &ids, skip);
                let mut into = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
                let mut out = String::new();
                for (&id, step) in ids.iter().zip(&steps) {
                    let before = out.len();
                    let appended = into.step_into(id, &mut out).expect("step_into");
                    assert_eq!(&out[before..], step, "{text:?} skip={skip} token {id}");
                    assert_eq!(
                        appended,
                        !step.is_empty(),
                        "{text:?} skip={skip} token {id}"
                    );
                }
                assert_eq!(out, steps.concat(), "{text:?} skip={skip}");
                assert_eq!(into.pending(), pending.as_slice(), "{text:?} skip={skip}");
            }
        }
    }

    #[test]
    fn a_withheld_run_costs_each_token_its_own_bytes() {
        use crate::{sequence::Sequence, StopSequenceConfig, StopSequenceDecoder};

        let hf = replacement_runs_tokenizer();
        let table = ByteLevelTable::build(&hf).expect("table");
        let id = |token: &str| hf.token_to_id(token).expect("a token of the fixture");
        let one = "ï¿½";
        let folds = [1, 2, 3, 4].map(|fold| id(&one.repeat(fold)));
        let (hello, lead, stray) = (id("hello"), id("Ã"), id(&byte_token(0x80)));
        let tokenizer: Arc<dyn crate::traits::Tokenizer> =
            Arc::new(crate::HuggingFaceTokenizer::from_tokenizer(hf.clone()));
        let runs: [(&str, &[u32], bool); 5] = [
            ("one U+FFFD a token", &folds[..1], false),
            ("one to four U+FFFD a token", &folds, false),
            (
                "one to four U+FFFD a token behind an invalid byte",
                &folds,
                true,
            ),
            ("a lead byte a token", &[lead], false),
            ("an invalid byte a token", &[stray], false),
        ];
        for (name, cycle, invalid_ahead) in runs {
            for tokens in [1_024usize, 4_096, 16_384, 131_072] {
                let mut ids = vec![hello];
                if invalid_ahead {
                    ids.push(stray);
                }
                ids.extend(cycle.iter().copied().cycle().take(tokens));
                ids.push(hello);
                let bound = 4 * bytes_of(&hf, &ids, true).len() as u64;
                let text = hf.decode(&ids, true).expect("decode");

                let mut out = String::new();
                let before = validated_bytes();
                let mut decoder =
                    ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
                for &id in &ids {
                    decoder.step_into(id, &mut out).expect("step");
                }
                decoder.finish_into(&mut out).expect("finish");
                let work = validated_bytes() - before;
                assert_eq!(out, text, "{name}, {tokens} tokens");
                assert!(
                    work > 0 && work <= bound,
                    "{name}, {tokens} tokens: the decoder validated {work} bytes, not within 1 to {bound}"
                );

                out.clear();
                let before = validated_bytes();
                let mut sequence = Sequence::new_with_options(tokenizer.clone(), true);
                for &id in &ids {
                    sequence.append_token_into(id, &mut out).expect("step");
                }
                out.push_str(&sequence.finish().expect("finish"));
                let work = validated_bytes() - before;
                assert_eq!(out, text, "{name}, {tokens} tokens");
                assert!(
                    work > 0 && work <= bound,
                    "{name}, {tokens} tokens: the sequence validated {work} bytes, not within 1 to {bound}"
                );

                out.clear();
                let before = validated_bytes();
                let mut stops = StopSequenceDecoder::new(
                    tokenizer.clone(),
                    StopSequenceConfig::default(),
                    true,
                );
                for &id in &ids {
                    stops.process_token_into(id, &mut out).expect("step");
                }
                stops.finish_into(&mut out).expect("finish");
                let work = validated_bytes() - before;
                assert_eq!(out, text, "{name}, {tokens} tokens");
                assert!(
                    work > 0 && work <= bound,
                    "{name}, {tokens} tokens: the stop decoder validated {work} bytes, not within 1 to {bound}"
                );
            }
        }
    }

    #[test]
    fn withheld_runs_match_the_reference_step_for_step() {
        let tokenizer = replacement_runs_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .expect("a token of the fixture")
        };
        let one = "ï¿½";
        let mut withheld: Vec<u32> = [1, 2, 3, 4].map(|fold| id(&one.repeat(fold))).to_vec();
        withheld.extend(
            [
                0xC3, 0xE6, 0xF0, 0x80, 0x9F, 0xA9, 0xBD, 0xBF, 0xEF, 0xC0, 0xFF,
            ]
            .map(|byte| id(&byte_token(byte))),
        );
        let plain = ["hello", "Ġworld", "Ã©", "ðŁ", "Ġà", "a", SPECIAL, ADDED].map(id);
        let mut state = 0x2545_F491u32;
        let mut cases = 0;
        for round in 0..3_000usize {
            let ids: Vec<u32> = (0..1 + round % 96)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let pick = (state >> 8) as usize;
                    if state.is_multiple_of(8) {
                        plain[pick % plain.len()]
                    } else {
                        withheld[pick % withheld.len()]
                    }
                })
                .collect();
            for skip in [false, true] {
                let (steps, pending) = stream(&table, &ids, skip);
                assert_eq!(
                    steps,
                    hf_steps(&tokenizer, &ids, skip),
                    "ids={ids:?} skip={skip}"
                );
                let emitted = steps.concat();
                assert_eq!(
                    format!("{emitted}{}", String::from_utf8_lossy(&pending)),
                    tokenizer.decode(&ids, skip).expect("decode"),
                    "ids={ids:?} skip={skip}"
                );
                let mut decoder =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
                let mut out = String::new();
                for &id in &ids {
                    decoder.step_into(id, &mut out).expect("step");
                }
                decoder.finish_into(&mut out).expect("finish");
                let kept = &pending[..cut_start(&pending)];
                assert_eq!(
                    out,
                    format!("{emitted}{}", String::from_utf8_lossy(kept)),
                    "ids={ids:?} skip={skip}"
                );
                assert!(decoder.pending().is_empty(), "ids={ids:?} skip={skip}");
                cases += 1;
            }
        }
        assert_eq!(cases, 6_000);
    }

    #[test]
    fn the_end_and_a_reset_forget_a_withheld_run() {
        let tokenizer = byte_level_tokenizer();
        let table = ByteLevelTable::build(&tokenizer).expect("table");
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .expect("a token of the fixture")
        };
        let (hello, replacement, lead) = (id("hello"), id("ï¿½"), id("Ã"));
        let mut decoder = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
        for ended_by_reset in [true, false] {
            for id in [replacement, replacement, lead] {
                assert_eq!(decoder.step(id).expect("step"), "");
            }
            assert_eq!(decoder.pending().len(), 7);
            let mut out = String::new();
            if ended_by_reset {
                decoder.reset();
            } else {
                assert!(decoder.finish_into(&mut out).expect("finish"));
                assert_eq!(out, "\u{FFFD}\u{FFFD}");
            }
            assert!(decoder.pending().is_empty());
            assert_eq!(decoder.step(lead).expect("step"), "");
            assert_eq!(decoder.step(hello).expect("step"), "\u{FFFD}hello");
            assert_eq!(decoder.step(hello).expect("step"), "hello");
        }
    }

    #[test]
    fn inline_skip_and_absent_paths_preserve_withheld_and_reject_unknown() {
        let mut b = ByteLevelTableBuilder::with_capacity(6);
        b.push(b"hi", false); // 0: TEXT
        b.push(b"<|s|>", true); // 1: SPECIAL_TEXT
        b.push(&[0xC3], false); // 2: BYTES (2-byte UTF-8 lead for U+00E9 'é')
        b.push(&[0xA9], false); // 3: BYTES (continuation byte)
        b.push_absent(); // 4: ABSENT hole inside table
        b.push(&[0xE2], true); // 5: SPECIAL_BYTES
        let table = b.finish();
        let absent_past = 99u32;

        for skip_id in [1u32, 5u32] {
            let mut d_into = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!d_into.step_into(skip_id, &mut out).expect("skip empty"));
            assert!(out.is_empty());
            assert!(!d_into.step_into(2, &mut out).expect("lead"));
            assert_eq!(d_into.fast_limit, 0);
            assert!(!d_into
                .step_into(skip_id, &mut out)
                .expect("skip while withheld"));
            assert_eq!(d_into.pending(), &[0xC3]);
            assert_eq!(d_into.fast_limit, 0);
            assert!(d_into.step_into(3, &mut out).expect("cont"));
            assert_eq!(out, "é");
            assert_eq!(d_into.fast_limit, 1);

            let mut d_own = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            assert_eq!(d_own.step(skip_id).expect("own skip"), "");
            assert_eq!(d_own.step(2).expect("own lead"), "");
            assert_eq!(d_own.step(skip_id).expect("own skip withheld"), "");
            assert_eq!(d_own.pending(), &[0xC3]);
            assert_eq!(d_own.step(3).expect("own cont"), "é");
        }

        for absent in [4u32, absent_past] {
            let mut drop_into =
                ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!drop_into.step_into(2, &mut out).expect("lead"));
            assert!(!drop_into.step_into(absent, &mut out).expect("drop absent"));
            assert_eq!(drop_into.pending(), &[0xC3]);
            assert!(drop_into.step_into(3, &mut out).expect("cont"));
            assert_eq!(out, "é");

            let mut drop_own = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            assert_eq!(drop_own.step(2).expect("lead"), "");
            assert_eq!(drop_own.step(absent).expect("own drop"), "");
            assert_eq!(drop_own.step(3).expect("cont"), "é");

            let mut rej_into =
                ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Reject);
            let mut out = String::from("keep");
            assert!(!rej_into.step_into(2, &mut out).expect("lead"));
            assert!(rej_into.step_into(absent, &mut out).is_err());
            assert_eq!(out, "keep");
            assert_eq!(rej_into.pending(), &[0xC3]);

            let mut rej_own =
                ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Reject);
            assert!(rej_own.step(absent).is_err());
        }
    }

    #[test]
    fn seeded_byte_level_incremental_suppresses_immediate_finish_and_keeps_mains_continuation() {
        use crate::{huggingface::HuggingFaceTokenizer, sequence::Sequence, traits::Tokenizer};

        let hf = byte_level_tokenizer_with(&[("Ġ", "Ã")]);
        let id = |token: &str| hf.token_to_id(token).expect("fixture token");
        let (space_lead, cont, lead, hello) = (id("ĠÃ"), id("©"), id("Ã"), id("hello"));
        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));

        for skip in [false, true] {
            let mut dec = smg.sequence_decoder(skip).expect("incremental");
            dec.seed(&[space_lead]).expect("seed");
            let mut out = String::new();
            assert!(!dec.finish_into(&mut out).expect("immediate finish"));
            assert_eq!(out, "");

            let mut fresh = smg.sequence_decoder(skip).expect("fresh");
            for &tok in &[hello, lead, cont] {
                assert_eq!(
                    dec.step(tok).expect("after"),
                    fresh.step(tok).expect("fresh")
                );
            }
            let (mut after_tail, mut fresh_tail) = (String::new(), String::new());
            assert_eq!(
                dec.finish_into(&mut after_tail).expect("after tail"),
                fresh.finish_into(&mut fresh_tail).expect("fresh tail")
            );
            assert_eq!(after_tail, fresh_tail);

            let mut dec = smg.sequence_decoder(skip).expect("incremental");
            dec.seed(&[space_lead]).expect("seed");
            assert_eq!(dec.step(cont).expect("step cont"), " \u{00E9}");

            let mut seq =
                Sequence::with_tokens_and_options(Arc::clone(&smg), vec![space_lead], skip);
            let mut seq_out = String::new();
            assert!(seq.append_token_into(cont, &mut seq_out).expect("seq step"));
            assert_eq!(seq_out, " \u{00E9}");

            let mut win_ids = vec![space_lead];
            let mut win_prefix = String::new();
            let mut win_idx = win_ids.len();
            let win_out = smg
                .decode_step(cont, &mut win_ids, &mut win_prefix, &mut win_idx, skip)
                .expect("window step");
            assert_eq!(win_out.as_deref(), Some(" \u{00E9}"));

            let mut dec = smg.sequence_decoder(skip).expect("incremental");
            dec.seed(&[space_lead]).expect("seed");
            assert_eq!(dec.step(lead).expect("step lead"), "");
            let mut tail = String::new();
            assert!(dec.finish_into(&mut tail).expect("tail after step"));
            assert_eq!(tail, " \u{FFFD}");

            let mut dec = smg.sequence_decoder(skip).expect("incremental");
            dec.seed(&[space_lead]).expect("seed");
            let mut tail = String::new();
            assert!(!dec.step_into(lead, &mut tail).expect("step_into lead"));
            assert!(dec.finish_into(&mut tail).expect("tail after step_into"));
            assert_eq!(tail, " \u{FFFD}");
        }
    }

    #[test]
    fn failed_seed_resets_byte_level_incremental_for_finish_and_reuse() {
        let mut b = ByteLevelTableBuilder::with_capacity(4);
        b.push(b"hi", false); // 0
        b.push(&[b' ', 0xC3], false); // 1: space + incomplete 2-byte lead
        b.push(&[0xC3], false); // 2
        b.push(&[0xA9], false); // 3
        let table = b.finish();

        for skip in [false, true] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
            assert!(dec.seed(&[1, u32::MAX]).is_err());
            let mut out = String::new();
            assert!(!dec.finish_into(&mut out).expect("finish after failed seed"));
            assert_eq!(out, "");

            assert!(dec.seed(&[1, u32::MAX]).is_err());
            assert_eq!(dec.step(0).expect("step 0"), "hi");
            assert_eq!(dec.step(2).expect("step 2"), "");
            assert_eq!(dec.step(3).expect("step 3"), "\u{00E9}");
            assert!(!dec.finish_into(&mut out).expect("clean end"));
            assert_eq!(out, "");
        }
    }

    #[test]
    fn rejected_step_after_seed_keeps_immediate_finish_suppressed() {
        let mut b = ByteLevelTableBuilder::with_capacity(4);
        b.push(b"hi", false); // 0
        b.push(&[b' ', 0xC3], false); // 1: space + incomplete UTF-8 lead
        b.push_absent(); // 2: in-range ABSENT
        b.push(&[0xA9], false); // 3: continuation ('é')
        let table = b.finish();

        for skip in [false, true] {
            for bad_id in [2u32, 99u32] {
                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
                dec.seed(&[1]).expect("seed");
                assert!(dec.step(bad_id).is_err());
                let mut out = String::new();
                assert!(
                    !dec.finish_into(&mut out).expect("finish after rejected step"),
                    "rejected step({bad_id}) must not release prompt bytes (skip={skip}, got {out:?})"
                );
                assert_eq!(out, "");
                assert_eq!(dec.step(0).expect("reuse after suppressed finish"), "hi");

                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
                dec.seed(&[1]).expect("seed");
                let mut out = String::new();
                assert!(dec.step_into(bad_id, &mut out).is_err());
                assert!(
                    !dec.finish_into(&mut out)
                        .expect("finish after rejected step_into"),
                    "rejected step_into({bad_id}) must not release prompt bytes (skip={skip}, got {out:?})"
                );
                assert_eq!(out, "");

                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
                dec.seed(&[1]).expect("seed");
                assert!(dec.step(bad_id).is_err());
                assert_eq!(dec.step(3).expect("step 3 after reject"), " \u{00E9}");

                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
                assert_eq!(dec.step(1).expect("generated lead"), "");
                assert!(dec.step(bad_id).is_err());
                let mut out = String::new();
                assert!(dec.finish_into(&mut out).expect("finish generated bytes"));
                assert_eq!(out, " ");

                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
                let mut out = String::new();
                assert!(!dec.step_into(1, &mut out).expect("generated lead into"));
                assert!(dec.step_into(bad_id, &mut out).is_err());
                assert!(dec
                    .finish_into(&mut out)
                    .expect("finish generated bytes after step_into"));
                assert_eq!(out, " ");

                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
                dec.seed(&[1]).expect("seed");
                assert!(dec.step(bad_id).is_err());
                assert_eq!(dec.step(1).expect("accepted after reject"), "");
                let mut out = String::new();
                assert!(dec.finish_into(&mut out).expect("finish after step 1"));
                assert_eq!(out, " \u{FFFD} ");

                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Reject);
                dec.seed(&[1]).expect("seed");
                let mut out = String::new();
                assert!(dec.step_into(bad_id, &mut out).is_err());
                assert!(!dec
                    .step_into(1, &mut out)
                    .expect("accepted step_into after reject"));
                assert!(dec.finish_into(&mut out).expect("finish after step_into 1"));
                assert_eq!(out, " \u{FFFD} ");
            }
        }
    }

    #[test]
    fn direct_byte_level_seed_matches_stepping_on_utf8_and_invalid_boundaries() {
        let mut b = ByteLevelTableBuilder::with_capacity(10);
        b.push(b"hi", false); // 0: plain text
        b.push(b"<sp>", true); // 1: special text
        b.push(&[0xC3], false); // 2: 2-byte UTF-8 lead ('é')
        b.push(&[0xA9], false); // 3: continuation
        b.push(&[0xF0, 0x9F], false); // 4: 4-byte UTF-8 head ('😀')
        b.push(&[0x98, 0x80], false); // 5: 4-byte UTF-8 tail
        b.push(&[0xFF], false); // 6: lone invalid byte
        b.push(&[0x80], false); // 7: stray continuation
        b.push(&[0xE2, 0x82], false); // 8: 3-byte UTF-8 head ('€')
        b.push(&[0xAC], false); // 9: 3-byte UTF-8 tail
        let table = b.finish();

        let cases: &[(&[u32], &[u32])] = &[
            (&[0, 1, 99, 0], &[0, 2, 3]),
            (&[0, 2], &[3, 0]),
            (&[1, 4, 1], &[5, 0]),
            (&[0, 8, 99], &[9, 6, 0]),
            (&[6], &[7, 0]),
            (&[6, 0, 6], &[0]),
            (&[2, 6], &[3, 0]),
            (&[4, 7], &[5, 0]),
            (&[6, 1, 99], &[6, 7]),
            (&[1, 1, 99], &[2, 3]),
            (&[2, 2], &[0]),
            (&[2, 2, 2], &[3, 0]),
            (&[4, 2], &[3, 0]),
        ];

        for skip in [false, true] {
            for &(seed, steps) in cases {
                let mut seeded =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
                seeded.seed(seed).expect("seed");

                let mut stepped =
                    ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
                let mut discard = String::new();
                for &id in seed {
                    discard.clear();
                    stepped.step_into(id, &mut discard).expect("ref step");
                }
                assert_eq!(
                    seeded.pending(),
                    stepped.pending(),
                    "pending skip={skip} seed={seed:?}"
                );
                assert_eq!(seeded.fed, stepped.fed, "fed skip={skip} seed={seed:?}");
                assert_eq!(
                    seeded.reported, stepped.reported,
                    "reported skip={skip} seed={seed:?}"
                );
                assert_eq!(
                    (
                        seeded.checked_bytes(),
                        seeded.pending.ends_replaced,
                        seeded.fast_limit
                    ),
                    (
                        stepped.checked_bytes(),
                        stepped.pending.ends_replaced,
                        stepped.fast_limit
                    ),
                    "checked, ends_replaced, fast_limit skip={skip} seed={seed:?}"
                );

                let (mut s_out, mut r_out) = (String::new(), String::new());
                for &id in steps {
                    let s_app = seeded.step_into(id, &mut s_out).expect("seeded step");
                    let r_app = stepped.step_into(id, &mut r_out).expect("ref step");
                    assert_eq!(
                        (s_app, &s_out),
                        (r_app, &r_out),
                        "step id={id} skip={skip} seed={seed:?}"
                    );
                }
                let s_fin = seeded.finish_into(&mut s_out).expect("seeded finish");
                let r_fin = stepped.finish_into(&mut r_out).expect("ref finish");
                assert_eq!(
                    (s_fin, s_out),
                    (r_fin, r_out),
                    "finish skip={skip} seed={seed:?}"
                );

                let mut imm = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
                imm.seed(seed).expect("imm seed");
                let mut imm_out = String::new();
                assert!(!imm.finish_into(&mut imm_out).expect("imm finish"));
                assert!(imm_out.is_empty());
            }
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn seed_fed_fits_in_64_bytes_and_handles_u32_bound_without_wraparound() {
        assert_eq!(size_of::<ByteLevelIncremental>(), 64);

        let mut builder = ByteLevelTableBuilder::with_capacity(3);
        builder.push(&[0xC3], false); // 0: incomplete UTF-8 lead byte
        builder.push(&[0xFF], false); // 1: invalid byte (withheld until finish/settle)
        builder.push(b"a", false); // 2: settled ASCII
        let table = builder.finish();

        let mut at_max = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        at_max.fed = u32::MAX as usize - 1;
        at_max.seed(&[1]).expect("seed at u32::MAX");
        assert_eq!(at_max.fed, u32::MAX as usize);
        assert_eq!(at_max.pending.seed_fed(), u64::from(u32::MAX));
        let mut out = String::new();
        assert!(!at_max.finish_into(&mut out).expect("finish at u32::MAX"));
        assert!(out.is_empty());
        assert_eq!(at_max.fed, 0);
        assert_eq!(at_max.pending.seed_fed(), 0);

        let mut past_max = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        past_max.fed = u32::MAX as usize - 1;
        past_max
            .seed(&[1])
            .expect("seed before stepping past u32::MAX");
        let mut out = String::new();
        assert!(!past_max.step_into(0, &mut out).expect("step past u32::MAX"));
        assert_eq!(past_max.fed, u32::MAX as usize + 1);
        assert!(past_max
            .finish_into(&mut out)
            .expect("finish past u32::MAX"));
        assert_eq!(out, "\u{FFFD}");

        let mut wrapped = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        wrapped.seed(&[1]).expect("seed for wraparound check");
        assert_eq!(wrapped.pending.seed_fed(), 1);
        wrapped.fed = (1usize << 32) + 1;
        let mut out = String::new();
        assert!(wrapped
            .finish_into(&mut out)
            .expect("finish after 2^32 steps"));
        assert_eq!(out, "\u{FFFD}");

        let mut above_u32 = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        above_u32.fed = u32::MAX as usize;
        above_u32.seed(&[1]).expect("seed at 2^32");
        assert_eq!(above_u32.fed, 1usize << 32);
        assert_eq!(above_u32.pending.seed_fed(), 1u64 << 32);
        let mut out = String::new();
        assert!(!above_u32.finish_into(&mut out).expect("finish at 2^32"));
        assert!(out.is_empty());
        assert_eq!(above_u32.pending.seed_fed(), 0);

        let mut at_max_56 = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        at_max_56.fed = MAX_SEED_FED as usize - 1;
        at_max_56.seed(&[1]).expect("seed at MAX_SEED_FED");
        assert_eq!(at_max_56.pending.seed_fed(), MAX_SEED_FED);
        let mut out = String::new();
        assert!(!at_max_56
            .finish_into(&mut out)
            .expect("finish at MAX_SEED_FED"));
        assert!(out.is_empty());

        let mut overflow = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        overflow.seed(&[1]).expect("initial pending seed");
        overflow.fed = MAX_SEED_FED as usize;
        let err = overflow.seed(&[1]).expect_err("seed past MAX_SEED_FED");
        let msg = err.to_string();
        assert!(
            msg.contains("1-id") && msg.contains(&(MAX_SEED_FED + 1).to_string()),
            "expected overflowing position in error, got {msg:?}"
        );
        assert_eq!(overflow.fed, 0);
        assert_eq!(overflow.pending.seed_fed(), 0);
        assert!(overflow.pending().is_empty());
        let mut out = String::new();
        assert!(!overflow
            .finish_into(&mut out)
            .expect("finish after rejected overflow seed"));
        assert!(out.is_empty());
        assert_eq!(overflow.step(2).expect("fresh step after reset"), "a");
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn sequence_seed_past_u32_max_stays_incremental_without_replaying_prompt() {
        use std::any::Any;

        use crate::{
            sequence::Sequence,
            traits::{Decoder, Encoder, Encoding, SpecialTokens, Tokenizer},
        };

        struct PreFedTok(Arc<ByteLevelTable>, SpecialTokens, usize);
        impl Encoder for PreFedTok {
            fn encode(&self, _: &str, _: bool) -> Result<Encoding> {
                Err(anyhow!("unused in decode test"))
            }
            fn encode_batch(&self, _: &[&str], _: bool) -> Result<Vec<Encoding>> {
                Err(anyhow!("unused in decode test"))
            }
        }
        impl Decoder for PreFedTok {
            fn decode(&self, ids: &[TokenIdType], skip: bool) -> Result<String> {
                Ok(self.0.decode(ids, skip))
            }
            fn sequence_decoder(&self, skip: bool) -> Option<Box<dyn IncrementalDecoder>> {
                let mut dec =
                    ByteLevelIncremental::new(Arc::clone(&self.0), skip, UnknownId::Reject);
                dec.fed = self.2;
                Some(Box::new(dec))
            }
        }
        impl Tokenizer for PreFedTok {
            fn vocab_size(&self) -> usize {
                self.0.ids() as usize
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                &self.1
            }
            fn token_to_id(&self, _: &str) -> Option<TokenIdType> {
                None
            }
            fn id_to_token(&self, _: TokenIdType) -> Option<String> {
                None
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }

        let mut b = ByteLevelTableBuilder::with_capacity(4);
        b.push(b"a", false); // 0
        b.push(b"b", false); // 1
        b.push(&[0xC3], false); // 2: incomplete UTF-8 lead
        b.push(&[0xA9], false); // 3: continuation ('é')
        let table = b.finish();

        // Pre-advances `fed` to `2^32 - 2` so seeding `[0, 2]` lands at `fed == 2^32` without
        // allocating 16 GiB.
        let tok: Arc<dyn Tokenizer> = Arc::new(PreFedTok(
            table,
            SpecialTokens::default(),
            (1usize << 32) - 2,
        ));
        let mut seq = Sequence::with_tokens_and_options(Arc::clone(&tok), vec![0, 2], true);
        assert_eq!(
            seq.append_token(3).expect("step 3 after 2^32 seed"),
            "\u{00E9}"
        );
        assert_eq!(seq.finish().expect("finish"), "");

        let mut imm = Sequence::with_tokens_and_options(tok, vec![0, 2], true);
        assert_eq!(imm.finish().expect("immediate finish"), "");
    }

    #[test]
    fn split_utf8_validates_once_and_invalid_and_finish_paths_hold() {
        let mut prefix_31 = vec![b'a'; REREAD_PREFIX - 1];
        prefix_31.push(0xC3);
        let mut prefix_32 = vec![b'a'; REREAD_PREFIX];
        prefix_32.push(0xC3);

        let mut b = ByteLevelTableBuilder::with_capacity(16);
        b.push(b"a", false); // 0: plain
        b.push(&[0xC3], false); // 1: 2-byte lead ('é')
        b.push(&[0xA9], false); // 2: continuation
        b.push(&[0xE4], false); // 3: 3-byte lead ('中')
        b.push(&[0xB8], false); // 4: mid
        b.push(&[0xAD], false); // 5: tail
        b.push(&[0xF0, 0x9F], false); // 6: 4-byte head ('😀')
        b.push(&[0x98], false); // 7: mid
        b.push(&[0x80], false); // 8: tail / lone continuation
        b.push(&[b' ', 0xC3], false); // 9: 1-byte valid prefix + lead (< REREAD_PREFIX)
        b.push(&[0xC0, 0xAF], false); // 10: overlong '/'
        b.push(&[0xED, 0xA0, 0x80], false); // 11: UTF-16 surrogate
        b.push(&[0xFF], false); // 12: lone invalid byte
        b.push("\u{FFFD}".as_bytes(), false); // 13: literal U+FFFD
        b.push(&prefix_31, false); // 14: 31-byte valid prefix + lead (< REREAD_PREFIX)
        b.push(&prefix_32, false); // 15: 32-byte valid prefix + lead (== REREAD_PREFIX)
        let table = b.finish();

        let want_31 = format!("{}\u{00E9}", "a".repeat(REREAD_PREFIX - 1));
        for &(ids, want, settled_len) in &[
            (&[1u32, 2][..], "\u{00E9}", 0u64),
            (&[3u32, 4, 5][..], "\u{4E2D}", 0),
            (&[6u32, 7, 8][..], "\u{1F600}", 0),
            (&[9u32, 2][..], " \u{00E9}", 0),
            (&[14u32, 2][..], want_31.as_str(), 0),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            for &id in &ids[..ids.len() - 1] {
                assert!(!dec.step_into(id, &mut out).expect("withhold"));
                assert_eq!(dec.checked_bytes(), 0, "short prefix must keep checked=0");
            }
            let before = validated_bytes();
            assert!(dec
                .step_into(*ids.last().expect("last"), &mut out)
                .expect("settle"));
            assert_eq!(out, want);
            assert_eq!(
                validated_bytes() - before,
                settled_len,
                "settling step must validate {settled_len} bytes"
            );
            assert!(!dec.finish_into(&mut out).expect("clean finish"));
        }

        {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec
                .step_into(15, &mut out)
                .expect("withhold 32-byte prefix"));
            assert_eq!(
                dec.pending.checked, REREAD_PREFIX,
                "32-byte valid prefix must advance checked to REREAD_PREFIX"
            );
            let before = validated_bytes();
            assert!(dec.step_into(2, &mut out).expect("settle checked prefix"));
            let want_32 = format!("{}\u{00E9}", "a".repeat(REREAD_PREFIX));
            assert_eq!(out, want_32);
            assert_eq!(
                validated_bytes() - before,
                (2 + want_32.len()) as u64,
                "32-byte checked prefix must take the checked-prefix Settled::Lossy road"
            );
            assert!(dec.pending().is_empty());
        }
        let invalid_40: Vec<u32> = std::iter::repeat_n(12, 40).chain([0]).collect();
        let want_40 = format!("{}a", "\u{FFFD}".repeat(40));
        for &(ids, want) in &[
            (&[8u32, 0][..], "\u{FFFD}a"),
            (&[10u32, 0][..], "\u{FFFD}\u{FFFD}a"),
            (&[11u32, 0][..], "\u{FFFD}\u{FFFD}\u{FFFD}a"),
            (&[13u32, 0][..], "\u{FFFD}a"),
            (&invalid_40[..], want_40.as_str()),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            for &id in &ids[..ids.len() - 1] {
                assert!(!dec.step_into(id, &mut out).expect("withhold"));
            }
            assert!(dec
                .step_into(*ids.last().expect("last"), &mut out)
                .expect("settle"));
            assert_eq!(out, want, "ids={ids:?}");
            assert!(dec.pending().is_empty());
        }

        let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
        let mut out = String::new();
        assert!(!dec.step_into(12, &mut out).expect("invalid"));
        assert!(!dec.step_into(3, &mut out).expect("truncated lead"));
        assert!(dec.finish_into(&mut out).expect("finish"));
        assert_eq!(out, "\u{FFFD}");
        assert!(dec.pending().is_empty());
        assert!(!dec.finish_into(&mut out).expect("second finish"));
        assert_eq!(out, "\u{FFFD}");
        assert!(dec.step_into(0, &mut out).expect("step after finish"));
        assert_eq!(out, "\u{FFFD}a");
    }

    #[test]
    fn chained_split_utf8_and_prefix_cycles_stay_linear() {
        let run_tokens = |tokens: &[&[u8]], want: &str| -> u64 {
            let mut b = ByteLevelTableBuilder::with_capacity(tokens.len());
            let mut ids = Vec::with_capacity(tokens.len());
            let mut total_bytes = 0usize;
            for (i, &tok) in tokens.iter().enumerate() {
                b.push(tok, false);
                ids.push(i as u32);
                total_bytes += tok.len();
            }
            let table = b.finish();
            let mut dec = ByteLevelIncremental::new(table, true, UnknownId::Drop);
            let mut out = String::new();
            let before = validated_bytes();
            for &id in &ids {
                dec.step_into(id, &mut out).expect("step");
            }
            dec.finish_into(&mut out).expect("finish");
            let work = validated_bytes() - before;
            assert_eq!(out, want);
            let bound = 4 * total_bytes as u64;
            assert!(
                work > 0 && work <= bound,
                "validated {work} bytes for {total_bytes} input bytes (bound {bound})"
            );
            work
        };

        let mut chain_16: Vec<&[u8]> = Vec::with_capacity(17);
        chain_16.push(&[0xC3]);
        chain_16.extend(std::iter::repeat_n(&[0xA9u8, 0xC3][..], 15));
        chain_16.push(&[0xA9]);
        let work_16 = run_tokens(&chain_16, &"\u{00E9}".repeat(16));
        assert_eq!(work_16, 79);

        let cases: [(&str, &[usize]); 11] = [
            ("\u{00E9}", &[1, 1]),
            ("\u{4E2D}", &[1, 2]),
            ("\u{4E2D}", &[2, 1]),
            ("\u{4E2D}", &[1, 1, 1]),
            ("\u{1F600}", &[1, 3]),
            ("\u{1F600}", &[2, 2]),
            ("\u{1F600}", &[3, 1]),
            ("\u{1F600}", &[1, 1, 2]),
            ("\u{1F600}", &[1, 2, 1]),
            ("\u{1F600}", &[2, 1, 1]),
            ("\u{1F600}", &[1, 1, 1, 1]),
        ];
        for (ch, splits) in cases {
            let raw = ch.as_bytes();
            let mut pieces = Vec::with_capacity(splits.len());
            let mut pos = 0;
            for &len in splits {
                pieces.push(&raw[pos..pos + len]);
                pos += len;
            }
            let mut bridge =
                Vec::with_capacity(pieces.last().expect("last").len() + pieces[0].len());
            bridge.extend_from_slice(pieces.last().expect("last"));
            bridge.extend_from_slice(pieces[0]);

            let mut b = ByteLevelTableBuilder::with_capacity(pieces.len() + 1);
            for &p in &pieces {
                b.push(p, false);
            }
            let bridge_id = pieces.len() as u32;
            b.push(&bridge, false);
            let table = b.finish();

            for &count in &[8usize, 16, 32, 64, 128, 256, 512] {
                let mut ids = Vec::with_capacity(count * splits.len());
                ids.push(0u32);
                for _ in 0..count - 1 {
                    for mid in 1..pieces.len() - 1 {
                        ids.push(mid as u32);
                    }
                    ids.push(bridge_id);
                }
                for tail in 1..pieces.len() {
                    ids.push(tail as u32);
                }
                let input_bytes = raw.len() * count;
                let bound = 4 * input_bytes as u64;
                let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
                let mut out = String::new();
                let before = validated_bytes();
                for &id in &ids {
                    dec.step_into(id, &mut out).expect("step");
                }
                dec.finish_into(&mut out).expect("finish");
                let work = validated_bytes() - before;
                assert_eq!(out, ch.repeat(count), "ch={ch} splits={splits:?} n={count}");
                assert!(
                    work > 0 && work <= bound,
                    "ch={ch} splits={splits:?} n={count}: validated {work} > bound {bound}"
                );
            }
        }

        let mut b = ByteLevelTableBuilder::with_capacity(3);
        b.push(&[b' ', 0xC3], false); // 0
        b.push(&[0xA9, b' ', 0xC3], false); // 1
        b.push(&[0xA9], false); // 2
        let table = b.finish();
        let mut dec = ByteLevelIncremental::new(table, true, UnknownId::Drop);
        let mut out = String::new();
        let before = validated_bytes();
        assert!(!dec.step_into(0, &mut out).expect("open"));
        for _ in 0..1_024 {
            assert!(!dec.step_into(1, &mut out).expect("cycle"));
        }
        assert!(dec.step_into(2, &mut out).expect("close"));
        let work = validated_bytes() - before;
        let input_bytes = 2 + 1_024 * 3 + 1;
        let bound = 4 * input_bytes as u64;
        assert_eq!(out, " \u{00E9}".repeat(1_025));
        assert!(
            work > 0 && work <= bound,
            "prefix cycle validated {work} bytes for {input_bytes} input bytes (bound {bound})"
        );
    }

    #[test]
    fn invalid_byte_before_split_prefix_advances_checked_on_first_token() {
        let mut cases: Vec<(&str, Vec<u8>, usize, String)> = Vec::new();
        for prefix_len in [30usize, 31, 32] {
            let mut tok = Vec::with_capacity(1 + prefix_len + 1);
            tok.push(0xFF);
            tok.resize(1 + prefix_len, b'a');
            tok.push(0xC3);
            let want = format!("\u{FFFD}{}\u{00E9}", "a".repeat(prefix_len));
            cases.push(("invalid first", tok, 1 + prefix_len, want));
        }
        let mut mid = vec![b'a'; 15];
        mid.push(0xFF);
        mid.extend(std::iter::repeat_n(b'b', 15));
        mid.push(0xC3);
        let want_mid = format!("{}\u{FFFD}{}\u{00E9}", "a".repeat(15), "b".repeat(15));
        cases.push(("invalid middle", mid, 31, want_mid));

        let mut b = ByteLevelTableBuilder::with_capacity(cases.len() + 1);
        for (_, tok, _, _) in &cases {
            b.push(tok, false);
        }
        let cont_id = cases.len() as u32;
        b.push(&[0xA9], false);
        let table = b.finish();

        for (idx, (label, tok, expect_checked, want)) in cases.iter().enumerate() {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(
                !dec.step_into(idx as u32, &mut out).expect("withhold"),
                "{label} checked={expect_checked}"
            );
            assert_eq!(
                dec.pending.checked, *expect_checked,
                "{label}: first token must advance checked past valid prefix after invalid byte"
            );
            let before = validated_bytes();
            assert!(
                dec.step_into(cont_id, &mut out).expect("settle"),
                "{label} checked={expect_checked}"
            );
            let work = validated_bytes() - before;
            let expect_work = (2 + tok.len() + 1) as u64;
            assert_eq!(out, *want, "{label} checked={expect_checked}");
            assert_eq!(
                work, expect_work,
                "{label} checked={expect_checked}: expected {expect_work} validated bytes on completion, got {work}"
            );
            assert!(dec.pending().is_empty());
        }
    }

    #[test]
    fn incomplete_partition_matches_from_utf8_and_skips_first_token_validation() {
        let mut p31 = vec![b'a'; REREAD_PREFIX - 1];
        p31.push(0xC3);
        let mut p32 = vec![b'a'; REREAD_PREFIX];
        p32.push(0xC3);
        let mut fffd_lead = "\u{FFFD}".as_bytes().to_vec();
        fffd_lead.push(0xC3);

        let mut cases: Vec<(Vec<u8>, bool)> = (0u8..=255).map(|byte| (vec![byte], false)).collect();
        cases.extend([
            (vec![], false),                         // empty: Ok("") -> BYTES
            (vec![0xE4, 0xB8], false),               // 3-byte incomplete prefix -> incomplete
            (vec![0xF0, 0x9F], false),               // 4-byte incomplete prefix -> incomplete
            (vec![0xF0, 0x9F, 0x98], false),         // 4-byte 3-byte prefix -> incomplete
            (vec![b' ', 0xC3], false),               // 1-byte valid prefix + lead -> incomplete
            (p31.clone(), false),                    // 31-byte valid prefix + lead -> incomplete
            (p32.clone(), false), // 32-byte valid prefix + lead -> non-incomplete BYTES
            (fffd_lead.clone(), false), // literal U+FFFD + lead -> incomplete
            (vec![0xC0, 0xAF], false), // overlong -> BYTES
            (vec![0xED, 0xA0, 0x80], false), // UTF-16 surrogate -> BYTES
            (vec![0xE4, 0xB8, 0x20], false), // broken 3-byte -> BYTES
            ("\u{FFFD}".as_bytes().to_vec(), false), // literal U+FFFD -> BYTES
            (vec![0xC3], true),   // special incomplete -> SPECIAL_BYTES
            (b"<|s|>".to_vec(), true), // special text -> SPECIAL_TEXT
            (b"a".to_vec(), false), // plain text -> TEXT
        ]);

        let mut b = ByteLevelTableBuilder::with_capacity(cases.len());
        for (raw, special) in &cases {
            b.push(raw, *special);
        }
        let table = b.finish();

        for (idx, (raw, special)) in cases.iter().enumerate() {
            let entry = table.entries[idx];
            let expect_incomplete = !*special
                && matches!(
                    std::str::from_utf8(raw),
                    Err(e) if e.error_len().is_none() && e.valid_up_to() < REREAD_PREFIX
                );
            assert_eq!(
                table.is_incomplete(entry),
                expect_incomplete,
                "partition mismatch at idx={idx} special={special} raw={raw:02X?}"
            );
            assert_eq!(
                table.token_bytes(idx as u32),
                Some((raw.as_slice(), *special)),
                "token_bytes round-trip at idx={idx}"
            );
            if expect_incomplete {
                let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
                let mut out = String::new();
                let before = validated_bytes();
                assert!(!dec.step_into(idx as u32, &mut out).expect("withhold"));
                assert_eq!(validated_bytes() - before, 0, "Token 1 must skip from_utf8");
                assert_eq!(dec.pending(), raw.as_slice());
                assert_eq!(dec.pending.bytes.capacity(), 0);
                assert_eq!(usize::from(dec.deferred_len), raw.len());
                assert_eq!(dec.pending.checked, entry.start());
                assert_eq!(dec.checked_bytes(), 0);
                assert_eq!(dec.fast_limit, 0);

                let mut seeded =
                    ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Reject);
                let before_s = validated_bytes();
                seeded.seed(&[idx as u32]).expect("seed incomplete");
                assert_eq!(validated_bytes() - before_s, 0, "seed must skip from_utf8");
                assert_eq!(seeded.pending(), raw.as_slice());
                assert_eq!(seeded.pending.bytes.capacity(), 0);
                assert_eq!(seeded.fast_limit, 0);
                assert!(seeded.step_into(u32::MAX, &mut out).is_err());
                out.clear();
                assert!(!seeded.finish_into(&mut out).expect("suppressed finish"));
                assert!(out.is_empty());
                assert!(seeded.pending().is_empty());
            }
        }

        let mut ov = ByteLevelTableBuilder::with_limits(1, 64, 2);
        ov.push(&[b' ', b' ', 0xC3], false);
        let ov_table = ov.finish();
        assert_eq!(ov_table.entries[0].flag(), OVERFLOW_BYTES);
        assert!(!ov_table.is_incomplete(ov_table.entries[0]));

        let mut shift = ByteLevelTableBuilder::with_limits(3, 4, 4);
        shift.push(&[0x80, 0x81, 0x82], false); // 0: non-incomplete BYTES (3 B)
        shift.push(&[0xC3, 0xA9, 0xC3], false); // 1: incomplete (3 B) -> shifts id 0 to 3..6 > max_end 4
        shift.push(&[0xFF], true); // 2: SPECIAL_BYTES (1 B) -> shifts to 6..7 > max_end 4
        let shift_table = shift.finish();
        assert_eq!(shift_table.entries[0].flag(), OVERFLOW_BYTES);
        assert!(shift_table.is_incomplete(shift_table.entries[1]));
        assert_eq!(shift_table.entries[2].flag(), OVERFLOW_SPECIAL_BYTES);
        assert_eq!(
            shift_table.token_bytes(0),
            Some((&[0x80u8, 0x81, 0x82][..], false))
        );
        assert_eq!(
            shift_table.token_bytes(1),
            Some((&[0xC3u8, 0xA9, 0xC3][..], false))
        );
        assert_eq!(shift_table.token_bytes(2), Some((&[0xFFu8][..], true)));

        let lead_c3 = 0xC3u32;
        let cont_a9 = 0xA9u32;
        let plain_a = (cases.len() - 1) as u32;
        let special_s = (cases.len() - 2) as u32;
        let fffd_lead_id = (256 + 7) as u32;
        let invalid_80 = 0x80u32;

        let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
        let mut out = String::new();
        assert!(!dec.step_into(lead_c3, &mut out).expect("first lead"));
        assert!(!dec.step_into(lead_c3, &mut out).expect("second lead"));
        assert!(dec.step_into(plain_a, &mut out).expect("settle"));
        assert_eq!(out, "\u{FFFD}\u{FFFD}a");

        out.clear();
        assert!(!dec.step_into(invalid_80, &mut out).expect("invalid"));
        assert!(dec.step_into(plain_a, &mut out).expect("settle invalid"));
        assert_eq!(out, "\u{FFFD}a");

        out.clear();
        assert!(!dec.step_into(fffd_lead_id, &mut out).expect("fffd+lead"));
        assert!(dec.finish_into(&mut out).expect("finish fffd+lead"));
        assert_eq!(out, "\u{FFFD}");

        for skip in [true, false] {
            let mut d = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
            let mut s = String::new();
            assert!(!d.step_into(lead_c3, &mut s).expect("lead"));
            let _ = d.step_into(special_s, &mut s).expect("special");
            let _ = d.step_into(cont_a9, &mut s).expect("cont");
            let _ = d.finish_into(&mut s).expect("finish");
            let want = if skip {
                "\u{00E9}"
            } else {
                "\u{FFFD}<|s|>\u{FFFD}"
            };
            assert_eq!(s, want, "skip={skip}");
        }
    }

    #[test]
    fn seed_takes_exactly_the_pieces_below_incomplete_end_as_incomplete() {
        let mut b = ByteLevelTableBuilder::with_capacity(5);
        b.push(&[0xE4, 0xB8], false);
        b.push(&[0xC3], false);
        b.push(&[0x80], false);
        b.push(&[0x80], false);
        b.push(b"a", false);
        let table = b.finish();
        assert_eq!(table.incomplete_end, 3);
        assert_eq!(table.entries[1].start(), table.incomplete_end - 1);
        assert_eq!(table.entries[2].start(), table.incomplete_end);
        assert!(table.entries[3].start() > table.incomplete_end);

        let seeded = |id: u32| {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Reject);
            let before = validated_bytes();
            dec.seed(&[id]).expect("seed");
            let work = validated_bytes() - before;
            let pending = dec.pending().to_vec();
            let checked = dec.checked_bytes();
            assert_eq!(dec.fast_limit, 0, "id={id}");
            let mut out = String::new();
            assert!(dec.step_into(4, &mut out).expect("plain step"), "id={id}");
            (work, pending, checked, out)
        };

        assert_eq!(
            seeded(1),
            (0, vec![0xC3], 0, "\u{FFFD}a".to_string()),
            "the last piece below incomplete_end"
        );
        assert_eq!(seeded(0), (0, vec![0xE4, 0xB8], 0, "\u{FFFD}a".to_string()));
        let at_bound = seeded(2);
        assert_eq!(at_bound, (1, vec![0x80], 1, "\u{FFFD}a".to_string()));
        assert_eq!(at_bound, seeded(3), "the first piece at incomplete_end");
    }

    #[test]
    fn step_withheld_first_other_and_continuation_validate_exact_bytes() {
        let mut b = ByteLevelTableBuilder::with_limits(10, 1024, 4);
        b.push(&[0xC3], false); // 0: incomplete BYTES (< incomplete_end)
        b.push(&[0xFF], false); // 1: invalid lead BYTES
        b.push(&[0x80], false); // 2: stray continuation BYTES
        b.push(b"a", false); // 3: plain TEXT
        b.push(&[0xFF], true); // 4: SPECIAL_BYTES (step_first_other)
        b.push(b"hello!", false); // 5: OVERFLOW_TEXT (len 6 > max_len 4)
        b.push(b"<spec>", true); // 6: OVERFLOW_SPECIAL_TEXT
        b.push(&[0xFF, 0xFE, 0xFD, 0xFC, 0xFB], false); // 7: OVERFLOW_BYTES
        b.push(&[0x80, 0x81, 0x82, 0x83, 0x84], true); // 8: OVERFLOW_SPECIAL_BYTES
        b.push(&[0xFF, b'a'], false); // 9: BYTES that settles on its own
        let table = b.finish();
        assert_eq!(table.entries[9].flag(), BYTES);
        assert!(table.entries[9].span().start >= table.incomplete_end);
        assert_eq!(table.entries[4].flag(), SPECIAL_BYTES);
        assert_eq!(table.entries[5].flag(), OVERFLOW_TEXT);
        assert_eq!(table.entries[6].flag(), OVERFLOW_SPECIAL_TEXT);
        assert_eq!(table.entries[7].flag(), OVERFLOW_BYTES);
        assert_eq!(table.entries[8].flag(), OVERFLOW_SPECIAL_BYTES);

        let mut dec = ByteLevelIncremental::new(Arc::clone(&table), false, UnknownId::Drop);
        let mut out = String::new();
        let before = validated_bytes();
        assert!(!dec.step_into(0, &mut out).expect("incomplete"));
        assert_eq!(validated_bytes() - before, 0);
        dec.reset();

        for kind in 0..3 {
            for &n in &[1usize, 2, 8, 40, 400] {
                dec.reset();
                out.clear();
                let before = validated_bytes();
                for i in 0..n {
                    let id = match kind {
                        0 => 1,
                        1 => 2,
                        _ => {
                            if i % 2 == 0 {
                                1
                            } else {
                                2
                            }
                        }
                    };
                    assert!(!dec.step_into(id, &mut out).expect("inv step"));
                }
                assert!(dec.step_into(3, &mut out).expect("settle"));
                let work = validated_bytes() - before;
                assert_eq!(work, 2 * (n + 1) as u64, "kind={kind} n={n}");
                assert_eq!(out, format!("{}a", "\u{FFFD}".repeat(n)));
                assert!(dec.pending().is_empty());
            }
        }

        for &(id, expected) in &[
            (5u32, "hello!"),
            (6, "<spec>"),
            (4, "\u{FFFD}a"),
            (7, "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}a"),
            (8, "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}a"),
        ] {
            dec.reset();
            out.clear();
            let emitted = dec.step_into(id, &mut out).expect("first_other");
            if !emitted {
                assert!(dec.step_into(3, &mut out).expect("settle first_other"));
            }
            assert_eq!(out, expected, "first_other id={id}");
        }
        dec.reset();
        out.clear();
        assert!(!dec.step_into(1, &mut out).expect("inv"));
        assert!(!dec.step_into(4, &mut out).expect("spec_bytes cont"));
        assert!(dec.step_into(5, &mut out).expect("ov_text cont"));
        assert_eq!(out, "\u{FFFD}\u{FFFD}hello!");

        dec.reset();
        out.clear();
        assert!(dec.step_into(9, &mut out).expect("settles alone"));
        let before = validated_bytes();
        assert!(dec.step_into(3, &mut out).expect("fast road stays open"));
        assert_eq!(validated_bytes() - before, 0);
        assert_eq!(out, "\u{FFFD}aa");
    }

    #[test]
    fn deferred_split_covers_topologies_invalid_scalars_finish_reset_and_policies() {
        let mut b = ByteLevelTableBuilder::with_limits(64, 4096, 16);
        let mut ids: HashMap<(&[u8], bool), u32> = HashMap::new();
        let mut next = 0u32;
        let mut add = |raw: &'static [u8], special: bool| -> u32 {
            *ids.entry((raw, special)).or_insert_with(|| {
                b.push(raw, special);
                let id = next;
                next += 1;
                id
            })
        };

        let plain_a = add(b"a", false);
        let plain_hi = add(b"hi", false);
        let spec_text = add(b"<S>", true);
        let spec_bytes = add(&[0xFF], true);
        let ov_text = add(b"overflow_text_12345", false);
        let ov_spec_text = add(b"<OVERFLOW_SPEC_12>", true);
        let c2 = add(&[0xC2], false);
        let c3 = add(&[0xC3], false);
        let p_c3 = add(&[b'p', 0xC3], false);
        let e0 = add(&[0xE0], false);
        let e4 = add(&[0xE4], false);
        let e4_b8 = add(&[0xE4, 0xB8], false);
        let p_e4_b8 = add(&[b'q', 0xE4, 0xB8], false);
        let ed = add(&[0xED], false);
        let ed_9f = add(&[0xED, 0x9F], false);
        let ed_a0 = add(&[0xED, 0xA0], false);
        let ee = add(&[0xEE], false);
        let ef = add(&[0xEF], false);
        let ef_bf = add(&[0xEF, 0xBF], false);
        let fffd_c3 = add(&[0xEF, 0xBF, 0xBD, 0xC3], false);
        let f0 = add(&[0xF0], false);
        let f0_9f = add(&[0xF0, 0x9F], false);
        let f0_9f_98 = add(&[0xF0, 0x9F, 0x98], false);
        let f4 = add(&[0xF4], false);
        let f4_8f_bf = add(&[0xF4, 0x8F, 0xBF], false);
        let f4_90_80 = add(&[0xF4, 0x90, 0x80], false);
        let c0 = add(&[0xC0], false);
        let e0_80 = add(&[0xE0, 0x80], false);
        let b80 = add(&[0x80], false);
        let b8f = add(&[0x8F], false);
        let b98 = add(&[0x98], false);
        let b9f = add(&[0x9F], false);
        let ba9 = add(&[0xA9], false);
        let baf = add(&[0xAF], false);
        let bad = add(&[0xAD], false);
        let bb8 = add(&[0xB8], false);
        let bbc = add(&[0xBC], false);
        let bbd = add(&[0xBD], false);
        let bbe = add(&[0xBE], false);
        let bbf = add(&[0xBF], false);
        let b80_80 = add(&[0x80, 0x80], false);
        let b9f_bf = add(&[0x9F, 0xBF], false);
        let ba0_80 = add(&[0xA0, 0x80], false);
        let bb8_ad = add(&[0xB8, 0xAD], false);
        let bbf_bd = add(&[0xBF, 0xBD], false);
        let b98_80 = add(&[0x98, 0x80], false);
        let b9f_98_80 = add(&[0x9F, 0x98, 0x80], false);
        let b80_80_80 = add(&[0x80, 0x80, 0x80], false);
        let b8f_bf_bf = add(&[0x8F, 0xBF, 0xBF], false);
        let b90_80_80 = add(&[0x90, 0x80, 0x80], false);
        let ba9_q = add(&[0xA9, b'q'], false);
        let ba9_fffd = add(&[0xA9, 0xEF, 0xBF, 0xBD], false);
        let bbd_a = add(&[0xBD, b'a'], false);
        let bff = add(&[0xFF], false);
        let b90 = add(&[0x90], false);
        let ba0 = add(&[0xA0], false);
        let b9f_98 = add(&[0x9F, 0x98], false);
        let absent_id = next;
        b.push_absent();
        let table = b.finish();

        for inv_id in [ed_a0, e0_80, f4_90_80, c0] {
            assert!(!table.is_incomplete(table.entries[inv_id as usize]));
        }

        let split2: &[(&[u32], &str, u64)] = &[
            (&[c3, ba9], "\u{00E9}", 0),         // [1, 1]
            (&[p_c3, ba9], "p\u{00E9}", 0),      // prefix + [1, 1]
            (&[p_c3, ba9_q], "p\u{00E9}q", 1),   // prefix + [1, 1] + suffix
            (&[e4, bb8_ad], "\u{4E2D}", 0),      // [1, 2]
            (&[e4_b8, bad], "\u{4E2D}", 0),      // [2, 1]
            (&[p_e4_b8, bad], "q\u{4E2D}", 0),   // prefix + [2, 1]
            (&[f0, b9f_98_80], "\u{1F600}", 0),  // [1, 3]
            (&[f0_9f, b98_80], "\u{1F600}", 0),  // [2, 2]
            (&[f0_9f_98, b80], "\u{1F600}", 0),  // [3, 1]
            (&[c2, b80], "\u{0080}", 0),         // min 2-byte
            (&[e0, ba0_80], "\u{0800}", 0),      // min 3-byte
            (&[ed, b9f_bf], "\u{D7FF}", 0),      // max pre-surrogate [1, 2]
            (&[ed_9f, bbf], "\u{D7FF}", 0),      // max pre-surrogate [2, 1]
            (&[ee, b80_80], "\u{E000}", 0),      // min post-surrogate
            (&[ef_bf, bbc], "\u{FFFC}", 0),      // U+FFFC
            (&[ef_bf, bbe], "\u{FFFE}", 0),      // U+FFFE
            (&[f4, b8f_bf_bf], "\u{10FFFF}", 0), // max 4-byte [1, 3]
            (&[f4_8f_bf, bbf], "\u{10FFFF}", 0), // max 4-byte [3, 1]
        ];
        for &(seq, want, exp_val) in split2 {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(seq[0], &mut out).expect("t1"));
            assert_eq!(dec.pending.bytes.capacity(), 0, "hold cap seq={seq:?}");
            assert_ne!(dec.deferred_len, 0);
            let before = validated_bytes();
            assert!(dec.step_into(seq[1], &mut out).expect("t2"));
            assert_eq!(validated_bytes() - before, exp_val, "seq={seq:?}");
            assert_eq!(out, want, "seq={seq:?}");
            assert_eq!(dec.deferred_len, 0);
            assert_eq!(dec.pending.bytes.capacity(), 0, "done cap seq={seq:?}");
            assert!(!dec.finish_into(&mut out).expect("fin"));

            let mut owned = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            assert_eq!(owned.step(seq[0]).expect("o1"), "");
            assert_eq!(owned.pending.bytes.capacity(), 0, "o1 cap seq={seq:?}");
            assert_eq!(owned.step(seq[1]).expect("o2"), want);
            assert_eq!(owned.pending.bytes.capacity(), 0, "o2 cap seq={seq:?}");
        }

        for &(seq, want) in &[
            (&[e4, bb8, bad][..], "\u{4E2D}"),
            (&[f0, b9f, b98, b80][..], "\u{1F600}"),
            (&[f0_9f, b98, b80][..], "\u{1F600}"),
            (&[f0, b9f, b98_80][..], "\u{1F600}"),
            (&[f0, b9f_98, b80][..], "\u{1F600}"),
            (&[e0, ba0, b80][..], "\u{0800}"),
            (&[ed, b9f, bbf][..], "\u{D7FF}"),
            (&[f0, b90, b80, b80][..], "\u{10000}"),
            (&[f4, b8f, bbf, bbf][..], "\u{10FFFF}"),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            let before = validated_bytes();
            for _ in 0..2 {
                out.clear();
                for &id in &seq[..seq.len() - 1] {
                    assert!(!dec.step_into(id, &mut out).expect("hold"));
                    assert_eq!(dec.pending.bytes.capacity(), 0, "hold cap seq={seq:?}");
                }
                assert!(dec
                    .step_into(*seq.last().expect("last"), &mut out)
                    .expect("done"));
                assert_eq!(out, want, "seq={seq:?}");
                assert_eq!(dec.deferred_len, 0);
                assert_eq!(dec.deferred_extra_len, 0);
                assert_eq!(dec.pending.bytes.capacity(), 0, "done cap seq={seq:?}");
            }
            assert_eq!(validated_bytes() - before, 0, "seq={seq:?}");
        }
        for &(lead_id, bad_second) in &[(e0, b80), (ed, ba0), (f0, b80), (f4, b90)] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(lead_id, &mut out).expect("lead"));
            assert!(!dec.step_into(bad_second, &mut out).expect("bad second"));
            assert_eq!(dec.deferred_len, 0);
            assert_eq!(dec.deferred_extra_len, 0);
            assert!(dec.finish_into(&mut out).expect("fin invalid pair"));
            assert_eq!(out, "\u{FFFD}\u{FFFD}");
        }
        {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(e4, &mut out).expect("e4"));
            assert!(!dec.step_into(bb8, &mut out).expect("b8"));
            assert_eq!(dec.deferred_extra_len, 1);
            assert!(!dec.finish_into(&mut out).expect("fin cut"));
            assert!(out.is_empty());
            assert_eq!(dec.deferred_len, 0);
            assert_eq!(dec.deferred_extra_len, 0);

            assert!(!dec.step_into(e4, &mut out).expect("e4 again"));
            assert!(!dec.step_into(bb8, &mut out).expect("b8 again"));
            dec.reset();
            assert_eq!(dec.deferred_len, 0);
            assert_eq!(dec.deferred_extra_len, 0);
            assert!(dec.step_into(plain_a, &mut out).expect("plain"));
            assert_eq!(out, "a");
        }

        for &(seq, want) in &[
            (&[ed, ba0_80, plain_a][..], "\u{FFFD}\u{FFFD}\u{FFFD}a"),
            (&[ed_a0, b80, plain_a][..], "\u{FFFD}\u{FFFD}\u{FFFD}a"),
            (&[e0, b80_80, plain_a][..], "\u{FFFD}\u{FFFD}\u{FFFD}a"),
            (&[e0_80, b80, plain_a][..], "\u{FFFD}\u{FFFD}\u{FFFD}a"),
            (&[c0, baf, plain_a][..], "\u{FFFD}\u{FFFD}a"),
            (
                &[f0, b80_80_80, plain_a][..],
                "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}a",
            ),
            (
                &[f4, b90_80_80, plain_a][..],
                "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}a",
            ),
            (
                &[f4_90_80, b80, plain_a][..],
                "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}a",
            ),
            (&[ef_bf, bbd_a][..], "\u{FFFD}a"),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            for &id in seq {
                dec.step_into(id, &mut out).expect("step");
            }
            dec.finish_into(&mut out).expect("fin");
            assert_eq!(out, want, "invalid/FFFD seq={seq:?}");
        }
        for &(t1, t2, want_fin) in &[
            (ef_bf, bbd, "\u{FFFD}"),
            (ef, bbf_bd, "\u{FFFD}"),
            (c3, ba9_fffd, "\u{00E9}\u{FFFD}"),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(t1, &mut out).expect("t1"));
            assert!(!dec.step_into(t2, &mut out).expect("t2 must withhold"));
            assert!(out.is_empty());
            assert!(dec.finish_into(&mut out).expect("fin"));
            assert_eq!(out, want_fin);
        }

        for &(t1, exp_fin, exp_flag) in &[
            (c3, "", false),
            (p_c3, "p", true),
            (fffd_c3, "\u{FFFD}", true),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(t1, &mut out).expect("defer"));
            assert_eq!(dec.finish_into(&mut out).expect("fin1"), exp_flag);
            assert_eq!(out, exp_fin);
            assert_eq!(dec.deferred_len, 0);
            assert!(dec.pending().is_empty());
            out.clear();
            assert!(!dec.finish_into(&mut out).expect("fin2 must be empty"));
            assert!(out.is_empty());
            assert!(dec.step_into(plain_a, &mut out).expect("next plain"));
            assert_eq!(out, "a");
        }
        {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Reject);
            dec.seed(&[p_c3]).expect("seed");
            assert_ne!(dec.deferred_len, 0);
            let mut out = String::new();
            assert!(dec.step_into(absent_id, &mut out).is_err());
            assert!(!dec.finish_into(&mut out).expect("suppressed"));
            assert!(out.is_empty());
            assert_eq!(dec.deferred_len, 0);
        }

        for skip in [true, false] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(c3, &mut out).expect("defer"));
            let emitted = dec.step_into(spec_text, &mut out).expect("spec_text");
            if skip {
                assert!(!emitted);
                assert!(dec.step_into(ba9, &mut out).expect("complete after skip"));
                assert_eq!(out, "\u{00E9}");
            } else {
                assert!(emitted);
                assert_eq!(out, "\u{FFFD}<S>");
            }
        }
        for (tok, skip, exp) in [
            (spec_bytes, true, "\u{00E9}"),
            (spec_bytes, false, "\u{FFFD}\u{FFFD}a"),
            (ov_spec_text, true, "\u{00E9}"),
            (ov_spec_text, false, "\u{FFFD}<OVERFLOW_SPEC_12>"),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(c3, &mut out).expect("defer"));
            let em = dec.step_into(tok, &mut out).expect("spec");
            if skip {
                assert!(!em);
                assert!(dec.step_into(ba9, &mut out).expect("cont"));
            } else if !em {
                assert!(dec.step_into(plain_a, &mut out).expect("settle"));
            }
            assert_eq!(out, exp);
        }
        for (policy, expect_err) in [(UnknownId::Drop, false), (UnknownId::Reject, true)] {
            for unk in [absent_id, u32::MAX] {
                let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, policy);
                let mut out = String::new();
                assert!(!dec.step_into(c3, &mut out).expect("defer"));
                assert_eq!(dec.step_into(unk, &mut out).is_err(), expect_err);
                assert_ne!(dec.deferred_len, 0);
                assert!(dec.step_into(ba9, &mut out).expect("complete"));
                assert_eq!(out, "\u{00E9}");
            }
        }
        for &(follow, want) in &[
            (plain_hi, "\u{FFFD}hi"),
            (ov_text, "\u{FFFD}overflow_text_12345"),
            (c3, "\u{FFFD}\u{FFFD}a"),
            (bff, "\u{FFFD}\u{FFFD}a"),
        ] {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(c3, &mut out).expect("defer"));
            if !dec.step_into(follow, &mut out).expect("follow") {
                assert!(dec.step_into(plain_a, &mut out).expect("settle"));
            }
            assert_eq!(out, want);
        }
        {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            assert!(!dec.step_into(p_c3, &mut out).expect("defer"));
            assert_ne!(dec.deferred_len, 0);
            dec.reset();
            assert_eq!(dec.deferred_len, 0);
            assert!(dec.pending().is_empty());
            assert_eq!(dec.fast_limit, active_limit(true));
            assert!(!dec.finish_into(&mut out).expect("empty after reset"));
            assert!(dec.step_into(plain_a, &mut out).expect("plain after reset"));
            assert_eq!(out, "a");
        }
        {
            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
            let mut out = String::new();
            let before = validated_bytes();
            assert!(dec.step_into(plain_hi, &mut out).expect("ascii"));
            assert_eq!(out, "hi");
            assert_eq!(dec.deferred_len, 0);
            assert_eq!(dec.fast_limit, active_limit(true));
            assert_eq!(validated_bytes() - before, 0);
        }
    }

    #[test]
    fn leaf_start_and_direct_char_emit_take_fast_paths_and_preserve_capacity() {
        let mut b = ByteLevelTableBuilder::with_capacity(64);
        let mut add = |bytes: &[u8], special: bool| -> u32 {
            let id = b.entries.len() as u32;
            b.push(bytes, special);
            id
        };
        let lead2 = add(&[0xC3], false); // U+00E9 first half
        let cont2 = add(&[0xA9], false);
        let lead3 = add(&[0xE4, 0xB8], false); // '中' (E4 B8 AD)
        let cont3 = add(&[0xAD], false);
        let lead3_dup = add(&[0xE4, 0xB8], false); // duplicate token text at a second id
        let cont3_dup = add(&[0xAD], false);
        let lead4 = add(&[0xF0, 0x9F, 0x98], false); // U+1F600 (F0 9F 98 80)
        let cont4 = add(&[0x80], false);
        let p1_lead3 = add(&[b' ', 0xE4, 0xB8], false); // 1-byte ASCII prefix
        let p1_lead4 = add(&[b' ', 0xF0, 0x9F, 0x98], false); // 1-byte ASCII prefix + 4-byte lead
        let p_utf8_lead3 = add(&[0xE4, 0xB8, 0xAD, 0xE6, 0x96], false); // "中" + lead of '文' (E6 96 87)
        let cont_wen = add(&[0x87], false);
        let p8_lead2 = add(b"12345678\xC3", false); // 8-byte prefix crossing 8 B min alloc
        let p8_lead3 = add(b"12345678\xE4\xB8", false);
        let p8_lead4 = add(b"12345678\xF0\x9F\x98", false);
        let p8_lead3_1 = add(b"12345678\xE4", false);
        let cont3_2 = add(&[0xB8, 0xAD], false);
        let cont3_2_with_rest = add(&[0xB8, 0xAD, b'!', b'x'], false);
        let p8_lead4_1 = add(b"12345678\xF0", false);
        let cont4_3 = add(&[0x9F, 0x98, 0x80], false);
        let p8_lead4_2 = add(b"12345678\xF0\x9F", false);
        let cont4_2 = add(&[0x98, 0x80], false);
        let cont2_with_rest = add(&[0xA9, b'!', b'x'], false);
        let cont3_with_rest = add(&[0xAD, b'!', b'x'], false);
        let sp_skip = add(b"<sp>", true);
        let table = b.finish();

        for skip in [false, true] {
            for &(t1, t2, want, rest_len) in &[
                (lead2, cont2, "\u{00E9}", 0usize),
                (lead3, cont3, "\u{4E2D}", 0),
                (lead3_dup, cont3_dup, "\u{4E2D}", 0),
                (lead4, cont4, "\u{1F600}", 0),
                (p1_lead3, cont3, " \u{4E2D}", 0),
                (p_utf8_lead3, cont_wen, "\u{4E2D}\u{6587}", 0),
                (p8_lead2, cont2, "12345678\u{00E9}", 0),
                (p8_lead3, cont3, "12345678\u{4E2D}", 0),
                (p8_lead4, cont4, "12345678\u{1F600}", 0),
                (p8_lead3_1, cont3_2, "12345678\u{4E2D}", 0),
                (p8_lead4_1, cont4_3, "12345678\u{1F600}", 0),
                (p8_lead4_2, cont4_2, "12345678\u{1F600}", 0),
                (lead3, cont3_with_rest, "\u{4E2D}!x", 2),
                (p1_lead3, cont3_with_rest, " \u{4E2D}!x", 2),
                (p8_lead2, cont2_with_rest, "12345678\u{00E9}!x", 2),
                (p8_lead3, cont3_with_rest, "12345678\u{4E2D}!x", 2),
                (p8_lead3_1, cont3_2_with_rest, "12345678\u{4E2D}!x", 2),
            ] {
                let mut dec = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
                let mut out1 = String::new();
                let v0 = validated_bytes();
                assert!(!dec.step_into(t1, &mut out1).expect("t1"));
                assert_ne!(dec.deferred_len, 0, "leaf start must defer t1={t1}");
                assert_eq!(dec.fast_limit, 0);
                assert_eq!(dec.pending.bytes.capacity(), 0);
                assert_eq!(validated_bytes() - v0, 0);
                assert!(out1.is_empty());

                if skip {
                    assert!(!dec.step_into(sp_skip, &mut out1).expect("sp"));
                    assert_ne!(dec.deferred_len, 0);
                    assert_eq!(dec.pending.bytes.capacity(), 0);
                }

                let mut out2 = String::new();
                let v1 = validated_bytes();
                assert!(dec.step_into(t2, &mut out2).expect("t2"));
                assert_eq!(out2, want);
                assert_eq!(dec.deferred_len, 0);
                assert_eq!(dec.fast_limit, active_limit(skip));
                assert_eq!(dec.pending.bytes.capacity(), 0);
                assert_eq!(validated_bytes() - v1, rest_len as u64);
                let expected_cap = {
                    let mut ref_buf = String::new();
                    ref_buf.reserve(want.len());
                    ref_buf.capacity()
                };
                assert_eq!(
                    out2.capacity(),
                    expected_cap,
                    "fresh buffer cap for {want:?}"
                );
            }

            let mut dec = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
            let mut out = String::with_capacity(4);
            out.push_str("abcd");
            assert_eq!(out.capacity(), 4);
            let v0 = validated_bytes();
            assert!(!dec.step_into(p1_lead4, &mut out).expect("p1 t1"));
            assert_ne!(dec.deferred_len, 0);
            assert_eq!(dec.pending.bytes.capacity(), 0);
            assert!(dec.step_into(cont4, &mut out).expect("p1 t2"));
            assert_eq!(out, "abcd \u{1F600}");
            assert_eq!(dec.pending.bytes.capacity(), 0);
            assert_eq!(validated_bytes() - v0, 0);
            let expected_p1_cap = {
                let mut ref_buf = String::with_capacity(4);
                ref_buf.push_str("abcd");
                ref_buf.reserve(5);
                ref_buf.capacity()
            };
            assert_eq!(expected_p1_cap, 9);
            assert_eq!(out.capacity(), expected_p1_cap, "p1_lead4 reserve(1 + 4)");
        }

        let mut dec = ByteLevelIncremental::new(Arc::clone(&table), true, UnknownId::Drop);
        let mut out = String::new();
        assert!(!dec.step_into(p1_lead3, &mut out).expect("defer"));
        assert_ne!(dec.deferred_len, 0);
        assert!(dec.finish_into(&mut out).expect("finish"));
        assert_eq!(out, " ");
        assert_eq!(dec.pending.bytes.capacity(), 0);
        out.clear();
        let v0 = validated_bytes();
        assert!(!dec.step_into(lead3, &mut out).expect("reuse t1"));
        assert_ne!(dec.deferred_len, 0);
        assert_eq!(dec.pending.bytes.capacity(), 0);
        assert!(dec.step_into(cont3, &mut out).expect("reuse t2"));
        assert_eq!(out, "\u{4E2D}");
        assert_eq!(dec.pending.bytes.capacity(), 0);
        assert_eq!(validated_bytes() - v0, 0);
    }

    #[test]
    fn deferred_odd_vocabularies_match_lossy_oracle_on_every_edge_shape() {
        let mut b = ByteLevelTableBuilder::with_capacity(256);
        let mut pieces: Vec<(Vec<u8>, bool)> = Vec::new();
        let mut add = |bytes: &[u8], special: bool| -> u32 {
            let id = pieces.len() as u32;
            b.push(bytes, special);
            pieces.push((bytes.to_vec(), special));
            id
        };

        let empty_id = add(b"", false);
        let ascii_a = add(b"a", false);
        let sp_plain = add(b"<S>", true);
        let sp_cont = add(&[0xAD], true);

        let cont80 = add(&[0x80], false);
        let cont_a0 = add(&[0xA0], false);
        let cont_bf = add(&[0xBF], false);
        let lead_c0 = add(&[0xC0], false);
        let lead_c1 = add(&[0xC1], false);
        let lead_e0 = add(&[0xE0], false);
        let lead_ed = add(&[0xED], false);
        let lead_ef = add(&[0xEF], false);
        let lead_f0 = add(&[0xF0], false);
        let lead_f4 = add(&[0xF4], false);

        let ov_e0_80 = add(&[0xE0, 0x80], false);
        let ov_80_af = add(&[0x80, 0xAF], false);
        let sur_ed_a0 = add(&[0xED, 0xA0], false);
        let sur_a0_80 = add(&[0xA0, 0x80], false);
        let sur_ed_bf = add(&[0xED, 0xBF], false);
        let ov_f0_80 = add(&[0xF0, 0x80], false);
        let hi_f4_90 = add(&[0xF4, 0x90], false);
        let hi_90_80_80 = add(&[0x90, 0x80, 0x80], false);
        let fffd_p1 = add(&[0xEF, 0xBF], false);
        let fffd_p2 = add(&[0xBD], false);
        let fffd_c2 = add(&[0xBF, 0xBD], false);
        let af_byte = add(&[0xAF], false);
        let f5_ff: Vec<u32> = (0xF5u8..=0xFF).map(|byte| add(&[byte], false)).collect();

        let mut all_cut_streams: Vec<Vec<u32>> = Vec::new();
        for ch in [
            '\u{0080}',
            '\u{00E9}',
            '\u{07FF}',
            '\u{0800}',
            '\u{4E2D}',
            '\u{D7FF}',
            '\u{E000}',
            '\u{FFFC}',
            '\u{FFFE}',
            '\u{FFFF}',
            '\u{10000}',
            '\u{1F600}',
            '\u{10FFFF}',
        ] {
            let mut buf = [0u8; 4];
            let bytes = ch.encode_utf8(&mut buf).as_bytes();
            let len = bytes.len();
            for cut in 1..len {
                let id1 = add(&bytes[..cut], false);
                let id2 = add(&bytes[cut..], false);
                all_cut_streams.push(vec![id1, id2]);
                all_cut_streams.push(vec![id1, sp_plain, id2]);
                all_cut_streams.push(vec![id1, empty_id, id2]);
                let mut p1 = vec![b' '];
                p1.extend_from_slice(&bytes[..cut]);
                let mut p2 = bytes[cut..].to_vec();
                p2.extend_from_slice(b"ok");
                let pid1 = add(&p1, false);
                let pid2 = add(&p2, false);
                all_cut_streams.push(vec![pid1, pid2]);
            }
            if len == 3 {
                let (a, b1, c) = (
                    add(&bytes[..1], false),
                    add(&bytes[1..2], false),
                    add(&bytes[2..], false),
                );
                all_cut_streams.push(vec![a, b1, c]);
            } else if len == 4 {
                let (b0, b1, b2, b3) = (
                    add(&bytes[..1], false),
                    add(&bytes[1..2], false),
                    add(&bytes[2..3], false),
                    add(&bytes[3..], false),
                );
                let b12 = add(&bytes[1..3], false);
                let b01 = add(&bytes[..2], false);
                let b23 = add(&bytes[2..], false);
                all_cut_streams.push(vec![b0, b1, b23]);
                all_cut_streams.push(vec![b0, b12, b3]);
                all_cut_streams.push(vec![b01, b2, b3]);
                all_cut_streams.push(vec![b0, b1, b2, b3]);
            }
        }

        let dup_lead = add(&[0xE4, 0xB8], false);
        let dup_lead2 = add(&[0xE4, 0xB8], false);
        let dup_cont = add(&[0xAD], false);
        let end_and_start = add(&[0xE4, 0xB8, 0xAD, 0xE6, 0x96], false);
        let cont_87 = add(&[0x87], false);

        let mut streams = all_cut_streams;
        streams.extend([
            vec![cont80, ascii_a],
            vec![cont_a0, cont_bf, ascii_a],
            vec![lead_c0, af_byte, ascii_a],
            vec![lead_c1, cont_bf, ascii_a],
            vec![lead_e0, ov_80_af, ascii_a],
            vec![ov_e0_80, af_byte, ascii_a],
            vec![lead_ed, sur_a0_80, ascii_a],
            vec![sur_ed_a0, cont80, ascii_a],
            vec![sur_ed_bf, cont_bf, ascii_a],
            vec![lead_f0, ov_80_af, cont80, ascii_a],
            vec![ov_f0_80, cont80, af_byte, ascii_a],
            vec![lead_f4, hi_90_80_80, ascii_a],
            vec![hi_f4_90, cont80, cont80, ascii_a],
            vec![fffd_p1, fffd_p2],
            vec![fffd_p1, fffd_p2, ascii_a],
            vec![lead_ef, fffd_c2, ascii_a],
            vec![lead_ef, cont_bf, fffd_p2, ascii_a],
            vec![dup_lead, dup_cont, dup_lead2, dup_cont],
            vec![end_and_start, cont_87],
            vec![end_and_start],
            vec![dup_lead, sp_cont, dup_cont],
            vec![empty_id, dup_lead, empty_id, dup_cont, empty_id],
        ]);
        for &bad_id in &f5_ff {
            streams.push(vec![bad_id, ascii_a]);
            streams.push(vec![bad_id, cont80, cont80, ascii_a]);
        }

        let table = b.finish();
        let oracle = |ids: &[u32], skip: bool| -> (Vec<(bool, String)>, (bool, String)) {
            let mut win: Vec<u8> = Vec::new();
            let mut steps = Vec::with_capacity(ids.len());
            for &id in ids {
                let (bytes, special) = &pieces[id as usize];
                if skip && *special {
                    steps.push((false, String::new()));
                    continue;
                }
                win.extend_from_slice(bytes);
                let s = String::from_utf8_lossy(&win);
                if !s.is_empty() && !s.ends_with(char::REPLACEMENT_CHARACTER) {
                    steps.push((true, s.into_owned()));
                    win.clear();
                } else {
                    steps.push((false, String::new()));
                }
            }
            let end = cut_start(&win);
            let tail = String::from_utf8_lossy(&win[..end]).into_owned();
            (steps, (end != 0, tail))
        };

        for skip in [false, true] {
            let mut reused = ByteLevelIncremental::new(Arc::clone(&table), skip, UnknownId::Drop);
            for ids in &streams {
                let (want_steps, want_fin) = oracle(ids, skip);
                let mut got_steps = Vec::with_capacity(ids.len());
                for &id in ids {
                    let mut out = String::new();
                    let em = reused.step_into(id, &mut out).expect("step");
                    got_steps.push((em, out));
                }
                let mut fin_out = String::new();
                let fin_em = reused.finish_into(&mut fin_out).expect("finish");
                assert_eq!(got_steps, want_steps, "skip={skip} ids={ids:?}");
                assert_eq!(
                    (fin_em, fin_out),
                    want_fin,
                    "finish skip={skip} ids={ids:?}"
                );
            }
        }
    }
}
