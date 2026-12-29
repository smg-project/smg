//! A native encode path for byte-level BPE tokenizers, giving the same ids as `tokenizers` for the
//! shapes it accepts at load.

#[cfg(test)]
use std::cell::Cell;
use std::{
    borrow::{Borrow, Cow},
    cell::{RefCell, RefMut},
    hash::{BuildHasher, Hash},
    ops::Range,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex, OnceLock, PoisonError,
    },
    thread::ThreadId,
    time::{Duration, Instant},
};

use aho_corasick::{
    packed, AhoCorasick, AhoCorasickBuilder, Anchored, Input, MatchKind, Span, StartKind,
};
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use serde::Serialize;
use serde_json::Value;
use thread_local::ThreadLocal;
use tokenizers::{models::ModelWrapper, Model};
use unicode_normalization_alignments::UnicodeNormalization;

mod block;
mod byte_split;
mod cased;
mod chain;
mod fast_added;
mod learned_pieces;
mod long_entries;
mod merge;
mod nfc;
mod pattern;
mod scan;
mod sentencepiece;
mod short_pieces;
mod unicode;
mod wide_pieces;

use fast_added::{FastAdded, FastState};
use learned_pieces::LearnedPieces;
use long_entries::LongEntryFilter;
use merge::{ByteTokens, MergeTable, WholeTokens, WHOLE_SAMPLE};
use nfc::NfcQuick;
use pattern::Pattern;
use sentencepiece::{CharSymbols, Marker, WORD_MARKER};
pub(crate) use short_pieces::ShortVocab;
use short_pieces::{
    Entry, ShortPieceKey, ShortPieceTable, Vacancy, WindowKey, INLINE_IDS, MIN_SLOTS,
    SHORT_PIECE_MAX_BYTES, THREAD_BACKING_SLOTS,
};
use wide_pieces::{WideKey, WidePieceTable};

use crate::{
    encode_path::{Declined, Fallback},
    word_cache::{Listing, ModelView, ReadBpe, TokenizerOf},
};

/// The split the `ByteLevel` pre-tokenizer applies itself when `use_regex`
/// is on (GPT-2 and its descendants).
const BYTE_LEVEL_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

fn class_pattern(ranges: &[(char, char)], runs: bool) -> String {
    let mut pattern = String::with_capacity(4 * ranges.len() + 4);
    pattern.push('[');
    for &(start, end) in ranges {
        if start.is_ascii() {
            for c in start..=end {
                if !c.is_ascii_alphanumeric() {
                    pattern.push('\\');
                }
                pattern.push(c);
            }
        } else {
            pattern.push(start);
            if end > start {
                pattern.push('-');
                pattern.push(end);
            }
        }
    }
    pattern.push(']');
    if runs {
        pattern.push('+');
    }
    pattern
}

const CACHED_PIECE_MAX_BYTES: usize = 64;
const LONG_PIECE_MAX_BYTES: usize = 16 << 10;

const WORD_SCAN_MIN_BYTES: usize = PARALLEL_CHUNK_BYTES;
const ASCII_HEAD_BYTES: usize = 256;
const PIECE_CACHE_CAPACITY: usize = 262_144;
const FULL_SHARE_PACKED: usize = ShortPieceTable::slots_for(PIECE_CACHE_CAPACITY) / 4 * 3;
/// An insert that would make a run of this many taken slots refuses the piece; both tables are
/// caches, so a refused piece is merged again to the same ids.
const PROBE_SLOTS: usize = 1_024;

/// Zero is an empty slot's tag in both tables.
#[inline(always)]
fn run_fits(tags: &[u8], mask: usize, slot: usize, len: usize) -> bool {
    if len + 1 < PROBE_SLOTS {
        return true;
    }
    if let (Some(before), Some(after)) = (
        tags.get(..slot).and_then(|s| s.last_chunk::<8>()),
        tags.get(slot + 1..).and_then(|s| s.first_chunk::<8>()),
    ) {
        if zero_bytes(u64::from_le_bytes(*before)) != 0
            && zero_bytes(u64::from_le_bytes(*after)) != 0
        {
            return true;
        }
    }
    run_fits_slow(tags, mask, slot)
}

#[cold]
#[inline(never)]
fn run_fits_slow(tags: &[u8], mask: usize, slot: usize) -> bool {
    let behind = taken_behind(tags, mask, slot, PROBE_SLOTS - 1);
    behind + 1 < PROBE_SLOTS
        && behind + 1 + taken_ahead(tags, mask, slot, PROBE_SLOTS - 1 - behind) < PROBE_SLOTS
}

const fn zero_bytes(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    !(((word & LOW) + LOW) | word | LOW)
}

fn taken_behind(tags: &[u8], mask: usize, slot: usize, most: usize) -> usize {
    let mut taken = 0;
    let mut at = slot.wrapping_sub(1) & mask;
    while taken < most {
        if let Some(eight) = tags[..=at].last_chunk::<8>() {
            let empty = zero_bytes(u64::from_le_bytes(*eight));
            if empty != 0 {
                return taken + (empty.leading_zeros() / 8) as usize;
            }
            taken += 8;
            at = at.wrapping_sub(8) & mask;
        } else if tags[at] == 0 {
            return taken;
        } else {
            taken += 1;
            at = at.wrapping_sub(1) & mask;
        }
    }
    taken
}

fn taken_ahead(tags: &[u8], mask: usize, slot: usize, most: usize) -> usize {
    let mut taken = 0;
    let mut at = (slot + 1) & mask;
    while taken < most {
        if let Some(eight) = tags[at..].first_chunk::<8>() {
            let empty = zero_bytes(u64::from_le_bytes(*eight));
            if empty != 0 {
                return taken + (empty.trailing_zeros() / 8) as usize;
            }
            taken += 8;
            at = (at + 8) & mask;
        } else if tags[at] == 0 {
            return taken;
        } else {
            taken += 1;
            at = (at + 1) & mask;
        }
    }
    taken
}
/// A thread's own cap is this divided by the number of threads that have encoded with the encoder,
/// never more than `PIECE_CACHE_CAPACITY`.
const PIECE_CACHE_TOTAL_CAPACITY: usize = 16 * PIECE_CACHE_CAPACITY;
const GROWN_SHARE_PART: usize = 4;
/// A pool thread is not counted, and the count never falls: it is of threads that have called, not
/// of those calling now.
const LEARNED_FROM_THREADS: usize = 8;
const ASKS_JUDGED: u32 = 256;
const ASKS_OF_USE_PART: u32 = 2;
const ASKS_RESTED: usize = 4_096;
const LONG_PIECE_BYTES_CAPACITY: usize = 8 << 20;
const LONG_PIECE_BYTES_TOTAL: usize = 128 << 20;
const LONG_PIECE_ENTRY_BYTES: usize = size_of::<(Box<[u8]>, Box<[u32]>)>();

const PARALLEL_MIN_BYTES: usize = 64 << 10;
const READ_AT_ONCE_BYTES: usize = PARALLEL_MIN_BYTES;
const LOAD_READ_HOLDS: Duration = Duration::from_millis(10);
const READ_BACK_MIN_BYTES: usize = 4096;
const READ_BACK_BASE: Duration = Duration::from_micros(20);
const READ_BACK_PER_BYTE: Duration = Duration::from_nanos(32);
const READ_BACK_WITHIN: Duration = Duration::from_millis(20);

fn processors() -> usize {
    std::thread::available_parallelism().map_or(usize::MAX, usize::from)
}

/// Appends the ids of a prompt's serial segments straight to the caller's buffer, lazily borrowing
/// this thread's [`PieceCache`] at the first serial piece and reusing `mapped`. A pool-sized piece
/// (which encodes into a temporary buffer and copies) or a declined piece releases the borrow.
pub(crate) struct PieceSession<'a> {
    encoder: &'a NativeEncoder,
    total_bytes: usize,
    cache: Option<RefMut<'a, PieceCache>>,
    mapped: String,
    inside: Option<Inside<'a>>,
    warmed: bool,
}

impl PieceSession<'_> {
    /// Appends the ids of `text` to `ids`. On `Err`, `ids` is truncated back to its length on
    /// entry and the cache borrow and contention guard are released for the caller's fallback.
    /// After a non-empty serial call the session retains this thread's piece cache until a pool
    /// handoff, `Err`, or drop; while held, another encode on the same encoder on this thread
    /// panics in `borrow_mut`.
    pub(crate) fn encode_into(
        &mut self,
        model: Option<&ModelWrapper>,
        text: &str,
        added: bool,
        at_start: bool,
        ids: &mut Vec<u32>,
    ) -> Result<(), Fallback> {
        if text.is_empty() {
            return Ok(());
        }
        if NativeEncoder::worth_the_pool(text) {
            self.cache = None;
            self.inside = None;
            let tmp = self
                .encoder
                .encode_units(model, text, true, added, false, at_start)?;
            ids.extend_from_slice(&tmp);
            return Ok(());
        }
        let cache = self.cache.get_or_insert_with(|| {
            let first = !std::mem::replace(&mut self.warmed, true);
            let mut cache = if first {
                self.encoder.piece_cache_for_text(self.total_bytes)
            } else {
                self.encoder.piece_cache_for_call()
            };
            if self.total_bytes >= READ_BACK_MIN_BYTES {
                let others = self.encoder.inside.fetch_add(1, Ordering::Relaxed);
                self.inside = Some(Inside(&self.encoder.inside));
                if first {
                    if others >= self.encoder.processors {
                        if cache.reads_back(Instant::now(), self.total_bytes) {
                            cache.packed.read_through();
                        }
                    } else {
                        cache.last_long = None;
                    }
                }
            }
            cache
        });
        let words = text.len() >= WORD_SCAN_MIN_BYTES;
        let saved = ids.len();
        let res = if !added && self.encoder.normalizer == Normalizer::None {
            self.encoder.encode_serial(
                model,
                &[Segment::Text(text)],
                words,
                at_start,
                &mut self.mapped,
                ids,
                cache,
            )
        } else {
            let gaps = (self.encoder.normalizer != Normalizer::None && !self.encoder.in_form(text))
                .then(|| self.encoder.normalized_gaps(text, added));
            let units = match &gaps {
                Some(gaps) => self.encoder.units_of(gaps, false, added),
                None => self.encoder.units(text, false, added),
            };
            self.encoder.encode_serial(
                model,
                units.as_slice(),
                words,
                at_start,
                &mut self.mapped,
                ids,
                cache,
            )
        };
        if let Err(fb) = res {
            cache.waiting.clear();
            ids.truncate(saved);
            self.cache = None;
            self.inside = None;
            return Err(fb);
        }
        Ok(())
    }
}

struct Inside<'a>(&'a AtomicUsize);

impl Drop for Inside<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}
const PARALLEL_CHUNK_BYTES: usize = 32 << 10;
const OWN_UNIT_MIN_BYTES: usize = 1 << 10;
/// The pool is built for the seed read and joined before the load returns: rayon's global pool
/// would keep its threads idle for the life of the process.
const SEED_THREADS: usize = 4;
const SEED_WINDOW: usize = 1 << 14;
const CUT_CHECK_WINDOW: usize = 128;
const CUT_SEARCH_SKIP: usize = 512;
const CUT_CHECK_REACH: usize = 2 << 10;
const MAX_REJECTED_CUT_CANDIDATES: usize = 64;
const CUT_SPANS_KEPT: usize = 4 << 10;

type PieceIds = FxHashMap<Box<[u8]>, Box<[u32]>>;

type CutSpans = [Vec<(usize, usize)>; 3];

#[derive(Clone, Copy)]
struct SeededIds {
    count: u8,
    ids: [u32; INLINE_IDS],
}

impl SeededIds {
    fn of(ids: &[u32]) -> Self {
        let mut first = [0; INLINE_IDS];
        for (to, &id) in first.iter_mut().zip(ids) {
            *to = id;
        }
        Self {
            count: ids.len() as u8,
            ids: first,
        }
    }

    fn inline(&self) -> Option<&[u32]> {
        self.ids.get(..usize::from(self.count))
    }
}

#[derive(Default)]
struct SeedScratch {
    ids: Vec<u32>,
    symbols: Vec<u32>,
}

enum Seeded {
    Short(ShortPieceKey, SeededIds),
    /// The loading thread asks the model for no entry, since a call leaves a record of the model in
    /// the calling thread's word cache.
    Asked(ShortPieceKey, Box<[u32]>),
    Long(Box<[u8]>),
}

const _: () = assert!(size_of::<Option<Option<Seeded>>>() == 48);

const WAITING_PIECES: usize = 32;
const WAITING_GAP: usize = 32;
const NEAR_SEED_SLOTS: usize = 131_072;

const ASK_AHEAD: usize = 32;
const ASK_AHEAD_SLOTS: usize = 8 * THREAD_BACKING_SLOTS;

#[derive(Clone, Copy)]
struct Asked {
    start: usize,
    end: usize,
    key: Option<ShortPieceKey>,
    hash: u64,
}

struct Waiting {
    vacancy: Vacancy,
    at: usize,
}

struct PieceCache {
    packed: ShortPieceTable,
    wide: WidePieceTable,
    short: PieceIds,
    long: PieceIds,
    long_bytes: usize,
    symbols: Vec<u32>,
    unit_ascii: bool,
    share: usize,
    waiting: Vec<Waiting>,
    answer: Vec<u32>,
    last_miss: usize,
    clears: usize,
    /// `clears` when the waiting pieces were last answered: after a clear since then a vacancy may
    /// name no slot of the table as it is, and every waiting piece asks the table again.
    answered_clears: usize,
    shares: bool,
    calls_to_read: u8,
    asked: u32,
    of_use: u32,
    asks_from: usize,
    last_long: Option<(Instant, usize)>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct Walks {
    walk: usize,
    units: [usize; Walks::COUNT],
    folded_reads: [usize; Walks::COUNT],
    in_window_reads: [usize; Walks::COUNT],
    in_window_longs: [usize; Walks::COUNT],
    in_window_edges: [usize; Walks::COUNT],
    split_reads: [usize; Walks::COUNT],
    split_hits: [usize; Walks::COUNT],
    split_longs: [usize; Walks::COUNT],
    split_edges: [usize; Walks::COUNT],
    chain_block_words: usize,
    chain_block_non_words: usize,
    chain_as_words: usize,
    chain_as_ascii: usize,
    chain_as_non_words: usize,
    folded_compares: [usize; Walks::COUNT],
}

#[cfg(test)]
thread_local! {
    static WALKS: Cell<Walks> = const { Cell::new(Walks::NONE_YET) };
    static CASED_ASCII_UNITS: Cell<usize> = const { Cell::new(0) };
    static CASED_GENERAL_UNITS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
impl Walks {
    const NONE: usize = 0;
    const UNCASED_BLOCKS: usize = 1;
    const CASED_BLOCKS: usize = 2;
    const CHAIN: usize = 3;
    const SINGLE_STAGE: usize = 4;
    const UNCASED_ASKED_AHEAD: usize = 5;
    const CASED_ASKED_AHEAD: usize = 6;
    const COUNT: usize = 7;
    const NONE_YET: Self = Self {
        walk: Self::NONE,
        units: [0; Self::COUNT],
        folded_reads: [0; Self::COUNT],
        in_window_reads: [0; Self::COUNT],
        in_window_longs: [0; Self::COUNT],
        in_window_edges: [0; Self::COUNT],
        split_reads: [0; Self::COUNT],
        split_hits: [0; Self::COUNT],
        split_longs: [0; Self::COUNT],
        split_edges: [0; Self::COUNT],
        chain_block_words: 0,
        chain_block_non_words: 0,
        chain_as_words: 0,
        chain_as_ascii: 0,
        chain_as_non_words: 0,
        folded_compares: [0; Self::COUNT],
    };

    fn update(change: impl FnOnce(&mut Self)) {
        WALKS.with(|walks| {
            let mut counted = walks.get();
            change(&mut counted);
            walks.set(counted);
        });
    }

    fn counted() -> Self {
        WALKS.get()
    }

    fn reset() {
        WALKS.set(Self::NONE_YET);
    }

    fn enter(walk: usize) -> WalkTag {
        let mut before = Self::NONE;
        Self::update(|walks| {
            before = walks.walk;
            walks.walk = walk;
            walks.units[walk] += 1;
        });
        WalkTag(before)
    }

    fn count_folded_read() {
        Self::update(|walks| walks.folded_reads[walks.walk] += 1);
    }

    fn count_in_window_read() {
        Self::update(|walks| {
            walks.folded_reads[walks.walk] += 1;
            walks.in_window_reads[walks.walk] += 1;
        });
    }

    fn count_in_window_long() {
        Self::update(|walks| walks.in_window_longs[walks.walk] += 1);
    }

    fn count_in_window_edge() {
        Self::update(|walks| walks.in_window_edges[walks.walk] += 1);
    }

    fn count_split_arm(arm: WindowKey) {
        Self::update(|walks| {
            walks.split_reads[walks.walk] += 1;
            match arm {
                WindowKey::Hit(_) => walks.split_hits[walks.walk] += 1,
                WindowKey::Long => walks.split_longs[walks.walk] += 1,
                WindowKey::Edge => walks.split_edges[walks.walk] += 1,
            }
        });
    }

    fn count_chain_by_blocks(words: bool) {
        Self::update(|walks| {
            if words {
                walks.chain_block_words += 1;
            } else {
                walks.chain_block_non_words += 1;
            }
        });
    }

    fn count_chain_as(words: bool, ascii: bool) {
        Self::update(|walks| {
            if words {
                walks.chain_as_words += 1;
                if ascii {
                    walks.chain_as_ascii += 1;
                }
            } else {
                walks.chain_as_non_words += 1;
            }
        });
    }

    fn count_folded_compare() {
        Self::update(|walks| walks.folded_compares[walks.walk] += 1);
    }
}

#[cfg(test)]
struct WalkTag(usize);

#[cfg(test)]
impl Drop for WalkTag {
    fn drop(&mut self) {
        let before = self.0;
        Walks::update(|walks| walks.walk = before);
    }
}

impl PieceCache {
    fn with_share(share: usize) -> Self {
        Self {
            packed: ShortPieceTable::new(),
            wide: WidePieceTable::new(),
            short: PieceIds::default(),
            long: PieceIds::default(),
            long_bytes: 0,
            symbols: Vec::new(),
            unit_ascii: false,
            share,
            waiting: Vec::new(),
            answer: Vec::new(),
            last_miss: 0,
            clears: 0,
            answered_clears: 0,
            shares: false,
            calls_to_read: 2,
            asked: 0,
            of_use: 0,
            asks_from: 0,
            last_long: None,
        }
    }

    fn reads_back(&mut self, now: Instant, bytes: usize) -> bool {
        let last = self.last_long.replace((now, bytes));
        last.is_some_and(|(then, last_bytes)| {
            let gap = now.saturating_duration_since(then);
            let last_bytes = u32::try_from(last_bytes).unwrap_or(u32::MAX);
            gap > READ_BACK_BASE + READ_BACK_PER_BYTE.saturating_mul(last_bytes)
                && gap < READ_BACK_WITHIN
        })
    }

    fn long_held_bytes(&self) -> usize {
        self.long_bytes + (self.long.capacity() - self.long.len()) * LONG_PIECE_ENTRY_BYTES
    }

    fn clear_long_within(&mut self, share: usize) {
        if self.long.capacity() * LONG_PIECE_ENTRY_BYTES > 4 * share {
            self.remake_long();
        } else {
            self.long.clear();
            self.long_bytes = 0;
        }
    }

    /// A clear in place would not do: a map grown under a wider share would be over the bound again
    /// with its first entries back, emptying the tier at every call.
    fn remake_long(&mut self) {
        self.long = PieceIds::default();
        self.long_bytes = 0;
    }

    fn short_entries(&self) -> usize {
        self.packed.len() + self.wide.len() + self.short.len()
    }

    fn counted_entries(&self, share: usize) -> usize {
        if share < PIECE_CACHE_CAPACITY {
            self.short_entries()
        } else {
            self.wide.len() + self.short.len()
        }
    }

    /// At the full share the packed table is counted by its slots, apart from the other two; one
    /// count over the three would clear them all while those slots were at most half full.
    fn short_full(&self, share: usize) -> bool {
        self.counted_entries(share) >= share
            || (share >= PIECE_CACHE_CAPACITY && self.packed.len() >= FULL_SHARE_PACKED)
    }

    #[inline(always)]
    fn batch_fits(&self, share: usize, extra: usize) -> bool {
        if share < PIECE_CACHE_CAPACITY {
            self.short_entries() + extra <= share
        } else {
            self.wide.len() + self.short.len() < share
                && self.packed.len() + extra <= FULL_SHARE_PACKED
        }
    }

    fn judge_asks(&mut self, asked: u32, of_use: u32) {
        self.asked += asked;
        self.of_use += of_use;
        if self.asked >= ASKS_JUDGED {
            if self.of_use < self.asked / ASKS_OF_USE_PART {
                self.shares = false;
                self.asks_from = self.short_entries() + ASKS_RESTED;
            }
            self.asked = 0;
            self.of_use = 0;
        }
    }

    fn wide_slots(&self) -> usize {
        self.wide.slots()
    }

    fn packed_slots(&self) -> usize {
        self.packed.slots()
    }

    fn map_capacity(&self) -> usize {
        self.short.capacity()
    }

    fn clear_short(&mut self, share: usize) {
        self.clears += 1;
        self.asked = 0;
        self.of_use = 0;
        self.asks_from = 0;
        self.packed.clear(share);
        self.wide.clear(share);
        if self.short.capacity() > 2 * share {
            self.short = PieceIds::default();
        } else {
            self.short.clear();
        }
    }

    fn get(&self, piece: &[u8]) -> Option<&[u32]> {
        let tier = if piece.len() <= CACHED_PIECE_MAX_BYTES {
            &self.short
        } else {
            &self.long
        };
        tier.get(piece).map(|ids| &**ids)
    }
}

/// A literal split string as the regex that matches it, the way `Split`
/// compiles a `String` pattern: every non-alphanumeric character escaped.
fn escape_literal(literal: &str) -> String {
    let mut out = String::with_capacity(literal.len() * 2);
    for c in literal.chars() {
        if !c.is_alphanumeric() {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Word at a time: in `stretches`, 64-byte chunks slow short runs.
fn first_non_ascii(bytes: &[u8]) -> Option<usize> {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let (words, _) = bytes.as_chunks::<8>();
    let at = 8 * words
        .iter()
        .position(|word| u64::from_ne_bytes(*word) & HIGH_BITS != 0)
        .unwrap_or(words.len());
    bytes[at..]
        .iter()
        .position(|byte| !byte.is_ascii())
        .map(|i| at + i)
}

/// Each ideograph has combining class 0, no decomposition and no part in any canonical composition,
/// so a run of them is in NFC and NFKC and either side of it is a cut.
fn ideograph_run(bytes: &[u8]) -> usize {
    let mut at = 0;
    while at + 3 <= bytes.len() && matches!(bytes[at], 0xE4..=0xE9) {
        at += 3;
    }
    at
}

fn checked_run(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .position(|byte| byte.is_ascii() || matches!(byte, 0xE4..=0xE9))
        .unwrap_or(bytes.len())
}

fn stretches(text: &str) -> impl Iterator<Item = (usize, &str, bool)> {
    let bytes = text.as_bytes();
    let mut at = 0;
    std::iter::from_fn(move || {
        let start = at;
        let rest = &bytes[start..];
        let (len, settled) = match rest.first() {
            None => return None,
            Some(first) if first.is_ascii() => match first_non_ascii(rest) {
                None => (rest.len(), true),
                Some(run) if ideograph_run(&rest[run..]) > 0 => (run, true),
                // Short of the ASCII character before the run: a mark at its start composes with
                // that character.
                Some(run) if run > 1 => (run - 1, true),
                Some(run) => (run + checked_run(&rest[run..]), false),
            },
            Some(_) => match ideograph_run(rest) {
                0 => (checked_run(rest), false),
                run => (run, true),
            },
        };
        at = start + len;
        Some((start, &text[start..at], settled))
    })
}

fn is_normalized(text: &str, form: Normalizer) -> bool {
    stretches(text).all(|(_, stretch, settled)| settled || form.holds(stretch))
}

/// NFKC keeps this path, since NFKC's check answers No for every compatibility character NFC calls
/// Yes.
fn normalize<'a>(text: &'a str, form: Normalizer, quick: Option<&NfcQuick>) -> Cow<'a, str> {
    if let (Normalizer::Nfc, Some(quick)) = (form, quick) {
        return quick.normalize(text);
    }
    let mut owned: Option<String> = None;
    for (start, stretch, settled) in stretches(text) {
        if settled || form.holds(stretch) {
            if let Some(out) = &mut owned {
                out.push_str(stretch);
            }
        } else {
            let out = owned.get_or_insert_with(|| {
                let mut out = String::with_capacity(normalized_capacity(text));
                out.push_str(&text[..start]);
                out
            });
            form.normalize_into(stretch, out);
        }
    }
    owned.map_or(Cow::Borrowed(text), Cow::Owned)
}

fn normalized_capacity(text: &str) -> usize {
    text.len() + 16
}

/// GPT-2's `bytes_to_unicode`: the alphabet character for each byte.
fn bytes_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next_escape = 0x100u32;
    for (byte, slot) in table.iter_mut().enumerate() {
        let byte = byte as u8;
        let printable = (b'!'..=b'~').contains(&byte)
            || (0xA1..=0xAC).contains(&byte)
            || (0xAE..=0xFF).contains(&byte);
        *slot = if printable {
            char::from(byte)
        } else {
            next_escape += 1;
            char::from_u32(next_escape - 1).unwrap_or('\0')
        };
    }
    table
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Normalizer {
    None,
    Nfc,
    Nfkc,
}

impl Normalizer {
    fn holds(self, stretch: &str) -> bool {
        match self {
            Self::None => true,
            Self::Nfc => unicode_normalization_alignments::is_nfc(stretch),
            Self::Nfkc => unicode_normalization_alignments::is_nfkc(stretch),
        }
    }

    fn normalize_into(self, stretch: &str, out: &mut String) {
        match self {
            Self::None => out.push_str(stretch),
            Self::Nfc => out.extend(stretch.nfc().map(|(ch, _)| ch)),
            Self::Nfkc => out.extend(stretch.nfkc().map(|(ch, _)| ch)),
        }
    }
}

struct Stage {
    pattern: Pattern,
    pieces: Pieces,
    digits: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pieces {
    MatchesAndGaps,
    Matches,
    Gaps,
    MatchesWithNextGap,
}

impl Pieces {
    fn walk(self) -> Walk {
        match self {
            Self::MatchesAndGaps => Walk::Apart {
                gaps: true,
                matches: true,
            },
            Self::Matches => Walk::Apart {
                gaps: false,
                matches: true,
            },
            Self::Gaps => Walk::Apart {
                gaps: true,
                matches: false,
            },
            Self::MatchesWithNextGap => Walk::Merged,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Walk {
    Apart { gaps: bool, matches: bool },
    Merged,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Added {
    content: String,
    id: u32,
    lstrip: bool,
    rstrip: bool,
}

impl Added {
    pub(crate) fn plain(content: String, id: u32) -> Self {
        Self {
            content,
            id,
            lstrip: false,
            rstrip: false,
        }
    }
}

type AddedTokenList = Vec<Added>;

pub(crate) struct AddedTokens {
    automaton: AhoCorasick,
    ids: Vec<u32>,
    strips: Option<Vec<(bool, bool)>>,
    prefixes: Option<Prefixes>,
    fast: Option<FastAdded>,
}

struct Prefixes {
    searcher: Search,
}

impl Prefixes {
    const MAX_LEN: usize = 16;
    const MIN_LEN: usize = 3;
    const MAX_COUNT: usize = 64;
    /// The most patterns the library's packed searcher takes in its narrow form (as of
    /// its version 1.1), which reads up to twice the bytes per step of its wide form.
    const NARROW_COUNT: usize = 32;
    const NARROW_MIN_LEN: usize = 8;
    const MAX_FIRST_BYTES: usize = 16;
    const MAX_INNER: usize = 1;

    fn wanted(tokens: &[Added]) -> bool {
        let mut firsts: Vec<u8> = tokens
            .iter()
            .filter_map(|token| token.content.bytes().next())
            .collect();
        firsts.sort_unstable();
        firsts.dedup();
        firsts.len() > 3
            || firsts.iter().any(|first| !first.is_ascii())
            || (firsts.len() > 1 && firsts.iter().any(|first| !b"<[]".contains(first)))
    }

    fn distinct(tokens: &[Added], len: usize) -> Vec<&[u8]> {
        let mut prefixes: Vec<&[u8]> = tokens
            .iter()
            .map(|token| &token.content.as_bytes()[..token.content.len().min(len)])
            .collect();
        prefixes.sort_unstable();
        prefixes.dedup();
        prefixes
    }

    fn chosen(tokens: &[Added]) -> Option<Vec<&[u8]>> {
        let longest = |shortest: usize, most: usize| {
            (shortest..=Self::MAX_LEN)
                .rev()
                .map(|len| (len, Self::distinct(tokens, len)))
                .find(|(_, prefixes)| prefixes.len() <= most)
        };
        let (len, prefixes) = longest(Self::NARROW_MIN_LEN, Self::NARROW_COUNT)
            .or_else(|| longest(1, Self::MAX_COUNT))?;
        let cut_short = tokens.iter().any(|token| token.content.len() > len);
        (!cut_short || len >= Self::MIN_LEN).then_some(prefixes)
    }

    fn of(tokens: &[Added]) -> Option<Self> {
        let firsts = Self::distinct(tokens, 1);
        let bytes: Vec<u8> = firsts
            .iter()
            .filter_map(|first| first.first().copied())
            .collect();
        if let [a, .., c] = bytes[..] {
            if bytes.len() <= 3 && bytes.iter().all(u8::is_ascii) {
                let bytes = [a, bytes[1], c];
                let seconds = Self::seconds_of(tokens, bytes);
                let inner = |token: &Added| {
                    let content = token.content.as_bytes();
                    let pairs = content.iter().zip(content.iter().skip(1));
                    pairs
                        .skip(1)
                        .filter(|(first, second)| {
                            bytes
                                .iter()
                                .position(|byte| byte == *first)
                                .is_some_and(|which| seconds[which][usize::from(**second)])
                        })
                        .count()
                };
                if tokens.iter().any(|token| inner(token) > Self::MAX_INNER) {
                    return None;
                }
                let pair = Pair::of(bytes, &seconds);
                return Some(Self {
                    searcher: Search::FirstBytes(bytes, Box::new(seconds), pair),
                });
            }
        }
        let prefixes = Self::chosen(tokens)?;
        let searcher = Self::searcher(&prefixes).or_else(|| {
            (firsts.len() <= Self::MAX_FIRST_BYTES)
                .then(|| Self::searcher(&firsts))
                .flatten()
        })?;
        Some(Self {
            searcher: Search::Packed(searcher),
        })
    }

    #[inline]
    fn seconds_of(tokens: &[Added], bytes: [u8; 3]) -> [[bool; 256]; 3] {
        let mut seconds = [[false; 256]; 3];
        for token in tokens {
            let content = token.content.as_bytes();
            let Some(which) = bytes.iter().position(|byte| content.first() == Some(byte)) else {
                continue;
            };
            match content.get(1) {
                Some(&second) => seconds[which][usize::from(second)] = true,
                None => seconds[which] = [true; 256],
            }
        }
        seconds
    }

    fn searcher(patterns: &[&[u8]]) -> Option<packed::Searcher> {
        packed::Config::new()
            .match_kind(packed::MatchKind::LeftmostFirst)
            .builder()
            .extend(patterns)
            .build()
    }

    /// `sought` is this text's: through it the byte search counts the places of a common first byte
    /// that start nothing and hands the text to the split search.
    fn next(&self, text: &str, from: usize, sought: &mut Sought) -> Option<usize> {
        match &self.searcher {
            Search::Packed(searcher) => searcher
                .find_in(text, Span::from(from..text.len()))
                .map(|found| found.start()),
            Search::FirstBytes([a, b, c], seconds, pair) => {
                let bytes = text.as_bytes();
                let mut from = from;
                loop {
                    if let Some(pair) = pair {
                        if sought.misses >= Pair::MISSES {
                            return pair.next(bytes, from, [*a, *b, *c], seconds, sought);
                        }
                    }
                    let mut at = from + memchr::memchr3(*a, *b, *c, bytes.get(from..)?)?;
                    loop {
                        let which = match bytes.get(at)? {
                            byte if byte == a => 0,
                            byte if byte == b => 1,
                            _ => 2,
                        };
                        match bytes.get(at + 1) {
                            Some(&second) if !seconds[which][usize::from(second)] => {
                                if pair.as_ref().is_some_and(|pair| pair.common == which) {
                                    sought.misses = sought.misses.saturating_add(1);
                                    if sought.misses >= Pair::MISSES {
                                        from = at + 1;
                                        break;
                                    }
                                }
                                if [*a, *b, *c].contains(&second) {
                                    at += 1;
                                } else {
                                    from = at + 2;
                                    break;
                                }
                            }
                            _ => return Some(at),
                        }
                    }
                }
            }
        }
    }
}

// Expected on x86-64 only: on aarch64 the variants do not differ enough, and an unmet expectation
// fails the lint with warnings denied.
#[cfg_attr(
    target_arch = "x86_64",
    expect(
        clippy::large_enum_variant,
        reason = "one per tokenizer, never moved once built; a box adds a load to a search call"
    )
)]
enum Search {
    Packed(packed::Searcher),
    FirstBytes([u8; 3], Box<[[bool; 256]; 3]>, Option<Pair>),
}

struct Pair {
    common: usize,
    rare: [u8; 2],
    finder: memchr::memmem::Finder<'static>,
}

impl Pair {
    const MISSES: u8 = 2;

    fn of(firsts: [u8; 3], seconds: &[[bool; 256]; 3]) -> Option<Self> {
        let mut distinct = firsts.to_vec();
        distinct.dedup();
        let (rare, commons): (Vec<u8>, Vec<u8>) = distinct
            .iter()
            .copied()
            .partition(|first| b"<[]".contains(first));
        let [common] = commons[..] else {
            return None;
        };
        let which = firsts.iter().position(|first| *first == common)?;
        let mut follows = (0..=u8::MAX).filter(|second| seconds[which][usize::from(*second)]);
        let (Some(second), None) = (follows.next(), follows.next()) else {
            return None;
        };
        Some(Self {
            common: which,
            rare: [*rare.first()?, *rare.last()?],
            finder: memchr::memmem::Finder::new(&[common, second]).into_owned(),
        })
    }

    fn next(
        &self,
        bytes: &[u8],
        from: usize,
        firsts: [u8; 3],
        seconds: &[[bool; 256]; 3],
        sought: &mut Sought,
    ) -> Option<usize> {
        if sought.rare < from {
            sought.rare = self.rare_from(bytes, from, firsts, seconds);
        }
        if sought.pair < from {
            sought.pair = bytes
                .get(from..)
                .and_then(|rest| self.finder.find(rest))
                .map_or(usize::MAX, |found| from + found);
        }
        let at = sought.rare.min(sought.pair);
        (at != usize::MAX).then_some(at)
    }

    fn rare_from(
        &self,
        bytes: &[u8],
        mut from: usize,
        firsts: [u8; 3],
        seconds: &[[bool; 256]; 3],
    ) -> usize {
        let [a, b] = self.rare;
        while let Some(found) = bytes
            .get(from..)
            .and_then(|rest| memchr::memchr2(a, b, rest))
        {
            let at = from + found;
            let which = firsts
                .iter()
                .position(|first| bytes.get(at) == Some(first))
                .unwrap_or(0);
            match bytes.get(at + 1) {
                Some(&second) if !seconds[which][usize::from(second)] => from = at + 1,
                _ => return at,
            }
        }
        usize::MAX
    }
}

#[derive(Default)]
struct Sought {
    misses: u8,
    rare: usize,
    pair: usize,
}

impl AddedTokens {
    pub(crate) fn build(tokens: &[Added]) -> Result<Option<Self>, Declined> {
        Self::build_with_fast(tokens, true)
    }

    fn build_automaton_only(tokens: &[Added]) -> Result<Option<Self>, Declined> {
        Self::build_with_fast(tokens, false)
    }

    fn build_with_fast(tokens: &[Added], build_fast: bool) -> Result<Option<Self>, Declined> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let prefixes = Prefixes::wanted(tokens)
            .then(|| Prefixes::of(tokens))
            .flatten();
        let automaton = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .start_kind(if prefixes.is_some() {
                StartKind::Anchored
            } else {
                StartKind::Unanchored
            })
            .build(tokens.iter().map(|token| token.content.as_bytes()))
            .map_err(|e| Declined::from(format!("the added tokens form no automaton: {e}")))?;
        Ok(Some(Self {
            automaton,
            ids: tokens.iter().map(|token| token.id).collect(),
            strips: tokens
                .iter()
                .any(|token| token.lstrip || token.rstrip)
                .then(|| {
                    tokens
                        .iter()
                        .map(|token| (token.lstrip, token.rstrip))
                        .collect()
                }),
            prefixes,
            fast: build_fast.then(|| FastAdded::of(tokens)).flatten(),
        }))
    }

    fn matches<'a>(&'a self, text: &'a str) -> impl Iterator<Item = (Range<usize>, usize)> + 'a {
        let mut state = FastState::default();
        let mut slow = self
            .fast
            .is_none()
            .then(|| self.matches_automaton_from(text, 0));
        std::iter::from_fn(move || {
            if let Some(iter) = &mut slow {
                return iter.next();
            }
            self.fast
                .as_ref()?
                .next_match(text, &mut state)
                .or_else(|| {
                    state
                        .handed_over
                        .then(|| {
                            slow.insert(self.matches_automaton_from(text, state.at))
                                .next()
                        })
                        .flatten()
                })
        })
    }

    /// A match the widening before it leaves empty is no match, as the reference drops that empty
    /// split. The search goes on from a match's own end, not its widened one, as the reference's
    /// loop does.
    fn matches_automaton_from<'a>(
        &'a self,
        text: &'a str,
        mut at: usize,
    ) -> impl Iterator<Item = (Range<usize>, usize)> + 'a {
        let mut taken = 0;
        let mut sought = Sought::default();
        std::iter::from_fn(move || loop {
            let Some(prefixes) = &self.prefixes else {
                let input = Input::new(text).range(at..);
                let found = self.automaton.find(input)?;
                at = found.end();
                let index = found.pattern().as_usize();
                let range = self.stripped(text, found.range(), index, taken);
                if range.is_empty() {
                    continue;
                }
                taken = range.end;
                return Some((range, index));
            };
            let start = prefixes.next(text, at, &mut sought)?;
            let input = Input::new(text).range(start..).anchored(Anchored::Yes);
            if let Some(found) = self.automaton.find(input) {
                at = found.end();
                let index = found.pattern().as_usize();
                let range = self.stripped(text, found.range(), index, taken);
                if range.is_empty() {
                    continue;
                }
                taken = range.end;
                return Some((range, index));
            }
            at = start + 1;
        })
    }

    /// The reference's whitespace is Unicode `White_Space`, which is `char::is_whitespace`.
    #[inline(always)]
    fn stripped(
        &self,
        text: &str,
        mut found: Range<usize>,
        index: usize,
        taken: usize,
    ) -> Range<usize> {
        let Some(strips) = &self.strips else {
            return found;
        };
        let (lstrip, rstrip) = strips[index];
        if lstrip {
            let before: usize = text[..found.start]
                .chars()
                .rev()
                .take_while(|c| c.is_whitespace())
                .map(char::len_utf8)
                .sum();
            found.start = (found.start - before).max(taken);
        }
        if rstrip {
            let after: usize = text[found.end..]
                .chars()
                .take_while(|c| c.is_whitespace())
                .map(char::len_utf8)
                .sum();
            found.end += after;
        }
        found
    }

    pub(crate) fn ranges<'a>(&'a self, text: &'a str) -> impl Iterator<Item = Range<usize>> + 'a {
        self.matches(text).map(|(range, _)| range)
    }

    pub(crate) fn tokens<'a>(
        &'a self,
        text: &'a str,
    ) -> impl Iterator<Item = (Range<usize>, u32)> + 'a {
        self.matches(text)
            .map(|(range, index)| (range, self.ids[index]))
    }

    #[inline(always)]
    fn emit_split<'t>(
        &self,
        text: &'t str,
        matches: impl Iterator<Item = (Range<usize>, usize)>,
        mut f: impl FnMut(Segment<'t>),
    ) {
        let mut cursor = 0;
        for (range, index) in matches {
            if cursor < range.start {
                f(Segment::Text(&text[cursor..range.start]));
            }
            f(Segment::Added(self.ids[index]));
            cursor = range.end;
        }
        if cursor < text.len() {
            f(Segment::Text(&text[cursor..]));
        }
    }

    #[inline(never)]
    fn split_fast<'t>(&self, text: &'t str, f: impl FnMut(Segment<'t>)) {
        self.emit_split(text, self.matches(text), f);
    }
}

/// Dispatch between absent, automaton, and fast-path added tokens, decided once at load.
enum AddedSlot {
    None,
    Automaton(AddedTokens),
    Fast(AddedTokens),
}

impl AddedSlot {
    fn of(tokens: &[Added]) -> Result<Self, Declined> {
        Ok(match AddedTokens::build(tokens)? {
            None => Self::None,
            Some(added) if added.fast.is_some() => Self::Fast(added),
            Some(added) => Self::Automaton(added),
        })
    }

    fn automaton_of(tokens: &[Added]) -> Result<Self, Declined> {
        Ok(match AddedTokens::build_automaton_only(tokens)? {
            None => Self::None,
            Some(added) => Self::Automaton(added),
        })
    }

    #[inline(always)]
    fn split<'t>(&self, text: &'t str, mut f: impl FnMut(Segment<'t>)) {
        match self {
            Self::Automaton(added) => {
                added.emit_split(text, added.matches_automaton_from(text, 0), f);
            }
            Self::Fast(added) => added.split_fast(text, f),
            Self::None => f(Segment::Text(text)),
        }
    }

    #[inline(always)]
    fn split_from<'t>(&self, text: &'t str, from: usize, mut f: impl FnMut(Segment<'t>)) {
        match self {
            Self::Automaton(added) => {
                added.emit_split(text, added.matches_automaton_from(text, from), f);
            }
            Self::Fast(added) => {
                debug_assert!(
                    from == 0,
                    "split_from with non-zero offset is only called after merged handover on Automaton slots"
                );
                added.split_fast(text, f);
            }
            Self::None => f(Segment::Text(text)),
        }
    }
}

/// Maximum combined added-token count for the two-set fast-scan merge.
const MAX_MERGE_TOKENS: usize = 2_048;
/// Maximum byte length of any added token in a merged fast scan.
const MAX_MERGE_TOKEN_BYTES: usize = 96;
/// Maximum distinct framed opening bytes accepted by the framed-set verifier.
const MAX_MERGE_FRAMED_GROUPS: usize = 2;

/// Single-pass fast scanner over disjoint raw and normalized added tokens.
struct MergedFast {
    fast: FastAdded,
    ids: Box<[u32]>,
}

impl MergedFast {
    fn try_build(normalizer: Normalizer, raw: &[Added], normalized: &[Added]) -> Option<Self> {
        if normalizer != Normalizer::None || !are_disjoint_framed_sets(raw, normalized) {
            return None;
        }
        let mut combined = Vec::with_capacity(raw.len() + normalized.len());
        combined.extend_from_slice(raw);
        combined.extend_from_slice(normalized);
        let fast = FastAdded::of(&combined)?;
        let ids = combined.iter().map(|token| token.id).collect();
        Some(Self { fast, ids })
    }
}

#[inline(always)]
fn set_bit(set: &mut [u64; 4], byte: u8) {
    set[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
}

#[inline(always)]
fn bit(set: &[u64; 4], byte: u8) -> bool {
    (set[usize::from(byte >> 6)] >> (byte & 63)) & 1 != 0
}

fn has_boundary_overlap(left: &[u8], right: &[u8]) -> bool {
    let limit = left.len().min(right.len());
    (1..limit).any(|overlap| left[left.len() - overlap..] == right[..overlap])
}

fn has_any_substring(needles: &[&[u8]], haystacks: &[&[u8]]) -> bool {
    needles.iter().any(|&needle| {
        let finder = memchr::memmem::Finder::new(needle);
        haystacks.iter().any(|hay| finder.find(hay).is_some())
    })
}

/// Holds when no raw token can overlap a normalized token in any text (no equality, containment
/// or prefix-suffix overlap), so one leftmost-longest scan of the union splits as the raw scan
/// followed by the normalized scan of each raw gap does.
fn are_disjoint_framed_sets(raw: &[Added], normalized: &[Added]) -> bool {
    if raw.is_empty() || normalized.is_empty() || raw.len() + normalized.len() > MAX_MERGE_TOKENS {
        return false;
    }
    let mut first_counts = [0u16; 256];
    for token in raw.iter().chain(normalized.iter()) {
        let len = token.content.len();
        if token.lstrip
            || token.rstrip
            || !(fast_added::MIN_FAST_TOKEN_BYTES..=MAX_MERGE_TOKEN_BYTES).contains(&len)
        {
            return false;
        }
        first_counts[usize::from(token.content.as_bytes()[0])] += 1;
    }
    let mut opens = [0u8; MAX_MERGE_FRAMED_GROUPS];
    let mut open_len = 0usize;
    let mut open_mask = [0u64; 4];
    for (byte, &count) in first_counts.iter().enumerate() {
        if count >= 2 {
            if open_len == MAX_MERGE_FRAMED_GROUPS {
                return false;
            }
            opens[open_len] = byte as u8;
            open_len += 1;
            set_bit(&mut open_mask, byte as u8);
        }
    }
    if open_len == 0 {
        return false;
    }
    let mut close_mask = [0u64; 4];
    for &open in &opens[..open_len] {
        let mut closers = [0u8; 2];
        let mut closer_len = 0usize;
        for token in raw.iter().chain(normalized.iter()) {
            let bytes = token.content.as_bytes();
            if bytes[0] != open {
                continue;
            }
            let last = bytes[bytes.len() - 1];
            if !closers[..closer_len].contains(&last) {
                if closer_len == closers.len() {
                    return false;
                }
                closers[closer_len] = last;
                closer_len += 1;
                set_bit(&mut close_mask, last);
            }
        }
    }
    if (0..4).any(|word| open_mask[word] & close_mask[word] != 0) {
        return false;
    }
    let delim_mask = std::array::from_fn(|word| open_mask[word] | close_mask[word]);
    let mut raw_framed = Vec::new();
    let mut raw_res = Vec::new();
    let mut norm_framed = Vec::new();
    let mut norm_res = Vec::new();
    for (tokens, framed, residuals) in [
        (raw, &mut raw_framed, &mut raw_res),
        (normalized, &mut norm_framed, &mut norm_res),
    ] {
        for token in tokens {
            let bytes = token.content.as_bytes();
            if bit(&open_mask, bytes[0]) {
                if bytes[1..bytes.len() - 1]
                    .iter()
                    .any(|&b| bit(&delim_mask, b))
                {
                    return false;
                }
                framed.push(bytes);
            } else {
                if bytes.iter().any(|&b| bit(&delim_mask, b)) {
                    return false;
                }
                residuals.push(bytes);
            }
        }
    }
    if open_len + raw_res.len() + norm_res.len() > fast_added::MAX_FAST_FIRST_BYTES {
        return false;
    }
    let (small, large) = if raw_framed.len() <= norm_framed.len() {
        (&raw_framed, &norm_framed)
    } else {
        (&norm_framed, &raw_framed)
    };
    let seen: FxHashSet<&[u8]> = small.iter().copied().collect();
    if large.iter().any(|bytes| seen.contains(bytes)) {
        return false;
    }
    if has_any_substring(&raw_res, &norm_framed) || has_any_substring(&norm_res, &raw_framed) {
        return false;
    }
    for &left in &raw_res {
        for &right in &norm_res {
            if memchr::memmem::find(left, right).is_some()
                || memchr::memmem::find(right, left).is_some()
                || has_boundary_overlap(left, right)
                || has_boundary_overlap(right, left)
            {
                return false;
            }
        }
    }
    true
}

/// Control-span matcher wrapping [`AddedTokens`] with a non-ASCII first-byte fast path.
pub(crate) struct ControlMatcher {
    added: AddedTokens,
    fast: Option<Box<ControlFast>>,
}

struct ControlFast {
    first_bytes: NonAsciiFirstBytes,
    exact: ExactControls,
}

/// Flat hash table of added-token spellings and whether no longer token starts with it.
struct ExactControls {
    bytes: Box<[u8]>,
    spans: Box<[(u32, u32)]>,
    buckets: Box<[u32]>,
}

impl ExactControls {
    const EMPTY: u32 = u32::MAX;
    const NON_PREFIX_BIT: u32 = 1u32 << 31;

    fn build(tokens: &[Added]) -> Option<Self> {
        let mut sorted: Vec<&[u8]> = tokens.iter().map(|t| t.content.as_bytes()).collect();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.is_empty()
            || sorted.len() >= Self::EMPTY as usize
            || sorted.iter().any(|tok| tok.is_empty())
        {
            return None;
        }
        let total_bytes: usize = sorted.iter().map(|t| t.len()).sum();
        u32::try_from(total_bytes).ok()?;
        let cap = sorted.len().checked_mul(2)?.next_power_of_two().max(4);
        let mask = cap - 1;
        let mut bytes = Vec::with_capacity(total_bytes);
        let mut spans = Vec::with_capacity(sorted.len());
        let mut buckets = vec![Self::EMPTY; cap];
        for (i, &tok) in sorted.iter().enumerate() {
            let start = u32::try_from(bytes.len()).ok()?;
            let len = u32::try_from(tok.len()).ok()?;
            if len & Self::NON_PREFIX_BIT != 0 {
                return None;
            }
            let non_prefix = !sorted.get(i + 1).is_some_and(|next| next.starts_with(tok));
            let packed = len | if non_prefix { Self::NON_PREFIX_BIT } else { 0 };
            bytes.extend_from_slice(tok);
            spans.push((start, packed));
            let idx = u32::try_from(i).ok()?;
            let mut slot = FxBuildHasher.hash_one(tok) as usize & mask;
            while buckets[slot] != Self::EMPTY {
                slot = (slot + 1) & mask;
            }
            buckets[slot] = idx;
        }
        Some(Self {
            bytes: bytes.into_boxed_slice(),
            spans: spans.into_boxed_slice(),
            buckets: buckets.into_boxed_slice(),
        })
    }

    fn get(&self, key: &[u8]) -> Option<bool> {
        let mask = self.buckets.len() - 1;
        let mut slot = FxBuildHasher.hash_one(key) as usize & mask;
        loop {
            let entry = self.buckets[slot];
            if entry == Self::EMPTY {
                return None;
            }
            let (start, packed) = self.spans[entry as usize];
            let len = (packed & !Self::NON_PREFIX_BIT) as usize;
            let start = start as usize;
            if &self.bytes[start..start + len] == key {
                return Some(packed & Self::NON_PREFIX_BIT != 0);
            }
            slot = (slot + 1) & mask;
        }
    }
}

/// First-byte scan for 2–3 lead bytes with at least one non-ASCII lead, falling back to `Packed`.
struct NonAsciiFirstBytes {
    bytes: [u8; 3],
    seconds: [[bool; 256]; 3],
    non_ascii: [([u8; 5], u8); 3],
}

impl NonAsciiFirstBytes {
    const FALLBACK_MISSES: u8 = 8;

    fn of(tokens: &[Added]) -> Option<Self> {
        let firsts = Prefixes::distinct(tokens, 1);
        let raw_bytes: Vec<u8> = firsts
            .iter()
            .map(|first| first.first().copied())
            .collect::<Option<_>>()?;
        let [a, .., c] = raw_bytes[..] else {
            return None;
        };
        if raw_bytes.len() > 3 || raw_bytes.iter().all(u8::is_ascii) {
            return None;
        }
        let bytes = [a, raw_bytes[1], c];
        let mut non_ascii = [([0u8; 5], 0u8); 3];
        for (which, &lead) in bytes.iter().enumerate() {
            if lead.is_ascii() {
                continue;
            }
            let mut common: Option<&[u8]> = None;
            for token in tokens {
                let content = token.content.as_bytes();
                if content.first() != Some(&lead) {
                    continue;
                }
                common = Some(match common {
                    None => content,
                    Some(prev) => {
                        let n = prev.iter().zip(content).take_while(|(x, y)| x == y).count();
                        &prev[..n]
                    }
                });
            }
            let need = lead.leading_ones() as usize + 1;
            let cp = common.filter(|cp| cp.len() >= need)?;
            let len = need.min(5);
            non_ascii[which].0[..len].copy_from_slice(&cp[..len]);
            non_ascii[which].1 = len as u8;
        }
        let seconds = Prefixes::seconds_of(tokens, bytes);
        let inner = |token: &Added| {
            let content = token.content.as_bytes();
            (1..content.len())
                .filter(|&j| {
                    bytes
                        .iter()
                        .position(|byte| *byte == content[j])
                        .is_some_and(|which| {
                            let (pfx, plen) = non_ascii[which];
                            if plen > 0 {
                                content[j..].starts_with(&pfx[..usize::from(plen)])
                            } else {
                                content
                                    .get(j + 1)
                                    .is_some_and(|&s| seconds[which][usize::from(s)])
                            }
                        })
                })
                .count()
        };
        if tokens
            .iter()
            .any(|token| inner(token) > Prefixes::MAX_INNER)
        {
            return None;
        }
        Some(Self {
            bytes,
            seconds,
            non_ascii,
        })
    }

    fn next(
        &self,
        text: &str,
        mut from: usize,
        fallback: &packed::Searcher,
        misses: &mut u8,
    ) -> Option<usize> {
        let [a, b, c] = self.bytes;
        let bytes = text.as_bytes();
        loop {
            if *misses >= Self::FALLBACK_MISSES {
                #[cfg(test)]
                tests::FIRST_BYTES_FALLBACK_CALLS.with(|cnt| cnt.set(cnt.get() + 1));
                // Keep `find_in::<&str>` single-caller so LLVM still inlines it into
                // `Prefixes::next` on the encode path.
                return fallback
                    .find_in(bytes, Span::from(from..bytes.len()))
                    .map(|found| found.start());
            }
            let rest = bytes.get(from..)?;
            let found = if b == c {
                memchr::memchr2(a, b, rest)?
            } else {
                memchr::memchr3(a, b, c, rest)?
            };
            let mut at = from + found;
            loop {
                let which = match *bytes.get(at)? {
                    byte if byte == a => 0,
                    byte if byte == b => 1,
                    _ => 2,
                };
                let (pfx, plen) = self.non_ascii[which];
                if plen > 0 {
                    if bytes[at..].starts_with(&pfx[..usize::from(plen)]) {
                        return Some(at);
                    }
                    *misses = misses.saturating_add(1);
                    from = at + 1;
                    break;
                }
                match bytes.get(at + 1) {
                    Some(&second) if !self.seconds[which][usize::from(second)] => {
                        *misses = misses.saturating_add(1);
                        if *misses >= Self::FALLBACK_MISSES {
                            from = at + 1;
                            break;
                        }
                        if [a, b, c].contains(&second) {
                            at += 1;
                        } else {
                            from = at + 2;
                            break;
                        }
                    }
                    _ => return Some(at),
                }
            }
        }
    }
}

impl ControlMatcher {
    pub(crate) fn build(tokens: &[Added]) -> Result<Option<Self>, Declined> {
        let Some(added) = AddedTokens::build(tokens)? else {
            return Ok(None);
        };
        let fast = (added.strips.is_none()
            && matches!(
                added.prefixes,
                Some(Prefixes {
                    searcher: Search::Packed(_)
                })
            ))
        .then(|| {
            Some(Box::new(ControlFast {
                first_bytes: NonAsciiFirstBytes::of(tokens)?,
                exact: ExactControls::build(tokens)?,
            }))
        })
        .flatten();
        Ok(Some(Self { added, fast }))
    }

    pub(crate) fn added(&self) -> &AddedTokens {
        &self.added
    }

    #[cfg(test)]
    pub(crate) fn ranges_equal_fast_calls() -> usize {
        tests::RANGES_EQUAL_FAST_CALLS.with(Cell::get)
    }

    #[inline(always)]
    fn gap_has_match(
        &self,
        first_bytes: &NonAsciiFirstBytes,
        fallback: &packed::Searcher,
        text: &str,
        mut at: usize,
        limit: usize,
        misses: &mut u8,
    ) -> bool {
        while let Some(cand) = first_bytes.next(text, at, fallback, misses) {
            if cand >= limit {
                break;
            }
            let input = Input::new(text).range(cand..).anchored(Anchored::Yes);
            if self.added.automaton.find(input).is_some() {
                return true;
            }
            *misses = misses.saturating_add(1);
            at = cand + 1;
        }
        false
    }

    /// The answer of `self.added.ranges(text).eq(controls.iter().cloned())`, through the
    /// first-byte scan and the exact-spelling table where [`Self::build`] made them.
    pub(crate) fn ranges_equal(&self, text: &str, controls: &[Range<usize>]) -> bool {
        let (
            Some(fast),
            Some(Prefixes {
                searcher: Search::Packed(fallback),
            }),
        ) = (&self.fast, &self.added.prefixes)
        else {
            #[cfg(test)]
            tests::RANGES_EQUAL_FALLBACK_CALLS.with(|c| c.set(c.get() + 1));
            return self.added.ranges(text).eq(controls.iter().cloned());
        };
        #[cfg(test)]
        tests::RANGES_EQUAL_FAST_CALLS.with(|c| c.set(c.get() + 1));
        let mut prev_end = 0usize;
        let mut misses = 0u8;
        for span in controls {
            if span.start < prev_end
                || span.start >= span.end
                || span.end > text.len()
                || !text.is_char_boundary(span.start)
                || !text.is_char_boundary(span.end)
                || self.gap_has_match(
                    &fast.first_bytes,
                    fallback,
                    text,
                    prev_end,
                    span.start,
                    &mut misses,
                )
            {
                return false;
            }
            let Some(non_prefix) = fast.exact.get(&text.as_bytes()[span.start..span.end]) else {
                return false;
            };
            if !non_prefix {
                #[cfg(test)]
                tests::RANGES_EQUAL_PREFIX_NFA_CALLS.with(|c| c.set(c.get() + 1));
                let input = Input::new(text).range(span.start..).anchored(Anchored::Yes);
                let Some(found) = self.added.automaton.find(input) else {
                    return false;
                };
                if found.range() != *span {
                    return false;
                }
            }
            prev_end = span.end;
        }
        !self.gap_has_match(
            &fast.first_bytes,
            fallback,
            text,
            prev_end,
            text.len(),
            &mut misses,
        )
    }
}

#[derive(Clone, Copy)]
enum Segment<'t> {
    Text(&'t str),
    Added(u32),
}

const INLINE_UNITS: usize = 8;

struct Units<'t> {
    inline: [Segment<'t>; INLINE_UNITS],
    len: usize,
    spill: Vec<Segment<'t>>,
}

impl<'t> Units<'t> {
    fn new() -> Self {
        Self {
            inline: [Segment::Text(""); INLINE_UNITS],
            len: 0,
            spill: Vec::new(),
        }
    }

    fn push(&mut self, unit: Segment<'t>) {
        if !self.spill.is_empty() {
            self.spill.push(unit);
        } else if self.len < INLINE_UNITS {
            self.inline[self.len] = unit;
            self.len += 1;
        } else {
            self.spill.reserve(2 * INLINE_UNITS);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(unit);
        }
    }

    fn as_slice(&self) -> &[Segment<'t>] {
        if self.spill.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.spill
        }
    }
}

enum Gap<'t> {
    Text(Cow<'t, str>),
    Added(u32),
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Frame {
    before: Vec<u32>,
    after: Vec<u32>,
}

struct Template {
    frame: Frame,
    special_pieces: bool,
}

pub(crate) struct NativeEncoder {
    normalizer: Normalizer,
    nfc_quick: Option<NfcQuick>,
    end_anchored: bool,
    mapped_from: Option<usize>,
    image_opens: Option<Box<[bool; 256]>>,
    raw_added: AddedSlot,
    normalized_added: AddedSlot,
    merged_fast: Option<MergedFast>,
    stages: Vec<Stage>,
    space_inside: bool,
    byte_split: bool,
    chain: Option<chain::Scanner>,
    frame: Frame,
    alphabet: [char; 256],
    seed: ShortPieceTable,
    learned: OnceLock<LearnedPieces>,
    /// Whether the seed holds every vocabulary entry of up to `SHORT_PIECE_MAX_BYTES` raw bytes: a
    /// short piece it misses is then no entry.
    seed_covers_short_entries: bool,
    misses_wait: bool,
    long_entries: Option<LongEntryFilter>,
    merges: Option<MergeTable>,
    chars: Option<Box<CharSymbols>>,
    /// The encoder owns the caches so they go when it does; a thread never has to notice that an
    /// encoder it encoded with is gone.
    piece_cache: ThreadLocal<RefCell<PieceCache>>,
    /// Kept apart from the piece cache, so a thread that only cuts gets no piece cache and is not
    /// counted among the threads that encode.
    cut_spans: ThreadLocal<RefCell<CutSpans>>,
    threads: AtomicUsize,
    callers: AtomicUsize,
    load_read: OnceLock<(ThreadId, Instant)>,
    processors: usize,
    inside: AtomicUsize,
}

impl std::fmt::Debug for NativeEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeEncoder")
            .field("normalizer", &self.normalizer)
            .field("nfc_quick", &self.nfc_quick.is_some())
            .field("stages", &self.stages.len())
            .field("seeded_pieces", &self.seed.len())
            .field("native_merge", &self.merges.is_some())
            .field("sentencepiece", &self.chars.is_some())
            .field("chain", &self.chain.is_some())
            .field("frame", &self.frame)
            .finish()
    }
}

fn serialized<T: Serialize>(what: &str, component: T) -> Result<Value, Declined> {
    serde_json::to_value(component)
        .map_err(|e| Declined::from(format!("the {what} does not serialize: {e}")))
}

fn type_of<'v>(what: &str, component: &'v Value) -> Result<&'v str, Declined> {
    component
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| Declined::from(format!("a {what} without a type")))
}

impl NativeEncoder {
    pub(crate) fn from_tokenizer<M: Model + ModelView>(
        tokenizer: &TokenizerOf<M>,
    ) -> Result<Self, Declined> {
        if tokenizer.get_truncation().is_some() {
            return Err(Declined::from("truncation is configured"));
        }
        if tokenizer.get_padding().is_some() {
            return Err(Declined::from("padding is configured"));
        }
        let ModelWrapper::BPE(bpe) = tokenizer.get_model().wrapper() else {
            return Err(Declined::from("the model is not BPE"));
        };
        let pre_tokenizer = serialized("pre-tokenizer", tokenizer.get_pre_tokenizer())?;
        // A byte-level vocabulary whose file sets `byte_fallback` keeps the byte-level path,
        // wherever its `ByteLevel` sits.
        if bpe.byte_fallback && !Self::has_byte_level(&pre_tokenizer) {
            return Self::sentencepiece_from(tokenizer, &pre_tokenizer);
        }
        let normalizer =
            Self::normalizer_from(&serialized("normalizer", tokenizer.get_normalizer())?)?;
        let (stages, mapped_from) = Self::stages_from(&pre_tokenizer)?;
        let frame = Self::frame_from(&serialized(
            "post-processor",
            tokenizer.get_post_processor(),
        )?)?;
        let (raw, normalized) = Self::added_tokens_of(tokenizer, normalizer)?;
        let merges = match MergeTable::from_model(
            tokenizer.get_model(),
            ByteTokens::Alphabet,
            tokenizer.get_model().read(),
        ) {
            Ok(table) => {
                tracing::debug!(
                    merges = table.merges(),
                    bytes = table.bytes(),
                    preformed_characters = table.preformed_characters(),
                    missing_bytes = table.missing_bytes(),
                    "the native encode path merges its piece-cache misses itself"
                );
                Some(table)
            }
            Err(declined) => {
                tracing::info!(
                    %declined,
                    "the native encode path hands its piece-cache misses to the model's own merge"
                );
                None
            }
        };
        let chain = match mapped_from {
            None => chain::Scanner::recognize(&stages),
            Some(_) => None,
        };
        let alphabet = bytes_char();
        let merged_fast = MergedFast::try_build(normalizer, &raw, &normalized);
        let (raw_added, normalized_added) = if merged_fast.is_some() {
            (
                AddedSlot::automaton_of(&raw)?,
                AddedSlot::automaton_of(&normalized)?,
            )
        } else {
            (AddedSlot::of(&raw)?, AddedSlot::of(&normalized)?)
        };
        Ok(Self {
            end_anchored: stages.iter().any(|stage| stage.pattern.end_anchored()),
            mapped_from,
            image_opens: Self::image_opening_bytes(&stages, mapped_from, &alphabet),
            nfc_quick: (normalizer == Normalizer::Nfc).then(NfcQuick::read),
            normalizer,
            raw_added,
            normalized_added,
            merged_fast,
            byte_split: stages.iter().any(|stage| stage.pattern.has_byte_split()),
            space_inside: stages
                .iter()
                .any(|stage| stage.pattern.reads_space_inside()),
            stages,
            chain,
            frame,
            alphabet,
            seed: ShortPieceTable::for_entries(0),
            learned: OnceLock::new(),
            seed_covers_short_entries: false,
            misses_wait: false,
            long_entries: None,
            merges,
            chars: None,
            piece_cache: ThreadLocal::new(),
            cut_spans: ThreadLocal::new(),
            threads: AtomicUsize::new(0),
            callers: AtomicUsize::new(0),
            load_read: OnceLock::new(),
            processors: processors(),
            inside: AtomicUsize::new(0),
        })
    }

    fn sentencepiece_from<M: Model + ModelView>(
        tokenizer: &TokenizerOf<M>,
        pre_tokenizer: &Value,
    ) -> Result<Self, Declined> {
        let normalizer = serialized("normalizer", tokenizer.get_normalizer())?;
        let (marker, replaces) = Self::marker_from(&normalizer, pre_tokenizer)?;
        let frame = Self::frame_from(&serialized(
            "post-processor",
            tokenizer.get_post_processor(),
        )?)?;
        let (raw, normalized) = Self::added_tokens_of(tokenizer, Normalizer::None)?;
        if marker == Marker::Every && !normalized.is_empty() {
            return Err(Declined::from(
                "a byte-fallback vocabulary with an added token matched after the Prepend \
                 normalizer",
            ));
        }
        // A token whose strip takes whitespace would take a raw space, which the reference,
        // matching the normalized piece, sees as the word marker and leaves to the text.
        if replaces
            && normalized.iter().any(|token| {
                token.content.contains([' ', WORD_MARKER]) || token.lstrip || token.rstrip
            })
        {
            return Err(Declined::from(
                "a byte-fallback vocabulary with an added token matched after the Replace \
                 normalizer that holds a space or the word marker, or takes the whitespace \
                 beside it",
            ));
        }
        let chars =
            CharSymbols::from_model(tokenizer.get_model(), marker, tokenizer.get_model().read())?;
        tracing::debug!(
            merges = chars.merges(),
            bytes = chars.bytes(),
            bytes_without_a_token = chars.bytes_without_a_token(),
            ?marker,
            "the native encode path takes the byte-fallback vocabulary from character symbols"
        );
        Ok(Self {
            end_anchored: false,
            mapped_from: None,
            image_opens: None,
            normalizer: Normalizer::None,
            nfc_quick: None,
            raw_added: AddedSlot::of(&raw)?,
            normalized_added: AddedSlot::of(&normalized)?,
            merged_fast: None,
            stages: Vec::new(),
            space_inside: false,
            byte_split: false,
            chain: None,
            frame,
            alphabet: bytes_char(),
            seed: ShortPieceTable::for_entries(0),
            learned: OnceLock::new(),
            seed_covers_short_entries: false,
            misses_wait: false,
            long_entries: None,
            merges: None,
            chars: Some(Box::new(chars)),
            piece_cache: ThreadLocal::new(),
            cut_spans: ThreadLocal::new(),
            threads: AtomicUsize::new(0),
            callers: AtomicUsize::new(0),
            load_read: OnceLock::new(),
            processors: processors(),
            inside: AtomicUsize::new(0),
        })
    }

    fn has_byte_level(pre_tokenizer: &Value) -> bool {
        let is_byte_level =
            |item: &Value| item.get("type").and_then(Value::as_str) == Some("ByteLevel");
        match pre_tokenizer.get("pretokenizers").and_then(Value::as_array) {
            Some(items) => items.iter().any(is_byte_level),
            None => is_byte_level(pre_tokenizer),
        }
    }

    fn marker_from(normalizer: &Value, pre_tokenizer: &Value) -> Result<(Marker, bool), Declined> {
        let replace = serde_json::json!(
            {"type": "Replace", "pattern": {"String": " "}, "content": WORD_MARKER.to_string()}
        );
        let prepend = serde_json::json!({"type": "Prepend", "prepend": WORD_MARKER.to_string()});
        let steps = match normalizer.get("type").and_then(Value::as_str) {
            Some("Sequence") => normalizer
                .get("normalizers")
                .and_then(Value::as_array)
                .map(Vec::as_slice),
            _ => None,
        };
        let prepends =
            matches!(steps, Some([first, second]) if *first == prepend && *second == replace);
        let replaces =
            prepends || *normalizer == replace || matches!(steps, Some([step]) if *step == replace);
        if !(normalizer.is_null() || replaces) {
            return Err(Declined::from(
                "a byte-fallback vocabulary with a normalizer other than Replace(space, marker), \
                 alone or after Prepend(marker), or none",
            ));
        }
        if pre_tokenizer.is_null() {
            return if prepends {
                Ok((Marker::Every, true))
            } else if replaces {
                Ok((Marker::Never, true))
            } else {
                Err(Declined::from(
                    "a byte-fallback vocabulary with neither a Replace normalizer nor a Metaspace \
                     pre-tokenizer",
                ))
            };
        }
        let field = |name: &str| pre_tokenizer.get(name);
        match type_of("pre-tokenizer", pre_tokenizer)? {
            "Split"
                if replaces
                    && !prepends
                    && field("pattern") == Some(&serde_json::json!({"String": " "}))
                    && field("behavior").and_then(Value::as_str) == Some("MergedWithPrevious")
                    && field("invert").and_then(Value::as_bool) == Some(false) =>
            {
                Ok((Marker::Never, true))
            }
            "Metaspace"
                if !replaces
                    && field("replacement").and_then(Value::as_str) == Some("\u{2581}")
                    && field("split").and_then(Value::as_bool) == Some(false) =>
            {
                match field("prepend_scheme").and_then(Value::as_str) {
                    Some("never") => Ok((Marker::Never, false)),
                    Some("first") => Ok((Marker::First, false)),
                    Some("always") => Ok((Marker::Always, false)),
                    other => Err(Declined::from(format!(
                        "a Metaspace pre-tokenizer with the prepend scheme {other:?}"
                    ))),
                }
            }
            other if prepends => Err(Declined::from(format!(
                "a byte-fallback vocabulary with the pre-tokenizer {other} under the Prepend \
                 normalizer (the path takes that normalizer with none)"
            ))),
            other => Err(Declined::from(format!(
                "a byte-fallback vocabulary with the pre-tokenizer {other} (only none or a Split \
                 on the space after the Replace normalizer, or Metaspace without split)"
            ))),
        }
    }

    fn normalizer_from(normalizer: &Value) -> Result<Normalizer, Declined> {
        if normalizer.is_null() {
            return Ok(Normalizer::None);
        }
        match type_of("normalizer", normalizer)? {
            "NFC" => Ok(Normalizer::Nfc),
            "NFKC" => Ok(Normalizer::Nfkc),
            "Sequence" => {
                let steps = normalizer
                    .get("normalizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| Declined::from("a normalizer sequence without a list"))?;
                if steps.is_empty() {
                    Ok(Normalizer::None)
                } else {
                    Err(Declined::from(
                        "a normalizer sequence with steps (only NFC or NFKC alone, or none)",
                    ))
                }
            }
            other => Err(Declined::from(format!(
                "normalizer {other} (only NFC, NFKC or none)"
            ))),
        }
    }

    /// Any template after one with pieces declines: `Sequence::process_encodings` hands its pieces
    /// on unmerged, so two take the pair form and more hit a `todo!()` in the library.
    fn frame_from(post_processor: &Value) -> Result<Frame, Declined> {
        if post_processor.is_null() {
            return Ok(Frame::default());
        }
        match type_of("post-processor", post_processor)? {
            "ByteLevel" => Ok(Frame::default()),
            "TemplateProcessing" => {
                Self::template_frame(post_processor).map(|template| template.frame)
            }
            "Sequence" => {
                let items = post_processor
                    .get("processors")
                    .and_then(Value::as_array)
                    .ok_or_else(|| Declined::from("a post-processor sequence without a list"))?;
                let mut frame = Frame::default();
                let mut special_pieces = false;
                for item in items {
                    match type_of("post-processor", item)? {
                        "ByteLevel" => {}
                        "TemplateProcessing" if special_pieces => {
                            return Err(Declined::from(
                                "a post-processor sequence with a template after one with \
                                 special-token pieces",
                            ));
                        }
                        "TemplateProcessing" => {
                            let template = Self::template_frame(item)?;
                            frame = template.frame;
                            special_pieces = template.special_pieces;
                        }
                        "Sequence" => {
                            return Err(Declined::from(
                                "a post-processor sequence inside a sequence",
                            ));
                        }
                        other => {
                            return Err(Declined::from(format!(
                                "post-processor {other} in a sequence (only ByteLevel or \
                                 TemplateProcessing)"
                            )));
                        }
                    }
                }
                Ok(frame)
            }
            other => Err(Declined::from(format!(
                "post-processor {other} (only ByteLevel, TemplateProcessing or none)"
            ))),
        }
    }

    fn template_frame(post_processor: &Value) -> Result<Template, Declined> {
        let single = post_processor
            .get("single")
            .and_then(Value::as_array)
            .ok_or_else(|| Declined::from("a TemplateProcessing without a single template"))?;
        let tokens = post_processor.get("special_tokens");
        let mut frame = Frame::default();
        let mut special_pieces = false;
        let mut sequences = 0;
        for piece in single {
            if let Some(sequence) = piece.get("Sequence") {
                if sequence.get("id").and_then(Value::as_str) != Some("A") {
                    return Err(Declined::from(
                        "a TemplateProcessing single template with a $B sequence",
                    ));
                }
                sequences += 1;
                continue;
            }
            let name = piece
                .get("SpecialToken")
                .and_then(|token| token.get("id"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Declined::from(
                        "a TemplateProcessing piece neither a sequence nor a special token",
                    )
                })?;
            special_pieces = true;
            let ids = tokens
                .and_then(|tokens| tokens.get(name))
                .and_then(|token| token.get("ids"))
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    Declined::from(format!(
                        "a TemplateProcessing special token {name:?} missing from its map"
                    ))
                })?;
            let side = if sequences == 0 {
                &mut frame.before
            } else {
                &mut frame.after
            };
            for id in ids {
                side.push(
                    id.as_u64()
                        .and_then(|id| u32::try_from(id).ok())
                        .ok_or_else(|| {
                            Declined::from(format!(
                                "a TemplateProcessing special token {name:?} with an id that is not a u32"
                            ))
                        })?,
                );
            }
        }
        if sequences != 1 {
            return Err(Declined::from(
                "a TemplateProcessing single template without one $A sequence",
            ));
        }
        Ok(Template {
            frame,
            special_pieces,
        })
    }

    fn added_tokens_of<M: Model>(
        tokenizer: &TokenizerOf<M>,
        normalizer: Normalizer,
    ) -> Result<(AddedTokenList, AddedTokenList), Declined> {
        let added = tokenizer.get_added_vocabulary();
        if added.get_encode_special_tokens() {
            return Err(Declined::from("encode_special_tokens is set"));
        }
        let mut raw = Vec::new();
        let mut normalized = Vec::new();
        for (&id, token) in added.get_added_tokens_decoder() {
            if token.single_word || token.content.is_empty() {
                return Err(Declined::from(format!(
                    "added token {:?} with single_word, or without content",
                    token.content
                )));
            }
            let added = |content: String| Added {
                content,
                id,
                lstrip: token.lstrip,
                rstrip: token.rstrip,
            };
            if token.normalized {
                normalized.push(added(match normalizer {
                    Normalizer::None => token.content.clone(),
                    form => normalize(&token.content, form, None).into_owned(),
                }));
            } else {
                raw.push(added(token.content.clone()));
            }
        }
        raw.sort();
        normalized.sort();
        Ok((raw, normalized))
    }

    /// Only a dense vocabulary walks: with two spellings of an id, an alias could take the
    /// product's id instead of the merge of its own bytes. Under `ignore_merges` each entry takes
    /// its own id, so the byte-level path does not walk.
    pub(crate) fn walks_merges(&self, read: Option<&ReadBpe>) -> bool {
        let Some(read) = read.filter(|read| read.dense) else {
            return false;
        };
        let merges = read.pairs.get();
        let Some(merges) = merges.as_deref() else {
            return false;
        };
        match (self.chars.as_deref(), self.merges.as_ref()) {
            (Some(_), _) => merges.len() >= WHOLE_SAMPLE,
            (None, Some(table)) => !table.ignore_merges && table.merges_build_up(merges),
            (None, None) => false,
        }
    }

    /// Call only once the model's word cache is bounded, or a seed read through the model's merges
    /// fills that cache on every pool thread, which the crate never clears.
    pub(crate) fn seed_vocabulary(
        &mut self,
        model: &ModelWrapper,
        listing: Option<&Listing>,
        walk: Option<Box<[[u32; 3]]>>,
    ) {
        let (alphabet, merges, chars) =
            (&self.alphabet, self.merges.as_ref(), self.chars.as_deref());
        let table = chars.map_or(merges, |chars| Some(chars.table()));
        let whole = table.zip(walk).map(|(table, walk)| {
            debug_assert!(!table.ignore_merges);
            debug_assert_eq!(walk.len(), table.merges());
            let started = Instant::now();
            let tokens =
                listing.map_or_else(|| model.get_vocab_size(), |listing| listing.len() as usize);
            (Self::proven_entries(table, chars, &walk, tokens), started)
        });
        (self.seed, self.seed_covers_short_entries, self.long_entries) = match (table, &whole) {
            (Some(table), Some((whole, started))) => match chars {
                Some(_) => Self::vocabulary_seed_proven::<true>(
                    model, listing, alphabet, table, chars, whole, *started,
                ),
                None => Self::vocabulary_seed_proven::<false>(
                    model, listing, alphabet, table, None, whole, *started,
                ),
            },
            _ => Self::vocabulary_seed(model, listing, alphabet, merges, chars),
        };
        self.misses_wait =
            Self::merges_every_short_piece(self.merges.as_ref(), self.seed_covers_short_entries);
    }

    fn proven_entries(
        table: &MergeTable,
        chars: Option<&CharSymbols>,
        walk: &[[u32; 3]],
        tokens: usize,
    ) -> WholeTokens {
        match chars {
            Some(chars) => table.tokens_merged_whole(walk, tokens, chars.char_tokens()),
            None => table.tokens_merged_whole(walk, tokens, table.byte_tokens()),
        }
    }

    pub(crate) fn sentencepiece_pairs_by_rank(&self) -> Option<Vec<[u32; 2]>> {
        self.chars.as_deref().map(CharSymbols::pairs_by_rank)
    }

    pub(crate) fn is_sentencepiece(&self) -> bool {
        self.chars.is_some()
    }

    fn merges_every_short_piece(
        merges: Option<&MergeTable>,
        seed_covers_short_entries: bool,
    ) -> bool {
        merges.is_some_and(|table| {
            table.missing_bytes() == 0 && (!table.ignore_merges || seed_covers_short_entries)
        })
    }

    fn vocabulary_seed(
        model: &ModelWrapper,
        listing: Option<&Listing>,
        alphabet: &[char; 256],
        merges: Option<&MergeTable>,
        chars: Option<&CharSymbols>,
    ) -> (ShortPieceTable, bool, Option<LongEntryFilter>) {
        let ModelWrapper::BPE(bpe) = model else {
            return (ShortPieceTable::for_entries(0), false, None);
        };
        if bpe.dropout.is_some_and(|dropout| dropout > 0.0) {
            return (ShortPieceTable::for_entries(0), false, None);
        }
        let started = Instant::now();
        let mut byte_of = vec![None; alphabet.iter().map(|&c| c as usize).max().unwrap_or(0) + 1];
        for (byte, &c) in alphabet.iter().enumerate() {
            byte_of[c as usize] = Some(byte as u8);
        }
        let ids_of = |id: u32, entry: &str, piece: &[u8], scratch: &mut SeedScratch| {
            if bpe.ignore_merges {
                return Some(SeededIds::of(&[id]));
            }
            scratch.ids.clear();
            match (chars, merges) {
                (Some(chars), _) => chars.merge(entry, &mut scratch.symbols, &mut scratch.ids),
                (None, Some(table)) => {
                    if table.lacks_a_token_for(piece) {
                        return None;
                    }
                    table.merge(piece, &mut scratch.ids);
                }
                (None, None) => {
                    let tokens = model.tokenize(entry).ok()?;
                    // One id past the limit tells that the entry is over it.
                    let ids = tokens.iter().take(SHORT_PIECE_MAX_BYTES + 1);
                    scratch.ids.extend(ids.map(|token| token.id));
                }
            }
            (scratch.ids.len() <= SHORT_PIECE_MAX_BYTES).then(|| SeededIds::of(&scratch.ids))
        };
        let read = |id: u32, scratch: &mut SeedScratch| -> Option<Option<Seeded>> {
            let owned;
            let entry: &str = match listing {
                Some(listing) => listing.get(id)?,
                None => {
                    owned = bpe.id_to_token(id)?;
                    &owned
                }
            };
            let seeded = (|| {
                if chars.is_some() {
                    let key = CharSymbols::entry_key(entry)?;
                    return Some(Seeded::Short(key, ids_of(id, entry, &[], scratch)?));
                }
                let mut piece = [0u8; SHORT_PIECE_MAX_BYTES];
                let mut len = 0;
                let mut long = Vec::new();
                for c in entry.chars() {
                    let byte = byte_of.get(c as usize).copied().flatten()?;
                    if len < SHORT_PIECE_MAX_BYTES {
                        piece[len] = byte;
                        len += 1;
                    } else {
                        if long.is_empty() {
                            long.extend_from_slice(&piece);
                        }
                        long.push(byte);
                    }
                }
                if !long.is_empty() {
                    return Some(Seeded::Long(long.into_boxed_slice()));
                }
                let key = ShortPieceKey::of(&piece[..len])?;
                let ids = ids_of(id, entry, &piece[..len], scratch)?;
                Some(if merges.is_none() && ids.inline().is_none() {
                    Seeded::Asked(key, scratch.ids.as_slice().into())
                } else {
                    Seeded::Short(key, ids)
                })
            })();
            Some(seeded)
        };
        let vocab_size =
            listing.map_or_else(|| bpe.get_vocab_size(), |listing| listing.len() as usize);
        let mut table = match listing {
            Some(listing) => ShortPieceTable::for_entries(if chars.is_some() {
                let extra = WORD_MARKER.len_utf8() - 1;
                listing.count(SHORT_PIECE_MAX_BYTES, |entry| {
                    !entry.contains(' ')
                        && entry.len() - extra * entry.matches(WORD_MARKER).count()
                            <= SHORT_PIECE_MAX_BYTES
                })
            } else {
                listing.count(SHORT_PIECE_MAX_BYTES, |entry| {
                    entry.chars().nth(SHORT_PIECE_MAX_BYTES).is_none()
                })
            }),
            None => ShortPieceTable::with_slots(MIN_SLOTS, ShortPieceTable::slots_for(vocab_size)),
        };
        let mut slots: Vec<Option<Option<Seeded>>> =
            Vec::with_capacity(SEED_WINDOW.min(vocab_size));
        let mut entries = 0usize;
        let mut took_every_short = true;
        let mut long_entries: Vec<Box<[u8]>> = Vec::new();
        let mut again = SeedScratch::default();
        let mut keep = |first: u32, slots: &mut Vec<Option<Option<Seeded>>>| {
            for (id, slot) in (first..).zip(slots.drain(..)) {
                let Some(seeded) = slot else { continue };
                entries += 1;
                match seeded {
                    Some(Seeded::Short(key, ids)) => {
                        if let Some(ids) = ids.inline() {
                            took_every_short &= table.insert(key, ids, vocab_size);
                        } else if let Some(Some(Seeded::Short(..))) = read(id, &mut again) {
                            took_every_short &= table.insert(key, &again.ids, vocab_size);
                        }
                    }
                    Some(Seeded::Asked(key, ids)) => {
                        took_every_short &= table.insert(key, &ids, vocab_size);
                    }
                    Some(Seeded::Long(bytes)) => long_entries.push(bytes),
                    None => {}
                }
            }
        };
        let windows = || {
            (0..vocab_size)
                .step_by(SEED_WINDOW)
                .map(|start| start as u32..(start + SEED_WINDOW).min(vocab_size) as u32)
        };
        let read_window = |window: Range<u32>, slots: &mut Vec<Option<Option<Seeded>>>| {
            let job = (SEED_WINDOW / rayon::current_num_threads().max(1)).clamp(256, 2048);
            window
                .into_par_iter()
                .with_min_len(job)
                .map_init(SeedScratch::default, |scratch, id| read(id, scratch))
                .collect_into_vec(slots);
        };
        // A caller already in a rayon pool reads on that pool, which never builds the global one.
        let threads = if rayon::current_thread_index().is_some() {
            for window in windows() {
                let first = window.start;
                read_window(window, &mut slots);
                keep(first, &mut slots);
            }
            rayon::current_num_threads()
        } else {
            let pooled = rayon::ThreadPoolBuilder::new()
                .num_threads(SEED_THREADS)
                .thread_name(|index| format!("vocab-seed-{index}"))
                .build_scoped(
                    |thread| thread.run(),
                    |pool| {
                        for window in windows() {
                            let first = window.start;
                            pool.install(|| read_window(window, &mut slots));
                            keep(first, &mut slots);
                        }
                    },
                );
            match pooled {
                Ok(()) => SEED_THREADS,
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "could not build the vocabulary seed's pool; reading on the calling thread"
                    );
                    let mut scratch = SeedScratch::default();
                    for window in windows() {
                        let first = window.start;
                        slots.extend(window.map(|id| read(id, &mut scratch)));
                        keep(first, &mut slots);
                    }
                    1
                }
            }
        };
        let covers = entries == vocab_size;
        let long = long_entries.len();
        let held = table.len();
        let table = table.fitted();
        let covers_short = covers && took_every_short && table.len() == held;
        let mut filter = LongEntryFilter::for_entries(long);
        for bytes in &long_entries {
            filter.insert(bytes);
        }
        let filter = (covers && chars.is_none()).then_some(filter);
        tracing::debug!(
            entries = table.len(),
            slots = table.slots(),
            long_entries = long,
            long_entry_bytes = filter.as_ref().map_or(0, LongEntryFilter::bytes),
            covers_short_entries = covers_short,
            threads,
            ms = started.elapsed().as_millis() as u64,
            "the native encoder's vocabulary pieces"
        );
        (table, covers_short, filter)
    }

    /// Two plain functions, not one body: a fix to one belongs in the other.
    fn vocabulary_seed_proven<const SENTENCEPIECE: bool>(
        model: &ModelWrapper,
        listing: Option<&Listing>,
        alphabet: &[char; 256],
        merges: &MergeTable,
        chars: Option<&CharSymbols>,
        whole: &WholeTokens,
        started: Instant,
    ) -> (ShortPieceTable, bool, Option<LongEntryFilter>) {
        debug_assert_eq!(SENTENCEPIECE, chars.is_some());
        let chars = if SENTENCEPIECE { chars } else { None };
        let ModelWrapper::BPE(bpe) = model else {
            return (ShortPieceTable::for_entries(0), false, None);
        };
        if bpe.dropout.is_some_and(|dropout| dropout > 0.0) {
            return (ShortPieceTable::for_entries(0), false, None);
        }
        let mut byte_of = vec![None; alphabet.iter().map(|&c| c as usize).max().unwrap_or(0) + 1];
        for (byte, &c) in alphabet.iter().enumerate() {
            byte_of[c as usize] = Some(byte as u8);
        }
        let vocab_size =
            listing.map_or_else(|| bpe.get_vocab_size(), |listing| listing.len() as usize);
        let ids_of = |id: u32, entry: &str, piece: &[u8], scratch: &mut SeedScratch| {
            let merge_entry = |scratch: &mut SeedScratch| {
                if let (true, Some(chars)) = (SENTENCEPIECE, chars) {
                    chars.merge(entry, &mut scratch.symbols, &mut scratch.ids);
                } else {
                    merges.merge(piece, &mut scratch.ids);
                }
            };
            if !SENTENCEPIECE && merges.lacks_a_token_for(piece) {
                return None;
            }
            scratch.ids.clear();
            if whole.holds(id) {
                if cfg!(debug_assertions) {
                    merge_entry(scratch);
                    debug_assert_eq!(
                        scratch.ids,
                        [id],
                        "entry {id} proven but not the merge of its symbols"
                    );
                }
                return Some(SeededIds::of(&[id]));
            }
            merge_entry(scratch);
            (scratch.ids.len() <= SHORT_PIECE_MAX_BYTES).then(|| SeededIds::of(&scratch.ids))
        };
        let read = |id: u32, scratch: &mut SeedScratch| -> Option<Option<Seeded>> {
            let owned;
            let entry: &str = match listing {
                Some(listing) => listing.get(id)?,
                None => {
                    owned = bpe.id_to_token(id)?;
                    &owned
                }
            };
            let seeded = (|| {
                if chars.is_some() {
                    let key = CharSymbols::entry_key(entry)?;
                    return Some(Seeded::Short(key, ids_of(id, entry, &[], scratch)?));
                }
                let mut piece = [0u8; SHORT_PIECE_MAX_BYTES];
                let mut len = 0;
                let mut long = Vec::new();
                for c in entry.chars() {
                    let byte = byte_of.get(c as usize).copied().flatten()?;
                    if len < SHORT_PIECE_MAX_BYTES {
                        piece[len] = byte;
                        len += 1;
                    } else {
                        if long.is_empty() {
                            long.extend_from_slice(&piece);
                        }
                        long.push(byte);
                    }
                }
                if !long.is_empty() {
                    return Some(Seeded::Long(long.into_boxed_slice()));
                }
                let key = ShortPieceKey::of(&piece[..len])?;
                let ids = ids_of(id, entry, &piece[..len], scratch)?;
                Some(Seeded::Short(key, ids))
            })();
            Some(seeded)
        };
        let mut table = match listing {
            Some(listing) => ShortPieceTable::for_entries(if chars.is_some() {
                let extra = WORD_MARKER.len_utf8() - 1;
                listing.count(SHORT_PIECE_MAX_BYTES, |entry| {
                    !entry.contains(' ')
                        && entry.len() - extra * entry.matches(WORD_MARKER).count()
                            <= SHORT_PIECE_MAX_BYTES
                })
            } else {
                listing.count(SHORT_PIECE_MAX_BYTES, |entry| {
                    entry.chars().nth(SHORT_PIECE_MAX_BYTES).is_none()
                })
            }),

            None => ShortPieceTable::with_slots(MIN_SLOTS, ShortPieceTable::slots_for(vocab_size)),
        };
        let mut slots: Vec<Option<Option<Seeded>>> =
            Vec::with_capacity(SEED_WINDOW.min(vocab_size));
        let mut entries = 0usize;
        let mut took_every_short = true;
        let mut long_entries: Vec<Box<[u8]>> = Vec::new();
        let mut again = SeedScratch::default();
        let mut keep = |first: u32, slots: &mut Vec<Option<Option<Seeded>>>| {
            for (id, slot) in (first..).zip(slots.drain(..)) {
                let Some(seeded) = slot else { continue };
                entries += 1;
                match seeded {
                    Some(Seeded::Short(key, ids)) => {
                        if let Some(ids) = ids.inline() {
                            took_every_short &= table.insert(key, ids, vocab_size);
                        } else if let Some(Some(Seeded::Short(..))) = read(id, &mut again) {
                            took_every_short &= table.insert(key, &again.ids, vocab_size);
                        }
                    }
                    Some(Seeded::Long(bytes)) => long_entries.push(bytes),
                    // `Asked` is unreachable: this seed asks no model.
                    Some(Seeded::Asked(..)) | None => {}
                }
            }
        };
        let windows = || {
            (0..vocab_size)
                .step_by(SEED_WINDOW)
                .map(|start| start as u32..(start + SEED_WINDOW).min(vocab_size) as u32)
        };
        let read_window = |window: Range<u32>, slots: &mut Vec<Option<Option<Seeded>>>| {
            let job = (SEED_WINDOW / rayon::current_num_threads().max(1)).clamp(256, 2048);
            window
                .into_par_iter()
                .with_min_len(job)
                .map_init(SeedScratch::default, |scratch, id| read(id, scratch))
                .collect_into_vec(slots);
        };
        let threads = if rayon::current_thread_index().is_some() {
            for window in windows() {
                let first = window.start;
                read_window(window, &mut slots);
                keep(first, &mut slots);
            }
            rayon::current_num_threads()
        } else {
            let pooled = rayon::ThreadPoolBuilder::new()
                .num_threads(SEED_THREADS)
                .thread_name(|index| format!("vocab-seed-{index}"))
                .build_scoped(
                    |thread| thread.run(),
                    |pool| {
                        for window in windows() {
                            let first = window.start;
                            pool.install(|| read_window(window, &mut slots));
                            keep(first, &mut slots);
                        }
                    },
                );
            match pooled {
                Ok(()) => SEED_THREADS,
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "could not build the vocabulary seed's pool; reading on the calling thread"
                    );
                    let mut scratch = SeedScratch::default();
                    for window in windows() {
                        let first = window.start;
                        slots.extend(window.map(|id| read(id, &mut scratch)));
                        keep(first, &mut slots);
                    }
                    1
                }
            }
        };
        let covers = entries == vocab_size;
        let long = long_entries.len();
        let held = table.len();
        let table = table.fitted();
        let covers_short = covers && took_every_short && table.len() == held;
        let mut filter = LongEntryFilter::for_entries(long);
        for bytes in &long_entries {
            filter.insert(bytes);
        }
        let filter = (covers && chars.is_none()).then_some(filter);
        tracing::debug!(
            entries = table.len(),
            slots = table.slots(),
            long_entries = long,
            long_entry_bytes = filter.as_ref().map_or(0, LongEntryFilter::bytes),
            covers_short_entries = covers_short,
            threads,
            ms = started.elapsed().as_millis() as u64,
            "the native encoder's vocabulary pieces"
        );
        (table, covers_short, filter)
    }

    pub(crate) fn from_ranks<K: Borrow<[u8]> + Eq + Hash>(
        ranks: &FxHashMap<K, u32>,
        pattern: &str,
        specials: &[(String, u32)],
    ) -> Result<Self, Declined> {
        let parsed = Pattern::parse(pattern).ok_or_else(|| {
            Declined::from(format!(
                "a split pattern outside the supported regex subset: {pattern}"
            ))
        })?;
        // The file's own encoder reads `$` as the end of the text only, where the subset reads it
        // as the Hugging Face engine does (before a newline too).
        if parsed.end_anchored() {
            return Err(Declined::from(format!(
                "a split pattern with the end anchor, which the file's own encoder reads as the \
                 end of the text only: {pattern}"
            )));
        }
        // The file's own encoder reads the word boundary with another word class (UTS#18, without
        // numbers such as `²`).
        if parsed.reads_word_boundary() {
            return Err(Declined::from(format!(
                "a split pattern with the digit-grouping lookahead, whose word boundary the file's \
                 own encoder reads with another word class: {pattern}"
            )));
        }
        // The one stage runs over a pool unit as over the text between two specials and would read
        // the unit's bounds as the text's.
        if parsed.anchored() {
            return Err(Declined::from(format!(
                "a split pattern anchored to its text (\\A, \\z or \\G): {pattern}"
            )));
        }
        // The file's own encoder reads a `+` after a bare interval as a possessive mark, where the
        // subset reads it as a repeat.
        if parsed.repeats_bare_interval() {
            return Err(Declined::from(format!(
                "a split pattern with a `+` after a bare interval, which the file's own encoder \
                 reads as a possessive mark: {pattern}"
            )));
        }
        if let Some((content, _)) = specials.iter().find(|(content, _)| content.is_empty()) {
            return Err(Declined::from(format!(
                "special token {content:?} without content"
            )));
        }
        // The file's own encoder matches specials leftmost-first in no fixed order; this path
        // matches leftmost-longest, which agrees unless one special is a prefix of another.
        let mut contents: Vec<&str> = specials
            .iter()
            .map(|(content, _)| content.as_str())
            .collect();
        contents.sort_unstable();
        if let Some(pair) = contents
            .windows(2)
            .find(|pair| pair[1].starts_with(pair[0]))
        {
            return Err(Declined::from(format!(
                "special token {:?} is a prefix of {:?}",
                pair[0], pair[1]
            )));
        }
        let merges = MergeTable::from_ranks(ranks)?;
        tracing::debug!(
            merges = merges.merges(),
            bytes = merges.bytes(),
            preformed_characters = merges.preformed_characters(),
            missing_bytes = merges.missing_bytes(),
            "the native encode path merges a tiktoken vocabulary's piece-cache misses itself"
        );
        let stages = vec![Stage {
            pattern: parsed,
            pieces: Pieces::Matches,
            digits: false,
        }];
        let chain = chain::Scanner::recognize(&stages);
        let specials: Vec<Added> = specials
            .iter()
            .map(|(content, id)| Added::plain(content.clone(), *id))
            .collect();
        Ok(Self {
            normalizer: Normalizer::None,
            raw_added: AddedSlot::of(&specials)?,
            normalized_added: AddedSlot::None,
            merged_fast: None,
            nfc_quick: None,
            end_anchored: false,
            mapped_from: None,
            image_opens: None,
            byte_split: stages.iter().any(|stage| stage.pattern.has_byte_split()),
            space_inside: stages
                .iter()
                .any(|stage| stage.pattern.reads_space_inside()),
            stages,
            chain,
            frame: Frame::default(),
            alphabet: bytes_char(),
            seed: Self::ranks_seed(ranks),
            learned: OnceLock::new(),
            seed_covers_short_entries: false,
            misses_wait: Self::merges_every_short_piece(Some(&merges), false),
            long_entries: None,
            merges: Some(merges),
            chars: None,
            piece_cache: ThreadLocal::new(),
            cut_spans: ThreadLocal::new(),
            threads: AtomicUsize::new(0),
            callers: AtomicUsize::new(0),
            load_read: OnceLock::new(),
            processors: processors(),
            inside: AtomicUsize::new(0),
        })
    }

    fn ranks_seed<K: Borrow<[u8]>>(ranks: &FxHashMap<K, u32>) -> ShortPieceTable {
        let mut table = ShortPieceTable::for_entries(ranks.len());
        for (token, &rank) in ranks {
            if let Some(key) = ShortPieceKey::of(token.borrow()) {
                table.insert(key, &[rank], ranks.len());
            }
        }
        table
    }

    fn stages_from(pre_tokenizer: &Value) -> Result<(Vec<Stage>, Option<usize>), Declined> {
        if pre_tokenizer.is_null() {
            return Err(Declined::from(
                "no pre-tokenizer (the path needs a ByteLevel without a prefix space)",
            ));
        }
        let items: Vec<&Value> = match type_of("pre-tokenizer", pre_tokenizer)? {
            "Sequence" => pre_tokenizer
                .get("pretokenizers")
                .and_then(Value::as_array)
                .ok_or_else(|| Declined::from("a pre-tokenizer sequence without a list"))?
                .iter()
                .collect(),
            _ => vec![pre_tokenizer],
        };
        let at = items
            .iter()
            .position(|item| item.get("type").and_then(Value::as_str) == Some("ByteLevel"))
            .filter(|&at| items[at].get("add_prefix_space").and_then(Value::as_bool) == Some(false))
            .ok_or_else(|| {
                Declined::from("the pre-tokenizer has no ByteLevel without a prefix space")
            })?;
        let mut stages = Vec::with_capacity(items.len());
        for split in &items[..at] {
            let stage = Self::split_stage(split)?;
            Self::check_anchors(&stage, &stages)?;
            stages.push(stage);
        }
        if items[at].get("use_regex").and_then(Value::as_bool) == Some(true) {
            stages.push(Stage {
                pattern: Pattern::parse(BYTE_LEVEL_PATTERN)
                    .ok_or_else(|| Declined::from("the ByteLevel split pattern"))?,
                pieces: Pieces::MatchesAndGaps,
                digits: false,
            });
        }
        let after = stages.len();
        for split in &items[at + 1..] {
            let stage = Self::split_stage(split)?;
            Self::check_anchors(&stage, &stages)?;
            stages.push(stage);
        }
        let mapped_from = stages[after..]
            .iter()
            .any(|stage| !stage.pattern.within_printable_ascii())
            .then_some(after);
        // Over the image a stage whose program holds an unbounded run other than at its opening
        // would rescan that run from every start.
        if let Some(from) = mapped_from {
            if stages[from..]
                .iter()
                .any(|stage| stage.pattern.rescans_a_run())
            {
                return Err(Declined::from(
                    "a pre-tokenizer stage over the byte-level image whose pattern rescans a run from every start",
                ));
            }
        }
        // The walk over the image takes matches and gaps apart, so a merged-with-next stage over
        // the image is declined.
        if let Some(from) = mapped_from {
            if stages[from..]
                .iter()
                .any(|stage| stage.pieces == Pieces::MatchesWithNextGap)
            {
                return Err(Declined::from(
                    "a merged-with-next pre-tokenizer stage over the byte-level image",
                ));
            }
        }
        Ok((stages, mapped_from))
    }

    fn image_opening_bytes(
        stages: &[Stage],
        mapped_from: Option<usize>,
        alphabet: &[char; 256],
    ) -> Option<Box<[bool; 256]>> {
        let mut opens = Box::new([false; 256]);
        for stage in &stages[mapped_from?..] {
            if !matches!(stage.pieces.walk(), Walk::Apart { gaps: true, .. }) {
                return None;
            }
            let class = stage.pattern.opening_class()?;
            for (open, &c) in opens.iter_mut().zip(alphabet) {
                *open |= class.contains(c);
            }
        }
        Some(opens)
    }

    /// An anchored stage reads its piece's bounds, which a pool unit moves; past the first stage,
    /// over decimal digits behind a Digits split, its pieces hold no space, so no cut falls in one.
    fn check_anchors(stage: &Stage, earlier: &[Stage]) -> Result<(), Declined> {
        if !stage.pattern.anchored() {
            return Ok(());
        }
        if earlier.is_empty() {
            return Err(Declined::from(
                "a first split pattern anchored to its text (\\A, \\z or \\G)",
            ));
        }
        if !stage.pattern.decimal_digits_only() {
            return Err(Declined::from(
                "a split pattern anchored to its text (\\A, \\z or \\G) over more than decimal \
                 digits",
            ));
        }
        if !earlier.iter().any(|stage| stage.digits) {
            return Err(Declined::from(
                "a split pattern anchored to its text (\\A, \\z or \\G) without a Digits split \
                 before it",
            ));
        }
        Ok(())
    }

    /// Digits and Punctuation use the reference's own sets, not the engine's `\p{N}` or `\p{P}`,
    /// whose Unicode version differs.
    fn split_stage(split: &Value) -> Result<Stage, Declined> {
        match type_of("pre-tokenizer stage", split)? {
            "Split" => {}
            "Digits" => {
                let each = split
                    .get("individual_digits")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| {
                        Declined::from("a Digits without a boolean individual_digits")
                    })?;
                return Pattern::parse(&class_pattern(unicode::STD_NUMERIC, !each))
                    .map(|pattern| Stage {
                        pattern,
                        pieces: Pieces::MatchesAndGaps,
                        digits: true,
                    })
                    .ok_or_else(|| Declined::from("the Digits split pattern"));
            }
            "Punctuation" => {
                // The reference reads a missing `behavior` as `Isolated`.
                let runs = match split.get("behavior").and_then(Value::as_str) {
                    None | Some("Isolated") => false,
                    Some("Contiguous") => true,
                    behavior => {
                        return Err(Declined::from(format!(
                            "Punctuation behavior {behavior:?} (only Isolated or Contiguous)"
                        )))
                    }
                };
                return Pattern::parse(&class_pattern(unicode::REFERENCE_PUNCTUATION, runs))
                    .map(|pattern| Stage {
                        pattern,
                        pieces: Pieces::MatchesAndGaps,
                        digits: false,
                    })
                    .ok_or_else(|| Declined::from("the Punctuation split pattern"));
            }
            other => {
                return Err(Declined::from(format!(
                    "pre-tokenizer {other} beside the ByteLevel (only Split, Digits or Punctuation)"
                )))
            }
        }
        let pattern = split
            .get("pattern")
            .ok_or_else(|| Declined::from("a Split without a pattern"))?;
        let regex = match (pattern.get("Regex"), pattern.get("String")) {
            (Some(regex), None) => regex
                .as_str()
                .ok_or_else(|| Declined::from("a Split whose Regex is not a string"))?
                .to_owned(),
            (None, Some(literal)) => escape_literal(
                literal
                    .as_str()
                    .ok_or_else(|| Declined::from("a Split whose String is not a string"))?,
            ),
            _ => return Err(Declined::from("a Split pattern neither Regex nor String")),
        };
        let pieces = match (
            split.get("behavior").and_then(Value::as_str),
            split.get("invert").and_then(Value::as_bool),
        ) {
            (Some("Isolated"), Some(false)) => Pieces::MatchesAndGaps,
            (Some("Removed"), Some(false)) => Pieces::Gaps,
            (Some("Removed"), Some(true)) => Pieces::Matches,
            (Some("MergedWithNext"), Some(false)) => Pieces::MatchesWithNextGap,
            (behavior, invert) => {
                return Err(Declined::from(format!(
                    "Split behavior {behavior:?} with invert {invert:?} (only Isolated, Removed, \
                     Removed inverted, or MergedWithNext)"
                )))
            }
        };
        let pattern = Pattern::parse(&regex).ok_or_else(|| {
            Declined::from(format!(
                "a split pattern outside the supported regex subset: {regex}"
            ))
        })?;
        Ok(Stage {
            pattern,
            pieces,
            digits: false,
        })
    }

    pub(crate) fn encode(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, Fallback> {
        self.encode_with(model, text, Self::worth_the_pool(text), add_special_tokens)
    }

    pub(crate) fn worth_the_pool(text: &str) -> bool {
        text.len() >= PARALLEL_MIN_BYTES && rayon::current_num_threads() > 1
    }

    pub(crate) fn encode_plain(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        at_start: bool,
    ) -> Result<Vec<u32>, Fallback> {
        self.encode_units(
            model,
            text,
            Self::worth_the_pool(text),
            false,
            false,
            at_start,
        )
    }

    pub(crate) fn open_piece_session(&self, total_bytes: usize) -> PieceSession<'_> {
        PieceSession {
            encoder: self,
            total_bytes,
            cache: None,
            mapped: String::new(),
            inside: None,
            warmed: false,
        }
    }

    pub(crate) fn encode_with(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        parallel: bool,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, Fallback> {
        if !parallel {
            if let Some(merged) = &self.merged_fast {
                debug_assert_eq!(self.normalizer, Normalizer::None);
                return self.encode_units_merged_fast(model, merged, text, add_special_tokens);
            }
        }
        self.encode_units(model, text, parallel, true, add_special_tokens, true)
    }

    #[inline(always)]
    fn enter_serial_read_back(&self, bytes: usize, cache: &mut PieceCache) -> Option<Inside<'_>> {
        let (guard, others) = (bytes >= READ_BACK_MIN_BYTES).then(|| {
            let others = self.inside.fetch_add(1, Ordering::Relaxed);
            (Inside(&self.inside), others)
        })?;
        if others >= self.processors {
            if cache.reads_back(Instant::now(), bytes) {
                cache.packed.read_through();
            }
        } else {
            // A long text run with a processor to spare: the next gap is not measured across it.
            cache.last_long = None;
        }
        Some(guard)
    }

    #[inline(never)]
    fn encode_units_merged_fast(
        &self,
        model: Option<&ModelWrapper>,
        merged: &MergedFast,
        text: &str,
        framed: bool,
    ) -> Result<Vec<u32>, Fallback> {
        let words = text.len() >= WORD_SCAN_MIN_BYTES;
        let (before, after): (&[u32], &[u32]) = if framed {
            (&self.frame.before, &self.frame.after)
        } else {
            (&[], &[])
        };
        let mut ids = Vec::with_capacity(before.len() + text.len() / 3 + 8 + after.len());
        ids.extend_from_slice(before);
        let mut cache = self.piece_cache_for_text(text.len());
        let _inside = self.enter_serial_read_back(text.len(), &mut cache);
        self.encode_serial_merged_fast(model, merged, text, words, true, &mut ids, &mut cache)?;
        ids.extend_from_slice(after);
        Ok(ids)
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn encode_serial_merged_fast(
        &self,
        model: Option<&ModelWrapper>,
        merged: &MergedFast,
        text: &str,
        words: bool,
        at_start: bool,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let saved_len = ids.len();
        let mut mapped = String::new();
        let mut state = FastState::default();
        let mut cursor = 0usize;
        let mut at_first = true;
        while let Some((range, index)) = merged.fast.next_match(text, &mut state) {
            if range.start > cursor {
                let marker = self
                    .chars
                    .as_ref()
                    .is_some_and(|chars| chars.prepends(true, at_first && at_start));
                let unit = Segment::Text(&text[cursor..range.start]);
                if let Err(declined) =
                    self.encode_unit(model, &unit, marker, words, &mut mapped, ids, cache)
                {
                    cache.waiting.clear();
                    ids.truncate(saved_len);
                    return Err(declined);
                }
            }
            ids.push(merged.ids[index]);
            at_first = false;
            cursor = range.end;
        }
        if state.handed_over && cursor < text.len() {
            // `FastAdded::next_match` ruled out every token start in `cursor..state.at`.
            let mut tail = Units::new();
            self.push_two_set_from(&text[cursor..], state.at - cursor, false, &mut tail);
            let result = self.encode_serial(
                model,
                tail.as_slice(),
                words,
                at_first && at_start,
                &mut mapped,
                ids,
                cache,
            );
            if result.is_err() {
                cache.waiting.clear();
                ids.truncate(saved_len);
            }
            return result;
        }
        if cursor < text.len() {
            let marker = self
                .chars
                .as_ref()
                .is_some_and(|chars| chars.prepends(true, at_first && at_start));
            let unit = Segment::Text(&text[cursor..]);
            if let Err(declined) =
                self.encode_unit(model, &unit, marker, words, &mut mapped, ids, cache)
            {
                cache.waiting.clear();
                ids.truncate(saved_len);
                return Err(declined);
            }
        }
        self.answer_rest(ids, cache);
        Ok(())
    }

    fn encode_units(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        parallel: bool,
        added: bool,
        framed: bool,
        at_start: bool,
    ) -> Result<Vec<u32>, Fallback> {
        let words = text.len() >= WORD_SCAN_MIN_BYTES;
        let gaps = (self.normalizer != Normalizer::None && !self.in_form(text))
            .then(|| self.normalized_gaps(text, added));
        let units = match &gaps {
            Some(gaps) => self.units_of(gaps, parallel, added),
            None => self.units(text, parallel, added),
        };
        let units = units.as_slice();
        let (before, after): (&[u32], &[u32]) = if framed {
            (&self.frame.before, &self.frame.after)
        } else {
            (&[], &[])
        };
        if parallel && units.len() >= 2 {
            let mut parts: Vec<Vec<u32>> = units
                .iter()
                .map(|unit| Vec::with_capacity(Self::ids_capacity(unit)))
                .collect();
            if units.len() * OWN_UNIT_MIN_BYTES > text.len() {
                units
                    .par_iter()
                    .zip(parts.par_iter_mut())
                    .enumerate()
                    .try_for_each(|(index, (unit, ids))| {
                        let marker = self.marker_before(units, index, at_start);
                        let mut mapped = String::new();
                        let mut cache = self.piece_cache_for_text(text.len());
                        // Filled through a Vec in this thread's frame: the slots of `parts` share a
                        // cache line or two, and every piece appended writes its Vec's length.
                        let mut filled = std::mem::take(ids);
                        self.encode_unit(
                            model,
                            unit,
                            marker,
                            words,
                            &mut mapped,
                            &mut filled,
                            &mut cache,
                        )?;
                        self.answer_rest(&mut filled, &mut cache);
                        *ids = filled;
                        Ok(())
                    })?;
            } else {
                let slots: Vec<(AtomicBool, Mutex<&mut Vec<u32>>)> = parts
                    .iter_mut()
                    .map(|ids| (AtomicBool::new(false), Mutex::new(ids)))
                    .collect();
                let threads = rayon::current_num_threads();
                let came: Vec<AtomicUsize> = (0..threads.min(units.len()))
                    .map(|_| AtomicUsize::new(0))
                    .collect();
                let offered = AtomicUsize::new(0);
                let take = || {
                    let me = rayon::current_thread_index().unwrap_or(0);
                    let own = std::iter::from_fn(|| {
                        let index = me + came.get(me)?.fetch_add(1, Ordering::Relaxed) * threads;
                        (index < units.len()).then_some(index)
                    });
                    let rest = std::iter::from_fn(|| {
                        let index = offered.fetch_add(1, Ordering::Relaxed);
                        (index < units.len()).then_some(index)
                    });
                    let claim = |index: usize| {
                        let taken = &slots[index].0;
                        !taken.load(Ordering::Relaxed) && !taken.swap(true, Ordering::Relaxed)
                    };
                    let Some(index) = own.chain(rest).find(|&index| claim(index)) else {
                        // A unit still free is held by the callback that fetched its offer, and
                        // that one takes it.
                        return Ok(());
                    };
                    let (_, ids) = &slots[index];
                    let mut ids = ids.lock().unwrap_or_else(PoisonError::into_inner);
                    let marker = self.marker_before(units, index, at_start);
                    let mut mapped = String::new();
                    let mut cache = self.piece_cache_for_text(text.len());
                    let mut filled = std::mem::take(&mut **ids);
                    self.encode_unit(
                        model,
                        &units[index],
                        marker,
                        words,
                        &mut mapped,
                        &mut filled,
                        &mut cache,
                    )?;
                    self.answer_rest(&mut filled, &mut cache);
                    **ids = filled;
                    Ok(())
                };
                (0..units.len()).into_par_iter().try_for_each(|_| take())?;
                debug_assert!(
                    slots.iter().all(|(taken, _)| taken.load(Ordering::Relaxed)),
                    "a unit of the text was left unread"
                );
            }
            let body: usize = parts.iter().map(Vec::len).sum();
            let mut ids = Vec::with_capacity(before.len() + body + after.len());
            ids.extend_from_slice(before);
            for part in &parts {
                ids.extend_from_slice(part);
            }
            ids.extend_from_slice(after);
            return Ok(ids);
        }
        let mut ids = Vec::with_capacity(before.len() + text.len() / 3 + 8 + after.len());
        ids.extend_from_slice(before);
        let mut cache = self.piece_cache_for_text(text.len());
        let _inside = self.enter_serial_read_back(text.len(), &mut cache);
        let mut mapped = String::new();
        self.encode_serial(
            model,
            units,
            words,
            at_start,
            &mut mapped,
            &mut ids,
            &mut cache,
        )?;
        ids.extend_from_slice(after);
        Ok(ids)
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn encode_serial(
        &self,
        model: Option<&ModelWrapper>,
        units: &[Segment<'_>],
        words: bool,
        at_start: bool,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        for (index, unit) in units.iter().enumerate() {
            let marker = self.marker_before(units, index, at_start);
            self.encode_unit(model, unit, marker, words, mapped, ids, cache)?;
        }
        self.answer_rest(ids, cache);
        Ok(())
    }

    /// No thread's cache is made, so the loading thread counts toward no share.
    pub(crate) fn rehearse(&self, model: Option<&ModelWrapper>) {
        const TEXTS: [&str; 2] = [
            "The quick brown fox jumps over 12 lazy dogs. It's 3:45 pm, isn't it?\n\nHello, World! Please summarize the following text in one sentence: {\"key\": [1, 2.5, true]}",
            "Caf\u{e9} na\u{ef}ve \u{4f60}\u{597d} \u{2014} the user's question: what is 2 + 2?\n",
        ];
        let mut cache = PieceCache::with_share(self.piece_cache_share());
        let mut mapped = String::new();
        for text in TEXTS {
            let units = self.units(text, false, true);
            let mut ids = Vec::with_capacity(text.len() / 3 + 8);
            if self
                .encode_serial(
                    model,
                    units.as_slice(),
                    false,
                    true,
                    &mut mapped,
                    &mut ids,
                    &mut cache,
                )
                .is_err()
            {
                break;
            }
        }
        if let Some(merges) = &self.merges {
            merges.read_through();
        }
        let _ = self
            .load_read
            .set((std::thread::current().id(), Instant::now()));
    }

    fn ids_capacity(unit: &Segment<'_>) -> usize {
        match unit {
            Segment::Added(_) => 1,
            Segment::Text(text) => text.len() / 3 + 8,
        }
    }

    fn in_form(&self, text: &str) -> bool {
        match &self.nfc_quick {
            Some(quick) => quick.is_nfc(text),
            None => is_normalized(text, self.normalizer),
        }
    }

    fn marker_before(&self, units: &[Segment<'_>], index: usize, at_start: bool) -> bool {
        self.chars.as_ref().is_some_and(|chars| {
            let starts_text = index == 0 || matches!(units[index - 1], Segment::Added(_));
            chars.prepends(starts_text, index == 0 && at_start)
        })
    }

    #[cfg(test)]
    pub(crate) fn unit_count_for_test(&self, text: &str, chunked: bool, added: bool) -> usize {
        self.units(text, chunked, added).as_slice().len()
    }

    fn units<'t>(&self, text: &'t str, chunked: bool, added: bool) -> Units<'t> {
        let mut units = Units::new();
        if !added {
            self.push_text(text, chunked, &mut units);
            return units;
        }
        if let Some(merged) = &self.merged_fast {
            self.push_merged(merged, text, chunked, &mut units);
            return units;
        }
        self.push_two_set(text, chunked, &mut units);
        units
    }

    #[inline(always)]
    fn push_two_set<'t>(&self, text: &'t str, chunked: bool, units: &mut Units<'t>) {
        self.raw_added.split(text, |segment| match segment {
            Segment::Added(id) => units.push(Segment::Added(id)),
            Segment::Text(gap) => self.push_normalized(gap, chunked, units),
        });
    }

    /// Kept apart from `push_two_set`: a captured offset slows the hot two-set path.
    #[inline(always)]
    fn push_two_set_from<'t>(
        &self,
        text: &'t str,
        from: usize,
        chunked: bool,
        units: &mut Units<'t>,
    ) {
        let mut norm_from = from;
        self.raw_added
            .split_from(text, from, |segment| match segment {
                Segment::Added(id) => {
                    norm_from = 0;
                    units.push(Segment::Added(id));
                }
                Segment::Text(gap) => {
                    let at = std::mem::take(&mut norm_from);
                    self.push_normalized_from(gap, at, chunked, units);
                }
            });
    }

    #[inline(never)]
    fn push_merged<'t>(
        &self,
        merged: &MergedFast,
        text: &'t str,
        chunked: bool,
        units: &mut Units<'t>,
    ) {
        let mut state = FastState::default();
        let mut cursor = 0usize;
        while let Some((range, index)) = merged.fast.next_match(text, &mut state) {
            if range.start > cursor {
                self.push_text(&text[cursor..range.start], chunked, units);
            }
            units.push(Segment::Added(merged.ids[index]));
            cursor = range.end;
        }
        if state.handed_over {
            if cursor < text.len() {
                // `FastAdded::next_match` ruled out every token start in `cursor..state.at`.
                self.push_two_set_from(&text[cursor..], state.at - cursor, chunked, units);
            }
            return;
        }
        if cursor < text.len() {
            self.push_text(&text[cursor..], chunked, units);
        }
    }

    fn units_of<'g>(&self, gaps: &'g [Gap<'_>], chunked: bool, added: bool) -> Units<'g> {
        let mut units = Units::new();
        for gap in gaps {
            match gap {
                Gap::Added(id) => units.push(Segment::Added(*id)),
                Gap::Text(text) if added => self.push_normalized(text, chunked, &mut units),
                Gap::Text(text) => self.push_text(text, chunked, &mut units),
            }
        }
        units
    }

    /// Each text between raw added tokens is normalized on its own, as `tokenizers` does: a mark
    /// right after a raw token has nothing to compose with.
    fn normalized_gaps<'t>(&self, text: &'t str, added: bool) -> Vec<Gap<'t>> {
        let mut gaps = Vec::new();
        let (form, quick) = (self.normalizer, self.nfc_quick.as_ref());
        let push = |text: &'t str, gaps: &mut Vec<Gap<'t>>| {
            gaps.push(Gap::Text(normalize(text, form, quick)));
        };
        if added {
            self.raw_added.split(text, |segment| match segment {
                Segment::Added(id) => gaps.push(Gap::Added(id)),
                Segment::Text(text) => push(text, &mut gaps),
            });
        } else {
            push(text, &mut gaps);
        }
        gaps
    }

    fn push_normalized<'t>(&self, text: &'t str, chunked: bool, units: &mut Units<'t>) {
        self.normalized_added.split(text, |segment| match segment {
            Segment::Added(id) => units.push(Segment::Added(id)),
            Segment::Text(text) => self.push_text(text, chunked, units),
        });
    }

    #[inline(always)]
    fn push_normalized_from<'t>(
        &self,
        text: &'t str,
        from: usize,
        chunked: bool,
        units: &mut Units<'t>,
    ) {
        self.normalized_added
            .split_from(text, from, |segment| match segment {
                Segment::Added(id) => units.push(Segment::Added(id)),
                Segment::Text(text) => self.push_text(text, chunked, units),
            });
    }

    fn push_text<'t>(&self, text: &'t str, chunked: bool, units: &mut Units<'t>) {
        let mut rest = text;
        while chunked && rest.len() > 2 * PARALLEL_CHUNK_BYTES {
            let Some(cut) = self.stable_cut(rest, PARALLEL_CHUNK_BYTES) else {
                break;
            };
            units.push(Segment::Text(&rest[..cut]));
            rest = &rest[cut..];
        }
        units.push(Segment::Text(rest));
    }

    fn stable_cut(&self, text: &str, from: usize) -> Option<usize> {
        if let Some(chars) = &self.chars {
            let bytes = text.as_bytes();
            return (from.max(1)..text.len()).find(|&p| chars.cuts_at(bytes, p));
        }
        // A stage that reads `$` would read the window's end as the text's, and a stage over the
        // byte-level image cuts elsewhere than the raw-text window the check reads.
        if self.stages.is_empty() || self.end_anchored || self.mapped_from.is_some() {
            return None;
        }
        let scratch = self.cut_spans.get_or_default();
        let mut spans = scratch.borrow_mut();
        let found = self.search_cut(text, from, &mut spans);
        for list in spans.iter_mut() {
            if list.capacity() > CUT_SPANS_KEPT {
                *list = Vec::new();
            }
        }
        found
    }

    fn search_cut(&self, text: &str, from: usize, spans: &mut CutSpans) -> Option<usize> {
        let bytes = text.as_bytes();
        let mut rejected = 0;
        let mut p = from;
        while p + 1 < text.len() {
            if bytes[p] != b' ' {
                p += 1;
                continue;
            }
            if text[p + 1..]
                .chars()
                .next()
                .is_some_and(char::is_alphabetic)
                && text[..p]
                    .chars()
                    .next_back()
                    .is_some_and(|c| !c.is_whitespace())
            {
                let Some(start) = self.window_start(text, p) else {
                    p += CUT_SEARCH_SKIP;
                    continue;
                };
                let Some(end) = self.window_end(text, p) else {
                    p += CUT_SEARCH_SKIP;
                    continue;
                };
                if self.piece_starts_at(&text[start..end], p - start, spans) {
                    return Some(p);
                }
                rejected += 1;
                if rejected >= MAX_REJECTED_CUT_CANDIDATES {
                    return None;
                }
            }
            p += 1;
        }
        None
    }

    fn piece_starts_at(&self, window: &str, at: usize, spans: &mut CutSpans) -> bool {
        let [whole, left, right] = spans;
        whole.clear();
        self.piece_spans(window, whole);
        if whole.iter().any(|&(from, to)| from < at && at < to) {
            return false;
        }
        left.clear();
        self.piece_spans(&window[..at], left);
        if !left
            .iter()
            .eq(whole.iter().take_while(|&&(_, to)| to <= at))
        {
            return false;
        }
        right.clear();
        self.piece_spans(&window[at..], right);
        right
            .iter()
            .map(|&(from, to)| (from + at, to + at))
            .eq(whole.iter().skip_while(|&&(_, to)| to <= at).copied())
    }

    fn piece_spans(&self, text: &str, out: &mut Vec<(usize, usize)>) {
        let base = text.as_ptr() as usize;
        self.staged_pieces(text, |piece| {
            let from = piece.as_ptr() as usize - base;
            out.push((from, from + piece.len()));
        });
    }

    fn cut_check_reach(&self) -> usize {
        if self.space_inside {
            CUT_CHECK_REACH
        } else {
            PARALLEL_CHUNK_BYTES
        }
    }

    fn window_start(&self, text: &str, p: usize) -> Option<usize> {
        let mut start = p.saturating_sub(CUT_CHECK_WINDOW);
        let floor = p.saturating_sub(self.cut_check_reach());
        while start > 0 {
            let begins = if self.space_inside {
                self.piece_begins_at_space(text, start)
            } else {
                Self::whitespace_run_begins_at(text, start)
            };
            if begins {
                return Some(start);
            }
            if start <= floor {
                return None;
            }
            start -= 1;
        }
        Some(0)
    }

    fn window_end(&self, text: &str, p: usize) -> Option<usize> {
        let bytes = text.as_bytes();
        let mut end = (p + CUT_CHECK_WINDOW).min(text.len());
        let ceiling = (p + self.cut_check_reach()).min(text.len());
        while end < text.len() {
            let ends = if self.space_inside {
                self.piece_begins_at_space(text, end)
            } else {
                text.is_char_boundary(end) && bytes[end] == b' '
            };
            if ends {
                return Some(end + 1);
            }
            if end >= ceiling {
                return None;
            }
            end += 1;
        }
        Some(text.len())
    }

    fn piece_begins_at_space(&self, text: &str, at: usize) -> bool {
        if !(text.is_char_boundary(at) && text.as_bytes()[at] == b' ') {
            return false;
        }
        let after = text[at + 1..].chars().next();
        !text[..at].chars().next_back().is_some_and(|before| {
            before.is_whitespace()
                || self.stages.iter().any(|stage| {
                    stage.pattern.spans_space_between(before, after)
                        || stage.pattern.reads_space_after(before)
                })
        })
    }

    fn whitespace_run_begins_at(text: &str, at: usize) -> bool {
        text.is_char_boundary(at)
            && text.as_bytes()[at] == b' '
            && !text[..at]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace)
    }

    fn opens_as_ascii(text: &str) -> bool {
        const EACH_BYTE: u64 = 0x0101_0101_0101_0101;
        let head = &text.as_bytes()[..text.len().min(ASCII_HEAD_BYTES)];
        let (words, tail) = head.as_chunks::<8>();
        let mut beyond = tail.iter().filter(|byte| !byte.is_ascii()).count() as u64;
        for word in words {
            let tops = (u64::from_le_bytes(*word) >> 7) & EACH_BYTE;
            beyond += tops.wrapping_mul(EACH_BYTE) >> 56;
        }
        beyond <= (head.len() / 8) as u64
    }

    #[expect(clippy::too_many_arguments)]
    fn encode_unit(
        &self,
        model: Option<&ModelWrapper>,
        unit: &Segment<'_>,
        marker: bool,
        words: bool,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let mut fallback = None;
        let text = match *unit {
            Segment::Added(id) => {
                ids.push(id);
                return Ok(());
            }
            Segment::Text(text) => text,
        };
        if let Some(chars) = &self.chars {
            // An empty text gets no marker: `tokenizers` drops an empty split before the
            // pre-tokenizer runs.
            if !text.is_empty() {
                self.encode_sentencepiece(chars, text, marker, ids, cache);
            }
            return Ok(());
        }
        cache.unit_ascii = text.is_ascii();
        match (&self.chain, self.stages.as_slice(), self.mapped_from) {
            (_, _, Some(from)) => {
                let mut image = String::new();
                let per_piece = |piece: &[u8]| {
                    if let Err(declined) = self.tokenize_piece(model, piece, mapped, ids, cache) {
                        fallback = Some(declined);
                    }
                };
                self.staged_pieces_mapping(from, text, &mut image, per_piece);
            }
            (Some(chain), _, None) => {
                let words = words || cache.unit_ascii || Self::opens_as_ascii(text);
                // `fallback` goes in as a `&mut` to the local: the option is `Copy`, and a moved
                // copy would lose the result read behind the match.
                #[cfg(test)]
                let _walk = Walks::enter(Walks::CHAIN);
                let (mapped, ids, cache) = (&mut *mapped, &mut *ids, &mut *cache);
                let fallback = &mut fallback;
                if words && chain.by_blocks(text, true) {
                    chain.pieces_block_words(
                        text,
                        #[inline(always)]
                        move |start, end| {
                            if let Err(declined) = self.tokenize_piece_in_place(
                                model,
                                text,
                                start..end,
                                mapped,
                                ids,
                                cache,
                            ) {
                                *fallback = Some(declined);
                            }
                        },
                    );
                } else {
                    chain.pieces_other(
                        text,
                        words,
                        cache.unit_ascii,
                        #[inline(always)]
                        move |start, end| {
                            if let Err(declined) = self.tokenize_piece_in_place_split(
                                model,
                                text,
                                start..end,
                                mapped,
                                ids,
                                cache,
                            ) {
                                *fallback = Some(declined);
                            }
                        },
                    );
                }
            }
            (None, [stage], None)
                if matches!(stage.pieces.walk(), Walk::Apart { matches: true, .. }) =>
            {
                let encoded = if cache.unit_ascii {
                    self.encode_single_stage::<true>(model, stage, text, words, mapped, ids, cache)
                } else if let Some(blocks) = stage.pattern.by_blocks(text) {
                    self.encode_unit_by_blocks(model, blocks, text, words, mapped, ids, cache)
                } else if let Some(blocks) = stage.pattern.by_cased_blocks(text) {
                    self.encode_unit_by_blocks(model, blocks, text, words, mapped, ids, cache)
                } else {
                    self.encode_single_stage::<false>(model, stage, text, words, mapped, ids, cache)
                };
                if let Err(declined) = encoded {
                    fallback = Some(declined);
                }
            }
            (None, _, None) => {
                self.staged_pieces(
                    text,
                    #[inline(always)]
                    |piece: &str| {
                        if let Err(declined) =
                            self.tokenize_piece(model, piece.as_bytes(), mapped, ids, cache)
                        {
                            fallback = Some(declined);
                        }
                    },
                );
            }
        }
        fallback.map_or(Ok(()), Err)
    }

    #[inline(always)]
    fn staged_pieces<F: FnMut(&str)>(&self, text: &str, mut f: F) {
        if self.byte_split {
            self.pieces::<true, F>(0, text, &mut f);
        } else {
            self.pieces::<false, F>(0, text, &mut f);
        }
    }

    #[inline(always)]
    fn staged_pieces_mapping<F: FnMut(&[u8])>(
        &self,
        from: usize,
        text: &str,
        image: &mut String,
        mut f: F,
    ) {
        if self.byte_split {
            self.pieces_mapping::<true, F>(0, from, text, image, &mut f);
        } else {
            self.pieces_mapping::<false, F>(0, from, text, image, &mut f);
        }
    }

    fn pieces<const SPLIT: bool, F: FnMut(&str)>(&self, depth: usize, text: &str, f: &mut F) {
        if text.is_empty() {
            return;
        }
        let Some(stage) = self.stages.get(depth) else {
            f(text);
            return;
        };
        let (gaps, matches) = match stage.pieces.walk() {
            Walk::Merged => {
                let mut merged = None;
                for (start, _) in stage.pattern.find_iter(text) {
                    match merged {
                        Some(from) => self.pieces::<SPLIT, F>(depth + 1, &text[from..start], f),
                        None if start > 0 => self.pieces::<SPLIT, F>(depth + 1, &text[..start], f),
                        None => {}
                    }
                    merged = Some(start);
                }
                self.pieces::<SPLIT, F>(depth + 1, &text[merged.unwrap_or(0)..], f);
                return;
            }
            Walk::Apart { gaps, matches } => (gaps, matches),
        };
        let mut cursor = 0;
        if SPLIT {
            if let Some(found) = stage.pattern.split_matches(text) {
                for (start, end) in found {
                    if gaps && cursor < start {
                        self.pieces::<SPLIT, F>(depth + 1, &text[cursor..start], f);
                    }
                    if matches {
                        self.pieces::<SPLIT, F>(depth + 1, &text[start..end], f);
                    }
                    cursor = end;
                }
                if gaps && cursor < text.len() {
                    self.pieces::<SPLIT, F>(depth + 1, &text[cursor..], f);
                }
                return;
            }
        }
        for (start, end) in stage.pattern.find_iter(text) {
            if gaps && cursor < start {
                self.pieces::<SPLIT, F>(depth + 1, &text[cursor..start], f);
            }
            if matches {
                self.pieces::<SPLIT, F>(depth + 1, &text[start..end], f);
            }
            cursor = end;
        }
        if gaps && cursor < text.len() {
            self.pieces::<SPLIT, F>(depth + 1, &text[cursor..], f);
        }
    }

    fn pieces_mapping<const SPLIT: bool, F: FnMut(&[u8])>(
        &self,
        depth: usize,
        from: usize,
        text: &str,
        image: &mut String,
        f: &mut F,
    ) {
        if text.is_empty() {
            return;
        }
        if depth >= from {
            if let Some(opens) = &self.image_opens {
                if !text.bytes().any(|byte| opens[usize::from(byte)]) {
                    f(text.as_bytes());
                    return;
                }
            }
            image.clear();
            image.extend(text.bytes().map(|b| self.alphabet[usize::from(b)]));
            self.pieces_in_alphabet(depth, image, text.as_bytes(), f);
            return;
        }
        let stage = &self.stages[depth];
        let (gaps, matches) = match stage.pieces.walk() {
            Walk::Merged => {
                let mut merged = None;
                for (start, _) in stage.pattern.find_iter(text) {
                    match merged {
                        Some(at) => {
                            self.pieces_mapping::<SPLIT, F>(
                                depth + 1,
                                from,
                                &text[at..start],
                                image,
                                f,
                            );
                        }
                        None if start > 0 => {
                            self.pieces_mapping::<SPLIT, F>(
                                depth + 1,
                                from,
                                &text[..start],
                                image,
                                f,
                            );
                        }
                        None => {}
                    }
                    merged = Some(start);
                }
                self.pieces_mapping::<SPLIT, F>(
                    depth + 1,
                    from,
                    &text[merged.unwrap_or(0)..],
                    image,
                    f,
                );
                return;
            }
            Walk::Apart { gaps, matches } => (gaps, matches),
        };
        let mut cursor = 0;
        if SPLIT {
            if let Some(found) = stage.pattern.split_matches(text) {
                for (start, end) in found {
                    if gaps && cursor < start {
                        self.pieces_mapping::<SPLIT, F>(
                            depth + 1,
                            from,
                            &text[cursor..start],
                            image,
                            f,
                        );
                    }
                    if matches {
                        self.pieces_mapping::<SPLIT, F>(
                            depth + 1,
                            from,
                            &text[start..end],
                            image,
                            f,
                        );
                    }
                    cursor = end;
                }
                if gaps && cursor < text.len() {
                    self.pieces_mapping::<SPLIT, F>(depth + 1, from, &text[cursor..], image, f);
                }
                return;
            }
        }
        for (start, end) in stage.pattern.find_iter(text) {
            if gaps && cursor < start {
                self.pieces_mapping::<SPLIT, F>(depth + 1, from, &text[cursor..start], image, f);
            }
            if matches {
                self.pieces_mapping::<SPLIT, F>(depth + 1, from, &text[start..end], image, f);
            }
            cursor = end;
        }
        if gaps && cursor < text.len() {
            self.pieces_mapping::<SPLIT, F>(depth + 1, from, &text[cursor..], image, f);
        }
    }

    fn pieces_in_alphabet<F: FnMut(&[u8])>(
        &self,
        depth: usize,
        image: &str,
        raw: &[u8],
        f: &mut F,
    ) {
        debug_assert_eq!(image.chars().count(), raw.len());
        if raw.is_empty() {
            return;
        }
        let Some(stage) = self.stages.get(depth) else {
            f(raw);
            return;
        };
        let Walk::Apart { gaps, matches } = stage.pieces.walk() else {
            debug_assert!(false, "a merged-with-next stage over the byte-level image");
            f(raw);
            return;
        };
        let mut cursor = 0;
        let mut raw_cursor = 0;
        for (start, end) in stage.pattern.find_iter(image) {
            let raw_start = raw_cursor + image[cursor..start].chars().count();
            let raw_end = raw_start + image[start..end].chars().count();
            if gaps && cursor < start {
                self.pieces_in_alphabet(
                    depth + 1,
                    &image[cursor..start],
                    &raw[raw_cursor..raw_start],
                    f,
                );
            }
            if matches {
                self.pieces_in_alphabet(depth + 1, &image[start..end], &raw[raw_start..raw_end], f);
            }
            cursor = end;
            raw_cursor = raw_end;
        }
        if gaps && cursor < image.len() {
            self.pieces_in_alphabet(depth + 1, &image[cursor..], &raw[raw_cursor..], f);
        }
    }

    #[inline(always)]
    fn tokenize_piece(
        &self,
        model: Option<&ModelWrapper>,
        piece: &[u8],
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let vacancy = match ShortPieceKey::of(piece) {
            Some(key) => match cache.packed.lookup(key, ids) {
                None => return Ok(()),
                Some(vacancy) if self.seeded(vacancy, ids, cache) => return Ok(()),
                vacancy => vacancy,
            },
            None => None,
        };
        self.tokenize_piece_slow(model, piece, vacancy, mapped, ids, cache)
    }

    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn encode_single_stage_cased_ascii(
        &self,
        model: Option<&ModelWrapper>,
        stage: &Stage,
        lean: pattern::CasedAscii<'_>,
        text: &str,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        #[cfg(test)]
        CASED_ASCII_UNITS.with(|n| n.set(n.get() + 1));
        let gaps = matches!(stage.pieces.walk(), Walk::Apart { gaps: true, .. });
        let mut cursor = 0;
        let mut fallback = None;
        lean.for_each_match(
            text,
            #[inline(always)]
            |start, end| {
                if gaps && cursor < start {
                    if let Err(declined) =
                        self.tokenize_gap(model, text, cursor..start, mapped, ids, cache)
                    {
                        fallback = Some(declined);
                    }
                }
                if let Err(declined) =
                    self.tokenize_piece_at_folded(model, text, start..end, mapped, ids, cache)
                {
                    fallback = Some(declined);
                }
                cursor = end;
            },
        );
        if gaps && cursor < text.len() {
            if let Err(declined) =
                self.tokenize_piece_at_folded(model, text, cursor..text.len(), mapped, ids, cache)
            {
                fallback = Some(declined);
            }
        }
        fallback.map_or(Ok(()), Err)
    }

    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn encode_single_stage<const ASCII: bool>(
        &self,
        model: Option<&ModelWrapper>,
        stage: &Stage,
        text: &str,
        words: bool,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        #[cfg(test)]
        let _walk = Walks::enter(Walks::SINGLE_STAGE);
        if ASCII && !stage.pattern.has_lean_scan() {
            if let Some(blocks) = stage.pattern.by_cased_blocks(text) {
                return self.encode_unit_by_blocks(model, blocks, text, words, mapped, ids, cache);
            }
            if let Some(lean) = stage.pattern.cased_ascii() {
                return self
                    .encode_single_stage_cased_ascii(model, stage, lean, text, mapped, ids, cache);
            }
            return self
                .encode_single_stage::<false>(model, stage, text, words, mapped, ids, cache);
        }
        let gaps = matches!(stage.pieces.walk(), Walk::Apart { gaps: true, .. });
        let mut cursor = 0;
        let mut fallback = None;
        let stopped = stage.pattern.for_each_match::<ASCII, _>(
            text,
            words,
            #[inline(always)]
            |start, end| {
                if gaps && cursor < start {
                    if let Err(declined) =
                        self.tokenize_gap(model, text, cursor..start, mapped, ids, cache)
                    {
                        fallback = Some(declined);
                    }
                }
                if let Err(declined) =
                    self.tokenize_piece_at_folded(model, text, start..end, mapped, ids, cache)
                {
                    fallback = Some(declined);
                }
                cursor = end;
            },
        );
        if stopped < text.len() {
            if let Some(declined) = fallback {
                return Err(declined);
            }
            let rest = &text[stopped..];
            return match stage.pattern.by_blocks(rest) {
                Some(blocks) => {
                    self.encode_unit_by_blocks(model, blocks, rest, words, mapped, ids, cache)
                }
                None => {
                    self.encode_single_stage::<false>(model, stage, rest, words, mapped, ids, cache)
                }
            };
        }
        if gaps && cursor < text.len() {
            if let Err(declined) =
                self.tokenize_piece_at_folded(model, text, cursor..text.len(), mapped, ids, cache)
            {
                fallback = Some(declined);
            }
        }
        fallback.map_or(Ok(()), Err)
    }

    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn encode_single_stage_by_blocks<const CASED: bool>(
        &self,
        model: Option<&ModelWrapper>,
        blocks: pattern::ByBlocks<'_, CASED>,
        text: &str,
        words: bool,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        #[cfg(test)]
        let _walk = Walks::enter(Walks::UNCASED_BLOCKS + usize::from(CASED));
        let mut fallback = None;
        blocks.for_each_match(
            text,
            words,
            #[inline(always)]
            |start, end| {
                if let Err(declined) =
                    self.tokenize_piece_at_by::<CASED>(model, text, start..end, mapped, ids, cache)
                {
                    fallback = Some(declined);
                }
            },
        );
        fallback.map_or(Ok(()), Err)
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn encode_unit_by_blocks<const CASED: bool>(
        &self,
        model: Option<&ModelWrapper>,
        blocks: pattern::ByBlocks<'_, CASED>,
        text: &str,
        words: bool,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        if cache.packed.slots() > ASK_AHEAD_SLOTS {
            self.encode_single_stage_asked_ahead(model, blocks, text, words, mapped, ids, cache)
        } else {
            self.encode_single_stage_by_blocks(model, blocks, text, words, mapped, ids, cache)
        }
    }

    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn encode_single_stage_asked_ahead<const CASED: bool>(
        &self,
        model: Option<&ModelWrapper>,
        blocks: pattern::ByBlocks<'_, CASED>,
        text: &str,
        words: bool,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        #[cfg(test)]
        let _walk = Walks::enter(Walks::UNCASED_ASKED_AHEAD + usize::from(CASED));
        let mut fallback = None;
        let bytes = text.as_bytes();
        let mut held = [Asked {
            start: 0,
            end: 0,
            key: None,
            hash: 0,
        }; ASK_AHEAD];
        let mut count = 0usize;
        blocks.for_each_match(
            text,
            words,
            #[inline(always)]
            |start, end| {
                let key = if CASED {
                    ShortPieceKey::at(bytes, start, end)
                } else {
                    ShortPieceKey::at_folded(bytes, start, end)
                };
                // A piece without a key holds hash 0: its touch reads the
                // table's first lines again, cheaper than a test a piece.
                let hash = key.map_or(0, ShortPieceTable::hash_of);
                held[count] = Asked {
                    start,
                    end,
                    key,
                    hash,
                };
                count += 1;
                if count == ASK_AHEAD {
                    count = 0;
                    if let Err(declined) = self.answer_asked(model, text, &held, mapped, ids, cache)
                    {
                        fallback = Some(declined);
                    }
                }
            },
        );
        if count != 0 {
            let tail = self.answer_asked(model, text, &held[..count], mapped, ids, cache);
            fallback = tail.err().or(fallback);
        }
        fallback.map_or(Ok(()), Err)
    }

    /// The touches go before the probes, with nothing between them, so that the far lines of all
    /// the pieces are in flight together.
    #[inline(never)]
    fn answer_asked(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        pieces: &[Asked],
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let bytes = text.as_bytes();
        let mut touched = 0u8;
        for piece in pieces {
            touched ^= cache.packed.touch_hashed(piece.hash);
        }
        std::hint::black_box(touched);
        let mut fallback = None;
        for piece in pieces {
            let vacancy = match piece.key {
                Some(key) => match cache.packed.lookup_hashed(key, piece.hash, ids) {
                    None => continue,
                    Some(vacancy) if self.seeded(vacancy, ids, cache) => continue,
                    vacancy => vacancy,
                },
                None => None,
            };
            let piece = &bytes[piece.start..piece.end];
            if let Err(declined) =
                self.tokenize_piece_slow(model, piece, vacancy, mapped, ids, cache)
            {
                fallback = Some(declined);
            }
        }
        fallback.map_or(Ok(()), Err)
    }

    #[inline(always)]
    fn tokenize_piece_at(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let vacancy = match ShortPieceKey::at(text.as_bytes(), piece.start, piece.end) {
            Some(key) => match cache.packed.lookup(key, ids) {
                None => return Ok(()),
                Some(vacancy) if self.seeded(vacancy, ids, cache) => return Ok(()),
                vacancy => vacancy,
            },
            None => None,
        };
        self.tokenize_piece_slow(model, &text.as_bytes()[piece], vacancy, mapped, ids, cache)
    }

    #[inline(always)]
    fn tokenize_piece_at_by<const CASED: bool>(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        if CASED {
            self.tokenize_piece_in_place_cased(model, text, piece, mapped, ids, cache)
        } else {
            self.tokenize_piece_at_folded(model, text, piece, mapped, ids, cache)
        }
    }

    #[inline(always)]
    fn tokenize_piece_in_place_cased(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let bytes = text.as_bytes();
        match ShortPieceKey::in_window(bytes, piece.start, piece.end) {
            Some(key) => match cache.packed.lookup_inline_slot(key, ids) {
                Ok(()) => Ok(()),
                Err(short_pieces::InlineMiss::Vacant(vacancy))
                    if self.seeded(vacancy, ids, cache) =>
                {
                    Ok(())
                }
                Err(miss) => {
                    self.tokenize_cased_miss(model, text, piece, Some(miss), mapped, ids, cache)
                }
            },
            None if piece.len() > SHORT_PIECE_MAX_BYTES => {
                #[cfg(test)]
                Walks::count_in_window_long();
                self.tokenize_piece_slow(model, &bytes[piece], None, mapped, ids, cache)
            }
            None => {
                #[cfg(test)]
                Walks::count_in_window_edge();
                self.tokenize_cased_miss(model, text, piece, None, mapped, ids, cache)
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn tokenize_cased_miss(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        miss: Option<short_pieces::InlineMiss>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        match miss {
            Some(short_pieces::InlineMiss::Spill(slot)) => {
                cache.packed.append_spill_at(slot, ids);
                Ok(())
            }
            Some(short_pieces::InlineMiss::Vacant(vacancy)) => self.tokenize_piece_slow(
                model,
                &text.as_bytes()[piece],
                Some(vacancy),
                mapped,
                ids,
                cache,
            ),
            None => self.tokenize_piece_at(model, text, piece, mapped, ids, cache),
        }
    }

    #[inline(always)]
    fn tokenize_piece_at_folded(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let vacancy = match ShortPieceKey::at_folded(text.as_bytes(), piece.start, piece.end) {
            Some(key) => match cache.packed.lookup_folded(key, ids) {
                None => return Ok(()),
                Some(vacancy) if self.seeded(vacancy, ids, cache) => return Ok(()),
                vacancy => vacancy,
            },
            None => None,
        };
        self.tokenize_piece_slow(model, &text.as_bytes()[piece], vacancy, mapped, ids, cache)
    }

    #[inline(always)]
    fn tokenize_piece_in_place(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let bytes = text.as_bytes();
        match ShortPieceKey::in_window(bytes, piece.start, piece.end) {
            Some(key) => match cache.packed.lookup_inline(key, ids) {
                Ok(()) => Ok(()),
                Err(Some(vacancy)) if self.seeded(vacancy, ids, cache) => Ok(()),
                Err(missed) => {
                    let unseeded = missed.is_some();
                    self.tokenize_missed_piece(model, text, piece, unseeded, mapped, ids, cache)
                }
            },
            None if piece.len() > SHORT_PIECE_MAX_BYTES => {
                self.tokenize_piece_slow(model, &bytes[piece], None, mapped, ids, cache)
            }
            None => self.tokenize_missed_piece(model, text, piece, false, mapped, ids, cache),
        }
    }

    #[inline(always)]
    fn tokenize_piece_in_place_split(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let bytes = text.as_bytes();
        match ShortPieceKey::in_window_split(bytes, piece.start, piece.end) {
            WindowKey::Hit(key) => match cache.packed.lookup_inline(key, ids) {
                Ok(()) => Ok(()),
                Err(Some(vacancy)) if self.seeded(vacancy, ids, cache) => Ok(()),
                Err(missed) => {
                    let unseeded = missed.is_some();
                    self.tokenize_missed_piece(model, text, piece, unseeded, mapped, ids, cache)
                }
            },
            WindowKey::Long => {
                self.tokenize_piece_slow(model, &bytes[piece], None, mapped, ids, cache)
            }
            WindowKey::Edge => {
                self.tokenize_missed_piece(model, text, piece, false, mapped, ids, cache)
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn tokenize_missed_piece(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        unseeded: bool,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        if !unseeded {
            return self.tokenize_piece_at(model, text, piece, mapped, ids, cache);
        }
        let bytes = text.as_bytes();
        let vacancy = ShortPieceKey::at(bytes, piece.start, piece.end)
            .and_then(|key| cache.packed.probe(key).err());
        self.tokenize_piece_slow(model, &bytes[piece], vacancy, mapped, ids, cache)
    }

    #[cold]
    #[inline(never)]
    fn tokenize_gap(
        &self,
        model: Option<&ModelWrapper>,
        text: &str,
        piece: Range<usize>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        self.tokenize_piece_at(model, text, piece, mapped, ids, cache)
    }

    #[cold]
    #[inline(never)]
    fn waits(
        &self,
        vacancy: Vacancy,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
        near: bool,
    ) -> bool {
        let close = near || cache.shares;
        if !close && cache.waiting.is_empty() {
            return false;
        }
        let at = ids.len();
        cache.waiting.push(Waiting { vacancy, at });
        ids.push(0);
        if !close || cache.waiting.len() >= WAITING_PIECES {
            self.answer_waiting(ids, cache);
        }
        true
    }

    /// `std::hint::black_box` keeps the touch loop; if not honoured, the pieces are answered one by
    /// one with the same ids.
    #[cold]
    #[inline(never)]
    fn answer_waiting(&self, ids: &mut Vec<u32>, cache: &mut PieceCache) {
        let waiting = std::mem::take(&mut cache.waiting);
        let mut answer = std::mem::take(&mut cache.answer);
        let learned = cache.shares.then(|| self.learned_pieces());
        if waiting.len() > 1 {
            let mut touched = 0u8;
            for piece in &waiting {
                touched ^= self.seed.touch(piece.vacancy.key());
            }
            if let Some(learned) = learned {
                for piece in &waiting {
                    touched ^= learned.touch(piece.vacancy.key());
                }
            }
            std::hint::black_box(touched);
        }
        let mut late = [(0usize, 0usize); WAITING_PIECES];
        let mut late_len = 0;
        let (mut asked, mut of_use) = (0u32, 0u32);
        let batch_fits = cache.batch_fits(cache.share, waiting.len());
        answer.clear();
        for piece in waiting.iter().rev() {
            debug_assert!(
                !batch_fits || !cache.short_full(cache.share),
                "batch_fits promised the count-bounded tiers stay under the share for the whole batch"
            );
            let key = piece.vacancy.key();
            let mut one = None;
            let from = answer.len();
            let mut fresh_vacancy = None;
            let mut need_reprobe = cache.answered_clears != cache.clears;
            if !need_reprobe {
                match cache.packed.vacancy_state(&piece.vacancy) {
                    short_pieces::VacancyState::Hit(entry) => {
                        one = cache.packed.one_or_append(entry, &mut answer);
                    }
                    short_pieces::VacancyState::Empty => {
                        if let Ok(entry) = self.seed.probe(key) {
                            one = self.seed.one_or_append(entry, &mut answer);
                            if (!batch_fits && cache.short_full(cache.share))
                                || !cache.packed.keep_empty(piece.vacancy, entry)
                            {
                                answer.extend(one);
                                self.remember_seeded(piece.vacancy, from, &answer, cache);
                                if one.is_some() {
                                    answer.truncate(from);
                                }
                            }
                        } else {
                            std::hint::cold_path();
                            fresh_vacancy = Some(piece.vacancy);
                        }
                    }
                    short_pieces::VacancyState::Other => need_reprobe = true,
                }
            }
            if need_reprobe {
                std::hint::cold_path();
                let hash = ShortPieceTable::hash_of(key);
                match cache.packed.probe_hashed(key, hash) {
                    Ok(entry) => one = cache.packed.one_or_append(entry, &mut answer),
                    Err(fresh) => {
                        if let Ok(entry) = self.seed.probe_hashed(key, hash) {
                            one = self.keep_answer(
                                &self.seed,
                                entry,
                                &fresh,
                                from,
                                &mut answer,
                                cache,
                            );
                        } else {
                            fresh_vacancy = Some(fresh);
                        }
                    }
                }
            }
            if let Some(fresh) = fresh_vacancy {
                std::hint::cold_path();
                let mut answered_from_learned = false;
                if let Some(learned) = learned {
                    // This read ends with the block, before `learned.learn` takes the write lock: a
                    // writer needs the part to itself, and its `try_write` would skip the piece
                    // silently otherwise.
                    let part = learned.read(key);
                    let held = part
                        .as_deref()
                        .and_then(|table| Some((table, table.probe(key).ok()?)));
                    asked += 1;
                    if let Some((table, entry)) = held {
                        one = self.keep_answer(table, entry, &fresh, from, &mut answer, cache);
                        of_use += 1;
                        answered_from_learned = true;
                    }
                }
                if !answered_from_learned {
                    let (bytes, len) = key.bytes();
                    let piece = &bytes[..len];
                    debug_assert!(
                        self.misses_wait || self.chars.is_some(),
                        "every short piece is merged"
                    );
                    if let Some(chars) = &self.chars {
                        chars.merge_raw_bytes(piece, &mut cache.symbols, &mut answer);
                    } else if let Some(table) = &self.merges {
                        if piece.is_ascii() || !table.merge_preformed(piece, &mut answer) {
                            table.merge(piece, &mut answer);
                        }
                    }
                    if batch_fits {
                        cache.packed.insert_at(fresh, &answer[from..], cache.share);
                    } else {
                        self.remember_piece(piece, Some(fresh), from, &answer, cache);
                    }
                    if let Some(learned) = learned {
                        learned.learn(key, &answer[from..]);
                    }
                }
            }
            match one {
                Some(id) => ids[piece.at] = id,
                None if answer.len() == from => {
                    ids.remove(piece.at);
                    for (at, _) in &mut late[..late_len] {
                        *at -= 1;
                    }
                }
                None => {
                    late[late_len] = (piece.at, from);
                    late_len += 1;
                }
            }
        }
        let mut rest = ids.len();
        let mut to = rest + answer.len() - late_len;
        ids.resize(to, 0);
        for index in 0..late_len {
            let (at, from) = late[index];
            let end = if index + 1 < late_len {
                late[index + 1].1
            } else {
                answer.len()
            };
            let behind = rest - at - 1;
            if to != rest {
                ids.copy_within(at + 1..rest, to - behind);
            }
            to -= behind + (end - from);
            ids[to..to + end - from].copy_from_slice(&answer[from..end]);
            rest = at;
        }
        cache.waiting = waiting;
        cache.waiting.clear();
        cache.answered_clears = cache.clears;
        cache.answer = answer;
        if learned.is_some() {
            cache.judge_asks(asked, of_use);
        }
    }

    #[inline(always)]
    fn keep_answer(
        &self,
        table: &ShortPieceTable,
        entry: &Entry,
        vacancy: &Vacancy,
        from: usize,
        answer: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Option<u32> {
        let one = table.one_or_append(entry, answer);
        if cache.short_full(cache.share) || !cache.packed.keep(*vacancy, entry) {
            answer.extend(one);
            self.remember_seeded(*vacancy, from, answer, cache);
            if one.is_some() {
                answer.truncate(from);
            }
        }
        one
    }

    #[inline(always)]
    fn answer_rest(&self, ids: &mut Vec<u32>, cache: &mut PieceCache) {
        if !cache.waiting.is_empty() {
            self.answer_waiting(ids, cache);
        }
    }

    #[cold]
    #[inline(never)]
    fn seeded(&self, vacancy: Vacancy, ids: &mut Vec<u32>, cache: &mut PieceCache) -> bool {
        if (cache.packed.slots() <= THREAD_BACKING_SLOTS || cache.shares) && self.misses_wait {
            let at = ids.len();
            let near = at.wrapping_sub(cache.last_miss) <= WAITING_GAP;
            cache.last_miss = at;
            if near
                && cache.waiting.len() < cache.waiting.capacity()
                && cache.waiting.len() + 1 < WAITING_PIECES
                && at < ids.capacity()
            {
                cache.waiting.push(Waiting { vacancy, at });
                ids.push(0);
                return true;
            }
            if self.waits(vacancy, ids, cache, near) {
                return true;
            }
        }
        self.seeded_alone(vacancy, ids, cache)
    }

    #[cold]
    #[inline(never)]
    fn seeded_raw(&self, vacancy: Vacancy, ids: &mut Vec<u32>, cache: &mut PieceCache) -> bool {
        if cache.packed.slots() <= THREAD_BACKING_SLOTS && self.seed.slots() > NEAR_SEED_SLOTS {
            let at = ids.len();
            let near = at.wrapping_sub(cache.last_miss) <= WAITING_GAP;
            cache.last_miss = at;
            if self.waits(vacancy, ids, cache, near) {
                return true;
            }
        }
        self.seeded_alone(vacancy, ids, cache)
    }

    #[inline(always)]
    fn seeded_alone(&self, vacancy: Vacancy, ids: &mut Vec<u32>, cache: &mut PieceCache) -> bool {
        let Ok(entry) = self.seed.probe(vacancy.key()) else {
            return false;
        };
        let kept = !cache.short_full(cache.share) && cache.packed.keep(vacancy, entry);
        let start = ids.len();
        self.seed.append(entry, ids);
        if !kept {
            self.remember_seeded(vacancy, start, ids, cache);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn remember_seeded(&self, vacancy: Vacancy, start: usize, ids: &[u32], cache: &mut PieceCache) {
        self.remember_piece(&[], Some(vacancy), start, ids, cache);
    }

    #[inline(never)]
    fn tokenize_piece_slow(
        &self,
        model: Option<&ModelWrapper>,
        bytes: &[u8],
        vacancy: Option<Vacancy>,
        mapped: &mut String,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<(), Fallback> {
        let cacheable = bytes.len() <= LONG_PIECE_MAX_BYTES;
        let wide = match vacancy {
            None => WideKey::of(bytes),
            Some(_) => None,
        };
        if wide.is_some_and(|key| cache.wide.ids_into(key, ids)) {
            return Ok(());
        }
        if vacancy.is_none() && cacheable && (wide.is_none() || !cache.short.is_empty()) {
            if let Some(found) = cache.get(bytes) {
                ids.extend_from_slice(found);
                return Ok(());
            }
        }
        let start = ids.len();
        debug_assert!(
            self.chars.is_none(),
            "a sentencepiece piece takes tokenize_raw_piece_slow"
        );
        if let Some(table) = self
            .merges
            .as_ref()
            .filter(|table| !table.lacks_a_token_for(bytes))
        {
            // Under `ignore_merges` a piece that is an entry is that entry: the model's map is
            // asked when the piece can be one.
            let whole = if table.ignore_merges
                && self.may_be_entry(vacancy.map(|vacancy| vacancy.key()), bytes)
            {
                model.and_then(|model| model.token_to_id(self.mapped(bytes, mapped)))
            } else {
                None
            };
            match whole {
                Some(id) => ids.push(id),
                None => {
                    if cache.unit_ascii || !table.merge_preformed(bytes, ids) {
                        table.merge(bytes, ids);
                    }
                }
            }
        } else {
            match model.map(|model| model.tokenize(self.mapped(bytes, mapped))) {
                Some(Ok(tokens)) => ids.extend(tokens.iter().map(|token| token.id)),
                Some(Err(_)) | None => return Err(Fallback::PieceDeclined),
            }
        }
        self.remember_piece(bytes, vacancy, start, ids, cache);
        Ok(())
    }

    #[inline(always)]
    fn remember_piece(
        &self,
        piece: &[u8],
        vacancy: Option<Vacancy>,
        start: usize,
        ids: &[u32],
        cache: &mut PieceCache,
    ) {
        if let Some(vacancy) = vacancy {
            let share = cache.share;
            if cache.short_full(share) {
                // The vacancy named a slot of the table as it was: the cleared
                // table is probed again.
                cache.clear_short(share);
                cache.packed.insert(vacancy.key(), &ids[start..], share);
            } else {
                cache.packed.insert_at(vacancy, &ids[start..], share);
            }
        } else if piece.len() <= CACHED_PIECE_MAX_BYTES {
            let share = cache.share;
            if cache.short_full(share) {
                cache.clear_short(share);
            }
            let kept =
                WideKey::of(piece).is_some_and(|key| cache.wide.insert(key, &ids[start..], share));
            if !kept {
                cache.short.insert(piece.into(), ids[start..].into());
            }
        } else if piece.len() <= LONG_PIECE_MAX_BYTES {
            let entry = LONG_PIECE_ENTRY_BYTES + piece.len() + size_of_val(&ids[start..]);
            let share = self.long_piece_bytes_share();
            if entry <= share {
                if cache.long_bytes + entry > share {
                    cache.clear_long_within(share);
                }
                cache.long_bytes += entry;
                cache.long.insert(piece.into(), ids[start..].into());
            }
        }
    }

    #[inline(never)]
    fn encode_sentencepiece(
        &self,
        chars: &CharSymbols,
        text: &str,
        marker: bool,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) {
        const LONG_UNIT_BYTES: usize = 256;
        if text.len() >= LONG_UNIT_BYTES
            && self.encode_long_sentencepiece_unit(chars, text, marker, ids, cache)
        {
            return;
        }
        let bytes = text.as_bytes();
        // A text that starts with a space or a marker has its marker already,
        // unless the normalizer prepends one regardless.
        let mut leading = marker
            && (chars.prepends_to_a_marked_text()
                || !(text.starts_with(' ') || text.starts_with(WORD_MARKER)));
        if leading && chars.cuts_at(&[b' ', bytes[0]], 1) {
            self.tokenize_leading_piece(chars, "", ids, cache);
            leading = false;
        }
        chars.pieces(
            bytes,
            #[inline(always)]
            |start, end| {
                if leading {
                    leading = false;
                    self.tokenize_leading_piece(chars, &text[start..end], ids, cache);
                } else {
                    let key = ShortPieceKey::at(bytes, start, end);
                    self.tokenize_keyed_raw_piece(chars, key, text, start..end, ids, cache);
                }
            },
        );
    }

    #[inline(never)]
    fn encode_long_sentencepiece_unit(
        &self,
        chars: &CharSymbols,
        text: &str,
        marker: bool,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> bool {
        const FIRST_CUT_BYTES: usize = 32;
        let bytes = text.as_bytes();
        let mut rest = text;
        if marker
            && (chars.prepends_to_a_marked_text()
                || !(text.starts_with(' ') || text.starts_with(WORD_MARKER)))
        {
            let first = if chars.cuts_at(&[b' ', bytes[0]], 1) {
                0
            } else {
                let near = FIRST_CUT_BYTES.min(bytes.len());
                match (1..near).find(|&p| chars.cuts_at(bytes, p)) {
                    Some(first) => first,
                    None => return false,
                }
            };
            self.tokenize_leading_piece(chars, &text[..first], ids, cache);
            rest = &text[first..];
        }
        chars.pieces(
            rest.as_bytes(),
            #[inline(always)]
            |start, end| self.tokenize_raw_piece(chars, rest, start..end, ids, cache),
        );
        true
    }

    #[inline(always)]
    fn tokenize_raw_piece(
        &self,
        chars: &CharSymbols,
        text: &str,
        piece: Range<usize>,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) {
        let key = match ShortPieceKey::in_window(text.as_bytes(), piece.start, piece.end) {
            None if piece.len() <= SHORT_PIECE_MAX_BYTES => {
                return self.tokenize_raw_piece_off_loop(chars, text, piece, ids, cache)
            }
            key => key,
        };
        self.tokenize_keyed_raw_piece(chars, key, text, piece, ids, cache);
    }

    #[cold]
    #[inline(never)]
    fn tokenize_raw_piece_off_loop(
        &self,
        chars: &CharSymbols,
        text: &str,
        piece: Range<usize>,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) {
        let key = ShortPieceKey::of(&text.as_bytes()[piece.clone()]);
        self.tokenize_keyed_raw_piece(chars, key, text, piece, ids, cache);
    }

    #[inline(always)]
    fn tokenize_keyed_raw_piece(
        &self,
        chars: &CharSymbols,
        key: Option<ShortPieceKey>,
        text: &str,
        piece: Range<usize>,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) {
        let vacancy = match key {
            Some(key) => match cache.packed.lookup(key, ids) {
                None => return,
                Some(vacancy) if self.seeded_raw(vacancy, ids, cache) => return,
                vacancy => vacancy,
            },
            None => None,
        };
        self.tokenize_raw_piece_slow(chars, &text[piece], vacancy, ids, cache);
    }

    #[inline(never)]
    fn tokenize_leading_piece(
        &self,
        chars: &CharSymbols,
        piece: &str,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) {
        let mut spaced = String::with_capacity(piece.len() + 1);
        spaced.push(' ');
        spaced.push_str(piece);
        let vacancy = match ShortPieceKey::of(spaced.as_bytes()) {
            Some(key) => match cache.packed.lookup(key, ids) {
                None => return,
                Some(vacancy) if self.seeded_raw(vacancy, ids, cache) => return,
                vacancy => vacancy,
            },
            None => None,
        };
        self.tokenize_raw_piece_slow(chars, &spaced, vacancy, ids, cache);
    }

    #[inline(never)]
    fn tokenize_raw_piece_slow(
        &self,
        chars: &CharSymbols,
        raw: &str,
        vacancy: Option<Vacancy>,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) {
        let bytes = raw.as_bytes();
        if vacancy.is_none() && WideKey::of(bytes).is_some_and(|key| cache.wide.ids_into(key, ids))
        {
            return;
        }
        if vacancy.is_none() && bytes.len() <= LONG_PIECE_MAX_BYTES {
            if let Some(found) = cache.get(bytes) {
                ids.extend_from_slice(found);
                return;
            }
        }
        let start = ids.len();
        chars.merge_raw(raw, &mut cache.symbols, ids);
        self.remember_piece(bytes, vacancy, start, ids, cache);
    }

    fn thread_piece_cache(&self) -> &RefCell<PieceCache> {
        self.piece_cache.get_or(|| {
            self.threads.fetch_add(1, Ordering::Relaxed);
            if rayon::current_thread_index().is_none() {
                self.callers.fetch_add(1, Ordering::Relaxed);
            }
            RefCell::new(PieceCache::with_share(self.piece_cache_share()))
        })
    }

    /// Waiting pieces left by a call that ended on a declined piece or unwound are dropped: their
    /// holes stood in ids that are gone.
    fn piece_cache_for_call(&self) -> RefMut<'_, PieceCache> {
        let mut cache = self.thread_piece_cache().borrow_mut();
        let share = self.piece_cache_share();
        cache.shares =
            cache.clears > 0 && self.enough_callers() && cache.short_entries() >= cache.asks_from;
        cache.share = share;
        cache.waiting.clear();
        let slots = ShortPieceTable::slots_for(share);
        if cache.counted_entries(share) > share
            || cache.packed_slots() > slots
            || cache.wide_slots() > WidePieceTable::slots_for(share)
            || cache.map_capacity() > 2 * share
        {
            cache.clear_short(share);
        }
        let long_share = self.long_piece_bytes_share();
        if cache.long_held_bytes() > 4 * long_share {
            cache.remake_long();
        }
        cache
    }

    fn piece_cache_for_text(&self, bytes: usize) -> RefMut<'_, PieceCache> {
        let mut cache = self.piece_cache_for_call();
        if cache.calls_to_read > 0 {
            cache.calls_to_read = if bytes >= READ_AT_ONCE_BYTES {
                0
            } else {
                cache.calls_to_read - 1
            };
            if cache.calls_to_read == 0 && !self.load_read_holds(Instant::now()) {
                if let Some(merges) = &self.merges {
                    merges.read_through();
                }
            }
        }
        cache
    }

    fn load_read_holds(&self, now: Instant) -> bool {
        self.load_read.get().is_some_and(|&(loader, read_at)| {
            loader == std::thread::current().id() && now.duration_since(read_at) < LOAD_READ_HOLDS
        })
    }

    fn may_be_entry(&self, key: Option<ShortPieceKey>, bytes: &[u8]) -> bool {
        match key {
            Some(_) => !self.seed_covers_short_entries,
            None => self
                .long_entries
                .as_ref()
                .is_none_or(|filter| filter.may_hold(bytes)),
        }
    }

    fn mapped<'m>(&self, bytes: &[u8], mapped: &'m mut String) -> &'m str {
        mapped.clear();
        mapped.extend(bytes.iter().map(|&b| self.alphabet[usize::from(b)]));
        mapped
    }

    fn piece_cache_share(&self) -> usize {
        let threads = self.threads.load(Ordering::Relaxed).max(1);
        let share = (PIECE_CACHE_TOTAL_CAPACITY / threads).clamp(1, PIECE_CACHE_CAPACITY);
        if self.enough_callers() {
            (share / GROWN_SHARE_PART).max(1)
        } else {
            share
        }
    }

    fn enough_callers(&self) -> bool {
        self.misses_wait && self.callers.load(Ordering::Relaxed) >= LEARNED_FROM_THREADS
    }

    fn learned_pieces(&self) -> &LearnedPieces {
        self.learned.get_or_init(|| {
            let threads = self.threads.load(Ordering::Relaxed).max(1);
            LearnedPieces::for_entries(2 * self.piece_cache_share() * threads)
        })
    }

    fn long_piece_bytes_share(&self) -> usize {
        (LONG_PIECE_BYTES_TOTAL / self.threads.load(Ordering::Relaxed).max(1))
            .min(LONG_PIECE_BYTES_CAPACITY)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::byte_level_tokenizer_without_0x7f;
