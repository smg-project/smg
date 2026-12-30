//! The merges of a byte-level BPE vocabulary as a pair-rank table, and the merge of one piece over
//! it, run on a piece-cache miss in place of the model's own `tokenize`.

use std::{
    borrow::{Borrow, Cow},
    cmp::Reverse,
    collections::BinaryHeap,
    hash::Hash,
};

use rustc_hash::FxHashMap;
use serde::Deserialize;
use tokenizers::{
    models::{bpe::BPE, ModelWrapper},
    Model,
};

use crate::{
    encode_path::Declined,
    tiktoken::MAX_BYTE_LEVEL_TABLE_IDS,
    word_cache::{entries_of, Listing, ModelView, ReadBpe},
};

mod preformed;
mod serialized;

use preformed::{char_len, code_point, is_continuation, Preformed, Raws, NO_CHAR};

const BUCKET: usize = 4;
const SHORT_PIECE_SYMBOLS: usize = 128;
const SHORT_PIECE_MEDIUM: usize = 64;
const SHORT_PIECE_SMALL: usize = 32;
const SHORT_PIECE_FLAT: usize = 25;
const SHORT_PIECE_TINY: usize = 16;
const SHORT_PIECE_MICRO: usize = 8;
/// Bits of a position in a short merge's key `merge << SHORT_KEY_BITS | position`; a table gives
/// one rank one product, so a minimum is the least rank, among repeats the leftmost, and carries
/// the product.
const SHORT_KEY_BITS: u32 = SHORT_PIECE_SYMBOLS.trailing_zeros();
const SHORT_KEY_MASK: u32 = (1 << SHORT_KEY_BITS) - 1;
const NO_KEY: u64 = u64::MAX;
/// The least key that reads as no merge: the top bit, which [`Merge::NONE`]
/// keeps under the shift and no merge's rank reaches (see [`MAX_RANKS`]).
const NO_MERGE: u64 = 1 << (u64::BITS - 1);
/// Ranks a short merge's key carries with its top bit clear; a model with
/// more merges declines the table (a vocabulary has some hundred thousand).
const MAX_RANKS: usize = 1 << (u32::BITS - 1 - SHORT_KEY_BITS);
const _: () = assert!(
    (((MAX_RANKS as u64 - 2) << 32 | u32::MAX as u64) << SHORT_KEY_BITS | SHORT_KEY_MASK as u64)
        < NO_MERGE
);
const NO_RANK: u32 = u32::MAX;
/// The id of a byte without a token; on the byte-level path a piece that holds it is the model's to
/// merge.
const NO_BYTE_TOKEN: u32 = u32::MAX;
const PAIR_FILTER_BITS_PER_MERGE: usize = 8;
const PAIR_FILTER_MIN_WORDS: usize = 1024;
/// Not the buckets' multiplier, so that two pairs sharing a bucket do not share a filter word.
const PAIR_FILTER_MULTIPLIER: u64 = 0xD6E8_FEB8_6659_FD93;
const HOT_SIDE_BITS: u32 = 9;
const HOT_SIDE: u32 = 1 << HOT_SIDE_BITS;
/// Past every 32-bit id, so that no pair reaches the window (the base is 64 bits for it).
const NO_HOT_BASE: u64 = 1 << 32;
pub(super) const WHOLE_SAMPLE: usize = 32;
pub(super) const WHOLE_SAMPLE_BUILT: usize = 24;
pub(super) const WHOLE_STEP: usize = 4096;
pub(super) const WHOLE_SHARE: usize = 4;
/// An empty entry of the pair table; no pair of ids has this key.
const EMPTY_KEY: u64 = u64::MAX;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Merge(u64);

impl Merge {
    const NONE: Self = Self(u64::MAX);

    fn new(rank: u32, product: u32) -> Self {
        Self(u64::from(rank) << 32 | u64::from(product))
    }

    #[inline(always)]
    fn rank(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline(always)]
    fn product(self) -> u32 {
        self.0 as u32
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    key: u64,
    merge: Merge,
}

impl Entry {
    const EMPTY: Self = Self {
        key: EMPTY_KEY,
        merge: Merge::NONE,
    };
}

/// The alignment is explicit: a boxed slice of entries is aligned only to an entry, and an
/// allocator returning blocks sixteen bytes past a line would make every bucket span two.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Bucket([Entry; BUCKET]);

const _: () = assert!(size_of::<Entry>() == 16);
const _: () = assert!(size_of::<Bucket>() == 64);

impl Bucket {
    const EMPTY: Self = Self([Entry::EMPTY; BUCKET]);
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ByteTokens {
    Alphabet,
    Hex,
}

pub(super) struct MergeTable {
    byte_ids: [u32; 256],
    missing: Option<Box<[bool; 256]>>,
    /// The only place a pair within the window is recorded; empty for a table whose pieces start
    /// from character symbols ([`ByteTokens::Hex`]).
    hot: Box<[Merge]>,
    hot_base: u64,
    buckets: Box<[Bucket]>,
    pair_filter: Box<[u64]>,
    pair_filter_shift: u32,
    merges: usize,
    preformed: Box<Preformed>,
    /// The model's `ignore_merges`: a piece that is a token is that token,
    /// looked up before any merge (by the caller, in the model's vocabulary).
    pub(super) ignore_merges: bool,
    #[cfg(test)]
    pub(super) reads: super::AtomicUsize,
    #[cfg(test)]
    pub(super) walks: super::AtomicUsize,
}

pub(super) struct WholeTokens(Box<[u64]>);

impl WholeTokens {
    #[inline]
    pub(super) fn holds(&self, id: u32) -> bool {
        self.0
            .get(id as usize / 64)
            .is_some_and(|word| word >> (id % 64) & 1 != 0)
    }
}

#[derive(Deserialize)]
#[serde(transparent)]
struct SerializedMerges<'a>(#[serde(borrow)] Vec<(Cow<'a, str>, Cow<'a, str>)>);

impl MergeTable {
    pub(super) fn from_model<M: Model + ModelView>(
        view: &M,
        tokens: ByteTokens,
        read: Option<&ReadBpe>,
    ) -> Result<Self, Declined> {
        let model = view.wrapper();
        let ModelWrapper::BPE(bpe) = model else {
            return Err(Declined::from("the model is not BPE"));
        };
        if bpe.dropout.is_some_and(|dropout| dropout > 0.0) {
            return Err(Declined::from("the model merges with dropout"));
        }
        let marks = |mark: &Option<String>| mark.as_deref().is_some_and(|mark| !mark.is_empty());
        if marks(&bpe.continuing_subword_prefix) || marks(&bpe.end_of_word_suffix) {
            return Err(Declined::from(
                "the model marks subwords with a prefix or a suffix",
            ));
        }
        let mut byte_ids = [0u32; 256];
        let mut missing: Option<Box<[bool; 256]>> = None;
        let mut utf8 = [0u8; 4];
        for (byte, alphabet) in super::bytes_char().into_iter().enumerate() {
            let spelling = match tokens {
                ByteTokens::Alphabet => Cow::Borrowed(&*alphabet.encode_utf8(&mut utf8)),
                ByteTokens::Hex => Cow::Owned(format!("<0x{byte:02X}>")),
            };
            byte_ids[byte] = match view.token_to_id(&spelling) {
                Some(id) => id,
                None => {
                    missing.get_or_insert_with(|| Box::new([false; 256]))[byte] = true;
                    NO_BYTE_TOKEN
                }
            };
        }
        let from_model;
        let read_pairs = read.map(|read| read.pairs.get());
        let merges: &[[u32; 3]] = match read_pairs.as_deref().and_then(Option::as_deref) {
            Some(pairs) => pairs,
            None => {
                from_model = Self::merges_of(model, bpe)?;
                &from_model
            }
        };
        if merges.len() >= MAX_RANKS {
            return Err(Declined::from(
                "more merges than a short merge's keys carry",
            ));
        }
        let mut table = Self::with_capacity(
            merges.len(),
            bpe.ignore_merges,
            tokens == ByteTokens::Alphabet,
        );
        table.byte_ids = byte_ids;
        table.missing = missing;
        if tokens == ByteTokens::Alphabet {
            table.hot_base = u64::from(
                byte_ids
                    .iter()
                    .copied()
                    .filter(|&id| id != NO_BYTE_TOKEN)
                    .min()
                    .unwrap_or(0),
            );
        }
        let mut pairs = Vec::with_capacity(merges.len());
        for (rank, &[a, b, new_id]) in merges.iter().enumerate() {
            let rank = u32::try_from(rank)
                .ok()
                .filter(|&rank| rank != NO_RANK)
                .ok_or_else(|| Declined::from("more merges than the table ranks"))?;
            table.insert(a, b, Merge::new(rank, new_id));
            pairs.push((rank, a, b));
        }
        if tokens == ByteTokens::Alphabet {
            let ids_end = pairs
                .iter()
                .map(|&(_, a, b)| a.max(b) as usize + 1)
                .max()
                .unwrap_or(0);
            let mut min_operand = vec![NO_RANK; ids_end];
            for &(rank, a, b) in &pairs {
                min_operand[a as usize] = min_operand[a as usize].min(rank);
                min_operand[b as usize] = min_operand[b as usize].min(rank);
            }
            let alphabet = super::bytes_char();
            let mut byte_of =
                vec![None; alphabet.iter().map(|&c| c as usize).max().unwrap_or(0) + 1];
            for (byte, &c) in alphabet.iter().enumerate() {
                byte_of[c as usize] = Some(byte as u8);
            }
            let entries = entries_of(bpe, read);
            let listed = read
                .and_then(|read| read.tokens.as_deref())
                .map_or(0, Listing::bytes);
            let mut raws = Raws::for_tokens(entries.size_hint().1.unwrap_or_default(), listed);
            for (id, token) in entries {
                let token: &str = token.as_ref();
                let raw = token
                    .chars()
                    .map(|c| byte_of.get(c as usize).copied().flatten());
                raws.push(id, raw, |raw| !table.lacks_a_token_for(raw));
            }
            table.preformed = Box::new(Preformed::analyse(&table, raws, &min_operand));
        }
        Ok(table)
    }

    fn merges_of(model: &ModelWrapper, bpe: &BPE) -> Result<Vec<[u32; 3]>, Declined> {
        let serialized = serialized::merges_json(bpe)
            .map_err(|e| Declined::from(format!("the model does not serialize: {e}")))?;
        let SerializedMerges(merges) = serde_json::from_str(&serialized)
            .map_err(|e| Declined::from(format!("the model's merges do not read back: {e}")))?;
        let mut token = String::new();
        let mut out = Vec::with_capacity(merges.len());
        for (left, right) in &merges {
            token.clear();
            token.push_str(left);
            token.push_str(right);
            let (Some(a), Some(b), Some(new_id)) = (
                model.token_to_id(left),
                model.token_to_id(right),
                model.token_to_id(&token),
            ) else {
                return Err(Declined::from(format!(
                    "merge {left:?} + {right:?} names a token outside the vocabulary"
                )));
            };
            out.push([a, b, new_id]);
        }
        Ok(out)
    }

    #[cfg(test)]
    pub(super) fn merges_of_model(model: &ModelWrapper) -> Vec<[u32; 3]> {
        let ModelWrapper::BPE(bpe) = model else {
            return Vec::new();
        };
        Self::merges_of(model, bpe).expect("the merges resolve")
    }

    /// The file's encoder looks a whole piece up before it merges and the table does not, so every
    /// token must be the merge of its bytes for the two to agree.
    pub(super) fn from_ranks<K: Borrow<[u8]> + Eq + Hash>(
        ranks: &FxHashMap<K, u32>,
    ) -> Result<Self, Declined> {
        let mut byte_ids = [0u32; 256];
        for (byte, id) in byte_ids.iter_mut().enumerate() {
            *id = ranks
                .get([byte as u8].as_slice())
                .copied()
                .ok_or_else(|| Declined::from(format!("byte {byte:#04x} has no token")))?;
        }
        let ranks_end = ranks.values().max().map_or(0, |&rank| rank as usize + 1);
        const _: () = assert!(MAX_BYTE_LEVEL_TABLE_IDS < MAX_RANKS);
        if ranks_end > MAX_BYTE_LEVEL_TABLE_IDS {
            return Err(Declined::from(format!(
                "ranks up to {ranks_end} on a table bounded at {MAX_BYTE_LEVEL_TABLE_IDS}"
            )));
        }
        const UNSET: u32 = u32::MAX - 2;
        const BYTE: u32 = u32::MAX - 1;
        const UNPROVEN: u32 = u32::MAX;
        let mut root = vec![UNSET; ranks_end];
        let mut splits = Vec::with_capacity(ranks.len() * 2);
        for (token, &rank) in ranks {
            let token: &[u8] = token.borrow();
            if token.len() < 2 {
                continue;
            }
            let before = splits.len();
            for cut in 1..token.len() {
                let (left, right) = token.split_at(cut);
                let halves = if left.len() < right.len() {
                    ranks.get(right).and_then(|b| Some((ranks.get(left)?, b)))
                } else {
                    ranks.get(left).and_then(|a| Some((a, ranks.get(right)?)))
                };
                if let Some((&a, &b)) = halves {
                    splits.push((a, b, rank));
                }
            }
            if splits.len() == before {
                return Err(Declined::from(format!(
                    "token {rank} is no two tokens' concatenation"
                )));
            }
            // A rank two tokens share proves neither.
            let slot = &mut root[rank as usize];
            *slot = match (*slot, u32::try_from(before)) {
                (UNSET, Ok(at)) if at < UNSET => at,
                _ => UNPROVEN,
            };
        }
        let mut table = Self::with_capacity(splits.len(), false, true);
        table.byte_ids = byte_ids;
        table.hot_base = u64::from(byte_ids.iter().copied().min().unwrap_or(0));
        for &(left, right, rank) in &splits {
            table.insert(left, right, Merge::new(rank, rank));
        }
        for &id in &byte_ids {
            let slot = &mut root[id as usize];
            *slot = if *slot == UNSET { BYTE } else { UNPROVEN };
        }
        for rank in 0..ranks_end as u32 {
            let start = root[rank as usize];
            if start >= UNSET {
                continue;
            }
            root[rank as usize] = UNPROVEN;
            'split: for (at, &(a, b, of)) in splits.iter().enumerate().skip(start as usize) {
                if of != rank {
                    break;
                }
                let usable = |half: u32| {
                    let state = root[half as usize];
                    state == BYTE || (half < rank && state < UNSET)
                };
                if !usable(a) || !usable(b) {
                    continue;
                }
                let (mut x, mut y) = (a, b);
                loop {
                    let (of_x, of_y) = (root[x as usize], root[y as usize]);
                    if of_x == BYTE && of_y == BYTE {
                        break;
                    }
                    // Undo the side formed last: the higher rank, the right one on a tie; the pair
                    // that stood before merges first if it ranks lower, or equal where the step is
                    // the right side's.
                    if of_y == BYTE || (of_x != BYTE && x > y) {
                        let half = splits[of_x as usize].1;
                        if table.merge_of(half, y).rank() < x {
                            continue 'split;
                        }
                        x = half;
                    } else {
                        let half = splits[of_y as usize].0;
                        if table.merge_of(x, half).rank() <= y {
                            continue 'split;
                        }
                        y = half;
                    }
                }
                root[rank as usize] = at as u32;
                break;
            }
        }
        let mut ids = Vec::new();
        for (token, &rank) in ranks {
            let token: &[u8] = token.borrow();
            if token.len() < 2 {
                continue;
            }
            if root[rank as usize] < UNSET {
                if cfg!(debug_assertions) {
                    ids.clear();
                    table.merge(token, &mut ids);
                    debug_assert_eq!(
                        ids,
                        [rank],
                        "token {rank} proven but not the merge of its bytes"
                    );
                }
                continue;
            }
            ids.clear();
            table.merge(token, &mut ids);
            if ids != [rank] {
                return Err(Declined::from(format!(
                    "token {rank} is not the merge of its bytes"
                )));
            }
        }
        // The analysis below holds the load's heap peak: the index goes first.
        drop(root);
        let mut min_operand = vec![NO_RANK; ranks_end];
        for &(left, right, rank) in &splits {
            min_operand[left as usize] = min_operand[left as usize].min(rank);
            min_operand[right as usize] = min_operand[right as usize].min(rank);
        }
        let mut by_rank: Vec<Option<&K>> = vec![None; ranks_end];
        let mut twice = Vec::new();
        for (token, &rank) in ranks {
            if let Some(first) = by_rank[rank as usize].replace(token) {
                twice.push((rank, first));
            }
        }
        let placed = by_rank
            .iter()
            .enumerate()
            .filter_map(|(rank, token)| token.map(|token| (rank as u32, token)));
        let mut raws = Raws::for_tokens(
            ranks.len(),
            ranks.keys().map(|token| token.borrow().len()).sum(),
        );
        for (rank, token) in placed.chain(twice) {
            raws.push(rank, token.borrow().iter().copied().map(Some), |_| true);
        }
        table.preformed = Box::new(Preformed::analyse(&table, raws, &min_operand));
        Ok(table)
    }

    /// The caller sets the grid's window base once it knows the byte ids.
    fn with_capacity(merges: usize, ignore_merges: bool, hot: bool) -> Self {
        // A load of one half at most keeps a probe always meeting an empty entry; the first-bucket
        // pick multiplies the hash by the count, so it need not be a power of two.
        let buckets = merges.div_ceil(BUCKET / 2).max(2);
        let hot = if hot {
            vec![Merge::NONE; (HOT_SIDE * HOT_SIDE) as usize].into_boxed_slice()
        } else {
            Box::default()
        };
        let filter_words = (merges * PAIR_FILTER_BITS_PER_MERGE)
            .div_ceil(u64::BITS as usize)
            .next_power_of_two()
            .max(PAIR_FILTER_MIN_WORDS);
        Self {
            byte_ids: [0; 256],
            missing: None,
            hot,
            hot_base: NO_HOT_BASE,
            buckets: vec![Bucket::EMPTY; buckets].into_boxed_slice(),
            pair_filter: vec![0; filter_words].into_boxed_slice(),
            pair_filter_shift: u64::BITS - filter_words.trailing_zeros(),
            merges,
            preformed: Box::new(Preformed::empty()),
            ignore_merges,
            #[cfg(test)]
            reads: Default::default(),
            #[cfg(test)]
            walks: Default::default(),
        }
    }

    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>()
            + size_of_val(&*self.hot)
            + size_of_val(&*self.buckets)
            + self.pair_filter_bytes()
            + self.preformed.bytes()
            + self.missing.as_deref().map_or(0, size_of_val)
    }

    pub(super) fn preformed_characters(&self) -> usize {
        self.preformed.characters()
    }

    fn pair_filter_bytes(&self) -> usize {
        size_of_val(&*self.pair_filter)
    }

    #[inline(always)]
    pub(super) fn byte_id(&self, byte: u8) -> u32 {
        self.byte_ids[usize::from(byte)]
    }

    pub(super) fn lacks_a_token_for_byte(&self, byte: u8) -> bool {
        self.byte_ids[usize::from(byte)] == NO_BYTE_TOKEN
    }

    #[inline]
    pub(super) fn lacks_a_token_for(&self, piece: &[u8]) -> bool {
        self.missing
            .as_ref()
            .is_some_and(|missing| piece.iter().any(|&byte| missing[usize::from(byte)]))
    }

    pub(super) fn missing_bytes(&self) -> usize {
        self.missing
            .as_ref()
            .map_or(0, |missing| missing.iter().filter(|&&gone| gone).count())
    }

    pub(super) fn merges(&self) -> usize {
        self.merges
    }

    #[inline(always)]
    fn first_bucket(&self, key: u64) -> usize {
        let hash = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((u128::from(hash) * self.buckets.len() as u128) >> 64) as usize
    }

    #[inline(always)]
    fn next_bucket(&self, bucket: usize) -> usize {
        let next = bucket + 1;
        if next == self.buckets.len() {
            0
        } else {
            next
        }
    }

    #[inline(always)]
    fn pair_filter_slot(&self, key: u64) -> (usize, u64) {
        let hash = key.wrapping_mul(PAIR_FILTER_MULTIPLIER);
        let word = (hash >> self.pair_filter_shift) as usize;
        let bits = 1u64 << (hash & 63) | 1u64 << (hash >> 6 & 63);
        (word, bits)
    }

    #[cfg(test)]
    fn pair_filter_admits(&self, a: u32, b: u32) -> bool {
        let (word, bits) = self.pair_filter_slot(Self::pair_key(a, b));
        self.pair_filter[word] & bits == bits
    }

    #[inline(always)]
    fn pair_key(a: u32, b: u32) -> u64 {
        u64::from(a) << 32 | u64::from(b)
    }

    #[inline(always)]
    fn hot_index(&self, a: u32, b: u32) -> Option<usize> {
        let (x, y) = (
            u64::from(a).wrapping_sub(self.hot_base),
            u64::from(b).wrapping_sub(self.hot_base),
        );
        ((x | y) < u64::from(HOT_SIDE)).then_some((x as usize) << HOT_SIDE_BITS | y as usize)
    }

    /// A pair recorded twice keeps the later merge, as the model's merge map does; the lookup's
    /// walk relies on a bucket filling from its first entry and no entry ever being removed.
    fn insert(&mut self, a: u32, b: u32, merge: Merge) {
        if let Some(at) = self.hot_index(a, b) {
            self.hot[at] = merge;
            return;
        }
        let key = Self::pair_key(a, b);
        let (word, bits) = self.pair_filter_slot(key);
        self.pair_filter[word] |= bits;
        let mut bucket = self.first_bucket(key);
        loop {
            for entry in &mut self.buckets[bucket].0 {
                if entry.key == key || entry.key == EMPTY_KEY {
                    *entry = Entry { key, merge };
                    return;
                }
            }
            bucket = self.next_bucket(bucket);
        }
    }

    pub(super) fn pairs_by_rank(&self) -> Vec<[u32; 2]> {
        debug_assert!(
            self.hot.is_empty(),
            "a table with the grid keeps pairs there"
        );
        let mut ranked: Vec<(u32, u64)> = self
            .buckets
            .iter()
            .flat_map(|bucket| bucket.0.iter())
            .filter(|entry| entry.key != EMPTY_KEY)
            .map(|entry| (entry.merge.rank(), entry.key))
            .collect();
        ranked.sort_unstable();
        ranked
            .into_iter()
            .map(|(_, key)| [(key >> 32) as u32, key as u32])
            .collect()
    }

    /// The set may miss tokens that merge whole; it holds none that does not.
    #[inline(never)]
    pub(super) fn tokens_merged_whole(
        &self,
        merges: &[[u32; 3]],
        tokens: usize,
        leaves: impl Iterator<Item = u32>,
    ) -> WholeTokens {
        // Zero for unset, so that the list is a zeroed allocation rather than a fill.
        const UNSET: u32 = 0;
        const LEAF: u32 = 1;
        #[cfg(test)]
        self.walks.fetch_add(1, super::Ordering::Relaxed);
        let mut formed = vec![UNSET; tokens];
        for id in leaves {
            if let Some(state) = formed.get_mut(id as usize) {
                *state = LEAF;
            }
        }
        let mut whole = WholeTokens(vec![0; tokens.div_ceil(64)].into_boxed_slice());
        let mut first = 0;
        while first < merges.len() {
            let end = merges.len().min(first + WHOLE_STEP);
            let mut proven = 0usize;
            let mut at = first;
            while at < end {
                let [a, b, product] = merges[at];
                let rank = at as u32;
                at += 1;
                let (Some(&of_a), Some(&of_b), Some(&UNSET)) = (
                    formed.get(a as usize),
                    formed.get(b as usize),
                    formed.get(product as usize),
                ) else {
                    continue;
                };
                if of_a == UNSET || of_b == UNSET || self.merge_of(a, b).rank() != rank {
                    continue;
                }
                let (mut x, mut y, mut of_x, mut of_y) = (a, b, of_a, of_b);
                let proven_here = loop {
                    if of_x == LEAF && of_y == LEAF {
                        break true;
                    }
                    if of_y == LEAF || (of_x != LEAF && of_x > of_y) {
                        // An equal rank is the same pair, to the right of the one that forms `x`.
                        let step = of_x - 2;
                        let half = merges[step as usize][1];
                        if self.merge_of(half, y).rank() < step {
                            break false;
                        }
                        x = half;
                        of_x = formed[half as usize];
                    } else {
                        // An equal rank is the same pair, to the left of the one that forms `y`,
                        // and merges first.
                        let step = of_y - 2;
                        let half = merges[step as usize][0];
                        if self.merge_of(x, half).rank() <= step {
                            break false;
                        }
                        y = half;
                        of_y = formed[half as usize];
                    }
                };
                if proven_here {
                    formed[product as usize] = rank + 2;
                    whole.0[product as usize / 64] |= 1 << (product % 64);
                    proven += 1;
                }
            }
            if proven * WHOLE_SHARE < end - first {
                return whole;
            }
            first = end;
        }
        whole
    }

    pub(super) fn merges_build_up(&self, merges: &[[u32; 3]]) -> bool {
        let Some(sample) = merges.get(..WHOLE_SAMPLE) else {
            return false;
        };
        let mut bytes = [0u64; HOT_SIDE as usize / 64];
        let window = |id: u32| {
            let at = u64::from(id).wrapping_sub(self.hot_base);
            (at < u64::from(HOT_SIDE)).then_some(at as usize)
        };
        for &id in &self.byte_ids {
            if let Some(at) = window(id) {
                bytes[at / 64] |= 1 << (at % 64);
            }
        }
        let formed = |id: u32, before: &[[u32; 3]]| {
            window(id).is_some_and(|at| bytes[at / 64] >> (at % 64) & 1 != 0)
                || before.iter().any(|&[_, _, product]| product == id)
        };
        let built = (0..sample.len())
            .filter(|&at| {
                let [a, b, _] = sample[at];
                formed(a, &sample[..at]) && formed(b, &sample[..at])
            })
            .count();
        built >= WHOLE_SAMPLE_BUILT
    }

    pub(super) fn byte_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.byte_ids.iter().copied()
    }

    /// Reads one word of every line, small hot tables last, so the table comes in as one stream
    /// rather than one dependent probe at a time on the first-sight pieces after it.
    #[inline(never)]
    pub(super) fn read_through(&self) {
        const GRID_STEP: usize = 64 / size_of::<Merge>();
        #[cfg(test)]
        self.reads.fetch_add(1, super::Ordering::Relaxed);
        let mut sum = 0u64;
        for bucket in &self.buckets {
            sum = sum.wrapping_add(bucket.0[0].key);
        }
        for merge in self.hot.iter().step_by(GRID_STEP) {
            sum = sum.wrapping_add(u64::from(*merge != Merge::NONE));
        }
        for word in self.pair_filter.iter().step_by(8) {
            sum = sum.wrapping_add(*word);
        }
        std::hint::black_box(sum);
    }

    #[inline(always)]
    fn merge_of(&self, a: u32, b: u32) -> Merge {
        match self.hot_index(a, b) {
            Some(at) => self.hot[at],
            None => self.merge_of_bucketed(a, b),
        }
    }

    #[inline]
    fn merge_of_bucketed(&self, a: u32, b: u32) -> Merge {
        let key = Self::pair_key(a, b);
        let (word, bits) = self.pair_filter_slot(key);
        if self.pair_filter[word] & bits != bits {
            return Merge::NONE;
        }
        let buckets = &self.buckets;
        let mut bucket = self.first_bucket(key);
        loop {
            for entry in &buckets[bucket].0 {
                if entry.key == key {
                    return entry.merge;
                }
                if entry.key == EMPTY_KEY {
                    return Merge::NONE;
                }
            }
            bucket = self.next_bucket(bucket);
        }
    }

    /// Never inlined: inlined into the piece lookup, the merge's arrays and heap burden that frame
    /// on every piece, hits included.
    #[inline(never)]
    pub(super) fn merge(&self, piece: &[u8], ids: &mut Vec<u32>) {
        debug_assert!(
            !self.hot.is_empty(),
            "a byte-level merge on a table built for character symbols"
        );
        debug_assert!(
            !self.lacks_a_token_for(piece),
            "a piece holding a byte the table has no token for is the model's"
        );
        if piece.is_empty() {
            return;
        }
        self.merge_bytes(piece, ids);
    }

    #[inline(always)]
    fn merge_bytes(&self, piece: &[u8], ids: &mut Vec<u32>) {
        let symbols = piece.iter().map(|&byte| self.byte_ids[usize::from(byte)]);
        if piece.len() <= SHORT_PIECE_SYMBOLS {
            self.merge_short(symbols, piece.len(), ids);
        } else {
            self.merge_long(symbols, ids);
        }
    }

    /// `false`, with nothing appended, when nothing pre-forms or the piece does not pay off: the
    /// caller merges from the bytes then.
    #[inline(never)]
    pub(super) fn merge_preformed(&self, piece: &[u8], ids: &mut Vec<u32>) -> bool {
        // Every symbol takes at least one byte of the piece, so a piece of at most
        // `SHORT_PIECE_SMALL` bytes never outgrows a segment of that many symbols.
        if piece.len() <= SHORT_PIECE_SMALL {
            self.merge_preformed_in::<SHORT_PIECE_SMALL, false>(piece, ids)
        } else {
            self.merge_preformed_in::<SHORT_PIECE_SYMBOLS, true>(piece, ids)
        }
    }

    #[inline(never)]
    fn merge_preformed_in<const N: usize, const CAN_OVERFLOW: bool>(
        &self,
        piece: &[u8],
        ids: &mut Vec<u32>,
    ) -> bool {
        debug_assert!(
            !self.lacks_a_token_for(piece),
            "a piece holding a byte the table has no token for is the model's"
        );
        let pre = &self.preformed;
        if pre.is_empty() || !pre.pays_off(piece) {
            return false;
        }
        let mut segment = [0u32; N];
        let mut n = 0usize;
        let mut overflow = false;
        let mut start = 0usize;
        let mut prev = NO_CHAR;
        let mut any = false;
        let mut i = 0usize;
        while i < piece.len() {
            let lead = piece[i];
            let len = char_len(lead);
            let whole = lead < 0x80
                || (len > 1
                    && i + len <= piece.len()
                    && piece[i + 1..i + len].iter().all(|&b| is_continuation(b)));
            if !whole {
                push_symbol(
                    &mut segment,
                    &mut n,
                    &mut overflow,
                    self.byte_ids[usize::from(lead)],
                );
                prev = NO_CHAR;
                i += 1;
                continue;
            }
            if lead < 0x80 {
                push_symbol(
                    &mut segment,
                    &mut n,
                    &mut overflow,
                    self.byte_ids[usize::from(lead)],
                );
                prev = NO_CHAR;
                i += 1;
                continue;
            }
            let cp = code_point(&piece[i..], len);
            match pre.token_at(piece, i, len, cp) {
                Some(id) => {
                    if prev != NO_CHAR && !pre.joinable(prev, cp) {
                        self.merge_segment::<CAN_OVERFLOW>(
                            &segment,
                            n,
                            overflow,
                            &piece[start..i],
                            ids,
                        );
                        n = 0;
                        overflow = false;
                        start = i;
                    }
                    push_symbol(&mut segment, &mut n, &mut overflow, id);
                    any = true;
                    prev = cp;
                }
                None => {
                    for &byte in &piece[i..i + len] {
                        push_symbol(
                            &mut segment,
                            &mut n,
                            &mut overflow,
                            self.byte_ids[usize::from(byte)],
                        );
                    }
                    prev = NO_CHAR;
                }
            }
            i += len;
        }
        if !any {
            return false;
        }
        self.merge_segment::<CAN_OVERFLOW>(&segment, n, overflow, &piece[start..], ids);
        true
    }

    #[inline(always)]
    fn merge_segment<const CAN_OVERFLOW: bool>(
        &self,
        segment: &[u32],
        n: usize,
        overflow: bool,
        bytes: &[u8],
        ids: &mut Vec<u32>,
    ) {
        debug_assert!(
            !overflow || CAN_OVERFLOW,
            "a piece outgrew the short segment"
        );
        if CAN_OVERFLOW && overflow {
            self.merge_bytes(bytes, ids);
        } else if n == 1 {
            ids.push(segment[0]);
        } else if n > 1 {
            self.merge_symbols(&segment[..n], ids);
        }
    }

    #[inline(always)]
    fn merge_pair(&self, a: u32, b: u32, ids: &mut Vec<u32>) {
        let m = self.merge_of(a, b);
        if m == Merge::NONE {
            ids.extend_from_slice(&[a, b]);
        } else {
            ids.push(m.product());
        }
    }

    #[inline(always)]
    fn merge_triple(&self, a: u32, b: u32, c: u32, ids: &mut Vec<u32>) {
        let ab = self.merge_of(a, b);
        let bc = self.merge_of(b, c);
        if ab == Merge::NONE && bc == Merge::NONE {
            ids.extend_from_slice(&[a, b, c]);
        } else if ab.rank() <= bc.rank() {
            self.merge_pair(ab.product(), c, ids);
        } else {
            self.merge_pair(a, bc.product(), ids);
        }
    }

    #[inline(never)]
    fn merge_chunked<const N: usize, const C: usize>(
        &self,
        symbols: impl Iterator<Item = u32>,
        n: usize,
        ids: &mut Vec<u32>,
    ) {
        ShortMergeChunked::<N, C>::of(symbols, n).run(self, ids);
    }

    #[inline(never)]
    pub(super) fn merge_symbols(&self, symbols: &[u32], ids: &mut Vec<u32>) {
        match *symbols {
            [] => {}
            [a] => ids.push(a),
            [a, b] => self.merge_pair(a, b, ids),
            [a, b, c] => self.merge_triple(a, b, c, ids),
            _ => {
                let n = symbols.len();
                // Keep this ladder separate from `Self::merge_short`: a shared `#[inline(always)]`
                // helper grows `merge_symbols` and slows 9..=16-symbol pieces.
                if n <= SHORT_PIECE_MICRO {
                    ShortMerge::<SHORT_PIECE_MICRO>::of(symbols.iter().copied(), n).run(self, ids);
                } else if n <= SHORT_PIECE_TINY {
                    ShortMerge::<SHORT_PIECE_TINY>::of(symbols.iter().copied(), n).run(self, ids);
                } else if n <= SHORT_PIECE_FLAT {
                    ShortMerge::<SHORT_PIECE_SMALL>::of(symbols.iter().copied(), n).run(self, ids);
                } else if n <= SHORT_PIECE_SMALL {
                    self.merge_chunked::<SHORT_PIECE_SMALL, 4>(symbols.iter().copied(), n, ids);
                } else if n <= SHORT_PIECE_MEDIUM {
                    self.merge_chunked::<SHORT_PIECE_MEDIUM, 8>(symbols.iter().copied(), n, ids);
                } else if n <= SHORT_PIECE_SYMBOLS {
                    self.merge_chunked::<SHORT_PIECE_SYMBOLS, 16>(symbols.iter().copied(), n, ids);
                } else {
                    self.merge_long(symbols.iter().copied(), ids);
                }
            }
        }
    }

    /// `n` is passed by the caller: taken from the iterator it costs one to two instructions per
    /// token on cold text.
    fn merge_short(
        &self,
        mut symbols: impl ExactSizeIterator<Item = u32>,
        n: usize,
        ids: &mut Vec<u32>,
    ) {
        debug_assert_eq!(symbols.len(), n);
        // Keep this ladder separate from `Self::merge_symbols`, for the reason given there.
        if n <= 3 {
            match n {
                1 => {
                    if let Some(a) = symbols.next() {
                        ids.push(a);
                    }
                }
                2 => {
                    if let (Some(a), Some(b)) = (symbols.next(), symbols.next()) {
                        self.merge_pair(a, b, ids);
                    }
                }
                3 => {
                    if let (Some(a), Some(b), Some(c)) =
                        (symbols.next(), symbols.next(), symbols.next())
                    {
                        self.merge_triple(a, b, c, ids);
                    }
                }
                _ => {}
            }
        } else if n <= SHORT_PIECE_MICRO {
            ShortMerge::<SHORT_PIECE_MICRO>::of(symbols, n).run(self, ids);
        } else if n <= SHORT_PIECE_TINY {
            ShortMerge::<SHORT_PIECE_TINY>::of(symbols, n).run(self, ids);
        } else if n <= SHORT_PIECE_FLAT {
            ShortMerge::<SHORT_PIECE_SMALL>::of(symbols, n).run(self, ids);
        } else if n <= SHORT_PIECE_SMALL {
            self.merge_chunked::<SHORT_PIECE_SMALL, 4>(symbols, n, ids);
        } else if n <= SHORT_PIECE_MEDIUM {
            self.merge_chunked::<SHORT_PIECE_MEDIUM, 8>(symbols, n, ids);
        } else {
            self.merge_chunked::<SHORT_PIECE_SYMBOLS, 16>(symbols, n, ids);
        }
    }

    fn merge_long(&self, initial: impl Iterator<Item = u32>, ids: &mut Vec<u32>) {
        let mut symbols: Vec<Symbol> = initial
            .enumerate()
            .map(|(i, id)| Symbol {
                id,
                prev: if i == 0 { NONE } else { i as u32 - 1 },
                next: i as u32 + 1,
            })
            .collect();
        let Some(last) = symbols.last_mut() else {
            return;
        };
        last.next = NONE;
        let candidates: BinaryHeap<Reverse<(u32, u32)>> = (0..symbols.len() - 1)
            .filter_map(|i| {
                let merge = self.merge_of(symbols[i].id, symbols[i + 1].id);
                (merge != Merge::NONE).then_some(Reverse((merge.rank(), i as u32)))
            })
            .collect();
        self.merge_long_from(symbols, candidates, ids);
    }

    fn merge_long_from(
        &self,
        mut symbols: Vec<Symbol>,
        mut candidates: BinaryHeap<Reverse<(u32, u32)>>,
        ids: &mut Vec<u32>,
    ) {
        while let Some(Reverse((rank, pos))) = candidates.pop() {
            let at = pos as usize;
            let Symbol { id, prev, next } = symbols[at];
            if id == NONE || next == NONE {
                continue;
            }
            let right = symbols[next as usize];
            let merge = self.merge_of(id, right.id);
            if merge.rank() != rank {
                continue;
            }
            symbols[at].id = merge.product();
            symbols[at].next = right.next;
            symbols[next as usize].id = NONE;
            if right.next != NONE {
                symbols[right.next as usize].prev = pos;
                let ahead = self.merge_of(symbols[at].id, symbols[right.next as usize].id);
                if ahead != Merge::NONE {
                    candidates.push(Reverse((ahead.rank(), pos)));
                }
            }
            if prev != NONE {
                let behind = self.merge_of(symbols[prev as usize].id, symbols[at].id);
                if behind != Merge::NONE {
                    candidates.push(Reverse((behind.rank(), prev)));
                }
            }
        }
        ids.extend(
            symbols
                .iter()
                .map(|symbol| symbol.id)
                .filter(|&id| id != NONE),
        );
    }
}

#[inline(always)]
fn push_symbol(segment: &mut [u32], n: &mut usize, overflow: &mut bool, symbol: u32) {
    if *n < segment.len() {
        segment[*n] = symbol;
        *n += 1;
    } else {
        *overflow = true;
    }
}

struct ShortMerge<const N: usize> {
    symbols: [u32; N],
    keys: [u64; N],
    /// `next` of the last symbol is `n`, `prev` of the first is 255, both past every position.
    next: [u8; N],
    prev: [u8; N],
    n: usize,
}

const fn init_next<const N: usize>() -> [u8; N] {
    let mut links = [0u8; N];
    let mut i = 0;
    while i < N {
        links[i] = (i + 1) as u8;
        i += 1;
    }
    links
}

const fn init_prev<const N: usize>() -> [u8; N] {
    let mut links = [0u8; N];
    let mut i = 0;
    while i < N {
        links[i] = (i as u8).wrapping_sub(1);
        i += 1;
    }
    links
}

impl<const N: usize> ShortMerge<N> {
    #[inline(always)]
    fn of(symbols: impl Iterator<Item = u32>, n: usize) -> Self {
        const { assert!(N.is_multiple_of(8) && N <= SHORT_PIECE_SYMBOLS) };
        debug_assert!(0 < n && n <= N);
        // `N <= 16` writes links in the symbol loop to avoid a stack copy; `N >= 32` loads constant
        // links with `zip` so LLVM avoids a scalar fallback on 17..=19 symbols.
        if N <= SHORT_PIECE_TINY {
            let mut merge = Self {
                symbols: [0; N],
                keys: [NO_KEY; N],
                next: [0; N],
                prev: [0; N],
                n,
            };
            for (at, id) in symbols.take(N).enumerate() {
                merge.symbols[at] = id;
                merge.next[at] = (at + 1) as u8;
                merge.prev[at] = (at as u8).wrapping_sub(1);
            }
            merge
        } else {
            let mut merge = Self {
                symbols: [0; N],
                keys: [NO_KEY; N],
                next: const { init_next::<N>() },
                prev: const { init_prev::<N>() },
                n,
            };
            for (slot, id) in merge.symbols.iter_mut().zip(symbols) {
                *slot = id;
            }
            merge
        }
    }

    #[inline(always)]
    fn run(&mut self, table: &MergeTable, ids: &mut Vec<u32>) {
        let pairs = self.n.saturating_sub(1);
        let mut best = NO_KEY;
        for at in 0..pairs {
            let merge = table.merge_of(self.symbols[at], self.symbols[at + 1]);
            best = best.min(self.set_pair(at, merge));
        }
        if best >= NO_MERGE {
            ids.extend_from_slice(&self.symbols[..self.n]);
            return;
        }
        self.settle(table, best, ids);
    }

    /// It borrows the state: taken by value it is copied here, even with both functions inlined.
    #[inline(always)]
    fn settle(&mut self, table: &MergeTable, mut best: u64, ids: &mut Vec<u32>) {
        while best < NO_MERGE {
            best = self.merge_at(table, best);
        }
        let mut at = 0;
        while at < self.n {
            ids.push(self.symbols[at]);
            at = self.next[at] as usize;
        }
    }

    #[inline(always)]
    fn merge_at(&mut self, table: &MergeTable, key: u64) -> u64 {
        let at = (key & u64::from(SHORT_KEY_MASK)) as usize;
        self.symbols[at] = (key >> SHORT_KEY_BITS) as u32;
        let dead = self.next[at] as usize;
        let right = self.next[dead] as usize;
        self.next[at] = right as u8;
        let left = self.prev[at] as usize;
        self.keys[dead] = NO_KEY;
        self.keys[at] = NO_KEY;
        // The two pairs the product forms, looked up before the minimum
        // over the other keys, so that the loads overlap it.
        let ahead = if right < self.n {
            self.prev[right] = at as u8;
            table.merge_of(self.symbols[at], self.symbols[right])
        } else {
            Merge::NONE
        };
        let behind = if left < self.n {
            self.keys[left] = NO_KEY;
            table.merge_of(self.symbols[left], self.symbols[at])
        } else {
            Merge::NONE
        };
        let others = self.least(self.n - 1);
        let key_at = self.set_pair(at, ahead);
        let key_left = if left < self.n {
            self.set_pair(left, behind)
        } else {
            NO_KEY
        };
        others.min(key_at).min(key_left)
    }

    #[inline(always)]
    fn set_pair(&mut self, at: usize, merge: Merge) -> u64 {
        let key = merge.0 << SHORT_KEY_BITS | at as u64;
        self.keys[at] = key;
        key
    }

    /// The slots from `len` on stay [`NO_KEY`], so a group is read whole.
    #[inline(always)]
    fn least(&self, len: usize) -> u64 {
        let chunks = self.keys.as_chunks::<8>().0;
        let mut best = least_of_eight(&chunks[0]);
        if N > 8 && len > 8 {
            for chunk in &chunks[1..1 + (len - 1) / 8] {
                best = best.min(least_of_eight(chunk));
            }
        }
        best
    }
}

struct ShortMergeChunked<const N: usize, const C: usize> {
    symbols: [u32; N],
    keys: [u64; N],
    /// The least key of each group of eight in `keys`, always equal to it: a
    /// write to `keys[i]` refreshes `chunk_min[i / 8]` (see [`Self::merge_at`]).
    chunk_min: [u64; C],
    next: [u8; N],
    prev: [u8; N],
    n: usize,
}

impl<const N: usize, const C: usize> ShortMergeChunked<N, C> {
    #[inline(always)]
    fn of(symbols: impl Iterator<Item = u32>, n: usize) -> Self {
        const { assert!(N == C * 8 && (C == 4 || C == 8 || C == 16) && N <= SHORT_PIECE_SYMBOLS) };
        debug_assert!(0 < n && n <= N);
        let mut merge = Self {
            symbols: [0; N],
            keys: [NO_KEY; N],
            chunk_min: [NO_KEY; C],
            next: const { init_next::<N>() },
            prev: const { init_prev::<N>() },
            n,
        };
        for (slot, id) in merge.symbols.iter_mut().zip(symbols) {
            *slot = id;
        }
        merge
    }

    #[inline(always)]
    fn run(&mut self, table: &MergeTable, ids: &mut Vec<u32>) {
        let pairs = self.n.saturating_sub(1);
        let active_chunks = pairs.div_ceil(8);
        let mut best = NO_KEY;
        for c in 0..active_chunks {
            let base = c * 8;
            let end = (base + 8).min(pairs);
            let mut cmin = NO_KEY;
            for at in base..end {
                let merge = table.merge_of(self.symbols[at], self.symbols[at + 1]);
                let key = merge.0 << SHORT_KEY_BITS | at as u64;
                self.keys[at] = key;
                cmin = cmin.min(key);
            }
            self.chunk_min[c] = cmin;
            best = best.min(cmin);
        }
        if best >= NO_MERGE {
            ids.extend_from_slice(&self.symbols[..self.n]);
            return;
        }
        self.settle(table, best, active_chunks, ids);
    }

    #[inline(always)]
    fn settle(
        &mut self,
        table: &MergeTable,
        mut best: u64,
        active_chunks: usize,
        ids: &mut Vec<u32>,
    ) {
        while best < NO_MERGE {
            best = self.merge_at(table, best, active_chunks);
        }
        let mut at = 0;
        while at < self.n {
            ids.push(self.symbols[at]);
            at = self.next[at] as usize;
        }
    }

    #[inline(always)]
    fn merge_at(&mut self, table: &MergeTable, key: u64, active_chunks: usize) -> u64 {
        let at = (key & u64::from(SHORT_KEY_MASK)) as usize;
        self.symbols[at] = (key >> SHORT_KEY_BITS) as u32;
        let dead = self.next[at] as usize;
        let right = self.next[dead] as usize;
        self.next[at] = right as u8;
        let left = self.prev[at] as usize;
        self.keys[dead] = NO_KEY;
        let ahead = if right < self.n {
            self.prev[right] = at as u8;
            table.merge_of(self.symbols[at], self.symbols[right])
        } else {
            Merge::NONE
        };
        let behind = if left < self.n {
            table.merge_of(self.symbols[left], self.symbols[at])
        } else {
            Merge::NONE
        };
        self.keys[at] = ahead.0 << SHORT_KEY_BITS | at as u64;
        if left < self.n {
            self.keys[left] = behind.0 << SHORT_KEY_BITS | left as u64;
        }
        let chunks = self.keys.as_chunks::<8>().0;
        let c_at = at >> 3;
        self.chunk_min[c_at] = least_of_eight(&chunks[c_at]);
        let c_dead = dead >> 3;
        if c_dead != c_at {
            self.chunk_min[c_dead] = least_of_eight(&chunks[c_dead]);
        }
        if left < self.n {
            let c_left = left >> 3;
            if c_left != c_at {
                self.chunk_min[c_left] = least_of_eight(&chunks[c_left]);
            }
        }
        match C {
            4 => self.chunk_min[0]
                .min(self.chunk_min[1])
                .min(self.chunk_min[2].min(self.chunk_min[3])),
            8 => {
                let m = self.chunk_min.as_chunks::<8>().0;
                least_of_eight(&m[0])
            }
            _ => {
                let m = self.chunk_min.as_chunks::<8>().0;
                let mut best = least_of_eight(&m[0]);
                if active_chunks > 8 {
                    best = best.min(least_of_eight(&m[1]));
                }
                best
            }
        }
    }
}

#[inline(always)]
fn least_of_eight(keys: &[u64; 8]) -> u64 {
    let [a, b, c, d, e, f, g, h] = *keys;
    a.min(b).min(c.min(d)).min(e.min(f).min(g.min(h)))
}

/// The id is [`NONE`] once merged into its left neighbour: no vocabulary reaches that id.
#[derive(Clone, Copy)]
struct Symbol {
    id: u32,
    prev: u32,
    next: u32,
}

#[cfg(test)]
mod tests;
