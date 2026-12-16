//! The merges of a byte-level BPE vocabulary as a pair-rank table, and the
//! merge of one piece over it: what the native encode path runs on a
//! piece-cache miss in place of the model's own `tokenize`.
//!
//! The model merges a piece through a `Word` of `Symbol`s and a heap of
//! candidate merges, and hands back one `Token` with an owned `String` per
//! id: three allocations per token on every miss, and a miss is every piece
//! the thread has not seen (code identifiers, numbers, a script without
//! word spaces, the first requests of every thread). This table holds the
//! same merges, read from the model's serialized form (its merge map is
//! private; its serialization writes the merges in rank order, and only that
//! field is taken, see `serialized`): a grid of the merges among the lowest
//! ids of the vocabulary, the byte tokens and the first merges' products,
//! which the pairs of any text are mostly made of, read by a direct index
//! (see [`MergeTable::hot`]), and an open-addressed table of every other
//! pair in buckets of one cache line, each entry a pair with its rank and
//! the id the merge produces, so that the lookup of a pair reads one line
//! and answers both (see [`Entry`]). A piece of up to [`SHORT_PIECE_SYMBOLS`]
//! symbols merges on stack arrays without an allocation; a longer one on a
//! linked list with a heap of candidates, as the model does, minus the
//! strings.
//!
//! The ids are the model's own. The model's loop pops its heap by rank, then
//! by position, and merges the popped pair unless its entry has expired:
//! the left symbol was merged away, is last, or the pair now at that
//! position produces another token. Every adjacent pair that is a merge has
//! one live entry (pushed when it formed: at the start, or by the merge that
//! formed it; a position never holds one pair twice, as the text a position
//! stands for only grows), and the token test is a currency test: the pair
//! at a live position only ever changes to one whose concatenation is
//! longer, hence another token. So the model merges the current adjacent
//! pair of least rank, the leftmost among repeats of one pair (ranks are
//! one per pair, so equal ranks are one pair at two positions), until no
//! adjacent pair is a merge: the rule both loops below apply directly. A
//! model whose symbols are not the byte tokens (a prefix or suffix on
//! subwords) or whose merges are random (dropout) declines at load and
//! keeps the model's merge for its misses; one without a token for a byte
//! keeps its table, and the pieces that hold the byte stay the model's.
//!
//! A tiktoken vocabulary lists its tokens by rank and no merges: its encoder
//! merges, at every step, the adjacent pair whose concatenation is the token
//! of least rank, so every split of a token into two tokens is a merge of
//! the token's rank, and the rank is the id. [`MergeTable::from_ranks`]
//! reads those merges off the ranks; the loops below then apply the same
//! rule (a pair's rank is its concatenation's rank, the least rank first,
//! the leftmost of equal ranks: equal ranks are one token, formed at two
//! positions by the same or by different splits).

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

/// Entries of one bucket of the pair table: sixteen bytes each, so a bucket
/// is one 64-byte cache line, read whole.
const BUCKET: usize = 4;
/// Pieces of up to this many symbols merge without heap allocations: 1 to 3
/// directly (`merge_pair` and `merge_triple`), 4 to [`SHORT_PIECE_FLAT`] as a
/// flat [`ShortMerge`] on 8-, 16- or 32-slot stack arrays, and 26 to
/// `SHORT_PIECE_SYMBOLS` as a [`ShortMergeChunked`] on 32-, 64- or 128-slot
/// stack arrays. Covers a run of forty CJK ideographs, a word of a script
/// without word spaces, or a long identifier.
const SHORT_PIECE_SYMBOLS: usize = 128;
/// The upper-middle arrays of a short merge.
const SHORT_PIECE_MEDIUM: usize = 64;
/// The middle arrays of a short merge.
const SHORT_PIECE_SMALL: usize = 32;
/// The largest piece that uses the flat [`ShortMerge`] scan: up to 24 pairs
/// (three eight-key chunks), below which per-chunk minima cost more than
/// scanning the active chunks in line.
const SHORT_PIECE_FLAT: usize = 25;
/// The small arrays of a short merge.
const SHORT_PIECE_TINY: usize = 16;
/// The smallest arrays of a short merge: a short word or CJK run.
const SHORT_PIECE_MICRO: usize = 8;
/// Bits of a position in a short merge's key, the pair's [`Merge`] word over
/// its position (`merge << SHORT_KEY_BITS | position`: rank, product,
/// position). A minimum over the keys is the least rank and, among its
/// repeats, the leftmost position (pairs of one rank have one product), and
/// the key it picks carries the product. The key is one 64-bit word because
/// the next merge waits on that minimum: a tree of scalar minima over eight
/// keys is three deep, where 32-bit keys cost a vector compare and blend per
/// group and a fold of the lanes on the baseline instruction set.
const SHORT_KEY_BITS: u32 = SHORT_PIECE_SYMBOLS.trailing_zeros();
/// The position bits of a short merge's key.
const SHORT_KEY_MASK: u32 = (1 << SHORT_KEY_BITS) - 1;
/// The key of a slot without a pair (padding, a dead symbol), past every key.
const NO_KEY: u64 = u64::MAX;
/// The least key that reads as no merge: the top bit, which [`Merge::NONE`]
/// keeps under the shift and no merge's rank reaches (see [`MAX_RANKS`]).
const NO_MERGE: u64 = 1 << (u64::BITS - 1);
/// Ranks a short merge's key carries with its top bit clear; a model with
/// more merges declines the table (a vocabulary has some hundred thousand).
const MAX_RANKS: usize = 1 << (u32::BITS - 1 - SHORT_KEY_BITS);
// The greatest key a table makes is under `NO_MERGE`: a table's last rank is
// `MAX_RANKS - 2` at the most (`from_model` declines a model of `MAX_RANKS`
// merges, and the ranks of a byte-level table end under `MAX_RANKS`, by the
// assertion in `from_ranks`), and that rank at the last position is under it.
const _: () = assert!(
    (((MAX_RANKS as u64 - 2) << 32 | u32::MAX as u64) << SHORT_KEY_BITS | SHORT_KEY_MASK as u64)
        < NO_MERGE
);
/// The rank of a pair that is no merge.
const NO_RANK: u32 = u32::MAX;
/// The id of a byte the vocabulary has no token for. On the byte-level path
/// a piece that holds the byte is the model's (see
/// [`MergeTable::lacks_a_token_for`]); on the character symbols' table such
/// a byte is never reached (`CharSymbols::from_model` declines one the
/// fallback could reach, and `CharSymbols::merge` asserts it in debug
/// builds).
const NO_BYTE_TOKEN: u32 = u32::MAX;
/// Filter bits per merge of the pair table (see `MergeTable::pair_filter`),
/// at least: two set per pair in one word, so at eight bits per merge about
/// one pair in twenty that is no merge passes the filter (5.3 % measured on
/// random pairs; the rounding of the word count up to a power of two gives
/// up to sixteen bits per merge and a rate down to 2 %), in 64-512 KiB for
/// the vocabularies in use (50k to 280k merges; a vocabulary built from token
/// ranks is sized by its two-token splits and can take more).
const PAIR_FILTER_BITS_PER_MERGE: usize = 8;
/// The least words of the pair filter: 8 KiB for a small vocabulary.
const PAIR_FILTER_MIN_WORDS: usize = 1024;
/// The pair filter's hash multiplier: odd, and not the buckets' own, so that
/// two pairs sharing a bucket do not share a filter word.
const PAIR_FILTER_MULTIPLIER: u64 = 0xD6E8_FEB8_6659_FD93;
/// Ids of the hot grid's window, from its base (see [`MergeTable::hot`]),
/// as a power of two: a pair is in the window when both of its ids, less
/// the base, are below this. 512 x 512 merges of eight bytes: 2 MiB per
/// loaded vocabulary.
const HOT_SIDE_BITS: u32 = 9;
const HOT_SIDE: u32 = 1 << HOT_SIDE_BITS;
/// The window base of a table without the grid: past every 32-bit id, so
/// that no pair reaches the window (the base is 64 bits for it).
const NO_HOT_BASE: u64 = 1 << 32;
/// The first merges of a byte-level list that [`MergeTable::merges_build_up`]
/// reads before the walk is asked for, and the minimum merge count that starts
/// the walk on the sentencepiece path (where nothing is sampled): a list of
/// fewer merges is not walked on either path.
pub(super) const WHOLE_SAMPLE: usize = 32;
/// The merges of the sample that must build on bytes and on each other
/// for the walk to start: a list in learned order builds nearly all of its
/// first merges so, a reversed or shuffled one next to none.
pub(super) const WHOLE_SAMPLE_BUILT: usize = 24;
/// The ranks of a window of the walk, which is judged on what it proves.
pub(super) const WHOLE_STEP: usize = 4096;
/// The walk stops after a window that proves fewer than one of its merges
/// in this many: a vocabulary in learned order proves nearly every merge.
pub(super) const WHOLE_SHARE: usize = 4;
/// An empty entry of the pair table; no pair of ids has this key.
const EMPTY_KEY: u64 = u64::MAX;
/// No neighbour, in the linked list of a long piece.
const NONE: u32 = u32::MAX;

/// One merge as the table stores it, in one word: the rank in the high half
/// and the id the merge produces in the low half, so that a pair's lookup
/// answers both with the one load. [`Merge::NONE`] stands for a pair that is
/// no merge; its rank reads [`NO_RANK`]. A table gives one rank one product:
/// a short merge's key orders by both before the position (see
/// [`SHORT_KEY_BITS`]).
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

/// One entry of the pair table: the pair's key, `a << 32 | b` or
/// [`EMPTY_KEY`], and its merge; sixteen bytes, [`BUCKET`] to a [`Bucket`].
/// Before this layout the table kept the keys, the ranks and the products in
/// three arrays and a dense grid of the small-id pairs in front of them: a
/// lookup on a cold piece read the key, then the rank, then the product by
/// rank, three lines each a memory latency apart, and the grid's branch
/// mispredicted on every round that mixed byte pairs with the pairs of
/// products (measured: the merge was a third of a cold encode, most of it
/// those reads).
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

/// One bucket of the pair table: [`BUCKET`] entries on one cache line, the
/// alignment the type's own. A boxed slice of entries is aligned to an entry,
/// so whether a bucket shared a line was the allocator's to decide, and one
/// that hands large blocks back sixteen bytes past a line (the system
/// allocator, under the tests and the crate's benches) had every bucket span
/// two.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Bucket([Entry; BUCKET]);

const _: () = assert!(size_of::<Entry>() == 16);
const _: () = assert!(size_of::<Bucket>() == 64);

impl Bucket {
    const EMPTY: Self = Self([Entry::EMPTY; BUCKET]);
}

/// Which tokens stand for the bytes a byte-level piece starts from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ByteTokens {
    /// GPT-2's alphabet: a character per byte.
    Alphabet,
    /// Sentencepiece's `<0xHH>` tokens (a piece of such a vocabulary starts
    /// from character symbols instead, see [`MergeTable::merge_symbols`];
    /// the table carries no hot grid).
    Hex,
}

/// The merges of one byte-level BPE model; see the module documentation.
pub(super) struct MergeTable {
    /// The id of each byte's token ([`NO_BYTE_TOKEN`] for a byte without one).
    byte_ids: [u32; 256],
    /// The bytes the vocabulary has no token for, when it lacks any: on the
    /// byte-level path a piece that holds one is the model's to merge (see
    /// [`Self::lacks_a_token_for`]); the character symbols' table never
    /// reaches one (see `CharSymbols::from_model`). `None` over a complete
    /// alphabet, the usual case.
    missing: Option<Box<[bool; 256]>>,
    /// `hot[(a - hot_base) << HOT_SIDE_BITS | (b - hot_base)]`: the merge of
    /// the pair `(a, b)` when both ids are within [`HOT_SIDE`] of the window
    /// base, the least byte token's id ([`Merge::NONE`] for a pair that is
    /// no merge), the only place such a pair is recorded. The vocabularies
    /// in use number their byte tokens together (the first 256 ids, or 3 to
    /// 258, or 1000 to 1255) and the merges' products right after them in
    /// rank order, so the window holds the pairs of the most frequent
    /// operands of any text, the bytes and the products of the first merges,
    /// and a lookup there is one indexed load without the filter word, the
    /// hash and the bucket line. Counted on first-sight text, a quarter to
    /// two fifths of a merge's pair lookups fall in the window (more on
    /// short texts and on vocabularies whose first merges cover more of the
    /// text); the cold pass runs 0.8-2.6 % fewer instructions per token by
    /// cell (1.6-2.3 % by size-class median) from 256 B to 32 KB over four
    /// vocabularies for it, its cache fills unchanged, the warm pass
    /// untouched (it merges nothing). Before this grid a 256 x 256 grid by
    /// byte answered the first round's byte pairs alone, the same pairs
    /// recorded in the buckets too. Empty for a table whose pieces start
    /// from character symbols ([`ByteTokens::Hex`]): their first round reads
    /// the bucket table ([`Self::merge_symbols`]), and the grid's 2 MiB per
    /// loaded vocabulary stay unspent.
    hot: Box<[Merge]>,
    /// The first id of the hot grid's window, the least byte token's id;
    /// [`NO_HOT_BASE`] for a table without the grid.
    hot_base: u64,
    /// The pairs outside the hot grid's window, open-addressed by bucket with
    /// linear probing over whole buckets: a pair's key hashes to a bucket of
    /// [`BUCKET`] entries on one cache line, and a lookup walks it to the key
    /// or the first empty entry, going on to the next bucket only when every
    /// entry holds another pair (see [`Self::merge_of`]).
    buckets: Box<[Bucket]>,
    /// The pairs' filter: one 64-bit word per pair key and two bits of it,
    /// set by [`Self::insert`], [`PAIR_FILTER_BITS_PER_MERGE`] bits per
    /// merge at least (64-512 KiB for the vocabularies in use, a table the
    /// second-level cache keeps). A pair with either bit clear was never
    /// inserted, and [`Self::merge_of`] answers it from that one line; a
    /// pair with both set goes on to its bucket, which answers as before, so
    /// a false positive (about one pair in twenty at the tightest rounding)
    /// costs what every lookup cost. Measured on first-sight text: half of a
    /// merge's pair lookups are pairs that are no merge, and each read a
    /// bucket line of a 2-16 MiB table from the last-level cache or memory;
    /// with the filter the cold cells of the encode bar read 3 to 18 %
    /// faster from 2 KB texts on (1 to 10 % by class median) and the warm
    /// cells unchanged (a warm text merges nothing).
    pair_filter: Box<[u64]>,
    /// Bits a key's filter hash is shifted right by to give its filter word;
    /// the filter holds `1 << (64 - pair_filter_shift)` words.
    pair_filter_shift: u32,
    /// Merges the table holds.
    merges: usize,
    /// The characters of a multi-byte script a piece may start from as one
    /// symbol each instead of from their bytes, with the cuts between them
    /// (see `preformed`); empty for a table whose vocabulary proves none.
    /// Behind a `Box`: the table's own struct keeps the layout of its hot
    /// fields (the byte ids, the grid, the buckets, the filter).
    preformed: Box<Preformed>,
    /// The model's `ignore_merges`: a piece that is a token is that token,
    /// looked up before any merge (by the caller, in the model's vocabulary).
    pub(super) ignore_merges: bool,
    /// The calls of [`Self::read_through`], for the test of who reads.
    #[cfg(test)]
    pub(super) reads: super::AtomicUsize,
    /// The calls of [`Self::tokens_merged_whole`], for the test of which
    /// loads walk the merges.
    #[cfg(test)]
    pub(super) walks: super::AtomicUsize,
}

/// The tokens [`MergeTable::tokens_merged_whole`] proved, a bit per id.
pub(super) struct WholeTokens(Box<[u64]>);

impl WholeTokens {
    /// Whether `id` merges whole from its own leaves.
    #[inline]
    pub(super) fn holds(&self, id: u32) -> bool {
        self.0
            .get(id as usize / 64)
            .is_some_and(|word| word >> (id % 64) & 1 != 0)
    }
}

/// The model's `merges` field read back: `[[a, b], ...]` in rank order.
#[derive(Deserialize)]
#[serde(transparent)]
struct SerializedMerges<'a>(#[serde(borrow)] Vec<(Cow<'a, str>, Cow<'a, str>)>);

impl MergeTable {
    /// The table of `model`'s merges, with `tokens` as the spelling of its
    /// byte tokens, or why the model's own merge stays in place for the
    /// path's misses.
    ///
    /// `read` is what the file's one-pass read saw of the model (its merges
    /// as ids, its largest id), so that neither is read back from the built
    /// model; `None` for a model built in memory.
    pub(super) fn from_model<M: Model + ModelView>(
        view: &M,
        tokens: ByteTokens,
        read: Option<&ReadBpe>,
    ) -> Result<Self, Declined> {
        // The view answers for the byte tokens where the section's model was
        // not built.
        let model = view.wrapper();
        let ModelWrapper::BPE(bpe) = model else {
            return Err(Declined::from("the model is not BPE"));
        };
        if bpe.dropout.is_some_and(|dropout| dropout > 0.0) {
            return Err(Declined::from("the model merges with dropout"));
        }
        // An empty prefix or suffix leaves every symbol as it is, as none does.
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
            // A vocabulary without a token for a byte (some lack one for a
            // byte no text of theirs holds): on the byte-level path the
            // pieces that hold it stay the model's, every other piece merges
            // here; the character symbols' table spells a byte only for a
            // character that is no token, and declines a missing byte that
            // could be reached (`CharSymbols::from_model`).
            byte_ids[byte] = match view.token_to_id(&spelling) {
                Some(id) => id,
                None => {
                    missing.get_or_insert_with(|| Box::new([false; 256]))[byte] = true;
                    NO_BYTE_TOKEN
                }
            };
        }
        // The merges as ids: what the file's one-pass read resolved, else
        // read back from the model (a model built in memory, a vocabulary and
        // merges pair, a merge the read could not resolve).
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
            // The least rank of a merge that takes each id as an operand.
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
            // The byte each alphabet character stands for, by character.
            let alphabet = super::bytes_char();
            let mut byte_of =
                vec![None; alphabet.iter().map(|&c| c as usize).max().unwrap_or(0) + 1];
            for (byte, &c) in alphabet.iter().enumerate() {
                byte_of[c as usize] = Some(byte as u8);
            }
            // The entries borrowed from the read's listing when it has one,
            // by id where the read says the ids are the range, else through
            // a clone of the vocabulary map.
            let entries = entries_of(bpe, read);
            // A token stands for a byte per character, so its text bounds its
            // bytes: the listing's text, all of them (none without a listing).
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

    /// The model's merges as ids (left, right, product; the rank is the
    /// index), read back through the model's `Serialize` (see `serialized`:
    /// the merges alone, so a vocabulary with gaps in its ids does not have
    /// the library warn about them at every load) and resolved in its
    /// vocabulary; or why they cannot be.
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

    /// [`Self::merges_of`] of a model, for the tests of the seed's proof.
    #[cfg(test)]
    pub(super) fn merges_of_model(model: &ModelWrapper) -> Vec<[u32; 3]> {
        let ModelWrapper::BPE(bpe) = model else {
            return Vec::new();
        };
        Self::merges_of(model, bpe).expect("the merges resolve")
    }

    /// The table of a tiktoken vocabulary's merges (see the module
    /// documentation), or why the file's own encoder stays in place: a byte
    /// without a token, a token that is no two tokens' concatenation, or a
    /// token its own bytes do not merge back into (the file's encoder looks
    /// a whole piece up before it merges; the table does not, so every token
    /// must be the merge of its bytes for the two to agree on every piece).
    /// The table pre-forms characters as a model's does (see `preformed`):
    /// the tokens are raw bytes already, and an id's least operand rank is
    /// the least rank of a split that takes it as either half.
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
        // A rank is a merge's rank and its product at once; it is bounded as
        // the decode table of such a file is, and that bound stays under
        // what a short merge's key carries of a rank: the last rank is
        // `MAX_RANKS - 2` at the most, as for a model (see `MAX_RANKS`).
        const _: () = assert!(MAX_BYTE_LEVEL_TABLE_IDS < MAX_RANKS);
        if ranks_end > MAX_BYTE_LEVEL_TABLE_IDS {
            return Err(Declined::from(format!(
                "ranks up to {ranks_end} on a table bounded at {MAX_BYTE_LEVEL_TABLE_IDS}"
            )));
        }
        // Every split of every token into two tokens, at the token's rank.
        // `root[rank]` is where the token's splits start; the proof below
        // turns it into the split the token's merge ends with.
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
                // The longer half is less often a token than the shorter: it
                // is looked up first, and the shorter only where it is one.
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
        // A token is the merge of its bytes when two halves that are each the
        // merge of their own bytes join last: their own steps run in rising
        // rank unless a pair across the cut merges first, and such a pair is a
        // node of the left half's right spine beside one of the right half's
        // left spine. A token no split proves keeps the full merge below.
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
                    // Undo the side formed last: the higher rank, the right
                    // one on a tie. The pair that stood until that step
                    // merges first if it ranks lower, or equal where the
                    // step is the right side's (the leftmost of a tie wins).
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
        // The least rank of a merge that takes each id as an operand: every
        // split the table holds is such a merge, at the token's rank.
        let mut min_operand = vec![NO_RANK; ranks_end];
        for &(left, right, rank) in &splits {
            min_operand[left as usize] = min_operand[left as usize].min(rank);
            min_operand[right as usize] = min_operand[right as usize].min(rank);
        }
        // The tokens in rank order, placed and not sorted: the analysis
        // orders them by id, one pass where they come in order. A token
        // another of its rank displaces goes after the placed ones.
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

    /// An empty table sized for `merges` pairs, with the hot grid when `hot`
    /// (a table whose merges start from bytes); the caller sets the grid's
    /// window base once it knows the byte ids.
    fn with_capacity(merges: usize, ignore_merges: bool, hot: bool) -> Self {
        // Buckets for a load of one half at most, two at least: a probe
        // always meets an empty entry. Exactly as many as that needs: the
        // first-bucket pick multiplies the hash by the count, so the count
        // need not be a power of two.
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

    /// Bytes the table holds, for the load log.
    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>()
            + size_of_val(&*self.hot)
            + size_of_val(&*self.buckets)
            + self.pair_filter_bytes()
            + self.preformed.bytes()
            + self.missing.as_deref().map_or(0, size_of_val)
    }

    /// Characters of the vocabulary a piece may start from as one symbol.
    pub(super) fn preformed_characters(&self) -> usize {
        self.preformed.characters()
    }

    /// Bytes of the pair filter.
    fn pair_filter_bytes(&self) -> usize {
        size_of_val(&*self.pair_filter)
    }

    /// The id of `byte`'s token ([`NO_BYTE_TOKEN`] for a byte without one).
    #[inline(always)]
    pub(super) fn byte_id(&self, byte: u8) -> u32 {
        self.byte_ids[usize::from(byte)]
    }

    /// Whether the vocabulary has no token for `byte`.
    pub(super) fn lacks_a_token_for_byte(&self, byte: u8) -> bool {
        self.byte_ids[usize::from(byte)] == NO_BYTE_TOKEN
    }

    /// Whether `piece` holds a byte the vocabulary has no token for: such a
    /// piece is the model's to merge (the table has no id for that byte).
    /// A table over a complete alphabet answers without a look at the piece.
    #[inline]
    pub(super) fn lacks_a_token_for(&self, piece: &[u8]) -> bool {
        self.missing
            .as_ref()
            .is_some_and(|missing| piece.iter().any(|&byte| missing[usize::from(byte)]))
    }

    /// Bytes the vocabulary has no token for (0 over a complete alphabet),
    /// for the load log.
    pub(super) fn missing_bytes(&self) -> usize {
        self.missing
            .as_ref()
            .map_or(0, |missing| missing.iter().filter(|&&gone| gone).count())
    }

    /// Pairs the table was built from (one per merge of a model; one per
    /// split of a token into two tokens of a tiktoken vocabulary, the splits
    /// of one token sharing its rank).
    pub(super) fn merges(&self) -> usize {
        self.merges
    }

    /// The bucket a pair key's walk starts at: the high word of the key's
    /// hash times the bucket count, so the table holds exactly the buckets
    /// its merges need and not the next power of two (a table of 269-322k
    /// merges held 16 MiB where 8-10 are used). The count is the slice's
    /// own length, kept in one place.
    #[inline(always)]
    fn first_bucket(&self, key: u64) -> usize {
        // Fibonacci hashing spreads the pair's two ids over the high bits;
        // the high word of the hash times the count maps them onto the
        // buckets without a power-of-two count (one multiplication).
        let hash = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((u128::from(hash) * self.buckets.len() as u128) >> 64) as usize
    }

    /// The bucket after `bucket` in the walk, the first after the last.
    #[inline(always)]
    fn next_bucket(&self, bucket: usize) -> usize {
        let next = bucket + 1;
        if next == self.buckets.len() {
            0
        } else {
            next
        }
    }

    /// The filter word of a pair key and its two bits: the hash's high bits
    /// pick the word, its low twelve the two bit positions.
    #[inline(always)]
    fn pair_filter_slot(&self, key: u64) -> (usize, u64) {
        let hash = key.wrapping_mul(PAIR_FILTER_MULTIPLIER);
        let word = (hash >> self.pair_filter_shift) as usize;
        let bits = 1u64 << (hash & 63) | 1u64 << (hash >> 6 & 63);
        (word, bits)
    }

    /// Whether the pair `(a, b)` passes the filter: every inserted pair does,
    /// a pair never inserted rarely.
    #[cfg(test)]
    fn pair_filter_admits(&self, a: u32, b: u32) -> bool {
        let (word, bits) = self.pair_filter_slot(Self::pair_key(a, b));
        self.pair_filter[word] & bits == bits
    }

    /// The key of the pair `(a, b)` in the bucket table.
    #[inline(always)]
    fn pair_key(a: u32, b: u32) -> u64 {
        u64::from(a) << 32 | u64::from(b)
    }

    /// The index of the pair `(a, b)` in the hot grid when both ids are in
    /// its window (one compare: the side is a power of two, and the base of
    /// a table without the grid is past every id).
    #[inline(always)]
    fn hot_index(&self, a: u32, b: u32) -> Option<usize> {
        let (x, y) = (
            u64::from(a).wrapping_sub(self.hot_base),
            u64::from(b).wrapping_sub(self.hot_base),
        );
        ((x | y) < u64::from(HOT_SIDE)).then_some((x as usize) << HOT_SIDE_BITS | y as usize)
    }

    /// Records `(a, b)` as `merge`; a pair recorded twice keeps the later
    /// merge, as the model's merge map does. The only writer of the grid and
    /// the buckets: it fills a bucket from its first entry and nothing removes
    /// an entry, which the lookup's walk ([`Self::merge_of`]) rests on.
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

    /// Every merge of a table without the grid, as its operands, in rank
    /// order: what the model's own merge map holds, read back from the
    /// buckets for a model that is built after the load.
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

    /// The tokens of `0..tokens` whose own leaves merge to them whole under
    /// the table, as far as a walk of `merges` (the merges the table was made
    /// of, in rank order: the file's read of them) proves it: the
    /// vocabulary seed takes a proven token's id as its ids without merging
    /// its symbols (`NativeEncoder::vocabulary_seed_proven`), and merges the
    /// symbols of every token the walk does not prove. The set may miss tokens
    /// that merge whole; it holds none that does not.
    ///
    /// The proof is the one [`Self::from_ranks`] runs. A merge `(a, b)` of
    /// rank `r` proves its product when each half is a leaf (see below) or
    /// was proven at a rank under `r`, and no pair across the cut merges first.
    /// Within each half the merges run in rising rank (every merge of a
    /// proven token ranks over the merges that formed its halves, so the
    /// least pair the merge can take next ranks over the one it took), and
    /// the pair across the cut changes only when the left half's last symbol
    /// or the right half's first one forms: the walk undoes the side formed
    /// last (the higher rank; of one token formed on both sides, the right
    /// one, as the leftmost of a tie merges first) and checks that the pair
    /// across the cut before that step did not merge first, down to the two
    /// halves' leaves.
    ///
    /// The table keeps a pair listed twice at its later rank, so a merge
    /// proves only at the rank the table holds its pair at.
    ///
    /// The walk is paid as it goes: nothing is built for ranks it has not
    /// reached, and it judges each window of [`WHOLE_STEP`] ranks on its own,
    /// stopping after the first that proves fewer than one merge in
    /// [`WHOLE_SHARE`] of its own (the merges of a list past its learned
    /// order prove next to nothing). A stop keeps what the walk proved
    /// before it. Holds `tokens` ids of state while it runs; the answer is a
    /// bit per token.
    ///
    /// `leaves` are the tokens a piece starts from: the bytes' tokens on the
    /// byte-level path ([`Self::byte_tokens`]), the characters' tokens on
    /// the sentencepiece path (`CharSymbols::char_tokens`). A proven
    /// token's halves, taken apart down to leaves, spell it (each product is
    /// the vocabulary's entry for its halves' spellings joined), so on a
    /// vocabulary with one spelling an id the leaves are the symbols the
    /// merge of its spelling starts from.
    #[inline(never)]
    pub(super) fn tokens_merged_whole(
        &self,
        merges: &[[u32; 3]],
        tokens: usize,
        leaves: impl Iterator<Item = u32>,
    ) -> WholeTokens {
        // A token's state: unset, a leaf, or two over the rank of the merge
        // that proved it (zero for unset, so that the list is a zeroed
        // allocation rather than a fill).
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
        // Windows of `WHOLE_STEP` ranks, each judged on what it proves.
        let mut first = 0;
        while first < merges.len() {
            let end = merges.len().min(first + WHOLE_STEP);
            let mut proven = 0usize;
            let mut at = first;
            while at < end {
                let [a, b, product] = merges[at];
                // Ranks stay under `MAX_RANKS`: they fit a rank.
                let rank = at as u32;
                at += 1;
                // Each half formed (a leaf, or proven at a lower rank: the
                // walk runs in rank order), the product not formed yet, and
                // the table holding the pair at this rank (a pair listed
                // again it keeps at its later listing).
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
                        // The left half's last symbol formed last: before it,
                        // its right half stood beside `y`, and that pair must
                        // not merge first (an equal rank is the same pair, to
                        // the right of the one that forms `x`).
                        let step = of_x - 2;
                        let half = merges[step as usize][1];
                        if self.merge_of(half, y).rank() < step {
                            break false;
                        }
                        x = half;
                        of_x = formed[half as usize];
                    } else {
                        // The right half's first symbol formed last: the pair
                        // before it is `x` beside its left half, which must
                        // rank over it (an equal rank is the same pair, to the
                        // left of the one that forms `y`, and merges first).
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
                // A stop keeps what was proven: each proof read the table's
                // own ranks only.
                return whole;
            }
            first = end;
        }
        whole
    }

    /// Whether at least [`WHOLE_SAMPLE_BUILT`] of the first [`WHOLE_SAMPLE`]
    /// merges take two halves that are each a byte's token in the grid's
    /// window or the product of an earlier merge of the sample: what the
    /// first merges of a list in learned order do (they join bytes, then
    /// what those formed), and what a reversed or shuffled list does not
    /// (its first merges join long tokens), so the load walks the merges
    /// only where this holds (`NativeEncoder::walks_merges`, while the
    /// file's read of the merges is at hand). A list of fewer merges is not
    /// walked. Reads the byte ids and the sample; holds nothing.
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

    /// The tokens of the bytes, the leaves of the byte-level walk.
    pub(super) fn byte_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.byte_ids.iter().copied()
    }

    /// Reads one word of every line of the table, the buckets first, then
    /// the grid and the filter (the small, hot tables last, so they stay in
    /// the nearer caches), and keeps nothing: the end of a load
    /// (`NativeEncoder::rehearse`) and an early encode of a thread with
    /// the encoder call it so that the table's lines come in as one stream
    /// then rather than one dependent probe at a time during the first-sight
    /// pieces of the texts after it. In a fresh process the table was built
    /// at load and the rest of the load pushed it out; measured on the
    /// encode bar, the probes of a 256-byte cold text were 1.5 fills from
    /// memory per token against 0.16 from the last-level cache, and this read
    /// takes 10-20 % off those cells (16 % by median) and 8 % by median off
    /// the 2 KB ones, nothing measurable from 32 KB up, against a parent that
    /// has the pair filter, for 0.3-0.5 ms at the load and at most once per
    /// thread per encoder on a 128-151k-merge table.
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
        // The loads stay: the sum is observed.
        std::hint::black_box(sum);
    }

    /// The merge of the pair `(a, b)`, [`Merge::NONE`] when it is none: the
    /// hot grid by index when both ids are in its window, else the pair's
    /// filter word (a pair never inserted is answered there), then the
    /// bucket the key hashes to, entry by entry up to the key or the first
    /// empty entry, and the buckets after it while a bucket is full of other
    /// pairs. The walk rests on [`Self::insert`] filling a bucket from its
    /// first entry and on no entry ever being removed: no bucket holds an
    /// empty entry before a live one.
    #[inline(always)]
    fn merge_of(&self, a: u32, b: u32) -> Merge {
        match self.hot_index(a, b) {
            Some(at) => self.hot[at],
            None => self.merge_of_bucketed(a, b),
        }
    }

    /// [`Self::merge_of`] for a pair outside the hot grid's window.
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
            // Most lookups end after one or two compares of the one line
            // (a bucket holds two or fewer at the table's load).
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

    /// Appends the ids `piece` merges to under the table: the model's
    /// `tokenize` of the piece's byte-level alphabet form, minus its strings
    /// (and minus the whole-piece lookup of `ignore_merges`, the caller's).
    ///
    /// Never inlined: with its one call site the merge was inlined into the
    /// piece lookup, whose frame then carried the arrays of the short loop
    /// and the heap of the long one on every piece, hits included (4 to 6
    /// instructions more per token on warm text, at identical work). As a
    /// call, a hit pays nothing for the merge and a miss pays the call.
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

    /// The merge of a piece from its bytes' tokens: on stack arrays up to
    /// [`SHORT_PIECE_SYMBOLS`], on the heap beyond.
    #[inline(always)]
    fn merge_bytes(&self, piece: &[u8], ids: &mut Vec<u32>) {
        let symbols = piece.iter().map(|&byte| self.byte_ids[usize::from(byte)]);
        if piece.len() <= SHORT_PIECE_SYMBOLS {
            self.merge_short(symbols, piece.len(), ids);
        } else {
            self.merge_long(symbols, ids);
        }
    }

    /// The merge of a piece from its characters (see `preformed`): a symbol
    /// per character that pre-forms and a byte's token for every other
    /// byte, cut into segments between two pre-formed characters no token
    /// holds adjacent, each segment merged on its own (a segment with more
    /// symbols than the stack arrays hold merges from its bytes: it merges
    /// the same on its own as inside the piece). `false`, and nothing
    /// appended, when no character of the piece pre-forms, when the piece
    /// does not pay off (its first multi-byte character's block holds too
    /// few pre-formable characters for the piece's length) or when nothing
    /// pre-forms under the vocabulary: the caller merges from the bytes
    /// then. The caller sends a cold piece of a unit that holds a non-ASCII
    /// byte here first (a piece of an ASCII unit never comes); an ASCII
    /// piece of a mixed unit leaves at the pays-off test. A piece from the
    /// stages over the byte-level image is not always whole text (a cut may
    /// fall inside a character): a byte outside a whole character is its own
    /// symbol here, as under the byte merge.
    #[inline(never)]
    pub(super) fn merge_preformed(&self, piece: &[u8], ids: &mut Vec<u32>) -> bool {
        // Every symbol takes at least one byte of the piece, so a piece of
        // at most `SHORT_PIECE_SMALL` bytes fits a segment of that many
        // symbols and never outgrows it.
        if piece.len() <= SHORT_PIECE_SMALL {
            self.merge_preformed_in::<SHORT_PIECE_SMALL, false>(piece, ids)
        } else {
            self.merge_preformed_in::<SHORT_PIECE_SYMBOLS, true>(piece, ids)
        }
    }

    /// [`Self::merge_preformed`] over a segment of `N` symbols, out of line
    /// so each segment size keeps its own stack frame and body: a segment
    /// is read only below its count of symbols, so its size bounds what it
    /// holds and nothing else, and `CAN_OVERFLOW` is `false` where the
    /// piece's length fits `N`.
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
                // A byte outside a whole character: a piece from the stages
                // over the byte-level image may begin on a continuation byte
                // or end inside a character (see `pieces_in_alphabet`), and a
                // bare byte string merges as bytes; such a byte is its own
                // symbol, as the byte merge has it.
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

    /// One segment of [`Self::merge_preformed`]: its `n` symbols, or its
    /// `bytes` when it outgrew the arrays.
    #[inline(always)]
    fn merge_segment<const CAN_OVERFLOW: bool>(
        &self,
        segment: &[u32],
        n: usize,
        overflow: bool,
        bytes: &[u8],
        ids: &mut Vec<u32>,
    ) {
        // Every symbol takes at least one byte, so a piece short enough for
        // the short segment never outgrows it.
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

    /// Merges two initial symbols directly without stack arrays.
    #[inline(always)]
    fn merge_pair(&self, a: u32, b: u32, ids: &mut Vec<u32>) {
        let m = self.merge_of(a, b);
        if m == Merge::NONE {
            ids.extend_from_slice(&[a, b]);
        } else {
            ids.push(m.product());
        }
    }

    /// Merges three initial symbols directly: the pair of lesser rank merges
    /// first (leftmost on a rank tie), and the remaining pair merges by
    /// [`Self::merge_pair`].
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

    /// Merges `n` (`26..=N`) initial `symbols` via [`ShortMergeChunked`], kept
    /// out of line so smaller arms do not carry its stack arrays.
    #[inline(never)]
    fn merge_chunked<const N: usize, const C: usize>(
        &self,
        symbols: impl Iterator<Item = u32>,
        n: usize,
        ids: &mut Vec<u32>,
    ) {
        ShortMergeChunked::<N, C>::of(symbols, n).run(self, ids);
    }

    /// Appends the ids `symbols` merge to under the table: initial symbols
    /// of any kind, a character's token or a byte's, as the model's
    /// `merge_word` makes them for a vocabulary with byte fallback (see
    /// `sentencepiece`); the merge is the one of a piece.
    #[inline(never)]
    pub(super) fn merge_symbols(&self, symbols: &[u32], ids: &mut Vec<u32>) {
        match *symbols {
            [] => {}
            [a] => ids.push(a),
            [a, b] => self.merge_pair(a, b, ids),
            [a, b, c] => self.merge_triple(a, b, c, ids),
            _ => {
                let n = symbols.len();
                // Keep this ladder separate from `Self::merge_short`: a shared
                // `#[inline(always)]` helper grows `merge_symbols` by 1,921 B
                // (inlining `merge_long`) and adds +0.16..+0.29 % on 9..=16-symbol
                // pieces (`gemma-4` 16-symbol 256 B +0.294 % / +184, `gemma-3`
                // +0.286 % / +184, 2 KB +0.282 % / +1,581). Both entries are pinned
                // across 1..=140 symbols by
                // `every_short_merge_arm_and_chunk_boundary_merges_to_the_models_ids`.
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

    /// The merge of `n` (`1..=SHORT_PIECE_SYMBOLS`) initial `symbols` without
    /// heap allocations: 1 to 3 directly (`merge_pair` and `merge_triple`), 4
    /// to [`SHORT_PIECE_FLAT`] as a flat [`ShortMerge`] (8, 16 or 32 slots),
    /// and 26 to [`SHORT_PIECE_SYMBOLS`] as a [`ShortMergeChunked`] (32, 64 or
    /// 128 slots). `n` is the iterator's length, passed by the caller: taken
    /// from the iterator it cost one to two instructions per token on cold
    /// text.
    fn merge_short(
        &self,
        mut symbols: impl ExactSizeIterator<Item = u32>,
        n: usize,
        ids: &mut Vec<u32>,
    ) {
        debug_assert_eq!(symbols.len(), n);
        // Keep this ladder separate from `Self::merge_symbols`: a shared
        // `#[inline(always)]` helper grows `merge_symbols` by 1,921 B
        // (inlining `merge_long`) and adds +0.16..+0.29 % on 9..=16-symbol
        // pieces (`gemma-4` 16-symbol 256 B +0.294 % / +184, `gemma-3`
        // +0.286 % / +184, 2 KB +0.282 % / +1,581). Both entries are pinned
        // across 1..=140 symbols by
        // `every_short_merge_arm_and_chunk_boundary_merges_to_the_models_ids`.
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

    /// The merge of more initial symbols than a short merge's arrays hold,
    /// the model's own loop: a linked list of symbols and a min-heap of
    /// `(rank, position)` candidates, an entry taken only when the pair at
    /// its position is still the pair it was pushed for (the rank names the
    /// pair; the model compares the token the pair produces, which comes to
    /// the same, see the module docs).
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

    /// Merges `symbols` from the first round's `candidates` until none is
    /// left, and appends the ids to `ids`.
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

/// Appends `symbol` to a segment of [`MergeTable::merge_preformed`], or
/// marks the segment as outgrown.
#[inline(always)]
fn push_symbol(segment: &mut [u32], n: &mut usize, overflow: &mut bool, symbol: u32) {
    if *n < segment.len() {
        segment[*n] = symbol;
        *n += 1;
    } else {
        *overflow = true;
    }
}

/// The merge of a short piece: the live symbols as a linked list over arrays
/// of `N` (a multiple of eight, at most [`SHORT_PIECE_SYMBOLS`]), and for
/// each live symbol the key of the pair it starts with its right neighbour,
/// its merge over its position (no merge from [`NO_MERGE`]), so that the least
/// key names the next merge: the least rank and, among its repeats, the
/// leftmost position (the rule of the module documentation). A merge unlinks
/// the right symbol, writes the product, looks up the two pairs the product
/// now forms, and takes the minimum over the other keys while those lookups
/// are in flight (their latency is the merge's critical path otherwise); the
/// minimum of eight keys is a tree of seven minima, without a branch per
/// key. This replaces a scan over the ranks of arrays of sixteen that moved
/// the symbols past each merge down by one: a run of six CJK ideographs or
/// a word of a script without word spaces took the heap path, with its two
/// allocations.
struct ShortMerge<const N: usize> {
    symbols: [u32; N],
    /// The key of the pair each live symbol starts (see [`Self::set_pair`]).
    keys: [u64; N],
    /// The live neighbours by position: `next` of the last symbol is `n`,
    /// `prev` of the first is 255, both past every position.
    next: [u8; N],
    prev: [u8; N],
    /// Initial symbols.
    n: usize,
}

/// Initial `next` links (`[1, 2, ..., N]`) for a short merge of `N` slots.
const fn init_next<const N: usize>() -> [u8; N] {
    let mut links = [0u8; N];
    let mut i = 0;
    while i < N {
        links[i] = (i + 1) as u8;
        i += 1;
    }
    links
}

/// Initial `prev` links (`[255, 0, 1, ..., N - 2]`) for a short merge of `N` slots.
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
    /// The list of the `n` initial `symbols` (`1..=N`), no pair looked up.
    #[inline(always)]
    fn of(symbols: impl Iterator<Item = u32>, n: usize) -> Self {
        const { assert!(N.is_multiple_of(8) && N <= SHORT_PIECE_SYMBOLS) };
        debug_assert!(0 < n && n <= N);
        // Two initializers by size: `N <= 16` writes links in the single
        // symbol loop so `ShortMerge::<16>` avoids a stack copy, while
        // `N >= 32` loads constant links with `zip` so LLVM avoids a
        // scalar fallback on 17..=19 symbols.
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

    /// Merges until no live pair is a merge, and appends the ids to `ids`.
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

    /// Merges from `best`, the least key of the first round, until no live
    /// pair is a merge, and appends the ids to `ids`. It borrows the state:
    /// taken by value it is copied here, even with both functions inlined.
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

    /// Merges the pair `key` names, by its position and its product, and
    /// answers the least key after it.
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

    /// Records the pair the symbol at `at` starts as `merge` over `at`, a
    /// key from [`NO_MERGE`] up for [`Merge::NONE`], and answers the key.
    #[inline(always)]
    fn set_pair(&mut self, at: usize, merge: Merge) -> u64 {
        let key = merge.0 << SHORT_KEY_BITS | at as u64;
        self.keys[at] = key;
        key
    }

    /// The least of the first `len` keys, a group of eight at a time (the
    /// slots from `len` on stay [`NO_KEY`], so a group is read whole).
    /// The first group stands before the loop: most pieces have no second.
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

/// Stack-array merge for pieces of 26 to [`SHORT_PIECE_SYMBOLS`] symbols
/// (`N = 8 * C`, `C` in `{4, 8, 16}`): maintains the minimum key of each
/// eight-key group in `chunk_min`, refreshing only the groups touched by
/// `left`, `at` and `dead` after each merge.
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
    /// The list of the `n` initial `symbols` (`1..=N`), no pair looked up.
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

    /// Merges until no live pair is a merge, and appends the ids to `ids`.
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

    /// Merges from `best`, the least key of the first round, across
    /// `active_chunks` groups until no live pair is a merge, and appends the
    /// ids to `ids`.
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

    /// Merges the pair `key` names, refreshes every touched group of
    /// `chunk_min`, and answers the least key across `active_chunks` groups.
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

/// The least of eight keys, as a tree of minima three deep rather than a
/// chain of seven: the next merge waits on it (see [`SHORT_KEY_BITS`]).
#[inline(always)]
fn least_of_eight(keys: &[u64; 8]) -> u64 {
    let [a, b, c, d, e, f, g, h] = *keys;
    a.min(b).min(c.min(d)).min(e.min(f).min(g.min(h)))
}

/// One symbol of a long piece's merge: its token id ([`NONE`] once merged
/// into its left neighbour: no vocabulary reaches that id) and its live
/// neighbours.
#[derive(Clone, Copy)]
struct Symbol {
    id: u32,
    prev: u32,
    next: u32,
}

#[cfg(test)]
mod tests;
