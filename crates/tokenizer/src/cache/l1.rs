//! Prefix cache split only at special tokens: they are atomic, so tokenize(prefix) +
//! tokenize(suffix) == tokenize(prefix + suffix) after one.

use std::{
    mem::{size_of, size_of_val},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use anyhow::anyhow;
use blake3;
use dashmap::DashMap;
use rayon::prelude::*;

use super::{activity::L1, sampler::Sampler};
use crate::{
    native::NativeEncoder,
    traits::{Encoder, Encoding, TokenIdType},
};

type Blake3Hash = [u8; 32];

/// The map's keyed hasher takes bytes 8 to 15 of the digest (byte 0 picks the shard); equality
/// compares all 32.
#[derive(Clone, Copy, PartialEq, Eq)]
struct MapKey(Blake3Hash);

impl std::hash::Hash for MapKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let mut word = [0; 8];
        word.copy_from_slice(&self.0[8..16]);
        state.write_u64(u64::from_le_bytes(word));
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Seed {
    pub(super) end: usize,
    pub(super) digest: Blake3Hash,
    pub(super) special: usize,
}

pub(super) type PrefixSeeds = Vec<Seed>;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Deeper {
    pub(super) next: Option<Seed>,
    pub(super) deepest: Option<Seed>,
    next_token_boundaries: usize,
    deepest_token_boundaries: usize,
}

impl Deeper {
    fn of(deeper: &[Seed]) -> Self {
        let (next, deepest) = match deeper {
            [] => return Self::default(),
            [deepest] => (None, *deepest),
            [next, .., deepest] => (Some(*next), *deepest),
        };
        let ended_by =
            |special: usize| deeper.iter().filter(|seed| seed.special == special).count();
        Self {
            next,
            deepest: Some(deepest),
            next_token_boundaries: next.map_or(0, |next| ended_by(next.special)),
            deepest_token_boundaries: ended_by(deepest.special),
        }
    }
}

pub(super) enum PrefixLookup {
    Hit(Arc<[TokenIdType]>, Seed, Deeper),
    Miss(PrefixSeeds),
}

const NUM_SHARDS: usize = 16;

/// Leftmost-longest is how the tokenizer's added-token extraction picks among overlapping
/// candidates, so a special token ending inside a longer one is no boundary.
pub(super) struct SpecialTokenBoundaries {
    automaton: Option<AhoCorasick>,
    strings: Vec<String>,
    ids: Vec<TokenIdType>,
}

const SPLICE_PROBES: [&str; 4] = ["ab", " x", "1 2", "\u{e9}t\u{e9}"];

impl SpecialTokenBoundaries {
    /// The matcher over `special_tokens` is for lookups only; a cache that also encodes needs
    /// [`Self::for_encoder`].
    pub(super) fn new<S: AsRef<str>>(special_tokens: &[S]) -> Self {
        Self::build(Self::distinct(special_tokens), Vec::new(), Vec::new())
    }

    fn distinct<S: AsRef<str>>(tokens: &[S]) -> Vec<String> {
        let mut distinct: Vec<String> = tokens
            .iter()
            .map(|token| token.as_ref().to_owned())
            .filter(|token| !token.is_empty())
            .collect();
        distinct.sort_unstable();
        distinct.dedup();
        distinct
    }

    pub(super) fn for_encoder<S: AsRef<str>, T: AsRef<str>, E: Encoder + ?Sized>(
        special_tokens: &[S],
        other_added_tokens: &[T],
        encoder: &E,
    ) -> Self {
        let specials = Self::distinct(special_tokens);
        let mut strings = Vec::with_capacity(specials.len());
        let mut ids = Vec::with_capacity(specials.len());
        let mut dropped = Vec::new();
        for token in specials {
            match Self::splices_exactly(&token, encoder) {
                Some(id) => {
                    strings.push(token);
                    ids.push(id);
                }
                None => dropped.push(token),
            }
        }
        if !dropped.is_empty() {
            tracing::debug!(
                kept = strings.len(),
                dropped = ?dropped,
                "special tokens the prefix cache does not split at: their splice is not the whole encode"
            );
        }
        // Dropped specials and other added tokens that can hide a matched one are matched too, so
        // no boundary falls where the tokenizer extracts a longer token whole.
        let mut pending: Vec<String> = Self::distinct(other_added_tokens)
            .into_iter()
            .chain(dropped)
            .filter(|token| !strings.contains(token))
            .collect();
        let mut included = strings.clone();
        let mut others = Vec::new();
        loop {
            let (hiding, rest): (Vec<String>, Vec<String>) = pending
                .into_iter()
                .partition(|token| Self::can_hide(token, &included));
            if hiding.is_empty() {
                break;
            }
            included.extend(hiding.iter().cloned());
            others.extend(hiding);
            pending = rest;
        }
        Self::build(strings, ids, others)
    }

    fn can_hide(token: &str, included: &[String]) -> bool {
        included.iter().any(|special| {
            token.contains(special.as_str())
                || (1..token.len())
                    .filter(|&at| token.is_char_boundary(at))
                    .any(|at| special.starts_with(&token[at..]))
        })
    }

    fn build(strings: Vec<String>, ids: Vec<TokenIdType>, others: Vec<String>) -> Self {
        if strings.is_empty() {
            return Self {
                automaton: None,
                strings,
                ids,
            };
        }
        let automaton = match AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(strings.iter().chain(&others))
        {
            Ok(automaton) => Some(automaton),
            Err(error) => {
                tracing::warn!(%error, "special-token boundary matcher not built; the prefix cache stays empty");
                None
            }
        };
        Self {
            automaton,
            strings,
            ids,
        }
    }

    fn splices_exactly<E: Encoder + ?Sized>(token: &str, encoder: &E) -> Option<TokenIdType> {
        let alone = encoder.encode(token, false).ok()?;
        let &[id] = alone.token_ids() else {
            return None;
        };
        for probe in SPLICE_PROBES {
            let whole = encoder
                .encode(&format!("{probe}{token}{probe}"), false)
                .ok()?;
            let head = encoder.encode(&format!("{probe}{token}"), false).ok()?;
            let mut spliced: Vec<TokenIdType> = head.token_ids().to_vec();
            Self::after_token_into(id, &format!("{token}{probe}"), encoder, &mut spliced).ok()?;
            if spliced != whole.token_ids() {
                return None;
            }
        }
        Some(id)
    }

    /// Encoded whole, so a pre-tokenizer that treats an input's first piece specially sees the text
    /// after the token as a later piece.
    fn after_token_into<E: Encoder + ?Sized>(
        id: TokenIdType,
        text: &str,
        encoder: &E,
        out: &mut Vec<TokenIdType>,
    ) -> anyhow::Result<()> {
        let encoding = encoder.encode(text, false)?;
        match encoding.token_ids() {
            [first, rest @ ..] if *first == id => {
                out.extend_from_slice(rest);
                Ok(())
            }
            _ => Err(anyhow!(
                "the special token at the boundary does not encode as itself in front of the segment"
            )),
        }
    }

    /// An error when the token does not come back as that one id in front: the splice is not exact
    /// for this input, and the caller falls back to the plain encode.
    pub(super) fn encode_segment_into<E: Encoder + ?Sized>(
        &self,
        from: &Seed,
        input: &str,
        to: usize,
        encoder: &E,
        out: &mut Vec<TokenIdType>,
    ) -> anyhow::Result<()> {
        let (Some(token), Some(&id)) = (self.strings.get(from.special), self.ids.get(from.special))
        else {
            return Err(anyhow!("a boundary without an encodable special token"));
        };
        let start = from
            .end
            .checked_sub(token.len())
            .filter(|&start| input.get(start..from.end) == Some(token.as_str()))
            .ok_or_else(|| anyhow!("the boundary does not end its special token"))?;
        Self::after_token_into(id, &input[start..to], encoder, out)
    }

    /// `None` where an id count differs (an encoder that also gives the id for other text): the
    /// caller then encodes segment by segment.
    pub(super) fn cut_ends(
        &self,
        input: &str,
        rest: &[TokenIdType],
        deeper: &Deeper,
    ) -> Option<(Option<usize>, usize)> {
        let deepest = deeper.deepest?;
        let deepest_id = *self.ids.get(deepest.special)?;
        let next_other = match deeper.next {
            Some(next) if next.special != deepest.special => {
                Some((next, *self.ids.get(next.special)?))
            }
            _ => None,
        };
        let other_id = next_other.map_or(deepest_id, |(_, id)| id);
        let (deepest_count, other_count) = rest
            .chunks(1 << 16)
            .map(|chunk| {
                chunk.iter().fold((0u32, 0u32), |(d, o), &each| {
                    (
                        d + u32::from(each == deepest_id),
                        o + u32::from(each == other_id),
                    )
                })
            })
            .fold((0usize, 0usize), |(d, o), (cd, co)| {
                (d + cd as usize, o + co as usize)
            });
        let ends_input = |seed: &Seed, id: TokenIdType| {
            rest.last() == Some(&id) && input.ends_with(self.strings[seed.special].as_str())
        };
        let ends_input_deepest = ends_input(&deepest, deepest_id);
        if deepest_count != deeper.deepest_token_boundaries + usize::from(ends_input_deepest) {
            return None;
        }
        if let Some((next, next_id)) = next_other {
            if other_count != deeper.next_token_boundaries + usize::from(ends_input(&next, next_id))
            {
                return None;
            }
        }
        let deepest_end = rest
            .iter()
            .rposition(|&id| id == deepest_id)
            .and_then(|last| {
                if ends_input_deepest {
                    rest[..last].iter().rposition(|&id| id == deepest_id)
                } else {
                    Some(last)
                }
            })?
            + 1;
        let next_end = match deeper.next {
            None => None,
            Some(_) => Some(rest.iter().position(|&id| id == other_id)? + 1),
        };
        Some((next_end, deepest_end))
    }

    pub(super) fn find(&self, text: &str) -> Vec<(usize, usize)> {
        let Some(automaton) = &self.automaton else {
            return Vec::new();
        };
        automaton
            .find_iter(text)
            .map(|found| (found.end(), found.pattern().as_usize()))
            .filter(|&(boundary, special)| special < self.strings.len() && boundary < text.len())
            .collect()
    }
}

/// Below every issued timestamp, so the eviction sampler takes it before any other it sees.
const STALE: u64 = 0;

#[derive(Clone, Copy)]
enum Recency {
    Fresh,
    Stale,
}

#[derive(Debug)]
struct CachedPrefix {
    tokens: Arc<[TokenIdType]>,
    last_accessed: AtomicU64,
    size_bytes: usize,
}

const ENTRY_OVERHEAD: usize =
    2 * size_of::<Blake3Hash>() + size_of::<CachedPrefix>() + 2 * size_of::<usize>();

/// The cache splices segments encoded without the flag and adds the frame once around the whole
/// result, so an appended token lands at the end of the input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SpecialTokenFrame {
    prepended: Vec<TokenIdType>,
    appended: Vec<TokenIdType>,
}

impl SpecialTokenFrame {
    pub(super) fn probe<E: Encoder + ?Sized>(encoder: &E) -> Option<Self> {
        let mut frame: Option<Self> = None;
        for probe in SPLICE_PROBES {
            let with = encoder.encode(probe, true).ok()?;
            let without = encoder.encode(probe, false).ok()?;
            let (with, without) = (with.token_ids(), without.token_ids());
            if without.is_empty() {
                return None;
            }
            let at = (0..=with.len().checked_sub(without.len())?)
                .find(|&at| with[at..at + without.len()] == *without)?;
            let found = Self {
                prepended: with[..at].to_vec(),
                appended: with[at + without.len()..].to_vec(),
            };
            match &frame {
                None => frame = Some(found),
                Some(known) if *known == found => {}
                Some(_) => return None,
            }
        }
        frame
    }

    pub(super) fn prepended(&self) -> &[TokenIdType] {
        &self.prepended
    }

    pub(super) fn appended(&self) -> &[TokenIdType] {
        &self.appended
    }
}

pub struct L1Cache {
    shards: Vec<Arc<DashMap<MapKey, CachedPrefix>>>,
    /// Also the lock that serializes admission, eviction and clear; busy writers skip caching.
    admission: Mutex<Vec<Blake3Hash>>,
    max_memory: usize,
    current_memory: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    fallbacks: AtomicU64,
    access_counter: AtomicU64,
    sampler: Sampler,
}

impl L1Cache {
    /// A cache that charges at most `max_memory` bytes.
    pub fn new(max_memory: usize) -> Self {
        let shards = (0..NUM_SHARDS).map(|_| Arc::new(DashMap::new())).collect();

        Self {
            shards,
            admission: Mutex::new(Vec::new()),
            max_memory,
            current_memory: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
            access_counter: AtomicU64::new(0),
            sampler: Sampler::new(),
        }
    }

    fn boundary_seeds(
        input: &str,
        special_tokens: &SpecialTokenBoundaries,
        add_special_tokens: bool,
    ) -> PrefixSeeds {
        let boundaries = special_tokens.find(input);
        if boundaries.is_empty() {
            return Vec::new();
        }

        static FLAG_KEYS: OnceLock<[Blake3Hash; 2]> = OnceLock::new();
        let flag_keys = FLAG_KEYS.get_or_init(|| {
            [
                *blake3::hash(&[0]).as_bytes(),
                *blake3::hash(&[1]).as_bytes(),
            ]
        });
        let mut key = flag_keys[usize::from(add_special_tokens)];
        let mut seeds = Vec::with_capacity(boundaries.len());
        let mut last_pos = 0;
        let bytes = input.as_bytes();
        for &(boundary_pos, special) in &boundaries {
            key = *blake3::keyed_hash(&key, &bytes[last_pos..boundary_pos]).as_bytes();
            seeds.push(Seed {
                end: boundary_pos,
                digest: key,
                special,
            });
            last_pos = boundary_pos;
        }
        seeds
    }

    /// Where the encoder drops a token, keys are chained over the boundaries the lookup walks, so
    /// the lookup finds what is stored.
    fn seeds_for_encoder<E: Encoder + ?Sized>(
        input: &str,
        tokenizer: &E,
        special_tokens: &[&str],
        add_special_tokens: bool,
    ) -> (SpecialTokenBoundaries, PrefixSeeds) {
        let splices =
            SpecialTokenBoundaries::for_encoder::<_, &str, _>(special_tokens, &[], tokenizer);
        if SpecialTokenBoundaries::distinct(special_tokens).len() == splices.strings.len() {
            let seeds = Self::boundary_seeds(input, &splices, add_special_tokens);
            return (splices, seeds);
        }
        let mut exact = splices.find(input).into_iter().peekable();
        if exact.peek().is_none() {
            return (splices, Vec::new());
        }
        let lookup = SpecialTokenBoundaries::new(special_tokens);
        let seeds: PrefixSeeds = Self::boundary_seeds(input, &lookup, add_special_tokens)
            .into_iter()
            .filter_map(|walked| {
                let (_, special) = exact.next_if(|&(end, _)| end == walked.end)?;
                Some(Seed { special, ..walked })
            })
            .collect();
        debug_assert!(
            exact.peek().is_none(),
            "a boundary the lookup does not walk"
        );
        (splices, seeds)
    }

    /// A prefix is found under another `special_tokens` list only where both give the same
    /// boundaries up to its end.
    pub fn longest_prefix_match(
        &self,
        input: &str,
        special_tokens: &[&str],
        add_special_tokens: bool,
    ) -> Option<(Arc<[TokenIdType]>, usize)> {
        let special_tokens = SpecialTokenBoundaries::new(special_tokens);
        match self.lookup_with_seeds(input, &special_tokens, add_special_tokens) {
            PrefixLookup::Hit(tokens, boundary, _) => Some((tokens, boundary.end)),
            PrefixLookup::Miss(_) => None,
        }
    }

    pub(super) fn lookup_with_seeds(
        &self,
        input: &str,
        special_tokens: &SpecialTokenBoundaries,
        add_special_tokens: bool,
    ) -> PrefixLookup {
        let seeds = Self::boundary_seeds(input, special_tokens, add_special_tokens);

        if seeds.is_empty() {
            self.misses.fetch_add(1, Ordering::Relaxed);
            L1.miss();
            return PrefixLookup::Miss(seeds);
        }

        for (at, &seed) in seeds.iter().enumerate().rev() {
            let shard_idx = Self::shard_of(&seed.digest);

            if let Some(entry) = self.shards[shard_idx].get(&MapKey(seed.digest)) {
                entry
                    .last_accessed
                    .store(self.next_timestamp(), Ordering::Relaxed);

                self.hits.fetch_add(1, Ordering::Relaxed);
                L1.hit(seed.end);
                return PrefixLookup::Hit(
                    Arc::clone(&entry.tokens),
                    seed,
                    Deeper::of(&seeds[at + 1..]),
                );
            }
        }

        self.misses.fetch_add(1, Ordering::Relaxed);
        L1.miss();
        PrefixLookup::Miss(seeds)
    }

    /// Insert geometrically spaced prefixes plus the deepest special-token boundary, subject to
    /// admission.
    pub fn insert_at_boundaries<E: Encoder + ?Sized>(
        &self,
        input: &str,
        tokenizer: &E,
        special_tokens: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<()> {
        let (special_tokens, seeds) =
            Self::seeds_for_encoder(input, tokenizer, special_tokens, add_special_tokens);

        if seeds.is_empty() {
            return Ok(());
        }

        self.populate_boundaries(input, &seeds, tokenizer, &special_tokens, None)?;
        Ok(())
    }

    /// Encodes `input` exactly as an uncached `encode(input, add_special_tokens)` would and may
    /// cache its geometrically spaced prefixes and deepest special-token boundary on the way.
    pub fn populate_and_encode<E: Encoder + ?Sized>(
        &self,
        input: &str,
        tokenizer: &E,
        special_tokens: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Encoding> {
        let frame = if add_special_tokens {
            match SpecialTokenFrame::probe(tokenizer) {
                Some(frame) => Some(frame),
                None => return tokenizer.encode(input, true),
            }
        } else {
            None
        };
        let (special_tokens, seeds) =
            Self::seeds_for_encoder(input, tokenizer, special_tokens, add_special_tokens);
        self.populate_with_seeds(
            input,
            &seeds,
            tokenizer,
            &special_tokens,
            add_special_tokens,
            frame.as_ref(),
        )
    }

    pub(super) fn populate_with_seeds<E: Encoder + ?Sized>(
        &self,
        input: &str,
        seeds: &[Seed],
        tokenizer: &E,
        special_tokens: &SpecialTokenBoundaries,
        add_special_tokens: bool,
        frame: Option<&SpecialTokenFrame>,
    ) -> anyhow::Result<Encoding> {
        let Some(last) = seeds.last() else {
            return tokenizer.encode(input, add_special_tokens);
        };

        let mut running =
            self.populate_boundaries(input, seeds, tokenizer, special_tokens, frame)?;

        special_tokens.encode_segment_into(last, input, input.len(), tokenizer, &mut running)?;
        if let Some(frame) = frame {
            running.extend_from_slice(frame.appended());
        }
        Ok(Encoding::Plain(running))
    }

    /// Entries never hold the frame; nothing is stored before every segment came back exact.
    fn populate_boundaries<E: Encoder + ?Sized>(
        &self,
        input: &str,
        seeds: &[Seed],
        tokenizer: &E,
        special_tokens: &SpecialTokenBoundaries,
        frame: Option<&SpecialTokenFrame>,
    ) -> anyhow::Result<Vec<TokenIdType>> {
        let mut running_tokens: Vec<TokenIdType> =
            frame.map_or_else(Vec::new, |frame| frame.prepended().to_vec());
        let head = running_tokens.len();
        let mut prefix_lengths = Vec::with_capacity(seeds.len());
        let segment_into =
            |at: usize, seed: &Seed, out: &mut Vec<TokenIdType>| -> anyhow::Result<()> {
                match at.checked_sub(1).and_then(|before| seeds.get(before)) {
                    None => {
                        let segment = tokenizer.encode(&input[..seed.end], false)?;
                        out.extend_from_slice(segment.token_ids());
                        Ok(())
                    }
                    Some(before) => {
                        special_tokens.encode_segment_into(before, input, seed.end, tokenizer, out)
                    }
                }
            };
        let on_pool = seeds.len() > 1
            && seeds
                .last()
                .is_some_and(|last| NativeEncoder::worth_the_pool(&input[..last.end]));
        if on_pool {
            let segments = seeds
                .par_iter()
                .enumerate()
                .map(|(at, seed)| {
                    let mut ids = Vec::new();
                    segment_into(at, seed, &mut ids).map(|()| ids)
                })
                .collect::<Vec<_>>()
                .into_iter()
                .collect::<anyhow::Result<Vec<_>>>()?;
            running_tokens.reserve(segments.iter().map(Vec::len).sum());
            for ids in &segments {
                running_tokens.extend_from_slice(ids);
                prefix_lengths.push(running_tokens.len());
            }
        } else {
            for (at, seed) in seeds.iter().enumerate() {
                segment_into(at, seed, &mut running_tokens)?;
                prefix_lengths.push(running_tokens.len());
            }
        }

        // Doubling the token length bounds the copies by twice the final prefix length; copying
        // every cumulative prefix is quadratic.
        let mut previous = None;
        for (at, (seed, end)) in seeds.iter().zip(prefix_lengths).enumerate() {
            let length = end - head;
            if previous
                .is_none_or(|before: usize| length > before && length >= before.saturating_mul(2))
                || at + 1 == seeds.len()
            {
                previous = Some(length);
                self.insert_prefix(seed.digest, &running_tokens[head..end]);
            }
        }

        Ok(running_tokens)
    }

    pub(super) fn note_fallback(&self) {
        self.fallbacks.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn insert_prefix(&self, hash_bytes: Blake3Hash, tokens: &[TokenIdType]) {
        self.insert_prefix_with(hash_bytes, tokens, Recency::Fresh);
    }

    pub(super) fn insert_prefix_speculative(&self, hash_bytes: Blake3Hash, tokens: &[TokenIdType]) {
        self.insert_prefix_with(hash_bytes, tokens, Recency::Stale);
    }

    fn next_timestamp(&self) -> u64 {
        self.access_counter.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn shard_of(key: &Blake3Hash) -> usize {
        key[0] as usize % NUM_SHARDS
    }

    fn insert_prefix_with(&self, hash_bytes: Blake3Hash, tokens: &[TokenIdType], recency: Recency) {
        let size_bytes = size_of_val(tokens) + ENTRY_OVERHEAD;
        if self.max_memory == 0 || size_bytes > self.max_memory {
            return;
        }
        let Ok(mut index) = self.admission.try_lock() else {
            return;
        };
        let shard_idx = Self::shard_of(&hash_bytes);
        if let Some(cached) = self.shards[shard_idx].get(&MapKey(hash_bytes)) {
            cached
                .last_accessed
                .store(self.next_timestamp(), Ordering::Relaxed);
            return;
        }
        let current = self.current_memory.load(Ordering::Relaxed) as usize;
        // Saturating: an index that fell out of step with the shards must never read as room.
        let available = self.max_memory.saturating_sub(current);
        if size_bytes > available {
            self.evict_lru(&mut index, size_bytes - available);
        }
        let last_accessed = match recency {
            Recency::Fresh => self.next_timestamp(),
            Recency::Stale => STALE,
        };
        let cached = CachedPrefix {
            tokens: tokens.into(),
            last_accessed: AtomicU64::new(last_accessed),
            size_bytes,
        };
        self.shards[shard_idx].insert(MapKey(hash_bytes), cached);
        index.push(hash_bytes);
        self.current_memory
            .fetch_add(size_bytes as u64, Ordering::Relaxed);
    }

    /// The caller holds admission (`index` is its key list), so removals and accounting cannot race
    /// writers or clear.
    fn evict_lru(&self, index: &mut Vec<Blake3Hash>, space_needed: usize) {
        const SAMPLE_SIZE: usize = 32; // Number of entries to sample per eviction round
        let mut freed = 0usize;

        while freed < space_needed && !index.is_empty() {
            let Some(position) = self.sampler.oldest(index.len(), SAMPLE_SIZE, |position| {
                let key = &index[position];
                self.shards[Self::shard_of(key)]
                    .get(&MapKey(*key))
                    .map_or(STALE, |entry| entry.last_accessed.load(Ordering::Relaxed))
            }) else {
                break;
            };

            let victim = index.swap_remove(position);
            if let Some((_, removed)) = self.shards[Self::shard_of(&victim)].remove(&MapKey(victim))
            {
                L1.evict();
                freed += removed.size_bytes;
                self.current_memory
                    .fetch_sub(removed.size_bytes as u64, Ordering::Relaxed);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(|s| s.is_empty())
    }

    pub fn stats(&self) -> L1CacheStats {
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total_requests = hits + misses;

        L1CacheStats {
            hits,
            misses,
            fallbacks: self.fallbacks.load(Ordering::Relaxed),
            entries: self.len(),
            memory_bytes: self.current_memory.load(Ordering::Relaxed) as usize,
            hit_rate: if total_requests > 0 {
                hits as f64 / total_requests as f64
            } else {
                0.0
            },
        }
    }

    /// Clear retained entries and counters while excluding cache writers.
    pub fn clear(&self) {
        let mut index = self
            .admission
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for shard in &self.shards {
            shard.clear();
        }
        index.clear();
        self.current_memory.store(0, Ordering::Relaxed);
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.fallbacks.store(0, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
pub struct L1CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub fallbacks: u64,
    pub entries: usize,
    pub memory_bytes: usize,
    pub hit_rate: f64,
}

#[cfg(test)]
mod tests {
    use super::{
        super::test_encoders::{SplittingEncoder, Tail},
        MapKey, SpecialTokenBoundaries, SpecialTokenFrame, ENTRY_OVERHEAD,
    };
    use crate::*;

    #[test]
    fn a_speculative_entry_goes_before_the_ones_requests_matched() {
        let tokens = [7u32; 100];
        let size = size_of_val(&tokens) + ENTRY_OVERHEAD;
        let cache = L1Cache::new(3 * size);
        let hash = |first: u8| {
            let mut hash = [0u8; 32];
            hash[0] = first;
            hash
        };
        cache.insert_prefix(hash(0), &tokens);
        cache.insert_prefix_speculative(hash(1), &tokens);
        cache.insert_prefix(hash(2), &tokens);
        assert_eq!(cache.len(), 3);
        cache.insert_prefix(hash(3), &tokens);
        assert_eq!(cache.len(), 3);
        assert!(
            cache.shards[1].get(&MapKey(hash(1))).is_none(),
            "the speculation went"
        );
        for first in [0, 2, 3] {
            assert!(
                cache.shards[first as usize]
                    .get(&MapKey(hash(first)))
                    .is_some(),
                "entry {first} stays"
            );
        }
        cache.insert_prefix_speculative(hash(4), &tokens);
        cache.insert_prefix(hash(4), &tokens);
        cache.insert_prefix(hash(5), &tokens);
        assert!(
            cache.shards[4].get(&MapKey(hash(4))).is_some(),
            "the met speculation stays"
        );
    }

    #[test]
    fn eviction_takes_old_entries_wherever_they_sit_in_their_shards() {
        let tokens = [7u32; 100];
        let size = size_of_val(&tokens) + ENTRY_OVERHEAD;
        let cache = L1Cache::new(256 * size);
        let key = |shard: u8, k: u8| {
            let mut key = [0u8; 32];
            key[0] = shard;
            key[1] = k;
            key
        };
        for k in 0..16u8 {
            for shard in 0..16u8 {
                cache.insert_prefix(key(shard, k), &tokens);
            }
        }
        assert_eq!(cache.len(), 256);
        for k in 16..20u8 {
            for shard in 0..16u8 {
                cache.insert_prefix(key(shard, k), &tokens);
            }
        }
        assert_eq!(
            cache.len(),
            256,
            "each of the sixty-four inserts evicted one entry"
        );
        assert_eq!(
            cache.admission.lock().unwrap().len(),
            256,
            "the key index holds exactly the shards' keys after the evictions"
        );
        let present = |shard: u8, k: u8| {
            cache.shards[shard as usize]
                .get(&MapKey(key(shard, k)))
                .is_some()
        };
        let quarter = |ks: std::ops::Range<u8>| {
            (0..16u8).flat_map(move |shard| ks.clone().map(move |k| (shard, k)))
        };
        let newest_kept = quarter(12..16).filter(|&(s, k)| present(s, k)).count();
        let oldest_gone = quarter(0..4).filter(|&(s, k)| !present(s, k)).count();
        assert_eq!(newest_kept, 64, "every entry of the newest quarter stays");
        assert!(
            oldest_gone >= 48,
            "{oldest_gone} of the oldest quarter's 64 entries went: the oldest of 32 uniform \
             samples lies there almost every round"
        );
    }

    #[test]
    fn budget_rejects_oversized_prefix() {
        let small = size_of::<[TokenIdType; 8]>() + ENTRY_OVERHEAD;
        let cache = L1Cache::new(small + 128);
        cache.insert_prefix([1; 32], &[1; 8]);
        cache.insert_prefix([2; 32], &[2; 100]);
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().memory_bytes, small);
    }

    #[test]
    fn budget_zero_retains_nothing() {
        let cache = L1Cache::new(0);
        cache.insert_prefix([1; 32], &[1]);
        cache.insert_prefix([2; 32], &[]);
        assert!(cache.is_empty());
        assert_eq!(cache.stats().memory_bytes, 0);
    }

    #[test]
    fn budget_many_boundaries_preserves_encoding() {
        let input = format!("{}tail", "abcdef<|im_end|>".repeat(15000));
        for flag in [false, true] {
            let cache = L1Cache::new(4096);
            let encoded = cache
                .populate_and_encode(&input, &bos_tokenizer(), &SPECIALS, flag)
                .unwrap();
            assert_eq!(
                encoded.token_ids(),
                bos_tokenizer().encode(&input, flag).unwrap().token_ids()
            );
            assert!(cache.stats().memory_bytes <= 4096);
        }
    }

    #[test]
    fn budget_busy_writer_skips_insertion() {
        let cache = L1Cache::new(1024);
        let _guard = cache.admission.lock().unwrap();
        cache.insert_prefix([0; 32], &[1; 4]);
        assert!(cache.is_empty());
    }

    #[test]
    fn budget_concurrent_admission_and_clear() {
        use std::sync::{Arc, Barrier};
        let cache = Arc::new(L1Cache::new(4096));
        let barrier = Arc::new(Barrier::new(9));
        std::thread::scope(|scope| {
            for worker in 0..8u8 {
                let cache = &cache;
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    for i in 0..1000u32 {
                        let mut key = [worker; 32];
                        key[1..5].copy_from_slice(&i.to_le_bytes());
                        cache.insert_prefix(key, &[1; 128]);
                        assert!(cache.stats().memory_bytes <= 4096);
                    }
                });
            }
            barrier.wait();
            for _ in 0..1000 {
                cache.clear();
            }
        });
        let retained: usize = cache
            .shards
            .iter()
            .flat_map(|s| s.iter().map(|e| e.size_bytes).collect::<Vec<_>>())
            .sum();
        assert_eq!(cache.stats().memory_bytes, retained);
        assert!(retained <= 4096);
        assert_eq!(
            cache.admission.lock().unwrap().len(),
            cache.len(),
            "the key index holds exactly the shards' keys"
        );
        cache.clear();
        assert_eq!(cache.stats().memory_bytes, 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn budget_evicted_reader_keeps_valid_tokens() {
        let entry = size_of::<[TokenIdType; 8]>() + ENTRY_OVERHEAD;
        let cache = L1Cache::new(entry);
        cache.insert_prefix([1; 32], &[1; 8]);
        let held = cache.shards[1]
            .get(&MapKey([1; 32]))
            .unwrap()
            .tokens
            .clone();
        cache.insert_prefix([2; 32], &[2; 8]);
        assert_eq!(cache.stats().memory_bytes, entry);
        assert_eq!(&*held, &[1; 8]);
        cache.clear();
        assert_eq!(cache.stats().memory_bytes, 0);
        assert_eq!(&*held, &[1; 8]);
    }

    /// `<|a|>` is a prefix of `<|a|>b|>` on purpose.
    const SPECIALS: [&str; 5] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|eot_id|>",
        "<|a|>",
        "<|a|>b|>",
    ];

    fn bos_tokenizer() -> SplittingEncoder {
        SplittingEncoder::new(SPECIALS, 1000).with_bos(BOS_ID)
    }

    const BOS_ID: TokenIdType = 99;

    fn ends(boundaries: Vec<(usize, usize)>) -> Vec<usize> {
        boundaries.into_iter().map(|(end, _)| end).collect()
    }

    #[test]
    fn test_basic_prefix_match() {
        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();

        let input1 = "<|im_start|>system\nYou are a helpful assistant that provides clear and detailed responses.<|im_end|><|im_start|>user\nHello there! How are you doing today?<|im_end|>";

        cache
            .insert_at_boundaries(input1, &tokenizer, special_tokens, false)
            .unwrap();

        assert!(!cache.is_empty());

        let input2 = "<|im_start|>system\nYou are a helpful assistant that provides clear and detailed responses.<|im_end|><|im_start|>user\nWhat is 2+2?<|im_end|>";
        let result = cache.longest_prefix_match(input2, special_tokens, false);

        assert!(result.is_some());
        let (tokens, offset) = result.unwrap();
        assert!(offset > 0);
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_short_input_with_boundaries() {
        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();

        let input = "<|im_start|>user\nHi<|im_end|>";

        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, false)
            .unwrap();

        assert!(!cache.is_empty());

        let result = cache.longest_prefix_match(input, special_tokens, false);
        assert!(result.is_some());
    }

    #[test]
    fn test_longest_match() {
        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();

        let input = "<|im_start|>system\nYou are a helpful AI assistant that provides detailed and accurate responses.<|im_end|><|im_start|>user\nHello there! How are you today? Can you help me understand how tokenization works in language models?<|im_end|><|im_start|>assistant\nI'm doing well, thank you! I'd be happy to explain tokenization. Tokenization is the process of breaking text into smaller units called tokens.<|im_end|>";

        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, false)
            .unwrap();

        assert!(cache.len() >= 2); // At least 2 boundaries

        let partial_input = "<|im_start|>system\nYou are a helpful AI assistant that provides detailed and accurate responses.<|im_end|><|im_start|>user\nHello there! How are you today? Can you help me understand how tokenization works in language models?<|im_end|>";
        let result = cache.longest_prefix_match(partial_input, special_tokens, false);

        assert!(result.is_some());
        let (_, offset) = result.unwrap();
        assert!(offset > 0);
        assert!(offset <= partial_input.len());
    }

    #[test]
    fn test_stats() {
        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();

        let input = "<|im_start|>system\nYou are a helpful assistant that provides detailed answers.<|im_end|><|im_start|>user\nHello there! How are you today?<|im_end|>";

        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, false)
            .unwrap();

        let _ = cache.longest_prefix_match(input, special_tokens, false);

        let stats = cache.stats();
        assert!(stats.hits >= 1);
        assert_eq!(stats.hit_rate, 1.0);
    }

    #[test]
    fn test_clear() {
        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();

        let input = "<|im_start|>system\nYou are a helpful assistant that provides clear and detailed responses.<|im_end|><|im_start|>user\nHello there!<|im_end|>";

        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, false)
            .unwrap();
        assert!(!cache.is_empty());

        cache.clear();
        assert!(cache.is_empty());

        let stats = cache.stats();
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);
    }

    #[test]
    fn test_lru_eviction() {
        let cache = L1Cache::new(5 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>", "<|eot_id|>"];
        let tokenizer = bos_tokenizer();

        let input1 = "<|im_start|>system\nYou are a helpful assistant specialized in mathematics.<|im_end|><|im_start|>user\nCan you explain calculus to me?<|im_end|><|im_start|>assistant\nCertainly! Calculus is a branch of mathematics that studies continuous change.<|im_end|><|eot_id|>";
        cache
            .insert_at_boundaries(input1, &tokenizer, special_tokens, false)
            .unwrap();

        let result = cache.longest_prefix_match(input1, special_tokens, false);
        assert!(result.is_some());

        let input2 = "<|im_start|>system\nYou are a helpful assistant specialized in physics.<|im_end|><|im_start|>user\nWhat is quantum mechanics?<|im_end|><|im_start|>assistant\nQuantum mechanics is the fundamental theory describing nature at atomic and subatomic scales.<|im_end|><|eot_id|>";
        cache
            .insert_at_boundaries(input2, &tokenizer, special_tokens, false)
            .unwrap();

        let result = cache.longest_prefix_match(input2, special_tokens, false);
        assert!(result.is_some());

        let input3 = "<|im_start|>system\nYou are a helpful assistant specialized in chemistry.<|im_end|><|im_start|>user\nExplain the periodic table to me please.<|im_end|><|im_start|>assistant\nThe periodic table is a tabular arrangement of chemical elements organized by atomic number and electron configuration.<|im_end|><|eot_id|>";
        cache
            .insert_at_boundaries(input3, &tokenizer, special_tokens, false)
            .unwrap();

        let stats = cache.stats();
        assert!(stats.memory_bytes <= 5 * 1024);

        let result = cache.longest_prefix_match(input3, special_tokens, false);
        assert!(result.is_some());
    }

    #[test]
    fn test_concurrent_access() {
        use std::{sync::Arc, thread};

        let cache = Arc::new(L1Cache::new(1024 * 1024));
        let special_tokens_owned: Vec<String> =
            vec!["<|im_start|>".to_string(), "<|im_end|>".to_string()];
        let special_tokens_arc = Arc::new(special_tokens_owned);

        let mut handles = vec![];

        for i in 0..10 {
            let cache_clone = cache.clone();
            let st_clone = special_tokens_arc.clone();
            handles.push(thread::spawn(move || {
                let tokenizer = bos_tokenizer();
                let special_tokens: Vec<&str> = st_clone.iter().map(|s| s.as_str()).collect();

                let input = format!(
                    "<|im_start|>system\nYou are assistant number {i}.<|im_end|>\
                     <|im_start|>user\nThread {i} says hello world test token.<|im_end|>"
                );

                cache_clone
                    .insert_at_boundaries(&input, &tokenizer, &special_tokens, false)
                    .unwrap();

                let result = cache_clone.longest_prefix_match(&input, &special_tokens, false);
                assert!(
                    result.is_some(),
                    "Thread {i} expected a prefix match after insertion"
                );

                let (tokens, offset) = result.unwrap();
                assert!(
                    !tokens.is_empty(),
                    "Thread {i} expected non-empty cached tokens"
                );
                assert!(offset > 0, "Thread {i} expected positive byte offset");
                assert!(
                    offset <= input.len(),
                    "Thread {i}: offset {offset} exceeds input length {}",
                    input.len()
                );
            }));
        }

        for handle in handles {
            handle.join().unwrap();
        }

        assert!(!cache.is_empty());

        let stats = cache.stats();
        assert!(
            stats.memory_bytes > 0,
            "Expected non-zero memory tracking after concurrent inserts"
        );
        assert!(
            stats.entries > 0,
            "Expected non-zero cache entries after concurrent inserts"
        );
        assert!(
            stats.hits >= 10,
            "Expected at least 10 cache hits, got {}",
            stats.hits
        );
    }

    fn keys_of(input: &str, flag: bool) -> Vec<(usize, super::Blake3Hash)> {
        let boundaries = SpecialTokenBoundaries::new(&["<|im_start|>", "<|im_end|>"]);
        L1Cache::boundary_seeds(input, &boundaries, flag)
            .iter()
            .map(|seed| (seed.end, seed.digest))
            .collect()
    }

    #[test]
    fn a_boundary_key_is_the_digest_of_its_segment_keyed_by_the_key_before() {
        let input = "<|im_start|>system\nhi<|im_end|><|im_start|>user\nq<|im_end|>tail";
        for flag in [false, true] {
            let keys = keys_of(input, flag);
            let ends: Vec<usize> = keys.iter().map(|&(end, _)| end).collect();
            assert_eq!(ends, [12, 31, 43, 59]);
            let mut expected = *blake3::hash(&[flag as u8]).as_bytes();
            let mut last = 0;
            for (end, key) in keys {
                let mut keyed = blake3::Hasher::new_keyed(&expected);
                keyed.update(&input.as_bytes()[last..end]);
                expected = *keyed.finalize().as_bytes();
                assert_eq!(key, expected, "the key of the boundary at {end}");
                last = end;
            }
        }
    }

    #[test]
    fn a_key_names_the_whole_prefix_of_its_boundary() {
        let same = "<|im_start|>same<|im_end|>";
        let one = keys_of(&format!("<|im_start|>a<|im_end|>{same}tail"), false);
        let other = keys_of(&format!("<|im_start|>b<|im_end|>{same}tail"), false);
        assert_eq!((one.len(), other.len()), (4, 4));
        assert_eq!(one[0], other[0]);
        for (at, (ours, theirs)) in one.iter().zip(&other).enumerate().skip(1) {
            assert_eq!(ours.0, theirs.0);
            assert_ne!(ours.1, theirs.1, "the key of boundary {at}");
        }

        let turned = keys_of(&format!("{same}<|im_start|>a<|im_end|>tail"), false);
        assert_eq!(
            turned.last().map(|&(end, _)| end),
            one.last().map(|&(end, _)| end)
        );
        assert_ne!(turned.last(), one.last());

        let flagged = keys_of(&format!("<|im_start|>a<|im_end|>{same}tail"), true);
        assert_eq!(flagged.len(), 4);
        assert!(one
            .iter()
            .zip(&flagged)
            .all(|(plain, marked)| plain.1 != marked.1));
    }

    #[test]
    fn test_add_special_tokens_separates_keys() {
        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();
        let input = "<|im_start|>system\nhi<|im_end|><|im_start|>user\nq<|im_end|>";

        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, true)
            .unwrap();
        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, false)
            .unwrap();

        let (with_flag, _) = cache
            .longest_prefix_match(input, special_tokens, true)
            .expect("match for add_special_tokens=true");
        let (without_flag, _) = cache
            .longest_prefix_match(input, special_tokens, false)
            .expect("match for add_special_tokens=false");

        assert_eq!(with_flag, without_flag);
        assert_ne!(with_flag.first(), Some(&BOS_ID));
    }

    #[test]
    fn test_opposite_flag_does_not_collide() {
        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();
        let input = "<|im_start|>system\nhi<|im_end|><|im_start|>user\nq<|im_end|>";

        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, true)
            .unwrap();

        assert!(cache
            .longest_prefix_match(input, special_tokens, false)
            .is_none());
    }

    fn boundaries_per_string(text: &str, special_tokens: &[&str]) -> Vec<usize> {
        let mut boundaries = Vec::new();
        for &token in special_tokens {
            let mut start = 0;
            while let Some(pos) = text[start..].find(token) {
                let boundary = start + pos + token.len();
                if boundary < text.len() {
                    boundaries.push(boundary);
                }
                start = boundary;
            }
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        boundaries
    }

    #[test]
    fn one_pass_boundaries_equal_the_per_string_scan_for_disjoint_special_tokens() {
        let special_tokens = &[
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<tool_call>",
            "</tool_call>",
        ];
        let matcher = SpecialTokenBoundaries::new(special_tokens);
        let pieces = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<tool_call>",
            "</tool_call>",
            "user\n",
            "assistant\n",
            "hello ",
            "<|im",
            "|>",
            "\n",
            "world",
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..500 {
            let mut text = String::new();
            for _ in 0..(round % 23) {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                text.push_str(pieces[(state >> 33) as usize % pieces.len()]);
            }
            assert_eq!(
                ends(matcher.find(&text)),
                boundaries_per_string(&text, special_tokens),
                "{text:?}"
            );
        }
    }

    #[test]
    fn a_special_token_ending_inside_a_longer_one_is_no_boundary() {
        let special_tokens = &["<|a|>", "<|a|>b|>"];
        let matcher = SpecialTokenBoundaries::new(special_tokens);
        assert_eq!(ends(matcher.find("<|a|>b|>zzz")), vec![8]);
        assert_eq!(
            boundaries_per_string("<|a|>b|>zzz", special_tokens),
            vec![5, 8]
        );
        assert_eq!(ends(matcher.find("<|a|>zzz")), vec![5]);
        assert_eq!(ends(matcher.find("x<|a|>")), Vec::<usize>::new());
        assert_eq!(
            ends(SpecialTokenBoundaries::new(&["<|a|>", "<|a|>", ""]).find("<|a|>y")),
            vec![5]
        );
        assert_eq!(
            ends(SpecialTokenBoundaries::new::<&str>(&[]).find("<|a|>y")),
            Vec::<usize>::new()
        );
    }

    struct WholeWordSpecial;

    impl Encoder for WholeWordSpecial {
        fn encode(&self, input: &str, _add_special_tokens: bool) -> Result<Encoding> {
            let mut ids: Vec<TokenIdType> = Vec::new();
            let bytes = input.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let rest = &bytes[i..];
                if rest.starts_with(b"<|im_end|>") {
                    ids.push(1001);
                    i += "<|im_end|>".len();
                } else if rest.starts_with(b"<w>")
                    && !(i > 0 && bytes[i - 1].is_ascii_alphabetic())
                    && !bytes.get(i + 3).is_some_and(|b| b.is_ascii_alphabetic())
                {
                    ids.push(1000);
                    i += 3;
                } else {
                    ids.push(TokenIdType::from(bytes[i]));
                    i += 1;
                }
            }
            Ok(Encoding::Plain(ids))
        }

        fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
            inputs
                .iter()
                .map(|i| self.encode(i, add_special_tokens))
                .collect()
        }
    }

    #[test]
    fn a_special_token_whose_splice_is_not_the_whole_encode_is_no_boundary() {
        let matcher = SpecialTokenBoundaries::for_encoder::<_, &str, _>(
            &["<w>", "<|im_end|>"],
            &[],
            &WholeWordSpecial,
        );
        assert_eq!(ends(matcher.find("ab<w>cd<|im_end|>ef")), vec![17]);
        assert_eq!(matcher.strings, vec!["<|im_end|>"]);
        assert_eq!(
            ends(SpecialTokenBoundaries::new(&["<w>", "<|im_end|>"]).find("ab<w>cd<|im_end|>ef")),
            vec![5, 17]
        );
    }

    fn think_tokens() -> SplittingEncoder {
        SplittingEncoder::new(["/think", "</think>", "<|im_end|>"], 1000)
    }

    struct ThinkTokensEndOnly;

    impl Encoder for ThinkTokensEndOnly {
        fn encode(&self, input: &str, _add_special_tokens: bool) -> Result<Encoding> {
            let mut ids: Vec<TokenIdType> = Vec::new();
            let (body, closed) = match input.strip_suffix("</think>") {
                Some(body) => (body, true),
                None => (input, false),
            };
            let mut last = 0;
            for (start, _) in body.match_indices("/think") {
                ids.extend(body[last..start].bytes().map(TokenIdType::from));
                ids.push(1000);
                last = start + "/think".len();
            }
            ids.extend(body[last..].bytes().map(TokenIdType::from));
            if closed {
                ids.push(1001);
            }
            Ok(Encoding::Plain(ids))
        }

        fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
            inputs
                .iter()
                .map(|i| self.encode(i, add_special_tokens))
                .collect()
        }
    }

    #[test]
    fn a_dropped_special_token_still_hides_the_boundaries_inside_it() {
        let matcher = SpecialTokenBoundaries::for_encoder::<_, &str, _>(
            &["/think", "</think>"],
            &[],
            &ThinkTokensEndOnly,
        );
        assert_eq!(
            matcher.strings,
            vec!["/think"],
            "the end-only token fails the self-check"
        );
        assert_eq!(ends(matcher.find("a</think>b /think c")), vec![17]);
    }

    #[test]
    fn a_lookup_finds_a_prefix_stored_behind_a_token_the_encoder_dropped() {
        let rows: [(&dyn Encoder, &[&str], &str, usize); 2] = [
            (
                &WholeWordSpecial,
                &["<w>", "<|im_end|>"],
                "ab<w>cd<|im_end|>ef",
                17,
            ),
            (
                &ThinkTokensEndOnly,
                &["/think", "</think>"],
                "a</think>b /think c",
                17,
            ),
        ];
        for (encoder, specials, input, end) in rows {
            let prefix = encoder.encode(&input[..end], false).unwrap();
            let whole = encoder.encode(input, false).unwrap();

            let inserted = L1Cache::new(1 << 20);
            inserted
                .insert_at_boundaries(input, encoder, specials, false)
                .unwrap();
            let populated = L1Cache::new(1 << 20);
            let encoding = populated
                .populate_and_encode(input, encoder, specials, false)
                .unwrap();
            assert_eq!(encoding.token_ids(), whole.token_ids(), "{input:?}");

            for (stored_by, cache) in [
                ("insert_at_boundaries", inserted),
                ("populate_and_encode", populated),
            ] {
                assert_eq!(cache.len(), 1, "{stored_by} of {input:?}");
                let (tokens, offset) = cache
                    .longest_prefix_match(input, specials, false)
                    .unwrap_or_else(|| panic!("{stored_by} of {input:?}: the prefix is found"));
                assert_eq!(offset, end, "{stored_by} of {input:?}");
                assert_eq!(&tokens[..], prefix.token_ids(), "{stored_by} of {input:?}");
            }
        }
    }

    #[test]
    fn an_encoder_that_splices_at_no_listed_token_stores_nothing() {
        let cache = L1Cache::new(1 << 20);
        cache
            .insert_at_boundaries("ab<w>cd", &WholeWordSpecial, &["<w>"], false)
            .unwrap();
        assert!(cache.is_empty());
        assert!(cache
            .longest_prefix_match("ab<w>cd", &["<w>"], false)
            .is_none());
    }

    #[test]
    fn a_lookup_listing_another_special_token_matches_up_to_its_first_occurrence() {
        let cache = L1Cache::new(1 << 20);
        let stored_with = ["<|im_end|>"];
        let first = "a<|im_end|>b";
        let both = "a<|im_end|>b|c<|im_end|>d";
        for input in [first, both] {
            cache
                .insert_at_boundaries(input, &WholeWordSpecial, &stored_with, false)
                .unwrap();
        }
        let offset_under = |specials: &[&str]| {
            cache
                .longest_prefix_match(both, specials, false)
                .map(|(_, offset)| offset)
        };
        assert_eq!(offset_under(&stored_with), Some(24));
        assert_eq!(offset_under(&["<|im_end|>", "|"]), Some(11));
    }

    #[test]
    fn an_added_token_ending_with_the_start_of_a_special_token_hides_it() {
        let matcher = SpecialTokenBoundaries::for_encoder(
            &["/think", "<|im_end|>"],
            &["b /t", "zz"],
            &think_tokens(),
        );
        assert_eq!(ends(matcher.find("ab /think c<|im_end|>d")), vec![21]);
        assert_eq!(
            matcher
                .automaton
                .as_ref()
                .map(aho_corasick::AhoCorasick::patterns_len),
            Some(3)
        );
    }

    fn chained_tokens() -> SplittingEncoder {
        SplittingEncoder::new(["STOP", "QQ", "kSTO", "mQQk", "nm", "Pp"], 1000)
    }

    #[test]
    fn a_token_that_hides_a_hiding_token_joins_the_matcher_too() {
        let matcher = SpecialTokenBoundaries::for_encoder(
            &["STOP", "QQ"],
            &["kSTO", "mQQk", "nm", "Pp"],
            &chained_tokens(),
        );
        assert_eq!(ends(matcher.find("nmQQkSTOPping")), vec![4]);
        assert_eq!(
            matcher
                .automaton
                .as_ref()
                .map(aho_corasick::AhoCorasick::patterns_len),
            Some(5)
        );
    }

    #[test]
    fn a_special_token_inside_a_longer_added_token_is_no_boundary() {
        let matcher = SpecialTokenBoundaries::for_encoder(
            &["/think", "<|im_end|>"],
            &["</think>"],
            &think_tokens(),
        );
        assert_eq!(
            ends(matcher.find("a</think>b /think c<|im_end|>d")),
            vec![17, 29]
        );
        let without = SpecialTokenBoundaries::for_encoder::<_, &str, _>(
            &["/think", "<|im_end|>"],
            &[],
            &think_tokens(),
        );
        assert_eq!(
            ends(without.find("a</think>b /think c<|im_end|>d")),
            vec![8, 17, 29]
        );
    }

    #[test]
    fn test_hit_returns_shared_prefix_allocation() {
        use std::sync::Arc;

        let cache = L1Cache::new(1024 * 1024);
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();

        let input = "<|im_start|>system\nYou are a helpful assistant.<|im_end|><|im_start|>user\nWhat is 2+2?<|im_end|>";
        cache
            .insert_at_boundaries(input, &tokenizer, special_tokens, false)
            .unwrap();

        let (first, first_offset) = cache
            .longest_prefix_match(input, special_tokens, false)
            .expect("hit after insert");
        let (second, second_offset) = cache
            .longest_prefix_match(input, special_tokens, false)
            .expect("hit after insert");

        assert_eq!(first_offset, second_offset);
        assert!(
            Arc::ptr_eq(&first, &second),
            "longest_prefix_match must return the shared cached Arc, not a clone of its contents"
        );
    }

    fn length_tail() -> SplittingEncoder {
        SplittingEncoder::new(Vec::<&str>::new(), 1000).with_tail(Tail::TextLength)
    }

    #[test]
    fn the_frame_probe_reads_what_the_flag_adds() {
        let frame = SpecialTokenFrame::probe(&bos_tokenizer()).expect("a constant frame");
        assert_eq!(frame.prepended(), &[BOS_ID]);
        assert_eq!(frame.appended(), &[] as &[TokenIdType]);
        assert_eq!(
            SpecialTokenFrame::probe(&length_tail()),
            None,
            "a text-dependent addition is no frame"
        );
    }

    #[test]
    fn test_populate_and_encode_matches_uncached_and_seeds_cache() {
        let special_tokens = &["<|im_start|>", "<|im_end|>"];
        let tokenizer = bos_tokenizer();
        let input = "<|im_start|>system\nhi<|im_end|><|im_start|>user\nquery<|im_end|>";

        for add_special_tokens in [false, true] {
            let cache = L1Cache::new(1024 * 1024);

            let assembled = cache
                .populate_and_encode(input, &tokenizer, special_tokens, add_special_tokens)
                .unwrap();
            let plain = tokenizer.encode(input, add_special_tokens).unwrap();
            assert_eq!(
                assembled.token_ids(),
                plain.token_ids(),
                "fused miss encode must equal uncached encode (add_special_tokens={add_special_tokens})"
            );

            assert!(
                !cache.is_empty(),
                "miss path must populate boundary entries"
            );
            let (_, offset) = cache
                .longest_prefix_match(input, special_tokens, add_special_tokens)
                .expect("hit after populate");
            assert!(offset > 0);
            assert!(
                cache
                    .longest_prefix_match(input, special_tokens, !add_special_tokens)
                    .is_none(),
                "opposite flag must not collide with populated entries"
            );
        }
    }

    #[test]
    fn cold_admission_bounds_copies_and_keeps_deepest() {
        let tokenizer = bos_tokenizer();
        for turns in [1, 8, 4096] {
            for suffix in ["", "tail"] {
                let input = format!("{}{suffix}", "<|im_start|>abcdefgh<|im_end|>".repeat(turns));
                for flag in [false, true] {
                    let cache = L1Cache::new(128 * 1024 * 1024);
                    let got = cache
                        .populate_and_encode(&input, &tokenizer, &SPECIALS, flag)
                        .unwrap();
                    assert_eq!(
                        got.token_ids(),
                        tokenizer.encode(&input, flag).unwrap().token_ids()
                    );
                    let seeds = L1Cache::boundary_seeds(
                        &input,
                        &SpecialTokenBoundaries::new(&SPECIALS),
                        flag,
                    );
                    let deepest = seeds.last().unwrap().end;
                    let expected = tokenizer.encode(&input[..deepest], false).unwrap();
                    let copied: usize = cache
                        .shards
                        .iter()
                        .map(|s| s.iter().map(|e| e.tokens.len()).sum::<usize>())
                        .sum();
                    assert!(
                        copied <= 3 * expected.token_ids().len(),
                        "copied {copied} tokens"
                    );
                    assert!(cache.len() <= usize::BITS as usize + 1);
                    let (tokens, offset) =
                        cache.longest_prefix_match(&input, &SPECIALS, flag).unwrap();
                    assert_eq!(offset, deepest);
                    assert_eq!(tokens.as_ref(), expected.token_ids());
                    let next = format!("{input}<|im_start|>next<|im_end|>tail");
                    assert_eq!(
                        cache
                            .longest_prefix_match(&next, &SPECIALS, flag)
                            .unwrap()
                            .1,
                        deepest
                    );
                }
            }
        }
    }

    #[test]
    fn cold_admission_keeps_geometric_shared_prefixes() {
        let tokenizer = bos_tokenizer();
        let turn = "<|im_start|>abcdefgh<|im_end|>";
        let input = format!("{}tail", turn.repeat(4096));
        let cache = L1Cache::new(128 * 1024 * 1024);
        cache
            .populate_and_encode(&input, &tokenizer, &SPECIALS, false)
            .unwrap();
        for turns in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let prefix = turn.repeat(turns);
            let sibling = format!("{prefix}different");
            let (tokens, offset) = cache
                .longest_prefix_match(&sibling, &SPECIALS, false)
                .unwrap();
            assert_eq!(offset, prefix.len());
            assert_eq!(
                tokens.as_ref(),
                tokenizer.encode(&prefix, false).unwrap().token_ids()
            );
        }
    }

    #[test]
    fn cold_admission_tight_budget_keeps_shared_prefix() {
        let tokenizer = bos_tokenizer();
        let turn = format!("<|im_start|>{}<|im_end|>", "abcdefgh".repeat(4));
        let input = format!("{}tail", turn.repeat(4096));
        let tight = 2 * (size_of::<TokenIdType>() + ENTRY_OVERHEAD);
        for budget in [0, 1, tight, 4096, 8 * 1024 * 1024] {
            let cache = L1Cache::new(budget);
            for flag in [false, true] {
                let got = cache
                    .populate_and_encode(&input, &tokenizer, &SPECIALS, flag)
                    .unwrap();
                assert_eq!(
                    got.token_ids(),
                    tokenizer.encode(&input, flag).unwrap().token_ids()
                );
                assert!(cache.stats().memory_bytes <= budget);
            }
            let retained: usize = cache
                .shards
                .iter()
                .map(|s| s.iter().map(|e| e.size_bytes).sum::<usize>())
                .sum();
            assert_eq!(cache.stats().memory_bytes, retained);
            if budget == tight {
                assert_eq!(cache.len(), 2);
                assert_eq!(cache.stats().memory_bytes, tight);
                assert!(cache
                    .longest_prefix_match("<|im_start|>different", &SPECIALS, false)
                    .is_some());
            }
            cache.clear();
            assert_eq!(cache.stats().memory_bytes, 0);
        }
    }

    #[test]
    fn cold_admission_concurrent_clear_reconciles() {
        use std::sync::{Arc, Barrier};
        for budget in [0, 1, 4096, 8 * 1024 * 1024] {
            let cache = Arc::new(L1Cache::new(budget));
            let gate = Barrier::new(17);
            std::thread::scope(|scope| {
                for worker in 0..16 {
                    let (cache, gate) = (&cache, &gate);
                    scope.spawn(move || {
                        let tokenizer = bos_tokenizer();
                        gate.wait();
                        for round in 0..16 {
                            let input =
                                format!("{worker}/{round}{}tail", "abcdefgh<|im_end|>".repeat(128));
                            let got = cache
                                .populate_and_encode(&input, &tokenizer, &SPECIALS, false)
                                .unwrap();
                            assert_eq!(
                                got.token_ids(),
                                tokenizer.encode(&input, false).unwrap().token_ids()
                            );
                            assert!(cache.stats().memory_bytes <= budget);
                        }
                    });
                }
                gate.wait();
                for _ in 0..128 {
                    cache.clear();
                    std::thread::yield_now();
                }
            });
            let retained: usize = cache
                .shards
                .iter()
                .map(|s| s.iter().map(|e| e.size_bytes).sum::<usize>())
                .sum();
            assert_eq!(cache.stats().memory_bytes, retained);
            assert!(retained <= budget);
            assert_eq!(
                cache.admission.lock().unwrap().len(),
                cache.len(),
                "the key index holds exactly the shards' keys"
            );
            cache.clear();
            assert!(cache.is_empty());
            assert_eq!(cache.stats().memory_bytes, 0);
        }
    }

    #[test]
    fn a_shard_key_feeds_its_hasher_eight_bytes_and_equality_reads_all_of_it() {
        #[derive(Default)]
        struct ByteCount(usize);
        impl std::hash::Hasher for ByteCount {
            fn finish(&self) -> u64 {
                0
            }
            fn write(&mut self, bytes: &[u8]) {
                self.0 += bytes.len();
            }
        }

        // Two digests in one shard (byte 0) that share the hashed bytes 8 to
        // 15 and differ in byte 20.
        let digest = |last: u8| {
            let mut digest = [0u8; 32];
            digest[0] = 3;
            digest[8..16].copy_from_slice(&[9; 8]);
            digest[20] = last;
            digest
        };
        let cache = L1Cache::new(1 << 20);
        cache.insert_prefix(digest(1), &[1; 4]);
        cache.insert_prefix(digest(2), &[2; 4]);
        cache.insert_prefix(digest(1), &[9; 4]);
        cache.insert_prefix(digest(2), &[9; 4]);

        let shard = &cache.shards[3];
        assert_eq!(shard.len(), 2, "both digests stay, told apart by equality");
        let mut held: Vec<Vec<u32>> = shard.iter().map(|e| e.tokens.to_vec()).collect();
        held.sort();
        assert_eq!(
            held,
            vec![vec![1; 4], vec![2; 4]],
            "each digest keeps its own ids"
        );
        for entry in shard.iter() {
            let mut count = ByteCount::default();
            std::hash::Hash::hash(entry.key(), &mut count);
            assert_eq!(count.0, 8, "a key feeds the hasher of its map 8 bytes");
        }
    }
}
