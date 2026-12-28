use std::{borrow::Cow, cell::RefCell, sync::atomic::AtomicUsize, thread, time::Duration};

use kv_index::{
    compute_request_content_hashes, request_prefix_hashes, ChainBlockMap, ChainIndex, ContentHash,
    GroupKind, SequenceHash, StoredBlock,
};
use smg_worker::test_support::ready_worker;

use super::*;
use crate::{
    document::spec::{
        PolicySpec, ProfileSpec, RulePlaced, ScoreStage, ShadowSpec, WarmupSliceParams,
    },
    engine::{
        decision::{OverlapSource, Pick, Shed, ShedReason, Target, Targets, Trace},
        framework::Scratch,
        in_process::single::tests::{handed_whole_of, keyed_by_block},
        prompt_hashes::{HashSeeds, PromptHashes},
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, Health, PoolFacts},
    },
};

mod asked_again;
mod column;
#[path = "lent/column_tree.rs"]
mod column_tree;
mod hash_index;
mod index;
mod kept_writes;
mod keying;
mod leaves;
#[path = "lent/placement_map.rs"]
mod placement_map;
#[path = "lent/places.rs"]
mod places;
mod record;
mod request_match;
mod second_read;
mod selection;
mod standing;
mod stated;
#[path = "lent/string_tree.rs"]
mod string_tree;
mod table;
#[path = "lent/token_tree.rs"]
mod token_tree;

#[path = "sent_prefixes/accounting_time.rs"]
mod accounting_time;

#[path = "sent_prefixes/index_word.rs"]
mod index_word;

#[path = "sent_prefixes/left_workers.rs"]
mod left_workers;

#[path = "sent_prefixes/namings.rs"]
mod namings;

#[path = "sent_prefixes/pick_states.rs"]
mod pick_states;

#[path = "sent_prefixes/readers.rs"]
mod readers;

#[path = "sent_prefixes/record_beside_index.rs"]
mod record_beside_index;

#[path = "sent_prefixes/record_models.rs"]
mod record_models;

#[path = "sent_prefixes/rule_placed.rs"]
mod rule_placed;

#[path = "sent_prefixes/thread_writes.rs"]
mod thread_writes;

#[path = "sent_prefixes/writes.rs"]
mod writes;

impl Affinity {
    pub(in crate::engine::in_process) fn bound_of(&self, model: &str) -> Option<usize> {
        let records = self.records.lock();
        let record = records.get(model)?;
        let bound = record.predictor.read().bound();
        Some(bound)
    }

    pub(in crate::engine::in_process) fn while_held<R>(&self, run: impl FnOnce() -> R) -> R {
        let held: Vec<Arc<PrefixRecord>> = self.records.lock().values().cloned().collect();
        let _readers: Vec<_> = held.iter().map(|record| record.predictor.read()).collect();
        run()
    }

    pub(crate) fn held(&self) -> Vec<(Box<str>, Vec<WorkerId>)> {
        let records = self.records.lock();
        let held = |record: &Arc<PrefixRecord>| record.predictor.read().held().collect();
        records
            .iter()
            .map(|(model, record)| (model.clone(), held(record)))
            .collect()
    }
}

const MODEL: &str = "model-a";
const BLOCK: u32 = 16;
/// An instant of the decision clock, in microseconds.
const NOW: u64 = 10_000_000;
const SECOND: u64 = 1_000_000;

fn preset(name: &str) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    AppliedSpec::validate(&document).expect("the preset validates")
}

fn recorded(name: &str) -> AppliedSpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    AppliedSpec::validate(&keyed_by_block(document)).expect("the preset validates")
}

fn warming_by(secs: u64) -> AppliedSpec {
    ruled_by(warm_up(secs), |_| {})
}

fn warm_up(secs: u64) -> WarmupSliceParams {
    WarmupSliceParams {
        weight: 8.0,
        secs: Some(secs),
        blocks: Some(4),
        ..WarmupSliceParams::default()
    }
}

fn ruled_by(stage: WarmupSliceParams, change: impl FnOnce(&mut ProfileSpec)) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset's profile");
    profile.score[0] = ScoreStage::WarmupSlice(stage).into();
    change(profile);
    AppliedSpec::validate(&document).expect("the document validates")
}

fn sampled(sample: u32) -> AppliedSpec {
    use crate::document::spec::{BestParams, PickStage};
    ruled_by(warm_up(60), |profile| {
        profile.pick = PickStage::Best(BestParams { sample }).into();
    })
}

fn address(at: usize) -> String {
    format!("http://worker-{at:03}:8000")
}

fn pool(count: usize) -> (Vec<Arc<dyn Worker>>, Vec<WorkerId>) {
    let workers = (0..count).map(|at| ready_worker(&address(at), MODEL));
    let ids = (0..count).map(|at| WorkerId(at as u64 + 1));
    (workers.collect(), ids.collect())
}

#[derive(Default)]
struct Host {
    index: Option<Arc<ChainIndex>>,
    /// The host hands its index while it holds no block too ([`CacheIndex::holds_a_block`]
    /// says so itself): the first of the two ways the trait gives a host.
    whenever: bool,
    asked: AtomicUsize,
    tree: Option<Arc<TokenTree>>,
    text: Option<Arc<StringTree>>,
    placed: Option<Arc<PlacementMap>>,
    everywhere: bool,
    maps: AtomicUsize,
}

impl CacheIndexes for Host {
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        // None while the index holds no block, the second way the trait
        // gives a host, unless the host hands it whenever it has one.
        let held =
            |index: &&Arc<ChainIndex>| model == MODEL && (self.whenever || !index.is_empty());
        let index = self.index.as_ref().filter(held)?;
        Some(Arc::clone(index) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(BLOCK)
    }

    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        let single = model == MODEL && phase == Phase::Single;
        self.tree.as_ref().filter(|_| single).cloned()
    }

    fn string_tree(&self, model: &str, phase: Phase) -> Option<Arc<StringTree>> {
        let single = model == MODEL && phase == Phase::Single;
        self.text.as_ref().filter(|_| single).cloned()
    }

    fn placement_map(&self, model: &str, phase: Phase) -> Option<Arc<PlacementMap>> {
        self.maps.fetch_add(1, Ordering::Relaxed);
        let lends = model == MODEL && (self.everywhere || phase == Phase::Single);
        self.placed.as_ref().filter(|_| lends).cloned()
    }
}

fn lending_placed(indexed: bool) -> (Affinity, Arc<Host>, Arc<PlacementMap>) {
    let placed = Arc::new(PlacementMap::default());
    let index = indexed.then(|| {
        let index = Arc::new(ChainIndex::new());
        store(&index, 0, &[7]);
        index
    });
    let host = Arc::new(Host {
        index,
        placed: Some(Arc::clone(&placed)),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    (affinity, host, placed)
}

fn lending_everywhere() -> (Affinity, Arc<Host>, Arc<PlacementMap>) {
    let placed = Arc::new(PlacementMap::default());
    let host = Arc::new(Host {
        placed: Some(Arc::clone(&placed)),
        everywhere: true,
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    (affinity, host, placed)
}

fn hashed_at(boundaries: &[u32], ttl_s: u32) -> AppliedSpec {
    hashed_under(boundaries, ttl_s, false)
}

fn hashed_under(boundaries: &[u32], ttl_s: u32, credits: bool) -> AppliedSpec {
    use crate::document::spec::{IndexSpec, ScoreSpec};
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    document.view.boundaries = boundaries.to_vec();
    let index = IndexSpec {
        kind: IndexKind::Hash,
        ttl_s,
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), index);
    let profile = document.profiles.get_mut("cache_aware");
    for stage in &mut profile.expect("the preset's profile").score {
        if let (true, ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix))) = (credits, stage) {
            let spill = prefix.spill.get_or_insert_with(Default::default);
            spill.uncached_credit = Some(true);
        }
    }
    AppliedSpec::validate(&document).expect("the document validates")
}

fn hosted(indexed: bool) -> (Affinity, Arc<Host>, Option<Arc<ChainIndex>>) {
    let index = indexed.then(|| Arc::new(ChainIndex::new()));
    let host = Arc::new(Host {
        index: index.clone(),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    (affinity, host, index)
}

fn lending(indexed: bool) -> (Affinity, Arc<TokenTree>) {
    lending_by(BLOCK as usize, indexed)
}

fn lending_by(page: usize, indexed: bool) -> (Affinity, Arc<TokenTree>) {
    let tree = Arc::new(TokenTree::with_config(page, Default::default()));
    let index = indexed.then(|| {
        let index = Arc::new(ChainIndex::new());
        store(&index, 0, &[7]);
        index
    });
    let host = Arc::new(Host {
        index,
        tree: Some(Arc::clone(&tree)),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(host as Arc<dyn CacheIndexes>);
    (affinity, tree)
}

fn lending_text(indexed: bool) -> (Affinity, Arc<StringTree>) {
    let tree = Arc::new(StringTree::new());
    let index = indexed.then(|| {
        let index = Arc::new(ChainIndex::new());
        store(&index, 0, &[7]);
        index
    });
    let host = Arc::new(Host {
        index,
        text: Some(Arc::clone(&tree)),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(host as Arc<dyn CacheIndexes>);
    (affinity, tree)
}

fn lending_both() -> (Affinity, Arc<TokenTree>, Arc<StringTree>) {
    let tree = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let text = Arc::new(StringTree::new());
    let host = Arc::new(Host {
        tree: Some(Arc::clone(&tree)),
        text: Some(Arc::clone(&text)),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(host as Arc<dyn CacheIndexes>);
    (affinity, tree, text)
}

fn store(index: &ChainIndex, at: usize, hashes: &[u64]) {
    stored(index, at, hashes);
}

fn stored(index: &ChainIndex, at: usize, hashes: &[u64]) -> (u32, ChainBlockMap) {
    let number = index.intern_worker(&address(at)).expect("a number");
    let contents: Vec<ContentHash> = hashes.iter().map(|&hash| ContentHash(hash)).collect();
    let blocks: Vec<StoredBlock> = contents
        .iter()
        .zip(request_prefix_hashes(&contents))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect();
    let mut map = ChainBlockMap::new();
    index
        .apply_stored(number, &blocks, None, &mut map)
        .expect("the blocks are stored");
    (number, map)
}

fn tokens(first: u32, blocks: u32) -> Vec<u32> {
    (first..first + blocks * BLOCK).collect()
}

fn hashed(tokens: &[u32]) -> PromptHashes {
    let spec = preset("cache_aware");
    PromptHashes::under_document(&spec, Some(BLOCK), Some(tokens), None, HashSeeds::PLAIN)
}

fn prompt(first: u32, blocks: u32) -> PromptHashes {
    hashed(&tokens(first, blocks))
}

/// Bytes a window of text: a block's tokens at four bytes a token.
const WINDOW: usize = 4 * BLOCK as usize;

fn text_of(first: u32, windows: u32, fill: char) -> String {
    let window = |at: u32| {
        let mut window = (first + at).to_string();
        while window.len() < WINDOW {
            window.push(fill);
        }
        assert_eq!(
            window.len(),
            WINDOW,
            "the fill ends on the window's last byte"
        );
        window
    };
    (0..windows).map(window).collect()
}

fn text(first: u32, windows: u32) -> String {
    text_of(first, windows, '.')
}

fn worded(text: &str) -> PromptHashes {
    let spec = preset("cache_aware");
    PromptHashes::under_document(&spec, Some(BLOCK), None, Some(text), HashSeeds::PLAIN)
}

fn hashes_of(prompt: &PromptHashes) -> Vec<u64> {
    let mut facts = RequestFacts::default();
    prompt.write_to(&mut facts);
    facts.block_hashes.to_vec()
}

fn request(prompt: &PromptHashes, seed: u64, now: u64) -> RequestFacts<'_> {
    let mut facts = RequestFacts {
        model: MODEL,
        seed,
        now_micros: now,
        ..RequestFacts::default()
    };
    prompt.write_to(&mut facts);
    facts
}

#[derive(Debug, Default, PartialEq)]
struct Named {
    holders: Vec<(u32, u32, u32)>,
    warming: Vec<u32>,
    thin: bool,
    tree: Option<TreeMatch>,
}

impl Named {
    fn of(rows: AffinityRows<'_>) -> Self {
        let holder =
            |holder: &AffinityHolder| (holder.row, holder.overlap_blocks, holder.predicted_blocks);
        Self {
            holders: rows.holders.iter().map(holder).collect(),
            warming: rows.warming.to_vec(),
            thin: rows.thin,
            tree: rows.tree,
        }
    }
}

fn picked(position: u32, id: WorkerId) -> Decision {
    let mut targets = Targets::new();
    targets.push(Target {
        position,
        id,
        ..Target::default()
    });
    Decision::Pick(Pick {
        targets,
        trace: Trace::default(),
        session_verdict: SessionVerdict::None,
    })
}

fn ruled(position: u32, id: WorkerId, kept: RulePlaced) -> Decision {
    let mut decision = picked(position, id);
    if let Decision::Pick(pick) = &mut decision {
        pick.targets.by_rule(kept);
    }
    decision
}

fn shed() -> Decision {
    Decision::Shed(Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: "a case",
        retry_after_secs: 0,
        wait_allowed: false,
        amount: None,
        side: None,
        trace: Trace::default(),
    })
}

fn unstated(mut decision: Decision) -> Decision {
    if let Decision::Pick(pick) = &mut decision {
        pick.targets.state(Overlap::NONE);
    }
    decision
}

fn holds(blocks: u16, of: u16, source: OverlapSource) -> Overlap {
    Overlap {
        blocks,
        of,
        source,
        margin_held: false,
    }
}

fn ruled_twice(profile: &mut ProfileSpec) {
    profile.score.push(
        ScoreStage::WarmupSlice(WarmupSliceParams {
            weight: 1.0,
            secs: Some(7),
            ..WarmupSliceParams::default()
        })
        .into(),
    );
}

fn handed_whole() -> AppliedSpec {
    named_no_row(|document| document)
}

fn named_no_row(change: impl FnOnce(PolicySpec) -> PolicySpec) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset's profile");
    ruled_twice(profile);
    let spec = AppliedSpec::validate(&change(document)).expect("the document validates");
    assert_eq!(spec.engine().affinity_rows_cap(MODEL, Phase::Single), 0);
    spec
}

fn reading_alone(mut document: PolicySpec) -> PolicySpec {
    use crate::document::spec::{AffinitySource, ScoreSpec};

    for profile in document.profiles.values_mut() {
        for stage in &mut profile.score {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                prefix.source = Some(AffinitySource::Predictor);
            }
        }
    }
    document
}

fn alone_sampled(sample: u32) -> AppliedSpec {
    alone_sampled_as(sample, |document| document)
}

fn alone_sampled_as(sample: u32, change: impl FnOnce(PolicySpec) -> PolicySpec) -> AppliedSpec {
    use crate::document::spec::{BestParams, PickStage};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset's profile");
    profile.pick = PickStage::Best(BestParams { sample }).into();
    let alone = change(reading_alone(document));
    let spec = AppliedSpec::validate(&alone).expect("the document validates");
    assert!(spec.engine().reads_sent_alone_for(MODEL, Phase::Single));
    assert_eq!(
        spec.engine().affinity_rows_cap(MODEL, Phase::Single),
        sample
    );
    spec
}

struct Bed {
    affinity: Affinity,
    pool: PoolAffinity,
    spec: AppliedSpec,
    workers: Vec<Arc<dyn Worker>>,
    ids: Vec<WorkerId>,
}

impl Bed {
    fn new(affinity: Affinity, spec: AppliedSpec, count: usize) -> Self {
        let (workers, ids) = pool(count);
        Self {
            affinity,
            pool: PoolAffinity::default(),
            spec,
            workers,
            ids,
        }
    }

    fn decide(&self, facts: &RequestFacts<'_>, target: Option<u32>) -> Option<Named> {
        self.decide_keyed(facts, None, target)
    }

    fn decide_keyed(
        &self,
        facts: &RequestFacts<'_>,
        key: Option<TokenKey<'_>>,
        target: Option<u32>,
    ) -> Option<Named> {
        self.decide_among(facts, None, key, target)
    }

    fn held_to(&self, facts: &RequestFacts<'_>, places: &[u32]) -> Named {
        let named = self.decide_among(facts, Some(places), None, None);
        named.expect("rows named")
    }

    fn decide_among(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        key: Option<TokenKey<'_>>,
        target: Option<u32>,
    ) -> Option<Named> {
        self.decide_entered(facts, places, (key, None), target)
    }

    fn decide_entered(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        (key, text): (Option<TokenKey<'_>>, Option<TextKey<'_>>),
        target: Option<u32>,
    ) -> Option<Named> {
        let mut named = None;
        let decision = decide(
            &self.affinity,
            &self.pool,
            &self.spec,
            &self.workers,
            &self.ids,
            &mut { *facts },
            places,
            |_| key,
            || text,
            |_| true,
            |facts| {
                named = facts.named.map(Named::of);
                match target {
                    Some(position) => picked(position, self.ids[position as usize]),
                    None => shed(),
                }
            },
        );
        assert_eq!(decision.pick().is_some(), target.is_some());
        named
    }

    fn placed_at(&self, key: &[u32], marker: usize, target: Option<u32>, now: Instant) -> Named {
        self.placed_kept(key, marker, target, now, |_| None)
    }

    fn placed_kept(
        &self,
        key: &[u32],
        marker: usize,
        target: Option<u32>,
        now: Instant,
        kept: impl Fn(&[AffinityHolder]) -> Option<bool>,
    ) -> Named {
        self.placed_decided(MODEL, key, marker, target, now, kept).0
    }

    fn placed_for(&self, model: &str, key: &[u32], target: Option<u32>, now: Instant) -> Named {
        self.placed_decided(model, key, 0, target, now, |_| None).0
    }

    fn stated_in_map(&self, key: &[u32], target: u32, now: Instant) -> Overlap {
        let (_, decision) = self.placed_decided(MODEL, key, 0, Some(target), now, |_| None);
        decision.pick().expect("a pick").overlap()
    }

    fn placed_in(&self, phase: Phase, key: &[u32], target: Option<u32>, now: Instant) -> Named {
        self.placed_phased(MODEL, phase, key, 0, target, now, |_| None)
            .0
    }

    fn placed_decided(
        &self,
        model: &str,
        key: &[u32],
        marker: usize,
        target: Option<u32>,
        now: Instant,
        kept: impl Fn(&[AffinityHolder]) -> Option<bool>,
    ) -> (Named, Decision) {
        self.placed_phased(model, Phase::Single, key, marker, target, now, kept)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the model, the phase, the entry and its marker, the target, the instant and the pass's test"
    )]
    fn placed_phased(
        &self,
        model: &str,
        phase: Phase,
        key: &[u32],
        marker: usize,
        target: Option<u32>,
        now: Instant,
        kept: impl Fn(&[AffinityHolder]) -> Option<bool>,
    ) -> (Named, Decision) {
        let hashes = hashed(&key[marker..]);
        let entry = TokenKey::of(Cow::Borrowed(key), marker);
        let mut named = None;
        let decision = decide_hashed::<Never>(
            &self.affinity,
            &self.pool,
            &self.spec,
            &self.workers,
            &self.ids,
            &mut RequestFacts {
                model,
                phase,
                ..request(&hashes, 7, NOW)
            },
            None,
            |page| {
                assert_eq!(page, 1, "a placement map is keyed by the ids themselves");
                Some(entry)
            },
            || None,
            |_| true,
            || None,
            &|_, holders, head| {
                assert!(head, "a lent map asks its head's word");
                kept(holders).map(|stands| stands.then_some(0))
            },
            || now,
            |facts, _| {
                named = facts.named.map(Named::of);
                match target {
                    Some(position) => picked(position, self.ids[position as usize]),
                    None => shed(),
                }
            },
        );
        (named.expect("rows named"), decision)
    }

    fn stated(
        &self,
        facts: &RequestFacts<'_>,
        key: Option<TokenKey<'_>>,
        answer: Decision,
    ) -> Overlap {
        self.stated_entered(facts, (key, None), answer)
    }

    fn stated_entered(
        &self,
        facts: &RequestFacts<'_>,
        (key, text): (Option<TokenKey<'_>>, Option<TextKey<'_>>),
        answer: Decision,
    ) -> Overlap {
        let returned = decide(
            &self.affinity,
            &self.pool,
            &self.spec,
            &self.workers,
            &self.ids,
            &mut { *facts },
            None,
            |_| key,
            || text,
            |_| true,
            |_| answer,
        );
        assert_eq!(unstated(returned), answer, "the answer handed");
        returned.pick().map(Pick::overlap).unwrap_or_default()
    }

    fn states(&self, facts: &RequestFacts<'_>, row: u32) -> Overlap {
        self.stated(facts, None, picked(row, self.ids[row as usize]))
    }

    fn holders(&self, prompt: &PromptHashes, now: u64) -> Vec<(u32, u32, u32)> {
        let named = self.decide(&request(prompt, 7, now), None);
        named.expect("rows named").holders
    }

    fn keyed(&self, key: &[u32], marker: usize, target: Option<u32>) -> Vec<(u32, u32, u32)> {
        self.keyed_whole(key, marker, target).holders
    }

    fn keyed_whole(&self, key: &[u32], marker: usize, target: Option<u32>) -> Named {
        let hashes = hashed(&key[marker..]);
        let key = TokenKey::of(Cow::Borrowed(key), marker);
        let named = self.decide_keyed(&request(&hashes, 7, NOW), Some(key), target);
        named.expect("rows named")
    }

    fn worded(&self, key: &str, marker: usize, target: Option<u32>) -> Vec<(u32, u32, u32)> {
        self.worded_whole(key, marker, target).holders
    }

    fn worded_whole(&self, key: &str, marker: usize, target: Option<u32>) -> Named {
        let behind = key
            .char_indices()
            .nth(marker)
            .map_or(key.len(), |(at, _)| at);
        let hashes = worded(&key[behind..]);
        let entry = TextKey {
            text: Cow::Borrowed(key),
            marker,
        };
        let facts = request(&hashes, 7, NOW);
        let named = self.decide_entered(&facts, None, (None, Some(entry)), target);
        named.expect("rows named")
    }

    fn handed(&self, facts: &RequestFacts<'_>, target: Option<u32>) -> Vec<(u32, u32)> {
        let mut seen = None;
        let decision = decide(
            &self.affinity,
            &self.pool,
            &self.spec,
            &self.workers,
            &self.ids,
            &mut { *facts },
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                seen = Some(held(facts.affinity));
                match target {
                    Some(position) => picked(position, self.ids[position as usize]),
                    None => shed(),
                }
            },
        );
        assert_eq!(decision.pick().is_some(), target.is_some());
        seen.expect("a decision")
    }

    fn holding(&self, prompt: &PromptHashes, now: u64) -> Vec<(u32, u32, u32)> {
        self.holding_of(&request(prompt, 7, now))
    }

    fn holding_of(&self, facts: &RequestFacts<'_>) -> Vec<(u32, u32, u32)> {
        let column = self.handed(facts, None);
        let rows = (0..).zip(column);
        rows.filter(|&(_, held)| held != (0, 0))
            .map(|(row, (index, record))| (row, index, record))
            .collect()
    }

    fn column(
        &self,
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> (Vec<AffinityFacts>, Option<PrefixRead>) {
        // The thread's copy stands for no table and holds an entry of
        // another fill: the fill writes over it.
        let stale = AffinityFacts {
            overlap_blocks: 99,
            ..AffinityFacts::default()
        };
        let mut filled = Column {
            entries: vec![stale],
            ..Column::default()
        };
        let read = column(
            &self.affinity,
            &self.pool,
            &self.spec,
            &self.workers,
            &self.ids,
            phase,
            facts,
            &mut filled,
        );
        (filled.rows().to_vec(), read)
    }
}

fn paired() -> AppliedSpec {
    paired_as(|document| document)
}

fn paired_as(change: impl FnOnce(PolicySpec) -> PolicySpec) -> AppliedSpec {
    let mut document =
        PolicySpec::pair_presets("cache_aware", "cache_aware").expect("the pair presets");
    document.generation = 1;
    AppliedSpec::validate(&change(document)).expect("the pair document validates")
}

fn held(column: &[AffinityFacts]) -> Vec<(u32, u32)> {
    let held = |row: &AffinityFacts| (row.overlap_blocks, row.predicted_blocks);
    column.iter().map(held).collect()
}

#[test]
fn a_held_request_is_named_its_warming_rows_among_its_places() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let first = hashes_of(&prompt(1_000, 8));
    for at in 0..24 {
        store(&index, at, &first);
    }
    let bed = Bed::new(affinity, warming_by(1), 24);
    let other = prompt(50_000, 2);
    assert!(bed
        .held_to(&request(&other, 7, NOW), &[9])
        .warming
        .is_empty());
    let second = hashes_of(&prompt(2_000, 8));
    for at in 20..24 {
        store(&index, at, &second);
    }
    thread::sleep(Duration::from_millis(3));
    for seed in 0..32 {
        let named = bed.held_to(&request(&other, seed, NOW + SECOND), &[9, 22]);
        assert_eq!(named.warming, [9], "seed {seed}");
        let named = bed.decide(&request(&other, seed, NOW + SECOND), None);
        assert_eq!(named.expect("rows").warming.len(), 16);
    }
}

#[test]
fn a_held_request_is_named_the_workers_sent_its_prefix_among_its_places() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 20);
    let asked = prompt(1_000, 4);
    for at in 0..20 {
        bed.decide(&request(&asked, 7, NOW), Some(at));
    }
    for seed in 0..32 {
        let named = bed.held_to(&request(&asked, seed, NOW), &[3, 17]);
        assert_eq!(named.holders, [(3, 0, 4), (17, 0, 4)], "seed {seed}");
    }
    assert_eq!(bed.holders(&asked, NOW).len(), 16);
}

#[test]
fn a_held_request_is_named_a_trees_workers_among_its_places() {
    let (affinity, _) = lending(false);
    let bed = Bed::new(affinity, sampled(4), 20);
    let asked = tokens(1_000, 4);
    for at in 0..8 {
        bed.keyed(&asked, 0, Some(at));
    }
    let hashes = hashed(&asked);
    let key = || TokenKey::of(Cow::Borrowed(&asked), 0);
    for seed in 0..32 {
        let facts = request(&hashes, seed, NOW);
        let named = bed.decide_among(&facts, Some(&[2, 5]), Some(key()), None);
        let named = named.expect("rows named");
        assert_eq!(named.holders, [(2, 0, 4), (5, 0, 4)], "seed {seed}");
    }
    assert_eq!(bed.keyed(&asked, 0, None).len(), 4);
}

#[test]
fn the_record_names_the_worker_a_prefix_was_sent_to() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    assert!(bed.holders(&asked, NOW).is_empty());
    let named = bed.decide(&request(&asked, 7, NOW), Some(1));
    assert!(named.expect("rows").holders.is_empty());
    assert_eq!(bed.holders(&asked, NOW), [(1, 0, 4)]);
    let longer = prompt(1_000, 6);
    assert_eq!(bed.holders(&longer, NOW), [(1, 0, 4)]);
    bed.decide(&request(&longer, 7, NOW), Some(3));
    assert_eq!(bed.holders(&longer, NOW), [(3, 0, 6)]);
    assert_eq!(bed.holders(&asked, NOW), [(1, 0, 4), (3, 0, 4)]);
    bed.affinity.forget(bed.ids[3]);
    assert_eq!(bed.holders(&longer, NOW), [(1, 0, 4)]);
    bed.affinity.sweep();
    assert_eq!(bed.holders(&asked, NOW), [(1, 0, 4)]);
    bed.decide(&request(&longer, 7, NOW), Some(1));
    assert_eq!(bed.holders(&longer, NOW), [(1, 0, 6)]);
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn an_entrys_debug_form_holds_no_token() {
    let key = TokenKey::of(Cow::Owned(vec![4_242_424, 5_353_535]), 1);
    assert_eq!(
        format!("{key:?}"),
        "TokenKey { tokens: 2, marker: 1, page_tokens: 0 }"
    );
    let key = TextKey {
        text: Cow::Borrowed("a client's words"),
        marker: 2,
    };
    assert_eq!(format!("{key:?}"), "TextKey { text: 16, marker: 2 }");
}

#[test]
fn a_token_tree_names_the_worker_a_prefix_was_sent_to() {
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&asked, 0, None).is_empty());
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    assert_eq!(bed.keyed(&asked, 0, None), [(1, 0, 4)]);
    let longer = tokens(1_000, 6);
    assert_eq!(bed.keyed(&longer, 0, Some(3)), [(1, 0, 4)]);
    assert_eq!(bed.keyed(&longer, 0, None), [(3, 0, 6)]);
    assert_eq!(bed.keyed(&asked, 0, None), [(1, 0, 4), (3, 0, 4)]);
    tree.remove_tenant_all(&TenantId::from(address(3)));
    assert_eq!(bed.keyed(&longer, 0, None), [(1, 0, 4)]);
    let short = &asked[..BLOCK as usize - 1];
    assert!(bed.keyed(short, 0, Some(2)).is_empty());
    assert!(bed.keyed(short, 0, None).is_empty());
    assert!(bed.holders(&prompt(1_000, 4), NOW).is_empty());
}

#[test]
fn a_lent_trees_walk_writes_its_decision_into_the_room_it_is_lent() {
    fn through(
        bed: &Bed,
        facts: &RequestFacts<'_>,
        key: Option<TokenKey<'_>>,
        answer: Decision,
        room: Option<&mut Room>,
    ) -> (Decision, bool) {
        let hand = Lending::new(|_, _, _| None, room);
        let decision = decide_hashed_lent::<Never>(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut { *facts },
            None,
            ColumnFilter::Ignore,
            |_| key,
            || None,
            |_, _| true,
            || None,
            &hand,
            Instant::now,
            |_, _| answer,
        );
        (decision, hand.took())
    }
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    let hashes = hashed(&asked);
    let facts = request(&hashes, 7, NOW);
    let entry = || Some(TokenKey::of(Cow::Borrowed(&asked[..]), 0));
    let answer = picked(1, bed.ids[1]);
    let (valued, took) = through(&bed, &facts, entry(), answer, None);
    assert!(!took, "a caller that lends nothing has no room taken");
    assert_eq!(unstated(valued), answer, "the answer handed");
    let stated = valued.pick().map(Pick::overlap).unwrap_or_default();
    assert_eq!(
        stated,
        holds(64, 64, OverlapSource::Tree),
        "the pick's match"
    );

    let mut room = None;
    let (handed, took) = through(&bed, &facts, entry(), answer, Some(&mut room));
    assert!(took, "the walk took the room");
    assert_eq!(handed, undecided(), "the value states no decision");
    let (kept, later) = room.expect("the room holds the answer");
    assert_eq!(kept.decision, valued, "the decision a value was answered");
    assert!(kept.lease.is_none(), "no lease is issued by the lookup");
    assert_eq!(kept.decode_session, Session::NONE);
    assert!(!later, "no later decode is stated by the lookup");

    let mut room = None;
    let (handed, took) = through(&bed, &facts, None, answer, Some(&mut room));
    assert_eq!(unstated(handed), answer, "the answer handed, as a value");
    assert!(room.is_none(), "the room stays empty");
    assert!(!took, "and no walk took it");
}

#[test]
fn a_tree_stores_a_prompt_for_the_first_target_its_caller_sends_to() {
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let three = || {
        let mut targets = Targets::new();
        for position in 1..4 {
            targets.push(Target {
                position,
                id: bed.ids[position as usize],
                ..Target::default()
            });
        }
        Decision::Pick(Pick {
            targets,
            trace: Trace::default(),
            session_verdict: SessionVerdict::None,
        })
    };
    let place = |key: &[u32], sent: &[u32]| {
        let hashes = hashed(key);
        let asked = RefCell::new(Vec::new());
        let entry = TokenKey::of(Cow::Borrowed(key), 0);
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&hashes, 7, NOW),
            None,
            |_| Some(entry),
            || None,
            |target| {
                asked.borrow_mut().push(target.position);
                sent.contains(&target.position)
            },
            |_| three(),
        );
        asked.into_inner()
    };
    let (first, second, none) = (tokens(1_000, 4), tokens(2_000, 4), tokens(3_000, 4));
    assert_eq!(place(&first, &[1, 2, 3]), [1]);
    assert_eq!(bed.keyed(&first, 0, None), [(1, 0, 4)]);
    assert_eq!(place(&second, &[2, 3]), [1, 2]);
    assert_eq!(bed.keyed(&second, 0, None), [(2, 0, 4)]);
    assert_eq!(place(&none, &[]), [1, 2, 3]);
    assert!(bed.keyed(&none, 0, None).is_empty());
    let held = tree.get_tenant_token_counts();
    assert_eq!(held.get(&address(1)), Some(&first.len()));
    assert_eq!(held.get(&address(2)), Some(&second.len()));
    assert_eq!(held.len(), 2);
}

#[test]
fn a_string_tree_names_the_worker_a_text_was_sent_to() {
    let (affinity, tree) = lending_text(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = text(1_000, 4);
    assert!(bed.worded(&asked, 0, None).is_empty());
    assert!(bed.worded(&asked, 0, Some(1)).is_empty());
    assert_eq!(bed.worded(&asked, 0, None), [(1, 0, 4)]);
    let longer = text(1_000, 6);
    assert_eq!(bed.worded(&longer, 0, Some(3)), [(1, 0, 4)]);
    assert_eq!(bed.worded(&longer, 0, None), [(3, 0, 6)]);
    assert_eq!(bed.worded(&asked, 0, None), [(1, 0, 4), (3, 0, 4)]);
    tree.remove_tenant_all(&TenantId::from(address(3)));
    assert_eq!(bed.worded(&longer, 0, None), [(1, 0, 4)]);
    let short = &text(7_000, 1)[..WINDOW - 1];
    assert!(bed.worded(short, 0, Some(2)).is_empty());
    assert_eq!(bed.worded(short, 0, None), [(2, 0, 0)]);
    assert!(bed.holders(&worded(&asked), NOW).is_empty());
}

#[test]
fn a_request_of_text_is_decided_in_the_string_tree_beside_an_index() {
    let (affinity, _tree) = lending_text(true);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = text(1_000, 4);
    assert!(bed.worded(&asked, 0, Some(2)).is_empty());
    assert_eq!(bed.worded(&asked, 0, None), [(2, 0, 4)]);
    let asks = |bed: &Bed, facts: &RequestFacts<'_>| {
        let asked = Cell::new(0);
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut { *facts },
            None,
            |_| None,
            || {
                asked.set(asked.get() + 1);
                None
            },
            |_| true,
            |_| picked(1, bed.ids[1]),
        );
        asked.get()
    };
    let (tokenized, of_text) = (prompt(1_000, 4), worded(&text(2_000, 4)));
    assert_eq!(asks(&bed, &request(&of_text, 7, NOW)), 1);
    assert_eq!(asks(&bed, &request(&tokenized, 7, NOW)), 0);
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    assert_eq!(asks(&bed, &request(&of_text, 7, NOW)), 0);
    assert!(bed.holders(&of_text, NOW).is_empty());

    let (affinity, sent_ids, sent_words) = lending_both();
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asks = |facts: &RequestFacts<'_>, key: Option<&[u32]>, words: Option<&str>| {
        let (keyed, worded) = (Cell::new(0), Cell::new(0));
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut { *facts },
            None,
            |_| {
                keyed.set(keyed.get() + 1);
                key.map(|tokens| TokenKey::of(Cow::Borrowed(tokens), 0))
            },
            || {
                worded.set(worded.get() + 1);
                words.map(|text| TextKey {
                    text: Cow::Borrowed(text),
                    marker: 0,
                })
            },
            |_| true,
            |_| picked(1, bed.ids[1]),
        );
        (keyed.get(), worded.get())
    };
    let (ids, words) = (tokens(3_000, 4), text(3_000, 4));
    let (tokenized, of_text) = (hashed(&ids), worded(&words));
    let entries = asks(&request(&of_text, 7, NOW), None, Some(&words));
    assert_eq!(entries, (1, 1), "a request of text");
    let entries = asks(&request(&tokenized, 7, NOW), Some(&ids), None);
    assert_eq!(entries, (1, 0), "a tokenized request");
    let found = sent_words.match_prefix_with_counts(&words);
    assert_eq!(found.matched_char_count, words.chars().count());
    assert_eq!(found.matched_tenants, [TenantId::from(address(1))]);
    let held = sent_ids.get_tenant_token_counts();
    assert_eq!(held.get(&address(1)), Some(&ids.len()));
    assert_eq!(sent_ids.total_token_size(), ids.len(), "no text");
}

fn lending_whenever() -> (Affinity, Arc<ChainIndex>, Arc<TokenTree>) {
    let index = Arc::new(ChainIndex::new());
    let tree = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let host = Arc::new(Host {
        index: Some(Arc::clone(&index)),
        whenever: true,
        tree: Some(Arc::clone(&tree)),
        ..Host::default()
    });
    let affinity = Affinity::default();
    affinity.set_indexes(host as Arc<dyn CacheIndexes>);
    (affinity, index, tree)
}

fn records(ids: &[WorkerId]) -> Vec<Candidate> {
    let rows = (0u32..).zip(ids).map(|(position, &id)| Candidate {
        position,
        id,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    });
    rows.collect()
}

fn answered_in_tree(bed: &Bed, key: &[u32], answer: Decision) -> Overlap {
    let hashes = hashed(key);
    let entry = TokenKey::of(Cow::Borrowed(key), 0);
    bed.stated(&request(&hashes, 7, NOW), Some(entry), answer)
}

fn stated_in_tree(bed: &Bed, key: &[u32], row: u32) -> Overlap {
    answered_in_tree(bed, key, picked(row, bed.ids[row as usize]))
}

const MS: u64 = 1_000;

fn accounted(time: Option<u64>) -> AppliedSpec {
    AppliedSpec::validate(&accounted_document(time)).expect("the document validates")
}

fn accounted_document(time: Option<u64>) -> PolicySpec {
    use crate::document::spec::ScoreSpec;

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the profile");
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.accounting_ttl_ms = time;
        }
    }
    document
}

fn accounting_bed(time: Option<u64>) -> Bed {
    let (affinity, _, index) = hosted(true);
    let other = prompt(900_000, 4);
    store(&index.expect("the index"), 0, &hashes_of(&other));
    Bed::new(affinity, accounted(time), 4)
}

fn recorded_blocks(bed: &Bed) -> usize {
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    let record = table.record.as_ref().expect("the model's record");
    let blocks = record.predictor.read().len();
    blocks
}

fn naming(numbers: &[u32]) -> Vec<u64> {
    let mut mask = vec![0u64; 2];
    for &number in numbers {
        set(&mut mask, number as usize);
    }
    mask
}

fn named(hashes: &[u64]) -> Vec<(SequenceHash, ContentHash)> {
    let contents: Vec<ContentHash> = hashes.iter().map(|&hash| ContentHash(hash)).collect();
    let prefixes = request_prefix_hashes(&contents);
    prefixes.into_iter().zip(contents).collect()
}

fn numbers(index: &ChainIndex, count: usize) -> Vec<u32> {
    let number = |at| index.worker_id(&address(at)).expect("a number");
    (0..count).map(number).collect()
}

/// Single cache-aware decisions state their tree/predictor and event branches
/// and prefix outcomes in their picks, while a pick of a non-affinity profile
/// states no overlap and no class.
#[test]
fn selection_class_records_tree_and_event_branches_and_outcomes() {
    use selection::class_of;

    use crate::engine::{CacheAwareBranch as B, SelectionClass, SelectionOutcome as O};

    let (affinity, _index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, preset("cache_aware"), 3);
    let rows = records(&bed.ids);
    let pool = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };
    let prompt_tokens = tokens(1_000, 4);
    let prompt = hashed(&prompt_tokens);
    let other_tokens = tokens(9_000, 4);
    let other = hashed(&other_tokens);
    let ask = |toks: &[u32], p: &PromptHashes, seed: u64, excluded: &[WorkerId]| {
        let mut scratch = Scratch::new();
        let cx = Constraints {
            excluded,
            ..Constraints::default()
        };
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(p, seed, NOW),
            None,
            |_| Some(TokenKey::of(Cow::Borrowed(toks), 0)),
            || None,
            |_| true,
            |req| {
                bed.spec
                    .engine()
                    .decide(req, &pool, &rows, &cx, &mut scratch)
            },
        )
    };

    // Before KV events: tree mode miss -> hit -> spill.
    let missed = ask(&prompt_tokens, &prompt, 1, &[]);
    let first = missed.pick().unwrap().targets.first().unwrap().id;
    assert_eq!(
        class_of(&missed),
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );
    assert_eq!(
        class_of(&ask(&prompt_tokens, &prompt, 2, &[])),
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );
    assert_eq!(
        class_of(&ask(&prompt_tokens, &prompt, 3, &[first])),
        Some(SelectionClass::new(B::Spill, O::NotDeepest))
    );

    // Event mode: worker 0 holds 4 blocks, worker 1 holds 2 blocks, worker 2 holds 0.
    let (ev_affinity, ev_index, _ev_tree) = lending_whenever();
    let all = hashes_of(&prompt);
    store(&ev_index, 0, &all);
    store(&ev_index, 1, &all[..2]);
    let ev_bed = Bed::new(ev_affinity, preset("cache_aware"), 3);
    let ev_rows = records(&ev_bed.ids);
    let ask_ev = |p: &PromptHashes, seed: u64, excluded: &[WorkerId]| {
        let mut scratch = Scratch::new();
        let cx = Constraints {
            excluded,
            ..Constraints::default()
        };
        decide(
            &ev_bed.affinity,
            &ev_bed.pool,
            &ev_bed.spec,
            &ev_bed.workers,
            &ev_bed.ids,
            &mut request(p, seed, NOW),
            None,
            |_| None,
            || None,
            |_| true,
            |req| {
                ev_bed
                    .spec
                    .engine()
                    .decide(req, &pool, &ev_rows, &cx, &mut scratch)
            },
        )
    };
    assert_eq!(
        class_of(&ask_ev(&other, 4, &[])),
        Some(SelectionClass::new(B::EventMiss, O::Miss))
    );
    assert_eq!(
        class_of(&ask_ev(&prompt, 5, &[])),
        Some(SelectionClass::new(B::EventHit, O::DeepestHolder))
    );
    assert_eq!(
        class_of(&ask_ev(&prompt, 6, &[ev_bed.ids[0]])),
        Some(SelectionClass::new(B::EventHit, O::ShallowerHolder))
    );
    assert_eq!(
        class_of(&ask_ev(&prompt, 7, &[ev_bed.ids[0], ev_bed.ids[1]])),
        Some(SelectionClass::new(B::EventSpill, O::NonHolder))
    );

    // A pick of a non-affinity profile states no class.
    let (rr_affinity, _rr_index, _rr_tree) = lending_whenever();
    let rr_bed = Bed::new(rr_affinity, preset("round_robin"), 3);
    let rr_rows = records(&rr_bed.ids);
    let mut scratch = Scratch::new();
    let rr = decide(
        &rr_bed.affinity,
        &rr_bed.pool,
        &rr_bed.spec,
        &rr_bed.workers,
        &rr_bed.ids,
        &mut request(&prompt, 9, NOW),
        None,
        |_| None,
        || None,
        |_| true,
        |req| {
            rr_bed
                .spec
                .engine()
                .decide(req, &pool, &rr_rows, &Constraints::default(), &mut scratch)
        },
    );
    assert_eq!(class_of(&rr), None);
}

#[test]
fn deepest_ignores_hard_excluded_holders_in_named_and_column_feeds() {
    let fixed = [
        Candidate {
            position: 0,
            engine: 10,
            ..Candidate::default()
        },
        Candidate {
            position: 1,
            engine: 20,
            ..Candidate::default()
        },
    ];
    let holders = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 256,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 1,
            overlap_blocks: 64,
            predicted_blocks: 0,
        },
    ];
    let column = [
        AffinityFacts {
            overlap_blocks: 256,
            ..AffinityFacts::default()
        },
        AffinityFacts {
            overlap_blocks: 64,
            ..AffinityFacts::default()
        },
    ];
    let tree_holders = [AffinityHolder {
        row: 0,
        overlap_blocks: 256,
        predicted_blocks: 0,
    }];
    let named = Feed::Named(AffinityRows {
        holders: &holders,
        ..AffinityRows::default()
    });
    let tree = Feed::Named(AffinityRows {
        holders: &tree_holders,
        tree: Some(TreeMatch::new(4_096, 8_192)),
        ..AffinityRows::default()
    });
    let col = Feed::Column(&column);
    for hard in [
        HardExclusions {
            places: &[0],
            engines: &[],
            stalled_digest: None,
            written_stalled: false,
        },
        HardExclusions {
            places: &[],
            engines: &[10],
            stalled_digest: None,
            written_stalled: false,
        },
    ] {
        let excl = Some((&hard, fixed.as_slice()));
        for places in [None, Some([0, 1].as_slice())] {
            assert_eq!(deepest(named, places, excl, 512).blocks, 64);
            assert_eq!(deepest(col, places, excl, 512).blocks, 64);
            assert_eq!(deepest(tree, places, excl, 512), Overlap::NONE);
        }

        // `Column::note` filters while populating, ignoring zero and excluded entries.
        let mut noted = Column::default();
        noted.note(0, 256, NoteFilter::All, excl);
        noted.note(1, 0, NoteFilter::All, excl);
        noted.note(1, 64, NoteFilter::All, excl);
        noted.note(2, 32, NoteFilter::All, excl);
        assert_eq!(noted.deepest(), 64);
        let mask = [0b01_u64];
        let mut masked = Column::default();
        masked.note(0, 256, NoteFilter::Bits(&mask), excl);
        masked.note(1, 64, NoteFilter::Bits(&mask), excl);
        assert_eq!(masked.deepest(), 0);
        let mut by_places = Column::default();
        by_places.note(0, 256, NoteFilter::Places(&[1]), None);
        by_places.note(1, 64, NoteFilter::Places(&[1]), None);
        assert_eq!(by_places.deepest(), 64);
        let mut skipped = Column::default();
        skipped.note(1, 64, NoteFilter::Skip, excl);
        assert_eq!(skipped.deepest(), 0);

        // `FillNote::Direct` avoids allocating a pool-sized mask when tracking or ignoring.
        let mut within = Vec::new();
        let mut built = false;
        let (ign, _) =
            FillNote::Direct(ColumnFilter::Ignore).resolve(true, 512, &mut within, &mut built);
        assert!(matches!(ign, NoteFilter::Skip));
        assert!(within.is_empty() && !built);
        let (trk, _) = FillNote::Direct(ColumnFilter::Track {
            eligible: Eligible::Places(&[1]),
            excluded: excl,
        })
        .resolve(true, 512, &mut within, &mut built);
        assert!(matches!(trk, NoteFilter::Places([1])));
        assert!(within.is_empty() && !built);

        // `with_noted_column` hits only when `rows`, `places`, and `excluded` match.
        let cached = NotedColumn {
            key: noted_key(&column, None, excl),
            blocks: 123,
        };
        let (matched, mismatch_places, mismatch_excl, cleared) =
            with_noted_column(Some(cached), || {
                (
                    deepest(col, None, excl, 512).blocks,
                    deepest(col, Some(&[1]), excl, 512).blocks,
                    deepest(col, None, None, 512).blocks,
                    with_noted_column(None, || deepest(col, None, excl, 512).blocks),
                )
            });
        assert_eq!(
            (matched, mismatch_places, mismatch_excl, cleared),
            (123, 64, 256, 64)
        );
    }

    // Direct `Feed::Column` skips `fixed` lookups for zero-overlap rows.
    let mut sparse = vec![AffinityFacts::default(); 512];
    sparse[0].overlap_blocks = 256;
    sparse[1].overlap_blocks = 64;
    let hard = HardExclusions {
        places: &[],
        engines: &[10],
        stalled_digest: None,
        written_stalled: false,
    };
    assert_eq!(
        deepest(
            Feed::Column(&sparse),
            None,
            Some((&hard, fixed.as_slice())),
            512
        )
        .blocks,
        64
    );
    // Unsorted `places` slice still yields the deepest admitted entry without binary-searching it.
    assert_eq!(
        deepest(
            Feed::Column(&sparse),
            Some(&[1, 0]),
            Some((&hard, fixed.as_slice())),
            512
        )
        .blocks,
        64
    );
}

impl Affinity {
    #[cfg(feature = "controller")]
    pub(crate) fn flushed_models_len(&self) -> usize {
        self.flushes
            .by_worker
            .load()
            .as_deref()
            .map_or(0, |h| h.cur.by_model.len())
    }
}
