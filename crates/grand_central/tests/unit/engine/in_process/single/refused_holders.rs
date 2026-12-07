//! The cases of a naming that fills its cap with holders the pass refuses:
//! a worker a retry tried, a holder over its thresholds, one that is not
//! ready, and one behind a veto of the asking host. Such a holder takes no
//! place of the naming: the holder behind it is named, and the pick states
//! that worker's own blocks. The cases beside them hold what does not turn:
//! a naming one of whose holders passes, a naming the pass refuses whole, a
//! request a demand cuts, and a filter that reads the naming.

use kv_index::{ChainBlockMap, ChainIndex, ContentHash, StoredBlock};

use super::*;
use crate::document::spec::{BestParams, FilterSpec, PickStage};

/// `holder`'s cache events store the prompt `tokens` whole in `index`, by
/// the hashes `engine` reads a prompt under.
fn stores(engine: &InProcess, index: &ChainIndex, holder: &dyn Worker, tokens: &[u32]) {
    let number = index.intern_worker(holder.url()).expect("a worker number");
    let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
    let mut stated = RequestFacts::default();
    hashes.write_to(&mut stated);
    let block = |&hash: &u64| StoredBlock {
        seq_hash: hash.into(),
        content_hash: ContentHash(hash),
    };
    let blocks: Vec<StoredBlock> = stated.block_hashes.iter().map(block).collect();
    let stored = index.apply_stored(number, &blocks, None, &mut ChainBlockMap::new());
    stored.expect("the stored blocks");
}

/// A host that hands its index of cache events, with a block or none, and
/// lends no tree.
struct Hands(Arc<ChainIndex>);

impl overlap::CacheIndexes for Hands {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn overlap::CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

/// What a case's request states beyond its prompt: the workers it tried,
/// the rows a veto of its host masks and those of them a hold stands on,
/// and the runtime it demands.
#[derive(Clone, Copy, Default)]
struct States<'a> {
    tried: &'a [WorkerId],
    stalled: &'a [u32],
    held: &'a [u32],
    runtime: u32,
}

/// One list under the `cache_aware` preset with a picker whose sample is a
/// case's cap, which caps a naming, over a host that hands its index of
/// cache events. Each worker holds the first blocks of one prompt of four.
struct Kept {
    engine: InProcess,
    list: Arc<[Arc<dyn Worker>]>,
    members: PublishedList,
    tokens: Vec<u32>,
}

impl Kept {
    /// The list whose workers hold the prompt as deep as `depths` says, a
    /// worker a depth, under a sample of `cap`.
    fn new(cap: u32, depths: &[usize]) -> Self {
        Self::under(cap, depths, &[], |_, _, _| {})
    }

    /// [`Self::new`] where each worker states the runtime at its place in
    /// `runtimes`. `change` is handed the document, the stages it is
    /// validated in, and the list, before the engine is built.
    fn under(
        cap: u32,
        depths: &[usize],
        runtimes: &[u32],
        change: impl FnOnce(&mut PolicySpec, &mut StageRegistry, &[Arc<dyn Worker>]),
    ) -> Self {
        let list = pool(depths.len());
        let mut stages = StageRegistry::builtin();
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.generation = 1;
        let profile = document.profiles.get_mut("cache_aware");
        let profile = profile.expect("the preset's profile");
        profile.pick = PickStage::Best(BestParams { sample: cap }).into();
        change(&mut document, &mut stages, &list);
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let spec = spec.expect("the document validates");
        let named = spec.engine().affinity_rows_cap(MODEL, Phase::Single);
        assert_eq!(named, cap, "the sample caps a naming");
        let engine = InProcess::new(spec);
        let index = Arc::new(ChainIndex::new());
        let host = Hands(Arc::clone(&index));
        engine.affinity().set_indexes(Arc::new(host));
        let tokens: Vec<u32> = (0..64).collect();
        for (worker, &depth) in list.iter().zip(depths) {
            if depth > 0 {
                stores(&engine, &index, worker.as_ref(), &tokens[..depth * 16]);
            }
        }
        // Asked once a worker, in the list's order.
        let mut runtimes = runtimes.iter().copied();
        let members = PublishedList::with_facts(Arc::clone(&list), |_| FixedFacts {
            demands: DemandFacts {
                runtime: runtimes.next().unwrap_or(0),
                ..DemandFacts::default()
            },
            ..FixedFacts::default()
        });
        Self {
            engine,
            list,
            members,
            tokens,
        }
    }

    /// The id of the worker at `place` of the list.
    fn id(&self, place: usize) -> WorkerId {
        worker_id(self.list[place].as_ref())
    }

    /// What sixteen decisions of the prompt pick first, each under a seed
    /// of its own, for a request that states `states`: the worker's place
    /// in the list and the blocks the pick states it holds.
    fn picks(&self, states: States<'_>) -> BTreeSet<(u32, u16)> {
        let tokens = Some(self.tokens.as_slice());
        let hashes = self
            .engine
            .prompt_hashes(MODEL, tokens, None, HashSeeds::PLAIN);
        let pick = |seed: u64| {
            let mut asked = request();
            asked.facts.seed = seed;
            asked.facts.tried = states.tried;
            asked.constraints.stalled = states.stalled;
            asked.constraints.held = states.held;
            asked.constraints.demands.runtime = states.runtime;
            hashes.write_to(&mut asked.facts);
            let decided = decided(&self.engine, &Asks::of(asked, Some(&self.members)));
            let pick = decided.decision.pick().expect("a pick");
            let first = pick.targets.first().expect("a target");
            (first.position, pick.overlap().blocks)
        };
        (0..16).map(pick).collect()
    }
}

/// A retry is named the holder behind the one it tried. Under a sample of
/// one the deepest holder fills the cap, and it is the one worker the
/// retry may not take: the next holder is named, and the pick states that
/// worker's own blocks. A first attempt goes to the deepest holder.
///
/// The classic router hands its policy the workers a retry has not tried
/// (`select_pass` in `model_gateway/src/routers/common/placement.rs`), and
/// the policy takes its deepest holders among the workers it is handed
/// (`holders_at` and `top_group` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_retry_is_named_the_holder_behind_the_one_it_tried() {
    let kept = Kept::new(1, &[3, 2, 0, 0]);
    assert_eq!(kept.picks(States::default()), BTreeSet::from([(0, 3)]));
    let tried = [kept.id(0)];
    let retry = States {
        tried: &tried,
        ..States::default()
    };
    assert_eq!(kept.picks(retry), BTreeSet::from([(1, 2)]));
}

/// A hot prefix: the two workers that hold it deepest read over their
/// thresholds and would fill a sample of two. Other workers stand under
/// theirs, so no veto is lifted, and the holder under its thresholds is
/// named and picked.
///
/// The classic policy counts a worker over its thresholds as no candidate
/// (`SelectWorkerInfo::admits` in `model_gateway/src/policies/mod.rs`),
/// and takes its deepest holders among its candidates (`holders_at` and
/// `top_group` in `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_cap_full_of_holders_over_their_thresholds_names_the_one_under_them() {
    let kept = Kept::new(2, &[3, 3, 1, 0]);
    for hot in &kept.list[..2] {
        hot.set_overloaded(true);
    }
    assert_eq!(kept.picks(States::default()), BTreeSet::from([(2, 1)]));
}

/// A holder that is not ready is read past where it fills the cap: under a
/// sample of one, the next holder is named and picked.
///
/// The classic policy counts a worker that is not healthy as no candidate
/// (`SelectWorkerInfo::admits` in `model_gateway/src/policies/mod.rs`),
/// ahead of its deepest holders (`holders_at` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_holder_that_is_not_ready_is_read_past_where_it_fills_the_cap() {
    let kept = Kept::new(1, &[3, 2, 0, 0]);
    kept.list[0].set_status(WorkerStatus::NotReady);
    assert_eq!(kept.picks(States::default()), BTreeSet::from([(1, 2)]));
}

/// A cap full of holders behind a veto of the asking host is read past,
/// under a doubt as under a hold: the holder the host vetoes nothing of
/// is named and picked.
///
/// The classic policy counts a stalled worker as no candidate
/// (`SelectWorkerInfo::admits` in `model_gateway/src/policies/mod.rs`).
#[test]
fn a_cap_full_of_holders_behind_the_hosts_veto_is_read_past() {
    let kept = Kept::new(2, &[3, 3, 1, 0]);
    let vetoed = States {
        stalled: &[0, 1],
        held: &[1],
        ..States::default()
    };
    assert_eq!(kept.picks(vetoed), BTreeSet::from([(2, 1)]));
}

/// A naming one of whose holders passes decides as it did before. The
/// retry tried the deeper of the two holders a sample of two names, and
/// the other passes: the naming stands, the pass drops the tried worker
/// itself, and the other holder is picked with its own blocks.
#[test]
fn a_naming_one_holder_of_which_passes_decides_as_before() {
    let kept = Kept::new(2, &[3, 2, 1, 0]);
    let tried = [kept.id(0)];
    let retry = States {
        tried: &tried,
        ..States::default()
    };
    assert_eq!(kept.picks(retry), BTreeSet::from([(1, 2)]));
}

/// Where the pass refuses every holder, the first naming decides. Every
/// worker was tried, so the pass's soft filter steps aside and reads the
/// holder the first naming named: the deepest one is picked.
///
/// The classic router uses its pool whole where a retry tried every
/// worker (`select_pass` in
/// `model_gateway/src/routers/common/placement.rs`).
#[test]
fn where_the_pass_refuses_every_holder_the_first_naming_decides() {
    let kept = Kept::new(1, &[3, 2, 0]);
    let tried = [kept.id(0), kept.id(1), kept.id(2)];
    let retry = States {
        tried: &tried,
        ..States::default()
    };
    assert_eq!(kept.picks(retry), BTreeSet::from([(0, 3)]));
}

/// Workers a demand took take no place of the second read: it is kept
/// within the workers that meet the demand. Five deeper holders of another
/// runtime stand ahead of the warm one, more than the read's four caps,
/// and the retry tried the one deeper holder of its own runtime: it is
/// named the warm one all the same.
#[test]
fn rows_a_demand_took_take_no_place_of_the_second_read() {
    let depths = [3, 2, 2, 2, 2, 2, 1, 0];
    let runtimes = [7, 9, 9, 9, 9, 9, 7, 7];
    let kept = Kept::under(1, &depths, &runtimes, |_, _, _| {});
    let tried = [kept.id(0)];
    let retry = States {
        tried: &tried,
        runtime: 7,
        ..States::default()
    };
    assert_eq!(kept.picks(retry), BTreeSet::from([(6, 1)]));
}

/// A request a demand holds to a part of its list is named within that
/// part, and its holders are held to the test alike. The demand takes the
/// deepest holder and the retry tried the next: the third is named.
#[test]
fn a_request_a_demand_cuts_is_named_within_its_workers_and_asks_the_test() {
    let kept = Kept::under(1, &[3, 2, 1, 0], &[9, 7, 7, 7], |_, _, _| {});
    let tried = [kept.id(1)];
    let retry = States {
        tried: &tried,
        runtime: 7,
        ..States::default()
    };
    assert_eq!(kept.picks(retry), BTreeSet::from([(2, 1)]));
}

/// A filter of the host's own that reads the naming is asked by its pass
/// alone. Ahead of the naming no row is named: a test made there would
/// refuse the deepest holder, which the filter keeps once it is named, and
/// the second read would name the next holder in its place. Under a sample
/// of one the deepest holder is named and picked.
#[test]
fn a_filter_that_reads_the_naming_is_asked_by_its_pass_alone() {
    use crate::{document::Needs, engine::Filter};

    /// Keeps one worker only where the naming says it holds a block.
    #[derive(Debug)]
    struct Warm(WorkerId);

    impl Filter for Warm {
        fn name(&self) -> &'static str {
            "warm"
        }

        fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
            row.id != self.0 || facts.affinity_at(row.position).overlap_blocks != 0
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn needs(&self) -> Needs {
            Needs {
                affinity: true,
                ..Needs::default()
            }
        }
    }

    let kept = Kept::under(1, &[3, 2, 0, 0], &[], |document, stages, list| {
        let deep = worker_id(list[0].as_ref());
        let added = stages.filter("warm", move || Box::new(Warm(deep)));
        added.expect("a free name");
        let profile = document.profiles.get_mut("cache_aware");
        let profile = profile.expect("the preset's profile");
        profile.filter.push(FilterSpec::Name("warm".to_owned()));
    });
    assert_eq!(kept.picks(States::default()), BTreeSet::from([(0, 3)]));
}

/// A retry is named another worker of a tree's match. The host lends its
/// token tree under a sample of one, and the tree holds the prompt for two
/// workers, so the match is a draw of one. The retry tried the first of
/// the two: whichever the draw names, the second is named and picked, and
/// the pick states the tree's match.
///
/// The classic policy takes every tenant of a match among the workers it
/// is handed (`select_matched_candidate` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_retry_is_named_another_worker_of_the_trees_match() {
    use crate::engine::decision::OverlapSource;

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.pick = PickStage::Best(BestParams { sample: 1 }).into();
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let (engine, _tree) = lending(spec);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let sent = |seed: u64, places: Option<&[u32]>, tried: &[WorkerId]| {
        let mut asked = request();
        asked.facts.seed = seed;
        asked.facts.tried = tried;
        asked.constraints.places = places;
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            key: Some(&tokens),
            ..Asks::of(asked, Some(&members))
        };
        let decided = decided(&engine, &asks);
        let pick = decided.decision.pick().expect("a pick");
        let first = pick.targets.first().expect("a target");
        (first.position, pick.overlap())
    };
    // Sent to the first worker, then to the second: the tree holds the
    // prompt for both.
    assert_eq!(sent(0, Some(&[0]), &[]).0, 0);
    assert_eq!(sent(0, Some(&[1]), &[]).0, 1);
    let tried = [worker_id(list[0].as_ref())];
    for seed in 0..32 {
        let (place, stated) = sent(seed, None, &tried);
        assert_eq!(place, 1, "seed {seed}");
        let whole = stated.blocks > 0 && stated.blocks == stated.of;
        let by_tree = stated.source == OverlapSource::Tree;
        assert!(whole && by_tree, "seed {seed}: {stated:?}");
    }
}
