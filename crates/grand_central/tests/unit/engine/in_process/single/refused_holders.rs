//! If filters reject a full sample, a second read can find other holders within the request's
//! allowed places. Report each picked holder's own blocks. Keep the original naming if any
//! sampled holder passes or the second read finds none.
//! The classic gateway chooses the deepest holders among eligible candidates. It excludes tried
//! workers when possible and honors health, stall and any active overload vetoes.

use kv_index::{ChainBlockMap, ChainIndex, ContentHash, StoredBlock};

use super::*;
use crate::document::spec::{BestParams, FilterSpec, PickStage};

/// The stored blocks must use the same hashes as the engine's prompt lookup.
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

/// The host lends no tree. Its cache event index may be empty.
struct Hands(Arc<ChainIndex>);

impl overlap::CacheIndexes for Hands {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn overlap::CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

/// `held` identifies the stalled positions under a hold.
#[derive(Clone, Copy, Default)]
struct States<'a> {
    tried: &'a [WorkerId],
    stalled: &'a [u32],
    held: &'a [u32],
    runtime: u32,
}

struct Kept {
    engine: InProcess,
    list: Arc<[Arc<dyn Worker>]>,
    members: PublishedList,
    tokens: Vec<u32>,
}

impl Kept {
    /// Depths count 16-token blocks of the same four-block prompt, in worker order.
    fn new(cap: u32, depths: &[usize]) -> Self {
        Self::under(cap, depths, &[], |_, _, _| {})
    }

    /// `change` runs before validation. Missing runtimes default to zero.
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

    fn id(&self, place: usize) -> WorkerId {
        worker_id(self.list[place].as_ref())
    }

    /// Each pair gives the first target's list position and the overlap in blocks.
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

/// Other workers are below threshold, so the overload veto stays in force.
#[test]
fn a_cap_full_of_holders_over_their_thresholds_names_the_one_under_them() {
    let kept = Kept::new(2, &[3, 3, 1, 0]);
    for hot in &kept.list[..2] {
        hot.set_overloaded(true);
    }
    assert_eq!(kept.picks(States::default()), BTreeSet::from([(2, 1)]));
}

#[test]
fn a_holder_that_is_not_ready_is_read_past_where_it_fills_the_cap() {
    let kept = Kept::new(1, &[3, 2, 0, 0]);
    kept.list[0].set_status(WorkerStatus::NotReady);
    assert_eq!(kept.picks(States::default()), BTreeSet::from([(1, 2)]));
}

/// Both stalled positions are vetoed here, one by doubt and one by a hold.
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

/// When every worker was tried, the soft filter yields, as in the classic gateway's full pool.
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

/// Five deeper holders on the wrong runtime would exceed the second read's limit of four caps.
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

/// Before naming, `Warm` would see zero blocks and wrongly reject the deepest holder.
#[test]
fn a_filter_that_reads_the_naming_is_asked_by_its_pass_alone() {
    use crate::{document::Needs, engine::Filter};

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

/// Sixteen is the smallest list this profile draws from.
fn sixteen(held: &[usize]) -> [usize; 16] {
    let mut depths = [0; 16];
    depths[..held.len()].copy_from_slice(held);
    depths
}

/// When all holders in a full sample fail, the first attempt's picks must match a full pass.
#[test]
fn a_draw_that_refuses_a_full_sample_is_read_past() {
    let bed = || Kept::new(2, &sixteen(&[3, 3, 1]));
    let behind = BTreeSet::from([(2, 1)]);
    let kept = bed();
    for hot in &kept.list[..2] {
        hot.set_overloaded(true);
    }
    assert_eq!(kept.picks(States::default()), behind, "over thresholds");
    let kept = bed();
    for unready in &kept.list[..2] {
        unready.set_status(WorkerStatus::NotReady);
    }
    assert_eq!(kept.picks(States::default()), behind, "not ready");
    let vetoed = States {
        stalled: &[0, 1],
        held: &[1],
        ..States::default()
    };
    assert_eq!(bed().picks(vetoed), behind, "behind the host's veto");
    let kept = bed();
    kept.list[0].set_overloaded(true);
    assert_eq!(kept.picks(States::default()), BTreeSet::from([(1, 3)]));
}

/// A nested decision between asks can overwrite the thread's buffers, forcing a fresh draw.
#[test]
fn a_decision_between_the_two_asks_leaves_no_draw_to_take() {
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    use crate::engine::Filter;

    thread_local! {
        static NESTED: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
    }

    #[derive(Debug)]
    struct Deciding;

    impl Filter for Deciding {
        fn name(&self) -> &'static str {
            "deciding"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            NESTED.with_borrow(|nested| {
                if let Some(decide) = nested {
                    decide();
                }
            });
            true
        }

        fn row_wise(&self) -> bool {
            true
        }
    }

    let kept = Kept::under(2, &sixteen(&[3, 3, 1]), &[], |document, stages, _| {
        let added = stages.filter("deciding", || Box::new(Deciding));
        added.expect("a free name");
        let profile = document.profiles.get_mut("cache_aware");
        let profile = profile.expect("the preset's profile");
        profile.filter.push(FilterSpec::Name("deciding".to_owned()));
    });
    for hot in &kept.list[..2] {
        hot.set_overloaded(true);
    }
    let behind = BTreeSet::from([(2, 1)]);
    assert_eq!(kept.picks(States::default()), behind, "nothing in between");
    let other = Rc::new(Kept::new(2, &[0; 24]));
    let seed = Cell::new(0);
    NESTED.set(Some(Box::new(move || {
        let mut asked = request();
        seed.set(seed.get() + 1);
        asked.facts.seed = seed.get();
        let decided = decided(&other.engine, &Asks::of(asked, Some(&other.members)));
        assert!(decided.decision.pick().is_some(), "the nested decision");
    })));
    let picks = kept.picks(States::default());
    NESTED.set(None);
    assert_eq!(picks, behind, "a decision made between the two asks");
}

/// For this passing sample of one, the draw checks the holder once on first attempts and retries.
/// Without a draw the short list checks it twice, before and during the pass.
#[test]
fn a_full_sample_whose_holder_passes_is_put_to_the_filters_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::engine::Filter;

    #[derive(Debug)]
    struct Counted(WorkerId, Arc<AtomicUsize>);

    impl Filter for Counted {
        fn name(&self) -> &'static str {
            "counted"
        }

        fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
            if row.id == self.0 {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
            true
        }

        fn row_wise(&self) -> bool {
            true
        }
    }

    let asks_over = |depths: &[usize]| {
        let asks = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&asks);
        let kept = Kept::under(1, depths, &[], move |document, stages, list| {
            let deep = worker_id(list[0].as_ref());
            let made = move || Box::new(Counted(deep, Arc::clone(&counted))) as Box<dyn Filter>;
            stages.filter("counted", made).expect("a free name");
            let profile = document.profiles.get_mut("cache_aware");
            let profile = profile.expect("the preset's profile");
            profile.filter.push(FilterSpec::Name("counted".to_owned()));
        });
        let deepest = BTreeSet::from([(0, 3)]);
        asks.store(0, Ordering::Relaxed);
        assert_eq!(kept.picks(States::default()), deepest);
        let first = asks.swap(0, Ordering::Relaxed);
        let tried = [kept.id(depths.len() - 1)];
        let retry = States {
            tried: &tried,
            ..States::default()
        };
        assert_eq!(kept.picks(retry), deepest);
        (first, asks.load(Ordering::Relaxed))
    };
    assert_eq!(asks_over(&sixteen(&[3, 2])), (16, 16), "once a decision");
    let short = [3, 2, 0, 0, 0, 0, 0, 0];
    assert_eq!(asks_over(&short), (32, 32), "the test, then the pass");
}

/// The classic policy considers all eligible tenants of a match. Here the tree samples one of two.
/// Whichever it draws, the retry must pick the untried tenant.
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
