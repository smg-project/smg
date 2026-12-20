//! When the host lends the index even while empty, the table can see the first block arrive
//! or the last leave. The next lookup refreshes it within the same second unless another
//! refresh is in progress. In tree mode, classic `select_worker_scanned` takes at most one
//! cache-aware path. For token IDs past the KV pressure check it uses the event index alone
//! if nonempty and its token tree otherwise. Only the event path runs classic warm-up.

use super::*;

#[test]
fn a_models_first_block_decides_the_next_request_by_the_index() {
    let (affinity, index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    let in_tree = bed.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(1, 0, 4)]);
    assert!(in_tree.tree.is_some(), "a tree's match");
    store(&index, 2, &hashes_of(&hashed(&asked)));
    let by_index = bed.keyed_whole(&asked, 0, None);
    assert_eq!(by_index.holders, [(2, 4, 0)]);
    assert_eq!(by_index.tree, None, "no tree's match under the index");
}

/// An index-only pick must leave the tree's previous placement intact.
#[test]
fn the_last_blocks_leaving_returns_the_next_request_to_the_tree() {
    let (affinity, index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    let (number, mut map) = stored(&index, 2, &hashes_of(&hashed(&asked)));
    assert_eq!(bed.keyed(&asked, 0, Some(3)), [(2, 4, 0)]);
    index.apply_cleared(number, &mut map);
    let in_tree = bed.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(1, 0, 4)]);
    assert!(in_tree.tree.is_some(), "a tree's match");
}

/// With a hash index and no event blocks, sent prefixes can name any worker on the list.
#[test]
fn an_index_that_holds_no_block_is_read_as_no_index() {
    #[derive(Default)]
    struct Empty {
        numbers: AtomicUsize,
        lookups: AtomicUsize,
    }

    impl CacheIndex for Empty {
        fn worker_number(&self, _: &str) -> Option<u32> {
            self.numbers.fetch_add(1, Ordering::Relaxed);
            None
        }

        fn holds_a_block(&self) -> bool {
            false
        }

        fn worker_blocks(&self, _: u32) -> usize {
            0
        }

        fn deepest_into(
            &self,
            _: &[u64],
            _: u32,
            _: &[u64],
            _: usize,
            _: &mut dyn FnMut(u32) -> u32,
            kept: &mut Vec<(u32, u32)>,
        ) {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            kept.clear();
        }
    }

    struct Lends(Arc<Empty>);

    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(BLOCK)
        }
    }

    let empty = Arc::new(Empty::default());
    let bed = Bed::new(Affinity::default(), recorded("cache_aware"), 2);
    bed.affinity
        .set_indexes(Arc::new(Lends(Arc::clone(&empty))) as Arc<dyn CacheIndexes>);
    let asked = prompt(1_000, 4);
    let picked = bed.decide(&request(&asked, 7, NOW), Some(0));
    assert!(picked.expect("rows named").holders.is_empty());
    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4)], "by the record");
    assert_eq!(empty.numbers.load(Ordering::Relaxed), 0, "no number asked");
    assert_eq!(empty.lookups.load(Ordering::Relaxed), 0, "no lookup made");
}

/// During the refresh, another decision uses the previous table for the duration of one read
/// without waiting.
#[test]
fn a_decision_that_meets_a_table_being_read_decides_by_the_one_that_stands() {
    /// Run `met` once when the refresh asks the host for its index.
    struct Meets {
        index: Arc<ChainIndex>,
        tree: Arc<TokenTree>,
        met: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    }

    impl CacheIndexes for Meets {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            let met = self.met.lock().take();
            if let Some(met) = met {
                met();
            }
            Some(Arc::clone(&self.index) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(BLOCK)
        }

        fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
            Some(Arc::clone(&self.tree))
        }
    }

    let index = Arc::new(ChainIndex::new());
    let host = Arc::new(Meets {
        index: Arc::clone(&index),
        tree: Arc::new(TokenTree::with_config(BLOCK as usize, Default::default())),
        met: Mutex::new(None),
    });
    let bed = Arc::new(Bed::new(Affinity::default(), preset("cache_aware"), 4));
    bed.affinity
        .set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    let asked = tokens(1_000, 4);
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    store(&index, 2, &hashes_of(&hashed(&asked)));
    let inside = Arc::new(Mutex::new(None));
    let (list, seen, key) = (Arc::clone(&bed), Arc::clone(&inside), asked.clone());
    *host.met.lock() = Some(Box::new(move || {
        *seen.lock() = Some(list.keyed_whole(&key, 0, None));
    }));
    let reading = bed.keyed_whole(&asked, 0, None);
    assert_eq!(reading.holders, [(2, 4, 0)], "by the table it read");
    assert_eq!(reading.tree, None);
    let met = inside.lock().take().expect("a decision inside the read");
    assert_eq!(met.holders, [(1, 0, 4)], "by the table that stood");
    assert!(met.tree.is_some(), "inside the tree");
}

/// In tree mode, a sent-prefix reader with no stage reading event holders gets no fallback
/// to the index if the host supplies no key or lends no tree.
#[test]
fn a_reader_of_sent_prefixes_alone_is_decided_in_the_token_tree_beside_an_index() {
    let (affinity, index, _tree) = lending_whenever();
    let asked = tokens(1_000, 4);
    store(&index, 2, &hashes_of(&hashed(&asked)));
    let alone = Bed::new(affinity, alone_sampled(4), 4);
    assert!(alone.keyed(&asked, 0, Some(1)).is_empty());
    let in_tree = alone.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(1, 0, 4)]);
    assert!(in_tree.tree.is_some(), "a tree's match");
    assert!(alone.holders(&hashed(&asked), NOW).is_empty(), "no entry");
    let (unlent, _, held) = hosted(true);
    let held = held.expect("the host's index");
    store(&held, 2, &hashes_of(&hashed(&asked)));
    let bare = Bed::new(unlent, alone_sampled(4), 4);
    assert!(bare.holders(&hashed(&asked), NOW).is_empty(), "no tree");
    let merged = Bed {
        pool: PoolAffinity::default(),
        spec: preset("cache_aware"),
        ..bare
    };
    assert_eq!(merged.holders(&hashed(&asked), NOW), [(2, 4, 0)]);

    let events = Bed {
        pool: PoolAffinity::default(),
        spec: preset("cache_aware"),
        ..alone
    };
    let by_index = events.keyed_whole(&asked, 0, None);
    assert_eq!(by_index.holders, [(2, 4, 0)]);
    assert_eq!(by_index.tree, None, "no tree's match under the index");
}

/// A tree-only reader gets no warming row even without a key or lent tree. A warming row
/// would turn every tree hit into a warm-up miss because tree holders carry no index blocks.
#[test]
fn a_reader_of_a_tree_alone_is_named_no_warming_row() {
    use crate::document::spec::{AffinitySource, ScoreSpec};

    // Take every miss for a warming worker and divert no hit.
    let spec = |alone: bool| {
        let stage = WarmupSliceParams {
            weight: 8.0,
            share: Some(1.0),
            blocks: Some(1),
            thin_ratio: Some(0.5),
            divert_every: Some(0),
            ..WarmupSliceParams::default()
        };
        ruled_by(stage, |profile| {
            for stage in &mut profile.score {
                if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                    prefix.source = alone.then_some(AffinitySource::Predictor);
                }
            }
        })
    };
    let (affinity, index, _tree) = lending_whenever();
    let asked = tokens(1_000, 8);
    let hashes = hashed(&asked);
    store(&index, 0, &hashes_of(&hashes));
    let rows = records(&[WorkerId(1), WorkerId(2)]);
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let placed = |bed: &Bed| {
        let key = TokenKey::of(Cow::Borrowed(&asked[..]), 0);
        let mut scratch = Scratch::new();
        let decision = decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&hashes, 7, NOW),
            None,
            |_| Some(key),
            || None,
            |_| true,
            |request| {
                let engine = bed.spec.engine();
                engine.decide(request, &pool, &rows, &Constraints::default(), &mut scratch)
            },
        );
        let pick = decision.pick().expect("a pick");
        pick.targets.first().expect("a target").position
    };
    let alone = Bed::new(affinity, spec(true), 2);
    assert!(alone.keyed(&asked, 0, Some(0)).is_empty());
    let in_tree = alone.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(0, 0, 8)]);
    assert!(in_tree.warming.is_empty(), "no warming row beside a tree");
    assert_eq!(placed(&alone), 0, "the worker the tree names");
    let unnamed = alone.decide(&request(&hashes, 7, NOW), None);
    assert_eq!(unnamed, Some(Named::default()));
    // The index still holds worker 0's prompt even though this host lends no tree.
    let (unlent, _, held) = hosted(true);
    store(&held.expect("the host's index"), 0, &hashes_of(&hashes));
    let bare = Bed::new(unlent, spec(true), 2);
    let bare = bare.decide(&request(&hashes, 7, NOW), None);
    assert_eq!(bare, Some(Named::default()), "no tree lent");

    let events = Bed {
        pool: PoolAffinity::default(),
        spec: spec(false),
        ..alone
    };
    let by_index = events.keyed_whole(&asked, 0, None);
    assert_eq!(by_index.holders, [(0, 8, 0)]);
    assert_eq!(by_index.warming, [1], "the thin worker warms");
    assert_eq!(placed(&events), 0, "the index's holder is a hit");
}

/// In tree mode a scorer, filter or picker can require event holders even beside a predictor-only
/// prefix stage. Only scorers determine `reads_sent_alone_for`.
#[test]
fn a_stage_that_reads_the_indexs_holders_keeps_the_lookup_beside_a_reader_of_sent_prefixes() {
    use crate::{
        document::{spec::ProfileSpec, Needs},
        engine::{
            decision::Targets,
            framework::{Filter, Picker, TieBand},
            view::{Candidate, Constraints},
        },
        stages::{lifecycle::Lifecycle, registry::StageRegistry},
    };

    /// Only declares that it reads event holders: the filter keeps every row and the picker picks
    /// nothing. A filter that kept only holders would reject every worker without the lookup.
    #[derive(Debug)]
    struct ReadsHolders;
    fn declared() -> Needs {
        Needs {
            affinity: true,
            events: true,
            token_hashes: true,
            ..Needs::default()
        }
    }
    impl Filter for ReadsHolders {
        fn name(&self) -> &'static str {
            "reads-holders"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn needs(&self) -> Needs {
            declared()
        }
    }
    impl Lifecycle for ReadsHolders {}
    impl Picker for ReadsHolders {
        fn name(&self) -> &'static str {
            "picks-by-holders"
        }

        fn pick(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            _: &mut Targets,
        ) {
        }

        fn needs(&self) -> Needs {
            declared()
        }
    }
    let mut catalog = StageRegistry::builtin();
    let added = catalog.filter("reads-holders", || Box::new(ReadsHolders));
    let added =
        added.and_then(|catalog| catalog.picker("picks-by-holders", || Box::new(ReadsHolders)));
    added.expect("two free names");
    let under = |change: &dyn Fn(&mut ProfileSpec)| {
        let mut document = reading_alone(PolicySpec::preset("cache_aware").expect("the preset"));
        document.generation = 1;
        let profile = document.profiles.get_mut("cache_aware");
        change(profile.expect("the preset's profile"));
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
    };
    let words = |spec: &AppliedSpec| {
        let engine = spec.engine();
        let sent = engine.reads_sent_alone_for(MODEL, Phase::Single);
        (sent, engine.reads_tree_alone_for(MODEL, Phase::Single))
    };
    assert_eq!(words(&under(&|_| {})), (true, true), "no stage declares");
    let picked = under(&|profile| profile.pick = "picks-by-holders".into());
    assert_eq!(words(&picked), (true, false), "the picker declares it");
    let filtered = under(&|profile| profile.filter.push("reads-holders".into()));
    assert_eq!(words(&filtered), (true, false), "a filter declares it");

    let (affinity, index, _tree) = lending_whenever();
    let asked = tokens(1_000, 4);
    store(&index, 2, &hashes_of(&hashed(&asked)));
    let bed = Bed::new(affinity, filtered, 4);
    let by_index = bed.keyed_whole(&asked, 0, None);
    assert_eq!(by_index.holders, [(2, 4, 0)]);
    assert_eq!(by_index.tree, None, "no tree's match under the index");
}

/// In tree mode with no event blocks, these single requests with named rows bypass the record.
/// A host must lend trees for the holders that classic tree routing finds in its own trees.
#[test]
fn a_host_that_lends_no_tree_is_named_no_holder_for_a_single_request() {
    let (affinity, _, _) = hosted(true);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    for asked in [prompt(1_000, 4), worded(&text(1_000, 4))] {
        let picked = bed.decide(&request(&asked, 7, NOW), Some(1));
        assert!(picked.expect("rows named").holders.is_empty());
        assert!(bed.holders(&asked, NOW).is_empty(), "nobody is named");
    }
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    let record = table.record.as_ref().expect("the model's record");
    assert_eq!(record.predictor.read().len(), 0, "nothing is written");
}

/// The decision gets the unchanged request without querying the host. When no binding reads
/// affinity, the list keeps no table.
#[test]
fn a_profile_that_reads_no_affinity_is_named_no_row() {
    let (affinity, host, _) = hosted(true);
    let bed = Bed::new(affinity, preset("least_load"), 4);
    let asked = prompt(1_000, 4);
    assert_eq!(bed.decide(&request(&asked, 7, NOW), Some(1)), None);
    assert_eq!(host.asked.load(Ordering::Relaxed), 0);
    assert!(bed.pool.table.load().is_none(), "no table is read");
}
