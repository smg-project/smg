//! An index's word of its blocks and who decides beside it: a model's first
//! block and its last, an index that holds none, a table met while it is
//! read, a profile that reads a tree or sent prefixes alone, a stage that
//! reads the index's holders, a host that lends no tree, and a profile
//! that reads no affinity.

use super::*;

/// A model's first block decides the next request by the index. The host
/// lends its index while it holds no block, and the list's table reads it
/// as none: a request is decided inside the lent token tree. Once a
/// worker's events store a block, the next decision finds the index's word
/// moved and reads the table again inside its second. The index then names
/// the request's holder alone, and no tree's match is made. The classic
/// policy asks its index ahead of its trees, for a request of token ids
/// under a tree index that it does not shed for KV pressure first
/// (`event_index_for`, `model_gateway/src/policies/cache_aware.rs`), and
/// decides by the index alone once it holds a block
/// (`select_worker_scanned`).
#[test]
fn a_models_first_block_decides_the_next_request_by_the_index() {
    let (affinity, index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    // Under the index that holds no block the tree decides, and stores the
    // pick's prompt for its worker.
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    let in_tree = bed.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(1, 0, 4)]);
    assert!(in_tree.tree.is_some(), "a tree's match");
    // Worker 2's events store the prompt. The next decision, at the same
    // instant, is the index's: its one holder by its blocks.
    store(&index, 2, &hashes_of(&hashed(&asked)));
    let by_index = bed.keyed_whole(&asked, 0, None);
    assert_eq!(by_index.holders, [(2, 4, 0)]);
    assert_eq!(by_index.tree, None, "no tree's match under the index");
}

/// The last block's leaving returns the next request to the tree. While
/// the index holds a block it decides alone, and a pick is written to no
/// tree. Once its last block left, the next decision finds the word moved,
/// reads the table again inside its second, and is decided inside the lent
/// token tree: it is named the worker the tree was written for, and not the
/// worker picked under the index. The classic policy reads an index that
/// holds no block as no index
/// (`event_index_for`, `model_gateway/src/policies/cache_aware.rs`) and
/// decides in its token tree (`select_worker_scanned`).
#[test]
fn the_last_blocks_leaving_returns_the_next_request_to_the_tree() {
    let (affinity, index, _tree) = lending_whenever();
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let asked = tokens(1_000, 4);
    // The tree is written for worker 1 while the index holds no block.
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    // Worker 2 holds the prompt by its events: the index decides, and the
    // pick of worker 3 is written to no tree.
    let (number, mut map) = stored(&index, 2, &hashes_of(&hashed(&asked)));
    assert_eq!(bed.keyed(&asked, 0, Some(3)), [(2, 4, 0)]);
    // Its blocks leave, and the index holds none. The next decision, at the
    // same instant, is the tree's.
    index.apply_cleared(number, &mut map);
    let in_tree = bed.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(1, 0, 4)]);
    assert!(in_tree.tree.is_some(), "a tree's match");
}

/// A table handed an index that holds no block reads as a table handed
/// none. No worker is asked for its number and the index's lookup is not
/// made. Under a hash index the record of sent prefixes speaks for every
/// worker of the list: a pick is written there, and the next request is
/// named its worker.
#[test]
fn an_index_that_holds_no_block_is_read_as_no_index() {
    /// An index that holds no block, and counts what it is asked.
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

    /// Hands the index whenever it is asked, and lends no tree.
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

/// A decision that meets a table another decision is reading decides by
/// the table that stands. The model's first block moves the index's word,
/// and one decision reads the list's table again. A decision made inside
/// that read is decided by the old table, inside the tree: the old word
/// decides for the length of one read, and no decision waits.
#[test]
fn a_decision_that_meets_a_table_being_read_decides_by_the_one_that_stands() {
    /// A host that lends its index whenever it is asked, and its token
    /// tree, and runs `met` once inside its next lending of the index:
    /// where the decision that reads the table again asks it.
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
    // Under the index that holds no block the tree is written for worker 1.
    assert!(bed.keyed(&asked, 0, Some(1)).is_empty());
    // The model's first block: worker 2 holds the prompt by its events.
    store(&index, 2, &hashes_of(&hashed(&asked)));
    // The next decision reads the table again. Inside its read, where it
    // asks the host for the index, a second decision meets the list.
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

/// Under a tree index a profile that reads sent prefixes, and no stage of
/// which reads the index's holders, is decided inside the lent token tree
/// under a model whose index holds a block too. Its table asks for the
/// tree beside the index: its request is named the worker the tree was
/// written for, and not the index's holder of the same prompt. Where its
/// host names no entry, or lends no tree, it is named nobody: the index
/// names it nothing. A profile that reads cache events is named the
/// index's holder alone, over each of the two hosts. The classic policy
/// takes at most one of its three cache-aware roads for a request
/// (`select_worker_scanned` in `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_reader_of_sent_prefixes_alone_is_decided_in_the_token_tree_beside_an_index() {
    let (affinity, index, _tree) = lending_whenever();
    let asked = tokens(1_000, 4);
    // Worker 2 holds the prompt by its events.
    store(&index, 2, &hashes_of(&hashed(&asked)));
    let alone = Bed::new(affinity, alone_sampled(4), 4);
    // The tree is written for worker 1, beside the index.
    assert!(alone.keyed(&asked, 0, Some(1)).is_empty());
    let in_tree = alone.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(1, 0, 4)]);
    assert!(in_tree.tree.is_some(), "a tree's match");
    assert!(alone.holders(&hashed(&asked), NOW).is_empty(), "no entry");
    // A host that lends no tree: the index names such a profile nothing
    // there either, though it holds the prompt for worker 2.
    let (unlent, _, held) = hosted(true);
    let held = held.expect("the host's index");
    store(&held, 2, &hashes_of(&hashed(&asked)));
    let bare = Bed::new(unlent, alone_sampled(4), 4);
    assert!(bare.holders(&hashed(&asked), NOW).is_empty(), "no tree");
    // That host's index names worker 2 to a profile that reads cache events.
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

/// A reader of its holders in a tree alone is named no warming row, beside
/// an index that holds a block too. The index names its request nothing,
/// and a tree's holders carry no block of the index's, which the warm-up
/// stage tells a miss by: named a warming row, the request would be a miss
/// to that stage whatever its tree matched. Two workers: the first was sent
/// the prompt and holds it by its events, the second holds nothing and is
/// thin. The warm-up stage's numbers take every miss for a warming worker
/// and divert no hit. Named no warming row, the stages pick the first
/// worker. A request that names no entry, or whose host lends no tree, is
/// named nobody and no warming row either. A profile that reads cache
/// events is named the thin worker as warming over the same list, and
/// picks the first too: the index's holder is a hit. The classic policy
/// calls its warm-up slice on its road of cache events alone
/// (`select_worker_event_driven` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_reader_of_a_tree_alone_is_named_no_warming_row() {
    use crate::document::spec::{AffinitySource, ScoreSpec};

    // The cache-aware preset under a warm-up stage that takes every miss
    // and diverts no hit, its prefix stage reading sent prefixes alone
    // where `alone`.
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
    // Worker 0 holds the prompt by its events, and worker 1 nothing.
    store(&index, 0, &hashes_of(&hashes));
    let rows = records(&[WorkerId(1), WorkerId(2)]);
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    // The row the profile's own stages pick for the request, its entry
    // named in the lent tree.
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
    // The tree is written for worker 0, beside the index.
    assert!(alone.keyed(&asked, 0, Some(0)).is_empty());
    let in_tree = alone.keyed_whole(&asked, 0, None);
    assert_eq!(in_tree.holders, [(0, 0, 8)]);
    assert!(in_tree.warming.is_empty(), "no warming row beside a tree");
    assert_eq!(placed(&alone), 0, "the worker the tree names");
    // No entry named: nobody holds the prompt, and nobody warms.
    let unnamed = alone.decide(&request(&hashes, 7, NOW), None);
    assert_eq!(unnamed, Some(Named::default()));
    // Nor under a host that lends no tree, whose index holds the prompt
    // for worker 0 the same.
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

/// A filter or a picker that declares that it reads a request's holders
/// from the cache events keeps the index's lookup beside a prefix stage
/// that reads sent prefixes alone. Under a tree index a profile reads its
/// holders in a tree alone where no stage of it reads those holders: a
/// scorer, a filter or its picker can each turn the word. It is a word of
/// its own: the record of sent prefixes speaks by the scorers' word,
/// which no filter and no picker turns. So a filter its host registers
/// is named the index's holder of a prompt. Named nobody, a filter that
/// keeps a holder alone would refuse every worker.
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

    /// A stage that declares that it reads a request's holders from the
    /// cache events: a filter that keeps every row, and a picker.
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
    // The cache-aware preset, its prefix stage reading sent prefixes
    // alone, turned by `change`.
    let under = |change: &dyn Fn(&mut ProfileSpec)| {
        let mut document = reading_alone(PolicySpec::preset("cache_aware").expect("the preset"));
        document.generation = 1;
        let profile = document.profiles.get_mut("cache_aware");
        change(profile.expect("the preset's profile"));
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
    };
    // The scorers' word of the record, then the word of every stage.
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
    // Worker 2 holds the prompt by its events.
    store(&index, 2, &hashes_of(&hashed(&asked)));
    let bed = Bed::new(affinity, filtered, 4);
    let by_index = bed.keyed_whole(&asked, 0, None);
    assert_eq!(by_index.holders, [(2, 4, 0)]);
    assert_eq!(by_index.tree, None, "no tree's match under the index");
}

/// Under a tree index a host that lends no tree is named no holder for a
/// single request that is named its rows, of text or of token ids under a
/// model whose index holds no block: such a decision reads no record.
/// A pick of such a request writes no prefix, so the next one is named
/// nobody too, and the model's record of sent prefixes stays empty. Among
/// its cache-aware roads the classic policy sends such a request to a tree
/// of its own under its tree index (`select_worker_scanned` in
/// `model_gateway/src/policies/cache_aware.rs`): a host that wants those
/// holders named lends its trees.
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

/// A profile whose stages read no affinity is named no row: its decision
/// is handed the request as it stands, and the host is asked nothing. Under
/// a document none of whose bindings reads affinity, its list keeps no
/// table.
#[test]
fn a_profile_that_reads_no_affinity_is_named_no_row() {
    let (affinity, host, _) = hosted(true);
    let bed = Bed::new(affinity, preset("least_load"), 4);
    let asked = prompt(1_000, 4);
    assert_eq!(bed.decide(&request(&asked, 7, NOW), Some(1)), None);
    assert_eq!(host.asked.load(Ordering::Relaxed), 0);
    assert!(bed.pool.table.load().is_none(), "no table is read");
}
