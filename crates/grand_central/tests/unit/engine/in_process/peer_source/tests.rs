use std::{
    collections::HashMap,
    slice::from_ref,
    sync::atomic::{AtomicU64, Ordering},
    thread,
};

use kv_index::{
    compute_request_content_hashes, request_prefix_hashes, ChainBlockMap, ChainIndex, GroupKind,
    GroupViews, StoredBlock,
};
use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::builder::BasicWorkerBuilder,
    labels::SHADOW_LABEL,
    test_support::no_health_check,
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, IndexSpec, PeerReadSpec, PolicySpec},
    engine::{
        in_process::peer_groups::{Group, PeerDomain, PeerGroup},
        overlap::deepest_within_groups,
        CacheIndex, CacheIndexes, PeerGroups,
    },
    stages::StageRegistry,
    tests::label_reads,
};

mod locality_and_kv;
mod stack_bitsets;

const MODEL: &str = "model-a";
/// Each worker lists it behind `MODEL`, and the spec turns its peer reads off.
const SECOND: &str = "model-b";
const BLOCK: u32 = 64;

#[derive(Default)]
struct Index {
    chain: ChainIndex,
    groups: GroupViews,
    peers: PeerGroups,
    first_number: u32,
    /// What it answers for the number of one address, in place of the number it has.
    answers: Option<(&'static str, Option<u32>)>,
    /// Numbers are taken back while a lookup runs.
    renumbers: bool,
    reused: AtomicU64,
}

impl CacheIndex for Index {
    fn worker_number(&self, address: &str) -> Option<u32> {
        if let Some((_, number)) = self.answers.filter(|&(at, _)| at == address) {
            return number;
        }
        Some(self.first_number + self.chain.worker_id(address)?)
    }

    fn peers(&self) -> Option<&PeerGroups> {
        Some(&self.peers)
    }

    fn numbers_reused(&self) -> u64 {
        self.reused.load(Ordering::Relaxed)
    }

    fn worker_blocks(&self, number: u32) -> usize {
        self.chain.worker_block_count(number - self.first_number)
    }

    fn deepest_into(
        &self,
        hashes: &[u64],
        size: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        self.reused
            .fetch_add(self.renumbers.into(), Ordering::Relaxed);
        let (chain, groups) = (&self.chain, &self.groups);
        let words = within
            .get(self.first_number as usize / 64..)
            .unwrap_or_default();
        deepest_within_groups(chain, groups, hashes, size, words, cap, below, kept);
        kept.iter_mut()
            .for_each(|(number, _)| *number += self.first_number);
    }
}

struct Lends(Arc<Index>);

impl CacheIndexes for Lends {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(BLOCK)
    }
}

/// The worker `name` with the first `blocks` blocks of the prompt in its cache.
struct Holds<'a>(&'a str, u32, &'a [(&'a str, &'a str)]);

struct Bed {
    engine: InProcess,
    index: Arc<Index>,
    workers: HashMap<String, Arc<dyn Worker>>,
}

fn prompt() -> Vec<u32> {
    (1_000..1_000 + 64 * BLOCK).collect()
}

fn address(name: &str) -> String {
    format!("grpc://{name}:9000")
}

impl Bed {
    fn new(peer_reads: Option<PeerReadSpec>, holds: &[Holds]) -> Self {
        Self::over(Index::default(), peer_reads, holds)
    }

    fn over(index: Index, peer_reads: Option<PeerReadSpec>, holds: &[Holds]) -> Self {
        let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
        document.generation = 1;
        Self::under(document, index, peer_reads, holds)
    }

    fn under(
        mut document: PolicySpec,
        index: Index,
        peer_reads: Option<PeerReadSpec>,
        holds: &[Holds],
    ) -> Self {
        let settings = IndexSpec {
            peer_reads,
            ..IndexSpec::default()
        };
        document.index.insert("*".into(), settings);
        let off = PeerReadSpec {
            enabled: false,
            ..PeerReadSpec::default()
        };
        let settings = IndexSpec {
            peer_reads: Some(off),
            ..IndexSpec::default()
        };
        document.index.insert(SECOND.into(), settings);
        let index = Arc::new(index);
        let engine = Self::engine(&document, &index);
        let spec = &engine.in_force().spec;
        let workers = holds.iter().map(|held| {
            let worker = Self::worker(&index, spec, held);
            (worker.url().to_owned(), worker)
        });
        let workers = workers.collect();
        Self {
            engine,
            index,
            workers,
        }
    }

    fn applied(document: &PolicySpec) -> AppliedSpec {
        let catalog = StageRegistry::builtin()
            .naming_peers()
            .holding_labels()
            .sending_copies();
        AppliedSpec::validate_in(document, &catalog, &[]).expect("it validates")
    }

    /// Puts `document` in force as the next spec, and joins no worker again.
    fn push(&self, document: &PolicySpec) {
        let mut document = document.clone();
        document.generation = self.engine.in_force().spec.generation() + 1;
        let pushed = self.engine.apply(Self::applied(&document));
        pushed.expect("a newer generation");
    }

    fn engine(document: &PolicySpec, index: &Arc<Index>) -> InProcess {
        let engine = InProcess::new(Self::applied(document));
        engine
            .affinity
            .set_indexes(Arc::new(Lends(Arc::clone(index))));
        engine
    }

    /// An engine under `document` over this bed's own index and workers, joined as they are.
    fn beside(&self, document: &PolicySpec) -> Self {
        Self {
            engine: Self::engine(document, &self.index),
            index: Arc::clone(&self.index),
            workers: self.workers.clone(),
        }
    }

    fn built(name: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new(address(name));
        for &(key, value) in labels {
            if key == "spec.pairing_protocol" {
                spec.pairing_protocol = Some(value.to_owned());
            }
        }
        let mut built = <BasicWorkerBuilder>::from_spec(spec)
            .models(vec![
                ModelCard::new(MODEL),
                ModelCard::new(SECOND).with_alias("b"),
            ])
            .health_config(no_health_check())
            .label("peer_prefix_endpoints", format!(r#"["{name}:7100"]"#))
            .label("peer_prefix_identity", "aa");
        for &(key, value) in labels {
            built = match key {
                "role" => built.worker_type(WorkerType::Decode),
                "spec.pairing_protocol" => built,
                key => built.label(key, value),
            };
        }
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    }

    fn worker(
        index: &Index,
        spec: &AppliedSpec,
        Holds(name, blocks, labels): &Holds,
    ) -> Arc<dyn Worker> {
        let worker = Self::built(name, labels);
        let held = &prompt()[..(blocks * BLOCK) as usize];
        let contents = compute_request_content_hashes(held, BLOCK as usize);
        let sequences = request_prefix_hashes(&contents);
        let blocks: Vec<StoredBlock> = sequences
            .into_iter()
            .zip(contents)
            .map(|(seq_hash, content_hash)| StoredBlock {
                seq_hash,
                content_hash,
            })
            .collect();
        let number = index.chain.intern_worker(worker.url()).expect("a number");
        index
            .chain
            .apply_stored(number, &blocks, None, &mut ChainBlockMap::new())
            .expect("the blocks are stored");
        let groups = || spec.peer_groups(&*worker);
        index
            .peers
            .join(&*worker, || Some(index.first_number + number), groups);
        worker
    }

    fn stands(&self, name: &str, status: WorkerStatus) {
        self.workers[&address(name)].set_status(status);
        self.join(name);
    }

    fn join_each(&self) {
        ["reader", "holder"]
            .into_iter()
            .for_each(|name| self.join(name));
    }

    fn join(&self, name: &str) {
        let worker = &*self.workers[&address(name)];
        let number = self.index.worker_number(worker.url()).expect("a number");
        let spec = &self.engine.in_force().spec;
        self.index
            .peers
            .join(worker, || Some(number), || spec.peer_groups(worker));
    }

    fn peer_under(&self, model: &str, reader: &str, tokens: &[u32]) -> Option<(String, u32)> {
        let reader = self.workers[&address(reader)].as_ref();
        let at = |address: &str| self.workers.get(address).cloned();
        let seeds = HashSeeds::PLAIN;
        let peer = self.engine.peer_source(reader, model, tokens, seeds, at)?;
        Some((peer.endpoint.to_string(), peer.tokens))
    }

    fn peer_for(&self, reader: &str, tokens: &[u32]) -> Option<(String, u32)> {
        self.peer_under(MODEL, reader, tokens)
    }

    fn peer(&self) -> Option<(String, u32)> {
        self.peer_for("reader", &prompt())
    }
}

fn named(endpoint: &str, blocks: u32) -> Option<(String, u32)> {
    (blocks > 0).then(|| (endpoint.to_owned(), blocks * BLOCK))
}

#[test]
fn a_worker_reads_from_the_deepest_holder_of_its_own_identity() {
    let holds = [
        Holds("reader", 2, &[]),
        Holds("shallow", 40, &[]),
        Holds("deep", 60, &[]),
        Holds("other-model", 64, &[("peer_prefix_identity", "bb")]),
        Holds("no-peer", 64, &[("peer_prefix_endpoints", "[]")]),
    ];
    let bed = Bed::new(None, &holds);
    assert_eq!(bed.peer(), named("deep:7100", 58));
    assert_eq!(bed.peer_for("no-peer", &prompt()), None);
    assert_eq!(bed.peer_for("deep", &prompt()), None);

    let off = PeerReadSpec {
        enabled: false,
        ..PeerReadSpec::default()
    };
    assert_eq!(Bed::new(Some(off), &holds).peer(), None);
}

#[test]
fn a_read_below_the_least_tokens_is_not_named() {
    // Unset, the least is 2,048 tokens: 32 blocks.
    for (own, held, blocks) in [
        (0, 0, 0),
        (0, 31, 0),
        (0, 32, 32),
        (10, 41, 0),
        (10, 42, 32),
        (30, 30, 0),
        (33, 64, 0),
        (64, 20, 0),
    ] {
        let bed = Bed::new(None, &[Holds("reader", own, &[]), Holds("peer", held, &[])]);
        let peer = named("peer:7100", blocks);
        assert_eq!(bed.peer(), peer, "{own} blocks of its own beside {held}");
    }
    let one_block = PeerReadSpec {
        min_tokens: BLOCK,
        ..PeerReadSpec::default()
    };
    let holds = [Holds("reader", 10, &[]), Holds("peer", 11, &[])];
    let bed = Bed::new(Some(one_block), &holds);
    assert_eq!(bed.peer(), named("peer:7100", 1));
    let short = &prompt()[..BLOCK as usize - 1];
    assert_eq!(bed.peer_for("reader", short), None);
}

#[test]
fn a_request_is_held_to_the_settings_of_the_model_it_names() {
    let bed = Bed::new(None, &[Holds("reader", 0, &[]), Holds("peer", 40, &[])]);
    for (model, blocks) in [(MODEL, 40), (SECOND, 0), ("b", 0), ("unlisted", 40)] {
        let peer = bed.peer_under(model, "reader", &prompt());
        assert_eq!(peer, named("peer:7100", blocks), "{model}");
    }
}

#[test]
fn a_domain_label_keeps_a_read_among_workers_of_one_value() {
    let reads = PeerReadSpec {
        domain_label: Some("rack".to_owned()),
        ..PeerReadSpec::default()
    };
    let holds = [
        Holds("reader", 0, &[("rack", "one")]),
        Holds("near", 40, &[("rack", "one")]),
        Holds("far", 60, &[("rack", "two")]),
        Holds("unlabelled", 60, &[]),
    ];
    let bed = Bed::new(Some(reads), &holds);
    assert_eq!(bed.peer(), named("near:7100", 40));
    assert_eq!(bed.peer_for("unlabelled", &prompt()), None);
    assert!(Bed::new(None, &holds)
        .peer()
        .is_some_and(|peer| peer.1 == 60 * BLOCK));
}

/// A document over the workers with the label `live`, with a `shadow` over those with `copies`.
fn sided(live: &str, copies: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
        "view":{{"labels":["lane=live","lane=trial","zone=a","zone=b"]}},
        "profiles":{{"live":{{"pick":"random"}}}},
        "bindings":[{{"labels":["{live}"],"profile":"live","shadow":{{"labels":["{copies}"]}}}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy document")
}

#[test]
fn no_worker_reads_across_the_sides_of_a_shadow() {
    let shadowed = sided("lane=live", "lane=trial");
    let copies = shadowed.for_copies().expect("a binding has a shadow");
    let holds = |live: u32, trial: u32| {
        [
            Holds("reader", 0, &[("lane", "live")]),
            Holds("live", live, &[("lane", "live")]),
            Holds("trial", trial, &[("lane", "trial")]),
            Holds("trial-reader", 0, &[("lane", "trial")]),
        ]
    };
    // Whichever side holds more, whichever engine is asked, and whichever joined the workers.
    for (live, trial) in [(40, 60), (60, 40)] {
        let holds = holds(live, trial);
        let own = Bed::under(shadowed.clone(), Index::default(), None, &holds);
        let second = Bed::under(copies.clone(), Index::default(), None, &holds);
        let beds = [
            ("the live engine", &own),
            ("the copies' over the same index", &own.beside(&copies)),
            ("the copies' alone", &second),
            ("the live over the copies' index", &second.beside(&shadowed)),
        ];
        for (engine, bed) in beds {
            let read = bed.peer_for("reader", &prompt());
            assert_eq!(
                read,
                named("live:7100", live),
                "{engine}, {live} and {trial}"
            );
            let read = bed.peer_for("trial-reader", &prompt());
            assert_eq!(
                read,
                named("trial:7100", trial),
                "{engine}, {live} and {trial}"
            );
        }
    }

    // The labels of a document with no `shadow` part no peers.
    let mut plain = shadowed;
    plain.bindings[0].shadow = None;
    let bed = Bed::under(plain, Index::default(), None, &holds(40, 60));
    assert_eq!(bed.peer_for("reader", &prompt()), named("trial:7100", 60));
}

/// Two workers that are of one side under [`by_lane`] and of two under [`by_zone`].
const MOVED: [Holds; 2] = [
    Holds("reader", 0, &[("lane", "live"), ("zone", "a")]),
    Holds("holder", 40, &[("lane", "live"), ("zone", "b")]),
];

fn by_lane() -> PolicySpec {
    sided("lane=live", "lane=trial")
}

fn by_zone() -> PolicySpec {
    sided("zone=a", "zone=b")
}

#[test]
fn a_send_reads_no_label_of_a_shadow_however_many_a_spec_has() {
    let reads = [1, 200].map(|shadows| {
        let mut document = by_lane();
        let first = (0..20).map(|at| format!("a{at}"));
        let second = (0..10).map(|at| format!("b{at}"));
        document.view.labels.extend(first.chain(second));
        let own = document.bindings[0].clone();
        let each = (0..shadows).map(|at| {
            let mut binding = own.clone();
            // The last one takes the request.
            binding.matcher.model = if at + 1 == shadows {
                MODEL.to_owned()
            } else {
                format!("model-{at}")
            };
            let copies = binding.shadow.as_mut().expect("a shadow");
            let apart = [format!("a{}", at % 20), format!("b{}", at / 20)];
            copies.labels.extend(apart);
            binding
        });
        document.bindings = each.collect();
        let bed = Bed::under(document, Index::default(), None, &MOVED);
        let before = label_reads();
        assert_eq!(bed.peer(), named("holder:7100", 40));
        label_reads() - before
    });
    assert_eq!(reads, [0, 0], "with 1 and with 200 shadows");
}

#[test]
fn a_side_told_under_one_spec_says_nothing_under_the_next() {
    let one_side = named("holder:7100", 40);
    for (old, new, before, after) in [
        (by_lane(), by_zone(), &one_side, &None),
        (by_zone(), by_lane(), &None, &one_side),
    ] {
        for [first, second] in [["reader", "holder"], ["holder", "reader"]] {
            let bed = Bed::under(old.clone(), Index::default(), None, &MOVED);
            assert_eq!(&bed.peer(), before);
            bed.push(&new);
            assert_eq!(bed.peer(), None, "nobody joined under the pushed spec");
            bed.join(first);
            assert_eq!(bed.peer(), None, "{first} alone joined under it");
            bed.join(second);
            assert_eq!(&bed.peer(), after);
        }
    }

    // An edit that leaves each `shadow`'s workers as they are moves nobody.
    let bed = Bed::under(by_lane(), Index::default(), None, &MOVED);
    let mut share = by_lane();
    share.bindings[0].shadow.as_mut().expect("a shadow").percent = Some(5);
    bed.push(&share);
    assert_eq!(bed.peer(), one_side);
}

#[test]
fn a_spec_pushed_during_a_send_gives_it_no_side_of_its_own() {
    // Ahead of the send's read of the groups: each worker joined under a spec it does not have.
    for (its_own, pushed) in [(by_zone(), by_lane()), (by_lane(), by_zone())] {
        let joined = Bed::under(pushed, Index::default(), None, &MOVED);
        assert_eq!(joined.beside(&its_own).peer(), None);
    }

    // Behind that read the send ends as if it had run ahead of the push.
    let bed = Bed::under(by_lane(), Index::default(), None, &MOVED);
    let pushed_meanwhile = |address: &str| {
        bed.push(&by_zone());
        bed.join_each();
        bed.workers.get(address).cloned()
    };
    let reader = &*bed.workers[&address("reader")];
    let seeds = HashSeeds::PLAIN;
    let (engine, prompt) = (&bed.engine, prompt());
    let peer = engine.peer_source(reader, MODEL, &prompt, seeds, pushed_meanwhile);
    assert_eq!(
        peer,
        Some(PeerSource::new("holder:7100".into(), 40 * BLOCK))
    );
    assert_eq!(bed.peer(), None, "the next send");
}

#[test]
fn joins_under_two_specs_at_once_name_no_peer_across_the_sides() {
    let one_side = Bed::under(by_lane(), Index::default(), None, &MOVED);
    let apart = one_side.beside(&by_zone());
    let holder = named("holder:7100", 40);
    thread::scope(|scope| {
        for bed in [&one_side, &apart] {
            scope.spawn(|| (0..500).for_each(|_| bed.join_each()));
        }
        for _ in 0..500 {
            assert_eq!(apart.peer(), None);
            let peer = one_side.peer();
            assert!(peer.is_none() || peer == holder, "{peer:?}");
        }
    });
    one_side.join_each();
    assert_eq!((one_side.peer(), apart.peer()), (holder, None));
}

#[test]
fn a_worker_whose_labels_changed_is_on_no_side_until_it_joins_again() {
    let (live, copies) = ([("zone", "a")], [("zone", "b")]);
    for changed in ["reader", "holder"] {
        let holds = [Holds("reader", 0, &live), Holds("holder", 40, &live)];
        let mut bed = Bed::under(by_zone(), Index::default(), None, &holds);
        let one_side = named("holder:7100", 40);
        assert_eq!(bed.peer(), one_side);

        let at = address(changed);
        bed.workers.insert(at.clone(), Bed::built(changed, &copies));
        assert_eq!(bed.peer(), None, "{changed} changed in place");
        bed.join(changed);
        assert_eq!(bed.peer(), None, "{changed} joined the other side");

        let number = bed.index.worker_number(&at).expect("a number");
        bed.index.peers.leave(number, || ());
        assert_eq!(bed.peer(), None, "{changed} left");
        bed.workers.insert(at, Bed::built(changed, &live));
        assert_eq!(bed.peer(), None, "{changed} came back and joined nothing");
        bed.join(changed);
        assert_eq!(bed.peer(), one_side, "{changed} joined its side again");
    }
}

#[test]
fn a_reader_that_the_index_does_not_number_is_on_no_side() {
    let index = Index {
        answers: Some(("grpc://reader:9000", None)),
        ..Index::default()
    };
    assert_eq!(Bed::under(by_lane(), index, None, &MOVED).peer(), None);
}

#[test]
fn deeper_holders_of_another_group_hide_no_peer() {
    let reads = PeerReadSpec {
        domain_label: Some("rack".to_owned()),
        ..PeerReadSpec::default()
    };
    let far: Vec<String> = (0..40).map(|at| format!("far-{at}")).collect();
    let mut holds = vec![
        Holds("reader", 0, &[("rack", "one")]),
        Holds("near", 40, &[("rack", "one")]),
    ];
    holds.extend(far.iter().map(|name| Holds(name, 60, &[("rack", "two")])));
    let bed = Bed::new(Some(reads), &holds);
    assert_eq!(bed.peer(), named("near:7100", 40));
}

#[test]
fn a_shadow_worker_reads_from_its_own_set_alone() {
    let of = |label: &'static str| -> &'static [(&'static str, &'static str)] {
        match label {
            "new" => &[(SHADOW_LABEL, "new")],
            "flags" => &[(SHADOW_LABEL, "flags")],
            _ => &[],
        }
    };
    let found = |reader: &'static str, holder: &'static str| {
        let holds = [
            Holds("reader", 0, of(reader)),
            Holds("holder", 40, of(holder)),
        ];
        Bed::new(Some(PeerReadSpec::default()), &holds).peer()
    };
    for own in ["live", "new"] {
        assert_eq!(found(own, own), named("holder:7100", 40));
        assert_eq!(found(own, "flags"), None);
    }
    assert_eq!(found("new", "live"), None);
}

#[test]
fn a_worker_reads_in_a_group_for_each_way_its_models_tell_peers_apart() {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    let by = |key: Option<&str>, enabled| IndexSpec {
        peer_reads: Some(PeerReadSpec {
            enabled,
            domain_label: key.map(str::to_owned),
            ..PeerReadSpec::default()
        }),
        ..IndexSpec::default()
    };
    document.index.insert(MODEL.into(), by(None, true));
    document.index.insert(SECOND.into(), by(Some("rack"), true));
    let catalog = StageRegistry::builtin().naming_peers();
    let applied = |document: &PolicySpec| {
        AppliedSpec::validate_in(document, &catalog, &[]).expect("it validates")
    };
    let spec = applied(&document);
    let index = Index::default();
    let in_rack = Bed::worker(&index, &spec, &Holds("in-rack", 1, &[("rack", "one")]));
    let bare = Bed::worker(&index, &spec, &Holds("bare", 1, &[]));
    let [plain, racked] = [
        PeerDomain::Default,
        PeerDomain::Label("rack".to_owned(), "one".to_owned()),
    ]
    .map(|domain| {
        let (identity, inference_pool) = ("aa".into(), None);
        PeerGroup(
            Group {
                identity,
                inference_pool,
                domain,
                side: None,
                shadow_set: None,
            },
            vec![None],
        )
    });
    assert_eq!(spec.peer_groups(&*in_rack), [plain.clone(), racked.clone()]);
    let groups = spec.peer_groups(&*bare);
    assert_eq!(groups, from_ref(&plain), "it lacks the second's label");

    let of = |group: &PeerGroup| index.peers.read().numbers(&group.0).map(<[u64]>::to_vec);
    assert_eq!(of(&plain), Some(vec![0b11]));
    assert_eq!(of(&racked), Some(vec![0b01]));
    document.index.insert(MODEL.into(), by(None, false));
    let edited = applied(&document);
    index
        .peers
        .join(&*in_rack, || Some(0), || edited.peer_groups(&*in_rack));
    index
        .peers
        .join(&*bare, || Some(1), || edited.peer_groups(&*bare));
    assert_eq!(of(&plain), None, "the first's reads are off");
    assert_eq!(of(&racked), Some(vec![0b01]));
    index.peers.leave(0, || ());
    assert_eq!(of(&racked), None);

    // A label may have any name and value, and still puts nobody into an `InferencePool`.
    document.index.insert(MODEL.into(), by(None, true));
    document.index.insert(SECOND.into(), by(Some("pool"), true));
    let spec = applied(&document);
    let labelled = Bed::worker(&index, &spec, &Holds("labelled", 1, &[("pool", "ns/one")]));
    let pooled = Bed::worker(&index, &spec, &Holds("pooled", 1, &POOLED));
    let pools = spec.peer_groups(&*pooled);
    let mut apart = spec.peer_groups(&*labelled).into_iter();
    assert!(apart.all(|group| !pools.contains(&group)));
}

const POOLED: [(&str, &str); 2] = [
    ("smg.ai/discovery-provider", "inference-pool"),
    ("smg.ai/inference-pool", "ns/one"),
];

#[test]
fn the_workers_of_an_inference_pool_read_from_each_other_alone() {
    let other = [POOLED[0], ("smg.ai/inference-pool", "ns/two")];
    let labelled = [POOLED[1]];
    let bed = Bed::new(
        None,
        &[
            Holds("reader", 0, &POOLED),
            Holds("beside", 40, &POOLED),
            Holds("elsewhere", 60, &other),
            Holds("by-hand", 60, &labelled),
        ],
    );
    assert_eq!(bed.peer(), named("beside:7100", 40));
    assert_eq!(bed.peer_for("by-hand", &prompt()), None);
}

#[test]
fn a_draining_holder_is_read_and_one_that_is_down_is_not() {
    let holds = [
        Holds("reader", 0, &[]),
        Holds("shallow", 40, &[]),
        Holds("deep", 60, &[]),
    ];
    let bed = Bed::new(None, &holds);
    bed.stands("deep", WorkerStatus::Draining);
    assert_eq!(bed.peer(), named("deep:7100", 60));
    for down in [WorkerStatus::NotReady, WorkerStatus::Failed] {
        bed.stands("deep", down);
        assert_eq!(bed.peer(), named("shallow:7100", 40));
    }
    bed.stands("deep", WorkerStatus::Ready);
    assert_eq!(bed.peer(), named("deep:7100", 60));
}

#[test]
fn any_number_of_deeper_holders_that_are_down_hide_no_peer() {
    let down: Vec<String> = (0..40).map(|at| format!("down-{at}")).collect();
    let mut holds = vec![Holds("reader", 0, &[]), Holds("up", 40, &[])];
    holds.extend(down.iter().map(|name| Holds(name, 60, &[])));
    let bed = Bed::new(None, &holds);
    down.iter()
        .for_each(|name| bed.stands(name, WorkerStatus::NotReady));
    assert_eq!(bed.peer(), named("up:7100", 40));
}

#[test]
fn a_holder_that_changed_since_it_joined_is_not_named() {
    let reads = PeerReadSpec {
        domain_label: Some("rack".to_owned()),
        ..PeerReadSpec::default()
    };
    let holds = [
        Holds("reader", 0, &[("rack", "one")]),
        Holds("holder", 40, &[("rack", "one")]),
        Holds("next", 34, &[("rack", "one")]),
    ];
    let mut bed = Bed::new(Some(reads), &holds);
    assert_eq!(bed.peer(), named("holder:7100", 40));
    for changed in [
        [("rack", "two"), ("peer_prefix_identity", "aa")],
        [("rack", "one"), ("peer_prefix_identity", "bb")],
        [("rack", "one"), ("peer_prefix_endpoints", "[]")],
    ] {
        let again = Bed::built("holder", &changed);
        bed.workers.insert(address("holder"), again);
        assert_eq!(bed.peer(), named("next:7100", 34), "{changed:?}");
    }
}

#[test]
fn a_request_passes_over_three_holders_that_went_down_since_they_joined() {
    for (down, blocks) in [(3, 40), (4, 0)] {
        let down: Vec<String> = (0..down).map(|at| format!("down-{at}")).collect();
        let mut holds = vec![Holds("reader", 0, &[]), Holds("up", 40, &[])];
        holds.extend(down.iter().map(|name| Holds(name, 60, &[])));
        let bed = Bed::new(None, &holds);
        for name in &down {
            bed.workers[&address(name)].set_status(WorkerStatus::NotReady);
        }
        assert_eq!(bed.peer(), named("up:7100", blocks), "past {down:?}");
    }
}

#[test]
fn holders_of_one_depth_share_the_reads() {
    let names = ["a", "b", "c"];
    let readers: Vec<String> = (0..32).map(|i| format!("reader-{i}")).collect();
    let mut holds: Vec<Holds<'_>> = readers.iter().map(|r| Holds(r, 0, &[])).collect();
    holds.extend(names.map(|name| Holds(name, 40, &[])));
    let bed = Bed::new(None, &holds);
    // One reader sticks deterministically to one peer (warm RDMA QP reuse).
    let first = bed.peer_for(&readers[0], &prompt()).expect("a holder");
    for _ in 0..32 {
        assert_eq!(bed.peer_for(&readers[0], &prompt()), Some(first.clone()));
    }
    // Distinct readers spread across every equal-depth holder.
    let mut read: Vec<String> = readers
        .iter()
        .filter_map(|r| Some(bed.peer_for(r, &prompt())?.0))
        .collect();
    assert_eq!(read.len(), readers.len());
    read.sort_unstable();
    read.dedup();
    assert_eq!(read, ["a:7100", "b:7100", "c:7100"]);
}

#[test]
fn a_prefill_reads_from_a_decode_worker() {
    let holds = [
        Holds("reader", 8, &[]),
        Holds("beside", 20, &[]),
        Holds("history", 60, &[("role", "decode")]),
    ];
    assert_eq!(Bed::new(None, &holds).peer(), named("history:7100", 52));
}

#[test]
fn a_worker_that_the_index_numbers_meanwhile_is_no_peer_of_itself() {
    let index = Index {
        answers: Some(("grpc://reader:9000", None)),
        ..Index::default()
    };
    let holds = [Holds("reader", 60, &[]), Holds("peer", 40, &[])];
    assert_eq!(
        Bed::over(index, None, &holds).peer(),
        named("peer:7100", 40)
    );
}

#[test]
fn an_index_may_number_its_workers_past_the_first_thousand() {
    let index = Index {
        first_number: 64_000,
        ..Index::default()
    };
    let holds = [Holds("reader", 30, &[]), Holds("peer", 60, &[])];
    let bed = Bed::over(index, None, &holds);
    assert_eq!(bed.peer(), None, "30 blocks are too few");
    // Past the bound of the affinity table a worker joins no group, and is named no peer.
    for (first_number, blocks) in [(64_000, 50), (1 << 16, 0), (u32::MAX - 8, 0)] {
        let index = Index {
            first_number,
            ..Index::default()
        };
        let holds = [Holds("reader", 10, &[]), Holds("peer", 60, &[])];
        let bed = Bed::over(index, None, &holds);
        assert_eq!(bed.peer(), named("peer:7100", blocks), "{first_number}");
    }
    let index = Index {
        answers: Some(("grpc://reader:9000", Some(1 << 16))),
        ..Index::default()
    };
    let holds = [Holds("reader", 0, &[]), Holds("peer", 60, &[])];
    assert_eq!(Bed::over(index, None, &holds).peer(), None);
}

#[test]
fn a_number_that_is_taken_back_meanwhile_names_nobody() {
    let index = Index {
        renumbers: true,
        ..Index::default()
    };
    let holds = [Holds("reader", 0, &[]), Holds("peer", 60, &[])];
    assert_eq!(Bed::over(index, None, &holds).peer(), None);
}

/// A sliding window's holder keeps the last blocks of a prefix alone and serves none of the first.
#[test]
fn a_holder_that_keeps_only_a_window_is_named_by_what_it_serves() {
    let holds = [Holds("reader", 0, &[]), Holds("windowed", 60, &[])];
    let bed = Bed::new(None, &holds);
    let number = bed
        .index
        .chain
        .worker_id("grpc://windowed:9000")
        .expect("a number");
    let contents = compute_request_content_hashes(&prompt()[..60 * BLOCK as usize], BLOCK as usize);
    let sequences = request_prefix_hashes(&contents);
    let blocks: Vec<_> = sequences.iter().copied().zip(contents).collect();
    let view = bed.index.groups.get_or_create(number);
    let window = 4 * BLOCK;
    view.learn(1, Some(GroupKind::SlidingWindow { window }), 0);
    view.main_stored(None, &blocks);
    view.group_stored(1, &sequences[56..]);
    assert_eq!(bed.peer(), named("windowed:7100", 60));
    let half = &prompt()[..40 * BLOCK as usize];
    assert_eq!(bed.peer_for("reader", half), None);
}

#[test]
fn unset_domain_label_isolates_by_pairing_protocol_and_shares_default_group() {
    let holds = [
        Holds("reader-a", 0, &[("pairing_protocol", "machine-a")]),
        Holds("peer-a", 40, &[("pairing_protocol", "machine-a")]),
        Holds("reader-b", 0, &[("pairing_protocol", "machine-b")]),
        Holds("peer-b", 60, &[("pairing_protocol", "machine-b")]),
        Holds("alone-c", 0, &[("pairing_protocol", "machine-c")]),
    ];
    let bed = Bed::new(None, &holds);
    assert_eq!(
        bed.peer_for("reader-a", &prompt()),
        named("peer-a:7100", 40)
    );
    assert_eq!(
        bed.peer_for("reader-b", &prompt()),
        named("peer-b:7100", 60)
    );
    assert_eq!(bed.peer_for("alone-c", &prompt()), None);

    let plain = Bed::new(None, &[Holds("reader", 0, &[]), Holds("holder", 40, &[])]);
    assert_eq!(plain.peer(), named("holder:7100", 40));
}

#[test]
fn unset_domain_label_keeps_mixed_pairing_protocol_and_unlabelled_workers_apart() {
    let holds = [
        Holds("reader-a", 0, &[("pairing_protocol", "machine-a")]),
        Holds("peer-a", 60, &[("pairing_protocol", "machine-a")]),
        Holds("bare-reader", 0, &[]),
        Holds("bare-peer", 40, &[]),
        Holds("blank-peer", 0, &[("pairing_protocol", "   ")]),
        Holds(
            "cleared-peer",
            52,
            &[
                ("spec.pairing_protocol", " "),
                ("pairing_protocol", "machine-a"),
            ],
        ),
    ];
    let bed = Bed::new(None, &holds);
    assert_eq!(
        bed.peer_for("reader-a", &prompt()),
        named("peer-a:7100", 60)
    );
    assert_eq!(
        bed.peer_for("bare-reader", &prompt()),
        named("cleared-peer:7100", 52)
    );
    assert_eq!(
        bed.peer_for("blank-peer", &prompt()),
        named("cleared-peer:7100", 52),
        "blank pairing_protocol reads in the unlabelled group, not from deeper peer-a"
    );
    let only_labelled_deep = Bed::new(
        None,
        &[
            Holds("bare-reader", 0, &[]),
            Holds("peer-a", 60, &[("pairing_protocol", "machine-a")]),
        ],
    );
    assert_eq!(only_labelled_deep.peer_for("bare-reader", &prompt()), None);
}

#[test]
fn explicit_domain_label_overrides_pairing_protocol() {
    let reads = PeerReadSpec {
        domain_label: Some("rack".to_owned()),
        ..PeerReadSpec::default()
    };
    let holds = [
        Holds(
            "reader",
            0,
            &[("pairing_protocol", "machine-a"), ("rack", "one")],
        ),
        Holds(
            "cross-proto",
            40,
            &[("pairing_protocol", "machine-b"), ("rack", "one")],
        ),
        Holds(
            "other-rack",
            60,
            &[("pairing_protocol", "machine-a"), ("rack", "two")],
        ),
        Holds("no-rack", 60, &[("pairing_protocol", "machine-a")]),
        Holds("no-rack-reader", 0, &[("pairing_protocol", "machine-a")]),
    ];
    let bed = Bed::new(Some(reads), &holds);
    assert_eq!(bed.peer(), named("cross-proto:7100", 40));
    assert_eq!(bed.peer_for("no-rack-reader", &prompt()), None);
}

#[test]
fn spec_pairing_protocol_trims_overrides_label_and_rechecks_on_change() {
    let holds = [
        Holds(
            "reader",
            0,
            &[
                ("spec.pairing_protocol", "  machine-a  "),
                ("pairing_protocol", "wrong"),
            ],
        ),
        Holds("holder", 40, &[("pairing_protocol", "machine-a")]),
        Holds("next", 34, &[("spec.pairing_protocol", "machine-a")]),
        Holds("other", 60, &[("spec.pairing_protocol", "machine-b")]),
    ];
    let mut bed = Bed::new(None, &holds);
    assert_eq!(bed.peer(), named("holder:7100", 40));
    bed.workers.insert(
        address("holder"),
        Bed::built("holder", &[("pairing_protocol", "machine-b")]),
    );
    assert_eq!(bed.peer(), named("next:7100", 34));

    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    let by = |key: Option<&str>| IndexSpec {
        peer_reads: Some(PeerReadSpec {
            domain_label: key.map(str::to_owned),
            ..PeerReadSpec::default()
        }),
        ..IndexSpec::default()
    };
    document.index.insert(MODEL.into(), by(None));
    document
        .index
        .insert(SECOND.into(), by(Some("pairing_protocol")));
    let index = Arc::new(Index::default());
    let engine = Bed::engine(&document, &index);
    let spec = &engine.in_force().spec;
    let specs_only = (0..4).map(|i| format!("spec-only-{i}")).collect::<Vec<_>>();
    let mut workers = HashMap::new();
    for held in [
        Holds("reader", 0, &[("pairing_protocol", "machine-a")]),
        Holds("labelled", 40, &[("pairing_protocol", "machine-a")]),
    ] {
        let worker = Bed::worker(&index, spec, &held);
        workers.insert(worker.url().to_owned(), worker);
    }
    for name in &specs_only {
        let worker = Bed::worker(
            &index,
            spec,
            &Holds(name, 60, &[("spec.pairing_protocol", "machine-a")]),
        );
        workers.insert(worker.url().to_owned(), worker);
    }
    let multi = Bed {
        engine,
        index,
        workers,
    };
    assert_eq!(
        multi.peer_under(SECOND, "reader", &prompt()),
        named("labelled:7100", 40)
    );
    assert_eq!(
        multi.peer_under(MODEL, "reader", &prompt()).map(|(_, t)| t),
        Some(60 * BLOCK)
    );
}
