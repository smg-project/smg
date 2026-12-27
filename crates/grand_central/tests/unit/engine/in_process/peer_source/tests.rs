use kv_index::{
    compute_request_content_hashes, request_prefix_hashes, ChainBlockMap, ChainIndex, StoredBlock,
};
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_worker::{identity::builder::BasicWorkerBuilder, test_support::no_health_check};

use super::*;
use crate::{
    document::spec::{AppliedSpec, IndexSpec, PeerReadSpec, PolicySpec},
    engine::{
        in_process::lists::PublishedList, CacheIndexes, InProcess, PairAdmission, PairLists,
        PartnerClasses, Phase,
    },
};

const MODEL: &str = "model-a";
const BLOCK: u32 = 16;

struct Host(Arc<ChainIndex>);

impl CacheIndexes for Host {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(BLOCK)
    }
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// The worker `name` with the first `blocks` blocks of the prompt in its cache.
struct Holds(&'static str, u32, &'static [(&'static str, &'static str)]);

struct Bed {
    engine: &'static InProcess,
    index: Arc<ChainIndex>,
}

fn prompt() -> Vec<u32> {
    (1_000..1_000 + 64 * BLOCK).collect()
}

fn single(reads: Option<PeerReadSpec>) -> Bed {
    let document = PolicySpec::preset("passthrough").expect("a built-in preset");
    Bed::of(document, reads)
}

fn short_reads() -> PeerReadSpec {
    PeerReadSpec {
        min_tokens: 256,
        ..PeerReadSpec::default()
    }
}

impl Bed {
    fn of(mut document: PolicySpec, peer_reads: Option<PeerReadSpec>) -> Self {
        document.generation = 1;
        let settings = IndexSpec {
            peer_reads,
            ..IndexSpec::default()
        };
        document.index.insert("*".into(), settings);
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let index = Arc::new(ChainIndex::new());
        engine
            .affinity
            .set_indexes(Arc::new(Host(Arc::clone(&index))));
        Self { engine, index }
    }

    fn list(&self, holds: &[Holds]) -> PublishedList {
        let workers: Vec<Arc<dyn Worker>> = holds.iter().map(|held| self.worker(held)).collect();
        PublishedList::new(workers.into())
    }

    fn worker(&self, Holds(name, blocks, labels): &Holds) -> Arc<dyn Worker> {
        let url = format!("grpc://{name}:9000");
        let mut built = <BasicWorkerBuilder>::new(&url)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .label("peer_prefix_endpoints", format!(r#"["{name}:7100"]"#))
            .label("peer_prefix_identity", "aa");
        for (key, value) in *labels {
            built = built.label(*key, *value);
        }
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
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
        let number = self.index.intern_worker(&url).expect("a number");
        self.index
            .apply_stored(number, &blocks, None, &mut ChainBlockMap::new())
            .expect("the blocks are stored");
        Arc::new(worker)
    }

    fn place(&self, lists: WorkerLists<'_>) -> (String, Option<(String, u32)>) {
        let tokens = prompt();
        let mut request = PlaceRequest::of(MODEL, lists);
        request.prompt.tokens = Some(&tokens);
        let placement = self.engine.place(&request).expect("a placement");
        let peer = placement.peer.as_deref();
        (
            placement.worker.url().to_owned(),
            peer.map(|peer| (peer.endpoint.to_string(), peer.tokens)),
        )
    }

    fn peer_of(&self, holds: &[Holds]) -> Option<(String, u32)> {
        let list = self.list(holds);
        self.place(WorkerLists::Single(list.lent())).1
    }
}

fn named(endpoint: &str, blocks: u32) -> (String, u32) {
    (endpoint.to_owned(), blocks * BLOCK)
}

#[test]
fn a_placed_worker_reads_from_the_deepest_holder_of_its_own_identity() {
    let holds = [
        Holds("reader", 2, &[]),
        Holds("shallow", 40, &[]),
        Holds("deep", 60, &[]),
        Holds("other-model", 64, &[("peer_prefix_identity", "bb")]),
        Holds("no-peer", 64, &[("peer_prefix_endpoints", "[]")]),
    ];
    let bed = single(Some(short_reads()));
    let list = bed.list(&holds);
    let placed = bed.place(WorkerLists::Single(list.lent()));
    assert_eq!(
        placed,
        ("grpc://reader:9000".into(), Some(named("deep:7100", 58)))
    );

    let off = single(None);
    let list = off.list(&holds);
    let placed = off.place(WorkerLists::Single(list.lent()));
    assert_eq!(placed, ("grpc://reader:9000".into(), None));
}

#[test]
fn a_read_below_the_least_tokens_is_not_named() {
    let least = |blocks| Holds("holder", blocks, &[]);
    for (own, held, peer) in [
        (0, 0, None),
        (0, 15, None),
        (0, 16, Some(named("holder:7100", 16))),
        (10, 25, None),
        (10, 26, Some(named("holder:7100", 16))),
        (30, 30, None),
        (64, 20, None),
    ] {
        let bed = single(Some(short_reads()));
        let found = bed.peer_of(&[Holds("reader", own, &[]), least(held)]);
        assert_eq!(found, peer, "{own} blocks of its own beside {held}");
    }
    let bed = single(Some(PeerReadSpec {
        min_tokens: BLOCK,
        ..PeerReadSpec::default()
    }));
    let found = bed.peer_of(&[Holds("reader", 10, &[]), least(11)]);
    assert_eq!(found, Some(named("holder:7100", 1)));
}

#[test]
fn a_domain_label_keeps_a_read_among_workers_of_one_value() {
    let reads = || {
        Some(PeerReadSpec {
            min_tokens: 256,
            domain_label: Some("rack".to_owned()),
        })
    };
    let near = Holds("near", 30, &[("rack", "one")]);
    let far = Holds("far", 60, &[("rack", "two")]);
    let unlabelled = Holds("unlabelled", 60, &[]);
    let found = single(reads()).peer_of(&[Holds("reader", 0, &[("rack", "one")]), near, far]);
    assert_eq!(found, Some(named("near:7100", 30)));
    let far = Holds("far", 60, &[("rack", "two")]);
    let found = single(reads()).peer_of(&[Holds("reader", 0, &[]), unlabelled, far]);
    assert_eq!(found, None);
}

#[test]
fn a_draining_holder_is_read_and_one_that_is_down_is_passed_over() {
    let bed = single(Some(short_reads()));
    let holds = [
        Holds("reader", 0, &[]),
        Holds("shallow", 40, &[]),
        Holds("deep", 60, &[]),
    ];
    let list = bed.list(&holds);
    let read_when = |status| {
        list.workers()[2].set_status(status);
        bed.place(WorkerLists::Single(list.lent())).1
    };
    assert_eq!(
        read_when(WorkerStatus::Draining),
        Some(named("deep:7100", 60))
    );
    for down in [WorkerStatus::NotReady, WorkerStatus::Failed] {
        assert_eq!(read_when(down), Some(named("shallow:7100", 40)));
    }
}

#[test]
fn holders_of_one_depth_share_the_reads() {
    let bed = single(Some(short_reads()));
    let holds = [
        Holds("reader", 0, &[]),
        Holds("a", 40, &[]),
        Holds("b", 40, &[]),
        Holds("c", 40, &[]),
    ];
    let list = bed.list(&holds);
    let mut read: Vec<String> = (0..200)
        .filter_map(|_| Some(bed.place(WorkerLists::Single(list.lent())).1?.0))
        .collect();
    assert_eq!(read.len(), 200);
    read.sort_unstable();
    read.dedup();
    assert_eq!(read, ["a:7100", "b:7100", "c:7100"]);
}

#[test]
fn a_prefill_reads_from_a_decode_worker() {
    let document = PolicySpec::pair_presets("passthrough", "least_load").expect("presets");
    let bed = Bed::of(document, Some(short_reads()));
    let prefills = bed.list(&[Holds("prefill", 8, &[]), Holds("beside", 20, &[])]);
    let decodes = bed.list(&[Holds("decode", 0, &[]), Holds("history", 60, &[])]);
    let every = [0, 1];
    let classes = PartnerClasses::number(2, [&every[..]; 2]);
    let lists = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Open);
    let placed = bed.place(WorkerLists::Pair(lists));
    assert_eq!(
        placed,
        (
            "grpc://prefill:9000".into(),
            Some(named("history:7100", 52))
        )
    );
}

#[test]
fn every_role_that_holds_a_cache_sends_its_events_where_requests_name_peers() {
    for (peer_reads, phases) in [
        (None, [false; 4]),
        (Some(short_reads()), [true, true, true, false]),
    ] {
        let document = PolicySpec::pair_presets("least_load", "least_load").expect("presets");
        let bed = Bed::of(document, peer_reads);
        let document = bed.engine.in_force();
        let asked = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];
        assert_eq!(
            asked.map(|p| document.spec.reads_events_of(MODEL, p)),
            phases
        );
    }
}
