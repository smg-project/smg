use std::{collections::HashMap, sync::Arc};

use kv_index::{
    compute_request_content_hashes, request_prefix_hashes, ChainBlockMap, ChainIndex, GroupViews,
    StoredBlock,
};
use openai_protocol::model_card::ModelCard;
use smg_grand_central::{
    document::{AppliedSpec, IndexSpec, PeerReadSpec, PolicySpec},
    engine::{
        overlap::deepest_within_groups, CacheIndex, CacheIndexes, HashSeeds, InProcess, PeerGroups,
        PeerSource,
    },
    stages::StageRegistry,
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    test_support::no_health_check,
    worker::WorkerStatus,
};

use super::{allocations_during, bytes_asked};

const MODEL: &str = "model-a";
const BLOCK: u32 = 64;

struct Index {
    chain: ChainIndex,
    groups: GroupViews,
    peers: PeerGroups,
    first_number: u32,
}

impl CacheIndex for Index {
    fn worker_number(&self, address: &str) -> Option<u32> {
        Some(self.first_number + self.chain.worker_id(address)?)
    }

    fn peers(&self) -> Option<&PeerGroups> {
        Some(&self.peers)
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
        let words = within
            .get(self.first_number as usize / 64..)
            .unwrap_or_default();
        deepest_within_groups(
            &self.chain,
            &self.groups,
            hashes,
            size,
            words,
            cap,
            below,
            kept,
        );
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

fn prompt(blocks: u32) -> Vec<u32> {
    (1_000..1_000 + blocks * BLOCK).collect()
}

fn built_labelled(name: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let mut builder = <BasicWorkerBuilder>::new(format!("grpc://{name}:9000"))
        .models(vec![ModelCard::new(MODEL)])
        .health_config(no_health_check())
        .label("peer_prefix_endpoints", format!(r#"["{name}:7100"]"#))
        .label("peer_prefix_identity", "aa");
    for &(key, value) in labels {
        builder = builder.label(key, value);
    }
    let worker = builder.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

struct Held<'a>(&'a str, u32, &'a [(&'a str, &'a str)]);

fn bed_labelled(
    first_number: u32,
    prompt_blocks: u32,
    holds: &[Held<'_>],
) -> (InProcess, HashMap<String, Arc<dyn Worker>>, Vec<u32>) {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    let mut settings = IndexSpec::default();
    settings.peer_reads = Some(PeerReadSpec::default());
    document.index.insert("*".into(), settings);
    let catalog = StageRegistry::builtin().naming_peers();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates");
    let index = Arc::new(Index {
        chain: ChainIndex::default(),
        groups: GroupViews::default(),
        peers: PeerGroups::default(),
        first_number,
    });
    let tokens = prompt(prompt_blocks);
    let mut workers = HashMap::new();
    for &Held(name, blocks, labels) in holds {
        let worker = built_labelled(name, labels);
        let held = &tokens[..(blocks * BLOCK) as usize];
        let contents = compute_request_content_hashes(held, BLOCK as usize);
        let sequences = request_prefix_hashes(&contents);
        let stored: Vec<StoredBlock> = sequences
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
            .apply_stored(number, &stored, None, &mut ChainBlockMap::new())
            .expect("blocks stored");
        index.peers.join(
            &*worker,
            || Some(first_number + number),
            || spec.peer_groups(&*worker),
        );
        workers.insert(worker.url().to_owned(), worker);
    }
    let engine = InProcess::new(spec);
    engine.affinity().set_indexes(Arc::new(Lends(index)));
    (engine, workers, tokens)
}

fn bed(
    first_number: u32,
    prompt_blocks: u32,
    holds: &[(&str, u32)],
) -> (InProcess, HashMap<String, Arc<dyn Worker>>, Vec<u32>) {
    let labelled: Vec<Held<'_>> = holds
        .iter()
        .map(|&(name, blocks)| Held(name, blocks, &[]))
        .collect();
    bed_labelled(first_number, prompt_blocks, &labelled)
}

fn measure<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    let bytes_before = bytes_asked();
    let (out, allocs) = allocations_during(work);
    (out, allocs, bytes_asked().wrapping_sub(bytes_before))
}

#[test]
fn peer_source_allocates_nothing_for_steady_state_lookups_across_words() {
    for first_number in [0_u32, 64, 960] {
        let (engine, workers, tokens) = bed(first_number, 64, &[("reader", 8), ("holder", 40)]);
        let reader = workers["grpc://reader:9000"].as_ref();
        let at = |address: &str| workers.get(address).cloned();
        let want = Some(PeerSource::new("holder:7100".into(), 32 * BLOCK));
        assert_eq!(
            engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at),
            want
        );
        let (got, allocs, bytes) =
            measure(|| engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at));
        assert_eq!(got, want);
        assert_eq!(
            (allocs, bytes),
            (0, 0),
            "first_number={first_number}: steady-state 0-retry peer_source allocated {allocs} calls ({bytes} B)"
        );
    }
}

#[test]
fn peer_source_allocates_nothing_across_retries() {
    let (engine, workers, tokens) = bed(
        64,
        64,
        &[
            ("reader", 4),
            ("dead-1", 60),
            ("dead-2", 52),
            ("dead-3", 44),
            ("live", 36),
        ],
    );
    let reader = workers["grpc://reader:9000"].as_ref();
    let at = |address: &str| {
        if address.contains("dead-") {
            None
        } else {
            workers.get(address).cloned()
        }
    };
    let want = Some(PeerSource::new("live:7100".into(), 32 * BLOCK));
    assert_eq!(
        engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at),
        want
    );
    let (got, allocs, bytes) =
        measure(|| engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at));
    assert_eq!(got, want);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "3-retry peer_source allocated {allocs} calls ({bytes} B)"
    );
}

#[test]
fn peer_source_allocates_one_vec_for_long_prompts_past_stack_hashes() {
    let (engine, workers, tokens) = bed(0, 100, &[("reader", 10), ("holder", 80)]);
    let reader = workers["grpc://reader:9000"].as_ref();
    let at = |address: &str| workers.get(address).cloned();
    let want = Some(PeerSource::new("holder:7100".into(), 70 * BLOCK));
    assert_eq!(
        engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at),
        want
    );
    let (got, allocs, bytes) =
        measure(|| engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at));
    assert_eq!(got, want);
    assert_eq!(
        (allocs, bytes),
        (1, 100 * 8),
        "100-block prompt should allocate only one Vec<u64> of 800 B, got {allocs} ({bytes} B)"
    );
}

#[test]
fn peer_source_falls_back_to_two_bitset_allocs_past_stack_words() {
    let (engine, workers, tokens) = bed(1_024, 64, &[("reader", 8), ("holder", 40)]);
    let reader = workers["grpc://reader:9000"].as_ref();
    let at = |address: &str| workers.get(address).cloned();
    let want = Some(PeerSource::new("holder:7100".into(), 32 * BLOCK));
    assert_eq!(
        engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at),
        want
    );
    let (got, allocs, bytes) =
        measure(|| engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at));
    assert_eq!(got, want);
    assert_eq!(
        (allocs, bytes),
        (2, 17 * 8 * 2),
        "word-16 fallback should allocate only peers + alone (2 allocs, 272 B), got {allocs} ({bytes} B)"
    );
}

#[test]
fn peer_source_allocates_nothing_when_grouped_by_pairing_protocol() {
    let (engine, workers, tokens) = bed_labelled(
        64,
        64,
        &[
            Held("reader", 8, &[("pairing_protocol", "machine-a")]),
            Held("same-node", 40, &[("pairing_protocol", "machine-a")]),
            Held("other-node", 60, &[("pairing_protocol", "machine-b")]),
        ],
    );
    let reader = workers["grpc://reader:9000"].as_ref();
    let at = |address: &str| workers.get(address).cloned();
    let want = Some(PeerSource::new("same-node:7100".into(), 32 * BLOCK));
    assert_eq!(
        engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at),
        want
    );
    let (got, allocs, bytes) =
        measure(|| engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at));
    assert_eq!(got, want);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "pairing_protocol steady-state peer_source allocated {allocs} calls ({bytes} B)"
    );
}
