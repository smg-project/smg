use std::sync::Arc;

use kv_index::{compute_content_hash, SequenceHash, StoredBlock};
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    load::state::TestFeed,
};

use super::{normalize_model_key, LoadBalancingPolicy, PolicyRegistry, SelectWorkerInfo};
use crate::{
    policies::kv_index::{
        event_monitor::KvEventMonitor,
        index_backend::{KvIndex, WorkerBlocks},
    },
    routers::common::snapshot::test_support::worker_of,
};

pub(crate) fn make_worker(url: &str) -> Arc<dyn Worker> {
    worker_of(url, WorkerType::Regular)
}

pub(crate) fn make_workers(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
    urls.iter().map(|url| make_worker(url)).collect()
}

pub(crate) fn headers_with_routing_key(key: &str) -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-smg-routing-key", key.parse().unwrap());
    headers
}

pub(crate) fn with_headers(headers: &http::HeaderMap) -> SelectWorkerInfo<'_> {
    SelectWorkerInfo {
        headers: Some(headers),
        ..Default::default()
    }
}

pub(crate) fn fed_pair<P: LoadBalancingPolicy>(policy: P) -> (P, TestFeed, Vec<Arc<dyn Worker>>) {
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers = make_workers(&["http://a:8000", "http://b:8000"]);
    (policy, feed, workers)
}

/// The holder has a request in flight, so a placement by load alone never lands on it: only the
/// prompt's affinity does.
pub(crate) fn hold_prompt(policies: &PolicyRegistry, holder: &dyn Worker) -> Vec<u32> {
    holder.increment_load();
    let tokens: Vec<u32> = (1..=16).collect();
    let indexer = Arc::new(KvIndex::chain());
    let id = indexer.intern_worker(holder.url()).expect("interned");
    let blocks: Vec<StoredBlock> = tokens
        .chunks(4)
        .enumerate()
        .map(|(i, chunk)| StoredBlock {
            seq_hash: SequenceHash(i as u64 + 1),
            content_hash: compute_content_hash(chunk),
        })
        .collect();
    indexer
        .apply_stored(id, &blocks, None, &mut WorkerBlocks::default())
        .expect("applied");
    let key = normalize_model_key(holder.model_id()).to_string();
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert(key.clone(), indexer);
    monitor.set_block_size(&key, 4);
    policies.set_kv_event_monitor(Some(monitor));
    tokens
}
