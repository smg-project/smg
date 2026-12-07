//! A custom sub-millisecond external KV prefix cache client (Mooncake Store,
//! LMCache, or P2P KV pool style) plugged into [`InProcess`].
//!
//! The client keeps a lock-light in-memory index (`RwLock<FxHashSet<u64>>` plus
//! an `AtomicUsize` fast-path count) synced out-of-band, so routing decisions
//! pay zero network I/O on the hot path. When the external store silently
//! evicts a prefix, reporting the backend's `cached_tokens` through
//! [`RequestEnd::note_cached_tokens`] self-heals the local mirror with zero
//! extra RPCs.

use std::{
    error::Error,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use parking_lot::RwLock;
use rustc_hash::FxHashSet;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        chain_block_hash, ExternalPrefixCache, HashSeeds, InProcess, Members, PlaceRequest, Prompt,
        PromptHashes, PublishedList, WorkerData, WorkerLists,
    },
    stages::StageRegistry,
    tracking::{Placed, RequestEnd},
};
use smg_worker::{
    identity::basic::Worker,
    registry::{Generation, WorkerRegistry},
    worker::WorkerType,
};

use crate::{worker, MODEL};

/// Minimal [`Generation`] wrapper for a standalone registry without custom
/// per-generation indices.
#[derive(Debug)]
struct PlainGen(Arc<[Arc<dyn Worker>]>);

impl Generation for PlainGen {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.0
    }
}

/// An in-memory prefix mirror representing an out-of-band synced client for an
/// external KV store (for example, Mooncake Store or LMCache).
///
/// Each stored entry is a position-sensitive cumulative prefix hash produced by
/// [`chain_block_hash`].
struct LocalExternalKvMirror {
    block_size: u32,
    prefixes: RwLock<FxHashSet<u64>>,
    len: AtomicUsize,
}

impl LocalExternalKvMirror {
    fn new(block_size: u32) -> Self {
        Self {
            block_size,
            prefixes: RwLock::new(FxHashSet::default()),
            len: AtomicUsize::new(0),
        }
    }

    /// Out-of-band ingestion (for example, from a store metadata watcher):
    /// hashes `tokens` into per-block content hashes and inserts every
    /// cumulative prefix key into the local mirror.
    fn insert_tokens(&self, tokens: &[u32]) {
        let block_hashes =
            PromptHashes::hash_token_blocks(tokens, self.block_size, HashSeeds::PLAIN.event);
        let mut guard = self.prefixes.write();
        let mut prefix = None;
        for &hash in &block_hashes {
            let next = chain_block_hash(prefix, hash);
            guard.insert(next);
            prefix = Some(next);
        }
        self.len.store(guard.len(), Ordering::Release);
    }

    fn entry_count(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }
}

impl ExternalPrefixCache for LocalExternalKvMirror {
    fn holds_a_block(&self) -> bool {
        self.len.load(Ordering::Acquire) > 0
    }

    fn prefix_blocks(&self, block_hashes: &[u64], _block_size: u32) -> u32 {
        let guard = self.prefixes.read();
        let mut prefix = None;
        let mut matched = 0u32;
        for &hash in block_hashes {
            let next = chain_block_hash(prefix, hash);
            if !guard.contains(&next) {
                break;
            }
            prefix = Some(next);
            matched = matched.saturating_add(1);
        }
        matched
    }

    fn invalidate_from(&self, block_hashes: &[u64], from_block: usize) {
        let mut guard = self.prefixes.write();
        let mut prefix = None;
        for (idx, &hash) in block_hashes.iter().enumerate() {
            let next = chain_block_hash(prefix, hash);
            if idx >= from_block {
                guard.remove(&next);
            }
            prefix = Some(next);
        }
        self.len.store(guard.len(), Ordering::Release);
    }
}

/// Runs Scenario 9: demonstrates routing by `match.uncached_tokens` backed by
/// a custom `ExternalPrefixCache`, followed by passive zero-RPC invalidation
/// when the backend reports `cached_tokens = 0`.
pub(crate) async fn by_external_kv() -> Result<(), Box<dyn Error>> {
    const BLOCK_SIZE: u32 = 16;
    let yaml = format!(
        r#"
apiVersion: smg.policy/v1
generation: 1
profiles:
  warm:
    filter: [healthy]
    pick: passthrough
  cold:
    filter: [healthy]
    pick: random
bindings:
  - match: {{ model: "{MODEL}", uncached_tokens: {{ max: 32 }} }}
    plan: single
    profile: warm
  - match: {{ model: "{MODEL}" }}
    plan: single
    profile: cold
"#
    );
    let document: PolicySpec = serde_yaml::from_str(&yaml)?;
    let stages = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &stages, &[])?;

    let mirror = Arc::new(LocalExternalKvMirror::new(BLOCK_SIZE));
    let registry: Arc<WorkerRegistry<PlainGen>> = Arc::new(WorkerRegistry::new());
    let members: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
    let data = WorkerData::of(members, None, None)
        .with_external_cache(Arc::clone(&mirror) as Arc<dyn ExternalPrefixCache>);
    let (engine, task) = InProcess::start(spec, data);
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the example"
    )]
    let _task = tokio::spawn(task);

    let workers: Vec<Arc<dyn Worker>> = ["http://worker-a:8000", "http://worker-b:8000"]
        .into_iter()
        .map(|address| {
            let single = worker(address, WorkerType::Regular);
            assert!(
                registry.register(Arc::clone(&single)).is_some(),
                "free address joins"
            );
            single
        })
        .collect();
    tokio::task::yield_now().await;

    // 64 tokens = 4 blocks of 16 tokens.
    let prompt_tokens: Vec<u32> = (1..=64).collect();
    // Out-of-band sync populates all 4 blocks in the external mirror.
    mirror.insert_tokens(&prompt_tokens);

    let published = PublishedList::new(workers.into());
    let mut prompt = Prompt::NONE;
    prompt.tokens = Some(&prompt_tokens);
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(published.lent()));
    request.prompt = prompt;

    // 1. Warm external hit: all 4 blocks match -> 0 estimated uncached tokens
    //    (<= 32), so the `warm` binding matches.
    let placement = engine
        .place(&request)
        .map_err(|u| format!("placement failed: {u:?}"))?;
    let warm_profile = placement.profile;
    assert_eq!(warm_profile, "warm");

    let placed = {
        let worker = Arc::clone(&placement.worker);
        let routing_key = placement.routing_key.map(str::to_owned);
        let (side, _) = placement.kept().sides();
        Placed::by_engine(worker, Some(Box::new(side)), routing_key.as_deref())
    };
    let guard = placed.guard(None);
    assert!(
        RequestEnd::reads_cached_of(&guard),
        "external hit marks load guard for cached_tokens feedback"
    );
    let end = RequestEnd::of(&guard);
    assert!(end.reads_cached_tokens());

    // Simulate silent external eviction: backend actually computed the whole
    // prompt from scratch and reported `cached_tokens = 0`.
    end.note_cached_tokens(0);
    end.report(200, || true);
    drop(end);
    drop(guard);
    assert_eq!(
        mirror.entry_count(),
        0,
        "passive invalidation cleared all stale blocks"
    );

    // 2. Next request sees an empty mirror (`holds_a_block() == false`) ->
    //    64 estimated uncached tokens (> 32), falling back to `cold`.
    let placement = engine
        .place(&request)
        .map_err(|u| format!("placement failed: {u:?}"))?;
    let cold_profile = placement.profile;
    assert_eq!(cold_profile, "cold");
    let placed = if placement.owes_events() {
        let worker = Arc::clone(&placement.worker);
        let routing_key = placement.routing_key.map(str::to_owned);
        let (side, _) = placement.kept().sides();
        Placed::by_engine(worker, Some(Box::new(side)), routing_key.as_deref())
    } else {
        Placed::from(placement.worker)
    };
    let guard = placed.guard(None);
    assert!(
        !RequestEnd::reads_cached_of(&guard),
        "cold placement requires no cached_tokens feedback"
    );
    let end = RequestEnd::of(&guard);
    end.report(200, || true);
    drop(end);
    drop(guard);

    println!("external KV prefix cache (custom in-memory mirror):");
    println!("  warm external mirror -> routed via profile '{warm_profile}'");
    println!(
        "  backend reported cached_tokens=0 -> mirror self-healed to {} entries",
        mirror.entry_count()
    );
    println!("  next request -> routed via profile '{cold_profile}'");
    Ok(())
}
