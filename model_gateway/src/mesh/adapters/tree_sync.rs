use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use dashmap::{mapref::entry::Entry, DashMap};
use kv_index::TenantId;
use parking_lot::RwLock;
use rand::seq::IndexedRandom;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use smg_mesh::{DrainHandle, StreamNamespace, MAX_STREAM_CHUNK_BYTES};
use smg_worker::identity::endpoint::Endpoint;
use tracing::{debug, error, trace, warn};
use uuid::Uuid;

use crate::policies::{normalize_model_key, TreeHandle, TreeKind};

const PREFIX: &str = "td:";
pub(crate) const REPAIR_REQUEST_PREFIX: &str = "tree:req:";
pub(crate) const REPAIR_PAGE_PREFIX: &str = "tree:page:";
pub(crate) const TENANT_DELTA_PREFIX: &str = PREFIX;

const TREE_REPAIR_RETRY_TIMEOUT: Duration = Duration::from_secs(5);

const TREE_REPAIR_RETRY_SCAN_INTERVAL: Duration = Duration::from_secs(1);

const TREE_REPAIR_MAX_RETRIES: u32 = 3;

// Bound work and retained worker names per model and tree kind.
const MAX_PENDING_DELTAS: usize = 64;
const MAX_PENDING_WORKER_BYTES: usize = 16 * 1024;

/// Soft cap, in bincode bytes, on one [`TreeRepairPage`] this node sends.
pub const TREE_REPAIR_PAGE_BYTE_CAP: usize = 2 * 1024 * 1024;

/// Header reserve outside the entry budget; a model ID hundreds of characters long could exceed it.
const TREE_REPAIR_PAGE_HEADER_OVERHEAD: usize = 256;

/// Repair pages must fit one chunk. Larger pages trip a debug assertion and split in release.
/// `MAX_STREAM_CHUNK_BYTES` already allows for gossip envelope overhead.
const TREE_REPAIR_PAGE_HARD_CEILING: usize = MAX_STREAM_CHUNK_BYTES;

const REPAIR_ENTRY_HARD_CEILING: usize =
    TREE_REPAIR_PAGE_HARD_CEILING - TREE_REPAIR_PAGE_HEADER_OVERHEAD;

/// Lists the peers a tree repair can target.
pub trait PeerList: Send + Sync + std::fmt::Debug {
    /// Currently ALIVE peers in any order, excluding the local node.
    fn alive_peers(&self) -> Vec<String>;
}

/// `node_hash` identifies a path by its eight-byte BLAKE3 hash within a model and tree kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeDelta {
    pub tree_kind: TreeKind,
    pub node_hash: u64,
    pub worker_url: String,
    /// Reserved for intra-batch ordering. Keep this slot for wire compatibility.
    /// Producers may send zero while receivers only log the epoch.
    pub epoch: u64,
}

/// Why a tree repair was requested, for diagnostics only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RepairReason {
    /// A hash from an inbound delta that the local tree could not resolve.
    UnknownHash(u64),
}

/// A request, sent under `tree:req:{session_id}`, for one peer's tree entries of a model; that
/// peer replies to `requester_peer_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeRepairRequest {
    pub session_id: Uuid,
    pub requester_peer_id: String,
    pub target_peer_id: String,
    pub model_id: String,
    pub tree_kind: TreeKind,
    /// Best-effort count of entries to skip (bincode `u64`). `None` starts at the beginning.
    pub cursor: Option<Vec<u8>>,
    pub reason: RepairReason,
}

// Legacy decoders accept trailing bytes and answer a filtered request with a full tree.
const PATHS_V1: &[u8] = b"TRH1";

fn encode_repair_request(request: &TreeRepairRequest, hashes: &[u64]) -> Option<Bytes> {
    let mut bytes = bincode::serialize(request)
        .inspect_err(|err| warn!(%err, "failed to serialize tree repair request"))
        .ok()?;
    if !hashes.is_empty() {
        bytes.extend_from_slice(PATHS_V1);
        for hash in hashes {
            bytes.extend_from_slice(&hash.to_le_bytes());
        }
    }
    Some(Bytes::from(bytes))
}

fn decode_repair_request(fragments: &[Bytes]) -> Option<(TreeRepairRequest, Vec<u64>)> {
    let assembled;
    let buf: &[u8] = match fragments {
        [one] => one,
        _ => {
            assembled = fragments.concat();
            &assembled
        }
    };
    // Slice decoding rejects length claims beyond the packet before allocating.
    let request: TreeRepairRequest = bincode::deserialize(buf)
        .inspect_err(|err| warn!(%err, "failed to decode TreeRepairRequest"))
        .ok()?;
    let prefix = bincode::serialized_size(&request).ok()? as usize;
    let rest = buf.get(prefix..)?;
    if rest.is_empty() {
        return Some((request, Vec::new()));
    }
    let Some(list) = rest.strip_prefix(PATHS_V1) else {
        warn!("unknown repair request extension");
        return None;
    };
    let (words, tail) = list.as_chunks::<8>();
    if !tail.is_empty()
        || words.is_empty()
        || words.len() > MAX_PENDING_DELTAS
        || request.cursor.is_some()
    {
        warn!("invalid targeted tree repair request");
        return None;
    }
    let hashes: Vec<_> = words.iter().copied().map(u64::from_le_bytes).collect();
    if hashes.windows(2).any(|pair| pair[0] >= pair[1]) {
        warn!("targeted repair hashes must be sorted and unique");
        return None;
    }
    Some((request, hashes))
}

/// One tree entry of a repair page with its tenants; the variant matches the requested
/// [`TreeKind`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RepairEntry {
    String {
        path: String,
        tenants: Vec<(TenantId, u64)>,
    },
    Token {
        tokens: Vec<u32>,
        tenants: Vec<(TenantId, u64)>,
    },
}

/// One page of a tree repair's answer, sent under `tree:page:{session_id}:{page_index}`;
/// `next_cursor` is set exactly on the pages that are not last.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeRepairPage {
    pub session_id: Uuid,
    pub model_id: String,
    pub tree_kind: TreeKind,
    pub page_index: u32,
    pub entries: Vec<RepairEntry>,
    pub next_cursor: Option<Vec<u8>>,
    pub is_last: bool,
}

struct PagingIter {
    stream: Box<dyn Iterator<Item = RepairEntry> + Send>,
    deferred: Option<RepairEntry>,
    session_id: Uuid,
    model_id: String,
    tree_kind: TreeKind,
    entry_budget: usize,
    /// The next cursor counts the initial skip and dropped entries as well as packed ones.
    cumulative_consumed: u64,
    page_index: u32,
    finished: bool,
}

impl PagingIter {
    fn new(
        mut stream: Box<dyn Iterator<Item = RepairEntry> + Send>,
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        byte_cap: usize,
        start_skip: u64,
        holds_key: &impl Fn() -> bool,
    ) -> Self {
        let entry_budget = byte_cap.saturating_sub(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
        let mut replaced = false;
        let mut skipped_bytes = 0;
        for _ in 0..start_skip {
            let Some(entry) = stream.next() else {
                break;
            };
            skipped_bytes += repair_entry_size(&entry);
            if skipped_bytes >= entry_budget {
                if !holds_key() {
                    replaced = true;
                    break;
                }
                skipped_bytes = 0;
            }
        }
        Self {
            stream,
            deferred: None,
            session_id,
            model_id,
            tree_kind,
            entry_budget,
            cumulative_consumed: start_skip,
            page_index: 0,
            finished: replaced,
        }
    }
}

impl PagingIter {
    /// Return an entry to defer it to the next page. An entry above the soft budget
    /// gets a page to itself unless it exceeds `REPAIR_ENTRY_HARD_CEILING` and is dropped.
    fn try_pack_entry(
        &mut self,
        entries: &mut Vec<RepairEntry>,
        size: &mut usize,
        entry: RepairEntry,
    ) -> Option<RepairEntry> {
        let entry_size = repair_entry_size(&entry);

        if entry_size > REPAIR_ENTRY_HARD_CEILING {
            error!(
                entry_size,
                ceiling = REPAIR_ENTRY_HARD_CEILING,
                model_id = %self.model_id,
                kind = ?self.tree_kind,
                "RepairEntry exceeds wire-level ceiling; dropping. \
                 Receiver will not learn this prefix via repair until \
                 direct traffic populates it. See d-2c follow-up for \
                 entry fragmentation."
            );
            self.cumulative_consumed += 1;
            return None;
        }

        if !entries.is_empty() && *size + entry_size > self.entry_budget {
            return Some(entry);
        }

        if entries.is_empty() && entry_size > self.entry_budget {
            warn!(
                entry_size,
                budget = self.entry_budget,
                ceiling = REPAIR_ENTRY_HARD_CEILING,
                model_id = %self.model_id,
                kind = ?self.tree_kind,
                "tree-repair spec debt: RepairEntry exceeds soft page \
                 cap; emitting as sole-entry oversized page (still \
                 under the wire ceiling). See d-2c follow-up for \
                 entry fragmentation."
            );
        }

        entries.push(entry);
        *size += entry_size;
        self.cumulative_consumed += 1;
        None
    }
}

impl Iterator for PagingIter {
    type Item = TreeRepairPage;

    fn next(&mut self) -> Option<TreeRepairPage> {
        if self.finished {
            return None;
        }

        let mut entries: Vec<RepairEntry> = Vec::new();
        let mut size: usize = 0;
        let mut hit_budget = false;

        // Release the stream borrow before `try_pack_entry` borrows all of `self`.
        loop {
            let entry = if let Some(entry) = self.deferred.take() {
                entry
            } else if let Some(entry) = self.stream.next() {
                entry
            } else {
                break;
            };
            if let Some(deferred) = self.try_pack_entry(&mut entries, &mut size, entry) {
                self.deferred = Some(deferred);
                hit_budget = true;
                break;
            }
        }

        let is_last = !hit_budget;
        let next_cursor = if is_last {
            None
        } else {
            Some(bincode::serialize(&self.cumulative_consumed).unwrap_or_default())
        };

        let page = TreeRepairPage {
            session_id: self.session_id,
            model_id: self.model_id.clone(),
            tree_kind: self.tree_kind,
            page_index: self.page_index,
            entries,
            next_cursor,
            is_last,
        };

        self.page_index += 1;
        if is_last {
            self.finished = true;
        }
        Some(page)
    }
}

fn repair_entry_size(entry: &RepairEntry) -> usize {
    bincode::serialized_size(entry).unwrap_or(REPAIR_ENTRY_HARD_CEILING as u64) as usize
}

fn decode_cursor(cursor: Option<&[u8]>) -> u64 {
    cursor
        .and_then(|bytes| bincode::deserialize::<u64>(bytes).ok())
        .unwrap_or(0)
}

struct WorkerClaim {
    model: String,
    worker: TenantId,
    // An invalidation waits for any replay already writing this generation to the tree.
    current: RwLock<bool>,
}

impl WorkerClaim {
    fn new(model: &str, worker: &str) -> Arc<Self> {
        Arc::new(Self {
            model: normalize_model_key(model).into(),
            worker: worker.into(),
            current: RwLock::new(true),
        })
    }

    fn replay(&self, tree: &dyn TreeHandle, key: &(String, TreeKind), hash: u64) -> Option<bool> {
        let current = self.current.read();
        current.then(|| tree.replay_remote_insert(&key.0, key.1, hash, &self.worker))
    }
}

struct RepairProgress {
    session_id: Uuid,
    target_peer_id: String,
    started_at: Instant,
    last_activity_at: Instant,
    retry_count: u32,
    applied: BTreeMap<u32, Option<Vec<u8>>>,
    /// Every page through this index must be applied, even if the last page arrives first.
    terminal_page_index: Option<u32>,
    /// A page can name the right path and the wrong worker.
    pending: Vec<(u64, Arc<WorkerClaim>)>,
    skipped: usize,
    /// A repeated miss invalidates the slot even while replay runs without the lock.
    dirty: [bool; MAX_PENDING_DELTAS],
    /// A snapshot cannot cover deltas announced after the request.
    requested: Vec<u64>,
    /// The first entry tracks the full traversal. Later entries record exact lookups.
    tried: Vec<(String, Vec<u64>)>,
}

impl RepairProgress {
    fn new(session_id: Uuid, target_peer_id: String, now: Instant) -> Self {
        Self {
            session_id,
            target_peer_id,
            started_at: now,
            last_activity_at: now,
            retry_count: 0,
            applied: BTreeMap::new(),
            terminal_page_index: None,
            pending: Vec::new(),
            skipped: 0,
            dirty: [false; MAX_PENDING_DELTAS],
            requested: Vec::new(),
            tried: Vec::new(),
        }
    }

    fn remember(&mut self, hash: u64, claim: Arc<WorkerClaim>) {
        if !*claim.current.read() {
            return;
        }
        let mut bytes = claim.worker.len();
        for (i, (pending, old)) in self.pending.iter_mut().enumerate() {
            if *pending == hash && old.worker == claim.worker {
                *old = claim;
                self.dirty[i] = true;
                return;
            }
            bytes = bytes.saturating_add(old.worker.len());
        }
        if self.pending.len() >= MAX_PENDING_DELTAS || bytes > MAX_PENDING_WORKER_BYTES {
            self.skipped = self.skipped.saturating_add(1);
            return;
        }
        self.dirty[self.pending.len()] = true;
        self.pending.push((hash, claim));
    }

    fn tried(&self, peer: &str, hash: u64) -> bool {
        self.tried
            .iter()
            .any(|(name, sent)| name == peer && sent.binary_search(&hash).is_ok())
    }

    fn pending_hashes(&self, installed: &[(u64, Arc<WorkerClaim>)]) -> Vec<u64> {
        let mut hashes = Vec::new();
        for (hash, claim) in &self.pending {
            if !installed
                .iter()
                .any(|(h, done)| h == hash && Arc::ptr_eq(done, claim))
            {
                hashes.push(*hash);
            }
        }
        hashes.sort_unstable();
        hashes.dedup();
        hashes
    }

    fn is_stale(&self, now: Instant, timeout: Duration) -> bool {
        // After the last gap closes only the replay may replace this session.
        now.duration_since(self.last_activity_at) >= timeout && !self.is_contiguously_complete()
    }

    fn contiguous_cursor(&self) -> Option<Vec<u8>> {
        let mut cursor: Option<Vec<u8>> = None;
        for (expected, (&idx, c)) in (0u32..).zip(&self.applied) {
            if idx != expected {
                break;
            }
            cursor.clone_from(c);
        }
        cursor
    }

    fn is_contiguously_complete(&self) -> bool {
        let Some(last_page_index) = self.terminal_page_index else {
            return false;
        };
        self.applied.len() > last_page_index as usize
            && (0..=last_page_index).all(|idx| self.applied.contains_key(&idx))
    }
}

pub struct TreeSyncAdapter {
    tenant_deltas: Arc<StreamNamespace>,
    tree_repair_requests: Arc<StreamNamespace>,
    tree_repair_pages: Arc<StreamNamespace>,
    pending_deltas: DashMap<String, Vec<TreeDelta>>,
    tree: Arc<dyn TreeHandle>,
    peers: Arc<dyn PeerList>,
    /// At most one session per `(model_id, tree_kind)`. Further unknown hashes coalesce
    /// while it is active because the initial request asks for the whole tree.
    outstanding_repairs: DashMap<(String, TreeKind), RepairProgress>,
    claims: parking_lot::Mutex<Vec<std::sync::Weak<WorkerClaim>>>,
    serving_repairs: DashMap<(String, String, TreeKind), u64>,
    repair_walks: AtomicU64,
    node_name: String,
    drain_handle: OnceLock<DrainHandle>,
}

impl std::fmt::Debug for TreeSyncAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeSyncAdapter")
            .field("prefix", &self.tenant_deltas.prefix())
            .field("node_name", &self.node_name)
            .field("pending_models", &self.pending_deltas.len())
            .field("outstanding_repairs", &self.outstanding_repairs.len())
            .field("serving_repairs", &self.serving_repairs.len())
            .finish()
    }
}

fn decode<T: DeserializeOwned>(
    fragments: &[Bytes],
    on_error: impl FnOnce(&bincode::Error),
) -> Option<T> {
    let total: usize = fragments.iter().map(Bytes::len).sum();
    let mut bytes = Vec::with_capacity(total);
    for frag in fragments {
        bytes.extend_from_slice(frag);
    }
    match bincode::deserialize(&bytes) {
        Ok(value) => Some(value),
        Err(err) => {
            on_error(&err);
            None
        }
    }
}

fn encode<T: Serialize>(value: &T, on_error: impl FnOnce(&bincode::Error)) -> Option<Bytes> {
    match bincode::serialize(value) {
        Ok(bytes) => Some(Bytes::from(bytes)),
        Err(err) => {
            on_error(&err);
            None
        }
    }
}

impl TreeSyncAdapter {
    /// Builds the adapter; panics unless the namespaces are scoped to `td:`, `tree:req:` and
    /// `tree:page:` in that order and `node_name` is non-empty.
    pub fn new(
        tenant_deltas: Arc<StreamNamespace>,
        tree_repair_requests: Arc<StreamNamespace>,
        tree_repair_pages: Arc<StreamNamespace>,
        tree: Arc<dyn TreeHandle>,
        peers: Arc<dyn PeerList>,
        node_name: String,
    ) -> Arc<Self> {
        assert_eq!(
            tenant_deltas.prefix(),
            PREFIX,
            "TreeSyncAdapter requires a tenant-delta namespace scoped to `{PREFIX}`",
        );
        assert_eq!(
            tree_repair_requests.prefix(),
            REPAIR_REQUEST_PREFIX,
            "TreeSyncAdapter requires a repair-request namespace scoped to `{REPAIR_REQUEST_PREFIX}`",
        );
        assert_eq!(
            tree_repair_pages.prefix(),
            REPAIR_PAGE_PREFIX,
            "TreeSyncAdapter requires a repair-page namespace scoped to `{REPAIR_PAGE_PREFIX}`",
        );
        assert!(
            !node_name.is_empty(),
            "TreeSyncAdapter node_name must not be empty",
        );
        Arc::new(Self {
            tenant_deltas,
            tree_repair_requests,
            tree_repair_pages,
            pending_deltas: DashMap::new(),
            tree,
            peers,
            outstanding_repairs: DashMap::new(),
            claims: parking_lot::Mutex::default(),
            serving_repairs: DashMap::new(),
            repair_walks: AtomicU64::new(0),
            node_name,
            drain_handle: OnceLock::new(),
        })
    }

    /// Call once; a second call panics because the mesh allows one drain per prefix.
    pub fn start(self: &Arc<Self>) {
        // A strong capture would keep the adapter and its drain registered through a cycle.
        let drain_owner = Arc::downgrade(self);
        let handle = self.tenant_deltas.register_drain(Box::new(move || {
            drain_owner
                .upgrade()
                .map(|this| this.drain_pending_deltas())
                .unwrap_or_default()
        }));
        assert!(
            self.drain_handle.set(handle).is_ok(),
            "TreeSyncAdapter::start called more than once",
        );

        self.subscribe(
            &self.tenant_deltas,
            PREFIX,
            "tenant-delta",
            |key| key.strip_prefix(PREFIX).filter(|rest| !rest.is_empty()),
            |this, model_id, fragments| this.handle_incoming_batch(model_id, fragments),
        );

        self.subscribe(
            &self.tree_repair_requests,
            REPAIR_REQUEST_PREFIX,
            REPAIR_REQUEST_PREFIX,
            |key| key.strip_prefix(REPAIR_REQUEST_PREFIX),
            |this, _, fragments| this.handle_incoming_repair_request(fragments),
        );

        self.subscribe(
            &self.tree_repair_pages,
            REPAIR_PAGE_PREFIX,
            REPAIR_PAGE_PREFIX,
            |key| key.strip_prefix(REPAIR_PAGE_PREFIX),
            |this, _, fragments| this.handle_incoming_repair_page(fragments),
        );

        let retry_owner = Arc::downgrade(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "periodic scan ends automatically when the adapter is dropped (Weak upgrade fails); no handle needed"
        )]
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(TREE_REPAIR_RETRY_SCAN_INTERVAL);
            interval.tick().await;
            loop {
                interval.tick().await;
                let Some(this) = retry_owner.upgrade() else {
                    debug!("TreeSyncAdapter dropped, exiting retry scan task");
                    break;
                };
                this.scan_for_retries(
                    Instant::now(),
                    TREE_REPAIR_RETRY_TIMEOUT,
                    TREE_REPAIR_MAX_RETRIES,
                );
            }
        });
    }

    fn subscribe(
        self: &Arc<Self>,
        namespace: &StreamNamespace,
        prefix: &'static str,
        label: &'static str,
        key_rest: fn(&str) -> Option<&str>,
        handle: fn(&Arc<Self>, &str, &[Bytes]),
    ) {
        let owner = Arc::downgrade(self);
        let mut sub = namespace.subscribe("");
        #[expect(
            clippy::disallowed_methods,
            reason = "subscription task ends automatically when the mesh KV drops and closes the channel; no handle needed"
        )]
        tokio::spawn(async move {
            while let Some((key, value)) = sub.receiver.recv().await {
                let Some(this) = owner.upgrade() else {
                    debug!("TreeSyncAdapter dropped, exiting {label} subscription");
                    break;
                };
                let Some(rest) = key_rest(&key) else {
                    warn!(key, "{prefix} subscription yielded unexpected key shape");
                    continue;
                };
                match value {
                    Some(fragments) => handle(&this, rest, &fragments),
                    None => {
                        debug!(key, "unexpected {prefix} tombstone event");
                    }
                }
            }
            debug!("TreeSyncAdapter {label} subscription closed");
        });
    }

    /// Pass a nonempty `model_id` and a nonzero `node_hash`; producers remap zero to one because
    /// [`kv_index::GLOBAL_EVICTION_HASH`] reserves zero.
    pub fn on_local_insert(&self, model_id: &str, delta: TreeDelta) {
        debug_assert!(
            !model_id.is_empty(),
            "TreeSyncAdapter::on_local_insert requires non-empty model_id",
        );
        debug_assert_ne!(
            delta.node_hash, 0,
            "TreeDelta.node_hash must be non-zero (0 is reserved for GLOBAL_EVICTION_HASH)",
        );
        if let Some(mut pending) = self.pending_deltas.get_mut(model_id) {
            pending.push(delta);
            return;
        }
        self.pending_deltas
            .entry(model_id.to_string())
            .or_default()
            .push(delta);
    }

    #[cfg(test)]
    pub(crate) fn pending_delta_count_for_test(&self, model_id: &str) -> usize {
        self.pending_deltas
            .get(model_id)
            .map(|d| d.len())
            .unwrap_or(0)
    }

    /// Collect keys before removing buffers. Mutating a DashMap during iteration can deadlock.
    fn drain_pending_deltas(&self) -> Vec<(String, Bytes)> {
        let model_ids: Vec<String> = self
            .pending_deltas
            .iter()
            .filter(|e| !e.value().is_empty())
            .map(|e| e.key().clone())
            .collect();

        let mut entries = Vec::with_capacity(model_ids.len());
        for model_id in model_ids {
            let Some((_, deltas)) = self.pending_deltas.remove(&model_id) else {
                continue;
            };
            if deltas.is_empty() {
                continue;
            }
            match bincode::serialize(&deltas) {
                Ok(bytes) => {
                    entries.push((format!("{PREFIX}{model_id}"), Bytes::from(bytes)));
                }
                Err(err) => {
                    warn!(model_id, %err, "failed to serialize tenant deltas");
                }
            }
        }
        entries
    }

    pub(crate) fn invalidate_claims(&self, model: Option<&str>, workers: &[TenantId]) {
        let mut claims = self.claims.lock();
        claims.retain(|weak| {
            let Some(claim) = weak.upgrade() else {
                return false;
            };
            if model.is_none_or(|m| m == claim.model) && workers.contains(&claim.worker) {
                *claim.current.write() = false;
                return false;
            }
            true
        });
    }

    fn handle_incoming_batch(&self, model_id: &str, fragments: &[Bytes]) {
        let Some(batch) = decode::<Vec<TreeDelta>>(fragments, |err| {
            warn!(model_id, %err, "failed to decode tenant-delta batch");
        }) else {
            return;
        };
        debug!(
            model_id,
            count = batch.len(),
            "remote tenant-delta batch received"
        );
        for delta in &batch {
            // A clear must see the claim even when it races the initial miss.
            let mut claims = self.claims.lock();
            if self.tree.apply_known_remote_insert(
                model_id,
                delta.tree_kind,
                delta.node_hash,
                &delta.worker_url,
            ) {
                drop(claims);
                trace!(
                    model_id,
                    kind = ?delta.tree_kind,
                    hash = delta.node_hash,
                    worker_url = %Endpoint::redacted_str(&delta.worker_url),
                    epoch = delta.epoch,
                    "applied remote tenant delta against local tree",
                );
            } else {
                let claim = WorkerClaim::new(model_id, &delta.worker_url);
                if claims.len() == claims.capacity() {
                    claims.retain(|weak| weak.strong_count() > 0);
                    let live = claims.len();
                    claims.reserve(live);
                }
                claims.push(Arc::downgrade(&claim));
                drop(claims);
                debug!(
                    model_id,
                    kind = ?delta.tree_kind,
                    hash = delta.node_hash,
                    worker_url = %Endpoint::redacted_str(&delta.worker_url),
                    epoch = delta.epoch,
                    "unknown remote tenant delta hash, requesting repair",
                );
                self.request_repair_for_unknown_hash(model_id, delta, claim);
            }
        }
    }

    fn handle_incoming_repair_request(self: &Arc<Self>, fragments: &[Bytes]) {
        let Some((request, hashes)) = decode_repair_request(fragments) else {
            return;
        };
        if request.target_peer_id != self.node_name {
            trace!(
                target = %request.target_peer_id,
                local = %self.node_name,
                session_id = %request.session_id,
                "dropping repair request not addressed to this node",
            );
            return;
        }

        // Keep the tree walk and multi-MB serialization off Tokio workers.
        let serving = ServingRepair::admit(self, &request);
        tokio::task::spawn_blocking(move || {
            serving
                .adapter
                .respond_to_repair_request(request, hashes, || serving.holds_key());
        });
    }

    fn respond_to_repair_request(
        &self,
        request: TreeRepairRequest,
        hashes: Vec<u64>,
        holds_key: impl Fn() -> bool,
    ) {
        if !holds_key() {
            debug!(
                session_id = %request.session_id,
                model_id = %request.model_id,
                kind = ?request.tree_kind,
                requester = %request.requester_peer_id,
                "repair walk replaced by a newer request before it started",
            );
            return;
        }
        let targeted_hashes = hashes.len();
        let stream: Box<dyn Iterator<Item = RepairEntry> + Send> = if hashes.is_empty() {
            self.tree
                .open_repair_stream(&request.model_id, request.tree_kind)
                .unwrap_or_else(|| Box::new(std::iter::empty()))
        } else {
            // Reconstruct one path at a time to avoid buffering large prefixes.
            let tree = Arc::clone(&self.tree);
            let model = request.model_id.clone();
            let kind = request.tree_kind;
            Box::new(
                hashes
                    .into_iter()
                    .filter_map(move |hash| tree.repair_entry_by_hash(&model, kind, hash)),
            )
        };

        let start_skip = decode_cursor(request.cursor.as_deref());
        let mut pager = PagingIter::new(
            stream,
            request.session_id,
            request.model_id.clone(),
            request.tree_kind,
            TREE_REPAIR_PAGE_BYTE_CAP,
            start_skip,
            &holds_key,
        );

        let mut pages_sent: u32 = 0;
        loop {
            if !holds_key() {
                debug!(
                    session_id = %request.session_id,
                    model_id = %request.model_id,
                    kind = ?request.tree_kind,
                    requester = %request.requester_peer_id,
                    pages_sent,
                    "repair walk replaced by a newer request; stopping",
                );
                return;
            }
            let Some(page) = pager.next() else {
                break;
            };
            let key = format!(
                "{REPAIR_PAGE_PREFIX}{}:{}",
                page.session_id, page.page_index,
            );
            let Some(bytes) = encode(&page, |err| {
                warn!(
                    session_id = %page.session_id,
                    page_index = page.page_index,
                    entry_count = page.entries.len(),
                    %err,
                    "failed to serialize TreeRepairPage; skipping",
                );
            }) else {
                continue;
            };
            self.tree_repair_pages
                .publish_to(&request.requester_peer_id, &key, bytes);
            pages_sent += 1;
        }

        debug!(
            session_id = %request.session_id,
            model_id = %request.model_id,
            kind = ?request.tree_kind,
            requester = %request.requester_peer_id,
            pages_sent,
            targeted_hashes,
            "completed repair response",
        );
    }

    fn request_repair_for_unknown_hash(
        &self,
        model_id: &str,
        delta: &TreeDelta,
        claim: Arc<WorkerClaim>,
    ) {
        let key = (model_id.to_string(), delta.tree_kind);
        if let Some(mut progress) = self.outstanding_repairs.get_mut(&key) {
            progress.remember(delta.node_hash, claim);
            return;
        }
        if !self.tree.accepts_repair(model_id) {
            return;
        }
        let alive = self.peers.alive_peers();
        let Some(target) = alive.choose(&mut rand::rng()) else {
            warn!(model_id, kind = ?delta.tree_kind, hash = delta.node_hash,
                "no alive peers to request repair from; will retry on next unknown delta");
            return;
        };
        // A page may have closed a session between the miss and our lookup.
        if claim.replay(self.tree.as_ref(), &key, delta.node_hash) != Some(false) {
            return;
        }
        let session_id = Uuid::now_v7();
        match self.outstanding_repairs.entry(key) {
            Entry::Occupied(mut active) => {
                active.get_mut().remember(delta.node_hash, claim);
                return;
            }
            Entry::Vacant(slot) => {
                let mut progress = RepairProgress::new(session_id, target.clone(), Instant::now());
                progress.remember(delta.node_hash, claim);
                if progress.pending.is_empty() {
                    if progress.skipped > 0 {
                        warn!(model_id, kind = ?delta.tree_kind, "repair delta exceeds worker byte budget");
                    }
                    return;
                }
                progress.requested.push(delta.node_hash);
                slot.insert(progress);
            }
        }
        let request = TreeRepairRequest {
            session_id,
            requester_peer_id: self.node_name.clone(),
            target_peer_id: target.clone(),
            model_id: model_id.to_string(),
            tree_kind: delta.tree_kind,
            cursor: None,
            reason: RepairReason::UnknownHash(delta.node_hash),
        };
        if self.publish_repair(&request, &[]) {
            debug!(model_id, kind = ?delta.tree_kind, hash = delta.node_hash,
                target = %target, %session_id, "sent tree repair request");
        }
    }

    fn publish_repair(&self, request: &TreeRepairRequest, hashes: &[u64]) -> bool {
        let Some(bytes) = encode_repair_request(request, hashes) else {
            self.outstanding_repairs
                .remove_if(&(request.model_id.clone(), request.tree_kind), |_, p| {
                    p.session_id == request.session_id
                });
            return false;
        };
        let key = format!("{REPAIR_REQUEST_PREFIX}{}", request.session_id);
        self.tree_repair_requests
            .publish_to(&request.target_peer_id, &key, bytes);
        true
    }

    fn handle_incoming_repair_page(&self, fragments: &[Bytes]) {
        let Some(page) = decode::<TreeRepairPage>(fragments, |err| {
            warn!(%err, "failed to decode TreeRepairPage");
        }) else {
            return;
        };

        let key = (page.model_id.clone(), page.tree_kind);
        let Some(mut entry) = self.outstanding_repairs.get_mut(&key) else {
            debug!(
                model_id = %page.model_id,
                kind = ?page.tree_kind,
                session_id = %page.session_id,
                page_index = page.page_index,
                "received tree:page: with no matching outstanding session; dropping",
            );
            return;
        };

        if entry.session_id != page.session_id {
            debug!(
                model_id = %page.model_id,
                kind = ?page.tree_kind,
                page_session_id = %page.session_id,
                live_session_id = %entry.session_id,
                page_index = page.page_index,
                "tree:page: session_id does not match the live session; dropping (likely a stale retry response)",
            );
            return;
        }

        if entry.applied.contains_key(&page.page_index) || entry.is_contiguously_complete() {
            trace!(
                model_id = %page.model_id,
                kind = ?page.tree_kind,
                session_id = %page.session_id,
                page_index = page.page_index,
                "duplicate tree:page: already applied; ignoring",
            );
            return;
        }

        let applied = self.tree.apply_repair_page(&page);
        entry
            .applied
            .insert(page.page_index, page.next_cursor.clone());
        entry.last_activity_at = Instant::now();
        let is_last = page.is_last;
        if is_last {
            entry.terminal_page_index = Some(page.page_index);
        }
        let is_complete = entry.is_contiguously_complete();

        debug!(
            model_id = %page.model_id,
            kind = ?page.tree_kind,
            session_id = %page.session_id,
            page_index = page.page_index,
            entries_in_page = page.entries.len(),
            entries_applied = applied,
            is_last,
            is_complete,
            "applied tree:page:",
        );

        drop(entry);
        if is_complete {
            self.finish_repair(key, page.session_id);
        }
    }

    /// Limit unlocked replay to two passes so new misses cannot starve the subscriber.
    fn finish_repair(&self, key: (String, TreeKind), session_id: Uuid) {
        let mut resolved = [false; MAX_PENDING_DELTAS];
        let mut installed = Vec::new();
        let mut passes = 0;
        loop {
            let Entry::Occupied(mut active) = self.outstanding_repairs.entry(key.clone()) else {
                return;
            };
            let p = active.get_mut();
            if p.session_id != session_id {
                return;
            }
            let count = p.pending.len();
            if passes < 2 && p.dirty[..count].contains(&true) {
                let batch: Vec<_> = p
                    .pending
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| p.dirty[*i])
                    .map(|(i, (h, claim))| (i, *h, Arc::clone(claim)))
                    .collect();
                p.dirty[..count].fill(false);
                drop(active);
                for (i, hash, claim) in batch {
                    let replay = claim.replay(self.tree.as_ref(), &key, hash);
                    if replay == Some(true) {
                        installed.push(hash);
                    }
                    resolved[i] = replay != Some(false);
                }
                passes += 1;
                continue;
            }
            let mut covered = resolved
                .into_iter()
                .zip(p.dirty)
                .map(|(ok, dirty)| ok && !dirty);
            p.pending.retain(|_| !covered.next().unwrap_or(false));
            if p.pending.is_empty() {
                let skipped = active.remove().skipped;
                if skipped == 0 {
                    debug!(model_id = %key.0, kind = ?key.1, %session_id, resolved = count,
                        "repair session complete");
                } else {
                    warn!(model_id = %key.0, kind = ?key.1, %session_id, resolved = count, skipped,
                        "repair partial: additional deltas exceeded the admission limit");
                }
                return;
            }
            // Eviction can reuse this donor without reopening earlier donors' misses.
            p.requested.retain(|h| !installed.contains(h));
            p.tried
                .push((p.target_peer_id.clone(), std::mem::take(&mut p.requested)));
            for (_, hashes) in &mut p.tried {
                hashes.retain(|h| p.pending.iter().any(|(pending, _)| pending == h));
            }
            drop(active);
            self.retry_repair(
                key,
                session_id,
                Instant::now(),
                None,
                TREE_REPAIR_MAX_RETRIES,
            );
            return;
        }
    }

    /// Keep the claim identity so a fresh miss during unlocked replay still requests its path.
    fn installed_claims(
        &self,
        key: &(String, TreeKind),
        sid: Uuid,
    ) -> Vec<(u64, Arc<WorkerClaim>)> {
        let Some(p) = self.outstanding_repairs.get(key) else {
            return Vec::new();
        };
        if p.session_id != sid || p.tried.is_empty() || p.applied.is_empty() {
            return Vec::new();
        }
        let mut pending = p.pending.clone();
        drop(p);
        pending.retain(|(hash, claim)| claim.replay(self.tree.as_ref(), key, *hash) == Some(true));
        pending
    }

    fn retry_repair(
        &self,
        key: (String, TreeKind),
        session_id: Uuid,
        now: Instant,
        timeout: Option<Duration>,
        max_retries: u32,
    ) {
        let installed = if timeout.is_some() {
            self.installed_claims(&key, session_id)
        } else {
            Vec::new()
        };
        let mut alive = self.peers.alive_peers();
        let Entry::Occupied(mut active) = self.outstanding_repairs.entry(key.clone()) else {
            return;
        };
        let p = active.get_mut();
        // A late page or a newer request can win while we read membership.
        if p.session_id != session_id || timeout.is_some_and(|t| !p.is_stale(now, t)) {
            return;
        }
        if !p.pending.is_empty() {
            p.pending.retain(|(_, claim)| *claim.current.read());
            if p.pending.is_empty() {
                active.remove();
                return;
            }
        }
        let session_age_ms = now.duration_since(p.started_at).as_millis();
        if p.retry_count >= max_retries {
            let failed = active.remove();
            error!(model_id = %key.0, kind = ?key.1, %session_id, retry_count = failed.retry_count,
                unresolved = failed.pending.len(), skipped = failed.skipped, session_age_ms,
                "tree repair session exceeded max retries; giving up");
            return;
        }
        let mut hashes = Vec::new();
        if !p.tried.is_empty() {
            hashes = p.pending_hashes(&installed);
            // Keep one probe when all paths are local. An empty filter asks for the whole tree.
            if hashes.is_empty() {
                hashes.extend(p.pending.iter().map(|(hash, _)| *hash).min());
            }
            // A full traversal may cover only one policy. Exact lookups check every role.
            if !alive
                .iter()
                .any(|peer| hashes.iter().any(|&hash| !p.tried(peer, hash)))
            {
                p.tried[0].1.clear();
            }
            alive.retain(|peer| hashes.iter().any(|&hash| !p.tried(peer, hash)));
        }
        if alive.iter().any(|peer| peer != &p.target_peer_id) {
            alive.retain(|peer| peer != &p.target_peer_id);
        }
        let Some(target) = alive.choose(&mut rand::rng()) else {
            // Allow transient membership loss, but do not retain workers
            // indefinitely if this node remains alone.
            if timeout.is_some_and(|t| {
                now.duration_since(p.last_activity_at)
                    < t.saturating_mul(max_retries.saturating_add(1))
            }) && p.tried.is_empty()
            {
                debug!(model_id = %key.0, kind = ?key.1,
                    "no alive peers to retry repair request; will re-check next scan");
                return;
            }
            let failed = active.remove();
            warn!(model_id = %key.0, kind = ?key.1, %session_id,
                unresolved = failed.pending.len(), skipped = failed.skipped,
                "repair stopped: no untried donor for missing deltas");
            return;
        };
        // Cursors are offsets in a single traversal by a single donor.
        hashes.retain(|&hash| !p.tried(target, hash));
        let cursor = if hashes.is_empty() && *target == p.target_peer_id {
            p.contiguous_cursor()
        } else {
            None
        };
        // A resumed walk skips a prefix that can now contain late misses.
        if cursor.is_some() {
            p.requested.clear();
        } else if hashes.is_empty() {
            p.requested = p.pending_hashes(&[]);
        } else {
            p.requested.clone_from(&hashes);
        }
        p.dirty[..p.pending.len()].fill(true);
        let hash = hashes
            .first()
            .copied()
            .unwrap_or_else(|| p.pending.first().map_or(0, |pair| pair.0));
        let new_session_id = Uuid::now_v7();
        p.session_id = new_session_id;
        p.target_peer_id.clone_from(target);
        p.started_at = now;
        p.last_activity_at = now;
        p.applied.clear();
        p.terminal_page_index = None;
        p.retry_count += 1;
        let retry_count = p.retry_count;
        drop(active);

        let request = TreeRepairRequest {
            session_id: new_session_id,
            requester_peer_id: self.node_name.clone(),
            target_peer_id: target.clone(),
            model_id: key.0,
            tree_kind: key.1,
            cursor,
            reason: RepairReason::UnknownHash(hash),
        };
        if self.publish_repair(&request, &hashes) {
            debug!(model_id = %request.model_id, kind = ?request.tree_kind, hash, target = %target,
                old_session_id = %session_id, %new_session_id, retry_count, session_age_ms,
                targeted_hashes = hashes.len(), "reissued repair request");
        }
    }

    /// Collect keys first so publishing a retry cannot reenter a locked shard.
    fn scan_for_retries(&self, now: Instant, retry_timeout: Duration, max_retries: u32) {
        let stale: Vec<_> = self
            .outstanding_repairs
            .iter()
            .filter(|p| p.is_stale(now, retry_timeout))
            .map(|p| (p.key().clone(), p.session_id))
            .collect();
        for (key, session_id) in stale {
            self.retry_repair(key, session_id, now, Some(retry_timeout), max_retries);
        }
    }
}

/// A new walk replaces the one holding its `serving_repairs` key. Drop releases only
/// this walk's claim, even on failure or if the task never runs.
struct ServingRepair {
    adapter: Arc<TreeSyncAdapter>,
    key: (String, String, TreeKind),
    walk: u64,
}

impl ServingRepair {
    fn admit(adapter: &Arc<TreeSyncAdapter>, request: &TreeRepairRequest) -> Self {
        let key = (
            request.requester_peer_id.clone(),
            request.model_id.clone(),
            request.tree_kind,
        );
        let walk = adapter.repair_walks.fetch_add(1, Ordering::Relaxed);
        if adapter.serving_repairs.insert(key.clone(), walk).is_some() {
            debug!(
                session_id = %request.session_id,
                requester = %request.requester_peer_id,
                model_id = %request.model_id,
                kind = ?request.tree_kind,
                "repair request replaces the walk in flight for this requester and tree",
            );
        }
        Self {
            adapter: Arc::clone(adapter),
            key,
            walk,
        }
    }

    fn holds_key(&self) -> bool {
        self.adapter
            .serving_repairs
            .get(&self.key)
            .is_some_and(|walk| *walk == self.walk)
    }
}

impl Drop for ServingRepair {
    fn drop(&mut self) {
        let walk = self.walk;
        self.adapter
            .serving_repairs
            .remove_if(&self.key, |_, held| *held == walk);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/mesh/adapters/tree_sync/tests.rs"]
mod tests;
