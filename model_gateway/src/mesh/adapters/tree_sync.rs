use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use dashmap::DashMap;
use kv_index::{StampKind, TenantId};
use rand::seq::IndexedRandom;
use serde::{de::DeserializeOwned, Deserialize, Deserializer, Serialize};
use smg_mesh::{DrainHandle, StreamNamespace, MAX_STREAM_CHUNK_BYTES};
use smg_worker::identity::endpoint::Endpoint;
use tracing::{debug, error, trace, warn};
use uuid::Uuid;

const PREFIX: &str = "td:";
pub(crate) const REPAIR_REQUEST_PREFIX: &str = "tree:req:";
pub(crate) const REPAIR_PAGE_PREFIX: &str = "tree:page:";
pub(crate) const TENANT_DELTA_PREFIX: &str = PREFIX;

const TREE_REPAIR_RETRY_TIMEOUT: Duration = Duration::from_secs(5);

const TREE_REPAIR_RETRY_SCAN_INTERVAL: Duration = Duration::from_secs(1);

const TREE_REPAIR_MAX_RETRIES: u32 = 3;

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

/// Which local tree, string or token, a hash query targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TreeKind {
    String,
    Token,
}

impl TreeKind {
    pub(crate) fn stamp_kind(self) -> StampKind {
        match self {
            Self::String => StampKind::String,
            Self::Token => StampKind::Token,
        }
    }
}

/// What the policy exposes to the mesh for applying remote tenant inserts to its local trees.
pub trait TreeHandle: Send + Sync + std::fmt::Debug {
    /// Returns `false` when the path was evicted or never seen; the caller is expected to request
    /// repair from a peer.
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool;

    /// Returns `None` if no tree exists locally for that model.
    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = AgedRepairEntry> + Send>>;

    /// Returns the number of entries applied (mismatched variants are skipped); idempotent for the
    /// same page.
    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize;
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
    /// Unknown hash from an inbound delta. Retries use zero as a placeholder.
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
    /// For each entry, how many seconds ago each of its tenants last used it: a duration, so the
    /// gateways' clocks need not agree. Empty from a gateway that predates the field.
    #[serde(deserialize_with = "trailing")]
    pub idle_secs: Vec<Vec<u32>>,
}

/// A page without the last field ends early, and bincode reads that as an error.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde's `deserialize_with` signature"
)]
fn trailing<'de, D: Deserializer<'de>>(page: D) -> Result<Vec<Vec<u32>>, D::Error> {
    Ok(Vec::deserialize(page).unwrap_or_default())
}

/// An entry with the idle seconds of its tenants, in their order.
pub type AgedRepairEntry = (RepairEntry, Vec<u32>);

struct PagingIter {
    stream: Box<dyn Iterator<Item = AgedRepairEntry> + Send>,
    deferred: Option<AgedRepairEntry>,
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
        mut stream: Box<dyn Iterator<Item = AgedRepairEntry> + Send>,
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
        entries: &mut Vec<AgedRepairEntry>,
        size: &mut usize,
        entry: AgedRepairEntry,
    ) -> Option<AgedRepairEntry> {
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

        let mut entries: Vec<AgedRepairEntry> = Vec::new();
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

        let (entries, idle_secs) = entries.into_iter().unzip();
        let page = TreeRepairPage {
            session_id: self.session_id,
            model_id: self.model_id.clone(),
            tree_kind: self.tree_kind,
            page_index: self.page_index,
            entries,
            next_cursor,
            is_last,
            idle_secs,
        };

        self.page_index += 1;
        if is_last {
            self.finished = true;
        }
        Some(page)
    }
}

fn repair_entry_size(entry: &AgedRepairEntry) -> usize {
    bincode::serialized_size(entry).unwrap_or(REPAIR_ENTRY_HARD_CEILING as u64) as usize
}

fn decode_cursor(cursor: Option<&[u8]>) -> u64 {
    cursor
        .and_then(|bytes| bytes.first_chunk::<8>().map(|b| u64::from_le_bytes(*b)))
        .unwrap_or(0)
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
        }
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
        (0..=last_page_index).all(|idx| self.applied.contains_key(&idx))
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

// Mirror mesh bincode fixint layouts before `bincode::deserialize`: bincode 1.3 ignores
// `with_limit` on slices and passes raw sequence counts to `serde`'s `Vec::with_capacity`.
// Change any wire struct field order or type together with its validator below.
pub(super) struct Wire<'a>(pub(super) &'a [u8]);

impl Wire<'_> {
    fn eof() -> bincode::Error {
        std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into()
    }

    pub(super) fn skip(&mut self, n: usize) -> bincode::Result<()> {
        self.0 = self.0.split_at_checked(n).ok_or_else(Self::eof)?.1;
        Ok(())
    }

    fn take<const N: usize>(&mut self) -> bincode::Result<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>().ok_or_else(Self::eof)?;
        self.0 = rest;
        Ok(*head)
    }

    fn len(&mut self, elem_min: usize) -> bincode::Result<usize> {
        let raw = u64::from_le_bytes(self.take::<8>()?);
        let n = usize::try_from(raw).map_err(|_| bincode::ErrorKind::SizeLimit)?;
        (n <= self.0.len() / elem_min)
            .then_some(n)
            .ok_or_else(|| bincode::ErrorKind::SizeLimit.into())
    }

    pub(super) fn bytes(&mut self) -> bincode::Result<()> {
        let n = self.len(1)?;
        self.skip(n)
    }

    fn opt_bytes(&mut self) -> bincode::Result<()> {
        match self.take::<1>()?[0] {
            0 => Ok(()),
            1 => self.bytes(),
            v => Err(bincode::ErrorKind::InvalidTagEncoding(usize::from(v)).into()),
        }
    }

    fn u32_vec(&mut self) -> bincode::Result<()> {
        let n = self.len(4)?;
        self.skip(n * 4)
    }
}

trait BoundedWire: DeserializeOwned {
    fn validate(w: &mut Wire<'_>) -> bincode::Result<()>;
}

impl BoundedWire for Vec<TreeDelta> {
    fn validate(w: &mut Wire<'_>) -> bincode::Result<()> {
        // TreeKind(4) + node_hash(8) + worker_url len(8) + epoch(8) = 28 min bytes.
        for _ in 0..w.len(28)? {
            w.skip(12)?;
            w.bytes()?;
            w.skip(8)?;
        }
        Ok(())
    }
}

impl BoundedWire for TreeRepairRequest {
    fn validate(w: &mut Wire<'_>) -> bincode::Result<()> {
        for _ in 0..4 {
            w.bytes()?;
        }
        w.skip(4)?;
        w.opt_bytes()?;
        w.skip(12)
    }
}

impl BoundedWire for TreeRepairPage {
    fn validate(w: &mut Wire<'_>) -> bincode::Result<()> {
        w.bytes()?;
        w.bytes()?;
        w.skip(8)?;
        // RepairEntry: tag(4) + path/tokens len(8) + tenants len(8) = 20; tenant: id(8) + epoch(8) = 16.
        for _ in 0..w.len(20)? {
            match u32::from_le_bytes(w.take::<4>()?) {
                0 => w.bytes()?,
                1 => w.u32_vec()?,
                v => return Err(bincode::ErrorKind::InvalidTagEncoding(v as usize).into()),
            }
            for _ in 0..w.len(16)? {
                w.bytes()?;
                w.skip(8)?;
            }
        }
        w.opt_bytes()?;
        w.skip(1)?;
        if !w.0.is_empty() {
            for _ in 0..w.len(8)? {
                w.u32_vec()?;
            }
        }
        Ok(())
    }
}

fn decode<T: BoundedWire>(
    fragments: &[Bytes],
    on_error: impl FnOnce(&bincode::Error),
) -> Option<T> {
    let owned;
    let bytes: &[u8] = if fragments.len() == 1 {
        &fragments[0]
    } else {
        let total: usize = fragments.iter().map(Bytes::len).sum();
        owned = fragments
            .iter()
            .fold(Vec::with_capacity(total), |mut buf, frag| {
                buf.extend_from_slice(frag);
                buf
            });
        &owned
    };
    let mut wire = Wire(bytes);
    match T::validate(&mut wire).and_then(|()| bincode::deserialize(bytes)) {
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
            if self.tree.apply_known_remote_insert(
                model_id,
                delta.tree_kind,
                delta.node_hash,
                &delta.worker_url,
            ) {
                trace!(
                    model_id,
                    kind = ?delta.tree_kind,
                    hash = delta.node_hash,
                    worker_url = %Endpoint::redacted_str(&delta.worker_url),
                    epoch = delta.epoch,
                    "applied remote tenant delta against local tree",
                );
            } else {
                debug!(
                    model_id,
                    kind = ?delta.tree_kind,
                    hash = delta.node_hash,
                    worker_url = %Endpoint::redacted_str(&delta.worker_url),
                    epoch = delta.epoch,
                    "unknown remote tenant delta hash, requesting repair",
                );
                self.request_repair_for_unknown_hash(model_id, delta.tree_kind, delta.node_hash);
            }
        }
    }

    fn handle_incoming_repair_request(self: &Arc<Self>, fragments: &[Bytes]) {
        let Some(request) = decode::<TreeRepairRequest>(fragments, |err| {
            warn!(%err, "failed to decode TreeRepairRequest");
        }) else {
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
                .respond_to_repair_request(request, || serving.holds_key());
        });
    }

    fn respond_to_repair_request(&self, request: TreeRepairRequest, holds_key: impl Fn() -> bool) {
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
        let stream: Box<dyn Iterator<Item = AgedRepairEntry> + Send> = self
            .tree
            .open_repair_stream(&request.model_id, request.tree_kind)
            .unwrap_or_else(|| Box::new(std::iter::empty()));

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
            "completed repair response",
        );
    }

    fn request_repair_for_unknown_hash(&self, model_id: &str, tree_kind: TreeKind, node_hash: u64) {
        let key = (model_id.to_string(), tree_kind);
        if self.outstanding_repairs.contains_key(&key) {
            trace!(
                model_id,
                kind = ?tree_kind,
                hash = node_hash,
                "repair already in flight, coalescing unknown-hash trigger",
            );
            return;
        }

        let alive = self.peers.alive_peers();
        let Some(target) = alive.choose(&mut rand::rng()) else {
            warn!(
                model_id,
                kind = ?tree_kind,
                hash = node_hash,
                "no alive peers to request repair from; will retry on next unknown delta",
            );
            return;
        };

        let request = TreeRepairRequest {
            session_id: Uuid::now_v7(),
            requester_peer_id: self.node_name.clone(),
            target_peer_id: target.clone(),
            model_id: model_id.to_string(),
            tree_kind,
            cursor: None,
            reason: RepairReason::UnknownHash(node_hash),
        };

        let Some(bytes) = encode(&request, |err| {
            warn!(model_id, %err, "failed to serialize tree repair request");
        }) else {
            return;
        };

        let stream_key = format!("{REPAIR_REQUEST_PREFIX}{}", request.session_id);
        self.tree_repair_requests
            .publish_to(target, &stream_key, bytes);

        // Publish first so a panic in `publish_to` leaves no session blocking later requests.
        self.outstanding_repairs.insert(
            key,
            RepairProgress::new(request.session_id, target.clone(), Instant::now()),
        );

        debug!(
            model_id,
            kind = ?tree_kind,
            hash = node_hash,
            target = %target,
            session_id = %request.session_id,
            "sent tree repair request",
        );
    }

    /// The subscription supplies no authenticated sender. Check the live session ID for
    /// this model and tree kind to reject delayed pages from an earlier attempt.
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

        if entry.applied.contains_key(&page.page_index) {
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

        // Release the shard write lock before `remove_if` takes it again.
        drop(entry);

        if is_complete {
            if self
                .outstanding_repairs
                .remove_if(&key, |_, progress| progress.session_id == page.session_id)
                .is_some()
            {
                debug!(
                    model_id = %page.model_id,
                    kind = ?page.tree_kind,
                    session_id = %page.session_id,
                    "repair session complete",
                );
            } else {
                trace!(
                    model_id = %page.model_id,
                    kind = ?page.tree_kind,
                    session_id = %page.session_id,
                    "repair session completed but current progress changed before cleanup",
                );
            }
        }
    }

    fn scan_for_retries(&self, now: Instant, retry_timeout: Duration, max_retries: u32) {
        // Snapshot candidates so shard locks do not span publication.
        let stale_keys: Vec<(String, TreeKind)> = self
            .outstanding_repairs
            .iter()
            .filter(|e| {
                let p = e.value();
                now.duration_since(p.last_activity_at) >= retry_timeout
            })
            .map(|e| e.key().clone())
            .collect();

        for key in stale_keys {
            let (session_id, cursor, retry_count, prev_target, started_at, last_activity_at) =
                match self.outstanding_repairs.get(&key) {
                    Some(p) => (
                        p.session_id,
                        p.contiguous_cursor(),
                        p.retry_count,
                        p.target_peer_id.clone(),
                        p.started_at,
                        p.last_activity_at,
                    ),
                    None => continue,
                };
            if now.duration_since(last_activity_at) < retry_timeout {
                continue;
            }
            let session_age_ms = now.duration_since(started_at).as_millis();

            if retry_count >= max_retries {
                if self
                    .outstanding_repairs
                    .remove_if(&key, |_, progress| {
                        progress.session_id == session_id
                            && progress.retry_count >= max_retries
                            && now.duration_since(progress.last_activity_at) >= retry_timeout
                    })
                    .is_some()
                {
                    error!(
                        model_id = %key.0,
                        kind = ?key.1,
                        retry_count,
                        session_age_ms,
                        "tree repair session exceeded max retries; giving up. \
                         Next unknown-hash delta will restart from scratch.",
                    );
                }
                continue;
            }

            let mut alive = self.peers.alive_peers();
            alive.retain(|p| p != &prev_target);
            if alive.is_empty() {
                alive = self.peers.alive_peers();
            }
            let Some(target) = alive.choose(&mut rand::rng()) else {
                debug!(
                    model_id = %key.0,
                    kind = ?key.1,
                    "no alive peers to retry repair request; will re-check next scan",
                );
                continue;
            };

            let new_session_id = Uuid::now_v7();
            let request = TreeRepairRequest {
                session_id: new_session_id,
                requester_peer_id: self.node_name.clone(),
                target_peer_id: target.clone(),
                model_id: key.0.clone(),
                tree_kind: key.1,
                cursor,
                reason: RepairReason::UnknownHash(0),
            };

            let Some(bytes) = encode(&request, |err| {
                warn!(model_id = %key.0, %err, "failed to serialize retry repair request");
            }) else {
                continue;
            };
            // Publish only after replacing the same still-stale session. If progress or
            // completion won the race, a retry to the same peer could displace a live walk.
            let replaced = self
                .outstanding_repairs
                .get_mut(&key)
                .is_some_and(|mut progress| {
                    if progress.session_id != session_id
                        || progress.retry_count != retry_count
                        || now.duration_since(progress.last_activity_at) < retry_timeout
                    {
                        return false;
                    }
                    *progress = RepairProgress {
                        session_id: new_session_id,
                        target_peer_id: target.clone(),
                        started_at: now,
                        last_activity_at: now,
                        retry_count: retry_count + 1,
                        applied: BTreeMap::new(),
                        terminal_page_index: None,
                    };
                    true
                });

            if replaced {
                let stream_key = format!("{REPAIR_REQUEST_PREFIX}{new_session_id}");
                self.tree_repair_requests
                    .publish_to(target, &stream_key, bytes);
                debug!(
                    model_id = %key.0,
                    kind = ?key.1,
                    target = %target,
                    new_session_id = %new_session_id,
                    retry_count = retry_count + 1,
                    session_age_ms,
                    "reissued repair request",
                );
            } else {
                trace!(
                    model_id = %key.0,
                    kind = ?key.1,
                    new_session_id = %new_session_id,
                    "skipped retry because session changed or made progress",
                );
            }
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
