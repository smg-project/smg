//! `td:` stream adapter: gateway ↔ mesh bridge for the distributed
//! prefix tree.
//!
//! - Outbound: `on_local_insert` buffers per-model `TreeDelta`s;
//!   the drain callback batches each model into one
//!   `td:{model_id}` stream entry per gossip round.
//! - Inbound: a spawned task subscribes to `td:`, decodes each
//!   batch, and hands every delta to [`TreeHandle`] which either
//!   applies it (the matched prefix is already known locally and
//!   the worker becomes a tenant of that node) or returns false.
//!   On false, the adapter publishes a `tree:req:` repair request
//!   targeted at a random ALIVE peer; the response (`tree:page:`)
//!   is consumed in a later slice.
//!
//! The adapter holds no tree-membership state. The tree owner
//! (`CacheAwarePolicy` in production) implements [`TreeHandle`];
//! dependency direction is adapter → policy. Membership lookups
//! likewise go through a [`PeerList`] trait so the adapter doesn't
//! reach into the gossip controller directly.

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
use kv_index::TenantId;
use rand::seq::IndexedRandom;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use smg_mesh::{DrainHandle, StreamNamespace, MAX_STREAM_CHUNK_BYTES};
use smg_worker::identity::endpoint::Endpoint;
use tracing::{debug, error, trace, warn};
use uuid::Uuid;

use crate::policies::{TreeHandle, TreeKind};

const PREFIX: &str = "td:";
pub(crate) const REPAIR_REQUEST_PREFIX: &str = "tree:req:";
pub(crate) const REPAIR_PAGE_PREFIX: &str = "tree:page:";
pub(crate) const TENANT_DELTA_PREFIX: &str = PREFIX;

/// Duration a repair session may sit without progress before
/// the periodic retry scan reissues it. Spec §15 default: 5 s.
//
// TODO(d-3): read from `MeshConfig.tree_repair_retry_timeout`
// once `server.rs` wires the adapter.
const TREE_REPAIR_RETRY_TIMEOUT: Duration = Duration::from_secs(5);

/// How often the retry scan runs. Smaller than the timeout so
/// stale sessions are caught within a tick of becoming stale.
const TREE_REPAIR_RETRY_SCAN_INTERVAL: Duration = Duration::from_secs(1);

/// Maximum retry attempts for a single (model_id, tree_kind)
/// repair session before giving up. The next unknown-hash
/// delta restarts a fresh session.
const TREE_REPAIR_MAX_RETRIES: u32 = 3;

/// Soft cap on the bincode-serialized size of a single
/// [`TreeRepairPage`]. Spec default (mesh-v2 §3.1,
/// `max_tree_repair_page_bytes`). The responder fills entries
/// until the next would push the page over this budget.
//
// TODO(d-3): read from the live `MeshConfig.max_tree_repair_page_bytes`
// once `server.rs` wires the adapter, instead of using a const.
pub const TREE_REPAIR_PAGE_BYTE_CAP: usize = 2 * 1024 * 1024;

/// Maximum pages emitted by a single repair response window. Stays well under
/// the receiver's 32-slot `tree:page:` subscription channel so a full-tree
/// sync never drops pages on `try_send`.
const TREE_REPAIR_WINDOW_MAX_PAGES: u32 = 8;

/// Maximum serialized bytes emitted by a single repair response window.
/// Combined with `REPAIR_PAGE_BUFFER_BYTES` (64 MiB), up to four concurrent
/// full-tree repair windows fit in the send buffer without FIFO eviction.
const TREE_REPAIR_WINDOW_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Maximum unknown hashes batched into one targeted repair request (or queued
/// while a session is in flight). Exceeding this escalates to [`RepairReason::FullSync`].
const MAX_TARGETED_REPAIR_HASHES: usize = 256;

/// Reserved budget for the [`TreeRepairPage`] header (everything
/// other than `entries`). Subtracted from the byte cap so the
/// assembled page stays under the cap once header bytes are
/// added back. UUID + model_id + tree_kind + counters comfortably
/// fit; 256 is conservative for realistic model-id lengths
/// (typical ~30 chars, max ~100). A pathological multi-hundred-
/// char model_id could theoretically push the actual header
/// past this budget, but SMG does not produce such ids.
const TREE_REPAIR_PAGE_HEADER_OVERHEAD: usize = 256;

/// Hard ceiling on the bincode-serialized size of a single
/// [`TreeRepairPage`]. Above this, the mesh layer's chunking path
/// fires a `debug_assert!` for `tree:page:*` (spec forbids
/// multi-chunk reassembly for tree repair) and would split the
/// value across multiple wire frames in release. The ceiling
/// already accounts for gossip envelope overhead via
/// `STREAM_CHUNK_OVERHEAD_MARGIN`.
const TREE_REPAIR_PAGE_HARD_CEILING: usize = MAX_STREAM_CHUNK_BYTES;

/// Hard ceiling on a single [`RepairEntry`]'s serialized size:
/// the wire ceiling minus the page header reserve. Entries
/// exceeding this cannot be shipped at all without triggering
/// the multi-chunk path.
const REPAIR_ENTRY_HARD_CEILING: usize =
    TREE_REPAIR_PAGE_HARD_CEILING - TREE_REPAIR_PAGE_HEADER_OVERHEAD;

/// Live-membership view consumed by the adapter when picking a
/// peer to send a repair request to. Defined here (not in the
/// mesh crate) so adapter tests can supply a mock without spinning
/// up gossip; the production impl wraps the gossip controller's
/// alive-peer list and lands with the slice that wires the
/// adapter into `server.rs`.
pub trait PeerList: Send + Sync + std::fmt::Debug {
    /// Currently-ALIVE peer names, excluding the local node.
    /// Order is implementation-defined; the adapter picks one at
    /// random.
    fn alive_peers(&self) -> Vec<String>;
}

/// One prefix-tree change observed on a producing node. `node_hash`
/// is the blake3 8-byte id scoped by `(model_id, tree_kind, path)`;
/// `model_id` lives in the stream key, `tree_kind` is inside this
/// struct. Receivers resolve the hash via `TreeHandle`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeDelta {
    pub tree_kind: TreeKind,
    pub node_hash: u64,
    /// Worker URL that cached the prefix.
    pub worker_url: String,
    /// Reserved on-wire slot for a future intra-batch ordering
    /// value. The current receiver does not consult it — it appears
    /// only in `trace!`/`debug!` log lines — so producers may set
    /// `0` until a consumer that orders by epoch lands. Kept on
    /// `TreeDelta` (rather than added later) so a newer receiver
    /// paired with an older producer just sees zeros instead of a
    /// deserialization mismatch.
    pub epoch: u64,
}

/// Why a node is asking for repair. Carried on the wire so the responder can
/// serve targeted hash lookups in O(1) for steady-state deltas and reserve
/// windowed full-tree walks for cold starts and explicit fallbacks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RepairReason {
    /// Inbound `TreeDelta` referenced a single hash this node didn't know.
    UnknownHash(u64),
    /// Inbound `TreeDelta` batch referenced multiple hashes this node didn't know.
    UnknownHashes(Vec<u64>),
    /// Full-tree sync (cold-start, overflowed hash batch, or explicit full walk).
    FullSync,
}

impl RepairReason {
    /// Build a repair reason from a deduplicated list of unknown hashes.
    fn from_unknown_hashes(hashes: Vec<u64>) -> Self {
        match hashes.len() {
            0 => Self::FullSync,
            1 => Self::UnknownHash(hashes[0]),
            _ if hashes.len() > MAX_TARGETED_REPAIR_HASHES => Self::FullSync,
            _ => Self::UnknownHashes(hashes),
        }
    }

    /// Reason to carry on a cursor-resumed continuation or retry. A single
    /// `UnknownHash` always fits in one page, so any cursor beyond 0 came from
    /// a full-stream walk; multi-hash batches keep their hash list so the
    /// responder continues in the same order.
    fn for_continuation(self) -> Self {
        match self {
            Self::UnknownHashes(hashes) if hashes.len() > 1 => Self::UnknownHashes(hashes),
            Self::UnknownHash(_) | Self::UnknownHashes(_) | Self::FullSync => Self::FullSync,
        }
    }
}

/// Wire format for a `tree:req:{session_id}` message. Targeted at
/// one peer; the responder generates `tree:page:{session_id}:N`
/// fragments back to `requester_peer_id`. Slice 5d implements the
/// responder + page handler; slice 5c only emits these.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeRepairRequest {
    pub session_id: Uuid,
    pub requester_peer_id: String,
    pub target_peer_id: String,
    pub model_id: String,
    pub tree_kind: TreeKind,
    /// Resumable pagination cursor. `None` means "from the
    /// beginning"; slice 5d will set this on retry after a
    /// timeout to skip already-applied pages.
    pub cursor: Option<Vec<u8>>,
    pub reason: RepairReason,
}

/// One reconstructable tree entry on the repair-page wire. The
/// variant matches the requested [`TreeKind`]; receivers may
/// validate the variant against the page's `tree_kind` and drop
/// mismatched entries as malformed.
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

/// One page of tree-repair payload, targeted at the requester
/// keyed `tree:page:{session_id}:{page_index}`.
///
/// Window semantics:
/// - `is_last == false, next_cursor == Some(c)`: more pages follow in this
///   window.
/// - `is_last == true, next_cursor == Some(c)`: end of this response window;
///   more entries remain starting at `c` and the requester immediately pulls
///   the next window.
/// - `is_last == true, next_cursor == None`: end of the stream; repair complete.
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

/// Iterator that chunks a stream of [`RepairEntry`] into
/// byte-capped [`TreeRepairPage`]s. Emits at least one page (even
/// on an empty stream — the empty page acts as an ACK for the
/// requester and gives d-2c a clean session-cleanup signal),
/// unless its walk was replaced inside the skip of its start
/// cursor.
struct PagingIter {
    stream: Box<dyn Iterator<Item = RepairEntry> + Send>,
    /// Entry pulled from the stream that didn't fit in the
    /// previous page's budget; consumed first on the next call.
    deferred: Option<RepairEntry>,
    session_id: Uuid,
    model_id: String,
    tree_kind: TreeKind,
    /// Per-page budget for entry bytes (cap minus reserved header
    /// overhead). At least one entry always fits per page even
    /// if the entry alone exceeds the budget.
    entry_budget: usize,
    /// Total entries already consumed across all pages, including
    /// any entries skipped via the start cursor. Used as the
    /// `next_cursor` value for the page being built.
    cumulative_consumed: u64,
    page_index: u32,
    /// Soft caps on one response window (`u32::MAX` / `usize::MAX` = unbounded).
    window_max_pages: u32,
    window_max_bytes: usize,
    window_emitted_bytes: usize,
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
        // Best-effort cursor: skip entries the requester already
        // has. If the tree shrunk between rounds we end early —
        // the final page just has fewer entries. `holds_key` is
        // read each time the skipped entries fill a page budget,
        // as the walk reads it once a page: a walk replaced inside
        // its skip ends there and emits no page.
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
            window_max_pages: u32::MAX,
            window_max_bytes: usize::MAX,
            window_emitted_bytes: 0,
            finished: replaced,
        }
    }

    /// Cap how many pages and serialized bytes this iterator emits before
    /// closing the window with `is_last = true` and `next_cursor = Some(...)`.
    fn with_window(mut self, max_pages: u32, max_bytes: usize) -> Self {
        self.window_max_pages = max_pages.max(1);
        self.window_max_bytes = max_bytes.max(self.entry_budget);
        self
    }
}

impl PagingIter {
    /// Classify and try to pack a single entry into the current
    /// page being built. Returns `Some(entry)` if the entry didn't
    /// fit and must be deferred to the next page; otherwise `None`
    /// (entry was either packed, or dropped above the wire ceiling).
    ///
    /// Four cases:
    ///   - size > `REPAIR_ENTRY_HARD_CEILING`: drop with `error!`
    ///     (multi-chunk path is forbidden for `tree:page:*`).
    ///   - page non-empty AND would overflow `entry_budget`:
    ///     defer to next page.
    ///   - page empty AND size > `entry_budget`: emit anyway as
    ///     sole-entry page with `warn!` flagged as spec debt.
    ///   - otherwise: pack normally.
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
            // TODO(d-2c): emit a `router_mesh_tree_repair_drops_total{reason=\"oversized_entry\"}` counter.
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

        // Pull deferred entry first, then fall through to the
        // stream. Both sources share one classification path.
        // Pull-then-process avoids holding a `&mut self.stream`
        // borrow across the `&mut self` call to `try_pack_entry`.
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

        let has_more = hit_budget;
        let next_pages = self.page_index + 1;
        let page_bytes = size.saturating_add(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
        let next_window_bytes = self.window_emitted_bytes.saturating_add(page_bytes);
        let hit_window = has_more
            && (next_pages >= self.window_max_pages
                || next_window_bytes.saturating_add(self.entry_budget) > self.window_max_bytes);
        let is_last = !has_more || hit_window;
        let next_cursor = if has_more {
            // u64 always bincode-serializes; if it ever didn't,
            // an empty cursor decodes back to 0 ("start over") —
            // safe best-effort fallback rather than a panic.
            Some(bincode::serialize(&self.cumulative_consumed).unwrap_or_default())
        } else {
            None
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

        self.page_index = next_pages;
        self.window_emitted_bytes = next_window_bytes;
        if is_last {
            self.finished = true;
        }
        Some(page)
    }
}

/// The serialized size of `entry`: the measure of a page budget.
fn repair_entry_size(entry: &RepairEntry) -> usize {
    bincode::serialized_size(entry).unwrap_or(REPAIR_ENTRY_HARD_CEILING as u64) as usize
}

/// Decode a [`TreeRepairRequest::cursor`] (bincode-encoded `u64`
/// skip count). Treats `None` and decode errors as "start from
/// the beginning" — a malformed cursor is best handled by re-
/// shipping the whole tree rather than refusing to respond.
fn decode_cursor(cursor: Option<&[u8]>) -> u64 {
    cursor
        .and_then(|bytes| bincode::deserialize::<u64>(bytes).ok())
        .unwrap_or(0)
}

/// Per-session bookkeeping for an in-flight repair request.
/// Stored in `outstanding_repairs[(model_id, tree_kind)]` —
/// at most one session per (model_id, tree_kind) at a time
/// (subsequent unknown-hash triggers coalesce into the active
/// session).
struct RepairProgress {
    session_id: Uuid,
    target_peer_id: String,
    /// Time the *current* request was issued. Reset on retry.
    started_at: Instant,
    /// Time the current session last made receiver-side progress.
    /// Refreshed on every accepted repair page so long-running
    /// transfers do not retry while actively advancing.
    last_activity_at: Instant,
    /// Number of times this (model_id, tree_kind) session has
    /// been retried. New session_id is generated on each retry.
    retry_count: u32,
    /// Cursor this window started from (`None` for the initial request).
    /// Preserved across retries when page 0 of the current window is lost.
    base_cursor: Option<Vec<u8>>,
    /// Reason for this repair request, preserved across window continuations
    /// and retries.
    reason: RepairReason,
    /// Pages received and applied, with their `next_cursor`.
    /// BTreeMap so iteration order = page-index order — used
    /// to compute the contiguous-prefix cursor for retry.
    applied: BTreeMap<u32, Option<Vec<u8>>>,
    /// Page index of the terminal page once observed. The repair
    /// is complete only when every page through this index has
    /// been applied.
    terminal_page_index: Option<u32>,
}

impl RepairProgress {
    #[cfg(test)]
    fn new(session_id: Uuid, target_peer_id: String, now: Instant) -> Self {
        Self::with_request(
            session_id,
            target_peer_id,
            now,
            None,
            RepairReason::UnknownHash(0),
        )
    }

    /// Create progress tracking for a fresh repair request or continuation window.
    fn with_request(
        session_id: Uuid,
        target_peer_id: String,
        now: Instant,
        base_cursor: Option<Vec<u8>>,
        reason: RepairReason,
    ) -> Self {
        Self {
            session_id,
            target_peer_id,
            started_at: now,
            last_activity_at: now,
            retry_count: 0,
            base_cursor,
            reason,
            applied: BTreeMap::new(),
            terminal_page_index: None,
        }
    }

    /// Cursor at the end of the highest contiguous applied
    /// prefix. `None` if no pages applied or page 0 is missing.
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

    /// Best cursor to resume from on retry: the highest contiguous applied
    /// page in this window, falling back to this window's `base_cursor`.
    fn resume_cursor(&self) -> Option<Vec<u8>> {
        self.contiguous_cursor()
            .or_else(|| self.base_cursor.clone())
    }

    /// `next_cursor` carried on the terminal page of this window, if any.
    /// `Some(c)` means the window finished cleanly and more entries remain at `c`.
    fn terminal_next_cursor(&self) -> Option<Vec<u8>> {
        self.terminal_page_index
            .and_then(|idx| self.applied.get(&idx))
            .and_then(Clone::clone)
    }

    fn is_contiguously_complete(&self) -> bool {
        let Some(last_page_index) = self.terminal_page_index else {
            return false;
        };
        (0..=last_page_index).all(|idx| self.applied.contains_key(&idx))
    }
}

/// Bounded queue of unknown hashes observed while a repair session is already
/// in flight for `(model_id, tree_kind)`. Preserves per-sender attribution so
/// each follow-up repair targets the peer that emitted those hashes; escalates
/// to [`RepairReason::FullSync`] if more than `MAX_TARGETED_REPAIR_HASHES`
/// hashes accumulate across all peers.
#[derive(Debug, Default)]
struct PendingRepair {
    by_peer: Vec<(Option<String>, Vec<u64>)>,
    total_hashes: usize,
    full_sync: bool,
}

impl PendingRepair {
    /// Enqueue unknown `hashes` attributed to `source_peer`, escalating to a
    /// full sync once the total queued hash count exceeds `MAX_TARGETED_REPAIR_HASHES`.
    fn push(&mut self, hashes: &[u64], source_peer: Option<&str>) {
        if self.full_sync {
            return;
        }
        let idx = match self
            .by_peer
            .iter()
            .position(|(peer, _)| peer.as_deref() == source_peer)
        {
            Some(idx) => idx,
            None => {
                self.by_peer
                    .push((source_peer.map(str::to_owned), Vec::new()));
                self.by_peer.len() - 1
            }
        };
        for &hash in hashes {
            if self.by_peer[idx].1.contains(&hash) {
                continue;
            }
            if self.total_hashes >= MAX_TARGETED_REPAIR_HASHES {
                self.full_sync = true;
                self.by_peer.clear();
                self.total_hashes = 0;
                return;
            }
            self.by_peer[idx].1.push(hash);
            self.total_hashes += 1;
        }
    }

    /// Pop the next follow-up repair `(reason, preferred_peer)` to dispatch.
    fn pop_next(&mut self) -> Option<(RepairReason, Option<String>)> {
        if self.full_sync {
            self.full_sync = false;
            return Some((RepairReason::FullSync, None));
        }
        let (peer, hashes) = self.by_peer.pop()?;
        self.total_hashes = self.total_hashes.saturating_sub(hashes.len());
        Some((RepairReason::from_unknown_hashes(hashes), peer))
    }

    /// Whether no follow-up repairs remain queued.
    fn is_empty(&self) -> bool {
        !self.full_sync && self.by_peer.is_empty()
    }
}

/// Bridges the `td:` broadcast stream namespace to per-model
/// tenant buffers, querying a [`TreeHandle`] for inbound hash
/// resolution and a [`PeerList`] for repair-request targeting.
pub struct TreeSyncAdapter {
    tenant_deltas: Arc<StreamNamespace>,
    /// Targeted namespace for `tree:req:*` repair requests.
    /// The adapter both publishes (5c, when a local node hits an
    /// unknown hash) and subscribes (d-2b, when a peer asks us
    /// for our tree).
    tree_repair_requests: Arc<StreamNamespace>,
    /// Targeted namespace for `tree:page:*` repair pages.
    /// The adapter publishes pages here in response to
    /// `tree:req:` messages; the receiver side lands in d-2c.
    tree_repair_pages: Arc<StreamNamespace>,
    pending_deltas: DashMap<String, Vec<TreeDelta>>,
    /// Hash-membership handle provided by the tree owner.
    tree: Arc<dyn TreeHandle>,
    /// Live-peer source for repair-request targeting.
    peers: Arc<dyn PeerList>,
    /// Outstanding repair sessions, keyed by (model_id, kind).
    /// At most one session per (model_id, kind) at a time:
    /// subsequent unknown-hash triggers coalesce into the
    /// active session.  Each [`RepairProgress`] tracks the
    /// session_id, target peer, applied pages with cursors,
    /// retry count, and completion. Cleared on terminal page
    /// or after `TREE_REPAIR_MAX_RETRIES` failed retries.
    outstanding_repairs: DashMap<(String, TreeKind), RepairProgress>,
    /// Bounded queue of unknown hashes observed while a repair session is
    /// already active for `(model_id, tree_kind)`.
    pending_repairs: DashMap<(String, TreeKind), PendingRepair>,
    /// The repair walk this node serves last for each (requester,
    /// model_id, kind). A newer ask replaces the walk in flight: the
    /// requester drops the pages of an older session, so the older
    /// walk ends before its next page (`ServingRepair`).
    serving_repairs: DashMap<(String, String, TreeKind), u64>,
    /// Source of the walk ids in `serving_repairs`.
    repair_walks: AtomicU64,
    node_name: String,
    /// Keeps the drain registration alive; dropping it unregisters
    /// from the mesh. `OnceLock` guards against a second `start`.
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

/// The fragments of one stream event reassembled into one buffer and
/// decoded as a `T`; a payload that does not decode goes to `on_error` (the
/// caller's one warning) and is dropped.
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

/// A value encoded for one stream event; a value that does not encode goes
/// to `on_error` (the caller's one warning) and is not sent.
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
    /// Build an adapter wrapping the `td:` broadcast namespace
    /// (tenant deltas), the `tree:req:` targeted namespace
    /// (repair requests), the local tree handle, peer list, and
    /// the local node name. Panics if either namespace prefix is
    /// wrong so a mis-wired caller fails loudly at startup instead
    /// of fanning entries into the wrong stream.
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
            pending_repairs: DashMap::new(),
            serving_repairs: DashMap::new(),
            repair_walks: AtomicU64::new(0),
            node_name,
            drain_handle: OnceLock::new(),
        })
    }

    /// Register the drain callback and start the inbound task. Call
    /// once per adapter — a second call panics via the mesh's
    /// one-drain-per-prefix invariant.
    pub fn start(self: &Arc<Self>) {
        // `Weak` avoids the `TreeSyncAdapter → DrainHandle →
        // DrainRegistry → drain closure → TreeSyncAdapter` strong
        // cycle that would leak the drain registration past adapter
        // drop. If upgrade fails, return an empty batch; the mesh
        // tears down the `DrainHandle` on its own `Drop`.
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
            |this, source_peer, model_id, fragments| {
                this.handle_incoming_batch_from(source_peer, model_id, fragments);
            },
        );

        // Responder side of the repair protocol: subscribe to
        // `tree:req:`, dispatch each request to a bounded per-
        // session task that pages the local tree out via
        // `tree:page:` to the requester.
        self.subscribe(
            &self.tree_repair_requests,
            REPAIR_REQUEST_PREFIX,
            REPAIR_REQUEST_PREFIX,
            |key| key.strip_prefix(REPAIR_REQUEST_PREFIX),
            |this, _, _, fragments| this.handle_incoming_repair_request(fragments),
        );

        // Receiver side of the repair protocol: subscribe to
        // `tree:page:`, decode each page, dedupe + apply via
        // `TreeHandle::apply_repair_page`, and clean up the
        // outstanding session on the terminal page.
        self.subscribe(
            &self.tree_repair_pages,
            REPAIR_PAGE_PREFIX,
            REPAIR_PAGE_PREFIX,
            |key| key.strip_prefix(REPAIR_PAGE_PREFIX),
            |this, _, _, fragments| this.handle_incoming_repair_page(fragments),
        );

        // Periodic retry/timeout scan: reissues stale repair
        // sessions with a fresh session_id and the
        // last-contiguous-applied cursor. Sessions exceeding
        // `TREE_REPAIR_MAX_RETRIES` are dropped from
        // `outstanding_repairs` so the next unknown-hash delta
        // can restart from scratch.
        let retry_owner = Arc::downgrade(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "periodic scan ends automatically when the adapter is dropped (Weak upgrade fails); no handle needed"
        )]
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(TREE_REPAIR_RETRY_SCAN_INTERVAL);
            // Skip the immediate first tick — no progress to scan
            // for in the first millisecond after start().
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

    /// One namespace's subscription loop, spawned once per namespace.
    /// Each event's key is read by `key_rest` (what follows the namespace
    /// prefix; `None` for a key of an unexpected shape, which is logged and
    /// skipped); a value goes to `handle` with that rest; a tombstone is
    /// logged (no namespace emits one today, the subscription API is shared
    /// with the CRDTs). `label` names the subscription in its lifecycle
    /// lines. The task holds the adapter weakly, so a late channel close
    /// cannot strand the adapter alive: it ends on the first failed upgrade
    /// or when the mesh KV drops and closes the channel.
    fn subscribe(
        self: &Arc<Self>,
        namespace: &StreamNamespace,
        prefix: &'static str,
        label: &'static str,
        key_rest: fn(&str) -> Option<&str>,
        handle: fn(&Arc<Self>, Option<&str>, &str, &[Bytes]),
    ) {
        let owner = Arc::downgrade(self);
        let mut sub = namespace.subscribe_with_sender("");
        #[expect(
            clippy::disallowed_methods,
            reason = "subscription task ends automatically when the mesh KV drops and closes the channel; no handle needed"
        )]
        tokio::spawn(async move {
            while let Some((source_peer, key, value)) = sub.receiver.recv().await {
                let Some(this) = owner.upgrade() else {
                    debug!("TreeSyncAdapter dropped, exiting {label} subscription");
                    break;
                };
                let Some(rest) = key_rest(&key) else {
                    warn!(key, "{prefix} subscription yielded unexpected key shape");
                    continue;
                };
                match value {
                    Some(fragments) => handle(&this, source_peer.as_deref(), rest, &fragments),
                    None => {
                        debug!(key, "unexpected {prefix} tombstone event");
                    }
                }
            }
            debug!("TreeSyncAdapter {label} subscription closed");
        });
    }

    /// Buffer a local tree insert for the next gossip round. Hot
    /// path — keep it cheap; the drain does the serialisation. The
    /// model's buffer exists on every insert after its first of a
    /// round, so the lookup borrows the id and the owned key is
    /// built only when the buffer is missing: the model's first
    /// insert since the last drain (a hit holds the shard through
    /// the push, so a drain cannot take the buffer out under it).
    /// `delta.node_hash` must be non-zero: 0 is
    /// [`kv_index::GLOBAL_EVICTION_HASH`] (producers remap 0→1 to
    /// keep the space disjoint).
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

    /// Test-only view onto the outbound buffer so integration tests
    /// outside this file can assert that a producer hook fired without
    /// having to wait a full gossip tick for drain.
    #[cfg(test)]
    pub(crate) fn pending_delta_count_for_test(&self, model_id: &str) -> usize {
        self.pending_deltas
            .get(model_id)
            .map(|d| d.len())
            .unwrap_or(0)
    }

    /// Collect each model's buffer into one `td:{model_id}` stream
    /// entry. Called once per gossip round. Iterate→collect→remove
    /// avoids the deadlock DashMap hits on iterate-and-mutate.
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
                    // Should be unreachable for this schema; drop
                    // the batch rather than re-enter next round.
                    warn!(model_id, %err, "failed to serialize tenant deltas");
                }
            }
        }
        entries
    }

    /// Test helper: process an inbound `td:` batch without sender attribution.
    #[cfg(test)]
    fn handle_incoming_batch(&self, model_id: &str, fragments: &[Bytes]) {
        self.handle_incoming_batch_from(None, model_id, fragments);
    }

    /// Decode an inbound `td:` batch attributed to `source_peer`, applying known
    /// hashes immediately and requesting targeted repair for unknown hashes.
    fn handle_incoming_batch_from(
        &self,
        source_peer: Option<&str>,
        model_id: &str,
        fragments: &[Bytes],
    ) {
        let Some(batch) = decode::<Vec<TreeDelta>>(fragments, |err| {
            warn!(model_id, %err, "failed to decode tenant-delta batch");
        }) else {
            return;
        };
        debug!(
            model_id,
            source_peer = source_peer.unwrap_or(""),
            count = batch.len(),
            "remote tenant-delta batch received"
        );
        let mut unknown_string: Vec<u64> = Vec::new();
        let mut unknown_token: Vec<u64> = Vec::new();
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
                let bucket = match delta.tree_kind {
                    TreeKind::String => &mut unknown_string,
                    TreeKind::Token => &mut unknown_token,
                };
                if !bucket.contains(&delta.node_hash) {
                    bucket.push(delta.node_hash);
                }
            }
        }
        if !unknown_string.is_empty() {
            self.request_repair_for_unknown_hashes(
                model_id,
                TreeKind::String,
                unknown_string,
                source_peer,
            );
        }
        if !unknown_token.is_empty() {
            self.request_repair_for_unknown_hashes(
                model_id,
                TreeKind::Token,
                unknown_token,
                source_peer,
            );
        }
    }

    /// Decode an incoming `tree:req:` payload and dispatch a
    /// per-session paging task, which replaces the walk in flight
    /// for the same requester and tree. Mismatched `target_peer_id`
    /// is dropped silently — targeted routing should already filter,
    /// but defense-in-depth against future routing changes.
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

        // CPU-bound: tree walk + bincode-serialize multi-MB
        // pages. Park it on the blocking pool so a busy responder
        // doesn't starve tokio worker threads. Bounded by stream
        // length; loss on shutdown is fine (the requester retries
        // or times out via d-2c session cleanup).
        let serving = ServingRepair::admit(self, &request);
        tokio::task::spawn_blocking(move || {
            serving
                .adapter
                .respond_to_repair_request(request, || serving.holds_key());
        });
    }

    /// Walk the local tree for the requested model+kind, chunk
    /// it into byte-capped pages, and publish each page to the
    /// requester. Emits at least one page (an empty `is_last=true`
    /// page if the tree is missing or empty) so the requester sees
    /// an ACK and d-2c session-cleanup has a clean signal, unless
    /// a newer ask of the same requester for the same tree replaced
    /// this walk: `holds_key` is read before the tree is opened,
    /// inside the skip of the start cursor and before each page,
    /// and where it reads false the walk ends, since the requester
    /// drops the pages of an older session.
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
        let start_skip = decode_cursor(request.cursor.as_deref());
        let targeted = match &request.reason {
            RepairReason::UnknownHash(h) if *h != 0 => self.tree.lookup_repair_entries(
                &request.model_id,
                request.tree_kind,
                std::slice::from_ref(h),
            ),
            RepairReason::UnknownHashes(hashes) if !hashes.is_empty() => self
                .tree
                .lookup_repair_entries(&request.model_id, request.tree_kind, hashes),
            RepairReason::UnknownHash(_)
            | RepairReason::UnknownHashes(_)
            | RepairReason::FullSync => Vec::new(),
        };

        let stream: Box<dyn Iterator<Item = RepairEntry> + Send> =
            if !targeted.is_empty() && (start_skip as usize) < targeted.len() {
                Box::new(targeted.into_iter())
            } else {
                self.tree
                    .open_repair_stream(&request.model_id, request.tree_kind)
                    .unwrap_or_else(|| Box::new(std::iter::empty()))
            };

        let window_byte_cap = (self.tree_repair_pages.max_buffer_bytes() / 2)
            .clamp(TREE_REPAIR_PAGE_BYTE_CAP, TREE_REPAIR_WINDOW_MAX_BYTES);
        let mut pager = PagingIter::new(
            stream,
            request.session_id,
            request.model_id.clone(),
            request.tree_kind,
            TREE_REPAIR_PAGE_BYTE_CAP,
            start_skip,
            &holds_key,
        )
        .with_window(TREE_REPAIR_WINDOW_MAX_PAGES, window_byte_cap);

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

    /// Choose an ALIVE peer to send a repair request to. Prefers `preferred`
    /// (the delta producer or current window responder) when present and alive,
    /// avoids `avoid` (the previous failed target) on retry when alternatives
    /// exist, and falls back to a random alive peer otherwise.
    fn pick_repair_peer(&self, preferred: Option<&str>, avoid: Option<&str>) -> Option<String> {
        let mut alive = self.peers.alive_peers();
        if let Some(pref) = preferred.filter(|p| !p.is_empty() && *p != self.node_name) {
            if alive.iter().any(|peer| peer == pref) {
                return Some(pref.to_owned());
            }
        }
        if let Some(prev) = avoid {
            let mut others = alive.clone();
            others.retain(|peer| peer != prev);
            if !others.is_empty() {
                alive = others;
            }
        }
        alive.choose(&mut rand::rng()).cloned()
    }

    /// Issue a `tree:req:{session_id}` repair request for a batch of unknown
    /// hashes, preferring the peer that produced the `td:` batch. When a
    /// repair session is already in flight for `(model_id, tree_kind)`, queues
    /// the new hashes in `pending_repairs` (bounded by
    /// `MAX_TARGETED_REPAIR_HASHES`, escalating to [`RepairReason::FullSync`]
    /// on overflow) so steady-state turns arriving mid-repair are not dropped.
    fn request_repair_for_unknown_hashes(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        hashes: Vec<u64>,
        source_peer: Option<&str>,
    ) {
        let key = (model_id.to_string(), tree_kind);
        if self.outstanding_repairs.contains_key(&key) {
            trace!(
                model_id,
                kind = ?tree_kind,
                count = hashes.len(),
                "repair already in flight, queuing unknown hashes for follow-up",
            );
            self.pending_repairs
                .entry(key)
                .or_default()
                .push(&hashes, source_peer);
            return;
        }

        let reason = RepairReason::from_unknown_hashes(hashes);
        self.start_repair_session(key, reason, source_peer);
    }

    /// Encode a [`TreeRepairRequest`] for `key` addressed to `target`, logging
    /// a single warning and returning `None` if serialization fails.
    fn encode_repair_request(
        &self,
        session_id: Uuid,
        target: &str,
        key: &(String, TreeKind),
        cursor: Option<Vec<u8>>,
        reason: RepairReason,
        label: &str,
    ) -> Option<Bytes> {
        let request = TreeRepairRequest {
            session_id,
            requester_peer_id: self.node_name.clone(),
            target_peer_id: target.to_owned(),
            model_id: key.0.clone(),
            tree_kind: key.1,
            cursor,
            reason,
        };
        encode(&request, |err| {
            warn!(model_id = %key.0, %err, "failed to serialize {label}");
        })
    }

    /// Publish an encoded repair request for `session_id` to `target`.
    fn publish_repair_request(&self, target: &str, session_id: Uuid, bytes: Bytes) {
        let stream_key = format!("{REPAIR_REQUEST_PREFIX}{session_id}");
        self.tree_repair_requests
            .publish_to(target, &stream_key, bytes);
    }

    /// Start a new repair session for `key` with `reason`, preferring
    /// `preferred_peer` when alive.
    fn start_repair_session(
        &self,
        key: (String, TreeKind),
        reason: RepairReason,
        preferred_peer: Option<&str>,
    ) {
        let Some(target) = self.pick_repair_peer(preferred_peer, None) else {
            warn!(
                model_id = %key.0,
                kind = ?key.1,
                "no alive peers to request repair from; will retry on next unknown delta",
            );
            return;
        };

        let session_id = Uuid::now_v7();
        let Some(bytes) = self.encode_repair_request(
            session_id,
            &target,
            &key,
            None,
            reason.clone(),
            "tree repair request",
        ) else {
            return;
        };

        self.publish_repair_request(&target, session_id, bytes);

        // Record the in-flight session AFTER publish so a publish
        // that panics on a programming error doesn't leave a
        // ghost entry blocking future requests.
        self.outstanding_repairs.insert(
            key.clone(),
            RepairProgress::with_request(session_id, target.clone(), Instant::now(), None, reason),
        );

        debug!(
            model_id = %key.0,
            kind = ?key.1,
            target = %target,
            %session_id,
            "sent tree repair request",
        );
    }

    /// Advance a completed multi-window repair to its next cursor window
    /// without resetting progress or burning the retry budget.
    fn advance_repair_window(
        &self,
        key: &(String, TreeKind),
        completed_session_id: Uuid,
        prev_target: &str,
        reason: RepairReason,
        next_cursor: Vec<u8>,
    ) {
        let Some(target) = self.pick_repair_peer(Some(prev_target), None) else {
            debug!(
                model_id = %key.0,
                kind = ?key.1,
                "no alive peer for next repair window; leaving session for retry scan",
            );
            return;
        };

        let next_reason = reason.for_continuation();
        let new_session_id = Uuid::now_v7();
        let Some(bytes) = self.encode_repair_request(
            new_session_id,
            &target,
            key,
            Some(next_cursor.clone()),
            next_reason.clone(),
            "continuation repair request",
        ) else {
            return;
        };

        let now = Instant::now();
        let advanced = self
            .outstanding_repairs
            .get_mut(key)
            .is_some_and(|mut progress| {
                if progress.session_id != completed_session_id {
                    return false;
                }
                *progress = RepairProgress::with_request(
                    new_session_id,
                    target.clone(),
                    now,
                    Some(next_cursor),
                    next_reason,
                );
                true
            });

        if advanced {
            self.publish_repair_request(&target, new_session_id, bytes);
            debug!(
                model_id = %key.0,
                kind = ?key.1,
                target = %target,
                new_session_id = %new_session_id,
                "requested next tree repair window",
            );
        }
    }

    /// If unknown hashes arrived while a repair session was in flight, pop the
    /// next queued origin batch and start a follow-up repair session for it.
    fn flush_pending_repair(&self, key: &(String, TreeKind)) {
        let next = self.pending_repairs.get_mut(key).map(|mut pending| {
            let item = pending.pop_next();
            let empty = pending.is_empty();
            (item, empty)
        });
        let Some((item, empty)) = next else {
            return;
        };
        if empty {
            self.pending_repairs
                .remove_if(key, |_, pending| pending.is_empty());
        }
        let Some((reason, source_peer)) = item else {
            return;
        };
        if !self.outstanding_repairs.contains_key(key) {
            self.start_repair_session(key.clone(), reason, source_peer.as_deref());
        }
    }

    /// Decode an incoming `tree:page:` payload, validate it
    /// against the in-flight session, dedupe by `page_index`,
    /// apply via [`TreeHandle::apply_repair_page`], and clean up
    /// on terminal page. Stale pages (no matching session, or
    /// session_id / target peer mismatch) are dropped at debug
    /// level — the wire layer does not provide authenticated
    /// sender identity, so the (session_id, target_peer_id) tuple
    /// stored at request time is the strongest defense available
    /// against a delayed retry response from a different peer
    /// stomping on a fresh session.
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
        let continuation = if is_complete {
            entry
                .terminal_next_cursor()
                .map(|cursor| (entry.target_peer_id.clone(), entry.reason.clone(), cursor))
        } else {
            None
        };

        debug!(
            model_id = %page.model_id,
            kind = ?page.tree_kind,
            session_id = %page.session_id,
            page_index = page.page_index,
            entries_in_page = page.entries.len(),
            entries_applied = applied,
            is_last,
            is_complete,
            has_more_windows = continuation.is_some(),
            "applied tree:page:",
        );

        // Drop the entry guard before mutating the map, otherwise
        // `remove()` would deadlock on the held shard write lock.
        drop(entry);

        if is_complete {
            if let Some((prev_target, reason, next_cursor)) = continuation {
                self.advance_repair_window(
                    &key,
                    page.session_id,
                    &prev_target,
                    reason,
                    next_cursor,
                );
            } else if self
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
                self.flush_pending_repair(&key);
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

    /// Scan `outstanding_repairs` for sessions older than
    /// `retry_timeout` and reissue them (up to `max_retries`).
    /// Reissued requests get a fresh `session_id` and carry the
    /// last contiguous-applied cursor. Sessions exceeding the
    /// retry budget are removed from `outstanding_repairs` with
    /// an `error!` log; the next unknown-hash delta restarts
    /// from scratch.
    ///
    /// Called periodically by the spawned retry task; tests
    /// invoke it directly with synthetic timestamps.
    fn scan_for_retries(&self, now: Instant, retry_timeout: Duration, max_retries: u32) {
        // Snapshot keys that look stale to avoid holding shard
        // locks across publish_to / new RepairProgress creation.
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
            let (
                session_id,
                cursor,
                retry_count,
                prev_target,
                started_at,
                last_activity_at,
                reason,
            ) = match self.outstanding_repairs.get(&key) {
                Some(p) => (
                    p.session_id,
                    p.resume_cursor(),
                    p.retry_count,
                    p.target_peer_id.clone(),
                    p.started_at,
                    p.last_activity_at,
                    p.reason.clone(),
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
                    self.pending_repairs.remove(&key);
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

            // Prefer a different peer on retry; fall back to the
            // full alive set if `prev_target` was the only peer.
            let Some(target) = self.pick_repair_peer(None, Some(&prev_target)) else {
                debug!(
                    model_id = %key.0,
                    kind = ?key.1,
                    "no alive peers to retry repair request; will re-check next scan",
                );
                continue;
            };

            let retry_reason = if cursor.is_some() {
                reason.for_continuation()
            } else {
                reason
            };
            let new_session_id = Uuid::now_v7();
            let Some(bytes) = self.encode_repair_request(
                new_session_id,
                &target,
                &key,
                cursor.clone(),
                retry_reason.clone(),
                "retry repair request",
            ) else {
                continue;
            };
            // Replace progress only if the same stale session is
            // still current, and publish the retry only where the
            // replace took. If a page made progress or completion
            // won the race after our snapshot, no retry goes out:
            // a retry to the peer serving the live session would
            // replace the walk that session reads.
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
                        base_cursor: cursor,
                        reason: retry_reason,
                        applied: BTreeMap::new(),
                        terminal_page_index: None,
                    };
                    true
                });

            if replaced {
                self.publish_repair_request(&target, new_session_id, bytes);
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

/// The walk a repair ask admits: it takes the key of its requester and
/// tree in the `serving_repairs` map of the adapter, replacing the walk
/// in flight, and gives the key up when it ends, fails or never runs.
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

    /// Whether this walk still holds its key: no newer ask of its
    /// requester for its tree replaced it.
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
