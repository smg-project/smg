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
    collections::{BTreeMap, HashSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use dashmap::{mapref::entry::Entry, DashMap};
use kv_index::TenantId;
use parking_lot::Mutex;
use rand::seq::IndexedRandom;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use smg_mesh::{DrainHandle, StreamNamespace, MAX_STREAM_CHUNK_BYTES};
use smg_worker::identity::endpoint::Endpoint;
use tracing::{debug, error, trace, warn};
use uuid::Uuid;

use crate::policies::{normalize_model_key, TreeHandle, TreeKind, TreeSeedState};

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

/// Why a node is asking for repair. Carried on the wire so the
/// responder can log/diagnose; doesn't change the response shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RepairReason {
    /// Inbound `TreeDelta` referenced a hash this node didn't know.
    UnknownHash(u64),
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
/// keyed `tree:page:{session_id}:{page_index}`. `next_cursor`
/// is `None` iff `is_last`; resumed requests echo the cursor
/// back in [`TreeRepairRequest::cursor`] so the responder skips
/// already-shipped entries.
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
    /// Policy-instance token backing this stream (`0` for unbound/mock handles).
    policy_id: u64,
    /// Fresh per-process identifier of the responder adapter (`0` when unbound).
    responder_instance_id: u64,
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
            policy_id: 0,
            responder_instance_id: 0,
            page_index: 0,
            finished: replaced,
        }
    }

    fn with_binding(mut self, policy_id: u64, responder_instance_id: u64) -> Self {
        self.policy_id = policy_id;
        self.responder_instance_id = if policy_id == 0 {
            0
        } else {
            responder_instance_id
        };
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

        let is_last = !hit_budget;
        let next_cursor = if is_last {
            None
        } else {
            // u64 / 5-tuple of u64 always bincode-serialize; if it ever
            // didn't, an empty cursor decodes back to 0 ("start over") —
            // safe best-effort fallback rather than a panic.
            Some(encode_cursor(
                self.cumulative_consumed,
                self.policy_id,
                self.responder_instance_id,
            ))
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

/// The serialized size of `entry`: the measure of a page budget.
fn repair_entry_size(entry: &RepairEntry) -> usize {
    bincode::serialized_size(entry).unwrap_or(REPAIR_ENTRY_HARD_CEILING as u64) as usize
}

/// Magic tag identifying a policy-bound repair cursor (`"SMGCURS1"`).
const BOUND_CURSOR_MAGIC: u64 = 0x534d_4743_5552_5331;

/// Encode a resume cursor. Bound streams pack a 40B `(0, magic, responder_id, policy_id, skip)`
/// tuple whose leading zero forces legacy responders to restart cleanly at `0`.
fn encode_cursor(skip: u64, policy_id: u64, responder_id: u64) -> Vec<u8> {
    if policy_id == 0 {
        bincode::serialize(&skip).unwrap_or_default()
    } else {
        let bound = (0u64, BOUND_CURSOR_MAGIC, responder_id, policy_id, skip);
        bincode::serialize(&bound).unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodedCursor {
    Fresh,
    LegacySkip(u64),
    Bound(u64, u64),
}

fn decode_cursor(cursor: Option<&[u8]>, local_responder_instance_id: u64) -> DecodedCursor {
    let Some(bytes) = cursor else {
        return DecodedCursor::Fresh;
    };
    if bytes.len() == 40 {
        return match bincode::deserialize::<(u64, u64, u64, u64, u64)>(bytes) {
            Ok((0, BOUND_CURSOR_MAGIC, rid, pid, skip))
                if rid == local_responder_instance_id && pid != 0 =>
            {
                DecodedCursor::Bound(skip, pid)
            }
            _ => DecodedCursor::Fresh,
        };
    }
    if bytes.len() == 8 {
        if let Ok(skip) = bincode::deserialize::<u64>(bytes) {
            if skip > 0 {
                return DecodedCursor::LegacySkip(skip);
            }
        }
    }
    DecodedCursor::Fresh
}

/// Cap on unknown-hash deltas coalesced per `(model_id, tree_kind)` while repair is in flight.
const MAX_COALESCED_DELTAS_PER_REPAIR: usize = 256;

/// Max follow-up repair hops a coalesced miss may trigger (covers Encode/Prefill/Decode roles).
const MAX_COALESCED_REPLAY_HOPS: u8 = 3;

#[derive(Clone)]
struct CoalescedDelta {
    delta: TreeDelta,
    replay_hops: u8,
    revision: u64,
    seq: u64,
}

impl CoalescedDelta {
    fn refresh(&mut self, next_seq: &mut u64) {
        self.replay_hops = 0;
        self.seq = *next_seq;
        *next_seq = next_seq.wrapping_add(1);
    }
}

type CoalescedKey = (u64, String, u64);

/// Per-session bookkeeping for an in-flight repair request.
/// Stored in `outstanding_repairs[(model_id, tree_kind)]` —
/// at most one session per (model_id, tree_kind) at a time
/// (subsequent unknown-hash triggers coalesce into the active
/// session and replay once it finishes).
struct RepairProgress {
    session_id: Uuid,
    target_peer_id: String,
    /// Time the *current* request was issued. Reset on retry.
    started_at: Instant,
    /// Time the current session last made receiver-side progress.
    last_activity_at: Instant,
    /// Number of times this `(model_id, tree_kind)` session has been retried.
    retry_count: u32,
    /// Applied pages keyed by index -> `next_cursor` for contiguous-prefix retry.
    applied: BTreeMap<u32, Option<Vec<u8>>>,
    /// Terminal page index once observed; completion requires contiguous `0..=terminal`.
    terminal_page_index: Option<u32>,
    /// Trigger hash carried across retries so responders pick the matching policy.
    trigger_hash: u64,
    /// Unknown-hash deltas buffered while this repair is in flight, replayed on completion.
    coalesced_deltas: Vec<CoalescedDelta>,
    /// `node_hash` index into `coalesced_deltas` for O(1) page-arrival checks.
    coalesced_hashes: HashSet<u64>,
    /// Monotonic admission counter preserving scheduling age across duplicate deltas.
    next_coalesced_seq: u64,
    /// True while terminal page application and coalesced replay are draining this slot.
    completing: bool,
    /// Bounded overflow admitted while `completing` is true and `coalesced_deltas` is at cap,
    /// drained back into `coalesced_deltas` at terminal handoff without blocking `td:`.
    completing_overflow: Vec<CoalescedDelta>,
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
            trigger_hash: 0,
            coalesced_deltas: Vec::new(),
            coalesced_hashes: HashSet::new(),
            next_coalesced_seq: 0,
            completing: false,
            completing_overflow: Vec::new(),
        }
    }

    fn with_trigger_hash(
        session_id: Uuid,
        target_peer_id: String,
        now: Instant,
        hash: u64,
    ) -> Self {
        let mut p = Self::new(session_id, target_peer_id, now);
        p.trigger_hash = hash;
        p
    }

    fn with_trigger_delta(
        session_id: Uuid,
        target_peer_id: String,
        now: Instant,
        delta: &TreeDelta,
    ) -> Self {
        let mut progress =
            Self::with_trigger_hash(session_id, target_peer_id, now, delta.node_hash);
        progress.push_coalesced_delta(delta);
        progress
    }

    fn push_coalesced_delta(&mut self, delta: &TreeDelta) -> bool {
        let same_pair = |q: &&mut CoalescedDelta| {
            q.delta.node_hash == delta.node_hash && q.delta.worker_url == delta.worker_url
        };
        if let Some(existing) = self.coalesced_deltas.iter_mut().find(same_pair) {
            existing.revision = existing.revision.wrapping_add(1);
            return true;
        }
        let target_buf = if self.coalesced_deltas.len() < MAX_COALESCED_DELTAS_PER_REPAIR {
            self.coalesced_hashes.insert(delta.node_hash);
            &mut self.coalesced_deltas
        } else if self.completing {
            if let Some(existing) = self.completing_overflow.iter_mut().find(same_pair) {
                existing.revision = existing.revision.wrapping_add(1);
                return true;
            }
            if self.completing_overflow.len() >= MAX_COALESCED_DELTAS_PER_REPAIR {
                return false;
            }
            &mut self.completing_overflow
        } else {
            return false;
        };
        let seq = self.next_coalesced_seq;
        self.next_coalesced_seq = seq.wrapping_add(1);
        target_buf.push(CoalescedDelta {
            delta: delta.clone(),
            replay_hops: 0,
            revision: 0,
            seq,
        });
        true
    }

    fn retain_coalesced_deltas(&mut self, mut keep: impl FnMut(&mut CoalescedDelta) -> bool) {
        let before = self.coalesced_deltas.len();
        self.coalesced_deltas.retain_mut(|queued| keep(queued));
        if self.coalesced_deltas.len() != before {
            self.coalesced_hashes.clear();
            self.coalesced_hashes
                .extend(self.coalesced_deltas.iter().map(|q| q.delta.node_hash));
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

    fn is_contiguously_complete(&self) -> bool {
        let Some(last_page_index) = self.terminal_page_index else {
            return false;
        };
        (0..=last_page_index).all(|idx| self.applied.contains_key(&idx))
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
    /// The repair walk this node serves last for each (requester,
    /// model_id, kind). A newer ask replaces the walk in flight: the
    /// requester drops the pages of an older session, so the older
    /// walk ends before its next page (`ServingRepair`).
    serving_repairs: DashMap<(String, String, TreeKind), u64>,
    /// Source of the walk ids in `serving_repairs`.
    repair_walks: AtomicU64,
    /// Fresh non-zero per-instance identifier included in bound repair cursors
    /// so a restarted responder process (even with the same pod/node name)
    /// never accepts a cursor issued by an earlier run.
    responder_instance_id: u64,
    /// Serializes worker purges against repair-page application and
    /// buffered-delta replay so neither a pre-purge snapshot nor a
    /// concurrently completing repair can resurrect a removed worker.
    replay_purge_lock: Mutex<()>,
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
            serving_repairs: DashMap::new(),
            repair_walks: AtomicU64::new(0),
            responder_instance_id: match rand::random::<u64>() {
                0 => 1,
                id => id,
            },
            replay_purge_lock: Mutex::new(()),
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
            |this, model_id, fragments| this.handle_incoming_batch(model_id, fragments),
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
            |this, _, fragments| this.handle_incoming_repair_request(fragments),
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
            |this, _, fragments| this.handle_incoming_repair_page(fragments),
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
            } else if matches!(
                self.tree.tree_seed_state(model_id, delta.tree_kind),
                TreeSeedState::NoPolicy
            ) {
                trace!(
                    model_id,
                    kind = ?delta.tree_kind,
                    hash = delta.node_hash,
                    "skipping repair request without local prefix-tree policy",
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
                self.request_repair_for_unknown_hash(model_id, delta);
            }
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
        let requested_hash = match request.reason {
            RepairReason::UnknownHash(node_hash) => (node_hash != 0).then_some(node_hash),
        };
        let open = |pid| {
            self.tree.open_repair_stream_bound(
                &request.model_id,
                request.tree_kind,
                pid,
                requested_hash,
            )
        };
        let (policy_id, stream, start_skip) =
            match decode_cursor(request.cursor.as_deref(), self.responder_instance_id) {
                DecodedCursor::Bound(skip, target_pid) => open(Some(target_pid))
                    .map(|(pid, stream)| (pid, stream, skip))
                    .or_else(|| open(None).map(|(pid, stream)| (pid, stream, 0))),
                DecodedCursor::LegacySkip(skip) => {
                    open(None).map(|(pid, stream)| (pid, stream, if pid == 0 { skip } else { 0 }))
                }
                DecodedCursor::Fresh => open(None).map(|(pid, stream)| (pid, stream, 0)),
            }
            .unwrap_or_else(|| (0, Box::new(std::iter::empty()), 0));

        let mut pager = PagingIter::new(
            stream,
            request.session_id,
            request.model_id.clone(),
            request.tree_kind,
            TREE_REPAIR_PAGE_BYTE_CAP,
            start_skip,
            &holds_key,
        )
        .with_binding(policy_id, self.responder_instance_id);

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

    /// Serialize worker removal from local trees against repair-page
    /// application and buffered-delta replay, stripping any buffered deltas
    /// matching `matches_worker` for `model_id` (or all models when `None`)
    /// before running `remove_from_trees`.
    pub fn with_repair_purge_guard<R>(
        &self,
        model_id: Option<&str>,
        matches_worker: impl Fn(&str) -> bool,
        remove_from_trees: impl FnOnce() -> R,
    ) -> R {
        let _guard = self.replay_purge_lock.lock();
        self.strip_buffered_workers(model_id, matches_worker);
        remove_from_trees()
    }

    fn strip_buffered_workers(
        &self,
        model_id: Option<&str>,
        matches_worker: impl Fn(&str) -> bool,
    ) {
        if self.outstanding_repairs.is_empty() {
            return;
        }
        let model_key = model_id.map(normalize_model_key);
        for mut entry in self.outstanding_repairs.iter_mut() {
            if model_key.is_none_or(|m| normalize_model_key(&entry.key().0) == m) {
                entry
                    .value_mut()
                    .retain_coalesced_deltas(|queued| !matches_worker(&queued.delta.worker_url));
            }
        }
    }

    fn replay_coalesced_snapshot(
        &self,
        model_id: &str,
        deltas: Vec<CoalescedDelta>,
    ) -> (Vec<CoalescedKey>, Vec<CoalescedKey>) {
        let (mut applied, mut missed) = (Vec::new(), Vec::new());
        for q in deltas {
            let k = (q.delta.node_hash, q.delta.worker_url, q.revision);
            if self
                .tree
                .apply_known_remote_insert(model_id, q.delta.tree_kind, k.0, &k.1)
            {
                applied.push(k);
            } else {
                missed.push(k);
            }
        }
        (applied, missed)
    }

    /// Issue a `tree:req:` repair for an unknown hash, coalescing in-flight
    /// misses per `(model_id, tree_kind)` for completion replay.
    fn request_repair_for_unknown_hash(&self, model_id: &str, delta: &TreeDelta) {
        let tree_kind = delta.tree_kind;
        let node_hash = delta.node_hash;
        let log_coalesce = |queued: bool, msg: &'static str| {
            if queued {
                trace!(model_id, kind = ?tree_kind, hash = node_hash, "{msg}");
            } else {
                debug!(
                    model_id,
                    kind = ?tree_kind,
                    hash = node_hash,
                    "coalescing queue full; dropping unknown-hash trigger",
                );
            }
        };
        let key = (model_id.to_string(), tree_kind);
        if let Some(mut progress) = self.outstanding_repairs.get_mut(&key) {
            log_coalesce(
                progress.push_coalesced_delta(delta),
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

        // Schema is fixed-shape — should be unreachable.
        let Some(bytes) = encode(&request, |err| {
            warn!(model_id, %err, "failed to serialize tree repair request");
        }) else {
            return;
        };

        // Claim the `(model_id, tree_kind)` slot before publishing so concurrent
        // tasks cannot overwrite each other's buffered deltas (including the
        // initiating delta in case the responder only holds a sibling policy).
        match self.outstanding_repairs.entry(key) {
            Entry::Occupied(mut occupied) => {
                log_coalesce(
                    occupied.get_mut().push_coalesced_delta(delta),
                    "repair started concurrently, coalescing unknown-hash trigger",
                );
                return;
            }
            Entry::Vacant(vacant) => {
                vacant.insert(RepairProgress::with_trigger_delta(
                    request.session_id,
                    target.clone(),
                    Instant::now(),
                    delta,
                ));
            }
        }

        let stream_key = format!("{REPAIR_REQUEST_PREFIX}{}", request.session_id);
        self.tree_repair_requests
            .publish_to(target, &stream_key, bytes);

        debug!(
            model_id,
            kind = ?tree_kind,
            hash = node_hash,
            target = %target,
            session_id = %request.session_id,
            "sent tree repair request",
        );
    }

    /// Decode an incoming `tree:page:`, validate against `(session_id, model_id, tree_kind)`,
    /// dedupe by `page_index`, and apply/complete under `replay_purge_lock`.
    fn handle_incoming_repair_page(&self, fragments: &[Bytes]) {
        let Some(page) = decode::<TreeRepairPage>(fragments, |err| {
            warn!(%err, "failed to decode TreeRepairPage");
        }) else {
            return;
        };

        // Serialize page application, alias promotion, and coalesced replay against worker purges.
        let mut purge_guard = Some(self.replay_purge_lock.lock());
        let key = (page.model_id.clone(), page.tree_kind);
        let (token_promotions, is_complete, trigger_hash) = {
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

            let token_promotions = collect_matched_page_promotions(&page, &entry);
            entry
                .applied
                .insert(page.page_index, page.next_cursor.clone());
            entry.last_activity_at = Instant::now();
            if page.is_last {
                entry.terminal_page_index = Some(page.page_index);
            }
            let done = entry.is_contiguously_complete();
            if done {
                entry.completing = true;
            }
            (token_promotions, done, entry.trigger_hash)
        };

        let applied = self.tree.apply_repair_page(&page);
        let has_promotions = !token_promotions.is_empty();
        for (hash, tokens) in token_promotions {
            self.tree
                .promote_remote_alias(&page.model_id, page.tree_kind, tokens, hash);
        }

        debug!(
            model_id = %page.model_id,
            kind = ?page.tree_kind,
            session_id = %page.session_id,
            page_index = page.page_index,
            entries_in_page = page.entries.len(),
            entries_applied = applied,
            is_last = page.is_last,
            is_complete,
            "applied tree:page:",
        );

        let replay_snapshot = if is_complete || applied > 0 || has_promotions {
            self.outstanding_repairs
                .get(&key)
                .filter(|e| e.session_id == page.session_id)
                .map(|e| e.coalesced_deltas.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        if is_complete {
            let coalesced = replay_snapshot.len();
            debug!(model_id = %page.model_id, kind = ?page.tree_kind, session_id = %page.session_id, coalesced, "repair session complete");
            let (applied_keys, missed_keys) =
                self.replay_coalesced_snapshot(&page.model_id, replay_snapshot);
            let has_policy = !matches!(
                self.tree.tree_seed_state(&page.model_id, page.tree_kind),
                TreeSeedState::NoPolicy
            );
            let target = has_policy
                .then(|| self.peers.alive_peers())
                .and_then(|alive| alive.choose(&mut rand::rng()).cloned());

            let (mut follow_up, mut no_peers_hash) = (None, None);
            if let Entry::Occupied(mut occ) = self.outstanding_repairs.entry(key) {
                if occ.get().session_id == page.session_id {
                    let progress = occ.get_mut();
                    let mut next_seq = progress.next_coalesced_seq;
                    progress.retain_coalesced_deltas(|q| {
                        if !has_policy {
                            return false;
                        }
                        if let Some(exact) = match_coalesced(&applied_keys, q) {
                            if exact {
                                return false;
                            }
                            q.refresh(&mut next_seq);
                            return true;
                        }
                        if let Some(exact) = match_coalesced(&missed_keys, q) {
                            let exhausted = q.delta.node_hash == trigger_hash
                                || q.replay_hops >= MAX_COALESCED_REPLAY_HOPS;
                            if exhausted {
                                if exact {
                                    return false;
                                }
                                q.refresh(&mut next_seq);
                            } else {
                                q.replay_hops += 1;
                            }
                        }
                        true
                    });
                    progress.next_coalesced_seq = next_seq;
                    for q in std::mem::take(&mut progress.completing_overflow) {
                        if !has_policy {
                            break;
                        }
                        if progress.coalesced_deltas.len() >= MAX_COALESCED_DELTAS_PER_REPAIR {
                            debug!(
                                model_id = %page.model_id,
                                kind = ?page.tree_kind,
                                hash = q.delta.node_hash,
                                "coalescing queue full after terminal cleanup; dropping overflow trigger",
                            );
                            continue;
                        }
                        progress.coalesced_hashes.insert(q.delta.node_hash);
                        progress.coalesced_deltas.push(q);
                    }
                    // Monotonic `seq` preserves FIFO fairness across duplicates and
                    // implies `a.seq < b.seq => a.replay_hops >= b.replay_hops`.
                    let next = progress
                        .coalesced_deltas
                        .iter()
                        .min_by_key(|q| q.seq)
                        .map(|q| q.delta.node_hash);
                    match (next, target) {
                        (Some(hash), Some(target)) => {
                            let sid = Uuid::now_v7();
                            let req = TreeRepairRequest {
                                session_id: sid,
                                requester_peer_id: self.node_name.clone(),
                                target_peer_id: target.clone(),
                                model_id: page.model_id.clone(),
                                tree_kind: page.tree_kind,
                                cursor: None,
                                reason: RepairReason::UnknownHash(hash),
                            };
                            if let Some(bytes) = encode(&req, |err| {
                                warn!(model_id = %page.model_id, %err, "failed to serialize tree repair request");
                            }) {
                                let now = Instant::now();
                                progress.session_id = sid;
                                progress.target_peer_id.clone_from(&target);
                                progress.started_at = now;
                                progress.last_activity_at = now;
                                progress.retry_count = 0;
                                progress.applied.clear();
                                progress.terminal_page_index = None;
                                progress.trigger_hash = hash;
                                progress.completing = false;
                                follow_up = Some((target, sid, bytes, hash));
                            } else {
                                occ.remove();
                            }
                        }
                        (Some(hash), None) => {
                            no_peers_hash = Some(hash);
                            occ.remove();
                        }
                        (None, _) => {
                            occ.remove();
                        }
                    }
                }
            }
            drop(purge_guard.take());
            if let Some((target, sid, bytes, hash)) = follow_up {
                let k = format!("{REPAIR_REQUEST_PREFIX}{sid}");
                self.tree_repair_requests.publish_to(&target, &k, bytes);
                debug!(model_id = %page.model_id, kind = ?page.tree_kind, hash, target = %target, session_id = %sid, "sent follow-up tree repair request");
            } else if let Some(hash) = no_peers_hash {
                warn!(model_id = %page.model_id, kind = ?page.tree_kind, hash, "no alive peers to request repair from; will retry on next unknown delta");
            }
        } else {
            let (applied_keys, _) = if replay_snapshot.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                self.replay_coalesced_snapshot(&page.model_id, replay_snapshot)
            };
            if let Some(mut entry) = self.outstanding_repairs.get_mut(&key) {
                if entry.session_id == page.session_id {
                    entry.last_activity_at = Instant::now();
                    if !applied_keys.is_empty() {
                        let mut next_seq = entry.next_coalesced_seq;
                        entry.retain_coalesced_deltas(|q| {
                            match match_coalesced(&applied_keys, q) {
                                Some(true) => false,
                                Some(false) => {
                                    q.refresh(&mut next_seq);
                                    true
                                }
                                None => true,
                            }
                        });
                        entry.next_coalesced_seq = next_seq;
                    }
                }
            }
        }
    }

    /// Scan `outstanding_repairs` for sessions older than
    /// `retry_timeout` and reissue them (up to `max_retries`).
    /// Reissued requests get a fresh `session_id`; retries to the
    /// same responder carry the last contiguous-applied cursor,
    /// while failover to a different peer clears the cursor to
    /// `None` so the new peer restarts from entry `0`. Sessions
    /// exceeding the retry budget are removed from
    /// `outstanding_repairs` with an `error!` log; the next
    /// unknown-hash delta restarts from scratch.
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
            let mut purge_guard = Some(self.replay_purge_lock.lock());
            let (
                session_id,
                cursor,
                retry_count,
                prev_target,
                started_at,
                last_activity_at,
                trigger_hash,
            ) = match self.outstanding_repairs.get(&key) {
                Some(p) => (
                    p.session_id,
                    p.contiguous_cursor(),
                    p.retry_count,
                    p.target_peer_id.clone(),
                    p.started_at,
                    p.last_activity_at,
                    p.trigger_hash,
                ),
                None => continue,
            };
            if now.duration_since(last_activity_at) < retry_timeout {
                continue;
            }
            let session_age_ms = now.duration_since(started_at).as_millis();

            if retry_count >= max_retries {
                if let Some((_, abandoned)) =
                    self.outstanding_repairs.remove_if(&key, |_, progress| {
                        progress.session_id == session_id
                            && progress.retry_count >= max_retries
                            && now.duration_since(progress.last_activity_at) >= retry_timeout
                    })
                {
                    let buffered_deltas = abandoned.coalesced_deltas.len();
                    let (replayed, _) =
                        self.replay_coalesced_snapshot(&key.0, abandoned.coalesced_deltas);
                    let replayed_deltas = replayed.len();
                    error!(
                        model_id = %key.0,
                        kind = ?key.1,
                        retry_count,
                        session_age_ms,
                        buffered_deltas,
                        replayed_deltas,
                        "tree repair session exceeded max retries; giving up. \
                         Next unknown-hash delta will restart from scratch.",
                    );
                }
                continue;
            }

            let alive = self.peers.alive_peers();
            // When contiguous progress exists and the original responder is
            // still alive, retry it first so a bound cursor resumes where the
            // previous attempt left off; otherwise fail over to a different
            // alive peer and restart from entry 0 (the retried progress resets
            // `applied`, so a second timeout on a hung responder sees
            // `cursor == None` and fails over automatically).
            let (target, retry_cursor) =
                if cursor.is_some() && alive.iter().any(|p| p == &prev_target) {
                    (prev_target.clone(), cursor)
                } else {
                    let mut others: Vec<String> = alive
                        .iter()
                        .filter(|p| *p != &prev_target)
                        .cloned()
                        .collect();
                    if others.is_empty() {
                        others = alive;
                    }
                    let Some(chosen) = others.choose(&mut rand::rng()).cloned() else {
                        debug!(
                            model_id = %key.0,
                            kind = ?key.1,
                            "no alive peers to retry repair request; will re-check next scan",
                        );
                        continue;
                    };
                    (chosen, None)
                };

            let new_session_id = Uuid::now_v7();
            let request = TreeRepairRequest {
                session_id: new_session_id,
                requester_peer_id: self.node_name.clone(),
                target_peer_id: target.clone(),
                model_id: key.0.clone(),
                tree_kind: key.1,
                cursor: retry_cursor,
                reason: RepairReason::UnknownHash(trigger_hash),
            };

            let Some(bytes) = encode(&request, |err| {
                warn!(model_id = %key.0, %err, "failed to serialize retry repair request");
            }) else {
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
                    let coalesced_deltas = std::mem::take(&mut progress.coalesced_deltas);
                    let coalesced_hashes = std::mem::take(&mut progress.coalesced_hashes);
                    let next_coalesced_seq = progress.next_coalesced_seq;
                    let stamp = now.max(Instant::now());
                    *progress = RepairProgress {
                        session_id: new_session_id,
                        target_peer_id: target.clone(),
                        started_at: stamp,
                        last_activity_at: stamp,
                        retry_count: retry_count + 1,
                        applied: BTreeMap::new(),
                        terminal_page_index: None,
                        trigger_hash,
                        coalesced_deltas,
                        coalesced_hashes,
                        next_coalesced_seq,
                        completing: false,
                        completing_overflow: Vec::new(),
                    };
                    true
                });

            if replaced {
                drop(purge_guard.take());
                let stream_key = format!("{REPAIR_REQUEST_PREFIX}{new_session_id}");
                self.tree_repair_requests
                    .publish_to(&target, &stream_key, bytes);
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

/// Match `(node_hash, worker_url)` in `keys`: `Some(true)` if revision also matches,
/// `Some(false)` if only the pair matched at an older revision, `None` otherwise.
fn match_coalesced(keys: &[CoalescedKey], q: &CoalescedDelta) -> Option<bool> {
    keys.iter()
        .find(|(h, w, _)| *h == q.delta.node_hash && w == &q.delta.worker_url)
        .map(|(_, _, rev)| *rev == q.revision)
}

fn collect_matched_page_promotions<'a>(
    page: &'a TreeRepairPage,
    progress: &RepairProgress,
) -> Vec<(u64, &'a [u32])> {
    if page.tree_kind != TreeKind::Token
        || (progress.trigger_hash == 0 && progress.coalesced_hashes.is_empty())
    {
        return Vec::new();
    }
    page.entries
        .iter()
        .filter_map(|candidate| match candidate {
            RepairEntry::Token { tokens, .. } if !tokens.is_empty() => {
                let hash = kv_index::hash_token_path(tokens);
                (hash != 0
                    && (hash == progress.trigger_hash || progress.coalesced_hashes.contains(&hash)))
                .then_some((hash, tokens.as_slice()))
            }
            _ => None,
        })
        .collect()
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
