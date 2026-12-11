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
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use dashmap::{
    mapref::entry::{Entry as DashMapEntry, OccupiedEntry as DashMapOccupiedEntry},
    DashMap,
};
use kv_index::TenantId;
use parking_lot::Mutex;
use rand::seq::IndexedRandom;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use smg_mesh::{DrainHandle, StreamNamespace, MAX_STREAM_CHUNK_BYTES};
use smg_worker::identity::endpoint::Endpoint;
use tracing::{debug, error, trace, warn};
use uuid::Uuid;

use crate::policies::{TreeHandle, TreeKind, TreeSeedState};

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

/// Maximum pages emitted per repair response window for a single session.
/// Keeps any individual session well inside the receiver's 32-slot `tree:page:`
/// subscription channel; concurrent sessions sharing that channel rely on
/// `resume_cursor` retries if bursty arrivals overflow the shared channel.
const TREE_REPAIR_WINDOW_MAX_PAGES: u32 = 8;

/// Maximum serialized bytes emitted per repair response window for a single
/// session. Combined with `REPAIR_PAGE_BUFFER_BYTES` (64 MiB), up to four
/// concurrent per-session windows fit in the send buffer before the next gossip
/// round drains it.
const TREE_REPAIR_WINDOW_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Maximum unknown hashes batched into one targeted repair request (or queued
/// per `(model_id, tree_kind)` while a session is in flight). Exceeding this
/// escalates the affected origin peer(s) to a windowed full sync.
const MAX_TARGETED_REPAIR_HASHES: usize = 256;

/// Maximum distinct origin peers tracked in a single `PendingRepair` queue so
/// memory stays bounded even under peer churn.
const MAX_PENDING_REPAIR_PEERS: usize = 64;

/// Maximum paused multi-window walks retained on the responder side.
const MAX_PAUSED_REPAIR_WALKS: usize = 64;

/// Maximum idle time a paused multi-window walk is retained before eviction.
const PAUSED_REPAIR_WALK_TTL: Duration = Duration::from_secs(30);

/// Magic tag appended after the 8-byte little-endian `offset` inside an opaque
/// `TreeRepairRequest::cursor` / `TreeRepairPage::next_cursor` to negotiate
/// windowed and hash-targeted repair without changing wire struct schemas.
///
/// Legacy responders calling `bincode::deserialize::<u64>` read only the first
/// 8 bytes (bincode 1.3 permits trailing bytes) and resume from `offset`.
/// Legacy requesters never emit this tag, so new responders fall back to
/// unwindowed responses for them.
const REPAIR_CURSOR_V2_MAGIC: &[u8; 5] = b"SMGR2";
const REPAIR_CURSOR_V2_MODE_FULL: u8 = 0;
const REPAIR_CURSOR_V2_MODE_TARGETED: u8 = 1;
/// Hard wire byte bound on an incoming v2 cursor:
/// `offset (8) + magic (5) + mode tag (1) + count (2) + MAX_TARGETED_REPAIR_HASHES * 8`.
const MAX_V2_CURSOR_BYTES: usize =
    8 + REPAIR_CURSOR_V2_MAGIC.len() + 1 + 2 + MAX_TARGETED_REPAIR_HASHES * 8;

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

/// Why a node is asking for repair. Kept single-variant for bincode rolling-
/// upgrade compatibility; v2 windowing and targeted hash lists ride inside the
/// opaque [`TreeRepairRequest::cursor`] field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RepairReason {
    /// Inbound `TreeDelta` referenced a hash this node didn't know (`0` for
    /// retries or full syncs with no specific triggering hash).
    UnknownHash(u64),
}

/// Stream mode encoded inside a v2 opaque cursor so a multi-window session
/// stays pinned to one stream across continuations and retries.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RepairStreamMode {
    /// Windowed full-tree walk.
    Full,
    /// Lazy per-hash lookup of the listed unknown hashes.
    Targeted(Vec<u64>),
}

/// Decoded view of an incoming [`TreeRepairRequest::cursor`].
#[derive(Debug, PartialEq, Eq)]
enum ParsedCursor {
    /// Legacy requester (no v2 magic tag): respond without windowing and with
    /// plain 8-byte `u64` cursors.
    Legacy { offset: u64 },
    /// V2 requester: respond with bounded windows and v2-tagged cursors.
    V2 { offset: u64, mode: RepairStreamMode },
    /// Oversized or malformed v2 cursor: reject without sending an empty ACK.
    Invalid,
}

/// Encode a v2 opaque cursor: 8-byte little-endian `offset` (decodable as a
/// legacy `u64` by older responders) followed by `REPAIR_CURSOR_V2_MAGIC` and
/// a compact little-endian [`RepairStreamMode`] suffix.
fn encode_v2_cursor(offset: u64, mode: &RepairStreamMode) -> Vec<u8> {
    match mode {
        RepairStreamMode::Full => {
            let mut out = Vec::with_capacity(8 + REPAIR_CURSOR_V2_MAGIC.len() + 1);
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(REPAIR_CURSOR_V2_MAGIC);
            out.push(REPAIR_CURSOR_V2_MODE_FULL);
            out
        }
        RepairStreamMode::Targeted(hashes) => {
            let count = hashes.len().min(MAX_TARGETED_REPAIR_HASHES);
            let mut out = Vec::with_capacity(8 + REPAIR_CURSOR_V2_MAGIC.len() + 3 + count * 8);
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(REPAIR_CURSOR_V2_MAGIC);
            out.push(REPAIR_CURSOR_V2_MODE_TARGETED);
            out.extend_from_slice(&(count as u16).to_le_bytes());
            for &hash in &hashes[..count] {
                out.extend_from_slice(&hash.to_le_bytes());
            }
            out
        }
    }
}

/// Parse an opaque cursor into either a legacy `u64` offset, a validated v2
/// `(offset, RepairStreamMode)` pair, or [`ParsedCursor::Invalid`] when a
/// v2-tagged cursor exceeds `MAX_TARGETED_REPAIR_HASHES` or is malformed.
/// Length bounds are validated before allocating any `Vec<u64>`.
fn parse_cursor(cursor: Option<&[u8]>) -> ParsedCursor {
    let Some(bytes) = cursor else {
        return ParsedCursor::Legacy { offset: 0 };
    };
    let header_len = 8 + REPAIR_CURSOR_V2_MAGIC.len();
    if bytes.len() >= header_len && &bytes[8..header_len] == REPAIR_CURSOR_V2_MAGIC {
        if bytes.len() > MAX_V2_CURSOR_BYTES || bytes.len() == header_len {
            return ParsedCursor::Invalid;
        }
        let offset = u64::from_le_bytes(bytes[..8].try_into().unwrap_or([0; 8]));
        let payload = &bytes[header_len..];
        return match payload[0] {
            REPAIR_CURSOR_V2_MODE_FULL if payload.len() == 1 => ParsedCursor::V2 {
                offset,
                mode: RepairStreamMode::Full,
            },
            REPAIR_CURSOR_V2_MODE_TARGETED if payload.len() >= 3 => {
                let count = u16::from_le_bytes([payload[1], payload[2]]) as usize;
                if count > MAX_TARGETED_REPAIR_HASHES
                    || offset > count as u64
                    || payload.len() != 3 + count * 8
                {
                    return ParsedCursor::Invalid;
                }
                let mut hashes = Vec::with_capacity(count);
                for chunk in payload[3..].as_chunks::<8>().0 {
                    hashes.push(u64::from_le_bytes(*chunk));
                }
                ParsedCursor::V2 {
                    offset,
                    mode: RepairStreamMode::Targeted(hashes),
                }
            }
            _ => ParsedCursor::Invalid,
        };
    }
    ParsedCursor::Legacy {
        offset: decode_cursor(Some(bytes)),
    }
}

/// Peek the v2 mode byte of an opaque cursor without allocating a hash list.
/// Returns `None` for legacy, missing, or malformed cursors.
fn cursor_v2_mode_tag(cursor: Option<&[u8]>) -> Option<u8> {
    let bytes = cursor?;
    let header_len = 8 + REPAIR_CURSOR_V2_MAGIC.len();
    if bytes.len() > header_len
        && bytes.len() <= MAX_V2_CURSOR_BYTES
        && &bytes[8..header_len] == REPAIR_CURSOR_V2_MAGIC
    {
        Some(bytes[header_len])
    } else {
        None
    }
}

/// Reset a cursor's offset to 0 when switching to a replacement peer whose
/// tree layout may differ from the previous responder's. Always preserves the
/// requester's v2 windowing capability — even after failing over from a legacy
/// responder that emitted a plain 8-byte cursor — so an upgraded replacement
/// still paginates in bounded windows.
fn reset_cursor_for_peer_change(cursor: Option<&[u8]>) -> Vec<u8> {
    match parse_cursor(cursor) {
        ParsedCursor::V2 { mode, .. } => encode_v2_cursor(0, &mode),
        ParsedCursor::Legacy { .. } | ParsedCursor::Invalid => {
            encode_v2_cursor(0, &RepairStreamMode::Full)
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

/// One entry yielded to [`PagingIter`] together with its optional explicit
/// next cursor offset (`Some(next_hash_index)` for targeted hash lookups;
/// `None` for full-tree streams where the cursor counts consumed entries).
/// `switched_to_full` is `true` on the first item emitted after a targeted
/// lookup falls back to a full-tree walk due to an unresolved hash.
struct RepairStreamItem {
    entry: RepairEntry,
    next_offset: Option<u64>,
    switched_to_full: bool,
}

/// Iterator that chunks a stream of [`RepairEntry`] into
/// byte-capped [`TreeRepairPage`]s. Emits at least one page (even
/// on an empty stream — the empty page acts as an ACK for the
/// requester and gives d-2c a clean session-cleanup signal),
/// unless its walk was replaced inside the skip of its start
/// cursor.
struct PagingIter {
    stream: std::iter::Peekable<Box<dyn Iterator<Item = RepairStreamItem> + Send>>,
    /// Entry pulled from the stream that didn't fit in the
    /// previous page's budget; consumed first on the next call.
    deferred: Option<RepairStreamItem>,
    session_id: Uuid,
    model_id: String,
    tree_kind: TreeKind,
    /// Soft page byte cap passed to `PagingIter::new`.
    byte_cap: usize,
    /// Actual worst-case bincode envelope bytes (header + `model_id` +
    /// encoded `next_cursor`) for non-terminal pages emitted by this iterator.
    header_overhead: usize,
    /// Exact bincode envelope bytes for a terminal page (`next_cursor = None`).
    terminal_header_overhead: usize,
    /// Per-page budget for entry bytes (`byte_cap - header_overhead`).
    /// At least one entry always fits per page even if the entry alone exceeds
    /// the budget (up to `entry_hard_ceiling`, or `terminal_entry_hard_ceiling`
    /// when it is the final entry in the stream).
    entry_budget: usize,
    /// Hard per-entry wire ceiling when a continuation `next_cursor` may follow
    /// (`TREE_REPAIR_PAGE_HARD_CEILING - header_overhead`).
    entry_hard_ceiling: usize,
    /// Hard per-entry wire ceiling when the entry closes the stream with
    /// `next_cursor = None` (`TREE_REPAIR_PAGE_HARD_CEILING - terminal_header_overhead`).
    terminal_entry_hard_ceiling: usize,
    /// Current cursor offset for the page being built: consumed entry count
    /// for full-tree streams (including any entries skipped via the start
    /// cursor), or the next hash index for targeted streams.
    cumulative_consumed: u64,
    page_index: u32,
    /// Soft caps on one response window (`u32::MAX` / `usize::MAX` = unbounded).
    window_max_pages: u32,
    window_max_bytes: usize,
    window_emitted_bytes: usize,
    /// When `Some`, emitted `next_cursor` values carry the v2 header and mode.
    v2_cursor_mode: Option<RepairStreamMode>,
    /// Populated when a window closes with more entries remaining so the
    /// responder can park this iterator and resume it in O(1) on the next
    /// window request.
    paused_next_cursor: Option<Vec<u8>>,
    finished: bool,
}

/// Cursor shape used to measure exact [`TreeRepairPage`] envelope overhead.
enum CursorOverheadSample<'a> {
    /// Terminal page carrying `next_cursor = None`.
    None,
    /// Legacy 8-byte `u64` cursor.
    Legacy,
    /// V2 cursor carrying `SMGR2` and the given [`RepairStreamMode`].
    V2(&'a RepairStreamMode),
}

/// Compute the exact serialized envelope overhead (header fields + `model_id` +
/// `next_cursor`) for a [`TreeRepairPage`]. Because bincode encodes `Vec` length
/// as a fixed 8-byte prefix, `empty_page_size + sum(entry_sizes)` equals the
/// exact serialized page size.
fn page_envelope_overhead(model_id: &str, sample: CursorOverheadSample<'_>) -> usize {
    let sample_cursor = match sample {
        CursorOverheadSample::None => None,
        CursorOverheadSample::Legacy => Some(bincode::serialize(&u64::MAX).unwrap_or_default()),
        CursorOverheadSample::V2(mode) => Some(encode_v2_cursor(u64::MAX, mode)),
    };
    let empty_page = TreeRepairPage {
        session_id: Uuid::nil(),
        model_id: model_id.to_owned(),
        tree_kind: TreeKind::Token,
        page_index: u32::MAX,
        entries: Vec::new(),
        next_cursor: sample_cursor,
        is_last: true,
    };
    bincode::serialized_size(&empty_page).map_or(TREE_REPAIR_PAGE_HEADER_OVERHEAD, |n| n as usize)
}

/// Starting cursor semantics for [`PagingIter::from_items`].
enum PagingStart {
    /// Advance `stream` by `n` entries and initialize `cumulative_consumed = n`.
    Skip(u64),
    /// Stream is already positioned at index `n` (no skipping needed).
    Indexed(u64),
}

impl PagingIter {
    fn new(
        stream: Box<dyn Iterator<Item = RepairEntry> + Send>,
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        byte_cap: usize,
        start_skip: u64,
        holds_key: &impl Fn() -> bool,
    ) -> Self {
        let items: Box<dyn Iterator<Item = RepairStreamItem> + Send> =
            Box::new(stream.map(|entry| RepairStreamItem {
                entry,
                next_offset: None,
                switched_to_full: false,
            }));
        Self::from_items(
            items,
            session_id,
            model_id,
            tree_kind,
            byte_cap,
            PagingStart::Skip(start_skip),
            holds_key,
        )
    }

    /// Build a pager over an indexed targeted hash stream starting at
    /// `start_hash_index` in the original hash list. Because the iterator has
    /// already sliced to `start_hash_index`, no entry skipping is needed and
    /// emitted cursors record exact indices into the original hash list.
    fn from_targeted(
        stream: Box<dyn Iterator<Item = RepairStreamItem> + Send>,
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        byte_cap: usize,
        start_hash_index: u64,
        holds_key: &impl Fn() -> bool,
    ) -> Self {
        Self::from_items(
            stream,
            session_id,
            model_id,
            tree_kind,
            byte_cap,
            PagingStart::Indexed(start_hash_index),
            holds_key,
        )
    }

    fn from_items(
        stream: Box<dyn Iterator<Item = RepairStreamItem> + Send>,
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        byte_cap: usize,
        start: PagingStart,
        holds_key: &impl Fn() -> bool,
    ) -> Self {
        let (start_skip, initial_consumed) = match start {
            PagingStart::Skip(n) => (n, n),
            PagingStart::Indexed(n) => (0, n),
        };
        let mut stream = stream.peekable();
        let header_overhead = page_envelope_overhead(&model_id, CursorOverheadSample::Legacy)
            .max(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
        let terminal_header_overhead =
            page_envelope_overhead(&model_id, CursorOverheadSample::None);
        let entry_budget = byte_cap.saturating_sub(header_overhead);
        let entry_hard_ceiling = TREE_REPAIR_PAGE_HARD_CEILING.saturating_sub(header_overhead);
        let terminal_entry_hard_ceiling =
            TREE_REPAIR_PAGE_HARD_CEILING.saturating_sub(terminal_header_overhead);
        // Best-effort cursor: skip entries the requester already
        // has. If the tree shrunk between rounds we end early —
        // the final page just has fewer entries. `holds_key` is
        // read each time the skipped entries fill a page budget,
        // as the walk reads it once a page: a walk replaced inside
        // its skip ends there and emits no page.
        let mut replaced = false;
        let mut skipped_bytes = 0;
        for _ in 0..start_skip {
            let Some(item) = stream.next() else {
                break;
            };
            skipped_bytes += repair_entry_size(&item.entry);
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
            byte_cap,
            header_overhead,
            terminal_header_overhead,
            entry_budget,
            entry_hard_ceiling,
            terminal_entry_hard_ceiling,
            cumulative_consumed: initial_consumed,
            page_index: 0,
            window_max_pages: u32::MAX,
            window_max_bytes: usize::MAX,
            window_emitted_bytes: 0,
            v2_cursor_mode: None,
            paused_next_cursor: None,
            finished: replaced,
        }
    }

    /// Cap how many pages and serialized bytes this iterator emits before
    /// closing the window with `is_last = true` and a v2-tagged `next_cursor`.
    /// Recomputes header overhead so even a 256-hash targeted continuation
    /// cursor is accounted for in entry, page, and window budgets.
    fn with_window(mut self, max_pages: u32, max_bytes: usize, mode: RepairStreamMode) -> Self {
        let header_overhead =
            page_envelope_overhead(&self.model_id, CursorOverheadSample::V2(&mode))
                .max(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
        self.header_overhead = header_overhead;
        self.entry_budget = self.byte_cap.saturating_sub(header_overhead);
        self.entry_hard_ceiling = TREE_REPAIR_PAGE_HARD_CEILING.saturating_sub(header_overhead);
        self.window_max_pages = max_pages.max(1);
        self.window_max_bytes = max_bytes.max(self.entry_budget.saturating_add(header_overhead));
        self.v2_cursor_mode = Some(mode);
        self
    }

    /// Reset per-window counters so a parked iterator continues cleanly on the
    /// next window's `session_id` without reopening or re-walking the tree.
    fn resume_window(&mut self, session_id: Uuid, max_pages: u32, max_bytes: usize) {
        self.session_id = session_id;
        self.page_index = 0;
        self.window_max_pages = max_pages.max(1);
        self.window_max_bytes =
            max_bytes.max(self.entry_budget.saturating_add(self.header_overhead));
        self.window_emitted_bytes = 0;
        self.paused_next_cursor = None;
        self.finished = false;
    }
}

impl PagingIter {
    /// Classify and try to pack a single entry into the current
    /// page being built. Returns `Some(entry)` if the entry didn't
    /// fit and must be deferred to the next page; otherwise `None`
    /// (entry was either packed, or dropped above the wire ceiling).
    ///
    /// Four cases:
    ///   - size exceeds the wire ceiling (using `terminal_entry_hard_ceiling`
    ///     when this sole entry closes the stream with `next_cursor = None`,
    ///     and `entry_hard_ceiling` when more entries follow): drop with
    ///     `error!` (multi-chunk path is forbidden for `tree:page:*`).
    ///   - page non-empty AND would overflow `entry_budget`:
    ///     defer to next page.
    ///   - page empty AND size > `entry_budget`: emit anyway as
    ///     sole-entry page with `warn!` flagged as spec debt.
    ///   - otherwise: pack normally.
    fn try_pack_entry(
        &mut self,
        entries: &mut Vec<RepairEntry>,
        size: &mut usize,
        item: RepairStreamItem,
    ) -> Option<RepairStreamItem> {
        let entry_size = repair_entry_size(&item.entry);

        if entry_size > self.terminal_entry_hard_ceiling {
            error!(
                entry_size,
                ceiling = self.terminal_entry_hard_ceiling,
                model_id = %self.model_id,
                kind = ?self.tree_kind,
                "RepairEntry exceeds wire-level ceiling; dropping. \
                 Receiver will not learn this prefix via repair until \
                 direct traffic populates it. See d-2c follow-up for \
                 entry fragmentation."
            );
            // TODO(d-2c): emit a `router_mesh_tree_repair_drops_total{reason=\"oversized_entry\"}` counter.
            self.advance_consumed(item.next_offset, item.switched_to_full);
            return None;
        }

        if !entries.is_empty() && *size + entry_size > self.entry_budget {
            return Some(item);
        }

        // Recompute envelope budgets for the smaller `Full` cursor before
        // checking `entry_hard_ceiling` so a non-terminal fallback entry near
        // the wire limit is never dropped against the larger targeted cursor.
        if item.switched_to_full {
            self.switch_to_full_mode();
        }

        let effective_ceiling = if entries.is_empty() && self.stream.peek().is_none() {
            self.terminal_entry_hard_ceiling
        } else {
            self.entry_hard_ceiling
        };
        if entry_size > effective_ceiling {
            error!(
                entry_size,
                ceiling = effective_ceiling,
                model_id = %self.model_id,
                kind = ?self.tree_kind,
                "RepairEntry exceeds wire-level ceiling with continuation cursor; dropping. \
                 Receiver will not learn this prefix via repair until \
                 direct traffic populates it. See d-2c follow-up for \
                 entry fragmentation."
            );
            self.advance_consumed(item.next_offset, item.switched_to_full);
            return None;
        }

        if entries.is_empty() && entry_size > self.entry_budget {
            warn!(
                entry_size,
                budget = self.entry_budget,
                ceiling = effective_ceiling,
                model_id = %self.model_id,
                kind = ?self.tree_kind,
                "tree-repair spec debt: RepairEntry exceeds soft page \
                 cap; emitting as sole-entry oversized page (still \
                 under the wire ceiling). See d-2c follow-up for \
                 entry fragmentation."
            );
        }

        entries.push(item.entry);
        *size += entry_size;
        self.advance_consumed(item.next_offset, item.switched_to_full);
        None
    }

    /// Switch cursor mode from `Targeted` to `Full` and recompute envelope
    /// overhead, entry budget, and non-terminal wire ceiling for the smaller
    /// `Full` cursor.
    fn switch_to_full_mode(&mut self) {
        let mode = RepairStreamMode::Full;
        let header_overhead =
            page_envelope_overhead(&self.model_id, CursorOverheadSample::V2(&mode))
                .max(TREE_REPAIR_PAGE_HEADER_OVERHEAD);
        self.header_overhead = header_overhead;
        self.entry_budget = self.byte_cap.saturating_sub(header_overhead);
        self.entry_hard_ceiling = TREE_REPAIR_PAGE_HARD_CEILING.saturating_sub(header_overhead);
        self.window_max_bytes = self
            .window_max_bytes
            .max(self.entry_budget.saturating_add(header_overhead));
        self.v2_cursor_mode = Some(mode);
    }

    fn advance_consumed(&mut self, next_offset: Option<u64>, switched_to_full: bool) {
        if switched_to_full {
            self.switch_to_full_mode();
            self.cumulative_consumed = 1;
            return;
        }
        match next_offset {
            Some(next) => self.cumulative_consumed = next,
            None => self.cumulative_consumed += 1,
        }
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
            let item = if let Some(item) = self.deferred.take() {
                item
            } else if let Some(item) = self.stream.next() {
                item
            } else {
                break;
            };
            if let Some(deferred) = self.try_pack_entry(&mut entries, &mut size, item) {
                self.deferred = Some(deferred);
                hit_budget = true;
                break;
            }
        }

        let has_more = hit_budget;
        let next_pages = self.page_index + 1;
        let page_bytes = size.saturating_add(if has_more {
            self.header_overhead
        } else {
            self.terminal_header_overhead
        });
        let next_window_bytes = self.window_emitted_bytes.saturating_add(page_bytes);
        // Account for the deferred entry's actual serialized size plus full
        // envelope overhead so oversized sole-entry pages or large targeted
        // cursors cannot push a multi-page window over `window_max_bytes`.
        let next_page_min = self
            .deferred
            .as_ref()
            .map_or(self.entry_budget, |item| {
                repair_entry_size(&item.entry).max(self.entry_budget)
            })
            .saturating_add(self.header_overhead);
        let hit_window = has_more
            && (next_pages >= self.window_max_pages
                || next_window_bytes.saturating_add(next_page_min) > self.window_max_bytes);
        let is_last = !has_more || hit_window;
        let next_cursor = if has_more {
            Some(match &self.v2_cursor_mode {
                Some(mode) => encode_v2_cursor(self.cumulative_consumed, mode),
                None => bincode::serialize(&self.cumulative_consumed).unwrap_or_default(),
            })
        } else {
            None
        };

        let page = TreeRepairPage {
            session_id: self.session_id,
            model_id: self.model_id.clone(),
            tree_kind: self.tree_kind,
            page_index: self.page_index,
            entries,
            next_cursor: next_cursor.clone(),
            is_last,
        };

        self.page_index = next_pages;
        self.window_emitted_bytes = next_window_bytes;
        if is_last {
            self.paused_next_cursor = if hit_window { next_cursor } else { None };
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

/// Policy-set generation state tracked across a full-sync repair session so a
/// newly registered replacement policy is never marked seeded after receiving
/// only trailing pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeedGeneration {
    /// No page of this full-sync session has been applied yet.
    Pending,
    /// Every page applied so far observed the same policy-set generation `u64`.
    Valid(u64),
    /// The model's cache-aware policy set changed (or disappeared) mid-sync;
    /// do not mark the resulting policy seeded on completion.
    Invalidated,
}

impl SeedGeneration {
    /// Fold one applied full-sync page's before/after policy-set generations
    /// into this session's lineage.
    fn record_page(self, before: Option<u64>, after: Option<u64>) -> Self {
        match self {
            Self::Pending => match (before, after) {
                (Some(b), Some(a)) if b == a => Self::Valid(b),
                _ => Self::Invalidated,
            },
            Self::Valid(g) if before == Some(g) && after == Some(g) => Self::Valid(g),
            Self::Valid(_) | Self::Invalidated => Self::Invalidated,
        }
    }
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
    /// Cursor this window started from (`None` for a legacy initial request).
    /// Preserved across retries when page 0 of the current window is lost.
    base_cursor: Option<Vec<u8>>,
    /// Triggering hash carried in `RepairReason::UnknownHash(...)`.
    trigger_hash: u64,
    /// Whether completing this session seeds the tree (full-tree sync).
    is_full_sync: bool,
    /// Cumulative entries successfully applied by `TreeHandle::apply_repair_page`
    /// across all windows of this logical session.
    applied_entries: usize,
    /// Policy-set generation observed across every page applied in this
    /// full-sync session. Becomes `SeedGeneration::Invalidated` if the model's
    /// cache-aware policy set changes mid-sync, so a newly registered
    /// replacement policy is never marked seeded after receiving only trailing
    /// pages. Reset to `Pending` when the session switches responders.
    seed_generation: SeedGeneration,
    /// Highest cursor offset reached across this logical repair (preserved
    /// across peer failovers). `window_restarts` and `retry_count` reset only
    /// when a window strictly exceeds this high-water mark, bounding cyclic
    /// pager evictions, repeated page loss, and peer-switch prefix replays.
    max_offset_reached: u64,
    /// Non-advancing window restarts (triggered when a responder's parked
    /// iterator expired and restarted from offset 0). Bounded by
    /// `TREE_REPAIR_MAX_RETRIES`.
    window_restarts: u32,
    /// Number of consecutive responder switches without advancing past
    /// `max_offset_reached` (on timeout failover or mid-window peer loss).
    /// Resets when a window makes genuine progress past `max_offset_reached`,
    /// so long multi-window syncs can survive routine peer churn while
    /// non-advancing peer ping-pong remains strictly bounded.
    failover_count: u32,
    /// `true` if `target_peer_id` emitted a delta that overflowed `by_peer`
    /// while this full sync was in flight, so completing this older walk must
    /// not exclude `target_peer_id` from the post-drain overflow sweep.
    target_overflowed_during_sync: bool,
    /// `true` when a prior session finished (or exhausted retries) with
    /// non-empty `pending` work while no peers were temporarily alive. The slot
    /// stays parked so `scan_for_retries` (or the next delta) dispatches
    /// `pending` once peers return.
    waiting_for_peer: bool,
    /// Pages received and applied, with their `next_cursor`.
    /// BTreeMap so iteration order = page-index order — used
    /// to compute the contiguous-prefix cursor for retry.
    applied: BTreeMap<u32, Option<Vec<u8>>>,
    /// Page index of the terminal page once observed. The repair
    /// is complete only when every page through this index has
    /// been applied.
    terminal_page_index: Option<u32>,
    /// Follow-up work queued atomically under the same `outstanding_repairs`
    /// shard lock while this session is active.
    pending: PendingRepair,
}

impl RepairProgress {
    #[cfg(test)]
    fn new(session_id: Uuid, target_peer_id: String, now: Instant) -> Self {
        Self::with_request(
            session_id,
            target_peer_id,
            now,
            None,
            0,
            true,
            PendingRepair::default(),
        )
    }

    /// Create progress tracking for a fresh repair request or continuation window.
    fn with_request(
        session_id: Uuid,
        target_peer_id: String,
        now: Instant,
        base_cursor: Option<Vec<u8>>,
        trigger_hash: u64,
        is_full_sync: bool,
        pending: PendingRepair,
    ) -> Self {
        let initial_offset = base_cursor.as_deref().map_or(0, |c| decode_cursor(Some(c)));
        Self {
            session_id,
            target_peer_id,
            started_at: now,
            last_activity_at: now,
            retry_count: 0,
            base_cursor,
            trigger_hash,
            is_full_sync,
            applied_entries: 0,
            seed_generation: SeedGeneration::Pending,
            max_offset_reached: initial_offset,
            window_restarts: 0,
            failover_count: 0,
            target_overflowed_during_sync: false,
            waiting_for_peer: false,
            applied: BTreeMap::new(),
            terminal_page_index: None,
            pending,
        }
    }

    /// Park non-empty `pending` work in `outstanding_repairs` while no peers
    /// are temporarily alive so the retry scan can dispatch it when membership
    /// recovers.
    fn waiting(now: Instant, pending: PendingRepair) -> Self {
        Self {
            session_id: Uuid::nil(),
            target_peer_id: String::new(),
            started_at: now,
            last_activity_at: now,
            retry_count: 0,
            base_cursor: None,
            trigger_hash: 0,
            is_full_sync: false,
            applied_entries: 0,
            seed_generation: SeedGeneration::Pending,
            max_offset_reached: 0,
            window_restarts: 0,
            failover_count: 0,
            target_overflowed_during_sync: false,
            waiting_for_peer: true,
            applied: BTreeMap::new(),
            terminal_page_index: None,
            pending,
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

    /// Whether this session has already applied at least one page (either in a
    /// prior window or in the current window) from `target_peer_id`.
    fn has_progress(&self) -> bool {
        !self.applied.is_empty()
            || self
                .base_cursor
                .as_deref()
                .is_some_and(|c| decode_cursor(Some(c)) > 0)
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

    /// Compute `(max_offset_reached, window_restarts, retry_count, failover_count)`
    /// for the next continuation window. Keeps restart and retry budgets intact
    /// until progress strictly exceeds the logical high-water mark, and bounds
    /// peer switches across the logical repair.
    fn continuation_budgets(
        &self,
        same_peer: bool,
        switched_to_full: bool,
        prev_offset: u64,
        next_offset: u64,
    ) -> (u64, u32, u32, u32) {
        if !same_peer {
            // Previous responder left membership: reset the responder-local
            // cursor, keep the logical high-water mark and retry budget, and
            // charge the bounded failover budget.
            return (
                self.max_offset_reached,
                self.window_restarts,
                self.retry_count,
                self.failover_count.saturating_add(1),
            );
        }
        if switched_to_full {
            // One-way responder fallback from Targeted to Full on the same
            // peer: track Full-stream offsets without resetting retries or
            // charging a restart.
            return (
                next_offset,
                self.window_restarts,
                self.retry_count,
                self.failover_count,
            );
        }
        if next_offset > self.max_offset_reached {
            // Genuine new progress past the logical high-water mark: reset
            // restart, retry, and failover budgets. `max_offset_reached`
            // survives peer switches, so replaying a known prefix on a
            // replacement peer never reaches this branch and ping-pong stays
            // bounded.
            return (next_offset, 0, 0, 0);
        }
        if prev_offset > 0 && next_offset <= prev_offset {
            // Responder restarted from offset 0 (parked walk evicted/expired):
            // charge the restart budget so cyclic replays terminate.
            return (
                self.max_offset_reached,
                self.window_restarts.saturating_add(1),
                self.retry_count,
                self.failover_count,
            );
        }
        // Replaying toward `max_offset_reached` (after a restart or on a
        // replacement peer): keep budgets intact until new progress exceeds it.
        (
            self.max_offset_reached,
            self.window_restarts,
            self.retry_count,
            self.failover_count,
        )
    }
}

/// Work queued for one origin peer while a repair session is in flight.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PendingPeerWork {
    /// Specific unknown hashes emitted by this peer.
    Hashes(Vec<u64>),
    /// Escalated full sync against this peer after batch or queue overflow.
    FullSync,
}

/// Bounded queue of follow-up repair work observed while a repair session is
/// already active for `(model_id, tree_kind)`. Preserves per-sender attribution
/// with per-producer hash caps (`MAX_TARGETED_REPAIR_HASHES`) so one busy peer
/// never forces other producers into full syncs. When more than
/// `MAX_PENDING_REPAIR_PEERS` distinct producers queue concurrently, an
/// overflow flag schedules a full-sync sweep across remaining live peers once
/// `by_peer` drains so no 65th+ producer is lost.
#[derive(Debug, Default)]
struct PendingRepair {
    by_peer: VecDeque<(Option<String>, PendingPeerWork)>,
    /// Set when a distinct producer arrives while `by_peer` is already at
    /// `MAX_PENDING_REPAIR_PEERS`.
    peer_overflow_full_sync: bool,
    /// Set when an early forced overflow sweep expanded while ordinary work
    /// remained in `by_peer`, so membership is rescanned once `by_peer` drains
    /// and any temporarily absent 65th+ producer that returned is not missed.
    overflow_rescan_on_drain: bool,
    /// Remaining live peers queued by a post-drain overflow sweep.
    overflow_sweep: VecDeque<String>,
    /// Peers that completed a valid full sync while overflow work was pending,
    /// keyed to the policy-set generation that received every page so a
    /// replacement policy generation never skips them.
    overflow_synced_peers: HashMap<String, u64>,
    /// Ordinary `by_peer` dispatches served while overflow work is pending;
    /// bounds latency of overflow sweeps even under continuous arrivals.
    dispatches_since_overflow_sweep: usize,
}

impl PendingRepair {
    /// Enqueue unknown hashes (or a full-sync escalation) attributed to
    /// `source_peer`. Returns `true` if `by_peer` was at capacity and this
    /// delta overflowed into the post-drain sweep.
    fn push(&mut self, hashes: &[u64], full_sync: bool, source_peer: Option<&str>) -> bool {
        let idx = match self
            .by_peer
            .iter()
            .position(|(peer, _)| peer.as_deref() == source_peer)
        {
            Some(idx) => idx,
            None => {
                if self.by_peer.len() >= MAX_PENDING_REPAIR_PEERS {
                    // Keep `by_peer` strictly bounded at 64 while recording
                    // that an overflow sweep across live peers must run once
                    // the queued peers drain (or after a bounded number of
                    // ordinary dispatches). Also invalidate any earlier synced
                    // marker for `source_peer` so its new delta is covered.
                    self.peer_overflow_full_sync = true;
                    if let Some(peer) = source_peer {
                        self.overflow_synced_peers.remove(peer);
                    }
                    return true;
                }
                self.by_peer.push_back((
                    source_peer.map(str::to_owned),
                    if full_sync {
                        PendingPeerWork::FullSync
                    } else {
                        PendingPeerWork::Hashes(Vec::new())
                    },
                ));
                self.by_peer.len() - 1
            }
        };

        if full_sync {
            self.by_peer[idx].1 = PendingPeerWork::FullSync;
            return false;
        }

        for &hash in hashes {
            match &mut self.by_peer[idx].1 {
                PendingPeerWork::FullSync => return false,
                PendingPeerWork::Hashes(bucket) => {
                    if bucket.contains(&hash) {
                        continue;
                    }
                    if bucket.len() >= MAX_TARGETED_REPAIR_HASHES {
                        self.by_peer[idx].1 = PendingPeerWork::FullSync;
                        return false;
                    }
                    bucket.push(hash);
                }
            }
        }
        false
    }

    /// Record that `peer_id` completed a valid full sync for policy
    /// `generation` so a pending overflow sweep for the same generation does
    /// not repeat it (unless a later overflowed delta invalidates the marker).
    fn record_full_sync_completed(&mut self, peer_id: &str, generation: u64) {
        if (self.peer_overflow_full_sync || self.overflow_rescan_on_drain) && !peer_id.is_empty() {
            self.overflow_synced_peers
                .insert(peer_id.to_owned(), generation);
        }
    }

    fn is_empty(&self) -> bool {
        self.by_peer.is_empty()
            && !self.peer_overflow_full_sync
            && !self.overflow_rescan_on_drain
            && self.overflow_sweep.is_empty()
    }

    /// Pop the oldest queued `(origin_peer, work)` in FIFO order so newly
    /// queued origins cannot starve older ones. Expands any pending
    /// `peer_overflow_full_sync` sweep across `alive_peers` once `by_peer`
    /// drains or after `MAX_PENDING_REPAIR_PEERS` ordinary dispatches so
    /// continuous arrivals cannot starve overflowed origins indefinitely.
    /// Reconciles queued sweep entries with `alive_peers` before expanding or
    /// dispatching so departed peer IDs never accumulate, and schedules a final
    /// drain rescan whenever a forced sweep starts with ordinary work queued.
    fn pop_next(
        &mut self,
        alive_peers: &[String],
        current_generation: Option<u64>,
    ) -> Option<(Option<String>, PendingPeerWork)> {
        let alive_set: HashSet<&str> = alive_peers.iter().map(String::as_str).collect();
        self.overflow_sweep
            .retain(|peer| alive_set.contains(peer.as_str()));
        self.overflow_synced_peers
            .retain(|peer, _| alive_set.contains(peer.as_str()));

        let has_overflow = self.peer_overflow_full_sync || !self.overflow_sweep.is_empty();
        let force_overflow =
            has_overflow && self.dispatches_since_overflow_sweep >= MAX_PENDING_REPAIR_PEERS;
        if !force_overflow {
            if let Some((peer, work)) = self.by_peer.pop_front() {
                if has_overflow {
                    self.dispatches_since_overflow_sweep =
                        self.dispatches_since_overflow_sweep.saturating_add(1);
                }
                return Some((peer, work));
            }
        }

        let should_expand = self.peer_overflow_full_sync
            || (self.by_peer.is_empty() && self.overflow_rescan_on_drain);
        if should_expand {
            let early_sweep = !self.by_peer.is_empty();
            self.peer_overflow_full_sync = false;
            self.overflow_rescan_on_drain = early_sweep;
            let mut seen: HashSet<String> = if early_sweep {
                self.overflow_synced_peers
                    .iter()
                    .filter(|(_, gen)| current_generation == Some(**gen))
                    .map(|(peer, _)| peer.clone())
                    .collect()
            } else {
                std::mem::take(&mut self.overflow_synced_peers)
                    .into_iter()
                    .filter(|(_, gen)| current_generation == Some(*gen))
                    .map(|(peer, _)| peer)
                    .collect()
            };
            for existing in &self.overflow_sweep {
                seen.insert(existing.clone());
            }
            for peer in alive_peers {
                if seen.insert(peer.clone()) {
                    self.overflow_sweep.push_back(peer.clone());
                }
            }
        }

        self.dispatches_since_overflow_sweep = 0;
        if let Some(peer) = self.overflow_sweep.pop_front() {
            return Some((Some(peer), PendingPeerWork::FullSync));
        }
        self.by_peer.pop_front()
    }
}

/// Bounded collector for unknown hashes within one inbound `td:` batch.
/// Stops collecting once `MAX_TARGETED_REPAIR_HASHES` distinct hashes are seen
/// so large batches do not pay quadratic deduplication cost.
#[derive(Default)]
struct UnknownBatch {
    hashes: Vec<u64>,
    seen: HashSet<u64>,
    full_sync: bool,
    first_hash: u64,
}

impl UnknownBatch {
    /// Record one unknown hash from the current `td:` batch.
    fn push(&mut self, hash: u64) {
        if self.first_hash == 0 {
            self.first_hash = hash;
        }
        if self.full_sync || !self.seen.insert(hash) {
            return;
        }
        if self.hashes.len() >= MAX_TARGETED_REPAIR_HASHES {
            self.full_sync = true;
            self.hashes.clear();
            self.seen.clear();
            return;
        }
        self.hashes.push(hash);
    }

    fn is_empty(&self) -> bool {
        !self.full_sync && self.hashes.is_empty()
    }
}

/// Lazy iterator resolving targeted hashes one at a time via
/// [`TreeHandle::lookup_repair_entry`] so multi-hash requests never materialize
/// the entire batch into memory before window limits apply. Carries the exact
/// next index into the original hash list so retries and continuations resume
/// in O(1) without shifting when earlier hashes are evicted.
///
/// When every requested hash resolves locally, the stream stays purely targeted
/// and never opens a full tree walk. If any requested hash is missing from the
/// hash index (for example an unhashed split node on a fallback peer, an
/// evicted entry, or a [`TreeHandle`] without a hash index), the iterator
/// lazily transitions to [`TreeHandle::open_repair_stream`] and signals
/// `switched_to_full = true` on its first fallback item so [`PagingIter`]
/// switches continuation cursors to [`RepairStreamMode::Full`].
struct TargetedLookupIter {
    tree: Arc<dyn TreeHandle>,
    model_id: String,
    tree_kind: TreeKind,
    hashes: Vec<u64>,
    next_index: usize,
    fallback: Option<Box<dyn Iterator<Item = RepairEntry> + Send>>,
    fallback_started: bool,
}

impl Iterator for TargetedLookupIter {
    type Item = RepairStreamItem;

    fn next(&mut self) -> Option<RepairStreamItem> {
        if let Some(full) = self.fallback.as_mut() {
            let entry = full.next()?;
            let switched_to_full = !self.fallback_started;
            self.fallback_started = true;
            return Some(RepairStreamItem {
                entry,
                next_offset: None,
                switched_to_full,
            });
        }

        if let Some(&hash) = self.hashes.get(self.next_index) {
            self.next_index += 1;
            if let Some(entry) = self
                .tree
                .lookup_repair_entry(&self.model_id, self.tree_kind, hash)
            {
                return Some(RepairStreamItem {
                    entry,
                    next_offset: Some(self.next_index as u64),
                    switched_to_full: false,
                });
            }
            // At least one requested hash is missing from the hash index: fall
            // back to a windowed full walk so unhashed split nodes and other
            // non-indexed entries are never silently dropped.
            self.next_index = self.hashes.len();
            let mut full = self
                .tree
                .open_repair_stream(&self.model_id, self.tree_kind)?;
            let entry = full.next()?;
            self.fallback = Some(full);
            self.fallback_started = true;
            return Some(RepairStreamItem {
                entry,
                next_offset: None,
                switched_to_full: true,
            });
        }
        None
    }
}

/// Parked multi-window iterator on the responder side, resumed in O(1) when the
/// requester pulls the matching `expected_cursor` without reopening the tree.
struct PausedWalk {
    expected_cursor: Vec<u8>,
    pager: PagingIter,
    parked_at: Instant,
}

/// Outcome of attempting to claim the next queued batch from `PendingRepair`.
enum NextPendingOutcome {
    /// A follow-up session was built and is ready to install and publish.
    Dispatched(Box<RepairProgress>, OutboundRepairRequest),
    /// Pending work exists, but no peers are currently alive; keep the queue
    /// parked until peers return.
    Deferred,
    /// No pending work remains; the `outstanding_repairs` slot may be removed.
    Empty,
}

/// Encoded request ready to publish after releasing the `outstanding_repairs`
/// shard lock.
struct OutboundRepairRequest {
    target: String,
    session_id: Uuid,
    bytes: Bytes,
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
    /// Responder-side parked iterators for multi-window repairs, bounded by
    /// `MAX_PAUSED_REPAIR_WALKS` and `PAUSED_REPAIR_WALK_TTL` under a single
    /// mutex so capacity checks, eviction, and insertion are atomic.
    paused_walks: Mutex<HashMap<(String, String, TreeKind), PausedWalk>>,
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
            paused_walks: Mutex::new(HashMap::new()),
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
        let mut unknown_string = UnknownBatch::default();
        let mut unknown_token = UnknownBatch::default();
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
                match delta.tree_kind {
                    TreeKind::String => unknown_string.push(delta.node_hash),
                    TreeKind::Token => unknown_token.push(delta.node_hash),
                }
            }
        }
        if !unknown_string.is_empty() {
            self.request_repair_for_unknown_batch(
                model_id,
                TreeKind::String,
                unknown_string,
                source_peer,
            );
        }
        if !unknown_token.is_empty() {
            self.request_repair_for_unknown_batch(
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
        let walk_key = (
            request.requester_peer_id.clone(),
            request.model_id.clone(),
            request.tree_kind,
        );
        let window_byte_cap = (self.tree_repair_pages.max_buffer_bytes() / 2)
            .clamp(TREE_REPAIR_PAGE_BYTE_CAP, TREE_REPAIR_WINDOW_MAX_BYTES);

        let mut pager = if let Some(mut parked) =
            self.take_paused_walk(&walk_key, request.cursor.as_deref(), &holds_key)
        {
            parked.resume_window(
                request.session_id,
                TREE_REPAIR_WINDOW_MAX_PAGES,
                window_byte_cap,
            );
            parked
        } else {
            let Some(fresh) = self.open_pager_for_request(&request, window_byte_cap, &holds_key)
            else {
                return;
            };
            fresh
        };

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

        if let Some(expected_cursor) = pager.paused_next_cursor.take() {
            self.park_paused_walk(walk_key, expected_cursor, pager, &holds_key);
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

    /// Build a fresh [`PagingIter`] for `request`, respecting legacy vs v2
    /// cursor negotiation and resolving targeted hash batches lazily. Returns
    /// `None` when a v2 cursor is oversized or malformed so the request is
    /// rejected instead of acknowledged.
    fn open_pager_for_request(
        &self,
        request: &TreeRepairRequest,
        window_byte_cap: usize,
        holds_key: &impl Fn() -> bool,
    ) -> Option<PagingIter> {
        match parse_cursor(request.cursor.as_deref()) {
            ParsedCursor::Invalid => {
                warn!(
                    session_id = %request.session_id,
                    model_id = %request.model_id,
                    kind = ?request.tree_kind,
                    requester = %request.requester_peer_id,
                    "rejecting TreeRepairRequest with oversized or malformed v2 cursor",
                );
                None
            }
            ParsedCursor::Legacy { offset } => {
                let stream = self
                    .tree
                    .open_repair_stream(&request.model_id, request.tree_kind)
                    .unwrap_or_else(|| Box::new(std::iter::empty()));
                Some(PagingIter::new(
                    stream,
                    request.session_id,
                    request.model_id.clone(),
                    request.tree_kind,
                    TREE_REPAIR_PAGE_BYTE_CAP,
                    offset,
                    holds_key,
                ))
            }
            ParsedCursor::V2 {
                offset: _,
                mode: RepairStreamMode::Full,
            } => {
                // `take_paused_walk` returned `None` (either initial window or
                // the parked iterator expired/was evicted). Restart from offset
                // 0 rather than skipping by a stale entry count so concurrent
                // evictions can never shift an unsent prefix into a skipped
                // range.
                let stream = self
                    .tree
                    .open_repair_stream(&request.model_id, request.tree_kind)
                    .unwrap_or_else(|| Box::new(std::iter::empty()));
                Some(
                    PagingIter::new(
                        stream,
                        request.session_id,
                        request.model_id.clone(),
                        request.tree_kind,
                        TREE_REPAIR_PAGE_BYTE_CAP,
                        0,
                        holds_key,
                    )
                    .with_window(
                        TREE_REPAIR_WINDOW_MAX_PAGES,
                        window_byte_cap,
                        RepairStreamMode::Full,
                    ),
                )
            }
            ParsedCursor::V2 {
                offset,
                mode: RepairStreamMode::Targeted(hashes),
            } => {
                let start_index = usize::try_from(offset)
                    .unwrap_or(hashes.len())
                    .min(hashes.len());
                let iter = TargetedLookupIter {
                    tree: Arc::clone(&self.tree),
                    model_id: request.model_id.clone(),
                    tree_kind: request.tree_kind,
                    hashes: hashes.clone(),
                    next_index: start_index,
                    fallback: None,
                    fallback_started: false,
                };
                // Resume directly at `start_index` in the original hash list:
                // O(1) when all requested hashes hit locally, and lazily falls
                // back to a windowed full walk if any hash is missing from the
                // hash index (e.g. unhashed split node or evicted entry).
                Some(
                    PagingIter::from_targeted(
                        Box::new(iter),
                        request.session_id,
                        request.model_id.clone(),
                        request.tree_kind,
                        TREE_REPAIR_PAGE_BYTE_CAP,
                        start_index as u64,
                        holds_key,
                    )
                    .with_window(
                        TREE_REPAIR_WINDOW_MAX_PAGES,
                        window_byte_cap,
                        RepairStreamMode::Targeted(hashes),
                    ),
                )
            }
        }
    }

    /// Atomically verify walk ownership and take a parked iterator if its
    /// `expected_cursor` matches `cursor` and it has not expired. Only the
    /// current walk owner removes the entry for `walk_key`, so a superseded
    /// responder cannot evict a newer task's parked walk.
    fn take_paused_walk(
        &self,
        walk_key: &(String, String, TreeKind),
        cursor: Option<&[u8]>,
        holds_key: &impl Fn() -> bool,
    ) -> Option<PagingIter> {
        let paused = {
            let mut walks = self.paused_walks.lock();
            if !holds_key() {
                return None;
            }
            walks.remove(walk_key)?
        };
        let expected = cursor?;
        if paused.expected_cursor.as_slice() != expected {
            return None;
        }
        if Instant::now().duration_since(paused.parked_at) > PAUSED_REPAIR_WALK_TTL {
            return None;
        }
        Some(paused.pager)
    }

    /// Atomically verify walk ownership and park a paused multi-window iterator
    /// under `walk_key`, evicting the oldest parked entry if
    /// `MAX_PAUSED_REPAIR_WALKS` is reached. Checking `holds_key` while holding
    /// `paused_walks` serializes parking against `take_paused_walk` (which runs
    /// after `ServingRepair::admit`), so a superseded responder can never
    /// overwrite a newer task's parked walk.
    fn park_paused_walk(
        &self,
        walk_key: (String, String, TreeKind),
        expected_cursor: Vec<u8>,
        pager: PagingIter,
        holds_key: &impl Fn() -> bool,
    ) {
        let mut walks = self.paused_walks.lock();
        if !holds_key() {
            return;
        }
        if walks.len() >= MAX_PAUSED_REPAIR_WALKS && !walks.contains_key(&walk_key) {
            if let Some(old_key) = walks
                .iter()
                .min_by_key(|(_, paused)| paused.parked_at)
                .map(|(key, _)| key.clone())
            {
                walks.remove(&old_key);
            }
        }
        walks.insert(
            walk_key,
            PausedWalk {
                expected_cursor,
                pager,
                parked_at: Instant::now(),
            },
        );
    }

    /// Evict parked responder walks older than `PAUSED_REPAIR_WALK_TTL`.
    fn prune_expired_paused_walks(&self, now: Instant) {
        self.paused_walks
            .lock()
            .retain(|_, paused| now.duration_since(paused.parked_at) <= PAUSED_REPAIR_WALK_TTL);
    }

    /// Choose an ALIVE peer from `alive` to send a repair request to. Prefers
    /// `preferred` (the delta producer or current window responder) when
    /// present, avoids `avoid` (the previous failed target) on retry when
    /// alternatives exist, and falls back to a random alive peer otherwise.
    fn pick_repair_peer_from(
        &self,
        alive: &[String],
        preferred: Option<&str>,
        avoid: Option<&str>,
    ) -> Option<String> {
        if let Some(pref) = preferred.filter(|p| !p.is_empty() && *p != self.node_name) {
            if alive.iter().any(|peer| peer == pref) {
                return Some(pref.to_owned());
            }
        }
        if let Some(prev) = avoid {
            let others: Vec<&String> = alive.iter().filter(|peer| peer.as_str() != prev).collect();
            if let Some(chosen) = others.choose(&mut rand::rng()) {
                return Some((*chosen).clone());
            }
        }
        alive.choose(&mut rand::rng()).cloned()
    }

    fn pick_repair_peer(&self, preferred: Option<&str>, avoid: Option<&str>) -> Option<String> {
        let alive = self.peers.alive_peers();
        self.pick_repair_peer_from(&alive, preferred, avoid)
    }

    /// Issue or enqueue a repair for `unknown` hashes observed in one `td:`
    /// batch. The first repair for an unseeded `(model_id, tree_kind)` requests
    /// a windowed full sync (preserving cold-start convergence); once seeded,
    /// subsequent misses issue O(1) targeted hash lookups. All state transitions
    /// run under a single `outstanding_repairs` entry lock so inbound deltas
    /// cannot race session completion.
    fn request_repair_for_unknown_batch(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        unknown: UnknownBatch,
        source_peer: Option<&str>,
    ) {
        let key = (model_id.to_string(), tree_kind);
        let outbound = match self.outstanding_repairs.entry(key.clone()) {
            DashMapEntry::Occupied(mut occupied) => {
                if matches!(
                    self.tree.tree_seed_state(model_id, tree_kind),
                    TreeSeedState::NoPolicy
                ) {
                    trace!(
                        model_id,
                        kind = ?tree_kind,
                        "no local cache-aware policy for model; skipping mesh tree repair",
                    );
                    None
                } else {
                    trace!(
                        model_id,
                        kind = ?tree_kind,
                        count = unknown.hashes.len(),
                        full_sync = unknown.full_sync,
                        "repair already in flight, queuing unknown hashes for follow-up",
                    );
                    let entry = occupied.get_mut();
                    let overflowed =
                        entry
                            .pending
                            .push(&unknown.hashes, unknown.full_sync, source_peer);
                    if overflowed && source_peer == Some(entry.target_peer_id.as_str()) {
                        entry.target_overflowed_during_sync = true;
                    }
                    if entry.waiting_for_peer {
                        self.advance_or_retire_slot(&key, occupied, Instant::now())
                    } else {
                        None
                    }
                }
            }
            DashMapEntry::Vacant(vacant) => {
                // Read seed state while holding the vacant entry lock so a
                // completing cold-start repair cannot mark the tree seeded and
                // release the slot between our check and mode selection.
                let seed_state = self.tree.tree_seed_state(&key.0, key.1);
                if matches!(seed_state, TreeSeedState::NoPolicy) {
                    trace!(
                        model_id,
                        kind = ?tree_kind,
                        "no local cache-aware policy for model; skipping mesh tree repair",
                    );
                    None
                } else {
                    let needs_full =
                        unknown.full_sync || matches!(seed_state, TreeSeedState::Unseeded(_));
                    let mode = if needs_full {
                        RepairStreamMode::Full
                    } else {
                        RepairStreamMode::Targeted(unknown.hashes)
                    };
                    match self.prepare_session(
                        &key,
                        mode,
                        unknown.first_hash,
                        source_peer,
                        PendingRepair::default(),
                        "tree repair request",
                    ) {
                        Some((progress, outbound)) => {
                            vacant.insert(progress);
                            Some(outbound)
                        }
                        None => None,
                    }
                }
            }
        };

        if let Some(outbound) = outbound {
            self.publish_repair_request(&outbound.target, outbound.session_id, outbound.bytes);
            debug!(
                model_id,
                kind = ?tree_kind,
                target = %outbound.target,
                session_id = %outbound.session_id,
                "sent tree repair request",
            );
        }
    }

    /// Encode a [`TreeRepairRequest`] for `key` addressed to `target`, logging
    /// a single warning and returning `None` if serialization fails.
    fn encode_repair_request(
        &self,
        session_id: Uuid,
        target: &str,
        key: &(String, TreeKind),
        cursor: Option<Vec<u8>>,
        trigger_hash: u64,
        label: &str,
    ) -> Option<Bytes> {
        let request = TreeRepairRequest {
            session_id,
            requester_peer_id: self.node_name.clone(),
            target_peer_id: target.to_owned(),
            model_id: key.0.clone(),
            tree_kind: key.1,
            cursor,
            reason: RepairReason::UnknownHash(trigger_hash),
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

    /// Build a fresh [`RepairProgress`] and its encoded [`OutboundRepairRequest`]
    /// for `key` addressed to `target` under `mode`.
    fn prepare_session_for_target(
        &self,
        key: &(String, TreeKind),
        target: String,
        mode: RepairStreamMode,
        trigger_hash: u64,
        pending: PendingRepair,
        label: &str,
    ) -> Option<(RepairProgress, OutboundRepairRequest)> {
        let is_full_sync = matches!(mode, RepairStreamMode::Full);
        let cursor = encode_v2_cursor(0, &mode);
        let session_id = Uuid::now_v7();
        let bytes = self.encode_repair_request(
            session_id,
            &target,
            key,
            Some(cursor.clone()),
            trigger_hash,
            label,
        )?;
        let progress = RepairProgress::with_request(
            session_id,
            target.clone(),
            Instant::now(),
            Some(cursor),
            trigger_hash,
            is_full_sync,
            pending,
        );
        Some((
            progress,
            OutboundRepairRequest {
                target,
                session_id,
                bytes,
            },
        ))
    }

    /// Build a fresh [`RepairProgress`] and its encoded [`OutboundRepairRequest`]
    /// for `key` under `mode`, preferring `preferred_peer` when alive.
    fn prepare_session(
        &self,
        key: &(String, TreeKind),
        mode: RepairStreamMode,
        trigger_hash: u64,
        preferred_peer: Option<&str>,
        pending: PendingRepair,
        label: &str,
    ) -> Option<(RepairProgress, OutboundRepairRequest)> {
        let Some(target) = self.pick_repair_peer(preferred_peer, None) else {
            warn!(
                model_id = %key.0,
                kind = ?key.1,
                "no alive peers to request repair from; will retry on next unknown delta",
            );
            return None;
        };
        self.prepare_session_for_target(key, target, mode, trigger_hash, pending, label)
    }

    /// Claim the next queued work item from `pending` (if any) and build the
    /// follow-up session while preserving remaining queued peers. If no peers
    /// are temporarily alive, leaves `pending` untouched and returns
    /// [`NextPendingOutcome::Deferred`] so membership recovery dispatches it.
    fn prepare_next_pending(
        &self,
        key: &(String, TreeKind),
        pending: &mut PendingRepair,
    ) -> NextPendingOutcome {
        if pending.is_empty() {
            return NextPendingOutcome::Empty;
        }
        let seed_state = self.tree.tree_seed_state(&key.0, key.1);
        let current_generation = match seed_state {
            TreeSeedState::Unseeded(g) | TreeSeedState::Seeded(g) => Some(g),
            TreeSeedState::NoPolicy => {
                *pending = PendingRepair::default();
                return NextPendingOutcome::Empty;
            }
        };
        let alive_peers = self.peers.alive_peers();
        if alive_peers.is_empty() {
            debug!(
                model_id = %key.0,
                kind = ?key.1,
                "no alive peers to dispatch queued repair; keeping pending queue until membership recovers",
            );
            return NextPendingOutcome::Deferred;
        }
        while let Some((source_peer, work)) = pending.pop_next(&alive_peers, current_generation) {
            let (mode, trigger_hash) = match work {
                PendingPeerWork::FullSync => (RepairStreamMode::Full, 0),
                PendingPeerWork::Hashes(hashes) if hashes.is_empty() => continue,
                PendingPeerWork::Hashes(hashes) => {
                    let first = hashes[0];
                    if matches!(seed_state, TreeSeedState::Seeded(_)) {
                        (RepairStreamMode::Targeted(hashes), first)
                    } else {
                        (RepairStreamMode::Full, first)
                    }
                }
            };
            let Some(target) =
                self.pick_repair_peer_from(&alive_peers, source_peer.as_deref(), None)
            else {
                return NextPendingOutcome::Deferred;
            };
            let remaining = std::mem::take(pending);
            match self.prepare_session_for_target(
                key,
                target,
                mode,
                trigger_hash,
                remaining,
                "follow-up tree repair request",
            ) {
                Some((progress, outbound)) => {
                    return NextPendingOutcome::Dispatched(Box::new(progress), outbound);
                }
                None => return NextPendingOutcome::Empty,
            }
        }
        NextPendingOutcome::Empty
    }

    /// Transition an occupied `outstanding_repairs` slot after its current
    /// session finishes or exhausts retries: dispatch the next queued origin,
    /// park the slot while no peers are alive, or remove it when empty.
    fn advance_or_retire_slot(
        &self,
        key: &(String, TreeKind),
        mut occupied: DashMapOccupiedEntry<'_, (String, TreeKind), RepairProgress>,
        now: Instant,
    ) -> Option<OutboundRepairRequest> {
        let entry = occupied.get_mut();
        match self.prepare_next_pending(key, &mut entry.pending) {
            NextPendingOutcome::Dispatched(next_progress, outbound) => {
                *entry = *next_progress;
                Some(outbound)
            }
            NextPendingOutcome::Deferred => {
                if !entry.waiting_for_peer {
                    let pending = std::mem::take(&mut entry.pending);
                    *entry = RepairProgress::waiting(now, pending);
                }
                None
            }
            NextPendingOutcome::Empty => {
                occupied.remove();
                None
            }
        }
    }

    /// Advance a completed repair window to its next continuation window, or
    /// retire the slot when no cache-aware policy remains or restart/failover
    /// budgets are exhausted. Returns `(outbound_window, outbound_followup)`.
    fn advance_continuation_window(
        &self,
        key: &(String, TreeKind),
        mut occupied: DashMapOccupiedEntry<'_, (String, TreeKind), RepairProgress>,
        session_id: Uuid,
        next_cursor: Vec<u8>,
        after_state: Option<TreeSeedState>,
    ) -> (Option<OutboundRepairRequest>, Option<OutboundRepairRequest>) {
        let current_state = after_state.unwrap_or_else(|| self.tree.tree_seed_state(&key.0, key.1));
        if matches!(current_state, TreeSeedState::NoPolicy) {
            debug!(
                model_id = %key.0,
                kind = ?key.1,
                %session_id,
                "no local cache-aware policy remains; stopping repair continuation",
            );
            occupied.remove();
            return (None, None);
        }

        let entry = occupied.get_mut();
        let prev_target = entry.target_peer_id.clone();
        let Some(target) = self.pick_repair_peer(Some(&prev_target), None) else {
            debug!(
                model_id = %key.0,
                kind = ?key.1,
                "no alive peer for next repair window; leaving session for retry scan",
            );
            return (None, None);
        };

        let same_peer = target == prev_target;
        let switched_to_full = cursor_v2_mode_tag(entry.base_cursor.as_deref())
            == Some(REPAIR_CURSOR_V2_MODE_TARGETED)
            && cursor_v2_mode_tag(Some(&next_cursor)) == Some(REPAIR_CURSOR_V2_MODE_FULL);
        let prev_offset = entry
            .base_cursor
            .as_deref()
            .map_or(0, |c| decode_cursor(Some(c)));
        let next_offset = decode_cursor(Some(&next_cursor));
        let (next_max_offset, next_restarts, next_retry_count, next_failovers) =
            entry.continuation_budgets(same_peer, switched_to_full, prev_offset, next_offset);

        if next_restarts > TREE_REPAIR_MAX_RETRIES || next_failovers > TREE_REPAIR_MAX_RETRIES {
            warn!(
                model_id = %key.0,
                kind = ?key.1,
                target = %target,
                restarts = next_restarts,
                failovers = next_failovers,
                max_offset = next_max_offset,
                "repair continuation exceeded restart or failover budget without advancing past high-water mark; retiring session",
            );
            return (
                None,
                self.advance_or_retire_slot(key, occupied, Instant::now()),
            );
        }

        let cursor = if same_peer {
            Some(next_cursor)
        } else {
            Some(reset_cursor_for_peer_change(Some(&next_cursor)))
        };
        let new_session_id = Uuid::now_v7();
        let trigger_hash = entry.trigger_hash;
        let is_full_sync = entry.is_full_sync;
        let applied_entries = entry.applied_entries;
        let seed_generation = entry.seed_generation;
        let target_overflowed_during_sync = entry.target_overflowed_during_sync;
        let Some(bytes) = self.encode_repair_request(
            new_session_id,
            &target,
            key,
            cursor.clone(),
            trigger_hash,
            "continuation repair request",
        ) else {
            return (None, None);
        };

        let pending = std::mem::take(&mut entry.pending);
        let mut next_progress = RepairProgress::with_request(
            new_session_id,
            target.clone(),
            Instant::now(),
            cursor,
            trigger_hash,
            is_full_sync,
            pending,
        );
        next_progress.applied_entries = if same_peer { applied_entries } else { 0 };
        next_progress.seed_generation = if same_peer {
            seed_generation
        } else {
            SeedGeneration::Pending
        };
        next_progress.target_overflowed_during_sync = same_peer && target_overflowed_during_sync;
        next_progress.max_offset_reached = next_max_offset;
        next_progress.window_restarts = next_restarts;
        next_progress.retry_count = next_retry_count;
        next_progress.failover_count = next_failovers;
        *entry = next_progress;

        (
            Some(OutboundRepairRequest {
                target,
                session_id: new_session_id,
                bytes,
            }),
            None,
        )
    }

    /// Decode an incoming `tree:page:` payload, validate it
    /// against the in-flight session, dedupe by `page_index`,
    /// apply via [`TreeHandle::apply_repair_page`], and atomically advance to
    /// the next window, claim the next queued peer batch, or retire the slot.
    fn handle_incoming_repair_page(&self, fragments: &[Bytes]) {
        let Some(page) = decode::<TreeRepairPage>(fragments, |err| {
            warn!(%err, "failed to decode TreeRepairPage");
        }) else {
            return;
        };

        let key = (page.model_id.clone(), page.tree_kind);
        let mut outbound_window: Option<OutboundRepairRequest> = None;
        let mut outbound_followup: Option<OutboundRepairRequest> = None;

        match self.outstanding_repairs.entry(key.clone()) {
            DashMapEntry::Vacant(_) => {
                debug!(
                    model_id = %page.model_id,
                    kind = ?page.tree_kind,
                    session_id = %page.session_id,
                    page_index = page.page_index,
                    "received tree:page: with no matching outstanding session; dropping",
                );
                return;
            }
            DashMapEntry::Occupied(mut occupied) => {
                let entry = occupied.get_mut();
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

                let gen_of = |state: TreeSeedState| match state {
                    TreeSeedState::Unseeded(g) | TreeSeedState::Seeded(g) => Some(g),
                    TreeSeedState::NoPolicy => None,
                };
                let before_gen = entry
                    .is_full_sync
                    .then(|| gen_of(self.tree.tree_seed_state(&key.0, key.1)))
                    .flatten();
                let applied = self.tree.apply_repair_page(&page);
                let after_state = entry
                    .is_full_sync
                    .then(|| self.tree.tree_seed_state(&key.0, key.1));
                let after_gen = after_state.and_then(gen_of);
                if entry.is_full_sync {
                    entry.seed_generation =
                        entry.seed_generation.record_page(before_gen, after_gen);
                }
                entry.applied_entries = entry.applied_entries.saturating_add(applied);
                entry
                    .applied
                    .insert(page.page_index, page.next_cursor.clone());
                entry.last_activity_at = Instant::now();
                let is_last = page.is_last;
                if is_last {
                    entry.terminal_page_index = Some(page.page_index);
                }
                let is_complete = entry.is_contiguously_complete();
                let continuation_cursor = if is_complete {
                    entry.terminal_next_cursor()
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
                    has_more_windows = continuation_cursor.is_some(),
                    "applied tree:page:",
                );

                if is_complete {
                    if let Some(next_cursor) = continuation_cursor {
                        (outbound_window, outbound_followup) = self.advance_continuation_window(
                            &key,
                            occupied,
                            page.session_id,
                            next_cursor,
                            after_state,
                        );
                    } else {
                        if entry.is_full_sync {
                            if let SeedGeneration::Valid(generation) = entry.seed_generation {
                                if !entry.target_overflowed_during_sync {
                                    entry.pending.record_full_sync_completed(
                                        &entry.target_peer_id,
                                        generation,
                                    );
                                }
                                if entry.applied_entries > 0 {
                                    self.tree.mark_tree_seeded(&key.0, key.1, generation);
                                }
                            }
                        }
                        debug!(
                            model_id = %page.model_id,
                            kind = ?page.tree_kind,
                            session_id = %page.session_id,
                            "repair session complete",
                        );
                        outbound_followup =
                            self.advance_or_retire_slot(&key, occupied, Instant::now());
                    }
                }
            }
        }

        if let Some(outbound) = outbound_window {
            self.publish_repair_request(&outbound.target, outbound.session_id, outbound.bytes);
            debug!(
                model_id = %key.0,
                kind = ?key.1,
                target = %outbound.target,
                new_session_id = %outbound.session_id,
                "requested next tree repair window",
            );
        }
        if let Some(outbound) = outbound_followup {
            self.publish_repair_request(&outbound.target, outbound.session_id, outbound.bytes);
            debug!(
                model_id = %key.0,
                kind = ?key.1,
                target = %outbound.target,
                session_id = %outbound.session_id,
                "sent queued follow-up tree repair request",
            );
        }
    }

    /// Scan `outstanding_repairs` for sessions older than
    /// `retry_timeout` and reissue them (up to `max_retries`).
    /// When a session has already made progress on its responder and that
    /// responder is still alive on its first timeout, retries the same peer
    /// from `resume_cursor`. Whenever switching to a different peer, restarts
    /// from offset 0 so a cursor into the old peer's tree is never replayed
    /// against a different tree. On retry exhaustion, retires only the failed
    /// session and dispatches the next queued origin peer (if any).
    fn scan_for_retries(&self, now: Instant, retry_timeout: Duration, max_retries: u32) {
        self.prune_expired_paused_walks(now);

        // Snapshot keys that look stale to avoid holding shard locks across
        // iteration.
        let stale_keys: Vec<(String, TreeKind)> = self
            .outstanding_repairs
            .iter()
            .filter(|e| {
                let p = e.value();
                p.waiting_for_peer || now.duration_since(p.last_activity_at) >= retry_timeout
            })
            .map(|e| e.key().clone())
            .collect();

        for key in stale_keys {
            let mut outbound: Option<(OutboundRepairRequest, Option<(u32, u128)>)> = None;

            if let DashMapEntry::Occupied(mut occupied) =
                self.outstanding_repairs.entry(key.clone())
            {
                if occupied.get().waiting_for_peer {
                    outbound = self
                        .advance_or_retire_slot(&key, occupied, now)
                        .map(|req| (req, None));
                } else {
                    let progress = occupied.get_mut();
                    if now.duration_since(progress.last_activity_at) < retry_timeout {
                        continue;
                    }
                    if matches!(
                        self.tree.tree_seed_state(&key.0, key.1),
                        TreeSeedState::NoPolicy
                    ) {
                        debug!(
                            model_id = %key.0,
                            kind = ?key.1,
                            "no local cache-aware policy remains; retiring stalled repair session",
                        );
                        occupied.remove();
                        continue;
                    }
                    let session_age_ms = now.duration_since(progress.started_at).as_millis();

                    if progress.retry_count >= max_retries {
                        let retry_count = progress.retry_count;
                        error!(
                            model_id = %key.0,
                            kind = ?key.1,
                            retry_count,
                            session_age_ms,
                            "tree repair session exceeded max retries; giving up. \
                             Next unknown-hash delta will restart from scratch.",
                        );
                        outbound = self
                            .advance_or_retire_slot(&key, occupied, now)
                            .map(|req| (req, None));
                    } else {
                        let prev_target = progress.target_peer_id.clone();
                        let resume_cursor = progress.resume_cursor();
                        let prefer_same_peer = progress.retry_count == 0
                            && (progress.has_progress() || !progress.is_full_sync);
                        let target = if prefer_same_peer {
                            self.pick_repair_peer(Some(&prev_target), None)
                        } else {
                            self.pick_repair_peer(None, Some(&prev_target))
                        };
                        let Some(target) = target else {
                            debug!(
                                model_id = %key.0,
                                kind = ?key.1,
                                "no alive peers to retry repair request; will re-check next scan",
                            );
                            continue;
                        };

                        // Keep the resume cursor when retrying the same peer
                        // (legacy responders skip by its offset; v2 responders
                        // match a parked walk or restart cleanly from offset 0);
                        // switching to a different peer always restarts at 0
                        // while preserving the logical high-water mark and
                        // bounded failover count across the repair.
                        let same_peer = target == prev_target;
                        let next_failovers = if same_peer {
                            progress.failover_count
                        } else {
                            progress.failover_count.saturating_add(1)
                        };
                        if !same_peer && next_failovers > max_retries {
                            error!(
                                model_id = %key.0,
                                kind = ?key.1,
                                failovers = next_failovers,
                                session_age_ms,
                                "tree repair session exceeded max failovers; giving up. \
                                 Next unknown-hash delta will restart from scratch.",
                            );
                            outbound = self
                                .advance_or_retire_slot(&key, occupied, now)
                                .map(|req| (req, None));
                        } else {
                            let retry_cursor = if same_peer {
                                resume_cursor
                            } else {
                                Some(reset_cursor_for_peer_change(resume_cursor.as_deref()))
                            };
                            let new_session_id = Uuid::now_v7();
                            let next_retry = progress.retry_count + 1;
                            let trigger_hash = progress.trigger_hash;
                            let is_full_sync = progress.is_full_sync;
                            let (applied_entries, seed_generation, target_overflowed_during_sync) =
                                if same_peer {
                                    (
                                        progress.applied_entries,
                                        progress.seed_generation,
                                        progress.target_overflowed_during_sync,
                                    )
                                } else {
                                    (0, SeedGeneration::Pending, false)
                                };
                            let max_offset_reached = progress.max_offset_reached;
                            let window_restarts = progress.window_restarts;
                            if let Some(bytes) = self.encode_repair_request(
                                new_session_id,
                                &target,
                                &key,
                                retry_cursor.clone(),
                                trigger_hash,
                                "retry repair request",
                            ) {
                                let pending = std::mem::take(&mut progress.pending);
                                *progress = RepairProgress {
                                    session_id: new_session_id,
                                    target_peer_id: target.clone(),
                                    started_at: now,
                                    last_activity_at: now,
                                    retry_count: next_retry,
                                    base_cursor: retry_cursor,
                                    trigger_hash,
                                    is_full_sync,
                                    applied_entries,
                                    seed_generation,
                                    max_offset_reached,
                                    window_restarts,
                                    failover_count: next_failovers,
                                    target_overflowed_during_sync,
                                    waiting_for_peer: false,
                                    applied: BTreeMap::new(),
                                    terminal_page_index: None,
                                    pending,
                                };
                                outbound = Some((
                                    OutboundRepairRequest {
                                        target,
                                        session_id: new_session_id,
                                        bytes,
                                    },
                                    Some((next_retry, session_age_ms)),
                                ));
                            }
                        }
                    }
                }
            }

            if let Some((req, retry_meta)) = outbound {
                self.publish_repair_request(&req.target, req.session_id, req.bytes);
                if let Some((retry_count, session_age_ms)) = retry_meta {
                    debug!(
                        model_id = %key.0,
                        kind = ?key.1,
                        target = %req.target,
                        new_session_id = %req.session_id,
                        retry_count,
                        session_age_ms,
                        "reissued repair request",
                    );
                } else {
                    debug!(
                        model_id = %key.0,
                        kind = ?key.1,
                        target = %req.target,
                        session_id = %req.session_id,
                        "dispatched next queued producer after retry exhaustion",
                    );
                }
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
