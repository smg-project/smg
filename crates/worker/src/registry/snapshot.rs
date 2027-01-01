use std::{
    fmt,
    sync::{
        atomic::{fence, Ordering},
        Arc, OnceLock,
    },
};

use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use super::{ConnectionMode, Generation, RuntimeType, Worker, WorkerType};
use crate::{
    identity::running_window::{DecodeWindowBound, DecodeWindowBucket, WindowSource},
    inference_pool::{is_inference_pool_spec, InferencePoolKey, INFERENCE_POOL_LABEL},
    labels::{accepts_media_refs, runs_gateway_pipeline, worker_language_model_only},
    pd::pairing::{PdPairing, PdPairingMode},
    realtime::RealtimeOperation,
    runtime::PoolRoutingSummary,
    worker::ProviderType,
    UNKNOWN_MODEL_ID,
};

type Workers = Arc<[Arc<dyn Worker>]>;

type Wire = (RuntimeType, ConnectionMode);
type WirePool = (Workers, Option<Arc<PoolRoutingSummary>>);

type RanksByUrl = FxHashMap<Box<str>, Box<[Arc<dyn Worker>]>>;
/// Key of a provider group: its `(worker type, wire)` bucket, its workers' effective provider, and
/// whether they are providerless workers whose card names that provider. A router that takes
/// `None` takes such workers too.
type ProviderGroup = ((WorkerType, Wire), Option<ProviderType>, bool);
/// Provider groups in order of first appearance. A request judges each group by its key alone and
/// reads no worker of a group it refuses.
type ProviderGroups = Vec<(ProviderGroup, Vec<Arc<dyn Worker>>)>;

const PAIRED_UNPINNED: u8 = 1;
const PAIRED_PINNED: u8 = 2;
// One `by_runtime` bucket per `RuntimeType`. The match below stops compiling when a variant is
// added; raise this bound with it, or `grpc_decode_windows` answers `None` past this many runtimes.
const MAX_RUNTIME_BUCKETS: usize = 8;
const _: fn(RuntimeType) -> usize = |rt| match rt {
    RuntimeType::Unspecified => 0,
    RuntimeType::Sglang => 1,
    RuntimeType::Vllm => 2,
    RuntimeType::Trtllm => 3,
    RuntimeType::Mlx => 4,
    RuntimeType::TokenSpeed => 5,
    RuntimeType::Generic => 6,
    RuntimeType::External => 7,
};

#[derive(Debug, Default)]
struct GrpcDecodeWindows {
    by_runtime: Box<[(RuntimeType, Arc<DecodeWindowBucket>)]>,
    by_wire: Box<[(Wire, Arc<DecodeWindowBucket>)]>,
}

fn push_member<K: Copy + Eq>(groups: &mut Vec<(K, Vec<usize>)>, key: K, idx: usize) {
    match groups.iter_mut().find(|(k, _)| *k == key) {
        Some((_, indices)) => indices.push(idx),
        None => groups.push((key, vec![idx])),
    }
}

#[derive(Clone, Copy)]
enum DecodeWindow<'a> {
    Fixed(u16),
    Reported(WindowSource<'a>),
    Untracked,
}

fn build_mode_bucket(
    facts: &[(Wire, &PdPairing, DecodeWindow<'_>)],
    indices: &[usize],
) -> Arc<DecodeWindowBucket> {
    if indices
        .iter()
        .any(|&i| matches!(facts[i].2, DecodeWindow::Untracked))
    {
        return DecodeWindowBucket::new(None);
    }
    let fixed_max = indices
        .iter()
        .filter_map(|&i| match facts[i].2 {
            DecodeWindow::Fixed(w) => Some(w),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let tracked = DecodeWindowBucket::new(Some(fixed_max));
    for &i in indices {
        if let DecodeWindow::Reported(source) = facts[i].2 {
            source.attach(&tracked);
        }
    }
    tracked
}

fn build_grpc_decode_windows(
    prefills: &[Arc<dyn Worker>],
    decodes: &[Arc<dyn Worker>],
) -> [Arc<GrpcDecodeWindows>; PdPairingMode::COUNT] {
    let empty = Arc::new(GrpcDecodeWindows::default());
    if prefills.is_empty() || decodes.is_empty() {
        return std::array::from_fn(|_| Arc::clone(&empty));
    }
    let conn_bit = |mode| match mode {
        ConnectionMode::Http => 1u8,
        ConnectionMode::Grpc => 2,
        ConnectionMode::Zmq => 4,
    };
    let mut prefill_groups: FxHashMap<&PdPairing, u8> = FxHashMap::default();
    for p in prefills {
        *prefill_groups.entry(p.pd_pairing()).or_default() |= conn_bit(*p.connection_mode());
    }
    let facts: Vec<(Wire, &PdPairing, DecodeWindow<'_>)> = decodes
        .iter()
        .map(|d| {
            let window = match (d.metadata().running_window, d.reported_window()) {
                (None, Some(source)) => DecodeWindow::Reported(source),
                (None, None) => DecodeWindow::Untracked,
                (Some(_), _) if d.running_window_moves().is_some() => DecodeWindow::Untracked,
                (Some(w), _) if d.max_running_requests() == Some(w) => DecodeWindow::Fixed(w),
                (Some(_), _) => DecodeWindow::Untracked,
            };
            (RoutingSnapshot::wire_of(d.as_ref()), d.pd_pairing(), window)
        })
        .collect();
    let mut out = std::array::from_fn(|_| Arc::clone(&empty));
    let mut built: Vec<(Vec<u8>, Arc<GrpcDecodeWindows>)> = Vec::new();
    for mode in [
        PdPairingMode::Off,
        PdPairingMode::Lenient,
        PdPairingMode::Strict,
    ] {
        let mut flags = vec![0u8; decodes.len()];
        for (i, &((d_rt, d_conn), d_desc, _)) in facts.iter().enumerate() {
            let d_bit = conn_bit(d_conn);
            let mut flag = 0u8;
            for (&p_desc, &p_conns) in &prefill_groups {
                if p_desc.runtime() != d_rt || p_desc.mismatch(d_desc, mode).is_some() {
                    continue;
                }
                flag |= PAIRED_UNPINNED;
                if (p_conns & d_bit) != 0 {
                    flag |= PAIRED_PINNED;
                    break;
                }
            }
            flags[i] = flag;
        }
        if flags.iter().all(|&f| f == 0) {
            continue;
        }
        out[mode.index()] = match built.iter().find(|(prev, _)| *prev == flags) {
            Some((_, existing)) => Arc::clone(existing),
            None => {
                let (mut rt_members, mut wire_members) = (Vec::new(), Vec::new());
                for (i, &f) in flags.iter().enumerate() {
                    if (f & PAIRED_UNPINNED) != 0 {
                        push_member(&mut rt_members, facts[i].0 .0, i);
                    }
                    if (f & PAIRED_PINNED) != 0 {
                        push_member(&mut wire_members, facts[i].0, i);
                    }
                }
                let by_runtime: Box<[_]> = rt_members
                    .iter()
                    .map(|(rt, idxs)| (*rt, build_mode_bucket(&facts, idxs)))
                    .collect();
                let by_wire: Box<[_]> = wire_members
                    .iter()
                    .map(|(wire, idxs)| {
                        let bucket = rt_members
                            .iter()
                            .zip(&*by_runtime)
                            .find(|((rt, r_idxs), _)| *rt == wire.0 && r_idxs == idxs)
                            .map_or_else(
                                || build_mode_bucket(&facts, idxs),
                                |(_, (_, b))| Arc::clone(b),
                            );
                        (*wire, bucket)
                    })
                    .collect();
                let summary = Arc::new(GrpcDecodeWindows {
                    by_runtime,
                    by_wire,
                });
                built.push((flags, Arc::clone(&summary)));
                summary
            }
        };
    }
    out
}

fn build_http_pd_paired(
    prefills: &[Arc<dyn Worker>],
    decodes: &[Arc<dyn Worker>],
) -> [bool; PdPairingMode::COUNT] {
    if prefills.is_empty() || decodes.is_empty() {
        return [false; PdPairingMode::COUNT];
    }
    let p_descs: FxHashSet<&PdPairing> = prefills.iter().map(|w| w.pd_pairing()).collect();
    let d_descs: FxHashSet<&PdPairing> = decodes.iter().map(|w| w.pd_pairing()).collect();
    let mut paired = [false; PdPairingMode::COUNT];
    for mode in [
        PdPairingMode::Off,
        PdPairingMode::Lenient,
        PdPairingMode::Strict,
    ] {
        paired[mode.index()] = p_descs
            .iter()
            .any(|&p| d_descs.iter().any(|&d| p.mismatch(d, mode).is_none()));
    }
    paired
}

/// A request that names no model is placed under the primary model even where its cards leave that
/// model out.
pub(crate) fn any_model_shown(worker: &dyn Worker, pick: &mut dyn FnMut(&str) -> bool) -> bool {
    worker.any_model(&mut |card| pick(&card.id)) || pick(worker.model_id())
}

/// A routing pool, set by a worker's transport and role, with external providers in a pool apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoutingPool {
    HttpRegular,
    GrpcPipelineRegular,
    GrpcPrefill,
    GrpcDecode,
    GrpcEncode,
    HttpPrefill,
    HttpDecode,
    External,
}

impl RoutingPool {
    pub const COUNT: usize = Self::External as usize + 1;

    pub const fn index(self) -> usize {
        self as usize
    }

    fn of(worker: &dyn Worker, runtime: RuntimeType) -> Option<Self> {
        use ConnectionMode::{Grpc, Http, Zmq};
        use WorkerType::{Decode, Encode, Prefill, Regular};

        Some(match (*worker.worker_type(), *worker.connection_mode()) {
            (Regular, Http) => Self::HttpRegular,
            (Regular, Grpc | Zmq) => Self::GrpcPipelineRegular,
            (Prefill, Http) => Self::HttpPrefill,
            (Decode, Http) => Self::HttpDecode,
            (Encode, Http) => return None,
            // Only TokenSpeed's ZMQ wire carries the disaggregation rendezvous.
            (_, Zmq) if runtime != RuntimeType::TokenSpeed => return None,
            (Prefill, Grpc | Zmq) => Self::GrpcPrefill,
            (Decode, Grpc | Zmq) => Self::GrpcDecode,
            (Encode, Grpc | Zmq) => Self::GrpcEncode,
        })
    }

    pub fn matches(self, worker: &dyn Worker) -> bool {
        let runtime = worker.metadata().spec.runtime_type;
        match self {
            Self::External => runtime == RuntimeType::External,
            _ => Self::of(worker, runtime) == Some(self),
        }
    }
}

/// Counts of one inference pool's regular HTTP and gRPC workers, and whether the pool shows more
/// than one model.
#[derive(Debug, Default)]
pub struct InferencePoolCounts {
    http: usize,
    grpc: usize,
    sglang_grpc_regular: usize,
    has_sglang_grpc: bool,
    model: Option<String>,
    multiple_models: bool,
}

impl InferencePoolCounts {
    fn add(&mut self, worker: &dyn Worker, pool: Option<RoutingPool>, sglang_grpc: bool) {
        self.has_sglang_grpc |= sglang_grpc;
        match pool {
            Some(RoutingPool::HttpRegular) => self.http += 1,
            Some(RoutingPool::GrpcPipelineRegular) => {
                self.grpc += 1;
                self.sglang_grpc_regular += usize::from(sglang_grpc);
            }
            _ => {}
        }
        if !self.multiple_models {
            let mut has_card = false;
            let mut second = |id: &str| {
                id != UNKNOWN_MODEL_ID && self.model.get_or_insert_with(|| id.to_owned()) != id
            };
            self.multiple_models = worker.any_model(&mut |card| {
                has_card = true;
                second(&card.id)
            }) || (!has_card && second(worker.model_id()));
        }
    }

    pub fn http(&self) -> usize {
        self.http
    }

    pub fn grpc(&self) -> usize {
        self.grpc
    }

    pub fn sglang_grpc_regular(&self) -> usize {
        self.sglang_grpc_regular
    }

    pub fn has_sglang_grpc(&self) -> bool {
        self.has_sglang_grpc
    }

    pub fn multiple_models(&self) -> bool {
        self.multiple_models
    }

    pub fn sole_model(&self) -> Option<&str> {
        self.model.as_deref().filter(|_| !self.multiple_models)
    }
}

#[derive(Default)]
struct FleetProviderIndex {
    providers: FxHashMap<(WorkerType, Wire), Option<Option<ProviderType>>>,
    model_providers: FxHashMap<Box<str>, ProviderGroups>,
    wildcard_workers: ProviderGroups,
}

fn group_workers(groups: &mut ProviderGroups, key: ProviderGroup) -> &mut Vec<Arc<dyn Worker>> {
    let at = groups.iter().position(|(k, _)| *k == key);
    let at = at.unwrap_or_else(|| {
        groups.push((key, Vec::new()));
        groups.len() - 1
    });
    &mut groups[at].1
}

/// Non-zero 64-bit FNV-1a fingerprint of `url` (mapping `0` to `1`).
#[inline]
#[must_use]
pub fn url_fingerprint(url: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in url.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if hash == 0 {
        1
    } else {
        hash
    }
}

#[inline]
fn worker_address(worker: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(worker).cast::<()>().addr()
}

fn build_url_fingerprints(workers: &[Arc<dyn Worker>]) -> FxHashMap<u64, usize> {
    let mut map = FxHashMap::with_capacity_and_hasher(workers.len(), FxBuildHasher);
    for (place, worker) in workers.iter().enumerate() {
        map.entry(url_fingerprint(worker.url())).or_insert(place);
    }
    map
}

/// Per-pool O(1) lookup indexes over one published worker list.
pub struct PoolMemberIndex {
    workers: Workers,
    by_url_fingerprint: OnceLock<FxHashMap<u64, usize>>,
    by_address: OnceLock<FxHashMap<usize, usize>>,
}

impl fmt::Debug for PoolMemberIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolMemberIndex")
            .field("len", &self.workers.len())
            .field(
                "by_url_fingerprint",
                &self.by_url_fingerprint.get().is_some(),
            )
            .field("by_address", &self.by_address.get().is_some())
            .finish()
    }
}

impl PoolMemberIndex {
    /// Builds a pool index with both its URL-fingerprint and pointer maps populated up front.
    #[must_use]
    pub fn from_workers(workers: &Workers) -> Arc<Self> {
        let mut by_url_fingerprint =
            FxHashMap::with_capacity_and_hasher(workers.len(), FxBuildHasher);
        let mut by_address = FxHashMap::with_capacity_and_hasher(workers.len(), FxBuildHasher);
        for (place, worker) in workers.iter().enumerate() {
            by_url_fingerprint
                .entry(url_fingerprint(worker.url()))
                .or_insert(place);
            by_address.entry(worker_address(worker)).or_insert(place);
        }
        Arc::new(Self {
            workers: Arc::clone(workers),
            by_url_fingerprint: OnceLock::from(by_url_fingerprint),
            by_address: OnceLock::from(by_address),
        })
    }

    /// Creates a pool index whose URL-fingerprint and pointer maps populate lazily on first use.
    #[must_use]
    pub fn lazy(workers: &Workers) -> Arc<Self> {
        Arc::new(Self {
            workers: Arc::clone(workers),
            by_url_fingerprint: OnceLock::new(),
            by_address: OnceLock::new(),
        })
    }

    /// Whether this index covers the exact worker sequence of `workers`.
    #[inline]
    #[must_use]
    pub fn covers(&self, workers: &Workers) -> bool {
        Arc::ptr_eq(&self.workers, workers)
            || (self.workers.len() == workers.len()
                && self
                    .workers
                    .iter()
                    .zip(workers.iter())
                    .all(|(a, b)| Arc::ptr_eq(a, b)))
    }

    /// First position of `worker` in `workers` by object identity, or `None` if absent.
    #[inline]
    #[must_use]
    pub fn position_of(
        &self,
        workers: &[Arc<dyn Worker>],
        worker: &Arc<dyn Worker>,
    ) -> Option<usize> {
        let &place = self.by_address().get(&worker_address(worker))?;
        Arc::ptr_eq(workers.get(place)?, worker).then_some(place)
    }

    /// First worker in `workers` matching `fingerprint`, or `None` if absent or mismatched.
    #[inline]
    #[must_use]
    pub fn worker_by_url_fingerprint<'a>(
        &self,
        workers: &'a [Arc<dyn Worker>],
        fingerprint: u64,
    ) -> Option<&'a Arc<dyn Worker>> {
        if self.workers.len() != workers.len() {
            return None;
        }
        let &place = self
            .by_url_fingerprint
            .get_or_init(|| build_url_fingerprints(&self.workers))
            .get(&fingerprint)?;
        let found = workers.get(place)?;
        Arc::ptr_eq(self.workers.get(place)?, found).then_some(found)
    }

    fn by_address(&self) -> &FxHashMap<usize, usize> {
        self.by_address.get_or_init(|| {
            let mut map = FxHashMap::with_capacity_and_hasher(self.workers.len(), FxBuildHasher);
            for (place, worker) in self.workers.iter().enumerate() {
                map.entry(worker_address(worker)).or_insert(place);
            }
            map
        })
    }
}

/// Precomputed Realtime transport flags for one routing snapshot generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealtimePoolSummary {
    pub has_http_realtime: bool,
    pub has_native_realtime: bool,
    pub has_external: bool,
    pub has_wildcard_http_realtime: bool,
}

/// Static per-worker facts captured during snapshot publication, aligned with
/// [`NativeRealtimeView::workers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeRealtimeWorkerFacts {
    pub runtime_type: RuntimeType,
    pub connection_mode: ConnectionMode,
    pub vision: bool,
    pub references: bool,
    pub host_pipeline: bool,
}

impl NativeRealtimeWorkerFacts {
    fn of(worker: &dyn Worker) -> Self {
        let runtime_type = worker.metadata().spec.runtime_type;
        let connection_mode = *worker.connection_mode();
        let decode = *worker.worker_type() == WorkerType::Decode;
        let held_to_no_word = decode && !runtime_type.decode_held_to_vision();
        let unstated = decode && !runtime_type.is_specified();
        let vision = !unstated && (held_to_no_word || !worker_language_model_only(worker));
        Self {
            runtime_type,
            connection_mode,
            vision,
            references: accepts_media_refs(worker),
            host_pipeline: runs_gateway_pipeline(worker),
        }
    }
}

#[derive(Clone, Debug)]
struct NativeListenerMeta {
    max_sessions: u32,
    summary: Option<Arc<PoolRoutingSummary>>,
    representative: Arc<dyn Worker>,
}

/// Allocated only when a snapshot generation contains at least one native Realtime gRPC worker.
#[derive(Clone, Debug)]
struct NativeRealtimeIndex {
    workers: Workers,
    worker_facts: Box<[NativeRealtimeWorkerFacts]>,
    summary: Option<Arc<PoolRoutingSummary>>,
    member_index: Option<Arc<PoolMemberIndex>>,
    operations_mask: u32,
    all_operations_mask: u32,
    version_mask: u64,
    high_version_range: Option<(u32, u32)>,
    listeners: FxHashMap<Box<str>, NativeListenerMeta>,
    models_by_base_url: FxHashMap<Box<str>, Vec<Arc<str>>>,
    model_id: Option<Box<str>>,
    wildcard: Option<Box<Self>>,
}

/// Borrowed view over a single model's (or wildcard `unknown`'s) indexed native Realtime workers.
#[derive(Clone, Copy, Debug)]
pub struct NativeRealtimeView<'a>(&'a NativeRealtimeIndex);

impl<'a> NativeRealtimeView<'a> {
    #[must_use]
    pub fn matches(self, operation: Option<RealtimeOperation>, protocol_version: u32) -> bool {
        self.0.matches(operation, protocol_version)
    }

    #[must_use]
    pub fn all_support(self, operation: Option<RealtimeOperation>) -> bool {
        match operation {
            None => true,
            Some(op) => {
                !self.workers().is_empty()
                    && (self.0.all_operations_mask & realtime_operation_bit(op)) != 0
            }
        }
    }

    #[must_use]
    pub fn summary(self) -> Option<&'a PoolRoutingSummary> {
        self.0.summary.as_deref()
    }

    #[inline]
    #[must_use]
    pub fn summary_arc(self) -> Option<&'a Arc<PoolRoutingSummary>> {
        self.0.summary.as_ref()
    }

    #[must_use]
    pub fn workers(self) -> &'a [Arc<dyn Worker>] {
        self.0.workers.as_ref()
    }

    #[inline]
    #[must_use]
    pub fn workers_arc(self) -> &'a Workers {
        &self.0.workers
    }

    #[inline]
    #[must_use]
    pub fn worker_facts(self) -> &'a [NativeRealtimeWorkerFacts] {
        &self.0.worker_facts
    }

    #[must_use]
    pub fn member_index(self) -> Option<&'a PoolMemberIndex> {
        self.0.member_index.as_deref()
    }

    #[inline]
    #[must_use]
    pub fn member_index_arc(self) -> Option<&'a Arc<PoolMemberIndex>> {
        self.0.member_index.as_ref()
    }

    #[must_use]
    pub fn worker_count(self) -> usize {
        self.workers().len()
    }

    #[must_use]
    pub fn listener_count(self) -> usize {
        self.0.listeners.len()
    }

    #[must_use]
    pub fn listener_max_sessions(self, base_url: &str) -> Option<u32> {
        self.0.listeners.get(base_url).map(|meta| meta.max_sessions)
    }

    #[inline]
    #[must_use]
    pub fn listener_representative(self, base_url: &str) -> Option<&'a Arc<dyn Worker>> {
        self.0
            .listeners
            .get(base_url)
            .map(|meta| &meta.representative)
    }

    #[must_use]
    pub fn listener_summary(self, base_url: &str) -> Option<&'a PoolRoutingSummary> {
        self.0
            .listeners
            .get(base_url)
            .and_then(|meta| meta.summary.as_deref())
    }

    pub fn listener_base_urls(self) -> impl Iterator<Item = &'a str> {
        self.0.listeners.keys().map(Box::as_ref)
    }
}

impl Default for NativeRealtimeIndex {
    fn default() -> Self {
        Self {
            workers: Arc::from([]),
            worker_facts: Box::default(),
            summary: None,
            member_index: None,
            operations_mask: 0,
            all_operations_mask: u32::MAX,
            version_mask: 0,
            high_version_range: None,
            listeners: FxHashMap::default(),
            models_by_base_url: FxHashMap::default(),
            model_id: None,
            wildcard: None,
        }
    }
}

const fn realtime_operation_bit(op: RealtimeOperation) -> u32 {
    match op {
        RealtimeOperation::Transcription => 1 << 0,
    }
}

impl NativeRealtimeIndex {
    fn record(&mut self, worker: &Arc<dyn Worker>, record_models: bool) {
        let Some(caps) = worker.native_realtime_capabilities() else {
            return;
        };
        let mut op_mask = 0;
        for &op in &caps.operations {
            op_mask |= realtime_operation_bit(op);
        }
        self.operations_mask |= op_mask;
        self.all_operations_mask &= op_mask;
        let low = caps.min_protocol_version;
        let high = caps.max_protocol_version.max(low);
        if low < 64 {
            for version in low..=high.min(63) {
                self.version_mask |= 1u64 << version;
            }
        }
        if high >= 64 {
            let range = (low.max(64), high);
            // Every admitted worker's range contains `REALTIME_PROTOCOL_VERSION`, so ranges
            // above 63 union into one contiguous interval.
            self.high_version_range = Some(match self.high_version_range {
                Some((min_low, max_high)) => (min_low.min(range.0), max_high.max(range.1)),
                None => range,
            });
        }
        if let Some(meta) = self.listeners.get_mut(worker.base_url()) {
            meta.max_sessions = meta.max_sessions.min(caps.max_sessions);
        } else {
            self.listeners.insert(
                worker.base_url().into(),
                NativeListenerMeta {
                    max_sessions: caps.max_sessions,
                    summary: None,
                    representative: Arc::clone(worker),
                },
            );
        }
        if record_models {
            let models = if let Some(models) = self.models_by_base_url.get_mut(worker.base_url()) {
                models
            } else {
                self.models_by_base_url
                    .entry(worker.base_url().into())
                    .or_default()
            };
            if !models.iter().any(|m| m.as_ref() == caps.model_id.as_str()) {
                models.push(Arc::from(caps.model_id.as_str()));
            }
            if !worker.any_model(&mut |_| true)
                && !models.iter().any(|m| m.as_ref() == UNKNOWN_MODEL_ID)
            {
                models.push(Arc::from(UNKNOWN_MODEL_ID));
            }
        }
    }

    fn matches(&self, operation: Option<RealtimeOperation>, protocol_version: u32) -> bool {
        if let Some(op) = operation {
            if self.operations_mask & realtime_operation_bit(op) == 0 {
                return false;
            }
        }
        if protocol_version < 64 {
            self.version_mask & (1u64 << protocol_version) != 0
        } else {
            self.high_version_range
                .is_some_and(|(low, high)| (low..=high).contains(&protocol_version))
        }
    }
}

/// A generation's workers sorted into routing pools, with their counts, built whole before any
/// request reads it.
pub struct RoutingSnapshot {
    members: Workers,
    pools: [Workers; RoutingPool::COUNT],
    pool_summaries: [Option<Arc<PoolRoutingSummary>>; RoutingPool::COUNT],
    pool_member_indexes: [Option<Arc<PoolMemberIndex>>; RoutingPool::COUNT],
    grpc_decode_windows: [Arc<GrpcDecodeWindows>; PdPairingMode::COUNT],
    http_pd_paired: [bool; PdPairingMode::COUNT],
    on_wire: FxHashMap<(RoutingPool, Wire), WirePool>,
    ranks: [RanksByUrl; RoutingPool::COUNT],
    http_places: FxHashMap<Box<str>, u32>,
    empty: Workers,
    sglang_grpc: [usize; RoutingPool::COUNT],
    scoped: FxHashMap<InferencePoolKey, InferencePoolCounts>,
    several_models: bool,
    realtime: RealtimePoolSummary,
    native_realtime: Option<Box<NativeRealtimeIndex>>,
    // Filled only by `of_fleet`; `None` on per-model generations.
    provider_index: Option<Box<FleetProviderIndex>>,
}

/// The indexes are left out: they repeat the members, and the base URLs keyed
/// raw would show what a worker's own `Debug` redacts.
impl fmt::Debug for RoutingSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RoutingSnapshot")
            .field("members", &self.members)
            .field("pools", &self.pools)
            .field("sglang_grpc", &self.sglang_grpc)
            .field("scoped", &self.scoped)
            .field("several_models", &self.several_models)
            .finish_non_exhaustive()
    }
}

impl Generation for RoutingSnapshot {
    fn of(members: Workers) -> Self {
        Self::build(None, members)
    }

    fn of_model(model_id: &str, members: &Workers) -> Option<Self> {
        Some(Self::of_model(model_id, Arc::clone(members)))
    }

    fn of_fleet(m: &Workers, _: impl FnOnce() -> Vec<super::PublishedModelAlias>) -> Option<Self> {
        Some(Self::of_fleet(Arc::clone(m)))
    }

    fn members(&self) -> &Workers {
        &self.members
    }
}

impl RoutingSnapshot {
    /// Per-model snapshot whose native Realtime index includes only workers serving `model_id`.
    #[must_use]
    pub fn of_model(model_id: &str, members: Workers) -> Self {
        Self::build(Some(model_id), members)
    }

    fn build(model_id: Option<&str>, members: Workers) -> Self {
        let mut pools: [Vec<_>; RoutingPool::COUNT] = Default::default();
        let mut parts = FxHashMap::<(RoutingPool, Wire), Vec<_>>::default();
        let mut ranks: [FxHashMap<&str, Vec<_>>; RoutingPool::COUNT] = Default::default();
        let mut sglang_grpc = [0; RoutingPool::COUNT];
        let mut scoped = FxHashMap::<&str, InferencePoolCounts>::default();
        let mut realtime = RealtimePoolSummary::default();
        let mut native_realtime: Option<Box<NativeRealtimeIndex>> = None;
        let mut native_workers: Vec<&Arc<dyn Worker>> = Vec::new();
        let mut native_by_base: FxHashMap<&str, Vec<Arc<dyn Worker>>> = FxHashMap::default();
        let mut wildcard_realtime: Option<Box<NativeRealtimeIndex>> = None;
        let mut wildcard_workers: Vec<&Arc<dyn Worker>> = Vec::new();
        let mut wildcard_by_base: FxHashMap<&str, Vec<Arc<dyn Worker>>> = FxHashMap::default();
        for worker in members.iter() {
            let spec = &worker.metadata().spec;
            let pool = RoutingPool::of(worker.as_ref(), spec.runtime_type);
            let wire = Self::wire_of(worker.as_ref());
            let adapter = wire == (RuntimeType::Sglang, ConnectionMode::Grpc);
            let external = spec.runtime_type == RuntimeType::External;
            if external {
                realtime.has_external = true;
            } else if pool == Some(RoutingPool::HttpRegular) && worker.is_realtime_capable() {
                realtime.has_http_realtime = true;
                if !worker.any_model(&mut |_| true) {
                    realtime.has_wildcard_http_realtime = true;
                }
            } else if pool == Some(RoutingPool::GrpcPipelineRegular)
                && wire.1 == ConnectionMode::Grpc
                && worker.is_native_realtime_capable()
                && model_id.is_none_or(|id| {
                    if id == UNKNOWN_MODEL_ID {
                        !worker.any_model(&mut |_| true)
                    } else {
                        worker.supports_model(id)
                    }
                })
                && worker.native_realtime_capabilities().is_some_and(|caps| {
                    worker.supports_native_realtime_model(model_id.unwrap_or(&caps.model_id))
                })
            {
                realtime.has_native_realtime = true;
                native_workers.push(worker);
                if model_id.is_some() {
                    native_by_base
                        .entry(worker.base_url())
                        .or_default()
                        .push(Arc::clone(worker));
                } else if !worker.any_model(&mut |_| true) {
                    wildcard_workers.push(worker);
                    wildcard_by_base
                        .entry(worker.base_url())
                        .or_default()
                        .push(Arc::clone(worker));
                    wildcard_realtime
                        .get_or_insert_with(Default::default)
                        .record(worker, false);
                }
                native_realtime
                    .get_or_insert_with(Default::default)
                    .record(worker, model_id.is_none());
            }
            for pool in pool
                .into_iter()
                .chain(external.then_some(RoutingPool::External))
            {
                pools[pool.index()].push(worker);
                parts.entry((pool, wire)).or_default().push(worker);
                ranks[pool.index()]
                    .entry(worker.base_url())
                    .or_default()
                    .push(worker);
            }
            if let Some(pool) = pool {
                sglang_grpc[pool.index()] += usize::from(adapter);
            }
            if !external && is_inference_pool_spec(spec) {
                if let Some(label) = spec.labels.get(INFERENCE_POOL_LABEL) {
                    scoped
                        .entry(label)
                        .or_default()
                        .add(worker.as_ref(), pool, adapter);
                }
            }
        }
        let scoped = scoped
            .into_iter()
            .filter_map(|(label, counts)| Some((InferencePoolKey::parse(label).ok()?, counts)))
            .collect();
        // A reader may keep state on a pool list until it drops, so none outlives its generation.
        let empty: Workers = Arc::from([]);
        let part_of = |part: Vec<&Arc<dyn Worker>>, whole: &Workers| {
            if part.len() == whole.len() {
                Arc::clone(whole)
            } else if part.is_empty() {
                Arc::clone(&empty)
            } else {
                part.into_iter().cloned().collect()
            }
        };
        let pools = pools.map(|pool| part_of(pool, &members));
        let mut pool_summaries: [Option<Arc<PoolRoutingSummary>>; RoutingPool::COUNT] =
            Default::default();
        let mut pool_member_indexes: [Option<Arc<PoolMemberIndex>>; RoutingPool::COUNT] =
            Default::default();
        for i in 0..RoutingPool::COUNT {
            if pools[i].is_empty() {
                continue;
            }
            if let Some(j) = (0..i).find(|&j| {
                Arc::ptr_eq(&pools[j], &pools[i])
                    || (pools[j].len() == pools[i].len()
                        && pools[j]
                            .iter()
                            .zip(pools[i].iter())
                            .all(|(a, b)| Arc::ptr_eq(a, b)))
            }) {
                pool_summaries[i] = pool_summaries[j].as_ref().map(Arc::clone);
                pool_member_indexes[i] = pool_member_indexes[j].as_ref().map(Arc::clone);
            } else {
                pool_summaries[i] = PoolRoutingSummary::from_workers(&pools[i]);
                pool_member_indexes[i] = Some(PoolMemberIndex::from_workers(&pools[i]));
            }
        }
        if let Some(index) = native_realtime.as_deref_mut() {
            let grpc_idx = RoutingPool::GrpcPipelineRegular.index();
            let grpc_pool = &pools[grpc_idx];
            let grpc_summary = pool_summaries[grpc_idx].as_ref();
            let grpc_member_index = pool_member_indexes[grpc_idx].as_ref();
            let finalize = |target: &mut NativeRealtimeIndex,
                            refs: Vec<&Arc<dyn Worker>>,
                            by_base: FxHashMap<&str, Vec<Arc<dyn Worker>>>,
                            indexed: bool| {
                target.workers = part_of(refs, grpc_pool);
                let same_as_grpc = Arc::ptr_eq(grpc_pool, &target.workers)
                    || (grpc_pool.len() == target.workers.len()
                        && grpc_pool
                            .iter()
                            .zip(target.workers.iter())
                            .all(|(a, b)| Arc::ptr_eq(a, b)));
                target.summary = if same_as_grpc {
                    grpc_summary.cloned()
                } else {
                    PoolRoutingSummary::from_workers(&target.workers)
                };
                if indexed {
                    target.worker_facts = target
                        .workers
                        .iter()
                        .map(|w| NativeRealtimeWorkerFacts::of(w.as_ref()))
                        .collect();
                    target.member_index = if same_as_grpc {
                        grpc_member_index.cloned()
                    } else {
                        Some(PoolMemberIndex::from_workers(&target.workers))
                    };
                    let single_listener = target.listeners.len() == 1;
                    for (base, listener_workers) in by_base {
                        if let Some(meta) = target.listeners.get_mut(base) {
                            meta.summary = if single_listener {
                                target.summary.clone()
                            } else {
                                PoolRoutingSummary::from_workers(&listener_workers)
                            };
                        }
                    }
                }
            };
            index.model_id = model_id.map(Box::from);
            finalize(index, native_workers, native_by_base, model_id.is_some());
            if let Some(wild) = wildcard_realtime.as_deref_mut() {
                wild.model_id = Some(Box::from(UNKNOWN_MODEL_ID));
                finalize(wild, wildcard_workers, wildcard_by_base, true);
                index.wildcard = wildcard_realtime;
            }
        }
        let grpc_decode_windows = build_grpc_decode_windows(
            &pools[RoutingPool::GrpcPrefill.index()],
            &pools[RoutingPool::GrpcDecode.index()],
        );
        let http_pd_paired = build_http_pd_paired(
            &pools[RoutingPool::HttpPrefill.index()],
            &pools[RoutingPool::HttpDecode.index()],
        );
        let on_wire = parts
            .into_iter()
            .map(|((pool, wire), part)| {
                let list = part_of(part, &pools[pool.index()]);
                let summary = (0..RoutingPool::COUNT)
                    .find(|&j| {
                        let p = &pools[j];
                        Arc::ptr_eq(p, &list)
                            || (p.len() == list.len()
                                && p.iter().zip(&*list).all(|(a, b)| Arc::ptr_eq(a, b)))
                    })
                    .map_or_else(
                        || PoolRoutingSummary::from_workers(&list),
                        |j| pool_summaries[j].clone(),
                    );
                ((pool, wire), (list, summary))
            })
            .collect();
        let http_urls = ranks[RoutingPool::HttpRegular.index()].keys();
        let mut http_urls: Vec<&str> = http_urls.copied().collect();
        http_urls.sort_by_cached_key(|url| (url_fingerprint(url), *url));
        let http_urls = http_urls.into_iter().map(Into::into);
        let http_places = http_urls.zip(0..).collect();
        let ranks = ranks.map(|engines| {
            engines
                .into_iter()
                .map(|(url, ranks)| (url.into(), ranks.into_iter().cloned().collect()))
                .collect()
        });
        let mut first = None;
        let several_models = members.iter().any(|worker| {
            any_model_shown(worker.as_ref(), &mut |model_id| {
                *first.get_or_insert_with(|| model_id.to_owned()) != model_id
            })
        });
        Self {
            members,
            pools,
            pool_summaries,
            pool_member_indexes,
            grpc_decode_windows,
            http_pd_paired,
            on_wire,
            ranks,
            http_places,
            empty,
            sglang_grpc,
            scoped,
            several_models,
            realtime,
            native_realtime,
            provider_index: None,
        }
    }

    /// Fleet snapshot with the model/provider eligibility index populated.
    pub fn of_fleet(members: Workers) -> Self {
        let mut snap = Self::of(members);
        let mut seen = FxHashSet::default();
        let mut idx = FleetProviderIndex::default();
        let mut record = |k, p: Option<&ProviderType>| {
            let slot = idx.providers.entry(k).or_insert_with(|| Some(p.cloned()));
            if slot.as_ref().is_some_and(|first| first.as_ref() != p) {
                *slot = None;
            }
        };
        for w in snap.members.iter() {
            let k = (*w.worker_type(), Self::wire_of(w.as_ref()));
            let default = w.default_provider();
            record(k, default);
            seen.clear();
            w.any_model(&mut |c| {
                seen.insert(c.id.clone());
                seen.extend(c.aliases.iter().cloned());
                false
            });
            if seen.is_empty() {
                let group = (k, default.cloned(), false);
                group_workers(&mut idx.wildcard_workers, group).push(Arc::clone(w));
            }
            for id in seen.drain() {
                let p = w.effective_provider_for_model(&id);
                // A providerless worker counts once, as `None`: its cards never make a fleet mixed.
                if default.is_some() {
                    record(k, p.as_ref());
                }
                let fallback = p.is_some() && default.is_none();
                let groups = idx.model_providers.entry(id.into_boxed_str()).or_default();
                group_workers(groups, (k, p, fallback)).push(Arc::clone(w));
            }
        }
        snap.provider_index = Some(Box::new(idx));
        snap
    }

    pub fn pool(&self, pool: RoutingPool) -> &Workers {
        &self.pools[pool.index()]
    }

    /// O(1) routing-state summary for `pool`, built once for this generation;
    /// `None` when `pool` is empty or contains any non-[`BasicWorker`](crate::identity::basic::BasicWorker).
    pub fn pool_summary(&self, pool: RoutingPool) -> Option<&Arc<PoolRoutingSummary>> {
        self.pool_summaries[pool.index()].as_ref()
    }

    /// Pre-built O(1) member lookup index for `pool`, or `None` when `pool` is empty.
    pub fn pool_member_index(&self, pool: RoutingPool) -> Option<&Arc<PoolMemberIndex>> {
        self.pool_member_indexes[pool.index()].as_ref()
    }

    /// Whether any HTTP prefill and HTTP decode worker can pair under `mode`.
    pub fn has_http_pd_pairs(&self, mode: PdPairingMode) -> bool {
        self.http_pd_paired[mode.index()]
    }

    /// Running-window bound across paired gRPC decodes on `(runtime, connection)` under `mode`.
    pub fn grpc_decode_window_on(
        &self,
        mode: PdPairingMode,
        runtime: RuntimeType,
        connection: ConnectionMode,
    ) -> Option<DecodeWindowBound> {
        self.grpc_decode_windows[mode.index()]
            .by_wire
            .iter()
            .find(|(wire, _)| *wire == (runtime, connection))
            .map(|(_, bucket)| bucket.bound())
    }

    /// Coherent running-window bounds per runtime across paired gRPC decodes under `mode`.
    /// When any paired runtime satisfies `prefer`, only those runtimes are sampled and revalidated;
    /// otherwise all paired runtimes are sampled. Returns `None` on an in-flight write or race.
    pub fn grpc_decode_windows(
        &self,
        mode: PdPairingMode,
        prefer: impl Fn(RuntimeType) -> bool,
    ) -> Option<impl Iterator<Item = (RuntimeType, DecodeWindowBound)>> {
        let buckets = &self.grpc_decode_windows[mode.index()].by_runtime;
        if buckets.len() > MAX_RUNTIME_BUCKETS {
            return None;
        }
        let mut preferred = [false; MAX_RUNTIME_BUCKETS];
        let mut any_preferred = false;
        for (flag, (runtime, _)) in preferred.iter_mut().zip(buckets.iter()) {
            *flag = prefer(*runtime);
            any_preferred |= *flag;
        }
        let mut seqs = [0u64; MAX_RUNTIME_BUCKETS];
        let mut sampled = [0usize; MAX_RUNTIME_BUCKETS];
        let mut bounds =
            [(RuntimeType::Unspecified, DecodeWindowBound::Unbounded); MAX_RUNTIME_BUCKETS];
        let mut count = 0;
        for (i, (runtime, bucket)) in buckets.iter().enumerate() {
            if any_preferred && !preferred[i] {
                continue;
            }
            let (seq, bound) = bucket.read_sample()?;
            seqs[count] = seq;
            sampled[count] = i;
            bounds[count] = (*runtime, bound);
            #[cfg(test)]
            tests::run_after_bucket_sample_hook(count);
            count += 1;
        }
        if count > 0 {
            fence(Ordering::SeqCst);
            for (&idx, &seq) in sampled[..count].iter().zip(&seqs[..count]) {
                if !buckets[idx].1.seq_unchanged(seq) {
                    return None;
                }
            }
        }
        Some(bounds.into_iter().take(count))
    }

    /// The workers of `pool` on `runtime` over `connection`, in the pool's order; empty when there
    /// are none.
    pub fn pool_on(
        &self,
        pool: RoutingPool,
        runtime: RuntimeType,
        connection: ConnectionMode,
    ) -> &Workers {
        self.on_wire
            .get(&(pool, (runtime, connection)))
            .map_or(&self.empty, |(workers, _)| workers)
    }

    /// O(1) routing-state summary for `pool` on `(runtime, connection)`, built once for this generation.
    pub fn pool_on_summary(
        &self,
        pool: RoutingPool,
        runtime: RuntimeType,
        connection: ConnectionMode,
    ) -> Option<&Arc<PoolRoutingSummary>> {
        self.on_wire
            .get(&(pool, (runtime, connection)))
            .and_then(|(_, s)| s.as_ref())
    }

    /// The wire [`Self::pool_on`] files `worker` under: its runtime and its transport.
    pub fn wire_of(worker: &dyn Worker) -> (RuntimeType, ConnectionMode) {
        (
            worker.metadata().spec.runtime_type,
            *worker.connection_mode(),
        )
    }

    /// The workers of `pool` at `base_url`, each rank of a data-parallel engine, in the pool's
    /// order.
    pub fn ranks_at(&self, pool: RoutingPool, base_url: &str) -> &[Arc<dyn Worker>] {
        self.ranks[pool.index()]
            .get(base_url)
            .map_or(&[][..], |ranks| &**ranks)
    }

    /// Whether `worker` is one of the first `count` HTTP workers in the order that a hash of their
    /// addresses gives. The ranks of one address are one worker.
    pub fn is_among_the_first(&self, worker: &dyn Worker, count: u32) -> bool {
        let place = self.http_places.get(worker.base_url());
        place.is_some_and(|place| *place < count)
    }

    pub fn sglang_grpc_count(&self, pool: RoutingPool) -> usize {
        self.sglang_grpc[pool.index()]
    }

    pub fn has_sglang_grpc(&self) -> bool {
        self.sglang_grpc != [0; RoutingPool::COUNT]
    }

    pub fn inference_pool(&self, key: &InferencePoolKey) -> Option<&InferencePoolCounts> {
        self.scoped.get(key)
    }

    /// Whether the snapshot's workers show more than one model, a worker without a model counting
    /// as `unknown`.
    pub fn several_models(&self) -> bool {
        self.several_models
    }

    #[must_use]
    pub fn realtime_summary(&self) -> RealtimePoolSummary {
        self.realtime
    }

    #[must_use]
    pub fn has_native_realtime_matching(
        &self,
        operation: Option<RealtimeOperation>,
        protocol_version: u32,
    ) -> bool {
        self.native_realtime
            .as_deref()
            .is_some_and(|index| index.matches(operation, protocol_version))
    }

    #[must_use]
    pub fn native_realtime_summary(&self) -> Option<&PoolRoutingSummary> {
        self.native_realtime
            .as_deref()
            .and_then(|index| index.summary.as_deref())
    }

    #[must_use]
    pub fn native_realtime_workers(&self) -> &[Arc<dyn Worker>] {
        self.native_realtime
            .as_deref()
            .map_or(&[], |index| index.workers.as_ref())
    }

    #[must_use]
    pub fn native_realtime_member_index(&self) -> Option<&PoolMemberIndex> {
        self.native_realtime
            .as_deref()
            .and_then(|index| index.member_index.as_deref())
    }

    #[must_use]
    pub fn native_realtime_worker_count(&self) -> usize {
        self.native_realtime_workers().len()
    }

    #[must_use]
    pub fn native_realtime_listener_count(&self) -> usize {
        self.native_realtime
            .as_deref()
            .map_or(0, |index| index.listeners.len())
    }

    #[must_use]
    pub fn native_realtime_listener_max_sessions(&self, base_url: &str) -> Option<u32> {
        self.native_realtime
            .as_deref()
            .and_then(|index| index.listeners.get(base_url).map(|meta| meta.max_sessions))
    }

    #[must_use]
    pub fn native_realtime_listener_summary(&self, base_url: &str) -> Option<&PoolRoutingSummary> {
        self.native_realtime
            .as_deref()
            .and_then(|index| index.listeners.get(base_url))
            .and_then(|meta| meta.summary.as_deref())
    }

    pub fn native_realtime_listener_base_urls(&self) -> impl Iterator<Item = &str> {
        self.native_realtime
            .as_deref()
            .into_iter()
            .flat_map(|index| index.listeners.keys().map(Box::as_ref))
    }

    /// Indexed native Realtime projection for canonical `model_id` or wildcard `unknown` on fleet.
    #[must_use]
    pub fn native_realtime_view(&self, model_id: &str) -> Option<NativeRealtimeView<'_>> {
        let index = self.native_realtime.as_deref()?;
        match index.model_id.as_deref() {
            None => (model_id == UNKNOWN_MODEL_ID)
                .then(|| index.wildcard.as_deref().map(NativeRealtimeView))
                .flatten(),
            Some(key) => (key == model_id).then_some(NativeRealtimeView(index)),
        }
    }

    /// Indexed native Realtime projection when this snapshot belongs to a single model (not fleet).
    #[must_use]
    pub fn model_native_realtime_view(&self) -> Option<NativeRealtimeView<'_>> {
        self.native_realtime
            .as_deref()
            .filter(|index| index.model_id.is_some())
            .map(NativeRealtimeView)
    }

    /// Canonical native Realtime model IDs (plus `unknown` for wildcard listeners) served by
    /// `base_url` on a fleet snapshot.
    #[must_use]
    pub fn native_realtime_models_for_listener(&self, base_url: &str) -> &[Arc<str>] {
        self.native_realtime
            .as_deref()
            .and_then(|index| index.models_by_base_url.get(base_url).map(Vec::as_slice))
            .unwrap_or(&[])
    }

    /// Workers for `model_id` (card/alias or wildcard) matching `(wt, cm, rt)`, or `None` on a
    /// per-model snapshot built without [`Self::of_fleet`]. The router filter applies only when
    /// the filtered workers' default providers differ or a worker with a default has a card for
    /// another provider (a providerless worker's cards never count); it then keeps workers `takes`
    /// accepts by effective provider, plus providerless workers when `takes(None)` holds.
    pub fn eligible_for_model<'a, F: Fn(Option<&ProviderType>) -> bool + 'a>(
        &'a self,
        model_id: &str,
        (wt, cm, rt): (
            Option<WorkerType>,
            Option<ConnectionMode>,
            Option<RuntimeType>,
        ),
        takes: Option<F>,
    ) -> Option<impl Iterator<Item = &'a Arc<dyn Worker>>> {
        let index = self.provider_index.as_deref()?;
        let ok = move |w, (r, c)| {
            wt.is_none_or(|x| w == x) && cm.is_none_or(|x| c == x) && rt.is_none_or(|x| r == x)
        };
        let mut first = None;
        let takes = takes.filter(|_| {
            index.providers.iter().any(|((w, wire), prov)| {
                ok(*w, *wire) && prov.as_ref().is_none_or(|p| *first.get_or_insert(p) != p)
            })
        });
        let by_id = index.model_providers.get(model_id).into_iter().flatten();
        let groups = by_id.chain(&index.wildcard_workers);
        let groups = groups.filter(move |((bucket, provider, fallback), _)| {
            let taken = |f: &F| f(provider.as_ref()) || (*fallback && f(None));
            ok(bucket.0, bucket.1) && takes.as_ref().is_none_or(taken)
        });
        Some(groups.flat_map(|(_, workers)| workers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model_card::ModelCard, registry::WorkerRegistry, test_support::BasicWorkerBuilder,
        UNKNOWN_MODEL_ID,
    };

    #[test]
    fn a_removal_cannot_publish_ahead_of_a_join_already_in_the_map() {
        use std::{cell::RefCell, sync::mpsc, thread};

        type Pause = (mpsc::Sender<()>, mpsc::Receiver<()>);
        thread_local! {
            static PAUSE: RefCell<Option<Pause>> = const { RefCell::new(None) };
        }

        #[derive(Debug)]
        struct Paused(RoutingSnapshot);

        impl Generation for Paused {
            fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
                if members.len() == 2 {
                    if let Some((entered, resume)) = PAUSE.take() {
                        entered.send(()).expect("join visible");
                        resume.recv().expect("resume join");
                    }
                }
                Self(RoutingSnapshot::of(members))
            }

            fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
                self.0.members()
            }
        }

        let registry = WorkerRegistry::<Paused>::new();
        let regular = |url, model| {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(model))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .build(),
            )
        };
        let first = registry
            .register(regular("grpc://old:1", UNKNOWN_MODEL_ID))
            .expect("first");
        let count = || {
            registry
                .global_generation()
                .0
                .sglang_grpc_count(RoutingPool::GrpcPipelineRegular)
        };
        let (entered, visible) = mpsc::channel();
        thread::scope(|threads| {
            let (resume, paused) = mpsc::channel();
            let workers = &registry;
            threads.spawn(move || {
                PAUSE.set(Some((entered, paused)));
                workers
                    .register(regular("grpc://new:1", "other"))
                    .expect("new");
            });
            visible.recv().expect("the join publishes both workers");
            assert!(registry.get_by_url("grpc://new:1").is_some());
            let (removing, started) = mpsc::channel();
            threads.spawn(move || {
                workers
                    .remove_if(&first, |_| {
                        removing.send(()).expect("remove started");
                        true
                    })
                    .expect("removed");
            });
            started.recv().expect("removal attempted");
            assert!(registry.global_routing_update.try_lock().is_none());
            assert_eq!(count(), 1);
            resume.send(()).expect("resume");
        });
        assert_eq!(count(), 1);
        assert_eq!(
            registry.global_generation().members()[0].url(),
            "grpc://new:1"
        );
    }

    #[test]
    fn every_pool_falls_with_its_generation() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://a:1").build());
        let snapshot = RoutingSnapshot::of(Arc::from([worker]));
        let summary = Arc::downgrade(
            snapshot
                .pool_summary(RoutingPool::HttpRegular)
                .expect("http regular summary"),
        );
        let member_index = Arc::downgrade(
            snapshot
                .pool_member_index(RoutingPool::HttpRegular)
                .expect("http regular member index"),
        );
        let pools = [
            RoutingPool::HttpRegular,
            RoutingPool::GrpcPipelineRegular,
            RoutingPool::GrpcPrefill,
            RoutingPool::GrpcDecode,
            RoutingPool::GrpcEncode,
            RoutingPool::HttpPrefill,
            RoutingPool::HttpDecode,
            RoutingPool::External,
        ]
        .map(|pool| (pool, Arc::downgrade(snapshot.pool(pool))));
        drop(snapshot);
        assert_eq!(summary.strong_count(), 0, "pool summary");
        assert_eq!(member_index.strong_count(), 0, "pool member index");
        for (pool, list) in pools {
            assert_eq!(list.strong_count(), 0, "{pool:?}");
        }
    }

    #[test]
    fn the_first_http_workers_are_the_same_in_any_order_and_ranks_are_one_worker() {
        let worker = |url: &str| BasicWorkerBuilder::new(url).status(WorkerStatus::Ready);
        let rank = |rank| worker("http://a:8000").dp_config(rank, 2).build();
        let mut workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(rank(0)),
            Arc::new(rank(1)),
            Arc::new(worker("http://b:8000").build()),
            Arc::new(worker("http://c:8000").build()),
        ];
        let list = RoutingSnapshot::of(workers.clone().into());
        workers.reverse();
        workers[1].set_status(WorkerStatus::NotReady);
        let turned = RoutingSnapshot::of(workers.clone().into());
        for count in 0..=4 {
            let first = |list: &RoutingSnapshot| -> Vec<bool> {
                let first = workers.iter();
                first
                    .map(|worker| list.is_among_the_first(worker.as_ref(), count))
                    .collect()
            };
            assert_eq!(first(&list), first(&turned));
            let [c, b, second, one] = first(&list)[..] else {
                panic!("four workers");
            };
            assert_eq!(one, second, "both ranks or none");
            let order = "gateways of two versions follow the same workers";
            assert_eq!([b, one, c], [count > 0, count > 1, count > 2], "{order}");
        }

        let one_hash = ["blb-0328q2f5c3p1a1aa", "u-o98606nzij-19ulq2i"];
        let mut two = one_hash.map(|host| -> Arc<dyn Worker> {
            Arc::new(worker(&format!("http://{host}.test:8000")).build())
        });
        for followed in [[true, false], [false, true]] {
            let list = RoutingSnapshot::of(two.to_vec().into());
            let first = |worker: &Arc<dyn Worker>| list.is_among_the_first(worker.as_ref(), 1);
            assert_eq!(two.each_ref().map(first), followed, "one of one hash");
            two.reverse();
        }
    }

    #[test]
    fn routing_snapshot_builds_and_deduplicates_pool_member_indexes_off_request_path() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::test_support::counting_url_reads;

        let ext: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://ext:8000")
                .runtime_type(RuntimeType::External)
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        let grpc: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://g:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        let url_reads = Arc::new(AtomicUsize::new(0));
        let counted_ext = counting_url_reads(Arc::clone(&ext), Arc::clone(&url_reads));
        let counted_grpc = counting_url_reads(Arc::clone(&grpc), Arc::clone(&url_reads));
        let snapshot = RoutingSnapshot::of(Arc::from([
            Arc::clone(&counted_ext),
            Arc::clone(&counted_grpc),
        ]));
        url_reads.store(0, Ordering::Relaxed);

        let http_idx = snapshot
            .pool_member_index(RoutingPool::HttpRegular)
            .expect("http index");
        let ext_idx = snapshot
            .pool_member_index(RoutingPool::External)
            .expect("external index");
        assert!(Arc::ptr_eq(http_idx, ext_idx));
        assert!(http_idx.by_url_fingerprint.get().is_some());
        assert!(http_idx.by_address.get().is_some());
        assert!(snapshot.pool_summary(RoutingPool::HttpRegular).is_none());
        assert!(snapshot
            .pool_member_index(RoutingPool::GrpcPrefill)
            .is_none());

        let ext_fp = url_fingerprint("http://ext:8000");
        assert_ne!(ext_fp, 0);
        let found = ext_idx
            .worker_by_url_fingerprint(snapshot.pool(RoutingPool::External), ext_fp)
            .expect("external worker found");
        assert!(Arc::ptr_eq(found, &counted_ext));
        assert!(ext_idx.covers(snapshot.pool(RoutingPool::External)));
        assert_eq!(url_reads.load(Ordering::Relaxed), 0);

        let grpc_pool = snapshot.pool(RoutingPool::GrpcPipelineRegular);
        let grpc_idx = snapshot
            .pool_member_index(RoutingPool::GrpcPipelineRegular)
            .expect("grpc index");
        assert_eq!(grpc_idx.position_of(grpc_pool, &counted_grpc), Some(0));
        assert!(grpc_idx.position_of(grpc_pool, &counted_ext).is_none());
        assert_eq!(url_reads.load(Ordering::Relaxed), 0);

        let list: Workers = Arc::from([Arc::clone(&counted_ext), Arc::clone(&counted_grpc)]);
        let rotated: Workers = Arc::from([Arc::clone(&counted_grpc), Arc::clone(&counted_ext)]);
        let lazy = PoolMemberIndex::lazy(&list);
        assert!(lazy.by_url_fingerprint.get().is_none());
        assert!(lazy.by_address.get().is_none());
        assert_eq!(lazy.position_of(&list, &counted_grpc), Some(1));
        assert_eq!(url_reads.load(Ordering::Relaxed), 0);
        assert!(lazy.by_url_fingerprint.get().is_none());
        assert!(lazy.worker_by_url_fingerprint(&rotated, ext_fp).is_none());
        assert!(lazy.position_of(&rotated, &counted_ext).is_none());
    }

    #[test]
    fn a_generation_indexes_its_ranks_by_base_url_and_its_pools_by_wire() {
        let worker = |url: &str, runtime, connection, rank| -> Arc<dyn Worker> {
            let builder = BasicWorkerBuilder::new(url)
                .runtime_type(runtime)
                .connection_mode(connection);
            Arc::new(match rank {
                Some(rank) => builder.dp_config(rank, 2).build(),
                None => builder.build(),
            })
        };
        let (grpc, http) = (ConnectionMode::Grpc, ConnectionMode::Http);
        let members: Workers = Arc::from([
            worker("http://a:1", RuntimeType::Sglang, grpc, Some(0)),
            worker("http://a:1", RuntimeType::Sglang, grpc, Some(1)),
            worker("http://b:1", RuntimeType::Vllm, grpc, None),
            worker("http://c:1", RuntimeType::Sglang, http, None),
        ]);
        let snapshot = RoutingSnapshot::of(Arc::clone(&members));
        let urls = |workers: &[Arc<dyn Worker>]| -> Vec<String> {
            workers
                .iter()
                .map(|worker| worker.url().to_owned())
                .collect()
        };

        let regular = RoutingPool::GrpcPipelineRegular;
        let at = |pool, url| urls(snapshot.ranks_at(pool, url));
        assert_eq!(at(regular, "http://a:1"), urls(&members[..2]));
        assert!(at(RoutingPool::HttpRegular, "http://a:1").is_empty());
        assert!(at(regular, "http://gone:1").is_empty());
        let sglang = snapshot.pool_on(regular, RuntimeType::Sglang, grpc);
        assert_eq!(urls(sglang), urls(&members[..2]));
        let vllm = snapshot.pool_on(regular, RuntimeType::Vllm, grpc);
        assert_eq!(urls(vllm), urls(&members[2..3]));
        assert!(snapshot
            .pool_on(regular, RuntimeType::Sglang, http)
            .is_empty());
        let whole = snapshot.pool(RoutingPool::HttpRegular);
        let on_wire = snapshot.pool_on(RoutingPool::HttpRegular, RuntimeType::Sglang, http);
        assert!(
            Arc::ptr_eq(on_wire, whole),
            "a pool on one wire is its own part"
        );

        let rebuilt = RoutingSnapshot::of(Arc::from([Arc::clone(&members[2])]));
        assert!(rebuilt.ranks_at(regular, "http://a:1").is_empty());
        assert!(rebuilt
            .pool_on(regular, RuntimeType::Sglang, grpc)
            .is_empty());
        assert_eq!(
            urls(rebuilt.ranks_at(regular, "http://b:1")),
            urls(&members[2..3])
        );
    }

    #[test]
    fn sglang_grpc_counts_follow_model_membership() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = |url: &str, role, connection, runtime| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(vec![
                        ModelCard::new("base").with_alias("alias"),
                        ModelCard::new("other"),
                    ])
                    .worker_type(role)
                    .connection_mode(connection)
                    .runtime_type(runtime)
                    .build(),
            )
        };
        let counts = |model| {
            let snapshot = registry.generation(model);
            [
                RoutingPool::GrpcPipelineRegular,
                RoutingPool::GrpcPrefill,
                RoutingPool::GrpcDecode,
                RoutingPool::GrpcEncode,
            ]
            .map(|pool| snapshot.sglang_grpc_count(pool))
        };
        for (url, connection, runtime) in [
            ("http://a:1", ConnectionMode::Http, RuntimeType::Sglang),
            ("grpc://b:1", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("tcp://c:1", ConnectionMode::Zmq, RuntimeType::Sglang),
        ] {
            registry
                .register(worker(url, WorkerType::Regular, connection, runtime))
                .expect("register");
        }
        assert!(!registry.generation("base").has_sglang_grpc());
        let grpc = |url, role| worker(url, role, ConnectionMode::Grpc, RuntimeType::Sglang);
        let first = registry
            .register(grpc("grpc://d:1", WorkerType::Prefill))
            .expect("first");
        let second = registry
            .register(grpc("grpc://e:1", WorkerType::Prefill))
            .expect("second");
        assert!(registry.generation("alias").has_sglang_grpc());
        assert!(registry.model_generation(UNKNOWN_MODEL_ID).is_none());
        assert_eq!(counts("missing"), [0; 4]);
        for model in ["base", "alias", "other", UNKNOWN_MODEL_ID] {
            assert_eq!(counts(model), [0, 2, 0, 0]);
        }
        let held = registry.generation("base");
        assert!(registry.replace(&first, grpc("grpc://d:1", WorkerType::Decode)));
        registry.publish_again();
        assert_eq!(held.sglang_grpc_count(RoutingPool::GrpcPrefill), 2);
        assert_eq!(counts("alias"), [0, 1, 1, 0]);
        assert_eq!(counts(UNKNOWN_MODEL_ID), [0, 1, 1, 0]);
        registry.remove(&second).expect("remove prefill");
        assert_eq!(counts("other"), [0, 0, 1, 0]);
        let vllm = worker(
            "grpc://d:1",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        );
        assert!(registry.replace(&first, vllm));
        assert!(!registry.generation("base").has_sglang_grpc());
        assert_eq!(counts(UNKNOWN_MODEL_ID), [0; 4]);
    }

    #[test]
    fn a_fleet_shows_several_models_where_its_primaries_or_cards_differ() {
        use crate::test_support::ready_worker;

        let untagged_serving_m = || {
            let worker = ready_worker("http://u:8000", UNKNOWN_MODEL_ID);
            worker.set_models(vec![ModelCard::new("m")]);
            worker
        };
        let cases = [
            ("one model", vec![ready_worker("http://a:8000", "m")], false),
            (
                "untagged workers alone",
                vec![ready_worker("http://u:8000", UNKNOWN_MODEL_ID)],
                false,
            ),
            (
                "two models",
                vec![
                    ready_worker("http://a:8000", "m"),
                    ready_worker("http://b:8000", "n"),
                ],
                true,
            ),
            (
                "an untagged worker whose cards name the other's model",
                vec![ready_worker("http://a:8000", "m"), untagged_serving_m()],
                true,
            ),
        ];
        let wrong: Vec<_> = cases
            .into_iter()
            .filter(|(_, members, several)| {
                RoutingSnapshot::of(members.clone().into()).several_models() != *several
            })
            .map(|(case, ..)| case)
            .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn routing_snapshot_builds_and_deduplicates_pool_summaries_off_request_path() {
        use crate::{
            runtime::PublishedRouting, test_support::without_runtime_state, worker::WorkerStatus,
        };

        let ext: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://ext:8000")
                .runtime_type(RuntimeType::External)
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        ext.set_status(WorkerStatus::Ready);
        let ext_rt = ext.runtime_state().expect("basic worker runtime");
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let snapshot = RoutingSnapshot::of(Arc::from([Arc::clone(&ext)]));
        assert_eq!(
            ext_rt.live_routing_summary_count(),
            1,
            "RoutingSnapshot::of must attach one deduplicated summary for HttpRegular/External"
        );
        let http_sum = snapshot
            .pool_summary(RoutingPool::HttpRegular)
            .expect("http regular summary");
        let ext_sum = snapshot
            .pool_summary(RoutingPool::External)
            .expect("external summary");
        assert!(Arc::ptr_eq(http_sum, ext_sum));
        assert!(snapshot
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .is_none());
        assert!(http_sum.all_available());
        drop(snapshot);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let grpc: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://g:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        grpc.set_status(WorkerStatus::Ready);
        let mixed = RoutingSnapshot::of(Arc::from([Arc::clone(&ext), Arc::clone(&grpc)]));
        assert_eq!(ext_rt.live_routing_summary_count(), 1);
        assert!(Arc::ptr_eq(
            mixed.pool_summary(RoutingPool::HttpRegular).expect("http"),
            mixed.pool_summary(RoutingPool::External).expect("external"),
        ));
        drop(mixed);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let local: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://local:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        local.set_status(WorkerStatus::Ready);
        let both_http = RoutingSnapshot::of(Arc::from([Arc::clone(&ext), Arc::clone(&local)]));
        let http_sum = both_http
            .pool_summary(RoutingPool::HttpRegular)
            .expect("http");
        let ext_sum = both_http
            .pool_summary(RoutingPool::External)
            .expect("external");
        assert!(!Arc::ptr_eq(http_sum, ext_sum));
        assert_eq!(http_sum.len(), 2);
        assert_eq!(ext_sum.len(), 1);
        assert_eq!(ext_rt.live_routing_summary_count(), 2);
        assert!(local.set_overloaded(true));
        assert!(!http_sum.all_available());
        assert!(ext_sum.all_available());
        assert_eq!(
            http_sum
                .try_snapshot()
                .expect("quiescent")
                .count(PublishedRouting::Overloaded),
            1
        );
        drop(both_http);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let custom = without_runtime_state(Arc::clone(&local));
        let custom_snap = RoutingSnapshot::of(Arc::from([Arc::clone(&ext), custom]));
        assert!(custom_snap.pool_summary(RoutingPool::HttpRegular).is_none());
        assert!(custom_snap.pool_summary(RoutingPool::External).is_some());
        assert_eq!(ext_rt.live_routing_summary_count(), 1);
        drop(custom_snap);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);
    }

    #[test]
    fn routing_snapshot_pool_summaries_track_membership_changes() {
        use crate::{runtime::PublishedRouting, worker::WorkerStatus};

        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let make = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w1 = make("grpc://m1:8000");
        let w2 = make("grpc://m2:8000");
        let rt1 = w1.runtime_state().expect("rt1");
        let id1 = registry.register(Arc::clone(&w1)).expect("register w1");
        let gen1 = registry.generation("m");
        let sum1 = gen1
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen1 summary");
        assert_eq!(sum1.len(), 1);
        assert!(sum1.all_available());
        // 1 summary from model snapshot + 1 from global snapshot.
        assert_eq!(rt1.live_routing_summary_count(), 2);

        let id2 = registry.register(Arc::clone(&w2)).expect("register w2");
        let gen2 = registry.generation("m");
        let sum2 = gen2
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen2 summary");
        assert!(!Arc::ptr_eq(sum1, sum2));
        assert_eq!(sum2.len(), 2);
        assert!(sum2.all_available());

        assert!(w1.set_overloaded(true));
        assert!(!sum2.all_available());
        assert_eq!(
            sum2.try_snapshot()
                .expect("quiescent")
                .count(PublishedRouting::Overloaded),
            1
        );
        assert!(!sum1.all_available());
        drop(gen1);
        assert_eq!(rt1.live_routing_summary_count(), 2);

        registry.remove(&id1).expect("remove w1");
        let gen3 = registry.generation("m");
        let sum3 = gen3
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen3 summary");
        assert_eq!(sum3.len(), 1);
        assert!(sum3.all_available());
        drop(gen2);
        assert_eq!(rt1.live_routing_summary_count(), 0);

        let replacement = make("grpc://m2:8000");
        assert!(registry.replace(&id2, Arc::clone(&replacement)));
        let gen4 = registry.generation("m");
        let sum4 = gen4
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen4 summary");
        assert_eq!(sum4.len(), 1);
        assert!(sum4.all_available());
        assert!(replacement.set_overloaded(true));
        assert!(!sum4.all_available());

        registry.remove(&id2).expect("remove w2");
        assert!(registry
            .generation("m")
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .is_none());
    }

    #[test]
    fn routing_snapshot_builds_and_deduplicates_wire_pool_summaries() {
        use crate::worker::WorkerStatus;

        let make = |url: &str, runtime: RuntimeType| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(runtime)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let sgl = make("grpc://sgl:8000", RuntimeType::Sglang);
        let single = RoutingSnapshot::of(Arc::from([Arc::clone(&sgl)]));
        let pool_sum = single
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("pool summary");
        let wire_sum = single
            .pool_on_summary(
                RoutingPool::GrpcPipelineRegular,
                RuntimeType::Sglang,
                ConnectionMode::Grpc,
            )
            .expect("wire summary");
        assert!(Arc::ptr_eq(pool_sum, wire_sum));
        assert!(single
            .pool_on_summary(
                RoutingPool::GrpcPipelineRegular,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            )
            .is_none());

        let vllm = make("grpc://vllm:8000", RuntimeType::Vllm);
        let mixed = RoutingSnapshot::of(Arc::from([Arc::clone(&sgl), Arc::clone(&vllm)]));
        let sgl_sum = mixed
            .pool_on_summary(
                RoutingPool::GrpcPipelineRegular,
                RuntimeType::Sglang,
                ConnectionMode::Grpc,
            )
            .expect("sglang wire summary");
        let vllm_sum = mixed
            .pool_on_summary(
                RoutingPool::GrpcPipelineRegular,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            )
            .expect("vllm wire summary");
        assert!(!Arc::ptr_eq(sgl_sum, vllm_sum));
        assert!(sgl.set_overloaded(true));
        assert_eq!(
            sgl_sum
                .try_snapshot()
                .expect("sgl")
                .selection_overloaded(false),
            Some(true)
        );
        assert_eq!(
            vllm_sum
                .try_snapshot()
                .expect("vllm")
                .selection_overloaded(false),
            Some(false)
        );
        assert_eq!(
            mixed
                .pool_summary(RoutingPool::GrpcPipelineRegular)
                .expect("pool")
                .try_snapshot()
                .expect("pool snap")
                .selection_overloaded(false),
            Some(false)
        );
    }

    #[derive(Debug)]
    struct WatchOnlyWorker {
        inner: BasicWorker,
        tx: watch::Sender<u16>,
        expose_moves: bool,
    }

    use std::{any::Any, num::NonZeroU16, sync::atomic::AtomicU16};

    use tokio::sync::watch;

    use crate::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{BasicWorker, WorkerMetadata},
            error::WorkerResult,
            running_window::ReportedWindow,
        },
        worker::WorkerStatus,
    };

    #[async_trait::async_trait]
    impl Worker for WatchOnlyWorker {
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn max_running_requests(&self) -> Option<u16> {
            NonZeroU16::new(*self.tx.borrow()).map(NonZeroU16::get)
        }
        fn running_window_moves(&self) -> Option<watch::Receiver<u16>> {
            self.expose_moves.then(|| self.tx.subscribe())
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    #[test]
    fn routing_snapshot_of_does_not_block_on_watch_only_writer() {
        use std::{sync::mpsc, time::Duration};

        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://p1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let (tx, _rx) = watch::channel(4u16);
        let decode: Arc<WatchOnlyWorker> = Arc::new(WatchOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://d1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
            tx,
            expose_moves: true,
        });
        let members: Workers = Arc::from([prefill, decode.clone() as Arc<dyn Worker>]);
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let decode_writer = Arc::clone(&decode);
        let writer = std::thread::spawn(move || {
            decode_writer.tx.send_modify(|_| {
                let _ = locked_tx.send(());
                let _ = release_rx.recv();
            });
        });
        locked_rx.recv().expect("writer holds watch write lock");
        let (done_tx, done_rx) = mpsc::channel();
        let bg = std::thread::spawn(move || {
            let _snap = RoutingSnapshot::of(members);
            let _ = done_tx.send(());
        });
        let finished = done_rx.recv_timeout(Duration::from_secs(5)).is_ok();
        let _ = release_tx.send(());
        writer.join().expect("writer thread");
        bg.join().expect("snapshot thread");
        assert!(
            finished,
            "RoutingSnapshot::of blocked on a watch-only writer"
        );
    }

    #[test]
    fn watch_only_decode_leaves_its_bucket_unbounded() {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://p1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let (tx, _rx) = watch::channel(4u16);
        let decode: Arc<WatchOnlyWorker> = Arc::new(WatchOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://d1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
            tx,
            expose_moves: true,
        });
        let snap = RoutingSnapshot::of(Arc::from([prefill, decode.clone() as Arc<dyn Worker>]));
        decode.tx.send_replace(12);
        let bound = snap.grpc_decode_window_on(
            PdPairingMode::Lenient,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
        );
        assert_eq!(
            bound,
            Some(DecodeWindowBound::Unbounded),
            "a decode without reported_window must leave its bucket unbounded"
        );
    }

    #[derive(Debug)]
    struct CustomSourceWorker {
        inner: BasicWorker,
        window: ReportedWindow,
    }

    #[async_trait::async_trait]
    impl Worker for CustomSourceWorker {
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn max_running_requests(&self) -> Option<u16> {
            self.window.get()
        }
        fn reported_window(&self) -> Option<WindowSource<'_>> {
            Some(self.window.source())
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    #[test]
    fn custom_worker_with_reported_window_tracks_live_bounds_without_basic_worker() {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://p1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let decode = Arc::new(CustomSourceWorker {
            inner: BasicWorkerBuilder::new("grpc://d1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
            window: ReportedWindow::default(),
        });
        assert!(decode.running_window_moves().is_some());
        let snap = RoutingSnapshot::of(Arc::from([prefill, decode.clone() as Arc<dyn Worker>]));
        let bound = || {
            snap.grpc_decode_window_on(
                PdPairingMode::Lenient,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            )
        };
        assert_eq!(bound(), Some(DecodeWindowBound::Unbounded));
        decode.window.set(4);
        assert_eq!(bound(), Some(DecodeWindowBound::Bounded(4)));
        decode.window.set(12);
        assert_eq!(bound(), Some(DecodeWindowBound::Bounded(12)));
        decode.window.set(0);
        assert_eq!(bound(), Some(DecodeWindowBound::Unbounded));
    }

    #[derive(Debug)]
    struct ReportedOnlyWorker {
        inner: BasicWorker,
        window: ReportedWindow,
    }

    #[async_trait::async_trait]
    impl Worker for ReportedOnlyWorker {
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn reported_window(&self) -> Option<WindowSource<'_>> {
            Some(self.window.source())
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    #[test]
    fn worker_implementing_only_reported_window_delegates_defaults() {
        use crate::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://p1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let decode = Arc::new(ReportedOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://d1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
            window: ReportedWindow::default(),
        });
        let snap = RoutingSnapshot::of(Arc::from([prefill, decode.clone() as Arc<dyn Worker>]));
        let load = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                max_running_requests: 4,
                ..Default::default()
            }],
            ..Default::default()
        };
        decode.record_running_window(&load);
        assert_eq!(decode.max_running_requests(), Some(4));
        assert_eq!(
            snap.grpc_decode_window_on(
                PdPairingMode::Lenient,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            ),
            Some(DecodeWindowBound::Bounded(4))
        );

        let labelled = Arc::new(ReportedOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://d2:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .label("max_running_requests", "16")
                .build(),
            window: ReportedWindow::default(),
        });
        labelled.record_running_window(&load);
        assert_eq!(labelled.max_running_requests(), Some(16));
        assert!(labelled.window.get().is_none());
        assert!(labelled.running_window_moves().is_none());

        labelled.window.set(4);
        let narrow: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://d3:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .label("max_running_requests", "4")
                .build(),
        );
        let prefill2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://p2:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let labelled_snap =
            RoutingSnapshot::of(Arc::from([prefill2, narrow, labelled as Arc<dyn Worker>]));
        assert_eq!(
            labelled_snap.grpc_decode_window_on(
                PdPairingMode::Lenient,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            ),
            Some(DecodeWindowBound::Bounded(16))
        );
    }

    #[derive(Debug)]
    struct UntrackedAtomicWorker {
        inner: BasicWorker,
        window: AtomicU16,
    }

    #[async_trait::async_trait]
    impl Worker for UntrackedAtomicWorker {
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn max_running_requests(&self) -> Option<u16> {
            NonZeroU16::new(self.window.load(Ordering::Relaxed)).map(NonZeroU16::get)
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    #[test]
    fn custom_worker_with_untracked_atomic_window_leaves_bucket_unbounded() {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://p1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(UntrackedAtomicWorker {
            inner: BasicWorkerBuilder::new("grpc://d1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
            window: AtomicU16::new(4),
        });
        let snap = RoutingSnapshot::of(Arc::from([prefill, decode]));
        assert_eq!(
            snap.grpc_decode_window_on(
                PdPairingMode::Lenient,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            ),
            Some(DecodeWindowBound::Unbounded)
        );
    }

    #[test]
    fn routing_snapshot_of_does_not_block_on_unlabelled_custom_decode_without_hooks() {
        use std::{sync::mpsc, thread, time::Duration};

        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://p1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let (tx, _rx) = watch::channel(4u16);
        let decode: Arc<WatchOnlyWorker> = Arc::new(WatchOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://d1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
            tx,
            expose_moves: false,
        });
        assert!(decode.reported_window().is_none());
        assert!(decode.running_window_moves().is_none());
        let members: Workers = Arc::from([prefill, decode.clone() as Arc<dyn Worker>]);
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let decode_writer = Arc::clone(&decode);
        let writer = thread::spawn(move || {
            decode_writer.tx.send_modify(|_| {
                let _ = locked_tx.send(());
                let _ = release_rx.recv();
            });
        });
        locked_rx.recv().expect("writer holds watch write lock");
        let (done_tx, done_rx) = mpsc::channel();
        let bg = thread::spawn(move || {
            let snap = RoutingSnapshot::of(members);
            let _ = done_tx.send(snap);
        });
        let snap = done_rx.recv_timeout(Duration::from_secs(5)).ok();
        let _ = release_tx.send(());
        writer.join().expect("writer thread");
        bg.join().expect("snapshot thread");
        let snap = snap.expect(
            "RoutingSnapshot::of blocked on an unlabelled custom decode without notification hooks",
        );
        assert_eq!(
            snap.grpc_decode_window_on(
                PdPairingMode::Lenient,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            ),
            Some(DecodeWindowBound::Unbounded)
        );
    }

    type BucketSampleHook = Box<dyn FnOnce(usize)>;

    thread_local! {
        static AFTER_BUCKET_SAMPLE_HOOK: std::cell::RefCell<Option<BucketSampleHook>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(super) fn run_after_bucket_sample_hook(index: usize) {
        let hook = AFTER_BUCKET_SAMPLE_HOOK.with(|cell| cell.borrow_mut().take());
        if let Some(hook) = hook {
            hook(index);
        }
    }

    #[test]
    fn grpc_decode_windows_rejects_torn_multi_runtime_read() {
        let vllm_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://pv:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let vllm_decode = Arc::new(ReportedOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://dv:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
            window: ReportedWindow::default(),
        });
        let ts_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://pt:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .build(),
        );
        let ts_decode = Arc::new(ReportedOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://dt:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .build(),
            window: ReportedWindow::default(),
        });
        vllm_decode.window.set(4);
        ts_decode.window.set(8);
        let snap = RoutingSnapshot::of(Arc::from([
            vllm_prefill,
            Arc::clone(&vllm_decode) as Arc<dyn Worker>,
            ts_prefill,
            Arc::clone(&ts_decode) as Arc<dyn Worker>,
        ]));

        let vllm_hook = Arc::clone(&vllm_decode);
        let ts_hook = Arc::clone(&ts_decode);
        AFTER_BUCKET_SAMPLE_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |idx| {
                assert_eq!(idx, 0);
                vllm_hook.window.set(8);
                ts_hook.window.set(4);
            }));
        });
        assert!(
            snap.grpc_decode_windows(PdPairingMode::Lenient, |_| true)
                .is_none(),
            "multi-runtime read must reject torn bounds when bucket 0 widens before bucket 1 shrinks"
        );
        let settled: Vec<_> = snap
            .grpc_decode_windows(PdPairingMode::Lenient, |_| true)
            .expect("settled snapshot must be coherent")
            .collect();
        assert_eq!(
            settled,
            vec![
                (RuntimeType::Vllm, DecodeWindowBound::Bounded(8)),
                (RuntimeType::TokenSpeed, DecodeWindowBound::Bounded(4)),
            ]
        );
    }

    #[test]
    fn grpc_decode_windows_ignores_non_preferred_runtime_updates_and_keeps_fallback() {
        use std::{
            thread,
            time::{Duration, Instant},
        };

        let vllm_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://pv:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let vllm_decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://dv:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .label("max_running_requests", "4")
                .build(),
        );
        let trt_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://pt:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Trtllm)
                .build(),
        );
        let trt_decode = Arc::new(ReportedOnlyWorker {
            inner: BasicWorkerBuilder::new("grpc://dt:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Trtllm)
                .build(),
            window: ReportedWindow::default(),
        });
        trt_decode.window.set(4);

        let rx = trt_decode.window.moves();
        let held = rx.borrow();
        let trt_bg = Arc::clone(&trt_decode);
        let writer = thread::spawn(move || {
            trt_bg.window.set(8);
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while trt_decode.window.get() != Some(8) && Instant::now() < deadline {
            thread::yield_now();
        }
        let observed = trt_decode.window.get();

        let vllm_first = RoutingSnapshot::of(Arc::from([
            Arc::clone(&vllm_prefill),
            Arc::clone(&vllm_decode),
            Arc::clone(&trt_prefill),
            Arc::clone(&trt_decode) as Arc<dyn Worker>,
        ]));
        let trt_first = RoutingSnapshot::of(Arc::from([
            Arc::clone(&trt_prefill),
            Arc::clone(&trt_decode) as Arc<dyn Worker>,
            vllm_prefill,
            vllm_decode,
        ]));
        let trt_only = RoutingSnapshot::of(Arc::from([
            trt_prefill,
            Arc::clone(&trt_decode) as Arc<dyn Worker>,
        ]));

        let vllm_first_bounds: Option<Vec<_>> = vllm_first
            .grpc_decode_windows(PdPairingMode::Lenient, |rt| rt == RuntimeType::Vllm)
            .map(Iterator::collect);
        let trt_first_bounds: Option<Vec<_>> = trt_first
            .grpc_decode_windows(PdPairingMode::Lenient, |rt| rt == RuntimeType::Vllm)
            .map(Iterator::collect);
        let inflight_fallback =
            trt_only.grpc_decode_windows(PdPairingMode::Lenient, |rt| rt == RuntimeType::Vllm);

        drop(held);
        writer.join().expect("trtllm window writer thread");

        assert_eq!(observed, Some(8));
        assert_eq!(
            vllm_first_bounds,
            Some(vec![(RuntimeType::Vllm, DecodeWindowBound::Bounded(4))])
        );
        assert_eq!(
            trt_first_bounds,
            Some(vec![(RuntimeType::Vllm, DecodeWindowBound::Bounded(4))])
        );
        assert!(inflight_fallback.is_none());

        let settled_fallback: Vec<_> = trt_only
            .grpc_decode_windows(PdPairingMode::Lenient, |rt| rt == RuntimeType::Vllm)
            .expect("settled fallback snapshot must be coherent")
            .collect();
        assert_eq!(
            settled_fallback,
            vec![(RuntimeType::Trtllm, DecodeWindowBound::Bounded(8))]
        );

        let trt_hook = Arc::clone(&trt_decode);
        AFTER_BUCKET_SAMPLE_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |idx| {
                assert_eq!(idx, 0);
                trt_hook.window.set(12);
            }));
        });
        let preferred_during_epoch_move: Vec<_> = trt_first
            .grpc_decode_windows(PdPairingMode::Lenient, |rt| rt == RuntimeType::Vllm)
            .expect("epoch move on non-preferred runtime must not abort preferred sample")
            .collect();
        assert_eq!(
            preferred_during_epoch_move,
            vec![(RuntimeType::Vllm, DecodeWindowBound::Bounded(4))]
        );

        let trt_hook = Arc::clone(&trt_decode);
        AFTER_BUCKET_SAMPLE_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |idx| {
                assert_eq!(idx, 0);
                trt_hook.window.set(16);
            }));
        });
        assert!(
            trt_first
                .grpc_decode_windows(PdPairingMode::Lenient, |_| true)
                .is_none(),
            "epoch move on a sampled runtime must still abort coherent read"
        );
    }

    #[test]
    fn has_http_pd_pairs_matches_pairing_modes() {
        let http_decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://d1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let only_decode = RoutingSnapshot::of(Arc::from([Arc::clone(&http_decode)]));
        for mode in [
            PdPairingMode::Off,
            PdPairingMode::Lenient,
            PdPairingMode::Strict,
        ] {
            assert!(!only_decode.has_http_pd_pairs(mode));
        }

        let sglang_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://p1:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Sglang)
                .build(),
        );
        let mismatched = RoutingSnapshot::of(Arc::from([
            Arc::clone(&sglang_prefill),
            Arc::clone(&http_decode),
        ]));
        assert!(mismatched.has_http_pd_pairs(PdPairingMode::Off));
        assert!(!mismatched.has_http_pd_pairs(PdPairingMode::Lenient));
        assert!(!mismatched.has_http_pd_pairs(PdPairingMode::Strict));

        let vllm_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://p2:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let compatible = RoutingSnapshot::of(Arc::from([vllm_prefill, http_decode]));
        assert!(compatible.has_http_pd_pairs(PdPairingMode::Off));
        assert!(compatible.has_http_pd_pairs(PdPairingMode::Lenient));
        assert!(!compatible.has_http_pd_pairs(PdPairingMode::Strict));

        let strict_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://p3:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .label("pairing_protocol", "v1")
                .build(),
        );
        let strict_decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://d2:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .label("pairing_protocol", "v1")
                .build(),
        );
        let strict_snap = RoutingSnapshot::of(Arc::from([strict_prefill, strict_decode]));
        assert!(strict_snap.has_http_pd_pairs(PdPairingMode::Strict));

        let mut distinct_members: Vec<Arc<dyn Worker>> = Vec::with_capacity(66);
        distinct_members.push(Arc::new(
            BasicWorkerBuilder::new("http://p-distinct:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .label("pairing_protocol", "proto-match")
                .build(),
        ));
        for i in 0..64 {
            distinct_members.push(Arc::new(
                BasicWorkerBuilder::new(format!("http://d-distinct-{i}:8000"))
                    .model(ModelCard::new("m"))
                    .worker_type(WorkerType::Decode)
                    .connection_mode(ConnectionMode::Http)
                    .runtime_type(RuntimeType::Vllm)
                    .label("pairing_protocol", format!("proto-{i}"))
                    .build(),
            ));
        }
        let no_match_snap = RoutingSnapshot::of(Arc::from(distinct_members.as_slice()));
        assert!(no_match_snap.has_http_pd_pairs(PdPairingMode::Off));
        assert!(!no_match_snap.has_http_pd_pairs(PdPairingMode::Lenient));
        assert!(!no_match_snap.has_http_pd_pairs(PdPairingMode::Strict));

        distinct_members.push(Arc::new(
            BasicWorkerBuilder::new("http://d-distinct-match:8000")
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .label("pairing_protocol", "proto-match")
                .build(),
        ));
        let match_snap = RoutingSnapshot::of(Arc::from(distinct_members));
        assert!(match_snap.has_http_pd_pairs(PdPairingMode::Lenient));
        assert!(match_snap.has_http_pd_pairs(PdPairingMode::Strict));
    }

    #[test]
    fn eligible_for_model_indexes_provider_diversity_aliases_wildcards_and_refreshes() {
        use crate::worker::WorkerSpec;

        let openai_takes = |p: Option<&ProviderType>| {
            matches!(
                p,
                None | Some(ProviderType::OpenAI | ProviderType::XAI | ProviderType::Custom(_))
            )
        };
        let anthropic_takes = |p: Option<&ProviderType>| matches!(p, Some(ProviderType::Anthropic));
        let gemini_takes = |p: Option<&ProviderType>| matches!(p, Some(ProviderType::Gemini));
        fn urls<F: Fn(Option<&ProviderType>) -> bool>(
            snap: &RoutingSnapshot,
            model: &str,
            filter: (
                Option<WorkerType>,
                Option<ConnectionMode>,
                Option<RuntimeType>,
            ),
            takes: Option<F>,
        ) -> Vec<String> {
            let mut out: Vec<String> = snap
                .eligible_for_model(model, filter, takes)
                .expect("fleet snapshot carries provider index")
                .map(|w| w.url().to_owned())
                .collect();
            out.sort();
            out
        }

        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let proxy_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://proxy-a:8000")
                .runtime_type(RuntimeType::External)
                .model(
                    ModelCard::new("gemini-2.5-pro")
                        .with_alias("gem-pro")
                        .with_provider(ProviderType::Gemini),
                )
                .build(),
        );
        let proxy_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://proxy-b:8000")
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("gemini-2.5-flash").with_provider(ProviderType::Gemini))
                .build(),
        );
        registry.register(Arc::clone(&proxy_a)).expect("proxy_a");
        registry.register(proxy_b).expect("proxy_b");

        let snap = registry.global_generation();
        assert_eq!(
            urls(
                &snap,
                "gemini-2.5-pro",
                (None, None, None),
                Some(&openai_takes)
            ),
            vec!["http://proxy-a:8000"]
        );
        assert_eq!(
            urls(&snap, "gem-pro", (None, None, None), Some(&openai_takes)),
            vec!["http://proxy-a:8000"]
        );
        assert_eq!(
            urls(
                &snap,
                "gemini-2.5-flash",
                (None, None, None),
                Some(&openai_takes)
            ),
            vec!["http://proxy-b:8000"]
        );

        let mut openai_spec = WorkerSpec::new("http://openai:8000");
        openai_spec.runtime_type = RuntimeType::External;
        openai_spec.provider = Some(ProviderType::OpenAI);
        let openai_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(openai_spec)
                .model(ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI))
                .build(),
        );
        let mut ant_spec = WorkerSpec::new("http://anthropic:8000");
        ant_spec.runtime_type = RuntimeType::External;
        ant_spec.provider = Some(ProviderType::Anthropic);
        let ant_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(ant_spec)
                .model(ModelCard::new("claude-dedicated").with_provider(ProviderType::Anthropic))
                .build(),
        );
        let mut wild_spec = WorkerSpec::new("http://wild-openai:8000");
        wild_spec.runtime_type = RuntimeType::External;
        wild_spec.provider = Some(ProviderType::OpenAI);
        let wild_worker: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::from_spec(wild_spec).build());
        registry.register(openai_worker).expect("openai");
        registry.register(ant_worker).expect("anthropic");
        registry.register(wild_worker).expect("wild");

        let snap = registry.global_generation();
        assert_eq!(
            urls(&snap, "gem-pro", (None, None, None), Some(&gemini_takes)),
            vec!["http://proxy-a:8000"]
        );
        assert_eq!(
            urls(&snap, "gem-pro", (None, None, None), Some(&openai_takes)),
            vec!["http://proxy-a:8000", "http://wild-openai:8000"]
        );
        assert!(urls(&snap, "gpt-4o", (None, None, None), Some(&anthropic_takes)).is_empty());
        assert_eq!(
            urls(
                &snap,
                "claude-dedicated",
                (None, None, None),
                Some(&openai_takes)
            ),
            vec!["http://wild-openai:8000"]
        );

        assert!(registry.refresh_models(
            &proxy_a,
            vec![ModelCard::new("claude-4-sonnet")
                .with_alias("sonnet")
                .with_provider(ProviderType::Anthropic)],
        ));
        let snap = registry.global_generation();
        assert_eq!(
            urls(&snap, "sonnet", (None, None, None), Some(&anthropic_takes)),
            vec!["http://proxy-a:8000"]
        );
        assert!(urls(&snap, "gem-pro", (None, None, None), Some(&gemini_takes)).is_empty());

        let mut custom_a = WorkerSpec::new("http://custom-a:8000");
        custom_a.connection_mode = ConnectionMode::Grpc;
        custom_a.provider = Some(ProviderType::Custom("vendor-a".to_owned()));
        let mut custom_b = WorkerSpec::new("http://custom-b:8000");
        custom_b.connection_mode = ConnectionMode::Grpc;
        custom_b.provider = Some(ProviderType::Custom("vendor-b".to_owned()));
        let custom_snap = RoutingSnapshot::of_fleet(Arc::from([
            Arc::new(
                BasicWorkerBuilder::from_spec(custom_a)
                    .model(ModelCard::new("m"))
                    .build(),
            ) as Arc<dyn Worker>,
            Arc::new(
                BasicWorkerBuilder::from_spec(custom_b)
                    .model(ModelCard::new("m"))
                    .build(),
            ) as Arc<dyn Worker>,
        ]));
        let only_a = |p: Option<&ProviderType>| matches!(p, Some(ProviderType::Custom(name)) if name == "vendor-a");
        assert_eq!(
            urls(
                &custom_snap,
                "m",
                (None, Some(ConnectionMode::Grpc), None),
                Some(&only_a)
            ),
            vec!["http://custom-a:8000"]
        );
    }

    #[test]
    fn fleet_only_provider_index_scales_linearly_with_model_count() {
        use std::sync::atomic::AtomicUsize;

        #[derive(Debug)]
        struct CountingProviderWorker {
            inner: BasicWorker,
            effective_calls: Arc<AtomicUsize>,
        }

        #[async_trait::async_trait]
        impl Worker for CountingProviderWorker {
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.inner.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.inner.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.inner.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.inner.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.inner.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.inner.set_status(status);
            }
            fn load(&self) -> usize {
                self.inner.load()
            }
            fn increment_load(&self) {
                self.inner.increment_load();
            }
            fn decrement_load(&self) {
                self.inner.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.inner.routing_key_load()
            }
            fn routing_key_inflight(&self, key: &str) -> usize {
                self.inner.routing_key_inflight(key)
            }
            fn increment_routing_key_load(&self, key: &str) {
                self.inner.increment_routing_key_load(key);
            }
            fn decrement_routing_key_load(&self, key: &str) {
                self.inner.decrement_routing_key_load(key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.inner.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.inner.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.inner.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.inner.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.inner.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.inner.http_client_handle_if_initialized()
            }
            fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
                self.effective_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.effective_provider_for_model(model_id)
            }
            fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
                self.inner.known_card_provider(model_id)
            }
            fn single_spec_provider(&self) -> Option<&ProviderType> {
                self.inner.single_spec_provider()
            }
            fn supports_model(&self, model_id: &str) -> bool {
                self.inner.supports_model(model_id)
            }
            fn models(&self) -> Vec<ModelCard> {
                self.inner.models()
            }
            fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
                self.inner.any_model(pred)
            }
            fn set_models(&self, models: Vec<ModelCard>) {
                self.inner.set_models(models);
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.inner.engine_connection().await
            }
        }

        const CARDS: usize = 8;
        let effective_calls = Arc::new(AtomicUsize::new(0));
        let initial_cards: Vec<ModelCard> = (0..CARDS)
            .map(|i| ModelCard::new(format!("model-{i}")).with_provider(ProviderType::Anthropic))
            .collect();
        let worker: Arc<dyn Worker> = Arc::new(CountingProviderWorker {
            inner: BasicWorkerBuilder::new("http://multi-model-proxy:8000")
                .runtime_type(RuntimeType::External)
                .models(initial_cards)
                .build(),
            effective_calls: Arc::clone(&effective_calls),
        });

        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        registry
            .register(Arc::clone(&worker))
            .expect("register multi-model proxy");
        assert_eq!(
            effective_calls.load(Ordering::Relaxed),
            CARDS,
            "registering a worker with {CARDS} cards must call effective_provider_for_model O(K) times, not O(K^2)"
        );

        let fleet = registry.global_generation();
        let found: Vec<&str> = fleet
            .eligible_for_model(
                "model-3",
                (None, None, None),
                Some(|p: Option<&ProviderType>| matches!(p, Some(ProviderType::Anthropic))),
            )
            .expect("fleet snapshot carries provider index")
            .map(|w| w.url())
            .collect();
        assert_eq!(found, vec!["http://multi-model-proxy:8000"]);
        assert_eq!(
            fleet
                .eligible_for_model(
                    "missing-model",
                    (None, None, None),
                    None::<fn(Option<&ProviderType>) -> bool>,
                )
                .expect("fleet snapshot distinguishes a genuine miss from an unavailable index")
                .count(),
            0
        );
        let per_model = registry.generation("model-3");
        assert!(
            per_model
                .eligible_for_model(
                    "model-3",
                    (None, None, None),
                    None::<fn(Option<&ProviderType>) -> bool>,
                )
                .is_none(),
            "per-model generation must return None rather than silently reporting empty"
        );

        effective_calls.store(0, Ordering::Relaxed);
        let refreshed_cards: Vec<ModelCard> = (0..CARDS)
            .map(|i| ModelCard::new(format!("refreshed-{i}")).with_provider(ProviderType::Gemini))
            .collect();
        assert!(registry.refresh_models(&worker, refreshed_cards));
        assert_eq!(
            effective_calls.load(Ordering::Relaxed),
            CARDS,
            "refresh_models with {CARDS} cards must call effective_provider_for_model O(K) times, not O(K^2)"
        );

        effective_calls.store(0, Ordering::Relaxed);
        let non_fleet = RoutingSnapshot::of(Arc::from([Arc::clone(&worker)]));
        assert_eq!(
            effective_calls.load(Ordering::Relaxed),
            0,
            "per-model RoutingSnapshot::of must not build the fleet provider index"
        );
        assert!(
            non_fleet
                .eligible_for_model(
                    "refreshed-0",
                    (None, None, None),
                    None::<fn(Option<&ProviderType>) -> bool>,
                )
                .is_none(),
            "RoutingSnapshot::of must report None when provider index is unavailable"
        );

        effective_calls.store(0, Ordering::Relaxed);
        assert!(registry
            .remove_by_url("http://multi-model-proxy:8000")
            .is_some());
        assert_eq!(
            effective_calls.load(Ordering::Relaxed),
            0,
            "removing the only worker must not call effective_provider_for_model"
        );
    }

    #[test]
    fn eligible_for_model_prefers_card_provider_over_worker_default_and_keeps_providerless_fallback(
    ) {
        use crate::worker::WorkerSpec;

        let openai_takes = |p: Option<&ProviderType>| {
            matches!(
                p,
                None | Some(ProviderType::OpenAI | ProviderType::XAI | ProviderType::Custom(_))
            )
        };
        let anthropic_takes = |p: Option<&ProviderType>| matches!(p, Some(ProviderType::Anthropic));
        let urls = |snap: &RoutingSnapshot, takes: &dyn Fn(Option<&ProviderType>) -> bool| {
            let mut out: Vec<String> = snap
                .eligible_for_model("shared", (None, None, None), Some(takes))
                .expect("fleet snapshot carries provider index")
                .map(|w| w.url().to_owned())
                .collect();
            out.sort();
            out
        };

        let make_ant_default = |url: &str, card_provider: ProviderType| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.runtime_type = RuntimeType::External;
            spec.provider = Some(ProviderType::Anthropic);
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .model(ModelCard::new("shared").with_provider(card_provider))
                    .build(),
            )
        };

        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        registry
            .register(make_ant_default(
                "http://ant-card:8000",
                ProviderType::Anthropic,
            ))
            .expect("ant-card");
        registry
            .register(make_ant_default(
                "http://openai-card:8000",
                ProviderType::OpenAI,
            ))
            .expect("openai-card");

        let two_snap = registry.global_generation();
        assert_eq!(
            urls(&two_snap, &anthropic_takes),
            vec!["http://ant-card:8000"],
            "explicit OpenAI card on Anthropic-default proxy must not pass Anthropic filter"
        );
        assert_eq!(
            urls(&two_snap, &openai_takes),
            vec!["http://openai-card:8000"],
            "explicit Anthropic card on Anthropic-default proxy must not pass OpenAI filter"
        );

        let mut gemini_spec = WorkerSpec::new("http://gemini:8000");
        gemini_spec.runtime_type = RuntimeType::External;
        gemini_spec.provider = Some(ProviderType::Gemini);
        registry
            .register(Arc::new(
                BasicWorkerBuilder::from_spec(gemini_spec)
                    .model(ModelCard::new("gemini-2.5").with_provider(ProviderType::Gemini))
                    .build(),
            ))
            .expect("gemini");

        let three_snap = registry.global_generation();
        assert_eq!(
            urls(&three_snap, &anthropic_takes),
            vec!["http://ant-card:8000"],
            "adding a third provider must still exclude Anthropic-default proxy's OpenAI card"
        );
        assert_eq!(
            urls(&three_snap, &openai_takes),
            vec!["http://openai-card:8000"]
        );

        let providerless: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://providerless:8000")
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("shared").with_provider(ProviderType::Anthropic))
                .build(),
        );
        registry.register(providerless).expect("providerless");
        let with_providerless = registry.global_generation();
        assert_eq!(
            urls(&with_providerless, &anthropic_takes),
            vec!["http://ant-card:8000", "http://providerless:8000"]
        );
        assert_eq!(
            urls(&with_providerless, &openai_takes),
            vec!["http://openai-card:8000", "http://providerless:8000"],
            "providerless proxy stays eligible on fallback OpenAI router via takes(None)"
        );
    }

    #[test]
    fn providerless_worker_cards_do_not_make_the_fleet_mixed() {
        let snap = RoutingSnapshot::of_fleet(Arc::from([Arc::new(
            BasicWorkerBuilder::new("https://llm-gateway.example")
                .runtime_type(RuntimeType::External)
                .models(vec![
                    ModelCard::new("claude-sonnet-4-5").with_provider(ProviderType::Anthropic),
                    ModelCard::new("sonnet-latest"),
                    ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI),
                ])
                .build(),
        ) as Arc<dyn Worker>]));
        let selectable = |model: &str, router: ProviderType| {
            snap.eligible_for_model(
                model,
                (None, None, None),
                Some(move |p: Option<&ProviderType>| p == Some(&router)),
            )
            .expect("fleet snapshot carries provider index")
            .count()
        };

        let served = [
            ("claude-sonnet-4-5", ProviderType::Anthropic),
            ("sonnet-latest", ProviderType::Anthropic),
            ("gpt-4o", ProviderType::Anthropic),
            ("sonnet-latest", ProviderType::Gemini),
        ]
        .map(|(model, router)| selectable(model, router));
        assert_eq!(
            served, [1; 4],
            "a lone providerless worker stays selectable for every model on any router"
        );
    }

    #[test]
    fn eligible_for_model_does_not_scan_workers_of_other_providers() {
        use std::sync::atomic::AtomicUsize;

        use crate::{test_support::counting_url_and_metadata_reads, worker::WorkerSpec};

        let external = |url: String, provider: ProviderType, serves: bool| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.runtime_type = RuntimeType::External;
            spec.provider = Some(provider.clone());
            let builder = BasicWorkerBuilder::from_spec(spec);
            Arc::new(if serves {
                builder
                    .model(ModelCard::new("shared").with_provider(provider))
                    .build()
            } else {
                builder.build()
            })
        };
        let takes_calls_and_refused_reads = |refused: usize| {
            let reads = Arc::new(AtomicUsize::new(0));
            let mut members = vec![external(
                "http://anthropic:8000".to_owned(),
                ProviderType::Anthropic,
                true,
            )];
            for i in 0..refused {
                for serves in [true, false] {
                    let url = format!("http://openai-{i}-{serves}:8000");
                    members.push(counting_url_and_metadata_reads(
                        external(url, ProviderType::OpenAI, serves),
                        Arc::clone(&reads),
                        Arc::clone(&reads),
                    ));
                }
            }
            let snap = RoutingSnapshot::of_fleet(Arc::from(members));
            reads.store(0, Ordering::Relaxed);
            let asked = AtomicUsize::new(0);
            let found: Vec<&str> = snap
                .eligible_for_model(
                    "shared",
                    (None, None, None),
                    Some(|p: Option<&ProviderType>| {
                        asked.fetch_add(1, Ordering::Relaxed);
                        p == Some(&ProviderType::Anthropic)
                    }),
                )
                .expect("fleet snapshot carries provider index")
                .map(|w| w.url())
                .collect();
            assert_eq!(found, ["http://anthropic:8000"]);
            (asked.load(Ordering::Relaxed), reads.load(Ordering::Relaxed))
        };

        assert_eq!(
            takes_calls_and_refused_reads(64),
            takes_calls_and_refused_reads(4),
            "a request's work must not grow with the workers its router refuses"
        );
        assert_eq!(
            takes_calls_and_refused_reads(4).1,
            0,
            "a request must read no worker its router refuses"
        );
    }

    #[test]
    fn eligible_for_model_does_not_scan_workers_of_other_buckets() {
        use std::sync::atomic::AtomicUsize;

        use crate::test_support::counting_url_and_metadata_reads;

        let serving = |url: &str, worker_type, connection| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .connection_mode(connection)
                    .runtime_type(RuntimeType::Sglang)
                    .model(ModelCard::new("shared"))
                    .build(),
            )
        };
        let reads = Arc::new(AtomicUsize::new(0));
        let mut members = vec![serving(
            "http://regular:8000",
            WorkerType::Regular,
            ConnectionMode::Http,
        )];
        for i in 0..8 {
            let url = format!("grpc://prefill-{i}:8000");
            members.push(counting_url_and_metadata_reads(
                serving(&url, WorkerType::Prefill, ConnectionMode::Grpc),
                Arc::clone(&reads),
                Arc::clone(&reads),
            ));
        }
        let snap = RoutingSnapshot::of_fleet(Arc::from(members));
        reads.store(0, Ordering::Relaxed);

        let found: Vec<&str> = snap
            .eligible_for_model(
                "shared",
                (Some(WorkerType::Regular), Some(ConnectionMode::Http), None),
                None::<fn(Option<&ProviderType>) -> bool>,
            )
            .expect("fleet snapshot carries provider index")
            .map(|w| w.url())
            .collect();
        assert_eq!(found, ["http://regular:8000"]);
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "a request must read no worker of another bucket"
        );
    }

    #[test]
    fn realtime_summary_and_native_index_are_populated_accurately() {
        use crate::{
            model_card::ModelCard,
            realtime::{
                NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat,
                RealtimeOperation, RealtimeSessionLimits, RealtimeTurnDetection,
                REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
            },
        };

        let encode = |dp_size: u32, ranks: Vec<u32>| {
            let pcm = RealtimeAudioFormat {
                encoding: RealtimeAudioEncoding::PcmS16le,
                sample_rate_hz: 16_000,
                channels: 1,
            };
            NativeRealtimeCapabilities {
                protocol_version: REALTIME_PROTOCOL_VERSION,
                min_protocol_version: REALTIME_PROTOCOL_VERSION,
                max_protocol_version: REALTIME_PROTOCOL_VERSION,
                engine: "vllm".to_owned(),
                model_id: "m".to_owned(),
                model_revision: String::new(),
                operations: vec![RealtimeOperation::Transcription],
                supported_input_formats: vec![pcm],
                native_input_format: pcm,
                supported_turn_detection: vec![RealtimeTurnDetection::Manual],
                max_sessions: 4,
                data_parallel_size: dp_size,
                available_dp_ranks: ranks,
                limits: RealtimeSessionLimits::default(),
                emits_provisional_partials: false,
                supports_language_hint: false,
                supports_prompt_hint: false,
                emits_pre_commit_partials: false,
                segment_duration_ms: None,
            }
            .encode_label()
            .expect("valid caps")
        };

        let plain_http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://plain:8000")
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("m"))
                .build(),
        );
        let zmq: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc://zmq-native")
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encode(1, vec![0]))
                .build(),
        );
        let plain_snap =
            RoutingSnapshot::of(Arc::from([Arc::clone(&plain_http), Arc::clone(&zmq)]));
        assert_eq!(
            plain_snap.realtime_summary(),
            RealtimePoolSummary::default()
        );
        assert!(plain_snap.native_realtime.is_none());
        assert_eq!(plain_snap.native_realtime_worker_count(), 0);
        assert_eq!(plain_snap.native_realtime_listener_count(), 0);

        let relay_wild: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://wild:8001")
                .connection_mode(ConnectionMode::Http)
                .label("realtime", "true")
                .build(),
        );
        let ext: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://api.example.com/v1")
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .build(),
        );
        let r0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://dp:50051")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(0, 2)
                .model(ModelCard::new("m"))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encode(2, vec![0, 1]))
                .build(),
        );
        let r1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://dp:50051")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(1, 2)
                .model(ModelCard::new("m"))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encode(2, vec![0, 1]))
                .build(),
        );
        let high: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://high:50052")
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encode(80, vec![70]))
                .build(),
        );
        let fleet =
            RoutingSnapshot::of_fleet(Arc::from([plain_http, zmq, relay_wild, ext, r0, r1, high]));
        assert_eq!(
            fleet.realtime_summary(),
            RealtimePoolSummary {
                has_http_realtime: true,
                has_native_realtime: true,
                has_external: true,
                has_wildcard_http_realtime: true,
            }
        );
        assert_eq!(fleet.native_realtime_worker_count(), 3);
        assert_eq!(fleet.native_realtime_listener_count(), 2);
        let op = Some(RealtimeOperation::Transcription);
        assert!(fleet.has_native_realtime_matching(op, REALTIME_PROTOCOL_VERSION));
        assert!(!fleet.has_native_realtime_matching(op, REALTIME_PROTOCOL_VERSION + 1));
        assert_eq!(fleet.native_realtime_workers().len(), 3);
        assert!(fleet.native_realtime_summary().is_some());
    }

    #[test]
    fn of_model_filters_native_realtime_by_caps_model_id_and_same_card_alias() {
        use crate::{
            model_card::ModelCard,
            realtime::{
                NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat,
                RealtimeOperation, RealtimeSessionLimits, RealtimeTurnDetection,
                REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
            },
            worker::{WorkerModels, WorkerStatus},
        };

        let pcm = RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        let make_caps = |model_id: &str, max_version: u32, dp_size: u32, ranks: Vec<u32>| {
            NativeRealtimeCapabilities {
                protocol_version: REALTIME_PROTOCOL_VERSION,
                min_protocol_version: REALTIME_PROTOCOL_VERSION,
                max_protocol_version: max_version,
                engine: "vllm".to_owned(),
                model_id: model_id.to_owned(),
                model_revision: String::new(),
                operations: vec![RealtimeOperation::Transcription],
                supported_input_formats: vec![pcm],
                native_input_format: pcm,
                supported_turn_detection: vec![RealtimeTurnDetection::Manual],
                max_sessions: 4,
                data_parallel_size: dp_size,
                available_dp_ranks: ranks,
                limits: RealtimeSessionLimits::default(),
                emits_provisional_partials: false,
                supports_language_hint: false,
                supports_prompt_hint: false,
                emits_pre_commit_partials: false,
                segment_duration_ms: None,
            }
            .encode_label()
            .expect("valid caps")
        };

        let encoded = make_caps("model-a", REALTIME_PROTOCOL_VERSION, 1, vec![0]);
        let multi: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://multi-card:50051")
                .connection_mode(ConnectionMode::Grpc)
                .models(WorkerModels::Multi(vec![
                    ModelCard::new("model-a")
                        .with_alias("alias-a")
                        .with_alias(UNKNOWN_MODEL_ID),
                    ModelCard::new("model-b"),
                ]))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encoded.clone())
                .build(),
        );
        let members: Workers = Arc::from([multi]);
        let op = Some(RealtimeOperation::Transcription);

        let fleet_snap = RoutingSnapshot::of_fleet(Arc::clone(&members));
        assert!(
            !fleet_snap
                .native_realtime_models_for_listener("grpc://multi-card:50051")
                .iter()
                .any(|m| m.as_ref() == UNKNOWN_MODEL_ID),
            "reserved unknown alias must not appear in listener model list"
        );
        assert!(fleet_snap.native_realtime_view(UNKNOWN_MODEL_ID).is_none());
        let unknown_snap = RoutingSnapshot::of_model(UNKNOWN_MODEL_ID, Arc::clone(&members));
        assert!(unknown_snap
            .native_realtime_view(UNKNOWN_MODEL_ID)
            .is_none());

        for name in ["model-a", "alias-a"] {
            let snap = RoutingSnapshot::of_model(name, Arc::clone(&members));
            assert!(snap.realtime_summary().has_native_realtime, "{name}");
            assert!(
                snap.has_native_realtime_matching(op, REALTIME_PROTOCOL_VERSION),
                "{name}"
            );
            assert_eq!(snap.native_realtime_workers().len(), 1, "{name}");
        }
        let canonical_snap = RoutingSnapshot::of_model("model-a", Arc::clone(&members));
        assert!(canonical_snap.native_realtime_view("model-a").is_some());
        assert!(canonical_snap.native_realtime_view("alias-a").is_none());
        assert!(canonical_snap.native_realtime_view("model-b").is_none());

        let snap_b = RoutingSnapshot::of_model("model-b", Arc::clone(&members));
        assert!(!snap_b.realtime_summary().has_native_realtime);
        assert!(snap_b.native_realtime.is_none());
        assert!(snap_b.native_realtime_workers().is_empty());
        assert!(!snap_b.has_native_realtime_matching(op, REALTIME_PROTOCOL_VERSION));

        // Exact card id and earlier alias shadow a later card's alias.
        let shadowed: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://shadow:50051")
                .connection_mode(ConnectionMode::Grpc)
                .models(WorkerModels::Multi(vec![
                    ModelCard::new("model-b"),
                    ModelCard::new("model-a").with_alias("model-b"),
                ]))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encoded.clone())
                .build(),
        );
        assert!(shadowed.supports_native_realtime_model("model-a"));
        assert!(!shadowed.supports_native_realtime_model("model-b"));

        let alias_shadowed: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://alias-shadow:50051")
                .connection_mode(ConnectionMode::Grpc)
                .models(WorkerModels::Multi(vec![
                    ModelCard::new("model-x").with_alias("shared-alias"),
                    ModelCard::new("model-a").with_alias("shared-alias"),
                ]))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, encoded)
                .build(),
        );
        assert!(alias_shadowed.supports_native_realtime_model("model-a"));
        assert!(!alias_shadowed.supports_native_realtime_model("shared-alias"));

        let fleet = RoutingSnapshot::of_fleet(members);
        assert!(fleet.realtime_summary().has_native_realtime);
        assert_eq!(fleet.native_realtime_workers().len(), 1);
        assert_eq!(
            fleet
                .native_realtime_models_for_listener("grpc://multi-card:50051")
                .iter()
                .map(Arc::as_ref)
                .collect::<Vec<_>>(),
            vec!["model-a"]
        );

        let wildcard_caps = make_caps("model-w", REALTIME_PROTOCOL_VERSION, 2, vec![0, 1]);
        let w0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://wild-dp:50051")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(0, 2)
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, wildcard_caps.clone())
                .build(),
        );
        let w1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://wild-dp:50051")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(1, 2)
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, wildcard_caps)
                .build(),
        );
        w0.set_status(WorkerStatus::Ready);
        w1.set_status(WorkerStatus::NotReady);
        let w1_ref = Arc::clone(&w1);
        let wild_members: Workers = Arc::from([w0, w1]);
        let wild_fleet = RoutingSnapshot::of_fleet(Arc::clone(&wild_members));
        assert_eq!(
            wild_fleet
                .native_realtime_models_for_listener("grpc://wild-dp:50051")
                .iter()
                .map(Arc::as_ref)
                .collect::<Vec<_>>(),
            vec!["model-w", UNKNOWN_MODEL_ID]
        );
        let wild_model = RoutingSnapshot::of_model(UNKNOWN_MODEL_ID, wild_members);
        assert!(wild_model.native_realtime_member_index().is_some());
        let lsum = wild_model
            .native_realtime_listener_summary("grpc://wild-dp:50051")
            .expect("listener summary");
        assert_eq!(lsum.len(), 2);
        assert!(!lsum.all_available());
        assert_eq!(
            lsum.try_snapshot()
                .expect("listener snapshot")
                .healthy_and_available(),
            Some((1, 1))
        );
        w1_ref.set_status(WorkerStatus::Ready);
        assert!(lsum.all_available());

        assert!(fleet.native_realtime_view("model-a").is_none());
        assert!(fleet.native_realtime_view(UNKNOWN_MODEL_ID).is_none());
        let snap_a =
            RoutingSnapshot::of_model("model-a", Arc::from([Arc::clone(&wild_fleet.members()[0])]));
        assert!(snap_a.native_realtime_view("model-b").is_none());
        let fleet_wild = wild_fleet
            .native_realtime_view(UNKNOWN_MODEL_ID)
            .expect("fleet wildcard view");
        assert!(fleet_wild.member_index().is_some());
        assert!(fleet_wild
            .listener_summary("grpc://wild-dp:50051")
            .is_some());
        assert!(wild_fleet.native_realtime_view("model-w").is_none());

        let high_caps = make_caps("model-hi", 80, 1, vec![0]);
        let w_hi: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://hi:50051")
                .connection_mode(ConnectionMode::Grpc)
                .models(WorkerModels::Single(Box::new(ModelCard::new("model-hi"))))
                .label(REALTIME_NATIVE_CAPABILITIES_LABEL, high_caps)
                .build(),
        );
        let snap_hi = RoutingSnapshot::of_model("model-hi", Arc::from([w_hi]));
        let view_hi = snap_hi
            .native_realtime_view("model-hi")
            .expect("indexed model-hi view");
        assert!(view_hi.matches(op, 64));
        assert!(view_hi.matches(op, 80));
        assert!(!view_hi.matches(op, 81));

        let named_with_unknown_alias: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://named-rt:8080")
                .connection_mode(ConnectionMode::Http)
                .models(WorkerModels::Single(Box::new(
                    ModelCard::new("model-a").with_alias(UNKNOWN_MODEL_ID),
                )))
                .label("realtime", "true")
                .build(),
        );
        let snap_alias = RoutingSnapshot::of_fleet(Arc::from([named_with_unknown_alias]));
        assert!(snap_alias.realtime_summary().has_http_realtime);
        assert!(!snap_alias.realtime_summary().has_wildcard_http_realtime);

        let wild_http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://wild-rt:8081")
                .connection_mode(ConnectionMode::Http)
                .models(WorkerModels::Wildcard)
                .label("realtime", "true")
                .build(),
        );
        let snap_wild = RoutingSnapshot::of_fleet(Arc::from([Arc::clone(&wild_http)]));
        assert!(snap_wild.realtime_summary().has_wildcard_http_realtime);
        wild_http.set_models(vec![ModelCard::new("model-a")]);
        let snap_refreshed = RoutingSnapshot::of_fleet(Arc::from([wild_http]));
        assert!(snap_refreshed.realtime_summary().has_http_realtime);
        assert!(!snap_refreshed.realtime_summary().has_wildcard_http_realtime);
    }
}
