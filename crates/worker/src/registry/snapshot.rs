#[cfg(any(test, feature = "test-util"))]
use std::sync::atomic::AtomicUsize;
use std::{
    fmt, ptr,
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
    pd::{
        encode::{encode_handoff, EncodeHandoff},
        pairing::{PdPairing, PdPairingMode},
        prepared_input,
    },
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

fn build_http_pd_sole_decode_models(
    prefills: &[Arc<dyn Worker>],
    decodes: &[Arc<dyn Worker>],
    paired: [bool; PdPairingMode::COUNT],
) -> [Option<Arc<str>>; PdPairingMode::COUNT] {
    let mut sole_models: [Option<Arc<str>>; PdPairingMode::COUNT] = Default::default();
    if !paired.iter().any(|&ok| ok) {
        return sole_models;
    }
    let p_descs: FxHashSet<&PdPairing> = prefills.iter().map(|w| w.pd_pairing()).collect();
    let mut d_descs: Vec<&PdPairing> = Vec::new();
    let mut d_idx: FxHashMap<&PdPairing, usize> = FxHashMap::default();
    let d_groups: Vec<usize> = decodes
        .iter()
        .map(|w| {
            let desc = w.pd_pairing();
            *d_idx.entry(desc).or_insert_with(|| {
                let i = d_descs.len();
                d_descs.push(desc);
                i
            })
        })
        .collect();
    for mode in [
        PdPairingMode::Off,
        PdPairingMode::Lenient,
        PdPairingMode::Strict,
    ] {
        if !paired[mode.index()] {
            continue;
        }
        let compat: Vec<bool> = d_descs
            .iter()
            .map(|&d| p_descs.iter().any(|&p| p.mismatch(d, mode).is_none()))
            .collect();
        let mut sole: Option<Arc<str>> = None;
        let mut ambiguous = false;
        for (decode, &group) in decodes.iter().zip(&d_groups) {
            if !compat[group] {
                continue;
            }
            let mut check = |id: &str| {
                if id.is_empty() || id == UNKNOWN_MODEL_ID {
                    ambiguous = true;
                    return true;
                }
                if sole.as_deref() != Some(id) {
                    if sole.is_some() {
                        ambiguous = true;
                        return true;
                    }
                    sole = Some(Arc::from(id));
                }
                false
            };
            if any_model_shown(decode.as_ref(), &mut check) {
                break;
            }
        }
        if !ambiguous {
            sole_models[mode.index()] = sole;
        }
    }
    sole_models
}

fn build_decode_places_by_model(decodes: &[Arc<dyn Worker>]) -> FxHashMap<Arc<str>, Arc<[u32]>> {
    let mut by_model: FxHashMap<&str, Vec<u32>> = FxHashMap::default();
    for (idx, decode) in decodes.iter().enumerate() {
        let model = decode.model_id();
        if model.is_empty() || model == UNKNOWN_MODEL_ID {
            continue;
        }
        if let Ok(pos) = u32::try_from(idx) {
            by_model.entry(model).or_default().push(pos);
        }
    }
    by_model
        .into_iter()
        .map(|(model, places)| (Arc::from(model), Arc::from(places)))
        .collect()
}

fn build_pd_paired(
    prefills: &[Arc<dyn Worker>],
    decodes: &[Arc<dyn Worker>],
    runtime_specific: bool,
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
        paired[mode.index()] = p_descs.iter().any(|&p| {
            d_descs.iter().any(|&d| {
                (!runtime_specific || !p.runtime_differs(d)) && p.mismatch(d, mode).is_none()
            })
        });
    }
    paired
}

#[derive(Debug)]
enum PreparedDecodeServed {
    NoEncoders,
    NoneInPool,
    All,
    Per {
        served: Box<[bool]>,
        places: Box<[u32]>,
    },
}

fn is_prepared(worker: &dyn Worker) -> bool {
    encode_handoff(worker.metadata().spec.runtime_type) == Some(EncodeHandoff::PreparedInput)
}

fn prepared_key<'a>(
    w: &'a dyn Worker,
    role: &str,
) -> Option<(RuntimeType, (&'a str, &'a str, &'a str))> {
    is_prepared(w)
        .then(|| w.prepared_input()?.decode_serve_key(role))
        .flatten()
        .map(|k| (w.metadata().spec.runtime_type, k))
}

fn build_prepared_decode_served(
    encoders: &[Arc<dyn Worker>],
    decodes: &[Arc<dyn Worker>],
) -> PreparedDecodeServed {
    if !decodes.iter().any(|d| is_prepared(d.as_ref())) {
        return PreparedDecodeServed::All;
    }
    let contracts: FxHashSet<_> = encoders
        .iter()
        .filter_map(|e| prepared_key(e.as_ref(), "encoder"))
        .collect();
    if contracts.is_empty() && decodes.iter().all(|d| is_prepared(d.as_ref())) {
        return PreparedDecodeServed::NoEncoders;
    }
    let is_served = |d: &Arc<dyn Worker>| {
        !is_prepared(d.as_ref())
            || (!contracts.is_empty()
                && prepared_key(d.as_ref(), "decode").is_some_and(|k| contracts.contains(&k)))
    };
    let mut partial: Option<(Vec<bool>, Vec<u32>)> = None;
    for (at, decode) in decodes.iter().enumerate() {
        let ok = is_served(decode);
        if !ok && partial.is_none() {
            let mut flags = Vec::with_capacity(decodes.len());
            flags.resize(at, true);
            let kept: Vec<u32> = (0..at).filter_map(|i| u32::try_from(i).ok()).collect();
            partial = Some((flags, kept));
        }
        if let Some((flags, kept)) = &mut partial {
            flags.push(ok);
            if ok {
                if let Ok(place) = u32::try_from(at) {
                    kept.push(place);
                }
            }
        }
    }
    match partial {
        None => PreparedDecodeServed::All,
        Some((_, kept)) if kept.is_empty() => {
            if contracts.is_empty() {
                PreparedDecodeServed::NoEncoders
            } else {
                PreparedDecodeServed::NoneInPool
            }
        }
        Some((flags, kept)) => PreparedDecodeServed::Per {
            served: flags.into_boxed_slice(),
            places: kept.into_boxed_slice(),
        },
    }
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
    #[cfg(any(test, feature = "test-util"))]
    address_probes: AtomicUsize,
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
            #[cfg(any(test, feature = "test-util"))]
            address_probes: AtomicUsize::new(0),
        })
    }

    /// Creates a pool index whose URL-fingerprint and pointer maps populate lazily on first use.
    #[must_use]
    pub fn lazy(workers: &Workers) -> Arc<Self> {
        Arc::new(Self {
            workers: Arc::clone(workers),
            by_url_fingerprint: OnceLock::new(),
            by_address: OnceLock::new(),
            #[cfg(any(test, feature = "test-util"))]
            address_probes: AtomicUsize::new(0),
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
        self.position_of_ref(workers, worker.as_ref())
    }

    #[inline]
    fn position_of_ref(&self, workers: &[Arc<dyn Worker>], worker: &dyn Worker) -> Option<usize> {
        #[cfg(any(test, feature = "test-util"))]
        self.address_probes.fetch_add(1, Ordering::Relaxed);
        let addr = ptr::from_ref(worker).cast::<()>().addr();
        let &place = self.by_address().get(&addr)?;
        ptr::addr_eq(Arc::as_ptr(workers.get(place)?), ptr::from_ref(worker)).then_some(place)
    }

    /// Reads and resets the address-map membership probe count for this index.
    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn take_address_probes(&self) -> usize {
        self.address_probes.swap(0, Ordering::Relaxed)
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

/// A generation's workers sorted into routing pools, with their counts, built whole before any
/// request reads it.
pub struct RoutingSnapshot {
    members: Workers,
    pools: [Workers; RoutingPool::COUNT],
    pool_summaries: [Option<Arc<PoolRoutingSummary>>; RoutingPool::COUNT],
    pool_member_indexes: [Option<Arc<PoolMemberIndex>>; RoutingPool::COUNT],
    grpc_decode_windows: [Arc<GrpcDecodeWindows>; PdPairingMode::COUNT],
    http_pd_paired: [bool; PdPairingMode::COUNT],
    grpc_pd_paired: [bool; PdPairingMode::COUNT],
    prepared_decode_served: PreparedDecodeServed,
    on_wire: FxHashMap<(RoutingPool, Wire), WirePool>,
    ranks: [RanksByUrl; RoutingPool::COUNT],
    http_places: FxHashMap<Box<str>, u32>,
    empty: Workers,
    sglang_grpc: [usize; RoutingPool::COUNT],
    scoped: FxHashMap<InferencePoolKey, InferencePoolCounts>,
    several_models: bool,
    // Filled only by `of_fleet`; empty/`None` on per-model generations.
    http_pd_sole_decode_model: [Option<Arc<str>>; PdPairingMode::COUNT],
    http_pd_decode_places_by_model: FxHashMap<Arc<str>, Arc<[u32]>>,
    grpc_pd_decode_places_by_model: FxHashMap<Arc<str>, Arc<[u32]>>,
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
        let mut pools: [Vec<_>; RoutingPool::COUNT] = Default::default();
        let mut parts = FxHashMap::<(RoutingPool, Wire), Vec<_>>::default();
        let mut ranks: [FxHashMap<&str, Vec<_>>; RoutingPool::COUNT] = Default::default();
        let mut sglang_grpc = [0; RoutingPool::COUNT];
        let mut scoped = FxHashMap::<&str, InferencePoolCounts>::default();
        for worker in members.iter() {
            let spec = &worker.metadata().spec;
            let pool = RoutingPool::of(worker.as_ref(), spec.runtime_type);
            let wire = Self::wire_of(worker.as_ref());
            let adapter = wire == (RuntimeType::Sglang, ConnectionMode::Grpc);
            let external = spec.runtime_type == RuntimeType::External;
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
        let grpc_decode_windows = build_grpc_decode_windows(
            &pools[RoutingPool::GrpcPrefill.index()],
            &pools[RoutingPool::GrpcDecode.index()],
        );
        let http_pd_paired = build_pd_paired(
            &pools[RoutingPool::HttpPrefill.index()],
            &pools[RoutingPool::HttpDecode.index()],
            false,
        );
        let grpc_pd_paired = build_pd_paired(
            &pools[RoutingPool::GrpcPrefill.index()],
            &pools[RoutingPool::GrpcDecode.index()],
            true,
        );
        let prepared_decode_served = build_prepared_decode_served(
            &pools[RoutingPool::GrpcEncode.index()],
            &pools[RoutingPool::GrpcDecode.index()],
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
            grpc_pd_paired,
            prepared_decode_served,
            on_wire,
            ranks,
            http_places,
            empty,
            sglang_grpc,
            scoped,
            several_models,
            http_pd_sole_decode_model: Default::default(),
            http_pd_decode_places_by_model: FxHashMap::default(),
            grpc_pd_decode_places_by_model: FxHashMap::default(),
            provider_index: None,
        }
    }

    fn of_fleet(m: &Workers, _: impl FnOnce() -> Vec<super::PublishedModelAlias>) -> Option<Self> {
        Some(Self::of_fleet(Arc::clone(m)))
    }

    fn members(&self) -> &Workers {
        &self.members
    }
}

impl RoutingSnapshot {
    /// Fleet snapshot with the model/provider eligibility index populated.
    pub fn of_fleet(members: Workers) -> Self {
        let mut snap = Self::of(members);
        snap.http_pd_sole_decode_model = build_http_pd_sole_decode_models(
            &snap.pools[RoutingPool::HttpPrefill.index()],
            &snap.pools[RoutingPool::HttpDecode.index()],
            snap.http_pd_paired,
        );
        snap.http_pd_decode_places_by_model =
            build_decode_places_by_model(&snap.pools[RoutingPool::HttpDecode.index()]);
        snap.grpc_pd_decode_places_by_model =
            build_decode_places_by_model(&snap.pools[RoutingPool::GrpcDecode.index()]);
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

    /// Sorted `GrpcDecode` positions admitted under prepared-input encode serving for this
    /// generation; `None` means every worker in `GrpcDecode` is admitted.
    pub fn prepared_decode_places(&self) -> Option<&[u32]> {
        match &self.prepared_decode_served {
            PreparedDecodeServed::All => None,
            PreparedDecodeServed::NoEncoders | PreparedDecodeServed::NoneInPool => Some(&[]),
            PreparedDecodeServed::Per { places, .. } => Some(places),
        }
    }

    /// Position-indexed `GrpcDecode` flags for prepared-input encode serving; `None` means every
    /// worker in `GrpcDecode` is admitted, and `Some(&[])` means none.
    pub fn prepared_decode_served_flags(&self) -> Option<&[bool]> {
        match &self.prepared_decode_served {
            PreparedDecodeServed::All => None,
            PreparedDecodeServed::NoEncoders | PreparedDecodeServed::NoneInPool => Some(&[]),
            PreparedDecodeServed::Per { served, .. } => Some(served),
        }
    }

    /// Whether an encoder of this generation prepares input for `worker`; `true` for any worker
    /// that is not a prepared-input decode. O(1) for this generation's decodes; any other worker
    /// is checked against every encoder.
    pub fn prepared_decode_is_served(&self, worker: &dyn Worker) -> bool {
        if *worker.worker_type() != WorkerType::Decode || !is_prepared(worker) {
            return true;
        }
        let pool = RoutingPool::GrpcDecode.index();
        let place = || {
            self.pool_member_indexes[pool]
                .as_deref()?
                .position_of_ref(&self.pools[pool], worker)
        };
        let kept = match &self.prepared_decode_served {
            PreparedDecodeServed::NoEncoders => return false,
            PreparedDecodeServed::NoneInPool => place().map(|_| false),
            PreparedDecodeServed::All => place().map(|_| true),
            PreparedDecodeServed::Per { served, .. } => {
                place().and_then(|at| served.get(at).copied())
            }
        };
        kept.unwrap_or_else(|| {
            self.pools[RoutingPool::GrpcEncode.index()]
                .iter()
                .any(|e| prepared_input::compatible(e.as_ref(), worker))
        })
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

    /// Sole named model served by paired HTTP decodes under `mode` (fleet generations only).
    pub fn http_pd_sole_decode_model(&self, mode: PdPairingMode) -> Option<&Arc<str>> {
        self.http_pd_sole_decode_model[mode.index()].as_ref()
    }

    /// Whether any gRPC prefill and gRPC decode worker can pair under `mode`.
    pub fn has_grpc_pd_pairs(&self, mode: PdPairingMode) -> bool {
        self.grpc_pd_paired[mode.index()]
    }

    /// Positions in `RoutingPool::HttpDecode` with primary `model_id()` (fleet generations only;
    /// primary-only so model-less retries stay on the same billed decode model).
    pub fn http_pd_decode_places(&self, model_id: &str) -> Option<&Arc<[u32]>> {
        self.http_pd_decode_places_by_model.get(model_id)
    }

    /// Positions in `RoutingPool::GrpcDecode` with primary `model_id()` (fleet generations only;
    /// primary-only so model-less retries stay on the same billed decode model).
    pub fn grpc_pd_decode_places(&self, model_id: &str) -> Option<&Arc<[u32]>> {
        self.grpc_pd_decode_places_by_model.get(model_id)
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
    fn http_pd_sole_decode_model_matches_pairing_modes() {
        let mk = |url: &str, wt: WorkerType, models: &[&str], proto: &str| -> Arc<dyn Worker> {
            let mut b = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Sglang)
                .label("pairing_protocol", proto);
            if models.len() == 1 {
                b = b.model(ModelCard::new(models[0]));
            } else {
                b = b.models(
                    models
                        .iter()
                        .map(|m| ModelCard::new(*m))
                        .collect::<Vec<_>>(),
                );
            }
            Arc::new(b.build())
        };
        let pa = mk("http://pa:8000", WorkerType::Prefill, &["model-a"], "x");
        let da = mk("http://da:8000", WorkerType::Decode, &["model-a"], "x");
        let du_incompat = mk(
            "http://du1:8000",
            WorkerType::Decode,
            &[UNKNOWN_MODEL_ID],
            "y",
        );
        let du_compat = mk(
            "http://du2:8000",
            WorkerType::Decode,
            &[UNKNOWN_MODEL_ID],
            "x",
        );
        let db_compat = mk("http://db:8000", WorkerType::Decode, &["model-b"], "x");
        let d_multi = mk(
            "http://dm:8000",
            WorkerType::Decode,
            &["model-a", "model-b"],
            "x",
        );

        let only_decode = RoutingSnapshot::of_fleet(Arc::from([Arc::clone(&da)]));
        assert_eq!(
            only_decode.http_pd_sole_decode_model(PdPairingMode::Strict),
            None
        );

        let per_model = RoutingSnapshot::of(Arc::from([Arc::clone(&pa), Arc::clone(&da)]));
        assert_eq!(
            per_model.http_pd_sole_decode_model(PdPairingMode::Strict),
            None
        );

        let incompat_untagged = RoutingSnapshot::of_fleet(Arc::from([
            Arc::clone(&pa),
            Arc::clone(&da),
            Arc::clone(&du_incompat),
        ]));
        assert_eq!(
            incompat_untagged
                .http_pd_sole_decode_model(PdPairingMode::Off)
                .map(Arc::as_ref),
            None
        );
        assert_eq!(
            incompat_untagged
                .http_pd_sole_decode_model(PdPairingMode::Lenient)
                .map(Arc::as_ref),
            Some("model-a")
        );
        assert_eq!(
            incompat_untagged
                .http_pd_sole_decode_model(PdPairingMode::Strict)
                .map(Arc::as_ref),
            Some("model-a")
        );

        let compat_untagged =
            RoutingSnapshot::of_fleet(Arc::from([Arc::clone(&pa), Arc::clone(&da), du_compat]));
        assert_eq!(
            compat_untagged.http_pd_sole_decode_model(PdPairingMode::Strict),
            None
        );

        let two_named =
            RoutingSnapshot::of_fleet(Arc::from([Arc::clone(&pa), Arc::clone(&da), db_compat]));
        assert_eq!(
            two_named.http_pd_sole_decode_model(PdPairingMode::Strict),
            None
        );

        let shared_decode = RoutingSnapshot::of_fleet(Arc::from([pa, d_multi]));
        assert_eq!(
            shared_decode.http_pd_sole_decode_model(PdPairingMode::Strict),
            None
        );
    }

    #[test]
    fn pd_decode_places_and_snapshot_updates_track_http_and_grpc_models() {
        use crate::registry::WorkerRegistry;

        let mk = |url: &str,
                  wt: WorkerType,
                  conn: ConnectionMode,
                  model: &str,
                  proto: &str|
         -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(wt)
                    .connection_mode(conn)
                    .runtime_type(RuntimeType::Sglang)
                    .model(ModelCard::new(model))
                    .label("pairing_protocol", proto)
                    .build(),
            )
        };
        let members: Arc<[Arc<dyn Worker>]> = Arc::from([
            mk(
                "http://da1:8000",
                WorkerType::Decode,
                ConnectionMode::Http,
                "model-a",
                "x",
            ),
            mk(
                "http://db1:8000",
                WorkerType::Decode,
                ConnectionMode::Http,
                "model-b",
                "x",
            ),
            mk(
                "http://da2:8000",
                WorkerType::Decode,
                ConnectionMode::Http,
                "model-a",
                "x",
            ),
            mk(
                "http://du:8000",
                WorkerType::Decode,
                ConnectionMode::Http,
                UNKNOWN_MODEL_ID,
                "x",
            ),
            mk(
                "grpc://gp:8000",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                "model-a",
                "x",
            ),
            mk(
                "grpc://gd1:8000",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                "model-a",
                "x",
            ),
            mk(
                "grpc://gd2:8000",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                "model-b",
                "y",
            ),
        ]);
        let per_model = RoutingSnapshot::of(Arc::clone(&members));
        assert_eq!(per_model.http_pd_decode_places("model-a"), None);
        assert_eq!(per_model.grpc_pd_decode_places("model-a"), None);
        assert!(per_model.has_grpc_pd_pairs(PdPairingMode::Strict));

        let snap = RoutingSnapshot::of_fleet(members);
        assert_eq!(
            snap.http_pd_decode_places("model-a").map(Arc::as_ref),
            Some(&[0, 2][..])
        );
        assert_eq!(
            snap.http_pd_decode_places("model-b").map(Arc::as_ref),
            Some(&[1][..])
        );
        assert_eq!(snap.http_pd_decode_places(UNKNOWN_MODEL_ID), None);
        assert_eq!(snap.http_pd_decode_places("missing"), None);
        assert_eq!(
            snap.grpc_pd_decode_places("model-a").map(Arc::as_ref),
            Some(&[0][..])
        );
        assert_eq!(
            snap.grpc_pd_decode_places("model-b").map(Arc::as_ref),
            Some(&[1][..])
        );
        assert!(snap.has_grpc_pd_pairs(PdPairingMode::Off));
        assert!(snap.has_grpc_pd_pairs(PdPairingMode::Strict));

        let no_grpc_pairs = RoutingSnapshot::of(Arc::from([
            mk(
                "grpc://gp-only:8000",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                "model-a",
                "x",
            ),
            mk(
                "grpc://gd-mismatch:8000",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                "model-a",
                "y",
            ),
        ]));
        assert!(no_grpc_pairs.has_grpc_pd_pairs(PdPairingMode::Off));
        assert!(!no_grpc_pairs.has_grpc_pd_pairs(PdPairingMode::Strict));

        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let hp = mk(
            "http://hp:8000",
            WorkerType::Prefill,
            ConnectionMode::Http,
            "model-a",
            "x",
        );
        let hd1 = mk(
            "http://hd1:8000",
            WorkerType::Decode,
            ConnectionMode::Http,
            "model-a",
            "x",
        );
        let hd2 = mk(
            "http://hd2:8000",
            WorkerType::Decode,
            ConnectionMode::Http,
            "model-b",
            "x",
        );
        registry.register(hp).unwrap();
        registry.register(hd1).unwrap();
        let snap1 = registry.global_generation();
        assert_eq!(
            snap1
                .http_pd_sole_decode_model(PdPairingMode::Strict)
                .map(Arc::as_ref),
            Some("model-a")
        );
        assert_eq!(
            snap1.http_pd_decode_places("model-a").map(Arc::as_ref),
            Some(&[0][..])
        );

        let id2 = registry.register(hd2).unwrap();
        let snap2 = registry.global_generation();
        assert_eq!(snap2.http_pd_sole_decode_model(PdPairingMode::Strict), None);
        let b_places = snap2
            .http_pd_decode_places("model-b")
            .expect("model-b places");
        assert_eq!(b_places.len(), 1);
        assert_eq!(
            snap2.pool(RoutingPool::HttpDecode)[b_places[0] as usize].url(),
            "http://hd2:8000"
        );

        registry.remove(&id2).unwrap();
        let snap3 = registry.global_generation();
        assert_eq!(
            snap3
                .http_pd_sole_decode_model(PdPairingMode::Strict)
                .map(Arc::as_ref),
            Some("model-a")
        );
        assert_eq!(snap3.http_pd_decode_places("model-b"), None);
    }

    #[test]
    fn has_grpc_pd_pairs_allows_unspecified_runtime_under_off_and_lenient() {
        let mk = |url: &str, wt: WorkerType, rt: RuntimeType| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(wt)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(rt)
                    .model(ModelCard::new("model-a"))
                    .build(),
            )
        };

        let unspec_prefill_vllm_decode = RoutingSnapshot::of(Arc::from([
            mk(
                "grpc://gp-u:8000",
                WorkerType::Prefill,
                RuntimeType::Unspecified,
            ),
            mk("grpc://gd-v:8000", WorkerType::Decode, RuntimeType::Vllm),
        ]));
        assert!(unspec_prefill_vllm_decode.has_grpc_pd_pairs(PdPairingMode::Off));
        assert!(unspec_prefill_vllm_decode.has_grpc_pd_pairs(PdPairingMode::Lenient));
        assert!(!unspec_prefill_vllm_decode.has_grpc_pd_pairs(PdPairingMode::Strict));

        let vllm_prefill_unspec_decode = RoutingSnapshot::of(Arc::from([
            mk("grpc://gp-v:8000", WorkerType::Prefill, RuntimeType::Vllm),
            mk(
                "grpc://gd-u:8000",
                WorkerType::Decode,
                RuntimeType::Unspecified,
            ),
        ]));
        assert!(vllm_prefill_unspec_decode.has_grpc_pd_pairs(PdPairingMode::Off));
        assert!(vllm_prefill_unspec_decode.has_grpc_pd_pairs(PdPairingMode::Lenient));
        assert!(!vllm_prefill_unspec_decode.has_grpc_pd_pairs(PdPairingMode::Strict));

        let cross_runtime = RoutingSnapshot::of(Arc::from([
            mk("grpc://gp-s:8000", WorkerType::Prefill, RuntimeType::Sglang),
            mk("grpc://gd-v:8000", WorkerType::Decode, RuntimeType::Vllm),
        ]));
        assert!(!cross_runtime.has_grpc_pd_pairs(PdPairingMode::Off));
        assert!(!cross_runtime.has_grpc_pd_pairs(PdPairingMode::Lenient));
        assert!(!cross_runtime.has_grpc_pd_pairs(PdPairingMode::Strict));

        let multi_card_decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://dm:8000")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Sglang)
                .models(vec![ModelCard::new("model-a"), ModelCard::new("model-b")])
                .build(),
        );
        let primary_only = RoutingSnapshot::of_fleet(Arc::from([multi_card_decode]));
        assert_eq!(
            primary_only
                .http_pd_decode_places("model-a")
                .map(Arc::as_ref),
            Some(&[0][..])
        );
        assert_eq!(primary_only.http_pd_decode_places("model-b"), None);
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
    fn prepared_decode_is_served_is_o1_and_tracks_compatibility_across_generations() {
        use std::{
            any::Any,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use crate::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{RoutingState, WorkerMetadata},
                error::WorkerResult,
            },
            pd::prepared_input::{CAPABILITY_LABEL, LAYOUT, VERSION},
            runtime::{StallReason, WorkerRuntime},
            test_support::no_health_check,
            worker::WorkerStatus,
        };

        #[derive(Debug)]
        struct CountingPrepared {
            inner: Arc<dyn Worker>,
            reads: Arc<AtomicUsize>,
        }

        #[async_trait::async_trait]
        impl Worker for CountingPrepared {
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
            fn is_overloaded(&self) -> bool {
                self.inner.is_overloaded()
            }
            fn set_overloaded(&self, overloaded: bool) -> bool {
                self.inner.set_overloaded(overloaded)
            }
            fn stall_reason(&self) -> Option<StallReason> {
                self.inner.stall_reason()
            }
            fn set_stall(&self, reason: Option<StallReason>) -> bool {
                self.inner.set_stall(reason)
            }
            fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
                self.inner.runtime_state()
            }
            fn routing_state(&self) -> RoutingState {
                self.inner.routing_state()
            }
            fn published_available(&self) -> bool {
                self.inner.published_available()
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
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.inner.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.inner.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.inner.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
            fn prepared_input(&self) -> Option<&prepared_input::PreparedInputCapability> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.prepared_input()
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

        let cap_json = |role: &str,
                        rev: &str,
                        proc_c: &str,
                        dtype: &str,
                        emb_backend: &str,
                        layout: &str,
                        version: u32,
                        tp: u32,
                        topo: &str| {
            serde_json::json!({
                "version": version,
                "role": role,
                "model_revision": rev,
                "processor_contract": proc_c,
                "layout_contract": layout,
                "embedding_dtype": dtype,
                "kv_backend": "mooncake",
                "embedding_backend": emb_backend,
                "topology_contract": topo,
                "tp_size": tp,
                "ready": true,
            })
            .to_string()
        };
        let make = |url: &str,
                    wt: WorkerType,
                    rt: RuntimeType,
                    cap: Option<String>,
                    reads: Option<Arc<AtomicUsize>>|
         -> Arc<dyn Worker> {
            let mut b = BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .worker_type(wt)
                .runtime_type(rt)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check());
            if let Some(cap) = cap {
                b = b.label(CAPABILITY_LABEL, cap);
            }
            let inner: Arc<dyn Worker> = Arc::new(b.build());
            match reads {
                Some(reads) => Arc::new(CountingPrepared { inner, reads }),
                None => inner,
            }
        };

        let enc_reads = Arc::new(AtomicUsize::new(0));
        let dec_reads = Arc::new(AtomicUsize::new(0));
        let ok_dec = make(
            "grpc://d-ok:8000",
            WorkerType::Decode,
            RuntimeType::Sglang,
            Some(cap_json(
                "decode",
                "rev-a",
                "proc-a",
                "bf16",
                "other-emb",
                LAYOUT,
                VERSION,
                1,
                "single-host-tp1",
            )),
            Some(Arc::clone(&dec_reads)),
        );
        let bad_rev = make(
            "grpc://d-rev:8000",
            WorkerType::Decode,
            RuntimeType::Sglang,
            Some(cap_json(
                "decode",
                "rev-b",
                "proc-a",
                "bf16",
                "mooncake",
                LAYOUT,
                VERSION,
                1,
                "single-host-tp1",
            )),
            Some(Arc::clone(&dec_reads)),
        );
        let bad_dtype = make(
            "grpc://d-dtype:8000",
            WorkerType::Decode,
            RuntimeType::Sglang,
            Some(cap_json(
                "decode",
                "rev-a",
                "proc-a",
                "fp16",
                "mooncake",
                LAYOUT,
                VERSION,
                1,
                "single-host-tp1",
            )),
            Some(Arc::clone(&dec_reads)),
        );
        let bad_topo = make(
            "grpc://d-topo:8000",
            WorkerType::Decode,
            RuntimeType::Sglang,
            Some(cap_json(
                "decode",
                "rev-a",
                "proc-a",
                "bf16",
                "mooncake",
                LAYOUT,
                VERSION,
                3,
                "single-host-tp3",
            )),
            Some(Arc::clone(&dec_reads)),
        );
        let missing_cap = make(
            "grpc://d-none:8000",
            WorkerType::Decode,
            RuntimeType::Sglang,
            None,
            Some(Arc::clone(&dec_reads)),
        );
        let vllm_dec = make(
            "grpc://d-vllm:8000",
            WorkerType::Decode,
            RuntimeType::Vllm,
            None,
            None,
        );
        let prefill = make(
            "grpc://p-ok:8000",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            None,
            None,
        );

        // Empty encode pool: all SGLang decodes unserved, non-SGLang/non-decode allowed, 0 reads.
        let empty_enc = RoutingSnapshot::of(Arc::from([
            Arc::clone(&ok_dec),
            Arc::clone(&vllm_dec),
            Arc::clone(&prefill),
        ]));
        dec_reads.store(0, Ordering::Relaxed);
        assert_eq!(empty_enc.prepared_decode_places(), Some(&[1][..]));
        assert!(!empty_enc.prepared_decode_is_served(ok_dec.as_ref()));
        assert!(empty_enc.prepared_decode_is_served(vllm_dec.as_ref()));
        assert!(empty_enc.prepared_decode_is_served(prefill.as_ref()));
        assert_eq!(dec_reads.load(Ordering::Relaxed), 0);
        assert_eq!(
            RoutingSnapshot::of(Arc::from([Arc::clone(&vllm_dec)])).prepared_decode_places(),
            None
        );

        // Mixed decode pool with vLLM first and 8 encoders: table answers with 0 reads.
        let mut members: Vec<Arc<dyn Worker>> = vec![
            Arc::clone(&vllm_dec),
            Arc::clone(&ok_dec),
            Arc::clone(&bad_rev),
            Arc::clone(&bad_dtype),
            Arc::clone(&bad_topo),
            Arc::clone(&missing_cap),
            Arc::clone(&prefill),
        ];
        for i in 0..7 {
            members.push(make(
                &format!("grpc://e-incompat-{i}:8000"),
                WorkerType::Encode,
                RuntimeType::Sglang,
                Some(cap_json(
                    "encoder",
                    "rev-z",
                    "proc-a",
                    "bf16",
                    "mooncake",
                    LAYOUT,
                    VERSION,
                    1,
                    "single-host-tp1",
                )),
                Some(Arc::clone(&enc_reads)),
            ));
        }
        let matching_enc = make(
            "grpc://e-ok:8000",
            WorkerType::Encode,
            RuntimeType::Sglang,
            Some(cap_json(
                "encoder",
                "rev-a",
                "proc-a",
                "bf16",
                "mooncake",
                LAYOUT,
                VERSION,
                1,
                "single-host-tp1",
            )),
            Some(Arc::clone(&enc_reads)),
        );
        members.push(Arc::clone(&matching_enc));
        let mixed = RoutingSnapshot::of(Arc::from(members));
        enc_reads.store(0, Ordering::Relaxed);
        dec_reads.store(0, Ordering::Relaxed);
        assert_eq!(mixed.prepared_decode_places(), Some(&[0, 1][..]));
        assert_eq!(
            mixed.prepared_decode_served_flags(),
            Some(&[true, true, false, false, false, false][..])
        );
        let decode_index = mixed
            .pool_member_index(RoutingPool::GrpcDecode)
            .expect("decode index");
        let _ = decode_index.take_address_probes();

        for _ in 0..4 {
            assert!(mixed.prepared_decode_is_served(ok_dec.as_ref()));
            assert!(!mixed.prepared_decode_is_served(bad_rev.as_ref()));
            assert!(!mixed.prepared_decode_is_served(bad_dtype.as_ref()));
            assert!(!mixed.prepared_decode_is_served(bad_topo.as_ref()));
            assert!(!mixed.prepared_decode_is_served(missing_cap.as_ref()));
            assert!(mixed.prepared_decode_is_served(vllm_dec.as_ref()));
            assert!(mixed.prepared_decode_is_served(prefill.as_ref()));
        }
        assert_eq!(decode_index.take_address_probes(), 20);
        assert_eq!(decode_index.take_address_probes(), 0);
        assert_eq!(enc_reads.load(Ordering::Relaxed), 0);
        assert_eq!(dec_reads.load(Ordering::Relaxed), 0);

        // All-served fast path (`PreparedDecodeServed::All`): 0 encoder and 0 decode reads, and
        // foreign decode workers still check compatibility accurately.
        let all_served =
            RoutingSnapshot::of(Arc::from([Arc::clone(&ok_dec), Arc::clone(&matching_enc)]));
        enc_reads.store(0, Ordering::Relaxed);
        dec_reads.store(0, Ordering::Relaxed);
        assert_eq!(all_served.prepared_decode_places(), None);
        assert_eq!(all_served.prepared_decode_served_flags(), None);
        assert!(all_served.prepared_decode_is_served(ok_dec.as_ref()));
        assert_eq!(enc_reads.load(Ordering::Relaxed), 0);
        assert_eq!(dec_reads.load(Ordering::Relaxed), 0);
        assert!(!all_served.prepared_decode_is_served(bad_rev.as_ref()));

        // Generation transitions through WorkerRegistry when encoders join and leave.
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        registry.register(Arc::clone(&ok_dec)).expect("decode");
        let gen1 = registry.model_generation("m").expect("gen 1");
        assert_eq!(gen1.prepared_decode_places(), Some(&[][..]));
        assert_eq!(gen1.prepared_decode_served_flags(), Some(&[][..]));
        assert!(!gen1.prepared_decode_is_served(ok_dec.as_ref()));
        let wrong_enc = make(
            "grpc://e-wrong:8000",
            WorkerType::Encode,
            RuntimeType::Sglang,
            Some(cap_json(
                "encoder",
                "rev-other",
                "proc-a",
                "bf16",
                "mooncake",
                LAYOUT,
                VERSION,
                1,
                "single-host-tp1",
            )),
            None,
        );
        registry.register(wrong_enc).expect("wrong encoder");
        let gen2 = registry.model_generation("m").expect("gen 2");
        assert_eq!(gen2.prepared_decode_places(), Some(&[][..]));
        assert_eq!(gen2.prepared_decode_served_flags(), Some(&[][..]));
        assert!(!gen2.prepared_decode_is_served(ok_dec.as_ref()));
        let foreign_other = make(
            "grpc://d-foreign-other:8000",
            WorkerType::Decode,
            RuntimeType::Sglang,
            Some(cap_json(
                "decode",
                "rev-other",
                "proc-a",
                "bf16",
                "mooncake",
                LAYOUT,
                VERSION,
                1,
                "single-host-tp1",
            )),
            None,
        );
        assert!(gen2.prepared_decode_is_served(foreign_other.as_ref()));
        let enc_id = registry
            .register(Arc::clone(&matching_enc))
            .expect("matching encoder");
        let gen3 = registry.model_generation("m").expect("gen 3");
        assert_eq!(gen3.prepared_decode_places(), None);
        assert_eq!(gen3.prepared_decode_served_flags(), None);
        assert!(gen3.prepared_decode_is_served(ok_dec.as_ref()));
        registry.remove(&enc_id);
        let gen4 = registry.model_generation("m").expect("gen 4");
        assert_eq!(gen4.prepared_decode_places(), Some(&[][..]));
        assert_eq!(gen4.prepared_decode_served_flags(), Some(&[][..]));
        assert!(!gen4.prepared_decode_is_served(ok_dec.as_ref()));
    }

    #[test]
    fn prepared_decode_table_matches_compatible_for_every_contract_clause() {
        use crate::{
            pd::prepared_input::{CAPABILITY_LABEL, LAYOUT, VERSION},
            test_support::no_health_check,
        };

        let base_cap = |role: &str| {
            serde_json::json!({
                "version": VERSION,
                "role": role,
                "model_revision": "rev-a",
                "processor_contract": "proc-a",
                "layout_contract": LAYOUT,
                "embedding_dtype": "bf16",
                "kv_backend": "mooncake",
                "embedding_backend": "mooncake",
                "topology_contract": "single-host-tp1",
                "tp_size": 1,
                "ready": true,
            })
        };
        let build = |url: &str,
                     wt: WorkerType,
                     rt: RuntimeType,
                     cap: Option<&serde_json::Value>|
         -> Arc<dyn Worker> {
            let mut b = BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .worker_type(wt)
                .runtime_type(rt)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check());
            if let Some(cap) = cap {
                b = b.label(CAPABILITY_LABEL, cap.to_string());
            }
            Arc::new(b.build())
        };

        type Mutate = fn(&mut serde_json::Value);
        let mutations: [(&str, Mutate, bool); 9] = [
            (
                "different valid topology tp2",
                |c| {
                    c["tp_size"] = 2.into();
                    c["topology_contract"] = "single-host-tp2".into();
                },
                true,
            ),
            ("wrong role", |c| c["role"] = "prefill".into(), false),
            ("wrong version", |c| c["version"] = 2.into(), false),
            (
                "wrong layout",
                |c| c["layout_contract"] = "other-layout".into(),
                false,
            ),
            (
                "invalid topology",
                |c| {
                    c["tp_size"] = 3.into();
                    c["topology_contract"] = "single-host-tp3".into();
                },
                false,
            ),
            (
                "mismatched processor",
                |c| c["processor_contract"] = "proc-b".into(),
                false,
            ),
            (
                "mismatched dtype",
                |c| c["embedding_dtype"] = "fp16".into(),
                false,
            ),
            (
                "mismatched revision",
                |c| c["model_revision"] = "rev-b".into(),
                false,
            ),
            (
                "different embedding backend",
                |c| c["embedding_backend"] = "other-backend".into(),
                true,
            ),
        ];

        for (label, mutate, expected_ok) in mutations {
            for mutate_encoder in [true, false] {
                let mut e_cap = base_cap("encoder");
                let mut d_cap = base_cap("decode");
                if mutate_encoder {
                    mutate(&mut e_cap);
                } else {
                    mutate(&mut d_cap);
                }
                let enc = build(
                    "grpc://e:8000",
                    WorkerType::Encode,
                    RuntimeType::Sglang,
                    Some(&e_cap),
                );
                let dec = build(
                    "grpc://d:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    Some(&d_cap),
                );
                let foreign = build(
                    "grpc://d-foreign:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    Some(&d_cap),
                );
                let oracle = prepared_input::compatible(enc.as_ref(), dec.as_ref());
                assert_eq!(oracle, expected_ok, "{label} (encoder={mutate_encoder})");
                let snap = RoutingSnapshot::of(Arc::from([Arc::clone(&dec), Arc::clone(&enc)]));
                assert_eq!(
                    snap.prepared_decode_is_served(dec.as_ref()),
                    oracle,
                    "in-pool {label} (encoder={mutate_encoder})"
                );
                assert_eq!(
                    snap.prepared_decode_is_served(foreign.as_ref()),
                    oracle,
                    "foreign {label} (encoder={mutate_encoder})"
                );
                assert_eq!(
                    snap.prepared_decode_places(),
                    if oracle { None } else { Some(&[][..]) },
                    "places {label} (encoder={mutate_encoder})"
                );
            }
        }

        // Missing capability on either side and a vLLM encoder carrying the prepared label.
        let enc_ok_cap = base_cap("encoder");
        let dec_ok_cap = base_cap("decode");
        for (label, enc, dec, foreign) in [
            (
                "missing encoder capability",
                build(
                    "grpc://e:8000",
                    WorkerType::Encode,
                    RuntimeType::Sglang,
                    None,
                ),
                build(
                    "grpc://d:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    Some(&dec_ok_cap),
                ),
                build(
                    "grpc://d-foreign:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    Some(&dec_ok_cap),
                ),
            ),
            (
                "missing decode capability",
                build(
                    "grpc://e:8000",
                    WorkerType::Encode,
                    RuntimeType::Sglang,
                    Some(&enc_ok_cap),
                ),
                build(
                    "grpc://d:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    None,
                ),
                build(
                    "grpc://d-foreign:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    None,
                ),
            ),
            (
                "vllm encoder carrying prepared label",
                build(
                    "grpc://e:8000",
                    WorkerType::Encode,
                    RuntimeType::Vllm,
                    Some(&enc_ok_cap),
                ),
                build(
                    "grpc://d:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    Some(&dec_ok_cap),
                ),
                build(
                    "grpc://d-foreign:8000",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                    Some(&dec_ok_cap),
                ),
            ),
        ] {
            let oracle = prepared_input::compatible(enc.as_ref(), dec.as_ref());
            assert!(!oracle, "{label}");
            let snap = RoutingSnapshot::of(Arc::from([Arc::clone(&dec), Arc::clone(&enc)]));
            assert!(!snap.prepared_decode_is_served(dec.as_ref()), "{label}");
            assert!(
                !snap.prepared_decode_is_served(foreign.as_ref()),
                "foreign {label}"
            );
            assert_eq!(snap.prepared_decode_places(), Some(&[][..]), "{label}");
        }

        // Non-prepared decode still admitted when only unusable encoders exist.
        let vllm_dec = build(
            "grpc://d-vllm:8000",
            WorkerType::Decode,
            RuntimeType::Vllm,
            None,
        );
        let sglang_dec = build(
            "grpc://d-sglang:8000",
            WorkerType::Decode,
            RuntimeType::Sglang,
            Some(&dec_ok_cap),
        );
        let unusable_enc = build(
            "grpc://e-none:8000",
            WorkerType::Encode,
            RuntimeType::Sglang,
            None,
        );
        let mixed_no_usable = RoutingSnapshot::of(Arc::from([
            Arc::clone(&vllm_dec),
            Arc::clone(&sglang_dec),
            Arc::clone(&unusable_enc),
        ]));
        assert_eq!(mixed_no_usable.prepared_decode_places(), Some(&[0][..]));
        assert!(mixed_no_usable.prepared_decode_is_served(vllm_dec.as_ref()));
        assert!(!mixed_no_usable.prepared_decode_is_served(sglang_dec.as_ref()));
    }
}
