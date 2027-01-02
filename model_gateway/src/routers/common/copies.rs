//! The copies a binding's `shadow` asks for. A request's first send starts a task that owns all it
//! holds and sends the body once more, to a worker that an engine of the copies' own picks. It does
//! so for each set of workers that the `shadow` copies to.

use std::{
    cell::LazyCell,
    pin::Pin,
    sync::{
        atomic::{
            AtomicU64, AtomicUsize,
            Ordering::{AcqRel, Acquire, Relaxed, SeqCst},
        },
        Arc, OnceLock,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use arc_swap::{ArcSwap, ArcSwapOption};
use axum::http::{
    header::{AUTHORIZATION, CONTENT_TYPE},
    HeaderMap, HeaderValue,
};
use bytes::Bytes;
use http_body::{Body as _, Frame, SizeHint};
use openai_protocol::common::{GenerationRequest as _, SecondSend};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smg_grand_central::{
    document::{operator::SpecRejected, AppliedSpec, Digest, PolicySpec},
    engine::{
        CacheIndexes, EngineCaches, InProcess, Members, Phase, ShedReason, UnmetDemand, Unplaced,
        WorkerData, TARGET_WORKER,
    },
    store::StaleGeneration,
};
use smg_grpc_client::{is_request_timeout, RequestDeadline};
use smg_worker::{identity::basic, load::state::LoadReceiver, metrics::writers};
use tokio::sync::{watch, OnceCell, Semaphore, SemaphorePermit};

use super::{
    attach_sized_body,
    header_utils::apply_forwarded_request_headers,
    placement::{self, Placed, PlacementInputs, RequestEnd, Stated, WireConstraint},
    request_lease::RoutingDerivatives,
    snapshot::{ModelWorkerSnapshot, WorkerRegistry, WorkerRegistryExt},
};
use crate::{
    engine_host::lent_trees::CopyTrees,
    kv_events::event_monitor::KvEventMonitor,
    middleware::{edge_body::BodyFailure, sse_keepalive::names_event_stream},
    observability::metrics::Metrics,
    policies::PolicyRegistry,
    routers::{
        grpc::{self, context, proto_wrapper::ProtoRequest, utils::route_to_endpoint},
        http::{
            router::untraced,
            usage::{usage_of_whole, StreamUsageObserver},
        },
        inference_pool::{scope_of_meta, Outbound},
    },
};

const MAX_COPIES: usize = 1024;
const MAX_COPY_BYTES: usize = 64 << 20;
/// Maximum collected 2xx body size compared on `smg_mirror_*`; pre-charged from the set's `bytes`.
pub(crate) const MAX_COLLECTED_INSPECT: usize = 64 << 10;

pub(crate) fn exceeds_collected(len: u64) -> bool {
    len > MAX_COLLECTED_INSPECT as u64
}

const COPY_FALLBACK: Duration = Duration::from_secs(1800);
const RT: &str = UnmetDemand::Runtime.stage();
/// Sets by name in the life of the process, because each keeps its engine.
pub(crate) const MAX_SETS: usize = 64;

const LIVE_SHARDS: usize = 32;
static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static SHARD: usize = NEXT_SHARD.fetch_add(1, Relaxed) & (LIVE_SHARDS - 1);
}
#[derive(Clone)]
#[repr(align(64))]
pub(crate) struct LiveShard {
    pub(crate) epoch: u64,
    _end: Arc<watch::Sender<()>>,
}
pub(crate) type LiveGuard = Arc<LiveShard>;
type LiveTable = ([LiveGuard; LIVE_SHARDS], watch::Receiver<()>);
fn live_table(epoch: u64) -> LiveTable {
    let (tx, rx) = watch::channel(());
    let s = LiveShard {
        epoch,
        _end: tx.into(),
    };
    (std::array::from_fn(|_| Arc::new(s.clone())), rx)
}

/// `(request, wire, needs_vision, context, timeout)` for a gRPC shadow copy.
pub(crate) struct GrpcCopy(
    pub(crate) grpc::proto_wrapper::ProtoGenerateRequest,
    pub(crate) WireConstraint,
    pub(crate) bool,
    pub(crate) grpc::common::stages::ContextRequirements,
    pub(crate) Option<Duration>,
);

pub(crate) type AnswerEnd = (&'static str, Option<(Option<Duration>, Duration)>);

#[derive(Default)]
struct PairState {
    sent: bool,
    oversized: bool,
    live_oversized: bool,
    dropped: bool,
    live: Option<AnswerEnd>,
    shadow: Option<AnswerEnd>,
}

struct MirrorPair {
    binding: u32,
    set: &'static CopySet,
    model: String,
    cut: watch::Sender<bool>,
    state: parking_lot::Mutex<PairState>,
}

impl MirrorPair {
    fn mark_sent(&self, current: bool) -> bool {
        let mut s = self.state.lock();
        if *self.cut.borrow() || !current {
            return false;
        }
        s.sent = true;
        true
    }

    fn mark_failed(&self) {
        let mut s = self.state.lock();
        if !*self.cut.borrow() {
            s.sent = true;
            s.shadow = Some(("error", None));
        }
    }
}

impl Drop for MirrorPair {
    fn drop(&mut self) {
        let s = self.state.get_mut();
        if !s.sent {
            return;
        }
        let cut = s.live.is_none() && !s.live_oversized;
        if !cut && s.oversized {
            if !s.dropped {
                self.set.dropped(self.binding, "answer_too_large");
            }
            return;
        }
        let live = s.live.unwrap_or(("cut", None));
        let shadow = if cut {
            ("cut", None)
        } else {
            s.shadow.unwrap_or(("cut", None))
        };
        let of = (self.binding, &*self.set.name);
        Metrics::record_mirror_answer(&self.model, of, "live", live);
        Metrics::record_mirror_answer(&self.model, of, "shadow", shadow);
    }
}

/// Live side of a request's copies. Dropping without `finish` or `oversized` signals that its
/// client left.
#[must_use = "dropping LiveMirror cuts the copies as a client disconnect"]
pub(crate) struct LiveMirror(Vec<Arc<MirrorPair>>);

impl LiveMirror {
    pub(crate) fn finish(mut self, end: AnswerEnd) {
        for pair in self.0.drain(..) {
            pair.state.lock().live = Some(end);
        }
    }

    pub(crate) fn oversized(mut self) {
        for pair in self.0.drain(..) {
            let mut s = pair.state.lock();
            (s.oversized, s.live_oversized) = (true, true);
        }
    }

    fn finish_opt(mirror: &mut Option<Self>, ok: bool) {
        if let Some(m) = mirror.take() {
            m.finish((if ok { "ok" } else { "error" }, None));
        }
    }
}

struct MirrorBody(
    axum::body::Body,
    Option<LiveMirror>,
    Option<BodyFailure>,
    Option<LiveGuard>,
);

impl http_body::Body for MirrorBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let this = self.get_mut();
        let p = Pin::new(&mut this.0).poll_frame(cx);
        let ok = !this.2.as_ref().is_some_and(BodyFailure::mirror_failed);
        match &p {
            Poll::Ready(Some(Ok(_))) if !this.0.is_end_stream() => {}
            Poll::Ready(r) => {
                LiveMirror::finish_opt(&mut this.1, ok && r.as_ref().is_none_or(Result::is_ok));
                this.3 = None;
            }
            Poll::Pending => {}
        }
        p
    }

    fn is_end_stream(&self) -> bool {
        self.0.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.0.size_hint()
    }
}

impl Drop for LiveMirror {
    fn drop(&mut self) {
        for pair in &self.0 {
            let _ = pair.cut.send(true);
        }
    }
}

/// One set of workers that copies go to: under its name, or under an empty one the set that a
/// `shadow` names by `labels`. A slow set fills its own bounds and no other's.
pub(crate) struct CopySet {
    name: Arc<str>,
    engine: OnceCell<Option<SetEngine>>,
    places: Semaphore,
    bytes: Semaphore,
}

impl CopySet {
    pub(crate) fn dropped(&self, binding: u32, reason: &'static str) {
        Metrics::record_copy_dropped((binding, &self.name), reason);
    }
}

/// A set's engine, and its own record of the prompts that its workers got.
type SetEngine = (&'static InProcess, Arc<OnceLock<Arc<CopyTrees>>>);
type StartSet = Box<dyn Fn(&PolicySpec, AppliedSpec) -> SetEngine + Send + Sync>;

pub(crate) type CopySpecs = Box<dyn Fn(&PolicySpec) -> Result<AppliedSpec, String> + Send + Sync>;

struct SwapState {
    digest: Option<Digest>,
    pending: Vec<watch::Receiver<()>>,
    waiter: Option<tokio::task::JoinHandle<()>>,
}

pub(crate) struct Copies {
    engine: StartSet,
    specs: CopySpecs,
    document: ArcSwapOption<PolicySpec>,
    workers: Arc<WorkerRegistry>,
    /// A set stands as long as the process, as its engine does: its workers can come back.
    sets: RwLock<FxHashMap<Arc<str>, &'static CopySet>>,
    state: AtomicU64,
    epoch_tx: watch::Sender<u64>,
    live: ArcSwap<LiveTable>,
    swap_lock: tokio::sync::Mutex<SwapState>,
}

pub(crate) struct RequestCopy {
    pub(crate) model: String,
    /// The bytes held for a second body, which names the model for a client that did not, or 0.
    pub(crate) edit: usize,
    pub(crate) route: &'static str,
    pub(crate) headers: HeaderMap,
    pub(crate) body: Bytes,
    pub(crate) grpc: Option<Box<GrpcCopy>>,
    pub(crate) routing: Arc<RoutingDerivatives>,
    pub(crate) rid: Option<String>,
    pub(crate) stated: Stated,
    pub(crate) is_stream: bool,
    pub(crate) hides_first_token: bool,
    pub(crate) samples: u32,
    /// The live request's ID, where the copy writes its log line.
    pub(crate) logged_id: Option<String>,
}

type PendingGrpc = (
    &'static Copies,
    Option<Arc<openai_protocol::generate::GenerateRequest>>,
    Option<String>,
);

pub(crate) struct GrpcMirror {
    pending: Option<PendingGrpc>,
    live: Option<LiveMirror>,
    guard: Option<LiveGuard>,
}

impl GrpcMirror {
    pub(crate) fn new(
        policies: &PolicyRegistry,
        ctx: &context::RequestContext,
        guard: Option<LiveGuard>,
    ) -> Self {
        let pending = policies
            .copies
            .get()
            .filter(|c| {
                !ctx.input.follow_up_turn
                    && guard
                        .as_ref()
                        .map_or_else(|| c.is_active(), |g| c.is_active_at(g.epoch))
            })
            .map(|&c| match &ctx.input.request_type {
                context::RequestType::Generate(r) => (c, Some(Arc::clone(r)), None),
                other => (c, None, other.rid().map(str::to_owned)),
            });
        Self {
            pending,
            live: None,
            guard,
        }
    }

    pub(crate) fn leave_live(&mut self) {
        self.guard = None;
    }

    pub(crate) fn reenter_live(&mut self, policies: &PolicyRegistry) {
        self.guard = policies.copies.get().map(|c| c.enter_live());
    }

    pub(crate) fn start(
        &mut self,
        policies: &Arc<PolicyRegistry>,
        dctx: &context::DispatchContext,
        plan: &context::ExecutionPlan,
        timeout: Option<Duration>,
    ) {
        if let Some((c, gen, rid)) = self.pending.take() {
            let at = self.guard.as_ref().map_or_else(|| c.epoch(), |g| g.epoch);
            let rid = gen.as_deref().map_or(rid.as_deref(), |r| r.rid());
            self.live = c
                .is_active_at(at)
                .then(|| c.copy_grpc(policies, dctx, (gen.as_deref(), rid), at, plan, timeout))
                .flatten();
        }
    }

    pub(crate) fn attach(&mut self, r: axum::response::Response) -> axum::response::Response {
        let (mut live, guard) = (self.live.take(), self.guard.take());
        if live.is_none() && guard.is_none() {
            return r;
        }
        let (ok, f) = (r.status().is_success(), BodyFailure::of(&r));
        if !ok || r.body().is_end_stream() {
            let clean = ok && !f.as_ref().is_some_and(BodyFailure::mirror_failed);
            LiveMirror::finish_opt(&mut live, clean);
            return r;
        }
        r.map(|b| axum::body::Body::new(MirrorBody(b, live, f, guard)))
    }

    pub(crate) fn end(&mut self, ok: bool) {
        LiveMirror::finish_opt(&mut self.live, ok);
        self.guard = None;
    }

    #[cfg(test)]
    pub(crate) fn is_live(&self) -> bool {
        self.live.is_some()
    }
}

fn has_sampling_defaults(worker: &dyn basic::Worker) -> bool {
    use smg_worker::identity::sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL as KEY;
    worker.metadata().spec.labels.contains_key(KEY)
}

impl Copies {
    /// The engine that picks a set's workers reads the live engine's worker data, and keeps pins,
    /// turns and sent prompts of its own. A named set's starts with the set's first copy.
    pub(crate) fn of(
        document: impl Into<Option<PolicySpec>>,
        specs: CopySpecs,
        workers: Arc<WorkerRegistry>,
        loads: Option<LoadReceiver>,
        events: Option<Arc<KvEventMonitor>>,
    ) -> Self {
        let all = Arc::clone(&workers);
        let document = document.into();
        let doc = document.as_ref();
        let by_labels = doc.is_some_and(|d| d.bindings.iter().any(|own| !own.labels.is_empty()));
        let (digest, active) = (doc.and_then(|d| d.digest().ok()), u64::from(doc.is_some()));
        let engine = move |document: &PolicySpec, spec: AppliedSpec| {
            let trees = Arc::default();
            if spec.needs().sent_prefixes {
                CopyTrees::lend(&trees, document, spec.block_size(), &all);
            }
            let caches = EngineCaches::of(events.clone(), Arc::clone(&trees), true);
            let caches = caches.map(|caches| Arc::new(caches) as Arc<dyn CacheIndexes>);
            let members = Arc::clone(&all) as Arc<dyn Members>;
            let data = WorkerData::of(members, loads.clone(), caches);
            let (engine, task) = InProcess::start(spec, data);
            tokio::runtime::Handle::current().spawn(task);
            (engine, trees)
        };
        let swap_state = SwapState {
            digest,
            pending: Vec::new(),
            waiter: None,
        };
        let copies = Self {
            engine: Box::new(engine),
            specs,
            document: ArcSwapOption::new(document.map(Arc::new)),
            workers,
            sets: RwLock::default(),
            state: AtomicU64::new(active),
            epoch_tx: watch::channel(0).0,
            live: ArcSwap::from_pointee(live_table(0)),
            swap_lock: tokio::sync::Mutex::new(swap_state),
        };
        if by_labels {
            if let Some(set) = copies.set(&Arc::default()) {
                let _ = set.engine.set(copies.start_set());
            }
        }
        copies
    }

    fn start_set(&self) -> Option<SetEngine> {
        let doc = self.document.load();
        let doc = doc.as_deref()?;
        let spec = (self.specs)(doc)
            .inspect_err(|e| tracing::warn!("A set of shadow workers gets no copies: {e}"))
            .ok()?;
        Some((self.engine)(doc, spec))
    }

    fn apply_set(
        &self,
        document: &PolicySpec,
        &(engine, ref trees): &SetEngine,
        spec: AppliedSpec,
    ) -> bool {
        let (reads, block) = (spec.needs().sent_prefixes, spec.block_size());
        let prev = CopyTrees::under(trees, document.clone(), reads, block, &self.workers);
        let ok = engine.apply(spec).is_ok();
        match (ok, trees.get(), prev) {
            (true, Some(o), _) => o.retire(),
            (false, Some(o), Some(d)) => drop(o.follow(d)),
            _ => {}
        }
        ok
    }

    fn prepare_sets<'a>(
        &self,
        doc: &PolicySpec,
        sets: &[&'a CopySet],
        ready: &mut Vec<AppliedSpec>,
    ) -> Result<Vec<(&'a CopySet, &'a SetEngine)>, SpecRejected> {
        let running: Vec<_> = sets
            .iter()
            .filter_map(|&s| Some((s, s.engine.get()?.as_ref()?)))
            .collect();
        let need = running.len().max(1);
        while ready.len() < need {
            let spec = (self.specs)(doc)
                .map_err(|e| SpecRejected::Refused(format!("Grand Central: {e}")))?;
            ready.push(spec);
        }
        for ((_, cur), spec) in running.iter().zip(ready.iter()) {
            let standing = cur.0.spec().generation();
            if spec.generation() <= standing {
                return Err(SpecRejected::Refused(format!(
                    "Grand Central: copy spec generation {} is not above standing generation {standing}",
                    spec.generation()
                )));
            }
        }
        Ok(running)
    }

    pub(crate) fn to_named_sets(&self) -> bool {
        let named = |d: &PolicySpec| d.bindings.iter().any(|b| b.labels.is_empty());
        self.document.load().as_deref().is_some_and(named)
    }

    pub(crate) fn enter_live(&self) -> LiveGuard {
        Arc::clone(&self.live.load().0[SHARD.with(|&s| s)])
    }

    pub(crate) fn is_active(&self) -> bool {
        self.state.load(Acquire) & 1 != 0
    }

    pub(crate) fn is_active_at(&self, epoch: u64) -> bool {
        self.state.load(Acquire) == (epoch << 1) | 1
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.state.load(Acquire) >> 1
    }

    /// Puts `next` in force for the copies around `apply_live`, which puts the live spec in force.
    /// The paused state is stored before the drain, so a copy placed before it drains and one after
    /// fails `send_to`'s check; the live table turns only after `apply_live`, so a guard of the new
    /// epoch was placed under the new spec; copies resume by CAS once every older table's guards
    /// drop, so a later swap's pause wins.
    pub(crate) async fn swap(
        &'static self,
        next: Option<PolicySpec>,
        apply_live: impl FnOnce() -> Result<(), StaleGeneration>,
    ) -> Result<(), SpecRejected> {
        let next_digest = next.as_ref().map(PolicySpec::digest).transpose()?;
        let mut locked = self.swap_lock.lock().await;
        if locked.digest == next_digest {
            return apply_live().map_err(SpecRejected::from);
        }
        let mut ready = Vec::new();
        if let Some(doc) = &next {
            let sets: Vec<_> = self.sets.read().values().copied().collect();
            self.prepare_sets(doc, &sets, &mut ready)?;
        }
        let next_epoch = self.epoch() + 1;
        self.state.store(next_epoch << 1, SeqCst);
        if let Some(waiter) = locked.waiter.take() {
            waiter.abort();
        }
        self.epoch_tx.send_replace(next_epoch);
        let sets: Vec<_> = self.sets.read().values().copied().collect();
        for set in &sets {
            let _ = set.places.acquire_many(MAX_COPIES as u32).await;
        }
        let prepared = match &next {
            Some(doc) => self.prepare_sets(doc, &sets, &mut ready),
            None => Ok(Vec::new()),
        };
        let applied = match prepared {
            Ok(running) => apply_live().map(|()| running).map_err(SpecRejected::from),
            Err(refused) => Err(refused),
        };
        let mut ok = applied
            .as_ref()
            .map_or_else(|_| locked.digest.is_some(), |_| next.is_some());
        if let Ok(running) = &applied {
            if let Some(doc) = &next {
                let mut named = false;
                for ((set, cur), spec) in running.iter().copied().zip(ready) {
                    ok &= self.apply_set(doc, cur, spec);
                    named |= !set.name.is_empty();
                }
                if named {
                    self.workers.publish_shadow_sets_again();
                }
            }
            if ok || next.is_none() {
                self.document.store(next.map(Arc::new));
                locked.digest = next_digest;
            }
        }
        let rx = self.live.swap(Arc::new(live_table(next_epoch))).1.clone();
        locked.pending.push(rx);
        locked.pending.retain(|rx| rx.has_changed().is_ok());
        let (was, now) = (next_epoch << 1, (next_epoch << 1) | 1);
        if ok && locked.pending.is_empty() {
            let _ = self.state.compare_exchange(was, now, AcqRel, Acquire);
            tracing::info!(epoch = next_epoch, "shadow copies resumed");
        } else if ok {
            let (pending, count) = (locked.pending.clone(), locked.pending.len());
            tracing::info!(epoch = next_epoch, pending = count, "shadow copies paused");
            // No shutdown waits for it: ends once prior live epochs drain or with the runtime.
            locked.waiter = Some(tokio::runtime::Handle::current().spawn(async move {
                for mut rx in pending {
                    let _ = rx.changed().await;
                }
                let resumed = self.state.compare_exchange(was, now, AcqRel, Acquire);
                if resumed.is_ok() {
                    tracing::info!(epoch = next_epoch, "shadow copies resumed");
                }
            }));
        }
        applied.map(|_| ())
    }

    /// `None` for a name past the first `MAX_SETS`.
    fn set(&self, name: &Arc<str>) -> Option<&'static CopySet> {
        let full = |sets: &FxHashMap<Arc<str>, _>| {
            !name.is_empty() && sets.len() - usize::from(sets.contains_key("")) >= MAX_SETS
        };
        let sets = self.sets.read();
        // No set leaves, so a name that finds no room here never gets any.
        if sets.contains_key(name) || full(&sets) {
            return sets.get(name).copied();
        }
        drop(sets);
        let mut sets = self.sets.write();
        if full(&sets) {
            return sets.get(name).copied();
        }
        let set = sets.entry(Arc::clone(name)).or_insert_with(|| {
            Box::leak(Box::new(CopySet {
                name: Arc::clone(name),
                engine: OnceCell::new(),
                places: Semaphore::new(MAX_COPIES),
                bytes: Semaphore::new(MAX_COPY_BYTES),
            }))
        });
        Some(*set)
    }

    fn list(&self, set: &CopySet, model: &str) -> Option<Arc<ModelWorkerSnapshot>> {
        if set.name.is_empty() {
            return Some(self.workers.get_routing_snapshot(model));
        }
        self.workers.shadow_sets(model)?.get(&set.name).cloned()
    }

    /// The sets that get a copy: the one that the `shadow` names by `labels`, or each set of
    /// `model`'s shadow workers.
    pub(crate) fn sets(
        &self,
        (binding, by_labels): (u32, bool),
        model: &str,
    ) -> Vec<&'static CopySet> {
        if by_labels {
            return self.set(&Arc::default()).into_iter().collect();
        }
        let sets = self.workers.shadow_sets(model);
        let names = sets.iter().flat_map(|sets| sets.keys());
        let kept = names.filter_map(|name| {
            let set = self.set(name);
            if set.is_none() {
                Metrics::record_copy_dropped((binding, name), "too_many_sets");
            }
            set
        });
        kept.collect()
    }

    pub(crate) fn clear_cache(&self, worker_urls: &[String]) {
        let sets: Vec<_> = self.sets.read().values().copied().collect();
        for (engine, trees) in sets.iter().filter_map(|set| set.engine.get()?.as_ref()) {
            if let Some(trees) = trees.get() {
                engine.forget_prefixes(worker_urls);
                trees.forget_workers(worker_urls);
            }
        }
    }

    /// `held` is the most bytes one copy holds. `http_stream` is `Some(is_stream)` for HTTP copies
    /// and `None` for gRPC copies so collected HTTP inspection bytes are reserved only for HTTP.
    pub(crate) fn send(
        &'static self,
        sets: Vec<&'static CopySet>,
        (binding, at): (u32, u64),
        (held, http_stream): (usize, Option<bool>),
        policies: &Arc<PolicyRegistry>,
        slot: &mut Option<LiveMirror>,
        copy: impl Fn() -> Option<RequestCopy>,
    ) {
        let held = u32::try_from(held).unwrap_or(u32::MAX);
        let mut pairs = Vec::new();
        for set in sets {
            match self.send_to(set, (binding, at), held, http_stream, policies, &copy) {
                Ok(pair) => pairs.push(pair),
                Err(reason) => set.dropped(binding, reason),
            }
        }
        *slot = Some(LiveMirror(pairs));
    }

    fn send_to(
        &'static self,
        set: &'static CopySet,
        (binding, at): (u32, u64),
        held: u32,
        http_stream: Option<bool>,
        policies: &Arc<PolicyRegistry>,
        copy: impl Fn() -> Option<RequestCopy>,
    ) -> Result<Arc<MirrorPair>, &'static str> {
        let busy = |_| ["worker_changed", "too_many"][usize::from(self.is_active_at(at))];
        let place = set.places.try_acquire().map_err(busy)?;
        if self.state.load(SeqCst) != (at << 1) | 1 {
            return Err("worker_changed");
        }
        let bytes = set.bytes.try_acquire_many(held);
        let bytes = bytes.map_err(|_| "too_many_bytes")?;
        let inspect = (http_stream == Some(false))
            .then(|| set.bytes.try_acquire_many(MAX_COLLECTED_INSPECT as u32))
            .transpose()
            .map_err(|_| "too_many_bytes")?;
        let (mut copy, policies) = (copy().ok_or("unjudged")?, Arc::clone(policies));
        copy.is_stream = http_stream.unwrap_or(false);
        let (cut, cut_rx) = watch::channel(false);
        let watches = (cut_rx, self.epoch_tx.subscribe(), at);
        let (model, state) = (copy.model.clone(), PairState::default().into());
        let pair = Arc::new(MirrorPair {
            binding,
            set,
            model,
            cut,
            state,
        });
        let own = Arc::clone(&pair);
        #[expect(
            clippy::disallowed_methods,
            reason = "no answer and no shutdown waits for a copy: the task ends with its worker's answer, at the client's time limit or with the runtime"
        )]
        tokio::spawn(async move {
            let _place = place;
            let ran = copy.run(self, &policies, bytes, inspect, Arc::clone(&own), watches);
            if let Err(reason) = ran.await {
                own.state.lock().dropped = true;
                set.dropped(binding, reason);
            }
            // Ahead of `_place`: when the live side has let go, this publishes before the place returns.
            drop(own);
        });
        Ok(pair)
    }

    #[inline(never)]
    fn copy_grpc(
        &'static self,
        policies: &Arc<PolicyRegistry>,
        dctx: &context::DispatchContext,
        (gen, rid): (
            Option<&openai_protocol::generate::GenerateRequest>,
            Option<&str>,
        ),
        at: u64,
        plan: &context::ExecutionPlan,
        timeout: Option<Duration>,
    ) -> Option<LiveMirror> {
        let workers = dctx.workers.as_ref()?;
        let routing = &dctx.routing;
        let (worker, live, model) = (workers.single()?, policies.engine()?, &*dctx.model_id);
        let wire = WireConstraint::of(workers, false, placement::PipelinePin::Any, false, false);
        let headers = dctx.headers.as_ref();
        let (mut ask, s) = (PlacementInputs::default(), Stated::nothing());
        (ask.headers, ask.rid) = (headers, rid);
        let list = self.workers.get_canonical_routing_snapshot(model);
        let to = (model, Some(wire));
        let copied = placement::with_copy_request(live, &list, policies, to, &ask, s, |r| {
            live.copied_under(r)
        })?;
        self.is_active_at(at).then_some(())?;
        let followed = |n| list.routing().is_among_the_first(worker.as_ref(), n);
        copied.live_workers.is_none_or(followed).then_some(())?;
        let sets = self.sets((copied.binding, copied.by_labels), model);
        (!sets.is_empty()).then_some(())?;
        let named = |m: &str| !m.is_empty() && m != openai_protocol::UNKNOWN_MODEL_ID;
        let eligible = *worker.connection_mode() == basic::ConnectionMode::Grpc
            && dctx.response.router_stop_obligations.is_empty()
            && !routing.cache_partition.any()
            && !has_sampling_defaults(worker.as_ref())
            && gen.is_some_and(|r| named(model) && r.get_model().is_some_and(named));
        let reason = match (scope_of_meta(dctx.caller.as_ref()), plan) {
            (Some(_), _) => "inference_pool",
            (None, _) if !eligible => "unjudged",
            (None, context::ExecutionPlan::Single(ProtoRequest::Generate(req))) => {
                let h = headers.into_iter().flatten();
                let head: usize = h.map(|(k, v)| k.as_str().len() + v.len()).sum();
                let text = routing.routing_text.as_deref();
                let rk = policies.derive_rid_key(rid);
                let id_b = req.request_id().len() + 1 + uuid::fmt::Hyphenated::LENGTH;
                let extra = text.map_or(0, str::len) + rk.map_or(0, str::len) + id_b;
                let held = head + extra + req.wire_len() + req.cloned_extra_bytes();
                let ok =
                    LazyCell::new(|| gen.is_some_and(|r| r.second_send() == SecondSend::Harmless));
                let derivs = LazyCell::new(|| {
                    Arc::new(RoutingDerivatives {
                        text: text.map(str::to_owned),
                        rid_key: rk.map(str::to_owned),
                        cache_namespace: routing.cache_namespace,
                        ..Default::default()
                    })
                });
                let (mut slot, rctx, cap) = (None, routing.context_requirements, (held, None));
                let make = || {
                    (*ok).then(|| RequestCopy {
                        model: model.to_owned(),
                        edit: 0,
                        route: "",
                        headers: headers.cloned().unwrap_or_default(),
                        body: Bytes::new(),
                        grpc: Some(Box::new(GrpcCopy(req.clone(), wire, false, rctx, timeout))),
                        routing: Arc::clone(&derivs),
                        rid: rid.map(str::to_owned),
                        stated: Stated::of_limit(rctx.output_tokens()),
                        is_stream: false,
                        hides_first_token: false,
                        samples: 1,
                        logged_id: None,
                    })
                };
                self.send(sets, (copied.binding, at), cap, policies, &mut slot, make);
                return slot;
            }
            _ => "unjudged",
        };
        sets.iter().for_each(|s| s.dropped(copied.binding, reason));
        None
    }

    async fn send_grpc(
        &self,
        placed: &Placed,
        GrpcCopy(mut req, _, _, _, timeout): GrpcCopy,
        sticky: Option<String>,
        bytes: SemaphorePermit<'static>,
        (pair, mut cut_rx, mut changed, at): (
            &MirrorPair,
            watch::Receiver<bool>,
            watch::Receiver<u64>,
            u64,
        ),
        (hides_first_token, fallback): (bool, Duration),
    ) -> Result<(), &'static str> {
        use grpc::{proto_wrapper::CountedEnd, utils::tonic_ext::TonicStatusExt as _};
        let (worker, streamed) = (placed.worker(), req.stream());
        let want_ttft = streamed && !hides_first_token;
        if let Some(r) = worker.dp_rank() {
            req.set_data_parallel_rank(r as i32);
        }
        let replaced = || async {
            let live = || self.workers.get_by_url(worker.url());
            while live().is_some_and(|n| Arc::ptr_eq(&n, worker)) {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        };
        async fn wait_cut(rx: &mut watch::Receiver<bool>) {
            if rx.wait_for(|&c| c).await.is_err() {
                std::future::pending::<()>().await;
            }
        }
        let dial = untraced(grpc::backend_client::get_backend_client(worker.as_ref()));
        let client = tokio::select! {
            biased;
            () = wait_cut(&mut cut_rx) => return Ok(()),
            _ = changed.wait_for(|&e| e != at) => return Err("worker_changed"),
            () = replaced() => return Err("worker_changed"),
            r = tokio::time::timeout(fallback, dial) => r,
        };
        let cur = |f: &dyn Fn()| {
            let run = || (self.epoch() == at).then(f);
            self.workers.with_current_worker(worker, run).flatten()
        };
        let mut client = match client {
            Ok(Ok(Some(c))) => (*c).clone(),
            Ok(Err(e)) => {
                cur(&|| {
                    if grpc::common::stages::client_acquisition::record_dial_failure(worker, &e) {
                        worker.record_circuit_breaker_outcome(false);
                    }
                })
                .ok_or("worker_changed")?;
                pair.mark_failed();
                return Err("send_failed");
            }
            _ => {
                cur(&|| ()).ok_or("worker_changed")?;
                pair.mark_failed();
                return Err("send_failed");
            }
        };
        let deadline = RequestDeadline::after(timeout.unwrap_or(fallback));
        let (ahead, mut load, mut counts) =
            (placed.ahead(sticky.as_deref()), None, CountedEnd::default());
        drop(sticky);
        let run = async {
            if !pair.mark_sent(self.epoch() == at) {
                return Ok(None);
            }
            load = Some(placed.sent(ahead));
            writers::Metrics::record_worker_request(worker.as_ref());
            let sent = Instant::now();
            let call = client.generate_with_cache_session(req, None, placed.take_count());
            let mut stream = untraced(call).await.map_err(Some)?;
            stream.apply_deadline(deadline);
            stream.hold(Box::new(bytes));
            let (mut ok, mut aborted, mut complete, mut first_token) = (false, false, false, None);
            while let Some(item) = stream.next_counted(&mut counts).await {
                let resp = item.map_err(Some)?;
                if want_ttft && first_token.is_none() && resp.carries_output_tokens() {
                    first_token = Some(sent.elapsed());
                }
                if !resp.is_control_frame() {
                    aborted |= !resp.is_output();
                    if !streamed && !complete {
                        complete = resp.is_complete();
                    }
                }
                if !std::mem::replace(&mut ok, true) {
                    cur(&|| worker.record_outcome(200)).ok_or(None)?;
                }
            }
            stream.mark_completed();
            let end = if aborted || (!streamed && !complete) {
                ("error", None)
            } else {
                ("ok", Some((first_token, sent.elapsed())))
            };
            Ok::<_, Option<tonic::Status>>(Some(end))
        };
        let out = tokio::select! {
            biased;
            () = wait_cut(&mut cut_rx) => None,
            _ = changed.wait_for(|&e| e != at) => return Err("worker_changed"),
            () = replaced() => return Err("worker_changed"),
            r = tokio::time::timeout_at(deadline.at(), run) => Some(r),
        };
        let Some(out) = out else {
            if let Some(g) = &load {
                cur(&|| counts.flush_tokens(&RequestEnd::of(g)));
            }
            return Ok(());
        };
        let none = timeout.is_none();
        let is_fallback = match &out {
            Err(_) => none,
            Ok(Err(Some(s))) => none && is_request_timeout(s),
            _ => false,
        };
        if is_fallback {
            cur(&|| ()).ok_or("worker_changed")?;
            pair.mark_failed();
            return Err("send_failed");
        }
        let (status, end) = match &out {
            Ok(Ok(None)) => {
                return if self.epoch() == at {
                    Ok(())
                } else {
                    Err("worker_changed")
                };
            }
            Ok(Err(None)) => return Err("worker_changed"),
            Ok(Ok(Some(end))) => (None, Some(*end)),
            Ok(Err(Some(s))) => (Some(Some(s)), None),
            Err(_) => (Some(None), None),
        };
        cur(&|| match status {
            Some(Some(s)) => {
                grpc::utils::stream_failure::cool_down_if_disconnected(Some(worker), s);
                let own = grpc::utils::tonic_ext::is_the_engines_own_report(s);
                if let Some(c) = s.breaker_status().filter(|_| streamed || !own) {
                    worker.record_outcome(c);
                }
            }
            Some(None) => worker.record_outcome(504),
            None => {}
        })
        .ok_or("worker_changed")?;
        if let Some(g) = &load {
            counts.commit(RequestEnd::of(g), status);
        }
        if let Some(end) = end {
            pair.state.lock().shadow = Some(end);
        } else {
            pair.mark_failed();
        }
        status.map_or(Ok(()), |_| Err("send_failed"))
    }
}

/// A copy's body. Its bytes count as held until its last holder, the connection, lets go of them.
struct Held {
    body: Bytes,
    _bytes: SemaphorePermit<'static>,
}

impl AsRef<[u8]> for Held {
    fn as_ref(&self) -> &[u8] {
        &self.body
    }
}

impl RequestCopy {
    /// The error is the reason the copy is dropped for.
    async fn run(
        mut self,
        copies: &'static Copies,
        policies: &PolicyRegistry,
        mut bytes: SemaphorePermit<'static>,
        _inspect: Option<SemaphorePermit<'static>>,
        pair: Arc<MirrorPair>,
        (mut cut_rx, mut changed, at): (watch::Receiver<bool>, watch::Receiver<u64>, u64),
    ) -> Result<(), &'static str> {
        use crate::routers::http::{
            answer_times::{states_failure, AnswerTimes},
            request_body::with_model,
            stream_failure::UpstreamCut,
        };
        // The client's key may be the live worker's; keep other headers intact for placement so
        // the copies' engine sees the same view as the live engine (including `tracestate`).
        self.headers.remove(AUTHORIZATION);
        // A start takes the thread for a while, and live requests run on this one.
        let start = || async { tokio::task::spawn_blocking(|| copies.start_set()).await };
        let start = || async { start().await.ok().flatten() };
        let started = pair.set.engine.get_or_init(start).await.as_ref();
        let &(engine, _) = started.ok_or("refused")?;
        if copies.epoch() != at {
            return Err("worker_changed");
        }
        let headers = Some(&self.headers);
        let g = self.grpc.as_ref();
        let g_tok = g.map(|g| g.0.token_ids()).filter(|t| !t.is_empty());
        let mut inputs = PlacementInputs {
            text: self.routing.text.as_deref(),
            tokens: self.routing.tokens.as_deref().or(g_tok),
            headers,
            rid_key: self.routing.rid_key.as_deref(),
            rid: self.rid.as_deref(),
            cache_namespace: self.routing.cache_namespace,
            ..PlacementInputs::default()
        };
        // Reads the worker list as it is now: a worker that turned live since the live send gets
        // no copy.
        let (wire, of_a_name) = (self.grpc.as_ref().map(|g| g.1), !pair.set.name.is_empty());
        let list = match (wire.is_some(), of_a_name) {
            (true, false) => copies.workers.get_canonical_routing_snapshot(&self.model),
            _ => copies.list(pair.set, &self.model).ok_or("no_worker")?,
        };
        let same = list.routing().grpc_regular_windows();
        let win = g
            .filter(|_| same.is_some_and(|(m, _)| m == self.model))
            .map(|g| g.3);
        // A worker of several models would choose one for a request that names none.
        if self.grpc.is_none() && self.edit > 0 {
            let named = with_model(&self.body, &self.model).ok_or("unjudged")?;
            let added = named.len().saturating_sub(self.body.len());
            self.body = named.into();
            drop(bytes.split(self.edit.saturating_sub(added)));
        }
        if of_a_name && engine.needs_ring(&[Phase::Single]) {
            list.fill_hash_ring(None);
        }
        use grpc::common::stages::{helpers::suffixed_id, worker_selection::copy_filter};
        let ctx = |g: &GrpcCopy| win.map_or(g.3, |_| Default::default());
        let filter = g.and_then(|g| copy_filter(&g.0, g.1, g.2, ctx(g), &list, &self.model));
        inputs.candidate_filter = filter.as_ref().map(|f| f as _);
        let placed = placement::with_copy_request(
            engine,
            &list,
            policies,
            (&self.model, wire),
            &inputs,
            self.stated,
            |request| {
                win.into_iter()
                    .for_each(|c| c.require_windows(&mut request.demands));
                if of_a_name && engine.names_a_worker(request) {
                    return Err("refused");
                }
                match engine.place(request) {
                    Ok(placement) => Placed::try_from(placement).map_err(|_| "refused"),
                    Err(Unplaced::Shed {
                        reason: ShedReason::NoEndpoints,
                        emptied_by,
                        ..
                    }) if emptied_by != TARGET_WORKER => Err(if emptied_by == RT {
                        "other_engine"
                    } else {
                        "no_worker"
                    }),
                    Err(_) => Err("refused"),
                }
            },
        )?;
        let worker = placed.worker();
        if self.grpc.is_none() && worker.mutates_request() {
            return Err("worker_edit");
        }
        if !basic::is_tls_policy_current(worker.as_ref()) {
            return Err("stale_tls");
        }
        let key = policies
            .sticky_key(headers, self.routing.rid_key.as_deref())
            .map(str::to_owned);
        drop(filter);
        if let Some(mut g) = self.grpc {
            if has_sampling_defaults(worker.as_ref()) {
                return Err("unjudged");
            }
            g.0.set_request_id(suffixed_id(g.0.request_id(), uuid::Uuid::now_v7()));
            drop((self.model, self.body, self.headers, self.logged_id));
            drop((self.routing, self.rid));
            let cfg = (self.hides_first_token, COPY_FALLBACK);
            return copies
                .send_grpc(&placed, *g, key, bytes, (&pair, cut_rx, changed, at), cfg)
                .await;
        }
        drop((self.routing, self.rid));
        let outbound = Outbound::worker(worker.as_ref(), self.route);
        let request = outbound.client().post(outbound.url());
        let request = request.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let body = Held {
            body: self.body,
            _bytes: bytes,
        };
        let request = attach_sized_body(request, Bytes::from_owner(body));
        // The trace is the live request's: strip it only after placement, before forwarding.
        for left_out in ["traceparent", "tracestate"] {
            self.headers.remove(left_out);
        }
        let request =
            apply_forwarded_request_headers(request, Some(&self.headers), worker.api_key());
        drop(self.headers);
        let mut _load = None;
        let answered = async {
            if !pair.mark_sent(copies.epoch() == at) {
                return Ok(None);
            }
            _load = Some(placed.guard_keeping_end(key.as_deref()));
            writers::Metrics::record_worker_request(worker.as_ref());
            placed.take_count().count();
            let mut times = AnswerTimes::sent_now(self.route, self.hides_first_token);
            let mut answer = untraced(request.send()).await?;
            let (status, ok) = (answer.status(), answer.status().is_success());
            let ct = answer
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok());
            let sse = ok && self.is_stream && ct.is_none_or(names_event_stream);
            let logs = self.logged_id.is_some();
            let mut usage =
                (sse && logs).then(|| StreamUsageObserver::reading(None, self.route, None));
            let (total, collected) = (answer.content_length(), ok && !self.is_stream);
            let len_over = collected && total.is_some_and(exceeds_collected);
            if len_over {
                pair.state.lock().oversized = true;
            }
            let (mut body, mut keep) = (Vec::new(), collected && !len_over);
            while let Some(chunk) = answer.chunk().await? {
                if let Some(t) = times.as_mut().filter(|_| sse) {
                    t.read(&chunk);
                } else if keep && !exceeds_collected(body.len().saturating_add(chunk.len()) as u64)
                {
                    if body.capacity() < body.len() + chunk.len() {
                        let target = total
                            .filter(|&n| {
                                n >= (body.len() + chunk.len()) as u64 && !exceeds_collected(n)
                            })
                            .map_or(MAX_COLLECTED_INSPECT, |n| n as usize);
                        body.reserve_exact(target - body.len());
                    }
                    body.extend_from_slice(&chunk);
                } else if keep {
                    (body, keep) = (Vec::new(), false);
                    pair.state.lock().oversized = true;
                }
                if let Some(usage) = &mut usage {
                    usage.feed(&chunk);
                }
            }
            let ok = ok && (self.is_stream || !keep || !states_failure(&body));
            let end = match (ok, self.is_stream, sse) {
                (false, _, _) => ("error", None),
                (true, true, false) => ("ok", None),
                (true, s, _) => match times.and_then(AnswerTimes::ended) {
                    Some((t, w)) => ("ok", Some((s.then_some(t).flatten(), w))),
                    None => ("error", None),
                },
            };
            let usage = match usage {
                Some(usage) => usage.reported(),
                None if keep && logs => usage_of_whole(self.route, &body, Some(self.samples)),
                None => None,
            };
            Ok::<_, reqwest::Error>(Some((status, end, usage)))
        };
        // Other labels stand on another worker object under the same URL.
        let replaced = async {
            let now = || copies.workers.get_by_url(worker.url());
            while now().is_some_and(|now| Arc::ptr_eq(&now, worker)) {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        };
        let answered = tokio::select! {
            biased;
            _ = cut_rx.wait_for(|cut| *cut) => return Ok(()),
            _ = changed.wait_for(|&epoch| epoch != at) => return Err("worker_changed"),
            () = replaced => return Err("worker_changed"),
            answered = answered => match answered {
                Ok(None) => return if copies.epoch() == at { Ok(()) } else { Err("worker_changed") },
                Ok(Some(v)) => Ok(v),
                Err(error) => Err(UpstreamCut::of(&error).status()),
            },
        };
        let (status, end, usage) =
            answered.unwrap_or_else(|status| (status, ("error", None), None));
        // The worker registered anew at its URL may share the breaker: it takes no copy's outcome.
        let record = || (copies.epoch() == at).then(|| worker.record_outcome(status.as_u16()));
        let current = copies.workers.with_current_worker(worker, record);
        current.flatten().ok_or("worker_changed")?;
        placed.ended(status.as_u16(), || answered.is_ok());
        pair.state.lock().shadow = Some(end);
        if let Some(request_id) = &self.logged_id {
            let ((outcome, times), micros) = (end, |time: Duration| time.as_micros() as u64);
            tracing::debug!(
                target: "smg::generation",
                request_id,
                model = self.model,
                endpoint = route_to_endpoint(self.route),
                set = (!pair.set.name.is_empty()).then_some(&*pair.set.name),
                worker = worker.redacted_url(),
                status = status.as_u16(),
                outcome,
                ttft_us = times.and_then(|(first_token, _)| first_token).map(micros),
                duration_us = times.map(|(_, whole)| micros(whole)),
                input_tokens = usage.and_then(|usage| usage.known_input(self.route)),
                cached_tokens = usage.and_then(|usage| usage.cached_tokens),
                output_tokens = usage.map(|usage| usage.output_tokens),
                "copy finished"
            );
        }
        answered.map(drop).map_err(|_| "send_failed")
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/copies/tests.rs"]
pub(crate) mod tests;
