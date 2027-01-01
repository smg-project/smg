//! The copies a binding's `shadow` asks for. A request's first send starts a task that owns all it
//! holds and sends the body once more, to a worker that an engine of the copies' own picks. It does
//! so for each set of workers that the `shadow` copies to.

use std::{
    cell::LazyCell,
    pin::Pin,
    sync::{Arc, OnceLock},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::{
        header::{AUTHORIZATION, CONTENT_TYPE},
        HeaderMap, HeaderValue,
    },
    response::Response,
};
use bytes::Bytes;
use http_body::{Body as _, Frame, SizeHint};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        CacheIndexes, EngineCaches, InProcess, Members, Phase, ShedReason, UnmetDemand, Unplaced,
        WorkerData, TARGET_WORKER,
    },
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
    kv_events::event_monitor::KvEventMonitor,
    middleware::sse_keepalive::names_event_stream,
    observability::metrics::Metrics,
    policies::{CopyTrees, PolicyRegistry},
    routers::{
        grpc::{self, context, utils::route_to_endpoint},
        http::{
            router::untraced,
            usage::{usage_of_whole, StreamUsageObserver},
        },
        inference_pool::Outbound,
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
    fn mark_sent(&self) -> bool {
        let mut s = self.state.lock();
        if *self.cut.borrow() {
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

    pub(crate) fn end(mirror: &mut Option<Self>, status: &'static str) {
        if let Some(m) = mirror.take() {
            m.finish((status, None));
        }
    }

    pub(crate) fn attach(mirror: Option<Self>, res: Response) -> Response {
        let Some(m) = mirror else { return res };
        if res.body().is_end_stream() {
            m.finish(("ok", None));
            return res;
        }
        res.map(|b| Body::new(MirrorBody(b, Some(m))))
    }
}

struct MirrorBody(Body, Option<LiveMirror>);

impl http_body::Body for MirrorBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let this = self.get_mut();
        let p = Pin::new(&mut this.0).poll_frame(cx);
        match &p {
            Poll::Ready(None) => LiveMirror::end(&mut this.1, "ok"),
            Poll::Ready(Some(Ok(_))) if this.0.is_end_stream() => {
                LiveMirror::end(&mut this.1, "ok");
            }
            Poll::Ready(Some(Err(_))) => LiveMirror::end(&mut this.1, "error"),
            _ => {}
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

pub(crate) type CopySpecs = Box<dyn Fn(&PolicySpec) -> Option<AppliedSpec> + Send + Sync>;

pub(crate) struct Copies {
    engine: Box<dyn Fn() -> Option<SetEngine> + Send + Sync>,
    workers: Arc<WorkerRegistry>,
    /// A set stands as long as the process, as its engine does: its workers can come back.
    sets: RwLock<FxHashMap<Arc<str>, &'static CopySet>>,
    /// Whether a `shadow` copies to the sets that workers name by their label.
    pub(crate) to_named_sets: bool,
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

fn has_sampling_defaults(worker: &dyn basic::Worker) -> bool {
    use smg_worker::identity::sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL as KEY;
    worker.metadata().spec.labels.contains_key(KEY)
}

impl Copies {
    /// The engine that picks a set's workers reads the live engine's worker data, and keeps pins,
    /// turns and sent prompts of its own. A named set's starts with the set's first copy.
    pub(crate) fn of(
        document: PolicySpec,
        specs: CopySpecs,
        workers: Arc<WorkerRegistry>,
        loads: Option<LoadReceiver>,
        events: Option<Arc<KvEventMonitor>>,
    ) -> Self {
        let all = Arc::clone(&workers);
        let by_labels = document.bindings.iter().any(|own| !own.labels.is_empty());
        let to_named_sets = document.bindings.iter().any(|own| own.labels.is_empty());
        let engine = move || {
            let (spec, trees) = (specs(&document)?, Arc::default());
            if spec.needs().sent_prefixes {
                CopyTrees::lend(&trees, &document, spec.block_size(), &all);
            }
            let caches = EngineCaches::of(events.clone(), Arc::clone(&trees), false);
            let caches = caches.map(|caches| Arc::new(caches) as Arc<dyn CacheIndexes>);
            let members = Arc::clone(&all) as Arc<dyn Members>;
            let data = WorkerData::of(members, loads.clone(), caches);
            let (engine, task) = InProcess::start(spec, data);
            tokio::runtime::Handle::current().spawn(task);
            Some((engine, trees))
        };
        let copies = Self {
            engine: Box::new(engine),
            workers,
            sets: RwLock::default(),
            to_named_sets,
        };
        if by_labels {
            if let Some(set) = copies.set(&Arc::default()) {
                let _ = set.engine.set((copies.engine)());
            }
        }
        copies
    }

    /// `None` for a name past the first `MAX_SETS`.
    fn set(&self, name: &Arc<str>) -> Option<&'static CopySet> {
        let full = |sets: &FxHashMap<Arc<str>, _>| {
            sets.len() - usize::from(sets.contains_key("")) >= MAX_SETS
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
        binding: u32,
        (held, http_stream): (usize, Option<bool>),
        policies: &Arc<PolicyRegistry>,
        slot: &mut Option<LiveMirror>,
        copy: impl Fn() -> Option<RequestCopy>,
    ) {
        let held = u32::try_from(held).unwrap_or(u32::MAX);
        let mut pairs = Vec::new();
        for set in sets {
            match self.send_to(set, binding, held, http_stream, policies, &copy) {
                Ok(pair) => pairs.push(pair),
                Err(reason) => set.dropped(binding, reason),
            }
        }
        *slot = Some(LiveMirror(pairs));
    }

    fn send_to(
        &'static self,
        set: &'static CopySet,
        binding: u32,
        held: u32,
        http_stream: Option<bool>,
        policies: &Arc<PolicyRegistry>,
        copy: impl Fn() -> Option<RequestCopy>,
    ) -> Result<Arc<MirrorPair>, &'static str> {
        let place = set.places.try_acquire().map_err(|_| "too_many")?;
        let bytes = set.bytes.try_acquire_many(held);
        let bytes = bytes.map_err(|_| "too_many_bytes")?;
        let inspect = (http_stream == Some(false))
            .then(|| set.bytes.try_acquire_many(MAX_COLLECTED_INSPECT as u32))
            .transpose()
            .map_err(|_| "too_many_bytes")?;
        let (mut copy, policies) = (copy().ok_or("unjudged")?, Arc::clone(policies));
        copy.is_stream = http_stream.unwrap_or(false);
        let (cut, cut_rx) = watch::channel(false);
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
            let ran = copy.run(self, &policies, bytes, inspect, Arc::clone(&own), cut_rx);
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
    pub(crate) fn copy_grpc(
        &'static self,
        policies: &Arc<PolicyRegistry>,
        ctx: &context::RequestContext,
        plan: &context::ExecutionPlan,
        timeout: Option<Duration>,
    ) -> Option<LiveMirror> {
        use openai_protocol::{
            common::{GenerationRequest as _, SecondSend},
            UNKNOWN_MODEL_ID,
        };

        use crate::routers::{grpc::proto_wrapper as proto, inference_pool::scope_of_meta};

        let workers = ctx.state.workers.as_ref()?;
        let routing = ctx.state.routing_snapshot.as_ref()?;
        let (worker, live) = (workers.single()?, policies.engine()?);
        let model = ctx.input.model_id.as_str();
        let wire = WireConstraint::of(workers, false, placement::PipelinePin::Any, false, false);
        let (headers, rid) = (ctx.input.headers.as_ref(), ctx.input.request_type.rid());
        let (mut ask, s) = (PlacementInputs::default(), Stated::nothing());
        (ask.headers, ask.rid) = (headers, rid);
        let list = self.workers.get_canonical_routing_snapshot(model);
        let to = (model, Some(wire));
        let copied = placement::with_copy_request(live, &list, policies, to, &ask, s, |r| {
            live.copied_under(r)
        })?;
        let followed = |n| list.routing().is_among_the_first(worker.as_ref(), n);
        copied.live_workers.is_none_or(followed).then_some(())?;
        let sets = self.sets((copied.binding, copied.by_labels), model);
        (!sets.is_empty()).then_some(())?;
        let named = |m: &str| !m.is_empty() && m != UNKNOWN_MODEL_ID;
        let gen = match &ctx.input.request_type {
            context::RequestType::Generate(r) => Some(&**r),
            _ => None,
        };
        let eligible = *worker.connection_mode() == basic::ConnectionMode::Grpc
            && ctx.state.response.router_stop_obligations.is_empty()
            && !routing.cache_partition.any()
            && !has_sampling_defaults(worker.as_ref())
            && gen.is_some_and(|r| named(model) && r.get_model().is_some_and(named));
        let reason = match (scope_of_meta(ctx.input.tenant_request_meta.as_ref()), plan) {
            (Some(_), _) => "inference_pool",
            (None, _) if !eligible => "unjudged",
            (None, context::ExecutionPlan::Single(proto::ProtoRequest::Generate(req))) => {
                let head = headers.into_iter().flatten();
                let head: usize = head.map(|(k, v)| k.as_str().len() + v.len()).sum();
                let (text, rk) = (
                    routing.routing_text.as_deref(),
                    policies.derive_rid_key(rid),
                );
                let id_b = req.request_id().len() + 1 + uuid::fmt::Hyphenated::LENGTH;
                let extra = text.map_or(0, str::len) + rk.map_or(0, str::len);
                let held = head + id_b + extra + req.wire_len() + req.cloned_extra_bytes();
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
                let mut slot = None;
                self.send(
                    sets,
                    copied.binding,
                    (held, None),
                    policies,
                    &mut slot,
                    || {
                        (*ok).then(|| RequestCopy {
                            model: model.to_owned(),
                            edit: 0,
                            route: "",
                            headers: headers.cloned().unwrap_or_default(),
                            body: Bytes::new(),
                            grpc: Some(Box::new(GrpcCopy(
                                req.clone(),
                                wire,
                                false,
                                routing.context_requirements,
                                timeout,
                            ))),
                            routing: Arc::clone(&derivs),
                            rid: rid.map(str::to_owned),
                            stated: Stated::of_limit(routing.context_requirements.output_tokens()),
                            is_stream: false,
                            hides_first_token: false,
                            samples: 1,
                            logged_id: None,
                        })
                    },
                );
                return slot;
            }
            _ => "unjudged",
        };
        for set in sets {
            set.dropped(copied.binding, reason);
        }
        None
    }

    async fn send_grpc(
        &self,
        placed: &Placed,
        GrpcCopy(mut req, _, _, _, timeout): GrpcCopy,
        sticky: Option<String>,
        bytes: SemaphorePermit<'static>,
        (pair, mut cut_rx): (&MirrorPair, watch::Receiver<bool>),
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
            () = replaced() => return Err("worker_changed"),
            r = tokio::time::timeout(fallback, dial) => r,
        };
        let cur = |f: &dyn Fn()| self.workers.with_current_worker(worker, f);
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
            if !pair.mark_sent() {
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
            Ok(Ok(None)) => return Ok(()),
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
        mut cut_rx: watch::Receiver<bool>,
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
        let start = || async { tokio::task::spawn_blocking(|| (copies.engine)()).await };
        let start = || async { start().await.ok().flatten() };
        let started = pair.set.engine.get_or_init(start).await.as_ref();
        let &(engine, _) = started.ok_or("refused")?;
        let headers = Some(&self.headers);
        let mut inputs = PlacementInputs {
            text: self.routing.text.as_deref(),
            tokens: self.routing.tokens.as_deref().or_else(|| {
                self.grpc
                    .as_ref()
                    .map(|g| g.0.token_ids())
                    .filter(|t| !t.is_empty())
            }),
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
        let filter = self
            .grpc
            .as_ref()
            .and_then(|g| copy_filter(&g.0, g.1, g.2, g.3, &list, &self.model));
        inputs.candidate_filter = filter.as_ref().map(|f| f as _);
        let placed = placement::with_copy_request(
            engine,
            &list,
            policies,
            (&self.model, wire),
            &inputs,
            self.stated,
            |request| {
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
                .send_grpc(&placed, *g, key, bytes, (&pair, cut_rx), cfg)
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
            if !pair.mark_sent() {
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
            () = replaced => return Err("worker_changed"),
            answered = answered => match answered {
                Ok(None) => return Ok(()),
                Ok(Some(v)) => Ok(v),
                Err(error) => Err(UpstreamCut::of(&error).status()),
            },
        };
        let (status, end, usage) =
            answered.unwrap_or_else(|status| (status, ("error", None), None));
        // The worker registered anew at its URL may share the breaker: it takes no copy's outcome.
        let record = || worker.record_outcome(status.as_u16());
        let current = copies.workers.with_current_worker(worker, record);
        current.ok_or("worker_changed")?;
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
