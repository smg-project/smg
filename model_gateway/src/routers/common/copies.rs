//! The copies a binding's `shadow` asks for. A request's first send starts a task that owns all it
//! holds and sends the body once more, to a worker that an engine of the copies' own picks.

use std::{sync::Arc, time::Duration};

use axum::http::{
    header::{AUTHORIZATION, CONTENT_TYPE},
    HeaderMap, HeaderValue,
};
use bytes::Bytes;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        CacheIndexes, EngineCaches, InProcess, Members, ShedReason, UnmetDemand, Unplaced,
        WorkerData, TARGET_WORKER,
    },
};
use smg_grpc_client::RequestDeadline;
use smg_worker::{identity::basic, load::state::LoadReceiver, metrics::writers};
use tokio::sync::{watch, Semaphore, SemaphorePermit};

use super::{
    attach_sized_body,
    header_utils::apply_forwarded_request_headers,
    placement::{self, Placed, PlacementInputs, RequestEnd, Stated, WireConstraint},
    request_lease::RoutingDerivatives,
    snapshot::WorkerRegistry,
};
use crate::{
    kv_events::event_monitor::KvEventMonitor,
    middleware::sse_keepalive::names_event_stream,
    observability::metrics::Metrics,
    policies::{CopyTrees, PolicyRegistry},
    routers::{
        grpc::{
            backend_client,
            common::stages::helpers::suffixed_id,
            proto_wrapper as proto,
            utils::tonic_ext::{is_the_engines_own_report as own_err, TonicStatusExt},
        },
        http::router::untraced,
        inference_pool::Outbound,
    },
};

const MAX_COPIES: usize = 1024;
const MAX_COPY_BYTES: usize = 64 << 20;
const RUNTIME: &str = UnmetDemand::Runtime.stage();
type GrpcReq = proto::ProtoGenerateRequest;

pub(crate) struct GrpcCopy(
    pub(crate) GrpcReq,
    pub(crate) WireConstraint,
    pub(crate) Option<Duration>,
);

pub(crate) type AnswerEnd = (&'static str, Option<(Option<Duration>, Duration)>);

#[derive(Default)]
struct PairState {
    sent: bool,
    live: Option<AnswerEnd>,
    shadow: Option<AnswerEnd>,
}

struct MirrorPair {
    binding: u32,
    model: String,
    compare: bool,
    cut: watch::Sender<bool>,
    state: parking_lot::Mutex<PairState>,
}

impl Drop for MirrorPair {
    fn drop(&mut self) {
        let s = self.state.get_mut();
        if !s.sent || !self.compare {
            return;
        }
        let (live, cut) = (s.live.unwrap_or(("cut", None)), s.live.is_none());
        let shadow = if cut {
            ("cut", None)
        } else {
            s.shadow.unwrap_or(("cut", None))
        };
        Metrics::record_mirror_answer(&self.model, self.binding, "live", live);
        Metrics::record_mirror_answer(&self.model, self.binding, "shadow", shadow);
    }
}

/// Live side of one copied request. Dropping without `finish` signals that its client left.
#[must_use = "dropping LiveMirror cuts the copy as a client disconnect"]
pub(crate) struct LiveMirror(Option<Arc<MirrorPair>>);

impl LiveMirror {
    pub(crate) fn finish(mut self, end: AnswerEnd) {
        if let Some(pair) = self.0.take() {
            pair.state.lock().live = Some(end);
        }
    }
}

impl Drop for LiveMirror {
    fn drop(&mut self) {
        if let Some(pair) = self.0.take() {
            let _ = pair.cut.send(true);
        }
    }
}

pub(crate) struct Copies {
    engine: &'static InProcess,
    workers: Arc<WorkerRegistry>,
    trees: Arc<std::sync::OnceLock<Arc<CopyTrees>>>,
    places: Semaphore,
    bytes: Semaphore,
}

pub(crate) struct RequestCopy {
    pub(crate) model: String,
    pub(crate) route: &'static str,
    pub(crate) headers: HeaderMap,
    pub(crate) body: Bytes,
    pub(crate) grpc: Option<Box<GrpcCopy>>,
    pub(crate) routing: RoutingDerivatives,
    pub(crate) rid: Option<String>,
    pub(crate) stated: Stated,
    pub(crate) is_stream: bool,
    pub(crate) hides_first_token: bool,
}

impl Copies {
    /// Starts the engine that picks the copies' workers. It reads the live engine's worker data, and
    /// keeps pins, turns and sent prompts of its own.
    pub(crate) fn start(
        document: &PolicySpec,
        spec: AppliedSpec,
        workers: Arc<WorkerRegistry>,
        loads: Option<LoadReceiver>,
        events: Option<Arc<KvEventMonitor>>,
    ) -> Self {
        let trees = Arc::default();
        if spec.needs().sent_prefixes {
            CopyTrees::lend(&trees, document, spec.block_size(), &workers);
        }
        let caches = EngineCaches::of(events, Arc::clone(&trees), false);
        let caches = caches.map(|caches| Arc::new(caches) as Arc<dyn CacheIndexes>);
        let members = Arc::clone(&workers) as Arc<dyn Members>;
        let (engine, task) = InProcess::start(spec, WorkerData::of(members, loads, caches));
        tokio::runtime::Handle::current().spawn(task);
        Self {
            engine,
            workers,
            trees,
            places: Semaphore::new(MAX_COPIES),
            bytes: Semaphore::new(MAX_COPY_BYTES),
        }
    }

    pub(crate) fn clear_cache(&self, worker_urls: &[String]) {
        self.engine.forget_prefixes(worker_urls);
        if let Some(trees) = self.trees.get() {
            trees.forget_workers(worker_urls);
        }
    }

    /// `held` is what the copy keeps, in bytes. Behind both bounds `copy` judges the request.
    pub(crate) fn send(
        &'static self,
        binding: u32,
        held: usize,
        policies: &Arc<PolicyRegistry>,
        slot: &mut Option<LiveMirror>,
        copy: impl FnOnce() -> Option<RequestCopy>,
    ) {
        let Ok(place) = self.places.try_acquire() else {
            return Metrics::record_copy_dropped(binding, "too_many");
        };
        let held = u32::try_from(held).unwrap_or(u32::MAX);
        let Ok(bytes) = self.bytes.try_acquire_many(held) else {
            return Metrics::record_copy_dropped(binding, "too_many_bytes");
        };
        let (Some(copy), policies) = (copy(), Arc::clone(policies)) else {
            return Metrics::record_copy_dropped(binding, "unjudged");
        };
        let (cut, cut_rx) = watch::channel(false);
        let (model, compare) = (copy.model.clone(), copy.is_stream);
        let state = PairState::default().into();
        let pair = Arc::new(MirrorPair {
            binding,
            model,
            compare,
            cut,
            state,
        });
        *slot = Some(LiveMirror(Some(Arc::clone(&pair))));
        #[expect(
            clippy::disallowed_methods,
            reason = "no answer and no shutdown waits for a copy: the task ends with its worker's answer, at the client's time limit or with the runtime"
        )]
        tokio::spawn(async move {
            let _place = place;
            if let Err(reason) = copy.run(self, &policies, bytes, pair, cut_rx).await {
                Metrics::record_copy_dropped(binding, reason);
            }
        });
    }

    async fn send_grpc(
        &self,
        placed: &Placed,
        GrpcCopy(mut req, _, timeout): GrpcCopy,
        sticky: Option<String>,
        mut bytes: SemaphorePermit<'static>,
    ) -> Result<(), &'static str> {
        let (worker, streamed) = (placed.worker(), req.stream());
        if let Some(r) = worker.dp_rank() {
            req.set_data_parallel_rank(r as i32);
        }
        let deadline = RequestDeadline::after(timeout.unwrap_or(Duration::from_secs(1800))).at();
        let replaced = || async {
            let now = || self.workers.get_by_url(worker.url());
            while now().is_some_and(|n| Arc::ptr_eq(&n, worker)) {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        };
        let dial = untraced(backend_client::get_backend_client(worker.as_ref()));
        let client = tokio::select! {
            biased;
            () = replaced() => return Err("worker_changed"),
            r = tokio::time::timeout_at(deadline, dial) => r,
        };
        let cur = |f: &dyn Fn()| self.workers.with_current_worker(worker, f);
        let mut client = match client {
            Ok(Ok(Some(c))) => (*c).clone(),
            err => {
                let code = if err.is_err() { 504 } else { 502 };
                cur(&|| worker.record_outcome(code)).ok_or("worker_changed")?;
                return Err("send_failed");
            }
        };
        let (ahead, mut load) = (placed.ahead(sticky.as_deref()), None);
        drop(sticky);
        let answered = tokio::time::timeout_at(deadline, async {
            cur(&|| ()).ok_or(None::<Option<tonic::Status>>)?;
            load = Some(placed.sent(ahead));
            let _kept = bytes.split(req.request_id().len());
            writers::Metrics::record_worker_request(worker.as_ref());
            let call = client.generate_with_cache_session(req, None, placed.take_count());
            let mut stream = untraced(call).await.map_err(|s| Some(Some(s)))?;
            drop(bytes);
            let mut ok = false;
            while let Some(item) = stream.next().await {
                let f = item.map_err(|s| Some(Some(s)))?;
                ok |= matches!(f.into_response(), proto::ProtoResponseVariant::Complete(_));
            }
            stream.mark_completed();
            ok.then_some(()).ok_or(Some(None::<tonic::Status>))
        });
        let outcome = tokio::select! {
            biased;
            () = replaced() => return Err("worker_changed"),
            answered = answered => answered,
        };
        let end = match &outcome {
            Ok(Ok(())) => Some((200, true, true)),
            Ok(Err(None)) => return Err("worker_changed"),
            Ok(Err(Some(Some(s)))) => s
                .end_status()
                .map(|(c, ok)| (c, ok, streamed || !own_err(s))),
            Ok(Err(Some(None))) => Some((500, true, true)),
            Err(_) => Some((504, false, true)),
        };
        let ch = end.filter(|e| e.2).map(|e| e.0);
        cur(&|| ch.into_iter().for_each(|c| worker.record_outcome(c))).ok_or("worker_changed")?;
        if let (Some((c, ok, _)), Some(g)) = (end, &load) {
            RequestEnd::of(g).report(c, || ok);
        }
        outcome.ok().and_then(Result::ok).ok_or("send_failed")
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
        bytes: SemaphorePermit<'static>,
        pair: Arc<MirrorPair>,
        mut cut_rx: watch::Receiver<bool>,
    ) -> Result<(), &'static str> {
        use crate::routers::http::{answer_times::AnswerTimes, stream_failure::UpstreamCut};
        // The client's key may be the live worker's; keep other headers intact for placement so
        // the copies' engine sees the same view as the live engine (including `tracestate`).
        self.headers.remove(AUTHORIZATION);
        let headers = Some(&self.headers);
        let (wire, tokens) = match self.grpc.as_deref() {
            None => (None, self.routing.tokens.as_deref()),
            Some(g) => (
                Some(g.1),
                Some(g.0.token_ids()).filter(|tokens| !tokens.is_empty()),
            ),
        };
        let inputs = PlacementInputs {
            text: self.routing.text.as_deref(),
            tokens,
            headers,
            rid_key: self.routing.rid_key.as_deref(),
            rid: self.rid.as_deref(),
            cache_namespace: self.routing.cache_namespace,
            ..PlacementInputs::default()
        };
        // Reads the worker list as it is now: a worker that turned live since the live send gets
        // no copy.
        let placed = placement::with_copy_request(
            copies.engine,
            &copies.workers,
            policies,
            (&self.model, wire),
            &inputs,
            self.stated,
            |request| match copies.engine.place(request) {
                Ok(placement) => Placed::try_from(placement).map_err(|_| "refused"),
                Err(Unplaced::Shed { emptied_by, .. }) if emptied_by == RUNTIME => {
                    Err("other_engine")
                }
                Err(Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    emptied_by,
                    ..
                }) if emptied_by != TARGET_WORKER => Err("no_worker"),
                Err(_) => Err("refused"),
            },
        )?;
        let worker = placed.worker();
        if wire.is_none() && worker.mutates_request() {
            return Err("worker_edit");
        }
        if !basic::is_tls_policy_current(worker.as_ref()) {
            return Err("stale_tls");
        }
        let key = policies
            .sticky_key(headers, inputs.rid_key)
            .map(str::to_owned);
        if let Some(mut g) = self.grpc {
            if self.rid.is_some() {
                g.0.set_request_id(suffixed_id(g.0.request_id(), uuid::Uuid::now_v7()));
            }
            drop((self.model, self.routing, self.rid, self.headers));
            drop((pair, cut_rx));
            return copies.send_grpc(&placed, *g, key, bytes).await;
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
            {
                let mut s = pair.state.lock();
                if *pair.cut.borrow() {
                    return Ok(None);
                }
                s.sent = true;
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
            while let Some(chunk) = answer.chunk().await? {
                if let Some(t) = times.as_mut().filter(|_| sse) {
                    t.read(&chunk);
                }
            }
            let end = match (ok, self.is_stream, sse) {
                (false, _, _) => ("error", None),
                (true, true, false) => ("ok", None),
                (true, s, _) => match times.and_then(AnswerTimes::ended) {
                    Some((t, w)) => ("ok", Some((s.then_some(t).flatten(), w))),
                    None => ("error", None),
                },
            };
            Ok::<_, reqwest::Error>(Some((status, end)))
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
        let status = answered.as_ref().map_or_else(|&s| s, |&(s, _)| s);
        // The worker registered anew at its URL may share the breaker: it takes no copy's outcome.
        let record = || worker.record_outcome(status.as_u16());
        let current = copies.workers.with_current_worker(worker, record);
        current.ok_or("worker_changed")?;
        placed.ended(status.as_u16(), || answered.is_ok());
        pair.state.lock().shadow = Some(answered.as_ref().map_or(("error", None), |&(_, e)| e));
        answered.map(drop).map_err(|_| "send_failed")
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/copies/tests.rs"]
pub(crate) mod tests;
