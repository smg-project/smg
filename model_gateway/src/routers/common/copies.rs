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
        CacheIndexes, EngineCaches, InProcess, Members, ShedReason, Unplaced, WorkerData,
        TARGET_WORKER,
    },
};
use smg_worker::{identity::basic, load::state::LoadReceiver, metrics::writers};
use tokio::sync::{watch, Semaphore, SemaphorePermit};

use super::{
    header_utils::apply_forwarded_request_headers,
    placement::{self, Placed, PlacementInputs, Stated},
    request_lease::RoutingDerivatives,
    snapshot::WorkerRegistry,
};
use crate::{
    kv_events::event_monitor::KvEventMonitor,
    middleware::sse_keepalive::names_event_stream,
    observability::metrics::Metrics,
    policies::{CopyTrees, PolicyRegistry},
    routers::{http::router::CopyDispatch, inference_pool::Outbound},
};

const MAX_COPIES: usize = 1024;
const MAX_COPY_BYTES: usize = 64 << 20;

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
        let inputs = PlacementInputs {
            text: self.routing.text.as_deref(),
            tokens: self.routing.tokens.as_deref(),
            headers,
            rid_key: self.routing.rid_key.as_deref(),
            rid: self.rid.as_deref(),
            cache_namespace: self.routing.cache_namespace,
            ..PlacementInputs::default()
        };
        // Reads the worker list as it is now: a worker that turned live since the live send gets
        // no copy.
        let dispatch = placement::with_copy_request(
            copies.engine,
            &copies.workers,
            policies,
            &self.model,
            &inputs,
            self.stated,
            |request, snapshot| match copies.engine.place(request) {
                Ok(placement) => CopyDispatch::bind(
                    snapshot,
                    Placed::try_from(placement).map_err(|_| "refused")?,
                ),
                Err(Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    emptied_by,
                    ..
                }) if emptied_by != TARGET_WORKER => Err("no_worker"),
                Err(_) => Err("refused"),
            },
        )?;
        let placed = dispatch.placed();
        let worker = placed.worker();
        if worker.mutates_request() {
            return Err("worker_edit");
        }
        if !basic::is_tls_policy_current(worker.as_ref()) {
            return Err("stale_tls");
        }
        let key = policies
            .sticky_key(headers, inputs.rid_key)
            .map(str::to_owned);
        drop((self.routing, self.rid));
        let outbound = Outbound::worker(worker.as_ref(), self.route);
        let request = outbound.client().post(outbound.url());
        let request = request.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let body = Held {
            body: self.body,
            _bytes: bytes,
        };
        // The trace is the live request's: strip it only after placement, before forwarding.
        for left_out in ["traceparent", "tracestate"] {
            self.headers.remove(left_out);
        }
        let request =
            apply_forwarded_request_headers(request, Some(&self.headers), worker.api_key());
        drop(self.headers);
        let send = dispatch.prepare(request, body)?;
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
            let mut answer = send.await?;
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
