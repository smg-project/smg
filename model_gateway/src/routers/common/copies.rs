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
    attach_sized_body,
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
    routers::{http::router::untraced, inference_pool::Outbound},
};

const MAX_COPIES: usize = 1024;
const MAX_COPY_BYTES: usize = 64 << 20;

pub(crate) type AnswerEnd = (&'static str, Option<(Option<Duration>, Duration)>);

enum PairState {
    Pending,
    Sent,
    Live(AnswerEnd),
    Gone,
}

struct MirrorPair(
    u32,
    String,
    watch::Sender<bool>,
    parking_lot::Mutex<PairState>,
);

fn emit(pair: &MirrorPair, side: &'static str, end: AnswerEnd) {
    Metrics::record_mirror_answer(&pair.1, pair.0, side, end);
}

/// Live side of one copied request. Dropping without `finish` signals that its client left.
#[must_use = "dropping LiveMirror cuts the copy as a client disconnect"]
pub(crate) struct LiveMirror(Option<Arc<MirrorPair>>);

impl LiveMirror {
    pub(crate) fn finish(mut self, end: AnswerEnd) {
        let Some(pair) = self.0.take() else { return };
        let mut state = pair.3.lock();
        match *state {
            PairState::Sent => {
                drop(state);
                emit(&pair, "live", end);
            }
            PairState::Pending => *state = PairState::Live(end),
            PairState::Gone | PairState::Live(_) => {}
        }
    }
}

impl Drop for LiveMirror {
    fn drop(&mut self) {
        if let Some(pair) = self.0.take() {
            let _ = pair.2.send(true);
            LiveMirror(Some(pair)).finish(("cut", None));
        }
    }
}

/// Tracks whether the copy has sent (`1`) or recorded (`2`); drop abandons at `0` and cuts at `1`.
struct Shadow(Arc<MirrorPair>, u8);

impl Drop for Shadow {
    fn drop(&mut self) {
        match self.1 {
            0 => *self.0 .3.lock() = PairState::Gone,
            1 => emit(&self.0, "shadow", ("cut", None)),
            _ => {}
        }
    }
}

pub(crate) struct Copies {
    engine: &'static InProcess,
    workers: Arc<WorkerRegistry>,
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
        let caches = EngineCaches::of(events, trees, false);
        let caches = caches.map(|caches| Arc::new(caches) as Arc<dyn CacheIndexes>);
        let members = Arc::clone(&workers) as Arc<dyn Members>;
        let (engine, task) = InProcess::start(spec, WorkerData::of(members, loads, caches));
        tokio::runtime::Handle::current().spawn(task);
        Self {
            engine,
            workers,
            places: Semaphore::new(MAX_COPIES),
            bytes: Semaphore::new(MAX_COPY_BYTES),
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
        let pair = MirrorPair(binding, copy.model.clone(), cut, PairState::Pending.into());
        let pair = Arc::new(pair);
        let shadow = Shadow(Arc::clone(&pair), 0);
        *slot = Some(LiveMirror(Some(pair)));
        #[expect(
            clippy::disallowed_methods,
            reason = "no answer and no shutdown waits for a copy: the task ends with its worker's answer, at the client's time limit or with the runtime"
        )]
        tokio::spawn(async move {
            let _place = place;
            if let Err(reason) = copy.run(self, &policies, bytes, shadow, cut_rx).await {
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
        mut shadow: Shadow,
        mut cut_rx: watch::Receiver<bool>,
    ) -> Result<(), &'static str> {
        use crate::routers::http::{
            answer_times::{states_failure, AnswerTimes},
            stream_failure::UpstreamCut,
        };
        // The client's key may be the live worker's, and the trace is the live request's.
        for left_out in [AUTHORIZATION.as_str(), "traceparent", "tracestate"] {
            self.headers.remove(left_out);
        }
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
        let placed = placement::with_copy_request(
            copies.engine,
            &copies.workers,
            policies,
            &self.model,
            &inputs,
            self.stated,
            |request| match copies.engine.place(request) {
                Ok(placement) => Placed::try_from(placement).map_err(|_| "refused"),
                Err(Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    emptied_by,
                    ..
                }) if emptied_by != TARGET_WORKER => Err("no_worker"),
                Err(_) => Err("refused"),
            },
        )?;
        let worker = placed.worker();
        if worker.mutates_request() {
            return Err("worker_edit");
        }
        if !basic::is_tls_policy_current(worker.as_ref()) {
            return Err("stale_tls");
        }
        let _load = placed.guard_keeping_end(policies.sticky_key(headers, inputs.rid_key));
        let outbound = Outbound::worker(worker.as_ref(), self.route);
        let request = outbound.client().post(outbound.url());
        let request = request.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        drop((self.routing, self.rid));
        let body = Held {
            body: self.body,
            _bytes: bytes,
        };
        let request = attach_sized_body(request, Bytes::from_owner(body));
        let request = apply_forwarded_request_headers(request, headers, worker.api_key());
        drop(self.headers);
        let prev = {
            let mut state = shadow.0 .3.lock();
            if *cut_rx.borrow() {
                return Ok(());
            }
            shadow.1 = 1;
            std::mem::replace(&mut *state, PairState::Sent)
        };
        if let PairState::Live(end) = prev {
            emit(&shadow.0, "live", end);
        }
        writers::Metrics::record_worker_request(worker.as_ref());
        placed.take_count().count();
        let mut times = AnswerTimes::sent_now(self.route, self.hides_first_token);
        let answered = async {
            let mut answer = untraced(request.send()).await?;
            let (status, ok) = (answer.status(), answer.status().is_success());
            let ct = answer
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok());
            let sse = ok && self.is_stream && ct.is_none_or(names_event_stream);
            let (mut body, mut keep) = (Vec::new(), ok && !self.is_stream);
            while let Some(chunk) = answer.chunk().await? {
                if let Some(t) = times.as_mut().filter(|_| sse) {
                    t.read(&chunk);
                } else if keep && body.len() + chunk.len() <= (64 << 10) {
                    body.extend_from_slice(&chunk);
                } else if keep {
                    (body, keep) = (Vec::new(), false);
                }
            }
            let end = match (ok && !(keep && states_failure(&body)), self.is_stream, sse) {
                (false, _, _) => ("error", None),
                (true, true, false) => ("ok", None),
                (true, s, _) => match times.and_then(AnswerTimes::ended) {
                    Some((t, w)) => ("ok", Some((s.then_some(t).flatten(), w))),
                    None => ("error", None),
                },
            };
            Ok::<_, reqwest::Error>((status, end))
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
            answered = answered => answered.map_err(|error| UpstreamCut::of(&error).status()),
        };
        let status = answered.as_ref().map_or_else(|&s| s, |&(s, _)| s);
        // The worker registered anew at its URL may share the breaker: it takes no copy's outcome.
        let record = || worker.record_outcome(status.as_u16());
        let current = copies.workers.with_current_worker(worker, record);
        current.ok_or("worker_changed")?;
        placed.ended(status.as_u16(), || answered.is_ok());
        shadow.1 = 2;
        let end = answered.as_ref().map_or(("error", None), |&(_, e)| e);
        emit(&shadow.0, "shadow", end);
        answered.map(drop).map_err(|_| "send_failed")
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/copies/tests.rs"]
pub(crate) mod tests;
