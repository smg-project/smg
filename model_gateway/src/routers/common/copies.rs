//! The copies a binding's `shadow` asks for. A request's first send starts a task that owns all it
//! holds and sends the body once more, to a worker that an engine of the copies' own picks. It does
//! so for each set of workers that the `shadow` copies to.

use std::{
    collections::BTreeSet,
    sync::{Arc, Weak},
    time::Duration,
};

use axum::http::{
    header::{AUTHORIZATION, CONTENT_TYPE},
    HeaderMap, HeaderValue,
};
use bytes::Bytes;
use dashmap::DashMap;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        CacheIndexes, EngineCaches, InProcess, Members, ShedReason, Unplaced, WorkerData,
        TARGET_WORKER,
    },
};
use smg_worker::{
    identity::{
        basic::{self, Worker},
        endpoint::Endpoint,
    },
    load::state::LoadReceiver,
    metrics::writers,
};
use tokio::sync::{watch, OnceCell, Semaphore, SemaphorePermit};
use tracing::info;
use xxhash_rust::xxh3::xxh3_64;

use super::{
    attach_sized_body,
    header_utils::apply_forwarded_request_headers,
    placement::{self, Placed, PlacementInputs, Stated},
    request_lease::RoutingDerivatives,
    snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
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

#[derive(Default)]
struct PairState {
    sent: bool,
    live: Option<AnswerEnd>,
    shadow: Option<AnswerEnd>,
}

struct MirrorPair {
    binding: u32,
    set: &'static CopySet,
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
        let of = (self.binding, &*self.set.name);
        Metrics::record_mirror_answer(&self.model, of, "live", live);
        Metrics::record_mirror_answer(&self.model, of, "shadow", shadow);
    }
}

/// Live side of a request's copies. Dropping without `finish` signals that its client left.
#[must_use = "dropping LiveMirror cuts the copies as a client disconnect"]
pub(crate) struct LiveMirror(Vec<Arc<MirrorPair>>);

impl LiveMirror {
    pub(crate) fn finish(mut self, end: AnswerEnd) {
        for pair in self.0.drain(..) {
            pair.state.lock().live = Some(end);
        }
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
    engine: OnceCell<Option<&'static InProcess>>,
    places: Semaphore,
    bytes: Semaphore,
}

impl CopySet {
    pub(crate) fn dropped(&self, binding: u32, reason: &'static str) {
        Metrics::record_copy_dropped((binding, &self.name), reason);
    }
}

pub(crate) type CopySpecs = Box<dyn Fn(&PolicySpec) -> Option<AppliedSpec> + Send + Sync>;

pub(crate) struct Copies {
    engine: Box<dyn Fn() -> Option<&'static InProcess> + Send + Sync>,
    workers: Arc<WorkerRegistry>,
    /// A set stands as long as the process, as its engine does: its workers can come back.
    sets: DashMap<Arc<str>, &'static CopySet>,
    /// By model, the live workers whose every request is copied.
    followed: DashMap<String, Followed>,
}

/// Holds for the list of live workers that it was picked from, and for one count.
struct Followed {
    list: Weak<ModelWorkerSnapshot>,
    count: u32,
    urls: Vec<String>,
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
        let engine = move || {
            let (spec, trees) = (specs(&document)?, Arc::default());
            if spec.needs().sent_prefixes {
                CopyTrees::lend(&trees, &document, spec.block_size(), &all);
            }
            let caches = EngineCaches::of(events.clone(), trees, false);
            let caches = caches.map(|caches| Arc::new(caches) as Arc<dyn CacheIndexes>);
            let members = Arc::clone(&all) as Arc<dyn Members>;
            let data = WorkerData::of(members, loads.clone(), caches);
            let (engine, task) = InProcess::start(spec, data);
            tokio::runtime::Handle::current().spawn(task);
            Some(engine)
        };
        let copies = Self {
            engine: Box::new(engine),
            workers,
            sets: DashMap::new(),
            followed: DashMap::new(),
        };
        if by_labels {
            let _ = copies.set(Arc::default()).engine.set((copies.engine)());
        }
        copies
    }

    fn set(&self, name: Arc<str>) -> &'static CopySet {
        *self.sets.entry(Arc::clone(&name)).or_insert_with(|| {
            Box::leak(Box::new(CopySet {
                name,
                engine: OnceCell::new(),
                places: Semaphore::new(MAX_COPIES),
                bytes: Semaphore::new(MAX_COPY_BYTES),
            }))
        })
    }

    fn list(&self, set: &CopySet, model: &str) -> Option<Arc<ModelWorkerSnapshot>> {
        if set.name.is_empty() {
            return Some(self.workers.get_routing_snapshot(model));
        }
        let mut sets = self.workers.shadow_sets(model).into_iter();
        let (_, list) = sets.find(|(name, _)| *name == set.name)?;
        list.fill_hash_ring(None);
        Some(list)
    }

    /// The sets that get a copy: the one that the `shadow` names by `labels`, or each set of
    /// `model`'s shadow workers.
    pub(crate) fn sets(&self, by_labels: bool, model: &str) -> Vec<&'static CopySet> {
        if by_labels {
            return vec![self.set(Arc::default())];
        }
        let sets = self.workers.shadow_sets(model).into_iter();
        sets.map(|(name, _)| self.set(name)).collect()
    }

    /// Whether `worker` is one of the first `count` live workers of `model` in the order that a hash
    /// of their addresses gives. The ranks of one address are one worker.
    pub(crate) fn follows(
        &self,
        count: u32,
        model: &str,
        live: &Arc<ModelWorkerSnapshot>,
        worker: &dyn Worker,
    ) -> bool {
        let has = |urls: &[String]| urls.iter().any(|url| url == worker.base_url());
        if let Some(known) = self.followed.get(model) {
            if known.count == count && std::ptr::eq(known.list.as_ptr(), Arc::as_ptr(live)) {
                return has(&known.urls);
            }
        }
        let peers = live.pool(RoutingPool::HttpRegular).iter();
        let ranked = peers.map(|own| (xxh3_64(own.base_url().as_bytes()), own.base_url()));
        let ranked: BTreeSet<_> = ranked.collect();
        let first = ranked.into_iter().take(count as usize);
        let urls: Vec<_> = first.map(|(_, url)| url.to_owned()).collect();
        let (follows, list) = (has(&urls), Arc::downgrade(live));
        let shown = urls.clone();
        let own = Followed { list, count, urls };
        let before = self.followed.insert(model.to_owned(), own);
        if before.is_none_or(|before| before.urls != shown) {
            let shown: Vec<_> = shown
                .iter()
                .map(|url| Endpoint::redacted_url(url))
                .collect();
            info!("The `shadow` of {model} follows these live workers: {shown:?}");
        }
        follows
    }

    /// `held` is what one copy keeps, in bytes. Behind a set's bounds `copy` judges the request.
    pub(crate) fn send(
        &'static self,
        sets: Vec<&'static CopySet>,
        binding: u32,
        held: usize,
        policies: &Arc<PolicyRegistry>,
        slot: &mut Option<LiveMirror>,
        copy: impl Fn() -> Option<RequestCopy>,
    ) {
        let held = u32::try_from(held).unwrap_or(u32::MAX);
        let mut pairs = Vec::new();
        for set in sets {
            match self.send_to(set, binding, held, policies, &copy) {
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
        policies: &Arc<PolicyRegistry>,
        copy: impl Fn() -> Option<RequestCopy>,
    ) -> Result<Arc<MirrorPair>, &'static str> {
        let place = set.places.try_acquire().map_err(|_| "too_many")?;
        let bytes = set.bytes.try_acquire_many(held);
        let bytes = bytes.map_err(|_| "too_many_bytes")?;
        let (copy, policies) = (copy().ok_or("unjudged")?, Arc::clone(policies));
        let (cut, cut_rx) = watch::channel(false);
        let (model, compare) = (copy.model.clone(), copy.is_stream);
        let state = PairState::default().into();
        let pair = Arc::new(MirrorPair {
            binding,
            set,
            model,
            compare,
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
            if let Err(reason) = copy.run(self, &policies, bytes, own, cut_rx).await {
                set.dropped(binding, reason);
            }
        });
        Ok(pair)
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
        // The client's key may be the live worker's, and the trace is the live request's.
        for left_out in [AUTHORIZATION.as_str(), "traceparent", "tracestate"] {
            self.headers.remove(left_out);
        }
        // A start takes the thread for a while, and live requests run on this one.
        let start = || async { tokio::task::spawn_blocking(|| (copies.engine)()).await };
        let start = || async { start().await.ok().flatten() };
        let engine = pair.set.engine.get_or_init(start).await.ok_or("refused")?;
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
        let list = copies.list(pair.set, &self.model).ok_or("no_worker")?;
        let placed = placement::with_copy_request(
            engine,
            &list,
            policies,
            &self.model,
            &inputs,
            self.stated,
            |request| match engine.place(request) {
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
        let key = policies
            .sticky_key(headers, inputs.rid_key)
            .map(str::to_owned);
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
