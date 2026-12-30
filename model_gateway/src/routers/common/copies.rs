//! The copies a binding's `shadow` asks for. A request's first send starts a task that owns all it
//! holds and sends the body once more, to a worker that an engine of the copies' own picks.

use std::{sync::Arc, time::Duration};

use axum::http::{
    header::{AUTHORIZATION, CONTENT_TYPE},
    HeaderMap, HeaderValue,
};
use bytes::Bytes;
use parking_lot::Mutex;
use smg_grand_central::{
    document::{AppliedSpec, Digest, PolicySpec},
    engine::{
        CacheIndexes, EngineCaches, InProcess, Members, ShedReason, Unplaced, WorkerData,
        TARGET_WORKER,
    },
    store::StaleGeneration,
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
    middleware::request_id::OWN_REQUEST_ID,
    observability::metrics::Metrics,
    policies::{CopyTrees, PolicyRegistry},
    routers::{http::router::untraced, inference_pool::Outbound},
};

const MAX_COPIES: usize = 1024;
const MAX_COPY_BYTES: usize = 64 << 20;

pub(crate) struct Copies {
    engine: &'static InProcess,
    workers: Arc<WorkerRegistry>,
    trees: Arc<std::sync::OnceLock<Arc<CopyTrees>>>,
    places: Semaphore,
    bytes: Semaphore,
    epoch: watch::Sender<(u64, bool)>,
    digest: Mutex<Option<Digest>>,
}

pub(crate) struct RequestCopy {
    pub(crate) model: String,
    pub(crate) route: &'static str,
    pub(crate) headers: HeaderMap,
    pub(crate) body: Bytes,
    pub(crate) routing: RoutingDerivatives,
    pub(crate) rid: Option<String>,
    pub(crate) stated: Stated,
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
        let caches = EngineCaches::of(events, Arc::clone(&trees), true);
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
            epoch: watch::channel((0, true)).0,
            digest: Mutex::new(document.digest().ok()),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.epoch.borrow().1
    }

    pub(crate) fn clear_cache(&self, worker_urls: &[String]) {
        self.engine.forget_prefixes(worker_urls);
        if let Some(t) = self.trees.get() {
            t.forget_workers(worker_urls);
        }
    }

    /// Pauses copies and swaps the copies' engine around `apply_live` when `next` changes the
    /// copies' document.
    pub(crate) fn swap(
        &self,
        next: Option<(PolicySpec, AppliedSpec)>,
        apply_live: impl FnOnce() -> Result<(), StaleGeneration>,
    ) -> Result<(), StaleGeneration> {
        let next_digest = next.as_ref().and_then(|(doc, _)| doc.digest().ok());
        let mut standing = self.digest.lock();
        if *standing == next_digest {
            return apply_live();
        }
        let was = self.epoch.borrow().1;
        self.epoch.send_modify(|s| *s = (s.0 + 1, false));
        if let Err(stale) = apply_live() {
            self.epoch.send_modify(|s| s.1 = was);
            return Err(stale);
        }
        let on = next.is_some();
        if let Some((doc, spec)) = next {
            let reads = spec.needs().sent_prefixes;
            let prev = CopyTrees::under(&self.trees, doc, reads, spec.block_size(), &self.workers);
            if self.engine.apply(spec).is_err() {
                if let Some((d, o)) = prev.zip(self.trees.get()) {
                    o.follow(d);
                }
                return Ok(());
            }
            self.workers.publish_again();
            if let Some(o) = self.trees.get() {
                o.retire();
            }
        }
        *standing = next_digest;
        self.epoch.send_modify(|s| *s = (s.0 + 1, on));
        Ok(())
    }

    /// `held` is what the copy keeps, in bytes. Behind both bounds `copy` judges the request.
    pub(crate) fn send(
        &'static self,
        binding: u32,
        held: usize,
        policies: &Arc<PolicyRegistry>,
        copy: impl FnOnce() -> Option<RequestCopy>,
    ) {
        let mut changed = self.epoch.subscribe();
        let (at, on) = *changed.borrow_and_update();
        if !on {
            return Metrics::record_copy_dropped(binding, "worker_changed");
        }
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
        #[expect(
            clippy::disallowed_methods,
            reason = "no answer and no shutdown waits for a copy: the task ends with its worker's answer, at the client's time limit or with the runtime"
        )]
        tokio::spawn(async move {
            let _place = place;
            if let Err(reason) = copy.run(self, &policies, bytes, (changed, at)).await {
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
        (mut changed, at): (watch::Receiver<(u64, bool)>, u64),
    ) -> Result<(), &'static str> {
        use crate::routers::http::stream_failure::UpstreamCut;
        if changed.borrow().0 != at {
            return Err("worker_changed");
        }
        // The client's key may be the live worker's, and the trace is the live request's.
        for left_out in [AUTHORIZATION.as_str(), "traceparent", "tracestate"] {
            self.headers.remove(left_out);
        }
        self.headers.remove(&OWN_REQUEST_ID);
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
        writers::Metrics::record_worker_request(worker.as_ref());
        placed.take_count().count();
        let answered = async {
            let mut answer = untraced(request.send()).await?;
            // A model server stops where the connection closes, so the answer is read to its end.
            while answer.chunk().await?.is_some() {}
            Ok::<_, reqwest::Error>(answer.status())
        };
        // Other labels stand on another worker object under the same URL.
        let replaced = async {
            let now = || copies.workers.get_by_url(worker.url());
            while now().is_some_and(|now| Arc::ptr_eq(&now, worker)) {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        };
        let answered = tokio::select! {
            answered = answered => answered.map_err(|error| UpstreamCut::of(&error).status()),
            () = replaced => return Err("worker_changed"),
            _ = changed.wait_for(|&(n, _)| n != at) => return Err("worker_changed"),
        };
        let status = answered.unwrap_or_else(|status| status);
        // The worker registered anew at its URL may share the breaker: it takes no copy's outcome.
        let record = || (changed.borrow().0 == at).then(|| worker.record_outcome(status.as_u16()));
        let current = copies.workers.with_current_worker(worker, record);
        current.flatten().ok_or("worker_changed")?;
        placed.ended(status.as_u16(), || answered.is_ok());
        answered.map(drop).map_err(|_| "send_failed")
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/copies/tests.rs"]
pub(crate) mod tests;
