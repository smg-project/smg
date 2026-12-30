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
        CacheIndexes, EngineCaches, InProcess, Members, PlaceRequest, ShedReason, UnmetDemand,
        Unplaced, WorkerData, TARGET_WORKER,
    },
};
use smg_worker::{identity::basic, load::state::LoadReceiver, metrics::writers};
use tokio::sync::{Semaphore, SemaphorePermit};

use super::{
    attach_sized_body,
    header_utils::apply_forwarded_request_headers,
    placement::{self, PipelinePin, Placed, PlacementInputs, Stated, WireConstraint},
    request_lease::RoutingDerivatives,
    snapshot::WorkerRegistry,
};
use crate::{
    kv_events::event_monitor::KvEventMonitor,
    observability::metrics::Metrics,
    policies::{CopyTrees, PolicyRegistry},
    routers::{
        grpc::{
            backend_client, common::stages::helpers::CopyStamp, context, proto_wrapper as proto,
            utils::tonic_ext::TonicStatusExt,
        },
        http::router::untraced,
        inference_pool::{scope_of_meta, Outbound},
    },
};

const MAX_COPIES: usize = 1024;
const MAX_COPY_BYTES: usize = 64 << 20;
const RUNTIME: &str = UnmetDemand::Runtime.stage();
type GrpcReq = proto::ProtoGenerateRequest;

pub(crate) struct GrpcCopy(GrpcReq, WireConstraint, CopyStamp, Option<Duration>);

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
    pub(crate) grpc: Option<Box<GrpcCopy>>,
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
        #[expect(
            clippy::disallowed_methods,
            reason = "no answer and no shutdown waits for a copy: the task ends with its worker's answer, at the client's time limit or with the runtime"
        )]
        tokio::spawn(async move {
            let _place = place;
            if let Err(reason) = copy.run(self, &policies, bytes).await {
                Metrics::record_copy_dropped(binding, reason);
            }
        });
    }

    #[inline(never)]
    pub(crate) fn copy_grpc(
        &'static self,
        policies: &Arc<PolicyRegistry>,
        ctx: &context::RequestContext,
        plan: &context::ExecutionPlan,
        stamp: &context::AttemptStamp,
        timeout: Option<Duration>,
    ) -> Option<()> {
        let workers = ctx.state.workers.as_ref()?;
        let routing = ctx.state.routing_snapshot.as_ref()?;
        let (worker, live) = (workers.single()?, policies.engine()?);
        let model = ctx.input.model_id.as_str();
        let wire = WireConstraint::of(workers, false, PipelinePin::Any, false, false);
        let (mut ask, s) = (PlacementInputs::default(), Stated::nothing());
        let (headers, rid) = (ctx.input.headers.as_ref(), ctx.input.request_type.rid());
        (ask.headers, ask.rid) = (headers, rid);
        let f = |r: &PlaceRequest<'_>| live.copied_under(r);
        let to = (model, Some(wire));
        let b = placement::with_copy_request(live, &self.workers, policies, to, &ask, s, f)?;
        let eligible = ctx.input.message_index_map.is_none()
            && *worker.connection_mode() == basic::ConnectionMode::Grpc
            && ctx.input.request_type.copy_ok(Some(model));
        let reason = match (scope_of_meta(ctx.input.tenant_request_meta.as_ref()), plan) {
            (Some(_), _) => "inference_pool",
            (None, _) if !eligible => "unjudged",
            (None, context::ExecutionPlan::Single(proto::ProtoRequest::Generate(req))) => {
                let head = headers.into_iter().flatten();
                let head = head.map(|(k, v)| k.as_str().len() + v.len()).sum::<usize>();
                let text = routing.routing_text.as_deref();
                let held = head + text.map_or(0, str::len) + rid.map_or(0, str::len);
                let held = held + req.wire_len() + size_of_val(req.token_ids());
                self.send(b, held, policies, || {
                    let ok = !req.has_mm_inputs() && !req.has_vllm_media_refs();
                    (ok && ctx.input.request_type.copy_ok(None)).then(|| RequestCopy {
                        model: model.to_owned(),
                        route: "",
                        headers: headers.cloned().unwrap_or_default(),
                        body: Bytes::new(),
                        grpc: Some(Box::new(GrpcCopy(
                            req.clone(),
                            wire,
                            CopyStamp::of(stamp, routing),
                            timeout,
                        ))),
                        routing: RoutingDerivatives {
                            text: text.map(str::to_owned),
                            rid_key: policies.derive_rid_key(rid).map(str::to_owned),
                            cache_namespace: routing.cache_namespace,
                            ..Default::default()
                        },
                        rid: rid.map(str::to_owned),
                        stated: Stated::of_limit(routing.context_requirements.output_tokens()),
                    })
                });
                return Some(());
            }
            _ => "unjudged",
        };
        Metrics::record_copy_dropped(b, reason);
        Some(())
    }

    async fn send_grpc(
        &self,
        placed: &Placed,
        GrpcCopy(mut req, _, stamp, timeout): GrpcCopy,
        mut bytes: SemaphorePermit<'static>,
    ) -> Result<(), &'static str> {
        let worker = placed.worker();
        if !stamp.restamp(&mut req, worker) {
            return Err("refused");
        }
        let limit = timeout.unwrap_or(Duration::from_secs(1800));
        let answered = tokio::time::timeout(limit, async {
            let client = untraced(backend_client::get_backend_client(worker.as_ref())).await;
            let mut client = (*client.ok().flatten().ok_or(Some(None))?).clone();
            self.workers
                .with_current_worker(worker, || ())
                .ok_or(None::<Option<tonic::Status>>)?;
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
            ok.then_some(()).ok_or(Some(None))?;
            stream.mark_completed();
            Ok::<_, Option<Option<tonic::Status>>>(())
        });
        let replaced = async {
            let now = || self.workers.get_by_url(worker.url());
            while now().is_some_and(|n| Arc::ptr_eq(&n, worker)) {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        };
        let outcome = tokio::select! {
            answered = answered => answered,
            () = replaced => return Err("worker_changed"),
        };
        let end = match &outcome {
            Ok(Ok(())) => Some((200, true)),
            Ok(Err(None)) => return Err("worker_changed"),
            Ok(Err(Some(Some(s)))) => s.end_status(),
            Ok(Err(Some(None))) => Some((502, false)),
            Err(_) => Some((504, false)),
        };
        let record = || end.into_iter().for_each(|(c, _)| worker.record_outcome(c));
        let current = self.workers.with_current_worker(worker, record);
        current.ok_or("worker_changed")?;
        end.into_iter().for_each(|(c, ok)| placed.ended(c, || ok));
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
    ) -> Result<(), &'static str> {
        use crate::routers::http::stream_failure::UpstreamCut;
        // The client's key may be the live worker's, and the trace is the live request's.
        for left_out in [AUTHORIZATION.as_str(), "traceparent", "tracestate"] {
            self.headers.remove(left_out);
        }
        let headers = Some(&self.headers);
        let g = self.grpc.as_deref();
        let (wire, tokens) = match g {
            None => (None, self.routing.tokens.as_deref()),
            Some(g) => (Some(g.1), Some(g.0.token_ids()).filter(|t| !t.is_empty())),
        };
        let accepts = |w: &dyn basic::Worker| {
            g.is_none_or(|g| g.2 .0.met_by(w) && g.2 .1.admits(w, &self.model))
        };
        let candidate_filter = g
            .is_some_and(|g| g.2 .0.any() || !g.2 .1.binds_nobody())
            .then_some(&accepts as placement::CandidateFilter<'_>);
        let inputs = PlacementInputs {
            text: self.routing.text.as_deref(),
            tokens,
            headers,
            rid_key: self.routing.rid_key.as_deref(),
            rid: self.rid.as_deref(),
            cache_namespace: self.routing.cache_namespace,
            candidate_filter,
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
        let _load = placed.guard_keeping_end(policies.sticky_key(headers, inputs.rid_key));
        if let Some(g) = self.grpc {
            drop((self.routing, self.rid, self.headers));
            return copies.send_grpc(&placed, *g, bytes).await;
        }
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
        };
        let status = answered.unwrap_or_else(|status| status);
        // The worker registered anew at its URL may share the breaker: it takes no copy's outcome.
        let record = || worker.record_outcome(status.as_u16());
        let current = copies.workers.with_current_worker(worker, record);
        current.ok_or("worker_changed")?;
        placed.ended(status.as_u16(), || answered.is_ok());
        answered.map(drop).map_err(|_| "send_failed")
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/copies/tests.rs"]
pub(crate) mod tests;
