//! Cross-router shared utilities that every router needs and none owns.

pub(crate) mod attempt_ledger;
pub mod body_policy;
pub(crate) mod decisions;
pub use smg_external_router::header_utils;
pub(crate) mod kv_transfer;
pub(crate) mod lora;
pub use smg_external_router::{mcp_utils, openai_bridge};
pub mod overload;
pub(crate) mod pair_classes;
pub(crate) mod pair_index;
pub mod pd_admission;
pub(crate) mod pd_failure;
pub use smg_external_router::persistence_utils;
pub(crate) mod place_request;
pub(crate) mod placement;
pub mod prefill_admission;
pub(crate) mod rate_limit_cell;
pub use smg_external_router::realtime;
pub mod request_lease;
pub(crate) mod responses_compat;
pub(crate) use smg_external_router::sglang_fields;
pub use smg_external_router::{retry, sse};
pub mod snapshot;
pub mod sse_rechunk;
pub mod stream;
#[cfg(test)]
mod worker_health_tests;
pub mod worker_selection;

use openai_protocol::profile::ProviderProfile;

/// Profile a route applies for `requested` given its alias resolution (`canonical`).
/// Keeps validation's `for_model(requested)` when `canonical` is `None`, when `served`
/// reads alike (`for_model` or `for_served_model`), or when `requested` literally names
/// a vendor contract matching validation while `for_served_model(served)` selects none.
/// Otherwise falls back to `for_model(served)`.
pub(crate) fn resolved_model_profile(requested: &str, canonical: Option<&str>) -> ProviderProfile {
    let validated = ProviderProfile::for_model(requested);
    let Some(served) = canonical else {
        return validated;
    };
    let named = ProviderProfile::for_model(served);
    if named == validated {
        return validated;
    }
    let own = ProviderProfile::for_served_model(served);
    if own == validated
        || (validated.is_vendor_contract()
            && ProviderProfile::for_model_name(requested) == validated
            && !own.is_vendor_contract())
    {
        validated
    } else {
        named
    }
}

/// Body size from which upstream request bodies are sent as one-shot streams. A streamed body's
/// `try_clone()` is `None` in every layer that would otherwise hold a refcount until response
/// headers (the stale-conn resend guard, reqwest's internal retry and redirect clones), so the
/// allocation frees at upload completion, not after the whole generation on buffered upstreams.
/// The explicit Content-Length keeps h1 framing non-chunked; h2 is unaffected.
pub(crate) const STREAM_UPSTREAM_BODY_OVER: usize = 1 << 20;

/// The 1/16 + 512B slack absorbs injected fields (bootstrap, kv_transfer_params, dp ranks).
fn serialized_capacity(raw_len: usize) -> usize {
    raw_len + raw_len / 16 + 512
}

pub(crate) fn serialize_json_sized<T: serde::Serialize>(
    value: &T,
    raw_len: Option<usize>,
) -> serde_json::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(raw_len.map_or(128, serialized_capacity));
    serde_json::to_writer(&mut buf, value)?;
    Ok(buf)
}

const JSON_ANSWER_RETAINED: usize = 64 * 1024;

thread_local! {
    static JSON_ANSWER_BUFFER: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A value that does not serialize answers as axum does: a 500 with the error's text.
pub fn json_response<T: serde::Serialize>(value: &T) -> axum::response::Response {
    JSON_ANSWER_BUFFER.with(|cell| match cell.try_borrow_mut() {
        Ok(mut buffer) => {
            buffer.clear();
            let result = serde_json::to_writer(&mut *buffer, value);
            let response = json_answer(&buffer, result);
            if buffer.capacity() > JSON_ANSWER_RETAINED {
                *buffer = Vec::new();
            }
            response
        }
        Err(_) => {
            let mut buffer = Vec::new();
            let result = serde_json::to_writer(&mut buffer, value);
            json_answer(&buffer, result)
        }
    })
}

fn json_answer(body: &[u8], result: serde_json::Result<()>) -> axum::response::Response {
    use axum::{
        http::{header, HeaderValue, StatusCode},
        response::IntoResponse,
    };
    match result {
        Ok(()) => (
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            bytes::Bytes::copy_from_slice(body),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            )],
            error.to_string(),
        )
            .into_response(),
    }
}

/// Every typed `f32` goes out as the client wrote it (`serde_json::to_value` would widen `0.95` to
/// `0.949999988079071`).
pub(crate) fn request_to_value<T: serde::Serialize>(
    value: &T,
    raw_len: Option<usize>,
) -> serde_json::Result<serde_json::Value> {
    serde_json::from_slice(&serialize_json_sized(value, raw_len)?)
}

/// `Bytes::from(Vec)` keeps the Vec's capacity, so unshrunk doubling growth would be retained; the
/// threshold is double the pre-size slack so well-hinted buffers are never re-copied.
pub(crate) fn trim_serialization_slack(buf: &mut Vec<u8>) {
    if buf.capacity() > buf.len() + buf.len() / 8 + 1024 {
        buf.shrink_to_fit();
    }
}

pub(crate) fn attach_sized_body(
    builder: reqwest::RequestBuilder,
    body: bytes::Bytes,
) -> reqwest::RequestBuilder {
    let len = body.len();
    let builder = builder.header(reqwest::header::CONTENT_LENGTH, len);
    if len >= STREAM_UPSTREAM_BODY_OVER {
        builder.body(reqwest::Body::wrap_stream(futures::stream::once(
            async move { Ok::<_, std::convert::Infallible>(body) },
        )))
    } else {
        builder.body(body)
    }
}

/// Benchmark entry points to the routers' selection: regular and pair placement over one model's
/// registered workers, each run as a router runs it for a request.
#[cfg(any(test, feature = "test-util"))]
pub mod bench_support {
    use std::{hint::black_box, sync::Arc};

    use axum::http::HeaderMap;
    use smg_worker::{identity::basic::Worker, load::state::LoadReceiver};

    use super::{
        attempt_ledger::AttemptLedger,
        overload,
        placement::{
            select_pair, select_single, turn, AskedPair, Decider, OwnPlacer, PipelinePin, Placed,
            PlacedPair, PlacementInputs, RequestEnd, RequestHold, Stated, WireConstraint,
        },
        prefill_admission::hold_unbounded,
        sse::sse_channel,
    };
    use crate::{
        config::RouterConfig,
        observability::cache_trace,
        policies::{PolicyRegistry, Side},
        routers::{
            common::{
                pair_index::{PdPairIndex, PdWire},
                snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
            },
            grpc::{
                context::{LoadGuards, WorkerSelection},
                proto_wrapper::{FanoutStream, ProtoStream},
            },
            http::usage::{self, StreamUsageObserver},
        },
    };

    /// The router a bench request is placed by, HTTP or gRPC, which picks the regular pool it uses.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Route {
        Http,
        Grpc,
    }

    impl Route {
        fn pool(self) -> RoutingPool {
            match self {
                Self::Http => RoutingPool::HttpRegular,
                Self::Grpc => RoutingPool::GrpcPipelineRegular,
            }
        }

        #[inline(always)]
        fn single(
            self,
            registry: &WorkerRegistry,
            policies: &PolicyRegistry,
            model: &str,
            inputs: PlacementInputs<'_>,
        ) -> Option<Placed> {
            let (pool, stated) = (self.pool(), Stated::nothing);
            let own = OwnPlacer(policies.engine());
            if own.0.is_none() {
                return own
                    .select_single(registry, policies, model, pool, None, inputs, stated)
                    .ok();
            }
            let own = match own.decider(policies) {
                Decider::Here(own) => own,
                Decider::Controller(_) => return None,
            };
            let hold = RequestHold::default();
            let inputs = PlacementInputs {
                hold: Some(&hold),
                ..inputs
            };
            let placed = own.select_single(registry, policies, model, pool, None, inputs, stated);
            match turn(hold, policies) {
                Some(_) => None,
                None => placed.ok(),
            }
        }

        #[inline(always)]
        fn single_again(
            self,
            registry: &WorkerRegistry,
            policies: &PolicyRegistry,
            model: &str,
            wire: WireConstraint,
            inputs: PlacementInputs<'_>,
        ) -> Option<Placed> {
            let (pool, stated) = (self.pool(), Stated::nothing);
            let own = match OwnPlacer(policies.engine()).decider(policies) {
                Decider::Here(own) => own,
                Decider::Controller(_) => return None,
            };
            own.select_single(registry, policies, model, pool, Some(wire), inputs, stated)
                .ok()
        }
    }

    /// The wire a retry's retained plan was built for, as the gRPC stage keeps it with a request it
    /// may send again: a runtime and a transport, with no media reference.
    #[derive(Clone, Copy, Debug)]
    pub struct RetainedWire(WireConstraint);

    impl RetainedWire {
        /// The wire of a plan built for `worker`.
        pub fn of(worker: &dyn Worker) -> Self {
            Self(WireConstraint {
                runtime: worker.metadata().spec.runtime_type,
                connection: *worker.connection_mode(),
                requires_media_refs: false,
                pipeline: PipelinePin::Any,
                hints: false,
                detail: false,
            })
        }
    }

    /// The form of a request's end that [`route_classic_ended`] and [`route_pair_ended`] run after
    /// they place the request.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Ended {
        Passed,
        Streamed,
        Kept,
        Answer,
        Told,
        Walked,
        /// It stands among the gRPC forms so choosing it costs what they cost: a form at the list's
        /// edge is told apart by a range test, the others by a jump.
        Dispatched,
        Read,
        Watched,
        Stopped,
        Layered,
        LayeredRead,
    }

    #[inline]
    fn dispatched(worker: Placed, key: Option<&str>) -> (WorkerSelection, LoadGuards, ProtoStream) {
        let selection = black_box(WorkerSelection::Single { worker });
        let guards = LoadGuards::new(&selection, key);
        let stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()));
        let stream = match selection.single() {
            Some(worker) => stream.tracked(Arc::clone(worker), 0, false),
            None => stream,
        };
        (selection, guards, stream)
    }

    #[inline(never)]
    fn watched(stream: ProtoStream) -> ProtoStream {
        let (client, _body) = sse_channel();
        stream.until_client_gone(&client, "")
    }

    #[inline(never)]
    fn read_once(stream: &mut ProtoStream) -> bool {
        let item = futures::FutureExt::now_or_never(stream.next());
        matches!(item, Some(Some(_)))
    }

    const USAGE_ROUTE: &str = "/v1/chat/completions";
    const WHOLE_ANSWER: &[u8] = br#"{"usage":{"prompt_tokens":7,"completion_tokens":9}}"#;

    #[inline(never)]
    fn scanned(end: &RequestEnd, policies: &PolicyRegistry, asked: bool) {
        let callers = policies.callers();
        let (route, cached) = (black_box(USAGE_ROUTE), usage::CachedPart::Stated);
        let scan = StreamUsageObserver::for_stream(None, route, end, callers, cached, asked);
        if let Some(scan) = &scan {
            scan.state(end);
        }
    }

    #[inline(always)]
    fn asks_frame(streams: bool, policies: &PolicyRegistry) -> bool {
        black_box(black_box(streams) && usage::asks_frame(USAGE_ROUTE, policies.callers()))
    }

    #[inline(never)]
    fn read_answer(end: &RequestEnd, policies: &PolicyRegistry) {
        let callers = policies.callers();
        let (route, body) = (black_box(USAGE_ROUTE), black_box(WHOLE_ANSWER));
        let cached = usage::CachedPart::Stated;
        usage::read_whole(route, body, None, end, callers, Some(1), cached);
    }

    /// `None` in a build that links no allocator thread count; a free does not subtract.
    pub fn thread_allocated_bytes() -> Option<u64> {
        #[cfg(all(
            feature = "jemalloc-stats",
            not(target_env = "msvc"),
            not(target_env = "musl")
        ))]
        {
            tikv_jemalloc_ctl::thread::allocatedp::read()
                .ok()
                .map(|allocated| allocated.get())
        }
        #[cfg(not(all(
            feature = "jemalloc-stats",
            not(target_env = "msvc"),
            not(target_env = "musl")
        )))]
        {
            None
        }
    }

    fn placed_on(worker: &Arc<dyn Worker>) -> usize {
        Arc::as_ptr(worker).addr()
    }

    /// Hands the classic policies the load feed the monitor would publish.
    pub fn attach_loads(policies: &PolicyRegistry, loads: Option<LoadReceiver>) {
        policies.set_load_receiver(loads);
    }

    /// Sets a pair gateway's side policies on `policies` as the router factory sets them at the
    /// start: each side's own policy of `config`, or its main policy.
    pub fn set_pair_sides(policies: &PolicyRegistry, config: &RouterConfig) {
        let main = &config.policy;
        policies.set_side_policy(Side::Prefill, config.mode.get_prefill_policy(main));
        policies.set_side_policy(Side::Decode, config.mode.get_decode_policy(main));
    }

    /// One request's routing under the classic policies on `route`: placement, the chosen worker's
    /// overload check and its load guard; `None` when nothing is placed or the worker sheds.
    pub fn route_classic(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        route: Route,
        tokens: Option<&[u32]>,
        headers: Option<&HeaderMap>,
    ) -> Option<usize> {
        let inputs = PlacementInputs {
            tokens,
            headers,
            ..Default::default()
        };
        let worker = route.single(registry, policies, model, inputs)?;
        let shed =
            overload::shed_if_worker_overloaded(&*worker, model, registry.overload_shed_enabled());
        if shed.is_some() {
            return None;
        }
        let went = placed_on(worker.worker());
        let guard = worker.into_guard(policies.sticky_key(headers, None));
        drop(guard);
        Some(went)
    }

    /// [`route_classic`] on the regular HTTP router, which asks the controller and places by its
    /// answer when a controller decides the request.
    pub async fn route_asked(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        tokens: Option<&[u32]>,
        headers: Option<&HeaderMap>,
    ) -> Option<usize> {
        let inputs = || PlacementInputs {
            tokens,
            headers,
            ..Default::default()
        };
        let (pool, stated) = (RoutingPool::HttpRegular, Stated::nothing);
        let placed = match OwnPlacer(policies.engine()).decider(policies) {
            Decider::Here(own) => {
                own.select_single(registry, policies, model, pool, None, inputs(), stated)
            }
            Decider::Controller(asking) => {
                let ask = asking.ask(registry, model, pool, None, &inputs(), stated());
                let answer = Some(ask.await);
                let snapshot = registry.get_routing_snapshot(model);
                let inputs = inputs();
                asking.placer().select_single_of(
                    registry, policies, model, &snapshot, pool, None, inputs, stated, answer,
                )
            }
        };
        let worker = placed.ok()?;
        let shed =
            overload::shed_if_worker_overloaded(&*worker, model, registry.overload_shed_enabled());
        if shed.is_some() {
            return None;
        }
        let went = placed_on(worker.worker());
        let guard = worker.into_guard(policies.sticky_key(headers, None));
        drop(guard);
        Some(went)
    }

    /// [`route_classic`] under a candidate filter that refuses the worker whose URL ends in
    /// `-0000:9000` and takes every other.
    pub fn route_ruled(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        route: Route,
        tokens: Option<&[u32]>,
        headers: Option<&HeaderMap>,
    ) -> Option<usize> {
        let pool = route.pool();
        let but_first = |worker: &dyn Worker| !worker.url().ends_with("-0000:9000");
        let inputs = PlacementInputs {
            tokens,
            headers,
            candidate_filter: Some(&but_first),
            ..Default::default()
        };
        let worker = select_single(
            registry,
            policies,
            model,
            pool,
            None,
            inputs,
            Stated::nothing,
        )
        .ok()?;
        let shed =
            overload::shed_if_worker_overloaded(&*worker, model, registry.overload_shed_enabled());
        if shed.is_some() {
            return None;
        }
        let went = placed_on(worker.worker());
        let guard = worker.into_guard(policies.sticky_key(headers, None));
        drop(guard);
        Some(went)
    }

    /// [`route_classic`] for a request's retry, as the gRPC stage selects again for one
    /// (`WorkerSelectionStage::reselect_workers`).
    pub fn route_retried(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        route: Route,
        tokens: Option<&[u32]>,
        tried: &[String],
        wire: RetainedWire,
    ) -> Option<usize> {
        let everyone = |_: &dyn Worker| true;
        let inputs = PlacementInputs {
            tokens,
            tried,
            candidate_filter: Some(&everyone),
            ..Default::default()
        };
        let worker = route.single_again(registry, policies, model, wire.0, inputs)?;
        let shed =
            overload::shed_if_worker_overloaded(&*worker, model, registry.overload_shed_enabled());
        if shed.is_some() {
            return None;
        }
        let went = placed_on(worker.worker());
        let guard = worker.into_guard(policies.sticky_key(None, None));
        drop(guard);
        Some(went)
    }

    /// [`route_retried`] under a candidate filter that refuses the worker whose URL ends in
    /// `-0001:9000`.
    pub fn route_retried_refused(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        route: Route,
        tokens: Option<&[u32]>,
        tried: &[String],
        wire: RetainedWire,
    ) -> Option<usize> {
        let but_second = |worker: &dyn Worker| !worker.url().ends_with("-0001:9000");
        let inputs = PlacementInputs {
            tokens,
            tried,
            candidate_filter: Some(&but_second),
            ..Default::default()
        };
        let worker = route.single_again(registry, policies, model, wire.0, inputs)?;
        let shed =
            overload::shed_if_worker_overloaded(&*worker, model, registry.overload_shed_enabled());
        if shed.is_some() {
            return None;
        }
        let went = placed_on(worker.worker());
        let guard = worker.into_guard(policies.sticky_key(None, None));
        drop(guard);
        Some(went)
    }

    /// [`route_classic`] for a request that holds its prompt as text and no token ids, as a request
    /// the HTTP router did not tokenize does.
    pub fn route_text(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        route: Route,
        text: &str,
        headers: Option<&HeaderMap>,
    ) -> Option<usize> {
        let inputs = PlacementInputs {
            text: Some(text),
            headers,
            ..Default::default()
        };
        let worker = route.single(registry, policies, model, inputs)?;
        let shed =
            overload::shed_if_worker_overloaded(&*worker, model, registry.overload_shed_enabled());
        if shed.is_some() {
            return None;
        }
        let went = placed_on(worker.worker());
        let guard = worker.into_guard(policies.sticky_key(headers, None));
        drop(guard);
        Some(went)
    }

    /// One request's routing through a pair gateway's classic placement on the gRPC wire: a pair
    /// placed over the model's pair index and each side's load taken and released.
    pub fn route_pair(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        tokens: Option<&[u32]>,
    ) -> Option<usize> {
        route_pair_by(registry, policies, model, tokens, None)
    }

    /// Forced inline so [`route_pair`] passes a literal `None` and its code is unchanged.
    #[inline(always)]
    fn route_pair_by(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        tokens: Option<&[u32]>,
        answer: Option<AskedPair<'_>>,
    ) -> Option<usize> {
        let pairs = registry
            .get_routing_snapshot(model)
            .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
        let hold = RequestHold::default();
        let inputs = PlacementInputs {
            tokens,
            hold: policies.engine().map(|_| &hold),
            ..Default::default()
        };
        let pair = select_pair(
            registry,
            policies,
            model,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            answer,
        );
        if turn(hold, policies).is_some() {
            return None;
        }
        let pair = pair.ok()?;
        let went = placed_on(pair.prefill.worker());
        let key = policies.sticky_key(None, None);
        let handed_on = |pair: PlacedPair| {
            let (prefill, unsent, count) = pair.prefill.unsent();
            ((prefill, pair.decode), unsent, count)
        };
        let ((_prefill, decode), ahead) =
            hold_unbounded(pair, key, |pair| &pair.prefill, handed_on);
        let (prefill, count) = ahead.sent();
        count.count();
        let decode_guard = decode.ahead(key);
        let decode_guard = decode.sent(decode_guard);
        drop((prefill, decode_guard));
        Some(went)
    }

    /// [`route_pair`] as the HTTP pair router places a pair.
    pub fn route_pair_asked(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        tokens: Option<&[u32]>,
    ) -> Option<usize> {
        let mut asked = match OwnPlacer(policies.engine()).decider(policies) {
            Decider::Here(_) => None,
            Decider::Controller(_) => return None,
        };
        let answer = black_box(&mut asked).take();
        route_pair_by(registry, policies, model, tokens, answer)
    }

    /// [`route_classic`] followed by `end`'s form of the request's end, where [`route_classic`]
    /// drops its load guard at once.
    pub fn route_classic_ended(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        route: Route,
        tokens: Option<&[u32]>,
        headers: Option<&HeaderMap>,
        end: Ended,
    ) -> Option<usize> {
        let inputs = PlacementInputs {
            tokens,
            headers,
            ..Default::default()
        };
        let worker = route.single(registry, policies, model, inputs)?;
        let shed =
            overload::shed_if_worker_overloaded(&*worker, model, registry.overload_shed_enabled());
        if shed.is_some() {
            return None;
        }
        let went = placed_on(worker.worker());
        let key = policies.sticky_key(headers, None);
        match end {
            Ended::Passed => {
                let guard = worker.into_guard(key);
                black_box(&guard);
                drop(guard);
            }
            Ended::Streamed => {
                let guard = worker.into_guard(key);
                let keeps = asks_frame(true, policies);
                let asked = RequestEnd::of(black_box(&guard));
                if keeps || usage::end_takes(&asked, policies.callers()) {
                    scanned(&asked, policies, keeps);
                }
                let reader = black_box(asked);
                reader.report(200, || true);
                drop(reader);
                drop(guard);
            }
            Ended::Kept | Ended::Answer => {
                let guard = worker.guard_keeping_end(key);
                black_box(&guard);
                asks_frame(false, policies);
                if end == Ended::Answer {
                    if policies.callers().limits_tokens() {
                        read_answer(&RequestEnd::of(&guard), policies);
                    }
                    drop(guard);
                    black_box(&worker).ended(200, || true);
                } else {
                    drop(guard);
                    black_box(&worker);
                }
            }
            _ => {
                let (selection, guards, mut stream) = dispatched(worker, key);
                let mut held = &selection;
                black_box(&mut held);
                // Kept in memory: in a register it is set again at the head of a form's block, and
                // that form's cell would count it.
                let mut read = false;
                let read = black_box(&mut read);
                match end {
                    Ended::Told => {
                        if held.tells_end() {
                            stream.report_through(held.end(Some(&guards)));
                        }
                    }
                    Ended::Walked => stream.report_through(guards.end()),
                    Ended::Layered | Ended::LayeredRead => {
                        stream.put_report_layer(RequestEnd::default(), None);
                    }
                    _ => {}
                }
                if matches!(end, Ended::Watched | Ended::Stopped) {
                    stream = watched(stream);
                }
                if matches!(end, Ended::Read | Ended::LayeredRead) {
                    *read = read_once(&mut stream);
                }
                black_box((&guards, &stream, *read));
                if end == Ended::Stopped {
                    stream.abort_past_stop(|| (0, 0, 0));
                } else {
                    drop(stream);
                }
                drop((guards, selection));
            }
        }
        Some(went)
    }

    /// [`route_pair`] followed by `end`'s form of each side's end.
    pub fn route_pair_ended(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        tokens: Option<&[u32]>,
        end: Ended,
    ) -> Option<usize> {
        let pairs = registry
            .get_routing_snapshot(model)
            .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
        let inputs = PlacementInputs {
            tokens,
            ..Default::default()
        };
        let pair = select_pair(
            registry,
            policies,
            model,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            None,
        )
        .ok()?;
        let went = placed_on(pair.prefill.worker());
        let key = policies.sticky_key(None, None);
        let handed_on = |pair: PlacedPair| {
            let (prefill, unsent, count) = pair.prefill.unsent();
            ((prefill, pair.decode), unsent, count)
        };
        let ((_prefill, decode), ahead) =
            hold_unbounded(pair, key, |pair| &pair.prefill, handed_on);
        let (prefill, count) = ahead.sent();
        count.count();
        let decode_guard = decode.ahead(key);
        let decode_guard = decode.sent(decode_guard);
        black_box((&prefill, &decode_guard));
        match end {
            Ended::Answer => {
                asks_frame(false, policies);
                prefill.end().report(200, || true);
                let reader = RequestEnd::of(&decode_guard);
                if usage::end_takes(&reader, policies.callers()) {
                    read_answer(&reader, policies);
                }
                reader.report(200, || false);
            }
            Ended::Streamed => {
                let keeps = asks_frame(true, policies);
                prefill.end().report(200, || true);
                let asked = RequestEnd::of(&decode_guard);
                if keeps || usage::end_takes(&asked, policies.callers()) {
                    scanned(&asked, policies, keeps);
                }
                let reader = black_box(asked);
                reader.report(200, || true);
            }
            _ => {}
        }
        Some(went)
    }

    /// A benchmark cell labelled untraced is not untraced in a process with `SMG_CACHE_TRACE=1` or
    /// `SMG_CACHE_TRACE_HEADER=1`.
    pub fn process_trace_configured() -> bool {
        cache_trace::configured()
    }

    /// One model's regular pool over the gRPC pipeline and its policies.
    pub struct RegularPath {
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
        model: String,
    }

    impl RegularPath {
        /// The regular pool of `model` as `registry` holds it at each placement.
        pub fn new(
            registry: Arc<WorkerRegistry>,
            policies: Arc<PolicyRegistry>,
            model: &str,
        ) -> Self {
            Self {
                registry,
                policies,
                model: model.to_string(),
            }
        }

        /// One placement of a request carrying `tokens`, with no filter, no wire pin and no tried
        /// engine: the pool drawn from the registry and one policy pick over it.
        pub fn place(&self, tokens: Option<&[u32]>) -> Option<Arc<dyn Worker>> {
            self.select(PlacementInputs {
                tokens,
                ..Default::default()
            })
        }

        /// [`Self::place`] under a candidate filter that refuses nobody, as the gRPC pipeline hands
        /// one on a request's first attempt.
        pub fn place_filtered(&self, tokens: Option<&[u32]>) -> Option<Arc<dyn Worker>> {
            let everyone = |_: &dyn Worker| true;
            self.select(PlacementInputs {
                tokens,
                candidate_filter: Some(&everyone),
                ..Default::default()
            })
        }

        /// [`Self::place`] as the HTTP router runs a request's first attempt: under the candidate
        /// filter a new request's attempt ledger hands.
        pub fn place_first_attempt(&self, tokens: Option<&[u32]>) -> Option<Arc<dyn Worker>> {
            AttemptLedger::default().with_candidate_filter(|candidate_filter| {
                self.select(PlacementInputs {
                    tokens,
                    candidate_filter,
                    ..Default::default()
                })
            })
        }

        fn select(&self, inputs: PlacementInputs<'_>) -> Option<Arc<dyn Worker>> {
            select_single(
                &self.registry,
                &self.policies,
                &self.model,
                RoutingPool::GrpcPipelineRegular,
                None,
                inputs,
                Stated::nothing,
            )
            .ok()
            .map(Placed::into_worker)
        }
    }

    /// One model's fleet, its policies and its pair index over the gRPC wire.
    pub struct PairPath {
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
        model: String,
        pairs: Arc<PdPairIndex>,
    }

    impl PairPath {
        /// The pair index of `model` over the workers `registry` holds now.
        pub fn new(
            registry: Arc<WorkerRegistry>,
            policies: Arc<PolicyRegistry>,
            model: &str,
        ) -> Self {
            let pairs = registry
                .get_routing_snapshot(model)
                .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
            Self {
                registry,
                policies,
                model: model.to_string(),
                pairs,
            }
        }

        /// One placement of a request carrying `tokens`, with no admission window: the prefill and
        /// the decode paired with it.
        pub async fn place(
            &self,
            tokens: Option<&[u32]>,
            traced: bool,
        ) -> Option<(Arc<dyn Worker>, Arc<dyn Worker>)> {
            cache_trace::scope(traced, async {
                let inputs = PlacementInputs {
                    tokens,
                    ..Default::default()
                };
                select_pair(
                    &self.registry,
                    &self.policies,
                    &self.model,
                    &self.pairs,
                    None,
                    None,
                    inputs,
                    Stated::nothing,
                    None,
                )
                .ok()
                .map(|pair| (pair.prefill.into_worker(), pair.decode.into_worker()))
            })
            .await
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support {

    use crate::config::types::RetryConfig;

    pub(crate) fn fast_retry_config(max_retries: u32) -> RetryConfig {
        RetryConfig {
            max_retries,
            initial_backoff_ms: 1,
            max_backoff_ms: 2,
            backoff_multiplier: 1.0,
            jitter_factor: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sized_serialization_never_doubles_for_large_bodies() {
        let raw = serde_json::to_vec(&serde_json::json!({
            "text": "x".repeat(8 << 20),
            "stream": false,
        }))
        .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&raw).unwrap();

        let body = serialize_json_sized(&parsed, Some(raw.len())).unwrap();

        assert_eq!(body.len(), raw.len());
        assert_eq!(body.capacity(), serialized_capacity(raw.len()));
        assert!(body.capacity() <= body.len() + body.len() / 8 + 1024);
    }

    #[test]
    fn a_json_answer_is_the_serializer_bytes_under_the_json_content_type() {
        use axum::http::{header, StatusCode};
        let value = serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "x".repeat(600)}}],
        });
        let response = json_response(&value);
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let body =
            futures::executor::block_on(axum::body::to_bytes(response.into_body(), usize::MAX))
                .unwrap();
        assert_eq!(body, serde_json::to_vec(&value).unwrap());
    }

    #[test]
    fn a_json_answer_that_does_not_serialize_is_a_plain_text_500() {
        use axum::http::{header, StatusCode};
        let value: std::collections::BTreeMap<(u8, u8), u8> = [((1, 2), 3)].into_iter().collect();
        let response = json_response(&value);
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/plain; charset=utf-8"
        );
    }

    #[test]
    fn trim_frees_doubling_slack_but_keeps_presized_buffers() {
        let mut grown = Vec::with_capacity(8 << 20);
        grown.resize(5 << 20, b'x');
        trim_serialization_slack(&mut grown);
        assert!(grown.capacity() <= grown.len() + grown.len() / 8 + 1024);
        assert_eq!(grown.len(), 5 << 20);

        let mut sized = Vec::with_capacity(serialized_capacity(1 << 20));
        sized.resize(1 << 20, b'y');
        let capacity = sized.capacity();
        trim_serialization_slack(&mut sized);
        assert_eq!(sized.capacity(), capacity);
    }
}

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_pair_select_rows;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/resolved_profile.rs"]
mod resolved_profile;
