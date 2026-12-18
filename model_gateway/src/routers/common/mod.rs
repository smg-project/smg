//! Cross-router shared utilities.
//!
//! This module collects helpers that every router (HTTP, gRPC,
//! OpenAI, Anthropic, Gemini, etc.) needs but no individual router
//! owns. Putting them here keeps `routers/mod.rs` focused on the
//! `RouterTrait` definition and the per-protocol submodules.
//!
//! Submodules:
//! - [`body_policy`] — per-family [`body_policy::BodyPolicy`] capability,
//!   the per-request buffer-vs-stream decision matrix and its counter
//!   vocabulary
//! - [`header_utils`] — request header parsing helpers
//!   (`extract_routing_key`, `extract_target_worker`, etc.)
//! - [`mcp_utils`] — Model Context Protocol tool-call orchestration
//! - [`persistence_utils`] — response/conversation persistence
//!   helpers shared across the chat / responses / messages routes
//! - [`realtime`] — Realtime API transport (WS/WebRTC/REST relay +
//!   session registry) shared by the OpenAI and HTTP routers
//! - [`overload`] — shed responses for the absolute worker-overload
//!   guard, shared by the HTTP and gRPC selection paths
//! - `pair_classes` — a pair index's partner lists as Grand Central
//!   reads them: a class on each worker and the table of classes that pair
//! - `pair_index` — the prefill and decode workers that may pair, decided
//!   once for a membership generation and read by every placement
//! - [`pd_admission`] — the disaggregated dispatch's admission gate: never
//!   post more bootstrap rooms to a pair than its decode engine can admit
//! - `pd_failure` — the one vocabulary a prefill or decode side's failure is
//!   named by (the side, the phase, the failure's own status), the HTTP and
//!   gRPC prefill-decode paths' answers built from it
//! - `placement` — policy-driven worker placement over the routing
//!   pools (single worker and prefill/decode pairs), the one sequence the
//!   HTTP and gRPC families used to each carry a copy of
//! - [`worker_selection`] — per-request worker-selection helpers used
//!   by every routing path (regular, PD, fallback, external provider)
//! - `test_support` (test builds only) — the fast retry policy the HTTP
//!   and gRPC routers' tests retry under
//! - `bench_support` (test builds and the `test-util` feature) — the
//!   regular and the pair selection over a registered fleet, for a
//!   benchmark of each path
//! - `attempt_ledger` — one request's bookkeeping across its retry
//!   attempts: the circuit breaker charged once per request per worker,
//!   and a worker's definitive answer never replayed on it
//! - `rate_limit_cell` — one logical request's tenant rate-limit
//!   reservation: reserved once before any dispatch, then settled, handed
//!   to a streaming body, or closed unsettled
//! - [`request_lease`] — dispatch-phase owner of a request's parsed
//!   body, routing derivatives and serialized upstream bytes, with a
//!   retry-aware release point
//! - [`retry`] — generic async retry executor + backoff calculator,
//!   used by every router for transport-level retries. Has zero
//!   coupling to the `Worker` trait — it lived in `worker/` for
//!   historical reasons before this extraction.
//! - [`sglang_fields`] — the engine-specific request fields the HTTP proxy
//!   strips at their defaults and the provider transformers drop outright
//! - [`snapshot`] — the gateway's value of a membership generation (the
//!   routing pools, the pairs, the window floors and the labels kept with
//!   the members), and the registry and the load monitor named over it
//! - [`sse`] — shared SSE codec (encoder + decoder) for streaming
//!   responses to clients and parsing upstream SSE byte streams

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

/// The profile of the model a request reaches: `canonical_model` is the served
/// id the router resolved `requested` to, `None` when the name is no alias.
/// The served model is read under its own name
/// ([`ProviderProfile::for_served_model`]), so an alias that only a worker's
/// model card declares reads as the model it serves, and a name a worker
/// really serves is not read as a configured alias it shadows. An alias of a
/// served model whose name selects no profile (`deepseek-v4-pro` on
/// `/models/DeepSeek-V4-Pro-FP8`) is read as its own name.
pub(crate) fn resolved_model_profile(
    requested: &str,
    canonical_model: Option<&str>,
) -> ProviderProfile {
    match canonical_model {
        // When `requested` resolved to another model, fall back to its own
        // name rather than any served contract recorded under `requested`.
        Some(served) => match ProviderProfile::for_served_model(served) {
            ProviderProfile::Generic => ProviderProfile::for_model_name(requested),
            profile => profile,
        },
        None => ProviderProfile::for_served_model(requested),
    }
}

/// Threshold above which upstream request bodies are sent as one-shot
/// streams. A streamed body's `try_clone()` is `None` in every layer that
/// would otherwise hold a refcount until response headers (the stale-conn
/// resend guard, reqwest's internal retry and redirect clones), so the
/// allocation frees at upload completion instead of living for the whole
/// generation on buffered upstreams. The explicit Content-Length keeps h1
/// framing non-chunked; h2 is unaffected.
pub(crate) const STREAM_UPSTREAM_BODY_OVER: usize = 1 << 20;

/// Buffer capacity for reserializing a parsed request of `raw_len` incoming
/// bytes: the round trip stays close to raw size, and the 1/16 + 512B slack
/// absorbs injected fields (bootstrap, kv_transfer_params, dp ranks).
fn serialized_capacity(raw_len: usize) -> usize {
    raw_len + raw_len / 16 + 512
}

/// `serde_json::to_vec` into a buffer pre-sized from the raw request length,
/// avoiding doubling growth (and its final huge memcpy) for large bodies.
pub(crate) fn serialize_json_sized<T: serde::Serialize>(
    value: &T,
    raw_len: Option<usize>,
) -> serde_json::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(raw_len.map_or(128, serialized_capacity));
    serde_json::to_writer(&mut buf, value)?;
    Ok(buf)
}

/// The capacity a thread's JSON answer buffer keeps between answers: a chat
/// completion, a Messages answer or a JSON-schema answer of a few hundred
/// bytes fits it many times over; the buffer a larger answer grew goes with
/// that answer.
const JSON_ANSWER_RETAINED: usize = 64 * 1024;

thread_local! {
    /// The buffer a thread's typed JSON answers are serialized into.
    static JSON_ANSWER_BUFFER: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A typed answer as a JSON response: serialized once into the thread's
/// buffer (serde's own sink, one `extend_from_slice` per write) and copied
/// once into a body of exactly its size, with the `application/json`
/// content type. That is one allocation per answer: a buffer sized per
/// answer and handed to the body by refcount cost two, the buffer and the
/// shared header `Bytes::from` boxes for a buffer with spare capacity, and
/// grew again for a body past its size. `axum::Json` writes the same bytes
/// through `BytesMut::with_capacity(128).writer()`: the `bytes` writer
/// adapter slices every write to the buffer's remaining room before it
/// appends, which prices the one-byte JSON tokens (2.5 % of a chat
/// request's user instructions on the mock bed), and the 128-byte start
/// reallocates and copies a 700-byte body three times. A value that does
/// not serialize answers as axum does: a 500 with the error's text.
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
        // A serializer that answers while this thread's buffer is borrowed
        // (none does today): a buffer of this answer's own.
        Err(_) => {
            let mut buffer = Vec::new();
            let result = serde_json::to_writer(&mut buffer, value);
            json_answer(&buffer, result)
        }
    })
}

/// The response of a serialized answer, compiled once for every `T`.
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

/// A typed request as a `Value`, for the forwarding paths that edit it:
/// `openai_protocol::common::to_value_exact` with the buffer pre-sized from
/// the raw request length. Every typed `f32` goes out as the client wrote
/// it (`serde_json::to_value` would widen `0.95` to `0.949999988079071`).
pub(crate) fn request_to_value<T: serde::Serialize>(
    value: &T,
    raw_len: Option<usize>,
) -> serde_json::Result<serde_json::Value> {
    serde_json::from_slice(&serialize_json_sized(value, raw_len)?)
}

/// `Bytes::from(Vec)` keeps the Vec's capacity, so unshrunk doubling growth
/// (up to 2x len) would be retained for the buffer's whole lifetime; trade
/// one bounded memcpy to free it. The threshold is double the intended
/// pre-size slack so well-hinted buffers are never re-copied.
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

/// What a benchmark needs of the routers' selection: the regular placement
/// over one model's registered pool and the default pair selection over its
/// registered prefill-decode fleet, each as a router runs it for a request,
/// and whether the process captures every request's cache trace.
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

    /// The route a request is placed on: the pool its router places over.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Route {
        /// The regular HTTP router.
        Http,
        /// The gRPC pipeline's regular selection stage.
        Grpc,
    }

    impl Route {
        /// The pool the route's router places a single request over.
        fn pool(self) -> RoutingPool {
            match self {
                Self::Http => RoutingPool::HttpRegular,
                Self::Grpc => RoutingPool::GrpcPipelineRegular,
            }
        }

        /// A single placement as the route's router makes it. Each router
        /// reads the engine once and, under an engine alone, who decides
        /// the request ([`OwnPlacer::decider`]). It places by the gateway's
        /// own placer where no controller does: a bench's registry is under
        /// none. The gRPC stage reads a snapshot itself and places over it
        /// by the same placer. Under an engine each router lends its hold
        /// for an admission of the spec ([`RequestHold`]) and reads it
        /// behind the answer: a bench's request waits for no turn.
        ///
        /// So the bench tells its two routes apart by their pools alone, and
        /// no cell counts a test of the bench's own.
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

        /// A retry's single placement as the gRPC stage makes it where it
        /// selects again (`WorkerSelectionStage::reselect_workers`): pinned
        /// to `wire`, the wire of the request's retained plan, and placed by
        /// the gateway's own placer where no controller decides. That stage
        /// lends a retry no hold, so none is lent or read here. A function
        /// of its own, so that a first attempt runs the code it ran before
        /// this one.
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

    /// The wire a retry's retained plan was built for, as the gRPC stage
    /// keeps it with a request it may send again: a runtime and a transport,
    /// with no media reference. A bench makes one of a worker of its fleet,
    /// once, and hands it to each retry ([`route_retried`]).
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

    /// What a bench route does with its request's end where its route tells
    /// that end ([`route_classic_ended`], [`route_pair_ended`]). A form that
    /// reports is counted against the form named with it, which holds the
    /// guard or the answer as it does and reports nothing: the difference
    /// is the report alone. Each shows what it holds to an opaque reader,
    /// as a route hands it to another function or task. A pair route
    /// tells each side through that side's own guard and keeps no answer:
    /// both of its reporting forms are counted against [`Self::Passed`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Ended {
        /// The guard is shown to an opaque reader and nobody reports: what
        /// [`Self::Streamed`] is counted against.
        Passed,
        /// A streamed answer: its route asks the guard a handle on the
        /// request's end, and the stream's reader reports through it while
        /// the guard stands. The route first asks the handle whether the
        /// stream is scanned for its usage, on the handle as it made it and
        /// ahead of the handle's move to the reader. The reader states what
        /// the scan reported. An empty handle asks for no scan, and so does
        /// a spec that limits no tokens. On a pair route that reader is the
        /// decode's, and the prefill is told through its guard. Where it
        /// wrote the stream's body the route asked whether the worker is
        /// asked for its usage frame: a stream so asked is scanned too.
        Streamed,
        /// The route keeps its answer past the guard and nobody reports:
        /// what [`Self::Answer`] is counted against.
        Kept,
        /// An answer read whole: the route keeps its answer and reports
        /// through it. Behind its guard it asks whether the answer's usage
        /// is read for the request's end: the callers' word first, and the
        /// guard's handle under a spec that limits tokens alone. A spec
        /// that limits none reads nothing and asks the guard nothing. A
        /// pair route tells each side through its guard, and asks the
        /// handle its decode's report goes through.
        Answer,
        /// The gRPC execution stage's steps behind a placement, and what the
        /// stage's plan does behind a dispatch that answered: it asks the
        /// selection whether the request tells its end, the answer's word,
        /// and behind a yes asks its guards the handle and hands it to the
        /// request's stream. A classic request pays that test, and its
        /// stream is left as it is.
        Told,
        /// The same with the guards asked whatever the answer's word says:
        /// the walk a request Grand Central placed makes, counted here
        /// on a classic guard.
        Walked,
        /// The stage's steps with nobody asking: the selection keeps the
        /// answer, the attempt's guards are made from it and a tracked
        /// stream stands for the call's. What the gRPC forms are counted
        /// against. It stands among them in this list, so that the choice
        /// among the forms costs it what it costs them: a form at the
        /// list's edge is told apart by a range test, the others by a jump.
        Dispatched,
        /// The same as [`Self::Dispatched`], and the stream is read once, to
        /// its end: one walk of a classic request's stream through its
        /// layers, where no layer of Grand Central's lies.
        Read,
        /// The same as [`Self::Dispatched`], and the stream is watched for
        /// a client, as a streaming reader's stream is. What
        /// [`Self::Stopped`] is counted against.
        Watched,
        /// The same as [`Self::Watched`], and the stream is let go as a
        /// reader lets it go at its own stop: asked for the layer that
        /// tells its end, which a classic request's stream has not.
        Stopped,
        /// The same as [`Self::Dispatched`], and the stream takes the layer
        /// that tells its end, as under a policy document one of whose
        /// stages takes an end. The handle in it is empty: the report itself
        /// is not in this count.
        Layered,
        /// The same as [`Self::Layered`], and the stream is read once, to
        /// its end, through the layer. Counted against [`Self::Layered`],
        /// and less what [`Self::Read`] pays, it is what the layer costs a
        /// read.
        LayeredRead,
    }

    /// The gRPC execution stage's steps behind a placement: the selection
    /// that keeps the answer, the attempt's guards made from it, and a
    /// stream that stands for the call's, tracked on its worker as the
    /// stage tracks it.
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

    /// `stream` watched for a client whose channel is made here, out of
    /// line: the two forms that watch run the same code for it.
    #[inline(never)]
    fn watched(stream: ProtoStream) -> ProtoStream {
        let (client, _body) = sse_channel();
        stream.until_client_gone(&client, "")
    }

    /// One read of `stream`, out of line, so that both executables of a
    /// count run the same code around the read: whether it handed an item.
    #[inline(never)]
    fn read_once(stream: &mut ProtoStream) -> bool {
        let item = futures::FutureExt::now_or_never(stream.next());
        matches!(item, Some(Some(_)))
    }

    /// The route and the whole answer that the forms of an HTTP route's end
    /// read for its usage: a chat answer that states both counts.
    const USAGE_ROUTE: &str = "/v1/chat/completions";
    const WHOLE_ANSWER: &[u8] = br#"{"usage":{"prompt_tokens":7,"completion_tokens":9}}"#;

    /// A stream's scan for its request's end, on a stream no tenant's
    /// observer reads, behind the route's test of the handle as it made it
    /// ([`usage::end_takes`]): whether the handle is full, and under a full
    /// handle whether the spec in force limits tokens. Out of line: the
    /// route builds the scan's arguments here, and the scan states what it
    /// reported, so a request that owes no report of use runs no row of a
    /// scan, not the room for one. The bench passes no frame, so a scan
    /// states nothing here: the form counts the asking. The form's report
    /// follows where it stood before a stream was scanned. `asked` is the
    /// route's word that it asked the stream's worker for its usage frame
    /// ([`asks_frame`]): such a stream is scanned whoever reads.
    #[inline(never)]
    fn scanned(end: &RequestEnd, policies: &PolicyRegistry, asked: bool) {
        let callers = policies.callers();
        let (route, cached) = (black_box(USAGE_ROUTE), usage::CachedPart::Stated);
        let scan = StreamUsageObserver::for_stream(None, route, end, callers, cached, asked);
        if let Some(scan) = &scan {
            scan.state(end);
        }
    }

    /// The test a route makes where it writes a request's body for its
    /// worker. A request that streams asks the callers' word whether its
    /// worker is asked for the usage frame ([`usage::asks_frame`]), and any
    /// other pays the test of its stream word. The stream word and the
    /// answer are each shown to an opaque reader: a route reads the first
    /// of its request and keeps the second for the stream's relay. The
    /// route is the bench's own, so its compare is settled at the build: a
    /// route makes it under a spec that limits tokens alone. The bench
    /// writes no body, so no worker is asked here: the form counts the
    /// asking.
    #[inline(always)]
    fn asks_frame(streams: bool, policies: &PolicyRegistry) -> bool {
        black_box(black_box(streams) && usage::asks_frame(USAGE_ROUTE, policies.callers()))
    }

    /// A whole answer read for its request's end, behind the route's tests
    /// and out of line: the reading's arguments are built here, the route
    /// and the body shown to an opaque reader, so a request that owes no
    /// report of use builds none.
    #[inline(never)]
    fn read_answer(end: &RequestEnd, policies: &PolicyRegistry) {
        let callers = policies.callers();
        let (route, body) = (black_box(USAGE_ROUTE), black_box(WHOLE_ANSWER));
        let cached = usage::CachedPart::Stated;
        usage::read_whole(route, body, None, end, callers, Some(1), cached);
    }

    /// Bytes the calling thread has allocated since it started, by the
    /// allocator's own count of the thread: a free does not subtract.
    /// `None` in a build that links no such count.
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

    /// The worker a route placed a request on, as a number a bench compares
    /// with another request's: the place of the worker's object in memory,
    /// which stands for as long as the worker is registered. Nothing else is
    /// read of it.
    fn placed_on(worker: &Arc<dyn Worker>) -> usize {
        Arc::as_ptr(worker).addr()
    }

    /// Hands the classic policies the load feed the monitor would publish.
    pub fn attach_loads(policies: &PolicyRegistry, loads: Option<LoadReceiver>) {
        policies.set_load_receiver(loads);
    }

    /// Sets a pair gateway's side policies on `policies` as the router
    /// factory sets them at the start: each side's own policy of `config`,
    /// or its main policy.
    pub fn set_pair_sides(policies: &PolicyRegistry, config: &RouterConfig) {
        let main = &config.policy;
        policies.set_side_policy(Side::Prefill, config.mode.get_prefill_policy(main));
        policies.set_side_policy(Side::Decode, config.mode.get_decode_policy(main));
    }

    /// One request's routing under the classic policies on `route`: the
    /// placement over the route's own pool, the dispatch-time read of the
    /// chosen worker's overload veto, and the worker's load guard from the
    /// send to the request's end, whose drop tells the model's policy.
    /// `headers` are the request's, where it carries any: a routing key is
    /// read from them as a router reads it, for the placement and for the
    /// load guard. The worker the request went to (`placed_on`), and
    /// `None` where it had no worker.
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

    /// [`route_classic`] on the regular HTTP router of a gateway under a
    /// controller's address. The route reads who decides the request, asks
    /// the controller, waits for its answer and places the request by it:
    /// the two halves that router takes around its wait (`Asking::ask`,
    /// then the selection of the asking's own placer over the snapshot as
    /// it stands behind the wait, `Asking::placer` and
    /// `OwnPlacer::select_single_of`, with the answer). Where no
    /// controller decides, the gateway's own placer places the request. A
    /// function of its own, so that every other cell runs the code it ran
    /// before this one.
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

    /// [`route_classic`] for a request whose route states a rule of its own
    /// (`PlacementInputs::candidate_filter`): one that refuses the fleet's
    /// first worker and takes every other. A function of its own, so that
    /// a request with no rule runs the code it ran before this one.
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

    /// [`route_classic`] for a request's retry, as the gRPC stage selects
    /// again for one (`WorkerSelectionStage::reselect_workers`). Its first
    /// attempt went to the engines `tried` names
    /// (`PlacementInputs::tried`). Its selection is pinned to `wire`, the
    /// wire of its retained plan, and states a rule of its stage
    /// (`PlacementInputs::candidate_filter`): here one that takes every
    /// worker and costs nothing itself. A function of its own, so that a
    /// first attempt runs the code it ran before this one.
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

    /// [`route_retried`] under a rule that refuses one worker: the fleet's
    /// second, the first in the fleet's order that the retry did not try. A
    /// selection in that order would land on that worker. The classic path
    /// narrows its list by the rule ahead of its policy, and the engine is
    /// handed the rule, which refuses the worker it names first. A function
    /// of its own, so that a retry whose rule takes every worker runs the
    /// code it ran before this one.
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

    /// [`route_classic`] for a request that holds its prompt as text and no
    /// token ids, as a request the HTTP router did not tokenize does. A
    /// function of its own, so that a request of token ids runs the code it
    /// ran before this one.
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

    /// One request's routing through a pair gateway's classic placement
    /// on the gRPC wire: the pair index of the model's snapshot, the pair
    /// placed over it by the registry's two side policies, and each side's
    /// load guard from the send to the request's end. The prefill worker
    /// the request went to (`placed_on`), and `None` where it had no
    /// pair.
    pub fn route_pair(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model: &str,
        tokens: Option<&[u32]>,
    ) -> Option<usize> {
        route_pair_by(registry, policies, model, tokens, None)
    }

    /// The body of [`route_pair`], handed the controller's answer where the
    /// route holds one for the pair. Laid by force into each front: a pair
    /// of [`route_pair`] hands a literal `None` and runs the code it ran
    /// before.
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
        // The route's hold for an admission of the spec, as a pair route
        // makes it for every pair, lends it where an engine stands and
        // reads it behind the answer: a bench's pair waits for no turn.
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
        // The prefill's load as a pair route holds it with admission
        // disabled: a plain guard of its worker under the route's key, made
        // ahead of the send, and the send said where the prefill goes out.
        let handed_on = |pair: PlacedPair| {
            let (prefill, unsent, count) = pair.prefill.unsent();
            ((prefill, pair.decode), unsent, count)
        };
        let ((_prefill, decode), ahead) =
            hold_unbounded(pair, key, |pair| &pair.prefill, handed_on);
        let (prefill, count) = ahead.sent();
        count.count();
        // The decode's guard as a pair route makes it: ahead of the decode's
        // send, and sent behind the prefill.
        let decode_guard = decode.ahead(key);
        let decode_guard = decode.sent(decode_guard);
        drop((prefill, decode_guard));
        Some(went)
    }

    /// [`route_pair`] as the HTTP pair router places a pair. The route
    /// first reads who decides the pair (`OwnPlacer::decider`), ahead of
    /// its admission queue. A gateway under no controller asks nobody
    /// there and never waits. The route's one selection then places the
    /// pair, handed the slot of the answer. The route holds that slot
    /// across its queue, so it is shown to an opaque reader here. No pair
    /// cell of the bench is under a controller: under one this front
    /// answers `None` and asks nobody.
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

    /// [`route_classic`] on a route that tells the request's end: the same
    /// placement and overload read, and then `end`'s form of the request's
    /// end where [`route_classic`] drops its guard at once.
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
                // The route's test where it wrote the stream's body: a
                // stream whose worker it asked for the usage frame is
                // scanned whoever reads.
                let keeps = asks_frame(true, policies);
                // The route makes the reader's test on the handle as it
                // made it. The handle then moves to the relay, shown to an
                // opaque reader as a route hands it to another task, and
                // the relay reports.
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
                // The route's test where it wrote the body: a request that
                // does not stream pays the test of its stream word.
                asks_frame(false, policies);
                // One test tells the form from its control, as before: the
                // form reads its whole answer behind the guard, then
                // reports through the answer it keeps.
                if end == Ended::Answer {
                    // The route's two tests ahead of the reading: no
                    // tenant's metrics read this answer, and the callers'
                    // word. Under a spec that limits no tokens the guard is
                    // asked nothing and no argument is built.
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
            // Every other form is the gRPC execution stage's. They run one
            // body, so that a form and its control differ by the form's own
            // calls alone: the stream and the guards stand in the same
            // places for each.
            _ => {
                let (selection, guards, mut stream) = dispatched(worker, key);
                // The stage's plan reads the selection's address out of its
                // future's frame behind the dispatch. Here it stands in
                // memory as well, and the form that asks it loads it.
                let mut held = &selection;
                black_box(&mut held);
                // Whether the stream was read stands in memory from here. In a
                // register it is set again at the head of a form's own block,
                // and the form's cell would count that beside its own calls.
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

    /// [`route_pair`] on a route that tells each side's end. Both loads
    /// stand where they are, shown to an opaque reader: the prefill's as a
    /// pair route holds it with no admission bound (`hold_unbounded`),
    /// the decode's as its guard. Under [`Ended::Answer`] each side is told
    /// through its guard, as a pair read whole. Under [`Ended::Streamed`]
    /// the prefill is told through its guard, and the decode's reader
    /// reports through the handle asked of the decode's guard. A pair route
    /// keeps no answer, and the gRPC stage's forms are a single request's:
    /// every other form ends as [`Ended::Passed`] does.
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
        // The two loads as [`route_pair`] holds them.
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
                // The route's test where it built the sides: a pair that
                // does not stream pays the test of its stream word.
                asks_frame(false, policies);
                prefill.end().report(200, || true);
                // The decode's whole answer is read for its usage through
                // the handle its report goes through. The route makes the
                // reader's test first, on that handle, and builds the
                // reading's arguments behind it.
                let reader = RequestEnd::of(&decode_guard);
                if usage::end_takes(&reader, policies.callers()) {
                    read_answer(&reader, policies);
                }
                reader.report(200, || false);
            }
            Ended::Streamed => {
                // The route's test where it built the sides: a decode it
                // asked for the usage frame is scanned whoever reads.
                let keeps = asks_frame(true, policies);
                prefill.end().report(200, || true);
                // The decode's reader: the route's test on the handle as it
                // made it, then the handle's move to the relay, which
                // reports.
                let asked = RequestEnd::of(&decode_guard);
                if keeps || usage::end_takes(&asked, policies.callers()) {
                    scanned(&asked, policies, keeps);
                }
                let reader = black_box(asked);
                reader.report(200, || true);
            }
            // A pair route keeps no answer, and every other form is a
            // single request's: each ends as `Passed` does.
            _ => {}
        }
        Some(went)
    }

    /// Whether a process switch captures every request's cache trace
    /// (`SMG_CACHE_TRACE=1` or `SMG_CACHE_TRACE_HEADER=1`). A benchmark cell
    /// labelled untraced is not untraced in such a process.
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
        /// The regular pool of `model` as `registry` holds it at each
        /// placement.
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

        /// One placement of a request carrying `tokens`, with no filter, no
        /// wire pin and no tried engine: the pool drawn from the registry
        /// and one policy pick over it.
        pub fn place(&self, tokens: Option<&[u32]>) -> Option<Arc<dyn Worker>> {
            self.select(PlacementInputs {
                tokens,
                ..Default::default()
            })
        }

        /// [`Self::place`] under a candidate filter that refuses nobody and
        /// costs nothing itself: what the selection adds when a router hands
        /// it a filter, as the gRPC pipeline does on a request's first
        /// attempt for its media and context demands.
        pub fn place_filtered(&self, tokens: Option<&[u32]>) -> Option<Arc<dyn Worker>> {
            let everyone = |_: &dyn Worker| true;
            self.select(PlacementInputs {
                tokens,
                candidate_filter: Some(&everyone),
                ..Default::default()
            })
        }

        /// [`Self::place`] as the HTTP router runs a request's first
        /// attempt: under the candidate filter a new request's attempt
        /// ledger hands. The filter and the entry are that router's; the
        /// pool is this path's, the gRPC pipeline's regular one.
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

        /// One placement of a request carrying `tokens`, with no admission
        /// window: the prefill and the decode paired with it. With `traced`
        /// it runs inside a cache-trace capture, as a request that asked for
        /// its decision record does.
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
    //! What the HTTP and gRPC routers' tests share.

    use crate::config::types::RetryConfig;

    /// `max_retries` attempts with one to two milliseconds between them and
    /// no jitter: a retrying test's whole schedule fits in its own bound.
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
        // A map keyed by a tuple has no JSON key: the serializer refuses it.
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
        // Mimic a 5MiB body landing in an 8MiB doubling-growth buffer.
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
