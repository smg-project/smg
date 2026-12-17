//! The RPC bodies every wire's service shares. A wire's gRPC service trait is
//! its own (tonic generates one per proto service), so each wire keeps its
//! impl block and its proto types; what the four blocks had in common, word
//! for word, is written here once and called from a one-line body: the
//! answer of a `Generate` that did or did not start, the tokenizer bundle,
//! and the KV-event subscription with its records-only mode.

use std::sync::Arc;

use smg_grpc_client::common_proto as common;
use tonic::{Request, Response, Status};

use crate::{
    kv_events::RankLoads,
    load_stream,
    servicer::{KvRelayState, WireState},
    tokenizer_bundle, BoxStream,
};

/// The `Generate` RPC's answer from its handler's result: the response stream,
/// or the refusal, counted as a request that never started
/// (`request_not_started`) before it goes back to the caller.
pub(crate) fn generated<S: WireState, T>(
    state: &Arc<S>,
    result: Result<BoxStream<T>, Status>,
) -> Result<Response<BoxStream<T>>, Status> {
    result
        .inspect_err(|status| state.shared().metrics.request_not_started(status))
        .map(Response::new)
}

/// `GetTokenizer`: the servicer's tokenizer directory as the bundle stream
/// ([`tokenizer_bundle::get_tokenizer`]), refused without one.
pub(crate) async fn get_tokenizer<S: WireState>(
    state: &Arc<S>,
) -> Result<Response<BoxStream<common::GetTokenizerChunk>>, Status> {
    tokenizer_bundle::get_tokenizer(state.shared().tokenizer_dir.clone())
        .await
        .map(Response::new)
}

/// `SubscribeKvEvents`: refused with `UNAVAILABLE` until the engine is
/// connected, alive, and serving (neither warming up nor draining), then
/// either the load records alone (`loads_only`) or the KV-event relay
/// (`UNIMPLEMENTED` with `disabled` when no publisher was configured).
pub(crate) fn subscribe_kv_events<S: WireState + RankLoads>(
    state: &Arc<S>,
    request: Request<common::SubscribeKvEventsRequest>,
    disabled: &str,
) -> Result<Response<BoxStream<common::KvEventBatch>>, Status> {
    state.shared().serving_engine()?;
    let request = request.into_inner();
    if request.loads_only {
        return Ok(Response::new(load_stream::load_records_of(state)));
    }
    match state.shared().kv_relay_state() {
        KvRelayState::Ready(relay) => relay.subscribe(request).map(Response::new),
        KvRelayState::Pending => Err(Status::unavailable(
            "engine is still connecting; KV-event publishers are not yet known",
        )),
        KvRelayState::Disabled => Err(Status::unimplemented(disabled)),
    }
}
