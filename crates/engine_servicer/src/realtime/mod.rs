//! Bounded native Realtime sessions (`smg.grpc.realtime.v1.RealtimeService`) beside unary RPCs.
//!
//! Without a [`RealtimeSessionBackend`], servicers mount `UnsupportedRealtimeService`
//! (`supported = false` / `UNIMPLEMENTED`). With a [`RealtimeMount`], [`RealtimeDriver`] owns
//! atomic slot admission, memory and frame bounds, generation fencing, non-blocking cancellation,
//! and `load_stream` updates. Sessions live in `RequestRegistry`'s separate session table so idle
//! sockets honour drain and shutdown without inflating unary `active_requests`.

mod accounting;
mod backend;
mod driver;
mod outbound;

pub(crate) use accounting::{
    append_load_values, metric_crossed_deadband, LOAD_BACKLOG_MS_ABS_STEP, LOAD_BACKLOG_MS_FLOOR,
    LOAD_BUFFERED_BYTES_ABS_STEP, LOAD_BUFFERED_BYTES_FLOOR,
};
pub use accounting::{
    RealtimeAccounting, RealtimeAccountingSnapshot, LOAD_VALUE_BACKLOG_MS,
    LOAD_VALUE_BUFFERED_BYTES, LOAD_VALUE_MAX_SESSIONS, LOAD_VALUE_OPEN_SLOTS,
    LOAD_VALUE_PENDING_OPENS, LOAD_VALUE_PROCESSING_UTTERANCES,
};
pub use backend::{
    RealtimeAudioChunk, RealtimeAudioCredits, RealtimeBackendError, RealtimeBackendEvent,
    RealtimeCommitRequest, RealtimeEventSender, RealtimeFinalEvent, RealtimeOffload,
    RealtimeOpenRequest, RealtimePartialEvent, RealtimeSessionBackend, RealtimeSessionHandle,
};
pub use driver::{RealtimeDriver, RealtimeDriverConfig, RealtimeMount};
pub use outbound::RealtimeSessionStream;
use smg_grpc_client::{
    realtime::unsupported_capabilities,
    realtime_proto::{
        realtime_service_server::{RealtimeService, RealtimeServiceServer},
        ClientFrame, GetCapabilitiesRequest, GetCapabilitiesResponse, ServerFrame,
    },
};
use tonic::{service::Routes, Request, Response, Status, Streaming};

pub(crate) struct UnsupportedRealtimeService {
    engine: &'static str,
    reason: String,
}

impl UnsupportedRealtimeService {
    pub(crate) fn new(engine: &'static str, display_name: &str) -> Self {
        Self {
            engine,
            reason: format!(
                "native gRPC realtime is not supported by the {display_name} Rust servicer"
            ),
        }
    }
}

pub(crate) fn unsupported_server(
    engine: &'static str,
    display_name: &str,
) -> RealtimeServiceServer<UnsupportedRealtimeService> {
    RealtimeServiceServer::new(UnsupportedRealtimeService::new(engine, display_name))
}

pub(crate) fn add_to_routes(
    routes: Routes,
    engine: &'static str,
    display_name: &str,
    driver: Option<RealtimeDriver>,
) -> Routes {
    match driver {
        Some(driver) => routes.add_service(driver.into_server()),
        None => routes.add_service(unsupported_server(engine, display_name)),
    }
}

#[tonic::async_trait]
impl RealtimeService for UnsupportedRealtimeService {
    type SessionStream = futures::stream::Empty<Result<ServerFrame, Status>>;

    async fn get_capabilities(
        &self,
        _request: Request<GetCapabilitiesRequest>,
    ) -> Result<Response<GetCapabilitiesResponse>, Status> {
        Ok(Response::new(unsupported_capabilities(
            self.engine,
            self.reason.clone(),
        )))
    }

    async fn session(
        &self,
        _request: Request<Streaming<ClientFrame>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        Err(Status::unimplemented(self.reason.clone()))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/realtime/tests.rs"]
mod tests;
