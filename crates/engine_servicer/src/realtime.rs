//! Explicit unsupported `smg.grpc.realtime.v1.RealtimeService` mounted on Rust servicers until a
//! native engine adapter is enabled.

use smg_grpc_client::{
    realtime::unsupported_capabilities,
    realtime_proto::{
        realtime_service_server::{RealtimeService, RealtimeServiceServer},
        ClientFrame, GetCapabilitiesRequest, GetCapabilitiesResponse, ServerFrame,
    },
};
use tonic::{Request, Response, Status, Streaming};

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
