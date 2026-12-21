//! The RPC acks once the request is on the wire; the embedding never comes back here, it reaches
//! the prefill peer over the transfer engine.

use std::sync::Arc;

use engine_zmq_adapter::EncodeRendezvous;
use smg_grpc_client::tokenspeed_encoder_proto::{
    token_speed_encoder_server::TokenSpeedEncoder, EncodeRequest, EncodeResponse,
};
use tonic::{Request, Response, Status};
use tracing::info;

use super::State;

pub(super) struct TokenSpeedEncodeService {
    pub(super) state: Arc<State>,
    pub(super) rendezvous: EncodeRendezvous,
}

#[tonic::async_trait]
impl TokenSpeedEncoder for TokenSpeedEncodeService {
    async fn encode(
        &self,
        request: Request<EncodeRequest>,
    ) -> Result<Response<EncodeResponse>, Status> {
        let req = request.into_inner();
        let request_id = req.request_id.clone();
        let bootstrap_room = req.items.first().map(|item| item.bootstrap_room);
        let client = self.state.shared.engine()?;
        client
            .encode_tokenspeed(req, &self.rendezvous)
            .await
            .inspect_err(|status| self.state.shared.metrics.request_not_started(status))?;
        info!(request_id, bootstrap_room, "EPD encode: accepted");
        Ok(Response::new(EncodeResponse { accepted: true }))
    }
}
