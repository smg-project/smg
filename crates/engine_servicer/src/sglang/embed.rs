use std::sync::Arc;

use smg_grpc_client::sglang_proto as sg;
use tonic::Status;

use super::State;
use crate::embed::guarded;

pub(super) async fn embed(
    state: &Arc<State>,
    req: sg::EmbedRequest,
) -> Result<sg::EmbedResponse, Status> {
    let client = state.shared.engine()?;
    // A generation scheduler has no pooler; the Router only sends embeddings to workers with
    // `is_generation = false`, so this guards a misrouted request.
    guarded(
        state,
        req.request_id.clone(),
        state.model.is_generation,
        "This model does not support embeddings",
        || client.embed_sglang(req),
    )
    .await
}
