//! The relay re-slices a chat stream as the profile of the model the request resolves to asks:
//! MiniMax's contract re-slices, every other profile forwards an event per upstream delta.

use openai_protocol::{model_card::ModelCard, profile::ProviderProfile};
use smg_worker::test_support::no_health_check;

use super::{
    tests::{relayed_content_deltas_through, RELAY_PARK_AFTER},
    *,
};
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

/// Whether the relay re-sliced the stream of a chat request that names `model`, to a worker
/// that serves `card`: fewer events than upstream deltas reach the client while the upstream
/// is parked, where a relay that re-slices nothing sends one event a delta.
async fn re_slices(card: ModelCard, model: &str) -> bool {
    let worker_at = |url: &str| {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .models(vec![card])
            .build()
    };
    let (parked, _) = relayed_content_deltas_through(worker_at, model, model).await;
    parked.len() < RELAY_PARK_AFTER
}

/// A name only a worker's card declares for a MiniMax model is relayed as the model is.
#[tokio::test]
async fn the_relay_re_slices_a_minimax_stream_under_a_card_alias() {
    const ALIAS: &str = "relay-chat-by-card";
    assert!(re_slices(ModelCard::new("MiniMax-M3").with_alias(ALIAS), ALIAS).await);
}

/// A model a worker serves under its own name is relayed as that name asks, beside a configured
/// alias of the same name for a MiniMax model.
#[tokio::test]
async fn the_relay_keeps_one_delta_per_event_for_a_model_served_beside_a_minimax_alias() {
    // A name unique to this test: the alias table is process-wide.
    const SERVED: &str = "served-relay-model-beside-a-minimax-alias";
    ProviderProfile::register_model_aliases([(SERVED, "MiniMax-M3")]);
    assert!(!re_slices(ModelCard::new(SERVED), SERVED).await);
}
