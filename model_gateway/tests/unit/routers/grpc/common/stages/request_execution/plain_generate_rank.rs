//! A plain request's rank is the fallback, below the existing sticky policy.

use openai_protocol::generate::GenerateRequest;
use serde_json::json;
use smg_grpc_client::TokenSpeedSchedulerClient;
use smg_worker::identity::basic::{ConnectionMode, RuntimeType};

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

#[test]
fn a_plain_clients_rank_survives_without_a_grouped_sticky_override() {
    let workers = WorkerSelection::Single {
        worker: Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/plain-generate-rank.ipc")
                .runtime_type(RuntimeType::TokenSpeed)
                .connection_mode(ConnectionMode::Zmq)
                .zmq_engine_group(8)
                .build(),
        )
        .into(),
    };
    for rank in [None, Some(0), Some(7)] {
        for (sticky, key, expected) in [
            (GroupedDpSticky::Off, None, rank),
            (GroupedDpSticky::Off, Some("conv"), rank),
            (GroupedDpSticky::Hash, None, rank),
            (
                GroupedDpSticky::Hash,
                Some("conv"),
                Some(hash_rank("conv", 8) as i32),
            ),
        ] {
            let body: GenerateRequest = serde_json::from_value(json!({
                "model": "m", "input_ids": [1], "data_parallel_rank": rank
            }))
            .expect("plain request");
            let request = TokenSpeedSchedulerClient::build_plain_generate_request(
                "r".to_string(),
                &body,
                None,
                vec![1],
            )
            .expect("build request");
            let mut plan = ExecutionPlan::Single(ProtoRequest::Generate(
                ProtoGenerateRequest::TokenSpeed(Box::new(request)),
            ));
            pin_grouped_dp_rank(&mut plan, &workers, || Some(8), key, sticky);
            let ExecutionPlan::Single(ProtoRequest::Generate(ProtoGenerateRequest::TokenSpeed(
                request,
            ))) = plan
            else {
                panic!("the single TokenSpeed generate plan is retained");
            };
            assert_eq!(
                request.data_parallel_rank, expected,
                "{rank:?}/{sticky:?}/{key:?}"
            );
        }
    }
}
