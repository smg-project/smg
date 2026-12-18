use smg_worker::identity::basic::WorkerLoadGuard;

use super::*;
use crate::routers::grpc::regular::streaming::tests::eof::scripted_stream;

/// The drain keeps the longer of the prompt's length the prefill reported
/// and its media identity's prompt: either may come without the other.
#[tokio::test]
async fn the_drain_keeps_the_prompt_length_the_prefill_reported() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30001")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&prefill).into(),
        runtime_type: RuntimeType::Vllm,
    };
    let request = ProtoGenerateRequest::Vllm(Box::default());
    let mut kept = Vec::new();
    for (prompt_tokens, media_identity) in [(6_000, None), (0, Some(identity()))] {
        let answer = vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(
                vllm::GenerateComplete {
                    finish_reason: "length".to_string(),
                    prompt_tokens,
                    media_identity,
                    ..Default::default()
                },
            )),
        };
        let (stream, _server) = scripted_stream(vec![answer], "0").await;
        let ledger = AttemptLedger::default();
        let Ok(harvest) = sequential_prefill_side(
            &PdSides::of(&workers, &ledger, &request, false),
            Box::pin(async move { Ok::<_, tonic::Status>(stream) }),
            PrefillLoadGuard::Unbounded {
                _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
            },
        )
        .await
        else {
            panic!("the prefill side drained");
        };
        kept.push(harvest.prompt_tokens);
    }
    assert_eq!(kept, [6_000, 6]);
}
