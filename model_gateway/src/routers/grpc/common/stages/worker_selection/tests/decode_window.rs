use smg_grand_central::engine::DemandFacts;

use super::*;
use crate::{
    config::types::RoutingKeyOverrideConfig, routers::common::placement::tests::hearing_pairs_on,
};

/// An encode request's decode asked again is held to its prompt and budget.
#[tokio::test]
async fn a_decode_asked_again_demands_a_window_that_holds_the_request() {
    let model_id = "test-model";
    let registry = ec_registry(
        model_id,
        &[
            (9790, WorkerType::Encode, "ECCPUConnector"),
            (9791, WorkerType::Prefill, "ECCPUConnector"),
            (9792, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    let _heard = hearing_pairs_on(&policies, false);
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    let ledger = AttemptLedger::default();
    let long = vec![1; 6_000];
    // The budget the body states, the prompt's ids, the prefill's expansion.
    let requests: [(Option<u32>, &[u32], u32); 3] = [
        (None, &long, 0),
        (None, &[1; 3], 6_000),
        (Some(6_000), &[1; 3], 0),
    ];
    let mut unmet = Vec::new();
    for (budget, tokens, prefill_prompt_tokens) in requests {
        let mut body = serde_json::json!({"model": model_id, "text": "Hello"});
        if let Some(budget) = budget {
            body["sampling_params"] = serde_json::json!({"max_new_tokens": budget});
        }
        let mut ctx = prepared_ctx_of(Arc::clone(&registry), None, body);
        stage
            .execute(&mut ctx)
            .await
            .expect("the engine places the pair");
        let routing = ctx.state.routing_snapshot.take().expect("a snapshot");
        let workers = ctx.state.workers.take().expect("the selection");
        let first = workers.decode().expect("a pair's decode");
        assert_eq!(first.context_length(model_id), None);
        let request = RequestAgain {
            model_id,
            routing: &routing,
            headers: None,
            tokens,
            prefill_prompt_tokens,
            wire: grpc_wire(RuntimeType::Vllm),
            tried: &[],
            ledger: &ledger,
            claimed: false,
        };
        let demands = stage.decode_demands(&request, first);
        let registered = |window: u32| {
            let mut facts = DemandFacts::default();
            facts.window = window;
            demands.unmet_by(false, facts)
        };
        unmet.push([registered(4_096), registered(8_192)]);
    }
    assert_eq!(unmet, [[Some(UnmetDemand::Window), None]; 3]);
}
