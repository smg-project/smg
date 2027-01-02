use std::sync::Arc;

use smg_grpc_client::tokenspeed_proto;
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};

use super::*;
use crate::routers::grpc::{
    backend_client::BasicWorkerBuilder, context::ExecutionPlanKind,
    proto_wrapper::EncodeItemBootstrapInfo,
};

fn tokenspeed_pd_pair(prefill_url: &str, decode_url: &str) -> WorkerSelection {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(prefill_url)
            .worker_type(WorkerType::Prefill)
            .build(),
    );
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(decode_url)
            .worker_type(WorkerType::Decode)
            .build(),
    );
    WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill,
        decode: decode.into(),
        runtime_type: RuntimeType::TokenSpeed,
    }
}

fn tokenspeed_rendezvous(
    plan: &ExecutionPlan,
) -> (
    &tokenspeed_proto::EncodeBootstrapInfo,
    &tokenspeed_proto::KvBootstrapInfo,
) {
    match plan {
        ExecutionPlan::EncodePrefillDecode {
            request: ProtoGenerateRequest::TokenSpeed(req),
        } => (
            req.encode_bootstrap_info.as_ref().unwrap(),
            req.kv_bootstrap_info.as_ref().unwrap(),
        ),
        _ => panic!("expected a TokenSpeed EPD plan"),
    }
}

/// On an EPD retry the encode rooms must survive: the first attempt's encode jobs are parked at
/// those rendezvous points, so re-minting them would strand the embeddings.
#[test]
fn epd_restamp_remints_pd_room_and_keeps_encode_rooms() {
    let mut request = ProtoGenerateRequest::TokenSpeed(Box::default());
    request.set_encode_bootstrap_info(vec![EncodeItemBootstrapInfo {
        item_index: 0,
        bootstrap_host: "encode-worker".to_string(),
        bootstrap_port: 9000,
        bootstrap_room: 41,
    }]);
    request.set_kv_bootstrap_info("attempt1-prefill".to_string(), 8998, 42);
    let mut plan = ExecutionPlan::generate(ExecutionPlanKind::EncodePrefillDecode, request);

    let stamp = AttemptStamp {
        id: IdStamp::Exact,
        sampling_mask: None,
        sampling_baseline: None,
        inject_pd_metadata: false,
        tool_constraint: None,
    };
    let retry_pair = tokenspeed_pd_pair("grpc://retry-prefill:30000", "grpc://decode:30000");
    restamp_plan_for_attempt(&mut plan, &stamp, &retry_pair).unwrap();

    let ExecutionPlan::EncodePrefillDecode { request } = &plan else {
        panic!("expected an EPD plan")
    };
    assert!(
        request.awaits_encode(),
        "the retried prefill side still waits on the encoder's rooms, so its bound is the encode-aware one"
    );
    let (encode, kv) = tokenspeed_rendezvous(&plan);
    assert_eq!(
        (
            encode.items[0].bootstrap_host.as_str(),
            encode.items[0].bootstrap_room
        ),
        ("encode-worker", 41),
        "encode rendezvous must survive the retry"
    );
    assert_ne!(kv.bootstrap_room, 42, "PD KV room is re-minted per attempt");
    let new_prefill_host = match &retry_pair {
        WorkerSelection::Disaggregated { prefill, .. } => {
            prefill.metadata().bootstrap_host().to_string()
        }
        WorkerSelection::Single { .. } => {
            panic!("tokenspeed_pd_pair builds a disaggregated selection")
        }
    };
    assert_eq!(
        kv.bootstrap_host, new_prefill_host,
        "KV rendezvous names the newly selected prefill"
    );
}

#[test]
fn pd_overflow_restamp_aligns_plan_and_clears_or_reinjects_pd_metadata() {
    use smg_grpc_client::sglang_proto;

    use crate::routers::grpc::proto_wrapper::ProtoRequest;

    let stamp = AttemptStamp {
        id: IdStamp::Exact,
        sampling_mask: None,
        sampling_baseline: None,
        inject_pd_metadata: true,
        tool_constraint: None,
    };

    // 1. SGLang: PD attempt with bootstrap metadata retried onto Single local overflow
    //    converts to ExecutionPlan::Single and clears disaggregated_params; retrying back to
    //    Disaggregated restores ExecutionPlan::PrefillDecode and injects fresh bootstrap params.
    let sglang_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://sglang-prefill:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Sglang)
            .build(),
    );
    let sglang_decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://sglang-decode:30001")
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Sglang)
            .build(),
    );
    let sglang_pd = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&sglang_prefill),
        decode: Arc::clone(&sglang_decode).into(),
        runtime_type: RuntimeType::Sglang,
    };
    let sglang_single = WorkerSelection::Single {
        worker: sglang_decode.into(),
    };

    let mut sglang_req = ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
        disaggregated_params: Some(DisaggregatedParams {
            bootstrap_host: "stale-prefill".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: 99,
        }),
        ..Default::default()
    }));
    let mut plan = ExecutionPlan::generate(ExecutionPlanKind::PrefillDecode, sglang_req.clone());
    restamp_plan_for_attempt(&mut plan, &stamp, &sglang_single).unwrap();
    let ExecutionPlan::Single(ProtoRequest::Generate(ProtoGenerateRequest::Sglang(req))) = &plan
    else {
        panic!("expected ExecutionPlan::Single for SGLang local overflow retry");
    };
    assert!(
        req.disaggregated_params.is_none(),
        "stale SGLang PD bootstrap metadata must be cleared on Single retry"
    );

    restamp_plan_for_attempt(&mut plan, &stamp, &sglang_pd).unwrap();
    let ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Sglang(req)) = &plan else {
        panic!("expected ExecutionPlan::PrefillDecode when retry falls back to PD pair");
    };
    assert!(
        req.disaggregated_params.is_some(),
        "SGLang PD bootstrap metadata must be injected when retry returns to PD pair"
    );

    // 2. TokenSpeed: PD rendezvous cleared on Single retry and re-injected on PD retry.
    sglang_req.clear_pd_metadata();
    let mut ts_req = ProtoGenerateRequest::TokenSpeed(Box::default());
    ts_req.set_kv_bootstrap_info("attempt1-prefill".to_string(), 8998, 42);
    let mut ts_plan = ExecutionPlan::generate(ExecutionPlanKind::PrefillDecode, ts_req);
    let ts_single = WorkerSelection::Single {
        worker: Arc::new(
            BasicWorkerBuilder::new("grpc://ts-decode:30001")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::TokenSpeed)
                .build(),
        )
        .into(),
    };
    restamp_plan_for_attempt(&mut ts_plan, &stamp, &ts_single).unwrap();
    let ExecutionPlan::Single(ProtoRequest::Generate(ProtoGenerateRequest::TokenSpeed(req))) =
        &ts_plan
    else {
        panic!("expected ExecutionPlan::Single for TokenSpeed local overflow retry");
    };
    assert!(
        req.kv_bootstrap_info.is_none(),
        "stale TokenSpeed KV bootstrap info must be cleared on Single retry"
    );

    let ts_pd = tokenspeed_pd_pair("grpc://ts-prefill:30000", "grpc://ts-decode:30001");
    restamp_plan_for_attempt(&mut ts_plan, &stamp, &ts_pd).unwrap();
    let ExecutionPlan::PrefillDecode(ProtoGenerateRequest::TokenSpeed(req)) = &ts_plan else {
        panic!("expected ExecutionPlan::PrefillDecode when TokenSpeed retry returns to PD pair");
    };
    assert!(
        req.kv_bootstrap_info.is_some(),
        "TokenSpeed KV bootstrap info must be re-injected when retry returns to PD pair"
    );
}
