use llm_tokenizer::mock::MockTokenizer;
use smg_grpc_client::{tokenspeed_proto, vllm_proto as vllm};

use super::*;

/// MockTokenizer's EOS set is {999}: a vLLM request gains it as a stop id.
#[test]
fn eos_backstop_folds_into_vllm_requests() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut req = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        sampling_params: Some(vllm::SamplingParams::default()),
        ..Default::default()
    }));
    fold_tokenizer_eos_backstop(&mut req, Some(&tokenizer));
    let ProtoGenerateRequest::Vllm(req) = req else {
        panic!("expected vLLM request");
    };
    assert_eq!(req.sampling_params.unwrap().stop_token_ids, vec![999]);
}

#[test]
fn eos_backstop_leaves_tokenspeed_requests_untouched() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut req = ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed_proto::GenerateRequest {
        sampling_params: Some(tokenspeed_proto::SamplingParams {
            stop_token_ids: vec![7],
            ..Default::default()
        }),
        ..Default::default()
    }));
    fold_tokenizer_eos_backstop(&mut req, Some(&tokenizer));
    let ProtoGenerateRequest::TokenSpeed(req) = req else {
        panic!("expected TokenSpeed request");
    };
    assert_eq!(req.sampling_params.unwrap().stop_token_ids, vec![7]);
}

#[test]
fn a_tokenspeed_link_reports_its_running_window_and_the_ranks_that_share_it() {
    assert_eq!(
        tokenspeed_running_window(256, 16),
        HashMap::from([
            ("max_num_seqs".to_string(), "256".to_string()),
            ("enable_dp_attention".to_string(), "true".to_string()),
            ("attn_dp_size".to_string(), "16".to_string()),
        ])
    );
    assert_eq!(
        tokenspeed_running_window(80, 1),
        HashMap::from([
            ("max_num_seqs".to_string(), "80".to_string()),
            ("enable_dp_attention".to_string(), "true".to_string()),
        ])
    );
    assert!(tokenspeed_running_window(0, 16).is_empty());
}

#[test]
fn tokenspeed_zmq_aggregate_window_is_not_scaled_by_operator_dp_size() {
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType, WorkerType},
        load::capacity::effective_running_window,
    };

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let discovered = tokenspeed_running_window(256, 4);
    let mut labels = discovered.clone();
    labels.insert("dp_size".to_string(), "4".to_string());
    let worker = BasicWorkerBuilder::new("ipc:///tmp/ts-zmq-decode")
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Zmq)
        .runtime_type(RuntimeType::TokenSpeed)
        .labels(labels)
        .discovered_labels(discovered)
        .build();
    assert_eq!(effective_running_window(&worker), Some(256));
}

#[test]
fn a_refresh_drops_what_its_link_no_longer_reports() {
    let peer = |endpoint: &str| {
        tokenspeed_peer_prefix(Some((vec![endpoint.to_string()], "0a1b".to_string())))
    };
    let kept = HashMap::from([("default_temperature".to_string(), "0.6".to_string())]);
    let with = |labels: [HashMap<String, String>; 2]| {
        let mut all = kept.clone();
        all.extend(labels.into_iter().flatten());
        all
    };
    let record = with([
        HashMap::from([
            ("max_num_seqs".to_string(), "16".to_string()),
            ("enable_dp_attention".to_string(), "true".to_string()),
            ("attn_dp_size".to_string(), "16".to_string()),
        ]),
        peer("10.0.0.5:7100"),
    ]);
    let window = || tokenspeed_running_window(256, 16);
    assert_eq!(
        refreshed_labels(&record, window()),
        with([window(), HashMap::new()])
    );
    let moved = with([window(), peer("10.0.0.6:7100")]);
    assert_eq!(refreshed_labels(&record, moved.clone()), moved);
    assert_eq!(refreshed_labels(&record, HashMap::new()), kept);
}
