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

/// The variant match is the only gate on the fold: a TokenSpeed request
/// (whose scheduler stops at EOS itself) is left untouched.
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

/// A group's window comes with the width its ranks share it by; a lone
/// engine's window is its own, and a multi-engine group still reports
/// `attn_dp_size` when its running window (`max_num_seqs`) is omitted.
#[test]
fn a_tokenspeed_link_reports_its_running_window_and_the_ranks_that_share_it() {
    use smg_worker::{
        identity::metadata::WorkerMetadata,
        worker::{RuntimeType, WorkerSpec},
    };

    assert_eq!(
        tokenspeed_running_window(256, 16),
        HashMap::from([
            ("max_num_seqs".to_string(), "256".to_string()),
            ("attn_dp_size".to_string(), "16".to_string()),
        ])
    );
    assert_eq!(
        tokenspeed_running_window(80, 1),
        HashMap::from([("max_num_seqs".to_string(), "80".to_string())])
    );
    assert_eq!(
        tokenspeed_running_window(0, 4),
        HashMap::from([("attn_dp_size".to_string(), "4".to_string())])
    );
    assert!(tokenspeed_running_window(0, 1).is_empty());

    let mut spec = WorkerSpec::new("ipc:///tmp/tokenspeed-no-window.ipc");
    spec.runtime_type = RuntimeType::TokenSpeed;
    spec.labels = tokenspeed_running_window(0, 4);
    assert_eq!(WorkerMetadata::resolve_attention_dp_width(&spec), Some(4));
}

/// A rank worker's record holds its share of the running window. A link
/// that reports the window replaces the share with the group's; one that
/// reports no window drops `max_num_seqs` while keeping `attn_dp_size` for
/// multi-rank groups and dropping both when reduced to a single engine.
#[test]
fn a_refresh_drops_the_running_window_its_link_no_longer_reports() {
    let record = HashMap::from([
        ("max_num_seqs".to_string(), "16".to_string()),
        ("attn_dp_size".to_string(), "16".to_string()),
        ("default_temperature".to_string(), "0.6".to_string()),
    ]);
    assert_eq!(
        refreshed_labels(&record, tokenspeed_running_window(256, 16)),
        HashMap::from([
            ("max_num_seqs".to_string(), "256".to_string()),
            ("attn_dp_size".to_string(), "16".to_string()),
            ("default_temperature".to_string(), "0.6".to_string()),
        ])
    );
    assert_eq!(
        refreshed_labels(&record, tokenspeed_running_window(0, 16)),
        HashMap::from([
            ("attn_dp_size".to_string(), "16".to_string()),
            ("default_temperature".to_string(), "0.6".to_string()),
        ])
    );
    assert_eq!(
        refreshed_labels(&record, tokenspeed_running_window(0, 1)),
        HashMap::from([("default_temperature".to_string(), "0.6".to_string())])
    );
}
