use std::{num::NonZeroUsize, sync::Arc, time::Duration};

use engine_zmq_adapter::SglangCpuMmHasher;
use engine_zmq_client::{
    mock_engine::{connect_to_frontend, sglang_ready_response},
    EngineId,
};
use futures::{FutureExt, StreamExt};
use smg_grpc_client::{media_identity::sglang as contract, sglang_proto as sg};

use super::*;
use crate::{
    sglang::{SglangMediaProcessor, SglangServicerConfig, SglangServicerServer},
    testing::{handshake_address, servicer_config},
    BoxFuture,
};

const TEST_KEY: &str = "v1:0.5.20:test-processor";

struct StubVideoProcessor {
    valid: bool,
}

impl SglangMediaProcessor for StubVideoProcessor {
    fn identity_key(&self) -> Option<&str> {
        Some("test-processor")
    }

    fn process(
        &self,
        mut request: sg::GenerateRequest,
    ) -> BoxFuture<Result<sg::GenerateRequest, Status>> {
        let valid = self.valid;
        Box::pin(async move {
            if let Some(tokens) = request.tokenized.as_mut() {
                tokens.input_ids = vec![1, 7, 7, 7, 2];
            }
            let mut tensors = std::collections::HashMap::new();
            if valid {
                tensors.insert(
                    "video_grid_thw".to_string(),
                    sg::TensorData {
                        data: [1i64, 2, 2]
                            .iter()
                            .flat_map(|x| x.to_le_bytes())
                            .collect::<Vec<_>>()
                            .into(),
                        shape: vec![1, 3],
                        dtype: "int64".to_string(),
                    },
                );
            }
            request.mm_inputs = Some(Box::new(sg::MultimodalInputs {
                modalities: vec!["video".to_string()],
                pixel_values: Some(sg::TensorData {
                    data: vec![0; 32].into(),
                    shape: vec![2, 4],
                    dtype: "float32".to_string(),
                }),
                model_specific_tensors: tensors,
                im_token_id: Some(7),
                mm_placeholders: vec![sg::PlaceholderRange {
                    offset: 1,
                    length: 3,
                }],
                ..Default::default()
            }));
            Ok(request)
        })
    }
}

fn model_with_mode(mode: &str) -> SglangModelInfo {
    SglangModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        tokenizer_path: "org/model".to_string(),
        is_generation: true,
        model_type: "qwen3".to_string(),
        architectures: vec!["Qwen3ForCausalLM".to_string()],
        max_context_length: 4096,
        vocab_size: 1024,
        eos_token_ids: vec![999],
        bos_token_id: 1,
        server_args_json: format!(r#"{{"disaggregation_mode":"{mode}"}}"#),
        scheduler_info_json: r#"{"is_generation":true}"#.to_string(),
        sglang_version: "0.5.20".to_string(),
        max_running_requests: 64,
        data_parallel_size: 1,
        ..Default::default()
    }
}

fn reusable_video_request(id: &str, token_count: usize) -> sg::GenerateRequest {
    let mut input_ids = vec![1u32; token_count.max(3)];
    input_ids[1] = 7;
    sg::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(sg::TokenizedInput {
            original_text: "video prompt".to_string(),
            input_ids,
        }),
        mm_inputs: Some(Box::new(sg::MultimodalInputs {
            video_urls: vec!["data:video/mp4;base64,AA==".to_string()],
            ..Default::default()
        })),
        disaggregated_params: Some(sg::DisaggregatedParams {
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: 1,
        }),
        return_media_identity: true,
        ..Default::default()
    }
}

fn start_server(
    mode: &str,
    processor: Option<Arc<dyn SglangMediaProcessor>>,
    with_hasher: bool,
    enabled: bool,
) -> (SglangServicerServer, String, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let handshake = handshake_address(dir.path());
    let config = SglangServicerConfig {
        servicer: servicer_config(dir.path(), &handshake),
        model: model_with_mode(mode),
        encode_dispatcher: None,
        media_processor: processor,
    };
    let hasher = with_hasher
        .then(|| SglangCpuMmHasher::new(NonZeroUsize::new(1).expect("non-zero threads")));
    let server = SglangServicerServer::start_with_media_options(config, hasher, enabled)
        .expect("servicer starts");
    (server, handshake, dir)
}

fn valid_identity_for(digest: Vec<u8>) -> sg::MediaIdentity {
    sg::MediaIdentity {
        version: contract::VERSION,
        processor_key: TEST_KEY.to_string(),
        request_digest: digest,
        input_ids: vec![1, 7, 7, 7, 2],
        mm_inputs: Some(sg::MultimodalInputs {
            modalities: vec!["video".to_string()],
            model_specific_tensors: [(
                "video_grid_thw".to_string(),
                sg::TensorData {
                    data: [1i64, 2, 2]
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>()
                        .into(),
                    shape: vec![1, 3],
                    dtype: "int64".to_string(),
                },
            )]
            .into_iter()
            .collect(),
            im_token_id: Some(7),
            mm_placeholders: vec![sg::PlaceholderRange {
                offset: 1,
                length: 3,
            }],
            feature_hash: Some(42),
            ..Default::default()
        }),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prepared_identity_digest_gates_on_flag_mode_key_and_reusability() {
    let (prefill_on, _, _d1) = start_server(
        "prefill",
        Some(Arc::new(StubVideoProcessor { valid: true })),
        true,
        true,
    );
    let (prefill_disabled, _, _d2) = start_server(
        "prefill",
        Some(Arc::new(StubVideoProcessor { valid: true })),
        true,
        false,
    );
    let (prefill_no_hasher, _, _d3) = start_server(
        "prefill",
        Some(Arc::new(StubVideoProcessor { valid: true })),
        false,
        true,
    );
    let (decode_on, _, _d4) = start_server(
        "decode",
        Some(Arc::new(StubVideoProcessor { valid: true })),
        true,
        true,
    );

    let reusable = reusable_video_request("req-1", 4096);
    assert_eq!(
        prepared_identity_digest(&prefill_on.state, &reusable),
        Some(contract::request_digest(&reusable))
    );

    let mut no_flag = reusable.clone();
    no_flag.return_media_identity = false;
    assert_eq!(prepared_identity_digest(&prefill_on.state, &no_flag), None);

    let mut non_reusable = reusable.clone();
    non_reusable.disaggregated_params = None;
    assert_eq!(
        prepared_identity_digest(&prefill_on.state, &non_reusable),
        None
    );

    assert_eq!(
        prepared_identity_digest(&prefill_disabled.state, &reusable),
        None
    );
    assert_eq!(
        prepared_identity_digest(&prefill_no_hasher.state, &reusable),
        None
    );
    assert_eq!(prepared_identity_digest(&decode_on.state, &reusable), None);

    for server in [prefill_on, prefill_disabled, prefill_no_hasher, decode_on] {
        server.stop(Duration::from_secs(5)).expect("stop");
    }
}

#[test]
fn validate_prepared_identity_keeps_real_digest_and_rejects_invalid_shapes() {
    let original = reusable_video_request("req-big", 4096);
    let digest = contract::request_digest(&original);

    let mut valid = valid_identity_for(Vec::new());
    assert!(validate_prepared_identity(
        &mut valid,
        digest.clone(),
        TEST_KEY
    ));
    assert_eq!(valid.request_digest, digest);
    assert!(contract::validate(&valid, &original, TEST_KEY));

    let mut empty_key_check = valid_identity_for(Vec::new());
    assert!(!validate_prepared_identity(
        &mut empty_key_check,
        digest.clone(),
        ""
    ));

    let mut wrong_key = valid_identity_for(Vec::new());
    wrong_key.processor_key = "other".to_string();
    assert!(!validate_prepared_identity(
        &mut wrong_key,
        digest.clone(),
        TEST_KEY
    ));

    let mut no_grid = valid_identity_for(Vec::new());
    no_grid
        .mm_inputs
        .as_mut()
        .expect("mm")
        .model_specific_tensors
        .clear();
    assert!(!validate_prepared_identity(
        &mut no_grid,
        digest.clone(),
        TEST_KEY
    ));

    let mut no_hash = valid_identity_for(Vec::new());
    no_hash.mm_inputs.as_mut().expect("mm").feature_hash = None;
    assert!(!validate_prepared_identity(
        &mut no_hash,
        digest.clone(),
        TEST_KEY
    ));

    let mut empty_ids = valid_identity_for(Vec::new());
    empty_ids.input_ids.clear();
    assert!(!validate_prepared_identity(
        &mut empty_ids,
        digest,
        TEST_KEY
    ));
}

async fn connect_mock(
    server: &SglangServicerServer,
    handshake: &str,
) -> engine_zmq_client::mock_engine::MockEngine {
    let engine = connect_to_frontend(
        handshake,
        EngineId::from_engine_index(0),
        sglang_ready_response(),
    )
    .await
    .expect("mock engine handshake");
    for _ in 0..200_000 {
        if server.engine_ready() {
            return engine;
        }
        tokio::task::yield_now().await;
        std::thread::yield_now();
    }
    panic!("server did not become ready");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_emits_expected_early_identity_across_gated_valid_and_invalid_paths() {
    // 1. Prefill with valid processor: reusable request produces valid identity; non-reusable produces empty; flag=false produces none.
    let (prefill, prefill_hs, _d1) = start_server(
        "prefill",
        Some(Arc::new(StubVideoProcessor { valid: true })),
        true,
        true,
    );
    let _e1 = connect_mock(&prefill, &prefill_hs).await;

    let mut original = reusable_video_request("prefill-valid", 3);
    original.mm_inputs.as_mut().expect("mm").feature_hash = Some(99);
    let mut stream = generate(
        &prefill.state,
        original.clone(),
        None,
        RequestOrigin::Client,
    )
    .await
    .expect("prefill valid");
    let first = stream
        .next()
        .now_or_never()
        .expect("early control item ready immediately")
        .expect("stream item")
        .expect("ok item");
    assert!(first.response.is_none());
    let identity = first.media_identity.expect("identity");
    assert!(contract::validate(&identity, &original, TEST_KEY));
    drop(stream);

    let mut non_reusable = reusable_video_request("prefill-text-only", 3);
    non_reusable.mm_inputs = None;
    let mut stream = generate(&prefill.state, non_reusable, None, RequestOrigin::Client)
        .await
        .expect("prefill text-only");
    let first = stream
        .next()
        .now_or_never()
        .expect("early control item ready immediately")
        .expect("stream item")
        .expect("ok item");
    assert_eq!(first.media_identity, Some(sg::MediaIdentity::default()));
    drop(stream);

    let mut no_flag = reusable_video_request("prefill-no-flag", 3);
    no_flag.return_media_identity = false;
    no_flag.mm_inputs = None;
    let mut stream = generate(&prefill.state, no_flag, None, RequestOrigin::Client)
        .await
        .expect("prefill no-flag");
    assert!(
        stream.next().now_or_never().is_none(),
        "return_media_identity=false must not emit an early control item"
    );
    drop(stream);

    // 2. Prefill with processor producing invalid identity (missing video_grid_thw): falls back to empty identity.
    let (prefill_bad, bad_hs, _d2) = start_server(
        "prefill",
        Some(Arc::new(StubVideoProcessor { valid: false })),
        true,
        true,
    );
    let _e2 = connect_mock(&prefill_bad, &bad_hs).await;
    let bad_req = reusable_video_request("prefill-invalid-shape", 3);
    let mut stream = generate(&prefill_bad.state, bad_req, None, RequestOrigin::Client)
        .await
        .expect("prefill invalid shape");
    let first = stream
        .next()
        .now_or_never()
        .expect("early control item ready immediately")
        .expect("stream item")
        .expect("ok item");
    assert_eq!(first.media_identity, Some(sg::MediaIdentity::default()));
    drop(stream);

    // 3. Decode mode with return_media_identity=true: emits empty identity without preparing.
    let (decode, decode_hs, _d3) = start_server(
        "decode",
        Some(Arc::new(StubVideoProcessor { valid: true })),
        true,
        true,
    );
    let _e3 = connect_mock(&decode, &decode_hs).await;
    let decode_req = reusable_video_request("decode-flag", 3);
    let mut stream = generate(&decode.state, decode_req, None, RequestOrigin::Client)
        .await
        .expect("decode");
    let first = stream
        .next()
        .now_or_never()
        .expect("early control item ready immediately")
        .expect("stream item")
        .expect("ok item");
    assert_eq!(first.media_identity, Some(sg::MediaIdentity::default()));
    drop(stream);

    prefill.stop(Duration::from_secs(5)).expect("stop prefill");
    prefill_bad
        .stop(Duration::from_secs(5))
        .expect("stop prefill_bad");
    decode.stop(Duration::from_secs(5)).expect("stop decode");
}
