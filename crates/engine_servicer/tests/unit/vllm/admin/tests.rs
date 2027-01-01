use tonic::metadata::MetadataValue;

use super::*;

#[test]
fn grpc_timeout_follows_the_header_grammar() {
    let parse = |value: &str| {
        let mut metadata = MetadataMap::new();
        metadata.insert("grpc-timeout", MetadataValue::try_from(value).unwrap());
        grpc_timeout(&metadata)
    };
    assert_eq!(parse("2H"), Some(Duration::from_secs(7200)));
    assert_eq!(parse("3M"), Some(Duration::from_secs(180)));
    assert_eq!(parse("30S"), Some(Duration::from_secs(30)));
    assert_eq!(parse("250m"), Some(Duration::from_millis(250)));
    assert_eq!(parse("7u"), Some(Duration::from_micros(7)));
    assert_eq!(parse("9n"), Some(Duration::from_nanos(9)));
    for malformed in ["", "S", "5", "123456789S", "+5S", "5x"] {
        assert_eq!(parse(malformed), None, "{malformed:?}");
    }
    assert_eq!(grpc_timeout(&MetadataMap::new()), None);
}

#[test]
fn retry_sleep_caps_by_both_deadlines_and_skips_when_exhausted() {
    assert_eq!(
        retry_sleep(Duration::from_secs(1), Duration::from_millis(15)),
        Some(Duration::from_millis(15))
    );
    assert_eq!(
        retry_sleep(Duration::from_millis(25), Duration::MAX),
        Some(Duration::from_millis(25))
    );
    assert_eq!(
        retry_sleep(Duration::from_millis(25), Duration::from_millis(15)),
        Some(Duration::from_millis(15))
    );
    assert_eq!(
        retry_sleep(Duration::from_secs(1), Duration::from_secs(2)),
        Some(RETRY_INTERVAL)
    );
    assert_eq!(retry_sleep(Duration::from_secs(1), Duration::ZERO), None);
    assert_eq!(retry_sleep(Duration::ZERO, Duration::from_secs(1)), None);
    assert_eq!(retry_sleep(Duration::ZERO, Duration::ZERO), None);
}

#[tokio::test]
async fn flush_cache_caps_retry_sleep_by_short_grpc_timeout() {
    use engine_zmq_client::{
        codec::OpaqueValue,
        mock_engine::{connect_to_frontend, default_ready_response, EngineInbound},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use tokio::sync::oneshot;

    use crate::{
        testing::{handshake_address, servicer_config},
        vllm::{VllmModelInfo, VllmServicerConfig, VllmServicerServer},
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let handshake = handshake_address(dir.path());
    let model = VllmModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        tokenizer_path: "org/model".to_string(),
        is_generation: true,
        max_context_length: 4096,
        vocab_size: 1024,
        model_type: "qwen3".to_string(),
        architectures: vec!["Qwen3ForCausalLM".to_string()],
        pad_token_id: 0,
        bos_token_id: 1,
        default_sampling_params_json: r#"{"temperature":0.7}"#.to_string(),
        data_parallel_size: 1,
        ..Default::default()
    };
    let config = VllmServicerConfig {
        servicer: servicer_config(dir.path(), &handshake),
        model,
        media_processor: None,
        parallel_config: Default::default(),
    };
    let server = VllmServicerServer::start(config).expect("servicer starts");
    let ready = EngineCoreReadyResponse {
        vllm_version: "0.33.0".to_string(),
        ..default_ready_response()
    };
    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready)
        .await
        .expect("mock engine handshake");
    tokio::time::timeout(Duration::from_secs(5), async {
        while !server.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("engine ready");
    let (mut engine_in, mut engine_out) = engine.split();

    // timeout_s=1.0 with short grpc-timeout=15ms must not oversleep RETRY_INTERVAL (100ms) on Ok(false).
    let mut req = Request::new(common::FlushCacheRequest { timeout_s: 1.0 });
    req.metadata_mut()
        .insert("grpc-timeout", MetadataValue::from_static("15m"));

    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    let (result, attempts) = tokio::join!(
        async {
            let out =
                tokio::time::timeout(Duration::from_millis(75), flush_cache(&server.state, req))
                    .await;
            let _ = stop_tx.send(());
            out
        },
        async {
            let mut count = 0usize;
            loop {
                tokio::select! {
                    biased;
                    _ = &mut stop_rx => break,
                    msg = engine_in.recv() => {
                        if let Ok(EngineInbound::Utility(call)) = msg {
                            engine_out
                                .send_utility_reply(0, call.call_id, Ok(OpaqueValue::from(false)))
                                .await
                                .expect("reply false");
                            count += 1;
                        }
                    }
                }
            }
            count
        }
    );
    assert!(attempts >= 1, "expected at least one reset attempt");
    let status = result
        .expect("flush_cache must not oversleep past short grpc-timeout")
        .expect_err("short grpc-timeout must time out");
    assert_eq!(status.code(), Code::DeadlineExceeded);

    server.stop(Duration::from_secs(5)).expect("clean stop");
}
