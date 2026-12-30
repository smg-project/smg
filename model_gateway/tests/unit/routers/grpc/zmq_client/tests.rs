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
            ("attn_dp_size".to_string(), "16".to_string()),
        ])
    );
    assert_eq!(
        tokenspeed_running_window(80, 1),
        HashMap::from([("max_num_seqs".to_string(), "80".to_string())])
    );
    assert!(tokenspeed_running_window(0, 16).is_empty());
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

#[tokio::test]
async fn configured_timeout_demotes_a_child_before_an_unrelated_add() {
    use std::time::Duration;

    use engine_zmq_client::{
        codec::{decode_msgpack, encode_msgpack},
        mock_engine::{connect_to_frontend, tokenspeed_cache_ready_response, MOCK_DEADLINE},
        protocol::tokenspeed::{output::BatchTokenIDOutSlim, request::TokenSpeedRequestType},
        EngineId,
    };
    use http::HeaderMap;
    use smg_worker::{
        connection::engine::{EngineConnector, ZmqLink},
        identity::basic::{RuntimeType, WorkerType},
    };

    use crate::routers::grpc::backend_client::{BackendClient, BackendConnector};

    const ISOLATED: &str = "SMG_TEST_CHILD_IDLE_TIMEOUT";
    if std::env::var_os(ISOLATED).is_none() {
        let thread = std::thread::current();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", thread.name().unwrap(), "--nocapture"])
            .env(ISOLATED, "1")
            .env("SMG_TOKENSPEED_SESSION_CACHE", "demote")
            .env("SMG_TOKENSPEED_CHILD_IDLE_TIMEOUT_SECS", "3")
            .env_remove("SMG_TOKENSPEED_SESSION_ID_HEADER")
            .env_remove("SMG_TOKENSPEED_PARENT_SESSION_ID_HEADER")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let port = portpicker::pick_unused_port().unwrap();
    let handshake = format!("tcp://127.0.0.1:{port}");
    let link = ZmqLink {
        base_url: handshake.clone(),
        model_id: "m".into(),
        runtime: RuntimeType::TokenSpeed,
        worker_type: WorkerType::Regular,
        handshake_address: None,
        engine_count: Some(1),
        pinned_by_rank: false,
        startup: MOCK_DEADLINE,
        request_timeout: None,
    };
    let (connection, engine) = tokio::join!(
        BackendConnector.connect_zmq(link),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            tokenspeed_cache_ready_response()
        ),
    );
    let client = connection.unwrap().downcast_arc::<BackendClient>().unwrap();
    let BackendClient::Zmq(client) = client.as_ref() else {
        panic!("expected a ZMQ connection");
    };
    let mut engine = engine.unwrap();
    let submit = async |id: &str, parent: Option<&str>| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-session-id", id.parse().unwrap());
        if let Some(parent) = parent {
            headers.insert("x-smg-parent-session-id", parent.parse().unwrap());
        }
        let session = CacheSessionHeaders::new(Some(&headers));
        let req = ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed_proto::GenerateRequest {
            request_id: id.into(),
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: vec![1],
                ..Default::default()
            }),
            sampling_params: Some(Default::default()),
            stream: true,
            ..Default::default()
        }));
        generate(client, req, Some(&session), CountAtSend::default())
            .await
            .unwrap()
    };

    let mut child = submit("child", Some("parent")).await;
    let add = engine.recv_request().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(&add[0]),
        Some(TokenSpeedRequestType::Add)
    );
    let done = BatchTokenIDOutSlim {
        rids: vec!["child".into()],
        output_ids: vec![vec![2]],
        finished_reasons: vec!["length".into()],
        prompt_tokens: vec![1],
        completion_tokens: vec![1],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        ..Default::default()
    };
    engine
        .send_output(vec![encode_msgpack(&done).unwrap().into()])
        .await
        .unwrap();
    tokio::time::timeout(MOCK_DEADLINE, async {
        while let Some(item) = child.next().await {
            item.unwrap();
        }
    })
    .await
    .unwrap();

    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(3)).await;
    tokio::time::resume();
    let _stream = tokio::time::timeout(Duration::from_secs(5), submit("other", None))
        .await
        .expect("submit waited for the control reply");
    let hint = engine.recv_request().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(&hint[0]),
        Some(TokenSpeedRequestType::Control)
    );
    let (_, method, args): (i64, String, serde_json::Value) = decode_msgpack(&hint[1]).unwrap();
    assert_eq!(method, "demote_sessions");
    assert_eq!(
        args,
        serde_json::json!([{"session_ids":["child"],"ended":false}])
    );
    let next = engine.recv_request().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(&next[0]),
        Some(TokenSpeedRequestType::Add)
    );
}
