use super::*;
use crate::routers::grpc::test_engine::mock_engine;

/// The predicate and the connect name the same runtimes. A connect
/// with a wire dials, and nothing listens here. A connect with none
/// refuses the name ahead of the dial.
#[tokio::test]
async fn the_client_has_a_wire_for_each_runtime_its_connect_takes() {
    let all = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ];
    for runtime in all {
        let refused = GrpcClient::connect("grpc://127.0.0.1:1", &runtime.to_string()).await;
        let refused = refused.err().map(|error| error.to_string());
        let refused = refused.expect("nothing listens");
        let takes_the_name = !refused.starts_with("Unknown runtime type");
        assert_eq!(
            GrpcClient::has_wire(runtime),
            takes_the_name,
            "{runtime}: {refused}"
        );
    }
}

/// On the gRPC SGLang lane, `first_token_grammar` clears `require_reasoning`
/// at build time (mirroring the ZMQ SGLang lane in `backend_client.rs`), while
/// leaving `require_reasoning` intact when the grammar is not led from the
/// first token.
#[tokio::test]
async fn sglang_grpc_build_clears_require_reasoning_for_first_token_grammar() {
    let (url, server) = mock_engine("test-model").await;
    let client = GrpcClient::connect(&url, "sglang")
        .await
        .expect("connect mock sglang engine");
    let body: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("chat request");

    for (require_reasoning, first_token_grammar, expected) in [
        (true, true, false),
        (true, false, true),
        (false, true, false),
        (false, false, false),
    ] {
        let built = client
            .build_chat_request(
                "req-1".to_string(),
                &body,
                "hi".to_string(),
                vec![1, 2],
                GenerateRequestBuildOptions {
                    require_reasoning,
                    first_token_grammar,
                    ..Default::default()
                },
            )
            .expect("build sglang chat request");
        let ProtoGenerateRequest::Sglang(req) = built else {
            panic!("expected SGLang request");
        };
        assert_eq!(
            req.require_reasoning, expected,
            "require_reasoning={require_reasoning}, first_token_grammar={first_token_grammar}"
        );
    }

    server.abort();
}
