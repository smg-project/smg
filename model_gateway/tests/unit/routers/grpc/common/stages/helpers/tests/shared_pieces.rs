//! The pieces every pipeline shares after dispatch: the media references attached once, the missing
//! stage reported by name.

use std::sync::Arc;

use llm_multimodal::MediaContentPart;
use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer, TokenizerRegistry};
use openai_protocol::{common::StringOrArray, generate::GenerateRequest, model_card::ModelCard};
use smg_grpc_client::VllmEngineClient;
use smg_worker::identity::basic::{ConnectionMode, WorkerType};
use symphony::{formats::qwen3, CallSyntax};
use tokio::task::JoinHandle;

use super::*;
use crate::routers::{
    common::snapshot::WorkerRegistry,
    grpc::{
        backend_client::BasicWorkerBuilder,
        client::GrpcClient,
        context::SharedComponents,
        multimodal::MediaPlan,
        regular::symphony::{template::Templates, Reading, StopRest},
        test_engine::mock_engine,
    },
};

/// A request context after worker selection and client acquisition: one
/// selected worker, a builder client on the mock engine, and the media
/// references of worker-side processing waiting to be attached.
async fn context_with_media_refs() -> (RequestContext, JoinHandle<()>) {
    let (url, server) = mock_engine("test-model").await;
    let client = VllmEngineClient::connect(&url)
        .await
        .expect("connect mock worker");
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::new(TokenizerRegistry::new()))),
        tokenizer_registry: Arc::new(TokenizerRegistry::new()),
        worker_registry: Arc::new(WorkerRegistry::new()),
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    });
    let request: GenerateRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "text": "Hello"
    }))
    .expect("a generate request");
    let mut ctx = RequestContext::for_generate(
        Arc::new(request),
        None,
        "test-model".to_string(),
        components,
    );
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url.replace("http://", "grpc://"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("test-model"))
            .build(),
    );
    ctx.state.workers = Some(WorkerSelection::Single {
        worker: worker.into(),
    });
    ctx.state.clients = Some(ClientSelection::Single {
        client: BackendClient::Grpc(GrpcClient::Vllm(client)),
    });
    ctx.state.multimodal_refs = Some(MediaPlan::new([MediaContentPart::ImageUrl {
        url: "data:image/png;base64,AAAA".to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }]));
    (ctx, server)
}

#[tokio::test]
async fn stops_removed_before_backend_resolution_are_not_backend_obligations() {
    let (mut ctx, server) = context_with_media_refs().await;
    let reading = Reading(Arc::new(qwen3(CallSyntax::Json)), false);
    let markers = [("<think>", 10), ("</think>", 11)];
    for (stream, skip, values, rewrite, keep) in [
        (false, false, &["Hello"][..], &[][..], true),
        (true, false, &["Hello"], &[], false),
        (true, true, &["Hello"], &[], false),
        (true, true, &["<bos>"], &[], true),
        (true, true, &["Hello <bos>"], &[], true),
        (true, false, &["Hello <bos>"], &[], false),
        (true, true, &["Hello", "<eos>"], &[], false),
        (true, false, &["Hello"], &[("<THINK>", 10)], true),
        (true, false, &["Hello"], &[("</THINK>", 11)], true),
        (true, true, &["Hello"], &[("<bos>", 11)], true),
    ] {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(
            MockTokenizer::new()
                .with_tokens(&markers)
                .with_tokens(rewrite),
        );
        for (marker, id) in markers {
            assert_eq!(tokenizer.token_to_id(marker), Some(id));
        }
        let values: Vec<String> = values.iter().map(|value| value.to_string()).collect();
        let stop = StringOrArray::Array(values.clone());
        let decoder = utils::create_stop_decoder(&tokenizer, Some(&stop), None, skip, false, false);
        ctx.state.response.stop_rest =
            StopRest::prepare(Some(&reading), None, || false, stream, "", false, &decoder);
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm_proto::GenerateRequest {
            sampling_params: Some(vllm_proto::SamplingParams {
                stop: values.clone(),
                stop_token_ids: vec![7],
                ..Default::default()
            }),
            ..Default::default()
        }));
        finish_generate_request(&mut ctx, &mut request, false, "test").expect("finished");
        let ProtoGenerateRequest::Vllm(wire) = request else {
            panic!("a vLLM request");
        };
        let params = wire.sampling_params.expect("sampling parameters");
        assert_eq!(params.stop_token_ids, [7]);
        let expected = if keep { values.as_slice() } else { &[] };
        assert_eq!(
            params.stop, expected,
            "stream={stream} skip={skip} {values:?} {rewrite:?}"
        );
        let reported = &ctx.state.response.router_stop_obligations;
        assert!(reported.is_empty(), "stream={stream} reported {reported:?}");
    }
    server.abort();
}

/// The media references are attached by the finishing every request
/// builder shares, once: the request built first carries them and the
/// context records the forwarding; the plan is taken, so a request
/// finished after it carries none.
#[tokio::test]
async fn finishing_attaches_the_media_references_once() {
    let (mut ctx, server) = context_with_media_refs().await;

    let mut request = ProtoGenerateRequest::Vllm(Box::default());
    finish_generate_request(&mut ctx, &mut request, false, "a_builder").expect("finished");
    assert!(
        request.has_vllm_media_refs(),
        "the first request carries the references"
    );
    assert!(ctx.state.media_refs_forwarded);
    assert!(ctx.state.multimodal_refs.is_none(), "the plan is taken");

    let mut again = ProtoGenerateRequest::Vllm(Box::default());
    finish_generate_request(&mut ctx, &mut again, false, "a_builder").expect("finished");
    assert!(!again.has_vllm_media_refs(), "attached once");
    server.abort();
}

/// The finishing sets on the wire the media references worker selection
/// kept for the request, in place of assembling its plan again, and takes
/// them with the plan; with none kept, the wire carries the plan's
/// assembly.
#[tokio::test]
async fn finishing_sets_the_media_references_selection_kept() {
    let (mut ctx, server) = context_with_media_refs().await;
    let kept = vllm_proto::MediaRefs {
        items: vec![vllm_proto::MediaRef {
            url: "https://kept.test/1.png".to_string(),
            ..Default::default()
        }],
    };
    ctx.state.assembled_media_refs = Some(kept.clone());
    let mut request = ProtoGenerateRequest::Vllm(Box::default());
    finish_generate_request(&mut ctx, &mut request, false, "a_builder").expect("finished");
    let ProtoGenerateRequest::Vllm(wire) = &request else {
        panic!("a vLLM request");
    };
    assert_eq!(wire.media_refs.as_ref(), Some(&kept), "the kept list");
    assert!(ctx.state.assembled_media_refs.is_none(), "taken");

    let (mut ctx, other) = context_with_media_refs().await;
    let assembly = assemble_media_refs(ctx.state.multimodal_refs.as_ref().expect("a plan"))
        .expect("the plan assembles");
    let mut request = ProtoGenerateRequest::Vllm(Box::default());
    finish_generate_request(&mut ctx, &mut request, false, "a_builder").expect("finished");
    let ProtoGenerateRequest::Vllm(wire) = &request else {
        panic!("a vLLM request");
    };
    assert_eq!(wire.media_refs.as_ref(), Some(&assembly), "the assembly");
    server.abort();
    other.abort();
}

/// A request whose preparation left no multimodal intermediate assembles
/// nothing: the helper answers before it needs the builder client or the
/// budget behind it, so it answers the same with the clients taken away.
/// (The media references the fixture carries are worker-side work for the
/// finishing, not an intermediate.)
#[tokio::test]
async fn without_an_intermediate_nothing_is_assembled() {
    let (mut ctx, server) = context_with_media_refs().await;
    ctx.state.clients = None;
    let assembled = assemble_prompt_media(&mut ctx, "a_builder")
        .await
        .expect("assembled");
    assert!(assembled.is_none());
    server.abort();
}

/// Before the clients are acquired, the finishing answers the one failure
/// of a missing client selection, a 500 under its code.
#[tokio::test]
async fn without_acquired_clients_the_finishing_reports_the_missing_stage() {
    let (mut ctx, server) = context_with_media_refs().await;
    ctx.state.clients = None;
    let mut request = ProtoGenerateRequest::Vllm(Box::default());
    let failure = match finish_generate_request(&mut ctx, &mut request, false, "a_builder") {
        Ok(()) => panic!("finished without clients"),
        Err(failure) => failure,
    };
    assert_eq!(failure.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    let body = axum::body::to_bytes(failure.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("json error body");
    assert_eq!(
        body["error"]["code"], "client_acquisition_not_completed",
        "{body}"
    );
    server.abort();
}
