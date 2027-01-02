use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, WorkerType, NIXL_CONNECTOR},
    test_support::{counting_url_and_metadata_reads, no_health_check},
};

use super::*;
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
use crate::routers::grpc::testing::bytes_allocated_during;
use crate::routers::{
    common::snapshot::test_support::registry_with,
    grpc::{
        backend_client::BasicWorkerBuilder,
        context::EncodeWorkerAssignment,
        multimodal::{config::MultimodalConfigRegistry, settings::MultimodalSettings},
    },
};

const MODEL: &str = "qwen3-vl";

fn image_url(url: &str) -> MediaContentPart {
    MediaContentPart::ImageUrl {
        url: url.to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }
}

fn plan(parts: Vec<MediaContentPart>) -> MediaPlan {
    MediaPlan::new(parts)
}

fn base64_image(data: &str) -> MediaContentPart {
    MediaContentPart::ImageBase64 {
        media_type: "image/png".to_string(),
        data: Arc::new(data.to_string()),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }
}

fn base64_audio(data: &str) -> MediaContentPart {
    MediaContentPart::AudioBase64 {
        media_type: "audio/wav".to_string(),
        data: Arc::new(data.to_string()),
        uuid: None,
    }
}

fn expandable_placeholders() -> PlaceholderTokens {
    let mut placeholders = PlaceholderTokens::default();
    placeholders.insert(Modality::Image, "<|image_pad|>".to_string());
    placeholders.set_worker_expandable(Modality::Image, true);
    placeholders
}

fn components(mode: MmProcessingMode) -> MultimodalComponents {
    let mut components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .expect("components");
    components.processing = mode;
    assert!(!components.drain_fetches_on_error);
    components
}

fn worker(
    url: &str,
    runtime: RuntimeType,
    connection: ConnectionMode,
    labels: &[(&str, &str)],
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .runtime_type(runtime)
        .connection_mode(connection)
        .health_config(no_health_check());
    for (key, value) in labels {
        builder = builder.label(*key, *value);
    }
    Arc::new(builder.build())
}

fn capable(url: &str) -> Arc<dyn Worker> {
    worker(
        url,
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, "inprocess"),
            (MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data"),
        ],
    )
}

type AcceptCase = (
    RuntimeType,
    ConnectionMode,
    &'static [(&'static str, &'static str)],
    bool,
);

#[test]
fn accepts_only_supported_labeled_grpc_workers() {
    let cases: [AcceptCase; 8] = [
        (
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            &[(MM_PROCESSOR_LABEL, "inprocess")],
            true,
        ),
        (
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            &[(MM_PROCESSOR_LABEL, "")],
            false,
        ),
        (RuntimeType::Vllm, ConnectionMode::Grpc, &[], false),
        (
            RuntimeType::Vllm,
            ConnectionMode::Zmq,
            &[(MM_PROCESSOR_LABEL, "inprocess")],
            false,
        ),
        (
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            &[(MM_PROCESSOR_LABEL, "inprocess")],
            false,
        ),
        (
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            &[(MM_PROCESSOR_LABEL, "smg")],
            true,
        ),
        (RuntimeType::Sglang, ConnectionMode::Grpc, &[], false),
        (
            RuntimeType::Sglang,
            ConnectionMode::Zmq,
            &[(MM_PROCESSOR_LABEL, "smg")],
            false,
        ),
    ];
    for (i, (runtime, connection, labels, expected)) in cases.into_iter().enumerate() {
        let scheme = if connection == ConnectionMode::Zmq {
            format!("ipc:///tmp/smg-refs-{i}.ipc")
        } else {
            format!("grpc://127.0.0.1:{}", 9100 + i)
        };
        let w = worker(&scheme, runtime, connection, labels);
        assert_eq!(worker_accepts_media_refs(w.as_ref()), expected, "case {i}");
    }
}

#[test]
fn an_inline_payload_whose_header_the_request_got_wrong_is_refused_at_the_door() {
    fn clip(media_type: &str, data: &str) -> MediaContentPart {
        MediaContentPart::AudioBase64 {
            media_type: media_type.to_string(),
            data: data.to_string().into(),
            uuid: None,
        }
    }
    fn image(media_type: &str, data: &str) -> MediaContentPart {
        MediaContentPart::ImageBase64 {
            media_type: media_type.to_string(),
            data: data.to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }
    }
    let refused = |part: MediaContentPart, url: &str| {
        assert_eq!(
            check_forwarded_references(&plan(vec![part])),
            Err(MmRefsError::InvalidReference {
                index: 0,
                cause: format!("invalid media URL: {url}"),
            }),
            "{url}"
        );
    };
    refused(
        clip("audio/audio/wav", "UklG"),
        "data:audio/audio/wav;base64,UklG",
    );
    refused(clip("audio/", "UklG"), "data:audio/;base64,UklG");
    refused(clip("audio/+x", "UklG"), "data:audio/+x;base64,UklG");
    refused(image("jpeg", "AAAA"), "data:jpeg;base64,AAAA");
    refused(
        clip("audio/wav;rate=16000", "UklG"),
        "data:audio/wav;rate=16000;base64,UklG",
    );
    refused(image("image/png ", "AAAA"), "data:image/png ;base64,AAAA");
    refused(
        clip("audio/wav", " data:audio/wav;base64,UklG"),
        "data:audio/wav;base64, data:audio/wav;base64,UklG",
    );
    refused(
        image("image/png", "DATA:image/png;base64,AAAA"),
        "data:image/png;base64,DATA:image/png;base64,AAAA",
    );
    let long = "A".repeat(200);
    let Err(MmRefsError::InvalidReference { cause, .. }) =
        check_forwarded_references(&plan(vec![clip("audio/x/y", &long)]))
    else {
        panic!("a doubled header is refused");
    };
    assert_eq!(
        cause.len(),
        "invalid media URL: ".len() + URL_ECHO_CHARS + 3
    );
    assert!(cause.ends_with("..."));
    for part in [
        clip("audio/wav", "UklG"),
        clip("audio/WAV", "UklG"),
        clip("audio/x-wav", "UklG"),
        clip("audio/xyz", "not base64 at all"),
        image("image/svg+xml", "PHN2Zz4="),
    ] {
        check_forwarded_references(&plan(vec![part])).expect("a well-formed header passes");
    }
}

#[test]
fn a_reference_no_engine_serves_is_refused_at_the_door() {
    let components = components(MmProcessingMode::Worker);
    let registry = registry_with(vec![]);
    let worker_only = PlaceholderTokens::worker_only();
    let long = format!(" data:image/png;base64,{}", "A".repeat(200));
    let long_echo = format!("invalid media URL: {}...", &long[..64]);
    for (part, cause) in [
        (image_url(""), "invalid media URL: "),
        (image_url("   "), "invalid media URL:    "),
        (
            image_url(" data:image/png;base64,AQ=="),
            "invalid media URL:  data:image/png;base64,AQ==",
        ),
        (image_url(&long), long_echo.as_str()),
        (
            image_url("\u{1}data:image/png;base64,AQ=="),
            "invalid media URL: \u{1}data:image/png;base64,AQ==",
        ),
        (
            image_url("\u{7f}data:image/png;base64,AQ=="),
            "invalid media URL: \u{7f}data:image/png;base64,AQ==",
        ),
        (
            image_url("\u{9b}https://a/1.png"),
            "invalid media URL: \u{9b}https://a/1.png",
        ),
        (
            image_url("data:image/png,%89PNG%0D%0A"),
            "data URL parse error: only base64 encoded data URLs are supported",
        ),
        (
            image_url("data:image/png;base64;charset=x,AQ=="),
            "data URL parse error: only base64 encoded data URLs are supported",
        ),
        (
            image_url("data:image/png;base64,"),
            "data URL parse error: empty payload",
        ),
        (base64_image(""), "data URL parse error: empty payload"),
    ] {
        let error = resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &plan(vec![part]),
            &worker_only,
        )
        .expect_err(cause);
        assert_eq!(error.code(), "invalid_multimodal_request", "{cause}");
        assert_eq!(error.to_string(), format!("media item 0: {cause}"));
    }
    for part in [
        image_url("data:image/png;base64,AQ=="),
        image_url("data:image/png;charset=x;base64,AQ=="),
        image_url("data:image/png;charset=x;name=a.png;base64,AQ=="),
        image_url("https://a/1.png"),
        base64_image("AQ=="),
    ] {
        assert_eq!(
            resolve_mm_processing(
                &components,
                &registry,
                MODEL,
                &plan(vec![part]),
                &worker_only
            )
            .expect("a well-formed reference forwards"),
            MmProcessing::Worker
        );
    }
}

#[test]
fn schemes_label_is_parsed_case_insensitively() {
    let w = worker(
        "grpc://127.0.0.1:9200",
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[(MM_MEDIA_REF_SCHEMES_LABEL, "HTTP, https ,data,")],
    );
    let schemes = &w.metadata().media_ref_schemes;
    assert_eq!(schemes.stated().count(), 3);
    assert!(schemes.takes("http") && schemes.takes("https") && schemes.takes("data"));
}

#[test]
fn a_model_without_a_spec_goes_to_a_capable_worker_or_is_refused() {
    let worker_only = PlaceholderTokens::worker_only();
    let plan_ok = plan(vec![image_url("https://a/1.png")]);
    assert!(worker_only.worker_expandable(Modality::Image));

    assert_eq!(
        resolve_mm_processing(
            &components(MmProcessingMode::Worker),
            &registry_with(vec![]),
            MODEL,
            &plan_ok,
            &worker_only
        )
        .expect("worker placement forwards"),
        MmProcessing::Worker
    );
    let auto = components(MmProcessingMode::Auto);
    assert_eq!(
        resolve_mm_processing(
            &auto,
            &registry_with(vec![capable("grpc://127.0.0.1:9450")]),
            MODEL,
            &plan_ok,
            &worker_only
        )
        .expect("a uniform capable fleet forwards"),
        MmProcessing::Worker
    );
    for (registry, placement) in [
        (registry_with(vec![]), &auto),
        (
            registry_with(vec![capable("grpc://127.0.0.1:9451")]),
            &components(MmProcessingMode::Router),
        ),
    ] {
        let err = resolve_mm_processing(placement, &registry, MODEL, &plan_ok, &worker_only)
            .expect_err("nothing processes the media");
        assert_eq!(err, MmRefsError::RouterSpecMissing);
        assert_eq!(err.code(), "multimodal_not_supported");
        assert!(err.to_string().contains("no media spec"), "{err}");
    }
}

#[test]
fn a_request_that_states_a_video_rate_is_still_forwarded() {
    let request: openai_protocol::chat::ChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "media_io_kwargs": {"video": {"fps": 2}},
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://a/1.mp4"}}
            ]}]
        }))
        .unwrap();
    let plan = super::super::media_plan_chat(&request.messages, &request.other);
    assert_eq!(plan.request_video_fps(), Some(2.0));
    let registry = registry_with(vec![capable("grpc://127.0.0.1:9452")]);

    for mode in [MmProcessingMode::Worker, MmProcessingMode::Auto] {
        assert_eq!(
            resolve_mm_processing(
                &components(mode),
                &registry,
                MODEL,
                &plan,
                &PlaceholderTokens::worker_only()
            )
            .expect("a stated rate refuses no request"),
            MmProcessing::Worker,
            "{mode:?}"
        );
    }
}

#[test]
fn router_mode_never_forwards() {
    let registry = registry_with(vec![capable("grpc://127.0.0.1:9300")]);
    let resolved = resolve_mm_processing(
        &components(MmProcessingMode::Router),
        &registry,
        MODEL,
        &plan(vec![image_url("https://a/1.png")]),
        &expandable_placeholders(),
    )
    .expect("router mode resolves");
    assert_eq!(resolved, MmProcessing::Router);
}

#[test]
fn auto_forwards_only_for_a_uniform_capable_fleet() {
    let placeholders = expandable_placeholders();
    let plan_ok = plan(vec![image_url("https://a/1.png")]);
    let components = components(MmProcessingMode::Auto);

    let uniform = registry_with(vec![
        capable("grpc://127.0.0.1:9400"),
        capable("grpc://127.0.0.1:9401"),
    ]);
    assert_eq!(
        resolve_mm_processing(&components, &uniform, MODEL, &plan_ok, &placeholders)
            .expect("resolves"),
        MmProcessing::Worker
    );

    let mixed = registry_with(vec![
        capable("grpc://127.0.0.1:9402"),
        worker(
            "grpc://127.0.0.1:9403",
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            &[],
        ),
    ]);
    assert_eq!(
        resolve_mm_processing(&components, &mixed, MODEL, &plan_ok, &placeholders)
            .expect("resolves"),
        MmProcessing::Router
    );

    let empty = registry_with(vec![]);
    assert_eq!(
        resolve_mm_processing(&components, &empty, MODEL, &plan_ok, &placeholders)
            .expect("resolves"),
        MmProcessing::Router
    );
}

#[test]
fn auto_processes_in_the_router_for_an_encode_prefill_decode_pool() {
    let placeholders = expandable_placeholders();
    let plan_ok = plan(vec![image_url("https://a/1.png")]);
    let components = components(MmProcessingMode::Auto);
    let encode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9410")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Encode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .label(MM_PROCESSOR_LABEL, "inprocess")
            .label(MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data")
            .health_config(no_health_check())
            .build(),
    );
    let epd = registry_with(vec![
        capable("grpc://127.0.0.1:9411"),
        capable("grpc://127.0.0.1:9412"),
        encode,
    ]);
    assert_eq!(
        resolve_mm_processing(&components, &epd, MODEL, &plan_ok, &placeholders).expect("resolves"),
        MmProcessing::Router
    );
}

#[test]
fn auto_falls_back_for_hints_and_unopted_models() {
    let components = components(MmProcessingMode::Auto);
    let registry = registry_with(vec![capable("grpc://127.0.0.1:9500")]);

    let hinted = plan(vec![MediaContentPart::ImageUrl {
        url: "https://a/1.png".to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: Some(512),
    }]);
    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &hinted,
            &expandable_placeholders()
        )
        .expect("resolves"),
        MmProcessing::Router
    );

    let mut unopted = PlaceholderTokens::default();
    unopted.insert(Modality::Image, "<|image|>".to_string());
    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &plan(vec![image_url("https://a/1.png")]),
            &unopted
        )
        .expect("resolves"),
        MmProcessing::Router
    );
}

#[test]
fn worker_mode_refuses_a_fleet_that_processes_no_media_references() {
    use crate::routers::common::retry::is_retryable_response;

    let components = components(MmProcessingMode::Worker);
    let plan_ok = plan(vec![image_url("https://a/1.png")]);
    let placeholders = expandable_placeholders();
    let plain = |url: &str| worker(url, RuntimeType::Vllm, ConnectionMode::Grpc, &[]);

    let none_capable = registry_with(vec![
        plain("grpc://127.0.0.1:9800"),
        plain("grpc://127.0.0.1:9801"),
    ]);
    let err = resolve_mm_processing(&components, &none_capable, MODEL, &plan_ok, &placeholders)
        .expect_err("no worker processes media references");
    assert_eq!(
        err,
        MmRefsError::NoCapableWorker {
            model: MODEL.to_string(),
            workers: 2,
        }
    );
    assert_eq!(err.code(), "no_media_ref_capable_worker");
    let message = err.to_string();
    assert!(
        message.contains("--mm-processing worker") && message.contains("2 registered worker"),
        "{message}"
    );
    let response = err.into_response();
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers()[error::HEADER_X_SMG_ERROR_CODE],
        "no_media_ref_capable_worker"
    );
    assert!(
        !is_retryable_response(&response),
        "a capability verdict is terminal for the retry layer"
    );
    assert!(
        placement::refusal_reason(&response).is_some(),
        "the refusal's line names its reason"
    );

    let other_engine = registry_with(vec![worker(
        "grpc://127.0.0.1:9802",
        RuntimeType::TokenSpeed,
        ConnectionMode::Grpc,
        &[],
    )]);
    assert!(matches!(
        resolve_mm_processing(&components, &other_engine, MODEL, &plan_ok, &placeholders),
        Err(MmRefsError::NoCapableWorker { workers: 1, .. })
    ));

    let encode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9805")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Encode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let epd = registry_with(vec![plain("grpc://127.0.0.1:9806"), encode]);
    assert_eq!(
        resolve_mm_processing(&components, &epd, MODEL, &plan_ok, &placeholders)
            .expect("an encode-prefill-decode pool is selection's to refuse"),
        MmProcessing::Worker
    );

    let mixed = registry_with(vec![
        plain("grpc://127.0.0.1:9803"),
        capable("grpc://127.0.0.1:9804"),
    ]);
    assert_eq!(
        resolve_mm_processing(&components, &mixed, MODEL, &plan_ok, &placeholders)
            .expect("one capable worker is enough: selection picks it"),
        MmProcessing::Worker
    );

    let hinted = plan(vec![MediaContentPart::ImageUrl {
        url: "https://a/1.png".to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: Some(512),
    }]);
    assert_eq!(
        resolve_mm_processing(&components, &none_capable, MODEL, &hinted, &placeholders)
            .expect("the router applies the hint itself"),
        MmProcessing::Router
    );

    let mut unopted = PlaceholderTokens::default();
    unopted.insert(Modality::Image, "<|image|>".to_string());
    let fault = resolve_mm_processing(&components, &mixed, MODEL, &plan_ok, &unopted)
        .expect_err("an unopted model is the request's fault");
    assert_eq!(
        fault.code(),
        "multimodal_worker_processing_unsupported_model"
    );
    assert_eq!(
        fault.into_response().status(),
        http::StatusCode::BAD_REQUEST
    );
}

#[test]
fn models_without_media_processing_names_vision_pools_with_no_capable_worker() {
    fn typed_worker_of(
        model: &str,
        url: &str,
        labels: &[(&str, &str)],
        worker_type: WorkerType,
    ) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .worker_type(worker_type)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check());
        for (key, value) in labels {
            builder = builder.label(*key, *value);
        }
        Arc::new(builder.build())
    }
    fn worker_of(model: &str, url: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
        typed_worker_of(model, url, labels, WorkerType::Regular)
    }
    let vision = [(SUPPORTS_VISION_LABEL, "true")];
    let vision_capable = [
        (SUPPORTS_VISION_LABEL, "true"),
        (MM_PROCESSOR_LABEL, "inprocess"),
    ];
    let text_only = [(SUPPORTS_VISION_LABEL, "false")];

    let workers: Vec<Arc<dyn Worker>> = vec![
        worker_of("vl-b", "grpc://127.0.0.1:9900", &vision),
        worker_of("vl-b", "grpc://127.0.0.1:9901", &vision),
        worker_of("vl-a", "grpc://127.0.0.1:9902", &vision),
        worker_of("vl-a", "grpc://127.0.0.1:9903", &vision_capable),
        worker_of("text", "grpc://127.0.0.1:9904", &text_only),
        worker_of("legacy", "grpc://127.0.0.1:9905", &[]),
        typed_worker_of(
            "vl-epd",
            "grpc://127.0.0.1:9906",
            &vision,
            WorkerType::Prefill,
        ),
        typed_worker_of(
            "vl-epd",
            "grpc://127.0.0.1:9907",
            &vision,
            WorkerType::Decode,
        ),
        typed_worker_of("vl-epd", "grpc://127.0.0.1:9908", &[], WorkerType::Encode),
    ];
    assert_eq!(
        models_without_media_processing(MmProcessingMode::Worker, &workers),
        vec!["vl-b".to_string()]
    );
    let pool_of = |model: &str| {
        workers
            .iter()
            .filter(move |worker| worker.model_id() == model)
            .collect::<Vec<_>>()
    };
    assert!(registration_lacks_media_processing(
        workers[0].as_ref(),
        pool_of("vl-b").into_iter()
    ));
    assert!(!registration_lacks_media_processing(
        workers[6].as_ref(),
        pool_of("vl-epd").into_iter()
    ));
    assert!(!registration_lacks_media_processing(
        workers[3].as_ref(),
        pool_of("vl-a").into_iter()
    ));
    assert!(registration_lacks_media_processing(
        workers[2].as_ref(),
        pool_of("vl-a").into_iter()
    ));
    assert!(pool_processes_media_refs(pool_of("vl-a").into_iter()));
    assert!(!pool_processes_media_refs(pool_of("vl-b").into_iter()));
    assert!(pool_has_encode_worker(pool_of("vl-epd").into_iter()));
    assert!(!pool_has_encode_worker(pool_of("vl-a").into_iter()));
    for placement in [MmProcessingMode::Auto, MmProcessingMode::Router] {
        assert!(models_without_media_processing(placement, &workers).is_empty());
    }
    assert!(models_without_media_processing(MmProcessingMode::Worker, &[]).is_empty());

    assert!(vision_worker_without_media_processing(workers[0].as_ref()));
    assert!(!vision_worker_without_media_processing(workers[3].as_ref()));
    assert!(!vision_worker_without_media_processing(workers[4].as_ref()));
    assert!(!vision_worker_without_media_processing(workers[5].as_ref()));
}

#[test]
fn worker_mode_is_strict() {
    let components = components(MmProcessingMode::Worker);
    let registry = registry_with(vec![]);
    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &plan(vec![image_url("https://a/1.png")]),
            &expandable_placeholders()
        )
        .expect("resolves"),
        MmProcessing::Worker
    );

    let mut unopted = PlaceholderTokens::default();
    unopted.insert(Modality::Image, "<|image|>".to_string());
    let err = resolve_mm_processing(
        &components,
        &registry,
        MODEL,
        &plan(vec![image_url("https://a/1.png")]),
        &unopted,
    )
    .expect_err("unopted model is refused");
    assert_eq!(err.code(), "multimodal_worker_processing_unsupported_model");

    let inline = plan(vec![MediaContentPart::ImageData {
        data: vec![0, 1, 2],
        mime_type: None,
        uuid: None,
        detail: None,
    }]);
    let err = resolve_mm_processing(
        &components,
        &registry,
        MODEL,
        &inline,
        &expandable_placeholders(),
    )
    .expect_err("inline bytes are refused by name");
    assert_eq!(err, MmRefsError::UnsupportedPart("inline image bytes"));
}

fn hinted_image(url: &str, max_long_side_pixel: u32) -> MediaContentPart {
    MediaContentPart::ImageUrl {
        url: url.to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: Some(max_long_side_pixel),
    }
}

fn hinted_video(url: &str, fps: Option<f64>, max_long_side_pixel: Option<u32>) -> MediaContentPart {
    MediaContentPart::VideoUrl {
        url: url.to_string().into(),
        detail: None,
        uuid: None,
        fps,
        max_long_side_pixel,
    }
}

#[test]
fn worker_mode_preprocesses_hinted_items_itself() {
    let components = components(MmProcessingMode::Worker);
    let registry = registry_with(vec![capable("grpc://127.0.0.1:9700")]);
    let placeholders = expandable_placeholders();

    for (name, hinted) in [
        (
            "image long side",
            plan(vec![hinted_image("https://a/1.png", 504)]),
        ),
        (
            "video fps",
            plan(vec![hinted_video("https://a/c.mp4", Some(1.0), None)]),
        ),
        (
            "video long side",
            plan(vec![hinted_video("https://a/c.mp4", None, Some(504))]),
        ),
        (
            "one hinted item among plain ones",
            plan(vec![
                image_url("https://a/1.png"),
                hinted_video("https://a/c.mp4", Some(2.0), None),
            ]),
        ),
    ] {
        assert_eq!(
            resolve_mm_processing(&components, &registry, MODEL, &hinted, &placeholders)
                .unwrap_or_else(|err| panic!("{name}: {err}")),
            MmProcessing::Router,
            "{name}"
        );
    }

    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &plan(vec![image_url("https://a/1.png")]),
            &placeholders
        )
        .expect("plain items forward"),
        MmProcessing::Worker
    );

    let mut unopted = PlaceholderTokens::default();
    unopted.insert(Modality::Image, "<|image|>".to_string());
    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &plan(vec![hinted_image("https://a/1.png", 252)]),
            &unopted
        )
        .expect("the router processes it"),
        MmProcessing::Router
    );

    let inline = MediaContentPart::ImageData {
        data: vec![0, 1, 2],
        mime_type: None,
        uuid: None,
        detail: None,
    };
    for parts in [
        vec![hinted_image("https://a/1.png", 504), inline.clone()],
        vec![inline.clone(), hinted_image("https://a/1.png", 504)],
    ] {
        assert_eq!(
            resolve_mm_processing(&components, &registry, MODEL, &plan(parts), &placeholders)
                .expect_err("inline bytes are refused"),
            MmRefsError::UnsupportedPart("inline image bytes")
        );
    }

    let err = resolve_mm_processing(
        &components,
        &registry,
        MODEL,
        &plan(vec![hinted_image("https://a/1.png", 504)]),
        &PlaceholderTokens::worker_only(),
    )
    .expect_err("no pipeline applies the hint");
    assert_eq!(err.code(), "multimodal_hint_unsupported_in_worker_mode");
    assert!(
        err.to_string().contains("cannot apply them itself"),
        "{err}"
    );

    let audio = MediaContentPart::AudioUrl {
        url: "https://a/x.wav".to_string().into(),
        uuid: None,
    };
    let mut with_audio = expandable_placeholders();
    with_audio.insert(Modality::Audio, "<|audio_pad|>".to_string());
    with_audio.set_worker_expandable(Modality::Audio, true);
    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &plan(vec![hinted_image("https://a/1.png", 504), audio.clone()]),
            &with_audio,
        )
        .expect("the router can apply the hint and serve audio"),
        MmProcessing::Router
    );
    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry,
            MODEL,
            &plan(vec![audio]),
            &with_audio
        )
        .expect("plain audio forwards"),
        MmProcessing::Worker
    );
}

fn applies_hints_and_detail(url: &str) -> Arc<dyn Worker> {
    worker(
        url,
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR),
            (MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data"),
            (MM_ITEM_HINTS_LABEL, "true"),
            (MM_ITEM_DETAIL_LABEL, "true"),
        ],
    )
}

fn applies_hints(url: &str) -> Arc<dyn Worker> {
    worker(
        url,
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR),
            (MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data"),
            (MM_ITEM_HINTS_LABEL, "true"),
        ],
    )
}

fn applies_no_hints(url: &str) -> Arc<dyn Worker> {
    worker(
        url,
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, "inprocess"),
            (MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data"),
            (MM_ITEM_HINTS_LABEL, "false"),
        ],
    )
}

fn sglang_claiming_hints(url: &str) -> Arc<dyn Worker> {
    worker(
        url,
        RuntimeType::Sglang,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR),
            (MM_ITEM_HINTS_LABEL, "true"),
        ],
    )
}

fn hinted_plan() -> MediaPlan {
    plan(vec![
        hinted_image("https://a/1.png", 504),
        hinted_video("https://a/1.mp4", Some(2.0), Some(1008)),
    ])
}

fn image_and_video_placeholders() -> PlaceholderTokens {
    let mut placeholders = expandable_placeholders();
    placeholders.insert(Modality::Video, "<|video_pad|>".to_string());
    placeholders.set_worker_expandable(Modality::Video, true);
    placeholders
}

#[test]
fn only_a_vllm_worker_that_advertises_the_label_applies_hints() {
    assert!(worker_applies_hints(
        applies_hints("grpc://127.0.0.1:9900").as_ref()
    ));
    for (name, other) in [
        ("label false", applies_no_hints("grpc://127.0.0.1:9901")),
        ("no label", capable("grpc://127.0.0.1:9902")),
        ("SGLang", sglang_claiming_hints("grpc://127.0.0.1:9903")),
    ] {
        assert!(!worker_applies_hints(other.as_ref()), "{name}");
    }
    assert!(
        worker_accepts_media_refs(sglang_claiming_hints("grpc://127.0.0.1:9904").as_ref()),
        "the SGLang worker processes references, so it counts in the fleet verdict"
    );
}

#[test]
fn worker_mode_forwards_hints_to_a_fleet_whose_media_workers_all_apply_them() {
    let components = components(MmProcessingMode::Worker);
    let placeholders = image_and_video_placeholders();
    let resolve = |fleet: &WorkerRegistry, plan: &MediaPlan| {
        resolve_mm_processing(&components, fleet, MODEL, plan, &placeholders).expect("resolves")
    };
    let applying = registry_with(vec![
        applies_hints("grpc://127.0.0.1:9910"),
        applies_hints("grpc://127.0.0.1:9911"),
    ]);
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let resolved = metrics::with_local_recorder(&recorder, || resolve(&applying, &hinted_plan()));
    assert_eq!(resolved, MmProcessing::Worker);
    let rendered = handle.render();
    assert!(
        rendered
            .lines()
            .any(|line| line.starts_with("smg_mm_processing_total{")
                && line.contains(r#"mode="worker""#)
                && line.contains(r#"reason="hints_forwarded""#)),
        "{rendered}"
    );
    let text_only = worker(
        "grpc://127.0.0.1:9912",
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[],
    );
    assert_eq!(
        resolve(
            &registry_with(vec![applies_hints("grpc://127.0.0.1:9913"), text_only]),
            &hinted_plan()
        ),
        MmProcessing::Worker
    );

    let refs = assemble_media_refs(&hinted_plan()).expect("assembles");
    assert_eq!(refs.items[0].max_long_side_pixel, Some(504));
    assert_eq!(refs.items[0].fps, None);
    assert_eq!(refs.items[1].max_long_side_pixel, Some(1008));
    assert_eq!(refs.items[1].fps, Some(2.0));
    let plain = assemble_media_refs(&plan(vec![image_url("https://a/1.png")])).expect("assembles");
    assert!(!plain.items[0].has_item_hints());
    let inline = MediaContentPart::ImageBase64 {
        media_type: "image/png".to_string(),
        data: Arc::new("AAAA".to_string()),
        detail: None,
        uuid: None,
        max_long_side_pixel: Some(504),
    };
    let inline = assemble_media_refs(&plan(vec![inline])).expect("assembles");
    assert_eq!(inline.items[0].url, "data:image/png;base64,AAAA");
    assert_eq!(inline.items[0].max_long_side_pixel, Some(504));

    for (name, fleet) in [
        (
            "a Python-servicer worker",
            registry_with(vec![
                applies_hints("grpc://127.0.0.1:9914"),
                applies_no_hints("grpc://127.0.0.1:9915"),
            ]),
        ),
        (
            "a worker without the label",
            registry_with(vec![
                applies_hints("grpc://127.0.0.1:9916"),
                capable("grpc://127.0.0.1:9917"),
            ]),
        ),
        (
            "an SGLang worker",
            registry_with(vec![
                applies_hints("grpc://127.0.0.1:9918"),
                sglang_claiming_hints("grpc://127.0.0.1:9919"),
            ]),
        ),
    ] {
        assert_eq!(
            resolve(&fleet, &hinted_plan()),
            MmProcessing::Router,
            "{name}"
        );
        assert_eq!(
            resolve(&fleet, &plan(vec![image_url("https://a/1.png")])),
            MmProcessing::Worker,
            "{name}: a plain request forwards as before"
        );
    }

    let mut with_audio = image_and_video_placeholders();
    with_audio.insert(Modality::Audio, "<|audio_pad|>".to_string());
    with_audio.set_worker_expandable(Modality::Audio, true);
    let hinted_with_audio = plan(vec![
        hinted_image("https://a/1.png", 504),
        MediaContentPart::AudioUrl {
            url: "https://a/x.wav".to_string().into(),
            uuid: None,
        },
    ]);
    assert_eq!(
        resolve_mm_processing(
            &components,
            &registry_with(vec![applies_hints("grpc://127.0.0.1:9924")]),
            MODEL,
            &hinted_with_audio,
            &with_audio,
        )
        .expect("resolves"),
        MmProcessing::Router
    );
}

#[test]
fn a_hinted_plan_carries_the_requests_video_rate_on_each_clip_without_one() {
    let hinted = plan(vec![
        hinted_image("https://a/1.png", 504),
        hinted_video("https://a/1.mp4", None, Some(1008)),
        hinted_video("https://a/2.mp4", Some(1.0), None),
        hinted_video("https://a/3.mp4", None, None),
    ])
    .with_request_words(|| (Some(2.0), None), || (None, None));
    let refs = assemble_media_refs(&hinted).expect("assembles");
    let rates: Vec<Option<f64>> = refs.items.iter().map(|item| item.fps).collect();
    assert_eq!(rates, [None, Some(2.0), Some(1.0), Some(2.0)]);
    assert_eq!(refs.items[1].max_long_side_pixel, Some(1008));

    for wide in [0.1, 10.0] {
        let hinted = plan(vec![
            hinted_video("https://a/1.mp4", None, Some(1008)),
            hinted_video("https://a/2.mp4", Some(1.0), None),
        ])
        .with_request_words(|| (Some(wide), None), || (None, None));
        let refs = assemble_media_refs(&hinted).expect("assembles");
        let rates: Vec<Option<f64>> = refs.items.iter().map(|item| item.fps).collect();
        assert_eq!(rates, [None, Some(1.0)], "{wide}");
    }

    let unhinted = plan(vec![hinted_video("https://a/3.mp4", None, None)])
        .with_request_words(|| (Some(2.0), None), || (None, None));
    let refs = assemble_media_refs(&unhinted).expect("assembles");
    assert!(
        !refs.items[0].has_item_hints(),
        "a plan without hints forwards as before"
    );
}

/// A hinted request pinned to SGLang (a LoRA adapter, scoring) stays with
/// the router's pipeline, as no SGLang worker applies hints: under `worker`
/// placement it is preprocessed here even for a fleet that applies them.
#[test]
fn a_hinted_request_pinned_to_sglang_keeps_the_router_pipeline() {
    let components = components(MmProcessingMode::Worker);
    let placeholders = image_and_video_placeholders();
    let fleet = registry_with(vec![
        applies_hints("grpc://127.0.0.1:9945"),
        applies_hints("grpc://127.0.0.1:9946"),
    ]);
    let resolve = |pins_sglang| {
        let mut p = hinted_plan();
        resolve_mm_processing_for(
            &components,
            &fleet,
            MODEL,
            &mut p,
            &placeholders,
            pins_sglang,
        )
        .ok()
    };
    assert_eq!(resolve(true), Some(MmProcessing::Router));
    assert_eq!(resolve(false), Some(MmProcessing::Worker));
}

#[test]
fn a_hinted_image_that_sets_its_detail_keeps_the_router_pipeline() {
    let components = components(MmProcessingMode::Worker);
    let mut placeholders = image_and_video_placeholders();
    placeholders.set_resizes_source_images(true);
    let fleet = registry_with(vec![
        applies_hints("grpc://127.0.0.1:9940"),
        applies_hints("grpc://127.0.0.1:9941"),
    ]);
    let image = |detail| {
        plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail,
            uuid: None,
            max_long_side_pixel: Some(504),
        }])
    };
    for (detail, expected) in [
        (Some(ImageDetail::Low), MmProcessing::Router),
        (Some(ImageDetail::High), MmProcessing::Router),
        (Some(ImageDetail::Auto), MmProcessing::Worker),
        (None, MmProcessing::Worker),
    ] {
        assert_eq!(
            resolve_mm_processing(&components, &fleet, MODEL, &image(detail), &placeholders).ok(),
            Some(expected),
            "{detail:?}"
        );
    }
}

#[test]
fn image_detail_forwards_only_to_mm_item_detail_fleet_and_never_silently_drops() {
    let worker_components = components(MmProcessingMode::Worker);
    let auto_components = components(MmProcessingMode::Auto);
    let mut placeholders = image_and_video_placeholders();
    placeholders.set_resizes_source_images(true);

    let detail_only = |detail| {
        plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail,
            uuid: None,
            max_long_side_pixel: None,
        }])
    };
    let video_detail_only = |detail| {
        plan(vec![MediaContentPart::VideoUrl {
            url: "https://a/1.mp4".to_string().into(),
            detail,
            uuid: None,
            fps: None,
            max_long_side_pixel: None,
        }])
    };
    let hinted_and_detailed = |detail| {
        plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail,
            uuid: None,
            max_long_side_pixel: Some(504),
        }])
    };

    let capable_fleet = registry_with(vec![
        applies_hints_and_detail("grpc://127.0.0.1:9942"),
        applies_hints_and_detail("grpc://127.0.0.1:9943"),
    ]);
    let old_fleet = registry_with(vec![
        applies_hints("grpc://127.0.0.1:9944"),
        applies_hints("grpc://127.0.0.1:9945"),
    ]);
    let mixed_fleet = registry_with(vec![
        applies_hints_and_detail("grpc://127.0.0.1:9946"),
        applies_hints("grpc://127.0.0.1:9947"),
    ]);
    let inprocess_fleet = registry_with(vec![applies_no_hints("grpc://127.0.0.1:9948")]);

    for p in [
        detail_only(Some(ImageDetail::Low)),
        detail_only(Some(ImageDetail::High)),
        video_detail_only(Some(ImageDetail::Low)),
        video_detail_only(Some(ImageDetail::High)),
        hinted_and_detailed(Some(ImageDetail::Low)),
        hinted_and_detailed(Some(ImageDetail::High)),
    ] {
        assert_eq!(
            resolve_mm_processing(&worker_components, &capable_fleet, MODEL, &p, &placeholders),
            Ok(MmProcessing::Worker)
        );
    }
    for p in [
        detail_only(Some(ImageDetail::Low)),
        video_detail_only(Some(ImageDetail::High)),
    ] {
        assert_eq!(
            resolve_mm_processing(&auto_components, &capable_fleet, MODEL, &p, &placeholders),
            Ok(MmProcessing::Worker)
        );
    }

    for (name, fleet) in [
        ("old smg", &old_fleet),
        ("mixed smg", &mixed_fleet),
        ("inprocess", &inprocess_fleet),
    ] {
        for detail in [Some(ImageDetail::Low), Some(ImageDetail::High)] {
            for p in [detail_only(detail), video_detail_only(detail)] {
                assert_eq!(
                    resolve_mm_processing(&worker_components, fleet, MODEL, &p, &placeholders),
                    Ok(MmProcessing::Router),
                    "{name} worker mode must fall back for {detail:?}"
                );
                assert_eq!(
                    resolve_mm_processing(&auto_components, fleet, MODEL, &p, &placeholders),
                    Ok(MmProcessing::Router),
                    "{name} auto mode must fall back for {detail:?}"
                );
            }
        }
        assert_eq!(
            resolve_mm_processing(
                &worker_components,
                fleet,
                MODEL,
                &detail_only(Some(ImageDetail::Auto)),
                &placeholders
            ),
            Ok(MmProcessing::Worker),
            "{name} worker mode forwards auto detail without mm_item_detail"
        );
    }

    let assembled = assemble_media_refs(&plan(vec![
        MediaContentPart::ImageUrl {
            url: "https://a/low.png".to_string().into(),
            detail: Some(ImageDetail::Low),
            uuid: None,
            max_long_side_pixel: None,
        },
        MediaContentPart::ImageUrl {
            url: "https://a/high.png".to_string().into(),
            detail: Some(ImageDetail::High),
            uuid: None,
            max_long_side_pixel: Some(504),
        },
        MediaContentPart::ImageUrl {
            url: "https://a/auto.png".to_string().into(),
            detail: Some(ImageDetail::Auto),
            uuid: None,
            max_long_side_pixel: None,
        },
        MediaContentPart::VideoUrl {
            url: "https://a/high.mp4".to_string().into(),
            detail: Some(ImageDetail::High),
            uuid: None,
            fps: Some(2.0),
            max_long_side_pixel: None,
        },
    ]))
    .expect("assemble refs");
    assert_eq!(assembled.items[0].detail.as_deref(), Some("low"));
    assert_eq!(assembled.items[1].detail.as_deref(), Some("high"));
    assert_eq!(assembled.items[1].max_long_side_pixel, Some(504));
    assert_eq!(assembled.items[2].detail, None);
    assert_eq!(assembled.items[3].detail.as_deref(), Some("high"));
    assert_eq!(assembled.items[3].fps, Some(2.0));

    let low_plan = detail_only(Some(ImageDetail::Low));
    assert_eq!(
        ensure_selection_supports_media_refs(
            &WorkerSelection::Single {
                worker: applies_hints("grpc://127.0.0.1:9949").into(),
            },
            &low_plan,
            PipelinePin::Any,
            false,
        ),
        Err(MmRefsError::DetailNotAppliedBySelection)
    );
    ensure_selection_supports_media_refs(
        &WorkerSelection::Single {
            worker: applies_hints_and_detail("grpc://127.0.0.1:9950").into(),
        },
        &low_plan,
        PipelinePin::Any,
        false,
    )
    .expect("worker with mm_item_detail passes backstop");
}

#[test]
fn worker_only_model_drops_detail_instead_of_refusing_on_inprocess_fleet() {
    let worker_only = PlaceholderTokens::worker_only();
    let inprocess_fleet = registry_with(vec![
        capable("grpc://127.0.0.1:9960"),
        capable("grpc://127.0.0.1:9961"),
    ]);

    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut detail_plan = plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/high.png".to_string().into(),
            detail: Some(ImageDetail::High),
            uuid: None,
            max_long_side_pixel: None,
        }]);
        assert!(plan_has_detail(&detail_plan));
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &components(mode),
                &inprocess_fleet,
                MODEL,
                &mut detail_plan,
                &worker_only,
                false,
            )
        })
        .expect("worker-only model keeps forwarding detail-only request");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_dropped""#)),
            "mode={mode:?}: {rendered}"
        );
        assert!(
            !plan_has_detail(&detail_plan),
            "detail is stripped from the forwarded plan when neither side can apply it"
        );
        let assembled = assemble_media_refs(&detail_plan).expect("assemble refs");
        assert_eq!(assembled.items.len(), 1);
        assert_eq!(
            assembled.items[0].detail, None,
            "wire omits detail so inprocess worker accepts it"
        );
        ensure_selection_supports_media_refs(
            &WorkerSelection::Single {
                worker: capable("grpc://127.0.0.1:9960").into(),
            },
            &detail_plan,
            PipelinePin::Any,
            false,
        )
        .expect("inprocess worker passes selection backstop after detail drop");
    }

    let mixed_fleet = registry_with(vec![
        capable("grpc://127.0.0.1:9962"),
        applies_hints_and_detail("grpc://127.0.0.1:9963"),
    ]);
    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut detail_plan = plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/high.png".to_string().into(),
            detail: Some(ImageDetail::High),
            uuid: None,
            max_long_side_pixel: None,
        }]);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &components(mode),
                &mixed_fleet,
                MODEL,
                &mut detail_plan,
                &worker_only,
                false,
            )
        })
        .expect("mixed worker-only fleet forwards with detail preserved");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_steered""#)),
            "mode={mode:?}: {rendered}"
        );
        assert!(
            plan_has_detail(&detail_plan),
            "detail is preserved when a capable worker exists in the mixed fleet"
        );
        let assembled = assemble_media_refs(&detail_plan).expect("assemble refs");
        assert_eq!(assembled.items[0].detail.as_deref(), Some("high"));
        ensure_selection_supports_media_refs(
            &WorkerSelection::Single {
                worker: applies_hints_and_detail("grpc://127.0.0.1:9963").into(),
            },
            &detail_plan,
            PipelinePin::Any,
            false,
        )
        .expect("capable worker passes backstop");
        assert_eq!(
            ensure_selection_supports_media_refs(
                &WorkerSelection::Single {
                    worker: capable("grpc://127.0.0.1:9962").into(),
                },
                &detail_plan,
                PipelinePin::Any,
                false,
            ),
            Err(MmRefsError::DetailNotAppliedBySelection)
        );
    }

    let mut sized_and_detailed = plan(vec![MediaContentPart::ImageUrl {
        url: "https://a/sized.png".to_string().into(),
        detail: Some(ImageDetail::High),
        uuid: None,
        max_long_side_pixel: Some(504),
    }]);
    assert_eq!(
        resolve_mm_processing_for(
            &components(MmProcessingMode::Worker),
            &inprocess_fleet,
            MODEL,
            &mut sized_and_detailed,
            &worker_only,
            false,
        ),
        Err(MmRefsError::HintUnsupported)
    );
}

#[test]
fn mixed_worker_only_pd_fleet_checks_pair_compatibility_for_detail() {
    use smg_worker::pd::pairing::PdPairingMode;

    use crate::routers::common::placement::tests::engine_registry;

    let worker_only = PlaceholderTokens::worker_only();
    let pd_worker = |url: &str, role: WorkerType, kv_connector: &str, detail: bool| {
        let mut builder = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(role)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .label("kv_connector", kv_connector)
            .label(
                MM_PROCESSOR_LABEL,
                if detail {
                    GATEWAY_PIPELINE_PROCESSOR
                } else {
                    "inprocess"
                },
            )
            .label(MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data");
        if detail {
            builder = builder
                .label(MM_ITEM_HINTS_LABEL, "true")
                .label(MM_ITEM_DETAIL_LABEL, "true");
        }
        Arc::new(builder.build()) as Arc<dyn Worker>
    };
    let components_with_pairing = |mode: MmProcessingMode, pairing: PdPairingMode| {
        let mut c = components(mode);
        c.pixels_go_to = WorkerType::Prefill;
        let policies = engine_registry().with_pd_pairing_mode(pairing);
        c.policy_registry = Some(Arc::new(policies));
        c
    };
    let detail_image_plan = || {
        plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/high.png".to_string().into(),
            detail: Some(ImageDetail::High),
            uuid: None,
            max_long_side_pixel: None,
        }])
    };

    let incompatible_pd = registry_with(vec![
        pd_worker(
            "grpc://127.0.0.1:9970",
            WorkerType::Prefill,
            NIXL_CONNECTOR,
            true,
        ),
        pd_worker(
            "grpc://127.0.0.1:9971",
            WorkerType::Decode,
            NIXL_CONNECTOR,
            false,
        ),
        pd_worker(
            "grpc://127.0.0.1:9972",
            WorkerType::Prefill,
            "MooncakeConnector",
            false,
        ),
        pd_worker(
            "grpc://127.0.0.1:9973",
            WorkerType::Decode,
            "MooncakeConnector",
            true,
        ),
    ]);
    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut p = detail_image_plan();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &components_with_pairing(mode, PdPairingMode::Strict),
                &incompatible_pd,
                MODEL,
                &mut p,
                &worker_only,
                false,
            )
        })
        .expect("incompatible detail PD pair falls back to detail_dropped");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        assert!(
            !plan_has_detail(&p),
            "mode={mode:?}: detail must be dropped when no compatible detail pair exists"
        );
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_dropped""#)),
            "mode={mode:?}: {rendered}"
        );
    }

    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut p = detail_image_plan();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &components_with_pairing(mode, PdPairingMode::Off),
                &incompatible_pd,
                MODEL,
                &mut p,
                &worker_only,
                false,
            )
        })
        .expect("pairing=off admits P1+D2 detail pair");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        assert!(plan_has_detail(&p), "mode={mode:?}: detail preserved");
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_steered""#)),
            "mode={mode:?}: {rendered}"
        );
    }

    let compatible_pd = registry_with(vec![
        pd_worker(
            "grpc://127.0.0.1:9974",
            WorkerType::Prefill,
            NIXL_CONNECTOR,
            true,
        ),
        pd_worker(
            "grpc://127.0.0.1:9975",
            WorkerType::Decode,
            NIXL_CONNECTOR,
            false,
        ),
        pd_worker(
            "grpc://127.0.0.1:9976",
            WorkerType::Prefill,
            NIXL_CONNECTOR,
            false,
        ),
        pd_worker(
            "grpc://127.0.0.1:9977",
            WorkerType::Decode,
            NIXL_CONNECTOR,
            true,
        ),
    ]);
    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut p = detail_image_plan();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &components_with_pairing(mode, PdPairingMode::Strict),
                &compatible_pd,
                MODEL,
                &mut p,
                &worker_only,
                false,
            )
        })
        .expect("compatible mixed PD fleet preserves detail");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        assert!(plan_has_detail(&p), "mode={mode:?}: detail preserved");
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_steered""#)),
            "mode={mode:?}: {rendered}"
        );
    }

    let pd_with_stray_regular = registry_with(vec![
        pd_worker(
            "grpc://127.0.0.1:9978",
            WorkerType::Prefill,
            NIXL_CONNECTOR,
            false,
        ),
        pd_worker(
            "grpc://127.0.0.1:9979",
            WorkerType::Decode,
            NIXL_CONNECTOR,
            false,
        ),
        applies_hints_and_detail("grpc://127.0.0.1:9980"),
    ]);
    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut p = detail_image_plan();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &components_with_pairing(mode, PdPairingMode::Strict),
                &pd_with_stray_regular,
                MODEL,
                &mut p,
                &worker_only,
                false,
            )
        })
        .expect("PD router ignores Regular workers and falls back to detail_dropped");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        assert!(
            !plan_has_detail(&p),
            "mode={mode:?}: PD router must not keep detail for an unreachable Regular worker"
        );
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_dropped""#)),
            "mode={mode:?}: {rendered}"
        );
    }
}

#[test]
fn mixed_worker_only_epd_fleet_checks_ec_compatibility_for_detail() {
    let worker_only = PlaceholderTokens::worker_only();
    let epd_worker = |url: &str, role: WorkerType, ec_connector: &str, detail: bool| {
        let mut builder = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(role)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .label("kv_connector", NIXL_CONNECTOR);
        if role != WorkerType::Decode {
            builder = builder
                .label("supports_ec_transfer", "true")
                .label("ec_connector", ec_connector)
                .label(
                    "ec_role",
                    if role == WorkerType::Encode {
                        "ec_producer"
                    } else {
                        "ec_consumer"
                    },
                );
        }
        if role == WorkerType::Encode {
            builder = builder
                .label(
                    MM_PROCESSOR_LABEL,
                    if detail {
                        GATEWAY_PIPELINE_PROCESSOR
                    } else {
                        "inprocess"
                    },
                )
                .label(MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data");
            if detail {
                builder = builder
                    .label(MM_ITEM_HINTS_LABEL, "true")
                    .label(MM_ITEM_DETAIL_LABEL, "true");
            }
        }
        Arc::new(builder.build()) as Arc<dyn Worker>
    };
    let epd_components = |mode: MmProcessingMode| {
        let mut c = components(mode);
        c.pixels_go_to = WorkerType::Encode;
        c
    };
    let detail_image_plan = || {
        plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/high.png".to_string().into(),
            detail: Some(ImageDetail::High),
            uuid: None,
            max_long_side_pixel: None,
        }])
    };

    let split_epd = registry_with(vec![
        epd_worker(
            "grpc://127.0.0.1:9981",
            WorkerType::Encode,
            "ECConnectorA",
            true,
        ),
        epd_worker(
            "grpc://127.0.0.1:9982",
            WorkerType::Encode,
            "ECConnectorB",
            false,
        ),
        epd_worker(
            "grpc://127.0.0.1:9983",
            WorkerType::Prefill,
            "ECConnectorB",
            false,
        ),
        epd_worker("grpc://127.0.0.1:9984", WorkerType::Decode, "", false),
    ]);
    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut p = detail_image_plan();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &epd_components(mode),
                &split_epd,
                MODEL,
                &mut p,
                &worker_only,
                false,
            )
        })
        .expect("split-connector EPD falls back to detail_dropped");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        assert!(
            !plan_has_detail(&p),
            "mode={mode:?}: detail must be dropped when capable encoder cannot feed prefill"
        );
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_dropped""#)),
            "mode={mode:?}: {rendered}"
        );
    }

    let matching_epd = registry_with(vec![
        epd_worker(
            "grpc://127.0.0.1:9985",
            WorkerType::Encode,
            "ECConnectorB",
            true,
        ),
        epd_worker(
            "grpc://127.0.0.1:9986",
            WorkerType::Encode,
            "ECConnectorB",
            false,
        ),
        epd_worker(
            "grpc://127.0.0.1:9987",
            WorkerType::Prefill,
            "ECConnectorB",
            false,
        ),
        epd_worker("grpc://127.0.0.1:9988", WorkerType::Decode, "", false),
    ]);
    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut p = detail_image_plan();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &epd_components(mode),
                &matching_epd,
                MODEL,
                &mut p,
                &worker_only,
                false,
            )
        })
        .expect("matching-connector EPD preserves detail");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        assert!(plan_has_detail(&p), "mode={mode:?}: detail preserved");
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_steered""#)),
            "mode={mode:?}: {rendered}"
        );
    }

    let no_vision_detail_encoder: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9989")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Encode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .label("kv_connector", NIXL_CONNECTOR)
            .label("supports_ec_transfer", "true")
            .label("ec_connector", "ECConnectorB")
            .label("ec_role", "ec_producer")
            .label(MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR)
            .label(MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data")
            .label(MM_ITEM_HINTS_LABEL, "true")
            .label(MM_ITEM_DETAIL_LABEL, "true")
            .label(SUPPORTS_VISION_LABEL, "false")
            .build(),
    );
    let vision_split_epd = registry_with(vec![
        no_vision_detail_encoder,
        epd_worker(
            "grpc://127.0.0.1:9990",
            WorkerType::Encode,
            "ECConnectorB",
            false,
        ),
        epd_worker(
            "grpc://127.0.0.1:9991",
            WorkerType::Prefill,
            "ECConnectorB",
            false,
        ),
        epd_worker("grpc://127.0.0.1:9992", WorkerType::Decode, "", false),
    ]);
    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let mut p = detail_image_plan();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing_for(
                &epd_components(mode),
                &vision_split_epd,
                MODEL,
                &mut p,
                &worker_only,
                false,
            )
        })
        .expect("language-model-only detail encoder falls back to detail_dropped");
        assert_eq!(resolved, MmProcessing::Worker, "mode={mode:?}");
        assert!(
            !plan_has_detail(&p),
            "mode={mode:?}: language-model-only detail encoder must not preserve detail"
        );
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="worker""#)
                    && line.contains(r#"reason="detail_dropped""#)),
            "mode={mode:?}: {rendered}"
        );
    }

    let regular_with_stray_push_encoder = registry_with(vec![
        epd_worker(
            "grpc://127.0.0.1:9993",
            WorkerType::Encode,
            "ECConnectorB",
            true,
        ),
        capable("grpc://127.0.0.1:9994"),
    ]);
    let mut p = detail_image_plan();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let resolved = metrics::with_local_recorder(&recorder, || {
        resolve_mm_processing_for(
            &components(MmProcessingMode::Auto),
            &regular_with_stray_push_encoder,
            MODEL,
            &mut p,
            &worker_only,
            false,
        )
    })
    .expect("Regular router ignores Push encoder and drops detail for inprocess Regular worker");
    assert_eq!(resolved, MmProcessing::Worker);
    assert!(!plan_has_detail(&p));
    let rendered = handle.render();
    assert!(
        rendered
            .lines()
            .any(|line| line.starts_with("smg_mm_processing_total{")
                && line.contains(r#"mode="worker""#)
                && line.contains(r#"reason="detail_dropped""#)),
        "{rendered}"
    );

    let regular_capable_with_stray_push_encoder = registry_with(vec![
        epd_worker(
            "grpc://127.0.0.1:9995",
            WorkerType::Encode,
            "ECConnectorB",
            true,
        ),
        applies_hints_and_detail("grpc://127.0.0.1:9996"),
    ]);
    let mut p = detail_image_plan();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let resolved = metrics::with_local_recorder(&recorder, || {
        resolve_mm_processing_for(
            &components(MmProcessingMode::Auto),
            &regular_capable_with_stray_push_encoder,
            MODEL,
            &mut p,
            &worker_only,
            false,
        )
    })
    .expect("Regular router preserves detail when Regular worker supports mm_item_detail");
    assert_eq!(resolved, MmProcessing::Worker);
    assert!(plan_has_detail(&p));
    let rendered = handle.render();
    assert!(
        rendered
            .lines()
            .any(|line| line.starts_with("smg_mm_processing_total{")
                && line.contains(r#"mode="worker""#)
                && line.contains(r#"reason="detail_steered""#)),
        "{rendered}"
    );
}

#[test]
fn non_default_image_and_video_detail_respects_worker_transport_capability() {
    let non_resizing = image_and_video_placeholders();
    let mut resizing = image_and_video_placeholders();
    resizing.set_resizes_source_images(true);
    let worker_only = PlaceholderTokens::worker_only();

    let vllm_fleet = registry_with(vec![
        applies_hints("grpc://127.0.0.1:9940"),
        applies_hints("grpc://127.0.0.1:9941"),
    ]);
    let vllm_detail_fleet = registry_with(vec![
        applies_hints_and_detail("grpc://127.0.0.1:9938"),
        applies_hints_and_detail("grpc://127.0.0.1:9939"),
    ]);
    let sglang_encode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9942")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Encode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .label(MM_PROCESSOR_LABEL, "smg")
            .build(),
    );
    let vllm_push_encode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9943")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Encode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .label(MM_PROCESSOR_LABEL, "inprocess")
            .label("supports_ec_transfer", "true")
            .build(),
    );
    let sglang_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9949")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .label(MM_PROCESSOR_LABEL, "smg")
            .build(),
    );
    let sglang_epd_fleet = registry_with(vec![Arc::clone(&sglang_encode), sglang_prefill]);
    let mixed_epd_fleet = registry_with(vec![sglang_encode, vllm_push_encode]);
    let epd_components = |mode| {
        let mut comp = components(mode);
        comp.pixels_go_to = WorkerType::Encode;
        comp
    };

    let video = |detail, fps| {
        plan(vec![MediaContentPart::VideoUrl {
            url: "https://a/1.mp4".to_string().into(),
            detail,
            uuid: None,
            fps,
            max_long_side_pixel: None,
        }])
    };
    let image = |detail| {
        plan(vec![MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail,
            uuid: None,
            max_long_side_pixel: None,
        }])
    };

    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let comp = components(mode);
        let epd_comp = epd_components(mode);
        for (p, expected) in [
            (
                video(Some(ImageDetail::High), Some(2.0)),
                MmProcessing::Router,
            ),
            (video(Some(ImageDetail::Low), None), MmProcessing::Router),
            (video(Some(ImageDetail::High), None), MmProcessing::Router),
            (image(Some(ImageDetail::High)), MmProcessing::Router),
            (video(Some(ImageDetail::Auto), None), MmProcessing::Worker),
            (video(None, None), MmProcessing::Worker),
        ] {
            assert_eq!(
                resolve_mm_processing(&comp, &vllm_fleet, MODEL, &p, &resizing).ok(),
                Some(expected),
                "vllm resizing mode={mode:?}"
            );
        }
        for p in [
            video(Some(ImageDetail::Low), None),
            video(Some(ImageDetail::High), None),
            image(Some(ImageDetail::High)),
        ] {
            let mut p = p;
            assert_eq!(
                resolve_mm_processing_for(
                    &comp,
                    &vllm_detail_fleet,
                    MODEL,
                    &mut p,
                    &resizing,
                    false
                )
                .ok(),
                Some(MmProcessing::Worker),
                "vllm detail fleet mode={mode:?}"
            );
            assert!(
                plan_has_detail(&p),
                "vllm detail fleet mode={mode:?} must preserve detail"
            );
        }
        for p in [
            video(Some(ImageDetail::High), None),
            video(Some(ImageDetail::Low), None),
            image(Some(ImageDetail::High)),
        ] {
            assert_eq!(
                resolve_mm_processing(&epd_comp, &sglang_epd_fleet, MODEL, &p, &resizing).ok(),
                Some(MmProcessing::Worker),
                "sglang epd mode={mode:?}"
            );
        }
        for (label, ph) in [
            ("worker_only", &worker_only),
            ("non_resizing", &non_resizing),
        ] {
            for mut p in [
                image(Some(ImageDetail::High)),
                video(Some(ImageDetail::High), None),
            ] {
                assert_eq!(
                    resolve_mm_processing_for(&comp, &vllm_fleet, MODEL, &mut p, ph, false),
                    Ok(MmProcessing::Worker),
                    "{label} mode={mode:?}"
                );
                assert!(
                    !plan_has_detail(&p),
                    "{label} mode={mode:?} must clear detail when forwarding to non-detail fleet"
                );
            }
        }
    }

    let auto = components(MmProcessingMode::Auto);
    let auto_epd = epd_components(MmProcessingMode::Auto);
    assert_eq!(
        resolve_mm_processing(
            &auto_epd,
            &mixed_epd_fleet,
            MODEL,
            &image(None),
            &worker_only
        ),
        Ok(MmProcessing::Worker)
    );
    assert_eq!(
        resolve_mm_processing(&auto_epd, &mixed_epd_fleet, MODEL, &image(None), &resizing),
        Ok(MmProcessing::Worker)
    );
    assert_eq!(
        resolve_mm_processing(
            &auto_epd,
            &mixed_epd_fleet,
            MODEL,
            &image(Some(ImageDetail::High)),
            &resizing
        ),
        Ok(MmProcessing::Router)
    );

    for mode in [MmProcessingMode::Auto, MmProcessingMode::Worker] {
        let comp = components(mode);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let resolved = metrics::with_local_recorder(&recorder, || {
            resolve_mm_processing(
                &comp,
                &vllm_fleet,
                MODEL,
                &image(Some(ImageDetail::High)),
                &resizing,
            )
        });
        assert_eq!(resolved, Ok(MmProcessing::Router), "mode={mode:?}");
        let rendered = handle.render();
        assert!(
            rendered
                .lines()
                .any(|line| line.starts_with("smg_mm_processing_total{")
                    && line.contains(r#"mode="router""#)
                    && line.contains(r#"reason="detail_fallback""#)),
            "mode={mode:?} metrics:\n{rendered}"
        );
    }
    let mixed_vllm_fleet = registry_with(vec![
        applies_hints("grpc://127.0.0.1:9944"),
        worker(
            "grpc://127.0.0.1:9945",
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            &[],
        ),
    ]);
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let resolved = metrics::with_local_recorder(&recorder, || {
        resolve_mm_processing(
            &auto,
            &mixed_vllm_fleet,
            MODEL,
            &image(Some(ImageDetail::High)),
            &resizing,
        )
    });
    assert_eq!(resolved, Ok(MmProcessing::Router));
    let rendered = handle.render();
    assert!(
        rendered
            .lines()
            .any(|line| line.starts_with("smg_mm_processing_total{")
                && line.contains(r#"mode="router""#)
                && line.contains(r#"reason="auto_mixed""#)),
        "mixed fleet metrics:\n{rendered}"
    );
}

#[test]
fn vllm_epd_pipeline_pinned_fleet_judges_encode_workers_consistently() {
    let mut pipeline_pinned_resizing = PlaceholderTokens::default();
    pipeline_pinned_resizing.insert(Modality::Image, "<|image_pad|>".to_string());
    pipeline_pinned_resizing.set_worker_expandable(Modality::Image, false);
    pipeline_pinned_resizing.set_resizes_source_images(true);

    let smg_push_encoder: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9951")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Encode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .label("supports_ec_transfer", "true")
            .label(MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR)
            .label(MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data")
            .label(MM_ITEM_HINTS_LABEL, "true")
            .label(MM_ITEM_DETAIL_LABEL, "true")
            .build(),
    );
    let inprocess_push_encoder: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9952")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Encode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .label("supports_ec_transfer", "true")
            .label(MM_PROCESSOR_LABEL, "inprocess")
            .label(MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data")
            .build(),
    );
    let inprocess_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9953")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .label(MM_PROCESSOR_LABEL, "inprocess")
            .label(MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data")
            .build(),
    );
    let unlabeled_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9954")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .build(),
    );

    let smg_epd_with_inprocess_prefill = registry_with(vec![
        Arc::clone(&smg_push_encoder),
        Arc::clone(&inprocess_prefill),
    ]);
    let smg_epd_with_unlabeled_prefill = registry_with(vec![smg_push_encoder, unlabeled_prefill]);
    let inprocess_epd = registry_with(vec![inprocess_push_encoder, inprocess_prefill]);

    let epd_components = |mode| {
        let mut comp = components(mode);
        comp.pixels_go_to = WorkerType::Encode;
        comp
    };
    let unhinted = plan(vec![MediaContentPart::ImageUrl {
        url: "https://a/1.png".to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }]);
    let hinted = plan(vec![MediaContentPart::ImageUrl {
        url: "https://a/1.png".to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: Some(504),
    }]);
    let detailed = plan(vec![MediaContentPart::ImageUrl {
        url: "https://a/1.png".to_string().into(),
        detail: Some(ImageDetail::High),
        uuid: None,
        max_long_side_pixel: None,
    }]);

    let worker_epd = epd_components(MmProcessingMode::Worker);
    let auto_epd = epd_components(MmProcessingMode::Auto);
    for fleet in [
        &smg_epd_with_inprocess_prefill,
        &smg_epd_with_unlabeled_prefill,
    ] {
        assert_eq!(
            resolve_mm_processing(
                &worker_epd,
                fleet,
                MODEL,
                &unhinted,
                &pipeline_pinned_resizing,
            ),
            Ok(MmProcessing::Worker)
        );
        assert_eq!(
            resolve_mm_processing(
                &auto_epd,
                fleet,
                MODEL,
                &unhinted,
                &pipeline_pinned_resizing,
            ),
            Ok(MmProcessing::Worker)
        );
        assert_eq!(
            resolve_mm_processing(
                &worker_epd,
                fleet,
                MODEL,
                &hinted,
                &pipeline_pinned_resizing,
            ),
            Ok(MmProcessing::Worker)
        );
        assert_eq!(
            resolve_mm_processing(
                &worker_epd,
                fleet,
                MODEL,
                &detailed,
                &pipeline_pinned_resizing,
            ),
            Ok(MmProcessing::Worker)
        );
        assert_eq!(
            resolve_mm_processing(
                &auto_epd,
                fleet,
                MODEL,
                &detailed,
                &pipeline_pinned_resizing,
            ),
            Ok(MmProcessing::Worker)
        );
    }
    assert_eq!(
        resolve_mm_processing(
            &auto_epd,
            &inprocess_epd,
            MODEL,
            &unhinted,
            &pipeline_pinned_resizing,
        ),
        Ok(MmProcessing::Router)
    );
    assert_eq!(
        resolve_mm_processing(
            &worker_epd,
            &inprocess_epd,
            MODEL,
            &unhinted,
            &pipeline_pinned_resizing,
        ),
        Err(MmRefsError::ModelNotOptedIn(Modality::Image))
    );
    assert_eq!(
        resolve_mm_processing(
            &worker_epd,
            &inprocess_epd,
            MODEL,
            &hinted,
            &pipeline_pinned_resizing,
        ),
        Ok(MmProcessing::Router)
    );
    assert_eq!(
        resolve_mm_processing(
            &worker_epd,
            &inprocess_epd,
            MODEL,
            &detailed,
            &pipeline_pinned_resizing,
        ),
        Ok(MmProcessing::Router)
    );
}

#[test]
fn a_pipeline_pinned_hinted_request_forwards_only_to_a_fleet_on_the_pipeline() {
    let components = components(MmProcessingMode::Worker);
    let placeholders = unopted_placeholders();
    let image = plan(vec![hinted_image("https://a/1.png", 504)]);
    let resolve = |fleet: &WorkerRegistry| {
        resolve_mm_processing(&components, fleet, MODEL, &image, &placeholders)
    };
    assert_eq!(
        resolve(&registry_with(vec![
            applies_hints("grpc://127.0.0.1:9930"),
            applies_hints("grpc://127.0.0.1:9931"),
        ]))
        .ok(),
        Some(MmProcessing::Worker),
        "a fleet on the pipeline throughout is forwarded the hints"
    );
    let off_pipeline = worker(
        "grpc://127.0.0.1:9933",
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, "inprocess"),
            (MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data"),
            (MM_ITEM_HINTS_LABEL, "true"),
        ],
    );
    assert_eq!(
        resolve(&registry_with(vec![
            applies_hints("grpc://127.0.0.1:9932"),
            off_pipeline,
        ]))
        .ok(),
        Some(MmProcessing::Router),
        "a fleet with a worker off the pipeline keeps the router's preprocessing"
    );
}

#[test]
fn auto_preprocesses_a_hinted_request_even_for_a_fleet_that_applies_hints() {
    assert_eq!(
        resolve_mm_processing(
            &components(MmProcessingMode::Auto),
            &registry_with(vec![
                applies_hints("grpc://127.0.0.1:9920"),
                applies_hints("grpc://127.0.0.1:9921"),
            ]),
            MODEL,
            &hinted_plan(),
            &image_and_video_placeholders(),
        )
        .expect("resolves"),
        MmProcessing::Router
    );
}

#[test]
fn selection_check_refuses_hints_on_a_worker_that_applies_none() {
    let plain = plan(vec![image_url("https://a/1.png")]);
    let single = |worker: Arc<dyn Worker>| WorkerSelection::Single {
        worker: worker.into(),
    };
    let check = |workers: &WorkerSelection, plan: &MediaPlan| {
        ensure_selection_supports_media_refs(workers, plan, PipelinePin::Any, false)
    };
    check(
        &single(applies_hints("grpc://127.0.0.1:9930")),
        &hinted_plan(),
    )
    .expect("the worker applies the hints");
    let refused = check(
        &single(applies_no_hints("grpc://127.0.0.1:9931")),
        &hinted_plan(),
    )
    .expect_err("the worker applies no hints");
    assert_eq!(refused, MmRefsError::HintsNotAppliedBySelection);
    assert_eq!(refused.code(), "multimodal_hint_unsupported_in_worker_mode");
    assert_eq!(
        refused.into_response().status(),
        http::StatusCode::BAD_REQUEST
    );
    check(&single(applies_no_hints("grpc://127.0.0.1:9932")), &plain)
        .expect("a plain plan asks nothing of the label");

    let pair = |decode: Arc<dyn Worker>| WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: applies_hints("grpc://127.0.0.1:9933"),
        decode: decode.into(),
        runtime_type: RuntimeType::Vllm,
    };
    assert_eq!(
        check(
            &pair(applies_no_hints("grpc://127.0.0.1:9934")),
            &hinted_plan()
        ),
        Err(MmRefsError::HintsNotAppliedBySelection),
        "the decode worker takes the references too"
    );
    check(
        &pair(applies_hints("grpc://127.0.0.1:9935")),
        &hinted_plan(),
    )
    .expect("both sides apply the hints");

    let encoders = |workers: Vec<Arc<dyn Worker>>| WorkerSelection::Disaggregated {
        encode_assignments: Some(
            workers
                .into_iter()
                .enumerate()
                .map(|(item_index, worker)| EncodeWorkerAssignment { item_index, worker })
                .collect(),
        ),
        prefill: capable("grpc://127.0.0.1:9936"),
        decode: capable("grpc://127.0.0.1:9937").into(),
        runtime_type: RuntimeType::Vllm,
    };
    check(
        &encoders(vec![
            applies_hints("grpc://127.0.0.1:9938"),
            applies_hints("grpc://127.0.0.1:9939"),
        ]),
        &hinted_plan(),
    )
    .expect("every encode worker applies the hints");
    assert_eq!(
        check(
            &encoders(vec![
                applies_hints("grpc://127.0.0.1:9940"),
                applies_no_hints("grpc://127.0.0.1:9941"),
            ]),
            &hinted_plan()
        ),
        Err(MmRefsError::HintsNotAppliedBySelection),
        "an encode worker without the capability would encode its item unsized"
    );
}

#[test]
fn the_scheme_refusal_names_the_file_remedy_for_a_file_url_alone() {
    let file = MmRefsError::SchemeNotAccepted {
        scheme: "file".to_string(),
        accepted: "data,http,https".to_string(),
    }
    .to_string();
    assert_eq!(
        file,
        "the selected worker does not fetch 'file' URLs (accepts: data,http,https); \
             file:// needs --allowed-local-media-path on the worker"
    );
    let data = MmRefsError::SchemeNotAccepted {
        scheme: "data".to_string(),
        accepted: "http,https".to_string(),
    }
    .to_string();
    assert_eq!(
        data,
        "the selected worker does not fetch 'data' URLs (accepts: http,https)"
    );
    assert!(!data.contains("allowed-local-media-path"));
}

#[test]
fn the_scheme_refusal_gives_an_empty_scheme_the_accepted_list_alone() {
    assert_eq!(url_scheme("images/a.png"), "");
    assert_eq!(url_scheme("example.com/a.png"), "");
    assert_eq!(url_scheme("localhost:8000/a.png"), "localhost");
    let bare = MmRefsError::SchemeNotAccepted {
        scheme: String::new(),
        accepted: "http,https".to_string(),
    }
    .to_string();
    assert_eq!(
        bare,
        "the selected worker does not fetch '' URLs (accepts: http,https)"
    );
    assert!(!bare.contains("allowed-local-media-path"));
}

#[test]
fn selection_check_requires_every_worker_and_scheme() {
    let plan_https = plan(vec![image_url("https://a/1.png")]);
    let single = WorkerSelection::Single {
        worker: capable("grpc://127.0.0.1:9600").into(),
    };
    ensure_selection_supports_media_refs(&single, &plan_https, PipelinePin::Any, false)
        .expect("capable single");

    let plain = WorkerSelection::Single {
        worker: worker(
            "grpc://127.0.0.1:9601",
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            &[],
        )
        .into(),
    };
    assert_eq!(
        ensure_selection_supports_media_refs(&plain, &plan_https, PipelinePin::Any, false),
        Err(MmRefsError::WorkerNotCapable)
    );

    let file_plan = plan(vec![image_url("file:///media/1.png")]);
    let err = ensure_selection_supports_media_refs(&single, &file_plan, PipelinePin::Any, false)
        .expect_err("file scheme not advertised");
    assert_eq!(err.code(), "media_ref_scheme_not_accepted");

    let pd = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: capable("grpc://127.0.0.1:9602"),
        decode: worker(
            "grpc://127.0.0.1:9603",
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            &[],
        )
        .into(),
        runtime_type: RuntimeType::Vllm,
    };
    assert_eq!(
        ensure_selection_supports_media_refs(&pd, &plan_https, PipelinePin::Any, false),
        Err(MmRefsError::WorkerNotCapable)
    );

    let lm_only_decode = |runtime| {
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9613")
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Decode)
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .kv_connector(NIXL_CONNECTOR)
                .label(SUPPORTS_VISION_LABEL, "false")
                .health_config(no_health_check())
                .build(),
        );
        WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: capable("grpc://127.0.0.1:9612"),
            decode: decode.into(),
            runtime_type: runtime,
        }
    };
    ensure_selection_supports_media_refs(
        &lm_only_decode(RuntimeType::Vllm),
        &plan_https,
        PipelinePin::Any,
        true,
    )
    .expect("a stripped decode side takes no reference");
    assert_eq!(
        ensure_selection_supports_media_refs(
            &lm_only_decode(RuntimeType::Vllm),
            &plan_https,
            PipelinePin::Any,
            false
        ),
        Err(MmRefsError::WorkerNotCapable)
    );
    assert_eq!(
        ensure_selection_supports_media_refs(
            &lm_only_decode(RuntimeType::Sglang),
            &plan_https,
            PipelinePin::Any,
            true
        ),
        Err(MmRefsError::WorkerNotCapable),
        "only the vLLM dispatch strips the side"
    );

    let file_prefill = worker(
        "grpc://127.0.0.1:9604",
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, "inprocess"),
            (MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data,file"),
        ],
    );
    let mixed = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: file_prefill,
        decode: capable("grpc://127.0.0.1:9605").into(),
        runtime_type: RuntimeType::Vllm,
    };
    ensure_selection_supports_media_refs(&mixed, &plan_https, PipelinePin::Any, false)
        .expect("https on both workers");
    assert_eq!(
        ensure_selection_supports_media_refs(&mixed, &file_plan, PipelinePin::Any, false),
        Err(MmRefsError::SchemeNotAccepted {
            scheme: "file".to_string(),
            accepted: "data,http,https".to_string(),
        })
    );

    let silent_decode = worker(
        "grpc://127.0.0.1:9606",
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[(MM_PROCESSOR_LABEL, "inprocess")],
    );
    let half = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: capable("grpc://127.0.0.1:9607"),
        decode: silent_decode.into(),
        runtime_type: RuntimeType::Vllm,
    };
    assert_eq!(
        ensure_selection_supports_media_refs(&half, &file_plan, PipelinePin::Any, false)
            .expect_err("prefill's set still applies")
            .code(),
        "media_ref_scheme_not_accepted"
    );
}

fn fetching(url: &str, schemes: &str) -> Arc<dyn Worker> {
    worker(
        url,
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, "inprocess"),
            (MM_MEDIA_REF_SCHEMES_LABEL, schemes),
        ],
    )
}

#[test]
fn a_refusal_names_the_first_refused_scheme_and_what_every_worker_sent_the_url_fetches() {
    let refusal = |schemes: [&str; 2], urls: &[&str]| {
        let pair = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: fetching("grpc://127.0.0.1:9620", schemes[0]),
            decode: fetching("grpc://127.0.0.1:9621", schemes[1]).into(),
            runtime_type: RuntimeType::Vllm,
        };
        let plan = plan(urls.iter().map(|url| image_url(url)).collect());
        match ensure_selection_supports_media_refs(&pair, &plan, PipelinePin::Any, false) {
            Err(MmRefsError::SchemeNotAccepted { scheme, accepted }) => Some((scheme, accepted)),
            answer => {
                assert_eq!(answer, Ok(()), "{schemes:?} for {urls:?}");
                None
            }
        }
    };
    let (web, file, ftp) = ("https://a/1.png", "file:///1.png", "ftp://a/1.png");
    let named = |scheme: &str, accepted: &str| Some((scheme.to_owned(), accepted.to_owned()));
    let unlike = ["https,file", "http,https,ftp"];
    for (schemes, urls, expected) in [
        (unlike, &[web, web][..], None),
        (unlike, &[file][..], named("file", "https")),
        (unlike, &[web, ftp, web, file], named("ftp", "https")),
        (["https", "file"], &[web], named("https", "")),
        (["", "https"], &[file], named("file", "https")),
        ([" HTTPS, ,File ", "file,https,file"], &[web, file], None),
        (
            [" HTTPS, ,File ", "file,https,file"],
            &["/1.png"],
            named("", "file,https"),
        ),
        (["", " , "], &[web, file, ftp], None),
    ] {
        assert_eq!(refusal(schemes, urls), expected, "{schemes:?} for {urls:?}");
    }
}

#[test]
fn the_reads_of_an_encoder_with_every_image_grow_as_the_images_do() {
    let reads_for = |images: usize| {
        let reads = Arc::new(AtomicUsize::new(0));
        let encoder = fetching("grpc://127.0.0.1:9623", "http,https");
        let encoder = counting_url_and_metadata_reads(encoder, Arc::default(), Arc::clone(&reads));
        let assigned = (0..images).map(|item_index| EncodeWorkerAssignment {
            item_index,
            worker: Arc::clone(&encoder),
        });
        let selection = WorkerSelection::Disaggregated {
            encode_assignments: Some(assigned.collect()),
            prefill: fetching("grpc://127.0.0.1:9624", "https"),
            decode: fetching("grpc://127.0.0.1:9625", "https").into(),
            runtime_type: RuntimeType::Vllm,
        };
        let url = |at: usize| ["https://a/1.png", "http://a/1.png"][at % 2];
        let plan = plan((0..images).map(|at| image_url(url(at))).collect());
        let answer =
            ensure_selection_supports_media_refs(&selection, &plan, PipelinePin::Any, false);
        assert_eq!(answer, Ok(()));
        reads.load(Ordering::Relaxed)
    };
    let grown = |from: usize| reads_for(2 * from) - reads_for(from);
    assert_eq!(grown(64), 8 * grown(8));
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_check_that_refuses_nothing_copies_none_of_the_schemes_a_worker_states() {
    let plan = plan(vec![image_url("https://a/1.png"), base64_image("AAAA")]);
    let many: Vec<String> = (0..200).map(|at| format!("scheme-{at}")).collect();
    let bytes = |schemes: &str| {
        let single = WorkerSelection::Single {
            worker: fetching("grpc://127.0.0.1:9622", schemes).into(),
        };
        bytes_allocated_during(|| {
            let answer =
                ensure_selection_supports_media_refs(&single, &plan, PipelinePin::Any, false);
            assert_eq!(answer, Ok(()));
        })
    };
    let few = bytes("https,data");
    assert_eq!(bytes(&format!("{},https,data", many.join(","))), few);
}

fn pipeline_worker(url: &str) -> Arc<dyn Worker> {
    worker(
        url,
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        &[
            (MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR),
            (MM_MEDIA_REF_SCHEMES_LABEL, "http,https,data"),
        ],
    )
}

fn unopted_placeholders() -> PlaceholderTokens {
    let mut placeholders = PlaceholderTokens::default();
    placeholders.insert(Modality::Image, "<|media_pad|>".to_string());
    placeholders
}

#[test]
fn only_unopted_modalities_of_a_specd_model_need_the_pipeline() {
    let image = plan(vec![image_url("https://a/1.png")]);
    assert!(plan_needs_gateway_pipeline(&image, &unopted_placeholders()));
    assert!(!plan_needs_gateway_pipeline(
        &image,
        &expandable_placeholders()
    ));
    assert!(!plan_needs_gateway_pipeline(
        &image,
        &PlaceholderTokens::worker_only()
    ));
    assert!(worker_runs_gateway_pipeline(
        pipeline_worker("grpc://127.0.0.1:9700").as_ref()
    ));
    assert!(!worker_runs_gateway_pipeline(
        capable("grpc://127.0.0.1:9701").as_ref()
    ));

    let audio = plan(vec![MediaContentPart::AudioUrl {
        url: "https://a/x.wav".to_string().into(),
        uuid: None,
    }]);
    let mut audio_opted = PlaceholderTokens::default();
    audio_opted.insert(Modality::Audio, "<|audio_pad|>".to_string());
    audio_opted.set_worker_expandable(Modality::Audio, true);
    assert_eq!(
        media_refs_pipeline_pin(&image, &unopted_placeholders()),
        PipelinePin::Only
    );
    assert_eq!(
        media_refs_pipeline_pin(&audio, &audio_opted),
        PipelinePin::Never
    );
    assert_eq!(
        media_refs_pipeline_pin(&image, &expandable_placeholders()),
        PipelinePin::Any
    );
    assert_eq!(
        media_refs_pipeline_pin(&image, &PlaceholderTokens::worker_only()),
        PipelinePin::Any
    );
}

#[test]
fn worker_mode_forwards_unopted_models_to_a_pipeline_fleet() {
    let components = components(MmProcessingMode::Worker);
    let image = plan(vec![image_url("https://a/1.png")]);
    let unopted = unopted_placeholders();

    let pipeline_fleet = registry_with(vec![
        pipeline_worker("grpc://127.0.0.1:9710"),
        pipeline_worker("grpc://127.0.0.1:9711"),
    ]);
    assert_eq!(
        resolve_mm_processing(&components, &pipeline_fleet, MODEL, &image, &unopted)
            .expect("forwarded to the pipeline workers"),
        MmProcessing::Worker
    );

    let mixed = registry_with(vec![
        pipeline_worker("grpc://127.0.0.1:9712"),
        capable("grpc://127.0.0.1:9713"),
    ]);
    let err = resolve_mm_processing(&components, &mixed, MODEL, &image, &unopted)
        .expect_err("a worker on the engine's processor keeps the opt-in");
    assert_eq!(err, MmRefsError::ModelNotOptedIn(Modality::Image));
    assert!(
        err.to_string().contains(GATEWAY_PIPELINE_PROCESSOR),
        "{err}"
    );

    let empty = registry_with(vec![]);
    assert_eq!(
        resolve_mm_processing(&components, &empty, MODEL, &image, &unopted).expect_err("no fleet"),
        MmRefsError::ModelNotOptedIn(Modality::Image)
    );

    let audio = plan(vec![MediaContentPart::AudioUrl {
        url: "https://a/x.wav".to_string().into(),
        uuid: None,
    }]);
    let mut unopted_audio = PlaceholderTokens::default();
    unopted_audio.insert(Modality::Audio, "<|audio_pad|>".to_string());
    assert_eq!(
        resolve_mm_processing(&components, &pipeline_fleet, MODEL, &audio, &unopted_audio)
            .expect_err("the pipeline expands no audio anchor"),
        MmRefsError::ModelNotOptedIn(Modality::Audio)
    );

    assert_eq!(
        resolve_mm_processing(
            &components,
            &mixed,
            MODEL,
            &image,
            &expandable_placeholders()
        )
        .expect("opted-in model forwards to any capable worker"),
        MmProcessing::Worker
    );
}

#[test]
fn auto_forwards_unopted_models_only_to_a_uniform_pipeline_fleet() {
    let components = components(MmProcessingMode::Auto);
    let image = plan(vec![image_url("https://a/1.png")]);
    let unopted = unopted_placeholders();

    let pipeline_fleet = registry_with(vec![
        pipeline_worker("grpc://127.0.0.1:9720"),
        pipeline_worker("grpc://127.0.0.1:9721"),
    ]);
    assert_eq!(
        resolve_mm_processing(&components, &pipeline_fleet, MODEL, &image, &unopted)
            .expect("resolves"),
        MmProcessing::Worker
    );

    let mixed = registry_with(vec![
        pipeline_worker("grpc://127.0.0.1:9722"),
        capable("grpc://127.0.0.1:9723"),
    ]);
    assert_eq!(
        resolve_mm_processing(&components, &mixed, MODEL, &image, &unopted).expect("resolves"),
        MmProcessing::Router
    );
}

#[test]
fn selection_check_pins_unopted_models_to_pipeline_workers_and_audio_off_them() {
    let image = plan(vec![image_url("https://a/1.png")]);
    let audio = plan(vec![MediaContentPart::AudioUrl {
        url: "https://a/x.wav".to_string().into(),
        uuid: None,
    }]);
    let pipeline_single = WorkerSelection::Single {
        worker: pipeline_worker("grpc://127.0.0.1:9730").into(),
    };
    let engine_single = WorkerSelection::Single {
        worker: capable("grpc://127.0.0.1:9731").into(),
    };
    ensure_selection_supports_media_refs(&pipeline_single, &image, PipelinePin::Only, false)
        .expect("the pipeline worker takes the unopted model");
    assert_eq!(
        ensure_selection_supports_media_refs(&engine_single, &image, PipelinePin::Only, false),
        Err(MmRefsError::PipelineWorkerRequired)
    );
    ensure_selection_supports_media_refs(&engine_single, &image, PipelinePin::Any, false)
        .expect("an opted-in model goes to the engine's processor");

    let half = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: pipeline_worker("grpc://127.0.0.1:9732"),
        decode: capable("grpc://127.0.0.1:9733").into(),
        runtime_type: RuntimeType::Vllm,
    };
    assert_eq!(
        ensure_selection_supports_media_refs(&half, &image, PipelinePin::Only, false),
        Err(MmRefsError::PipelineWorkerRequired)
    );

    assert_eq!(
        ensure_selection_supports_media_refs(&pipeline_single, &audio, PipelinePin::Any, false),
        Err(MmRefsError::PipelineTakesNoAudio)
    );
    ensure_selection_supports_media_refs(&engine_single, &audio, PipelinePin::Any, false)
        .expect("the engine's processor takes audio");
    assert_eq!(
        MmRefsError::PipelineTakesNoAudio.code(),
        "multimodal_not_supported"
    );
    assert_eq!(
        MmRefsError::PipelineWorkerRequired.code(),
        "multimodal_worker_processing_unsupported_model"
    );
}

#[test]
fn assemble_keeps_prompt_order_and_maps_modalities() {
    let refs = assemble_media_refs(&plan(vec![
        image_url("https://a/1.png"),
        MediaContentPart::VideoUrl {
            url: "data:video/mp4;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            fps: None,
            max_long_side_pixel: None,
        },
        image_url("https://a/2.png"),
    ]))
    .expect("assembles");
    let items: Vec<(i32, &str)> = refs
        .items
        .iter()
        .map(|item| (item.modality, item.url.as_str()))
        .collect();
    assert_eq!(
        items,
        vec![
            (common::Modality::Image as i32, "https://a/1.png"),
            (common::Modality::Video as i32, "data:video/mp4;base64,AAAA"),
            (common::Modality::Image as i32, "https://a/2.png"),
        ]
    );
}

#[test]
fn assemble_builds_the_data_url_of_a_base64_part() {
    let refs = assemble_media_refs(&plan(vec![base64_image("AAAA"), base64_audio("BBBB")]))
        .expect("assembles");
    let urls: Vec<&str> = refs.items.iter().map(|item| item.url.as_str()).collect();
    assert_eq!(
        urls,
        vec!["data:image/png;base64,AAAA", "data:audio/wav;base64,BBBB"]
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn hint_detection_builds_no_data_url() {
    let plan = plan(vec![
        base64_image(&"A".repeat(4 << 20)),
        base64_audio(&"B".repeat(1 << 20)),
    ]);
    // Warm the one-time caches on the path (the env-read byte caps) so
    // the counter measures the per-request cost alone.
    assert_eq!(plan_carries_hints(&plan), Ok(PlanHints::default()));
    let bytes = bytes_allocated_during(|| {
        assert_eq!(plan_carries_hints(&plan), Ok(PlanHints::default()));
    });
    assert_eq!(bytes, 0, "detection allocated {bytes} bytes");
}

#[test]
fn audio_refs_require_an_expandable_model_and_stay_in_prompt_order() {
    let plan = plan(vec![
        MediaContentPart::AudioUrl {
            url: "data:audio/wav;base64,AAAA".to_string().into(),
            uuid: None,
        },
        image_url("https://a/1.png"),
    ]);
    assert!(plan.is_forwardable());
    let mut placeholders = expandable_placeholders();
    assert_eq!(
        ensure_worker_expandable(&plan, &placeholders, false),
        Err(MmRefsError::ModelNotOptedIn(Modality::Audio))
    );
    placeholders.set_worker_expandable(Modality::Audio, true);
    ensure_worker_expandable(&plan, &placeholders, false).unwrap();
    let refs = assemble_media_refs(&plan).unwrap();
    assert_eq!(refs.items[0].modality, common::Modality::Audio as i32);
    assert_eq!(refs.items[0].url, "data:audio/wav;base64,AAAA");
    assert_eq!(refs.items[1].modality, common::Modality::Image as i32);
}

#[test]
fn assemble_rejects_unsupported_parts_and_oversized_data_urls() {
    let err = assemble_media_refs(&plan(vec![MediaContentPart::AudioData {
        data: vec![0; 4],
        mime_type: Some("audio/wav".to_string()),
        uuid: None,
    }]))
    .expect_err("raw audio bytes have no reference form");
    assert_eq!(err, MmRefsError::UnsupportedPart("inline audio bytes"));

    let oversized = format!(
        "data:image/png;base64,{}",
        "A".repeat(media::image_max_input_bytes() * 4 / 3 + 8)
    );
    let err =
        assemble_media_refs(&plan(vec![image_url(&oversized)])).expect_err("oversized data url");
    assert_eq!(err.code(), "media_ref_too_large");
}

#[test]
fn url_scheme_and_data_url_size() {
    assert_eq!(url_scheme("HTTPS://a/1.png"), "https");
    assert_eq!(url_scheme("data:image/png;base64,AAAA"), "data");
    assert_eq!(url_scheme("/local/path.png"), "");
    assert_eq!(data_url_payload_bytes("https://a/1.png"), None);
    assert_eq!(
        data_url_payload_bytes("data:image/png;base64,AAAAAAAA"),
        Some(6)
    );
    assert_eq!(data_url_payload_bytes("DATA:text/plain,hello"), Some(5));
}

#[test]
fn resolve_mm_processing_ignores_alias_to_non_ref_worker() {
    let backup: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9999")
            .model(ModelCard::new("backup-no-refs").with_alias(MODEL))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let registry = registry_with(vec![backup]);
    let worker_components = components(MmProcessingMode::Worker);
    let image = plan(vec![image_url("https://a/1.png")]);
    assert_eq!(
        resolve_mm_processing(
            &worker_components,
            &registry,
            MODEL,
            &image,
            &expandable_placeholders(),
        ),
        Ok(MmProcessing::Worker),
        "worker-side media ref check must ignore a replacement worker reached only via alias"
    );
}

#[test]
fn deepseek_v41_low_detail_falls_back_to_router_while_other_tiers_stay_on_worker() {
    let mut placeholders = expandable_placeholders();
    placeholders.set_resizes_low_detail_images(true);
    let detail_fleet = registry_with(vec![applies_hints_and_detail("grpc://127.0.0.1:9950")]);
    let inprocess_fleet = registry_with(vec![applies_no_hints("grpc://127.0.0.1:9951")]);
    let images_with = |details: &[Option<ImageDetail>]| {
        plan(
            details
                .iter()
                .enumerate()
                .map(|(i, &detail)| MediaContentPart::ImageUrl {
                    url: format!("https://a/{i}.png").into(),
                    detail,
                    uuid: None,
                    max_long_side_pixel: None,
                })
                .collect(),
        )
    };
    let original = ImageDetail::parse("original");
    assert_eq!(original, Some(ImageDetail::Auto));

    for mode in [MmProcessingMode::Worker, MmProcessingMode::Auto] {
        let comps = components(mode);
        for fleet in [&detail_fleet, &inprocess_fleet] {
            for details in [
                vec![Some(ImageDetail::Low)],
                vec![Some(ImageDetail::Low), Some(ImageDetail::High)],
                vec![Some(ImageDetail::Low), original],
            ] {
                let mut low_plan = images_with(&details);
                assert_eq!(
                    resolve_mm_processing_for(
                        &comps,
                        fleet,
                        MODEL,
                        &mut low_plan,
                        &placeholders,
                        false,
                    ),
                    Ok(MmProcessing::Router),
                    "{mode:?} {details:?} must preprocess on router"
                );
                assert!(
                    matches!(
                        low_plan.parts().first(),
                        Some(MediaContentPart::ImageUrl {
                            detail: Some(ImageDetail::Low),
                            ..
                        })
                    ),
                    "{mode:?} {details:?} must preserve Low detail for router cap"
                );
            }
        }

        for detail in [
            original,
            Some(ImageDetail::High),
            Some(ImageDetail::Auto),
            None,
        ] {
            let mut p = images_with(&[detail]);
            assert_eq!(
                resolve_mm_processing_for(
                    &comps,
                    &inprocess_fleet,
                    MODEL,
                    &mut p,
                    &placeholders,
                    false,
                ),
                Ok(MmProcessing::Worker),
                "{mode:?} {detail:?} stays on worker"
            );
            let refs = assemble_media_refs(&p).expect("assemble ref");
            assert_eq!(refs.items[0].detail, None, "{mode:?} {detail:?}");
        }
    }
}
