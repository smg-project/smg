use std::sync::Arc;

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, WorkerType, NIXL_CONNECTOR},
    test_support::no_health_check,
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
/// Forward references only to gRPC workers advertising a supported processor.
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

/// An inline clip or image whose data URL header the request got wrong
/// is refused at the door as the invalid URL it would make, echoed by a
/// bounded prefix: a media type that is not one type/subtype pair (the
/// chat door writes `audio/<format>` from `input_audio.format` as sent, so
/// a MIME type there doubles the header and an empty format breaks it),
/// or a payload that itself opens with a data URL header. A restricted-name
/// subtype of any case passes; the payload's symbols stay unread.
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
    // A MIME type as the format: the header the door would build doubles it.
    refused(
        clip("audio/audio/wav", "UklG"),
        "data:audio/audio/wav;base64,UklG",
    );
    // An empty format: no subtype; a subtype opening with a separator.
    refused(clip("audio/", "UklG"), "data:audio/;base64,UklG");
    refused(clip("audio/+x", "UklG"), "data:audio/+x;base64,UklG");
    // No slash (the Messages door copies `source.media_type` as sent), a
    // parameter, a trailing space: not one type/subtype pair.
    refused(image("jpeg", "AAAA"), "data:jpeg;base64,AAAA");
    refused(
        clip("audio/wav;rate=16000", "UklG"),
        "data:audio/wav;rate=16000;base64,UklG",
    );
    refused(image("image/png ", "AAAA"), "data:image/png ;base64,AAAA");
    // A data URL sent as the payload (read trimmed): wrapped a second time.
    refused(
        clip("audio/wav", " data:audio/wav;base64,UklG"),
        "data:audio/wav;base64, data:audio/wav;base64,UklG",
    );
    refused(
        image("image/png", "DATA:image/png;base64,AAAA"),
        "data:image/png;base64,DATA:image/png;base64,AAAA",
    );
    // The echo is bounded.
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
    // Well-formed headers pass whatever the payload's symbols or the subtype's case.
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

/// A reference no engine serves is refused at the door, before a worker
/// is selected, in the media connector's own words under the router-side
/// pipeline's code for the same media: an empty url, a data URL whose
/// header names no base64 payload, an empty payload (a URL part's or a
/// base64 source's); a well-formed reference still forwards untouched, a
/// data URL with parameters before the marker among them.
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
    let schemes = worker_media_ref_schemes(w.as_ref());
    assert_eq!(schemes.len(), 3);
    assert!(schemes.contains("http") && schemes.contains("https") && schemes.contains("data"));
}

/// A model without a registry spec: worker placement forwards it, auto
/// forwards it when every worker of the model processes media itself and
/// refuses it otherwise, router placement refuses it; the refusal names
/// the router's missing spec, not the model.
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

/// A request that states a sampling rate for its clips
/// (`media_io_kwargs.video.fps`) is routed as it is without the key: the
/// rate is no part's own, so a model without a spec, whose clip nothing
/// but a worker processes, is still forwarded, under worker placement
/// and under the automatic one.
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

/// An encode-prefill-decode pool resolves to router-side processing under
/// `auto`, whatever its workers advertise: references never travel on
/// that pipeline, so a pool whose workers all accept them would otherwise
/// resolve to a mode selection refuses, with a 400 naming the mode the
/// router already runs.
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

/// Under worker-side placement a model with workers and none that
/// processes media references is refused in preparation, as the fleet
/// verdict it is: a terminal 503 under the code selection has always
/// answered the condition with, whose message names the flag and the
/// fix. One capable worker lifts it (selection picks it); an empty pool
/// is left to selection; a hinted request the router can serve keeps its
/// router fallback; a fault of the request keeps its 400.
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

    // An engine of another family never processes references either.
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

    // A pool with an encode worker runs the encode-prefill-decode
    // pipeline, on which media references never travel whatever the
    // workers advertise: left to selection, whose refusal is the
    // request's own 400 and names the fix that applies there.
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

/// What readiness names: under worker-side placement, a model with a
/// worker that reports a vision encoder and no worker that processes
/// media references. A pool without the label (unknown) or with a
/// `false` (a text-only engine) is not it, one capable worker takes the
/// model off the list, a model with an encode worker is never on it (nor
/// is its registration warned about), and the other placements name
/// nothing.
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
        // Two vision workers, neither processes references: held.
        worker_of("vl-b", "grpc://127.0.0.1:9900", &vision),
        worker_of("vl-b", "grpc://127.0.0.1:9901", &vision),
        // A vision worker without, beside one with: the model is served.
        worker_of("vl-a", "grpc://127.0.0.1:9902", &vision),
        worker_of("vl-a", "grpc://127.0.0.1:9903", &vision_capable),
        // Text-only and unlabeled pools say nothing about media.
        worker_of("text", "grpc://127.0.0.1:9904", &text_only),
        worker_of("legacy", "grpc://127.0.0.1:9905", &[]),
        // An encode-prefill-decode pool: references never travel on it,
        // so its vision sides without a processor are not what readiness
        // waits on.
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
    // The registration warning follows the same line: vl-b's worker is
    // said, the encode-prefill-decode pool's vision side is not, and a
    // capable worker beside a plain one is not either; the plain one
    // beside it is said, with the pool serving the media (the line's
    // consequence reads the pool, `pool_processes_media_refs`).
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

    // The predicate behind it, per worker.
    assert!(vision_worker_without_media_processing(workers[0].as_ref()));
    assert!(!vision_worker_without_media_processing(workers[3].as_ref()));
    assert!(!vision_worker_without_media_processing(workers[4].as_ref()));
    assert!(!vision_worker_without_media_processing(workers[5].as_ref()));
}

#[test]
fn worker_mode_is_strict() {
    let components = components(MmProcessingMode::Worker);
    // No registered workers: the decision is still Worker; selection enforces.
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

    // The hints are the router pipeline's knobs: a request carrying one
    // is preprocessed here, whichever item carries it.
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

    // Plain items still forward.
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

    // The router expands the placeholders itself, so the model's worker
    // expansion is not consulted for a hinted request.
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

    // A part with no reference form is still refused by name, before or
    // after the hinted one.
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

    // Without a spec the router cannot apply the hints: the request is
    // refused for the hint, not for the missing spec.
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

    // vLLM also accepts the router's audio tensors. A hinted request
    // carrying audio is processed locally so its image hint takes effect;
    // the same audio without a hint still forwards.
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

/// A worker that processes media references and applies both per-item sizing
/// hints (`mm_item_hints`) and per-item `detail` (`mm_item_detail`).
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

/// A worker that processes media references and applies their per-item
/// hints: the Rust servicer on the gateway's own pipeline (older than
/// `mm_item_detail`).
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

/// A worker that processes media references and says it applies no hints,
/// as the Python servicer's proto default does.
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

/// An SGLang worker on the gateway's own pipeline that claims the label: its
/// wire carries a reference's URL alone, so it never applies hints.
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

/// An image and a video, each with its hints.
fn hinted_plan() -> MediaPlan {
    plan(vec![
        hinted_image("https://a/1.png", 504),
        hinted_video("https://a/1.mp4", Some(2.0), Some(1008)),
    ])
}

/// Placeholders the engine's processor expands for images and videos.
fn image_and_video_placeholders() -> PlaceholderTokens {
    let mut placeholders = expandable_placeholders();
    placeholders.insert(Modality::Video, "<|video_pad|>".to_string());
    placeholders.set_worker_expandable(Modality::Video, true);
    placeholders
}

/// Only a vLLM worker whose label reads `true` applies hints: one that says
/// `false`, one without the label, and an SGLang worker whatever it claims
/// do not.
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

/// Under worker-side placement a hinted request forwards, its hints on the
/// references and `hints_forwarded` on the placement metric, when every
/// media-processing worker of the model applies them; a worker that
/// processes no media takes no part in that verdict. A fleet with one
/// media-processing worker that does not apply them (the Python servicer, a
/// servicer older than the label, an SGLang worker), or a plan no worker
/// that applies them may take, keeps the router's own pipeline, as before
/// the label.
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
    // An image sent as a base64 source carries its cap on the data URL the
    // wire takes.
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

    // Audio beside a hinted image pins the plan off the gateway's own
    // pipeline, the one that applies the hints: no worker that applies them
    // may take it, so the router applies them, as before the label.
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

/// A hinted plan forwards to workers that apply hints, where the router's
/// pipeline used to sample its clips at the rate the request states
/// (`media_io_kwargs.video.fps`): that rate rides each clip that states none
/// of its own, a clip's own rate wins, and an image carries none. A plan
/// without hints forwards its clips as before, with no rate.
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

    // A rate the request states outside the range a part's own rate is held
    // to rides no clip: a worker would refuse it as the rate of a part.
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

/// A hinted image of a detail-resizing family that sets a non-default `detail`
/// stays with the router's pipeline when the fleet does not advertise
/// `mm_item_detail`: under `worker` placement it is preprocessed here
/// (`detail_fallback`) even when the fleet applies sizing hints
/// (`mm_item_hints`). `auto`, the default, sets no explicit detail and
/// forwards.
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

/// Per-item `detail` (`low`/`high`) on images and videos of a detail-resizing
/// family forwards to a fleet whose workers all advertise
/// `mm_item_detail=true`, falls back to the router on an old or mixed fleet
/// (never silently dropping `detail`, even without other hints), and omits
/// `auto` from the wire so older workers serve it directly.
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

    // Capable fleet: forwards detail-only images/videos and hinted+detailed images.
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

    // Old, mixed, or inprocess fleets: never silently drop `detail` under
    // either `worker` or `auto` placement.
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
        // `auto` detail normalizes to absent on the wire and forwards cleanly.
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

    // Wire assembly emits `"low"`/`"high"` on images and videos and omits `auto`/`None`.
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

    // Selection backstop refuses a worker without `mm_item_detail`.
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

/// A model with no gateway media spec (`PlaceholderTokens::worker_only()`) on
/// an `inprocess` fleet that does not advertise `mm_item_detail` must keep
/// forwarding detail-only image requests instead of refusing them under either
/// `auto` or `worker` placement: `resolve_mm_processing_for` clears `detail` on
/// the forwarded plan so `assemble_media_refs` omits `MediaRef.detail` and the
/// selection backstop admits the `inprocess` worker cleanly. Sizing hints on a
/// worker-only model still return `HintUnsupported` under `worker` placement.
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

    // When a worker-only fleet mixes an `inprocess` worker with an
    // `mm_item_detail` worker, `detail` must be preserved (never cleared) so
    // worker selection can steer the request to the capable worker.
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

    // Sizing hints on a worker-only model cannot be silently dropped and still
    // fail with `HintUnsupported` under `worker` placement.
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

/// On a mixed worker-only PD fleet, `resolve_mm_processing_for` checks the
/// snapshot's gRPC [`PdPairIndex`] under the live [`PdPairingMode`]: when the
/// detail-capable prefill and detail-capable decode have incompatible pairing
/// keys (so selection cannot pair them), `detail` falls back to
/// `detail_dropped` instead of failing at selection. When they share a
/// compatible pair (or pairing checks are disabled via `PdPairingMode::Off`),
/// `detail` is preserved and metered as `detail_steered`.
#[test]
fn mixed_worker_only_pd_fleet_checks_pair_compatibility_for_detail() {
    use smg_worker::pd::pairing::PdPairingMode;

    use crate::{config::PolicyConfig, policies::PolicyRegistry};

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
        c.policy_registry = Some(Arc::new(
            PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(pairing),
        ));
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

    // Disjoint connectors: detail-capable P1 (NixlConnector) only pairs with
    // incapable D1 (NixlConnector); incapable P2 (MooncakeConnector) only pairs
    // with detail-capable D2 (MooncakeConnector).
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

    // With pairing checks disabled (`PdPairingMode::Off`), same-runtime P1 and
    // D2 can pair, so `detail` is preserved and steered.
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

    // Compatible mixed PD fleet: detail-capable P1 and D2 share NixlConnector
    // alongside incapable P2 and D1, so Strict pairing preserves `detail`.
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

    // A detail-capable Regular worker registered alongside an incapable PD
    // fleet must not steer a PD router (`pixels_go_to = WorkerType::Prefill`),
    // since PD selection cannot pick Regular workers.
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

/// On a mixed worker-only EPD fleet (`pixels_go_to = WorkerType::Encode`),
/// `resolve_mm_processing_for` checks that a detail-capable encode worker can
/// actually hand off to a compatible prefill/decode pair: split EC connectors
/// fall back to `detail_dropped` instead of failing at selection with
/// `DetailNotApplied`, while matching EC connectors preserve `detail`
/// (`detail_steered`).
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

    // Split EC connectors: detail-capable encoder A is on ECConnectorA while
    // the prefill and incapable encoder B share ECConnectorB -> detail_dropped.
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

    // Matching EC connector: detail-capable encoder A shares ECConnectorB with
    // the prefill alongside incapable encoder B -> detail_steered.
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

    // A detail-capable Push encoder with `supports_vision="false"` cannot serve
    // images; when another vision-capable encoder on the same EC connector
    // lacks `mm_item_detail`, both `Auto` and `Worker` fall back to
    // `detail_dropped` so the vision-capable encoder serves the request.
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

    // On a Regular router (`pixels_go_to = WorkerType::Regular`), a registered
    // Push+detail Encode worker must not trick `Auto`'s uniform check into
    // keeping `detail` when the Regular worker is `inprocess`: it falls back
    // to `detail_dropped`, whereas a detail-capable Regular worker keeps
    // `detail` (`detail_steered`).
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

/// For families whose spec resizes media by `detail`, a video or image with
/// non-default `detail` (`low` / `high`) stays on the router pipeline
/// (`detail_fallback`) for workers lacking `mm_item_detail` in both `auto` and
/// `worker` modes (whether or not sizing hints like `fps` are present), while
/// forwarding to vLLM workers advertising `mm_item_detail` or SGLang
/// `PreparedInput` encode pools that carry `ImageOption.detail`. Models
/// without a spec (`worker_only`) and non-resizing families clear unsupported
/// `detail` and keep forwarding to capable workers; mixed encode pools retain
/// forwarding for requests without `detail`.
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
        // Workers without `mm_item_detail`: for a detail-resizing spec,
        // non-default detail on video (with or without fps) or image must stay
        // on router.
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
        // vLLM workers advertising `mm_item_detail` forward unhinted image and
        // video detail in both `auto` and `worker` modes (and hinted video
        // detail in `worker` mode).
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
        // SGLang Managed EPD (`PreparedInput`) carries `ImageOption.detail` for
        // unhinted images and videos in both `auto` and `worker` modes.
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
        // Models without a spec (`worker_only`) and non-resizing specs ignore
        // `detail` on the router and must keep forwarding to capable workers
        // rather than refusing or falling back, clearing unsupported `detail`
        // so the wire does not trigger a worker refusal.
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

    // Mixed encode pools (`PreparedInput` + `Push` with EC transfer) keep
    // forwarding requests without `detail` under `auto`, while falling back to
    // the router when a resizing spec requires `detail` on every encoder.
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

    // Unhinted non-default `detail` fallback emits `reason="detail_fallback"`
    // under both `worker` and `auto` modes when the fleet would otherwise
    // forward, while a non-uniform fleet under `auto` preserves `auto_mixed`.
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

/// On a vLLM EPD router (`pixels_go_to == WorkerType::Encode`), a
/// pipeline-pinned family (`worker_expandable = false`) whose Push encoders
/// run `mm_processor=smg` (`mm_item_hints` / `mm_item_detail`) and whose
/// EC-consumer prefill advertises `mm_processor=inprocess` judges the encode
/// workers consistently in both `fleet_applies_media_hints` and
/// `fleet_runs_gateway_pipeline`: unhinted, hinted, and detail requests forward
/// cleanly (even when the prefill advertises `inprocess` or carries no
/// `mm_processor` label) instead of failing with `ModelNotOptedIn` or falling
/// back to the router. When an encoder itself runs `inprocess`, hinted/detail
/// requests fall back to the router and unhinted requests fall back under
/// `auto` or return `ModelNotOptedIn` under `worker`.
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

    // Worker mode: SMG encoder forwards unhinted, hinted, and detail-only plans
    // regardless of whether the prefill runs `inprocess` or has no `mm_processor`.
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
        // Auto mode: detail-only plan also forwards via auto_pipeline.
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
    // When the encoder itself runs `inprocess`, unhinted plans fall back to the
    // router under `auto` and return ModelNotOptedIn under `worker`, while
    // hinted and detail plans fall back to router preprocessing.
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

/// A hinted image of a family the engine's processor does not expand is
/// pinned to the gateway's own pipeline, whose forwarding needs every media
/// worker on it. A fleet whose media workers all say they apply hints, one
/// of them off that pipeline (a label set by hand), keeps the router's
/// preprocessing instead of refusing the family.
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

/// `auto` keeps every hinted request in the router, a fleet that applies
/// the hints included: only `worker` placement forwards them.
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

/// The hints a plan forwards need every worker the references reach to
/// apply them: the fleet verdict of preparation has this backstop for a
/// pool that changed in between. A plain plan asks nothing of the label; on
/// a pair both sides take the references, on the encode-prefill-decode
/// pipeline the encode workers the items are assigned to.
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

/// The scheme refusal's remedy follows the refused scheme: a file URL
/// names the worker's local-media flag, a data URL (an inline image the
/// worker's labels leave out) gets the accepted list alone, and the
/// sentence's head is the same for both.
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

/// The empty scheme of a bare path or a port-less host written without a
/// scheme (what the scheme read gives them; a host with a port reads as a
/// scheme of its own) is refused like any scheme the worker's labels leave
/// out: the accepted list alone, no local-media remedy, since a scheme-less
/// string is not a file URL.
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

    // A vLLM decode worker running as a language model only, which processes
    // no references: a stripped decode side takes the prefill's media
    // identity, so no reference reaches it and it is not judged. A side that
    // is not stripped, or a decode worker of another runtime, is.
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

    // Both workers fetch: the accepted schemes are the intersection of what
    // each advertising worker fetches.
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

    // A worker that advertises no schemes leaves the other worker's set in force.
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

/// A worker running the gateway's own pipeline, which expands any
/// spec's anchor itself.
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

/// A spec'd model whose image anchor the engine's own processor does not
/// expand.
fn unopted_placeholders() -> PlaceholderTokens {
    let mut placeholders = PlaceholderTokens::default();
    placeholders.insert(Modality::Image, "<|media_pad|>".to_string());
    placeholders
}

/// Only a spec'd model with a modality the engine's processor does not
/// expand needs the pipeline pin: an opted-in modality and a model
/// without a spec (whose template renders the engine's own placeholders)
/// go to any worker that processes references.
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

    // The pin selection reads: the pipeline alone for an unopted anchor,
    // never the pipeline for audio, either otherwise.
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

/// Strict worker mode forwards a model the engine's processor cannot
/// expand when every media-processing worker of the model runs the
/// gateway's own pipeline; a fleet mixing in the engine's processors, or
/// one with no such worker yet, keeps the refusal that names the opt-in.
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

    // The pipeline takes no audio, so an unopted audio anchor is refused
    // here, with the opt-in named, rather than forwarded to a refusal.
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

    // An opted-in model needs no pipeline worker, as before.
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

/// `auto` forwards an unopted model only to a fleet made entirely of
/// pipeline workers; one worker on the engine's processor sends the
/// model back to the gateway's own pipeline, as before.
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

/// Selection pins an unopted model's references to pipeline workers on
/// every worker, and keeps audio off a pipeline worker, which takes none.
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

/// Hint detection classifies the parts and builds no URL: the data URL of
/// a base64 part is built once, at assembly, so detection allocates nothing
/// however large the payloads are.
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
