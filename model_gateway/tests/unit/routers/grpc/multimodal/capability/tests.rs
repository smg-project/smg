use super::*;

/// The full backend x modality matrix, mirroring the pre-refactor assembly
/// dispatch so a behavior change surfaces here.
#[test]
fn capability_matrix_matches_backend_support() {
    use Modality::{Audio, Image, ImageEmbeds, Video};
    use RuntimeType::{Mlx, Sglang, TokenSpeed, Trtllm, Vllm};

    // (runtime, modality, expected_supported)
    let cases = [
        (Sglang, Image, true),
        (Sglang, Video, false),
        (Sglang, Audio, false),
        (Vllm, Image, true),
        (Vllm, Video, true),
        (Vllm, Audio, true),
        (Trtllm, Image, true),
        (Trtllm, Video, false),
        (Trtllm, Audio, false),
        (TokenSpeed, Image, true),
        (TokenSpeed, Video, true),
        (TokenSpeed, Audio, true),
        (Mlx, Image, false),
        (Mlx, Video, false),
        (Mlx, Audio, false),
        // ImageEmbeds is a TokenSpeed-only EPD feature.
        (Sglang, ImageEmbeds, false),
        (Vllm, ImageEmbeds, false),
        (Trtllm, ImageEmbeds, false),
        (TokenSpeed, ImageEmbeds, true),
        (Mlx, ImageEmbeds, false),
    ];

    for (runtime, modality, expected) in cases {
        assert_eq!(
            runtime_supports_modality(runtime, modality),
            expected,
            "runtime={runtime} modality={modality} expected supported={expected}"
        );
    }
}

/// Non-gRPC runtimes are never routed to the multimodal gRPC path; they
/// support nothing here.
#[test]
fn non_grpc_runtimes_support_no_modality() {
    for runtime in [RuntimeType::Unspecified, RuntimeType::External] {
        for modality in [Modality::Image, Modality::Video, Modality::Audio] {
            assert!(!runtime_supports_modality(runtime, modality));
        }
    }
}

/// Only image and video need a vision encoder; audio and pre-computed
/// embeddings go by the runtime matrix alone.
#[test]
fn pixel_modalities_are_image_and_video() {
    assert!(is_pixel_modality(Modality::Image));
    assert!(is_pixel_modality(Modality::Video));
    assert!(!is_pixel_modality(Modality::Audio));
    assert!(!is_pixel_modality(Modality::ImageEmbeds));
}

/// A request needs vision for an image among its decoded batches or in
/// its reference plan, and not for audio alone or for no media at all.
#[test]
fn request_needs_vision_for_pixel_media_only() {
    use llm_multimodal::MediaContentPart;

    assert!(!request_needs_vision(None, None));

    let decoded = single_image_intermediate();
    assert!(request_needs_vision(Some(&decoded), None));

    let audio = MediaPlan::new([MediaContentPart::AudioUrl {
        url: "data:audio/wav;base64,AAAA".to_string().into(),
        uuid: None,
    }]);
    assert!(!audio.is_empty());
    assert!(!request_needs_vision(None, Some(&audio)));

    let image = MediaPlan::new([MediaContentPart::ImageUrl {
        url: "data:image/png;base64,AAAA".to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }]);
    assert!(request_needs_vision(None, Some(&image)));
    assert!(!request_needs_vision(None, Some(&MediaPlan::default())));
}

fn single_image_intermediate() -> MultimodalIntermediate {
    use std::{collections::HashMap, sync::Arc};

    use llm_multimodal::{
        EncoderFieldLayouts, ImageDetail, ImageFrame, ImageSource, PlaceholderRange,
        PreprocessedEncoderInputs,
    };
    use ndarray::{ArrayD, IxDyn};

    use super::super::{MediaBatch, PrecomputedMultimodalIntermediate, PromptBinding};

    MultimodalIntermediate::try_new(vec![PrecomputedMultimodalIntermediate {
        preprocessed: PreprocessedEncoderInputs {
            encoder_input: ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![1.0])
                .unwrap()
                .into(),
            feature_token_counts: vec![1],
            item_sizes: vec![(1, 1)],
            model_specific: HashMap::new(),
        },
        media: MediaBatch::Images(vec![Arc::new(ImageFrame::new(
            image::DynamicImage::new_rgb8(1, 1),
            bytes::Bytes::from_static(b"image"),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            "image-hash".to_string(),
        ))]),
        bindings: vec![PromptBinding {
            item_index: 0,
            prompt_ordinal: 0,
            structural: PlaceholderRange {
                offset: 0,
                length: 1,
            },
            patches: vec![],
        }],
        placeholder_token_id: Some(10),
        field_layouts: EncoderFieldLayouts::default(),
        keep_on_cpu_keys: vec![],
        encoder_input_key: None,
    }])
    .unwrap()
}

/// The early check accepts a supported (backend, modality) pair and rejects
/// an unsupported one with the single consistent message.
#[test]
fn early_check_gates_backend_modality() {
    let intermediate = single_image_intermediate();

    // Image on SGLang is supported.
    assert!(ensure_backend_supports_modalities(RuntimeType::Sglang, &intermediate).is_ok());

    // Image on MLX is not.
    let err = ensure_backend_supports_modalities(RuntimeType::Mlx, &intermediate).unwrap_err();
    assert_eq!(err.to_string(), "backend mlx does not support image inputs");
}

/// Packed inputs reach only an engine that reads them, even from a worker
/// of another engine that registered after the spec was applied.
#[test]
fn packed_inputs_reach_only_an_engine_that_reads_them() {
    let intermediate =
        single_image_intermediate().with_encoder_input_format(EncoderInputFormat::Packed);
    assert!(ensure_backend_supports_modalities(RuntimeType::TokenSpeed, &intermediate).is_ok());
    let err = ensure_backend_supports_modalities(RuntimeType::Vllm, &intermediate).unwrap_err();
    assert!(err.to_string().contains("does not read"), "{err}");
}

mod pool {
    use std::sync::Arc;

    use llm_multimodal::MediaContentPart;
    use openai_protocol::model_card::ModelCard;
    use smg_worker::identity::basic::{ConnectionMode, WorkerType};

    use super::*;
    use crate::routers::{
        common::snapshot::test_support::{grpc_worker, registry_with},
        grpc::backend_client::BasicWorkerBuilder,
    };

    const MODEL: &str = "pool-test-model";
    /// The role the rule judges in a router of regular workers.
    const REGULAR: WorkerType = WorkerType::Regular;

    /// A gRPC-pipeline worker of `runtime` serving the model, with `labels`.
    fn worker_of(url: &str, runtime: RuntimeType, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
        grpc_worker(url, MODEL, runtime, labels)
    }

    fn worker(url: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
        worker_of(url, RuntimeType::Vllm, labels)
    }

    /// A vLLM gRPC-pipeline worker of `worker_type` serving the model,
    /// with or without a vision encoder by its label: one side of a
    /// disaggregated fleet.
    fn role_worker(url: &str, worker_type: WorkerType, vision: bool) -> Arc<dyn Worker> {
        let vision = if vision { "true" } else { "false" };
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .label(SUPPORTS_VISION_LABEL, vision)
                .build(),
        )
    }

    fn engine_worker(url: &str, runtime: RuntimeType) -> Arc<dyn Worker> {
        worker_of(url, runtime, &[])
    }

    fn image_part() -> MediaContentPart {
        MediaContentPart::ImageUrl {
            url: "data:image/png;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }
    }

    fn audio_part() -> MediaContentPart {
        MediaContentPart::AudioUrl {
            url: "data:audio/wav;base64,AAAA".to_string().into(),
            uuid: None,
        }
    }

    fn image_plan() -> MediaPlan {
        MediaPlan::new([image_part()])
    }

    fn video_part() -> MediaContentPart {
        MediaContentPart::VideoUrl {
            url: "data:video/mp4;base64,AAAA".to_string().into(),
            uuid: None,
            fps: Some(0.5),
            max_long_side_pixel: None,
        }
    }

    fn video_plan() -> MediaPlan {
        MediaPlan::new([video_part()])
    }

    /// The refusal as the client reads it: `(code, message)`.
    async fn refusal(response: Response) -> (String, String) {
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
        let code = response.headers()[error::HEADER_X_SMG_ERROR_CODE]
            .to_str()
            .expect("code header")
            .to_string();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("drain body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("json error body");
        assert_eq!(body["error"]["code"], code, "{body}");
        let message = body["error"]["message"]
            .as_str()
            .expect("message")
            .to_string();
        (code, message)
    }

    /// A video to a pool whose every engine takes no video is refused in
    /// preparation, before any byte of the clip is fetched or decoded,
    /// with the code and the sentence worker selection gave after the
    /// decode; an image to the same pool goes on, and so does a video to
    /// an engine that takes it.
    #[tokio::test]
    async fn video_to_a_pool_whose_engines_take_no_video_is_refused_before_the_decode() {
        let pool = registry_with(vec![engine_worker(
            "grpc://10.0.0.1:1",
            RuntimeType::Sglang,
        )]);
        let response =
            ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR).unwrap_err();
        let (code, message) = refusal(response).await;
        assert_eq!(code, "multimodal_not_supported");
        assert_eq!(message, "backend sglang does not support video inputs");

        assert!(ensure_model_accepts_media(&pool, MODEL, &image_plan(), false, REGULAR).is_ok());
        for runtime in [RuntimeType::Vllm, RuntimeType::TokenSpeed] {
            let pool = registry_with(vec![engine_worker("grpc://10.0.0.1:1", runtime)]);
            assert!(
                ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR).is_ok(),
                "{runtime}"
            );
        }
    }

    /// Default SGLang workers retain the early refusal; only native media
    /// reference workers may fetch and preprocess video at the destination.
    #[test]
    fn sglang_video_requires_an_advertised_native_media_processor() {
        use crate::routers::grpc::multimodal::refs::MM_PROCESSOR_LABEL;

        for (processor, expected) in [("", false), ("python", false), ("smg", true)] {
            let pool = registry_with(vec![worker_of(
                "grpc://10.0.0.1:1",
                RuntimeType::Sglang,
                &[(MM_PROCESSOR_LABEL, processor)],
            )]);
            assert_eq!(
                ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR).is_ok(),
                expected,
                "processor={processor:?}"
            );
        }
    }

    /// The sentence is the one worker selection writes for the same pair
    /// after the decode, so a client sees one refusal whichever check
    /// answers; a pool of several engines that take none of a modality
    /// names them all.
    #[tokio::test]
    async fn the_preparation_refusal_reads_as_the_selection_refusal() {
        let mlx = registry_with(vec![engine_worker("grpc://10.0.0.1:1", RuntimeType::Mlx)]);
        let early =
            ensure_model_accepts_media(&mlx, MODEL, &image_plan(), false, REGULAR).unwrap_err();
        let (_, early_message) = refusal(early).await;
        let late =
            ensure_backend_supports_modalities(RuntimeType::Mlx, &single_image_intermediate())
                .unwrap_err();
        assert_eq!(early_message, late.to_string());

        let two = registry_with(vec![
            engine_worker("grpc://10.0.0.1:1", RuntimeType::Trtllm),
            engine_worker("grpc://10.0.0.2:1", RuntimeType::Sglang),
        ]);
        let response =
            ensure_model_accepts_media(&two, MODEL, &video_plan(), false, REGULAR).unwrap_err();
        let (_, message) = refusal(response).await;
        assert_eq!(
            message,
            "backends sglang, trtllm do not support video inputs"
        );
    }

    /// Audio follows the matrix in preparation as it did at selection,
    /// unless a worker processes media references itself: what its
    /// engine's own processor takes is the reference gates' call.
    #[tokio::test]
    async fn audio_follows_the_matrix_unless_a_worker_processes_media_itself() {
        use crate::routers::grpc::multimodal::refs::MM_PROCESSOR_LABEL;

        let audio = MediaPlan::new([audio_part()]);
        let vllm = registry_with(vec![engine_worker("grpc://10.0.0.1:1", RuntimeType::Vllm)]);
        assert!(ensure_model_accepts_media(&vllm, MODEL, &audio, false, REGULAR).is_ok());
        let sglang = registry_with(vec![engine_worker(
            "grpc://10.0.0.1:1",
            RuntimeType::Sglang,
        )]);
        let response =
            ensure_model_accepts_media(&sglang, MODEL, &audio, false, REGULAR).unwrap_err();
        let (code, message) = refusal(response).await;
        assert_eq!(code, "multimodal_not_supported");
        assert_eq!(message, "backend sglang does not support audio inputs");

        let tokenspeed = registry_with(vec![engine_worker(
            "grpc://10.0.0.1:1",
            RuntimeType::TokenSpeed,
        )]);
        assert!(ensure_model_accepts_media(&tokenspeed, MODEL, &audio, false, REGULAR).is_ok());

        let refs = registry_with(vec![worker(
            "grpc://10.0.0.1:1",
            &[(MM_PROCESSOR_LABEL, "inprocess")],
        )]);
        assert!(worker_accepts_media_refs(
            refs.get_by_model(MODEL)[0].as_ref()
        ));
        assert!(ensure_model_accepts_media(&refs, MODEL, &audio, false, REGULAR).is_ok());
    }

    /// Where the gateway processes every item itself it hands a worker
    /// no reference, so the worker's own media processor takes nothing
    /// off the matrix. vLLM accepts preprocessed audio as well as images,
    /// whether the worker also advertises its own processor or not.
    #[test]
    fn a_workers_own_processor_takes_nothing_off_the_matrix_where_the_router_processes() {
        use crate::routers::grpc::multimodal::refs::MM_PROCESSOR_LABEL;

        let audio = MediaPlan::new([audio_part()]);
        let refs = registry_with(vec![worker(
            "grpc://10.0.0.1:1",
            &[(MM_PROCESSOR_LABEL, "inprocess")],
        )]);
        assert!(ensure_model_accepts_media(&refs, MODEL, &audio, true, REGULAR).is_ok());
        assert!(ensure_model_accepts_media(&refs, MODEL, &image_plan(), true, REGULAR).is_ok());
    }

    /// A pool of mixed engines where one takes the modality passes
    /// preparation: selection answers for the worker it picks. A model
    /// with no pipeline worker (none registered, or HTTP workers only)
    /// is left to selection as well.
    #[test]
    fn a_mixed_or_empty_pool_is_left_to_selection() {
        let mixed = registry_with(vec![
            engine_worker("grpc://10.0.0.1:1", RuntimeType::Sglang),
            engine_worker("grpc://10.0.0.2:1", RuntimeType::Vllm),
        ]);
        assert!(ensure_model_accepts_media(&mixed, MODEL, &video_plan(), false, REGULAR).is_ok());
        assert!(ensure_model_accepts_media(
            &registry_with(vec![]),
            MODEL,
            &video_plan(),
            false,
            REGULAR
        )
        .is_ok());
        let http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://10.0.0.3:1")
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        assert!(ensure_model_accepts_media(
            &registry_with(vec![http]),
            MODEL,
            &video_plan(),
            false,
            REGULAR
        )
        .is_ok());
    }

    /// The language-model-only rule answers first, so a video to such a
    /// pool keeps the refusal that names the model.
    #[tokio::test]
    async fn the_language_model_only_rule_answers_before_the_matrix() {
        let pool = registry_with(vec![worker_of(
            "grpc://10.0.0.1:1",
            RuntimeType::Sglang,
            &[(SUPPORTS_VISION_LABEL, "false")],
        )]);
        let response =
            ensure_model_accepts_media(&pool, MODEL, &video_plan(), false, REGULAR).unwrap_err();
        let (code, message) = refusal(response).await;
        assert_eq!(code, "multimodal_not_supported");
        assert!(
            message.starts_with(&format!("video input is not supported by model '{MODEL}'")),
            "{message}"
        );
    }

    /// Only a pool whose every worker says `supports_vision=false` is
    /// language model only; an absent label keeps today's reading
    /// (capable), and an empty pool is left to worker selection.
    #[test]
    fn pool_is_language_model_only_when_every_worker_says_so() {
        let lmo = |url| worker(url, &[(SUPPORTS_VISION_LABEL, "false")]);
        let vision = |url| worker(url, &[(SUPPORTS_VISION_LABEL, "true")]);
        let unlabeled = |url| worker(url, &[]);

        let all_lmo = registry_with(vec![lmo("grpc://10.0.0.1:1"), lmo("grpc://10.0.0.2:1")]);
        assert!(model_workers_language_model_only(&all_lmo, MODEL, REGULAR));

        let mixed = registry_with(vec![lmo("grpc://10.0.0.1:1"), vision("grpc://10.0.0.2:1")]);
        assert!(!model_workers_language_model_only(&mixed, MODEL, REGULAR));

        let legacy = registry_with(vec![
            lmo("grpc://10.0.0.1:1"),
            unlabeled("grpc://10.0.0.2:1"),
        ]);
        assert!(!model_workers_language_model_only(&legacy, MODEL, REGULAR));

        let empty = registry_with(vec![]);
        assert!(!model_workers_language_model_only(&empty, MODEL, REGULAR));
        assert!(!model_workers_language_model_only(
            &all_lmo,
            "another-model",
            REGULAR
        ));
    }

    /// Packed inputs suit a fleet unless one of its gRPC workers runs an
    /// engine that does not read them; with none registered, worker
    /// selection answers.
    #[test]
    fn a_fleet_reads_packed_inputs_unless_another_engine_is_registered() {
        let packed = |registry: &WorkerRegistry| {
            fleet_reads_format(registry, MODEL, EncoderInputFormat::Packed)
        };
        let tokenspeed = |url| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Regular)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .connection_mode(ConnectionMode::Grpc)
                    .build(),
            )
        };
        assert!(packed(&registry_with(vec![])));
        assert!(packed(&registry_with(vec![tokenspeed(
            "grpc://10.0.0.1:1"
        )])));
        let mixed = registry_with(vec![
            tokenspeed("grpc://10.0.0.1:1"),
            worker("grpc://10.0.0.2:1", &[]),
        ]);
        assert!(!packed(&mixed));
        assert!(fleet_reads_format(
            &mixed,
            MODEL,
            EncoderInputFormat::Reference
        ));
        // An HTTP worker of the model is outside the gRPC pool.
        let http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://10.0.0.3:1")
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        assert!(packed(&registry_with(vec![
            tokenspeed("grpc://10.0.0.1:1"),
            http
        ])));
    }

    /// The answers a membership snapshot keeps are read again once the
    /// membership changes: a worker registered after a request has read
    /// them moves each one.
    #[test]
    fn a_worker_registered_after_the_first_read_moves_the_kept_answers() {
        let packed = |registry: &WorkerRegistry| {
            fleet_reads_format(registry, MODEL, EncoderInputFormat::Packed)
        };
        let registry = registry_with(vec![worker_of(
            "grpc://10.0.0.1:1",
            RuntimeType::TokenSpeed,
            &[(SUPPORTS_VISION_LABEL, "false")],
        )]);
        assert!(model_workers_language_model_only(&registry, MODEL, REGULAR));
        assert!(packed(&registry));

        assert!(registry
            .register(worker("grpc://10.0.0.2:1", &[]))
            .is_some());
        assert!(!model_workers_language_model_only(
            &registry, MODEL, REGULAR
        ));
        assert!(!packed(&registry));
    }

    /// A prefill/decode pair is judged by its prefill workers, the side
    /// that takes the pixels. A pair whose prefill workers are all gone
    /// (only decode workers without the encoder are left) refuses no
    /// image request: worker selection answers for the missing role, as
    /// it does for a text request. Prefill workers without the encoder
    /// refuse it whatever the decode workers say, and one prefill worker
    /// with the encoder lets it through.
    #[tokio::test]
    async fn a_pair_is_judged_by_its_prefill_workers() {
        const PAIR: WorkerType = WorkerType::Prefill;
        let prefill = |url, vision| role_worker(url, WorkerType::Prefill, vision);
        let decode = |url, vision| role_worker(url, WorkerType::Decode, vision);

        let decode_alone = registry_with(vec![decode("grpc://10.0.0.1:1", false)]);
        assert!(!model_workers_language_model_only(
            &decode_alone,
            MODEL,
            PAIR
        ));
        for plan in [image_plan(), video_plan(), MediaPlan::new([audio_part()])] {
            assert!(ensure_model_accepts_media(&decode_alone, MODEL, &plan, false, PAIR).is_ok());
        }

        let no_encoder_on_the_prefill_side = registry_with(vec![
            prefill("grpc://10.0.0.1:1", false),
            decode("grpc://10.0.0.2:1", true),
        ]);
        let response = ensure_model_accepts_media(
            &no_encoder_on_the_prefill_side,
            MODEL,
            &image_plan(),
            false,
            PAIR,
        )
        .unwrap_err();
        let (code, message) = refusal(response).await;
        assert_eq!(code, "multimodal_not_supported");
        assert!(
            message.starts_with(&format!(
                "image input is not supported by model '{MODEL}': none of its prefill workers"
            )),
            "{message}"
        );

        let as_deployed = registry_with(vec![
            prefill("grpc://10.0.0.1:1", true),
            decode("grpc://10.0.0.2:1", false),
        ]);
        assert!(
            ensure_model_accepts_media(&as_deployed, MODEL, &image_plan(), false, PAIR).is_ok()
        );
    }

    /// An encode/prefill/decode fleet is judged by its encode workers.
    /// Its prefill and decode workers run without the encoder and say
    /// nothing: with an encode worker that has one the request passes,
    /// with the encode workers all gone it passes on to worker
    /// selection, and with encode workers that have none it is refused.
    #[test]
    fn an_encode_fleet_is_judged_by_its_encode_workers() {
        const FLEET: WorkerType = WorkerType::Encode;
        let rest = || {
            vec![
                role_worker("grpc://10.0.0.2:1", WorkerType::Prefill, false),
                role_worker("grpc://10.0.0.3:1", WorkerType::Decode, false),
            ]
        };
        let with_encode = |vision| {
            let mut workers = rest();
            workers.push(role_worker("grpc://10.0.0.1:1", WorkerType::Encode, vision));
            registry_with(workers)
        };

        let as_deployed = with_encode(true);
        assert!(
            ensure_model_accepts_media(&as_deployed, MODEL, &image_plan(), false, FLEET).is_ok()
        );

        let encode_gone = registry_with(rest());
        assert!(!model_workers_language_model_only(
            &encode_gone,
            MODEL,
            FLEET
        ));
        assert!(
            ensure_model_accepts_media(&encode_gone, MODEL, &image_plan(), false, FLEET).is_ok()
        );
        // The same workers under a pair's rule: the prefill side would
        // take the pixels there, and it has no encoder.
        assert!(model_workers_language_model_only(
            &encode_gone,
            MODEL,
            WorkerType::Prefill
        ));

        let no_encoder = with_encode(false);
        assert!(
            ensure_model_accepts_media(&no_encoder, MODEL, &image_plan(), false, FLEET).is_err()
        );
    }

    /// The regular workers are judged alone too: a worker of another
    /// role, registered beside them, does not make a pool of regular
    /// workers without the encoder read as capable, nor one with it as
    /// language model only.
    #[test]
    fn the_regular_workers_are_judged_without_the_other_roles() {
        let regular = |url, vision| role_worker(url, WorkerType::Regular, vision);
        let without = registry_with(vec![
            regular("grpc://10.0.0.1:1", false),
            role_worker("grpc://10.0.0.2:1", WorkerType::Encode, true),
        ]);
        assert!(model_workers_language_model_only(&without, MODEL, REGULAR));
        let with = registry_with(vec![
            regular("grpc://10.0.0.1:1", true),
            role_worker("grpc://10.0.0.2:1", WorkerType::Decode, false),
        ]);
        assert!(!model_workers_language_model_only(&with, MODEL, REGULAR));
    }

    /// Media to a language-model-only pool is a 400 naming the modality
    /// and the model; text-only requests and capable pools pass.
    #[test]
    fn media_to_a_language_model_only_pool_is_a_bad_request() {
        let all_lmo = registry_with(vec![worker(
            "grpc://10.0.0.1:1",
            &[(SUPPORTS_VISION_LABEL, "false")],
        )]);
        let response =
            ensure_model_accepts_media(&all_lmo, MODEL, &image_plan(), false, WorkerType::Regular)
                .unwrap_err();
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "multimodal_not_supported"
        );

        assert!(
            ensure_model_accepts_media(&all_lmo, MODEL, &MediaPlan::default(), false, REGULAR)
                .is_ok()
        );

        let vision = registry_with(vec![worker(
            "grpc://10.0.0.1:1",
            &[(SUPPORTS_VISION_LABEL, "true")],
        )]);
        assert!(ensure_model_accepts_media(&vision, MODEL, &image_plan(), false, REGULAR).is_ok());
    }

    /// The label speaks for the vision encoder only: audio to a
    /// language-model-only pool is not the label's refusal (an engine
    /// that takes audio passes with the label on; one that does not gets
    /// the matrix's sentence, as at worker selection), and a request
    /// mixing audio with an image is refused for the image alone.
    #[tokio::test]
    async fn audio_to_a_language_model_only_pool_is_not_refused_by_the_label() {
        let audio = MediaPlan::new([audio_part()]);
        assert!(!audio.is_empty());
        assert!(pixel_modalities(&audio).is_empty());
        let takes_audio = registry_with(vec![worker_of(
            "grpc://10.0.0.1:1",
            RuntimeType::TokenSpeed,
            &[(SUPPORTS_VISION_LABEL, "false")],
        )]);
        assert!(ensure_model_accepts_media(&takes_audio, MODEL, &audio, false, REGULAR).is_ok());

        let all_lmo = registry_with(vec![worker(
            "grpc://10.0.0.1:1",
            &[(SUPPORTS_VISION_LABEL, "false")],
        )]);
        assert!(ensure_model_accepts_media(&all_lmo, MODEL, &audio, false, REGULAR).is_ok());

        let mixed = MediaPlan::new([audio_part(), image_part()]);
        assert_eq!(pixel_modalities(&mixed), vec![Modality::Image]);
        let response =
            ensure_model_accepts_media(&all_lmo, MODEL, &mixed, false, REGULAR).unwrap_err();
        let (code, message) = refusal(response).await;
        assert_eq!(code, "multimodal_not_supported");
        assert!(
            message.starts_with("image input is not supported by model"),
            "{message}"
        );
    }
}
