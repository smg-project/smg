use std::{
    fs,
    pin::Pin,
    sync::atomic::{AtomicU16, Ordering},
};

use tempfile::TempDir;
use tokio::sync::oneshot;

use super::*;

#[test]
fn image_fingerprint_is_hashed_once_per_request_shape() {
    let config = MultimodalModelConfig::new(
        serde_json::json!({"model_type": "qwen2_vl"}),
        PreProcessorConfig::default(),
        None,
    );
    let hashes = std::cell::Cell::new(0u64);
    let fingerprint = |tokenizer: &str, model: &str, dtype, transparency| {
        config
            .image_fingerprint(tokenizer, model, dtype, transparency, || {
                hashes.set(hashes.get() + 1);
                Ok(hashes.get())
            })
            .unwrap()
    };
    let keep = TransparencyPolicy::KeepAlpha;
    assert_eq!(fingerprint("tok", "model", None, keep), 1);
    assert_eq!(fingerprint("tok", "model", None, keep), 1);
    assert_eq!(hashes.get(), 1, "the second request read the memo");
    assert_eq!(
        fingerprint("tok", "model", Some(EncoderDtype::BFloat16), keep),
        2
    );
    assert_eq!(
        fingerprint("tok", "model", None, TransparencyPolicy::DropAlpha),
        3
    );
    assert_eq!(fingerprint("other-tokenizer", "model", None, keep), 4);
    assert_eq!(fingerprint("tok", "other-model", None, keep), 5);
    assert_eq!(fingerprint("tok", "model", None, keep), 1);
    assert_eq!(
        fingerprint("tok", "model", Some(EncoderDtype::BFloat16), keep),
        2
    );
    assert_eq!(hashes.get(), 5);
}

#[test]
fn only_a_family_that_reads_the_window_selector_builds_an_overlay() {
    use llm_multimodal::ModelMetadata;
    use llm_tokenizer::mock::MockTokenizer;

    let mock = MockTokenizer::new();
    let tokenizer = super::super::RegistryTokenizer(&mock);
    let registry = ModelRegistry::default();
    let loaded = |model_type: &str| {
        let config = serde_json::json!({ "model_type": model_type });
        let spec = registry
            .lookup(&ModelMetadata {
                model_id: "test",
                tokenizer: &tokenizer,
                config: &config,
            })
            .unwrap();
        let config = MultimodalModelConfig::new(config, PreProcessorConfig::default(), None);
        (spec, config)
    };

    let (spec, other) = loaded("qwen2_vl");
    assert!(other.for_runtime(spec, RuntimeType::Sglang).is_none());
    assert!(other.runtime_overlays.read().is_empty());

    let (spec, reader) = loaded("step3_vl");
    let first = reader.for_runtime(spec, RuntimeType::Sglang).unwrap();
    assert_eq!(
        first
            .preprocessor_config
            .get_extra::<bool>(INCLUSIVE_WINDOW_KEY),
        Some(true)
    );
    let second = reader.for_runtime(spec, RuntimeType::Sglang).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert!(reader.for_runtime(spec, RuntimeType::Vllm).is_none());
    assert_eq!(reader.runtime_overlays.read().len(), 1);
}

#[test]
fn a_config_builds_its_audio_processor_once_and_keeps_its_refusal() {
    use bytes::Bytes;
    use llm_multimodal::{audio::DecodedAudio, AudioClip, AudioSource, ModelMetadata};
    use llm_tokenizer::mock::MockTokenizer;

    let mock = MockTokenizer::new();
    let tokenizer = super::super::RegistryTokenizer(&mock);
    let registry = ModelRegistry::default();
    let lookup = |config: &serde_json::Value| {
        registry
            .lookup(&ModelMetadata {
                model_id: "test",
                tokenizer: &tokenizer,
                config,
            })
            .unwrap()
    };

    let omni = serde_json::json!({"model_type": "qwen3_omni_moe"});
    let spec = lookup(&omni);
    let config_160 = MultimodalModelConfig::new(
        omni.clone(),
        PreProcessorConfig::from_json(r#"{"hop_length": 160}"#).unwrap(),
        None,
    );
    let gate = std::sync::Barrier::new(4);
    let concurrent: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    gate.wait();
                    config_160.audio_processor(spec).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let first = &concurrent[0];
    assert!(concurrent[1..].iter().all(|p| Arc::ptr_eq(first, p)));
    assert!(Arc::ptr_eq(
        first,
        &config_160.audio_processor(spec).unwrap()
    ));

    let config_320 = MultimodalModelConfig::new(
        omni,
        PreProcessorConfig::from_json(r#"{"hop_length": 320}"#).unwrap(),
        None,
    );
    let reloaded = config_320.audio_processor(spec).unwrap();
    assert!(!Arc::ptr_eq(first, &reloaded));
    let clip = [Arc::new(AudioClip::new(
        Bytes::new(),
        DecodedAudio {
            samples: vec![0.1; 16_000],
            sample_rate: 16_000,
        },
        AudioSource::InlineBytes,
        String::new(),
    ))];
    assert_ne!(
        first.preprocess(&clip).unwrap().feature_token_counts,
        reloaded.preprocess(&clip).unwrap().feature_token_counts,
    );

    for (raw, expected) in [
        (
            serde_json::json!({"model_type": "llava"}),
            "No audio processor registered for model spec: llava",
        ),
        (
            serde_json::json!({"model_type": "muse_spark"}),
            "No audio processor registered for model spec: muse_spark",
        ),
        (
            serde_json::json!({
                "model_type": "NemotronH_Nano_Omni_Reasoning_V3",
                "sound_config": {"subsampling_factor": 4}
            }),
            "The audio processor of model spec nemotron_omni cannot be built: ",
        ),
    ] {
        let spec = lookup(&raw);
        let cfg = MultimodalModelConfig::new(raw, PreProcessorConfig::default(), None);
        let cold = cfg.audio_processor(spec).err().unwrap().to_string();
        let warm = cfg.audio_processor(spec).err().unwrap().to_string();
        assert_eq!(cold, warm);
        assert!(cold.starts_with(expected), "{cold}");
        assert!(format!("{cfg:?}").contains("AudioProcessor"));
    }
}

#[tokio::test]
async fn registry_get_or_load_reads_from_local_dir_and_caches() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("config.json"),
        r#"{"model_type":"phi3_v","image_token_index":32044}"#,
    )
    .unwrap();
    fs::write(
        tmp.path().join("preprocessor_config.json"),
        r#"{"image_processor_type":"Phi3VImageProcessor"}"#,
    )
    .unwrap();
    let source = tmp.path().to_string_lossy().into_owned();

    let reg = MultimodalConfigRegistry::new();
    let first = reg.get_or_load("tok-uuid-2", &source).await.unwrap();
    assert_eq!(first.config["model_type"].as_str(), Some("phi3_v"));

    let second = reg.get_or_load("tok-uuid-2", &source).await.unwrap();
    assert!(
        Arc::ptr_eq(&first, &second),
        "second call must hit cache and return same Arc"
    );
}

#[tokio::test]
async fn registry_get_or_load_falls_back_when_preprocessor_config_missing() {
    let tmp = TempDir::new().unwrap();
    fs::write(tmp.path().join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    let source = tmp.path().to_string_lossy().into_owned();

    let reg = MultimodalConfigRegistry::new();
    let loaded = reg
        .get_or_load("tok-uuid-nopp", &source)
        .await
        .expect("must fall back to default preprocessor_config");
    assert_eq!(loaded.config["model_type"].as_str(), Some("llama"));
    assert!(reg.get("tok-uuid-nopp").is_some());
}

/// The Hub client asks for a file its cache lacks with one GET and reads the status before anything
/// else.
pub(crate) async fn hub_answering(status: Arc<AtomicU16>) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    #[expect(
        clippy::disallowed_methods,
        reason = "the test's Hub lives as long as the test's runtime, which ends it"
    )]
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let status = status.load(Ordering::SeqCst);
            #[expect(
                clippy::disallowed_methods,
                reason = "one answer per connection, ended with the test's runtime"
            )]
            tokio::spawn(async move {
                let mut request = [0u8; 4096];
                let _ = socket.read(&mut request).await;
                let reason = if status == 404 {
                    "Not Found"
                } else {
                    "Service Unavailable"
                };
                let answer = format!(
                    "HTTP/1.1 {status} {reason}\r\ncontent-length: 0\r\n\
                         connection: close\r\n\r\n"
                );
                let _ = socket.write_all(answer.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    endpoint
}

fn hub_cache(home: &Path, repo: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
    let commit = "0".repeat(40);
    let repo_dir = home
        .join("hub")
        .join(format!("models--{}", repo.replace('/', "--")));
    let snapshot = repo_dir.join("snapshots").join(&commit);
    fs::create_dir_all(&snapshot).unwrap();
    fs::create_dir_all(repo_dir.join("refs")).unwrap();
    fs::write(repo_dir.join("refs").join("main"), commit).unwrap();
    for (name, text) in files {
        fs::write(snapshot.join(name), text).unwrap();
    }
    snapshot
}

pub(crate) struct HubEnv {
    previous: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _turn: tokio::sync::MutexGuard<'static, ()>,
}

static HUB_ENV_TURN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

impl HubEnv {
    pub(crate) async fn set(home: &Path, endpoint: &str) -> Self {
        let turn = HUB_ENV_TURN.lock().await;
        let previous = ["HF_HOME", "HF_ENDPOINT"]
            .into_iter()
            .map(|name| (name, std::env::var_os(name)))
            .collect();
        std::env::set_var("HF_HOME", home);
        std::env::set_var("HF_ENDPOINT", endpoint);
        Self {
            previous,
            _turn: turn,
        }
    }
}

impl Drop for HubEnv {
    fn drop(&mut self) {
        // The variables go back before the turn is released (the fields drop after this body).
        for (name, value) in self.previous.drain(..) {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

#[tokio::test]
async fn registry_get_or_load_does_not_cache_a_default_after_a_failed_fetch() {
    let home = TempDir::new().unwrap();
    let status = Arc::new(AtomicU16::new(503));
    let endpoint = hub_answering(status.clone()).await;
    let _env = HubEnv::set(home.path(), &endpoint).await;
    let config_json = r#"{"model_type":"llama"}"#;
    let reg = MultimodalConfigRegistry::new();

    let snapshot = hub_cache(home.path(), "cell/failing", &[("config.json", config_json)]);
    let failed = reg
        .get_or_load("tok-uuid-failed", "cell/failing")
        .await
        .expect_err("a 503 on preprocessor_config.json fails the request");
    assert!(
        llm_multimodal::hub::HubFetchError::is(&failed),
        "the failure is the typed one the gateway answers as a 502: {failed:#}"
    );
    let failed = format!("{failed:#}");
    assert!(
        failed.contains("preprocessor_config.json") && failed.contains("503"),
        "the error names the file and the Hub's answer: {failed}"
    );
    assert!(
        reg.get("tok-uuid-failed").is_none(),
        "nothing is cached after a failed fetch"
    );

    fs::write(
        snapshot.join("preprocessor_config.json"),
        r#"{"size":{"shortest_edge":448}}"#,
    )
    .unwrap();
    status.store(404, Ordering::SeqCst);
    let loaded = reg
        .get_or_load("tok-uuid-failed", "cell/failing")
        .await
        .expect("the file is read on the next request");
    assert_eq!(
        loaded.preprocessor_config.get_shortest_edge(),
        Some(448),
        "the checkpoint's values, not the default"
    );
    let again = reg
        .get_or_load("tok-uuid-failed", "cell/failing")
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&loaded, &again), "cached once it was read");

    hub_cache(home.path(), "cell/absent", &[("config.json", config_json)]);
    let absent = reg
        .get_or_load("tok-uuid-absent", "cell/absent")
        .await
        .expect("a 404 is a checkpoint without the file");
    assert_eq!(absent.preprocessor_config.get_shortest_edge(), None);
    assert!(
        reg.get("tok-uuid-absent").is_some(),
        "an absent file is cached as the default, as before"
    );

    status.store(503, Ordering::SeqCst);
    let failed = reg
        .get_or_load("tok-uuid-cold", "cell/cold")
        .await
        .expect_err("a 503 on config.json fails the request");
    assert!(
        llm_multimodal::hub::HubFetchError::is(&failed),
        "config.json's 503 is the typed failure: {failed:#}"
    );
    let failed = format!("{failed:#}");
    assert!(
        failed.contains("download config.json for") && failed.contains("503"),
        "the error names config.json and the Hub's answer: {failed}"
    );
    assert!(reg.get("tok-uuid-cold").is_none(), "nothing is cached");
    status.store(404, Ordering::SeqCst);
    let missing = reg
        .get_or_load("tok-uuid-missing", "cell/missing")
        .await
        .expect_err("a checkpoint without config.json fails the request");
    assert!(
        !llm_multimodal::hub::HubFetchError::is(&missing),
        "config.json's 404 is not a failure of the Hub: {missing:#}"
    );
    assert!(
        format!("{missing:#}").contains("config.json"),
        "the error names the file: {missing:#}"
    );
    assert!(reg.get("tok-uuid-missing").is_none(), "nothing is cached");

    // Without a token the Hub answers a repository that does not exist
    // with a 401: the same plain error, not a failure of the Hub.
    status.store(401, Ordering::SeqCst);
    let refused = reg
        .get_or_load("tok-uuid-refused", "cell/refused")
        .await
        .expect_err("a 401 on config.json fails the request");
    assert!(
        !llm_multimodal::hub::HubFetchError::is(&refused),
        "config.json's 401 is not a failure of the Hub: {refused:#}"
    );
    assert!(reg.get("tok-uuid-refused").is_none(), "nothing is cached");

    hub_cache(home.path(), "cell/gated", &[("config.json", config_json)]);
    let gated = reg
        .get_or_load("tok-uuid-gated", "cell/gated")
        .await
        .expect_err("a 401 on a processor config fails the request");
    assert!(
        !llm_multimodal::hub::HubFetchError::is(&gated),
        "a processor config's 401 is not a failure of the Hub: {gated:#}"
    );
    let gated = format!("{gated:#}");
    assert!(
        gated.contains("preprocessor_config.json") && gated.contains("401"),
        "the error names the file and the Hub's answer: {gated}"
    );
    assert!(reg.get("tok-uuid-gated").is_none(), "nothing is cached");
}

#[tokio::test]
async fn registry_get_or_load_does_not_ask_the_hub_for_a_local_source() {
    let home = TempDir::new().unwrap();
    let _env = HubEnv::set(home.path(), "http://127.0.0.1:9").await;
    let model_dir = TempDir::new().unwrap();

    for (source, said) in [
        (model_dir.path().join("worker-only"), "is not on this host"),
        (model_dir.path().to_path_buf(), "no config.json in"),
    ] {
        let source = source.to_string_lossy().into_owned();
        let failed = MultimodalConfigRegistry::new()
            .get_or_load("tok-uuid-local", &source)
            .await
            .expect_err("a local source without config.json fails the request");
        assert!(
            !failed.to_string().contains(&source),
            "the client's sentence names the path: {failed:#}"
        );
        assert!(
            !llm_multimodal::hub::HubFetchError::is(&failed),
            "the Hub was asked: {failed:#}"
        );
        assert!(
            format!("{failed:#}").contains(&source),
            "the log's chain names the path: {failed:#}"
        );
        assert!(
            format!("{failed:#}").contains(said),
            "the log's sentence: {failed:#}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn registry_get_or_load_gives_up_on_a_hub_that_never_answers() {
    let home = TempDir::new().unwrap();
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", silent.local_addr().unwrap());
    let _env = HubEnv::set(home.path(), &endpoint).await;
    hub_cache(
        home.path(),
        "cell/silent",
        &[("config.json", r#"{"model_type":"llama"}"#)],
    );
    let reg = MultimodalConfigRegistry::new();

    let failed = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        reg.get_or_load("tok-uuid-silent", "cell/silent"),
    )
    .await
    .expect("the fetch's own bound ends the wait, long before this one")
    .expect_err("a fetch with no answer fails within its bound");
    assert!(
        llm_multimodal::hub::HubFetchError::is(&failed),
        "{failed:#}"
    );
    let failed = format!("{failed:#}");
    assert!(
        failed.contains("preprocessor_config.json") && failed.contains("no answer within"),
        "the error names the file and the elapsed bound: {failed}"
    );
    assert!(
        reg.get("tok-uuid-silent").is_none(),
        "nothing is cached after a fetch that ran out of its bound"
    );

    let failed = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        reg.get_or_load("tok-uuid-silent-cold", "cell/silent-cold"),
    )
    .await
    .expect("the fetch's own bound ends the wait, long before this one")
    .expect_err("a fetch with no answer fails within its bound");
    assert!(
        llm_multimodal::hub::HubFetchError::is(&failed),
        "{failed:#}"
    );
    let failed = format!("{failed:#}");
    assert!(
        failed.contains("download config.json for") && failed.contains("no answer within"),
        "the error names config.json and the elapsed bound: {failed}"
    );
    assert!(
        reg.get("tok-uuid-silent-cold").is_none(),
        "nothing is cached after a fetch that ran out of its bound"
    );
    drop(silent);
}

#[test]
fn load_video_preprocessor_config_ignores_missing_video_processor_key() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("processor_config.json"),
        r#"{"image_processor":{"image_processor_type":"Qwen3VLImageProcessor"}}"#,
    )
    .unwrap();

    assert!(load_video_preprocessor_config(tmp.path()).is_none());
}

#[test]
fn load_video_preprocessor_config_reads_video_processor_key() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("processor_config.json"),
        r#"{"video_processor":{"image_processor_type":"Qwen3VLVideoProcessor","do_resize":true}}"#,
    )
    .unwrap();

    let config = load_video_preprocessor_config(tmp.path()).expect("video_processor should parse");
    assert_eq!(
        config.image_processor_type.as_deref(),
        Some("Qwen3VLVideoProcessor")
    );
    assert_eq!(config.do_resize, Some(true));
}

#[test]
fn load_image_preprocessor_config_merges_the_feature_extractor_section() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("processor_config.json"),
        r#"{"feature_extractor":{"feature_extractor_type":"AudioFeatureExtractor","sampling_rate":24000,"samples_per_token":1920,"padding_value":0.0},
                "image_processor":{"image_processor_type":"NestedImageProcessor","do_resize":true}}"#,
    )
    .unwrap();

    let nested = load_image_preprocessor_config(tmp.path())
        .expect("the image section with the extractor section merged in");
    assert_eq!(
        nested.image_processor_type.as_deref(),
        Some("NestedImageProcessor")
    );
    assert_eq!(nested.do_resize, Some(true));
    assert_eq!(nested.get_extra::<usize>("sampling_rate"), Some(24_000));
    assert_eq!(nested.get_extra::<usize>("samples_per_token"), Some(1_920));
    assert_eq!(
        nested
            .get_extra::<String>("feature_extractor_type")
            .as_deref(),
        Some("AudioFeatureExtractor")
    );

    fs::write(
        tmp.path().join("preprocessor_config.json"),
        r#"{"image_processor_type":"LegacyImageProcessor","sampling_rate":16000}"#,
    )
    .unwrap();
    let legacy = load_image_preprocessor_config(tmp.path()).expect("legacy image config");
    assert_eq!(
        legacy.image_processor_type.as_deref(),
        Some("LegacyImageProcessor")
    );
    assert_eq!(legacy.get_extra::<usize>("sampling_rate"), Some(16_000));
    assert_eq!(legacy.get_extra::<usize>("samples_per_token"), Some(1_920));

    fs::remove_file(tmp.path().join("preprocessor_config.json")).unwrap();
    fs::write(
        tmp.path().join("processor_config.json"),
        r#"{"feature_extractor":{"sampling_rate":24000}}"#,
    )
    .unwrap();
    let audio_only = load_image_preprocessor_config(tmp.path())
        .expect("the extractor section alone is a config");
    assert_eq!(audio_only.image_processor_type, None);
    assert_eq!(audio_only.get_extra::<usize>("sampling_rate"), Some(24_000));

    fs::write(
        tmp.path().join("processor_config.json"),
        r#"{"video_processor":{"image_processor_type":"VideoProcessor"}}"#,
    )
    .unwrap();
    assert!(load_image_preprocessor_config(tmp.path()).is_none());
}

#[test]
fn load_image_preprocessor_config_preserves_legacy_precedence_and_falls_back() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("processor_config.json"),
        r#"{"image_processor":{"image_processor_type":"NestedImageProcessor"}}"#,
    )
    .unwrap();
    let legacy_path = tmp.path().join("preprocessor_config.json");
    fs::write(
        &legacy_path,
        r#"{"image_processor_type":"LegacyImageProcessor"}"#,
    )
    .unwrap();

    let legacy =
        load_image_preprocessor_config(tmp.path()).expect("legacy image config should parse");
    assert_eq!(
        legacy.image_processor_type.as_deref(),
        Some("LegacyImageProcessor")
    );

    fs::write(&legacy_path, "{malformed-json").unwrap();
    let nested = load_image_preprocessor_config(tmp.path())
        .expect("malformed legacy config should fall back to nested image_processor");
    assert_eq!(
        nested.image_processor_type.as_deref(),
        Some("NestedImageProcessor")
    );

    fs::remove_file(legacy_path).unwrap();
    let nested_without_legacy = load_image_preprocessor_config(tmp.path())
        .expect("missing legacy config should fall back to nested image_processor");
    assert_eq!(
        nested_without_legacy.image_processor_type.as_deref(),
        Some("NestedImageProcessor")
    );
}

fn native_policy() -> serde_json::Value {
    serde_json::json!({
        "patch_size":40,
        "temporal_patch_size":2,
        "include_extra_column":false,
        "rescale_image_frac":null,
        "rescale_image_max_upscaled_long_edge":null,
        "stretch_to_padded_grid":false,
        "overlay_rgba_images_on_checkerboard":true,
        "requires_image_grid_thw":true
    })
}

#[tokio::test]
async fn registry_loads_native_image_preprocessing_policy() {
    use llm_multimodal::vision::processors::Inkling2ImageProcessor;

    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("config.json"),
        r#"{"model_type":"inkling2"}"#,
    )
    .unwrap();
    fs::write(
        tmp.path().join("image_preprocessing.json"),
        native_policy().to_string(),
    )
    .unwrap();
    fs::write(
        tmp.path().join("preprocessor_config.json"),
        r#"{"do_resize":true}"#,
    )
    .unwrap();
    let registry = MultimodalConfigRegistry::new();
    let loaded = registry
        .get_or_load("native-policy", tmp.path().to_str().unwrap())
        .await
        .unwrap();
    Inkling2ImageProcessor::validate_config(&loaded.preprocessor_config).unwrap();
}

#[tokio::test]
async fn registry_loads_released_processor_config_section() {
    use llm_multimodal::vision::processors::Inkling2ImageProcessor;

    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("config.json"),
        r#"{"model_type":"inkling2"}"#,
    )
    .unwrap();
    fs::write(
        tmp.path().join("processor_config.json"),
        serde_json::json!({
            "image_processor": {
                "do_convert_rgb": true,
                "do_normalize": true,
                "do_rescale": true,
                "image_mean": [0.5, 0.5, 0.5],
                "image_processor_type": "Inkling2ImageProcessor",
                "image_std": [0.5, 0.5, 0.5],
                "rescale_factor": 0.00392156862745098,
                "size": {"height": 40, "width": 40}
            },
            "image_token": "<|unused_200054|>",
            "processor_class": "Inkling2Processor"
        })
        .to_string(),
    )
    .unwrap();
    let registry = MultimodalConfigRegistry::new();
    let loaded = registry
        .get_or_load("released-policy", tmp.path().to_str().unwrap())
        .await
        .unwrap();
    Inkling2ImageProcessor::validate_config(&loaded.preprocessor_config).unwrap();
}

#[test]
fn missing_or_malformed_native_policy_cannot_use_generic_defaults() {
    use llm_multimodal::vision::processors::Inkling2ImageProcessor;

    let tmp = TempDir::new().unwrap();
    let generic = tmp.path().join("preprocessor_config.json");
    fs::write(&generic, r#"{"do_resize":true}"#).unwrap();
    let missing = load_image_preprocessor_config(tmp.path()).unwrap();
    assert!(Inkling2ImageProcessor::validate_config(&missing).is_err());
    let native = tmp.path().join("image_preprocessing.json");
    fs::write(&native, "{malformed").unwrap();
    assert!(load_image_preprocessor_config(tmp.path()).is_none());
    assert!(Inkling2ImageProcessor::validate_config(&PreProcessorConfig::default()).is_err());
    let mut policy = native_policy();
    policy["patch_size"] = serde_json::json!(39);
    fs::write(&native, policy.to_string()).unwrap();
    let wrong = load_image_preprocessor_config(tmp.path()).unwrap();
    assert!(Inkling2ImageProcessor::validate_config(&wrong).is_err());
}

#[tokio::test]
async fn registry_remove_drops_cached_entry() {
    let reg = MultimodalConfigRegistry::new();
    let cfg = Arc::new(MultimodalModelConfig::new(
        serde_json::json!({"model_type":"phi3_v"}),
        PreProcessorConfig::from_json(r#"{"image_processor_type":"Phi3VImageProcessor"}"#).unwrap(),
        None,
    ));
    reg.insert("tok-uuid-rm".to_string(), cfg.clone());
    assert!(reg.get("tok-uuid-rm").is_some());

    let removed = reg.remove("tok-uuid-rm").expect("remove returns the entry");
    assert!(Arc::ptr_eq(&removed, &cfg));
    assert!(reg.get("tok-uuid-rm").is_none());
    assert!(reg.remove("tok-uuid-rm").is_none());
}

#[tokio::test]
async fn registry_get_or_load_hits_preloaded_entry_without_touching_source() {
    let reg = MultimodalConfigRegistry::new();
    let cfg = Arc::new(MultimodalModelConfig::new(
        serde_json::json!({"model_type":"phi3_v"}),
        PreProcessorConfig::from_json(r#"{"image_processor_type":"Phi3VImageProcessor"}"#).unwrap(),
        None,
    ));
    reg.insert("tok-uuid-3".to_string(), cfg.clone());

    let bad_source = "/nonexistent/worker-only/path-that-would-fail";
    let got = reg
        .get_or_load("tok-uuid-3", bad_source)
        .await
        .expect("preloaded entry must be returned without touching source");
    assert!(Arc::ptr_eq(&got, &cfg));
}

#[test]
fn components_take_placement_and_pixel_cache_from_the_settings() {
    use super::super::settings::{Setting, SettingSource};

    let settings = MultimodalSettings {
        processing: Setting {
            value: MmProcessingMode::Worker,
            source: SettingSource::Flag,
        },
        ..MultimodalSettings::default()
    };
    let components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &settings,
    )
    .unwrap();
    assert_eq!(components.processing, MmProcessingMode::Worker);
    assert!(
        components.pixel_cache.is_none(),
        "0 MiB keeps the cache off"
    );
}

#[tokio::test]
async fn components_enforce_media_fetch_timeouts() {
    use std::time::Duration;

    use llm_multimodal::{ImageFetchConfig, MediaFault, MediaSource, VideoFetchConfig};

    use crate::config::RouterConfig;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/media", listener.local_addr().unwrap());
    let settings = MultimodalSettings::resolve_with(
        &RouterConfig {
            mm_fetch_timeout_ms: Some(50),
            mm_video_fetch_timeout_ms: Some(100),
            mm_allow_private_media_hosts: true,
            ..RouterConfig::default()
        },
        |_| Ok(None),
    )
    .unwrap();
    let components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &settings,
    )
    .unwrap();
    let connector = &components.media_connector;
    for modality in ["image", "audio", "video"] {
        let source = MediaSource::Url(url.to_string().into());
        let fetch = async {
            match modality {
                "image" => connector
                    .fetch_image(source, ImageFetchConfig::default())
                    .await
                    .map(|_| ()),
                "audio" => connector.fetch_audio(source).await.map(|_| ()),
                _ => connector
                    .fetch_video(source, VideoFetchConfig::default())
                    .await
                    .map(|_| ()),
            }
        };
        let error = tokio::time::timeout(Duration::from_secs(2), fetch)
            .await
            .expect("configured budget must expire before the default")
            .unwrap_err();
        assert_eq!(error.fault(), MediaFault::Transient, "{modality}: {error}");
        assert!(
            error.to_string().contains("timed out"),
            "{modality}: {error}"
        );
    }
}

#[tokio::test]
async fn components_enforce_media_fetch_retries() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use llm_multimodal::{MediaFault, MediaSource};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use crate::config::RouterConfig;

    let spawn_flaky_server = || async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_for_task = Arc::clone(&hits);
        #[expect(clippy::disallowed_methods, reason = "local loopback test server")]
        tokio::spawn(async move {
            for attempt in 0..3usize {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                hits_for_task.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf).await;
                let response: &[u8] = if attempt == 0 {
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy"
                } else {
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                };
                let _ = stream.write_all(response).await;
                let _ = stream.shutdown().await;
            }
        });
        (format!("http://{addr}/media.bin"), hits)
    };

    let (url, hits) = spawn_flaky_server().await;
    let default_settings = MultimodalSettings::resolve_with(
        &RouterConfig {
            mm_allow_private_media_hosts: true,
            ..RouterConfig::default()
        },
        |_| Ok(None),
    )
    .unwrap();
    let default_components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &default_settings,
    )
    .unwrap();
    let err = default_components
        .media_connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .unwrap_err();
    assert_eq!(err.fault(), MediaFault::Transient);
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    let (url, hits) = spawn_flaky_server().await;
    let retry_settings = MultimodalSettings::resolve_with(
        &RouterConfig {
            mm_allow_private_media_hosts: true,
            mm_fetch_max_retries: Some(2),
            mm_fetch_initial_backoff_ms: Some(1),
            mm_fetch_max_backoff_ms: Some(5),
            ..RouterConfig::default()
        },
        |_| Ok(None),
    )
    .unwrap();
    let retry_components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &retry_settings,
    )
    .unwrap();
    let media = retry_components
        .media_connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .unwrap();
    assert_eq!(media.bytes.as_ref(), b"ok");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[test]
fn a_required_turbojpeg_is_refused_exactly_when_the_library_is_missing() {
    use llm_multimodal::jpeg_turbo::{turbojpeg_available, TurboJpegPolicy};

    use super::super::settings::{Setting, SettingSource};

    let settings = MultimodalSettings {
        turbojpeg: Setting {
            value: TurboJpegPolicy::Require,
            source: SettingSource::Flag,
        },
        ..MultimodalSettings::default()
    };
    let result = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &settings,
    );
    if turbojpeg_available() {
        assert!(result.is_ok(), "{:#}", result.err().unwrap());
    } else {
        let error = format!("{:#}", result.err().expect("refused without the library"));
        assert!(error.contains("libturbojpeg.so.0"), "{error}");
        assert!(error.contains("smg_mm_turbojpeg_available"), "{error}");
    }
}

fn components(max_inflight_bytes: Option<usize>) -> Result<MultimodalComponents> {
    MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        max_inflight_bytes,
        &MultimodalSettings::default(),
    )
}

#[test]
fn a_budget_that_admits_nothing_stops_startup() {
    assert!(components(None).unwrap().inflight.is_none());
    assert!(components(Some(0)).is_err());
    assert!(components(Some(1)).is_err());

    let sized = components(Some(8192)).unwrap();
    let inflight = sized.inflight.expect("a usable budget is kept");
    assert_eq!(inflight.budget_bytes(), 8192);
}

#[tokio::test]
async fn a_llama4_model_dir_lays_out_the_canvas_its_config_sets() {
    use llm_multimodal::{ModelMetadata, ModelSpecificValue};
    use llm_tokenizer::mock::MockTokenizer;

    let rows = [
        ("{}", (673, 337), [2, 3]),
        (r#"{"max_patches": 4}"#, (673, 337), [2, 2]),
        ("{}", (64, 64), [1, 1]),
        (r#"{"resize_to_max_canvas": true}"#, (64, 64), [4, 4]),
        (r#"{"resize_to_max_canvas": 1}"#, (64, 64), [4, 4]),
    ];
    let mock = MockTokenizer::new();
    let tokenizer = super::super::RegistryTokenizer(&mock);
    let registry = ModelRegistry::default();
    for (index, (preprocessor, (width, height), canvas)) in rows.into_iter().enumerate() {
        let tmp = TempDir::new().unwrap();
        fs::write(
            tmp.path().join("config.json"),
            r#"{"model_type":"llama4","image_token_index":200092}"#,
        )
        .unwrap();
        fs::write(tmp.path().join("preprocessor_config.json"), preprocessor).unwrap();
        let source = tmp.path().to_string_lossy().into_owned();
        let config = MultimodalConfigRegistry::new()
            .get_or_load(&format!("llama4-canvas-{index}"), &source)
            .await
            .unwrap();
        let spec = registry
            .lookup(&ModelMetadata {
                model_id: "test",
                tokenizer: &tokenizer,
                config: &config.config,
            })
            .unwrap();
        let processors = config.vision_processors(spec);
        let processor = processors.image.as_ref().expect("the image processor");
        let image = image::DynamicImage::new_rgb8(width, height);
        let preprocessed = processor.preprocess(&[&image]).expect("preprocess");
        let laid = match preprocessed.model_specific.get("aspect_ratios") {
            Some(ModelSpecificValue::IntTensor { data, .. }) => data.as_slice(),
            _ => &[],
        };
        assert_eq!(laid, canvas, "{preprocessor} at {width}x{height}");
    }
}

#[test]
fn built_vision_processors_are_read_while_another_reader_holds_the_entry() {
    use std::{sync::mpsc, thread, time::Duration};

    use llm_multimodal::ModelMetadata;
    use llm_tokenizer::mock::MockTokenizer;

    let mock = MockTokenizer::new();
    let tokenizer = super::super::RegistryTokenizer(&mock);
    let registry = ModelRegistry::default();
    let model = serde_json::json!({"model_type": "qwen3_omni_moe"});
    let spec = registry
        .lookup(&ModelMetadata {
            model_id: "test",
            tokenizer: &tokenizer,
            config: &model,
        })
        .unwrap();
    let config = MultimodalModelConfig::new(model.clone(), PreProcessorConfig::default(), None);
    let built = config.vision_processors(spec);

    let held = config.vision_processors.get(spec.name()).unwrap();
    let (ended, lookups) = mpsc::channel();
    thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..8 {
                let read = config.vision_processors(spec);
                ended.send(Arc::ptr_eq(&built, &read)).unwrap();
            }
        });
        let seen: Vec<bool> = (0..8)
            .map_while(|_| lookups.recv_timeout(Duration::from_secs(30)).ok())
            .collect();
        drop(held);
        assert_eq!(
            seen, [true; 8],
            "lookups that ended while another reader held the entry"
        );
    });
}

#[tokio::test]
async fn registry_get_or_load_skips_caching_when_evicted_mid_flight() {
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    let home = TempDir::new().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let _env = HubEnv::set(home.path(), &endpoint).await;
    hub_cache(
        home.path(),
        "cell/evicted",
        &[(
            "config.json",
            r#"{"model_type":"phi3_v","image_token_index":32044}"#,
        )],
    );

    let reg = MultimodalConfigRegistry::new();
    let (in_flight_tx, in_flight_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let (done_tx, mut done_rx) = oneshot::channel::<()>();

    let server = async move {
        let mut in_flight_tx = Some(in_flight_tx);
        let mut release_rx = Some(release_rx);
        loop {
            let mut socket = tokio::select! {
                _ = &mut done_rx => break,
                accepted = listener.accept() => accepted.unwrap().0,
            };
            let mut request = [0u8; 4096];
            let _ = socket.read(&mut request).await;
            if let Some(tx) = in_flight_tx.take() {
                let _ = tx.send(());
            }
            if let Some(rx) = release_rx.take() {
                let _ = rx.await;
            }
            let answer =
                b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            let _ = socket.write_all(answer).await;
            let _ = socket.shutdown().await;
        }
    };

    let loader = async {
        let result = reg.get_or_load("tok-evicted", "cell/evicted").await;
        let _ = done_tx.send(());
        result
    };

    let evictor = async {
        in_flight_rx.await.unwrap();
        assert!(reg.remove("tok-evicted").is_none());
        release_tx.send(()).unwrap();
    };

    let ((), loaded, ()) = tokio::join!(server, loader, evictor);
    let loaded = loaded.expect("in-flight caller still receives the loaded config");
    assert_eq!(loaded.config["model_type"].as_str(), Some("phi3_v"));
    assert!(
        reg.get("tok-evicted").is_none(),
        "evicted tokenizer must not leave an orphaned entry in MultimodalConfigRegistry"
    );
    assert!(reg.entries.is_empty());
}

fn write_test_model_dir(model_type: &str) -> TempDir {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("config.json"),
        format!(r#"{{"model_type":"{model_type}"}}"#),
    )
    .unwrap();
    tmp
}

type PausedLoad<'a> = (
    Pin<Box<dyn Future<Output = Result<Arc<MultimodalModelConfig>>> + 'a>>,
    oneshot::Sender<Result<std::path::PathBuf>>,
);

async fn paused_load<'a>(
    reg: &'a MultimodalConfigRegistry,
    tokenizer_id: &'a str,
    source: &'a str,
) -> PausedLoad<'a> {
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let mut load: Pin<Box<dyn Future<Output = Result<Arc<MultimodalModelConfig>>> + 'a>> = Box::pin(
        reg.get_or_load_with(tokenizer_id, source, move || async move {
            let _ = entered_tx.send(());
            release_rx.await.unwrap()
        }),
    );
    tokio::select! {
        _ = &mut load => panic!("load for '{tokenizer_id}' must stay paused"),
        res = entered_rx => res.unwrap(),
    }
    (load, release_tx)
}

#[tokio::test]
async fn registry_get_or_load_concurrent_loads_share_cached_entry_and_evict_cleanly() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, release1) = paused_load(&reg, "tok-live", &source).await;
    let (load2, release2) = paused_load(&reg, "tok-live", &source).await;

    release1.send(Ok(dir.path().to_path_buf())).unwrap();
    let first = load1.await.unwrap();
    assert!(Arc::ptr_eq(&first, &reg.get("tok-live").unwrap()));

    release2.send(Ok(dir.path().to_path_buf())).unwrap();
    let second = load2.await.unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(reg.entries.len(), 1);

    let removed = reg.remove("tok-live").expect("remove drops cached entry");
    assert!(Arc::ptr_eq(&removed, &first));
    assert!(reg.get("tok-live").is_none());
    assert!(reg.entries.is_empty());
}

#[tokio::test]
async fn registry_get_or_load_eviction_skips_caching_for_all_concurrent_loads() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, release1) = paused_load(&reg, "tok-both", &source).await;
    let (load2, release2) = paused_load(&reg, "tok-both", &source).await;

    assert!(reg.remove("tok-both").is_none());
    release1.send(Ok(dir.path().to_path_buf())).unwrap();
    release2.send(Ok(dir.path().to_path_buf())).unwrap();
    assert_eq!(load1.await.unwrap().config["model_type"], "phi3_v");
    assert_eq!(load2.await.unwrap().config["model_type"], "phi3_v");
    assert!(reg.get("tok-both").is_none());
    assert!(reg.entries.is_empty());
}

#[tokio::test]
async fn registry_get_or_load_eviction_after_first_commit_prevents_sibling_reinsert() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, release1) = paused_load(&reg, "tok-half", &source).await;
    let (load2, release2) = paused_load(&reg, "tok-half", &source).await;

    release1.send(Ok(dir.path().to_path_buf())).unwrap();
    let first = load1.await.unwrap();
    assert!(Arc::ptr_eq(&reg.remove("tok-half").unwrap(), &first));
    release2.send(Ok(dir.path().to_path_buf())).unwrap();
    assert_eq!(load2.await.unwrap().config["model_type"], "phi3_v");
    assert!(reg.get("tok-half").is_none());
    assert!(reg.entries.is_empty());
}

#[tokio::test]
async fn registry_get_or_load_stale_epoch_completion_does_not_disturb_new_epoch() {
    let phi_dir = write_test_model_dir("phi3_v");
    let llama_dir = write_test_model_dir("llama");
    let phi_source = phi_dir.path().to_string_lossy().into_owned();
    let llama_source = llama_dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, release1) = paused_load(&reg, "tok-epoch", &phi_source).await;
    assert!(reg.remove("tok-epoch").is_none());
    let (load2, release2) = paused_load(&reg, "tok-epoch", &llama_source).await;

    release1.send(Ok(phi_dir.path().to_path_buf())).unwrap();
    assert_eq!(load1.await.unwrap().config["model_type"], "phi3_v");
    assert!(reg.get("tok-epoch").is_none());

    release2.send(Ok(llama_dir.path().to_path_buf())).unwrap();
    let second = load2.await.unwrap();
    assert_eq!(second.config["model_type"], "llama");
    assert!(Arc::ptr_eq(&reg.get("tok-epoch").unwrap(), &second));
    assert!(reg.remove("tok-epoch").is_some());
    assert!(reg.entries.is_empty());
}

#[tokio::test]
async fn registry_get_or_load_stale_epoch_error_does_not_disturb_new_epoch() {
    let phi_dir = write_test_model_dir("phi3_v");
    let llama_dir = write_test_model_dir("llama");
    let phi_source = phi_dir.path().to_string_lossy().into_owned();
    let llama_source = llama_dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, release1) = paused_load(&reg, "tok-epoch-err", &phi_source).await;
    assert!(reg.remove("tok-epoch-err").is_none());
    let (load2, release2) = paused_load(&reg, "tok-epoch-err", &llama_source).await;

    release1
        .send(Err(anyhow::anyhow!("stale load failed")))
        .unwrap();
    assert!(load1.await.is_err());

    release2.send(Ok(llama_dir.path().to_path_buf())).unwrap();
    let second = load2.await.unwrap();
    assert!(Arc::ptr_eq(&reg.get("tok-epoch-err").unwrap(), &second));
    assert!(reg.remove("tok-epoch-err").is_some());
    assert!(reg.entries.is_empty());
}

#[tokio::test]
async fn registry_get_or_load_late_completion_does_not_overwrite_inserted_config() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, release1) = paused_load(&reg, "tok-insert", &source).await;
    let preloaded = Arc::new(MultimodalModelConfig::new(
        serde_json::json!({"model_type": "llama"}),
        PreProcessorConfig::default(),
        None,
    ));
    reg.insert("tok-insert".to_string(), Arc::clone(&preloaded));

    release1.send(Ok(dir.path().to_path_buf())).unwrap();
    assert_eq!(load1.await.unwrap().config["model_type"], "phi3_v");
    assert!(Arc::ptr_eq(&reg.get("tok-insert").unwrap(), &preloaded));
}

#[tokio::test]
async fn registry_get_or_load_cleans_up_inflight_entry_on_error() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let err = reg
        .get_or_load_with("tok-err", &source, || async {
            Err(anyhow::anyhow!("resolve failed"))
        })
        .await;
    assert!(err.is_err());
    assert!(reg.entries.is_empty());

    let loaded = reg.get_or_load("tok-err", &source).await.unwrap();
    assert!(Arc::ptr_eq(&loaded, &reg.get("tok-err").unwrap()));
    assert!(reg.remove("tok-err").is_some());
    assert!(reg.entries.is_empty());
}

#[tokio::test]
async fn registry_get_or_load_cleans_up_inflight_entry_on_cancellation() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (cancelled, _release) = paused_load(&reg, "tok-cancel", &source).await;
    assert_eq!(reg.entries.len(), 1);
    drop(cancelled);
    assert!(reg.entries.is_empty());
}

#[tokio::test]
async fn registry_get_or_load_partial_cancellation_preserves_sibling_load() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, _release1) = paused_load(&reg, "tok-partial", &source).await;
    let (load2, release2) = paused_load(&reg, "tok-partial", &source).await;

    drop(load1);
    assert_eq!(reg.entries.len(), 1);
    release2.send(Ok(dir.path().to_path_buf())).unwrap();
    let loaded = load2.await.unwrap();
    assert!(Arc::ptr_eq(&loaded, &reg.get("tok-partial").unwrap()));
}

#[tokio::test]
async fn registry_get_or_load_drop_after_sibling_commit_preserves_cached_entry() {
    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let reg = MultimodalConfigRegistry::new();

    let (load1, _release1) = paused_load(&reg, "tok-drop-after-commit", &source).await;
    let (load2, release2) = paused_load(&reg, "tok-drop-after-commit", &source).await;

    release2.send(Ok(dir.path().to_path_buf())).unwrap();
    let cached = load2.await.unwrap();
    assert!(Arc::ptr_eq(
        &cached,
        &reg.get("tok-drop-after-commit").unwrap()
    ));

    drop(load1);
    assert!(Arc::ptr_eq(
        &cached,
        &reg.get("tok-drop-after-commit").unwrap()
    ));
    assert_eq!(reg.entries.len(), 1);
}

#[tokio::test]
async fn registry_with_tokenizer_registry_skips_caching_when_evicted_before_load() {
    use axum::http::StatusCode;
    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};

    use crate::{app_context::testing::live_app_context, endpoints::tokenize::remove_tokenizer};

    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let app_context = live_app_context();

    let tok: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    app_context
        .tokenizer_registry
        .load("tok-pre-evicted", "model-evicted", &source, || {
            let tok = Arc::clone(&tok);
            async move { Ok(tok) }
        })
        .await
        .unwrap();

    let response = remove_tokenizer(&app_context, "tok-pre-evicted").await;
    assert_eq!(response.status(), StatusCode::OK);

    let loaded = app_context
        .multimodal_config_registry
        .get_or_load("tok-pre-evicted", &source)
        .await
        .expect("caller still receives the loaded config");
    assert_eq!(loaded.config["model_type"].as_str(), Some("phi3_v"));
    assert!(app_context
        .multimodal_config_registry
        .get("tok-pre-evicted")
        .is_none());
    assert!(app_context.multimodal_config_registry.entries.is_empty());

    app_context
        .tokenizer_registry
        .load("tok-live", "model-live", &source, || {
            let tok = Arc::clone(&tok);
            async move { Ok(tok) }
        })
        .await
        .unwrap();

    let first = app_context
        .multimodal_config_registry
        .get_or_load("tok-live", &source)
        .await
        .unwrap();
    let second = app_context
        .multimodal_config_registry
        .get_or_load("tok-live", &source)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert!(app_context
        .multimodal_config_registry
        .get("tok-live")
        .is_some());

    let response = remove_tokenizer(&app_context, "tok-live").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(app_context
        .multimodal_config_registry
        .get("tok-live")
        .is_none());
    assert!(app_context.multimodal_config_registry.entries.is_empty());
}

#[tokio::test]
async fn registry_with_tokenizer_registry_skips_caching_when_evicted_mid_flight() {
    use axum::http::StatusCode;
    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};

    use crate::{app_context::testing::live_app_context, endpoints::tokenize::remove_tokenizer};

    let dir = write_test_model_dir("phi3_v");
    let source = dir.path().to_string_lossy().into_owned();
    let app_context = live_app_context();

    let tok: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    app_context
        .tokenizer_registry
        .load("tok-mid-evicted", "model-mid-evicted", &source, || {
            let tok = Arc::clone(&tok);
            async move { Ok(tok) }
        })
        .await
        .unwrap();

    let (load, release) = paused_load(
        &app_context.multimodal_config_registry,
        "tok-mid-evicted",
        &source,
    )
    .await;

    let response = remove_tokenizer(&app_context, "tok-mid-evicted").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(app_context.multimodal_config_registry.entries.is_empty());

    release.send(Ok(dir.path().to_path_buf())).unwrap();
    let loaded = load
        .await
        .expect("in-flight caller still receives the loaded config");
    assert_eq!(loaded.config["model_type"].as_str(), Some("phi3_v"));
    assert!(app_context
        .multimodal_config_registry
        .get("tok-mid-evicted")
        .is_none());
    assert!(app_context.multimodal_config_registry.entries.is_empty());
}

/// A local checkpoint directory that ships `tekken.json` with an `image` block
/// and no `config.json` loads as a Mistral3/Pixtral configuration with
/// `mistral_common` sizing; a text-only `tekken.json` caches a no-spec config
/// that yields a path-free 400 `RequestRefusal` on the router (matching a
/// text-only `config.json`); a malformed `tekken.json` remains an uncached
/// `DeploymentFault`; and an existing `config.json` keeps precedence.
#[tokio::test]
async fn get_or_load_derives_mistral3_config_from_tekken_json_when_config_json_is_absent() {
    use llm_multimodal::{MediaContentPart, ModelMetadata};
    use llm_tokenizer::mock::MockTokenizer;

    let tekken_only = TempDir::new().unwrap();
    fs::write(
        tekken_only.path().join("tekken.json"),
        r#"{
            "config": {"version": "v15"},
            "vocab": [],
            "special_tokens": [
                {"rank": 10, "token_str": "[IMG]", "is_control": true},
                {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
                {"rank": 13, "token_str": "[IMG_END]", "is_control": true}
            ],
            "image": {
                "image_patch_size": 14,
                "max_image_size": 1540,
                "spatial_merge_size": 2
            }
        }"#,
    )
    .unwrap();

    let registry = Arc::new(MultimodalConfigRegistry::new());
    let loaded = registry
        .get_or_load("tok-tekken", tekken_only.path().to_str().unwrap())
        .await
        .expect("tekken.json with image block must load");
    assert_eq!(loaded.config["model_type"], "mistral3");
    assert_eq!(loaded.config["spatial_merge_size"], 2);
    assert_eq!(loaded.config["image_token_index"], 10);
    assert_eq!(
        loaded.preprocessor_config.image_processor_type.as_deref(),
        Some("MistralCommonImageProcessor")
    );

    let mock =
        MockTokenizer::new().with_tokens(&[("[IMG]", 10), ("[IMG_BREAK]", 12), ("[IMG_END]", 13)]);
    let tokenizer = super::super::RegistryTokenizer(&mock);
    let model_registry = ModelRegistry::default();
    let spec = model_registry
        .lookup(&ModelMetadata {
            model_id: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            tokenizer: &tokenizer,
            config: &loaded.config,
        })
        .expect("Mistral3Spec must match tekken-derived config");
    assert_eq!(spec.name(), "mistral3");
    let processors = loaded.vision_processors(spec);
    let image_proc = processors.image().expect("image processor must build");
    // 1541x29 distinguishes mistral_common `round()` (55x2 = 110 tokens) from HF `floor()` (55x1 = 55).
    assert_eq!(image_proc.calculate_num_tokens(1541, 29).unwrap(), 110);

    // Text-only tekken.json (no `image` block) caches a no-spec config and
    // refuses image requests on the router with a path-free 400 RequestRefusal.
    let text_only = TempDir::new().unwrap();
    let text_only_tekken = text_only.path().join("tekken.json");
    fs::write(
        &text_only_tekken,
        r#"{"config": {"version": "v15"}, "vocab": []}"#,
    )
    .unwrap();
    let loaded_text = registry
        .get_or_load("tok-text-only", text_only.path().to_str().unwrap())
        .await
        .expect("text-only tekken.json must load and cache a no-spec config");
    assert!(
        model_registry
            .lookup(&ModelMetadata {
                model_id: "mistralai/Mistral-Text-Only",
                tokenizer: &tokenizer,
                config: &loaded_text.config,
            })
            .is_none(),
        "text-only tekken.json must match no multimodal spec"
    );
    // Removing the file proves the second call is served from the cache.
    fs::remove_file(&text_only_tekken).unwrap();
    let cached_text = registry
        .get_or_load("tok-text-only", text_only.path().to_str().unwrap())
        .await
        .expect("cached text-only tekken entry avoids re-resolution");
    assert!(Arc::ptr_eq(&loaded_text, &cached_text));

    let mut router_components = MultimodalComponents::new(
        Arc::clone(&registry),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .unwrap();
    router_components.processing = MmProcessingMode::Router;
    let plan = super::super::MediaPlan::new([MediaContentPart::ImageUrl {
        url: Arc::new("https://example.com/a.png".to_string()),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }]);
    let refusal = super::super::prepare_placeholder_tokens(
        &plan,
        "mistralai/Mistral-Text-Only",
        &mock,
        &router_components,
        "tok-text-only",
        text_only.path().to_str().unwrap(),
        &HashMap::new(),
        |_| true,
    )
    .await
    .expect_err("router mode refuses images for text-only tekken model");
    assert!(
        super::super::RequestRefusal::is(&refusal),
        "text-only tekken model must be RequestRefusal (400): {refusal:#}"
    );
    assert!(
        !DeploymentFault::is(&refusal),
        "text-only tekken model must not be DeploymentFault (500): {refusal:#}"
    );
    let refusal_text = refusal.to_string();
    assert!(
        !refusal_text.contains(text_only.path().to_str().unwrap())
            && !refusal_text.contains("tekken.json"),
        "refusal message must stay path-free: {refusal_text}"
    );

    // Malformed tekken.json (invalid JSON or zero image field) remains an
    // uncached DeploymentFault (500).
    for (id, body) in [
        ("tok-bad-json", "{ not json"),
        (
            "tok-zero-patch",
            r#"{"image": {"image_patch_size": 0, "max_image_size": 1540}}"#,
        ),
    ] {
        let malformed = TempDir::new().unwrap();
        fs::write(malformed.path().join("tekken.json"), body).unwrap();
        let err = registry
            .get_or_load(id, malformed.path().to_str().unwrap())
            .await
            .expect_err("malformed tekken.json must fail");
        assert!(
            DeploymentFault::is(&err),
            "{id}: malformed tekken.json must be DeploymentFault: {err:#}"
        );
        assert!(
            registry.get(id).is_none(),
            "{id}: DeploymentFault must not be cached"
        );
    }

    // When both config.json and tekken.json exist, config.json takes precedence.
    let both = TempDir::new().unwrap();
    fs::write(
        both.path().join("config.json"),
        r#"{"model_type": "mistral3", "spatial_merge_size": 2, "vision_config": {"patch_size": 14, "image_size": 1540}}"#,
    )
    .unwrap();
    fs::write(
        both.path().join("tekken.json"),
        r#"{"image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2}}"#,
    )
    .unwrap();
    let loaded_both = registry
        .get_or_load("tok-both", both.path().to_str().unwrap())
        .await
        .expect("config.json must load");
    assert!(
        loaded_both
            .preprocessor_config
            .image_processor_type
            .is_none(),
        "config.json path must not switch to MistralCommonImageProcessor"
    );
}
