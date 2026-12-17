//! A video for the GLM 5 family costs what it costs on the serving engine's own server: the
//! frames its own video loader picks (`trunc(duration x 2)` of them, at most 2,048, from a walk
//! at twice the rate re-spread evenly over the clip; a longer clip is not cut to the generic
//! loader's 32), its serving cap on the clip's vision tokens (30,000), and the stamp of each
//! temporal group taken from the sampled frames.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use llm_multimodal::{
    media::sampled_frame_indices, vision::Glm53FlashProcessor, FrameSampling, MediaItemInfo,
    Modality, ModelMetadata, ModelProcessorSpec, ModelRegistry, ModelSpecificValue,
    PreProcessorConfig, RgbFrameRef, TokenId, Tokenizer, VideoClipOptions, VideoFetchConfig,
    VideoSamplingInfo, VisionPreProcessor,
};

const IMAGE_ID: u32 = 154854;
const BEGIN_ID: u32 = 154830;
const END_ID: u32 = 154831;

/// Knows the family's media markers; encodes any other text byte by byte.
struct MarkerTokenizer;

impl Tokenizer for MarkerTokenizer {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        match token {
            "<|image|>" => Some(IMAGE_ID),
            "<|begin_of_image|>" => Some(BEGIN_ID),
            "<|end_of_image|>" => Some(END_ID),
            _ => None,
        }
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        match id {
            IMAGE_ID => Some("<|image|>".to_string()),
            BEGIN_ID => Some("<|begin_of_image|>".to_string()),
            END_ID => Some("<|end_of_image|>".to_string()),
            _ => None,
        }
    }

    fn encode_text(&self, text: &str) -> Option<Vec<u32>> {
        Some(text.bytes().map(|byte| 1000 + u32::from(byte)).collect())
    }
}

/// The video processor config the family's checkpoint ships.
fn video_config() -> PreProcessorConfig {
    PreProcessorConfig::from_json(
        r#"{"do_rescale":true,"video_processor_type":"Glm5NextVideoProcessor","patch_expand_factor":1,
        "merge_size":2,"image_mean":[0.48145466,0.4578275,0.40821073],
        "image_std":[0.26862954,0.26130258,0.27577711],"temporal_patch_size":2,"patch_size":14,
        "min_image_tokens":16,"max_image_tokens":240000,"fps":2}"#,
    )
    .expect("video processor config")
}

fn grid(output: &llm_multimodal::PreprocessedEncoderInputs) -> Vec<i64> {
    match output
        .model_specific
        .get("video_grid_thw")
        .expect("video grid")
    {
        ModelSpecificValue::IntTensor { data, .. } => data.clone(),
        other => panic!("unexpected grid value: {other:?}"),
    }
}

/// The family's sampling under its checkpoint's video processor config.
fn family_sampling(spec: &dyn ModelProcessorSpec, config: &PreProcessorConfig) -> VideoFetchConfig {
    let sampling = spec.video_frame_sampling_with(config);
    assert_eq!(
        sampling,
        FrameSampling::RateWalk {
            max_frames: 2048,
            temporal_patch_size: 2,
        }
    );
    let sample_fps = spec
        .default_video_sample_fps_with(config)
        .expect("the family's sampling rate");
    assert_eq!(sample_fps, 2.0);
    VideoFetchConfig {
        sample_fps,
        sampling,
        ..VideoFetchConfig::default()
    }
}

/// The prompt a clip becomes: one temporal group per entry of `stamps`,
/// `tokens` image tokens each, followed by its stamp.
fn stamped_prompt(tokenizer: &MarkerTokenizer, stamps: &[&str], tokens: usize) -> Vec<TokenId> {
    stamps
        .iter()
        .flat_map(|second| {
            [BEGIN_ID]
                .into_iter()
                .chain(std::iter::repeat_n(IMAGE_ID, tokens))
                .chain([END_ID])
                .chain(
                    tokenizer
                        .encode_text(&format!("{second} seconds"))
                        .expect("stamp"),
                )
                .map(|id| id as TokenId)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The metadata the family's prompt replacements read.
fn family<'a>(
    tokenizer: &'a MarkerTokenizer,
    model_config: &'a serde_json::Value,
) -> ModelMetadata<'a> {
    ModelMetadata {
        model_id: "zai-org/GLM-5.3-Flash",
        tokenizer,
        config: model_config,
    }
}

/// `picks` frames of `width` x `height` grey pixels through the family's processor, then its
/// prompt replacement for a clip at `fps` whose decoder reported those picks. Returns the grid,
/// the image token counts and the stamped prompt, to compare with the engine's own numbers.
fn clip_through_the_family(
    picks: &[usize],
    fps: f64,
    (width, height): (u32, u32),
) -> (Vec<i64>, Vec<usize>, Vec<TokenId>) {
    let tokenizer = MarkerTokenizer;
    let model_config = serde_json::json!({"model_type": "glm53_flash", "image_token_id": IMAGE_ID});
    let metadata = family(&tokenizer, &model_config);
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the family's spec");
    let config = video_config();
    let pixels = vec![128u8; (width * height * 3) as usize];
    let frames: Vec<RgbFrameRef<'_>> = picks
        .iter()
        .map(|_| RgbFrameRef {
            width,
            height,
            data: &pixels,
        })
        .collect();
    let output = Glm53FlashProcessor::from_config_for(&config, Modality::Video)
        .expect("video processor")
        .preprocess_video_rgb(&frames, &VideoClipOptions::sampled_at(2.0))
        .expect("preprocessed clip");
    let media = [MediaItemInfo {
        video_sampling: Some(VideoSamplingInfo {
            source_fps: fps,
            frame_indices: picks.to_vec(),
        }),
    }];
    let replacement = spec
        .prompt_replacements_with_media(&metadata, &output, Modality::Video, &media, &config)
        .expect("video replacement")
        .pop()
        .expect("one clip");
    (
        grid(&output),
        output.feature_token_counts.clone(),
        replacement.tokens,
    )
}

fn picks_for(total_frames: usize, fps: f64) -> Vec<usize> {
    let tokenizer = MarkerTokenizer;
    let model_config = serde_json::json!({"model_type": "glm53_flash", "image_token_id": IMAGE_ID});
    let metadata = family(&tokenizer, &model_config);
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the family's spec");
    sampled_frame_indices(total_frames, fps, family_sampling(spec, &video_config()))
}

/// 278 frames at 30 fps take the engine's own 18 frames: nine groups, 20,313 image tokens (the
/// generic 32-frame rule cost 29,920), each stamped with its first frame's whole second.
#[test]
fn a_clip_costs_what_it_costs_on_the_engines_own_server() {
    let picks = picks_for(278, 30.0);
    assert_eq!(
        picks,
        vec![0, 16, 32, 48, 65, 81, 97, 114, 130, 146, 162, 179, 195, 211, 228, 244, 260, 277]
    );
    let (grid, tokens, prompt) = clip_through_the_family(&picks, 30.0, (1708, 1030));
    assert_eq!(grid, vec![9, 74, 122]);
    assert_eq!(tokens, vec![9 * 37 * 61]);
    let stamps = [
        "0.0", "1.0", "2.0", "3.0", "4.0", "5.0", "6.0", "7.0", "8.0",
    ];
    assert_eq!(prompt, stamped_prompt(&MarkerTokenizer, &stamps, 37 * 61));
}

/// 32 frames at 8 fps take the engine's own eight frames, not the generic rule's every fourth
/// (same count and cost, five different frames); four groups, 9,028 image tokens.
#[test]
fn a_short_clip_takes_the_engines_own_frames() {
    let picks = picks_for(32, 8.0);
    assert_eq!(picks, vec![0, 4, 8, 13, 17, 22, 26, 31]);
    let (grid, tokens, prompt) = clip_through_the_family(&picks, 8.0, (1708, 1030));
    assert_eq!(grid, vec![4, 74, 122]);
    assert_eq!(tokens, vec![4 * 37 * 61]);
    assert_eq!(
        prompt,
        stamped_prompt(&MarkerTokenizer, &["0.0", "1.0", "2.0", "3.0"], 37 * 61)
    );
}

/// The engine's two measured clips (50 frames at 10 fps; 36 at 12 fps) keep its frame count: 1,495
/// and 3,588 image tokens (engine prompts 1,546 and 3,627; the generic rule's 4,901 and 19,253).
#[test]
fn clips_longer_than_the_generic_loader_budget_keep_the_engines_count() {
    let picks = picks_for(50, 10.0);
    assert_eq!(picks, vec![0, 5, 10, 16, 21, 27, 32, 38, 43, 49]);
    let (grid, tokens, prompt) = clip_through_the_family(&picks, 10.0, (640, 360));
    assert_eq!(grid, vec![5, 26, 46]);
    assert_eq!(tokens, vec![5 * 13 * 23]);
    assert_eq!(
        prompt,
        stamped_prompt(
            &MarkerTokenizer,
            &["0.0", "1.0", "2.0", "3.0", "4.0"],
            13 * 23
        )
    );

    let picks = picks_for(36, 12.0);
    assert_eq!(picks, vec![0, 7, 14, 21, 28, 35]);
    let (grid, tokens, prompt) = clip_through_the_family(&picks, 12.0, (1280, 720));
    assert_eq!(grid, vec![3, 52, 92]);
    assert_eq!(tokens, vec![3 * 26 * 46]);
    assert_eq!(
        prompt,
        stamped_prompt(&MarkerTokenizer, &["0.0", "1.0", "2.0"], 26 * 46)
    );
}

/// The samplers compute a non-dyadic rate (0.3) in double precision: the generic rule picks
/// `[0, 11]` of 20 frames at 3 fps as the reference's `sample_frames` does, not binary32's
/// `[0, 10]`; at that rate the family's rule picks `[0, 19]`. The config's rate never reaches
/// the family's loader, which samples at its own 2 fps.
#[test]
fn the_samplers_compute_a_non_dyadic_rate_in_double_precision() {
    let tokenizer = MarkerTokenizer;
    let model_config = serde_json::json!({"model_type": "glm53_flash", "image_token_id": IMAGE_ID});
    let metadata = ModelMetadata {
        model_id: "zai-org/GLM-5.3-Flash",
        tokenizer: &tokenizer,
        config: &model_config,
    };
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the family's spec");
    let config = PreProcessorConfig::from_json(r#"{"fps":0.3}"#).expect("video processor config");
    assert_eq!(spec.default_video_sample_fps_with(&config), Some(2.0));
    let rate = 0.3;
    let generic = VideoFetchConfig {
        sample_fps: rate,
        sampling: FrameSampling::UpToThenRate {
            max_frames: 32,
            rate_max_frames: 2048,
        },
        ..VideoFetchConfig::default()
    };
    assert_eq!(sampled_frame_indices(20, 3.0, generic), [0, 11]);
    let family = VideoFetchConfig {
        sample_fps: rate,
        sampling: spec.video_frame_sampling_with(&config),
        ..VideoFetchConfig::default()
    };
    assert_eq!(sampled_frame_indices(20, 3.0, family), [0, 19]);
}
