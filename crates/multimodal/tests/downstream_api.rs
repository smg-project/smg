//! Public operations used by vLLM's Rust frontend must remain callable outside
//! this crate, even when SMG itself has no caller for them.

use llm_multimodal::{
    hasher::hash_video_with_config,
    vision::transforms::{resize_bicubic_torch_aa, round_half_to_even, stack_batch},
    EncoderInput, FrameSampling, ModelMetadata, ModelSpecificValue, PreProcessorConfig,
    PromptReplacement, VideoClip, VideoFetchConfig,
};

#[test]
fn vllm_frontend_operations_are_public() {
    let _ = resize_bicubic_torch_aa;
    let _ = round_half_to_even;
    let _ = stack_batch;
    let _ = (PreProcessorConfig::CLIP_MEAN, PreProcessorConfig::CLIP_STD);
    let _ = PreProcessorConfig::get_patch_size;
    let _ = PreProcessorConfig::get_image_mean;
    let _ = PreProcessorConfig::get_image_std;
    let _ = PreProcessorConfig::get_rescale_factor;
    let _ = ModelMetadata::token_id;
    let _ = ModelMetadata::config_u32;
    let _ = ModelMetadata::encode_plain;
    let _ = ModelMetadata::config_model_type;
    let _ = EncoderInput::into_f32;
    let _ = EncoderInput::len;
    let _ = ModelSpecificValue::uint_1d;
    let _ = PromptReplacement::repeated;
    let _ = PromptReplacement::with_structural_prefix;
    let _ = VideoClip::new_rgb_with_sample_fps;
}

#[test]
fn caller_uuid_distinguishes_loader_rate_from_default_sample_rate() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::UpTo { max_frames: 8 },
        ..VideoFetchConfig::default()
    };
    assert_ne!(
        hash_video_with_config(b"caller-video-uuid", &cfg),
        hash_video_with_config(
            b"caller-video-uuid",
            &VideoFetchConfig {
                loader_fps: Some(cfg.sample_fps),
                ..cfg
            },
        ),
    );
}
