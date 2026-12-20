use llm_multimodal::{TransparencyPolicy, VisionPreProcessor};
use smg_worker::identity::basic::RuntimeType;

pub(crate) fn frame_transparency(
    processor: Option<&dyn VisionPreProcessor>,
    engine: TransparencyPolicy,
) -> TransparencyPolicy {
    if processor.is_some_and(|processor| processor.keeps_alpha()) {
        TransparencyPolicy::KeepAlpha
    } else {
        engine
    }
}

pub(crate) fn runtime_transparency_policy(runtime: RuntimeType) -> TransparencyPolicy {
    match runtime {
        // vLLM's loader opens images in RGB mode and composites transparency over opaque white
        // before the processor sees it (`ImageMediaIO(image_mode="RGB")`, `rgba_to_rgb`).
        RuntimeType::Vllm => TransparencyPolicy::CompositeOverWhite,
        // SGLang loads with `discard_alpha_channel=True` (Pillow `convert("RGB")`), dropping alpha;
        // its GLM-4V edge-background path is not reproduced.
        RuntimeType::Sglang => TransparencyPolicy::DropAlpha,
        RuntimeType::TokenSpeed => TransparencyPolicy::KeepAlpha,
        _ => TransparencyPolicy::KeepAlpha,
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/transparency/tests.rs"]
mod tests;
