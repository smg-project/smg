//! The transparency policy of a request's image frames: what the destination
//! engine's own image loader does with an alpha channel before its processor
//! runs, resolved from the runtime of the workers the request can reach.

use llm_multimodal::{TransparencyPolicy, VisionPreProcessor};
use smg_worker::identity::basic::RuntimeType;

/// The policy the frames of a request decode under: `engine` (the destination
/// fleet's rule), unless the model's image processor takes the image as
/// decoded and handles alpha itself ([`VisionPreProcessor::keeps_alpha`]).
/// The processor is the one the preprocessing stage runs for the same request.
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

/// What one engine's own image loader does with an alpha channel.
pub(crate) fn runtime_transparency_policy(runtime: RuntimeType) -> TransparencyPolicy {
    match runtime {
        // Its media loader opens images in RGB mode and composites an image
        // with transparency over opaque white with a paste through the alpha
        // mask before the processor sees it (`ImageMediaIO(image_mode="RGB")`
        // and `convert_image_mode` / `rgba_to_rgb` in its multimodal image
        // module). A processor it hands the image as stored opts out through
        // `VisionPreProcessor::keeps_alpha`.
        RuntimeType::Vllm => TransparencyPolicy::CompositeOverWhite,
        // Its processors load images through `_load_single_item` with
        // `discard_alpha_channel=True`, which calls Pillow's `convert("RGB")`:
        // the alpha channel is dropped and every pixel keeps its stored
        // colour. (Its GLM-4V processor picks a background from the image's
        // edges instead; that path is not reproduced here.)
        RuntimeType::Sglang => TransparencyPolicy::DropAlpha,
        // No image loader of its own in this repository: its servicer takes
        // the gateway's tensors, so the frame stays as decoded, unchanged.
        RuntimeType::TokenSpeed => TransparencyPolicy::KeepAlpha,
        // Not measured: the frame stays as decoded, unchanged.
        _ => TransparencyPolicy::KeepAlpha,
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/transparency/tests.rs"]
mod tests;
