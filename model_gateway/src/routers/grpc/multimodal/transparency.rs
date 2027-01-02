use llm_multimodal::{TransparencyPolicy, VisionPreProcessor};
use smg_worker::identity::basic::RuntimeType;

use crate::routers::grpc::common::runtime_caps::GrpcRuntimeCaps;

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
    GrpcRuntimeCaps::of(runtime).transparency_policy()
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/transparency/tests.rs"]
mod tests;
