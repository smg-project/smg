//! gRPC router implementations

use axum::response::Response;
use llm_tokenizer::traits::CheckpointFamily;
use openai_protocol::{chat::ChatCompletionRequest, profile::ProviderProfile};

use crate::routers::error;

pub mod backend_client; // Polymorphism over gRPC vs ZMQ transports
pub mod client;
pub(crate) mod common;
pub(crate) mod context;
pub(crate) mod mode;
pub(crate) mod multimodal;
pub(crate) mod pipeline;
pub(crate) mod proto_wrapper;
/// Benchmark entry point for `dispatch_tickets`.
#[cfg(any(test, feature = "test-util"))]
pub use proto_wrapper::dispatch_ticket_life;
pub(crate) mod regular;
pub(crate) mod router;
pub(crate) mod sequential_pd;
pub(crate) mod spec;
#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/test_engine.rs"]
pub(crate) mod test_engine;
#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/testing.rs"]
pub(crate) mod testing;
#[cfg(any(test, feature = "test-util"))]
pub mod tokenizer_cache;
pub mod utils;
/// Benchmark entry points for `stream_state_machines`, `forced_call_stream` and
/// `symphony_messages_stream`.
#[cfg(any(test, feature = "test-util"))]
pub use regular::streaming::bench::{EngineScript, ForcedChat, StreamBench};
pub(crate) mod wire;
#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/worker_identity_tests/mod.rs"]
mod worker_identity_tests;
/// `policy_selection` benchmarks the stage's own placements here.
#[cfg(any(test, feature = "test-util"))]
pub use common::stages::SelectionBench;
pub mod zmq_client; // ZMQ backend adapter behind the vLLM client surface

pub use multimodal::worker as worker_media;
pub use proto_wrapper::{MultimodalData, TensorBytes};

/// Python and serving use Symphony's Harmony rule for checkpoint `config.json` and worker cards.
/// It matches architecture `GptOssForCausalLM`, Hugging Face model type `gpt_oss`, or
/// `gpt-oss` anywhere in the ID (ASCII case insensitive).
pub fn is_harmony_card(architectures: &[String], hf_model_type: Option<&str>, id: &str) -> bool {
    symphony::formats::table_for_card(architectures, hf_model_type, id)
        == Some(symphony::formats::Table::GptOss)
}

/// Python and serving give a model id the provider contract of the checkpoint served under it,
/// unless the id selects a vendor's profile itself: DeepSeek's for a DeepSeek V4 or V4.1
/// checkpoint, by the family its
/// `config.json` declares (`Tokenizer::checkpoint_family`), not by the renderer in use. Any other
/// checkpoint carries none, DeepSeek V3.2 and older among them (the contract was calibrated on
/// V4 and V4.1), and so does no checkpoint. The caller records it for the id
/// ([`ProviderProfile::register_checkpoint_contract`]).
pub fn checkpoint_contract(family: Option<CheckpointFamily>) -> ProviderProfile {
    if matches!(
        family,
        Some(CheckpointFamily::DeepseekV4 | CheckpointFamily::DeepseekV41)
    ) {
        ProviderProfile::DeepSeek
    } else {
        ProviderProfile::Generic
    }
}

fn validate_text_only_output(request: &ChatCompletionRequest) -> Result<(), Box<Response>> {
    match text_only_output_refusal(request) {
        Some((code, message)) => Err(Box::new(error::bad_request(code, message))),
        None => Ok(()),
    }
}

/// Return the code and message for non-text output, which the gRPC backend cannot produce.
/// Python chat rendering uses this check to reject the same requests as serving.
pub fn text_only_output_refusal(request: &ChatCompletionRequest) -> Option<(&'static str, String)> {
    if request.return_audio == Some(true) {
        return Some((
            "audio_output_not_supported",
            "'return_audio' must be false because the gRPC backend only supports text output"
                .to_string(),
        ));
    }

    let modality = request.modalities.as_ref().and_then(|modalities| {
        modalities
            .iter()
            .find(|modality| modality.as_str() != "text")
    })?;
    Some((
        "unsupported_output_modality",
        format!(
            "unsupported output modality '{modality}'; the gRPC backend only supports text output"
        ),
    ))
}

/// Reasoning decisions follow the rendered `ChatTemplateOutput` flags. A renderer with its
/// own encoder writes the generation header even when the request asks to omit it.
/// The multimodal intermediate lives on `ProcessingState`.
#[derive(Debug)]
pub struct ProcessedMessages {
    pub text: String,
    /// Rendered prompt tokens the provider does not bill.
    pub unbilled_prompt_tokens: u32,
    /// True if the prompt continues the final assistant message. A template that cannot
    /// continue it appends its text after the generation prompt instead.
    pub continued_final_message: bool,
    /// The renderer added a generation header after the last turn. False for a continued
    /// message or when the renderer honored a request to omit the header.
    pub generation_prompt: bool,
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/tests.rs"]
mod tests;
