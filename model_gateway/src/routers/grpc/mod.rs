//! gRPC router implementations

use axum::response::Response;
use openai_protocol::chat::ChatCompletionRequest;

use crate::routers::error;

pub mod backend_client; // Polymorphism over gRPC vs ZMQ transports
pub mod client; // Used by core/
pub(crate) mod common;
pub(crate) mod context;
pub(crate) mod mode;
pub(crate) mod multimodal;
pub(crate) mod pipeline;
pub(crate) mod proto_wrapper;
/// The dispatch tickets' benchmark seam: what `benches/dispatch_tickets.rs` drives,
/// compiled for the crate's test targets only.
#[cfg(any(test, feature = "test-util"))]
pub use proto_wrapper::dispatch_ticket_life;
pub(crate) mod regular;
pub(crate) mod router; // Used by routers/factory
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
pub mod utils; // Used by routers/http and bindings/golang
/// The stream state machines' benchmark seams: what `benches/stream_state_machines.rs`,
/// `benches/forced_call_stream.rs` and `benches/symphony_messages_stream.rs` drive, compiled
/// for the crate's test targets only.
#[cfg(any(test, feature = "test-util"))]
pub use regular::streaming::bench::{EngineScript, ForcedChat, StreamBench};
pub(crate) mod wire;
#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/worker_identity_tests/mod.rs"]
mod worker_identity_tests;
/// The worker selection stage's benchmark seam: what
/// `benches/policy_selection.rs` drives for the stage's own placements,
/// compiled for the crate's test targets only.
#[cfg(any(test, feature = "test-util"))]
pub use common::stages::SelectionBench;
pub mod zmq_client; // ZMQ backend adapter behind the vLLM client surface

// Re-export for convenience
pub use multimodal::worker as worker_media;
pub use proto_wrapper::{MultimodalData, TensorBytes};

/// Whether a model card describes a model of the Harmony response format: an architecture
/// `GptOssForCausalLM`, the Hugging Face model type `gpt_oss`, or an id that contains
/// `gpt-oss` (any case), which are the facts the Symphony registry marks that table by. `pub`
/// so that the Python binding reads a checkpoint's `config.json` by the rule serving reads a
/// worker's cards by.
pub fn is_harmony_card(architectures: &[String], hf_model_type: Option<&str>, id: &str) -> bool {
    symphony::formats::table_for_card(architectures, hf_model_type, id)
        == Some(symphony::formats::Table::GptOss)
}

fn validate_text_only_output(request: &ChatCompletionRequest) -> Result<(), Box<Response>> {
    match text_only_output_refusal(request) {
        Some((code, message)) => Err(Box::new(error::bad_request(code, message))),
        None => Ok(()),
    }
}

/// The refusal (error code and message) of a chat request that asks for
/// output other than text, which the gRPC backend does not produce. `pub` so
/// that the Python binding's chat rendering refuses what serving refuses.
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

/// Processed chat messages ready for gRPC generation.
///
/// The multimodal intermediate lives on `ProcessingState`, not here.
#[derive(Debug)]
pub struct ProcessedMessages {
    pub text: String,
    /// Rendered prompt tokens the provider does not bill.
    pub unbilled_prompt_tokens: u32,
    /// The prompt continues the trailing assistant message instead of
    /// following a generation prompt (see
    /// `ChatTemplateOutput::continued_final_message`): what the reasoning
    /// decisions follow, since a template that cannot continue the message
    /// appends its text after the generation prompt.
    pub continued_final_message: bool,
    /// The prompt is rendered for generation, with the renderer's generation
    /// header after the last turn (`ChatTemplateOutput::generation_prompt`):
    /// false when the request asked for none and the renderer honoured it,
    /// and when the final message was continued. What the reasoning
    /// decisions follow, since a renderer with an encoder of its own writes
    /// the header whatever the request asked, as the engines' own encoders do.
    pub generation_prompt: bool,
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/tests.rs"]
mod tests;
