use axum::response::Response;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::chat::ChatCompletionRequest;

use crate::routers::error;

pub mod backend_client; // Polymorphism over gRPC vs ZMQ transports
pub mod client;
pub(crate) mod common;
pub(crate) mod context;
pub(crate) mod mode;
pub(crate) mod multimodal;
pub(crate) mod pipeline;
pub(crate) mod proto_wrapper;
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
#[cfg(any(test, feature = "test-util"))]
pub use regular::streaming::bench::{EngineScript, ForcedChat, StoppedChat, StreamBench};
pub(crate) mod wire;
#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/worker_identity_tests/mod.rs"]
mod worker_identity_tests;
#[cfg(any(test, feature = "test-util"))]
pub use common::stages::SelectionBench;
pub mod zmq_client; // ZMQ backend adapter behind the vLLM client surface
mod zmq_loads;

pub use multimodal::worker as worker_media;
pub use proto_wrapper::{MultimodalData, TensorBytes};

/// Python and serving use Symphony's Harmony rule for checkpoint `config.json` and worker cards.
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
    pub unbilled_prompt_tokens: u32,
    /// True if the prompt continues the final assistant message. A template that cannot
    /// continue it appends its text after the generation prompt instead.
    pub continued_final_message: bool,
    /// False for a continued message or when the renderer honored a request to omit the header.
    pub generation_prompt: bool,
}

impl ProcessedMessages {
    /// Stops the model from running on into another assistant turn. A prompt that opened no turn
    /// leaves the same token to begin the answer.
    pub(crate) fn next_turn_stop(
        &self,
        tokenizer: &dyn Tokenizer,
        ignore_eos: bool,
    ) -> Option<u32> {
        let turn_is_open = self.generation_prompt || self.continued_final_message;
        (turn_is_open && !ignore_eos)
            .then(|| tokenizer.next_turn_token_id())
            .flatten()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/tests.rs"]
mod tests;
