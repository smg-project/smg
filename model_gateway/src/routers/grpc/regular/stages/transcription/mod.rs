mod preparation;
mod request_building;
mod response_processing;

use axum::{
    http::header,
    response::{IntoResponse, Response},
};
use llm_multimodal::registry::transcription::{TranscriptionFamily, FAMILIES};
use openai_protocol::transcription::AudioFile;
pub(crate) use preparation::TranscriptionPreparationStage;
pub(crate) use request_building::TranscriptionRequestBuildingStage;
pub(crate) use response_processing::TranscriptionResponseProcessingStage;
use serde_json::json;

use crate::routers::{
    common::{json_response, snapshot::WorkerRegistry},
    error,
    grpc::spec::TranscriptionResponseFormat,
};

/// Family detection through worker labels consults only these, so a family name in a free-text
/// label cannot flip a deployment into a transcription family.
const MODEL_IDENTITY_LABEL_KEYS: &[&str] = &[
    "model",
    "model_path",
    "model_type",
    "hf_model_type",
    "tokenizer",
    "tokenizer_path",
];

pub(crate) fn resolve_family(
    worker_registry: &WorkerRegistry,
    model_id: &str,
) -> Option<&'static dyn TranscriptionFamily> {
    let mut canonical = None;
    let mut workers = None;
    FAMILIES.iter().copied().find(|family| {
        if family.is_identifier(model_id) {
            return true;
        }
        let requested = canonical
            .get_or_insert_with(|| worker_registry.resolve_model_alias(model_id))
            .as_deref()
            .unwrap_or(model_id);
        if requested != model_id && family.is_identifier(requested) {
            return true;
        }
        let workers = workers.get_or_insert_with(|| worker_registry.get_by_model(requested));
        workers.iter().any(|worker| {
            let metadata = worker.metadata();
            // Worker labels speak for the worker's first model only.
            metadata.model_id() == requested
                && metadata.spec.labels.iter().any(|(key, value)| {
                    MODEL_IDENTITY_LABEL_KEYS.contains(&key.as_str()) && family.is_identifier(value)
                })
        })
    })
}

pub(crate) fn supported_families() -> String {
    FAMILIES
        .iter()
        .map(|family| family.name())
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn parse_response_format(
    format: Option<&str>,
) -> Result<TranscriptionResponseFormat, Box<Response>> {
    match format.unwrap_or("json").to_ascii_lowercase().as_str() {
        "json" => Ok(TranscriptionResponseFormat::Json),
        "text" => Ok(TranscriptionResponseFormat::Text),
        unsupported => Err(Box::new(error::bad_request(
            "unsupported_transcription_response_format",
            format!("response format '{unsupported}' requires timestamps, which are not supported"),
        ))),
    }
}

pub(crate) fn render(format: TranscriptionResponseFormat, text: String) -> Response {
    match format {
        TranscriptionResponseFormat::Json => json_response(&json!({ "text": text })),
        TranscriptionResponseFormat::Text => {
            ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response()
        }
    }
}

pub(crate) fn audio_format(audio: &AudioFile) -> String {
    let content_type = audio.content_type.as_deref().unwrap_or_default();
    if content_type.eq_ignore_ascii_case("audio/mpeg")
        || content_type.eq_ignore_ascii_case("audio/mp3")
    {
        return "mp3".to_string();
    }
    if content_type.eq_ignore_ascii_case("audio/wav")
        || content_type.eq_ignore_ascii_case("audio/wave")
        || content_type.eq_ignore_ascii_case("audio/x-wav")
    {
        return "wav".to_string();
    }
    audio
        .file_name
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase())
        .filter(|extension| !extension.is_empty())
        .unwrap_or_else(|| "wav".to_string())
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/transcription/tests.rs"]
mod tests;
