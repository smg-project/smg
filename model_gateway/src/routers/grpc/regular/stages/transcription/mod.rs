mod preparation;
mod request_building;
mod response_processing;

use std::sync::Arc;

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
use smg_worker::identity::basic::Worker;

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

fn family_for_value(value: &str, limit: usize) -> Option<usize> {
    FAMILIES[..limit]
        .iter()
        .position(|family| family.is_identifier(value))
}

/// Minimum matching [`FAMILIES`] index across `workers`' primary model IDs and identity labels;
/// computed once at snapshot publication so request reads do not walk workers.
pub(crate) fn family_for_members(workers: &[Arc<dyn Worker>]) -> Option<u8> {
    let mut best = FAMILIES.len();
    for worker in workers {
        let metadata = worker.metadata();
        if let Some(i) = family_for_value(metadata.model_id(), best) {
            best = i;
            if best == 0 {
                return Some(0);
            }
        }
        if !metadata.spec.labels.is_empty() {
            for &key in MODEL_IDENTITY_LABEL_KEYS {
                if let Some(value) = metadata.spec.labels.get(key) {
                    if let Some(i) = family_for_value(value, best) {
                        best = i;
                        if best == 0 {
                            return Some(0);
                        }
                    }
                }
            }
        }
    }
    (best < FAMILIES.len())
        .then(|| u8::try_from(best).ok())
        .flatten()
}

pub(crate) fn resolve_family(
    worker_registry: &WorkerRegistry,
    model_id: &str,
) -> Option<&'static dyn TranscriptionFamily> {
    let by_id = family_for_value(model_id, FAMILIES.len());
    if by_id == Some(0) {
        return Some(FAMILIES[0]);
    }
    let by_workers = worker_registry
        .model_generation(model_id)
        .and_then(|snapshot| snapshot.transcription_family())
        .map(usize::from);
    let index = match (by_id, by_workers) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    index.map(|i| FAMILIES[i])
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
