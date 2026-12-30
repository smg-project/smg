mod preparation;
mod request_building;
mod response_processing;

use axum::{
    http::header,
    response::{IntoResponse, Response},
};
use llm_multimodal::registry::transcription::{TranscriptionFamily, FAMILIES};
use openai_protocol::{model_card::ModelCard, transcription::AudioFile};
pub(crate) use preparation::TranscriptionPreparationStage;
pub(crate) use request_building::TranscriptionRequestBuildingStage;
pub(crate) use response_processing::TranscriptionResponseProcessingStage;
use serde_json::json;
use smg_worker::{
    identity::basic::{RuntimeType, Worker},
    workflow::explicit_hf_model_type,
};

use crate::routers::{
    common::{
        json_response,
        snapshot::{RoutingPool, WorkerRegistry},
    },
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
    worker_registry
        .model_generation(model_id)
        .filter(|s| !s.pool(RoutingPool::GrpcPipelineRegular).is_empty())
        .map_or_else(|| family_for_id(model_id), |s| s.transcription_family())
        .map(|i| FAMILIES[i])
}

fn family_for_id(value: &str) -> Option<usize> {
    FAMILIES.iter().position(|f| f.is_identifier(value))
}

fn card_family(c: &ModelCard) -> Option<usize> {
    c.hf_model_type
        .as_deref()
        .and_then(family_for_id)
        .or_else(|| family_for_id(&c.id))
}

pub(crate) fn family_for_worker(worker: &dyn Worker, model_id: &str) -> Option<usize> {
    let metadata = worker.metadata();
    // External workers never serve the gRPC transcription pipeline.
    if metadata.spec.runtime_type == RuntimeType::External {
        return None;
    }
    let spec = metadata.spec.models.all();
    // `find_model` reads only the spec; pointer equality checks `any_model` still yields it.
    let same = spec
        .first()
        .is_some_and(|f| worker.any_model(&mut |c| std::ptr::eq(c, f)));
    let (distinct, card) = if same {
        let multi = spec[1..].iter().any(|c| c.id != spec[0].id);
        let own = explicit_hf_model_type(worker, model_id)
            .and_then(family_for_id)
            .or_else(|| family_for_id(model_id));
        (1 + usize::from(multi), own)
    } else {
        let (mut distinct, mut hit) = (0, None);
        worker.any_model(&mut |c| {
            distinct = distinct.max(1 + usize::from(c.id != model_id));
            hit = hit.or_else(|| (c.id == model_id).then(|| card_family(c)));
            false
        });
        (distinct, hit.flatten())
    };
    if card.is_some() || distinct > 1 {
        return card;
    }
    FAMILIES.iter().position(|family| {
        (distinct == 0 && family.is_identifier(metadata.model_id()))
            || metadata.spec.labels.iter().any(|(key, value)| {
                MODEL_IDENTITY_LABEL_KEYS.contains(&key.as_str()) && family.is_identifier(value)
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
