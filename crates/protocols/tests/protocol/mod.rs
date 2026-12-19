//! Protocol integration tests: the request and response types of every API surface, their
//! serialization round trips, validation rules and provider profiles.

use openai_protocol::chat::ChatCompletionRequest;
use validator::Validate;

mod chat;
mod completion;
mod decisions;
mod deepseek_profile;
mod embedding;
mod interactions;
mod kimi_endless;
mod messages;
mod models;
mod provider_ext;
mod responses;
mod sampling_params;
mod systemone;
mod zai_profile;

/// Every validation error code the request produced, schema-level ones included.
pub(super) fn error_codes(req: &ChatCompletionRequest) -> Vec<String> {
    match req.validate() {
        Ok(()) => Vec::new(),
        Err(errors) => errors
            .field_errors()
            .values()
            .flat_map(|errs| errs.iter().map(|e| e.code.to_string()))
            .collect(),
    }
}
