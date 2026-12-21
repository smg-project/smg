use openai_protocol::chat::ChatCompletionRequest;
use validator::Validate;

mod chat;
mod common;
mod completion;
mod decisions;
mod deepseek_profile;
mod embedding;
mod generate;
mod interactions;
mod kimi_endless;
mod messages;
mod models;
mod provider_ext;
mod realtime_session;
mod rerank;
mod responses;
mod sampling_params;
mod systemone;
mod zai_profile;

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
