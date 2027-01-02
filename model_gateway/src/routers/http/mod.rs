pub(crate) mod answer_times;
pub mod pd_router;
pub mod pd_types;
pub(crate) mod request_body;
pub(crate) mod request_stream;
pub mod router;
pub(crate) mod stream_failure;
pub(crate) mod stream_relay;
pub(crate) mod tenant_rate_limit;
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/test_support.rs"]
pub(crate) mod test_support;
pub(crate) mod token_estimate;
pub(crate) mod usage;

use std::sync::Arc;

use axum::response::Response;
use openai_protocol::{
    chat::ChatCompletionRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest, MessagesBetas},
    profile::ProviderProfile,
};
use serde_json::Value;

use crate::routers::{
    common::snapshot::{WorkerRegistry, WorkerRegistryExt},
    error,
};

/// Validation, policy selection and the outbound body must use the same live resolution.
struct ResolvedModel<'a> {
    requested: &'a str,
    canonical: Option<Arc<str>>,
}

impl<'a> ResolvedModel<'a> {
    fn new(registry: &WorkerRegistry, requested: &'a str) -> Self {
        Self {
            requested,
            canonical: registry.resolve_model_alias(requested),
        }
    }

    fn id(&self) -> &str {
        self.canonical.as_deref().unwrap_or(self.requested)
    }

    /// Keep the alias in the typed body for the stream wire. Serialization writes the worker id.
    fn prepare_chat(&self, body: &mut ChatCompletionRequest) -> Result<(), Response> {
        let canonical = self.canonical.as_deref();
        let provider = if canonical.is_some() {
            ProviderProfile::for_resolved_model(self.requested, canonical)
        } else {
            ProviderProfile::for_model(&body.model)
        };
        if canonical.is_some() || provider.needs_unaliased_chat_check(body) {
            provider
                .prepare_resolved_chat(body, self.requested, canonical)
                .map_err(|err| openai_protocol::validated::validation_error_response(&err))?;
        }
        provider.normalize_chat_for_upstream(body);
        Ok(())
    }

    /// Validates and normalizes resolved-profile Messages controls.
    fn prepare_messages(
        &self,
        registry: &WorkerRegistry,
        body: &mut CreateMessageRequest,
        betas: MessagesBetas,
    ) -> Result<(), Response> {
        let pinned;
        let canonical = match self.canonical.as_deref() {
            Some(id) => Some(id),
            None => {
                pinned = registry.pinned_alias_canonical(self.requested);
                pinned.as_deref()
            }
        };
        let provider = if canonical.is_some() {
            ProviderProfile::for_resolved_model(self.requested, canonical)
        } else {
            ProviderProfile::for_model(&body.model).effective_dispatch_profile(&body.model, None)
        };
        provider
            .prepare_resolved_messages(body, self.requested, canonical, betas)
            .map_err(|err| openai_protocol::validated::validation_error_response(&err))
    }

    /// Validates and normalizes resolved-profile `count_tokens` controls.
    fn prepare_messages_count_tokens(
        &self,
        registry: &WorkerRegistry,
        body: &mut CountMessageTokensRequest,
    ) -> Result<(), Response> {
        let pinned;
        let canonical = match self.canonical.as_deref() {
            Some(id) => Some(id),
            None => {
                pinned = registry.pinned_alias_canonical(self.requested);
                pinned.as_deref()
            }
        };
        let provider = if canonical.is_some() {
            ProviderProfile::for_resolved_model(self.requested, canonical)
        } else {
            ProviderProfile::for_model(&body.model).effective_dispatch_profile(&body.model, None)
        };
        provider
            .prepare_resolved_messages_count_tokens(body, self.requested, canonical)
            .map_err(|err| openai_protocol::validated::validation_error_response(&err))
    }
}

/// Rewrite the `model` field of an outbound request body.
///
/// A worker is registered under its canonical model ID, so a request that
/// arrived under an alias must reach the backend under the canonical name —
/// the backend has never heard of the alias. Both HTTP routers resolve the
/// alias for their own routing decisions; this puts the same answer into the
/// body they forward.
///
/// Leaves a body without a `model` field alone. Inserting the key would change
/// the request the client wrote.
pub(crate) fn set_request_model(json: &mut Value, canonical_model_id: &str) {
    if let Some(model) = json.get_mut("model") {
        *model = Value::String(canonical_model_id.to_owned());
    }
}

/// The relay forwards the request as sent and renders no prompt, so it cannot give the public API's
/// answer to `max_tokens: 0`.
pub(crate) fn refuse_max_tokens_zero(max_tokens: u32) -> Option<Response> {
    (max_tokens == 0).then(|| {
        error::bad_request(
            "max_tokens_zero_not_relayed",
            "max_tokens: must be greater than 0 for this model, which is served through \
             the HTTP relay: the relay forwards the request as sent and does not count \
             the prompt",
        )
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/tests.rs"]
mod tests;
