//! HTTP router implementations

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
pub(crate) mod usage;

use std::sync::Arc;

use axum::response::Response;
use openai_protocol::{
    chat::ChatCompletionRequest, profile::ProviderProfile, responses::ResponsesRequest,
};
use serde_json::Value;

use crate::routers::error;

/// The chat request as the upstream reads it. Both HTTP routers forward the
/// typed request to a server that renders the prompt itself (the external
/// OpenAI-compatible router does the same in its chat path), so a field the
/// vendor's API reads through an alias (DeepSeek's `minimal`, `medium`,
/// `xhigh` and `ultra` efforts) goes out as the level it reads, because an
/// upstream that renders with the model's own encoder knows only the levels;
/// a chat-template kwarg goes out as sent. This is applied once, where the
/// request is committed to an HTTP upstream, under [`upstream_profile`].
pub(crate) fn chat_for_upstream(
    mut body: ChatCompletionRequest,
    served: impl FnOnce(&str) -> Option<Arc<str>>,
) -> ChatCompletionRequest {
    upstream_profile(&body.model, served).normalize_chat_for_upstream(&mut body);
    body
}

/// The Responses request as the upstream reads it, mirroring
/// [`chat_for_upstream`]: DeepSeek's effort aliases go out as their canonical
/// levels for both HTTP routers.
pub(crate) fn responses_for_upstream(
    mut body: ResponsesRequest,
    served: impl FnOnce(&str) -> Option<Arc<str>>,
) -> ResponsesRequest {
    upstream_profile(&body.model, served).normalize_responses_for_upstream(&mut body);
    body
}

/// The profile a body goes out under: that of the model the worker registry
/// says the requested name serves, where that model selects a profile, else
/// the requested name's own. An alias that only a worker's model card declares
/// is not in the profile registry ([`ProviderProfile::register_model_aliases`]),
/// so `fast` or `gpt-4o` naming `deepseek-v4-pro` would otherwise reach a
/// DeepSeek upstream under another profile, with its effort aliases unread. A
/// vendor-named alias of a model whose own name selects none keeps the alias's
/// profile.
fn upstream_profile(
    requested: &str,
    served: impl FnOnce(&str) -> Option<Arc<str>>,
) -> ProviderProfile {
    served(requested)
        .map(|served| ProviderProfile::for_model(&served))
        .filter(|profile| *profile != ProviderProfile::Generic)
        .unwrap_or_else(|| ProviderProfile::for_model(requested))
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

/// The relay routers' answer to `max_tokens: 0`. The relay forwards a Messages
/// request to the worker as sent and renders no prompt, so it cannot give the
/// shape the public API's answer (an empty message carrying the prompt's token
/// count, which the gateway gives where it renders the prompt itself); it
/// keeps the 400 the request validation gave before, naming the field, rather
/// than handing the engine a request that generates nothing.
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
