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
/// request is committed to an HTTP upstream. The profile is the one request
/// validation selected, from the model the client asked for.
pub(crate) fn chat_for_upstream(mut body: ChatCompletionRequest) -> ChatCompletionRequest {
    ProviderProfile::for_model(&body.model).normalize_chat_for_upstream(&mut body);
    body
}

/// The Responses request as the upstream reads it, mirroring
/// [`chat_for_upstream`]: DeepSeek's effort aliases go out as their canonical
/// levels for both HTTP routers. The profile is the forwarded model's
/// ([`upstream_profile`]), read from the router's one resolution of the
/// requested name, the same answer its dispatch writes into the body: a
/// Responses request validates no effort per vendor, so nothing ties it to
/// the requested name's profile.
pub(crate) fn responses_for_upstream(
    mut body: ResponsesRequest,
    requested: &str,
    canonical_model: Option<&str>,
) -> ResponsesRequest {
    upstream_profile(requested, canonical_model).normalize_responses_for_upstream(&mut body);
    body
}

/// The profile of the model a request reaches: `canonical_model` is the
/// served id the router resolved `requested` to, `None` when the name is no
/// alias. The served model is read under its own name
/// ([`ProviderProfile::for_served_model`]), so an alias that only a worker's
/// model card declares reads as the model it serves, and a name a worker
/// really serves is not read as a configured alias it shadows. An alias of a
/// served model whose name selects no profile (`deepseek-v4-pro` on
/// `/models/DeepSeek-V4-Pro-FP8`) is read as its own name.
fn upstream_profile(requested: &str, canonical_model: Option<&str>) -> ProviderProfile {
    match canonical_model {
        // When `requested` resolved to another model, fall back to its own
        // name rather than any served contract recorded under `requested`.
        Some(served) => match ProviderProfile::for_served_model(served) {
            ProviderProfile::Generic => ProviderProfile::for_model_name(requested),
            profile => profile,
        },
        None => ProviderProfile::for_served_model(requested),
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
