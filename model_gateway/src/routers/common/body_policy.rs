/// How a router family treats request bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyPolicy {
    ForwardCapable,
    MustBuffer(&'static str),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BodyPath {
    Buffer(&'static str),
    Stream(&'static str),
}

pub(crate) const BODY_PATH_STREAMED: &str = "streamed";
pub(crate) const BODY_PATH_BUFFERED: &str = "buffered";

pub(crate) const REASON_ROUTING_KEY_OVERRIDE: &str = "routing_key_override";
pub(crate) const REASON_POLICY_NEEDS_TEXT: &str = "policy_needs_text";
pub(crate) const REASON_MODEL_AMBIGUOUS: &str = "model_ambiguous";
pub(crate) const REASON_WORKER_MUTATES_BODY: &str = "worker_mutates_body";
pub(crate) const REASON_WASM_REQUEST_HOOK: &str = "wasm_request_hook";
pub(crate) const REASON_TENANT_RATE_LIMIT: &str = "tenant_rate_limit";
pub(crate) const REASON_MESSAGES_PROFILE: &str = "messages_profile";
pub(crate) const REASON_MESSAGE_THREAD: &str = "message_thread";
pub(crate) const REASON_NO_CONTENT_LENGTH: &str = "no_content_length";
pub(crate) const REASON_NO_AVAILABLE_WORKER: &str = "no_available_worker";
/// A body the JSON extractor decodes (one under `gzip` alone) is read by
/// the extractor: it is not streamed to a worker as it came.
pub(crate) const REASON_CONTENT_ENCODING: &str = "content_encoding";
pub(crate) const REASON_MODEL_SELECTION: &str = "model_selection";
pub(crate) const REASON_RETRYABLE: &str = "retryable";
pub(crate) const REASON_RETRY_FORFEITED: &str = "retry_forfeited";
pub(crate) const REASON_PURE_FORWARD: &str = "pure_forward";

pub(crate) struct BodyPathInputs {
    pub routing_key_override: bool,
    pub policy_needs_text: bool,
    pub model_ambiguous: bool,
    pub worker_mutates_body: bool,
    pub wasm_request_hooks: bool,
    pub content_length: Option<u64>,
    pub retries_enabled: bool,
    pub max_buffered_request_bytes: u64,
    pub tenant_rate_limited: bool,
    pub message_thread: bool,
}

/// Checks run in order and the first match is the reason; with retries enabled a body over
/// `max_buffered_request_bytes` streams and forfeits router retries.
pub(crate) fn decide_body_path(inputs: &BodyPathInputs) -> BodyPath {
    if inputs.routing_key_override {
        return BodyPath::Buffer(REASON_ROUTING_KEY_OVERRIDE);
    }
    if inputs.policy_needs_text {
        return BodyPath::Buffer(REASON_POLICY_NEEDS_TEXT);
    }
    if inputs.model_ambiguous {
        return BodyPath::Buffer(REASON_MODEL_AMBIGUOUS);
    }
    if inputs.worker_mutates_body {
        return BodyPath::Buffer(REASON_WORKER_MUTATES_BODY);
    }
    if inputs.wasm_request_hooks {
        return BodyPath::Buffer(REASON_WASM_REQUEST_HOOK);
    }
    if inputs.tenant_rate_limited {
        return BodyPath::Buffer(REASON_TENANT_RATE_LIMIT);
    }
    if inputs.message_thread {
        return BodyPath::Buffer(REASON_MESSAGE_THREAD);
    }
    let Some(content_length) = inputs.content_length else {
        return BodyPath::Buffer(REASON_NO_CONTENT_LENGTH);
    };
    if inputs.retries_enabled {
        if content_length <= inputs.max_buffered_request_bytes {
            return BodyPath::Buffer(REASON_RETRYABLE);
        }
        return BodyPath::Stream(REASON_RETRY_FORFEITED);
    }
    BodyPath::Stream(REASON_PURE_FORWARD)
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/body_policy/tests.rs"]
mod tests;
