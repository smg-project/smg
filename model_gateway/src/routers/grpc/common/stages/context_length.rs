//! The gRPC gateway tokenizes the prompt and sends those exact IDs to the engine.
//! Reject oversized prompts before dispatch to avoid blaming a healthy PD worker
//! with `500 prefill_worker_failed_to_start` for a client error.
//! Regular gRPC and PD selection filter candidates. Ingress checks the selected workers
//! before acquiring any client, including in other pipeline modes.
//! The HTTP router leaves these checks to the engine.

use std::sync::Arc;

use axum::response::Response;
use openai_protocol::common::GenerationRequest;
use smg_grand_central::engine::Demands;
use smg_worker::identity::basic::{ConnectionMode, Worker, WorkerType};
use tracing::debug;

use crate::routers::{
    common::snapshot::{ModelWorkerSnapshot, RoutingPool, WindowFloor},
    error,
    grpc::context::{PreparationOutput, RequestType, WorkerSelection},
};

/// Candidates and pool floors use the same known gRPC windows and completion-budget flag.
/// Direct-ZMQ workers in this pipeline are checked after selection.
/// Only the input must fit prefill. Decode owns the completion budget even if prefill's
/// window is narrower. Sequential PD caps prefill at one token (`sanitize_sampling_for_prefill`).
fn bound_window(worker: &dyn Worker, model_id: &str) -> Option<(u32, bool)> {
    if !matches!(worker.connection_mode(), ConnectionMode::Grpc) {
        return None;
    }
    let holds_the_budget = !matches!(worker.worker_type(), WorkerType::Prefill);
    worker
        .context_length(model_id)
        .map(|window| (window, holds_the_budget))
}

/// Read each gRPC window once for `ModelWorkerSnapshot::window_floor`.
fn window_floor_of(workers: &[Arc<dyn Worker>], model_id: &str) -> WindowFloor {
    let mut floor = WindowFloor::default();
    for worker in workers {
        let Some((window, holds_the_budget)) = bound_window(worker.as_ref(), model_id) else {
            continue;
        };
        let kept = if holds_the_budget {
            &mut floor.budget
        } else {
            &mut floor.prefill
        };
        *kept = Some(kept.map_or(window, |narrowest| narrowest.min(window)));
    }
    floor
}

/// Matches OpenAI's error code for an oversized input.
pub(crate) const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

/// Retries retain separate input and output bounds. Leave their sum to the engine.
/// vLLM rejects excess totals and SGLang clamps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ContextRequirements {
    input_tokens: usize,
    scoring_position: bool,
    output_tokens: Option<u32>,
}

impl ContextRequirements {
    pub(crate) fn new(prep: &PreparationOutput, request: &RequestType) -> Self {
        Self {
            input_tokens: prep.max_input_token_count(),
            scoring_position: matches!(prep, PreparationOutput::Decisions { .. }),
            output_tokens: output_budget(request),
        }
    }

    /// Benchmarks without request preparation supply both counts in tokens.
    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn of_counts(input_tokens: usize, budget: u32) -> Self {
        Self {
            input_tokens,
            scoring_position: false,
            output_tokens: Some(budget),
        }
    }

    /// For recorders without request preparation.
    #[cfg(test)]
    pub(crate) fn of_demand(
        input_tokens: usize,
        scoring_position: bool,
        output_tokens: Option<u32>,
    ) -> Self {
        Self {
            input_tokens,
            scoring_position,
            output_tokens,
        }
    }

    /// Completion limit reported to Grand Central. `None` if unspecified or if requirements
    /// were never captured (the encode-prefill-decode default).
    pub(crate) fn output_tokens(self) -> Option<u32> {
        self.output_tokens
    }

    pub(crate) fn require_windows(self, demands: &mut Demands) {
        let input = self
            .input_tokens
            .saturating_add(usize::from(self.scoring_position));
        demands.input_window = u32::try_from(input).unwrap_or(u32::MAX);
        demands.output_window = self.output_tokens.unwrap_or(0);
    }

    /// Unknown windows stay eligible without character estimates. An empty demand skips
    /// the window read. See `bound_window` for the prefill exception.
    pub(crate) fn admits(self, worker: &dyn Worker, model_id: &str) -> bool {
        self.binds_nobody()
            || bound_window(worker, model_id)
                .is_none_or(|(window, holds_the_budget)| self.holds(window, holds_the_budget))
    }

    /// Unlike `admits`, this requires a known window even for an empty demand,
    /// which `left_by` can return when the pool has no known windows.
    pub(crate) fn known_to_admit(self, worker: &dyn Worker, model_id: &str) -> bool {
        bound_window(worker, model_id)
            .is_some_and(|(window, holds_the_budget)| self.holds(window, holds_the_budget))
    }

    /// Both bounds are monotone, so each class's narrowest known window suffices.
    fn held_by_all(self, floor: WindowFloor) -> bool {
        floor.budget.is_none_or(|window| self.holds(window, true))
            && floor.prefill.is_none_or(|window| self.holds(window, false))
    }

    /// Use the result only with candidates from these pools in the same snapshot.
    /// Return an empty demand if every pool's floor admits it, otherwise the full demand.
    /// A floor cached under another spelling of the model ID cannot establish a fit.
    ///
    /// Filtering a pool by wire can cause extra checks but cannot hide a refusal.
    /// If cards change outside the registry, a stale floor may skip a needed check.
    /// `enforce_context_length` and `enforce_output_budget` still reject a known
    /// violation with HTTP 400 before dispatch.
    pub(crate) fn left_by(
        self,
        snapshot: &ModelWorkerSnapshot,
        pools: &[RoutingPool],
        model_id: &str,
    ) -> Self {
        let held = self.binds_nobody()
            || pools.iter().all(|&pool| {
                snapshot
                    .window_floor(pool, model_id, |workers| window_floor_of(workers, model_id))
                    .is_some_and(|floor| self.held_by_all(floor))
            });
        if held {
            Self::default()
        } else {
            self
        }
    }

    /// The default demand needs no input, scoring position or completion budget.
    pub(crate) fn binds_nobody(self) -> bool {
        self == Self::default()
    }

    fn holds(self, window: u32, holds_the_budget: bool) -> bool {
        input_fits(self.input_tokens, window, self.scoring_position)
            && (!holds_the_budget || self.output_tokens.is_none_or(|tokens| tokens <= window))
    }

    /// For a pair, pass the tighter input window in tokens.
    pub(crate) fn input_fits(self, limit: u32) -> bool {
        input_fits(self.input_tokens, limit, self.scoring_position)
    }

    /// Preserve the existing 400 and diagnostic for a known insufficient window.
    pub(crate) fn enforce(self, limit: u32, model_id: &str) -> Result<(), Response> {
        enforce_input(self.input_tokens, limit, self.scoring_position, model_id)?;
        enforce_output(self.output_tokens, limit, model_id)
    }

    /// For an oversized request, `input_limit` is the widest of the pairs' tighter
    /// windows. Take `decode_limit` only from pairs that admit the input, using the
    /// widest such decode window. Unknown limits impose no bound.
    pub(crate) fn enforce_for_pair(
        self,
        input_limit: Option<u32>,
        decode_limit: Option<u32>,
        model_id: &str,
    ) -> Result<(), Response> {
        if let Some(limit) = input_limit {
            enforce_input(self.input_tokens, limit, self.scoring_position, model_id)?;
        }
        if let Some(limit) = decode_limit {
            enforce_output(self.output_tokens, limit, model_id)?;
        }
        Ok(())
    }
}

/// Reserve the scoring position without adding one to a possibly maximal `usize`.
fn input_fits(input_tokens: usize, limit: u32, scoring_position: bool) -> bool {
    if scoring_position {
        input_tokens < limit as usize
    } else {
        input_tokens <= limit as usize
    }
}

fn enforce_input(
    input_tokens: usize,
    limit: u32,
    scoring_position: bool,
    model_id: &str,
) -> Result<(), Response> {
    if input_fits(input_tokens, limit, scoring_position) {
        return Ok(());
    }
    if scoring_position {
        return Err(error::bad_request(CONTEXT_LENGTH_EXCEEDED,
            format!("Decision prompt has {input_tokens} tokens and cannot fit the {limit}-token context window with its scoring position intact")));
    }
    Err(context_length_exceeded(input_tokens, limit, model_id))
}

/// All engines reject input longer than the window. Check the longest input against
/// the selected workers' known limits and leave unknown limits to the engine.
/// Decisions also need a scoring position (`enforce_decisions_context_length`).
pub(crate) fn enforce_context_length(
    prep: &PreparationOutput,
    workers: &WorkerSelection,
    model_id: &str,
) -> Result<(), Response> {
    if matches!(prep, PreparationOutput::Decisions { .. }) {
        return enforce_decisions_context_length(prep.max_input_token_count(), workers, model_id);
    }
    let Some(limit) = selection_context_length(workers, model_id) else {
        return Ok(());
    };
    enforce_input(prep.max_input_token_count(), limit, false, model_id)
}

/// Router-only responses and the pipeline share this HTTP 400 diagnostic.
pub(crate) fn context_length_exceeded(input_tokens: usize, limit: u32, model_id: &str) -> Response {
    debug!(
        function = "enforce_context_length",
        input_tokens, limit, model_id, "Rejecting input longer than the model's context window"
    );
    error::bad_request(
        CONTEXT_LENGTH_EXCEEDED,
        format!(
            "This model's maximum context length is {limit} tokens. However, your request has \
             {input_tokens} input tokens. Please reduce the length of the input."
        ),
    )
}

/// The controller ruled out every window, but the gateway knows no limit to quote.
pub(crate) fn context_window_refused(model_id: &str) -> Response {
    error::bad_request(
        CONTEXT_LENGTH_EXCEEDED,
        format!("The request does not fit the context window of any worker of {model_id}."),
    )
}

/// Before selection, an input within this bound fits every advertised window.
/// With none advertised, the engine decides.
pub(crate) fn smallest_context_length(workers: &[Arc<dyn Worker>], model_id: &str) -> Option<u32> {
    workers
        .iter()
        .filter_map(|worker| worker.context_length(model_id))
        .min()
}

/// Reject even an exact fit to leave room for scoring. SGLang may impose a tighter
/// KV limit, so response processing checks the scored length for scheduler truncation.
pub(crate) fn enforce_decisions_context_length(
    input_tokens: usize,
    workers: &WorkerSelection,
    model_id: &str,
) -> Result<(), Response> {
    let Some(limit) = selection_context_length(workers, model_id) else {
        return Ok(());
    };
    enforce_input(input_tokens, limit, true, model_id)
}

/// A completion budget above the known output window is a client error on every route
/// and provider profile. Without an engine frontend (direct ZMQ or the Rust servicer),
/// an unchecked excess would end with a length finish instead of a rejection.
pub(crate) fn enforce_output_budget(
    request_type: &RequestType,
    workers: &WorkerSelection,
    model_id: &str,
) -> Result<(), Response> {
    let Some(max_tokens) = output_budget(request_type) else {
        return Ok(());
    };
    let Some(limit) = output_context_length(workers, model_id) else {
        return Ok(());
    };
    enforce_output(Some(max_tokens), limit, model_id)
}

fn output_context_length(workers: &WorkerSelection, model_id: &str) -> Option<u32> {
    match workers {
        WorkerSelection::Single { worker } => worker.context_length(model_id),
        WorkerSelection::Disaggregated { decode, .. } => decode.context_length(model_id),
    }
}

/// Use `GenerationRequest::max_output_tokens` so HTTP and gRPC read the same limit.
pub(crate) fn output_budget(request_type: &RequestType) -> Option<u32> {
    match request_type {
        RequestType::Chat(request) => request.max_output_tokens(),
        RequestType::Completion(request) => request.max_output_tokens(),
        RequestType::Messages(request) => request.max_output_tokens(),
        RequestType::Generate(request) => request.max_output_tokens(),
        RequestType::Embedding(_)
        | RequestType::Classify(_)
        | RequestType::Decisions(_)
        | RequestType::Transcription { .. } => None,
    }
}

fn enforce_output(max_tokens: Option<u32>, limit: u32, model_id: &str) -> Result<(), Response> {
    let Some(max_tokens) = max_tokens else {
        return Ok(());
    };
    if max_tokens <= limit {
        return Ok(());
    }
    debug!(
        function = "enforce_output_budget",
        max_tokens,
        limit,
        model_id,
        "Rejecting a completion budget larger than the model's context window"
    );
    Err(error::bad_request(
        CONTEXT_LENGTH_EXCEEDED,
        format!(
            "This model's maximum context length is {limit} tokens. However, you requested \
             {max_tokens} tokens for the completion. Please reduce max_tokens."
        ),
    ))
}

/// The prompt must fit both prefill and decode. Encode workers handle media and
/// do not constrain the token prompt. See `pair_context_length` for unknown limits.
pub(crate) fn selection_context_length(workers: &WorkerSelection, model_id: &str) -> Option<u32> {
    match workers {
        WorkerSelection::Single { worker } => worker.context_length(model_id),
        WorkerSelection::Disaggregated {
            prefill, decode, ..
        } => pair_context_length(prefill.as_ref(), &**decode, model_id),
    }
}

/// An unknown window leaves its partner's bound intact.
pub(super) fn pair_context_length(
    prefill: &dyn Worker,
    decode: &dyn Worker,
    model_id: &str,
) -> Option<u32> {
    match (
        prefill.context_length(model_id),
        decode.context_length(model_id),
    ) {
        (Some(prefill), Some(decode)) => Some(prefill.min(decode)),
        (prefill, decode) => prefill.or(decode),
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/context_length/tests.rs"]
mod tests;
