//! Model output selection, grammar generation and rendering through Symphony.
mod constraint;
mod names;
mod reader;
mod stops;
pub(crate) mod telemetry;
pub(crate) mod template;
#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/testing.rs"]
pub(crate) mod testing;

pub(crate) use symphony::event::reasoning_text_tokens;

use crate::routers::grpc::utils::StreamFailure;

pub(crate) fn kimi_internal_content(
    assignment: &Assignment,
    options: Option<&openai_protocol::common::StreamOptions>,
) -> bool {
    assignment.format.name() == "kimi_k3"
        && options
            .and_then(|options| options.other.get("include_internal_content"))
            .and_then(serde_json::Value::as_bool)
            == Some(true)
}

/// Errors resolving a format, deriving a grammar, decoding an output, or
/// rendering a tool input on the Messages surface.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum SymphonyError {
    /// A parser name the flags or a worker's labels set is none the gateway reads with, or binds
    /// the other name wrongly (a startup or registration failure).
    #[error("{0}")]
    Name(String),
    /// The names ask for the model's response template and the model has none that compiles.
    #[error("{0}")]
    Template(String),
    /// The table cannot constrain what the request asks (a 400).
    #[error("{0}")]
    Constraint(String),
    /// The output could not be read: the stop decoder or the engine refused it.
    #[error("{0}")]
    Read(String),
    /// The output was read, and a `tool_use` block's `input` cannot carry the arguments the model
    /// wrote (JSON that no input value holds; the Messages fold names the call): the output's own
    /// doing, not the gateway's, so it is logged as a warning under its own code.
    #[error("{0}")]
    InputRefused(String),
}

impl From<SymphonyError> for String {
    fn from(error: SymphonyError) -> Self {
        error.to_string()
    }
}

impl From<SymphonyError> for StreamFailure {
    fn from(error: SymphonyError) -> Self {
        Self::Internal(error.to_string())
    }
}

#[cfg(any(test, feature = "test-util"))]
pub(crate) use self::constraint::Forbids;
#[cfg(test)]
pub(crate) use self::{constraint::constraint, reader::assign};
pub(crate) use self::{
    constraint::{
        constraint_for, grammar_start_of, keeps_references, turn_constraint, vocabulary_of,
        worker_constraint, Asks, AutoRequest, AutoTag, Prepared, PreparedConstraint,
        ToolConstraint,
    },
    names::{
        check_names, keeps_special_tokens_for, labels_select_nothing, marked_by_the_model,
        read_by_alias, read_over_by_the_mark, reading, reasoning_open, reasoning_open_for,
        set_aside_by_the_registry, table_label_read, tables_by_alias, ByAlias, PromptReplay,
        Reading,
    },
    reader::{asked, assign_for, engine_finish, finished, handing_on, Assignment, Delta, Reader},
    stops::StopRest,
};
