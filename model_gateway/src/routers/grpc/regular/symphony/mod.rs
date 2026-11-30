//! Symphony reading a chat response or a message: the default path that parses a model's output
//! with one [`Engine`](::symphony::Engine) per choice in place of the tool and reasoning parser crates.
//!
//! The switch is the gateway's `--parser` flag (`RouterConfig::parser`, `symphony` by default,
//! `legacy` the way back to the older parsers), which a request's `X-SMG-Parser` header overrides
//! for that one request ([`choice`]). With
//! `symphony` on, one precedence decides what reads a model ([`reads`](names::reads)), among the parser names
//! set for it (`ParserResolver::names`: the `tool_parser` and `reasoning_parser` of the model's
//! card, its workers' labels, apart from the gateway's `--tool-call-parser` and
//! `--reasoning-parser` flags) and the registry: the table the facts of the model's cards mark
//! (`symphony::formats::table_for_card`), when they mark one; else the labels, when they select
//! anything; else the
//! flags, when they select anything; else the registry's table for a model it knows
//! (`symphony::formats::for_model`); else the legacy parsers with their own detection. A reasoning
//! name alone in the flags does not come before the registry
//! ([`flags_read_first`](names::flags_read_first)): the
//! family's usual engine flag (`--reasoning-parser qwen3`) leaves a model the registry knows to
//! the registry's table, and its table reads only the models the registry does not know. Names
//! select a table when
//! it answers to them (`utils::answering_to`: its own name, a legacy parser's
//! that reads its format, `qwen` for `qwen3`, `qwen_xml` for `qwen3_tagged`, or a launcher's name
//! for a family whose table has no older parser, `muse` for `muse_spark`), the tool-call name
//! deciding, and the table then reads every request for the model; [`TEMPLATE_PARSER`](crate::config::TEMPLATE_PARSER) selects
//! the table the model's tokenizer's `response_template` compiles into ([`template`]), which
//! refuses the request when the model has none; any other legacy tool-call parser's name selects
//! the legacy parsers, which is the labels' way back for one model when its table misbehaves
//! (not for a model whose cards mark a table, which that table reads ahead of every name),
//! `passthrough` excepted, which names no reader: the table that reads the model hands the
//! channel of that name on unread, but for a table the model's cards mark, which reads the
//! model whole (the legacy parsers then take the labels' names, and from the flags
//! only names they read: a table's name or [`TEMPLATE_PARSER`](crate::config::TEMPLATE_PARSER) there is nothing to them,
//! `ParserResolver::new`), the rule being that every legacy name whose format a table reads is
//! the table's alias, so that a deployment's existing flags keep a working parser, and
//! `utils::UNANSWERED` lists each name no table answers to with the reason (the test over both
//! legacy registries in `names` holds every name to one of the two, or to the reasoning names a
//! table reads the thought for, `utils::THOUGHT_ONLY`); no name at all, or a reasoning
//! name alone that no table answers to, or `passthrough` and no other name, selects nothing. A
//! reasoning name of that third list, alone (`deepseek_r1`, `qwen3_thinking`, `base`, `glm45`,
//! `nano_v3`), for a model nothing else reads: the table a part of the served name marks reads
//! the model whole, else the name's table reads the thought and hands the calls on unread
//! (`names::thought_named`). The names are
//! checked at startup and at a worker's registration ([`check_names`]), which also says, once per
//! model, when the registry's table sets a reasoning name alone in the flags aside
//! ([`set_aside_by_the_registry`]).
//! Every request read with `legacy` keeps the older parsers. The response names
//! the parser that read it in `x-smg-parser`, legacy when the choice was Symphony but no table
//! took the request, so a client comparing the two can tell which one read each answer (the
//! gateway sends that header only under `--debug-headers`; the edge removes it otherwise), and the
//! gateway counts such a request once by the reason (`smg_symphony_fallback_total`,
//! [`telemetry`]), so an operator can tell how often, and why, before and after the default
//! changes. What a
//! request asks of the channels takes a variant of the table rather than another reader: where the
//! legacy path would run no tool parser (no tools declared, for a provider and a table that read
//! calls only with them), the table without its calls; with `separate_reasoning: false`, the table without
//! its thought ([`assign_for`]). A `tool_choice` of `none` over declared tools keeps the table's
//! calls: the prompt declares the tools as under `auto`, as the engine's own server renders it,
//! and the reader drops every call the model writes anyway, counted per table
//! (`smg_symphony_calls_forbidden_total`), so none is delivered as a call or as content. Under a
//! named function, an allowed list or `required` the reader drops the same way, and counts in
//! the same counter, a call to a function outside the tools the choice leaves callable; the
//! calls beside it go out, numbered from zero.
//!
//! Request building assigns Symphony to a request ([`assign_for`]) and stores
//! the [`Assignment`] in the response spec: the table, and the part of the rendered prompt the
//! engine replays to find the state the generation starts in. Preparation asks the table for the
//! structural tag of a forced or required call, or of a JSON `response_format`
//! ([`constraint_for`]) before the older registry. Both decide with one predicate, so the
//! output a table's tag constrains is read by that table and never by the older parsers, which
//! expect another syntax. Where the table has no tag for a forced or required call, the older
//! registry constrains it with its JSON schema and the table reads that output too, with its
//! forced call ([`assign_for`]): the thought as the table reads one, then the JSON alone.
//! Request building decides what constrains the output on the worker
//! selected for the request ([`worker_constraint`]): a worker whose engine takes a grammar on every
//! turn from its first token gets the whole turn's grammar where the response template's table
//! spells one ([`turn_constraint`]); a table's refusal in preparation waits for that decision. The
//! streaming and non-streaming drivers run one [`Reader`] per choice
//! over the stop decoder's output and render its events with `symphony::adapt::chat` or
//! `symphony::adapt::messages`, so the client sees the deltas and the message it saw before.

mod constraint;
mod names;
mod reader;
pub(crate) mod telemetry;
pub(crate) mod template;
#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/testing.rs"]
pub(crate) mod testing;

use axum::http::HeaderMap;
pub(crate) use symphony::event::reasoning_text_tokens;

use crate::{config::ParserChoice, routers::grpc::utils::StreamFailure};

/// The request header that names the parser for one request, `legacy` or `symphony`, over the
/// gateway's `--parser` flag.
pub(crate) const HEADER: &str = "x-smg-parser";

/// Why the seam refused a request or failed to read an output, as six classes a caller can match
/// on. Every caller but one takes the text, which is the one the gateway answered or logged before
/// the classes were named: the non-streaming Messages path answers [`Self::InputRefused`] under
/// its own code at warn level, since that one is the output's doing, and counts it under the
/// table by its reason (`smg_symphony_refused_total`, [`telemetry::record_refused`]). A status by
/// class is a change of its own.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum SymphonyError {
    /// The request's parser header names neither parser (a 400).
    #[error("{0}")]
    Header(String),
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

/// The parser that reads a request's response: the one its `X-SMG-Parser` header names, else
/// `default`, the gateway's `--parser` flag. The error names a header value that is neither
/// `legacy` nor `symphony`, for the 400 response.
pub(crate) fn choice(
    default: ParserChoice,
    headers: Option<&HeaderMap>,
) -> Result<ParserChoice, SymphonyError> {
    let Some(value) = headers.and_then(|headers| headers.get(HEADER)) else {
        return Ok(default);
    };
    let spelled = String::from_utf8_lossy(value.as_bytes());
    ParserChoice::parse(&spelled).ok_or_else(|| {
        SymphonyError::Header(format!(
            "{HEADER} must be legacy or symphony, not {spelled:?}"
        ))
    })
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
        check_names, keeps_special_tokens_for, labels_select_nothing, names_select_legacy,
        read_by_alias, read_over_by_the_mark, reading, reasoning_open, reasoning_open_for,
        set_aside_by_the_registry, table_label_read, tables_by_alias, thought_left_unread, ByAlias,
        PromptReplay, Reading,
    },
    reader::{asked, assign_for, engine_finish, finished, handing_on, Assignment, Delta, Reader},
};
