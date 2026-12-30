//! Symphony: one parser for everything a model says, turning a model's output stream into typed
//! [`Event`]s through [`Parser::feed`]. Every byte of output ends up in exactly one event.

#![forbid(unsafe_code)]

pub mod adapt;
pub mod declared;
pub mod engine;
pub mod event;
pub mod format;
pub mod formats;
pub mod gemma;
pub mod grammar;
mod ids;
pub mod input;
pub mod json;
mod markers;
pub mod parser;
mod pythonic;
pub mod quoted;
pub mod shape;
pub mod tagged;
#[cfg(test)]
pub(crate) mod testing;
mod tokens;

pub use declared::Declared;
pub use engine::{Engine, StopStrings};
pub use event::{CallEnd, DropReason, Event, Events, FinishReason, MalformedReason, Text};
pub use format::{CallId, CallSyntax, Emits, ForcedCall, Format, Whitespace};
pub use grammar::{
    AddedTokens, Bound, Grammar, GrammarBackend, GrammarStart, Inexpressible, Lark, Output,
    OutputAnswer, OutputChoice, OutputPosition, OutputSpelling, Spelling, Tag, Turn, Unspelled,
};
pub use ids::CallIds;
pub use input::{EngineFinish, Input, TokenSpan};
pub use parser::{ParseError, Parser};
pub use shape::{Inferred, ValueRead};
