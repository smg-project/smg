use symphony::{
    declared::Declared,
    engine::{Engine, StopStrings},
    event::{CallEnd, DropReason, Event, Events, FinishReason, MalformedReason, Text},
    format::{CallId, CallSyntax, Emits, Format, Whitespace},
    grammar::{
        AddedTokens, Bound, Grammar, GrammarBackend, GrammarStart, Inexpressible, Lark, Output,
        OutputAnswer, OutputChoice, OutputPosition, OutputSpelling, Spelling, Tag, Turn, Unspelled,
    },
    input::{EngineFinish, Input, TokenSpan},
    parser::{ParseError, Parser},
    shape::{Inferred, ValueRead},
};

const ROOT: &str = include_str!("../../src/lib.rs");

const MODULES: [&str; 14] = [
    "adapt", "declared", "engine", "event", "format", "formats", "gemma", "grammar", "input",
    "json", "parser", "quoted", "shape", "tagged",
];

const RE_EXPORTS: [(&str, &[&str]); 9] = [
    ("declared", &["Declared"]),
    ("engine", &["Engine", "StopStrings"]),
    (
        "event",
        &[
            "CallEnd",
            "DropReason",
            "Event",
            "Events",
            "FinishReason",
            "MalformedReason",
            "Text",
        ],
    ),
    (
        "format",
        &[
            "CallId",
            "CallSyntax",
            "Emits",
            "ForcedCall",
            "Format",
            "Whitespace",
        ],
    ),
    (
        "grammar",
        &[
            "AddedTokens",
            "Bound",
            "Grammar",
            "GrammarBackend",
            "GrammarStart",
            "Inexpressible",
            "Lark",
            "Output",
            "OutputAnswer",
            "OutputChoice",
            "OutputPosition",
            "OutputSpelling",
            "Spelling",
            "Tag",
            "Turn",
            "Unspelled",
        ],
    ),
    ("ids", &["CallIds"]),
    ("input", &["EngineFinish", "Input", "TokenSpan"]),
    ("parser", &["ParseError", "Parser"]),
    ("shape", &["Inferred", "ValueRead"]),
];

fn public_modules() -> Vec<&'static str> {
    ROOT.lines()
        .filter_map(|line| line.strip_prefix("pub mod "))
        .map(|rest| rest.trim_end_matches(';'))
        .collect()
}

fn re_exports() -> Vec<(&'static str, Vec<&'static str>)> {
    let mut out = Vec::new();
    let mut rest = ROOT;
    while let Some(at) = rest.find("\npub use ") {
        let item = &rest[at + "\npub use ".len()..];
        let Some(end) = item.find(';') else { break };
        let Some((module, names)) = item[..end].split_once("::") else {
            break;
        };
        let names = names
            .trim_matches(|c: char| c == '{' || c == '}' || c.is_whitespace())
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .collect();
        out.push((module, names));
        rest = &item[end..];
    }
    out
}

#[test]
fn the_root_declares_public_exactly_the_modules_this_test_lists() {
    assert_eq!(public_modules(), MODULES);
}

#[test]
fn the_root_re_exports_exactly_the_names_this_test_lists() {
    let pinned: Vec<(&str, Vec<&str>)> = RE_EXPORTS
        .iter()
        .map(|(module, names)| (*module, names.to_vec()))
        .collect();
    assert_eq!(re_exports(), pinned);
}

#[test]
fn every_pinned_name_resolves_under_its_module() {
    fn named<T: ?Sized>() {}
    fn parses<P: Parser>() {}
    fn reads<R: ValueRead>() {}
    named::<Declared>();
    named::<(
        CallEnd,
        DropReason,
        Event,
        Events,
        FinishReason,
        MalformedReason,
        Text,
    )>();
    named::<(CallId, CallSyntax, Emits, Format, Whitespace)>();
    named::<(
        Bound,
        Grammar,
        GrammarStart,
        Output,
        OutputAnswer,
        OutputChoice,
    )>();
    named::<(OutputPosition, OutputSpelling, Tag, Turn)>();
    named::<(AddedTokens, Inexpressible, Lark)>();
    named::<(GrammarBackend, Spelling, Unspelled)>();
    named::<(EngineFinish, Input, TokenSpan, ParseError)>();
    named::<Inferred>();
    reads::<Inferred>();
    parses::<Engine>();
    named::<StopStrings>();
}

mod at_the_root {
    fn named<T: ?Sized>() {}

    #[test]
    fn every_pinned_name_resolves_at_the_root() {
        named::<symphony::Declared>();
        named::<symphony::Engine>();
        named::<(
            symphony::CallEnd,
            symphony::DropReason,
            symphony::Event,
            symphony::Events,
            symphony::FinishReason,
            symphony::MalformedReason,
            symphony::Text,
        )>();
        named::<(
            symphony::CallId,
            symphony::CallSyntax,
            symphony::Emits,
            symphony::Format,
            symphony::Whitespace,
        )>();
        named::<(
            symphony::Bound,
            symphony::Grammar,
            symphony::GrammarStart,
            symphony::Output,
            symphony::OutputAnswer,
            symphony::OutputChoice,
            symphony::OutputPosition,
            symphony::OutputSpelling,
            symphony::Tag,
            symphony::Turn,
        )>();
        named::<(symphony::EngineFinish, symphony::Input, symphony::TokenSpan)>();
        named::<(symphony::ParseError, symphony::Inferred)>();
        fn parses<P: symphony::Parser>() {}
        parses::<symphony::Engine>();
        named::<symphony::StopStrings>();
        fn reads<R: symphony::ValueRead>() {}
        reads::<symphony::Inferred>();
        named::<symphony::CallIds>();
    }
}
