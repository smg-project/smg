//! Reject unenforceable constraints as caller errors across wires. Otherwise xgrammar may
//! drop keywords and return off-schema output with HTTP 200. A disabled backend can lead
//! to an abort after admission, with a reason if the engine declares status columns
//! or a bare INTERNAL error without them.

use std::borrow::Cow;

use engine_zmq_client::protocol::vllm::structured_outputs::{
    xgrammar_refusal_in_text, StructuredOutputBackend, XgrammarRefusal, XgrammarUnsupportedFeature,
};

/// Controls [`refuse_unenforceable_constraint`] and vLLM's `_backend` stamp.
/// A single-backend engine keeps its first structured request's backend for life.
/// Its own frontend may route a schema with unsupported xgrammar features to guidance.
/// If that pins guidance first, later triggered tags fail. Only xgrammar compiles that format,
/// so the adapter pins it under `Auto` and refuses such schemas as the frontend does
/// under explicit xgrammar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StructuredOutputsBackendConfig {
    /// The engine's default. The vLLM wire stamps every constraint with xgrammar.
    #[default]
    Auto,
    /// An explicit backend, pinned on every request as configured.
    Pinned(StructuredOutputBackend),
    /// An unrecognized backend, such as a plugin. Leave backend-specific checks to the engine.
    Other,
    /// No grammar backend is running (e.g. `--grammar-backend none`). Refuse all constraints.
    Disabled,
}

impl StructuredOutputsBackendConfig {
    /// Return the pinned backend or the default. The vLLM servicer chooses `Auto` or `Pinned`.
    /// `Other` and `Disabled` read as the default here. Disabled constraints fail before stamping.
    pub fn backend(self) -> StructuredOutputBackend {
        match self {
            Self::Pinned(backend) => backend,
            Self::Auto | Self::Other | Self::Disabled => StructuredOutputBackend::default(),
        }
    }

    fn is_xgrammar(self) -> bool {
        matches!(
            self,
            Self::Auto | Self::Pinned(StructuredOutputBackend::Xgrammar)
        )
    }

    fn name(self) -> &'static str {
        match self {
            Self::Auto | Self::Pinned(StructuredOutputBackend::Xgrammar) => "xgrammar",
            Self::Pinned(StructuredOutputBackend::Guidance) => "guidance",
            Self::Pinned(StructuredOutputBackend::Outlines) => "outlines",
            Self::Pinned(StructuredOutputBackend::LmFormatEnforcer) => "lm-format-enforcer",
            Self::Other => "its own",
            Self::Disabled => "none",
        }
    }
}

/// Kinds the backend can compile. Reject unsupported kinds before admission to avoid
/// a grammar compilation failure in the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintKinds {
    pub json_schema: bool,
    /// A backend may compile schemas without supporting bare JSON objects.
    pub json_object: bool,
    pub regex: bool,
    pub ebnf: bool,
    /// A backend may compile literal choices without supporting EBNF.
    pub choice: bool,
    pub structural_tag: bool,
}

impl ConstraintKinds {
    /// Also used when the adapter leaves all kinds to the engine.
    pub const ALL: Self = Self {
        json_schema: true,
        json_object: true,
        regex: true,
        ebnf: true,
        choice: true,
        structural_tag: true,
    };

    pub const NONE: Self = Self {
        json_schema: false,
        json_object: false,
        regex: false,
        ebnf: false,
        choice: false,
        structural_tag: false,
    };

    fn compiles(self, constraint: ConstraintRef<'_>) -> bool {
        match constraint {
            ConstraintRef::JsonSchema(_) => self.json_schema,
            ConstraintRef::JsonObject => self.json_object,
            ConstraintRef::Regex(_) => self.regex,
            ConstraintRef::Ebnf(_) => self.ebnf,
            ConstraintRef::Choice => self.choice,
            ConstraintRef::StructuralTag(_) => self.structural_tag,
        }
    }

    fn named(self) -> String {
        let names: Vec<&str> = [
            (self.json_schema, "JSON schemas"),
            (self.json_object, "bare JSON objects"),
            (self.regex, "regular expressions"),
            (self.ebnf, "EBNF grammars"),
            (self.choice, "choices"),
            (self.structural_tag, "structural tags"),
        ]
        .into_iter()
        .filter_map(|(compiles, name)| compiles.then_some(name))
        .collect();
        match names.split_last() {
            None => "nothing".to_string(),
            Some((last, [])) => (*last).to_string(),
            Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
        }
    }
}

/// The launching servicer sets the engine's configured support with
/// `ZmqEngineClient::set_structured_outputs_support`. The type defaults to `Auto` with
/// all kinds. Unconfigured connections use that default for vLLM and `Other` with
/// all kinds for the other dialects (see `client::default_structured_outputs_support`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredOutputsSupport {
    pub backend: StructuredOutputsBackendConfig,
    pub kinds: ConstraintKinds,
}

impl StructuredOutputsSupport {
    pub const DISABLED: Self = Self {
        backend: StructuredOutputsBackendConfig::Disabled,
        kinds: ConstraintKinds::NONE,
    };

    pub const fn new(backend: StructuredOutputsBackendConfig, kinds: ConstraintKinds) -> Self {
        Self { backend, kinds }
    }
}

impl Default for StructuredOutputsSupport {
    fn default() -> Self {
        StructuredOutputsBackendConfig::default().into()
    }
}

/// A backend alone assumes all kinds unless disabled, which implies none.
impl From<StructuredOutputsBackendConfig> for StructuredOutputsSupport {
    fn from(backend: StructuredOutputsBackendConfig) -> Self {
        let kinds = if backend == StructuredOutputsBackendConfig::Disabled {
            ConstraintKinds::NONE
        } else {
            ConstraintKinds::ALL
        };
        Self { backend, kinds }
    }
}

/// A borrowed view of the wire's constraint or guided decoding parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintRef<'a> {
    /// A `response_format` schema or forced tool parameters on a parser without structural tags.
    JsonSchema(&'a str),
    Regex(&'a str),
    Ebnf(&'a str),
    /// JSON describing constrained tool parameters or an answer schema between template tags.
    StructuralTag(&'a str),
    /// A bare JSON object (`json_object`): the backend's builtin JSON schema.
    JsonObject,
    /// A choice among literal strings.
    Choice,
}

impl ConstraintRef<'_> {
    fn source(self) -> &'static str {
        match self {
            Self::JsonSchema(_) => {
                "The JSON schema constraint (a response_format schema, or the tool parameters of a \
                 forced tool call)"
            }
            Self::Regex(_) => "The regex constraint",
            Self::Ebnf(_) => "The EBNF grammar constraint",
            Self::StructuralTag(_) => {
                "The structural tag constraint (the tool parameters of a constrained tool call: \
                 `tool_choice` required, a named function, or every turn on an always-constrained \
                 worker; or a JSON answer's schema)"
            }
            Self::JsonObject => "The JSON object constraint (a `json_object` response format)",
            Self::Choice => "The choice constraint",
        }
    }
}

/// Before [`refuse_unenforceable_constraint`], each wire checks for a replacement schema.
/// Use it only if the backend is enabled, accepts schemas and either lacks tag support
/// or is pinned to a backend other than xgrammar. `None` leaves the constraint unchanged.
/// Only unwrap a tag whose `format` is a `json_schema` node with absent or `json` style
/// and no nonempty `excludes` array. Tool calls and wrapped schemas stay tagged.
/// The schema loses any tag-specific whitespace bound but keeps key order because grammars
/// emit object properties in that order.
pub(crate) fn answer_schema_in_place_of_tag(
    constraint: Option<ConstraintRef<'_>>,
    support: StructuredOutputsSupport,
) -> Option<String> {
    let Some(ConstraintRef::StructuralTag(tag)) = constraint else {
        return None;
    };
    let another_backend = match support.backend {
        StructuredOutputsBackendConfig::Pinned(backend) => {
            backend != StructuredOutputBackend::Xgrammar
        }
        StructuredOutputsBackendConfig::Auto | StructuredOutputsBackendConfig::Other => false,
        StructuredOutputsBackendConfig::Disabled => return None,
    };
    if !support.kinds.json_schema || (support.kinds.structural_tag && !another_backend) {
        return None;
    }
    let tag: serde_json::Value = serde_json::from_str(tag).ok()?;
    let format = tag.get("format")?;
    let plain_json = format.get("style").is_none_or(|style| style == "json");
    let excludes_nothing = format
        .get("excludes")
        .and_then(serde_json::Value::as_array)
        .is_none_or(Vec::is_empty);
    if format.get("type")? != "json_schema" || !plain_json || !excludes_nothing {
        return None;
    }
    let schema = format.get("json_schema")?.to_string();
    tracing::debug!(
        backend = support.backend.name(),
        "a structural tag that is a JSON answer's schema alone goes to the engine as that schema"
    );
    Some(schema)
}

/// Check the constraint each wire will send, using the connection's configured support.
/// An unconstrained request passes. Refuse all constraints if disabled. Otherwise reject
/// kinds outside [`ConstraintKinds`]. For structural tags, pinned guidance also requires
/// top-level `structures` and `triggers`.
/// Only xgrammar (`Auto` or pinned) checks standalone and tagged schemas with
/// [`xgrammar_refusal_in_text`]. Reject detected keywords the converter drops and bounds
/// that prevent compilation, including conflicting numeric bounds (also exclusive)
/// and integer `minItems` above `maxItems` on arrays.
/// Refusals identify the source and reason. xgrammar diagnostics give the keyword or bound
/// pair with values, location and enclosing tags' `begin` strings, which may name tools.
/// Send errors as [`smg_grpc_client::constraint_refused_status`] so the router maps
/// the trailer to HTTP 400.
pub fn refuse_unenforceable_constraint(
    constraint: Option<ConstraintRef<'_>>,
    support: StructuredOutputsSupport,
) -> Result<(), String> {
    let Some(constraint) = constraint else {
        return Ok(());
    };
    let source = constraint.source();
    if support.backend == StructuredOutputsBackendConfig::Disabled {
        return Err(format!(
            "{source} cannot be enforced: this engine runs with its grammar backend disabled \
             (`none`), so it serves no structured output (no JSON schema, regex, EBNF grammar or \
             structural tag)"
        ));
    }
    if !support.kinds.compiles(constraint) {
        return Err(format!(
            "{source} cannot be enforced: `{}`, the structured-output backend this engine runs, \
             compiles {} only",
            support.backend.name(),
            support.kinds.named()
        ));
    }
    if support.backend == StructuredOutputsBackendConfig::Pinned(StructuredOutputBackend::Guidance)
        && matches!(constraint, ConstraintRef::StructuralTag(tag) if !guidance_reads_structural_tag(tag))
    {
        // Engines name this backend after guidance or its underlying library, llguidance.
        return Err(format!(
            "{source} cannot be enforced: `guidance (llguidance)`, the structured-output \
             backend this engine runs, compiles a structural tag by its `structures` and \
             `triggers` only"
        ));
    }
    if !support.backend.is_xgrammar() {
        return Ok(());
    }
    let refusal = match constraint {
        ConstraintRef::JsonSchema(schema) => xgrammar_refusal_in_text(schema, false),
        ConstraintRef::StructuralTag(tag) => xgrammar_refusal_in_text(tag, true),
        _ => None,
    };
    match refusal {
        Some(XgrammarRefusal::Unsupported(feature)) => {
            Err(xgrammar_cannot_enforce(source, &feature))
        }
        Some(XgrammarRefusal::ConflictingBounds(bounds)) => {
            Err(xgrammar_cannot_compile(source, &bounds))
        }
        None => Ok(()),
    }
}

/// Guidance cannot compile a tag without top-level `structures` and `triggers`.
/// This rules out triggered tags alone and non-object input. The engine judges the values.
fn guidance_reads_structural_tag(tag: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(tag)
        .is_ok_and(|tag| tag.get("structures").is_some() && tag.get("triggers").is_some())
}

fn xgrammar_cannot_enforce(source: &str, feature: &XgrammarUnsupportedFeature) -> String {
    let (place, around) = place_and_tags(feature);
    format!(
        "{source} uses `{}` at {place}{around}, a JSON-schema feature not supported by xgrammar, \
         the structured-output backend this engine runs: xgrammar would drop it and answer off \
         the schema",
        feature.keyword
    )
}

fn xgrammar_cannot_compile(source: &str, bounds: &XgrammarUnsupportedFeature) -> String {
    let (place, around) = place_and_tags(bounds);
    format!(
        "{source} sets {} at {place}{around}, bounds that leave no value: xgrammar, the \
         structured-output backend this engine runs, refuses such a schema at grammar compile",
        bounds.keyword
    )
}

/// List enclosing tags outermost first.
fn place_and_tags(feature: &XgrammarUnsupportedFeature) -> (Cow<'static, str>, String) {
    let place = if feature.pointer.is_empty() {
        Cow::Borrowed("its root")
    } else {
        Cow::Owned(format!("`{}`", feature.pointer))
    };
    let around = match feature.openers.as_slice() {
        [] => String::new(),
        [one] => format!(" (inside the tag that begins `{}`)", printable(one)),
        many => {
            let begins: Vec<String> = many
                .iter()
                .map(|begin| format!("`{}`", printable(begin)))
                .collect();
            format!(" (inside the tags that begin {})", begins.join(" then "))
        }
    };
    (place, around)
}

/// Escape control characters in errors because a tag's `begin` often ends in a newline.
fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_control() {
            out.extend(ch.escape_default());
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use StructuredOutputsBackendConfig::{Auto, Disabled, Other, Pinned};

    use super::*;

    const SCHEMA: &str = r#"{"type":"object","properties":{"city":{"type":"string"}}}"#;
    const MULTIPLE_OF: &str = r#"{"type":"integer","multipleOf":3}"#;

    fn every_kind() -> [ConstraintRef<'static>; 6] {
        [
            ConstraintRef::JsonSchema(SCHEMA),
            ConstraintRef::Regex("[0-9]+"),
            ConstraintRef::Ebnf("root ::= \"a\""),
            ConstraintRef::StructuralTag(r#"{"format":{}}"#),
            ConstraintRef::JsonObject,
            ConstraintRef::Choice,
        ]
    }

    #[test]
    fn a_request_without_a_constraint_passes_every_support() {
        for support in [
            StructuredOutputsSupport::default(),
            StructuredOutputsSupport::DISABLED,
            StructuredOutputsSupport::from(Other),
        ] {
            assert_eq!(refuse_unenforceable_constraint(None, support), Ok(()));
        }
    }

    #[test]
    fn a_disabled_backend_refuses_every_kind() {
        for constraint in every_kind() {
            let refused = refuse_unenforceable_constraint(
                Some(constraint),
                StructuredOutputsSupport::DISABLED,
            )
            .expect_err("refused");
            assert!(
                refused.contains("grammar backend disabled (`none`)"),
                "{constraint:?}: {refused}"
            );
        }
        let refused = refuse_unenforceable_constraint(
            Some(ConstraintRef::Regex("[0-9]+")),
            StructuredOutputsSupport::DISABLED,
        )
        .expect_err("refused");
        assert!(
            refused.starts_with("The regex constraint cannot be enforced"),
            "{refused}"
        );
        assert_eq!(
            StructuredOutputsSupport::from(Disabled),
            StructuredOutputsSupport::DISABLED
        );
    }

    #[test]
    fn a_kind_outside_the_backends_set_is_refused() {
        let grammar = ConstraintRef::Ebnf("root ::= \"a\"");
        let tag = ConstraintRef::StructuralTag(r#"{"format":{}}"#);
        let schema = ConstraintRef::JsonSchema(MULTIPLE_OF);
        let regex = ConstraintRef::Regex("[0-9]+");
        for (kinds, named, refused, passes) in [
            (
                ConstraintKinds {
                    json_schema: true,
                    regex: true,
                    choice: true,
                    ..ConstraintKinds::NONE
                },
                "JSON schemas, regular expressions and choices",
                [grammar, tag, ConstraintRef::JsonObject],
                [schema, regex, ConstraintRef::Choice],
            ),
            (
                ConstraintKinds {
                    json_schema: true,
                    json_object: true,
                    regex: true,
                    ..ConstraintKinds::NONE
                },
                "JSON schemas, bare JSON objects and regular expressions",
                [grammar, tag, ConstraintRef::Choice],
                [schema, regex, ConstraintRef::JsonObject],
            ),
        ] {
            let outlines =
                StructuredOutputsSupport::new(Pinned(StructuredOutputBackend::Outlines), kinds);
            for constraint in refused {
                let refusal = refuse_unenforceable_constraint(Some(constraint), outlines)
                    .expect_err("refused");
                assert!(
                    refusal.contains(&format!(
                        "`outlines`, the structured-output backend this engine runs, compiles \
                         {named} only"
                    )),
                    "{constraint:?}: {refusal}"
                );
            }
            for constraint in passes {
                assert_eq!(
                    refuse_unenforceable_constraint(Some(constraint), outlines),
                    Ok(()),
                    "{constraint:?} under {named}"
                );
            }
        }
        assert_eq!(
            ConstraintKinds {
                json_schema: true,
                ..ConstraintKinds::NONE
            }
            .named(),
            "JSON schemas"
        );
        assert_eq!(
            ConstraintKinds {
                structural_tag: false,
                ..ConstraintKinds::ALL
            }
            .named(),
            "JSON schemas, bare JSON objects, regular expressions, EBNF grammars and choices"
        );
    }

    #[test]
    fn a_structural_tag_the_guidance_backend_cannot_read_is_refused() {
        let by_structures = crate::test_support::structures_call_tag();
        let guidance = StructuredOutputsSupport::from(Pinned(StructuredOutputBackend::Guidance));
        for tag in [
            r#"{"format":{"type":"triggered_tags","triggers":["<w>"],"tags":[]}}"#,
            r#"{"type":"structural_tag","structures":[]}"#,
            r#"{"type":"structural_tag","triggers":["<w>"]}"#,
            r#"["structures","triggers"]"#,
        ] {
            let tag_ref = Some(ConstraintRef::StructuralTag(tag));
            let refused = refuse_unenforceable_constraint(tag_ref, guidance).expect_err("refused");
            assert!(
                refused.contains(
                    "`guidance (llguidance)`, the structured-output backend this engine runs, \
                     compiles a structural tag by its `structures` and `triggers` only"
                ),
                "{tag}: {refused}"
            );
        }
        let read = Some(ConstraintRef::StructuralTag(&by_structures));
        assert_eq!(refuse_unenforceable_constraint(read, guidance), Ok(()));
        for backend in [Auto, Pinned(StructuredOutputBackend::Xgrammar), Other] {
            for tag in [by_structures.as_str(), r#"{"format":{}}"#] {
                let tag_ref = Some(ConstraintRef::StructuralTag(tag));
                assert_eq!(
                    refuse_unenforceable_constraint(tag_ref, backend.into()),
                    Ok(()),
                    "{backend:?}: {tag}"
                );
            }
        }
    }

    #[test]
    fn a_schema_xgrammar_cannot_enforce_is_refused_under_xgrammar_alone() {
        let tag = serde_json::json!({"format": {"type": "triggered_tags",
            "triggers": ["<tool_call>"], "tags": [
                {"begin": "<tool_call>{\"name\": \"tagged\", \"arguments\": ",
                 "content": {"type": "json_schema", "json_schema":
                    {"type": "object", "properties": {"tags": {"type": "array",
                        "items": {"type": "string"}, "uniqueItems": true}}}},
                 "end": "}</tool_call>"}],
            "at_least_one": true}})
        .to_string();
        for backend in [Auto, Pinned(StructuredOutputBackend::Xgrammar)] {
            let support = StructuredOutputsSupport::from(backend);
            let refused = refuse_unenforceable_constraint(
                Some(ConstraintRef::JsonSchema(MULTIPLE_OF)),
                support,
            )
            .expect_err("refused");
            assert!(
                refused.contains("tool parameters of a forced tool call")
                    && refused.contains("`multipleOf` at its root")
                    && refused.contains("not supported by xgrammar"),
                "{backend:?}: {refused}"
            );
            let refused =
                refuse_unenforceable_constraint(Some(ConstraintRef::StructuralTag(&tag)), support)
                    .expect_err("refused");
            assert!(
                refused.contains("structural tag constraint")
                    && refused.contains(
                        "`uniqueItems` at `/format/tags/0/content/json_schema/properties/tags` \
                         (inside the tag that begins `<tool_call>{\"name\": \"tagged\", \
                         \"arguments\": `)"
                    ),
                "{backend:?}: {refused}"
            );
            for constraint in [
                ConstraintRef::JsonSchema(SCHEMA),
                ConstraintRef::Regex("[0-9]+"),
                ConstraintRef::Ebnf("root ::= \"a\""),
                ConstraintRef::JsonObject,
                ConstraintRef::Choice,
            ] {
                assert_eq!(
                    refuse_unenforceable_constraint(Some(constraint), support),
                    Ok(()),
                    "{backend:?}: {constraint:?}"
                );
            }
        }
        let by_structures = format!(
            r#"{{"structures":[{{"begin":"<w>","schema":{MULTIPLE_OF},"end":"</w>"}}],"triggers":["<w>"]}}"#
        );
        for (backend, tag) in [
            (Pinned(StructuredOutputBackend::Guidance), &by_structures),
            (Other, &tag),
        ] {
            let support = StructuredOutputsSupport::from(backend);
            for constraint in [
                ConstraintRef::JsonSchema(MULTIPLE_OF),
                ConstraintRef::StructuralTag(tag),
            ] {
                assert_eq!(
                    refuse_unenforceable_constraint(Some(constraint), support),
                    Ok(()),
                    "{backend:?}: {constraint:?}"
                );
            }
        }
    }

    /// Inclusive bounds may meet without conflict.
    #[test]
    fn bounds_xgrammar_cannot_compile_are_refused_under_xgrammar_alone() {
        const MINIMUM: &str =
            r#"{"type":"object","properties":{"a":{"type":"integer","minimum":10,"maximum":2}}}"#;
        const ITEMS: &str = r#"{"type":"object","properties":{"a":{"type":"array","minItems":10,"maxItems":2,"items":{"type":"string"}}}}"#;
        let tag = |schema: &str| {
            format!(
                r#"{{"format":{{"type":"triggered_tags","triggers":["<call>"],"tags":[{{"begin":"<call>f","content":{{"type":"json_schema","json_schema":{schema}}},"end":"</call>"}}]}}}}"#
            )
        };
        for backend in [Auto, Pinned(StructuredOutputBackend::Xgrammar)] {
            let support = StructuredOutputsSupport::from(backend);
            for (schema, pair) in [
                (MINIMUM, "minimum 10 above maximum 2"),
                (ITEMS, "minItems 10 above maxItems 2"),
            ] {
                let refused = refuse_unenforceable_constraint(
                    Some(ConstraintRef::JsonSchema(schema)),
                    support,
                )
                .expect_err("refused");
                assert!(
                    refused.contains(&format!("sets {pair} at `/properties/a`, bounds")),
                    "{backend:?}: {refused}"
                );
                let tag = tag(schema);
                let refused = refuse_unenforceable_constraint(
                    Some(ConstraintRef::StructuralTag(&tag)),
                    support,
                )
                .expect_err("refused");
                assert!(
                    refused.contains(&format!(
                        "sets {pair} at `/format/tags/0/content/json_schema/properties/a` \
                         (inside the tag that begins `<call>f`)"
                    )),
                    "{backend:?}: {refused}"
                );
            }
            let meeting = r#"{"type":"integer","minimum":2,"maximum":2}"#;
            assert_eq!(
                refuse_unenforceable_constraint(Some(ConstraintRef::JsonSchema(meeting)), support),
                Ok(()),
                "{backend:?}"
            );
        }
        for schema in [MINIMUM, ITEMS] {
            let support = StructuredOutputsSupport::from(Pinned(StructuredOutputBackend::Guidance));
            assert_eq!(
                refuse_unenforceable_constraint(Some(ConstraintRef::JsonSchema(schema)), support),
                Ok(())
            );
            let support = StructuredOutputsSupport::from(Other);
            let tag = tag(schema);
            for constraint in [
                ConstraintRef::JsonSchema(schema),
                ConstraintRef::StructuralTag(&tag),
            ] {
                assert_eq!(
                    refuse_unenforceable_constraint(Some(constraint), support),
                    Ok(()),
                    "{constraint:?}"
                );
            }
        }
    }

    #[test]
    fn an_answer_tag_goes_as_its_schema_only_where_the_backend_takes_no_such_tag() {
        use engine_zmq_client::protocol::vllm::structured_outputs::StructuredOutputBackend::{
            Guidance, LmFormatEnforcer, Outlines, Xgrammar,
        };

        use crate::test_support::{answer_tag, call_tag, ANSWER_SCHEMA};

        let schema_and_no_tag = ConstraintKinds {
            structural_tag: false,
            ..ConstraintKinds::ALL
        };
        let no_schema = ConstraintKinds {
            json_schema: false,
            ..ConstraintKinds::ALL
        };
        let tag = answer_tag();
        let sent = |tag: &str, support: StructuredOutputsSupport| {
            answer_schema_in_place_of_tag(Some(ConstraintRef::StructuralTag(tag)), support)
        };
        for support in [
            Pinned(Guidance).into(),
            Pinned(Outlines).into(),
            Pinned(LmFormatEnforcer).into(),
            StructuredOutputsSupport::new(Pinned(Xgrammar), schema_and_no_tag),
            StructuredOutputsSupport::new(Other, schema_and_no_tag),
        ] {
            assert_eq!(
                sent(&tag, support).as_deref(),
                Some(ANSWER_SCHEMA),
                "{support:?}"
            );
        }
        for support in [
            Auto.into(),
            Pinned(Xgrammar).into(),
            Other.into(),
            Disabled.into(),
            StructuredOutputsSupport::new(Pinned(Guidance), no_schema),
        ] {
            assert_eq!(sent(&tag, support), None, "{support:?}");
        }
        let guidance: StructuredOutputsSupport = Pinned(Guidance).into();
        let bound = r#","max_whitespace_cnt":32"#;
        let styled = tag.replace(bound, r#","style":"qwen_xml""#);
        let excluding = tag.replace(bound, r#","excludes":["</answer>"]"#);
        for more_than_the_schema in [call_tag(), styled, excluding] {
            assert_eq!(
                sent(&more_than_the_schema, guidance),
                None,
                "{more_than_the_schema}"
            );
        }
        let schema = Some(ConstraintRef::JsonSchema(ANSWER_SCHEMA));
        assert_eq!(answer_schema_in_place_of_tag(schema, guidance), None);
    }

    #[test]
    fn an_unconfigured_connection_keeps_its_wires_old_behaviour() {
        use crate::{client::default_structured_outputs_support, ZmqDialect};
        assert_eq!(
            default_structured_outputs_support(ZmqDialect::Vllm),
            StructuredOutputsSupport::default()
        );
        for dialect in [ZmqDialect::Sglang, ZmqDialect::TokenSpeed] {
            let support = default_structured_outputs_support(dialect);
            assert_eq!(
                support,
                StructuredOutputsSupport::from(Other),
                "{dialect:?}"
            );
            assert_eq!(
                refuse_unenforceable_constraint(
                    Some(ConstraintRef::JsonSchema(MULTIPLE_OF)),
                    support
                ),
                Ok(()),
                "{dialect:?}"
            );
        }
    }

    #[test]
    fn the_stamp_is_the_pinned_backend_or_the_default() {
        assert_eq!(
            Pinned(StructuredOutputBackend::Guidance).backend(),
            StructuredOutputBackend::Guidance
        );
        for config in [Auto, Other, Disabled] {
            assert_eq!(
                config.backend(),
                StructuredOutputBackend::Xgrammar,
                "{config:?}"
            );
        }
        assert_eq!(StructuredOutputsBackendConfig::default(), Auto);
        assert_eq!(
            StructuredOutputsSupport::default(),
            StructuredOutputsSupport::new(Auto, ConstraintKinds::ALL)
        );
    }

    #[test]
    fn the_refusal_prints_the_tags_around_a_schema() {
        let feature = XgrammarUnsupportedFeature {
            keyword: Cow::Borrowed("multipleOf"),
            pointer: "/properties/n".to_string(),
            openers: vec!["<outer>\n".to_string(), "<inner>".to_string()],
        };
        let message = xgrammar_cannot_enforce("The JSON schema constraint", &feature);
        assert!(
            message.contains(
                "`multipleOf` at `/properties/n` (inside the tags that begin `<outer>\\n` then \
                 `<inner>`)"
            ),
            "{message}"
        );
    }
}
