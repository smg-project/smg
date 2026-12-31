use std::{borrow::Cow, fmt, sync::Arc};

use engine_zmq_client::protocol::vllm::structured_outputs::xgrammar_refusal_in_text;
use openai_protocol::{
    chat::ChatCompletionRequest,
    common::{ResponseFormat, Tool, ToolChoice, ToolChoiceValue, ToolReference},
    messages::{CreateMessageRequest, ToolChoice as MessagesToolChoice},
    profile::ProviderProfile,
    worker::{ConstrainedDecoding, GrammarStart as WorkerGrammarStart},
};
use serde_json::{json, Value};
use smg_worker::identity::basic::{Worker, WorkerType};
use symphony::{
    grammar::{GrammarStart, Options},
    Format, Grammar, GrammarBackend, OutputAnswer, OutputChoice, Spelling, Turn, Unspelled,
    Whitespace,
};
use tracing::debug;

use super::{
    names::{reading, ByAlias, Reading},
    template::Templates,
    SymphonyError,
};
use crate::routers::grpc::{
    common::stages::helpers::TagForStart,
    spec::{scans_for_tool_calls_for, ChatResponseSpec},
    utils::{
        ForcedCallKey, ForcedCalls, KeptCall, ModelNames, Names, TagBackend, TagVocabulary,
        WorkerDecoding,
    },
};

fn answer_schema(response_format: Option<&ResponseFormat>) -> Option<Cow<'_, Value>> {
    match response_format? {
        ResponseFormat::JsonObject => Some(Cow::Owned(json!({"type": "object"}))),
        ResponseFormat::JsonSchema { json_schema } => Some(Cow::Borrowed(&json_schema.schema)),
        ResponseFormat::Text | ResponseFormat::StructuralTag { .. } => None,
    }
}

fn grammar_backend_from(backend: TagBackend) -> GrammarBackend {
    match backend {
        TagBackend::Xgrammar => GrammarBackend::Xgrammar,
        TagBackend::Llguidance => GrammarBackend::Llguidance,
        TagBackend::Outlines => GrammarBackend::Outlines,
    }
}

fn structural_tag(
    grammar: Grammar,
    backend: TagBackend,
    vocabulary: TagVocabulary,
) -> Result<ToolConstraint, Unspelled> {
    grammar
        .spelled(grammar_backend_from(backend), vocabulary)
        .map(|spelling| match spelling {
            Spelling::StructuralTag(text) => ToolConstraint::StructuralTag(text),
            Spelling::JsonSchema(text) => ToolConstraint::JsonSchema(text),
        })
}

/// A compiled template must constrain its own syntax. A built-in table can use the request's JSON
/// schema when its structural tag has no spelling.
fn unspelled_tag(
    unspelled: Unspelled,
    compiled: bool,
    model: &str,
    asked: &str,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    if compiled {
        Err(SymphonyError::Constraint(format!(
            "model '{model}' reads its output with its response template, whose structural tag \
             for {asked} the {} grammar backend has no spelling of",
            unspelled.backend
        )))
    } else {
        Ok(None)
    }
}

pub(super) fn tagged(
    grammar: Option<Grammar>,
    backend: TagBackend,
    vocabulary: TagVocabulary,
    compiled: bool,
    model: &str,
    asked: &str,
    continues: bool,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    match grammar {
        Some(_) if compiled && continues => Err(SymphonyError::Constraint(format!(
            "model '{model}' constrains {asked} from the start of a new assistant message, as its \
             response template writes one, so it cannot continue the assistant's message"
        ))),
        Some(grammar) => match structural_tag(grammar, backend, vocabulary) {
            Ok(constraint) => Ok(Some(constraint)),
            Err(unspelled) => unspelled_tag(unspelled, compiled, model, asked),
        },
        None if compiled => Err(SymphonyError::Constraint(format!(
            "model '{model}' reads its output with its response template, whose table has no \
             structural tag for {asked}"
        ))),
        None => Ok(None),
    }
}

/// The tag of a forced call to one of `tools`, at most one when `one_call`, with
/// `reasoning_open` when the prompt leaves the model inside its thought and `thought_closed` when
/// it closed the thought itself and wrote the template's text after it, in the `vocabulary` the
/// worker's grammar compiler takes ([`tagged`]). A registry table's tag that opens with free
/// text, the prefix an open thought takes on workers that name no one start for the grammar
/// ([`opens_with_free_text`]), comes marked ([`Prepared::OpensWithFreeText`]): text that owes
/// nothing at its end does not hold the model to the call, so preparation gives the call's
/// JSON schema in the tag's place where that schema can be built ([`Prepared::held_by`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the table, the request's ask, where the prompt and the engine leave the model, \
              the vocabulary its compiler takes"
)]
fn calls_tag(
    format: &Format,
    compiled: bool,
    model: &str,
    tools: &[Tool],
    one_call: bool,
    reasoning_open: bool,
    model_opens_thought: bool,
    thought_closed: bool,
    start: GrammarStart,
    backend: TagBackend,
    vocabulary: TagVocabulary,
    continues: bool,
) -> PreparedConstraint {
    let options = Options {
        at_least_one: true,
        reasoning_open,
        thought_closed,
        one_call,
        start,
    };
    let grammar = if model_opens_thought {
        format.grammar_opening_the_thought(tools, options)
    } else {
        format.grammar_for(tools, options)
    };
    forced_tag(
        grammar,
        compiled,
        model,
        backend,
        vocabulary,
        continues,
        start == GrammarStart::FirstToken,
    )
}

fn forced_tag(
    grammar: Option<Grammar>,
    compiled: bool,
    model: &str,
    backend: TagBackend,
    vocabulary: TagVocabulary,
    continues: bool,
    first_token: bool,
) -> PreparedConstraint {
    // The response template's table keeps its tag unmarked: it has no other syntax the older
    // registry could constrain and the table still read ([`tagged`]).
    let free = !compiled && grammar.as_ref().is_some_and(opens_with_free_text);
    let tag = tagged(
        grammar,
        backend,
        vocabulary,
        compiled,
        model,
        "a forced tool choice",
        continues,
    )?;
    Ok(match tag {
        Some(constraint) if free => Prepared::OpensWithFreeText {
            constraint,
            first_token,
        },
        Some(constraint) => Prepared::Constraint {
            constraint,
            first_token,
            table: true,
        },
        None => Prepared::None,
    })
}

/// Whether `grammar` opens with free text, which owes nothing at its end: a tag that begins so
/// does not hold the model to what follows it.
fn opens_with_free_text(grammar: &Grammar) -> bool {
    match grammar {
        Grammar::AnyText { .. } => true,
        Grammar::Sequence(elements) => elements.first().is_some_and(opens_with_free_text),
        _ => false,
    }
}

/// Whether `grammar` admits the bare JSON schema with no mandatory framing before it (for example
/// MiniMax M3's optional thought before the schema).
fn allows_bare_json(grammar: &Grammar) -> bool {
    match grammar {
        Grammar::JsonSchema { .. } => true,
        Grammar::Optional(inner) => allows_bare_json(inner),
        Grammar::Sequence(elements) => match elements.split_last() {
            Some((last, lead)) => {
                lead.iter().all(|e| matches!(e, Grammar::Optional(_))) && allows_bare_json(last)
            }
            None => false,
        },
        Grammar::Or(branches) => branches.iter().any(allows_bare_json),
        _ => false,
    }
}

/// Preparation lifts the tools' `$defs` to the schema's root, so a reference to anything else
/// points nowhere or at another value; a schema that loses a target is not sent in a tag's place.
pub(crate) fn keeps_references(schema: &ToolConstraint, tools: &[Tool]) -> bool {
    let ToolConstraint::JsonSchema(schema) = schema else {
        return true;
    };
    let mut references = tools
        .iter()
        .flat_map(|tool| references_in(tool.function.parameters_schema()))
        .peekable();
    if references.peek().is_none() {
        return true;
    }
    let Ok(schema) = serde_json::from_str::<Value>(schema) else {
        return false;
    };
    references.all(|reference| {
        reference.is_some_and(|(pointer, target)| schema.pointer(pointer) == Some(target))
    })
}

/// Values of `const`, `enum`, `default` and `examples` are data, not references; members of
/// `properties`, `$defs` and the like are schemas under their own names, and any other keyword is
/// followed.
fn references_in(schema: &Value) -> Vec<Option<(&str, &Value)>> {
    let mut found = Vec::new();
    let mut pending = vec![(schema, false)];
    while let Some((value, named)) = pending.pop() {
        match value {
            Value::Object(members) if named => {
                pending.extend(members.values().map(|member| (member, false)));
            }
            Value::Object(members) => {
                for (key, member) in members {
                    match (key.as_str(), member) {
                        ("$ref" | "$dynamicRef" | "$recursiveRef", Value::String(reference)) => {
                            found.push(reference.strip_prefix('#').and_then(|pointer| {
                                schema.pointer(pointer).map(|target| (pointer, target))
                            }));
                        }
                        ("const" | "enum" | "default" | "examples", _) => {}
                        (
                            "properties" | "patternProperties" | "$defs" | "definitions"
                            | "dependentSchemas" | "dependencies",
                            _,
                        ) => pending.push((member, true)),
                        _ => pending.push((member, false)),
                    }
                }
            }
            Value::Array(items) => pending.extend(items.iter().map(|item| (item, false))),
            _ => {}
        }
    }
    let target = |reference: &Option<(&str, &Value)>| {
        reference.map(|(_, target)| std::ptr::from_ref(target))
    };
    found.sort_unstable_by_key(target);
    found.dedup_by_key(|reference| target(reference));
    found
}

/// The tag of a JSON answer following `schema`, with `reasoning_open` when the prompt leaves the
/// model inside its thought ([`Format::answer_grammar`]): the answer written where the table
/// reads one, which the engine's own schema constraint is not for a table whose answer is a
/// message (the bare JSON lands outside every message and the table drops it), nor with the
/// thought open for an engine that runs the grammar from the first token (the JSON lands inside
/// the thought), nor for a table that admits a thought before its answer. A registry table whose
/// tag is the schema alone, the engine's own constraint, leaves it to the engine as before, and
/// so does one with no tag, or a prompt that `continues` the assistant's message, since the tag
/// writes a turn from its start; one that bounds the answer's whitespace
/// ([`Format::bounds_answer_whitespace`]) takes the tag for the schema alone as well, since the
/// bound is written on the schema's node of a tag and the engine's own constraint carries none.
/// The template's table takes its tag either way and refuses what it cannot constrain
/// ([`tagged`]). `vocabulary` is the one the worker's grammar compiler takes. With
/// `answer_opened`, the prompt opened the answer itself and the tag is the schema and the
/// answer's end alone, whatever `start` ([`Format::opened_answer_grammar`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the table, the request's ask, where the prompt and the engine leave the model, \
              the vocabulary its compiler takes"
)]
fn answer_tag(
    format: &Format,
    compiled: bool,
    model: &str,
    schema: &Arc<Value>,
    reasoning_open: bool,
    model_opens_thought: bool,
    answer_opened: bool,
    start: GrammarStart,
    backend: TagBackend,
    vocabulary: TagVocabulary,
    continues: bool,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    let grammar = if answer_opened {
        format.opened_answer_grammar(schema)
    } else if model_opens_thought {
        format.answer_grammar_opening_the_thought(schema, start)
    } else {
        format.answer_grammar_for(schema, reasoning_open, start)
    };
    // The schema alone is the engine's own constraint only with its whitespace free: a bound is
    // written on the schema's node of a tag, and the engine's schema constraint carries none.
    let engines_own = matches!(
        grammar,
        Some(Grammar::JsonSchema {
            whitespace: Whitespace::Free,
            ..
        })
    );
    if !compiled && (continues || engines_own) {
        return Ok(None);
    }
    if let Some(grammar) = grammar {
        if compiled && continues {
            return Err(SymphonyError::Constraint(format!(
                "model '{model}' constrains a JSON answer from the start of a new assistant \
                 message, as its response template writes one, so it cannot continue the \
                 assistant's message"
            )));
        }
        let bare_ok = !compiled && !reasoning_open && allows_bare_json(&grammar);
        return match structural_tag(grammar, backend, vocabulary) {
            Ok(constraint) => Ok(Some(constraint)),
            Err(_) if bare_ok => Ok(None),
            Err(unspelled) => Err(SymphonyError::Constraint(format!(
                "model '{model}' requires framing around its JSON answer, which the {} grammar \
                 backend has no spelling of",
                unspelled.backend
            ))),
        };
    }
    tagged(
        None,
        backend,
        vocabulary,
        compiled,
        model,
        "a JSON answer",
        continues,
    )
}

pub(crate) fn grammar_start_from(start: WorkerGrammarStart) -> GrammarStart {
    match start {
        WorkerGrammarStart::AfterReasoning => GrammarStart::AfterReasoning,
        WorkerGrammarStart::FirstToken => GrammarStart::FirstToken,
        WorkerGrammarStart::Unknown => GrammarStart::Unknown,
    }
}

/// This walk scans every worker, so the registry's membership snapshot keeps its answer and a
/// request runs it only when none is kept, the first after a membership change.
pub(crate) fn grammar_start_of(workers: &[Arc<dyn Worker>]) -> GrammarStart {
    let mut starts = workers
        .iter()
        .filter(|worker| generates(worker.as_ref()))
        .map(|worker| worker.metadata().decoding.start);
    let Some(first) = starts.next() else {
        return GrammarStart::Unknown;
    };
    let starts: Vec<_> = std::iter::once(first).chain(starts).collect();
    if starts.iter().all(|start| *start == first) {
        grammar_start_from(first)
    } else if starts.contains(&WorkerGrammarStart::FirstToken) {
        // An engine that starts at the first token beside one that does not: no one tag fits both.
        GrammarStart::Either
    } else {
        // After the reasoning parser beside not saying: the unknown start's tags fit both.
        GrammarStart::Unknown
    }
}

/// `worker` generates tokens a grammar constrains: a prefill or encode worker does not (the roles
/// that do are allow-listed, so a role added later is left out until it is named).
fn generates(worker: &dyn Worker) -> bool {
    matches!(
        worker.worker_type(),
        WorkerType::Regular | WorkerType::Decode
    )
}

/// The older vocabulary wins when any generating worker advertises it, since every compiler takes
/// that spelling and that worker may be the one selected.
pub(crate) fn vocabulary_of(workers: &[Arc<dyn Worker>]) -> TagVocabulary {
    let older = workers
        .iter()
        .filter(|worker| generates(worker.as_ref()))
        .any(|worker| worker.metadata().decoding.vocabulary == TagVocabulary::Older);
    if older {
        TagVocabulary::Older
    } else {
        TagVocabulary::Current
    }
}

/// A non-xgrammar backend wins when any constraint-receiving worker (including PD prefill) runs it,
/// so preparation never emits a structural tag that worker cannot compile.
#[cfg(test)]
pub(crate) fn backend_of(workers: &[Arc<dyn Worker>]) -> TagBackend {
    smg_worker::registry::tag_backend_of(workers)
}

#[derive(Clone, Copy)]
pub(crate) enum Asks<'a> {
    Chat(&'a ChatCompletionRequest),
    Messages {
        request: &'a CreateMessageRequest,
        continues: bool,
        /// The route takes the tools out of a request it still owns, so the request's own `tools`
        /// field reads `None` past the route; this records whether it declared any.
        has_tools: bool,
        shared_tools: Option<&'a Arc<[Tool]>>,
    },
}

impl<'a> Asks<'a> {
    #[cfg(test)]
    pub(crate) fn for_messages(request: &'a CreateMessageRequest, continues: bool) -> Self {
        Self::Messages {
            request,
            continues,
            has_tools: request.tools.is_some(),
            shared_tools: None,
        }
    }

    fn shared_tools(self) -> Option<&'a Arc<[Tool]>> {
        match self {
            Self::Chat(request) => request.tools.as_ref(),
            Self::Messages { shared_tools, .. } => shared_tools,
        }
    }

    pub(crate) fn model(self) -> &'a str {
        match self {
            Self::Chat(request) => &request.model,
            Self::Messages { request, .. } => &request.model,
        }
    }

    pub(super) fn continues(self) -> bool {
        match self {
            Self::Chat(request) => request.continues_final_assistant(),
            Self::Messages { continues, .. } => continues,
        }
    }

    pub(super) fn history_tool_calls_count(self) -> usize {
        match self {
            Self::Chat(request) => request.history_tool_calls_count(),
            Self::Messages { request, .. } => request.history_tool_calls_count(),
        }
    }

    pub(crate) fn constrains_outside_the_format(self) -> bool {
        match self {
            Self::Chat(request) => request.regex.is_some() || request.ebnf.is_some(),
            Self::Messages { .. } => false,
        }
    }

    /// A template's format stands around a request's own structural tag, so a compiled table does
    /// not refuse it as it refuses a `regex` or an `ebnf`.
    pub(super) fn own_structural_tag(self) -> bool {
        match self {
            Self::Chat(request) => matches!(
                request.response_format,
                Some(ResponseFormat::StructuralTag { .. })
            ),
            Self::Messages { .. } => false,
        }
    }

    /// Whether the request carries a non-JSON client constraint (`structural_tag`, `regex`, or
    /// `ebnf`) that `set_aside_for` preserves over a forced-call JSON-schema fallback.
    pub(crate) fn client_overrides_forced_schema(self) -> bool {
        self.own_structural_tag() || self.constrains_outside_the_format()
    }

    pub(super) fn answer_schema(self) -> Option<Cow<'a, Value>> {
        match self {
            Self::Chat(request) => answer_schema(request.response_format.as_ref()),
            Self::Messages { request, .. } => request.output_schema().map(Cow::Borrowed),
        }
    }

    pub(crate) fn untabled_answer_schema(self, tools: &[Tool]) -> Option<Cow<'a, Value>> {
        match self {
            Self::Chat(_) => None,
            Self::Messages { .. } if self.forced_call(tools).is_some() => None,
            Self::Messages { request, .. } => request.output_schema().map(Cow::Borrowed),
        }
    }

    fn forced_call(self, tools: &[Tool]) -> Option<bool> {
        if tools.is_empty() {
            return None;
        }
        match self {
            Self::Chat(request) => {
                let choice = request.tool_choice.as_ref()?;
                choice.forces_call().then(|| {
                    matches!(choice, ToolChoice::Function { .. })
                        || request.disables_parallel_tool_calls()
                })
            }
            Self::Messages { request, .. } => match &request.tool_choice {
                Some(MessagesToolChoice::Tool { name, .. }) => tools
                    .iter()
                    .any(|tool| tool.function.name == *name)
                    .then_some(true),
                Some(choice @ MessagesToolChoice::Any { .. }) => {
                    Some(choice.disables_parallel_tool_use())
                }
                _ => None,
            },
        }
    }

    fn auto_calls(self, tools: &[Tool]) -> Option<bool> {
        if tools.is_empty() || self.continues() {
            return None;
        }
        match self {
            Self::Chat(request) => {
                let forbids = matches!(
                    request.tool_choice,
                    Some(ToolChoice::Value(ToolChoiceValue::None))
                );
                let own = self.answer_schema().is_some()
                    || self.constrains_outside_the_format()
                    || self.own_structural_tag();
                (!forbids && !own).then(|| request.disables_parallel_tool_calls())
            }
            Self::Messages { request, .. } => match &request.tool_choice {
                None => Some(false),
                Some(MessagesToolChoice::Auto {
                    disable_parallel_tool_use,
                }) => Some(*disable_parallel_tool_use == Some(true)),
                Some(
                    MessagesToolChoice::None
                    | MessagesToolChoice::Any { .. }
                    | MessagesToolChoice::Tool { .. },
                ) => None,
            },
        }
    }

    pub(crate) fn may_call_a_strict_tool(self, declared: &[Tool]) -> bool {
        callable(self.choice().as_deref(), declared)
            .iter()
            .any(|tool| tool.function.strict == Some(true))
    }

    pub(crate) fn choice(self) -> Option<Cow<'a, ToolChoice>> {
        match self {
            Self::Chat(request) => request.tool_choice.as_ref().map(Cow::Borrowed),
            Self::Messages { request, .. } => request
                .tool_choice
                .as_ref()
                .map(|choice| Cow::Owned(ToolChoice::from(choice))),
        }
    }

    /// Whether the request lets the model make calls in parallel.
    fn parallel(self) -> bool {
        match self {
            Self::Chat(request) => !request.disables_parallel_tool_calls(),
            Self::Messages { request, .. } => !request.disables_parallel_tool_use(),
        }
    }

    fn answer<'s>(self, schema: Option<&'s Value>) -> Option<OutputAnswer<'s>>
    where
        'a: 's,
    {
        let answer = schema.map(OutputAnswer::Json);
        match self {
            Self::Chat(request) => answer
                .or_else(|| request.regex.as_deref().map(OutputAnswer::Regex))
                .or_else(|| request.ebnf.as_deref().map(OutputAnswer::Ebnf)),
            Self::Messages { .. } => answer,
        }
    }

    pub(super) fn no_calls_for(self, provider: ProviderProfile, table_reads: bool) -> bool {
        match self {
            Self::Chat(request) => !scans_for_tool_calls_for(request, provider, table_reads),
            Self::Messages { has_tools, .. } => !has_tools,
        }
    }

    /// The table keeps its calls, so a call the model writes anyway is read whole and the reader
    /// drops it.
    pub(super) fn forbids_for(self, provider: ProviderProfile, table_reads: bool) -> Forbids {
        let choice = self.choice();
        let forbids = match choice.as_deref() {
            None | Some(ToolChoice::Value(ToolChoiceValue::Auto)) => return Forbids::Nothing,
            Some(ToolChoice::Value(ToolChoiceValue::None)) => Forbids::Every,
            Some(ToolChoice::Value(ToolChoiceValue::Required)) => Forbids::Undeclared,
            Some(ToolChoice::Function { function, .. }) => {
                Forbids::AllBut([function.name.clone()].into())
            }
            Some(ToolChoice::AllowedTools { tools, .. }) => Forbids::AllBut(
                tools
                    .iter()
                    .filter_map(ToolReference::function_name)
                    .map(str::to_owned)
                    .collect(),
            ),
        };
        let scanned = match self {
            Self::Chat(request) => scans_for_tool_calls_for(request, provider, table_reads),
            Self::Messages { has_tools, .. } => has_tools,
        };
        if scanned {
            forbids
        } else {
            Forbids::Nothing
        }
    }

    pub(crate) fn no_reasoning(self) -> bool {
        match self {
            Self::Chat(request) => !request.separate_reasoning,
            Self::Messages { .. } => false,
        }
    }

    /// The engine keeps sampling past end-of-turn and the stop decoder does not stop on it, so the
    /// output carries an unconstrained tail after the answer.
    pub(crate) fn past_the_end(self) -> bool {
        match self {
            Self::Chat(request) => request.ignore_eos,
            Self::Messages { .. } => false,
        }
    }

    pub(super) fn json_answer(self) -> bool {
        match self {
            Self::Chat(request) => ChatResponseSpec::json_mode_of(request),
            Self::Messages { request, .. } => request.output_schema().is_some(),
        }
    }

    pub(crate) fn answers_in_json(self, tools: &[Tool]) -> bool {
        self.json_answer() && self.forced_call(tools).is_none() && !self.continues()
    }

    pub(crate) fn owes_a_call(self, tools: &[Tool]) -> bool {
        self.forced_call(tools).is_some() && !self.continues()
    }
}

pub(super) fn callable<'t>(choice: Option<&ToolChoice>, declared: &'t [Tool]) -> Cow<'t, [Tool]> {
    match choice {
        Some(ToolChoice::Value(ToolChoiceValue::None)) => Cow::Borrowed(&[]),
        Some(choice) => choice
            .narrow_tools(declared)
            .map_or(Cow::Borrowed(declared), Cow::Owned),
        None => Cow::Borrowed(declared),
    }
}

/// `auto` narrows and forbids nothing: a call to a function the request did not declare goes out
/// under it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Forbids {
    Nothing,
    Every,
    Undeclared,
    AllBut(Arc<[String]>),
}

impl Forbids {
    pub(super) fn call_to(&self, function: &str, declared: bool) -> bool {
        match self {
            Self::Nothing => false,
            Self::Every => true,
            Self::Undeclared => !declared,
            Self::AllBut(named) => !declared || !named.iter().any(|name| name == function),
        }
    }

    pub(super) fn over(&self, declared: &[Tool]) -> Self {
        match self {
            Self::Undeclared | Self::AllBut(_) if declared.is_empty() => Self::Every,
            forbids => forbids.clone(),
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "the table, the request's ask, where the prompt and the engines leave the model"
)]
pub(crate) fn constraint(
    names: &ModelNames<'_>,
    asks: Asks<'_>,
    tools: &[Tool],
    reasoning_open: bool,
    thought_closed: bool,
    start: GrammarStart,
    vocabulary: TagVocabulary,
    templates: &Templates,
) -> PreparedConstraint {
    use crate::routers::grpc::utils::forced_calls;

    constraint_for(
        &reading(names, asks.model(), templates)?,
        asks,
        tools,
        forced_calls(tools).as_deref(),
        reasoning_open,
        false,
        thought_closed,
        false,
        start,
        TagBackend::Xgrammar,
        vocabulary,
    )
}

/// What the table gives a request's forced or required call to one of `tools`, or a chat request's
/// JSON `response_format`, with `reasoning_open` when the prompt leaves the model inside its
/// thought, over the table decision already read for the request (`read`, which preparation reads
/// once for the replay, the constraint and the decoder's special tokens,
/// `regular::stages::reading::prepare`): the call's structural tag, built for `start`, where the
/// model's workers start the grammar together ([`calls_tag`], [`grammar_start_of`]), in the
/// `vocabulary` they take together ([`vocabulary_of`]); the answer's as it derives for the selected
/// worker's own start and vocabulary ([`Prepared::Answer`], [`AnswerTag`]), since a pool whose
/// workers start the grammar at different places has no one answer tag that fits them all.
/// [`Prepared::None`] when the request asks for neither or the table has no call tag. A forced
/// call can use its JSON schema in that case. A call's tag
/// that opens with free text comes marked ([`Prepared::OpensWithFreeText`]). An error refuses
/// the request: the response template's table cannot constrain the call it is asked (the answer's
/// refusal comes with the derivation), or a chat request's `regex` or `ebnf` constraint would
/// apply outside its format. `thought_closed` says the prompt closed the thought itself and wrote
/// the template's text after it, which the calls' tag then owes nothing of; where the template
/// writes nothing after the close, the thought is over and a JSON answer is asked as after it
/// ([`AnswerTag::for_start`]). `kept` is what the prepared set of `tools` keeps for its forced
/// calls, handed down by the preparation that found or kept that very list ([`ForcedCalls`]): a
/// forced call reads its tag there where a request of the same parts built it before, and adds
/// the one it builds. The tests ask through `constraint`, which reads the decision first and
/// finds the set by its tools. `answer_opened` says the prompt opened the answer itself
/// ([`Format::answer_opened`]): a JSON answer then owes the schema and the answer's end alone,
/// from the first token on every worker, and a forced call's tag starts inside that answer
/// ([`Format::opened_call_grammar`]), from the first token on every worker as well; a table with
/// no tag from inside its answer keeps the tag of the turn.
#[expect(
    clippy::too_many_arguments,
    reason = "the ask, the tools and their kept set, where prompt and engines leave the model"
)]
pub(crate) fn constraint_for(
    read: &Reading,
    asks: Asks<'_>,
    tools: &[Tool],
    kept: Option<&ForcedCalls>,
    reasoning_open: bool,
    model_opens_thought: bool,
    thought_closed: bool,
    answer_opened: bool,
    start: GrammarStart,
    backend: TagBackend,
    vocabulary: TagVocabulary,
) -> PreparedConstraint {
    let Reading(format, compiled) = read;
    let (format, compiled) = (Arc::clone(format), *compiled);
    if compiled && asks.constrains_outside_the_format() {
        return Err(SymphonyError::Constraint(format!(
            "model '{}' writes its output in the format its response template declares, and a \
             regex or ebnf constraint would apply outside it",
            asks.model()
        )));
    }
    let continues = asks.continues();
    if let Some(one_call) = asks.forced_call(tools) {
        let share_tools = || -> Arc<[Tool]> {
            asks.shared_tools()
                .filter(|arc| std::ptr::eq(tools, &***arc))
                .map_or_else(|| Arc::from(tools), Arc::clone)
        };
        let compiled_tag = |starts_opened: bool| {
            Arc::new(CompiledCallTag {
                format: Arc::clone(&format),
                model: asks.model().to_string(),
                tools: share_tools(),
                one_call,
                reasoning_open,
                model_opens_thought,
                thought_closed,
                answer_opened,
                starts_opened,
                continues,
            })
        };
        if compiled && start == GrammarStart::Either {
            if continues {
                return Err(SymphonyError::Constraint(format!(
                    "model '{}' constrains a forced tool choice from the start of a new assistant \
                     message, as its response template writes one, so it cannot continue the \
                     assistant's message",
                    asks.model()
                )));
            }
            let starts_opened =
                answer_opened && format.opened_call_grammar(tools, one_call).is_some();
            return Ok(Prepared::CompiledCall {
                constraint: None,
                prepared_start: start,
                first_token: false,
                call: compiled_tag(starts_opened),
            });
        }
        // Compiled response-template calls spell for xgrammar at preparation so one non-xgrammar
        // worker in a mixed pool does not break xgrammar selections; worker_constraint derives
        // for the selected worker's start and refuses non-xgrammar workers after selection.
        let spell_backend = if compiled {
            TagBackend::Xgrammar
        } else {
            backend
        };
        let wrap_compiled =
            |built: Prepared, p_start: GrammarStart, starts_opened: bool| -> Prepared {
                if !compiled {
                    return built;
                }
                match built {
                    Prepared::Constraint {
                        constraint,
                        first_token,
                        ..
                    } => Prepared::CompiledCall {
                        constraint: Some(constraint),
                        prepared_start: p_start,
                        first_token,
                        call: compiled_tag(starts_opened),
                    },
                    other => other,
                }
            };
        let key_of = |answer_opened: bool| ForcedCallKey {
            table: Arc::downgrade(&format),
            compiled,
            one_call,
            reasoning_open,
            model_opens_thought,
            thought_closed,
            start,
            backend: spell_backend,
            vocabulary,
            continues,
            answer_opened,
        };
        if answer_opened {
            let key = key_of(true);
            if let Some(call) = kept.and_then(|calls| calls.get(&key)) {
                return Ok(wrap_compiled(
                    Prepared::of_kept(call, GrammarStart::FirstToken),
                    GrammarStart::FirstToken,
                    true,
                ));
            }
            if let Some(grammar) = format.opened_call_grammar(tools, one_call) {
                let built = forced_tag(
                    Some(grammar),
                    compiled,
                    asks.model(),
                    spell_backend,
                    vocabulary,
                    continues,
                    true,
                )?;
                if let (Some(calls), Some(call)) = (kept, built.to_keep()) {
                    calls.keep(key, call);
                }
                return Ok(wrap_compiled(built, GrammarStart::FirstToken, true));
            }
        }
        let kept = kept.map(|calls| (calls, key_of(false)));
        if let Some(call) = kept.as_ref().and_then(|(calls, key)| calls.get(key)) {
            return Ok(wrap_compiled(Prepared::of_kept(call, start), start, false));
        }
        let built = calls_tag(
            &format,
            compiled,
            asks.model(),
            tools,
            one_call,
            reasoning_open,
            model_opens_thought,
            thought_closed,
            start,
            spell_backend,
            vocabulary,
            continues,
        )?;
        // The set is asked first: a request handed no set copies no tag. One handed a set copies
        // its tag before `keep` reads the room, also where a weight bound then refuses it.
        if let Some((calls, key)) = kept {
            if let Some(call) = built.to_keep() {
                calls.keep(key, call);
            }
        }
        return Ok(wrap_compiled(built, start, false));
    }
    Ok(match asks.answer_schema() {
        Some(schema) => {
            // This reads the first arm of `Format::thought_closed`, which keeps its tag; the rule
            // is for the other arm alone, and an arm added there must be weighed here.
            let past_the_thought = thought_closed
                && !matches!(
                    format.layout().and_then(|layout| layout.thought.as_ref()),
                    Some(thought) if !thought.after.is_empty()
                );
            Prepared::Answer(Arc::new(AnswerTag {
                format,
                compiled,
                model: asks.model().to_string(),
                schema: Arc::new(schema.into_owned()),
                reasoning_open,
                model_opens_thought,
                past_the_thought,
                answer_opened,
                continues,
            }))
        }
        None => Prepared::None,
    })
}

/// The tag of the calls a request's model may make under `auto`, for a worker whose engine takes
/// a grammar on every turn ([`ConstrainedDecoding::Always`]) or for a strict tool: the table's
/// grammar for the callable `tools`, at most one call when parallel calls are off, with
/// `reasoning_open` when the prompt leaves the model inside its thought. No call is owed, so none
/// is refused: `Ok(None)` when no table reads the response ([`reading`]), the request takes no tag
/// for its calls ([`Asks::auto_calls`]), or [`auto_tag`] has none. A thought and an answer alone
/// are not constrained today. `thought_closed` as for [`constraint_for`].
#[expect(
    clippy::too_many_arguments,
    reason = "the table, the request's ask, where the prompt and the engine leave the model"
)]
pub(crate) fn auto_constraint(
    names: &ModelNames<'_>,
    asks: Asks<'_>,
    tools: &[Tool],
    reasoning_open: bool,
    model_opens_thought: bool,
    thought_closed: bool,
    only_strict: bool,
    start: GrammarStart,
    backend: TagBackend,
    vocabulary: TagVocabulary,
    templates: &Templates,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    let Reading(format, _) = reading(names, asks.model(), templates)?;
    Ok(asks.auto_calls(tools).and_then(|one_call| {
        auto_tag(
            &format,
            tools,
            reasoning_open,
            model_opens_thought,
            thought_closed,
            only_strict,
            start,
            backend,
            vocabulary,
            one_call,
        )
    }))
}

/// The tag of the calls `format` lets a model make under `auto`, one at most when `one_call`, in
/// the `vocabulary` the worker's grammar compiler takes. `None` when the table has no tag for them,
/// the worker's grammar backend no spelling of it ([`Unspelled`]), or, with `only_strict`, the tag
/// would hold more than the strict tools' schemas: the answer ([`Format::leaves_the_answer_free`]),
/// a valid value ([`Format::takes_every_value`]) or a free tool ([`Format::frees_arguments`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the table, the tools, where the prompt and the engine leave the model, the \
              vocabulary its compiler takes"
)]
pub(super) fn auto_tag(
    format: &Format,
    tools: &[Tool],
    reasoning_open: bool,
    model_opens_thought: bool,
    thought_closed: bool,
    only_strict: bool,
    start: GrammarStart,
    backend: TagBackend,
    vocabulary: TagVocabulary,
    one_call: bool,
) -> Option<ToolConstraint> {
    let fits = if tools.iter().all(|tool| tool.function.strict == Some(true)) {
        format.takes_every_value()
    } else {
        format.frees_arguments()
    };
    if only_strict && !fits {
        return None;
    }
    let options = Options {
        at_least_one: false,
        reasoning_open,
        thought_closed,
        one_call,
        start,
    };
    let grammar = if model_opens_thought {
        format.grammar_opening_the_thought(tools, options)
    } else {
        format.grammar_for(tools, options)
    };
    grammar
        .filter(|grammar| !only_strict || format.leaves_the_answer_free(grammar))
        .and_then(|grammar| structural_tag(grammar, backend, vocabulary).ok())
}

#[derive(Debug, Clone)]
pub(crate) enum ToolConstraint {
    JsonSchema(String),
    StructuralTag(String),
}

impl ToolConstraint {
    pub(crate) fn to_tuple(&self) -> (String, String) {
        match self {
            Self::JsonSchema(schema) => ("json_schema".to_string(), schema.clone()),
            Self::StructuralTag(tag) => ("structural_tag".to_string(), tag.clone()),
        }
    }

    pub(crate) fn is_json_schema(&self) -> bool {
        matches!(self, Self::JsonSchema(_))
    }
}

pub(crate) type PreparedConstraint = Result<Prepared, SymphonyError>;

#[derive(Debug)]
pub(crate) enum Prepared {
    None,
    Constraint {
        constraint: ToolConstraint,
        first_token: bool,
        table: bool,
    },
    OpensWithFreeText {
        constraint: ToolConstraint,
        first_token: bool,
    },
    CompiledCall {
        constraint: Option<ToolConstraint>,
        prepared_start: GrammarStart,
        first_token: bool,
        call: Arc<CompiledCallTag>,
    },
    Answer(Arc<AnswerTag>),
}

impl Prepared {
    fn to_keep(&self) -> Option<KeptCall> {
        let (constraint, opens_with_free_text) = match self {
            Self::Constraint {
                constraint,
                table: true,
                ..
            } => (constraint, false),
            Self::CompiledCall {
                constraint: Some(constraint),
                ..
            } => (constraint, false),
            Self::OpensWithFreeText { constraint, .. } => (constraint, true),
            _ => return None,
        };
        let ToolConstraint::StructuralTag(text) = constraint else {
            return None;
        };
        Some(KeptCall {
            text: Arc::from(text.as_str()),
            opens_with_free_text,
        })
    }

    fn of_kept(call: KeptCall, start: GrammarStart) -> Self {
        let constraint = ToolConstraint::StructuralTag(String::from(&*call.text));
        let first_token = start == GrammarStart::FirstToken;
        if call.opens_with_free_text {
            Self::OpensWithFreeText {
                constraint,
                first_token,
            }
        } else {
            Self::Constraint {
                constraint,
                first_token,
                table: true,
            }
        }
    }

    pub(crate) fn held_by(self, schema: impl FnOnce() -> Option<ToolConstraint>) -> Self {
        match self {
            Self::OpensWithFreeText {
                constraint,
                first_token,
            } => match schema() {
                Some(schema) => Self::from(Some(schema)),
                None => Self::Constraint {
                    constraint,
                    first_token,
                    table: true,
                },
            },
            found => found,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_start(
        self,
        start: GrammarStart,
        vocabulary: TagVocabulary,
    ) -> Result<Option<ToolConstraint>, SymphonyError> {
        match self {
            Self::None => Ok(None),
            Self::Constraint { constraint, .. } | Self::OpensWithFreeText { constraint, .. } => {
                Ok(Some(constraint))
            }
            Self::CompiledCall {
                constraint: Some(constraint),
                ..
            } => Ok(Some(constraint)),
            Self::CompiledCall { call, .. } => {
                call.for_start(start, TagBackend::Xgrammar, vocabulary)
            }
            Self::Answer(answer) => answer.for_start(start, TagBackend::Xgrammar, vocabulary),
        }
    }
}

impl From<Option<ToolConstraint>> for Prepared {
    fn from(constraint: Option<ToolConstraint>) -> Self {
        constraint.map_or(Self::None, |constraint| Self::Constraint {
            constraint,
            first_token: false,
            table: false,
        })
    }
}

pub(crate) struct CompiledCallTag {
    format: Arc<Format>,
    model: String,
    tools: Arc<[Tool]>,
    one_call: bool,
    reasoning_open: bool,
    model_opens_thought: bool,
    thought_closed: bool,
    answer_opened: bool,
    starts_opened: bool,
    continues: bool,
}

impl CompiledCallTag {
    pub(crate) fn for_start(
        &self,
        start: GrammarStart,
        backend: TagBackend,
        vocabulary: TagVocabulary,
    ) -> Result<Option<ToolConstraint>, SymphonyError> {
        if self.answer_opened {
            if let Some(grammar) = self.format.opened_call_grammar(&self.tools, self.one_call) {
                return tagged(
                    Some(grammar),
                    backend,
                    vocabulary,
                    true,
                    &self.model,
                    "a forced tool choice",
                    self.continues,
                );
            }
        }
        let built = calls_tag(
            &self.format,
            true,
            &self.model,
            &self.tools,
            self.one_call,
            self.reasoning_open,
            self.model_opens_thought,
            self.thought_closed,
            start,
            backend,
            vocabulary,
            self.continues,
        )?;
        Ok(match built {
            Prepared::Constraint { constraint, .. }
            | Prepared::OpensWithFreeText { constraint, .. } => Some(constraint),
            _ => None,
        })
    }
}

impl TagForStart for CompiledCallTag {
    fn tag_for(
        &self,
        start: WorkerGrammarStart,
        backend: TagBackend,
        vocabulary: TagVocabulary,
    ) -> Result<Option<String>, String> {
        self.for_start(grammar_start_from(start), backend, vocabulary)
            .map(tag_text)
            .map_err(String::from)
    }

    fn schema(&self) -> Option<&Value> {
        None
    }

    fn starts_at_once(&self) -> bool {
        self.starts_opened
    }
}

impl fmt::Debug for CompiledCallTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledCallTag")
            .field("table", &self.format.name())
            .field("model", &self.model)
            .field("tools", &self.tools.len())
            .field("one_call", &self.one_call)
            .finish_non_exhaustive()
    }
}

pub(crate) struct AnswerTag {
    format: Arc<Format>,
    compiled: bool,
    model: String,
    schema: Arc<Value>,
    /// The prompt leaves the model inside its thought.
    reasoning_open: bool,
    /// The thought is open but the prompt wrote no opener: the model writes it.
    model_opens_thought: bool,
    /// The prompt closed the thought in the model's place and its template writes nothing after
    /// the close: the thought is over where the prompt ends.
    past_the_thought: bool,
    answer_opened: bool,
    continues: bool,
}

impl AnswerTag {
    /// `None` where the answer is the schema alone with its whitespace free, the engine's own
    /// constraint, or the table has no tag for it.
    pub(crate) fn for_start(
        &self,
        start: GrammarStart,
        backend: TagBackend,
        vocabulary: TagVocabulary,
    ) -> Result<Option<ToolConstraint>, SymphonyError> {
        // A prompt past the thought starts the answer where the prompt ends, so it is asked as
        // after the thought, with no second close.
        let (reasoning_open, start) = if self.past_the_thought {
            (true, GrammarStart::AfterReasoning)
        } else {
            (self.reasoning_open, start)
        };
        answer_tag(
            &self.format,
            self.compiled,
            &self.model,
            &self.schema,
            reasoning_open,
            self.model_opens_thought,
            self.answer_opened,
            start,
            backend,
            vocabulary,
            self.continues,
        )
    }
}

impl TagForStart for AnswerTag {
    fn tag_for(
        &self,
        start: WorkerGrammarStart,
        backend: TagBackend,
        vocabulary: TagVocabulary,
    ) -> Result<Option<String>, String> {
        self.for_start(grammar_start_from(start), backend, vocabulary)
            .map(tag_text)
            .map_err(String::from)
    }

    fn schema(&self) -> Option<&Value> {
        Some(self.schema.as_ref())
    }

    fn starts_at_once(&self) -> bool {
        self.answer_opened
    }
}

impl fmt::Debug for AnswerTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnswerTag")
            .field("table", &self.format.name())
            .field("compiled", &self.compiled)
            .field("model", &self.model)
            .field("reasoning_open", &self.reasoning_open)
            .field("model_opens_thought", &self.model_opens_thought)
            .field("past_the_thought", &self.past_the_thought)
            .field("answer_opened", &self.answer_opened)
            .field("continues", &self.continues)
            .finish_non_exhaustive()
    }
}

fn tag_text(constraint: Option<ToolConstraint>) -> Option<String> {
    match constraint? {
        ToolConstraint::StructuralTag(tag) => Some(tag),
        ToolConstraint::JsonSchema(_) => None,
    }
}

pub(crate) struct WorkerConstraint {
    pub constraint: Option<ToolConstraint>,
    pub whole_turn: bool,
    pub by_policy: bool,
    pub pins_backend: bool,
    pub table_tag: Option<Arc<dyn TagForStart>>,
    pub first_token: bool,
    pub table: bool,
}

/// The tag goes with the plan only when the first worker's start got one, so a retry to a start the
/// table would give a tag is not covered.
pub(crate) struct AutoTag {
    /// The model's parser names, both sources owned ([`ModelNames`] borrows the flags from the
    /// resolver, which the stamp outlives).
    pub labels: Names,
    pub flags: Names,
    pub by_alias: Option<Arc<[ByAlias]>>,
    pub request: AutoRequest,
    /// The prompt leaves the model inside its thought.
    pub reasoning_open: bool,
    /// The thought is open but the prompt wrote no opener: the model writes it.
    pub model_opens_thought: bool,
    /// The prompt closed the thought itself and wrote the template's text after it, which the tag
    /// owes nothing of ([`Format::thought_closed`]).
    pub thought_closed: bool,
    /// Only the strict tools are held to their schemas, as they alone asked for a grammar.
    pub only_strict: bool,
    pub templates: Arc<Templates>,
}

/// The request an [`AutoTag`] derives for, and the tools its tag is over.
pub(crate) enum AutoRequest {
    /// A chat request's, over the tools its `tool_choice` leaves callable
    /// under the model's provider profile.
    Chat(Arc<ChatCompletionRequest>, ProviderProfile),
    /// A Messages request's, over `tools` as the template declares them.
    Messages {
        request: Arc<CreateMessageRequest>,
        tools: Arc<[Tool]>,
        continues: bool,
        has_tools: bool,
    },
}

impl AutoTag {
    pub(crate) fn for_start(
        &self,
        start: GrammarStart,
        backend: TagBackend,
        vocabulary: TagVocabulary,
    ) -> Result<Option<ToolConstraint>, SymphonyError> {
        let (asks, mut tools) = match &self.request {
            AutoRequest::Chat(request, provider) => {
                (Asks::Chat(request), request.callable_tools_for(*provider))
            }
            AutoRequest::Messages {
                request,
                tools,
                continues,
                has_tools,
            } => (
                Asks::Messages {
                    request,
                    continues: *continues,
                    has_tools: *has_tools,
                    shared_tools: Some(tools),
                },
                Cow::Borrowed(&tools[..]),
            ),
        };
        if self.only_strict {
            for at in 0..tools.len() {
                if self.holds(&tools[at]) {
                    continue;
                }
                let free = &mut tools.to_mut()[at].function;
                free.strict = None;
                // Without `propertyNames` xgrammar's XML styles take identifiers alone.
                free.parameters = Some(json!({
                    "type": "object",
                    "propertyNames": {"type": "string"},
                    "additionalProperties": true,
                }));
            }
            if tools.iter().all(|tool| tool.function.strict.is_none()) {
                return Ok(None);
            }
        }
        auto_constraint(
            &ModelNames {
                labels: self.labels.clone(),
                flags: &self.flags,
                by_alias: self.by_alias.as_deref().unwrap_or_default(),
            },
            asks,
            &tools,
            self.reasoning_open,
            self.model_opens_thought,
            self.thought_closed,
            self.only_strict,
            start,
            backend,
            vocabulary,
            &self.templates,
        )
    }

    /// Whether `tool` is strict and [`xgrammar_refusal_in_text`] finds nothing in its schema; a tool
    /// where it does goes free. A schema xgrammar cannot compile for another reason fails in the
    /// engine, as in a forced call.
    fn holds(&self, tool: &Tool) -> bool {
        if tool.function.strict != Some(true) {
            return false;
        }
        let schema = tool.function.parameters_schema();
        let takes = xgrammar_refusal_in_text(&schema.to_string(), false).is_none();
        if !takes {
            debug!(
                model = self.model(),
                tool = tool.function.name,
                "xgrammar does not take a strict tool's schema, so its calls go unconstrained"
            );
        }
        takes
    }

    fn model(&self) -> &str {
        match &self.request {
            AutoRequest::Chat(request, _) => &request.model,
            AutoRequest::Messages { request, .. } => &request.model,
        }
    }
}

impl TagForStart for AutoTag {
    fn tag_for(
        &self,
        start: WorkerGrammarStart,
        backend: TagBackend,
        vocabulary: TagVocabulary,
    ) -> Result<Option<String>, String> {
        self.for_start(grammar_start_from(start), backend, vocabulary)
            .map(tag_text)
            .map_err(String::from)
    }

    fn schema(&self) -> Option<&Value> {
        None
    }

    fn only_where_compiled(&self) -> bool {
        self.only_strict
    }
}

impl fmt::Debug for AutoTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut tag = f.debug_struct("AutoTag");
        tag.field("model", &self.model())
            .field("reasoning_open", &self.reasoning_open)
            .field("model_opens_thought", &self.model_opens_thought)
            .field("thought_closed", &self.thought_closed);
        if let AutoRequest::Messages {
            tools, continues, ..
        } = &self.request
        {
            tag.field("tools", &tools.len())
                .field("continues", continues);
        }
        tag.finish_non_exhaustive()
    }
}

pub(crate) fn worker_constraint(
    decoding: WorkerDecoding,
    prepared: PreparedConstraint,
    turn: impl FnOnce() -> Result<Option<ToolConstraint>, SymphonyError>,
    auto: impl FnOnce() -> AutoTag,
) -> Result<WorkerConstraint, SymphonyError> {
    let always = decoding.policy == ConstrainedDecoding::Always;
    if decoding.takes_the_whole_turn() {
        if let Some(constraint) = turn()? {
            return Ok(WorkerConstraint {
                constraint: Some(constraint),
                whole_turn: true,
                by_policy: true,
                pins_backend: true,
                table_tag: None,
                first_token: true,
                table: true,
            });
        }
    }
    let start = grammar_start_from(decoding.start);
    let backend = decoding.backend;
    let vocabulary = decoding.vocabulary;
    let derived_for_first_token =
        |tag: &Option<ToolConstraint>| tag.is_some() && start == GrammarStart::FirstToken;
    let (constraint, by_policy, pins_backend, table_tag, first_token, table) = match prepared? {
        Prepared::None if always || decoding.strict_tools => {
            let auto = auto();
            let tag = auto.for_start(start, backend, vocabulary)?;
            let by_policy = tag.is_some();
            let first_token = derived_for_first_token(&tag);
            let table_tag = by_policy.then(|| -> Arc<dyn TagForStart> { Arc::new(auto) });
            (tag, by_policy, false, table_tag, first_token, by_policy)
        }
        Prepared::Answer(answer) => {
            let tag = answer.for_start(start, backend, vocabulary)?;
            let first_token = answer.starts_at_once() || derived_for_first_token(&tag);
            let table = tag.is_some();
            (
                tag,
                false,
                true,
                Some(answer as Arc<dyn TagForStart>),
                first_token,
                table,
            )
        }
        Prepared::CompiledCall {
            constraint,
            prepared_start,
            first_token,
            call,
        } => {
            if backend != TagBackend::Xgrammar {
                return Err(SymphonyError::Constraint(format!(
                    "model '{}' reads its output with its response template, whose \
                     structural tag for a forced tool choice the {} grammar backend has no \
                     spelling of",
                    call.model,
                    grammar_backend_from(backend)
                )));
            }
            let reuses = prepared_start == start
                || (prepared_start == GrammarStart::Unknown
                    && start == GrammarStart::AfterReasoning)
                || call.starts_at_once();
            let (constraint, first_token) = match constraint {
                Some(c) if reuses => (Some(c), first_token),
                _ => {
                    let tag = call.for_start(start, backend, vocabulary)?;
                    let ft = call.starts_at_once() || derived_for_first_token(&tag);
                    (tag, ft)
                }
            };
            (
                constraint,
                false,
                true,
                Some(call as Arc<dyn TagForStart>),
                first_token,
                true,
            )
        }
        Prepared::Constraint {
            constraint,
            first_token,
            table,
        } => (Some(constraint), false, false, None, first_token, table),
        // Preparation resolves a marked tag ([`Prepared::held_by`]); one nothing resolved is
        // the table's tag as it was built.
        Prepared::OpensWithFreeText {
            constraint,
            first_token,
        } => (Some(constraint), false, false, None, first_token, true),
        Prepared::None => (None, false, false, None, false, false),
    };
    Ok(WorkerConstraint {
        constraint,
        whole_turn: false,
        by_policy,
        pins_backend,
        table_tag,
        first_token,
        table,
    })
}

pub(crate) fn turn_constraint(
    names: &ModelNames<'_>,
    asks: Asks<'_>,
    declared: &[Tool],
    prompt: &str,
    backend: TagBackend,
    vocabulary: TagVocabulary,
    templates: &Templates,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    match reading(names, asks.model(), templates)? {
        Reading(format, true) => turn_of(&format, asks, declared, prompt, backend, vocabulary),
        _ => Ok(None),
    }
}

pub(super) fn turn_of(
    format: &Format,
    asks: Asks<'_>,
    declared: &[Tool],
    prompt: &str,
    backend: TagBackend,
    vocabulary: TagVocabulary,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    if asks.own_structural_tag() {
        return Ok(None);
    }
    let choice = asks.choice();
    let callable = callable(choice.as_deref(), declared);
    let schema = asks.answer_schema();
    whole_turn(
        format,
        &Turn {
            prompt,
            continued: asks.continues(),
            declared,
            callable: &callable,
            choice: output_choice(choice.as_deref()),
            parallel: asks.parallel(),
            answer: asks.answer(schema.as_deref()),
        },
        backend,
        vocabulary,
    )
}

fn output_choice(choice: Option<&ToolChoice>) -> OutputChoice {
    match choice {
        Some(ToolChoice::Function { .. }) => OutputChoice::One,
        Some(choice) if choice.forces_call() => OutputChoice::Required,
        _ => OutputChoice::Auto,
    }
}

/// Refused when the backend has no spelling: the engine takes the whole turn, so there is no going
/// without.
pub(super) fn whole_turn(
    format: &Format,
    turn: &Turn<'_>,
    backend: TagBackend,
    vocabulary: TagVocabulary,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    format
        .turn_grammar(turn)
        .map_err(SymphonyError::Constraint)?
        .map(|grammar| {
            structural_tag(grammar, backend, vocabulary)
                .map_err(|unspelled| SymphonyError::Constraint(unspelled.to_string()))
        })
        .transpose()
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/constraint/tests.rs"]
mod tests;
