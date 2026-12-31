//! What the chat and Messages stages decide alike about how the response is read: the constraint,
//! the decoder's special tokens, the thought state and which table reads the response.

use std::sync::Arc;

use ::symphony::formats::{json::required_calls_schema, table_for, table_for_card, Table};
use axum::response::Response;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::{
    common::{Tool, ToolChoice},
    profile::ProviderProfile,
    worker::ConstrainedDecoding,
};
use smg_worker::identity::basic::{RuntimeType, Worker};
use tracing::{debug, error};

use crate::routers::{
    common::snapshot::{ModelLabels, WorkerRegistryExt},
    error,
    grpc::{
        common::stages::helpers::TagForStart,
        context::{ClientSelection, RequestContext, SharedComponents, WorkerSelection},
        regular::symphony::{
            self, Asks, Assignment, AutoRequest, PreparedConstraint, PromptReplay, Reading,
            ToolConstraint,
        },
        utils::{self, CallTurns, ForcedCalls, Names},
    },
};

pub(crate) struct Prepared {
    pub constraint: PreparedConstraint,
    /// The constraint is a JSON schema no table built; a schema a table built keeps the table's
    /// reading and its markers, whatever its kind.
    pub json_schema: bool,
    pub keeps_special_tokens: bool,
    pub names: Names,
    pub prompt_thought: PromptReplay,
    /// `None` when the names refused (the constraint carries the refusal).
    pub reading: Option<Reading>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "the ask, the tools and their kept set, the prompt, and what the answer is read with"
)]
pub(crate) fn prepare(
    ctx: &RequestContext,
    asks: Asks<'_>,
    tools: &[Tool],
    kept: Option<&ForcedCalls>,
    processed_text: &str,
    switch: bool,
    tokenizer: &Arc<dyn Tokenizer>,
    stage: &'static str,
) -> Result<Prepared, Response> {
    let model = asks.model();
    let labels = together(ctx, model, ModelLabels::clone);
    let names = ctx.components.parser_resolver.names_of(Names {
        table: labels.table,
        tool: labels.tool_parser,
        reasoning: labels.reasoning_parser,
    });
    let reading = symphony::reading(&names, model, &ctx.components.templates);
    // The replay is asked whatever the thinking switch says: a template may close the thought for a
    // request that names no switch while the switch's default says thinking.
    let processed_text = ctx.state.replay_turn.as_deref().unwrap_or(processed_text);
    let prompt_thought = reading.as_ref().ok().map(|read| {
        symphony::reasoning_open_for(
            read,
            processed_text,
            asks.answers_in_json(tools) || asks.owes_a_call(tools),
        )
    });
    let thought_closed = prompt_thought.is_some_and(|thought| thought.closed);
    let answer_opened = prompt_thought.is_some_and(|thought| thought.answer_opened);
    // The one rule request building asks (`reasoning_decision`): the replay's
    // answer, with the switch only where the replay does not decide alone; the
    // switch itself where no table replays the prompt.
    let reasoning = prompt_thought.map_or(switch, |thought| thought.or_switch(|| switch));
    // Where the switch alone opened the thought, the model writes the opener, so a first-token
    // tag must too.
    let model_opens_thought =
        prompt_thought.is_some_and(|thought| thought.opened_by_the_switch(reasoning));
    let from_the_table = reading.as_ref().map_err(Clone::clone).and_then(|read| {
        symphony::constraint_for(
            read,
            asks,
            tools,
            kept,
            reasoning,
            model_opens_thought,
            thought_closed,
            answer_opened,
            labels.grammar_start,
            labels.backend,
            labels.vocabulary,
        )
    });
    let choice = asks.choice();
    // A table's tag that opens with free text does not hold the model to the call, so the forced
    // call's JSON schema goes out in its place; a request that schema cannot spell keeps the tag.
    let from_the_table = from_the_table.map(|found| {
        found.held_by(|| {
            let schema = forced_call_schema(tools, choice.as_deref()?)
                .inspect_err(|e| {
                    debug!(
                        function = stage,
                        error = %e,
                        "No JSON schema for the forced call; the table's tag stands"
                    );
                })
                .ok()
                .flatten()?;
            if symphony::keeps_references(&schema, tools) {
                Some(schema)
            } else {
                debug!(
                    function = stage,
                    "The JSON schema for the forced call loses a reference's target; the \
                     table's tag stands"
                );
                None
            }
        })
    });
    let constraint = match (from_the_table, choice.as_deref()) {
        (Ok(symphony::Prepared::None), Some(tool_choice)) if !tools.is_empty() => {
            let constraint = forced_call_schema(tools, tool_choice).map_err(|e| {
                error!(function = stage, error = %e, "Invalid tool configuration");
                error::bad_request(
                    "invalid_tool_configuration",
                    format!("Invalid tool configuration: {e}"),
                )
            })?;
            if !matches!(tool_choice, ToolChoice::Function { .. }) {
                if let Some(schema) = &constraint {
                    if !symphony::keeps_references(schema, tools) {
                        return Err(error::bad_request(
                            "invalid_tool_configuration",
                            "Invalid tool configuration: the forced call's JSON schema loses a \
                             reference target",
                        ));
                    }
                }
            }
            Ok(symphony::Prepared::from(constraint))
        }
        (prepared, _) => prepared,
    };
    let constraint = match constraint {
        Ok(symphony::Prepared::None) => Ok(symphony::Prepared::from(
            asks.untabled_answer_schema(tools)
                .map(|schema| ToolConstraint::JsonSchema(schema.to_string())),
        )),
        prepared => prepared,
    };
    let json_schema = matches!(
        &constraint,
        Ok(symphony::Prepared::Constraint { constraint, table: false, .. })
            if constraint.is_json_schema()
    );
    let keeps_special_tokens = reading.as_ref().is_ok_and(|read| {
        symphony::keeps_special_tokens_for(
            read,
            model,
            &ctx.components.templates,
            tokenizer,
            asks.past_the_end(),
        )
    });
    Ok(Prepared {
        constraint,
        json_schema,
        keeps_special_tokens,
        names: names.labels,
        prompt_thought,
        reading: reading.ok(),
    })
}

pub(crate) fn forced_call_schema(
    tools: &[Tool],
    choice: &ToolChoice,
) -> Result<Option<ToolConstraint>, String> {
    let Some(first) = tools.first() else {
        return Ok(None);
    };
    if !choice.forces_call() {
        return Ok(None);
    }
    let schema = match choice {
        ToolChoice::Function { .. } => first.function.parameters_schema().to_string(),
        _ => required_calls_schema(tools)?.to_string(),
    };
    Ok(Some(ToolConstraint::JsonSchema(schema)))
}

/// A worker's cards and labels stay as they are while it is a member, so the registry's membership
/// snapshot keeps what this reads of them (`ModelWorkerSnapshot::labels`).
fn together<T>(ctx: &RequestContext, model: &str, take: impl FnOnce(&ModelLabels) -> T) -> T {
    together_among(&ctx.components, &ctx.input.model_id, model, take)
}

fn together_among<T>(
    components: &SharedComponents,
    model_id: &str,
    model: &str,
    take: impl FnOnce(&ModelLabels) -> T,
) -> T {
    let snapshot = components.worker_registry.model_routing_snapshot(model_id);
    let backend = snapshot
        .as_deref()
        .map_or(utils::TagBackend::Xgrammar, |snapshot| {
            snapshot.tag_backend()
        });
    let read = |workers: &[Arc<dyn Worker>]| {
        let Names {
            tool,
            reasoning,
            table,
        } = utils::ParserResolver::card_names_among(workers, model);
        ModelLabels {
            table,
            tool_parser: tool,
            reasoning_parser: reasoning,
            grammar_start: symphony::grammar_start_of(workers),
            backend,
            vocabulary: symphony::vocabulary_of(workers),
        }
    };
    match snapshot.as_deref() {
        Some(snapshot) => match snapshot.labels(model, read) {
            Some(kept) => take(kept),
            None => take(&read(snapshot)),
        },
        None => take(&read(&[])),
    }
}

fn reading_of(components: &SharedComponents, model_id: &str, model: &str) -> Option<Reading> {
    let labels = together_among(components, model_id, model, ModelLabels::clone);
    let names = components.parser_resolver.names_of(Names {
        table: labels.table,
        tool: labels.tool_parser,
        reasoning: labels.reasoning_parser,
    });
    symphony::reading(&names, model, &components.templates).ok()
}

pub(crate) fn call_turns(components: &SharedComponents, model_id: &str, model: &str) -> CallTurns {
    match reading_of(components, model_id, model) {
        Some(Reading(format, _)) => CallTurns {
            thought_key: format.thought_key_beside_calls(),
            one_call_a_message: format.one_call_a_message(),
        },
        None => CallTurns::default(),
    }
}

pub(crate) fn thought_key_beside_calls(
    components: &SharedComponents,
    model_id: &str,
    model: &str,
) -> Option<&'static str> {
    call_turns(components, model_id, model).thought_key
}

pub(crate) fn needs_tool_descriptions(
    components: &SharedComponents,
    model_id: &str,
    model: &str,
) -> bool {
    match reading_of(components, model_id, model) {
        Some(Reading(format, _)) => format.needs_tool_descriptions(),
        None => false,
    }
}

pub(crate) fn clamps_effort(components: &SharedComponents, model_id: &str, model: &str) -> bool {
    reading_of(components, model_id, model)
        .is_some_and(|Reading(format, _)| format.name() == Table::GptOss.name())
}

fn table_of_model(model: &str) -> Option<Table> {
    table_for_card::<&str>(&[], None, model).or_else(|| table_for(model))
}

pub(crate) fn call_turns_of_model(model: &str) -> CallTurns {
    table_of_model(model).map_or_else(CallTurns::default, |table| {
        let format = table.shared();
        CallTurns {
            thought_key: format.thought_key_beside_calls(),
            one_call_a_message: format.one_call_a_message(),
        }
    })
}

pub(crate) fn needs_tool_descriptions_of_model(model: &str) -> bool {
    table_of_model(model).is_some_and(|table| table.shared().needs_tool_descriptions())
}

pub(crate) fn reasoning_decision(
    ctx: &RequestContext,
    model: &str,
    processed_text: &str,
    switch: impl FnOnce(&dyn Tokenizer) -> bool,
) -> (bool, bool) {
    let switch = || {
        ctx.tokenizer_arc()
            .is_some_and(|tokenizer| switch(tokenizer.as_ref()))
    };
    match prompt_replay(ctx, model, processed_text) {
        Some(thought) => (thought.or_switch(switch), thought.closed),
        None => (switch(), false),
    }
}

/// Preparation's replay of the rendered prompt, else a replay made here.
fn prompt_replay(ctx: &RequestContext, model: &str, processed_text: &str) -> PromptReplay {
    ctx.state.prompt_thought.unwrap_or_else(|| {
        symphony::reasoning_open(
            &ctx.components
                .parser_resolver
                .names_for(ctx.state.parser_names.as_ref(), model),
            model,
            &ctx.components.templates,
            processed_text,
        )
    })
}

pub(crate) struct Auto {
    pub request: AutoRequest,
    pub reasoning_open: bool,
    pub thought_closed: bool,
}

pub(crate) struct Decided {
    pub table_tag: Option<Arc<dyn TagForStart>>,
    pub tool_constraints: Option<(String, String)>,
    /// The constraint is the whole turn's grammar, which holds the request's
    /// own format: the engine's request carries none beside it.
    pub whole_turn: bool,
    pub first_token: bool,
    pub assignment: Assignment,
    /// Read only for a table that names stop tokens for the engine (`helpers::table_stop_ids`);
    /// `false` for every other table, which is not asked.
    pub marked_by_the_model: bool,
}

pub(crate) fn decide(
    ctx: &mut RequestContext,
    asks: Asks<'_>,
    declared: &[Tool],
    processed_text: &str,
    prepared: PreparedConstraint,
    auto: impl FnOnce(&RequestContext) -> Auto,
) -> Result<Decided, Response> {
    let model = asks.model();
    let names = ctx
        .components
        .parser_resolver
        .names_for(ctx.state.parser_names.as_ref(), model);
    let replay = ctx.state.replay_turn.take();
    let processed_text = replay.as_deref().unwrap_or(processed_text);
    let mut decoding = utils::WorkerDecoding::of(ctx.state.workers.as_ref());
    decoding.strict_tools = decoding.strict_tools
        && decoding.policy == ConstrainedDecoding::Requested
        && asks.may_call_a_strict_tool(declared);
    let decided = symphony::worker_constraint(
        decoding,
        prepared,
        || {
            symphony::turn_constraint(
                &names,
                asks,
                declared,
                processed_text,
                decoding.backend,
                decoding.vocabulary,
                &ctx.components.templates,
            )
        },
        || {
            let Auto {
                request,
                reasoning_open,
                thought_closed,
            } = auto(ctx);
            let model_opens_thought = prompt_replay(ctx, model, processed_text)
                .is_some_and(|thought| thought.opened_by_the_switch(reasoning_open));
            symphony::AutoTag {
                labels: names.labels.clone(),
                flags: names.flags.clone(),
                by_alias: ctx.components.parser_resolver.by_alias(),
                request,
                reasoning_open,
                model_opens_thought,
                thought_closed,
                only_strict: decoding.strict_tools,
                templates: Arc::clone(&ctx.components.templates),
            }
        },
    )
    .map_err(|why| error::bad_request("invalid_parser_configuration", why))?;
    if (decided.by_policy && !decoding.strict_tools) || decided.pins_backend {
        ctx.state.constraint_decided_on = Some(decoding);
    }
    // Read only a non-table `json_schema` actually sent to the engine; where a client's non-JSON
    // constraint overrides the forced-call fallback, keep the table's normal reader.
    let tabled = decided.constraint.map(|constraint| constraint.to_tuple());
    let client_overrides_schema = !decided.table
        && !decided.whole_turn
        && tabled
            .as_ref()
            .is_some_and(|(kind, _)| kind == "json_schema")
        && asks.client_overrides_forced_schema()
        && !client_prefers_tool_constraint(ctx);
    let tabled = if client_overrides_schema {
        None
    } else {
        tabled
    };
    let assigned_constraint = tabled.as_ref().filter(|(kind, _)| {
        if decided.table {
            kind == "structural_tag"
                && (decided.whole_turn
                    || !asks.constrains_outside_the_format()
                    || client_prefers_tool_constraint(ctx))
        } else {
            kind == "json_schema"
        }
    });
    let provider = ctx
        .state
        .provider
        .unwrap_or_else(|| ProviderProfile::for_model(model));
    let read = match ctx.state.reading.clone() {
        Some(read) => read,
        None => symphony::reading(&names, model, &ctx.components.templates)
            .map_err(|why| error::bad_request("invalid_parser_configuration", why))?,
    };
    let assignment = symphony::assign_for(
        read,
        asks,
        assigned_constraint,
        processed_text,
        provider,
        || together(ctx, model, |labels| labels.grammar_start),
    );
    let marked_by_the_model = !assignment.format.engine_stops().is_empty()
        && symphony::marked_by_the_model(&names, model);
    let tool_constraints = tabled.or_else(|| {
        asks.untabled_answer_schema(declared)
            .map(|schema| ToolConstraint::JsonSchema(schema.to_string()).to_tuple())
    });
    Ok(Decided {
        table_tag: decided.table_tag,
        tool_constraints,
        whole_turn: decided.whole_turn,
        first_token: decided.first_token,
        assignment,
        marked_by_the_model,
    })
}

/// Only vLLM lets a forced-call `json_schema` override a client's explicit `structural_tag` /
/// `regex` / `ebnf`; SGLang, TokenSpeed, and TRT-LLM preserve the client constraint.
fn client_prefers_tool_constraint(ctx: &RequestContext) -> bool {
    let runtime = match &ctx.state.clients {
        Some(ClientSelection::Single { client }) => Some(client.runtime_type()),
        Some(ClientSelection::Disaggregated { decode, .. }) => Some(decode.runtime_type()),
        None => match &ctx.state.workers {
            Some(WorkerSelection::Single { worker }) => Some(worker.metadata().spec.runtime_type),
            Some(WorkerSelection::Disaggregated { decode, .. }) => {
                Some(decode.metadata().spec.runtime_type)
            }
            None => None,
        },
    };
    runtime == Some(RuntimeType::Vllm)
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use llm_tokenizer::TokenizerRegistry;
    use openai_protocol::{
        chat::ChatCompletionRequest, messages::CreateMessageRequest, model_card::ModelCard,
        worker::GrammarStart as WorkerGrammarStart,
    };
    use serde_json::json;
    use smg_worker::identity::basic::WorkerType;

    use super::*;
    use crate::routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            backend_client::BasicWorkerBuilder,
            context::{SharedComponents, WorkerSelection},
            regular::stages::testing::{components, components_over},
            utils::message_utils,
        },
    };

    const MODEL: &str = "Qwen/Qwen3-8B";
    const PROMPT: &str = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n";
    const NO_TABLE_MODEL: &str = "acme/plain-7b";

    #[derive(Debug, PartialEq)]
    struct Outcome {
        assigned: (String, String),
        constraint: Option<(String, String)>,
    }

    fn decided(ctx: &mut RequestContext, asks: Asks<'_>) -> Outcome {
        let decided = decide(ctx, asks, &[], PROMPT, Ok(symphony::Prepared::None), |_| {
            panic!("the policy is requested: no auto tag")
        })
        .map_err(|response| response.status())
        .expect("nothing refused");
        assert!(!decided.whole_turn && decided.table_tag.is_none());
        Outcome {
            assigned: (
                decided.assignment.format.name().to_string(),
                decided.assignment.prompt,
            ),
            constraint: decided.tool_constraints,
        }
    }

    #[test]
    fn a_strict_tool_the_model_may_call_takes_a_grammar_where_the_engine_compiles_one() {
        let tool = |name: &str, strict: bool| {
            json!({"type": "function", "function": {
                "name": name, "strict": strict, "parameters": {
                    "type": "object", "properties": {"zip": {"type": "string"}},
                    "required": ["zip"], "additionalProperties": false,
                },
            }})
        };
        let on = |labels: &[(&str, &str)], asked: serde_json::Value| {
            let mut worker = BasicWorkerBuilder::new("grpc://engine:50051")
                .worker_type(WorkerType::Regular)
                .label("constrained_decoding_start", "after_reasoning");
            for (label, value) in labels {
                worker = worker.label(*label, *value);
            }
            let mut body = json!({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": []});
            body.as_object_mut()
                .expect("an object")
                .extend(asked.as_object().expect("an object").clone());
            let chat: Arc<ChatCompletionRequest> =
                Arc::new(serde_json::from_value(body).expect("a chat request"));
            let mut ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                chat.model.as_str().into(),
                components(),
            );
            ctx.state.workers = Some(WorkerSelection::Single {
                worker: Arc::new(worker.build()).into(),
            });
            let tools = chat.tools.clone().unwrap_or_default();
            let decided = decide(
                &mut ctx,
                Asks::Chat(&chat),
                &tools,
                "",
                Ok(symphony::Prepared::None),
                |_| Auto {
                    request: AutoRequest::Chat(
                        Arc::clone(&chat),
                        ProviderProfile::for_model(&chat.model),
                    ),
                    reasoning_open: false,
                    thought_closed: false,
                },
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            let for_strict_tools = decided
                .table_tag
                .is_none_or(|tag| tag.only_where_compiled());
            let any_retry = ctx.state.constraint_decided_on.is_none();
            (decided.tool_constraints, for_strict_tools, any_retry)
        };
        let constrained = |vocabulary: Option<&str>, asked| {
            let label = vocabulary.map(|value| ("structural_tag_vocabulary", value));
            let (constraint, for_strict_tools, any_retry) = on(label.as_slice(), asked);
            assert!(for_strict_tools && any_retry, "a retry may take any worker");
            constraint
        };
        let tools = json!([tool("a", true), tool("b", false)]);
        let (kind, tag) = constrained(Some("xgrammar-0.2.7"), json!({"tools": tools}))
            .expect("the strict tool's");
        assert_eq!(kind, "structural_tag");
        assert!(tag.contains("triggered_tags"), "{tag}");
        let qwen = json!({"model": "Qwen/Qwen2.5-7B-Instruct", "tools": tools});
        let (_, tag) = constrained(Some("xgrammar-0.2.7"), qwen).expect("the strict tool's");
        assert_eq!(
            tag.matches(r#""required":["zip"]"#).count(),
            1,
            "`b` is not held: {tag}"
        );
        let always = [
            (ConstrainedDecoding::LABEL, "always"),
            ("structural_tag_vocabulary", "xgrammar-0.2.7"),
        ];
        let (held, for_strict_tools, any_retry) = on(&always, json!({"tools": tools}));
        assert!(
            held.is_some() && !for_strict_tools && !any_retry,
            "that policy's own grammar"
        );
        let by_model = |model: &str, tools| {
            let asked = json!({"model": model, "tools": tools});
            constrained(Some("xgrammar-0.2.7"), asked)
        };
        let coder = "Qwen/Qwen3-Coder-30B-A3B-Instruct";
        assert!(by_model(coder, json!([tool("a", true)])).is_some());
        assert_eq!(by_model(coder, tools.clone()), None, "`b` would be held");
        for model in ["LiquidAI/LFM2.5-1.2B-Instruct", "google/gemma-4-E4B-it"] {
            assert_eq!(
                by_model(model, json!([tool("a", true)])),
                None,
                "{model}'s tag refuses values the schema allows"
            );
        }
        let llama = json!({"model": "meta-llama/Llama-3.1-8B-Instruct", "tools": tools});
        assert_eq!(
            constrained(Some("xgrammar-0.2.7"), llama),
            None,
            "the answer would be held"
        );
        for free in [
            json!({"tools": [tool("b", false)]}),
            json!({"tools": tools, "tool_choice": "none"}),
            json!({"tools": tools, "tool_choice": {
                "type": "allowed_tools", "mode": "auto",
                "tools": [{"type": "function", "name": "b"}],
            }}),
        ] {
            assert_eq!(
                constrained(Some("xgrammar-0.2.7"), free.clone()),
                None,
                "{free}"
            );
        }
        for silent in [None, Some("older")] {
            assert_eq!(constrained(silent, json!({"tools": tools})), None);
        }
        let mut loose = tool("b", true);
        loose["function"]["parameters"]["properties"]["zip"] =
            json!({"type": "array", "uniqueItems": true});
        assert_eq!(
            constrained(Some("xgrammar-0.2.7"), json!({"tools": [loose]})),
            None,
            "a schema SMG knows xgrammar does not hold leaves the tool free"
        );
        let both = json!({"model": "Qwen/Qwen2.5-7B-Instruct", "tools": [tool("a", true), loose]});
        let (_, tag) = constrained(Some("xgrammar-0.2.7"), both).expect("the other tool's");
        assert_eq!(tag.matches(r#""required":["zip"]"#).count(), 1, "{tag}");
    }

    #[test]
    fn an_unlisted_model_reads_plain_text_and_can_be_forced_to_call_a_named_tool() {
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({"model": NO_TABLE_MODEL, "messages": []})).unwrap(),
        );
        let mut ctx =
            RequestContext::for_chat(Arc::clone(&chat), None, NO_TABLE_MODEL.into(), components());
        let plain = decided(&mut ctx, Asks::Chat(&chat));
        assert_eq!(plain.assigned.0, "plain");
        assert!(plain.constraint.is_none());

        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": NO_TABLE_MODEL, "messages": [],
                "tools": [{"type": "function", "function": {"name": "lookup",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}],
                "tool_choice": {"type": "function", "function": {"name": "lookup"}}
            }))
            .unwrap(),
        );
        let mut ctx =
            RequestContext::for_chat(Arc::clone(&chat), None, NO_TABLE_MODEL.into(), components());
        let asks = Asks::Chat(&chat);
        let tools = chat.tools.as_deref().unwrap();
        let prepared = prepare(&ctx, asks, tools, None, "", false, &hiding(&[]), "test")
            .map_err(|response| response.status())
            .unwrap();
        let decided = decide(&mut ctx, asks, tools, "", prepared.constraint, |_| {
            panic!("a named function does not request an auto tag")
        })
        .map_err(|response| response.status())
        .unwrap();
        assert!(decided.tool_constraints.is_some());
        assert_eq!(decided.assignment.table(), "plain");
    }

    #[test]
    fn a_messages_answer_schema_the_table_leaves_alone_is_the_engines_constraint() {
        let schema = json!({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]
        });
        let request: Arc<CreateMessageRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
            }))
            .expect("a Messages request"),
        );
        let mut ctx = RequestContext::for_messages_carrying_its_tools(
            Arc::clone(&request),
            None,
            MODEL.into(),
            components(),
        );

        let asks = Asks::for_messages(&request, false);
        let names = ctx.components.parser_resolver.names_for(None, MODEL);
        let read = symphony::reading(&names, MODEL, &ctx.components.templates)
            .expect("a table reads the model");
        let prepared = symphony::constraint_for(
            &read,
            asks,
            &[],
            None,
            true,
            false,
            false,
            false,
            symphony::grammar_start_of(&[]),
            symphony::backend_of(&[]),
            symphony::vocabulary_of(&[]),
        );
        assert!(
            matches!(prepared, Ok(symphony::Prepared::Answer(_))),
            "{prepared:?}"
        );
        let decided = decide(&mut ctx, asks, &[], PROMPT, prepared, |_| {
            panic!("the policy is requested: no auto tag")
        })
        .map_err(|response| response.status())
        .expect("nothing refused");
        assert_eq!(
            decided.tool_constraints,
            Some(("json_schema".to_string(), schema.to_string()))
        );
        assert!(decided.table_tag.is_some() && !decided.whole_turn);
        assert_eq!(
            decided.assignment.format.call_syntax(),
            None,
            "a request that declares no tools reads without the table's calls"
        );
    }

    #[test]
    fn a_constraint_the_table_built_keeps_the_table_as_the_reader_whatever_its_kind() {
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL, "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "lookup",
                    "parameters": {"type": "object", "properties": {}}}}],
            }))
            .expect("chat request"),
        );
        for (table, calls) in [(true, true), (false, false)] {
            let mut ctx =
                RequestContext::for_chat(Arc::clone(&chat), None, MODEL.into(), components());

            let prepared = Ok(symphony::Prepared::Constraint {
                constraint: ToolConstraint::JsonSchema("{}".to_string()),
                first_token: false,
                table,
            });
            let decided = decide(&mut ctx, Asks::Chat(&chat), &[], PROMPT, prepared, |_| {
                panic!("the policy is requested: no auto tag")
            })
            .map_err(|response| response.status())
            .expect("nothing refused");
            assert_eq!(
                decided.tool_constraints,
                Some(("json_schema".to_string(), "{}".to_string())),
                "table {table}"
            );
            let assignment = decided.assignment;
            assert_eq!(
                assignment.format.call_syntax().is_some(),
                calls,
                "table {table}"
            );
        }
    }

    #[test]
    fn a_choice_naming_a_tool_the_model_never_sees_leaves_the_answer_formatted_at_the_decision() {
        let schema = json!({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]
        });
        let request: Arc<CreateMessageRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {"name": "lookup", "input_schema": {"type": "object", "properties": {}}},
                    {"type": "web_search_20250305", "name": "web_search"}
                ],
                "tool_choice": {"type": "tool", "name": "web_search"},
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
            }))
            .expect("a Messages request"),
        );
        let declared = request.chat_tools();
        let narrowed = message_utils::template_tools(&declared, request.tool_choice.as_ref());
        assert_eq!(
            (declared.len(), narrowed.len()),
            (1, 0),
            "the custom tool alone is declared, and the choice narrows it away"
        );
        let mut ctx = RequestContext::for_messages_carrying_its_tools(
            Arc::clone(&request),
            None,
            MODEL.into(),
            components(),
        );

        let asks = Asks::for_messages(&request, false);
        let names = ctx.components.parser_resolver.names_for(None, MODEL);
        let read = symphony::reading(&names, MODEL, &ctx.components.templates)
            .expect("a table reads the model");
        let prepared = symphony::constraint_for(
            &read,
            asks,
            &narrowed,
            None,
            true,
            false,
            false,
            false,
            symphony::grammar_start_of(&[]),
            symphony::backend_of(&[]),
            symphony::vocabulary_of(&[]),
        );
        assert!(
            matches!(prepared, Ok(symphony::Prepared::Answer(_))),
            "{prepared:?}"
        );
        let decided = decide(&mut ctx, asks, &declared, PROMPT, prepared, |_| {
            panic!("the policy is requested: no auto tag")
        })
        .map_err(|response| response.status())
        .expect("nothing refused");
        assert_eq!(
            decided.tool_constraints,
            Some(("json_schema".to_string(), schema.to_string())),
            "the decision names no forced call over the declared tools either"
        );
    }

    #[test]
    fn the_reasoning_decision_reads_the_replay_preparation_kept() {
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(
                json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
            )
            .expect("chat request"),
        );
        let mut ctx = RequestContext::for_chat(Arc::clone(&chat), None, MODEL.into(), components());

        assert_eq!(
            reasoning_decision(&ctx, MODEL, PROMPT, |_| false),
            (true, false)
        );
        ctx.state.prompt_thought = Some(symphony::reasoning_open(
            &ctx.components.parser_resolver.names(MODEL),
            MODEL,
            &ctx.components.templates,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ));
        assert_eq!(
            reasoning_decision(&ctx, MODEL, PROMPT, |_| false),
            (false, true)
        );
        ctx.state.tokenizer = Some(hiding(&["<think>", "</think>"]));
        assert_eq!(
            reasoning_decision(&ctx, MODEL, PROMPT, |_| true),
            (false, true)
        );

        ctx.state.prompt_thought = None;
        let replayed = reasoning_decision(&ctx, NO_TABLE_MODEL, PROMPT, |_| false);
        ctx.state.prompt_thought = Some(symphony::reasoning_open(
            &ctx.components.parser_resolver.names(NO_TABLE_MODEL),
            NO_TABLE_MODEL,
            &ctx.components.templates,
            PROMPT,
        ));
        assert!(ctx
            .state
            .prompt_thought
            .flatten()
            .is_some_and(|thought| !thought.open && !thought.closed));
        assert_eq!(
            reasoning_decision(&ctx, NO_TABLE_MODEL, PROMPT, |_| false),
            replayed
        );
    }

    #[test]
    fn the_table_the_cards_mark_reads_a_chat_and_a_messages_request_whatever_names_stand() {
        fn read(ctx: &mut RequestContext, asks: Asks<'_>) -> String {
            decide(ctx, asks, &[], PROMPT, Ok(symphony::Prepared::None), |_| {
                panic!("the policy is requested: no auto tag")
            })
            .map_err(|response| response.status())
            .expect("nothing refused")
            .assignment
            .table()
            .to_string()
        }
        for card in [
            ModelCard::new(SERVED).with_architectures(vec!["GptOssForCausalLM".to_string()]),
            ModelCard::new(SERVED).with_hf_model_type("gpt_oss"),
            ModelCard::new(SERVED)
                .with_hf_model_type("gpt_oss")
                .with_tool_parser("kimi_k2"),
            ModelCard::new(SERVED)
                .with_hf_model_type("gpt_oss")
                .with_reasoning_parser("qwen3"),
        ] {
            let components = pool_of(card, &[]);
            let chat: Arc<ChatCompletionRequest> = Arc::new(
                serde_json::from_value(
                    json!({"model": SERVED, "messages": [{"role": "user", "content": "hi"}]}),
                )
                .expect("chat request"),
            );
            let mut ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(&components),
            );
            assert_eq!(read(&mut ctx, Asks::Chat(&chat)), "gpt_oss");
            let messages: Arc<CreateMessageRequest> = Arc::new(
                serde_json::from_value(json!({
                    "model": SERVED, "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}]
                }))
                .expect("messages request"),
            );
            let mut ctx = RequestContext::for_messages_carrying_its_tools(
                Arc::clone(&messages),
                None,
                SERVED.into(),
                components,
            );
            assert_eq!(
                read(&mut ctx, Asks::for_messages(&messages, false)),
                "gpt_oss"
            );
        }
    }

    #[test]
    fn a_chat_and_a_messages_request_that_ask_the_same_decide_alike() {
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(
                json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
            )
            .expect("chat request"),
        );
        let mut ctx = RequestContext::for_chat(Arc::clone(&chat), None, MODEL.into(), components());
        let for_chat = decided(&mut ctx, Asks::Chat(&chat));

        let messages: Arc<CreateMessageRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL, "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .expect("messages request"),
        );
        let mut ctx = RequestContext::for_messages_carrying_its_tools(
            Arc::clone(&messages),
            None,
            MODEL.into(),
            components(),
        );
        let for_messages = decided(&mut ctx, Asks::for_messages(&messages, false));

        assert_eq!(for_chat, for_messages);

        assert_eq!(for_chat.assigned.0, "qwen3");
        assert!(for_chat.constraint.is_none());
    }

    #[test]
    fn the_decision_reads_the_names_preparation_resolved() {
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(
                json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
            )
            .expect("chat request"),
        );
        let mut ctx = RequestContext::for_chat(Arc::clone(&chat), None, MODEL.into(), components());
        ctx.state.parser_names = Some(Names {
            table: None,
            tool: Some("kimi_k2".to_string()),
            reasoning: None,
        });
        let outcome = decided(&mut ctx, Asks::Chat(&chat));

        assert_eq!(outcome.assigned.0, "kimi_k2");
    }

    #[test]
    fn the_assignment_reads_the_decision_preparation_kept() {
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(
                json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
            )
            .expect("chat request"),
        );
        let mut ctx = RequestContext::for_chat(Arc::clone(&chat), None, MODEL.into(), components());
        let table = |outcome: &Outcome| outcome.assigned.0.clone();
        assert_eq!(table(&decided(&mut ctx, Asks::Chat(&chat))), "qwen3");
        let kimi = Names {
            table: None,
            tool: Some("kimi_k2".to_string()),
            reasoning: None,
        };
        ctx.state.reading = Some(
            symphony::reading(
                &ctx.components.parser_resolver.names_for(Some(&kimi), MODEL),
                MODEL,
                &ctx.components.templates,
            )
            .expect("a table the names select"),
        );
        let outcome = decided(&mut ctx, Asks::Chat(&chat));

        assert_eq!(table(&outcome), "kimi_k2");
    }

    fn hiding(markers: &[&str]) -> Arc<dyn Tokenizer> {
        let numbered = || markers.iter().zip(1_u32..);
        let added: Vec<serde_json::Value> = numbered()
            .map(|(marker, id)| {
                json!({
                    "id": id, "content": marker, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true
                })
            })
            .collect();
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".to_string(), json!(0));
        for (marker, id) in numbered() {
            vocab.insert((*marker).to_string(), json!(id));
        }
        let definition = json!({
            "version": "1.0", "added_tokens": added,
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab}
        });
        let file = tempfile::NamedTempFile::new().expect("a file");
        std::fs::write(file.path(), serde_json::to_vec(&definition).expect("JSON"))
            .expect("the definition written");
        Arc::new(
            llm_tokenizer::HuggingFaceTokenizer::from_file(file.path().to_str().expect("a path"))
                .expect("a tokenizer"),
        )
    }

    fn pool(table: &str, start: Option<&str>) -> Arc<SharedComponents> {
        let start = start.map(|start| (WorkerGrammarStart::LABEL, start));
        pool_of(
            ModelCard::new(SERVED).with_reasoning_parser(table),
            start.as_slice(),
        )
    }

    fn pool_of(card: ModelCard, labels: &[(&str, &str)]) -> Arc<SharedComponents> {
        let registry = Arc::new(WorkerRegistry::new());
        let mut worker = BasicWorkerBuilder::new("grpc://engine:50051")
            .model(card)
            .worker_type(WorkerType::Regular);
        for (label, value) in labels {
            worker = worker.label(*label, *value);
        }
        registry.register(Arc::new(worker.build()));
        let mut components =
            components_over(Arc::new(TokenizerRegistry::new()), Arc::clone(&registry));
        Arc::get_mut(&mut components)
            .expect("not shared yet")
            .parser_resolver = utils::ParserResolver::with_flags(registry, None, None);
        components
    }

    fn forced(separate_reasoning: bool) -> Arc<ChatCompletionRequest> {
        Arc::new(
            serde_json::from_value(json!({
                "model": SERVED, "messages": [{"role": "user", "content": "hi"}],
                "separate_reasoning": separate_reasoning,
                "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                "tools": [{"type": "function", "function": {"name": "lookup",
                    "parameters": {"type": "object", "properties": {}}}}],
            }))
            .expect("chat request"),
        )
    }

    const SERVED: &str = "acme/thinker-1";
    /// The prompt's tail with the thought open, as the table whose name the card carries reads it.
    const THINKING: &str = "<|message_model|><|content_thinking|>";

    /// A forced call from a thought the prompt left open: workers that name where they start a
    /// grammar get the table's tag; where they name no start the table's tag would open with
    /// free text, which owes the call nothing, so the call's JSON schema goes out, as on a
    /// table with no tag.
    #[test]
    fn a_forced_call_from_an_open_thought_takes_the_schema_where_the_workers_name_no_start() {
        let tokenizer = hiding(&["<think>", "</think>"]);
        for (start, schema) in [
            (Some("first_token"), false),
            (Some("after_reasoning"), false),
            (None, true),
        ] {
            let chat = forced(true);
            let ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                pool("qwen3", start),
            );

            let tools = chat.tools.clone().unwrap_or_default();
            let prepared = prepare(
                &ctx,
                Asks::Chat(&chat),
                &tools,
                None,
                PROMPT,
                true,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            assert_eq!(
                prepared.json_schema, schema,
                "workers that start at {start:?}: {:?}",
                prepared.constraint
            );
        }
    }

    #[test]
    fn a_forced_call_takes_the_schema_whatever_tool_call_parser_the_card_names() {
        let tokenizer = hiding(&["<think>", "</think>"]);
        let older = [(utils::TagVocabulary::LABEL, utils::TagVocabulary::OLDER)];
        for parser in ["glm", "minimax_m3", "hy4", "deepseek_v4.1"] {
            for (vocabulary, labels) in [
                (utils::TagVocabulary::Current, &[][..]),
                (utils::TagVocabulary::Older, &older[..]),
            ] {
                let cell = format!("{parser}, the {vocabulary:?} tag vocabulary");
                let chat = forced(true);
                let ctx = RequestContext::for_chat(
                    Arc::clone(&chat),
                    None,
                    SERVED.into(),
                    pool_of(ModelCard::new(SERVED).with_tool_parser(parser), labels),
                );

                let workers = ctx
                    .components
                    .worker_registry
                    .get_by_model(&ctx.input.model_id);
                assert_eq!(symphony::vocabulary_of(&workers), vocabulary, "{cell}");
                let tools = chat.tools.clone().unwrap_or_default();
                let prepared = prepare(
                    &ctx,
                    Asks::Chat(&chat),
                    &tools,
                    None,
                    PROMPT,
                    true,
                    &tokenizer,
                    "test",
                )
                .map_err(|response| response.status())
                .expect("nothing refused");
                assert!(
                    matches!(prepared.reading, Some(Reading(..))),
                    "{cell}: a table reads the response"
                );
                assert!(
                    prepared.json_schema,
                    "{cell}: the schema, not a tag: {:?}",
                    prepared.constraint
                );
            }
        }
    }

    #[test]
    fn a_required_call_the_schema_cannot_spell_keeps_the_tables_tag() {
        let tokenizer = hiding(&["<think>", "</think>"]);
        let tool = |name: &str, definitions: &str, place: &str| {
            json!({"type": "function", "function": {"name": name, "parameters": {
                "type": "object",
                "properties": {"place": {"$ref": format!("#/{definitions}/place")}},
                definitions: {"place": {"type": place}},
            }}})
        };
        let required = json!("required");
        let named = json!({"type": "function", "function": {"name": "lookup"}});
        for (case, choice, tools, schema) in [
            (
                "one definition under the name",
                &required,
                vec![
                    tool("lookup", "$defs", "string"),
                    tool("route", "$defs", "string"),
                ],
                true,
            ),
            (
                "two definitions under one name",
                &required,
                vec![
                    tool("lookup", "$defs", "string"),
                    tool("route", "$defs", "integer"),
                ],
                false,
            ),
            (
                "a reference to an entry of `definitions`",
                &required,
                vec![tool("lookup", "definitions", "string")],
                false,
            ),
            (
                "a named function, the same reference",
                &named,
                vec![tool("lookup", "definitions", "string")],
                true,
            ),
            (
                "a member named like a reference inside `examples`",
                &required,
                vec![
                    json!({"type": "function", "function": {"name": "lookup", "parameters": {
                        "type": "object",
                        "examples": [{"$ref": "literal"}],
                    }}}),
                ],
                true,
            ),
        ] {
            let chat: Arc<ChatCompletionRequest> = Arc::new(
                serde_json::from_value(json!({
                    "model": SERVED, "messages": [{"role": "user", "content": "hi"}],
                    "tool_choice": choice,
                    "tools": tools,
                }))
                .expect("chat request"),
            );
            let ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                pool("qwen3", None),
            );

            let tools = chat.tools.clone().unwrap_or_default();
            let prepared = prepare(
                &ctx,
                Asks::Chat(&chat),
                &tools,
                None,
                PROMPT,
                true,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            assert_eq!(
                prepared.json_schema, schema,
                "{case}: {:?}",
                prepared.constraint
            );
            assert_eq!(
                matches!(
                    prepared.constraint,
                    Ok(symphony::Prepared::Constraint { table: true, .. })
                ),
                !schema,
                "{case}: the table's own tag where the schema cannot spell the request"
            );
        }
    }

    #[test]
    fn a_forced_calls_reader_starts_the_same_on_a_table_that_has_a_tag() {
        const OBJECT: &str = r#"{"type":"object","properties":{}}"#;
        const TURN: &str = "<|im_start|>assistant\n<think>\n";
        for (start, replayed, opener) in [
            (Some("first_token"), "", None),
            (Some("after_reasoning"), TURN, None),
            (None, TURN, Some(b'{')),
        ] {
            let chat = forced(true);
            let mut ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                pool("qwen3", start),
            );

            let schema = ToolConstraint::JsonSchema(OBJECT.to_string());
            let decided = decide(
                &mut ctx,
                Asks::Chat(&chat),
                &[],
                PROMPT,
                Ok(symphony::Prepared::from(Some(schema))),
                |_| panic!("the policy is requested: no auto tag"),
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            let assignment = decided.assignment;
            assert_eq!(assignment.table(), "qwen3", "{start:?}");
            assert_eq!(assignment.forcing.as_deref(), Some("lookup"), "{start:?}");
            assert_eq!(assignment.prompt, replayed, "{start:?}");
            assert_eq!(assignment.opener, opener, "{start:?}");
        }
    }

    #[test]
    fn a_forced_call_keeps_the_special_tokens_the_table_reads_under_schema_or_tag() {
        let outlines = pool_of(
            ModelCard::new(SERVED).with_reasoning_parser("inkling"),
            &[
                (WorkerGrammarStart::LABEL, "first_token"),
                (utils::TagVocabulary::LABEL, utils::TagVocabulary::OUTLINES),
            ],
        );
        let xgrammar = pool("inkling", Some("first_token"));
        let tokenizer = hiding(&["<|content_thinking|>", "<|end_message|>"]);
        for (components, expect_schema, kind) in [
            (&outlines, true, "outlines"),
            (&xgrammar, false, "xgrammar"),
        ] {
            for separate_reasoning in [true, false] {
                let chat = forced(separate_reasoning);
                let ctx = RequestContext::for_chat(
                    Arc::clone(&chat),
                    None,
                    SERVED.into(),
                    Arc::clone(components),
                );

                let tools = chat.tools.clone().unwrap_or_default();
                let prepared = prepare(
                    &ctx,
                    Asks::Chat(&chat),
                    &tools,
                    None,
                    THINKING,
                    false,
                    &tokenizer,
                    "test",
                )
                .map_err(|response| response.status())
                .expect("nothing refused");
                let table = match &prepared.reading {
                    Some(Reading(format, _)) => Some(format.name()),
                    _ => None,
                };
                assert_eq!(table, Some("inkling"), "the table the card names reads");
                assert_eq!(
                    prepared.json_schema, expect_schema,
                    "{kind}: {:?}",
                    prepared.constraint
                );
                assert!(
                    prepared.keeps_special_tokens,
                    "{kind}, separate_reasoning {separate_reasoning}"
                );
            }
        }
    }

    #[test]
    fn preparation_reads_the_thought_by_request_buildings_rule() {
        const NEW_TURN: &str = "<|turn>user\nhi<turn|>\n<|turn>model\n";
        const OPENED: &str = "<|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n";
        let tokenizer = hiding(&["<|channel>", "<channel|>"]);
        for start in [Some("first_token"), Some("after_reasoning"), None] {
            let chat = forced(true);
            let mut ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                pool("gemma4", start),
            );

            ctx.state.tokenizer = Some(Arc::clone(&tokenizer));
            let tools = chat.tools.clone().unwrap_or_default();
            let prepared_for = |ctx: &RequestContext, prompt: &str, switch: bool| {
                prepare(
                    ctx,
                    Asks::Chat(&chat),
                    &tools,
                    None,
                    prompt,
                    switch,
                    &tokenizer,
                    "test",
                )
                .map_err(|response| response.status())
                .expect("nothing refused")
            };
            let tag = |prompt: &str, switch: bool| {
                format!("{:?}", prepared_for(&ctx, prompt, switch).constraint)
            };
            let new_turn = tag(NEW_TURN, false);
            assert!(
                new_turn.contains("lookup"),
                "a tag over the forced tool: {new_turn}"
            );
            assert_eq!(
                tag(NEW_TURN, true),
                new_turn,
                "a new turn, workers that start at {start:?}"
            );
            let opened = tag(OPENED, false);
            assert_eq!(
                tag(OPENED, true),
                opened,
                "an opened channel, workers that start at {start:?}"
            );
            if start == Some("first_token") {
                assert_ne!(
                    opened, new_turn,
                    "the open channel's close stands before the call"
                );
            }
            for (prompt, open) in [(NEW_TURN, false), (OPENED, true)] {
                for switch in [true, false] {
                    let prepared = prepared_for(&ctx, prompt, switch);
                    let table = match &prepared.reading {
                        Some(Reading(format, _)) => Some(format.name()),
                        _ => None,
                    };
                    assert_eq!(table, Some("gemma4"), "the table the card names reads");
                    ctx.state.parser_names = Some(prepared.names);
                    ctx.state.prompt_thought = Some(prepared.prompt_thought);
                    assert_eq!(
                        reasoning_decision(&ctx, SERVED, prompt, |_| switch),
                        (open, false),
                        "request building over {prompt:?}, the switch {switch}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_prompt_that_closed_the_thought_overrules_the_thinking_switch() {
        const CLOSED: &str =
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let tokenizer = hiding(&["<think>", "</think>"]);
        for start in [Some("first_token"), Some("after_reasoning"), None] {
            let chat = forced(true);
            let ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                pool("qwen3", start),
            );

            let tools = chat.tools.clone().unwrap_or_default();
            let tag = |switch: bool| {
                let prepared = prepare(
                    &ctx,
                    Asks::Chat(&chat),
                    &tools,
                    None,
                    CLOSED,
                    switch,
                    &tokenizer,
                    "test",
                )
                .map_err(|response| response.status())
                .expect("nothing refused");
                format!("{:?}", prepared.constraint)
            };
            let off = tag(false);
            assert!(off.contains("lookup"), "a tag over the forced tool: {off}");
            assert_eq!(tag(true), off, "workers that start at {start:?}");
        }
    }

    /// The reasoning and the content `assignment`'s reader takes from `output`, read whole.
    fn read_whole(assignment: &Assignment, tools: &Arc<[Tool]>, output: &str) -> (String, String) {
        let mut delta = symphony::Delta::default();
        let mut events = ::symphony::Events::new();
        let mut reader =
            symphony::Reader::new(assignment, Arc::clone(tools), &mut events).expect("a reader");
        reader
            .tail(output.to_string(), &mut delta, &mut events)
            .expect("read");
        let who = symphony::telemetry::Who {
            request_id: "test",
            model: SERVED,
            choice: 0,
        };
        reader
            .end(::symphony::EngineFinish::Stop, who, &mut events)
            .expect("ended");
        let mut reasoning = String::new();
        let mut content = String::new();
        for event in events.as_slice() {
            match event {
                ::symphony::Event::Reasoning(text) => reasoning.push_str(&text.text),
                ::symphony::Event::Content(text) => content.push_str(&text.text),
                _ => {}
            }
        }
        (reasoning, content)
    }

    /// The same rule where the template leaves the thought to the model and writes nothing after
    /// its close (MiniMax M3's table): a prompt that ends with that close is past the thought
    /// whatever the thinking switch says. A request whose switch says the model thinks is
    /// prepared as the same prompt is with the switch off, wherever the model's workers start a
    /// grammar: the forced call's constraint and where it starts, the decision request building
    /// reads, and the reader are the same. The reader hears the prompt alone and stands past the
    /// thought: an output that begins with text is content, and a second close before the text
    /// is the thought's marker and none of the text. Before, the switch decided and the request
    /// was prepared as inside an open thought. A chat request and a Messages request are walked,
    /// each on one worker under each label and under none and on two workers that start a
    /// grammar at different places.
    #[test]
    fn a_prompt_that_ends_with_the_models_own_close_overrules_the_thinking_switch() {
        const CLOSED: &str = "]~b]user\nhi[e~[\n]~b]ai\n</mm:think>";
        type Pool = fn() -> Arc<SharedComponents>;
        let tokenizer = hiding(&["<mm:think>", "</mm:think>"]);
        let chat = forced(true);
        let messages: Arc<CreateMessageRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED, "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
                "tool_choice": {"type": "tool", "name": "lookup"},
            }))
            .expect("a Messages request"),
        );
        let roads: [(&str, Asks<'_>, Arc<[Tool]>); 2] = [
            (
                "chat",
                Asks::Chat(&chat),
                chat.tools.clone().unwrap_or_default(),
            ),
            (
                "messages",
                Asks::for_messages(&messages, false),
                messages.chat_tools().into(),
            ),
        ];
        let pools: [(&str, Pool); 4] = [
            ("at the first token", || {
                pool("minimax_m3", Some("first_token"))
            }),
            ("after the thought", || {
                pool("minimax_m3", Some("after_reasoning"))
            }),
            ("where no label says", || pool("minimax_m3", None)),
            ("at either place", || {
                let components = pool("minimax_m3", Some("first_token"));
                let joining = BasicWorkerBuilder::new("grpc://engine-2:50051")
                    .model(ModelCard::new(SERVED).with_reasoning_parser("minimax_m3"))
                    .worker_type(WorkerType::Regular)
                    .label(WorkerGrammarStart::LABEL, "after_reasoning");
                components
                    .worker_registry
                    .register(Arc::new(joining.build()));
                components
            }),
        ];
        let cells = roads
            .iter()
            .flat_map(|road| pools.iter().map(move |pool| (road, pool)));
        let mut turned = Vec::new();
        for ((road, asks, tools), (workers, components)) in cells {
            let prepared_under = |switch: bool| {
                let mut ctx = match asks {
                    Asks::Chat(_) => RequestContext::for_chat(
                        Arc::clone(&chat),
                        None,
                        SERVED.into(),
                        components(),
                    ),
                    Asks::Messages { .. } => RequestContext::for_messages_carrying_its_tools(
                        Arc::clone(&messages),
                        None,
                        SERVED.into(),
                        components(),
                    ),
                };

                ctx.state.tokenizer = Some(Arc::clone(&tokenizer));
                let prepared =
                    prepare(&ctx, *asks, tools, None, CLOSED, switch, &tokenizer, "test")
                        .map_err(|response| response.status())
                        .expect("nothing refused");
                ctx.state.parser_names = Some(prepared.names);
                ctx.state.prompt_thought = Some(prepared.prompt_thought);
                let decision = reasoning_decision(&ctx, SERVED, CLOSED, |_| switch);
                let decided = decide(&mut ctx, *asks, tools, CLOSED, prepared.constraint, |_| {
                    panic!("a forced call: no auto tag")
                })
                .map_err(|response| response.status())
                .expect("nothing refused");
                let assignment = decided.assignment;
                assert_eq!(assignment.table(), "minimax_m3");
                let read = |output: &str| read_whole(&assignment, tools, output);
                (
                    decided.tool_constraints,
                    decided.first_token,
                    decision,
                    read("Paris."),
                    read("</mm:think>Paris."),
                )
            };
            let off = prepared_under(false);
            for read in [&off.3, &off.4] {
                assert_eq!(
                    read,
                    &(String::new(), "Paris.".to_string()),
                    "{road}, workers that start {workers}"
                );
            }
            let on = prepared_under(true);
            if on != off {
                turned.push(format!(
                    "{road}, workers that start {workers}\n  the switch off: {off:?}\n  the switch on: {on:?}"
                ));
            }
        }
        assert!(turned.is_empty(), "{}", turned.join("\n"));
    }

    /// Qwen3 hybrid and GLM-4.5 think by default but their prompt writes no opener, so the
    /// reader starts outside the thought: a first-token tag must write the opener itself.
    #[test]
    fn the_thought_a_first_token_tag_leads_with_reads_as_reasoning_whoever_opens_it() {
        let tools = json!([{"type": "function", "function": {"name": "lookup",
            "parameters": {"type": "object", "properties": {}}}}]);
        let asked = [
            (
                "a JSON answer",
                json!({"response_format": {"type": "json_schema", "json_schema": {"name": "city",
                    "schema": {"type": "object", "properties": {"city": {"type": "string"}}}}}}),
            ),
            (
                "a forced call",
                json!({"tools": tools, "tool_choice": "required"}),
            ),
            (
                "the auto calls",
                json!({"tools": tools, "tool_choice": "auto"}),
            ),
        ];
        let tokenizer = hiding(&["<think>", "</think>"]);
        let mut wrong = Vec::new();
        for (table, turn) in [
            (
                "qwen3",
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
            ),
            ("glm4", "[gMASK]<sop><|user|>\nhi<|assistant|>"),
        ] {
            for (what, extra) in &asked {
                let mut body =
                    json!({"model": SERVED, "messages": [{"role": "user", "content": "hi"}]});
                for (key, value) in extra.as_object().into_iter().flatten() {
                    body[key] = value.clone();
                }
                let chat: Arc<ChatCompletionRequest> =
                    Arc::new(serde_json::from_value(body).expect("chat request"));
                let tools: Arc<[Tool]> = chat.tools.clone().unwrap_or_default();
                for prompt in [turn.to_string(), format!("{turn}<think>")] {
                    let case = format!("{table}, {what}, {prompt:?}");
                    let components = pool_of(
                        ModelCard::new(SERVED).with_reasoning_parser(table),
                        &[
                            (WorkerGrammarStart::LABEL, "first_token"),
                            (ConstrainedDecoding::LABEL, "always"),
                        ],
                    );
                    let worker = components.worker_registry.get_all().remove(0);
                    let mut ctx = RequestContext::for_chat(
                        Arc::clone(&chat),
                        None,
                        SERVED.into(),
                        components,
                    );
                    ctx.state.tokenizer = Some(Arc::clone(&tokenizer));
                    ctx.state.workers = Some(WorkerSelection::Single {
                        worker: worker.into(),
                    });
                    let asks = Asks::Chat(&chat);
                    let prepared =
                        prepare(&ctx, asks, &tools, None, &prompt, true, &tokenizer, "test")
                            .map_err(|response| response.status())
                            .expect("nothing refused");
                    ctx.state.parser_names = Some(prepared.names);
                    ctx.state.prompt_thought = Some(prepared.prompt_thought);
                    let decided = decide(
                        &mut ctx,
                        asks,
                        &tools,
                        &prompt,
                        prepared.constraint,
                        |ctx| {
                            let (reasoning_open, thought_closed) =
                                reasoning_decision(ctx, SERVED, &prompt, |_| true);
                            Auto {
                                request: AutoRequest::Chat(
                                    Arc::clone(&chat),
                                    ProviderProfile::for_model(SERVED),
                                ),
                                reasoning_open,
                                thought_closed,
                            }
                        },
                    )
                    .map_err(|response| response.status())
                    .expect("nothing refused");
                    let tag: serde_json::Value = decided
                        .tool_constraints
                        .as_ref()
                        .and_then(|(_, tag)| serde_json::from_str(tag).ok())
                        .unwrap_or_default();
                    let lead = &tag["format"]["elements"][0];
                    if lead["type"] != "tag" || lead["end"] != "</think>" || !decided.first_token {
                        wrong.push(format!(
                            "{case}: no thought closed by `</think>` leads {tag}"
                        ));
                        continue;
                    }
                    let output =
                        format!("{}plan</think>", lead["begin"].as_str().unwrap_or_default());
                    let (reasoning, content) = read_whole(&decided.assignment, &tools, &output);
                    if (reasoning.as_str(), content.as_str()) != ("plan", "") {
                        wrong.push(format!(
                            "{case}: {output:?} reads as reasoning {reasoning:?}, content \
                             {content:?}"
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A prompt that opened the answer itself leaves the model inside it (a template that writes
    /// the opener of the answer's region for a request with thinking off: Kimi K3's). A JSON
    /// answer's tag then owes no way in, only the schema and what closes the answer, and the
    /// request says the grammar starts at the first token, wherever the selected worker starts
    /// a grammar and whatever the thinking switch says. Before, the tag began with the opener
    /// the prompt had written, and a worker that holds a grammar until its reasoning parser has
    /// seen a thought's close was told nothing. A prompt that leaves the thought open keeps the
    /// way in, and says the first token only on a worker that starts there. The thought reads
    /// past on the first prompt whatever the switch, open on the second, and by the switch on
    /// the turn alone.
    #[test]
    fn a_prompt_that_opened_the_answer_asks_the_answer_alone_from_the_first_token() {
        const TURN: &str = "<|open|>message role=\"assistant\"<|sep|>";
        const OPENER: &str = "<|open|>response<|sep|>";
        let schema = json!({"type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"]});
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED, "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_schema",
                    "json_schema": {"name": "city", "schema": schema}},
            }))
            .expect("chat request"),
        );
        let tokenizer = hiding(&[]);
        let asked = |prompt: &str, start: Option<&str>, switch: bool| {
            let components = pool("kimi_k3", start);
            let worker = components.worker_registry.get_all().remove(0);
            let mut ctx =
                RequestContext::for_chat(Arc::clone(&chat), None, SERVED.into(), components);

            ctx.state.tokenizer = Some(Arc::clone(&tokenizer));
            ctx.state.workers = Some(WorkerSelection::Single {
                worker: worker.into(),
            });
            let asks = Asks::Chat(&chat);
            let prepared = prepare(&ctx, asks, &[], None, prompt, switch, &tokenizer, "test")
                .map_err(|response| response.status())
                .expect("nothing refused");
            ctx.state.parser_names = Some(prepared.names);
            ctx.state.prompt_thought = Some(prepared.prompt_thought);
            let reasoning = reasoning_decision(&ctx, SERVED, prompt, |_| switch).0;
            let decided = decide(&mut ctx, asks, &[], prompt, prepared.constraint, |_| {
                panic!("a JSON answer: no auto tag")
            })
            .map_err(|response| response.status())
            .expect("nothing refused");
            (decided.tool_constraints, decided.first_token, reasoning)
        };
        let mut wrong = Vec::new();
        for start in [Some("first_token"), Some("after_reasoning"), None] {
            for switch in [false, true] {
                let (constraint, first_token, reasoning) =
                    asked(&format!("{TURN}{OPENER}"), start, switch);
                let alone = constraint.as_ref().is_some_and(|(kind, tag)| {
                    let tag: serde_json::Value = serde_json::from_str(tag).unwrap_or_default();
                    let format = &tag["format"];
                    kind == "structural_tag"
                        && format["type"] == "sequence"
                        && format["elements"][0]["type"] == "json_schema"
                        && format["elements"][0]["json_schema"] == schema
                        && format["elements"][1]["type"] == "const_string"
                        && format["elements"].as_array().map(Vec::len) == Some(2)
                });
                if !(alone && first_token) || reasoning {
                    wrong.push(format!(
                        "inside the answer, a worker that starts at {start:?}, the switch \
                         {switch}: the first token {first_token}, the thought open \
                         {reasoning}, {constraint:?}"
                    ));
                }
            }
            let (constraint, first_token, reasoning) =
                asked(&format!("{TURN}<|open|>think<|sep|>"), start, true);
            let way_in = constraint
                .as_ref()
                .is_some_and(|(_, tag)| tag.contains(OPENER));
            if !way_in || !reasoning || first_token != (start == Some("first_token")) {
                wrong.push(format!(
                    "inside the thought, a worker that starts at {start:?}: the first token \
                     {first_token}, {constraint:?}"
                ));
            }
            for switch in [false, true] {
                let (_, _, reasoning) = asked(TURN, start, switch);
                if reasoning != switch {
                    wrong.push(format!(
                        "the turn alone, the switch {switch}: the thought open {reasoning}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn a_json_answer_and_an_owed_call_are_asked_whether_the_prompt_opened_the_answer() {
        const INSIDE: &str = "<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>";
        const PART: &str = "{\"city\":";
        let format = json!({"type": "json_schema",
            "json_schema": {"name": "city", "schema": {"type": "object"}}});
        let tokenizer = hiding(&[]);
        let mut wrong = Vec::new();
        for (ask, json_format, forced, continued, asked) in [
            ("no constraint", false, false, false, false),
            ("a JSON answer", true, false, false, true),
            ("a forced call", false, true, false, true),
            ("a forced call, a JSON format", true, true, false, true),
            ("a continued JSON answer", true, false, true, false),
            ("a continued forced call", false, true, true, false),
        ] {
            let mut body =
                json!({"model": SERVED, "messages": [{"role": "user", "content": "hi"}]});
            let mut prompt = INSIDE.to_string();
            if json_format {
                body["response_format"] = format.clone();
            }
            if continued {
                body["messages"] = json!([{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": PART}]);
                body["continue_final_message"] = json!(true);
                body["add_generation_prompt"] = json!(false);
                prompt.push_str(PART);
            }
            if forced {
                body["tool_choice"] = json!({"type": "function", "function": {"name": "lookup"}});
                body["tools"] = json!([{"type": "function", "function": {"name": "lookup",
                    "parameters": {"type": "object", "properties": {}}}}]);
            }
            let chat: Arc<ChatCompletionRequest> =
                Arc::new(serde_json::from_value(body).expect("chat request"));
            let tools = chat.tools.clone().unwrap_or_default();
            for switch in [false, true] {
                let mut ctx = RequestContext::for_chat(
                    Arc::clone(&chat),
                    None,
                    SERVED.into(),
                    pool("kimi_k3", None),
                );

                ctx.state.tokenizer = Some(Arc::clone(&tokenizer));
                let asks = Asks::Chat(&chat);
                let prepared = prepare(
                    &ctx, asks, &tools, None, &prompt, switch, &tokenizer, "test",
                )
                .map_err(|response| response.status())
                .expect("nothing refused");
                let opened = prepared
                    .prompt_thought
                    .is_some_and(|thought| thought.answer_opened);
                ctx.state.parser_names = Some(prepared.names);
                ctx.state.prompt_thought = Some(prepared.prompt_thought);
                let reasoning = reasoning_decision(&ctx, SERVED, &prompt, |_| switch).0;
                if opened != asked || reasoning != (!asked && switch) {
                    wrong.push(format!(
                        "{ask}, the switch {switch}: asked {opened}, the thought open {reasoning}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn an_owed_call_on_a_prompt_that_opened_the_answer_is_asked_from_inside_it() {
        const TURN: &str = "<|open|>message role=\"assistant\"<|sep|>";
        const OPENER: &str = "<|open|>response<|sep|>";
        let chat = forced(true);
        let tools = chat.tools.clone().unwrap_or_default();
        let tokenizer = hiding(&[]);
        let asked = |prompt: &str, start: Option<&str>, switch: bool| {
            let components = pool("kimi_k3", start);
            let worker = components.worker_registry.get_all().remove(0);
            let mut ctx =
                RequestContext::for_chat(Arc::clone(&chat), None, SERVED.into(), components);

            ctx.state.tokenizer = Some(Arc::clone(&tokenizer));
            ctx.state.workers = Some(WorkerSelection::Single {
                worker: worker.into(),
            });
            let asks = Asks::Chat(&chat);
            let prepared = prepare(&ctx, asks, &tools, None, prompt, switch, &tokenizer, "test")
                .map_err(|response| response.status())
                .expect("nothing refused");
            ctx.state.parser_names = Some(prepared.names);
            ctx.state.prompt_thought = Some(prepared.prompt_thought);
            let reasoning = reasoning_decision(&ctx, SERVED, prompt, |_| switch).0;
            let decided = decide(&mut ctx, asks, &tools, prompt, prepared.constraint, |_| {
                panic!("a forced call: no auto tag")
            })
            .map_err(|response| response.status())
            .expect("nothing refused");
            (decided.tool_constraints, decided.first_token, reasoning)
        };
        let inside = format!("{TURN}{OPENER}");
        let (mut tags, mut wrong) = (Vec::new(), Vec::new());
        for start in [Some("first_token"), Some("after_reasoning"), None] {
            for switch in [false, true] {
                let (tag, first_token, reasoning) = asked(&inside, start, switch);
                if !first_token || reasoning {
                    wrong.push(format!(
                        "inside the answer, a worker that starts at {start:?}, the switch \
                         {switch}: the first token {first_token}, the thought open {reasoning}"
                    ));
                }
                let (turn, at_once, _) = asked(TURN, start, switch);
                if turn == tag || (at_once && start != Some("first_token")) {
                    wrong.push(format!(
                        "the turn alone, a worker that starts at {start:?}, the switch {switch}: \
                         the first token {at_once}, the tag from inside the answer {}",
                        turn == tag
                    ));
                }
                tags.push(tag.expect("a tag from inside the answer"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        tags.dedup();
        assert_eq!(tags.len(), 1, "one tag from inside the answer");
        assert_eq!(tags[0].0, "structural_tag");
    }

    #[test]
    fn a_forced_calls_reader_starts_where_the_models_workers_start_a_grammar() {
        const OBJECT: &str = r#"{"type":"object","properties":{}}"#;
        for (start, separated, schema, replayed, opener) in [
            (Some("first_token"), true, OBJECT, "", None),
            (Some("after_reasoning"), true, OBJECT, THINKING, None),
            (None, true, OBJECT, THINKING, Some(b'{')),
            (None, true, "{}", THINKING, Some(b'{')),
            (None, false, OBJECT, THINKING, Some(b'{')),
            (None, false, "{}", "", None),
        ] {
            let case = format!("{start:?}, separated {separated}, {schema}");
            let chat = forced(separated);
            let mut ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                pool("inkling", start),
            );

            let schema = ToolConstraint::JsonSchema(schema.to_string());
            let decided = decide(
                &mut ctx,
                Asks::Chat(&chat),
                &[],
                THINKING,
                Ok(symphony::Prepared::from(Some(schema))),
                |_| panic!("the policy is requested: no auto tag"),
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            let assignment = decided.assignment;
            assert_eq!(assignment.table(), "inkling", "{case}");
            assert_eq!(assignment.forcing.as_deref(), Some("lookup"), "{case}");
            assert_eq!(assignment.prompt, replayed, "{case}");
            assert_eq!(assignment.opener, opener, "{case}");
        }
    }

    #[test]
    fn preparation_keeps_what_the_models_workers_say_until_the_membership_changes() {
        let components = pool("inkling", Some("first_token"));
        let tokenizer = hiding(&["<|content_thinking|>", "<|end_message|>"]);
        let chat = forced(true);
        let tools = chat.tools.clone().unwrap_or_default();
        let names = || {
            let ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(&components),
            );

            prepare(
                &ctx,
                Asks::Chat(&chat),
                &tools,
                None,
                THINKING,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("nothing refused")
            .names
        };
        let kept = || {
            components
                .worker_registry
                .model_routing_snapshot(SERVED)
                .expect("a served model")
                .labels(SERVED, |_| {
                    panic!("preparation kept nothing on the snapshot")
                })
                .cloned()
                .expect("kept under the request's spelling")
        };
        let inkling = Names {
            table: None,
            tool: None,
            reasoning: Some("inkling".to_string()),
        };
        assert_eq!(names(), inkling);
        assert_eq!(
            kept(),
            ModelLabels {
                table: None,
                tool_parser: None,
                reasoning_parser: Some("inkling".to_string()),
                grammar_start: ::symphony::grammar::GrammarStart::FirstToken,
                backend: utils::TagBackend::Xgrammar,
                vocabulary: utils::TagVocabulary::Current,
            }
        );
        assert_eq!(names(), inkling, "the next request reads the kept answers");

        let joining = BasicWorkerBuilder::new("grpc://engine-2:50051")
            .model(
                ModelCard::new(SERVED)
                    .with_reasoning_parser("inkling")
                    .with_tool_parser("json"),
            )
            .worker_type(WorkerType::Regular)
            .label(WorkerGrammarStart::LABEL, "after_reasoning");
        components
            .worker_registry
            .register(Arc::new(joining.build()));
        let joined = Names {
            tool: Some("json".to_string()),
            ..inkling
        };
        assert_eq!(names(), joined);
        assert_eq!(
            kept(),
            ModelLabels {
                table: None,
                tool_parser: joined.tool,
                reasoning_parser: joined.reasoning,
                grammar_start: ::symphony::grammar::GrammarStart::Either,
                backend: utils::TagBackend::Xgrammar,
                vocabulary: utils::TagVocabulary::Current,
            }
        );
    }

    #[test]
    fn preparation_keeps_the_table_the_cards_mark_until_the_membership_changes() {
        let components = pool("inkling", Some("first_token"));
        let tokenizer = hiding(&["<|content_thinking|>", "<|end_message|>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(
                json!({"model": SERVED, "messages": [{"role": "user", "content": "hi"}]}),
            )
            .expect("chat request"),
        );
        let table = || {
            let ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(&components),
            );

            prepare(
                &ctx,
                Asks::Chat(&chat),
                &[],
                None,
                THINKING,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("nothing refused")
            .names
            .table
        };
        let kept = || {
            components
                .worker_registry
                .model_routing_snapshot(SERVED)
                .expect("a served model")
                .labels(SERVED, |_| {
                    panic!("preparation kept nothing on the snapshot")
                })
                .cloned()
                .expect("kept under the request's spelling")
                .table
        };
        let marked = Some(::symphony::formats::Table::GptOss);
        assert_eq!(table(), None);
        assert_eq!(kept(), None);

        let joining = BasicWorkerBuilder::new("grpc://engine-2:50051")
            .model(ModelCard::new(SERVED).with_hf_model_type("gpt_oss"))
            .worker_type(WorkerType::Regular);
        components
            .worker_registry
            .register(Arc::new(joining.build()));
        assert_eq!(
            table(),
            marked,
            "the request after the join walks the workers"
        );
        assert_eq!(kept(), marked);
        assert_eq!(table(), marked, "the next request reads the kept mark");

        components
            .worker_registry
            .remove_by_url("grpc://engine-2:50051");
        assert_eq!(table(), None, "the mark leaves with the worker");
        assert_eq!(kept(), None);
    }

    #[test]
    fn a_kept_forced_call_is_not_read_once_the_models_workers_start_the_grammar_elsewhere() {
        use ::symphony::grammar::GrammarStart;

        use crate::routers::grpc::utils::{forced_calls, prepare_tools, PREPARED_TOOLS_SERIAL};

        let _serial = PREPARED_TOOLS_SERIAL
            .lock()
            .expect("the table's tests run one at a time");
        let tokenizer = hiding(&["<think>", "</think>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL, "messages": [{"role": "user", "content": "hi"}],
                "separate_reasoning": true,
                "tool_choice": "required",
                "tools": [
                    {"type": "function", "function": {"name": "kept_start_lookup",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
                    {"type": "function", "function": {"name": "kept_start_fetch",
                        "parameters": {"type": "object", "properties": {}}}},
                ],
            }))
            .expect("chat request"),
        );
        let tools = chat.tools.clone().unwrap_or_default();
        let asked = |components: &Arc<SharedComponents>| {
            let ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                MODEL.into(),
                Arc::clone(components),
            );

            let prepared = prepare(
                &ctx,
                Asks::Chat(&chat),
                &tools,
                forced_calls(&tools).as_deref(),
                PROMPT,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            format!("{:?} {}", prepared.constraint, prepared.json_schema)
        };
        let join = |components: &Arc<SharedComponents>| {
            let joining = BasicWorkerBuilder::new("grpc://engine-2:50051")
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Regular)
                .label(WorkerGrammarStart::LABEL, "after_reasoning");
            components
                .worker_registry
                .register(Arc::new(joining.build()));
        };

        assert!(forced_calls(&tools).is_none());
        let unkept = pool_of(
            ModelCard::new(MODEL),
            &[(WorkerGrammarStart::LABEL, "first_token")],
        );
        let alone = asked(&unkept);
        join(&unkept);
        let joined = asked(&unkept);
        assert!(
            forced_calls(&tools).is_none(),
            "a constraint alone keeps no set"
        );
        assert_ne!(alone, joined, "the start moves the constraint");

        prepare_tools(&tools).expect("prepared");
        let calls = forced_calls(&tools).expect("the template's preparation kept the set");
        let starts =
            || -> Vec<GrammarStart> { calls.kept().into_iter().map(|(start, _)| start).collect() };
        let components = pool_of(
            ModelCard::new(MODEL),
            &[(WorkerGrammarStart::LABEL, "first_token")],
        );
        assert_eq!(asked(&components), alone, "the request that builds");
        assert_eq!(starts(), [GrammarStart::FirstToken]);
        assert_eq!(asked(&components), alone, "the request that reads");
        assert_eq!(starts(), [GrammarStart::FirstToken]);
        join(&components);
        assert_eq!(
            asked(&components),
            joined,
            "the first request behind the join builds its own"
        );
        assert_eq!(starts(), [GrammarStart::FirstToken, GrammarStart::Either]);
        assert_eq!(asked(&components), joined, "the next reads it");
        assert_eq!(starts(), [GrammarStart::FirstToken, GrammarStart::Either]);
        let kept = calls.kept();
        assert_ne!(
            kept.first().map(|(_, text)| text),
            kept.last().map(|(_, text)| text),
            "each start keeps its own text"
        );
    }

    #[test]
    fn a_forced_call_a_schema_only_backend_cannot_spell_keeps_nothing() {
        use crate::routers::grpc::utils::{forced_calls, prepare_tools, PREPARED_TOOLS_SERIAL};

        let _serial = PREPARED_TOOLS_SERIAL
            .lock()
            .expect("the table's tests run one at a time");
        let tokenizer = hiding(&["<|content_thinking|>", "<|end_message|>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED, "messages": [{"role": "user", "content": "hi"}],
                "separate_reasoning": true,
                "tool_choice": "required",
                "tools": [
                    {"type": "function", "function": {"name": "unkept_schema_lookup",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
                    {"type": "function", "function": {"name": "unkept_schema_fetch",
                        "parameters": {"type": "object", "properties": {}}}},
                ],
            }))
            .expect("chat request"),
        );
        let tools = chat.tools.clone().unwrap_or_default();
        let asked = |components: &Arc<SharedComponents>| {
            let ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(components),
            );

            let prepared = prepare(
                &ctx,
                Asks::Chat(&chat),
                &tools,
                forced_calls(&tools).as_deref(),
                THINKING,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            assert!(
                prepared.json_schema,
                "the forced-call schema, not a tag: {:?}",
                prepared.constraint
            );
            format!("{:?}", prepared.constraint)
        };

        let outlines = || {
            pool_of(
                ModelCard::new(SERVED).with_reasoning_parser("inkling"),
                &[
                    (WorkerGrammarStart::LABEL, "first_token"),
                    (utils::TagVocabulary::LABEL, utils::TagVocabulary::OUTLINES),
                ],
            )
        };
        assert!(forced_calls(&tools).is_none());
        let unkept = asked(&outlines());

        prepare_tools(&tools).expect("prepared");
        let calls = forced_calls(&tools).expect("the template's preparation kept the set");
        let components = outlines();
        for request in ["the first request", "the next"] {
            assert_eq!(asked(&components), unkept, "{request}");
            assert!(
                calls.kept().is_empty(),
                "{request}: no tag spelled for the backend to keep"
            );
        }
    }

    #[test]
    fn an_inkling_first_token_forced_call_caches_its_tag_and_enables_call_quote_tracking() {
        use crate::routers::grpc::utils::{forced_calls, prepare_tools, PREPARED_TOOLS_SERIAL};

        let _serial = PREPARED_TOOLS_SERIAL
            .lock()
            .expect("the table's tests run one at a time");
        let tokenizer = hiding(&["<|content_thinking|>", "<|end_message|>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED, "messages": [{"role": "user", "content": "hi"}],
                "separate_reasoning": true,
                "tool_choice": {"type": "function", "function": {"name": "inkling_quoted_lookup"}},
                "tools": [
                    {"type": "function", "function": {"name": "inkling_quoted_lookup",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}},
                                       "required": ["q"]}}},
                ],
            }))
            .expect("chat request"),
        );
        let tools = chat.tools.clone().unwrap_or_default();
        prepare_tools(&tools).expect("prepared");
        let calls = forced_calls(&tools).expect("prepared set");

        let components = pool("inkling", Some("first_token"));
        let mut ctx = RequestContext::for_chat(
            Arc::clone(&chat),
            None,
            SERVED.into(),
            Arc::clone(&components),
        );
        let prepared = prepare(
            &ctx,
            Asks::Chat(&chat),
            &tools,
            Some(&calls),
            THINKING,
            false,
            &tokenizer,
            "test",
        )
        .map_err(|response| response.status())
        .expect("nothing refused");
        assert!(!prepared.json_schema, "xgrammar uses the structural tag");
        assert_eq!(calls.kept().len(), 1, "xgrammar caches the forced tag");

        let decided = decide(
            &mut ctx,
            Asks::Chat(&chat),
            &tools,
            THINKING,
            prepared.constraint,
            |_| Auto {
                request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                reasoning_open: true,
                thought_closed: false,
            },
        )
        .map_err(|response| response.status())
        .expect("decided");
        assert!(
            decided.assignment.json_calls,
            "forced tag enables call quote tracking"
        );
        assert!(
            !decided.assignment.json_answer,
            "no json response_format asked"
        );
    }

    #[test]
    fn a_schema_only_worker_falls_back_to_json_schema_for_qwen3_forced_calls() {
        use crate::routers::grpc::utils::{forced_calls, prepare_tools, PREPARED_TOOLS_SERIAL};

        let _serial = PREPARED_TOOLS_SERIAL
            .lock()
            .expect("the table's tests run one at a time");
        let tokenizer = hiding(&["<think>", "</think>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": {"type": "function", "function": {"name": "qwen3_backend_lookup"}},
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "qwen3_backend_lookup",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }],
            }))
            .expect("chat request"),
        );
        let tools = chat.tools.clone().unwrap_or_default();
        prepare_tools(&tools).expect("prepared");
        let calls = forced_calls(&tools).expect("prepared set");

        // Cache the xgrammar structural tag first so schema-only pools prove ForcedCallKey.backend
        // isolates them from the cached xgrammar tag.
        let xgrammar = pool_of(
            ModelCard::new(SERVED).with_tool_parser("qwen3"),
            &[(WorkerGrammarStart::LABEL, "first_token")],
        );
        let ctx = RequestContext::for_chat(
            Arc::clone(&chat),
            None,
            SERVED.into(),
            Arc::clone(&xgrammar),
        );
        let prepared = prepare(
            &ctx,
            Asks::Chat(&chat),
            &tools,
            Some(&calls),
            "<|im_start|>assistant\n",
            false,
            &tokenizer,
            "test",
        )
        .map_err(|response| response.status())
        .expect("nothing refused");
        assert!(!prepared.json_schema, "xgrammar keeps the structural tag");
        assert_eq!(calls.kept().len(), 1, "xgrammar caches the structural tag");

        for label in [
            (utils::TagVocabulary::LABEL, utils::TagVocabulary::OUTLINES),
            (
                utils::TagVocabulary::LABEL,
                utils::TagVocabulary::LLGUIDANCE,
            ),
            (utils::TagBackend::LABEL, "outlines"),
            (utils::TagBackend::LABEL, "lm-format-enforcer"),
        ] {
            let components = pool_of(
                ModelCard::new(SERVED).with_tool_parser("qwen3"),
                &[(WorkerGrammarStart::LABEL, "first_token"), label],
            );
            let mut ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(&components),
            );
            let prepared = prepare(
                &ctx,
                Asks::Chat(&chat),
                &tools,
                Some(&calls),
                "<|im_start|>assistant\n",
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("nothing refused");
            assert!(
                prepared.json_schema,
                "{label:?}: schema-only worker keeps JSON schema fallback"
            );
            assert_eq!(
                calls.kept().len(),
                1,
                "{label:?}: cached xgrammar tag is untouched and never reused"
            );
            let decided = decide(
                &mut ctx,
                Asks::Chat(&chat),
                &tools,
                "<|im_start|>assistant\n",
                prepared.constraint,
                |_| Auto {
                    request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                    reasoning_open: false,
                    thought_closed: false,
                },
            )
            .map_err(|response| response.status())
            .expect("decided");
            assert_eq!(
                decided
                    .tool_constraints
                    .as_ref()
                    .map(|(kind, _)| kind.as_str()),
                Some("json_schema"),
                "{label:?}: wire constraint is json_schema"
            );
            assert_eq!(
                decided.assignment.forcing.as_deref(),
                Some("qwen3_backend_lookup"),
                "{label:?}: forced JSON reader assigned"
            );
        }
    }

    #[test]
    fn a_required_call_fallback_refuses_dangling_references_on_schema_only_workers() {
        let tokenizer = hiding(&["<think>", "</think>"]);
        let outlines = pool_of(
            ModelCard::new(SERVED).with_tool_parser("qwen3"),
            &[
                (WorkerGrammarStart::LABEL, "first_token"),
                (utils::TagVocabulary::LABEL, utils::TagVocabulary::OUTLINES),
            ],
        );
        let req = |choice: serde_json::Value| -> Arc<ChatCompletionRequest> {
            Arc::new(
                serde_json::from_value(json!({
                    "model": SERVED,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tool_choice": choice,
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "parameters": {
                                "type": "object",
                                "properties": {"place": {"$ref": "#/definitions/place"}},
                                "definitions": {"place": {"type": "string"}},
                            },
                        },
                    }],
                }))
                .expect("chat request"),
            )
        };

        let required = req(json!("required"));
        let tools = required.tools.clone().unwrap_or_default();
        let ctx = RequestContext::for_chat(
            Arc::clone(&required),
            None,
            SERVED.into(),
            Arc::clone(&outlines),
        );
        let err = prepare(
            &ctx,
            Asks::Chat(&required),
            &tools,
            None,
            "<|im_start|>assistant\n",
            false,
            &tokenizer,
            "test",
        )
        .map(|_| ())
        .expect_err("dangling #/definitions ref must be refused");
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);

        // Named tool forwards parameters verbatim, so even a local `$anchor` + `$ref: "#place"`
        // stays valid and must not be rejected by the wrapped-list relocation check.
        let anchor_req: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {
                            "type": "object",
                            "$defs": {"city": {"$anchor": "place", "type": "string"}},
                            "properties": {"place": {"$ref": "#place"}},
                        },
                    },
                }],
            }))
            .expect("anchor chat request"),
        );
        let anchor_tools = anchor_req.tools.clone().unwrap_or_default();
        let ctx_anchor = RequestContext::for_chat(
            Arc::clone(&anchor_req),
            None,
            SERVED.into(),
            Arc::clone(&outlines),
        );
        let anchor_prepared = prepare(
            &ctx_anchor,
            Asks::Chat(&anchor_req),
            &anchor_tools,
            None,
            "<|im_start|>assistant\n",
            false,
            &tokenizer,
            "test",
        )
        .map_err(|response| response.status())
        .expect("named tool with local $anchor ref must succeed");
        assert!(anchor_prepared.json_schema);

        // Named tool passes parameters directly without wrapping, so references stay intact.
        let named = req(json!({"type": "function", "function": {"name": "lookup"}}));
        let ctx = RequestContext::for_chat(
            Arc::clone(&named),
            None,
            SERVED.into(),
            Arc::clone(&outlines),
        );
        let prepared = prepare(
            &ctx,
            Asks::Chat(&named),
            &tools,
            None,
            "<|im_start|>assistant\n",
            false,
            &tokenizer,
            "test",
        )
        .map_err(|response| response.status())
        .expect("named tool preserves #/definitions ref");
        assert!(prepared.json_schema);
    }

    #[test]
    fn a_first_token_json_answer_with_open_thought_refuses_outlines_and_pins_xgrammar_retries() {
        let tokenizer = hiding(&["<think>", "</think>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "reply",
                        "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
                    },
                },
            }))
            .expect("chat request"),
        );
        let open_thought = "<|im_start|>assistant\n<think>\n";
        let closed_thought = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

        // First-token Outlines / LLGuidance with open <think> must refuse (HTTP 400) rather than
        // returning bare JSON trapped inside reasoning_content.
        for vocab in [
            utils::TagVocabulary::OUTLINES,
            utils::TagVocabulary::LLGUIDANCE,
        ] {
            let components = pool_of(
                ModelCard::new(SERVED)
                    .with_tool_parser("qwen3")
                    .with_reasoning_parser("qwen3"),
                &[
                    (WorkerGrammarStart::LABEL, "first_token"),
                    (utils::TagVocabulary::LABEL, vocab),
                ],
            );
            let mut ctx = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(&components),
            );
            let prepared = prepare(
                &ctx,
                Asks::Chat(&chat),
                &[],
                None,
                open_thought,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("prepared");
            let worker = components
                .worker_registry
                .get_all()
                .into_iter()
                .next()
                .expect("worker");
            ctx.state.workers = Some(WorkerSelection::Single {
                worker: worker.into(),
            });
            let err = decide(
                &mut ctx,
                Asks::Chat(&chat),
                &[],
                open_thought,
                prepared.constraint,
                |_| Auto {
                    request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                    reasoning_open: true,
                    thought_closed: false,
                },
            )
            .map(|_| ())
            .expect_err("open thought on first_token schema-only worker must fail");
            assert_eq!(err.status(), StatusCode::BAD_REQUEST, "{vocab}");

            // With closed thought (no framing needed), the standalone JSON answer succeeds.
            let mut ctx_closed = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(&components),
            );
            let prepared_closed = prepare(
                &ctx_closed,
                Asks::Chat(&chat),
                &[],
                None,
                closed_thought,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("prepared closed");
            let worker = components
                .worker_registry
                .get_all()
                .into_iter()
                .next()
                .expect("worker");
            ctx_closed.state.workers = Some(WorkerSelection::Single {
                worker: worker.into(),
            });
            decide(
                &mut ctx_closed,
                Asks::Chat(&chat),
                &[],
                closed_thought,
                prepared_closed.constraint,
                |_| Auto {
                    request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                    reasoning_open: false,
                    thought_closed: true,
                },
            )
            .map_err(|response| response.status())
            .expect("standalone JSON answer works on schema-only worker");
        }

        // Xgrammar first-token answer sets constraint_decided_on so retries exclude outlines/llguidance
        // while still admitting xgrammar workers with other starts.
        let xgrammar = pool_of(
            ModelCard::new(SERVED)
                .with_tool_parser("qwen3")
                .with_reasoning_parser("qwen3"),
            &[(WorkerGrammarStart::LABEL, "first_token")],
        );
        let mut ctx = RequestContext::for_chat(
            Arc::clone(&chat),
            None,
            SERVED.into(),
            Arc::clone(&xgrammar),
        );
        let prepared = prepare(
            &ctx,
            Asks::Chat(&chat),
            &[],
            None,
            open_thought,
            false,
            &tokenizer,
            "test",
        )
        .map_err(|response| response.status())
        .expect("prepared xgrammar");
        let worker = xgrammar
            .worker_registry
            .get_all()
            .into_iter()
            .next()
            .expect("worker");
        ctx.state.workers = Some(WorkerSelection::Single {
            worker: worker.into(),
        });
        decide(
            &mut ctx,
            Asks::Chat(&chat),
            &[],
            open_thought,
            prepared.constraint,
            |_| Auto {
                request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                reasoning_open: true,
                thought_closed: false,
            },
        )
        .map_err(|response| response.status())
        .expect("xgrammar answer succeeds");
        let decided_on = ctx
            .state
            .constraint_decided_on
            .expect("answer pins retry backend");
        let peer_xgr = BasicWorkerBuilder::new("grpc://xgr2:50051")
            .label(WorkerGrammarStart::LABEL, "after_reasoning")
            .build();
        let peer_out = BasicWorkerBuilder::new("grpc://out:50051")
            .label(WorkerGrammarStart::LABEL, "first_token")
            .label(utils::TagVocabulary::LABEL, utils::TagVocabulary::OUTLINES)
            .build();
        assert!(decided_on.decides_alike(&peer_xgr));
        assert!(!decided_on.decides_alike(&peer_out));

        // Optional framing (MiniMax M3 adaptive prompt starting in content) keeps bare-JSON
        // fallback on Outlines and LLGuidance instead of returning HTTP 400.
        for vocab in [
            utils::TagVocabulary::OUTLINES,
            utils::TagVocabulary::LLGUIDANCE,
        ] {
            let minimax = pool_of(
                ModelCard::new(SERVED)
                    .with_tool_parser("minimax_m3")
                    .with_reasoning_parser("minimax_m3"),
                &[
                    (WorkerGrammarStart::LABEL, "first_token"),
                    (utils::TagVocabulary::LABEL, vocab),
                ],
            );
            let mut ctx_mm = RequestContext::for_chat(
                Arc::clone(&chat),
                None,
                SERVED.into(),
                Arc::clone(&minimax),
            );
            let prompt_mm = "]~b]user\nhi[e~[\n]~b]ai\n";
            let prep_mm = prepare(
                &ctx_mm,
                Asks::Chat(&chat),
                &[],
                None,
                prompt_mm,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|response| response.status())
            .expect("minimax prepared");
            let worker = minimax
                .worker_registry
                .get_all()
                .into_iter()
                .next()
                .expect("worker");
            ctx_mm.state.workers = Some(WorkerSelection::Single {
                worker: worker.into(),
            });
            decide(
                &mut ctx_mm,
                Asks::Chat(&chat),
                &[],
                prompt_mm,
                prep_mm.constraint,
                |_| Auto {
                    request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                    reasoning_open: false,
                    thought_closed: false,
                },
            )
            .map_err(|response| response.status())
            .expect("optional framing on MiniMax M3 keeps bare JSON fallback");
        }
    }

    #[test]
    fn pd_outlines_prefill_with_xgrammar_decode_uses_schema_fallback_not_structural_tag() {
        let registry = Arc::new(WorkerRegistry::new());
        let card = ModelCard::new(MODEL);
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prefill:50051")
                .worker_type(WorkerType::Prefill)
                .model(card.clone())
                .label(WorkerGrammarStart::LABEL, "first_token")
                .label(utils::TagBackend::LABEL, "outlines")
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:50051")
                .worker_type(WorkerType::Decode)
                .model(card)
                .label(WorkerGrammarStart::LABEL, "first_token")
                .label(utils::TagBackend::LABEL, "xgrammar")
                .build(),
        );
        registry.register(Arc::clone(&prefill)).expect("prefill");
        registry.register(Arc::clone(&decode)).expect("decode");
        let comps = components_over(Arc::new(TokenizerRegistry::new()), registry);
        let tokenizer = hiding(&["<think>", "</think>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": "required",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    },
                }],
            }))
            .expect("chat request"),
        );
        let tools = chat.effective_tool_list();
        let mut ctx = RequestContext::for_chat(Arc::clone(&chat), None, MODEL.into(), comps);
        let prep = prepare(
            &ctx,
            Asks::Chat(&chat),
            &tools,
            None,
            PROMPT,
            false,
            &tokenizer,
            "test",
        )
        .map_err(|r| r.status())
        .expect("prepared");
        assert!(
            prep.json_schema,
            "RoutingSnapshot::tag_backend sees outlines PD prefill and prepares json_schema fallback"
        );
        ctx.state.workers = Some(WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: decode.into(),
            runtime_type: RuntimeType::Sglang,
        });
        let dec = decide(
            &mut ctx,
            Asks::Chat(&chat),
            &tools,
            PROMPT,
            prep.constraint,
            |_| Auto {
                request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                reasoning_open: true,
                thought_closed: false,
            },
        )
        .map_err(|r| r.status())
        .expect("decided");
        assert_eq!(
            dec.tool_constraints.as_ref().map(|(k, _)| k.as_str()),
            Some("json_schema"),
            "PD pair with outlines prefill must never send structural_tag to prefill"
        );
    }

    #[test]
    fn inkling_first_token_open_thought_falls_back_to_json_schema_with_outlines_pd_prefill() {
        let card = ModelCard::new(SERVED)
            .with_tool_parser("inkling")
            .with_reasoning_parser("inkling");
        let tokenizer = hiding(&["<|content_thinking|>", "<|end_message|>"]);
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "separate_reasoning": true,
                "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
                    },
                }],
            }))
            .expect("inkling chat request"),
        );
        let tools = chat.effective_tool_list();

        for (prefill_backend, expect_kind, expect_json_calls) in [
            ("xgrammar", "structural_tag", true),
            ("outlines", "json_schema", false),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            let prefill: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://inkling-pre:50051")
                    .worker_type(WorkerType::Prefill)
                    .model(card.clone())
                    .label(WorkerGrammarStart::LABEL, "first_token")
                    .label(utils::TagBackend::LABEL, prefill_backend)
                    .build(),
            );
            let decode: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://inkling-dec:50051")
                    .worker_type(WorkerType::Decode)
                    .model(card.clone())
                    .label(WorkerGrammarStart::LABEL, "first_token")
                    .label(utils::TagBackend::LABEL, "xgrammar")
                    .build(),
            );
            registry.register(Arc::clone(&prefill)).expect("prefill");
            registry.register(Arc::clone(&decode)).expect("decode");
            let mut comps =
                components_over(Arc::new(TokenizerRegistry::new()), Arc::clone(&registry));
            Arc::get_mut(&mut comps)
                .expect("not shared yet")
                .parser_resolver = utils::ParserResolver::with_flags(registry, None, None);

            let mut ctx = RequestContext::for_chat(Arc::clone(&chat), None, SERVED.into(), comps);
            let prep = prepare(
                &ctx,
                Asks::Chat(&chat),
                &tools,
                None,
                THINKING,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|r| r.status())
            .expect("prepared inkling PD");
            assert_eq!(
                prep.reading.as_ref().expect("inkling reading").0.name(),
                "inkling",
                "{prefill_backend}: ParserResolver must select Table::Inkling"
            );
            assert_eq!(
                prep.json_schema,
                expect_kind == "json_schema",
                "{prefill_backend}"
            );
            ctx.state.workers = Some(WorkerSelection::Disaggregated {
                encode_assignments: None,
                prefill,
                decode: decode.into(),
                runtime_type: RuntimeType::Sglang,
            });
            let dec = decide(
                &mut ctx,
                Asks::Chat(&chat),
                &tools,
                THINKING,
                prep.constraint,
                |_| Auto {
                    request: AutoRequest::Chat(Arc::clone(&chat), ProviderProfile::Generic),
                    reasoning_open: true,
                    thought_closed: false,
                },
            )
            .map_err(|r| r.status())
            .expect("decided inkling PD");
            assert_eq!(dec.assignment.table(), "inkling", "{prefill_backend}");
            assert_eq!(
                dec.tool_constraints.as_ref().map(|(k, _)| k.as_str()),
                Some(expect_kind),
                "{prefill_backend}"
            );
            assert_eq!(
                dec.assignment.json_calls, expect_json_calls,
                "{prefill_backend}"
            );
        }
    }

    #[test]
    fn client_regex_overriding_forced_schema_keeps_json_calls_off_so_trailing_text_survives() {
        use ::symphony::adapt::chat;

        let prompt = "<|im_start|>assistant\n";
        let tokenizer = hiding(&["<think>", "</think>"]);
        let chat_req: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "regex": ".*",
                "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    },
                }],
            }))
            .expect("regex chat request"),
        );
        let tools = chat_req.effective_tool_list();
        let card = ModelCard::new(SERVED)
            .with_tool_parser("qwen3")
            .with_reasoning_parser("qwen3");

        for (backend, runtime, expect_json_calls) in [
            ("outlines", RuntimeType::Sglang, false),
            ("xgrammar", RuntimeType::Sglang, false),
            ("xgrammar", RuntimeType::Vllm, true),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://engine:50051")
                    .worker_type(WorkerType::Regular)
                    .runtime_type(runtime)
                    .model(card.clone())
                    .label(WorkerGrammarStart::LABEL, "after_reasoning")
                    .label(utils::TagBackend::LABEL, backend)
                    .build(),
            );
            registry.register(Arc::clone(&worker)).expect("worker");
            let mut comps =
                components_over(Arc::new(TokenizerRegistry::new()), Arc::clone(&registry));
            Arc::get_mut(&mut comps)
                .expect("not shared yet")
                .parser_resolver = utils::ParserResolver::with_flags(registry, None, None);

            let mut ctx =
                RequestContext::for_chat(Arc::clone(&chat_req), None, SERVED.into(), comps);
            let prep = prepare(
                &ctx,
                Asks::Chat(&chat_req),
                &tools,
                None,
                prompt,
                false,
                &tokenizer,
                "test",
            )
            .map_err(|r| r.status())
            .expect("prepared");
            ctx.state.workers = Some(WorkerSelection::Single {
                worker: worker.into(),
            });
            let dec = decide(
                &mut ctx,
                Asks::Chat(&chat_req),
                &tools,
                prompt,
                prep.constraint,
                |_| Auto {
                    request: AutoRequest::Chat(Arc::clone(&chat_req), ProviderProfile::Generic),
                    reasoning_open: false,
                    thought_closed: false,
                },
            )
            .map_err(|r| r.status())
            .expect("decided");
            assert!(dec.assignment.forcing.is_none(), "{backend}/{runtime:?}");
            assert_eq!(
                dec.assignment.json_calls, expect_json_calls,
                "{backend}/{runtime:?}"
            );
            if !expect_json_calls {
                let mut events = ::symphony::Events::new();
                let mut flushed = symphony::Delta::default();
                let mut reader = symphony::Reader::new(
                    &dec.assignment,
                    chat_req.tools.clone().unwrap_or_default(),
                    &mut events,
                )
                .expect("reader");
                reader
                    .tail(
                        r#"<tool_call>{"name":"lookup","arguments":{"q":"x</tool_call>after"#
                            .to_string(),
                        &mut flushed,
                        &mut events,
                    )
                    .expect("tail");
                reader
                    .end(
                        ::symphony::EngineFinish::Stop,
                        symphony::telemetry::Who {
                            request_id: "r1",
                            model: SERVED,
                            choice: 0,
                        },
                        &mut events,
                    )
                    .expect("end");
                let choice = chat::message(0, &events);
                assert!(
                    choice
                        .message
                        .content
                        .as_deref()
                        .is_some_and(|text| text.ends_with("after")),
                    "{backend}/{runtime:?}: trailing text after </tool_call> must not be swallowed: {:?}",
                    choice.message.content
                );
            }
        }
    }
}
