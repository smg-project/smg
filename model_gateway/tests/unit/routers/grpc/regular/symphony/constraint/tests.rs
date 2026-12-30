use openai_protocol::worker::GrammarStart;

use super::*;
use crate::routers::grpc::regular::symphony::testing::{assign, constraint, *};

/// A chat request's `auto` tag request, under the profile its own model name selects.
fn auto_chat(request: ChatCompletionRequest) -> AutoRequest {
    let provider = ProviderProfile::for_model(&request.model);
    AutoRequest::Chat(Arc::new(request), provider)
}

/// A tag the worker's grammar backend has no spelling of counts as a tag the table does not
/// have: a registry table's request goes out as before, whatever it asked (the older registry
/// decides a forced call or an answer, `auto` asks for no constraint); the response template's
/// table refuses by the backend's name, as it refuses a tag it lacks. Every worker spells for
/// xgrammar today, so the rule is pinned on the helper that takes the spelling's refusal.
#[test]
fn an_unspelled_tag_counts_as_a_tag_the_table_does_not_have() {
    for backend in [GrammarBackend::Llguidance, GrammarBackend::Outlines] {
        let unspelled = Unspelled { backend };
        assert!(
            matches!(
                unspelled_tag(unspelled, false, "m", "a forced call"),
                Ok(None)
            ),
            "a registry table leaves the request as it was"
        );
        let refused = unspelled_tag(unspelled, true, "m", "a forced call")
            .expect_err("the response template's table refuses");
        let words = refused.to_string();
        assert!(words.contains(backend.name()), "{words}");
        assert!(words.contains("model 'm'"), "{words}");
        assert!(words.contains("a forced call"), "{words}");
    }
}

#[test]
fn a_forced_call_leaves_the_untabled_schema_out() {
    let schema =
        json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]});
    let request = |choice: Option<Value>| -> CreateMessageRequest {
        let mut body = json!({
            "model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        });
        if let Some(choice) = choice {
            body["tool_choice"] = choice;
        }
        serde_json::from_value(body).expect("a Messages request")
    };
    let tools: Vec<Tool> = serde_json::from_value(json!([
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
    ]))
    .expect("a tool");
    let asks = |request: &CreateMessageRequest| {
        Asks::for_messages(request, false)
            .untabled_answer_schema(&tools)
            .map(Cow::into_owned)
    };
    assert_eq!(asks(&request(None)), Some(schema.clone()));
    assert_eq!(
        asks(&request(Some(json!({"type": "auto"})))),
        Some(schema.clone())
    );
    assert_eq!(asks(&request(Some(json!({"type": "any"})))), None);
    assert_eq!(
        asks(&request(Some(json!({"type": "tool", "name": "lookup"})))),
        None
    );
    assert_eq!(
        asks(&request(Some(
            json!({"type": "tool", "name": "web_search"})
        ))),
        Some(schema.clone()),
        "a choice naming a tool outside the callable ones forces no call to them"
    );
    let forced = request(Some(json!({"type": "any"})));
    assert_eq!(
        Asks::for_messages(&forced, false)
            .untabled_answer_schema(&[])
            .map(Cow::into_owned),
        Some(schema.clone()),
        "no callable tool: the choice forces nothing"
    );
}

#[test]
fn a_messages_output_format_is_the_answers_schema_as_a_chat_response_format_is() {
    let deepseek = names(Some("deepseek_v4"), Some("deepseek_v4"));
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    let chat = request(json!({"response_format": {
        "type": "json_schema",
        "json_schema": {"name": "city", "schema": schema},
    }}));
    let messages: CreateMessageRequest = serde_json::from_value(json!({
        "model": "Qwen/Qwen3-8B", "max_tokens": 16, "messages": [],
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }))
    .expect("a Messages request");
    let answer_of = |asks| {
        let prepared = super::constraint(
            &deepseek,
            asks,
            &[],
            true,
            false,
            symphony::GrammarStart::Either,
            TagVocabulary::Current,
            &templates(),
        );
        let Ok(Prepared::Answer(answer)) = prepared else {
            panic!("the answer's tag, not {prepared:?}");
        };
        answer
    };
    let for_chat = answer_of(Asks::Chat(&chat));
    let for_messages = answer_of(Asks::for_messages(&messages, false));
    assert_eq!(for_messages.schema(), Some(&schema));
    for start in [
        symphony::GrammarStart::FirstToken,
        symphony::GrammarStart::Unknown,
    ] {
        let tag = |answer: &Arc<AnswerTag>| {
            answer
                .for_start(start, TagBackend::Xgrammar, TagVocabulary::Current)
                .expect("no hf")
                .map(|constraint| constraint.to_tuple())
        };
        assert_eq!(tag(&for_messages), tag(&for_chat), "{start:?}");
    }
}

#[test]
fn the_workers_grammar_start_shapes_what_precedes_a_tables_answer_and_calls() {
    let deepseek = names(Some("deepseek_v4"), Some("deepseek_v4"));
    let asked = request(json!({"response_format": {
        "type": "json_schema",
        "json_schema": {"name": "city", "schema": {"type": "object"}},
    }}));
    let prepared = super::constraint(
        &deepseek,
        Asks::Chat(&asked),
        &[],
        true,
        false,
        symphony::GrammarStart::Either,
        TagVocabulary::Current,
        &templates(),
    );
    let Ok(Prepared::Answer(answer)) = prepared else {
        panic!("the answer's tag, derived per worker, not {prepared:?}");
    };
    let tag_of = |start| {
        answer
            .for_start(start, TagBackend::Xgrammar, TagVocabulary::Current)
            .expect("no hf")
            .map(|constraint| match constraint {
                ToolConstraint::StructuralTag(tag) => {
                    serde_json::from_str::<Value>(&tag).expect("JSON")
                }
                ToolConstraint::JsonSchema(schema) => {
                    panic!("a structural tag, not the JSON schema {schema}")
                }
            })
    };
    assert_eq!(
        tag_of(symphony::GrammarStart::Unknown),
        None,
        "the schema stands alone where the worker does not say"
    );
    assert_eq!(
        tag_of(symphony::GrammarStart::AfterReasoning),
        None,
        "after the gate the schema stands alone, and needs no tag"
    );
    let first = tag_of(symphony::GrammarStart::FirstToken).expect("a tag");
    assert_eq!(first["format"]["elements"][0]["type"], "tag");
    assert_eq!(first["format"]["elements"][0]["begin"], "");
    assert_eq!(first["format"]["elements"][0]["end"], "</think>");
    assert_eq!(first["format"]["elements"][1]["type"], "json_schema");
    let forced = request(json!({"tool_choice": "required"}));
    let call_of = |start| {
        let Ok(Prepared::Constraint {
            constraint: ToolConstraint::StructuralTag(tag),
            first_token,
            ..
        }) = super::constraint(
            &deepseek,
            Asks::Chat(&forced),
            &tools(),
            true,
            false,
            start,
            TagVocabulary::Current,
            &templates(),
        )
        else {
            panic!("a forced tag");
        };
        assert_eq!(
            first_token,
            start == symphony::GrammarStart::FirstToken,
            "{start:?}: built for the first token only there"
        );
        serde_json::from_str::<Value>(&tag).expect("JSON")
    };
    for start in [
        symphony::GrammarStart::Unknown,
        symphony::GrammarStart::Either,
    ] {
        let Ok(Prepared::OpensWithFreeText {
            constraint: ToolConstraint::StructuralTag(tag),
            first_token,
        }) = super::constraint(
            &deepseek,
            Asks::Chat(&forced),
            &tools(),
            true,
            false,
            start,
            TagVocabulary::Current,
            &templates(),
        )
        else {
            panic!("{start:?}: a tag marked as opening with free text");
        };
        let tag: Value = serde_json::from_str(&tag).expect("JSON");
        assert_eq!(
            tag["format"]["elements"][0]["type"], "any_text",
            "{start:?}: {tag}"
        );
        assert!(!first_token, "{start:?}: not built for the first token");
    }
    let bare = call_of(symphony::GrammarStart::AfterReasoning);
    assert_eq!(
        bare["format"]["elements"][0]["type"], "const_string",
        "the block's opener comes first at the gate: {bare}"
    );
    let first = call_of(symphony::GrammarStart::FirstToken);
    assert_eq!(first["format"]["elements"][0]["end"], "</think>");
    assert_eq!(first["format"]["elements"][1], bare["format"]);
}

#[test]
fn a_forced_calls_tag_is_marked_only_where_it_opens_with_free_text() {
    let tools = tools();
    let mut marked = 0;
    for table in symphony::formats::Table::ALL {
        let format = table.format();
        for (reasoning_open, thought_closed) in [(false, false), (false, true), (true, false)] {
            for start in [
                symphony::GrammarStart::Unknown,
                symphony::GrammarStart::Either,
                symphony::GrammarStart::AfterReasoning,
                symphony::GrammarStart::FirstToken,
            ] {
                for one_call in [true, false] {
                    let cell = format!(
                        "{}, open {reasoning_open}, closed {thought_closed}, {start:?}, one \
                             call {one_call}",
                        table.name()
                    );
                    let built = format.grammar_for(
                        &tools,
                        Options {
                            at_least_one: true,
                            reasoning_open,
                            thought_closed,
                            one_call,
                            start,
                        },
                    );
                    let free = built.as_ref().is_some_and(opens_with_free_text);
                    let found = calls_tag(
                        &format,
                        false,
                        "m",
                        &tools,
                        one_call,
                        reasoning_open,
                        false,
                        thought_closed,
                        start,
                        TagBackend::Xgrammar,
                        TagVocabulary::Current,
                        false,
                    )
                    .expect("a registry table refuses nothing");
                    if free {
                        assert!(
                            reasoning_open
                                && matches!(
                                    start,
                                    symphony::GrammarStart::Unknown
                                        | symphony::GrammarStart::Either
                                ),
                            "{cell}: free text only from an open thought on workers that \
                                 name no one start"
                        );
                        assert!(
                            matches!(found, Prepared::OpensWithFreeText { .. }),
                            "{cell}: the tag is marked, not {found:?}"
                        );
                        marked += 1;
                    } else {
                        let stands = match &found {
                            Prepared::Constraint { table: true, .. } => true,
                            Prepared::None => false,
                            other => panic!("{cell}: {other:?}"),
                        };
                        assert_eq!(stands, built.is_some(), "{cell}: every other tag stands");
                    }
                }
            }
        }
    }
    assert!(
        marked > 0,
        "the sweep meets tables whose tag opens with free text"
    );
}

#[test]
fn a_schema_keeps_a_reference_whose_target_it_carries() {
    let tool = |parameters: &Value| -> Tool {
        serde_json::from_value(json!({
            "type": "function",
            "function": {"name": "lookup", "parameters": parameters},
        }))
        .expect("a tool")
    };
    let referring = |reference: &str| {
        json!({
            "type": "object",
            "properties": {"place": {"$ref": reference}},
            "$defs": {"place": {"type": "string"}},
            "definitions": {"place": {"type": "string"}},
        })
    };
    let own = |parameters: &Value| ToolConstraint::JsonSchema(parameters.to_string());
    let listed = |parameters: &Value, defs: Value| {
        ToolConstraint::JsonSchema(
            json!({
                "type": "array",
                "items": {"anyOf": [{"properties": {"parameters": parameters}}]},
                "$defs": defs,
            })
            .to_string(),
        )
    };
    let place = || json!({"place": {"type": "string"}});
    for (reference, named, list) in [
        ("#/$defs/place", true, true),
        ("#/definitions/place", true, false),
        ("#", true, false),
        ("#/$defs/missing", false, false),
        ("https://example.com/place.json", false, false),
    ] {
        let parameters = referring(reference);
        let tools = [tool(&parameters)];
        assert_eq!(
            keeps_references(&own(&parameters), &tools),
            named,
            "{reference}: a named function"
        );
        assert_eq!(
            keeps_references(&listed(&parameters, place()), &tools),
            list,
            "{reference}: a list of tools"
        );
    }
    let parameters = referring("#/$defs/place");
    let other = json!({"place": {"type": "integer"}});
    assert!(
        !keeps_references(&listed(&parameters, other), &[tool(&parameters)]),
        "another value under the name"
    );
    for (parameters, list) in [
        (
            json!({"type": "object", "examples": [{"$ref": "literal"}]}),
            true,
        ),
        (
            json!({"type": "object", "default": {"$ref": "literal"}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"kind": {"const": {"$ref": "literal"}}}}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"kind": {"enum": [{"$ref": "literal"}]}}}),
            true,
        ),
        (
            json!({
                "type": "object",
                "properties": {"default": {"$ref": "#/definitions/place"}},
                "definitions": {"place": {"type": "string"}},
            }),
            false,
        ),
        (
            json!({
                "type": "object",
                "properties": {"examples": {"$ref": "#/definitions/place"}},
                "definitions": {"place": {"type": "string"}},
            }),
            false,
        ),
    ] {
        let tools = [tool(&parameters)];
        assert!(
            keeps_references(&own(&parameters), &tools),
            "{parameters}: a named function"
        );
        assert_eq!(
            keeps_references(&listed(&parameters, json!({})), &tools),
            list,
            "{parameters}: a list of tools"
        );
    }
    let plain = json!({"type": "object"});
    assert!(
        keeps_references(
            &ToolConstraint::JsonSchema("not JSON".to_string()),
            &[tool(&plain)]
        ),
        "no reference: nothing to keep"
    );
}

#[test]
fn a_target_many_references_reach_is_compared_once() {
    let referring = |count: usize| {
        let mut properties: serde_json::Map<String, Value> = (0..count)
            .map(|index| {
                let reference = if index % 2 == 0 {
                    "#/$defs/a~0b"
                } else {
                    "#/$defs/a~b"
                };
                (format!("p{index}"), json!({"$ref": reference}))
            })
            .collect();
        properties.insert("other".to_string(), json!({"$ref": "#/$defs/b"}));
        json!({
            "type": "object",
            "properties": properties,
            "$defs": {"a~b": {"type": "string"}, "b": {"type": "boolean"}},
        })
    };
    let tool = |parameters: &Value| -> Tool {
        serde_json::from_value(json!({
            "type": "function",
            "function": {"name": "lookup", "parameters": parameters},
        }))
        .expect("a tool")
    };
    for count in [10, 1_000] {
        let parameters = referring(count);
        assert_eq!(
            references_in(&parameters).len(),
            2,
            "{count} references to one target and one to another"
        );
        let tools = [tool(&parameters)];
        assert!(
            keeps_references(&ToolConstraint::JsonSchema(parameters.to_string()), &tools),
            "{count} references: the schema carries both targets"
        );
        for name in ["a~b", "b"] {
            let mut other = parameters.clone();
            other["$defs"][name] = json!({"type": "integer"});
            assert!(
                !keeps_references(&ToolConstraint::JsonSchema(other.to_string()), &tools),
                "{count} references: another value under {name}"
            );
        }
    }
}

#[test]
fn a_forced_call_on_the_kimi_k2_table_takes_its_tag_and_the_table_reads_the_answer() {
    let kimi = names(Some("kimi_k2"), Some("kimi_k2"));
    let prompt = "<|im_user|>user<|im_middle|>hi<|im_end|><|im_assistant|>assistant<|im_middle|>";
    let named = request(json!({
        "model": "moonshotai/Kimi-K2-Thinking",
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
    }));
    let required = request(json!({
        "model": "moonshotai/Kimi-K2-Thinking",
        "tool_choice": "required",
    }));
    for (asked, one_call) in [(&named, true), (&required, false)] {
        let Ok(Prepared::Constraint {
            constraint: ToolConstraint::StructuralTag(tag),
            first_token,
            ..
        }) = super::constraint(
            &kimi,
            Asks::Chat(asked),
            &tools(),
            false,
            false,
            symphony::GrammarStart::AfterReasoning,
            TagVocabulary::Current,
            &templates(),
        )
        else {
            panic!("the table's tag, not the older registry's schema");
        };
        assert!(
            !first_token,
            "built for the gate behind the reasoning parser"
        );
        let format = serde_json::from_str::<Value>(&tag).expect("JSON");
        let format = if one_call {
            &format["format"]
        } else {
            assert_eq!(
                format["format"]["elements"][0],
                json!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
            );
            &format["format"]["elements"][1]
        };
        assert_eq!(
            format["type"],
            if one_call {
                "triggered_tags"
            } else {
                "tags_with_separator"
            }
        );
        assert_eq!(
            format["triggers"],
            if one_call {
                json!(["<|tool_calls_section_begin|>", "</think>"])
            } else {
                Value::Null
            }
        );
        assert_eq!(format["at_least_one"], true);
        assert_eq!(
            format["stop_after_first"],
            if one_call { json!(true) } else { Value::Null }
        );
        let call = if one_call {
            &format["tags"][0]["content"]["elements"][0]
        } else {
            &format["tags"][0]["content"]["content"]["elements"][0]
        };
        assert_eq!(
            call["elements"][0]["value"],
            "<|tool_call_begin|>functions.lookup:"
        );
        assert_eq!(format["tags"][0]["end"], "<|tool_calls_section_end|>");
        let structural = ("structural_tag".to_string(), tag);
        let assigned = assign(&kimi, asked, Some(&structural), prompt);
        assert_eq!(assigned.format.name(), "kimi_k2");
    }
    let schema = ("json_schema".to_string(), "{}".to_string());
    let forced = assign(&kimi, &named, Some(&schema), prompt);
    assert_eq!(forced.format.name(), "kimi_k2");
    assert_eq!(forced.forcing.as_deref(), Some("lookup"));
}

#[test]
fn a_forced_call_on_the_deepseek_v3_1_table_takes_its_tag_and_the_table_reads_the_answer() {
    let deepseek = names(Some("deepseek_v3.1"), Some("deepseek_v3.1"));
    let prompt = "<｜User｜>hi<｜Assistant｜></think>";
    let named = request(json!({
        "model": "deepseek-ai/DeepSeek-V3.1",
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
    }));
    let required = request(json!({
        "model": "deepseek-ai/DeepSeek-V3.1",
        "tool_choice": "required",
    }));
    for (asked, one_call) in [(&named, true), (&required, false)] {
        let Ok(Prepared::Constraint {
            constraint: ToolConstraint::StructuralTag(tag),
            first_token,
            ..
        }) = super::constraint(
            &deepseek,
            Asks::Chat(asked),
            &tools(),
            false,
            false,
            symphony::GrammarStart::AfterReasoning,
            TagVocabulary::Current,
            &templates(),
        )
        else {
            panic!("the table's tag, not the older registry's schema");
        };
        assert!(
            !first_token,
            "built for the gate behind the reasoning parser"
        );
        let format = serde_json::from_str::<Value>(&tag).expect("JSON");
        let format = if one_call {
            &format["format"]
        } else {
            assert_eq!(
                format["format"]["elements"][0],
                json!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
            );
            &format["format"]["elements"][1]
        };
        if one_call {
            assert_eq!(format["type"], "triggered_tags");
            assert_eq!(
                format["triggers"],
                json!(["<｜tool▁calls▁begin｜>", "</think>"])
            );
        } else {
            assert_eq!(format["type"], "tags_with_separator");
            assert_eq!(format["separator"], "");
            assert_eq!(format["triggers"], Value::Null);
        }
        assert_eq!(format["at_least_one"], true);
        assert_eq!(
            format["stop_after_first"],
            if one_call { json!(true) } else { Value::Null }
        );
        let call = if one_call {
            &format["tags"][0]["content"]["elements"][0]
        } else {
            &format["tags"][0]["content"]["content"]["elements"][0]
        };
        assert_eq!(
            call["elements"][0]["value"],
            "<｜tool▁call▁begin｜>lookup<｜tool▁sep｜>"
        );
        assert_eq!(call["elements"][2]["value"], "<｜tool▁call▁end｜>");
        assert_eq!(format["tags"][0]["end"], "<｜tool▁calls▁end｜>");
        let structural = ("structural_tag".to_string(), tag);
        let assigned = assign(&deepseek, asked, Some(&structural), prompt);
        assert_eq!(assigned.format.name(), "deepseek_v3.1");
    }
    let schema = ("json_schema".to_string(), "{}".to_string());
    let forced = assign(&deepseek, &named, Some(&schema), prompt);
    assert_eq!(forced.format.name(), "deepseek_v3.1");
    assert_eq!(forced.forcing.as_deref(), Some("lookup"));
}

#[test]
fn an_owed_call_behind_the_open_thought_takes_the_close_once_from_the_first_token() {
    let deepseek = names(Some("deepseek_v3.1"), Some("deepseek_v3.1"));
    for tool_choice in [
        json!({"type": "function", "function": {"name": "lookup"}}),
        json!("required"),
    ] {
        let asked = request(json!({
            "model": "deepseek-ai/DeepSeek-V3.1",
            "tool_choice": tool_choice,
        }));
        let Ok(Prepared::Constraint {
            constraint: ToolConstraint::StructuralTag(tag),
            ..
        }) = super::constraint(
            &deepseek,
            Asks::Chat(&asked),
            &tools(),
            true,
            false,
            symphony::GrammarStart::FirstToken,
            TagVocabulary::Current,
            &templates(),
        )
        else {
            panic!("the table's tag, not the older registry's schema");
        };
        let format = serde_json::from_str::<Value>(&tag).expect("JSON");
        let elements = format["format"]["elements"]
            .as_array()
            .expect("the lead, then the calls");
        assert_eq!(elements[0]["end"], "</think>", "{format}");
        let behind = Value::Array(elements[1..].to_vec()).to_string();
        assert!(!behind.contains("</think>"), "{behind}");
    }
}

#[test]
fn several_required_calls_on_the_deepseek_v3_table_take_its_blocks_and_no_free_text() {
    let Ok(Prepared::Constraint {
        constraint: ToolConstraint::StructuralTag(tag),
        ..
    }) = super::constraint(
        &names(Some("deepseek_v3"), Some("deepseek_v3")),
        Asks::Chat(&request(json!({
            "model": "deepseek-ai/DeepSeek-V3-0324",
            "tool_choice": "required",
        }))),
        &tools(),
        false,
        false,
        symphony::GrammarStart::AfterReasoning,
        TagVocabulary::Current,
        &templates(),
    )
    else {
        panic!("the table's tag, not the older registry's schema");
    };
    let format = serde_json::from_str::<Value>(&tag).expect("JSON");
    assert_eq!(
        format["format"]["elements"][0],
        json!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
    );
    let format = &format["format"]["elements"][1];
    assert_eq!(format["type"], "tags_with_separator");
    assert_eq!(format["separator"], "");
    assert_eq!(format["triggers"], Value::Null);
    assert_eq!(format["at_least_one"], true);
    assert_eq!(format["tags"][0]["begin"], "<｜tool▁calls▁begin｜>");
    assert_eq!(format["tags"][1], Value::Null);
    assert_eq!(format["tags"][0]["end"], "<｜tool▁calls▁end｜>");
    let more = &format["tags"][0]["content"]["elements"][1]["content"];
    assert_eq!(more["elements"][0]["value"], "\n");
}

#[test]
fn several_required_calls_on_the_keyed_block_tables_take_their_blocks_and_no_free_text() {
    for (table, begin, end) in [
        ("hy_v3", "<tool_calls>", "</tool_calls>"),
        ("hy4", "<tool_calls:opensource>", "</tool_calls:opensource>"),
        ("k2_horizon", "<ifm|tool_calls>", "</ifm|tool_calls>"),
    ] {
        let Ok(Prepared::Constraint {
            constraint: ToolConstraint::StructuralTag(tag),
            ..
        }) = super::constraint(
            &names(Some(table), Some(table)),
            Asks::Chat(&request(json!({"tool_choice": "required"}))),
            &tools(),
            false,
            false,
            symphony::GrammarStart::AfterReasoning,
            TagVocabulary::Current,
            &templates(),
        )
        else {
            panic!("{table}: the table's tag, not the older registry's schema");
        };
        let format = serde_json::from_str::<Value>(&tag).expect("JSON");
        let format = &format["format"];
        assert_eq!(format["type"], "tags_with_separator", "{table}: {tag}");
        assert_eq!(format["separator"], "", "{table}");
        assert_eq!(format["triggers"], Value::Null, "{table}");
        assert_eq!(format["at_least_one"], true, "{table}");
        assert_eq!(format["tags"][0]["begin"], begin, "{table}");
        assert_eq!(format["tags"][0]["end"], end, "{table}");
    }
}

#[test]
fn the_models_workers_name_the_grammar_start_when_they_agree() {
    let worker = |start: Option<&str>| -> Arc<dyn Worker> {
        let mut builder =
            BasicWorkerBuilder::new("grpc://engine:50051").worker_type(WorkerType::Regular);
        if let Some(start) = start {
            builder = builder.label(WorkerGrammarStart::LABEL, start);
        }
        Arc::new(builder.build())
    };
    assert_eq!(grammar_start_of(&[]), symphony::GrammarStart::Unknown);
    assert_eq!(
        grammar_start_of(&[worker(None)]),
        symphony::GrammarStart::Unknown
    );
    assert_eq!(
        grammar_start_of(&[
            worker(Some("after_reasoning")),
            worker(Some("after_reasoning"))
        ]),
        symphony::GrammarStart::AfterReasoning
    );
    assert_eq!(
        grammar_start_of(&[worker(Some("first_token"))]),
        symphony::GrammarStart::FirstToken
    );
    assert_eq!(
        grammar_start_of(&[worker(Some("after_reasoning")), worker(Some("first_token"))]),
        symphony::GrammarStart::Either
    );
    assert_eq!(
        grammar_start_of(&[worker(Some("after_reasoning")), worker(None)]),
        symphony::GrammarStart::Unknown
    );
    assert_eq!(
        grammar_start_of(&[worker(Some("first_token")), worker(None)]),
        symphony::GrammarStart::Either
    );
    assert_eq!(
        grammar_start_of(&[
            worker(Some("after_reasoning")),
            worker(None),
            worker(Some("first_token"))
        ]),
        symphony::GrammarStart::Either
    );
    let prefill = |start: Option<&str>| -> Arc<dyn Worker> {
        let mut builder =
            BasicWorkerBuilder::new("grpc://prefill:50051").worker_type(WorkerType::Prefill);
        if let Some(start) = start {
            builder = builder.label(WorkerGrammarStart::LABEL, start);
        }
        Arc::new(builder.build())
    };
    assert_eq!(
        grammar_start_of(&[
            worker(Some("after_reasoning")),
            prefill(Some("first_token"))
        ]),
        symphony::GrammarStart::AfterReasoning
    );
    let encode = |start: Option<&str>| -> Arc<dyn Worker> {
        let mut builder =
            BasicWorkerBuilder::new("grpc://encode:50051").worker_type(WorkerType::Encode);
        if let Some(start) = start {
            builder = builder.label(WorkerGrammarStart::LABEL, start);
        }
        Arc::new(builder.build())
    };
    assert_eq!(
        grammar_start_of(&[worker(Some("after_reasoning")), encode(Some("first_token"))]),
        symphony::GrammarStart::AfterReasoning
    );
    assert_eq!(
        grammar_start_of(&[encode(Some("first_token"))]),
        symphony::GrammarStart::Unknown
    );
    assert_eq!(
        grammar_start_of(&[worker(Some("after_reasoning")), prefill(None)]),
        symphony::GrammarStart::AfterReasoning
    );
    assert_eq!(
        grammar_start_of(&[prefill(Some("first_token"))]),
        symphony::GrammarStart::Unknown
    );
    assert_eq!(
        grammar_start_from(WorkerGrammarStart::AfterReasoning),
        symphony::GrammarStart::AfterReasoning
    );
    assert_eq!(
        grammar_start_from(WorkerGrammarStart::FirstToken),
        symphony::GrammarStart::FirstToken
    );
    assert_eq!(
        grammar_start_from(WorkerGrammarStart::Unknown),
        symphony::GrammarStart::Unknown
    );
}

#[test]
fn a_turn_the_prompt_leaves_unopened_is_inside_the_thought_for_the_grammar_too() {
    let model = "deepseek-ai/DeepSeek-V4-Flash";
    let unopened = concat!(
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>Be brief.",
        "<\u{ff5c}User\u{ff5c}>Fix the failing test.# Environment\n - Platform: linux"
    );
    let thinking = "<\u{ff5c}User\u{ff5c}>q<\u{ff5c}Assistant\u{ff5c}><think>";
    let closed = "<\u{ff5c}User\u{ff5c}>q<\u{ff5c}Assistant\u{ff5c}></think>";
    let open = |prompt| reasoning_open(&names(None, None), model, &templates(), prompt);
    let is_open = |prompt| open(prompt).map(|thought| thought.open);
    assert_eq!(is_open(unopened), Some(true));
    assert_eq!(is_open(thinking), Some(true));
    assert_eq!(is_open(closed), Some(false));
    let request = request(json!({
        "model": model, "response_format": {"type": "json_object"}
    }));
    let answer = |prompt, start| {
        super::constraint(
            &names(None, None),
            Asks::Chat(&request),
            &[],
            is_open(prompt) == Some(true),
            false,
            symphony::GrammarStart::Unknown,
            TagVocabulary::Current,
            &templates(),
        )
        .and_then(|prepared| prepared.for_start(start, TagVocabulary::Current))
    };
    let first = tag_of(answer(unopened, symphony::GrammarStart::FirstToken));
    assert_eq!(
        first,
        tag_of(answer(thinking, symphony::GrammarStart::FirstToken))
    );
    assert_eq!(first["format"]["elements"][0]["end"], "</think>", "{first}");
    for start in [
        symphony::GrammarStart::Unknown,
        symphony::GrammarStart::AfterReasoning,
    ] {
        assert!(matches!(answer(unopened, start), Ok(None)), "{start:?}");
        assert!(matches!(answer(thinking, start), Ok(None)), "{start:?}");
        assert!(matches!(answer(closed, start), Ok(None)), "{start:?}");
    }
    assert!(matches!(
        answer(closed, symphony::GrammarStart::FirstToken),
        Ok(None)
    ));
}

const STARTS: [symphony::GrammarStart; 4] = [
    symphony::GrammarStart::Unknown,
    symphony::GrammarStart::Either,
    symphony::GrammarStart::AfterReasoning,
    symphony::GrammarStart::FirstToken,
];

const TURN_WITH_NO_MARKER: &str = "]~b]user\nhi[e~[\n]~b]ai\n";
const TURN_THAT_CLOSED_THE_THOUGHT: &str = "]~b]user\nhi[e~[\n]~b]ai\n</mm:think>";

fn found_where_the_thought_is_the_models(
    ask: &Value,
    prompt: &str,
    switch: bool,
    start: symphony::GrammarStart,
) -> Result<Option<ToolConstraint>, SymphonyError> {
    let model = "MiniMaxAI/MiniMax-M3";
    let mut body = ask.clone();
    body["model"] = json!(model);
    let of_messages = !ask["output_config"].is_null();
    let (chat, messages);
    let asks = if of_messages {
        body["max_tokens"] = json!(8);
        body["messages"] = json!([{"role": "user", "content": "hi"}]);
        messages =
            serde_json::from_value::<CreateMessageRequest>(body).expect("a Messages request");
        Asks::for_messages(&messages, false)
    } else {
        chat = request(body);
        Asks::Chat(&chat)
    };
    let thought =
        reasoning_open(&names(None, None), model, &templates(), prompt).expect("a table reads");
    let (open, closed) = (thought.or_switch(|| switch), thought.closed);
    let tools = if ask["response_format"].is_null() && !of_messages {
        tools()
    } else {
        Vec::new()
    };
    if ask["tool_choice"] == "auto" {
        auto_constraint(
            &names(None, None),
            asks,
            &tools,
            open,
            false,
            closed,
            false,
            start,
            TagBackend::Xgrammar,
            TagVocabulary::Current,
            &templates(),
        )
    } else {
        super::constraint(
            &names(None, None),
            asks,
            &tools,
            open,
            closed,
            start,
            TagVocabulary::Current,
            &templates(),
        )
        .and_then(|prepared| prepared.for_start(start, TagVocabulary::Current))
    }
}

fn tag_where_the_thought_is_the_models(
    ask: &Value,
    prompt: &str,
    switch: bool,
    start: symphony::GrammarStart,
) -> Value {
    tag_of(found_where_the_thought_is_the_models(
        ask, prompt, switch, start,
    ))
}

fn asks_that_take_a_tag() -> [Value; 5] {
    [
        json!({"tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
        json!({"tool_choice": "required"}),
        json!({"tool_choice": "auto"}),
        json!({"response_format": {"type": "json_object"}}),
        json!({"response_format": {"type": "json_schema", "json_schema": {
            "name": "city",
            "schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }}}),
    ]
}

#[test]
fn a_forced_call_takes_the_block_alone_on_a_prompt_that_closed_the_thought() {
    let thought = reasoning_open(
        &names(None, None),
        "MiniMaxAI/MiniMax-M3",
        &templates(),
        TURN_THAT_CLOSED_THE_THOUGHT,
    )
    .expect("a table reads");
    assert!(thought.closed && !thought.open && !thought.alone);
    assert!(!thought.or_switch(|| true));
    assert!(!thought.or_switch(|| false));
    let named = json!({"tool_choice": {"type": "function", "function": {"name": "lookup"}}});
    let required = json!({"tool_choice": "required"});
    for start in STARTS {
        for ask in [&named, &required] {
            let unmarked =
                tag_where_the_thought_is_the_models(ask, TURN_WITH_NO_MARKER, false, start);
            assert_eq!(
                unmarked["format"]["elements"][0]["type"], "optional",
                "{start:?}: {unmarked}"
            );
            for switch in [false, true] {
                let closed = tag_where_the_thought_is_the_models(
                    ask,
                    TURN_THAT_CLOSED_THE_THOUGHT,
                    switch,
                    start,
                );
                assert_eq!(
                    closed["format"], unmarked["format"]["elements"][1],
                    "{start:?}, switch {switch}"
                );
            }
        }
    }
}

#[test]
fn the_auto_tag_keeps_its_thought_on_a_prompt_that_closed_it() {
    let unmarked = reasoning_open(
        &names(None, None),
        "MiniMaxAI/MiniMax-M3",
        &templates(),
        TURN_WITH_NO_MARKER,
    )
    .expect("a table reads");
    assert!(!unmarked.closed && !unmarked.open && !unmarked.alone);
    assert!(unmarked.or_switch(|| true));
    assert!(!unmarked.or_switch(|| false));
    let the_models_thought = json!({
        "type": "optional",
        "content": {"type": "or", "elements": [
            {
                "type": "tag",
                "begin": "<mm:think>",
                "content": {"type": "any_text", "excludes": [
                    "<mm:think>", "</mm:think>", "<tool_call>", "</tool_call>",
                    "<invoke name=\"", "</invoke>", "]<]minimax[>["
                ]},
                "end": "</mm:think>"
            },
            {"type": "const_string", "value": "</mm:think>"}
        ]}
    });
    let asks = asks_that_take_a_tag();
    for start in STARTS {
        for ask in &asks {
            let unmarked =
                tag_where_the_thought_is_the_models(ask, TURN_WITH_NO_MARKER, false, start);
            assert_eq!(
                unmarked["format"]["elements"][0], the_models_thought,
                "{start:?}: {ask}"
            );
            if ask["tool_choice"] == "auto" {
                assert_eq!(
                    tag_where_the_thought_is_the_models(
                        ask,
                        TURN_THAT_CLOSED_THE_THOUGHT,
                        false,
                        start
                    ),
                    unmarked,
                    "{start:?}: {ask}"
                );
            }
        }
    }
}

#[test]
fn a_table_that_bounds_the_answers_whitespace_hands_the_tag_for_the_schema_alone() {
    let schema = Arc::new(json!({"type": "object", "properties": {"city": {"type": "string"}}}));
    let (mut bounded, mut free) = (0, 0);
    for table in symphony::formats::Table::ALL {
        let format = table.format();
        for start in STARTS {
            for reasoning_open in [false, true] {
                let Some(grammar) = format.answer_grammar_for(&schema, reasoning_open, start)
                else {
                    continue;
                };
                let alone = matches!(grammar, Grammar::JsonSchema { .. });
                let written = grammar.payload_text();
                let tag = answer_tag(
                    &format,
                    false,
                    "m",
                    &schema,
                    reasoning_open,
                    false,
                    false,
                    start,
                    TagBackend::Xgrammar,
                    TagVocabulary::Current,
                    false,
                );
                let at = format!(
                    "{}, {start:?}, reasoning_open={reasoning_open}",
                    table.name()
                );
                if written.contains("\"max_whitespace_cnt\"") {
                    bounded += usize::from(alone);
                    let handed = match &tag {
                        Ok(Some(ToolConstraint::StructuralTag(text))) => Some(text.as_str()),
                        _ => None,
                    };
                    assert_eq!(handed, Some(written.as_str()), "{at}");
                } else if alone {
                    free += 1;
                    assert!(matches!(tag, Ok(None)), "{at}: {tag:?}");
                }
            }
        }
    }
    assert!(bounded > 0, "no table's bounded answer is the schema alone");
    assert!(free > 0, "no table's unbounded answer is the schema alone");
}

#[test]
fn a_json_answer_is_the_schema_alone_on_a_prompt_that_closed_the_thought() {
    let of_messages = json!({"output_config": {"format": {"type": "json_schema", "schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"]
    }}}});
    let mut kept = Vec::new();
    for start in STARTS {
        for switch in [false, true] {
            for ask in asks_that_take_a_tag()
                .iter()
                .filter(|ask| !ask["response_format"].is_null())
                .chain([&of_messages])
            {
                let asked = match ask["response_format"]["type"].as_str() {
                    Some("json_object") => json!({"type": "object"}),
                    Some(_) => ask["response_format"]["json_schema"]["schema"].clone(),
                    None => ask["output_config"]["format"]["schema"].clone(),
                };
                let found = found_where_the_thought_is_the_models(
                    ask,
                    TURN_THAT_CLOSED_THE_THOUGHT,
                    switch,
                    start,
                );
                let alone = match &found {
                    Ok(Some(ToolConstraint::StructuralTag(tag))) => {
                        serde_json::from_str::<Value>(tag).is_ok_and(|tag| {
                            tag["format"]["type"] == "json_schema"
                                && tag["format"]["json_schema"] == asked
                                && tag["format"]["max_whitespace_cnt"] == 32
                        })
                    }
                    _ => false,
                };
                if !alone {
                    kept.push(format!("{start:?}, the switch {switch}, {ask}: {found:?}"));
                }
            }
        }
    }
    assert!(
        kept.is_empty(),
        "JSON answers that are not the schema alone on a prompt that closed the thought:\n{}",
        kept.join("\n")
    );
}

#[test]
fn a_prompt_that_closed_the_thought_takes_the_tags_of_the_switch_off_under_any_switch() {
    let asks = asks_that_take_a_tag();
    let mut turned = Vec::new();
    for start in STARTS {
        for ask in &asks {
            let [off, on] =
                [false, true].map(|switch| {
                    match found_where_the_thought_is_the_models(
                        ask,
                        TURN_THAT_CLOSED_THE_THOUGHT,
                        switch,
                        start,
                    ) {
                        Ok(Some(ToolConstraint::StructuralTag(tag))) => tag,
                        other => format!("{other:?}"),
                    }
                });
            if on != off {
                turned.push(format!(
                    "{start:?}: {ask}\n  the switch off: {off}\n  the switch on: {on}"
                ));
            }
        }
    }
    assert!(
        turned.is_empty(),
        "{} of {} differ:\n{}",
        turned.len(),
        STARTS.len() * asks.len(),
        turned.join("\n")
    );
}

/// The rule is by the table's rows and layout; the table is named here as a gate on purpose:
/// whoever registers a table the rule reaches names it here.
#[test]
fn a_closed_prompt_turns_the_json_answer_of_the_table_that_leaves_the_thought_to_the_model() {
    use ::symphony::formats::registry::Table;
    let mut closed = Vec::new();
    let mut reached = Vec::new();
    for table in Table::ALL {
        let name = table.name();
        let format = table.shared();
        let after = format
            .layout()
            .and_then(|layout| layout.thought.as_ref())
            .map_or("", |thought| &*thought.after);
        let reads_closed = format.terminal_texts().any(|marker| {
            format.thought_closed(&format!("the turn the prompt opened\n{marker}{after}"))
        });
        if !reads_closed {
            continue;
        }
        closed.push(name);
        let read = Reading(Arc::clone(&format), false);
        for start in STARTS {
            for ask in asks_that_take_a_tag()
                .iter()
                .filter(|ask| !ask["response_format"].is_null())
            {
                let asked = request(ask.clone());
                let [without, with] = [false, true].map(|thought_closed| {
                    let found = constraint_for(
                        &read,
                        Asks::Chat(&asked),
                        &[],
                        None,
                        false,
                        false,
                        thought_closed,
                        false,
                        start,
                        TagBackend::Xgrammar,
                        TagVocabulary::Current,
                    )
                    .and_then(|prepared| prepared.for_start(start, TagVocabulary::Current));
                    format!("{found:?}")
                });
                if without != with && !reached.contains(&name) {
                    reached.push(name);
                }
            }
        }
    }
    assert_eq!(
        reached,
        ["minimax_m3"],
        "of the tables that read the prompt closed: {closed:?}"
    );
    assert!(
        closed.len() > reached.len(),
        "no table whose template writes text after the close was asked: {closed:?}"
    );
}

#[test]
fn a_forced_call_takes_the_tables_structural_tag_and_auto_takes_none() {
    let required = request(json!({"tool_choice": "required"}));
    let Some(ToolConstraint::StructuralTag(tag)) =
        constraint(&ModelNames::default(), &required, &tools(), false)
    else {
        panic!("a structural tag");
    };
    let tag: Value = serde_json::from_str(&tag).expect("JSON");
    assert!(tag["format"].is_object(), "{tag}");
    let auto = request(json!({"tool_choice": "auto"}));
    assert!(constraint(&ModelNames::default(), &auto, &tools(), false).is_none());
    let unknown = request(json!({"model": "unknown", "tool_choice": "required"}));
    assert!(constraint(&ModelNames::default(), &unknown, &tools(), false).is_none());
}

#[test]
fn a_json_response_format_takes_the_tables_answer_tag_unless_it_is_the_schema_alone() {
    let schema = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "population": {"type": "integer"}
        },
        "required": ["city", "country", "population"],
        "additionalProperties": false
    });
    let muse = names(Some("muse_spark"), Some("muse_spark"));
    let any_object = json!({"model": "muse-spark", "response_format": {"type": "json_object"}});
    let answer = |names: &ModelNames<'_>, extra: Value, reasoning_open: bool| {
        super::constraint(
            names,
            Asks::Chat(&request(extra)),
            &[],
            reasoning_open,
            false,
            symphony::GrammarStart::Unknown,
            TagVocabulary::Current,
            &templates(),
        )
        .and_then(|prepared| {
            prepared.for_start(symphony::GrammarStart::Unknown, TagVocabulary::Current)
        })
    };
    let tag = tag_of(answer(&muse, any_object.clone(), false));
    assert_eq!(tag["format"]["type"], "tag", "{tag}");
    assert_eq!(tag["format"]["begin"], " to=user<|message|>", "{tag}");
    assert_eq!(
        tag["format"]["content"],
        json!({"type": "json_schema", "json_schema": {"type": "object"}}),
        "{tag}"
    );
    for strict in [true, false] {
        let tag = tag_of(answer(
            &muse,
            json!({
                "model": "muse-spark",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "capital", "schema": schema, "strict": strict}
                }
            }),
            false,
        ));
        assert_eq!(tag["format"]["begin"], " to=user<|message|>", "{tag}");
        assert_eq!(
            tag["format"]["content"]["json_schema"], schema,
            "strict {strict}: {tag}"
        );
    }
    let open = tag_of(answer(&muse, any_object.clone(), true));
    assert_ne!(open, tag, "{open}");
    let begin = open["format"]["begin"].as_str().unwrap_or_default();
    assert!(
        begin.ends_with(" to=user<|message|>") && begin.len() > " to=user<|message|>".len(),
        "{open}"
    );
    let kimi = tag_of(answer(
        &ModelNames::default(),
        json!({"model": "moonshotai/Kimi-K3", "response_format": {"type": "json_object"}}),
        false,
    ));
    assert_eq!(kimi["format"]["type"], "tag", "{kimi}");
    assert_eq!(kimi["format"]["content"]["type"], "json_schema", "{kimi}");
    let inkling = tag_of(answer(
        &ModelNames::default(),
        json!({"model": "thinkingmachines/Inkling", "response_format": {"type": "json_object"}}),
        false,
    ));
    assert_eq!(inkling["format"]["type"], "sequence", "{inkling}");
    let elements = inkling["format"]["elements"]
        .as_array()
        .expect("a sequence");
    assert_eq!(elements.len(), 3, "{inkling}");
    assert_eq!(elements[0]["type"], "optional", "{inkling}");
    let ways = &elements[0]["content"];
    assert_eq!(ways["type"], "or", "{inkling}");
    let opener = json!({"type": "const_string", "value": "<|content_text|>"});
    assert_eq!(
        ways["elements"][0]["elements"][0]["begin"], "<|content_thinking|>",
        "{inkling}"
    );
    assert_eq!(ways["elements"][0]["elements"][1], opener, "{inkling}");
    assert_eq!(ways["elements"][1], opener, "{inkling}");
    assert_eq!(
        elements[1],
        json!({"type": "json_schema", "json_schema": {"type": "object"}}),
        "{inkling}"
    );
    assert_eq!(
        elements[2],
        json!({"type": "const_string", "value": "<|end_message|>"}),
        "{inkling}"
    );
    let content_first = json!({"response_format": {"type": "json_object"}});
    assert!(answer(&ModelNames::default(), content_first.clone(), false)
        .expect("read")
        .is_none());
    assert!(answer(&ModelNames::default(), content_first, true)
        .expect("read")
        .is_none());
    let thought_first = tag_of(answer(
        &ModelNames::default(),
        json!({"model": "MiniMaxAI/MiniMax-M3", "response_format": {"type": "json_object"}}),
        false,
    ));
    assert_eq!(
        thought_first["format"]["type"], "sequence",
        "{thought_first}"
    );
    assert_eq!(
        thought_first["format"]["elements"][0]["type"], "optional",
        "{thought_first}"
    );
    assert_eq!(
        thought_first["format"]["elements"][1],
        json!({
            "type": "json_schema",
            "json_schema": {"type": "object"},
            "max_whitespace_cnt": 32
        }),
        "{thought_first}"
    );
    assert!(answer(
        &names(Some("xlam"), None),
        json!({"response_format": {"type": "json_object"}}),
        false
    )
    .expect("read")
    .is_none());
    let continued = json!({
        "model": "muse-spark",
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{"}],
        "continue_final_message": true, "add_generation_prompt": false,
    });
    assert!(request(continued.clone()).continues_final_assistant());
    assert!(answer(&muse, continued, false).expect("read").is_none());
    assert!(answer(
        &muse,
        json!({"model": "muse-spark", "response_format": {"type": "text"}}),
        false
    )
    .expect("read")
    .is_none());
}

#[test]
fn an_always_worker_takes_the_tables_tag_for_the_calls_auto_allows() {
    let auto = request(json!({"tool_choice": "auto"}));
    let tag = auto_constraint(
        &ModelNames::default(),
        Asks::Chat(&auto),
        &tools(),
        false,
        false,
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        &templates(),
    )
    .expect("no hf");
    let Some(ToolConstraint::StructuralTag(tag)) = tag else {
        panic!("a structural tag");
    };
    let tag: Value = serde_json::from_str(&tag).expect("JSON");
    assert!(tag["format"].is_object(), "{tag}");
    let Some(ToolConstraint::StructuralTag(forced)) = constraint(
        &ModelNames::default(),
        &request(json!({"tool_choice": "required"})),
        &tools(),
        false,
    ) else {
        panic!("a forced tag");
    };
    let forced: Value = serde_json::from_str(&forced).expect("JSON");
    assert_ne!(tag, forced, "the auto tag requires no call");
    assert!(auto_constraint(
        &ModelNames::default(),
        Asks::Chat(&auto),
        &[],
        false,
        false,
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        &templates()
    )
    .expect("no hf")
    .is_none());
    assert!(auto_constraint(
        &ModelNames::default(),
        Asks::Chat(&request(json!({"tool_choice": "none"}))),
        &tools(),
        false,
        false,
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        &templates()
    )
    .expect("no hf")
    .is_none());
    for own in [
        json!({"tool_choice": "auto", "response_format": {"type": "json_object"}}),
        json!({"tool_choice": "auto", "regex": "[a-z]+"}),
        json!({
            "tool_choice": "auto",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "I was saying"}
            ],
            "continue_final_message": true, "add_generation_prompt": false
        }),
    ] {
        assert!(
            auto_constraint(
                &ModelNames::default(),
                Asks::Chat(&request(own.clone())),
                &tools(),
                false,
                false,
                false,
                false,
                symphony::GrammarStart::Unknown,
                TagBackend::Xgrammar,
                TagVocabulary::Current,
                &templates()
            )
            .expect("no hf")
            .is_none(),
            "{own}"
        );
    }
    let messages_auto = message_request(json!({
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}
    }));
    let tools: Vec<Tool> = serde_json::from_value(json!([{
        "type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}
    }]))
    .unwrap();
    assert!(matches!(
        auto_constraint(
            &ModelNames::default(),
            Asks::for_messages(&messages_auto, false),
            &tools,
            false,
            false,
            false,
            false,
            symphony::GrammarStart::Unknown,
            TagBackend::Xgrammar,
            TagVocabulary::Current,
            &templates()
        )
        .expect("no hf"),
        Some(ToolConstraint::StructuralTag(_))
    ));
    assert!(auto_constraint(
        &ModelNames::default(),
        Asks::for_messages(&messages_auto, true),
        &tools,
        false,
        false,
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        &templates()
    )
    .expect("no hf")
    .is_none());
    let messages_any = message_request(json!({
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any"}
    }));
    assert!(auto_constraint(
        &ModelNames::default(),
        Asks::for_messages(&messages_any, false),
        &tools,
        false,
        false,
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        &templates()
    )
    .expect("no hf")
    .is_none());
}

#[tokio::test]
async fn the_templates_table_gives_a_forced_call_and_a_json_answer_their_tags_or_refuses() {
    let model = "Qwen/Qwen3-8B";
    let with_layout =
        template::fixtures::templates_with(model, template::fixtures::qwen3_5_tokenizer()).await;
    let without_layout =
        template::fixtures::templates_with(model, template::fixtures::unrendered_tokenizer()).await;
    let hf = names(Some("hf"), Some("hf"));
    let constrain = |templates: &Templates, extra: Value| {
        super::constraint(
            &hf,
            Asks::Chat(&request(extra)),
            &tools(),
            false,
            false,
            symphony::GrammarStart::Unknown,
            TagVocabulary::Current,
            templates,
        )
        .and_then(|prepared| {
            prepared.for_start(symphony::GrammarStart::Unknown, TagVocabulary::Current)
        })
    };
    let required = tag_of(constrain(&with_layout, json!({"tool_choice": "required"})));
    assert!(required["format"].is_object(), "{required}");
    let named = tag_of(constrain(
        &with_layout,
        json!({"tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
    ));
    assert_ne!(named, required, "one call ends where the turn does");
    let answer = tag_of(constrain(
        &with_layout,
        json!({"response_format": {"type": "json_object"}}),
    ));
    assert!(answer["format"].is_object(), "{answer}");
    assert!(constrain(&with_layout, json!({"tool_choice": "auto"}))
        .expect("read")
        .is_none());
    let why = constrain(&without_layout, json!({"tool_choice": "required"})).expect_err("no tag");
    assert!(
        matches!(
            &why,
            SymphonyError::Constraint(text)
                if text.contains("no structural tag for a forced tool choice")
        ),
        "{why}"
    );
    let answer = tag_of(constrain(
        &without_layout,
        json!({"response_format": {"type": "json_object"}}),
    ));
    assert_eq!(answer["format"]["type"], "json_schema", "{answer}");
    let plain = names(None, None);
    assert!(
        super::constraint(
            &plain,
            Asks::Chat(&request(
                json!({"response_format": {"type": "json_object"}})
            )),
            &tools(),
            false,
            false,
            symphony::GrammarStart::Unknown,
            TagVocabulary::Current,
            &templates(),
        )
        .and_then(
            |prepared| prepared.for_start(symphony::GrammarStart::Unknown, TagVocabulary::Current)
        )
        .expect("read")
        .is_none(),
        "the Qwen3 table's answer tag is the schema alone, the engine's own constraint, so the \
             older registry's JSON schema stands"
    );
    let why = constrain(
        &with_layout,
        json!({"tool_choice": "required", "regex": "a+"}),
    )
    .expect_err("refused");
    assert!(
        matches!(&why, SymphonyError::Constraint(text) if text.contains("regex or ebnf")),
        "{why}"
    );
    let continued = json!({
        "tool_choice": "required",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "I"}],
        "continue_final_message": true, "add_generation_prompt": false,
    });
    assert!(
        request(continued.clone()).continues_final_assistant(),
        "the request continues"
    );
    let why = constrain(&with_layout, continued).expect_err("refused");
    assert!(
        matches!(
            &why,
            SymphonyError::Constraint(text)
                if text.contains("cannot continue the assistant's message")
        ),
        "{why}"
    );
}

#[tokio::test]
async fn messages_are_read_by_the_same_tables_and_their_tool_choice_forces_calls() {
    let plain = ModelNames::default();
    let read = reads(&plain, "Qwen/Qwen3-8B", &templates())
        .expect("read")
        .expect("the registry's table");
    assert_eq!(read.name(), "qwen3");
    let no_calls = super::super::assign(
        &plain,
        Asks::for_messages(
            &message_request(json!({"tool_choice": {"type": "none"}})),
            false,
        ),
        None,
        PROMPT,
        &templates(),
    )
    .expect("read");
    assert_eq!(no_calls.format.name(), "qwen3");
    assert_eq!(no_calls.format.call_syntax(), None);
    assert_eq!(no_calls.forbids_calls, Forbids::Nothing);
    let forbidden = super::super::assign(
        &plain,
        Asks::for_messages(
            &message_request(json!({
                "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
                "tool_choice": {"type": "none"}
            })),
            false,
        ),
        None,
        PROMPT,
        &templates(),
    )
    .expect("read");
    assert_eq!(forbidden.format.name(), "qwen3");
    assert!(
        forbidden.format.call_syntax().is_some(),
        "the table keeps its calls under none over declared tools"
    );
    assert_eq!(forbidden.forbids_calls, Forbids::Every);
    let taken = super::super::assign(
        &plain,
        Asks::Messages {
            request: &message_request(json!({"tool_choice": {"type": "none"}})),
            continues: false,
            has_tools: true,
            shared_tools: None,
        },
        None,
        PROMPT,
        &templates(),
    )
    .expect("read");
    assert!(
        taken.format.call_syntax().is_some(),
        "the declaration is read from the ask, not from the request's emptied field"
    );
    assert_eq!(taken.forbids_calls, Forbids::Every);
    let constrain = |extra: Value| {
        super::constraint(
            &plain,
            Asks::for_messages(&message_request(extra), false),
            &tools(),
            false,
            false,
            symphony::GrammarStart::Unknown,
            TagVocabulary::Current,
            &templates(),
        )
        .and_then(|prepared| {
            prepared.for_start(symphony::GrammarStart::Unknown, TagVocabulary::Current)
        })
    };
    let any = tag_of(constrain(json!({"tool_choice": {"type": "any"}})));
    let one = tag_of(constrain(
        json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": true}}),
    ));
    let tool = tag_of(constrain(
        json!({"tool_choice": {"type": "tool", "name": "lookup"}}),
    ));
    assert_ne!(any, one, "one call ends where the turn does");
    assert_eq!(tool, one, "a named tool is one call");
    assert!(constrain(json!({"tool_choice": {"type": "auto"}}))
        .expect("read")
        .is_none());
    assert!(constrain(json!({})).expect("read").is_none());
    let assigned = super::super::assign(
        &plain,
        Asks::for_messages(&message_request(json!({})), false),
        None,
        PROMPT,
        &templates(),
    )
    .expect("read");
    assert_eq!(assigned.format.name(), "qwen3");
    assert_eq!(assigned.prompt, "<|im_start|>assistant\n<think>\n");
    let hf = names(Some("hf"), None);
    let unrendered = template::fixtures::templates_with(
        "Qwen/Qwen3-8B",
        template::fixtures::unrendered_tokenizer(),
    )
    .await;
    let why = super::constraint(
        &hf,
        Asks::for_messages(
            &message_request(json!({"tool_choice": {"type": "any"}})),
            false,
        ),
        &tools(),
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagVocabulary::Current,
        &unrendered,
    )
    .expect_err("no tag");
    assert!(
        matches!(&why, SymphonyError::Constraint(text) if text.contains("no structural tag")),
        "{why}"
    );
}

#[test]
fn the_decision_says_when_its_constraint_starts_at_the_first_token() {
    use ConstrainedDecoding::{Always, Requested};
    use GrammarStart::{AfterReasoning, FirstToken, Unknown};

    let templates = Arc::new(templates());
    let auto_tag = || AutoTag {
        labels: pair(Some("deepseek_v4"), Some("deepseek_v4")),
        flags: Names::default(),
        by_alias: None,
        request: auto_chat(request(json!({"tools": tools()}))),
        reasoning_open: true,
        model_opens_thought: false,
        thought_closed: false,
        only_strict: false,
        templates: Arc::clone(&templates),
    };
    let decided = |policy, start, turn: Option<ToolConstraint>| {
        worker_constraint(
            WorkerDecoding::single(
                policy,
                start,
                TagVocabulary::Current,
                TagBackend::Xgrammar,
                false,
            ),
            Ok(Prepared::None),
            || Ok(turn),
            auto_tag,
        )
        .expect("decided")
    };
    for start in [FirstToken, AfterReasoning, Unknown] {
        let auto = decided(Always, start, None);
        assert!(auto.constraint.is_some(), "{start:?}: the auto tag");
        assert_eq!(auto.first_token, start == FirstToken, "{start:?}");
        assert!(auto.table, "{start:?}: the table built the auto tag");
        let none = decided(Requested, start, None);
        assert!(
            none.constraint.is_none() && !none.first_token && !none.table,
            "{start:?}: nothing shaped"
        );
    }
    let turn = decided(
        Always,
        FirstToken,
        Some(ToolConstraint::StructuralTag("turn".to_string())),
    );
    assert!(turn.whole_turn && turn.first_token && turn.table);
    for start in [FirstToken, AfterReasoning, Unknown] {
        for built_for_first_token in [true, false] {
            let prepared = worker_constraint(
                WorkerDecoding::single(
                    Requested,
                    start,
                    TagVocabulary::Current,
                    TagBackend::Xgrammar,
                    false,
                ),
                Ok(Prepared::Constraint {
                    constraint: ToolConstraint::StructuralTag("prepared".to_string()),
                    first_token: built_for_first_token,
                    table: true,
                }),
                || Ok(None),
                auto_tag,
            )
            .expect("decided");
            assert!(
                prepared.constraint.is_some() && prepared.table,
                "{start:?}: kept as it is, the table's"
            );
            assert_eq!(
                prepared.first_token, built_for_first_token,
                "{start:?}: as the table built it, not as the worker starts"
            );
        }
    }
}

#[test]
fn the_selected_workers_policy_decides_once() {
    use ConstrainedDecoding::{Always, Requested};
    use GrammarStart::{AfterReasoning, FirstToken, Unknown};

    let tag = |text: &str| ToolConstraint::StructuralTag(text.to_string());
    let refusal = |why: &str| SymphonyError::Constraint(why.to_string());
    let templates = Arc::new(templates());
    let auto_tag = || AutoTag {
        labels: pair(Some("deepseek_v4"), Some("deepseek_v4")),
        flags: Names::default(),
        by_alias: None,
        request: auto_chat(request(json!({"tools": tools()}))),
        reasoning_open: true,
        model_opens_thought: false,
        thought_closed: false,
        only_strict: false,
        templates: Arc::clone(&templates),
    };
    let decide = |policy,
                  start,
                  prepared: PreparedConstraint,
                  turn: Result<Option<ToolConstraint>, SymphonyError>| {
        let built = std::cell::RefCell::new(Vec::new());
        let decided = worker_constraint(
            WorkerDecoding::single(
                policy,
                start,
                TagVocabulary::Current,
                TagBackend::Xgrammar,
                false,
            ),
            prepared,
            || {
                built.borrow_mut().push("turn");
                turn
            },
            || {
                built.borrow_mut().push("auto");
                auto_tag()
            },
        )
        .map(|decided| {
            let text = decided.constraint.map(|constraint| constraint.to_tuple().1);
            (
                text,
                decided.whole_turn,
                decided.by_policy,
                decided.table_tag.is_some(),
            )
        });
        (decided, built.into_inner())
    };
    let found = |text: &str| Ok((Some(text.to_string()), false, false, false));
    let auto = |start| {
        let text = auto_tag()
            .for_start(
                grammar_start_from(start),
                TagBackend::Xgrammar,
                TagVocabulary::Current,
            )
            .expect("a table")
            .map(|constraint| constraint.to_tuple().1);
        assert!(text.is_some(), "{start:?}");
        Ok((text, false, true, true))
    };

    for start in [FirstToken, AfterReasoning, Unknown] {
        assert_eq!(
            decide(
                Requested,
                start,
                Ok(Prepared::Constraint {
                    constraint: tag("prepared"),
                    first_token: false,
                    table: true,
                }),
                Ok(Some(tag("turn")))
            ),
            (found("prepared"), vec![])
        );
        assert_eq!(
            decide(
                Requested,
                start,
                Err(refusal("no tag")),
                Ok(Some(tag("turn")))
            ),
            (Err(SymphonyError::Constraint("no tag".to_string())), vec![])
        );
        assert_eq!(
            decide(Requested, start, Ok(Prepared::None), Ok(Some(tag("turn")))),
            (Ok((None, false, false, false)), vec![])
        );
    }
    assert_eq!(
        decide(
            Always,
            FirstToken,
            Err(refusal("no tag")),
            Ok(Some(tag("turn")))
        ),
        (
            Ok((Some("turn".to_string()), true, true, false)),
            vec!["turn"]
        )
    );
    assert_eq!(
        decide(
            Always,
            FirstToken,
            Ok(Prepared::None),
            Err(refusal("cannot hold"))
        ),
        (
            Err(SymphonyError::Constraint("cannot hold".to_string())),
            vec!["turn"]
        )
    );
    assert_eq!(
        decide(
            Always,
            FirstToken,
            Ok(Prepared::Constraint {
                constraint: tag("prepared"),
                first_token: false,
                table: true,
            }),
            Ok(None)
        ),
        (found("prepared"), vec!["turn"])
    );
    assert_eq!(
        decide(Always, FirstToken, Err(refusal("no tag")), Ok(None)),
        (
            Err(SymphonyError::Constraint("no tag".to_string())),
            vec!["turn"]
        )
    );
    assert_eq!(
        decide(Always, FirstToken, Ok(Prepared::None), Ok(None)),
        (auto(FirstToken), vec!["turn", "auto"])
    );
    for start in [AfterReasoning, Unknown] {
        assert_eq!(
            decide(Always, start, Err(refusal("no tag")), Ok(Some(tag("turn")))),
            (Err(SymphonyError::Constraint("no tag".to_string())), vec![])
        );
        assert_eq!(
            decide(
                Always,
                start,
                Ok(Prepared::Constraint {
                    constraint: tag("prepared"),
                    first_token: false,
                    table: true,
                }),
                Ok(Some(tag("turn")))
            ),
            (found("prepared"), vec![])
        );
        assert_eq!(
            decide(Always, start, Ok(Prepared::None), Ok(Some(tag("turn")))),
            (auto(start), vec!["auto"])
        );
    }
    let nothing = worker_constraint(
        WorkerDecoding::single(
            Always,
            AfterReasoning,
            TagVocabulary::Current,
            TagBackend::Xgrammar,
            false,
        ),
        Ok(Prepared::None),
        || Ok(None),
        || AutoTag {
            labels: pair(Some("deepseek_v4"), Some("deepseek_v4")),
            flags: Names::default(),
            by_alias: None,
            request: auto_chat(request(json!({}))),
            reasoning_open: true,
            model_opens_thought: false,
            thought_closed: false,
            only_strict: false,
            templates: Arc::clone(&templates),
        },
    )
    .unwrap();
    assert!(nothing.constraint.is_none() && !nothing.by_policy && nothing.table_tag.is_none());
    assert_eq!(
        decide(Requested, Unknown, Ok(Prepared::None), Ok(None)).0,
        Ok((None, false, false, false))
    );
}

#[test]
fn a_json_answers_tag_derives_for_the_selected_worker_and_the_worker_a_retry_takes() {
    use GrammarStart::{AfterReasoning, FirstToken, Unknown};
    let worker = |start: Option<&str>| -> Arc<dyn Worker> {
        let mut builder =
            BasicWorkerBuilder::new("grpc://engine:50051").worker_type(WorkerType::Regular);
        if let Some(start) = start {
            builder = builder.label(WorkerGrammarStart::LABEL, start);
        }
        Arc::new(builder.build())
    };
    let pool = [worker(Some("first_token")), worker(None)];
    assert_eq!(grammar_start_of(&pool), symphony::GrammarStart::Either);
    let deepseek = names(Some("deepseek_v4"), Some("deepseek_v4"));
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    let asked = request(json!({"response_format": {
        "type": "json_schema", "json_schema": {"name": "city", "schema": schema},
    }}));
    let prepared = super::constraint(
        &deepseek,
        Asks::Chat(&asked),
        &[],
        true,
        false,
        grammar_start_of(&pool),
        vocabulary_of(&pool),
        &templates(),
    );
    let Ok(Prepared::Answer(answer)) = prepared else {
        panic!("the answer's tag, derived per worker, not {prepared:?}");
    };
    let decided = |start| {
        worker_constraint(
            WorkerDecoding::single(
                ConstrainedDecoding::Requested,
                start,
                TagVocabulary::Current,
                TagBackend::Xgrammar,
                false,
            ),
            Ok(Prepared::Answer(Arc::clone(&answer))),
            || panic!("requested: the whole turn is not asked"),
            || panic!("requested: the auto tag is not asked"),
        )
        .expect("decided")
    };
    for start in [AfterReasoning, Unknown] {
        let decided = decided(start);
        assert!(
            decided.constraint.is_none(),
            "{start:?}: the schema alone, the engine's own constraint, not {:?}",
            decided.constraint
        );
        assert!(!decided.by_policy && !decided.whole_turn, "{start:?}");
        assert!(
            !decided.table,
            "{start:?}: no tag, so nothing the table built"
        );
        let stamp = decided
            .table_tag
            .expect("the derivation goes with the plan");
        assert_eq!(
            stamp
                .tag_for(start, TagBackend::Xgrammar, TagVocabulary::Current)
                .expect("a table"),
            None,
            "{start:?}"
        );
        assert_eq!(stamp.schema(), Some(&schema), "{start:?}");
    }
    let first = decided(FirstToken);
    let Some(ToolConstraint::StructuralTag(text)) = first.constraint else {
        panic!("the closed thought then the schema: {:?}", first.constraint);
    };
    let tag: Value = serde_json::from_str(&text).expect("JSON");
    assert_eq!(tag["format"]["elements"][0]["end"], "</think>", "{tag}");
    assert_eq!(tag["format"]["elements"][1]["type"], "json_schema", "{tag}");
    assert_eq!(tag["format"]["elements"][1]["json_schema"], schema, "{tag}");
    assert!(!first.by_policy && !first.whole_turn);
    assert!(first.table, "the tag is the table's");
    let stamp = first.table_tag.expect("the derivation goes with the plan");
    assert_eq!(
        stamp
            .tag_for(AfterReasoning, TagBackend::Xgrammar, TagVocabulary::Current)
            .expect("a table"),
        None
    );
    assert_eq!(
        stamp
            .tag_for(Unknown, TagBackend::Xgrammar, TagVocabulary::Current)
            .expect("a table"),
        None
    );
    assert_eq!(
        stamp
            .tag_for(FirstToken, TagBackend::Xgrammar, TagVocabulary::Current)
            .expect("a table")
            .as_deref(),
        Some(text.as_str())
    );
    assert_eq!(stamp.schema(), Some(&schema));
    let forced = request(json!({"tool_choice": "required"}));
    let Ok(Prepared::OpensWithFreeText {
        constraint: ToolConstraint::StructuralTag(call),
        first_token,
    }) = super::constraint(
        &deepseek,
        Asks::Chat(&forced),
        &tools(),
        true,
        false,
        grammar_start_of(&pool),
        vocabulary_of(&pool),
        &templates(),
    )
    else {
        panic!("a forced tag, marked");
    };
    let call: Value = serde_json::from_str(&call).expect("JSON");
    assert_eq!(call["format"]["elements"][0]["type"], "any_text", "{call}");
    assert!(
        !first_token,
        "the pool's start is either: not built for the first token"
    );
}

#[test]
fn the_auto_tag_derives_again_for_the_start_of_the_worker_a_retry_takes() {
    use WorkerGrammarStart::{AfterReasoning, FirstToken, Unknown};
    let templates = Arc::new(templates());
    let names = names(Some("deepseek_v4"), Some("deepseek_v4"));
    let chat = request(json!({"tools": tools()}));
    let messages = message_request(json!({
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}]
    }));
    let tags = [
        AutoTag {
            labels: names.labels.clone(),
            flags: Names::default(),
            by_alias: None,
            request: auto_chat(chat.clone()),
            reasoning_open: true,
            model_opens_thought: false,
            thought_closed: false,
            only_strict: false,
            templates: Arc::clone(&templates),
        },
        AutoTag {
            labels: names.labels.clone(),
            flags: Names::default(),
            by_alias: None,
            request: AutoRequest::Messages {
                request: Arc::new(messages.clone()),
                tools: tools().into(),
                continues: false,
                has_tools: messages.tools.is_some(),
            },
            reasoning_open: true,
            model_opens_thought: false,
            thought_closed: false,
            only_strict: false,
            templates: Arc::clone(&templates),
        },
    ];
    for auto_tag in &tags {
        let built = |start| {
            let constraint = match &auto_tag.request {
                AutoRequest::Chat(..) => auto_constraint(
                    &names,
                    Asks::Chat(&chat),
                    &chat.callable_tools(),
                    true,
                    false,
                    false,
                    false,
                    start,
                    TagBackend::Xgrammar,
                    TagVocabulary::Current,
                    &templates,
                ),
                AutoRequest::Messages { .. } => auto_constraint(
                    &names,
                    Asks::for_messages(&messages, false),
                    &tools(),
                    true,
                    false,
                    false,
                    false,
                    start,
                    TagBackend::Xgrammar,
                    TagVocabulary::Current,
                    &templates,
                ),
            };
            tag_of(constraint)
        };
        let derived = |start| {
            let tag = TagForStart::tag_for(
                auto_tag,
                start,
                TagBackend::Xgrammar,
                TagVocabulary::Current,
            )
            .expect("a table")
            .expect("a tag");
            serde_json::from_str::<Value>(&tag).expect("a tag as JSON")
        };
        let unknown = derived(Unknown);
        assert_eq!(
            unknown,
            built(symphony::GrammarStart::Unknown),
            "{auto_tag:?}"
        );
        let bare = derived(AfterReasoning);
        assert_eq!(bare, built(symphony::GrammarStart::AfterReasoning));
        assert_ne!(bare, unknown);
        let first = derived(FirstToken);
        assert_eq!(first, built(symphony::GrammarStart::FirstToken));
        assert_eq!(first["format"]["elements"][0]["end"], "</think>", "{first}");
        assert_eq!(first["format"]["elements"][1], bare["format"]);
    }
    let none = AutoTag {
        labels: names.labels,
        flags: Names::default(),
        by_alias: None,
        request: auto_chat(request(json!({}))),
        reasoning_open: true,
        model_opens_thought: false,
        thought_closed: false,
        only_strict: false,
        templates,
    };
    for start in [Unknown, AfterReasoning, FirstToken] {
        assert_eq!(
            TagForStart::tag_for(&none, start, TagBackend::Xgrammar, TagVocabulary::Current),
            Ok(None)
        );
    }
    assert!(format!("{none:?}").contains("Qwen/Qwen3-8B"));
}

#[test]
fn the_whole_turn_holds_the_answer_and_the_calls() {
    let free = whole(json!({}), None);
    assert_eq!(
        after_thought(&free)["elements"][1],
        json!({"type": "any_text", "excludes": ["<|done|>", "<|stop|>"]})
    );
    assert_eq!(
        after_thought(&whole(json!({"tools": weather()}), None))["type"],
        "or"
    );
    let required = whole(json!({"tools": weather(), "tool_choice": "required"}), None);
    assert_eq!(after_thought(&required)["type"], "sequence");
    let json_answer = whole(json!({"response_format": {"type": "json_object"}}), None);
    assert_eq!(
        after_thought(&json_answer)["elements"][1],
        json!({"type": "json_schema", "json_schema": {"type": "object"}})
    );
    let regex = whole(json!({"regex": "(yes|no)"}), None);
    assert_eq!(
        after_thought(&regex)["elements"][1],
        json!({"type": "regex", "pattern": "(yes|no)"})
    );
    let ebnf = whole(json!({"ebnf": "root ::= \"y\""}), None);
    assert_eq!(after_thought(&ebnf)["elements"][1]["type"], "grammar");
    assert_eq!(
        turn(
            json!({"tools": weather(), "tool_choice": "required", "ebnf": "start: \"y\""}),
            None
        ),
        Ok(Some(required))
    );
}

#[test]
fn the_prompt_says_where_the_turn_starts() {
    let thinking = whole(json!({}), Some("<|via|>notes<|body|>Let me"));
    assert_eq!(thinking["elements"][0]["begin"], "");
    let after = whole(
        json!({}),
        Some("<|via|>notes<|body|>Plan.<|stop|><|head|>assistant"),
    );
    assert_eq!(after["elements"][0]["value"], "<|via|>reply<|body|>");

    let answering = Some("<|via|>reply<|body|>The answer");
    assert_eq!(
        whole(json!({}), answering)["elements"][0]["type"],
        "any_text"
    );
    for extra in [
        json!({"tools": weather(), "tool_choice": "required"}),
        json!({"tools": weather(), "tool_choice": {"type": "allowed_tools",
            "mode": "required", "tools": [{"type": "function", "name": "get_weather"}]}}),
        json!({"response_format": {"type": "json_object"}}),
    ] {
        assert_eq!(turn(extra, answering), Ok(None));
    }
    assert_eq!(turn(json!({"tools": weather()}), Some("Hello")), Ok(None));
    let calling = " to=get_weather<|via|>notes <|as|>xml<|body|><arg name=\"city\">\nPa";
    assert_eq!(
        whole(json!({"tools": weather()}), Some(calling))["elements"][0]["type"],
        "any_text"
    );
}

#[test]
fn the_whole_turn_refuses_what_it_cannot_hold() {
    let refused = |extra: Value| turn(extra, None).is_err();
    let served = |extra: Value| turn(extra, None).expect("held").is_some();
    let named = |name: &str| {
        json!([{"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}}}}])
    };
    for choice in [json!("auto"), json!("none"), json!("required")] {
        assert!(refused(
            json!({"tools": named("get weather"), "tool_choice": choice})
        ));
    }
    let key = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"say \"hi\"": {"type": "string"}}}}}]);
    assert!(refused(json!({"tools": key})));

    let tuple = |strict: bool| {
        json!([{"type": "function", "function": {"name": "f", "strict": strict,
            "parameters": {"type": "object", "properties": {"p": {"type": "tuple"}},
                "required": ["p"]}}}])
    };
    assert!(refused(json!({"tools": tuple(true)})));
    assert!(served(json!({"tools": tuple(false)})));
    assert!(served(json!({"tools": tuple(true), "tool_choice": "none"})));

    let strict = json!([{"type": "function", "function": {"name": "f", "strict": true,
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
    for extra in [
        json!({"tools": strict, "regex": "(a|b)"}),
        json!({"tools": strict, "ebnf": "root ::= \"y\""}),
        json!({"tools": weather(), "parallel_tool_calls": false, "regex": "(a|b)"}),
        json!({"ebnf": "start: \"y\""}),
        json!({"tools": weather(), "ebnf": "start: \"y\""}),
    ] {
        assert!(refused(extra.clone()), "{extra}");
    }
    for extra in [
        json!({"tools": strict}),
        json!({"tools": strict, "response_format": {"type": "json_object"}}),
        json!({"tools": strict, "tool_choice": "required", "regex": "(a|b)"}),
        json!({"tools": weather(), "regex": "(a|b)"}),
        json!({"tools": weather(), "parallel_tool_calls": false}),
        json!({"regex": "(a|b)", "parallel_tool_calls": false}),
    ] {
        assert!(served(extra.clone()), "{extra}");
    }
    let why = turn(json!({"ebnf": "start: \"y\""}), None).expect_err("refused");
    assert!(why.contains("Lark"), "{why}");
}

#[test]
fn over_its_limits_the_whole_turn_leaves_the_tags_to_decide() {
    let properties: serde_json::Map<String, Value> = (0
        ..=symphony::OutputSpelling::MAX_TOOL_PARAMETERS)
        .map(|i| (format!("p{i}"), json!({"type": "string"})))
        .collect();
    let wide = json!([{"type": "function", "function": {"name": "wide",
        "parameters": {"type": "object", "properties": properties}}}]);
    assert_eq!(turn(json!({"tools": wide}), None), Ok(None));

    let huge = "x".repeat(symphony::OutputSpelling::MAX_TAG_BYTES);
    let large = json!([{"type": "function", "function": {"name": "large",
    "parameters": {"type": "object", "properties": {
        "p": {"type": "string", "enum": [huge]}
    }}}}]);
    assert_eq!(turn(json!({"tools": large}), None), Ok(None));
}

#[test]
fn a_messages_choice_takes_the_turn_its_chat_twin_takes() {
    let tools = json!([{"name": "get_weather", "input_schema": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]);
    let prompt = "user<|head|>assistant";
    for (choice, chat) in [
        (json!({"type": "auto"}), json!({})),
        (json!({"type": "any"}), json!({"tool_choice": "required"})),
        (
            json!({"type": "any", "disable_parallel_tool_use": true}),
            json!({"tool_choice": "required", "parallel_tool_calls": false}),
        ),
        (
            json!({"type": "tool", "name": "get_weather"}),
            json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}),
        ),
        (json!({"type": "none"}), json!({"tool_choice": "none"})),
    ] {
        let messages = message_request(json!({"tools": tools, "tool_choice": choice}));
        let mut chat = chat;
        chat["tools"] = weather();
        let tag = |constraint: Result<Option<ToolConstraint>, SymphonyError>| {
            tag_of(constraint)["format"].clone()
        };
        let chat = request(chat);
        assert_eq!(
            tag(turn_of(
                &turn_table(),
                Asks::for_messages(&messages, false),
                &messages.chat_tools(),
                prompt,
                TagBackend::Xgrammar,
                TagVocabulary::Current,
            )),
            tag(turn_of(
                &turn_table(),
                Asks::Chat(&chat),
                &chat.effective_tool_list(),
                prompt,
                TagBackend::Xgrammar,
                TagVocabulary::Current,
            )),
            "{choice}"
        );
    }
}

#[test]
fn only_the_response_templates_table_spells_a_whole_turn() {
    let request = request(json!({"tools": weather(), "tool_choice": "required"}));
    for names in [(names(Some("qwen3"), None)), names(None, None)] {
        assert!(matches!(
            turn_constraint(
                &names,
                Asks::Chat(&request),
                &request.effective_tool_list(),
                PROMPT,
                TagBackend::Xgrammar,
                TagVocabulary::Current,
                &templates()
            ),
            Ok(None)
        ));
    }
    let why = turn_constraint(
        &names(Some("hf"), None),
        Asks::Chat(&request),
        &request.effective_tool_list(),
        PROMPT,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        &templates(),
    )
    .expect_err("refused");
    assert_eq!(
        why,
        SymphonyError::Template("no tokenizer is registered for model 'Qwen/Qwen3-8B'".to_string())
    );
}

#[test]
fn the_models_workers_name_the_vocabulary_when_one_takes_the_older() {
    use WorkerType::{Decode, Encode, Prefill, Regular};
    let worker = |kind: WorkerType, vocabulary: Option<&str>| -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new("grpc://engine:50051").worker_type(kind);
        if let Some(vocabulary) = vocabulary {
            builder = builder.label(TagVocabulary::LABEL, vocabulary);
        }
        Arc::new(builder.build())
    };
    assert_eq!(vocabulary_of(&[]), TagVocabulary::Current);
    assert_eq!(
        vocabulary_of(&[worker(Regular, None)]),
        TagVocabulary::Current
    );
    assert_eq!(
        vocabulary_of(&[worker(Regular, Some("current"))]),
        TagVocabulary::Current
    );
    assert_eq!(
        vocabulary_of(&[worker(Regular, Some("older"))]),
        TagVocabulary::Older
    );
    assert_eq!(
        vocabulary_of(&[worker(Regular, None), worker(Decode, Some("older"))]),
        TagVocabulary::Older
    );
    assert_eq!(
        vocabulary_of(&[
            worker(Regular, None),
            worker(Prefill, Some("older")),
            worker(Encode, Some("older"))
        ]),
        TagVocabulary::Current
    );
}

#[test]
fn the_models_workers_name_the_backend_when_one_compiles_no_tags() {
    use WorkerType::{Decode, Encode, Prefill, Regular};
    let worker = |kind: WorkerType, labels: &[(&str, &str)]| -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new("grpc://engine:50051").worker_type(kind);
        for (k, v) in labels {
            builder = builder.label(*k, *v);
        }
        Arc::new(builder.build())
    };
    assert_eq!(backend_of(&[]), TagBackend::Xgrammar);
    assert_eq!(backend_of(&[worker(Regular, &[])]), TagBackend::Xgrammar);
    assert_eq!(
        backend_of(&[worker(Regular, &[(TagVocabulary::LABEL, "outlines")])]),
        TagBackend::Outlines
    );
    assert_eq!(
        backend_of(&[worker(Regular, &[(TagBackend::LABEL, "outlines")])]),
        TagBackend::Outlines
    );
    assert_eq!(
        backend_of(&[
            worker(Regular, &[]),
            worker(Decode, &[(TagVocabulary::LABEL, "outlines")]),
        ]),
        TagBackend::Outlines
    );
    assert_eq!(
        backend_of(&[
            worker(Regular, &[(TagVocabulary::LABEL, "outlines")]),
            worker(Decode, &[(TagVocabulary::LABEL, "llguidance")]),
        ]),
        TagBackend::Llguidance
    );
    assert_eq!(
        backend_of(&[
            worker(Regular, &[]),
            worker(Encode, &[(TagVocabulary::LABEL, "llguidance")]),
        ]),
        TagBackend::Xgrammar
    );
    assert_eq!(
        backend_of(&[
            worker(Decode, &[]),
            worker(Prefill, &[(TagVocabulary::LABEL, "outlines")]),
        ]),
        TagBackend::Outlines
    );
}

#[test]
fn compiled_forced_calls_in_a_mixed_pool_work_on_xgrammar_and_refuse_on_outlines() {
    let read = Reading(symphony::formats::Table::Qwen3.shared(), true);
    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "qwen3-template",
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
    .expect("request");
    let tools = req.effective_tool_list();
    let mk_prepared = || {
        // Pool reports Outlines because a mixed pool contains an outlines member.
        constraint_for(
            &read,
            Asks::Chat(&req),
            &tools,
            None,
            false,
            false,
            false,
            false,
            symphony::GrammarStart::FirstToken,
            TagBackend::Outlines,
            TagVocabulary::Current,
        )
    };
    let decoding = |backend: TagBackend| {
        WorkerDecoding::single(
            ConstrainedDecoding::Requested,
            WorkerGrammarStart::FirstToken,
            TagVocabulary::Current,
            backend,
            false,
        )
    };
    let dummy_auto = || AutoTag {
        labels: Names::default(),
        flags: Names::default(),
        by_alias: None,
        request: AutoRequest::Chat(Arc::new(req.clone()), ProviderProfile::Generic),
        reasoning_open: false,
        model_opens_thought: false,
        thought_closed: false,
        only_strict: false,
        templates: Arc::new(templates()),
    };

    // Selecting an xgrammar worker succeeds and pins backend on retries.
    let xgr = worker_constraint(
        decoding(TagBackend::Xgrammar),
        mk_prepared(),
        || Ok(None),
        dummy_auto,
    )
    .expect("xgrammar worker succeeds in mixed pool");
    assert!(xgr.constraint.is_some());
    assert!(xgr.pins_backend);

    // Selecting an outlines or llguidance worker fails with a 400-level Constraint error.
    for backend in [TagBackend::Outlines, TagBackend::Llguidance] {
        let err = worker_constraint(decoding(backend), mk_prepared(), || Ok(None), dummy_auto)
            .err()
            .expect("non-xgrammar worker must refuse compiled forced call");
        assert!(err
            .to_string()
            .contains(grammar_backend_from(backend).name()));
    }

    // Compiled standalone JSON answer on llguidance succeeds via json_schema_alone (5095409148).
    let answer_req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "qwen3-template",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "reply",
                "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
            },
        },
    }))
    .expect("answer request");
    let answer_prepared = constraint_for(
        &read,
        Asks::Chat(&answer_req),
        &[],
        None,
        false,
        false,
        false,
        false,
        symphony::GrammarStart::FirstToken,
        TagBackend::Llguidance,
        TagVocabulary::Current,
    );
    let llg = worker_constraint(
        decoding(TagBackend::Llguidance),
        answer_prepared,
        || Ok(None),
        dummy_auto,
    )
    .expect("llguidance compiles standalone JSON answer on compiled template");
    assert!(matches!(
        llg.constraint,
        Some(ToolConstraint::JsonSchema(_))
    ));
    assert!(llg.pins_backend);

    // decides_alike enforces matching backend under Requested and Always, including PD Prefill.
    let w_xgr = BasicWorkerBuilder::new("grpc://xgr:50051")
        .label(WorkerGrammarStart::LABEL, "after_reasoning")
        .build();
    let w_out_first = BasicWorkerBuilder::new("grpc://out1:50051")
        .label(WorkerGrammarStart::LABEL, "first_token")
        .label(TagVocabulary::LABEL, TagVocabulary::OUTLINES)
        .build();
    let w_out_after = BasicWorkerBuilder::new("grpc://out2:50051")
        .label(WorkerGrammarStart::LABEL, "after_reasoning")
        .label(TagVocabulary::LABEL, TagVocabulary::OUTLINES)
        .build();
    let w_llg = BasicWorkerBuilder::new("grpc://llg:50051")
        .label(WorkerGrammarStart::LABEL, "first_token")
        .label(TagVocabulary::LABEL, TagVocabulary::LLGUIDANCE)
        .build();
    let w_prefill_out = BasicWorkerBuilder::new("grpc://pre:50051")
        .worker_type(WorkerType::Prefill)
        .label(TagVocabulary::LABEL, TagVocabulary::OUTLINES)
        .build();
    let w_prefill_xgr = BasicWorkerBuilder::new("grpc://pre-xgr:50051")
        .worker_type(WorkerType::Prefill)
        .build();
    assert!(decoding(TagBackend::Xgrammar).decides_alike(&w_xgr));
    assert!(!decoding(TagBackend::Xgrammar).decides_alike(&w_out_first));
    assert!(!decoding(TagBackend::Xgrammar).decides_alike(&w_llg));
    assert!(!decoding(TagBackend::Xgrammar).decides_alike(&w_prefill_out));
    assert!(decoding(TagBackend::Xgrammar).decides_alike(&w_prefill_xgr));
    assert!(decoding(TagBackend::Outlines).decides_alike(&w_out_first));
    assert!(!decoding(TagBackend::Outlines).decides_alike(&w_out_after));
    assert!(!decoding(TagBackend::Outlines).decides_alike(&w_xgr));

    // CompiledCallTag shares the unfiltered request's Arc<[Tool]> and Unknown tags reuse on AfterReasoning.
    let prepared_unknown = constraint_for(
        &read,
        Asks::Chat(&req),
        &tools,
        None,
        true,
        false,
        false,
        true,
        symphony::GrammarStart::Unknown,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
    )
    .expect("prepared unknown");
    let Prepared::CompiledCall { call, .. } = prepared_unknown else {
        panic!("expected CompiledCall");
    };
    assert!(
        Arc::ptr_eq(&call.tools, req.tools.as_ref().expect("request tools")),
        "unfiltered compiled call shares request Arc<[Tool]> without cloning tools"
    );
    assert!(
        !call.starts_at_once(),
        "qwen3 has no opened_call_grammar, so starts_at_once stays false even with answer_opened"
    );
    let sentinel = ToolConstraint::StructuralTag("PREPARED_UNKNOWN_TAG".to_string());
    let reused = worker_constraint(
        WorkerDecoding::single(
            ConstrainedDecoding::Requested,
            WorkerGrammarStart::AfterReasoning,
            TagVocabulary::Current,
            TagBackend::Xgrammar,
            false,
        ),
        Ok(Prepared::CompiledCall {
            constraint: Some(sentinel.clone()),
            prepared_start: symphony::GrammarStart::Unknown,
            first_token: false,
            call: Arc::clone(&call),
        }),
        || Ok(None),
        dummy_auto,
    )
    .expect("after_reasoning reuses Unknown-pool tag");
    assert_eq!(
        reused.constraint.map(|c| c.to_tuple()),
        Some(sentinel.to_tuple()),
        "Unknown-pool tag must be reused on AfterReasoning without rebuilding"
    );
    let rebuilt = worker_constraint(
        WorkerDecoding::single(
            ConstrainedDecoding::Requested,
            WorkerGrammarStart::FirstToken,
            TagVocabulary::Current,
            TagBackend::Xgrammar,
            false,
        ),
        Ok(Prepared::CompiledCall {
            constraint: Some(sentinel),
            prepared_start: symphony::GrammarStart::Unknown,
            first_token: false,
            call,
        }),
        || Ok(None),
        dummy_auto,
    )
    .expect("first_token rebuilds from Unknown");
    assert_ne!(
        rebuilt.constraint.map(|c| c.to_tuple().1),
        Some("PREPARED_UNKNOWN_TAG".to_string()),
        "FirstToken must rebuild instead of reusing an Unknown-pool tag"
    );

    // Mixed FirstToken Xgrammar + AfterReasoning Outlines pool (GrammarStart::Either): compiled
    // forced call with open thought derives for the selected worker's FirstToken start (mandatory
    // `</think>`, not Either's optional `</think>`) and attaches a restampable TagForStart.
    let mixed_either = constraint_for(
        &read,
        Asks::Chat(&req),
        &tools,
        None,
        true,
        false,
        false,
        false,
        symphony::GrammarStart::Either,
        TagBackend::Outlines,
        TagVocabulary::Current,
    );
    let direct_first = calls_tag(
        &read.0,
        true,
        "qwen3-template",
        &tools,
        false,
        true,
        false,
        false,
        symphony::GrammarStart::FirstToken,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        false,
    )
    .expect("direct FirstToken tag");
    let direct_after = calls_tag(
        &read.0,
        true,
        "qwen3-template",
        &tools,
        false,
        true,
        false,
        false,
        symphony::GrammarStart::AfterReasoning,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        false,
    )
    .expect("direct AfterReasoning tag");
    let selected = worker_constraint(
        decoding(TagBackend::Xgrammar),
        mixed_either,
        || Ok(None),
        dummy_auto,
    )
    .expect("selected FirstToken xgrammar worker succeeds");
    assert!(selected.first_token);
    assert!(selected.pins_backend);
    assert_eq!(
        selected.constraint.as_ref().map(ToolConstraint::to_tuple),
        Some(("structural_tag".to_string(), told(&direct_first).0)),
        "selected FirstToken xgrammar worker gets FirstToken tag, not Either"
    );
    let restamped = selected
        .table_tag
        .as_ref()
        .expect("compiled call carries TagForStart for retry restamping")
        .tag_for(
            WorkerGrammarStart::AfterReasoning,
            TagBackend::Xgrammar,
            TagVocabulary::Current,
        )
        .expect("restamp to AfterReasoning xgrammar");
    assert_eq!(restamped, Some(told(&direct_after).0));
}

#[test]
fn a_worker_of_the_older_vocabulary_gets_its_tags_without_the_newer_nodes() {
    fn newer_nodes(value: &Value) -> usize {
        match value {
            Value::Object(map) => {
                let own = usize::from(matches!(
                    map.get("type").and_then(Value::as_str),
                    Some("optional" | "plus" | "star")
                ));
                own + map.values().map(newer_nodes).sum::<usize>()
            }
            Value::Array(items) => items.iter().map(newer_nodes).sum(),
            _ => 0,
        }
    }
    let parsed = |constraint: Result<Option<ToolConstraint>, SymphonyError>| -> Value {
        let Ok(Some(ToolConstraint::StructuralTag(text))) = constraint else {
            panic!("a structural tag, not {constraint:?}");
        };
        serde_json::from_str(&text).expect("JSON")
    };
    let qwen = ModelNames::default();
    let kimi = names(Some("kimi_k2"), Some("kimi_k2"));
    let forced = request(json!({"tool_choice": "required"}));
    let one = request(json!({"tool_choice": "required", "parallel_tool_calls": false}));
    let auto = request(json!({"tool_choice": "auto"}));
    let turn = request(json!({"tools": weather(), "tool_choice": "required"}));
    let tags = |vocabulary: TagVocabulary| -> Vec<(String, Value)> {
        let mut tags = Vec::new();
        for (table, names) in [("qwen3", &qwen), ("kimi_k2", &kimi)] {
            for (ask, request) in [("required", &forced), ("one call", &one)] {
                for reasoning_open in [false, true] {
                    for (start_name, start) in [
                        ("unknown", symphony::GrammarStart::Unknown),
                        ("first token", symphony::GrammarStart::FirstToken),
                    ] {
                        let calls = super::constraint(
                            names,
                            Asks::Chat(request),
                            &tools(),
                            reasoning_open,
                            false,
                            start,
                            vocabulary,
                            &templates(),
                        )
                        .and_then(|prepared| prepared.for_start(start, vocabulary));
                        tags.push((
                            format!("{table}, {ask}, thought open {reasoning_open}, {start_name}"),
                            parsed(calls),
                        ));
                    }
                }
            }
            let allowed = auto_constraint(
                names,
                Asks::Chat(&auto),
                &tools(),
                false,
                false,
                false,
                false,
                symphony::GrammarStart::Unknown,
                TagBackend::Xgrammar,
                vocabulary,
                &templates(),
            );
            tags.push((format!("{table}, auto"), parsed(allowed)));
        }
        let whole = turn_of(
            &turn_table(),
            Asks::Chat(&turn),
            &turn.effective_tool_list(),
            "user<|head|>assistant",
            TagBackend::Xgrammar,
            vocabulary,
        );
        tags.push(("the whole turn".to_string(), parsed(whole)));
        tags
    };
    let current = tags(TagVocabulary::Current);
    let older = tags(TagVocabulary::Older);
    let mut spelled = 0;
    for ((name, built), (_, older)) in current.iter().zip(&older) {
        assert_eq!(newer_nodes(older), 0, "{name}: {older}");
        if newer_nodes(built) > 0 {
            assert_ne!(older, built, "{name}");
            spelled += 1;
        }
    }
    assert!(spelled > 0, "no tag carried a newer node");
}

#[test]
fn the_older_registrys_constraint_is_not_the_tables() {
    use ConstrainedDecoding::Requested;
    use WorkerGrammarStart::Unknown;
    for constraint in [
        ToolConstraint::JsonSchema("{}".to_string()),
        ToolConstraint::StructuralTag("{}".to_string()),
    ] {
        let decided = worker_constraint(
            WorkerDecoding::single(
                Requested,
                Unknown,
                TagVocabulary::Current,
                TagBackend::Xgrammar,
                false,
            ),
            Ok(Prepared::from(Some(constraint.clone()))),
            || panic!("requested: the whole turn is not asked"),
            || panic!("requested: the auto tag is not asked"),
        )
        .expect("decided");
        assert_eq!(
            decided.constraint.map(|decided| decided.to_tuple()),
            Some(constraint.to_tuple())
        );
        assert!(!decided.table && !decided.first_token && !decided.by_policy);
    }
}

#[test]
fn a_choice_forbids_exactly_the_calls_outside_its_callable_tools() {
    let tools = json!([
        {"type": "function", "function": {"name": "save_note", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "delete_file", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
    ]);
    let choices = [
        json!("auto"),
        json!("none"),
        json!("required"),
        json!({"type": "function", "function": {"name": "save_note"}}),
        json!({"type": "allowed_tools", "mode": "auto", "tools": [
            {"type": "function", "name": "save_note"}, {"type": "function", "name": "lookup"}]}),
        json!({"type": "allowed_tools", "mode": "required", "tools": [
            {"type": "function", "name": "delete_file"}]}),
    ];
    for choice in choices {
        let request = request(json!({"tools": tools.clone(), "tool_choice": choice.clone()}));
        let declared = request.tools.as_deref().expect("the declared tools");
        let forbids =
            Asks::Chat(&request).forbids_for(ProviderProfile::for_model(&request.model), false);
        let callable = callable(request.tool_choice.as_ref(), declared);
        for function in ["save_note", "delete_file", "lookup", "undeclared"] {
            let is = |tools: &[Tool]| tools.iter().any(|tool| tool.function.name == function);
            let forbidden = forbids != Forbids::Nothing && !is(&callable);
            assert_eq!(
                forbids.call_to(function, is(declared)),
                forbidden,
                "{choice}: {function}"
            );
        }
        assert_eq!(
            forbids.over(declared),
            forbids,
            "{choice}: over declared tools"
        );
        let over_none = match forbids {
            Forbids::Nothing => Forbids::Nothing,
            _ => Forbids::Every,
        };
        assert_eq!(forbids.over(&[]), over_none, "{choice}: over no tool");
    }
}

#[test]
fn a_messages_choice_forbids_as_its_chat_form() {
    let forbids = |choice: Value| {
        let request = message_request(json!({
            "tools": [{"name": "lookup", "input_schema": {"type": "object", "properties": {}}}],
            "tool_choice": choice
        }));
        Asks::for_messages(&request, false)
            .forbids_for(ProviderProfile::for_model(&request.model), false)
    };
    assert_eq!(
        forbids(json!({"type": "tool", "name": "lookup"})),
        Forbids::AllBut(["lookup".to_string()].into())
    );
    assert_eq!(forbids(json!({"type": "any"})), Forbids::Undeclared);
    assert_eq!(forbids(json!({"type": "none"})), Forbids::Every);
    assert_eq!(forbids(json!({"type": "auto"})), Forbids::Nothing);
}

type Told = (String, bool, bool, bool);
fn told(prepared: &Prepared) -> Told {
    match prepared {
        Prepared::Constraint {
            constraint,
            first_token,
            table: true,
        }
        | Prepared::CompiledCall {
            constraint: Some(constraint),
            first_token,
            ..
        } => (
            constraint.to_tuple().1,
            constraint.is_json_schema(),
            false,
            *first_token,
        ),
        Prepared::OpensWithFreeText {
            constraint,
            first_token,
        } => (
            constraint.to_tuple().1,
            constraint.is_json_schema(),
            true,
            *first_token,
        ),
        other => panic!("a tag of the table: {other:?}"),
    }
}

fn forced_asked(
    asks: Asks<'_>,
    names: &ModelNames<'_>,
    tools: &[Tool],
    templates: &Templates,
) -> PreparedConstraint {
    super::constraint(
        names,
        asks,
        tools,
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagVocabulary::Current,
        templates,
    )
}

fn forced_anew(
    names: &ModelNames<'_>,
    model: &str,
    tools: &[Tool],
    one_call: bool,
    templates: &Templates,
) -> PreparedConstraint {
    let Ok(Reading(format, compiled)) = reading(names, model, templates) else {
        panic!("a table reads {model}");
    };
    calls_tag(
        &format,
        compiled,
        model,
        tools,
        one_call,
        false,
        false,
        false,
        symphony::GrammarStart::Unknown,
        TagBackend::Xgrammar,
        TagVocabulary::Current,
        false,
    )
}

/// The constraint of a forced call kept with its tools' prepared set
/// (`utils::prepared_tools`) is, byte for byte, the one built anew, and a request that differs
/// in one part of the key reads its own, never an earlier request's: one call or several, the
/// open thought, the thought the model opens, the closed thought, the workers' grammar start and
/// vocabulary (both move when the model's worker set moves between two requests of one tool
/// set), and the table that reads the response (two models that declare the same tools and read
/// by two tables). A tool list no template prepared keeps nothing.
#[test]
fn a_kept_forced_calls_constraint_is_the_one_built_anew_for_every_part_of_its_key() {
    use crate::routers::grpc::utils::{forced_calls, prepare_tools, PREPARED_TOOLS_SERIAL};

    #[derive(Clone, Copy)]
    struct Parts {
        model: &'static str,
        table: Option<&'static str>,
        one_call: bool,
        reasoning_open: bool,
        model_opens_thought: bool,
        thought_closed: bool,
        start: symphony::GrammarStart,
        vocabulary: TagVocabulary,
    }
    let asked = |parts: Parts, tools: &[Tool]| -> Told {
        let request = request(json!({
            "model": parts.model,
            "tool_choice": "required",
            "parallel_tool_calls": !parts.one_call,
        }));
        let read = reading(&names(parts.table, parts.table), parts.model, &templates())
            .unwrap_or_else(|_| panic!("a table reads {}", parts.model));
        told(
            &constraint_for(
                &read,
                Asks::Chat(&request),
                tools,
                forced_calls(tools).as_deref(),
                parts.reasoning_open,
                parts.model_opens_thought,
                parts.thought_closed,
                false,
                parts.start,
                TagBackend::Xgrammar,
                parts.vocabulary,
            )
            .expect("a tag"),
        )
    };
    let anew = |parts: Parts, tools: &[Tool]| -> (Told, ForcedCallKey) {
        let Ok(Reading(format, compiled)) =
            reading(&names(parts.table, parts.table), parts.model, &templates())
        else {
            panic!("a table reads {}", parts.model);
        };
        let built = calls_tag(
            &format,
            compiled,
            parts.model,
            tools,
            parts.one_call,
            parts.reasoning_open,
            parts.model_opens_thought,
            parts.thought_closed,
            parts.start,
            TagBackend::Xgrammar,
            parts.vocabulary,
            false,
        )
        .expect("a tag");
        let key = ForcedCallKey {
            table: Arc::downgrade(&format),
            compiled,
            one_call: parts.one_call,
            reasoning_open: parts.reasoning_open,
            model_opens_thought: parts.model_opens_thought,
            thought_closed: parts.thought_closed,
            start: parts.start,
            backend: TagBackend::Xgrammar,
            vocabulary: parts.vocabulary,
            continues: false,
            answer_opened: false,
        };
        (told(&built), key)
    };

    let _serial = PREPARED_TOOLS_SERIAL
        .lock()
        .expect("the table's tests run one at a time");
    let tools: Vec<Tool> = serde_json::from_value(json!([
        {"type": "function", "function": {
            "name": "kept_constraint_weather",
            "description": "The weather of a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }},
        {"type": "function", "function": {
            "name": "kept_constraint_time",
            "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}},
        }},
    ]))
    .expect("tools");
    let base = Parts {
        model: "Qwen/Qwen3-8B",
        table: None,
        one_call: false,
        reasoning_open: false,
        model_opens_thought: false,
        thought_closed: false,
        start: symphony::GrammarStart::Unknown,
        vocabulary: TagVocabulary::Current,
    };

    assert!(forced_calls(&tools).is_none());
    assert_eq!(asked(base, &tools), anew(base, &tools).0);
    assert!(
        forced_calls(&tools).is_none(),
        "a constraint alone keeps no set"
    );

    prepare_tools(&tools).expect("prepared");
    let calls = forced_calls(&tools).expect("the template's preparation kept the set");
    let cases = [
        ("the first request", base),
        (
            "one call",
            Parts {
                one_call: true,
                ..base
            },
        ),
        (
            "the open thought",
            Parts {
                reasoning_open: true,
                ..base
            },
        ),
        (
            "the closed thought",
            Parts {
                thought_closed: true,
                ..base
            },
        ),
        (
            "the start",
            Parts {
                start: symphony::GrammarStart::FirstToken,
                ..base
            },
        ),
        (
            "the open thought from the first token",
            Parts {
                reasoning_open: true,
                start: symphony::GrammarStart::FirstToken,
                ..base
            },
        ),
        (
            "the thought the model opens",
            Parts {
                reasoning_open: true,
                model_opens_thought: true,
                start: symphony::GrammarStart::FirstToken,
                ..base
            },
        ),
        (
            "the vocabulary",
            Parts {
                vocabulary: TagVocabulary::Older,
                ..base
            },
        ),
        (
            "the table",
            Parts {
                model: "moonshotai/Kimi-K2-Thinking",
                table: Some("kimi_k2"),
                ..base
            },
        ),
    ];
    let mut texts = std::collections::HashSet::new();
    for (part, parts) in cases {
        let (fresh, key) = anew(parts, &tools);
        assert!(
            calls.get(&key).is_none(),
            "{part}: a request reads nothing an earlier request kept under other parts"
        );
        assert_eq!(
            asked(parts, &tools),
            fresh,
            "{part}: the request that builds"
        );
        let kept = calls
            .get(&key)
            .unwrap_or_else(|| panic!("{part}: kept under its own key"));
        assert_eq!(&*kept.text, fresh.0, "{part}: the kept text, byte for byte");
        assert_eq!(
            asked(parts, &tools),
            fresh,
            "{part}: the request that reads"
        );
        texts.insert(fresh.0);
    }
    assert!(texts.len() > 1, "the parts move the text: {}", texts.len());
    // The first request's constraint went when the fifth was kept: built again, the same bytes.
    assert_eq!(asked(base, &tools), anew(base, &tools).0);

    let planted = Parts {
        one_call: true,
        reasoning_open: true,
        ..base
    };
    let (_, key) = anew(planted, &tools);
    calls.keep(
        key,
        KeptCall {
            text: Arc::from("planted"),
            opens_with_free_text: false,
        },
    );
    assert_eq!(
        asked(planted, &tools).0,
        "planted",
        "the request reads the kept text"
    );
}

#[test]
fn a_kept_forced_call_from_inside_the_answer_is_kept_apart_from_the_turns() {
    use crate::routers::grpc::utils::{forced_calls, prepare_tools, PREPARED_TOOLS_SERIAL};

    const MODEL: &str = "acme/thinker-1";
    let _serial = PREPARED_TOOLS_SERIAL
        .lock()
        .expect("the table's tests run one at a time");
    let tools: Vec<Tool> = serde_json::from_value(json!([
        {"type": "function", "function": {
            "name": "kept_opened_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }},
    ]))
    .expect("tools");
    prepare_tools(&tools).expect("prepared");
    let chat = request(json!({"model": MODEL, "tool_choice": "required"}));
    let read = reading(
        &names(Some("kimi_k3"), Some("kimi_k3")),
        MODEL,
        &templates(),
    )
    .expect("a table reads");
    let asked = |answer_opened: bool, through_the_set: bool| -> Told {
        let calls = forced_calls(&tools).expect("the template's preparation kept the set");
        told(
            &constraint_for(
                &read,
                Asks::Chat(&chat),
                &tools,
                through_the_set.then_some(&*calls),
                false,
                false,
                false,
                answer_opened,
                symphony::GrammarStart::Unknown,
                TagBackend::Xgrammar,
                TagVocabulary::Current,
            )
            .expect("a tag"),
        )
    };
    let (inside, turn) = (asked(true, false), asked(false, false));
    assert_ne!(inside, turn);
    for _ in 0..2 {
        assert_eq!(asked(true, true), inside);
        assert_eq!(asked(false, true), turn);
    }
    let calls = forced_calls(&tools).expect("the template's preparation kept the set");
    assert_eq!(calls.kept().len(), 2);
}

#[test]
fn a_kept_tag_reads_back_as_it_was_built_and_only_a_tables_tag_is_kept() {
    let tag = || ToolConstraint::StructuralTag(r#"{"type":"structural_tag"}"#.to_string());
    let schema = || ToolConstraint::JsonSchema("{}".to_string());
    for start in [
        symphony::GrammarStart::Unknown,
        symphony::GrammarStart::Either,
        symphony::GrammarStart::AfterReasoning,
        symphony::GrammarStart::FirstToken,
    ] {
        let first_token = start == symphony::GrammarStart::FirstToken;
        for built in [
            Prepared::Constraint {
                constraint: tag(),
                first_token,
                table: true,
            },
            Prepared::OpensWithFreeText {
                constraint: tag(),
                first_token,
            },
        ] {
            let kept = built
                .to_keep()
                .unwrap_or_else(|| panic!("{start:?}: {built:?} is kept"));
            assert_eq!(
                told(&Prepared::of_kept(kept, start)),
                told(&built),
                "{start:?}: read back as built"
            );
        }
        for built in [
            Prepared::Constraint {
                constraint: schema(),
                first_token,
                table: true,
            },
            Prepared::OpensWithFreeText {
                constraint: schema(),
                first_token,
            },
            Prepared::Constraint {
                constraint: tag(),
                first_token,
                table: false,
            },
            Prepared::None,
        ] {
            assert!(
                built.to_keep().is_none(),
                "{start:?}: {built:?} is not kept"
            );
        }
    }
}

#[tokio::test]
async fn a_forced_call_reads_a_kept_constraint_only_where_a_template_prepared_its_callable_list() {
    use crate::routers::grpc::utils::{
        forced_calls, prepare_tools, request_as_rendered, PREPARED_TOOLS_SERIAL,
    };

    const MODEL: &str = "Qwen/Qwen3-8B";
    let compiled =
        template::fixtures::templates_with(MODEL, template::fixtures::qwen3_5_tokenizer()).await;
    let _serial = PREPARED_TOOLS_SERIAL
        .lock()
        .expect("the table's tests run one at a time");
    let registry = names(None, None);
    let plain = templates();
    let tool = |name: &str| -> Tool {
        serde_json::from_value(json!({"type": "function", "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
        }}))
        .expect("a tool")
    };
    let twice = |asks: Asks<'_>, callable: &[Tool], one_call: bool, case: &str| -> [usize; 2] {
        let fresh =
            told(&forced_anew(&registry, MODEL, callable, one_call, &plain).expect("a tag"));
        [0, 1].map(|_| {
            let read = forced_asked(asks, &registry, callable, &plain).expect("a tag");
            assert_eq!(told(&read), fresh, "{case}");
            forced_calls(callable).map_or(0, |calls| calls.kept().len())
        })
    };
    let unhanded = |asks: Asks<'_>,
                    rendered: &[Tool],
                    callable: &[Tool],
                    one_call: bool,
                    case: &str|
     -> [usize; 2] {
        let fresh =
            told(&forced_anew(&registry, MODEL, callable, one_call, &plain).expect("a tag"));
        let Ok(table) = reading(&registry, MODEL, &plain) else {
            panic!("a table reads {MODEL}");
        };
        [0, 1].map(|_| {
            let read = constraint_for(
                &table,
                asks,
                callable,
                None,
                false,
                false,
                false,
                false,
                symphony::GrammarStart::Unknown,
                TagBackend::Xgrammar,
                TagVocabulary::Current,
            )
            .expect("a tag");
            assert_eq!(told(&read), fresh, "{case}");
            let calls = forced_calls(rendered).expect("the template's preparation kept the set");
            calls.kept().len()
        })
    };

    let messages = |choice: Value| -> CreateMessageRequest {
        serde_json::from_value(json!({
            "model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": choice,
        }))
        .expect("a Messages request")
    };
    let listed = [
        tool("kept_forms_messages_search"),
        tool("kept_forms_messages_fetch"),
    ];
    prepare_tools(&listed).expect("prepared");
    let any = messages(json!({"type": "any"}));
    assert_eq!(
        twice(Asks::for_messages(&any, false), &listed, false, "any"),
        [1, 1]
    );
    let one = messages(json!({"type": "any", "disable_parallel_tool_use": true}));
    assert_eq!(
        twice(
            Asks::for_messages(&one, false),
            &listed,
            true,
            "any, one call"
        ),
        [2, 2]
    );
    let named = [tool("kept_forms_messages_named")];
    prepare_tools(&named).expect("prepared");
    let by_name = messages(json!({"type": "tool", "name": "kept_forms_messages_named"}));
    assert_eq!(
        twice(
            Asks::for_messages(&by_name, false),
            &named,
            true,
            "a named tool"
        ),
        [1, 1]
    );

    let declared = [tool("kept_forms_named_a"), tool("kept_forms_named_b")];
    let function = request(json!({"tools": declared, "tool_choice":
        {"type": "function", "function": {"name": "kept_forms_named_a"}}}));
    let rendered = request_as_rendered(&function);
    prepare_tools(rendered.tools.as_deref().expect("rendered tools")).expect("prepared");
    let callable = function.callable_tools();
    assert_eq!(callable.len(), 1);
    assert_eq!(
        unhanded(
            Asks::Chat(&function),
            &declared,
            &callable,
            true,
            "a named function"
        ),
        [0, 0]
    );
    assert!(
        forced_calls(&callable).is_none(),
        "a constraint alone keeps no set"
    );
    assert!(
        forced_calls(&declared).is_some_and(|calls| calls.kept().is_empty()),
        "nothing is kept with the rendered set"
    );

    let offered = [tool("kept_forms_allowed_a"), tool("kept_forms_allowed_b")];
    let allowed = request(
        json!({"tools": offered, "tool_choice": {"type": "allowed_tools",
        "mode": "required", "tools": [{"type": "function", "name": "kept_forms_allowed_a"}]}}),
    );
    let rendered = request_as_rendered(&allowed);
    let narrowed = rendered.tools.as_deref().expect("rendered tools");
    prepare_tools(narrowed).expect("prepared");
    let callable = allowed.callable_tools();
    assert_eq!(callable.len(), 1);
    assert!(
        !std::ptr::eq(narrowed, &callable[..]),
        "the list rendered and the list callable are two lists"
    );
    assert_eq!(
        unhanded(
            Asks::Chat(&allowed),
            narrowed,
            &callable,
            false,
            "allowed tools"
        ),
        [0, 0]
    );
    assert!(
        forced_calls(&offered).is_none(),
        "the list as declared was never rendered"
    );

    let prepared = [tool("kept_forms_declared")];
    prepare_tools(&prepared).expect("prepared");
    let lengthened = [tool("kept_forms_declared"), tool("kept_forms_on_a_message")];
    let required = request(json!({"tools": prepared, "tool_choice": "required"}));
    assert_eq!(
        twice(
            Asks::Chat(&required),
            &lengthened,
            false,
            "a message's tool"
        ),
        [0, 0]
    );
    assert!(forced_calls(&prepared).is_some_and(|calls| calls.kept().is_empty()));

    let oversize = [
        serde_json::from_value::<Tool>(json!({"type": "function", "function": {
        "name": "kept_forms_oversize", "description": "x".repeat(70 * 1024),
        "parameters": {"type": "object", "properties": {}}}}))
        .expect("a tool"),
    ];
    prepare_tools(&oversize).expect("prepared");
    let large = request(json!({"tools": oversize, "tool_choice": "required"}));
    assert_eq!(
        twice(Asks::Chat(&large), &oversize, false, "a set over the bound"),
        [0, 0]
    );

    let hf = names(Some("hf"), Some("hf"));
    let turn = [tool("kept_forms_refused")];
    prepare_tools(&turn).expect("prepared");
    let kept = forced_calls(&turn).expect("the template's preparation kept the set");
    let continued = request(json!({
        "tools": turn, "tool_choice": "required",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "I"}],
        "continue_final_message": true, "add_generation_prompt": false,
    }));
    let refused = |case: &str| {
        let why = forced_asked(Asks::Chat(&continued), &hf, &turn, &compiled).expect_err("refused");
        assert!(
            matches!(
                &why,
                SymphonyError::Constraint(text)
                    if text.contains("cannot continue the assistant's message")
            ),
            "{case}: {why}"
        );
    };
    refused("before a constraint is kept");
    assert!(kept.kept().is_empty(), "a refusal is not kept");
    let starts = request(json!({"tools": turn, "tool_choice": "required"}));
    let fresh = told(&forced_anew(&hf, MODEL, &turn, false, &compiled).expect("a tag"));
    for _ in 0..2 {
        let read = forced_asked(Asks::Chat(&starts), &hf, &turn, &compiled).expect("a tag");
        assert_eq!(told(&read), fresh, "the request that starts its turn");
    }
    assert_eq!(kept.kept().len(), 1);
    refused("beside the constraint of the request that starts its turn");
    assert_eq!(kept.kept().len(), 1);
}
