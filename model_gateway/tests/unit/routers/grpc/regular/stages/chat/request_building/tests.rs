use openai_protocol::chat::ChatCompletionRequest;
use serde_json::json;

use super::*;
use crate::routers::grpc::{
    context::{ClientSelection, ExecutionPlanKind},
    multimodal::{single_image_intermediate, MultimodalIntermediate},
    proto_wrapper::ProtoRequest,
    regular::stages::testing::{
        assert_fixed_request_plan, components, mock_backend_client, mock_sglang_client,
        FORCED_CALL_TAG,
    },
    ProcessedMessages,
};

const MODEL: &str = "test-model";

#[tokio::test]
async fn a_fixed_chat_request_builds_the_pinned_plan_and_stamp() {
    let (client, engine) = mock_backend_client(MODEL).await;
    let chat: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL, "temperature": 0.5, "max_tokens": 7,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .expect("a chat request"),
    );
    let mut ctx =
        RequestContext::for_chat(Arc::clone(&chat), None, MODEL.to_string(), components());
    ctx.state.clients = Some(ClientSelection::Single { client });
    let (plan, stamp) = build_chat_backed_plan(
        &mut ctx,
        &chat,
        ProviderProfile::for_model(MODEL),
        "<prompt>".to_string(),
        true,
        false,
        vec![1, 2, 3],
        Some(("structural_tag".to_string(), FORCED_CALL_TAG.to_string())),
        FormatSetAside::default(),
        None,
        false,
        Vec::new(),
        "chatcmpl-",
        PlanSettings {
            inject_pd_metadata: false,
            plan_kind: ExecutionPlanKind::Single,
        },
    )
    .await
    .map_err(|refusal| refusal.status())
    .expect("built");
    engine.abort();
    assert_fixed_request_plan(&plan, &stamp, "chatcmpl-");
}

#[tokio::test]
async fn the_spec_carries_the_image_tokens_the_intermediate_holds() {
    for image_tokens in [Some(326_u32), None] {
        let (client, engine) = mock_backend_client(MODEL).await;
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL, "max_tokens": 7,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .expect("a chat request"),
        );
        let mut ctx =
            RequestContext::for_chat(Arc::clone(&chat), None, MODEL.to_string(), components());
        ctx.state.clients = Some(ClientSelection::Single { client });
        ctx.state.preparation = Some(PreparationOutput::Chat {
            token_ids: vec![1, 2, 3],
            processed_messages: ProcessedMessages {
                text: "<prompt>".to_string(),
                unbilled_prompt_tokens: 0,
                continued_final_message: false,
                generation_prompt: true,
            },
            tool_constraints: Ok(symphony::Prepared::None),
        });
        ctx.state.multimodal_intermediate = image_tokens.map(|count| {
            MultimodalIntermediate::try_new(vec![single_image_intermediate()])
                .expect("one image batch")
                .with_image_prompt_tokens(Some(count))
        });
        let stage = ChatRequestBuildingStage::new(PlanSettings {
            inject_pd_metadata: false,
            plan_kind: ExecutionPlanKind::Single,
        });
        let built = stage
            .build_plan(&mut ctx)
            .await
            .map_err(|refusal| refusal.status())
            .expect("built");
        engine.abort();
        let ResponseSpec::Chat(spec) = built.spec else {
            panic!("a chat spec");
        };
        assert_eq!(spec.image_tokens, image_tokens);
        assert!(
            ctx.state.multimodal_intermediate.is_none(),
            "the plan's assembly took the intermediate after the read"
        );
    }
}

#[tokio::test]
async fn the_spec_scans_for_calls_by_the_word_of_the_kept_table() {
    let reads = Arc::new(::symphony::formats::gpt_oss());
    let plain = ::symphony::formats::Table::named("qwen3")
        .expect("a table of the registry")
        .shared();
    for (table, scans) in [(reads, true), (plain, false)] {
        let (client, engine) = mock_backend_client(MODEL).await;
        let chat: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL, "max_tokens": 7,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .expect("a chat request"),
        );
        let mut ctx =
            RequestContext::for_chat(Arc::clone(&chat), None, MODEL.to_string(), components());
        ctx.state.clients = Some(ClientSelection::Single { client });
        ctx.state.reading = Some(symphony::Reading(table, false));
        ctx.state.preparation = Some(PreparationOutput::Chat {
            token_ids: vec![1, 2, 3],
            processed_messages: ProcessedMessages {
                text: "<prompt>".to_string(),
                unbilled_prompt_tokens: 0,
                continued_final_message: false,
                generation_prompt: true,
            },
            tool_constraints: Ok(symphony::Prepared::None),
        });
        let stage = ChatRequestBuildingStage::new(PlanSettings {
            inject_pd_metadata: false,
            plan_kind: ExecutionPlanKind::Single,
        });
        let built = stage
            .build_plan(&mut ctx)
            .await
            .map_err(|refusal| refusal.status())
            .expect("built");
        engine.abort();
        let ResponseSpec::Chat(spec) = built.spec else {
            panic!("a chat spec");
        };
        assert_eq!(spec.tools.is_some(), scans);
    }
}

#[tokio::test]
async fn a_response_format_set_aside_is_not_read_on_the_way_to_the_engine() {
    let chat: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL, "temperature": 0.5, "max_tokens": 7,
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "object"}}
            }
        }))
        .expect("a chat request"),
    );
    let (client, engine) = mock_backend_client(MODEL).await;
    let mut read = Vec::new();
    for set_aside in [
        FormatSetAside::default(),
        FormatSetAside {
            response_format: true,
            grammar: false,
        },
    ] {
        let mut ctx =
            RequestContext::for_chat(Arc::clone(&chat), None, MODEL.to_string(), components());
        ctx.state.clients = Some(ClientSelection::Single {
            client: client.clone(),
        });
        let (plan, _) = build_chat_backed_plan(
            &mut ctx,
            &chat,
            ProviderProfile::for_model(MODEL),
            "<prompt>".to_string(),
            true,
            false,
            vec![1, 2, 3],
            None,
            set_aside,
            None,
            false,
            Vec::new(),
            "chatcmpl-",
            PlanSettings {
                inject_pd_metadata: false,
                plan_kind: ExecutionPlanKind::Single,
            },
        )
        .await
        .map_err(|refusal| refusal.status())
        .expect("built");
        let ExecutionPlan::Single(ProtoRequest::Generate(request)) = plan else {
            panic!("a single generate plan")
        };
        read.push((
            request.json_schema().map(str::to_owned),
            request.structural_tag().map(str::to_owned),
        ));
    }
    engine.abort();
    assert_eq!(
        read[0],
        (Some(r#"{"type":"object"}"#.to_string()), None),
        "nothing set aside: the body's schema is the constraint"
    );
    assert_eq!(read[1], (None, None), "set aside: the field is not read");
}

#[test]
fn the_set_aside_follows_what_the_constraint_answers() {
    let tag = ("structural_tag".to_string(), FORCED_CALL_TAG.to_string());
    let schema = ("json_schema".to_string(), "{}".to_string());
    let aside = |response_format, grammar| FormatSetAside {
        response_format,
        grammar,
    };
    assert_eq!(
        set_aside_for(true, true, Some(&tag), false, false),
        aside(true, false)
    );
    assert_eq!(
        set_aside_for(true, true, Some(&tag), false, true),
        aside(true, true)
    );
    assert_eq!(
        set_aside_for(false, false, None, false, true),
        aside(true, true)
    );
    assert_eq!(
        set_aside_for(false, false, Some(&tag), false, false),
        aside(false, false)
    );
    assert_eq!(
        set_aside_for(true, true, Some(&schema), false, false),
        aside(false, false)
    );
    // Forced-call JSON-schema fallback sets aside JSON response_format, never a client tag.
    assert_eq!(
        set_aside_for(true, true, Some(&schema), true, false),
        aside(true, false)
    );
    assert_eq!(
        set_aside_for(true, false, Some(&schema), true, false),
        aside(false, false)
    );
    assert_eq!(
        set_aside_for(true, true, None, true, false),
        aside(false, false)
    );
    assert_eq!(
        set_aside_for(true, true, None, false, false),
        aside(false, false)
    );
}

#[tokio::test]
async fn build_plan_on_sglang_keeps_required_call_schema_over_json_format_and_preserves_client_tag()
{
    let stage = ChatRequestBuildingStage::new(PlanSettings {
        inject_pd_metadata: false,
        plan_kind: ExecutionPlanKind::Single,
    });
    let tools_json = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        },
    }]);

    // 1. tool_choice: "required" + JSON response_format on SGLang -> call-array schema wins.
    let (client, engine) = mock_sglang_client(MODEL).await;
    let chat: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required",
            "tools": tools_json,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": {"type": "object"}},
            },
        }))
        .expect("required chat request"),
    );
    let call_schema = reading::forced_call_schema(
        &chat.effective_tool_list(),
        chat.tool_choice.as_ref().expect("required choice"),
    )
    .expect("schema")
    .expect("forced schema");
    let mut ctx =
        RequestContext::for_chat(Arc::clone(&chat), None, MODEL.to_string(), components());
    ctx.state.clients = Some(ClientSelection::Single { client });
    ctx.state.preparation = Some(PreparationOutput::Chat {
        token_ids: vec![1, 2, 3],
        processed_messages: ProcessedMessages {
            text: "<prompt>".to_string(),
            unbilled_prompt_tokens: 0,
            continued_final_message: false,
            generation_prompt: true,
        },
        tool_constraints: Ok(symphony::Prepared::from(Some(call_schema))),
    });
    let built = stage
        .build_plan(&mut ctx)
        .await
        .map_err(|refusal| refusal.status())
        .expect("required plan built");
    engine.abort();
    let ExecutionPlan::Single(ProtoRequest::Generate(request)) = built.plan else {
        panic!("a single generate plan")
    };
    let emitted = request
        .json_schema()
        .expect("SGLang emitted forced call schema");
    assert!(
        emitted.contains("\"lookup\"") && emitted.contains("\"array\""),
        "required call-list schema must win over JSON response_format on SGLang: {emitted}"
    );

    // 2. Named tool + explicit structural_tag response_format on SGLang -> client tag preserved.
    let (client, engine) = mock_sglang_client(MODEL).await;
    let chat_tag: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "tools": tools_json,
            "response_format": {
                "type": "structural_tag",
                "structures": [{"begin": "<x>", "schema": {"type": "object"}, "end": "</x>"}],
                "triggers": ["<x>"],
            },
        }))
        .expect("structural_tag chat request"),
    );
    let named_schema = reading::forced_call_schema(
        &chat_tag.effective_tool_list(),
        chat_tag.tool_choice.as_ref().expect("named choice"),
    )
    .expect("schema")
    .expect("named schema");
    let mut ctx_tag =
        RequestContext::for_chat(Arc::clone(&chat_tag), None, MODEL.to_string(), components());
    ctx_tag.state.clients = Some(ClientSelection::Single { client });
    ctx_tag.state.preparation = Some(PreparationOutput::Chat {
        token_ids: vec![1, 2, 3],
        processed_messages: ProcessedMessages {
            text: "<prompt>".to_string(),
            unbilled_prompt_tokens: 0,
            continued_final_message: false,
            generation_prompt: true,
        },
        tool_constraints: Ok(symphony::Prepared::from(Some(named_schema))),
    });
    let built_tag = stage
        .build_plan(&mut ctx_tag)
        .await
        .map_err(|refusal| refusal.status())
        .expect("structural_tag plan built");
    engine.abort();
    let ExecutionPlan::Single(ProtoRequest::Generate(req_tag)) = built_tag.plan else {
        panic!("a single generate plan")
    };
    assert!(
        req_tag
            .structural_tag()
            .is_some_and(|tag| tag.contains("<x>")),
        "client's explicit structural_tag response_format must be preserved: {:?}",
        req_tag.structural_tag()
    );
    assert!(
        req_tag.json_schema().is_none(),
        "SGLang must not emit forced json_schema alongside client structural_tag"
    );
    let ResponseSpec::Chat(spec_tag) = built_tag.spec else {
        panic!("a chat spec");
    };
    assert_eq!(
        spec_tag.symphony.forcing, None,
        "reader must not force tool arguments when SGLang preserves client structural_tag"
    );
    let mut events = ::symphony::Events::new();
    let mut flushed = symphony::Delta::default();
    let mut reader = symphony::Reader::new(
        &spec_tag.symphony,
        chat_tag.tools.clone().unwrap_or_default(),
        &mut events,
    )
    .expect("reader");
    reader
        .tail(
            "<x>{\"q\":\"a\"}</x>".to_string(),
            &mut flushed,
            &mut events,
        )
        .expect("tail");
    reader
        .end(
            ::symphony::EngineFinish::Stop,
            symphony::telemetry::Who {
                request_id: "req-1",
                model: MODEL,
                choice: 0,
            },
            &mut events,
        )
        .expect("end");
    use ::symphony::adapt::chat;
    let choice = chat::message(0, &events);
    assert!(
        choice.message.tool_calls.is_none(),
        "client structural_tag output must not be read as broken lookup tool arguments: {:?}",
        choice.message.tool_calls
    );
    assert_eq!(
        choice.message.content.as_deref(),
        Some("<x>{\"q\":\"a\"}</x>")
    );

    // 3. Same request on vLLM: vLLM overrides response_format with tool json_schema, so the reader
    // keeps ForcedCall::Arguments for `lookup`.
    let (vllm_client, vllm_engine) = mock_backend_client(MODEL).await;
    let named_schema_vllm = reading::forced_call_schema(
        &chat_tag.effective_tool_list(),
        chat_tag.tool_choice.as_ref().expect("named choice"),
    )
    .expect("schema")
    .expect("named schema");
    let mut ctx_vllm =
        RequestContext::for_chat(Arc::clone(&chat_tag), None, MODEL.to_string(), components());
    ctx_vllm.state.clients = Some(ClientSelection::Single {
        client: vllm_client,
    });
    ctx_vllm.state.preparation = Some(PreparationOutput::Chat {
        token_ids: vec![1, 2, 3],
        processed_messages: ProcessedMessages {
            text: "<prompt>".to_string(),
            unbilled_prompt_tokens: 0,
            continued_final_message: false,
            generation_prompt: true,
        },
        tool_constraints: Ok(symphony::Prepared::from(Some(named_schema_vllm))),
    });
    let built_vllm = stage
        .build_plan(&mut ctx_vllm)
        .await
        .map_err(|refusal| refusal.status())
        .expect("vllm plan built");
    vllm_engine.abort();
    let ExecutionPlan::Single(ProtoRequest::Generate(req_vllm)) = built_vllm.plan else {
        panic!("a single generate plan")
    };
    assert!(
        req_vllm.json_schema().is_some(),
        "vLLM overrides response_format with forced tool json_schema"
    );
    let ResponseSpec::Chat(spec_vllm) = built_vllm.spec else {
        panic!("a chat spec");
    };
    assert_eq!(spec_vllm.symphony.forcing.as_deref(), Some("lookup"));
}
