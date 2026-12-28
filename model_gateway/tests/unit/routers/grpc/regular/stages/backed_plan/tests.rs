use serde_json::json;

use super::*;
use crate::routers::grpc::context::ClientSelection;

#[test]
fn minimax_thinking_mode_matches_template_precedence() {
    for (mut body, expected) in [
        (json!({}), None),
        (json!({"thinking": {"type": "adaptive"}}), None),
        (
            json!({"thinking": {"type": "enabled"}}),
            Some(json!("enabled")),
        ),
        (
            json!({"thinking": {"type": "disabled"}}),
            Some(json!("disabled")),
        ),
        (
            json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking_mode": "adaptive"}}),
            Some(json!("adaptive")),
        ),
        (
            json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking_mode": "enabled"}}),
            Some(json!("enabled")),
        ),
        (
            json!({"chat_template_kwargs": {"thinking_mode": null}}),
            Some(json!(null)),
        ),
        // Under MiniMax `none` is thinking off; `minimal` is its lowest level, thinking on, so the
        // template's default mode stands.
        (json!({"reasoning_effort": "none"}), Some(json!("disabled"))),
        (json!({"reasoning_effort": "minimal"}), None),
        (json!({"reasoning_effort": "high"}), None),
    ] {
        body["model"] = json!("minimax-m3");
        body["messages"] = json!([]);
        let request = RequestType::Chat(Arc::new(serde_json::from_value(body).unwrap()));
        let actual = thinking_mode_kwargs(
            &request,
            ProviderProfile::Minimax,
            Some(ThinkingKeyName::ThinkingMode),
        )
        .map(|s| serde_json::from_str::<serde_json::Value>(&s).unwrap());
        assert_eq!(actual, expected.map(|mode| json!({"thinking_mode": mode})));
        for key in [
            None,
            Some(ThinkingKeyName::EnableThinking),
            Some(ThinkingKeyName::Thinking),
            Some(ThinkingKeyName::ReasoningEffort),
        ] {
            assert_eq!(
                thinking_mode_kwargs(&request, ProviderProfile::Minimax, key),
                None
            );
        }
    }
}

/// The build copies the constraint as the request carries it only for the
/// stamp that keeps the copy: a structural tag with no table's tag beside
/// it. With a table's tag, which the stamp keeps in its place, or a JSON
/// schema, which no stamp keeps, the build allocates less than the
/// constraint's text. Each request carries its constraint, and each stamp
/// is the one its form takes.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn the_build_copies_the_constraint_only_for_the_stamp_that_keeps_it() {
    use openai_protocol::{chat::ChatCompletionRequest, worker::GrammarStart};

    use crate::routers::grpc::{
        context::ExecutionPlanKind,
        proto_wrapper::ProtoRequest,
        regular::stages::testing::{components, mock_backend_client},
        testing::bytes_allocated_during,
        utils::TagVocabulary,
    };

    #[derive(Debug)]
    struct TableTag;

    impl TagForStart for TableTag {
        fn tag_for(
            &self,
            _start: GrammarStart,
            _vocabulary: TagVocabulary,
        ) -> Result<Option<String>, String> {
            Ok(None)
        }

        fn schema(&self) -> Option<&serde_json::Value> {
            None
        }
    }

    const MODEL: &str = "test-model";
    let mib = 1_usize << 20;
    let (client, engine) = mock_backend_client(MODEL).await;
    let chat: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL, "max_tokens": 7,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .expect("a chat request"),
    );
    // With no worker selected the shaping leaves the text as it is, so the
    // engine's request takes it whole.
    let text = "x".repeat(mib);
    let build_with = |kind: &str, table_tag: Option<Arc<dyn TagForStart>>| {
        let mut ctx =
            RequestContext::for_chat(Arc::clone(&chat), None, MODEL.to_string(), components());
        ctx.state.clients = Some(ClientSelection::Single {
            client: client.clone(),
        });
        let inputs = Inputs {
            function: "the_build_copies_the_constraint_only_for_the_stamp_that_keeps_it",
            id_prefix: "chatcmpl-",
            model: MODEL,
            processed_text: String::new(),
            return_prompt_text: false,
            token_ids: vec![1, 2, 3],
            tool_constraints: Some((kind.to_string(), text.clone())),
            format_set_aside: FormatSetAside::default(),
            table_tag,
            first_token_tag: false,
            require_reasoning: false,
            multimodal_data: None,
            sampling_mask: None,
            settings: PlanSettings {
                inject_pd_metadata: false,
                plan_kind: ExecutionPlanKind::Single,
            },
        };
        let mut built = None;
        let bytes = bytes_allocated_during(|| {
            built = Some(build(
                &mut ctx,
                inputs,
                |client, request_id, processed_text, token_ids, options| {
                    client.build_chat_request(request_id, &chat, processed_text, token_ids, options)
                },
            ));
        });
        let (plan, stamp) = built
            .expect("the build ran")
            .map_err(|refusal| refusal.status())
            .expect("built");
        let ExecutionPlan::Single(ProtoRequest::Generate(request)) = plan else {
            panic!("a single generate plan")
        };
        (request, stamp.tool_constraint, bytes)
    };

    let (request, stamp, bytes) = build_with("structural_tag", None);
    assert_eq!(request.structural_tag(), Some(text.as_str()));
    let Some(helpers::ToolConstraintStamp::Fixed { tag, .. }) = stamp else {
        panic!("a fixed structural tag on the stamp")
    };
    assert_eq!(tag, text);
    assert!(
        bytes >= mib as u64,
        "the copy takes its text: {bytes} bytes"
    );

    let (request, stamp, bytes) = build_with("structural_tag", Some(Arc::new(TableTag)));
    assert_eq!(request.structural_tag(), Some(text.as_str()));
    assert!(matches!(
        stamp,
        Some(helpers::ToolConstraintStamp::Table { .. })
    ));
    assert!(bytes < mib as u64, "no copy of the text: {bytes} bytes");

    let (request, stamp, bytes) = build_with("json_schema", None);
    assert_eq!(request.json_schema(), Some(text.as_str()));
    assert!(stamp.is_none());
    assert!(bytes < mib as u64, "no copy of the text: {bytes} bytes");
    engine.abort();
}

#[tokio::test]
async fn pd_plan_settings_build_single_plan_for_single_local_overflow_selection() {
    use openai_protocol::chat::ChatCompletionRequest;
    use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};

    use crate::routers::grpc::{
        backend_client::BasicWorkerBuilder,
        context::{ExecutionPlanKind, WorkerSelection},
        proto_wrapper::ProtoRequest,
        regular::stages::testing::{components, mock_backend_client},
    };

    const MODEL: &str = "test-model";
    let (client, engine) = mock_backend_client(MODEL).await;
    let chat: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL, "max_tokens": 7,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .expect("a chat request"),
    );
    let decode_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode-0:30001")
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    let mut ctx =
        RequestContext::for_chat(Arc::clone(&chat), None, MODEL.to_string(), components());
    ctx.state.workers = Some(WorkerSelection::Single {
        worker: decode_worker.into(),
    });
    ctx.state.clients = Some(ClientSelection::Single { client });

    let (plan, stamp) = build(
        &mut ctx,
        Inputs {
            function: "pd_plan_settings_build_single_plan_for_single_local_overflow_selection",
            id_prefix: "chatcmpl-",
            model: MODEL,
            processed_text: String::new(),
            return_prompt_text: false,
            token_ids: vec![1, 2, 3],
            tool_constraints: None,
            format_set_aside: FormatSetAside::default(),
            table_tag: None,
            first_token_tag: false,
            require_reasoning: false,
            multimodal_data: None,
            sampling_mask: None,
            settings: PlanSettings {
                inject_pd_metadata: true,
                plan_kind: ExecutionPlanKind::PrefillDecode,
            },
        },
        |client, request_id, processed_text, token_ids, options| {
            client.build_chat_request(request_id, &chat, processed_text, token_ids, options)
        },
    )
    .map_err(|r| r.status())
    .expect("single local overflow plan builds");

    assert!(matches!(
        plan,
        ExecutionPlan::Single(ProtoRequest::Generate(_))
    ));
    assert!(
        stamp.inject_pd_metadata,
        "stamp retains pipeline PD metadata capability if a retry falls back to a PD pair"
    );
    engine.abort();
}
