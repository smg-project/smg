use serde_json::json;

use super::*;

/// Match the rendered tri-state mode (the typed toggle, else the profile's
/// reading of `reasoning_effort`) and leave other template switches untouched.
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
        // The profile's reading of the effort: `none` is thinking off under
        // MiniMax; `minimal` is its lowest level, thinking on, so the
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
            None,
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
                thinking_mode_kwargs(&request, ProviderProfile::Minimax, key, None),
                None
            );
        }
    }
}

/// A template with its own off word (Kanana 2's `no_think`) has the engine
/// told that word for thinking off, the word its prompt was rendered with.
#[test]
fn a_template_s_own_off_word_is_the_engine_s_too() {
    let model = "kakaocorp/kanana-2-3b-instruct";
    for (mut body, expected) in [
        (json!({"thinking": {"type": "disabled"}}), "no_think"),
        (json!({"thinking": {"type": "enabled"}}), "enabled"),
    ] {
        body["model"] = json!(model);
        body["messages"] = json!([]);
        let request = RequestType::Chat(Arc::new(serde_json::from_value(body).unwrap()));
        let actual = thinking_mode_kwargs(
            &request,
            ProviderProfile::for_model(model),
            Some(ThinkingKeyName::ThinkingMode),
            Some("no_think"),
        )
        .map(|s| serde_json::from_str::<serde_json::Value>(&s).unwrap());
        assert_eq!(actual, Some(json!({"thinking_mode": expected})));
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

    /// A table's tag that derives none for any start.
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

    // A structural tag with no table's tag: the stamp keeps the copy.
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

    // A table's tag: the stamp keeps the tag, and the build no copy.
    let (request, stamp, bytes) = build_with("structural_tag", Some(Arc::new(TableTag)));
    assert_eq!(request.structural_tag(), Some(text.as_str()));
    assert!(matches!(
        stamp,
        Some(helpers::ToolConstraintStamp::Table { .. })
    ));
    assert!(bytes < mib as u64, "no copy of the text: {bytes} bytes");

    // A JSON schema: no stamp, and no copy.
    let (request, stamp, bytes) = build_with("json_schema", None);
    assert_eq!(request.json_schema(), Some(text.as_str()));
    assert!(stamp.is_none());
    assert!(bytes < mib as u64, "no copy of the text: {bytes} bytes");
    engine.abort();
}
