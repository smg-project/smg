//! A retry reshapes a forced call's tag and a JSON answer's constraint for its own worker's engine
//! and grammar start.

use std::sync::Arc;

use openai_protocol::common::ResponseFormat;
use serde_json::Value;
use smg_grpc_client::{sglang_proto, tokenspeed_proto, trtllm_proto, vllm_proto};

use super::*;
use crate::routers::grpc::{
    context::ExecutionPlanKind, proto_wrapper::ProtoRequest, testing::worker,
};

fn sglang_request_with_tag(tag: &str, require_reasoning: bool) -> ProtoGenerateRequest {
    ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
        require_reasoning,
        sampling_params: Some(sglang_proto::SamplingParams {
            constraint: Some(sglang_proto::sampling_params::Constraint::StructuralTag(
                tag.to_string(),
            )),
            ..Default::default()
        }),
        ..Default::default()
    }))
}

fn sglang_require_reasoning(request: &ProtoGenerateRequest) -> bool {
    match request {
        ProtoGenerateRequest::Sglang(inner) => inner.require_reasoning,
        _ => panic!("expected SGLang request"),
    }
}

/// Each backend's built request carrying `tag` where its builder places a
/// forced call's structural tag.
fn requests_with_tag(tag: &str) -> Vec<(&'static str, ProtoGenerateRequest)> {
    vec![
        ("sglang", sglang_request_with_tag(tag, false)),
        (
            "vllm",
            ProtoGenerateRequest::Vllm(Box::new(vllm_proto::GenerateRequest {
                sampling_params: Some(vllm_proto::SamplingParams {
                    constraint: Some(vllm_proto::sampling_params::Constraint::StructuralTag(
                        tag.to_string(),
                    )),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        ),
        (
            "tokenspeed",
            ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed_proto::GenerateRequest {
                sampling_params: Some(tokenspeed_proto::SamplingParams {
                    constraint: Some(
                        tokenspeed_proto::sampling_params::Constraint::StructuralTag(
                            tag.to_string(),
                        ),
                    ),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        ),
        (
            "trtllm",
            ProtoGenerateRequest::Trtllm(Box::new(trtllm_proto::GenerateRequest {
                guided_decoding: Some(trtllm_proto::GuidedDecodingParams {
                    guide_type: trtllm_proto::guided_decoding_params::GuideType::StructuralTag
                        as i32,
                    guide: tag.to_string(),
                }),
                ..Default::default()
            })),
        ),
    ]
}

fn plan_tag(plan: &ExecutionPlan) -> String {
    plan_request(plan)
        .structural_tag()
        .expect("the plan keeps a structural tag")
        .to_string()
}

/// The one generate request of a single plan.
fn plan_request(plan: &ExecutionPlan) -> &ProtoGenerateRequest {
    match plan {
        ExecutionPlan::Single(ProtoRequest::Generate(request)) => request,
        _ => panic!("expected a single generate plan"),
    }
}

/// The table's forced-call tag, built for a pool whose engines start the
/// grammar at the first token, is no shape the registry rewrites: a retry
/// keeps it as built, and keeps saying the grammar starts there on the
/// dialect with a switch for the gate behind a reasoning parser, whatever
/// the retry's worker says of its start.
#[test]
fn a_table_tag_built_for_the_first_token_keeps_its_start_on_a_retry() {
    let tag = r#"{"format":{"type":"triggered_tags","triggers":["<call>"],"tags":[],"at_least_one":true}}"#;
    let first_token = worker(&[("constrained_decoding_start", "first_token")]);
    let after_reasoning = worker(&[("constrained_decoding_start", "after_reasoning")]);
    let silent = worker(&[]);
    for (backend, request) in requests_with_tag(tag) {
        let stamp = AttemptStamp {
            id: IdStamp::Exact,
            sampling_mask: None,
            sampling_baseline: None,
            inject_pd_metadata: false,
            tool_constraint: ToolConstraintStamp::capture(
                Some(("structural_tag".to_string(), tag.to_string())),
                true,
                false,
                &request,
                None,
            ),
        };
        let mut plan = ExecutionPlan::generate(ExecutionPlanKind::Single, request);
        for retry in [&first_token, &after_reasoning, &silent] {
            restamp_plan_for_attempt(&mut plan, &stamp, retry).unwrap();
            assert_eq!(plan_tag(&plan), tag, "{backend}: the table's tag as built");
            assert_eq!(
                plan_request(&plan).grammar_from_first_token(),
                backend == "vllm",
                "{backend}: the start the table built it for rides with it"
            );
        }
    }
}

/// Nothing is stamped, and nothing rewritten, when the request's
/// constraint is not the forced call's structural tag: a JSON-schema tool
/// constraint (no shape to follow), or a backend that let the request's
/// `response_format` outrank the tool constraint.
#[test]
fn a_request_without_the_forced_calls_tag_is_left_as_built() {
    let schema = r#"{"type":"object"}"#.to_string();
    let mut request = ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
        sampling_params: Some(sglang_proto::SamplingParams {
            constraint: Some(sglang_proto::sampling_params::Constraint::JsonSchema(
                schema.clone(),
            )),
            ..Default::default()
        }),
        ..Default::default()
    }));
    let schema_constraint = ("json_schema".to_string(), schema.clone());
    assert!(
        ToolConstraintStamp::capture(Some(schema_constraint), false, false, &request, None)
            .is_none()
    );
    // The forced call's tag that the backend dropped for the request's
    // response_format: the request carries the schema, not the tag.
    let unshaped = (
        "structural_tag".to_string(),
        r#"{"format":{"type":"json_schema","json_schema":{"type":"object"}}}"#.to_string(),
    );
    assert!(ToolConstraintStamp::capture(Some(unshaped), false, false, &request, None).is_none());

    request.set_structural_tag("{}".to_string());
    assert_eq!(request.structural_tag(), None);
    request.clear_structural_tag();
    let ProtoGenerateRequest::Sglang(req) = &request else {
        panic!("the request was built for SGLang");
    };
    assert_eq!(
        req.sampling_params.as_ref().unwrap().constraint,
        Some(sglang_proto::sampling_params::Constraint::JsonSchema(
            schema
        ))
    );
}

/// A table's `auto` tag as a test derives it per start: the shape for an
/// engine starting after its reasoning parser, another for one starting
/// at the first token, and none for an engine that does not say.
#[derive(Debug)]
struct TableTag;

impl TagForStart for TableTag {
    fn tag_for(
        &self,
        start: GrammarStart,
        _vocabulary: utils::TagVocabulary,
    ) -> Result<Option<String>, String> {
        Ok(match start {
            GrammarStart::AfterReasoning => Some(BARE_TABLE_TAG.to_string()),
            GrammarStart::FirstToken => Some(THOUGHT_TABLE_TAG.to_string()),
            GrammarStart::Unknown => None,
        })
    }

    fn schema(&self) -> Option<&Value> {
        None
    }
}

/// A JSON answer's tag as a test derives it per start: the closed thought
/// then the schema for an engine starting at the first token, none for
/// the others, which take the request's own schema (held here) in its
/// place.
#[derive(Debug)]
struct AnswerTag(Value);

impl TagForStart for AnswerTag {
    fn tag_for(
        &self,
        start: GrammarStart,
        _vocabulary: utils::TagVocabulary,
    ) -> Result<Option<String>, String> {
        Ok((start == GrammarStart::FirstToken).then(|| THOUGHT_ANSWER_TAG.to_string()))
    }

    fn schema(&self) -> Option<&Value> {
        Some(&self.0)
    }
}

const ANSWER_SCHEMA: &str = r#"{"type":"object"}"#;
const THOUGHT_ANSWER_TAG: &str = r#"{"format":{"type":"sequence","elements":[{"type":"tag","begin":"","content":{"type":"any_text","excludes":[]},"end":"</think>"},{"type":"json_schema","json_schema":{"type":"object"}}]}}"#;

/// Each backend's built request carrying `schema` where its builder places
/// the request's own JSON schema.
fn requests_with_schema(schema: &str) -> Vec<(&'static str, ProtoGenerateRequest)> {
    vec![
        (
            "sglang",
            ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
                sampling_params: Some(sglang_proto::SamplingParams {
                    constraint: Some(sglang_proto::sampling_params::Constraint::JsonSchema(
                        schema.to_string(),
                    )),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        ),
        (
            "vllm",
            ProtoGenerateRequest::Vllm(Box::new(vllm_proto::GenerateRequest {
                sampling_params: Some(vllm_proto::SamplingParams {
                    constraint: Some(vllm_proto::sampling_params::Constraint::JsonSchema(
                        schema.to_string(),
                    )),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        ),
        (
            "tokenspeed",
            ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed_proto::GenerateRequest {
                sampling_params: Some(tokenspeed_proto::SamplingParams {
                    constraint: Some(tokenspeed_proto::sampling_params::Constraint::JsonSchema(
                        schema.to_string(),
                    )),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        ),
        (
            "trtllm",
            ProtoGenerateRequest::Trtllm(Box::new(trtllm_proto::GenerateRequest {
                guided_decoding: Some(trtllm_proto::GuidedDecodingParams {
                    guide_type: trtllm_proto::guided_decoding_params::GuideType::JsonSchema as i32,
                    guide: schema.to_string(),
                }),
                ..Default::default()
            })),
        ),
    ]
}

/// The plan's constraint: its structural tag and its JSON schema, one of
/// them at most.
fn plan_constraint(plan: &ExecutionPlan) -> (Option<String>, Option<String>) {
    match plan {
        ExecutionPlan::Single(ProtoRequest::Generate(request)) => (
            request.structural_tag().map(str::to_string),
            request.json_schema().map(str::to_string),
        ),
        _ => panic!("expected a single generate plan"),
    }
}

/// A JSON answer's tag, shaped at build for the selected worker's start,
/// reaches a retry's worker derived again for that worker's own start, the
/// request's own schema standing in where the table gives it no tag: from
/// a first attempt that carried the tag and from one that carried the
/// schema alike, on every backend that carries a constraint. The `auto`
/// tag's derivation stands in for nothing, so a request built with the
/// schema captures none of it, as before.
#[test]
fn retry_derives_the_json_answers_tag_for_its_own_workers_start_or_its_schema() {
    let after_reasoning = worker(&[("constrained_decoding_start", "after_reasoning")]);
    let first_token = worker(&[("constrained_decoding_start", "first_token")]);
    let silent = worker(&[]);
    let answer: Arc<dyn TagForStart> =
        Arc::new(AnswerTag(serde_json::from_str(ANSWER_SCHEMA).unwrap()));
    let the_tag = (Some(THOUGHT_ANSWER_TAG.to_string()), None);
    let the_schema = (None, Some(ANSWER_SCHEMA.to_string()));

    let built = requests_with_tag(THOUGHT_ANSWER_TAG)
        .into_iter()
        .map(|(backend, request)| (backend, "the tag", request))
        .chain(
            requests_with_schema(ANSWER_SCHEMA)
                .into_iter()
                .map(|(backend, request)| (backend, "the schema", request)),
        );
    for (backend, carried, request) in built {
        let stamp = AttemptStamp {
            id: IdStamp::Exact,
            sampling_mask: None,
            sampling_baseline: None,
            inject_pd_metadata: false,
            tool_constraint: ToolConstraintStamp::capture_table(
                Arc::clone(&answer),
                false,
                &request,
            ),
        };
        assert!(
            matches!(
                stamp.tool_constraint,
                Some(ToolConstraintStamp::Table { .. })
            ),
            "{backend}, built with {carried}: the answer's derivation goes with the plan"
        );
        let mut plan = ExecutionPlan::generate(ExecutionPlanKind::Single, request);

        restamp_plan_for_attempt(&mut plan, &stamp, &after_reasoning).unwrap();
        assert_eq!(
            plan_constraint(&plan),
            the_schema,
            "{backend}, built with {carried}: after the gate, the request's own schema"
        );

        restamp_plan_for_attempt(&mut plan, &stamp, &first_token).unwrap();
        assert_eq!(
            plan_constraint(&plan),
            the_tag,
            "{backend}, built with {carried}: from the first token, the closed thought then \
             the schema"
        );

        restamp_plan_for_attempt(&mut plan, &stamp, &silent).unwrap();
        assert_eq!(
            plan_constraint(&plan),
            the_schema,
            "{backend}, built with {carried}: a worker that does not say, the schema"
        );
    }

    for (backend, request) in requests_with_schema(ANSWER_SCHEMA) {
        let auto: Arc<dyn TagForStart> = Arc::new(TableTag);
        assert!(
            ToolConstraintStamp::capture_table(auto, false, &request).is_none(),
            "{backend}: the auto tag's derivation is not captured over the schema"
        );
    }
}

/// A JSON answer's tag on a prompt that opened the answer, as a test derives
/// it: no tag on any start, the request's own schema in its place, and the
/// first token whatever the worker's start.
#[derive(Debug)]
struct OpenedAnswerTag(Value);

impl TagForStart for OpenedAnswerTag {
    fn tag_for(
        &self,
        _start: GrammarStart,
        _vocabulary: utils::TagVocabulary,
    ) -> Result<Option<String>, String> {
        Ok(None)
    }

    fn schema(&self) -> Option<&Value> {
        Some(&self.0)
    }

    fn starts_at_once(&self) -> bool {
        true
    }
}

/// A retry says the first token for a tag that starts at once whatever the
/// worker's start, also where the worker takes the request's own schema
/// and none of the table's tag; a tag that leaves it to the start says it
/// only with a tag derived for a worker that starts there. On the backend
/// whose request has the switch.
#[test]
fn a_retry_says_the_first_token_for_a_tag_that_starts_at_once() {
    let after_reasoning = worker(&[("constrained_decoding_start", "after_reasoning")]);
    let first_token = worker(&[("constrained_decoding_start", "first_token")]);
    let schema = || serde_json::from_str(ANSWER_SCHEMA).unwrap();
    let at_once: Arc<dyn TagForStart> = Arc::new(OpenedAnswerTag(schema()));
    let by_start: Arc<dyn TagForStart> = Arc::new(AnswerTag(schema()));
    for (tag, starts_at_once) in [(&at_once, true), (&by_start, false)] {
        for (backend, request) in requests_with_schema(ANSWER_SCHEMA) {
            let stamp = AttemptStamp {
                id: IdStamp::Exact,
                sampling_mask: None,
                sampling_baseline: None,
                inject_pd_metadata: false,
                tool_constraint: ToolConstraintStamp::capture_table(
                    Arc::clone(tag),
                    false,
                    &request,
                ),
            };
            let mut plan = ExecutionPlan::generate(ExecutionPlanKind::Single, request);
            for (retry, starts_there) in [(&after_reasoning, false), (&first_token, true)] {
                restamp_plan_for_attempt(&mut plan, &stamp, retry).unwrap();
                assert_eq!(
                    plan_request(&plan).grammar_from_first_token(),
                    backend == "vllm" && (starts_at_once || starts_there),
                    "{backend}: a tag that starts at once ({starts_at_once}) on a worker that \
                     starts at the first token ({starts_there})"
                );
            }
        }
    }
}

const BARE_TABLE_TAG: &str = r#"{"format":{"type":"const_string","value":"<call>"}}"#;
const THOUGHT_TABLE_TAG: &str = r#"{"format":{"type":"sequence","elements":[{"type":"tag","begin":"","content":{"type":"any_text","excludes":[]},"end":"</think>"},{"type":"const_string","value":"<call>"}]}}"#;

/// The table's `auto` tag, shaped at build for the selected worker's
/// start, reaches a retry's worker derived again for that worker's own
/// start: the other shape on an engine that starts the grammar elsewhere,
/// and no tag at all, the request left unconstrained, on a worker whose
/// engine the table gives none. On every backend that carries a
/// structural tag; a backend whose builder let the request's
/// `response_format` outrank the tag captures nothing.
#[test]
fn retry_derives_the_tables_auto_tag_for_its_own_workers_start() {
    let after_reasoning = worker(&[("constrained_decoding_start", "after_reasoning")]);
    let first_token = worker(&[("constrained_decoding_start", "first_token")]);
    let silent = worker(&[]);
    let tag: Arc<dyn TagForStart> = Arc::new(TableTag);

    for (backend, request) in requests_with_tag(BARE_TABLE_TAG) {
        let stamp = AttemptStamp {
            id: IdStamp::Exact,
            sampling_mask: None,
            sampling_baseline: None,
            inject_pd_metadata: false,
            tool_constraint: ToolConstraintStamp::capture_table(Arc::clone(&tag), false, &request),
        };
        assert!(
            matches!(
                stamp.tool_constraint,
                Some(ToolConstraintStamp::Table { .. })
            ),
            "{backend}: the built request carries the table's tag"
        );
        let mut plan = ExecutionPlan::generate(ExecutionPlanKind::Single, request);

        restamp_plan_for_attempt(&mut plan, &stamp, &first_token).unwrap();
        assert_eq!(
            plan_tag(&plan),
            THOUGHT_TABLE_TAG,
            "{backend}: a retry on an engine that starts the grammar at the first token"
        );

        restamp_plan_for_attempt(&mut plan, &stamp, &after_reasoning).unwrap();
        assert_eq!(
            plan_tag(&plan),
            BARE_TABLE_TAG,
            "{backend}: a retry back on an engine that starts it after the reasoning"
        );

        restamp_plan_for_attempt(&mut plan, &stamp, &silent).unwrap();
        let ExecutionPlan::Single(ProtoRequest::Generate(request)) = &plan else {
            panic!("expected a single generate plan");
        };
        assert_eq!(
            request.structural_tag(),
            None,
            "{backend}: a worker the table gives no tag goes unconstrained"
        );

        // And back: the tag returns on the next worker the table shapes one for.
        restamp_plan_for_attempt(&mut plan, &stamp, &after_reasoning).unwrap();
        assert_eq!(
            plan_tag(&plan),
            BARE_TABLE_TAG,
            "{backend}: a retry after an unconstrained attempt takes the tag again"
        );
    }

    let schema = r#"{"type":"object"}"#.to_string();
    let outranked = ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
        sampling_params: Some(sglang_proto::SamplingParams {
            constraint: Some(sglang_proto::sampling_params::Constraint::JsonSchema(
                schema,
            )),
            ..Default::default()
        }),
        ..Default::default()
    }));
    assert!(ToolConstraintStamp::capture_table(tag, false, &outranked).is_none());
}

/// The body's own structural tag, kept by a builder that lets the
/// `response_format` outrank the forced call's grammar, is no forced call's
/// tag: nothing is stamped, and a retry keeps the client's tag as sent. The
/// forced call's tag on the request beside the same `response_format` (a
/// builder that lets the tool constraint win) is stamped as before.
#[test]
fn a_request_carrying_the_bodys_own_tag_is_not_stamped() {
    let unshaped = (
        "structural_tag".to_string(),
        r#"{"format":{"type":"json_schema","json_schema":{"type":"object"}}}"#.to_string(),
    );
    let own: ResponseFormat = serde_json::from_value(serde_json::json!({
        "type": "structural_tag",
        "structures": [{"begin": "<w>", "schema": {"type": "object"}, "end": "</w>"}],
        "triggers": ["<w>"]
    }))
    .unwrap();
    let own_tag = serde_json::to_string(&own).unwrap();
    for (backend, request) in requests_with_tag(&own_tag) {
        let stamp = ToolConstraintStamp::capture(
            Some(unshaped.clone()),
            false,
            false,
            &request,
            Some(&own),
        );
        assert!(
            stamp.is_none(),
            "{backend}: the request carries the body's own tag"
        );
    }
    for (backend, request) in requests_with_tag(&unshaped.1) {
        let stamp = ToolConstraintStamp::capture(
            Some(unshaped.clone()),
            false,
            false,
            &request,
            Some(&own),
        );
        assert!(
            stamp.is_some(),
            "{backend}: the request carries the forced call's tag"
        );
    }
}

/// On SGLang, `set_grammar_from_first_token` clears `require_reasoning` when a
/// first-token grammar takes over and restores it to the request's baseline
/// `require_reasoning` otherwise.
#[test]
fn sglang_set_grammar_from_first_token_gates_require_reasoning() {
    let mut request = ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
        require_reasoning: true,
        ..Default::default()
    }));
    request.set_grammar_from_first_token(true, true);
    assert!(!sglang_require_reasoning(&request));

    request.set_grammar_from_first_token(false, true);
    assert!(sglang_require_reasoning(&request));

    request.set_grammar_from_first_token(true, false);
    assert!(!sglang_require_reasoning(&request));

    request.set_grammar_from_first_token(false, false);
    assert!(!sglang_require_reasoning(&request));
}

/// A fixed stamp keeps its tag's original start on each worker. A table
/// stamp re-derives the tag for the retry. Both preserve the initial request's
/// reasoning expectation for a grammar that starts after reasoning.
#[test]
fn sglang_retry_clears_and_restores_require_reasoning_across_grammar_starts() {
    let after_reasoning = worker(&[("constrained_decoding_start", "after_reasoning")]);
    let first_token = worker(&[("constrained_decoding_start", "first_token")]);

    for baseline_reasoning in [true, false] {
        for starts_at_first_token in [true, false] {
            let tag = if starts_at_first_token {
                THOUGHT_TABLE_TAG
            } else {
                BARE_TABLE_TAG
            };
            let expected = baseline_reasoning && !starts_at_first_token;
            let request = sglang_request_with_tag(tag, baseline_reasoning);
            let stamp = AttemptStamp {
                id: IdStamp::Exact,
                sampling_mask: None,
                sampling_baseline: None,
                inject_pd_metadata: false,
                tool_constraint: ToolConstraintStamp::capture(
                    Some(("structural_tag".to_owned(), tag.to_owned())),
                    starts_at_first_token,
                    baseline_reasoning,
                    &request,
                    None,
                ),
            };
            assert!(matches!(
                stamp.tool_constraint,
                Some(ToolConstraintStamp::Fixed { .. })
            ));
            let mut plan = ExecutionPlan::generate(ExecutionPlanKind::Single, request);
            for retry in [&first_token, &after_reasoning] {
                restamp_plan_for_attempt(&mut plan, &stamp, retry).unwrap();
                assert_eq!(sglang_require_reasoning(plan_request(&plan)), expected);
                assert_eq!(plan_tag(&plan), tag);
            }
        }

        let request = sglang_request_with_tag(BARE_TABLE_TAG, baseline_reasoning);
        let stamp = AttemptStamp {
            id: IdStamp::Exact,
            sampling_mask: None,
            sampling_baseline: None,
            inject_pd_metadata: false,
            tool_constraint: ToolConstraintStamp::capture_table(
                Arc::new(TableTag),
                baseline_reasoning,
                &request,
            ),
        };
        let mut plan = ExecutionPlan::generate(ExecutionPlanKind::Single, request);
        restamp_plan_for_attempt(&mut plan, &stamp, &first_token).unwrap();
        assert!(!sglang_require_reasoning(plan_request(&plan)));
        assert_eq!(plan_tag(&plan), THOUGHT_TABLE_TAG);
        restamp_plan_for_attempt(&mut plan, &stamp, &after_reasoning).unwrap();
        assert_eq!(
            sglang_require_reasoning(plan_request(&plan)),
            baseline_reasoning
        );
        assert_eq!(plan_tag(&plan), BARE_TABLE_TAG);
    }
}
