use serde_json::json;

use super::*;

fn usage(input: u32, output: u32) -> UsageSettlement {
    UsageSettlement {
        actual_input_tokens: input,
        completion_tokens: output,
        ..UsageSettlement::default()
    }
}

fn parse(route: &str, body: Value) -> Option<UsageSettlement> {
    usage_from_body(route, 1, body.to_string().as_bytes())
}

fn parse_generate(samples_per_prompt: u32, body: Value) -> Option<UsageSettlement> {
    usage_from_body("/generate", samples_per_prompt, body.to_string().as_bytes())
}

#[test]
fn each_routes_usage_shape_is_read() {
    let openai = json!({"usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}});
    for route in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/classify",
    ] {
        assert_eq!(parse(route, openai.clone()), Some(usage(7, 3)), "{route}");
    }
    let anthropic = json!({"usage": {"input_tokens": 5, "output_tokens": 2}});
    for route in ["/v1/messages", "/v1/responses"] {
        assert_eq!(
            parse(route, anthropic.clone()),
            Some(usage(5, 2)),
            "{route}"
        );
    }
    let interactions = json!({"usage": {
        "total_input_tokens": 6, "total_output_tokens": 1, "total_tokens": 7,
    }});
    assert_eq!(parse("/v1/interactions", interactions), Some(usage(6, 1)));
    // A thinking model's thought tokens are generated too: charged with
    // the output and kept as the reasoning share; its tool-use prompts
    // are input. An answer that is all thought leaves the output count
    // out: zero, not unreadable.
    let thinking = json!({"usage": {
        "total_input_tokens": 6, "total_output_tokens": 1, "total_thought_tokens": 40,
        "total_tool_use_tokens": 3, "total_tokens": 50,
    }});
    assert_eq!(
        parse("/v1/interactions", thinking),
        Some(UsageSettlement {
            reasoning_tokens: 40,
            ..usage(9, 41)
        })
    );
    let all_thought = json!({"usage": {
        "total_input_tokens": 6, "total_thought_tokens": 40, "total_tokens": 46,
    }});
    assert_eq!(
        parse("/v1/interactions", all_thought),
        Some(UsageSettlement {
            reasoning_tokens: 40,
            ..usage(6, 40)
        })
    );
    assert_eq!(
        parse(
            "/generate",
            json!({"text": "x", "meta_info": {"prompt_tokens": 4, "completion_tokens": 9}})
        ),
        Some(usage(4, 9))
    );
}

/// The usage embeddings and classify report generates nothing: their
/// `prompt_tokens` alone settles, where a generating route's would not.
/// Anthropic's `input_tokens` leave out the cached prefix, read or
/// written, which the prompt adds back; Responses' include theirs.
#[test]
fn a_messages_prompt_counts_its_cache_reads_and_writes() {
    let cached = json!({"usage": {
        "input_tokens": 50,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 50,
        "output_tokens": 7,
    }});
    assert_eq!(parse("/v1/messages", cached), Some(usage(1000, 7)));

    let read_only = json!({"usage": {
        "input_tokens": 50,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": null,
        "output_tokens": 7,
    }});
    assert_eq!(parse("/v1/messages", read_only), Some(usage(950, 7)));

    let responses = json!({"usage": {
        "input_tokens": 1000,
        "input_tokens_details": {"cached_tokens": 900},
        "output_tokens": 7,
        "total_tokens": 1007,
    }});
    assert_eq!(parse("/v1/responses", responses), Some(usage(1000, 7)));
}

#[test]
fn embeddings_and_classify_settle_their_prompt_tokens_alone() {
    for usage_object in [
        json!({"prompt_tokens": 8, "total_tokens": 8}),
        json!({"prompt_tokens": 8, "completion_tokens": null, "total_tokens": 8}),
    ] {
        let body = json!({"usage": usage_object});
        for route in ["/v1/embeddings", "/v1/classify"] {
            assert_eq!(parse(route, body.clone()), Some(usage(8, 0)), "{route}");
        }
        assert_eq!(parse("/v1/chat/completions", body), None);
    }
}

/// Every entry of an `n=1` batch is a prompt of its own: the prompts sum
/// with the completions.
#[test]
fn a_generate_batch_sums_its_prompts_and_its_completions() {
    let batch = json!([
        {"meta_info": {"prompt_tokens": 2, "completion_tokens": 9}},
        {"meta_info": {"prompt_tokens": 4, "completion_tokens": 1}},
    ]);
    assert_eq!(parse_generate(1, batch), Some(usage(6, 10)));
}

/// The `n` samples of one prompt repeat its count: it is counted once,
/// per prompt of a batch, and every sample's completion sums.
#[test]
fn the_samples_of_a_prompt_count_it_once() {
    let one_prompt = json!([
        {"meta_info": {"prompt_tokens": 4, "completion_tokens": 9}},
        {"meta_info": {"prompt_tokens": 4, "completion_tokens": 1}},
    ]);
    assert_eq!(parse_generate(2, one_prompt), Some(usage(4, 10)));

    let two_prompts = json!([
        {"meta_info": {"prompt_tokens": 2, "completion_tokens": 1}},
        {"meta_info": {"prompt_tokens": 2, "completion_tokens": 2}},
        {"meta_info": {"prompt_tokens": 5, "completion_tokens": 3}},
        {"meta_info": {"prompt_tokens": 5, "completion_tokens": 4}},
    ]);
    assert_eq!(parse_generate(2, two_prompts), Some(usage(7, 10)));
}

/// An answer that does not hold `n` entries to each prompt is not one
/// this request asked for.
#[test]
fn a_generate_answer_short_of_its_samples_is_none() {
    let entry = json!({"meta_info": {"prompt_tokens": 4, "completion_tokens": 1}});
    assert_eq!(parse_generate(2, entry.clone()), None);
    assert_eq!(
        parse_generate(2, json!([entry.clone(), entry.clone(), entry])),
        None
    );
}

#[test]
fn usage_that_cannot_be_read_whole_is_none() {
    for (route, body) in [
        ("/v1/chat/completions", json!({"choices": []})),
        ("/v1/chat/completions", json!({"usage": null})),
        (
            "/v1/chat/completions",
            json!({"usage": {"prompt_tokens": 7}}),
        ),
        (
            "/v1/chat/completions",
            json!({"usage": {"prompt_tokens": -1, "completion_tokens": 3}}),
        ),
        (
            "/v1/messages",
            json!({"usage": {"input_tokens": "5", "output_tokens": 2}}),
        ),
        (
            "/v1/messages",
            json!({"usage": {"input_tokens": 5, "cache_read_input_tokens": "9", "output_tokens": 2}}),
        ),
        (
            "/v1/messages",
            json!({"usage": {"input_tokens": u32::MAX, "cache_creation_input_tokens": 1, "output_tokens": 2}}),
        ),
        (
            "/v1/completions",
            json!({"usage": {"prompt_tokens": u64::from(u32::MAX) + 1, "completion_tokens": 0}}),
        ),
        ("/v1/embeddings", json!({"usage": {"total_tokens": 8}})),
        (
            "/v1/embeddings",
            json!({"usage": {"prompt_tokens": 8, "completion_tokens": "0"}}),
        ),
        ("/v1/classify", json!({"usage": {"prompt_tokens": -8}})),
        (
            "/generate",
            json!({"usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
        ),
        ("/generate", json!([])),
        (
            "/generate",
            json!([{"meta_info": {"prompt_tokens": 1, "completion_tokens": 1}}, {}]),
        ),
        (
            "/generate",
            json!([
                {"meta_info": {"prompt_tokens": 1, "completion_tokens": u32::MAX}},
                {"meta_info": {"prompt_tokens": 1, "completion_tokens": 1}},
            ]),
        ),
        (
            "/generate",
            json!([
                {"meta_info": {"prompt_tokens": u32::MAX, "completion_tokens": 1}},
                {"meta_info": {"prompt_tokens": 1, "completion_tokens": 1}},
            ]),
        ),
    ] {
        assert_eq!(parse(route, body.clone()), None, "{route}: {body}");
    }
    assert_eq!(
        usage_from_body("/v1/chat/completions", 1, b"not json"),
        None
    );
}

/// Settlement reads the public wire fields. A private marker cannot supply counters,
/// either directly or as JSON text hidden in a string.
#[test]
fn usage_reads_only_public_token_fields() {
    let token = "$serde_json::private::RawValue";
    let counts = r#"{"prompt_tokens": 2, "completion_tokens": 5}"#;
    let entry = format!(r#"{{"text": "x", "meta_info": {counts}}}"#);
    for (route, body) in [
        ("/v1/chat/completions", json!({"usage": {token: counts}})),
        (
            "/v1/chat/completions",
            json!({"usage": {"prompt_tokens": {token: "2"}, "completion_tokens": 5}}),
        ),
        ("/generate", json!({"meta_info": {token: counts}})),
        ("/generate", json!([{token: entry}])),
        ("/generate", json!({token: format!("[{entry}]")})),
    ] {
        assert_eq!(parse(route, body.clone()), None, "{route}: {body}");
    }
    for (route, body) in [
        (
            "/v1/chat/completions",
            json!({"usage": {token: counts, "prompt_tokens": 2, "completion_tokens": 5}}),
        ),
        (
            "/v1/chat/completions",
            json!({"usage": {"prompt_tokens": 2, token: "[]", "completion_tokens": 5}}),
        ),
        (
            "/generate",
            json!({"text": {token: "no json"}, "meta_info": {"prompt_tokens": 2, "completion_tokens": 5}}),
        ),
    ] {
        assert_eq!(
            parse(route, body.clone()),
            Some(usage(2, 5)),
            "{route}: {body}"
        );
    }
    let body = format!(r#"{{"text": "\ud800", "meta_info": {counts}}}"#);
    assert_eq!(usage_from_body("/generate", 1, body.as_bytes()), None);
    let mut not_utf8 = entry.into_bytes();
    not_utf8[10] = 0xff;
    assert_eq!(usage_from_body("/generate", 1, &not_utf8), None);
}

/// On chat, completions and Responses, an OpenAI pair with a count absent,
/// `null`, a fraction, negative or past a `u32` gives way to the Responses
/// pair; a whole OpenAI pair is read first.
#[test]
fn an_openai_pair_not_read_whole_gives_way_to_the_responses_pair() {
    let mut usage_objects = vec![
        json!({"completion_tokens": 3, "input_tokens": 5, "output_tokens": 2}),
        json!({"prompt_tokens": 7, "input_tokens": 5, "output_tokens": 2}),
    ];
    for count in [
        Value::Null,
        json!(7.5),
        json!(-7),
        json!(u64::from(u32::MAX) + 1),
    ] {
        usage_objects.push(json!({
            "prompt_tokens": count.clone(), "completion_tokens": 3, "input_tokens": 5, "output_tokens": 2,
        }));
        usage_objects.push(json!({
            "prompt_tokens": 7, "completion_tokens": count, "input_tokens": 5, "output_tokens": 2,
        }));
    }
    for route in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
        for usage_object in &usage_objects {
            let body = json!({"usage": usage_object});
            assert_eq!(
                parse(route, body.clone()),
                Some(usage(5, 2)),
                "{route}: {body}"
            );
        }
        let both = json!({"usage": {
            "prompt_tokens": 7, "completion_tokens": 3, "input_tokens": 5, "output_tokens": 2,
        }});
        assert_eq!(parse(route, both), Some(usage(7, 3)), "{route}");
    }
}

/// A count a route may leave out reads as zero where it is absent or `null`,
/// and any other value that is not a `u32` voids the read: the completions
/// of embeddings and classify, the cache counts of Messages and the totals
/// of Interactions but its input, which must be there.
#[test]
fn a_count_left_out_or_null_reads_zero_and_any_other_voids_the_read() {
    for (route, rest, key, read) in [
        (
            "/v1/embeddings",
            json!({"prompt_tokens": 8}),
            "completion_tokens",
            usage(8, 0),
        ),
        (
            "/v1/classify",
            json!({"prompt_tokens": 8}),
            "completion_tokens",
            usage(8, 0),
        ),
        (
            "/v1/messages",
            json!({"input_tokens": 5, "output_tokens": 2}),
            "cache_read_input_tokens",
            usage(5, 2),
        ),
        (
            "/v1/messages",
            json!({"input_tokens": 5, "output_tokens": 2}),
            "cache_creation_input_tokens",
            usage(5, 2),
        ),
        (
            "/v1/interactions",
            json!({"total_input_tokens": 6}),
            "total_output_tokens",
            usage(6, 0),
        ),
        (
            "/v1/interactions",
            json!({"total_input_tokens": 6}),
            "total_thought_tokens",
            usage(6, 0),
        ),
        (
            "/v1/interactions",
            json!({"total_input_tokens": 6}),
            "total_tool_use_tokens",
            usage(6, 0),
        ),
    ] {
        assert_eq!(
            parse(route, json!({"usage": rest})),
            Some(read),
            "{route}: {key} absent"
        );
        for count in [
            Value::Null,
            json!("1"),
            json!(1.5),
            json!(-1),
            json!(true),
            json!([]),
            json!({}),
            json!(u64::from(u32::MAX) + 1),
        ] {
            let read = count.is_null().then_some(read);
            let mut usage_object = rest.clone();
            usage_object[key] = count;
            let body = json!({"usage": usage_object});
            assert_eq!(parse(route, body.clone()), read, "{route}: {body}");
        }
    }
    for (route, body) in [
        ("/v1/embeddings", json!({"usage": {"prompt_tokens": null}})),
        (
            "/v1/interactions",
            json!({"usage": {"total_output_tokens": 1}}),
        ),
        (
            "/v1/interactions",
            json!({"usage": {"total_input_tokens": null, "total_output_tokens": 1}}),
        ),
    ] {
        assert_eq!(parse(route, body.clone()), None, "{route}: {body}");
    }
}

/// A `/generate` answer settles by one entry or a non-empty array of them,
/// as many to each prompt as its samples (no samples reads as one), each
/// with both counts as `u32`s: the prompts sum, then divide by the samples,
/// rounding up; a quotient or a completion sum past a `u32` is unreadable.
#[test]
fn a_generate_answer_settles_by_its_entries_and_samples() {
    let entry = |prompt: u64, completion: u64| json!({"text": "x", "meta_info": {"prompt_tokens": prompt, "completion_tokens": completion}});
    let most = u64::from(u32::MAX);
    for (samples, body, read) in [
        (0, json!([entry(2, 9), entry(4, 1)]), Some(usage(6, 10))),
        (2, json!([entry(4, 9), entry(5, 1)]), Some(usage(5, 10))),
        (
            2,
            json!([entry(most, 1), entry(most, 1)]),
            Some(usage(u32::MAX, 2)),
        ),
    ] {
        assert_eq!(
            parse_generate(samples, body.clone()),
            read,
            "{samples}: {body}"
        );
    }
    for meta_info in [
        json!({"prompt_tokens": 4}),
        json!({"prompt_tokens": 4, "completion_tokens": null}),
        json!({"prompt_tokens": 4.0, "completion_tokens": 1}),
        json!({"prompt_tokens": -4, "completion_tokens": 1}),
        json!({"prompt_tokens": most + 1, "completion_tokens": 1}),
        json!({"prompt_tokens": "4", "completion_tokens": 1}),
        json!(null),
        json!([4, 1]),
    ] {
        let body = json!([entry(2, 9), {"text": "x", "meta_info": meta_info}]);
        assert_eq!(parse_generate(1, body.clone()), None, "{body}");
    }
    for body in [json!(null), json!("x"), json!(4), json!([[entry(2, 9)]])] {
        assert_eq!(parse_generate(1, body.clone()), None, "{body}");
    }
}

/// A repeated key keeps its last value, as in a `serde_json::Value`: in a
/// `usage` object, in a `/generate` entry and in its `meta_info`. An answer
/// that repeats its `usage` key reports none.
#[test]
fn a_repeated_key_keeps_its_last_value() {
    for (route, body, read) in [
        (
            "/v1/chat/completions",
            r#"{"usage": {"prompt_tokens": 1, "completion_tokens": 3, "prompt_tokens": 7}}"#,
            Some(usage(7, 3)),
        ),
        (
            "/v1/chat/completions",
            r#"{"usage": {"prompt_tokens": "1", "completion_tokens": 3, "prompt_tokens": 7}}"#,
            Some(usage(7, 3)),
        ),
        (
            "/v1/chat/completions",
            r#"{"usage": {"prompt_tokens": 7, "completion_tokens": 3, "prompt_tokens": "1"}}"#,
            None,
        ),
        (
            "/v1/messages",
            r#"{"usage": {"input_tokens": 5, "cache_read_input_tokens": 9, "output_tokens": 2, "cache_read_input_tokens": null}}"#,
            Some(usage(5, 2)),
        ),
        (
            "/generate",
            r#"{"meta_info": {"prompt_tokens": 1, "completion_tokens": 1}, "meta_info": {"prompt_tokens": 4, "completion_tokens": 9}}"#,
            Some(usage(4, 9)),
        ),
        (
            "/generate",
            r#"{"meta_info": {"prompt_tokens": 1, "completion_tokens": 9, "prompt_tokens": 4}}"#,
            Some(usage(4, 9)),
        ),
        (
            "/generate",
            r#"{"meta_info": {"prompt_tokens": 4, "completion_tokens": 9}, "meta_info": null}"#,
            None,
        ),
        (
            "/v1/chat/completions",
            r#"{"usage": {"prompt_tokens": 7, "completion_tokens": 3}, "usage": {"prompt_tokens": 7, "completion_tokens": 3}}"#,
            None,
        ),
    ] {
        assert_eq!(
            usage_from_body(route, 1, body.as_bytes()),
            read,
            "{route}: {body}"
        );
    }
}

/// A `/generate` answer is read whole as a `serde_json::Value` reads it: a
/// member anywhere in it that a `Value` refuses (a number past the range of
/// a float, a nesting past the depth bound of the parser) leaves it unread.
/// Of the other routes, the `usage` object alone is read so.
#[test]
fn a_member_a_value_refuses_leaves_the_answer_unread() {
    let counts = r#""meta_info": {"prompt_tokens": 4, "completion_tokens": 9}"#;
    let nested = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    for (body, read) in [
        (
            format!(r#"{{"text": "x", {counts}, "weight": 1e400}}"#),
            None,
        ),
        (
            r#"{"meta_info": {"prompt_tokens": 4, "completion_tokens": 9, "weight": -1e400}}"#
                .to_string(),
            None,
        ),
        (
            format!(r#"[{{"text": "x", {counts}}}, {{"logprobs": [[0, 1e400]], {counts}}}]"#),
            None,
        ),
        (format!(r#"{{"text": {}, {counts}}}"#, nested(200)), None),
        (
            format!(r#"{{"text": {}, {counts}}}"#, nested(100)),
            Some(usage(4, 9)),
        ),
    ] {
        assert_eq!(
            usage_from_body("/generate", 1, body.as_bytes()),
            read,
            "{body}"
        );
    }
    let usage_object = r#""usage": {"prompt_tokens": 4, "completion_tokens": 9}"#;
    for (body, read) in [
        (
            format!(r#"{{"weight": 1e400, {usage_object}}}"#),
            Some(usage(4, 9)),
        ),
        (
            format!(r#"{{"text": {}, {usage_object}}}"#, nested(200)),
            Some(usage(4, 9)),
        ),
        (
            r#"{"usage": {"prompt_tokens": 4, "completion_tokens": 9, "weight": 1e400}}"#
                .to_string(),
            None,
        ),
    ] {
        assert_eq!(
            usage_from_body("/v1/chat/completions", 1, body.as_bytes()),
            read,
            "{body}"
        );
    }
}

/// Reading the usage of an answer allocates no more than scanning past it:
/// no tree is built, of a `/generate` answer and its text, or of the `usage`
/// object of the other routes.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn reading_an_answers_usage_builds_no_tree() {
    use serde::de::IgnoredAny;

    use crate::routers::grpc::testing::bytes_allocated_during;

    let text = "word ".repeat(16 << 10);
    let meta_info = json!({"prompt_tokens": 4, "completion_tokens": 9});
    let generate = json!({"text": text, "meta_info": meta_info}).to_string();
    let chat = json!({
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 9, "total_tokens": 13},
    })
    .to_string();

    for (route, body) in [("/generate", generate), ("/v1/chat/completions", chat)] {
        let scan = bytes_allocated_during(|| {
            serde_json::from_slice::<IgnoredAny>(body.as_bytes()).unwrap();
        });
        let mut read = None;
        let allocated = bytes_allocated_during(|| {
            read = usage_from_body(route, 1, body.as_bytes());
        });
        assert_eq!(read, Some(usage(4, 9)), "{route}");
        assert!(
            allocated <= scan,
            "{route}: {allocated} bytes allocated against {scan} for a scan past the answer"
        );
    }
}

const TEN_WORDS: &str = "one two three four five six seven eight nine ten";

fn request<T: de::DeserializeOwned>(body: Value) -> T {
    serde_json::from_value(body).unwrap()
}

/// Text is estimated at 1.3 tokens per word, rounded up; a pre-tokenized
/// request at its own ids, whatever text routing saw.
#[test]
fn the_estimate_is_the_requests_own_ids_or_its_words() {
    let text: GenerateRequest =
        request(json!({"model": "m", "text": "one two three four five six seven"}));
    assert_eq!(text.estimated_input_tokens(None), 10);

    let ids: GenerateRequest = request(json!({"model": "m", "input_ids": [1, 2, 3, 4, 5]}));
    assert_eq!(ids.estimated_input_tokens(None), 5);

    let chat: ChatCompletionRequest = request(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "one two three four five six seven"}],
    }));
    assert_eq!(chat.estimated_input_tokens(Some("one two three")), 4);
    assert_eq!(chat.estimated_input_tokens(Some("")), 0);
}

/// A completion prompt of ids reserves its count and a batch the sum of
/// its lists, whatever text routing saw; a text prompt its words.
#[test]
fn a_completion_token_prompt_reserves_its_ids() {
    let ids: CompletionRequest = request(json!({"model": "m", "prompt": [1, 2, 3, 4, 5]}));
    assert_eq!(ids.estimated_input_tokens(Some("1 2 3 4 5")), 5);
    assert_eq!(ids.estimated_input_tokens(None), 5);

    let batch: CompletionRequest = request(json!({"model": "m", "prompt": [[1, 2], [3, 4, 5, 6]]}));
    assert_eq!(batch.estimated_input_tokens(None), 6);

    let text: CompletionRequest =
        request(json!({"model": "m", "prompt": "one two three four five six seven"}));
    assert_eq!(text.estimated_input_tokens(None), 10);
    let texts: CompletionRequest = request(json!({"model": "m", "prompt": ["one two", "three"]}));
    assert_eq!(texts.estimated_input_tokens(Some("one two three")), 4);
}

/// Routing keys on the first sequence of a batch; the estimate counts
/// them all.
#[test]
fn a_generate_batch_reserves_every_sequence() {
    let batch: GenerateRequest =
        request(json!({"model": "m", "input_ids": [[1, 2], [3, 4, 5, 6]]}));
    assert_eq!(batch.routing_tokens().map(<[i32]>::len), Some(2));
    assert_eq!(batch.estimated_input_tokens(None), 6);

    let leading_empty: GenerateRequest =
        request(json!({"model": "m", "input_ids": [[], [3, 4, 5]]}));
    assert_eq!(leading_empty.estimated_input_tokens(Some("3 4 5")), 3);
}

#[test]
fn a_generate_request_has_its_n_samples_per_prompt() {
    for (sampling_params, samples) in [
        (json!(null), 1),
        (json!({}), 1),
        (json!({"n": 3}), 3),
        (json!({"n": 0}), 1),
    ] {
        let generate: GenerateRequest = request(
            json!({"model": "m", "text": "hi", "sampling_params": sampling_params.clone()}),
        );
        assert_eq!(generate.samples_per_prompt(), samples, "{sampling_params}");
    }
    let chat: ChatCompletionRequest = request(json!({
        "model": "m", "n": 3, "messages": [{"role": "user", "content": "hi"}],
    }));
    assert_eq!(chat.samples_per_prompt(), 1);
}

/// Embeddings and classify take text or token ids, one input or several:
/// each id is a token, each word 1.3.
#[test]
fn embeddings_and_classify_reserve_each_input_shape() {
    for (input, tokens) in [
        (json!("one two three four five six seven"), 10),
        (json!(["one two", "three"]), 4),
        (json!([1, 2, 3, 4]), 4),
        (json!([[1, 2], [3]]), 3),
        (json!([]), 0),
    ] {
        let embedding: EmbeddingRequest = request(json!({"model": "m", "input": input}));
        assert_eq!(embedding.estimated_input_tokens(None), tokens, "{input}");
        let classify: ClassifyRequest = request(json!({"model": "m", "input": input}));
        assert_eq!(classify.estimated_input_tokens(None), tokens, "{input}");
    }
}

/// The instructions count once, in the routing text that leads with them;
/// the function calls and their outputs count with the messages routing
/// reads.
#[test]
fn a_responses_request_reserves_its_instructions_and_function_calls() {
    let instructed: ResponsesRequest = request(json!({
        "model": "m",
        "instructions": TEN_WORDS,
        "input": "hello world",
    }));
    let routing_text = instructed.routing_text();
    assert_eq!(instructed.estimated_input_tokens(Some(&routing_text)), 16);
    assert_eq!(instructed.estimated_input_tokens(None), 16);

    let tool_turn: ResponsesRequest = request(json!({
        "model": "m",
        "input": [
            {"type": "message", "role": "user", "content": "weather in Paris"},
            {"type": "function_call", "call_id": "c1", "name": "weather",
             "arguments": "{\"city\": \"Paris\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "sunny and warm"},
        ],
    }));
    assert_eq!(tool_turn.extract_text_for_routing(), "weather in Paris");
    assert_eq!(tool_turn.estimated_input_tokens(None), 11);
}

#[test]
fn an_interactions_request_reserves_its_system_instruction() {
    let instructed: InteractionsRequest = request(json!({
        "model": "m",
        "system_instruction": TEN_WORDS,
        "input": "hello world",
    }));
    assert_eq!(instructed.extract_text_for_routing(), "hello world");
    assert_eq!(instructed.estimated_input_tokens(None), 16);
}

/// A custom tool's input and its output, a string or text parts.
#[test]
fn a_responses_request_reserves_its_custom_tool_calls() {
    for output in [
        json!(TEN_WORDS),
        json!([{"type": "input_text", "text": TEN_WORDS}]),
    ] {
        let custom: ResponsesRequest = request(json!({
            "model": "m",
            "input": [
                {"type": "message", "role": "user", "content": "hello world"},
                {"type": "custom_tool_call", "call_id": "c1", "name": "grep", "input": TEN_WORDS},
                {"type": "custom_tool_call_output", "call_id": "c1", "output": output},
            ],
        }));
        assert_eq!(custom.extract_text_for_routing(), "hello world");
        // 2 + 10 + 10 words: ceil(22 * 1.3).
        assert_eq!(custom.estimated_input_tokens(None), 29);
    }
}

/// The arguments of the assistant's tool calls, whatever text routing saw.
#[test]
fn a_chat_history_reserves_its_tool_call_arguments() {
    let chat: ChatCompletionRequest = request(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {
                    "name": "weather",
                    "arguments": "{\"query\": \"one two three four five six seven eight nine\"}",
                },
            }]},
        ],
    }));
    assert_eq!(chat.extract_text_for_routing(), "weather in Paris");
    // 3 words of text and 10 of arguments: ceil(13 * 1.3).
    assert_eq!(chat.estimated_input_tokens(None), 17);
    assert_eq!(chat.estimated_input_tokens(Some("weather in Paris")), 17);
}

/// A refused turn's refusal and the arguments of a deprecated function
/// call, which the upstream reads with the rest of the history.
#[test]
fn a_chat_history_reserves_its_refusals_and_function_call_arguments() {
    let chat: ChatCompletionRequest = request(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": null, "refusal": TEN_WORDS},
            {"role": "assistant", "content": null, "function_call": {
                "name": "weather",
                "arguments": "{\"query\": \"one two three four five six seven eight nine\"}",
            }},
        ],
    }));
    assert_eq!(chat.extract_text_for_routing(), "weather in Paris");
    // 3 words of text, 10 of refusal and 10 of arguments: ceil(23 * 1.3).
    assert_eq!(chat.estimated_input_tokens(None), 30);
    assert_eq!(chat.estimated_input_tokens(Some("weather in Paris")), 30);
}

/// A call's arguments count by the words of their JSON, as a tool use's
/// input does: written without spaces, as clients send them and as an
/// object-form `arguments` is kept, they are not one word. Arguments that
/// are not JSON, a call cut off mid-way among them, count the runs between
/// spaces and JSON punctuation.
#[test]
fn a_call_s_compact_json_arguments_reserve_their_words() {
    let compact = "{\"city\":\"Paris\",\"days\":3,\"units\":\"metric\"}";
    let chat: ChatCompletionRequest = request(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "weather", "arguments": compact},
            }]},
            {"role": "assistant", "content": null, "function_call": {
                "name": "weather",
                "arguments": {"city": "Paris", "days": 3, "units": "metric"},
            }},
        ],
    }));
    assert_eq!(chat.extract_text_for_routing(), "weather in Paris");
    // 3 words of text and 6 of each call's arguments (three keys, two
    // words and a number): ceil(15 * 1.3).
    assert_eq!(chat.estimated_input_tokens(None), 20);

    let responses: ResponsesRequest = request(json!({
        "model": "m",
        "input": [
            {"type": "message", "role": "user", "content": "weather in Paris"},
            {"type": "function_call", "call_id": "c1", "name": "weather",
             "arguments": compact},
        ],
    }));
    assert_eq!(responses.extract_text_for_routing(), "weather in Paris");
    // 3 words of text and 6 of arguments: ceil(9 * 1.3).
    assert_eq!(responses.estimated_input_tokens(None), 12);

    let text: ChatCompletionRequest = request(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "weather", "arguments": "city Paris, three days"},
            }]},
        ],
    }));
    // Not JSON: 3 words of text and 4 of arguments: ceil(7 * 1.3).
    assert_eq!(text.estimated_input_tokens(None), 10);

    let cut_off: ChatCompletionRequest = request(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "weather", "arguments": "{\"city\":\"Paris\",\"days\":3,\"uni"},
            }]},
        ],
    }));
    // Cut off mid-way, so not JSON: 3 words of text and 5 of arguments
    // (`city`, `Paris`, `days`, `3`, `uni`): ceil(8 * 1.3).
    assert_eq!(cut_off.estimated_input_tokens(None), 11);
}

/// A tool result's text, a string or text blocks, and a tool use's input.
#[test]
fn a_messages_history_reserves_its_tool_uses_and_results() {
    for content in [
        json!(TEN_WORDS),
        json!([{"type": "text", "text": TEN_WORDS}]),
    ] {
        let result: CreateMessageRequest = request(json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hello world"},
                {"type": "tool_result", "tool_use_id": "t1", "content": content},
            ]}],
        }));
        assert_eq!(result.extract_text_for_routing(), "hello world");
        // 2 + 10 words: ceil(12 * 1.3).
        assert_eq!(result.estimated_input_tokens(None), 16);
    }

    let tool_use: CreateMessageRequest = request(json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "weather",
                 "input": {"city": "Paris", "days": 3}},
            ]},
        ],
    }));
    assert_eq!(tool_use.extract_text_for_routing(), "weather in Paris");
    // 3 words of text; two keys, a word and a number of input: ceil(7 * 1.3).
    assert_eq!(tool_use.estimated_input_tokens(None), 10);
}

/// Routing on the client's tokens hint extracts no text; the estimate
/// reads the body's own, not the hint's length.
#[test]
fn a_routing_hint_does_not_set_the_estimate() {
    let chat: ChatCompletionRequest = request(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "one two three four five six seven"}],
    }));
    assert_eq!(chat.estimated_input_tokens(None), 10);
}

/// The estimate of a chat request counts the words of its prompt alone,
/// whichever text routing hands it. The routing text carries a marker at
/// the place of a part that is no text, and counted as it stands it
/// would charge the marker as a word: no kind of such a part does, in a
/// user's content or in an assistant's.
#[test]
fn a_chat_estimate_charges_no_marker_of_a_part_that_is_no_text() {
    let text = json!({"type": "text", "text": "what does it show"});
    for (part, marked) in [
        (
            json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
            true,
        ),
        (
            json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}),
            true,
        ),
        (
            json!({"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}),
            true,
        ),
        (
            json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}),
            true,
        ),
        (json!({"type": "file", "file": {"file_id": "file-1"}}), true),
        (json!({"type": "refusal", "refusal": "no"}), false),
    ] {
        for messages in [
            json!([{"role": "user", "content": [text, part, text]}]),
            json!([
                {"role": "user", "content": "what does it show"},
                {"role": "assistant", "content": [text, part]},
            ]),
        ] {
            let chat: ChatCompletionRequest = request(json!({"model": "m", "messages": messages}));
            let routed = chat.routing_text();
            let own = chat.estimated_input_tokens(None);
            assert_eq!(
                routed != chat.extract_text_for_routing(),
                marked,
                "{routed}"
            );
            assert_eq!(
                tokens_for_words(word_count(&routed)) != own,
                marked,
                "{routed}"
            );
            assert_eq!(chat.estimated_input_tokens(Some(&routed)), own, "{routed}");
        }
    }
}

/// A request's estimate reads the same with its routing text as without
/// it, so a route that renders no text where no policy reads it charges
/// the tenant the same figure.
#[test]
fn an_estimate_reads_the_same_with_or_without_the_routing_text() {
    fn same(charge: &impl TenantCharge) {
        assert_eq!(
            charge.estimated_input_tokens(Some(&charge.routing_text())),
            charge.estimated_input_tokens(None)
        );
    }
    same(&request::<ChatCompletionRequest>(json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": TEN_WORDS},
            {"role": "user", "content": [
                {"type": "text", "text": TEN_WORDS},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ]},
        ],
    })));
    same(&request::<ChatCompletionRequest>(json!({
        "model": "m",
        "messages": [{"role": "user", "content": TEN_WORDS}],
    })));
    same(&request::<CompletionRequest>(
        json!({"model": "m", "prompt": TEN_WORDS}),
    ));
    same(&request::<GenerateRequest>(
        json!({"model": "m", "text": TEN_WORDS}),
    ));
    same(&request::<ResponsesRequest>(
        json!({"model": "m", "input": TEN_WORDS}),
    ));
    let plain_resp = request::<ResponsesRequest>(json!({
        "model": "m",
        "instructions": "system prompt",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": TEN_WORDS}]}],
    }));
    let plain_resp_tokens = plain_resp.estimated_input_tokens(None);
    for extra_part in [
        json!({"type": "input_image", "image_url": "https://example.com/a.png"}),
        json!({"type": "input_image", "file_id": "file_img_1", "detail": "high"}),
        json!({"type": "input_file", "file_id": "file_doc_1"}),
        json!({"type": "input_file", "filename": "a.pdf", "file_data": "JVBERi0xLjQ="}),
    ] {
        let req = request::<ResponsesRequest>(json!({
            "model": "m",
            "instructions": "system prompt",
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": TEN_WORDS},
                extra_part
            ]}],
        }));
        same(&req);
        assert_eq!(
            req.estimated_input_tokens(Some(&req.routing_text())),
            plain_resp_tokens
        );
    }
    for extra_item in [
        json!({
            "type": "computer_call_output",
            "call_id": "comp_1",
            "output": {"type": "computer_screenshot", "image_url": "https://example.com/shot.png"}
        }),
        json!({
            "type": "image_generation_call",
            "id": "ig_1",
            "status": "completed",
            "result": "iVBORw0KGgo="
        }),
        json!({"type": "image_generation_call", "id": "ig_ref"}),
        json!({
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [{"type": "input_image", "image_url": "https://example.com/tool.png"}]
        }),
        json!({
            "type": "function_call_output",
            "call_id": "call_2",
            "output": [{"type": "input_file", "file_url": "https://example.com/tool.pdf"}]
        }),
        json!({
            "type": "custom_tool_call_output",
            "call_id": "call_3",
            "output": [{"type": "input_image", "file_id": "file_custom_img"}]
        }),
        json!({
            "type": "custom_tool_call_output",
            "call_id": "call_4",
            "output": [{"type": "input_file", "file_id": "file_custom_doc"}]
        }),
    ] {
        let req = request::<ResponsesRequest>(json!({
            "model": "m",
            "instructions": "system prompt",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": TEN_WORDS}]},
                extra_item
            ],
        }));
        same(&req);
        assert_eq!(
            req.estimated_input_tokens(Some(&req.routing_text())),
            plain_resp_tokens
        );
    }
    for prompt_var in [
        json!({"type": "input_image", "image_url": "https://example.com/prompt.png"}),
        json!({"type": "input_file", "file_id": "file_prompt_1"}),
    ] {
        let req = request::<ResponsesRequest>(json!({
            "model": "m",
            "instructions": "system prompt",
            "prompt": {"id": "pmpt_1", "variables": {"attachment": prompt_var}},
            "input": [{"role": "user", "content": [{"type": "input_text", "text": TEN_WORDS}]}],
        }));
        same(&req);
        assert_eq!(
            req.estimated_input_tokens(Some(&req.routing_text())),
            plain_resp_tokens
        );
    }
    let fn_text_only = request::<ResponsesRequest>(json!({
        "model": "m",
        "input": [
            {"type": "message", "id": "m1", "role": "user", "content": [
                {"type": "input_text", "text": TEN_WORDS}
            ]},
            {"type": "reasoning", "id": "r1", "summary": [], "content": [
                {"type": "reasoning_text", "text": "think aloud"}
            ]},
            {"type": "agent_message", "author": "a", "recipient": "b", "content": [
                {"type": "input_text", "text": "subtask text"}
            ]},
            {"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_text", "text": "tool reply"}
            ]},
            {"type": "custom_tool_call_output", "call_id": "c2", "output": [
                {"type": "input_text", "text": "custom reply"}
            ]}
        ],
    }));
    let fn_with_media = request::<ResponsesRequest>(json!({
        "model": "m",
        "input": [
            {"type": "message", "id": "m1", "role": "user", "content": [
                {"type": "input_text", "text": TEN_WORDS},
                {"type": "input_image", "image_url": "https://example.com/m.png"}
            ]},
            {"type": "reasoning", "id": "r1", "summary": [], "content": [
                {"type": "reasoning_text", "text": "think aloud"}
            ]},
            {"type": "agent_message", "author": "a", "recipient": "b", "content": [
                {"type": "input_text", "text": "subtask text"}
            ]},
            {"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_text", "text": "tool reply"},
                {"type": "input_image", "image_url": "https://example.com/f.png"}
            ]},
            {"type": "custom_tool_call_output", "call_id": "c2", "output": [
                {"type": "input_text", "text": "custom reply"},
                {"type": "input_file", "file_id": "file_c2"}
            ]}
        ],
    }));
    same(&fn_with_media);
    // 10 message words + 2 reasoning + 2 agent + 2 fn_output + 2 custom_output
    // = 18 words -> ceil(18 * 1.3) = 24 tokens.
    assert_eq!(fn_text_only.estimated_input_tokens(None), 24);
    assert_eq!(
        fn_with_media.estimated_input_tokens(Some(&fn_with_media.routing_text())),
        24
    );
    assert_eq!(fn_with_media.estimated_input_tokens(None), 24);
    same(&request::<CreateMessageRequest>(json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": TEN_WORDS}],
    })));
    let plain_msg = request::<CreateMessageRequest>(json!({
        "model": "m",
        "max_tokens": 8,
        "system": [{"type": "text", "text": "system prompt"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": TEN_WORDS}]}],
    }));
    let plain_msg_tokens = plain_msg.estimated_input_tokens(None);
    for extra_block in [
        json!({"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}),
        json!({"type": "document", "source": {"type": "text", "data": "doc body"}}),
        json!({"type": "container_upload", "file_id": "file_1"}),
        json!({
            "type": "mcp_tool_result",
            "tool_use_id": "mcptoolu_1",
            "content": [{"type": "image", "source": {"type": "url", "url": "https://example.com/m.png"}}]
        }),
        json!({
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {
                "type": "web_fetch_result",
                "url": "https://example.com",
                "content": {"type": "document", "source": {"type": "text", "data": "page"}}
            }
        }),
    ] {
        let req = request::<CreateMessageRequest>(json!({
            "model": "m",
            "max_tokens": 8,
            "system": [{"type": "text", "text": "system prompt"}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": TEN_WORDS},
                extra_block
            ]}],
        }));
        same(&req);
        assert_eq!(
            req.estimated_input_tokens(Some(&req.routing_text())),
            plain_msg_tokens
        );
    }
    for nested_media in [
        json!({"type": "image", "source": {"type": "url", "url": "https://example.com/b.png"}}),
        json!({"type": "document", "source": {"type": "file", "file_id": "file_2"}}),
    ] {
        same(&request::<CreateMessageRequest>(json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "fetch", "input": {"k": "v"}}
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": TEN_WORDS},
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "text", "text": "tool reply"},
                        nested_media
                    ]}
                ]}
            ],
        })));
    }
    for block in [
        json!({"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}),
        json!({"type": "document", "source": {"type": "text", "data": "doc body"}}),
    ] {
        same(&request::<CountMessageTokensRequest>(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": TEN_WORDS},
                block
            ]}],
        })));
    }
}

/// A call's arguments count the words of the value they parse to: a key
/// the object repeats once, with its last value. Arguments that do not parse
/// count their runs.
#[test]
fn call_arguments_count_the_words_of_the_value_they_parse_to() {
    for arguments in [
        r#"{"city":"Paris","days":3,"units":"metric"}"#,
        r#"{"city":"Paris","days":3,"city":"Lyon and Nice"}"#,
        r#"{"a":{"b":1,"b":[1,2,3]},"a":"x y"}"#,
        r#"{"city":1,"city":"two words"}"#,
        r#"{"x":1,"$serde_json::private::RawValue":"[1, 2]"}"#,
        r#"[true, null, -1.5e3, "a,b", {}]"#,
        r#""tab\tsplit""#,
    ] {
        let value: Value = serde_json::from_str(arguments).unwrap();
        assert_eq!(argument_words(arguments), json_words(&value), "{arguments}");
    }
    // An object key and its string value are counted as written. JSON inside
    // the string contributes its words just like any other argument string.
    assert_eq!(
        argument_words(r#"{"$serde_json::private::RawValue":"[1, \"two words\"]"}"#),
        4
    );
    assert_eq!(
        argument_words(r#"{"$serde_json::private::RawValue":"[1]","b":2}"#),
        4
    );
    for (arguments, runs) in [
        (r#"{"city":"Paris","days":3,"uni"#, 5),
        (r#"{"a":1e400}"#, 2),
        ("", 0),
    ] {
        assert!(
            serde_json::from_str::<Value>(arguments).is_err(),
            "{arguments}"
        );
        assert_eq!(argument_words(arguments), runs, "{arguments}");
    }
}

#[test]
fn call_argument_depth_counts_containers_and_leaves_strings_literal() {
    let wrap =
        |arrays: usize, value: &str| format!("{}{value}{}", "[".repeat(arrays), "]".repeat(arrays));
    // At 127 actual containers the key and its single-word string count once
    // each, even when the string itself looks like deeply nested JSON.
    let quoted = json!({"$serde_json::private::RawValue": wrap(DEPTH_LIMIT, "0")}).to_string();
    let under = wrap(DEPTH_LIMIT - 2, &quoted);
    assert_eq!(json_text_words(&under).unwrap(), 2);
    assert_eq!(argument_words(&under), 2);

    // A real object at depth 128 crosses the limit. The fallback counts both
    // occurrences of the key, whereas a parsed object would keep the last.
    let at_limit = wrap(DEPTH_LIMIT - 1, r#"{"k":1,"k":2}"#);
    assert!(json_text_words(&at_limit).is_err());
    assert_eq!(argument_words(&at_limit), 4);
}

/// The words of a call's arguments are counted as the parser reads them,
/// without the strings, lists and maps of a parsed value.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn call_arguments_are_counted_without_building_their_value() {
    use std::hint::black_box;

    use crate::routers::grpc::testing::bytes_allocated_during;

    let arguments = json!({
        "path": "src/main.rs",
        "content": "one two three four ".repeat(100),
        "options": {"create": true, "mode": "overwrite", "tags": ["a", "b"]},
    })
    .to_string();
    let parsed = bytes_allocated_during(|| {
        black_box(serde_json::from_str::<Value>(black_box(&arguments)).unwrap());
    });
    let counted = bytes_allocated_during(|| {
        black_box(argument_words(black_box(&arguments)));
    });
    assert!(
        counted * 4 < parsed,
        "{counted} bytes allocated to count against {parsed} to parse"
    );
}
