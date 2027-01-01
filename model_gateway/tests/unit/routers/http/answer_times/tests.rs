use super::{states_failure, AnswerTimes};

const CHAT: &str = "/v1/chat/completions";
const ROLE: &str = r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}"#;
const TEXT: &str = r#"{"choices":[{"index":0,"delta":{"content":"a"}}]}"#;
const EMPTY: &str = r#"{"choices":[{"index":0,"delta":{}}]}"#;
const CALL: &str =
    r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]}}]}"#;

/// The place of the event that is taken for the first token, from 0.
fn first_token_at(route: &str, hides_first_token: bool, events: &[&str]) -> Option<usize> {
    let shown = |read: usize| {
        let mut times = AnswerTimes::sent_now(route, hides_first_token).expect("a timed route");
        for event in &events[..read] {
            times.read(format!("data: {event}\n\n").as_bytes());
        }
        let (first, whole) = times.ended().expect("no error of the worker's");
        assert!(first.is_none_or(|first| first <= whole));
        first.is_some()
    };
    let at = (1..=events.len()).find(|&read| shown(read));
    assert_eq!(shown(events.len()), at.is_some(), "a first token stays one");
    at.map(|read| read - 1)
}

#[test]
fn the_first_text_of_each_route_is_its_first_token() {
    let completion = [
        r#"{"choices":[{"text":""}]}"#,
        r#"{"choices":[{"text":"a"}]}"#,
    ];
    let reasoning = r#"{"choices":[{"delta":{"content":null,"reasoning":"a"}}]}"#;
    let reasoning_content = r#"{"choices":[{"delta":{"reasoning_content":"a"}}]}"#;
    let ids = [
        r#"{"output_ids":[],"meta_info":{}}"#,
        r#"{"output_ids":[5]}"#,
    ];
    let cases: [(&str, &[&str], usize); 7] = [
        (CHAT, &[ROLE, TEXT, TEXT], 1),
        (CHAT, &[ROLE, EMPTY, reasoning, TEXT], 2),
        (CHAT, &[ROLE, reasoning_content, TEXT], 1),
        (CHAT, &[ROLE, TEXT, CALL], 1),
        ("/v1/completions", &completion, 1),
        ("/generate", &[r#"{"text":""}"#, r#"{"text":"a"}"#], 1),
        ("/generate", &ids, 1),
    ];
    for (route, events, at) in cases {
        assert_eq!(
            first_token_at(route, false, events),
            Some(at),
            "{route} {events:?}"
        );
    }
}

#[test]
fn no_first_token_is_taken_where_the_worker_may_have_held_it_back() {
    let message = r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"a"}}"#;
    let mut late = vec![EMPTY; 16];
    late.push(TEXT);
    let mut late_behind_no_data = vec![""; 16];
    late_behind_no_data.push(TEXT);
    let cases: [(&str, bool, &[&str]); 8] = [
        (CHAT, false, &late_behind_no_data),
        (CHAT, false, &[ROLE, "[DONE]", TEXT]),
        (CHAT, false, &[ROLE, CALL, TEXT]),
        (CHAT, true, &[ROLE, TEXT]),
        (CHAT, false, &late),
        (CHAT, false, &[ROLE, "{not json", TEXT]),
        (CHAT, false, &[ROLE, "[DONE]"]),
        ("/v1/messages", false, &[message, message]),
    ];
    for (route, hides_first_token, events) in cases {
        let at = first_token_at(route, hides_first_token, events);
        assert_eq!(at, None, "{route} {hides_first_token} {events:?}");
    }
    for late in [late, late_behind_no_data] {
        assert_eq!(first_token_at(CHAT, false, &late[1..]), Some(15));
    }
}

#[test]
fn a_first_token_is_found_wherever_the_chunks_and_lines_part() {
    let (head, tail) = TEXT.split_at(TEXT.find("\"delta\"").expect("a delta"));
    let events = format!(
        ": keep-alive {TEXT}\n\ndata:\n\nevent: x\ndata:{ROLE}\n\n\
         data: {head}\ndata: {tail}\n\ndata: {CALL}\n\n"
    );
    for line_end in ["\n", "\r", "\r\n"] {
        let text = events.replace('\n', line_end);
        let whole = text.rfind("data: ").expect("the call");
        for size in [1, 7, text.len()] {
            for (until, shows) in [(whole - line_end.len(), false), (whole, true)] {
                let mut times = AnswerTimes::sent_now(CHAT, false).expect("a timed route");
                for chunk in text.as_bytes()[..until].chunks(size) {
                    times.read(chunk);
                }
                assert_eq!(times.events.is_none(), shows, "the buffer goes");
                let (first, _) = times.ended().expect("no failure of the worker's");
                assert_eq!(first.is_some(), shows, "{line_end:?} {size} {until}");
            }
        }
    }
}

#[test]
fn events_that_are_small_on_their_own_are_read_however_many_arrive_at_once() {
    let long = TEXT.replace("\"a\"", &format!("\"{}\"", "a".repeat((1 << 20) - 100)));
    let wide = EMPTY.replace(
        "{}",
        &format!("{{\"content\":null{}}}", " ".repeat(600_000)),
    );
    for events in [
        format!("data: {long}\n\ndata: [DONE]\n\n{}", " ".repeat(100)),
        format!("data: {wide}\n\ndata: {wide}\n\ndata: {TEXT}\n\n"),
    ] {
        assert!(events.len() > 1 << 20);
        let mut times = AnswerTimes::sent_now(CHAT, false).expect("a timed route");
        times.read(events.as_bytes());
        let (first, _) = times.ended().expect("no failure of the worker's");
        assert!(first.is_some());
    }
}

#[test]
fn a_block_without_data_is_no_event_and_costs_none() {
    let mut times = AnswerTimes::sent_now(CHAT, false).expect("a timed route");
    for _ in 0..20 {
        times.read(b": keep-alive\n\nevent: ping\n\nid: 7\n\n");
    }
    times.read(format!("data: {TEXT}\n\n").as_bytes());
    let (first, _) = times.ended().expect("no failure of the worker's");
    assert!(first.is_some());
}

#[test]
fn an_event_without_its_blank_line_shows_no_first_token() {
    let mut times = AnswerTimes::sent_now(CHAT, false).expect("a timed route");
    times.read(format!("data: {TEXT}\n").as_bytes());
    let (first, _) = times.ended().expect("no failure of the worker's");
    assert_eq!(first, None);
}

#[test]
fn an_event_over_the_limit_ends_the_search_wherever_the_chunks_part() {
    let long = TEXT.replace("\"a\"", &format!("\"{}\"", "a".repeat(1 << 20)));
    let events = format!("data: {long}\n\ndata: {TEXT}\n\n");
    for size in [events.len(), long.len() - 1, 1 << 14] {
        let mut times = AnswerTimes::sent_now(CHAT, false).expect("a timed route");
        for chunk in events.as_bytes().chunks(size) {
            times.read(chunk);
        }
        assert!(times.events.is_none(), "the buffer goes");
        let (first, _) = times.ended().expect("no failure of the worker's");
        assert_eq!(first, None, "{size}");
    }
}

#[test]
fn a_failure_in_the_place_of_the_first_token_gives_no_times() {
    for failure in [
        r#"{"error":{"message":"out of memory","code":500}}"#,
        r#"{"object":"error","message":"out of memory"}"#,
        r#"{"type":"error","message":"out of memory"}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"error"}]}"#,
        r#"{"choices":[{"text":"a","finish_reason":"abort"}]}"#,
        r#"{"choices":[{"delta":{"content":"a"}},{"delta":{},"finish_reason":"failed"}]}"#,
        r#"{"text":"","meta_info":{"finish_reason":"abort"}}"#,
        r#"{"text":"a","meta_info":{"finish_reason":{"type":"abort","message":"cancelled"}}}"#,
    ] {
        for route in [CHAT, "/v1/messages"] {
            let mut times = AnswerTimes::sent_now(route, false).expect("a timed route");
            times.read(format!("data: {ROLE}\n\ndata: {failure}\n\n").as_bytes());
            assert_eq!(times.ended(), None, "{route} {failure}");
        }
    }
    let good = r#"{"error":null,"choices":[{"text":"error","finish_reason":"stop"}]}"#;
    assert_eq!(first_token_at(CHAT, false, &[ROLE, good]), Some(1));
}

#[test]
fn a_failure_with_letters_written_as_escapes_is_one() {
    for failure in [
        r#"{"object":"\u0065rror"}"#,
        r#"{"type":"er\u0072or","message":"out of memory"}"#,
        r#"{"\u0065rror":{"message":"out of memory"}}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"\u0061bor\u0074"}]}"#,
        r#"{"text":"","meta_info":{"finish_reason":{"type":"fai\u006Ced"}}}"#,
    ] {
        assert!(states_failure(failure.as_bytes()), "collected: {failure}");
        let mut times = AnswerTimes::sent_now(CHAT, false).expect("a timed route");
        times.read(format!("data: {ROLE}\n\ndata: {failure}\n\n").as_bytes());
        assert_eq!(times.ended(), None, "streamed: {failure}");
    }
    let good = r#"{"choices":[{"text":"\u0065rror \u00e9","finish_reason":"stop"}]}"#;
    assert!(!states_failure(good.as_bytes()));
    assert_eq!(first_token_at(CHAT, false, &[ROLE, good]), Some(1));
}

#[test]
fn a_failure_is_read_behind_all_that_does_not_end_the_search() {
    const MESSAGES: &str = "/v1/messages";
    let delta = |text: &str| format!("data: {{\"delta\":{{\"text\":\"{text}\"}}}}\n\n");
    let prompt = format!("data: {TEXT}\n\n");
    let error = "data: {\"error\":{\"message\":\"out of memory\"}}\n\n";
    let named = "event: error\ndata: {}\n\n";
    for (route, hides_first_token, ahead, failure) in [
        (MESSAGES, false, delta(""), error),
        (MESSAGES, false, delta("a").repeat(15), error),
        (MESSAGES, false, String::new(), named),
        ("/v1/completions", true, prompt, error),
        (
            "/v1/completions",
            true,
            "data: {not json\n\n".to_owned(),
            error,
        ),
        (CHAT, false, "data:\n\n".to_owned(), error),
        (CHAT, false, "event: ping\n\n: a\n\n".to_owned(), error),
    ] {
        let mut times = AnswerTimes::sent_now(route, hides_first_token).expect("a timed route");
        times.read(ahead.as_bytes());
        times.read(failure.as_bytes());
        assert_eq!(times.ended(), None, "{route} {ahead:?} {failure:?}");
    }
}

#[test]
fn a_failure_behind_the_end_of_the_search_is_not_read() {
    let sixteen = format!("data: {TEXT}\n\n").repeat(16);
    for (route, hides_first_token, ahead) in [
        (CHAT, false, format!("data: {TEXT}\n\n")),
        (CHAT, false, format!("data: {CALL}\n\n")),
        (CHAT, false, "data: {not json\n\n".to_owned()),
        (CHAT, true, sixteen.clone()),
        ("/v1/messages", false, sixteen),
    ] {
        let mut times = AnswerTimes::sent_now(route, hides_first_token).expect("a timed route");
        times.read(ahead.as_bytes());
        times.read(b"data: {\"error\":{\"message\":\"out of memory\"}}\n\n");
        assert!(times.ended().is_some(), "{route} {ahead:?}");
    }
}

#[test]
fn an_answer_nobody_read_has_its_whole_time_alone() {
    let times = AnswerTimes::sent_now(CHAT, false).expect("a timed route");
    let (first, _) = times.ended().expect("an answer");
    assert_eq!(first, None);
    for route in [
        "/v1/responses",
        "/v1/embeddings",
        "/v1/decisions",
        "/v1/rerank",
    ] {
        assert!(AnswerTimes::sent_now(route, false).is_none(), "{route}");
    }
}

/// Materializing reference parse that `states_failure` must agree with.
fn reference_states_failure(answer: &[u8]) -> bool {
    use memchr::memmem;
    use serde::Deserialize;
    use serde_json::Value;

    #[derive(Default, Deserialize)]
    #[serde(default)]
    struct RefSaid {
        error: Value,
        object: Value,
        r#type: Value,
        finish_reason: Value,
        meta_info: Option<Box<RefSaid>>,
        choices: Option<Vec<RefSaid>>,
    }

    impl RefSaid {
        fn fails(&self) -> bool {
            let holds = |m: &Value| {
                !m.is_null() && *m != "" && m.as_array().is_none_or(|items| !items.is_empty())
            };
            let reason = &self.finish_reason;
            let reason = reason.as_str().or_else(|| reason["type"].as_str());
            matches!(reason, Some("error" | "abort" | "failed"))
                || self.object == "error"
                || self.r#type == "error"
                || holds(&self.error)
                || self.meta_info.iter().any(|info| info.fails())
                || self.choices.iter().flatten().any(Self::fails)
        }
    }

    let marks = ["\"error\"", "\"abort\"", "\"failed\"", "\\u006", "\\u007"];
    let marked = |mark: &str| memmem::find(answer, mark.as_bytes()).is_some();
    if !marks.into_iter().any(marked) {
        return false;
    }
    let batch = serde_json::from_slice::<Vec<RefSaid>>(answer);
    let said = batch.or_else(|_| serde_json::from_slice(answer).map(|one| vec![one]));
    said.map_or(true, |said| said.iter().any(RefSaid::fails))
}

#[test]
fn states_failure_matches_reference_across_corpus() {
    let long = "a".repeat(100_000);
    let deep_ok_meta = format!(
        "{}{{\"text\":\"error\"}}{}",
        "{\"meta_info\":".repeat(48),
        "}".repeat(48)
    );
    let deep_fail_meta = format!(
        "{}{{\"error\":\"boom\"}}{}",
        "{\"meta_info\":".repeat(48),
        "}".repeat(48)
    );
    let deep_ok_choices = format!(
        "{}{{\"text\":\"error\"}}{}",
        "{\"choices\":[".repeat(32),
        "]}".repeat(32)
    );
    let deep_fail_choices = format!(
        "{}{{\"finish_reason\":\"abort\"}}{}",
        "{\"choices\":[".repeat(32),
        "]}".repeat(32)
    );
    let too_deep = format!(
        "{}{{\"text\":\"error\"}}{}",
        "{\"meta_info\":".repeat(200),
        "}".repeat(200)
    );
    let deep_arr = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let long_ok_val = format!(r#"{{"text":"{long}","note":"error","finish_reason":"stop"}}"#);
    let long_err_val = format!(r#"{{"error":"{long}"}}"#);
    let long_key = format!(r#"{{"{long}":"error","finish_reason":"stop"}}"#);
    let long_obj = format!(r#"{{"object":"{long}","text":"error"}}"#);
    let long_reason = format!(r#"{{"finish_reason":"{long}","text":"error"}}"#);
    let cut_source =
        r#"{"choices":[{"text":"error","meta_info":{"finish_reason":{"type":"abort"}}}]}"#;

    let mut cases: Vec<String> = [
        // Unmarked (fast path: valid and malformed)
        r#"{"choices":[{"message":{"content":"hello"},"finish_reason":"stop"}]}"#,
        "{}",
        "[]",
        "not json without mark",
        // Single objects: every error JSON type (falsy vs truthy)
        r#"{"error":null}"#,
        r#"{"error":""}"#,
        r#"{"error":[]}"#,
        r#"{"error":[null]}"#,
        r#"{"error":[1]}"#,
        r#"{"error":{}}"#,
        r#"{"error":{"message":"oom","code":500}}"#,
        r#"{"error":false}"#,
        r#"{"error":true}"#,
        r#"{"error":0}"#,
        r#"{"error":-1}"#,
        r#"{"error":1.5}"#,
        r#"{"error":"boom"}"#,
        // object / type
        r#"{"object":"error"}"#,
        r#"{"object":"chat.completion","text":"error"}"#,
        r#"{"type":"error"}"#,
        r#"{"type":"message","text":"error"}"#,
        // finish_reason strings and objects
        r#"{"finish_reason":"error"}"#,
        r#"{"finish_reason":"abort"}"#,
        r#"{"finish_reason":"failed"}"#,
        r#"{"finish_reason":"stop","text":"error"}"#,
        r#"{"finish_reason":{"type":"error"}}"#,
        r#"{"finish_reason":{"type":"abort","message":"cancelled"}}"#,
        r#"{"finish_reason":{"type":"failed"}}"#,
        r#"{"finish_reason":{"type":"stop","message":"error"}}"#,
        r#"{"finish_reason":{"message":"error"}}"#,
        // Batch arrays
        r#"[{"text":"error"},{}]"#,
        r#"[{},{"error":"x"}]"#,
        r#"[{},{"choices":[{"finish_reason":"failed"}]}]"#,
        r#"[{"meta_info":{"finish_reason":{"type":"abort"}}},{}]"#,
        r#"[{"error":null},{"object":"ok","text":"abort"}]"#,
        // Nested choices and meta_info
        r#"{"choices":null,"text":"error"}"#,
        r#"{"choices":[],"text":"error"}"#,
        r#"{"meta_info":null,"text":"error"}"#,
        r#"{"meta_info":{},"text":"error"}"#,
        r#"{"choices":[{"meta_info":{"error":"x"}}]}"#,
        r#"{"meta_info":{"choices":[{"finish_reason":"error"}]}}"#,
        r#"{"choices":[{"choices":[{"type":"error"}]}]}"#,
        // Escapes in keys and values
        r#"{"\u0065rror":"x"}"#,
        r#"{"\u0065rror":null}"#,
        r#"{"object":"\u0065rror"}"#,
        r#"{"type":"er\u0072or"}"#,
        r#"{"\u0066inish_reason":"\u0061bor\u0074"}"#,
        r#"{"finish_reason":{"\u0074ype":"fai\u006Ced"}}"#,
        r#"{"choices":[{"text":"\u0065rror \u00e9","finish_reason":"stop"}]}"#,
        // Duplicate keys (known Said keys, unknown keys, duplicate "type" in finish_reason)
        r#"{"error":"x","error":null}"#,
        r#"{"error":null,"error":null}"#,
        r#"{"object":"ok","object":"ok","text":"error"}"#,
        r#"{"type":"ok","type":"ok","text":"error"}"#,
        r#"{"finish_reason":"stop","finish_reason":"stop","text":"error"}"#,
        r#"{"meta_info":{},"meta_info":{},"text":"error"}"#,
        r#"{"choices":[],"choices":[],"text":"error"}"#,
        r#"{"unknown":1,"unknown":2,"text":"error"}"#,
        r#"{"finish_reason":{"type":"error","type":"stop"}}"#,
        r#"{"finish_reason":{"type":"stop","type":"error"}}"#,
        r#"{"finish_reason":{"other":1,"other":2,"type":"stop","note":"error"}}"#,
        // Non-string types where strings are expected
        r#"{"object":123,"text":"error"}"#,
        r#"{"object":true,"text":"error"}"#,
        r#"{"object":[],"text":"error"}"#,
        r#"{"object":{},"text":"error"}"#,
        r#"{"type":0,"text":"error"}"#,
        r#"{"type":[1,2],"text":"error"}"#,
        r#"{"type":{"a":1},"text":"error"}"#,
        r#"{"finish_reason":42,"text":"error"}"#,
        r#"{"finish_reason":true,"text":"error"}"#,
        r#"{"finish_reason":[],"text":"error"}"#,
        r#"{"finish_reason":{"type":123},"text":"error"}"#,
        r#"{"finish_reason":{"type":[]},"text":"error"}"#,
        r#"{"finish_reason":{"type":{}},"text":"error"}"#,
        r#"{"finish_reason":{"type":null},"text":"error"}"#,
        r#"{"object":{"type":"error"},"text":"x"}"#,
        r#"{"type":{"type":"error"}}"#,
        r#"{"finish_reason":{"type":{"type":"abort"}}}"#,
        r#"{"choices":[{"delta":{"content":"error"},"finish_reason":null}]}"#,
        r#"{"message":{"type":"error","error":"x"},"text":"abort"}"#,
        // Error field whitespace empty array (all four JSON whitespace bytes via escapes)
        "{\"error\":[ \t\r\n ]}",
        // Out-of-range numbers, bad escapes, lone surrogates, and duplicate keys across skip sites
        r#"{"error":null,"finish_reason":{"type":"stop","detail":1e400}}"#,
        r#"{"finish_reason":{"message":1e400},"text":"error"}"#,
        r#"{"finish_reason":[1e400],"text":"error"}"#,
        r#"{"finish_reason":{"type":[1e400]},"text":"error"}"#,
        r#"{"object":[1e400],"text":"error"}"#,
        r#"{"object":{"k":1e400},"text":"error"}"#,
        r#"{"type":[1e400],"text":"error"}"#,
        r#"{"type":{"k":1e400},"text":"error"}"#,
        r#"{"error":1e400}"#,
        r#"{"error":[1e400]}"#,
        r#"{"other":1e400,"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\ud800"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"\x"},"text":"error"}"#,
        r#"{"object":["\ud800"],"text":"error"}"#,
        r#"{"object":{"\ud800":1},"text":"error"}"#,
        r#"{"type":"\ud800","text":"error"}"#,
        r#"{"error":"\ud800"}"#,
        r#"{"other":"\ud800","text":"error"}"#,
        r#"{"other":"\x","text":"error"}"#,
        r#"{"object":{"k":1,"k":2},"text":"error"}"#,
        r#"{"type":{"k":1,"k":2},"text":"error"}"#,
        r#"{"finish_reason":{"type":{"k":1,"k":2}},"text":"error"}"#,
        // Private RawValue sentinel under checked fields (invalid/extra) and non-first/top-level (both false)
        r#"{"object":{"$serde_json::private::RawValue":"1e400"},"text":"error"}"#,
        r#"{"object":{"$serde_json::private::RawValue":"not-json"},"text":"error"}"#,
        r#"{"object":{"$serde_json::private::RawValue":123},"text":"error"}"#,
        r#"{"object":{"$serde_json::private::RawValue":"null","extra":1},"text":"error"}"#,
        r#"{"object":{"a":1,"$serde_json::private::RawValue":"\"error\""},"text":"error"}"#,
        r#"{"$serde_json::private::RawValue":"x","text":"error"}"#,
        // Malformed / wrong-shape marked bodies (must fail closed)
        r#""error""#,
        r#"["error"]"#,
        r#"[{"text":"error"},null]"#,
        r#"[{"text":"error"},1]"#,
        r#"{"choices":123,"text":"error"}"#,
        r#"{"choices":{},"text":"error"}"#,
        r#"{"choices":"error"}"#,
        r#"{"choices":[null],"text":"error"}"#,
        r#"{"choices":[1],"text":"error"}"#,
        r#"{"meta_info":123,"text":"error"}"#,
        r#"{"meta_info":"error"}"#,
        r#"{"meta_info":true,"text":"error"}"#,
        r#"{"text":"error"} trailing"#,
        r#"[{"text":"error"}] trailing"#,
        r#"{"text":"error","bad":@}"#,
        r#"{"text":"error""#,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    // Recursion-depth boundary around empty `error` arrays (125 wrappers fits; 126 hits depth 128).
    let wrap_meta =
        |n: usize, leaf: &str| format!("{}{leaf}{}", "{\"meta_info\":".repeat(n), "}".repeat(n));
    cases.extend([
        deep_ok_meta,
        deep_fail_meta,
        deep_ok_choices,
        deep_fail_choices,
        too_deep,
        wrap_meta(125, r#"{"error":[]}"#),
        wrap_meta(126, r#"{"error":[]}"#),
        wrap_meta(126, r#"{"error":[ ]}"#),
        format!("[{}]", wrap_meta(125, r#"{"error":[]}"#)),
        format!(
            "{}{{\"error\":[]}}{}",
            "{\"choices\":[".repeat(63),
            "]}".repeat(63)
        ),
        format!(
            "[{}{}{{\"error\":[]}}{}{}]",
            "{\"choices\":[".repeat(31),
            "{\"meta_info\":".repeat(63),
            "}".repeat(63),
            "]}".repeat(31)
        ),
        format!(r#"{{"type":{deep_arr},"text":"error"}}"#),
        format!(r#"{{"object":{deep_arr},"text":"error"}}"#),
        format!(r#"{{"finish_reason":{{"detail":{deep_arr}}},"text":"error"}}"#),
        format!(r#"{{"error":{deep_arr}}}"#),
        format!(r#"{{"other":{deep_arr},"text":"error"}}"#),
        long_ok_val,
        long_err_val,
        long_key,
        long_obj,
        long_reason,
    ]);
    // Every cut point across a marked nested ASCII body.
    for cut in 1..cut_source.len() {
        cases.push(cut_source[..cut].to_owned());
    }

    let mut byte_cases: Vec<Vec<u8>> = cases.into_iter().map(String::into_bytes).collect();
    // Invalid UTF-8 bytes inside skipped and checked string values across each site.
    byte_cases.extend([
        b"{\"object\":[\"\xff\"],\"text\":\"error\"}".to_vec(),
        b"{\"type\":{\"k\":\"\xff\"},\"text\":\"error\"}".to_vec(),
        b"{\"finish_reason\":{\"type\":\"stop\",\"detail\":\"\xff\"},\"text\":\"error\"}".to_vec(),
        b"{\"error\":\"\xff\"}".to_vec(),
        b"{\"other\":\"\xff\",\"text\":\"error\"}".to_vec(),
    ]);

    // Marked private `RawValue` sentinel fixtures under checked fields: both sides enter the parser
    // and return `true` (removing the sentinel guard fails all six).
    let sentinel_cases = [
        r#"{"object":{"$serde_json::private::RawValue":"\"error\""},"text":"error"}"#,
        r#"{"object":{"\u0024serde_json::private::RawValue":"\"error\""},"text":"error"}"#,
        r#"{"type":{"$serde_json::private::RawValue":"\"error\""},"text":"error"}"#,
        r#"{"finish_reason":{"$serde_json::private::RawValue":"\"abort\""},"text":"error"}"#,
        r#"{"finish_reason":{"$serde_json::private::RawValue":"{\"type\":\"error\"}"},"text":"error"}"#,
        r#"{"finish_reason":{"type":{"$serde_json::private::RawValue":"\"abort\""}},"text":"error"}"#,
    ];
    let sentinel_missed: Vec<&str> = sentinel_cases
        .into_iter()
        .filter(|body| {
            assert!(reference_states_failure(body.as_bytes()), "ref: {body}");
            !states_failure(body.as_bytes())
        })
        .collect();
    assert!(
        sentinel_missed.is_empty(),
        "sentinel guard missed {} of 6 fixtures: {sentinel_missed:#?}",
        sentinel_missed.len()
    );

    for (idx, body) in byte_cases.iter().enumerate() {
        let got = states_failure(body);
        let expected = reference_states_failure(body);
        let preview = String::from_utf8_lossy(&body[..body.len().min(120)]);
        assert_eq!(
            got,
            expected,
            "case {idx} disagreed (len={}): {preview}",
            body.len()
        );
    }

    // Fail-closed disagreements: positional arrays accepted as tuple fields by the derive, and
    // private `RawValue` sentinel maps wrapping benign values (never sent on HTTP JSON wires).
    for body in [
        r#"[{"text":"error"},[]]"#,
        r#"{"meta_info":[],"text":"error"}"#,
        r#"{"choices":[[]],"text":"error"}"#,
        r#"[null,"abort"]"#,
        r#"["","abort"]"#,
        r#"[[],"abort"]"#,
        r#"{"meta_info":[null,"abort"]}"#,
        r#"{"error":{"$serde_json::private::RawValue":"null"}}"#,
        r#"{"error":{"$serde_json::private::RawValue":"\"\""}}"#,
        r#"{"error":{"$serde_json::private::RawValue":"[]"}}"#,
        r#"{"object":{"$serde_json::private::RawValue":"\"ok\""},"text":"error"}"#,
    ] {
        assert!(!reference_states_failure(body.as_bytes()), "{body}");
        assert!(states_failure(body.as_bytes()), "{body}");
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn states_failure_checks_large_batches_and_error_values_within_fixed_allocation() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let mut batch_fail = String::with_capacity(280_000);
    batch_fail.push_str(r#"[{"error":"x"}"#);
    for _ in 0..20_000 {
        batch_fail.push_str(r#",{"index":0}"#);
    }
    batch_fail.push(']');

    let mut batch_ok = String::with_capacity(280_000);
    batch_ok.push_str(r#"[{"choices":[{"text":"error","finish_reason":"stop"}]}"#);
    for _ in 0..20_000 {
        batch_ok.push_str(r#",{"index":0}"#);
    }
    batch_ok.push(']');

    let mut big_error_array = String::with_capacity(110_000);
    big_error_array.push_str(r#"{"error":[0"#);
    for _ in 0..50_000 {
        big_error_array.push_str(",0");
    }
    big_error_array.push_str("]}");

    let mut big_error_object = String::with_capacity(120_000);
    big_error_object.push_str(r#"{"error":{"k0":0"#);
    for i in 1..10_000 {
        use std::fmt::Write as _;
        let _ = write!(big_error_object, r#","k{i}":0"#);
    }
    big_error_object.push_str("}}");

    let nested_error_obj = r#"{"error":{"message":"oom","details":{"code":500}}}"#;
    let nested_error_arr = r#"{"error":[{"message":"oom"}]}"#;
    let deep_error_100k = format!(
        "{{\"error\":{}{}}}",
        "[".repeat(100_000),
        "]".repeat(100_000)
    );
    let big_error_string = format!(r#"{{"error":"{}"}}"#, "a".repeat(128 << 10));
    let big_escaped_unknown_val = format!(
        r#"{{"note":"error","extra":"\n{}"}}"#,
        "a".repeat(128 << 10)
    );
    let big_escaped_error = format!(r#"{{"error":"\n{}"}}"#, "a".repeat(128 << 10));
    let big_end_escaped_error = format!(r#"{{"error":"{}\n"}}"#, "a".repeat(128 << 10));
    let big_multi_escaped_error = format!(
        r#"{{"error":"{}"}}"#,
        format!("{}\\n", "a".repeat(32)).repeat(4_000)
    );
    let big_escaped_detail = format!(
        r#"{{"finish_reason":{{"type":"stop","detail":"\n{}"}},"text":"error"}}"#,
        "a".repeat(128 << 10)
    );
    let big_escaped_key = format!(r#"{{"\n{}":1,"text":"error"}}"#, "a".repeat(128 << 10));
    let three_escaped_fields = format!(
        r#"{{"object":"\n{p}","type":"\n{p}","finish_reason":{{"type":"stop","detail":"\n{p}"}},"text":"error"}}"#,
        p = "a".repeat(128 << 10)
    );

    let mut big_choices = String::with_capacity(280_000);
    big_choices.push_str(r#"{"choices":[{"finish_reason":"abort"}"#);
    for _ in 0..20_000 {
        big_choices.push_str(r#",{"index":0}"#);
    }
    big_choices.push_str("]}");

    // Verify the materializing reference allocates heavily on batches, arrays, and escaped strings.
    assert!(
        bytes_allocated_during(|| assert!(reference_states_failure(batch_fail.as_bytes())))
            > (1 << 20),
        "reference must allocate >1 MiB on 20k batch"
    );
    assert!(
        bytes_allocated_during(|| assert!(reference_states_failure(big_error_array.as_bytes())))
            > (1 << 20),
        "reference must allocate >1 MiB on 50k error array"
    );
    assert!(
        bytes_allocated_during(|| assert!(reference_states_failure(big_escaped_error.as_bytes())))
            > (big_escaped_error.len() as u64) * 2,
        "reference must allocate >2x body on escaped error string"
    );
    assert!(
        bytes_allocated_during(|| {
            assert!(!reference_states_failure(big_escaped_detail.as_bytes()));
        }) > (big_escaped_detail.len() as u64) * 2,
        "reference must allocate >2x body on escaped finish_reason detail"
    );

    // Zero-allocation cases: valid checked containers of any size/depth, unescaped strings, and
    // escaped unknown-key values.
    for (name, body, expected) in [
        ("20k_fail_batch", batch_fail.as_bytes(), true),
        ("20k_ok_batch", batch_ok.as_bytes(), false),
        ("50k_error_array", big_error_array.as_bytes(), true),
        ("10k_error_object", big_error_object.as_bytes(), true),
        ("nested_error_obj", nested_error_obj.as_bytes(), true),
        ("nested_error_arr", nested_error_arr.as_bytes(), true),
        ("128k_error_string", big_error_string.as_bytes(), true),
        (
            "128k_escaped_unknown_val",
            big_escaped_unknown_val.as_bytes(),
            false,
        ),
        ("20k_choices", big_choices.as_bytes(), true),
    ] {
        assert_eq!(states_failure(body), expected, "{name}");
        let allocated = bytes_allocated_during(|| {
            assert_eq!(states_failure(body), expected, "{name}");
        });
        assert_eq!(allocated, 0, "{name}: bytes states_failure allocated");
    }

    // 100k-deep nesting stops at serde_json's depth-128 limit with 0 B heap allocation.
    assert!(states_failure(deep_error_100k.as_bytes()));
    let deep_allocated = bytes_allocated_during(|| {
        assert!(states_failure(deep_error_100k.as_bytes()));
    });
    assert_eq!(
        deep_allocated, 0,
        "deep_error_100k: bytes states_failure allocated"
    );

    let big_2mb_detail = format!(
        r#"{{"finish_reason":{{"type":"stop","detail":"\n\u00e9\uD83D\uDE00{}\u00e9\uD83D\uDE00"}},"text":"error"}}"#,
        "a".repeat(2 << 20)
    );
    let big_2mb_error = format!(r#"{{"error":"{}\n"}}"#, "a".repeat(2 << 20));
    let big_2mb_bad_tail = format!(
        r#"{{"finish_reason":{{"type":"stop","detail":"\n{}\ud800"}},"text":"error"}}"#,
        "a".repeat(2 << 20)
    );

    // Escaped strings in checked fields, discarded details, and keys must validate in O(1) stack
    // space with 0 B heap allocation regardless of escape placement or payload size.
    for (name, body, expected) in [
        ("128k_escaped_error", big_escaped_error.as_bytes(), true),
        (
            "128k_end_escaped_error",
            big_end_escaped_error.as_bytes(),
            true,
        ),
        (
            "128k_multi_escaped_error",
            big_multi_escaped_error.as_bytes(),
            true,
        ),
        ("128k_escaped_detail", big_escaped_detail.as_bytes(), false),
        ("128k_escaped_key", big_escaped_key.as_bytes(), false),
        (
            "three_escaped_fields",
            three_escaped_fields.as_bytes(),
            false,
        ),
        ("2mb_escaped_detail", big_2mb_detail.as_bytes(), false),
        ("2mb_escaped_error", big_2mb_error.as_bytes(), true),
        ("2mb_escaped_bad_tail", big_2mb_bad_tail.as_bytes(), true),
    ] {
        assert_eq!(states_failure(body), expected, "{name}");
        let allocated = bytes_allocated_during(|| {
            assert_eq!(states_failure(body), expected, "{name}");
        });
        assert_eq!(allocated, 0, "{name}: bytes states_failure allocated");
    }

    // Nested unknown fields in marked batches must not allocate per record.
    let build_batch = |first: &str, rest: &str, extra: usize| {
        let mut s = String::with_capacity(first.len() + extra * rest.len() + 2);
        s.push('[');
        s.push_str(first);
        for _ in 0..extra {
            s.push_str(rest);
        }
        s.push(']');
        s
    };
    let logprobs_small = build_batch(
        r#"{"text":"error","meta_info":{"output_token_logprobs":[[0]]}}"#,
        r#",{"meta_info":{"output_token_logprobs":[[0]]}}"#,
        0,
    );
    let logprobs_large = build_batch(
        r#"{"text":"error","meta_info":{"output_token_logprobs":[[0]]}}"#,
        r#",{"meta_info":{"output_token_logprobs":[[0]]}}"#,
        20_000,
    );
    let extra_obj_small = build_batch(
        r#"{"text":"error","extra":{"items":[]}}"#,
        r#",{"extra":{"items":[]}}"#,
        0,
    );
    let extra_obj_large = build_batch(
        r#"{"text":"error","extra":{"items":[]}}"#,
        r#",{"extra":{"items":[]}}"#,
        20_000,
    );
    for (name, small, large) in [
        (
            "nested_logprobs_batch",
            logprobs_small.as_bytes(),
            logprobs_large.as_bytes(),
        ),
        (
            "nested_extra_obj_batch",
            extra_obj_small.as_bytes(),
            extra_obj_large.as_bytes(),
        ),
    ] {
        let small_alloc = bytes_allocated_during(|| assert!(!states_failure(small)));
        let large_alloc = bytes_allocated_during(|| assert!(!states_failure(large)));
        assert_eq!(large_alloc, small_alloc, "{name}: large vs small batch");
        assert_eq!(large_alloc, 0, "{name}: bytes states_failure allocated");
    }

    // Past the 64-frame inline skip stack, overflow storage is reused across records (constant bytes).
    let deep_200 = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let deep_first = format!(r#"{{"text":"error","other":{deep_200}}}"#);
    let deep_rest = format!(r#", {{"other":{deep_200}}}"#);
    let deep_unknown_small = build_batch(&deep_first, &deep_rest, 0);
    let deep_unknown_large = build_batch(&deep_first, &deep_rest, 200);
    let deep_small_alloc = bytes_allocated_during(|| {
        assert!(!states_failure(deep_unknown_small.as_bytes()));
    });
    let deep_large_alloc = bytes_allocated_during(|| {
        assert!(!states_failure(deep_unknown_large.as_bytes()));
    });
    assert_eq!(
        deep_large_alloc, deep_small_alloc,
        "deep_unknown_batch: overflow skip storage must be reused across records"
    );
}

#[test]
fn states_failure_matches_reference_on_escaped_strings_and_fuzz() {
    let pad40 = "a".repeat(40);
    let pad128k = "a".repeat(128 << 10);
    let mut byte_cases: Vec<Vec<u8>> = [
        // Escaped keys and target values (including 30-byte sentinel vs 31-byte non-sentinel).
        r#"{"\u0065rror":"x"}"#,
        r#"{"err\u006fr":"x"}"#,
        r#"{"\u0065rror":"\u0000"}"#,
        r#"{"\u0065rror":"\n"}"#,
        r#"{"\u0065rror":"\uD83D\uDE00"}"#,
        r#"{"\u0066inish_reason":"\u0061bort"}"#,
        r#"{"\u006deta_info":{"\u0065rror":"x"}}"#,
        r#"{"\u0063hoices":[{"\u0066inish_reason":"fai\u006ced"}]}"#,
        r#"{"\u006fbject":"\u0065\u0072\u0072\u006f\u0072"}"#,
        r#"{"\u0074ype":"er\u0072or"}"#,
        r#"{"object":"\u0065rrorx","text":"error"}"#,
        r#"{"object":{"\u0024serde_json::private::RawValue":"\"error\""},"text":"error"}"#,
        r#"{"object":{"\u0024serde_json::private::RawValue!":"\"error\""},"text":"error"}"#,
        r#"{"object":{"$serde_json::private::RawValu\u0065":"\"error\""},"text":"error"}"#,
        // All RFC 8259 simple escapes, BMP escapes, and surrogate pairs (including 30-byte boundary).
        r#"{"finish_reason":{"type":"stop","detail":"\"\\\/\b\f\n\r\t"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u0000\u001f\u007f\u00e9\ud7ff\ue000\uffff"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\uDC00\uD83D\uDE00\uDBFF\uDFFF"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"12345678901234567890123456\uD83D\uDE00"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"1234567890123456789012345678\uD83D\uDE00"},"text":"error"}"#,
        // Invalid escapes, truncated escapes, invalid hex digits (including signed `+`/`-`).
        r#"{"finish_reason":{"type":"stop","detail":"\a"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\0"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\'"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\U0065"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\ "},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u1"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u12"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u123"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u123g"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u+041"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u-041"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\u 041"},"text":"error"}"#,
        "{\"error\":\"\\",
        "{\"\\u0065rror\":\"\\",
        // Lone high and low surrogates in keys and values.
        r#"{"finish_reason":{"type":"stop","detail":"\uD800"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uDBFF"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uDC00"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uDFFF"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800a"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\n"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\\"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\u"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\u123"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\u0041"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\uD800"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\uD800\uDC00"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uD800\uE000"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uDC00\uD800"},"text":"error"}"#,
        r#"{"finish_reason":{"type":"stop","detail":"\uDC00\uDC00"},"text":"error"}"#,
        r#"{"\uD800":1,"text":"error"}"#,
        r#"{"\uDC00":1,"text":"error"}"#,
        // Structural, comma, whitespace, and number edge cases.
        r#"{"error":null,}"#,
        r#"{"choices":[{},],"text":"error"}"#,
        r#"{"error":[,]}"#,
        r#"{,"text":"error"}"#,
        r#"{"text":"error" "a":1}"#,
        r#"{"meta_info":nullx,"text":"error"}"#,
        r#"{"meta_info":null"a","text":"error"}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":1.7976931348623157e308}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":1.7976931348623159e308}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":0e9999999999999}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":1e-9999999999999}}"#,
        r#"{"error":-0}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":00}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":1.}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":1e}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":1e+}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":123"a"}}"#,
        r#"{"error":null,"finish_reason":{"type":"stop","detail":123true}}"#,
        // Nested unknown-field skip parity (valid, malformed, whitespace, and IgnoredAny quirks).
        r#"{"meta_info":{"output_token_logprobs":[[0]]},"text":"error"}"#,
        r#"{"extra":{"items":[]},"text":"error"}"#,
        r#"{"other": { "a" : [ { "b" : 1 } , 2 ] } , "text" : "error" }"#,
        r#"{"other":[{"k":"\uD800","n":1e400}],"text":"error"}"#,
        r#"{"other":[1,],"text":"error"}"#,
        r#"{"other":[[0],],"text":"error"}"#,
        r#"{"other":{"a":1,},"text":"error"}"#,
        r#"{"other":[,],"text":"error"}"#,
        r#"{"other":{,},"text":"error"}"#,
        r#"{"other":{1:2},"text":"error"}"#,
        r#"{"other":[1 2],"text":"error"}"#,
        r#"{"other":{"a":1 "b":2},"text":"error"}"#,
        r#"{"other":[}],"text":"error"}"#,
        r#"{"other":{]},"text":"error"}"#,
        r#"{"other":[1},"text":"error"}"#,
        r#"{"other":{"a":1],"text":"error"}"#,
        r#"{"other":[[0],"text":"error"}"#,
    ]
    .into_iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();

    // Unknown-field container depth across the 64-frame inline/overflow boundary.
    for depth in [63usize, 64, 65, 66, 200] {
        for case in [
            format!(
                r#"{{"other":{}{},"text":"error"}}"#,
                "[".repeat(depth),
                "]".repeat(depth)
            ),
            format!(
                r#"{{"other":{}0{},"text":"error"}}"#,
                r#"{"a":"#.repeat(depth),
                "}".repeat(depth)
            ),
            format!(
                r#"{{"other":{}{{}}{},"text":"error"}}"#,
                "[".repeat(depth),
                "]".repeat(depth)
            ),
            format!(
                r#"{{"other":{}[]{},"text":"error"}}"#,
                r#"{"a":"#.repeat(depth),
                "}".repeat(depth)
            ),
        ] {
            assert!(!states_failure(case.as_bytes()));
            assert!(!reference_states_failure(case.as_bytes()));
            byte_cases.push(case.into_bytes());
        }
    }
    byte_cases.push(b"{\"other\":[{\"\xff\":\"\xff\"}],\"text\":\"error\"}".to_vec());

    // Past-buffer (> 30 B and 128 KiB) malformed tails must still be rejected.
    for pad in [&pad40, &pad128k] {
        for tail in [r"\ud800", r"\udc00", r"\x", r"\u12", r"\u+041"] {
            byte_cases.push(
                format!(
                    r#"{{"finish_reason":{{"type":"stop","detail":"\n{pad}{tail}"}},"text":"error"}}"#
                )
                .into_bytes(),
            );
            byte_cases.push(format!(r#"{{"\n{pad}{tail}":1,"text":"error"}}"#).into_bytes());
        }
    }

    // Every unescaped control byte 0x00..=0x1F is rejected; 0x20 and 0x7F are accepted.
    for b in 0u8..=0x20 {
        let mut v = br#"{"finish_reason":{"type":"stop","detail":"abc"#.to_vec();
        v.push(b);
        v.extend_from_slice(br#""},"text":"error"}"#);
        byte_cases.push(v);
    }
    byte_cases.push(
        b"{\"finish_reason\":{\"type\":\"stop\",\"detail\":\"a\x7fb\"},\"text\":\"error\"}"
            .to_vec(),
    );
    byte_cases.push(b"{\"text\":\"error\"}\x0c".to_vec());
    byte_cases.push(b"{\"text\":\"error\"}\x0b".to_vec());

    // Invalid UTF-8 sequences inside checked values and keys (including truncated before `\` and `"`).
    for bad_utf8 in [
        &b"\x80"[..],
        b"\xc0\xaf",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"\xc3\\n",
        b"\xe2\x82\\n",
        b"\xf0\x9f\x98\\n",
        b"\xc3",
        b"\xff",
    ] {
        let mut val_case = br#"{"finish_reason":{"type":"stop","detail":"\n"#.to_vec();
        val_case.extend_from_slice(pad40.as_bytes());
        val_case.extend_from_slice(bad_utf8);
        val_case.extend_from_slice(br#""},"text":"error"}"#);
        byte_cases.push(val_case);

        let mut key_case = br#"{"\n"#.to_vec();
        key_case.extend_from_slice(pad40.as_bytes());
        key_case.extend_from_slice(bad_utf8);
        key_case.extend_from_slice(br#"":1,"text":"error"}"#);
        byte_cases.push(key_case);
    }

    // Deterministic differential fuzzing across synthesized JSON shapes, escapes, and truncations.
    let keys = [
        r#""error""#,
        r#""\u0065rror""#,
        r#""object""#,
        r#""\u006fbject""#,
        r#""type""#,
        r#""\u0074ype""#,
        r#""finish_reason""#,
        r#""\u0066inish_reason""#,
        r#""meta_info""#,
        r#""choices""#,
        r#""other""#,
        r#""\nlong_escaped_key_past_thirty_bytes_0123456789""#,
    ];
    let vals = [
        "null",
        "true",
        "false",
        "0",
        "-1",
        "1.5",
        "1e400",
        r#""""#,
        r#""error""#,
        r#""\u0065rror""#,
        r#""abort""#,
        r#""fai\u006ced""#,
        r#""stop""#,
        r#""\n\t\r\"\\\/\b\f""#,
        r#""\uD83D\uDE00""#,
        r#""\uD800""#,
        r#""\uDC00""#,
        r#""\x""#,
        r#""\n0123456789012345678901234567890123456789""#,
        "[]",
        "{}",
        "[[0]]",
        r#"{"items":[0]}"#,
        r#"{"type":"stop","d":"\n0123456789012345678901234567890123456789"}"#,
        r#"{"\u0074ype":"\u0061bort"}"#,
        r#"[{"finish_reason":"stop"}]"#,
    ];
    let mut seed: u64 = 0x517c_c1b7_2722_0a95;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    for _ in 0..500 {
        let k1 = keys[next() % keys.len()];
        let v1 = vals[next() % vals.len()];
        let k2 = keys[next() % keys.len()];
        let v2 = vals[next() % vals.len()];
        if (k1 == r#""meta_info""# && (v1 == "[]" || v1 == "[[0]]"))
            || (k2 == r#""meta_info""# && (v2 == "[]" || v2 == "[[0]]"))
        {
            continue;
        }
        let body = match next() % 6 {
            0 => format!(r#"{{{k1}:{v1},"note":"error"}}"#),
            1 => format!(r#"{{{k1}:{v1},{k2}:{v2},"note":"error"}}"#),
            2 => format!(r#"[{{{k1}:{v1}}},{{{k2}:{v2},"note":"error"}}]"#),
            3 => format!(r#"{{"meta_info":{{{k1}:{v1}}},"note":"error"}}"#),
            4 => format!("{{ {k1} : {v1} ,\n\t{k2}: {v2}, \"note\": \"error\" }}\r\n"),
            _ => {
                let s = format!(r#"{{{k1}:{v1},{k2}:{v2},"note":"error"}}"#);
                let cut = 1 + (next() % s.len());
                s[..cut].to_owned()
            }
        };
        byte_cases.push(body.into_bytes());
    }

    for (idx, body) in byte_cases.iter().enumerate() {
        let got = states_failure(body);
        let expected = reference_states_failure(body);
        let preview = String::from_utf8_lossy(&body[..body.len().min(120)]);
        assert_eq!(
            got,
            expected,
            "case {idx} disagreed (len={}): {preview}",
            body.len()
        );
    }
}
