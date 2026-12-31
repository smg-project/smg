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

    // 100k-deep nesting stops at serde_json's depth-128 limit with fixed error allocation (no O(depth) growth).
    assert!(states_failure(deep_error_100k.as_bytes()));
    let deep_allocated = bytes_allocated_during(|| {
        assert!(states_failure(deep_error_100k.as_bytes()));
    });
    assert!(
        deep_allocated <= 8192,
        "deep_error_100k: allocated {deep_allocated} B (limit 8192 B)"
    );

    // Escaped strings in checked fields and keys use serde_json's single reusable decode buffer:
    // <= 2x body for leading escapes (below the reference's > 2x) and <= 4x for these trailing or
    // repeated-escape fixtures (~5x general ceiling with allocator rounding), with no Value copy.
    for (name, body, expected, factor) in [
        ("128k_escaped_error", big_escaped_error.as_bytes(), true, 2),
        (
            "128k_end_escaped_error",
            big_end_escaped_error.as_bytes(),
            true,
            4,
        ),
        (
            "128k_multi_escaped_error",
            big_multi_escaped_error.as_bytes(),
            true,
            4,
        ),
        (
            "128k_escaped_detail",
            big_escaped_detail.as_bytes(),
            false,
            2,
        ),
        ("128k_escaped_key", big_escaped_key.as_bytes(), false, 2),
    ] {
        assert_eq!(states_failure(body), expected, "{name}");
        let allocated = bytes_allocated_during(|| {
            assert_eq!(states_failure(body), expected, "{name}");
        });
        let bound = (body.len() as u64) * factor;
        assert!(
            allocated <= bound,
            "{name}: allocated {allocated} B (decode-buffer bound {bound} B)"
        );
    }

    // The single decode buffer is reused across multiple escaped fields in one body (< 1x body).
    assert!(!states_failure(three_escaped_fields.as_bytes()));
    let reused_allocated = bytes_allocated_during(|| {
        assert!(!states_failure(three_escaped_fields.as_bytes()));
    });
    assert!(
        reused_allocated < three_escaped_fields.len() as u64,
        "three_escaped_fields: allocated {reused_allocated} B (expected reuse below {} B)",
        three_escaped_fields.len()
    );
}
