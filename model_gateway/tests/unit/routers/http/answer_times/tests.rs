use super::AnswerTimes;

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
    let cases: [(&str, bool, &[&str]); 6] = [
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
    assert_eq!(first_token_at(CHAT, false, &late[1..]), Some(15));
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
fn a_failure_behind_the_first_output_is_not_read() {
    let message = r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"a"}}"#;
    for (route, output) in [(CHAT, TEXT), (CHAT, CALL), ("/v1/messages", message)] {
        let mut times = AnswerTimes::sent_now(route, false).expect("a timed route");
        times.read(format!("data: {output}\n\n").as_bytes());
        times.read(b"data: {\"error\":{\"message\":\"out of memory\"}}\n\n");
        assert!(times.ended().is_some(), "{route} {output}");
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
