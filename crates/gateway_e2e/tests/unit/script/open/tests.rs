use serde_json::json;
use tokio::time::sleep;

use super::*;
use crate::{
    bed::tests::{hanging_up, serving, writing},
    http,
    script::POLL,
};

async fn held_plain(name: String, number: usize, request: RequestBuilder) -> Result<()> {
    held_open(name, number, request, None, Vec::new(), None)
        .await
        .map(drop)
}

#[tokio::test]
async fn an_open_request_that_ended_by_itself_short_of_a_whole_answer_fails_the_run() {
    let client = http::client().unwrap();
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let silent = format!("http://{}", listener.local_addr().unwrap());
    let end_of = |ended: Vec<RequestBuilder>| {
        let held = client.post(&silent);
        async move {
            let mut open = JoinSet::new();
            open.spawn(held_plain("held".to_string(), 0, held));
            for (number, request) in ended.into_iter().enumerate() {
                let request = open.spawn(held_plain("backlog".to_string(), number, request));
                while !request.is_finished() {
                    sleep(POLL).await;
                }
            }
            let end = end_open(&mut open).await;
            assert!(open.is_empty());
            end
        }
    };
    end_of(Vec::new()).await.unwrap();
    let whole = serving(|_| json!({}));
    end_of(vec![client.post(&whole)]).await.unwrap();
    let stream = "HTTP/1.1 200 OK\r\n\r\n\
                  data: {\"error\": null, \"choices\": [{\"finish_reason\": \"stop\"}]}\n\n\
                  data: [DONE]\n\n";
    end_of(vec![client.post(hanging_up(stream))]).await.unwrap();
    let long = |begins: &'static str| {
        let line = format!("{begins}{}\n\n", "x".repeat(EVENT_KEPT + 1));
        client.post(writing(move |_| format!("HTTP/1.1 200 OK\r\n\r\n{line}")))
    };
    end_of(vec![long("{")]).await.unwrap();
    let ended = format!("{:#}", end_of(vec![long("data: ")]).await.unwrap_err());
    assert_eq!(
        ended,
        "`backlog`: open request 1 ended with an event over 64 KiB"
    );

    for (answer, said) in [
        (
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"id\": 1}\n\n\
             data: {\"error\": {\"type\": \"stream_error\"}}\n\ndata: [DONE]\n\n",
            "`backlog`: open request 2 ended with an error event",
        ),
        (
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"type\": \"error\", \"message\": \"x\"}\n\n",
            "`backlog`: open request 2 ended with an error event",
        ),
        (
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"choices\": [{\"index\": 0, \"delta\": {}, \
             \"finish_reason\": \"error\"}]}\n\ndata: [DONE]\n\n",
            "`backlog`: open request 2 ended with an error event",
        ),
        ("", "`backlog`: open request 2 ended with no answer: "),
        (
            "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n",
            "`backlog`: open request 2 ended with status 503 Service Unavailable",
        ),
        (
            "HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\npart",
            "`backlog`: open request 2 ended with its answer cut: ",
        ),
    ] {
        let requests = vec![client.post(&whole), client.post(hanging_up(answer))];
        let ended = format!("{:#}", end_of(requests).await.unwrap_err());
        assert!(ended.starts_with(said), "{ended}");
    }
}

#[tokio::test]
async fn an_open_request_answered_whole_in_json_fails_the_run_where_it_states_an_error() {
    let client = http::client().unwrap();
    let held = |answer: Value| {
        let request = client.post(serving(move |_| answer.clone()));
        held_plain("backlog".to_string(), 0, request)
    };
    held(json!({ "choices": [{ "index": 0, "finish_reason": "stop" }], "error": null }))
        .await
        .unwrap();
    for answer in [
        json!({ "choices": [{ "index": 0, "finish_reason": "error" }] }),
        json!({ "choices": [{ "index": 0, "finish_reason": "abort" }] }),
        json!({ "choices": [{ "index": 0, "finish_reason": "failed" }] }),
        json!({ "choices": [
            { "index": 0, "finish_reason": "stop" },
            { "index": 1, "finish_reason": "abort" },
        ] }),
        json!({ "error": { "message": "injected", "type": "fault" } }),
        json!({ "type": "error" }),
    ] {
        let ended = format!("{:#}", held(answer.clone()).await.unwrap_err());
        assert_eq!(
            ended, "`backlog`: open request 1 ended with an error answer",
            "{answer}"
        );
    }
    held(json!({ "text": "x".repeat(EVENT_KEPT) }))
        .await
        .unwrap();
    let long = json!({ "text": "x".repeat(ANSWER_KEPT) });
    let ended = format!("{:#}", held(long).await.unwrap_err());
    assert_eq!(
        ended,
        "`backlog`: open request 1 ended with an answer over 4 MiB"
    );
    let typed = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                 content-length: 3\r\n\r\nnot";
    let ended = held_plain("backlog".to_string(), 0, client.post(hanging_up(typed))).await;
    let ended = format!("{:#}", ended.unwrap_err());
    assert!(
        ended.starts_with("`backlog`: open request 1 ended with an answer that is no JSON: "),
        "{ended}"
    );
}

#[tokio::test]
async fn an_open_request_whose_task_failed_fails_the_run_and_none_is_left_open() {
    let client = http::client().unwrap();
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let silent = format!("http://{}", listener.local_addr().unwrap());
    let mut open = JoinSet::new();
    open.spawn(held_plain("held".to_string(), 0, client.post(&silent)));
    let failed = open.spawn(async { panic!("the task failed") });
    while !failed.is_finished() {
        sleep(POLL).await;
    }
    let ended = format!("{:#}", end_open(&mut open).await.unwrap_err());
    assert!(ended.contains("panicked"), "{ended}");
    assert!(open.is_empty());
}

#[tokio::test]
async fn an_open_stream_that_ends_short_of_its_done_line_fails_the_run() {
    let client = http::client().unwrap();
    let held = |url: String| held_plain("backlog".to_string(), 0, client.post(url));
    let token = hanging_up(
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"choices\": [{\"index\": 0, \"delta\": {}}]}\n\n",
    );
    for route in ["/v1/chat/completions", "/v1/completions", "/generate"] {
        let ended = format!("{:#}", held(format!("{token}{route}")).await.unwrap_err());
        assert_eq!(
            ended, "`backlog`: open request 1 ended with no `[DONE]` event",
            "{route}"
        );
    }
    let whole = hanging_up(
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"choices\": [{\"index\": 0, \"delta\": {}}]}\n\n\
         data: [DONE]\n\n",
    );
    held(format!("{whole}/v1/chat/completions")).await.unwrap();
    let ended = format!(
        "{:#}",
        held(format!("{token}/v1/messages")).await.unwrap_err()
    );
    assert_eq!(
        ended,
        "`backlog`: open request 1 ended with no `message_stop` event"
    );
    held(format!("{token}/v1/embeddings")).await.unwrap();
}

#[tokio::test]
async fn an_open_request_whose_error_came_before_the_end_fails_the_run() {
    use tokio::sync::oneshot;

    let client = http::client().unwrap();
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (wrote, written) = oneshot::channel();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        let (mut stream, _) = listener.accept().unwrap();
        let _ = stream.read(&mut [0_u8; 4096]);
        let event = "HTTP/1.1 200 OK\r\n\r\ndata: {\"error\": {\"type\": \"stream_error\"}}\n\n";
        stream.write_all(event.as_bytes()).unwrap();
        let _ = wrote.send(());
    });
    let mut open = JoinSet::new();
    open.spawn(held_plain("backlog".to_string(), 0, client.post(&address)));
    written.await.unwrap();
    // The task must read the event within `END_GRACE`: loopback is far faster.
    let ended = format!("{:#}", end_open(&mut open).await.unwrap_err());
    assert_eq!(ended, "`backlog`: open request 1 ended with an error event");
    assert!(open.is_empty());
}

#[tokio::test]
async fn an_open_stream_is_read_by_whole_events_alone() {
    let client = http::client().unwrap();
    let held = |answer: &'static str, route: &str| {
        let url = format!("{}{route}", hanging_up(answer));
        held_plain("backlog".to_string(), 0, client.post(url))
    };
    for answer in [
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"id\": 1}\n\ndata: [DONE]\n",
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"id\": 1}\n\ndata: [DONE]",
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"id\": 1}\n\ndata: {\"id\":",
    ] {
        let ended = format!("{:#}", held(answer, CHAT).await.unwrap_err());
        assert!(
            ended.starts_with("`backlog`: open request 1 ended with its answer cut"),
            "{answer:?}: {ended}"
        );
    }
    let split = "HTTP/1.1 200 OK\r\n\r\ndata: {\"error\":\ndata: {\"type\": \"x\"}}\n\n";
    let ended = format!("{:#}", held(split, "/v1/messages").await.unwrap_err());
    assert_eq!(ended, "`backlog`: open request 1 ended with an error event");
    let crlf = "HTTP/1.1 200 OK\r\n\r\ndata: {\"id\": 1}\r\n\r\ndata: [DONE]\r\n\r\n";
    held(crlf, CHAT).await.unwrap();
}

#[tokio::test]
async fn an_open_stream_is_read_as_the_event_stream_format_reads_it() {
    let client = http::client().unwrap();
    let held = |answer: String, route: &str| {
        let url = format!("{}{route}", writing(move |_| answer.clone()));
        held_plain("backlog".to_string(), 0, client.post(url))
    };
    let head = "HTTP/1.1 200 OK\r\n\r\n";
    let messages = "event: message_start\ndata: {\"type\": \"message_start\"}\n\n";
    let stop = "event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n";
    let x = |count: usize| "x".repeat(count);
    for (body, route) in [
        ("data: {\"id\": 1}\r\rdata: [DONE]\r\r".to_string(), CHAT),
        (
            "data: {\"id\": 1}\r\n\r\ndata: [DONE]\n\n".to_string(),
            CHAT,
        ),
        (format!(": keep-alive\n\n{messages}{stop}"), "/v1/messages"),
        (format!("data: \"{}\"\n\n", x(EVENT_KEPT - 2)), "/"),
        (
            format!("data: [\"{}\",\ndata: 1]\n\n", x(EVENT_KEPT - 7)),
            "/",
        ),
    ] {
        held(format!("{head}{body}"), route)
            .await
            .unwrap_or_else(|error| panic!("{body:.80?}: {error:#}"));
    }
    for (body, route, said) in [
        (
            "data: {\"id\": 1}\ndata: {\"error\": {\"type\": \"x\"}}\n\ndata: [DONE]\n\n"
                .to_string(),
            CHAT,
            "an event that is no JSON",
        ),
        (
            format!("{messages}event: error\n"),
            "/v1/messages",
            "its answer cut",
        ),
        (
            format!("{messages}event: message_st"),
            "/v1/messages",
            "its answer cut",
        ),
        (
            messages.to_string(),
            "/v1/messages",
            "no `message_stop` event",
        ),
        (
            format!("data: \"{}\"\n\n", x(EVENT_KEPT - 1)),
            "/",
            "an event over 64 KiB",
        ),
        (
            format!("data: [\"{}\",\ndata: 1]\n\n", x(EVENT_KEPT - 6)),
            "/",
            "an event over 64 KiB",
        ),
    ] {
        let ended = format!(
            "{:#}",
            held(format!("{head}{body}"), route).await.unwrap_err()
        );
        assert!(
            ended.starts_with(&format!("`backlog`: open request 1 ended with {said}")),
            "{body:.80?}: {ended}"
        );
    }
}

fn events_of(bytes: &[u8]) -> (Vec<String>, bool) {
    let mut events = Events::default();
    let mut whole = Vec::new();
    for byte in bytes {
        if let Some(data) = events.read(*byte).unwrap() {
            whole.push(String::from_utf8(data).unwrap());
        }
    }
    (whole, events.begun())
}

#[test]
fn the_reader_follows_each_rule_of_the_event_stream_format() {
    let rules: [(&str, &[u8], &[&str], bool); 18] = [
        (
            "one leading BOM is dropped",
            b"\xEF\xBB\xBFdata: a\n\n",
            &["a"],
            false,
        ),
        (
            "a second BOM is part of the name",
            b"\xEF\xBB\xBF\xEF\xBB\xBFdata: a\n\n",
            &[],
            false,
        ),
        (
            "a BOM's first bytes alone are part of the name",
            b"\xEF\xBBdata: a\n\n",
            &[],
            false,
        ),
        ("LF ends a line", b"data: a\n\n", &["a"], false),
        ("CR ends a line", b"data: a\r\r", &["a"], false),
        ("CRLF ends one line", b"data: a\r\n\r\n", &["a"], false),
        (
            "a line that begins with a colon is a comment",
            b": data: a\n\n",
            &[],
            false,
        ),
        ("a comment opens no event", b": open", &[], false),
        (
            "a field with no colon has an empty value",
            b"data\n\n",
            &[""],
            false,
        ),
        (
            "one space after the colon is dropped",
            b"data:  a\n\n",
            &[" a"],
            false,
        ),
        (
            "no space after the colon is needed",
            b"data:a\n\n",
            &["a"],
            false,
        ),
        (
            "data lines are joined by a LF",
            b"data: a\ndata: b\n\n",
            &["a\nb"],
            false,
        ),
        (
            "an event with no data is not handed on",
            b"event: x\n\n",
            &[],
            false,
        ),
        (
            "fields other than data are ignored",
            b"id: 1\nretry: 5\nfoo: b\ndata: a\n\n",
            &["a"],
            false,
        ),
        (
            "the last event with no blank line is not handed on",
            b"data: a\n",
            &[],
            true,
        ),
        (
            "a BOM alone is an empty stream",
            b"\xEF\xBB\xBF",
            &[],
            false,
        ),
        (
            "a stream cut in a BOM's first byte is cut",
            b"\xEF",
            &[],
            true,
        ),
        (
            "a stream cut in a BOM's second byte is cut",
            b"\xEF\xBB",
            &[],
            true,
        ),
    ];
    for (rule, bytes, handed, open) in rules {
        let (whole, begun) = events_of(bytes);
        assert_eq!(
            (whole.as_slice(), begun),
            (
                handed
                    .iter()
                    .map(|data| data.to_string())
                    .collect::<Vec<_>>()
                    .as_slice(),
                open
            ),
            "{rule}"
        );
    }
}

#[tokio::test]
async fn a_routes_last_event_is_of_that_routes_kind_alone() {
    let client = http::client().unwrap();
    let held = |answer: &'static str, route: &str| {
        let url = format!("{}{route}", hanging_up(answer));
        held_plain("backlog".to_string(), 0, client.post(url))
    };
    let typed = "HTTP/1.1 200 OK\r\n\r\ndata: {\"type\": \"[DONE]\"}\n\n";
    let ended = format!("{:#}", held(typed, CHAT).await.unwrap_err());
    assert_eq!(
        ended,
        "`backlog`: open request 1 ended with no `[DONE]` event"
    );
    let done = "HTTP/1.1 200 OK\r\n\r\ndata: [DONE]\n\n";
    let ended = format!("{:#}", held(done, "/v1/messages").await.unwrap_err());
    assert_eq!(
        ended,
        "`backlog`: open request 1 ended with no `message_stop` event"
    );
    let stop = "HTTP/1.1 200 OK\r\n\r\ndata: {\"type\": \"message_stop\"}\n\n";
    let ended = format!("{:#}", held(stop, CHAT).await.unwrap_err());
    assert_eq!(
        ended,
        "`backlog`: open request 1 ended with no `[DONE]` event"
    );
    let error = "HTTP/1.1 200 OK\r\n\r\n\u{feff}data: {\"error\": {}}\r\rdata: [DONE]\r\r";
    let ended = format!("{:#}", held(error, CHAT).await.unwrap_err());
    assert_eq!(ended, "`backlog`: open request 1 ended with an error event");
}

#[tokio::test]
async fn an_open_request_that_asks_for_a_stream_fails_the_run_unless_answered_as_an_event_stream() {
    let client = http::client().unwrap();
    let stream = "data: {\"type\": \"message_stop\"}\n\n";
    let whole = "{\"type\": \"message\"}";
    let no_stream = Err("`backlog`: open request 1 ended with an answer that is no event stream");
    let table = [
        (true, Some("text/event-stream"), stream, Ok(())),
        (true, Some("Text/Event-Stream; v=1"), stream, Ok(())),
        (true, Some("application/json"), whole, no_stream),
        (true, None, stream, no_stream),
        (false, Some("text/event-stream"), stream, Ok(())),
        (false, Some("application/json"), whole, Ok(())),
        (false, None, stream, Ok(())),
    ];
    for (asks, kind, body, ends) in table {
        let header = kind.map(|kind| format!("content-type: {kind}\r\n"));
        let header = header.unwrap_or_default();
        let answer = format!("HTTP/1.1 200 OK\r\n{header}\r\n{body}");
        let url = format!("{}/v1/messages", writing(move |_| answer.clone()));
        let request = http::with_json(client.post(url), &json!({ "stream": asks }));
        let ended = held_plain("backlog".to_string(), 0, request).await;
        let ended = ended.map_err(|error| format!("{error:#}"));
        assert_eq!(ended, ends.map_err(String::from), "{asks} {kind:?}");
    }
}

#[tokio::test]
async fn cancel_after_ms_drops_the_connection_on_time_and_keeps_earlier_failures() {
    use std::io::Read;

    use tokio::sync::oneshot;

    let client = http::client().unwrap();
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (closed, disconnected) = oneshot::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let _ = stream.read(&mut buf);
        while matches!(stream.read(&mut buf), Ok(n) if n > 0) {}
        let _ = closed.send(());
    });
    let cancel = Some(Cancel {
        after_ms: Some(80),
        after_events: None,
    });
    timeout(Duration::from_secs(2), async {
        held_open(
            "held".to_string(),
            0,
            client.post(&address),
            cancel,
            Vec::new(),
            None,
        )
        .await
        .unwrap();
        disconnected.await.unwrap();
    })
    .await
    .unwrap();

    let refusing = hanging_up("HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n");
    let err = held_open(
        "held".to_string(),
        0,
        client.post(&refusing),
        Some(Cancel {
            after_ms: Some(5_000),
            after_events: None,
        }),
        Vec::new(),
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(
        format!("{err:#}"),
        "`held`: open request 1 ended with status 503 Service Unavailable"
    );

    let ok = serving(|_| json!({ "choices": [{ "finish_reason": "stop" }] }));
    held_open(
        "held".to_string(),
        0,
        client.post(&ok),
        Some(Cancel {
            after_ms: Some(5_000),
            after_events: None,
        }),
        Vec::new(),
        None,
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn cancel_after_events_drops_mid_stream_and_rejects_short_or_broken_streams() {
    use std::io::{Read, Write};

    use tokio::sync::oneshot;

    let client = http::client().unwrap();
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = format!("http://{}{CHAT}", listener.local_addr().unwrap());
    let (closed, disconnected) = oneshot::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let _ = stream.read(&mut buf);
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                    transfer-encoding: chunked\r\n\r\n";
        let payload = ": keep-alive\n\nevent: ping\n\ndata: {\"id\":1}\n\ndata: {\"id\":2}\n\n";
        let chunk = format!("{:x}\r\n{payload}\r\n", payload.len());
        stream.write_all(head.as_bytes()).unwrap();
        stream.write_all(chunk.as_bytes()).unwrap();
        stream.flush().unwrap();
        while matches!(stream.read(&mut buf), Ok(n) if n > 0) {}
        let _ = closed.send(());
    });
    let cancel_two = Some(Cancel {
        after_ms: None,
        after_events: Some(2),
    });
    let req = http::with_json(client.post(&address), &json!({ "stream": true }));
    timeout(Duration::from_secs(2), async {
        held_open("stream".to_string(), 0, req, cancel_two, Vec::new(), None)
            .await
            .unwrap();
        disconnected.await.unwrap();
    })
    .await
    .unwrap();

    let short = hanging_up(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
         data: {\"id\":1}\n\ndata: [DONE]\n\n",
    );
    let req = http::with_json(
        client.post(format!("{short}{CHAT}")),
        &json!({ "stream": true }),
    );
    let err = format!(
        "{:#}",
        held_open("stream".to_string(), 0, req, cancel_two, Vec::new(), None)
            .await
            .unwrap_err()
    );
    assert_eq!(
        err,
        "`stream`: open request 1 ended with only 1 event(s), short of `cancel.after_events` 2"
    );

    let messages_short = hanging_up(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
         data: {\"type\":\"message_start\"}\n\ndata: {\"type\":\"message_stop\"}\n\n",
    );
    let req = http::with_json(
        client.post(format!("{messages_short}/v1/messages")),
        &json!({ "stream": true }),
    );
    let err = format!(
        "{:#}",
        held_open("stream".to_string(), 0, req, cancel_two, Vec::new(), None)
            .await
            .unwrap_err()
    );
    assert_eq!(
        err,
        "`stream`: open request 1 ended with only 1 event(s), short of `cancel.after_events` 2"
    );

    let error_event = hanging_up(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
         data: {\"id\":1}\n\ndata: {\"error\":{\"type\":\"stream_error\"}}\n\n",
    );
    let req = http::with_json(
        client.post(format!("{error_event}{CHAT}")),
        &json!({ "stream": true }),
    );
    let err = format!(
        "{:#}",
        held_open("stream".to_string(), 0, req, cancel_two, Vec::new(), None)
            .await
            .unwrap_err()
    );
    assert_eq!(err, "`stream`: open request 1 ended with an error event");

    let non_stream = hanging_up("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\r\n{}");
    let req = client.post(format!("{non_stream}{CHAT}"));
    let err = format!(
        "{:#}",
        held_open("stream".to_string(), 0, req, cancel_two, Vec::new(), None)
            .await
            .unwrap_err()
    );
    assert_eq!(
        err,
        "`stream`: open request 1 ended with an answer that is no event stream"
    );
}

#[tokio::test]
async fn send_ends_accepts_listed_non_success_outcomes_and_refuses_others() {
    let client = http::client().unwrap();
    let reply = |status: &'static str, body: &'static str| {
        writing(move |_| {
            format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\n\
                 content-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            )
        })
    };
    let ends = vec![
        Ending {
            status: 503,
            code: Some("policy_preempted".to_string()),
        },
        Ending {
            status: 429,
            code: None,
        },
    ];

    let preempted = reply(
        "503 Service Unavailable",
        r#"{"error":{"code":"policy_preempted","message":"preempted"}}"#,
    );
    let stream_req = http::with_json(client.post(&preempted), &json!({ "stream": true }));
    held_open(
        "ahead".to_string(),
        0,
        stream_req,
        Some(Cancel {
            after_ms: None,
            after_events: Some(2),
        }),
        ends.clone(),
        None,
    )
    .await
    .unwrap();

    let any_429 = reply("429 Too Many Requests", "");
    held_open(
        "ahead".to_string(),
        0,
        client.post(&any_429),
        None,
        ends.clone(),
        None,
    )
    .await
    .unwrap();

    let wrong_code = reply(
        "503 Service Unavailable",
        r#"{"error":{"code":"no_available_workers"}}"#,
    );
    let err = format!(
        "{:#}",
        held_open(
            "ahead".to_string(),
            0,
            client.post(&wrong_code),
            None,
            ends.clone(),
            None,
        )
        .await
        .unwrap_err()
    );
    assert_eq!(
        err,
        "`ahead`: open request 1 ended with status 503 Service Unavailable (code `no_available_workers`)"
    );

    let wrong_status = reply("500 Internal Server Error", r#"{"error":{"code":"boom"}}"#);
    let err = format!(
        "{:#}",
        held_open(
            "ahead".to_string(),
            0,
            client.post(&wrong_status),
            None,
            ends.clone(),
            None,
        )
        .await
        .unwrap_err()
    );
    assert_eq!(
        err,
        "`ahead`: open request 1 ended with status 500 Internal Server Error"
    );

    let cut = hanging_up("HTTP/1.1 503 Service Unavailable\r\ncontent-length: 100\r\n\r\npart");
    let err = format!(
        "{:#}",
        held_open("ahead".to_string(), 0, client.post(&cut), None, ends, None)
            .await
            .unwrap_err()
    );
    assert!(
        err.starts_with("`ahead`: open request 1 ended with its answer cut: "),
        "{err}"
    );
}

#[tokio::test]
async fn cancel_after_events_fails_on_terminator_even_with_trailing_events() {
    let client = http::client().unwrap();
    let cancel_two = Some(Cancel {
        after_ms: None,
        after_events: Some(2),
    });
    let trailing_done = hanging_up(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
         data: {\"id\":1}\n\ndata: [DONE]\n\ndata: {\"id\":2}\n\n",
    );
    let req = http::with_json(
        client.post(format!("{trailing_done}{CHAT}")),
        &json!({ "stream": true }),
    );
    let err = format!(
        "{:#}",
        held_open("stream".to_string(), 0, req, cancel_two, Vec::new(), None)
            .await
            .unwrap_err()
    );
    assert_eq!(
        err,
        "`stream`: open request 1 ended with only 1 event(s), short of `cancel.after_events` 2"
    );

    let trailing_stop = hanging_up(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
         data: {\"type\":\"message_start\"}\n\ndata: {\"type\":\"message_stop\"}\n\n\
         data: {\"type\":\"extra\"}\n\n",
    );
    let req = http::with_json(
        client.post(format!("{trailing_stop}/v1/messages")),
        &json!({ "stream": true }),
    );
    let err = format!(
        "{:#}",
        held_open("stream".to_string(), 0, req, cancel_two, Vec::new(), None)
            .await
            .unwrap_err()
    );
    assert_eq!(
        err,
        "`stream`: open request 1 ended with only 1 event(s), short of `cancel.after_events` 2"
    );
}

#[tokio::test]
async fn send_ends_reports_missing_error_code_distinctly() {
    let client = http::client().unwrap();
    let bare_503 = writing(|_| {
        "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            .to_string()
    });
    let ends = vec![Ending {
        status: 503,
        code: Some("policy_preempted".to_string()),
    }];
    let err = format!(
        "{:#}",
        held_open(
            "ahead".to_string(),
            0,
            client.post(&bare_503),
            None,
            ends,
            None,
        )
        .await
        .unwrap_err()
    );
    assert_eq!(
        err,
        "`ahead`: open request 1 ended with status 503 Service Unavailable (no `error.code`)"
    );
}

#[tokio::test]
async fn send_ends_matches_code_from_header_on_messages_envelope() {
    let client = http::client().unwrap();
    let body = r#"{"type":"error","error":{"type":"rate_limit_error","message":"held"}}"#;
    let reply_text = format!(
        "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\n\
         x-smg-error-code: policy_hold_full\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    );
    let server = writing(move |_| reply_text.clone());
    let ends = vec![Ending {
        status: 429,
        code: Some("policy_hold_full".to_string()),
    }];
    let outcome = held_open(
        "messages".to_string(),
        0,
        client.post(format!("{server}/v1/messages")),
        None,
        ends,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        outcome,
        Outcome::Listed(ListedEnding {
            pre_admission: false,
        })
    );
}

#[tokio::test]
async fn send_ends_does_not_fall_back_to_header_on_malformed_json_or_non_string_code() {
    let client = http::client().unwrap();
    let ends = vec![Ending {
        status: 429,
        code: Some("policy_hold_full".to_string()),
    }];
    for body in [
        r#"{"error":{"code":123}}"#,
        "{not json",
        r#"{"error":"bad"}"#,
    ] {
        let reply_text = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\n\
             x-smg-error-code: policy_hold_full\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        let server = writing(move |_| reply_text.clone());
        let err = held_open(
            "bad_body".to_string(),
            0,
            client.post(&server),
            None,
            ends.clone(),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("status 429 Too Many Requests (no `error.code`)"),
            "unexpected error for `{body}`: {err:#}"
        );
    }
}

#[tokio::test]
async fn held_open_records_valid_echoed_id_on_success_and_ignores_invalid_ids() {
    use std::sync::{Arc, Mutex};

    let client = http::client().unwrap();
    let echoed: OpenEchoed = Arc::new(Mutex::new(Vec::new()));
    let body = r#"{"choices":[{"finish_reason":"stop"}]}"#;
    let valid = writing(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
             x-request-id: gw-1\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let outcome = held_open(
        "ok_send".to_string(),
        0,
        client.post(&valid),
        None,
        Vec::new(),
        Some(Arc::clone(&echoed)),
    )
    .await
    .unwrap();
    assert_eq!(outcome, Outcome::Completed);
    assert_eq!(
        *echoed.lock().unwrap(),
        vec![("ok_send".to_string(), 0, "gw-1".to_string())]
    );

    let invalid = writing(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
             x-request-id: gw 1\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let outcome = held_open(
        "ok_send".to_string(),
        1,
        client.post(&invalid),
        None,
        Vec::new(),
        Some(Arc::clone(&echoed)),
    )
    .await
    .unwrap();
    assert_eq!(outcome, Outcome::Completed);
    assert_eq!(
        *echoed.lock().unwrap(),
        vec![("ok_send".to_string(), 0, "gw-1".to_string())]
    );
}

#[tokio::test]
async fn held_open_matches_a_listed_stream_error_event_without_done() {
    let client = http::client().unwrap();
    let ends = vec![Ending {
        status: 200,
        code: Some("policy_preempted".to_string()),
    }];
    let post = |reply: &'static str, path: &'static str| {
        let addr = hanging_up(reply);
        let url = format!("{addr}{path}");
        client
            .post(url)
            .body(json!({ "model": "m", "stream": true }).to_string())
    };

    let openai = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
                  data: {\"error\":{\"message\":\"put out\",\"type\":\"stream_error\",\"code\":\"policy_preempted\"}}\n\n";
    let outcome = held_open(
        "stream".to_string(),
        0,
        post(openai, "/v1/chat/completions"),
        None,
        ends.clone(),
        None,
    )
    .await
    .unwrap();
    assert_eq!(outcome, Outcome::Completed);

    let messages = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
                    event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"put out\",\"details\":{\"error_code\":\"policy_preempted\"}}}\n\n";
    let outcome = held_open(
        "stream".to_string(),
        0,
        post(messages, "/v1/messages"),
        None,
        ends.clone(),
        None,
    )
    .await
    .unwrap();
    assert_eq!(outcome, Outcome::Completed);

    let responses = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
                     data: {\"type\":\"error\",\"code\":\"policy_preempted\",\"message\":\"put out\",\"param\":null,\"sequence_number\":0}\n\n";
    let outcome = held_open(
        "stream".to_string(),
        0,
        post(responses, "/v1/responses"),
        None,
        ends.clone(),
        None,
    )
    .await
    .unwrap();
    assert_eq!(outcome, Outcome::Completed);

    for (path, reply, want) in [
        (
            "/v1/chat/completions",
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
             data: {\"error\":{\"message\":\"put out\",\"type\":\"stream_error\",\"code\":\"policy_preempted\"}}\n\n\
             data: [DONE]\n\n",
            "a `[DONE]` event after an error event",
        ),
        (
            "/v1/chat/completions",
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
             data: {\"error\":{\"message\":\"other\",\"type\":\"stream_error\",\"code\":\"other\"}}\n\n",
            "an error event",
        ),
        (
            "/v1/chat/completions",
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n",
            "no `[DONE]` event",
        ),
    ] {
        let got = format!(
            "{:#}",
            held_open(
                "stream".to_string(),
                0,
                post(reply, path),
                None,
                ends.clone(),
                None,
            )
            .await
            .unwrap_err()
        );
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[tokio::test]
async fn held_open_rejects_a_listed_stream_error_after_a_stream_terminator() {
    let client = http::client().unwrap();
    let ends = vec![Ending {
        status: 200,
        code: Some("policy_preempted".to_string()),
    }];
    let post = |reply: &'static str, path: &'static str| {
        let addr = hanging_up(reply);
        let url = format!("{addr}{path}");
        client
            .post(url)
            .body(json!({ "model": "m", "stream": true }).to_string())
    };
    for (path, reply) in [
        (
            "/v1/chat/completions",
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
             data: [DONE]\n\n\
             data: {\"error\":{\"message\":\"put out\",\"type\":\"stream_error\",\"code\":\"policy_preempted\"}}\n\n",
        ),
        (
            "/v1/messages",
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
             event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n\
             event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"put out\",\"details\":{\"error_code\":\"policy_preempted\"}}}\n\n",
        ),
    ] {
        let got = format!(
            "{:#}",
            held_open(
                "stream".to_string(),
                0,
                post(reply, path),
                None,
                ends.clone(),
                None,
            )
            .await
            .unwrap_err()
        );
        assert!(
            got.contains("an error event after the stream's end"),
            "expected reverse-order rejection on {path}, got `{got}`"
        );
    }
}
