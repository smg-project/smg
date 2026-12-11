use std::sync::mpsc;

use super::*;
use crate::{
    bed::tests::{bed_of, hanging_up, serving, with_admin, writing},
    cell::Bound,
};

fn bed() -> Bed {
    bed_of(&[
        ("idle", "http://127.0.0.1:7001"),
        ("busy", "http://127.0.0.1:7002"),
    ])
}

#[test]
fn a_placeholder_is_filled_with_a_workers_address_or_a_requests_number() {
    let bed = bed();
    for (text, number, filled) in [
        ("key-${n}", Some(7), "key-7"),
        (
            "${idle} and ${busy}",
            Some(0),
            "http://127.0.0.1:7001 and http://127.0.0.1:7002",
        ),
        ("${idle}", None, "http://127.0.0.1:7001"),
        // A request's number fills a request's own text alone.
        ("key-${n}", None, "key-${n}"),
        // A name that is no worker's, and a placeholder that never closes, stay as written.
        ("${gone} ${n}", Some(3), "${gone} 3"),
        ("open ${idle", Some(3), "open ${idle"),
        ("no placeholder", Some(3), "no placeholder"),
    ] {
        assert_eq!(fill(text, number, &bed), filled, "{text}");
    }
}

#[test]
fn a_bodys_texts_are_filled_at_any_depth() {
    let body = json!({
        "model": "mock-model",
        "n": 2,
        "messages": [{ "role": "user", "content": "turn ${n} for ${busy}" }],
    });
    assert_eq!(
        filled(&body, 4, &bed()),
        json!({
            "model": "mock-model",
            "n": 2,
            "messages": [{ "role": "user", "content": "turn 4 for http://127.0.0.1:7002" }],
        })
    );
}

#[test]
fn the_chat_the_harness_writes_holds_a_prompt_of_the_tokens_asked() {
    let short = chat(None);
    assert_eq!(short["model"], "mock-model");
    assert_eq!(short["messages"][0]["content"], "hello");
    let sized = chat(Some(3));
    let prompt = sized["messages"][0]["content"].as_str().unwrap();
    assert_eq!(prompt, "tok tok tok ");
    // A mock HTTP worker counts a token a word; the gateway's estimate is the bytes over four.
    assert_eq!(prompt.split_whitespace().count(), 3);
    assert_eq!(prompt.len() / 4, 3);
}

#[test]
fn the_requests_of_a_send_go_to_the_gateway_or_to_a_worker_itself() {
    let bed = bed();
    let client = http::client().unwrap();
    let send = |text: &str| -> SendStep { serde_yaml::from_str(text).unwrap() };
    let built = |text: &str| -> Vec<reqwest::Request> {
        requests(&send(text), &bed, &client)
            .unwrap()
            .into_iter()
            .map(|request| request.build().unwrap())
            .collect()
    };
    let burst = built("{ as: burst, count: 3, headers: { x-key: \"key-${n}\" } }");
    assert_eq!(burst.len(), 3);
    for (number, request) in burst.iter().enumerate() {
        assert_eq!(
            request.url().as_str(),
            "http://127.0.0.1:1/v1/chat/completions"
        );
        assert_eq!(request.method(), "POST");
        assert_eq!(request.headers()["x-key"], format!("key-{number}").as_str());
        assert_eq!(request.headers()["content-type"], "application/json");
    }
    let direct =
        built("{ as: backlog, to: busy, path: /v1/completions, body: { prompt: \"${n}\" } }");
    assert_eq!(
        direct[0].url().as_str(),
        "http://127.0.0.1:7002/v1/completions"
    );
    let body = direct[0].body().and_then(|body| body.as_bytes()).unwrap();
    assert_eq!(body, br#"{"prompt":"0"}"#);
    assert!(requests(&send("{ as: lost, to: gone }"), &bed, &client).is_err());
}

/// A send that names its own content type, in any case, sends that value
/// alone: the gateway reads the first value of a header written twice.
#[test]
fn a_send_that_names_its_content_type_sends_that_one_alone() {
    let bed = bed();
    let client = http::client().unwrap();
    for name in ["content-type", "Content-Type", "CONTENT-TYPE"] {
        let text = format!("{{ as: plain, headers: {{ {name}: text/plain }} }}");
        let send: SendStep = serde_yaml::from_str(&text).unwrap();
        let built = requests(&send, &bed, &client).unwrap();
        let request = built.into_iter().next().unwrap().build().unwrap();
        let kinds: Vec<_> = request.headers().get_all(CONTENT_TYPE).iter().collect();
        assert_eq!(kinds, ["text/plain"], "{name}");
    }
}

#[test]
fn an_answer_names_its_worker_by_the_gateways_header_or_by_where_it_was_sent() {
    let bed = bed();
    let send = |text: &str| -> SendStep { serde_yaml::from_str(text).unwrap() };
    let mut answer = Answer::default();
    assert_eq!(served_by(&answer, &send("{ as: burst }"), &bed), None);
    answer.headers.insert(
        ROUTED_WORKER.to_string(),
        "http://127.0.0.1:7002".to_string(),
    );
    assert_eq!(
        served_by(&answer, &send("{ as: burst }"), &bed).as_deref(),
        Some("busy")
    );
    assert_eq!(
        served_by(&answer, &send("{ as: direct, to: idle }"), &bed).as_deref(),
        Some("idle")
    );
}

#[test]
fn an_answer_says_its_code_and_itself_in_short() {
    let refused = Answer {
        status: 429,
        body: r#"{"error":{"type":"rate_limit","code":"rate_limited","message":"slow down"}}"#
            .to_string(),
        ..Answer::default()
    };
    assert_eq!(refused.code().as_deref(), Some("rate_limited"));
    assert!(refused.in_short().starts_with("status 429 ({\"error\""));
    let plain = Answer {
        status: 200,
        body: "not JSON".to_string(),
        ..Answer::default()
    };
    assert_eq!(plain.code(), None);
    let none = Answer::none("connection refused".to_string());
    assert_eq!(none.status, 0);
    assert_eq!(none.in_short(), "no answer (connection refused)");
}

#[test]
fn a_load_is_held_against_the_bounds_a_step_names() {
    let read = |running: Option<Bound>, waiting: Option<Bound>| LoadRead {
        worker: "busy".to_string(),
        running,
        waiting,
    };
    let load = Load {
        running: 1,
        waiting: 5,
    };
    let least = |min| Bound {
        min: Some(min),
        max: None,
    };
    assert!(holds(
        &read(Some(Bound::exactly(1)), Some(Bound::exactly(5))),
        load
    ));
    assert!(holds(&read(None, Some(least(5))), load));
    assert!(holds(&read(Some(least(1)), None), load));
    assert!(!holds(&read(Some(Bound::exactly(2)), None), load));
    assert!(!holds(&read(Some(Bound::exactly(1)), Some(least(6))), load));
}

#[tokio::test]
async fn requests_sent_together_are_answered_in_their_own_order_and_one_hung_up_on_has_no_answer() {
    // A server that ends every connection with no answer.
    let address = hanging_up("");
    let client = http::client().unwrap();
    let lost = || client.post(format!("{address}/v1/chat/completions"));
    let answers = together(vec![lost(), lost(), lost()]).await;
    assert_eq!(answers.len(), 3);
    for answer in &answers {
        assert_eq!(answer.status, 0, "{answer:?}");
        assert!(answer.in_short().starts_with("no answer ("), "{answer:?}");
    }
    assert_eq!(in_turn(vec![lost()]).await.len(), 1);
}

#[tokio::test]
async fn an_open_request_that_ended_by_itself_short_of_a_whole_answer_fails_the_run() {
    let client = http::client().unwrap();
    // A listener that takes a connection and reads nothing: a request to it
    // stays open.
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let silent = format!("http://{}", listener.local_addr().unwrap());
    // The requests of `ended`, and beside them one that is still open at
    // the end: how the end of the open requests reads them.
    let end_of = |ended: Vec<RequestBuilder>| {
        let held = client.post(&silent);
        async move {
            let mut open = JoinSet::new();
            open.spawn(held_open("held".to_string(), 0, held));
            for (number, request) in ended.into_iter().enumerate() {
                let request = open.spawn(held_open("backlog".to_string(), number, request));
                while !request.is_finished() {
                    sleep(POLL).await;
                }
            }
            let end = end_open(&mut open).await;
            assert!(open.is_empty());
            end
        }
    };
    // A request that is still open is ended there, and so is none that
    // failed. Neither is one that was answered to its end.
    end_of(Vec::new()).await.unwrap();
    let whole = serving(|_| json!({}));
    end_of(vec![client.post(&whole)]).await.unwrap();
    // So is a stream that ends whole, an event of it that writes its error
    // as `null` and ends its choice with no error among them.
    let stream = "HTTP/1.1 200 OK\r\n\r\n\
                  data: {\"error\": null, \"choices\": [{\"finish_reason\": \"stop\"}]}\n\n\
                  data: [DONE]\n\n";
    end_of(vec![client.post(hanging_up(stream))]).await.unwrap();
    // And so is an answer of one long line that is no data. Data that long
    // fails its request: what it states is not read.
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

    // One that got no answer at all, one that was refused, one whose answer
    // ends short of the length its head states, and a stream that ends whole
    // behind an event that states an error: as the gateway ends the stream
    // of a worker that failed, as an event of the type `error` does, and as
    // a worker does that ends a choice on an error of its generation.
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

/// An open request that is no stream is answered with one JSON body. A
/// worker can answer it with status 200 and a choice that ends on an error
/// of its generation: that request did not stand open either.
#[tokio::test]
async fn an_open_request_answered_whole_in_json_fails_the_run_where_it_states_an_error() {
    let client = http::client().unwrap();
    let held = |answer: Value| {
        let request = client.post(serving(move |_| answer.clone()));
        held_open("backlog".to_string(), 0, request)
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
    // A whole answer is bounded by its own size, not by an event's: one
    // over 64 KiB passes, and one over 4 MiB fails. A body that is no JSON
    // states nothing it can be held to.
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
    let ended = held_open("backlog".to_string(), 0, client.post(hanging_up(typed))).await;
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
    // A task that failed by itself, as a stopped one does not, beside a
    // request that is still open.
    let mut open = JoinSet::new();
    open.spawn(held_open("held".to_string(), 0, client.post(&silent)));
    let failed = open.spawn(async { panic!("the task failed") });
    while !failed.is_finished() {
        sleep(POLL).await;
    }
    let ended = format!("{:#}", end_open(&mut open).await.unwrap_err());
    assert!(ended.contains("panicked"), "{ended}");
    assert!(open.is_empty());
}

#[tokio::test]
async fn a_send_to_a_worker_itself_waits_until_that_worker_has_counted_it() {
    // The worker's own count rises by one with each read of it, from 0.
    let admin = serving(|read| json!({ "workers": [{ "worker": "http:7002", "requests": read }] }));
    let mut bed = bed();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let client = http::client().unwrap();
    until_counted(&mut bed, &client, &mut JoinSet::new(), Some("busy"), 3, 3)
        .await
        .unwrap();
    // Three reads were below the three requests asked and the fourth held
    // them, so this read is the fifth.
    let busy = bed.worker("busy").unwrap();
    assert_eq!(bed.received(&client, busy).await.unwrap(), 4);
}

#[tokio::test]
async fn an_open_send_to_the_gateway_waits_until_the_workers_together_have_counted_it() {
    // Each worker's own count rises by one with each read of it, from 0.
    let counting = |listener: &'static str| {
        serving(move |read| json!({ "workers": [{ "worker": listener, "requests": read }] }))
    };
    let mut bed = bed();
    with_admin(&mut bed, "idle", &counting("http:7001"), "http:7001");
    with_admin(&mut bed, "busy", &counting("http:7002"), "http:7002");
    let client = http::client().unwrap();
    // The two together count none, then two, then the four asked.
    until_counted(&mut bed, &client, &mut JoinSet::new(), None, 4, 4)
        .await
        .unwrap();
    assert_eq!(counted(&bed, &client, None).await.unwrap(), 6);
    assert_eq!(counted(&bed, &client, Some("idle")).await.unwrap(), 4);
}

#[tokio::test]
async fn an_open_request_that_was_refused_fails_its_step_at_once_and_by_its_name() {
    // A worker whose count stays at none, and a server that refuses every
    // request: the request reaches no worker, and the wait for the count
    // ends with the refusal, not with its time.
    let admin = serving(|_| json!({ "workers": [{ "worker": "http:7002", "requests": 0 }] }));
    let mut bed = bed();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let client = http::client().unwrap();
    let refusing = hanging_up("HTTP/1.1 429 Too Many Requests\r\ncontent-length: 0\r\n\r\n");
    let mut open = JoinSet::new();
    open.spawn(held_open("backlog".to_string(), 1, client.post(&refusing)));
    let refused = until_counted(&mut bed, &client, &mut open, Some("busy"), 1, 1)
        .await
        .unwrap_err();
    assert_eq!(
        format!("{refused:#}"),
        "`backlog`: open request 2 ended with status 429 Too Many Requests"
    );
}

#[test]
fn a_send_to_a_worker_itself_takes_the_rise_of_that_workers_count() {
    // An open send's requests are all counted when its step ends.
    assert_eq!(own_rise("busy", 5, 8, 3).unwrap(), 3);
    // A request of a read send that the worker refused ahead of its
    // generation route is none it counted.
    assert_eq!(own_rise("busy", 5, 7, 3).unwrap(), 2);
    assert_eq!(own_rise("busy", 5, 5, 3).unwrap(), 0);
    // A rise above what the step sent, and a count that fell: a request of
    // some other sender would hide in either.
    for now in [9, 4] {
        let other = format!("{:#}", own_rise("busy", 5, now, 3).unwrap_err());
        assert_eq!(
            other,
            format!(
                "`busy` counted 5 requests before a step that sent it 3 itself, and {now} after it"
            )
        );
    }
}

#[test]
fn the_gateways_share_of_a_workers_count_leaves_out_the_scripts_own_requests() {
    assert_eq!(gateways_share("busy", 26, 6).unwrap(), 20);
    assert_eq!(gateways_share("busy", 6, 6).unwrap(), 0);
    // A count below the script's own is no share: it would hide requests.
    let fewer = format!("{:#}", gateways_share("busy", 5, 6).unwrap_err());
    assert_eq!(
        fewer,
        "`busy` counts 5 requests, fewer than the 6 the script sent to it itself"
    );
}

#[tokio::test]
async fn a_wait_for_a_report_ends_at_its_time_whatever_is_read_later() {
    // The gateway's worker list: its first read holds no waiting request,
    // and every later read holds five.
    let gateway = serving(|read| {
        let waiting = if read == 0 { 0 } else { 5 };
        json!({ "workers": [{
            "url": "http://127.0.0.1:7002",
            "engine_load": { "loads": [{ "num_running_reqs": 1, "num_waiting_reqs": waiting }] },
        }] })
    });
    let mut bed = bed();
    bed.gateway = gateway;
    let client = http::client().unwrap();
    let want: LoadRead = serde_yaml::from_str("{ worker: busy, waiting: 5 }").unwrap();
    // The second read stands behind a pause that is longer than the step's
    // time: the report it would read does not end the wait.
    let late = until_reads(&want, 20, &mut bed, &client, &mut JoinSet::new()).await;
    let late = format!("{:#}", late.unwrap_err());
    assert!(
        late.starts_with(
            "within 20 ms the gateway did not read the report the step names of `busy`"
        ),
        "{late}"
    );
    until_reads(&want, 5000, &mut bed, &client, &mut JoinSet::new())
        .await
        .unwrap();
}

/// A metrics page whose held gauge reads 0 at its first read and 8 at every
/// later one.
fn held_page(read: usize) -> String {
    let body = format!(
        "smg_held{{admission=\"gate\"}} {}\n",
        if read == 0 { 0 } else { 8 }
    );
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn a_wait_for_a_metric_ends_when_the_series_holds_and_fails_at_its_time() {
    let mut bed = bed();
    bed.metrics = format!("{}/metrics", writing(held_page));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let want = |is: u32| -> Metric {
        let text = format!("{{ name: smg_held, labels: {{ admission: gate }}, is: {is} }}");
        serde_yaml::from_str(&text).unwrap()
    };
    until_metric(&want(8), 5000, None, &mut bed, &client, &mut open)
        .await
        .unwrap();
    let never = until_metric(&want(9), 200, None, &mut bed, &client, &mut open).await;
    let never = format!("{:#}", never.unwrap_err());
    assert_eq!(
        never,
        "within 200 ms smg_held{admission=\"gate\"} reads 8, where the cell expects 9"
    );
}

#[tokio::test]
async fn a_wait_for_a_metric_fails_at_once_where_an_open_request_failed() {
    let mut bed = bed();
    bed.metrics = format!("{}/metrics", writing(held_page));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    open.spawn(async { Err(anyhow!("`queued`: open request 1 ended with status 429")) });
    let want: Metric = serde_yaml::from_str("{ name: smg_held, is: 9 }").unwrap();
    let failed = until_metric(&want, 5000, None, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "`queued`: open request 1 ended with status 429"
    );
}

/// A server that takes one request, hands its head and body to the test,
/// and answers it with no body.
fn taking_one() -> (String, mpsc::Receiver<String>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (send, taken) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut part = [0_u8; 4096];
        // The head, then as much body as it states.
        while !whole(&request) {
            let read = stream.read(&mut part).unwrap();
            request.extend_from_slice(&part[..read]);
        }
        let ok = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
        stream.write_all(ok.as_bytes()).unwrap();
        send.send(String::from_utf8(request).unwrap()).unwrap();
    });
    (address, taken)
}

/// Whether a request's bytes hold its head and the body its head states.
fn whole(request: &[u8]) -> bool {
    let text = String::from_utf8_lossy(request);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    let length = head
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length: ")
                .map(str::to_string)
        })
        .and_then(|length| length.trim().parse::<usize>().ok())
        .unwrap_or(0);
    body.len() >= length
}

#[tokio::test]
async fn a_stated_load_is_posted_to_the_workers_own_load_route() {
    let mut bed = bed();
    let (admin, taken) = taking_one();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let busy = bed.worker("busy").unwrap().clone();
    let client = http::client().unwrap();
    let load = json!({ "num_waiting_reqs": 8 });
    bed.state_load(&client, &busy, &load).await.unwrap();
    let request = taken.recv().unwrap();
    assert!(
        request.starts_with("POST /admin/load/http:7002 HTTP/1.1\r\n"),
        "{request}"
    );
    assert!(
        request.ends_with("\r\n\r\n{\"num_waiting_reqs\":8}"),
        "{request}"
    );
}

#[tokio::test]
async fn a_stated_load_goes_to_the_workers_admin_api_and_a_refusal_fails_it() {
    let mut bed = bed();
    let load = json!({ "num_waiting_reqs": 8 });
    let client = http::client().unwrap();
    with_admin(&mut bed, "busy", &serving(|_| json!({})), "http:7002");
    let busy = bed.worker("busy").unwrap().clone();
    bed.state_load(&client, &busy, &load).await.unwrap();
    let refusing = writing(|_| {
        "HTTP/1.1 400 Bad Request\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into()
    });
    with_admin(&mut bed, "busy", &refusing, "http:7002");
    let busy = bed.worker("busy").unwrap().clone();
    let refused = bed.state_load(&client, &busy, &load).await.unwrap_err();
    assert!(
        format!("{refused:#}").contains("/admin/load/http:7002"),
        "{refused:#}"
    );
}

/// A stream on a route that ends with a known last event, and that ends
/// short of it, was cut: an open request with such an answer did not stand
/// open. A stream with that event passes, and so does one on a route that
/// has no such event.
#[tokio::test]
async fn an_open_stream_that_ends_short_of_its_done_line_fails_the_run() {
    let client = http::client().unwrap();
    let held = |url: String| held_open("backlog".to_string(), 0, client.post(url));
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

/// An open request whose error event came before the end of the open
/// requests fails the run, though its task had not read the event yet.
#[tokio::test]
async fn an_open_request_whose_error_came_before_the_end_fails_the_run() {
    use tokio::sync::oneshot;

    let client = http::client().unwrap();
    // A server that answers one request with an error event, and says when
    // it has written it.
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
    open.spawn(held_open("backlog".to_string(), 0, client.post(&address)));
    written.await.unwrap();
    // The task must read the event within `END_GRACE`: loopback is far faster.
    let ended = format!("{:#}", end_open(&mut open).await.unwrap_err());
    assert_eq!(ended, "`backlog`: open request 1 ended with an error event");
    assert!(open.is_empty());
}

/// An open request that had failed when the workers' count reaches the
/// step's fails the step on that read: the next step does not begin.
#[tokio::test]
async fn an_open_request_that_failed_fails_its_step_on_the_read_that_reaches_the_count() {
    // A worker that has counted the step's one request already.
    let admin = serving(|_| json!({ "workers": [{ "worker": "http:7002", "requests": 1 }] }));
    let mut bed = bed();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let client = http::client().unwrap();
    let refusing = hanging_up("HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n");
    let mut open = JoinSet::new();
    let failed = open.spawn(held_open("backlog".to_string(), 0, client.post(&refusing)));
    let finished = async {
        while !failed.is_finished() {
            sleep(POLL).await;
        }
    };
    timeout(COUNT_TIMEOUT, finished).await.unwrap();
    let refused = until_counted(&mut bed, &client, &mut open, Some("busy"), 1, 1)
        .await
        .unwrap_err();
    assert_eq!(
        format!("{refused:#}"),
        "`backlog`: open request 1 ended with status 500 Internal Server Error"
    );
}

/// An event is whole at the blank line that ends it. A stream that stops
/// inside an event was cut, though the event's data is `[DONE]`; and the
/// data of an event's several lines is read as one.
#[tokio::test]
async fn an_open_stream_is_read_by_whole_events_alone() {
    let client = http::client().unwrap();
    let held = |answer: &'static str, route: &str| {
        let url = format!("{}{route}", hanging_up(answer));
        held_open("backlog".to_string(), 0, client.post(url))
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

/// An open stream is read as the SSE format reads it: a line ends at a
/// CR, a LF or both, any field opens an event, and an event's data is JSON
/// or `[DONE]`. A route with a known last event is cut short of it.
#[tokio::test]
async fn an_open_stream_is_read_as_the_event_stream_format_reads_it() {
    let client = http::client().unwrap();
    let held = |answer: String, route: &str| {
        let url = format!("{}{route}", writing(move |_| answer.clone()));
        held_open("backlog".to_string(), 0, client.post(url))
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

/// What `Events` hands on for `bytes`, fed one at a time, and whether an
/// event is still open at their end.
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

/// The rules of the event-stream format's interpretation (WHATWG HTML,
/// "Interpreting an event stream"), one case each, against the reader.
/// Bytes are fed one at a time, so a case holds for any split into chunks.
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

/// Each route's last event is of its own kind: the literal `[DONE]` on the
/// OpenAI routes, and JSON of the type `message_stop` on `/v1/messages`.
#[tokio::test]
async fn a_routes_last_event_is_of_that_routes_kind_alone() {
    let client = http::client().unwrap();
    let held = |answer: &'static str, route: &str| {
        let url = format!("{}{route}", hanging_up(answer));
        held_open("backlog".to_string(), 0, client.post(url))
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
async fn a_wait_for_a_metric_names_a_failed_open_request_while_the_page_stalls() {
    let mut bed = bed();
    // A page that answers after the step's time.
    let stalled = writing(|_| {
        std::thread::sleep(Duration::from_secs(5));
        String::new()
    });
    bed.metrics = format!("{stalled}/metrics");
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    open.spawn(async { Err(anyhow!("`queued`: open request 1 ended with status 429")) });
    let want: Metric = serde_yaml::from_str("{ name: smg_held, is: 9 }").unwrap();
    let failed = until_metric(&want, 1000, None, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "`queued`: open request 1 ended with status 429"
    );
}

#[tokio::test]
async fn a_wait_behind_a_held_send_needs_the_count_held_to_rise_by_its_requests() {
    let mut bed = bed();
    let page = "smg_held{admission=\"gate\"} 8\n\
                smg_policy_admission_requests_total{admission=\"gate\",band=\"0\",result=\"held\"} 6\n\
                smg_policy_admission_requests_total{admission=\"gate\",band=\"100\",result=\"held\"} 2\n";
    bed.metrics = format!("{}/metrics", writing(page_after(Duration::ZERO, page)));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let want: Metric =
        serde_yaml::from_str("{ name: smg_held, labels: { admission: gate }, is: 8 }").unwrap();
    // Eight held from none, over both bands.
    until_metric(&want, 5000, Some((0.0, 8)), &mut bed, &client, &mut open)
        .await
        .unwrap();
    // One more held where eight were counted already: no rise.
    let stale = until_metric(&want, 300, Some((8.0, 1)), &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", stale.unwrap_err()),
        "within 300 ms smg_policy_admission_requests_total{result=\"held\"} read 8 before the 1 \
         held requests of the step before, and 8 now"
    );
}

/// A metrics page as an answer: `body`, written after `delay`.
fn page_after(delay: Duration, body: &'static str) -> impl Fn(usize) -> String {
    move |_| {
        std::thread::sleep(delay);
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    }
}

#[tokio::test]
async fn open_requests_that_end_well_do_not_restart_a_slow_read_of_the_page() {
    let mut bed = bed();
    let page = "smg_held{admission=\"gate\"} 8\n";
    bed.metrics = format!(
        "{}/metrics",
        writing(page_after(Duration::from_millis(300), page))
    );
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    // An open request ends well every 100 ms, past the step's time.
    for at in 1..=20 {
        open.spawn(async move {
            sleep(Duration::from_millis(100 * at)).await;
            Ok(())
        });
    }
    let want: Metric = serde_yaml::from_str("{ name: smg_held, is: 8 }").unwrap();
    until_metric(&want, 1500, None, &mut bed, &client, &mut open)
        .await
        .unwrap();
}

#[tokio::test]
async fn a_wait_behind_a_held_send_counts_the_requests_held_not_the_gauge() {
    // An older ticket left as the new one came: the gauge reads 1 before
    // and after, while the count of requests held rose from 1 to 2.
    let mut bed = bed();
    let page = "smg_policy_admission_held{admission=\"gate\"} 1\n\
                smg_policy_admission_requests_total{admission=\"gate\",band=\"0\",result=\"held\"} 2\n";
    bed.metrics = format!("{}/metrics", writing(page_after(Duration::ZERO, page)));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let want: Metric = serde_yaml::from_str(
        "{ name: smg_policy_admission_held, labels: { admission: gate }, is: 1 }",
    )
    .unwrap();
    until_metric(&want, 1000, Some((1.0, 1)), &mut bed, &client, &mut open)
        .await
        .unwrap();
}

#[tokio::test]
async fn a_wait_for_a_report_ends_at_once_where_an_open_request_failed() {
    // A worker list that never names the worker: the report never comes.
    let mut bed = bed();
    bed.gateway = serving(|_| json!({ "workers": [] }));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    open.spawn(async { Err(anyhow!("`queued`: open request 1 ended with status 429")) });
    let want: LoadRead = serde_yaml::from_str("{ worker: busy, running: 1 }").unwrap();
    let failed = until_reads(&want, 5000, &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", failed.unwrap_err()),
        "`queued`: open request 1 ended with status 429"
    );
}

/// A metrics page of the held gauge and the count of requests ever held:
/// `gauge` and `held` by the read's number, from 0.
fn held_and_gauge(gauge: u32, held: u32) -> String {
    let body = format!(
        "smg_policy_admission_held{{admission=\"gate\"}} {gauge}\n\
         smg_policy_admission_requests_total{{admission=\"gate\",band=\"0\",result=\"held\"}} {held}\n"
    );
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn a_page_that_shows_the_request_held_is_not_read_for_the_wait_itself() {
    // The gauge is read before the counts: the first page caught the
    // request between them, so it counts it held and shows no queue yet.
    let mut bed = bed();
    let page = |read: usize| {
        if read == 0 {
            held_and_gauge(0, 1)
        } else {
            held_and_gauge(1, 1)
        }
    };
    bed.metrics = format!("{}/metrics", writing(page));
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let empty: Metric = serde_yaml::from_str(
        "{ name: smg_policy_admission_held, labels: { admission: gate }, is: 0 }",
    )
    .unwrap();
    let waited = until_metric(&empty, 500, Some((0.0, 1)), &mut bed, &client, &mut open).await;
    assert_eq!(
        format!("{:#}", waited.unwrap_err()),
        "within 500 ms smg_policy_admission_held{admission=\"gate\"} reads 1, where the cell \
         expects 0"
    );
}

#[tokio::test]
async fn a_held_send_waits_for_the_count_of_requests_ever_held_to_pass_its_own() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };
    // One request is held already and eight were ever held. The held send's
    // request is counted from the fifth read of the page on, once it has arrived.
    let reads = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&reads);
    let arrived = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&arrived);
    let page = move |read: usize| {
        counted.fetch_max(read + 1, Ordering::SeqCst);
        if read < 4 || !seen.load(Ordering::SeqCst) {
            held_and_gauge(1, 8)
        } else {
            held_and_gauge(1, 9)
        }
    };
    let mut bed = bed_of(&[]);
    bed.metrics = format!("{}/metrics", writing(page));
    // The gateway holds the request: it never answers.
    bed.gateway = writing(move |_| {
        arrived.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_secs(30));
        String::new()
    });
    let cell = crate::cell::parse(
        "
shows: A cell.
workers: [{ name: only }]
script:
  - send: { as: queued, open: true, held: true }
  - until: { metric: { name: smg_policy_admission_held, labels: { admission: gate }, is: 1 } }
expect:
  - metric: { name: smg_policy_admission_requests_total, is: 9 }
",
    )
    .unwrap();
    let client = http::client().unwrap();
    run(&cell, &mut bed, &client).await.unwrap();
    // The baseline, four reads short of the rise, a fresh read for the
    // gauge, and the script's end.
    assert!(
        reads.load(Ordering::SeqCst) >= 7,
        "{} reads",
        reads.load(Ordering::SeqCst)
    );
}
