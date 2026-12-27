use super::*;
use crate::{
    bed::tests::{
        add_gateway, bed_of, gateway_of, hanging_up, idle_admin, serving, with_admin, with_role,
        writing,
    },
    script::tests::bed,
};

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
    let one = bed();
    let client = http::client().unwrap();
    let send = |text: &str| -> SendStep { serde_yaml::from_str(text).unwrap() };
    let built = |text: &str| -> Vec<reqwest::Request> {
        let mut receipts = Receipts::default();
        requests(&send(text), &[], &one, &client, &mut receipts)
            .unwrap()
            .into_iter()
            .map(|(_, request)| request.build().unwrap())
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
    assert!(requests(
        &send("{ as: lost, to: gone }"),
        &[],
        &one,
        &client,
        &mut Receipts::default()
    )
    .is_err());

    let post_health = built("{ as: post-health, path: /health_generate }");
    assert_eq!(post_health[0].method(), "POST");
    let get_models = built("{ as: get-models, path: /v1/models, method: GET }");
    assert_eq!(get_models[0].method(), "GET");
    assert!(get_models[0].body().is_none());
    let explicit_post = built("{ as: explicit-post, path: /health_generate, method: POST }");
    assert_eq!(explicit_post[0].method(), "POST");

    let mut two = bed();
    add_gateway(
        &mut two,
        "g2",
        "http://127.0.0.1:7100",
        "http://127.0.0.1:7101/metrics",
    );
    let (_, via_g2) = requests(
        &send("{ as: second, via: g2 }"),
        &[],
        &two,
        &client,
        &mut Receipts::default(),
    )
    .unwrap()
    .into_iter()
    .next()
    .unwrap();
    let via_g2 = via_g2.build().unwrap();
    assert_eq!(
        via_g2.url().as_str(),
        "http://127.0.0.1:7100/v1/chat/completions"
    );
    assert!(requests(
        &send("{ as: lost, via: gone }"),
        &[],
        &two,
        &client,
        &mut Receipts::default()
    )
    .is_err());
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
        let built = requests(&send, &[], &bed, &client, &mut Receipts::default()).unwrap();
        let (_, request) = built.into_iter().next().unwrap();
        let request = request.build().unwrap();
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

#[tokio::test]
async fn requests_sent_together_are_answered_in_their_own_order_and_one_hung_up_on_has_no_answer() {
    let address = hanging_up("");
    let client = http::client().unwrap();
    let lost = |id: &str| {
        (
            id.to_string(),
            client.post(format!("{address}/v1/chat/completions")),
        )
    };
    let started = Instant::now();
    let answers = together(vec![lost("r1"), lost("r2"), lost("r3")], started).await;
    assert_eq!(answers.len(), 3);
    for (index, answer) in answers.iter().enumerate() {
        assert_eq!(answer.id, format!("r{}", index + 1));
        assert_eq!(answer.status, 0, "{answer:?}");
        assert!(answer.in_short().starts_with("no answer ("), "{answer:?}");
    }
    assert_eq!(in_turn(vec![lost("r4")], started).await.len(), 1);
}

#[tokio::test]
async fn a_send_to_a_worker_itself_waits_until_that_worker_has_counted_it() {
    let admin = serving(|read| json!({ "workers": [{ "worker": "http:7002", "requests": read }] }));
    let mut bed = bed();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let client = http::client().unwrap();
    let mut receipts = Receipts::default();
    let open_echoed = OpenEchoed::default();
    let listed = Mutex::new(Vec::new());
    let mut corr = OpenCorrelation {
        send_name: "backlog",
        receipts: &mut receipts,
        open_echoed: &open_echoed,
        listed: &listed,
    };
    until_counted(
        &mut bed,
        &client,
        &mut JoinSet::new(),
        CountTarget::Worker("busy"),
        (0, 0),
        3,
        &mut corr,
    )
    .await
    .unwrap();
    // Three reads were below the three requests asked and the fourth held
    // them, so this read is the fifth.
    let busy = bed.worker("busy").unwrap();
    assert_eq!(bed.received(&client, busy).await.unwrap(), 4);
}

#[tokio::test]
async fn an_open_send_to_the_gateway_waits_until_the_workers_together_have_counted_it() {
    let counting = |listener: &'static str| {
        serving(move |read| json!({ "workers": [{ "worker": listener, "requests": read }] }))
    };
    let mut bed = bed();
    with_admin(&mut bed, "idle", &counting("http:7001"), "http:7001");
    with_admin(&mut bed, "busy", &counting("http:7002"), "http:7002");
    let client = http::client().unwrap();
    let mut receipts = Receipts::default();
    let open_echoed = OpenEchoed::default();
    let listed = Mutex::new(Vec::new());
    let mut corr = OpenCorrelation {
        send_name: "backlog",
        receipts: &mut receipts,
        open_echoed: &open_echoed,
        listed: &listed,
    };
    until_counted(
        &mut bed,
        &client,
        &mut JoinSet::new(),
        CountTarget::SingleFleet,
        (0, 0),
        4,
        &mut corr,
    )
    .await
    .unwrap();
    assert_eq!(
        counted(&bed, &client, CountTarget::SingleFleet)
            .await
            .unwrap(),
        (6, 0)
    );
    assert_eq!(
        counted(&bed, &client, CountTarget::Worker("idle"))
            .await
            .unwrap(),
        (4, 0)
    );
}

#[tokio::test]
async fn an_open_request_that_was_refused_fails_its_step_at_once_and_by_its_name() {
    let admin = idle_admin("http:7002", 0);
    let mut bed = bed();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let client = http::client().unwrap();
    let refusing = hanging_up("HTTP/1.1 429 Too Many Requests\r\ncontent-length: 0\r\n\r\n");
    let mut open = JoinSet::new();
    open.spawn(async move {
        held_open(
            "backlog".to_string(),
            1,
            client.post(&refusing),
            None,
            Vec::new(),
            None,
        )
        .await
        .map(drop)
    });
    let client = http::client().unwrap();
    let mut receipts = Receipts::default();
    let open_echoed = OpenEchoed::default();
    let listed = Mutex::new(Vec::new());
    let mut corr = OpenCorrelation {
        send_name: "backlog",
        receipts: &mut receipts,
        open_echoed: &open_echoed,
        listed: &listed,
    };
    let refused = until_counted(
        &mut bed,
        &client,
        &mut open,
        CountTarget::Worker("busy"),
        (0, 0),
        1,
        &mut corr,
    )
    .await
    .unwrap_err();
    assert_eq!(
        format!("{refused:#}"),
        "`backlog`: open request 2 ended with status 429 Too Many Requests"
    );
}

#[test]
fn a_send_to_a_worker_itself_takes_the_rise_of_that_workers_count() {
    assert_eq!(own_rise("busy", 5, 8, 3).unwrap(), 3);
    // A request of a read send that the worker refused ahead of its
    // generation route is none it counted.
    assert_eq!(own_rise("busy", 5, 7, 3).unwrap(), 2);
    assert_eq!(own_rise("busy", 5, 5, 3).unwrap(), 0);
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

#[tokio::test]
async fn an_open_request_that_failed_fails_its_step_on_the_read_that_reaches_the_count() {
    let admin = idle_admin("http:7002", 1);
    let mut bed = bed();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    let client = http::client().unwrap();
    let refusing = hanging_up("HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n");
    let mut open = JoinSet::new();
    let failed = open.spawn(async move {
        held_open(
            "backlog".to_string(),
            0,
            client.post(&refusing),
            None,
            Vec::new(),
            None,
        )
        .await
        .map(drop)
    });
    let client = http::client().unwrap();
    let finished = async {
        while !failed.is_finished() {
            sleep(POLL).await;
        }
    };
    timeout(COUNT_TIMEOUT, finished).await.unwrap();
    let mut receipts = Receipts::default();
    let open_echoed = OpenEchoed::default();
    let listed = Mutex::new(Vec::new());
    let mut corr = OpenCorrelation {
        send_name: "backlog",
        receipts: &mut receipts,
        open_echoed: &open_echoed,
        listed: &listed,
    };
    let refused = until_counted(
        &mut bed,
        &client,
        &mut open,
        CountTarget::Worker("busy"),
        (0, 0),
        1,
        &mut corr,
    )
    .await
    .unwrap_err();
    assert_eq!(
        format!("{refused:#}"),
        "`backlog`: open request 1 ended with status 500 Internal Server Error"
    );
}

#[test]
fn every_request_carries_a_unique_request_id_unless_the_send_states_one() {
    use std::collections::BTreeSet;

    let bed = bed();
    let client = http::client().unwrap();
    let mut receipts = Receipts::default();
    let send: SendStep = serde_yaml::from_str("{ as: burst, count: 3 }").unwrap();
    let built: Vec<_> = requests(&send, &[], &bed, &client, &mut receipts)
        .unwrap()
        .into_iter()
        .map(|(id, request)| (id, request.build().unwrap()))
        .collect();
    let ids: BTreeSet<String> = built
        .iter()
        .map(|(id, request)| {
            let header = request
                .headers()
                .get(REQUEST_ID_HEADER)
                .expect("every request carries an x-request-id")
                .to_str()
                .unwrap();
            assert_eq!(header, id);
            header.to_string()
        })
        .collect();
    assert_eq!(ids.len(), 3, "{ids:?}");

    for name in ["x-request-id", "X-Request-Id", "X-REQUEST-ID"] {
        let text = format!("{{ as: named, headers: {{ {name}: custom-id }} }}");
        let send: SendStep = serde_yaml::from_str(&text).unwrap();
        let built = requests(&send, &[], &bed, &client, &mut receipts).unwrap();
        let (id, request) = built.into_iter().next().unwrap();
        let request = request.build().unwrap();
        let values: Vec<_> = request
            .headers()
            .get_all(REQUEST_ID_HEADER)
            .iter()
            .collect();
        assert_eq!(id, "custom-id", "{name}");
        assert_eq!(values, ["custom-id"], "{name}");
    }
}

#[tokio::test]
async fn failed_prerequisite_read_does_not_register_unsent_requests() {
    let mut bed = bed();
    let failing_admin = hanging_up(
        "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
    );
    with_admin(&mut bed, "busy", &failing_admin, "http:7002");
    let client = http::client().unwrap();
    let send: SendStep = serde_yaml::from_str("{ as: direct, to: busy, count: 3 }").unwrap();
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    let err = run(&send, &mut bed, &client, &mut state)
        .await
        .expect_err("prerequisite worker count failed");
    assert!(format!("{err:#}").contains("500"), "{err:#}");
    assert!(
        seen.receipts.sent.is_empty(),
        "unsent batch must not be registered: {:?}",
        seen.receipts.sent
    );

    use crate::bed::tests::metrics_of;
    *metrics_of(&mut bed) = format!("{failing_admin}/metrics");
    let held_send: SendStep =
        serde_yaml::from_str("{ as: queued, count: 2, open: true, held: true }").unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    let err = run(&held_send, &mut bed, &client, &mut state)
        .await
        .expect_err("prerequisite metrics read failed");
    assert!(format!("{err:#}").contains("500"), "{err:#}");
    assert!(
        seen.receipts.sent.is_empty(),
        "unsent held batch must not be registered: {:?}",
        seen.receipts.sent
    );
}

#[tokio::test]
async fn echoed_shared_request_id_keeps_answer_ids_distinct_and_records_echoed_id() {
    use crate::bed::tests::{gateway_of, writing};

    let mut bed = bed();
    *gateway_of(&mut bed) = writing(|_| {
        let body = r#"{"ok":true}"#;
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-request-id: shared\r\n\
             content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let client = http::client().unwrap();
    let send: SendStep = serde_yaml::from_str("{ as: burst, count: 2 }").unwrap();
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&send, &mut bed, &client, &mut state).await.unwrap();
    let answers = &seen.answers["burst"];
    assert_eq!(answers.len(), 2);
    assert_ne!(answers[0].id, answers[1].id);
    assert_eq!(answers[0].id, seen.receipts.sent[0].id);
    assert_eq!(answers[1].id, seen.receipts.sent[1].id);
    assert_eq!(seen.receipts.sent[0].echoed_id.as_deref(), Some("shared"));
    assert_eq!(seen.receipts.sent[1].echoed_id.as_deref(), Some("shared"));
    assert!(seen.receipts.ambiguity(&answers[0].id).is_some());
    assert!(seen.receipts.ambiguity(&answers[1].id).is_some());
}

#[test]
fn open_send_records_selected_custom_request_id_header() {
    let bed = bed();
    let client = http::client().unwrap();
    let mut receipts = Receipts::default();
    let id_headers = vec!["x-correlation-id".to_string()];
    let open_send: SendStep =
        serde_yaml::from_str("{ as: hold, open: true, headers: { x-correlation-id: alpha } }")
            .unwrap();
    let checked_send: SendStep = serde_yaml::from_str(
        "{ as: probe, headers: { x-request-id: alpha, x-correlation-id: beta } }",
    )
    .unwrap();
    requests(&open_send, &id_headers, &bed, &client, &mut receipts).unwrap();
    requests(&checked_send, &id_headers, &bed, &client, &mut receipts).unwrap();

    assert_eq!(receipts.sent[0].echoed_id.as_deref(), Some("alpha"));
    assert_eq!(receipts.sent[1].id, "alpha");
    assert_eq!(receipts.sent[1].echoed_id.as_deref(), Some("beta"));

    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: format!("alpha-{u1}"),
            x_request_id: None,
        },
        crate::receipts::Receipt {
            worker: "b".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: format!("beta-{u2}"),
            x_request_id: None,
        },
    ]);
    assert_eq!(receipts.attempts("alpha"), 1);
    assert_eq!(receipts.workers_of("alpha"), ["b"]);
    assert_eq!(receipts.of_send("hold").next().unwrap().1.len(), 1);
    assert_eq!(receipts.of_send("hold").next().unwrap().1[0].worker, "a");
}

#[test]
fn open_send_honors_harness_injected_content_type_over_lower_priority_header() {
    let bed = bed();
    let client = http::client().unwrap();
    let mut receipts = Receipts::default();
    let id_headers = vec!["content-type".to_string(), "x-correlation-id".to_string()];
    let open_send: SendStep = serde_yaml::from_str(
        "{ as: hold, open: true, headers: { x-request-id: application/json, x-correlation-id: alpha } }",
    )
    .unwrap();
    let probe_send: SendStep = serde_yaml::from_str("{ as: probe }").unwrap();
    requests(&open_send, &id_headers, &bed, &client, &mut receipts).unwrap();
    requests(&probe_send, &id_headers, &bed, &client, &mut receipts).unwrap();

    assert_eq!(receipts.sent[0].effective_id(), "application/json");
    assert_eq!(receipts.sent[1].effective_id(), "application/json");
    let probe_id = receipts.sent[1].id.clone();

    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: format!("application/json-{u1}"),
            x_request_id: None,
        },
        crate::receipts::Receipt {
            worker: "b".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: format!("application/json-{u2}"),
            x_request_id: None,
        },
    ]);
    assert!(receipts.ambiguity(&probe_id).is_some());
    assert_eq!(receipts.attempts(&probe_id), 0);
}

#[tokio::test]
async fn open_send_resolves_transport_request_id_headers_without_misattributing_receipts() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
    };

    use crate::bed::tests::gateway_of;

    let client = http::client().unwrap();
    let id_headers = vec!["content-length".to_string(), "x-correlation-id".to_string()];
    let open_send: SendStep =
        serde_yaml::from_str("{ as: hold, open: true, headers: { x-correlation-id: \"84\" } }")
            .unwrap();
    let closed_send: SendStep = serde_yaml::from_str("{ as: probe }").unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let n = stream.read(&mut buf).unwrap_or(0);
        let _ = tx.send(String::from_utf8_lossy(&buf[..n]).into_owned());
        let _ = stream
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}");
    });
    let mut live_bed = bed();
    *gateway_of(&mut live_bed) = format!("http://{addr}");
    let mut live_receipts = Receipts::default();
    let (_, req) = requests(
        &open_send,
        &id_headers,
        &live_bed,
        &client,
        &mut live_receipts,
    )
    .unwrap()
    .into_iter()
    .next()
    .unwrap();
    let _ = req.send().await.unwrap();
    let wire = rx.recv().unwrap().to_ascii_lowercase();
    let expected_len = chat(None).to_string().len().to_string();
    assert!(
        wire.contains(&format!("content-length: {expected_len}\r\n")),
        "{wire}"
    );
    assert!(wire.contains(&format!("host: {addr}\r\n")), "{wire}");

    let bed = bed();
    let mut receipts = Receipts::default();
    requests(&open_send, &id_headers, &bed, &client, &mut receipts).unwrap();
    requests(&closed_send, &id_headers, &bed, &client, &mut receipts).unwrap();
    receipts.rebind("probe", 0, &expected_len);

    assert_eq!(receipts.sent[0].effective_id(), expected_len);
    assert_eq!(receipts.sent[1].effective_id(), expected_len);
    let closed_id = receipts.sent[1].id.clone();

    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: format!("{expected_len}-{u1}"),
            x_request_id: None,
        },
        crate::receipts::Receipt {
            worker: "b".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: format!("{expected_len}-{u2}"),
            x_request_id: None,
        },
    ]);
    assert_eq!(
        receipts.attempts(&closed_id),
        0,
        "open send's transport-selected receipt must not be attributed to closed send"
    );
    assert!(receipts.ambiguity(&closed_id).is_some());

    let host_headers = vec!["host".to_string(), "x-correlation-id".to_string()];
    let mut host_receipts = Receipts::default();
    requests(&open_send, &host_headers, &bed, &client, &mut host_receipts).unwrap();
    requests(
        &closed_send,
        &host_headers,
        &bed,
        &client,
        &mut host_receipts,
    )
    .unwrap();
    assert_eq!(host_receipts.sent[0].effective_id(), "127.0.0.1:1");
    assert_eq!(host_receipts.sent[1].effective_id(), "127.0.0.1:1");
}

#[test]
fn pair_fleet_open_send_waits_for_both_prefill_and_decode_totals() {
    assert!(!CountTarget::PairFleet.reached((0, 0), (2, 0), 2));
    assert!(!CountTarget::PairFleet.reached((0, 0), (2, 1), 2));
    assert!(!CountTarget::PairFleet.reached((0, 0), (1, 2), 2));
    assert!(CountTarget::PairFleet.reached((0, 0), (2, 2), 2));
    assert!(CountTarget::PairFleet.reached((3, 5), (5, 7), 2));
    assert!(!CountTarget::PairFleet.reached((3, 5), (5, 6), 2));
}

#[test]
fn configured_request_id_header_trims_ows_and_does_not_assume_sent_id_selected() {
    let bed = bed();
    let client = http::client().unwrap();
    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";

    // With `--request-id-headers x-correlation-id x-request-id`, open `x-request-id: " dup"`
    // and open `x-correlation-id: " dup"` both trim to wire base `dup`.
    let id_headers = vec!["x-correlation-id".to_string(), "x-request-id".to_string()];
    let mut receipts = Receipts::default();
    receipts.grpc = true;
    let first: SendStep =
        serde_yaml::from_str("{ as: s1, open: true, headers: { x-request-id: \" dup\" } }")
            .unwrap();
    let second: SendStep =
        serde_yaml::from_str("{ as: s2, open: true, headers: { x-correlation-id: \" dup\" } }")
            .unwrap();
    requests(&first, &id_headers, &bed, &client, &mut receipts).unwrap();
    requests(&second, &id_headers, &bed, &client, &mut receipts).unwrap();
    assert_eq!(receipts.sent[0].echoed_id.as_deref(), Some("dup"));
    assert_eq!(
        receipts.sent[1].echoed_id.as_deref(),
        Some("dup"),
        "selected custom header `x-correlation-id: \" dup\"` must trim OWS before validation"
    );
    receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: format!("dup-{u1}"),
            x_request_id: None,
        },
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: format!("dup-{u2}"),
            x_request_id: None,
        },
    ]);
    assert!(
        receipts.receipts_of_sent(0).is_empty() && receipts.unmatched.len() == 2,
        "both gRPC receipts must be shared across s1 and s2 rather than matched to s1 alone"
    );

    // When `x-request-id` is NOT in `--request-id-headers`, sending `x-request-id: " dup"`
    // must NOT claim wire base `dup`.
    let custom_only = vec!["x-correlation-id".to_string()];
    let mut unselected = Receipts::default();
    unselected.grpc = true;
    requests(&first, &custom_only, &bed, &client, &mut unselected).unwrap();
    unselected.ingest([crate::receipts::Receipt {
        worker: "a".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: format!("dup-{u1}"),
        x_request_id: None,
    }]);
    assert!(
        unselected.receipts_of_sent(0).is_empty(),
        "unselected `x-request-id: \" dup\"` must not claim wire base `dup`"
    );
}

#[tokio::test]
async fn open_send_cancel_and_ends_record_open_ended_without_failing() {
    use std::net::TcpListener;

    use crate::bed::tests::{gateway_of, metrics_of, writing};

    let client = http::client().unwrap();

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let silent = format!("http://{}", listener.local_addr().unwrap());
    let mut live_bed = bed();
    *gateway_of(&mut live_bed) = silent;
    *metrics_of(&mut live_bed) = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let held_cancel: SendStep = serde_yaml::from_str(
        "{ as: held_cancel, open: true, held: true, cancel: { after_ms: 60 } }",
    )
    .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&held_cancel, &mut live_bed, &client, &mut state)
        .await
        .unwrap();
    timeout(Duration::from_secs(2), async {
        while let Some(joined) = open.join_next().await {
            joined.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
    assert!(open_ended.lock().unwrap()["held_cancel"][0].is_some());

    let mut ends_bed = bed();
    let preempted = r#"{"error":{"code":"policy_preempted"}}"#;
    let preempted_reply = format!(
        "HTTP/1.1 503 Service Unavailable\r\ncontent-type: application/json\r\n\
         content-length: {}\r\nconnection: close\r\n\r\n{preempted}",
        preempted.len()
    );
    *gateway_of(&mut ends_bed) = writing(move |_| preempted_reply.clone());
    *metrics_of(&mut ends_bed) = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let ends_send: SendStep = serde_yaml::from_str(
        "{ as: put_out, open: true, held: true, ends: [{ status: 503, code: policy_preempted }] }",
    )
    .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&ends_send, &mut ends_bed, &client, &mut state)
        .await
        .unwrap();
    timeout(Duration::from_secs(2), async {
        while let Some(joined) = open.join_next().await {
            joined.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
    assert!(open_ended.lock().unwrap()["put_out"][0].is_some());
}

fn request_id_from_http(raw: &[u8]) -> Option<String> {
    std::str::from_utf8(raw).ok()?.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case("x-request-id")
            .then(|| value.trim().to_string())
    })
}

fn mock_worker_admin(
    listener_name: &'static str,
    count_of: impl Fn(usize) -> u64 + Send + 'static,
    received_ids: Arc<Mutex<Vec<String>>>,
) -> String {
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let mut ops_reads = 0_usize;
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = [0_u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let head = std::str::from_utf8(&buf[..n]).unwrap_or("");
            let body = if head.starts_with("GET /admin/received/") {
                let ids = received_ids.lock().unwrap();
                let records: Vec<Value> = ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        if let Some(base) = id.strip_prefix("grpc:") {
                            json!({
                                "seq": i + 1,
                                "arrived_unix_ns": 1,
                                "request_id": format!("{base}-00000000-0000-0000-0000-000000000001"),
                                "x_request_id": Value::Null,
                            })
                        } else {
                            json!({
                                "seq": i + 1,
                                "arrived_unix_ns": 1,
                                "request_id": id,
                                "x_request_id": id,
                            })
                        }
                    })
                    .collect();
                let next = records.len();
                json!({ "records": records, "next": next }).to_string()
            } else {
                let count = count_of(ops_reads);
                ops_reads += 1;
                json!({ "workers": [{ "worker": listener_name, "requests": count }] }).to_string()
            };
            let reply = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                 content-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(reply.as_bytes());
        }
    });
    addr
}

#[tokio::test]
async fn non_held_open_send_counts_pre_dispatch_ends_without_weakening_arrivals() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use crate::bed::tests::{gateway_of, writing};

    let client = http::client().unwrap();

    let mixed_gateway = || {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut held = Vec::new();
            for index in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0_u8; 4096];
                let _ = stream.read(&mut buf);
                if index == 0 {
                    let body = r#"{"error":{"code":"policy_hold_full"}}"#;
                    let reply = format!(
                        "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\n\
                         content-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes());
                } else {
                    held.push(stream);
                }
            }
            for mut stream in held {
                let mut buf = [0_u8; 16];
                while matches!(stream.read(&mut buf), Ok(n) if n > 0) {}
            }
        });
        addr
    };

    let idle_reads = Arc::new(AtomicUsize::new(0));
    let reads = Arc::clone(&idle_reads);
    let delayed_idle = mock_worker_admin(
        "http:7001",
        move |_| {
            let n = reads.fetch_add(1, Ordering::SeqCst);
            u64::from(n >= 3)
        },
        Arc::new(Mutex::new(Vec::new())),
    );
    let mut live_bed = bed();
    *gateway_of(&mut live_bed) = mixed_gateway();
    with_admin(&mut live_bed, "idle", &delayed_idle, "http:7001");
    with_admin(
        &mut live_bed,
        "busy",
        &idle_admin("http:7002", 0),
        "http:7002",
    );
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let batch: SendStep = serde_yaml::from_str(
        "{ as: mixed, count: 2, open: true, ends: [{ status: 429, code: policy_hold_full }] }",
    )
    .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&batch, &mut live_bed, &client, &mut state)
        .await
        .unwrap();
    assert!(
        idle_reads.load(Ordering::SeqCst) >= 4,
        "must wait for the remaining dispatched request to arrive"
    );
    assert_eq!(seen.open_admitted.get("mixed"), Some(&2));
    open.abort_all();

    let all_413 = writing(|_| {
        let body = r#"{"error":{"code":"request_body_too_large"}}"#;
        format!(
            "HTTP/1.1 413 Payload Too Large\r\ncontent-type: application/json\r\n\
             x-smg-error-code: request_body_too_large\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut refused_bed = bed();
    *gateway_of(&mut refused_bed) = all_413;
    with_admin(
        &mut refused_bed,
        "idle",
        &idle_admin("http:7001", 0),
        "http:7001",
    );
    with_admin(
        &mut refused_bed,
        "busy",
        &idle_admin("http:7002", 0),
        "http:7002",
    );
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let oversize: SendStep =
        serde_yaml::from_str("{ as: oversize, count: 2, open: true, ends: [{ status: 413 }] }")
            .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&oversize, &mut refused_bed, &client, &mut state)
        .await
        .unwrap();
    assert_eq!(seen.open_admitted.get("oversize"), Some(&0));
    open.abort_all();

    for (status_line, header_line, body, send_yaml, expect_discount, worker_received) in [
        (
            "503 Service Unavailable",
            "x-smg-error-code: no_available_workers\r\n",
            r#"{"error":{"code":"no_available_workers"}}"#,
            "{ as: unmarked_503, count: 2, open: true, ends: [{ status: 503 }] }",
            true,
            false,
        ),
        (
            "503 Service Unavailable",
            "x-smg-routed-worker-id: http://127.0.0.1:7001\r\nx-smg-error-code: no_available_workers\r\n",
            r#"{"error":{"code":"no_available_workers"}}"#,
            "{ as: routed, count: 2, open: true, ends: [{ status: 503 }] }",
            false,
            false,
        ),
        (
            "503 Service Unavailable",
            "x-smg-preempted: true\r\nx-smg-error-code: no_available_workers\r\n",
            r#"{"error":{"code":"no_available_workers"}}"#,
            "{ as: preempted, count: 2, open: true, ends: [{ status: 503 }] }",
            false,
            false,
        ),
        (
            "500 Internal Server Error",
            "",
            r#"{"error":{"code":"generation_failed"}}"#,
            "{ as: grpc_err, count: 2, open: true, ends: [{ status: 500 }] }",
            false,
            true,
        ),
        (
            "400 Bad Request",
            "x-smg-error-code: start_generation_failed\r\n",
            r#"{"error":{"code":"start_generation_failed"}}"#,
            "{ as: grpc_400, count: 2, open: true, ends: [{ status: 400 }] }",
            false,
            true,
        ),
    ] {
        let received_ids = Arc::new(Mutex::new(Vec::<String>::new()));
        let record_ids = Arc::clone(&received_ids);
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut held = Vec::new();
            for index in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                if index == 0 {
                    if worker_received {
                        if let Some(id) = request_id_from_http(&buf[..n]) {
                            record_ids.lock().unwrap().push(id);
                        }
                    }
                    let reply = format!(
                        "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\n\
                         {header_line}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes());
                } else {
                    held.push(stream);
                }
            }
            for mut stream in held {
                let mut buf = [0_u8; 16];
                while matches!(stream.read(&mut buf), Ok(n) if n > 0) {}
            }
        });
        let step: SendStep = serde_yaml::from_str(send_yaml).unwrap();
        let open_ended = OpenEnded::default();
        let ended_watch = Arc::clone(&open_ended);
        let polls_after_end = Arc::new(AtomicUsize::new(0));
        let polls = Arc::clone(&polls_after_end);
        let send_name = step.name.clone();
        let counting_idle = mock_worker_admin(
            "http:7001",
            move |read| {
                let ended_any = ended_watch
                    .lock()
                    .unwrap()
                    .get(&send_name)
                    .is_some_and(|slots| slots.iter().any(Option::is_some));
                if read == 0 {
                    0
                } else if !ended_any || expect_discount || polls.fetch_add(1, Ordering::SeqCst) == 0
                {
                    1
                } else {
                    2
                }
            },
            received_ids,
        );
        let mut post_bed = bed();
        *gateway_of(&mut post_bed) = addr;
        with_admin(&mut post_bed, "idle", &counting_idle, "http:7001");
        with_admin(
            &mut post_bed,
            "busy",
            &idle_admin("http:7002", 0),
            "http:7002",
        );
        let mut open = JoinSet::new();
        let mut own = BTreeMap::new();
        let mut held = None;
        let mut seen = Seen::default();
        let mut state = State {
            started: Instant::now(),
            open: &mut open,
            open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
            own: &mut own,
            held: &mut held,
            seen: &mut seen,
            id_headers: &[],
            kill: None,
        };
        run(&step, &mut post_bed, &client, &mut state)
            .await
            .unwrap();
        let observed = polls_after_end.load(Ordering::SeqCst);
        if expect_discount {
            assert!(
                observed <= 1,
                "unmarked pre-dispatch refusal should reduce target to 1 ({send_yaml}), observed {observed}"
            );
        } else {
            assert!(
                observed >= 2,
                "post-dispatch ending must not reduce expected arrivals ({send_yaml}), observed {observed}"
            );
        }
        open.abort_all();
    }
}

#[tokio::test]
async fn non_held_open_send_does_not_discount_upstream_504_timeout_in_queued_batch() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use crate::bed::tests::gateway_of;

    let client = http::client().unwrap();
    let received_ids = Arc::new(Mutex::new(Vec::<String>::new()));
    let record_ids = Arc::clone(&received_ids);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let mut held = Vec::new();
        for index in 0..3 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0_u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            if index == 0 {
                if let Some(id) = request_id_from_http(&buf[..n]) {
                    record_ids.lock().unwrap().push(id);
                }
                let body = r#"{"error":{"code":"call_upstream_timeout"}}"#;
                let reply = format!(
                    "HTTP/1.1 504 Gateway Timeout\r\ncontent-type: application/json\r\n\
                     x-smg-error-code: call_upstream_timeout\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes());
            } else {
                held.push(stream);
            }
        }
        for mut stream in held {
            let mut buf = [0_u8; 16];
            while matches!(stream.read(&mut buf), Ok(n) if n > 0) {}
        }
    });
    let step: SendStep =
        serde_yaml::from_str("{ as: queued_504, count: 3, open: true, ends: [{ status: 504 }] }")
            .unwrap();
    let open_ended = OpenEnded::default();
    let ended_watch = Arc::clone(&open_ended);
    let polls_after_end = Arc::new(AtomicUsize::new(0));
    let polls = Arc::clone(&polls_after_end);
    let counting_idle = mock_worker_admin(
        "http:7001",
        move |read| {
            let ended_any = ended_watch
                .lock()
                .unwrap()
                .get("queued_504")
                .is_some_and(|slots| slots.iter().any(Option::is_some));
            if read == 0 {
                0
            } else if !ended_any || polls.fetch_add(1, Ordering::SeqCst) == 0 {
                2
            } else {
                3
            }
        },
        received_ids,
    );
    let mut live_bed = bed();
    *gateway_of(&mut live_bed) = addr;
    with_admin(&mut live_bed, "idle", &counting_idle, "http:7001");
    with_admin(
        &mut live_bed,
        "busy",
        &idle_admin("http:7002", 0),
        "http:7002",
    );
    let mut open = JoinSet::new();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&step, &mut live_bed, &client, &mut state)
        .await
        .unwrap();
    assert!(
        polls_after_end.load(Ordering::SeqCst) >= 2,
        "upstream 504 timeout must not discount the queued third request"
    );
    assert_eq!(seen.open_admitted.get("queued_504"), Some(&3));
    open.abort_all();
}

#[tokio::test]
async fn non_held_open_send_discounts_messages_header_only_and_tenant_header_refusals() {
    use crate::bed::tests::{gateway_of, writing};

    let client = http::client().unwrap();
    for (name, path, header_code, body, expected_admitted) in [
        (
            "bad_version",
            "/v1/messages",
            "invalid_anthropic_version",
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"invalid version"}}"#,
            2_u64,
        ),
        (
            "bad_tenant",
            "/v1/chat/completions",
            "invalid_tenant_header",
            r#"{"error":{"code":"invalid_tenant_header","m":"bad"}}"#,
            0_u64,
        ),
    ] {
        let reply_text = format!(
            "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\
             x-smg-error-code: {header_code}\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        let mut live_bed = bed();
        *gateway_of(&mut live_bed) = writing(move |_| reply_text.clone());
        with_admin(
            &mut live_bed,
            "idle",
            &idle_admin("http:7001", 0),
            "http:7001",
        );
        with_admin(
            &mut live_bed,
            "busy",
            &idle_admin("http:7002", 0),
            "http:7002",
        );
        let mut open = JoinSet::new();
        let open_ended = OpenEnded::default();
        let mut own = BTreeMap::new();
        let mut held = None;
        let mut seen = Seen::default();
        let step: SendStep = serde_yaml::from_str(&format!(
            "{{ as: {name}, path: {path}, count: 2, open: true, ends: [{{ status: 400 }}] }}"
        ))
        .unwrap();
        let mut state = State {
            started: Instant::now(),
            open: &mut open,
            open_ended: &open_ended,
            open_echoed: &OpenEchoed::default(),
            open_listed: &OpenListed::default(),
            own: &mut own,
            held: &mut held,
            seen: &mut seen,
            id_headers: &[],
            kill: None,
        };
        run(&step, &mut live_bed, &client, &mut state)
            .await
            .unwrap();
        assert_eq!(seen.open_admitted.get(name), Some(&expected_admitted));
        open.abort_all();
    }
}

#[tokio::test]
async fn non_held_open_send_does_not_discount_grpc_invalid_multimodal_request() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use crate::bed::tests::gateway_of;

    let client = http::client().unwrap();
    let received_ids = Arc::new(Mutex::new(Vec::<String>::new()));
    let record_ids = Arc::clone(&received_ids);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let mut held = Vec::new();
        for index in 0..3 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0_u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            if index == 0 {
                if let Some(id) = request_id_from_http(&buf[..n]) {
                    record_ids.lock().unwrap().push(format!("grpc:{id}"));
                }
                let body = r#"{"error":{"code":"invalid_multimodal_request"}}"#;
                let reply = format!(
                    "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\
                     x-smg-error-code: invalid_multimodal_request\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes());
            } else {
                held.push(stream);
            }
        }
        for mut stream in held {
            let mut buf = [0_u8; 16];
            while matches!(stream.read(&mut buf), Ok(n) if n > 0) {}
        }
    });
    let step: SendStep =
        serde_yaml::from_str("{ as: mm_400, count: 3, open: true, ends: [{ status: 400 }] }")
            .unwrap();
    let open_ended = OpenEnded::default();
    let ended_watch = Arc::clone(&open_ended);
    let polls_after_end = Arc::new(AtomicUsize::new(0));
    let polls = Arc::clone(&polls_after_end);
    let counting_idle = mock_worker_admin(
        "http:7001",
        move |read| {
            let ended_any = ended_watch
                .lock()
                .unwrap()
                .get("mm_400")
                .is_some_and(|slots| slots.iter().any(Option::is_some));
            if read == 0 {
                0
            } else if !ended_any || polls.fetch_add(1, Ordering::SeqCst) == 0 {
                2
            } else {
                3
            }
        },
        received_ids,
    );
    let mut live_bed = bed();
    *gateway_of(&mut live_bed) = addr;
    with_admin(&mut live_bed, "idle", &counting_idle, "http:7001");
    with_admin(
        &mut live_bed,
        "busy",
        &idle_admin("http:7002", 0),
        "http:7002",
    );
    let mut open = JoinSet::new();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&step, &mut live_bed, &client, &mut state)
        .await
        .unwrap();
    assert!(
        polls_after_end.load(Ordering::SeqCst) >= 2,
        "gRPC worker invalid_multimodal_request must not discount the queued third request"
    );
    open.abort_all();
}

#[tokio::test]
async fn non_held_open_send_discounts_policy_refusal_configured_as_408_or_499_and_selection_timeout(
) {
    use crate::bed::tests::{gateway_of, writing};

    let client = http::client().unwrap();
    for (name, status, status_text, code) in [
        (
            "hold_408",
            408_u16,
            "408 Request Timeout",
            "policy_hold_full",
        ),
        (
            "rate_499",
            499_u16,
            "499 Client Closed Request",
            "policy_rate_limit_exceeded",
        ),
        (
            "sel_503",
            503_u16,
            "503 Service Unavailable",
            "selection_queue_timeout",
        ),
    ] {
        let body = format!(r#"{{"error":{{"code":"{code}"}}}}"#);
        let reply_text = format!(
            "HTTP/1.1 {status_text}\r\ncontent-type: application/json\r\n\
             x-smg-error-code: {code}\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        let mut live_bed = bed();
        *gateway_of(&mut live_bed) = writing(move |_| reply_text.clone());
        with_admin(
            &mut live_bed,
            "idle",
            &idle_admin("http:7001", 0),
            "http:7001",
        );
        with_admin(
            &mut live_bed,
            "busy",
            &idle_admin("http:7002", 0),
            "http:7002",
        );
        let mut open = JoinSet::new();
        let open_ended = OpenEnded::default();
        let mut own = BTreeMap::new();
        let mut held = None;
        let mut seen = Seen::default();
        let step: SendStep = serde_yaml::from_str(&format!(
            "{{ as: {name}, count: 2, open: true, ends: [{{ status: {status}, code: {code} }}] }}"
        ))
        .unwrap();
        let mut state = State {
            started: Instant::now(),
            open: &mut open,
            open_ended: &open_ended,
            open_echoed: &OpenEchoed::default(),
            open_listed: &OpenListed::default(),
            own: &mut own,
            held: &mut held,
            seen: &mut seen,
            id_headers: &[],
            kill: None,
        };
        run(&step, &mut live_bed, &client, &mut state)
            .await
            .unwrap();
        assert_eq!(seen.open_admitted.get(name), Some(&2));
        open.abort_all();
    }
}

#[tokio::test]
async fn non_held_open_send_discounts_messages_prefill_trailing_whitespace() {
    use crate::bed::tests::{gateway_of, writing};

    let client = http::client().unwrap();
    let body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"trailing"}}"#;
    let reply_text = format!(
        "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\
         x-smg-error-code: prefill_trailing_whitespace\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    );
    let mut live_bed = bed();
    *gateway_of(&mut live_bed) = writing(move |_| reply_text.clone());
    with_admin(
        &mut live_bed,
        "idle",
        &idle_admin("http:7001", 0),
        "http:7001",
    );
    with_admin(
        &mut live_bed,
        "busy",
        &idle_admin("http:7002", 0),
        "http:7002",
    );
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let step: SendStep = serde_yaml::from_str(
        "{ as: ws_400, path: /v1/messages, count: 2, open: true, \
         ends: [{ status: 400, code: prefill_trailing_whitespace }] }",
    )
    .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&step, &mut live_bed, &client, &mut state)
        .await
        .unwrap();
    assert_eq!(seen.open_admitted.get("ws_400"), Some(&2));
    open.abort_all();
}

#[tokio::test]
async fn non_held_open_send_correlates_ambiguous_invalid_multimodal_request_with_receipts() {
    use crate::bed::tests::{gateway_of, writing};

    let client = http::client().unwrap();
    let body = r#"{"error":{"code":"invalid_multimodal_request"}}"#;
    let reply_text = format!(
        "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\
         x-smg-error-code: invalid_multimodal_request\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    );
    let mut pre_bed = bed();
    *gateway_of(&mut pre_bed) = writing(move |_| reply_text.clone());
    with_admin(
        &mut pre_bed,
        "idle",
        &idle_admin("http:7001", 0),
        "http:7001",
    );
    with_admin(
        &mut pre_bed,
        "busy",
        &idle_admin("http:7002", 0),
        "http:7002",
    );
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let step: SendStep = serde_yaml::from_str(
        "{ as: gw_mm, count: 2, open: true, \
         ends: [{ status: 400, code: invalid_multimodal_request }] }",
    )
    .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&step, &mut pre_bed, &client, &mut state).await.unwrap();
    assert_eq!(seen.open_admitted.get("gw_mm"), Some(&2));
    open.abort_all();
}

#[tokio::test]
async fn non_held_open_send_refuses_empty_body_rid_and_ambiguous_ids_at_runtime() {
    use crate::{
        bed::tests::{bed_of, gateway_of, on_port, writing},
        cell::Worker,
    };

    let client = http::client().unwrap();

    let body_413 = r#"{"error":{"code":"request_body_too_large"}}"#;
    let reply_413 = format!(
        "HTTP/1.1 413 Payload Too Large\r\ncontent-type: application/json\r\n\
         x-smg-error-code: request_body_too_large\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body_413}",
        body_413.len()
    );
    let mut http_rid_bed = bed();
    let http_413 = reply_413.clone();
    *gateway_of(&mut http_rid_bed) = writing(move |_| http_413.clone());
    with_admin(
        &mut http_rid_bed,
        "idle",
        &idle_admin("http:7001", 0),
        "http:7001",
    );
    with_admin(
        &mut http_rid_bed,
        "busy",
        &idle_admin("http:7002", 0),
        "http:7002",
    );
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let http_empty_rid: SendStep = serde_yaml::from_str(
        "{ as: http_empty_rid, count: 1, open: true, body: { model: mock-model, rid: \"\" }, \
         ends: [{ status: 413 }] }",
    )
    .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    timeout(
        Duration::from_secs(2),
        run(&http_empty_rid, &mut http_rid_bed, &client, &mut state),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(seen.open_admitted.get("http_empty_rid"), Some(&0));
    open.abort_all();

    let body_400 = r#"{"error":{"code":"invalid_multimodal_request"}}"#;
    let reply_400 = format!(
        "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\
         x-smg-error-code: invalid_multimodal_request\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body_400}",
        body_400.len()
    );
    let mut grpc_rid_bed = bed_of(&[("idle", "grpc://127.0.0.1:7001")]);
    let grpc_worker: Worker = serde_yaml::from_str("{ name: idle, wire: grpc }").unwrap();
    on_port(&mut grpc_rid_bed, "idle", 7001, &grpc_worker);
    *gateway_of(&mut grpc_rid_bed) = writing(move |_| reply_400.clone());
    with_admin(
        &mut grpc_rid_bed,
        "idle",
        &idle_admin("grpc:7001", 0),
        "grpc:7001",
    );
    let mut open = JoinSet::new();
    let open_ended = OpenEnded::default();
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    seen.receipts.grpc = grpc_worker.speaks_grpc();
    let empty_rid: SendStep = serde_yaml::from_str(
        "{ as: empty_rid, count: 1, open: true, \
         body: { model: mock-model, rid: \"\", messages: [{ role: user, content: hi }] }, \
         ends: [{ status: 400 }] }",
    )
    .unwrap();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    let err = timeout(
        Duration::from_secs(2),
        run(&empty_rid, &mut grpc_rid_bed, &client, &mut state),
    )
    .await
    .unwrap()
    .unwrap_err();
    assert!(format!("{err:#}").contains("empty `body.rid`"), "{err:#}");
    open.abort_all();

    let echoed_413 = format!(
        "HTTP/1.1 413 Payload Too Large\r\ncontent-type: application/json\r\n\
         x-smg-error-code: request_body_too_large\r\nx-request-id: shared-echo\r\n\
         content-length: {}\r\nconnection: close\r\n\r\n{body_413}",
        body_413.len()
    );
    for (send_yaml, reply, want_id) in [
        (
            "{ as: shared_413, count: 2, open: true, headers: { x-request-id: same }, \
             ends: [{ status: 413 }] }",
            reply_413,
            "same",
        ),
        (
            "{ as: echoed_413, count: 2, open: true, ends: [{ status: 413 }] }",
            echoed_413,
            "shared-echo",
        ),
    ] {
        let mut amb_bed = bed();
        *gateway_of(&mut amb_bed) = writing(move |_| reply.clone());
        with_admin(
            &mut amb_bed,
            "idle",
            &idle_admin("http:7001", 0),
            "http:7001",
        );
        with_admin(
            &mut amb_bed,
            "busy",
            &idle_admin("http:7002", 0),
            "http:7002",
        );
        let mut open = JoinSet::new();
        let open_ended = OpenEnded::default();
        let mut own = BTreeMap::new();
        let mut held = None;
        let mut seen = Seen::default();
        let step: SendStep = serde_yaml::from_str(send_yaml).unwrap();
        let mut state = State {
            started: Instant::now(),
            open: &mut open,
            open_ended: &open_ended,
            open_echoed: &OpenEchoed::default(),
            open_listed: &OpenListed::default(),
            own: &mut own,
            held: &mut held,
            seen: &mut seen,
            id_headers: &[],
            kill: None,
        };
        let err = timeout(
            Duration::from_secs(2),
            run(&step, &mut amb_bed, &client, &mut state),
        )
        .await
        .unwrap()
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("cannot match ended open request") && msg.contains(want_id),
            "{send_yaml}: {msg}"
        );
        open.abort_all();
    }
}

#[test]
fn needed_after_ended_handles_pair_sides_stale_index_and_timeout_targets() {
    use crate::{
        bed::tests::{bed_of, on_port},
        cell::Worker,
        receipts::Receipt,
    };

    let mut pd = bed_of(&[
        ("p", "http://127.0.0.1:7001"),
        ("d", "http://127.0.0.1:7002"),
    ]);
    let prefill: Worker = serde_yaml::from_str("{ name: p, role: prefill }").unwrap();
    let decode: Worker = serde_yaml::from_str("{ name: d, role: decode }").unwrap();
    on_port(&mut pd, "p", 7001, &prefill);
    on_port(&mut pd, "d", 7002, &decode);

    let mut receipts = Receipts::default();
    let id0 = receipts.issue("pair", 0, None, true, None, None);
    let _id1 = receipts.issue("pair", 1, None, true, None, None);
    assert!(
        receipts.correlation_of("pair", 0).is_err(),
        "stale index before ingest must fail closed"
    );
    receipts.ingest([Receipt {
        worker: "p".to_string(),
        role: Some("prefill".to_string()),
        seq: 1,
        arrived_unix_ns: 1,
        request_id: id0.clone(),
        x_request_id: Some(id0),
    }]);
    let ending = |pre_admission| ListedEnding { pre_admission };
    assert_eq!(
        needed_after_ended(
            &pd,
            "pair",
            CountTarget::PairFleet,
            2,
            &[(0, ending(false))],
            &receipts,
        )
        .unwrap(),
        (2, 1)
    );
    assert_eq!(
        needed_after_ended(
            &pd,
            "pair",
            CountTarget::PairFleet,
            2,
            &[(1, ending(false))],
            &receipts,
        )
        .unwrap(),
        (1, 1)
    );

    let mut shared = Receipts::default();
    let _ = shared.issue("dup", 0, None, true, Some("same"), None);
    let _ = shared.issue("dup", 1, None, true, Some("same"), None);
    shared.ingest([]);
    let err = needed_after_ended(
        &pd,
        "dup",
        CountTarget::PairFleet,
        2,
        &[(0, ending(true))],
        &shared,
    )
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("cannot match ended open request 1"),
        "{err:#}"
    );

    assert_eq!(
        timeout_target(CountTarget::SingleFleet, (1, 2)),
        "the 1 open requests"
    );
    assert_eq!(
        timeout_target(CountTarget::PairFleet, (2, 1)),
        "2 prefill and 1 decode open requests"
    );
}

#[tokio::test]
async fn in_turn_records_per_request_encode_deltas_on_epd_beds() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let e1_count = Arc::new(AtomicU64::new(0));
    let e2_count = Arc::new(AtomicU64::new(0));
    let e1_gw = Arc::clone(&e1_count);
    let e2_gw = Arc::clone(&e2_count);
    let gw = serving(move |hit| {
        match hit {
            0 => {
                e1_gw.fetch_add(1, Ordering::SeqCst);
            }
            1 => {
                e2_gw.fetch_add(1, Ordering::SeqCst);
            }
            _ => {}
        }
        json!({ "ok": true })
    });
    let e1_rd = Arc::clone(&e1_count);
    let e1_admin = serving(
        move |_| json!({ "workers": [{ "worker": "grpc:7001", "requests": 0, "encodes": e1_rd.load(Ordering::SeqCst) }] }),
    );
    let e2_rd = Arc::clone(&e2_count);
    let e2_admin = serving(
        move |_| json!({ "workers": [{ "worker": "grpc:7002", "requests": 0, "encodes": e2_rd.load(Ordering::SeqCst) }] }),
    );

    let mut bed = bed_of(&[
        ("e1", "grpc://127.0.0.1:7001"),
        ("e2", "grpc://127.0.0.1:7002"),
        ("p1", "grpc://127.0.0.1:7003"),
        ("d1", "grpc://127.0.0.1:7004"),
    ]);
    with_role(&mut bed, "e1", Role::Encode);
    with_role(&mut bed, "e2", Role::Encode);
    with_role(&mut bed, "p1", Role::Prefill);
    with_role(&mut bed, "d1", Role::Decode);
    with_admin(&mut bed, "e1", &e1_admin, "grpc:7001");
    with_admin(&mut bed, "e2", &e2_admin, "grpc:7002");
    *gateway_of(&mut bed) = gw;

    let send: SendStep = serde_yaml::from_str("{ as: burst, count: 3 }").unwrap();
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let open_ended = Arc::new(Mutex::new(BTreeMap::new()));
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    run(&send, &mut bed, &client, &mut state).await.unwrap();
    let got = &seen.answers["burst"];
    assert_eq!(got[0].encodes, ["e1"]);
    assert_eq!(got[1].encodes, ["e2"]);
    assert!(got[2].encodes.is_empty());
}

#[tokio::test]
async fn failed_encode_counter_read_keeps_sent_answers_and_skips_unsent_receipts() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let client = http::client().unwrap();
    let send: SendStep = serde_yaml::from_str("{ as: burst, count: 3 }").unwrap();

    // Case 1: baseline encoder counter read fails before any request is sent.
    let mut bed = bed_of(&[
        ("e1", "grpc://127.0.0.1:7001"),
        ("p1", "grpc://127.0.0.1:7003"),
        ("d1", "grpc://127.0.0.1:7004"),
    ]);
    with_role(&mut bed, "e1", Role::Encode);
    with_role(&mut bed, "p1", Role::Prefill);
    with_role(&mut bed, "d1", Role::Decode);
    with_admin(&mut bed, "e1", &hanging_up(""), "grpc:7001");
    *gateway_of(&mut bed) = serving(|_| json!({ "ok": true }));

    let mut open = JoinSet::new();
    let open_ended = Arc::new(Mutex::new(BTreeMap::new()));
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    assert!(run(&send, &mut bed, &client, &mut state).await.is_err());
    assert!(
        seen.receipts.sent.is_empty(),
        "baseline failure must register no unsent requests: {:?}",
        seen.receipts.sent
    );
    assert!(seen.answers.is_empty());

    // Case 2: encoder counter read succeeds for baseline + req 0, then fails after req 1.
    let e1_count = Arc::new(AtomicU64::new(0));
    let e1_gw = Arc::clone(&e1_count);
    let gw = writing(move |hit| {
        e1_gw.fetch_add(1, Ordering::SeqCst);
        let body = r#"{"ok":true}"#;
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
             x-request-id: echoed-{hit}\r\n\
             x-smg-routed-worker-id: grpc://127.0.0.1:7004\r\n\
             content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let e1_rd = Arc::clone(&e1_count);
    let e1_admin = writing(move |hit| {
        if hit >= 2 {
            return "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                .to_string();
        }
        let body = json!({
            "workers": [{ "worker": "grpc:7001", "requests": 0, "encodes": e1_rd.load(Ordering::SeqCst) }]
        })
        .to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
             content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    with_admin(&mut bed, "e1", &e1_admin, "grpc:7001");
    *gateway_of(&mut bed) = gw;

    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    assert!(run(&send, &mut bed, &client, &mut state).await.is_err());
    assert_eq!(seen.receipts.sent.len(), 2, "req 2 was never sent");
    assert_eq!(seen.receipts.sent[0].effective_id(), "echoed-0");
    assert_eq!(seen.receipts.sent[1].effective_id(), "echoed-1");
    let got = &seen.answers["burst"];
    assert_eq!(got.len(), 2, "both completed replies must be persisted");
    assert_eq!(got[0].worker.as_deref(), Some("d1"));
    assert_eq!(got[0].encodes, ["e1"]);
    assert!(!got[0].encodes_incomplete);
    assert_eq!(got[1].worker.as_deref(), Some("d1"));
    assert!(got[1].encodes_incomplete);
}

#[tokio::test]
async fn partial_encode_counter_failure_persists_observed_delta_and_marks_incomplete() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let e1_count = Arc::new(AtomicU64::new(0));
    let e1_gw = Arc::clone(&e1_count);
    let gw = serving(move |_| {
        e1_gw.fetch_add(1, Ordering::SeqCst);
        json!({ "ok": true })
    });
    let e1_rd = Arc::clone(&e1_count);
    let e1_admin = serving(move |_| {
        json!({
            "workers": [{ "worker": "grpc:7001", "requests": 0, "encodes": e1_rd.load(Ordering::SeqCst) }]
        })
    });
    let e2_admin = writing(move |hit| {
        if hit == 0 {
            let body =
                json!({ "workers": [{ "worker": "grpc:7002", "requests": 0, "encodes": 0 }] })
                    .to_string();
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                 content-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            )
        } else {
            "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                .to_string()
        }
    });

    let mut bed = bed_of(&[
        ("e1", "grpc://127.0.0.1:7001"),
        ("e2", "grpc://127.0.0.1:7002"),
        ("p1", "grpc://127.0.0.1:7003"),
        ("d1", "grpc://127.0.0.1:7004"),
    ]);
    with_role(&mut bed, "e1", Role::Encode);
    with_role(&mut bed, "e2", Role::Encode);
    with_role(&mut bed, "p1", Role::Prefill);
    with_role(&mut bed, "d1", Role::Decode);
    with_admin(&mut bed, "e1", &e1_admin, "grpc:7001");
    with_admin(&mut bed, "e2", &e2_admin, "grpc:7002");
    *gateway_of(&mut bed) = gw;

    let send: SendStep = serde_yaml::from_str("{ as: burst, count: 2 }").unwrap();
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let open_ended = Arc::new(Mutex::new(BTreeMap::new()));
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        open_echoed: &OpenEchoed::default(),
        open_listed: &OpenListed::default(),
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
        kill: None,
    };
    assert!(run(&send, &mut bed, &client, &mut state).await.is_err());
    let got = &seen.answers["burst"];
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].encodes, ["e1"]);
    assert!(got[0].encodes_incomplete);
    let serialized = serde_json::to_value(&got[0]).unwrap();
    assert_eq!(serialized["encodes_incomplete"], json!(true));
}

#[test]
fn custom_selected_request_id_echo_does_not_collide_with_forwarded_http_header() {
    let bed = bed();
    let client = http::client().unwrap();
    let id_headers = vec!["x-correlation-id".to_string(), "x-request-id".to_string()];
    let mut receipts = Receipts::default();

    let s1: SendStep = serde_yaml::from_str(
        "{ as: s1, headers: { x-request-id: \" dup\", x-correlation-id: c1 } }",
    )
    .unwrap();
    let s2: SendStep = serde_yaml::from_str(
        "{ as: s2, headers: { x-request-id: \"bad id\", x-correlation-id: dup } }",
    )
    .unwrap();
    requests(&s1, &id_headers, &bed, &client, &mut receipts).unwrap();
    requests(&s2, &id_headers, &bed, &client, &mut receipts).unwrap();
    receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("bad id".to_string()),
        },
    ]);
    assert_eq!(
        receipts.ambiguity(" dup"),
        None,
        "custom-header echo `dup` must not make uniquely forwarded HTTP header `dup` ambiguous"
    );
    assert_eq!(receipts.attempts(" dup"), 1);
    assert_eq!(receipts.ambiguity("bad id"), None);
    assert_eq!(receipts.attempts("bad id"), 1);

    // When neither configured header matches (`--request-id-headers x-alt`), middleware also
    // leaves `x-request-id` unrewritten and echoes a fresh ID; that echo must not collide either.
    let alt_only = vec!["x-alt".to_string()];
    let mut alt_receipts = Receipts::default();
    let s1_alt: SendStep =
        serde_yaml::from_str("{ as: s1, headers: { x-request-id: \" dup\" } }").unwrap();
    let s2_alt: SendStep =
        serde_yaml::from_str("{ as: s2, headers: { x-request-id: \"bad id\" } }").unwrap();
    requests(&s1_alt, &alt_only, &bed, &client, &mut alt_receipts).unwrap();
    requests(&s2_alt, &alt_only, &bed, &client, &mut alt_receipts).unwrap();
    alt_receipts.rebind("s2", 0, "dup");
    alt_receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("bad id".to_string()),
        },
    ]);
    assert_eq!(
        alt_receipts.ambiguity(" dup"),
        None,
        "echo when no configured header matched must not collide with forwarded `x-request-id`"
    );
    assert_eq!(alt_receipts.attempts(" dup"), 1);

    // Converse: when `x-request-id` itself IS selected and rewritten to `dup`, both owners share `dup`.
    let default_headers = vec!["x-request-id".to_string()];
    let mut rewritten = Receipts::default();
    requests(&s1_alt, &default_headers, &bed, &client, &mut rewritten).unwrap();
    requests(&s2_alt, &default_headers, &bed, &client, &mut rewritten).unwrap();
    rewritten.rebind("s2", 0, "dup");
    rewritten.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("dup".to_string()),
        },
    ]);
    assert_eq!(
        rewritten.unmatched.len(),
        2,
        "shared rewritten HTTP key `dup` must leave both receipts unmatched"
    );
    assert!(
        rewritten.ambiguity(" dup").is_some(),
        "rewritten `x-request-id` echo `dup` must still flag ambiguity with trimmed `\" dup\"`"
    );
    assert!(rewritten.ambiguity("bad id").is_some());
}

#[test]
fn rewritten_invalid_x_request_id_does_not_claim_rejected_raw_http_key() {
    let bed = bed();
    let client = http::client().unwrap();
    let id_headers = vec!["x-correlation-id".to_string(), "x-request-id".to_string()];

    // Closed / echoed: s1 selects and rewrites invalid `x-request-id: "bad id"` to a fresh ID;
    // s2 selects `x-correlation-id: c2`, so hyper forwards trimmed `x-request-id: "bad id"`.
    let mut receipts = Receipts::default();
    let s1: SendStep =
        serde_yaml::from_str("{ as: s1, headers: { x-request-id: \"bad id\" } }").unwrap();
    let s2: SendStep = serde_yaml::from_str(
        "{ as: s2, headers: { x-request-id: \" bad id\", x-correlation-id: c2 } }",
    )
    .unwrap();
    requests(&s1, &id_headers, &bed, &client, &mut receipts).unwrap();
    requests(&s2, &id_headers, &bed, &client, &mut receipts).unwrap();
    receipts.rebind("s1", 0, "chatcmpl-fresh");
    receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("chatcmpl-fresh".to_string()),
        },
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("bad id".to_string()),
        },
    ]);
    assert_eq!(
        receipts.ambiguity(" bad id"),
        None,
        "forwarded trimmed `\" bad id\"` must not collide with rewritten `\"bad id\"`"
    );
    assert_eq!(receipts.attempts(" bad id"), 1);
    assert_eq!(
        receipts.ambiguity("bad id"),
        None,
        "rewritten invalid `x-request-id` must not retain its rejected raw HTTP key"
    );
    assert_eq!(receipts.attempts("bad id"), 1);
    assert_eq!(receipts.unmatched.len(), 0);

    // Unechoed open variant: even before s1 echoes, its rewritten invalid `x-request-id` never
    // reaches the worker as `"bad id"`, so s2's forwarded `"bad id"` still matches uniquely.
    let mut open_receipts = Receipts::default();
    let s1_open: SendStep =
        serde_yaml::from_str("{ as: s1, open: true, headers: { x-request-id: \"bad id\" } }")
            .unwrap();
    requests(&s1_open, &id_headers, &bed, &client, &mut open_receipts).unwrap();
    requests(&s2, &id_headers, &bed, &client, &mut open_receipts).unwrap();
    open_receipts.ingest([
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("chatcmpl-fresh".to_string()),
        },
        crate::receipts::Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("bad id".to_string()),
        },
    ]);
    assert_eq!(open_receipts.unmatched.len(), 1);
    assert_eq!(open_receipts.ambiguity(" bad id"), None);
    assert_eq!(open_receipts.attempts(" bad id"), 1);
}
