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
    until_counted(
        &mut bed,
        &client,
        &mut JoinSet::new(),
        CountTarget::Worker("busy"),
        (0, 0),
        3,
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
    until_counted(
        &mut bed,
        &client,
        &mut JoinSet::new(),
        CountTarget::SingleFleet,
        (0, 0),
        4,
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
    open.spawn(held_open("backlog".to_string(), 1, client.post(&refusing)));
    let refused = until_counted(
        &mut bed,
        &client,
        &mut open,
        CountTarget::Worker("busy"),
        (0, 0),
        1,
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
    let failed = open.spawn(held_open("backlog".to_string(), 0, client.post(&refusing)));
    let finished = async {
        while !failed.is_finished() {
            sleep(POLL).await;
        }
    };
    timeout(COUNT_TIMEOUT, finished).await.unwrap();
    let refused = until_counted(
        &mut bed,
        &client,
        &mut open,
        CountTarget::Worker("busy"),
        (0, 0),
        1,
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
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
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
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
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
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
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
    let open_ended = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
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
    let open_ended = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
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
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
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
    let open_ended = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
    let mut own = BTreeMap::new();
    let mut held = None;
    let mut seen = Seen::default();
    let mut state = State {
        started: Instant::now(),
        open: &mut open,
        open_ended: &open_ended,
        own: &mut own,
        held: &mut held,
        seen: &mut seen,
        id_headers: &[],
    };
    assert!(run(&send, &mut bed, &client, &mut state).await.is_err());
    let got = &seen.answers["burst"];
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].encodes, ["e1"]);
    assert!(got[0].encodes_incomplete);
    let serialized = serde_json::to_value(&got[0]).unwrap();
    assert_eq!(serialized["encodes_incomplete"], json!(true));
}
