use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use tokio::time::timeout;

use super::*;
use crate::{
    bed::tests::{add_gateway, bed_of, hanging_up, serving, with_admin, writing},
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
        requests(&send(text), &one, &client)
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
    assert!(requests(&send("{ as: lost, to: gone }"), &one, &client).is_err());

    let mut two = bed();
    add_gateway(
        &mut two,
        "g2",
        "http://127.0.0.1:7100",
        "http://127.0.0.1:7101/metrics",
    );
    let via_g2 = requests(&send("{ as: second, via: g2 }"), &two, &client)
        .unwrap()
        .into_iter()
        .next()
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(
        via_g2.url().as_str(),
        "http://127.0.0.1:7100/v1/chat/completions"
    );
    assert!(requests(&send("{ as: lost, via: gone }"), &two, &client).is_err());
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

#[tokio::test]
async fn requests_sent_together_are_answered_in_their_own_order_and_one_hung_up_on_has_no_answer() {
    // A server that ends every connection with no answer.
    let address = hanging_up("");
    let client = http::client().unwrap();
    let lost = || client.post(format!("{address}/v1/chat/completions"));
    let started = Instant::now();
    let answers = together(vec![lost(), lost(), lost()], started).await;
    assert_eq!(answers.len(), 3);
    for answer in &answers {
        assert_eq!(answer.status, 0, "{answer:?}");
        assert!(answer.in_short().starts_with("no answer ("), "{answer:?}");
    }
    assert_eq!(in_turn(vec![lost()], started).await.len(), 1);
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
    let request = client.post(&refusing);
    open.spawn(async move {
        held_open("backlog".to_string(), 1, request)
            .await
            .map_err(Failure::Behavior)
    });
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
    let request = client.post(&refusing);
    let failed = open.spawn(async move {
        held_open("backlog".to_string(), 0, request)
            .await
            .map_err(Failure::Behavior)
    });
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

#[tokio::test]
async fn direct_worker_transport_failures_are_harness_errors_not_recorded_answers() {
    for mode in ["", ", at_once: true"] {
        let worker = hanging_up("");
        let admin = serving(|_| json!({ "workers": [{ "worker": "http:7001", "requests": 0 }] }));
        let mut bed = bed_of(&[("only", &worker)]);
        with_admin(&mut bed, "only", &admin, "http:7001");
        let client = http::client().unwrap();
        let step: SendStep =
            serde_yaml::from_str(&format!("{{ as: direct, to: only, count: 2{mode} }}")).unwrap();
        let mut open = JoinSet::new();
        let open_ended = OpenEnded::default();
        let mut own = BTreeMap::new();
        let mut held = None;
        let mut seen = Seen::default();
        let err = run(
            &step,
            &mut bed,
            &client,
            Instant::now(),
            &mut open,
            &open_ended,
            &mut own,
            &mut held,
            &mut seen,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Failure::Harness(_)),
            "expected Harness failure for mode `{mode}`, got: {err:?}"
        );
        assert!(seen.answers.is_empty(), "{:?}", seen.answers);
    }
}

#[tokio::test]
async fn a_stalled_worker_count_read_after_an_initial_poll_is_a_harness_error() {
    let admin = writing(|read| {
        if read == 0 {
            let body = json!({ "workers": [{ "worker": "http:7002", "requests": 0 }] }).to_string();
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        } else {
            std::thread::sleep(Duration::from_secs(12));
            String::new()
        }
    });
    let mut bed = bed();
    with_admin(&mut bed, "busy", &admin, "http:7002");
    with_admin(
        &mut bed,
        "idle",
        &serving(|_| json!({ "workers": [{ "worker": "http:7001", "requests": 0 }] })),
        "http:7001",
    );
    let client = http::client().unwrap();
    let err = until_counted(&mut bed, &client, &mut JoinSet::new(), None, 1, 1)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Failure::Harness(_)),
        "stalled worker count read after initial poll must be Harness, got: {err:?}"
    );
}

#[tokio::test]
async fn until_counted_handles_boundary_reads_and_late_matches_after_open_joins() {
    let client = http::client().unwrap();

    // 1. A healthy worker-count read crossing the deadline after a timely mismatch stays Behavior.
    let count_reads = Arc::new(AtomicUsize::new(0));
    let seen_reads = Arc::clone(&count_reads);
    let slow_zero = writing(move |read| {
        seen_reads.fetch_add(1, Ordering::SeqCst);
        if read > 0 {
            std::thread::sleep(Duration::from_millis(120));
        }
        let body = json!({ "workers": [{ "worker": "http:7002", "requests": 0 }] }).to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut bed_miss = bed();
    with_admin(&mut bed_miss, "busy", &slow_zero, "http:7002");
    with_admin(
        &mut bed_miss,
        "idle",
        &serving(|_| json!({ "workers": [{ "worker": "http:7001", "requests": 0 }] })),
        "http:7001",
    );
    let err = until_counted_within(
        &mut bed_miss,
        &client,
        &mut JoinSet::new(),
        None,
        1,
        1,
        Duration::from_millis(120),
    )
    .await
    .unwrap_err();
    assert!(
        count_reads.load(Ordering::SeqCst) >= 2,
        "expected a second worker-count read crossing the deadline"
    );
    assert!(
        matches!(err, Failure::Behavior(_)),
        "healthy count read crossing deadline after mismatch must stay Behavior, got: {err:?}"
    );

    // 2. A matching worker count completed after the deadline while draining ready open joins
    // must return Harness rather than passing the step.
    let mut open = JoinSet::new();
    let mut handles = Vec::new();
    for _ in 0..200 {
        handles.push(open.spawn(async { Ok(()) }));
    }
    while handles.iter().any(|handle| !handle.is_finished()) {
        tokio::task::yield_now().await;
    }
    let mut bed_hit = bed();
    with_admin(
        &mut bed_hit,
        "busy",
        &serving(|_| json!({ "workers": [{ "worker": "http:7002", "requests": 1 }] })),
        "http:7002",
    );
    with_admin(
        &mut bed_hit,
        "idle",
        &serving(|_| json!({ "workers": [{ "worker": "http:7001", "requests": 0 }] })),
        "http:7001",
    );
    let mut blocker = JoinSet::new();
    blocker.spawn(async {
        std::thread::sleep(Duration::from_millis(80));
    });
    let err = until_counted_within(
        &mut bed_hit,
        &client,
        &mut open,
        None,
        1,
        1,
        Duration::from_millis(40),
    )
    .await
    .expect_err("count read completing past deadline must not pass the step");
    blocker.join_next().await;
    assert!(
        matches!(err, Failure::Harness(_)),
        "late count match after draining open joins must be Harness, got: {err:?}"
    );
}
