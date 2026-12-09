use super::*;
use crate::{bed::tests::bed_of, cell::Bound};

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
    let send = |text: &str| -> Send { serde_yaml::from_str(text).unwrap() };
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

#[test]
fn an_answer_names_its_worker_by_the_gateways_header_or_by_where_it_was_sent() {
    let bed = bed();
    let send = |text: &str| -> Send { serde_yaml::from_str(text).unwrap() };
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
async fn requests_sent_together_are_answered_in_their_own_order_and_a_dead_address_gives_no_answer()
{
    // Nothing listens on a port that was just bound and let go.
    let port = {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.local_addr().unwrap().port()
    };
    let client = http::client().unwrap();
    let dead = || client.post(format!("http://127.0.0.1:{port}/v1/chat/completions"));
    let answers = together(vec![dead(), dead(), dead()]).await;
    assert_eq!(answers.len(), 3);
    for answer in &answers {
        assert_eq!(answer.status, 0, "{answer:?}");
        assert!(answer.in_short().starts_with("no answer ("), "{answer:?}");
    }
    assert_eq!(in_turn(vec![dead()]).await.len(), 1);
}
