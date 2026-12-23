use std::{sync::Mutex, time::Duration};

use http_body_util::BodyExt;
use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
};
use serde_json::{json, Value};
use smg_grand_central::document::{AppliedSpec, PolicySpec};

use super::{
    tests::{plain_worker, streaming_router},
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::common::{
        place_request::callers::limiting_tokens_on,
        placement::{
            hold::limited_spec,
            tests::{engine_on, hearing_engine_on, Heard},
        },
    },
    server::http_client,
    tenant::TenantKey,
};

#[derive(Clone, Copy)]
pub(crate) enum Writes {
    NoMember,
    Null,
    NullOnceAsked,
}

const FRAME: &str =
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9}}\n\n";

pub(crate) fn stream_of(writes: Writes, asked: bool) -> String {
    let null = match writes {
        Writes::NoMember => false,
        Writes::Null => true,
        Writes::NullOnceAsked => asked,
    };
    let member = if null { ",\"usage\":null" } else { "" };
    let frame = if asked { FRAME } else { "" };
    format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"a\"}}}}]{member}}}\n\n\
         {frame}data: [DONE]\n\n"
    )
}

pub(crate) type Sent = Arc<Mutex<Vec<Value>>>;

pub(crate) fn streaming_worker(writes: Writes) -> (axum::Router, Sent) {
    let sent = Sent::default();
    let log = Arc::clone(&sent);
    let app = axum::Router::new().fallback(axum::routing::any(move |body: Bytes| {
        let log = Arc::clone(&log);
        async move {
            let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let asked = body["stream_options"]["include_usage"] == json!(true);
            log.lock().expect("the sent bodies").push(body);
            (
                [(CONTENT_TYPE, "text/event-stream")],
                stream_of(writes, asked),
            )
        }
    }));
    (app, sent)
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn router_over_a_worker_that(writes: Writes) -> (Router, Sent) {
    let (app, sent) = streaming_worker(writes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let workers = vec![plain_worker(&url)];
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    (router, sent)
}

async fn read(response: Response) -> String {
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.expect("the body");
    String::from_utf8(body.to_bytes().to_vec()).expect("an event stream")
}

async fn chat_stream(router: &Router, options: Option<Value>) -> String {
    let mut written = json!({
        "model": "m",
        "stream": true,
        "messages": [{"role": "user", "content": "hello"}],
    });
    if let Some(options) = options {
        written["stream_options"] = options;
    }
    let request: ChatCompletionRequest = serde_json::from_value(written).expect("a chat request");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let response = router.route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID);
    read(response.await).await
}

fn options_sent(sent: &Sent) -> Option<Value> {
    let sent = sent.lock().expect("the sent bodies");
    let body = sent.last().expect("a request reached the worker");
    body.get("stream_options").cloned()
}

async fn end_heard(heard: &Heard, ends: usize) -> String {
    let completed = |heard: &Heard| -> Vec<String> {
        let heard = heard.lock().expect("the stage heard");
        let ends = heard.iter().filter(|word| word.starts_with("completed"));
        ends.cloned().collect()
    };
    for _ in 0..2_000 {
        if completed(heard).len() >= ends {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    completed(heard).pop().unwrap_or_default()
}

#[tokio::test]
async fn a_chat_streams_worker_is_asked_for_the_usage_frame_under_a_limit_of_tokens() {
    for writes in [Writes::NoMember, Writes::Null] {
        let (router, sent) = router_over_a_worker_that(writes).await;
        let heard = hearing_engine_on(&router.policy_registry);
        let unasked = stream_of(writes, false);
        let asked = json!({"include_usage": true});

        assert_eq!(chat_stream(&router, None).await, unasked);
        assert_eq!(options_sent(&sent), None);
        assert_eq!(end_heard(&heard, 1).await, "completed Ok 200");

        limiting_tokens_on(&router.policy_registry);
        assert_eq!(chat_stream(&router, None).await, unasked);
        assert_eq!(options_sent(&sent), Some(asked.clone()));
        assert_eq!(end_heard(&heard, 2).await, "completed Ok 200 in 7 out 9");

        let set = json!({"continuous_usage_stats": true});
        assert_eq!(chat_stream(&router, Some(set)).await, unasked);
        assert_eq!(options_sent(&sent), Some(asked));

        let own = json!({"include_usage": true, "continuous_usage_stats": true});
        let read = chat_stream(&router, Some(own.clone())).await;
        assert_eq!(read, stream_of(writes, true));
        assert_eq!(options_sent(&sent), Some(own));
        assert_eq!(end_heard(&heard, 4).await, "completed Ok 200 in 7 out 9");
    }
}

#[tokio::test]
async fn a_client_reads_the_null_member_that_its_worker_writes_once_asked() {
    let (router, sent) = router_over_a_worker_that(Writes::NullOnceAsked).await;
    let heard = hearing_engine_on(&router.policy_registry);
    let unasked = stream_of(Writes::NullOnceAsked, false);

    assert_eq!(chat_stream(&router, None).await, unasked);
    assert_eq!(options_sent(&sent), None);
    assert_eq!(end_heard(&heard, 1).await, "completed Ok 200");

    limiting_tokens_on(&router.policy_registry);
    let read = chat_stream(&router, None).await;
    assert_eq!(options_sent(&sent), Some(json!({"include_usage": true})));
    assert_eq!(
        read,
        stream_of(Writes::NullOnceAsked, true).replace(FRAME, "")
    );
    assert_ne!(read, unasked);
    assert!(read.contains("\"usage\":null") && !read.contains("prompt_tokens"));
    assert_eq!(end_heard(&heard, 2).await, "completed Ok 200 in 7 out 9");
}

#[tokio::test]
async fn a_spec_whose_admission_limits_tokens_asks_a_chat_streams_worker() {
    let rounds = [
        ("requests_per_minute", None),
        ("tokens_per_minute", Some(json!({"include_usage": true}))),
    ];
    for (unit, asked) in rounds {
        let (router, sent) = router_over_a_worker_that(Writes::NoMember).await;
        let document = PolicySpec::preset("round_robin").expect("a stock preset");
        let limits = json!([{"by": "admission", unit: 1_000_000, "mode": "enforce"}]);
        let spec = AppliedSpec::validate(&limited_spec(document, limits));
        engine_on(&router.policy_registry, spec.expect("a valid document"));

        let read = chat_stream(&router, None).await;
        assert_eq!(read, stream_of(Writes::NoMember, false), "{unit}");
        assert_eq!(options_sent(&sent), asked, "{unit}");
    }
}

#[tokio::test]
async fn a_completions_streams_worker_is_asked_and_no_other_requests() {
    let (router, sent) = router_over_a_worker_that(Writes::NoMember).await;
    let _heard = hearing_engine_on(&router.policy_registry);
    limiting_tokens_on(&router.policy_registry);
    let unasked = stream_of(Writes::NoMember, false);
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let completion = |stream: bool| -> CompletionRequest {
        let written = json!({"model": "m", "prompt": "hello", "stream": stream});
        serde_json::from_value(written).expect("a completions request")
    };

    let streamed = router.route_completion(None, &tenant, completion(true), UNKNOWN_MODEL_ID);
    assert_eq!(read(streamed.await).await, unasked);
    assert_eq!(options_sent(&sent), Some(json!({"include_usage": true})));

    let whole = router.route_completion(None, &tenant, completion(false), UNKNOWN_MODEL_ID);
    drop(whole.await);
    assert_eq!(options_sent(&sent), None);

    let written = json!({"text": "hello", "stream": true});
    let generate: GenerateRequest = serde_json::from_value(written).expect("a generate request");
    let streamed = router.route_typed_request(None, None, generate, "/generate", UNKNOWN_MODEL_ID);
    assert_eq!(read(streamed.await).await, unasked);
    assert_eq!(options_sent(&sent), None);
}

#[tokio::test]
async fn an_asked_stream_is_kept_where_nobody_reads_its_usage() {
    let (router, sent) = router_over_a_worker_that(Writes::NoMember).await;
    limiting_tokens_on(&router.policy_registry);

    let read = chat_stream(&router, None).await;
    assert_eq!(read, stream_of(Writes::NoMember, false));
    assert_eq!(options_sent(&sent), Some(json!({"include_usage": true})));
}

#[tokio::test]
async fn latency_feedback_collects_reported_http_usage_without_admission_limits() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use openai_protocol::worker::WorkerStatus;
    use smg_grand_central::{
        engine::{worker_id, Candidate, RequestFacts, Scorer, TieBand},
        stages::{Lifecycle, StageRegistry},
        tracking::{EventKind, EventSet, Lease, Outcome},
    };

    use crate::routers::common::placement::Stated;

    #[derive(Debug)]
    struct Seen(Arc<Mutex<Vec<(u32, u32, u32)>>>);
    impl Lifecycle for Seen {
        fn on_completed(&self, _: &Lease, o: &Outcome) {
            self.0
                .lock()
                .expect("seen")
                .push((o.tokens_in, o.tokens_out, o.tokens_cached));
        }
        fn hears(&self) -> EventSet {
            EventSet::NONE.with(EventKind::Completed)
        }
    }
    impl Scorer for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    const WHOLE: &str = r#"{"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":100}}}"#;
    const STREAMED: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                            data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":100}}}\n\n\
                            data: [DONE]\n\n";

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_usage_worker(
        delay: Duration,
        content_type: &'static str,
        payload: &'static str,
    ) -> (String, Arc<AtomicUsize>, Sent) {
        let hits = Arc::new(AtomicUsize::new(0));
        let sent = Sent::default();
        let (h, s) = (Arc::clone(&hits), Arc::clone(&sent));
        let app = axum::Router::new().fallback(axum::routing::any(move |body: Bytes| {
            let (h, s) = (Arc::clone(&h), Arc::clone(&s));
            async move {
                h.fetch_add(1, Ordering::Relaxed);
                let parsed = serde_json::from_slice(&body).unwrap_or(Value::Null);
                s.lock().expect("sent").push(parsed);
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                ([(CONTENT_TYPE, content_type)], payload)
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (url, hits, sent)
    }

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [
                    {"latency-feedback": {"decay_ms": 0}},
                    {"seen": {"weight": 0.0001}}
                ],
                "pick": "best"
            }
        },
        "bindings": [{"match": {"model": "*"}, "profile": "p"}]
    }))
    .expect("valid policy doc");

    for (streamed, content_type, payload) in [
        (false, "application/json", WHOLE),
        (true, "text/event-stream", STREAMED),
    ] {
        let (fast_url, fast_hits, fast_sent) =
            spawn_usage_worker(Duration::ZERO, content_type, payload).await;
        // Keep the slow worker well over 2.7x slower than fast under parallel test load.
        let (slow_url, slow_hits, slow_sent) =
            spawn_usage_worker(Duration::from_millis(1_000), content_type, payload).await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
            1024 * 1024,
            vec![plain_worker(&fast_url), plain_worker(&slow_url)],
        );
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("seen", move || Box::new(Seen(Arc::clone(&sink))))
            .expect("register seen");
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
        engine_on(&router.policy_registry, spec);

        let callers = router.policy_registry.callers();
        assert!(callers.reads_usage(), "streamed={streamed}");
        assert!(!callers.limits_tokens(), "streamed={streamed}");
        assert_eq!(
            callers.states_unread(Stated::nothing(), || panic!("no caller lookup")),
            Some(Stated::nothing()),
            "streamed={streamed}"
        );

        let send_one = || {
            let router = &router;
            async move {
                let req: ChatCompletionRequest = serde_json::from_value(json!({
                    "model": "m",
                    "stream": streamed,
                    "messages": [{"role": "user", "content": "hello"}],
                }))
                .expect("chat request");
                let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
                let resp = router
                    .route_chat(None, &tenant, Arc::new(req), UNKNOWN_MODEL_ID)
                    .await;
                let _ = read(resp).await;
            }
        };
        let wait_seen = |want: usize| {
            let seen = Arc::clone(&seen);
            async move {
                for _ in 0..1_000 {
                    if seen.lock().expect("seen").len() >= want {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        };

        let all = router.worker_registry.get_all();
        let fast_w = all.iter().find(|w| w.url() == fast_url).expect("fast");
        let slow_w = all.iter().find(|w| w.url() == slow_url).expect("slow");

        slow_w.set_status(WorkerStatus::NotReady);
        send_one().await;
        wait_seen(1).await;

        slow_w.set_status(WorkerStatus::Ready);
        fast_w.set_status(WorkerStatus::NotReady);
        send_one().await;
        wait_seen(2).await;

        fast_w.set_status(WorkerStatus::Ready);
        assert_eq!(
            *seen.lock().expect("seen"),
            vec![(1_000, 20, 100), (1_000, 20, 100)],
            "streamed={streamed}: HTTP usage must reach on_completed without admission limits"
        );
        assert_eq!(options_sent(&fast_sent), None, "streamed={streamed}");
        assert_eq!(options_sent(&slow_sent), None, "streamed={streamed}");

        let engine = router.policy_registry.engine().expect("gc engine");
        let spec = engine.spec();
        let feedback = &spec.engine().profiles()[0].scorers[0].scorer;
        let cand = |pos: u32, w: &Arc<dyn Worker>| {
            let mut c = Candidate::default();
            c.position = pos;
            c.id = worker_id(w.as_ref());
            c.health.healthy = true;
            c
        };
        let pool = [cand(0, fast_w), cand(1, slow_w)];
        let mut out = [0.0f32; 2];
        feedback.score(&RequestFacts::default(), &pool, &[0, 1], &mut out);
        assert_eq!(out[0], 1.0, "streamed={streamed}: fast worker scores 1.0");
        assert!(
            out[1] < 0.5,
            "streamed={streamed}: slow worker must score < 0.5, got {out:?}"
        );

        fast_hits.store(0, Ordering::Relaxed);
        slow_hits.store(0, Ordering::Relaxed);
        for _ in 0..4 {
            send_one().await;
        }
        assert_eq!(
            (
                fast_hits.load(Ordering::Relaxed),
                slow_hits.load(Ordering::Relaxed)
            ),
            (4, 0),
            "streamed={streamed}: follow-up HTTP requests must route to fast worker"
        );
    }
}

#[tokio::test]
async fn unread_generate_route_streaming_request_collects_usage_without_admission_limits() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use openai_protocol::worker::WorkerStatus;
    use smg_grand_central::{
        engine::{worker_id, Candidate, RequestFacts, Scorer, TieBand},
        stages::{Lifecycle, StageRegistry},
        tracking::{EventKind, EventSet, Lease, Outcome},
    };

    #[derive(Debug)]
    struct Seen(Arc<Mutex<Vec<(u32, u32, u32)>>>);
    impl Lifecycle for Seen {
        fn on_completed(&self, _: &Lease, o: &Outcome) {
            self.0
                .lock()
                .expect("seen")
                .push((o.tokens_in, o.tokens_out, o.tokens_cached));
        }
        fn hears(&self) -> EventSet {
            EventSet::NONE.with(EventKind::Completed)
        }
    }
    impl Scorer for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_gen_worker(
        delay: Duration,
        content_type: &'static str,
        payload: &'static str,
    ) -> (String, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let h = Arc::clone(&hits);
        let app = axum::Router::new().fallback(axum::routing::any(move |_body: Bytes| {
            let h = Arc::clone(&h);
            async move {
                h.fetch_add(1, Ordering::Relaxed);
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                ([(CONTENT_TYPE, content_type)], payload)
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (url, hits)
    }

    const SINGLE_JSON: &str = r#"{"text":"ok","meta_info":{"prompt_tokens":5120,"completion_tokens":3,"cached_tokens":4608}}"#;
    const SINGLE_SSE: &str = "data: {\"text\":\"ok\",\"meta_info\":{\"finish_reason\":{\"type\":\"stop\"},\"prompt_tokens\":5120,\"completion_tokens\":3,\"cached_tokens\":4608}}\n\ndata: [DONE]\n\n";
    const ARRAY_JSON: &str = r#"[{"text":"a","meta_info":{"prompt_tokens":512,"completion_tokens":3,"cached_tokens":0}},{"text":"b","meta_info":{"prompt_tokens":512,"completion_tokens":3,"cached_tokens":0}}]"#;

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [
                    {"latency-feedback": {"decay_ms": 0}},
                    {"seen": {"weight": 0.0001}}
                ],
                "pick": "best"
            }
        },
        "bindings": [{"match": {"model": "*"}, "profile": "p"}]
    }))
    .expect("valid policy doc");

    for (label, content_type, payload) in [
        ("single-json", "application/json", SINGLE_JSON),
        ("single-sse", "text/event-stream", SINGLE_SSE),
    ] {
        let (fast_url, fast_hits) = spawn_gen_worker(Duration::ZERO, content_type, payload).await;
        // Keep the slow worker well over 2.7x slower than fast under parallel test load.
        let (slow_url, slow_hits) =
            spawn_gen_worker(Duration::from_millis(1_000), content_type, payload).await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
            1024 * 1024,
            vec![plain_worker(&fast_url), plain_worker(&slow_url)],
        );
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("seen", move || Box::new(Seen(Arc::clone(&sink))))
            .expect("register seen");
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
        engine_on(&router.policy_registry, spec);

        let send_unread = || async {
            let req = tests::streamed_request(&[br#"{"text":"hi"}"#]);
            let resp = router
                .route_streaming_request(req, "/generate", false)
                .await
                .expect("unread /generate must stream");
            let _ = read(resp).await;
        };
        let wait_seen = |want: usize| {
            let seen = Arc::clone(&seen);
            async move {
                for _ in 0..1_000 {
                    if seen.lock().expect("seen").len() >= want {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        };

        let all = router.worker_registry.get_all();
        let fast_w = all.iter().find(|w| w.url() == fast_url).expect("fast");
        let slow_w = all.iter().find(|w| w.url() == slow_url).expect("slow");

        slow_w.set_status(WorkerStatus::NotReady);
        send_unread().await;
        wait_seen(1).await;

        slow_w.set_status(WorkerStatus::Ready);
        fast_w.set_status(WorkerStatus::NotReady);
        send_unread().await;
        wait_seen(2).await;

        fast_w.set_status(WorkerStatus::Ready);
        assert_eq!(
            *seen.lock().expect("seen"),
            vec![(5_120, 3, 4_608), (5_120, 3, 4_608)],
            "{label}: unread /generate must state usage without admission limits"
        );

        let engine = router.policy_registry.engine().expect("gc engine");
        let spec = engine.spec();
        let feedback = &spec.engine().profiles()[0].scorers[0].scorer;
        let cand = |pos: u32, w: &Arc<dyn Worker>| {
            let mut c = Candidate::default();
            c.position = pos;
            c.id = worker_id(w.as_ref());
            c.health.healthy = true;
            c
        };
        let pool = [cand(0, fast_w), cand(1, slow_w)];
        let mut out = [0.0f32; 2];
        feedback.score(&RequestFacts::default(), &pool, &[0, 1], &mut out);
        assert_eq!(out[0], 1.0, "{label}: fast worker must score 1.0");
        assert!(
            out[1] < 0.5,
            "{label}: slow worker must score < 0.5, got {out:?}"
        );

        fast_hits.store(0, Ordering::Relaxed);
        slow_hits.store(0, Ordering::Relaxed);
        for _ in 0..4 {
            send_unread().await;
        }
        assert_eq!(
            (
                fast_hits.load(Ordering::Relaxed),
                slow_hits.load(Ordering::Relaxed)
            ),
            (4, 0),
            "{label}: follow-ups must steer to fast worker"
        );
    }

    // Ambiguous array answers on unread /generate (samples: None) retain the guard.
    let (arr_url, _) = spawn_gen_worker(Duration::ZERO, "application/json", ARRAY_JSON).await;
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&arr_url)],
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("seen", move || Box::new(Seen(Arc::clone(&sink))))
        .expect("register seen");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
    engine_on(&router.policy_registry, spec);
    let req = tests::streamed_request(&[br#"{"text":["a","b"]}"#]);
    let resp = router
        .route_streaming_request(req, "/generate", false)
        .await
        .expect("unread /generate must stream");
    let _ = read(resp).await;
    for _ in 0..1_000 {
        if !seen.lock().expect("seen").is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        *seen.lock().expect("seen"),
        vec![(0, 0, 0)],
        "ambiguous /generate array with samples=None must remain uncounted"
    );
}

#[tokio::test]
async fn slow_client_upload_does_not_penalize_worker_under_latency_feedback() {
    use openai_protocol::worker::WorkerStatus;
    use smg_grand_central::{
        engine::{worker_id, Candidate, RequestFacts, Scorer, TieBand},
        stages::{Lifecycle, StageRegistry},
        tracking::{EventKind, EventSet, Lease, Outcome},
    };

    #[derive(Debug)]
    struct Seen(Arc<Mutex<Vec<(u32, u32)>>>);
    impl Lifecycle for Seen {
        fn on_completed(&self, _: &Lease, o: &Outcome) {
            self.0
                .lock()
                .expect("seen")
                .push((o.tokens_in, o.tokens_out));
        }
        fn hears(&self) -> EventSet {
            EventSet::NONE.with(EventKind::Completed)
        }
    }
    impl Scorer for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_chat_worker(
        delay: Duration,
        content_type: &'static str,
        payload: &'static str,
    ) -> String {
        let app =
            axum::Router::new().fallback(axum::routing::any(move |_body: Bytes| async move {
                tokio::time::sleep(delay).await;
                ([(CONTENT_TYPE, content_type)], payload)
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        url
    }

    const WHOLE: &str = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":1000,"completion_tokens":20}}"#;
    const STREAMED: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
                            data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":20}}\n\n\
                            data: [DONE]\n\n";

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [
                    {"latency-feedback": {"decay_ms": 0}},
                    {"seen": {"weight": 0.0001}}
                ],
                "pick": "best"
            }
        },
        "bindings": [{"match": {"model": "*"}, "profile": "p"}]
    }))
    .expect("valid policy doc");

    for (label, content_type, payload) in [
        ("json", "application/json", WHOLE),
        ("sse", "text/event-stream", STREAMED),
    ] {
        let w0_url = spawn_chat_worker(Duration::from_millis(60), content_type, payload).await;
        let w1_url = spawn_chat_worker(Duration::from_millis(60), content_type, payload).await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
            1024 * 1024,
            vec![plain_worker(&w0_url), plain_worker(&w1_url)],
        );
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("seen", move || Box::new(Seen(Arc::clone(&sink))))
            .expect("register seen");
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
        engine_on(&router.policy_registry, spec);

        let all = router.worker_registry.get_all();
        let w0 = all.iter().find(|w| w.url() == w0_url).expect("w0");
        let w1 = all.iter().find(|w| w.url() == w1_url).expect("w1");

        // Slow client upload (300 ms pause mid-body) hits w0.
        w1.set_status(WorkerStatus::NotReady);
        let part1: &'static [u8] = br#"{"model":"m","#;
        let part2: &'static [u8] = br#""messages":[{"role":"user","content":"hi"}]}"#;
        let slow_body = Body::from_stream(stream::unfold(0u8, move |step| async move {
            match step {
                0 => Some((Ok::<Bytes, std::io::Error>(Bytes::from_static(part1)), 1)),
                1 => {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    Some((Ok(Bytes::from_static(part2)), 2))
                }
                _ => None,
            }
        }));
        let slow_req = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(http::header::CONTENT_LENGTH, part1.len() + part2.len())
            .body(slow_body)
            .unwrap();
        let resp = router
            .route_streaming_request(slow_req, "/v1/chat/completions", false)
            .await
            .expect("slow upload must stream");
        let _ = read(resp).await;
        for _ in 0..1_000 {
            if !seen.lock().expect("seen").is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Fast client upload (ready immediately) hits w1.
        w1.set_status(WorkerStatus::Ready);
        w0.set_status(WorkerStatus::NotReady);
        let whole_req: &'static [u8] =
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let fast_req = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(http::header::CONTENT_LENGTH, whole_req.len())
            .body(Body::from_stream(stream::iter([
                Ok::<Bytes, std::io::Error>(Bytes::from_static(whole_req)),
            ])))
            .unwrap();
        let resp = router
            .route_streaming_request(fast_req, "/v1/chat/completions", false)
            .await
            .expect("fast upload must stream");
        let _ = read(resp).await;
        for _ in 0..1_000 {
            if seen.lock().expect("seen").len() >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        w0.set_status(WorkerStatus::Ready);

        let engine = router.policy_registry.engine().expect("gc engine");
        let spec = engine.spec();
        let feedback = &spec.engine().profiles()[0].scorers[0].scorer;
        let cand = |pos: u32, w: &Arc<dyn Worker>| {
            let mut c = Candidate::default();
            c.position = pos;
            c.id = worker_id(w.as_ref());
            c.health.healthy = true;
            c
        };
        let pool = [cand(0, w0), cand(1, w1)];
        let mut out = [0.0f32; 2];
        feedback.score(&RequestFacts::default(), &pool, &[0, 1], &mut out);
        assert_eq!(
            *seen.lock().expect("seen"),
            vec![(0, 0), (1000, 20)],
            "{label}: slow upload skips tokens while fast upload is sampled"
        );
        assert_eq!(
            out,
            [1.0, 1.0],
            "{label}: slow client upload must not penalize identical worker, got {out:?}"
        );
    }
}

#[tokio::test]
async fn typed_multi_sequence_chat_and_completions_skip_feedback_even_when_choice_one_exceeds_sse_bound(
) {
    use smg_grand_central::{
        engine::{worker_id, Candidate, RequestFacts, Scorer, TieBand},
        stages::{Lifecycle, StageRegistry},
        tracking::{EventKind, EventSet, Lease, Outcome},
    };

    #[derive(Debug)]
    struct Seen(Arc<Mutex<Vec<(u32, u32)>>>);
    impl Lifecycle for Seen {
        fn on_completed(&self, _: &Lease, o: &Outcome) {
            self.0
                .lock()
                .expect("seen")
                .push((o.tokens_in, o.tokens_out));
        }
        fn hears(&self) -> EventSet {
            EventSet::NONE.with(EventKind::Completed)
        }
    }
    impl Scorer for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let oversized_choice_one = format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"a\"}}}}]}}\n\n\
         data: {{\"choices\":[{{\"index\":1,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n\
         data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":256,\"completion_tokens\":128}}}}\n\n\
         data: [DONE]\n\n",
        "x".repeat((1 << 20) + 128)
    );
    let sse_payload: Arc<str> = Arc::from(oversized_choice_one);
    let app = axum::Router::new().fallback(axum::routing::any(move |_body: Bytes| {
        let body = Arc::clone(&sse_payload);
        async move { ([(CONTENT_TYPE, "text/event-stream")], body.to_string()) }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&url)],
    );
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [
                    {"latency-feedback": {"decay_ms": 0}},
                    {"seen": {"weight": 0.0001}}
                ],
                "pick": "best"
            }
        },
        "bindings": [{"match": {"model": "*"}, "profile": "p"}]
    }))
    .expect("valid policy doc");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("seen", move || Box::new(Seen(Arc::clone(&sink))))
        .expect("register seen");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
    engine_on(&router.policy_registry, spec);

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let wait_seen = |want: usize| {
        let seen = Arc::clone(&seen);
        async move {
            for _ in 0..1_000 {
                if seen.lock().expect("seen").len() >= want {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    };

    let chat_multi: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "stream": true,
        "n": 2,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("chat request");
    let resp = router
        .route_chat(None, &tenant, Arc::new(chat_multi), UNKNOWN_MODEL_ID)
        .await;
    let _ = read(resp).await;
    wait_seen(1).await;
    assert_eq!(
        *seen.lock().expect("seen"),
        vec![(0, 0)],
        "typed chat n=2 must not state aggregate usage even when choice 1 is dropped as oversized"
    );

    let comp_multi: CompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "stream": true,
        "n": 2,
        "prompt": "hi"
    }))
    .expect("completion request");
    let resp = router
        .route_completion(None, &tenant, comp_multi, UNKNOWN_MODEL_ID)
        .await;
    let _ = read(resp).await;
    wait_seen(2).await;
    assert_eq!(
        *seen.lock().expect("seen"),
        vec![(0, 0), (0, 0)],
        "typed completions n=2 must not state aggregate usage"
    );

    let comp_batch: CompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "stream": true,
        "prompt": ["hi", "there"]
    }))
    .expect("batched completion request");
    let resp = router
        .route_completion(None, &tenant, comp_batch, UNKNOWN_MODEL_ID)
        .await;
    let _ = read(resp).await;
    wait_seen(3).await;
    assert_eq!(
        *seen.lock().expect("seen"),
        vec![(0, 0), (0, 0), (0, 0)],
        "typed batched completions must not state aggregate usage"
    );

    let w = &router.worker_registry.get_all()[0];
    let engine = router.policy_registry.engine().expect("gc engine");
    let spec = engine.spec();
    let feedback = &spec.engine().profiles()[0].scorers[0].scorer;
    let mut cand = Candidate::default();
    cand.id = worker_id(w.as_ref());
    cand.health.healthy = true;
    let mut out = [0.0f32; 1];
    feedback.score(&RequestFacts::default(), &[cand], &[0], &mut out);
    assert_eq!(out, [1.0]);
}

#[tokio::test]
async fn fast_multi_chunk_real_listener_upload_is_sampled_by_latency_feedback() {
    use openai_protocol::worker::WorkerStatus;
    use smg_grand_central::{
        engine::{worker_id, Candidate, RequestFacts, Scorer, TieBand},
        stages::{Lifecycle, StageRegistry},
        tracking::{EventKind, EventSet, Lease, Outcome},
    };

    #[derive(Debug)]
    struct Seen(Arc<Mutex<Vec<(u32, u32)>>>);
    impl Lifecycle for Seen {
        fn on_completed(&self, _: &Lease, o: &Outcome) {
            self.0
                .lock()
                .expect("seen")
                .push((o.tokens_in, o.tokens_out));
        }
        fn hears(&self) -> EventSet {
            EventSet::NONE.with(EventKind::Completed)
        }
    }
    impl Scorer for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_chat_worker(delay: Duration) -> String {
        const BODY: &str = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":1000,"completion_tokens":20}}"#;
        let app =
            axum::Router::new().fallback(axum::routing::any(move |_body: Bytes| async move {
                tokio::time::sleep(delay).await;
                ([(CONTENT_TYPE, "application/json")], BODY)
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        url
    }

    // Keep loopback upload stalls under the 20% material-wait share under parallel test load.
    let fast_url = spawn_chat_worker(Duration::from_millis(500)).await;
    let slow_url = spawn_chat_worker(Duration::from_millis(2_000)).await;
    let router = Arc::new(streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&fast_url), plain_worker(&slow_url)],
    ));
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [
                    {"latency-feedback": {"decay_ms": 0}},
                    {"seen": {"weight": 0.0001}}
                ],
                "pick": "best"
            }
        },
        "bindings": [{"match": {"model": "*"}, "profile": "p"}]
    }))
    .expect("valid policy doc");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("seen", move || Box::new(Seen(Arc::clone(&sink))))
        .expect("register seen");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
    engine_on(&router.policy_registry, spec);

    let gw_router = Arc::clone(&router);
    let gw_app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
        let gw = Arc::clone(&gw_router);
        async move {
            gw.route_streaming_request(req, "/v1/chat/completions", false)
                .await
                .expect("unread streaming route must handle request")
        }
    }));
    let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_url = format!(
        "http://{}/v1/chat/completions",
        gw_listener.local_addr().unwrap()
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test gateway listener lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(gw_listener, gw_app).await.unwrap();
    });

    let all = router.worker_registry.get_all();
    let fast_w = all.iter().find(|w| w.url() == fast_url).expect("fast");
    let slow_w = all.iter().find(|w| w.url() == slow_url).expect("slow");
    let payload = serde_json::to_vec(&json!({
        "model": "m",
        "messages": [{"role": "user", "content": "a".repeat(64 * 1024)}]
    }))
    .unwrap();
    let client = http_client();

    slow_w.set_status(WorkerStatus::NotReady);
    let resp = client
        .post(&gw_url)
        .header(CONTENT_TYPE, "application/json")
        .body(payload.clone())
        .send()
        .await
        .expect("fast worker request");
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.bytes().await.expect("body");
    for _ in 0..1_000 {
        if !seen.lock().expect("seen").is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    slow_w.set_status(WorkerStatus::Ready);
    fast_w.set_status(WorkerStatus::NotReady);
    let resp = client
        .post(&gw_url)
        .header(CONTENT_TYPE, "application/json")
        .body(payload)
        .send()
        .await
        .expect("slow worker request");
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.bytes().await.expect("body");
    for _ in 0..1_000 {
        if seen.lock().expect("seen").len() >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    fast_w.set_status(WorkerStatus::Ready);

    assert_eq!(
        *seen.lock().expect("seen"),
        vec![(1000, 20), (1000, 20)],
        "fast 64 KB real-listener uploads must still be sampled"
    );
    let engine = router.policy_registry.engine().expect("gc engine");
    let spec = engine.spec();
    let feedback = &spec.engine().profiles()[0].scorers[0].scorer;
    let cand = |pos: u32, w: &Arc<dyn Worker>| {
        let mut c = Candidate::default();
        c.position = pos;
        c.id = worker_id(w.as_ref());
        c.health.healthy = true;
        c
    };
    let pool = [cand(0, fast_w), cand(1, slow_w)];
    let mut out = [0.0f32; 2];
    feedback.score(&RequestFacts::default(), &pool, &[0, 1], &mut out);
    assert_eq!(out[0], 1.0, "fast worker must score 1.0, got {out:?}");
    assert!(out[1] < 0.5, "slow worker must score < 0.5, got {out:?}");
}

#[tokio::test]
async fn unread_multi_sequence_streamed_upload_with_oversized_choice_one_skips_feedback() {
    use smg_grand_central::{
        engine::{worker_id, Candidate, RequestFacts, Scorer, TieBand},
        stages::{Lifecycle, StageRegistry},
        tracking::{EventKind, EventSet, Lease, Outcome},
    };

    #[derive(Debug)]
    struct Seen(Arc<Mutex<Vec<(u32, u32)>>>);
    impl Lifecycle for Seen {
        fn on_completed(&self, _: &Lease, o: &Outcome) {
            self.0
                .lock()
                .expect("seen")
                .push((o.tokens_in, o.tokens_out));
        }
        fn hears(&self) -> EventSet {
            EventSet::NONE.with(EventKind::Completed)
        }
    }
    impl Scorer for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    let oversized_choice_one = format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"a\"}}}}]}}\n\n\
         data: {{\"choices\":[{{\"index\":1,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n\
         data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":256,\"completion_tokens\":128}}}}\n\n\
         data: [DONE]\n\n",
        "x".repeat((1 << 20) + 128)
    );
    let sse_payload: Arc<str> = Arc::from(oversized_choice_one);
    let app = axum::Router::new().fallback(axum::routing::any(move |_body: Bytes| {
        let body = Arc::clone(&sse_payload);
        async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            ([(CONTENT_TYPE, "text/event-stream")], body.to_string())
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&url)],
    );
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": [
                    {"latency-feedback": {"decay_ms": 0}},
                    {"seen": {"weight": 0.0001}}
                ],
                "pick": "best"
            }
        },
        "bindings": [{"match": {"model": "*"}, "profile": "p"}]
    }))
    .expect("valid policy doc");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("seen", move || Box::new(Seen(Arc::clone(&sink))))
        .expect("register seen");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
    engine_on(&router.policy_registry, spec);

    for (idx, (route, part1, part2)) in [
        (
            "/v1/chat/completions",
            br#"{"model":"m","stream":true,"n":2,"#.as_slice(),
            br#""messages":[{"role":"user","content":"hi"}]}"#.as_slice(),
        ),
        (
            "/v1/completions",
            br#"{"model":"m","stream":true,"n":2,"#.as_slice(),
            br#""prompt":"hi"}"#.as_slice(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        // Brief 1 ms mid-body wait (< 20% of 40 ms worker delay) so upload_wait_material is false.
        let body = Body::from_stream(stream::unfold(0u8, move |step| async move {
            match step {
                0 => Some((Ok::<Bytes, std::io::Error>(Bytes::from_static(part1)), 1)),
                1 => {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    Some((Ok(Bytes::from_static(part2)), 2))
                }
                _ => None,
            }
        }));
        let req = Request::builder()
            .method(Method::POST)
            .uri(route)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(http::header::CONTENT_LENGTH, part1.len() + part2.len())
            .body(body)
            .unwrap();
        let resp = router
            .route_streaming_request(req, route, false)
            .await
            .expect("unread upload must stream");
        let _ = read(resp).await;
        let want = idx + 1;
        for _ in 0..1_000 {
            if seen.lock().expect("seen").len() >= want {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    assert_eq!(
        *seen.lock().expect("seen"),
        vec![(0, 0), (0, 0)],
        "unread n=2 streamed uploads must withhold feedback when choice 1 is dropped as oversized"
    );

    let w = &router.worker_registry.get_all()[0];
    let engine = router.policy_registry.engine().expect("gc engine");
    let spec = engine.spec();
    let feedback = &spec.engine().profiles()[0].scorers[0].scorer;
    let mut cand = Candidate::default();
    cand.id = worker_id(w.as_ref());
    cand.health.healthy = true;
    let mut out = [0.0f32; 1];
    feedback.score(&RequestFacts::default(), &[cand], &[0], &mut out);
    assert_eq!(out, [1.0]);
}
