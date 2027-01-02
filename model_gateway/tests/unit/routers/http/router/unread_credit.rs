use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Arc,
    },
    time::Duration,
};

use axum::http::header::CONTENT_LENGTH;
use http_body_util::BodyExt;
use openai_protocol::model_card::ModelCard;
use parking_lot::Mutex;
use serde_json::json;
use smg_worker::test_support::no_health_check;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::{
    tests::{streamed_request, streaming_router_placed_by},
    *,
};
use crate::{
    config::{
        types::{PolicyConfig, RetryConfig},
        RouterConfig,
    },
    routers::grpc::backend_client::BasicWorkerBuilder,
    tenant::TenantKey,
};

const SSE: &str = "text/event-stream";
const FIRST_CHUNK: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n";
const DONE_CHUNK: &str = "data: [DONE]\n\n";

enum Gate {
    Stream(mpsc::Receiver<&'static str>),
    JsonStream(mpsc::Receiver<&'static str>),
    Status(StatusCode),
}

struct MockWorker {
    url: String,
    hits: Arc<AtomicUsize>,
    gates: Arc<Mutex<VecDeque<Gate>>>,
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test"
)]
async fn spawn_gated_worker() -> MockWorker {
    let hits = Arc::new(AtomicUsize::new(0));
    let gates: Arc<Mutex<VecDeque<Gate>>> = Arc::new(Mutex::new(VecDeque::new()));
    let hits_ref = Arc::clone(&hits);
    let gates_ref = Arc::clone(&gates);
    let app = axum::Router::new().fallback(axum::routing::any(move |_: Bytes| {
        hits_ref.fetch_add(1, AtomicOrdering::SeqCst);
        let gate = gates_ref.lock().pop_front();
        async move {
            match gate {
                Some(Gate::Status(status)) => (status, "error").into_response(),
                Some(Gate::Stream(rx)) => {
                    let body = Body::from_stream(ReceiverStream::new(rx).map(Ok::<_, Infallible>));
                    ([(CONTENT_TYPE, SSE)], body).into_response()
                }
                Some(Gate::JsonStream(rx)) => {
                    let body = Body::from_stream(ReceiverStream::new(rx).map(Ok::<_, Infallible>));
                    ([(CONTENT_TYPE, "application/json")], body).into_response()
                }
                None => {
                    let body = format!("{FIRST_CHUNK}{DONE_CHUNK}");
                    ([(CONTENT_TYPE, SSE)], body).into_response()
                }
            }
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    MockWorker { url, hits, gates }
}

fn router_with_two_http_workers(
    policy: PolicyConfig,
    url_a: &str,
    url_b: &str,
) -> (Router, Arc<dyn Worker>, Arc<dyn Worker>) {
    let worker = |url: &str| {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m1"))
            .health_config(no_health_check())
            .build()
    };
    let settings = RouterConfig {
        policy,
        retry: RetryConfig {
            max_retries: 1,
            ..RetryConfig::default()
        },
        ..RouterConfig::default()
    };
    let mut router =
        streaming_router_placed_by(&settings, 1024 * 1024, vec![worker(url_a), worker(url_b)]);
    router.retry_config.max_retries = 1;
    let w_a = router.worker_registry.get_by_url(url_a).expect("worker A");
    let w_b = router.worker_registry.get_by_url(url_b).expect("worker B");
    (router, w_a, w_b)
}

fn chat_request(content: String) -> ChatCompletionRequest {
    chat_request_stream(content, true)
}

fn chat_request_stream(content: String, stream: bool) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "m1",
        "stream": stream,
        "messages": [{"role": "user", "content": content}],
    }))
    .expect("chat request")
}

fn cache_aware_policy() -> PolicyConfig {
    PolicyConfig::cache_aware(0.3, 64, 1.5, 60, 10_000)
}

#[tokio::test]
async fn large_http_doc_redirects_concurrent_request_and_releases_on_first_byte() {
    let worker_a = spawn_gated_worker().await;
    let worker_b = spawn_gated_worker().await;
    let (router, w_a, w_b) =
        router_with_two_http_workers(cache_aware_policy(), &worker_a.url, &worker_b.url);
    let tenant = TenantRequestMeta::new(TenantKey::new("t1"));
    // Keep worker B at in_flight=2 (decoding chat) while worker A starts idle at in_flight=0.
    let _decode_b1 = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);
    let _decode_b2 = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);

    let (tx_a, rx_a) = mpsc::channel(4);
    worker_a.gates.lock().push_back(Gate::Stream(rx_a));

    let large_doc = "doc ".repeat(30_000);
    let resp1 = router
        .route_chat(None, &tenant, Arc::new(chat_request(large_doc)), "m1")
        .await;
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(worker_a.hits.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(worker_b.hits.load(AtomicOrdering::SeqCst), 0);
    assert_eq!(w_a.load(), 1);

    // Empty upstream chunks must not release prompt credit before the first non-empty byte.
    tx_a.send("").await.expect("empty chunk");
    let resp2 = router
        .route_chat(
            None,
            &tenant,
            Arc::new(chat_request("short uncached chat question".to_string())),
            "m1",
        )
        .await;
    assert_eq!(resp2.status(), StatusCode::OK);
    let _ = resp2.into_body().collect().await;
    assert_eq!(
        (
            worker_a.hits.load(AtomicOrdering::SeqCst),
            worker_b.hits.load(AtomicOrdering::SeqCst),
        ),
        (1, 1),
        "concurrent request must pick worker B instead of colliding on worker A during prefill"
    );

    // Deliver worker A's first SSE byte while keeping the stream open (active decode).
    tx_a.send(FIRST_CHUNK).await.expect("first chunk");
    let mut body1 = resp1.into_body();
    let frame = body1.frame().await.expect("first frame").expect("ok frame");
    assert!(!frame.into_data().expect("data").is_empty());
    assert_eq!(w_a.load(), 1, "worker A is still decoding");

    // Once first byte arrived, worker A's prompt credit is released so in_flight 1 < 2 picks A.
    let resp3 = router
        .route_chat(
            None,
            &tenant,
            Arc::new(chat_request("follow-up uncached prompt".to_string())),
            "m1",
        )
        .await;
    assert_eq!(resp3.status(), StatusCode::OK);
    let _ = resp3.into_body().collect().await;
    assert_eq!(
        (
            worker_a.hits.load(AtomicOrdering::SeqCst),
            worker_b.hits.load(AtomicOrdering::SeqCst),
        ),
        (2, 1),
        "worker A must not stay penalized throughout decode after first byte"
    );

    let _ = tx_a.send(DONE_CHUNK).await;
    drop(tx_a);
    let _ = body1.collect().await;
}

#[tokio::test]
async fn http_error_and_cancel_before_first_byte_release_unread_credit() {
    let worker_a = spawn_gated_worker().await;
    let worker_b = spawn_gated_worker().await;
    let (router, w_a, w_b) =
        router_with_two_http_workers(cache_aware_policy(), &worker_a.url, &worker_b.url);
    let tenant = TenantRequestMeta::new(TenantKey::new("t1"));
    let _decode_b1 = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);
    let _decode_b2 = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);

    // 503 response releases prompt credit immediately.
    worker_a
        .gates
        .lock()
        .push_back(Gate::Status(StatusCode::SERVICE_UNAVAILABLE));
    let err_resp = router
        .route_chat(
            None,
            &tenant,
            Arc::new(chat_request("err ".repeat(30_000))),
            "m1",
        )
        .await;
    assert_eq!(err_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(err_resp);

    let probe1 = router
        .route_chat(
            None,
            &tenant,
            Arc::new(chat_request("after error probe".to_string())),
            "m1",
        )
        .await;
    assert_eq!(probe1.status(), StatusCode::OK);
    let _ = probe1.into_body().collect().await;
    assert_eq!(worker_a.hits.load(AtomicOrdering::SeqCst), 2);
    assert_eq!(worker_b.hits.load(AtomicOrdering::SeqCst), 0);

    // Client disconnect before first byte releases prompt credit via Drop.
    let (_tx_cancel, rx_cancel) = mpsc::channel(1);
    worker_a.gates.lock().push_back(Gate::Stream(rx_cancel));
    let cancelled = router
        .route_chat(
            None,
            &tenant,
            Arc::new(chat_request("can ".repeat(30_000))),
            "m1",
        )
        .await;
    assert_eq!(cancelled.status(), StatusCode::OK);
    assert_eq!(w_a.load(), 1);
    let rt_a = w_a.runtime_state().expect("rt_a");
    drop(cancelled);
    for _ in 0..1000 {
        if w_a.load() == 0 && rt_a.unread_tokens() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        (w_a.load(), rt_a.unread_tokens()),
        (0, 0),
        "cancelled stream must release both load guard and unread credit"
    );

    let probe2 = router
        .route_chat(
            None,
            &tenant,
            Arc::new(chat_request("after cancel probe".to_string())),
            "m1",
        )
        .await;
    assert_eq!(probe2.status(), StatusCode::OK);
    let _ = probe2.into_body().collect().await;
    assert_eq!(worker_a.hits.load(AtomicOrdering::SeqCst), 4);
    assert_eq!(worker_b.hits.load(AtomicOrdering::SeqCst), 0);

    // Non-streaming 200 OK releases prompt credit on first non-empty response body chunk, before EOF.
    let (tx_ns, rx_ns) = mpsc::channel(4);
    worker_a.gates.lock().push_back(Gate::JsonStream(rx_ns));
    let ns_req = Arc::new(chat_request_stream("ns ".repeat(30_000), false));
    let ns_fut = router.route_chat(None, &tenant, ns_req, "m1");
    tokio::pin!(ns_fut);
    tokio::select! {
        _ = &mut ns_fut => panic!("non-streaming response must wait on body chunks"),
        () = async {
            for _ in 0..1000 {
                if rt_a.unread_tokens() > 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        } => {}
    }
    assert!(rt_a.unread_tokens() > 0);
    tx_ns
        .send(r#"{"choices":["#)
        .await
        .expect("first json chunk");
    tokio::select! {
        _ = &mut ns_fut => panic!("non-streaming response must stay open until EOF"),
        () = async {
            for _ in 0..1000 {
                if rt_a.unread_tokens() == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        } => {}
    }
    assert_eq!(
        rt_a.unread_tokens(),
        0,
        "first body chunk must release credit before EOF"
    );
    assert_eq!(
        w_a.load(),
        1,
        "non-streaming request must still be in flight before EOF"
    );
    tx_ns
        .send(r#"{"message":{"content":"ok"}}]}"#)
        .await
        .expect("tail json chunk");
    drop(tx_ns);
    let ns_resp = ns_fut.await;
    assert_eq!(ns_resp.status(), StatusCode::OK);
    assert_eq!(rt_a.unread_tokens(), 0);
}

#[tokio::test]
async fn streamed_http_body_credits_content_length_and_degrades_gracefully() {
    let worker_a = spawn_gated_worker().await;
    let worker_b = spawn_gated_worker().await;
    let least_load = PolicyConfig::LeastLoad {
        kv_pressure_weight: 0.15,
        mean_prefill_tokens: 1_024,
        default_throughput: 2_000.0,
    };
    let (router, w_a, w_b) = router_with_two_http_workers(least_load, &worker_a.url, &worker_b.url);
    let _decode_b1 = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);
    let _decode_b2 = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);

    let (tx_a, rx_a) = mpsc::channel(4);
    worker_a.gates.lock().push_back(Gate::Stream(rx_a));

    let large_body = format!(r#"{{"prompt":"{}"}}"#, "x".repeat(120_000));
    let large_req = Request::builder()
        .uri("/v1/completions")
        .header(CONTENT_LENGTH, large_body.len())
        .body(Body::from(large_body))
        .expect("large streamed req");
    let resp1 = router
        .route_streaming_request(large_req, "/v1/completions", false)
        .await
        .expect("streamed large body");
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(worker_a.hits.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(w_a.load(), 1);

    // Concurrent tiny streamed request must see worker A's Content-Length credit and pick B.
    let resp2 = router
        .route_streaming_request(streamed_request(&[b"{}"]), "/v1/completions", false)
        .await
        .expect("streamed tiny body");
    assert_eq!(resp2.status(), StatusCode::OK);
    let _ = resp2.into_body().collect().await;
    assert_eq!(
        (
            worker_a.hits.load(AtomicOrdering::SeqCst),
            worker_b.hits.load(AtomicOrdering::SeqCst),
        ),
        (1, 1),
        "streamed body Content-Length must credit worker A before first byte"
    );

    // First byte releases credit while decode stays open.
    tx_a.send(FIRST_CHUNK).await.expect("first chunk");
    let mut body1 = resp1.into_body();
    let _ = body1.frame().await.expect("first frame").expect("ok frame");

    let resp3 = router
        .route_streaming_request(streamed_request(&[b"{}"]), "/v1/completions", false)
        .await
        .expect("streamed after first byte");
    assert_eq!(resp3.status(), StatusCode::OK);
    let _ = resp3.into_body().collect().await;
    assert_eq!(
        (
            worker_a.hits.load(AtomicOrdering::SeqCst),
            worker_b.hits.load(AtomicOrdering::SeqCst),
        ),
        (2, 1),
        "streamed body credit must release on first byte"
    );

    let _ = tx_a.send(DONE_CHUNK).await;
    drop(tx_a);
    let _ = body1.collect().await;

    // Missing Content-Length on streamed path falls back to buffered cleanly without panic.
    let chunked = Request::builder()
        .uri("/v1/completions")
        .body(Body::from("{}"))
        .expect("req");
    assert!(router
        .route_streaming_request(chunked, "/v1/completions", false)
        .await
        .is_err());

    // Tiny, absent, and overflowing lengths degrade cleanly without panic or wrap.
    assert_eq!(stream_failure::prompt_unread_tokens(None, None, 0), 0);
    assert_eq!(stream_failure::prompt_unread_tokens(None, None, 3), 0);
    assert_eq!(
        stream_failure::prompt_unread_tokens(None, None, 120_000),
        30_000
    );
    assert_eq!(
        stream_failure::prompt_unread_tokens(None, Some("abcd"), 999),
        1
    );
    assert_eq!(
        stream_failure::prompt_unread_tokens(None, Some(""), 120),
        30
    );
    assert_eq!(
        stream_failure::prompt_unread_tokens(Some(&[]), Some("abcdefgh"), 999),
        2
    );
    assert_eq!(
        stream_failure::prompt_unread_tokens(Some(&[1, 2, 3]), Some("abcdefgh"), 999),
        3
    );
    assert_eq!(
        stream_failure::prompt_unread_tokens(None, None, usize::MAX),
        u32::MAX
    );
}
