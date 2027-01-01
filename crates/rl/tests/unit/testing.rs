use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

use axum::{
    body::Bytes,
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::any,
    Json, Router,
};
use openai_protocol::worker::{ConnectionMode, RuntimeType, WorkerStatus, WorkerType};
use rustls::crypto::ring;
use serde_json::json;
use tokio::net::TcpListener;

use crate::{
    calls::{CallFailure, RankReply, RlControlCalls},
    view::{RlWorkerInfo, RlWorkerView},
};

pub struct FakeView(pub Vec<RlWorkerInfo>);

impl RlWorkerView for FakeView {
    fn list(&self) -> Vec<RlWorkerInfo> {
        self.0.clone()
    }
    fn get(&self, id: &str) -> Option<RlWorkerInfo> {
        self.0.iter().find(|w| w.id == id).cloned()
    }
}

pub fn worker(id: &str, url: &str, runtime: RuntimeType) -> RlWorkerInfo {
    let mut labels = HashMap::new();
    labels.insert("tp_size".to_string(), "1".to_string());
    labels.insert("dp_size".to_string(), "1".to_string());
    labels.insert("pp_size".to_string(), "1".to_string());
    labels.insert("weight_version".to_string(), "default".to_string());
    let base_url = url.split('@').next().unwrap_or(url).to_string();
    RlWorkerInfo {
        id: id.to_string(),
        url: url.to_string(),
        base_url: base_url.clone(),
        api_key: None,
        model_id: "mock-model".to_string(),
        runtime,
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
        status: WorkerStatus::Ready,
        is_dp_aware: url.contains('@'),
        dp_size: None,
        labels,
        control_url: Some(base_url),
        control_dial_url: None,
        control_client: Ok(test_client()),
        control_calls: None,
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub fn test_client() -> Arc<reqwest::Client> {
    static CLIENT: OnceLock<Arc<reqwest::Client>> = OnceLock::new();
    Arc::clone(CLIENT.get_or_init(|| {
        let _ = ring::default_provider().install_default();
        Arc::new(reqwest::Client::new())
    }))
}

#[derive(Debug, Clone)]
pub struct Seen {
    pub method: Method,
    pub path: String,
    pub query: Option<String>,
    pub headers: HeaderMap,
    pub body: Bytes,
}

#[derive(Clone)]
struct EngineState {
    seen: Arc<Mutex<Vec<Seen>>>,
    status: StatusCode,
    body: serde_json::Value,
    delay_ms: u64,
    in_flight: Arc<Mutex<(usize, usize)>>, // (current, max observed)
}

pub struct FakeEngine {
    pub url: String,
    state: EngineState,
}

impl FakeEngine {
    #[expect(clippy::disallowed_methods, reason = "test server task")]
    pub async fn start(status: StatusCode, body: serde_json::Value, delay_ms: u64) -> Self {
        let state = EngineState {
            seen: Arc::new(Mutex::new(Vec::new())),
            status,
            body,
            delay_ms,
            in_flight: Arc::new(Mutex::new((0, 0))),
        };
        let app = Router::new()
            .route("/{*path}", any(handle))
            .with_state(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            url: format!("http://{addr}"),
            state,
        }
    }

    pub fn seen(&self) -> Vec<Seen> {
        self.state.seen.lock().expect("seen").clone()
    }

    pub fn peak_concurrency(&self) -> usize {
        self.state.in_flight.lock().expect("in_flight").1
    }
}

async fn handle(State(st): State<EngineState>, req: Request) -> Response {
    {
        let mut g = st.in_flight.lock().expect("in_flight");
        g.0 += 1;
        g.1 = g.1.max(g.0);
    }
    let (parts, body) = req.into_parts();
    let uri: Uri = parts.uri;
    let bytes = axum::body::to_bytes(body, 1 << 20)
        .await
        .unwrap_or_default();
    st.seen.lock().expect("seen").push(Seen {
        method: parts.method,
        path: uri.path().to_string(),
        query: uri.query().map(str::to_string),
        headers: parts.headers,
        body: bytes,
    });
    if st.delay_ms > 0 {
        tokio::time::sleep(std::time::Duration::from_millis(st.delay_ms)).await;
    }
    st.in_flight.lock().expect("in_flight").0 -= 1;
    (st.status, Json(json!(st.body))).into_response()
}

#[derive(Debug)]
pub struct FakeCalls {
    answer: Result<Vec<RankReply>, CallFailure>,
    seen: Mutex<Vec<(String, Option<serde_json::Value>, std::time::Duration)>>,
}

impl FakeCalls {
    pub fn answering(answer: Result<Vec<RankReply>, CallFailure>) -> Arc<Self> {
        Arc::new(Self {
            answer,
            seen: Mutex::new(Vec::new()),
        })
    }

    pub fn succeeding(ranks: usize) -> Arc<Self> {
        Self::answering(Ok(vec![
            RankReply {
                success: true,
                message: String::new(),
            };
            ranks
        ]))
    }

    pub fn seen(&self) -> Vec<(String, Option<serde_json::Value>, std::time::Duration)> {
        self.seen.lock().expect("seen").clone()
    }
}

#[async_trait::async_trait]
impl RlControlCalls for FakeCalls {
    async fn call(
        &self,
        method: &str,
        body: Option<serde_json::Value>,
        timeout: std::time::Duration,
    ) -> Result<Vec<RankReply>, CallFailure> {
        self.seen
            .lock()
            .expect("seen")
            .push((method.to_string(), body, timeout));
        self.answer.clone()
    }
}

pub fn zmq_worker(id: &str, calls: Arc<FakeCalls>) -> RlWorkerInfo {
    let mut w = worker(
        id,
        &format!("ipc:///tmp/smg-zmq/{id}"),
        RuntimeType::TokenSpeed,
    );
    w.connection_mode = ConnectionMode::Zmq;
    w.control_url = None;
    w.control_dial_url = None;
    w.control_calls = Some(calls);
    w
}

/// Runs `f` under a subscriber that records each WARN or ERROR event's fields, one line each.
pub fn capture_warnings(f: impl FnOnce()) -> String {
    use std::fmt;

    use tracing::{
        field::{Field, Visit},
        span::{Attributes, Id, Record},
        Event, Metadata, Subscriber,
    };

    struct Capture(Arc<Mutex<Vec<String>>>);
    struct Msg(String);
    impl Visit for Msg {
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            self.0.push_str(&format!(" {}={value:?}", field.name()));
        }
    }
    impl Subscriber for Capture {
        fn enabled(&self, meta: &Metadata<'_>) -> bool {
            *meta.level() <= tracing::Level::WARN
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut m = Msg(String::new());
            event.record(&mut m);
            self.0.lock().unwrap().push(m.0);
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    // While only one dispatcher is registered, tracing takes a callsite's interest from the first
    // thread to reach it, which may be a parallel test with no subscriber; a second dispatcher
    // avoids that.
    static BESIDE: OnceLock<tracing::Dispatch> = OnceLock::new();
    BESIDE.get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));
    let logs = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Capture(Arc::clone(&logs)), f);
    let lines = logs.lock().unwrap().join("\n");
    lines
}
