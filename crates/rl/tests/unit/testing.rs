use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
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
    calls::{CallFailure, RankReply, RankedOutcome, RlControlCalls},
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
    fn dp_rank_urls(&self, base_url: &str) -> Vec<String> {
        self.0
            .iter()
            .filter(|w| w.is_dp_aware && w.base_url == base_url)
            .map(|w| w.url.clone())
            .collect()
    }
    fn dp_rank_url(&self, base_url: &str, rank: usize) -> Option<String> {
        self.0
            .iter()
            .find(|w| {
                w.is_dp_aware
                    && w.base_url == base_url
                    && w.url.rsplit_once('@').and_then(|(_, r)| r.parse().ok()) == Some(rank)
            })
            .map(|w| w.url.clone())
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
    answer: Result<Vec<RankedOutcome>, CallFailure>,
    seen: Mutex<Vec<(String, Option<serde_json::Value>, std::time::Duration)>>,
}

impl FakeCalls {
    pub fn answering(answer: Result<Vec<RankReply>, CallFailure>) -> Arc<Self> {
        Self::answering_ranked(
            answer.map(|r| r.into_iter().map(|reply| (None, Ok(reply))).collect()),
        )
    }

    pub fn answering_ranked(answer: Result<Vec<RankedOutcome>, CallFailure>) -> Arc<Self> {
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
        self.call_ranked(method, body, timeout, &|_| {})
            .await?
            .into_iter()
            .map(|(_, res)| res)
            .collect()
    }

    async fn call_ranked(
        &self,
        method: &str,
        body: Option<serde_json::Value>,
        timeout: std::time::Duration,
        on_rank_ok: &(dyn Fn(Option<usize>) + Send + Sync),
    ) -> Result<Vec<RankedOutcome>, CallFailure> {
        self.seen
            .lock()
            .expect("seen")
            .push((method.to_string(), body, timeout));
        let answer = self.answer.clone()?;
        for (rank, res) in &answer {
            if matches!(res, Ok(reply) if reply.success) {
                on_rank_ok(*rank);
            }
        }
        Ok(answer)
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

#[derive(Default)]
pub struct FakeCacheClear {
    cleared: Mutex<Vec<Vec<String>>>,
    error: Option<String>,
    inactive: bool,
    needs_clear_calls: AtomicUsize,
}

impl FakeCacheClear {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn failing(message: &str) -> Arc<Self> {
        Arc::new(Self {
            cleared: Mutex::new(Vec::new()),
            error: Some(message.to_string()),
            inactive: false,
            needs_clear_calls: AtomicUsize::new(0),
        })
    }

    pub fn inactive() -> Arc<Self> {
        Arc::new(Self {
            cleared: Mutex::new(Vec::new()),
            error: None,
            inactive: true,
            needs_clear_calls: AtomicUsize::new(0),
        })
    }

    pub fn take_needs_clear_calls(&self) -> usize {
        self.needs_clear_calls.swap(0, Ordering::SeqCst)
    }

    pub fn flattened(&self) -> Vec<String> {
        let mut urls: Vec<String> = self
            .cleared
            .lock()
            .expect("cleared")
            .iter()
            .flatten()
            .cloned()
            .collect();
        urls.sort();
        urls
    }

    pub fn take_flattened(&self) -> Vec<String> {
        let mut guard = self.cleared.lock().expect("cleared");
        let mut urls: Vec<String> = guard.drain(..).flatten().collect();
        urls.sort();
        urls
    }
}

#[async_trait::async_trait]
impl crate::state::RlCacheClear for FakeCacheClear {
    async fn clear_cache_for_workers(&self, worker_urls: Vec<String>) -> Result<(), String> {
        self.cleared.lock().expect("cleared").push(worker_urls);
        match &self.error {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    fn needs_clear(&self) -> bool {
        self.needs_clear_calls.fetch_add(1, Ordering::SeqCst);
        !self.inactive
    }
}
