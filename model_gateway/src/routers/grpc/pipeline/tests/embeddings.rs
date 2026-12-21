use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex, PoisonError,
};

use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use openai_protocol::{classify::ClassifyRequest, embedding::EmbeddingRequest};
use serde_json::{json, Value};
use smg_worker::identity::basic::BasicWorker;
use tokio::sync::watch;
use vllm_proto::vllm_engine_server::{VllmEngine, VllmEngineServer};

use super::*;
use crate::routers::grpc::common::stages::request_execution::MAX_IN_FLIGHT_EMBED_CALLS;

fn vector_of(ids: &[u32]) -> Vec<f32> {
    vec![ids.len() as f32, ids.first().copied().unwrap_or(0) as f32]
}

#[derive(Clone, Default)]
struct EmbedStub {
    seen_ids: Arc<Mutex<Vec<Vec<u32>>>>,
    seen_texts: Arc<Mutex<Vec<String>>>,
    fail_ids: Option<Vec<u32>>,
    reject_ids: Option<Vec<u32>>,
    slow_ids: Option<Vec<u32>>,
    finished: Arc<Mutex<Vec<Vec<u32>>>>,
    in_flight: Arc<AtomicUsize>,
    most_in_flight: Arc<AtomicUsize>,
    gate: Option<watch::Receiver<bool>>,
    held: Option<(Vec<u32>, watch::Receiver<bool>)>,
}

#[tonic::async_trait]
impl VllmEngine for EmbedStub {
    type GenerateStream = ReceiverStream<Result<vllm_proto::GenerateResponse, Status>>;

    async fn generate(
        &self,
        _request: TonicRequest<vllm_proto::GenerateRequest>,
    ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    async fn embed(
        &self,
        request: TonicRequest<vllm_proto::EmbedRequest>,
    ) -> Result<TonicResponse<vllm_proto::EmbedResponse>, Status> {
        let tokenized = request.into_inner().tokenized.unwrap_or_default();
        self.seen_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(tokenized.input_ids.clone());
        self.seen_texts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(tokenized.original_text);
        let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.most_in_flight.fetch_max(in_flight, Ordering::SeqCst);
        if let Some(gate) = &self.gate {
            let opened = gate.clone().wait_for(|open| *open).await.is_ok();
            assert!(opened, "the test opens the gate before it lets go of it");
        }
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        let held = self
            .held
            .as_ref()
            .filter(|(ids, _)| *ids == tokenized.input_ids);
        if let Some((_, let_go)) = held {
            let released = let_go.clone().wait_for(|go| *go).await.is_ok();
            assert!(released, "the test lets the held call go before it ends");
        }
        if self.slow_ids.as_deref() == Some(tokenized.input_ids.as_slice()) {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        self.finished
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(tokenized.input_ids.clone());
        if self.fail_ids.as_deref() == Some(tokenized.input_ids.as_slice()) {
            return Err(Status::unavailable("the stub fails this input"));
        }
        if self.reject_ids.as_deref() == Some(tokenized.input_ids.as_slice()) {
            return Err(Status::invalid_argument("the stub refuses this input"));
        }
        Ok(TonicResponse::new(vllm_proto::EmbedResponse {
            embedding: vector_of(&tokenized.input_ids),
            prompt_tokens: tokenized.input_ids.len() as u32,
            embedding_dim: 2,
        }))
    }

    async fn health_check(
        &self,
        _request: TonicRequest<vllm_proto::HealthCheckRequest>,
    ) -> Result<TonicResponse<vllm_proto::HealthCheckResponse>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    async fn flush_cache(
        &self,
        _request: TonicRequest<common::FlushCacheRequest>,
    ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    async fn start_profile(
        &self,
        _request: TonicRequest<common::StartProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    async fn stop_profile(
        &self,
        _request: TonicRequest<common::StopProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    async fn abort(
        &self,
        _request: TonicRequest<vllm_proto::AbortRequest>,
    ) -> Result<TonicResponse<vllm_proto::AbortResponse>, Status> {
        Ok(TonicResponse::new(vllm_proto::AbortResponse::default()))
    }

    async fn get_model_info(
        &self,
        _request: TonicRequest<vllm_proto::GetModelInfoRequest>,
    ) -> Result<TonicResponse<vllm_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    async fn get_server_info(
        &self,
        _request: TonicRequest<vllm_proto::GetServerInfoRequest>,
    ) -> Result<TonicResponse<vllm_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    async fn get_loads(
        &self,
        _request: TonicRequest<vllm_proto::GetLoadsRequest>,
    ) -> Result<TonicResponse<vllm_proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;

    async fn get_tokenizer(
        &self,
        _request: TonicRequest<common::GetTokenizerRequest>,
    ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }

    type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

    async fn subscribe_kv_events(
        &self,
        _request: TonicRequest<common::SubscribeKvEventsRequest>,
    ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("an embedding stub"))
    }
}

struct Bed {
    pipeline: RequestPipeline,
    components: Arc<SharedComponents>,
    tokenizer: Arc<dyn Tokenizer>,
    stub: EmbedStub,
    worker: Arc<dyn Worker>,
}

impl Bed {
    async fn new(endpoint: Endpoint) -> Self {
        Self::over(endpoint, EmbedStub::default()).await
    }

    async fn over(endpoint: Endpoint, stub: EmbedStub) -> Self {
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
        Self::placed_by(endpoint, stub, policies).await
    }

    async fn placed_by(endpoint: Endpoint, stub: EmbedStub, policies: Arc<PolicyRegistry>) -> Self {
        let router = Server::builder().add_service(VllmEngineServer::new(stub.clone()));
        let port = serve_on_loopback(router).await.0.port();
        let worker_registry = Arc::new(WorkerRegistry::new());
        let worker = register_worker_of_runtime(
            &worker_registry,
            port,
            WorkerType::Regular,
            RuntimeType::Vllm,
            &[],
        );
        let deps = PipelineDeps::new(
            worker_registry.clone(),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline =
            RequestPipeline::build(endpoint, Mode::Regular, &deps).expect("the route's pipeline");
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let loaded = Arc::clone(&tokenizer);
        tokenizer_registry
            .load("tokenizer-id", MODEL, "test", || async move { Ok(loaded) })
            .await
            .expect("load the mock tokenizer");
        let components = shared_components(tokenizer_registry, worker_registry, false);
        Self {
            pipeline,
            components,
            tokenizer,
            stub,
            worker,
        }
    }

    fn breaker_counts(&self) -> (u64, u64) {
        let worker = self
            .worker
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("the bed's worker is a basic worker");
        let breaker = worker.circuit_breaker.load();
        (breaker.total_failures(), breaker.total_successes())
    }

    async fn embed(&self, body: Value) -> (http::StatusCode, Value) {
        let request: Arc<EmbeddingRequest> =
            Arc::new(serde_json::from_value(body).expect("embedding request"));
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            self.pipeline.execute_embeddings(
                request,
                None,
                MODEL.to_string(),
                Arc::clone(&self.components),
                None,
                None,
            ),
        )
        .await
        .expect("the pipeline answers within its budget");
        json_of(response).await
    }

    async fn classify(&self, body: Value) -> (http::StatusCode, Value) {
        let request: Arc<ClassifyRequest> =
            Arc::new(serde_json::from_value(body).expect("classify request"));
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            self.pipeline.execute_classify(
                request,
                None,
                MODEL.to_string(),
                Arc::clone(&self.components),
                None,
                None,
            ),
        )
        .await
        .expect("the pipeline answers within its budget");
        json_of(response).await
    }

    fn ids_of(&self, text: &str) -> Vec<u32> {
        self.tokenizer
            .encode(text, true)
            .expect("the mock encodes")
            .token_ids()
            .to_vec()
    }

    fn seen_ids(&self) -> Vec<Vec<u32>> {
        self.stub
            .seen_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn finished_ids(&self) -> Vec<Vec<u32>> {
        self.stub
            .finished
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn seen_texts(&self) -> Vec<String> {
        self.stub
            .seen_texts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

async fn json_of(response: Response) -> (http::StatusCode, Value) {
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let json = serde_json::from_slice(&body)
        .unwrap_or_else(|e| panic!("a JSON body ({e}): {}", String::from_utf8_lossy(&body)));
    (status, json)
}

fn items(body: &Value) -> Vec<(u64, Vec<f32>)> {
    body["data"]
        .as_array()
        .unwrap_or_else(|| panic!("a data list: {body}"))
        .iter()
        .map(|item| {
            let embedding = item["embedding"]
                .as_array()
                .expect("a vector")
                .iter()
                .map(|v| v.as_f64().expect("a number") as f32)
                .collect();
            (item["index"].as_u64().expect("an index"), embedding)
        })
        .collect()
}

/// `values` in their natural order: the calls of a batch are in flight
/// together, so a stub records them in arrival order, not the inputs' order.
fn sorted<T: Ord>(mut values: Vec<T>) -> Vec<T> {
    values.sort();
    values
}

#[tokio::test]
async fn a_batch_of_texts_is_one_call_per_text_answered_in_order() {
    let bed = Bed::new(Endpoint::Embeddings).await;
    let texts = ["Hello", "world", "test"];
    let expected_ids: Vec<Vec<u32>> = texts.iter().map(|text| bed.ids_of(text)).collect();

    let (status, body) = bed.embed(json!({"model": MODEL, "input": texts})).await;

    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert_eq!(body["object"], "list", "{body}");
    assert_eq!(
        items(&body),
        expected_ids
            .iter()
            .enumerate()
            .map(|(i, ids)| (i as u64, vector_of(ids)))
            .collect::<Vec<_>>(),
        "each input's vector at its index: {body}"
    );
    let total: usize = expected_ids.iter().map(Vec::len).sum();
    assert_eq!(body["usage"]["prompt_tokens"], json!(total), "{body}");
    assert_eq!(body["usage"]["total_tokens"], json!(total), "{body}");
    assert_eq!(
        sorted(bed.seen_ids()),
        sorted(expected_ids),
        "one call per input"
    );
    assert_eq!(
        sorted(bed.seen_texts()),
        sorted(texts.iter().map(|text| text.to_string()).collect()),
        "each call carries its own text"
    );
}

#[tokio::test]
async fn a_batch_past_the_window_keeps_the_window_of_calls_in_flight() {
    let (open, gate) = watch::channel(false);
    let (let_go, held) = watch::channel(false);
    let stub = EmbedStub {
        gate: Some(gate),
        held: Some((vec![1], held)),
        ..EmbedStub::default()
    };
    let bed = Bed::over(Endpoint::Embeddings, stub).await;
    let inputs: Vec<Vec<u32>> = (0..MAX_IN_FLIGHT_EMBED_CALLS + 44)
        .map(|i| vec![(i % 9) as u32 + 1; i / 9 + 1])
        .collect();

    let window_read = async {
        let full = async {
            while bed.stub.in_flight.load(Ordering::SeqCst) < MAX_IN_FLIGHT_EMBED_CALLS {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), full)
            .await
            .expect("the window fills");
        // The window is full and no call ends: a call past it would arrive now.
        tokio::time::sleep(Duration::from_millis(50)).await;
        open.send(true).expect("the stub holds the gate");
        let others_end = async {
            while bed.finished_ids().len() < inputs.len() - 1 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), others_end)
            .await
            .expect("every other call ends while the first input's call is held");
        let_go.send(true).expect("the stub holds the held call");
    };
    let ((status, body), ()) = tokio::join!(
        bed.embed(json!({"model": MODEL, "input": inputs})),
        window_read
    );

    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert_eq!(
        items(&body),
        inputs
            .iter()
            .enumerate()
            .map(|(i, ids)| (i as u64, vector_of(ids)))
            .collect::<Vec<_>>(),
        "each input's vector at its index past the window: {body}"
    );
    assert_eq!(
        bed.stub.most_in_flight.load(Ordering::SeqCst),
        MAX_IN_FLIGHT_EMBED_CALLS,
        "the calls in flight at once"
    );
}

#[tokio::test]
async fn a_single_text_is_one_vector_at_index_zero() {
    let bed = Bed::new(Endpoint::Embeddings).await;
    let expected = bed.ids_of("Hello world");

    let (status, body) = bed
        .embed(json!({"model": MODEL, "input": "Hello world"}))
        .await;

    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert_eq!(items(&body), vec![(0, vector_of(&expected))], "{body}");
    assert_eq!(
        body["usage"]["prompt_tokens"],
        json!(expected.len()),
        "{body}"
    );
    assert_eq!(bed.seen_ids(), vec![expected]);
}

#[tokio::test]
async fn token_id_inputs_reach_the_engine_as_given() {
    let bed = Bed::new(Endpoint::Embeddings).await;

    let (status, body) = bed
        .embed(json!({"model": MODEL, "input": [[1, 2], [3]]}))
        .await;
    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert_eq!(
        items(&body),
        vec![(0, vector_of(&[1, 2])), (1, vector_of(&[3]))],
        "{body}"
    );
    assert_eq!(body["usage"]["prompt_tokens"], json!(3), "{body}");
    assert_eq!(
        sorted(bed.seen_ids()),
        vec![vec![1, 2], vec![3]],
        "the ids as sent"
    );
    assert_eq!(bed.seen_texts(), ["", ""], "no text beside the ids");

    let (status, body) = bed.embed(json!({"model": MODEL, "input": [4, 2, 1]})).await;
    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert_eq!(items(&body), vec![(0, vector_of(&[4, 2, 1]))], "{body}");
    assert_eq!(bed.seen_ids().last(), Some(&vec![4, 2, 1]));
}

#[tokio::test]
async fn the_shapes_the_contract_has_no_form_for_are_refused_before_any_worker_call() {
    let bed = Bed::new(Endpoint::Embeddings).await;
    let unknown = 5_000;
    let cases = [
        (json!({"text": "Hello"}), "invalid_input", "input must be"),
        (json!(["Hello", 1]), "invalid_input", "input must be"),
        (json!(""), "empty_input", "input cannot be empty"),
        (json!([]), "empty_input", "input cannot be empty"),
        (
            json!(["Hello", ""]),
            "empty_input",
            "input[1] cannot be empty",
        ),
        (
            json!([[1, 2], []]),
            "empty_input",
            "input[1] cannot be empty",
        ),
        (
            json!([1, unknown]),
            "invalid_input_token",
            "input[1] = 5000 ",
        ),
        (
            json!([[1], [2, unknown]]),
            "invalid_input_token",
            "input[1][1] = 5000 ",
        ),
    ];
    for (input, code, message) in cases {
        let (status, body) = bed.embed(json!({"model": MODEL, "input": input})).await;
        assert_eq!(status, http::StatusCode::BAD_REQUEST, "{input}: {body}");
        assert_eq!(body["error"]["code"], code, "{input}: {body}");
        let got = body["error"]["message"].as_str().unwrap_or_default();
        assert!(got.contains(message), "{input}: {body}");
    }
    assert!(bed.seen_ids().is_empty(), "no worker is spoken to");
}

#[tokio::test]
async fn a_classify_batch_is_one_result_per_input() {
    let bed = Bed::new(Endpoint::Classify).await;
    let texts = ["Hello", "world"];
    let expected_ids: Vec<Vec<u32>> = texts.iter().map(|text| bed.ids_of(text)).collect();

    let (status, body) = bed.classify(json!({"model": MODEL, "input": texts})).await;

    assert_eq!(status, http::StatusCode::OK, "{body}");
    let data = body["data"].as_array().expect("a data list");
    assert_eq!(data.len(), 2, "{body}");
    for (i, item) in data.iter().enumerate() {
        assert_eq!(item["index"], json!(i), "{body}");
        assert_eq!(item["num_classes"], json!(2), "{body}");
        assert!(item["label"].is_string(), "{body}");
    }
    let total: usize = expected_ids.iter().map(Vec::len).sum();
    assert_eq!(body["usage"]["prompt_tokens"], json!(total), "{body}");
    assert_eq!(
        sorted(bed.seen_ids()),
        sorted(expected_ids),
        "one call per input"
    );
}

#[tokio::test]
async fn a_failed_call_fails_the_whole_request() {
    let stub = EmbedStub {
        fail_ids: Some(vec![3]),
        slow_ids: Some(vec![4]),
        ..EmbedStub::default()
    };
    let bed = Bed::over(Endpoint::Embeddings, stub).await;

    let (status, body) = bed
        .embed(json!({"model": MODEL, "input": [[1, 2], [3], [4]]}))
        .await;

    assert!(status.is_server_error(), "{status}: {body}");
    assert_eq!(body["error"]["code"], "start_embedding_failed", "{body}");
    assert!(body.get("data").is_none(), "no partial list: {body}");
    assert!(
        bed.seen_ids().contains(&vec![3]),
        "the failing input was called: {:?}",
        bed.seen_ids()
    );
    assert!(
        bed.finished_ids().contains(&vec![4]),
        "the slow sibling ran to its end: {:?}",
        bed.finished_ids()
    );
}

#[tokio::test]
async fn a_mixed_batch_is_one_breaker_sample_and_it_is_the_worker_failure() {
    for (input, client_fault) in [
        (json!([[1], [3], [5]]), true),
        (json!([[3], [1], [5]]), false),
    ] {
        let stub = EmbedStub {
            reject_ids: Some(vec![1]),
            fail_ids: Some(vec![3]),
            ..EmbedStub::default()
        };
        let bed = Bed::over(Endpoint::Embeddings, stub).await;

        let (status, body) = bed.embed(json!({"model": MODEL, "input": input})).await;

        assert_eq!(
            status.is_client_error(),
            client_fault,
            "{input}: {status}: {body}"
        );
        assert_eq!(
            status.is_server_error(),
            !client_fault,
            "{input}: {status}: {body}"
        );
        assert_eq!(
            bed.breaker_counts(),
            (1, 0),
            "{input}: one failure sample for the request, no success credited: {body}"
        );
    }
}

#[tokio::test]
async fn the_engine_hears_an_embedding_by_its_one_sample() {
    use crate::routers::common::placement::tests::hearing_engine_on;
    const GOOD: &str = "completed Ok 200 in 3 out 0";

    let two = || json!([[1, 2], [3]]);
    for (stub, endpoint, input, end) in [
        (EmbedStub::default(), Endpoint::Embeddings, two(), GOOD),
        (EmbedStub::default(), Endpoint::Classify, two(), GOOD),
        (
            EmbedStub {
                reject_ids: Some(vec![1]),
                fail_ids: Some(vec![3]),
                ..EmbedStub::default()
            },
            Endpoint::Embeddings,
            json!([[1], [3], [5]]),
            "completed ServerError 503",
        ),
    ] {
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let heard = hearing_engine_on(&policies);
        let bed = Bed::placed_by(endpoint, stub, policies).await;

        let request = json!({"model": MODEL, "input": input});
        let (status, body) = if endpoint == Endpoint::Classify {
            bed.classify(request).await
        } else {
            bed.embed(request).await
        };

        assert_eq!(status.is_success(), end == GOOD, "{body}");
        if end == GOOD {
            assert_eq!(body["usage"]["prompt_tokens"], json!(3), "{body}");
        }
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Single", end],
            "{endpoint:?} {input}"
        );
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test proxy and request task joined within the test"
)]
#[tokio::test]
async fn embedding_batch_invalid_argument_does_not_mask_later_transport_failure() {
    use smg_worker::runtime::StallReason;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        sync::watch,
    };

    let (let_go, released) = watch::channel(false);
    let stub = EmbedStub {
        reject_ids: Some(vec![1]),
        held: Some((vec![3], released)),
        ..EmbedStub::default()
    };
    let router = Server::builder().add_service(VllmEngineServer::new(stub.clone()));
    let (backend, _server) = serve_on_loopback(router).await;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind proxy");
    let proxy_port = listener.local_addr().expect("proxy addr").port();
    let (both_seen_tx, both_seen_rx) = watch::channel(false);
    let accept_task = tokio::spawn(async move {
        let Ok((inbound, _)) = listener.accept().await else {
            return;
        };
        let Ok(outbound) = TcpStream::connect(backend).await else {
            return;
        };
        let (mut in_r, mut in_w) = inbound.into_split();
        let (mut out_r, mut out_w) = outbound.into_split();
        let req_fwd = tokio::spawn(async move {
            let _ = tokio::io::copy(&mut in_r, &mut out_w).await;
        });
        let mut seen_rx = both_seen_rx.clone();
        let mut saw_end_stream = false;
        let mut hdr = [0u8; 9];
        while out_r.read_exact(&mut hdr).await.is_ok() {
            let len = ((hdr[0] as usize) << 16) | ((hdr[1] as usize) << 8) | (hdr[2] as usize);
            let ftype = hdr[3];
            let flags = hdr[4];
            let mut payload = vec![0u8; len];
            if len > 0 && out_r.read_exact(&mut payload).await.is_err() {
                break;
            }
            if in_w.write_all(&hdr).await.is_err()
                || (!payload.is_empty() && in_w.write_all(&payload).await.is_err())
                || in_w.flush().await.is_err()
            {
                break;
            }
            if ftype == 0x01 && (flags & 0x01) != 0 {
                saw_end_stream = true;
                while !*seen_rx.borrow() && seen_rx.changed().await.is_ok() {}
                let _ = in_w.shutdown().await;
                break;
            }
        }
        assert!(
            saw_end_stream,
            "proxy must flush InvalidArgument HEADERS(END_STREAM) before closing"
        );
        req_fwd.abort();
        drop(listener);
    });

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_of_runtime(
        &worker_registry,
        proxy_port,
        WorkerType::Regular,
        RuntimeType::Vllm,
        &[],
    );
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        policies,
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = RequestPipeline::build(Endpoint::Embeddings, Mode::Regular, &deps)
        .expect("embeddings pipeline");
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let loaded = Arc::clone(&tokenizer);
    tokenizer_registry
        .load("tokenizer-id", MODEL, "test", || async move { Ok(loaded) })
        .await
        .expect("load mock tokenizer");
    let components = shared_components(tokenizer_registry, worker_registry, false);
    let bed = Bed {
        pipeline,
        components,
        tokenizer,
        stub: stub.clone(),
        worker: Arc::clone(&worker),
    };

    let task = tokio::spawn(async move {
        let out = bed
            .embed(json!({"model": MODEL, "input": [[1], [3]]}))
            .await;
        (out, bed.breaker_counts())
    });

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let seen = stub
            .seen_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let finished = stub
            .finished
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if seen.contains(&vec![3]) && finished.contains(&vec![1]) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for embed calls"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    let _ = both_seen_tx.send(true);
    let proxy_joined = tokio::time::timeout(CASE_CAP, accept_task).await;
    let _ = let_go.send(true);
    proxy_joined
        .expect("proxy finishes")
        .expect("proxy task joined");

    let ((status, body), breaker) = tokio::time::timeout(CASE_CAP, task)
        .await
        .expect("embed task finishes")
        .expect("embed task joined");
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(breaker, (1, 0), "batch records one failure sample");
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "later transport reset must veto worker despite earlier InvalidArgument"
    );
}
