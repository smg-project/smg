//! KV event streams ride a lazily dialed sibling HTTP/2 connection isolated from primary RPCs.

use std::{
    collections::HashMap,
    net::SocketAddr,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, PoisonError,
    },
    time::Duration,
};

use futures::Stream;
use smg_grpc_client::{
    channel::policy_refusal,
    common_proto as common, sglang_proto, tokenspeed_proto, trtllm_proto,
    vllm_proto::{self as vllm, generate_response},
    NoopTraceInjector, SglangSchedulerClient, TokenSpeedSchedulerClient, TrtllmServiceClient,
    VllmEngineClient,
};
use smg_worker::worker::{EngineDial, GrpcSendPolicy};
use tokio::{
    io::copy_bidirectional,
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot, Notify},
};
use tokio_stream::{
    wrappers::{ReceiverStream, TcpListenerStream},
    StreamExt as _,
};
use tonic::{transport::Server, Code, Request, Response, Status};

type ServerStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

const TEST_API_KEY: &str = "kv-isolation-secret";
const POLICY_REASON: &str = "plaintext disabled for test";

struct TogglePolicy(Arc<AtomicBool>);

impl GrpcSendPolicy for TogglePolicy {
    fn check(&self) -> Result<(), &'static str> {
        if self.0.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(POLICY_REASON)
        }
    }
}

#[derive(Default)]
struct Recorded {
    health_peers: Mutex<Vec<SocketAddr>>,
    kv_peers: Mutex<Vec<SocketAddr>>,
    health_auth: Mutex<Vec<Option<String>>>,
    kv_auth: Mutex<Vec<Option<String>>>,
    generate_peer: Mutex<Option<SocketAddr>>,
}

fn push<T>(slot: &Mutex<Vec<T>>, value: T) {
    slot.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(value);
}

fn snapshot<T: Clone>(slot: &Mutex<Vec<T>>) -> Vec<T> {
    slot.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

fn auth_header<T>(req: &Request<T>) -> Option<String> {
    req.metadata()
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
}

struct KillProxy {
    endpoint: String,
    accepted: Arc<AtomicUsize>,
    killers: Arc<Mutex<HashMap<SocketAddr, oneshot::Sender<()>>>>,
}

impl KillProxy {
    #[expect(
        clippy::disallowed_methods,
        clippy::expect_used,
        reason = "test proxy runs for the lifetime of one test case"
    )]
    async fn start(backend: SocketAddr) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind proxy listener");
        let addr = listener.local_addr().expect("proxy local addr");
        let accepted = Arc::new(AtomicUsize::new(0));
        let killers = Arc::new(Mutex::new(HashMap::new()));
        let accepted_task = Arc::clone(&accepted);
        let killers_task = Arc::clone(&killers);
        tokio::spawn(async move {
            while let Ok((mut client, _)) = listener.accept().await {
                accepted_task.fetch_add(1, Ordering::AcqRel);
                let _ = client.set_nodelay(true);
                let Ok(mut upstream) = TcpStream::connect(backend).await else {
                    continue;
                };
                let _ = upstream.set_nodelay(true);
                let Ok(upstream_local) = upstream.local_addr() else {
                    continue;
                };
                let (kill_tx, mut kill_rx) = oneshot::channel::<()>();
                killers_task
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(upstream_local, kill_tx);
                tokio::spawn(async move {
                    tokio::select! {
                        _ = copy_bidirectional(&mut client, &mut upstream) => {}
                        _ = &mut kill_rx => {}
                    }
                });
            }
        });
        Self {
            endpoint: format!("http://{addr}"),
            accepted,
            killers,
        }
    }

    fn kill(&self, peer: SocketAddr) {
        let tx = self
            .killers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&peer);
        if let Some(tx) = tx {
            let _ = tx.send(());
        }
    }
}

#[derive(Clone)]
struct MockEngine {
    seen: Arc<Recorded>,
    release_second_token: Arc<Notify>,
    keep_kv_open: bool,
}

impl MockEngine {
    #[expect(
        clippy::expect_used,
        reason = "mock server receives requests over loopback TCP with a peer address"
    )]
    fn note_health<T>(&self, req: &Request<T>) {
        push(&self.seen.health_peers, req.remote_addr().expect("peer"));
        push(&self.seen.health_auth, auth_header(req));
    }

    #[expect(
        clippy::disallowed_methods,
        clippy::expect_used,
        reason = "mock KV stream runs until the test drops or kills it"
    )]
    fn handle_kv(
        &self,
        req: Request<common::SubscribeKvEventsRequest>,
    ) -> Response<ReceiverStream<Result<common::KvEventBatch, Status>>> {
        push(&self.seen.kv_peers, req.remote_addr().expect("peer"));
        push(&self.seen.kv_auth, auth_header(&req));
        let seq = req.into_inner().start_sequence_number;
        let (tx, rx) = mpsc::channel(4);
        let keep_open = self.keep_kv_open;
        tokio::spawn(async move {
            let batch = common::KvEventBatch {
                sequence_number: seq + 1,
                ..Default::default()
            };
            if tx.send(Ok(batch)).await.is_ok() && keep_open {
                tx.closed().await;
            }
        });
        Response::new(ReceiverStream::new(rx))
    }
}

#[tonic::async_trait]
impl vllm::vllm_engine_server::VllmEngine for MockEngine {
    type GenerateStream = ReceiverStream<Result<vllm::GenerateResponse, Status>>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

    #[expect(
        clippy::disallowed_methods,
        clippy::expect_used,
        reason = "mock generate stream sends two tokens gated by a Notify"
    )]
    async fn generate(
        &self,
        request: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        *self
            .seen
            .generate_peer
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(request.remote_addr().expect("peer"));
        let (tx, rx) = mpsc::channel(4);
        let gate = Arc::clone(&self.release_second_token);
        tokio::spawn(async move {
            let first = vllm::GenerateResponse {
                response: Some(generate_response::Response::Chunk(
                    vllm::GenerateStreamChunk {
                        token_ids: vec![11],
                        ..Default::default()
                    },
                )),
            };
            if tx.send(Ok(first)).await.is_err() {
                return;
            }
            gate.notified().await;
            let second = vllm::GenerateResponse {
                response: Some(generate_response::Response::Chunk(
                    vllm::GenerateStreamChunk {
                        token_ids: vec![22],
                        ..Default::default()
                    },
                )),
            };
            let _ = tx.send(Ok(second)).await;
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn health_check(
        &self,
        request: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        self.note_health(&request);
        Ok(Response::new(vllm::HealthCheckResponse {
            healthy: true,
            message: "ok".to_owned(),
        }))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Ok(self.handle_kv(request))
    }

    async fn abort(
        &self,
        _request: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        Ok(Response::new(vllm::AbortResponse::default()))
    }

    async fn start_profile(
        &self,
        _request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _request: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _request: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _request: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _request: Request<vllm::GetLoadsRequest>,
    ) -> Result<Response<vllm::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }
}

#[tonic::async_trait]
impl sglang_proto::sglang_scheduler_server::SglangScheduler for MockEngine {
    type GenerateStream = ServerStream<sglang_proto::GenerateResponse>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

    async fn health_check(
        &self,
        request: Request<sglang_proto::HealthCheckRequest>,
    ) -> Result<Response<sglang_proto::HealthCheckResponse>, Status> {
        self.note_health(&request);
        Ok(Response::new(sglang_proto::HealthCheckResponse {
            healthy: true,
            message: "ok".to_owned(),
        }))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Ok(self.handle_kv(request))
    }

    async fn generate(
        &self,
        _request: Request<sglang_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _request: Request<sglang_proto::EmbedRequest>,
    ) -> Result<Response<sglang_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn abort(
        &self,
        _request: Request<sglang_proto::AbortRequest>,
    ) -> Result<Response<sglang_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _request: Request<sglang_proto::GetModelInfoRequest>,
    ) -> Result<Response<sglang_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _request: Request<sglang_proto::GetServerInfoRequest>,
    ) -> Result<Response<sglang_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _request: Request<sglang_proto::GetLoadsRequest>,
    ) -> Result<Response<sglang_proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn load_lo_ra_adapter(
        &self,
        _request: Request<sglang_proto::LoadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _request: Request<sglang_proto::UnloadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _request: Request<sglang_proto::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<Response<sglang_proto::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }
}

#[tonic::async_trait]
impl trtllm_proto::trtllm_service_server::TrtllmService for MockEngine {
    type GenerateStream = ServerStream<trtllm_proto::GenerateResponse>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

    async fn health_check(
        &self,
        request: Request<trtllm_proto::HealthCheckRequest>,
    ) -> Result<Response<trtllm_proto::HealthCheckResponse>, Status> {
        self.note_health(&request);
        Ok(Response::new(trtllm_proto::HealthCheckResponse {
            status: "OK".to_owned(),
        }))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Ok(self.handle_kv(request))
    }

    async fn generate(
        &self,
        _request: Request<trtllm_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn abort(
        &self,
        _request: Request<trtllm_proto::AbortRequest>,
    ) -> Result<Response<trtllm_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _request: Request<trtllm_proto::GetModelInfoRequest>,
    ) -> Result<Response<trtllm_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _request: Request<trtllm_proto::GetServerInfoRequest>,
    ) -> Result<Response<trtllm_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _request: Request<trtllm_proto::GetLoadsRequest>,
    ) -> Result<Response<trtllm_proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _request: Request<trtllm_proto::EmbedRequest>,
    ) -> Result<Response<trtllm_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }
}

#[tonic::async_trait]
impl tokenspeed_proto::token_speed_scheduler_server::TokenSpeedScheduler for MockEngine {
    type GenerateStream = ServerStream<tokenspeed_proto::GenerateResponse>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

    async fn health_check(
        &self,
        request: Request<tokenspeed_proto::HealthCheckRequest>,
    ) -> Result<Response<tokenspeed_proto::HealthCheckResponse>, Status> {
        self.note_health(&request);
        Ok(Response::new(tokenspeed_proto::HealthCheckResponse {
            healthy: true,
            message: "ok".to_owned(),
        }))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Ok(self.handle_kv(request))
    }

    async fn generate(
        &self,
        _request: Request<tokenspeed_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn abort(
        &self,
        _request: Request<tokenspeed_proto::AbortRequest>,
    ) -> Result<Response<tokenspeed_proto::AbortResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _request: Request<tokenspeed_proto::GetModelInfoRequest>,
    ) -> Result<Response<tokenspeed_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _request: Request<tokenspeed_proto::GetServerInfoRequest>,
    ) -> Result<Response<tokenspeed_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _request: Request<tokenspeed_proto::GetLoadsRequest>,
    ) -> Result<Response<tokenspeed_proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }
}

#[expect(
    clippy::disallowed_methods,
    clippy::expect_used,
    reason = "mock gRPC server runs for the lifetime of one test case"
)]
async fn serve_all(keep_kv_open: bool) -> (KillProxy, Arc<Recorded>, Arc<Notify>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind backend listener");
    let backend = listener.local_addr().expect("backend addr");
    let seen = Arc::new(Recorded::default());
    let gate = Arc::new(Notify::new());
    let engine = MockEngine {
        seen: Arc::clone(&seen),
        release_second_token: Arc::clone(&gate),
        keep_kv_open,
    };
    tokio::spawn(
        Server::builder()
            .add_service(vllm::vllm_engine_server::VllmEngineServer::new(
                engine.clone(),
            ))
            .add_service(
                sglang_proto::sglang_scheduler_server::SglangSchedulerServer::new(engine.clone()),
            )
            .add_service(
                trtllm_proto::trtllm_service_server::TrtllmServiceServer::new(engine.clone()),
            )
            .add_service(
                tokenspeed_proto::token_speed_scheduler_server::TokenSpeedSchedulerServer::new(
                    engine,
                ),
            )
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let proxy = KillProxy::start(backend).await;
    (proxy, seen, gate)
}

#[tokio::test]
async fn kv_stream_fault_leaves_inflight_generate_alive_and_redials_lazily() {
    let (proxy, seen, gate) = serve_all(true).await;
    let allow = Arc::new(AtomicBool::new(true));
    let dial = EngineDial::default()
        .with_api_key(TEST_API_KEY)
        .with_policy_guard(Some(TogglePolicy(Arc::clone(&allow))));
    let client =
        VllmEngineClient::connect_with(&proxy.endpoint, Arc::new(NoopTraceInjector), &dial)
            .await
            .expect("connect");

    client.health_check().await.expect("health_check");
    assert_eq!(
        proxy.accepted.load(Ordering::Acquire),
        1,
        "connect and primary RPCs must not eagerly dial the KV sibling"
    );

    let mut gen = client
        .generate(vllm::GenerateRequest {
            request_id: "r1".to_owned(),
            stream: true,
            ..Default::default()
        })
        .await
        .expect("generate starts");
    let first = gen
        .next()
        .await
        .expect("first token item")
        .expect("first token ok");
    let Some(generate_response::Response::Chunk(chunk)) = &first.response else {
        panic!("expected first chunk, got {first:?}");
    };
    assert_eq!(chunk.token_ids, vec![11]);

    let mut kv = client
        .subscribe_kv_events_with_load_records(0)
        .await
        .expect("kv stream opens");
    let batch1 = kv
        .message()
        .await
        .expect("first batch ok")
        .expect("first batch present");
    assert_eq!(batch1.sequence_number, 1);

    let primary_peer = snapshot(&seen.health_peers)[0];
    let generate_peer = seen
        .generate_peer
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .expect("generate peer");
    let kv_peer_1 = snapshot(&seen.kv_peers)[0];
    assert_eq!(generate_peer, primary_peer);
    assert_ne!(
        kv_peer_1, primary_peer,
        "SubscribeKvEvents must run on a dedicated HTTP/2 connection separate from Generate"
    );
    assert_eq!(proxy.accepted.load(Ordering::Acquire), 2);
    assert_eq!(
        snapshot(&seen.health_auth),
        vec![Some(format!("Bearer {TEST_API_KEY}"))]
    );
    assert_eq!(
        snapshot(&seen.kv_auth),
        vec![Some(format!("Bearer {TEST_API_KEY}"))]
    );

    // Drop ONLY the KV TCP socket while Generate is mid-stream.
    proxy.kill(kv_peer_1);
    let kv_ended = tokio::time::timeout(Duration::from_secs(5), kv.message())
        .await
        .expect("kv stream notices socket drop");
    assert!(
        matches!(kv_ended, Ok(None) | Err(_)),
        "dropped KV socket must end the KV stream, got {kv_ended:?}"
    );
    drop(kv);

    // Release token #2 on the in-flight Generate stream; primary connection must survive.
    gate.notify_one();
    let second = tokio::time::timeout(Duration::from_secs(5), gen.next())
        .await
        .expect("second token arrives")
        .expect("second token item")
        .expect("in-flight Generate must survive KV socket drop");
    let Some(generate_response::Response::Chunk(chunk2)) = &second.response else {
        panic!("expected second chunk, got {second:?}");
    };
    assert_eq!(chunk2.token_ids, vec![22]);
    assert!(gen.next().await.is_none());
    gen.mark_completed();

    // A new KV subscription re-dials on a fresh sibling socket while primary stays on #1.
    let mut kv2 = client
        .subscribe_kv_events_with_load_records(1)
        .await
        .expect("kv stream reconnects");
    let batch2 = kv2
        .message()
        .await
        .expect("second batch ok")
        .expect("second batch present");
    assert_eq!(batch2.sequence_number, 2);
    let kv_peer_2 = snapshot(&seen.kv_peers)[1];
    assert_ne!(kv_peer_2, primary_peer);
    assert_ne!(kv_peer_2, kv_peer_1);
    client
        .health_check()
        .await
        .expect("primary still healthy on original socket");
    assert_eq!(snapshot(&seen.health_peers)[1], primary_peer);

    // Policy guard changes apply to the sibling channel too.
    allow.store(false, Ordering::Release);
    let refused = client
        .subscribe_kv_events(2)
        .await
        .expect_err("policy refusal must block sibling KV calls");
    assert_eq!(refused.code(), Code::Unavailable);
    assert_eq!(policy_refusal(&refused), Some(POLICY_REASON));
}

#[tokio::test]
async fn every_kv_engine_family_isolates_kv_and_load_streams_on_one_sibling() {
    let (proxy, seen, _gate) = serve_all(false).await;

    let sglang = SglangSchedulerClient::connect(&proxy.endpoint)
        .await
        .expect("sglang connect");
    sglang.health_check().await.expect("sglang health");
    let _ = sglang.subscribe_kv_events(0).await.expect("sglang kv");
    let _ = sglang.subscribe_load_records().await.expect("sglang loads");
    let sglang_clone = sglang.clone();
    let _ = sglang_clone
        .subscribe_kv_events_with_load_records(1)
        .await
        .expect("sglang clone kv");

    let trtllm = TrtllmServiceClient::connect(&proxy.endpoint)
        .await
        .expect("trtllm connect");
    trtllm.health_check().await.expect("trtllm health");
    let _ = trtllm.subscribe_kv_events(0).await.expect("trtllm kv");
    let _ = trtllm.subscribe_load_records().await.expect("trtllm loads");

    let tokenspeed = TokenSpeedSchedulerClient::connect(&proxy.endpoint)
        .await
        .expect("tokenspeed connect");
    tokenspeed.health_check().await.expect("tokenspeed health");
    let _ = tokenspeed
        .subscribe_kv_events(0)
        .await
        .expect("tokenspeed kv");
    let _ = tokenspeed
        .subscribe_load_records()
        .await
        .expect("tokenspeed loads");

    let health = snapshot(&seen.health_peers);
    let kv = snapshot(&seen.kv_peers);
    assert_eq!(health.len(), 3);
    assert_eq!(kv.len(), 7);
    assert_ne!(kv[0], health[0], "sglang KV must use a sibling socket");
    assert_eq!(
        kv[1], kv[0],
        "sglang loads_only must reuse the KV sibling socket"
    );
    assert_eq!(
        kv[2], kv[0],
        "cloned sglang client must share the KV sibling socket"
    );
    assert_ne!(kv[3], health[1], "trtllm KV must use a sibling socket");
    assert_eq!(kv[4], kv[3], "trtllm loads_only must reuse sibling socket");
    assert_ne!(kv[5], health[2], "tokenspeed KV must use a sibling socket");
    assert_eq!(
        kv[6], kv[5],
        "tokenspeed loads_only must reuse sibling socket"
    );
}
