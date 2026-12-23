#![expect(
    clippy::expect_used,
    reason = "integration test helpers panic on setup failure"
)]

use std::{
    collections::HashMap,
    convert::Infallible,
    future::Future,
    io,
    net::{IpAddr, Ipv4Addr},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{Context, Poll},
    time::Duration,
};

use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair,
    SanType,
};
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    version::{TLS12, TLS13},
    ServerConfig,
};
use smg_grpc_client::{
    common_proto as common, connect_channel_with_tls, sglang_proto, tokenspeed_proto, trtllm_proto,
    vllm_proto, Channel, GrpcTlsConfig, NoopTraceInjector, SglangSchedulerClient,
    TokenSpeedSchedulerClient, TrtllmServiceClient, VllmEngineClient, DEFAULT_CONNECT_TIMEOUT,
    INSTANCE_ID_METADATA_KEY,
};
use smg_worker::worker::{EngineDial, GrpcSendPolicy};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot},
};
use tokio_rustls::{server::TlsStream, TlsAcceptor};
use tokio_stream::{wrappers::ReceiverStream, StreamExt};
use tonic::{
    body::Body,
    codegen::{
        http::{Request as HttpRequest, Response as HttpResponse},
        Service,
    },
    server::NamedService,
    transport::{server::Connected, Server},
    Code, Request, Response, Status,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ConnId(usize);

struct CuttableIo<S> {
    inner: S,
    conn_id: usize,
    cut_rx: Option<oneshot::Receiver<()>>,
    cut: bool,
}

impl<S> CuttableIo<S> {
    fn new(inner: S, conn_id: usize) -> (Self, oneshot::Sender<()>) {
        let (cut_tx, cut_rx) = oneshot::channel();
        (
            Self {
                inner,
                conn_id,
                cut_rx: Some(cut_rx),
                cut: false,
            },
            cut_tx,
        )
    }

    fn poll_cut(&mut self, cx: &mut Context<'_>) -> bool {
        if self.cut {
            return true;
        }
        if let Some(rx) = self.cut_rx.as_mut() {
            match Pin::new(rx).poll(cx) {
                Poll::Ready(Ok(())) => {
                    self.cut = true;
                    self.cut_rx = None;
                }
                Poll::Ready(Err(_)) => {
                    self.cut_rx = None;
                }
                Poll::Pending => {}
            }
        }
        self.cut
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> Connected for CuttableIo<S> {
    type ConnectInfo = ConnId;

    fn connect_info(&self) -> Self::ConnectInfo {
        ConnId(self.conn_id)
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for CuttableIo<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.poll_cut(cx) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "test cut connection",
            )));
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for CuttableIo<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if self.poll_cut(cx) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "test cut connection",
            )));
        }
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.poll_cut(cx) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "test cut connection",
            )));
        }
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.poll_cut(cx) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "test cut connection",
            )));
        }
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[derive(Clone, Debug)]
struct CallRecord {
    call: &'static str,
    conn_id: usize,
    auth: Option<String>,
    start_seq: Option<u64>,
}

#[derive(Default)]
struct ServerState {
    calls: Mutex<Vec<CallRecord>>,
    cutters: Mutex<HashMap<usize, oneshot::Sender<()>>>,
    gen_gate: Mutex<Option<oneshot::Receiver<()>>>,
    kv_senders: Mutex<Vec<mpsc::Sender<Result<common::KvEventBatch, Status>>>>,
    hold_kv_stream: AtomicBool,
    reject_get_loads: AtomicBool,
    instance_id: Mutex<Option<String>>,
    health_calls: AtomicUsize,
    second_health_gate: Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
    zero_first_seq: AtomicBool,
    silent_kv_stream: AtomicBool,
}

#[derive(Clone)]
struct MockHealth {
    state: Arc<ServerState>,
}

impl NamedService for MockHealth {
    const NAME: &'static str = "grpc.health.v1.Health";
}

impl Service<HttpRequest<Body>> for MockHealth {
    type Response = HttpResponse<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: HttpRequest<Body>) -> Self::Future {
        let state = Arc::clone(&self.state);
        let n = state.health_calls.fetch_add(1, Ordering::AcqRel) + 1;
        let gate = if n == 2 {
            state
                .second_health_gate
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
        } else {
            None
        };
        Box::pin(async move {
            if let Some((entered_tx, release_rx)) = gate {
                let _ = entered_tx.send(());
                let _ = release_rx.await;
            }
            let id = state
                .instance_id
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            let mut builder = HttpResponse::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .header("grpc-status", "0");
            if let Some(id) = id {
                builder = builder.header(INSTANCE_ID_METADATA_KEY, id);
            }
            Ok(builder.body(Body::empty()).expect("health response"))
        })
    }
}

impl ServerState {
    fn record_with_seq<T>(
        &self,
        call: &'static str,
        req: &Request<T>,
        start_seq: Option<u64>,
    ) -> usize {
        let conn_id = req.extensions().get::<ConnId>().expect("ConnId").0;
        let auth = req
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(CallRecord {
                call,
                conn_id,
                auth,
                start_seq,
            });
        conn_id
    }

    fn record<T>(&self, call: &'static str, req: &Request<T>) -> usize {
        self.record_with_seq(call, req, None)
    }

    fn cut_connection(&self, conn_id: usize) {
        if let Some(tx) = self
            .cutters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&conn_id)
        {
            let _ = tx.send(());
        }
    }

    fn cut_all(&self) {
        let cutters: Vec<_> = self
            .cutters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain()
            .collect();
        for (_, tx) in cutters {
            let _ = tx.send(());
        }
    }

    fn calls(&self) -> Vec<CallRecord> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[derive(Clone)]
struct TrackingEngine {
    state: Arc<ServerState>,
}

type KvStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

impl TrackingEngine {
    async fn handle_subscribe(
        &self,
        call: &'static str,
        req: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<KvStream>, Status> {
        let start_seq = req.get_ref().start_sequence_number;
        self.state.record_with_seq(call, &req, Some(start_seq));
        let asked = req.into_inner();
        let (tx, rx) = mpsc::channel(16);
        if !self.state.silent_kv_stream.load(Ordering::Acquire) {
            let seq = if self.state.zero_first_seq.load(Ordering::Acquire) {
                asked.start_sequence_number
            } else {
                asked.start_sequence_number + 1
            };
            let batch = common::KvEventBatch {
                sequence_number: seq,
                load: asked
                    .load_records_before_first_batch
                    .then(|| common::EngineLoad {
                        running_requests: 1,
                        waiting_requests: 0,
                        load_only: asked.loads_only,
                        ..Default::default()
                    }),
                ..Default::default()
            };
            let _ = tx.send(Ok(batch)).await;
        }
        if self.state.hold_kv_stream.load(Ordering::Acquire) {
            self.state
                .kv_senders
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(tx);
        }
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

#[tonic::async_trait]
impl vllm_proto::vllm_engine_server::VllmEngine for TrackingEngine {
    type GenerateStream = ReceiverStream<Result<vllm_proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = KvStream;

    async fn generate(
        &self,
        req: Request<vllm_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.state.record("vllm Generate", &req);
        let (tx, rx) = mpsc::channel(4);
        let gate = self
            .state
            .gen_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        #[expect(clippy::disallowed_methods, reason = "test generate stream emitter")]
        tokio::spawn(async move {
            let chunk = vllm_proto::GenerateResponse {
                response: Some(vllm_proto::generate_response::Response::Chunk(
                    vllm_proto::GenerateStreamChunk {
                        token_ids: vec![1],
                        ..Default::default()
                    },
                )),
            };
            if tx.send(Ok(chunk)).await.is_err() {
                return;
            }
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            let done = vllm_proto::GenerateResponse {
                response: Some(vllm_proto::generate_response::Response::Complete(
                    vllm_proto::GenerateComplete {
                        output_ids: vec![1, 2],
                        finish_reason: "stop".to_string(),
                        ..Default::default()
                    },
                )),
            };
            let _ = tx.send(Ok(done)).await;
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn embed(
        &self,
        _: Request<vllm_proto::EmbedRequest>,
    ) -> Result<Response<vllm_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        req: Request<vllm_proto::HealthCheckRequest>,
    ) -> Result<Response<vllm_proto::HealthCheckResponse>, Status> {
        self.state.record("vllm HealthCheck", &req);
        Ok(Response::new(vllm_proto::HealthCheckResponse {
            healthy: true,
            message: "ok".to_string(),
        }))
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn abort(
        &self,
        _: Request<vllm_proto::AbortRequest>,
    ) -> Result<Response<vllm_proto::AbortResponse>, Status> {
        Ok(Response::new(vllm_proto::AbortResponse {}))
    }

    async fn get_model_info(
        &self,
        _: Request<vllm_proto::GetModelInfoRequest>,
    ) -> Result<Response<vllm_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _: Request<vllm_proto::GetServerInfoRequest>,
    ) -> Result<Response<vllm_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        req: Request<vllm_proto::GetLoadsRequest>,
    ) -> Result<Response<vllm_proto::GetLoadsResponse>, Status> {
        self.state.record("vllm GetLoads", &req);
        if self.state.reject_get_loads.load(Ordering::Acquire) {
            return Err(Status::deadline_exceeded("primary get_loads rejected"));
        }
        Ok(Response::new(vllm_proto::GetLoadsResponse {
            dp_rank_count: 1,
            loads: vec![vllm_proto::SchedulerLoad {
                dp_rank: 0,
                num_running_reqs: 1,
                ..Default::default()
            }],
            ..Default::default()
        }))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        req: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.handle_subscribe("vllm SubscribeKvEvents", req).await
    }
}

#[tonic::async_trait]
impl sglang_proto::sglang_scheduler_server::SglangScheduler for TrackingEngine {
    type GenerateStream = ReceiverStream<Result<sglang_proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = KvStream;

    async fn generate(
        &self,
        _: Request<sglang_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _: Request<sglang_proto::EmbedRequest>,
    ) -> Result<Response<sglang_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        req: Request<sglang_proto::HealthCheckRequest>,
    ) -> Result<Response<sglang_proto::HealthCheckResponse>, Status> {
        self.state.record("sglang HealthCheck", &req);
        Ok(Response::new(sglang_proto::HealthCheckResponse {
            healthy: true,
            message: "ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _: Request<sglang_proto::AbortRequest>,
    ) -> Result<Response<sglang_proto::AbortResponse>, Status> {
        Ok(Response::new(sglang_proto::AbortResponse::default()))
    }

    async fn get_model_info(
        &self,
        _: Request<sglang_proto::GetModelInfoRequest>,
    ) -> Result<Response<sglang_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _: Request<sglang_proto::GetServerInfoRequest>,
    ) -> Result<Response<sglang_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        req: Request<sglang_proto::GetLoadsRequest>,
    ) -> Result<Response<sglang_proto::GetLoadsResponse>, Status> {
        self.state.record("sglang GetLoads", &req);
        Ok(Response::new(sglang_proto::GetLoadsResponse::default()))
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        req: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.handle_subscribe("sglang SubscribeKvEvents", req).await
    }

    async fn load_lo_ra_adapter(
        &self,
        _: Request<sglang_proto::LoadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _: Request<sglang_proto::UnloadLoRaAdapterRequest>,
    ) -> Result<Response<sglang_proto::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _: Request<sglang_proto::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<Response<sglang_proto::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }
}

#[tonic::async_trait]
impl trtllm_proto::trtllm_service_server::TrtllmService for TrackingEngine {
    type GenerateStream = ReceiverStream<Result<trtllm_proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = KvStream;

    async fn generate(
        &self,
        _: Request<trtllm_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _: Request<trtllm_proto::EmbedRequest>,
    ) -> Result<Response<trtllm_proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        req: Request<trtllm_proto::HealthCheckRequest>,
    ) -> Result<Response<trtllm_proto::HealthCheckResponse>, Status> {
        self.state.record("trtllm HealthCheck", &req);
        Ok(Response::new(trtllm_proto::HealthCheckResponse {
            status: "OK".to_string(),
        }))
    }

    async fn abort(
        &self,
        _: Request<trtllm_proto::AbortRequest>,
    ) -> Result<Response<trtllm_proto::AbortResponse>, Status> {
        Ok(Response::new(trtllm_proto::AbortResponse {
            success: true,
            message: String::new(),
        }))
    }

    async fn get_model_info(
        &self,
        _: Request<trtllm_proto::GetModelInfoRequest>,
    ) -> Result<Response<trtllm_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _: Request<trtllm_proto::GetServerInfoRequest>,
    ) -> Result<Response<trtllm_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        req: Request<trtllm_proto::GetLoadsRequest>,
    ) -> Result<Response<trtllm_proto::GetLoadsResponse>, Status> {
        self.state.record("trtllm GetLoads", &req);
        Ok(Response::new(trtllm_proto::GetLoadsResponse::default()))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        req: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.handle_subscribe("trtllm SubscribeKvEvents", req).await
    }
}

#[tonic::async_trait]
impl tokenspeed_proto::token_speed_scheduler_server::TokenSpeedScheduler for TrackingEngine {
    type GenerateStream = ReceiverStream<Result<tokenspeed_proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = KvStream;

    async fn generate(
        &self,
        _: Request<tokenspeed_proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        req: Request<tokenspeed_proto::HealthCheckRequest>,
    ) -> Result<Response<tokenspeed_proto::HealthCheckResponse>, Status> {
        self.state.record("tokenspeed HealthCheck", &req);
        Ok(Response::new(tokenspeed_proto::HealthCheckResponse {
            healthy: true,
            message: "ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _: Request<tokenspeed_proto::AbortRequest>,
    ) -> Result<Response<tokenspeed_proto::AbortResponse>, Status> {
        Ok(Response::new(tokenspeed_proto::AbortResponse::default()))
    }

    async fn get_model_info(
        &self,
        _: Request<tokenspeed_proto::GetModelInfoRequest>,
    ) -> Result<Response<tokenspeed_proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _: Request<tokenspeed_proto::GetServerInfoRequest>,
    ) -> Result<Response<tokenspeed_proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        req: Request<tokenspeed_proto::GetLoadsRequest>,
    ) -> Result<Response<tokenspeed_proto::GetLoadsResponse>, Status> {
        self.state.record("tokenspeed GetLoads", &req);
        Ok(Response::new(tokenspeed_proto::GetLoadsResponse::default()))
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        req: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.handle_subscribe("tokenspeed SubscribeKvEvents", req)
            .await
    }
}

struct RunningServer {
    url: String,
    state: Arc<ServerState>,
    stop_accept: Option<oneshot::Sender<()>>,
}

impl RunningServer {
    async fn start() -> Self {
        Self::start_with_instance(Some("single-instance".to_owned())).await
    }

    async fn start_with_instance(instance_id: Option<String>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let state = Arc::new(ServerState {
            instance_id: Mutex::new(instance_id),
            ..Default::default()
        });
        let engine = TrackingEngine {
            state: Arc::clone(&state),
        };
        let health = MockHealth {
            state: Arc::clone(&state),
        };
        let (conn_tx, conn_rx) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(32);
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        let next_id = Arc::new(AtomicUsize::new(1));
        let accept_state = Arc::clone(&state);
        #[expect(clippy::disallowed_methods, reason = "test accept loop")]
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _)) = accepted else { break };
                        let id = next_id.fetch_add(1, Ordering::AcqRel);
                        let (io, cut_tx) = CuttableIo::new(stream, id);
                        accept_state
                            .cutters
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .insert(id, cut_tx);
                        if conn_tx.send(Ok(io)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        });
        let router = Server::builder()
            .add_service(health)
            .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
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
            );
        #[expect(clippy::disallowed_methods, reason = "test gRPC server")]
        tokio::spawn(router.serve_with_incoming(ReceiverStream::new(conn_rx)));
        Self {
            url: format!("grpc://{addr}"),
            state,
            stop_accept: Some(stop_tx),
        }
    }

    fn stop_accepting(&mut self) {
        if let Some(tx) = self.stop_accept.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop_accepting();
    }
}

struct TogglePolicy(Arc<AtomicBool>);

impl GrpcSendPolicy for TogglePolicy {
    fn check(&self) -> Result<(), &'static str> {
        self.0
            .load(Ordering::Acquire)
            .then_some(())
            .ok_or("plaintext refused by policy")
    }
}

#[tokio::test]
async fn every_kv_engine_family_isolates_kv_and_load_streams_on_one_sibling() {
    assert!(
        size_of::<Channel>() <= 24,
        "Channel must stay compact without stack growth (got {} bytes)",
        size_of::<Channel>()
    );
    let server = RunningServer::start().await;
    let allow_plaintext = Arc::new(AtomicBool::new(true));
    let dial = EngineDial::default()
        .with_api_key("secret-token")
        .with_policy_guard(Some(TogglePolicy(Arc::clone(&allow_plaintext))));
    let traces: smg_grpc_client::BoxedTraceInjector = Arc::new(NoopTraceInjector);

    // SGLang
    let sglang = SglangSchedulerClient::connect_with(&server.url, Arc::clone(&traces), &dial)
        .await
        .expect("sglang connect");
    sglang.health_check().await.expect("sglang health");
    sglang.get_loads(vec![]).await.expect("sglang loads");
    let mut s1 = sglang.subscribe_kv_events(0).await.expect("sglang kv");
    assert_eq!(s1.message().await.unwrap().unwrap().sequence_number, 1);
    let mut s2 = sglang
        .subscribe_kv_events_with_load_records(1)
        .await
        .expect("sglang kv+loads");
    assert_eq!(s2.message().await.unwrap().unwrap().sequence_number, 2);
    let mut s3 = sglang.subscribe_load_records().await.expect("sglang loads");
    assert_eq!(s3.message().await.unwrap().unwrap().sequence_number, 1);

    // vLLM
    let vllm = VllmEngineClient::connect_with(&server.url, Arc::clone(&traces), &dial)
        .await
        .expect("vllm connect");
    vllm.health_check().await.expect("vllm health");
    let mut v1 = vllm.subscribe_kv_events(0).await.expect("vllm kv");
    assert_eq!(v1.message().await.unwrap().unwrap().sequence_number, 1);
    let mut v2 = vllm
        .subscribe_kv_events_with_load_records(1)
        .await
        .expect("vllm kv+loads");
    assert_eq!(v2.message().await.unwrap().unwrap().sequence_number, 2);
    let mut v3 = vllm.subscribe_load_records().await.expect("vllm loads");
    assert_eq!(v3.message().await.unwrap().unwrap().sequence_number, 1);

    // TensorRT-LLM
    let trt = TrtllmServiceClient::connect_with(&server.url, Arc::clone(&traces), &dial)
        .await
        .expect("trt connect");
    trt.health_check().await.expect("trt health");
    let mut t1 = trt.subscribe_kv_events(0).await.expect("trt kv");
    assert_eq!(t1.message().await.unwrap().unwrap().sequence_number, 1);
    let mut t2 = trt
        .subscribe_kv_events_with_load_records(1)
        .await
        .expect("trt kv+loads");
    assert_eq!(t2.message().await.unwrap().unwrap().sequence_number, 2);
    let mut t3 = trt.subscribe_load_records().await.expect("trt loads");
    assert_eq!(t3.message().await.unwrap().unwrap().sequence_number, 1);

    // TokenSpeed
    let ts = TokenSpeedSchedulerClient::connect_with(&server.url, Arc::clone(&traces), &dial)
        .await
        .expect("ts connect");
    ts.health_check().await.expect("ts health");
    let mut k1 = ts.subscribe_kv_events(0).await.expect("ts kv");
    assert_eq!(k1.message().await.unwrap().unwrap().sequence_number, 1);
    let mut k2 = ts
        .subscribe_kv_events_with_load_records(1)
        .await
        .expect("ts kv+loads");
    assert_eq!(k2.message().await.unwrap().unwrap().sequence_number, 2);
    let mut k3 = ts.subscribe_load_records().await.expect("ts loads");
    assert_eq!(k3.message().await.unwrap().unwrap().sequence_number, 1);

    let calls = server.state.calls();
    for (family, primary_call, kv_call) in [
        ("sglang", "sglang HealthCheck", "sglang SubscribeKvEvents"),
        ("vllm", "vllm HealthCheck", "vllm SubscribeKvEvents"),
        ("trtllm", "trtllm HealthCheck", "trtllm SubscribeKvEvents"),
        (
            "tokenspeed",
            "tokenspeed HealthCheck",
            "tokenspeed SubscribeKvEvents",
        ),
    ] {
        let primary = calls
            .iter()
            .find(|c| c.call == primary_call)
            .expect("primary call");
        let kvs: Vec<&CallRecord> = calls.iter().filter(|c| c.call == kv_call).collect();
        assert_eq!(kvs.len(), 3, "{family}: expected 3 subscribe calls");
        assert_ne!(
            primary.conn_id, kvs[0].conn_id,
            "{family}: SubscribeKvEvents must run on a dedicated HTTP/2 connection separate from primary"
        );
        assert!(
            kvs.iter().all(|c| c.conn_id == kvs[0].conn_id),
            "{family}: all KV/load streams must share one sibling connection: {kvs:?}"
        );
        assert!(
            kvs.iter()
                .all(|c| c.auth.as_deref() == Some("Bearer secret-token")),
            "{family}: sibling must preserve Authorization header: {kvs:?}"
        );
    }

    // Sibling must also honor GrpcSendPolicy.
    allow_plaintext.store(false, Ordering::Release);
    let refused = vllm
        .subscribe_kv_events(9)
        .await
        .expect_err("sibling must refuse when policy forbids plaintext");
    assert_eq!(refused.code(), Code::Unavailable);
    assert!(refused.message().contains("plaintext refused by policy"));
}

#[tokio::test]
async fn grpcs_tls_isolates_kv_events_onto_a_dedicated_tls_sibling() {
    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params
        .distinguished_name
        .push(DnType::CommonName, "test-ca");
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_cert = ca_params.self_signed(&ca_key).expect("ca cert");
    let ca_pem = ca_cert.pem().into_bytes();
    let issuer = Issuer::new(ca_params, ca_key);

    let mut srv_params = CertificateParams::default();
    srv_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    srv_params
        .subject_alt_names
        .push(SanType::IpAddress(IpAddr::V4(Ipv4Addr::LOCALHOST)));
    let srv_key = KeyPair::generate().expect("srv key");
    let srv_cert = srv_params.signed_by(&srv_key, &issuer).expect("srv cert");
    let cert_der: Vec<CertificateDer<'static>> =
        CertificateDer::pem_slice_iter(srv_cert.pem().as_bytes())
            .collect::<Result<_, _>>()
            .expect("cert der");
    let key_der = PrivateKeyDer::from_pem_slice(srv_key.serialize_pem().as_bytes()).expect("key");

    let mut tls_server = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_protocol_versions(&[&TLS13, &TLS12])
        .expect("versions")
        .with_no_client_auth()
        .with_single_cert(cert_der, key_der)
        .expect("single cert");
    tls_server.alpn_protocols = vec![b"h2".to_vec()];
    let acceptor = TlsAcceptor::from(Arc::new(tls_server));

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let state = Arc::new(ServerState {
        instance_id: Mutex::new(Some("tls-instance".to_owned())),
        ..Default::default()
    });
    let engine = TrackingEngine {
        state: Arc::clone(&state),
    };
    let health = MockHealth {
        state: Arc::clone(&state),
    };
    let (conn_tx, conn_rx) = mpsc::channel::<io::Result<CuttableIo<TlsStream<TcpStream>>>>(16);
    let next_id = Arc::new(AtomicUsize::new(1));
    #[expect(clippy::disallowed_methods, reason = "test TLS accept loop")]
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            let conn_tx = conn_tx.clone();
            let next_id = Arc::clone(&next_id);
            #[expect(clippy::disallowed_methods, reason = "test TLS handshake task")]
            tokio::spawn(async move {
                if let Ok(tls) = acceptor.accept(stream).await {
                    let id = next_id.fetch_add(1, Ordering::AcqRel);
                    let (io, _cut_tx) = CuttableIo::new(tls, id);
                    let _ = conn_tx.send(Ok(io)).await;
                }
            });
        }
    });
    #[expect(clippy::disallowed_methods, reason = "test TLS gRPC server")]
    tokio::spawn(
        Server::builder()
            .add_service(health)
            .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
                engine,
            ))
            .serve_with_incoming(ReceiverStream::new(conn_rx)),
    );

    let tls = GrpcTlsConfig::from_pem(&[ca_pem], None).expect("tls config");
    let dial = EngineDial::default().with_api_key("tls-secret");
    let channel = connect_channel_with_tls(
        &format!("grpcs://{addr}"),
        DEFAULT_CONNECT_TIMEOUT,
        &dial,
        Some(tls),
    )
    .await
    .expect("grpcs connect");
    let client = VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector));
    client.health_check().await.expect("tls health");
    let mut kv = client.subscribe_kv_events(0).await.expect("tls kv");
    assert_eq!(kv.message().await.unwrap().unwrap().sequence_number, 1);

    let calls = state.calls();
    let primary = calls
        .iter()
        .find(|c| c.call == "vllm HealthCheck")
        .expect("tls health record");
    let sibling = calls
        .iter()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("tls kv record");
    assert_ne!(
        primary.conn_id, sibling.conn_id,
        "grpcs:// SubscribeKvEvents must run on a dedicated TLS sibling connection"
    );
    assert_eq!(sibling.auth.as_deref(), Some("Bearer tls-secret"));
}

#[tokio::test]
async fn kv_stream_fault_leaves_inflight_generate_alive_and_redials_lazily() {
    let server = RunningServer::start().await;
    server.state.hold_kv_stream.store(true, Ordering::Release);
    let (gate_tx, gate_rx) = oneshot::channel();
    *server
        .state
        .gen_gate
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(gate_rx);

    let client = VllmEngineClient::connect(&server.url)
        .await
        .expect("vllm connect");
    let mut gen_stream = client
        .generate(vllm_proto::GenerateRequest {
            request_id: "req-1".to_string(),
            ..Default::default()
        })
        .await
        .expect("generate start");
    let first = gen_stream
        .next()
        .await
        .expect("first chunk")
        .expect("chunk ok");
    assert!(matches!(
        first.response,
        Some(vllm_proto::generate_response::Response::Chunk(_))
    ));

    let mut kv_stream = client.subscribe_kv_events(0).await.expect("kv subscribe");
    let batch1 = kv_stream
        .message()
        .await
        .expect("batch1 ok")
        .expect("batch1 some");
    assert_eq!(batch1.sequence_number, 1);

    let calls = server.state.calls();
    let gen_conn = calls
        .iter()
        .find(|c| c.call == "vllm Generate")
        .expect("generate call")
        .conn_id;
    let kv_conn1 = calls
        .iter()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("kv call")
        .conn_id;
    assert_ne!(
        gen_conn, kv_conn1,
        "SubscribeKvEvents must run on a dedicated HTTP/2 connection separate from Generate"
    );

    // Cut ONLY the sibling TCP socket carrying SubscribeKvEvents.
    server.state.cut_connection(kv_conn1);

    // The KV stream sees the transport fault.
    let kv_err = tokio::time::timeout(Duration::from_secs(5), kv_stream.message())
        .await
        .expect("kv fault in time")
        .expect_err("kv stream must fail when its socket is cut");
    assert_ne!(kv_err.code(), Code::Ok);

    // In-flight Generate completes cleanly on the primary connection.
    let _ = gate_tx.send(());
    let done = tokio::time::timeout(Duration::from_secs(5), gen_stream.next())
        .await
        .expect("generate completion in time")
        .expect("completion frame")
        .expect("in-flight Generate must survive a sibling KV socket fault");
    assert!(matches!(
        done.response,
        Some(vllm_proto::generate_response::Response::Complete(_))
    ));
    gen_stream.mark_completed();

    // Next KV subscribe lazily redials a new sibling connection separate from primary and old sibling.
    let mut kv_stream2 = client.subscribe_kv_events(1).await.expect("kv lazy redial");
    let batch2 = kv_stream2
        .message()
        .await
        .expect("batch2 ok")
        .expect("batch2 some");
    assert_eq!(batch2.sequence_number, 2);

    let kv_conn2 = server
        .state
        .calls()
        .into_iter()
        .rev()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("second kv call")
        .conn_id;
    assert_ne!(
        kv_conn2, gen_conn,
        "redialled sibling must stay separate from primary"
    );
    assert_ne!(
        kv_conn2, kv_conn1,
        "redialled sibling must use a new TCP connection"
    );
}

#[cfg(feature = "engine-port")]
#[tokio::test]
async fn isolated_kv_fault_leaves_liveness_clean_whole_engine_drop_arms_unreachable_and_sibling_cannot_clear_it(
) {
    use smg_grpc_client::engine_port::GrpcConnector;
    use smg_worker::{
        connection::engine::NoConnector,
        health::{
            circuit_breaker::{CircuitBreakerConfig, CircuitState},
            liveness,
        },
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
            KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
        },
        load::monitor::{LoadConsumer, WorkerMonitor},
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::StallReason,
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };

    struct TestConsumer;

    impl LoadConsumer for TestConsumer {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
    }

    struct CountingSink {
        admitted: AtomicUsize,
    }

    impl KvEventSink for CountingSink {
        type Batch = common::KvEventBatch;
        type Id = usize;

        fn admit(&self, _: usize, _: u16, _: BatchFacts, _: &Self::Batch) -> BatchOutcome {
            self.admitted.fetch_add(1, Ordering::AcqRel);
            BatchOutcome::Applied
        }
        fn reconnected(&self, _: usize) {}
        fn resync(&self, _: usize, _: Option<u16>, _: ResyncReason) {}
        fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
            None
        }
        fn removed(&self, _: usize) {}
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct Host(Arc<CountingSink>);

    impl KvEventHost for Host {
        type Sink = CountingSink;
        type Ticket = ();

        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<Self::Sink>> {
            Some((Arc::clone(&self.0), 1))
        }
    }

    let mut server = RunningServer::start().await;
    server.state.hold_kv_stream.store(true, Ordering::Release);

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(&server.url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(60),
                window_duration: Duration::from_secs(60),
            })
            .engine_connector(Arc::new(GrpcConnector))
            .build(),
    );
    let runtime = worker.runtime_state().expect("runtime");
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry.register(Arc::clone(&worker)).expect("register");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(TestConsumer),
        1,
        false,
        false,
    ));
    monitor.start_event_loop();

    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    let _ = conn.health_answer().await.expect("initial primary health");
    liveness::on_contact(&worker);

    let sink = Arc::new(CountingSink {
        admitted: AtomicUsize::new(0),
    });
    let collector = KvEventCollector::new(Arc::new(Host(Arc::clone(&sink))));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    // Wait for first KV batch to arrive on sibling.
    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.admitted.load(Ordering::Acquire) == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("first KV batch admitted");

    let calls = server.state.calls();
    let primary_conn = calls
        .iter()
        .find(|c| c.call == "vllm HealthCheck")
        .expect("primary health")
        .conn_id;
    let sibling_conn1 = calls
        .iter()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("sibling subscribe")
        .conn_id;
    assert_ne!(primary_conn, sibling_conn1);

    // 1. Cut ONLY sibling socket: KV reconnects, liveness stays clean.
    server.state.cut_connection(sibling_conn1);
    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.admitted.load(Ordering::Acquire) < 2 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("sibling reconnected and delivered batch 2");
    assert!(
        !runtime.transport_failure_pending(),
        "isolated KV socket fault must not arm transport_failure_pending"
    );
    assert_eq!(worker.stall_reason(), None);

    // 2. Cut only primary while sibling keeps sending heartbeats and GetLoads returns
    // DeadlineExceeded so only the primary transport hook + liveness sweep can arm Unreachable.
    // Heartbeats use the latest sibling sender since primary redial cycles and re-verifies it.
    let (stop_hb_tx, mut stop_hb_rx) = oneshot::channel::<()>();
    let hb_state = Arc::clone(&server.state);
    #[expect(
        clippy::disallowed_methods,
        reason = "test continuous sibling heartbeat"
    )]
    let hb_task = tokio::spawn(async move {
        let mut seq = 100u64;
        loop {
            tokio::select! {
                _ = &mut stop_hb_rx => break,
                () = tokio::time::sleep(Duration::from_millis(150)) => {
                    let tx = hb_state
                        .kv_senders
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .last()
                        .cloned();
                    if let Some(tx) = tx {
                        let _ = tx
                            .send(Ok(common::KvEventBatch {
                                sequence_number: seq,
                                load: Some(common::EngineLoad {
                                    running_requests: 1,
                                    waiting_requests: 0,
                                    load_only: true,
                                    ..Default::default()
                                }),
                                ..Default::default()
                            }))
                            .await;
                        seq += 1;
                    }
                }
            }
        }
    });

    server.state.reject_get_loads.store(true, Ordering::Release);
    server.state.cut_connection(primary_conn);
    tokio::time::timeout(Duration::from_secs(5), async {
        while !runtime.transport_failure_pending() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("primary driver exit must arm transport_failure_pending");
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    // Wait for real liveness sweep loop to arm Unreachable after the 2 s stall budget while
    // sibling heartbeats continue uninterrupted.
    tokio::time::timeout(Duration::from_secs(5), async {
        while worker.stall_reason() != Some(StallReason::Unreachable) {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("real liveness sweep must arm Unreachable on primary failure");

    // Push additional event-bearing batches on the current live sibling stream (wait for the
    // collector's re-verified sibling stream if primary redial just cycled it).
    let before_admitted = sink.admitted.load(Ordering::Acquire);
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut seq = 10u64;
        while sink.admitted.load(Ordering::Acquire) < before_admitted + 3 {
            let tx = server
                .state
                .kv_senders
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .last()
                .cloned();
            if let Some(tx) = tx {
                let _ = tx
                    .send(Ok(common::KvEventBatch {
                        sequence_number: seq,
                        load: Some(common::EngineLoad {
                            running_requests: 1,
                            waiting_requests: 0,
                            load_only: false,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }))
                    .await;
                seq += 1;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("sibling heartbeats admitted");

    // Surviving sibling heartbeats MUST NOT clear primary Unreachable, transport_failure_pending,
    // or open circuit breaker.
    assert!(
        runtime.transport_failure_pending(),
        "sibling heartbeats must not clear primary transport_failure_pending"
    );
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Unreachable),
        "sibling heartbeats must not lift primary Unreachable veto"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "sibling heartbeats must not close open circuit breaker"
    );

    // Primary recovers while sibling continues pushing fresh load heartbeats and health checks are
    // disabled: recovery probe must lift Unreachable automatically within bounded ticks.
    server
        .state
        .reject_get_loads
        .store(false, Ordering::Release);
    tokio::time::timeout(Duration::from_secs(5), async {
        while worker.stall_reason().is_some()
            || runtime.transport_failure_pending()
            || worker.circuit_breaker_state() != CircuitState::Closed
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("primary recovery must clear Unreachable even while sibling pushes loads");
    let _ = stop_hb_tx.send(());
    let _ = hb_task.await;

    // 3. Whole-engine shutdown (listener stops + all sockets cut) triggers 2 s Unreachable.
    server.stop_accepting();
    server.state.cut_all();
    tokio::time::timeout(Duration::from_secs(5), async {
        while worker.stall_reason() != Some(StallReason::Unreachable) {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("whole-engine shutdown must trigger 2 s StallReason::Unreachable via primary hook");

    collector.stop().await;
    monitor.stop().await;
}

#[tokio::test]
async fn vip_routing_to_distinct_server_instances_falls_back_to_shared_primary_channel() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind vip");
    let vip_addr = listener.local_addr().expect("vip addr");

    let state_a = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-a".to_owned())),
        ..Default::default()
    });
    let state_b = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-b".to_owned())),
        ..Default::default()
    });
    let (tx_a, rx_a) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (tx_b, rx_b) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();

    let accept_a = Arc::clone(&state_a);
    let accept_b = Arc::clone(&state_b);
    #[expect(
        clippy::disallowed_methods,
        reason = "test VIP round-robin accept loop"
    )]
    tokio::spawn(async move {
        let mut idx = 0usize;
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    idx += 1;
                    let (io, cut_tx) = CuttableIo::new(stream, idx);
                    if idx % 2 == 1 {
                        accept_a.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_a.send(Ok(io)).await.is_err() {
                            break;
                        }
                    } else {
                        accept_b.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_b.send(Ok(io)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });

    for (st, rx) in [(Arc::clone(&state_a), rx_a), (Arc::clone(&state_b), rx_b)] {
        let health = MockHealth {
            state: Arc::clone(&st),
        };
        let engine = TrackingEngine { state: st };
        #[expect(clippy::disallowed_methods, reason = "test replica server")]
        tokio::spawn(
            Server::builder()
                .add_service(health)
                .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
                    engine,
                ))
                .serve_with_incoming(ReceiverStream::new(rx)),
        );
    }

    let vip_url = format!("grpc://{vip_addr}");
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let client = VllmEngineClient::connect_with(&vip_url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("vip connect");
    client.health_check().await.expect("primary health");
    let isolated = client
        .prepare_kv_events_channel()
        .await
        .expect("prepare vip")
        .is_isolated();
    assert!(
        !isolated,
        "VIP routing sibling to a distinct replica must fall back to the shared primary channel"
    );
    let mut kv = client.subscribe_kv_events(0).await.expect("vip kv");
    assert_eq!(kv.message().await.unwrap().unwrap().sequence_number, 1);

    let calls_a = state_a.calls();
    let calls_b = state_b.calls();
    assert!(
        !calls_b.iter().any(|c| c.call == "vllm SubscribeKvEvents"),
        "replica B must never receive SubscribeKvEvents when primary is on replica A: {calls_b:?}"
    );
    let primary = calls_a
        .iter()
        .find(|c| c.call == "vllm HealthCheck")
        .expect("replica A health");
    let kv_a = calls_a
        .iter()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("replica A kv");
    assert_eq!(
        primary.conn_id, kv_a.conn_id,
        "VIP fallback must run SubscribeKvEvents on primary's connection to replica A"
    );
    let _ = stop_tx.send(());

    // A server that provides no smg-instance-id must also fall back to the shared primary channel.
    let unid = RunningServer::start_with_instance(None).await;
    let client_unid = VllmEngineClient::connect_with(&unid.url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("unid connect");
    client_unid.health_check().await.expect("unid health");
    assert!(
        !client_unid
            .prepare_kv_events_channel()
            .await
            .expect("prepare unid")
            .is_isolated(),
        "server without smg-instance-id must not claim sibling isolation"
    );
    let mut kv_u = client_unid.subscribe_kv_events(0).await.expect("unid kv");
    assert_eq!(kv_u.message().await.unwrap().unwrap().sequence_number, 1);
    let ucalls = unid.state.calls();
    let up = ucalls
        .iter()
        .find(|c| c.call == "vllm HealthCheck")
        .expect("unid health");
    let uk = ucalls
        .iter()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("unid kv");
    assert_eq!(
        up.conn_id, uk.conn_id,
        "unidentified server must retain the shared primary channel"
    );
}

#[tokio::test]
async fn hookless_channel_claims_no_liveness_isolation() {
    let server = RunningServer::start().await;
    let client = VllmEngineClient::connect(&server.url)
        .await
        .expect("hookless connect");
    client.health_check().await.expect("hookless health");
    let prep = client
        .prepare_kv_events_channel()
        .await
        .expect("prepare hookless");
    assert!(
        !prep.is_isolated(),
        "hook-less channel must not claim liveness isolation (isolated == false)"
    );
    let mut kv = client
        .subscribe_kv_events_with_load_records_prepared(0, 0, prep)
        .await
        .expect("hookless kv");
    assert_eq!(kv.message().await.unwrap().unwrap().sequence_number, 1);
    let calls = server.state.calls();
    let primary = calls
        .iter()
        .find(|c| c.call == "vllm HealthCheck")
        .expect("primary");
    let sib = calls
        .iter()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("sibling");
    assert_ne!(
        primary.conn_id, sib.conn_id,
        "hook-less channel still keeps sibling HOL isolation when identity matches"
    );
}

#[cfg(feature = "engine-port")]
#[tokio::test]
async fn primary_instance_change_resyncs_kv_collector_from_zero() {
    use std::sync::atomic::AtomicU64;

    use smg_grpc_client::engine_port::GrpcConnector;
    use smg_worker::{
        connection::engine::NoConnector,
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
            KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
        },
        registry::{RoutingSnapshot, WorkerRegistry},
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };

    struct CursorSink {
        applied: AtomicU64,
        resyncs: AtomicUsize,
    }

    impl KvEventSink for CursorSink {
        type Batch = common::KvEventBatch;
        type Id = usize;

        fn admit(&self, _: usize, _: u16, facts: BatchFacts, _: &Self::Batch) -> BatchOutcome {
            self.applied.store(facts.sequence, Ordering::Release);
            BatchOutcome::Applied
        }
        fn reconnected(&self, _: usize) {}
        fn resync(&self, _: usize, _: Option<u16>, _: ResyncReason) {
            self.applied.store(0, Ordering::Release);
            self.resyncs.fetch_add(1, Ordering::AcqRel);
        }
        fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
            let applied = self.applied.load(Ordering::Acquire);
            (applied > 0).then_some(KvCursor {
                applied,
                publisher_incarnation: 0,
                replay_pending: false,
                degraded: false,
            })
        }
        fn removed(&self, _: usize) {}
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct Host(Arc<CursorSink>);

    impl KvEventHost for Host {
        type Sink = CursorSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<Self::Sink>> {
            Some((Arc::clone(&self.0), 1))
        }
    }

    let server = RunningServer::start_with_instance(Some("inst-a".to_owned())).await;
    server.state.hold_kv_stream.store(true, Ordering::Release);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(&server.url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .engine_connector(Arc::new(GrpcConnector))
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry.register(Arc::clone(&worker)).expect("register");
    let sink = Arc::new(CursorSink {
        applied: AtomicU64::new(0),
        resyncs: AtomicUsize::new(0),
    });
    let collector = KvEventCollector::new(Arc::new(Host(Arc::clone(&sink))));
    collector.set_worker_registry(&registry);
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.applied.load(Ordering::Acquire) < 1 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("initial batch from inst-a");

    // Advance cursor on inst-a to seq 5.
    let tx_a = server
        .state
        .kv_senders
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .last()
        .cloned()
        .expect("tx a");
    for seq in 2..=5 {
        tx_a.send(Ok(common::KvEventBatch {
            sequence_number: seq,
            ..Default::default()
        }))
        .await
        .expect("send inst-a");
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.applied.load(Ordering::Acquire) < 5 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cursor reached 5 on inst-a");

    // Backend swaps to inst-b and cuts existing sockets.
    *server
        .state
        .instance_id
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some("inst-b".to_owned());
    server.state.cut_all();

    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.resyncs.load(Ordering::Acquire) < 1 {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("instance change must trigger collector resync before consuming new publisher");

    // Wait for inst-b's subscription to be recorded and verify start_sequence_number == 0.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let subs: Vec<u64> = server
                .state
                .calls()
                .into_iter()
                .filter(|c| c.call == "vllm SubscribeKvEvents")
                .filter_map(|c| c.start_seq)
                .collect();
            if subs.len() >= 2 {
                assert_eq!(
                    subs[1], 0,
                    "resubscription after backend instance change must start from cursor 0 (got {subs:?})"
                );
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("inst-b subscription from cursor 0");

    collector.stop().await;
}

#[tokio::test]
async fn vip_primary_redial_aborts_sibling_stream_and_reverifies_identity() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind vip");
    let vip_addr = listener.local_addr().expect("vip addr");

    let state_a = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-a".to_owned())),
        hold_kv_stream: AtomicBool::new(true),
        ..Default::default()
    });
    let state_b = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-b".to_owned())),
        hold_kv_stream: AtomicBool::new(true),
        ..Default::default()
    });
    let (tx_a, rx_a) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (tx_b, rx_b) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();

    let accept_a = Arc::clone(&state_a);
    let accept_b = Arc::clone(&state_b);
    #[expect(clippy::disallowed_methods, reason = "test VIP accept loop")]
    tokio::spawn(async move {
        let mut idx = 0usize;
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    idx += 1;
                    let (io, cut_tx) = CuttableIo::new(stream, idx);
                    // Connections 1-2 -> pod A, connection 3 -> pod B, connection 4+ -> pod A.
                    if idx == 3 {
                        accept_b.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_b.send(Ok(io)).await.is_err() {
                            break;
                        }
                    } else {
                        accept_a.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_a.send(Ok(io)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });

    for (st, rx) in [(Arc::clone(&state_a), rx_a), (Arc::clone(&state_b), rx_b)] {
        let health = MockHealth {
            state: Arc::clone(&st),
        };
        let engine = TrackingEngine { state: st };
        #[expect(clippy::disallowed_methods, reason = "test replica server")]
        tokio::spawn(
            Server::builder()
                .add_service(health)
                .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
                    engine,
                ))
                .serve_with_incoming(ReceiverStream::new(rx)),
        );
    }

    let vip_url = format!("grpc://{vip_addr}");
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let client = VllmEngineClient::connect_with(&vip_url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("vip connect");
    client.health_check().await.expect("primary on pod A");
    assert!(
        client
            .prepare_kv_events_channel()
            .await
            .expect("prepare on pod A")
            .is_isolated(),
        "connections 1 and 2 both hit pod A so isolation must succeed"
    );
    let mut kv = client.subscribe_kv_events(0).await.expect("kv on pod A");
    assert_eq!(kv.message().await.unwrap().unwrap().sequence_number, 1);

    // Cut ONLY the primary connection (conn 1), then make one primary call so it redials conn 3 -> pod B.
    state_a.cut_connection(1);
    if client.health_check().await.is_err() {
        client
            .health_check()
            .await
            .expect("primary redials to pod B");
    }
    assert!(
        state_b
            .calls()
            .iter()
            .any(|c| c.call == "vllm HealthCheck" && c.conn_id == 3),
        "primary must have redialed connection 3 onto pod B"
    );

    // Sibling stream on pod A MUST end immediately after primary redial instead of streaming pod A.
    let ended = tokio::time::timeout(Duration::from_secs(2), kv.message())
        .await
        .expect("primary redial over same VIP must abort sibling stream on pod A");
    assert!(
        matches!(ended, Ok(None) | Err(_)),
        "aborted sibling stream must end, got {ended:?}"
    );

    // Next subscription round re-verifies identity: primary is pod B (conn 3), sibling hits pod A (conn 4) -> one-shot OutOfRange on peer change, then shared fallback on pod B.
    let prep_err = client
        .prepare_kv_events_channel()
        .await
        .expect_err("prepare reports one-shot OutOfRange on pod A -> pod B instance change");
    assert_eq!(prep_err.code(), Code::OutOfRange);
    assert!(
        !client
            .prepare_kv_events_channel()
            .await
            .expect("re-verify after VIP redial")
            .is_isolated(),
        "next round must re-verify smg-instance-id and fall back to shared primary on pod B"
    );
    let err = client
        .subscribe_kv_events(0)
        .await
        .expect_err("pod A -> pod B instance change must emit one-shot OutOfRange");
    assert_eq!(err.code(), Code::OutOfRange);
    let mut kv_b = client
        .subscribe_kv_events(0)
        .await
        .expect("retry after OutOfRange subscribes on pod B");
    assert_eq!(kv_b.message().await.unwrap().unwrap().sequence_number, 1);
    assert!(
        state_b
            .calls()
            .iter()
            .any(|c| c.call == "vllm SubscribeKvEvents" && c.conn_id == 3),
        "fallback subscription must run on primary connection 3 to pod B"
    );
    let _ = stop_tx.send(());
}

#[tokio::test]
async fn peer_change_at_cursor_zero_resyncs_and_loads_only_does_not_consume_flag() {
    let server = RunningServer::start_with_instance(Some("inst-a".to_owned())).await;
    server.state.hold_kv_stream.store(true, Ordering::Release);
    server.state.zero_first_seq.store(true, Ordering::Release);

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let client = VllmEngineClient::connect_with(&server.url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("connect");
    client.health_check().await.expect("primary");
    assert!(client
        .prepare_kv_events_channel()
        .await
        .expect("prepare")
        .is_isolated());
    let mut kv = client.subscribe_kv_events(0).await.expect("first sub");
    assert_eq!(kv.message().await.unwrap().unwrap().sequence_number, 0);

    // Swap publisher identity at cursor 0 and cut all sockets.
    *server
        .state
        .instance_id
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some("inst-b".to_owned());
    server.state.cut_all();
    let _ = tokio::time::timeout(Duration::from_secs(2), kv.message()).await;

    let prep_err = client
        .prepare_kv_events_channel()
        .await
        .expect_err("prepare reports one-shot OutOfRange on inst-a -> inst-b");
    assert_eq!(prep_err.code(), Code::OutOfRange);
    assert!(
        client
            .prepare_kv_events_channel()
            .await
            .expect("re-prepare on inst-b")
            .is_isolated(),
        "re-prepare on inst-b isolates"
    );

    // A loads-only subscription must NOT consume the KV-event peer-change flag.
    let mut loads = client
        .subscribe_load_records()
        .await
        .expect("loads-only subscribe succeeds without consuming event peer-change flag");
    assert!(loads.message().await.unwrap().is_some());

    // Event subscription at cursor 0 MUST still receive one-shot OutOfRange.
    let err = client.subscribe_kv_events(0).await.expect_err(
        "publisher change at cursor 0 must still return OutOfRange even after loads-only",
    );
    assert_eq!(err.code(), Code::OutOfRange);

    // One-shot: the immediate retry at cursor 0 succeeds against inst-b.
    let mut kv_b = client
        .subscribe_kv_events(0)
        .await
        .expect("retry at cursor 0 succeeds after one-shot OutOfRange");
    assert_eq!(kv_b.message().await.unwrap().unwrap().sequence_number, 0);
    assert!(
        server
            .state
            .calls()
            .iter()
            .filter(|c| c.call == "vllm SubscribeKvEvents")
            .all(|c| c.start_seq == Some(0)),
        "all cursor-0 subscriptions must send start_seq == 0"
    );
}

#[cfg(feature = "engine-port")]
#[tokio::test]
async fn collector_resyncs_on_publisher_change_at_cursor_zero() {
    use smg_grpc_client::engine_port::GrpcConnector;
    use smg_worker::{
        connection::engine::NoConnector,
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
            KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
        },
        registry::{RoutingSnapshot, WorkerRegistry},
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };

    struct ZeroCursorSink {
        admits: AtomicUsize,
        resyncs: AtomicUsize,
    }

    impl KvEventSink for ZeroCursorSink {
        type Batch = common::KvEventBatch;
        type Id = usize;

        fn admit(&self, _: usize, _: u16, _: BatchFacts, _: &Self::Batch) -> BatchOutcome {
            self.admits.fetch_add(1, Ordering::AcqRel);
            BatchOutcome::Applied
        }
        fn reconnected(&self, _: usize) {}
        fn resync(&self, _: usize, _: Option<u16>, _: ResyncReason) {
            self.resyncs.fetch_add(1, Ordering::AcqRel);
        }
        fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
            (self.admits.load(Ordering::Acquire) > 0).then_some(KvCursor {
                applied: 0,
                publisher_incarnation: 0,
                replay_pending: false,
                degraded: false,
            })
        }
        fn removed(&self, _: usize) {}
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct Host(Arc<ZeroCursorSink>);

    impl KvEventHost for Host {
        type Sink = ZeroCursorSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<Self::Sink>> {
            Some((Arc::clone(&self.0), 1))
        }
    }

    let server = RunningServer::start_with_instance(Some("inst-zero-a".to_owned())).await;
    server.state.hold_kv_stream.store(true, Ordering::Release);
    server.state.zero_first_seq.store(true, Ordering::Release);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(&server.url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .engine_connector(Arc::new(GrpcConnector))
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry.register(Arc::clone(&worker)).expect("register");
    let sink = Arc::new(ZeroCursorSink {
        admits: AtomicUsize::new(0),
        resyncs: AtomicUsize::new(0),
    });
    let collector = KvEventCollector::new(Arc::new(Host(Arc::clone(&sink))));
    collector.set_worker_registry(&registry);
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.admits.load(Ordering::Acquire) < 1 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("batch 0 applied on inst-zero-a");

    // Swap publisher while cursor is still 0 (Live(0)).
    *server
        .state
        .instance_id
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some("inst-zero-b".to_owned());
    server.state.cut_all();

    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.resyncs.load(Ordering::Acquire) < 1 {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("publisher change at cursor 0 must still trigger collector resync");
    collector.stop().await;
}

#[tokio::test]
async fn prepare_and_subscribe_never_disagree_on_liveness_isolation_across_mid_probe_redial() {
    // Part A: primary redials mid-probe during prepare_kv_events_channel().
    // prepare returns Ok(false) -> the subsequent subscribe_kv_events MUST run on primary, not sibling.
    let server = RunningServer::start().await;
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let client = VllmEngineClient::connect_with(&server.url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("connect");
    client.health_check().await.expect("initial primary conn 1");

    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    *server
        .state
        .second_health_gate
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some((entered_tx, release_rx));

    let prep_client = client.clone();
    #[expect(clippy::disallowed_methods, reason = "test concurrent prepare")]
    let prep = tokio::spawn(async move { prep_client.prepare_kv_events_channel().await });

    tokio::time::timeout(Duration::from_secs(2), entered_rx)
        .await
        .expect("sibling probe entered")
        .expect("entered signal");

    // Cut primary conn 1 and redial primary onto a fresh connection while sibling probe is paused.
    server.state.cut_connection(1);
    if client.health_check().await.is_err() {
        client
            .health_check()
            .await
            .expect("primary redials onto new conn");
    }
    let redial_conn = server
        .state
        .calls()
        .into_iter()
        .filter(|c| c.call == "vllm HealthCheck")
        .map(|c| c.conn_id)
        .next_back()
        .expect("redialled health check");
    assert!(
        redial_conn > 2,
        "primary must have redialed past sibling conn 2, got {redial_conn}"
    );

    let _ = release_tx.send(());
    match prep.await.expect("prepare task joined") {
        // Primary redial aborted the paused sibling probe: prepare errors cleanly so no
        // subscribe runs with a mismatched isolation verdict.
        Err(_) => {}
        Ok(prep) => {
            assert!(
                !prep.is_isolated(),
                "prepare seeing primary redial mid-probe must never report isolated == true"
            );
            let mut kv = client
                .subscribe_kv_events_with_load_records_prepared(0, 0, prep)
                .await
                .expect("subscribe ok");
            assert_eq!(kv.message().await.unwrap().unwrap().sequence_number, 1);
            let sub_conn = server
                .state
                .calls()
                .into_iter()
                .find(|c| c.call == "vllm SubscribeKvEvents")
                .expect("subscribe recorded")
                .conn_id;
            assert_eq!(
                sub_conn, redial_conn,
                "when prepare reported isolated == false, subscribe must stay on primary conn {redial_conn}, not flip to sibling conn {sub_conn}"
            );
        }
    }

    // Part A2: prepare returns Ok(false) (VIP conn 1 -> A, conn 2 -> B), then primary redials
    // before subscribe (conn 3 -> A, conn 4+ -> A where sibling would verify). subscribe MUST stay
    // on primary conn 3 rather than silently flipping to sibling while isolated == false.
    let listener0 = TcpListener::bind("127.0.0.1:0").await.expect("bind vip0");
    let vip0_addr = listener0.local_addr().expect("vip0 addr");
    let a0 = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-a".to_owned())),
        ..Default::default()
    });
    let b0 = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-b".to_owned())),
        ..Default::default()
    });
    let (tx_a0, rx_a0) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (tx_b0, rx_b0) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (stop0_tx, mut stop0_rx) = oneshot::channel::<()>();
    let acc_a0 = Arc::clone(&a0);
    let acc_b0 = Arc::clone(&b0);
    #[expect(clippy::disallowed_methods, reason = "test VIP accept loop")]
    tokio::spawn(async move {
        let mut idx = 0usize;
        loop {
            tokio::select! {
                _ = &mut stop0_rx => break,
                accepted = listener0.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    idx += 1;
                    let (io, cut_tx) = CuttableIo::new(stream, idx);
                    if idx == 2 {
                        acc_b0.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_b0.send(Ok(io)).await.is_err() {
                            break;
                        }
                    } else {
                        acc_a0.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_a0.send(Ok(io)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });
    for (st, rx) in [(Arc::clone(&a0), rx_a0), (Arc::clone(&b0), rx_b0)] {
        let health = MockHealth {
            state: Arc::clone(&st),
        };
        let engine = TrackingEngine { state: st };
        #[expect(clippy::disallowed_methods, reason = "test replica server")]
        tokio::spawn(
            Server::builder()
                .add_service(health)
                .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
                    engine,
                ))
                .serve_with_incoming(ReceiverStream::new(rx)),
        );
    }
    let vip0 = VllmEngineClient::connect_with(
        &format!("grpc://{vip0_addr}"),
        Arc::new(NoopTraceInjector),
        &dial,
    )
    .await
    .expect("vip0 connect");
    vip0.health_check().await.expect("conn 1 -> pod A");
    let prep0 = vip0
        .prepare_kv_events_channel()
        .await
        .expect("prepare returns false on conn 2 -> pod B");
    assert!(!prep0.is_isolated());
    a0.cut_connection(1);
    if vip0.health_check().await.is_err() {
        vip0.health_check()
            .await
            .expect("primary redials conn 3 -> pod A");
    }
    let mut kv0 = vip0
        .subscribe_kv_events_with_load_records_prepared(0, 0, prep0)
        .await
        .expect("subscribe on primary");
    assert_eq!(kv0.message().await.unwrap().unwrap().sequence_number, 1);
    let sub0_conn = a0
        .calls()
        .into_iter()
        .find(|c| c.call == "vllm SubscribeKvEvents")
        .expect("vip0 subscribe recorded")
        .conn_id;
    assert_eq!(
        sub0_conn, 3,
        "after prepare returned false and primary redialed conn 3, subscribe must stay on primary conn 3, not flip to sibling conn {sub0_conn}"
    );
    let _ = stop0_tx.send(());

    // Part B: prepare returns Ok(true), then primary redials behind VIP where sibling cannot verify.
    // subscribe must fail with Unavailable instead of silently running on primary while isolated == true.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind vip");
    let vip_addr = listener.local_addr().expect("vip addr");
    let state_a = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-a".to_owned())),
        ..Default::default()
    });
    let state_b = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-b".to_owned())),
        ..Default::default()
    });
    let (tx_a, rx_a) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (tx_b, rx_b) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    let accept_a = Arc::clone(&state_a);
    let accept_b = Arc::clone(&state_b);
    #[expect(clippy::disallowed_methods, reason = "test VIP accept loop")]
    tokio::spawn(async move {
        let mut idx = 0usize;
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    idx += 1;
                    let (io, cut_tx) = CuttableIo::new(stream, idx);
                    // Conns 1, 2, 3 -> pod A (same instance); conn 4 -> pod B (sibling mismatch).
                    if idx == 4 {
                        accept_b.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_b.send(Ok(io)).await.is_err() {
                            break;
                        }
                    } else {
                        accept_a.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_a.send(Ok(io)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });
    for (st, rx) in [(Arc::clone(&state_a), rx_a), (Arc::clone(&state_b), rx_b)] {
        let health = MockHealth {
            state: Arc::clone(&st),
        };
        let engine = TrackingEngine { state: st };
        #[expect(clippy::disallowed_methods, reason = "test replica server")]
        tokio::spawn(
            Server::builder()
                .add_service(health)
                .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
                    engine,
                ))
                .serve_with_incoming(ReceiverStream::new(rx)),
        );
    }
    let vip_url = format!("grpc://{vip_addr}");
    let vip_client = VllmEngineClient::connect_with(&vip_url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("vip connect");
    vip_client.health_check().await.expect("conn 1 -> pod A");
    let prep_b = vip_client
        .prepare_kv_events_channel()
        .await
        .expect("prepare isolated on conn 2 -> pod A");
    assert!(prep_b.is_isolated());
    state_a.cut_connection(1);
    if vip_client.health_check().await.is_err() {
        vip_client.health_check().await.expect("conn 3 -> pod A");
    }
    let err = vip_client
        .subscribe_kv_events_with_load_records_prepared(0, 0, prep_b)
        .await
        .expect_err(
            "lost sibling after prepare(true) must fail instead of silently subscribing on primary",
        );
    assert_eq!(err.code(), Code::Unavailable);
    let prep_b2 = vip_client
        .prepare_kv_events_channel()
        .await
        .expect("re-prepare sees Shared");
    assert!(!prep_b2.is_isolated());
    let mut kv2 = vip_client
        .subscribe_kv_events_with_load_records_prepared(0, 0, prep_b2)
        .await
        .expect("after re-prepare(false), subscribe on primary succeeds");
    assert_eq!(kv2.message().await.unwrap().unwrap().sequence_number, 1);
    let _ = stop_tx.send(());
}

#[tokio::test]
async fn unidentified_publisher_transition_to_known_instance_resyncs_cursor() {
    let server = RunningServer::start_with_instance(Some("inst-a".to_owned())).await;
    server.state.hold_kv_stream.store(true, Ordering::Release);

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let client = VllmEngineClient::connect_with(&server.url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("connect");
    client.health_check().await.expect("primary");
    let _ = client.prepare_kv_events_channel().await.expect("prepare A");
    let mut kv_a = client.subscribe_kv_events(0).await.expect("sub A");
    assert_eq!(kv_a.message().await.unwrap().unwrap().sequence_number, 1);

    // Move behind the same VIP to an unidentified publisher (no smg-instance-id).
    *server
        .state
        .instance_id
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = None;
    server.state.cut_all();
    let _ = tokio::time::timeout(Duration::from_secs(2), kv_a.message()).await;
    let prep_missing = client
        .prepare_kv_events_channel()
        .await
        .expect_err("Known(A) -> Missing prepare reports one-shot OutOfRange");
    assert_eq!(prep_missing.code(), Code::OutOfRange);
    let _ = client
        .prepare_kv_events_channel()
        .await
        .expect("prepare missing");
    let err_missing = client
        .subscribe_kv_events(1)
        .await
        .expect_err("Known(A) -> Missing must emit one-shot OutOfRange");
    assert_eq!(err_missing.code(), Code::OutOfRange);

    let mut kv_unid = client
        .subscribe_kv_events(0)
        .await
        .expect("subscribe on unidentified publisher");
    assert_eq!(kv_unid.message().await.unwrap().unwrap().sequence_number, 1);

    // Reconnecting to the same unidentified publisher (Missing -> Missing) must not spuriously resync.
    server.state.cut_all();
    let _ = tokio::time::timeout(Duration::from_secs(2), kv_unid.message()).await;
    let _ = client
        .prepare_kv_events_channel()
        .await
        .expect("re-prepare missing");
    let mut kv_unid2 = client
        .subscribe_kv_events(1)
        .await
        .expect("Missing -> Missing reconnect keeps cursor");
    assert_eq!(
        kv_unid2.message().await.unwrap().unwrap().sequence_number,
        2
    );

    // Move from the unidentified publisher to Known(B) behind the same VIP: MUST emit OutOfRange.
    *server
        .state
        .instance_id
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some("inst-b".to_owned());
    server.state.cut_all();
    let _ = tokio::time::timeout(Duration::from_secs(2), kv_unid2.message()).await;
    let prep_b = client
        .prepare_kv_events_channel()
        .await
        .expect_err("Missing -> Known(B) prepare reports one-shot OutOfRange");
    assert_eq!(prep_b.code(), Code::OutOfRange);
    let _ = client.prepare_kv_events_channel().await.expect("prepare B");
    let err_b = client.subscribe_kv_events(2).await.expect_err(
        "Missing -> Known(B) must emit OutOfRange so unidentified cursor is not reused",
    );
    assert_eq!(err_b.code(), Code::OutOfRange);

    let mut kv_b = client
        .subscribe_kv_events(0)
        .await
        .expect("retry at cursor 0 succeeds on inst-b");
    assert_eq!(kv_b.message().await.unwrap().unwrap().sequence_number, 1);
}

#[cfg(feature = "engine-port")]
#[tokio::test]
async fn previous_publisher_stall_clears_when_vip_replaces_with_poll_only_publisher() {
    use smg_grpc_client::engine_port::GrpcConnector;
    use smg_worker::{
        connection::engine::NoConnector,
        health::liveness,
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
            KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
        },
        load::monitor::{LoadConsumer, WorkerMonitor},
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::StallReason,
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };

    struct TestConsumer;
    impl LoadConsumer for TestConsumer {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
    }

    struct DummySink;
    impl KvEventSink for DummySink {
        type Batch = common::KvEventBatch;
        type Id = usize;
        fn admit(&self, _: usize, _: u16, _: BatchFacts, _: &Self::Batch) -> BatchOutcome {
            BatchOutcome::Applied
        }
        fn reconnected(&self, _: usize) {}
        fn resync(&self, _: usize, _: Option<u16>, _: ResyncReason) {}
        fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
            None
        }
        fn removed(&self, _: usize) {}
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct Host;
    impl KvEventHost for Host {
        type Sink = DummySink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<Self::Sink>> {
            Some((Arc::new(DummySink), 1))
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind vip");
    let vip_addr = listener.local_addr().expect("vip addr");
    let state_a = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-a".to_owned())),
        hold_kv_stream: AtomicBool::new(true),
        ..Default::default()
    });
    // Replacement pod B answers primary GetLoads polls, has a distinct instance ID, and pushes
    // zero load records on its SubscribeKvEvents(loads_only=true) stream.
    let state_b = Arc::new(ServerState {
        instance_id: Mutex::new(Some("pod-b".to_owned())),
        hold_kv_stream: AtomicBool::new(true),
        silent_kv_stream: AtomicBool::new(true),
        ..Default::default()
    });
    let (tx_a, rx_a) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (tx_b, rx_b) = mpsc::channel::<io::Result<CuttableIo<TcpStream>>>(16);
    let (allow_b_tx, allow_b_rx) = oneshot::channel::<()>();
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    let accept_a = Arc::clone(&state_a);
    let accept_b = Arc::clone(&state_b);
    #[expect(clippy::disallowed_methods, reason = "test VIP accept loop")]
    tokio::spawn(async move {
        let mut idx = 0usize;
        let mut allow_b = Some(allow_b_rx);
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    idx += 1;
                    let (io, cut_tx) = CuttableIo::new(stream, idx);
                    if idx <= 2 {
                        accept_a.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_a.send(Ok(io)).await.is_err() {
                            break;
                        }
                    } else {
                        if let Some(rx) = allow_b.take() {
                            let _ = rx.await;
                        }
                        accept_b.cutters.lock().unwrap_or_else(PoisonError::into_inner).insert(idx, cut_tx);
                        if tx_b.send(Ok(io)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });
    for (st, rx) in [(Arc::clone(&state_a), rx_a), (Arc::clone(&state_b), rx_b)] {
        let health = MockHealth {
            state: Arc::clone(&st),
        };
        let engine = TrackingEngine { state: st };
        #[expect(clippy::disallowed_methods, reason = "test replica server")]
        tokio::spawn(
            Server::builder()
                .add_service(health)
                .add_service(vllm_proto::vllm_engine_server::VllmEngineServer::new(
                    engine,
                ))
                .serve_with_incoming(ReceiverStream::new(rx)),
        );
    }

    let vip_url = format!("grpc://{vip_addr}");
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(&vip_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .engine_connector(Arc::new(GrpcConnector))
            .build(),
    );
    let runtime = worker.runtime_state().expect("runtime");
    let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
    registry.register(Arc::clone(&worker)).expect("register");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(TestConsumer),
        1,
        false,
        false,
    ));

    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    let _ = conn.health_answer().await.expect("primary conn 1 on pod A");
    liveness::on_contact(&worker);

    let collector = KvEventCollector::new(Arc::new(Host));
    collector.set_worker_registry(&registry);
    collector.set_load_sink(&monitor);
    collector
        .on_worker_added(&worker, SubscriptionKind::Loads)
        .await;

    // Wait for pod A's isolated sibling stream (conn 2) and send a stalled engine load record.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let tx = state_a
                .kv_senders
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .last()
                .cloned();
            if let Some(tx) = tx {
                let _ = tx
                    .send(Ok(common::KvEventBatch {
                        sequence_number: 10,
                        load: Some(common::EngineLoad {
                            running_requests: 1,
                            waiting_requests: 0,
                            load_only: true,
                            engine_silence_ms: Some(120_000),
                            engine_reports_steps: Some(true),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }))
                    .await;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        while worker.stall_reason() != Some(StallReason::Wedged) {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("pod A sibling reports engine stall -> Wedged");
    assert!(runtime.engine_stalled());

    // Keep primary quiet past the 2 s stall bound while pod A's sibling keeps pushing the stall
    // verdict, so cutting primary conn 1 immediately transitions Wedged -> Unreachable BEFORE any
    // redial aborts pod A's sibling, preserving pod A's engine_stalled verdict into Unreachable.
    for seq in 11u64..=13 {
        let tx = state_a
            .kv_senders
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last()
            .cloned();
        if let Some(tx) = tx {
            let _ = tx
                .send(Ok(common::KvEventBatch {
                    sequence_number: seq,
                    load: Some(common::EngineLoad {
                        running_requests: 1,
                        waiting_requests: 0,
                        load_only: true,
                        engine_silence_ms: Some(120_000),
                        engine_reports_steps: Some(true),
                        ..Default::default()
                    }),
                    ..Default::default()
                }))
                .await;
        }
        tokio::time::sleep(Duration::from_millis(750)).await;
    }
    state_a.cut_connection(1);
    tokio::time::timeout(Duration::from_secs(4), async {
        while worker.stall_reason() != Some(StallReason::Unreachable) {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("primary cut past stall bound transitions Wedged -> Unreachable while preserving engine_stalled");
    assert!(runtime.engine_stalled());

    // Allow VIP redial onto healthy replacement pod B, which answers primary GetLoads polls
    // and pushes zero load records. Primary redial aborts pod A's sibling, and once the
    // collector detects the publisher change onto pod B, pod A's stall MUST be retired.
    let _ = allow_b_tx.send(());
    monitor.start_event_loop();
    tokio::time::timeout(Duration::from_secs(8), async {
        while worker.stall_reason().is_some() || runtime.engine_stalled() {
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
    })
    .await
    .expect("replacement pod B answering polls must not be indefinitely vetoed by pod A's stall");

    collector.stop().await;
    monitor.stop().await;
    let _ = stop_tx.send(());
}

#[cfg(feature = "engine-port")]
#[tokio::test]
async fn draining_primary_recovery_probe_discarded_after_in_place_h2_redial() {
    use smg_grpc_client::engine_port::GrpcConnector;
    use smg_worker::{
        connection::engine::NoConnector,
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
            KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
        },
        runtime::StallReason,
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };
    use tonic::codegen::http::HeaderMap;

    struct CountingSink {
        admitted: AtomicUsize,
    }
    impl KvEventSink for CountingSink {
        type Batch = common::KvEventBatch;
        type Id = usize;
        fn admit(&self, _: usize, _: u16, _: BatchFacts, _: &Self::Batch) -> BatchOutcome {
            self.admitted.fetch_add(1, Ordering::AcqRel);
            BatchOutcome::Applied
        }
        fn reconnected(&self, _: usize) {}
        fn resync(&self, _: usize, _: Option<u16>, _: ResyncReason) {}
        fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
            None
        }
        fn removed(&self, _: usize) {}
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }
    struct Host(Arc<CountingSink>);
    impl KvEventHost for Host {
        type Sink = CountingSink;
        type Ticket = ();
        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}
        fn open(&self, (): (), _: &Arc<dyn Worker>, _: &str) -> Option<KvEventFeed<Self::Sink>> {
            Some((Arc::clone(&self.0), 1))
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (probe_entered_tx, probe_entered_rx) = oneshot::channel::<()>();
    let (release_draining_tx, release_draining_rx) = oneshot::channel::<()>();
    let (draining_sent_tx, draining_sent_rx) = oneshot::channel::<()>();
    let probe_entered = Arc::new(Mutex::new(Some(probe_entered_tx)));
    let release_draining = Arc::new(Mutex::new(Some(release_draining_rx)));
    let draining_sent = Arc::new(Mutex::new(Some(draining_sent_tx)));

    let encode_grpc = |bytes: &[u8]| {
        let mut out = Vec::with_capacity(5 + bytes.len());
        out.push(0);
        out.extend_from_slice(&(u32::try_from(bytes.len()).expect("len")).to_be_bytes());
        out.extend_from_slice(bytes);
        tonic::codegen::Bytes::from(out)
    };
    let ok_health_body = {
        use prost::Message as _;
        let mut buf = Vec::new();
        vllm_proto::HealthCheckResponse {
            healthy: true,
            message: "ok".to_owned(),
        }
        .encode(&mut buf)
        .expect("encode health");
        encode_grpc(&buf)
    };
    let ok_batch_body = {
        use prost::Message as _;
        let mut buf = Vec::new();
        common::KvEventBatch {
            sequence_number: 1,
            load: Some(common::EngineLoad {
                running_requests: 1,
                waiting_requests: 0,
                ..Default::default()
            }),
            ..Default::default()
        }
        .encode(&mut buf)
        .expect("encode batch");
        encode_grpc(&buf)
    };

    #[expect(clippy::disallowed_methods, reason = "test h2 draining server")]
    let server_task = tokio::spawn(async move {
        let mut conn_idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            conn_idx += 1;
            let probe_entered = Arc::clone(&probe_entered);
            let release_draining = Arc::clone(&release_draining);
            let draining_sent = Arc::clone(&draining_sent);
            let ok_health_body = ok_health_body.clone();
            let ok_batch_body = ok_batch_body.clone();
            #[expect(clippy::disallowed_methods, reason = "test h2 conn")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let path = req.uri().path().to_owned();
                    if path == "/grpc.health.v1.Health/Check" {
                        let reply = HttpResponse::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header(INSTANCE_ID_METADATA_KEY, "pod-a")
                            .header("grpc-status", "0")
                            .body(())
                            .expect("health reply");
                        let _ = respond.send_response(reply, true);
                    } else if path.ends_with("/HealthCheck") {
                        let reply = HttpResponse::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("healthcheck reply");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(ok_health_body.clone(), false);
                            let mut trailers = HeaderMap::new();
                            trailers.insert("grpc-status", "0".parse().expect("status"));
                            let _ = send.send_trailers(trailers);
                        }
                    } else if path.ends_with("/SubscribeKvEvents") {
                        let reply = HttpResponse::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("sub reply");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(ok_batch_body.clone(), false);
                            #[expect(clippy::disallowed_methods, reason = "hold open kv stream")]
                            tokio::spawn(async move {
                                let _keep = send;
                                std::future::pending::<()>().await;
                            });
                        }
                    } else if path.ends_with("/GetLoads") && conn_idx == 1 {
                        // Send GOAWAY on primary conn 1 so the same EngineConnection Arc redials
                        // onto conn 3 while this GetLoads stays open and later fails Unavailable.
                        h2.graceful_shutdown();
                        if let Some(tx) = probe_entered
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take()
                        {
                            let _ = tx.send(());
                        }
                        let release = release_draining
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take();
                        let sent = Arc::clone(&draining_sent);
                        #[expect(clippy::disallowed_methods, reason = "hold draining get_loads")]
                        tokio::spawn(async move {
                            if let Some(rx) = release {
                                let _ = rx.await;
                            }
                            let reply = HttpResponse::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .header("grpc-status", "14")
                                .header("grpc-message", "draining h2 connection")
                                .body(())
                                .expect("unavailable reply");
                            respond
                                .send_response(reply, true)
                                .expect("draining conn 1 Unavailable reply sent");
                            if let Some(tx) =
                                sent.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                let _ = tx.send(());
                            }
                        });
                    } else {
                        let reply = HttpResponse::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header("grpc-status", "12")
                            .body(())
                            .expect("unimpl");
                        let _ = respond.send_response(reply, true);
                    }
                }
            });
        }
    });

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .engine_connector(Arc::new(GrpcConnector))
            .build(),
    );
    let runtime = worker.runtime_state().expect("runtime");
    let conn = worker
        .engine_connection()
        .await
        .expect("connect")
        .expect("grpc conn");
    // Open primary conn 1 first via HealthCheck.
    assert!(conn.health_answer().await.expect("conn 1 health").healthy);
    // Mark worker Unreachable without TRANSPORT_FAILED_BIT so kv_contact runs GetLoads on conn 1
    // and we can observe whether draining conn 1's Unavailable re-arms transport_failure_pending.
    worker.set_stall(Some(StallReason::Unreachable));
    assert!(!runtime.transport_failure_pending());

    let sink = Arc::new(CountingSink {
        admitted: AtomicUsize::new(0),
    });
    let collector = KvEventCollector::new(Arc::new(Host(Arc::clone(&sink))));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    tokio::time::timeout(Duration::from_secs(5), probe_entered_rx)
        .await
        .expect("recovery GetLoads entered draining primary conn 1")
        .expect("entered");

    // Redial a fresh healthy primary H2 connection (conn 3) inside the SAME EngineConnection Arc
    // without calling liveness::on_contact (so contact_epoch is unchanged).
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if conn.health_answer().await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("in-place H2 redial on same EngineConnection Arc");
    let current = worker
        .engine_connection_if_initialized()
        .expect("cached conn");
    assert!(
        Arc::ptr_eq(&conn, &current),
        "gRPC redial keeps the same EngineConnection Arc"
    );
    assert!(!runtime.transport_failure_pending());

    // Stop the subscription loop so only the in-flight recovery probe task still holds `worker`,
    // then release conn 1's Unavailable reply and wait until that task finishes and drops `worker`.
    collector.stop().await;
    assert!(
        Arc::strong_count(&worker) >= 2,
        "draining recovery probe task must still be in flight before release"
    );
    let _ = release_draining_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), draining_sent_rx)
        .await
        .expect("draining reply sent")
        .expect("sent");
    tokio::time::timeout(Duration::from_secs(5), async {
        while Arc::strong_count(&worker) > 1 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("draining recovery probe task finished handling conn 1's Unavailable");

    assert!(
        !runtime.transport_failure_pending(),
        "stale Unavailable from draining H2 connection after in-place redial must not re-arm transport_failure_pending"
    );

    server_task.abort();
}
