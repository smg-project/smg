//! A servicer's state snapshot chunk carries 2,048 blocks with token ids, about 4.8 MB at
//! 1,152-token blocks, above tonic's default 4 MiB decode limit; the client must decode it.

use std::{
    net::SocketAddr,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use futures::{Stream, StreamExt};
use prost::Message;
use smg_grpc_client::{
    common_proto::{self as common, kv_cache_event},
    vllm_proto as proto, VllmEngineClient,
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::{codegen::http, transport::Server, Request, Response, Status};

const CHUNK_BLOCKS: usize = 2_048;
const BLOCK_SIZE: usize = 1_152;

type ServerStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

fn snapshot_chunk() -> common::KvEventBatch {
    let blocks = (0..CHUNK_BLOCKS)
        .map(|block| common::KvBlock {
            block_hash: block as i64 + 1,
            token_ids: (0..BLOCK_SIZE)
                .map(|at| ((block * BLOCK_SIZE + at) as u32).wrapping_mul(2_654_435_761) % 150_000)
                .collect(),
            block_size: BLOCK_SIZE as i32,
            ..Default::default()
        })
        .collect();
    common::KvEventBatch {
        sequence_number: 0,
        timestamp: 1.0,
        events: vec![common::KvCacheEvent {
            event_id: 0,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                blocks,
                ..Default::default()
            })),
        }],
        dp_rank: Some(0),
        snapshot: Some(common::KvSnapshotChunk {
            index: 0,
            count: 1,
            blocks: CHUNK_BLOCKS as u64,
            unknown_before: 0,
        }),
        load: None,
    }
}

#[derive(Clone)]
struct SnapshotEngine {
    chunk: Arc<common::KvEventBatch>,
    seen: Arc<Mutex<Vec<common::SubscribeKvEventsRequest>>>,
    health_peers: Arc<Mutex<Vec<Option<SocketAddr>>>>,
    kv_peers: Arc<Mutex<Vec<Option<SocketAddr>>>>,
}

#[tonic::async_trait]
impl proto::vllm_engine_server::VllmEngine for SnapshotEngine {
    async fn start_profile(
        &self,
        _request: Request<smg_grpc_client::common_proto::StartProfileRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn stop_profile(
        &self,
        _request: Request<smg_grpc_client::common_proto::StopProfileRequest>,
    ) -> Result<Response<smg_grpc_client::common_proto::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    type GenerateStream = ServerStream<proto::GenerateResponse>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = ServerStream<common::KvEventBatch>;

    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn abort(
        &self,
        _request: Request<proto::AbortRequest>,
    ) -> Result<Response<proto::AbortResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn embed(
        &self,
        _request: Request<proto::EmbedRequest>,
    ) -> Result<Response<proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn health_check(
        &self,
        request: Request<proto::HealthCheckRequest>,
    ) -> Result<Response<proto::HealthCheckResponse>, Status> {
        self.health_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(request.remote_addr());
        Ok(Response::new(proto::HealthCheckResponse {
            healthy: true,
            message: String::new(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: Request<proto::GetModelInfoRequest>,
    ) -> Result<Response<proto::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn get_server_info(
        &self,
        _request: Request<proto::GetServerInfoRequest>,
    ) -> Result<Response<proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn get_loads(
        &self,
        _request: Request<proto::GetLoadsRequest>,
    ) -> Result<Response<proto::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused in this test"))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.kv_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(request.remote_addr());
        self.seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(request.into_inner());
        let chunk = common::KvEventBatch::clone(&self.chunk);
        Ok(Response::new(Box::pin(futures::stream::once(async move {
            Ok(chunk)
        }))))
    }
}

#[tokio::test]
async fn a_snapshot_chunk_over_the_default_decode_limit_is_decoded() {
    let chunk = snapshot_chunk();
    let encoded = chunk.encoded_len();
    assert!(
        encoded > 4 * 1024 * 1024,
        "the chunk must exceed tonic's default 4 MiB limit, is {encoded} bytes"
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let engine = SnapshotEngine {
        chunk: Arc::new(chunk),
        seen: Arc::default(),
        health_peers: Arc::default(),
        kv_peers: Arc::default(),
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "mock server for one test; lives until the test process exits"
    )]
    tokio::spawn(
        Server::builder()
            .add_service(proto::vllm_engine_server::VllmEngineServer::new(engine))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );

    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    let mut stream = client.subscribe_kv_events(0).await.unwrap();
    let first = stream
        .message()
        .await
        .expect("the first message decodes")
        .expect("the stream carries one message");
    let Some(kv_cache_event::Data::Stored(stored)) = &first.events[0].data else {
        panic!("a stored event: {first:?}");
    };
    assert_eq!(stored.blocks.len(), CHUNK_BLOCKS);
    assert!(stored
        .blocks
        .iter()
        .all(|block| block.token_ids.len() == BLOCK_SIZE));
    assert_eq!(stream.message().await.unwrap(), None);
}

#[tokio::test]
async fn the_subscribe_methods_differ_in_the_records_they_ask_for() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let engine = SnapshotEngine {
        chunk: Arc::new(common::KvEventBatch::default()),
        seen: Arc::default(),
        health_peers: Arc::default(),
        kv_peers: Arc::default(),
    };
    let seen = Arc::clone(&engine.seen);
    #[expect(
        clippy::disallowed_methods,
        reason = "mock server for one test; lives until the test process exits"
    )]
    tokio::spawn(
        Server::builder()
            .add_service(proto::vllm_engine_server::VllmEngineServer::new(engine))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );

    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    client.subscribe_kv_events(3).await.unwrap();
    client
        .subscribe_kv_events_with_load_records(5)
        .await
        .unwrap();
    client.subscribe_load_records().await.unwrap();
    let requests = seen.lock().unwrap().clone();
    assert_eq!(
        requests,
        vec![
            common::SubscribeKvEventsRequest {
                start_sequence_number: 3,
                load_records_before_first_batch: false,
                loads_only: false,
            },
            common::SubscribeKvEventsRequest {
                start_sequence_number: 5,
                load_records_before_first_batch: true,
                loads_only: false,
            },
            common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only: true,
            },
        ]
    );
}

#[tokio::test]
async fn subscribe_kv_events_uses_a_dedicated_lazy_tcp_connection() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let accepted = Arc::new(AtomicUsize::new(0));
    let incoming = TcpListenerStream::new(listener).inspect({
        let accepted = Arc::clone(&accepted);
        move |res| {
            if res.is_ok() {
                accepted.fetch_add(1, Ordering::SeqCst);
            }
        }
    });
    let engine = SnapshotEngine {
        chunk: Arc::new(common::KvEventBatch::default()),
        seen: Arc::default(),
        health_peers: Arc::default(),
        kv_peers: Arc::default(),
    };
    let health_peers = Arc::clone(&engine.health_peers);
    let kv_peers = Arc::clone(&engine.kv_peers);
    #[expect(
        clippy::disallowed_methods,
        reason = "mock server for one test; lives until the test process exits"
    )]
    tokio::spawn(
        Server::builder()
            .add_service(proto::vllm_engine_server::VllmEngineServer::new(engine))
            .serve_with_incoming(incoming),
    );

    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    let cloned_before_subscribe = client.clone();
    assert!(client.health_check().await.unwrap().healthy);
    assert_eq!(accepted.load(Ordering::SeqCst), 1);

    let _s1 = client.subscribe_kv_events(0).await.unwrap();
    assert_eq!(accepted.load(Ordering::SeqCst), 2);
    let _s2 = client
        .subscribe_kv_events_with_load_records(1)
        .await
        .unwrap();
    let _s3 = cloned_before_subscribe
        .subscribe_load_records()
        .await
        .unwrap();
    assert_eq!(accepted.load(Ordering::SeqCst), 2);

    assert!(client.health_check().await.unwrap().healthy);
    assert_eq!(accepted.load(Ordering::SeqCst), 2);

    let health = health_peers.lock().unwrap().clone();
    let kv = kv_peers.lock().unwrap().clone();
    assert_eq!(health.len(), 2);
    assert_eq!(kv.len(), 3);
    assert_eq!(health[0], health[1]);
    assert!(kv.iter().all(|peer| *peer == kv[0]));
    assert_ne!(health[0], kv[0]);
}

#[tokio::test]
async fn subscribe_kv_events_falls_back_to_primary_on_sibling_refused_stream() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (primary_tx, primary_rx) =
        mpsc::channel::<Result<tokio::net::TcpStream, std::io::Error>>(1);
    let sibling_refusals = Arc::new(AtomicUsize::new(0));
    let engine = SnapshotEngine {
        chunk: Arc::new(common::KvEventBatch {
            sequence_number: 42,
            ..Default::default()
        }),
        seen: Arc::default(),
        health_peers: Arc::default(),
        kv_peers: Arc::default(),
    };
    let health_peers = Arc::clone(&engine.health_peers);
    let kv_peers = Arc::clone(&engine.kv_peers);

    #[expect(
        clippy::disallowed_methods,
        reason = "mock server for one test; lives until the test process exits"
    )]
    tokio::spawn(
        Server::builder()
            .add_service(proto::vllm_engine_server::VllmEngineServer::new(engine))
            .serve_with_incoming(ReceiverStream::new(primary_rx)),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "mock listener for one test; lives until the test process exits"
    )]
    tokio::spawn({
        let sibling_refusals = Arc::clone(&sibling_refusals);
        async move {
            let (primary_io, _) = listener.accept().await.unwrap();
            let _ = primary_tx.send(Ok(primary_io)).await;
            let (sibling_io, _) = listener.accept().await.unwrap();
            let mut conn = h2::server::handshake(sibling_io).await.unwrap();
            while let Some(Ok((_req, mut respond))) = conn.accept().await {
                sibling_refusals.fetch_add(1, Ordering::SeqCst);
                respond.send_reset(h2::Reason::REFUSED_STREAM);
            }
        }
    });

    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    assert!(client.health_check().await.unwrap().healthy);

    let mut stream = client.subscribe_kv_events(7).await.unwrap();
    let batch = stream.message().await.unwrap().unwrap();
    assert_eq!(batch.sequence_number, 42);
    assert_eq!(sibling_refusals.load(Ordering::SeqCst), 1);

    let health = health_peers.lock().unwrap().clone();
    let kv = kv_peers.lock().unwrap().clone();
    assert_eq!(health.len(), 1);
    assert_eq!(kv.len(), 1);
    assert_eq!(kv[0], health[0]);
}

#[tokio::test]
async fn subscribe_kv_events_fails_over_to_primary_from_applied_cursor_after_sibling_drop() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (primary_tx, primary_rx) =
        mpsc::channel::<Result<tokio::net::TcpStream, std::io::Error>>(2);
    let engine = SnapshotEngine {
        chunk: Arc::new(common::KvEventBatch {
            sequence_number: 11,
            ..Default::default()
        }),
        seen: Arc::default(),
        health_peers: Arc::default(),
        kv_peers: Arc::default(),
    };
    let seen = Arc::clone(&engine.seen);
    let health_peers = Arc::clone(&engine.health_peers);
    let kv_peers = Arc::clone(&engine.kv_peers);

    #[expect(
        clippy::disallowed_methods,
        reason = "mock server for one test; lives until the test process exits"
    )]
    tokio::spawn(
        Server::builder()
            .add_service(proto::vllm_engine_server::VllmEngineServer::new(engine))
            .serve_with_incoming(ReceiverStream::new(primary_rx)),
    );
    let (got_first_tx, got_first_rx) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock listener for one test; lives until the test process exits"
    )]
    tokio::spawn(async move {
        let (primary_io, _) = listener.accept().await.unwrap();
        let _ = primary_tx.send(Ok(primary_io)).await;
        let (sibling_io, _) = listener.accept().await.unwrap();
        let mut conn = h2::server::handshake(sibling_io).await.unwrap();
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .unwrap();
        let mut send = respond.send_response(resp, false).unwrap();
        let batch = common::KvEventBatch {
            sequence_number: 10,
            ..Default::default()
        };
        let mut payload = Vec::new();
        batch.encode(&mut payload).unwrap();
        let mut frame = Vec::with_capacity(5 + payload.len());
        frame.push(0);
        frame.extend_from_slice(&(u32::try_from(payload.len()).unwrap()).to_be_bytes());
        frame.extend_from_slice(&payload);
        send.send_data(frame.into(), false).unwrap();
        tokio::select! {
            _ = conn.accept() => {}
            _ = got_first_rx => {}
        }
        drop(send);
        drop(conn);
    });

    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    assert!(client.health_check().await.unwrap().healthy);

    let mut stream = client.subscribe_kv_events(0).await.unwrap();
    let first = stream.message().await.unwrap().unwrap();
    assert_eq!(first.sequence_number, 10);
    let _ = got_first_tx.send(());
    let err = stream.message().await.expect_err(
        "sibling-only drop with healthy primary must preserve transport error with failover tag",
    );
    assert!(smg_grpc_client::is_transport_failure(&err));
    assert_eq!(
        err.metadata()
            .get("x-smg-kv-channel")
            .and_then(|v| v.to_str().ok()),
        Some("failover"),
    );

    let mut resumed = client
        .subscribe_kv_events(first.sequence_number)
        .await
        .unwrap();
    let second = resumed.message().await.unwrap().unwrap();
    assert_eq!(second.sequence_number, 11);

    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].start_sequence_number, 10);
    assert_eq!(kv_peers.lock().unwrap()[0], health_peers.lock().unwrap()[0]);
}

struct OversizedModelInfoEngine {
    health_peers: Arc<Mutex<Vec<Option<SocketAddr>>>>,
}

#[tonic::async_trait]
impl proto::vllm_engine_server::VllmEngine for OversizedModelInfoEngine {
    type GenerateStream = ReceiverStream<Result<proto::GenerateResponse, Status>>;
    type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
    type SubscribeKvEventsStream = ServerStream<common::KvEventBatch>;

    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _request: Request<proto::EmbedRequest>,
    ) -> Result<Response<proto::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        request: Request<proto::HealthCheckRequest>,
    ) -> Result<Response<proto::HealthCheckResponse>, Status> {
        self.health_peers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(request.remote_addr());
        Ok(Response::new(proto::HealthCheckResponse {
            healthy: true,
            message: String::new(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<proto::AbortRequest>,
    ) -> Result<Response<proto::AbortResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _request: Request<proto::GetModelInfoRequest>,
    ) -> Result<Response<proto::GetModelInfoResponse>, Status> {
        Ok(Response::new(proto::GetModelInfoResponse {
            model_path: "x".repeat(5 * 1024 * 1024),
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: Request<proto::GetServerInfoRequest>,
    ) -> Result<Response<proto::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _request: Request<proto::GetLoadsRequest>,
    ) -> Result<Response<proto::GetLoadsResponse>, Status> {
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

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        _request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Ok(Response::new(Box::pin(futures::stream::pending())))
    }
}

#[tokio::test]
async fn get_model_info_probe_enforces_4mib_decode_limit_without_retiring_primary() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let health_peers = Arc::default();
    let svc = proto::vllm_engine_server::VllmEngineServer::new(OversizedModelInfoEngine {
        health_peers: Arc::clone(&health_peers),
    })
    .max_encoding_message_size(16 * 1024 * 1024);
    #[expect(
        clippy::disallowed_methods,
        reason = "mock server for one test; lives until the test process exits"
    )]
    tokio::spawn(
        Server::builder()
            .add_service(svc)
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );

    let client = VllmEngineClient::connect(&endpoint).await.unwrap();
    assert!(client.health_check().await.unwrap().healthy);
    let _stream = client.subscribe_kv_events(0).await.unwrap();

    let err = client
        .get_model_info()
        .await
        .expect_err("oversized GetModelInfo probe must be rejected at tonic's 4 MiB decode limit");
    assert_eq!(err.code(), tonic::Code::OutOfRange);
    assert!(
        err.metadata().get("x-smg-kv-channel").is_none(),
        "oversized engine response must not retire primary: {err:?}"
    );

    assert!(client.health_check().await.unwrap().healthy);
    let peers = health_peers.lock().unwrap().clone();
    assert_eq!(peers.len(), 2);
    assert_eq!(
        peers[0], peers[1],
        "primary connection must remain intact after decode-limit rejection"
    );
}
