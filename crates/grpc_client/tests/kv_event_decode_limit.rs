//! A servicer's state snapshot chunk carries 2,048 blocks with token ids, about 4.8 MB at
//! 1,152-token blocks, above tonic's default 4 MiB decode limit; the client must decode it.

use std::{
    pin::Pin,
    sync::{Arc, Mutex},
};

use futures::Stream;
use prost::Message;
use smg_grpc_client::{
    common_proto::{self as common, kv_cache_event},
    vllm_proto as proto, VllmEngineClient,
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{transport::Server, Request, Response, Status};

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
        publisher_incarnation: 0,
        replayed: false,
    }
}

#[derive(Clone)]
struct SnapshotEngine {
    chunk: Arc<common::KvEventBatch>,
    seen: Arc<Mutex<Vec<common::SubscribeKvEventsRequest>>>,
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
        _request: Request<proto::HealthCheckRequest>,
    ) -> Result<Response<proto::HealthCheckResponse>, Status> {
        Err(Status::unimplemented("unused in this test"))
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
    client
        .subscribe_kv_events_with_load_records_at(5, 42)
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
                content_hashes_only: false,
                publisher_incarnation: 0,
            },
            common::SubscribeKvEventsRequest {
                start_sequence_number: 5,
                load_records_before_first_batch: true,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: 0,
            },
            common::SubscribeKvEventsRequest {
                start_sequence_number: 5,
                load_records_before_first_batch: true,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: 42,
            },
            common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only: true,
                content_hashes_only: false,
                publisher_incarnation: 0,
            },
        ]
    );
}

#[test]
fn flat_store_fields_and_content_hashes_only_wire_round_trip() {
    let opt_in = common::SubscribeKvEventsRequest {
        start_sequence_number: 9,
        load_records_before_first_batch: true,
        loads_only: false,
        content_hashes_only: true,
        publisher_incarnation: 0xdead_beef_cafe_babe,
    };
    let decoded_opt_in =
        common::SubscribeKvEventsRequest::decode(opt_in.encode_to_vec().as_slice())
            .expect("SubscribeKvEventsRequest decodes");
    assert_eq!(decoded_opt_in, opt_in);
    let empty_req =
        common::SubscribeKvEventsRequest::decode(&[][..]).expect("empty request decodes");
    assert!(!empty_req.content_hashes_only);
    assert_eq!(empty_req.publisher_incarnation, 0);

    let batch = common::KvEventBatch {
        sequence_number: 11,
        publisher_incarnation: 0x0123_4567_89ab_cdef,
        ..Default::default()
    };
    assert_eq!(
        common::KvEventBatch::decode(batch.encode_to_vec().as_slice())
            .expect("KvEventBatch decodes"),
        batch
    );
    assert_eq!(
        common::KvEventBatch::decode(&[][..])
            .expect("empty batch decodes")
            .publisher_incarnation,
        0
    );

    let hashes_only = common::KvBlocksStored {
        block_hashes: vec![-1, i64::MIN],
        ..Default::default()
    };
    let hashes_wire = hashes_only.encode_to_vec();
    // Packed field 14: tag ((14 << 3) | 2 = 0x72) and 16-byte length.
    assert_eq!(hashes_wire.len(), 1 + 1 + 16);
    assert_eq!(&hashes_wire[..2], &[0x72, 0x10]);
    assert_eq!(
        common::KvBlocksStored::decode(hashes_wire.as_slice()).expect("group store decodes"),
        hashes_only
    );

    let flat = common::KvBlocksStored {
        block_hashes: vec![-1, i64::MIN, 42],
        content_hashes: vec![0x0123_4567_89ab_cdef, u64::MAX, 0],
        block_size: 16,
        ..Default::default()
    };
    let flat_wire = flat.encode_to_vec();
    // Tag, length, and 8 bytes per hash for packed fields 14 and 15; field 16 tag is 2 bytes.
    assert_eq!(flat_wire.len(), (1 + 1 + 24) + (1 + 1 + 24) + (2 + 1));
    assert_eq!(
        common::KvBlocksStored::decode(flat_wire.as_slice()).expect("flat store decodes"),
        flat
    );
}
