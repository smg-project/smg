use std::time::Duration;

use bytes::Bytes;
use engine_zmq_client::{
    codec::encode_msgpack,
    mock_engine::{connect_to_frontend, default_ready_response, MockEngineOutput},
    protocol::{
        handshake::EngineCoreReadyResponse,
        tokenspeed::output::{
            BatchTokenIDOutSlim, BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES,
            FINISHED_STATUS_CODES, NUM_RESIDENT_TOKENS, NUM_WAITING_UNCACHED_TOKENS,
        },
    },
    EngineId,
};
use tokio::time::timeout;

use super::*;
use crate::{
    testing::{handshake_address, servicer_config},
    tokenspeed::{TokenSpeedModelInfo, TokenSpeedServicerConfig, TokenSpeedServicerServer},
};

const WAIT: Duration = Duration::from_secs(5);

async fn wait_until(mut cond: impl FnMut() -> bool) {
    timeout(WAIT, async {
        while !cond() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("condition not met within 5s");
}

async fn send_slim(engine_out: &mut MockEngineOutput, batch: &BatchTokenIDOutSlim) {
    engine_out
        .send_frames(vec![Bytes::from(encode_msgpack(batch).expect("encode"))])
        .await
        .expect("send slim batch");
}

#[test]
fn sparse_and_extreme_dp_ranks_allocate_proportional_to_row_count() {
    let extreme = waiting_by_rank([(i32::MAX, Some(512))]);
    assert_eq!(extreme.len(), 1);
    assert!(
        extreme.capacity() <= 8,
        "sparse high rank must not allocate dense storage, got capacity {}",
        extreme.capacity()
    );
    assert_eq!(extreme.get(&i32::MAX).copied(), Some(512));
    assert_eq!(extreme.get(&0).copied(), None);

    let sparse = waiting_by_rank([
        (0, Some(10)),
        (1_000_000, Some(256)),
        (1_000_000_000, Some(1024)),
        (i32::MAX, Some(0)),
    ]);
    assert_eq!(sparse.len(), 4);
    assert!(
        sparse.capacity() <= 16,
        "storage must stay bounded by row count, got capacity {}",
        sparse.capacity()
    );
    assert_eq!(sparse.get(&0).copied(), Some(10));
    assert_eq!(sparse.get(&1_000_000).copied(), Some(256));
    assert_eq!(sparse.get(&1_000_000_000).copied(), Some(1024));
    assert_eq!(sparse.get(&i32::MAX).copied(), Some(0));
}

#[test]
fn negative_ranks_and_all_none_rows_allocate_nothing() {
    let empty = waiting_by_rank([]);
    assert!(empty.is_empty());
    assert_eq!(empty.capacity(), 0);

    let none_only = waiting_by_rank([(0, None), (1, None), (i32::MAX, None)]);
    assert!(none_only.is_empty());
    assert_eq!(none_only.capacity(), 0);

    let negative = waiting_by_rank([(-1, Some(99)), (i32::MIN, Some(77))]);
    assert!(negative.is_empty());
    assert_eq!(negative.capacity(), 0);
    assert_eq!(negative.get(&-1).copied(), None);
    assert_eq!(negative.get(&i32::MIN).copied(), None);
}

#[test]
fn dense_ranks_preserve_zero_and_last_write_wins_including_none() {
    let rows = [
        (0, Some(0)),
        (1, Some(10)),
        (2, Some(30)),
        (3, None),
        (-5, Some(999)),
        (1, Some(25)),
        (2, None),
        (7, Some(700)),
    ];
    let map = waiting_by_rank(rows);
    assert_eq!(map.len(), 3);
    assert_eq!(map.get(&0).copied(), Some(0));
    assert_eq!(map.get(&1).copied(), Some(25));
    assert_eq!(map.get(&2).copied(), None);
    assert_eq!(map.get(&3).copied(), None);
    assert_eq!(map.get(&-5).copied(), None);
    assert_eq!(map.get(&7).copied(), Some(700));
}

#[tokio::test]
async fn loads_propagates_per_rank_waiting_uncached_tokens_and_pinned_queries() {
    let dir = tempfile::tempdir().expect("tempdir");
    let handshake = handshake_address(dir.path());
    let model = TokenSpeedModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        tokenizer_path: "org/model".to_string(),
        model_type: "qwen3".to_string(),
        architectures: vec!["Qwen3ForCausalLM".to_string()],
        max_context_length: 4096,
        vocab_size: 1024,
        eos_token_ids: vec![999],
        pad_token_id: 0,
        bos_token_id: 1,
        default_sampling_params_json: r#"{"temperature":0.7}"#.to_string(),
        server_args_json: r#"{"model":"org/model","max_num_seqs":64,"dp_size":2}"#.to_string(),
        tokenspeed_version: "0.1.0".to_string(),
        max_running_requests: 64,
        data_parallel_size: 2,
        ..Default::default()
    };
    let mut cfg = TokenSpeedServicerConfig {
        servicer: servicer_config(dir.path(), &handshake),
        model,
    };
    cfg.servicer.engine_count = 2;
    let server = TokenSpeedServicerServer::start(cfg).expect("servicer starts");

    let mut base_ready = default_ready_response();
    base_ready.data_parallel_size = 2;
    base_ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
                NUM_RESIDENT_TOKENS,
                NUM_WAITING_UNCACHED_TOKENS,
            ])
            .map(str::to_string)
            .collect(),
    );
    let ready_for = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        ..base_ready.clone()
    };
    let (e0, e1) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_for(0)),
        connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready_for(1)),
    );
    let (_in0, mut out0) = e0.expect("engine 0").split();
    let (_in1, mut out1) = e1.expect("engine 1").split();
    wait_until(|| server.engine_ready()).await;

    let adapter = server.state.shared.engine().expect("engine");
    let mut updates = adapter.load_updates();
    updates.borrow_and_update();

    send_slim(
        &mut out0,
        &BatchTokenIDOutSlim {
            engine_index: 0,
            num_running: 2,
            num_waiting: 1,
            kv_active_pages: 10,
            kv_total_pages: 100,
            num_waiting_uncached_tokens: Some(0),
            ..Default::default()
        },
    )
    .await;
    timeout(WAIT, updates.changed())
        .await
        .expect("rank 0 update")
        .expect("watch open");

    send_slim(
        &mut out1,
        &BatchTokenIDOutSlim {
            engine_index: 1,
            num_running: 3,
            num_waiting: 2,
            kv_active_pages: 20,
            kv_total_pages: 100,
            num_waiting_uncached_tokens: Some(512),
            ..Default::default()
        },
    )
    .await;
    timeout(WAIT, updates.changed())
        .await
        .expect("rank 1 update")
        .expect("watch open");

    let full = loads(&server.state, None).expect("full loads");
    assert_eq!(full.dp_rank_count, 2);
    assert!(full.dp_rank_count_verified);
    assert_eq!(full.loads.len(), 2);
    assert_eq!(full.loads[0].dp_rank, 0);
    assert_eq!(full.loads[0].num_waiting_uncached_tokens, 0);
    assert_eq!(full.loads[1].dp_rank, 1);
    assert_eq!(full.loads[1].num_waiting_uncached_tokens, 512);
    let agg = full.aggregate.expect("aggregate");
    assert_eq!(agg.total_running_reqs, 5);
    assert_eq!(agg.total_waiting_reqs, 3);

    let pinned = loads(&server.state, Some(1)).expect("pinned rank 1");
    assert_eq!(pinned.loads.len(), 1);
    assert_eq!(pinned.loads[0].dp_rank, 1);
    assert_eq!(pinned.loads[0].num_waiting_uncached_tokens, 512);

    server.stop(WAIT).expect("stop");
}
