use super::*;

#[tokio::test]
async fn without_a_directory_the_slot_holds_none() {
    let slot = TokenizerSlot::new();
    load_tokenizer_once(&slot, None).await;
    assert!(matches!(slot.get(), Some(None)));
}

#[tokio::test]
async fn a_directory_that_does_not_load_leaves_none() {
    let dir = tempfile::tempdir().unwrap();
    let slot = TokenizerSlot::new();
    load_tokenizer_once(&slot, Some(dir.path().to_str().unwrap())).await;
    assert!(matches!(slot.get(), Some(None)));
}

#[tokio::test]
async fn a_slot_already_set_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let slot = TokenizerSlot::new();
    let _ = slot.set(None);
    load_tokenizer_once(&slot, Some(dir.path().to_str().unwrap())).await;
    assert!(matches!(slot.get(), Some(None)));
}

#[tokio::test]
async fn connected_ranks_preserves_opaque_identity_handshake_ranks() {
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;

    let connect_pair = |ids: [(EngineId, u32); 2]| async move {
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ranks = ids.into_iter().map(|(id, rank)| {
            connect_to_frontend(
                &hs,
                id,
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: rank,
                    ..default_ready_response()
                },
            )
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                2,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            futures::future::join_all(ranks),
        );
        let link = EngineLink::default();
        let _ = link.client.set(client.expect("connect"));
        let _engines: Vec<_> = engines.into_iter().map(Result::unwrap).collect();
        link.connected_ranks()
            .map(|(ranks, mask)| (ranks.to_vec(), mask))
    };

    assert_eq!(
        connect_pair([
            (EngineId::from_engine_index(0), 0),
            (EngineId::from(b"opaque-r1"), 1),
        ])
        .await,
        Some((vec![0, 1], Some(0b11)))
    );
    assert_eq!(
        connect_pair([
            (EngineId::from(b"opaque-a"), 0),
            (EngineId::from(b"opaque-b"), 0),
        ])
        .await,
        Some((vec![0], None))
    );
    assert_eq!(
        connect_pair([
            (EngineId::from_engine_index(0), 0),
            (EngineId::from_engine_index(64), 64),
        ])
        .await,
        Some((vec![0, 64], None))
    );
    assert_eq!(
        connect_pair([
            (EngineId::from_engine_index(1), 0),
            (EngineId::from(b"opaque-r2"), 2),
        ])
        .await,
        Some((vec![1, 2], Some(0b110)))
    );
}

#[tokio::test]
async fn rank_for_engine_distinguishes_multiple_opaque_peers_and_indexed_ranks() {
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;

    let dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let ready = |rank: u32, kv: u64| EngineCoreReadyResponse {
        data_parallel_size: 3,
        data_parallel_rank: rank,
        kv_cache_size_tokens: Some(kv),
        ..default_ready_response()
    };
    let indexed_3 = EngineId::from_engine_index(3);
    let opaque_a = EngineId::from(b"opaque-a");
    let opaque_b = EngineId::from(b"opaque-b");
    let (client, idx3, a, b) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            3,
            "test-model".into(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(&hs, indexed_3.clone(), ready(0, 16_000)),
        connect_to_frontend(&hs, opaque_a.clone(), ready(1, 32_000)),
        connect_to_frontend(&hs, opaque_b.clone(), ready(0, 64_000)),
    );
    let _idx3 = idx3.expect("indexed 3");
    let _a = a.expect("opaque a");
    let _b = b.expect("opaque b");
    let link = EngineLink::default();
    let _ = link.client.set(client.expect("connect"));
    assert_eq!(link.rank_for_engine(&opaque_a), 1);
    assert_eq!(link.rank_for_engine(&opaque_b), 0);
    assert_eq!(link.rank_for_engine(&indexed_3), 3);
    assert_eq!(link.rank_for_engine(&EngineId::from(b"unknown")), 0);

    let connected = link.client.get().expect("connected");
    let capacity = |rank| {
        connected
            .ready_response_for_rank(rank)
            .and_then(|r| r.kv_cache_size_tokens)
    };
    assert_eq!(
        (capacity(0), capacity(1), capacity(2), capacity(3)),
        (Some(64_000), Some(32_000), None, Some(16_000))
    );

    // Duplicate opaque ranks with conflicting capacities must resolve to None, not the first peer.
    let dup_dir = tempfile::tempdir().unwrap();
    let dup_ep = |name: &str| format!("ipc://{}", dup_dir.path().join(name).display());
    let (dup_hs, dup_in, dup_out) = (dup_ep("hs.sock"), dup_ep("in.sock"), dup_ep("out.sock"));
    let (dup_client, da, db) = tokio::join!(
        ZmqEngineClient::connect(
            &dup_hs,
            &dup_in,
            &dup_out,
            2,
            "test-model".into(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(&dup_hs, EngineId::from(b"dup-a"), ready(0, 32_000)),
        connect_to_frontend(&dup_hs, EngineId::from(b"dup-b"), ready(0, 64_000)),
    );
    let _da = da.expect("dup a");
    let _db = db.expect("dup b");
    let dup_client = dup_client.expect("dup connect");
    assert!(dup_client.ready_response_for_rank(0).is_none());
}
