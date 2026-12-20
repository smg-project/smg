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
async fn tokenspeed_mixed_opaque_peer_keeps_logical_rank_of_indexed_engine() {
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;

    let dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (client, first, second) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            2,
            "test-model".into(),
            EosTokenIds::default(),
            RuntimeType::TokenSpeed,
            Duration::from_secs(10),
        ),
        connect_to_frontend(
            &hs,
            EngineId::from_engine_index(4),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: 0,
                ..default_ready_response()
            },
        ),
        connect_to_frontend(
            &hs,
            EngineId::from(b"opaque-r1"),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: 1,
                ..default_ready_response()
            },
        ),
    );
    let _first = first.expect("indexed engine");
    let _second = second.expect("opaque engine");
    let link = EngineLink::default();
    let _ = link.client.set(client.expect("connect"));
    assert_eq!(
        link.connected_ranks()
            .map(|(ranks, mask)| (ranks.to_vec(), mask)),
        Some((vec![0, 1], Some(0b11)))
    );
}

#[tokio::test]
async fn tokenspeed_mixed_opaque_peer_preserves_distinct_declared_ranks() {
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::handshake::EngineCoreReadyResponse,
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;

    let dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (client, indexed, opaque) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            2,
            "test-model".into(),
            EosTokenIds::default(),
            RuntimeType::TokenSpeed,
            Duration::from_secs(10),
        ),
        connect_to_frontend(
            &hs,
            EngineId::from_engine_index(1),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: 1,
                ..default_ready_response()
            },
        ),
        connect_to_frontend(
            &hs,
            EngineId::from(b"opaque-r0"),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: 0,
                ..default_ready_response()
            },
        ),
    );
    let _indexed = indexed.expect("indexed engine");
    let _opaque = opaque.expect("opaque engine");
    let client = client.expect("connect");
    assert_eq!(client.rank_of_engine(1), Some(1));
    let link = EngineLink::default();
    let _ = link.client.set(client);
    assert_eq!(
        link.connected_ranks()
            .map(|(ranks, mask)| (ranks.to_vec(), mask)),
        Some((vec![0, 1], Some(0b11)))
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
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_size: 2,
        data_parallel_rank: rank,
        ..default_ready_response()
    };
    let opaque_a = EngineId::from(b"opaque-a");
    let opaque_b = EngineId::from(b"opaque-b");
    let (client, a, b) = tokio::join!(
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
        connect_to_frontend(&hs, opaque_a.clone(), ready(1)),
        connect_to_frontend(&hs, opaque_b.clone(), ready(0)),
    );
    let _a = a.expect("opaque a");
    let _b = b.expect("opaque b");
    let link = EngineLink::default();
    let _ = link.client.set(client.expect("connect"));
    assert_eq!(link.rank_for_engine(&opaque_a), 1);
    assert_eq!(link.rank_for_engine(&opaque_b), 0);
    assert_eq!(link.rank_for_engine(&EngineId::from_engine_index(3)), 3);
    assert_eq!(link.rank_for_engine(&EngineId::from(b"unknown")), 0);
}
