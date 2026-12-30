use super::*;
use crate::load_stream::load_records_of;

#[tokio::test]
async fn each_load_record_carries_its_ranks_running_window() {
    check_windows(r#"{"dp_size":2,"enable_dp_attention":true}"#, 9, [4, 4]).await;
    check_windows(r#"{"attn_dp_size":2}"#, 1, [1, 1]).await;
    check_windows(r#"{"dp_size":2}"#, 9, [9, 9]).await;
}

#[tokio::test]
async fn each_rank_uses_its_own_handshake_when_the_window_is_unset() {
    check_windows(r#"{"dp_size":1,"attn_dp_size":2}"#, 0, [4, 8]).await;
}

async fn check_windows(args: &str, configured: i32, expected: [u32; 2]) {
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let model = SglangModelInfo {
        server_args_json: args.into(),
        data_parallel_size: 2,
        max_running_requests: configured,
        ..model_info()
    };
    let mut cfg = config(dir.path(), &handshake, model);
    cfg.servicer.engine_count = 2;
    let server = SglangServicerServer::start(cfg).expect("servicer");
    let dial = |rank, max_num_seqs| {
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(rank),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: rank,
                max_num_seqs,
                ..sglang_ready_response()
            },
        )
    };
    let _first = dial(0, 8).await.expect("rank 0");
    let _second = dial(1, 16).await.expect("rank 1");
    let mut stream = load_records_of(&server.state);
    let mut windows = [0; 2];
    for _ in 0..2 {
        let batch = stream
            .next()
            .bounded()
            .await
            .expect("batch")
            .expect("load stream");
        let rank = batch.dp_rank.expect("rank") as usize;
        windows[rank] = batch.load.expect("record").max_running_requests;
    }
    assert_eq!(windows, expected, "{args}");

    let report = info::loads(&server.state, None).expect("GetLoads");
    let limits: Vec<_> = report
        .loads
        .iter()
        .map(|load| load.max_running_requests)
        .collect();
    assert_eq!(limits, expected.map(|limit| limit as i32));
    let info = info::server_info(&server.state);
    let scheduler = info.scheduler_info.expect("scheduler info");
    let total = if configured == 0 { 8 } else { configured };
    assert_eq!(
        scheduler.fields["max_running_requests"].kind,
        Some(Kind::NumberValue(f64::from(total)))
    );
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn each_rank_publishes_its_own_kv_capacity_on_polls_and_pushes() {
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let model = SglangModelInfo {
        server_args_json: r#"{"dp_size":2}"#.into(),
        data_parallel_size: 2,
        ..model_info()
    };
    let mut cfg = config(dir.path(), &handshake, model);
    cfg.servicer.engine_count = 2;
    let server = SglangServicerServer::start(cfg).expect("servicer");
    let dial = |rank, kv_cache_size_tokens| {
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(rank),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: rank,
                kv_cache_size_tokens,
                ..sglang_ready_response()
            },
        )
    };
    let (first, second) = tokio::join!(dial(0, Some(64_000)), dial(1, Some(128_000)));
    let (mut rank0_in, mut rank0_out) = first.expect("rank 0").split();
    let (mut rank1_in, mut rank1_out) = second.expect("rank 1").split();
    wait_until(|| server.engine_ready()).await;
    let mut client = SglangSchedulerClient::new(grpc_channel(server.address()).await);

    let mut req0 = generate_request("r0", true, Vec::new());
    req0.data_parallel_rank = Some(0);
    let mut stream0 = client.generate(req0).await.expect("gen 0").into_inner();
    recv_add(&mut rank0_in).await;
    send(
        &mut rank0_out,
        &BatchTokenIDSlimOutput {
            engine_index: 0,
            ..batch("r0", vec![10], 1, None, Some((1, 0, 32_000, 64_000)))
        },
    )
    .await;
    chunk(stream0.message().bounded().await.unwrap().unwrap());

    let mut req1 = generate_request("r1", true, Vec::new());
    req1.data_parallel_rank = Some(1);
    let mut stream1 = client.generate(req1).await.expect("gen 1").into_inner();
    recv_add(&mut rank1_in).await;
    send(
        &mut rank1_out,
        &BatchTokenIDSlimOutput {
            engine_index: 1,
            ..batch("r1", vec![11], 1, None, Some((1, 0, 51_200, 128_000)))
        },
    )
    .await;
    chunk(stream1.message().bounded().await.unwrap().unwrap());

    let polled = info::loads(&server.state, None).expect("GetLoads");
    assert!(polled.dp_rank_count_verified);
    let polled_caps: Vec<_> = polled
        .loads
        .iter()
        .map(|l| (l.dp_rank, l.num_used_tokens, l.max_total_num_tokens))
        .collect();
    assert_eq!(polled_caps, vec![(0, 32_000, 64_000), (1, 51_200, 128_000)]);

    let source = LoadFromState(Arc::downgrade(&server.state));
    for (rank, expected_used, expected_cap) in [(0, 32_000, 64_000), (1, 51_200, 128_000)] {
        let single = info::loads(&server.state, Some(rank)).expect("pinned GetLoads");
        assert_eq!(single.loads.len(), 1);
        assert_eq!(
            (
                single.loads[0].num_used_tokens,
                single.loads[0].max_total_num_tokens
            ),
            (expected_used, expected_cap)
        );
        let pushed = LoadSource::load(&source, Some(rank)).expect("pushed record");
        assert_eq!(
            (pushed.num_used_tokens, pushed.max_total_num_tokens),
            (Some(expected_used), Some(expected_cap))
        );
    }

    drop((stream0, stream1));
    server.stop(Duration::from_secs(5)).expect("clean stop");

    // A rank without declared capacity must report 0 rather than borrowing rank 0's capacity.
    let dir2 = tempfile::tempdir().expect("servicer directory");
    let handshake2 = handshake_address(dir2.path());
    let model2 = SglangModelInfo {
        server_args_json: r#"{"dp_size":2}"#.into(),
        data_parallel_size: 2,
        ..model_info()
    };
    let mut config2 = config(dir2.path(), &handshake2, model2);
    config2.servicer.engine_count = 2;
    let server2 = SglangServicerServer::start(config2).expect("servicer");
    let dial2 = |rank, kv_cache_size_tokens| {
        connect_to_frontend(
            &handshake2,
            EngineId::from_engine_index(rank),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: rank,
                kv_cache_size_tokens,
                ..sglang_ready_response()
            },
        )
    };
    let (_e0, _e1) = tokio::join!(dial2(0, Some(64_000)), dial2(1, None));
    wait_until(|| server2.engine_ready()).await;
    let partial = info::loads(&server2.state, None).expect("GetLoads");
    let partial_caps: Vec<_> = partial
        .loads
        .iter()
        .map(|l| (l.dp_rank, l.max_total_num_tokens))
        .collect();
    assert_eq!(partial_caps, vec![(0, 64_000), (1, 0)]);
    let source2 = LoadFromState(Arc::downgrade(&server2.state));
    assert_eq!(
        LoadSource::load(&source2, Some(1))
            .expect("rank 1 record")
            .max_total_num_tokens,
        Some(0)
    );
    server2.stop(Duration::from_secs(5)).expect("clean stop");
}
