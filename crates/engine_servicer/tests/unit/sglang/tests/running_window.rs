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
    let mut config = config(dir.path(), &handshake, model);
    config.servicer.engine_count = 2;
    let server = SglangServicerServer::start(config).expect("servicer");
    let dial = |rank, max_num_seqs| {
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(rank),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: rank,
                max_num_seqs,
                ..default_ready_response()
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
