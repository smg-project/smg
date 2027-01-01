use smg_grpc_client::sglang_proto::sglang_scheduler_server::SglangScheduler;

use super::*;
use crate::load_stream::RankedLoads;

fn start_test_server(
    max_active: usize,
    processor: EncoderProcessor,
) -> (tempfile::TempDir, EncoderServer) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config();
    cfg.max_active = max_active;
    cfg.control_listen = "127.0.0.1:0".into();
    cfg.native_commands = format!("ipc://{}/commands.sock", dir.path().display());
    cfg.native_events = format!("ipc://{}/events.sock", dir.path().display());
    let server = EncoderServer::start(cfg, processor).unwrap();
    (dir, server)
}

fn insert_owner(runtime: &EncoderRuntime, req_id: &str, running: bool) {
    let (cancel, _) = watch::channel(false);
    let (result, _) = watch::channel(None);
    let owner = Arc::new(EncodeOwner {
        deadline: Instant::now() + Duration::from_secs(60),
        cancel,
        result,
        running: AtomicBool::new(running),
        queued_control_bytes: AtomicUsize::new(0),
    });
    runtime
        .owners
        .lock()
        .unwrap()
        .owners
        .insert(req_id.into(), owner);
}

#[test]
fn prepare_warmup_image_accepts_duration_max_without_panicking() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (_dir, server) = start_test_server(4, counting_compact_processor(calls.clone()));

    let (artifact, _memory) = server
        .prepare_warmup_image("data:image/png;base64,AA==".into(), Duration::MAX)
        .expect("Duration::MAX warmup must succeed without panicking");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(artifact.embedding_tokens, 4);

    server.stop(Duration::from_secs(2)).unwrap();
}

#[test]
fn encoder_load_and_rank_record_saturate_large_max_active() {
    let noop = || -> EncoderProcessor {
        Arc::new(|_, _, _| Box::pin(async { Err(Status::unimplemented("unused")) }))
    };

    // (i32::MAX as usize) + 1 wraps to i32::MIN under `as i32`, but fits in u32.
    let just_over_i32 = (i32::MAX as usize) + 1;
    let (_dir1, server1) = start_test_server(just_over_i32, noop());
    let service1 = EncoderService {
        runtime: server1.runtime.clone(),
    };
    assert_eq!(service1.load().max_running_requests, i32::MAX);
    assert_eq!(
        service1
            .rank_record(0)
            .expect("rank 0")
            .max_running_requests,
        (i32::MAX as u32) + 1
    );
    server1.stop(Duration::from_secs(2)).unwrap();

    // usize::MAX wraps to -1 under `as i32`; both load() and rank_record() must saturate.
    let (_dir2, server2) = start_test_server(usize::MAX, noop());
    let service2 = EncoderService {
        runtime: server2.runtime.clone(),
    };
    assert_eq!(service2.load().max_running_requests, i32::MAX);
    assert_eq!(
        service2
            .rank_record(0)
            .expect("rank 0")
            .max_running_requests,
        u32::MAX
    );
    server2.stop(Duration::from_secs(2)).unwrap();

    // 1 << 32 truncates to 0 under both `as i32` and `as u32` on 64-bit targets.
    #[cfg(target_pointer_width = "64")]
    {
        let (_dir3, server3) = start_test_server(1usize << 32, noop());
        let service3 = EncoderService {
            runtime: server3.runtime.clone(),
        };
        assert_eq!(service3.load().max_running_requests, i32::MAX);
        assert_eq!(
            service3
                .rank_record(0)
                .expect("rank 0")
                .max_running_requests,
            u32::MAX
        );
        server3.stop(Duration::from_secs(2)).unwrap();
    }

    // Distinct running/waiting counts flow accurately into both load() and rank_record().
    let (_dir4, server4) = start_test_server(4, noop());
    insert_owner(&server4.runtime, "run-1", true);
    insert_owner(&server4.runtime, "wait-1", false);
    insert_owner(&server4.runtime, "wait-2", false);
    let service4 = EncoderService {
        runtime: server4.runtime.clone(),
    };
    let load = service4.load();
    assert_eq!(load.num_running_reqs, 1);
    assert_eq!(load.num_waiting_reqs, 2);
    assert_eq!(load.num_total_reqs, 3);
    assert_eq!(load.max_running_requests, 4);
    let record = service4.rank_record(0).expect("rank 0");
    assert_eq!(record.running_requests, 1);
    assert_eq!(record.waiting_requests, 2);
    assert_eq!(record.max_running_requests, 4);
    server4.stop(Duration::from_secs(2)).unwrap();
}

#[tokio::test]
async fn encoder_get_loads_filters_by_dp_rank() {
    let (_dir, server) = start_test_server(
        4,
        Arc::new(|_, _, _| Box::pin(async { Err(Status::unimplemented("unused")) })),
    );
    insert_owner(&server.runtime, "run-1", true);
    insert_owner(&server.runtime, "wait-1", false);
    insert_owner(&server.runtime, "wait-2", false);
    let service = EncoderService {
        runtime: server.runtime.clone(),
    };

    for dp_rank in [None, Some(0)] {
        let resp = service
            .get_loads(Request::new(sg::GetLoadsRequest {
                dp_rank,
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(resp.dp_rank_count, 1, "dp_rank={dp_rank:?}");
        assert!(resp.dp_rank_count_verified, "dp_rank={dp_rank:?}");
        assert_eq!(resp.loads.len(), 1, "dp_rank={dp_rank:?}");
        assert_eq!(resp.loads[0].dp_rank, 0, "dp_rank={dp_rank:?}");
        assert_eq!(resp.loads[0].num_running_reqs, 1, "dp_rank={dp_rank:?}");
        assert_eq!(resp.loads[0].num_waiting_reqs, 2, "dp_rank={dp_rank:?}");
        assert_eq!(resp.loads[0].num_total_reqs, 3, "dp_rank={dp_rank:?}");
        assert_eq!(resp.loads[0].max_running_requests, 4, "dp_rank={dp_rank:?}");
        let agg = resp.aggregate.expect("aggregate");
        assert_eq!(agg.total_running_reqs, 1, "dp_rank={dp_rank:?}");
        assert_eq!(agg.total_waiting_reqs, 2, "dp_rank={dp_rank:?}");
        assert_eq!(agg.total_reqs, 3, "dp_rank={dp_rank:?}");
    }

    for dp_rank in [Some(1), Some(-1)] {
        let resp = service
            .get_loads(Request::new(sg::GetLoadsRequest {
                dp_rank,
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(resp.dp_rank_count, 0, "dp_rank={dp_rank:?}");
        assert!(!resp.dp_rank_count_verified, "dp_rank={dp_rank:?}");
        assert!(resp.loads.is_empty(), "dp_rank={dp_rank:?}");
        assert_eq!(
            resp.aggregate,
            Some(sg::AggregateMetrics::default()),
            "dp_rank={dp_rank:?}"
        );
    }

    server.stop(Duration::from_secs(2)).unwrap();
}
