use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;
use omq_tokio::{Options, Socket, SocketType};

use super::*;
use crate::testing::{bound_publisher, relay_takes_the_first_two_batches};

#[tokio::test]
async fn subscribe_kv_events_and_get_loads_wait_for_connect_and_warm_up() {
    let (publisher, endpoint) = bound_publisher().await;
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.kv_events_endpoint = endpoint;
    model.kv_events_topic = "kv".to_string();
    let server = SglangServicerServer::start(config(dir.path(), &handshake, model))
        .expect("servicer starts");
    server.set_ready(false);
    let mut client = SglangSchedulerClient::new(grpc_channel(server.address()).await);

    for loads_only in [false, true] {
        let status = client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only,
                ..Default::default()
            })
            .await
            .expect_err("SubscribeKvEvents must be unavailable while connecting");
        assert_eq!(status.code(), Code::Unavailable, "loads_only={loads_only}");
        assert_eq!(
            status.message(),
            "engine is still connecting",
            "loads_only={loads_only}"
        );
    }
    let loads_connecting = client
        .get_loads(sg::GetLoadsRequest::default())
        .await
        .expect_err("GetLoads must be unavailable while connecting");
    assert_eq!(loads_connecting.code(), Code::Unavailable);
    assert_eq!(loads_connecting.message(), "engine is still connecting");

    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        sglang_ready_response(),
    )
    .await
    .expect("engine handshake");
    wait_until(|| server.engine_ready()).await;
    wait_until(|| server.kv_relay_subscribed()).await;

    let relay = server
        .state
        .shared
        .kv_relay()
        .expect("relay stays active during warm-up");
    relay_takes_the_first_two_batches(&publisher, &relay).await;

    for loads_only in [false, true] {
        let status = client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only,
                ..Default::default()
            })
            .await
            .expect_err("SubscribeKvEvents must be unavailable while warming up");
        assert_eq!(status.code(), Code::Unavailable, "loads_only={loads_only}");
        assert_eq!(
            status.message(),
            "servicer is warming up",
            "loads_only={loads_only}"
        );
    }
    let loads_warming = client
        .get_loads(sg::GetLoadsRequest::default())
        .await
        .expect_err("GetLoads must be unavailable while warming up");
    assert_eq!(loads_warming.code(), Code::Unavailable);
    assert_eq!(loads_warming.message(), "servicer is warming up");

    server.set_ready(true);

    let mut events = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect("SubscribeKvEvents serves after warm-up")
        .into_inner();
    for expected in [0, 1] {
        let batch = next_batch(&mut events).await;
        assert_eq!(batch.sequence_number, expected);
    }
    drop(events);

    let mut load_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only serves after warm-up")
        .into_inner();
    let record = next_batch(&mut load_stream).await;
    assert!(record.load.as_ref().is_some_and(|load| load.load_only));
    drop(load_stream);

    let loads = client
        .get_loads(sg::GetLoadsRequest::default())
        .await
        .expect("GetLoads serves after warm-up")
        .into_inner();
    assert_eq!(loads.dp_rank_count, 1);

    server.set_serving(false);
    for loads_only in [false, true] {
        let status = client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only,
                ..Default::default()
            })
            .await
            .expect_err("SubscribeKvEvents must be unavailable while draining");
        assert_eq!(status.code(), Code::Unavailable, "loads_only={loads_only}");
        assert_eq!(
            status.message(),
            "servicer is draining",
            "loads_only={loads_only}"
        );
    }
    let draining_loads = client
        .get_loads(sg::GetLoadsRequest::default())
        .await
        .expect("GetLoads stays readable while draining")
        .into_inner();
    assert_eq!(draining_loads.dp_rank_count, 1);

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn disabled_kv_events_wait_for_serving_before_unimplemented_or_loads() {
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let server = SglangServicerServer::start(config(dir.path(), &handshake, model_info()))
        .expect("servicer starts");
    server.set_ready(false);
    let mut client = SglangSchedulerClient::new(grpc_channel(server.address()).await);

    for loads_only in [false, true] {
        let status = client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only,
                ..Default::default()
            })
            .await
            .expect_err("unavailable before connect");
        assert_eq!(status.code(), Code::Unavailable, "loads_only={loads_only}");
    }

    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        sglang_ready_response(),
    )
    .await
    .expect("engine handshake");
    wait_until(|| server.engine_ready()).await;

    for loads_only in [false, true] {
        let status = client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only,
                ..Default::default()
            })
            .await
            .expect_err("unavailable while warming up");
        assert_eq!(status.code(), Code::Unavailable, "loads_only={loads_only}");
        assert_eq!(status.message(), "servicer is warming up");
    }

    server.set_ready(true);

    let events = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("unimplemented once serving with no publisher");
    assert_eq!(events.code(), Code::Unimplemented);

    let mut loads = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only serves once ready even without a publisher")
        .into_inner();
    let record = next_batch(&mut loads).await;
    assert!(record.load.as_ref().is_some_and(|load| load.load_only));
    drop(loads);

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn dead_engine_link_makes_subscribe_kv_events_and_get_loads_unavailable() {
    let (_publisher, endpoint) = bound_publisher().await;
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.kv_events_endpoint = endpoint;
    model.kv_events_topic = "kv".to_string();
    let server = SglangServicerServer::start(config(dir.path(), &handshake, model))
        .expect("servicer starts");
    let mut client = SglangSchedulerClient::new(grpc_channel(server.address()).await);

    let mut engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        sglang_ready_response(),
    )
    .await
    .expect("engine handshake");
    wait_until(|| server.engine_ready()).await;
    wait_until(|| server.kv_relay_subscribed()).await;

    client
        .get_loads(sg::GetLoadsRequest::default())
        .await
        .expect("GetLoads serves while engine is alive");

    engine
        .send_output(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
        .await
        .expect("send dead sentinel");
    wait_until(|| {
        !server
            .state
            .shared
            .engine()
            .expect("engine link stays set after death")
            .is_alive()
    })
    .await;

    for loads_only in [false, true] {
        let status = client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only,
                ..Default::default()
            })
            .await
            .expect_err("SubscribeKvEvents must be unavailable when engine is not alive");
        assert_eq!(status.code(), Code::Unavailable, "loads_only={loads_only}");
        assert_eq!(
            status.message(),
            "engine is not alive",
            "loads_only={loads_only}"
        );
    }
    let loads_dead = client
        .get_loads(sg::GetLoadsRequest::default())
        .await
        .expect_err("GetLoads must be unavailable when engine is not alive");
    assert_eq!(loads_dead.code(), Code::Unavailable);
    assert_eq!(loads_dead.message(), "engine is not alive");

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn open_subscribe_kv_events_streams_terminate_on_terminal_engine_disconnect() {
    use crate::kv_events::RankLoads;

    let (_publisher, endpoint) = bound_publisher().await;
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.kv_events_endpoint = endpoint;
    model.kv_events_topic = "kv".to_string();
    let server = SglangServicerServer::start(config(dir.path(), &handshake, model))
        .expect("servicer starts");
    let mut client = SglangSchedulerClient::new(grpc_channel(server.address()).await);

    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        sglang_ready_response(),
    )
    .await
    .expect("engine handshake");
    wait_until(|| server.engine_ready()).await;
    wait_until(|| server.kv_relay_subscribed()).await;
    let (mut engine_in, mut engine_out) = engine.split();

    let mut gen = client
        .generate(generate_request("dead-load", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut engine_in).await;
    send(
        &mut engine_out,
        &batch("dead-load", vec![10], 1, None, Some((3, 2, 400, 1000))),
    )
    .await;
    chunk(gen.message().bounded().await.unwrap().unwrap());

    let mut loads_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only subscribes")
        .into_inner();
    let mut events_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: false,
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .await
        .expect("kv events subscribes")
        .into_inner();

    let initial_load = next_batch(&mut loads_stream).await;
    assert_eq!(
        initial_load
            .load
            .as_ref()
            .map(|l| (l.running_requests, l.waiting_requests)),
        Some((3, 2))
    );
    let initial_event_load = next_batch(&mut events_stream).await;
    assert_eq!(
        initial_event_load
            .load
            .as_ref()
            .map(|l| (l.running_requests, l.waiting_requests)),
        Some((3, 2))
    );

    let live_beat = next_batch(&mut loads_stream).await;
    assert!(live_beat.load.as_ref().is_some_and(|l| l.load_only));
    let live_event_beat = next_batch(&mut events_stream).await;
    assert!(live_event_beat.load.as_ref().is_some_and(|l| l.load_only));

    engine_out
        .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
        .await
        .expect("send dead sentinel");
    wait_until(|| {
        !server
            .state
            .shared
            .engine()
            .expect("engine link stays set after death")
            .is_alive()
    })
    .await;

    for (label, stream) in [
        ("loads_only", &mut loads_stream),
        ("kv_events", &mut events_stream),
    ] {
        let next = tokio::time::timeout(Duration::from_secs(3), stream.message())
            .await
            .unwrap_or_else(|_| panic!("{label} stream hung after terminal disconnect"));
        match next {
            Err(status) => {
                assert_eq!(status.code(), Code::Unavailable, "{label}: {status:?}");
                assert_eq!(status.message(), "engine is not alive", "{label}");
            }
            other => panic!("{label} stream must terminate with Unavailable, got {other:?}"),
        }
    }

    assert!(
        server.state.rank_load_with_status(Some(0)).is_none(),
        "dead engine must return no rank load or cold-rank placeholder"
    );

    drop(gen);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn open_subscribe_kv_events_streams_survive_drain_and_kv_publisher_rebind() {
    let (publisher, endpoint) = bound_publisher().await;
    let port = bound_port(&endpoint);
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.kv_events_endpoint = endpoint;
    model.kv_events_topic = "kv".to_string();
    let server = SglangServicerServer::start(config(dir.path(), &handshake, model))
        .expect("servicer starts");
    let mut client = SglangSchedulerClient::new(grpc_channel(server.address()).await);

    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        sglang_ready_response(),
    )
    .await
    .expect("engine handshake");
    wait_until(|| server.engine_ready()).await;
    wait_until(|| server.kv_relay_subscribed()).await;

    let mut loads_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only subscribes")
        .into_inner();
    let mut events_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: false,
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .await
        .expect("kv events subscribes")
        .into_inner();

    let _ = next_batch(&mut loads_stream).await;
    let _ = next_batch(&mut events_stream).await;

    server.set_serving(false);
    let drain_loads_beat = next_batch(&mut loads_stream).await;
    assert!(drain_loads_beat.load.as_ref().is_some_and(|l| l.load_only));
    let drain_events_beat = next_batch(&mut events_stream).await;
    assert!(drain_events_beat.load.as_ref().is_some_and(|l| l.load_only));

    publisher.close().await.expect("the publisher closes");
    let rebound = Socket::new(SocketType::Pub, Options::default());
    rebound
        .bind(&format!("tcp://127.0.0.1:{port}"))
        .await
        .expect("rebind kv publisher");
    let rebind_events_beat = next_batch(&mut events_stream).await;
    assert!(rebind_events_beat
        .load
        .as_ref()
        .is_some_and(|l| l.load_only));
    rebound.close().await.expect("the publisher closes");

    drop((loads_stream, events_stream));
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn get_loads_returns_unavailable_when_engine_disconnects_mid_collection() {
    let dir = tempfile::tempdir().expect("servicer directory");
    let handshake = handshake_address(dir.path());
    let server = SglangServicerServer::start(config(dir.path(), &handshake, model_info()))
        .expect("servicer starts");
    let mut client = SglangSchedulerClient::new(grpc_channel(server.address()).await);

    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        sglang_ready_response(),
    )
    .await
    .expect("engine handshake");
    wait_until(|| server.engine_ready()).await;
    let (mut engine_in, mut engine_out) = engine.split();

    let mut gen = client
        .generate(generate_request("sglang-mid-loads", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut engine_in).await;
    send(
        &mut engine_out,
        &batch(
            "sglang-mid-loads",
            vec![10],
            1,
            None,
            Some((3, 2, 400, 1000)),
        ),
    )
    .await;
    chunk(gen.message().bounded().await.unwrap().unwrap());

    let state = Arc::clone(&server.state);
    let err = crate::testing::get_loads_across_disconnect(
        move || info::loads(&state, None),
        || async {
            engine_out
                .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
                .await
                .expect("send dead sentinel");
            wait_until(|| !server.state.shared.engine().expect("engine set").is_alive()).await;
        },
    )
    .await
    .expect_err("mid-GetLoads disconnect must return Unavailable instead of placeholders");
    assert_eq!(err.code(), Code::Unavailable);
    assert_eq!(err.message(), "engine is not alive");

    drop(gen);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}
