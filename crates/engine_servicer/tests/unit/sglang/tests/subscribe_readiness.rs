use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;

use super::*;
use crate::testing::{bound_publisher, relay_takes_the_first_two_batches};

/// `SubscribeKvEvents` and `GetLoads` stay unavailable during connect and warm-up.
#[tokio::test]
async fn subscribe_kv_events_and_get_loads_wait_for_connect_and_warm_up() {
    let (mut publisher, endpoint) = bound_publisher().await;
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
    relay_takes_the_first_two_batches(&mut publisher, &relay).await;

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

/// Disabled KV events still return `UNAVAILABLE` until the servicer is serving.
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

/// A dead engine link makes both `SubscribeKvEvents` modes and `GetLoads` unavailable.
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
