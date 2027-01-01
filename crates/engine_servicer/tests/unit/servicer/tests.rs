use std::sync::{atomic::AtomicUsize, mpsc};

use smg_grpc_client::common_proto::EngineLoad;
use tokio::sync::watch;

use super::*;
use crate::{metrics::Identity, record_error};

fn shared() -> Shared {
    let metrics = ServicerMetrics::new(
        &Identity {
            model: "m".to_string(),
            wire: "test",
            ranks: 1,
            max_model_len: 8,
            matches_string_stops: false,
            processes_media: false,
            reports_cache_hits: false,
            serves_realtime: false,
        },
        false,
    )
    .expect("metrics without a listener");
    Shared::new(None, metrics, None, None)
}

#[test]
fn the_handshake_readers_fall_back_to_the_launcher_before_the_engine_is_up() {
    let shared = shared();
    assert!(shared.ready().is_none());
    assert_eq!(shared.kv_capacity_tokens(), 0);
    assert_eq!(shared.running_window(64), 64);
    assert_eq!(shared.running_window(0), 0);
    assert_eq!(shared.engine_version("0.5.1", "wire-"), "0.5.1");
    assert_eq!(shared.engine_version("", "wire-"), "unknown");
    assert_eq!(shared.rank_count(4), 4);
    assert_eq!(shared.rank_count(0), 1);
    assert_eq!(shared.rank_count(-2), 1);
}

#[tokio::test]
async fn the_stop_waits_only_for_a_handshake_endpoint_of_its_own() {
    use std::os::unix::net::UnixListener;

    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("handshake");
    let address = format!("ipc://{}", path.display());
    assert_eq!(
        own_handshake_endpoint(&address).await,
        Some(path.display().to_string())
    );

    std::fs::write(&path, b"").expect("an earlier process's file");
    assert_eq!(own_handshake_endpoint(&address).await, None);
    assert_eq!(own_handshake_endpoint("tcp://127.0.0.1:5555").await, None);

    std::fs::remove_file(&path).expect("the file goes");
    let listener = UnixListener::bind(&path).expect("a listener");
    assert_eq!(
        own_handshake_endpoint(&address).await,
        None,
        "a socket a listener answers at is a live process's"
    );
    drop(listener);
    // The bind sequence sweeps a leftover on Linux alone.
    let swept = cfg!(target_os = "linux").then(|| path.display().to_string());
    assert_eq!(
        own_handshake_endpoint(&address).await,
        swept,
        "a leftover socket reads as free where the bind sequence sweeps it"
    );
}

#[test]
fn the_two_switches_differ_in_admission() {
    let shared = shared();
    assert!(shared.registry.is_accepting());
    assert!(!shared.is_serving(), "no engine link yet");
    assert_eq!(shared.health_message("healthy"), "Engine is starting");
    assert_eq!(shared.snapshot().state, Some(ServicerState::Starting));

    shared.set_ready(false);
    assert!(
        shared.registry.is_accepting(),
        "readiness held: a hold is not a drain"
    );
    assert_eq!(shared.health_message("healthy"), "Warming up");
    let refused = shared
        .registry
        .register("chatcmpl-1")
        .err()
        .expect("a foreign request is refused while readiness is held");
    assert_eq!(refused.message(), "servicer is warming up");
    let (own, _cancel) = shared
        .registry
        .register("smg-warmup-1")
        .expect("the warm-up's own request is admitted");
    drop(own);

    shared.set_serving(false);
    assert!(!shared.registry.is_accepting(), "a drain closes admission");
    assert_eq!(shared.health_message("healthy"), "Draining");
    assert_eq!(shared.snapshot().state, Some(ServicerState::Draining));

    shared.set_serving(true);
    assert!(shared.registry.is_accepting());
    assert_eq!(shared.health_message("healthy"), "Engine is starting");
    assert_eq!(
        shared
            .registry
            .register("chatcmpl-2")
            .err()
            .expect("lifting the drain does not lift the readiness hold")
            .message(),
        "servicer is warming up"
    );

    shared.set_ready(true);
    let (foreign, _cancel) = shared
        .registry
        .register("chatcmpl-2")
        .expect("the release admits every request again");
    drop(foreign);
}

#[test]
fn the_engine_error_reads_the_link() {
    let shared = shared();
    assert!(!shared.engine_ready());
    let status = shared.engine().err().expect("no client yet");
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(status.message(), "engine is still connecting");

    shared.engine.fail("refused".to_string());
    let status = shared.engine().err().expect("still no client");
    assert_eq!(status.message(), "engine connection failed: refused");
    assert_eq!(
        shared
            .serving_engine()
            .err()
            .expect("no serving client")
            .message(),
        "engine connection failed: refused"
    );
    assert_eq!(
        shared
            .loads_engine()
            .err()
            .expect("no loads client")
            .message(),
        "engine connection failed: refused"
    );
    assert_eq!(shared.health_message("healthy"), "Engine connection failed");
    assert_eq!(shared.snapshot().state, Some(ServicerState::EngineDown));
}

struct TestState(Shared);

impl WireState for TestState {
    fn shared(&self) -> &Shared {
        &self.0
    }
}

impl RankLoads for TestState {
    fn rank_load_with_status(
        &self,
        _dp_rank: Option<i32>,
    ) -> Option<(EngineLoad, crate::load_report::Sample)> {
        None
    }

    fn engine_link(&self) -> &EngineLink {
        &self.0.engine
    }

    fn rank_count(&self) -> usize {
        1
    }
}

#[test]
fn the_start_hands_the_connect_the_configurations_inputs_once_bound() {
    let state = Arc::new(TestState(shared()));
    let mut config = ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "tcp://127.0.0.1:1");
    config.engine_count = 3;
    config.engine_startup_timeout = Duration::from_secs(7);
    config.engine_startup_ceiling = None;
    config.engine_silence_timeout = Duration::from_secs(11);
    config.engine_prefill_tokens_per_sec = 500;
    let (seen_tx, seen_rx) = mpsc::channel();
    let server = Server::start(
        "smg-test-servicer",
        config,
        "test.Service",
        "Test",
        &state,
        Routes::default(),
        move |inputs| async move {
            record_error(&inputs.last_error, "the test's connect failed".to_string());
            let _ = seen_tx.send((
                inputs.ipc_base_url,
                inputs.handshake_address,
                inputs.engine_count,
                inputs.startup_timeout,
                inputs.startup_ceiling,
                inputs.silence.window,
                inputs.silence.prefill_tokens_per_sec,
                std::thread::current().name().map(str::to_string),
            ));
        },
    )
    .expect("the server starts");
    let (ipc, handshake, engines, timeout, ceiling, window, rate, thread) = seen_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the connect ran");
    assert_eq!(ipc, "ipc:///tmp/engine");
    assert_eq!(handshake, "tcp://127.0.0.1:1");
    assert_eq!(engines, 3);
    assert_eq!(timeout, Duration::from_secs(7));
    assert_eq!(ceiling, None);
    assert_eq!(window, Duration::from_secs(11));
    assert_eq!(rate, 500);
    assert_eq!(
        thread.as_deref(),
        Some("smg-servicer-rt"),
        "the server runtime"
    );
    assert!(server.running());
    assert_eq!(
        server
            .last_error()
            .expect("the slot is readable")
            .as_deref(),
        Some("the test's connect failed")
    );
    server
        .stop(&state.0, Duration::from_secs(5))
        .expect("the server stops");
}

#[tokio::test]
async fn health_reporter_emits_stable_per_instance_id_metadata() {
    use smg_grpc_client::INSTANCE_ID_METADATA_KEY;
    use tonic::Request;
    use tonic_health::pb::{health_server::Health, HealthCheckRequest};

    let a = HealthReporter::new(&[""], Arc::new(|| true));
    let b = HealthReporter::new(&[""], Arc::new(|| true));
    let id_of = |res: tonic::Response<tonic_health::pb::HealthCheckResponse>| {
        res.metadata()
            .get(INSTANCE_ID_METADATA_KEY)
            .expect("smg-instance-id metadata present")
            .to_str()
            .expect("ascii instance id")
            .to_owned()
    };
    let a1 = id_of(
        a.check(Request::new(HealthCheckRequest {
            service: String::new(),
        }))
        .await
        .expect("health check a1"),
    );
    let a2 = id_of(
        a.check(Request::new(HealthCheckRequest {
            service: String::new(),
        }))
        .await
        .expect("health check a2"),
    );
    let b1 = id_of(
        b.check(Request::new(HealthCheckRequest {
            service: String::new(),
        }))
        .await
        .expect("health check b1"),
    );
    assert!(!a1.is_empty());
    assert_eq!(a1, a2, "same HealthReporter must emit a stable id");
    assert_ne!(a1, b1, "distinct HealthReporters must emit distinct ids");
}

#[tokio::test]
async fn a_channel_probe_reads_the_id_the_served_health_check_sends() {
    use tonic::Request;
    use tonic_health::pb::{health_server::Health, HealthCheckRequest};

    let reporter = HealthReporter::new(&[""], Arc::new(|| true));
    let sent = reporter
        .check(Request::new(HealthCheckRequest {
            service: String::new(),
        }))
        .await
        .expect("a health answer")
        .metadata()
        .get(smg_grpc_client::INSTANCE_ID_METADATA_KEY)
        .expect("the instance id")
        .to_str()
        .expect("an ASCII id")
        .to_owned();
    assert_eq!(sent.len(), 32, "{sent}");
    assert!(
        sent.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "{sent}"
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a listener");
    let addr = listener.local_addr().expect("its address");
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let server = tokio::spawn(
        transport::Server::builder()
            .add_service(HealthServer::new(reporter))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let channel = smg_grpc_client::connect_channel(&format!("grpc://{addr}"))
        .await
        .expect("a channel");
    let probed = channel.probe_instance_id().await.expect("a probe");
    assert_eq!(probed.as_deref(), Some(sent.as_str()));
    server.abort();
}

fn shared_with_relay(relay: Option<Arc<KvEventRelay>>) -> Shared {
    let metrics = ServicerMetrics::new(
        &Identity {
            model: "m".to_string(),
            wire: "test",
            ranks: 1,
            max_model_len: 8,
            matches_string_stops: false,
            processes_media: false,
            reports_cache_hits: false,
            serves_realtime: false,
        },
        false,
    )
    .expect("metrics without a listener");
    Shared::new(relay, metrics, None, None)
}

#[test]
fn store_kv_relay_replaces_previous_and_rejects_already_bound_relay() {
    use crate::kv_events::LoadSample;

    struct StubLoadSource;
    impl LoadSource for StubLoadSource {
        fn load(&self, _dp_rank: Option<i32>) -> Option<EngineLoad> {
            None
        }
    }

    let unmeasured = LoadSample::unmeasured(EngineLoad {
        running_requests: 2,
        dp_rank_count: Some(3),
        ..Default::default()
    });
    assert_eq!(unmeasured.record.dp_rank_count, Some(0));
    assert_eq!(unmeasured.record.running_requests, 2);
    assert!(unmeasured.sampled_at.is_none());
    assert!(unmeasured.measured_at.is_none());

    let state = shared();
    let cfg = || crate::kv_events::RelayConfig::for_publisher("ipc:///tmp/unused", None, "kv", 1);
    let first = KvEventRelay::new(cfg());
    let second = KvEventRelay::new(cfg());
    assert!(state
        .store_kv_relay(Arc::clone(&first))
        .expect("store first")
        .is_none());
    assert!(Arc::ptr_eq(&state.kv_relay().expect("first"), &first));
    let replaced = state
        .store_kv_relay(Arc::clone(&second))
        .expect("store second")
        .expect("replaced first");
    assert!(Arc::ptr_eq(&replaced, &first));
    assert!(Arc::ptr_eq(&state.kv_relay().expect("second"), &second));

    let bound_shared = shared();
    bound_shared.set_kv_load_source(Arc::new(StubLoadSource));
    let third = KvEventRelay::new(cfg());
    assert!(bound_shared
        .store_kv_relay(Arc::clone(&third))
        .expect("store unbound relay")
        .is_none());
    assert!(Arc::ptr_eq(
        &bound_shared.kv_relay().expect("third"),
        &third
    ));
    assert!(matches!(
        bound_shared.store_kv_relay(Arc::clone(&third)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &bound_shared.kv_relay().expect("unchanged"),
        &third
    ));

    let other_shared = shared();
    other_shared.set_kv_load_source(Arc::new(StubLoadSource));
    assert!(matches!(
        other_shared.store_kv_relay(Arc::clone(&third)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(other_shared.kv_relay().is_none());
    assert!(matches!(
        other_shared.store_kv_relay(Arc::clone(&replaced)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(other_shared.kv_relay().is_none());
}

struct CountingLoadSource {
    loads: Arc<AtomicUsize>,
    progress: Arc<AtomicUsize>,
    closed: watch::Sender<bool>,
}

impl LoadSource for CountingLoadSource {
    fn load(&self, _dp_rank: Option<i32>) -> Option<EngineLoad> {
        self.loads.fetch_add(1, Ordering::AcqRel);
        Some(EngineLoad {
            running_requests: 3,
            ..Default::default()
        })
    }

    fn engine_closed(&self) -> Option<watch::Receiver<bool>> {
        Some(self.closed.subscribe())
    }

    fn note_engine_progress(&self) {
        self.progress.fetch_add(1, Ordering::AcqRel);
    }
}

fn kv_test_frame(seq: u64) -> zeromq::ZmqMessage {
    let events = vec![serde_json::json!({
        "type": "BlockStored",
        "block_hashes": [i64::try_from(seq + 1).expect("hash")],
        "parent_block_hash": null,
        "token_ids": [1u32, 2, 3, 4],
        "block_size": 4,
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    })];
    let body =
        rmp_serde::to_vec_named(&serde_json::json!([1_700_000_000.0, events, 0])).expect("encode");
    let mut msg = zeromq::ZmqMessage::from(b"kv".to_vec());
    msg.push_back(seq.to_be_bytes().to_vec().into());
    msg.push_back(body.into());
    msg
}

#[tokio::test]
async fn store_kv_relay_revokes_replaced_relay_load_source_and_progress() {
    use smg_grpc_client::common_proto::SubscribeKvEventsRequest;
    use zeromq::{prelude::*, PubSocket};

    let dir = tempfile::tempdir().expect("tempdir");
    let old_endpoint = format!("ipc://{}", dir.path().join("old.ipc").display());
    let mut old_pub = PubSocket::new();
    tokio::time::timeout(Duration::from_secs(5), old_pub.bind(&old_endpoint))
        .await
        .expect("bind timeout")
        .expect("bind old pub");

    let loads = Arc::new(AtomicUsize::new(0));
    let progress = Arc::new(AtomicUsize::new(0));
    let (closed_tx, _) = watch::channel(false);
    let source = Arc::new(CountingLoadSource {
        loads: Arc::clone(&loads),
        progress: Arc::clone(&progress),
        closed: closed_tx.clone(),
    });
    let state = shared();
    state.set_kv_load_source(source);

    let old_relay = KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
        &old_endpoint,
        None,
        "kv",
        1,
    ));
    assert!(state
        .store_kv_relay(Arc::clone(&old_relay))
        .expect("install old relay")
        .is_none());
    old_relay.start();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !old_relay.subscribed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("old relay subscribed");

    let mut sub = old_relay
        .subscribe(SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            ..Default::default()
        })
        .expect("subscribe old relay");
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut attempt = 0u32;
        while old_relay.counts().relayed < 1 {
            if attempt.is_multiple_of(64) {
                old_pub.send(kv_test_frame(0)).await.expect("publish seq 0");
            }
            attempt = attempt.wrapping_add(1);
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("seq 0 relayed");
    let first = tokio::time::timeout(Duration::from_secs(5), sub.next())
        .await
        .expect("first batch timeout")
        .expect("first batch item")
        .expect("first batch ok");
    assert_eq!(first.sequence_number, 0);
    assert!(first.load.is_some());
    assert_eq!(
        old_relay
            .load_for_test(None)
            .expect("load before swap")
            .running_requests,
        3
    );
    assert!(progress.load(Ordering::Acquire) >= 1);
    assert!(loads.load(Ordering::Acquire) >= 1);

    let new_endpoint = format!("ipc://{}", dir.path().join("new.ipc").display());
    let new_relay = KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
        &new_endpoint,
        None,
        "kv",
        1,
    ));
    let replaced = state
        .store_kv_relay(Arc::clone(&new_relay))
        .expect("swap relay")
        .expect("returned old relay");
    assert!(Arc::ptr_eq(&replaced, &old_relay));

    let progress_before = progress.load(Ordering::Acquire);
    let loads_before = loads.load(Ordering::Acquire);
    assert!(old_relay.load_for_test(None).is_none());

    tokio::time::timeout(Duration::from_secs(5), async {
        old_pub.send(kv_test_frame(1)).await.expect("publish seq 1");
        while old_relay.counts().relayed < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("seq 1 relayed");
    let second = tokio::time::timeout(Duration::from_secs(5), sub.next())
        .await
        .expect("second batch timeout")
        .expect("second batch item")
        .expect("second batch ok");
    assert_eq!(second.sequence_number, 1);
    assert!(second.load.is_none());
    assert_eq!(progress.load(Ordering::Acquire), progress_before);
    assert_eq!(loads.load(Ordering::Acquire), loads_before);

    closed_tx.send_replace(true);
    assert!(old_relay
        .subscribe(SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            ..Default::default()
        })
        .is_ok());
    assert_eq!(
        new_relay
            .subscribe(SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: false,
                ..Default::default()
            })
            .err()
            .expect("active replacement relay must observe engine_closed")
            .code(),
        tonic::Code::Unavailable
    );

    let other = shared();
    other.set_kv_load_source(Arc::new(CountingLoadSource {
        loads: Arc::new(AtomicUsize::new(0)),
        progress: Arc::new(AtomicUsize::new(0)),
        closed: watch::channel(false).0,
    }));
    assert!(matches!(
        other.store_kv_relay(Arc::clone(&replaced)),
        Err(ServicerError::InvalidConfig(_))
    ));
}

#[tokio::test]
async fn disable_kv_relay_revokes_outgoing_relay_load_source_and_blocks_rebind() {
    use smg_grpc_client::common_proto::SubscribeKvEventsRequest;
    use zeromq::{prelude::*, PubSocket};

    let dir = tempfile::tempdir().expect("tempdir");
    let endpoint = format!("ipc://{}", dir.path().join("boot.ipc").display());
    let mut pub_socket = PubSocket::new();
    tokio::time::timeout(Duration::from_secs(5), pub_socket.bind(&endpoint))
        .await
        .expect("bind timeout")
        .expect("bind boot pub");

    let boot_relay = KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
        &endpoint, None, "kv", 1,
    ));
    let loads = Arc::new(AtomicUsize::new(0));
    let progress = Arc::new(AtomicUsize::new(0));
    let (closed_tx, _) = watch::channel(false);
    let state = shared_with_relay(Some(Arc::clone(&boot_relay)));
    state.set_kv_load_source(Arc::new(CountingLoadSource {
        loads: Arc::clone(&loads),
        progress: Arc::clone(&progress),
        closed: closed_tx.clone(),
    }));
    boot_relay.start();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !boot_relay.subscribed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("boot relay subscribed");

    let mut sub = boot_relay
        .subscribe(SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            ..Default::default()
        })
        .expect("subscribe boot relay");
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut attempt = 0u32;
        while boot_relay.counts().relayed < 1 {
            if attempt.is_multiple_of(64) {
                pub_socket
                    .send(kv_test_frame(0))
                    .await
                    .expect("publish seq 0");
            }
            attempt = attempt.wrapping_add(1);
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("seq 0 relayed");
    let first = tokio::time::timeout(Duration::from_secs(5), sub.next())
        .await
        .expect("first batch timeout")
        .expect("first batch item")
        .expect("first batch ok");
    assert_eq!(first.sequence_number, 0);
    assert!(first.load.is_some());
    assert_eq!(
        boot_relay
            .load_for_test(None)
            .expect("load before disable")
            .running_requests,
        3
    );
    assert!(progress.load(Ordering::Acquire) >= 1);
    assert!(loads.load(Ordering::Acquire) >= 1);

    state.disable_kv_relay();
    assert!(state.kv_relay().is_none());
    assert!(state.kv_relay_subscribed());
    assert!(boot_relay.load_for_test(None).is_none());

    let progress_before = progress.load(Ordering::Acquire);
    let loads_before = loads.load(Ordering::Acquire);
    tokio::time::timeout(Duration::from_secs(5), async {
        pub_socket
            .send(kv_test_frame(1))
            .await
            .expect("publish seq 1");
        while boot_relay.counts().relayed < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("seq 1 relayed");
    let second = tokio::time::timeout(Duration::from_secs(5), sub.next())
        .await
        .expect("second batch timeout")
        .expect("second batch item")
        .expect("second batch ok");
    assert_eq!(second.sequence_number, 1);
    assert!(second.load.is_none());
    assert_eq!(progress.load(Ordering::Acquire), progress_before);
    assert_eq!(loads.load(Ordering::Acquire), loads_before);

    closed_tx.send_replace(true);
    assert!(boot_relay
        .subscribe(SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            ..Default::default()
        })
        .is_ok());

    let unbound_boot = KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    let unbound_state = shared_with_relay(Some(Arc::clone(&unbound_boot)));
    unbound_state.disable_kv_relay();
    assert!(unbound_state.kv_relay().is_none());

    let other = shared();
    other.set_kv_load_source(Arc::new(CountingLoadSource {
        loads: Arc::new(AtomicUsize::new(0)),
        progress: Arc::new(AtomicUsize::new(0)),
        closed: watch::channel(false).0,
    }));
    assert!(matches!(
        other.store_kv_relay(Arc::clone(&boot_relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(matches!(
        other.store_kv_relay(Arc::clone(&unbound_boot)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(other.kv_relay().is_none());
}

#[tokio::test(start_paused = true)]
async fn await_handshake_release_waits_for_endpoint_removal_up_to_bound() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("handshake");
    let path_str = path.display().to_string();
    std::fs::write(&path, b"").expect("create endpoint file");

    let remove_path = path.clone();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let remover = tokio::spawn(async move {
        tokio::task::yield_now().await;
        std::fs::remove_file(&remove_path).expect("remove endpoint file");
    });
    let started = tokio::time::Instant::now();
    assert!(await_handshake_release(&path_str, HANDSHAKE_RELEASE_BOUND).await);
    assert_eq!(started.elapsed(), Duration::ZERO);
    assert!(std::fs::metadata(&path).is_err());
    remover.await.expect("remover join");

    std::fs::write(&path, b"").expect("recreate persistent file");
    let started = tokio::time::Instant::now();
    assert!(!await_handshake_release(&path_str, Duration::from_millis(20)).await);
    assert_eq!(started.elapsed(), Duration::from_millis(20));

    let started = tokio::time::Instant::now();
    let released = tokio::time::timeout(
        Duration::from_secs(1),
        await_handshake_release(&path_str, Duration::from_millis(15)),
    )
    .await
    .expect("must return once deadline passes");
    assert!(!released);
    assert!(started.elapsed() >= Duration::from_millis(15));
    assert!(std::fs::metadata(&path).is_ok());
}

#[tokio::test]
async fn nodelay_incoming_enables_tcp_nodelay_on_accepted_connections() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let addr = listener.local_addr().expect("listener local addr");
    let mut incoming = std::pin::pin!(nodelay_incoming(listener));

    let _client = TcpStream::connect(addr)
        .await
        .expect("connect loopback client");
    let server_stream = tokio::time::timeout(Duration::from_secs(2), incoming.next())
        .await
        .expect("accept loopback client within timeout")
        .expect("incoming yields accepted stream")
        .expect("accept succeeds");
    assert!(
        server_stream.nodelay().expect("read TCP_NODELAY"),
        "accepted servicer connections must enable TCP_NODELAY"
    );
}

#[test]
fn extend_subscribe_buf_bounds_16k_chunked_8mib_frame_without_doubling_past_frame_len() {
    let frame_len = 5 + 1 + 4 + 8 * 1024 * 1024; // 8,388,618 bytes
    let chunk = vec![0u8; 16 * 1024];
    let mut buf = Vec::new();
    let mut total_alloc = 0usize;
    let mut prev_cap = 0usize;
    let mut remaining = frame_len;
    while remaining > 0 {
        let take = remaining.min(chunk.len());
        let known = (buf.len() >= 5).then_some(frame_len);
        extend_subscribe_buf(&mut buf, &chunk[..take], known);
        if buf.capacity() != prev_cap {
            total_alloc += buf.capacity();
            prev_cap = buf.capacity();
        }
        remaining -= take;
    }
    assert_eq!(buf.len(), frame_len);
    assert_eq!(buf.capacity(), frame_len);
    assert!(
        total_alloc <= 12 * 1024 * 1024,
        "16 KiB chunked 8 MiB frame allocated {total_alloc} B (must avoid 8->16 MiB doubling)"
    );

    // Exact capacity fit (`needed == capacity`) must not reallocate.
    let mut exact = Vec::with_capacity(32);
    exact.extend_from_slice(&[0u8; 16]);
    let ptr_before = exact.as_ptr();
    extend_subscribe_buf(&mut exact, &[1u8; 16], Some(1024));
    assert_eq!(exact.len(), 32);
    assert_eq!(exact.capacity(), 32);
    assert_eq!(exact.as_ptr(), ptr_before);

    // Growth when `needed > capacity` reserves `min(frame_len, needed * 8)` exactly.
    let mut grow = Vec::with_capacity(16);
    grow.extend_from_slice(&[0u8; 16]);
    extend_subscribe_buf(&mut grow, &[1u8; 16], Some(1024));
    assert_eq!(grow.len(), 32);
    assert_eq!(grow.capacity(), 256);

    // Trailing bytes past `frame_len` (`needed > frame_len`) still reserve `needed` safely.
    let mut with_tail = Vec::with_capacity(8);
    with_tail.extend_from_slice(&[0u8; 8]);
    extend_subscribe_buf(&mut with_tail, &[2u8; 24], Some(16));
    assert_eq!(with_tail.len(), 32);
    assert_eq!(with_tail.capacity(), 32);

    // Malicious 4 GiB header with 32 KiB sent stays bounded to 8x received bytes.
    let mut hostile = Vec::new();
    extend_subscribe_buf(&mut hostile, &chunk, None);
    extend_subscribe_buf(&mut hostile, &chunk, Some(4 * 1024 * 1024 * 1024));
    assert_eq!(hostile.capacity(), 32 * 1024 * 8);
}

#[tokio::test]
async fn mount_subscribe_kv_events_accepts_explicit_identity_encoding_on_shared_route() {
    use axum::http::StatusCode;
    use tonic::codegen::Service as _;

    use crate::{engine_link::EngineLink, load_report::Sample};

    struct DummyState(Shared);
    impl WireState for DummyState {
        fn shared(&self) -> &Shared {
            &self.0
        }
    }
    impl RankLoads for DummyState {
        fn rank_load_with_status(&self, _: Option<i32>) -> Option<(EngineLoad, Sample)> {
            None
        }

        fn engine_link(&self) -> &EngineLink {
            &self.0.engine
        }

        fn rank_count(&self) -> usize {
            1
        }
    }

    let state = shared();
    state.set_serving(true);
    state.disable_kv_relay();
    let state = Arc::new(DummyState(state));

    let fallback = axum::Router::new().route(
        "/vllm.grpc.engine.VllmEngine/{*rest}",
        axum::routing::post(|req: HttpRequest| async move {
            let bytes = axum::body::to_bytes(req.into_body(), 1024)
                .await
                .expect("fallback body");
            (StatusCode::IM_A_TEAPOT, bytes)
        }),
    );
    let app = mount_subscribe_kv_events(
        Routes::from(fallback),
        "vllm.grpc.engine.VllmEngine",
        state,
        "vLLM",
    )
    .into_axum_router();

    let send = |headers: &[(&str, &str)], frame: Vec<u8>| {
        let mut app = app.clone();
        let mut builder = axum::http::Request::builder()
            .method("POST")
            .uri("/vllm.grpc.engine.VllmEngine/SubscribeKvEvents")
            .header("content-type", "application/grpc");
        for &(k, v) in headers {
            builder = builder.header(k, v);
        }
        let req = builder.body(AxumBody::from(frame)).expect("request");
        async move {
            let Ok(()) = poll_fn(|cx| Service::<HttpRequest>::poll_ready(&mut app, cx)).await;
            app.call(req).await.unwrap_or_else(|e| match e {})
        }
    };

    // Uncompressed request without header and with explicit `grpc-encoding: identity` both hit
    // the shared SubscribeKvEventsMethod (returning gRPC UNAVAILABLE = 14 from serving_engine, not
    // fallback 418).
    for headers in [&[][..], &[("grpc-encoding", "identity")][..]] {
        let resp = send(headers, vec![0, 0, 0, 0, 0]).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("grpc-status")
                .and_then(|v| v.to_str().ok()),
            Some("14"),
            "headers {headers:?} must hit the shared KvEventCodec route"
        );
    }

    // Compressed encoding, duplicate identity+gzip headers, or compressed frame flag byte must
    // forward to the fallback router (418).
    for (headers, frame) in [
        (&[("grpc-encoding", "gzip")][..], vec![0, 0, 0, 0, 0]),
        (
            &[("grpc-encoding", "identity"), ("grpc-encoding", "gzip")][..],
            vec![0, 0, 0, 0, 0],
        ),
        (&[("grpc-encoding", "identity")][..], vec![1, 0, 0, 0, 0]),
    ] {
        let resp = send(headers, frame.clone()).await;
        assert_eq!(
            resp.status(),
            StatusCode::IM_A_TEAPOT,
            "headers {headers:?} must route to fallback"
        );
        let echoed = axum::body::to_bytes(resp.into_body(), 1024)
            .await
            .expect("echoed body");
        assert_eq!(
            echoed.as_ref(),
            frame.as_slice(),
            "fallback must receive the intact buffered request bytes"
        );
    }
}
