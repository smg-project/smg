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

#[test]
fn store_kv_relay_without_load_source_rejects_bound_and_revoked_relays() {
    let relay = || {
        KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
            "ipc:///tmp/unused",
            None,
            "kv",
            1,
        ))
    };
    let state = shared();
    let fresh = relay();
    assert!(state
        .store_kv_relay(Arc::clone(&fresh))
        .expect("fresh unbound relay installs")
        .is_none());
    assert!(Arc::ptr_eq(&state.kv_relay().expect("installed"), &fresh));
    assert!(matches!(
        state.store_kv_relay(Arc::clone(&fresh)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &state.kv_relay().expect("reinstall keeps active relay"),
        &fresh
    ));
    assert!(!fresh.is_bound_or_revoked());

    let other_idle = shared();
    assert!(matches!(
        other_idle.store_kv_relay(Arc::clone(&fresh)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(other_idle.kv_relay().is_none());

    let boot = relay();
    let _boot_holder = shared_with_relay(Some(Arc::clone(&boot)));
    assert!(matches!(
        other_idle.store_kv_relay(boot),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(other_idle.kv_relay().is_none());

    let direct_revoked = relay();
    direct_revoked.revoke_load_source();
    assert!(direct_revoked.is_bound_or_revoked());
    direct_revoked.set_load_source(Arc::new(CountingLoadSource {
        loads: Arc::new(AtomicUsize::new(0)),
        progress: Arc::new(AtomicUsize::new(0)),
        closed: watch::channel(false).0,
    }));
    assert!(direct_revoked.load_for_test(None).is_none());
    assert!(matches!(
        state.store_kv_relay(direct_revoked),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(&state.kv_relay().expect("preserved"), &fresh));

    let bound = relay();
    assert!(bound.bind_load_source(Arc::new(CountingLoadSource {
        loads: Arc::new(AtomicUsize::new(0)),
        progress: Arc::new(AtomicUsize::new(0)),
        closed: watch::channel(false).0,
    })));
    assert!(matches!(
        state.store_kv_relay(bound),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(&state.kv_relay().expect("preserved"), &fresh));

    let revoked = relay();
    let other = shared_with_relay(Some(Arc::clone(&revoked)));
    other.disable_kv_relay();
    assert!(matches!(
        state.store_kv_relay(revoked),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &state.kv_relay().expect("still preserved"),
        &fresh
    ));

    let replacement = relay();
    let prev = state
        .store_kv_relay(Arc::clone(&replacement))
        .expect("fresh replacement installs")
        .expect("returns previous relay");
    assert!(Arc::ptr_eq(&prev, &fresh));
    assert!(matches!(
        state.store_kv_relay(fresh),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &state.kv_relay().expect("replacement stays"),
        &replacement
    ));
}

#[test]
fn set_kv_load_source_reports_binding_result_and_warns_when_rejected() {
    let make_relay = || {
        KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
            "ipc:///tmp/unused",
            None,
            "kv",
            1,
        ))
    };
    let make_source = || {
        Arc::new(CountingLoadSource {
            loads: Arc::new(AtomicUsize::new(0)),
            progress: Arc::new(AtomicUsize::new(0)),
            closed: watch::channel(false).0,
        })
    };

    let empty = shared();
    let (logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
    assert!(empty.set_kv_load_source(make_source()));
    assert!(logs.lines_containing("bound or revoked").is_empty());
    drop(_sub);

    let unbound = make_relay();
    let with_unbound = shared_with_relay(Some(Arc::clone(&unbound)));
    let (logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
    assert!(with_unbound.set_kv_load_source(make_source()));
    assert!(unbound.load_for_test(None).is_some());
    assert!(logs.lines_containing("bound or revoked").is_empty());
    assert!(!with_unbound.set_kv_load_source(make_source()));
    assert!(!logs.lines_containing("bound or revoked").is_empty());
    drop(_sub);

    let revoked = make_relay();
    revoked.revoke_load_source();
    let with_revoked = shared_with_relay(Some(revoked));
    let (logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
    assert!(!with_revoked.set_kv_load_source(make_source()));
    assert!(!logs.lines_containing("bound or revoked").is_empty());
    drop(_sub);
}

#[test]
fn disable_kv_relay_if_matches_disables_only_matching_slot() {
    let metrics = || {
        ServicerMetrics::new(
            &Identity {
                model: "m".to_string(),
                wire: "test",
                ranks: 1,
                max_model_len: 8,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
            },
            false,
        )
        .expect("metrics")
    };
    let make_relay = || {
        KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
            "ipc:///tmp/unused",
            None,
            "kv",
            1,
        ))
    };
    let make_source = || {
        Arc::new(CountingLoadSource {
            loads: Arc::new(AtomicUsize::new(0)),
            progress: Arc::new(AtomicUsize::new(0)),
            closed: watch::channel(false).0,
        })
    };

    let pending = Shared::new(KvRelayState::Pending, metrics(), None, None);
    let foreign = make_relay();
    assert!(pending.is_kv_relay_pending());
    assert!(matches!(pending.kv_relay_state(), KvRelayState::Pending));
    assert!(!pending.kv_relay_subscribed());
    pending.disable_kv_relay_if_matches(Some(&foreign));
    assert!(pending.is_kv_relay_pending());
    pending.disable_kv_relay_if_matches(None);
    assert!(!pending.is_kv_relay_pending());
    assert!(matches!(pending.kv_relay_state(), KvRelayState::Disabled));
    assert!(pending.kv_relay_subscribed());
    assert!(pending.kv_relay().is_none());
    pending.disable_kv_relay_if_matches(None);
    pending.disable_kv_relay_if_matches(Some(&foreign));
    assert!(matches!(pending.kv_relay_state(), KvRelayState::Disabled));

    let ready_state = Shared::new(KvRelayState::Pending, metrics(), None, None);
    assert!(ready_state.set_kv_load_source(make_source()));
    let relay = make_relay();
    assert!(ready_state
        .store_kv_relay(Arc::clone(&relay))
        .expect("install relay")
        .is_none());
    assert!(!ready_state.is_kv_relay_pending());
    ready_state.disable_kv_relay_if_matches(None);
    ready_state.disable_kv_relay_if_matches(Some(&foreign));
    assert!(Arc::ptr_eq(
        &ready_state.kv_relay().expect("ready relay preserved"),
        &relay
    ));
    assert!(relay.load_for_test(None).is_some());

    ready_state.disable_kv_relay_if_matches(Some(&relay));
    assert!(matches!(
        ready_state.kv_relay_state(),
        KvRelayState::Disabled
    ));
    assert!(relay.load_for_test(None).is_none());
}

#[test]
fn install_kv_relay_if_matches_replaces_only_matching_slot_and_preserves_others() {
    let metrics = || {
        ServicerMetrics::new(
            &Identity {
                model: "m".to_string(),
                wire: "test",
                ranks: 1,
                max_model_len: 8,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
            },
            false,
        )
        .expect("metrics")
    };
    let make_relay = || {
        KvEventRelay::new(crate::kv_events::RelayConfig::for_publisher(
            "ipc:///tmp/unused",
            None,
            "kv",
            1,
        ))
    };
    let make_source = || {
        Arc::new(CountingLoadSource {
            loads: Arc::new(AtomicUsize::new(0)),
            progress: Arc::new(AtomicUsize::new(0)),
            closed: watch::channel(false).0,
        })
    };

    let pending_with_src = Shared::new(KvRelayState::Pending, metrics(), None, None);
    assert!(pending_with_src.set_kv_load_source(make_source()));
    let foreign = make_relay();
    let candidate = make_relay();
    assert!(!pending_with_src.install_kv_relay_if_matches(Some(&foreign), Arc::clone(&candidate)));
    assert!(matches!(
        pending_with_src.kv_relay_state(),
        KvRelayState::Pending
    ));
    assert!(!candidate.is_bound_or_revoked());

    let bound = make_relay();
    assert!(bound.bind_load_source(make_source()));
    assert!(!pending_with_src.install_kv_relay_if_matches(None, bound));
    assert!(matches!(
        pending_with_src.kv_relay_state(),
        KvRelayState::Pending
    ));
    let installed = make_relay();
    assert!(pending_with_src.install_kv_relay_if_matches(None, Arc::clone(&installed)));
    assert!(Arc::ptr_eq(
        &pending_with_src.kv_relay().expect("installed"),
        &installed
    ));
    assert!(installed.load_for_test(None).is_some());

    assert!(!pending_with_src.install_kv_relay_if_matches(None, Arc::clone(&candidate)));
    assert!(!pending_with_src.install_kv_relay_if_matches(Some(&foreign), Arc::clone(&candidate)));
    assert!(Arc::ptr_eq(
        &pending_with_src.kv_relay().expect("ready preserved"),
        &installed
    ));
    assert!(installed.load_for_test(None).is_some());
    assert!(!candidate.is_bound_or_revoked());

    let bad_replacement = make_relay();
    assert!(bad_replacement.bind_load_source(make_source()));
    assert!(!pending_with_src.install_kv_relay_if_matches(Some(&installed), bad_replacement));
    assert!(Arc::ptr_eq(
        &pending_with_src.kv_relay().expect("still installed"),
        &installed
    ));
    assert!(installed.load_for_test(None).is_some());

    assert!(pending_with_src.install_kv_relay_if_matches(Some(&installed), Arc::clone(&candidate)));
    assert!(Arc::ptr_eq(
        &pending_with_src.kv_relay().expect("matched replacement"),
        &candidate
    ));
    assert!(candidate.load_for_test(None).is_some());
    assert!(installed.load_for_test(None).is_none());

    let pending_no_src = Shared::new(KvRelayState::Pending, metrics(), None, None);
    let revoked = make_relay();
    let other = shared_with_relay(Some(Arc::clone(&revoked)));
    other.disable_kv_relay();
    assert!(!pending_no_src.install_kv_relay_if_matches(None, revoked));
    assert!(matches!(
        pending_no_src.kv_relay_state(),
        KvRelayState::Pending
    ));
    let fresh_no_src = make_relay();
    assert!(pending_no_src.install_kv_relay_if_matches(None, Arc::clone(&fresh_no_src)));
    assert!(Arc::ptr_eq(
        &pending_no_src.kv_relay().expect("installed without src"),
        &fresh_no_src
    ));
    assert!(fresh_no_src.load_for_test(None).is_none());

    let disabled = Shared::new(KvRelayState::Disabled, metrics(), None, None);
    assert!(disabled.set_kv_load_source(make_source()));
    let fresh = make_relay();
    assert!(!disabled.install_kv_relay_if_matches(None, Arc::clone(&fresh)));
    assert!(!disabled.install_kv_relay_if_matches(Some(&foreign), Arc::clone(&fresh)));
    assert!(matches!(disabled.kv_relay_state(), KvRelayState::Disabled));
    assert!(!fresh.is_bound_or_revoked());
}

#[tokio::test]
async fn install_handshake_relay_tcp_none_reported_preserves_installed_relay_and_disables_pending()
{
    use engine_zmq_adapter::EosTokenIds;
    use engine_zmq_client::{
        mock_engine::{connect_to_frontend, default_ready_response},
        EngineId,
    };
    use openai_protocol::worker::RuntimeType;

    use crate::kv_events::{install_handshake_relay, EndpointLocality, RankSource, RelayConfig};

    let dir = tempfile::tempdir().expect("tempdir");
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            1usize,
            "test-model".into(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(
            &hs,
            EngineId::from_engine_index(0),
            default_ready_response(),
        ),
    );
    let client = client.expect("connect");
    let _engine = engine.expect("mock engine");

    let metrics = || {
        ServicerMetrics::new(
            &Identity {
                model: "m".to_string(),
                wire: "test",
                ranks: 1,
                max_model_len: 8,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
            },
            false,
        )
        .expect("metrics")
    };
    let make_source = || {
        Arc::new(CountingLoadSource {
            loads: Arc::new(AtomicUsize::new(0)),
            progress: Arc::new(AtomicUsize::new(0)),
            closed: watch::channel(false).0,
        })
    };

    let pending = Shared::new(KvRelayState::Pending, metrics(), None, None);
    install_handshake_relay(&pending, &client, EndpointLocality::LoopbackTcp, "", "", "");
    assert!(matches!(pending.kv_relay_state(), KvRelayState::Disabled));

    let pending_fallback = Shared::new(KvRelayState::Pending, metrics(), None, None);
    pending_fallback.set_kv_load_source(make_source());
    install_handshake_relay(
        &pending_fallback,
        &client,
        EndpointLocality::LoopbackTcp,
        "tcp://127.0.0.1:5557",
        "",
        "kv",
    );
    let fallback_relay = pending_fallback
        .kv_relay()
        .expect("pending tcp fallback installs relay");
    assert!(fallback_relay.load_for_test(None).is_some());
    assert!(fallback_relay.tasks_started_for_test());

    let disabled_fallback = Shared::new(KvRelayState::Disabled, metrics(), None, None);
    disabled_fallback.set_kv_load_source(make_source());
    let (disabled_logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
    install_handshake_relay(
        &disabled_fallback,
        &client,
        EndpointLocality::LoopbackTcp,
        "tcp://127.0.0.1:5557",
        "",
        "kv",
    );
    assert!(matches!(
        disabled_fallback.kv_relay_state(),
        KvRelayState::Disabled
    ));
    assert!(disabled_logs.lines_containing("falling back").is_empty());
    assert!(disabled_logs
        .lines_containing("leaving KV-event relay disabled")
        .is_empty());
    drop(_sub);

    let ready_state = Shared::new(KvRelayState::Pending, metrics(), None, None);
    ready_state.set_kv_load_source(make_source());
    let relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    ready_state
        .store_kv_relay(Arc::clone(&relay))
        .expect("install relay");
    let (ready_logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
    install_handshake_relay(
        &ready_state,
        &client,
        EndpointLocality::LoopbackTcp,
        "tcp://127.0.0.1:5557",
        "",
        "kv",
    );
    assert!(Arc::ptr_eq(
        &ready_state.kv_relay().expect("installed relay preserved"),
        &relay
    ));
    assert!(relay.load_for_test(None).is_some());
    assert!(ready_logs.lines_containing("falling back").is_empty());
    drop(_sub);

    let mismatch = KvEventRelay::new(RelayConfig::from_sources(
        vec![RankSource {
            rank: 1,
            endpoint: "ipc:///tmp/wrong-rank".to_string(),
            replay_endpoint: None,
            topic: None,
        }],
        "kv",
    ));
    let same_host = Shared::new(
        KvRelayState::Ready(Arc::clone(&mismatch)),
        metrics(),
        None,
        None,
    );
    same_host.set_kv_load_source(make_source());
    install_handshake_relay(
        &same_host,
        &client,
        EndpointLocality::SameHost,
        "tcp://127.0.0.1:5557",
        "",
        "kv",
    );
    let reconciled = same_host.kv_relay().expect("same-host reconcile replaces");
    assert!(!Arc::ptr_eq(&reconciled, &mismatch));
    assert!(mismatch.load_for_test(None).is_none());

    let mismatch2 = KvEventRelay::new(RelayConfig::from_sources(
        vec![RankSource {
            rank: 1,
            endpoint: "ipc:///tmp/wrong-rank-2".to_string(),
            replay_endpoint: None,
            topic: None,
        }],
        "kv",
    ));
    let same_host_disable = Shared::new(
        KvRelayState::Ready(Arc::clone(&mismatch2)),
        metrics(),
        None,
        None,
    );
    same_host_disable.set_kv_load_source(make_source());
    let (disable_logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
    install_handshake_relay(
        &same_host_disable,
        &client,
        EndpointLocality::SameHost,
        "",
        "",
        "",
    );
    assert_eq!(disable_logs.lines_containing("disabling relay").len(), 1);
    drop(_sub);
    assert!(matches!(
        same_host_disable.kv_relay_state(),
        KvRelayState::Disabled
    ));
    assert!(mismatch2.load_for_test(None).is_none());

    use engine_zmq_client::protocol::handshake::KvEventsConfig;

    let connect_with_cfg = |cfg: Option<KvEventsConfig>| async move {
        let d = tempfile::tempdir().expect("tempdir");
        let e = |name: &str| format!("ipc://{}", d.path().join(name).display());
        let (h, i, o) = (e("hs.sock"), e("in.sock"), e("out.sock"));
        let ready = EngineCoreReadyResponse {
            kv_events_config: cfg,
            ..default_ready_response()
        };
        let (c, eng) = tokio::join!(
            ZmqEngineClient::connect(
                &h,
                &i,
                &o,
                1usize,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&h, EngineId::from_engine_index(0), ready),
        );
        (d, c.expect("connect"), eng.expect("engine"))
    };

    let reported_cfg = KvEventsConfig {
        enable_kv_cache_events: true,
        publisher: "zmq".into(),
        endpoint: "ipc:///tmp/reported-r0.sock".into(),
        replay_endpoint: None,
        buffer_steps: 1000,
        hwm: 1000,
        max_queue_size: 1000,
        topic: "kv".into(),
    };
    let unroutable_cfg = KvEventsConfig {
        endpoint: "tcp://127.0.0.1:0".into(),
        ..reported_cfg.clone()
    };
    let (_d_ready, client_ready, _eng_ready) = connect_with_cfg(Some(reported_cfg)).await;
    let (_d_bad, client_bad, _eng_bad) = connect_with_cfg(Some(unroutable_cfg)).await;

    let rank_1_relay = || {
        let source = RankSource {
            rank: 1,
            endpoint: "ipc:///tmp/raced-wrong".to_string(),
            replay_endpoint: None,
            topic: None,
        };
        KvEventRelay::new(RelayConfig::from_sources(vec![source], "kv"))
    };
    let (on_host, loopback, cross_host) = (
        EndpointLocality::SameHost,
        EndpointLocality::LoopbackTcp,
        EndpointLocality::CrossHostTcp,
    );
    let boot = "tcp://127.0.0.1:5557";
    for (tag, cli, locality, boot_ep, installs) in [
        ("same-host-fallback", &client, on_host, boot, true),
        ("same-host-empty", &client, on_host, "", false),
        ("same-host-reported", &client_ready, on_host, boot, true),
        ("same-host-unroutable", &client_bad, on_host, boot, false),
        ("tcp-fallback", &client, loopback, boot, true),
        ("tcp-empty", &client, loopback, "", false),
        ("tcp-refused", &client, cross_host, boot, false),
        ("tcp-reported", &client_ready, loopback, boot, true),
        ("tcp-unroutable", &client_bad, loopback, boot, false),
    ] {
        let omits = rank_1_relay();
        let settled = shared_with_relay(Some(Arc::clone(&omits)));
        assert!(settled.set_kv_load_source(make_source()));
        install_handshake_relay(&settled, cli, locality, boot_ep, "", "kv");
        assert!(omits.load_for_test(None).is_none(), "{tag}: omitting relay");
        match settled.kv_relay_state() {
            KvRelayState::Ready(relay) => {
                assert!(
                    installs && relay.covers(&[0]),
                    "{tag}: {:?}",
                    relay.sources()
                );
                assert!(relay.tasks_started_for_test(), "{tag}: not started");
            }
            KvRelayState::Disabled => assert!(!installs, "{tag}: relay disabled"),
            KvRelayState::Pending => panic!("{tag}: still pending"),
        }

        for omitting in [Some(rank_1_relay()), None] {
            // A same-host servicer never starts pending.
            if omitting.is_none() && locality == on_host {
                continue;
            }
            let slot = omitting.map_or(KvRelayState::Pending, KvRelayState::Ready);
            let raced = Arc::new(Shared::new(slot, metrics(), None, None));
            assert!(raced.set_kv_load_source(make_source()));
            let covering = KvEventRelay::new(RelayConfig::for_publisher(
                "ipc:///tmp/covering-r0",
                None,
                "kv",
                1,
            ));
            let (raced_hook, covering_hook) = (Arc::clone(&raced), Arc::clone(&covering));
            crate::kv_events::AFTER_INSPECT_KV_RELAY_FOR_TEST.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    let stored = raced_hook.store_kv_relay(covering_hook);
                    assert!(stored.is_ok(), "concurrent covering install");
                }));
            });
            install_handshake_relay(&raced, cli, locality, boot_ep, "", "kv");
            let left = raced.kv_relay();
            assert!(
                left.is_some_and(|relay| Arc::ptr_eq(&relay, &covering)),
                "{tag}: concurrent covering relay displaced"
            );
            assert!(
                covering.load_for_test(None).is_some(),
                "{tag}: concurrent covering relay load source revoked"
            );
        }
    }

    let raced = Arc::new(shared_with_relay(Some(rank_1_relay())));
    assert!(raced.set_kv_load_source(make_source()));
    let (raced_hook, omits) = (Arc::clone(&raced), rank_1_relay());
    crate::kv_events::AFTER_INSPECT_KV_RELAY_FOR_TEST.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            assert!(matches!(
                raced_hook.store_kv_relay(omits),
                Err(ServicerError::InvalidConfig(_))
            ));
        }));
    });
    install_handshake_relay(
        &raced,
        &client,
        EndpointLocality::SameHost,
        "tcp://127.0.0.1:5557",
        "",
        "kv",
    );
    let reconciled = raced.kv_relay().expect("reconciled past the refused relay");
    assert!(reconciled.covers(&[0]));
    assert!(reconciled.load_for_test(Some(0)).is_some());
}

#[tokio::test]
async fn grpc_server_builder_advertises_16_mib_stream_window_and_1_mib_frame_size() {
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        sync::{mpsc, oneshot},
    };
    use tokio_stream::wrappers::UnboundedReceiverStream;

    let (mut client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    incoming_tx
        .send(Ok::<_, std::io::Error>(server_io))
        .expect("send server io");
    let health = HealthReporter::new(&[""], Arc::new(|| true));
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(
        grpc_server_builder()
            .add_service(HealthServer::new(health))
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                let _ = shutdown_rx.await;
            }),
    );

    client_io
        .write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\x00\x00\x00\x04\x00\x00\x00\x00\x00")
        .await
        .expect("write h2 preface and settings");

    let mut header = [0u8; 9];
    tokio::time::timeout(Duration::from_secs(5), client_io.read_exact(&mut header))
        .await
        .expect("settings header timeout")
        .expect("settings header");
    assert_eq!(header[3], 0x04, "expected HTTP/2 SETTINGS frame");
    assert_eq!(header[4], 0x00, "expected non-ACK SETTINGS frame");
    let payload_len =
        usize::from(header[0]) << 16 | usize::from(header[1]) << 8 | usize::from(header[2]);
    let mut payload = vec![0u8; payload_len];
    tokio::time::timeout(Duration::from_secs(5), client_io.read_exact(&mut payload))
        .await
        .expect("settings payload timeout")
        .expect("settings payload");

    let mut initial_window = None;
    let mut max_frame = None;
    for chunk in payload.as_chunks::<6>().0 {
        let id = u16::from_be_bytes([chunk[0], chunk[1]]);
        let val = u32::from_be_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]);
        match id {
            0x0004 => initial_window = Some(val),
            0x0005 => max_frame = Some(val),
            _ => {}
        }
    }
    assert_eq!(initial_window, Some(16_777_216));
    assert_eq!(max_frame, Some(1_048_576));

    drop(client_io);
    drop(incoming_tx);
    let _ = shutdown_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("server stop timeout")
        .expect("server join")
        .expect("clean server exit");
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
