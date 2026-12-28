#[cfg(unix)]
use std::os::unix::{
    fs::FileTypeExt,
    net::{UnixListener, UnixStream},
};
use std::{
    collections::BTreeSet,
    net::{SocketAddr, TcpListener},
    sync::Arc,
    time::Duration,
};

use parking_lot::Mutex;
use tokio::{
    sync::{oneshot, Barrier},
    task::JoinSet,
};

use super::*;
use crate::mock_engine::{connect_to_frontend, default_ready_response, IpcNamespace};

const TIMEOUT: Duration = Duration::from_secs(5);

fn recording_observer() -> (Arc<Mutex<Vec<String>>>, BindObserver) {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&recorded);
    let observer: BindObserver = Arc::new(move |endpoint: &str| {
        sink.lock().push(endpoint.to_string());
    });
    (recorded, observer)
}

fn parse_tcp_loopback(endpoint: &str) -> SocketAddr {
    let addr = endpoint
        .strip_prefix("tcp://")
        .unwrap_or_else(|| panic!("expected tcp:// endpoint, got {endpoint}"));
    let parsed: SocketAddr = addr
        .parse()
        .unwrap_or_else(|err| panic!("invalid SocketAddr {addr:?}: {err}"));
    assert!(parsed.ip().is_loopback(), "expected loopback ip: {parsed}");
    assert_ne!(parsed.port(), 0, "ephemeral port must resolve to non-zero");
    parsed
}

#[tokio::test]
async fn connect_handshake_ipc_notifies_all_three_binds_in_order_with_live_sockets() {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let recorded = Arc::new(Mutex::new(Vec::<(String, bool, bool)>::new()));
    let (hs_tx, hs_rx) = oneshot::channel::<String>();
    let hs_tx = Mutex::new(Some(hs_tx));

    let sink = Arc::clone(&recorded);
    let observer: BindObserver = Arc::new(move |endpoint: &str| {
        let path = endpoint
            .strip_prefix("ipc://")
            .unwrap_or_else(|| panic!("expected ipc:// endpoint, got {endpoint}"));
        let meta = std::fs::metadata(path);
        #[cfg(unix)]
        let exists_as_socket = meta.is_ok_and(|m| m.file_type().is_socket());
        #[cfg(not(unix))]
        let exists_as_socket = meta.is_ok();
        #[cfg(unix)]
        let connected = UnixStream::connect(path).is_ok();
        #[cfg(not(unix))]
        let connected = true;

        let mut guard = sink.lock();
        guard.push((endpoint.to_string(), exists_as_socket, connected));
        if guard.len() == 3 {
            if let Some(tx) = hs_tx.lock().take() {
                let _ = tx.send(endpoint.to_string());
            }
        }
    });

    let (transport, engine) = tokio::join!(
        with_bind_observer(
            observer,
            connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        ),
        async {
            let bound_handshake = tokio::time::timeout(TIMEOUT, hs_rx)
                .await
                .expect("timed out waiting for handshake bind notification")
                .expect("handshake endpoint observed");
            connect_to_frontend(
                &bound_handshake,
                EngineId::from_engine_index(0),
                default_ready_response(),
            )
            .await
        },
    );
    let transport = transport.expect("frontend IPC handshake");
    let _engine = engine.expect("mock engine IPC connect");

    let entries = recorded.lock().clone();
    assert_eq!(
        entries.len(),
        3,
        "expected 3 bind notifications: {entries:?}"
    );
    assert_eq!(entries[0], (input.clone(), true, true));
    assert_eq!(entries[1], (output.clone(), true, true));
    assert_eq!(entries[2], (handshake.clone(), true, true));
    assert_eq!(transport.input_address, input);
    assert_eq!(transport.output_address, output);
}

#[tokio::test]
async fn connect_handshake_tcp_ephemeral_notifies_resolved_endpoints_in_order() {
    let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
    let (hs_tx, hs_rx) = oneshot::channel::<String>();
    let hs_tx = Mutex::new(Some(hs_tx));

    let sink = Arc::clone(&recorded);
    let observer: BindObserver = Arc::new(move |endpoint: &str| {
        let mut guard = sink.lock();
        guard.push(endpoint.to_string());
        if guard.len() == 3 {
            if let Some(tx) = hs_tx.lock().take() {
                let _ = tx.send(endpoint.to_string());
            }
        }
    });

    let (transport, engine) = tokio::join!(
        with_bind_observer(
            observer,
            connect_handshake(
                "tcp://127.0.0.1:0",
                1,
                "tcp://127.0.0.1:0",
                "tcp://127.0.0.1:0",
                TIMEOUT,
            ),
        ),
        async {
            let bound_handshake = tokio::time::timeout(TIMEOUT, hs_rx)
                .await
                .expect("timed out waiting for TCP handshake bind notification")
                .expect("resolved TCP handshake observed");
            connect_to_frontend(
                &bound_handshake,
                EngineId::from_engine_index(0),
                default_ready_response(),
            )
            .await
        },
    );
    let transport = transport.expect("frontend TCP handshake");
    let engine = engine.expect("mock engine TCP connect");

    let endpoints = recorded.lock().clone();
    assert_eq!(
        endpoints.len(),
        3,
        "expected 3 TCP bind notifications: {endpoints:?}"
    );
    assert_eq!(endpoints[0], transport.input_address);
    assert_eq!(endpoints[1], transport.output_address);
    assert_eq!(engine.init.addresses.inputs, vec![endpoints[0].clone()]);
    assert_eq!(engine.init.addresses.outputs, vec![endpoints[1].clone()]);

    let ports: BTreeSet<u16> = endpoints
        .iter()
        .map(|ep| parse_tcp_loopback(ep).port())
        .collect();
    assert_eq!(
        ports.len(),
        3,
        "input, output, and handshake must bind distinct ephemeral ports: {endpoints:?}"
    );
}

#[tokio::test]
async fn failed_handshake_bind_notifies_only_data_sockets() {
    #[cfg(unix)]
    {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let hs_path = handshake.strip_prefix("ipc://").unwrap();
        let _occupied = UnixListener::bind(hs_path).unwrap();

        let (recorded, observer) = recording_observer();
        let result = with_bind_observer(
            observer,
            connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        )
        .await;
        assert!(
            matches!(result, Err(Error::Transport(_))),
            "expected AddrInUse transport error, got {:?}",
            result.err()
        );
        assert_eq!(*recorded.lock(), vec![input, output]);
    }

    let occupied_tcp = TcpListener::bind("127.0.0.1:0").unwrap();
    let occupied_handshake = format!("tcp://{}", occupied_tcp.local_addr().unwrap());
    let (recorded, observer) = recording_observer();
    let result = with_bind_observer(
        observer,
        connect_handshake(
            &occupied_handshake,
            1,
            "tcp://127.0.0.1:0",
            "tcp://127.0.0.1:0",
            TIMEOUT,
        ),
    )
    .await;
    assert!(
        matches!(result, Err(Error::Transport(_))),
        "expected TCP AddrInUse transport error, got {:?}",
        result.err()
    );
    let endpoints = recorded.lock().clone();
    assert_eq!(endpoints.len(), 2, "only data sockets bound: {endpoints:?}");
    for ep in &endpoints {
        parse_tcp_loopback(ep);
        assert_ne!(ep, &occupied_handshake);
    }
    assert_ne!(endpoints[0], endpoints[1]);
}

#[cfg(unix)]
#[tokio::test]
async fn failed_output_or_input_bind_notifies_only_preceding_binds() {
    {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let out_path = output.strip_prefix("ipc://").unwrap();
        let _occupied = UnixListener::bind(out_path).unwrap();

        let (recorded, observer) = recording_observer();
        let result = with_bind_observer(
            observer,
            connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        )
        .await;
        assert!(
            matches!(result, Err(Error::Transport(_))),
            "expected output AddrInUse transport error, got {:?}",
            result.err()
        );
        assert_eq!(*recorded.lock(), vec![input]);
    }

    {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let in_path = input.strip_prefix("ipc://").unwrap();
        let _occupied = UnixListener::bind(in_path).unwrap();

        let (recorded, observer) = recording_observer();
        let result = with_bind_observer(
            observer,
            connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        )
        .await;
        assert!(
            matches!(result, Err(Error::Transport(_))),
            "expected input AddrInUse transport error, got {:?}",
            result.err()
        );
        assert!(recorded.lock().is_empty(), "no socket bound");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_observers_are_task_isolated_including_handshake_race() {
    let barrier = Arc::new(Barrier::new(2));
    let mut set = JoinSet::new();

    for task_idx in 0..2_u32 {
        let barrier = Arc::clone(&barrier);
        set.spawn(async move {
            let ns = IpcNamespace::new().unwrap();
            let (handshake, input, output) = (
                ns.handshake_endpoint(),
                ns.input_endpoint(),
                ns.output_endpoint(),
            );
            let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
            let (ready_tx, ready_rx) = oneshot::channel::<()>();
            let ready_tx = Mutex::new(Some(ready_tx));

            let sink = Arc::clone(&recorded);
            let observer: BindObserver = Arc::new(move |endpoint: &str| {
                let mut guard = sink.lock();
                guard.push(endpoint.to_string());
                if guard.len() == 3 {
                    if let Some(tx) = ready_tx.lock().take() {
                        let _ = tx.send(());
                    }
                }
            });

            barrier.wait().await;
            let (transport, engine) = tokio::join!(
                with_bind_observer(
                    observer,
                    connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
                ),
                async {
                    tokio::time::timeout(TIMEOUT, ready_rx)
                        .await
                        .expect("timed out waiting for concurrent handshake bind")
                        .expect("concurrent handshake observed");
                    connect_to_frontend(
                        &handshake,
                        EngineId::from_engine_index(task_idx),
                        default_ready_response(),
                    )
                    .await
                },
            );
            transport.expect("concurrent task handshake");
            engine.expect("concurrent mock engine");
            let observed = recorded.lock().clone();
            (observed, vec![input, output, handshake])
        });
    }

    while let Some(res) = set.join_next().await {
        let (observed, expected) = res.expect("task completed");
        assert_eq!(observed, expected);
    }

    #[cfg(unix)]
    for round in 0..3 {
        let shared = IpcNamespace::new().unwrap();
        let shared_handshake = shared.handshake_endpoint();
        let data_a = IpcNamespace::new().unwrap();
        let data_b = IpcNamespace::new().unwrap();
        let pairs = [
            (data_a.input_endpoint(), data_a.output_endpoint()),
            (data_b.input_endpoint(), data_b.output_endpoint()),
        ];

        let race_barrier = Arc::new(Barrier::new(2));
        let (winner_tx, winner_rx) = oneshot::channel::<()>();
        let winner_tx = Arc::new(Mutex::new(Some(winner_tx)));
        let mut racers = JoinSet::new();

        for (input, output) in pairs {
            let shared_handshake = shared_handshake.clone();
            let race_barrier = Arc::clone(&race_barrier);
            let winner_tx = Arc::clone(&winner_tx);
            racers.spawn(async move {
                let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
                let sink = Arc::clone(&recorded);
                let target_hs = shared_handshake.clone();
                let observer: BindObserver = Arc::new(move |endpoint: &str| {
                    sink.lock().push(endpoint.to_string());
                    if endpoint == target_hs {
                        if let Some(tx) = winner_tx.lock().take() {
                            let _ = tx.send(());
                        }
                    }
                });

                race_barrier.wait().await;
                let res = with_bind_observer(
                    observer,
                    connect_handshake(&shared_handshake, 1, &input, &output, TIMEOUT),
                )
                .await;
                let observed = recorded.lock().clone();
                (res, observed, input, output)
            });
        }
        drop(winner_tx);

        let engine_handshake = shared_handshake.clone();
        let engine_fut = async move {
            tokio::time::timeout(TIMEOUT, winner_rx)
                .await
                .expect("timed out waiting for racing winner bind")
                .expect("racing winner bound handshake");
            connect_to_frontend(
                &engine_handshake,
                EngineId::from_engine_index(0),
                default_ready_response(),
            )
            .await
        };

        let (outcomes, engine) = tokio::join!(
            async {
                let mut out = Vec::new();
                while let Some(res) = racers.join_next().await {
                    out.push(res.expect("racer task completed"));
                }
                out
            },
            engine_fut,
        );
        engine.expect("mock engine connected to racing winner");

        assert_eq!(outcomes.len(), 2, "round {round}");
        let winners: Vec<_> = outcomes.iter().filter(|(res, ..)| res.is_ok()).collect();
        let losers: Vec<_> = outcomes.iter().filter(|(res, ..)| res.is_err()).collect();
        assert_eq!(winners.len(), 1, "round {round}: exactly one winner");
        assert_eq!(losers.len(), 1, "round {round}: exactly one loser");

        let (_, winner_obs, winner_in, winner_out) = winners[0];
        let (loser_res, loser_obs, loser_in, loser_out) = losers[0];
        assert!(
            matches!(loser_res, Err(Error::Transport(_))),
            "round {round}: racing loser must fail with Transport error, got {:?}",
            loser_res.as_ref().err()
        );
        assert_eq!(
            winner_obs,
            &vec![
                winner_in.clone(),
                winner_out.clone(),
                shared_handshake.clone(),
            ],
            "round {round}: winner observes only its own sockets plus shared handshake"
        );
        assert_eq!(
            loser_obs,
            &vec![loser_in.clone(), loser_out.clone()],
            "round {round}: racing loser observes zero notification for winner's handshake"
        );
    }
}

#[tokio::test]
async fn connect_handshake_without_observer_succeeds_and_nested_scopes_restore() {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response(),
        ),
    );
    let transport = transport.expect("handshake without observer");
    engine.expect("mock engine connect");
    assert_eq!(transport.input_address, input);
    assert_eq!(transport.output_address, output);

    let (outer_seen, outer_obs) = recording_observer();
    let (inner_seen, inner_obs) = recording_observer();
    let returned = with_bind_observer(outer_obs, async {
        notify_bound("ipc:///outer-before");
        let inner_val = with_bind_observer(inner_obs, async {
            notify_bound("ipc:///inner-only");
            7_u32
        })
        .await;
        notify_bound("ipc:///outer-after");
        inner_val + 35
    })
    .await;

    assert_eq!(returned, 42);
    assert_eq!(
        *outer_seen.lock(),
        vec!["ipc:///outer-before", "ipc:///outer-after"]
    );
    assert_eq!(*inner_seen.lock(), vec!["ipc:///inner-only"]);
}
