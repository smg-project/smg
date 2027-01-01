use std::{net::IpAddr, sync::Arc};

use engine_zmq_client::protocol::handshake::KvEventsConfig;
use tokio::{sync::Semaphore, task::JoinSet};
use zeromq::{prelude::Socket, PubSocket, RouterSocket};

use super::KvZmqConfig;
use crate::engine::Engine;

/// Bound PUB and optional replay ROUTER sockets, decoupled from transport types.
pub struct BoundPublisher {
    endpoint: String,
    replay_endpoint: Option<String>,
    pub(super) publisher: PubSocket,
    pub(super) replay: Option<RouterSocket>,
}

fn tcp_host_port(ep: &str) -> Option<(&str, &str)> {
    let r = ep.strip_prefix("tcp://")?;
    r.strip_prefix('[')
        .map_or_else(|| r.rsplit_once(':'), |v| v.split_once("]:"))
}

pub(crate) fn is_loopback_handshake(addr: &str) -> bool {
    addr.starts_with("ipc://")
        || tcp_host_port(addr).is_some_and(|(h, _)| {
            h.eq_ignore_ascii_case("localhost")
                || h.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
        })
}

fn advertised(ep: &str, to_lo: bool) -> Option<String> {
    let Some((h, p)) = tcp_host_port(ep) else {
        return Some(ep.to_string());
    };
    let lo = match h.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) if ip.is_unspecified() => "127.0.0.1",
        Ok(IpAddr::V6(ip)) if ip.is_unspecified() => "[::1]",
        Err(_) if h == "*" => "127.0.0.1",
        _ => return Some(ep.to_string()),
    };
    to_lo.then(|| format!("tcp://{lo}:{p}"))
}

impl BoundPublisher {
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn replay_endpoint(&self) -> Option<&str> {
        self.replay_endpoint.as_deref()
    }

    /// Build handshake [`KvEventsConfig`], rewriting wildcards to loopback or omitting (`None`).
    pub fn handshake_config(
        &self,
        cfg: &KvZmqConfig,
        rewrite_wildcard_to_loopback: bool,
    ) -> Option<KvEventsConfig> {
        let rw = rewrite_wildcard_to_loopback;
        let endpoint = advertised(&self.endpoint, rw)?;
        let replay_endpoint = match self.replay_endpoint.as_deref() {
            Some(ep) => Some(advertised(ep, rw)?),
            None => None,
        };
        Some(KvEventsConfig {
            enable_kv_cache_events: true,
            publisher: "zmq".to_string(),
            endpoint,
            replay_endpoint,
            buffer_steps: u32::try_from(cfg.buffer_steps.max(1)).unwrap_or(u32::MAX),
            hwm: 0,
            max_queue_size: 0,
            topic: cfg.topic.clone(),
        })
    }

    pub async fn close(self) {
        let _ = self.publisher.close().await;
        if let Some(router) = self.replay {
            let _ = router.close().await;
        }
    }
}

async fn bind_endpoints(pub_ep: &str, rep_ep: Option<&str>) -> Result<BoundPublisher, String> {
    let mut p = PubSocket::new();
    let ep = match p.bind(pub_ep).await {
        Ok(b) => b.to_string(),
        Err(e) => return Err(format!("kv-events publisher failed to bind {pub_ep}: {e}")),
    };
    let Some(rep) = rep_ep else {
        return Ok(BoundPublisher {
            endpoint: ep,
            replay_endpoint: None,
            publisher: p,
            replay: None,
        });
    };
    let mut r = RouterSocket::new();
    match r.bind(rep).await {
        Ok(b) => Ok(BoundPublisher {
            endpoint: ep,
            replay_endpoint: Some(b.to_string()),
            publisher: p,
            replay: Some(r),
        }),
        Err(e) => {
            let _ = p.close().await;
            Err(format!("kv-events replay failed to bind {rep}: {e}"))
        }
    }
}

/// Bind PUB and optional replay ROUTER sockets on the configured host and ports.
pub async fn bind(cfg: &KvZmqConfig) -> Result<BoundPublisher, String> {
    bind_endpoints(&cfg.pub_endpoint(), cfg.replay_endpoint().as_deref()).await
}

/// Bind a PUB socket and optional replay ROUTER socket on `tcp://127.0.0.1:0`.
pub async fn bind_ephemeral(replay: bool) -> Result<BoundPublisher, String> {
    bind_endpoints("tcp://127.0.0.1:0", replay.then_some("tcp://127.0.0.1:0")).await
}

pub(crate) async fn close_all(bounds: Vec<super::Bound>) {
    for (_, bound) in bounds {
        bound.close().await;
    }
}

#[must_use = "dropping the guard aborts every publisher task"]
pub(crate) struct KvPublisherGuard {
    stop: Arc<Semaphore>,
    tasks: JoinSet<()>,
}

impl KvPublisherGuard {
    pub(crate) fn spawn(pairs: impl IntoIterator<Item = (Engine, super::Bound)>) -> Self {
        let stop = Arc::new(Semaphore::new(0));
        let mut tasks = JoinSet::new();
        for (engine, kv) in pairs {
            let (sub, stop) = (super::subscribe(&engine), Arc::clone(&stop));
            tasks.spawn(super::run_logged(engine, sub, kv, async move {
                let _ = stop.acquire().await;
            }));
        }
        Self { stop, tasks }
    }

    pub(crate) async fn stop(mut self) {
        self.stop.close();
        while let Some(joined) = self.tasks.join_next().await {
            if let Err(e) = joined {
                tracing::error!("kv-events publisher task failed: {e}");
            }
        }
    }
}

#[cfg(test)]
pub(super) mod replay_stall {
    use std::{
        collections::HashMap,
        sync::{
            atomic::{AtomicU64, Ordering},
            LazyLock, Mutex,
        },
    };

    use tokio::sync::Notify;

    static EPOCH: AtomicU64 = AtomicU64::new(1);
    static ACTIVE: LazyLock<Mutex<HashMap<u16, u64>>> = LazyLock::new(Default::default);
    static NOTIFY: LazyLock<Notify> = LazyLock::new(Notify::new);

    struct Guard {
        port: u16,
        epoch: u64,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let mut map = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if map.get(&self.port) == Some(&self.epoch) {
                map.remove(&self.port);
            }
        }
    }

    fn enter(port: u16) -> Guard {
        let epoch = EPOCH.fetch_add(1, Ordering::Relaxed);
        ACTIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(port, epoch);
        NOTIFY.notify_waiters();
        Guard { port, epoch }
    }

    pub(super) fn active_epoch(port: u16) -> Option<u64> {
        ACTIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&port)
            .copied()
    }

    pub(super) async fn wait_pending(port: u16) -> u64 {
        loop {
            let notified = NOTIFY.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(epoch) = active_epoch(port) {
                return epoch;
            }
            notified.await;
        }
    }

    pub(in crate::kv_zmq) async fn watch<F: std::future::Future>(
        port: u16,
        mut inner: std::pin::Pin<&mut F>,
    ) -> F::Output {
        if port == 0 {
            return inner.await;
        }
        let mut guard: Option<Guard> = None;
        std::future::poll_fn(|cx| {
            let poll = inner.as_mut().poll(cx);
            if poll.is_pending() && guard.is_none() {
                guard = Some(enter(port));
            }
            poll
        })
        .await
    }
}

#[cfg(test)]
mod port_leases {
    use std::{
        io,
        net::{TcpListener, UdpSocket},
        sync::{
            atomic::{AtomicU32, Ordering},
            Mutex, OnceLock,
        },
    };

    pub(super) const BASE: u16 = 20_000;
    const WIDTH: u16 = 10_000;

    pub(super) fn probe_tcp_free(port: u16, probe_ipv6: bool) -> bool {
        // Linux refuses a wildcard bind over a listener at any address, BSD and macOS only an
        // exact address match: probe loopback and wildcard for each family.
        let loopback_in_use = |ip: &str| {
            matches!(
                TcpListener::bind((ip, port)),
                Err(e) if e.kind() == io::ErrorKind::AddrInUse
            )
        };
        if loopback_in_use("127.0.0.1") {
            return false;
        }
        let Ok(v4) = TcpListener::bind(("0.0.0.0", port)) else {
            return false;
        };
        drop(v4);
        if !probe_ipv6 {
            return true;
        }
        if loopback_in_use("::1") {
            return false;
        }
        TcpListener::bind(("::", port)).is_ok()
    }

    pub(super) fn has_ipv6() -> bool {
        static HAS_IPV6: OnceLock<bool> = OnceLock::new();
        *HAS_IPV6.get_or_init(|| TcpListener::bind(("::", 0)).is_ok())
    }

    pub(super) fn alloc_from(cursor: &AtomicU32, leases: &Mutex<Vec<UdpSocket>>, span: u16) -> u16 {
        assert!(span > 0 && span <= WIDTH);
        let probe_ipv6 = has_ipv6();
        for _ in 0..WIDTH {
            let off = u16::try_from(
                cursor.fetch_add(u32::from(span), Ordering::Relaxed) % u32::from(WIDTH),
            )
            .expect("offset fits in u16");
            if off > WIDTH - span {
                continue;
            }
            let base = BASE + off;
            // Hold a loopback UDP socket per port: separate kernel namespace from the TCP ports
            // tests bind, exclusive across processes, and freed by the kernel on exit or kill.
            let leased: Option<Vec<_>> = (0..span)
                .map(|d| UdpSocket::bind(("127.0.0.1", base + d)).ok())
                .collect();
            let Some(leased) = leased else {
                continue;
            };
            if (0..span).all(|d| probe_tcp_free(base + d, probe_ipv6)) {
                leases
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(leased);
                return base;
            }
        }
        panic!(
            "no free non-ephemeral port span of {span} in {BASE}..{}",
            BASE + WIDTH
        );
    }

    pub(crate) fn alloc_non_ephemeral_port(span: u16) -> u16 {
        static NEXT: OnceLock<AtomicU32> = OnceLock::new();
        static LEASES: OnceLock<Mutex<Vec<UdpSocket>>> = OnceLock::new();
        let cursor = NEXT.get_or_init(|| {
            let seed = (std::process::id().wrapping_mul(2_654_435_761) >> 16) % u32::from(WIDTH);
            AtomicU32::new(seed)
        });
        let leases = LEASES.get_or_init(|| Mutex::new(Vec::new()));
        alloc_from(cursor, leases, span)
    }
}

#[cfg(test)]
pub(crate) use port_leases::alloc_non_ephemeral_port;

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, time::Duration};

    use engine_servicer::kv_wire::{Normalizer, WireBatch};
    use futures::StreamExt;
    use tokio::sync::mpsc;
    use zeromq::{
        prelude::{Socket, SocketRecv, SocketSend},
        DealerSocket, SubSocket, ZmqMessage,
    };

    use super::*;
    use crate::{
        engine::{Engine, EngineParams, GenEvent, KvCacheGroup, NewRequest, TimingModel},
        kv_zmq::{alloc_non_ephemeral_port, run_on, run_until, serve, Wire, END_SEQ},
    };

    #[tokio::test]
    async fn bind_ephemeral_assigns_distinct_non_zero_loopback_endpoints() {
        let parse_loopback_port = |ep: &str| -> u16 {
            let port: u16 = ep
                .strip_prefix("tcp://127.0.0.1:")
                .expect("loopback tcp endpoint")
                .parse()
                .expect("numeric port");
            assert_ne!(port, 0, "ephemeral bind must report a concrete port");
            port
        };

        let first = bind_ephemeral(true).await.expect("first ephemeral bind");
        let second = bind_ephemeral(true).await.expect("second ephemeral bind");
        let ports: BTreeSet<u16> = [
            parse_loopback_port(first.endpoint()),
            parse_loopback_port(first.replay_endpoint().expect("first replay")),
            parse_loopback_port(second.endpoint()),
            parse_loopback_port(second.replay_endpoint().expect("second replay")),
        ]
        .into_iter()
        .collect();
        assert_eq!(ports.len(), 4, "PUB and ROUTER ports must not collide");

        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: 256,
            ..KvZmqConfig::default()
        };
        let hs = first
            .handshake_config(&cfg, true)
            .expect("explicit loopback advertises config");
        assert!(hs.enable_kv_cache_events);
        assert_eq!(hs.publisher, "zmq");
        assert_eq!(hs.endpoint, first.endpoint());
        assert_eq!(hs.replay_endpoint.as_deref(), first.replay_endpoint());
        assert_eq!(hs.topic, "kv");
        assert_eq!(hs.buffer_steps, 256);

        let zero_cfg = KvZmqConfig {
            buffer_steps: 0,
            ..KvZmqConfig::default()
        };
        assert_eq!(
            first
                .handshake_config(&zero_cfg, true)
                .expect("explicit loopback advertises config")
                .buffer_steps,
            1
        );

        let no_replay = bind_ephemeral(false).await.expect("pub-only bind");
        parse_loopback_port(no_replay.endpoint());
        assert_eq!(no_replay.replay_endpoint(), None);
        assert_eq!(
            no_replay
                .handshake_config(&cfg, true)
                .expect("explicit loopback advertises config")
                .replay_endpoint,
            None
        );
    }

    #[tokio::test]
    async fn handshake_config_handles_wildcards_by_handshake_locality() {
        for addr in [
            "ipc:///tmp/vllm-hs.sock",
            "tcp://127.0.0.1:5555",
            "tcp://127.0.1.5:5555",
            "tcp://[::1]:5555",
            "tcp://[0:0:0:0:0:0:0:1]:5555",
            "tcp://localhost:5555",
            "tcp://LOCALHOST:5555",
        ] {
            assert!(
                is_loopback_handshake(addr),
                "{addr} must be treated as loopback/IPC handshake"
            );
        }
        for addr in [
            "tcp://0.0.0.0:5555",
            "tcp://[::]:5555",
            "tcp://*:5555",
            "tcp://10.0.0.5:5555",
            "tcp://[fd00::1]:5555",
            "tcp://worker-0.internal:5555",
            "tcp://[::1]",
            "",
        ] {
            assert!(
                !is_loopback_handshake(addr),
                "{addr} must not be treated as loopback/IPC handshake"
            );
        }

        let cfg = KvZmqConfig {
            host: "0.0.0.0".to_string(),
            ..KvZmqConfig::default()
        };
        let bound_v4 = bind(&cfg).await.expect("ipv4 wildcard bind");
        let pub_port_v4 = bound_v4
            .endpoint()
            .strip_prefix("tcp://0.0.0.0:")
            .expect("bound ipv4 wildcard endpoint")
            .to_string();
        let replay_port_v4 = bound_v4
            .replay_endpoint()
            .expect("bound ipv4 replay")
            .strip_prefix("tcp://0.0.0.0:")
            .expect("bound ipv4 wildcard replay endpoint")
            .to_string();
        let hs_v4 = bound_v4
            .handshake_config(&cfg, true)
            .expect("loopback handshake rewrites 0.0.0.0 to 127.0.0.1");
        assert_eq!(hs_v4.endpoint, format!("tcp://127.0.0.1:{pub_port_v4}"));
        assert_eq!(
            hs_v4.replay_endpoint.as_deref(),
            Some(format!("tcp://127.0.0.1:{replay_port_v4}").as_str())
        );
        assert!(
            bound_v4.handshake_config(&cfg, false).is_none(),
            "remote/wildcard handshake must omit 0.0.0.0"
        );
        bound_v4.close().await;

        for (endpoint, replay, expected_ep, expected_rep) in [
            ("tcp://0.0.0.0:19100", None, "tcp://127.0.0.1:19100", None),
            (
                "tcp://[::]:19100",
                Some("tcp://[::]:19110"),
                "tcp://[::1]:19100",
                Some("tcp://[::1]:19110"),
            ),
            (
                "tcp://[0:0:0:0:0:0:0:0]:19100",
                None,
                "tcp://[::1]:19100",
                None,
            ),
            (
                "tcp://*:19100",
                Some("tcp://*:19110"),
                "tcp://127.0.0.1:19100",
                Some("tcp://127.0.0.1:19110"),
            ),
            (
                "tcp://127.0.0.1:19100",
                Some("tcp://0.0.0.0:19110"),
                "tcp://127.0.0.1:19100",
                Some("tcp://127.0.0.1:19110"),
            ),
            (
                "tcp://10.0.0.5:19100",
                Some("tcp://[::]:19110"),
                "tcp://10.0.0.5:19100",
                Some("tcp://[::1]:19110"),
            ),
        ] {
            let synth = BoundPublisher {
                endpoint: endpoint.to_string(),
                replay_endpoint: replay.map(str::to_string),
                publisher: PubSocket::new(),
                replay: None,
            };
            let hs = synth
                .handshake_config(&cfg, true)
                .unwrap_or_else(|| panic!("loopback rewrite failed for ({endpoint}, {replay:?})"));
            assert_eq!(hs.endpoint, expected_ep);
            assert_eq!(hs.replay_endpoint.as_deref(), expected_rep);
            assert!(
                synth.handshake_config(&cfg, false).is_none(),
                "remote handshake must omit wildcard ({endpoint}, {replay:?})"
            );
        }

        for (endpoint, replay) in [
            ("tcp://127.0.0.1:19100", Some("tcp://127.0.0.1:19110")),
            ("tcp://[::1]:19100", Some("tcp://[::1]:19110")),
            ("tcp://10.0.0.5:19100", Some("tcp://10.0.0.5:19110")),
            ("tcp://[fd00::1]:19100", Some("tcp://[fd00::1]:19110")),
            (
                "tcp://worker-0.local:19100",
                Some("tcp://worker-0.local:19110"),
            ),
            ("ipc:///tmp/kv-pub.sock", Some("ipc:///tmp/kv-replay.sock")),
            ("ipc:///tmp/kv-pub.sock", None),
        ] {
            let synth = BoundPublisher {
                endpoint: endpoint.to_string(),
                replay_endpoint: replay.map(str::to_string),
                publisher: PubSocket::new(),
                replay: None,
            };
            for rewrite in [true, false] {
                let hs = synth.handshake_config(&cfg, rewrite).unwrap_or_else(|| {
                    panic!("concrete ({endpoint}, {replay:?}) rewrite={rewrite} must advertise")
                });
                assert_eq!(hs.endpoint, endpoint);
                assert_eq!(hs.replay_endpoint.as_deref(), replay);
            }
        }

        if std::net::TcpListener::bind("[::]:0").is_ok() {
            let cfg_v6 = KvZmqConfig {
                host: "::".to_string(),
                ..KvZmqConfig::default()
            };
            let bound_v6 = bind(&cfg_v6).await.expect("ipv6 wildcard bind");
            let pub_port_v6 = bound_v6
                .endpoint()
                .strip_prefix("tcp://[::]:")
                .expect("bound ipv6 wildcard endpoint")
                .to_string();
            let replay_port_v6 = bound_v6
                .replay_endpoint()
                .expect("bound ipv6 replay")
                .strip_prefix("tcp://[::]:")
                .expect("bound ipv6 wildcard replay endpoint")
                .to_string();
            let hs_v6 = bound_v6
                .handshake_config(&cfg_v6, true)
                .expect("loopback handshake rewrites :: to [::1]");
            assert_eq!(hs_v6.endpoint, format!("tcp://[::1]:{pub_port_v6}"));
            assert_eq!(
                hs_v6.replay_endpoint.as_deref(),
                Some(format!("tcp://[::1]:{replay_port_v6}").as_str())
            );
            assert!(
                bound_v6.handshake_config(&cfg_v6, false).is_none(),
                "remote/wildcard handshake must omit ::"
            );
            bound_v6.close().await;
        }
    }

    #[tokio::test]
    async fn run_on_replays_ephemeral_batch_with_dp_rank() {
        let params = EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        };
        let engine = Engine::spawn(params);
        let mut observed = engine.subscribe_published();
        let bound = bind_ephemeral(true).await.expect("ephemeral bind");
        let replay_endpoint = bound.replay_endpoint().expect("replay").to_string();
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            dp_rank: Some(2),
            ..KvZmqConfig::default()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "publisher stops once engine drops at test end"
        )]
        let publisher = tokio::spawn(run_on(engine.clone(), cfg, bound));

        let mut dealer = DealerSocket::new();
        dealer
            .connect(&replay_endpoint)
            .await
            .expect("dealer connects");
        let mut request = ZmqMessage::from(Vec::new());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(request.clone()).await.expect("probe request");
        let probe = tokio::time::timeout(Duration::from_secs(5), dealer.recv())
            .await
            .expect("probe before timeout")
            .expect("probe reply");
        assert_eq!(probe.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));

        let (tx, mut rx) = mpsc::unbounded_channel::<GenEvent>();
        engine.submit(NewRequest {
            request_id: "r0".to_string(),
            prompt_token_ids: (0..32).collect(),
            max_new: 1,
            choice: 0,
            events: tx,
        });
        while let Some(ev) = rx.recv().await {
            if matches!(ev, GenEvent::Done { .. }) {
                break;
            }
        }
        observed.next().await.expect("engine published batch");

        let first = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                dealer.send(request.clone()).await.expect("replay request");
                let reply = dealer.recv().await.expect("reply");
                assert_eq!(reply.len(), 4, "[empty, topic, seq, payload]");
                if reply.get(2).map(|f| f.as_ref()) != Some(&END_SEQ[..]) {
                    break reply;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("replay batch before timeout");
        assert_eq!(first.get(1).map(|f| f.as_ref()), Some(&b"kv"[..]));
        assert_eq!(
            first.get(2).map(|f| f.as_ref()),
            Some(&0u64.to_be_bytes()[..])
        );
        let wire: WireBatch =
            rmp_serde::from_slice(first.get(3).expect("payload")).expect("decodes");
        assert_eq!(wire.dp_rank, Some(2));
        let mut event_id = 0;
        let relayed = Normalizer::new().normalize_batch(wire, 0, &mut event_id);
        assert!(!relayed.events.is_empty());

        let end = dealer.recv().await.expect("end marker");
        assert_eq!(end.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));

        drop(observed);
        drop(engine);
        publisher
            .await
            .expect("publisher task ok")
            .expect("publisher exits cleanly");
    }

    #[test]
    fn alloc_non_ephemeral_port_leases_every_port_skips_held_leases_and_disjoint_across_threads() {
        use std::{
            net::{TcpListener, UdpSocket},
            sync::{atomic::AtomicU32, Arc, Barrier, Mutex},
        };

        let base = alloc_non_ephemeral_port(4);
        for d in 0..4u16 {
            let port = base + d;
            let err = UdpSocket::bind(("127.0.0.1", port))
                .expect_err("every port in an allocated span must hold a UDP lease");
            assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse, "port {port}");
            TcpListener::bind(("127.0.0.1", port))
                .expect("UDP lease must not block loopback TCP bind");
        }

        let local_leases = Mutex::new(Vec::new());
        for blocked_offset in [0u16, 2, 3] {
            let probe_cursor = AtomicU32::new(0);
            let probe_leases = Mutex::new(Vec::new());
            let candidate = port_leases::alloc_from(&probe_cursor, &probe_leases, 4);
            let blocked = candidate + blocked_offset;
            let _held = probe_leases
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .swap_remove(usize::from(blocked_offset));
            let cursor = AtomicU32::new(u32::from(candidate - port_leases::BASE));
            let got = port_leases::alloc_from(&cursor, &local_leases, 4);
            assert!(
                !(got..got + 4).contains(&blocked),
                "allocated span {got}..{} overlapped held lease {blocked} (offset {blocked_offset})",
                got + 4
            );
            for d in 0..4u16 {
                let err = UdpSocket::bind(("127.0.0.1", got + d))
                    .expect_err("returned span must be fully leased");
                assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);
            }
        }
        for blocked_offset in [0u16, 2, 3] {
            let probe_cursor = AtomicU32::new(0);
            let probe_leases = Mutex::new(Vec::new());
            let candidate = port_leases::alloc_from(&probe_cursor, &probe_leases, 4);
            let blocked = candidate + blocked_offset;
            let _tcp_held = TcpListener::bind(("127.0.0.1", blocked)).expect("hold tcp port");
            assert!(
                !port_leases::probe_tcp_free(blocked, false),
                "IPv4 probe must reject 127.0.0.1-bound port {blocked} without relying on IPv6"
            );
            drop(probe_leases);
            let cursor = AtomicU32::new(u32::from(candidate - port_leases::BASE));
            let got = port_leases::alloc_from(&cursor, &local_leases, 4);
            assert!(
                !(got..got + 4).contains(&blocked),
                "allocated span {got}..{} overlapped TCP-bound port {blocked} (offset {blocked_offset})",
                got + 4
            );
            for d in 0..4u16 {
                let err = UdpSocket::bind(("127.0.0.1", got + d))
                    .expect_err("returned span after TCP skip must be fully leased");
                assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);
            }
        }
        drop(local_leases);

        let shared_cursor = Arc::new(AtomicU32::new(0));
        let shared_leases = Arc::new(Mutex::new(Vec::new()));
        let barrier = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let cursor = Arc::clone(&shared_cursor);
                let leases = Arc::clone(&shared_leases);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    (0..4)
                        .map(|_| port_leases::alloc_from(&cursor, &leases, 3))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut seen = BTreeSet::new();
        for handle in handles {
            for start in handle.join().expect("thread ok") {
                for d in 0..3u16 {
                    assert!(
                        seen.insert(start + d),
                        "concurrent local allocation collided on port {}",
                        start + d
                    );
                }
            }
        }
        assert_eq!(seen.len(), 96);
        drop(shared_leases);

        let global_barrier = Arc::new(Barrier::new(4));
        let global_handles: Vec<_> = (0..4)
            .map(|_| {
                let barrier = Arc::clone(&global_barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    (0..2)
                        .map(|_| alloc_non_ephemeral_port(3))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut global_seen = BTreeSet::new();
        for handle in global_handles {
            for start in handle.join().expect("global thread ok") {
                for d in 0..3u16 {
                    assert!(
                        global_seen.insert(start + d),
                        "concurrent global allocation collided on port {}",
                        start + d
                    );
                    assert_eq!(
                        UdpSocket::bind(("127.0.0.1", start + d))
                            .expect_err("global span port must stay leased")
                            .kind(),
                        std::io::ErrorKind::AddrInUse
                    );
                }
            }
        }
        assert_eq!(global_seen.len(), 24);

        if cfg!(target_os = "linux") && TcpListener::bind(("127.0.0.2", 0)).is_ok() {
            let v4_leases = Mutex::new(Vec::new());
            let probe_cursor = AtomicU32::new(0);
            let probe_leases = Mutex::new(Vec::new());
            let candidate = port_leases::alloc_from(&probe_cursor, &probe_leases, 4);
            let blocked = candidate + 2;
            let _held = TcpListener::bind(("127.0.0.2", blocked)).expect("hold 127.0.0.2 port");
            assert!(
                !port_leases::probe_tcp_free(blocked, false),
                "wildcard IPv4 probe must reject 127.0.0.2-bound port {blocked} without relying on IPv6"
            );
            drop(probe_leases);
            let cursor = AtomicU32::new(u32::from(candidate - port_leases::BASE));
            let got = port_leases::alloc_from(&cursor, &v4_leases, 4);
            assert!(
                !(got..got + 4).contains(&blocked),
                "wildcard IPv4 probe must skip 127.0.0.2-bound port {blocked}, got {got}..{}",
                got + 4
            );
            drop(v4_leases);
        }
    }

    #[test]
    fn alloc_non_ephemeral_port_skips_ipv4_wildcard_occupied_ports() {
        use std::{
            net::{TcpListener, UdpSocket},
            sync::{atomic::AtomicU32, Mutex},
        };

        let local_leases = Mutex::new(Vec::new());
        for blocked_offset in [0u16, 2, 3] {
            let probe_cursor = AtomicU32::new(0);
            let probe_leases = Mutex::new(Vec::new());
            let candidate = port_leases::alloc_from(&probe_cursor, &probe_leases, 4);
            let blocked = candidate + blocked_offset;
            // Refused by 127.0.0.1/0.0.0.0 on Linux, and by the exact-match 0.0.0.0 probe on BSD/macOS.
            let _held = TcpListener::bind(("0.0.0.0", blocked)).expect("hold 0.0.0.0 tcp port");
            assert!(
                !port_leases::probe_tcp_free(blocked, false),
                "IPv4 probe must reject 0.0.0.0-bound port {blocked}"
            );
            drop(probe_leases);
            let cursor = AtomicU32::new(u32::from(candidate - port_leases::BASE));
            let got = port_leases::alloc_from(&cursor, &local_leases, 4);
            assert!(
                !(got..got + 4).contains(&blocked),
                "allocated span {got}..{} overlapped 0.0.0.0-bound port {blocked} (offset {blocked_offset})",
                got + 4
            );
            for d in 0..4u16 {
                assert_eq!(
                    UdpSocket::bind(("127.0.0.1", got + d))
                        .expect_err("returned span after 0.0.0.0 skip must be fully leased")
                        .kind(),
                    std::io::ErrorKind::AddrInUse
                );
            }
        }
        drop(local_leases);
    }

    #[test]
    fn alloc_non_ephemeral_port_skips_ipv6_wildcard_occupied_ports() {
        use std::{
            net::{TcpListener, UdpSocket},
            sync::{atomic::AtomicU32, Mutex},
        };

        if !port_leases::has_ipv6() {
            return;
        }

        let local_leases = Mutex::new(Vec::new());
        for blocked_offset in [0u16, 2, 3] {
            let probe_cursor = AtomicU32::new(0);
            let probe_leases = Mutex::new(Vec::new());
            let candidate = port_leases::alloc_from(&probe_cursor, &probe_leases, 4);
            let blocked = candidate + blocked_offset;
            // Refused by 127.0.0.1/::1/:: on Linux, and by the exact-match [::] probe on BSD/macOS.
            let _held = TcpListener::bind(("::", blocked)).expect("hold [::] tcp port");
            assert!(
                !port_leases::probe_tcp_free(blocked, true),
                "IPv6 probe must reject [::]-bound port {blocked}"
            );
            drop(probe_leases);
            let cursor = AtomicU32::new(u32::from(candidate - port_leases::BASE));
            let got = port_leases::alloc_from(&cursor, &local_leases, 4);
            assert!(
                !(got..got + 4).contains(&blocked),
                "allocated span {got}..{} overlapped [::]-bound port {blocked} (offset {blocked_offset})",
                got + 4
            );
            for d in 0..4u16 {
                assert_eq!(
                    UdpSocket::bind(("127.0.0.1", got + d))
                        .expect_err("returned span after [::] skip must be fully leased")
                        .kind(),
                    std::io::ErrorKind::AddrInUse
                );
            }
        }
        drop(local_leases);
    }

    #[test]
    fn alloc_non_ephemeral_port_skips_ipv6_loopback_occupied_ports() {
        use std::{
            net::{TcpListener, UdpSocket},
            sync::{atomic::AtomicU32, Mutex},
        };

        // Host cannot bind IPv6 loopback/wildcard.
        if TcpListener::bind(("::1", 0)).is_err() || TcpListener::bind(("::", 0)).is_err() {
            return;
        }

        let local_leases = Mutex::new(Vec::new());
        for blocked_offset in [0u16, 2, 3] {
            let probe_cursor = AtomicU32::new(0);
            let probe_leases = Mutex::new(Vec::new());
            let candidate = port_leases::alloc_from(&probe_cursor, &probe_leases, 4);
            let blocked = candidate + blocked_offset;
            let _v6_held =
                TcpListener::bind(("::1", blocked)).expect("hold ipv6 loopback tcp port");
            drop(probe_leases);
            let cursor = AtomicU32::new(u32::from(candidate - port_leases::BASE));
            let got = port_leases::alloc_from(&cursor, &local_leases, 4);
            assert!(
                !(got..got + 4).contains(&blocked),
                "allocated span {got}..{} overlapped [::1]-bound port {blocked} (offset {blocked_offset})",
                got + 4
            );
            for d in 0..4u16 {
                let port = got + d;
                assert_eq!(
                    UdpSocket::bind(("127.0.0.1", port))
                        .expect_err("returned span after IPv6 skip must be fully leased")
                        .kind(),
                    std::io::ErrorKind::AddrInUse
                );
                let v4 = TcpListener::bind(("0.0.0.0", port))
                    .expect("returned port must be free on IPv4 wildcard");
                drop(v4);
                let v6 = TcpListener::bind(("::", port))
                    .expect("returned port must be free on IPv6 wildcard");
                drop(v6);
            }
        }
        drop(local_leases);
    }

    #[tokio::test]
    async fn bind_releases_pub_port_when_replay_bind_fails() {
        let occupied = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("occupy replay port");
        let replay_port = occupied.local_addr().expect("replay addr").port();
        let pub_port = alloc_non_ephemeral_port(1);

        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            ..KvZmqConfig::default()
        };
        let err = bind(&cfg)
            .await
            .err()
            .expect("replay port collision must fail");
        assert!(err.contains("kv-events replay failed to bind"), "{err}");
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("pub port released immediately when replay bind fails");
        drop(occupied);
    }

    #[tokio::test]
    async fn run_until_shuts_down_and_unbinds_with_active_replay_peer() {
        use tokio::{sync::oneshot, time::timeout};

        let pub_port = alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;

        let params = EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        };
        let engine = Engine::spawn(params);
        let mut observed = engine.subscribe_published();
        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            ..KvZmqConfig::default()
        };
        let bound = bind(&cfg).await.expect("bind fixed ports");
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let engine_for_pub = engine.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stops and joins publisher task"
        )]
        let publisher = tokio::spawn(async move {
            run_until(engine_for_pub, cfg, bound, async move {
                let _ = stop_rx.await;
            })
            .await
            .expect("run_until ok");
            (
                std::net::TcpListener::bind(("127.0.0.1", pub_port)).is_ok(),
                std::net::TcpListener::bind(("127.0.0.1", replay_port)).is_ok(),
            )
        });

        for i in 0..16u32 {
            let (tx, mut rx) = mpsc::unbounded_channel::<GenEvent>();
            engine.submit(NewRequest {
                request_id: format!("bp-{i}"),
                prompt_token_ids: (i * 1024..(i + 1) * 1024).collect(),
                max_new: 1,
                choice: 0,
                events: tx,
            });
            while let Some(ev) = rx.recv().await {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
            observed.next().await.expect("published batch");
        }

        let mut dealer = DealerSocket::new();
        dealer
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .expect("dealer connects");
        let mut tail_probe = ZmqMessage::from(Vec::new());
        tail_probe.push_back(15u64.to_be_bytes().to_vec().into());
        timeout(Duration::from_secs(5), async {
            loop {
                dealer.send(tail_probe.clone()).await.expect("tail probe");
                let reply = dealer.recv().await.expect("tail probe reply");
                if reply.get(2).map(|f| f.as_ref()) == Some(&15u64.to_be_bytes()[..]) {
                    let end = dealer.recv().await.expect("tail probe end");
                    assert_eq!(end.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));
                    break;
                }
                assert_eq!(reply.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("all 16 batches buffered before replay");

        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(req.clone()).await.expect("first replay req");
        dealer.send(req).await.expect("queued replay req");
        let first = timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("first replay frame before shutdown")
            .expect("first replay frame ok");
        assert_eq!(
            first.get(2).map(|f| f.as_ref()),
            Some(&0u64.to_be_bytes()[..])
        );

        let _ = stop_tx.send(());
        let (pub_free, replay_free) = timeout(Duration::from_secs(2), publisher)
            .await
            .expect("run_until must shut down promptly while replay peer is active")
            .expect("publisher task ok");
        assert!(pub_free, "PUB port must be released before yielding");
        assert!(replay_free, "ROUTER port must be released before yielding");

        drop((dealer, observed, engine));
    }

    #[tokio::test]
    async fn run_until_rejects_multi_group_engine_on_sglang_wire_and_unbinds() {
        let pub_port = alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;

        let two_groups = Engine::spawn(EngineParams {
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "mamba".to_string(),
                    sliding_window: 0,
                },
            ],
            ..EngineParams::default()
        });
        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            wire: Wire::Sglang,
            ..KvZmqConfig::default()
        };
        let bound = bind(&cfg).await.expect("bind fixed ports");
        let err = tokio::time::timeout(
            Duration::from_secs(2),
            run_until(two_groups.clone(), cfg, bound, std::future::pending()),
        )
        .await
        .expect("multi-group SGLang check must return before timeout")
        .expect_err("multi-group engine must fail on SGLang wire");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        // Immediately rebind before yielding to prove synchronous socket close.
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port must be released immediately on InvalidInput");
        std::net::TcpListener::bind(("127.0.0.1", replay_port))
            .expect("ROUTER port must be released immediately on InvalidInput");

        let vllm_bound = bind_ephemeral(true).await.expect("vllm ephemeral bind");
        run_until(
            two_groups,
            KvZmqConfig {
                wire: Wire::Vllm,
                ..KvZmqConfig::default()
            },
            vllm_bound,
            std::future::ready(()),
        )
        .await
        .expect("multi-group engine is allowed on vLLM wire");

        let single_group = Engine::spawn(EngineParams::default());
        let sglang_bound = bind_ephemeral(true).await.expect("sglang ephemeral bind");
        run_until(
            single_group,
            KvZmqConfig {
                wire: Wire::Sglang,
                ..KvZmqConfig::default()
            },
            sglang_bound,
            std::future::ready(()),
        )
        .await
        .expect("single-group engine is allowed on SGLang wire");
    }

    #[tokio::test]
    async fn run_until_rejects_engine_with_prefix_cache_disabled_and_unbinds() {
        let pub_port = alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;

        let no_cache = Engine::spawn(EngineParams {
            prefix_cache: false,
            ..EngineParams::default()
        });
        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            ..KvZmqConfig::default()
        };
        let bound = bind(&cfg).await.expect("bind fixed ports");
        let err = tokio::time::timeout(
            Duration::from_secs(2),
            run_until(no_cache.clone(), cfg, bound, std::future::pending()),
        )
        .await
        .expect("prefix-cache check must return before timeout")
        .expect_err("engine without prefix cache must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("prefix caching"), "{err}");
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port must be released immediately on InvalidInput");
        std::net::TcpListener::bind(("127.0.0.1", replay_port))
            .expect("ROUTER port must be released immediately on InvalidInput");

        let eph = bind_ephemeral(false).await.expect("ephemeral bind");
        let err = tokio::time::timeout(
            Duration::from_secs(2),
            run_on(no_cache, KvZmqConfig::default(), eph),
        )
        .await
        .expect("run_on prefix-cache check returns before timeout")
        .expect_err("run_on rejects engine without prefix cache");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[tokio::test]
    async fn run_until_rejects_out_of_range_kv_cache_groups_on_vllm_wire_and_unbinds() {
        let mamba = || KvCacheGroup {
            kind: "mamba".to_string(),
            sliding_window: 0,
        };
        for count in [0usize, 9] {
            let pub_port = alloc_non_ephemeral_port(2);
            let replay_port = pub_port + 1;
            let mut groups = Vec::with_capacity(count);
            if count > 0 {
                groups.push(KvCacheGroup::full_attention());
                groups.resize_with(count, mamba);
            }
            let engine = Engine::spawn(EngineParams {
                kv_cache_groups: groups,
                ..EngineParams::default()
            });
            let cfg = KvZmqConfig {
                port: pub_port,
                replay_port: Some(replay_port),
                wire: Wire::Vllm,
                ..KvZmqConfig::default()
            };
            let bound = bind(&cfg).await.expect("bind fixed ports");
            let err = tokio::time::timeout(
                Duration::from_secs(2),
                run_until(engine, cfg, bound, std::future::pending()),
            )
            .await
            .expect("group-count check must return before timeout")
            .expect_err("out-of-range group count must fail on vLLM wire");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
            assert!(err.to_string().contains(&format!("got {count}")), "{err}");
            std::net::TcpListener::bind(("127.0.0.1", pub_port))
                .expect("PUB port must be released immediately on InvalidInput");
            std::net::TcpListener::bind(("127.0.0.1", replay_port))
                .expect("ROUTER port must be released immediately on InvalidInput");
        }

        let mut eight = vec![KvCacheGroup::full_attention()];
        eight.resize_with(8, mamba);
        let eight_groups = Engine::spawn(EngineParams {
            kv_cache_groups: eight,
            ..EngineParams::default()
        });
        let bound = bind_ephemeral(true).await.expect("ephemeral bind");
        run_until(
            eight_groups,
            KvZmqConfig {
                wire: Wire::Vllm,
                ..KvZmqConfig::default()
            },
            bound,
            std::future::ready(()),
        )
        .await
        .expect("8 valid groups is allowed on vLLM wire");
    }

    #[tokio::test]
    async fn run_until_rejects_invalid_kv_cache_group_kinds_windows_and_layouts_and_unbinds() {
        let group = |kind: &str, sliding_window: u32| KvCacheGroup {
            kind: kind.to_string(),
            sliding_window,
        };
        let invalid_cases = [
            (vec![group("full_attntion", 0)], "unknown cache group kind"),
            (vec![group("sliding_window", 0)], "invalid sliding_window"),
            (vec![group("full_attention", 64)], "invalid sliding_window"),
            (
                vec![KvCacheGroup::full_attention(), group("mla_attention", 0)],
                "at most one group is the main-attention group",
            ),
            (vec![group("mamba", 0)], "starts with a window group"),
        ];
        for (groups, expected) in invalid_cases {
            let pub_port = alloc_non_ephemeral_port(2);
            let replay_port = pub_port + 1;
            let engine = Engine::spawn(EngineParams {
                kv_cache_groups: groups,
                ..EngineParams::default()
            });
            let cfg = KvZmqConfig {
                port: pub_port,
                replay_port: Some(replay_port),
                wire: Wire::Vllm,
                ..KvZmqConfig::default()
            };
            let bound = bind(&cfg).await.expect("bind fixed ports");
            let err = tokio::time::timeout(
                Duration::from_secs(2),
                run_until(engine, cfg, bound, std::future::pending()),
            )
            .await
            .expect("invalid group check must return before timeout")
            .expect_err("invalid cache groups must fail");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
            assert!(err.to_string().contains(expected), "{err}");
            std::net::TcpListener::bind(("127.0.0.1", pub_port))
                .expect("PUB port must be released immediately on InvalidInput");
            std::net::TcpListener::bind(("127.0.0.1", replay_port))
                .expect("ROUTER port must be released immediately on InvalidInput");
        }

        let valid_cases = [
            vec![group("sliding_window", 64)],
            vec![group("mamba", 0), KvCacheGroup::full_attention()],
        ];
        for groups in valid_cases {
            let engine = Engine::spawn(EngineParams {
                kv_cache_groups: groups,
                ..EngineParams::default()
            });
            let bound = bind_ephemeral(true).await.expect("ephemeral bind");
            run_until(
                engine,
                KvZmqConfig {
                    wire: Wire::Vllm,
                    ..KvZmqConfig::default()
                },
                bound,
                std::future::ready(()),
            )
            .await
            .expect("valid cache-group layout must succeed on vLLM wire");
        }
    }

    #[tokio::test]
    async fn run_on_exits_and_unbinds_when_engine_drops_during_stalled_replay() {
        use tokio::time::timeout;

        let pub_port = alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let params = EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        };
        let engine = Engine::spawn(params);
        let mut observed = engine.subscribe_published();
        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            ..KvZmqConfig::default()
        };
        let bound = bind(&cfg).await.expect("bind fixed ports");
        let engine_for_pub = engine.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "test drops engine and joins publisher task"
        )]
        let publisher = tokio::spawn(async move {
            run_on(engine_for_pub, cfg, bound).await.expect("run_on ok");
            (
                std::net::TcpListener::bind(("127.0.0.1", pub_port)).is_ok(),
                std::net::TcpListener::bind(("127.0.0.1", replay_port)).is_ok(),
            )
        });

        async fn submit_and_wait(engine: &Engine, id: String, tokens: Vec<u32>) {
            let (tx, mut rx) = mpsc::unbounded_channel::<GenEvent>();
            engine.submit(NewRequest {
                request_id: id,
                prompt_token_ids: tokens,
                max_new: 1,
                choice: 0,
                events: tx,
            });
            while let Some(ev) = rx.recv().await {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
        }

        // Batch 0 is large (~40 KB msgpack) to fill kernel TCP buffers quickly;
        // batches 1..=250 are small so saturating zeromq's 100k peer send queue stays light.
        submit_and_wait(&engine, "big".to_string(), (0..8_192).collect()).await;
        observed.next().await.expect("big batch published");
        for i in 1..=250u32 {
            let base = 100_000 + i * 16;
            submit_and_wait(&engine, format!("s-{i}"), (base..base + 16).collect()).await;
            observed.next().await.expect("small batch published");
        }
        let mut published_count = 251u64;

        let pub_ep = format!("tcp://127.0.0.1:{pub_port}");
        let mut sub = SubSocket::new();
        sub.subscribe("").await.expect("sub subscribes");
        sub.connect(&pub_ep).await.expect("sub connects");

        let mut last_seq = None;
        for w in 0..200u32 {
            let base = 300_000 + w * 16;
            submit_and_wait(&engine, format!("warm-{w}"), (base..base + 16).collect()).await;
            observed.next().await.expect("warm batch published");
            let expected_seq = published_count;
            published_count += 1;
            while let Ok(Ok(msg)) = timeout(Duration::from_millis(25), sub.recv()).await {
                let seq = u64::from_be_bytes(
                    msg.get(1)
                        .expect("seq frame")
                        .as_ref()
                        .try_into()
                        .expect("8-byte seq"),
                );
                if seq == expected_seq {
                    last_seq = Some(seq);
                    break;
                }
            }
            if last_seq.is_some() {
                break;
            }
        }
        let last_seq = last_seq.expect("SUB socket must receive live frames before stall");

        // Keep stalled as the sole ROUTER peer so zeromq's single-peer fast path only yields
        // Poll::Pending when its 100,000-slot peer send queue is genuinely full.
        let replay_ep = format!("tcp://127.0.0.1:{replay_port}");
        let mut stalled = DealerSocket::new();
        stalled.connect(&replay_ep).await.expect("stalled connects");
        let mut req0 = ZmqMessage::from(Vec::new());
        req0.push_back(0u64.to_be_bytes().to_vec().into());
        let mut req1 = ZmqMessage::from(Vec::new());
        req1.push_back(1u64.to_be_bytes().to_vec().into());
        for _ in 0..256 {
            stalled.send(req0.clone()).await.expect("flood start=0");
        }

        let mut stalled_epoch = None;
        for _ in 0..200 {
            for _ in 0..64 {
                stalled.send(req1.clone()).await.expect("flood start=1");
            }
            if let Ok(ep) = timeout(
                Duration::from_millis(50),
                replay_stall::wait_pending(pub_port),
            )
            .await
            {
                stalled_epoch = Some(ep);
                break;
            }
        }
        let stalled_epoch = stalled_epoch.expect("non-reading dealer must park router.send");
        tokio::task::yield_now().await;
        assert_eq!(
            replay_stall::active_epoch(pub_port),
            Some(stalled_epoch),
            "router.send must remain pending on full peer queue"
        );

        // Live PUB delivery must continue with the exact next sequence while router.send is parked.
        submit_and_wait(
            &engine,
            "live-during-stall".to_string(),
            (200_000..200_016).collect(),
        )
        .await;
        observed.next().await.expect("live batch published");
        let live = timeout(Duration::from_secs(2), sub.recv())
            .await
            .expect("SUB must receive live batch during stalled replay")
            .expect("SUB recv ok");
        assert_eq!(live.len(), 3, "[topic, seq, payload]");
        let live_seq = u64::from_be_bytes(
            live.get(1)
                .expect("live seq")
                .as_ref()
                .try_into()
                .expect("8-byte seq"),
        );
        assert_eq!(live_seq, last_seq + 1);
        let wire: WireBatch =
            rmp_serde::from_slice(live.get(2).expect("live payload")).expect("live batch decodes");
        assert!(!wire.events.is_empty());
        assert_eq!(
            replay_stall::active_epoch(pub_port),
            Some(stalled_epoch),
            "same router.send future must remain parked across live publication"
        );

        drop((observed, engine));
        let (pub_free, replay_free) = timeout(Duration::from_secs(2), publisher)
            .await
            .expect("run_on must exit promptly when engine drops during stalled replay")
            .expect("publisher task ok");
        assert!(pub_free, "PUB port must be released before yielding");
        assert!(replay_free, "ROUTER port must be released before yielding");
        assert_eq!(replay_stall::active_epoch(pub_port), None);
        drop((stalled, sub));
    }

    #[tokio::test]
    async fn serve_binds_configured_ports_and_answers_replay_probe() {
        use tokio::time::timeout;

        let pub_port = alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let engine = Engine::spawn(EngineParams::default());
        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            ..KvZmqConfig::default()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "publisher ends once test drops engine"
        )]
        let publisher = tokio::spawn(serve(engine.clone(), cfg));

        let endpoint = format!("tcp://127.0.0.1:{replay_port}");
        let mut dealer = DealerSocket::new();
        timeout(Duration::from_secs(2), async {
            while dealer.connect(&endpoint).await.is_err() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dealer connects to serve replay port");
        let mut request = ZmqMessage::from(Vec::new());
        request.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(request).await.expect("probe request");
        let reply = timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("probe reply before timeout")
            .expect("probe reply ok");
        assert_eq!(reply.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));

        drop(engine);
        timeout(Duration::from_secs(2), publisher)
            .await
            .expect("serve exits before timeout")
            .expect("serve task ok");
    }

    #[tokio::test]
    async fn run_until_rejects_window_only_sglang_and_accepts_main_kinds() {
        let group = |kind: &str, sliding_window: u32| KvCacheGroup {
            kind: kind.to_string(),
            sliding_window,
        };
        for kind in KvCacheGroup::WINDOW_KINDS {
            let pub_port = alloc_non_ephemeral_port(2);
            let replay_port = pub_port + 1;
            let engine = Engine::spawn(EngineParams {
                kv_cache_groups: vec![group(kind, 64)],
                ..EngineParams::default()
            });
            let cfg = KvZmqConfig {
                port: pub_port,
                replay_port: Some(replay_port),
                wire: Wire::Sglang,
                ..KvZmqConfig::default()
            };
            let bound = bind(&cfg).await.expect("bind fixed ports");
            let err = tokio::time::timeout(
                Duration::from_secs(2),
                run_until(engine, cfg, bound, std::future::pending()),
            )
            .await
            .expect("window-only SGLang check returns before timeout")
            .expect_err("window-only engine must fail on SGLang wire");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
            assert!(err.to_string().contains("main-attention"), "{err}");
            std::net::TcpListener::bind(("127.0.0.1", pub_port))
                .expect("PUB port released immediately on InvalidInput");
            std::net::TcpListener::bind(("127.0.0.1", replay_port))
                .expect("ROUTER port released immediately on InvalidInput");
        }
        for kind in KvCacheGroup::MAIN_KINDS {
            let engine = Engine::spawn(EngineParams {
                kv_cache_groups: vec![group(kind, 0)],
                ..EngineParams::default()
            });
            let bound = bind_ephemeral(false).await.expect("ephemeral bind");
            run_until(
                engine,
                KvZmqConfig {
                    wire: Wire::Sglang,
                    ..KvZmqConfig::default()
                },
                bound,
                std::future::ready(()),
            )
            .await
            .expect("single main-attention group is valid on SGLang wire");
        }
    }

    #[tokio::test]
    async fn check_compat_and_bind_checked_reject_zero_block_size() {
        let groups = vec![KvCacheGroup::full_attention()];
        let err = crate::kv_zmq::check_compat(true, 0, &groups, Wire::Vllm)
            .expect_err("block_size == 0 must fail check_compat");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("--block-size"), "{err}");
        crate::kv_zmq::check_compat(true, 16, &groups, Wire::Vllm)
            .expect("positive block_size passes check_compat");

        let pub_port = alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let params = EngineParams {
            block_size: 0,
            ..EngineParams::default()
        };
        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            ..KvZmqConfig::default()
        };
        let err = crate::kv_zmq::bind_checked(&params, Ok(Some(cfg.clone())))
            .await
            .err()
            .expect("bind_checked must reject block_size == 0");
        assert!(err.contains("--block-size"), "{err}");
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port stays unbound on block_size == 0");
        std::net::TcpListener::bind(("127.0.0.1", replay_port))
            .expect("ROUTER port stays unbound on block_size == 0");

        let engine = Engine::spawn(params);
        let bound = bind(&cfg).await.expect("bind fixed ports");
        let err = tokio::time::timeout(Duration::from_secs(2), run_on(engine, cfg, bound))
            .await
            .expect("run_on block_size == 0 returns before timeout")
            .expect_err("run_on must reject block_size == 0");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("--block-size"), "{err}");
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port released immediately on run_on block_size == 0");
        std::net::TcpListener::bind(("127.0.0.1", replay_port))
            .expect("ROUTER port released immediately on run_on block_size == 0");
    }

    #[tokio::test]
    async fn close_all_and_kv_publisher_guard_unbind_and_abort_on_drop() {
        use tokio::time::timeout;

        let base = alloc_non_ephemeral_port(4);
        let mut bounds = Vec::new();
        for i in 0..2u16 {
            let cfg = KvZmqConfig {
                port: base + i,
                replay_port: Some(base + 2 + i),
                ..KvZmqConfig::default()
            };
            let bound = bind(&cfg).await.expect("bind rank ports");
            bounds.push((cfg, bound));
        }
        close_all(bounds).await;
        for port in base..base + 4 {
            std::net::TcpListener::bind(("127.0.0.1", port))
                .expect("close_all must release port synchronously");
        }

        let engine = Engine::spawn(EngineParams::default());
        let base = alloc_non_ephemeral_port(4);
        let mut pairs = Vec::new();
        for i in 0..2u16 {
            let cfg = KvZmqConfig {
                port: base + i,
                replay_port: Some(base + 2 + i),
                dp_rank: Some(i32::from(i)),
                ..KvZmqConfig::default()
            };
            let bound = bind(&cfg).await.expect("bind rank ports");
            pairs.push((engine.clone(), (cfg, bound)));
        }
        let guard = KvPublisherGuard::spawn(pairs);
        let mut dealer = DealerSocket::new();
        dealer
            .connect(&format!("tcp://127.0.0.1:{}", base + 2))
            .await
            .expect("dealer connects");
        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(req.clone()).await.expect("probe");
        let reply = timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("probe reply before timeout")
            .expect("probe reply ok");
        assert_eq!(reply.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));

        timeout(Duration::from_secs(2), guard.stop())
            .await
            .expect("guard.stop completes promptly");
        for port in base..base + 4 {
            std::net::TcpListener::bind(("127.0.0.1", port))
                .expect("guard.stop must unbind all ports synchronously");
        }
        drop(dealer);

        let drop_base = alloc_non_ephemeral_port(2);
        let drop_cfg = KvZmqConfig {
            port: drop_base,
            replay_port: Some(drop_base + 1),
            ..KvZmqConfig::default()
        };
        let drop_bound = bind(&drop_cfg).await.expect("bind drop test ports");
        let guard = KvPublisherGuard::spawn(vec![(engine.clone(), (drop_cfg, drop_bound))]);
        let mut dealer = DealerSocket::new();
        dealer
            .connect(&format!("tcp://127.0.0.1:{}", drop_base + 1))
            .await
            .expect("dealer connects");
        dealer.send(req).await.expect("probe");
        timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("probe before drop")
            .expect("probe ok");
        drop(dealer);
        drop(guard);

        timeout(Duration::from_secs(2), async {
            loop {
                let p0 = std::net::TcpListener::bind(("127.0.0.1", drop_base));
                let p1 = std::net::TcpListener::bind(("127.0.0.1", drop_base + 1));
                if p0.is_ok() && p1.is_ok() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dropping KvPublisherGuard must abort task and release ports while engine lives");
        drop(engine);
    }

    #[test]
    fn kv_publisher_guard_spawn_subscribes_synchronously_before_first_poll() {
        use engine_servicer::kv_wire::{WireEvent, WireTokens};

        let engine_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("engine runtime");
        let pub_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("publisher runtime");

        let (engine, mut observed) = engine_rt.block_on(async {
            let params = EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                ..EngineParams::default()
            };
            let engine = Engine::spawn(params);
            let observed = engine.subscribe_published();
            (engine, observed)
        });

        let pub_port = alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let cfg = KvZmqConfig {
            port: pub_port,
            replay_port: Some(replay_port),
            ..KvZmqConfig::default()
        };
        let bound = pub_rt.block_on(bind(&cfg)).expect("bind fixed ports");

        let guard = {
            let _enter = pub_rt.enter();
            KvPublisherGuard::spawn(vec![(engine.clone(), (cfg, bound))])
        };

        let prompt: Vec<u32> = (100..132).collect();
        engine_rt.block_on(async {
            let (tx, mut rx) = mpsc::unbounded_channel::<GenEvent>();
            engine.submit(NewRequest {
                request_id: "sync-sub-0".to_string(),
                prompt_token_ids: prompt.clone(),
                max_new: 1,
                choice: 0,
                events: tx,
            });
            while let Some(ev) = rx.recv().await {
                if matches!(ev, GenEvent::Done { .. }) {
                    break;
                }
            }
            observed.next().await.expect("engine published batch");
        });

        pub_rt.block_on(async move {
            let mut dealer = DealerSocket::new();
            dealer
                .connect(&format!("tcp://127.0.0.1:{replay_port}"))
                .await
                .expect("dealer connects");
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(0u64.to_be_bytes().to_vec().into());
            let first = tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    dealer.send(req.clone()).await.expect("replay req");
                    let reply = dealer.recv().await.expect("replay reply");
                    if reply.get(2).map(|f| f.as_ref()) != Some(&END_SEQ[..]) {
                        break reply;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("batch emitted before first publisher poll must be replayed");
            assert_eq!(
                first.get(2).map(|f| f.as_ref()),
                Some(&0u64.to_be_bytes()[..])
            );
            let wire: WireBatch =
                rmp_serde::from_slice(first.get(3).expect("payload")).expect("decodes");
            let stored_tokens: Vec<u32> = wire
                .events
                .iter()
                .filter_map(|e| match e {
                    WireEvent::BlockStored(b) => match &b.token_ids {
                        WireTokens::Ids(ids) => Some(ids.as_slice()),
                        WireTokens::Bigrams(_) => None,
                    },
                    _ => None,
                })
                .flatten()
                .copied()
                .collect();
            assert_eq!(stored_tokens, prompt);
            let end = dealer.recv().await.expect("end marker");
            assert_eq!(end.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));
            guard.stop().await;
            drop(dealer);
        });
        drop((observed, engine));
    }
}
