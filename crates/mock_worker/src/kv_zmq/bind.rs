use engine_zmq_client::protocol::handshake::KvEventsConfig;
use zeromq::{prelude::Socket, PubSocket, RouterSocket};

use super::KvZmqConfig;

/// Bound PUB and optional replay ROUTER sockets, decoupled from transport types.
pub struct BoundPublisher {
    endpoint: String,
    replay_endpoint: Option<String>,
    pub(super) publisher: PubSocket,
    pub(super) replay: Option<RouterSocket>,
}

impl BoundPublisher {
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn replay_endpoint(&self) -> Option<&str> {
        self.replay_endpoint.as_deref()
    }

    pub fn handshake_config(&self, cfg: &KvZmqConfig) -> KvEventsConfig {
        KvEventsConfig {
            enable_kv_cache_events: true,
            publisher: "zmq".to_string(),
            endpoint: self.endpoint.clone(),
            replay_endpoint: self.replay_endpoint.clone(),
            buffer_steps: u32::try_from(cfg.buffer_steps.max(1)).unwrap_or(u32::MAX),
            hwm: 0,
            max_queue_size: 0,
            topic: cfg.topic.clone(),
        }
    }

    pub(crate) async fn close(self) {
        let _ = self.publisher.close().await;
        if let Some(router) = self.replay {
            let _ = router.close().await;
        }
    }
}

/// Bind PUB and optional replay ROUTER sockets on the configured host and ports.
pub async fn bind(cfg: &KvZmqConfig) -> Result<BoundPublisher, String> {
    let (mut publisher, target) = (PubSocket::new(), cfg.pub_endpoint());
    let endpoint = publisher
        .bind(&target)
        .await
        .map_err(|e| format!("kv-events publisher failed to bind {target}: {e}"))?
        .to_string();
    let (mut replay, mut replay_endpoint) = (None, None);
    if let Some(target) = cfg.replay_endpoint() {
        let mut router = RouterSocket::new();
        match router.bind(&target).await {
            Ok(b) => (replay, replay_endpoint) = (Some(router), Some(b.to_string())),
            Err(e) => {
                let _ = publisher.close().await;
                return Err(format!("kv-events replay failed to bind {target}: {e}"));
            }
        }
    }
    Ok(BoundPublisher {
        endpoint,
        replay_endpoint,
        publisher,
        replay,
    })
}

/// Bind a PUB socket and optional replay ROUTER socket on `tcp://127.0.0.1:0`.
pub async fn bind_ephemeral(replay: bool) -> Result<BoundPublisher, String> {
    bind(&KvZmqConfig {
        replay_port: replay.then_some(0),
        ..KvZmqConfig::default()
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, time::Duration};

    use engine_servicer::kv_wire::{Normalizer, WireBatch};
    use futures::StreamExt;
    use tokio::sync::mpsc;
    use zeromq::{
        prelude::{Socket, SocketRecv, SocketSend},
        DealerSocket, ZmqMessage,
    };

    use super::*;
    use crate::{
        engine::{Engine, EngineParams, GenEvent, NewRequest, TimingModel},
        kv_zmq::{run_on, END_SEQ},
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
        let hs = first.handshake_config(&cfg);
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
        assert_eq!(first.handshake_config(&zero_cfg).buffer_steps, 1);

        let no_replay = bind_ephemeral(false).await.expect("pub-only bind");
        parse_loopback_port(no_replay.endpoint());
        assert_eq!(no_replay.replay_endpoint(), None);
        assert_eq!(no_replay.handshake_config(&cfg).replay_endpoint, None);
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
        publisher.await.expect("publisher exits cleanly");
    }

    #[tokio::test]
    async fn bind_releases_pub_port_when_replay_bind_fails() {
        let occupied = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("occupy replay port");
        let replay_port = occupied.local_addr().expect("replay addr").port();
        let free = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("reserve pub port");
        let pub_port = free.local_addr().expect("pub addr").port();
        drop(free);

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
        tokio::net::TcpListener::bind(("127.0.0.1", pub_port))
            .await
            .expect("pub port released immediately when replay bind fails");
        drop(occupied);
    }

    #[tokio::test]
    async fn run_until_shuts_down_and_unbinds_with_active_replay_peer() {
        use tokio::{net::TcpListener, sync::oneshot, time::timeout};

        use crate::kv_zmq::run_until;

        let pub_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("pub port");
        let replay_guard = std::net::TcpListener::bind("127.0.0.1:0").expect("replay port");
        let pub_port = pub_guard.local_addr().expect("pub addr").port();
        let replay_port = replay_guard.local_addr().expect("replay addr").port();
        drop((pub_guard, replay_guard));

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
        #[expect(
            clippy::disallowed_methods,
            reason = "test stops and joins publisher task"
        )]
        let publisher = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
            let _ = stop_rx.await;
        }));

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
        let mut probe = ZmqMessage::from(Vec::new());
        probe.push_back(u64::MAX.to_be_bytes().to_vec().into());
        dealer.send(probe).await.expect("probe send");
        let probe_reply = timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("probe reply before timeout")
            .expect("probe reply ok");
        assert_eq!(probe_reply.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));

        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(req).await.expect("replay request");

        let _ = stop_tx.send(());
        timeout(Duration::from_secs(2), publisher)
            .await
            .expect("run_until must shut down promptly while replay peer is active")
            .expect("publisher task ok");

        TcpListener::bind(("127.0.0.1", pub_port))
            .await
            .expect("PUB port released immediately after shutdown");
        TcpListener::bind(("127.0.0.1", replay_port))
            .await
            .expect("ROUTER port released immediately after shutdown");
        drop((dealer, observed, engine));
    }
}
