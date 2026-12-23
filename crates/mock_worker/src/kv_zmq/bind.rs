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

fn advertised_endpoint(ep: &str) -> String {
    if let Some(p) = ep.strip_prefix("tcp://0.0.0.0:") {
        return format!("tcp://127.0.0.1:{p}");
    }
    ep.strip_prefix("tcp://[::]:")
        .map_or_else(|| ep.to_string(), |p| format!("tcp://[::1]:{p}"))
}

impl BoundPublisher {
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn replay_endpoint(&self) -> Option<&str> {
        self.replay_endpoint.as_deref()
    }

    /// Build the handshake [`KvEventsConfig`], rewriting wildcard bind hosts to loopback.
    pub fn handshake_config(&self, cfg: &KvZmqConfig) -> KvEventsConfig {
        KvEventsConfig {
            enable_kv_cache_events: true,
            publisher: "zmq".to_string(),
            endpoint: advertised_endpoint(&self.endpoint),
            replay_endpoint: self.replay_endpoint.as_deref().map(advertised_endpoint),
            buffer_steps: u32::try_from(cfg.buffer_steps.max(1)).unwrap_or(u32::MAX),
            hwm: 0,
            max_queue_size: 0,
            topic: cfg.topic.clone(),
        }
    }

    pub async fn close(self) {
        let _ = self.publisher.close().await;
        if let Some(router) = self.replay {
            let _ = router.close().await;
        }
    }
}

/// Bind PUB and optional replay ROUTER sockets on the configured host and ports.
pub async fn bind(cfg: &KvZmqConfig) -> Result<BoundPublisher, String> {
    let (mut publisher, ep) = (PubSocket::new(), cfg.pub_endpoint());
    let endpoint = match publisher.bind(&ep).await {
        Ok(b) => b.to_string(),
        Err(e) => return Err(format!("kv-events publisher failed to bind {ep}: {e}")),
    };
    let mut out = BoundPublisher {
        endpoint,
        replay_endpoint: None,
        publisher,
        replay: None,
    };
    if let Some(ep) = cfg.replay_endpoint() {
        let mut router = RouterSocket::new();
        match router.bind(&ep).await {
            Ok(b) => (out.replay, out.replay_endpoint) = (Some(router), Some(b.to_string())),
            Err(e) => {
                out.close().await;
                return Err(format!("kv-events replay failed to bind {ep}: {e}"));
            }
        }
    }
    Ok(out)
}

/// Bind a PUB socket and optional replay ROUTER socket on `tcp://127.0.0.1:0`.
pub async fn bind_ephemeral(replay: bool) -> Result<BoundPublisher, String> {
    let mut cfg = KvZmqConfig::default();
    if !replay {
        cfg.replay_port = None;
    }
    bind(&cfg).await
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
    async fn handshake_config_rewrites_wildcard_endpoints_to_loopback() {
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
        let hs_v4 = bound_v4.handshake_config(&cfg);
        assert_eq!(hs_v4.endpoint, format!("tcp://127.0.0.1:{pub_port_v4}"));
        assert_eq!(
            hs_v4.replay_endpoint.as_deref(),
            Some(format!("tcp://127.0.0.1:{replay_port_v4}").as_str())
        );
        bound_v4.close().await;

        let synth_v6 = BoundPublisher {
            endpoint: "tcp://[::]:19100".to_string(),
            replay_endpoint: Some("tcp://[::]:19110".to_string()),
            publisher: PubSocket::new(),
            replay: None,
        };
        let hs_v6_synth = synth_v6.handshake_config(&cfg);
        assert_eq!(hs_v6_synth.endpoint, "tcp://[::1]:19100");
        assert_eq!(
            hs_v6_synth.replay_endpoint.as_deref(),
            Some("tcp://[::1]:19110")
        );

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
            let hs_v6 = bound_v6.handshake_config(&cfg_v6);
            assert_eq!(hs_v6.endpoint, format!("tcp://[::1]:{pub_port_v6}"));
            assert_eq!(
                hs_v6.replay_endpoint.as_deref(),
                Some(format!("tcp://[::1]:{replay_port_v6}").as_str())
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
        for count in [0usize, 9] {
            let pub_port = alloc_non_ephemeral_port(2);
            let replay_port = pub_port + 1;
            let engine = Engine::spawn(EngineParams {
                kv_cache_groups: vec![KvCacheGroup::full_attention(); count],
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

        let eight_groups = Engine::spawn(EngineParams {
            kv_cache_groups: vec![KvCacheGroup::full_attention(); 8],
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
        .expect("8 groups is allowed on vLLM wire");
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

        let replay_ep = format!("tcp://127.0.0.1:{replay_port}");
        let mut probe = DealerSocket::new();
        probe.connect(&replay_ep).await.expect("probe connects");
        let mut tail_probe = ZmqMessage::from(Vec::new());
        tail_probe.push_back(250u64.to_be_bytes().to_vec().into());
        timeout(Duration::from_secs(5), async {
            loop {
                probe.send(tail_probe.clone()).await.expect("tail probe");
                let reply = probe.recv().await.expect("tail reply");
                if reply.get(2).map(|f| f.as_ref()) == Some(&250u64.to_be_bytes()[..]) {
                    let end = probe.recv().await.expect("tail end");
                    assert_eq!(end.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));
                    break;
                }
                assert_eq!(reply.get(2).map(|f| f.as_ref()), Some(&END_SEQ[..]));
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("all 251 batches buffered");

        let mut stalled = DealerSocket::new();
        stalled.connect(&replay_ep).await.expect("stalled connects");
        let mut req0 = ZmqMessage::from(Vec::new());
        req0.push_back(0u64.to_be_bytes().to_vec().into());
        let mut req1 = ZmqMessage::from(Vec::new());
        req1.push_back(1u64.to_be_bytes().to_vec().into());
        for _ in 0..256 {
            stalled.send(req0.clone()).await.expect("flood start=0");
        }

        let mut end_req = ZmqMessage::from(Vec::new());
        end_req.push_back(999u64.to_be_bytes().to_vec().into());
        let mut blocked = false;
        for _ in 0..100 {
            for _ in 0..64 {
                stalled.send(req1.clone()).await.expect("flood start=1");
            }
            probe.send(end_req.clone()).await.expect("probe send");
            if timeout(Duration::from_millis(100), probe.recv())
                .await
                .is_err()
            {
                blocked = true;
                break;
            }
        }
        assert!(blocked, "non-reading dealer must block router.send");

        // Enqueue one more batch while router.send is blocked, then drop the engine.
        submit_and_wait(&engine, "late".to_string(), (200_000..200_016).collect()).await;
        observed.next().await.expect("late batch published");
        drop((observed, engine));

        let (pub_free, replay_free) = timeout(Duration::from_secs(2), publisher)
            .await
            .expect("run_on must exit promptly when engine drops during stalled replay")
            .expect("publisher task ok");
        assert!(pub_free, "PUB port must be released before yielding");
        assert!(replay_free, "ROUTER port must be released before yielding");
        drop((stalled, probe));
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
}
