use std::{io::ErrorKind, time::Duration};

use anyhow::{anyhow, Context as _};
use engine_servicer::kv_events::{KvEventRelay, RankSource, RelayConfig};
use futures::StreamExt;
use mock_worker::{
    engine::{
        fleet_engines, CacheTruth, Engine, EngineParams, ErrorCause, FaultScope, FaultStatus,
        GenEvent, NewRequest, RequestFault, TimingModel,
    },
    kv_zmq::{bind_ephemeral, run_until, KvZmqConfig},
};
use smg_grpc_client::common_proto::SubscribeKvEventsRequest;
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    DealerSocket, ZmqMessage,
};

const END_SEQ: [u8; 8] = [0xff; 8];
const BUFFER_STEPS: usize = 64;

fn fast_params() -> EngineParams {
    EngineParams {
        block_size: 16,
        kv_capacity_tokens: 16 * 1024,
        prefix_cache: true,
        timing: TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        },
        ..EngineParams::default()
    }
}

async fn run_request(engine: &Engine, id: &str, base_tok: u32) -> anyhow::Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    engine.submit(NewRequest {
        request_id: id.to_string(),
        prompt_token_ids: (base_tok..base_tok + 64).collect(),
        max_new: 1,
        choice: 0,
        events: tx,
    });
    let (mut tokens, mut reason) = (0usize, None);
    timeout(Duration::from_secs(5), async {
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Token { .. } => tokens += 1,
                GenEvent::Done { finish_reason, .. } => {
                    reason = Some(finish_reason);
                    break;
                }
            }
        }
    })
    .await
    .context("request finishes")?;
    assert_eq!((tokens, reason), (1, Some("length")), "request {id}");
    Ok(())
}

async fn dealer_replay(dealer: &mut DealerSocket, start: u64) -> anyhow::Result<Vec<u64>> {
    let mut req = ZmqMessage::from(Vec::new());
    req.push_back(start.to_be_bytes().to_vec().into());
    dealer.send(req).await.context("send replay req")?;
    let mut seqs = Vec::new();
    loop {
        let reply = timeout(Duration::from_secs(5), dealer.recv())
            .await
            .context("replay reply timeout")?
            .context("replay reply")?;
        let raw = reply.get(2).context("seq frame")?;
        if raw.as_ref() == END_SEQ {
            break;
        }
        let bytes: [u8; 8] = raw
            .as_ref()
            .try_into()
            .map_err(|_| anyhow!("seq frame is not 8 bytes"))?;
        seqs.push(u64::from_be_bytes(bytes));
    }
    Ok(seqs)
}

/// Runs requests until the relay reads one's batch live, then waits for the newest sequence: the
/// relay may never read the first batches, so its count of batches can stay below what was sent.
async fn warm_up(engine: &Engine, relay: &KvEventRelay) -> anyhow::Result<()> {
    let mut batches = relay.subscribe(SubscribeKvEventsRequest::default())?;
    let mut next = async || {
        batches
            .next()
            .await
            .context("relay stream open")?
            .context("batch")
    };
    timeout(Duration::from_secs(10), async {
        let mut submitted = 0;
        let mut read = None;
        while read.is_none() {
            anyhow::ensure!(submitted < BUFFER_STEPS as u64, "no batch read live");
            let base_tok = submitted as u32 * 64;
            run_request(engine, &format!("warm-{submitted}"), base_tok).await?;
            submitted += 1;
            read = timeout(Duration::from_millis(50), async {
                loop {
                    let batch = next().await?;
                    if !batch.replayed {
                        return anyhow::Ok(batch.sequence_number);
                    }
                }
            })
            .await
            .ok()
            .transpose()?;
        }
        while read < Some(submitted - 1) {
            read = Some(next().await?.sequence_number);
        }
        Ok(())
    })
    .await
    .context("relay reads the newest batch")?
}

struct RelayHarness {
    engine: Engine,
    relay: std::sync::Arc<KvEventRelay>,
    dealer: DealerSocket,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
}

impl RelayHarness {
    async fn start(replay_timeout: Duration, replay_idle: Duration) -> anyhow::Result<Self> {
        let engine = Engine::spawn(fast_params());
        let cfg = KvZmqConfig {
            topic: "kv".to_string(),
            buffer_steps: BUFFER_STEPS,
            ..KvZmqConfig::default()
        };
        let bound = bind_ephemeral(true)
            .await
            .map_err(|e| anyhow!("bind ephemeral: {e}"))?;
        let pub_ep = bound.endpoint().to_string();
        let rep_ep = bound
            .replay_endpoint()
            .context("replay endpoint")?
            .to_string();
        let (stop, stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "harness stops and joins task")]
        let task = tokio::spawn(run_until(engine.clone(), cfg, bound, async move {
            let _ = stop_rx.await;
        }));

        let relay = KvEventRelay::new(RelayConfig {
            sources: vec![RankSource {
                rank: 0,
                endpoint: pub_ep,
                replay_endpoint: Some(rep_ep.clone()),
                topic: None,
            }],
            topic: "kv".to_string(),
            history_batches: 1024,
            history_bytes: 16 << 20,
            replay_timeout,
            replay_idle,
            load_tick: Duration::from_secs(60),
            heartbeat_interval: Duration::from_secs(60),
            heartbeat_backoff: Duration::from_secs(60),
        });
        relay.start();
        timeout(Duration::from_secs(5), async {
            while !relay.subscribed() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .context("relay subscribed")?;

        let mut dealer = DealerSocket::new();
        dealer.connect(&rep_ep).await.context("dealer connect")?;

        warm_up(&engine, &relay).await?;

        Ok(Self {
            engine,
            relay,
            dealer,
            stop,
            task,
        })
    }

    async fn shutdown(self) -> anyhow::Result<()> {
        drop(self.relay);
        let _ = self.stop.send(());
        self.task
            .await
            .context("publisher join")?
            .context("publisher clean")?;
        Ok(())
    }
}

#[tokio::test]
async fn public_fault_controls_and_fleet_lookup_are_callable_externally() {
    let tag = format!("external-fault-api-{}", std::process::id());
    let engine = Engine::spawn_named(fast_params(), tag.clone(), true);
    assert_eq!(engine.name(), tag);
    assert!(fleet_engines().iter().any(|e| e.name() == tag));

    engine.fault_drop(1);
    engine.fault_drop_unreplayable(2);
    engine.fault_duplicate(3);
    engine.fault_swap(4);
    engine.fault_cut_streams();
    engine.fault_delay_ms(5);
    engine.fault_admit_delay_ms(6);
    engine.fault_admit_per_sec(7);
    engine.fault_cold_shape_ms(8);
    engine.fault_load_lag_ms(9);
    engine.fault_load_freeze(true);
    engine.fault_load_fail(503).expect("armed");
    engine.fault_load_mute(true);
    engine.fault_replay_page_cap(Some(2));
    engine.fault_replay_drop(3);
    engine.pause();
    let fault = RequestFault {
        status: 500,
        stall: Duration::from_millis(10),
        after_tokens: Some(1),
        finish_error: false,
        error: Some(ErrorCause {
            code: "validation_error".into(),
            message: "injected".into(),
            retryable: false,
        }),
        scope: FaultScope::Requests(2),
    };
    engine.fault_fail(Some(fault.clone())).expect("armed");

    let status: FaultStatus = engine.fault_status();
    assert_eq!(status.drop_pending, 1);
    assert_eq!(status.drop_unreplayable_pending, 2);
    assert_eq!(status.duplicate_pending, 3);
    assert_eq!(status.swap_pending, 4);
    assert_eq!(status.delay_ms, 5);
    assert_eq!(status.admit_delay_ms, 6);
    assert_eq!(status.admit_per_sec, 7);
    assert_eq!(status.cold_shape_ms, 8);
    assert_eq!(status.load_lag_ms, 9);
    assert!(status.load_frozen);
    assert_eq!(status.load_fail_status, 503);
    assert!(status.load_muted);
    assert_eq!(status.replay_page_cap, Some(2));
    assert_eq!(status.replay_drop_pending, 3);
    assert!(status.paused);
    assert_eq!(status.fail, Some(fault));

    engine.fault_drop(0);
    engine.fault_drop_unreplayable(0);
    engine.fault_duplicate(0);
    engine.fault_swap(0);
    engine.fault_delay_ms(0);
    engine.fault_admit_delay_ms(0);
    engine.fault_admit_per_sec(0);
    engine.fault_cold_shape_ms(0);
    engine.fault_load_lag_ms(0);
    engine.fault_load_freeze(false);
    engine.fault_load_fail(0).expect("cleared");
    engine.fault_load_mute(false);
    engine.fault_replay_page_cap(None);
    engine.fault_replay_drop(0);
    engine.fault_fail(None).expect("armed");
    engine.resume();

    let truth: CacheTruth = engine.cached_tokens_for(&(0..32).collect::<Vec<_>>());
    assert_eq!(truth.block_size, 16);
    let _ = engine.load_truth();
    engine.restart_publisher().await.expect("applied");
    engine.restart_publisher_at(25).await.expect("applied");
    assert_eq!(engine.fault_status().generation, 2);
    let reserved = engine.restart_publisher_at(u64::MAX).await;
    assert_eq!(
        reserved.expect_err("the end marker").kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(engine.fault_status().generation, 2);
}

#[tokio::test]
async fn fault_2_unreplayable_gap_reports_lost_batch_to_servicer_relay() -> anyhow::Result<()> {
    let harness =
        RelayHarness::start(Duration::from_millis(250), Duration::from_millis(80)).await?;
    let before = harness.relay.counts();

    harness.engine.fault_drop_unreplayable(1);
    run_request(&harness.engine, "lost", 10_000).await?;
    run_request(&harness.engine, "after", 20_000).await?;

    timeout(Duration::from_secs(5), async {
        while harness.relay.counts().gap_batches_lost == before.gap_batches_lost {
            tokio::task::yield_now().await;
        }
    })
    .await
    .context("relay records lost unreplayable gap")?;

    let after = harness.relay.counts();
    assert!(after.publisher_gaps > before.publisher_gaps);
    assert_eq!(after.gap_batches_lost, before.gap_batches_lost + 1);
    assert_eq!(harness.engine.fault_status().dropped_unreplayable_total, 1);

    harness.shutdown().await
}

#[tokio::test]
async fn fault_6_restart_publisher_at_past_cursor_on_servicer_relay() -> anyhow::Result<()> {
    let mut harness =
        RelayHarness::start(Duration::from_millis(250), Duration::from_millis(80)).await?;
    let before = harness.relay.counts();

    let cursor = *dealer_replay(&mut harness.dealer, 0)
        .await?
        .last()
        .context("warm-up batches buffered")?;
    let jump = cursor + 50;
    harness.engine.restart_publisher_at(jump).await?;
    assert_eq!(
        dealer_replay(&mut harness.dealer, 0).await?,
        Vec::<u64>::new()
    );

    run_request(&harness.engine, "post-jump", 30_000).await?;

    timeout(Duration::from_secs(5), async {
        while harness.relay.counts().relayed <= before.relayed {
            tokio::task::yield_now().await;
        }
    })
    .await
    .context("relay observes the batch past its cursor")?;

    let after = harness.relay.counts();
    assert!(after.publisher_gaps > before.publisher_gaps);
    assert!(after.gap_batches_lost > before.gap_batches_lost);
    assert_eq!(dealer_replay(&mut harness.dealer, 0).await?, vec![jump]);

    harness.shutdown().await
}

#[tokio::test]
async fn multipage_replay_page_cap_recovers_all_batches_through_servicer_relay(
) -> anyhow::Result<()> {
    let harness =
        RelayHarness::start(Duration::from_millis(500), Duration::from_millis(80)).await?;
    let before = harness.relay.counts();

    harness.engine.fault_replay_page_cap(Some(2));
    harness.engine.fault_drop(5);
    for i in 0..6u32 {
        run_request(&harness.engine, &format!("page-{i}"), 40_000 + i * 64).await?;
    }

    timeout(Duration::from_secs(5), async {
        while harness.relay.counts().relayed < before.relayed + 6
            || harness.relay.counts().gap_batches_recovered < before.gap_batches_recovered + 5
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .context("relay recovers all 5 dropped batches across multiple pages")?;

    let after = harness.relay.counts();
    assert!(after.publisher_gaps > before.publisher_gaps);
    assert_eq!(
        after.gap_batches_recovered,
        before.gap_batches_recovered + 5
    );
    assert_eq!(after.gap_batches_lost, before.gap_batches_lost);

    harness.shutdown().await
}

#[tokio::test]
async fn replay_drop_forces_timeout_then_subsequent_gap_recovers_through_servicer_relay(
) -> anyhow::Result<()> {
    let harness =
        RelayHarness::start(Duration::from_millis(120), Duration::from_millis(60)).await?;
    let before = harness.relay.counts();

    harness.engine.fault_replay_drop(1);
    harness.engine.fault_drop(1);
    run_request(&harness.engine, "drop-1", 50_000).await?;
    run_request(&harness.engine, "trigger-1", 51_000).await?;

    timeout(Duration::from_secs(5), async {
        while harness.relay.counts().gap_batches_lost == before.gap_batches_lost {
            tokio::task::yield_now().await;
        }
    })
    .await
    .context("dropped replay request times out")?;

    assert_eq!(harness.engine.fault_status().replay_drop_pending, 0);
    assert_eq!(harness.engine.fault_status().replay_dropped_total, 1);

    let mid = harness.relay.counts();
    harness.engine.fault_drop(1);
    run_request(&harness.engine, "drop-2", 52_000).await?;
    run_request(&harness.engine, "trigger-2", 53_000).await?;

    timeout(Duration::from_secs(5), async {
        while harness.relay.counts().gap_batches_recovered == mid.gap_batches_recovered {
            tokio::task::yield_now().await;
        }
    })
    .await
    .context("subsequent replay recovers once drop count drains")?;

    let after = harness.relay.counts();
    assert_eq!(after.gap_batches_recovered, mid.gap_batches_recovered + 1);
    assert_eq!(after.gap_batches_lost, mid.gap_batches_lost);

    harness.shutdown().await
}
