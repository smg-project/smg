//! Host copies and caps on single cache groups: what the engine holds is what its KV events say.

use anyhow::{ensure, Context as _, Result};
use engine_servicer::{
    kv_events::{KvEventRelay, RankSource, RelayConfig},
    kv_state::LiveState,
    kv_wire::{Normalizer, WireBatch, WireEvent, WireTokens},
};
use futures::stream::BoxStream;
use rmpv::Value;
use smg_grpc_client::common_proto::{
    kv_cache_event::Data, KvBlocksStored, KvCacheEvent, KvCacheTier, KvEventBatch,
    SubscribeKvEventsRequest,
};
use tokio::{
    task::{yield_now, JoinHandle},
    time::timeout,
};

use super::*;
use crate::kv_zmq::{bind_ephemeral, encode_batch, run_until, KvZmqConfig, Wire};

const BOUND: Duration = Duration::from_secs(10);
const BLOCK: u32 = 4;

fn params(device_blocks: u64, tiers: TierParams) -> EngineParams {
    EngineParams {
        block_size: BLOCK,
        kv_capacity_tokens: device_blocks * u64::from(BLOCK),
        timing: TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        },
        tiers,
        ..EngineParams::default()
    }
}

fn host(blocks: usize, write_through: bool) -> TierParams {
    TierParams {
        host_cache_blocks: blocks,
        host_write_through: write_through,
        ..TierParams::default()
    }
}

/// Room for `blocks` device blocks in the second cache group.
fn capped(blocks: usize) -> TierParams {
    TierParams {
        group_cache_blocks: vec![None, Some(blocks)],
        ..TierParams::default()
    }
}

fn window(tokens: u32) -> KvCacheGroup {
    KvCacheGroup {
        kind: "sliding_window".to_string(),
        sliding_window: tokens,
    }
}

fn mamba() -> KvCacheGroup {
    KvCacheGroup {
        kind: "mamba".to_string(),
        sliding_window: 0,
    }
}

fn hybrid(device_blocks: u64, tiers: TierParams) -> EngineParams {
    EngineParams {
        kv_cache_groups: vec![KvCacheGroup::full_attention(), window(8)],
        ..params(device_blocks, tiers)
    }
}

/// `blocks` full blocks and one token more, so that every full block can be a hit.
fn prompt(first: u32, blocks: u32) -> Vec<u32> {
    (first..=first + blocks * BLOCK).collect()
}

/// `blocks` full blocks: a request computes the last one again even when it is held.
fn whole(first: u32, blocks: u32) -> Vec<u32> {
    (first..first + blocks * BLOCK).collect()
}

fn keys(prompt: &[u32]) -> Vec<u64> {
    Engine::block_keys(prompt, BLOCK as usize)
}

fn request(prompt: &[u32], max_new: u32) -> (NewRequest, mpsc::UnboundedReceiver<GenEvent>) {
    let (events, rx) = mpsc::unbounded_channel();
    let request = NewRequest {
        request_id: format!("{}-{max_new}", prompt[0]),
        prompt_token_ids: prompt.to_vec(),
        max_new,
        choice: 0,
        events,
    };
    (request, rx)
}

fn submit(
    engine: &Engine,
    prompt: &[u32],
    max_new: u32,
    salt: Option<&str>,
    namespace: Option<Arc<RequestNamespace>>,
) -> mpsc::UnboundedReceiver<GenEvent> {
    let (request, rx) = request(prompt, max_new);
    engine.submit_partitioned(request, salt.map(str::to_string), namespace);
    rx
}

/// The prompt tokens the engine served from its tiers.
async fn finish(mut rx: mpsc::UnboundedReceiver<GenEvent>) -> Result<u32> {
    loop {
        let event = timeout(BOUND, rx.recv()).await?;
        if let GenEvent::Done { cached_tokens, .. } = event.context("the request was dropped")? {
            return Ok(cached_tokens);
        }
    }
}

async fn run(engine: &Engine, prompt: &[u32]) -> Result<u32> {
    finish(submit(engine, prompt, 1, None, None)).await
}

/// `(cached_tokens, restored_tokens)` the engine would serve `prompt` with now.
fn hit(engine: &Engine, prompt: &[u32]) -> (u32, u32) {
    let truth = engine.cached_tokens_for(prompt);
    (truth.cached_tokens, truth.restored_tokens)
}

fn held(engine: &Engine, key: u64) -> (u8, u8) {
    let BlockCopies { device, host } = engine.tier_truth().get(&key).copied().unwrap_or_default();
    (device, host)
}

fn last_batch(engine: &Engine) -> u64 {
    engine.load().num_kv_batches as u64
}

/// The engine's batches after sequence `after`.
async fn batches(engine: &Engine, after: u64) -> Result<Vec<KvEventBatch>> {
    let (last, mut stream) = (last_batch(engine), engine.subscribe_kv(0));
    let (mut seen, mut out) = (0, Vec::new());
    while seen < last {
        let item = timeout(BOUND, stream.next()).await?;
        let mut batch = item.context("the event stream ended")??;
        (batch.timestamp, batch.publisher_incarnation) = (1.0, 0);
        seen = batch.sequence_number;
        if seen > after {
            out.push(batch);
        }
    }
    Ok(out)
}

/// `+` a store or `-` a removal, its medium and group, then its blocks.
fn describe(batches: &[KvEventBatch]) -> Vec<(String, Vec<u64>)> {
    let unsigned = |hashes: Vec<i64>| hashes.into_iter().map(|hash| hash as u64).collect();
    let events = batches.iter().flat_map(|batch| &batch.events);
    events
        .map(|event| match event.data.clone() {
            Some(Data::Stored(stored)) => {
                let medium = stored.medium.unwrap_or_else(|| "unset".to_string());
                let hashes = stored.blocks.iter().map(|block| block.block_hash).collect();
                let group = stored.group_idx.unwrap_or(u32::MAX);
                (format!("+{medium}/{group}"), unsigned(hashes))
            }
            Some(Data::Removed(removed)) => {
                let medium = removed.medium.unwrap_or_else(|| "unset".to_string());
                let group = removed.group_idx.unwrap_or(u32::MAX);
                (format!("-{medium}/{group}"), unsigned(removed.block_hashes))
            }
            other => (format!("{other:?}"), Vec::new()),
        })
        .collect()
}

fn event(name: &str, blocks: &[u64]) -> (String, Vec<u64>) {
    (name.to_string(), blocks.to_vec())
}

/// What a relay forwards after reading the batches from vLLM's wire.
fn relayed(normalizer: &mut Normalizer, batches: &[KvEventBatch]) -> Result<Vec<KvEventBatch>> {
    let mut event_id = 0;
    batches
        .iter()
        .map(|batch| {
            let payload = encode_batch(batch, Some(0), Wire::Vllm, &[]);
            let decoded: WireBatch = rmp_serde::from_slice(&payload)?;
            Ok(normalizer.normalize_batch(decoded, batch.sequence_number, &mut event_id))
        })
        .collect()
}

/// Resets the engine and waits until its clear is out.
async fn clear(engine: &Engine) {
    let before = last_batch(engine);
    engine.reset();
    while last_batch(engine) == before {
        yield_now().await;
    }
}

/// Every copy the engine holds is live in `state`, and `state` has no other.
fn assert_state(state: &LiveState, engine: &Engine, groups: &[KvCacheGroup], case: &str) {
    assert_truth(state, &engine.tier_truth(), groups, case);
}

fn assert_truth(
    state: &LiveState,
    truth: &BTreeMap<u64, BlockCopies>,
    groups: &[KvCacheGroup],
    case: &str,
) {
    let mut copies = 0;
    for (&key, &held) in truth {
        for (tier, mask) in [
            (KvCacheTier::Device, held.device),
            (KvCacheTier::Host, held.host),
        ] {
            for (index, group) in (0u32..).zip(groups) {
                let want = u32::from(mask >> index & 1);
                let got = if group.is_main() {
                    state.copies(Some(0), tier, key as i64)
                } else {
                    state.group_copies(Some(0), tier, index, key as i64)
                };
                assert_eq!(got, want, "{case}: {key} on {tier:?}, group {index}");
                copies += u64::from(want);
            }
        }
    }
    assert_eq!(state.blocks(), copies, "{case}: no copy is announced alone");
}

/// An engine, a relay that reads it over loopback sockets, and a subscriber of that relay.
struct Bed {
    engine: Engine,
    groups: Vec<KvCacheGroup>,
    relay: Arc<KvEventRelay>,
    live: BoxStream<'static, Result<KvEventBatch, Status>>,
    seen: u64,
    state: LiveState,
    stop: oneshot::Sender<()>,
    publisher: JoinHandle<io::Result<()>>,
}

impl Bed {
    async fn start(params: EngineParams) -> Result<Self> {
        let groups = params.kv_cache_groups.clone();
        let engine = Engine::spawn(params);
        let bound = bind_ephemeral(true).await.map_err(anyhow::Error::msg)?;
        let source = RankSource {
            rank: 0,
            endpoint: bound.endpoint().to_string(),
            replay_endpoint: bound.replay_endpoint().map(ToString::to_string),
            topic: None,
        };
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "the bed stops and joins it")]
        let publisher = tokio::spawn(run_until(
            engine.clone(),
            KvZmqConfig::default(),
            bound,
            async move {
                let _ = stopped.await;
            },
        ));
        let relay = KvEventRelay::new(RelayConfig {
            sources: vec![source],
            topic: String::new(),
            // Short enough that a new subscriber always gets a snapshot.
            history_batches: 1,
            history_bytes: 16 << 20,
            replay_timeout: Duration::from_secs(1),
            replay_idle: Duration::from_millis(200),
            load_tick: Duration::from_secs(60),
            heartbeat_interval: Duration::from_secs(60),
            heartbeat_backoff: Duration::from_secs(60),
        });
        relay.start();
        let mut live = relay
            .subscribe(SubscribeKvEventsRequest::default())?
            .boxed();
        let seen = timeout(BOUND, async {
            let mut read = None;
            while read.is_none() {
                clear(&engine).await;
                read = timeout(Duration::from_millis(50), async {
                    loop {
                        let batch = live.next().await.context("the relay ended the stream")??;
                        if !batch.replayed {
                            return anyhow::Ok(batch.sequence_number);
                        }
                    }
                })
                .await
                .ok()
                .transpose()?;
            }
            if last_batch(&engine) <= 1 {
                clear(&engine).await;
            }
            let target = last_batch(&engine) - 1;
            while read < Some(target) {
                let batch = live.next().await.context("the relay ended the stream")??;
                read = Some(read.unwrap_or(0).max(batch.sequence_number));
            }
            anyhow::Ok(read.unwrap_or(0))
        })
        .await??;
        Ok(Self {
            engine,
            groups,
            relay,
            live,
            seen,
            state: LiveState::new(),
            stop,
            publisher,
        })
    }

    async fn check(&mut self, case: &str) -> Result<()> {
        // The publisher counts its batches from 0 and the engine from 1.
        let last = last_batch(&self.engine) - 1;
        while self.seen < last {
            let batch = timeout(BOUND, self.live.next()).await?;
            let batch = batch.context("the relay ended the stream")??;
            self.seen = self.seen.max(batch.sequence_number);
            self.state.apply(&batch);
        }
        assert_state(&self.state, &self.engine, &self.groups, case);
        let mut stream = self.relay.subscribe(SubscribeKvEventsRequest::default())?;
        let mut state = LiveState::new();
        loop {
            let batch = timeout(BOUND, stream.next()).await?;
            let batch = batch.context("the relay ended the snapshot")??;
            let chunk = batch.snapshot.context("history in place of a snapshot")?;
            assert_eq!(batch.sequence_number, last, "{case}");
            state.apply(&batch);
            if chunk.index + 1 == chunk.count {
                break;
            }
        }
        assert_state(
            &state,
            &self.engine,
            &self.groups,
            &format!("{case}, snapshot"),
        );
        Ok(())
    }

    async fn stop(self) -> Result<()> {
        drop(self.relay);
        let _ = self.stop.send(());
        Ok(self.publisher.await??)
    }
}

#[tokio::test]
async fn with_the_tiers_off_every_event_is_the_devices() -> Result<()> {
    let (a, b) = (prompt(1, 2), prompt(101, 2));
    let mut plain = Vec::new();
    let without_blocks = TierParams {
        host_cache_blocks: 0,
        host_write_through: true,
        group_cache_blocks: vec![Some(0)],
    };
    for tiers in [TierParams::default(), without_blocks] {
        let engine = Engine::spawn(params(3, tiers));
        run(&engine, &a).await?;
        run(&engine, &b).await?;
        assert_eq!(hit(&engine, &a), (0, 0));
        assert_eq!(hit(&engine, &b), (8, 0));
        assert_eq!(held(&engine, keys(&b)[0]), (1, 0));
        plain.push(batches(&engine, 0).await?);
    }
    assert_eq!(plain[0], plain[1]);
    let (a, b) = (keys(&a), keys(&b));
    assert_eq!(
        describe(&plain[0]),
        [
            event("+unset/0", &a),
            event("-unset/0", &[a[1], a[0]]),
            event("+unset/0", &b),
        ]
    );

    let field = |name: &str, value: Value| (Value::from(name), value);
    let hashes = |keys: &[u64]| Value::Array(keys.iter().map(|&key| Value::from(key)).collect());
    let removed = Value::Map(vec![
        field("type", Value::from("BlockRemoved")),
        field("block_hashes", hashes(&[a[1], a[0]])),
        field("medium", Value::from("GPU")),
        field("group_idx", Value::from(0)),
    ]);
    let tokens = (101..=108u32).map(Value::from).collect();
    let stored = Value::Map(vec![
        field("type", Value::from("BlockStored")),
        field("block_hashes", hashes(&b)),
        field("parent_block_hash", Value::Nil),
        field("token_ids", Value::Array(tokens)),
        field("block_size", Value::from(BLOCK)),
        field("lora_id", Value::Nil),
        field("medium", Value::from("GPU")),
        field("lora_name", Value::Nil),
        field("group_idx", Value::from(0)),
        field("kv_cache_spec_kind", Value::from("full_attention")),
    ]);
    let events = Value::Array(vec![removed, stored]);
    let payload = Value::Array(vec![Value::F64(1.0), events, Value::from(0)]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &payload)?;
    assert_eq!(encode_batch(&plain[0][1], Some(0), Wire::Vllm, &[]), bytes);
    Ok(())
}

#[tokio::test]
async fn a_block_the_device_evicts_spills_to_host_until_host_evicts_it() -> Result<()> {
    let mut bed = Bed::start(params(3, host(3, false))).await?;
    let [a, b, c] = [prompt(1, 2), prompt(101, 2), prompt(201, 2)];
    let [ka, kb, kc] = [keys(&a), keys(&b), keys(&c)];

    run(&bed.engine, &a).await?;
    assert_eq!(bed.engine.copy_count(ka[0]), 1);
    bed.check("a on the device").await?;

    let start = last_batch(&bed.engine);
    run(&bed.engine, &b).await?;
    assert_eq!(
        describe(&batches(&bed.engine, start).await?),
        [
            event("+CPU/0", &ka[..1]),
            event("+CPU/0", &ka[1..]),
            event("-unset/0", &[ka[1], ka[0]]),
            event("+unset/0", &kb),
        ]
    );
    assert_eq!(
        [held(&bed.engine, ka[0]), held(&bed.engine, kb[0])],
        [(0, 1), (1, 0)]
    );
    assert_eq!(
        hit(&bed.engine, &a),
        (8, 8),
        "Host serves what the device lost"
    );
    bed.check("a spilled").await?;

    // Host has room for three: the tail of the older chain goes first.
    let start = last_batch(&bed.engine);
    run(&bed.engine, &c).await?;
    assert_eq!(
        describe(&batches(&bed.engine, start).await?),
        [
            event("+CPU/0", &kb[..1]),
            event("+CPU/0", &kb[1..]),
            event("-CPU/0", &ka[1..]),
            event("-unset/0", &[kb[1], kb[0]]),
            event("+unset/0", &kc),
        ]
    );
    assert_eq!(bed.engine.copy_count(ka[1]), 0);
    assert_eq!(hit(&bed.engine, &a), (4, 4), "the head of a is left");
    bed.check("the tail of a evicted from both").await?;

    // The hit makes a's head the newest Host block, so making room costs Host the tail of b.
    let start = last_batch(&bed.engine);
    assert_eq!(run(&bed.engine, &a).await?, 4);
    assert_eq!(
        describe(&batches(&bed.engine, start).await?),
        [
            event("+CPU/0", &kc[..1]),
            event("+CPU/0", &kc[1..]),
            event("-CPU/0", &kb[1..]),
            event("-CPU/0", &kb[..1]),
            event("-unset/0", &[kc[1], kc[0]]),
            event("+unset/0", &ka),
        ]
    );
    assert_eq!(
        held(&bed.engine, ka[0]),
        (1, 1),
        "a restored block stays on Host"
    );
    assert_eq!(hit(&bed.engine, &a), (8, 0));
    bed.check("the head of a restored").await?;
    bed.stop().await
}

#[test]
fn the_host_tier_remembers_the_events_of_device_blocks_alone() {
    let p = params(3, host(1, false));
    let mut state = SchedulerState::new();
    for first in [1, 101, 201] {
        let (request, _rx) = request(&prompt(first, 2), 1);
        state.enqueue(request, &p);
        while !state.is_idle() {
            state.step(&p);
        }
        assert_eq!((state.pool.cached(), state.host.remembered()), (2, 2));
    }
}

#[tokio::test]
async fn a_block_on_both_tiers_is_a_hit_until_both_copies_go() -> Result<()> {
    let mut bed = Bed::start(params(3, host(4, true))).await?;
    let [a, b, c] = [prompt(1, 2), prompt(101, 2), prompt(201, 2)];
    let ka = keys(&a);
    let copies = |bed: &Bed| [0, 1].map(|at| bed.engine.copy_count(ka[at]));

    let start = last_batch(&bed.engine);
    run(&bed.engine, &a).await?;
    assert_eq!(
        describe(&batches(&bed.engine, start).await?),
        [
            event("+unset/0", &ka),
            event("+CPU/0", &ka[..1]),
            event("+CPU/0", &ka[1..]),
        ]
    );
    assert_eq!((copies(&bed), hit(&bed.engine, &a)), ([2, 2], (8, 0)));
    bed.check("a on both").await?;

    let start = last_batch(&bed.engine);
    run(&bed.engine, &b).await?;
    let events = describe(&batches(&bed.engine, start).await?);
    assert_eq!(events[0], event("-unset/0", &[ka[1], ka[0]]), "{events:?}");
    assert_eq!((copies(&bed), hit(&bed.engine, &a)), ([1, 1], (8, 8)));
    bed.check("a on Host alone").await?;

    run(&bed.engine, &c).await?;
    assert_eq!((copies(&bed), hit(&bed.engine, &a)), ([0, 0], (0, 0)));
    assert_eq!(run(&bed.engine, &a).await?, 0);
    bed.check("a written again").await?;
    bed.stop().await
}

#[tokio::test]
async fn write_through_copies_a_block_the_device_already_holds() -> Result<()> {
    let a = whole(1, 4);
    let ka = keys(&a);
    for (params, mask) in [
        (params(64, host(2, true)), 0b01),
        (hybrid(64, host(2, true)), 0b11),
    ] {
        let mut bed = Bed::start(params).await?;
        let copies = |bed: &Bed| [0, 1, 2, 3].map(|at| bed.engine.copy_count(ka[at]));
        run(&bed.engine, &a).await?;
        assert_eq!(copies(&bed), [2, 2, 1, 1], "Host has room for two");
        bed.check("first").await?;

        // Only the last block is computed, and only Host takes or drops one.
        let start = last_batch(&bed.engine);
        assert_eq!(run(&bed.engine, &a).await?, 12);
        let events = describe(&batches(&bed.engine, start).await?);
        assert!(
            events.iter().all(|(name, _)| name.contains("CPU")),
            "{events:?}"
        );
        assert_eq!(copies(&bed), [2, 1, 1, 2]);
        assert_eq!(held(&bed.engine, ka[3]), (mask, mask));
        bed.check("second").await?;
        bed.stop().await?;
    }

    // The same for a block that decoding fills.
    let engine = Engine::spawn(params(64, host(1, true)));
    let short = [1, 2, 3];
    for other in [prompt(101, 1), prompt(201, 1)] {
        run(&engine, &other).await?;
        let start = last_batch(&engine);
        finish(submit(&engine, &short, 3, None, None)).await?;
        let events = describe(&batches(&engine, start).await?);
        let filled = events
            .iter()
            .find(|(name, _)| name == "+CPU/0")
            .context("no Host copy of the block")?
            .1[0];
        assert_eq!(held(&engine, filled), (1, 1), "{events:?}");
        assert_eq!(held(&engine, keys(&other)[0]), (1, 0));
    }
    Ok(())
}

#[tokio::test]
async fn a_pass_that_only_evicts_or_only_trims_reaches_the_truth() -> Result<()> {
    let a = whole(1, 3);
    let ka = keys(&a);
    let engine = Engine::spawn(params(3, TierParams::default()));
    run(&engine, &a).await?;
    let start = last_batch(&engine);
    run(&engine, &[101]).await?;
    let events = describe(&batches(&engine, start).await?);
    assert_eq!(events, [event("-unset/0", &ka[2..])]);
    assert_eq!(engine.tier_truth().len(), 2);
    assert_eq!(engine.copy_count(ka[2]), 0);

    // The blocks are idle, and so can be trimmed, only once the second token is out.
    let b = prompt(1, 4);
    let kb = keys(&b);
    let engine = Engine::spawn(hybrid(64, capped(1)));
    finish(submit(&engine, &b, 2, None, None)).await?;
    let published = batches(&engine, 0).await?;
    let trim = published.last().context("no batch")?;
    assert_eq!(
        describe(std::slice::from_ref(trim)),
        [event("-unset/1", &kb[3..])]
    );
    let of_b = [0, 1, 2, 3].map(|at| held(&engine, kb[at]));
    assert_eq!(of_b, [(0b01, 0), (0b01, 0), (0b11, 0), (0b01, 0)]);

    // Where the window is the only group, a block it drops is on no tier.
    let engine = Engine::spawn(EngineParams {
        kv_cache_groups: vec![window(8)],
        ..params(
            64,
            TierParams {
                group_cache_blocks: vec![Some(1)],
                ..TierParams::default()
            },
        )
    });
    run(&engine, &b).await?;
    let truth = engine.tier_truth();
    assert_eq!(truth.into_keys().collect::<Vec<_>>(), [kb[2]]);
    assert_eq!((engine.copy_count(kb[2]), engine.copy_count(kb[3])), (1, 0));
    Ok(())
}

#[tokio::test]
async fn a_clear_empties_both_tiers_and_what_comes_next_is_stored_again() -> Result<()> {
    let [a, b] = [prompt(1, 2), prompt(101, 2)];
    for write_through in [false, true] {
        let mut bed = Bed::start(params(3, host(8, write_through))).await?;
        let start = last_batch(&bed.engine);
        run(&bed.engine, &a).await?;
        let first = describe(&batches(&bed.engine, start).await?);
        run(&bed.engine, &b).await?;
        assert_eq!(hit(&bed.engine, &a), (8, 8), "a is on Host alone");
        bed.check("a on Host").await?;

        let start = last_batch(&bed.engine);
        clear(&bed.engine).await;
        let cleared = batches(&bed.engine, start).await?;
        let events: Vec<_> = cleared.iter().flat_map(|batch| &batch.events).collect();
        assert!(
            matches!(events[..], [event] if matches!(event.data, Some(Data::Cleared(_)))),
            "one clear stands for both tiers: {events:?}"
        );
        assert!(bed.engine.tier_truth().is_empty());
        for prompt in [&a, &b] {
            assert_eq!(hit(&bed.engine, prompt), (0, 0));
        }
        bed.check("cleared").await?;
        assert_eq!(bed.state.blocks(), 0, "the relay's reader holds nothing");

        let start = last_batch(&bed.engine);
        assert_eq!(run(&bed.engine, &a).await?, 0, "Host serves nothing");
        let again = describe(&batches(&bed.engine, start).await?);
        assert_eq!(again, first, "as on a new engine");
        bed.check("a stored again").await?;
        bed.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn reset_prefix_cache_empties_both_tiers() -> Result<()> {
    let [a, b] = [prompt(1, 2), prompt(101, 2)];
    let engine = Engine::spawn(params(3, host(8, false)));
    run(&engine, &a).await?;
    run(&engine, &b).await?;
    assert_eq!(hit(&engine, &a), (8, 8), "a spilled to Host");
    assert_eq!(hit(&engine, &b), (8, 0), "b on device");

    let start = last_batch(&engine);
    assert!(engine.reset_prefix_cache(false).await);
    let cleared = batches(&engine, start).await?;
    let events: Vec<_> = cleared.iter().flat_map(|batch| &batch.events).collect();
    assert!(
        matches!(events[..], [event] if matches!(event.data, Some(Data::Cleared(_)))),
        "one clear stands for both tiers: {events:?}"
    );
    assert!(engine.tier_truth().is_empty());
    assert_eq!(hit(&engine, &a), (0, 0));
    assert_eq!(hit(&engine, &b), (0, 0));
    assert_eq!(run(&engine, &a).await?, 0);
    Ok(())
}

#[tokio::test]
async fn a_window_group_evicts_while_full_attention_keeps_its_blocks() -> Result<()> {
    let [a, b] = [prompt(1, 4), prompt(101, 4)];
    let ka = keys(&a);
    for (host_blocks, a_hit, tail_held) in [(0, (0, 0), (0b01, 0)), (8, (16, 16), (0b01, 0b10))] {
        let tiers = TierParams {
            host_cache_blocks: host_blocks,
            group_cache_blocks: vec![Some(0), Some(2)],
            ..TierParams::default()
        };
        let mut bed = Bed::start(hybrid(64, tiers)).await?;
        run(&bed.engine, &a).await?;
        let of_a = |bed: &Bed| [0, 1, 2, 3].map(|at| held(&bed.engine, ka[at]));
        let on_device = [(0b01, 0), (0b01, 0), (0b11, 0), (0b11, 0)];
        assert_eq!(of_a(&bed), on_device, "the window holds two blocks");
        assert_eq!(hit(&bed.engine, &a), (16, 0));
        bed.check("within the cap").await?;

        let start = last_batch(&bed.engine);
        run(&bed.engine, &b).await?;
        let events = describe(&batches(&bed.engine, start).await?);
        let mut want = vec![event("-unset/1", &[ka[3], ka[2]])];
        if host_blocks > 0 {
            want.splice(
                0..0,
                [event("+CPU/1", &ka[2..3]), event("+CPU/1", &ka[3..])],
            );
        }
        assert_eq!(events[2..], want, "only the window group drops blocks");
        assert_eq!(of_a(&bed), [(0b01, 0), (0b01, 0), tail_held, tail_held]);
        assert_eq!(
            bed.engine.cache_len(),
            8,
            "full attention holds both prompts"
        );
        assert_eq!(hit(&bed.engine, &a), a_hit, "{host_blocks} Host blocks");
        assert_eq!(hit(&bed.engine, &b), (16, 0));
        bed.check("past the cap").await?;

        assert_eq!(run(&bed.engine, &a).await?, a_hit.0);
        assert_eq!(
            held(&bed.engine, ka[3]).0,
            0b11,
            "a's window is stored again"
        );
        assert_eq!(hit(&bed.engine, &a), (16, 0));
        bed.check("a's window back").await?;
        bed.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn mamba_eviction_spills_to_host_and_removes_from_device() -> Result<()> {
    let groups = vec![KvCacheGroup::full_attention(), mamba()];
    let [a, b] = [prompt(1, 2), prompt(101, 2)];
    let [ka, kb] = [keys(&a), keys(&b)];

    let mut bed = Bed::start(EngineParams {
        kv_cache_groups: groups,
        ..params(3, host(8, false))
    })
    .await?;
    run(&bed.engine, &a).await?;
    assert_eq!(
        [held(&bed.engine, ka[0]), held(&bed.engine, ka[1])],
        [(0b01, 0), (0b11, 0)]
    );
    bed.check("mamba a on device").await?;

    let start = last_batch(&bed.engine);
    run(&bed.engine, &b).await?;
    assert_eq!(
        describe(&batches(&bed.engine, start).await?),
        [
            event("+CPU/0", &ka[..1]),
            event("+CPU/0", &ka[1..]),
            event("+CPU/1", &ka[1..]),
            event("-unset/0", &[ka[1], ka[0]]),
            event("-unset/1", &ka[1..]),
            event("+unset/0", &kb),
            event("+unset/1", &kb[1..]),
        ]
    );
    assert_eq!(
        [held(&bed.engine, ka[0]), held(&bed.engine, ka[1])],
        [(0, 0b01), (0, 0b11)]
    );
    assert_eq!(hit(&bed.engine, &a), (8, 8));
    bed.check("mamba ordinary eviction").await?;
    bed.stop().await
}

#[tokio::test]
async fn mamba_same_pass_free_store_cancels_device_alone_and_keeps_host() -> Result<()> {
    let groups = vec![KvCacheGroup::full_attention(), mamba()];
    let trim_tiers = TierParams {
        host_cache_blocks: 8,
        group_cache_blocks: vec![None, Some(0)],
        ..TierParams::default()
    };
    let mut bed = Bed::start(EngineParams {
        kv_cache_groups: groups.clone(),
        ..params(64, trim_tiers)
    })
    .await?;
    let p0 = whole(1, 1);
    let b0 = keys(&p0)[0];
    let start = last_batch(&bed.engine);
    finish(submit(&bed.engine, &p0, 5, None, None)).await?;
    let published = batches(&bed.engine, start).await?;
    let finish_batch = published.last().context("no finish batch")?;
    let finish_events = describe(std::slice::from_ref(finish_batch));
    let b1 = finish_events
        .iter()
        .find(|(name, _)| name == "+unset/0")
        .context("missing decode block device store")?
        .1[0];
    assert_eq!(
        finish_events,
        [
            event("+unset/0", &[b1]),
            event("+CPU/1", &[b0]),
            event("+CPU/1", &[b1]),
            event("-unset/1", &[b0]),
        ]
    );
    assert_eq!(
        [held(&bed.engine, b0), held(&bed.engine, b1)],
        [(0b01, 0b10), (0b01, 0b10)]
    );
    bed.check("mamba same-pass free + trim").await?;
    bed.stop().await?;

    let p = EngineParams {
        kv_cache_groups: groups,
        ..params(12, host(8, false))
    };
    let mut st = SchedulerState::new();
    let mut rxs = Vec::new();
    for first in [101u32, 201, 301] {
        let (req, rx) = request(&whole(first, 2), 9);
        st.enqueue(req, &p);
        rxs.push(rx);
    }
    let unrec = unrecorded_mask(&p.kv_cache_groups);
    let (mut normalizer, mut state) = (Normalizer::new(), LiveState::new());
    let mut host_truth = BTreeMap::<u64, u8>::new();
    let sync = |st: &SchedulerState,
                step: &Step,
                normalizer: &mut Normalizer,
                state: &mut LiveState,
                host_truth: &mut BTreeMap<u64, u8>,
                case: &str|
     -> Result<()> {
        for key in &step.host.0 {
            host_truth.remove(key);
        }
        for &(key, mask) in &step.host.1 {
            host_truth.insert(key, mask);
        }
        if let Some(batch) = &step.batch {
            for relayed_batch in relayed(normalizer, std::slice::from_ref(batch))? {
                state.apply(&relayed_batch);
            }
        }
        let mut truth = BTreeMap::<u64, BlockCopies>::new();
        for &key in st.pool.refs.keys() {
            truth.entry(key).or_default().device = st.pool.groups_of(key, unrec);
        }
        for (&key, &mask) in host_truth.iter() {
            truth.entry(key).or_default().host = mask;
        }
        truth.retain(|_, copies| *copies != BlockCopies::default());
        assert_truth(state, &truth, &p.kv_cache_groups, case);
        Ok(())
    };
    for pass in 1..=8 {
        let step = st.step(&p);
        sync(
            &st,
            &step,
            &mut normalizer,
            &mut state,
            &mut host_truth,
            &format!("pass {pass}"),
        )?;
    }
    let c2 = st.running[2].held[2];
    assert_eq!(st.pool.groups_of(c2, unrec), 0b01);

    let p9 = st.step(&p);
    assert_eq!(st.preemptions, 1);
    assert!(p9.evicted.contains(&c2));
    let b9 = p9.batch.as_ref().context("pass 9 batch")?;
    let ev9 = describe(std::slice::from_ref(b9));
    assert!(ev9.contains(&event("+CPU/0", &[c2])), "{ev9:?}");
    assert!(ev9.contains(&event("+CPU/1", &[c2])), "{ev9:?}");
    assert!(
        !ev9.iter()
            .any(|(name, hs)| name == "+unset/1" && hs.contains(&c2)),
        "device mamba store for evicted c2 must be cancelled: {ev9:?}"
    );
    assert!(
        !ev9.iter()
            .any(|(name, hs)| name == "-unset/1" && hs.contains(&c2)),
        "device mamba removal for evicted c2 must be suppressed: {ev9:?}"
    );
    assert!(
        ev9.iter()
            .any(|(name, hs)| name == "-unset/0" && hs.contains(&c2)),
        "device main removal for evicted c2 must remain: {ev9:?}"
    );
    sync(
        &st,
        &p9,
        &mut normalizer,
        &mut state,
        &mut host_truth,
        "pass 9 preemption + eviction",
    )?;
    assert_eq!(host_truth.get(&c2).copied(), Some(0b11));

    let p10 = st.step(&p);
    assert!(st.is_idle());
    sync(
        &st,
        &p10,
        &mut normalizer,
        &mut state,
        &mut host_truth,
        "pass 10 resume + finish",
    )?;
    drop(rxs);
    Ok(())
}

#[tokio::test]
async fn a_host_event_carries_what_its_device_event_did() -> Result<()> {
    let namespace = Arc::new(RequestNamespace {
        lora: Some(AdapterNamespace {
            id: Some(7),
            name: "adapter".to_string(),
        }),
        media: vec![BlockMedia {
            identifier: "image".to_string(),
            offset: 5,
            length: 2,
        }],
    });
    let engine = Engine::spawn(params(3, host(2, false)));
    let salted = submit(&engine, &prompt(1, 2), 1, Some("salt"), Some(namespace));
    finish(salted).await?;
    run(&engine, &prompt(101, 2)).await?;
    run(&engine, &prompt(201, 2)).await?;
    let plain = batches(&engine, 0).await?;
    let of_host = |batches: &[KvEventBatch]| -> Vec<Data> {
        let events = batches.iter().flat_map(|batch| batch.events.clone());
        let named = events.filter_map(|event| {
            let medium = match event.data.as_ref()? {
                Data::Stored(stored) => stored.medium.as_deref(),
                Data::Removed(removed) => removed.medium.as_deref(),
                Data::Cleared(_) => None,
            };
            (medium == Some("CPU")).then_some(event.data)?
        });
        named.collect()
    };
    let on_host = of_host(&plain);
    assert_eq!(on_host.len(), 6, "four copies in, two out: {on_host:?}");
    let Some(Data::Stored(device)) = plain[0].events[0].data.clone() else {
        anyhow::bail!("the first event stores the salted prompt");
    };
    for (at, data) in on_host.iter().take(2).enumerate() {
        let mut block = device.blocks[at].clone();
        block.cache_level = Some(1);
        let want = KvBlocksStored {
            blocks: vec![block],
            parent_block_hash: (at > 0).then(|| device.blocks[0].block_hash),
            tier: Some(KvCacheTier::Host as i32),
            medium: Some("CPU".to_string()),
            ..device.clone()
        };
        assert_eq!(*data, Data::Stored(want));
    }
    // A relay adds the locality and changes nothing else.
    let mut from_relay = of_host(&relayed(&mut Normalizer::new(), &plain)?);
    for data in &mut from_relay {
        match data {
            Data::Stored(stored) => stored.locality = None,
            Data::Removed(removed) => removed.locality = None,
            Data::Cleared(_) => {}
        }
    }
    assert_eq!(from_relay, on_host);

    // SGLang's event names no medium, so both tiers' events read alike there.
    let unnamed = |event: &KvCacheEvent| {
        let mut event = event.clone();
        match &mut event.data {
            Some(Data::Stored(stored)) => (stored.tier, stored.medium) = (None, None),
            Some(Data::Removed(removed)) => (removed.tier, removed.medium) = (None, None),
            _ => {}
        }
        event
    };
    for batch in &plain {
        let mut stripped = batch.clone();
        stripped.events = batch.events.iter().map(unnamed).collect();
        assert_eq!(
            encode_batch(batch, Some(0), Wire::Sglang, &[]),
            encode_batch(&stripped, Some(0), Wire::Sglang, &[])
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_host_copy_names_the_kind_and_window_of_its_group() -> Result<()> {
    let engine = Engine::spawn(hybrid(64, host(8, true)));
    run(&engine, &prompt(1, 2)).await?;
    let published = batches(&engine, 0).await?;
    let events = published.iter().flat_map(|batch| batch.events.clone());
    let on_host: Vec<_> = events
        .filter_map(|event| match event.data? {
            Data::Stored(stored) if stored.medium.as_deref() == Some("CPU") => Some((
                stored.group_idx?,
                stored.kv_cache_spec_kind?,
                stored.kv_cache_spec_sliding_window,
            )),
            _ => None,
        })
        .collect();
    let full = (0, "full_attention".to_string(), None);
    let windowed = (1, "sliding_window".to_string(), Some(8));
    let each_block = [full, windowed];
    assert_eq!(on_host, [each_block.clone(), each_block].concat());
    Ok(())
}

#[tokio::test]
async fn the_shared_tier_and_the_arrival_oracle_go_on_from_host_blocks() -> Result<()> {
    let (a, longer) = (prompt(885_001, 3), prompt(885_001, 5));
    let shared = Engine::spawn(EngineParams {
        global_l3_blocks: 1024,
        ..params(6, host(1, false))
    });
    run(&shared, &a).await?;
    run(&shared, &prompt(886_001, 5)).await?;
    let of_a: Vec<_> = keys(&a).iter().map(|&key| held(&shared, key)).collect();
    assert_eq!(of_a, [(0, 1), (0, 0), (0, 0)]);
    assert_eq!(
        hit(&shared, &longer),
        (12, 12),
        "one block of Host, two of the shared tier"
    );
    let before = global_l3_stats().1;
    assert_eq!(run(&shared, &longer).await?, 12);
    assert!(global_l3_stats().1 >= before + 8);

    // Exact L3 counter check on an isolated tier: 4 Host + 8 L3 credits L3 with 8, keeps 12 for timing.
    let run_pass = |st: &mut SchedulerState, p: &EngineParams, ids: &[u32]| {
        let (req, _rx) = request(ids, 1);
        st.enqueue(req, p);
        let mut step = st.step(p);
        finish_pass(st, &mut step, p);
        step
    };
    let tier: &'static Mutex<GlobalL3> = Box::leak(Box::new(Mutex::new(GlobalL3::default())));
    let mut st = SchedulerState::new();
    st.l3 = tier;
    let p_mix = EngineParams {
        global_l3_blocks: 1024,
        global_l3_ms_per_token: 10.0,
        ..params(6, host(1, false))
    };
    run_pass(&mut st, &p_mix, &a);
    run_pass(&mut st, &p_mix, &prompt(886_001, 5));
    let step = run_pass(&mut st, &p_mix, &longer);
    assert_eq!(step.admitted[0].restored_tokens, 12);
    assert_eq!(step.restored_tokens, 8);
    assert_eq!(tier.lock().unwrap_or_else(|e| e.into_inner()).stats().1, 8);
    assert!(
        step.duration >= Duration::from_millis(120) && step.duration < Duration::from_millis(125),
        "timing keeps all 12 restored tokens: {:?}",
        step.duration
    );

    // Aligned (sparse-group) Host restore credits L3 with 0 while keeping restore timing.
    let aligned_tier: &'static Mutex<GlobalL3> =
        Box::leak(Box::new(Mutex::new(GlobalL3::default())));
    let mut st_aligned = SchedulerState::new();
    st_aligned.l3 = aligned_tier;
    let p_aligned = EngineParams {
        global_l3_blocks: 1024,
        global_l3_ms_per_token: 10.0,
        ..hybrid(3, host(2, false))
    };
    let p2 = prompt(887_001, 2);
    run_pass(&mut st_aligned, &p_aligned, &p2);
    run_pass(&mut st_aligned, &p_aligned, &prompt(887_101, 2));
    let aligned_step = run_pass(&mut st_aligned, &p_aligned, &p2);
    assert_eq!(aligned_step.admitted[0].restored_tokens, 8);
    assert_eq!(aligned_step.restored_tokens, 0);
    assert_eq!(
        aligned_tier
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
            .1,
        0
    );
    assert!(
        aligned_step.duration >= Duration::from_millis(80)
            && aligned_step.duration < Duration::from_millis(85),
        "aligned timing keeps all 8 Host tokens: {:?}",
        aligned_step.duration
    );
    let no_cache = EngineParams {
        prefix_cache: false,
        ..p_mix
    };
    assert_eq!(
        st.match_reusable(&keys(&a), a.len() as u32, &no_cache),
        [0, 0, 0]
    );

    let near = Engine::spawn_named(params(3, host(2, false)), "tiers-near".to_string(), true);
    run(&near, &prompt(888_001, 2)).await?;
    run(&near, &prompt(889_001, 2)).await?;
    let cold = Engine::spawn(params(16, TierParams::default()));
    finish(submit(&cold, &prompt(888_001, 2), 2, None, None)).await?;
    let mut records = records_since(0, usize::MAX).into_iter();
    let record = records.find(|record| record.request_id == "888001-2");
    let record = record.context("the cold engine's request")?;
    assert_eq!(
        (record.cached_tokens, record.oracle_tokens),
        (0, 8),
        "the near engine's Host tier holds it"
    );
    Ok(())
}

/// Applies one batch with `crates/worker/src/kv_events/apply.rs`'s deferred non-main store order.
fn apply_deferred(state: &mut LiveState, batch: &KvEventBatch) {
    let is_group_store = |event: &KvCacheEvent| {
        matches!(
            &event.data,
            Some(Data::Stored(s))
                if s.kv_cache_spec_kind
                    .as_deref()
                    .is_some_and(|k| !KvCacheGroup::MAIN_KINDS.contains(&k))
        )
    };
    let (deferred, immediate): (Vec<_>, Vec<_>) = batch
        .events
        .iter()
        .cloned()
        .partition(|ev| is_group_store(ev));
    for events in [immediate, deferred] {
        let mut part = batch.clone();
        part.events = events;
        state.apply(&part);
    }
}

async fn wait_tokens(rx: &mut mpsc::UnboundedReceiver<GenEvent>, count: usize) -> Result<()> {
    let mut got = 0;
    while got < count {
        let event = timeout(BOUND, rx.recv())
            .await?
            .context("the request ended early")?;
        if matches!(event, GenEvent::Token { .. }) {
            got += 1;
        }
    }
    Ok(())
}

async fn wait_idle(engine: &Engine) -> Result<()> {
    timeout(BOUND, async {
        while engine.load().num_running_reqs > 0 {
            yield_now().await;
        }
    })
    .await?;
    Ok(())
}

#[tokio::test]
async fn mamba_write_through_copies_free_time_decode_blocks_across_release_paths() -> Result<()> {
    let groups = vec![KvCacheGroup::full_attention(), mamba()];
    let slow_mamba = || EngineParams {
        kv_cache_groups: groups.clone(),
        timing: TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 50.0,
            decode_per_req_ms: 0.0,
        },
        ..params(64, host(8, true))
    };

    // Finish path.
    let mut bed = Bed::start(EngineParams {
        kv_cache_groups: groups.clone(),
        ..params(64, host(8, true))
    })
    .await?;
    let p0 = whole(1, 1);
    let b0 = keys(&p0)[0];
    let start = last_batch(&bed.engine);
    finish(submit(&bed.engine, &p0, 5, None, None)).await?;
    let published = batches(&bed.engine, start).await?;
    let finish_events = describe(std::slice::from_ref(
        published.last().context("no finish batch")?,
    ));
    let b1 = bed
        .engine
        .tier_truth()
        .into_keys()
        .find(|&k| k != b0)
        .context("missing decode block b1")?;
    assert_eq!(held(&bed.engine, b1), (0b11, 0b11), "{finish_events:?}");
    assert!(
        finish_events.contains(&event("+CPU/1", &[b1])),
        "{finish_events:?}"
    );
    bed.check("mamba write-through finish").await?;
    bed.stop().await?;

    // Abort and reap paths.
    for (first, do_abort) in [(1u32, true), (101u32, false)] {
        let mut bed = Bed::start(slow_mamba()).await?;
        let p = whole(first, 1);
        let b0 = keys(&p)[0];
        let mut rx = submit(&bed.engine, &p, 10, None, None);
        wait_tokens(&mut rx, 5).await?;
        bed.engine.pause();
        assert_eq!(bed.engine.load().num_running_reqs, 1);
        let b1 = bed
            .engine
            .tier_truth()
            .into_keys()
            .find(|&k| k != b0)
            .context("missing flushed decode block")?;
        assert_eq!(held(&bed.engine, b1), (0b01, 0b01));

        let start = last_batch(&bed.engine);
        if do_abort {
            bed.engine.abort(format!("{first}-10"));
            loop {
                let ev = timeout(BOUND, rx.recv()).await?.context("abort event")?;
                if let GenEvent::Done { finish_reason, .. } = ev {
                    assert_eq!(finish_reason, "abort");
                    break;
                }
            }
        } else {
            drop(rx);
            bed.engine.reap_closed();
        }
        wait_idle(&bed.engine).await?;
        let events = describe(&batches(&bed.engine, start).await?);
        assert_eq!(
            events,
            [event("+unset/1", &[b1]), event("+CPU/1", &[b1])],
            "do_abort={do_abort}"
        );
        assert_eq!(held(&bed.engine, b1), (0b11, 0b11));
        bed.check(if do_abort {
            "mamba wt abort"
        } else {
            "mamba wt reap"
        })
        .await?;
        bed.stop().await?;
    }

    // Preemption path (non-evicting): victim's decode block gets device 0b11 and Host 0b11.
    let p_preempt = EngineParams {
        kv_cache_groups: groups,
        ..params(7, host(8, true))
    };
    let mut st = SchedulerState::new();
    let (r0, _rx0) = request(&whole(1, 1), 9);
    let (r1, _rx1) = request(&whole(101, 1), 9);
    st.enqueue(r0, &p_preempt);
    st.enqueue(r1, &p_preempt);
    let (mut normalizer, mut state) = (Normalizer::new(), LiveState::new());
    let mut host_truth = BTreeMap::<u64, u8>::new();
    let unrec = unrecorded_mask(&p_preempt.kv_cache_groups);
    let mut victim_b1 = None;
    let mut saw_preempt = false;
    for pass in 1..=12 {
        if pass == 6 {
            victim_b1 = Some(st.running[1].held[1]);
        }
        let step = st.step(&p_preempt);
        for key in &step.host.0 {
            host_truth.remove(key);
        }
        for &(key, mask) in &step.host.1 {
            host_truth.insert(key, mask);
        }
        if let Some(batch) = &step.batch {
            for rb in relayed(&mut normalizer, std::slice::from_ref(batch))? {
                state.apply(&rb);
            }
        }
        if !saw_preempt && st.preemptions == 1 {
            saw_preempt = true;
            let b1 = victim_b1.context("victim decode block")?;
            assert!(step.evicted.is_empty(), "preemption frees without evicting");
            assert_eq!(st.pool.groups_of(b1, unrec), 0b11);
            assert_eq!(host_truth.get(&b1).copied(), Some(0b11));
            let ev = describe(std::slice::from_ref(
                step.batch.as_ref().context("preempt batch")?,
            ));
            assert!(ev.contains(&event("+CPU/1", &[b1])), "{ev:?}");
        }
        let mut truth = BTreeMap::<u64, BlockCopies>::new();
        for &key in st.pool.refs.keys() {
            truth.entry(key).or_default().device = st.pool.groups_of(key, unrec);
        }
        for (&key, &mask) in &host_truth {
            truth.entry(key).or_default().host = mask;
        }
        truth.retain(|_, copies| *copies != BlockCopies::default());
        assert_truth(&state, &truth, &p_preempt.kv_cache_groups, "preempt wt");
    }
    assert!(saw_preempt);
    Ok(())
}

#[tokio::test]
async fn same_pass_window_trim_coalesces_transient_group_store_for_deferred_apply() -> Result<()> {
    let p2 = prompt(1, 2);
    let k2 = keys(&p2);
    for (host_blocks, want_b1_host) in [(0usize, 0u8), (8, 0b10)] {
        let tiers = TierParams {
            host_cache_blocks: host_blocks,
            group_cache_blocks: vec![None, Some(1)],
            ..TierParams::default()
        };
        let mut bed = Bed::start(hybrid(64, tiers)).await?;
        let start = last_batch(&bed.engine);
        run(&bed.engine, &p2).await?;
        let published = batches(&bed.engine, start).await?;
        let mut want = vec![event("+unset/0", &k2), event("+unset/1", &k2[..1])];
        if host_blocks > 0 {
            want.push(event("+CPU/1", &k2[1..]));
        }
        assert_eq!(describe(&published), want, "host_blocks={host_blocks}");
        assert_eq!(held(&bed.engine, k2[0]), (0b11, 0));
        assert_eq!(held(&bed.engine, k2[1]), (0b01, want_b1_host));
        if host_blocks == 0 {
            assert_eq!(hit(&bed.engine, &p2), (4, 0));
        }

        let mut deferred_state = LiveState::new();
        for batch in relayed(&mut Normalizer::new(), &published)? {
            apply_deferred(&mut deferred_state, &batch);
        }
        assert_state(
            &deferred_state,
            &bed.engine,
            &bed.groups,
            "deferred apply matches engine",
        );
        bed.check("same-pass trim").await?;
        bed.stop().await?;
    }

    // Spanned partial trim: truncates the wire token_ids span so tail alignment stays exact.
    let p3 = prompt(1, 3);
    let k3 = keys(&p3);
    let p_span = hybrid(64, capped(1));
    let mut st = SchedulerState::new();
    let (req, _rx) = request(&p3, 1);
    st.enqueue(req, &p_span);
    let step = st.step(&p_span);
    let batch = step.batch.as_ref().context("spanned batch")?;
    assert_eq!(step.spans, vec![(1, (1..=8u32).collect())]);
    let payload = encode_batch(batch, Some(0), Wire::Vllm, &step.spans);
    let decoded: WireBatch = rmp_serde::from_slice(&payload)?;
    let wire_g1_tokens = decoded.events.iter().find_map(|ev| match ev {
        WireEvent::BlockStored(s) if s.tail.group_idx == Some(1) => Some(s.token_ids.clone()),
        _ => None,
    });
    assert_eq!(wire_g1_tokens, Some(WireTokens::Ids((1..=8u32).collect())));
    let mut normalizer = Normalizer::new();
    let norm = normalizer.normalize_batch(decoded, batch.sequence_number, &mut 0);
    let group1 = norm
        .events
        .iter()
        .find_map(|ev| match &ev.data {
            Some(Data::Stored(s)) if s.group_idx == Some(1) => Some(s),
            _ => None,
        })
        .context("group 1 store")?;
    assert_eq!(group1.blocks.len(), 1);
    assert_eq!(group1.blocks[0].block_hash, k3[1] as i64);
    let mut deferred_state = LiveState::new();
    apply_deferred(&mut deferred_state, &norm);
    assert_eq!(
        deferred_state.group_copies(Some(0), KvCacheTier::Device, 1, k3[1] as i64),
        1
    );
    assert_eq!(
        deferred_state.group_copies(Some(0), KvCacheTier::Device, 1, k3[2] as i64),
        0
    );

    // Full removal of a middle spanned store shifts later span indices and event_ids cleanly.
    let p_multi = hybrid(64, capped(4));
    let mut st = SchedulerState::new();
    let (r0, _rx0) = request(&prompt(1, 3), 2);
    let (r1, _rx1) = request(&prompt(101, 3), 1);
    let (r2, _rx2) = request(&prompt(201, 3), 2);
    st.enqueue(r0, &p_multi);
    st.enqueue(r1, &p_multi);
    st.enqueue(r2, &p_multi);
    let step1 = st.step(&p_multi);
    let b1 = step1.batch.as_ref().context("multi pass 1")?;
    assert_eq!(
        step1.spans.iter().map(|(at, _)| *at).collect::<Vec<_>>(),
        vec![1, 4],
        "span before pos stays at 1, span at 3 removed, span after 3 shifts 5 -> 4"
    );
    let ids1: Vec<u64> = b1.events.iter().map(|ev| ev.event_id).collect();
    assert_eq!(ids1, vec![1, 2, 3, 4, 5]);
    let payload1 = encode_batch(b1, Some(0), Wire::Vllm, &step1.spans);
    let decoded1: WireBatch = rmp_serde::from_slice(&payload1)?;
    let wire_spans: Vec<_> = decoded1
        .events
        .iter()
        .filter_map(|ev| match ev {
            WireEvent::BlockStored(s) if s.tail.group_idx == Some(1) => Some(s.token_ids.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        wire_spans,
        vec![
            WireTokens::Ids((1..=12u32).collect()),
            WireTokens::Ids((201..=212u32).collect()),
        ]
    );
    let mut normalizer = Normalizer::new();
    let norm1 = normalizer.normalize_batch(decoded1, b1.sequence_number, &mut 0);
    let g1_hashes: Vec<i64> = norm1
        .events
        .iter()
        .filter_map(|ev| match &ev.data {
            Some(Data::Stored(s)) if s.group_idx == Some(1) => Some(&s.blocks),
            _ => None,
        })
        .flatten()
        .map(|b| b.block_hash)
        .collect();
    assert_eq!(
        g1_hashes,
        [
            keys(&prompt(1, 3))[1] as i64,
            keys(&prompt(1, 3))[2] as i64,
            keys(&prompt(201, 3))[1] as i64,
            keys(&prompt(201, 3))[2] as i64,
        ]
    );
    let step2 = st.step(&p_multi);
    assert_eq!(step2.batch, None);
    let (r3, _rx3) = request(&prompt(301, 2), 1);
    st.enqueue(r3, &p_multi);
    let step3 = st.step(&p_multi);
    let b3 = step3.batch.as_ref().context("multi pass 3")?;
    assert_eq!(b3.events[0].event_id, 6);
    Ok(())
}

#[tokio::test]
async fn abort_and_reap_trim_capped_window_groups_immediately() -> Result<()> {
    let p = prompt(1, 2);
    let kp = keys(&p);
    for (do_abort, host_blocks) in [(true, 0usize), (false, 0), (true, 8), (false, 8)] {
        let tiers = TierParams {
            host_cache_blocks: host_blocks,
            group_cache_blocks: vec![None, Some(0)],
            ..TierParams::default()
        };
        let cfg = EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 50.0,
                decode_per_req_ms: 0.0,
            },
            ..hybrid(64, tiers)
        };
        let mut bed = Bed::start(cfg).await?;
        let mut rx = submit(&bed.engine, &p, 10, None, None);
        wait_tokens(&mut rx, 1).await?;
        bed.engine.pause();
        assert_eq!(bed.engine.load().num_running_reqs, 1);
        assert_eq!(
            [held(&bed.engine, kp[0]), held(&bed.engine, kp[1])],
            [(0b11, 0), (0b11, 0)]
        );

        let start = last_batch(&bed.engine);
        if do_abort {
            bed.engine.abort("1-10".to_string());
            loop {
                let ev = timeout(BOUND, rx.recv()).await?.context("abort done")?;
                if let GenEvent::Done { finish_reason, .. } = ev {
                    assert_eq!(finish_reason, "abort");
                    break;
                }
            }
        } else {
            drop(rx);
            bed.engine.reap_closed();
        }
        wait_idle(&bed.engine).await?;

        let want_host = if host_blocks > 0 { 0b10 } else { 0 };
        assert_eq!(
            [held(&bed.engine, kp[0]), held(&bed.engine, kp[1])],
            [(0b01, want_host), (0b01, want_host)],
            "do_abort={do_abort}, host={host_blocks}"
        );
        let events = describe(&batches(&bed.engine, start).await?);
        let mut want = vec![event("-unset/1", &[kp[1], kp[0]])];
        if host_blocks > 0 {
            want.splice(0..0, [event("+CPU/1", &kp[..1]), event("+CPU/1", &kp[1..])]);
        }
        assert_eq!(events, want, "do_abort={do_abort}, host={host_blocks}");
        if host_blocks == 0 {
            assert_eq!(hit(&bed.engine, &p), (0, 0));
        }
        bed.check("post-cancel trim").await?;

        bed.engine.resume();
        if host_blocks == 0 {
            assert_eq!(run(&bed.engine, &p).await?, 0);
        }
        bed.stop().await?;
    }
    Ok(())
}

/// The shared tier drops its oldest blocks first, so a block's tick there is its age.
#[tokio::test]
async fn a_block_its_group_drops_is_not_new_in_the_shared_tier() -> Result<()> {
    let engine = Engine::spawn(EngineParams {
        global_l3_blocks: 1024,
        ..hybrid(64, capped(2))
    });
    let (a, b) = (prompt(881_001, 4), prompt(882_001, 4));
    let ticks = |prompt: &[u32]| -> Vec<Option<u64>> {
        let shared = global_l3().lock().unwrap_or_else(|p| p.into_inner());
        let tick = |key| shared.tick_of.get(key).copied();
        keys(prompt).iter().map(tick).collect()
    };
    run(&engine, &a).await?;
    let written = ticks(&a);
    assert!(written.iter().all(Option::is_some), "{written:?}");
    run(&engine, &b).await?;
    let of_a = keys(&a).into_iter().map(|key| held(&engine, key));
    assert_eq!(
        of_a.collect::<Vec<_>>(),
        [(0b01, 0); 4],
        "a lost its window"
    );
    assert_eq!(ticks(&a), written);
    assert!(
        ticks(&b).iter().all(|tick| *tick > written[0]),
        "b is newer"
    );
    Ok(())
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 33) as u32 % n
    }
}

/// Compares after every round: a truth that goes wrong in one pass can be right again later.
#[tokio::test(start_paused = true)]
async fn under_random_load_the_events_and_the_engine_agree() -> Result<()> {
    let full = KvCacheGroup::full_attention;
    let shapes = [
        (vec![full()], vec![]),
        (vec![full(), window(8)], vec![]),
        (vec![full(), window(8)], vec![None, Some(3)]),
        (vec![window(12), full()], vec![Some(2), None]),
        (vec![window(8)], vec![Some(3)]),
    ];
    let hosts = [
        (0, false),
        (1, false),
        (7, false),
        (1, true),
        (2, true),
        (7, true),
    ];
    // A small budget splits a prefill over passes; a hit step leaves held blocks to compute again.
    let budgets = [(8192, None), (6, None), (8192, Some(8))];
    for (groups, caps) in &shapes {
        for (host_blocks, write_through) in hosts {
            for (max_batched_tokens, prefix_hit_step) in budgets {
                let tiers = TierParams {
                    group_cache_blocks: caps.clone(),
                    ..host(host_blocks, write_through)
                };
                let params = EngineParams {
                    kv_cache_groups: groups.clone(),
                    max_batched_tokens,
                    prefix_hit_step,
                    ..params(12, tiers)
                };
                let case = format!(
                    "{groups:?}, {:?}, budget {max_batched_tokens}, step {prefix_hit_step:?}",
                    params.tiers
                );
                random_load(params, &case).await?;
            }
        }
    }
    Ok(())
}

async fn random_load(params: EngineParams, case: &str) -> Result<()> {
    let (groups, tiers) = (params.kv_cache_groups.clone(), params.tiers.clone());
    let engine = Engine::spawn(params);
    let mut rng = Rng(tiers.host_cache_blocks as u64 + 1);
    let (mut normalizer, mut state) = (Normalizer::new(), LiveState::new());
    let (mut seen, mut events) = (0, 0);
    for round in 0..40 {
        let case = format!("{case}, round {round}");
        let mut waiting = Vec::new();
        for _ in 0..=rng.below(3) {
            let mut ids = whole(1000 * rng.below(3), 1 + rng.below(4));
            let branch = 10_000 * (1 + rng.below(3));
            ids.extend(branch..branch + rng.below(9));
            waiting.push((ids, 1 + rng.below(9)));
        }
        let reset = rng.below(8) == 0;
        let alone = (waiting.len() == 1 && !reset).then(|| hit(&engine, &waiting[0].0).0);
        let mut running = Vec::new();
        for (ids, max_new) in &waiting {
            running.push(submit(&engine, ids, *max_new, None, None));
        }
        if reset {
            for _ in 0..rng.below(4) {
                yield_now().await;
            }
            engine.reset();
        }
        for rx in running {
            let cached = finish(rx).await?;
            assert_eq!(alone.unwrap_or(cached), cached, "{case}: the truth held");
        }
        let is_clear = |event: &KvCacheEvent| matches!(event.data, Some(Data::Cleared(_)));
        let mut published = batches(&engine, seen).await?;
        while reset && !published.iter().flat_map(|b| &b.events).any(is_clear) {
            yield_now().await;
            published = batches(&engine, seen).await?;
        }
        seen = last_batch(&engine);
        for event in published.iter().flat_map(|batch| &batch.events) {
            events += 1;
            assert_eq!(event.event_id, events, "{case}: event ids go up by one");
        }
        for batch in relayed(&mut normalizer, &published)? {
            state.apply(&batch);
        }
        assert_state(&state, &engine, &groups, &case);

        let truth = engine.tier_truth();
        let on_host = truth.values().filter(|held| held.host != 0).count();
        assert!(on_host <= tiers.host_cache_blocks, "{case}: {on_host}");
        for (index, cap) in tiers.group_cache_blocks.iter().enumerate() {
            let in_group = |held: &&BlockCopies| held.device >> index & 1 != 0;
            let blocks = truth.values().filter(in_group).count();
            assert!(cap.is_none_or(|cap| blocks <= cap), "{case}: {blocks}");
        }
    }
    ensure!(events > 0, "{case}: the load stored blocks");
    Ok(())
}
