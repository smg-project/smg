//! Host copies and caps on single cache groups: what the engine holds is what its KV events say.

use std::collections::BTreeMap;

use anyhow::{ensure, Context as _, Result};
use engine_servicer::{
    kv_events::{KvEventRelay, RankSource, RelayConfig},
    kv_state::LiveState,
    kv_wire::{Normalizer, WireBatch},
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

pub(super) const BOUND: Duration = Duration::from_secs(10);
pub(super) const BLOCK: u32 = 4;

pub(super) fn params(device_blocks: u64, tiers: TierParams) -> EngineParams {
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

pub(super) fn host(blocks: usize, write_through: bool) -> TierParams {
    TierParams {
        host_cache_blocks: blocks,
        host_write_through: write_through,
        ..TierParams::default()
    }
}

pub(super) fn cap_host(host_cache_blocks: usize, caps: &[Option<usize>]) -> TierParams {
    TierParams {
        host_cache_blocks,
        group_cache_blocks: caps.to_vec(),
        ..TierParams::default()
    }
}

/// Room for `blocks` device blocks in the second cache group.
pub(super) fn capped(blocks: usize) -> TierParams {
    cap_host(0, &[None, Some(blocks)])
}

pub(super) fn window(sliding_window: u32) -> KvCacheGroup {
    KvCacheGroup {
        kind: "sliding_window".to_string(),
        sliding_window,
    }
}

fn mamba() -> KvCacheGroup {
    KvCacheGroup {
        kind: "mamba".to_string(),
        sliding_window: 0,
    }
}

pub(super) fn mamba_cfg(device_blocks: u64, tiers: TierParams) -> EngineParams {
    EngineParams {
        kv_cache_groups: vec![KvCacheGroup::full_attention(), mamba()],
        ..params(device_blocks, tiers)
    }
}

pub(super) fn cpu_stored(batches: &[KvEventBatch]) -> Vec<&KvBlocksStored> {
    batches
        .iter()
        .flat_map(|b| &b.events)
        .filter_map(|e| match &e.data {
            Some(Data::Stored(s)) if s.medium.as_deref() == Some("CPU") => Some(s),
            _ => None,
        })
        .collect()
}

pub(super) fn host_parent_of(batch: &KvEventBatch, key: u64) -> Option<Option<i64>> {
    cpu_stored(std::slice::from_ref(batch))
        .into_iter()
        .find(|s| s.blocks[0].block_hash == key as i64)
        .map(|s| s.parent_block_hash)
}

pub(super) fn step_prompts(
    p: &EngineParams,
    prompts: &[(&[u32], u32)],
    salt: Option<&str>,
) -> (SchedulerState, Step) {
    let (mut st, mut _rxs) = (SchedulerState::new(), Vec::new());
    for &(ids, max_new) in prompts {
        let (req, rx) = request(ids, max_new);
        st.enqueue_salted(req, None, salt.map(str::to_string), p);
        _rxs.push(rx);
    }
    let step = st.step(p);
    (st, step)
}

pub(super) fn hybrid(device_blocks: u64, tiers: TierParams) -> EngineParams {
    EngineParams {
        kv_cache_groups: vec![KvCacheGroup::full_attention(), window(8)],
        ..params(device_blocks, tiers)
    }
}

/// `blocks` full blocks and one token more, so that every full block can be a hit.
pub(super) fn prompt(first: u32, blocks: u32) -> Vec<u32> {
    (first..=first + blocks * BLOCK).collect()
}

/// `blocks` full blocks: a request computes the last one again even when it is held.
pub(super) fn whole(first: u32, blocks: u32) -> Vec<u32> {
    (first..first + blocks * BLOCK).collect()
}

pub(super) fn keys(prompt: &[u32]) -> Vec<u64> {
    Engine::block_keys(prompt, BLOCK as usize)
}

pub(super) fn request(
    prompt: &[u32],
    max_new: u32,
) -> (NewRequest, mpsc::UnboundedReceiver<GenEvent>) {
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

pub(super) fn submit(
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
pub(super) async fn finish(mut rx: mpsc::UnboundedReceiver<GenEvent>) -> Result<u32> {
    loop {
        let event = timeout(BOUND, rx.recv()).await?;
        if let GenEvent::Done { cached_tokens, .. } = event.context("the request was dropped")? {
            return Ok(cached_tokens);
        }
    }
}

pub(super) async fn run(engine: &Engine, prompt: &[u32]) -> Result<u32> {
    finish(submit(engine, prompt, 1, None, None)).await
}

/// `(cached_tokens, restored_tokens)` the engine would serve `prompt` with now.
pub(super) fn hit(engine: &Engine, prompt: &[u32]) -> (u32, u32) {
    let truth = engine.cached_tokens_for(prompt);
    (truth.cached_tokens, truth.restored_tokens)
}

fn held(engine: &Engine, key: u64) -> (u8, u8) {
    let BlockCopies { device, host } = engine.tier_truth().get(&key).copied().unwrap_or_default();
    (device, host)
}

pub(super) fn last_batch(engine: &Engine) -> u64 {
    engine.load().num_kv_batches as u64
}

/// The engine's batches after sequence `after`.
pub(super) async fn batches(engine: &Engine, after: u64) -> Result<Vec<KvEventBatch>> {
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
    let events: Vec<_> = batches
        .iter()
        .flat_map(|b| b.events.iter().cloned())
        .collect();
    describe_events(&events)
}

fn describe_events(events: &[KvCacheEvent]) -> Vec<(String, Vec<u64>)> {
    let unsigned = |hashes: Vec<i64>| hashes.into_iter().map(|hash| hash as u64).collect();
    events
        .iter()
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

pub(super) fn describe_one(batch: &KvEventBatch) -> Vec<(String, Vec<u64>)> {
    describe_events(&batch.events)
}

pub(super) fn event(name: &str, blocks: &[u64]) -> (String, Vec<u64>) {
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
                        let b = live.next().await.context("the relay ended the stream")??;
                        if !b.replayed {
                            return anyhow::Ok(b.sequence_number);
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
                let b = live.next().await.context("the relay ended the stream")??;
                read = Some(read.unwrap_or(0).max(b.sequence_number));
            }
            anyhow::Ok(read.unwrap_or(0))
        })
        .await??;
        let (state, stop) = (LiveState::new(), stop);
        Ok(Self {
            engine,
            groups,
            relay,
            live,
            seen,
            state,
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
        let snap = format!("{case}, snapshot");
        assert_state(&state, &self.engine, &self.groups, &snap);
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
    assert_eq!(hit(&bed.engine, &a), (8, 8));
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
    assert_eq!(
        (bed.engine.copy_count(ka[1]), hit(&bed.engine, &a)),
        (0, (4, 4))
    );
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
        (held(&bed.engine, ka[0]), hit(&bed.engine, &a)),
        ((1, 1), (8, 0))
    );
    bed.check("the head of a restored").await?;
    bed.stop().await
}

#[test]
fn the_host_tier_remembers_the_events_of_device_blocks_alone() {
    let (off, _) = run_one(&params(3, TierParams::default()), &prompt(1, 2));
    assert_eq!((off.pool.cached(), off.host.remembered()), (2, 0));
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
            event("+CPU/0", &ka[1..])
        ]
    );
    assert_eq!((copies(&bed), hit(&bed.engine, &a)), ([2, 2], (8, 0)));
    bed.check("a on both").await?;
    let start = last_batch(&bed.engine);
    run(&bed.engine, &b).await?;
    assert_eq!(
        describe(&batches(&bed.engine, start).await?)[0],
        event("-unset/0", &[ka[1], ka[0]])
    );
    assert_eq!((copies(&bed), hit(&bed.engine, &a)), ([1, 1], (8, 8)));
    bed.check("a on Host alone").await?;
    run(&bed.engine, &c).await?;
    assert_eq!(
        (
            copies(&bed),
            hit(&bed.engine, &a),
            run(&bed.engine, &a).await?
        ),
        ([0, 0], (0, 0), 0)
    );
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
        assert_eq!(copies(&bed), [2, 2, 1, 1]);
        bed.check("first").await?;
        let start = last_batch(&bed.engine);
        assert_eq!(run(&bed.engine, &a).await?, 12);
        let events = describe(&batches(&bed.engine, start).await?);
        assert!(events.iter().all(|(n, _)| n.contains("CPU")), "{events:?}");
        assert_eq!(
            (copies(&bed), held(&bed.engine, ka[3])),
            ([2, 1, 1, 2], (mask, mask))
        );
        bed.check("second").await?;
        bed.stop().await?;
    }

    // The same for a block that decoding fills.
    let engine = Engine::spawn(params(64, host(1, true)));
    for other in [prompt(101, 1), prompt(201, 1)] {
        run(&engine, &other).await?;
        let start = last_batch(&engine);
        finish(submit(&engine, &[1, 2, 3], 3, None, None)).await?;
        let events = describe(&batches(&engine, start).await?);
        let filled = events
            .iter()
            .find(|(n, _)| n == "+CPU/0")
            .context("no Host copy")?
            .1[0];
        assert_eq!(
            (held(&engine, filled), held(&engine, keys(&other)[0])),
            ((1, 1), (1, 0))
        );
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
        ..params(64, cap_host(0, &[Some(1)]))
    });
    run(&engine, &b).await?;
    assert_eq!(engine.tier_truth().into_keys().collect::<Vec<_>>(), [kb[2]]);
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
        let events: Vec<_> = cleared.iter().flat_map(|b| &b.events).collect();
        assert!(matches!(events[..], [e] if matches!(e.data, Some(Data::Cleared(_)))));
        assert!(bed.engine.tier_truth().is_empty());
        assert_eq!(
            (hit(&bed.engine, &a), hit(&bed.engine, &b)),
            ((0, 0), (0, 0))
        );
        bed.check("cleared").await?;
        assert_eq!(bed.state.blocks(), 0);
        let start = last_batch(&bed.engine);
        assert_eq!(run(&bed.engine, &a).await?, 0);
        assert_eq!(describe(&batches(&bed.engine, start).await?), first);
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
    assert_eq!((hit(&engine, &a), hit(&engine, &b)), ((8, 8), (8, 0)));
    let start = last_batch(&engine);
    assert!(engine.reset_prefix_cache(false).await);
    let cleared = batches(&engine, start).await?;
    let events: Vec<_> = cleared.iter().flat_map(|b| &b.events).collect();
    assert!(matches!(events[..], [e] if matches!(e.data, Some(Data::Cleared(_)))));
    assert!(engine.tier_truth().is_empty());
    assert_eq!(
        (hit(&engine, &a), hit(&engine, &b), run(&engine, &a).await?),
        ((0, 0), (0, 0), 0)
    );
    Ok(())
}

#[tokio::test]
async fn a_window_group_evicts_while_full_attention_keeps_its_blocks() -> Result<()> {
    let [a, b] = [prompt(1, 4), prompt(101, 4)];
    let ka = keys(&a);
    for (host_blocks, a_hit, tail_held) in [(0, (0, 0), (0b01, 0)), (8, (16, 16), (0b01, 0b10))] {
        let mut bed = Bed::start(hybrid(64, cap_host(host_blocks, &[Some(0), Some(2)]))).await?;
        run(&bed.engine, &a).await?;
        let of_a = |bed: &Bed| [0, 1, 2, 3].map(|at| held(&bed.engine, ka[at]));
        assert_eq!(of_a(&bed), [(0b01, 0), (0b01, 0), (0b11, 0), (0b11, 0)]);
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
        assert_eq!(bed.engine.cache_len(), 8);
        assert_eq!(
            (hit(&bed.engine, &a), hit(&bed.engine, &b)),
            (a_hit, (16, 0))
        );
        bed.check("past the cap").await?;

        assert_eq!(run(&bed.engine, &a).await?, a_hit.0);
        assert_eq!(
            (held(&bed.engine, ka[3]).0, hit(&bed.engine, &a)),
            (0b11, (16, 0))
        );
        bed.check("a's window back").await?;
        bed.stop().await?;
    }
    Ok(())
}

#[tokio::test]
async fn mamba_eviction_spills_to_host_and_removes_from_device() -> Result<()> {
    let [a, b] = [prompt(1, 2), prompt(101, 2)];
    let [ka, kb] = [keys(&a), keys(&b)];
    let mut bed = Bed::start(mamba_cfg(3, host(8, false))).await?;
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
    let mut bed = Bed::start(mamba_cfg(64, cap_host(8, &[None, Some(0)]))).await?;
    let (p0, start) = (whole(1, 1), last_batch(&bed.engine));
    let b0 = keys(&p0)[0];
    finish(submit(&bed.engine, &p0, 5, None, None)).await?;
    let published = batches(&bed.engine, start).await?;
    let n = published.len();
    ensure!(n >= 2, "finish pass splits stores and trims: {published:?}");
    let (store_events, trim_events) = (
        describe_one(&published[n - 2]),
        describe_one(&published[n - 1]),
    );
    let b1 = store_events
        .iter()
        .find(|(name, _)| name == "+unset/0")
        .context("missing decode block device store")?
        .1[0];
    assert_eq!(
        store_events,
        [event("+unset/0", &[b1]), event("+unset/1", &[b1])]
    );
    assert_eq!(
        trim_events,
        [
            event("+CPU/1", &[b0]),
            event("+CPU/1", &[b1]),
            event("-unset/1", &[b1, b0])
        ]
    );
    let (_, gw) = replay_both(&published)?;
    assert_eq!(
        (
            gw.parentless_stores,
            gw.group_view_late,
            gw.group_copies(1, b0),
            gw.group_copies(1, b1)
        ),
        (0, 0, 1, 1)
    );
    assert_eq!(
        [held(&bed.engine, b0), held(&bed.engine, b1)],
        [(0b01, 0b10), (0b01, 0b10)]
    );
    bed.check("mamba same-pass free + trim").await?;
    bed.stop().await?;

    let p = mamba_cfg(12, host(8, false));
    let (mut st, mut rxs) = (SchedulerState::new(), Vec::new());
    for first in [101u32, 201, 301] {
        let (req, rx) = request(&whole(first, 2), 9);
        st.enqueue(req, &p);
        rxs.push(rx);
    }
    let (unrec, mut v) = (unrecorded_mask(&p.kv_cache_groups), StepVerifier::new());
    for pass in 1..=8 {
        let step = st.step(&p);
        v.sync(&st, &step, &p.kv_cache_groups, &format!("pass {pass}"))?;
    }
    let c2 = st.running[2].held[2];
    assert_eq!(st.pool.groups_of(c2, unrec), 0b01);
    let p9 = st.step(&p);
    assert!(st.preemptions == 1 && p9.evicted.contains(&c2));
    let ev9 = describe_one(p9.batch.as_ref().context("pass 9")?);
    assert!(
        ev9.contains(&event("+CPU/0", &[c2])) && ev9.contains(&event("+CPU/1", &[c2])),
        "{ev9:?}"
    );
    assert!(!ev9
        .iter()
        .any(|(n, h)| (n == "+unset/1" || n == "-unset/1") && h.contains(&c2)));
    assert!(ev9.iter().any(|(n, h)| n == "-unset/0" && h.contains(&c2)));
    v.sync(&st, &p9, &p.kv_cache_groups, "pass 9")?;
    assert_eq!(v.host.get(&c2).copied(), Some(0b11));
    let p10 = st.step(&p);
    assert!(st.is_idle());
    v.sync(&st, &p10, &p.kv_cache_groups, "pass 10")?;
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
        batches
            .iter()
            .flat_map(|b| b.events.iter().filter_map(|e| e.data.clone()))
            .filter(|d| match d {
                Data::Stored(s) => s.medium.as_deref() == Some("CPU"),
                Data::Removed(r) => r.medium.as_deref() == Some("CPU"),
                Data::Cleared(_) => false,
            })
            .collect()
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
    let mut from_relay = of_host(&relayed(&mut Normalizer::new(), &plain)?);
    for data in &mut from_relay {
        match data {
            Data::Stored(s) => s.locality = None,
            Data::Removed(r) => r.locality = None,
            Data::Cleared(_) => {}
        }
    }
    assert_eq!(from_relay, on_host);
    for batch in &plain {
        let mut stripped = batch.clone();
        for ev in &mut stripped.events {
            match &mut ev.data {
                Some(Data::Stored(s)) => (s.tier, s.medium) = (None, None),
                Some(Data::Removed(r)) => (r.tier, r.medium) = (None, None),
                _ => {}
            }
        }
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
    let bs = batches(&engine, 0).await?;
    let on_host: Vec<_> = cpu_stored(&bs)
        .into_iter()
        .map(|s| {
            (
                s.group_idx.expect("g"),
                s.kv_cache_spec_kind.clone().expect("k"),
                s.kv_cache_spec_sliding_window,
            )
        })
        .collect();
    let each = [
        (0, "full_attention".to_string(), None),
        (1, "sliding_window".to_string(), Some(8)),
    ];
    assert_eq!(on_host, [each.clone(), each].concat());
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
    assert_eq!(
        keys(&a)
            .iter()
            .map(|&k| held(&shared, k))
            .collect::<Vec<_>>(),
        [(0, 1), (0, 0), (0, 0)]
    );
    assert_eq!(hit(&shared, &longer), (12, 12));
    let before = global_l3_stats().1;
    assert_eq!(run(&shared, &longer).await?, 12);
    assert!(global_l3_stats().1 >= before + 8);

    // Exact L3 counter check on isolated tiers: mixed (4 Host + 8 L3) and aligned (8 Host + 0 L3).
    let check_l3 = |base: EngineParams, prompts: [&[u32]; 3], want: (u32, u32)| {
        let tier: &'static Mutex<GlobalL3> = Box::leak(Box::new(Mutex::new(GlobalL3::default())));
        let mut st = SchedulerState::new();
        st.l3 = tier;
        let p = EngineParams {
            global_l3_blocks: 1024,
            global_l3_ms_per_token: 10.0,
            ..base
        };
        let mut step = None;
        for ids in prompts {
            let (req, _rx) = request(ids, 1);
            st.enqueue(req, &p);
            let mut s = st.step(&p);
            finish_pass(&st, &mut s, &p);
            step = Some(s);
        }
        let s = step.expect("last step");
        assert_eq!((s.admitted[0].restored_tokens, s.restored_tokens), want);
        assert_eq!(
            tier.lock().unwrap_or_else(|e| e.into_inner()).stats().1,
            u64::from(want.1)
        );
        let lo = Duration::from_millis(u64::from(want.0) * 10);
        assert!(
            s.duration >= lo && s.duration < lo + Duration::from_millis(5),
            "{:?}",
            s.duration
        );
        (st, p)
    };
    let (st, p_mix) = check_l3(
        params(6, host(1, false)),
        [&a, &prompt(886_001, 5), &longer],
        (12, 8),
    );
    let p2 = prompt(887_001, 2);
    let _ = check_l3(
        hybrid(3, host(2, false)),
        [&p2, &prompt(887_101, 2), &p2],
        (8, 0),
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
    let r = records_since(0, usize::MAX)
        .into_iter()
        .find(|r| r.request_id == "888001-2")
        .context("cold")?;
    assert_eq!((r.cached_tokens, r.oracle_tokens), (0, 8));
    Ok(())
}

/// Applies one batch with `crates/worker/src/kv_events/apply.rs`'s deferred non-main store order.
fn apply_deferred(state: &mut LiveState, batch: &KvEventBatch, main_shown: bool) {
    let is_group_store = |event: &KvCacheEvent| {
        matches!(
            &event.data,
            Some(Data::Stored(s))
                if s.kv_cache_spec_kind
                    .as_deref()
                    .is_some_and(|k| !KvCacheGroup::MAIN_KINDS.contains(&k))
                    && (main_shown || s.blocks.iter().all(|b| b.token_ids.is_empty()))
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

pub(super) async fn wait_tokens(
    rx: &mut mpsc::UnboundedReceiver<GenEvent>,
    count: usize,
) -> Result<()> {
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

pub(super) async fn wait_idle(engine: &Engine) -> Result<()> {
    timeout(BOUND, async {
        while engine.load().num_running_reqs > 0 {
            yield_now().await;
        }
    })
    .await?;
    Ok(())
}

pub(super) fn slow_timing() -> TimingModel {
    TimingModel::Linear {
        prefill_tps: 1e9,
        decode_base_ms: 50.0,
        decode_per_req_ms: 0.0,
    }
}

async fn cancel_running(
    engine: &Engine,
    do_abort: bool,
    mut rx: mpsc::UnboundedReceiver<GenEvent>,
    id: String,
) -> Result<()> {
    if do_abort {
        engine.abort(id);
        loop {
            if let GenEvent::Done { finish_reason, .. } =
                timeout(BOUND, rx.recv()).await?.context("abort done")?
            {
                assert_eq!(finish_reason, "abort");
                break;
            }
        }
    } else {
        drop(rx);
        engine.reap_closed();
    }
    wait_idle(engine).await
}

pub(super) fn relay_step(normalizer: &mut Normalizer, step: &Step) -> Result<Vec<KvEventBatch>> {
    let mut out = Vec::new();
    if let Some(b1) = &step.batch {
        let payload = encode_batch(b1, Some(0), Wire::Vllm, &step.spans);
        let decoded: WireBatch = rmp_serde::from_slice(&payload)?;
        out.push(normalizer.normalize_batch(decoded, b1.sequence_number, &mut 0));
    }
    if let Some(b2) = &step.tiers.trim_batch {
        out.extend(relayed(normalizer, std::slice::from_ref(b2))?);
    }
    Ok(out)
}

struct StepVerifier {
    norm: Normalizer,
    state: LiveState,
    host: BTreeMap<u64, u8>,
}

impl StepVerifier {
    fn new() -> Self {
        let (norm, state, host) = (Normalizer::new(), LiveState::new(), BTreeMap::new());
        Self { norm, state, host }
    }

    fn sync(
        &mut self,
        st: &SchedulerState,
        step: &Step,
        groups: &[KvCacheGroup],
        case: &str,
    ) -> Result<()> {
        for key in &step.tiers.host.0 {
            self.host.remove(key);
        }
        self.host.extend(step.tiers.host.1.iter().copied());
        for batch in relay_step(&mut self.norm, step)? {
            self.state.apply(&batch);
        }
        let (unrec, mut truth) = (unrecorded_mask(groups), BTreeMap::<u64, BlockCopies>::new());
        for &k in st.pool.refs.keys() {
            truth.entry(k).or_default().device = st.pool.groups_of(k, unrec);
        }
        for (&k, &m) in &self.host {
            truth.entry(k).or_default().host = m;
        }
        truth.retain(|_, c| *c != BlockCopies::default());
        assert_truth(&self.state, &truth, groups, case);
        Ok(())
    }
}

async fn pause_mamba_decode(
    cfg: EngineParams,
    first: u32,
) -> Result<(Bed, u64, u64, u64, mpsc::UnboundedReceiver<GenEvent>)> {
    let bed = Bed::start(cfg).await?;
    let (before, p) = (last_batch(&bed.engine), whole(first, 1));
    let (b0, mut rx) = (keys(&p)[0], submit(&bed.engine, &p, 10, None, None));
    wait_tokens(&mut rx, 5).await?;
    bed.engine.pause();
    let b1 = bed
        .engine
        .tier_truth()
        .into_keys()
        .find(|&k| k != b0)
        .context("b1")?;
    Ok((bed, before, b0, b1, rx))
}

#[tokio::test]
async fn mamba_write_through_copies_free_time_decode_blocks_across_release_paths() -> Result<()> {
    let mut bed = Bed::start(mamba_cfg(64, host(8, true))).await?;
    let (p0, start) = (whole(1, 1), last_batch(&bed.engine));
    let b0 = keys(&p0)[0];
    finish(submit(&bed.engine, &p0, 5, None, None)).await?;
    let published = batches(&bed.engine, start).await?;
    let finish_events = describe_one(published.last().context("finish batch")?);
    let b1 = bed
        .engine
        .tier_truth()
        .into_keys()
        .find(|&k| k != b0)
        .context("b1")?;
    assert_eq!(held(&bed.engine, b1), (0b11, 0b11), "{finish_events:?}");
    assert!(
        finish_events.contains(&event("+CPU/1", &[b1])),
        "{finish_events:?}"
    );
    bed.check("mamba write-through finish").await?;
    bed.stop().await?;

    for (first, do_abort) in [(1u32, true), (101u32, false)] {
        let cfg = EngineParams {
            timing: slow_timing(),
            ..mamba_cfg(64, host(8, true))
        };
        let (mut bed, _, _, b1, rx) = pause_mamba_decode(cfg, first).await?;
        assert_eq!(held(&bed.engine, b1), (0b01, 0b01));
        let start = last_batch(&bed.engine);
        cancel_running(&bed.engine, do_abort, rx, format!("{first}-10")).await?;
        assert_eq!(
            describe(&batches(&bed.engine, start).await?),
            [event("+unset/1", &[b1]), event("+CPU/1", &[b1])]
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

    let p_preempt = mamba_cfg(7, host(8, true));
    let (mut st, mut v) = (SchedulerState::new(), StepVerifier::new());
    let ((r0, _rx0), (r1, _rx1)) = (request(&whole(1, 1), 9), request(&whole(101, 1), 9));
    st.enqueue(r0, &p_preempt);
    st.enqueue(r1, &p_preempt);
    let unrec = unrecorded_mask(&p_preempt.kv_cache_groups);
    let (mut victim_b1, mut saw_preempt) = (None, false);
    for pass in 1..=12 {
        if pass == 6 {
            victim_b1 = Some(st.running[1].held[1]);
        }
        let step = st.step(&p_preempt);
        v.sync(&st, &step, &p_preempt.kv_cache_groups, "preempt wt")?;
        if !saw_preempt && st.preemptions == 1 {
            saw_preempt = true;
            let b1 = victim_b1.context("victim b1")?;
            assert!(step.evicted.is_empty());
            assert_eq!(
                (st.pool.groups_of(b1, unrec), v.host.get(&b1).copied()),
                (0b11, Some(0b11))
            );
            assert!(describe_one(step.batch.as_ref().context("preempt")?)
                .contains(&event("+CPU/1", &[b1])));
        }
    }
    assert!(saw_preempt);
    Ok(())
}

pub(super) fn run_one(p: &EngineParams, ids: &[u32]) -> (SchedulerState, Step) {
    let mut st = SchedulerState::new();
    let (req, _rx) = request(ids, 1);
    st.enqueue(req, p);
    let step = st.step(p);
    (st, step)
}

fn replay_both(batches: &[KvEventBatch]) -> Result<(LiveState, GatewayView)> {
    let (mut deferred, mut gw) = (LiveState::new(), GatewayView::default());
    for batch in relayed(&mut Normalizer::new(), batches)? {
        gw.apply(&batch);
        apply_deferred(&mut deferred, &batch, gw.main_shown);
    }
    Ok((deferred, gw))
}

pub(super) fn gw_from_step(step: &Step) -> Result<GatewayView> {
    let mut gw = GatewayView::default();
    for norm in relay_step(&mut Normalizer::new(), step)? {
        gw.apply(&norm);
    }
    Ok(gw)
}

type GroupTable = (bool, BTreeMap<u32, (u32, u64)>, BTreeMap<(u32, u64), u32>);

/// Mirrors `crates/worker/src/kv_events/apply.rs`, `groups.rs` cap scoring, and `ChainIndex` roots.
#[derive(Default)]
pub(super) struct GatewayView {
    main_shown: bool,
    non_main: BTreeSet<u32>,
    pub(super) blocks: BTreeMap<u64, [u32; 2]>,
    trie: BTreeMap<(Option<u64>, Vec<u32>), u64>,
    groups: Option<GroupTable>,
    pub(super) parentless_stores: u64,
    parentless_blocks: u64,
    group_view_late: u64,
}

impl GatewayView {
    fn is_group_store(&self, s: &KvBlocksStored) -> bool {
        let tf = s.blocks.iter().any(|b| !b.token_ids.is_empty());
        match (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
            (Some(k), Some(_)) => {
                !KvCacheGroup::MAIN_KINDS.contains(&k) && (self.main_shown || !tf)
            }
            (None, Some(g)) => self.non_main.contains(&g),
            _ => false,
        }
    }

    fn apply(&mut self, batch: &KvEventBatch) {
        let is_main = |k: &str| KvCacheGroup::MAIN_KINDS.contains(&k);
        self.main_shown |= batch.events.iter().any(|ev| match &ev.data {
            Some(Data::Stored(s)) => s
                .kv_cache_spec_kind
                .as_deref()
                .map_or_else(|| s.group_idx.is_none(), is_main),
            _ => false,
        });
        let mut hybrid = false;
        for ev in &batch.events {
            if let Some(Data::Stored(s)) = &ev.data {
                if let (Some(k), Some(g)) = (s.kv_cache_spec_kind.as_deref(), s.group_idx) {
                    let tf = s.blocks.iter().any(|b| !b.token_ids.is_empty());
                    if !is_main(k) && (self.main_shown || !tf) {
                        self.non_main.insert(g);
                        hybrid = true;
                    }
                }
            }
        }
        if hybrid && self.groups.is_none() {
            let late = !self.blocks.is_empty();
            self.group_view_late += u64::from(late);
            self.groups = Some((late, BTreeMap::new(), BTreeMap::new()));
        }
        let (def, imm): (Vec<_>, Vec<_>) = batch
            .events
            .iter()
            .partition(|ev| matches!(&ev.data, Some(Data::Stored(s)) if self.is_group_store(s)));
        let tier = |t: Option<i32>, l: Option<i32>| {
            usize::from(t == Some(KvCacheTier::Host as i32) || (t.is_none() && l == Some(1)))
        };
        for ev in imm.into_iter().chain(def) {
            match &ev.data {
                Some(Data::Stored(s)) if self.is_group_store(s) => {
                    let (g, late) = (s.group_idx.unwrap_or(0), !self.blocks.is_empty());
                    let (_, learned, copies) = self
                        .groups
                        .get_or_insert_with(|| (late, BTreeMap::new(), BTreeMap::new()));
                    let e = learned.entry(g).or_default();
                    (e.0, e.1) = (
                        s.kv_cache_spec_sliding_window.unwrap_or(e.0),
                        e.1 + s.blocks.len() as u64,
                    );
                    for b in &s.blocks {
                        *copies.entry((g, b.block_hash as u64)).or_default() += 1;
                    }
                }
                Some(Data::Stored(s)) => {
                    let t = tier(s.tier, s.blocks.first().and_then(|b| b.cache_level));
                    let bad = s
                        .parent_block_hash
                        .is_some_and(|p| !self.blocks.contains_key(&(p as u64)));
                    if bad {
                        self.parentless_stores += 1;
                        self.parentless_blocks += s.blocks.len() as u64;
                    }
                    let mut cur = s.parent_block_hash.map(|p| p as u64);
                    for b in &s.blocks {
                        let k = b.block_hash as u64;
                        if !bad {
                            self.blocks.entry(k).or_default()[t] += 1;
                            self.trie.insert((cur, b.token_ids.clone()), k);
                            cur = Some(k);
                        } else if let Some(c) = self.blocks.get_mut(&k) {
                            c[t] += 1;
                        }
                    }
                }
                Some(Data::Removed(r)) => {
                    if let Some(g) = r.group_idx.filter(|g| self.non_main.contains(g)) {
                        if let Some((_, _, copies)) = &mut self.groups {
                            for &h in &r.block_hashes {
                                let k = (g, h as u64);
                                if copies.get_mut(&k).is_some_and(|n| {
                                    *n -= 1;
                                    *n == 0
                                }) {
                                    copies.remove(&k);
                                }
                            }
                        }
                    } else {
                        let t = tier(r.tier, r.cache_level);
                        for &h in &r.block_hashes {
                            let k = h as u64;
                            if self.blocks.get_mut(&k).is_some_and(|c| {
                                c[t] = c[t].saturating_sub(1);
                                *c == [0, 0]
                            }) {
                                self.blocks.remove(&k);
                                self.trie.retain(|_, v| *v != k);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub(super) fn content_hit_tokens(&self, prompt: &[u32], bs: u32) -> u32 {
        let (mut cur, mut hits) = (None, 0u32);
        for chunk in prompt[..prompt.len().saturating_sub(1)].chunks_exact(bs as usize) {
            let Some(&k) = self.trie.get(&(cur, chunk.to_vec())) else {
                break;
            };
            (cur, hits) = (Some(k), hits + bs);
        }
        hits
    }

    pub(super) fn group_copies(&self, group: u32, key: u64) -> u32 {
        self.groups
            .as_ref()
            .and_then(|(_, _, c)| c.get(&(group, key)).copied())
            .unwrap_or(0)
    }

    fn hit_tokens(&self, prompt: &[u32], bs: u32) -> u32 {
        let ks = keys(prompt);
        let mut cur = ks[..prompt.len().saturating_sub(1) / bs as usize]
            .iter()
            .take_while(|k| self.blocks.contains_key(k))
            .count();
        let Some((_, learned, copies)) = self.groups.as_ref().filter(|g| !g.0) else {
            return cur as u32 * bs;
        };
        for (&g, &(win, _)) in learned.iter().filter(|(_, &(w, p))| p > 0 && w > 0) {
            let need = (win as usize - 1).div_ceil(bs as usize).max(1);
            let (mut run, mut found) = (0usize, None);
            for j in (0..cur).rev() {
                if copies.get(&(g, ks[j])).copied().unwrap_or(0) > 0 {
                    run += 1;
                    if run >= need {
                        found = Some(j + run);
                        break;
                    }
                } else {
                    run = 0;
                }
            }
            cur = cur.min(found.unwrap_or(run));
        }
        cur as u32 * bs
    }
}

#[tokio::test]
async fn same_pass_window_trim_splits_into_ordered_batches_for_deferred_apply() -> Result<()> {
    let (p2, k2) = (prompt(1, 2), keys(&prompt(1, 2)));
    for (host_blocks, want_b1_host, want_hit) in [(0usize, 0u8, 4u32), (8, 0b10, 8)] {
        let mut bed = Bed::start(hybrid(64, cap_host(host_blocks, &[None, Some(1)]))).await?;
        let start = last_batch(&bed.engine);
        run(&bed.engine, &p2).await?;
        let published = batches(&bed.engine, start).await?;
        assert_eq!(published.len(), 2, "store batch then trim batch");
        assert_eq!(
            describe(&published[..1]),
            [event("+unset/0", &k2), event("+unset/1", &k2)]
        );
        let mut want_trim = vec![event("-unset/1", &k2[1..])];
        if host_blocks > 0 {
            want_trim.insert(0, event("+CPU/1", &k2[1..]));
        }
        assert_eq!(describe(&published[1..]), want_trim);
        assert_eq!(
            [held(&bed.engine, k2[0]), held(&bed.engine, k2[1])],
            [(0b11, 0), (0b01, want_b1_host)]
        );
        assert_eq!(hit(&bed.engine, &p2).0, want_hit);
        let (deferred, gw) = replay_both(&published)?;
        assert_state(&deferred, &bed.engine, &bed.groups, "deferred apply");
        assert_eq!(
            (
                gw.hit_tokens(&p2, BLOCK),
                gw.parentless_stores,
                gw.group_view_late
            ),
            (want_hit, 0, 0)
        );
        bed.check("same-pass trim").await?;
        bed.stop().await?;
    }

    let (p3, k3) = (prompt(1, 3), keys(&prompt(1, 3)));
    let (_, step) = run_one(&hybrid(64, capped(1)), &p3);
    assert_eq!(step.spans, vec![(1, (1..=12u32).collect())]);
    let gw = gw_from_step(&step)?;
    assert_eq!(
        (gw.group_copies(1, k3[1]), gw.group_copies(1, k3[2])),
        (1, 0)
    );

    let p_multi = hybrid(64, capped(4));
    let (q0, q1, q2) = (prompt(1, 3), prompt(101, 3), prompt(201, 3));
    let (mut st, step1) = step_prompts(&p_multi, &[(&q0, 2), (&q1, 1), (&q2, 2)], None);
    let b1 = step1.batch.as_ref().context("p1")?;
    let b2 = step1.tiers.trim_batch.as_ref().context("p1 trim")?;
    assert_eq!(
        step1.spans.iter().map(|(at, _)| *at).collect::<Vec<_>>(),
        [1, 3, 5]
    );
    let ids: Vec<_> = b1
        .events
        .iter()
        .chain(&b2.events)
        .map(|e| e.event_id)
        .collect();
    assert_eq!(ids, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(b2.sequence_number, b1.sequence_number + 1);
    let step2 = st.step(&p_multi);
    assert!(step2.batch.is_none() && step2.tiers.trim_batch.is_none());
    let (r3, _rx3) = request(&prompt(301, 2), 1);
    st.enqueue(r3, &p_multi);
    assert_eq!(st.step(&p_multi).batch.context("p3")?.events[0].event_id, 8);
    Ok(())
}

async fn run_cancel_zero_cap(do_abort: bool, host_blocks: usize) -> Result<()> {
    let (p, kp) = (prompt(1, 2), keys(&prompt(1, 2)));
    let cfg = EngineParams {
        timing: slow_timing(),
        ..hybrid(64, cap_host(host_blocks, &[None, Some(0)]))
    };
    let mut bed = Bed::start(cfg).await?;
    let before = last_batch(&bed.engine);
    let mut rx = submit(&bed.engine, &p, 10, None, None);
    wait_tokens(&mut rx, 1).await?;
    bed.engine.pause();
    assert_eq!(bed.engine.load().num_running_reqs, 1);
    assert_eq!(
        [held(&bed.engine, kp[0]), held(&bed.engine, kp[1])],
        [(0b11, 0), (0b11, 0)]
    );
    let start = last_batch(&bed.engine);
    cancel_running(&bed.engine, do_abort, rx, "1-10".to_string()).await?;
    let (want_held, want_hit) = match host_blocks {
        0 => ([(0b01, 0), (0b01, 0)], 0),
        1 => ([(0b01, 0b10), (0b01, 0)], 4),
        _ => ([(0b01, 0b10), (0b01, 0b10)], 8),
    };
    assert_eq!(
        [held(&bed.engine, kp[0]), held(&bed.engine, kp[1])],
        want_held
    );
    let mut want = vec![event("-unset/1", &[kp[1], kp[0]])];
    if host_blocks == 1 {
        want.insert(0, event("+CPU/1", &kp[..1]));
    } else if host_blocks > 1 {
        want.splice(0..0, [event("+CPU/1", &kp[..1]), event("+CPU/1", &kp[1..])]);
    }
    assert_eq!(
        describe(&batches(&bed.engine, start).await?),
        want,
        "do_abort={do_abort}, host={host_blocks}"
    );
    assert_eq!(hit(&bed.engine, &p), (want_hit, want_hit));
    let (deferred, gw) = replay_both(&batches(&bed.engine, before).await?)?;
    assert_state(&deferred, &bed.engine, &bed.groups, "cancel deferred");
    assert_eq!(gw.hit_tokens(&p, BLOCK), want_hit);
    bed.check("post-cancel trim").await?;
    bed.engine.resume();
    if host_blocks == 0 {
        assert_eq!(run(&bed.engine, &p).await?, 0);
    }
    bed.stop().await
}

#[tokio::test]
async fn cancel_with_one_host_slot_coalesces_transient_host_store_for_deferred_apply() -> Result<()>
{
    for do_abort in [true, false] {
        run_cancel_zero_cap(do_abort, 1).await?;
    }
    // Cross-call write-through overflow in one pass shifts two later wire span indices and event IDs.
    let p_wt = hybrid(64, host(1, true));
    let (p0, p1, p2) = (prompt(1, 1), prompt(101, 3), prompt(201, 3));
    let (mut st, step) = step_prompts(&p_wt, &[(&p0, 1), (&p1, 1), (&p2, 1)], None);
    let b = step.batch.as_ref().context("wt overflow batch")?;
    assert_eq!(
        step.spans,
        vec![
            (4, (101..=112u32).collect()),
            (12, (201..=212u32).collect())
        ]
    );
    assert_eq!(
        b.events.iter().map(|e| e.event_id).collect::<Vec<_>>(),
        (1..=b.events.len() as u64).collect::<Vec<_>>()
    );
    let gw = gw_from_step(&step)?;
    let (k0, k1, k2) = (keys(&p0)[0], keys(&p1), keys(&p2));
    assert_eq!(
        [k0, k1[1], k1[2], k2[1], k2[2]].map(|k| gw.group_copies(1, k)),
        [1; 5]
    );
    let (r3, _rx3) = request(&prompt(301, 1), 1);
    st.enqueue(r3, &p_wt);
    assert_eq!(
        st.step(&p_wt).batch.context("next")?.events[0].event_id,
        b.events.len() as u64 + 1
    );
    Ok(())
}

#[tokio::test]
async fn zero_capped_window_preserves_initial_group_discovery_for_gateway() -> Result<()> {
    let cfg = EngineParams {
        kv_cache_groups: vec![KvCacheGroup::full_attention(), window(4)],
        ..params(64, capped(0))
    };
    let (p9, p5, k9) = (prompt(1, 2), prompt(1, 1), keys(&prompt(1, 2)));
    let (_, step) = run_one(&cfg, &p9);
    assert_eq!(
        describe_one(step.batch.as_ref().context("store batch")?),
        [event("+unset/0", &k9), event("+unset/1", &k9[1..])]
    );
    assert_eq!(
        describe_one(step.tiers.trim_batch.as_ref().context("trim batch")?),
        [event("-unset/1", &k9[1..])]
    );
    let gw = gw_from_step(&step)?;
    assert!(gw.groups.as_ref().is_some_and(|g| !g.0));
    assert_eq!((gw.group_view_late, gw.parentless_stores), (0, 0));
    assert_eq!(
        (gw.hit_tokens(&p5, BLOCK), gw.hit_tokens(&p9, BLOCK)),
        (0, 0)
    );
    let mut bed = Bed::start(cfg).await?;
    run(&bed.engine, &p9).await?;
    assert_eq!(
        (hit(&bed.engine, &p5), hit(&bed.engine, &p9)),
        ((0, 0), (0, 0))
    );
    bed.check("zero-capped window discovery").await?;
    bed.stop().await
}

#[tokio::test]
async fn window_only_zero_cap_host_spill_preserves_root_parent_for_apply() -> Result<()> {
    let (p13, k13) = (prompt(1, 3), keys(&prompt(1, 3)));
    let cfg = EngineParams {
        kv_cache_groups: vec![window(8)],
        ..params(64, cap_host(2, &[Some(0)]))
    };
    let (_, step) = run_one(&cfg, &p13);
    let b1 = step.batch.as_ref().context("window-only store")?;
    let b2 = step.tiers.trim_batch.as_ref().context("window-only trim")?;
    assert_eq!(describe_one(b1), [event("+unset/0", &k13[1..])]);
    assert_eq!(
        describe_one(b2),
        [
            event("+CPU/0", &k13[1..2]),
            event("+CPU/0", &k13[2..]),
            event("-unset/0", &[k13[2], k13[1]])
        ]
    );
    let parents: Vec<_> = cpu_stored(std::slice::from_ref(b2))
        .into_iter()
        .map(|s| s.parent_block_hash)
        .collect();
    assert_eq!(parents, [None, Some(k13[1] as i64)]);
    let gw = gw_from_step(&step)?;
    assert_eq!((gw.parentless_stores, gw.parentless_blocks), (0, 0));
    assert_eq!(
        [k13[0], k13[1], k13[2]].map(|k| gw.blocks.get(&k).copied()),
        [None, Some([0, 1]), Some([0, 1])]
    );

    let mut bed = Bed::start(cfg).await?;
    run(&bed.engine, &p13).await?;
    assert_eq!(
        [k13[0], k13[1], k13[2]].map(|k| held(&bed.engine, k)),
        [(0, 0), (0, 1), (0, 1)]
    );
    bed.check("window-only zero-cap host spill").await?;
    bed.stop().await?;

    // Parent held on both tiers keeps its parent hash on a subsequent child's Host copy.
    let wt_cfg = EngineParams {
        kv_cache_groups: vec![window(8)],
        ..params(64, host(4, true))
    };
    let (mut st, _) = run_one(&wt_cfg, &prompt(501, 1));
    let (p_two, k_two) = (prompt(501, 2), keys(&prompt(501, 2)));
    let (r2, _rx2) = request(&p_two, 1);
    st.enqueue(r2, &wt_cfg);
    let b = st.step(&wt_cfg).batch.context("child wt batch")?;
    assert_eq!(host_parent_of(&b, k_two[1]), Some(Some(k_two[0] as i64)));
    Ok(())
}

#[tokio::test]
async fn mamba_cancel_respects_spans_and_abort_trim_publishes_ordered_batches() -> Result<()> {
    let cancel_free = |first: u32,
                       wt: bool,
                       spans: &[(usize, Vec<u32>)]|
     -> Result<(u64, u64, u64, Vec<KvCacheEvent>)> {
        let p = mamba_cfg(64, host(8, wt));
        let mut st = SchedulerState::new();
        let (req, _rx) = request(&whole(first, 1), 6);
        st.enqueue(req, &p);
        for _ in 0..5 {
            st.step(&p);
        }
        let r = st.running.pop().context("running mamba req")?;
        let (b1, base_id, mut kv, mut ins) = (r.held[1], st.kv_event_id, Vec::new(), Vec::new());
        st.cache_mamba_on_free(&r, &mut kv, &mut ins, &p);
        st.release(&r, &p);
        st.push_removed_with_spans(&mut kv, spans, vec![b1], &p);
        Ok((b1, base_id, st.kv_event_id, kv))
    };

    let (b1, _, _, kv) = cancel_free(1, false, &[(0, (1..=8u32).collect())])?;
    let evs = describe_events(&kv);
    assert!(evs.contains(&event("+unset/1", &[b1])) && evs.contains(&event("-unset/1", &[b1])));

    let (b1, base_id, end_id, kv) = cancel_free(11, true, &[])?;
    assert_eq!(
        kv.iter().map(|e| e.event_id).collect::<Vec<_>>(),
        [base_id + 1, base_id + 2]
    );
    assert_eq!(end_id, base_id + 2);
    assert_eq!(
        describe_events(&kv),
        [event("+CPU/1", &[b1]), event("-unset/0", &[b1])]
    );

    for do_abort in [true, false] {
        let cfg = EngineParams {
            timing: slow_timing(),
            ..mamba_cfg(64, cap_host(8, &[None, Some(0)]))
        };
        let (mut bed, before, b0, b1, rx) = pause_mamba_decode(cfg, 1).await?;
        let cancel_start = last_batch(&bed.engine);
        cancel_running(&bed.engine, do_abort, rx, "1-10".to_string()).await?;
        let cb = batches(&bed.engine, cancel_start).await?;
        assert_eq!(cb.len(), 2);
        assert_eq!(describe(&cb[..1]), [event("+unset/1", &[b1])]);
        assert_eq!(
            describe(&cb[1..]),
            [
                event("+CPU/1", &[b0]),
                event("+CPU/1", &[b1]),
                event("-unset/1", &[b1, b0])
            ]
        );
        let (_, gw) = replay_both(&batches(&bed.engine, before).await?)?;
        assert_eq!((gw.group_copies(1, b0), gw.group_copies(1, b1)), (1, 1));
        assert_eq!(
            [held(&bed.engine, b0), held(&bed.engine, b1)],
            [(0b01, 0b10), (0b01, 0b10)]
        );
        bed.check("mamba abort/reap split trim").await?;
        bed.stop().await?;
    }

    let n = 1024u64;
    let p_bulk = params(n, host(n as usize, false));
    let (mut st, _) = run_one(&p_bulk, &prompt(1, n as u32));
    let (r_b, _rx_b) = request(&prompt(100_000, n as u32), 1);
    st.enqueue(r_b, &p_bulk);
    let step = st.step(&p_bulk);
    let b = step.batch.as_ref().context("bulk eviction batch")?;
    assert_eq!(step.evicted.len(), n as usize);
    assert_eq!(cpu_stored(std::slice::from_ref(b)).len(), n as usize);
    Ok(())
}

#[tokio::test]
async fn abort_and_reap_trim_capped_window_groups_immediately() -> Result<()> {
    for (do_abort, host_blocks) in [(true, 0usize), (false, 0), (true, 8), (false, 8)] {
        run_cancel_zero_cap(do_abort, host_blocks).await?;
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
    let ticks = |p: &[u32]| -> Vec<Option<u64>> {
        let s = global_l3().lock().unwrap_or_else(|p| p.into_inner());
        keys(p).iter().map(|k| s.tick_of.get(k).copied()).collect()
    };
    run(&engine, &a).await?;
    let written = ticks(&a);
    assert!(written.iter().all(Option::is_some), "{written:?}");
    run(&engine, &b).await?;
    assert_eq!(
        keys(&a)
            .into_iter()
            .map(|k| held(&engine, k))
            .collect::<Vec<_>>(),
        [(0b01, 0); 4]
    );
    assert_eq!(ticks(&a), written);
    assert!(ticks(&b).iter().all(|tick| *tick > written[0]));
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
                let p = EngineParams {
                    kv_cache_groups: groups.clone(),
                    max_batched_tokens,
                    prefix_hit_step,
                    ..params(12, tiers)
                };
                let case = format!(
                    "{groups:?}, {:?}, budget {max_batched_tokens}, step {prefix_hit_step:?}",
                    p.tiers
                );
                random_load(p, &case).await?;
            }
        }
    }
    Ok(())
}

async fn random_load(params: EngineParams, case: &str) -> Result<()> {
    let (groups, tiers) = (params.kv_cache_groups.clone(), params.tiers.clone());
    let engine = Engine::spawn(params);
    let mut rng = Rng(tiers.host_cache_blocks as u64 + 1);
    let (mut norm, mut state, mut deferred) =
        (Normalizer::new(), LiveState::new(), LiveState::new());
    let (mut seen, mut events) = (0, 0);
    for round in 0..40 {
        let case = format!("{case}, round {round}");
        let waiting: Vec<_> = (0..=rng.below(3))
            .map(|_| {
                let mut ids = whole(1000 * rng.below(3), 1 + rng.below(4));
                let branch = 10_000 * (1 + rng.below(3));
                ids.extend(branch..branch + rng.below(9));
                (ids, 1 + rng.below(9))
            })
            .collect();
        let reset = rng.below(8) == 0;
        let alone = (waiting.len() == 1 && !reset).then(|| hit(&engine, &waiting[0].0).0);
        let running: Vec<_> = waiting
            .iter()
            .map(|(ids, m)| submit(&engine, ids, *m, None, None))
            .collect();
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
        let is_clear = |e: &KvCacheEvent| matches!(e.data, Some(Data::Cleared(_)));
        let mut published = batches(&engine, seen).await?;
        while reset && !published.iter().flat_map(|b| &b.events).any(is_clear) {
            yield_now().await;
            published = batches(&engine, seen).await?;
        }
        seen = last_batch(&engine);
        for ev in published.iter().flat_map(|b| &b.events) {
            events += 1;
            assert_eq!(ev.event_id, events, "{case}: event ids go up by one");
        }
        let has_main = groups.iter().any(KvCacheGroup::is_main);
        for batch in relayed(&mut norm, &published)? {
            state.apply(&batch);
            apply_deferred(&mut deferred, &batch, has_main);
        }
        assert_state(&state, &engine, &groups, &case);
        assert_state(&deferred, &engine, &groups, &format!("{case} (deferred)"));
        let truth = engine.tier_truth();
        assert!(
            truth.values().filter(|h| h.host != 0).count() <= tiers.host_cache_blocks,
            "{case}"
        );
        for (i, cap) in tiers.group_cache_blocks.iter().enumerate() {
            let n = truth.values().filter(|h| h.device >> i & 1 != 0).count();
            assert!(cap.is_none_or(|c| n <= c), "{case}: {n}");
        }
    }
    ensure!(events > 0, "{case}: the load stored blocks");
    Ok(())
}
