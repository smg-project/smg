//! Adapters, cache salts and media keep a request's blocks apart, in the engine's cache and in the
//! KV events it publishes.

use std::{collections::HashSet, sync::Arc, time::Duration};

use anyhow::{ensure, Context as _};
use engine_servicer::kv_wire::{ExtraKey as WireExtraKey, Normalizer, WireBatch, WireEvent};
use engine_zmq_client::{
    connect_handshake,
    protocol::vllm::{
        lora::LoraRequest,
        multimodal::{MmFeatureSpec, PlaceholderRange},
        output::{EngineCoreFinishReason, EngineCoreOutput},
        request::{EngineCoreRequest, MmFeaturesPayload},
        sampling::EngineCoreSamplingParams,
    },
    EngineCoreClient,
};
use futures::StreamExt;
use mock_worker::{
    config::Config,
    engine::{
        fleet_engines, AdapterNamespace, BlockMedia, Engine, EngineParams, GenEvent, KvCacheGroup,
        NewRequest, OutputSeed, RequestNamespace, TimingModel,
    },
    kv_zmq::{encode_batch, Wire},
    zmq,
};
use rmpv::Value;
use smg_grpc_client::common_proto::{self as proto, kv_block_extra_key::Key, kv_cache_event::Data};
use tokio::{sync::mpsc, time::timeout};

mod common;

const BOUND: Duration = Duration::from_secs(10);
const BLOCK: usize = 4;

fn params() -> EngineParams {
    EngineParams {
        block_size: BLOCK as u32,
        output_seed: OutputSeed::Prompt,
        timing: TimingModel::Linear {
            prefill_tps: 1e9,
            decode_base_ms: 0.0,
            decode_per_req_ms: 0.0,
        },
        ..EngineParams::default()
    }
}

#[derive(Clone, Debug, Default)]
struct Partition {
    salt: Option<String>,
    namespace: Option<Arc<RequestNamespace>>,
}

fn partition(
    salt: Option<&str>,
    lora: Option<(i64, &str)>,
    media: &[(&str, usize, usize)],
) -> Partition {
    let namespace = RequestNamespace {
        lora: lora.map(|(id, name)| AdapterNamespace {
            id: Some(id),
            name: name.to_string(),
        }),
        media: media
            .iter()
            .map(|&(identifier, offset, length)| BlockMedia {
                identifier: identifier.to_string(),
                offset,
                length,
            })
            .collect(),
    };
    Partition {
        salt: salt.map(str::to_string),
        namespace: (namespace != RequestNamespace::default()).then(|| Arc::new(namespace)),
    }
}

fn request(
    id: &str,
    prompt: &[u32],
    max_new: u32,
) -> (NewRequest, mpsc::UnboundedReceiver<GenEvent>) {
    let (events, rx) = mpsc::unbounded_channel();
    let request = NewRequest {
        request_id: id.to_string(),
        prompt_token_ids: prompt.to_vec(),
        max_new,
        choice: 0,
        events,
    };
    (request, rx)
}

/// The output tokens, and the prompt tokens served from the cache.
async fn finish(mut rx: mpsc::UnboundedReceiver<GenEvent>) -> anyhow::Result<(Vec<u32>, u32)> {
    let mut tokens = Vec::new();
    loop {
        let event = timeout(BOUND, rx.recv()).await?;
        match event.context("the engine dropped the request")? {
            GenEvent::Token { token_id, .. } => tokens.push(token_id),
            GenEvent::Done { cached_tokens, .. } => return Ok((tokens, cached_tokens)),
        }
    }
}

async fn run(
    engine: &Engine,
    id: &str,
    prompt: &[u32],
    max_new: u32,
    partition: &Partition,
) -> anyhow::Result<(Vec<u32>, u32)> {
    let (request, rx) = request(id, prompt, max_new);
    engine.submit_partitioned(request, partition.salt.clone(), partition.namespace.clone());
    finish(rx).await
}

fn truth(engine: &Engine, ids: &[u32], partition: &Partition) -> u32 {
    let salt = partition.salt.as_deref();
    engine
        .cached_tokens_in(ids, salt, partition.namespace.as_deref())
        .cached_tokens
}

async fn batches(engine: &Engine) -> anyhow::Result<Vec<proto::KvEventBatch>> {
    let last = u64::try_from(engine.load().num_kv_batches)?;
    let mut stream = engine.subscribe_kv(0);
    let (mut seen, mut out) = (0, Vec::new());
    while seen < last {
        let item = timeout(BOUND, stream.next()).await?;
        let mut batch = item.context("the event stream ended")??;
        // Both differ from one engine to the next.
        (batch.timestamp, batch.publisher_incarnation) = (1.0, 0);
        seen = batch.sequence_number;
        out.push(batch);
    }
    Ok(out)
}

fn stores(batches: &[proto::KvEventBatch]) -> Vec<proto::KvBlocksStored> {
    batches
        .iter()
        .flat_map(|batch| &batch.events)
        .filter_map(|event| match &event.data {
            Some(Data::Stored(stored)) => Some(stored.clone()),
            _ => None,
        })
        .collect()
}

/// The batches as a relay that reads them from `wire` publishes them.
fn relayed(
    batches: &[proto::KvEventBatch],
    wire: Wire,
) -> anyhow::Result<Vec<proto::KvEventBatch>> {
    let (mut normalizer, mut event_id) = (Normalizer::new(), 0);
    batches
        .iter()
        .map(|batch| {
            let payload = encode_batch(batch, Some(0), wire, &[]);
            let decoded: WireBatch = rmp_serde::from_slice(&payload)?;
            Ok(normalizer.normalize_batch(decoded, batch.sequence_number, &mut event_id))
        })
        .collect()
}

fn text(text: &str) -> Key {
    Key::Text(text.to_string())
}

fn media(identifier: &str, offset: i64) -> Key {
    let identifier = identifier.to_string();
    Key::Multimodal(proto::KvMultimodalKey { identifier, offset })
}

fn keyed(keys: Vec<Key>) -> Vec<proto::KvBlockExtraKey> {
    keys.into_iter()
        .map(|key| proto::KvBlockExtraKey { key: Some(key) })
        .collect()
}

/// FNV-1a over the salt, the adapter's name, then each block's media (`per_block`) and tokens.
fn reference_keys(
    ids: &[u32],
    salt: Option<&str>,
    lora: Option<&str>,
    per_block: &[&[(&str, i64)]],
) -> Vec<u64> {
    let tagged = |domain: &str, text: &str| {
        let len = (text.len() as u64).to_le_bytes();
        [domain.as_bytes(), b"\0", &len, text.as_bytes()].concat()
    };
    let mut bytes = Vec::new();
    bytes.extend(salt.map_or(Vec::new(), |s| tagged("mock_worker.cache_salt.v1", s)));
    bytes.extend(lora.map_or(Vec::new(), |s| tagged("mock_worker.lora.v1", s)));
    let mut keys = Vec::new();
    for (index, block) in ids.as_chunks::<BLOCK>().0.iter().enumerate() {
        for (identifier, offset) in per_block.get(index).copied().unwrap_or_default() {
            bytes.extend(tagged("mock_worker.media.v1", identifier));
            bytes.extend(offset.to_le_bytes());
        }
        bytes.extend(block.iter().flat_map(|id| id.to_le_bytes()));
        keys.push(bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h: u64, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        }));
    }
    keys
}

fn block_hashes(stores: &[proto::KvBlocksStored]) -> Vec<u64> {
    let blocks = stores.iter().flat_map(|stored| &stored.blocks);
    blocks.map(|block| block.block_hash as u64).collect()
}

#[tokio::test]
async fn without_a_namespace_keys_and_wire_bytes_are_the_plain_ones() -> anyhow::Result<()> {
    let prompt: Vec<u32> = (1..=10).collect();
    let engine = Engine::spawn(params());
    let (request, rx) = request("plain", &prompt, 1);
    engine.submit(request);
    finish(rx).await?;
    let plain = batches(&engine).await?;
    let want = reference_keys(&prompt, None, None, &[]);
    assert_eq!(Engine::block_keys(&prompt, BLOCK), want);
    assert_eq!(block_hashes(&stores(&plain)), want);
    let salted = Engine::spawn(params());
    run(
        &salted,
        "salted",
        &prompt,
        1,
        &partition(Some("s"), None, &[]),
    )
    .await?;
    assert_eq!(
        block_hashes(&stores(&batches(&salted).await?)),
        reference_keys(&prompt, Some("s"), None, &[])
    );

    let empty = Partition {
        salt: None,
        namespace: Some(Arc::default()),
    };
    let unnamed = partition(None, Some((9, "")), &[]);
    for (case, partition) in [
        ("none", Partition::default()),
        ("empty", empty),
        ("an adapter with an empty name", unnamed),
    ] {
        let engine = Engine::spawn(params());
        run(&engine, "partitioned", &prompt, 1, &partition).await?;
        assert_eq!(batches(&engine).await?, plain, "{case}");
        assert_eq!(engine.cached_tokens_for(&prompt).cached_tokens, 8, "{case}");
        assert_eq!(truth(&engine, &prompt, &partition), 8, "{case}");
    }

    let field = |name: &str, value: Value| (Value::from(name), value);
    let event = |hashes: Vec<Value>, tail: Vec<(Value, Value)>| {
        let mut fields = vec![
            field("type", Value::from("BlockStored")),
            field("block_hashes", Value::Array(hashes)),
            field("parent_block_hash", Value::Nil),
            field(
                "token_ids",
                Value::Array((1..=8u32).map(Value::from).collect()),
            ),
            field("block_size", Value::from(BLOCK)),
            field("lora_id", Value::Nil),
        ];
        fields.extend(tail);
        Value::Array(vec![
            Value::F64(1.0),
            Value::Array(vec![Value::Map(fields)]),
            Value::from(0),
        ])
    };
    let vllm = event(
        want.iter().map(|&key| Value::from(key)).collect(),
        vec![
            field("medium", Value::from("GPU")),
            field("lora_name", Value::Nil),
            field("group_idx", Value::from(0)),
            field("kv_cache_spec_kind", Value::from("full_attention")),
        ],
    );
    let sglang = event(
        want.iter().map(|&key| Value::from(key as i64)).collect(),
        Vec::new(),
    );
    ensure!(plain.len() == 1, "one pass stores the prompt: {plain:?}");
    for (wire, want) in [(Wire::Vllm, vllm), (Wire::Sglang, sglang)] {
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &want)?;
        assert_eq!(encode_batch(&plain[0], Some(0), wire, &[]), bytes);
    }
    Ok(())
}

#[tokio::test]
async fn the_same_tokens_in_other_namespaces_share_no_key_and_no_hit() -> anyhow::Result<()> {
    let prompt: Vec<u32> = (1..=14).collect();
    let cases = [
        partition(None, None, &[]),
        partition(None, Some((1, "one")), &[]),
        partition(None, Some((2, "two")), &[]),
        partition(Some("one"), None, &[]),
        partition(Some("two"), None, &[]),
        partition(Some("one"), Some((1, "one")), &[]),
        partition(None, None, &[("one", 1, 6)]),
        partition(None, None, &[("two", 1, 6)]),
        partition(None, None, &[("one", 2, 6)]),
        partition(None, Some((1, "one")), &[("one", 1, 6)]),
    ];
    let engine = Engine::spawn(params());
    let mut outputs = HashSet::new();
    for (index, case) in cases.iter().enumerate() {
        for (other, warm) in cases.iter().enumerate() {
            let want = if other < index { 12 } else { 0 };
            assert_eq!(truth(&engine, &prompt, warm), want, "{warm:?} at {case:?}");
        }
        let (tokens, cached) = run(&engine, &format!("cold-{index}"), &prompt, 2, case).await?;
        assert_eq!(cached, 0, "{case:?} hits no other namespace");
        outputs.insert(tokens);
        let keys: HashSet<u64> = engine.cache_keys().into_iter().collect();
        assert_eq!(keys.len(), 3 * (index + 1), "{case:?} adds keys of its own");
    }
    for (index, case) in cases.iter().enumerate() {
        let (_, cached) = run(&engine, &format!("warm-{index}"), &prompt, 2, case).await?;
        assert_eq!(cached, 12, "{case:?} hits its own blocks");
    }
    assert_eq!(outputs.len(), 1, "a namespace leaves the output as it is");

    let late = partition(None, None, &[("one", 5, 2)]);
    assert_eq!(
        truth(&engine, &prompt, &late),
        4,
        "blocks before the first item are the plain ones"
    );
    Ok(())
}

#[tokio::test]
async fn each_block_carries_its_keys_in_order_through_the_vllm_wire() -> anyhow::Result<()> {
    type PerBlock = &'static [&'static [(&'static str, i64)]];
    let spread: PerBlock = &[
        &[("head", 1)],
        &[("next", 0), ("mid", 2)],
        &[("mid", -2)],
        &[("tail", 0)],
    ];
    let past_the_prompt: PerBlock = &[&[], &[("long", 2)], &[("long", -2)]];
    let items = [
        ("head", 1, 3),
        ("next", 4, 1),
        ("mid", 6, 4),
        ("tail", 12, 1),
    ];
    for (prompt_len, partition, per_block) in [
        (14, partition(Some("s"), Some((7, "a")), &items), spread),
        (14, partition(None, None, &items), spread),
        (
            8,
            partition(Some("s"), Some((7, "a")), &[("long", 6, 6)]),
            past_the_prompt,
        ),
    ] {
        let prompt: Vec<u32> = (1..=prompt_len).collect();
        let engine = Engine::spawn(params());
        let (output, _) = run(&engine, "keys", &prompt, 22 - prompt_len, &partition).await?;
        let ids = [prompt, output].concat();
        assert_eq!(truth(&engine, &ids, &partition), 20, "{partition:?}");

        let salt = partition.salt.as_deref();
        let lora = salt.map(|_| "a");
        let want_keys = reference_keys(&ids, salt, lora, per_block);
        let events = batches(&engine).await?;
        for stores in [stores(&events), stores(&relayed(&events, Wire::Vllm)?)] {
            assert_eq!(block_hashes(&stores), want_keys, "{partition:?}");
            for stored in &stores {
                assert_eq!(stored.lora_name.as_deref(), lora);
                assert_eq!(stored.cache_salt.as_deref(), salt);
            }
            for (index, block) in stores.iter().flat_map(|s| &s.blocks).enumerate() {
                let items = per_block.get(index).copied().unwrap_or_default();
                let mut want: Vec<Key> = lora.map(text).into_iter().collect();
                want.extend(items.iter().map(|&(id, offset)| media(id, offset)));
                want.extend(salt.filter(|_| index == 0).map(text));
                assert_eq!(block.extra_keys, keyed(want), "block {index}");
                assert_eq!(block.lora_id, lora.map(|_| 7), "block {index}");
            }
        }
    }
    Ok(())
}

#[test]
fn every_kind_of_extra_key_survives_the_vllm_wire() -> anyhow::Result<()> {
    let first = vec![
        text("adapter"),
        Key::Number(-7),
        Key::Number(1 << 40),
        Key::Blob(vec![0, 0xc1, 0xff]),
        Key::Blob(vec![1; 300]),
        Key::Blob(vec![2; 70_000]),
        media("image", -3),
        text("salt"),
    ];
    let block = |index: u32, keys: Vec<Key>| proto::KvBlock {
        block_hash: i64::from(index) + 1,
        token_ids: vec![index, index],
        block_size: 2,
        lora_id: Some(-300),
        cache_level: None,
        extra_keys: keyed(keys),
    };
    let blocks = vec![
        block(0, first),
        block(1, Vec::new()),
        block(2, vec![Key::Blob(Vec::new())]),
    ];
    let stored = proto::KvBlocksStored {
        blocks: blocks.clone(),
        group_idx: Some(0),
        lora_name: Some("adapter".to_string()),
        cache_salt: Some("salt".to_string()),
        ..Default::default()
    };
    let batch = proto::KvEventBatch {
        sequence_number: 1,
        timestamp: 1.0,
        events: vec![proto::KvCacheEvent {
            event_id: 1,
            data: Some(Data::Stored(stored)),
        }],
        ..Default::default()
    };
    let relayed = stores(&relayed(&[batch], Wire::Vllm)?);
    ensure!(relayed.len() == 1, "one store: {relayed:?}");
    assert_eq!(relayed[0].blocks, blocks);
    assert_eq!(relayed[0].lora_name.as_deref(), Some("adapter"));
    assert_eq!(relayed[0].cache_salt.as_deref(), Some("salt"));
    Ok(())
}

/// Observed today, not a guarantee: SGLang's event has no `lora_name` field, so a relayed store
/// names its adapter by `lora_id` alone.
#[tokio::test]
async fn an_sglang_store_relays_the_adapter_id_without_a_name() -> anyhow::Result<()> {
    let prompt: Vec<u32> = (1..=10).collect();
    let adapter = partition(Some("s"), Some((7, "a")), &[("image", 1, 2)]);
    let engine = Engine::spawn(params());
    run(&engine, "plain", &prompt, 1, &Partition::default()).await?;
    run(&engine, "adapter", &prompt, 1, &adapter).await?;
    let events = batches(&engine).await?;
    let relayed = stores(&relayed(&events, Wire::Sglang)?);
    let seen: Vec<_> = relayed
        .iter()
        .map(|stored| {
            let ids: Vec<_> = stored.blocks.iter().map(|block| block.lora_id).collect();
            let keys = stored.blocks.iter().map(|block| block.extra_keys.len());
            let names = (stored.lora_name.as_deref(), stored.cache_salt.as_deref());
            (ids, names, keys.sum::<usize>())
        })
        .collect();
    assert_eq!(
        seen,
        [
            (vec![None; 2], (None, None), 0),
            (vec![Some(7); 2], (None, Some("s")), 0),
        ]
    );
    assert_eq!(block_hashes(&relayed), block_hashes(&stores(&events)));
    Ok(())
}

#[tokio::test]
async fn a_mamba_on_free_decode_store_carries_its_namespace() -> anyhow::Result<()> {
    let mamba = || {
        Engine::spawn(EngineParams {
            kv_cache_groups: vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "mamba".to_string(),
                    sliding_window: 0,
                },
            ],
            ..params()
        })
    };

    let wire_mamba = |events: &[proto::KvEventBatch]| -> anyhow::Result<Vec<_>> {
        let mut out = Vec::new();
        for batch in events {
            let payload = encode_batch(batch, Some(0), Wire::Vllm, &[]);
            let decoded: WireBatch = rmp_serde::from_slice(&payload)?;
            for event in decoded.events {
                if let WireEvent::BlockStored(stored) = event {
                    if stored.tail.group_idx == Some(1) {
                        out.push(stored);
                    }
                }
            }
        }
        Ok(out)
    };

    let short = mamba();
    let short_part = partition(Some("s"), Some((7, "a")), &[("head", 1, 2)]);
    let (short_out, _) = run(&short, "short", &[1, 2], 3, &short_part).await?;
    let short_ids = [[1, 2].as_slice(), &short_out].concat();
    let short_key = reference_keys(&short_ids, Some("s"), Some("a"), &[&[("head", 1)]])[0];
    let short_events = batches(&short).await?;
    let short_raw = stores(&short_events)
        .into_iter()
        .find(|s| s.group_idx == Some(1))
        .context("short mamba store")?;
    assert_eq!(short_raw.parent_block_hash, None);
    assert_eq!(short_raw.lora_name.as_deref(), Some("a"));
    assert_eq!(short_raw.cache_salt.as_deref(), Some("s"));
    assert_eq!(short_raw.blocks.len(), 1);
    assert_eq!(short_raw.blocks[0].block_hash, short_key as i64);
    assert_eq!(short_raw.blocks[0].lora_id, Some(7));
    assert_eq!(
        short_raw.blocks[0].extra_keys,
        keyed(vec![text("a"), media("head", 1), text("s")])
    );
    let short_wire = wire_mamba(&short_events)?;
    ensure!(short_wire.len() == 1, "one short mamba wire store");
    assert_eq!(short_wire[0].parent_block_hash, None);
    assert_eq!(short_wire[0].lora_id, Some(7));
    assert_eq!(short_wire[0].lora_name.as_deref(), Some("a"));
    assert_eq!(
        short_wire[0].extra_keys,
        Some(vec![Some(vec![
            WireExtraKey::Text("a".to_string()),
            WireExtraKey::Multimodal {
                identifier: "head".to_string(),
                offset: 1,
            },
            WireExtraKey::Text("s".to_string()),
        ])])
    );
    let short_relayed = stores(&relayed(&short_events, Wire::Vllm)?)
        .into_iter()
        .find(|s| s.group_idx == Some(1))
        .context("relayed short mamba store")?;
    assert_eq!(short_relayed.lora_name.as_deref(), Some("a"));
    assert_eq!(short_relayed.blocks[0].lora_id, Some(7));
    let sglang_short = stores(&relayed(&short_events, Wire::Sglang)?);
    let sglang_mamba = sglang_short.last().context("sglang mamba store")?;
    assert_eq!(sglang_mamba.blocks[0].lora_id, Some(7));
    assert_eq!(sglang_mamba.cache_salt.as_deref(), Some("s"));

    let deep = mamba();
    let deep_part = partition(Some("s"), Some((7, "a")), &[("long", 6, 6)]);
    let prompt: Vec<u32> = (1..=8).collect();
    let (deep_out, _) = run(&deep, "deep", &prompt, 5, &deep_part).await?;
    let deep_ids = [prompt, deep_out].concat();
    let deep_keys = reference_keys(
        &deep_ids,
        Some("s"),
        Some("a"),
        &[&[], &[("long", 2)], &[("long", -2)]],
    );
    let deep_events = batches(&deep).await?;
    let deep_raw = stores(&deep_events)
        .into_iter()
        .rfind(|s| s.group_idx == Some(1))
        .context("deep decode mamba store")?;
    assert_eq!(deep_raw.parent_block_hash, Some(deep_keys[1] as i64));
    assert_eq!(deep_raw.lora_name.as_deref(), Some("a"));
    assert_eq!(deep_raw.cache_salt.as_deref(), Some("s"));
    assert_eq!(deep_raw.blocks.len(), 1);
    assert_eq!(deep_raw.blocks[0].block_hash, deep_keys[2] as i64);
    assert_eq!(deep_raw.blocks[0].lora_id, Some(7));
    assert_eq!(
        deep_raw.blocks[0].extra_keys,
        keyed(vec![text("a"), media("long", -2)])
    );
    let deep_wire = wire_mamba(&deep_events)?;
    let deep_wire_last = deep_wire.last().context("deep decode mamba wire store")?;
    assert_eq!(
        deep_wire_last.parent_block_hash.map(|h| h.0),
        Some(deep_keys[1] as i64)
    );
    assert_eq!(deep_wire_last.lora_id, Some(7));
    assert_eq!(deep_wire_last.lora_name.as_deref(), Some("a"));
    assert_eq!(
        deep_wire_last.extra_keys,
        Some(vec![Some(vec![
            WireExtraKey::Text("a".to_string()),
            WireExtraKey::Multimodal {
                identifier: "long".to_string(),
                offset: -2,
            },
        ])])
    );
    let deep_relayed = stores(&relayed(&deep_events, Wire::Vllm)?)
        .into_iter()
        .rfind(|s| s.group_idx == Some(1))
        .context("relayed deep mamba store")?;
    assert_eq!(deep_relayed.lora_name.as_deref(), Some("a"));
    assert_eq!(deep_relayed.blocks[0].lora_id, Some(7));
    assert_eq!(truth(&deep, &deep_ids, &deep_part), 12);
    assert_eq!(truth(&deep, &deep_ids, &Partition::default()), 0);
    Ok(())
}

#[tokio::test]
async fn a_preempted_request_resumes_in_its_namespace() -> anyhow::Result<()> {
    let engine = Engine::spawn(EngineParams {
        kv_capacity_tokens: 32,
        ..params()
    });
    let prompt: Vec<u32> = (1..=10).collect();
    let cases = [("one", 1), ("two", 2)].map(|(name, id)| {
        let items = [(name, 2, 3), ("tail", 9, 1)];
        (name, partition(Some(name), Some((id, name)), &items))
    });
    let mut open = Vec::new();
    for (name, partition) in &cases {
        let (request, rx) = request(name, &prompt, 14);
        engine.submit_partitioned(request, partition.salt.clone(), partition.namespace.clone());
        open.push(rx);
    }
    let mut want = Vec::new();
    for ((name, _), rx) in cases.iter().zip(open) {
        let ids = [prompt.clone(), finish(rx).await?.0].concat();
        assert_eq!(ids.len(), 24);
        let per_block: [&[(&str, i64)]; 3] = [&[(*name, 2)], &[(*name, -2)], &[("tail", 1)]];
        want.push(reference_keys(&ids, Some(name), Some(name), &per_block));
    }
    let preemptions = engine.load().num_preemptions;
    ensure!(preemptions > 0, "the cache holds both requests at once");

    let events = batches(&engine).await?;
    let mut stored_again = false;
    let mut seen = HashSet::new();
    for stored in stores(&events) {
        let at = cases
            .iter()
            .position(|(name, _)| stored.lora_name.as_deref() == Some(*name))
            .context("a store without its adapter")?;
        assert_eq!(stored.cache_salt.as_deref(), Some(cases[at].0));
        for block in &stored.blocks {
            let hash = block.block_hash as u64;
            let index = want[at].iter().position(|&key| key == hash);
            let index = index.with_context(|| format!("{block:?} is no block of its request"))?;
            assert_eq!(block.extra_keys.len(), [3, 2, 2, 1, 1, 1][index]);
            stored_again |= !seen.insert(hash);
        }
    }
    ensure!(stored_again, "the resumed request computes blocks again");
    Ok(())
}

#[tokio::test]
async fn the_arrival_oracle_reads_other_block_sizes_in_the_namespace() -> anyhow::Result<()> {
    let coarse = EngineParams {
        block_size: 2 * BLOCK as u32,
        ..params()
    };
    let warm = Engine::spawn_named(coarse, "namespaces-coarse".to_string(), true);
    let cold = Engine::spawn_named(params(), "namespaces-fine".to_string(), true);
    let prompt: Vec<u32> = (77_001..=77_018).collect();
    let adapter = partition(None, Some((1, "one")), &[("image", 3, 9)]);
    run(&warm, "oracle-warm", &prompt, 1, &adapter).await?;
    run(&cold, "oracle-same", &prompt, 1, &adapter).await?;
    run(&cold, "oracle-other", &prompt, 1, &Partition::default()).await?;

    let admin = common::start_admin(Config::default()).await?;
    let url = format!("http://127.0.0.1:{admin}/admin/requests");
    let page = common::get_json(&common::http_client(), &url).await?;
    let oracle = |id: &str| {
        let records = page["records"].as_array()?;
        let record = records.iter().find(|record| record["request_id"] == id)?;
        record["oracle_tokens"].as_u64()
    };
    assert_eq!(oracle("oracle-same"), Some(16), "{page}");
    assert_eq!(oracle("oracle-other"), Some(0), "{page}");
    Ok(())
}

async fn to_its_end(client: &EngineCoreClient, request: EngineCoreRequest) -> anyhow::Result<()> {
    let mut stream = client.submit(request).await?;
    loop {
        let output = timeout(BOUND, stream.next()).await?;
        if output
            .context("the rank sent no terminal output")??
            .finished()
        {
            return Ok(());
        }
    }
}

#[tokio::test]
async fn a_zmq_add_brings_its_adapter_and_media_to_events_and_truth() -> anyhow::Result<()> {
    let rank = 4_390;
    let (_dir, handshake, input, output) = common::ipc_endpoints()?;
    let cfg = Config {
        realistic: true,
        engine: params(),
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the rank serves until the test drops its handles"
    )]
    let _rank = tokio::spawn(zmq::serve(Arc::new(cfg), handshake.clone(), rank));
    let client =
        EngineCoreClient::new(connect_handshake(&handshake, 1, &input, &output, BOUND).await?);
    let add = |id: String, prompt: &[u32]| EngineCoreRequest {
        request_id: id,
        data_parallel_rank: Some(rank),
        prompt_token_ids: Some(prompt.to_vec()),
        sampling_params: Some(EngineCoreSamplingParams {
            max_tokens: 1,
            ..Default::default()
        }),
        ..Default::default()
    };
    // The rank answers once its engine is in the fleet; one token fills no block.
    to_its_end(&client, add("first".to_string(), &[90])).await?;
    let engine = fleet_engines()
        .into_iter()
        .find(|engine| engine.name() == format!("zmq:{rank}"))
        .context("the rank's engine")?;

    let prompt: Vec<u32> = (1..=10).collect();
    let feature = |identifier: &str, offset: usize, length: usize| MmFeatureSpec {
        data: None,
        modality: "image".to_string(),
        identifier: identifier.to_string(),
        mm_position: PlaceholderRange {
            offset,
            length,
            is_embed: None,
        },
        mm_hash: None,
    };
    let lora = || LoraRequest::new("a".to_string(), 7, "/adapters/a".to_string(), false, false);
    let raw_feature = Value::Array(vec![Value::Map(vec![
        (
            Value::from("data"),
            Value::Map(vec![(Value::from("extra"), Value::Boolean(true))]),
        ),
        (Value::from("modality"), Value::from("image")),
        (Value::from("identifier"), Value::from("raw")),
        (
            Value::from("mm_position"),
            Value::Map(vec![
                (Value::from("offset"), Value::from(2u64)),
                (Value::from("length"), Value::from(4u64)),
            ]),
        ),
    ])]);
    let cases: [(_, _, Option<MmFeaturesPayload>); 5] = [
        (None, None, None),
        (None, Some(lora()), None),
        (None, None, Some(vec![feature("image", 2, 4)].into())),
        (
            Some("s"),
            Some(lora()),
            Some(vec![feature("image", 6, 3)].into()),
        ),
        (None, None, Some(MmFeaturesPayload::Raw(raw_feature))),
    ];
    let mirrored = [
        partition(None, None, &[]),
        partition(None, Some((7, "a")), &[]),
        partition(None, None, &[("image", 2, 4)]),
        partition(Some("s"), Some((7, "a")), &[("image", 6, 3)]),
        partition(None, None, &[("raw", 2, 4)]),
    ];
    for (index, (salt, lora_request, mm_features)) in cases.into_iter().enumerate() {
        assert_eq!(truth(&engine, &prompt, &mirrored[index]), 0, "case {index}");
        let request = EngineCoreRequest {
            cache_salt: salt.map(str::to_string),
            lora_request,
            mm_features,
            ..add(format!("add-{index}"), &prompt)
        };
        to_its_end(&client, request).await?;
        assert_eq!(truth(&engine, &prompt, &mirrored[index]), 8, "case {index}");
    }

    let relayed = stores(&relayed(&batches(&engine).await?, Wire::Vllm)?);
    let seen: Vec<_> = relayed
        .into_iter()
        .map(|stored| {
            let ids: Vec<_> = stored.blocks.iter().map(|b| b.lora_id).collect();
            let keys: Vec<_> = stored.blocks.into_iter().map(|b| b.extra_keys).collect();
            (stored.lora_name, stored.cache_salt, ids, keys)
        })
        .collect();
    let (name, salt) = (Some("a".to_string()), Some("s".to_string()));
    assert_eq!(
        seen,
        [
            (
                None,
                None,
                vec![None; 2],
                vec![keyed(vec![]), keyed(vec![])]
            ),
            (
                name.clone(),
                None,
                vec![Some(7); 2],
                vec![keyed(vec![text("a")]), keyed(vec![text("a")])]
            ),
            (
                None,
                None,
                vec![None; 2],
                vec![
                    keyed(vec![media("image", 2)]),
                    keyed(vec![media("image", -2)])
                ]
            ),
            (
                name,
                salt,
                vec![Some(7); 2],
                vec![
                    keyed(vec![text("a"), text("s")]),
                    keyed(vec![text("a"), media("image", 2)])
                ]
            ),
            (
                None,
                None,
                vec![None; 2],
                vec![keyed(vec![media("raw", 2)]), keyed(vec![media("raw", -2)])]
            ),
        ]
    );
    Ok(())
}

#[tokio::test]
async fn zero_length_media_spans_match_plain_cache_and_events() -> anyhow::Result<()> {
    let prompt: Vec<u32> = (1..=10).collect();
    let plain_engine = Engine::spawn(params());
    let (plain_out, plain_cached) =
        run(&plain_engine, "plain", &prompt, 1, &Partition::default()).await?;
    assert_eq!(plain_cached, 0);
    let plain_batches = batches(&plain_engine).await?;
    let plain_keys = reference_keys(&prompt, None, None, &[]);
    assert_eq!(block_hashes(&stores(&plain_batches)), plain_keys);

    let zero_cases = [
        ("inside block 0", partition(None, None, &[("ghost", 2, 0)])),
        (
            "across blocks",
            partition(None, None, &[("a", 0, 0), ("b", 2, 0), ("c", 6, 0)]),
        ),
    ];
    for (label, case) in &zero_cases {
        let engine = Engine::spawn(params());
        let (out, cached) = run(&engine, "cold", &prompt, 1, case).await?;
        assert_eq!(cached, 0, "{label}");
        assert_eq!(out, plain_out, "{label}");
        let events = batches(&engine).await?;
        assert_eq!(events, plain_batches, "{label}");
        for stored in stores(&relayed(&events, Wire::Vllm)?) {
            for block in &stored.blocks {
                assert!(block.extra_keys.is_empty(), "{label}: {block:?}");
            }
        }
        assert_eq!(
            engine.cached_tokens_for(&prompt).cached_tokens,
            8,
            "{label}"
        );
        assert_eq!(truth(&engine, &prompt, case), 8, "{label}");

        let (_, hit_plain) = run(&engine, "hit-plain", &prompt, 1, &Partition::default()).await?;
        assert_eq!(hit_plain, 8, "{label}: plain hits zero-length cache");
        let (_, hit_zero) = run(&plain_engine, &format!("hit-{label}"), &prompt, 1, case).await?;
        assert_eq!(hit_zero, 8, "{label}: zero-length hits plain cache");
    }

    let decode_prompt: Vec<u32> = (1..=8).collect();
    let decode_plain = Engine::spawn(params());
    let (decode_plain_out, decode_plain_cached) = run(
        &decode_plain,
        "decode-plain",
        &decode_prompt,
        5,
        &Partition::default(),
    )
    .await?;
    assert_eq!(decode_plain_cached, 0);
    assert_eq!(decode_plain_out.len(), 5);
    let decode_plain_batches = batches(&decode_plain).await?;
    let mut full_decode = decode_prompt.clone();
    full_decode.extend_from_slice(&decode_plain_out);
    let decode_plain_keys = reference_keys(&full_decode, None, None, &[]);
    assert_eq!(decode_plain_keys.len(), 3);
    assert_eq!(
        block_hashes(&stores(&decode_plain_batches)),
        decode_plain_keys
    );

    let decode_zero = partition(None, None, &[("ghost", 10, 0)]);
    let decode_engine = Engine::spawn(params());
    let (decode_out, decode_cached) = run(
        &decode_engine,
        "decode-zero",
        &decode_prompt,
        5,
        &decode_zero,
    )
    .await?;
    assert_eq!(decode_cached, 0);
    assert_eq!(decode_out, decode_plain_out);
    let decode_events = batches(&decode_engine).await?;
    assert_eq!(decode_events, decode_plain_batches);
    for stored in stores(&relayed(&decode_events, Wire::Vllm)?) {
        for block in &stored.blocks {
            assert!(
                block.extra_keys.is_empty(),
                "decode block [8, 12): {block:?}"
            );
        }
    }
    assert_eq!(
        decode_engine.cached_tokens_for(&full_decode).cached_tokens,
        12
    );
    assert_eq!(truth(&decode_engine, &full_decode, &decode_zero), 12);
    let (_, decode_hit_plain) = run(
        &decode_engine,
        "decode-hit-plain",
        &full_decode,
        1,
        &Partition::default(),
    )
    .await?;
    assert_eq!(decode_hit_plain, 12);
    let (_, decode_hit_zero) = run(
        &decode_plain,
        "decode-hit-zero",
        &full_decode,
        1,
        &decode_zero,
    )
    .await?;
    assert_eq!(decode_hit_zero, 12);

    let real_only = partition(None, None, &[("real", 1, 2)]);
    let mixed = partition(None, None, &[("ghost", 2, 0), ("real", 1, 2)]);
    let real_engine = Engine::spawn(params());
    run(&real_engine, "real", &prompt, 1, &real_only).await?;
    let mixed_engine = Engine::spawn(params());
    run(&mixed_engine, "mixed", &prompt, 1, &mixed).await?;
    assert_eq!(batches(&mixed_engine).await?, batches(&real_engine).await?);
    let (_, hit_mixed) = run(&real_engine, "mixed-hit", &prompt, 1, &mixed).await?;
    assert_eq!(hit_mixed, 8);
    Ok(())
}

#[tokio::test]
async fn overflowing_lora_id_omits_id_while_preserving_adapter_name() -> anyhow::Result<()> {
    let rank = 4_391;
    let (_dir, handshake, input, output) = common::ipc_endpoints()?;
    let cfg = Config {
        realistic: true,
        engine: params(),
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the rank serves until the test drops its handles"
    )]
    let _rank = tokio::spawn(zmq::serve(Arc::new(cfg), handshake.clone(), rank));
    let client =
        EngineCoreClient::new(connect_handshake(&handshake, 1, &input, &output, BOUND).await?);
    let add = |id: String, prompt: &[u32], lora: Option<LoraRequest>| EngineCoreRequest {
        request_id: id,
        data_parallel_rank: Some(rank),
        prompt_token_ids: Some(prompt.to_vec()),
        lora_request: lora,
        sampling_params: Some(EngineCoreSamplingParams {
            max_tokens: 1,
            ..Default::default()
        }),
        ..Default::default()
    };
    to_its_end(&client, add("first".to_string(), &[91], None)).await?;
    let engine = fleet_engines()
        .into_iter()
        .find(|engine| engine.name() == format!("zmq:{rank}"))
        .context("the rank's engine")?;

    let prompt: Vec<u32> = (1..=10).collect();
    let cases = [
        ("a", u64::MAX, None),
        ("b", i64::MAX as u64, Some(i64::MAX)),
        ("c", (i64::MAX as u64) + 1, None),
    ];
    for (index, &(name, wire_id, want_id)) in cases.iter().enumerate() {
        let lora = LoraRequest::new(
            name.to_string(),
            wire_id,
            format!("/adapters/{name}"),
            false,
            false,
        );
        to_its_end(&client, add(format!("lora-{index}"), &prompt, Some(lora))).await?;
        let named_no_id = Partition {
            salt: None,
            namespace: Some(Arc::new(RequestNamespace {
                lora: Some(AdapterNamespace {
                    id: want_id,
                    name: name.to_string(),
                }),
                media: Vec::new(),
            })),
        };
        assert_eq!(truth(&engine, &prompt, &named_no_id), 8, "{name}");
        assert_eq!(
            truth(&engine, &prompt, &partition(None, Some((7, name)), &[])),
            8,
            "{name} shares keys with same adapter name"
        );
    }
    assert_eq!(truth(&engine, &prompt, &Partition::default()), 0);

    let events = batches(&engine).await?;
    for (wire_name, list) in [
        ("raw", stores(&events)),
        ("vllm", stores(&relayed(&events, Wire::Vllm)?)),
    ] {
        ensure!(list.len() == cases.len(), "{wire_name}: {list:?}");
        for (stored, &(name, _, want_id)) in list.iter().zip(&cases) {
            assert_eq!(stored.lora_name.as_deref(), Some(name), "{wire_name}");
            assert_eq!(
                block_hashes(std::slice::from_ref(stored)),
                reference_keys(&prompt, None, Some(name), &[]),
                "{wire_name}: {name}"
            );
            for block in &stored.blocks {
                assert_eq!(block.lora_id, want_id, "{wire_name}: {name}");
                assert_eq!(
                    block.extra_keys,
                    keyed(vec![text(name)]),
                    "{wire_name}: {name}"
                );
            }
        }
    }
    let sglang = stores(&relayed(&events, Wire::Sglang)?);
    ensure!(sglang.len() == cases.len(), "sglang: {sglang:?}");
    for (stored, &(name, _, want_id)) in sglang.iter().zip(&cases) {
        for block in &stored.blocks {
            assert_eq!(block.lora_id, want_id, "sglang: {name}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn malformed_raw_media_rejects_zmq_add_without_touching_cache_or_events() -> anyhow::Result<()>
{
    let rank = 4_392;
    let (_dir, handshake, input, output) = common::ipc_endpoints()?;
    let cfg = Config {
        realistic: true,
        engine: params(),
        ..Config::default()
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "the rank serves until the test drops its handles"
    )]
    let _rank = tokio::spawn(zmq::serve(Arc::new(cfg), handshake.clone(), rank));
    let client =
        EngineCoreClient::new(connect_handshake(&handshake, 1, &input, &output, BOUND).await?);
    let add =
        |id: &str, prompt: &[u32], mm_features: Option<MmFeaturesPayload>| EngineCoreRequest {
            request_id: id.to_string(),
            data_parallel_rank: Some(rank),
            prompt_token_ids: Some(prompt.to_vec()),
            mm_features,
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
    let collect = |request: EngineCoreRequest| {
        let client = &client;
        async move {
            let mut stream = client.submit(request).await?;
            let mut outputs: Vec<EngineCoreOutput> = Vec::new();
            loop {
                let output = timeout(BOUND, stream.next())
                    .await?
                    .context("the rank sent no terminal output")??;
                let done = output.finished();
                outputs.push(output);
                if done {
                    return anyhow::Ok(outputs);
                }
            }
        }
    };
    to_its_end(&client, add("first", &[92], None)).await?;
    let engine = fleet_engines()
        .into_iter()
        .find(|engine| engine.name() == format!("zmq:{rank}"))
        .context("the rank's engine")?;

    let raw_item = |id: &str, offset: u64, length: Option<u64>| {
        let mut position = vec![(Value::from("offset"), Value::from(offset))];
        if let Some(length) = length {
            position.push((Value::from("length"), Value::from(length)));
        }
        Value::Map(vec![
            (
                Value::from("data"),
                Value::Map(vec![(Value::from("extra"), Value::Boolean(true))]),
            ),
            (Value::from("modality"), Value::from("image")),
            (Value::from("identifier"), Value::from(id)),
            (Value::from("mm_position"), Value::Map(position)),
        ])
    };
    let prompt: Vec<u32> = (1..=10).collect();
    let part_a = partition(None, None, &[("img-a", 2, 4)]);
    let valid_a = MmFeaturesPayload::Raw(Value::Array(vec![raw_item("img-a", 2, Some(4))]));

    let warm = collect(add("warm-a", &prompt, Some(valid_a.clone()))).await?;
    assert!(warm.iter().all(|o| o.error.is_none()), "{warm:?}");
    assert_eq!(truth(&engine, &prompt, &part_a), 8);
    assert_eq!(truth(&engine, &prompt, &Partition::default()), 0);
    let load_before = engine.load();
    assert_eq!(load_before.num_cached_blocks, 2);
    assert_eq!(load_before.num_kv_batches, 1);
    assert_eq!(load_before.cache_hit_rate, 0.0);
    let batches_before = batches(&engine).await?;

    let mixed_ab = MmFeaturesPayload::Raw(Value::Array(vec![
        raw_item("img-a", 2, Some(4)),
        raw_item("img-b", 6, None),
    ]));
    let fresh_prompt: Vec<u32> = (101..=110).collect();
    let non_array_prompt: Vec<u32> = (201..=210).collect();
    let bad_cases = [
        ("mixed-same", prompt.as_slice(), mixed_ab.clone(), "length"),
        ("mixed-fresh", fresh_prompt.as_slice(), mixed_ab, "length"),
        (
            "non-array",
            non_array_prompt.as_slice(),
            MmFeaturesPayload::Raw(Value::Map(vec![(
                Value::from("identifier"),
                Value::from("img-a"),
            )])),
            "array",
        ),
    ];
    for (id, bad_prompt, payload, needle) in bad_cases {
        let outputs = collect(add(id, bad_prompt, Some(payload))).await?;
        assert_eq!(outputs.len(), 1, "{id}: {outputs:?}");
        let out = &outputs[0];
        assert!(out.new_token_ids.is_empty(), "{id}: {out:?}");
        assert_eq!(
            out.finish_reason,
            Some(EngineCoreFinishReason::Error),
            "{id}: {out:?}"
        );
        assert!(out.prefill_stats.is_none(), "{id}: {out:?}");
        assert!(out.events.is_none(), "{id}: {out:?}");
        let err = out.error.as_deref().context("missing RequestError")?;
        assert_eq!(err.code(), "validation_error", "{id}: {err:?}");
        assert!(err.message().contains(needle), "{id}: {err:?}");
    }

    let load_after = engine.load();
    assert_eq!(load_after.cache_hit_rate, 0.0);
    assert_eq!(load_after.num_cached_blocks, 2);
    assert_eq!(load_after.num_kv_batches, 1);
    assert_eq!(batches(&engine).await?, batches_before);
    assert_eq!(truth(&engine, &prompt, &part_a), 8);
    assert_eq!(truth(&engine, &fresh_prompt, &part_a), 0);
    assert_eq!(truth(&engine, &non_array_prompt, &Partition::default()), 0);

    let follow = collect(add("hit-a", &prompt, Some(valid_a))).await?;
    assert!(follow.iter().all(|o| o.error.is_none()), "{follow:?}");
    assert_eq!(
        follow[0]
            .prefill_stats
            .as_ref()
            .map(|stats| stats.num_cached_tokens),
        Some(8)
    );
    Ok(())
}
