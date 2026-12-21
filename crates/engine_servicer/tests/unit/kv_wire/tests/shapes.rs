//! Events follow msgspec: a map with a `type` tag omitting unset defaulted fields, or the legacy
//! tag-first array with nil for unset fields.
//! `grpc_servicer/tests/test_kv_relay.py` expects the same output of the Python relay.

use std::collections::BTreeMap;

use engine_zmq_client::codec::TrailingTolerant;
use kv_index::{
    compute_request_content_hashes,
    salt::{content_hash_with_seed, namespace_seed, namespaced_request_content_hashes},
    ApplyError, ContentHash, ReferenceIndexer, SequenceHash, StoredBlock,
};
use rmpv::Value;
use sha2::{Digest, Sha256};
use smg_grpc_client::common_proto::{
    kv_block_extra_key, kv_cache_event, KvBlocksStored, KvCacheEvent, KvCacheTier, KvEventBatch,
};

use super::super::{Counts, Normalizer, WireBatch};

const BLOCK_SIZE: u64 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Map,
    Array,
}

impl Layout {
    fn event(
        self,
        tag: &str,
        required: Vec<(&str, Value)>,
        defaulted: Vec<(&str, Option<Value>)>,
    ) -> Value {
        match self {
            Layout::Map => {
                let mut entries = vec![(Value::from("type"), Value::from(tag))];
                entries.extend(
                    required
                        .into_iter()
                        .map(|(key, value)| (Value::from(key), value)),
                );
                entries.extend(
                    defaulted
                        .into_iter()
                        .filter_map(|(key, value)| Some((Value::from(key), value?))),
                );
                Value::Map(entries)
            }
            Layout::Array => {
                let mut items = vec![Value::from(tag)];
                items.extend(required.into_iter().map(|(_, value)| value));
                items.extend(
                    defaulted
                        .into_iter()
                        .map(|(_, value)| value.unwrap_or(Value::Nil)),
                );
                Value::Array(items)
            }
        }
    }

    fn name(self) -> &'static str {
        match self {
            Layout::Map => "map",
            Layout::Array => "array",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Hash {
    /// vLLM's integer form: the low 64 bits of the digest, unsigned.
    Unsigned(u64),
    /// SGLang's integer form: the high 64 bits of the digest, signed.
    Signed(i64),
    Digest([u8; 32]),
}

impl Hash {
    fn wire(self) -> Value {
        match self {
            Hash::Unsigned(value) => Value::from(value),
            Hash::Signed(value) => Value::from(value),
            Hash::Digest(digest) => Value::from(digest.to_vec()),
        }
    }

    fn forwarded(self) -> i64 {
        match self {
            Hash::Unsigned(value) => value as i64,
            Hash::Signed(value) => value,
            Hash::Digest(digest) => i64::from_be_bytes(low64(&digest)),
        }
    }
}

fn digest(label: &str) -> [u8; 32] {
    Sha256::digest(label.as_bytes()).into()
}

fn low64(digest: &[u8; 32]) -> [u8; 8] {
    let mut low = [0u8; 8];
    low.copy_from_slice(&digest[24..]);
    low
}

fn vllm_hash(label: &str) -> Hash {
    Hash::Unsigned(u64::from_be_bytes(low64(&digest(label))))
}

fn sglang_hash(label: &str) -> Hash {
    let mut high = [0u8; 8];
    high.copy_from_slice(&digest(label)[..8]);
    Hash::Signed(i64::from_be_bytes(high))
}

fn hashes(hashes: &[Hash]) -> Value {
    Value::Array(hashes.iter().map(|hash| hash.wire()).collect())
}

fn ints(tokens: &[u32]) -> Value {
    Value::Array(
        tokens
            .iter()
            .map(|&token| Value::from(u64::from(token)))
            .collect(),
    )
}

fn bigrams(pairs: &[(u32, u32)]) -> Value {
    Value::Array(
        pairs
            .iter()
            .map(|&(token, next)| {
                Value::Array(vec![
                    Value::from(u64::from(token)),
                    Value::from(u64::from(next)),
                ])
            })
            .collect(),
    )
}

fn opt_text(text: Option<&str>) -> Value {
    text.map_or(Value::Nil, Value::from)
}

fn opt_hash(hash: Option<Hash>) -> Value {
    hash.map_or(Value::Nil, Hash::wire)
}

fn extra_keys(per_block: &[Option<Vec<Value>>]) -> Value {
    Value::Array(
        per_block
            .iter()
            .map(|keys| {
                keys.as_ref()
                    .map_or(Value::Nil, |items| Value::Array(items.clone()))
            })
            .collect(),
    )
}

/// Both engines' batches are `array_like`; vLLM omits a rank left at its default, SGLang always
/// writes the slot.
fn batch(ts: f64, rank: i64, events: Vec<Value>) -> Vec<u8> {
    let value = Value::Array(vec![
        Value::from(ts),
        Value::Array(events),
        Value::from(rank),
    ]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &value).expect("msgpack encodes");
    bytes
}

#[derive(Clone)]
struct VllmStored {
    hashes: Vec<Hash>,
    parent: Option<Hash>,
    tokens: Vec<u32>,
    block_size: u64,
    lora_id: Option<i64>,
    medium: Option<&'static str>,
    lora_name: Option<&'static str>,
    extra_keys: Option<Vec<Option<Vec<Value>>>>,
    group_idx: Option<u64>,
    spec_kind: Option<&'static str>,
    sliding_window: Option<u64>,
    locality: Option<&'static str>,
    ownership: Option<&'static str>,
    session_id: Option<&'static str>,
}

impl VllmStored {
    fn gpu(hashes: Vec<Hash>, parent: Option<Hash>, tokens: Vec<u32>) -> Self {
        Self {
            hashes,
            parent,
            tokens,
            block_size: BLOCK_SIZE,
            lora_id: None,
            medium: Some("GPU"),
            lora_name: None,
            extra_keys: None,
            group_idx: Some(0),
            spec_kind: Some("full_attention"),
            sliding_window: None,
            locality: None,
            ownership: None,
            session_id: None,
        }
    }

    fn wire(&self, layout: Layout) -> Value {
        layout.event(
            "BlockStored",
            vec![
                ("block_hashes", hashes(&self.hashes)),
                ("parent_block_hash", opt_hash(self.parent)),
                ("token_ids", ints(&self.tokens)),
                ("block_size", Value::from(self.block_size)),
                ("lora_id", self.lora_id.map_or(Value::Nil, Value::from)),
                ("medium", opt_text(self.medium)),
                ("lora_name", opt_text(self.lora_name)),
            ],
            vec![
                ("extra_keys", self.extra_keys.as_deref().map(extra_keys)),
                ("group_idx", self.group_idx.map(Value::from)),
                ("kv_cache_spec_kind", self.spec_kind.map(Value::from)),
                (
                    "kv_cache_spec_sliding_window",
                    self.sliding_window.map(Value::from),
                ),
                ("locality", self.locality.map(Value::from)),
                ("ownership", self.ownership.map(Value::from)),
                ("session_id", self.session_id.map(Value::from)),
            ],
        )
    }
}

fn vllm_removed(layout: Layout, removed: &[Hash], medium: &str, group_idx: Option<u64>) -> Value {
    layout.event(
        "BlockRemoved",
        vec![
            ("block_hashes", hashes(removed)),
            ("medium", Value::from(medium)),
        ],
        vec![
            ("group_idx", group_idx.map(Value::from)),
            ("locality", None),
            ("ownership", None),
        ],
    )
}

#[derive(Clone)]
struct SglangStored {
    hashes: Vec<Hash>,
    parent: Option<Hash>,
    tokens: Value,
    medium: Option<&'static str>,
    cache_salt: Option<&'static str>,
    session_id: Option<&'static str>,
}

impl SglangStored {
    fn gpu(hashes: Vec<Hash>, parent: Option<Hash>, tokens: &[u32]) -> Self {
        Self {
            hashes,
            parent,
            tokens: ints(tokens),
            medium: Some("GPU"),
            cache_salt: None,
            session_id: None,
        }
    }

    fn wire(&self, layout: Layout) -> Value {
        layout.event(
            "BlockStored",
            vec![
                ("block_hashes", hashes(&self.hashes)),
                ("parent_block_hash", opt_hash(self.parent)),
                ("token_ids", self.tokens.clone()),
                ("block_size", Value::from(BLOCK_SIZE)),
                ("lora_id", Value::Nil),
            ],
            vec![
                ("medium", self.medium.map(Value::from)),
                ("cache_salt", self.cache_salt.map(Value::from)),
                ("session_id", self.session_id.map(Value::from)),
            ],
        )
    }
}

fn sglang_removed(layout: Layout, removed: &[Hash], medium: &str) -> Value {
    layout.event(
        "BlockRemoved",
        vec![("block_hashes", hashes(removed))],
        vec![("medium", Some(Value::from(medium)))],
    )
}

fn cleared(layout: Layout) -> Value {
    layout.event("AllBlocksCleared", Vec::new(), Vec::new())
}

fn migrated(layout: Layout, moved: &[Hash]) -> Value {
    layout.event(
        "BlockMigrated",
        vec![
            ("block_hashes", hashes(moved)),
            ("destination", Value::from("peer")),
        ],
        Vec::new(),
    )
}

fn malformed_store(layout: Layout) -> Value {
    match layout {
        Layout::Map => Value::Map(vec![
            (Value::from("type"), Value::from("BlockStored")),
            (Value::from("block_hashes"), Value::from("nope")),
            (Value::from("parent_block_hash"), Value::Nil),
            (Value::from("token_ids"), ints(&[1, 2, 3, 4])),
            (Value::from("block_size"), Value::from(BLOCK_SIZE)),
        ]),
        Layout::Array => Value::Array(vec![
            Value::from("BlockStored"),
            Value::from("nope"),
            Value::Nil,
            ints(&[1, 2, 3, 4]),
            Value::from(BLOCK_SIZE),
        ]),
    }
}

#[derive(Debug)]
struct WantStored {
    rank: i32,
    hashes: Vec<i64>,
    parent: Option<i64>,
    tier: KvCacheTier,
    cache_level: Option<i32>,
    tokens: Vec<Vec<u32>>,
    lora_name: Option<&'static str>,
    cache_salt: Option<&'static str>,
    group_idx: Option<u32>,
    session_id: Option<&'static str>,
    extra_keys: Option<Vec<Vec<Key>>>,
}

impl WantStored {
    fn device(hashes: Vec<i64>, tokens: Vec<Vec<u32>>) -> Self {
        Self {
            rank: 0,
            hashes,
            parent: None,
            tier: KvCacheTier::Device,
            cache_level: None,
            tokens,
            lora_name: None,
            cache_salt: None,
            group_idx: None,
            session_id: None,
            extra_keys: None,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Key {
    Text(&'static str),
    Multimodal(&'static str, i64),
    BlobLen(usize),
}

#[derive(Debug)]
enum Want {
    Stored(WantStored),
    Removed {
        rank: i32,
        hashes: Vec<i64>,
        tier: KvCacheTier,
        cache_level: Option<i32>,
    },
    Cleared {
        rank: i32,
    },
}

fn removed(hashes: Vec<i64>) -> Want {
    Want::Removed {
        rank: 0,
        hashes,
        tier: KvCacheTier::Device,
        cache_level: None,
    }
}

fn removed_on(hashes: Vec<i64>, tier: KvCacheTier, cache_level: i32) -> Want {
    Want::Removed {
        rank: 0,
        hashes,
        tier,
        cache_level: Some(cache_level),
    }
}

#[derive(Debug, Default)]
struct WantCounts {
    stored: u64,
    removed: u64,
    cleared: u64,
    duplicate_stores: u64,
    bigram_stores: u64,
    group_stores: u64,
    group_removals: u64,
    dropped: BTreeMap<&'static str, u64>,
}

struct Scenario {
    name: String,
    engine: &'static str,
    layout: Layout,
    batches: Vec<Vec<u8>>,
    want: Vec<Want>,
    counts: WantCounts,
}

fn normalized(scenario: &Scenario) -> (Vec<KvEventBatch>, Counts) {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;
    let batches = scenario
        .batches
        .iter()
        .enumerate()
        .map(|(seq, bytes)| {
            let batch = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(bytes)
                .unwrap_or_else(|error| panic!("{} batch {seq}: {error}", scenario.name))
                .0;
            normalizer.normalize_batch(batch, seq as u64, &mut event_id)
        })
        .collect();
    (batches, normalizer.counts().clone())
}

fn key_shape(key: &kv_block_extra_key::Key) -> Key {
    match key {
        kv_block_extra_key::Key::Text(text) => Key::Text(Box::leak(text.clone().into_boxed_str())),
        kv_block_extra_key::Key::Number(number) => {
            panic!("no scenario forwards a numeric key, got {number}")
        }
        kv_block_extra_key::Key::Blob(blob) => Key::BlobLen(blob.len()),
        kv_block_extra_key::Key::Multimodal(mm) => {
            Key::Multimodal(Box::leak(mm.identifier.clone().into_boxed_str()), mm.offset)
        }
    }
}

fn check(scenario: &Scenario, batches: &[KvEventBatch], counts: &Counts) {
    let name = &scenario.name;
    let forwarded: Vec<(Option<i32>, &KvCacheEvent)> = batches
        .iter()
        .flat_map(|batch| batch.events.iter().map(move |event| (batch.dp_rank, event)))
        .collect();
    assert_eq!(
        forwarded.len(),
        scenario.want.len(),
        "{name}: forwarded event count; got {:#?}",
        forwarded.iter().map(|(_, event)| event).collect::<Vec<_>>()
    );
    for (index, ((rank, event), want)) in forwarded.iter().zip(&scenario.want).enumerate() {
        let at = format!("{name} forwarded event {index} (id {})", event.event_id);
        match (&event.data, want) {
            (Some(kv_cache_event::Data::Stored(stored)), Want::Stored(want)) => {
                assert_eq!(*rank, Some(want.rank), "{at}: dp_rank");
                let got_hashes: Vec<i64> = stored.blocks.iter().map(|b| b.block_hash).collect();
                assert_eq!(got_hashes, want.hashes, "{at}: hashes");
                assert_eq!(stored.parent_block_hash, want.parent, "{at}: parent");
                assert_eq!(stored.tier, Some(want.tier as i32), "{at}: tier");
                let got_tokens: Vec<Vec<u32>> =
                    stored.blocks.iter().map(|b| b.token_ids.clone()).collect();
                assert_eq!(got_tokens, want.tokens, "{at}: tokens");
                for block in &stored.blocks {
                    assert_eq!(block.cache_level, want.cache_level, "{at}: cache_level");
                    let width = if block.token_ids.is_empty() {
                        BLOCK_SIZE as usize
                    } else {
                        block.token_ids.len()
                    };
                    assert_eq!(block.block_size as usize, width, "{at}: block_size");
                }
                assert_eq!(
                    stored.lora_name.as_deref(),
                    want.lora_name,
                    "{at}: lora_name"
                );
                assert_eq!(
                    stored.cache_salt.as_deref(),
                    want.cache_salt,
                    "{at}: cache_salt"
                );
                assert_eq!(stored.group_idx, want.group_idx, "{at}: group_idx");
                assert_eq!(
                    stored.session_id.as_deref(),
                    want.session_id,
                    "{at}: session_id"
                );
                if let Some(expected_keys) = &want.extra_keys {
                    let got_keys: Vec<Vec<Key>> = stored
                        .blocks
                        .iter()
                        .map(|block| {
                            block
                                .extra_keys
                                .iter()
                                .map(|key| key_shape(key.key.as_ref().expect("a key")))
                                .collect()
                        })
                        .collect();
                    assert_eq!(&got_keys, expected_keys, "{at}: extra_keys");
                }
            }
            (
                Some(kv_cache_event::Data::Removed(got)),
                Want::Removed {
                    rank: want_rank,
                    hashes,
                    tier,
                    cache_level,
                },
            ) => {
                assert_eq!(*rank, Some(*want_rank), "{at}: dp_rank");
                assert_eq!(&got.block_hashes, hashes, "{at}: hashes");
                assert_eq!(got.tier, Some(*tier as i32), "{at}: tier");
                assert_eq!(got.cache_level, *cache_level, "{at}: cache_level");
            }
            (Some(kv_cache_event::Data::Cleared(_)), Want::Cleared { rank: want_rank }) => {
                assert_eq!(*rank, Some(*want_rank), "{at}: dp_rank");
            }
            (got, want) => panic!("{at}: got {got:?}, wanted {want:?}"),
        }
    }

    let want = &scenario.counts;
    assert_eq!(
        counts.forwarded_stored, want.stored,
        "{name}: forwarded_stored"
    );
    assert_eq!(
        counts.forwarded_removed, want.removed,
        "{name}: forwarded_removed"
    );
    assert_eq!(
        counts.forwarded_cleared, want.cleared,
        "{name}: forwarded_cleared"
    );
    assert_eq!(
        counts.duplicate_stores, want.duplicate_stores,
        "{name}: duplicate_stores"
    );
    assert_eq!(
        counts.bigram_stores, want.bigram_stores,
        "{name}: bigram_stores"
    );
    assert_eq!(
        (counts.group_stores, counts.group_removals),
        (want.group_stores, want.group_removals),
        "{name}: group lane"
    );
    let dropped: BTreeMap<&'static str, u64> = counts
        .dropped
        .iter()
        .map(|(reason, count)| (reason.as_str(), *count))
        .collect();
    assert_eq!(dropped, want.dropped, "{name}: dropped");
}

fn vllm(layout: Layout) -> Scenario {
    let h = |name: &str| vllm_hash(&format!("vllm-{name}"));
    let e = |name: &str| h(name).forwarded();
    let (d1, d2) = (
        Hash::Digest(digest("vllm-digest-1")),
        Hash::Digest(digest("vllm-digest-2")),
    );
    let embeds = digest("vllm-prompt-embeds");
    assert!(
        "abcdefghijk"
            .chars()
            .any(|name| matches!(h(&name.to_string()), Hash::Unsigned(value) if value >= 1 << 63)),
        "pick labels with a high bit set"
    );
    let gpu = VllmStored::gpu;
    let mut batches = Vec::new();
    let mut want = Vec::new();

    batches.push(batch(
        1_700_000_000.0,
        0,
        vec![
            VllmStored {
                session_id: Some("req-1"),
                ..gpu(vec![h("a"), h("b")], None, (1..=8).collect())
            }
            .wire(layout),
            VllmStored {
                group_idx: Some(1),
                spec_kind: Some("sliding_window"),
                sliding_window: Some(128),
                ..gpu(Vec::new(), None, (1..=8).collect())
            }
            .wire(layout),
            // token_ids span the whole computed range while block_hashes name only the window's
            // last blocks; forwarded on the group's lane with no tokens, never sliced from the
            // head.
            VllmStored {
                group_idx: Some(1),
                spec_kind: Some("sliding_window"),
                sliding_window: Some(128),
                ..gpu(vec![h("k")], None, (1..=24).collect())
            }
            .wire(layout),
            VllmStored {
                extra_keys: Some(vec![None, None]),
                ..gpu(vec![d1, d2], Some(h("b")), (9..=16).collect())
            }
            .wire(layout),
        ],
    ));
    want.extend([
        Want::Stored(WantStored {
            group_idx: Some(0),
            session_id: Some("req-1"),
            ..WantStored::device(
                vec![e("a"), e("b")],
                vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
            )
        }),
        Want::Stored(WantStored {
            group_idx: Some(1),
            ..WantStored::device(vec![e("k")], vec![Vec::new()])
        }),
        Want::Stored(WantStored {
            parent: Some(e("b")),
            group_idx: Some(0),
            ..WantStored::device(
                vec![d1.forwarded(), d2.forwarded()],
                vec![vec![9, 10, 11, 12], vec![13, 14, 15, 16]],
            )
        }),
    ]);

    batches.push(batch(
        1_700_000_001.0,
        0,
        vec![
            gpu(vec![h("a"), h("b")], None, (1..=8).collect()).wire(layout), // duplicate copy
            vllm_removed(layout, &[h("a")], "GPU", Some(0)),
            vllm_removed(layout, &[h("a")], "GPU", Some(0)), // the other copy
            VllmStored {
                medium: Some("CPU"),
                block_size: 0,
                spec_kind: None,
                ..gpu(vec![h("c")], None, Vec::new())
            }
            .wire(layout),
            vllm_removed(layout, &[h("c")], "CPU", Some(0)),
            VllmStored {
                medium: Some("STORAGE"),
                locality: Some("REMOTE"),
                ..gpu(vec![h("d")], None, vec![1, 2, 3, 4])
            }
            .wire(layout),
            VllmStored {
                medium: Some("STORAGE"),
                locality: Some("LOCAL"),
                ownership: Some("kvcr"),
                ..gpu(vec![h("d")], None, vec![1, 2, 3, 4])
            }
            .wire(layout),
            VllmStored {
                medium: Some("STORAGE"),
                locality: Some("LOCAL"),
                ..gpu(vec![h("d")], None, vec![1, 2, 3, 4])
            }
            .wire(layout),
            VllmStored {
                medium: Some("MARS"),
                ..gpu(vec![h("f")], None, vec![1, 2, 3, 4])
            }
            .wire(layout),
            gpu(vec![h("g")], None, vec![1, 2, 3, 4, 5, 6]).wire(layout), // unaligned
            gpu(vec![h("i")], Some(h("i")), vec![1, 2, 3, 4]).wire(layout), // parent is itself
            migrated(layout, &[h("j")]),
            malformed_store(layout),
        ],
    ));
    want.extend([
        Want::Stored(WantStored {
            group_idx: Some(0),
            ..WantStored::device(
                vec![e("a"), e("b")],
                vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
            )
        }),
        removed(vec![e("a")]),
        removed(vec![e("a")]),
        removed_on(vec![e("c")], KvCacheTier::Host, 1),
        Want::Stored(WantStored {
            tier: KvCacheTier::Disk,
            cache_level: Some(2),
            group_idx: Some(0),
            ..WantStored::device(vec![e("d")], vec![vec![1, 2, 3, 4]])
        }),
    ]);

    batches.push(batch(
        1_700_000_002.0,
        0,
        vec![
            cleared(layout),
            gpu(vec![h("a"), h("b")], None, (1..=8).collect()).wire(layout),
        ],
    ));
    want.extend([
        Want::Cleared { rank: 0 },
        Want::Stored(WantStored {
            group_idx: Some(0),
            ..WantStored::device(
                vec![e("a"), e("b")],
                vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
            )
        }),
    ]);

    batches.push(batch(
        1_700_000_003.0,
        0,
        vec![
            VllmStored {
                lora_id: Some(7),
                lora_name: Some("adapter"),
                extra_keys: Some(vec![Some(vec![
                    Value::from("adapter"),
                    Value::Array(vec![Value::from("mm-abc"), Value::from(0u64)]),
                    Value::from("salt-1"),
                    Value::from(embeds.to_vec()),
                ])]),
                session_id: Some("req-2"),
                ..gpu(vec![h("e")], None, vec![1, 2, 3, 4])
            }
            .wire(layout),
            VllmStored {
                lora_id: Some(7),
                lora_name: Some("adapter"),
                extra_keys: Some(vec![Some(vec![Value::from("adapter")])]),
                session_id: Some("req-2"),
                ..gpu(vec![h("h")], Some(h("e")), vec![5, 6, 7, 8])
            }
            .wire(layout),
        ],
    ));
    want.extend([
        Want::Stored(WantStored {
            lora_name: Some("adapter"),
            cache_salt: Some("salt-1"),
            group_idx: Some(0),
            session_id: Some("req-2"),
            extra_keys: Some(vec![vec![
                Key::Text("adapter"),
                Key::Multimodal("mm-abc", 0),
                Key::Text("salt-1"),
                Key::BlobLen(32),
            ]]),
            ..WantStored::device(vec![e("e")], vec![vec![1, 2, 3, 4]])
        }),
        Want::Stored(WantStored {
            parent: Some(e("e")),
            lora_name: Some("adapter"),
            cache_salt: Some("salt-1"),
            group_idx: Some(0),
            session_id: Some("req-2"),
            extra_keys: Some(vec![vec![Key::Text("adapter")]]),
            ..WantStored::device(vec![e("h")], vec![vec![5, 6, 7, 8]])
        }),
    ]);

    batches.push(batch(
        1_700_000_004.0,
        1,
        vec![gpu(vec![h("a"), h("b")], None, (1..=8).collect()).wire(layout)],
    ));
    want.push(Want::Stored(WantStored {
        rank: 1,
        group_idx: Some(0),
        ..WantStored::device(
            vec![e("a"), e("b")],
            vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
        )
    }));

    Scenario {
        name: format!("vllm-{}", layout.name()),
        engine: "vllm",
        layout,
        batches,
        want,
        counts: WantCounts {
            stored: 9,
            removed: 3,
            cleared: 1,
            duplicate_stores: 1,
            bigram_stores: 0,
            group_stores: 1,
            group_removals: 0,
            dropped: [
                ("placeholder", 2),
                ("non_local_locality", 1),
                ("unsupported_ownership", 1),
                ("unknown_medium", 1),
                ("unaligned_blocks", 1),
                ("self_referencing_hashes", 1),
                ("unknown_type", 1),
                ("malformed", 1),
            ]
            .into_iter()
            .collect(),
        },
    }
}

fn sglang(layout: Layout) -> Scenario {
    let s = |name: &str| sglang_hash(&format!("sglang-{name}"));
    let e = |name: &str| s(name).forwarded();
    assert!(
        "abcdefgh".chars().any(|name| e(&name.to_string()) < 0),
        "pick labels with a negative i64"
    );
    let gpu = SglangStored::gpu;
    // The legacy array has no readable salt slot (it is vLLM's `lora_name` there) and puts
    // `session_id` where vLLM has `extra_keys`, so the array variant is unsalted.
    let (salt, session) = match layout {
        Layout::Map => (Some("tenant-a"), Some("req-1")),
        Layout::Array => (None, None),
    };
    let mut batches = Vec::new();
    let mut want = Vec::new();

    batches.push(batch(1_700_000_000.0, 0, vec![cleared(layout)]));
    want.push(Want::Cleared { rank: 0 });

    batches.push(batch(
        1_700_000_001.0,
        0,
        vec![
            SglangStored {
                session_id: Some("req-1"),
                ..gpu(vec![s("a")], None, &[1, 2, 3, 4])
            }
            .wire(layout),
            SglangStored {
                session_id: Some("req-1"),
                ..gpu(
                    vec![s("b"), s("c")],
                    Some(s("a")),
                    &(5..=12).collect::<Vec<_>>(),
                )
            }
            .wire(layout),
        ],
    ));
    want.extend([
        Want::Stored(WantStored {
            session_id: session,
            ..WantStored::device(vec![e("a")], vec![vec![1, 2, 3, 4]])
        }),
        Want::Stored(WantStored {
            parent: Some(e("a")),
            session_id: session,
            ..WantStored::device(
                vec![e("b"), e("c")],
                vec![vec![5, 6, 7, 8], vec![9, 10, 11, 12]],
            )
        }),
    ]);

    batches.push(batch(
        1_700_000_002.0,
        0,
        vec![
            SglangStored {
                medium: Some("CPU_PINNED"),
                ..gpu(vec![s("a")], None, &[1, 2, 3, 4])
            }
            .wire(layout),
            sglang_removed(layout, &[s("a")], "GPU"),
            gpu(vec![s("a")], None, &[1, 2, 3, 4]).wire(layout),
            sglang_removed(layout, &[s("a")], "CPU_PINNED"),
        ],
    ));
    want.extend([
        Want::Stored(WantStored {
            tier: KvCacheTier::Host,
            cache_level: Some(1),
            ..WantStored::device(vec![e("a")], vec![vec![1, 2, 3, 4]])
        }),
        removed(vec![e("a")]),
        Want::Stored(WantStored::device(vec![e("a")], vec![vec![1, 2, 3, 4]])),
        removed_on(vec![e("a")], KvCacheTier::Host, 1),
    ]);

    batches.push(batch(
        1_700_000_003.0,
        0,
        vec![
            SglangStored {
                cache_salt: salt,
                ..gpu(vec![s("d")], None, &[1, 2, 3, 4])
            }
            .wire(layout),
            SglangStored {
                cache_salt: salt,
                ..gpu(vec![s("e")], Some(s("d")), &[5, 6, 7, 8])
            }
            .wire(layout),
        ],
    ));
    want.extend([
        Want::Stored(WantStored {
            cache_salt: salt,
            ..WantStored::device(vec![e("d")], vec![vec![1, 2, 3, 4]])
        }),
        Want::Stored(WantStored {
            parent: Some(e("d")),
            cache_salt: salt,
            ..WantStored::device(vec![e("e")], vec![vec![5, 6, 7, 8]])
        }),
    ]);

    // Its tokens differ from the plain chain's: two engine hashes with the same tokens at the same
    // position share one index membership per worker.
    batches.push(batch(
        1_700_000_004.0,
        0,
        vec![
            SglangStored {
                tokens: bigrams(&[(21, 22), (22, 23), (23, 24), (24, 25)]),
                ..gpu(vec![s("f")], None, &[])
            }
            .wire(layout),
            sglang_removed(layout, &[s("f")], "GPU"),
        ],
    ));
    want.extend([
        Want::Stored(WantStored::device(vec![e("f")], vec![vec![21, 22, 23, 24]])),
        removed(vec![e("f")]),
    ]);

    batches.push(batch(
        1_700_000_005.0,
        0,
        vec![
            SglangStored {
                medium: Some("DISK"),
                ..gpu(vec![s("g")], None, &[1, 2, 3, 4])
            }
            .wire(layout),
            SglangStored {
                medium: Some("EXTERNAL"),
                ..gpu(vec![s("h")], None, &[1, 2, 3, 4])
            }
            .wire(layout),
            migrated(layout, &[s("h")]),
        ],
    ));
    want.extend([
        Want::Stored(WantStored {
            tier: KvCacheTier::Disk,
            cache_level: Some(2),
            ..WantStored::device(vec![e("g")], vec![vec![1, 2, 3, 4]])
        }),
        Want::Stored(WantStored {
            tier: KvCacheTier::External,
            cache_level: Some(3),
            ..WantStored::device(vec![e("h")], vec![vec![1, 2, 3, 4]])
        }),
    ]);

    batches.push(batch(
        1_700_000_006.0,
        1,
        vec![gpu(vec![s("a")], None, &[1, 2, 3, 4]).wire(layout)],
    ));
    want.push(Want::Stored(WantStored {
        rank: 1,
        ..WantStored::device(vec![e("a")], vec![vec![1, 2, 3, 4]])
    }));

    Scenario {
        name: format!("sglang-{}", layout.name()),
        engine: "sglang",
        layout,
        batches,
        want,
        counts: WantCounts {
            stored: 10,
            removed: 3,
            cleared: 1,
            duplicate_stores: 0,
            bigram_stores: 1,
            group_stores: 0,
            group_removals: 0,
            dropped: [("unknown_type", 1)].into_iter().collect(),
        },
    }
}

fn scenarios() -> [Scenario; 4] {
    [
        vllm(Layout::Map),
        vllm(Layout::Array),
        sglang(Layout::Map),
        sglang(Layout::Array),
    ]
}

fn run(scenario: &Scenario) {
    let (batches, counts) = normalized(scenario);
    check(scenario, &batches, &counts);
}

#[test]
fn vllm_tagged_maps_normalize_as_expected() {
    run(&vllm(Layout::Map));
}

#[test]
fn vllm_legacy_arrays_normalize_as_expected() {
    run(&vllm(Layout::Array));
}

#[test]
fn sglang_tagged_maps_normalize_as_expected() {
    run(&sglang(Layout::Map));
}

#[test]
fn sglang_legacy_arrays_normalize_as_expected() {
    run(&sglang(Layout::Array));
}

#[test]
fn both_layouts_forward_the_same_stream() {
    for engine in [vllm, sglang] {
        let (from_maps, map_counts) = normalized(&engine(Layout::Map));
        let (from_arrays, array_counts) = normalized(&engine(Layout::Array));
        assert_eq!(map_counts, array_counts);
        let strip = |batches: Vec<KvEventBatch>| -> Vec<KvEventBatch> {
            batches
                .into_iter()
                .map(|mut batch| {
                    for event in &mut batch.events {
                        if let Some(kv_cache_event::Data::Stored(stored)) = &mut event.data {
                            stored.session_id = None;
                            stored.cache_salt = None;
                        }
                    }
                    batch
                })
                .collect()
        };
        assert_eq!(strip(from_maps), strip(from_arrays));
    }
}

fn index(batches: &[KvEventBatch]) -> ReferenceIndexer {
    let mut indexer = ReferenceIndexer::new();
    for batch in batches {
        let worker = u32::try_from(batch.dp_rank.unwrap_or(0)).expect("a rank");
        for event in &batch.events {
            match &event.data {
                Some(kv_cache_event::Data::Stored(stored)) => {
                    apply_stored(&mut indexer, worker, stored);
                }
                Some(kv_cache_event::Data::Removed(removed)) if device_tier(removed.tier) => {
                    let hashes: Vec<SequenceHash> = removed
                        .block_hashes
                        .iter()
                        .map(|&hash| SequenceHash::from(hash))
                        .collect();
                    indexer.apply_removed(worker, &hashes);
                }
                Some(kv_cache_event::Data::Cleared(_)) => indexer.apply_cleared(worker),
                Some(kv_cache_event::Data::Removed(_)) | None => {}
            }
        }
    }
    indexer
}

fn apply_stored(indexer: &mut ReferenceIndexer, worker: u32, stored: &KvBlocksStored) {
    if !device_tier(stored.tier) {
        return;
    }
    if stored
        .kv_cache_spec_kind
        .as_deref()
        .is_some_and(|kind| !super::super::MAIN_ATTENTION_KINDS.contains(&kind))
    {
        return;
    }
    let seed = namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
    let converted: Vec<StoredBlock> = stored
        .blocks
        .iter()
        .map(|block| StoredBlock {
            seq_hash: SequenceHash::from(block.block_hash),
            content_hash: content_hash_with_seed(&block.token_ids, seed),
        })
        .collect();
    let parent = stored.parent_block_hash.map(SequenceHash::from);
    if let Err(ApplyError::WorkerNotTracked | ApplyError::ParentBlockNotFound) =
        indexer.apply_stored(worker, &converted, parent)
    {
        indexer
            .apply_stored(worker, &converted, None)
            .expect("a parentless store applies");
    }
}

fn device_tier(tier: Option<i32>) -> bool {
    matches!(
        KvCacheTier::try_from(tier.unwrap_or_default()),
        Ok(KvCacheTier::Device | KvCacheTier::Unspecified)
    )
}

fn depth(indexer: &ReferenceIndexer, worker: u32, hashes: &[ContentHash]) -> u32 {
    indexer
        .find_matches(hashes)
        .get(&worker)
        .copied()
        .unwrap_or(0)
}

#[test]
fn the_normalized_streams_round_trip_into_the_reference_index() {
    let tokens: Vec<u32> = (1..=16).collect();
    let plain = |n: usize| compute_request_content_hashes(&tokens[..n], 4);
    for scenario in &scenarios() {
        let (batches, _) = normalized(scenario);
        let indexer = index(&batches);
        let name = &scenario.name;
        match scenario.engine {
            "vllm" => {
                assert_eq!(depth(&indexer, 0, &plain(8)), 2, "{name}: plain chain");
                assert_eq!(depth(&indexer, 0, &plain(16)), 2, "{name}: cleared tail");
                let salted = namespaced_request_content_hashes(
                    &tokens[..8],
                    4,
                    Some("adapter"),
                    Some("salt-1"),
                );
                assert_eq!(depth(&indexer, 0, &salted), 2, "{name}: salted chain");
                let lora_only =
                    namespaced_request_content_hashes(&tokens[..8], 4, Some("adapter"), None);
                assert_eq!(
                    depth(&indexer, 0, &lora_only),
                    0,
                    "{name}: lora without salt"
                );
                let salt_only =
                    namespaced_request_content_hashes(&tokens[..8], 4, None, Some("salt-1"));
                assert_eq!(
                    depth(&indexer, 0, &salt_only),
                    0,
                    "{name}: salt without lora"
                );
                assert_eq!(depth(&indexer, 1, &plain(8)), 2, "{name}: rank 1");
            }
            "sglang" => {
                assert_eq!(depth(&indexer, 0, &plain(12)), 3, "{name}: plain chain");
                if scenario.layout == Layout::Map {
                    let salted =
                        namespaced_request_content_hashes(&tokens[..8], 4, None, Some("tenant-a"));
                    assert_eq!(depth(&indexer, 0, &salted), 2, "{name}: salted chain");
                    let other =
                        namespaced_request_content_hashes(&tokens[..8], 4, None, Some("tenant-b"));
                    assert_eq!(depth(&indexer, 0, &other), 0, "{name}: other salt");
                }
                assert_eq!(depth(&indexer, 1, &plain(4)), 1, "{name}: rank 1");
            }
            other => panic!("{name}: unknown engine {other}"),
        }
    }
}

#[test]
fn wide_token_truncated_continuations_require_a_live_parent_in_index() {
    let pad: u64 = 750_437_259_385_834_976;
    let wide_ints =
        |tokens: &[u64]| Value::Array(tokens.iter().copied().map(Value::from).collect());
    for layout in [Layout::Map, Layout::Array] {
        let h = Hash::Signed;
        let chained = [
            batch(
                1_700_000_000.0,
                0,
                vec![
                    SglangStored {
                        tokens: wide_ints(&[1, 2, 3, 4, pad, 6, 7, 8]),
                        ..SglangStored::gpu(vec![h(10), h(11)], None, &[])
                    }
                    .wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[9, 10, 11, 12, pad, 14, 15, 16]),
                        ..SglangStored::gpu(vec![h(12), h(13)], Some(h(11)), &[])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(20)], None, &[21, 22, 23, 24]).wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[25, 26, 27, 28, pad, 30, 31, 32]),
                        ..SglangStored::gpu(vec![h(21), h(22)], Some(h(20)), &[])
                    }
                    .wire(layout),
                    SglangStored {
                        medium: Some("CPU_PINNED"),
                        ..SglangStored::gpu(vec![h(30)], None, &[41, 42, 43, 44])
                    }
                    .wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[45, 46, 47, 48, pad, 50, 51, 52]),
                        ..SglangStored::gpu(vec![h(31), h(32)], Some(h(30)), &[])
                    }
                    .wire(layout),
                ],
            ),
            batch(
                1_700_000_001.0,
                1,
                vec![SglangStored {
                    tokens: wide_ints(&[55, 56, 57, 58, pad, 60, 61, 62]),
                    ..SglangStored::gpu(vec![h(41), h(42)], Some(h(20)), &[])
                }
                .wire(layout)],
            ),
        ];
        let mut normalizer = Normalizer::new();
        let mut event_id = 0;
        let first_batches: Vec<KvEventBatch> = chained
            .iter()
            .enumerate()
            .map(|(seq, bytes)| {
                let decoded = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(bytes)
                    .expect("decodes")
                    .0;
                normalizer.normalize_batch(decoded, seq as u64, &mut event_id)
            })
            .collect();
        let indexer = index(&first_batches);
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[1, 2, 3, 4], 4)
            ),
            1,
            "{}: leading prefix block 10 stays indexed",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[9, 10, 11, 12], 4)
            ),
            0,
            "{}: continuation after omitted parent 11 must not re-root",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[21, 22, 23, 24, 25, 26, 27, 28], 4)
            ),
            2,
            "{}: continuation after live parent 20 chains to depth 2",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[25, 26, 27, 28], 4)
            ),
            0,
            "{}: block 21 is parented to 20, not a root",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[45, 46, 47, 48], 4)
            ),
            0,
            "{}: host-tier parent 30 does not authorize a device-tier continuation",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                1,
                &compute_request_content_hashes(&[55, 56, 57, 58], 4)
            ),
            0,
            "{}: rank-0 parent 20 does not authorize a rank-1 continuation",
            layout.name()
        );

        let after_evict_bytes = batch(
            1_700_000_002.0,
            0,
            vec![
                sglang_removed(layout, &[h(20)], "GPU"),
                SglangStored {
                    tokens: wide_ints(&[33, 34, 35, 36, pad, 38, 39, 40]),
                    ..SglangStored::gpu(vec![h(23), h(24)], Some(h(20)), &[])
                }
                .wire(layout),
            ],
        );
        let after_evict = normalizer.normalize_batch(
            rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&after_evict_bytes)
                .expect("decodes")
                .0,
            2,
            &mut event_id,
        );
        let mut all_batches = first_batches;
        all_batches.push(after_evict);
        let indexer_after = index(&all_batches);
        assert_eq!(
            depth(
                &indexer_after,
                0,
                &compute_request_content_hashes(&[33, 34, 35, 36], 4)
            ),
            0,
            "{}: continuation after removed parent 20 must not re-root",
            layout.name()
        );
        assert_eq!(
            normalizer
                .counts()
                .dropped(super::super::DropReason::WideToken),
            6,
            "{}: all six wide stores counted under wide_token",
            layout.name()
        );
    }
}

#[test]
fn wide_token_continuation_after_narrow_child_of_omitted_parent_drops() {
    let pad: u64 = 750_437_259_385_834_976;
    let wide_ints =
        |tokens: &[u64]| Value::Array(tokens.iter().copied().map(Value::from).collect());
    for layout in [Layout::Map, Layout::Array] {
        let h = Hash::Signed;
        let encoded = [
            batch(
                1_700_000_000.0,
                0,
                vec![
                    SglangStored {
                        tokens: wide_ints(&[1, 2, 3, 4, pad, 6, 7, 8]),
                        ..SglangStored::gpu(vec![h(10), h(11)], None, &[])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(12)], Some(h(11)), &[9, 10, 11, 12]).wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[13, 14, 15, 16, pad, 18, 19, 20]),
                        ..SglangStored::gpu(vec![h(13), h(14)], Some(h(12)), &[])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(15)], Some(h(12)), &[17, 18, 19, 20]).wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[21, 22, 23, 24, pad, 26, 27, 28]),
                        ..SglangStored::gpu(vec![h(16), h(17)], Some(h(15)), &[])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(20)], None, &[29, 30, 31, 32]).wire(layout),
                    SglangStored::gpu(vec![h(21)], Some(h(20)), &[33, 34, 35, 36]).wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[37, 38, 39, 40, pad, 42, 43, 44]),
                        ..SglangStored::gpu(vec![h(22), h(23)], Some(h(21)), &[])
                    }
                    .wire(layout),
                ],
            ),
            batch(
                1_700_000_001.0,
                0,
                vec![
                    sglang_removed(layout, &[h(20)], "GPU"),
                    SglangStored::gpu(vec![h(21)], Some(h(20)), &[33, 34, 35, 36]).wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[45, 46, 47, 48, pad, 50, 51, 52]),
                        ..SglangStored::gpu(vec![h(24), h(25)], Some(h(21)), &[])
                    }
                    .wire(layout),
                ],
            ),
        ];
        let mut normalizer = Normalizer::new();
        let mut event_id = 0;
        let batches: Vec<KvEventBatch> = encoded
            .iter()
            .enumerate()
            .map(|(seq, bytes)| {
                let decoded = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(bytes)
                    .expect("decodes")
                    .0;
                normalizer.normalize_batch(decoded, seq as u64, &mut event_id)
            })
            .collect();
        let indexer_first = index(&batches[..1]);
        assert_eq!(
            depth(
                &indexer_first,
                0,
                &compute_request_content_hashes(
                    &[29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40],
                    4
                )
            ),
            3,
            "{}: rooted chain 20 -> 21 -> wide 22 indexes to depth 3",
            layout.name()
        );
        let indexer = index(&batches);
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[1, 2, 3, 4], 4)
            ),
            1,
            "{}: leading prefix block 10 stays indexed",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[9, 10, 11, 12, 13, 14, 15, 16], 4)
            ),
            1,
            "{}: wide child 13 must not extend re-rooted narrow block 12",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(
                    &[9, 10, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24],
                    4
                )
            ),
            2,
            "{}: wide child 16 must not extend multi-hop unrooted narrow chain",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[33, 34, 35, 36, 45, 46, 47, 48], 4)
            ),
            1,
            "{}: wide child 24 must not extend duplicate 21 re-rooted after parent 20 eviction",
            layout.name()
        );
        assert_eq!(
            normalizer
                .counts()
                .dropped(super::super::DropReason::WideToken),
            5,
            "{}: all five wide stores counted under wide_token",
            layout.name()
        );
    }
}

#[test]
fn cross_tier_host_device_reattachment_syncs_rootedness_with_per_tier_liveness() {
    let pad: u64 = 750_437_259_385_834_976;
    let wide_ints =
        |tokens: &[u64]| Value::Array(tokens.iter().copied().map(Value::from).collect());
    for layout in [Layout::Map, Layout::Array] {
        let h = Hash::Signed;
        let encoded = [
            batch(
                1_700_000_000.0,
                0,
                vec![
                    SglangStored::gpu(vec![h(11)], Some(h(10)), &[5, 6, 7, 8]).wire(layout),
                    SglangStored {
                        medium: Some("CPU_PINNED"),
                        ..SglangStored::gpu(vec![h(10), h(11)], None, &[1, 2, 3, 4, 5, 6, 7, 8])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(10)], None, &[1, 2, 3, 4]).wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[9, 10, 11, 12, pad, 14, 15, 16]),
                        ..SglangStored::gpu(vec![h(12), h(13)], Some(h(11)), &[])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(20), h(21)], None, &[21, 22, 23, 24, 25, 26, 27, 28])
                        .wire(layout),
                    SglangStored {
                        medium: Some("CPU_PINNED"),
                        ..SglangStored::gpu(vec![h(21)], Some(h(99)), &[25, 26, 27, 28])
                    }
                    .wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[29, 30, 31, 32, pad, 34, 35, 36]),
                        ..SglangStored::gpu(vec![h(22), h(23)], Some(h(21)), &[])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(30), h(31)], None, &[41, 42, 43, 44, 45, 46, 47, 48])
                        .wire(layout),
                    SglangStored {
                        medium: Some("CPU_PINNED"),
                        ..SglangStored::gpu(vec![h(31)], Some(h(30)), &[45, 46, 47, 48])
                    }
                    .wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[49, 50, 51, 52, pad, 54, 55, 56]),
                        ..SglangStored::gpu(vec![h(32), h(33)], Some(h(31)), &[])
                    }
                    .wire(layout),
                    SglangStored {
                        medium: Some("CPU_PINNED"),
                        tokens: wide_ints(&[57, 58, 59, 60, pad, 62, 63, 64]),
                        ..SglangStored::gpu(vec![h(34), h(35)], Some(h(31)), &[])
                    }
                    .wire(layout),
                    SglangStored::gpu(vec![h(41)], Some(h(40)), &[75, 76, 77, 78]).wire(layout),
                    SglangStored {
                        medium: Some("DISK"),
                        ..SglangStored::gpu(
                            vec![h(40), h(41)],
                            None,
                            &[71, 72, 73, 74, 75, 76, 77, 78],
                        )
                    }
                    .wire(layout),
                    SglangStored {
                        tokens: wide_ints(&[79, 80, 81, 82, pad, 84, 85, 86]),
                        ..SglangStored::gpu(vec![h(42), h(43)], Some(h(41)), &[])
                    }
                    .wire(layout),
                ],
            ),
            batch(
                1_700_000_001.0,
                0,
                vec![
                    sglang_removed(layout, &[h(11)], "GPU"),
                    SglangStored {
                        tokens: wide_ints(&[65, 66, 67, 68, pad, 70, 71, 72]),
                        ..SglangStored::gpu(vec![h(14), h(15)], Some(h(11)), &[])
                    }
                    .wire(layout),
                ],
            ),
        ];
        let mut normalizer = Normalizer::new();
        let mut event_id = 0;
        let batches: Vec<KvEventBatch> = encoded
            .iter()
            .enumerate()
            .map(|(seq, bytes)| {
                let decoded = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(bytes)
                    .expect("decodes")
                    .0;
                normalizer.normalize_batch(decoded, seq as u64, &mut event_id)
            })
            .collect();
        let dev = Some(KvCacheTier::Device as i32);
        let host = Some(KvCacheTier::Host as i32);
        let disk = Some(KvCacheTier::Disk as i32);
        let forwarded_0: Vec<(Option<i32>, Option<i64>, Vec<i64>)> = batches[0]
            .events
            .iter()
            .map(|event| match &event.data {
                Some(kv_cache_event::Data::Stored(s)) => (
                    s.tier,
                    s.parent_block_hash,
                    s.blocks.iter().map(|b| b.block_hash).collect(),
                ),
                other => panic!("expected stored event: {other:?}"),
            })
            .collect();
        assert_eq!(
            forwarded_0,
            vec![
                (dev, Some(10), vec![11]),
                (host, None, vec![10, 11]),
                (dev, None, vec![10]),
                (dev, Some(11), vec![12]),
                (dev, None, vec![20, 21]),
                (host, Some(99), vec![21]),
                (dev, None, vec![30, 31]),
                (host, Some(30), vec![31]),
                (dev, Some(31), vec![32]),
                (host, Some(31), vec![34]),
                (dev, Some(40), vec![41]),
                (disk, None, vec![40, 41]),
            ],
            "{}: host/device rootedness sync and tier isolation must match worker semantics",
            layout.name()
        );
        let mut indexer = ReferenceIndexer::new();
        for event in &batches[0].events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if !matches!(
                    KvCacheTier::try_from(stored.tier.unwrap_or_default()),
                    Ok(KvCacheTier::Device | KvCacheTier::Host | KvCacheTier::Unspecified)
                ) {
                    continue;
                }
                let seed =
                    namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
                let converted: Vec<StoredBlock> = stored
                    .blocks
                    .iter()
                    .map(|b| StoredBlock {
                        seq_hash: SequenceHash::from(b.block_hash),
                        content_hash: content_hash_with_seed(&b.token_ids, seed),
                    })
                    .collect();
                let parent = stored.parent_block_hash.map(SequenceHash::from);
                if let Err(ApplyError::WorkerNotTracked | ApplyError::ParentBlockNotFound) =
                    indexer.apply_stored(0, &converted, parent)
                {
                    indexer
                        .apply_stored(0, &converted, None)
                        .expect("parentless fallback applies");
                }
            }
        }
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4)
            ),
            3,
            "{}: host reattachment of [10, 11] must authorize wide GPU child 12",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[25, 26, 27, 28, 29, 30, 31, 32], 4)
            ),
            1,
            "{}: unrooted host re-store of 21 must revoke GPU rootedness for wide child 22",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(
                    &[41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52],
                    4
                )
            ),
            3,
            "{}: CPU offload of 31 with GPU parent 30 keeps GPU 31 rooted for wide GPU child 32",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(
                    &[41, 42, 43, 44, 45, 46, 47, 48, 57, 58, 59, 60],
                    4
                )
            ),
            3,
            "{}: CPU offload of 31 with GPU parent 30 marks CPU 31 rooted for wide CPU child 34",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(&[75, 76, 77, 78, 79, 80, 81, 82], 4)
            ),
            1,
            "{}: untracked DISK store must not mark GPU 41 rooted",
            layout.name()
        );
        assert_eq!(
            batches[1].events.len(),
            1,
            "{}: removing GPU copy of 11 must still drop wide GPU child 14 while CPU copy remains",
            layout.name()
        );
        assert_eq!(
            normalizer
                .counts()
                .dropped(super::super::DropReason::WideToken),
            6,
            "{}: all six wide stores counted under wide_token",
            layout.name()
        );
    }
}

#[test]
fn nameless_non_main_group_store_does_not_authorize_gpu_or_cpu_wide_continuations() {
    let pad: u64 = 750_437_259_385_834_976;
    let wide_ints =
        |tokens: &[u64]| Value::Array(tokens.iter().copied().map(Value::from).collect());
    for layout in [Layout::Map, Layout::Array] {
        let h = Hash::Signed;
        let nameless = |medium: &'static str,
                        block_hashes: Vec<Hash>,
                        parent: Option<Hash>,
                        tokens: Vec<u32>,
                        salt: Option<&'static str>| {
            VllmStored {
                medium: Some(medium),
                group_idx: None,
                spec_kind: Some("sliding_window"),
                extra_keys: salt.map(|s| vec![Some(vec![Value::from(s)])]),
                ..VllmStored::gpu(block_hashes, parent, tokens)
            }
            .wire(layout)
        };
        let encoded = batch(
            1_700_000_000.0,
            0,
            vec![
                SglangStored::gpu(vec![h(11)], Some(h(10)), &[5, 6, 7, 8]).wire(layout),
                nameless(
                    "CPU_PINNED",
                    vec![h(10), h(11)],
                    None,
                    vec![1, 2, 3, 4, 5, 6, 7, 8],
                    Some("ignored"),
                ),
                SglangStored {
                    tokens: wide_ints(&[9, 10, 11, 12, pad, 14, 15, 16]),
                    ..SglangStored::gpu(vec![h(12), h(13)], Some(h(11)), &[])
                }
                .wire(layout),
                SglangStored {
                    medium: Some("CPU_PINNED"),
                    tokens: wide_ints(&[13, 14, 15, 16, pad, 18, 19, 20]),
                    ..SglangStored::gpu(vec![h(14), h(15)], Some(h(11)), &[])
                }
                .wire(layout),
                nameless("GPU", vec![h(20)], None, vec![21, 22, 23, 24], None),
                SglangStored {
                    tokens: wide_ints(&[25, 26, 27, 28, pad, 30, 31, 32]),
                    ..SglangStored::gpu(vec![h(21), h(22)], Some(h(20)), &[])
                }
                .wire(layout),
                SglangStored::gpu(vec![h(30)], None, &[31, 32, 33, 34]).wire(layout),
                nameless("GPU", vec![h(30)], Some(h(999)), vec![31, 32, 33, 34], None),
                SglangStored {
                    tokens: wide_ints(&[35, 36, 37, 38, pad, 40, 41, 42]),
                    ..SglangStored::gpu(vec![h(31), h(32)], Some(h(30)), &[])
                }
                .wire(layout),
            ],
        );
        let decoded = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&encoded)
            .expect("decodes")
            .0;
        let mut normalizer = Normalizer::new();
        let mut event_id = 0;
        let out = normalizer.normalize_batch(decoded, 0, &mut event_id);
        let forwarded: Vec<(Option<i64>, Vec<i64>)> = out
            .events
            .iter()
            .map(|e| match &e.data {
                Some(kv_cache_event::Data::Stored(s)) => (
                    s.parent_block_hash,
                    s.blocks.iter().map(|b| b.block_hash).collect(),
                ),
                other => panic!("expected stored: {other:?}"),
            })
            .collect();
        assert_eq!(
            forwarded,
            vec![
                (Some(10), vec![11]),
                (None, vec![10, 11]),
                (None, vec![20]),
                (None, vec![30]),
                (Some(999), vec![30]),
                (Some(30), vec![31]),
            ],
            "{}: GroupNameless stores must not authorize or revoke wide continuations",
            layout.name()
        );
        assert_eq!(
            normalizer
                .counts()
                .dropped(super::super::DropReason::WideToken),
            4,
            "{}: three dropped wide stores plus one truncated store",
            layout.name()
        );
    }
}

#[test]
fn cross_tier_host_device_reattachment_syncs_namespace_and_prefix_depth() {
    let pad: u64 = 750_437_259_385_834_976;
    let wide_ints =
        |tokens: &[u64]| Value::Array(tokens.iter().copied().map(Value::from).collect());
    for layout in [Layout::Map, Layout::Array] {
        let h = Hash::Signed;
        let vllm_cpu = |block_hashes: Vec<Hash>,
                        parent: Option<Hash>,
                        tokens: Vec<u32>,
                        lora: Option<&'static str>,
                        salt: Option<&'static str>| {
            VllmStored {
                medium: Some("CPU_PINNED"),
                group_idx: None,
                spec_kind: None,
                lora_name: lora,
                extra_keys: salt.map(|s| vec![Some(vec![Value::from(s)])]),
                ..VllmStored::gpu(block_hashes, parent, tokens)
            }
            .wire(layout)
        };
        let encoded = batch(
            1_700_000_000.0,
            0,
            vec![
                SglangStored::gpu(vec![h(11)], Some(h(10)), &[5, 6, 7, 8]).wire(layout),
                vllm_cpu(
                    vec![h(10), h(11)],
                    None,
                    vec![1, 2, 3, 4, 5, 6, 7, 8],
                    Some("adapter"),
                    Some("tenant-a"),
                ),
                VllmStored {
                    group_idx: None,
                    spec_kind: None,
                    lora_name: Some("adapter"),
                    extra_keys: Some(vec![Some(vec![Value::from("tenant-a")])]),
                    ..VllmStored::gpu(vec![h(10)], None, vec![1, 2, 3, 4])
                }
                .wire(layout),
                SglangStored {
                    tokens: wide_ints(&[9, 10, 11, 12, pad, 14, 15, 16]),
                    ..SglangStored::gpu(vec![h(12), h(13)], Some(h(11)), &[])
                }
                .wire(layout),
                SglangStored {
                    cache_salt: Some("stale"),
                    ..SglangStored::gpu(vec![h(21)], Some(h(20)), &[25, 26, 27, 28])
                }
                .wire(layout),
                vllm_cpu(
                    vec![h(20), h(21)],
                    None,
                    vec![21, 22, 23, 24, 25, 26, 27, 28],
                    None,
                    None,
                ),
                SglangStored {
                    tokens: wide_ints(&[29, 30, 31, 32, pad, 34, 35, 36]),
                    ..SglangStored::gpu(vec![h(22), h(23)], Some(h(21)), &[])
                }
                .wire(layout),
                VllmStored {
                    group_idx: None,
                    spec_kind: None,
                    extra_keys: Some(vec![Some(vec![Value::from("tenant-b")]), None]),
                    ..VllmStored::gpu(
                        vec![h(30), h(31)],
                        None,
                        vec![41, 42, 43, 44, 45, 46, 47, 48],
                    )
                }
                .wire(layout),
                vllm_cpu(vec![h(31)], Some(h(30)), vec![45, 46, 47, 48], None, None),
                SglangStored {
                    tokens: wide_ints(&[49, 50, 51, 52, pad, 54, 55, 56]),
                    ..SglangStored::gpu(vec![h(32), h(33)], Some(h(31)), &[])
                }
                .wire(layout),
                SglangStored {
                    medium: Some("CPU_PINNED"),
                    tokens: wide_ints(&[57, 58, 59, 60, pad, 62, 63, 64]),
                    ..SglangStored::gpu(vec![h(34), h(35)], Some(h(31)), &[])
                }
                .wire(layout),
            ],
        );
        let decoded = rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(&encoded)
            .expect("decodes")
            .0;
        let mut normalizer = Normalizer::new();
        let mut event_id = 0;
        let out = normalizer.normalize_batch(decoded, 0, &mut event_id);
        let forwarded: Vec<(Vec<i64>, Option<&str>, Option<&str>)> = out
            .events
            .iter()
            .map(|e| match &e.data {
                Some(kv_cache_event::Data::Stored(s)) => (
                    s.blocks.iter().map(|b| b.block_hash).collect(),
                    s.lora_name.as_deref(),
                    s.cache_salt.as_deref(),
                ),
                other => panic!("expected stored: {other:?}"),
            })
            .collect();
        assert_eq!(
            forwarded[3],
            (vec![12], Some("adapter"), Some("tenant-a")),
            "{}: wide GPU child of host-reattached block 11 must inherit synced LoRA and salt",
            layout.name()
        );
        assert_eq!(
            forwarded[6],
            (vec![22], None, None),
            "{}: unsalted host reattachment of 21 must clear stale GPU salt",
            layout.name()
        );
        assert_eq!(
            forwarded[8],
            (vec![31], None, Some("tenant-b")),
            "{}: CPU offload of 31 under GPU-only parent 30 must inherit salt",
            layout.name()
        );
        assert_eq!(forwarded[9], (vec![32], None, Some("tenant-b")));
        assert_eq!(forwarded[10], (vec![34], None, Some("tenant-b")));

        let mut indexer = ReferenceIndexer::new();
        for event in &out.events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                let seed =
                    namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
                let converted: Vec<StoredBlock> = stored
                    .blocks
                    .iter()
                    .map(|b| StoredBlock {
                        seq_hash: SequenceHash::from(b.block_hash),
                        content_hash: content_hash_with_seed(&b.token_ids, seed),
                    })
                    .collect();
                let parent = stored.parent_block_hash.map(SequenceHash::from);
                if let Err(ApplyError::WorkerNotTracked | ApplyError::ParentBlockNotFound) =
                    indexer.apply_stored(0, &converted, parent)
                {
                    indexer
                        .apply_stored(0, &converted, None)
                        .expect("parentless fallback applies");
                }
            }
        }
        assert_eq!(
            depth(
                &indexer,
                0,
                &namespaced_request_content_hashes(
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                    4,
                    Some("adapter"),
                    Some("tenant-a"),
                )
            ),
            3,
            "{}: salted+LoRA prefix depth must reach wide GPU child 12",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &compute_request_content_hashes(
                    &[21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
                    4
                )
            ),
            3,
            "{}: unsalted prefix depth must reach wide GPU child 22 after stale salt cleared",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &namespaced_request_content_hashes(
                    &[41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52],
                    4,
                    None,
                    Some("tenant-b"),
                )
            ),
            3,
            "{}: GPU wide child 32 must stay under tenant-b after unsalted CPU offload of 31",
            layout.name()
        );
        assert_eq!(
            depth(
                &indexer,
                0,
                &namespaced_request_content_hashes(
                    &[41, 42, 43, 44, 45, 46, 47, 48, 57, 58, 59, 60],
                    4,
                    None,
                    Some("tenant-b"),
                )
            ),
            3,
            "{}: CPU wide child 34 must inherit tenant-b through offloaded 31",
            layout.name()
        );
    }
}
