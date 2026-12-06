//! Unit tests for shared external-tier (L3) integration in `overlap`, `place`,
//! `Placement`, `RequestEnd`, and zero-RPC passive lazy invalidation.

use std::{sync::Arc, time::Instant};

use kv_index::{
    compute_request_content_hashes, ChainBlockMap, ChainIndex, SequenceHash, StoredBlock,
};
use smg_worker::test_support::ready_worker;

use super::*;
use crate::{
    document::spec::{PolicySpec, ScoreSpec, ScoreStage},
    engine::{
        in_process::{
            lists::PublishedList,
            place::{PlaceRequest, Prompt},
            InProcess, WorkerLists,
        },
        PairAdmission, PairLists, PartnerClasses,
    },
    stages::registry::StageRegistry,
    tracking::{lease::Side, Placed, PlacedPair, Placement, RequestEnd, SharedEnd, Stated},
};

const EXT_MODEL: &str = "ext-model";
const EXT_BLOCK: u32 = 16;

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _prefill: usize) -> bool {
        true
    }

    fn has_room(&self, _decode: usize) -> bool {
        true
    }
}

struct HandsExternal(Arc<ChainIndex>);

impl CacheIndexes for HandsExternal {
    fn index(&self, _model: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _model: &str) -> Option<u32> {
        Some(EXT_BLOCK)
    }
}

fn leaked(engine: InProcess) -> &'static InProcess {
    Box::leak(Box::new(engine))
}

fn make_pool(prefix: &str, count: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..count)
        .map(|i| ready_worker(&format!("http://{prefix}-{i}:8000"), EXT_MODEL))
        .collect()
}

fn stored_blocks_for(tokens: &[u32], salt: u64) -> Vec<StoredBlock> {
    compute_request_content_hashes(tokens, EXT_BLOCK as usize)
        .into_iter()
        .enumerate()
        .map(|(i, content_hash)| StoredBlock {
            seq_hash: SequenceHash(content_hash.0 ^ salt ^ ((i as u64) << 48)),
            content_hash,
        })
        .collect()
}

fn make_uncached_engine(index: Arc<ChainIndex>, pair_mode: bool) -> &'static InProcess {
    let text = if pair_mode {
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "cold_p":{"filter":["healthy"],"pick":"round-robin"},
              "warm_p":{"filter":["healthy"],"pick":"round-robin"},
              "dec":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[
              {"match":{"model":"*","uncached_tokens":{"min":32}},"plan":"pd-pair","profiles":{"prefill":"cold_p","decode":"dec"}},
              {"match":{"model":"*"},"plan":"pd-pair","profiles":{"prefill":"warm_p","decode":"dec"}}]}"#
    } else {
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "cold":{"filter":["healthy"],"pick":"round-robin"},
              "warm":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[
              {"match":{"model":"*","uncached_tokens":{"min":32}},"profile":"cold"},
              {"match":{"model":"*"},"profile":"warm"}]}"#
    };
    let document: PolicySpec = serde_json::from_str(text).expect("valid policy spec");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("spec validates");
    let engine = InProcess::new(applied);
    engine.affinity.set_indexes(Arc::new(HandsExternal(index)));
    leaked(engine)
}

#[test]
fn match_uncached_tokens_routes_warm_l3_single_and_pair_with_zero_local_workers() {
    let index = Arc::new(ChainIndex::with_external_capacity(16, 1024));
    let tokens: Vec<u32> = (0..64).collect(); // 4 full blocks of 16 tokens
    let blocks = stored_blocks_for(&tokens, 0x1234);

    // Single mode: all local workers hold 0 blocks (`heard_any == false`).
    let single_engine = make_uncached_engine(Arc::clone(&index), false);
    let single_workers = make_pool("single", 2);
    let single_list = PublishedList::new(Arc::clone(&single_workers));

    let place_single = || {
        let req = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(EXT_MODEL, WorkerLists::Single(single_list.lent()))
        };
        single_engine.place(&req).expect("single placement")
    };

    // Cold before external store -> uncached = 64 >= 32 -> "cold", owes_events = false.
    let p_cold = place_single();
    assert_eq!(p_cold.profile, "cold");
    assert!(!p_cold.owes_events());

    // An external worker (not even in `single_workers`!) writes the 4 blocks to L3.
    let remote = index.intern_worker("http://remote-writer:8000").unwrap();
    index
        .apply_external_stored(remote, &blocks, None, None)
        .unwrap();
    assert!(index.is_empty(), "no local worker holds any block");
    assert!(index.has_external_blocks());

    // Immediately (without waiting 1s TTL, via `stands_by_index`), warm L3 hit ->
    // effective_blocks = 4, uncached = 0 < 32 -> "warm", owes_events = true!
    let p_warm = place_single();
    assert_eq!(p_warm.profile, "warm");
    assert!(p_warm.owes_events());

    // PD pair mode: prefill pool holds 0 local blocks (`heard_any == false`), L3 holds all 4.
    let pair_engine = make_uncached_engine(Arc::clone(&index), true);
    let prefill_workers = make_pool("prefill", 2);
    let decode_workers = make_pool("decode", 2);
    let prefill_list = PublishedList::new(Arc::clone(&prefill_workers));
    let decode_list = PublishedList::new(Arc::clone(&decode_workers));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let pair_req = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(
            EXT_MODEL,
            WorkerLists::Pair(PairLists::of(
                prefill_list.lent(),
                decode_list.lent(),
                &classes,
                &Open,
            )),
        )
    };
    let pair_warm = pair_engine.place(&pair_req).expect("pair placement");
    assert_eq!(pair_warm.profile, "warm_p");
    assert!(pair_warm.owes_events());

    // Clearing external immediately flips back to cold!
    index.clear_external();
    let p_cold_again = place_single();
    assert_eq!(p_cold_again.profile, "cold");
    assert!(!p_cold_again.owes_events());
}

#[test]
fn local_l1_holder_still_preferred_over_zero_local_peer_when_both_share_l3() {
    let index = Arc::new(ChainIndex::with_external_capacity(16, 1024));
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "cache":{"filter":["healthy"],
                   "score":[{"prefix-affinity":{"weight":10.0}}],
                   "pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"cache"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("valid policy spec");
    let applied = AppliedSpec::validate(&document).expect("spec validates");
    let engine = InProcess::new(applied);
    engine
        .affinity
        .set_indexes(Arc::new(HandsExternal(Arc::clone(&index))));
    let engine = leaked(engine);

    let workers = make_pool("aff", 2);
    let list = PublishedList::new(Arc::clone(&workers));
    let tokens: Vec<u32> = (0..64).collect();
    let blocks = stored_blocks_for(&tokens, 0x5555);

    // Only worker 1 holds [0..4) locally on L1/L2, while external L3 holds [0..4) for everyone.
    let w1 = index.intern_worker(workers[1].url()).unwrap();
    let mut map1 = ChainBlockMap::new();
    index.apply_stored(w1, &blocks, None, &mut map1).unwrap();
    index
        .apply_external_stored(w1, &blocks, None, None)
        .unwrap();

    // Every request must pick worker 1 (local L1/L2 holder) over worker 0 (0 local blocks).
    for _ in 0..8 {
        let req = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(EXT_MODEL, WorkerLists::Single(list.lent()))
        };
        let placement = engine.place(&req).expect("placement");
        assert_eq!(placement.worker.url(), workers[1].url());
        assert_eq!(placement.overlap.blocks, 4);
    }
}

#[test]
fn spill_uncached_credit_and_sent_uncached_tokens_credit_shared_l3_hit() {
    let index = Arc::new(ChainIndex::with_external_capacity(16, 1024));
    let mut document = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("cache_aware profile");
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(params)) = stage {
            if let Some(spill) = params.spill.as_mut() {
                spill.uncached_credit = Some(true);
            }
        }
    }
    let applied = AppliedSpec::validate(&document).expect("spec validates");
    let engine = InProcess::new(applied);
    engine
        .affinity
        .set_indexes(Arc::new(HandsExternal(Arc::clone(&index))));
    let engine = leaked(engine);

    let workers = make_pool("credit", 2);
    let list = PublishedList::new(Arc::clone(&workers));
    let tokens: Vec<u32> = (0..128).collect(); // 8 full blocks of 16 tokens
    let blocks = stored_blocks_for(&tokens, 0x9999);

    // Populate ONLY the shared external tier (0 local worker blocks on `workers`).
    let remote = index.intern_worker("http://remote-l3:8000").unwrap();
    index
        .apply_external_stored(remote, &blocks, None, None)
        .unwrap();

    let req = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(EXT_MODEL, WorkerLists::Single(list.lent()))
    };
    let placement = engine.place(&req).expect("placement");
    // Post-pick `Overlap` statement is lifted to external depth (8 of 8 blocks) so
    // `spill.uncached_credit` credits the L3 restore rather than cold-booking all 128 tokens.
    assert_eq!(placement.overlap.blocks, 8);
    assert_eq!(placement.overlap.of, 8);
    assert!(placement.owes_events());

    // Also verify `sent.uncached_tokens` admission line credits shared L3 hits via
    // `overlap::deepest` + lifted `Overlap` (default remainder floor = 1024 tokens):
    // - cold 4096-token prompt -> books 4096.0 uncached tokens
    // - 128 of 256 blocks (2048 tokens) in shared L3 (0 local) -> books 2048.0
    // - all 256 blocks (4096 tokens) in shared L3 (0 local) -> books 1024.0 (floor)
    let adm_text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "cache":{"filter":["healthy"],
                   "score":[{"prefix-affinity":{"weight":1.0}}],
                   "pick":"best"}},
        "admissions":{"l3_adm":{"enabled":true,
          "lines":[{"used":{"sent.uncached_tokens":1},"capacity":8192}],
          "queue_timeout_ms":1000,"queue_size":8,"retry_after_s":{"min":1,"max":2}}},
        "bindings":[{"match":{"model":"*"},"profile":"cache","admission":"l3_adm"}]}"#;
    let adm_doc: PolicySpec = serde_json::from_str(adm_text).expect("valid admission doc");
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .stating_priorities();
    let adm_applied = AppliedSpec::validate_in(&adm_doc, &catalog, &[]).expect("validates");
    let adm_engine = InProcess::new(adm_applied);
    let adm_index = Arc::new(ChainIndex::with_external_capacity(16, 1024));
    adm_engine
        .affinity
        .set_indexes(Arc::new(HandsExternal(Arc::clone(&adm_index))));
    let adm_engine = leaked(adm_engine);

    let single = make_pool("adm", 1);
    let single_list = PublishedList::new(Arc::clone(&single));
    let long_tokens: Vec<u32> = (0..4096).collect(); // 256 full blocks of 16 tokens
    let long_blocks = stored_blocks_for(&long_tokens, 0xABCD);
    let make_adm_req = || PlaceRequest {
        prompt: Prompt {
            tokens: Some(&long_tokens),
            ..Prompt::NONE
        },
        priority: -100,
        ..PlaceRequest::of(EXT_MODEL, WorkerLists::Single(single_list.lent()))
    };
    let line_used = || {
        let mut used = None;
        adm_engine.admission_lines(|line| {
            if line.admission == "l3_adm" && line.model == EXT_MODEL {
                used = Some(line.used);
            }
        });
        used.expect("l3_adm line reported")
    };

    // Cold 4096-token prompt books all 4096 uncached tokens on dispatch.
    {
        let mut placed_cold = adm_engine.place(&make_adm_req()).expect("cold placement");
        assert_eq!(placed_cold.overlap.blocks, 0);
        placed_cold.sent(Side::Single);
        assert_eq!(line_used(), 4096.0);
    }
    adm_engine.admitted_swept(Instant::now());
    assert_eq!(line_used(), 0.0);

    // Store 128 of 256 blocks (2048 tokens) in shared L3 -> books only 2048 uncached tokens.
    let ext_w = adm_index.intern_worker("http://ext-writer:8000").unwrap();
    adm_index
        .apply_external_stored(ext_w, &long_blocks[..128], None, None)
        .unwrap();
    {
        let mut placed_partial = adm_engine
            .place(&make_adm_req())
            .expect("partial L3 placement");
        assert_eq!(placed_partial.overlap.blocks, 128);
        placed_partial.sent(Side::Single);
        assert_eq!(line_used(), 2048.0);
    }
    adm_engine.admitted_swept(Instant::now());
    assert_eq!(line_used(), 0.0);

    // Store all 256 blocks in shared L3 -> books the 1024-token default remainder floor.
    adm_index.clear_external();
    adm_index
        .apply_external_stored(ext_w, &long_blocks, None, None)
        .unwrap();
    {
        let mut placed_warm = adm_engine
            .place(&make_adm_req())
            .expect("warm L3 placement");
        assert_eq!(placed_warm.overlap.blocks, 256);
        placed_warm.sent(Side::Single);
        assert_eq!(line_used(), 1024.0);
    }
    adm_engine.admitted_swept(Instant::now());
    assert_eq!(line_used(), 0.0);
}

#[test]
fn passive_lazy_invalidation_rules_single_and_shared_end_batch() {
    let index = Arc::new(ChainIndex::with_external_capacity(16, 1024));
    let engine = make_uncached_engine(Arc::clone(&index), false);
    let workers = make_pool("inv", 2);
    let list = PublishedList::new(Arc::clone(&workers));
    let tokens: Vec<u32> = (0..64).collect(); // 4 blocks of 16 tokens -> max_restorable = 3
    let blocks = stored_blocks_for(&tokens, 0x7777);
    let raw: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let remote = index.intern_worker("http://remote:8000").unwrap();

    let restore_all = || {
        index.clear_external();
        index
            .apply_external_stored(remote, &blocks, None, None)
            .unwrap();
        assert_eq!(index.external_depth(&raw, |&h| h), 4);
    };

    let place_single_guard = || {
        let req = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(EXT_MODEL, WorkerLists::Single(list.lent()))
        };
        let placement = engine.place(&req).expect("placement");
        assert_eq!(placement.profile, "warm");
        let worker = Arc::clone(&placement.worker);
        let (side, _) = placement.kept().sides();
        let placed = Placed::by_engine(worker, Some(Box::new(side)), None);
        let guard = placed.guard(None);
        let end = RequestEnd::of(&guard);
        assert!(end.reads_cached_tokens());
        (guard, end)
    };

    // 1. Block-aligned 100% hit: 64 prompt tokens, 48 cached tokens (3 blocks == verifiable_blocks)
    //    must trigger ZERO false invalidations.
    restore_all();
    {
        let (guard, end) = place_single_guard();
        end.note_cached_tokens(48);
        end.report(200, || true);
        drop(guard);
        drop(end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 4);
    assert_eq!(index.stats().external_invalidations, 0);

    // 2. Unreported cached_tokens (no `note_cached_tokens` call) must NOT invalidate.
    {
        let (guard, end) = place_single_guard();
        end.report(200, || true);
        drop(guard);
        drop(end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 4);

    // 3. Failed response (HTTP 500) must NOT invalidate even with `note_cached_tokens(0)`.
    {
        let (guard, end) = place_single_guard();
        end.note_cached_tokens(0);
        end.report(500, || true);
        drop(guard);
        drop(end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 4);

    // 4. Cancelled/abandoned response (dropped with no `report`) must NOT invalidate.
    {
        let (guard, end) = place_single_guard();
        end.note_cached_tokens(0);
        drop(guard);
        drop(end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 4);

    // 5. Partial silent eviction: backend reports 32 cached tokens (2 blocks < 3 verifiable) ->
    //    trims tail [2..4), leaving depth == 2.
    {
        let (guard, end) = place_single_guard();
        end.note_cached_tokens(32);
        end.report(200, || true);
        drop(guard);
        drop(end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 2);

    // 6. Full silent eviction: backend reports explicit 0 -> clears [0..4), leaving depth == 0,
    //    and immediate next request routes to "cold".
    restore_all();
    {
        let (guard, end) = place_single_guard();
        end.note_cached_tokens(0);
        end.report(200, || true);
        drop(guard);
        drop(end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 0);
    let cold_req = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(EXT_MODEL, WorkerLists::Single(list.lent()))
    };
    assert_eq!(engine.place(&cold_req).expect("cold").profile, "cold");

    // 7. `SharedEnd` batch (`n = 2`): choice 1 reports 48, choice 2 reports 16 -> minimum is 16
    //    (1 block < 3 verifiable), trimming [1..4) and leaving depth == 1.
    restore_all();
    {
        let (guard, end) = place_single_guard();
        let shared = SharedEnd::among(end);
        assert!(shared.reads_cached_tokens());
        let r1 = shared.reader();
        let r2 = shared.reader();
        r1.note_cached_tokens(48);
        let e1 = r1.take(false);
        e1.report(200, || true);
        r2.note_cached_tokens(16);
        let e2 = r2.take(false);
        e2.report(200, || true);
        drop(guard);
        drop(e1);
        drop(e2);
        drop(r1);
        drop(r2);
        drop(shared);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 1);
}

#[test]
fn passive_lazy_invalidation_works_on_pd_pair_prefill_or_decode_end() {
    let index = Arc::new(ChainIndex::with_external_capacity(16, 1024));
    let engine = make_uncached_engine(Arc::clone(&index), true);
    let prefills = make_pool("pd-p", 2);
    let decodes = make_pool("pd-d", 2);
    let prefill_list = PublishedList::new(Arc::clone(&prefills));
    let decode_list = PublishedList::new(Arc::clone(&decodes));
    let tokens: Vec<u32> = (0..64).collect();
    let blocks = stored_blocks_for(&tokens, 0x8888);
    let raw: Vec<u64> = blocks.iter().map(|b| b.content_hash.0).collect();
    let remote = index.intern_worker("http://remote-pd:8000").unwrap();

    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let place_pair = || {
        index.clear_external();
        index
            .apply_external_stored(remote, &blocks, None, None)
            .unwrap();
        let req = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                EXT_MODEL,
                WorkerLists::Pair(PairLists::of(
                    prefill_list.lent(),
                    decode_list.lent(),
                    &classes,
                    &Open,
                )),
            )
        };
        let placement = engine.place(&req).expect("pair placement");
        assert_eq!(placement.profile, "warm_p");
        let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("placed pair");
        let p_guard = pair.prefill.guard(None);
        let d_guard = pair.decode.guard(None);
        let p_end = RequestEnd::of(&p_guard);
        let d_end = RequestEnd::of(&d_guard);
        assert!(p_end.reads_cached_tokens());
        assert!(d_end.reads_cached_tokens());
        (p_guard, p_end, d_guard, d_end)
    };

    // Case A (HTTP PD): prefill leg reports cached_tokens = 0, decode leg reports none.
    {
        let (p_guard, p_end, d_guard, d_end) = place_pair();
        p_end.note_cached_tokens(0);
        p_end.report(200, || true);
        drop(p_guard);
        drop(p_end);
        d_end.report(200, || true);
        drop(d_guard);
        drop(d_end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 0);

    // Case B (gRPC PD): prefill leg reports none, decode leg carries prefill's cached_tokens = 32.
    {
        let (p_guard, p_end, d_guard, d_end) = place_pair();
        p_end.report(200, || true);
        drop(p_guard);
        drop(p_end);
        d_end.note_cached_tokens(32);
        d_end.report(200, || true);
        drop(d_guard);
        drop(d_end);
    }
    assert_eq!(index.external_depth(&raw, |&h| h), 2);
}

#[test]
fn placement_size_is_unchanged() {
    // `ExternalPrediction` lives inside `Named` behind `Encoders(Option<Box<Named>>)`,
    // adding zero bytes to `Placement<'static>`.
    let _ = size_of::<Placement<'static>>();
    // Guard against accidental inline growth past the existing 128-byte envelope.
    assert!(
        size_of::<Placement<'static>>() <= 128,
        "Placement grew unexpectedly: {} bytes",
        size_of::<Placement<'static>>()
    );
}
