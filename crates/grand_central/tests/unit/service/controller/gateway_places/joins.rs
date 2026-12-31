use std::{cell::Cell, ptr, sync::Weak};

use smg_worker::{registry::Generation, test_support::ready_worker};

use super::{
    super::{Hold, Join, Joins, Listed, Most, Named, JOINS},
    *,
};
use crate::{engine::Identity, service::controller::Controller, store::StoreSnapshot};

fn fleet(count: usize) -> (MemoryStore, Vec<WorkerId>) {
    let store = MemoryStore::new();
    let row = |n: usize| {
        let key = format!("http://worker-{n}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        store.upsert(facts).id()
    };
    let ids = (0..count).map(row).collect();
    (store, ids)
}

struct List {
    of: Arc<Members>,
    ids: Vec<(WorkerId, u32)>,
    reach: ListReach,
}

impl List {
    fn of(workers: &[WorkerId]) -> Self {
        let mut ids: Vec<(WorkerId, u32)> = workers.iter().copied().zip(0..).collect();
        ids.sort_unstable();
        Self {
            of: Arc::new(Members::of(Arc::new([]))),
            ids,
            reach: ListReach::new(workers.iter().map(|_| any(HTTP))),
        }
    }

    fn listed(&self) -> Listed<'_> {
        Listed {
            of: &self.of,
            ids: &self.ids,
        }
    }
}

fn fleet_with_ranks(count: usize, dp_size: u16) -> (MemoryStore, Vec<WorkerId>) {
    let store = MemoryStore::new();
    let stride = usize::from(dp_size.max(1));
    let row = |n: usize| {
        let key = format!("http://worker-{n}:8000");
        let engine = format!("http://engine-{}:8000", n / stride);
        let facts = WorkerFacts {
            key,
            engine,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_rank: (n % stride) as u16,
            dp_size: dp_size.max(1),
            ..WorkerFacts::default()
        };
        store.upsert(facts).id()
    };
    let ids = (0..count).map(row).collect();
    (store, ids)
}

#[test]
fn stalled_digest_caches_multi_rank_index_skips_exact_only_and_expires() {
    use rustc_hash::FxHashMap;

    use super::super::{StalledDigest, StalledTrack};
    use crate::{
        engine::{
            framework::HARD_CANDIDATE_READS,
            view::{Candidate, HardExclusions, MaskDigest, Phase, RequestFacts},
        },
        stages::StageRegistry,
    };

    let (store, ids) = fleet_with_ranks(64, 4);
    let list = List::of(&ids);
    let base = Instant::now();
    let short = base + Duration::from_secs(10);
    let long = base + Duration::from_secs(60);
    for (i, &id) in ids.iter().take(40).enumerate() {
        let until = if i % 4 == 0 { short } else { long };
        assert_eq!(
            store.gateway_veto_noted(ASKER, id, Some(until), Some(until), false, base),
            VetoWrite::Written
        );
    }
    let world = store.snapshot();
    let place_engines: Vec<u32> = (0..64_u32).map(|pos| pos / 4).collect();
    let fixed: Vec<Candidate> = (0..64_u32)
        .map(|pos| Candidate {
            id: ids[pos as usize],
            dp_rank: (pos % 4) as u16,
            position: pos,
            engine: place_engines[pos as usize],
            ..Candidate::default()
        })
        .collect();
    let mut buffers = GatewayPlaces::default();
    let mut table = Joins::default();

    let (Taken::Held(_), none) = buffers.taken_under_digest(
        &mut table,
        &list.reach,
        plain(ASKER),
        world.gateway_vetoes(ASKER),
        list.listed(),
        base,
        None,
    ) else {
        panic!("expected Held");
    };
    assert_eq!(none, None);
    assert_eq!(table.index_builds, 0);

    // First exact-rank-only retry against an ordinary cached join reads the expiry-ordered total
    // published with the veto run in O(log V) without building a `StalledIndex` or scanning vetoes.
    HARD_CANDIDATE_READS.with(|r| r.set(0));
    let (Taken::Held(held), Some(StalledDigest::Cached(total_key))) = buffers.taken_under_digest(
        &mut table,
        &list.reach,
        plain(ASKER),
        world.gateway_vetoes(ASKER),
        list.listed(),
        base,
        Some(StalledTrack::TotalOnly { fixed: &fixed }),
    ) else {
        panic!("expected cached join ref for TotalOnly");
    };
    let total_only = table
        .stalled_digest_excluding(
            total_key,
            &fixed,
            &place_engines,
            held.stalled,
            &[0],
            &[],
            base,
        )
        .expect("total digest");
    let first_retry_reads = HARD_CANDIDATE_READS.with(Cell::get);
    assert!(
        first_retry_reads <= 1,
        "first exact-rank retry must read at most |excluded_places| rows, read {first_retry_reads}"
    );
    let expected_all = MaskDigest::from_admitted(&fixed, held.stalled, HardExclusions::default());
    let expected = MaskDigest::from_admitted(
        &fixed,
        held.stalled,
        HardExclusions {
            places: &[0],
            ..HardExclusions::default()
        },
    );
    assert_eq!(total_only, expected);
    assert_eq!(
        table.index_builds, 0,
        "TotalOnly retry must read published expiry totals without building StalledIndex"
    );
    assert!(!table.has_by_engine_index(total_key));
    assert!(!table.has_places_index(total_key));

    // Warm exact-rank-only retry after expiry also avoids building `StalledIndex` and distinguishes
    // the exact expired worker identities.
    HARD_CANDIDATE_READS.with(|r| r.set(0));
    let (Taken::Held(held_after), Some(StalledDigest::Cached(total_key_after))) = buffers
        .taken_under_digest(
            &mut table,
            &list.reach,
            plain(ASKER),
            world.gateway_vetoes(ASKER),
            list.listed(),
            short + Duration::from_secs(1),
            Some(StalledTrack::TotalOnly { fixed: &fixed }),
        )
    else {
        panic!("expected cached join ref after expiry");
    };
    let total_after = table
        .stalled_digest_excluding(
            total_key_after,
            &fixed,
            &place_engines,
            held_after.stalled,
            &[1],
            &[],
            short + Duration::from_secs(1),
        )
        .expect("expired total digest");
    let expiry_retry_reads = HARD_CANDIDATE_READS.with(Cell::get);
    assert!(expiry_retry_reads <= 1);
    let expected_after = MaskDigest::from_admitted(
        &fixed,
        held_after.stalled,
        HardExclusions {
            places: &[1],
            ..HardExclusions::default()
        },
    );
    assert_eq!(total_after, expected_after);
    assert_eq!(table.index_builds, 0);
    assert!(!table.has_by_engine_index(total_key_after));
    assert!(!table.has_places_index(total_key_after));

    // A replacement veto update publishes new expiry-ordered totals outside the decision path, so
    // the very first retry after the veto update stays bounded with zero `StalledIndex` builds.
    assert_eq!(
        store.gateway_veto_noted(ASKER, ids[41], Some(long), Some(long), false, base),
        VetoWrite::Written
    );
    let world_updated = store.snapshot();
    HARD_CANDIDATE_READS.with(|r| r.set(0));
    let (Taken::Held(held_upd), Some(StalledDigest::Cached(upd_key))) = buffers.taken_under_digest(
        &mut table,
        &list.reach,
        plain(ASKER),
        world_updated.gateway_vetoes(ASKER),
        list.listed(),
        base,
        Some(StalledTrack::TotalOnly { fixed: &fixed }),
    ) else {
        panic!("expected cached join ref after veto update");
    };
    let upd_digest = table
        .stalled_digest_excluding(
            upd_key,
            &fixed,
            &place_engines,
            held_upd.stalled,
            &[41],
            &[],
            base,
        )
        .expect("updated total digest");
    assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 1);
    assert_eq!(table.index_builds, 0);
    let expected_upd = MaskDigest::from_admitted(
        &fixed,
        held_upd.stalled,
        HardExclusions {
            places: &[41],
            ..HardExclusions::default()
        },
    );
    assert_eq!(upd_digest, expected_upd);

    // Single-rank `TotalOnly` retry with non-empty `excluded_engines` containing a stalled place.
    {
        let (sr_store, sr_ids) = fleet(16);
        let sr_list = List::of(&sr_ids);
        let sr_fixed: Vec<Candidate> = (0..16_u32)
            .map(|pos| Candidate {
                id: sr_ids[pos as usize],
                position: pos,
                engine: pos,
                ..Candidate::default()
            })
            .collect();
        for &id in sr_ids.iter().take(6) {
            assert_eq!(
                sr_store.gateway_veto_noted(ASKER, id, Some(long), Some(long), false, base),
                VetoWrite::Written
            );
        }
        let sr_world = sr_store.snapshot();
        let mut sr_table = Joins::default();
        let mut sr_buf = GatewayPlaces::default();
        let (Taken::Held(sr_held), Some(StalledDigest::Cached(sr_key))) = sr_buf
            .taken_under_digest(
                &mut sr_table,
                &sr_list.reach,
                plain(ASKER),
                sr_world.gateway_vetoes(ASKER),
                sr_list.listed(),
                base,
                Some(StalledTrack::TotalOnly { fixed: &sr_fixed }),
            )
        else {
            panic!("expected single-rank cached join ref");
        };
        let sr_got = sr_table
            .stalled_digest_excluding(sr_key, &sr_fixed, &[], sr_held.stalled, &[1], &[2, 9], base)
            .expect("single-rank digest");
        let sr_want = MaskDigest::from_admitted(
            &sr_fixed,
            sr_held.stalled,
            HardExclusions {
                places: &[1],
                engines: &[2, 9],
                ..HardExclusions::default()
            },
        );
        assert_eq!(sr_got, sr_want);
        assert_eq!(sr_table.index_builds, 0);
    }

    // Rewind clock cleanly before exercising multi-rank ByEngine queries from `base`.
    let mut table = Joins::default();

    let check_cached =
        |table: &mut Joins, now: Instant, excl_places: &[u32], excl_engines: &[u32]| {
            let mut buffers = GatewayPlaces::default();
            let mut unused_map = FxHashMap::default();
            let (Taken::Held(held), Some(StalledDigest::Cached(key))) = buffers.taken_under_digest(
                table,
                &list.reach,
                plain(ASKER),
                world.gateway_vetoes(ASKER),
                list.listed(),
                now,
                Some(StalledTrack::ByEngine {
                    fixed: &fixed,
                    place_engines: &place_engines,
                    by_engine: &mut unused_map,
                    places_by_engine: None,
                }),
            ) else {
                panic!("expected cached join ref");
            };
            assert!(
                unused_map.is_empty(),
                "cached join must not rebuild per-request map"
            );
            let got = table
                .stalled_digest_excluding(
                    key,
                    &fixed,
                    &place_engines,
                    held.stalled,
                    excl_places,
                    excl_engines,
                    now,
                )
                .expect("digest");
            assert!(
                !table.has_places_index(key),
                "digest-only retries must not build per-engine position trees"
            );
            let want = MaskDigest::from_admitted(
                &fixed,
                held.stalled,
                HardExclusions {
                    places: excl_places,
                    engines: excl_engines,
                    ..HardExclusions::default()
                },
            );
            assert_eq!(got, want);
        };
    check_cached(&mut table, base, &[], &[0]);
    check_cached(&mut table, base, &[0, 1, 4, 5, 12, 45], &[0, 3]);
    assert_eq!(table.index_builds, 1);
    check_cached(
        &mut table,
        short + Duration::from_secs(1),
        &[0, 1, 4, 5, 12],
        &[0, 3],
    );
    assert_eq!(table.index_builds, 1, "expiration must not rebuild index");
    check_cached(&mut table, base, &[0, 1, 4, 5, 12], &[0, 3]);
    assert_eq!(table.index_builds, 2, "backward clock must rebuild index");

    let mut uncached_by_engine = FxHashMap::default();
    let standing = world.gateway_vetoes(ASKER).standing_among(&list.ids, base);
    let (Taken::Held(_), Some(StalledDigest::Inline(uncached))) = buffers.taken_digest(
        &list.reach,
        plain(ASKER),
        standing,
        Some(StalledTrack::ByEngine {
            fixed: &fixed,
            place_engines: &place_engines,
            by_engine: &mut uncached_by_engine,
            places_by_engine: None,
        }),
    ) else {
        panic!("expected inline uncached digest");
    };
    assert_eq!(uncached, expected_all);
    assert!(uncached_by_engine.contains_key(&0));

    // Ascending expiry of one DP engine's stalled slots keeps digest-only paths free of position
    // trees and updates `PlaceSet` incrementally in O(log K) without index rebuilds.
    {
        const DP_RANKS: usize = 256;
        let (dp_store, dp_ids) = fleet_with_ranks(DP_RANKS, DP_RANKS as u16);
        let dp_list = List::of(&dp_ids);
        let dp_fixed: Vec<Candidate> = dp_ids
            .iter()
            .enumerate()
            .map(|(pos, &id)| Candidate {
                id,
                position: pos as u32,
                engine: 0,
                dp_rank: pos as u16,
                ..Candidate::default()
            })
            .collect();
        let dp_place_engines = vec![0u32; DP_RANKS];
        let dp_base = Instant::now();
        for (i, &id) in dp_ids.iter().enumerate() {
            let until = dp_base + Duration::from_millis((i as u64 + 1) * 10);
            assert_eq!(
                dp_store.gateway_veto_noted(ASKER, id, Some(until), Some(until), false, dp_base),
                VetoWrite::Written
            );
        }
        let dp_world = dp_store.snapshot();
        let mut dp_table = Joins::default();
        let mut dp_buf = GatewayPlaces::default();
        let mut scratch = FxHashMap::default();
        let (Taken::Held(dp_held), Some(StalledDigest::Cached(dp_key))) = dp_buf
            .taken_under_digest(
                &mut dp_table,
                &dp_list.reach,
                plain(ASKER),
                dp_world.gateway_vetoes(ASKER),
                dp_list.listed(),
                dp_base,
                Some(StalledTrack::ByEngine {
                    fixed: &dp_fixed,
                    place_engines: &dp_place_engines,
                    by_engine: &mut scratch,
                    places_by_engine: None,
                }),
            )
        else {
            panic!("expected cached dp join ref");
        };
        for step in 0..64u64 {
            let t = dp_base + Duration::from_millis((step + 1) * 10);
            let d = dp_table
                .stalled_digest_excluding(
                    dp_key,
                    &dp_fixed,
                    &dp_place_engines,
                    dp_held.stalled,
                    &[],
                    &[],
                    t,
                )
                .expect("digest");
            assert_eq!(d.count as usize, DP_RANKS - (step as usize + 1));
            assert!(!dp_table.has_places_index(dp_key));
        }
        let t_init = dp_base + Duration::from_millis(640);
        let init_map = dp_table
            .stalled_engine_places(dp_key, &dp_fixed, &dp_place_engines, t_init)
            .expect("places index");
        assert_eq!(init_map.get(&0).expect("eng 0").len(), DP_RANKS - 64);
        assert!(dp_table.has_places_index(dp_key));
        for step in 64..(DP_RANKS as u64 - 1) {
            let t = dp_base + Duration::from_millis((step + 1) * 10);
            let map = dp_table
                .stalled_engine_places(dp_key, &dp_fixed, &dp_place_engines, t)
                .expect("places index");
            let set = map.get(&0).expect("eng 0 still has active rank 255");
            let remaining = DP_RANKS - (step as usize + 1);
            assert_eq!(set.len(), remaining);
            assert_eq!(set.count_le(step as u32), 0);
            assert_eq!(set.count_le((DP_RANKS - 1) as u32), remaining);
        }
        assert_eq!(dp_table.index_builds, 1);
    }

    let validate = |name: &str| {
        let mut doc = PolicySpec::preset(name).expect("preset");
        doc.generation = 1;
        AppliedSpec::validate(&doc).expect("valid")
    };
    assert!(!validate("power_of_two")
        .engine()
        .needs_hard_retry_digest_for(MODEL, Phase::Single, RequestFacts::default, |_| 0,));
    assert!(validate("round_robin")
        .engine()
        .needs_hard_retry_digest_for(MODEL, Phase::Single, RequestFacts::default, |_| 0,));
    let no_healthy: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["not-tried"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid no-healthy spec");
    assert!(!AppliedSpec::validate(&no_healthy)
        .expect("valid")
        .engine()
        .needs_hard_retry_digest_for(MODEL, Phase::Single, RequestFacts::default, |_| 0));

    // A power-of-two binding with `override: allowed` beside an unused round-robin profile does
    // not need the digest on its base deciding engine (overrides swap to a named document first).
    let mixed: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
            "p2c":{"filter":["healthy"],"score":["least-requests"],"pick":"power-of-two"},
            "rr":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[{"match":{"model":"*"},"profile":"p2c","override":"allowed"}]}"#,
    )
    .expect("valid mixed override spec");
    let catalog = StageRegistry::builtin().naming_profiles();
    assert!(!AppliedSpec::validate_in(&mixed, &catalog, &[])
        .expect("valid")
        .engine()
        .needs_hard_retry_digest_for(MODEL, Phase::Single, RequestFacts::default, |_| 0));

    // Conditional request-matched bindings evaluate only the matched binding, not every taker.
    let conditional: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
            "p2c":{"filter":["healthy"],"score":["least-requests"],"pick":"power-of-two"},
            "rr":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":100}},"profile":"rr"},
            {"match":{"model":"*"},"profile":"p2c"}
        ]}"#,
    )
    .expect("valid conditional spec");
    let cond_spec = AppliedSpec::validate(&conditional).expect("valid");
    let cond_engine = cond_spec.engine();
    assert_eq!(cond_engine.binding_position(MODEL, Phase::Single), None);
    assert!(cond_engine.matches_requests());
    let rr_facts = RequestFacts {
        model: MODEL,
        prompt_tokens: 100,
        ..RequestFacts::default()
    };
    let p2c_facts = RequestFacts {
        model: MODEL,
        prompt_tokens: 10,
        ..RequestFacts::default()
    };
    assert!(cond_engine.needs_hard_retry_digest_for(MODEL, Phase::Single, || rr_facts, |_| 0));
    assert!(!cond_engine.needs_hard_retry_digest_for(MODEL, Phase::Single, || p2c_facts, |_| 0));

    // Single conditional `uncached_tokens` binding (no fallback) still calls `estimate` when its
    // profile needs a digest, and skips `estimate` when it does not.
    let served = Controller::served_catalog(StageRegistry::builtin());
    let single_rr: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"max_block_hashes":512},
        "profiles":{"rr":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*","uncached_tokens":{"min":6144}},"profile":"rr"}]}"#,
    )
    .expect("valid single conditional rr spec");
    let single_rr_engine = AppliedSpec::validate_in(&single_rr, &served, &[]).expect("valid");
    let long = RequestFacts {
        model: MODEL,
        prompt_tokens: 8192,
        ..RequestFacts::default()
    };
    let calls = Cell::new(0_usize);
    assert!(!single_rr_engine.engine().needs_hard_retry_digest_for(
        MODEL,
        Phase::Single,
        || long,
        |_| {
            calls.set(calls.get() + 1);
            4096
        },
    ));
    assert_eq!(calls.get(), 1);
    assert!(single_rr_engine.engine().needs_hard_retry_digest_for(
        MODEL,
        Phase::Single,
        || long,
        |_| {
            calls.set(calls.get() + 1);
            1000
        },
    ));
    assert_eq!(calls.get(), 2);

    let single_p2c: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"max_block_hashes":512},
        "profiles":{"p2c":{"filter":["healthy"],"score":["least-requests"],"pick":"power-of-two"}},
        "bindings":[{"match":{"model":"*","uncached_tokens":{"min":6144}},"profile":"p2c"}]}"#,
    )
    .expect("valid single conditional p2c spec");
    assert!(!AppliedSpec::validate_in(&single_p2c, &served, &[])
        .expect("valid")
        .engine()
        .needs_hard_retry_digest_for(
            MODEL,
            Phase::Single,
            || long,
            |_| {
                panic!("estimate must not run when no candidate binding needs a digest");
            }
        ));

    // An untaken round-robin canary on a power-of-two binding does not request a digest.
    let canary_spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "tenants":{"acme":{}},
        "profiles":{
            "p2c":{"filter":["healthy"],"score":["least-requests"],"pick":"power-of-two"},
            "rr":{"filter":["healthy"],"pick":"round-robin"}
        },
        "bindings":[{"match":{"model":"*"},"profile":"p2c",
            "canary":{"profile":"rr","tenants":["acme"]}}]}"#,
    )
    .expect("valid canary spec");
    let canary_applied = AppliedSpec::validate_in(&canary_spec, &served, &[]).expect("valid");
    let other = RequestFacts {
        model: MODEL,
        tenant: Identity::plain("other"),
        ..RequestFacts::default()
    };
    let acme = RequestFacts {
        model: MODEL,
        tenant: Identity::plain("acme"),
        ..RequestFacts::default()
    };
    assert!(!canary_applied.engine().needs_hard_retry_digest_for(
        MODEL,
        Phase::Single,
        || other,
        |_| 0
    ));
    assert!(canary_applied.engine().needs_hard_retry_digest_for(
        MODEL,
        Phase::Single,
        || acme,
        |_| 0
    ));

    // Lazy tracking does not invoke `make_track` when reach projection empties the pool.
    let empty_ask = Asking {
        gateway: ASKER,
        wires: None,
        subset: Some(0),
    };
    let (proj, digest) = buffers.taken_under_digest_with(
        &mut table,
        &list.reach,
        empty_ask,
        world.gateway_vetoes(ASKER),
        list.listed(),
        base,
        None,
        || panic!("make_track must not run when reach projection empties candidates"),
    );
    assert!(matches!(proj, Taken::Emptied(_)));
    assert_eq!(digest, None);
}

fn asked(
    table: &mut Joins,
    world: &StoreSnapshot,
    gateway: GatewayId,
    list: &List,
    now: Instant,
) -> Answer {
    let vetoes = world.gateway_vetoes(gateway);
    let asking = plain(gateway);
    let read: Answer = GatewayPlaces::default()
        .taken_under(table, &list.reach, asking, vetoes, list.listed(), now)
        .into();
    let standing = vetoes.standing_among(&list.ids, now);
    let joined: Answer = GatewayPlaces::default()
        .taken(&list.reach, asking, standing)
        .into();
    assert_eq!(read, joined, "the table answers as the join does");
    counts_hold(table);
    read
}

fn counts_hold(table: &Joins) {
    let kept: usize = table.joins.values().map(|join| join.kept.len()).sum();
    let runs: usize = table.runs.values().map(|hold| hold.run.len()).sum();
    assert_eq!(table.vetoes, runs + kept, "the vetoes");
    let counted: u32 = table.runs.values().map(|hold| hold.joins).sum();
    assert_eq!(u32::try_from(table.joins.len()), Ok(counted), "the joins");
    let Most(most_joins, most_vetoes) = table.most;
    assert!(table.joins.len() <= most_joins && table.vetoes <= most_vetoes);
    if table.joins.len() <= 64 {
        names_hold(table);
    }
}

fn names_hold(table: &Joins) {
    let mut names = table.names.clone();
    names.sort_unstable();
    let mut joins: Vec<Named> = table.joins.keys().copied().collect();
    joins.sort_unstable();
    assert_eq!(names, joins, "the names");
    for (run, hold) in &table.runs {
        let under = table.joins.values().filter(|join| join.run == *run);
        assert_eq!(u32::try_from(under.count()), Ok(hold.joins), "its joins");
        assert!(hold.joins > 0, "a run with no join is not held");
    }
}

#[test]
fn a_join_is_made_once_and_read_at_each_decisions_instant() {
    let (store, ids) = fleet(6);
    let t0 = Instant::now();
    let at = |seconds: u64| t0 + Duration::from_secs(seconds);
    store.gateway_veto(ASKER, ids[1], Some(at(60)));
    store.gateway_veto(ASKER, ids[4], Some(at(60)));
    let first = List::of(&ids[..4]);
    let second = List::of(&[ids[4], ids[5], ids[1]]);
    let mut table = Joins::default();
    let world = store.snapshot();
    assert_eq!(
        asked(&mut table, &world, ASKER, &first, t0),
        held(None, &[1], &[1])
    );
    assert_eq!(table.made, 1);
    asked(&mut table, &world, ASKER, &first, t0);
    assert_eq!(table.made, 1, "the second decision reads the join");
    assert_eq!(
        asked(&mut table, &world, ASKER, &second, t0),
        held(None, &[0, 2], &[0, 2])
    );
    asked(&mut table, &world, ASKER, &first, t0);
    assert_eq!(table.made, 2);
    assert_eq!(asked(&mut table, &world, ASKER, &first, at(61)), whole());
    assert_eq!(asked(&mut table, &world, ASKER, &second, at(61)), whole());
    assert_eq!(table.made, 2);
    let written = store.gateway_veto_noted(ASKER, ids[2], Some(at(60)), Some(at(10)), false, t0);
    assert_eq!(written, VetoWrite::Written);
    let world = store.snapshot();
    assert_eq!(
        asked(&mut table, &world, ASKER, &first, t0),
        held(None, &[1, 2], &[1, 2])
    );
    assert_eq!(table.made, 3, "a new run is joined again");
    assert_eq!(
        asked(&mut table, &world, ASKER, &first, at(11)),
        held(None, &[1, 2], &[1])
    );
    assert_eq!(table.made, 3);
    assert_eq!(asked(&mut table, &world, OTHER, &first, t0), whole());
    assert_eq!((table.made, table.runs.len()), (3, 2));
}

#[test]
fn a_script_of_writes_is_answered_as_the_join_answers_it() {
    let (store, ids) = fleet(12);
    let t0 = Instant::now();
    let at = |seconds: u64| t0 + Duration::from_secs(seconds);
    let gateways = [ASKER, OTHER, GatewayId(3)];
    let lists = [
        List::of(&ids[..5]),
        List::of(&ids[4..9]),
        List::of(&[ids[11], ids[0], ids[7], ids[9]]),
    ];
    let mut table = Joins::default();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut draw = |under: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((state >> 33) % under).expect("a small draw")
    };
    let mut asks = 0_u64;
    for _ in 0..200 {
        let (gateway, worker) = (gateways[draw(3)], ids[draw(12)]);
        let until = [None, Some(at(30)), Some(at(60))][draw(3)];
        let hold = [None, Some(at(10)), until][draw(3)];
        store.gateway_veto_noted(gateway, worker, until, hold, false, t0);
        let world = store.snapshot();
        for _ in 0..4 {
            let (gateway, list) = (gateways[draw(3)], &lists[draw(3)]);
            let now = at([0, 20, 40, 70][draw(4)]);
            asked(&mut table, &world, gateway, list, now);
            asks += 1;
        }
    }
    let made = table.made;
    assert!(made > 0 && made < asks, "{made} joins for {asks} asks");
}

#[test]
fn a_decision_under_an_older_world_is_answered_by_its_own_run() {
    let (store, ids) = fleet(3);
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let list = List::of(&ids);
    store.gateway_veto(ASKER, ids[2], until);
    store.gateway_veto(ASKER, ids[0], until);
    let older = store.snapshot();
    store.gateway_veto(ASKER, ids[0], None);
    store.gateway_veto(ASKER, ids[1], until);
    let newer = store.snapshot();
    let mut table = Joins::default();
    for (world, place) in [(&newer, 1), (&older, 0), (&newer, 1), (&newer, 1)] {
        assert_eq!(
            asked(&mut table, world, ASKER, &list, t0),
            held(None, &[place, 2], &[place, 2])
        );
    }
    assert_eq!(table.made, 3, "each change of run is joined again");
    assert_eq!((table.joins.len(), table.runs.len()), (1, 1));
}

/// A worker can join after the decision takes its world but before it borrows the registry list.
#[test]
fn a_list_of_a_later_membership_is_read_under_the_decisions_own_run() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let row = |n: u32| {
        let key = format!("http://worker-{n}:8000");
        let stated = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: HTTP,
            ..WorkerFacts::default()
        };
        let written = objects.upsert(&store, stated, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    let engine = engine("round_robin");
    let lent = || {
        let generation = objects.registry().model_generation(MODEL);
        let generation = generation.expect("a generation");
        let list = objects.lent(&generation, Role::Single);
        let members = engine.members_of(list);
        let records = members.records(engine.standing_spec(), engine.clock());
        let reach = objects.reach(&generation, Role::Single);
        let list = List {
            ids: records.by_id().to_vec(),
            reach: reach.clone(),
            of: Arc::clone(&generation),
        };
        (list, records.ids().to_vec())
    };
    let stalled = |listed: &[WorkerId], vetoed: &[WorkerId]| -> Vec<u32> {
        let places = (0_u32..).zip(listed);
        let stalled = places.filter(|(_, id)| vetoed.contains(id));
        stalled.map(|(place, _)| place).collect()
    };
    let (first, second) = (row(0), row(1));
    store.gateway_veto(ASKER, first, until);
    store.gateway_veto(ASKER, second, until);
    let older = store.snapshot();
    let (before, listed_before) = lent();
    let third = row(2);
    store.gateway_veto(ASKER, third, until);
    let newer = store.snapshot();
    let (after, listed_after) = lent();
    assert_eq!(listed_after.len(), listed_before.len() + 1, "the joiner");
    assert!(!Arc::ptr_eq(&before.of, &after.of), "another generation");
    let mut table = Joins::default();
    let all = stalled(&listed_after, &[first, second, third]);
    assert_eq!(all.len(), 3);
    assert_eq!(
        asked(&mut table, &newer, ASKER, &after, t0),
        held(None, &all, &all)
    );
    let two = stalled(&listed_after, &[first, second]);
    assert_eq!(
        asked(&mut table, &older, ASKER, &after, t0),
        held(None, &two, &two)
    );
    let two = stalled(&listed_before, &[first, second]);
    assert_eq!(
        asked(&mut table, &newer, ASKER, &before, t0),
        held(None, &two, &two)
    );
    assert_eq!((table.made, two.len()), (3, 2));
}

/// The ID buffer address can recur. The join's weak reference reserves the generation's
/// address for comparison without keeping its workers alive.
#[test]
fn an_address_given_again_is_another_list() {
    let (store, ids) = fleet(5);
    let t0 = Instant::now();
    for id in [ids[0], ids[4]] {
        store.gateway_veto(ASKER, id, Some(t0 + Duration::from_secs(60)));
    }
    let world = store.snapshot();
    let mut table = Joins::default();
    let mut list = List::of(&[ids[0], ids[1]]);
    let address = list.ids.as_ptr();
    assert_eq!(
        asked(&mut table, &world, ASKER, &list, t0),
        held(None, &[0], &[0])
    );
    for (id, place) in &mut list.ids {
        if *place < 2 {
            *id = ids[2 + *place as usize];
        }
    }
    list.ids.sort_unstable();
    assert_eq!(list.ids.as_ptr(), address, "the same address");
    list.of = Arc::new(Members::of(Arc::new([])));
    assert_eq!(asked(&mut table, &world, ASKER, &list, t0), whole());
    assert_eq!(table.made, 2, "joined again");
    assert_eq!(table.joins.len(), 1, "in the place of the list that fell");
    let fallen = Arc::as_ptr(&list.of);
    drop(list);
    let later: Vec<Arc<Members>> = (0..64)
        .map(|_| Arc::new(Members::of(Arc::new([]))))
        .collect();
    let given_again = later.iter().any(|made| ptr::eq(Arc::as_ptr(made), fallen));
    assert!(!given_again, "the table's hold keeps the address");
}

/// Empty lists for one gateway share an ID buffer address, so their joins would collide.
#[test]
fn a_list_with_no_worker_reads_no_table() {
    let (store, ids) = fleet(2);
    let t0 = Instant::now();
    store.gateway_veto(ASKER, ids[0], Some(t0 + Duration::from_secs(60)));
    let world = store.snapshot();
    let (first, second) = (List::of(&[]), List::of(&[]));
    assert_eq!(first.ids.as_ptr(), second.ids.as_ptr(), "one address");
    let mut table = Joins::default();
    for list in [&first, &second, &first] {
        asked(&mut table, &world, ASKER, list, t0);
    }
    assert_eq!((table.made, table.joins.len()), (0, 0));
}

#[test]
fn a_dropped_generation_keeps_no_worker_alive_through_the_table() {
    let (store, ids) = fleet(2);
    let t0 = Instant::now();
    for id in &ids {
        store.gateway_veto(ASKER, *id, Some(t0 + Duration::from_secs(60)));
    }
    let world = store.snapshot();
    let worker = ready_worker("http://worker-0:8000", MODEL);
    let mut list = List::of(&ids[..1]);
    list.of = Arc::new(Members::of(Arc::new([Arc::clone(&worker)])));
    let mut table = Joins::default();
    asked(&mut table, &world, ASKER, &list, t0);
    assert_eq!(Arc::strong_count(&worker), 2, "the generation holds it");
    let generation: Weak<Members> = Arc::downgrade(&list.of);
    drop(list);
    assert_eq!(table.joins.len(), 1, "the join stands");
    assert_eq!(Arc::strong_count(&worker), 1, "and holds no worker");
    assert!(generation.upgrade().is_none());
}

#[test]
fn a_veto_that_ends_leaves_the_other_gateways_runs_and_joins_as_they_stood() {
    let (store, ids) = fleet(4);
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let ended = t0 + Duration::from_millis(1);
    let third = GatewayId(3);
    store.gateway_veto(ASKER, ids[0], Some(ended));
    store.gateway_veto(OTHER, ids[1], until);
    store.gateway_veto(third, ids[2], until);
    store.gateway_veto(third, ids[0], until);
    let list = List::of(&ids[..3]);
    let mut table = Joins::default();
    let before = store.snapshot();
    assert_eq!(
        asked(&mut table, &before, OTHER, &list, t0),
        held(None, &[1], &[1])
    );
    assert_eq!(
        asked(&mut table, &before, third, &list, t0),
        held(None, &[0, 2], &[0, 2])
    );
    let made = table.made;
    while Instant::now() <= ended {
        std::thread::yield_now();
    }
    let revision = store.row(ids[3]).expect("the row").revision;
    store.remove(ids[3], revision).expect("removed");
    let after = store.snapshot();
    assert!(after.gateway_vetoes(ASKER).is_none(), "the ended veto left");
    for gateway in [OTHER, third] {
        let (was, is) = (
            before.gateway_vetoes(gateway),
            after.gateway_vetoes(gateway),
        );
        assert_eq!(was.address(), is.address(), "the same run");
        asked(&mut table, &after, gateway, &list, t0);
    }
    assert_eq!(table.made, made, "read, not made again");
}

/// Evicting the next join in rotation could turn every lookup one past capacity into a miss.
#[test]
fn at_its_bound_the_table_reads_every_join_and_one_more_lets_one_go() {
    let (store, ids) = fleet(3);
    let t0 = Instant::now();
    for id in [ids[0], ids[2]] {
        store.gateway_veto(ASKER, id, Some(t0 + Duration::from_secs(60)));
    }
    let world = store.snapshot();
    let lists: Vec<List> = (0..=JOINS).map(|n| List::of(&ids[..1 + n % 2])).collect();
    let (within, past) = lists.split_at(JOINS);
    let mut table = Joins::default();
    let joins = u64::try_from(JOINS).expect("the bound");
    for round in 0..2 {
        for list in within {
            asked(&mut table, &world, ASKER, list, t0);
        }
        assert_eq!(table.made, joins, "round {round}");
    }
    assert_eq!(table.joins.len(), JOINS);
    for _ in 0..2 {
        assert_eq!(
            asked(&mut table, &world, ASKER, &past[0], t0),
            held(None, &[0], &[0])
        );
        assert_eq!((table.made, table.joins.len()), (joins + 1, JOINS));
    }
    for _ in 0..3 {
        let made = table.made;
        for list in &lists {
            asked(&mut table, &world, ASKER, list, t0);
        }
        let again = table.made - made;
        assert!((1..64).contains(&again), "{again} joins in a round");
        assert_eq!(table.joins.len(), JOINS);
    }
    names_hold(&table);
}

#[test]
fn past_its_vetoes_the_table_lets_a_join_go_or_keeps_none() {
    let (store, ids) = fleet(12);
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    let (third, fourth, wide) = (GatewayId(3), GatewayId(4), GatewayId(5));
    for (gateway, vetoes) in [(ASKER, 3), (OTHER, 3), (third, 3), (fourth, 4), (wide, 9)] {
        for id in &ids[..vetoes] {
            store.gateway_veto(gateway, *id, until);
        }
    }
    let world = store.snapshot();
    let (vetoed, free) = (List::of(&ids[..3]), List::of(&ids[9..]));
    let four = List::of(&ids[..4]);
    let all = held(None, &[0, 1, 2], &[0, 1, 2]);
    let mut table = Joins {
        most: Most(64, 8),
        ..Joins::default()
    };
    let counts = |table: &Joins| (table.joins.len(), table.vetoes);
    assert_eq!(asked(&mut table, &world, ASKER, &vetoed, t0), all);
    assert_eq!(counts(&table), (1, 6));
    assert_eq!(asked(&mut table, &world, OTHER, &free, t0), whole());
    assert_eq!(counts(&table), (1, 3));
    assert_eq!(table.runs.len(), 1);
    assert_eq!(asked(&mut table, &world, third, &free, t0), whole());
    assert_eq!(counts(&table), (2, 6));
    let made = table.made;
    asked(&mut table, &world, OTHER, &free, t0);
    asked(&mut table, &world, third, &free, t0);
    assert_eq!(table.made, made);
    // At most one eviction per ask means this join needs two asks to fit.
    let every = held(None, &[0, 1, 2, 3], &[0, 1, 2, 3]);
    assert_eq!(asked(&mut table, &world, fourth, &four, t0), every);
    assert_eq!(counts(&table), (1, 3));
    assert_eq!(asked(&mut table, &world, fourth, &four, t0), every);
    assert_eq!(counts(&table), (1, 8));
    assert_eq!(table.made, made + 2);
    asked(&mut table, &world, fourth, &four, t0);
    assert_eq!(table.made, made + 2, "and read from there on");
    for _ in 0..2 {
        assert_eq!(asked(&mut table, &world, wide, &vetoed, t0), all);
    }
    assert_eq!(table.made, made + 4);
    assert_eq!(counts(&table), (0, 0));
}

#[test]
fn a_new_run_takes_the_place_of_the_old_under_each_name() {
    let (store, ids) = fleet(6);
    let t0 = Instant::now();
    let at = |seconds: u64| Some(t0 + Duration::from_secs(seconds));
    let lists = [
        List::of(&ids[..2]),
        List::of(&ids[2..4]),
        List::of(&ids[..4]),
    ];
    for id in &ids[..5] {
        store.gateway_veto(ASKER, *id, at(60));
    }
    let mut table = Joins::default();
    let mut made = 0;
    for round in 0..4_u64 {
        store.gateway_veto(ASKER, ids[4], at(120 + round));
        let world = store.snapshot();
        for _ in 0..2 {
            for list in &lists {
                asked(&mut table, &world, ASKER, list, t0);
            }
        }
        made += 3;
        assert_eq!(table.made, made, "round {round}");
        assert_eq!((table.runs.len(), table.vetoes), (1, 5 + 2 + 2 + 4));
        assert_eq!(table.joins.len(), 3);
    }
    store.gateway_veto(ASKER, ids[5], at(60));
    let world = store.snapshot();
    asked(&mut table, &world, ASKER, &lists[0], t0);
    assert_eq!((table.made, table.joins.len()), (made + 1, 3));
    assert_eq!((table.runs.len(), table.vetoes), (2, 5 + 6 + 2 + 2 + 4));
    for list in &lists {
        asked(&mut table, &world, ASKER, list, t0);
    }
    assert_eq!((table.made, table.joins.len()), (made + 3, 3));
    assert_eq!((table.runs.len(), table.vetoes), (1, 6 + 2 + 2 + 4));
}

#[test]
fn an_entry_and_a_fallen_generation_weigh_what_the_bound_states() {
    let (hold, join) = (size_of::<(usize, Hold)>(), size_of::<(Named, Join)>());
    assert!(hold <= 40 && join <= 48, "{hold} and {join}");
    let entries = 2 * JOINS * (hold + 1 + join + 1) + JOINS * size_of::<Named>();
    assert!(entries < 1 << 20, "the entries: {entries}");
    let fallen = JOINS * (2 * size_of::<usize>() + size_of::<Members>());
    let bound = (3 << 20) + (64 << 10);
    assert!(fallen <= bound, "the fallen generations: {fallen}");
}

#[test]
fn warm_mixed_wire_veto_join_skips_per_request_reach_takes() {
    let (store, ids) = fleet(4);
    let t0 = Instant::now();
    let at = |seconds: u64| t0 + Duration::from_secs(seconds);
    assert_eq!(
        store.gateway_veto_noted(ASKER, ids[0], Some(at(60)), Some(at(10)), false, t0),
        VetoWrite::Written
    );
    assert_eq!(
        store.gateway_veto_noted(ASKER, ids[1], Some(at(60)), None, false, t0),
        VetoWrite::Written
    );
    assert_eq!(
        store.gateway_veto_noted(ASKER, ids[2], Some(at(30)), None, false, t0),
        VetoWrite::Written
    );
    assert_eq!(
        store.gateway_veto_noted(ASKER, ids[3], Some(at(60)), Some(at(60)), false, t0),
        VetoWrite::Written
    );
    let mut list = List::of(&ids);
    list.reach = ListReach::new([any(HTTP), any(GRPC), any(HTTP), any(GRPC)]);
    let world = store.snapshot();
    let vetoes = world.gateway_vetoes(ASKER);
    let mut table = Joins::default();
    let mut buffers = GatewayPlaces::default();

    let http_cold = buffers.taken_under(
        &mut table,
        &list.reach,
        stating(ASKER, HTTP),
        vetoes,
        list.listed(),
        t0,
    );
    assert_eq!(Answer::from(http_cold), held(Some(&[0, 2]), &[0, 2], &[0]));
    let grpc_cold = buffers.taken_under(
        &mut table,
        &list.reach,
        stating(ASKER, GRPC),
        vetoes,
        list.listed(),
        t0,
    );
    assert_eq!(Answer::from(grpc_cold), held(Some(&[1, 3]), &[1, 3], &[3]));
    let plain_cold = buffers.taken_under(
        &mut table,
        &list.reach,
        plain(ASKER),
        vetoes,
        list.listed(),
        t0,
    );
    assert_eq!(Answer::from(plain_cold), held(None, &[0, 1, 2, 3], &[0, 3]));
    counts_hold(&table);

    let takes_after_warm = list.reach.takes_calls();
    for _ in 0..25 {
        let http = buffers.taken_under(
            &mut table,
            &list.reach,
            stating(ASKER, HTTP),
            vetoes,
            list.listed(),
            at(11),
        );
        assert_eq!(Answer::from(http), held(Some(&[0, 2]), &[0, 2], &[]));

        let grpc = buffers.taken_under(
            &mut table,
            &list.reach,
            stating(ASKER, GRPC),
            vetoes,
            list.listed(),
            at(11),
        );
        assert_eq!(Answer::from(grpc), held(Some(&[1, 3]), &[1, 3], &[3]));
    }
    let http_expired = buffers.taken_under(
        &mut table,
        &list.reach,
        stating(ASKER, HTTP),
        vetoes,
        list.listed(),
        at(31),
    );
    assert_eq!(Answer::from(http_expired), held(Some(&[0, 2]), &[0], &[]));
    assert_eq!(
        list.reach.takes_calls(),
        takes_after_warm,
        "warm mixed-wire veto joins must evaluate only expiry without re-checking ListReach::takes"
    );

    // Emptied wire masks and subset_hint=0 return before touching Joins.
    let made_before = table.made;
    assert_eq!(
        Answer::from(buffers.taken_under(
            &mut table,
            &list.reach,
            stating(ASKER, WireModes::NONE),
            vetoes,
            list.listed(),
            t0,
        )),
        Answer::Emptied(WIRES)
    );
    assert_eq!(
        Answer::from(buffers.taken_under(
            &mut table,
            &list.reach,
            none_of(plain(ASKER)),
            vetoes,
            list.listed(),
            t0,
        )),
        Answer::Emptied(SUBSET_HINT)
    );
    assert_eq!(table.made, made_before);
    assert_eq!(list.reach.takes_calls(), takes_after_warm);
    counts_hold(&table);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a held join equals one made now")]
fn held_debug_assert_catches_mismatched_join_places() {
    let (store, ids) = fleet(4);
    let t0 = Instant::now();
    let until = Some(t0 + Duration::from_secs(60));
    for &id in &ids {
        assert_eq!(
            store.gateway_veto_noted(ASKER, id, until, None, false, t0),
            VetoWrite::Written
        );
    }
    let mut list = List::of(&ids);
    list.reach = ListReach::new([any(HTTP), any(GRPC), any(HTTP), any(GRPC)]);
    let world = store.snapshot();
    let vetoes = world.gateway_vetoes(ASKER);
    let mut table = Joins::default();
    let mut buffers = GatewayPlaces::default();
    assert_eq!(
        Answer::from(buffers.taken_under(
            &mut table,
            &list.reach,
            stating(ASKER, HTTP),
            vetoes,
            list.listed(),
            t0,
        )),
        held(Some(&[0, 2]), &[0, 2], &[])
    );
    let _ = table.held(
        ASKER,
        usize::from(HTTP.bits()),
        Some(&[1, 3]),
        vetoes,
        list.listed(),
    );
}

#[test]
fn cold_partial_join_defers_subset_totals_until_first_retry() {
    use super::super::{JoinRef, StalledDigest, StalledTrack};
    use crate::engine::{
        framework::HARD_CANDIDATE_READS,
        view::{Candidate, HardExclusions, MaskDigest},
    };

    let (store, ids) = fleet(4_096);
    let t0 = Instant::now();
    let short = t0 + Duration::from_secs(10);
    let long = t0 + Duration::from_secs(60);
    for (i, &id) in ids.iter().enumerate() {
        let until = if i.is_multiple_of(2) { short } else { long };
        assert_eq!(
            store.gateway_veto_noted(ASKER, id, Some(until), Some(until), false, t0),
            VetoWrite::Written
        );
    }
    let world = store.snapshot();
    let vetoes = world.gateway_vetoes(ASKER);
    let list = List::of(&ids[..65]);
    let fixed: Vec<Candidate> = (0..65_u32)
        .map(|pos| Candidate {
            id: ids[pos as usize],
            dp_rank: 0,
            position: pos,
            engine: pos,
            ..Candidate::default()
        })
        .collect();
    let mut table = Joins::default();
    let mut buffers = GatewayPlaces::default();

    // Ordinary request populates a cold partial join (65 of 4,096 vetoes) with no subset digest build.
    let (Taken::Held(ord), none) = buffers.taken_under_digest(
        &mut table,
        &list.reach,
        plain(ASKER),
        vetoes,
        list.listed(),
        t0,
        None,
    ) else {
        panic!("expected Held");
    };
    assert_eq!(none, None);
    assert_eq!(ord.stalled.len(), 65);
    assert_eq!(table.index_builds, 0);
    let join_key = JoinRef {
        named: (ASKER, list.ids.as_ptr().addr()),
        run: vetoes.address(),
        of: Arc::as_ptr(&list.of).addr(),
    };
    assert!(
        !table.has_built_partial_totals(join_key),
        "ordinary request must not build partial expiry totals on cold partial join"
    );

    // First exact-rank retry lazily builds subset totals over only the 65 matched entries.
    HARD_CANDIDATE_READS.with(|r| r.set(0));
    let (Taken::Held(held), Some(StalledDigest::Cached(key))) = buffers.taken_under_digest(
        &mut table,
        &list.reach,
        plain(ASKER),
        vetoes,
        list.listed(),
        t0,
        Some(StalledTrack::TotalOnly { fixed: &fixed }),
    ) else {
        panic!("expected cached total");
    };
    let digest = table
        .stalled_digest_excluding(key, &fixed, &[], held.stalled, &[0], &[], t0)
        .expect("lazy partial totals");
    assert_eq!(table.index_builds, 0);
    assert!(table.has_built_partial_totals(key));
    assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 1);
    let hard = HardExclusions {
        places: &[0],
        ..HardExclusions::default()
    };
    assert_eq!(
        digest,
        MaskDigest::from_admitted(&fixed, held.stalled, hard)
    );

    // After short vetoes expire, the lazy suffix table serves the reduced standing total in O(log K).
    let t1 = t0 + Duration::from_secs(20);
    HARD_CANDIDATE_READS.with(|r| r.set(0));
    let (Taken::Held(held1), Some(StalledDigest::Cached(key1))) = buffers.taken_under_digest(
        &mut table,
        &list.reach,
        plain(ASKER),
        vetoes,
        list.listed(),
        t1,
        Some(StalledTrack::TotalOnly { fixed: &fixed }),
    ) else {
        panic!("expected cached total after expiry");
    };
    assert_eq!(held1.stalled.len(), 32);
    let digest1 = table
        .stalled_digest_excluding(key1, &fixed, &[], held1.stalled, &[1], &[], t1)
        .expect("expired partial totals");
    assert_eq!(table.index_builds, 0);
    assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 1);
    let hard1 = HardExclusions {
        places: &[1],
        ..HardExclusions::default()
    };
    assert_eq!(
        digest1,
        MaskDigest::from_admitted(&fixed, held1.stalled, hard1)
    );
}
