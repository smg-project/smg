use std::num::NonZeroU32;

use super::*;
use crate::{engine::view::DECODE_PAGE, stages::registry::StageRegistry};

fn row_with(position: u32, role: Role, running: u32, queued: u32, in_flight: u32) -> Candidate {
    let mut c = candidate(position, in_flight);
    c.role = role;
    c.load = Some(LoadRow {
        queued,
        ..report(running, 0)
    });
    c.load_sampled_at_micros = 10_000;
    c.load_publication = 7;
    c
}

fn end_on(ll: &LeastLoad, row: &Candidate, ends: u32) {
    send_to(ll, row, 8_000, 1_024);
    let tally = ll.sent.credits().tally.load();
    let since = tally.get(&(row.id, row.dp_rank)).expect("dispatched row");
    since.count_behind(
        row.load_publication,
        || row.load_sampled_at_micros,
        (1, 0),
        10_100,
    );
    for _ in 0..ends {
        since.completed(8_000, 10_500);
    }
}

#[test]
fn ended_request_behind_stale_report_frees_idle_single_worker() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let idle = row_with(0, Role::Single, 1, 0, 0);
    let busy = row_with(1, Role::Single, 1, 0, 1);
    end_on(&ll, &idle, 1);

    let mut pair_scores = [0.0f32; 2];
    ll.score(
        &RequestFacts::default(),
        &[idle, busy],
        &kept(2),
        &mut pair_scores,
    );
    assert_eq!(
        pair_scores,
        [1.0, 0.0],
        "pair shortcut must free idle worker whose reported request ended"
    );

    let extra = row_with(2, Role::Single, 1, 0, 1);
    let mut walk_scores = [0.0f32; 3];
    ll.score(
        &RequestFacts::default(),
        &[idle, busy, extra],
        &kept(3),
        &mut walk_scores,
    );
    assert_eq!(
        walk_scores,
        [1.0, 0.0, 0.0],
        "walk must free idle worker whose reported request ended"
    );

    let mut front_scores = [0.0f32; 2];
    ll.score_front(
        &RequestFacts::default(),
        &[idle, busy, extra],
        &kept(3),
        &[0, 1],
        &mut front_scores,
    );
    assert_eq!(
        front_scores,
        [1.0, 0.0],
        "score_front must free idle worker whose reported request ended"
    );

    // A stale publication mismatch must not subtract ended requests.
    let mut newer = idle;
    newer.load_publication = 8;
    ll.score(
        &RequestFacts::default(),
        &[newer, busy],
        &kept(2),
        &mut pair_scores,
    );
    assert_eq!(
        pair_scores,
        [1.0, 1.0],
        "ended count behind an older publication must not apply to a newer publication"
    );

    // Prefill rows do not subtract ended requests (not default-rate).
    let ll_pf = LeastLoad::new(0.15, 1024, 2000.0);
    let pf_a = row_with(0, Role::Prefill, 1, 0, 0);
    let pf_b = row_with(1, Role::Prefill, 1, 0, 1);
    end_on(&ll_pf, &pf_a, 1);
    ll_pf.score(
        &RequestFacts::default(),
        &[pf_a, pf_b],
        &kept(2),
        &mut pair_scores,
    );
    assert_eq!(pair_scores, [1.0, 1.0]);
}

#[test]
fn an_ended_request_leaves_a_covered_send_owed_once() {
    use super::estimate::{assert_owed, facts, waiting};

    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut row = waiting(Role::Single, 1, 4_000, 20);
    row.load_publication = 7;
    end_on(&ll, &row, 1);
    send_to(&ll, &row, row.load_sampled_at_micros + 10_000, 4_000);
    let tally = ll.sent.credits().tally.load();
    let since = tally.get(&(row.id, row.dp_rank)).expect("a row of sends");
    let through = row.load_sampled_at_micros;
    assert_eq!(since.release_counting(through, 7, 0), 1, "an ended request");
    assert_owed(&ll, &facts(), row, 4_000, "one ended");
}

#[test]
fn an_ended_request_is_not_owed_again_by_an_estimate() {
    use super::estimate::{assert_owed, facts, waiting};

    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let mut row = waiting(Role::Single, 1, 4_000, 20);
    row.load_publication = 7;
    row.load.as_mut().expect("a report").running = 1;
    end_on(&ll, &row, 1);
    send_to(&ll, &row, row.load_sampled_at_micros + 10_000, 100);
    assert_owed(&ll, &facts(), row, 4_000, "one running, and ended");
}

#[test]
fn unmeasured_decode_pool_still_credits_ended_requests_beside_another_models_decode_kv() {
    let pages = [kv_page([4_096; DECODE_PAGE])];
    let foreign_kv = DecodeKv {
        pages: &pages,
        mean_active_tokens: 0,
        pool_rows: 0,
        covered: false,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let facts = RequestFacts {
        decode_kv: Some(&foreign_kv),
        ..RequestFacts::default()
    };

    // Unmeasured count-only decode pool (pair and 3-worker walk) beside another model's DecodeKv.
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let idle = row_with(0, Role::Decode, 1, 0, 0);
    let busy = row_with(1, Role::Decode, 1, 0, 1);
    let extra = row_with(2, Role::Decode, 1, 0, 1);
    end_on(&ll, &idle, 1);

    let mut pair_scores = [0.0f32; 2];
    ll.score(&facts, &[idle, busy], &kept(2), &mut pair_scores);
    assert_eq!(
        pair_scores,
        [1.0, 0.0],
        "pair: unrelated DecodeKv must not disable ended credit for unmeasured decoders"
    );

    let mut walk_scores = [0.0f32; 3];
    ll.score(&facts, &[idle, busy, extra], &kept(3), &mut walk_scores);
    assert_eq!(
        walk_scores,
        [1.0, 0.0, 0.0],
        "walk: unrelated DecodeKv must not disable ended credit for unmeasured decoders"
    );

    // Role::Single pool with a DecodeKv view present must still credit ended requests.
    let ll_single = LeastLoad::new(0.15, 1024, 2000.0);
    let sin_idle = row_with(0, Role::Single, 1, 0, 0);
    let sin_busy = row_with(1, Role::Single, 1, 0, 1);
    end_on(&ll_single, &sin_idle, 1);
    ll_single.score(&facts, &[sin_idle, sin_busy], &kept(2), &mut pair_scores);
    assert_eq!(pair_scores, [1.0, 0.0]);

    // Mixed decode pool (measured + unmeasured): falls back to count-only with ended credit on
    // BOTH the earlier measured candidate (via fallback waits) and the later unmeasured candidate.
    let ll_mixed = LeastLoad::new(0.15, 1024, 2000.0);
    let mut meas_ended = row_with(0, Role::Decode, 2, 0, 1);
    meas_ended.decode_slot = NonZeroU32::new(1);
    let mut meas_busy = row_with(1, Role::Decode, 2, 0, 2);
    meas_busy.decode_slot = NonZeroU32::new(2);
    let unmeas_ended = row_with(2, Role::Decode, 2, 0, 1);
    end_on(&ll_mixed, &meas_ended, 1);
    end_on(&ll_mixed, &unmeas_ended, 1);
    ll_mixed.score(
        &facts,
        &[meas_ended, meas_busy, unmeas_ended],
        &kept(3),
        &mut walk_scores,
    );
    assert_eq!(
        walk_scores,
        [1.0, 0.0, 1.0],
        "mixed pool: fallback to count-only must credit ended requests on every candidate"
    );

    // Converse: an all-measured decode pool stays in KV mode and does not subtract ended requests.
    let mut small_page = [0u32; DECODE_PAGE];
    small_page[0] = 4_096;
    small_page[1] = 1_024;
    let kv_pages = [kv_page(small_page)];
    let measured_kv = DecodeKv {
        pages: &kv_pages,
        mean_active_tokens: 0,
        pool_rows: 2,
        covered: true,
        #[cfg(feature = "in-process")]
        unread: None,
    };
    let measured_facts = RequestFacts {
        decode_kv: Some(&measured_kv),
        ..RequestFacts::default()
    };
    let ll_kv = LeastLoad::new(0.15, 1024, 2000.0);
    let mut hi_kv = row_with(0, Role::Decode, 2, 0, 0);
    hi_kv.decode_slot = NonZeroU32::new(1);
    let mut lo_kv = row_with(1, Role::Decode, 2, 0, 2);
    lo_kv.decode_slot = NonZeroU32::new(2);
    end_on(&ll_kv, &hi_kv, 2);
    ll_kv.score(&measured_facts, &[hi_kv, lo_kv], &kept(2), &mut pair_scores);
    assert_eq!(
        pair_scores,
        [0.0, 1.0],
        "measured decode pool must price by active KV without ended subtraction"
    );
}

#[test]
fn queued_decode_without_uncached_tokens_subtracts_ended_from_queued() {
    // Decoder A reports R=4, Q=2 with 2 ended (holds 4); decoder B reports R=4, Q=1 (holds 5).
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    let dec_a = row_with(0, Role::Decode, 4, 2, 4);
    let dec_b = row_with(1, Role::Decode, 4, 1, 5);
    let dec_c = row_with(2, Role::Decode, 4, 1, 5);
    end_on(&ll, &dec_a, 2);

    let mut pair_scores = [0.0f32; 2];
    ll.score(
        &RequestFacts::default(),
        &[dec_a, dec_b],
        &kept(2),
        &mut pair_scores,
    );
    assert_eq!(
        pair_scores,
        [1.0, 0.0],
        "pair: decode with waiting_uncached_tokens==0 must subtract min(ended, queued)"
    );

    let mut walk_scores = [0.0f32; 3];
    ll.score(
        &RequestFacts::default(),
        &[dec_a, dec_b, dec_c],
        &kept(3),
        &mut walk_scores,
    );
    assert_eq!(
        walk_scores,
        [1.0, 0.0, 0.0],
        "walk: decode with waiting_uncached_tokens==0 must subtract min(ended, queued)"
    );

    // When ended > queued, remaining ends reduce running too: R=4, Q=2, ended=3 -> total 3 vs 4.
    let ll_over = LeastLoad::new(0.15, 1024, 2000.0);
    let dec_over = row_with(0, Role::Decode, 4, 2, 3);
    let dec_four = row_with(1, Role::Decode, 4, 0, 4);
    end_on(&ll_over, &dec_over, 3);
    ll_over.score(
        &RequestFacts::default(),
        &[dec_over, dec_four],
        &kept(2),
        &mut pair_scores,
    );
    assert_eq!(pair_scores, [1.0, 0.0]);

    // Converse 1: decode with waiting_uncached_tokens > 0 does NOT subtract ended from queued tokens.
    let ll_sized = LeastLoad::new(0.15, 1024, 2000.0);
    let mut sized_a = row_with(0, Role::Decode, 4, 2, 4);
    sized_a.load.as_mut().unwrap().waiting_uncached_tokens = 2_048;
    let mut sized_b = row_with(1, Role::Decode, 4, 1, 5);
    sized_b.load.as_mut().unwrap().waiting_uncached_tokens = 1_024;
    end_on(&ll_sized, &sized_a, 2);
    ll_sized.score(
        &RequestFacts::default(),
        &[sized_a, sized_b],
        &kept(2),
        &mut pair_scores,
    );
    assert_eq!(
        pair_scores,
        [0.0, 1.0],
        "decode with waiting_uncached_tokens > 0 keeps its queued tokens intact"
    );

    // Converse 2: Role::Single with R=4, Q=2, ended=2 keeps Q=2 and R=4, losing to R=4, Q=1.
    let ll_single = LeastLoad::new(0.15, 1024, 2000.0);
    let sin_a = row_with(0, Role::Single, 4, 2, 4);
    let sin_b = row_with(1, Role::Single, 4, 1, 5);
    end_on(&ll_single, &sin_a, 2);
    ll_single.score(
        &RequestFacts::default(),
        &[sin_a, sin_b],
        &kept(2),
        &mut pair_scores,
    );
    assert_eq!(
        pair_scores,
        [0.0, 1.0],
        "Role::Single absorbs ended <= queued into the queue without reducing queued"
    );
}

#[test]
fn raising_report_delay_on_reload_rejects_earlier_zero_delay_deduction_before_next_tell() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec, API_VERSION},
        engine::{
            decision::Target,
            view::{Constraints, PoolFacts},
            Scratch,
        },
        tracking::lease::Side,
    };

    let doc_with = |generation: u64, delay_ms: Option<u32>| {
        let mut profile = serde_json::json!({
            "score": ["least-load"],
            "pick": "best",
        });
        if let Some(delay) = delay_ms {
            profile["sent_report_delay_ms"] = serde_json::json!(delay);
        }
        let spec: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": API_VERSION,
            "generation": generation,
            "profiles": { "p": profile },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                    }
                }
            },
            "bindings": [{ "profile": "p", "admission": "batch" }]
        }))
        .expect("valid spec");
        let catalog = StageRegistry::builtin().holding_requests();
        AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid")
    };

    let gen1 = doc_with(1, None);
    let a = row_with(0, Role::Single, 2, 0, 0);
    let b = row_with(1, Role::Single, 1, 0, 0);
    let (count1, delay1) = gen1.engine().counting_ended().next().expect("gen1 count");
    assert_eq!(delay1, 0);
    for _ in 0..2 {
        count1.dispatched(
            &Lease {
                issued_micros: 8_000,
                tokens: 1_024,
                ..Lease::default()
            },
            &Target {
                id: a.id,
                dp_rank: a.dp_rank,
                ..Target::default()
            },
            Side::Single,
            0,
            || true,
        );
    }
    count1.reported(
        (a.id, a.dp_rank),
        a.load_publication,
        || 10_000,
        (1, 0),
        10_100,
    );
    count1.completed((a.id, a.dp_rank), (8_000, 10_500), (1, 0), None, || 0);
    count1.completed((a.id, a.dp_rank), (8_000, 10_500), (1, 0), None, || 0);

    let facts = RequestFacts {
        now_micros: 10_600,
        ..RequestFacts::default()
    };
    let mut scratch = Scratch::default();
    let pick1 = gen1
        .engine()
        .decide(
            &facts,
            &PoolFacts::default(),
            &[a, b],
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("gen1 pick")
        .targets
        .first()
        .expect("target")
        .id;
    assert_eq!(pick1, a.id, "under 0 ms delay, 2 ended on A beats B");

    // Reload raising sent_report_delay_ms to 5 ms reuses the tally via go_on without any tell().
    let mut gen2 = doc_with(2, Some(5));
    gen2.keep_from(&gen1);
    let pick2 = gen2
        .engine()
        .decide(
            &facts,
            &PoolFacts::default(),
            &[a, b],
            &Constraints::default(),
            &mut scratch,
        )
        .pick()
        .expect("gen2 pick")
        .targets
        .first()
        .expect("target")
        .id;
    assert_eq!(
        pick2, b.id,
        "raising report delay on reload must reject earlier zero-delay deductions before next tell"
    );
}

#[test]
fn ended_request_on_single_never_raises_cost_when_in_flight_exceeds_report() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    // Single worker with running=1, in_flight=2 (unaccounted=1 -> 1280) vs peer with 1500 waiting
    // tokens and running=1 (1756). Subtracting ended=1 from running below in_flight would turn the
    // 0.25-share running request into a 1.0-share unaccounted request (2048 > 1756).
    let near = row_with(0, Role::Single, 1, 0, 2);
    let mut far = row_with(1, Role::Single, 1, 0, 1);
    far.load.as_mut().expect("load").waiting_uncached_tokens = 1_500;
    end_on(&ll, &near, 1);

    let mut scores = [0.0f32; 2];
    ll.score(
        &RequestFacts {
            now_micros: 10_600,
            ..RequestFacts::default()
        },
        &[near, far],
        &[0, 1],
        &mut scores,
    );
    assert!(
        scores[0] > scores[1],
        "deducting ended requests must never raise a single worker's cost: {scores:?}"
    );
}

#[test]
fn in_flight_cap_includes_unreported_sent_requests() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    // Stale running=1 with 1 ended, plus a new unreported 1156-token send (in_flight=1, sent=1).
    // With sent.requests in cap, near ties far at 1156; a lost send costs 256 and missing cap 1412.
    let near = row_with(0, Role::Single, 1, 0, 1);
    end_on(&ll, &near, 1);
    send_to(&ll, &near, 10_200, 1_156);
    let mut far = row_with(1, Role::Single, 1, 0, 1);
    far.load.as_mut().expect("load").waiting_uncached_tokens = 900;

    let mut scores = [0.0f32; 2];
    ll.score(
        &RequestFacts {
            now_micros: 10_600,
            ..RequestFacts::default()
        },
        &[near, far],
        &[0, 1],
        &mut scores,
    );
    assert_eq!(
        scores,
        [1.0, 1.0],
        "cap must include unreported sent.requests so steady-load completion keeps its credit: {scores:?}"
    );
}

#[test]
fn preserved_queue_subtracts_queued_before_capping_running_deduction() {
    let ll = LeastLoad::new(0.15, 1024, 2000.0);
    // Single with R=2, Q=1, in_flight=2, sent=0: excess over in_flight is 1.
    // With 2 ends, 1 absorbs into preserved Q and 1 deducts from R -> R=1, Q=1 (1280 < 1406).
    let near = row_with(0, Role::Single, 2, 1, 2);
    let mut far = row_with(1, Role::Single, 1, 1, 2);
    far.load.as_mut().expect("load").waiting_uncached_tokens = 1_150;
    end_on(&ll, &near, 2);

    let facts = RequestFacts {
        now_micros: 10_600,
        ..RequestFacts::default()
    };
    let mut scores = [0.0f32; 2];
    ll.score(&facts, &[near, far], &[0, 1], &mut scores);
    assert_eq!(
        scores,
        [1.0, 0.0],
        "preserved queue on single must still deduct the running request past r.queued: {scores:?}"
    );

    // A third end must remain capped at excess=1 so R=1, Q=1 never drops to R=0, Q=1 (2048).
    let tally = ll.sent.credits().tally.load();
    tally
        .get(&(near.id, near.dp_rank))
        .expect("row")
        .completed(8_000, 10_500);
    ll.score(&facts, &[near, far], &[0, 1], &mut scores);
    assert_eq!(
        scores,
        [1.0, 0.0],
        "running deduction past excess must stay capped when queue is preserved: {scores:?}"
    );

    // Decode with waiting_uncached_tokens > 0 also preserves Q: R=2, Q=1, in_flight=2, 2 ends
    // deducts 1 running -> 500 + 1024 = 1524 < peer R=2, Q=0 (2048).
    let ll_d = LeastLoad::new(0.15, 1024, 2000.0);
    let mut d_near = row_with(0, Role::Decode, 2, 1, 2);
    d_near.load.as_mut().expect("load").waiting_uncached_tokens = 500;
    let d_far = row_with(1, Role::Decode, 2, 0, 2);
    end_on(&ll_d, &d_near, 2);

    let mut d_scores = [0.0f32; 2];
    ll_d.score(&facts, &[d_near, d_far], &[0, 1], &mut d_scores);
    assert_eq!(
        d_scores,
        [1.0, 0.0],
        "preserved queue on sized decode must deduct running request past r.queued: {d_scores:?}"
    );
}
