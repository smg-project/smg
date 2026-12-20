use std::num::NonZeroU32;

use super::*;
use crate::engine::view::DECODE_PAGE;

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
        0,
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
fn unmeasured_decode_pool_still_credits_ended_requests_beside_another_models_decode_kv() {
    let pages = [Arc::new([4_096u32; DECODE_PAGE])];
    let foreign_kv = DecodeKv {
        pages: &pages,
        covered: false,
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
        "GlnCl pair: unrelated DecodeKv must not disable ended credit for unmeasured decoders"
    );

    let mut walk_scores = [0.0f32; 3];
    ll.score(&facts, &[idle, busy, extra], &kept(3), &mut walk_scores);
    assert_eq!(
        walk_scores,
        [1.0, 0.0, 0.0],
        "GlnCl walk: unrelated DecodeKv must not disable ended credit for unmeasured decoders"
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
        "GlnCl mixed pool: fallback to count-only must credit ended requests on every candidate"
    );

    // Converse: an all-measured decode pool stays in KV mode and does not subtract ended requests.
    let mut small_page = [0u32; DECODE_PAGE];
    small_page[0] = 4_096;
    small_page[1] = 1_024;
    let kv_pages = [Arc::new(small_page)];
    let measured_kv = DecodeKv {
        pages: &kv_pages,
        covered: true,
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
    // GlkU9: decoder A reports R=4, Q=2 with 2 ended (holds 4); decoder B reports R=4, Q=1 (holds 5).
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
        "GlkU9 pair: decode with waiting_uncached_tokens==0 must subtract min(ended, queued)"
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
        "GlkU9 walk: decode with waiting_uncached_tokens==0 must subtract min(ended, queued)"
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
