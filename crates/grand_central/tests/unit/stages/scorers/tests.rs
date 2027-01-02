use super::*;
use crate::{
    document::spec::LeastCostParams,
    engine::{
        decision::Targets,
        framework::{Picker, Shortlist},
        view::{Health, LoadRow},
    },
    stages::pickers::{target_of, Best},
    Draw,
};

mod cost_bounds;

impl ResidentWork {
    fn reported_cost(
        &self,
        in_flight: u32,
        r: &LoadRow,
        credit_tokens: u64,
        credit_requests: u64,
    ) -> f32 {
        Self::reported_cost_of(
            self.request_tokens as f32,
            self.mean_prefill_tokens as f32,
            in_flight,
            r,
            credit_tokens,
            credit_requests,
        )
    }
}

pub(crate) fn candidate(position: u32, in_flight: u32) -> Candidate {
    Candidate {
        position,
        id: WorkerId(1_000 + u64::from(position)),
        health: Health {
            healthy: true,
            ..Health::default()
        },
        in_flight,
        ..Candidate::default()
    }
}

pub(crate) fn kept(n: u32) -> Vec<u32> {
    (0..n).collect()
}

/// Written with no base, so a fact the record gains must be stated here before the crate's cases
/// build.
pub(crate) fn unlike_the_default(seed: u64, now_micros: u64) -> RequestFacts<'static> {
    use crate::{
        engine::view::{
            AffinityFacts, AffinityRows, HashKind, Header, Identity, MediaCounts, ModelFingerprint,
            Phase,
        },
        load::signals::SignalCells,
        policies::consistent_hashing::LentRing,
    };

    #[derive(Debug)]
    struct Empty;

    impl LentRing for Empty {
        fn position(&self, _: &str) -> u64 {
            23
        }

        fn walk(&self, _: u64, _: &mut dyn FnMut(&str) -> bool) {}
    }

    let held = AffinityFacts {
        overlap_blocks: 3,
        predicted_blocks: 2,
        ..AffinityFacts::default()
    };
    let cells: &'static SignalCells = Box::leak(Box::default());
    let ring: &'static dyn LentRing = &Empty;
    let header = Header {
        name: 1,
        value: "a-value",
    };
    RequestFacts {
        model: "another-model",
        namespace_seed: 7,
        tenant: Identity::plain("a-tenant"),
        priority: -3,
        streaming: true,
        max_output_tokens: 512,
        prompt_tokens: 4_096,
        block_hashes: &[11, 12, 13],
        hash_kind: HashKind::Text,
        session_key: Identity::plain("a-session"),
        phase: Phase::Decode,
        attempt: 2,
        tried: &[WorkerId(1_000)],
        budget_micros: 5,
        headers: Box::leak(Box::new([header])),
        media: MediaCounts {
            images: 1,
            audio: 1,
            video: 1,
            bytes: 9,
        },
        seed,
        block_size: 64,
        prompt_chars: 100,
        prompt_bytes: 120,
        now_micros,
        session_counted: true,
        affinity: Box::leak(Box::new([held])),
        named: Some(AffinityRows::default()),
        model_fingerprint: ModelFingerprint::of("another-model"),
        signal_cells: Some(cells),
        client_key: 9,
        ring: Some(ring),
        ring_positions: &[21],
        decode_ring_positions: Some(&[22]),
        session_key_from_rid: true,
        held_tokens: 2,
        decode_kv: None,
        estimates: true,
    }
}

const COST_TERMS: [(&str, f64); 7] = [
    ("candidate.in_flight", 9.9e14),
    ("load.active_kv_permille", -1.25),
    ("load.kv_usage_permille", 0.75),
    ("load.queued", -9.9e14),
    ("load.resident_tokens", 0.5),
    ("load.running", -0.25),
    ("load.waiting_uncached_tokens", 2.75),
];

fn cost_by_term(terms: &[(CostTerm, f64)], row: &Candidate, price: Option<f64>) -> RowCost {
    let mut sum = 0.0;
    for &(term, coefficient) in terms {
        if let Some(value) = term.read(row.load.as_ref(), row.in_flight) {
            sum += value * coefficient;
        } else if let Some(price) = price {
            return RowCost::OverLeast(f64::from(row.in_flight) * price);
        }
    }
    RowCost::Sum(sum)
}

fn cost_bits(cost: RowCost) -> (bool, u64) {
    (
        matches!(cost, RowCost::OverLeast(_)),
        cost.value().to_bits(),
    )
}

#[test]
fn field_sums_match_the_terms_read_in_name_order() {
    let mut draw = Draw::new(17);
    let mut rows: Vec<_> = (0u32..64)
        .map(|position| {
            let mut row = candidate(position, draw.next_u64() as u32);
            row.load = (!position.is_multiple_of(5)).then(|| LoadRow {
                running: draw.next_u64() as u32,
                queued: draw.next_u64() as u32,
                waiting_uncached_tokens: if position.is_multiple_of(2) {
                    0
                } else {
                    draw.next_u64() as u32
                },
                kv_usage_permille: draw.below(1_001) as u16,
                active_kv_permille: draw.below(1_001) as u16,
                resident_tokens: draw.next_u64() as u32,
                resident_counted: position.is_multiple_of(3),
                ..LoadRow::default()
            });
            row
        })
        .collect();
    // Cancellation makes the smaller terms sensitive to where they were
    // added. An empty report supplies zero waiting tokens.
    rows[0].in_flight = u32::MAX;
    rows[0].load = Some(LoadRow {
        queued: u32::MAX,
        running: 7,
        ..LoadRow::default()
    });
    rows[5] = candidate(5, 0);
    rows[5].load = Some(LoadRow::default());
    let facts = RequestFacts::default();
    let kept = kept(rows.len() as u32);
    let mut costs = Vec::new();
    for mask in 0..1 << COST_TERMS.len() {
        let terms: Box<_> = COST_TERMS
            .iter()
            .enumerate()
            .filter(|(bit, _)| mask & (1 << bit) != 0)
            .map(|(_, &(name, coefficient))| (CostTerm::named(name).unwrap(), coefficient))
            .collect();
        for price in [None, Some(1.5), Some(-0.0)] {
            let rule = price.map_or(Unreported::MissingAsZero, |request_cost| {
                Unreported::OverLeast { request_cost }
            });
            let stage = LeastCost::new(terms.clone(), CostMargin::default(), Some(rule));
            costs.clear();
            stage.collect_costs(&facts, &rows, &kept, &mut costs);
            assert_eq!(costs.len(), rows.len());
            for (row, &cost) in rows.iter().zip(&costs) {
                assert_eq!(
                    cost_bits(cost),
                    cost_bits(cost_by_term(&terms, row, price)),
                    "terms {mask:07b}, {rule:?}, row {}",
                    row.position
                );
            }
        }
    }
}

#[test]
fn a_document_with_one_term_costs_its_field_times_the_coefficient() {
    let mut row = candidate(0, 17);
    row.load = Some(LoadRow {
        active_kv_permille: 19,
        kv_usage_permille: 23,
        queued: 29,
        resident_tokens: 31,
        running: 37,
        waiting_uncached_tokens: 41,
        resident_counted: true,
        ..LoadRow::default()
    });
    let zero = Candidate {
        load: Some(LoadRow {
            resident_counted: true,
            ..LoadRow::default()
        }),
        ..candidate(1, 0)
    };
    let facts = RequestFacts::default();
    let mut costs = Vec::new();
    for ((name, _), value) in COST_TERMS.into_iter().zip([17, 19, 23, 29, 31, 37, 41]) {
        let params: LeastCostParams = serde_yaml::from_str(&format!(
            "terms: {{{name}: -2.5}}\nunreported: missing-as-zero"
        ))
        .unwrap();
        let terms = params
            .terms
            .iter()
            .map(|(name, &coefficient)| (CostTerm::named(name).unwrap(), coefficient))
            .collect();
        let stage = LeastCost::new(terms, params.margin, params.unreported);
        let want = f64::from(value) * -2.5;
        costs.clear();
        stage.collect_costs(
            &facts,
            &[row, zero, candidate(2, 0)],
            &[0, 1, 2],
            &mut costs,
        );
        assert_eq!(cost_bits(costs[0]), (false, want.to_bits()), "{name}");
        assert_eq!(cost_bits(costs[1]), (false, 0.0f64.to_bits()), "{name}");
        assert_eq!(cost_bits(costs[2]), (false, 0.0f64.to_bits()), "{name}");
    }
}

#[test]
fn a_row_with_no_report_is_priced_by_its_count_over_least() {
    let stage = LeastCost::new(
        Box::new([
            (CostTerm::InFlight, 2.0),
            (CostTerm::named("load.queued").unwrap(), 3.0),
        ]),
        CostMargin::default(),
        Some(Unreported::OverLeast { request_cost: 4.0 }),
    );
    let missing = stage.cost_of::<false, false, false>(None, 13);
    assert_eq!(cost_bits(missing), (true, 52.0f64.to_bits()));
}

#[test]
fn a_few_costs_and_many_find_the_same_ends() {
    let few = [4.0, 2.0, 3.0, f32::NAN];
    let mut some = few;
    let span = normalize_costs(&mut some);
    assert_eq!(span, 2.0);
    assert_eq!(some[0].to_bits(), 0.0f32.to_bits());
    assert_eq!((some[1], some[2]), (1.0, 0.5));
    assert!(some[3].is_nan());
    let mut many: Vec<f32> = few.iter().copied().chain([3.0; FEW_COSTS]).collect();
    assert!(many.len() > FEW_COSTS);
    assert_eq!(normalize_costs(&mut many), span);
    let bits = |scores: &[f32]| scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&many[..few.len()]), bits(&some));
}

pub(crate) fn picked(
    picker: &dyn Picker,
    facts: &RequestFacts<'_>,
    pool: &[Candidate],
    scores_of: &dyn Fn(&[u32]) -> Vec<f32>,
) -> Vec<u32> {
    picked_within(picker, facts, pool, scores_of, TieBand::NORMALIZED)
}

pub(crate) fn picked_within(
    picker: &dyn Picker,
    facts: &RequestFacts<'_>,
    pool: &[Candidate],
    scores_of: &dyn Fn(&[u32]) -> Vec<f32>,
    band: TieBand,
) -> Vec<u32> {
    let mut rows = kept(pool.len() as u32);
    let Shortlist {
        compared,
        alternates,
    } = picker.narrow(facts, pool, &mut rows);
    let scores = scores_of(&rows[..compared]);
    let mut out = Targets::new();
    picker.pick(facts, pool, &rows[..compared], &scores, band, &mut out);
    for &row in &rows[compared..compared + alternates] {
        out.push(target_of(&pool[row as usize]));
    }
    out.iter().map(|t| t.position).collect()
}

#[test]
fn least_requests_ranks_by_in_flight_and_best_orders_alternates() {
    let pool = [candidate(0, 4), candidate(1, 0), candidate(2, 2)];
    let mut scores = [0.0f32; 3];
    let band = LeastRequests.score(&RequestFacts::default(), &pool, &kept(3), &mut scores);
    assert_eq!(scores, [0.0, 1.0, 0.5]);
    assert_eq!(band, TieBand::NORMALIZED);
    let mut out = Targets::new();
    Best.pick(
        &RequestFacts::default(),
        &pool,
        &kept(3),
        &scores,
        band,
        &mut out,
    );
    let order: Vec<u32> = out.iter().map(|t| t.position).collect();
    assert_eq!(order, vec![1, 2, 0]);
}

#[test]
fn least_requests_scores_drawn_rows_as_the_same_rows_ascending() {
    let counts = [9, 4, 0, 6, 2, 30];
    let pool: Vec<Candidate> = (0u32..)
        .zip(counts)
        .map(|(at, n)| candidate(at, n))
        .collect();
    assert!(LeastRequests.row_wise());
    let score = |rows: &[u32]| {
        let mut out = vec![0.0f32; rows.len()];
        let band = LeastRequests.score(&RequestFacts::default(), &pool, rows, &mut out);
        assert_eq!(band, TieBand::NORMALIZED);
        out
    };
    assert_eq!(score(&[1, 3, 4]), [0.5, 0.0, 1.0]);
    assert_eq!(score(&[4, 1, 3]), [1.0, 0.5, 0.0]);
    assert_eq!(score(&[3, 4, 1]), [0.0, 1.0, 0.5]);
}

#[test]
fn least_requests_scores_by_no_fact_of_the_request() {
    const NOW: u64 = 5_000;
    assert!(!LeastRequests.reads_request());
    let pool = [candidate(0, 4), candidate(1, 0), candidate(2, 2)];
    let plain = RequestFacts {
        seed: 7,
        now_micros: NOW,
        ..RequestFacts::default()
    };
    let unlike = unlike_the_default(7, NOW);
    let scored = |facts: &RequestFacts<'_>| {
        let mut scores = [0.0f32; 3];
        let band = LeastRequests.score(facts, &pool, &kept(3), &mut scores);
        (band, scores)
    };
    let (band, scores) = scored(&plain);
    assert_eq!((band, scores), scored(&unlike));
    assert_eq!(scores, [0.0, 1.0, 0.5]);
}

#[test]
fn fewest_sessions_scores_drawn_rows_as_the_same_rows_ascending() {
    let keys = [9u16, 4, 0, 6, 2, 30];
    let pool: Vec<Candidate> = (0u32..)
        .zip(keys)
        .map(|(at, active_sessions)| Candidate {
            active_sessions,
            ..candidate(at, 40 - at)
        })
        .collect();
    assert!(FewestSessions.row_wise());
    let score = |rows: &[u32]| {
        let mut out = vec![0.0f32; rows.len()];
        let band = FewestSessions.score(&RequestFacts::default(), &pool, rows, &mut out);
        assert_eq!(band, TieBand::NORMALIZED);
        out
    };
    assert_eq!(score(&[1, 3, 4]), [0.5, 0.0, 1.0]);
    assert_eq!(score(&[4, 1, 3]), [1.0, 0.5, 0.0]);
    assert_eq!(score(&[3, 4, 1]), [0.0, 1.0, 0.5]);
}

pub(crate) fn report(running: u32, waiting_uncached_tokens: u32) -> LoadRow {
    LoadRow {
        running,
        waiting_uncached_tokens,
        live_rate: 2000,
        ..LoadRow::default()
    }
}

fn resident(running: u32, resident_tokens: u32) -> LoadRow {
    LoadRow {
        running,
        resident_tokens,
        resident_counted: true,
        ..LoadRow::default()
    }
}

fn uncounted(running: u32) -> LoadRow {
    LoadRow {
        running,
        ..LoadRow::default()
    }
}

fn resident_scores<const N: usize>(scorer: &ResidentWork, pool: &[Candidate; N]) -> [f32; N] {
    let mut scores = [0.0f32; N];
    scorer.score(&RequestFacts::default(), pool, &kept(N as u32), &mut scores);
    scores
}

#[test]
fn resident_work_is_the_resident_tokens_plus_the_request_price_of_every_request_held() {
    let mut pool = [candidate(0, 2), candidate(1, 1)];
    pool[0].load = Some(resident(2, 6_000));
    pool[1].load = Some(resident(1, 9_000));
    let cheap = ResidentWork::new(1_000);
    assert_eq!(
        cheap.reported_cost(pool[0].in_flight, &resident(2, 6_000), 0, 0),
        8_000.0
    );
    assert_eq!(
        cheap.reported_cost(pool[1].in_flight, &resident(1, 9_000), 0, 0),
        10_000.0
    );
    assert_eq!(resident_scores(&cheap, &pool), [1.0, 0.0]);
    let dear = ResidentWork::new(4_000);
    assert_eq!(
        resident_scores(&dear, &pool),
        [0.0, 1.0],
        "14,000 against 13,000"
    );
    let queued = LoadRow {
        queued: 1,
        ..resident(1, 6_000)
    };
    assert_eq!(
        cheap.reported_cost(pool[0].in_flight, &queued, 0, 0),
        14_000.0
    );
}

#[test]
fn resident_work_credits_a_dispatch_until_a_report_reflects_it() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(resident(1, 2_000));
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(resident(1, 4_000));
    pool[1].load_sampled_at_micros = 1_000;
    assert_eq!(resident_scores(&rw, &pool), [1.0, 0.0]);

    let lease = Lease {
        issued_micros: 2_000,
        tokens: 1_500,
        ..Lease::default()
    };
    rw.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    assert_eq!(rw.held_at(pool[0].id, 0), 1);
    assert_eq!(
        resident_scores(&rw, &pool),
        [0.0, 1.0],
        "2,000 + 1,500 + 1,000 for each of two requests, against 5,000"
    );

    pool[0].load_sampled_at_micros = 3_000;
    assert_eq!(resident_scores(&rw, &pool), [1.0, 0.0]);
    assert_eq!(rw.held_at(pool[0].id, 0), 0);

    rw.on_dispatched(&lease, &target_of(&pool[1]), Side::Single, 0);
    rw.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(rw.held_at(pool[1].id, 0), 0);
}

#[test]
fn resident_work_credits_a_dispatch_of_no_stated_size_at_its_mean_prefill() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(resident(1, 2_000));
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(resident(1, 4_000));
    pool[1].load_sampled_at_micros = 1_000;
    assert_eq!(resident_scores(&rw, &pool), [1.0, 0.0]);

    let unstated = Lease {
        issued_micros: 2_000,
        ..Lease::default()
    };
    rw.on_dispatched(&unstated, &target_of(&pool[0]), Side::Single, 0);
    assert_eq!(
        resident_scores(&rw, &pool),
        [0.0, 1.0],
        "2,000 + the crate's default 1,024 + 1,000 for each of two requests, against 5,000"
    );
}

#[test]
fn resident_work_credits_a_dispatch_of_text_alone_at_its_mean_prefill() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(resident(1, 2_000));
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(resident(1, 4_000));
    pool[1].load_sampled_at_micros = 1_000;
    let text = Lease {
        issued_micros: 2_000,
        bytes: 40,
        ..Lease::default()
    };
    rw.on_dispatched(&text, &target_of(&pool[0]), Side::Single, 0);
    assert_eq!(
        resident_scores(&rw, &pool),
        [0.0, 1.0],
        "2,000 + the mean's 1,024 + 1,000 for each of two requests, against 5,000"
    );
}

#[test]
fn a_report_that_counts_no_resident_tokens_still_releases_its_dispatches() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 1), candidate(1, 1)];
    pool[0].load = Some(uncounted(1));
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(resident(1, 4_000));
    pool[1].load_sampled_at_micros = 1_000;
    let lease = Lease {
        issued_micros: 2_000,
        tokens: 1_500,
        ..Lease::default()
    };
    rw.on_dispatched(&lease, &target_of(&pool[0]), Side::Single, 0);
    let before = resident_scores(&rw, &pool);
    assert_eq!(
        rw.held_at(pool[0].id, 0),
        1,
        "the report predates the dispatch"
    );

    pool[0].load_sampled_at_micros = 3_000;
    assert_eq!(
        resident_scores(&rw, &pool),
        before,
        "the score reads no credit of that rank"
    );
    assert_eq!(rw.held_at(pool[0].id, 0), 0);
}

#[test]
fn a_dispatch_is_credited_to_the_rank_it_went_to() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[1].id = pool[0].id;
    pool[1].dp_rank = 1;
    for c in &mut pool {
        c.load = Some(resident(1, 2_000));
        c.load_sampled_at_micros = 1_000;
    }
    assert_eq!(resident_scores(&rw, &pool), [1.0, 1.0]);

    let lease = Lease {
        issued_micros: 2_000,
        tokens: 1_500,
        ..Lease::default()
    };
    rw.on_dispatched(&lease, &target_of(&pool[1]), Side::Single, 0);
    assert_eq!(
        (rw.held_at(pool[0].id, 0), rw.held_at(pool[0].id, 1)),
        (0, 1)
    );
    assert_eq!(
        resident_scores(&rw, &pool),
        [1.0, 0.0],
        "3,000 on rank 0 against 2,000 + 1,500 + 1,000 for each of two requests on rank 1"
    );
}

#[test]
fn the_mean_context_comes_from_running_and_queued_waiters_add_queued_work() {
    let rw = ResidentWork::new(1_000);
    let busy = candidate(0, 5);
    let row = LoadRow {
        queued: 2,
        ..resident(2, 8_000)
    };
    assert_eq!(
        rw.reported_cost(busy.in_flight, &row, 0, 0),
        8_000.0 + 4_000.0 + 8_000.0 + 5.0 * 1_000.0
    );
}

#[test]
fn resident_work_breaks_away_from_a_worker_with_queued_waiters_toward_a_queue_free_peer() {
    let rw = ResidentWork::new(1_024);
    let mut pool = [candidate(0, 6), candidate(1, 4)];
    pool[0].load = Some(LoadRow {
        queued: 4,
        ..resident(2, 16_000)
    });
    pool[1].load = Some(resident(4, 32_000));
    assert_eq!(
        resident_scores(&rw, &pool),
        [0.0, 1.0],
        "worker with 4 queued waiters must lose to busier queue-free peer"
    );

    let zero_price = ResidentWork::new(0);
    let mut equal_running = [candidate(0, 3), candidate(1, 1)];
    equal_running[0].load = Some(LoadRow {
        queued: 2,
        ..resident(1, 8_000)
    });
    equal_running[1].load = Some(resident(1, 8_000));
    assert_eq!(
        resident_scores(&zero_price, &equal_running),
        [0.0, 1.0],
        "queued waiters break ties even when request_tokens == 0"
    );

    let mut prealloc_stalled = [candidate(0, 3), candidate(1, 1)];
    prealloc_stalled[0].load = Some(LoadRow {
        queued: 3,
        ..resident(0, 0)
    });
    prealloc_stalled[1].load = Some(resident(1, 2_000));
    assert_eq!(
        resident_scores(&rw, &prealloc_stalled),
        [0.0, 1.0],
        "worker with 0 running and 3 queued waiters loses to light queue-free peer"
    );

    let big_queue = LoadRow {
        queued: 1,
        waiting_uncached_tokens: 24_000,
        ..resident(1, 2_000)
    };
    assert_eq!(
        ResidentWork::new(1_000).reported_cost(2, &big_queue, 0, 0),
        2_000.0 + 24_000.0 + 2.0 * 1_000.0
    );

    for running in [0, 1, 4] {
        for resident_tokens in [0, 8_000] {
            for waiting_uncached_tokens in [0, 8_000] {
                let row = LoadRow {
                    waiting_uncached_tokens,
                    ..resident(running, resident_tokens)
                };
                for in_flight in [0, 2, 6] {
                    let expected = {
                        let reported = u64::from(running);
                        let unaccounted = u64::from(in_flight).saturating_sub(reported + 1);
                        let mean = if reported > 0 {
                            resident_tokens as f32 / reported as f32
                        } else {
                            DEFAULT_MEAN_PREFILL_TOKENS as f32
                        };
                        resident_tokens as f32
                            + 500.0
                            + unaccounted as f32 * mean
                            + 1_024.0 * (reported + 1 + unaccounted) as f32
                    };
                    assert_eq!(
                        rw.reported_cost(in_flight, &row, 500, 1).to_bits(),
                        expected.to_bits(),
                        "queued == 0 must stay bit-identical: running={running} resident={resident_tokens}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_token_apart_is_not_a_tie_under_a_wide_spread() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 1), candidate(1, 1), candidate(2, 1)];
    pool[0].load = Some(resident(1, 5_000));
    pool[1].load = Some(resident(1, 5_001));
    pool[2].load = Some(resident(1, 2_005_000));
    let mut scores = [0.0f32; 3];
    let band = rw.score(&RequestFacts::default(), &pool, &kept(3), &mut scores);
    assert!(scores[0] - scores[1] > band.0, "{scores:?} {band:?}");
    for seed in 0..300u64 {
        let facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        let mut out = Targets::new();
        Best.pick(&facts, &pool, &kept(3), &scores, band, &mut out);
        assert_eq!(out.first().map(|t| t.position), Some(0), "seed {seed}");
    }
}

#[test]
fn resident_work_prices_the_requests_in_transit_at_the_workers_mean_context() {
    let rw = ResidentWork::new(1_000);
    let busy = candidate(0, 5);
    assert_eq!(
        rw.reported_cost(busy.in_flight, &resident(2, 8_000), 0, 0),
        8_000.0 + 3.0 * 4_000.0 + 5.0 * 1_000.0
    );
    assert_eq!(
        rw.reported_cost(busy.in_flight, &resident(2, 8_000), 1_500, 1),
        8_000.0 + 1_500.0 + 2.0 * 4_000.0 + 5.0 * 1_000.0
    );
    let idle = candidate(1, 2);
    assert_eq!(
        rw.reported_cost(idle.in_flight, &resident(0, 0), 0, 0),
        2.0 * DEFAULT_MEAN_PREFILL_TOKENS as f32 + 2.0 * 1_000.0
    );
}

#[test]
fn resident_work_scores_unaccounted_work_at_its_configured_mean_prefill() {
    let rw = ResidentWork {
        mean_prefill_tokens: 256,
        ..ResidentWork::new(0)
    };
    let mut pool = [candidate(0, 1), candidate(1, 1)];
    pool[0].load = Some(resident(0, 0));
    pool[1].load = Some(resident(1, 512));
    assert_eq!(resident_scores(&rw, &pool), [1.0, 0.0]);
}

#[test]
fn a_worker_without_resident_tokens_scores_from_the_best_reporting_peer() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 1), candidate(1, 2), candidate(2, 0)];
    pool[0].load = Some(resident(1, 5_000));
    pool[1].load = Some(uncounted(2));
    // 6,000; 6,000 + 2 * 2,024; and the unreported idle worker at 6,000.
    assert_eq!(resident_scores(&rw, &pool), [1.0, 0.0, 1.0]);
}

#[test]
fn a_worker_without_resident_tokens_is_priced_between_two_reporting_peers() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 1), candidate(1, 2), candidate(2, 1)];
    pool[0].load = Some(resident(1, 5_000));
    pool[1].load = Some(uncounted(2));
    pool[2].load = Some(resident(1, 13_096));
    assert_eq!(resident_scores(&rw, &pool), [1.0, 0.5, 0.0]);
}

#[test]
fn with_no_survivor_reporting_resident_tokens_the_in_flight_count_decides() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 3), candidate(1, 1), candidate(2, 2)];
    pool[0].load = Some(uncounted(3));
    assert_eq!(resident_scores(&rw, &pool), [0.0, 1.0, 0.5]);
}

#[test]
fn an_idle_report_without_the_count_makes_no_reporting_peer() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 30), candidate(1, 1)];
    pool[0].load = Some(uncounted(0));
    pool[1].load = Some(uncounted(1));
    assert_eq!(resident_scores(&rw, &pool), [0.0, 1.0]);
}

#[test]
fn a_count_of_zero_is_not_a_report_without_the_count() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 1), candidate(1, 0)];
    pool[0].load = Some(resident(1, 5_000));
    pool[1].load = Some(resident(0, 0));
    assert_eq!(resident_scores(&rw, &pool), [0.0, 1.0]);
    pool[1].load = Some(uncounted(0));
    assert_eq!(resident_scores(&rw, &pool), [1.0, 1.0]);
    pool[1] = candidate(1, 1);
    pool[1].load = Some(resident(1, 0));
    assert_eq!(resident_scores(&rw, &pool), [0.0, 1.0]);
}

#[test]
fn equal_resident_work_ties_and_a_token_apart_does_not() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 1), candidate(1, 1), candidate(2, 1)];
    pool[0].load = Some(resident(1, 5_000));
    pool[1].load = Some(resident(1, 5_000));
    pool[2].load = Some(resident(1, 5_001));
    let mut scores = [0.0f32; 3];
    let band = rw.score(&RequestFacts::default(), &pool, &kept(3), &mut scores);
    assert_eq!(scores, [1.0, 1.0, 0.0]);
    assert!(band.0 < 1.0, "{band:?}");
    let mut picks = [0usize; 3];
    for seed in 0..300u64 {
        let facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        let mut out = Targets::new();
        Best.pick(&facts, &pool, &kept(3), &scores, band, &mut out);
        picks[out.first().map(|t| t.position).unwrap_or(0) as usize] += 1;
    }
    assert!(picks[0] > 100 && picks[1] > 100, "{picks:?}");
    assert_eq!(picks[2], 0, "{picks:?}");
}

fn reported_cost_reference(
    rw: &ResidentWork,
    in_flight: u32,
    r: &LoadRow,
    credit_tokens: u64,
    credit_requests: u64,
) -> f32 {
    let reported = u64::from(r.running) + u64::from(r.queued);
    let unaccounted = u64::from(in_flight).saturating_sub(reported + credit_requests);
    let resident = r.resident_tokens as f32;
    let mean_prefill = rw.mean_prefill_tokens as f32;
    let mean_context = if r.running > 0 {
        resident / r.running as f32
    } else {
        mean_prefill
    };
    let unaccounted_work = unaccounted as f32 * mean_context;
    let queued_work = if r.queued > 0 {
        let queued_floor = u64::from(r.queued) as f32 * mean_context.max(mean_prefill);
        (r.waiting_uncached_tokens as f32).max(queued_floor)
    } else {
        0.0
    };
    let requests = reported + credit_requests + unaccounted;
    resident
        + credit_tokens as f32
        + (unaccounted_work + queued_work)
        + rw.request_tokens as f32 * requests as f32
}

#[test]
fn reported_cost_is_bit_identical_to_its_reference() {
    let reports: Vec<LoadRow> = [0, 1, 11, u32::MAX]
        .into_iter()
        .flat_map(|running| {
            [0, 1, 8_191, u32::MAX].into_iter().flat_map(move |queued| {
                [0, 1, 3_000, u32::MAX]
                    .into_iter()
                    .flat_map(move |resident_tokens| {
                        [0, 8_192, u32::MAX].map(move |waiting_uncached_tokens| LoadRow {
                            queued,
                            waiting_uncached_tokens,
                            ..resident(running, resident_tokens)
                        })
                    })
            })
        })
        .collect();
    let credits: Vec<(u64, u64)> = [0, 1, 1 << 40]
        .into_iter()
        .flat_map(|tokens| [0, 1, 1 << 33].map(move |requests| (tokens, requests)))
        .collect();
    let mut rows_by_unaccounted = [0usize; 2];
    for (request_tokens, mean_prefill_tokens) in [(0, 0), (0, 1_024), (1_024, 0), (1_024, 1_024)] {
        let rw = ResidentWork {
            mean_prefill_tokens,
            ..ResidentWork::new(request_tokens)
        };
        for r in &reports {
            let reported = u64::from(r.running) + u64::from(r.queued);
            for in_flight in [0, 1, 5, 40, u32::MAX] {
                for &(tokens, requests) in &credits {
                    rows_by_unaccounted[usize::from(u64::from(in_flight) > reported + requests)] +=
                        1;
                    assert_eq!(
                        rw.reported_cost(in_flight, r, tokens, requests).to_bits(),
                        reported_cost_reference(&rw, in_flight, r, tokens, requests).to_bits(),
                        "{in_flight} in flight, {r:?}, {tokens} tokens over {requests} held"
                    );
                }
            }
        }
    }
    assert!(
        rows_by_unaccounted.iter().all(|&rows| rows > 0),
        "{rows_by_unaccounted:?}"
    );
}

fn fold_word(digest: u64, word: u64) -> u64 {
    word.to_le_bytes().into_iter().fold(digest, |h, byte| {
        (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn resident_work_scores_are_bit_identical_seed_for_seed() {
    const PINNED: u64 = 0xb610_08fd_4f8a_57dd;
    let mut digest = 0xcbf2_9ce4_8422_2325;
    for seed in 0..64u64 {
        let mut draw = Draw::new(seed);
        let rw = ResidentWork::new(draw.below(4_000) as u32);
        let rows = 1 + draw.below(600);
        let pool: Vec<Candidate> = (0..rows as u32)
            .map(|position| {
                let mut row = candidate(position, draw.below(64) as u32);
                row.dp_rank = draw.below(2) as u16;
                row.load_sampled_at_micros = draw.below(4) as u64 * 1_000;
                row.load = match draw.below(8) {
                    0 => None,
                    1 => Some(uncounted(draw.below(16) as u32)),
                    _ => Some(LoadRow {
                        queued: draw.below(8) as u32,
                        ..resident(draw.below(16) as u32, draw.below(40_000) as u32)
                    }),
                };
                row
            })
            .collect();
        for _ in 0..1 + draw.below(rows) {
            let lease = Lease {
                issued_micros: 500 + draw.below(3) as u64 * 1_000,
                tokens: draw.below(3_000) as u32,
                ..Lease::default()
            };
            let to = &pool[draw.below(rows)];
            rw.on_dispatched(&lease, &target_of(to), Side::Single, 0);
        }
        let facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        for _ in 0..2 {
            let mut scores = vec![0.0f32; rows];
            let band = rw.score(&facts, &pool, &kept(rows as u32), &mut scores);
            let mut picked = Targets::new();
            Best.pick(
                &facts,
                &pool,
                &kept(rows as u32),
                &scores,
                band,
                &mut picked,
            );
            digest = scores
                .iter()
                .fold(digest, |d, score| fold_word(d, u64::from(score.to_bits())));
            digest = fold_word(digest, u64::from(band.0.to_bits()));
            digest = fold_word(
                digest,
                picked.first().map_or(u64::MAX, |t| u64::from(t.position)),
            );
        }
    }
    assert_eq!(digest, PINNED);
}

#[test]
fn the_session_scorer_reads_the_rows_own_bit() {
    let mut pool = [candidate(0, 0), candidate(1, 0), candidate(2, 0)];
    let facts = RequestFacts::default();
    let mut scores = [0.0f32; 3];
    SessionAffinity.score(&facts, &pool, &kept(3), &mut scores);
    assert_eq!(scores, [0.0, 0.0, 0.0]);
    pool[1].session_hit = true;
    SessionAffinity.score(&facts, &pool, &kept(3), &mut scores);
    assert_eq!(scores, [0.0, 1.0, 0.0]);
    let mut scores = [0.0f32; 2];
    SessionAffinity.score(&facts, &pool, &[1, 2], &mut scores);
    assert_eq!(scores, [1.0, 0.0]);
}

#[test]
fn session_affinity_scores_preferred_over_failover_and_duplicate_failover_ids() {
    assert!(SessionAffinity.reads_session_pins());
    assert!(!LeastRequests.reads_session_pins());

    let mut pool = [
        candidate(0, 0),
        candidate(1, 0),
        candidate(2, 0),
        candidate(3, 0),
    ];
    let (id1, id2) = (pool[1].id, pool[2].id);

    let mut scores = [0.0f32; 4];
    score_session_affinity([id2, WorkerId(0)], &pool, &kept(4), &mut scores);
    assert_eq!(scores, [0.0, 0.0, 1.0, 0.0]);

    score_session_affinity([id2, id1], &pool, &kept(4), &mut scores);
    assert_eq!(scores, [0.0, 0.0, 1.0, 0.0]);

    let mut sub = [0.0f32; 3];
    score_session_affinity([id2, id1], &pool, &[0, 1, 3], &mut sub);
    assert_eq!(sub, [0.0, 1.0, 0.0]);

    pool[3].id = id1;
    score_session_affinity([id2, id1], &pool, &kept(4), &mut scores);
    assert_eq!(scores, [0.0, 0.0, 1.0, 0.0]);

    score_session_affinity([id2, id1], &pool, &[0, 1, 3], &mut sub);
    assert_eq!(sub, [0.0, 1.0, 1.0]);
}
