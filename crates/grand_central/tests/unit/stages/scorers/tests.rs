use parking_lot::Mutex;

use super::*;
use crate::{
    document::spec::{LeastCostParams, WarmupSliceParams},
    engine::{
        decision::{Pick, Targets},
        framework::{Picker, Shortlist},
        view::{Health, LoadRow},
    },
    policies::cache_aware::{Gates, WarmupSlice},
    stages::pickers::{target_of, Best},
    tracking::lease::{EventKind, TransportClass},
    Draw,
};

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

/// A request unlike the default one ([`RequestFacts::default`]) in every
/// fact but its seed and the decision's instant, which are `seed` and
/// `now_micros`. A stage that says it reads no other fact of a request
/// ([`Scorer::reads_request`], [`Picker::reads_request`]) answers this
/// request as it answers the default one of that seed and instant.
///
/// Written with no base: a fact the record gains is stated here before
/// the crate's cases build.
pub(crate) fn unlike_the_default(seed: u64, now_micros: u64) -> RequestFacts<'static> {
    use crate::{
        engine::view::{
            AffinityFacts, AffinityRows, HashKind, Header, Identity, MediaCounts, ModelFingerprint,
            Phase,
        },
        load::signals::SignalCells,
        policies::consistent_hashing::LentRing,
    };

    /// A ring that puts every key at one position and names no worker.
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
        held_blocks: 2,
        decode_kv: None,
    }
}

#[test]
fn a_report_age_limit_preserves_the_stages_methods() {
    #[derive(Debug, Default)]
    struct ProbeState {
        events: Mutex<Vec<EventKind>>,
    }

    impl DecisionScope for ProbeState {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    #[derive(Clone, Debug, Default)]
    struct Probe(Arc<ProbeState>);

    impl Lifecycle for Probe {
        fn on_decision_issued(&self, _: &Lease, _: &Decision) {
            self.0.events.lock().push(EventKind::Issued);
        }
        fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
            self.0.events.lock().push(EventKind::Dispatched);
        }
        fn on_completed(&self, _: &Lease, _: &Outcome) {
            self.0.events.lock().push(EventKind::Completed);
        }
        fn on_released(&self, _: &Lease, _: ReleaseReason) {
            self.0.events.lock().push(EventKind::Released);
        }
        fn on_membership(&self, _: &Membership<'_>) {
            self.0.events.lock().push(EventKind::Membership);
        }
        fn on_signal(&self, _: &Signal<'_>) {
            self.0.events.lock().push(EventKind::Signal);
        }
        fn keeps_loads(&self) -> bool {
            true
        }
        fn needs_lifecycle(&self) -> bool {
            true
        }
        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            Some(self)
        }
    }

    impl Scorer for Probe {
        fn name(&self) -> &'static str {
            "probe"
        }
        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.score_with(facts, candidates, kept, out, |row| row.load.as_ref())
        }
        fn score_front(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            asked: &[u32],
            out: &mut [f32],
        ) -> (TieBand, ScoreFront) {
            self.score_front_with(facts, candidates, kept, asked, out, |row| row.load.as_ref())
        }
        fn row_wise(&self) -> bool {
            true
        }
        fn weighs_every_holder(&self) -> bool {
            true
        }
        fn front_wise(&self) -> bool {
            true
        }
        fn orders_by_its_rows(&self) -> bool {
            true
        }
        fn orders_by_its_rows_at(&self, phase: Phase) -> bool {
            phase == Phase::Prefill
        }
        fn owns(&self) -> bool {
            true
        }
        fn own(
            &self,
            _: &RequestFacts<'_>,
            _: &PoolFacts<'_>,
            candidates: &[Candidate],
            keep: &mut dyn FnMut(&Candidate) -> bool,
            kept: &mut Vec<u32>,
        ) -> bool {
            kept.extend(
                candidates
                    .iter()
                    .filter(|row| keep(row))
                    .map(|row| row.position),
            );
            !kept.is_empty()
        }
        fn spread(&self) -> ScoreSpread {
            ScoreSpread::Levels(1.0)
        }
        fn needs(&self) -> Needs {
            Needs {
                loads: true,
                ..Needs::default()
            }
        }
        fn reads_request(&self) -> bool {
            false
        }
        fn balances_load_against_affinity(&self) -> bool {
            true
        }
        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self.0.as_ref())
        }
        fn refuses_by_reports(&self) -> bool {
            false
        }
        fn warm_up_rule(&self) -> Option<WarmUpRule> {
            WarmupSlice::new(&WarmupSliceParams::default(), Gates::default()).warm_up_rule()
        }
        fn states_overlap(&self) -> bool {
            true
        }
        fn said(&self, _: &RequestFacts<'_>, _: &[Candidate], row: u32) -> Overlap {
            Overlap {
                blocks: 3,
                of: 5 + row as u16,
                ..Overlap::default()
            }
        }
        fn reads_session_pins(&self) -> bool {
            true
        }
    }

    impl ReadsLoad for Probe {
        fn score_with(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
            load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        ) -> TieBand {
            for (slot, &index) in out.iter_mut().zip(kept) {
                *slot = if load(&candidates[index as usize]).is_some() {
                    1.0
                } else {
                    0.0
                };
            }
            TieBand(0.0625)
        }
        fn score_front_with(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            _: &[u32],
            asked: &[u32],
            out: &mut [f32],
            load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        ) -> (TieBand, ScoreFront) {
            let band = self.score_with(facts, candidates, asked, out, load);
            (band, ScoreFront::of(self.spread(), out))
        }
    }

    let bare = Probe::default();
    let wrapped = with_load_report_age_limit(bare.clone(), Some(37));
    let facts = RequestFacts {
        now_micros: 71_337,
        ..RequestFacts::default()
    };
    let mut rows = [candidate(0, 0), candidate(1, 0)];
    rows[1].load = Some(LoadRow::default());
    rows[1].load_sampled_at_micros = facts.now_micros;
    let score = |stage: &dyn Scorer| {
        let mut out = [0.0; 2];
        let band = stage.score(&facts, &rows, &[0, 1], &mut out);
        (band, out)
    };
    let score_front = |stage: &dyn Scorer| {
        let mut out = [0.0];
        let front = stage.score_front(&facts, &rows, &[0, 1], &[1], &mut out);
        (front, out)
    };
    let own = |stage: &dyn Scorer| {
        let mut kept = Vec::new();
        let owns = stage.own(
            &facts,
            &PoolFacts::default(),
            &rows,
            &mut |row| row.load.is_some(),
            &mut kept,
        );
        (owns, kept)
    };
    assert_eq!(wrapped.name(), bare.name());
    assert_eq!(score(wrapped.as_ref()), score(&bare));
    assert_eq!(score_front(wrapped.as_ref()), score_front(&bare));
    assert_eq!(wrapped.row_wise(), bare.row_wise());
    assert!(bare.weighs_every_holder());
    assert!(wrapped.weighs_every_holder());
    assert_eq!(wrapped.front_wise(), bare.front_wise());
    assert!(bare.orders_by_its_rows());
    assert!(wrapped.orders_by_its_rows());
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        assert_eq!(
            wrapped.orders_by_its_rows_at(phase),
            bare.orders_by_its_rows_at(phase),
            "{phase:?}"
        );
    }
    assert_eq!(wrapped.owns(), bare.owns());
    assert_eq!(own(wrapped.as_ref()), own(&bare));
    assert_eq!(wrapped.spread(), bare.spread());
    assert_eq!(wrapped.needs(), bare.needs());
    // The limit reads the decision's instant and no fact of the request:
    // what is read of a request under it is what its stage reads.
    assert!(!bare.reads_request());
    assert!(!wrapped.reads_request());
    assert!(bare.balances_load_against_affinity());
    assert!(wrapped.balances_load_against_affinity());
    assert!(std::ptr::addr_eq(
        wrapped.scope().expect("the scope"),
        bare.scope().expect("the scope")
    ));
    assert_eq!(wrapped.refuses_by_reports(), bare.refuses_by_reports());
    assert_eq!(wrapped.warm_up_rule(), bare.warm_up_rule());
    assert_eq!(wrapped.states_overlap(), bare.states_overlap());
    assert_eq!(wrapped.said(&facts, &rows, 1), bare.said(&facts, &rows, 1));
    assert!(bare.reads_session_pins());
    assert!(wrapped.reads_session_pins());
    assert_eq!(wrapped.keeps_loads(), bare.keeps_loads());
    assert_eq!(wrapped.needs_lifecycle(), bare.needs_lifecycle());
    // The part that hears on is the wrapped stage's, through the limit
    // and through the box: a wrapper that did not forward the call would
    // lose the part in silence.
    assert!(bare.lasting_part().is_some());
    assert!(wrapped.lasting_part().is_some());

    let tell = |stage: &dyn Scorer| {
        let lease = Lease::default();
        let target = target_of(&rows[1]);
        stage.on_decision_issued(&lease, &Decision::Pick(Pick::default()));
        stage.on_dispatched(&lease, &target, Side::Single, 23);
        stage.on_completed(
            &lease,
            &Outcome {
                side: Side::Single,
                served: target.id,
                status: 200,
                class: TransportClass::Ok,
                ttft_micros: 0,
                tokens_in: 0,
                tokens_out: 0,
                duration_micros: 0,
                tokens_cached: 0,
            },
        );
        stage.on_released(&lease, ReleaseReason::Abandoned);
        stage.on_membership(&Membership::Added(target.id));
        stage.on_signal(&Signal::Health {
            worker: target.id,
            health: Health::default(),
        });
        std::mem::take(&mut *bare.0.events.lock())
    };
    assert_eq!(tell(wrapped.as_ref()), tell(&bare));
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
            stage.collect_costs(&facts, &rows, &kept, &mut costs, |row| row.load.as_ref());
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
            |row| row.load.as_ref(),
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

/// The costs find the same ends by either way: a few rows are compared
/// one by one, many are folded, and a cost that is no number moves
/// neither end. So the same costs score the same bits among a few
/// rows and among many.
#[test]
fn a_few_costs_and_many_find_the_same_ends() {
    // The cost that is no number stands last: no cost behind it could
    // take an end back from it.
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

/// The engine's order around a picker: the set it compares, that set's
/// scores from `scores_of`, the pick, then the survivors it passed over
/// as alternates. The positions of the targets come back, in order.
pub(crate) fn picked(
    picker: &dyn Picker,
    facts: &RequestFacts<'_>,
    pool: &[Candidate],
    scores_of: &dyn Fn(&[u32]) -> Vec<f32>,
) -> Vec<u32> {
    picked_within(picker, facts, pool, scores_of, TieBand::NORMALIZED)
}

/// [`picked`] under a tie band of the caller's.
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

/// `least-requests` reads each row it is handed alone, so it may be handed
/// the rows a picker drew: rows in a draw's order score as the same rows
/// handed ascending, row for row. The counts are normalized over the rows
/// handed, and a row that is not handed moves no score.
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
    // The rows of 4, 6 and 2 requests: the span is theirs, whatever the
    // rows of 0 and of 30 hold.
    assert_eq!(score(&[1, 3, 4]), [0.5, 0.0, 1.0]);
    assert_eq!(score(&[4, 1, 3]), [1.0, 0.5, 0.0]);
    assert_eq!(score(&[3, 4, 1]), [0.0, 1.0, 0.5]);
}

/// `least-requests` costs the rows it is handed by their counts in flight.
/// Of the request it scores for it reads no fact, and it says so
/// ([`Scorer::reads_request`]). So two requests that differ in every fact
/// but their seed and the decision's instant are scored alike, over rows of
/// three counts.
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
    // The rows are told apart: the costs are no one level.
    assert_eq!(scores, [0.0, 1.0, 0.5]);
}

/// `fewest-sessions` reads each row it is handed alone, so it may be handed
/// the rows a picker drew: rows in a draw's order score as the same rows
/// handed ascending, row for row. The counts of session keys are
/// normalized over the rows handed, and a row that is not handed moves no
/// score. A row's requests in flight move none either.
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
    // The rows of 4, 6 and 2 keys: the span is theirs, whatever the rows of
    // none and of 30 hold.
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

/// A report that counts resident tokens.
fn resident(running: u32, resident_tokens: u32) -> LoadRow {
    LoadRow {
        running,
        resident_tokens,
        resident_counted: true,
        ..LoadRow::default()
    }
}

/// A report of an engine that does not count them.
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

/// The request's price is part of the comparison: a worker holding fewer
/// tokens over more requests loses once a request is priced high enough.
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
    // A queued request is held as a running one is.
    let queued = LoadRow {
        queued: 1,
        ..resident(1, 6_000)
    };
    assert_eq!(
        cheap.reported_cost(pool[0].in_flight, &queued, 0, 0),
        8_000.0
    );
}

/// A dispatch the report does not reflect yet adds its prompt and one
/// request's price; a report sampled after it releases both.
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

    // A removed worker leaves no credit behind.
    rw.on_dispatched(&lease, &target_of(&pool[1]), Side::Single, 0);
    rw.on_membership(&Membership::Removed(pool[1].id));
    assert_eq!(rw.held_at(pool[1].id, 0), 0);
}

/// The resident-work stage credits a dispatch of no stated size at its
/// mean prefill, the crate's default: credited at no tokens, the worker
/// would still read cheaper than its peer.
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

/// A dispatch of text alone states no size to the resident-work stage
/// either: it is credited at the stage's mean prefill, and nothing is
/// read of its text's bytes.
#[test]
fn resident_work_credits_a_dispatch_of_text_alone_at_its_mean_prefill() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 0), candidate(1, 0)];
    pool[0].load = Some(resident(1, 2_000));
    pool[0].load_sampled_at_micros = 1_000;
    pool[1].load = Some(resident(1, 4_000));
    pool[1].load_sampled_at_micros = 1_000;
    // 40 bytes of text: 10 tokens by the bytes over four.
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

/// A report releases the dispatches it reflects whether or not the score
/// reads their credit. A rank whose report counts no resident tokens
/// scores from its peers, and holds a dispatch only until a report
/// sampled after it.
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

/// A credit is its rank's: a dispatch to rank 1 of a worker prices that
/// rank's row and leaves rank 0's alone.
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

/// The mean context is the resident tokens over the requests the report
/// holds, the queued with the running: 8,000 tokens over two running and
/// two queued price the one request in transit at 2,000.
#[test]
fn the_mean_context_counts_the_queued_requests_with_the_running() {
    let rw = ResidentWork::new(1_000);
    let busy = candidate(0, 5);
    let row = LoadRow {
        queued: 2,
        ..resident(2, 8_000)
    };
    assert_eq!(
        rw.reported_cost(busy.in_flight, &row, 0, 0),
        8_000.0 + 2_000.0 + 5.0 * 1_000.0
    );
}

/// The band is the scorer's own, on its score in tokens, and not the
/// plain band of a normalized score: with one worker two million tokens
/// behind, two workers a token apart are still not a tie.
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

/// The requests the host holds beyond the report and the credit are in
/// transit: each is priced at the worker's mean context and at the
/// request price; a worker that reports nothing held prices them at the
/// mean prefill.
#[test]
fn resident_work_prices_the_requests_in_transit_at_the_workers_mean_context() {
    let rw = ResidentWork::new(1_000);
    let busy = candidate(0, 5);
    // Two reported requests hold 8,000 tokens, a mean context of 4,000;
    // three more are in transit.
    assert_eq!(
        rw.reported_cost(busy.in_flight, &resident(2, 8_000), 0, 0),
        8_000.0 + 3.0 * 4_000.0 + 5.0 * 1_000.0
    );
    // One of the three is a credited dispatch of 1,500 tokens.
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

/// A worker whose report does not count resident tokens, or that has no
/// report, starts from the best reporting peer and adds its in-flight
/// requests, each at the mean prefill and the request price.
#[test]
fn a_worker_without_resident_tokens_scores_from_the_best_reporting_peer() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 1), candidate(1, 2), candidate(2, 0)];
    pool[0].load = Some(resident(1, 5_000));
    pool[1].load = Some(uncounted(2));
    // 6,000; 6,000 + 2 * 2,024; and the unreported idle worker at 6,000.
    assert_eq!(resident_scores(&rw, &pool), [1.0, 0.0, 1.0]);
}

/// The peer it starts from is the best one, not the worst, and each of
/// its requests in flight costs the mean prefill and the request price:
/// between a peer at 6,000 and a peer at 14,096, two requests in flight
/// put it at 6,000 + 2 * 2,024, the exact middle.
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

/// In a fleet whose engines do not count resident tokens, a report that
/// reads idle is no reporting peer: the in-flight count decides, and the
/// worker the host holds thirty requests on does not take the next one.
#[test]
fn an_idle_report_without_the_count_makes_no_reporting_peer() {
    let rw = ResidentWork::new(1_000);
    let mut pool = [candidate(0, 30), candidate(1, 1)];
    pool[0].load = Some(uncounted(0));
    pool[1].load = Some(uncounted(1));
    assert_eq!(resident_scores(&rw, &pool), [0.0, 1.0]);
}

/// A count of zero and no count are two reports. The idle worker of an
/// engine that counts resident tokens scores least, and so does one
/// whose running request has nothing resident yet; the idle worker of an
/// engine that does not count them ties with the best reporting peer.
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

/// Equal work is one tie, and a token apart is not: the band is the
/// least-load scorer's, on a score in tokens.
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

/// The resident work as costed when every row took its mean context.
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
    let mean_context = if reported > 0 {
        resident / reported as f32
    } else {
        rw.mean_prefill_tokens as f32
    };
    let requests = reported + credit_requests + unaccounted;
    resident
        + credit_tokens as f32
        + unaccounted as f32 * mean_context
        + rw.request_tokens as f32 * requests as f32
}

#[test]
fn reported_cost_is_bit_identical_to_its_reference() {
    let reports: Vec<LoadRow> = [0, 1, 11, u32::MAX]
        .into_iter()
        .flat_map(|running| {
            [0, 1, 8_191, u32::MAX].into_iter().flat_map(move |queued| {
                [0, 1, 3_000, u32::MAX].map(move |resident_tokens| LoadRow {
                    queued,
                    ..resident(running, resident_tokens)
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

/// Folds `word`'s bytes into `digest` by FNV-1a.
fn fold_word(digest: u64, word: u64) -> u64 {
    word.to_le_bytes().into_iter().fold(digest, |h, byte| {
        (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The scores, bands and picks of seeded pools fold to the digest pinned on the scorer before.
#[test]
fn resident_work_scores_are_bit_identical_seed_for_seed() {
    const PINNED: u64 = 0xdbae_817d_b9d5_1195;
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
        // The second pass reads what the first left held.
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
    // The scorer is handed the rows kept: a row is read by its index.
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

    // Single preferred pin scores 1.0.
    let mut scores = [0.0f32; 4];
    score_session_affinity([id2, WorkerId(0)], &pool, &kept(4), &mut scores);
    assert_eq!(scores, [0.0, 0.0, 1.0, 0.0]);

    // When both preferred and failover survive, preferred wins and failover clears to 0.0.
    score_session_affinity([id2, id1], &pool, &kept(4), &mut scores);
    assert_eq!(scores, [0.0, 0.0, 1.0, 0.0]);

    // When preferred is filtered out, failover scores 1.0.
    let mut sub = [0.0f32; 3];
    score_session_affinity([id2, id1], &pool, &[0, 1, 3], &mut sub);
    assert_eq!(sub, [0.0, 1.0, 0.0]);

    // Duplicate rows sharing the failover id are all cleared when preferred survives.
    pool[3].id = id1;
    score_session_affinity([id2, id1], &pool, &kept(4), &mut scores);
    assert_eq!(scores, [0.0, 0.0, 1.0, 0.0]);

    // Without preferred, duplicate failover rows both score 1.0.
    score_session_affinity([id2, id1], &pool, &[0, 1, 3], &mut sub);
    assert_eq!(sub, [0.0, 1.0, 1.0]);
}
