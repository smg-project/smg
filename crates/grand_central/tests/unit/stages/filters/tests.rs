use super::*;
use crate::{
    engine::view::Health,
    stages::scorers::tests::{candidate, kept},
};

/// The five filters of `filters.rs` a set names, by bit: what the cases of the
/// folded test walk, here and in the engine's.
pub(crate) fn filters_of(set: u8) -> Vec<Box<dyn Filter>> {
    let all: [fn() -> Box<dyn Filter>; 5] = [
        || Box::new(Healthy),
        || Box::new(NotOverloaded),
        || Box::new(HasCapacity),
        || Box::new(HasRoom),
        || Box::new(NotTried),
    ];
    (0..all.len())
        .filter(|bit| set & (1 << bit) != 0)
        .map(|bit| all[bit]())
        .collect()
}

#[test]
fn the_filters_read_their_bits() {
    let facts = RequestFacts::default();
    let cx = Constraints::default();
    let mut c = candidate(0, 0);
    assert!(Healthy.keep(&facts, &c, &cx));
    for down in [
        Health {
            healthy: false,
            ..c.health
        },
        Health {
            breaker_open: true,
            ..c.health
        },
        Health {
            stalled: true,
            ..c.health
        },
        Health {
            draining: true,
            ..c.health
        },
    ] {
        let unroutable = Candidate { health: down, ..c };
        assert!(!Healthy.keep(&facts, &unroutable, &cx));
    }
    assert!(NotOverloaded.keep(&facts, &c, &cx));
    c.health.overloaded = true;
    assert!(!NotOverloaded.keep(&facts, &c, &cx));
    let lifted = Constraints {
        overload_lifted: true,
        ..cx
    };
    assert!(NotOverloaded.keep(&facts, &c, &lifted));
    assert!(!HasCapacity.keep(&facts, &c, &cx));
    c.has_capacity = true;
    assert!(HasCapacity.keep(&facts, &c, &cx));
    assert!(!HasRoom.keep(&facts, &c, &cx));
    c.has_room = true;
    assert!(HasRoom.keep(&facts, &c, &cx));
    let tried = [c.id];
    let retry = RequestFacts {
        tried: &tried,
        ..facts
    };
    assert!(!NotTried.keep(&retry, &c, &cx));
    let excluded = Constraints {
        excluded: &tried,
        ..cx
    };
    assert!(!NotTried.keep(&facts, &c, &excluded));
    assert!(NotTried.soft() && HasRoom.soft() && !Healthy.soft() && !HasCapacity.soft());

    let pool = [c];
    let mut kept = vec![0];
    NotTried.retain(&facts, &pool, &cx, &mut kept);
    assert_eq!(kept, [0]);
    NotTried.retain(&facts, &pool, &excluded, &mut kept);
    assert!(kept.is_empty());
    kept.push(0);
    NotTried.retain(&retry, &pool, &cx, &mut kept);
    assert!(kept.is_empty());
}

#[test]
fn a_profiles_filters_as_one_row_test_answer_as_each_filter_asked() {
    // One row every filter keeps, then a row each refusal takes alone:
    // the four health bits, the overload bit, the capacity bit, the
    // room bit, a row the request tried, one the host excluded and one
    // the host's mask names.
    let mut pool: Vec<Candidate> = (0..11)
        .map(|position| Candidate {
            has_capacity: true,
            has_room: true,
            ..candidate(position, 0)
        })
        .collect();
    // The ready row holds the session hit: a flag of the row's word that
    // none of these filters reads.
    pool[0].session_hit = true;
    pool[1].health.healthy = false;
    pool[2].health.breaker_open = true;
    pool[3].health.stalled = true;
    pool[4].health.draining = true;
    pool[5].health.overloaded = true;
    pool[6].has_capacity = false;
    pool[7].has_room = false;
    let (tried, excluded, mask) = ([pool[8].id], [pool[9].id], [10u32]);
    let facts = RequestFacts {
        tried: &tried,
        ..RequestFacts::default()
    };
    let plain = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    let lifted = Constraints {
        overload_lifted: true,
        ..plain
    };
    let scopes = [
        plain,
        lifted,
        Constraints {
            stalled: &mask,
            ..plain
        },
        Constraints {
            stalled: &mask,
            ..lifted
        },
    ];
    let mut refused = [0u32; 11];
    for set in 0..32u8 {
        let filters = filters_of(set);
        let tests = RowTests::of(&filters).expect("the filters of this file fold");
        for cx in &scopes {
            let masked = tests.masked(cx);
            assert_eq!(
                masked,
                set & 1 != 0 && !cx.stalled.is_empty(),
                "set {set:#07b}"
            );
            for c in &pool {
                let each = filters.iter().all(|f| f.keep(&facts, c, cx));
                let folded = tests.keeps(&facts, c, cx) && !(masked && cx.masks(c.position));
                assert_eq!(folded, each, "set {set:#07b}, row {}, {cx:?}", c.position);
                refused[c.position as usize] += u32::from(!each);
                // The set less its soft tests answers as the filters that
                // say they are hard, each asked.
                let mut hard = filters.iter().filter(|f| !f.soft());
                let each = hard.all(|f| f.keep(&facts, c, cx));
                let folded = tests.hard().keeps(&facts, c, cx) && !(masked && cx.masks(c.position));
                assert_eq!(folded, each, "hard: set {set:#07b}, row {}", c.position);
            }
        }
    }
    // The ready row is kept under every set and scope, and each other
    // row is refused under some.
    assert_eq!(refused[0], 0);
    assert!(refused[1..].iter().all(|&times| times > 0), "{refused:?}");
}

#[test]
fn a_rows_eight_flags_are_one_word() {
    use std::{array, mem::offset_of};
    // Every flag of the health record is named: one it gains does not
    // compile here until `row_word`'s packing and the masks are looked
    // at again.
    let none = Health::default();
    let Health {
        healthy: _,
        breaker_open: _,
        stalled: _,
        draining: _,
        overloaded: _,
    } = none;
    // `row_word` is one load only while these eight bytes sit side by
    // side in the row, in the word's order.
    let at = offset_of!(Candidate, health);
    assert_eq!(
        [
            at + offset_of!(Health, healthy),
            at + offset_of!(Health, breaker_open),
            at + offset_of!(Health, stalled),
            at + offset_of!(Health, draining),
            at + offset_of!(Health, overloaded),
            offset_of!(Candidate, session_hit),
            offset_of!(Candidate, has_capacity),
            offset_of!(Candidate, has_room),
        ],
        array::from_fn::<usize, 8, _>(|i| at + i),
    );
    // And the word holds each flag in its own byte, in that order.
    let health = |health| Candidate {
        health,
        ..Candidate::default()
    };
    let alone = [
        health(Health {
            healthy: true,
            ..none
        }),
        health(Health {
            breaker_open: true,
            ..none
        }),
        health(Health {
            stalled: true,
            ..none
        }),
        health(Health {
            draining: true,
            ..none
        }),
        health(Health {
            overloaded: true,
            ..none
        }),
        Candidate {
            session_hit: true,
            ..Candidate::default()
        },
        Candidate {
            has_capacity: true,
            ..Candidate::default()
        },
        Candidate {
            has_room: true,
            ..Candidate::default()
        },
    ];
    for (place, row) in alone.iter().enumerate() {
        assert_eq!(row_word(row), 1 << (8 * place), "flag {place}");
    }
}

#[test]
fn a_filter_of_a_hosts_folds_its_profile_into_no_row_test() {
    /// A host's filter around the health filter: the same word on every
    /// row, and a type the engine does not hold.
    #[derive(Debug)]
    struct Hosted(Healthy);
    impl Filter for Hosted {
        fn name(&self) -> &'static str {
            self.0.name()
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
            self.0.keep(facts, c, cx)
        }
    }
    assert!(RowTests::of(&[]).is_some(), "no filter keeps every row");
    let mut filters = filters_of(0b10011);
    assert!(RowTests::of(&filters).is_some());
    filters.insert(1, Box::new(Hosted(Healthy)));
    assert_eq!(RowTests::of(&filters), None);
}

#[test]
fn the_healthy_filter_reads_the_hosts_mask_beside_the_rows_own_bits() {
    let facts = RequestFacts::default();
    let mut pool: Vec<Candidate> = (0..6).map(|position| candidate(position, 0)).collect();
    pool[4].health.breaker_open = true;
    let mask = [1u32, 3];
    let cx = Constraints {
        stalled: &mask,
        ..Constraints::default()
    };
    assert!(!cx.masks(0) && cx.masks(1) && cx.masks(3) && !cx.masks(4));
    // Row by row and over the whole pool, one answer: a row's own bits
    // refuse it, and so does the mask.
    let row_by_row: Vec<u32> = pool
        .iter()
        .filter(|row| Healthy.keep(&facts, row, &cx))
        .map(|row| row.position)
        .collect();
    let mut whole = kept(6);
    Healthy.retain(&facts, &pool, &cx, &mut whole);
    assert_eq!(row_by_row, [0, 2, 5]);
    assert_eq!(whole, row_by_row);
    // Under no veto the mask refuses nobody.
    let mut whole = kept(6);
    Healthy.retain(&facts, &pool, &Constraints::default(), &mut whole);
    assert_eq!(whole, [0, 1, 2, 3, 5]);
}

#[test]
fn prefer_labels_matches_with_without_and_combined_bitmasks_preserving_order() {
    let facts = RequestFacts::default();
    let cx = Constraints::default();
    // Labels: bit 0 = a, bit 1 = b.
    let masks = [0b00u64, 0b01, 0b10, 0b11, 0b01, 0b10];
    let pool: Vec<Candidate> = masks
        .iter()
        .enumerate()
        .map(|(pos, &labels)| Candidate {
            labels,
            ..candidate(pos as u32, 0)
        })
        .collect();

    // labels: [a] -> keeps positions with bit 0 set in ascending order.
    let with_a = PreferLabels::new(0b01, 0);
    assert_eq!(with_a.name(), "prefer-labels");
    assert!(with_a.soft());
    assert!(!with_a.row_wise());
    assert!(!with_a.refuses_by_reports());
    assert_eq!(with_a.needs(), Needs::default());
    assert_eq!(RowTests::of(&[Box::new(with_a)]), None);
    let mut k = kept(6);
    with_a.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1, 3, 4]);
    for row in &pool {
        assert_eq!(with_a.keep(&facts, row, &cx), row.labels & 0b01 == 0b01);
    }

    // without: [a] -> keeps positions with bit 0 clear.
    let without_a = PreferLabels::new(0, 0b01);
    let mut k = kept(6);
    without_a.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 2, 5]);

    // labels: [a], without: [b] -> bit 0 set AND bit 1 clear.
    let a_not_b = PreferLabels::new(0b01, 0b10);
    let mut k = kept(6);
    a_not_b.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1, 4]);

    // Soft fallback: when no kept candidate matches, `kept` stands untouched.
    let bit2 = PreferLabels::new(0b100, 0);
    let mut k = vec![1, 3, 5];
    bit2.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1, 3, 5]);
}

#[test]
#[should_panic(expected = "with_mask and without_mask must be disjoint")]
fn prefer_labels_new_rejects_overlapping_masks() {
    let _ = PreferLabels::new(0b01, 0b11);
}

#[test]
fn prefer_labels_never_sheds_under_engine_decide() {
    use crate::{
        document::PolicySpec,
        engine::{PoolFacts, Scratch},
    };

    let spec: PolicySpec = serde_yaml::from_str(
        r"
apiVersion: smg.policy/v1
view:
  labels: [tier=gold]
profiles:
  p:
    filter:
      - healthy
      - prefer-labels:
          labels: [tier=gold]
    score: [least-requests]
    pick: best
bindings:
  - profile: p
",
    )
    .expect("valid yaml");
    let engine = spec.validate().expect("validates");
    // No candidate carries bit 0 (tier=gold); engine must pick rather than shed.
    let fleet: Vec<Candidate> = (0..3)
        .map(|pos| Candidate {
            labels: 0,
            in_flight: pos + 1,
            ..candidate(pos, pos + 1)
        })
        .collect();
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let pool = PoolFacts {
        pool_size: fleet.len() as u32,
        ..PoolFacts::default()
    };
    let decision = engine.decide(
        &facts,
        &pool,
        &fleet,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let picked = decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .map(|target| target.id);
    assert_eq!(picked, Some(fleet[0].id));
}

#[test]
fn prefer_labels_cap_in_flight_spills_over_and_falls_back_softly() {
    let facts = RequestFacts::default();
    let cx = Constraints::default();
    // Preferred = bit 0 (positions 0, 2); non-preferred = positions 1, 3.
    let make_pool = |loads: [u32; 4]| -> Vec<Candidate> {
        [0b1u64, 0, 0b1, 0]
            .into_iter()
            .zip(loads)
            .enumerate()
            .map(|(pos, (labels, in_flight))| Candidate {
                labels,
                ..candidate(pos as u32, in_flight)
            })
            .collect()
    };
    let cap = prefer_labels_capped(
        0b1,
        0,
        HasRoomRule::new(&[(CostTerm::InFlight, 1.0)], 0.0, 0.0, 2.0, 0.0, None),
        Box::new([]),
        None,
        None,
    );
    assert_eq!(cap.name(), "prefer-labels");
    assert!(cap.soft());
    assert!(!cap.row_wise());
    assert!(!cap.refuses_by_reports());
    assert_eq!(cap.needs(), Needs::default());

    // Both preferred workers under cap (< 2): keeps both preferred rows.
    let pool = make_pool([0, 0, 1, 0]);
    let mut k = kept(4);
    cap.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 2]);
    assert!(cap.keep(&facts, &pool[0], &cx));
    assert!(!cap.keep(&facts, &pool[1], &cx));
    assert!(cap.keep(&facts, &pool[2], &cx));

    // One preferred at cap (== 2, strict <), one under cap (1): keeps only open preferred.
    let pool = make_pool([2, 0, 1, 0]);
    let mut k = kept(4);
    cap.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [2]);
    assert!(!cap.keep(&facts, &pool[0], &cx));
    assert!(cap.keep(&facts, &pool[2], &cx));

    // All preferred at/above cap (>= 2): spills over to non-preferred workers in order.
    let pool = make_pool([2, 5, 3, 4]);
    let mut k = kept(4);
    cap.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1, 3]);

    // No preferred worker in `kept`: leaves non-preferred workers untouched.
    let mut k = vec![1, 3];
    cap.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1, 3]);

    // Only preferred workers in `kept` and all saturated: soft fallback keeps them.
    let mut k = vec![0, 2];
    cap.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 2]);
}

#[test]
fn prefer_labels_cap_respects_load_reports_and_max_report_age_ms() {
    let cx = Constraints::default();
    let now = 5_000_000u64; // 5s in micros
    let facts = RequestFacts {
        now_micros: now,
        ..RequestFacts::default()
    };
    let report = |resident_tokens: u32| {
        Some(LoadRow {
            resident_tokens,
            resident_counted: true,
            ..LoadRow::default()
        })
    };
    let cap = prefer_labels_capped(
        0b1,
        0,
        HasRoomRule::new(
            &[(CostTerm::named("load.resident_tokens").expect("term"), 1.0)],
            0.0,
            0.0,
            1_000.0,
            0.0,
            None,
        ),
        Box::new([]),
        None,
        Some(1_000), // 1s max report age
    );
    assert!(cap.needs().loads);
    assert!(!cap.needs().signal_cells);

    // Preferred 0 has stale report (age 2s > 1s); preferred 1 has fresh report under cap;
    // non-preferred 2 is spillover.
    let pool = vec![
        Candidate {
            labels: 0b1,
            load: report(100),
            load_sampled_at_micros: now - 2_000_000,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0b1,
            load: report(800),
            load_sampled_at_micros: now - 500_000,
            ..candidate(1, 0)
        },
        Candidate {
            labels: 0,
            load: report(9_000),
            load_sampled_at_micros: now - 100_000,
            ..candidate(2, 0)
        },
    ];
    let mut k = kept(3);
    cap.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1]);
    assert!(!cap.keep(&facts, &pool[0], &cx));
    assert!(cap.keep(&facts, &pool[1], &cx));

    // When preferred 1 lacks a report or is stale too, spill over to non-preferred 2.
    let mut stale_pool = pool.clone();
    stale_pool[1].load = None;
    let mut k = kept(3);
    cap.retain(&facts, &stale_pool, &cx, &mut k);
    assert_eq!(k, [2]);
}

#[test]
fn prefer_labels_cap_counts_dispatch_credit_sent_requests_and_tokens() {
    use crate::{
        engine::Target,
        tracking::{dispatch_credit::SentSettings, Lease, Side},
    };

    let cx = Constraints::default();
    let now = 10_000_000u64;
    let facts = RequestFacts {
        now_micros: now,
        ..RequestFacts::default()
    };
    let credit = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(5_000),
        ..SentSettings::default()
    }));
    let pool = vec![
        Candidate {
            labels: 0b1,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0,
            ..candidate(1, 0)
        },
    ];
    let cap_reqs = prefer_labels_capped(
        0b1,
        0,
        HasRoomRule::new(
            &[(CostTerm::SentRequests, 1.0)],
            0.0,
            0.0,
            2.0,
            0.0,
            Some(Arc::clone(&credit)),
        ),
        Box::new([]),
        None,
        None,
    );
    let cap_tokens = prefer_labels_capped(
        0b1,
        0,
        HasRoomRule::new(
            &[(CostTerm::SentTokens, 1.0)],
            0.0,
            0.0,
            1_000.0,
            0.0,
            Some(Arc::clone(&credit)),
        ),
        Box::new([]),
        None,
        None,
    );
    assert!(cap_reqs.needs().loads);
    assert!(!cap_reqs.needs().prompt_size);
    assert!(cap_tokens.needs().loads);
    assert!(cap_tokens.needs().prompt_size);

    let target0 = Target {
        position: pool[0].position,
        id: pool[0].id,
        dp_rank: pool[0].dp_rank,
        ..Target::default()
    };
    let lease = Lease {
        issued_micros: now - 1_000,
        tokens: 600,
        ..Lease::default()
    };
    // 1 dispatch (600 tokens): under both caps (1 < 2, 600 < 1000).
    credit.dispatched(&lease, &target0, Side::Single, 0, || true);
    let mut k = kept(2);
    cap_reqs.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0]);
    let mut k = kept(2);
    cap_tokens.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0]);

    // 2nd dispatch (total 2 requests, 1200 tokens): hits both caps -> spills to worker 1.
    credit.dispatched(&lease, &target0, Side::Single, 0, || true);
    let mut k = kept(2);
    cap_reqs.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1]);
    let mut k = kept(2);
    cap_tokens.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1]);
}

#[test]
fn prefer_labels_cap_reads_signals_in_used_and_under() {
    use crate::load::signals::{SignalCell, SignalCells};

    let cx = Constraints::default();
    let now = 2_000_000u64;
    let load_col = SignalColumn::new("queue_depth", "requests", 0, Some(1_000));
    let under_col = SignalColumn::new("queue_cap", "requests", 1, Some(1_000));
    let cap = prefer_labels_capped(
        0b1,
        0,
        HasRoomRule::new(&[], 0.0, 0.0, 1.0, 0.0, None),
        Box::new([(load_col, 1.0)]),
        Some(under_col),
        None,
    );
    assert!(cap.needs().signal_cells);
    assert!(!cap.needs().loads);

    let pool = vec![
        Candidate {
            labels: 0b1,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0b1,
            ..candidate(1, 0)
        },
        Candidate {
            labels: 0b1,
            ..candidate(2, 0)
        },
        Candidate {
            labels: 0,
            ..candidate(3, 0)
        },
    ];
    // Row 0: depth=4, cap=4 (at cap -> full)
    // Row 1: depth=2, cap=4 (under cap -> open)
    // Row 2: depth=1, cap=0 (non-positive cap -> closed)
    // Row 3: non-preferred spillover
    let cells = SignalCells::new(
        vec![
            SignalCell::of(4.0, now),
            SignalCell::of(4.0, now),
            SignalCell::of(2.0, now),
            SignalCell::of(4.0, now),
            SignalCell::of(1.0, now),
            SignalCell::of(0.0, now),
            SignalCell::NONE,
            SignalCell::NONE,
        ],
        2,
    );
    let facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };
    let mut k = kept(4);
    cap.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [1]);
    assert!(!cap.keep(&facts, &pool[0], &cx));
    assert!(cap.keep(&facts, &pool[1], &cx));
    assert!(!cap.keep(&facts, &pool[2], &cx));
    assert!(!cap.keep(&facts, &pool[3], &cx));

    // When all preferred rows lack fresh signals (or exceed cap), spill over to row 3.
    let stale_cells = SignalCells::new(
        vec![
            SignalCell::of(4.0, now),
            SignalCell::of(4.0, now),
            SignalCell::of(1.0, now - 2_000_000), // stale depth
            SignalCell::of(4.0, now),
            SignalCell::NONE,
            SignalCell::NONE,
            SignalCell::NONE,
            SignalCell::NONE,
        ],
        2,
    );
    let stale_facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&stale_cells),
        ..RequestFacts::default()
    };
    let mut k = kept(4);
    cap.retain(&stale_facts, &pool, &cx, &mut k);
    assert_eq!(k, [3]);
}

#[test]
fn prefer_labels_runs_whole_pass_behind_sampled_best() {
    use crate::{
        document::PolicySpec,
        engine::{PoolFacts, Scratch},
    };

    let spec: PolicySpec = serde_yaml::from_str(
        r"
apiVersion: smg.policy/v1
view:
  labels: [pp_size=8]
profiles:
  heavy:
    filter:
      - healthy
      - prefer-labels:
          labels: [pp_size=8]
          cap:
            used: { candidate.in_flight: 1 }
            under: 2
    score: [least-requests]
    pick:
      best:
        sample: 2
bindings:
  - profile: heavy
",
    )
    .expect("valid yaml");
    let engine = spec.validate().expect("validates");
    // 24 candidates: only position 23 carries pp_size=8 (in_flight=0),
    // while positions 0..23 are general workers (in_flight=0).
    // With row_wise() == false, SampledBest runs the whole filter pass first,
    // so every seed picks position 23 while it is under cap.
    let mut fleet: Vec<Candidate> = (0..24)
        .map(|pos| Candidate {
            labels: u64::from(pos == 23),
            ..candidate(pos, 0)
        })
        .collect();
    let pool = PoolFacts {
        pool_size: fleet.len() as u32,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    for seed in 1..=32u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let decision = engine.decide(&facts, &pool, &fleet, &Constraints::default(), &mut scratch);
        let picked = decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .id;
        assert_eq!(
            picked, fleet[23].id,
            "seed {seed} must pick preferred worker"
        );
    }

    // Once position 23 hits cap (in_flight == 2), every seed spills over to 0..23
    // and never picks position 23.
    fleet[23].in_flight = 2;
    for seed in 1..=32u64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let decision = engine.decide(&facts, &pool, &fleet, &Constraints::default(), &mut scratch);
        let picked = decision
            .pick()
            .expect("pick")
            .targets
            .first()
            .expect("target")
            .id;
        assert_ne!(
            picked, fleet[23].id,
            "seed {seed} must spill over off saturated preferred worker"
        );
    }
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn assert_keep_implies_retained(
    filter: &dyn Filter,
    facts: &RequestFacts<'_>,
    pool: &[Candidate],
    cx: &Constraints<'_>,
    initial: &[u32],
) -> Vec<u32> {
    let mut out = initial.to_vec();
    filter.retain(facts, pool, cx, &mut out);
    assert!(
        out.windows(2).all(|w| w[0] < w[1]),
        "retained indices must remain strictly ascending: {out:?}"
    );
    assert!(
        out.iter().all(|i| initial.contains(i)),
        "retained indices must be a subset of input: initial={initial:?}, out={out:?}"
    );
    if !initial.is_empty() {
        assert!(
            !out.is_empty(),
            "soft filter must not empty non-empty input: initial={initial:?}"
        );
    }
    for &i in initial {
        if filter.keep(facts, &pool[i as usize], cx) {
            assert!(
                out.contains(&i),
                "keep({i}) == true must imply retained; initial={initial:?}, out={out:?}"
            );
        }
    }
    out
}

#[test]
fn prefer_labels_cap_keep_implies_retained_across_all_variants() {
    use crate::{
        load::signals::{SignalCell, SignalCells},
        stages::cost_terms::LoadField,
    };

    let cx = Constraints::default();
    let now = 5_000_000u64;
    let load_col = SignalColumn::new("queue_depth", "requests", 0, Some(1_000));
    let under_col = SignalColumn::new("queue_cap", "requests", 1, Some(1_000));

    let plain = prefer_labels(0b01, 0b10);
    let cap = prefer_labels_capped(
        0b01,
        0b10,
        HasRoomRule::new(&[(CostTerm::InFlight, 1.0)], 0.0, 0.0, 2.0, 0.0, None),
        Box::new([]),
        None,
        None,
    );
    let cap_within = prefer_labels_capped(
        0b01,
        0b10,
        HasRoomRule::new(
            &[(CostTerm::Load(LoadField::Queued), 1.0)],
            0.0,
            0.0,
            2.0,
            0.0,
            None,
        ),
        Box::new([]),
        None,
        Some(1_000),
    );
    let cap_signals = prefer_labels_capped(
        0b01,
        0b10,
        HasRoomRule::new(&[], 0.0, 0.0, 1.0, 0.0, None),
        Box::new([(load_col, 1.0)]),
        Some(under_col),
        Some(1_000),
    );

    let with_queued = |pos: u32, labels: u64, in_flight: u32, queued: Option<(u32, u64)>| {
        let (load, load_sampled_at_micros) = match queued {
            Some((q, ts)) => (
                Some(LoadRow {
                    queued: q,
                    ..LoadRow::default()
                }),
                ts,
            ),
            None => (None, 0),
        };
        Candidate {
            load,
            load_sampled_at_micros,
            labels,
            ..candidate(pos, in_flight)
        }
    };

    let pool = vec![
        // Preferred: under in_flight cap, fresh queued=1 (< 2)
        with_queued(0, 0b01, 1, Some((1, now - 100_000))),
        // Preferred: at in_flight cap, fresh queued=2 (>= 2)
        with_queued(1, 0b01, 2, Some((2, now - 100_000))),
        // Preferred: stale report (treated as absent for cap_within)
        with_queued(2, 0b01, 0, Some((0, now - 2_000_000))),
        // Preferred: missing report
        with_queued(3, 0b01, 3, None),
        // Non-preferred (carries excluded bit)
        with_queued(4, 0b11, 0, Some((0, now - 100_000))),
        // Non-preferred (missing wanted bit)
        with_queued(5, 0b00, 0, Some((0, now - 100_000))),
    ];
    let cells = SignalCells::new(
        vec![
            SignalCell::of(1.0, now),
            SignalCell::of(2.0, now),
            SignalCell::of(2.0, now),
            SignalCell::of(2.0, now),
            SignalCell::of(0.0, now - 2_000_000),
            SignalCell::of(2.0, now),
            SignalCell::of(0.0, now),
            SignalCell::of(0.0, now),
            SignalCell::of(0.0, now),
            SignalCell::of(2.0, now),
            SignalCell::NONE,
            SignalCell::NONE,
        ],
        2,
    );
    let facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };

    let subsets: [&[u32]; 6] = [
        &[],
        &[0, 1, 2, 3, 4, 5],
        &[1, 3, 4, 5],
        &[1, 2, 3],
        &[4, 5],
        &[0, 4],
    ];
    for subset in subsets {
        assert_keep_implies_retained(&*plain, &facts, &pool, &cx, subset);
        assert_keep_implies_retained(&*cap, &facts, &pool, &cx, subset);
        assert_keep_implies_retained(&*cap_within, &facts, &pool, &cx, subset);
        assert_keep_implies_retained(&*cap_signals, &facts, &pool, &cx, subset);
    }
}

#[test]
fn prefer_labels_cap_randomized_matches_reference_model() {
    let facts = RequestFacts::default();
    let cx = Constraints::default();
    let mut rng = 0x5eed_cafe_1234_9990u64;

    for _ in 0..2_000 {
        let with_mask = next_u64(&mut rng) & 0b1111;
        let without_mask = (next_u64(&mut rng) & 0b1111) & !with_mask;
        let under = ((next_u64(&mut rng) % 5) + 1) as u32;
        let cap = prefer_labels_capped(
            with_mask,
            without_mask,
            HasRoomRule::new(
                &[(CostTerm::InFlight, 1.0)],
                0.0,
                0.0,
                f64::from(under),
                0.0,
                None,
            ),
            Box::new([]),
            None,
            None,
        );

        let pool_len = ((next_u64(&mut rng) % 12) + 1) as u32;
        let pool: Vec<Candidate> = (0..pool_len)
            .map(|pos| {
                let labels = next_u64(&mut rng) & 0b1111;
                let in_flight = match next_u64(&mut rng) % 6 {
                    0 => 0,
                    1 => under.saturating_sub(1),
                    2 => under,
                    3 => under + 1,
                    _ => (next_u64(&mut rng) % 7) as u32,
                };
                Candidate {
                    labels,
                    ..candidate(pos, in_flight)
                }
            })
            .collect();

        let initial: Vec<u32> = (0..pool_len)
            .filter(|_| (next_u64(&mut rng) & 1) == 0)
            .collect();

        let actual = assert_keep_implies_retained(&*cap, &facts, &pool, &cx, &initial);

        let mask = with_mask | without_mask;
        let is_pref = |i: u32| (pool[i as usize].labels & mask) == with_mask;
        let pref_fitting: Vec<u32> = initial
            .iter()
            .copied()
            .filter(|&i| is_pref(i) && pool[i as usize].in_flight < under)
            .collect();
        let expected = if pref_fitting.is_empty() {
            let has_pref = initial.iter().any(|&i| is_pref(i));
            let other: Vec<u32> = initial.iter().copied().filter(|&i| !is_pref(i)).collect();
            if has_pref && !other.is_empty() {
                other
            } else {
                initial.clone()
            }
        } else {
            pref_fitting
        };
        assert_eq!(actual, expected);
    }
}

#[test]
fn prefer_labels_borrow_in_flight_boundaries_and_degraded_fallback() {
    let facts = RequestFacts::default();
    let cx = Constraints::default();
    // Preferred = without bit 0 (main pool: positions 0, 1);
    // non-preferred = bit 0 set (long pool: positions 2, 3).
    let make_pool = |loads: [u32; 4]| -> Vec<Candidate> {
        [0u64, 0, 0b1, 0b1]
            .into_iter()
            .zip(loads)
            .enumerate()
            .map(|(pos, (labels, in_flight))| Candidate {
                labels,
                ..candidate(pos as u32, in_flight)
            })
            .collect()
    };
    let borrow = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(&[(CostTerm::InFlight, 1.0)], 0.0, 0.0, 1.0, 0.0, None),
        2.0,
        Box::new([]),
        None,
        None,
    );
    assert_eq!(borrow.name(), "prefer-labels");
    assert!(borrow.soft());
    assert!(!borrow.row_wise());
    assert!(!borrow.refuses_by_reports());
    assert_eq!(borrow.needs(), Needs::default());

    // main=[0, 0], long=[0, 0] -> keeps main only.
    let pool = make_pool([0, 0, 0, 0]);
    let mut k = kept(4);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);
    assert!(borrow.keep(&facts, &pool[0], &cx));
    assert!(!borrow.keep(&facts, &pool[2], &cx));

    // main=[3, 1], long=[0, 0] -> main[1] < at_least(2), so warm holder main[0]
    // stays routable while long stays excluded.
    let pool = make_pool([3, 1, 0, 0]);
    let mut k = kept(4);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);

    // main=[2, 2], long=[0, 1] -> every main >= 2, so idle long[0] (< 1) joins;
    // long[1] (== 1) stays excluded.
    let pool = make_pool([2, 2, 0, 1]);
    let mut k = kept(4);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1, 2]);

    // Once long[0] rises to 1 (main=[2, 2], long=[1, 1]), borrowing stops -> main only.
    let pool = make_pool([2, 2, 1, 1]);
    let mut k = kept(4);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);

    // Degraded: main absent, long=[0, 2] -> keeps idle long[0] alone.
    let pool = make_pool([0, 0, 0, 2]);
    let mut k = vec![2, 3];
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [2]);

    // Degraded: main absent, long=[2, 2] -> no idle non-preferred worker, so soft
    // fallback leaves all remaining workers untouched.
    let pool = make_pool([0, 0, 2, 2]);
    let mut k = vec![2, 3];
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [2, 3]);

    // Only preferred workers present -> untouched.
    let mut k = vec![0, 1];
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);

    // Interleaved layout preserves ascending candidate order when borrowing.
    let interleaved = vec![
        Candidate {
            labels: 0b1,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0,
            ..candidate(1, 2)
        },
        Candidate {
            labels: 0b1,
            ..candidate(2, 1)
        },
        Candidate {
            labels: 0,
            ..candidate(3, 3)
        },
    ];
    let mut k = kept(4);
    borrow.retain(&facts, &interleaved, &cx, &mut k);
    assert_eq!(k, [0, 1, 3]);
}

#[test]
fn prefer_labels_borrow_handles_unreported_and_stale_load_reports() {
    let cx = Constraints::default();
    let now = 5_000_000u64;
    let facts = RequestFacts {
        now_micros: now,
        ..RequestFacts::default()
    };
    let report = |running: u32| {
        Some(LoadRow {
            running,
            ..LoadRow::default()
        })
    };
    let borrow = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(
            &[(CostTerm::named("load.running").expect("term"), 1.0)],
            0.0,
            0.0,
            1.0,
            0.0,
            None,
        ),
        2.0,
        Box::new([]),
        None,
        Some(1_000),
    );
    assert!(borrow.needs().loads);
    assert!(!borrow.needs().signal_cells);

    // Preferred 0 is busy (running=3), preferred 1 has a stale report (age 2s > 1s):
    // preferred 1 is not confirmed busy, so borrowing must NOT trigger.
    let pool = vec![
        Candidate {
            labels: 0,
            load: report(3),
            load_sampled_at_micros: now - 100_000,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0,
            load: report(5),
            load_sampled_at_micros: now - 2_000_000,
            ..candidate(1, 0)
        },
        Candidate {
            labels: 0b1,
            load: report(0),
            load_sampled_at_micros: now - 100_000,
            ..candidate(2, 0)
        },
    ];
    let mut k = kept(3);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);

    // When both preferred workers have fresh busy reports, an unreported non-preferred
    // worker is NOT borrowed as idle, while a fresh idle non-preferred worker IS borrowed.
    let pool = vec![
        Candidate {
            labels: 0,
            load: report(2),
            load_sampled_at_micros: now - 100_000,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0,
            load: report(4),
            load_sampled_at_micros: now - 100_000,
            ..candidate(1, 0)
        },
        Candidate {
            labels: 0b1,
            load: None,
            load_sampled_at_micros: now,
            ..candidate(2, 0)
        },
        Candidate {
            labels: 0b1,
            load: report(0),
            load_sampled_at_micros: now - 100_000,
            ..candidate(3, 0)
        },
    ];
    let mut k = kept(4);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1, 3]);
}

#[test]
fn prefer_labels_borrow_counts_dispatch_credit_sent_requests() {
    use crate::{
        engine::Target,
        tracking::{dispatch_credit::SentSettings, Lease, Side},
    };

    let cx = Constraints::default();
    let now = 10_000_000u64;
    let facts = RequestFacts {
        now_micros: now,
        ..RequestFacts::default()
    };
    let credit = Arc::new(DispatchCredit::new(SentSettings {
        ttl_ms: Some(5_000),
        ..SentSettings::default()
    }));
    let pool = vec![
        Candidate {
            labels: 0,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0b1,
            ..candidate(1, 0)
        },
    ];
    let borrow = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(
            &[(CostTerm::SentRequests, 1.0)],
            0.0,
            0.0,
            1.0,
            0.0,
            Some(Arc::clone(&credit)),
        ),
        2.0,
        Box::new([]),
        None,
        None,
    );
    assert!(borrow.needs().loads);
    let target_for = |row: &Candidate| Target {
        position: row.position,
        id: row.id,
        dp_rank: row.dp_rank,
        ..Target::default()
    };
    let lease = Lease {
        issued_micros: now - 1_000,
        tokens: 256,
        ..Lease::default()
    };

    // 1 dispatch on preferred 0 (< at_least=2): no borrowing yet.
    credit.dispatched(&lease, &target_for(&pool[0]), Side::Single, 0, || true);
    let mut k = kept(2);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0]);

    // 2nd dispatch on preferred 0 (== at_least=2): idle non-preferred 1 (0 < 1) joins.
    credit.dispatched(&lease, &target_for(&pool[0]), Side::Single, 0, || true);
    let mut k = kept(2);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);

    // 1 dispatch onto borrowed worker 1 (== under=1): borrowing caps immediately.
    credit.dispatched(&lease, &target_for(&pool[1]), Side::Single, 0, || true);
    let mut k = kept(2);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0]);
}

#[test]
fn prefer_labels_borrow_reads_signals_in_used_and_under() {
    use crate::load::signals::{SignalCell, SignalCells};

    let cx = Constraints::default();
    let now = 2_000_000u64;
    let load_col = SignalColumn::new("queue_depth", "requests", 0, Some(1_000));
    let under_col = SignalColumn::new("borrow_cap", "requests", 1, Some(1_000));
    let borrow = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(&[], 0.0, 0.0, 1.0, 0.0, None),
        2.0,
        Box::new([(load_col, 1.0)]),
        Some(under_col),
        None,
    );
    assert!(borrow.needs().signal_cells);
    assert!(!borrow.needs().loads);

    let pool = vec![
        Candidate {
            labels: 0,
            ..candidate(0, 0)
        },
        Candidate {
            labels: 0b1,
            ..candidate(1, 0)
        },
        Candidate {
            labels: 0b1,
            ..candidate(2, 0)
        },
        Candidate {
            labels: 0b1,
            ..candidate(3, 0)
        },
    ];
    // Preferred 0: depth=2.0 >= at_least(2.0), borrow_cap=NONE (not required on preferred).
    // Other 1: depth=0.0, borrow_cap=1.0 -> idle, borrowed.
    // Other 2: depth=1.0, borrow_cap=1.0 -> at cap, not borrowed.
    // Other 3: depth=0.0, borrow_cap=0.0 -> non-positive cap, not borrowed.
    let cells = SignalCells::new(
        vec![
            SignalCell::of(2.0, now),
            SignalCell::NONE,
            SignalCell::of(0.0, now),
            SignalCell::of(1.0, now),
            SignalCell::of(1.0, now),
            SignalCell::of(1.0, now),
            SignalCell::of(0.0, now),
            SignalCell::of(0.0, now),
        ],
        2,
    );
    let facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };
    let mut k = kept(4);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);

    // Missing/stale depth signal on preferred 0 must not trigger borrowing.
    let stale_cells = SignalCells::new(
        vec![
            SignalCell::of(5.0, now - 2_000_000),
            SignalCell::NONE,
            SignalCell::of(0.0, now),
            SignalCell::of(1.0, now),
            SignalCell::NONE,
            SignalCell::NONE,
            SignalCell::NONE,
            SignalCell::NONE,
        ],
        2,
    );
    let stale_facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&stale_cells),
        ..RequestFacts::default()
    };
    let mut k = kept(4);
    borrow.retain(&stale_facts, &pool, &cx, &mut k);
    assert_eq!(k, [0]);
}

#[test]
fn prefer_labels_borrow_keep_implies_retained_across_all_variants() {
    use crate::{
        load::signals::{SignalCell, SignalCells},
        stages::cost_terms::LoadField,
    };

    let cx = Constraints::default();
    let now = 5_000_000u64;
    let load_col = SignalColumn::new("queue_depth", "requests", 0, Some(1_000));
    let under_col = SignalColumn::new("borrow_cap", "requests", 1, Some(1_000));

    let borrow = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(&[(CostTerm::InFlight, 1.0)], 0.0, 0.0, 1.0, 0.0, None),
        2.0,
        Box::new([]),
        None,
        None,
    );
    let borrow_within = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(
            &[(CostTerm::Load(LoadField::Queued), 1.0)],
            0.0,
            0.0,
            1.0,
            0.0,
            None,
        ),
        2.0,
        Box::new([]),
        None,
        Some(1_000),
    );
    let borrow_signals = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(&[], 0.0, 0.0, 1.0, 0.0, None),
        2.0,
        Box::new([(load_col, 1.0)]),
        Some(under_col),
        Some(1_000),
    );

    let with_queued = |pos: u32, labels: u64, in_flight: u32, queued: Option<(u32, u64)>| {
        let (load, load_sampled_at_micros) = match queued {
            Some((q, ts)) => (
                Some(LoadRow {
                    queued: q,
                    ..LoadRow::default()
                }),
                ts,
            ),
            None => (None, 0),
        };
        Candidate {
            load,
            load_sampled_at_micros,
            labels,
            ..candidate(pos, in_flight)
        }
    };

    let pool = vec![
        // Preferred: busy (in_flight=2, fresh queued=2)
        with_queued(0, 0, 2, Some((2, now - 100_000))),
        // Preferred: not busy (in_flight=1, fresh queued=1)
        with_queued(1, 0, 1, Some((1, now - 100_000))),
        // Preferred: stale report
        with_queued(2, 0, 3, Some((5, now - 2_000_000))),
        // Non-preferred: idle (in_flight=0, fresh queued=0)
        with_queued(3, 0b1, 0, Some((0, now - 100_000))),
        // Non-preferred: busy (in_flight=2, fresh queued=2)
        with_queued(4, 0b1, 2, Some((2, now - 100_000))),
        // Non-preferred: missing report
        with_queued(5, 0b1, 0, None),
    ];
    let cells = SignalCells::new(
        vec![
            SignalCell::of(2.0, now),
            SignalCell::NONE,
            SignalCell::of(1.0, now),
            SignalCell::NONE,
            SignalCell::of(5.0, now - 2_000_000),
            SignalCell::NONE,
            SignalCell::of(0.0, now),
            SignalCell::of(1.0, now),
            SignalCell::of(2.0, now),
            SignalCell::of(1.0, now),
            SignalCell::of(0.0, now),
            SignalCell::of(0.0, now),
        ],
        2,
    );
    let facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };

    let subsets: [&[u32]; 7] = [
        &[],
        &[0, 1, 2, 3, 4, 5],
        &[0, 3, 4, 5],
        &[0, 2, 3, 4],
        &[0, 1],
        &[3, 4, 5],
        &[4, 5],
    ];
    for subset in subsets {
        assert_keep_implies_retained(&*borrow, &facts, &pool, &cx, subset);
        assert_keep_implies_retained(&*borrow_within, &facts, &pool, &cx, subset);
        assert_keep_implies_retained(&*borrow_signals, &facts, &pool, &cx, subset);
    }
}

#[test]
fn prefer_labels_borrow_randomized_matches_reference_model() {
    let facts = RequestFacts::default();
    let cx = Constraints::default();
    let mut rng = 0xb0bb_beef_5678_9990u64;

    for _ in 0..2_000 {
        let with_mask = next_u64(&mut rng) & 0b1111;
        let without_mask = (next_u64(&mut rng) & 0b1111) & !with_mask;
        let under = ((next_u64(&mut rng) % 4) + 1) as u32;
        let at_least = ((next_u64(&mut rng) % 4) + 1) as u32;
        let borrow = prefer_labels_borrowing(
            with_mask,
            without_mask,
            HasRoomRule::new(
                &[(CostTerm::InFlight, 1.0)],
                0.0,
                0.0,
                f64::from(under),
                0.0,
                None,
            ),
            f64::from(at_least),
            Box::new([]),
            None,
            None,
        );

        let pool_len = ((next_u64(&mut rng) % 12) + 1) as u32;
        let pool: Vec<Candidate> = (0..pool_len)
            .map(|pos| {
                let labels = next_u64(&mut rng) & 0b1111;
                let in_flight = match next_u64(&mut rng) % 8 {
                    0 => 0,
                    1 => under.saturating_sub(1),
                    2 => under,
                    3 => at_least.saturating_sub(1),
                    4 => at_least,
                    5 => at_least + 1,
                    _ => (next_u64(&mut rng) % 7) as u32,
                };
                Candidate {
                    labels,
                    ..candidate(pos, in_flight)
                }
            })
            .collect();

        let initial: Vec<u32> = (0..pool_len)
            .filter(|_| (next_u64(&mut rng) & 1) == 0)
            .collect();

        let actual = assert_keep_implies_retained(&*borrow, &facts, &pool, &cx, &initial);

        let mask = with_mask | without_mask;
        let is_pref = |i: u32| (pool[i as usize].labels & mask) == with_mask;
        let pref: Vec<u32> = initial.iter().copied().filter(|&i| is_pref(i)).collect();
        let other: Vec<u32> = initial.iter().copied().filter(|&i| !is_pref(i)).collect();
        let expected = if other.is_empty() {
            initial.clone()
        } else if pref.is_empty() {
            let idle_other: Vec<u32> = other
                .iter()
                .copied()
                .filter(|&i| pool[i as usize].in_flight < under)
                .collect();
            if idle_other.is_empty() {
                initial.clone()
            } else {
                idle_other
            }
        } else {
            let all_pref_busy = pref.iter().all(|&i| pool[i as usize].in_flight >= at_least);
            if all_pref_busy {
                initial
                    .iter()
                    .copied()
                    .filter(|&i| is_pref(i) || pool[i as usize].in_flight < under)
                    .collect()
            } else {
                pref
            }
        };
        assert_eq!(actual, expected);
    }
}

#[test]
fn prefer_labels_borrow_signals_missing_stale_and_negative_edge_cases() {
    use crate::load::signals::{SignalCell, SignalCells};

    let cx = Constraints::default();
    let now = 5_000_000u64;
    let used_col = SignalColumn::new("queue_depth", "requests", 0, Some(1_000));
    let under_col = SignalColumn::new("borrow_cap", "requests", 1, Some(1_000));
    let borrow = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(&[], 0.0, 0.0, 1.0, 0.0, None),
        2.0,
        Box::new([(used_col, 1.0)]),
        Some(under_col),
        None,
    );

    // Worker 0 is preferred (without bit 0); workers 1..=5 are non-preferred (bit 0 set).
    let pool: Vec<Candidate> = (0..6u32)
        .map(|pos| Candidate {
            labels: u64::from(pos != 0),
            ..candidate(pos, 0)
        })
        .collect();

    // Contested regime: preferred 0 has fresh used=2.0 >= at_least(2.0), under=NONE.
    // 1: used=0.0 (fresh), under=1.0 (fresh)             -> idle control, borrowed.
    // 2: used=NONE,        under=1.0 (fresh)             -> missing used, NOT borrowed.
    // 3: used=0.0 (fresh), under=NONE                    -> missing under, NOT borrowed.
    // 4: used=0.0 (fresh), under=1.0 (stale: now - 2s)   -> stale under, NOT borrowed.
    // 5: used=0.0 (fresh), under=-1.0 (fresh, negative)  -> negative under, NOT borrowed.
    let cells = SignalCells::new(
        vec![
            SignalCell::of(2.0, now),
            SignalCell::NONE,
            SignalCell::of(0.0, now),
            SignalCell::of(1.0, now),
            SignalCell::NONE,
            SignalCell::of(1.0, now),
            SignalCell::of(0.0, now),
            SignalCell::NONE,
            SignalCell::of(0.0, now),
            SignalCell::of(1.0, now - 2_000_000),
            SignalCell::of(0.0, now),
            SignalCell::of(-1.0, now),
        ],
        2,
    );
    let facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };

    let mut k = kept(6);
    borrow.retain(&facts, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);
}

#[test]
fn prefer_labels_borrow_counts_request_terms_toward_at_least_and_under() {
    let cx = Constraints::default();
    // used = 1.0 * candidate.in_flight + 0.001 * request.prompt_tokens
    // at_least = 2.0, under = 1.5
    let borrow = prefer_labels_borrowing(
        0,
        0b1,
        HasRoomRule::new(&[(CostTerm::InFlight, 1.0)], 0.001, 0.0, 1.5, 0.0, None),
        2.0,
        Box::new([]),
        None,
        None,
    );
    assert!(borrow.needs().prompt_size);

    let pool = vec![
        Candidate {
            labels: 0,
            ..candidate(0, 1)
        },
        Candidate {
            labels: 0b1,
            ..candidate(1, 0)
        },
    ];

    // Small request (500 tokens -> +0.5): preferred used=1.5 < at_least(2.0) -> no borrow.
    let small = RequestFacts {
        prompt_tokens: 500,
        ..RequestFacts::default()
    };
    let mut k = kept(2);
    borrow.retain(&small, &pool, &cx, &mut k);
    assert_eq!(k, [0]);

    // Medium request (1000 tokens -> +1.0): preferred used=2.0 >= 2.0 (busy),
    // non-preferred used=1.0 < 1.5 (idle) -> borrows worker 1.
    let medium = RequestFacts {
        prompt_tokens: 1_000,
        ..RequestFacts::default()
    };
    let mut k = kept(2);
    borrow.retain(&medium, &pool, &cx, &mut k);
    assert_eq!(k, [0, 1]);

    // Large request (2000 tokens -> +2.0): preferred used=3.0 >= 2.0 (busy),
    // non-preferred used=2.0 >= 1.5 (not under `under`) -> worker 1 not borrowed.
    let large = RequestFacts {
        prompt_tokens: 2_000,
        ..RequestFacts::default()
    };
    let mut k = kept(2);
    borrow.retain(&large, &pool, &cx, &mut k);
    assert_eq!(k, [0]);
}
