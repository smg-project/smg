use super::*;
use crate::{
    engine::view::Health,
    stages::scorers::tests::{candidate, kept},
};

mod busy_checks;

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
    assert!(HasCapacity.keep(&facts, &c, &lifted));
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
fn the_fast_capacity_test_agrees_with_the_full_pass() {
    let facts = RequestFacts::default();
    let filters = filters_of(1 | 4);
    let tests = RowTests::of(&filters).expect("healthy and has-capacity");
    let mut row = candidate(0, 0);
    row.health.overloaded = true;
    for (slot, lifted, kept) in [
        (true, false, false),
        (true, true, true),
        (false, true, false),
    ] {
        row.has_capacity = slot;
        let cx = Constraints {
            overload_lifted: lifted,
            ..Constraints::default()
        };
        assert_eq!(tests.keeps(&facts, &row, &cx), kept);
        assert_eq!(filters.iter().all(|f| f.keep(&facts, &row, &cx)), kept);
    }
}

#[test]
fn a_profiles_filters_as_one_row_test_answer_as_each_filter_asked() {
    let mut pool: Vec<Candidate> = (0..11)
        .map(|position| Candidate {
            has_capacity: true,
            has_room: true,
            ..candidate(position, 0)
        })
        .collect();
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
                let mut hard = filters.iter().filter(|f| !f.soft());
                let each = hard.all(|f| f.keep(&facts, c, cx));
                let folded = tests.hard().keeps(&facts, c, cx) && !(masked && cx.masks(c.position));
                assert_eq!(folded, each, "hard: set {set:#07b}, row {}", c.position);
            }
        }
    }
    assert_eq!(refused[0], 0);
    assert!(refused[1..].iter().all(|&times| times > 0), "{refused:?}");
}

#[test]
fn a_rows_eight_flags_are_one_word() {
    use std::{array, mem::offset_of};
    // Every flag of the health record is named, so a new flag fails to compile until `row_word`'s
    // packing and the masks are revisited.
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
    let row_by_row: Vec<u32> = pool
        .iter()
        .filter(|row| Healthy.keep(&facts, row, &cx))
        .map(|row| row.position)
        .collect();
    let mut whole = kept(6);
    Healthy.retain(&facts, &pool, &cx, &mut whole);
    assert_eq!(row_by_row, [0, 2, 5]);
    assert_eq!(whole, row_by_row);
    let mut whole = kept(6);
    Healthy.retain(&facts, &pool, &Constraints::default(), &mut whole);
    assert_eq!(whole, [0, 1, 2, 3, 5]);
}

#[test]
fn has_capacity_limits_evaluates_load_in_flight_request_window_and_signals() {
    use crate::{
        load::signals::{SignalCell, SignalCells},
        stages::cost_terms::LoadField,
    };

    let make_rule =
        |terms: &[(CostTerm, f64)], request_tokens, output_tokens, signals, target| CapacityRule {
            loads: terms.iter().any(|&(t, _)| t.reads_load()),
            terms: Coefficients::of(terms),
            request_tokens,
            output_tokens,
            signals,
            target,
        };
    let rule_load = make_rule(
        &[
            (CostTerm::InFlight, 100.0),
            (CostTerm::Load(LoadField::Queued), 50.0),
            (CostTerm::Load(LoadField::ResidentTokens), 1.0),
            (CostTerm::Load(LoadField::WaitingUncachedTokens), 1.0),
        ],
        1.0,
        2.0,
        Box::default(),
        CapacityTarget::Fixed(percent_of(1000.0, 90)),
    );
    let filter = HasCapacityLimits(Box::new([rule_load]));
    assert_eq!(filter.name(), "has-capacity");
    assert!(!filter.soft());
    assert!(filter.row_wise());
    assert!(!filter.refuses_by_reports());
    assert!(filter.needs().loads);
    assert!(filter.needs().prompt_size);
    assert!(!filter.needs().signal_cells);
    assert_eq!(RowTests::of(&[Box::new(filter)]), None);

    let mut row_ok = candidate(0, 1);
    row_ok.load = Some(LoadRow {
        queued: 2,
        resident_tokens: 100,
        resident_counted: true,
        waiting_uncached_tokens: 100,
        ..LoadRow::default()
    });
    let mut row_at_ceiling = row_ok;
    row_at_ceiling.position = 1;
    row_at_ceiling.in_flight = 4;
    let mut row_no_report = candidate(2, 1);
    row_no_report.load = None;
    let mut row_uncounted_resident = row_ok;
    row_uncounted_resident.position = 3;
    row_uncounted_resident
        .load
        .as_mut()
        .unwrap()
        .resident_counted = false;
    let mut row_missing_waiting = row_ok;
    row_missing_waiting.position = 4;
    row_missing_waiting
        .load
        .as_mut()
        .unwrap()
        .waiting_uncached_tokens = 0;

    let rows = [
        row_ok,
        row_at_ceiling,
        row_no_report,
        row_uncounted_resident,
        row_missing_waiting,
    ];
    let filter = HasCapacityLimits(Box::new([make_rule(
        &[
            (CostTerm::InFlight, 100.0),
            (CostTerm::Load(LoadField::Queued), 50.0),
            (CostTerm::Load(LoadField::ResidentTokens), 1.0),
            (CostTerm::Load(LoadField::WaitingUncachedTokens), 1.0),
        ],
        1.0,
        2.0,
        Box::default(),
        CapacityTarget::Fixed(percent_of(1000.0, 90)),
    )]));
    let facts = RequestFacts {
        prompt_tokens: 200,
        max_output_tokens: 50,
        ..RequestFacts::default()
    };
    let cx = Constraints::default();
    let lifted = Constraints {
        overload_lifted: true,
        ..cx
    };
    let row_by_row: Vec<u32> = rows
        .iter()
        .filter(|r| filter.keep(&facts, r, &cx))
        .map(|r| r.position)
        .collect();
    assert_eq!(row_by_row, [0, 2]);
    let mut retained = kept(rows.len() as u32);
    filter.retain(&facts, &rows, &cx, &mut retained);
    assert_eq!(retained, row_by_row);

    let mut lifted_kept = kept(rows.len() as u32);
    filter.retain(&facts, &rows, &lifted, &mut lifted_kept);
    assert_eq!(lifted_kept, [0, 1, 2, 3, 4]);
    assert!(rows.iter().all(|r| filter.keep(&facts, r, &lifted)));

    let window_filter = HasCapacityLimits(Box::new([make_rule(
        &[(CostTerm::InFlight, 1.0)],
        0.0,
        0.0,
        Box::default(),
        CapacityTarget::RunningWindow { rest: 80 },
    )]));
    assert!(window_filter.needs().loads);
    assert!(!window_filter.needs().prompt_size);
    let mut w_under = candidate(0, 7);
    w_under.load = Some(LoadRow {
        max_running: 10,
        ..LoadRow::default()
    });
    let mut w_at = candidate(1, 8);
    w_at.load = Some(LoadRow {
        max_running: 10,
        ..LoadRow::default()
    });
    let mut w_zero = candidate(2, 50);
    w_zero.load = Some(LoadRow {
        max_running: 0,
        ..LoadRow::default()
    });
    let w_none = candidate(3, 50);
    let w_rows = [w_under, w_at, w_zero, w_none];
    let mut w_kept = kept(w_rows.len() as u32);
    window_filter.retain(&facts, &w_rows, &cx, &mut w_kept);
    assert_eq!(w_kept, [0, 2, 3]);

    let col_used = SignalColumn::new("used", "tokens", 0, Some(100));
    let col_cap = SignalColumn::new("cap", "tokens", 1, Some(100));
    let sig_filter = HasCapacityLimits(Box::new([make_rule(
        &[],
        0.0,
        0.0,
        Box::new([(col_used, 1.0)]),
        CapacityTarget::Signal {
            column: col_cap,
            rest: 90,
        },
    )]));
    assert!(!sig_filter.needs().loads);
    assert!(sig_filter.needs().signal_cells);
    let now = 500_000;
    let cell = |value, sampled_at_micros| SignalCell {
        value,
        sampled_at_micros,
    };
    let cells = SignalCells::new(
        vec![
            cell(89.0, now),
            cell(100.0, now),
            cell(90.0, now),
            cell(100.0, now),
            cell(10.0, now),
            cell(0.0, now),
            cell(10.0, 1),
            cell(100.0, now),
            SignalCell::NONE,
            SignalCell::NONE,
        ],
        2,
    );
    let sig_facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };
    let sig_rows = [
        candidate(0, 0),
        candidate(1, 0),
        candidate(2, 0),
        candidate(3, 0),
        candidate(4, 0),
    ];
    let mut sig_kept = kept(sig_rows.len() as u32);
    sig_filter.retain(&sig_facts, &sig_rows, &cx, &mut sig_kept);
    assert_eq!(sig_kept, [0]);
}
