use super::*;
use crate::{
    engine::view::{Health, LoadRow},
    stages::scorers::tests::{candidate, kept},
};

mod busy_checks;
#[cfg(feature = "in-process")]
mod placeholder;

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
    assert!(filter.refuses_by_reports());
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
    assert!(!sig_filter.refuses_by_reports());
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
            SignalCell::NONE,
            cell(100.0, now),
            cell(10.0, now),
            SignalCell::NONE,
        ],
        2,
    );
    let sig_facts = RequestFacts {
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };
    for (load, expected) in [(None, &[0, 4][..]), (Some(LoadRow::default()), &[0][..])] {
        let sig_rows = [0, 1, 2, 3, 4, 5, 6].map(|i| {
            let mut row = candidate(i, 0);
            row.load = load;
            row
        });
        let mut sig_kept = kept(sig_rows.len() as u32);
        sig_filter.retain(&sig_facts, &sig_rows, &cx, &mut sig_kept);
        assert_eq!(sig_kept, expected);
    }
}

#[cfg(feature = "in-process")]
#[test]
fn has_capacity_limits_max_running_uses_retained_window_and_registration_label() {
    use std::{
        collections::HashMap,
        sync::Arc,
        time::{Duration, Instant},
    };

    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker},
            builder::BasicWorkerBuilder,
        },
        load::state::{LoadReceiver, TestFeed},
        model_card::ModelCard,
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus, WorkerType},
    };

    use crate::{
        document::spec::{AppliedSpec, PolicySpec, API_VERSION},
        engine::{
            records::{DecisionClock, Live, PoolRecords},
            view::PoolFacts,
            Scratch,
        },
    };

    let yaml = format!(
        "apiVersion: {API_VERSION}
profiles:
  default:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: load.max_running
              metrics:
                - name: candidate.in_flight
          refuse_when_all_overloaded: true
    pick: passthrough
bindings:
  - match: {{ model: \"*\" }}
    profile: default
"
    );
    let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("valid yaml");
    let spec = AppliedSpec::validate(&doc).expect("valid spec");

    let build = |url: &str, label: Option<&str>| -> Arc<dyn Worker> {
        let mut b = <BasicWorkerBuilder>::new(url.to_owned())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("m"))
            .health_config(no_health_check());
        if let Some(v) = label {
            b = b.label("max_num_seqs", v);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let w0 = build("http://w0:8000", Some("2"));
    let w1 = build("http://w1:8000", None);
    let workers = [Arc::clone(&w0), Arc::clone(&w1)];
    for _ in 0..2 {
        w0.increment_load();
    }
    for _ in 0..4 {
        w1.increment_load();
    }

    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let mut scratch = Scratch::new();
    let cx = Constraints::default();
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let pick_pos = |rows: &[Candidate], pf: PoolFacts<'_>, scratch: &mut Scratch| {
        spec.engine()
            .decide(&facts, &pf, rows, &cx, scratch)
            .pick()
            .map(|p| p.targets.as_slice()[0].position)
    };

    let t0 = Instant::now();
    let live0 = Live::at(spec.engine(), &clock, t0, None, None);
    let (written, pf) = pool.write(&workers, &live0, &mut rows);
    assert_eq!(
        pick_pos(written, pf, &mut scratch),
        Some(1),
        "before first report: w0 at max_num_seqs=2 is refused, unbounded w1 is picked"
    );

    let mut rx: Option<LoadReceiver> = None;
    let feed = TestFeed::attached_to(|c| rx = c);
    let rx = rx.expect("receiver");
    let ranked = |dp: i32, windows: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: dp,
        loads: windows
            .iter()
            .enumerate()
            .map(|(r, &w)| SchedulerLoadSnapshot {
                dp_rank: r as i32,
                max_running_requests: w,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        sampled_at: Some(at),
        ..Default::default()
    };
    let publish = |r0: WorkerLoadResponse, r1: WorkerLoadResponse| {
        let map: HashMap<String, WorkerLoadResponse> =
            [(w0.url().to_owned(), r0), (w1.url().to_owned(), r1)]
                .into_iter()
                .collect();
        feed.publish(&map);
        rx.borrow().clone()
    };

    let t1 = t0 + Duration::from_secs(1);
    let snap1 = publish(ranked(1, &[3], t1), ranked(2, &[2, 2], t1));
    let live1 = Live::at(spec.engine(), &clock, t1, Some(&snap1), None);
    let (written, pf) = pool.write(&workers, &live1, &mut rows);
    assert_eq!(
        pick_pos(written, pf, &mut scratch),
        Some(0),
        "complete reports override w0 label to 3 and bound w1 at 4"
    );

    let t2 = t1 + Duration::from_secs(1);
    let snap2 = publish(ranked(1, &[0], t2), ranked(2, &[2], t2));
    assert_eq!(
        snap2.sample_for(&w1).and_then(|s| s.running_window),
        Some(4)
    );
    let live2 = Live::at(spec.engine(), &clock, t2, Some(&snap2), None);
    let (written, pf) = pool.write(&workers, &live2, &mut rows);
    assert_eq!(
        pick_pos(written, pf, &mut scratch),
        None,
        "w0 falls back to label 2 and w1 retains snapshot window 4 across partial report"
    );

    let t3 = t2 + Duration::from_secs(1);
    let snap3 = publish(ranked(1, &[0], t3), ranked(2, &[0, 0], t3));
    let live3 = Live::at(spec.engine(), &clock, t3, Some(&snap3), None);
    let (written, pf) = pool.write(&workers, &live3, &mut rows);
    assert_eq!(
        pick_pos(written, pf, &mut scratch),
        Some(1),
        "complete zero report clears w1 window while w0 keeps registration label"
    );
}

#[cfg(feature = "in-process")]
#[tokio::test(start_paused = true)]
async fn has_capacity_limits_max_running_uses_retained_window_after_failed_idle_poll() {
    use std::{sync::Arc, time::Duration};

    use smg_worker::{
        common_proto::EngineLoad,
        identity::{
            basic::{ConnectionMode, Worker},
            builder::BasicWorkerBuilder,
        },
        load::monitor::poll_group_once_for_test,
        model_card::ModelCard,
        test_support::{no_health_check, LoadReaders, WorkerMonitor, WorkerRegistry},
        worker::{WorkerGroupKey, WorkerStatus, WorkerType},
    };

    use crate::{
        document::spec::{AppliedSpec, PolicySpec, API_VERSION},
        engine::{
            records::{DecisionClock, Live, PoolRecords},
            view::PoolFacts,
            Scratch,
        },
    };

    let yaml = format!(
        "apiVersion: {API_VERSION}
profiles:
  default:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: load.max_running
              metrics:
                - name: candidate.in_flight
          refuse_when_all_overloaded: true
    pick: passthrough
bindings:
  - match: {{ model: \"*\" }}
    profile: default
"
    );
    let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("valid yaml");
    let spec = AppliedSpec::validate(&doc).expect("valid spec");

    let build = |url: &str, label: Option<&str>| -> Arc<dyn Worker> {
        let mut b = <BasicWorkerBuilder>::new(url.to_owned())
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check());
        if let Some(v) = label {
            b = b.label("max_num_seqs", v);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let w0 = build("grpc://w0-idle-fail:8000", Some("2"));
    let w1 = build("grpc://w1-idle-fail:8000", None);
    let workers = [Arc::clone(&w0), Arc::clone(&w1)];
    for _ in 0..2 {
        w0.increment_load();
    }
    for _ in 0..4 {
        w1.increment_load();
    }

    let registry = Arc::new(WorkerRegistry::new());
    for w in &workers {
        registry.register(Arc::clone(w)).expect("registered");
    }
    let interval = Duration::from_secs(1);
    let monitor = Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let received = tokio::time::Instant::now().into_std();
    let idle = EngineLoad {
        running_requests: 0,
        waiting_requests: 0,
        max_running_requests: 4,
        dp_rank_count: Some(1),
        ..Default::default()
    };
    monitor.apply_pushed_load(&w1, 0, &idle, received);
    monitor.flush_pushed_for_test();
    assert!(monitor.load_snapshot().scored_for(w1.as_ref()).is_some());

    let group = WorkerGroupKey {
        model_id: "m".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    let failed_at = received + 2 * interval;
    poll_group_once_for_test(&monitor, &group, interval, failed_at).await;
    let failed = monitor.load_snapshot();
    assert!(
        failed.scored_for(w1.as_ref()).is_none(),
        "failed idle poll leaves w1 unscored"
    );
    let (scored, window) = failed.scored_row_and_window(None, w1.as_ref());
    assert!(scored.is_none());
    assert_eq!(window.map(u32::from), Some(4));

    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let mut rows = Vec::new();
    let mut scratch = Scratch::new();
    let cx = Constraints::default();
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let pick_pos = |rows: &[Candidate], pf: PoolFacts<'_>, scratch: &mut Scratch| {
        spec.engine()
            .decide(&facts, &pf, rows, &cx, scratch)
            .pick()
            .map(|p| p.targets.as_slice()[0].position)
    };

    let live = Live::at(spec.engine(), &clock, failed_at, Some(&failed), None);
    let (written, pf) = pool.write(&workers, &live, &mut rows);
    assert!(written[1].load.is_none());
    assert_eq!(
        pick_pos(written, pf, &mut scratch),
        None,
        "retained running_window=4 still limits w1 after failed idle poll"
    );

    w1.decrement_load();
    let (written, pf) = pool.write(&workers, &live, &mut rows);
    assert_eq!(
        pick_pos(written, pf, &mut scratch),
        Some(1),
        "w1 is picked once in-flight drops below retained running_window=4"
    );
    monitor.stop().await;
}

#[test]
fn has_capacity_limits_signal_rules_do_not_veto_or_shed_unreported_workers() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec, API_VERSION},
        engine::{
            decision::{Decision, LiftedVeto, ShedReason},
            view::{PoolFacts, Role, WorkerId},
            Scratch,
        },
        load::{SignalCell, SignalCells},
    };

    let yaml = format!(
        "apiVersion: {API_VERSION}
signals:
  kv_free: {{ unit: tokens, max_age_ms: 1000 }}
  kv_used: {{ unit: tokens, max_age_ms: 1000 }}
profiles:
  default:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: signal.kv_free
              metrics:
                - name: candidate.in_flight
            - limit: 100
              metrics:
                - name: signal.kv_used
                - name: candidate.in_flight
                  multiplier: 50
          refuse_when_all_overloaded: true
    pick: passthrough
bindings:
  - match: {{ model: \"*\" }}
    profile: default
"
    );
    let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("valid yaml");
    let spec = AppliedSpec::validate(&doc).expect("valid spec");
    let engine = spec.engine();
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    let mut u0 = Candidate::ready(0, WorkerId(1), Role::Single);
    u0.in_flight = 1;
    let mut u1 = Candidate::ready(1, WorkerId(2), Role::Single);
    u1.in_flight = 2;
    let unreported = [u0, u1];
    let blank = SignalCells::new(vec![SignalCell::NONE; 4], 2);

    for signal_cells in [None, Some(&blank)] {
        let facts = RequestFacts {
            model: "m",
            now_micros: 500_000,
            signal_cells,
            ..RequestFacts::default()
        };
        let decision = engine.decide(
            &facts,
            &PoolFacts::default(),
            &unreported,
            &cx,
            &mut scratch,
        );
        let pick = decision.pick().expect("unreported worker must not be shed");
        assert_eq!(pick.targets.as_slice()[0].position, 0);
        assert_eq!(pick.trace.lifted, LiftedVeto::None);
    }

    let mut u1_alone = Candidate::ready(0, WorkerId(2), Role::Single);
    u1_alone.in_flight = 2;
    let blank_one = SignalCells::new(vec![SignalCell::NONE; 2], 2);
    let facts_one = RequestFacts {
        model: "m",
        now_micros: 500_000,
        signal_cells: Some(&blank_one),
        ..RequestFacts::default()
    };
    assert!(matches!(
        engine.decide(
            &facts_one,
            &PoolFacts::default(),
            &[u1_alone],
            &cx,
            &mut scratch
        ),
        Decision::Shed(s) if s.reason == ShedReason::Saturated
    ));

    let mut r0 = Candidate::ready(0, WorkerId(1), Role::Single);
    r0.load = Some(LoadRow::default());
    let reported_missing = [r0];
    assert!(matches!(
        engine.decide(
            &facts_one,
            &PoolFacts::default(),
            &reported_missing,
            &cx,
            &mut scratch,
        ),
        Decision::Shed(s) if s.reason == ShedReason::Saturated
    ));
}

#[test]
fn has_capacity_limits_signal_rules_evaluate_supplied_cells_without_load_row() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec, API_VERSION},
        engine::{
            decision::{Decision, LiftedVeto, ShedReason},
            view::{Phase, PoolFacts, Role, WorkerId},
            Scratch,
        },
        load::{SignalCell, SignalCells},
    };

    let yaml = format!(
        "apiVersion: {API_VERSION}
signals:
  kv_free: {{ unit: tokens, max_age_ms: 1000 }}
  kv_used: {{ unit: tokens, max_age_ms: 1000 }}
profiles:
  default:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: signal.kv_free
              metrics:
                - name: candidate.in_flight
            - limit: 100
              metrics:
                - name: signal.kv_used
                - name: candidate.in_flight
                  multiplier: 50
          refuse_when_all_overloaded: true
    pick: passthrough
bindings:
  - match: {{ model: \"*\" }}
    profile: default
"
    );
    let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("valid yaml");
    let spec = AppliedSpec::validate(&doc).expect("valid spec");
    let engine = spec.engine();
    let needs = engine.needs_for("m", Phase::Single);
    assert!(!needs.loads && needs.signal_cells);

    let now = 500_000;
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let make = |pos, id, in_flight| {
        let mut r = Candidate::ready(pos, WorkerId(id), Role::Single);
        r.in_flight = in_flight;
        r
    };
    let rows = [make(0, 1, 1), make(1, 2, 1), make(2, 3, 1)];
    let cells = SignalCells::new(
        vec![
            SignalCell::of(1.0, now),
            SignalCell::of(10.0, now),
            SignalCell::of(10.0, now),
            SignalCell::of(60.0, now),
            SignalCell::of(10.0, now),
            SignalCell::of(10.0, now),
        ],
        2,
    );
    let facts = RequestFacts {
        model: "m",
        now_micros: now,
        signal_cells: Some(&cells),
        ..RequestFacts::default()
    };
    let decision = engine.decide(&facts, &PoolFacts::default(), &rows, &cx, &mut scratch);
    let pick = decision
        .pick()
        .expect("worker 2 fits supplied signal limits");
    assert_eq!(
        pick.targets.as_slice()[0].position,
        2,
        "signal-only limits must refuse over-limit rows 0 and 1 even when Candidate::load is None"
    );
    assert_eq!(pick.trace.lifted, LiftedVeto::None);

    let over_only = [make(0, 1, 1), make(1, 2, 1)];
    let over_cells = SignalCells::new(
        vec![
            SignalCell::of(1.0, now),
            SignalCell::of(10.0, now),
            SignalCell::of(10.0, now),
            SignalCell::of(60.0, now),
        ],
        2,
    );
    let over_facts = RequestFacts {
        model: "m",
        now_micros: now,
        signal_cells: Some(&over_cells),
        ..RequestFacts::default()
    };
    assert!(
        matches!(
            engine.decide(
                &over_facts,
                &PoolFacts::default(),
                &over_only,
                &cx,
                &mut scratch,
            ),
            Decision::Shed(s) if s.reason == ShedReason::Saturated
        ),
        "all rows over supplied signal limits with load: None must shed"
    );
}

#[test]
fn has_capacity_limits_refuses_by_reports_when_reading_in_flight() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec, API_VERSION},
        engine::view::Phase,
    };

    let spec_for = |metric: &str| {
        let yaml = format!(
            "apiVersion: {API_VERSION}
profiles:
  default:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: 4
              metrics:
                - name: {metric}
    pick: passthrough
bindings:
  - match: {{ model: \"*\" }}
    profile: default
"
        );
        let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("valid yaml");
        AppliedSpec::validate(&doc).expect("valid spec")
    };

    let in_flight = spec_for("candidate.in_flight");
    assert!(
        in_flight.engine().refuses_by_reports("m", Phase::Single),
        "has-capacity.limits reading candidate.in_flight must refuse_by_reports"
    );
    let queued = spec_for("load.queued");
    assert!(
        !queued.engine().refuses_by_reports("m", Phase::Single),
        "has-capacity.limits without candidate.in_flight needs no waiting lease drain"
    );
}
