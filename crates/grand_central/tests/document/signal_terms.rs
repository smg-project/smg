//! `least-cost` and `has-room` read `signal.<name>` from host-supplied cells.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use smg_grand_central::{
    document::{PolicySpec, SpecError, API_VERSION},
    engine::{
        Candidate, Constraints, Decision, Engine, LoadRow, Pair, PairPools, Phase, PoolFacts,
        RequestFacts, Scratch, Target, WorkerId,
    },
    load::{SignalCell, SignalCells},
    stages::Lifecycle,
    tracking::{Lease, Side},
};

/// The decisions' instant on the host's clock.
const NOW: u64 = 10_000_000;
/// In name order, columns 0–2 are `PENDING` (valid through 500 ms), `CAPACITY` and `USED`.
/// The last two are the worker report's capacity signals.
const PENDING: &str = "kv_load_pending_tokens";
const CAPACITY: &str = "kv_tokens_capacity";
const USED: &str = "kv_tokens_used";
const SIGNALS: usize = 3;

fn document(filters: &str, score: &str) -> PolicySpec {
    serde_yaml::from_str(&format!(
        "apiVersion: {API_VERSION}
signals:
  {PENDING}: {{ unit: tokens, max_age_ms: 500 }}
  {CAPACITY}: {{ unit: tokens }}
  {USED}: {{ unit: tokens }}
profiles:
  p:
    filter: [{filters}]
    score: [{score}]
    pick: best
"
    ))
    .expect("a policy document")
}

fn least_cost(params: &str) -> Engine {
    document("healthy", &format!("{{least-cost: {{{params}}}}}"))
        .validate()
        .expect("a least-cost profile")
}

fn has_room(rule: &str) -> Engine {
    document(
        &format!("healthy, {{has-room: {{{rule}}}}}"),
        "least-requests",
    )
    .validate()
    .expect("a has-room profile")
}

fn refused(filters: &str, score: &str) -> SpecError {
    document(filters, score)
        .validate()
        .expect_err("a refused document")
}

fn row(position: u32, in_flight: u32) -> Candidate {
    let mut row = Candidate::default();
    row.position = position;
    row.id = WorkerId(u64::from(position) + 1);
    row.health.healthy = true;
    row.in_flight = in_flight;
    row
}

fn aged(value: f64, age_ms: u64) -> SignalCell {
    SignalCell::of(value, NOW - age_ms * 1_000)
}

fn fresh(value: f64) -> SignalCell {
    aged(value, 0)
}

fn cells(rows: &[[SignalCell; SIGNALS]]) -> SignalCells {
    SignalCells::new(rows.iter().flatten().copied().collect(), SIGNALS)
}

fn pending(values: &[SignalCell]) -> SignalCells {
    let rows: Vec<_> = values
        .iter()
        .map(|&pending| [pending, SignalCell::NONE, SignalCell::NONE])
        .collect();
    cells(&rows)
}

fn rooms(values: &[(SignalCell, SignalCell)]) -> SignalCells {
    let rows: Vec<_> = values
        .iter()
        .map(|&(capacity, used)| [SignalCell::NONE, capacity, used])
        .collect();
    cells(&rows)
}

fn facts<'a>(cells: Option<&'a SignalCells>, prompt_tokens: u32) -> RequestFacts<'a> {
    let mut facts = RequestFacts::default();
    facts.now_micros = NOW;
    facts.prompt_tokens = prompt_tokens;
    facts.signal_cells = cells;
    facts
}

fn decide(engine: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Decision {
    let mut pool = PoolFacts::default();
    pool.pool_size = rows.len() as u32;
    engine.decide(
        facts,
        &pool,
        rows,
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

fn scores(engine: &Engine, cells: &SignalCells, rows: &[Candidate]) -> Vec<(u64, f32)> {
    scores_of(engine, &facts(Some(cells), 0), rows)
}

fn scores_of(engine: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Vec<(u64, f32)> {
    let decision = decide(engine, facts, rows);
    let pick = decision.pick().expect("the rows route");
    pick.trace.top[..usize::from(pick.trace.top_len)]
        .iter()
        .map(|&(id, score)| (id.0, score))
        .collect()
}

/// `has_room` puts the rule immediately after `healthy`.
fn kept(engine: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Vec<u32> {
    kept_at(engine, 1, facts, rows)
}

/// As in `has_room_rule`, `retain` must agree with per-row `keep` at each filter index.
fn kept_at(engine: &Engine, at: usize, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Vec<u32> {
    let rule = &engine.profiles()[0].filters[at];
    let cx = Constraints::default();
    let mut kept: Vec<u32> = rows.iter().map(|row| row.position).collect();
    rule.retain(facts, rows, &cx, &mut kept);
    let alone: Vec<u32> = rows
        .iter()
        .filter(|row| rule.keep(facts, row, &cx))
        .map(|row| row.position)
        .collect();
    assert_eq!(kept, alone, "the pass and the row's own word");
    kept
}

const FIRST_SECOND_THIRD: [(u64, f32); 3] = [(1, 1.0), (2, 0.5), (3, 0.0)];
const SECOND_FIRST_THIRD: [(u64, f32); 3] = [(2, 1.0), (1, 0.5), (3, 0.0)];

#[test]
fn a_signal_term_makes_its_row_dearer_by_the_coefficient_times_the_value() {
    let engine = least_cost(&format!(
        "terms: {{candidate.in_flight: 100, signal.{PENDING}: 0.5}}, unreported: missing-as-zero"
    ));
    let rows = [row(0, 5), row(1, 0), row(2, 15)];
    let cells = pending(&[fresh(0.0), fresh(2_000.0), fresh(0.0)]);
    assert_eq!(scores(&engine, &cells, &rows), FIRST_SECOND_THIRD);
}

#[test]
fn a_signal_term_closes_the_sum_behind_the_sends() {
    let engine = least_cost(&format!(
        "terms: {{sent.requests: 1000, signal.{PENDING}: 1}}, unreported: missing-as-zero"
    ));
    let rows = [row(0, 0), row(1, 0), row(2, 0)];
    let mut lease = Lease::default();
    lease.issued_micros = NOW - 7;
    lease.tokens = 317;
    let mut target = Target::default();
    target.id = rows[1].id;
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    let cells = pending(&[fresh(500.0), fresh(0.0), fresh(1_500.0)]);
    assert_eq!(scores(&engine, &cells, &rows), FIRST_SECOND_THIRD);
    assert!(engine.needs().loads, "the sends need the reports");
}

/// As in `has_room_rule`, pricing text-only sends by token needs prompt bytes even with signals.
#[test]
fn a_stage_that_names_a_signal_asks_for_each_requests_size_where_it_prices_the_sends() {
    let priced = |sent: &str| {
        least_cost(&format!(
            "terms: {{{sent}: 1, signal.{PENDING}: 1}}, unreported: missing-as-zero"
        ))
    };
    assert!(priced("sent.tokens").needs().prompt_size);
    assert!(!priced("sent.requests").needs().prompt_size);
    let bounded = |sent: &str| {
        has_room(&format!(
            "used: {{{sent}: 1, signal.{PENDING}: 1}}, capacity_per_worker: 1000"
        ))
    };
    assert!(bounded("sent.tokens").needs().prompt_size);
    assert!(!bounded("sent.requests").needs().prompt_size);
}

#[test]
fn a_row_with_no_value_for_a_named_signal_is_unreported_for_the_scorer() {
    let rows = [row(0, 0), row(1, 1), row(2, 0)];
    let cells = pending(&[fresh(350.0), SignalCell::NONE, fresh(700.0)]);
    // `over-least` charges the second row 350 plus 175 for its one request in flight.
    let over_least = least_cost(&format!(
        "terms: {{signal.{PENDING}: 1}}, unreported: {{over-least: {{request_cost: 175}}}}"
    ));
    assert_eq!(scores(&over_least, &cells, &rows), FIRST_SECOND_THIRD);
    let as_zero = least_cost(&format!(
        "terms: {{signal.{PENDING}: 1}}, unreported: missing-as-zero"
    ));
    assert_eq!(scores(&as_zero, &cells, &rows), SECOND_FIRST_THIRD);
}

#[test]
fn where_every_row_lacks_the_signal_over_least_picks_the_least_requests_in_flight() {
    let engine = least_cost(&format!(
        "terms: {{signal.{PENDING}: 1}}, unreported: {{over-least: {{request_cost: 175}}}}"
    ));
    let rows = [row(0, 3), row(1, 1), row(2, 2)];
    // Without a reported sum, `over-least` uses zero as its base.
    for cells in [
        None,
        Some(pending(&[SignalCell::NONE; 3])),
        Some(pending(&[aged(1.0, 501); 3])),
    ] {
        let mut scores = scores_of(&engine, &facts(cells.as_ref(), 0), &rows);
        scores.sort_by_key(|&(id, _)| id);
        assert_eq!(scores, [(1, 0.0), (2, 1.0), (3, 0.5)]);
    }
}

#[test]
fn a_value_past_its_maximum_age_is_no_value() {
    let engine = least_cost(&format!(
        "terms: {{signal.{PENDING}: 1}}, unreported: {{over-least: {{request_cost: 175}}}}"
    ));
    let rows = [row(0, 0), row(1, 1), row(2, 0)];
    let at_the_age = pending(&[fresh(350.0), aged(0.0, 500), fresh(700.0)]);
    assert_eq!(scores(&engine, &at_the_age, &rows), SECOND_FIRST_THIRD);
    let past_it = pending(&[fresh(350.0), aged(0.0, 501), fresh(700.0)]);
    assert_eq!(scores(&engine, &past_it, &rows), FIRST_SECOND_THIRD);
}

#[test]
fn the_least_reported_cost_is_taken_with_the_signal_terms_in_it() {
    let engine = least_cost(&format!(
        "terms: {{load.running: 100, signal.{PENDING}: 1}}, \
         unreported: {{over-least: {{request_cost: 50}}}}"
    ));
    let report = |running| {
        let mut load = LoadRow::default();
        load.running = running;
        Some(load)
    };
    let mut rows = [row(0, 0), row(1, 0), row(2, 5)];
    rows[0].load = report(1);
    rows[1].load = report(4);
    // The signal shifts the minimum to row two. Row three pays 500 plus 50 per request in flight.
    let turned = [(2, 1.0), (3, 0.5), (1, 0.0)];
    let cells = pending(&[fresh(900.0), fresh(100.0), fresh(0.0)]);
    assert_eq!(scores(&engine, &cells, &rows), turned);
    // Under `over-least`, a missing signal discards the partial sum even with a report.
    rows[2].load = report(9);
    let cells = pending(&[fresh(900.0), fresh(100.0), SignalCell::NONE]);
    assert_eq!(scores(&engine, &cells, &rows), turned);
}

#[test]
fn a_signals_capacity_keeps_the_rows_under_the_bound() {
    let engine = has_room(&format!(
        "used: {{signal.{USED}: 1, request.prompt_tokens: 1}}, \
         capacity_per_worker: signal.{CAPACITY}, headroom: 0.25"
    ));
    let rows: Vec<_> = (0..8).map(|position| row(position, 0)).collect();
    let cells = rooms(&[
        (fresh(1_000.0), fresh(650.0)),
        (fresh(1_000.0), fresh(651.0)),
        (fresh(2_000.0), fresh(1_400.0)),
        (SignalCell::NONE, fresh(1.0)),
        (fresh(1_000.0), SignalCell::NONE),
        // A capacity of zero and one under zero hold nothing.
        (fresh(0.0), fresh(0.0)),
        (fresh(-5.0), fresh(-900.0)),
        (fresh(400.0), fresh(199.0)),
    ]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 100), &rows), [0, 2, 7]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 101), &rows), [7]);
}

#[test]
fn a_rule_sums_a_signal_under_a_written_capacity() {
    let engine = has_room(&format!(
        "used: {{candidate.in_flight: 100, signal.{PENDING}: 1}}, capacity_per_worker: 1000"
    ));
    let rows = [row(0, 2), row(1, 2), row(2, 0), row(3, 0)];
    let cells = pending(&[
        fresh(800.0),
        fresh(801.0),
        aged(1.0, 501),
        aged(1_000.0, 500),
    ]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 0), &rows), [0, 3]);
}

#[test]
fn a_rule_that_names_a_signal_counts_the_profiles_sends() {
    let engine = has_room(&format!(
        "used: {{sent.tokens: 1, signal.{PENDING}: 1}}, capacity_per_worker: 1000"
    ));
    let rows = [row(0, 0), row(1, 0)];
    let cells = pending(&[fresh(700.0), fresh(700.0)]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 0), &rows), [0, 1]);
    let mut lease = Lease::default();
    lease.issued_micros = NOW - 7;
    lease.tokens = 301;
    let mut target = Target::default();
    target.id = rows[0].id;
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    assert_eq!(kept(&engine, &facts(Some(&cells), 0), &rows), [1]);
}

#[test]
fn the_requests_size_alone_under_a_signals_capacity_keeps_the_rows_it_fits() {
    let engine = has_room(&format!(
        "used: {{request.prompt_tokens: 1}}, capacity_per_worker: signal.{CAPACITY}"
    ));
    let rows = [row(0, 0), row(1, 0), row(2, 0)];
    let holds = |capacity: f64| (fresh(capacity), SignalCell::NONE);
    let cells = rooms(&[holds(4_096.0), holds(8_192.0), holds(16_384.0)]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 4_096), &rows), [0, 1, 2]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 4_097), &rows), [1, 2]);
    assert_eq!(
        kept(&engine, &facts(Some(&cells), 16_385), &rows),
        [0u32; 0]
    );
}

#[test]
fn the_output_limit_reserves_room_in_a_rule_that_names_a_signal() {
    let engine = has_room(&format!(
        "used: {{signal.{USED}: 1, request.max_output_tokens: 0.25, request.prompt_tokens: 1}}, \
         capacity_per_worker: signal.{CAPACITY}"
    ));
    let rows = [row(0, 0), row(1, 0)];
    let cells = rooms(&[
        (fresh(1_000.0), fresh(700.0)),
        (fresh(1_000.0), fresh(701.0)),
    ]);
    let with_limit = |limit| {
        let mut facts = facts(Some(&cells), 100);
        facts.max_output_tokens = limit;
        facts
    };
    assert_eq!(kept(&engine, &with_limit(796), &rows), [0, 1]);
    assert_eq!(kept(&engine, &with_limit(800), &rows), [0]);
}

/// A signal capacity supplies the worker value a request-only sum lacks.
#[test]
fn the_output_limit_alone_under_a_signals_capacity_keeps_the_rows_it_fits() {
    let engine = has_room(&format!(
        "used: {{request.max_output_tokens: 1}}, capacity_per_worker: signal.{CAPACITY}"
    ));
    let rows = [row(0, 0), row(1, 0)];
    let holds = |capacity: f64| (fresh(capacity), SignalCell::NONE);
    let cells = rooms(&[holds(4_096.0), holds(8_192.0)]);
    let with_limit = |limit| {
        let mut facts = facts(Some(&cells), 0);
        facts.max_output_tokens = limit;
        facts
    };
    assert_eq!(kept(&engine, &with_limit(4_096), &rows), [0, 1]);
    assert_eq!(kept(&engine, &with_limit(4_097), &rows), [1]);
}

#[test]
fn a_signal_alone_under_a_number_is_a_rule_and_the_requests_size_alone_is_none() {
    let engine = has_room(&format!(
        "used: {{signal.{PENDING}: 1}}, capacity_per_worker: 1000"
    ));
    let rows = [row(0, 0), row(1, 0)];
    let cells = pending(&[fresh(1_000.0), fresh(1_001.0)]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 0), &rows), [0]);
    let error = refused(
        "healthy, {has-room: {used: {request.prompt_tokens: 1}, capacity_per_worker: 1000}}",
        "least-requests",
    );
    assert_eq!(error.field_path(), "profiles.p.filter[1].has-room.used");
    assert!(
        matches!(&error, SpecError::BadField { value, reason, .. } if value == "request.prompt_tokens" && *reason == "at least one field or signal of the worker beside the request's own values"),
        "{error}"
    );
}

#[test]
fn a_rule_that_names_a_signal_and_one_that_names_none_each_keep_what_they_kept_alone() {
    let by_report = "{has-room: {used: {load.resident_tokens: 1}, capacity_per_worker: 1000}}";
    let by_signal = format!(
        "{{has-room: {{used: {{signal.{USED}: 1}}, capacity_per_worker: signal.{CAPACITY}}}}}"
    );
    let engine = |filters: &str| {
        document(filters, "least-requests")
            .validate()
            .expect("a valid document")
    };
    let both = engine(&format!("healthy, {by_report}, {by_signal}"));
    let report_alone = engine(&format!("healthy, {by_report}"));
    let signal_alone = engine(&format!("healthy, {by_signal}"));
    let mut rows: Vec<_> = (0..4).map(|position| row(position, 0)).collect();
    for (row, resident) in rows.iter_mut().zip([900, 1_100, 900, 1_100]) {
        row.load_sampled_at_micros = NOW;
        let mut load = LoadRow::default();
        load.resident_tokens = resident;
        load.resident_counted = true;
        row.load = Some(load);
    }
    let room = |used: f64| (fresh(100.0), fresh(used));
    let cells = rooms(&[room(50.0), room(50.0), room(150.0), room(150.0)]);
    let request = facts(Some(&cells), 0);
    assert_eq!(kept_at(&both, 1, &request, &rows), [0, 2]);
    assert_eq!(kept_at(&both, 2, &request, &rows), [0, 1]);
    assert_eq!(kept_at(&report_alone, 1, &request, &rows), [0, 2]);
    assert_eq!(kept_at(&signal_alone, 1, &request, &rows), [0, 1]);
    assert!(!report_alone.needs().signal_cells);
    assert!(both.needs().signal_cells);
}

#[test]
fn a_capacity_past_its_signals_maximum_age_is_no_capacity() {
    let engine = has_room(&format!(
        "used: {{candidate.in_flight: 1}}, capacity_per_worker: signal.{PENDING}"
    ));
    let rows = [row(0, 1), row(1, 1), row(2, 1)];
    let cells = pending(&[aged(8.0, 500), aged(8.0, 501), fresh(8.0)]);
    assert_eq!(kept(&engine, &facts(Some(&cells), 0), &rows), [0, 2]);
}

#[test]
fn under_a_capacity_of_zero_no_row_fits_and_the_decision_stands() {
    let engine = has_room(&format!(
        "used: {{candidate.in_flight: 1}}, capacity_per_worker: signal.{CAPACITY}"
    ));
    // A plain comparison would let the empty second row fit a zero capacity.
    let rows = [row(0, 3), row(1, 0), row(2, 2)];
    let cells = rooms(&[(fresh(0.0), SignalCell::NONE); 3]);
    let request = facts(Some(&cells), 0);
    assert_eq!(kept(&engine, &request, &rows), [0u32; 0]);
    let decision = decide(&engine, &request, &rows);
    assert!(
        !matches!(decision, Decision::Shed(_)),
        "a soft filter sheds nothing"
    );
    let pick = decision.pick().expect("the decision stands");
    assert_eq!(
        pick.targets.first().map(|target| target.id),
        Some(WorkerId(2))
    );
}

#[test]
fn the_views_report_age_and_a_signals_age_each_reach_their_own() {
    let engine = serde_yaml::from_str::<PolicySpec>(&format!(
        "apiVersion: {API_VERSION}
view: {{ max_report_age_ms: 100 }}
signals:
  {PENDING}: {{ unit: tokens, max_age_ms: 500 }}
profiles:
  p:
    filter:
      - healthy
      - has-room: {{used: {{load.queued: 1, signal.{PENDING}: 1}}, capacity_per_worker: 10}}
    score: [least-requests]
    pick: best
"
    ))
    .expect("a policy document")
    .validate()
    .expect("a rule under the view's report age");
    // Report and signal ages in milliseconds, respectively.
    let ages = [(50, 300), (150, 0), (0, 501), (0, 500)];
    let mut rows: Vec<_> = (0..4).map(|position| row(position, 0)).collect();
    for (row, (report, _)) in rows.iter_mut().zip(ages) {
        row.load_sampled_at_micros = NOW - report * 1_000;
        let mut load = LoadRow::default();
        load.queued = 1;
        row.load = Some(load);
    }
    let cells = ages.map(|(_, signal)| aged(1.0, signal)).to_vec();
    let cells = SignalCells::new(cells, 1);
    // The first signal is older than the view allows for reports but within its own limit.
    assert_eq!(kept(&engine, &facts(Some(&cells), 0), &rows), [0, 3]);
}

#[test]
fn at_a_pair_each_sides_stage_reads_its_own_sides_cells() {
    let engine = serde_yaml::from_str::<PolicySpec>(&format!(
        "apiVersion: {API_VERSION}
signals:
  {PENDING}: {{ unit: tokens }}
profiles:
  side:
    score:
      - least-cost: {{terms: {{signal.{PENDING}: 1}}, unreported: missing-as-zero}}
    pick: best
bindings:
  - plan: pd-pair
    profile: {{ prefill: side, decode: side }}
"
    ))
    .expect("a policy document")
    .validate()
    .expect("a pair's document");
    let side = |first: u64| -> Vec<Candidate> {
        (0..2)
            .map(|position| {
                let mut row = Candidate::default();
                row.position = position;
                row.id = WorkerId(first + u64::from(position));
                row.pair_class = 1;
                row
            })
            .collect()
    };
    let (prefills, decodes) = (side(31), side(41));
    let one = |values: [f64; 2]| SignalCells::new(values.map(fresh).to_vec(), 1);
    // Neither pool should use the request's cells, which would tie both pairs of rows.
    let (prefill, decode, request) = (one([900.0, 100.0]), one([100.0, 900.0]), one([5.0, 5.0]));
    let mut facts = RequestFacts::default();
    facts.phase = Phase::Prefill;
    facts.now_micros = NOW;
    facts.signal_cells = Some(&request);
    let cx = Constraints::default();
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    pools.prefill_signal_cells = Some(&prefill);
    pools.decode_signal_cells = Some(&decode);
    let decision = engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        pools,
        &cx,
        &cx,
        &mut Scratch::new(),
    );
    let first = decision
        .pick()
        .and_then(|pick| pick.targets.first().copied());
    let first = first.expect("a pair was available");
    assert_eq!(first.id, WorkerId(32));
    assert_eq!(
        first.pair.map(|Pair { decode_id, .. }| decode_id),
        Some(WorkerId(41))
    );
}

#[test]
fn where_every_row_lacks_the_value_the_filter_steps_aside() {
    let engine = has_room(&format!(
        "used: {{signal.{USED}: 1}}, capacity_per_worker: signal.{CAPACITY}"
    ));
    let rows = [row(0, 3), row(1, 1), row(2, 2)];
    let picks_the_least = |facts: &RequestFacts<'_>| {
        assert_eq!(kept(&engine, facts, &rows), [0u32; 0]);
        let decision = decide(&engine, facts, &rows);
        assert!(
            !matches!(decision, Decision::Shed(_)),
            "a soft filter sheds nothing"
        );
        let pick = decision.pick().expect("the decision stands");
        assert_eq!(
            pick.targets.first().map(|target| target.id),
            Some(WorkerId(2))
        );
    };
    let cells = rooms(&[(SignalCell::NONE, fresh(1.0)); 3]);
    picks_the_least(&facts(Some(&cells), 0));
    picks_the_least(&facts(None, 0));
}

#[test]
fn an_undeclared_signal_is_refused_by_the_path_of_its_term() {
    const WHY: &str = "a signal the document declares";
    let score = |terms: &str| {
        format!("{{least-cost: {{terms: {{{terms}}}, unreported: missing-as-zero}}}}")
    };
    let rule = |rule: &str| format!("healthy, {{has-room: {{{rule}}}}}");
    for (error, path, written) in [
        (
            refused("healthy", &score("signal.kv_nothing: 1")),
            "profiles.p.score[0].least-cost.terms",
            "signal.kv_nothing",
        ),
        (
            refused("healthy", &score("signal.: 1")),
            "profiles.p.score[0].least-cost.terms",
            "signal.",
        ),
        (
            refused(
                &rule("used: {signal.kv_nothing: 1}, capacity_per_worker: 10"),
                "least-requests",
            ),
            "profiles.p.filter[1].has-room.used",
            "signal.kv_nothing",
        ),
        (
            refused(
                &rule(&format!(
                    "used: {{signal.{USED}: 1}}, capacity_per_worker: signal.kv_nothing"
                )),
                "least-requests",
            ),
            "profiles.p.filter[1].has-room.capacity_per_worker",
            "signal.kv_nothing",
        ),
    ] {
        assert_eq!(error.field_path(), path, "{written}");
        assert!(
            matches!(&error, SpecError::BadField { value, reason, .. } if value == written && *reason == WHY),
            "{written}: {error}"
        );
    }
    let bare = refused("healthy", &score(&format!("{PENDING}: 1")));
    assert!(
        matches!(&bare, SpecError::BadField { value, reason, .. } if value == PENDING && *reason == "a field this build reads"),
        "{bare}"
    );
}

#[test]
fn a_signal_term_needs_the_rule_of_an_unreported_row() {
    let error = refused(
        "healthy",
        &format!("{{least-cost: {{terms: {{signal.{PENDING}: 1}}}}}}"),
    );
    assert_eq!(
        error.field_path(),
        "profiles.p.score[0].least-cost.unreported"
    );
    let plain = document("healthy", "{least-cost: {terms: {candidate.in_flight: 1}}}");
    assert!(plain.validate().is_ok());
}

#[test]
fn a_profile_whose_stage_names_a_signal_declares_the_cells_and_no_other_does() {
    let priced = least_cost(&format!(
        "terms: {{signal.{PENDING}: 1}}, unreported: missing-as-zero"
    ));
    assert!(priced.needs().signal_cells);
    assert!(priced.needs_for("m", Phase::Single).signal_cells);
    assert!(!priced.needs().loads, "a signal is no report");
    let bounded = has_room(&format!(
        "used: {{candidate.in_flight: 1}}, capacity_per_worker: signal.{CAPACITY}"
    ));
    assert!(bounded.needs().signal_cells);
    let summed = has_room(&format!(
        "used: {{signal.{USED}: 1}}, capacity_per_worker: 10"
    ));
    assert!(summed.needs().signal_cells);
    let unread = least_cost("terms: {candidate.in_flight: 1}");
    assert!(!unread.needs().signal_cells);
    let plain = has_room("used: {candidate.in_flight: 1}, capacity_per_worker: 10");
    assert!(!plain.needs().signal_cells);
}

/// Neither the signal nor the in-flight count itself requires a load report.
#[test]
fn a_scorer_that_names_a_signal_asks_for_the_reports_a_term_beside_it_reads() {
    let beside = |term: &str| {
        least_cost(&format!(
            "terms: {{{term}: 1, signal.{PENDING}: 1}}, unreported: missing-as-zero"
        ))
    };
    assert!(beside("load.queued").needs().loads);
    assert!(!beside("candidate.in_flight").needs().loads);
}

#[test]
fn a_document_that_declares_no_signals_reads_no_cell_and_decides_as_it_did() {
    let spec: PolicySpec = serde_yaml::from_str(&format!(
        "apiVersion: {API_VERSION}
profiles:
  p:
    filter: [healthy, {{has-room: {{used: {{candidate.in_flight: 1}}, capacity_per_worker: 12}}}}]
    score: [{{least-cost: {{terms: {{candidate.in_flight: 100}}}}}}]
    pick: best
"
    ))
    .expect("a policy document");
    let engine = spec.validate().expect("a document with no signals");
    assert!(!engine.needs().signal_cells);
    let rows = [row(0, 5), row(1, 0), row(2, 15), row(3, 10)];
    let quiet = [fresh(0.0), fresh(1e9), fresh(0.0)];
    let loud = [fresh(1e9), fresh(1.0), fresh(1e9)];
    let handed = cells(&[quiet, loud, quiet, quiet]);
    for request in [facts(None, 0), facts(Some(&handed), 0)] {
        assert_eq!(kept(&engine, &request, &rows), [0, 1, 3]);
        assert_eq!(
            scores_of(&engine, &request, &rows),
            [(2, 1.0), (1, 0.5), (4, 0.0)]
        );
    }
}

#[test]
fn the_reports_two_capacity_names_bound_a_row() {
    let engine = has_room(&format!(
        "used: {{signal.{USED}: 1, request.prompt_tokens: 1}}, \
         capacity_per_worker: signal.{CAPACITY}, headroom: 0.5"
    ));
    let rows = [row(0, 0), row(1, 0), row(2, 0)];
    let cells = rooms(&[
        (fresh(131_072.0), fresh(60_000.0)),
        (fresh(131_072.0), fresh(65_000.0)),
        (fresh(262_144.0), fresh(65_000.0)),
    ]);
    let request = facts(Some(&cells), 4_096);
    assert_eq!(kept(&engine, &request, &rows), [0, 2]);
    let decision = decide(&engine, &request, &rows);
    let pick = decision.pick().expect("the rows route");
    assert_ne!(
        pick.targets.first().map(|target| target.id),
        Some(WorkerId(2))
    );
}
