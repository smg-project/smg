//! Only bare `has-room` reads the host's bit. A rule compares usage with each worker's capacity.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use std::collections::BTreeMap;

use smg_grand_central::{
    document::{
        Capacity, FilterSpec, FilterStage, HasRoomParams, PolicySpec, SpecError, API_VERSION,
    },
    engine::{
        Candidate, Constraints, Decision, Engine, LoadRow, PoolFacts, RequestFacts, Scratch,
        Target, WorkerId,
    },
    stages::Lifecycle,
    tracking::{Lease, Side},
};

const NOW: u64 = 1_000_000;
const RESIDENT: &str =
    r#"{"has-room":{"used":{"load.resident_tokens":1},"capacity_per_worker":1000}}"#;

fn document(filters: &str) -> PolicySpec {
    serde_json::from_str(&format!(
        r#"{{"apiVersion":"{API_VERSION}","profiles":{{"p":{{"filter":[{filters}],"pick":"random"}}}}}}"#
    ))
    .expect("a policy document")
}

fn policy(filters: &str) -> Engine {
    document(filters).validate().expect("a valid policy")
}

fn row(position: u32, resident: u32) -> Candidate {
    let mut row = Candidate::default();
    row.position = position;
    row.id = WorkerId(u64::from(position) + 1);
    row.health.healthy = true;
    row.load_sampled_at_micros = NOW;
    row.load = Some({
        let mut load = LoadRow::default();
        load.resident_tokens = resident;
        load.resident_counted = true;
        load
    });
    row
}

fn request(prompt_tokens: u32) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.now_micros = NOW;
    facts.prompt_tokens = prompt_tokens;
    facts
}

fn with_limit(prompt_tokens: u32, limit: u32) -> RequestFacts<'static> {
    let mut facts = request(prompt_tokens);
    facts.max_output_tokens = limit;
    facts
}

/// `retain` must agree with per-row `keep`, including order.
fn kept(policy: &Engine, at: usize, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Vec<u32> {
    let filter = &policy.profiles()[0].filters[at];
    let cx = Constraints::default();
    let mut kept: Vec<u32> = rows.iter().map(|row| row.position).collect();
    filter.retain(facts, rows, &cx, &mut kept);
    let alone: Vec<u32> = rows
        .iter()
        .filter(|row| filter.keep(facts, row, &cx))
        .map(|row| row.position)
        .collect();
    assert_eq!(kept, alone, "the pass and the row's own word");
    kept
}

fn picked(policy: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Option<WorkerId> {
    let mut pool = PoolFacts::default();
    pool.pool_size = rows.len() as u32;
    let decision = policy.decide(
        facts,
        &pool,
        rows,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(
        !matches!(decision, Decision::Shed(_)),
        "a soft filter sheds nothing"
    );
    let pick = decision.pick()?;
    pick.targets.first().map(|target| target.id)
}

#[test]
fn a_row_at_or_under_the_bound_is_kept_and_a_row_over_it_is_dropped() {
    let policy = policy(RESIDENT);
    let rows = [row(0, 999), row(1, 1_000), row(2, 1_001)];
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0, 1]);
    assert_eq!(policy.profiles()[0].filters[0].name(), "has-room");
}

#[test]
fn a_pass_keeps_the_rows_that_fit_in_the_lists_order() {
    let policy = policy(RESIDENT);
    let rows = [
        row(0, 1_001),
        row(1, 999),
        row(2, 2_000),
        row(3, 1_000),
        row(4, 1),
        row(5, 1_001),
    ];
    assert_eq!(kept(&policy, 0, &request(0), &rows), [1, 3, 4]);
}

#[test]
fn a_headroom_keeps_its_share_of_the_capacity_free() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1},"capacity_per_worker":200000,"headroom":0.05}}"#,
    );
    let rows = [row(0, 189_999), row(1, 190_000), row(2, 190_001)];
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0, 1]);
}

#[test]
fn the_requests_size_counts_where_the_rule_names_it() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"request.prompt_tokens":1},"capacity_per_worker":1000}}"#,
    );
    let rows = [row(0, 700), row(1, 900)];
    assert_eq!(kept(&policy, 0, &request(100), &rows), [0, 1]);
    assert_eq!(kept(&policy, 0, &request(101), &rows), [0]);
    assert_eq!(kept(&policy, 0, &request(301), &rows), [0u32; 0]);
    // For text alone, prompts and sends estimate one token per four bytes.
    let worded = |prompt_bytes| {
        let mut facts = request(0);
        facts.prompt_bytes = prompt_bytes;
        facts
    };
    assert_eq!(kept(&policy, 0, &worded(400), &rows), [0, 1]);
    assert_eq!(kept(&policy, 0, &worded(404), &rows), [0]);
    let unsized_rule = self::policy(RESIDENT);
    assert_eq!(kept(&unsized_rule, 0, &request(301), &rows), [0, 1]);
}

/// The named term adds the signed coefficient times the limit per row. An unset limit adds zero.
#[test]
fn the_requests_output_limit_reserves_room_where_the_rule_names_it() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"request.max_output_tokens":0.5,"request.prompt_tokens":1},"capacity_per_worker":1000}}"#,
    );
    let rows = [row(0, 700), row(1, 800)];
    assert_eq!(kept(&policy, 0, &with_limit(100, 200), &rows), [0, 1]);
    assert_eq!(kept(&policy, 0, &with_limit(100, 202), &rows), [0]);
    assert_eq!(kept(&policy, 0, &with_limit(200, 0), &rows), [0, 1]);
}

#[test]
fn the_output_limits_coefficient_counts_with_its_sign() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"request.max_output_tokens":-1},"capacity_per_worker":1000}}"#,
    );
    let rows = [row(0, 1_100)];
    assert_eq!(kept(&policy, 0, &with_limit(0, 100), &rows), [0]);
    assert_eq!(kept(&policy, 0, &with_limit(0, 99), &rows), [0u32; 0]);
}

#[test]
fn a_rule_that_names_no_output_limit_keeps_its_rows_under_any_limit() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"request.prompt_tokens":1},"capacity_per_worker":1000}}"#,
    );
    let rows = [row(0, 899), row(1, 900), row(2, 901)];
    for limit in [0, 1, 4_096, u32::MAX] {
        let asks = with_limit(100, limit);
        assert_eq!(kept(&policy, 0, &asks, &rows), [0, 1], "limit {limit}");
    }
}

/// Here a report past the age limit leaves no room. Through the limit, reserve output as usual.
#[test]
fn the_output_limit_reserves_room_under_the_views_report_age_limit() {
    const LIMIT_MS: u64 = 27;
    let mut spec = document(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"request.max_output_tokens":2},"capacity_per_worker":1000}}"#,
    );
    spec.view.max_report_age_ms = Some(LIMIT_MS);
    let limited = spec.validate().expect("a valid policy");
    let mut stale = row(2, 10);
    stale.load_sampled_at_micros = NOW - LIMIT_MS * 1_000 - 1;
    let rows = [row(0, 600), row(1, 601), stale];
    assert_eq!(kept(&limited, 0, &with_limit(0, 199), &rows), [0, 1]);
    assert_eq!(kept(&limited, 0, &with_limit(0, 200), &rows), [0]);
}

#[test]
fn where_no_row_has_room_the_filter_steps_aside_and_every_row_stands() {
    let policy = policy(&format!(r#""healthy",{RESIDENT}"#));
    let mut rows = [row(0, 1_001), row(1, 2_000), row(2, 3_000)];
    assert_eq!(kept(&policy, 1, &request(0), &rows), [0u32; 0]);
    for healthy in 0..rows.len() {
        for (at, row) in rows.iter_mut().enumerate() {
            row.health.healthy = at == healthy;
        }
        assert_eq!(
            picked(&policy, &request(0), &rows),
            Some(rows[healthy].id),
            "row {healthy} stands"
        );
    }
}

#[test]
fn a_row_that_lacks_a_named_value_has_no_room() {
    let policy = policy(RESIDENT);
    let reported = row(0, 10);
    let mut unreported = row(1, 0);
    unreported.load = None;
    let mut uncounted = row(2, 10);
    if let Some(load) = uncounted.load.as_mut() {
        load.resident_counted = false;
    }
    let rows = [reported, unreported, uncounted];
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0]);
    // Missing counts matter only for terms the rule reads.
    let running =
        self::policy(r#"{"has-room":{"used":{"load.running":1},"capacity_per_worker":2}}"#);
    assert_eq!(kept(&running, 0, &request(0), &rows), [0, 2]);
    let mut candidate = unreported;
    candidate.position = 0;
    candidate.id = WorkerId(7);
    let silent = [candidate, unreported];
    assert_eq!(kept(&policy, 0, &request(0), &silent), [0u32; 0]);
    assert!(picked(&policy, &request(0), &silent).is_some());
    let counted =
        self::policy(r#"{"has-room":{"used":{"candidate.in_flight":1},"capacity_per_worker":2}}"#);
    let busy = |in_flight| {
        let mut record = unreported;
        record.in_flight = in_flight;
        record
    };
    assert!(counted.profiles()[0].filters[0].keep(&request(0), &busy(2), &Constraints::default()));
    assert!(!counted.profiles()[0].filters[0].keep(&request(0), &busy(3), &Constraints::default()));
}

/// Reports can retire sends. The request already supplies its output limit.
#[test]
fn the_rule_needs_reports_where_a_term_reads_them_or_the_sends() {
    for (used, loads) in [
        (r#"{"load.resident_tokens":1}"#, true),
        (r#"{"sent.requests":1}"#, true),
        (r#"{"sent.tokens":1}"#, true),
        (r#"{"load.resident_tokens":1,"sent.tokens":1}"#, true),
        (
            r#"{"candidate.in_flight":1,"request.prompt_tokens":1}"#,
            false,
        ),
        (
            r#"{"candidate.in_flight":1,"request.max_output_tokens":1}"#,
            false,
        ),
    ] {
        let policy = policy(&format!(
            r#"{{"has-room":{{"used":{used},"capacity_per_worker":10}}}}"#
        ));
        let filter = &policy.profiles()[0].filters[0];
        assert_eq!(filter.needs().loads, loads, "{used}");
        let sized = used.contains("request.prompt_tokens") || used.contains("sent.tokens");
        assert_eq!(filter.needs().prompt_size, sized, "{used}");
        assert_eq!(policy.needs().prompt_size, sized, "{used}, the document");
        assert!(filter.soft() && filter.row_wise() && !filter.refuses_by_reports());
    }
}

#[test]
fn a_report_past_the_views_limit_reads_as_no_report() {
    const LIMIT_MS: u64 = 27;
    const EDGE: u64 = NOW - LIMIT_MS * 1_000;
    let sampled = |position, sample| {
        let mut row = row(position, 10);
        row.load_sampled_at_micros = sample;
        row
    };
    let rows = [sampled(0, EDGE), sampled(1, EDGE - 1)];
    let mut spec = document(RESIDENT);
    spec.view.max_report_age_ms = Some(LIMIT_MS);
    let limited = spec.validate().expect("a valid policy");
    assert_eq!(kept(&limited, 0, &request(0), &rows), [0]);
    // A document with no limit reads a report of any age.
    assert_eq!(kept(&policy(RESIDENT), 0, &request(0), &rows), [0, 1]);
}

#[test]
fn a_count_that_holds_no_send_leaves_the_other_terms_of_the_rule() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"sent.tokens":1},"capacity_per_worker":1000}}"#,
    );
    let rows = [row(0, 999), row(1, 1_001)];
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0]);
    let mut lease = Lease::default();
    lease.issued_micros = NOW + 1;
    lease.tokens = 2;
    let mut target = Target::default();
    target.id = rows[0].id;
    policy.on_dispatched(&lease, &target, Side::Single, 0);
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0u32; 0]);
}

#[test]
fn a_send_takes_room_until_a_report_or_the_profiles_limit_ends_it() {
    const START: u64 = 91_300;
    const DELAY: u32 = 47;
    const TOKENS: u32 = 317;
    let document: PolicySpec = serde_json::from_str(&format!(
        r#"{{"apiVersion":"{API_VERSION}","profiles":{{"p":{{"sent_ttl_ms":17,
            "filter":[{{"has-room":{{"used":{{"sent.tokens":1}},"capacity_per_worker":500}}}}],"pick":"random"}}}}}}"#
    ))
    .expect("a policy document");
    let policy = document
        .validate()
        .expect("the rule reads the sends the limit ages");
    let send = |row: &Candidate| {
        let mut lease = Lease::default();
        lease.issued_micros = START;
        lease.tokens = TOKENS;
        let mut target = Target::default();
        target.id = row.id;
        target.dp_rank = row.dp_rank;
        policy.on_dispatched(&lease, &target, Side::Single, DELAY);
    };
    let at = START + u64::from(DELAY);
    let facts = |now_micros| {
        let mut request_facts = RequestFacts::default();
        request_facts.now_micros = now_micros;
        request_facts
    };
    let mut a = row(0, 0);
    a.load_sampled_at_micros = at - 1;
    let mut b = row(1, 0);
    b.load_sampled_at_micros = at - 1;
    send(&a);
    assert_eq!(kept(&policy, 0, &facts(at + 400), &[a, b]), [0, 1]);
    send(&a);
    assert_eq!(
        kept(&policy, 0, &facts(at + 400), &[a, b]),
        [1],
        "two sends of 317 tokens are over 500"
    );
    assert_eq!(kept(&policy, 0, &facts(at + 17_000), &[a, b]), [0, 1]);
    // With no report delay, even a sample at the send instant ends both sends.
    a.load_sampled_at_micros = at;
    assert_eq!(kept(&policy, 0, &facts(at + 400), &[a, b]), [0, 1]);
}

#[test]
fn a_send_takes_room_past_a_report_sampled_sooner_than_the_profiles_delay() {
    const SENT_AT: u64 = 91_347;
    let document: PolicySpec = serde_json::from_str(&format!(
        r#"{{"apiVersion":"{API_VERSION}","profiles":{{"p":{{"sent_report_delay_ms":5,
            "filter":[{{"has-room":{{"used":{{"sent.tokens":1}},"capacity_per_worker":300}}}}],"pick":"random"}}}}}}"#
    ))
    .expect("a policy document");
    let policy = document
        .validate()
        .expect("the rule reads the sends the delay holds");
    let mut a = row(0, 0);
    let b = row(1, 0);
    let mut lease = Lease::default();
    lease.issued_micros = SENT_AT;
    lease.tokens = 317;
    let mut target = Target::default();
    target.id = a.id;
    target.dp_rank = a.dp_rank;
    policy.on_dispatched(&lease, &target, Side::Single, 0);
    let mut facts = RequestFacts::default();
    facts.now_micros = SENT_AT + 9_000;
    a.load_sampled_at_micros = SENT_AT + 3_000;
    assert_eq!(kept(&policy, 0, &facts, &[a, b]), [1]);
    a.load_sampled_at_micros = SENT_AT + 5_000;
    assert_eq!(kept(&policy, 0, &facts, &[a, b]), [0, 1]);
}

#[test]
fn a_sends_request_and_its_tokens_each_take_room_by_their_own_coefficient() {
    let policy = policy(
        r#"{"has-room":{"used":{"sent.requests":100,"sent.tokens":1},"capacity_per_worker":250}}"#,
    );
    let rows = [row(0, 0), row(1, 0)];
    let send = || {
        let mut lease = Lease::default();
        lease.issued_micros = NOW + 1;
        lease.tokens = 50;
        let mut target = Target::default();
        target.id = rows[0].id;
        policy.on_dispatched(&lease, &target, Side::Single, 0);
    };
    // One send detects applying the request weight to tokens. Two detect the reverse.
    send();
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0, 1]);
    send();
    assert_eq!(kept(&policy, 0, &request(0), &rows), [1]);
}

#[test]
fn a_send_of_text_alone_takes_room_by_its_bytes_over_four() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"sent.tokens":1,
            "request.prompt_tokens":1},"capacity_per_worker":1000}}"#,
    );
    let rows = [row(0, 800), row(1, 0)];
    let mut text = request(0);
    text.prompt_bytes = 404;
    assert_eq!(kept(&policy, 0, &text, &rows), [0, 1]);
    let mut lease = Lease::default();
    lease.issued_micros = NOW + 1;
    lease.bytes = 404;
    let mut target = Target::default();
    target.id = rows[0].id;
    policy.on_dispatched(&lease, &target, Side::Single, 0);
    assert_eq!(kept(&policy, 0, &text, &rows), [1]);
}

/// For text alone, `sent.tokens` needs prompt bytes even without a prompt term. A host
/// that can forward text unread may omit the count unless a stage asks.
#[test]
fn a_rule_that_prices_the_sends_by_their_tokens_asks_for_each_requests_size() {
    let policy = policy(
        r#"{"has-room":{"used":{"load.resident_tokens":1,"sent.tokens":1},"capacity_per_worker":1000}}"#,
    );
    assert!(policy.needs().prompt_size, "the document asks for the size");
    let counted =
        self::policy(r#"{"has-room":{"used":{"sent.requests":1},"capacity_per_worker":10}}"#);
    assert!(
        !counted.needs().prompt_size,
        "a count of sends reads no size"
    );
    let rows = [row(0, 900), row(1, 0)];
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0, 1]);
    let mut lease = Lease::default();
    lease.issued_micros = NOW + 1;
    lease.bytes = 404;
    let mut target = Target::default();
    target.id = rows[0].id;
    policy.on_dispatched(&lease, &target, Side::Single, 0);
    assert_eq!(kept(&policy, 0, &request(0), &rows), [1]);
}

#[test]
fn the_rule_ahead_of_a_hard_filter_decides_as_the_rule_behind_it() {
    let ahead = policy(&format!(r#"{RESIDENT},"healthy""#));
    let behind = policy(&format!(r#""healthy",{RESIDENT}"#));
    let sick = |position, resident| {
        let mut row = row(position, resident);
        row.health.healthy = false;
        row
    };
    let rows = [sick(0, 10), row(1, 1_001), row(2, 10)];
    for policy in [&ahead, &behind] {
        assert_eq!(picked(policy, &request(0), &rows), Some(rows[2].id));
    }
    // If no healthy row fits, only the soft rule steps aside, regardless of filter order.
    let rows = [sick(0, 10), row(1, 1_001)];
    for policy in [&ahead, &behind] {
        assert_eq!(picked(policy, &request(0), &rows), Some(rows[1].id));
    }
}

#[test]
fn each_part_of_the_rule_is_refused_at_its_path() {
    let refused = |rule: &str| {
        document(&format!(r#""healthy",{{"has-room":{rule}}}"#))
            .validate()
            .expect_err("a refused rule")
    };
    const AT: &str = "profiles.p.filter[1].has-room";
    const COEFFICIENT: &str = "a finite number other than zero, of magnitude at most 1e15";
    const OF_A_WORKER: &str =
        "at least one field or signal of the worker beside the request's own values";
    for (rule, field, written, why) in [
        (
            r#"{"used":{},"capacity_per_worker":10}"#,
            "used",
            "{}",
            "at least one field with its coefficient",
        ),
        (
            r#"{"used":{"request.prompt_tokens":1},"capacity_per_worker":10}"#,
            "used",
            "request.prompt_tokens",
            OF_A_WORKER,
        ),
        (
            r#"{"used":{"load.running":1,"request.max_output_tokens":0},"capacity_per_worker":10}"#,
            "used.request.max_output_tokens",
            "0",
            COEFFICIENT,
        ),
        // Even with valid coefficients, request terms alone read no worker value under fixed
        // capacity. The refusal names the first key in sorted order.
        (
            r#"{"used":{"request.max_output_tokens":-1},"capacity_per_worker":10}"#,
            "used",
            "request.max_output_tokens",
            OF_A_WORKER,
        ),
        (
            r#"{"used":{"request.prompt_tokens":1,"request.max_output_tokens":1},"capacity_per_worker":10}"#,
            "used",
            "request.max_output_tokens",
            OF_A_WORKER,
        ),
        // An invalid capacity takes precedence over a request-only sum.
        (
            r#"{"used":{"request.prompt_tokens":1},"capacity_per_worker":"load.capacity"}"#,
            "capacity_per_worker",
            "load.capacity",
            "a declared signal, written signal.<name>",
        ),
        (
            r#"{"used":{"load.nothing":1},"capacity_per_worker":10}"#,
            "used",
            "load.nothing",
            "a field this build reads",
        ),
        // An admission's load limit's own name: no stage's rule takes it.
        (
            r#"{"used":{"sent.uncached_tokens":1},"capacity_per_worker":10}"#,
            "used",
            "sent.uncached_tokens",
            "a field this build reads",
        ),
        (
            r#"{"used":{"load.running":0},"capacity_per_worker":10}"#,
            "used.load.running",
            "0",
            COEFFICIENT,
        ),
        (
            r#"{"used":{"load.running":1e16},"capacity_per_worker":10}"#,
            "used.load.running",
            "10000000000000000",
            COEFFICIENT,
        ),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":0}"#,
            "capacity_per_worker",
            "0",
            "a finite number above zero",
        ),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":-3}"#,
            "capacity_per_worker",
            "-3",
            "a finite number above zero",
        ),
        // Only a declared signal can name a capacity in this rule.
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":"load.capacity"}"#,
            "capacity_per_worker",
            "load.capacity",
            "a declared signal, written signal.<name>",
        ),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":"load.max_running"}"#,
            "capacity_per_worker",
            "load.max_running",
            "a capacity of this rule: the worker's running window is written as the `limit` of an admission's load limit",
        ),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":10,"headroom":1}"#,
            "headroom",
            "1",
            "a number from 0 to under 1",
        ),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":10,"headroom":-0.1}"#,
            "headroom",
            "-0.1",
            "a number from 0 to under 1",
        ),
    ] {
        let error = refused(rule);
        let path = format!("{AT}.{field}");
        assert_eq!(error.field_path(), path, "{rule}");
        assert!(
            matches!(&error, SpecError::BadField { value, reason, .. } if value == written && *reason == why),
            "{rule}: {error}"
        );
    }
}

/// Catch `has-room:` before YAML's typed read turns null into an empty map.
#[test]
fn a_rule_that_leaves_a_part_out_is_refused_at_the_parse() {
    let slip = "expected a rule with `used` and `capacity_per_worker`, or the bare name `has-room`";
    let yaml = format!(
        "apiVersion: {API_VERSION}\nprofiles:\n  p:\n    filter:\n      - has-room:\n    pick: random\n"
    );
    let slipped = serde_yaml::from_str::<PolicySpec>(&yaml)
        .expect_err("an empty rule")
        .to_string();
    assert!(
        slipped.starts_with("profiles.p.filter[0].has-room: ") && slipped.contains(slip),
        "{slipped}"
    );
    for (rule, message) in [
        ("null", slip),
        ("{}", "missing field `used`"),
        (r#"{"capacity_per_worker":10}"#, "missing field `used`"),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":10,"room":2}"#,
            "unknown field `room`",
        ),
        (
            r#"{"used":{"load.running":1,"load.running":2},"capacity_per_worker":10}"#,
            "the key `load.running` is written twice",
        ),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":true}"#,
            "a number, a declared signal written signal.<name>, or load.max_running under a load limit",
        ),
    ] {
        let error = serde_json::from_str::<PolicySpec>(&format!(
            r#"{{"apiVersion":"{API_VERSION}","profiles":{{"p":{{"filter":[{{"has-room":{rule}}}],"pick":"random"}}}}}}"#
        ))
        .expect_err("a refused rule")
        .to_string();
        assert!(error.contains(message), "{rule}: {error}");
    }
}

#[test]
fn a_rule_written_as_a_list_reads_as_its_map() {
    let listed = document(r#"{"has-room":[{"load.running":1},10,0.25]}"#);
    let mapped = document(
        r#"{"has-room":{"used":{"load.running":1},"capacity_per_worker":10,"headroom":0.25}}"#,
    );
    assert_eq!(listed, mapped);
    listed.validate().expect("the listed rule builds");
}

/// Even null counts as a fourth entry. JSON and YAML report it differently.
#[test]
fn a_rule_written_as_a_list_takes_no_fourth_entry() {
    for fourth in ["12", "null", r#""signal.slots""#] {
        let json = format!(
            r#"{{"apiVersion":"{API_VERSION}","profiles":{{"p":{{"filter":[{{"has-room":[{{"load.running":1}},10,0.25,{fourth}]}}],"pick":"random"}}}}}}"#
        );
        let refused = serde_json::from_str::<PolicySpec>(&json)
            .expect_err("a list of four entries")
            .to_string();
        assert!(
            refused.contains("trailing characters"),
            "{fourth}: {refused}"
        );
        let yaml = format!(
            "apiVersion: {API_VERSION}\nprofiles:\n  p:\n    filter:\n      - has-room: [{{ load.running: 1 }}, 10, 0.25, {fourth}]\n    pick: random\n"
        );
        let refused = serde_yaml::from_str::<PolicySpec>(&yaml)
            .expect_err("a list of four entries in a spec file")
            .to_string();
        assert!(
            refused.contains("invalid length 4, expected sequence of 3 elements"),
            "{fourth}: {refused}"
        );
    }
}

#[test]
fn a_document_with_the_rule_round_trips_and_its_digest_ignores_the_key_order() {
    let rule = r#"{"has-room":{"headroom":0.05,"capacity_per_worker":200000,"used":{"sent.tokens":1,"load.resident_tokens":1,"request.prompt_tokens":1}}}"#;
    let spec = document(&format!(r#""healthy",{rule}"#));
    // Outside the crate, `HasRoomParams` can be destructured but not built with a literal.
    let FilterSpec::Params(FilterStage::HasRoom(HasRoomParams {
        used,
        capacity_per_worker,
        headroom,
        ..
    })) = &spec.profiles["p"].filter[1]
    else {
        panic!("the rule reads as its typed form");
    };
    let coefficients = BTreeMap::from([
        ("load.resident_tokens".to_string(), 1.0),
        ("request.prompt_tokens".to_string(), 1.0),
        ("sent.tokens".to_string(), 1.0),
    ]);
    assert_eq!(
        (used, capacity_per_worker, headroom.to_bits()),
        (
            &coefficients,
            &Some(Capacity::Fixed(200_000.0)),
            0.05_f64.to_bits()
        )
    );
    let written = serde_json::to_string(&spec).expect("serializes");
    assert!(
        written.contains(
            r#""filter":["healthy",{"has-room":{"used":{"load.resident_tokens":1.0,"request.prompt_tokens":1.0,"sent.tokens":1.0},"capacity_per_worker":200000.0,"headroom":0.05}}]"#
        ),
        "{written}"
    );
    let read: PolicySpec = serde_json::from_str(&written).expect("reads its own form");
    assert_eq!(read, spec);
    let yaml = serde_yaml::to_string(&spec).expect("yaml");
    let from_yaml: PolicySpec = serde_yaml::from_str(&yaml).expect("yaml round trip");
    assert_eq!(from_yaml, spec);
    let reordered = document(
        r#""healthy",{"has-room":{"used":{"request.prompt_tokens":1,"load.resident_tokens":1,"sent.tokens":1},"capacity_per_worker":200000,"headroom":0.05}}"#,
    );
    assert_eq!(
        reordered.digest().expect("a digest"),
        spec.digest().expect("a digest")
    );
    let bare = document(r#""healthy","has-room""#);
    assert!(serde_json::to_string(&bare)
        .expect("serializes")
        .contains(r#""filter":["healthy","has-room"]"#));
    spec.validate().expect("the rule validates");
}

/// `has-room` uses `capacity_per_worker` where an admission's load limit uses `limit`.
#[test]
fn the_rule_states_what_a_worker_can_hold_as_capacity_per_worker() {
    let policy =
        policy(r#"{"has-room":{"used":{"load.resident_tokens":1},"capacity_per_worker":1000}}"#);
    let rows = [row(0, 999), row(1, 1_000), row(2, 1_001)];
    assert_eq!(kept(&policy, 0, &request(0), &rows), [0, 1]);
}

/// Parse `capacity` so validation can flag it first, even alongside `capacity_per_worker`
/// or an invalid sum. YAML and a JSON round trip must preserve the same diagnostic.
#[test]
fn the_rules_old_word_is_refused_at_its_old_path_in_words_that_name_the_new_one() {
    const LEFT: &str = "left out: the word is written `capacity_per_worker`";
    for (rule, written) in [
        (r#"{"used":{"load.running":1},"capacity":10}"#, "10"),
        (
            r#"{"used":{"load.running":1},"capacity":"signal.slots"}"#,
            "signal.slots",
        ),
        (
            r#"{"used":{"load.running":1},"capacity_per_worker":10,"capacity":12}"#,
            "12",
        ),
        (r#"{"used":{},"capacity":10}"#, "10"),
    ] {
        let error = document(&format!(r#""healthy",{{"has-room":{rule}}}"#))
            .validate()
            .expect_err("a rule that writes the old word");
        assert_eq!(
            error.field_path(),
            "profiles.p.filter[1].has-room.capacity",
            "{rule}"
        );
        assert!(
            matches!(&error, SpecError::BadField { value, reason, .. } if value == written && *reason == LEFT),
            "{rule}: {error}"
        );
        assert_eq!(
            error.to_string(),
            format!("profiles.p.filter[1].has-room.capacity = {written} is not {LEFT}"),
            "{rule}"
        );
    }
    let told = format!("profiles.p.filter[0].has-room.capacity = 10 is not {LEFT}");
    let kept = document(r#"{"has-room":{"used":{"load.running":1},"capacity":10}}"#);
    let printed = serde_json::to_string(&kept).expect("serializes");
    assert!(printed.contains(r#""capacity":"10""#), "{printed}");
    let read: PolicySpec = serde_json::from_str(&printed).expect("reads its own form");
    let again = read
        .validate()
        .expect_err("the printed form writes the old word");
    assert_eq!(again.field_path(), "profiles.p.filter[0].has-room.capacity");
    assert_eq!(again.to_string(), told, "{printed}");
    for written in ["10", "signal.slots"] {
        let yaml = format!(
            "apiVersion: {API_VERSION}\nprofiles:\n  p:\n    filter:\n      - has-room:\n          used: {{ load.running: 1 }}\n          capacity: {written}\n    pick: random\n"
        );
        let file: PolicySpec = serde_yaml::from_str(&yaml).expect("a well-formed spec file");
        let error = file
            .validate()
            .expect_err("a spec file that writes the old word");
        assert_eq!(
            error.to_string(),
            format!("profiles.p.filter[0].has-room.capacity = {written} is not {LEFT}"),
            "{yaml}"
        );
    }
}

/// Capacity has no default. Its omission passes parsing and fails validation.
#[test]
fn a_rule_that_leaves_its_capacity_out_is_refused_at_the_words_path() {
    let error = document(r#"{"has-room":{"used":{"load.running":1}}}"#)
        .validate()
        .expect_err("a rule with no capacity");
    assert_eq!(
        error.to_string(),
        "profiles.p.filter[0].has-room.capacity_per_worker = unset is not a finite number above zero, or a declared signal written signal.<name>"
    );
}
