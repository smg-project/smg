use std::time::Duration;

use smg_worker::worker::SchedulerLoadSnapshot;

use super::*;

fn rank(
    running: i32,
    waiting: i32,
    usage: f64,
    gen: f64,
    prefill: Option<f64>,
) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        token_usage: usage,
        gen_throughput: gen,
        prefill_throughput: prefill,
        max_running_requests: 256,
        num_resident_tokens: Some(1_000),
        ..Default::default()
    }
}

fn report(loads: Vec<SchedulerLoadSnapshot>) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
        loads,
        ..Default::default()
    }
}

pub(crate) fn ranked_load(at: Instant, ranks: &[(i32, Option<Instant>)]) -> WorkerLoadResponse {
    let row = |(dp_rank, &(num_waiting_reqs, sampled_at))| SchedulerLoadSnapshot {
        dp_rank,
        num_waiting_reqs,
        sampled_at,
        ..Default::default()
    };
    WorkerLoadResponse {
        sampled_at: Some(at),
        ..report((0..).zip(ranks).map(row).collect())
    }
}

type Publication = (Option<WorkerLoadResponse>, Option<(u32, Instant)>);

pub(crate) fn poll_steps(pushed: Instant) -> impl Iterator<Item = Publication> {
    let quiet = pushed - Duration::from_millis(20);
    let live = (2, Some(pushed));
    let both = |queued, at| ranked_load(pushed, &[live, (queued, at)]);
    let mut reversed = both(3, Some(quiet));
    reversed.loads.reverse();
    let mut partial = ranked_load(pushed, &[live]);
    partial.dp_rank_count = 2;
    let mut other = partial.clone();
    other.loads[0].dp_rank = 1;
    let later = pushed + Duration::from_nanos(1);
    let mut refreshed = both(7, Some(later));
    refreshed.loads.reverse();
    let earlier = ranked_load(quiet, &[live, (7, Some(later))]);
    let idle = ranked_load(pushed, &[(0, Some(pushed)), (0, Some(quiet))]);
    let busy = ranked_load(pushed, &[(0, Some(pushed)), (5, Some(pushed))]);
    [
        (Some(both(3, Some(quiet))), Some((5, quiet))),
        (Some(reversed), None),
        (Some(both(4, None)), Some((6, pushed))),
        (Some(both(4, None)), None),
        (Some(both(4, Some(pushed))), Some((6, pushed))),
        (Some(refreshed.clone()), Some((9, pushed))),
        (Some(refreshed), None),
        (Some(both(7, Some(later))), None),
        (Some(both(8, Some(later))), None),
        (Some(earlier), Some((9, pushed))),
        (Some(ranked_load(pushed, &[live])), Some((2, pushed))),
        (Some(partial), Some((2, pushed))),
        (Some(other), Some((2, pushed))),
        (Some(ranked_load(pushed, &[])), Some((0, pushed))),
        (Some(ranked_load(pushed, &[])), None),
        (Some(both(4, None)), Some((6, pushed))),
        (Some(idle.clone()), Some((0, quiet))),
        (None, None),
        (Some(idle), None),
        (None, None),
        (Some(busy.clone()), Some((5, pushed))),
        (Some(busy), None),
    ]
    .into_iter()
}

#[test]
fn a_repeat_can_compare_the_ranks_in_their_last_input_order() {
    let at = Instant::now();
    let mut report = ranked_load(at, &[(1, None); 3]);
    let mut samples = Vec::new();
    let orders = [[2, 1, 0], [1, 0, 2], [0, 1, 2]];
    for (step, order) in orders.into_iter().enumerate() {
        for (rank, id) in report.loads.iter_mut().zip(order) {
            rank.dp_rank = id;
        }
        assert_eq!(report_samples(&report, at, 0, &mut samples), step == 0);
        let expected = order.map(|id| ReportSample::Rank {
            id,
            at: None,
            excluded: false,
        });
        assert_eq!(samples[1..], expected);
        let storage = samples.as_ptr();
        assert!(!report_samples(&report, at, 0, &mut samples));
        assert_eq!(samples.as_ptr(), storage);
    }
}

#[test]
fn counts_add_over_the_ranks_and_ratios_average() {
    let now = Instant::now();
    let two = report(vec![
        rank(3, 1, 0.2, 100.0, None),
        rank(5, 2, 0.6, 50.0, None),
    ]);
    let row = load_row(&two, Role::Single, now, now, SignalSource::Poll);
    assert_eq!((row.running, row.queued), (8, 3));
    assert_eq!(row.kv_usage_permille, 400);
    assert_eq!(row.active_kv_permille, 400);
    assert_eq!(row.live_rate, 150);
    assert_eq!(row.resident_tokens, 2_000);
    assert!(row.resident_counted);
    assert_eq!(row.max_running, 512);
    assert_eq!(row.source, SignalSource::Poll);
    assert_eq!(row.report_age_ms, 0);
}

#[test]
fn resident_tokens_are_counted_only_when_every_rank_sends_them() {
    let now = Instant::now();
    let mut silent = rank(1, 0, 0.1, 40.0, None);
    silent.num_resident_tokens = None;
    let one_silent = report(vec![rank(1, 0, 0.1, 40.0, None), silent]);
    let row = load_row(&one_silent, Role::Single, now, now, SignalSource::Poll);
    assert_eq!((row.resident_tokens, row.resident_counted), (0, false));
    assert_eq!(one_silent.total_resident_tokens(), None);
    let mut one_missing = report(vec![rank(1, 0, 0.1, 40.0, None)]);
    one_missing.dp_rank_count = 2;
    let row = load_row(&one_missing, Role::Single, now, now, SignalSource::Poll);
    assert_eq!((row.resident_tokens, row.resident_counted), (0, false));
    assert_eq!(one_missing.total_resident_tokens(), None);
    let no_rank = load_row(&report(vec![]), Role::Single, now, now, SignalSource::Poll);
    assert_eq!(
        (no_rank.resident_tokens, no_rank.resident_counted),
        (0, false)
    );
}

#[test]
fn resident_tokens_past_what_one_sum_holds_saturate() {
    let now = Instant::now();
    let stating = |count: i64| {
        let mut stated = rank(1, 0, 0.1, 40.0, None);
        stated.num_resident_tokens = Some(count);
        stated
    };
    let row_of = |counts: &[i64]| {
        let stated = report(counts.iter().copied().map(stating).collect());
        let row = load_row(&stated, Role::Single, now, now, SignalSource::Poll);
        (row.resident_tokens, row.resident_counted)
    };
    let total_of = |counts: &[i64]| {
        report(counts.iter().copied().map(stating).collect()).total_resident_tokens()
    };
    assert_eq!(row_of(&[i64::MAX, i64::MAX]), (u32::MAX, true));
    assert_eq!(total_of(&[i64::MAX, i64::MAX]), Some(i64::MAX));
    assert_eq!(row_of(&[i64::MIN, i64::MIN]), (0, true));
    assert_eq!(total_of(&[i64::MIN, i64::MIN]), Some(i64::MIN));
    for counts in [
        [i64::MAX, i64::MAX, i64::MIN],
        [i64::MAX, i64::MIN, i64::MAX],
        [i64::MIN, i64::MAX, i64::MAX],
    ] {
        assert_eq!(row_of(&counts), (u32::MAX, true), "{counts:?}");
        assert_eq!(total_of(&counts), Some(i64::MAX - 1), "{counts:?}");
    }
    assert_eq!(
        row_of(&[i64::MIN, i64::MIN, i64::MAX, i64::MAX, 7]),
        (5, true)
    );
    let mut silent = stating(0);
    silent.num_resident_tokens = None;
    let silent_last = report(vec![stating(i64::MAX), stating(i64::MAX), silent]);
    assert_eq!(silent_last.total_resident_tokens(), None);
}

#[test]
fn an_idle_rank_adds_no_generation_rate() {
    let now = Instant::now();
    let one_idle = report(vec![
        rank(0, 0, 0.0, 999.0, None),
        rank(1, 0, 0.1, 40.0, None),
    ]);
    let row = load_row(&one_idle, Role::Decode, now, now, SignalSource::Events);
    assert_eq!(row.live_rate, 40);
}

/// Zero is the row's word for no rate, and a scorer drains such a row at its peers' mean rate.
#[test]
fn a_rate_under_one_token_a_second_is_a_rate_of_one() {
    let now = Instant::now();
    let rate = |gen, prefill, role| {
        let busy = report(vec![rank(1, 0, 0.1, gen, Some(prefill))]);
        load_row(&busy, role, now, now, SignalSource::Poll).live_rate
    };
    assert_eq!(rate(0.5, 0.0, Role::Decode), 1);
    assert_eq!(rate(0.0, 0.5, Role::Prefill), 1);
    assert_eq!(rate(0.0, 0.5, Role::Decode), 0, "a stated zero");
}

#[test]
fn a_prefill_drain_needs_every_rank_rate_of_a_complete_report() {
    let now = Instant::now();
    let complete = report(vec![
        rank(1, 0, 0.1, 0.0, Some(2_000.0)),
        rank(1, 0, 0.1, 0.0, Some(3_000.0)),
    ]);
    assert_eq!(
        load_row(&complete, Role::Prefill, now, now, SignalSource::Poll).live_rate,
        5_000
    );
    let one_rate_missing = report(vec![
        rank(1, 0, 0.1, 0.0, Some(2_000.0)),
        rank(1, 0, 0.1, 0.0, None),
    ]);
    assert_eq!(
        load_row(
            &one_rate_missing,
            Role::Prefill,
            now,
            now,
            SignalSource::Poll
        )
        .live_rate,
        0
    );
    let mut partial = report(vec![rank(1, 0, 0.1, 0.0, Some(2_000.0))]);
    partial.dp_rank_count = 2;
    assert_eq!(
        load_row(&partial, Role::Prefill, now, now, SignalSource::Poll).live_rate,
        0
    );
}

#[test]
fn the_age_is_the_decision_instant_less_the_sample_instant() {
    let sampled = Instant::now();
    let now = sampled + Duration::from_millis(1_500);
    let row = load_row(
        &report(vec![rank(0, 0, 0.0, 0.0, None)]),
        Role::Single,
        now,
        sampled,
        SignalSource::Scrape,
    );
    assert_eq!(row.report_age_ms, 1_500);
    assert_eq!(row.source, SignalSource::Scrape);
}

#[test]
fn a_summed_row_ages_from_the_oldest_rank_in_any_position() {
    let now = Instant::now() + Duration::from_secs(1);
    let ago = |ms| now - Duration::from_millis(ms);
    let sampled_at = ago(50);
    for (ages, expected) in [
        (vec![Some(400), Some(50)], 400),
        (vec![Some(50), Some(400)], 400),
        (vec![None, Some(400), Some(10)], 400),
        (vec![Some(10), None], 50),
        (vec![Some(10), Some(20)], 20),
        (vec![Some(400)], 400),
        (vec![None], 50),
        (vec![], 50),
    ] {
        let ranks: Vec<_> = ages.iter().map(|age| (1, age.map(ago))).collect();
        let stated = ranked_load(sampled_at, &ranks);
        let row = load_row(&stated, Role::Single, now, sampled_at, SignalSource::Poll);
        assert_eq!(row.report_age_ms, expected, "rank ages {ages:?}");
    }
}

#[test]
fn negative_counts_and_ratios_over_one_are_clamped() {
    let now = Instant::now();
    let odd = report(vec![rank(-4, -1, 1.7, -5.0, None)]);
    let row = load_row(&odd, Role::Single, now, now, SignalSource::Poll);
    assert_eq!((row.running, row.queued), (0, 0));
    assert_eq!(row.kv_usage_permille, 1_000);
    assert_eq!(row.live_rate, 0);
}

fn columns(names: &[(&str, &str, AcrossRanks)]) -> Vec<SignalColumn> {
    let mut names = names.to_vec();
    names.sort_by_key(|&(name, ..)| name);
    let column = |((name, unit, across), at): ((&str, &str, AcrossRanks), u16)| {
        SignalColumn::new(name, unit, at, None).across(across)
    };
    names.into_iter().zip(0..).map(column).collect()
}

fn stated(name: &str, unit: &str, value: f64, age_ms: Option<u32>) -> NamedValue {
    NamedValue {
        name: name.into(),
        unit: unit.into(),
        value,
        age_ms,
    }
}

fn stating(values: Vec<NamedValue>) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        values,
        ..Default::default()
    }
}

fn made(
    report: &WorkerLoadResponse,
    columns: &[SignalColumn],
    received: Instant,
) -> Vec<(String, String, f64, u128)> {
    let sampled_at = received - Duration::from_millis(50);
    let mut made = Vec::new();
    signal_values(report, columns, sampled_at, |column, unit, value, at| {
        let age = received.duration_since(at).as_millis();
        made.push((column.name().to_owned(), unit.to_owned(), value, age));
    });
    made
}

fn value(name: &str, unit: &str, value: f64, age: u128) -> (String, String, f64, u128) {
    (name.to_owned(), unit.to_owned(), value, age)
}

#[test]
fn several_ranks_make_one_rows_value_as_the_signal_declares_under_the_oldest_sample() {
    let received = Instant::now() + Duration::from_secs(5);
    let columns = columns(&[
        ("largest", "ms", AcrossRanks::Max),
        ("middle", "ms", AcrossRanks::Mean),
        ("smallest", "ms", AcrossRanks::Min),
        ("total", "ms", AcrossRanks::Sum),
    ]);
    let names = ["largest", "middle", "smallest", "total"];
    let rank = |value, age| stating(names.map(|name| stated(name, "ms", value, age)).into());
    let whole = report(vec![
        rank(2.0, None),
        rank(5.0, Some(300)),
        rank(11.0, Some(120)),
    ]);
    assert_eq!(
        made(&whole, &columns, received),
        [
            value("largest", "ms", 11.0, 350),
            value("middle", "ms", 6.0, 350),
            value("smallest", "ms", 2.0, 350),
            value("total", "ms", 18.0, 350),
        ]
    );
    let scoped = whole.for_dp_rank(None).map(|mut all| {
        all.loads.truncate(1);
        all
    });
    let scoped = scoped.expect("a report with ranks");
    let alone = made(&scoped, &columns, received);
    assert_eq!(alone, names.map(|name| value(name, "ms", 2.0, 50)));
}

#[test]
fn a_ranks_values_are_dated_by_its_own_sample_where_its_entry_states_one() {
    let received = Instant::now() + Duration::from_secs(5);
    let columns = columns(&[("total", "ms", AcrossRanks::Sum)]);
    let own = |value, sampled_ago: Option<u64>, age| {
        let mut rank = stating(vec![stated("total", "ms", value, age)]);
        rank.sampled_at = sampled_ago.map(|ms| received - Duration::from_millis(ms));
        rank
    };
    let total = |sum, age| [value("total", "ms", sum, age)];
    let alone = report(vec![own(2.0, Some(400), Some(30))]);
    assert_eq!(made(&alone, &columns, received), total(2.0, 430));
    let newer = report(vec![own(2.0, Some(10), None)]);
    assert_eq!(made(&newer, &columns, received), total(2.0, 10));
    let both = report(vec![own(2.0, Some(400), None), own(5.0, None, None)]);
    assert_eq!(made(&both, &columns, received), total(7.0, 400));
    let turned = report(vec![own(2.0, Some(10), None), own(5.0, Some(900), None)]);
    assert_eq!(made(&turned, &columns, received), total(7.0, 900));
}

#[test]
fn a_row_has_a_value_only_where_every_rank_states_the_name_under_one_unit() {
    let received = Instant::now() + Duration::from_secs(5);
    let columns = columns(&[
        ("mixed", "ms", AcrossRanks::Sum),
        ("partial", "ms", AcrossRanks::Sum),
        ("turned", "ms", AcrossRanks::Sum),
        ("twice", "ms", AcrossRanks::Sum),
        ("whole", "ms", AcrossRanks::Sum),
    ]);
    let first = stating(vec![
        stated("mixed", "ms", 1.0, None),
        stated("partial", "ms", 1.0, None),
        stated("turned", "ms", 1.0, None),
        stated("twice", "ms", 1.0, None),
        stated("twice", "ms", 64.0, None),
        stated("whole", "ms", 1.0, None),
        stated("other", "ms", 1.0, None),
    ]);
    let second = stating(vec![
        stated("mixed", "seconds", 2.0, None),
        stated("turned", "seconds", 9.0, None),
        stated("turned", "ms", 2.0, None),
        stated("twice", "ms", 2.0, None),
        stated("whole", "ms", 2.0, None),
    ]);
    assert_eq!(
        made(&report(vec![first.clone(), second]), &columns, received),
        [value("twice", "ms", 3.0, 50), value("whole", "ms", 3.0, 50)]
    );
    let late = stating(vec![stated("partial", "ms", 2.0, None)]);
    assert_eq!(
        made(&report(vec![late, first]), &columns, received),
        [value("partial", "ms", 3.0, 50)]
    );
    let one = report(vec![stating(vec![stated("whole", "ms", 1.0, None)])]);
    assert_eq!(made(&one, &[], received), []);
    assert_eq!(made(&report(vec![]), &columns, received), []);
}

#[test]
fn a_report_of_one_rank_hands_each_declared_name_at_its_first_statement() {
    let received = Instant::now() + Duration::from_secs(5);
    let columns = columns(&[
        ("depth", "items", AcrossRanks::Mean),
        ("wait", "ms", AcrossRanks::Max),
    ]);
    let alone = report(vec![stating(vec![
        stated("wait", "ms", 7.0, Some(20)),
        stated("other", "ms", 1.0, None),
        stated("depth", "items", 3.0, None),
        stated("wait", "ms", 64.0, None),
    ])]);
    assert_eq!(
        made(&alone, &columns, received),
        [
            value("wait", "ms", 7.0, 70),
            value("depth", "items", 3.0, 50)
        ]
    );
    let odd = report(vec![stating(vec![stated("wait", "ms", f64::NAN, None)])]);
    let made = made(&odd, &columns, received);
    assert!(matches!(made.as_slice(), [(_, _, value, _)] if value.is_nan()));
}

#[test]
fn a_ranks_value_that_is_no_number_makes_the_rows_none_under_every_reduction() {
    let received = Instant::now() + Duration::from_secs(5);
    for across in [
        AcrossRanks::Sum,
        AcrossRanks::Max,
        AcrossRanks::Min,
        AcrossRanks::Mean,
    ] {
        let columns = columns(&[("depth", "items", across)]);
        for odd in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let rank = |value| stating(vec![stated("depth", "items", value, None)]);
            let made = made(
                &report(vec![rank(4.0), rank(odd), rank(9.0)]),
                &columns,
                received,
            );
            let [(_, _, value, _)] = made.as_slice() else {
                panic!("one value, {made:?}");
            };
            assert!(!value.is_finite(), "{across:?} of {odd}: {value}");
        }
    }
}

#[test]
fn the_fixed_token_counts_are_offered_under_their_names() {
    let received = Instant::now() + Duration::from_secs(5);
    let columns = columns(&[("kv_tokens_used", "tokens", AcrossRanks::Sum)]);
    let rank = |used| SchedulerLoadSnapshot {
        num_used_tokens: used,
        max_total_num_tokens: 8_192,
        ..Default::default()
    };
    assert_eq!(
        made(&report(vec![rank(1_000), rank(24)]), &columns, received),
        [value("kv_tokens_used", "tokens", 1_024.0, 50)]
    );
    assert_eq!(
        made(&report(vec![rank(1_000), rank(0)]), &columns, received),
        [value("kv_tokens_used", "tokens", 1_000.0, 50)]
    );
    assert_eq!(
        made(&report(vec![rank(0)]), &columns, received),
        [value("kv_tokens_used", "tokens", 0.0, 50)]
    );
}

#[test]
fn a_rank_a_newer_poll_left_out_adds_nothing_to_the_row() {
    let now = Instant::now();
    let mut withdrawn = rank(2, 8, 0.9, 50.0, Some(500.0));
    withdrawn.verdict_excluded = true;
    let mut idle = rank(0, 0, 0.1, 0.0, Some(400.0));
    idle.dp_rank = 1;
    let row = load_row(
        &report(vec![withdrawn, idle]),
        Role::Prefill,
        now,
        now,
        SignalSource::Events,
    );
    assert_eq!((row.running, row.queued), (0, 0));
    assert_eq!(row.kv_usage_permille, 100);
    assert!(!row.resident_counted, "the row lacks the rank's tokens");
    assert_eq!(row.live_rate, 0, "the row lacks the rank's rate");
}

#[test]
fn a_rank_a_newer_poll_left_out_states_no_signal_value() {
    let received = Instant::now() + Duration::from_secs(5);
    let columns = columns(&[("depth", "items", AcrossRanks::Max)]);
    let cases: [(&[bool], bool); 5] = [
        (&[false], true),
        (&[true], false),
        (&[false, false], true),
        (&[true, false], false),
        (&[false, true], false),
    ];
    for (left_out, valued) in cases {
        let ranks = left_out.iter().map(|&out| {
            let mut rank = stating(vec![stated("depth", "items", 3.0, None)]);
            rank.verdict_excluded = out;
            rank
        });
        let made = made(&report(ranks.collect()), &columns, received);
        assert_eq!(!made.is_empty(), valued, "{left_out:?}");
    }
}

#[test]
fn report_samples_notices_a_verdict_exclusion_change() {
    let at = Instant::now();
    let mut live = rank(0, 8, 0.5, 0.0, None);
    live.sampled_at = Some(at);
    let mut excluded = live.clone();
    excluded.verdict_excluded = true;
    let mut previous = Vec::new();
    assert!(report_samples(&report(vec![live]), at, 0, &mut previous));
    assert!(
        report_samples(&report(vec![excluded.clone()]), at, 0, &mut previous),
        "flipping verdict_excluded changes the sample"
    );
    assert!(!report_samples(
        &report(vec![excluded]),
        at,
        0,
        &mut previous
    ));
}

#[test]
fn max_running_requires_a_complete_report() {
    let now = Instant::now();
    let of = |dp_rank, window| SchedulerLoadSnapshot {
        dp_rank,
        max_running_requests: window,
        ..Default::default()
    };

    let four = report((0..4).map(|r| of(r, 64)).collect());
    let row = load_row(&four, Role::Single, now, now, SignalSource::Events);
    assert_eq!(row.max_running, 256);

    let mut partial = report(vec![of(0, 64)]);
    partial.dp_rank_count = 4;
    let row = load_row(&partial, Role::Single, now, now, SignalSource::Events);
    assert_eq!(
        row.max_running, 0,
        "one rank of four must not state a worker window"
    );

    let mut excluded = of(0, 64);
    excluded.verdict_excluded = true;
    let with_excluded = report(vec![excluded, of(1, 64)]);
    let row = load_row(&with_excluded, Role::Single, now, now, SignalSource::Events);
    assert_eq!(
        row.max_running, 0,
        "an excluded rank makes the report incomplete"
    );

    let narrowed = report((0..2).map(|r| of(r, 64)).collect());
    let row = load_row(&narrowed, Role::Single, now, now, SignalSource::Events);
    assert_eq!(row.max_running, 128);
}

#[test]
fn mixed_and_negative_rank_windows_state_no_window() {
    let now = Instant::now();
    let of = |dp_rank, window| SchedulerLoadSnapshot {
        dp_rank,
        max_running_requests: window,
        ..Default::default()
    };

    let mixed = report(vec![of(0, 64), of(1, 0)]);
    let row = load_row(&mixed, Role::Single, now, now, SignalSource::Events);
    assert_eq!(
        row.max_running, 0,
        "a zero-window rank leaves the worker window unknown"
    );

    let negative = report(vec![of(0, 64), of(1, -1)]);
    let row = load_row(&negative, Role::Single, now, now, SignalSource::Events);
    assert_eq!(
        row.max_running, 0,
        "a negative rank window must not subtract from the sum"
    );

    let all_zero = report(vec![of(0, 0), of(1, 0)]);
    let row = load_row(&all_zero, Role::Single, now, now, SignalSource::Events);
    assert_eq!(row.max_running, 0);
}

#[test]
fn a_queue_baseline_requires_a_complete_rank_listing() {
    let now = Instant::now();
    for (ids, accepted) in [
        ([3, 1], true),
        ([1, 1], false),
        ([65, 66], true),
        ([66, 65], false),
        ([-1, 1], false),
    ] {
        let report = report(
            ids.into_iter()
                .map(|dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    ..Default::default()
                })
                .collect(),
        );
        let row = load_row(&report, Role::Single, now, now, SignalSource::Poll);
        assert_eq!(
            row.complete_queue_tokens(),
            accepted.then_some(0),
            "{ids:?}"
        );
    }
}

#[test]
fn a_partially_measured_queue_is_not_a_baseline() {
    let now = Instant::now();
    let mut report = report(vec![
        SchedulerLoadSnapshot {
            num_waiting_reqs: 1,
            num_waiting_uncached_tokens: 16,
            ..Default::default()
        },
        SchedulerLoadSnapshot {
            dp_rank: 1,
            num_waiting_reqs: 1,
            ..Default::default()
        },
    ]);
    let queue = |report: &WorkerLoadResponse| {
        load_row(report, Role::Single, now, now, SignalSource::Poll).complete_queue_tokens()
    };
    assert_eq!(queue(&report), None);
    report.loads[1].num_waiting_reqs = 0;
    assert_eq!(queue(&report), Some(16));
    report.dp_rank_count_unverified = true;
    assert_eq!(queue(&report), None);
    report.dp_rank_count_unverified = false;
    report.loads[1].worker = Some("another-upstream-worker".to_owned());
    assert_eq!(queue(&report), None);
    report.loads[1].worker = None;
    report.loads[1].num_waiting_uncached_tokens = 4096;
    assert_eq!(queue(&report), None, "tokens without a queued request");
    report.loads[1].num_waiting_uncached_tokens = -1;
    assert_eq!(queue(&report), None);
}

#[test]
fn placeholder_kv_rank_is_excluded_from_spread_while_measured_zero_applies() {
    use crate::{
        document::spec::{KvPressureParams, PrefixAffinityParams},
        engine::{
            view::{AffinityFacts, Candidate, RequestFacts, WorkerId},
            Scorer,
        },
        policies::cache_aware::{Gates, PrefixAffinity},
    };

    let now = Instant::now();
    let measured_040 = load_row(
        &report(vec![rank(1, 0, 0.40, 100.0, None)]),
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );
    let mut placeholder_rank = rank(0, 0, 0.0, 0.0, None);
    placeholder_rank.is_placeholder = true;
    let placeholder = load_row(
        &report(vec![placeholder_rank.clone()]),
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );
    let measured_zero = load_row(
        &report(vec![rank(0, 0, 0.0, 0.0, None)]),
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );
    let mixed = load_row(
        &report(vec![
            rank(1, 0, 0.40, 100.0, None),
            SchedulerLoadSnapshot {
                dp_rank: 1,
                ..placeholder_rank
            },
        ]),
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );

    let kv = KvPressureParams {
        spread: Some(0.25),
        ..KvPressureParams::default()
    };
    let params = PrefixAffinityParams::default();
    let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), Some(&kv), Some(16)));
    let hashes = [0u64; 16];
    let column = [
        AffinityFacts {
            overlap_blocks: 8,
            ..AffinityFacts::default()
        },
        AffinityFacts::default(),
    ];
    let facts = RequestFacts {
        block_hashes: &hashes,
        prompt_tokens: 256,
        affinity: &column,
        ..RequestFacts::default()
    };
    let score_pair = |peer: LoadRow| {
        let rows = [
            Candidate {
                id: WorkerId(0),
                load: Some(measured_040),
                ..Candidate::default()
            },
            Candidate {
                id: WorkerId(1),
                load: Some(peer),
                ..Candidate::default()
            },
        ];
        let mut out = [0.0; 2];
        stage.score(&facts, &rows, &[0, 1], &mut out);
        out
    };
    assert_eq!(score_pair(placeholder), [1.0, 0.5]);
    assert_eq!(score_pair(measured_zero), [0.0, 0.5]);
    assert_eq!(mixed.active_kv_permille, 400);
}

#[tokio::test]
async fn pushed_grpc_complete_rank_set_satisfies_queue_complete_and_backlog_spill() {
    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        load::monitor::WorkerMonitor,
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
        worker::{ConnectionMode, RuntimeType, WorkerStatus},
    };

    use crate::{
        document::spec::PrefixAffinityParams,
        engine::{
            view::{AffinityFacts, Candidate, RequestFacts, WorkerId},
            Scorer,
        },
        policies::cache_aware::{Gates, PrefixAffinity},
        stages::scorers::DEFAULT_MEAN_PREFILL_TOKENS,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let make_worker = |url: &str| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        worker
    };
    let holder = make_worker("grpc://pushed-holder.invalid:50051");
    let peer = make_worker("grpc://pushed-peer.invalid:50051");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let now = Instant::now();
    let backlogged_rank = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(DEFAULT_MEAN_PREFILL_TOKENS + 1),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let idle_rank = EngineLoad {
        dp_rank_count: Some(2),
        ..Default::default()
    };

    let stage = {
        let params = PrefixAffinityParams::default();
        PrefixAffinity::new(&params, Gates::of(Some(&params), None, Some(16)))
            .with_backend_queue(true)
    };
    let hashes = [0u64; 16];
    let column = [
        AffinityFacts {
            overlap_blocks: 8,
            ..AffinityFacts::default()
        },
        AffinityFacts::default(),
    ];
    let facts = RequestFacts {
        block_hashes: &hashes,
        prompt_tokens: 256,
        affinity: &column,
        ..RequestFacts::default()
    };
    let score_pushed = || {
        let snap = monitor.subscribe().borrow().clone();
        let row_for = |w: &Arc<dyn Worker>| {
            let (report, at) = snap.report(w.url()).expect("pushed report published");
            load_row(report, Role::Single, now, at, report.source.into())
        };
        let holder_row = row_for(&holder);
        let peer_row = row_for(&peer);
        let rows = [
            Candidate {
                id: WorkerId(0),
                load: Some(holder_row),
                ..Candidate::default()
            },
            Candidate {
                id: WorkerId(1),
                load: Some(peer_row),
                ..Candidate::default()
            },
        ];
        let mut out = [0.0; 2];
        stage.score(&facts, &rows, &[0, 1], &mut out);
        (holder_row, peer_row, out)
    };

    monitor.apply_pushed_load(&holder, 0, &backlogged_rank, now);
    monitor.apply_pushed_load(&peer, 0, &idle_rank, now);
    monitor.flush_pushed_for_test();
    let (partial_holder, partial_peer, partial_scores) = score_pushed();
    assert_eq!(partial_holder.complete_queue_tokens(), None);
    assert_eq!(partial_peer.complete_queue_tokens(), None);
    assert_eq!(partial_scores, [1.0, 0.5]);

    // Complete 2-of-2 legacy pushes (dp_rank_count: None) satisfy lists_every_rank(),
    // so only dp_rank_count_unverified keeps complete_queue_tokens() at None and blocks spill.
    let legacy_backlogged = EngineLoad {
        dp_rank_count: None,
        ..backlogged_rank.clone()
    };
    let legacy_idle = EngineLoad {
        dp_rank_count: None,
        ..idle_rank.clone()
    };
    for (w, r0, r1) in [
        (&holder, &legacy_backlogged, &legacy_idle),
        (&peer, &legacy_idle, &legacy_idle),
    ] {
        monitor.apply_pushed_load(w, 0, r0, now);
        monitor.apply_pushed_load(w, 1, r1, now);
    }
    monitor.flush_pushed_for_test();
    let snap = monitor.subscribe().borrow().clone();
    assert!(snap.report(holder.url()).unwrap().0.lists_every_rank());
    assert!(snap.report(peer.url()).unwrap().0.lists_every_rank());
    let (legacy_holder, legacy_peer, legacy_scores) = score_pushed();
    assert_eq!(legacy_holder.complete_queue_tokens(), None);
    assert_eq!(legacy_peer.complete_queue_tokens(), None);
    assert_eq!(legacy_scores, [1.0, 0.5]);

    for (w, r0, r1) in [
        (&holder, &backlogged_rank, &idle_rank),
        (&peer, &idle_rank, &idle_rank),
    ] {
        monitor.apply_pushed_load(w, 0, r0, now);
        monitor.apply_pushed_load(w, 1, r1, now);
    }
    monitor.flush_pushed_for_test();
    let (full_holder, full_peer, full_scores) = score_pushed();
    assert_eq!(
        full_holder.complete_queue_tokens(),
        Some(DEFAULT_MEAN_PREFILL_TOKENS + 1)
    );
    assert_eq!(full_peer.complete_queue_tokens(), Some(0));
    assert_eq!(full_scores, [0.0, 0.5]);
}

#[test]
fn mixed_rank_placeholder_matches_controller_overload_threshold() {
    use smg_worker::health::overload::OverloadThresholds;

    let now = Instant::now();
    let mut placeholder_rank = rank(0, 0, 0.0, 0.0, None);
    placeholder_rank.dp_rank = 1;
    placeholder_rank.is_placeholder = true;
    let mixed = report(vec![
        SchedulerLoadSnapshot {
            dp_rank: 0,
            active_token_usage: Some(0.90),
            ..rank(1, 0, 0.90, 100.0, None)
        },
        placeholder_rank.clone(),
    ]);
    let row = load_row(&mixed, Role::Single, now, now, SignalSource::Events);
    assert_eq!(row.kv_usage_permille, 900);
    assert_eq!(row.active_kv_permille, 900);
    assert!(!row.kv_unmeasured);

    let limit_80 = OverloadThresholds {
        waiting_requests: None,
        token_usage: Some(0.80),
    };
    let limit_95 = OverloadThresholds {
        waiting_requests: None,
        token_usage: Some(0.95),
    };
    assert!(
        limit_80.is_overloaded(&mixed),
        "controller overload threshold must agree with 900 permille load_row"
    );
    assert!(!limit_95.is_overloaded(&mixed));
    assert!((mixed.effective_token_usage() - 0.90).abs() < 1e-9);
    assert!((mixed.effective_kv_pressure() - 0.90).abs() < 1e-9);

    let all_placeholder = report(vec![placeholder_rank]);
    let empty_row = load_row(
        &all_placeholder,
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );
    assert_eq!(empty_row.active_kv_permille, 0);
    assert!(empty_row.kv_unmeasured);
    assert!(!limit_80.is_overloaded(&all_placeholder));
    assert_eq!(all_placeholder.effective_kv_pressure(), 0.0);
}

#[test]
fn fleet_loads_hop_preserves_kv_pressure_scores_for_placeholder_reports() {
    use smg_worker::{
        health::manager::WorkerManager,
        identity::basic::Worker,
        load::state::LoadSnapshot,
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::{ConnectionMode, RuntimeType, WorkerStatus},
    };

    use crate::{
        document::spec::{KvPressureParams, PrefixAffinityParams},
        engine::{
            view::{AffinityFacts, Candidate, RequestFacts, WorkerId},
            Scorer,
        },
        policies::cache_aware::{Gates, PrefixAffinity},
    };

    let now = Instant::now();
    let hop = |src: &WorkerLoadResponse| -> WorkerLoadResponse {
        let registry = WorkerRegistry::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://inner-worker.invalid:50051")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        let snapshot = LoadSnapshot::from_loads_for_test(vec![(
            "grpc://inner-worker.invalid:50051".to_string(),
            src.clone(),
        )]);
        let body = WorkerManager::fleet_loads(&registry, &snapshot, None, "test");
        let json = serde_json::to_string(&body).expect("serialize fleet loads");
        serde_json::from_str(&json).expect("deserialize fleet loads")
    };

    let mut placeholder_rank = rank(0, 0, 0.0, 0.0, None);
    placeholder_rank.dp_rank = 1;
    placeholder_rank.is_placeholder = true;
    let mixed = report(vec![
        SchedulerLoadSnapshot {
            dp_rank: 0,
            active_token_usage: Some(0.60),
            ..rank(1, 0, 0.60, 100.0, None)
        },
        placeholder_rank.clone(),
    ]);
    let mixed_direct = load_row(&mixed, Role::Single, now, now, SignalSource::Events);
    let mixed_hopped = load_row(&hop(&mixed), Role::Single, now, now, SignalSource::Poll);
    assert_eq!(mixed_direct.active_kv_permille, 600);
    assert_eq!(mixed_hopped.active_kv_permille, 600);

    let hashes = [0u64; 16];
    let column = [
        AffinityFacts {
            overlap_blocks: 8,
            ..AffinityFacts::default()
        },
        AffinityFacts::default(),
    ];
    let facts = RequestFacts {
        block_hashes: &hashes,
        prompt_tokens: 256,
        affinity: &column,
        ..RequestFacts::default()
    };
    let score_two = |kv: &KvPressureParams, a: LoadRow, b: LoadRow| {
        let params = PrefixAffinityParams::default();
        let stage = PrefixAffinity::new(&params, Gates::of(Some(&params), Some(kv), Some(16)));
        let rows = [
            Candidate {
                id: WorkerId(0),
                load: Some(a),
                ..Candidate::default()
            },
            Candidate {
                id: WorkerId(1),
                load: Some(b),
                ..Candidate::default()
            },
        ];
        let mut out = [0.0; 2];
        stage.score(&facts, &rows, &[0, 1], &mut out);
        out
    };

    let cool = load_row(
        &report(vec![rank(1, 0, 0.20, 100.0, None)]),
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );
    let ceiling = KvPressureParams {
        ceiling: Some(0.50),
        ..KvPressureParams::default()
    };
    assert_eq!(score_two(&ceiling, mixed_direct, cool), [0.0, 0.5]);
    assert_eq!(score_two(&ceiling, mixed_hopped, cool), [0.0, 0.5]);

    // All-placeholder vs measured 0.0 must also stay consistent across a /loads hop.
    let holder_040 = load_row(
        &report(vec![rank(1, 0, 0.40, 100.0, None)]),
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );
    let only_placeholder = report(vec![SchedulerLoadSnapshot {
        dp_rank: 0,
        ..placeholder_rank
    }]);
    let measured_zero = report(vec![rank(0, 0, 0.0, 0.0, None)]);
    let spread = KvPressureParams {
        spread: Some(0.25),
        ..KvPressureParams::default()
    };
    let ph_direct = load_row(
        &only_placeholder,
        Role::Single,
        now,
        now,
        SignalSource::Events,
    );
    let ph_hopped = load_row(
        &hop(&only_placeholder),
        Role::Single,
        now,
        now,
        SignalSource::Poll,
    );
    assert!(ph_direct.kv_unmeasured);
    assert!(ph_hopped.kv_unmeasured);
    assert_eq!(score_two(&spread, holder_040, ph_direct), [1.0, 0.5]);
    assert_eq!(score_two(&spread, holder_040, ph_hopped), [1.0, 0.5]);

    let zero_hopped = load_row(
        &hop(&measured_zero),
        Role::Single,
        now,
        now,
        SignalSource::Poll,
    );
    assert!(!zero_hopped.kv_unmeasured);
    assert_eq!(score_two(&spread, holder_040, zero_hopped), [0.0, 0.5]);
}

#[tokio::test]
async fn equal_age_buffered_burst_reports_carry_distinct_revisions() {
    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        load::monitor::WorkerMonitor,
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
        worker::{ConnectionMode, RuntimeType, WorkerStatus},
    };

    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://burst-revision.invalid:50051")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).expect("register");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let burst_start = Instant::now();
    let rec1 = EngineLoad {
        running_requests: 1,
        age_ms: 0,
        load_only: true,
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(
        &worker,
        0,
        &rec1,
        burst_start + Duration::from_millis(20),
        burst_start,
    );
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    let (r1, at1, rev1, _) = snap1
        .report_with_revision(worker.url())
        .expect("first report");

    let mut previous = Vec::new();
    assert!(report_samples(r1, at1, rev1, &mut previous));
    assert!(!report_samples(r1, at1, rev1, &mut previous));

    let rec2 = EngineLoad {
        running_requests: 5,
        age_ms: 0,
        load_only: true,
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(
        &worker,
        0,
        &rec2,
        burst_start + Duration::from_millis(80),
        burst_start,
    );
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    let (r2, at2, rev2, _) = snap2
        .report_with_revision(worker.url())
        .expect("second report");

    assert_eq!(at1, at2, "conservative sampled_at stays anchored");
    assert_ne!(rev1, rev2, "distinct burst push carries a new revision");
    assert!(
        report_samples(r2, at2, rev2, &mut previous),
        "equal-age report with new running count must not be deduplicated"
    );
    assert_eq!(r2.loads[0].num_running_reqs, 5);
}
