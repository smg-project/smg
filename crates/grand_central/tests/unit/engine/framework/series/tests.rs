use super::*;

mod limits;
mod put_out;

fn count(
    admission: &str,
    band: Option<i32>,
    result: AdmissionResult,
    count: u64,
) -> AdmissionCount<'_> {
    AdmissionCount {
        admission,
        band,
        result,
        count,
    }
}

type LoadLimit<'a> = ((&'a str, &'a str, &'a str, usize), (f64, f64), u32);

/// `None` groups bands outside the four named by the contract.
fn no_ticket<'a>(admission: &'a str, bands: &[Option<i32>]) -> TicketCounts<'a> {
    let places = [Some(200), Some(100), Some(0), Some(-100), None];
    TicketCounts {
        admission,
        ages: false,
        ended: places.map(|band| bands.contains(&band).then_some((band, [0; 6]))),
        waits: [0; 13],
        waited_micros: 0,
    }
}

fn page(
    counts: &[AdmissionCount<'_>],
    tickets: &[(TicketCounts<'_>, u32)],
    load_limits: &[LoadLimit<'_>],
) -> String {
    let earlier = "# an earlier family's last line\n";
    let mut text = Text::default();
    counts.iter().for_each(|told| text.count(told));
    for (told, waiting) in tickets {
        text.tickets(told, *waiting);
    }
    for (names, (used, limit), workers) in load_limits {
        text.load_limit(*names, ratio(*used, *limit), (*workers, 0));
    }
    let mut out = String::from(earlier);
    text.write(&mut out);
    assert!(out.starts_with(earlier), "{out}");
    out.split_off(earlier.len())
}

fn rows(page: &str) -> Vec<&str> {
    page.lines().filter(|row| !row.starts_with('#')).collect()
}

#[test]
fn nothing_told_writes_nothing() {
    assert_eq!(page(&[], &[], &[]), "");
}

#[test]
fn a_page_holds_each_family_once_with_its_rows() {
    let counts = [
        count("low", Some(-100), AdmissionResult::Passed, 7),
        count("low", Some(-100), AdmissionResult::WouldHold, 2),
        count("low", None, AdmissionResult::Passed, 0),
        count("low", None, AdmissionResult::WouldHold, 0),
    ];
    let tickets = [(no_ticket("low", &[Some(-100), None]), 0)];
    let load_limits = [(("low", "sample-model", "single", 0), (3.0, 12.0), 4)];
    let expected = "\
# HELP smg_policy_admission_requests_total Requests of a held band by their first answer.
# TYPE smg_policy_admission_requests_total counter
smg_policy_admission_requests_total{admission=\"low\",band=\"-100\",result=\"passed\"} 7
smg_policy_admission_requests_total{admission=\"low\",band=\"-100\",result=\"would-hold\"} 2
smg_policy_admission_requests_total{admission=\"low\",band=\"other\",result=\"passed\"} 0
smg_policy_admission_requests_total{admission=\"low\",band=\"other\",result=\"would-hold\"} 0
# HELP smg_policy_admission_tickets_total Tickets by their end.
# TYPE smg_policy_admission_tickets_total counter
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"turn\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"waited\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"closed\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"client\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"-100\",end=\"abandoned\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"turn\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"waited\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"closed\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"client\"} 0
smg_policy_admission_tickets_total{admission=\"low\",band=\"other\",end=\"abandoned\"} 0
# HELP smg_policy_admission_held The tickets held now.
# TYPE smg_policy_admission_held gauge
smg_policy_admission_held{admission=\"low\"} 0
# HELP smg_policy_admission_wait_seconds How long a ticket waited.
# TYPE smg_policy_admission_wait_seconds histogram
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"0.01\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"0.05\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"0.1\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"0.5\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"1\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"5\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"10\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"30\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"60\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"300\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"900\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"3600\"} 0
smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"+Inf\"} 0
smg_policy_admission_wait_seconds_sum{admission=\"low\"} 0
smg_policy_admission_wait_seconds_count{admission=\"low\"} 0
# HELP smg_policy_admission_load_limit_use_ratio The summed load of the workers that a load limit counts, over their summed limits. Each worker is judged by itself, so a value under 1 does not say that every worker has capacity. An encoders' load limit with no list that holds a worker reads 0.
# TYPE smg_policy_admission_load_limit_use_ratio gauge
smg_policy_admission_load_limit_use_ratio{admission=\"low\",model=\"sample-model\",role=\"single\",load_limit=\"0\"} 0.25
# HELP smg_policy_admission_load_limit_workers The workers a load limit counts. Zero means no worker qualified for counting.
# TYPE smg_policy_admission_load_limit_workers gauge
smg_policy_admission_load_limit_workers{admission=\"low\",model=\"sample-model\",role=\"single\",load_limit=\"0\"} 4
# HELP smg_policy_admission_load_limit_workers_without_window The workers a load limit counts that state no running window. Each always has capacity, and the use ratio leaves it out.
# TYPE smg_policy_admission_load_limit_workers_without_window gauge
smg_policy_admission_load_limit_workers_without_window{admission=\"low\",model=\"sample-model\",role=\"single\",load_limit=\"0\"} 0
";
    assert_eq!(page(&counts, &tickets, &load_limits), expected);
}

#[test]
fn each_admission_has_its_own_rows_once() {
    let counts = [
        count("low", Some(-100), AdmissionResult::Passed, 1),
        count("bulk", Some(-100), AdmissionResult::Passed, 0),
        count("low", Some(0), AdmissionResult::Passed, 3),
        count("low", Some(0), AdmissionResult::WouldHold, 0),
        count("bulk", Some(-100), AdmissionResult::WouldHold, 5),
        count("low", Some(-100), AdmissionResult::WouldHold, 0),
    ];
    let tickets = [
        (no_ticket("low", &[Some(0), Some(-100)]), 0),
        (no_ticket("bulk", &[Some(-100)]), 0),
    ];
    let told = page(&counts, &tickets, &[]);
    let of = |family: &str| -> Vec<&str> {
        let own = |row: &&str| row.starts_with(family);
        rows(&told).into_iter().filter(own).collect()
    };
    assert_eq!(
        of("smg_policy_admission_held"),
        [
            "smg_policy_admission_held{admission=\"low\"} 0",
            "smg_policy_admission_held{admission=\"bulk\"} 0",
        ]
    );
    assert_eq!(of("smg_policy_admission_wait_seconds").len(), 30);
    assert_eq!(of("smg_policy_admission_requests_total").len(), 6);
    assert_eq!(of("smg_policy_admission_tickets_total").len(), 15);
    assert_eq!(told.matches("# TYPE ").count(), 4, "{told}");
    assert!(!told.contains("smg_policy_admission_load_limit_"), "{told}");
}

#[test]
fn an_admission_that_holds_has_its_answers_and_its_tickets_as_counted() {
    let counts = [
        count("low", Some(0), AdmissionResult::Passed, 4),
        count("low", Some(0), AdmissionResult::Held, 17),
        count("low", Some(0), AdmissionResult::Full, 2),
        count("low", Some(0), AdmissionResult::Closed, 1),
    ];
    let tickets = TicketCounts {
        ended: [None, None, Some((Some(0), [4, 2, 1, 3, 1, 0])), None, None],
        waits: [3, 0, 2, 0, 1, 0, 0, 0, 4, 0, 0, 0, 1],
        waited_micros: 1_234_567_000,
        ..no_ticket("low", &[])
    };
    let told = page(&counts, &[(tickets, 6)], &[]);
    let rows = rows(&told);
    assert_eq!(
        rows[..10],
        [
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"passed\"} 4",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"held\"} 17",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"full\"} 2",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"closed\"} 1",
            "smg_policy_admission_tickets_total{admission=\"low\",band=\"0\",end=\"turn\"} 4",
            "smg_policy_admission_tickets_total{admission=\"low\",band=\"0\",end=\"waited\"} 2",
            "smg_policy_admission_tickets_total{admission=\"low\",band=\"0\",end=\"closed\"} 1",
            "smg_policy_admission_tickets_total{admission=\"low\",band=\"0\",end=\"client\"} 3",
            "smg_policy_admission_tickets_total{admission=\"low\",band=\"0\",end=\"abandoned\"} 1",
            "smg_policy_admission_held{admission=\"low\"} 6",
        ]
    );
    let summed = [3, 3, 5, 5, 6, 6, 6, 6, 10, 10, 10, 10];
    let buckets = WAIT_BOUNDS.iter().zip(summed).map(|(bound, under)| {
        format!(
            "smg_policy_admission_wait_seconds_bucket{{admission=\"low\",le=\"{bound}\"}} {under}"
        )
    });
    let last = [
        "smg_policy_admission_wait_seconds_bucket{admission=\"low\",le=\"+Inf\"} 11",
        "smg_policy_admission_wait_seconds_sum{admission=\"low\"} 1234.567",
        "smg_policy_admission_wait_seconds_count{admission=\"low\"} 11",
    ];
    let wait: Vec<String> = buckets.chain(last.map(str::to_owned)).collect();
    assert_eq!(rows[10..], wait);
    assert_eq!(told.matches("# TYPE ").count(), 4, "{told}");
}

/// Without an ageing threshold, emit `aged` only if that admission name retains an aged count.
#[test]
fn the_end_aged_is_written_for_an_admission_that_ages() {
    let ends = |tickets: TicketCounts<'_>| -> Vec<String> {
        let told = page(&[], &[(tickets, 0)], &[]);
        let own = |row: &&str| row.starts_with("smg_policy_admission_tickets_total");
        let own = rows(&told).into_iter().filter(own);
        own.map(str::to_owned).collect()
    };
    let aged = |count: u64| {
        format!("smg_policy_admission_tickets_total{{admission=\"low\",band=\"0\",end=\"aged\"}} {count}")
    };
    let plain = no_ticket("low", &[Some(0)]);
    let unaged = ends(plain);
    assert_eq!(
        unaged.len(),
        5,
        "no row is new without the word: {unaged:?}"
    );
    assert!(unaged.iter().all(|row| !row.contains("aged")), "{unaged:?}");

    let ageing = ends(TicketCounts {
        ages: true,
        ..plain
    });
    assert_eq!(ageing[..5], unaged[..], "the five ends stand as they stood");
    assert_eq!(ageing[5..], [aged(0)]);

    let counted = ends(TicketCounts {
        ended: [None, None, Some((Some(0), [0, 0, 0, 0, 0, 2])), None, None],
        ..plain
    });
    assert_eq!(counted[5..], [aged(2)], "a name keeps what it counted");
}

#[test]
fn an_entrys_own_cap_is_written_band_full() {
    let counts = [
        count("low", Some(0), AdmissionResult::Full, 2),
        count("low", Some(0), AdmissionResult::Closed, 1),
        count("low", Some(0), AdmissionResult::BandFull, 3),
    ];
    let told = page(&counts, &[], &[]);
    assert_eq!(
        rows(&told),
        [
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"full\"} 2",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"closed\"} 1",
            "smg_policy_admission_requests_total{admission=\"low\",band=\"0\",result=\"band-full\"} 3",
        ]
    );
}

/// Labels must match the engine's microsecond bounds in order, converted to seconds.
#[test]
fn a_bound_of_the_wait_is_labelled_by_the_seconds_it_is_counted_by() {
    for (label, micros) in WAIT_BOUNDS.iter().zip(WAIT_BOUNDS_MICROS) {
        let seconds: f64 = label.parse().expect("a number of seconds");
        assert_eq!(seconds * 1_000_000.0, micros as f64, "{label}");
    }
}

#[test]
fn a_load_limit_with_no_worker_reads_one() {
    let load_limits = [
        (("low", "m", "prefill", 0), (0.0, 0.0), 0),
        (("low", "m", "decode", 0), (9.0, 6.0), 3),
    ];
    assert_eq!(
        rows(&page(&[], &[], &load_limits)),
        [
            "smg_policy_admission_load_limit_use_ratio{admission=\"low\",model=\"m\",role=\"prefill\",load_limit=\"0\"} 1",
            "smg_policy_admission_load_limit_use_ratio{admission=\"low\",model=\"m\",role=\"decode\",load_limit=\"0\"} 1.5",
            "smg_policy_admission_load_limit_workers{admission=\"low\",model=\"m\",role=\"prefill\",load_limit=\"0\"} 0",
            "smg_policy_admission_load_limit_workers{admission=\"low\",model=\"m\",role=\"decode\",load_limit=\"0\"} 3",
            "smg_policy_admission_load_limit_workers_without_window{admission=\"low\",model=\"m\",role=\"prefill\",load_limit=\"0\"} 0",
            "smg_policy_admission_load_limit_workers_without_window{admission=\"low\",model=\"m\",role=\"decode\",load_limit=\"0\"} 0",
        ]
    );
}

#[test]
fn a_label_value_is_escaped() {
    let odd = "a\"b\\c\nd";
    let load_limits = [((odd, odd, "single", 0), (1.0, 2.0), 1)];
    let counts = [count(odd, None, AdmissionResult::WouldHold, 1)];
    let told = page(&counts, &[(no_ticket(odd, &[None]), 0)], &load_limits);
    let wait = |row: &&str| row.starts_with("smg_policy_admission_wait_seconds");
    let name = "admission=\"a\\\"b\\\\c\\nd\"";
    assert_eq!(rows(&told).into_iter().filter(wait).count(), 15);
    for row in rows(&told).into_iter().filter(wait) {
        assert!(row.contains(name), "{row}");
    }
    let others: Vec<&str> = rows(&told).into_iter().filter(|row| !wait(row)).collect();
    assert_eq!(
        others,
        [
            "smg_policy_admission_requests_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",result=\"would-hold\"} 1",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"turn\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"waited\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"closed\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"client\"} 0",
            "smg_policy_admission_tickets_total{admission=\"a\\\"b\\\\c\\nd\",band=\"other\",end=\"abandoned\"} 0",
            "smg_policy_admission_held{admission=\"a\\\"b\\\\c\\nd\"} 0",
            "smg_policy_admission_load_limit_use_ratio{admission=\"a\\\"b\\\\c\\nd\",model=\"a\\\"b\\\\c\\nd\",role=\"single\",load_limit=\"0\"} 0.5",
            "smg_policy_admission_load_limit_workers{admission=\"a\\\"b\\\\c\\nd\",model=\"a\\\"b\\\\c\\nd\",role=\"single\",load_limit=\"0\"} 1",
            "smg_policy_admission_load_limit_workers_without_window{admission=\"a\\\"b\\\\c\\nd\",model=\"a\\\"b\\\\c\\nd\",role=\"single\",load_limit=\"0\"} 0",
        ]
    );
    assert_eq!(escaped("plain-model"), "plain-model");
}

#[test]
fn the_sheds_are_told_by_their_reason_in_lower_case_and_by_their_name() {
    let mut page = String::from("an earlier line\n");
    Engine::render_sheds(&[], &mut page);
    assert_eq!(page, "an earlier line\n", "no count told");
    let sheds = [
        (ShedReason::Saturated, "has-capacity", 1),
        (ShedReason::FlowLimit, "admission", 2),
        (ShedReason::NoEndpoints, "healthy", 3),
        (ShedReason::PolicyDeclined, "binding", 4),
        (ShedReason::Deadline, "budget", 5),
        (ShedReason::NoEndpoints, "a\"b\\c\nd", 6),
    ];
    Engine::render_sheds(&sheds, &mut page);
    assert_eq!(
        page.lines().collect::<Vec<_>>(),
        [
            "an earlier line",
            "# HELP smg_policy_sheds_total Sheds answered, by reason and by the stage or check that stopped the decision.",
            "# TYPE smg_policy_sheds_total counter",
            "smg_policy_sheds_total{reason=\"saturated\",name=\"has-capacity\"} 1",
            "smg_policy_sheds_total{reason=\"flow-limit\",name=\"admission\"} 2",
            "smg_policy_sheds_total{reason=\"no-endpoints\",name=\"healthy\"} 3",
            "smg_policy_sheds_total{reason=\"policy-declined\",name=\"binding\"} 4",
            "smg_policy_sheds_total{reason=\"deadline\",name=\"budget\"} 5",
            "smg_policy_sheds_total{reason=\"no-endpoints\",name=\"a\\\"b\\\\c\\nd\"} 6",
        ]
    );
}

type LoadLimitRow<'a> = ((&'a str, &'a str, &'a str, usize), f64, (u32, u32));

fn reference_load_limit_and_limit_page(
    load_limits: &[LoadLimitRow<'_>],
    limits: &[((&str, usize), &Counts)],
) -> String {
    let mut use_rows = String::new();
    let mut workers_rows = String::new();
    let mut without_rows = String::new();
    for &((admission, model, role, load_limit), ratio_val, (workers, without_window)) in load_limits
    {
        let labels = format!(
            "{{admission=\"{}\",model=\"{}\",role=\"{role}\",load_limit=\"{load_limit}\"}}",
            escaped(admission),
            escaped(model)
        );
        let _ = writeln!(use_rows, "{}{labels} {ratio_val}", LOAD_LIMIT_USE.name);
        let _ = writeln!(
            workers_rows,
            "{}{labels} {workers}",
            LOAD_LIMIT_WORKERS.name
        );
        let _ = writeln!(
            without_rows,
            "{}{labels} {without_window}",
            LOAD_LIMIT_WITHOUT_WINDOW.name
        );
    }

    let mut req_rows = String::new();
    let mut counter_rows = String::new();
    let mut token_rows = String::new();
    for &((admission, limit), counts) in limits {
        let admission = escaped(admission);
        for (place, (result, count)) in RESULTS.into_iter().zip(counts.results).enumerate() {
            let row = format!(
                "{}{{admission=\"{admission}\",rate_limit=\"{limit}\",result=\"{result}\"",
                LIMIT_REQUESTS.name
            );
            let Some(by_amount) = counts.by_amount(place) else {
                let _ = writeln!(req_rows, "{row}}} {count}");
                continue;
            };
            for (amount, count) in by_amount {
                let amount = amount.as_str();
                let _ = writeln!(req_rows, "{row},amount=\"{amount}\"}} {count}");
            }
        }
        let _ = writeln!(
            counter_rows,
            "{}{{admission=\"{admission}\",rate_limit=\"{limit}\"}} {}",
            LIMIT_COUNTERS.name, counts.counters
        );
        for (kind, count) in KINDS.into_iter().zip(counts.told.into_iter().flatten()) {
            let _ = writeln!(
                token_rows,
                "{}{{admission=\"{admission}\",rate_limit=\"{limit}\",kind=\"{kind}\"}} {count}",
                LIMIT_TOKENS.name
            );
        }
    }

    let mut out = String::new();
    for (family, body) in [
        (LOAD_LIMIT_USE, use_rows),
        (LOAD_LIMIT_WORKERS, workers_rows),
        (LOAD_LIMIT_WITHOUT_WINDOW, without_rows),
        (LIMIT_REQUESTS, req_rows),
        (LIMIT_COUNTERS, counter_rows),
        (LIMIT_TOKENS, token_rows),
    ] {
        if body.is_empty() {
            continue;
        }
        let Family { name, kind, help } = family;
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
        out.push_str(&body);
    }
    out
}

#[test]
fn load_limit_and_limit_match_format_reference_across_interleaved_rows() {
    let load_limits = [
        (
            (
                "very-long-admission-name-for-scratch-growth",
                "org/long-model-name-with-suffix",
                "prefill",
                0,
            ),
            0.75,
            (8, 2),
        ),
        (("s", "m", "decode", 1), 1.5, (3, 0)),
        (("a\"b\\c\nd", "mod\"x\\y\nz", "encoders", 2), 0.0, (0, 0)),
        (("chat", "qwen", "single", 3), 1.0, (4, 4)),
    ];
    let counts_a = Counts {
        results: [12, 5, 3, 1, 2],
        refused: [1, 0, 2, 1, 0, 1],
        would_refuse: [2, 0, 0, 1, 0, 0],
        states: [true, false, true, true, false, true],
        counters: 42,
        told: Some([100, 2_000, 50]),
    };
    let counts_b = Counts {
        results: [4, 0, 1, 0, 0],
        refused: [0; 6],
        would_refuse: [1, 0, 0, 0, 0, 0],
        states: [true, false, false, false, false, false],
        counters: 7,
        told: None,
    };
    let counts_c = Counts {
        results: [9, 2, 0, 4, 1],
        refused: [1, 1, 0, 0, 0, 0],
        would_refuse: [0; 6],
        states: [true, true, false, false, false, false],
        counters: 128,
        told: Some([0, 99, 1]),
    };
    let limits = [
        (
            ("very-long-admission-name-for-scratch-growth", 0),
            &counts_a,
        ),
        (("s", 1), &counts_b),
        (("a\"b\\c\nd", 2), &counts_c),
    ];

    let mut text = Text::default();
    text.load_limit(load_limits[0].0, load_limits[0].1, load_limits[0].2);
    text.limit(limits[0].0, limits[0].1);
    text.load_limit(load_limits[1].0, load_limits[1].1, load_limits[1].2);
    text.limit(limits[1].0, limits[1].1);
    text.load_limit(load_limits[2].0, load_limits[2].1, load_limits[2].2);
    text.limit(limits[2].0, limits[2].1);
    text.load_limit(load_limits[3].0, load_limits[3].1, load_limits[3].2);

    let mut actual = String::new();
    text.write(&mut actual);
    let expected = reference_load_limit_and_limit_page(&load_limits, &limits);
    assert_eq!(actual, expected);
}

#[test]
fn label_scratch_is_reused_without_reallocating_across_rows() {
    let mut text = Text::default();
    text.scratch.reserve(256);
    let scratch_ptr = text.scratch.as_ptr();
    let scratch_cap = text.scratch.capacity();
    assert!(scratch_cap >= 256);

    let names: Vec<String> = (0..32).map(|i| format!("adm-{i}")).collect();
    let models: Vec<String> = (0..32).map(|i| format!("model-{i}")).collect();
    let roles = ["single", "prefill", "decode", "encoders"];
    let counts = Counts {
        results: [10, 3, 2, 1, 0],
        refused: [2, 1, 0, 0, 0, 0],
        would_refuse: [1, 1, 0, 0, 0, 0],
        states: [true, true, false, false, false, false],
        counters: 16,
        told: Some([10, 20, 30]),
    };

    let mut load_limits = Vec::with_capacity(32);
    let mut limits = Vec::with_capacity(32);
    for i in 0..32 {
        let ll = (
            (names[i].as_str(), models[i].as_str(), roles[i % 4], i),
            i as f64 / 32.0,
            (i as u32 + 1, (i % 3) as u32),
        );
        text.load_limit(ll.0, ll.1, ll.2);
        assert!(!text.scratch.is_empty());
        assert_eq!(text.scratch.as_ptr(), scratch_ptr);
        assert_eq!(text.scratch.capacity(), scratch_cap);
        load_limits.push(ll);

        let lim = ((names[i].as_str(), i), &counts);
        text.limit(lim.0, lim.1);
        assert!(!text.scratch.is_empty());
        assert_eq!(text.scratch.as_ptr(), scratch_ptr);
        assert_eq!(text.scratch.capacity(), scratch_cap);
        limits.push(lim);
    }

    let mut actual = String::new();
    text.write(&mut actual);
    let expected = reference_load_limit_and_limit_page(&load_limits, &limits);
    assert_eq!(actual, expected);
}
