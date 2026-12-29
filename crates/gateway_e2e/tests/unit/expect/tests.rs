use super::*;

fn answer(status: u16, worker: Option<&str>, took_ms: u64) -> Answer {
    Answer {
        status,
        worker: worker.map(str::to_string),
        took_ms,
        ..Answer::default()
    }
}

fn seen() -> Seen {
    let mut burst: Vec<Answer> = (0..18).map(|_| answer(200, Some("idle"), 12)).collect();
    for _ in 0..2 {
        let mut refused = answer(429, Some("busy"), 3);
        refused.body = r#"{"error":{"code":"rate_limited","message":"slow down"}}"#.to_string();
        refused
            .headers
            .insert("retry-after".to_string(), "7".to_string());
        burst.push(refused);
    }
    Seen {
        answers: BTreeMap::from([("burst".to_string(), burst)]),
        received: BTreeMap::from([("idle".to_string(), 18), ("busy".to_string(), 2)]),
        metrics: metrics::parse(
            "smg_worker_requests_total{worker=\"http://w1\"} 18\nsmg_worker_requests_total{worker=\"http://w2\"} 2\n",
        ),
        ..Seen::default()
    }
}

fn findings(expect: &str) -> Vec<String> {
    findings_of(&seen(), expect)
}

fn beside_status(rule: &str) -> Vec<String> {
    findings(&format!(
        "  - answers: {{ of: burst, status: {{ 200: 18, 429: 2 }}, {rule} }}"
    ))
}

fn findings_of(seen: &Seen, expect: &str) -> Vec<String> {
    findings_among("[{ name: idle }]", seen, expect)
}

fn findings_among(workers: &str, seen: &Seen, expect: &str) -> Vec<String> {
    let cell: Cell = serde_yaml::from_str(&format!(
        "shows: A cell.\nworkers: {workers}\nscript: []\nexpect:\n{expect}"
    ))
    .unwrap_or_else(|error| panic!("{error:#}"));
    let fill = |text: &str| text.replace("${idle}", "http://w1");
    check(&cell, seen, &fill)
}

fn seen_of(burst: Vec<Answer>) -> Seen {
    Seen {
        answers: BTreeMap::from([("burst".to_string(), burst)]),
        ..Seen::default()
    }
}

#[test]
fn expectations_that_hold_give_no_finding() {
    let held = findings(
        "
  - answers:
      of: burst
      status: { 200: 18, 429: { min: 1, max: 2 } }
      worker: { idle: { min: 18 }, busy: 2 }
      took_ms: { max: 100 }
  - received: { idle: 18, busy: { max: 2 } }
  - metric: { name: smg_worker_requests_total, labels: { worker: \"${idle}\" }, is: 18 }
  - metric: { name: smg_worker_requests_total, min: 20, max: 20 }
",
    );
    assert_eq!(held, Vec::<String>::new());
}

#[test]
fn a_status_that_some_answers_do_not_carry_names_how_many_and_the_first() {
    assert_eq!(
        findings("  - answers: { of: burst, status: 200 }"),
        [
            "`burst`: 2 of 20 answers do not carry status 200; the first is answer 19: status 429 \
          ({\"error\":{\"code\":\"rate_limited\",\"message\":\"slow down\"}})"
        ]
    );
    assert_eq!(
        findings("  - answers: { of: burst, status: { 200: 20 } }"),
        [
            "`burst`: 18 of 20 answers carry status 200, where the cell expects 20",
            "`burst`: 2 of 20 answers carry status 429, which the cell expects of none; the first \
             is answer 19: status 429 ({\"error\":{\"code\":\"rate_limited\",\"message\":\"slow down\"}})",
        ]
    );
    assert_eq!(
        findings("  - answers: { of: burst, status: { 200: 18, 429: 2, 503: { min: 1 } } }"),
        ["`burst`: 0 of 20 answers carry status 503, where the cell expects 1 or more"]
    );
}

#[test]
fn a_code_and_a_header_are_held_against_every_answer() {
    let code = beside_status("code: rate_limited");
    assert_eq!(code.len(), 1);
    assert!(
        code[0].starts_with(
            "`burst`: 18 of 20 answers do not carry the code `rate_limited`; the first is answer 1"
        ),
        "{code:?}"
    );
    let param = beside_status("param: model");
    assert_eq!(param.len(), 1);
    assert!(
        param[0].starts_with(
            "`burst`: 20 of 20 answers do not carry the param `model`; the first is answer 1"
        ),
        "{param:?}"
    );
    let mut with_param = seen();
    for a in &mut with_param.answers.get_mut("burst").unwrap()[18..] {
        a.body = r#"{"error":{"code":"rate_limited","param":"model"}}"#.to_string();
    }
    assert!(findings_of(
        &with_param,
        "  - answers: { of: burst, status: { 429: 2 }, only: 429, param: model }"
    )
    .is_empty());
    let message = beside_status("message: slow down");
    assert_eq!(message.len(), 1);
    assert!(
        message[0].starts_with(
            "`burst`: 18 of 20 answers do not carry the message `slow down`; the first is answer 1"
        ),
        "{message:?}"
    );
    assert!(findings(
        "  - answers: { of: burst, status: { 429: 2 }, only: 429, message: slow down }"
    )
    .is_empty());
    for (rule, said) in [
        ("{ present: true }", "it is present"),
        ("\"7\"", "it is `7`"),
        ("{ min: 1, max: 15 }", "it is at least 1, it is at most 15"),
    ] {
        let header = beside_status(&format!("headers: {{ Retry-After: {rule} }}"));
        assert_eq!(header.len(), 1, "{rule}");
        assert!(
            header[0].starts_with(&format!(
                "`burst`: 18 of 20 answers break the rule of the header `retry-after`: {said}; \
                 the first is answer 1"
            )),
            "{header:?}"
        );
    }
    let absent = beside_status("headers: { retry-after: { present: false } }");
    assert!(
        absent[0].starts_with("`burst`: 2 of 20 answers"),
        "{absent:?}"
    );
    let outside = beside_status("headers: { retry-after: { max: 5 } }");
    assert!(
        outside[0].starts_with("`burst`: 20 of 20 answers"),
        "{outside:?}"
    );
}

#[test]
fn a_workers_share_of_the_answers_is_named_with_every_workers_share() {
    assert_eq!(
        beside_status("worker: { idle: 20 }"),
        [
            "`burst`: `idle` served 18 of the 20 answers, where the cell expects 20 \
          (by worker: busy 2, idle 18)"
        ]
    );
    assert_eq!(
        beside_status("one_worker: true"),
        ["`burst`: one worker was to serve every answer (by worker: busy 2, idle 18)"]
    );
    assert_eq!(
        beside_status("took_ms: { min: 5 }"),
        ["`burst`: 2 of 20 answers did not take 5 or more ms; the first is answer 19: status 429 \
          ({\"error\":{\"code\":\"rate_limited\",\"message\":\"slow down\"}})"]
    );
}

#[test]
fn answers_that_name_no_worker_are_served_by_no_one_worker() {
    let unnamed = seen_of((0..3).map(|_| answer(503, None, 2)).collect());
    assert_eq!(
        findings_of(
            &unnamed,
            "  - answers: { of: burst, status: 503, one_worker: true }"
        ),
        ["`burst`: one worker was to serve every answer (by worker: no worker named 3)"]
    );
    let named = seen_of((0..3).map(|_| answer(200, Some("idle"), 2)).collect());
    assert_eq!(
        findings_of(
            &named,
            "  - answers: { of: burst, status: 200, one_worker: true }"
        ),
        Vec::<String>::new()
    );
}

#[test]
fn an_answer_that_names_no_worker_counts_for_none_and_its_status_is_read_beside() {
    let refused = seen_of((0..3).map(|_| answer(503, None, 2)).collect());
    assert_eq!(
        findings_of(
            &refused,
            "  - answers: { of: burst, status: 200, worker: { busy: 0 } }"
        ),
        ["`burst`: 3 of 3 answers do not carry status 200; the first is answer 1: status 503 ()"]
    );
    let mut partly = vec![answer(200, Some("idle"), 2), answer(200, Some("idle"), 2)];
    partly.push(answer(429, None, 1));
    assert_eq!(
        findings_of(
            &seen_of(partly),
            "  - answers: { of: burst, status: { 200: 2, 429: 1 }, worker: { idle: 2, busy: 0 } }"
        ),
        Vec::<String>::new()
    );
}

#[test]
fn a_request_with_no_answer_fails_whatever_the_cell_expects_and_is_named_once() {
    let lost = Answer {
        body: "connection refused".to_string(),
        ..Answer::default()
    };
    let seen = seen_of(vec![answer(200, Some("idle"), 2), lost]);
    let did_not_come =
        "`burst`: 1 of 2 answers did not come; the first is answer 2: no answer (connection refused)";
    for expect in [
        "  - answers: { of: burst, status: 200, headers: { retry-after: { present: false } } }",
        "  - answers: { of: burst, status: 200 }",
        "  - answers: { of: burst, status: { 200: { min: 1 } } }",
        "  - answers: { of: burst, status: 200, took_ms: { min: 1 } }",
    ] {
        assert_eq!(findings_of(&seen, expect), [did_not_come], "{expect}");
    }

    let mut seen = seen_of(vec![answer(200, Some("idle"), 2)]);
    let lost = Answer {
        body: "connection refused".to_string(),
        ..Answer::default()
    };
    seen.answers.insert("other".to_string(), vec![lost]);
    assert_eq!(
        findings_of(&seen, "  - answers: { of: burst, status: 200 }"),
        ["`other`: 1 of 1 answers did not come; the first is answer 1: no answer (connection refused)"]
    );
}

#[test]
fn a_metric_that_reads_no_number_holds_no_expectation() {
    let seen = Seen {
        metrics: metrics::parse("smg_ratio NaN\n"),
        ..Seen::default()
    };
    for expect in [
        "  - metric: { name: smg_ratio, is: 1 }",
        "  - metric: { name: smg_ratio, min: 0, max: 1 }",
    ] {
        assert_eq!(
            findings_of(&seen, expect),
            ["smg_ratio{} reads NaN, which is no value"],
            "{expect}"
        );
    }
}

#[test]
fn a_send_that_did_not_run_and_a_worker_with_no_count_are_findings() {
    assert_eq!(
        findings("  - answers: { of: other, status: 200 }"),
        ["`other`: the send did not run"]
    );
    assert_eq!(
        findings("  - received: { idle: 20, busy: { max: 2 } }"),
        ["`idle` says it received 18 requests of the gateway, where the cell expects 20"]
    );
    let mut seen = seen();
    seen.received.remove("busy");
    assert_eq!(
        findings_of(&seen, "  - received: { busy: 0 }"),
        ["`busy` gave no count of its requests"]
    );
}

#[test]
fn an_entry_with_a_word_the_harness_cannot_run_is_a_finding() {
    for (entry, word) in [
        ("received: { idle: 18, since: start }", "`received.since`"),
        ("received: { idle: 18, since: null }", "`received.since`"),
        ("received: { idle: 18, until: end }", "`received.until`"),
        ("received: { idle: 18, until: ~ }", "`received.until`"),
        (
            "received: { idle: 18, each: { max: 18 } }",
            "`received.each`",
        ),
        ("received: { idle: 18, each: null }", "`received.each`"),
        ("received: { idle: 18, fleet: 20 }", "`received.fleet`"),
        ("received: { idle: 18, fleet: ~ }", "`received.fleet`"),
        (
            "answers: { of: burst, status: { 200: 18, 429: 2 }, still_open: 0 }",
            "`answers.still_open`",
        ),
        ("received: { idle: 18 }\n    why: A reason.", "`why`"),
        ("peak: { idle: 18 }", "`peak`"),
        ("peak: { each: ~ }", "`peak`"),
        ("peak: { fleet: null }", "`peak`"),
    ] {
        assert_eq!(
            findings(&format!("  - {entry}")),
            [format!("{word} is not supported yet")],
            "{entry}"
        );
    }
}

#[test]
fn a_metric_is_held_against_its_value_its_least_and_its_greatest() {
    assert_eq!(
        findings("  - metric: { name: smg_worker_requests_total, labels: { worker: \"${idle}\" }, is: 20 }"),
        ["smg_worker_requests_total{worker=\"http://w1\"} reads 18, where the cell expects 20"]
    );
    assert_eq!(
        findings("  - metric: { name: smg_worker_requests_total, min: 21, max: 19 }"),
        ["smg_worker_requests_total{} reads 20, where the cell expects at least 21 and at most 19"]
    );
    assert_eq!(
        findings("  - metric: { name: smg_gone_total, labels: { worker: \"${idle}\" }, min: 1 }"),
        ["the metrics page has no sample of smg_gone_total{worker=\"http://w1\"}"]
    );
}

#[test]
fn answers_in_turn_repeat_one_round_of_workers() {
    let served = |workers: &[Option<&str>]| {
        let burst = workers
            .iter()
            .map(|worker| answer(200, *worker, 2))
            .collect();
        findings_of(
            &seen_of(burst),
            "  - answers: { of: burst, status: 200, in_turn: true }",
        )
    };
    let (a, b, c) = (Some("a"), Some("b"), Some("c"));
    assert!(served(&[b, c, a, b, c, a, b]).is_empty());
    let broken = |answer: usize| {
        vec![format!(
            "`burst`: the workers did not serve in turn from answer {answer}"
        )]
    };
    assert_eq!(served(&[a, a, b, b, c, c]), broken(2));
    assert_eq!(served(&[a, b, c, a, c, b]), broken(5));
    assert_eq!(served(&[a, b, None, a, b, None]), broken(3));
    assert_eq!(served(&[a, a, None]), broken(3));
    assert!(served(&[a, b]).is_empty());
    assert!(served(&[a, b, a, b]).is_empty());
    assert!(served(&[a, a, a]).is_empty());
    assert!(served(&[]).is_empty());
}

#[test]
fn answers_out_of_turn_must_name_workers_and_break_the_round() {
    let served = |workers: &[Option<&str>]| {
        let burst = workers
            .iter()
            .map(|worker| answer(200, *worker, 2))
            .collect();
        findings_of(
            &seen_of(burst),
            "  - answers: { of: burst, status: 200, in_turn: false }",
        )
    };
    let (a, b, c) = (Some("a"), Some("b"), Some("c"));
    let in_order = vec![
        "`burst`: the workers served in turn, where the cell expects the turns broken".to_string(),
    ];
    assert!(served(&[a, a, b, c]).is_empty());
    assert!(served(&[a, b, c, a, c, b]).is_empty());
    assert_eq!(served(&[b, c, a, b, c, a, b]), in_order);
    assert_eq!(served(&[a, a, a]), in_order);
    assert_eq!(served(&[a, b]), in_order);
    assert_eq!(served(&[]), in_order);
    assert_eq!(
        served(&[a, None, a]),
        vec!["`burst`: answer 2 names no worker, so the turn order cannot be read"]
    );
}

const PAIR: &str = "[{ name: p1, role: prefill }, { name: p2, role: prefill }, \
                    { name: d1, role: decode }, { name: d2, role: decode }]";

fn seen_of_pair(served: &[(&[&str], &str)]) -> Seen {
    use crate::receipts::{Receipt, Receipts};

    let mut receipts = Receipts::default();
    let mut records = Vec::new();
    let mut burst = Vec::new();
    let mut arrived = 0;
    for (number, (prefill, decode)) in (0..).zip(served) {
        let id = receipts.issue("burst", number, None, false, None, None);
        for worker in prefill.iter().chain([decode]) {
            arrived += 1;
            records.push(Receipt {
                worker: (*worker).to_string(),
                role: None,
                seq: arrived,
                arrived_unix_ns: arrived,
                request_id: String::new(),
                x_request_id: Some(id.clone()),
            });
        }
        burst.push(Answer {
            id,
            ..answer(200, Some(*decode), 2)
        });
    }
    receipts.ingest(records);
    Seen {
        receipts,
        ..seen_of(burst)
    }
}

#[test]
fn a_pairs_prefill_workers_are_held_to_their_turns_by_each_requests_receipts() {
    let found = |workers: &str, served: &[(&[&str], &str)]| {
        findings_among(
            workers,
            &seen_of_pair(served),
            "  - answers: { of: burst, status: 200, in_turn: true }",
        )
    };
    let (p1, p2): (&[&str], &[&str]) = (&["p1"], &["p2"]);
    let broken = |answer: usize, received: &str| {
        vec![format!(
            "`burst`: the prefill workers did not serve in turn from answer {answer} \
             (request `e2e-{answer}-burst`, prefill receipts of [{received}])"
        )]
    };
    let both = [(p2, "d1"), (p1, "d2"), (p2, "d1"), (p1, "d2")];
    assert_eq!(found(PAIR, &both), Vec::<String>::new());
    let pairs = [(p1, "d1"), (p1, "d2"), (p2, "d1"), (p2, "d2")];
    assert_eq!(found(PAIR, &pairs), broken(2, "\"p1\""));
    let mirrored = [(p1, "d1"), (p2, "d2"), (p2, "d1"), (p1, "d2")];
    assert_eq!(found(PAIR, &mirrored), broken(3, "\"p2\""));
    let lost = [(p1, "d1"), (&[][..], "d2"), (p1, "d1")];
    assert_eq!(found(PAIR, &lost), broken(2, ""));
    let twice = [(p1, "d1"), (&["p2", "p1"][..], "d2")];
    assert_eq!(found(PAIR, &twice), broken(2, "\"p2\", \"p1\""));
    let again = [(p1, "d1"), (&["p1", "p1"][..], "d2")];
    assert_eq!(found(PAIR, &again), broken(2, "\"p1\", \"p1\""));
    let alone = [(p1, "d1"), (p1, "d2"), (p1, "d1"), (p1, "d2")];
    assert_eq!(found(PAIR, &alone), Vec::<String>::new());
    let decode = [(p1, "d1"), (p2, "d1"), (p1, "d2"), (p2, "d2")];
    assert_eq!(
        found(PAIR, &decode),
        ["`burst`: the workers did not serve in turn from answer 2"]
    );
    let single = "[{ name: p1 }, { name: p2 }, { name: d1 }, { name: d2 }]";
    assert_eq!(found(single, &pairs), Vec::<String>::new());
}

#[test]
fn a_pairs_prefill_worker_is_counted_for_the_answers_whose_requests_it_received() {
    let found = |workers: &str, served: &[(&[&str], &str)], rule: &str| {
        findings_among(
            workers,
            &seen_of_pair(served),
            &format!("  - answers: {{ of: burst, status: 200, {rule} }}"),
        )
    };
    let (p1, p2): (&[&str], &[&str]) = (&["p1"], &["p2"]);
    let off = |worker: &str, count: u64, want: u64, tally: &str| {
        format!(
            "`burst`: `{worker}` received the request of {count} of the 4 answers, where the \
             cell expects {want} (by prefill worker: {tally})"
        )
    };
    let both = "worker: { p1: 2, p2: 2, d1: 2, d2: 2 }";
    let shared = [(p1, "d1"), (p2, "d2"), (p1, "d1"), (p2, "d2")];
    assert_eq!(found(PAIR, &shared, both), Vec::<String>::new());
    let alone = [(p1, "d1"), (p1, "d2"), (p1, "d1"), (p1, "d2")];
    let all_p1 = "p1 4, p2 0, none 0";
    assert_eq!(
        found(PAIR, &alone, both),
        [off("p1", 4, 2, all_p1), off("p2", 0, 2, all_p1)]
    );
    // Each request counts once per prefill worker that received it, however often.
    let retried = [
        (&["p2", "p1"][..], "d1"),
        (&["p1", "p1"][..], "d2"),
        (&[][..], "d1"),
        (p1, "d2"),
    ];
    let held = found(PAIR, &retried, "worker: { p1: 3, p2: 1 }");
    assert_eq!(held, Vec::<String>::new());
    assert_eq!(
        found(PAIR, &retried, "worker: { p2: 0 }"),
        [off("p2", 1, 0, "p1 3, p2 1, none 1")]
    );
    let decode = [(p1, "d1"), (&["p1", "d2"][..], "d1")];
    let by_answer = found(PAIR, &decode, "worker: { d1: 2, d2: 0 }, one_worker: true");
    assert_eq!(by_answer, Vec::<String>::new());
    let single = "[{ name: p1 }, { name: p2 }, { name: d1 }, { name: d2 }]";
    assert_eq!(
        found(single, &shared, "worker: { p1: 2 }"),
        ["`burst`: `p1` served 0 of the 4 answers, where the cell expects 2 (by worker: d1 2, d2 2)"]
    );
    let split = [(p1, "d1"), (p1, "d2"), (p2, "d1"), (p2, "d2")];
    assert_eq!(
        found(PAIR, &split, "worker: { p1: 2, p2: 2 }, in_turn: true"),
        [
            "`burst`: the prefill workers did not serve in turn from answer 2 (request \
             `e2e-2-burst`, prefill receipts of [\"p1\"])"
        ]
    );
    let mut receipts = crate::receipts::Receipts::default();
    let failed_id = receipts.issue("burst", 0, None, false, None, None);
    receipts.ingest([crate::receipts::Receipt {
        worker: "p1".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 1,
        request_id: String::new(),
        x_request_id: Some(failed_id.clone()),
    }]);
    let headerless = Seen {
        receipts,
        ..seen_of(vec![Answer {
            id: failed_id,
            ..answer(503, None, 2)
        }])
    };
    assert_eq!(
        findings_among(
            PAIR,
            &headerless,
            "  - answers: { of: burst, status: 503, worker: { p1: 1, d1: 0 } }"
        ),
        Vec::<String>::new()
    );
    assert_eq!(
        findings_among(
            PAIR,
            &headerless,
            "  - answers: { of: burst, status: 503, worker: { p1: 0 } }"
        ),
        [
            "`burst`: `p1` received the request of 1 of the 1 answers, where the cell expects 0 \
             (by prefill worker: p1 1, p2 0, none 0)"
        ]
    );
}

#[test]
fn one_worker_holds_on_each_side_of_a_pair() {
    use crate::receipts::{Receipt, Receipts};

    let found = |workers: &str, served: &[(&[&str], &str)], rule: &str| {
        findings_among(
            workers,
            &seen_of_pair(served),
            &format!("  - answers: {{ of: burst, status: 200, {rule} }}"),
        )
    };
    let (p1, p2): (&[&str], &[&str]) = (&["p1"], &["p2"]);
    let prefill_off = |tally: &str| {
        format!(
            "`burst`: one prefill worker was to receive every request (by prefill worker: {tally})"
        )
    };
    let decode_off =
        |tally: &str| format!("`burst`: one worker was to serve every answer (by worker: {tally})");

    let same_both = [(p1, "d1"), (p1, "d1"), (p1, "d1"), (p1, "d1")];
    assert_eq!(
        found(PAIR, &same_both, "one_worker: true"),
        Vec::<String>::new()
    );
    let same_second = [(p2, "d2"), (p2, "d2")];
    assert_eq!(
        found(PAIR, &same_second, "one_worker: true"),
        Vec::<String>::new()
    );

    let split_prefill = [(p1, "d1"), (p2, "d1"), (p1, "d1"), (p2, "d1")];
    assert_eq!(
        found(PAIR, &split_prefill, "one_worker: true"),
        [prefill_off("p1 2, p2 2, none 0")]
    );
    assert_eq!(
        found(
            PAIR,
            &split_prefill,
            "worker: { p1: 2, p2: 2 }, one_worker: true"
        ),
        [prefill_off("p1 2, p2 2, none 0")]
    );

    let split_decode = [(p1, "d1"), (p1, "d2"), (p1, "d1"), (p1, "d2")];
    assert_eq!(
        found(PAIR, &split_decode, "one_worker: true"),
        [decode_off("d1 2, d2 2")]
    );

    let split_both = [(p1, "d1"), (p2, "d2")];
    assert_eq!(
        found(PAIR, &split_both, "one_worker: true"),
        [decode_off("d1 1, d2 1"), prefill_off("p1 1, p2 1, none 0")]
    );

    let missing_one = [(p1, "d1"), (&[][..], "d1")];
    assert_eq!(
        found(PAIR, &missing_one, "one_worker: true"),
        [prefill_off("p1 1, p2 0, none 1")]
    );
    let missing_all = [(&[][..], "d1"), (&[][..], "d1")];
    assert_eq!(
        found(PAIR, &missing_all, "one_worker: true"),
        [prefill_off("p1 0, p2 0, none 2")]
    );

    let retry_other = [(&["p1", "p2"][..], "d1"), (p1, "d1")];
    assert_eq!(
        found(PAIR, &retry_other, "one_worker: true"),
        [prefill_off("p1 2, p2 1, none 0")]
    );

    let retry_same = [(&["p1", "p1"][..], "d1"), (p1, "d1")];
    assert_eq!(
        found(PAIR, &retry_same, "one_worker: true"),
        Vec::<String>::new()
    );
    assert_eq!(
        found(PAIR, &retry_same, "one_worker: true, in_turn: true"),
        [
            "`burst`: the prefill workers did not serve in turn from answer 1 (request \
             `e2e-1-burst`, prefill receipts of [\"p1\", \"p1\"])"
        ]
    );

    let single = "[{ name: p1 }, { name: p2 }, { name: d1 }, { name: d2 }]";
    assert_eq!(
        found(single, &split_prefill, "one_worker: true"),
        Vec::<String>::new()
    );

    let mut receipts = Receipts::default();
    let reached = receipts.issue("burst", 0, None, false, None, None);
    let dropped = receipts.issue("empty", 0, None, false, None, None);
    receipts.ingest([Receipt {
        worker: "p1".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 1,
        request_id: String::new(),
        x_request_id: Some(reached.clone()),
    }]);
    let seen_headerless = Seen {
        answers: BTreeMap::from([
            (
                "burst".to_string(),
                vec![Answer {
                    id: reached,
                    ..answer(503, None, 2)
                }],
            ),
            (
                "empty".to_string(),
                vec![Answer {
                    id: dropped,
                    ..answer(503, None, 2)
                }],
            ),
        ]),
        receipts,
        ..Seen::default()
    };
    assert_eq!(
        findings_among(
            PAIR,
            &seen_headerless,
            "  - answers: { of: burst, status: 503, one_worker: true }"
        ),
        [decode_off("no worker named 1")]
    );
    assert_eq!(
        findings_among(
            PAIR,
            &seen_headerless,
            "  - answers: { of: empty, status: 503, one_worker: true }"
        ),
        [
            "`empty`: one worker was to serve every answer (by worker: no worker named 1)",
            "`empty`: one prefill worker was to receive every request (by prefill worker: p1 0, p2 0, none 1)"
        ]
    );
}

#[test]
fn an_answer_that_names_a_prefill_worker_is_read_by_its_header_alone() {
    use crate::receipts::Receipts;

    let found = |named: &[&str], id: Option<&str>, rule: &str| {
        let mut receipts = Receipts::default();
        let burst = (0..)
            .zip(named)
            .map(|(number, worker)| Answer {
                id: receipts.issue("burst", number, None, false, id, None),
                ..answer(404, Some(*worker), 2)
            })
            .collect();
        receipts.ingest([]);
        findings_among(
            PAIR,
            &Seen {
                receipts,
                ..seen_of(burst)
            },
            &format!("  - answers: {{ of: burst, status: 404, {rule} }}"),
        )
    };
    assert_eq!(
        found(&["p1", "p1"], None, "worker: { p1: 0 }"),
        [
            "`burst`: `p1` received the request of 2 of the 2 answers, where the cell expects 0 \
          (by prefill worker: p1 2, p2 0, none 0)"
        ]
    );
    let held = "worker: { p1: 2, p2: 1, d1: 0 }, in_turn: true";
    assert_eq!(found(&["p1", "p2", "p1"], None, held), Vec::<String>::new());
    assert_eq!(
        found(&["p1", "p1", "p2"], None, "in_turn: true"),
        ["`burst`: the workers did not serve in turn from answer 2"]
    );
    let both = "worker: { p1: 1, p2: 1 }, in_turn: true";
    assert_eq!(
        found(&["p1", "p2"], Some("same"), both),
        Vec::<String>::new()
    );
    assert_eq!(
        found(&["p1", "p1"], Some("same"), "one_worker: true"),
        Vec::<String>::new()
    );
    assert_eq!(
        found(&["p1", "p2"], None, "one_worker: true"),
        ["`burst`: one worker was to serve every answer (by worker: p1 1, p2 1)"]
    );
}

#[test]
fn a_prefill_receipt_that_matches_no_request_leaves_a_pairs_prefill_side_unread() {
    use crate::receipts::{Receipt, Receipts};

    let found = |rule: &str, named: &str, received: &[&str]| {
        let mut receipts = Receipts::default();
        let id = receipts.issue("burst", 0, None, false, None, None);
        let records = (1..).zip(received).map(|(arrived, worker)| Receipt {
            worker: (*worker).to_string(),
            role: None,
            seq: arrived,
            arrived_unix_ns: arrived,
            request_id: String::new(),
            x_request_id: None,
        });
        receipts.ingest(records);
        let burst = vec![Answer {
            id,
            ..answer(200, Some(named), 2)
        }];
        findings_among(
            PAIR,
            &Seen {
                receipts,
                ..seen_of(burst)
            },
            &format!("  - answers: {{ of: burst, status: 200, {rule} }}"),
        )
    };
    let unread = |word: &str| {
        vec![format!(
            "`burst`: answer 1 (id `e2e-1-burst`) has no receipts while a receipt of `p1` matches \
             no request (x-request-id None, id \"\"), so `{word}` cannot tell its prefill \
             receipts apart"
        )]
    };
    let lost = ["p1", "d1"];
    assert_eq!(found("worker: { p1: 0 }", "d1", &lost), unread("worker"));
    assert_eq!(found("worker: { p2: 0 }", "d1", &lost), unread("worker"));
    assert_eq!(found("one_worker: true", "d1", &lost), unread("one_worker"));
    assert_eq!(found("in_turn: true", "d1", &lost), unread("in_turn"));
    let none = Vec::<String>::new();
    assert_eq!(found("worker: { p1: 0 }", "d1", &["d1"]), none);
    assert_eq!(found("worker: { p1: 1 }", "p1", &lost), none);
    assert_eq!(found("one_worker: true", "p1", &lost), none);

    // Shared receipts from a status-only warm-up do not fail other sends or 429 refusals.
    let rec = |worker: &str, seq: u64, hdr: Option<&str>| Receipt {
        worker: worker.to_string(),
        role: None,
        seq,
        arrived_unix_ns: seq * 10,
        request_id: String::new(),
        x_request_id: hdr.map(str::to_string),
    };
    let mut shared = Receipts::default();
    shared.issue("warm", 0, None, false, Some("warm"), None);
    shared.issue("warm", 1, None, false, Some("warm"), None);
    let t1 = shared.issue("trial", 0, None, false, None, None);
    let t2 = shared.issue("trial", 1, None, false, None, None);
    let refused = shared.issue("refused", 0, None, false, None, None);
    shared.ingest([
        rec("p1", 1, Some("warm")),
        rec("d1", 2, Some("warm")),
        rec("p2", 3, Some("warm")),
        rec("d2", 4, Some("warm")),
        rec("p1", 5, Some(&t1)),
        rec("d1", 6, Some(&t1)),
        rec("p2", 7, Some(&t2)),
        rec("d2", 8, Some(&t2)),
    ]);
    let seen_shared = Seen {
        answers: BTreeMap::from([
            (
                "trial".to_string(),
                vec![
                    Answer {
                        id: t1,
                        ..answer(200, Some("d1"), 2)
                    },
                    Answer {
                        id: t2,
                        ..answer(200, Some("d2"), 2)
                    },
                ],
            ),
            (
                "refused".to_string(),
                vec![Answer {
                    id: refused,
                    ..answer(429, None, 1)
                }],
            ),
        ]),
        receipts: shared,
        ..Seen::default()
    };
    assert_eq!(
        findings_among(
            PAIR,
            &seen_shared,
            "  - answers: { of: trial, status: 200, worker: { p1: 1, p2: 1 }, in_turn: true }\n  \
             - answers: { of: refused, status: 429, worker: { p1: 0 } }"
        ),
        none
    );

    // Unowned prefill receipts from warm-up do not fail a send whose answers have their own.
    let mut warm_unowned = Receipts::default();
    warm_unowned.issue("warm", 0, None, false, None, None);
    let w1 = warm_unowned.issue("trial", 0, None, false, None, None);
    let w2 = warm_unowned.issue("trial", 1, None, false, None, None);
    warm_unowned.ingest([
        rec("p1", 1, None),
        rec("d1", 2, None),
        rec("p1", 3, Some(&w1)),
        rec("d1", 4, Some(&w1)),
        rec("p2", 5, Some(&w2)),
        rec("d2", 6, Some(&w2)),
    ]);
    let seen_unowned = Seen {
        answers: BTreeMap::from([(
            "trial".to_string(),
            vec![
                Answer {
                    id: w1,
                    ..answer(200, Some("d1"), 2)
                },
                Answer {
                    id: w2,
                    ..answer(200, Some("d2"), 2)
                },
            ],
        )]),
        receipts: warm_unowned,
        ..Seen::default()
    };
    assert_eq!(
        findings_among(
            PAIR,
            &seen_unowned,
            "  - answers: { of: trial, status: 200, worker: { p1: 1, p2: 1 }, in_turn: true }"
        ),
        none
    );
}

#[test]
fn a_pairs_prefill_side_is_not_read_from_an_ambiguous_request_id() {
    use crate::receipts::{Receipt, Receipts};

    // Each request's send and ID, and each receipt's worker, header ID and gRPC wire ID.
    let found = |rule: &str, sent: &[(&str, &str)], received: &[(&str, Option<&str>, &str)]| {
        let mut receipts = Receipts::default();
        for (number, (send, id)) in (0..).zip(sent) {
            receipts.issue(send, number, None, false, Some(id), None);
        }
        let records = (1..)
            .zip(received)
            .map(|(arrived, (worker, header, wire))| Receipt {
                worker: (*worker).to_string(),
                role: None,
                seq: arrived,
                arrived_unix_ns: arrived,
                request_id: (*wire).to_string(),
                x_request_id: header.map(str::to_string),
            });
        receipts.ingest(records);
        let burst = sent
            .iter()
            .filter(|(send, _)| *send == "burst")
            .map(|(_, id)| Answer {
                id: (*id).to_string(),
                ..answer(200, Some("d1"), 2)
            })
            .collect();
        findings_among(
            PAIR,
            &Seen {
                receipts,
                ..seen_of(burst)
            },
            &format!("  - answers: {{ of: burst, status: 200, {rule} }}"),
        )
    };
    let unread = |word: &str, id: &str, why: &str| {
        vec![format!(
            "`burst`: answer 1 has an ambiguous request id, so `{word}` cannot tell its prefill \
             receipts apart (id `{id}`: {why})"
        )]
    };
    // A gRPC request of two prompts: the receipt of its first prompt matches the other
    // request too and is set aside, which leaves it the one receipt of its second prompt.
    let first = "job-p0-01945a2b-1234-7def-89ab-cdef01234567";
    let second = "job-p1-01945a2b-1234-7def-89ab-cdef01234567";
    let sent = [("burst", "job"), ("other", "job-p0")];
    let received = [("p1", None, first), ("p2", None, second)];
    let why = format!("receipt `{first}` matches multiple requests (job, job-p0)");
    assert_eq!(
        found("in_turn: true", &sent, &received),
        unread("in_turn", "job", &why)
    );
    assert_eq!(
        found("one_worker: true", &sent, &received),
        unread("one_worker", "job", &why)
    );
    assert_eq!(
        found("one_worker: true, in_turn: true", &sent, &received),
        unread("one_worker", "job", &why)
    );
    assert_eq!(
        found("worker: { p1: 0, p2: 1 }", &sent, &received),
        unread("worker", "job", &why)
    );
    assert_eq!(
        found("worker: { p2: 1 }, one_worker: true", &sent, &received),
        unread("worker", "job", &why)
    );
    assert_eq!(
        found("worker: { p2: 1 }, in_turn: true", &sent, &received),
        unread("worker", "job", &why)
    );
    assert_eq!(
        found("worker: { d1: 1 }", &sent, &received),
        Vec::<String>::new()
    );
    // Two requests of one ID, whose prefill workers p1 and p2 served in turn.
    let same = Some("same");
    assert_eq!(
        found(
            "in_turn: true",
            &[("burst", "same"), ("burst", "same")],
            &[
                ("p1", same, ""),
                ("d1", same, ""),
                ("p2", same, ""),
                ("d1", same, "")
            ]
        ),
        unread(
            "in_turn",
            "same",
            "request id `same` is shared by 2 requests (same, same)"
        )
    );
}

#[test]
fn in_turn_false_reads_a_pairs_decode_workers_alone() {
    let found = |served: &[(&[&str], &str)]| {
        findings_among(
            PAIR,
            &seen_of_pair(served),
            "  - answers: { of: burst, status: 200, in_turn: false }",
        )
    };
    let (p1, p2): (&[&str], &[&str]) = (&["p1"], &["p2"]);
    assert_eq!(
        found(&[(p1, "d1"), (p1, "d2"), (p2, "d1"), (p2, "d2")]),
        ["`burst`: the workers served in turn, where the cell expects the turns broken"]
    );
    assert_eq!(
        found(&[(p1, "d1"), (p2, "d1"), (p1, "d2"), (p2, "d2")]),
        Vec::<String>::new()
    );
}

#[test]
fn an_entry_of_one_status_holds_its_rules_of_those_answers_alone() {
    let refusals = "{ 429: 2 }, only: 429, code: rate_limited, headers: { retry-after: \"7\" }";
    let held = findings(&format!(
        "  - answers: {{ of: burst, status: {refusals}, took_ms: {{ max: 5 }} }}"
    ));
    assert!(held.is_empty(), "{held:?}");
    let whole = beside_status("code: rate_limited");
    assert_eq!(whole.len(), 1, "{whole:?}");
    let short = findings("  - answers: { of: burst, status: { 429: 3 }, only: 429 }");
    assert_eq!(
        short,
        ["`burst`: 2 of 2 answers carry status 429, where the cell expects 3"]
    );
}

#[test]
fn an_entry_of_one_status_fails_where_no_answer_carries_it() {
    let none = findings("  - answers: { of: burst, status: 503, only: 503, code: busy }");
    assert_eq!(
        none,
        ["`burst`: no answer carries status 503, which the entry reads alone"]
    );
}

#[test]
fn attempts_catches_a_lost_and_a_duplicate_request_whose_counts_cancel_out() {
    use crate::receipts::{Receipt, Receipts};

    let mut receipts = Receipts::default();
    let lost_id = receipts.issue("burst", 0, None, false, None, None);
    let dup_id = receipts.issue("burst", 1, None, false, None, None);
    receipts.ingest([
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some(dup_id.clone()),
        },
        Receipt {
            worker: "b".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some(dup_id.clone()),
        },
    ]);
    let mut a1 = answer(200, Some("a"), 2);
    a1.id = lost_id.clone();
    let mut a2 = answer(200, Some("b"), 2);
    a2.id = dup_id.clone();
    let seen = Seen {
        answers: BTreeMap::from([("burst".to_string(), vec![a1, a2])]),
        received: BTreeMap::from([("a".to_string(), 1), ("b".to_string(), 1)]),
        receipts,
        ..Seen::default()
    };
    assert!(findings_of(
        &seen,
        "  - answers: { of: burst, status: 200 }\n  - received: { a: 1, b: 1 }"
    )
    .is_empty());
    let caught = findings_of(
        &seen,
        "  - answers: { of: burst, status: 200, attempts: 1 }",
    );
    assert_eq!(caught.len(), 1, "{caught:?}");
    assert!(
        caught[0].contains("2 of 2 answers did not reach a worker 1 time(s)")
            && caught[0].contains(&lost_id),
        "{caught:?}"
    );
}

#[test]
fn shared_echoed_id_does_not_merge_receipts_or_pass_attempts() {
    use crate::receipts::{Receipt, Receipts};

    let mut receipts = Receipts::default();
    let id_a = receipts.issue("burst", 0, None, false, None, None);
    let id_b = receipts.issue("burst", 1, None, false, None, None);
    receipts.rebind("burst", 0, "shared");
    receipts.rebind("burst", 1, "shared");
    receipts.ingest([
        Receipt {
            worker: "a".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some(id_a),
        },
        Receipt {
            worker: "b".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some(id_b),
        },
    ]);

    let mut a1 = answer(200, Some("a"), 2);
    a1.id = receipts.sent[0].id.clone();
    let mut a2 = answer(200, Some("b"), 2);
    a2.id = receipts.sent[1].id.clone();
    let seen = Seen {
        answers: BTreeMap::from([("burst".to_string(), vec![a1, a2])]),
        received: BTreeMap::from([("a".to_string(), 1), ("b".to_string(), 1)]),
        receipts,
        ..Seen::default()
    };

    for want in [2, 1, 0] {
        let caught = findings_of(
            &seen,
            &format!("  - answers: {{ of: burst, status: 200, attempts: {want} }}"),
        );
        assert_eq!(caught.len(), 1, "attempts={want}: {caught:?}");
        assert!(
            caught[0].contains("ambiguous") && caught[0].contains("shared"),
            "attempts={want}: {caught:?}"
        );
    }
    assert_ne!(seen.receipts.sent[0].id, seen.receipts.sent[1].id);
    assert_eq!(seen.receipts.attempts(&seen.receipts.sent[0].id), 1);
    assert_eq!(seen.receipts.attempts(&seen.receipts.sent[1].id), 1);
}

#[test]
fn attempts_fails_when_an_unowned_receipt_could_belong_to_a_zero_receipt_answer() {
    use crate::receipts::{Receipt, Receipts};

    let mut receipts = Receipts::default();
    let id1 = receipts.issue("burst", 0, None, false, None, None);
    let id2 = receipts.issue("burst", 1, None, false, None, None);
    receipts.ingest([
        Receipt {
            worker: "p1".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: None,
        },
        Receipt {
            worker: "d1".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: None,
        },
    ]);
    let seen = Seen {
        answers: BTreeMap::from([(
            "burst".to_string(),
            vec![
                Answer {
                    id: id1.clone(),
                    ..answer(200, Some("d1"), 2)
                },
                Answer {
                    id: id2,
                    ..answer(200, Some("d1"), 2)
                },
            ],
        )]),
        receipts,
        ..Seen::default()
    };
    let expected = vec![format!(
        "`burst`: answer 1 (id `{id1}`) has no receipts while a receipt of `p1` matches no \
         request (x-request-id None, id \"\"), so `attempts` cannot tell its receipts apart"
    )];
    assert_eq!(
        findings_of(
            &seen,
            "  - answers: { of: burst, status: 200, attempts: 0 }"
        ),
        expected
    );
    assert_eq!(
        findings_of(
            &seen,
            "  - answers: { of: burst, status: 200, attempts: { max: 1 } }"
        ),
        expected
    );

    // Unowned receipts of another send do not fail a send whose answers have their own.
    let mut mixed = Receipts::default();
    let _warm = mixed.issue("warm", 0, None, false, None, None);
    let t1 = mixed.issue("trial", 0, None, false, None, None);
    let t2 = mixed.issue("trial", 1, None, false, None, None);
    mixed.ingest([
        Receipt {
            worker: "p1".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: None,
        },
        Receipt {
            worker: "p1".to_string(),
            role: None,
            seq: 2,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some(t1.clone()),
        },
        Receipt {
            worker: "d1".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 210,
            request_id: String::new(),
            x_request_id: Some(t1.clone()),
        },
        Receipt {
            worker: "p2".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 300,
            request_id: String::new(),
            x_request_id: Some(t2.clone()),
        },
        Receipt {
            worker: "d2".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 310,
            request_id: String::new(),
            x_request_id: Some(t2.clone()),
        },
    ]);
    let seen_mixed = Seen {
        answers: BTreeMap::from([(
            "trial".to_string(),
            vec![
                Answer {
                    id: t1,
                    ..answer(200, Some("d1"), 2)
                },
                Answer {
                    id: t2,
                    ..answer(200, Some("d2"), 2)
                },
            ],
        )]),
        receipts: mixed,
        ..Seen::default()
    };
    assert_eq!(
        findings_among(
            PAIR,
            &seen_mixed,
            "  - answers: { of: trial, status: 200, attempts: 2 }"
        ),
        Vec::<String>::new()
    );

    // Shared receipts from another send are not unowned, even for a zero-attempt refusal.
    let mut shared = Receipts::default();
    shared.issue("warm", 0, None, false, Some("warm"), None);
    shared.issue("warm", 1, None, false, Some("warm"), None);
    let refused_id = shared.issue("refused", 0, None, false, None, None);
    shared.ingest([
        Receipt {
            worker: "p1".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 100,
            request_id: String::new(),
            x_request_id: Some("warm".to_string()),
        },
        Receipt {
            worker: "p2".to_string(),
            role: None,
            seq: 1,
            arrived_unix_ns: 200,
            request_id: String::new(),
            x_request_id: Some("warm".to_string()),
        },
    ]);
    let seen_shared = Seen {
        answers: BTreeMap::from([(
            "refused".to_string(),
            vec![Answer {
                id: refused_id,
                ..answer(429, None, 1)
            }],
        )]),
        receipts: shared,
        ..Seen::default()
    };
    assert_eq!(
        findings_of(
            &seen_shared,
            "  - answers: { of: refused, status: 429, attempts: 0 }"
        ),
        Vec::<String>::new()
    );
}

#[test]
fn attempts_and_in_turn_fail_on_ambiguity_when_an_empty_grpc_rid_batch_collides() {
    use crate::receipts::{Receipt, Receipts};

    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    let u3 = "01945a2b-1234-7def-89ab-cdef01234569";
    let u4 = "01945a2b-1234-7def-89ab-cdef0123456a";
    let u5 = "01945a2b-1234-7def-89ab-cdef0123456b";

    let mut receipts = Receipts::default();
    let batch = receipts.issue("batch", 0, None, false, None, Some(""));
    let claim0 = receipts.issue("claim", 0, None, false, Some("-p0"), None);
    let claim1 = receipts.issue("claim", 1, None, false, Some("-p1"), None);
    let trial = receipts.issue("trial", 0, None, false, None, None);
    let mk = |worker: &str, seq: u64, wire: String| Receipt {
        worker: worker.to_string(),
        role: None,
        seq,
        arrived_unix_ns: seq * 10,
        request_id: wire,
        x_request_id: None,
    };
    receipts.ingest([
        mk("p1", 1, format!("-p0-{u1}")),
        mk("d1", 2, format!("-p0-{u1}")),
        mk("p2", 3, format!("-p1-{u2}")),
        mk("d1", 4, format!("-p1-{u2}")),
        mk("p2", 5, format!("-p0-{u3}")),
        mk("d2", 6, format!("-p0-{u3}")),
        mk("p1", 7, format!("-p1-{u4}")),
        mk("d2", 8, format!("-p1-{u4}")),
        mk("p1", 9, format!("{trial}-{u5}")),
        mk("d1", 10, format!("{trial}-{u5}")),
    ]);
    let seen = Seen {
        answers: BTreeMap::from([
            (
                "batch".to_string(),
                vec![Answer {
                    id: batch.clone(),
                    ..answer(200, Some("d1"), 2)
                }],
            ),
            (
                "claim".to_string(),
                vec![
                    Answer {
                        id: claim0,
                        ..answer(200, Some("d1"), 2)
                    },
                    Answer {
                        id: claim1,
                        ..answer(200, Some("d2"), 2)
                    },
                ],
            ),
            (
                "trial".to_string(),
                vec![Answer {
                    id: trial,
                    ..answer(200, Some("d1"), 2)
                }],
            ),
        ]),
        receipts,
        ..Seen::default()
    };

    let on_batch = findings_among(
        PAIR,
        &seen,
        "  - answers: { of: batch, status: 200, attempts: 0 }",
    );
    assert_eq!(on_batch.len(), 1, "{on_batch:?}");
    assert!(
        on_batch[0].contains("ambiguous request id") && on_batch[0].contains(&batch),
        "{on_batch:?}"
    );

    let on_claim = findings_among(
        PAIR,
        &seen,
        "  - answers: { of: claim, status: 200, attempts: 2 }",
    );
    assert_eq!(on_claim.len(), 1, "{on_claim:?}");
    assert!(
        on_claim[0].contains("ambiguous request id") && on_claim[0].contains("-p0"),
        "{on_claim:?}"
    );

    let on_claim_turn = findings_among(
        PAIR,
        &seen,
        "  - answers: { of: claim, status: 200, in_turn: true }",
    );
    assert_eq!(on_claim_turn.len(), 1, "{on_claim_turn:?}");
    assert!(
        on_claim_turn[0].contains("ambiguous request id") && on_claim_turn[0].contains("-p0"),
        "{on_claim_turn:?}"
    );

    let on_batch_worker = findings_among(
        PAIR,
        &seen,
        "  - answers: { of: batch, status: 200, worker: { p1: 0 } }",
    );
    assert_eq!(on_batch_worker.len(), 1, "{on_batch_worker:?}");
    assert!(
        on_batch_worker[0].contains("ambiguous request id")
            && on_batch_worker[0].contains("`worker`")
            && on_batch_worker[0].contains(&batch),
        "{on_batch_worker:?}"
    );

    let on_claim_worker = findings_among(
        PAIR,
        &seen,
        "  - answers: { of: claim, status: 200, worker: { p1: 1, p2: 1 } }",
    );
    assert_eq!(on_claim_worker.len(), 1, "{on_claim_worker:?}");
    assert!(
        on_claim_worker[0].contains("ambiguous request id")
            && on_claim_worker[0].contains("`worker`")
            && on_claim_worker[0].contains("-p0"),
        "{on_claim_worker:?}"
    );

    let on_batch_one_worker = findings_among(
        PAIR,
        &seen,
        "  - answers: { of: batch, status: 200, one_worker: true }",
    );
    assert_eq!(on_batch_one_worker.len(), 1, "{on_batch_one_worker:?}");
    assert!(
        on_batch_one_worker[0].contains("ambiguous request id")
            && on_batch_one_worker[0].contains("`one_worker`")
            && on_batch_one_worker[0].contains(&batch),
        "{on_batch_one_worker:?}"
    );

    let on_claim_one_worker = findings_among(
        PAIR,
        &seen,
        "  - answers: { of: claim, status: 200, one_worker: true }",
    );
    assert_eq!(on_claim_one_worker.len(), 2, "{on_claim_one_worker:?}");
    assert_eq!(
        on_claim_one_worker[0],
        "`claim`: one worker was to serve every answer (by worker: d1 1, d2 1)"
    );
    assert!(
        on_claim_one_worker[1].contains("ambiguous request id")
            && on_claim_one_worker[1].contains("`one_worker`")
            && on_claim_one_worker[1].contains("-p0"),
        "{on_claim_one_worker:?}"
    );

    assert_eq!(
        findings_among(
            PAIR,
            &seen,
            "  - answers: { of: trial, status: 200, attempts: 2, worker: { p1: 1 }, one_worker: true, in_turn: true }"
        ),
        Vec::<String>::new()
    );
}

#[test]
fn regular_grpc_empty_rid_warmup_does_not_fail_unrelated_refusal_attempts() {
    use crate::receipts::{Receipt, Receipts};

    let mut receipts = Receipts::default();
    receipts.grpc = true;
    let _warm = receipts.issue("warm", 0, None, false, None, Some(""));
    let refused = receipts.issue("refused", 0, None, false, None, None);
    receipts.ingest([Receipt {
        worker: "w1".to_string(),
        role: None,
        seq: 1,
        arrived_unix_ns: 100,
        request_id: String::new(),
        x_request_id: None,
    }]);
    let seen = Seen {
        answers: BTreeMap::from([(
            "refused".to_string(),
            vec![Answer {
                id: refused,
                ..answer(429, None, 1)
            }],
        )]),
        receipts,
        ..Seen::default()
    };
    assert_eq!(
        findings_among(
            "[{ name: w1, wire: grpc }]",
            &seen,
            "  - answers: { of: refused, status: 429, attempts: 0 }"
        ),
        Vec::<String>::new()
    );
}

#[test]
fn a_metric_with_of_reads_the_named_program_or_each_gateway_alone() {
    let seen = Seen {
        gateways: vec!["g1".to_string(), "g2".to_string()],
        metrics: metrics::parse("smg_picks 2\nsmg_sheds 1\n"),
        metrics_of: BTreeMap::from([
            (
                "g2".to_string(),
                metrics::parse("smg_picks 1\nsmg_sheds 1\n"),
            ),
            ("lead".to_string(), metrics::parse("smg_sheds 2\n")),
        ]),
        ..Seen::default()
    };
    let held = findings_of(
        &seen,
        "
  - metric: { of: g1, name: smg_picks, is: 2 }
  - metric: { of: g2, name: smg_picks, is: 1 }
  - metric: { of: each, name: smg_sheds, is: 1 }
  - metric: { of: lead, name: smg_sheds, is: 2 }
",
    );
    assert_eq!(held, Vec::<String>::new());
    let wrong = findings_of(
        &seen,
        "
  - metric: { of: each, name: smg_picks, is: 2 }
  - metric: { of: gone, name: smg_picks, is: 1 }
",
    );
    assert_eq!(
        wrong,
        [
            "`g2`: smg_picks{} reads 1, where the cell expects 2",
            "`gone`: no metrics page was read",
        ]
    );
}

#[test]
fn ended_before_and_ended_after_compare_recorded_end_instants() {
    use std::time::Duration;
    let at = |status: u16, ms: u64| Answer {
        status,
        ended_at: Duration::from_millis(ms),
        ..Answer::default()
    };
    let seen = Seen {
        answers: BTreeMap::from([
            ("fast".to_string(), vec![at(200, 300)]),
            ("slow".to_string(), vec![at(200, 6300)]),
            ("mixed".to_string(), vec![at(429, 200), at(200, 6500)]),
        ]),
        open_ended: BTreeMap::from([
            (
                "done-open".to_string(),
                vec![Some(Duration::from_millis(6000))],
            ),
            ("still-open".to_string(), vec![None]),
            (
                "part-open".to_string(),
                vec![Some(Duration::from_millis(5000)), None],
            ),
        ]),
        ..Seen::default()
    };
    let held = findings_of(
        &seen,
        "
  - answers: { of: fast, status: 200, ended_before: done-open }
  - answers: { of: fast, status: 200, ended_before: still-open }
  - answers: { of: fast, status: 200, ended_before: part-open }
  - answers: { of: slow, status: 200, ended_after: done-open }
  - answers: { of: mixed, only: 429, status: 429, ended_before: { of: mixed, status: 200 } }
  - answers: { of: mixed, only: 200, status: 200, ended_after: { of: mixed, status: 429 } }
",
    );
    assert_eq!(held, Vec::<String>::new());

    let broken = findings_of(
        &seen,
        "
  - answers: { of: slow, status: 200, ended_before: done-open }
  - answers: { of: fast, status: 200, ended_after: done-open }
  - answers: { of: slow, status: 200, ended_after: still-open }
  - answers: { of: slow, status: 200, ended_after: part-open }
  - answers: { of: mixed, only: 200, status: 200, ended_before: { of: mixed, status: 429 } }
",
    );
    assert_eq!(broken.len(), 5, "{broken:?}");
    assert!(
        broken[0].contains("did not end before `done-open`"),
        "{broken:?}"
    );
    assert!(
        broken[1].contains("did not end after `done-open`"),
        "{broken:?}"
    );
    assert!(
        broken[2].contains("did not end after `still-open`"),
        "{broken:?}"
    );
    assert!(
        broken[3].contains("did not end after `part-open`"),
        "{broken:?}"
    );
    assert!(
        broken[4].contains("did not end before status 429 of `mixed`"),
        "{broken:?}"
    );
}

#[test]
fn header_less_seconds_since_reads_elapsed_time_from_a_mark() {
    use std::time::Duration;
    let mut refused = answer(429, None, 100);
    refused.ended_at = Duration::from_millis(6500);
    refused
        .headers
        .insert("retry-after".to_string(), "24".to_string());
    let seen = Seen {
        answers: BTreeMap::from([("over".to_string(), vec![refused])]),
        marks: BTreeMap::from([("start".to_string(), Duration::from_millis(1000))]),
        ..Seen::default()
    };
    let ok = findings_of(
        &seen,
        "  - answers: { of: over, status: 429, headers: { retry-after: { min: 30, max: 30, less_seconds_since: start } } }",
    );
    assert_eq!(ok, Vec::<String>::new());

    let low = findings_of(
        &seen,
        "  - answers: { of: over, status: 429, headers: { retry-after: { min: 31, max: 31, less_seconds_since: start } } }",
    );
    assert_eq!(low.len(), 1, "{low:?}");
    assert!(
        low[0].contains("it is at least 31 less the seconds since `start`"),
        "{low:?}"
    );

    let missing = findings_of(
        &seen,
        "  - answers: { of: over, status: 429, headers: { retry-after: { min: 30, less_seconds_since: gone } } }",
    );
    assert_eq!(missing, ["`over`: the mark `gone` did not run"]);

    let at_boundary = |hint: &str| {
        let mut answer = answer(429, None, 100);
        answer.ended_at = Duration::from_millis(5100);
        answer
            .headers
            .insert("retry-after".to_string(), hint.to_string());
        Seen {
            answers: BTreeMap::from([("over".to_string(), vec![answer])]),
            marks: BTreeMap::from([("start".to_string(), Duration::from_millis(1000))]),
            ..Seen::default()
        }
    };
    let paired = "
  - answers: { of: over, status: 429, headers: { retry-after: { min: 5, max: 5, less_seconds_since: start } } }
  - answers: { of: over, status: 429, headers: { retry-after: { min: 1 } } }
";
    assert_eq!(findings_of(&at_boundary("1"), paired), Vec::<String>::new());
    let zero = findings_of(&at_boundary("0"), paired);
    assert_eq!(zero.len(), 1, "{zero:?}");
    assert!(zero[0].contains("it is at least 1"), "{zero:?}");
}

#[test]
fn a_metric_reads_values_and_rises_between_marks_across_programs() {
    use std::time::Duration;
    let seen = Seen {
        gateways: vec!["g1".to_string(), "g2".to_string()],
        metrics: metrics::parse("smg_picks 5\n"),
        metrics_of: BTreeMap::from([
            ("g2".to_string(), metrics::parse("smg_picks 10\n")),
            ("lead".to_string(), metrics::parse("smg_sheds 3\n")),
        ]),
        marks: BTreeMap::from([
            ("m1".to_string(), Duration::from_millis(10)),
            ("paused".to_string(), Duration::from_millis(20)),
        ]),
        mark_metrics: BTreeMap::from([
            (
                "m1".to_string(),
                BTreeMap::from([
                    ("g1".to_string(), metrics::parse("smg_picks 2\n")),
                    ("g2".to_string(), metrics::parse("smg_picks 1\n")),
                    ("lead".to_string(), metrics::parse("smg_sheds 1\n")),
                ]),
            ),
            (
                "paused".to_string(),
                BTreeMap::from([
                    ("g1".to_string(), metrics::parse("smg_picks 3\n")),
                    ("g2".to_string(), metrics::parse("smg_picks 9\n")),
                ]),
            ),
        ]),
        ..Seen::default()
    };
    let held = findings_of(
        &seen,
        "
  - metric: { of: each, name: smg_picks, since: m1, until: paused, rose: { min: 1, max: 8 } }
  - metric: { of: g2, name: smg_picks, since: m1, until: paused, rose: 8 }
  - metric: { of: lead, name: smg_sheds, since: m1, rose: 2 }
  - metric: { name: smg_picks, until: paused, is: 3 }
  - metric: { name: smg_picks, since: m1, rose: 3 }
",
    );
    assert_eq!(held, Vec::<String>::new());

    let wrong = findings_of(
        &seen,
        "
  - metric: { of: each, name: smg_picks, since: paused, rose: 2 }
  - metric: { of: lead, name: smg_sheds, since: paused, rose: 1 }
  - metric: { of: each, name: smg_picks, since: gone, rose: 1 }
",
    );
    assert_eq!(
        wrong,
        [
            "`g2`: smg_picks{} rose by 1 since `paused`, where the cell expects 2",
            "`lead`: no metrics page was read at mark `paused`",
            "the mark `gone` did not run",
        ]
    );
}

#[test]
fn answers_stream_checks_completed_sse_answers_through_expect() {
    let mut sse = answer(200, Some("idle"), 5);
    sse.headers
        .insert("content-type".to_string(), "text/event-stream".to_string());
    sse.body = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n\
data: [DONE]\n\n"
        .to_string();
    let seen = seen_of(vec![sse]);
    let ok = findings_of(
        &seen,
        "  - answers: { of: burst, status: 200, stream: { events: 2, usage: true, done: true, error: false } }",
    );
    assert_eq!(ok, Vec::<String>::new());

    let bad = findings_of(
        &seen,
        "  - answers: { of: burst, status: 200, stream: { error: true } }",
    );
    assert_eq!(
        bad,
        ["`burst`: 1 of 1 answers break `answers.stream`; answer 1: carried no error event"]
    );
}

#[test]
fn answers_stream_strips_query_and_fragment_and_dispatches_messages_route() {
    let check_path = |path: &str, body: &str, rule: &str| {
        let mut sse = answer(200, Some("idle"), 5);
        sse.headers
            .insert("content-type".to_string(), "text/event-stream".to_string());
        sse.body = body.to_string();
        let seen = seen_of(vec![sse]);
        let cell: Cell = serde_yaml::from_str(&format!(
            "shows: A cell.\nworkers: [{{ name: idle }}]\n\
             script: [{{ send: {{ as: burst, path: '{path}', body: {{ stream: true }} }} }}]\n\
             expect:\n  - answers: {{ of: burst, status: 200, stream: {rule} }}\n"
        ))
        .unwrap();
        check(&cell, &seen, &|text| text.to_string())
    };

    let chat_body = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
    assert_eq!(
        check_path(
            "/v1/chat/completions?x=1#frag",
            chat_body,
            "{ events: 1, done: true, error: false }"
        ),
        Vec::<String>::new()
    );

    let msg_body = "\
event: message_start\ndata: {\"type\":\"message_start\"}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\"}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\"}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\"}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":2}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    assert_eq!(
        check_path(
            "/v1/messages",
            msg_body,
            "{ events: 5, done: true, usage: true, error: false }"
        ),
        Vec::<String>::new()
    );
    assert_eq!(
        check_path(
            "/v1/messages?x=1#top",
            msg_body,
            "{ events: 5, done: true, usage: true, error: false }"
        ),
        Vec::<String>::new()
    );
    let bad_msg = check_path(
        "/v1/messages?x=1",
        "data: {\"type\":\"message_stop\"}\n\n",
        "{ done: true }",
    );
    assert_eq!(bad_msg.len(), 1, "{bad_msg:?}");
}

#[test]
fn epd_in_turn_checks_encode_alternation_on_images_and_zero_encodes_on_text() {
    let epd_cell = "
shows: EPD turns.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: e2, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: p2, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
  - { name: d2, wire: grpc, role: decode }
script:
  - send: { as: text, count: 2 }
  - send:
      as: burst
      count: 6
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }
expect:
  - answers: { of: text, status: 200, in_turn: true }
  - answers: { of: burst, status: 200, in_turn: true }
";
    let cell = crate::cell::parse(epd_cell).unwrap();
    let run = |text_enc: [&[&str]; 2], img_enc: [&[&str]; 6]| -> Vec<String> {
        use crate::receipts::{Receipt, Receipts};

        let mut receipts = Receipts::default();
        let mut records = Vec::new();
        let mut seq = 0;
        let mut push_pair = |send: &str, number: u32, p: &str, d: &str, enc: &[&str]| {
            let id = receipts.issue(send, number, None, false, None, None);
            for w in [p, d] {
                seq += 1;
                records.push(Receipt {
                    worker: w.to_string(),
                    role: None,
                    seq,
                    arrived_unix_ns: seq,
                    request_id: id.clone(),
                    x_request_id: None,
                });
            }
            Answer {
                id,
                encodes: enc.iter().map(|s| (*s).to_string()).collect(),
                ..answer(200, Some(d), 2)
            }
        };
        let text = [("p1", "d1"), ("p2", "d2")]
            .into_iter()
            .zip(text_enc)
            .enumerate()
            .map(|(i, ((p, d), enc))| push_pair("text", i as u32, p, d, enc))
            .collect();
        let burst = [
            ("p1", "d1"),
            ("p2", "d2"),
            ("p1", "d1"),
            ("p2", "d2"),
            ("p1", "d1"),
            ("p2", "d2"),
        ]
        .into_iter()
        .zip(img_enc)
        .enumerate()
        .map(|(i, ((p, d), enc))| push_pair("burst", i as u32, p, d, enc))
        .collect();
        receipts.ingest(records);
        let seen = Seen {
            answers: BTreeMap::from([("text".to_string(), text), ("burst".to_string(), burst)]),
            receipts,
            ..Seen::default()
        };
        check(&cell, &seen, &|text| text.to_string())
    };

    let (e1, e2, none): (&[&str], &[&str], &[&str]) = (&["e1"], &["e2"], &[]);
    assert_eq!(
        run([none, none], [e1, e2, e1, e2, e1, e2]),
        Vec::<String>::new()
    );

    let consecutive = run([none, none], [e1, e1, e1, e2, e2, e2]);
    assert!(
        consecutive
            .iter()
            .any(|f| f.contains("encode workers did not serve in turn from answer 2")),
        "{consecutive:?}"
    );

    let missing = run([none, none], [e1, none, e1, e2, e1, e2]);
    assert!(
        missing
            .iter()
            .any(|f| f.contains("encode workers did not serve in turn from answer 2")),
        "{missing:?}"
    );

    let leaked_text = run([e1, none], [e1, e2, e1, e2, e1, e2]);
    assert!(
        leaked_text
            .iter()
            .any(|f| f.contains("`text`:") && f.contains("answer 1") && f.contains("encode")),
        "{leaked_text:?}"
    );
}

#[test]
fn epd_answers_worker_counts_encodes_per_send_and_ignores_refusal_parts() {
    use crate::receipts::{Receipt, Receipts};

    let cell = crate::cell::parse(
        "
shows: Per-send encode counts and assistant refusal handling.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: e2, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: prime
      count: 2
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }
  - send:
      as: replayed
      count: 2
      body:
        model: mock-model
        messages:
          - role: assistant
            content:
              - { type: refusal, refusal: \"declined\" }
          - role: user
            content: hello
expect:
  - answers: { of: prime, status: 200, worker: { e1: 1, e2: 1, d1: 2 }, in_turn: true }
  - answers: { of: replayed, status: 200, worker: { e1: 0, e2: 0, d1: 2 }, in_turn: true }
",
    )
    .unwrap();

    let run = |prime_enc: [&[&str]; 2], replayed_enc: [&[&str]; 2]| -> Vec<String> {
        let mut receipts = Receipts::default();
        let mut records = Vec::new();
        let mut seq = 0;
        let mut make = |send: &str, encs: [&[&str]; 2]| -> Vec<Answer> {
            encs.into_iter()
                .enumerate()
                .map(|(i, enc)| {
                    let id = receipts.issue(send, i as u32, None, false, None, None);
                    for w in ["p1", "d1"] {
                        seq += 1;
                        records.push(Receipt {
                            worker: w.to_string(),
                            role: None,
                            seq,
                            arrived_unix_ns: seq,
                            request_id: id.clone(),
                            x_request_id: None,
                        });
                    }
                    Answer {
                        id,
                        encodes: enc.iter().map(|s| (*s).to_string()).collect(),
                        ..answer(200, Some("d1"), 2)
                    }
                })
                .collect()
        };
        let prime = make("prime", prime_enc);
        let replayed = make("replayed", replayed_enc);
        receipts.ingest(records);
        let seen = Seen {
            answers: BTreeMap::from([
                ("prime".to_string(), prime),
                ("replayed".to_string(), replayed),
            ]),
            receipts,
            ..Seen::default()
        };
        check(&cell, &seen, &|text| text.to_string())
    };

    let (e1, e2, none): (&[&str], &[&str], &[&str]) = (&["e1"], &["e2"], &[]);
    assert_eq!(run([e1, e2], [none, none]), Vec::<String>::new());

    let wrong_split = run([e2, e2], [none, none]);
    assert!(
        wrong_split
            .iter()
            .any(|f| f.contains("`prime`: `e1` encoded 0")),
        "{wrong_split:?}"
    );
    assert!(
        wrong_split
            .iter()
            .any(|f| f.contains("`prime`: `e2` encoded 2")),
        "{wrong_split:?}"
    );

    let encoded_refusal = run([e1, e2], [e1, none]);
    assert!(
        encoded_refusal
            .iter()
            .any(|f| f.contains("`replayed`:") && f.contains("encode")),
        "{encoded_refusal:?}"
    );
}

#[test]
fn epd_answers_worker_counts_distinct_encoders_per_answer_without_in_turn() {
    let cell_with = |counts: &str| {
        crate::cell::parse(&format!(
            "
shows: Multi-image answers count each encoder once per answer.
workers:
  - {{ name: e1, wire: grpc, role: encode }}
  - {{ name: e2, wire: grpc, role: encode }}
  - {{ name: p1, wire: grpc, role: prefill }}
  - {{ name: d1, wire: grpc, role: decode }}
script:
  - send:
      as: multi
      count: 2
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - {{ type: image_url, image_url: {{ url: \"data:image/png;base64,AA==\" }} }}
              - {{ type: image_url, image_url: {{ url: \"data:image/png;base64,BB==\" }} }}
expect:
  - answers: {{ of: multi, status: 200, worker: {{ {counts}, d1: 2 }} }}
"
        ))
        .unwrap()
    };
    let seen = Seen {
        answers: BTreeMap::from([(
            "multi".to_string(),
            vec![
                Answer {
                    encodes: vec!["e1".into(), "e1".into()],
                    ..answer(200, Some("d1"), 2)
                },
                Answer {
                    encodes: vec!["e2".into(), "e2".into()],
                    ..answer(200, Some("d1"), 2)
                },
            ],
        )]),
        ..Seen::default()
    };
    assert_eq!(
        check(&cell_with("e1: 1, e2: 1"), &seen, &|t| t.to_string()),
        Vec::<String>::new()
    );
    let over = check(&cell_with("e1: 2, e2: 2"), &seen, &|t| t.to_string());
    assert!(
        over.iter().any(|f| f.contains("`multi`: `e1` encoded 1")),
        "{over:?}"
    );
    assert!(
        over.iter().any(|f| f.contains("`multi`: `e2` encoded 1")),
        "{over:?}"
    );
}

#[test]
fn calls_expectation_checks_method_counts_per_worker() {
    let seen = Seen {
        calls: BTreeMap::from([(
            "idle".to_string(),
            BTreeMap::from([
                ("get_tokenizer".to_string(), 1),
                ("get_model_info".to_string(), 2),
            ]),
        )]),
        ..Seen::default()
    };
    let held = findings_of(
        &seen,
        "
  - calls: { method: get_tokenizer, worker: { idle: 1 } }
  - calls: { method: get_model_info, worker: { idle: { min: 1 } } }
",
    );
    assert_eq!(held, Vec::<String>::new());

    let wrong = findings_among(
        "[{ name: idle }, { name: absent }]",
        &seen,
        "
  - calls: { method: get_tokenizer, worker: { idle: 0, absent: 0 } }
",
    );
    assert_eq!(
        wrong,
        [
            "`absent` gave no `get_tokenizer` call count",
            "`idle` counted 1 `get_tokenizer` call(s), where the cell expects 0",
        ]
    );
}
