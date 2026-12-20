use super::*;

/// An answer with a status, the worker that served it and how long it took.
fn answer(status: u16, worker: Option<&str>, took_ms: u64) -> Answer {
    Answer {
        status,
        worker: worker.map(str::to_string),
        took_ms,
        ..Answer::default()
    }
}

/// What a run saw: twenty answers of `burst`, eighteen by `idle` with 200
/// and two by `busy` with 429 and its envelope.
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

/// The findings of `seen()` against the entries of a cell file's `expect`
/// block.
fn findings(expect: &str) -> Vec<String> {
    findings_of(&seen(), expect)
}

/// The findings of `seen()` against one entry of `burst`: the statuses its
/// answers carry, which every entry states, and one more rule.
fn beside_status(rule: &str) -> Vec<String> {
    findings(&format!(
        "  - answers: {{ of: burst, status: {{ 200: 18, 429: 2 }}, {rule} }}"
    ))
}

/// The findings of what a run saw against the entries of a cell file's
/// `expect` block.
fn findings_of(seen: &Seen, expect: &str) -> Vec<String> {
    findings_among("[{ name: idle }]", seen, expect)
}

/// The findings of what a run saw, in a cell of `workers`, against the
/// entries of the cell file's `expect` block.
fn findings_among(workers: &str, seen: &Seen, expect: &str) -> Vec<String> {
    let cell: Cell = serde_yaml::from_str(&format!(
        "shows: A cell.\nworkers: {workers}\nscript: []\nexpect:\n{expect}"
    ))
    .unwrap_or_else(|error| panic!("{error:#}"));
    let fill = |text: &str| text.replace("${idle}", "http://w1");
    check(&cell, seen, &fill)
}

/// What a run saw of one send, `burst`, and nothing else.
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
    // Absent on the two answers that carry it; a range the value is outside of.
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
    // Three refusals that carry no routed-worker header.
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
    // Three refusals of the gateway itself: `busy` served none of them, as
    // the cell says, and the status that every entry states fails the cell.
    let refused = seen_of((0..3).map(|_| answer(503, None, 2)).collect());
    assert_eq!(
        findings_of(
            &refused,
            "  - answers: { of: burst, status: 200, worker: { busy: 0 } }"
        ),
        ["`burst`: 3 of 3 answers do not carry status 200; the first is answer 1: status 503 ()"]
    );
    // A send of which the gateway refuses a part: a worker's share is a
    // count of the answers that name it.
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
        // A header that is absent of an answer that never came is no pass.
        "  - answers: { of: burst, status: 200, headers: { retry-after: { present: false } } }",
        "  - answers: { of: burst, status: 200 }",
        "  - answers: { of: burst, status: { 200: { min: 1 } } }",
        "  - answers: { of: burst, status: 200, took_ms: { min: 1 } }",
    ] {
        assert_eq!(findings_of(&seen, expect), [did_not_come], "{expect}");
    }

    // A send that no entry reads, which no cell file holds: its lost
    // request is a finding all the same.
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
            "metric: { name: smg_worker_requests_total, is: 20, since: start }",
            "`metric.since`",
        ),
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

/// Answers served in turn repeat one round of distinct workers, from any
/// worker; a run of one worker, a broken round or an unnamed worker fails.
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
    // `a` serves twice before `b` and `c` have served once.
    assert_eq!(served(&[a, a, b, b, c, c]), broken(2));
    assert_eq!(served(&[a, b, c, a, c, b]), broken(5));
    assert_eq!(served(&[a, b, None, a, b, None]), broken(3));
    // `a` serves two rounds of one worker; the unnamed answer breaks them.
    assert_eq!(served(&[a, a, None]), broken(3));
    // Fewer answers than workers, or a worker of the cell that serves
    // none, is a round of the workers that served: their counts pin which.
    assert!(served(&[a, b]).is_empty());
    assert!(served(&[a, b, a, b]).is_empty());
    assert!(served(&[a, a, a]).is_empty());
    assert!(served(&[]).is_empty());
}

/// `in_turn: false` requires every answer to name a worker and the sequence
/// to break the turn order.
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

/// Two prefill and two decode workers.
const PAIR: &str = "[{ name: p1, role: prefill }, { name: p2, role: prefill }, \
                    { name: d1, role: decode }, { name: d2, role: decode }]";

/// What a run saw of `burst` on a pair: for each request the prefill workers
/// that received it and the decode worker that received and answered it.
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
    // The decode workers serve in turn, and each worker of both sides serves twice.
    let pairs = [(p1, "d1"), (p1, "d2"), (p2, "d1"), (p2, "d2")];
    assert_eq!(found(PAIR, &pairs), broken(2, "\"p1\""));
    let mirrored = [(p1, "d1"), (p2, "d2"), (p2, "d1"), (p1, "d2")];
    assert_eq!(found(PAIR, &mirrored), broken(3, "\"p2\""));
    // A request with no prefill receipt, or two, even two of one worker, has no turn.
    let lost = [(p1, "d1"), (&[][..], "d2"), (p1, "d1")];
    assert_eq!(found(PAIR, &lost), broken(2, ""));
    let twice = [(p1, "d1"), (&["p2", "p1"][..], "d2")];
    assert_eq!(found(PAIR, &twice), broken(2, "\"p2\", \"p1\""));
    let again = [(p1, "d1"), (&["p1", "p1"][..], "d2")];
    assert_eq!(found(PAIR, &again), broken(2, "\"p1\", \"p1\""));
    // One prefill worker that serves every request serves rounds of one.
    let alone = [(p1, "d1"), (p1, "d2"), (p1, "d1"), (p1, "d2")];
    assert_eq!(found(PAIR, &alone), Vec::<String>::new());
    // Each side is read alone: the decode workers out of turn are the answers' finding.
    let decode = [(p1, "d1"), (p2, "d1"), (p1, "d2"), (p2, "d2")];
    assert_eq!(
        found(PAIR, &decode),
        ["`burst`: the workers did not serve in turn from answer 2"]
    );
    // In a cell with no prefill worker the receipts are not read.
    let single = "[{ name: p1 }, { name: p2 }, { name: d1 }, { name: d2 }]";
    assert_eq!(found(single, &pairs), Vec::<String>::new());
}

#[test]
fn a_pairs_prefill_turns_are_not_read_from_an_ambiguous_request_id() {
    use crate::receipts::{Receipt, Receipts};

    // Each request's send and ID, and each receipt's worker, header ID and gRPC wire ID.
    let found = |sent: &[(&str, &str)], received: &[(&str, Option<&str>, &str)]| {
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
            "  - answers: { of: burst, status: 200, in_turn: true }",
        )
    };
    let unread = |id: &str, why: &str| {
        vec![format!(
            "`burst`: answer 1 has an ambiguous request id, so `in_turn` cannot tell its prefill \
             receipts apart (id `{id}`: {why})"
        )]
    };
    // A gRPC request of two prompts: the receipt of its first prompt matches the other
    // request too and is set aside, which leaves it the one receipt of its second prompt.
    let first = "job-p0-01945a2b-1234-7def-89ab-cdef01234567";
    let second = "job-p1-01945a2b-1234-7def-89ab-cdef01234567";
    assert_eq!(
        found(
            &[("burst", "job"), ("other", "job-p0")],
            &[("p1", None, first), ("p2", None, second)]
        ),
        unread(
            "job",
            &format!("receipt `{first}` matches multiple requests (job, job-p0)")
        )
    );
    // Two requests of one ID, whose prefill workers p1 and p2 served in turn.
    let same = Some("same");
    assert_eq!(
        found(
            &[("burst", "same"), ("burst", "same")],
            &[
                ("p1", same, ""),
                ("d1", same, ""),
                ("p2", same, ""),
                ("d1", same, "")
            ]
        ),
        unread(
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
    // The code, the header and the time hold of the two refusals, not of
    // the 18 answers served.
    let refusals = "{ 429: 2 }, only: 429, code: rate_limited, headers: { retry-after: \"7\" }";
    let held = findings(&format!(
        "  - answers: {{ of: burst, status: {refusals}, took_ms: {{ max: 5 }} }}"
    ));
    assert!(held.is_empty(), "{held:?}");
    // Read whole, the same rules break on the answers served.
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
    // Aggregate worker counts look balanced (1 each), yet attempts: 1 catches both.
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
    // Simulates `--request-id-headers x-correlation-id` with `x-correlation-id: shared`:
    // gateway echoes `shared` on both answers while forwarding each harness `x-request-id`.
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

    assert_eq!(
        findings_among(
            PAIR,
            &seen,
            "  - answers: { of: trial, status: 200, attempts: 2 }"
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

    // Broken orderings and an open request that has not ended.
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
    // 5500 ms since `start` -> 6 whole seconds -> min 30 becomes 24.
    let ok = findings_of(
        &seen,
        "  - answers: { of: over, status: 429, headers: { retry-after: { min: 30, max: 30, less_seconds_since: start } } }",
    );
    assert_eq!(ok, Vec::<String>::new());

    // With min 31 -> lowered to 25 -> 24 breaks it.
    let low = findings_of(
        &seen,
        "  - answers: { of: over, status: 429, headers: { retry-after: { min: 31, max: 31, less_seconds_since: start } } }",
    );
    assert_eq!(low.len(), 1, "{low:?}");
    assert!(
        low[0].contains("it is at least 31 less the seconds since `start`"),
        "{low:?}"
    );

    // A mark that never ran fails with its name.
    let missing = findings_of(
        &seen,
        "  - answers: { of: over, status: 429, headers: { retry-after: { min: 30, less_seconds_since: gone } } }",
    );
    assert_eq!(missing, ["`over`: the mark `gone` did not run"]);

    // At 4.1 s after `start`, min 5 lowers to 0; pairing with a separate min 1
    // entry rejects a zero Retry-After while accepting 1.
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
