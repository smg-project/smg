use std::collections::BTreeMap;

use serde_json::json;

use super::*;

const CELL: &str = r#"
shows: A sentence that says what the cell shows.
gateway:
  args: [--log-level, debug]
workers:
  - name: idle
  - name: busy
    args: [--engine, realistic]
script:
  - send: { as: backlog, to: busy, count: 6, prompt_tokens: 16000, open: true }
  - until:
      report_read: { worker: busy, running: 1, waiting: { min: 5 } }
      within_ms: 2000
  - wait: { ms: 5 }
  - send:
      as: burst
      count: 20
      at_once: true
      path: /v1/completions
      headers: { x-key: "key-${n}" }
      body: { model: mock-model, prompt: "to ${busy}" }
expect:
  - answers:
      of: burst
      status: { 200: 18, 429: { max: 2 } }
      code: rate_limited
      headers: { retry-after: { min: 1, max: 15 }, x-smg-preempted: "true" }
      worker: { idle: { min: 18 } }
      one_worker: true
      took_ms: { max: 500 }
  - received: { idle: 20 }
  - metric: { name: smg_worker_requests_total, labels: { worker: "${idle}" }, is: 20 }
"#;

const REPORT_READ: &str = "  - until:
      report_read: { worker: busy, running: 1, waiting: { min: 5 } }
      within_ms: 2000
";

const HELD: &str = "shows: A held send.
workers: [{ name: a }]
script:
  - send: { as: one, open: true, held: true }
  - until:
      metric: { name: smg_policy_admission_requests_total, labels: { result: held }, is: 1 }
expect:
  - metric: { name: smg_policy_admission_requests_total, labels: { result: held }, is: 1 }
";

fn edited(from: &str, to: &str) -> String {
    assert!(CELL.contains(from), "the cell file holds no `{from}`");
    CELL.replacen(from, to, 1)
}

fn refusal(text: &str) -> String {
    format!("{:#}", parse(text).expect_err("the cell file is refused"))
}

#[test]
fn a_cell_file_reads_into_its_words() {
    let cell = parse(CELL).unwrap();
    assert_eq!(cell.gateway.args, ["--log-level", "debug"]);
    assert_eq!(cell.workers[1].args, ["--engine", "realistic"]);
    assert_eq!(
        cell.script[0],
        Step::Send(SendStep {
            name: "backlog".to_string(),
            to: Some("busy".to_string()),
            count: 6,
            at_once: AtOnce::Together(false),
            open: true,
            held: false,
            path: None,
            method: SendMethod::Post,
            headers: BTreeMap::new(),
            prompt_tokens: Some(16000),
            body: None,
            via: None,
            cancel: None,
            ends: None,
        })
    );
    assert_eq!(
        cell.script[1],
        Step::Until(Until {
            condition: Condition::ReportRead(ReportRead::Worker(LoadRead {
                of: None,
                worker: "busy".to_string(),
                running: Some(Bound::exactly(1)),
                waiting: Some(Bound {
                    min: Some(5),
                    max: None
                }),
            })),
            within_ms: 2000,
        })
    );
    assert_eq!(cell.script[2], Step::Wait(Wait { ms: 5 }));
    let stated = edited(
        "- wait: { ms: 5 }",
        "- state_load: { worker: busy, load: { num_waiting_reqs: 8 } }",
    );
    let stated = parse(&stated).unwrap();
    let Step::StateLoad(state) = &stated.script[2] else {
        panic!("the third step states a load");
    };
    assert_eq!(state.worker, "busy");
    assert_eq!(state.load["num_waiting_reqs"], 8);
    let Step::Send(burst) = &cell.script[3] else {
        panic!("the fourth step is a send");
    };
    assert!(burst.at_once.together() && !burst.open);
    assert_eq!(burst.path.as_deref(), Some("/v1/completions"));
    assert_eq!(burst.headers["x-key"], "key-${n}");
    assert_eq!(
        burst.body,
        Some(json!({ "model": "mock-model", "prompt": "to ${busy}" }))
    );
    let Expectation::Answers(answers) = &cell.expect[0].expectation else {
        panic!("the first expectation is of answers");
    };
    assert_eq!(
        answers.status,
        Statuses::Counted(BTreeMap::from([
            (200, Bound::exactly(18)),
            (
                429,
                Bound {
                    min: None,
                    max: Some(2)
                }
            ),
        ]))
    );
    assert_eq!(answers.code.as_deref(), Some("rate_limited"));
    assert_eq!(
        answers.headers["retry-after"],
        HeaderRule::Loose(LooseHeader {
            present: None,
            min: Some(1.0),
            max: Some(15.0),
            less_seconds_since: None,
        })
    );
    assert_eq!(
        answers.headers["x-smg-preempted"],
        HeaderRule::Is("true".to_string())
    );
    assert!(answers.one_worker);
    let Expectation::Received(received) = &cell.expect[1].expectation else {
        panic!("the second expectation is of worker counts");
    };
    assert!(received.since.is_none() && received.until.is_none());
    assert_eq!(
        received.counts,
        BTreeMap::from([("idle".to_string(), Bound::exactly(20))])
    );
    let Expectation::Metric(metric) = &cell.expect[2].expectation else {
        panic!("the third expectation is of a metric");
    };
    assert_eq!(metric.labels["worker"], "${idle}");
    assert_eq!(
        (metric.is, metric.min, metric.max),
        (Some(20.0), None, None)
    );
}

#[test]
fn what_a_send_leaves_unwritten_has_its_default() {
    let text = "
shows: The smallest cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    let cell = parse(text).unwrap();
    assert_eq!(cell.gateway, Gateway::default());
    assert!(cell.workers[0].args.is_empty());
    let Step::Send(send) = &cell.script[0] else {
        panic!("the step is a send");
    };
    assert_eq!(
        (send.count, send.at_once, send.open),
        (1, AtOnce::Together(false), false)
    );
    assert_eq!(
        (&send.to, &send.path, &send.body, send.prompt_tokens),
        (&None, &None, &None, None)
    );
    let Expectation::Answers(answers) = &cell.expect[0].expectation else {
        panic!("the expectation is of answers");
    };
    assert_eq!(answers.status, Statuses::Every(200));

    let written = parse(&text.replace("as: one }", "as: one, body: null }")).unwrap();
    let Step::Send(send) = &written.script[0] else {
        panic!("the step is a send");
    };
    assert_eq!(send.body, Some(Value::Null));
}

#[test]
fn a_word_the_file_format_does_not_have_is_refused_by_name() {
    for (from, to, named) in [
        ("count: 6", "cuont: 6", "cuont"),
        ("shows:", "show:", "show"),
        ("within_ms: 2000", "within: 2000", "within"),
        ("one_worker: true", "same_worker: true", "same_worker"),
        ("- wait: { ms: 5 }", "- sleep: { ms: 5 }", "sleep"),
        ("- received: { idle: 20 }", "- sent: { idle: 20 }", "sent"),
        (
            "waiting: { min: 5 }",
            "waiting: { least: 5 }",
            "a count, or a map of `min` and `max`",
        ),
        (
            "x-smg-preempted: \"true\"",
            "x-smg-preempted: true",
            "a header's value in quotes",
        ),
    ] {
        let refusal = refusal(&edited(from, to));
        assert!(refusal.contains(named), "{to}: {refusal}");
    }
}

#[test]
fn a_wait_on_gateway_reads_reads_as_report_read() {
    let old = parse(&edited("report_read:", "gateway_reads:")).unwrap();
    assert_eq!(old.script, parse(CELL).unwrap().script);
    let both = edited(
        "report_read: { worker: busy, running: 1, waiting: { min: 5 } }",
        "report_read: { worker: busy, running: 1 }\n      gateway_reads: { worker: busy, running: 1 }",
    );
    assert!(refusal(&both).contains("report_read"), "{}", refusal(&both));
}

#[test]
fn steps_conditions_and_expectations_require_one_kind_with_a_value() {
    let step = "- wait: { ms: 5 }";
    let entry = "- received: { idle: 20 }";
    for (from, to, said) in [
        (
            step,
            "- { wait: { ms: 5 }, send: { as: two } }",
            "a step is one of `send`, `wait`, `until`, `state_load`, ",
        ),
        (step, "- {}", "a step is one of"),
        (step, "- wait: null", "a step is one of"),
        (
            step,
            "- { wait: { ms: 5 }, mark: null }",
            "a step is one of",
        ),
        (step, "- { mark: null, join: ~ }", "a step is one of"),
        (
            step,
            "- until: { gateway_reads: ~ }",
            "`until` waits for one of",
        ),
        (
            step,
            "- until: { leader: ~, metric: { name: jobs, is: 1 } }",
            "`until` waits for one of",
        ),
        (entry, "- received: ~", "an expectation is one of"),
        (
            entry,
            "- { received: { idle: 20 }, peak: null }",
            "an expectation is one of",
        ),
        (
            entry,
            "- {}",
            "an expectation is one of `answers`, `received`, `calls`, `peak` and `metric`",
        ),
    ] {
        let refusal = refusal(&edited(from, to));
        assert!(refusal.contains(said), "{to}: {refusal}");
    }
}

#[test]
fn a_name_that_nothing_defines_is_refused_where_it_stands() {
    for (from, to, said) in [
        (
            "to: busy",
            "to: gone",
            "step 1 of the script: no worker is named `gone`",
        ),
        (
            "report_read: { worker: busy,",
            "report_read: { worker: gone,",
            "step 2 of the script: no worker is named `gone`",
        ),
        (
            "- wait: { ms: 5 }",
            "- state_load: { worker: gone, load: { num_waiting_reqs: 8 } }",
            "step 3 of the script: no worker is named `gone`",
        ),
        (
            "of: burst",
            "of: gone",
            "entry 1 of the expected answers: no send is named `gone`",
        ),
        (
            "of: burst",
            "of: backlog",
            "the send `backlog` stays open, and no answer of it is read",
        ),
        (
            "worker: { idle: { min: 18 } }",
            "worker: { gone: 1 }",
            "no worker is named `gone`",
        ),
        (
            "- received: { idle: 20 }",
            "- received: { gone: 20 }",
            "no worker is named `gone`",
        ),
        (
            "prompt: \"to ${busy}\"",
            "prompt: \"to ${gone}\"",
            "the placeholder `${gone}`",
        ),
        ("key-${n}", "key-${gone}", "the placeholder `${gone}`"),
        (
            "worker: \"${idle}\" }, is: 20",
            "worker: \"${n}\" }, is: 20",
            "the placeholder `${n}`",
        ),
    ] {
        let refusal = refusal(&edited(from, to));
        assert!(refusal.contains(said), "{to}: {refusal}");
    }
}

#[test]
fn a_cell_that_cannot_mean_what_it_says_is_refused() {
    for (from, to, said) in [
        (
            "shows: A sentence that says what the cell shows.",
            "shows: \" \"",
            "`shows` says nothing",
        ),
        (
            "- name: idle",
            "- name: Idle",
            "not small letters, digits and dashes",
        ),
        (
            "- name: idle",
            "- name: n",
            "the placeholder of a request's number",
        ),
        (
            "- name: idle",
            "- name: busy",
            "two workers are named `busy`",
        ),
        ("as: burst", "as: backlog", "two sends are named `backlog`"),
        ("count: 20", "count: 0", "a send of no request"),
        (
            "prompt_tokens: 16000",
            "prompt_tokens: 0",
            "a prompt of no token",
        ),
        (
            "to: busy, count: 6, prompt_tokens: 16000",
            "to: busy, count: 6, prompt_tokens: 16000, body: {}",
            "`body` or `prompt_tokens`, not both",
        ),
        (
            "report_read: { worker: busy, running: 1, waiting: { min: 5 } }",
            "report_read: { worker: busy }",
            "neither `running` nor `waiting`",
        ),
        (
            "- received: { idle: 20 }",
            "- received: {}",
            "it names no worker",
        ),
        (
            "- received: { idle: 20 }",
            "- received: { idle: ~ }",
            "a count, or a map of `min` and `max`",
        ),
        (
            ", is: 20 }",
            " }",
            "has none of `is`, `min`, `max` and `rose`",
        ),
        (
            "prompt_tokens: 16000, open: true",
            "prompt_tokens: 16000, open: true, held: true",
            "a send `held` is open and goes to the gateway",
        ),
        (
            "      at_once: true",
            "      at_once: true\n      held: true",
            "a send `held` is open and goes to the gateway",
        ),
        (
            "- wait: { ms: 5 }",
            "- state_load: { worker: busy, load: { num_waiting_req: 8 } }",
            "`state_load` states `num_waiting_req`, which a mock worker's load does not have",
        ),
        (
            "- wait: { ms: 5 }",
            "- state_load: { worker: busy, load: {} }",
            "`state_load` states no field",
        ),
        (
            "of: burst\n",
            "of: burst\n      only: 200\n",
            "the entry reads the answers of status 200 alone, and its `status` names another",
        ),
        (
            "report_read: { worker: busy, running: 1, waiting: { min: 5 } }",
            "metric: { name: smg_held }",
            "step 2 of the script: the metric `smg_held` has none of `is`, `min`, `max` and `rose`",
        ),
        (
            "report_read: { worker: busy, running: 1, waiting: { min: 5 } }",
            "report_read: { worker: busy, running: 1 }\n      metric: { name: smg_held, is: 1 }",
            "`until` waits for one of `report_read`, ",
        ),
        (
            ", is: 20 }",
            ", is: .nan }",
            "expects a value that is no number",
        ),
        (
            "retry-after: { min: 1, max: 15 }",
            "retry-after: { min: .nan }",
            "the header `retry-after` is bound by a value that is no number",
        ),
        (
            "worker: { idle: { min: 18 } }",
            "worker: { idle: {} }",
            "a count with neither `min` nor `max` holds of every number",
        ),
        (
            "- received: { idle: 20 }",
            "- received: { idle: {} }",
            "a count with neither `min` nor `max` holds of every number",
        ),
        (
            "- received: { idle: 20 }",
            "- received: { idle: { min: 0 } }",
            "the count of `idle` holds of every number",
        ),
        (
            "worker: { idle: { min: 18 } }",
            "worker: { idle: { min: 0 } }",
            "the count of `idle` holds of every number",
        ),
        (
            "took_ms: { max: 500 }",
            "took_ms: { min: 0 }",
            "`took_ms` holds of every time",
        ),
        (
            "took_ms: { max: 500 }",
            "took_ms: {}",
            "a count with neither `min` nor `max` holds of every number",
        ),
        (
            "report_read: { worker: busy, running: 1, waiting: { min: 5 } }",
            "report_read: { worker: busy, running: {} }",
            "a count with neither `min` nor `max` holds of every number",
        ),
        (
            "status: { 200: 18, 429: { max: 2 } }",
            "status: { 200: {} }",
            "one status for every answer, or a map of a status to a count",
        ),
        (
            "retry-after: { min: 1, max: 15 }",
            "retry-after: {}",
            "the rule of the header `retry-after` has none of `present`, `min` and `max`",
        ),
        // A path that would name another host behind the worker's address.
        (
            "path: /v1/completions",
            "path: \"@other.example/v1/completions\"",
            "does not begin with `/`",
        ),
        (
            "headers: { x-key: \"key-${n}\" }",
            "headers: { \"x key\": \"key-${n}\" }",
            "`x key` is no name a header can carry",
        ),
    ] {
        let refusal = refusal(&edited(from, to));
        assert!(refusal.contains(said), "{to}: {refusal}");
    }
    // The refusal does not repeat a header's value, which may be a credential.
    let by_value = refusal(&edited(
        "headers: { x-key: \"key-${n}\" }",
        "headers: { authorization: \"a word kept close\\n\" }",
    ));
    assert!(
        by_value.contains("the value of the header `authorization` is none a request can carry"),
        "{by_value}"
    );
    assert!(!by_value.contains("kept close"), "{by_value}");
    let no_status = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }, { send: { as: two } }]
expect: [{ answers: { of: one, one_worker: true } }, { answers: { of: two, status: 200 } }]
";
    let refused = refusal(no_status);
    assert!(refused.contains("missing field `status`"), "{refused}");
    let unread = no_status.replace("{ answers: { of: one, one_worker: true } }, ", "");
    let refused = refusal(&unread);
    assert!(
        refused.contains("no entry of the expected answers reads the send `one`"),
        "{refused}"
    );
    let no_expectation = unread.replace("[{ answers: { of: two, status: 200 } }]", "[]");
    assert!(refusal(&no_expectation).contains("`expect` expects nothing"));
}

#[test]
fn a_send_to_a_worker_and_a_count_stand_behind_an_open_send_to_the_gateway() {
    let text = "
shows: A cell.
gateway: { args: [--log-level, debug] }
workers: [{ name: only }]
script:
  - send: { as: held, count: 2, open: true }
  - send: { as: direct, to: only }
expect:
  - answers: { of: direct, status: 200 }
  - received: { only: 2 }
  - metric: { name: smg_worker_requests_total, min: 2 }
";
    let cell = parse(text).unwrap();
    assert_eq!((cell.script.len(), cell.expect.len()), (2, 3));

    // Arrival is read off the workers' counts, where a retry at a second worker would count twice,
    // so the harness holds the gateway to one attempt.
    assert!(cell.opens_to_gateway());
    let with = |words: &str| text.replace("--log-level, debug", words);
    assert!(parse(&with("--disable-retries"))
        .unwrap()
        .opens_to_gateway());
    for words in ["--retry-max-retries, \"3\"", "--retry-max-retries=1"] {
        let refused = refusal(&with(words));
        assert!(
            refused.contains(
                "`gateway.args` names `--retry-max-retries`: the harness sets one attempt a \
                 request for a cell with open requests to the gateway"
            ),
            "{words}: {refused}"
        );
        let to_a_worker = with(words).replace("count: 2, open", "to: only, count: 2, open");
        assert!(!parse(&to_a_worker).unwrap().opens_to_gateway(), "{words}");
    }
}

#[test]
fn the_gateway_flags_the_harness_sets_follow_the_cell() {
    let text = |wire: &str, steps: &str| {
        format!(
            "
shows: A cell.
workers: [{{ name: only{wire} }}, {{ name: other{wire} }}]
script: [{steps}{{ send: {{ as: read, body: {{}} }} }}]
expect: [{{ answers: {{ of: read, status: 200 }} }}]
"
        )
    };
    let open = "{ send: { as: held, count: 2, open: true } }, ";
    let grpc = ", wire: grpc";
    let rows: [(&str, &str, &[HarnessFlag]); 4] = [
        ("", "", &[]),
        ("", open, &[HarnessFlag::OneAttempt]),
        (grpc, "", &[HarnessFlag::Tokenizer]),
        (
            grpc,
            open,
            &[HarnessFlag::OneAttempt, HarnessFlag::Tokenizer],
        ),
    ];
    for (wire, steps, flags) in rows {
        let set: Vec<_> = parse(&text(wire, steps)).unwrap().harness_flags().collect();
        assert_eq!(set, flags, "{wire} {steps}");
    }
}

#[test]
fn a_cell_names_nothing_that_sets_what_the_harness_sets_for_it() {
    let text = |wire: &str, gateway: &str, worker: &str| {
        format!(
            "
shows: A cell.
gateway: {{ args: [{gateway}] }}
workers: [{{ name: only{wire}, args: [{worker}] }}]
script: [{{ send: {{ as: held, count: 2, open: true }} }}, {{ send: {{ as: read }} }}]
expect: [{{ answers: {{ of: read, status: 200 }} }}]
"
        )
    };
    let attempts = "one attempt a request for a cell with open requests to the gateway";
    let tokenizer = "the tokenizer for a cell with a gRPC worker";
    let gateway =
        |word: &str, sets: &str| format!("`gateway.args` names `{word}`: the harness sets {sets}");
    let grpc = ", wire: grpc";
    let rows = [
        (
            "",
            "--retry-max-retries=1",
            "",
            Some(gateway("--retry-max-retries", attempts)),
        ),
        (
            grpc,
            "--retry-max-retries, \"3\"",
            "",
            Some(gateway("--retry-max-retries", attempts)),
        ),
        (
            grpc,
            "--tokenizer-path, /t",
            "",
            Some(gateway("--tokenizer-path", tokenizer)),
        ),
        (
            grpc,
            "--model-path=/t",
            "",
            Some(gateway("--model-path", tokenizer)),
        ),
        (grpc, "--model, /t", "", Some(gateway("--model", tokenizer))),
        (
            grpc,
            "",
            "--tokenizer, /t",
            Some(format!(
                "the worker `only` names in its `args` `--tokenizer`: the harness sets {tokenizer}"
            )),
        ),
        (grpc, "--model-alias, x", "", None),
        ("", "--model-path, /t", "--tokenizer, /t", None),
    ];
    for (wire, gateway, worker, refused) in rows {
        let cell = text(wire, gateway, worker);
        match refused {
            Some(refused) => assert!(refusal(&cell).contains(&refused), "{cell}: {refused}"),
            None => assert!(parse(&cell).is_ok(), "{cell}"),
        }
    }
}

#[test]
fn a_count_from_none_up_is_read_where_it_says_something() {
    let cell = parse(
        "
shows: A cell.
workers: [{ name: only }]
script:
  - until: { report_read: { worker: only, running: { min: 0 } } }
  - send: { as: mixed, count: 8 }
expect:
  - answers: { of: mixed, status: { 200: { min: 0 }, 429: { min: 0 } } }
",
    )
    .unwrap();
    let Expectation::Answers(answers) = &cell.expect[0].expectation else {
        panic!("the entry is one of answers");
    };
    let Statuses::Counted(statuses) = &answers.status else {
        panic!("the statuses are counted");
    };
    assert!(statuses[&200].holds(0) && statuses[&429].holds(8));
}

#[test]
fn a_bound_is_a_count_or_a_range_and_says_which() {
    let exactly = Bound::exactly(3);
    assert!(exactly.holds(3) && !exactly.holds(2) && !exactly.holds(4));
    let least = Bound {
        min: Some(2),
        max: None,
    };
    assert!(least.holds(2) && least.holds(900) && !least.holds(1));
    let most = Bound {
        min: None,
        max: Some(2),
    };
    assert!(most.holds(0) && most.holds(2) && !most.holds(3));
    let between = Bound {
        min: Some(2),
        max: Some(4),
    };
    let any = Bound {
        min: None,
        max: None,
    };
    let said: Vec<String> = [exactly, least, most, between, any]
        .iter()
        .map(Bound::to_string)
        .collect();
    assert_eq!(
        said,
        ["3", "2 or more", "2 or fewer", "2 to 4", "any number"]
    );
}

#[test]
fn the_placeholders_of_a_text_are_read_in_order() {
    assert_eq!(placeholders("a ${one} b ${two}${n}"), ["one", "two", "n"]);
    assert!(placeholders("no placeholder, and an open ${one").is_empty());
}

#[test]
fn the_cells_of_a_folder_are_found_at_any_depth_and_read_with_their_spec() {
    let root = tempfile::tempdir().unwrap();
    let cell_file = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    for dir in ["plans/single", "plans/pair", "limits/deep/one"] {
        let dir = root.path().join(dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(CELL_FILE), cell_file).unwrap();
    }
    fs::create_dir_all(root.path().join("no-cell-here")).unwrap();
    let found = find(root.path()).unwrap();
    let names: Vec<_> = found
        .iter()
        .map(|dir| dir.strip_prefix(root.path()).unwrap().to_str().unwrap())
        .collect();
    assert_eq!(names, ["limits/deep/one", "plans/pair", "plans/single"]);

    let single = root.path().join("plans/single");
    let refusal = format!("{:#}", load(root.path(), &single).unwrap_err());
    assert!(
        refusal.contains("the spec.yaml of the cell plans/single: reading"),
        "{refusal}"
    );
    fs::write(single.join(SPEC_FILE), "apiVersion: smg.policy/v1\n").unwrap();
    let loaded = load(root.path(), &single).unwrap();
    assert_eq!(loaded.name, "plans/single");
    assert_eq!(loaded.spec(), single.join(SPEC_FILE));

    fs::write(single.join(CELL_FILE), "shows: 1\nworkers: []\n").unwrap();
    let refusal = format!("{:#}", load(root.path(), &single).unwrap_err());
    assert!(refusal.contains("plans/single/cell.yaml"), "{refusal}");
}

#[test]
fn a_cell_file_that_cannot_be_read_fails_the_search_by_its_path() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let broken = root.path().join("plans/broken");
    fs::create_dir_all(&broken).unwrap();
    symlink(root.path().join("nowhere.yaml"), broken.join(CELL_FILE)).unwrap();
    let refusal = format!("{:#}", find(root.path()).unwrap_err());
    let file = broken.join(CELL_FILE);
    assert!(
        refusal.starts_with(&format!("reading {}: ", file.display())),
        "{refusal}"
    );

    fs::remove_file(&file).unwrap();
    fs::create_dir(&file).unwrap();
    let refusal = format!("{:#}", find(root.path()).unwrap_err());
    assert_eq!(
        refusal,
        format!("the cell file {} is no file", file.display())
    );

    fs::remove_dir(&file).unwrap();
    assert!(find(root.path()).unwrap().is_empty());
}

#[test]
fn a_link_to_nothing_among_the_cell_folders_fails_the_search_by_its_path() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let plans = root.path().join("plans");
    fs::create_dir_all(&plans).unwrap();
    fs::write(root.path().join("notes.txt"), "").unwrap();
    symlink(root.path().join("notes.txt"), plans.join("notes")).unwrap();
    assert!(find(root.path()).unwrap().is_empty());

    let gone = plans.join("gone");
    symlink(root.path().join("nowhere"), &gone).unwrap();
    let refusal = format!("{:#}", find(root.path()).unwrap_err());
    assert!(
        refusal.starts_with(&format!("reading {}: ", gone.display())),
        "{refusal}"
    );
}

#[test]
fn a_link_that_leads_back_up_its_own_path_fails_the_search() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let single = root.path().join("plans/single");
    fs::create_dir_all(&single).unwrap();
    fs::write(single.join(CELL_FILE), "shows: A cell.\n").unwrap();
    let back = root.path().join("plans/back");
    symlink(root.path(), &back).unwrap();
    let refusal = format!("{:#}", find(root.path()).unwrap_err());
    assert_eq!(
        refusal,
        format!(
            "the folder {} is a folder above it: a link on its path leads back",
            back.display()
        )
    );

    fs::remove_file(&back).unwrap();
    symlink(&single, root.path().join("again")).unwrap();
    assert_eq!(find(root.path()).unwrap().len(), 2);
}

#[test]
fn a_cells_folder_that_is_itself_a_cell_names_the_cell_by_the_folder() {
    let root = tempfile::tempdir().unwrap();
    let only = root.path().join("only-cell");
    fs::create_dir_all(&only).unwrap();
    let cell_file = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(only.join(CELL_FILE), cell_file).unwrap();
    fs::write(only.join(SPEC_FILE), "apiVersion: smg.policy/v1\n").unwrap();

    assert_eq!(find(&only).unwrap(), std::slice::from_ref(&only));
    assert_eq!(load(&only, &only).unwrap().name, "only-cell");
    let dotted = only.join(".");
    assert_eq!(load(&dotted, &dotted).unwrap().name, "only-cell");

    let refusal = format!("{:#}", load(&only.join("deeper"), &only).unwrap_err());
    assert!(refusal.contains("is not under"), "{refusal}");
}

#[test]
fn every_cell_of_the_crate_reads_and_checks() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells");
    let found = find(&root).unwrap();
    assert!(!found.is_empty(), "the crate holds a cell");
    for dir in found {
        let loaded = load(&root, &dir).unwrap_or_else(|error| panic!("{error:#}"));
        assert!(
            loaded.cell.shows.trim().ends_with('.'),
            "{}: `shows` is one sentence",
            loaded.name
        );
    }
}

fn realistic_worker_output_tokens(worker: &Worker, route: &str) -> Option<u64> {
    if !matches!(worker.role(), Role::Single | Role::Decode) {
        return None;
    }
    let mut realistic = false;
    let mut trtllm = false;
    let mut output_tokens = 8_u64;
    let mut args = worker.args.iter();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--engine" => {
                if let Some(kind) = args.next() {
                    realistic = kind == "realistic";
                }
            }
            "--grpc-wire" => {
                if let Some(wire) = args.next() {
                    trtllm = wire == "trtllm";
                }
            }
            "--output-tokens" => {
                if let Some(count) = args.next().and_then(|value| value.parse::<u64>().ok()) {
                    output_tokens = count;
                }
            }
            _ => {}
        }
    }
    if !realistic {
        return None;
    }
    if worker.speaks_grpc() && trtllm {
        return Some(if route == "/v1/completions" { 16 } else { 2048 });
    }
    Some(output_tokens)
}

fn ended_after_token_violations(name: &str, cell: &Cell) -> Vec<String> {
    let speaks_grpc = cell.workers.iter().any(Worker::speaks_grpc);
    let sends: BTreeMap<&str, &SendStep> = cell
        .script
        .iter()
        .filter_map(|step| match step {
            Step::Send(send) => Some((send.name.as_str(), send)),
            _ => None,
        })
        .collect();
    let mut violations = Vec::new();
    for entry in &cell.expect {
        let Expectation::Answers(answers) = &entry.expectation else {
            continue;
        };
        let expects_ok = match (&answers.only, &answers.status) {
            (Some(status), Statuses::Every(_)) => (200..300).contains(status),
            (Some(status), Statuses::Counted(counts)) => {
                (200..300).contains(status)
                    && counts.get(status).is_none_or(|bound| bound.max != Some(0))
            }
            (None, Statuses::Every(status)) => (200..300).contains(status),
            (None, Statuses::Counted(counts)) => counts
                .iter()
                .any(|(status, bound)| (200..300).contains(status) && bound.max != Some(0)),
        };
        if answers.ended_after.is_none() || !expects_ok {
            continue;
        }
        let Some(send) = sends.get(answers.of.as_str()) else {
            continue;
        };
        let route = send
            .path
            .as_deref()
            .unwrap_or("/v1/chat/completions")
            .split(['?', '#'])
            .next()
            .unwrap_or("/v1/chat/completions");
        let fallback_tokens = match send.to.as_deref() {
            Some(target) => cell
                .workers
                .iter()
                .find(|worker| worker.name == target)
                .and_then(|worker| realistic_worker_output_tokens(worker, route)),
            None => cell
                .workers
                .iter()
                .filter_map(|worker| realistic_worker_output_tokens(worker, route))
                .min(),
        };
        let Some(fallback_tokens) = fallback_tokens else {
            continue;
        };
        let Some(body) = send.body.as_ref() else {
            continue;
        };
        let top_level = |keys: &[&str]| {
            keys.iter()
                .find_map(|key| body.get(*key).and_then(Value::as_u64))
        };
        let body_tokens = match (speaks_grpc, route) {
            (true, "/generate") => body
                .get("sampling_params")
                .and_then(|params| params.get("max_new_tokens"))
                .and_then(Value::as_u64),
            (true, "/v1/chat/completions") => top_level(&["max_completion_tokens", "max_tokens"]),
            (true, "/v1/responses") => top_level(&["max_output_tokens"]),
            (true, _) => top_level(&["max_tokens"]),
            (false, _) => ["max_completion_tokens", "max_tokens", "max_new_tokens"]
                .iter()
                .find_map(|key| {
                    body.get(*key)
                        .and_then(Value::as_u64)
                        .and_then(|n| u32::try_from(n).ok())
                })
                .or_else(|| {
                    body.get("sampling_params")
                        .and_then(|params| params.get("max_new_tokens"))
                        .and_then(Value::as_u64)
                        .and_then(|n| u32::try_from(n).ok())
                })
                .map(u64::from),
        };
        let effective_tokens = body_tokens.unwrap_or(fallback_tokens);
        if effective_tokens <= 1 {
            violations.push(format!(
                "{name}: `{}` checks `ended_after` with only {effective_tokens} output token(s)",
                send.name
            ));
        }
    }
    violations
}

#[test]
fn ended_after_on_realistic_workers_runs_a_decode_pass() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells");
    let mut violations = Vec::new();
    for dir in find(&root).unwrap() {
        let loaded = load(&root, &dir).unwrap_or_else(|error| panic!("{error:#}"));
        violations.extend(ended_after_token_violations(&loaded.name, &loaded.cell));
    }
    assert!(violations.is_empty(), "{violations:#?}");

    let inherited_one = parse(
        "shows: Worker fallback output-tokens of 1 is caught.
workers:
  - name: a
    args: [--engine, realistic, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send: { as: behind, body: { model: mock-model, messages: [{ role: user, content: hello }] } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert_eq!(
        ended_after_token_violations("fallback", &inherited_one),
        vec!["fallback: `behind` checks `ended_after` with only 1 output token(s)"]
    );

    let zero_ok = parse(
        "shows: Zero-count 200 bound is excluded.
workers:
  - name: a
    args: [--engine, realistic]
script:
  - send: { as: ahead, open: true }
  - send: { as: behind, body: { model: mock-model, max_tokens: 1, messages: [{ role: user, content: hello }] } }
expect:
  - answers: { of: behind, status: { 200: 0, 429: 1 }, ended_after: ahead }
",
    )
    .unwrap();
    assert!(ended_after_token_violations("zero-ok", &zero_ok).is_empty());

    let joined_flag = parse(
        "shows: Invalid joined engine flag is not treated as realistic.
workers:
  - name: a
    args: [--engine=realistic]
script:
  - send: { as: ahead, open: true }
  - send: { as: behind, body: { model: mock-model, max_tokens: 1, messages: [{ role: user, content: hello }] } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(ended_after_token_violations("joined-flag", &joined_flag).is_empty());

    let prefill_one_decode_default = parse(
        "shows: Prefill worker output-tokens is ignored when decode generates eight tokens.
workers:
  - name: p1
    role: prefill
    args: [--engine, realistic, --output-tokens, \"1\"]
  - name: d1
    role: decode
    args: [--engine, realistic]
script:
  - send: { as: ahead, open: true }
  - send: { as: behind, body: { model: mock-model, messages: [{ role: user, content: hello }] } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(ended_after_token_violations("pair-fallback", &prefill_one_decode_default).is_empty());

    let grpc_generate_override = parse(
        "shows: gRPC generate honors sampling_params.max_new_tokens over worker fallback.
workers:
  - name: a
    wire: grpc
    args: [--engine, realistic, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate
      body: { model: mock-model, text: hello, sampling_params: { max_new_tokens: 2 } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(ended_after_token_violations("grpc-generate-ok", &grpc_generate_override).is_empty());

    let grpc_generate_one = parse(
        "shows: gRPC generate with sampling_params.max_new_tokens of 1 is caught.
workers:
  - name: a
    wire: grpc
    args: [--engine, realistic]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate
      body: { model: mock-model, text: hello, sampling_params: { max_new_tokens: 1 } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert_eq!(
        ended_after_token_violations("grpc-generate-one", &grpc_generate_one),
        vec!["grpc-generate-one: `behind` checks `ended_after` with only 1 output token(s)"]
    );

    let grpc_generate_query = parse(
        "shows: gRPC generate with a query string still honors sampling_params.max_new_tokens.
workers:
  - name: a
    wire: grpc
    args: [--engine, realistic, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate?x=1
      body: { model: mock-model, text: hello, sampling_params: { max_new_tokens: 2 } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(ended_after_token_violations("grpc-generate-query", &grpc_generate_query).is_empty());

    let http_generate_one = parse(
        "shows: HTTP generate with sampling_params.max_new_tokens of 1 is caught.
workers:
  - name: a
    args: [--engine, realistic]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate
      body: { model: mock-model, text: hello, sampling_params: { max_new_tokens: 1 } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert_eq!(
        ended_after_token_violations("http-generate-one", &http_generate_one),
        vec!["http-generate-one: `behind` checks `ended_after` with only 1 output token(s)"]
    );

    let http_generate_override = parse(
        "shows: HTTP generate honors sampling_params.max_new_tokens over worker fallback.
workers:
  - name: a
    args: [--engine, realistic, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate
      body: { model: mock-model, text: hello, sampling_params: { max_new_tokens: 2 } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(ended_after_token_violations("http-generate-ok", &http_generate_override).is_empty());

    let http_generate_top_level_wins = parse(
        "shows: HTTP top-level token limit wins over nested sampling_params.max_new_tokens.
workers:
  - name: a
    args: [--engine, realistic]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate
      body: { model: mock-model, text: hello, max_tokens: 2, sampling_params: { max_new_tokens: 1 } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(
        ended_after_token_violations("http-generate-top-level", &http_generate_top_level_wins)
            .is_empty()
    );

    let http_generate_overflow = parse(
        "shows: HTTP generate ignores an oversized nested limit and falls back to worker output-tokens.
workers:
  - name: a
    args: [--engine, realistic, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate
      body: { model: mock-model, text: hello, sampling_params: { max_new_tokens: 4294967298 } }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert_eq!(
        ended_after_token_violations("http-generate-overflow", &http_generate_overflow),
        vec!["http-generate-overflow: `behind` checks `ended_after` with only 1 output token(s)"]
    );

    let trtllm_generate = parse(
        "shows: TRT-LLM supplies its own default limit instead of the worker output-tokens fallback.
workers:
  - name: a
    wire: grpc
    args: [--engine, realistic, --grpc-wire, trtllm, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /generate
      body: { model: mock-model, text: hello, max_tokens: 2 }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(ended_after_token_violations("trtllm-generate", &trtllm_generate).is_empty());

    let grpc_chat_max_new = parse(
        "shows: gRPC chat ignores top-level max_new_tokens and falls back to worker output-tokens.
workers:
  - name: a
    wire: grpc
    args: [--engine, realistic, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      body: { model: mock-model, max_new_tokens: 2, messages: [{ role: user, content: hello }] }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert_eq!(
        ended_after_token_violations("grpc-chat-max-new", &grpc_chat_max_new),
        vec!["grpc-chat-max-new: `behind` checks `ended_after` with only 1 output token(s)"]
    );

    let trtllm_completions_ignored_cap = parse(
        "shows: gRPC completions ignores max_completion_tokens so TRT-LLM uses its default of 16.
workers:
  - name: a
    wire: grpc
    args: [--engine, realistic, --grpc-wire, trtllm]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /v1/completions
      body: { model: mock-model, prompt: hello, max_completion_tokens: 1 }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert!(
        ended_after_token_violations("trtllm-completions", &trtllm_completions_ignored_cap)
            .is_empty()
    );

    let trtllm_responses_one = parse(
        "shows: gRPC responses reads max_output_tokens before applying the TRT-LLM default.
workers:
  - name: a
    wire: grpc
    args: [--engine, realistic, --grpc-wire, trtllm, --output-tokens, \"1\"]
script:
  - send: { as: ahead, open: true }
  - send:
      as: behind
      path: /v1/responses
      body: { model: mock-model, input: hello, max_output_tokens: 1 }
expect:
  - answers: { of: behind, status: 200, ended_after: ahead }
",
    )
    .unwrap();
    assert_eq!(
        ended_after_token_violations("trtllm-responses-one", &trtllm_responses_one),
        vec!["trtllm-responses-one: `behind` checks `ended_after` with only 1 output token(s)"]
    );
}

#[test]
fn an_answers_header_that_no_answer_can_carry_is_refused() {
    for rule in ["{ present: false }", "\"1\""] {
        let refused = refusal(&edited(
            "headers: { retry-after: { min: 1, max: 15 }, x-smg-preempted: \"true\" }",
            &format!("headers: {{ \"retry after\": {rule} }}"),
        ));
        assert!(
            refused.contains("`retry after` is no name a header can carry"),
            "{rule}: {refused}"
        );
    }
}

#[test]
fn an_absent_header_bound_by_a_number_is_refused() {
    for bound in ["min: 1", "max: 15"] {
        let refused = refusal(&edited(
            "retry-after: { min: 1, max: 15 }",
            &format!("retry-after: {{ present: false, {bound} }}"),
        ));
        assert!(
            refused.contains("the header `retry-after` is to be absent and bound by a number"),
            "{bound}: {refused}"
        );
    }
    parse(&edited(
        "retry-after: { min: 1, max: 15 }",
        "retry-after: { present: false }",
    ))
    .unwrap();
    parse(&edited(
        "retry-after: { min: 1, max: 15 }",
        "retry-after: { present: true, min: 1 }",
    ))
    .unwrap();
}

/// The mock worker takes the last value of a flag, so the cell's would replace the harness's
/// address, ports or listener count.
#[test]
fn a_workers_args_that_name_a_flag_the_harness_sets_are_refused() {
    for flag in ["--host", "--http-base-port", "--http-count", "--admin-port"] {
        let refused = refusal(&edited(
            "args: [--engine, realistic]",
            &format!("args: [--engine, realistic, {flag}, \"2\"]"),
        ));
        assert!(
            refused.contains("the worker `busy` names in its `args`"),
            "{flag}: {refused}"
        );
    }
}

#[test]
fn a_cell_file_over_the_size_the_harness_reads_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let padded = format!("{CELL}#{}\n", "x".repeat(128 * 1024));
    parse(&padded).unwrap();
    fs::write(root.path().join(CELL_FILE), padded).unwrap();
    fs::write(root.path().join(SPEC_FILE), "apiVersion: smg.policy/v1\n").unwrap();
    let refused = format!("{:#}", load(root.path(), root.path()).unwrap_err());
    assert!(refused.contains("over 131072 bytes"), "{refused}");
    fs::write(root.path().join(CELL_FILE), CELL).unwrap();
    let spec = format!("apiVersion: smg.policy/v1\n#{}\n", "x".repeat(128 * 1024));
    fs::write(root.path().join(SPEC_FILE), spec).unwrap();
    let refused = format!("{:#}", load(root.path(), root.path()).unwrap_err());
    assert!(refused.contains("the spec.yaml of the cell"), "{refused}");
    assert!(refused.contains("over 131072 bytes"), "{refused}");
}

#[test]
fn a_workers_args_that_open_or_move_a_listener_are_refused() {
    for flag in [
        "--grpc-count",
        "--grpc-base-port",
        "--zmq-count",
        "--kv-events-zmq-base-port",
        "--bootstrap-base-port",
    ] {
        let refused = refusal(&edited(
            "args: [--engine, realistic]",
            &format!("args: [--engine, realistic, {flag}, \"2\"]"),
        ));
        assert!(
            refused.contains("the worker `busy` names in its `args`"),
            "{flag}: {refused}"
        );
    }
}

#[test]
fn a_second_kind_written_as_null_is_refused() {
    let refused = refusal(&edited(
        "  - wait: { ms: 5 }",
        "  - { wait: { ms: 5 }, send: null }",
    ));
    assert!(refused.contains("a step is one of"), "{refused}");
    let refused = refusal(&edited(
        "  - received: { idle: 20 }",
        "  - { received: { idle: 20 }, metric: null }",
    ));
    assert!(refused.contains("an expectation is one of"), "{refused}");
}

#[test]
fn a_cell_name_that_is_no_utf8_is_refused() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    let root = Path::new("/cells");
    let dir = root.join(OsStr::from_bytes(b"plans/\xff"));
    let refused = format!("{:#}", name_of(root, &dir).unwrap_err());
    assert!(refused.contains("is not UTF-8"), "{refused}");
}

/// A pipe's open would wait for a writer.
#[test]
fn a_spec_that_is_a_pipe_is_refused_without_a_wait() {
    use std::{process::Command, sync::mpsc, thread, time::Duration};

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().to_path_buf();
    fs::write(dir.join(CELL_FILE), CELL).unwrap();
    let made = Command::new("mkfifo").arg(dir.join(SPEC_FILE)).status();
    assert!(made.unwrap().success());
    let (sent, loaded) = mpsc::channel();
    thread::spawn(move || sent.send(load(&dir, &dir).map(|_| ())));
    let refused = loaded.recv_timeout(Duration::from_secs(5));
    let refused = format!(
        "{:#}",
        refused.expect("the load waited on the pipe").unwrap_err()
    );
    assert!(refused.contains("is no file"), "{refused}");
}

#[test]
fn in_turn_of_a_send_at_once_is_refused() {
    for value in ["true", "false"] {
        let text = edited(
            "      one_worker: true\n",
            &format!("      in_turn: {value}\n"),
        );
        assert_eq!(
            refusal(&text),
            "entry 1 of the expected answers: the send `burst` goes at once, so its answers are \
             in no order for `in_turn`"
        );
        let one_by_one = text.replace("      at_once: true\n", "");
        parse(&one_by_one).unwrap();
    }
    let null = edited("      one_worker: true\n", "      in_turn: null\n")
        .replace("      at_once: true\n", "");
    assert_eq!(
        refusal(&null),
        "entry 1 of the expected answers: `in_turn` is null: write `true` or `false`, or leave \
         the key out"
    );
}

#[test]
fn answers_param_and_message_written_as_null_are_refused() {
    for (key, expected) in [
        (
            "param",
            "`answers.param` is null: name a parameter, or leave the key out",
        ),
        (
            "message",
            "`answers.message` is null: write a message, or leave the key out",
        ),
    ] {
        for value in ["null", "~", ""] {
            let null = edited(
                "      code: rate_limited\n",
                &format!("      code: rate_limited\n      {key}: {value}\n"),
            );
            let got = refusal(&null);
            assert!(got.contains(expected), "{key}={value:?}: {got}");
        }
    }
}

#[test]
fn in_turn_false_where_turns_cannot_break_is_refused() {
    let cell = |workers: &str, send: &str, rule: &str| {
        format!(
            "shows: A cell.\nworkers: {workers}\nscript:\n  - send: {{ {send} }}\nexpect:\n  \
             - answers: {{ of: burst, status: 200, in_turn: false{rule} }}\n"
        )
    };
    let two = "[{ name: a }, { name: b }]";
    parse(&cell(two, "as: burst, count: 3", "")).unwrap();
    let said =
        "entry 1 of the expected answers: no order of the answers of `burst` breaks the turns";
    for (workers, send, rule) in [
        (two, "as: burst", ""),
        (two, "as: burst, count: 2", ""),
        (two, "as: burst, to: a, count: 3", ""),
        (two, "as: burst, count: 3", ", one_worker: true"),
        ("[{ name: a }]", "as: burst, count: 3", ""),
    ] {
        assert_eq!(refusal(&cell(workers, send, rule)), said);
    }
}

#[test]
fn a_held_send_is_followed_by_a_wait_for_a_metric() {
    let text = |next: &str| {
        format!(
            "
shows: A cell.
workers: [{{ name: only }}]
script:
  - send: {{ as: queued, count: 2, open: true, held: true }}
{next}
expect:
  - metric: {{ name: smg_policy_admission_requests_total, is: 2 }}
"
        )
    };
    let waited = "  - until: { metric: { name: smg_policy_admission_held, is: 2 } }";
    parse(&text(waited)).unwrap();
    let said = "step 1 of the script: the send `queued` is held, and the next step is no \
                `until` of a metric that waits for its requests";
    for next in [
        "",
        "  - wait: { ms: 5 }",
        "  - until: { report_read: { worker: only, running: 0 } }",
    ] {
        let refused = refusal(&text(next));
        assert!(refused.contains(said), "{next}: {refused}");
    }
}

#[test]
fn an_entry_of_one_status_reads_no_send_alone() {
    let text = |entries: &str| {
        format!(
            "
shows: A cell.
workers: [{{ name: only }}]
script:
  - send: {{ as: burst, count: 2 }}
expect:
{entries}"
        )
    };
    let refused = refusal(&text(
        "  - answers: { of: burst, status: 429, only: 429 }\n",
    ));
    assert!(
        refused.contains("no entry of the expected answers reads the send `burst`"),
        "{refused}"
    );
    parse(&text(
        "  - answers: { of: burst, status: { 200: 1, 429: 1 } }\n  - answers: { of: burst, \
         status: 429, only: 429 }\n",
    ))
    .unwrap();
}

#[test]
fn no_step_counts_arrivals_behind_a_held_send() {
    // A held request may reach a worker at any later step, so a count read
    // behind it could hold that request and not the step's own.
    let text = |later: &str| {
        format!(
            "
shows: A cell.
workers: [{{ name: only }}]
script:
  - send: {{ as: queued, open: true, held: true }}
  - until: {{ metric: {{ name: smg_policy_admission_held, is: 1 }} }}
{later}
expect:
  - metric: {{ name: smg_policy_admission_requests_total, is: 1 }}
"
        )
    };
    parse(&text(
        "  - send: { as: more, open: true, held: true }\n  - until: { metric: { name: \
                 smg_policy_admission_held, is: 2 } }",
    ))
    .unwrap();
    for (later, name) in [
        ("  - send: { as: later, open: true }", "later"),
        ("  - send: { as: direct, to: only }", "direct"),
    ] {
        let refused = refusal(&text(later));
        let said = format!(
            "step 3 of the script: the send `{name}` counts arrivals at a worker, and the held \
             requests of step 1 may arrive at any time"
        );
        assert!(refused.contains(&said), "{later}: {refused}");
    }
    for word in ["restart", "replace", "kill"] {
        let refused = refusal(&text(&format!("  - {word}: only")));
        let said = format!(
            "step 3 of the script: `{word}` reads the worker's count and ends it, and the held \
             requests of step 1 may arrive at any time"
        );
        assert!(refused.contains(&said), "{word}: {refused}");
    }
    let counted = text("").replace("expect:\n", "expect:\n  - received: { only: 1 }\n");
    let refused = refusal(&counted);
    assert!(
        refused.contains(
            "entry 1 of the expected answers: a worker's count is read at the script's end, and \
             the held requests of step 1 may arrive at any time"
        ),
        "{refused}"
    );
}

#[test]
fn behind_a_held_send_expect_reads_only_what_a_decision_counts() {
    let text = |steps: &str, read: &str| {
        format!(
            "
shows: A cell.
workers: [{{ name: only }}]
script:
  - send: {{ as: queued, open: true, held: true }}
  - until: {{ metric: {{ name: smg_policy_admission_held, is: 8 }} }}
{steps}
expect:
  - metric: {read}
"
        )
    };
    let streamed =
        "  - until: { metric: { name: smg_router_request_body_path_total, labels: { path: \
                    streamed }, is: 1 } }";
    let tenth = "  - until: { metric: { name: smg_router_request_body_path_total, is: 1 } }\n  - \
                 send: { as: tenth, open: true, held: true }\n  - until: { metric: { name: \
                 smg_policy_admission_held, is: 9 } }";
    for (steps, read, name) in [
        (
            "",
            "{ name: smg_policy_admission_held, is: 0 }",
            "smg_policy_admission_held",
        ),
        (
            streamed,
            "{ name: smg_router_request_body_path_total, labels: { path: buffered }, is: 1 }",
            "smg_router_request_body_path_total",
        ),
        (
            tenth,
            "{ name: smg_router_request_body_path_total, is: 1 }",
            "smg_router_request_body_path_total",
        ),
    ] {
        let refused = refusal(&text(steps, read));
        let said = format!(
            "entry 1 of the expected answers: `{name}` can move when a held request of step 1 is \
             placed, after the script's end: read it in an `until`"
        );
        assert!(refused.contains(&said), "{read}: {refused}");
    }
    parse(&text(
        "",
        "{ name: smg_policy_admission_requests_total, labels: { result: held }, is: 1 }",
    ))
    .unwrap();
}

#[test]
fn a_cell_with_no_held_send_reads_a_placed_total_at_the_end() {
    parse(
        "
shows: A cell.
workers: [{ name: only }]
script:
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
  - metric: { name: smg_router_request_body_path_total, is: 1 }
",
    )
    .unwrap();
}

#[test]
fn behind_a_held_send_expect_reads_no_gauge_that_moves_with_time() {
    // A gauge can move with no request: a budget refills, a report comes.
    for name in [
        "smg_policy_admission_rate_limit_counters",
        "smg_policy_admission_load_limit_workers",
    ] {
        let refused = refusal(&format!(
            "
shows: A cell.
workers: [{{ name: only }}]
script:
  - send: {{ as: queued, open: true, held: true }}
  - until: {{ metric: {{ name: smg_policy_admission_held, is: 1 }} }}
expect:
  - metric: {{ name: {name}, is: 1 }}
"
        ));
        assert!(
            refused.contains(&format!("`{name}` can move")),
            "{name}: {refused}"
        );
    }
    let gauges = COUNTED_AT_DECISION
        .iter()
        .filter(|name| !name.ends_with("_total"));
    assert_eq!(
        gauges.collect::<Vec<_>>(),
        Vec::<&&str>::new(),
        "only counters"
    );
}

#[test]
fn a_cell_under_a_leading_controller_with_named_gateways_is_accepted() {
    let top = "controller: { replicas: [lead] }\ngateways: [g1, g2]\nworkers:\n";
    let accepted = edited(REPORT_READ, "  - wait: { ms: 5 }\n").replacen("workers:\n", top, 1);
    parse(&accepted).unwrap();
    for (via, of) in [("g1", "g2"), ("g2", "lead"), ("g2", "each")] {
        let text = accepted
            .replacen("count: 20\n", &format!("count: 20\n      via: {via}\n"), 1)
            .replacen("is: 20 }", &format!("is: 20, of: {of} }}"), 1)
            .replacen(
                "wait: { ms: 5 }",
                &format!("until: {{ metric: {{ name: smg_hosts, of: {of}, is: 2 }} }}"),
                1,
            );
        parse(&text).unwrap();
    }
    parse(&edited(
        "      count: 20\n",
        "      count: 20\n      via: gateway\n",
    ))
    .unwrap();
    parse(&edited("is: 20 }", "is: 20, of: gateway }")).unwrap();
    let via = |name: &str| {
        accepted.replacen(
            "      count: 20\n",
            &format!("      count: 20\n      via: {name}\n"),
            1,
        )
    };
    let of_expect =
        |name: &str| accepted.replacen("is: 20 }", &format!("is: 20, of: {name} }}"), 1);
    let of_until = |name: &str| {
        accepted.replacen(
            "wait: { ms: 5 }",
            &format!("until: {{ metric: {{ name: smg_held, of: {name}, is: 1 }} }}"),
            1,
        )
    };
    let top = |key: &str| edited("workers:\n", &format!("{key}\nworkers:\n"));
    let held_two = HELD.replacen("workers:", "gateways: [g1, g2]\nworkers:", 1);
    let refused = [
        (via("c"), "no gateway is named `c`"),
        (via("~"), "`send.via` is null"),
        (
            accepted.replacen("{ as: backlog,", "{ as: backlog, via: g1,", 1),
            "a send states `to` or `via`, not both",
        ),
        (
            accepted.replacen("to: busy,", "to: null, via: g2,", 1),
            "`send.to` is null",
        ),
        (
            accepted.replacen("to: busy,", "to: ~,", 1),
            "`send.to` is null",
        ),
        (
            of_expect("c"),
            "no gateway or controller replica is named `c`",
        ),
        (of_expect("~"), "`metric.of` is null"),
        (
            of_until("c"),
            "no gateway or controller replica is named `c`",
        ),
        (of_until("~"), "`metric.of` is null"),
        (
            edited("is: 20 }", "is: 20, of: nope }"),
            "no gateway is named `nope`",
        ),
        (
            top("gateways: [each]"),
            "the program name `each` is a word of the format",
        ),
        (
            accepted.replacen("replicas: [lead]", "replicas: [each]", 1),
            "the program name `each` is a word of the format",
        ),
        (
            held_two.replacen("open: true", "via: g2, open: true", 1),
            "the send `one` is held, and the next step is no `until` of a metric on its gateway \
             `g2`",
        ),
        (
            held_two.replacen("is: 1", "of: each, is: 1", 1),
            "the send `one` is held, and the next step is no `until` of a metric on its gateway \
             `g1`",
        ),
        (top("gateways: []"), "`gateways` names no gateway"),
        (
            top("controller: { replicas: [] }"),
            "`controller.replicas` names no replica",
        ),
        (top("gateways: ~"), "`gateways` is null"),
        (top("controller:"), "`controller` is null"),
        (top("not_under: null"), "`not_under` is null"),
        (top("not_under: []"), "`not_under` names no spec"),
        (
            top("not_under: [{}]"),
            "entry 1 of `not_under`: `not_under` entry must name `file`",
        ),
        (
            top("not_under: [{ why: Only a reason. }]"),
            "entry 1 of `not_under`: `not_under` entry must name `file`",
        ),
        (
            top("not_under: [{ file: other.yaml, mode: controller }]"),
            "entry 1 of `not_under`: cannot combine `file` with axis keys",
        ),
        (
            top("not_under: [{ file: ../other.yaml }]"),
            "entry 1 of `not_under`: `not_under.file` must be a plain file name",
        ),
        (
            top("not_under: [{ file: sub/other.yaml }]"),
            "entry 1 of `not_under`: `not_under.file` must be a plain file name",
        ),
        (
            top("not_under: [{ file: cell.yaml }]"),
            "entry 1 of `not_under`: `not_under.file` cannot name `cell.yaml`",
        ),
        (
            top("not_under: [{ file: spec.yaml }]"),
            "entry 1 of `not_under`: `not_under.file` cannot name `spec.yaml`",
        ),
        (
            top("not_under: [{ file: dup.yaml }, { file: dup.yaml }]"),
            "entry 2 of `not_under`: `dup.yaml` is listed twice in `not_under`",
        ),
        (
            top("not_under: [{ file: other.yaml, why: \"   \" }]"),
            "entry 1 of `not_under`: `why` says nothing",
        ),
        (
            edited(REPORT_READ, "")
                .replacen("- wait: { ms: 5 }", "- spec: { file: spec-2.yaml }", 1)
                .replacen("workers:", "not_under: [{ file: other.yaml }]\nworkers:", 1),
            "`not_under` cannot be combined with `spec` steps",
        ),
    ];
    for (text, says) in refused {
        let refused = refusal(&text);
        assert!(refused.contains(says), "{says}: {refused}");
    }
    parse(
        &held_two
            .replacen("open: true", "via: g2, open: true", 1)
            .replacen("is: 1", "of: g2, is: 1", 1),
    )
    .unwrap();
}

#[test]
fn a_key_the_harness_cannot_run_yet_is_refused_by_name() {
    parse(HELD).unwrap();
    let top = |key: &str| edited("workers:\n", &format!("{key}\nworkers:\n"));
    let worker = |key: &str| edited("  - name: idle\n", &format!("  - name: idle\n    {key}\n"));
    let step = |step: &str| edited("- wait: { ms: 5 }", &format!("- {step}"));
    let until = |condition: &str| {
        edited(
            "report_read: { worker: busy, running: 1, waiting: { min: 5 } }",
            condition,
        )
    };
    let answers = |words: &str| {
        edited(
            "      one_worker: true\n",
            &format!("      one_worker: true\n      {words}\n"),
        )
    };
    let received = |entry: &str| edited("- received: { idle: 20 }", entry);
    let both_grpc = |from: &str, to: &str| {
        worker("wire: grpc")
            .replacen("  - name: busy\n", "  - name: busy\n    wire: grpc\n", 1)
            .replacen(from, to, 1)
    };
    let cases = [
        (
            top("controller: { replicas: [lead, standby] }"),
            "`controller.replicas` beyond one",
        ),
        (
            top("controller: { replicas: [lead], copies: false }"),
            "`controller.copies`",
        ),
        (
            top("controller: { replicas: [lead], dial: lead }"),
            "`controller.dial`",
        ),
        (
            top("controller: { replicas: [lead], copies: ~ }"),
            "`controller.copies`",
        ),
        (
            top("controller: { replicas: [lead], dial: ~ }"),
            "`controller.dial`",
        ),
        (
            top("controller: { replicas: [lead] }"),
            "step 2 of the script: `until.report_read` under `controller`",
        ),
        (
            top("gateways: [g1, g2]"),
            "step 2 of the script: `until.report_read` with more than one gateway",
        ),
        (
            HELD.replacen("workers:", "controller: { replicas: [lead] }\nworkers:", 1),
            "step 1 of the script: a held `send` under `controller`",
        ),
        (
            edited(REPORT_READ, "")
                .replacen(
                    "- wait: { ms: 5 }",
                    "- health: { worker: idle, serving: false }",
                    1,
                )
                .replacen("workers:", "controller: { replicas: [lead] }\nworkers:", 1),
            "step 2 of the script: `health` under `controller`",
        ),
        (
            edited(REPORT_READ, "")
                .replacen("- wait: { ms: 5 }", "- spec: { file: spec-2.yaml }", 1)
                .replacen("workers:", "controller: { replicas: [lead] }\nworkers:", 1),
            "step 2 of the script: `spec` under `controller`",
        ),
        (
            edited(REPORT_READ, "")
                .replacen("- wait: { ms: 5 }", "- spec: { file: spec-2.yaml }", 1)
                .replacen("workers:", "gateways: [g1, g2]\nworkers:", 1),
            "step 2 of the script: `spec` with more than one gateway",
        ),
        (
            top("not_under: [{ mode: controller, why: A reason. }]"),
            "entry 1 of `not_under`: `not_under` with axis keys",
        ),
        (worker("wire: grpc"), "workers of two wires"),
        (
            both_grpc("to: busy", "to: busy"),
            "a send `to` a gRPC worker",
        ),
        (
            both_grpc(
                "to: busy, count: 6, prompt_tokens: 16000",
                "count: 6, body: {}",
            ),
            "an open send of a `body` without `messages` to a gateway of gRPC workers",
        ),
        (worker("ranks: 2"), "the worker `idle`: `workers[].ranks`"),
        (
            worker("provider: openai"),
            "the worker `idle`: `workers[].provider` without `joins: later`",
        ),
        (
            worker("provider: openai\n    joins: later\n    wire: grpc"),
            "the worker `idle`: `workers[].provider` with `wire: grpc` or a `role`",
        ),
        (
            worker("provider: openai\n    joins: later\n    role: decode"),
            "the worker `idle`: `workers[].provider` with `wire: grpc` or a `role`",
        ),
        (
            worker("provider: openai").replacen(
                "workers:",
                "controller: { replicas: [lead] }\nworkers:",
                1,
            ),
            "`workers[].provider` under `controller`",
        ),
        (
            step("pause: idle"),
            "step 3 of the script: `pause` of a worker",
        ),
        (
            step("resume: idle"),
            "step 3 of the script: `resume` of a worker",
        ),
        (
            step("kill: { process: idle, at: before-renewal }"),
            "step 3 of the script: `kill` at a lease point",
        ),
        (
            step("reports: { worker: idle, muted: true }"),
            "step 3 of the script: `reports`",
        ),
        (
            step("load: { as: steady, rate: 30, via: g1, prompt_tokens: 8 }"),
            "step 3 of the script: `load`",
        ),
        (
            step("load_rate: { of: steady, rate: 60 }"),
            "step 3 of the script: `load_rate`",
        ),
        (step("end_load: steady"), "step 3 of the script: `end_load`"),
        (
            step("together: [{ send: { as: one } }, { send: { as: two } }]"),
            "step 3 of the script: `together`",
        ),
        (
            step("state_load: { worker: busy, rank: 1, load: { num_waiting_reqs: 8 } }"),
            "step 3 of the script: `state_load.rank`",
        ),
        (
            edited("at_once: true", "at_once: 512"),
            "step 4 of the script: `send.at_once` as a number",
        ),
        (
            until("report_read: every"),
            "step 2 of the script: `report_read: every`",
        ),
        (until("overloaded: 2"), "step 2 of the script: `overloaded`"),
        (until("leader: b"), "step 2 of the script: `leader`"),
        (
            until("answered: { of: steady, count: 60 }"),
            "step 2 of the script: `answered`",
        ),
        (
            until("ended: { of: backlog, count: 2 }"),
            "step 2 of the script: `ended`",
        ),
        (
            edited("worker: \"${idle}\" }", "policy: { not: controller } }"),
            "the map `{ not: x }`",
        ),
        (
            answers("still_open: 3"),
            "entry 1 of the expected answers: `answers.still_open`",
        ),
        (
            received("- received: { idle: 20, since: start }"),
            "entry 2 of the expected answers: `received.since`",
        ),
        (
            received("- received: { idle: 20, until: end }"),
            "entry 2 of the expected answers: `received.until`",
        ),
        (
            received("- peak: { idle: 4, fleet: { min: 1 }, since: start }"),
            "entry 2 of the expected answers: `peak`",
        ),
        (
            received("- received: { idle: 20 }\n    under: { gateways: 1 }\n    why: A reason."),
            "entry 2 of the expected answers: `under`",
        ),
        (
            received("- received: { idle: 20 }\n    why: A reason."),
            "entry 2 of the expected answers: `why`",
        ),
        (
            received("- received: { idle: 20, each: { max: 3 } }"),
            "entry 2 of the expected answers: `received.each`",
        ),
        (
            received("- received: { idle: 20, fleet: 20 }"),
            "entry 2 of the expected answers: `received.fleet`",
        ),
        (worker("ranks: ~"), "the worker `idle`: `workers[].ranks`"),
        (
            step("state_load: { worker: busy, rank: ~, load: { num_waiting_reqs: 8 } }"),
            "step 3 of the script: `state_load.rank`",
        ),
        (
            answers("still_open: ~"),
            "entry 1 of the expected answers: `answers.still_open`",
        ),
        (
            received("- received: { idle: 20 }\n    under: null"),
            "entry 2 of the expected answers: `under`",
        ),
        (
            received("- received: { idle: 20 }\n    why: ~"),
            "entry 2 of the expected answers: `why`",
        ),
    ];
    let check = |text: String, key: &str| {
        let refused = refusal(&text);
        assert!(
            refused.contains(&format!("{key} is not supported yet")),
            "{key}: {refused}"
        );
    };
    for (text, key) in cases {
        check(text, key);
    }
    for word in ["reports", "load", "load_rate", "end_load", "together"] {
        check(step(&format!("{word}: null")), &format!("`{word}`"));
    }
    for word in ["overloaded", "leader", "answered", "ended"] {
        check(until(&format!("{word}: ~")), &format!("`{word}`"));
    }
    check(received("- peak: null"), "`peak`");
}

#[test]
fn report_read_of_targets_a_named_gateway_on_multi_gateway_cells() {
    let ok = CELL
        .replacen("workers:", "gateways: [g1, g2]\nworkers:", 1)
        .replacen("worker: busy", "of: g2, worker: busy", 1);
    let cell = parse(&ok).expect("named report_read.of accepted");
    assert_eq!(
        cell.script[1],
        Step::Until(Until {
            condition: Condition::ReportRead(ReportRead::Worker(LoadRead {
                of: Some("g2".to_string()),
                worker: "busy".to_string(),
                running: Some(Bound::exactly(1)),
                waiting: Some(Bound {
                    min: Some(5),
                    max: None,
                }),
            })),
            within_ms: 2000,
        })
    );
    let bad = CELL
        .replacen("workers:", "gateways: [g1, g2]\nworkers:", 1)
        .replacen("worker: busy", "of: g9, worker: busy", 1);
    let err = refusal(&bad);
    assert!(err.contains("`report_read.of` names `g9`"), "{err}");
}

#[test]
fn a_header_or_a_label_written_twice_is_refused() {
    let headers = |rules: &str| edited("retry-after: { min: 1, max: 15 }", rules);
    let labels = |pairs: &str| edited("worker: \"${idle}\"", pairs);
    let repeated = "expect[0].answers.headers: `retry-after` is written twice";
    let cases = [
        (
            headers("retry-after: { min: 1, less_seconds_since: start }, retry-after: { min: 1 }"),
            repeated,
        ),
        (headers("Retry-After: \"7\", retry-after: \"8\""), repeated),
        (headers("retry-after: \"7\", RETRY-AFTER: \"8\""), repeated),
        (headers("Retry-After: \"7\", RETRY-AFTER: \"7\""), repeated),
        (headers("Retry-After: \"7\", retry-after: false"), repeated),
        (
            labels("worker: busy, worker: idle"),
            "expect[2].metric.labels: `worker` is written twice",
        ),
        (
            labels("worker: { not: busy }, worker: idle"),
            "the map `{ not: x }` is not supported yet",
        ),
    ];
    for (text, refused) in cases {
        let got = refusal(&text);
        assert!(got.contains(refused), "{refused}: {got}");
    }
    assert_eq!(
        parse(&edited("retry-after:", "Retry-After:")).unwrap(),
        parse(CELL).unwrap()
    );
    let cell = parse(&labels("worker: idle, Worker: busy")).unwrap();
    let Expectation::Metric(metric) = &cell.expect[2].expectation else {
        panic!("the third expectation is of a metric");
    };
    assert_eq!(metric.labels["worker"], "idle");
    assert_eq!(metric.labels["Worker"], "busy");
}

#[test]
fn reserved_count_keys_never_name_workers_even_when_null() {
    for name in ["since", "until", "each", "fleet"] {
        let refused = refusal(&edited("- name: idle", &format!("- name: {name}")));
        assert!(
            refused.contains(&format!("the worker name `{name}` is a word of the format")),
            "{name}: {refused}"
        );
        for counts in [
            format!("{{ idle: 20, {name}: ~ }}"),
            format!("{{ {name}: null }}"),
            format!("\n      {name}:"),
        ] {
            let text = edited("received: { idle: 20 }", &format!("received: {counts}"));
            assert_eq!(
                refusal(&text),
                format!("entry 2 of the expected answers: `received.{name}` is not supported yet"),
                "{counts}"
            );
        }
    }
}

#[test]
fn a_cell_file_reads_mutants_and_refuses_misused_ones() {
    let with_mutants = format!(
        "{CELL}\nmutants:\n  - name: pick-round-robin\n    spec:\n      profiles:\n        default:\n          score: null\n          pick: round-robin\n"
    );
    let cell = parse(&with_mutants).unwrap();
    assert_eq!(cell.mutants().len(), 1);
    assert_eq!(cell.mutants()[0].name, "pick-round-robin");
    assert_eq!(
        cell.mutants()[0].spec["profiles"]["default"]["pick"],
        json!("round-robin")
    );
    assert!(cell.mutants()[0].spec["profiles"]["default"]["score"].is_null());

    let cases = [
        ("mutants: null", "`mutants` is null"),
        ("mutants: []", "`mutants` names no mutant"),
        (
            "mutants: [{ name: Bad_Name, spec: { pick: a } }]",
            "the mutant name `Bad_Name` is not small letters, digits and dashes",
        ),
        (
            "mutants: [{ name: same, spec: { a: 1 } }, { name: same, spec: { a: 2 } }]",
            "two mutants are named `same`",
        ),
        (
            "mutants: [{ name: empty, spec: {} }]",
            "the mutant `empty`: `spec` changes nothing",
        ),
        (
            "mutants: [{ name: dup, spec: { pick: a, pick: b } }]",
            "the key `pick` is written twice",
        ),
        (
            "mutants: [{ name: extra, spec: { a: 1 }, bogus: true }]",
            "unknown field `bogus`",
        ),
        ("mutants: [{ name: no-spec }]", "missing field `spec`"),
    ];
    for (tail, expected) in cases {
        let got = refusal(&format!("{CELL}\n{tail}\n"));
        assert!(got.contains(expected), "{tail}: {got}");
    }
}

#[test]
fn answers_accepts_attempts_and_refuses_unbounded_or_shared_request_ids() {
    let with_attempts = edited(
        "took_ms: { max: 500 }",
        "took_ms: { max: 500 }\n      attempts: 1",
    );
    let cell = parse(&with_attempts).unwrap();
    let Expectation::Answers(answers) = &cell.expect[0].expectation else {
        panic!("the first expectation is of answers");
    };
    assert_eq!(answers.attempts, Some(Bound::exactly(1)));

    let zero_attempts = edited(
        "took_ms: { max: 500 }",
        "took_ms: { max: 500 }\n      attempts: 0",
    );
    assert!(parse(&zero_attempts).is_ok());

    let unbounded = edited(
        "took_ms: { max: 500 }",
        "took_ms: { max: 500 }\n      attempts: { min: 0 }",
    );
    assert_eq!(
        refusal(&unbounded),
        "entry 1 of the expected answers: `attempts` holds of every count"
    );

    let shared = edited(
        r#"headers: { x-key: "key-${n}" }"#,
        r#"headers: { x-key: "key-${n}", x-request-id: fixed }"#,
    )
    .replace(
        "took_ms: { max: 500 }",
        "took_ms: { max: 500 }\n      attempts: 1",
    );
    assert!(
        refusal(&shared).contains("sends one literal `x-request-id`"),
        "{}",
        refusal(&shared)
    );

    let distinct = edited(
        r#"headers: { x-key: "key-${n}" }"#,
        r#"headers: { x-key: "key-${n}", x-request-id: "req-${n}" }"#,
    )
    .replace(
        "took_ms: { max: 500 }",
        "took_ms: { max: 500 }\n      attempts: 1",
    );
    assert!(parse(&distinct).is_ok());
}

#[test]
fn answers_attempts_refuses_duplicate_x_request_id_across_sends() {
    for (name, yaml) in [
        (
            "two literal sends",
            "
shows: Duplicate x-request-id across sends.
workers: [{ name: a }]
script:
  - send: { as: first, headers: { x-request-id: fixed } }
  - send: { as: second, headers: { x-request-id: fixed } }
expect:
  - answers: { of: first, status: 200, attempts: 1 }
  - answers: { of: second, status: 200 }
",
        ),
        (
            "two templated sends",
            r#"
shows: Duplicate templated x-request-id across sends.
workers: [{ name: a }]
script:
  - send: { as: first, count: 2, headers: { x-request-id: "req-${n}" } }
  - send: { as: second, count: 2, headers: { x-request-id: "req-${n}" } }
expect:
  - answers: { of: first, status: 200, attempts: 1 }
  - answers: { of: second, status: 200 }
"#,
        ),
        (
            "templated collides with literal",
            r#"
shows: Templated x-request-id collides with literal in another send.
workers: [{ name: a }]
script:
  - send: { as: first, count: 2, headers: { x-request-id: "req-${n}" } }
  - send: { as: second, headers: { x-request-id: req-1 } }
expect:
  - answers: { of: first, status: 200, attempts: 1 }
  - answers: { of: second, status: 200 }
"#,
        ),
    ] {
        let err = parse(yaml).expect_err(name);
        let msg = format!("{err:#}");
        assert!(msg.contains("x-request-id"), "{name}: {msg}");
    }
}

#[test]
fn answers_attempts_on_grpc_refuses_shared_or_empty_body_rid() {
    for (name, yaml) in [
        (
            "single send shared literal rid",
            "
shows: gRPC shared rid in one send.
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: plain
      count: 2
      path: /generate
      body: { model: mock-model, rid: talk-1, text: hello }
expect:
  - answers: { of: plain, status: 200, attempts: 1 }
",
        ),
        (
            "cross-send shared rid",
            "
shows: gRPC shared rid across sends.
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: first
      path: /generate
      body: { model: mock-model, rid: talk-1, text: hello }
  - send:
      as: second
      path: /generate
      body: { model: mock-model, rid: talk-1, text: hello }
expect:
  - answers: { of: first, status: 200, attempts: 1 }
  - answers: { of: second, status: 200 }
",
        ),
        (
            "empty body rid on grpc",
            r#"
shows: gRPC empty rid.
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: plain
      path: /generate
      body: { model: mock-model, rid: "", text: hello }
expect:
  - answers: { of: plain, status: 200, attempts: 1 }
"#,
        ),
        (
            "rid collides with x-request-id across sends on grpc",
            "
shows: gRPC rid collides with another send x-request-id.
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: first
      path: /generate
      body: { model: mock-model, rid: talk-1, text: hello }
  - send:
      as: second
      headers: { x-request-id: talk-1 }
expect:
  - answers: { of: first, status: 200, attempts: 1 }
  - answers: { of: second, status: 200 }
",
        ),
    ] {
        let err = parse(yaml).expect_err(name);
        let msg = format!("{err:#}");
        assert!(msg.contains("body.rid"), "{name}: {msg}");
    }

    parse(
        r#"
shows: gRPC distinct rids.
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: plain
      count: 2
      path: /generate
      body: { model: mock-model, rid: "talk-${n}", text: hello }
expect:
  - answers: { of: plain, status: 200, attempts: 1 }
"#,
    )
    .unwrap();
    parse(
        "
shows: HTTP shared rid still has unique x-request-id.
workers: [{ name: a }]
script:
  - send:
      as: plain
      count: 2
      body: { model: mock-model, rid: talk-1, messages: [{ role: user, content: hello }] }
expect:
  - answers: { of: plain, status: 200, attempts: 1 }
",
    )
    .unwrap();
}

#[test]
fn answers_attempts_on_grpc_refuses_overlapping_derived_wire_ids() {
    for (name, yaml) in [
        (
            "literal job vs literal job-p0",
            "
shows: Overlapping gRPC batch derived wire ID.
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: batch, headers: { x-request-id: job } }
  - send: { as: other, headers: { x-request-id: job-p0 } }
expect:
  - answers: { of: batch, status: 200, attempts: 1 }
  - answers: { of: other, status: 200 }
",
        ),
        (
            "literal job vs templated job-p${n}",
            r#"
shows: Overlapping templated gRPC batch derived wire ID.
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: batch, headers: { x-request-id: job } }
  - send: { as: other, count: 2, headers: { x-request-id: "job-p${n}" } }
expect:
  - answers: { of: other, status: 200, attempts: 1 }
  - answers: { of: batch, status: 200 }
"#,
        ),
        (
            "literal job vs literal job-prefill",
            "
shows: Overlapping gRPC pair derived wire ID.
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: pair, headers: { x-request-id: job } }
  - send: { as: other, headers: { x-request-id: job-prefill } }
expect:
  - answers: { of: pair, status: 200, attempts: 1 }
  - answers: { of: other, status: 200 }
",
        ),
    ] {
        let err = parse(yaml).expect_err(name);
        let msg = format!("{err:#}");
        assert!(msg.contains("job"), "{name}: {msg}");
    }

    parse(
        "
shows: HTTP job and job-p0 stay distinct.
workers: [{ name: a }]
script:
  - send: { as: batch, headers: { x-request-id: job } }
  - send: { as: other, headers: { x-request-id: job-p0 } }
expect:
  - answers: { of: batch, status: 200, attempts: 1 }
  - answers: { of: other, status: 200, attempts: 1 }
",
    )
    .unwrap();
}

#[test]
fn answers_attempts_refuses_colliding_or_unverified_templates_above_expand_limit() {
    for (name, yaml) in [
        (
            "cross-send collision exclusively at index 4096",
            r#"
shows: Two 4097-request sends colliding only at index 4096.
workers: [{ name: a }]
script:
  - send: { as: first, count: 4097, headers: { x-request-id: "${n}-4096" } }
  - send: { as: second, count: 4097, headers: { x-request-id: "4096-${n}" } }
expect:
  - answers: { of: first, status: 200, attempts: 1 }
  - answers: { of: second, status: 200 }
"#,
        ),
        (
            "same-send cross-index collision exclusively at index 4096",
            r#"
shows: One 4097-request gRPC send colliding across indices at 4096.
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: plain
      count: 4097
      path: /generate
      headers: { x-request-id: "${n}-4095" }
      body: { model: mock-model, rid: "4096-${n}", text: hello }
expect:
  - answers: { of: plain, status: 200, attempts: 1 }
"#,
        ),
        (
            "same-send cross-index collision where both indices exceed 4095",
            r#"
shows: One 4098-request gRPC send colliding across indices 4096 and 4097.
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: plain
      count: 4098
      path: /generate
      headers: { x-request-id: "${n}-4097" }
      body: { model: mock-model, rid: "4096-${n}", text: hello }
expect:
  - answers: { of: plain, status: 200, attempts: 1 }
"#,
        ),
    ] {
        let err = parse(yaml).expect_err(name);
        let msg = format!("{err:#}");
        assert!(msg.contains("4096"), "{name}: {msg}");
    }

    parse(
        r#"
shows: Disjoint small-vs-large templated sends on HTTP stay valid.
workers: [{ name: a }]
script:
  - send: { as: small, count: 4, headers: { x-request-id: "a-${n}" } }
  - send: { as: large, count: 5000, headers: { x-request-id: "b-${n}" } }
expect:
  - answers: { of: small, status: 200, attempts: 1 }
  - answers: { of: large, status: 200 }
"#,
    )
    .unwrap();
}

#[test]
fn answers_attempts_checks_custom_request_id_headers() {
    let err = parse(
        "
shows: Open and checked sends sharing a custom request-id header are refused.
gateway:
  args: [--request-id-headers, x-correlation-id]
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: hold, open: true, headers: { x-correlation-id: alpha } }
  - send: { as: probe, headers: { x-correlation-id: alpha } }
expect:
  - answers: { of: probe, status: 200, attempts: 1 }
",
    )
    .expect_err("shared custom request-id header must be refused");
    let msg = format!("{err:#}");
    assert!(msg.contains("alpha"), "{msg}");
}

#[test]
fn answers_attempts_honors_harness_injected_headers_in_request_id_precedence() {
    let err = parse(
        "
shows: Harness-injected content-type takes precedence over later custom request-id headers.
gateway:
  args: [--request-id-headers, content-type, x-correlation-id]
workers: [{ name: a, wire: grpc }]
script:
  - send:
      as: hold
      open: true
      headers:
        x-request-id: application/json
        x-correlation-id: alpha
  - send: { as: probe }
expect:
  - answers: { of: probe, status: 200, attempts: 1 }
",
    )
    .expect_err("implicit content-type header collision must be refused");
    let msg = format!("{err:#}");
    assert!(msg.contains("application/json"), "{msg}");
}

#[test]
fn in_turn_on_a_pair_holds_request_ids_to_the_rules_of_attempts() {
    let pair = "
shows: A pair whose prefill turns are read from each request's receipts.
workers:
  - { name: p1, role: prefill, wire: grpc }
  - { name: d1, role: decode, wire: grpc }
script:
  - send: { as: batch, headers: { x-request-id: job } }
  - send: { as: other, headers: { x-request-id: job-p0 } }
expect:
  - answers: { of: batch, status: 200, in_turn: true }
  - answers: { of: other, status: 200 }
";
    let shared = "entry 1 of the expected answers: the send `batch` shares \
                  `job-p0 (derived from `job`)` (`x-request-id`) with send `other` (`x-request-id`)";
    assert_eq!(
        refusal(pair),
        format!("{shared}, so `in_turn` cannot tell their requests apart")
    );
    assert_eq!(
        refusal(&pair.replace("in_turn: true", "in_turn: true, attempts: 2")),
        format!("{shared}, so `attempts` cannot tell their requests apart")
    );
    // Prefill counts and `one_worker` check receipts in the run; only the run knows single-worker routes.
    parse(&pair.replace("in_turn: true", "worker: { p1: 1 }")).unwrap();
    parse(&pair.replace("in_turn: true", "one_worker: true")).unwrap();
    // Without `in_turn: true`, or with single workers, no receipt is read.
    parse(&pair.replace(", in_turn: true", "")).unwrap();
    parse(
        &pair
            .replace("role: prefill, ", "")
            .replace("role: decode, ", ""),
    )
    .unwrap();
}

#[test]
fn membership_steps_and_joins_check_worker_lifecycle_and_mode() {
    let valid = "
shows: A cell with join, kill, restart, replace and leave.
workers:
  - name: a
    joins: at-start
  - name: b
    joins: later
script:
  - send: { as: first }
  - join: b
  - send: { as: second, to: b, body: { prompt: \"${b}\" } }
  - kill: b
  - restart: b
  - state_load: { worker: b, load: { num_waiting_reqs: 1 } }
  - kill: b
  - replace: b
  - send: { as: after_replace, to: b }
  - kill: a
  - leave: a
  - send: { as: third }
expect:
  - answers: { of: first, status: 200 }
  - answers: { of: second, status: 200 }
  - answers: { of: after_replace, status: 200 }
  - answers: { of: third, status: 200 }
  - received: { a: 1, b: 1 }
";
    parse(valid).unwrap();

    let valid_controller = "
shows: Membership under controller.
controller: { replicas: [lead] }
workers:
  - name: a
  - name: b
    joins: later
script:
  - join: b
  - replace: a
  - kill: b
  - leave: b
  - send: { as: s }
expect:
  - answers: { of: s, status: 200 }
";
    parse(valid_controller).unwrap();

    let valid_grpc = "
shows: Membership over gRPC.
workers:
  - name: a
    wire: grpc
  - name: b
    wire: grpc
    joins: later
script:
  - join: b
  - replace: a
  - kill: a
  - restart: a
  - leave: b
  - send: { as: s }
expect:
  - answers: { of: s, status: 200 }
";
    parse(valid_grpc).unwrap();

    let cases = [
        (
            "shows: Null joins.\nworkers: [{ name: a, joins: ~ }]\nscript: [{ send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "the worker `a`: `joins` is null",
        ),
        (
            "shows: Null provider.\nworkers: [{ name: a, provider: ~ }]\nscript: [{ send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "the worker `a`: `provider` is null",
        ),
        (
            "shows: No start worker.\nworkers: [{ name: a, joins: later }]\nscript: [{ join: a }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "`workers` has no worker that starts at the start",
        ),
        (
            "shows: Unjoined later worker.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "the worker `b` states `joins: later`, and no `join` step joins it",
        ),
        (
            "shows: Join at-start.\nworkers: [{ name: a }]\nscript: [{ join: a }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the worker `a` does not state `joins: later`",
        ),
        (
            "shows: Join twice.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ join: b }, { join: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 2 of the script: the worker `b` has already joined",
        ),
        (
            "shows: Leave twice.\nworkers: [{ name: a }, { name: b }]\nscript: [{ leave: b }, { leave: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 2 of the script: the worker `b` has already left",
        ),
        (
            "shows: Leave before join.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ leave: b }, { join: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the worker `b` has not joined yet",
        ),
        (
            "shows: Restart before join.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ restart: b }, { join: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the worker `b` has not joined yet",
        ),
        (
            "shows: Restart gateway.\nworkers: [{ name: a }]\nscript: [{ restart: gateway }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: `restart` of a gateway without `controller` is not supported yet",
        ),
        (
            "shows: Send to unjoined.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ send: { as: s, to: b } }, { join: b }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the worker `b` has not joined yet",
        ),
        (
            "shows: Placeholder of unjoined.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ send: { as: s, headers: { x-w: \"${b}\" } } }, { join: b }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the placeholder `${b}`: the worker `b` has not joined yet",
        ),
        (
            "shows: Body placeholder of unjoined.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ send: { as: s, body: { prompt: \"${b}\" } } }, { join: b }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the placeholder `${b}`: the worker `b` has not joined yet",
        ),
        (
            "shows: Inline metric placeholder of unjoined.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ until: { metric: { name: 'smg_worker_requests_total{worker=\"${b}\"} - smg_worker_requests_total', labels: { worker: \"${a}\" }, is: 0 } } }, { join: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the placeholder `${b}`: the worker `b` has not joined yet",
        ),
        (
            "shows: State load on unjoined.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ state_load: { worker: b, load: { num_waiting_reqs: 1 } } }, { join: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the worker `b` has not joined yet",
        ),
        (
            "shows: Report read after leave.\nworkers: [{ name: a }, { name: b }]\nscript: [{ leave: b }, { until: { report_read: { worker: b, running: 0 } } }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 2 of the script: the worker `b` has left",
        ),
        (
            "shows: Kill twice.\nworkers: [{ name: a }]\nscript: [{ kill: a }, { kill: a }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 2 of the script: the worker `a` is already stopped",
        ),
        (
            "shows: Kill before join.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ kill: b }, { join: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the worker `b` has not joined yet",
        ),
        (
            "shows: Kill gateway.\nworkers: [{ name: a }]\nscript: [{ kill: gateway }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: `kill` of a gateway without `controller` is not supported yet",
        ),
        (
            "shows: Replace controller.\ncontroller: { replicas: [lead] }\nworkers: [{ name: a }]\nscript: [{ replace: lead }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: `replace` of a controller replica is not supported yet",
        ),
        (
            "shows: Replace gateway.\nworkers: [{ name: a }]\nscript: [{ replace: gateway }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: `replace` of a gateway without `controller` is not supported yet",
        ),
        (
            "shows: Replace before join.\nworkers: [{ name: a }, { name: b, joins: later }]\nscript: [{ replace: b }, { join: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 1 of the script: the worker `b` has not joined yet",
        ),
        (
            "shows: Replace after leave.\nworkers: [{ name: a }, { name: b }]\nscript: [{ leave: b }, { replace: b }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 2 of the script: the worker `b` has already left",
        ),
        (
            "shows: State load after kill.\nworkers: [{ name: a }]\nscript: [{ kill: a }, { state_load: { worker: a, load: { num_waiting_reqs: 1 } } }, { send: { as: s } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 2 of the script: the worker `a` is not running",
        ),
        (
            "shows: Direct send after kill.\nworkers: [{ name: a }]\nscript: [{ kill: a }, { send: { as: s, to: a } }]\nexpect: [{ answers: { of: s, status: 200 } }]",
            "step 2 of the script: the worker `a` is not running",
        ),
        (
            "shows: Null join.\nworkers: [{ name: a }]\nscript: [{ join: null }]\nexpect: [{ received: { a: 0 } }]",
            "a step is one of",
        ),
        (
            "shows: Null leave.\nworkers: [{ name: a }]\nscript: [{ leave: null }]\nexpect: [{ received: { a: 0 } }]",
            "a step is one of",
        ),
        (
            "shows: Null restart.\nworkers: [{ name: a }]\nscript: [{ restart: null }]\nexpect: [{ received: { a: 0 } }]",
            "a step is one of",
        ),
        (
            "shows: Null replace.\nworkers: [{ name: a }]\nscript: [{ replace: null }]\nexpect: [{ received: { a: 0 } }]",
            "a step is one of",
        ),
        (
            "shows: Null kill.\nworkers: [{ name: a }]\nscript: [{ kill: null }]\nexpect: [{ received: { a: 0 } }]",
            "a step is one of",
        ),
    ];
    for (text, want) in cases {
        let got = refusal(text);
        assert!(got.contains(want), "want `{want}`, got `{got}`");
    }
}

#[test]
fn a_spec_step_reads_its_file_and_refused_flag() {
    let accepted = parse(&edited(
        "- wait: { ms: 5 }",
        "- spec: { file: spec-2.yaml }",
    ))
    .unwrap();
    assert_eq!(
        accepted.script[2],
        Step::Spec(SpecChange {
            file: "spec-2.yaml".to_string(),
            refused: false,
        })
    );
    let refused = parse(&edited(
        "- wait: { ms: 5 }",
        "- spec: { file: bad.yaml, refused: true }",
    ))
    .unwrap();
    assert_eq!(
        refused.script[2],
        Step::Spec(SpecChange {
            file: "bad.yaml".to_string(),
            refused: true,
        })
    );
}

#[test]
fn a_misused_spec_step_is_refused_by_name() {
    let step = |words: &str| edited("- wait: { ms: 5 }", &format!("- {words}"));
    for (words, named) in [
        ("spec: null", "a step is one of"),
        ("spec: {}", "missing field `file`"),
        (
            "spec: { file: spec-2.yaml, extra: true }",
            "unknown field `extra`",
        ),
        (
            "spec: { file: \"\" }",
            "`spec.file` must be a plain file name",
        ),
        ("spec: { file: . }", "`spec.file` must be a plain file name"),
        (
            "spec: { file: .. }",
            "`spec.file` must be a plain file name",
        ),
        (
            "spec: { file: ../spec.yaml }",
            "`spec.file` must be a plain file name",
        ),
        (
            "spec: { file: sub/spec.yaml }",
            "`spec.file` must be a plain file name",
        ),
        (
            "spec: { file: /spec.yaml }",
            "`spec.file` must be a plain file name",
        ),
        (
            "spec: { file: spec.yaml/ }",
            "`spec.file` must be a plain file name",
        ),
        (
            "spec: { file: cell.yaml }",
            "`spec.file` cannot name `cell.yaml`",
        ),
    ] {
        let got = refusal(&step(words));
        assert!(got.contains(named), "{words}: {got}");
    }
}

#[test]
fn load_reads_referenced_spec_files_and_tracks_final_spec() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("spec/case");
    fs::create_dir_all(&dir).unwrap();
    let cell_yaml = "
shows: A spec change.
workers: [{ name: a }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
  - spec: { file: bad.yaml, refused: true }
expect:
  - answers: { of: one, status: 200 }
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"first\n").unwrap();
    fs::write(dir.join("spec-2.yaml"), b"second\n").unwrap();
    let missing = format!("{:#}", load(root.path(), &dir).unwrap_err());
    assert!(missing.contains("bad.yaml"), "{missing}");

    fs::write(dir.join("bad.yaml"), b"broken\n").unwrap();
    let mut loaded = load(root.path(), &dir).unwrap();
    assert_eq!(loaded.specs["spec-2.yaml"], b"second\n");
    assert_eq!(loaded.specs["bad.yaml"], b"broken\n");
    assert_eq!(loaded.final_spec(), Some(b"second\n".as_slice()));
    assert_eq!(
        loaded.files(),
        vec![
            dir.join(CELL_FILE),
            dir.join(SPEC_FILE),
            dir.join("bad.yaml"),
            dir.join("spec-2.yaml"),
        ]
    );
    loaded.specs.remove("spec-2.yaml");
    assert_eq!(loaded.final_spec(), None);
}

#[test]
fn load_refuses_a_spec_step_that_repeats_the_spec_in_force() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("spec/repeat");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join(SPEC_FILE), b"first\n").unwrap();
    fs::write(dir.join("spec-2.yaml"), b"second\n").unwrap();
    fs::write(dir.join("bad.yaml"), b"broken\n").unwrap();
    let write_script = |steps: &str| {
        let cell_yaml = format!(
            "shows: Repeated spec.\nworkers: [{{ name: a }}]\nscript:\n  - send: {{ as: one }}\n\
             {steps}expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
        );
        fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    };

    for (steps, step_no, file) in [
        ("  - spec: { file: spec.yaml }\n", "step 2", "spec.yaml"),
        (
            "  - spec: { file: bad.yaml, refused: true }\n  - spec: { file: spec.yaml }\n",
            "step 3",
            "spec.yaml",
        ),
        (
            "  - spec: { file: spec-2.yaml }\n  - spec: { file: spec-2.yaml }\n",
            "step 3",
            "spec-2.yaml",
        ),
    ] {
        write_script(steps);
        let error = format!("{:#}", load(root.path(), &dir).unwrap_err());
        assert!(
            error.contains("the cell spec/repeat")
                && error.contains(step_no)
                && error.contains(file)
                && error.contains("spec in force"),
            "{steps}: {error}"
        );
    }

    write_script("  - spec: { file: spec-2.yaml }\n  - spec: { file: spec.yaml }\n");
    let loaded = load(root.path(), &dir).unwrap();
    assert_eq!(loaded.specs[SPEC_FILE], b"first\n");
}

#[test]
fn load_refuses_canonical_noop_spec_edits_and_allows_malformed_refusals() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("spec/canonical");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join(SPEC_FILE),
        b"apiVersion: grand-central/v1\ngeneration: 1\nprofiles: { rr: { pick: round-robin } }\n",
    )
    .unwrap();
    let write_cell = |file: &str, refused: bool| {
        let cell_yaml = format!(
            "shows: Canonical spec edit.\nworkers: [{{ name: a }}]\nscript:\n\
             \x20 - send: {{ as: one }}\n  - spec: {{ file: {file}, refused: {refused} }}\n\
             expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
        );
        fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    };

    for (file, body) in [
        (
            "comment.yaml",
            "# comment only\napiVersion: grand-central/v1\ngeneration: 1\nprofiles: { rr: { pick: round-robin } }\n",
        ),
        (
            "order.yaml",
            "profiles:\n  rr:\n    pick: round-robin\napiVersion: grand-central/v1\ngeneration: 1\n",
        ),
        (
            "gen.yaml",
            "apiVersion: grand-central/v1\ngeneration: 2\nprofiles: { rr: { pick: round-robin } }\n",
        ),
        (
            "no-gen.yaml",
            "apiVersion: grand-central/v1\nprofiles: { rr: { pick: round-robin } }\n",
        ),
    ] {
        fs::write(dir.join(file), body).unwrap();
        write_cell(file, false);
        let error = format!("{:#}", load(root.path(), &dir).unwrap_err());
        assert!(
            error.contains("the cell spec/canonical")
                && error.contains("step 2")
                && error.contains(file)
                && error.contains("spec in force"),
            "{file}: {error}"
        );
    }

    for (file, body) in [
        ("bad-syntax.yaml", "broken: [\n"),
        (
            "bad-gen.yaml",
            "apiVersion: grand-central/v1\ngeneration: -1\nprofiles: { rr: { pick: round-robin } }\n",
        ),
        (
            "str-gen.yaml",
            "apiVersion: grand-central/v1\ngeneration: \"two\"\nprofiles: { rr: { pick: round-robin } }\n",
        ),
        (
            "dup-key.yaml",
            "apiVersion: grand-central/v1\napiVersion: grand-central/v1\nprofiles: { rr: { pick: round-robin } }\n",
        ),
    ] {
        fs::write(dir.join(file), body).unwrap();
        write_cell(file, true);
        load(root.path(), &dir).unwrap_or_else(|e| panic!("{file} should load: {e:#}"));
    }
}

#[test]
fn load_normalizes_view_runtimes_alias_and_empty_optional_sections() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("spec/alias");
    fs::create_dir_all(&dir).unwrap();
    let write_cell = |file: &str, refused: bool| {
        let cell_yaml = format!(
            "shows: Canonical alias and default sections.\nworkers: [{{ name: a }}]\nscript:\n\
             \x20 - send: {{ as: one }}\n  - spec: {{ file: {file}, refused: {refused} }}\n\
             expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
        );
        fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    };

    fs::write(
        dir.join(SPEC_FILE),
        b"apiVersion: smg.policy/v1\nview:\n  engines: [sglang]\nprofiles: { rr: { pick: round-robin } }\n",
    )
    .unwrap();
    for (file, body) in [
        (
            "runtimes.yaml",
            "apiVersion: smg.policy/v1\nview:\n  runtimes: [sglang]\nprofiles: { rr: { pick: round-robin } }\n",
        ),
        (
            "empty-sections.yaml",
            "apiVersion: smg.policy/v1\nview:\n  engines: [sglang]\nadmissions: {}\nbindings: []\nprofiles: { rr: { pick: round-robin } }\n",
        ),
    ] {
        fs::write(dir.join(file), body).unwrap();
        write_cell(file, false);
        let error = format!("{:#}", load(root.path(), &dir).unwrap_err());
        assert!(
            error.contains("the cell spec/alias")
                && error.contains("step 2")
                && error.contains(file)
                && error.contains("spec in force"),
            "{file}: {error}"
        );
    }

    fs::write(
        dir.join("both-keys.yaml"),
        "apiVersion: smg.policy/v1\nview:\n  engines: [sglang]\n  runtimes: [sglang]\nprofiles: { rr: { pick: round-robin } }\n",
    )
    .unwrap();
    write_cell("both-keys.yaml", true);
    load(root.path(), &dir).unwrap_or_else(|e| panic!("both-keys.yaml should load: {e:#}"));

    fs::write(
        dir.join(SPEC_FILE),
        b"apiVersion: smg.policy/v1\nprofiles: { rr: { pick: round-robin } }\n",
    )
    .unwrap();
    fs::write(
        dir.join("empty-view.yaml"),
        "apiVersion: smg.policy/v1\nview: {}\nprofiles: { rr: { pick: round-robin } }\n",
    )
    .unwrap();
    write_cell("empty-view.yaml", false);
    let error = format!("{:#}", load(root.path(), &dir).unwrap_err());
    assert!(
        error.contains("empty-view.yaml") && error.contains("spec in force"),
        "empty-view.yaml: {error}"
    );

    fs::write(
        dir.join("empty-profiles.yaml"),
        "apiVersion: smg.policy/v1\nprofiles: {}\n",
    )
    .unwrap();
    write_cell("empty-profiles.yaml", true);
    load(root.path(), &dir).unwrap_or_else(|e| panic!("empty-profiles.yaml should load: {e:#}"));
}

#[test]
fn load_allows_locally_tagged_key_and_value_refusal_fixtures() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("spec/tagged");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join(SPEC_FILE),
        b"apiVersion: smg.policy/v1\nprofiles: { rr: { pick: round-robin } }\n",
    )
    .unwrap();
    let write_cell = |file: &str| {
        let cell_yaml = format!(
            "shows: Tagged YAML refusal fixture.\nworkers: [{{ name: a }}]\nscript:\n\
             \x20 - send: {{ as: one }}\n  - spec: {{ file: {file}, refused: true }}\n\
             expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
        );
        fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    };

    for (file, body) in [
        (
            "tagged-key.yaml",
            "apiVersion: smg.policy/v1\nprofiles: { rr: { !mine pick: round-robin } }\n",
        ),
        (
            "tagged-root-key.yaml",
            "apiVersion: smg.policy/v1\n!mine generation: 1\nprofiles: { rr: { pick: round-robin } }\n",
        ),
        (
            "tagged-value.yaml",
            "apiVersion: smg.policy/v1\nprofiles: { rr: { pick: !mine round-robin } }\n",
        ),
    ] {
        let err = format!("{:#}", read_spec(body.as_bytes()).unwrap_err());
        assert!(
            err.contains("the tag `!mine` is none JSON writes"),
            "{file}: {err}"
        );
        fs::write(dir.join(file), body).unwrap();
        write_cell(file);
        load(root.path(), &dir).unwrap_or_else(|e| panic!("{file} should load: {e:#}"));
    }
}

#[test]
fn a_cells_gateway_args_that_repeat_a_harness_flag_are_refused() {
    let cases = [
        ("--port, \"8080\"", "`gateway.args` names `--port`: the harness sets it"),
        ("--port=8080", "`gateway.args` names `--port`: the harness sets it"),
        (
            "--worker-urls, \"http://127.0.0.1:9\"",
            "`gateway.args` names `--worker-urls`: the harness sets it",
        ),
        (
            "--worker-urls=http://127.0.0.1:9",
            "`gateway.args` names `--worker-urls`: the harness sets it",
        ),
        ("--host, 127.0.0.1", "`gateway.args` names `--host`: the harness sets it"),
        (
            "--prometheus-host, 127.0.0.1",
            "`gateway.args` names `--prometheus-host`: the harness sets it",
        ),
        (
            "--prometheus-port, \"9090\"",
            "`gateway.args` names `--prometheus-port`: the harness sets it",
        ),
        (
            "--grand-central, off",
            "`gateway.args` names `--grand-central`: the harness sets it",
        ),
        (
            "--policy-controller, off",
            "`gateway.args` names `--policy-controller`: the harness sets `--grand-central`",
        ),
        (
            "--policy-spec, other.yaml",
            "`gateway.args` names `--policy-spec`: the harness sets it",
        ),
        (
            "--debug-headers",
            "`gateway.args` names `--debug-headers`: the harness sets it",
        ),
        (
            "--load-monitor-interval-ms, \"500\"",
            "`gateway.args` names `--load-monitor-interval-ms`: the harness sets it",
        ),
        (
            "--load-monitor-interval, \"5\"",
            "`gateway.args` names `--load-monitor-interval`: the harness sets `--load-monitor-interval-ms`",
        ),
        (
            "--grand-central-address, 127.0.0.1:9",
            "`gateway.args` names `--grand-central-address`: the harness sets it",
        ),
    ];
    for (args, expected) in cases {
        let text = edited("args: [--log-level, debug]", &format!("args: [{args}]"));
        let refused = refusal(&text);
        assert!(refused.contains(expected), "{args}: {refused}");
    }
    let prefixed = edited(
        "args: [--log-level, debug]",
        "args: [--grand-central-answer-wait-ms, \"50\"]",
    );
    parse(&prefixed).unwrap();
}

/// On a standalone gateway `--worker-urls` is last before the cell's args, and clap would take a
/// bare first word as another worker URL.
#[test]
fn a_cells_gateway_args_must_start_with_a_flag() {
    for (args, first) in [
        ("\"http://127.0.0.1:9\"", "http://127.0.0.1:9"),
        (
            "\"http://127.0.0.1:9\", --log-level, debug",
            "http://127.0.0.1:9",
        ),
        ("\"-\"", "-"),
        ("\"--\"", "--"),
        ("\"\"", ""),
    ] {
        let text = edited("args: [--log-level, debug]", &format!("args: [{args}]"));
        let refused = refusal(&text);
        let expected = format!(
            "`gateway.args` starts with `{first}`, not a flag: the gateway would read it as a value of the harness's last flag"
        );
        assert!(refused.contains(&expected), "{args}: {refused}");
    }
}

#[test]
fn not_under_accepts_neighbouring_spec_files() {
    let text = edited(
        "workers:",
        "not_under:\n  - file: least-requests.yaml\n    why: Counts requests in flight rather than sessions.\n  - file: round-robin.yaml\nworkers:",
    );
    let cell = parse(&text).expect("`not_under` with a neighbouring spec file should parse");
    let files: Vec<&str> = cell.not_under_files().collect();
    assert_eq!(files, vec!["least-requests.yaml", "round-robin.yaml"]);
    let entries = cell.not_under.flatten().expect("`not_under` entries");
    assert_eq!(
        entries[0].why.as_ref().and_then(Option::as_deref),
        Some("Counts requests in flight rather than sessions.")
    );
    assert_eq!(entries[1].why, None);
}

#[test]
fn not_under_specs_are_loaded_and_checked_against_spec_yaml() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("scorers/demo");
    fs::create_dir_all(&dir).unwrap();
    let cell_yaml = "
shows: A scorer cell.
not_under:
  - file: neighbor.yaml
    why: Uses a sibling scorer.
workers: [{ name: a }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    let primary = "apiVersion: smg.policy/v1\nprofiles: { default: { score: [fewest-sessions], pick: best } }\n";
    let neighbor = "apiVersion: smg.policy/v1\nprofiles: { default: { score: [least-requests], pick: best } }\n";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), primary).unwrap();
    fs::write(dir.join("neighbor.yaml"), neighbor).unwrap();

    let mut loaded = load(root.path(), &dir).unwrap();
    assert_eq!(loaded.specs["neighbor.yaml"], neighbor.as_bytes());
    assert!(loaded.files().contains(&dir.join("neighbor.yaml")));
    loaded.check().unwrap();

    loaded.specs.remove("neighbor.yaml");
    let err = format!("{:#}", loaded.check().unwrap_err());
    assert!(err.contains("loaded no spec file `neighbor.yaml`"), "{err}");

    fs::write(dir.join("neighbor.yaml"), format!("# comment\n{primary}")).unwrap();
    let err = format!("{:#}", load(root.path(), &dir).unwrap_err());
    assert!(err.contains("matches `spec.yaml`"), "{err}");

    fs::write(
        dir.join("neighbor.yaml"),
        "apiVersion: !bad smg.policy/v1\n",
    )
    .unwrap();
    let err = format!("{:#}", load(root.path(), &dir).unwrap_err());
    assert!(err.contains("not a valid YAML spec"), "{err}");

    fs::remove_file(dir.join("neighbor.yaml")).unwrap();
    let err = format!("{:#}", load(root.path(), &dir).unwrap_err());
    assert!(err.contains("neighbor.yaml"), "{err}");
}

#[test]
fn not_under_refuses_null_axis_and_why_keys() {
    let top = |line: &str| edited("workers:", &format!("{line}\nworkers:"));
    for (text, want) in [
        (
            top("not_under: [{ file: other.yaml, mode: ~ }]"),
            "entry 1 of `not_under`: cannot combine `file` with axis keys",
        ),
        (
            top("not_under: [{ mode: ~ }]"),
            "entry 1 of `not_under`: `not_under` with axis keys is not supported yet",
        ),
        (
            top("not_under: [{ file: other.yaml, why: ~ }]"),
            "entry 1 of `not_under`: `why` is null",
        ),
        (
            top("not_under: [{ file: ~ }]"),
            "entry 1 of `not_under`: `file` is null",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn marks_end_order_and_less_seconds_since_are_validated_at_load() {
    let valid = "
shows: Relative time bounds.
workers: [{ name: a }]
script:
  - mark: start
  - send: { as: ahead, open: true }
  - send: { as: mixed, count: 2, at_once: true }
  - send: { as: behind }
expect:
  - answers: { of: mixed, status: { 200: 1, 429: 1 } }
  - answers:
      of: mixed
      only: 429
      status: 429
      headers: { retry-after: { min: 30, max: 30, less_seconds_since: start } }
      ended_before: { of: mixed, status: 200 }
  - answers: { of: behind, status: 200, ended_after: ahead }
";
    parse(valid).unwrap();

    for (text, want) in [
        (
            valid.replace("- mark: start", "- mark: BadName"),
            "the mark name `BadName` is not small letters, digits and dashes",
        ),
        (
            valid.replace("- mark: start", "- mark: start\n  - mark: start"),
            "two marks are named `start`",
        ),
        (
            valid.replace("less_seconds_since: start", "less_seconds_since: ~"),
            "`less_seconds_since` of the header `retry-after` is null",
        ),
        (
            valid.replace(
                "min: 30, max: 30, less_seconds_since: start",
                "max: 30, less_seconds_since: start",
            ),
            "names `less_seconds_since` without `min`",
        ),
        (
            valid.replace("less_seconds_since: start", "less_seconds_since: gone"),
            "no mark is named `gone`",
        ),
        (
            valid.replace("  - mark: start\n", "").replace(
                "  - send: { as: behind }\n",
                "  - mark: start\n  - send: { as: behind }\n",
            ),
            "the mark `start` stands after the send `mixed`",
        ),
        (
            valid.replace("ended_after: ahead", "ended_after: ~"),
            "`answers.ended_after` is null",
        ),
        (
            valid.replace("ended_after: ahead", "ended_after: gone"),
            "`answers.ended_after` names no send `gone`",
        ),
        (
            valid.replace(
                "ended_after: ahead",
                "ended_after: { of: ahead, status: 200 }",
            ),
            "reads status 200 of `ahead`, which stays open",
        ),
        (
            valid.replace("ended_after: ahead", "ended_after: behind"),
            "`answers.ended_after` compares `behind` with itself",
        ),
        (
            valid.replace(
                "ended_before: { of: mixed, status: 200 }",
                "ended_before: { of: mixed, status: 429 }",
            ),
            "`answers.ended_before` compares `mixed` with itself",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn prefill_and_decode_worker_roles_are_accepted_and_validated() {
    let valid = "
shows: A pair cell.
workers:
  - name: p1
    role: prefill
  - name: d1
    role: decode
script:
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
";
    let cell = parse(valid).unwrap();
    assert_eq!(cell.workers[0].role, Some(Some(Role::Prefill)));
    assert_eq!(cell.workers[1].role, Some(Some(Role::Decode)));

    let explicit_single = "
shows: Explicit single role.
workers:
  - name: a
    role: single
script:
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
";
    assert_eq!(
        parse(explicit_single).unwrap().workers[0].role,
        Some(Some(Role::Single))
    );

    assert!(parse(&format!("controller: {{ replicas: [lead] }}\n{valid}")).is_ok());

    for (text, want) in [
        (
            valid.replace("role: prefill", "role: ~"),
            "the worker `p1`: `role` is null",
        ),
        (
            valid.replace("role: prefill", "role: single"),
            "mixes `single` with `prefill`, `decode` or `encode`",
        ),
        (
            valid.replace("role: decode", "role: prefill"),
            "at least one `prefill` and at least one `decode`",
        ),
        (
            valid.replace(
                "    role: prefill",
                "    role: prefill\n    args: [--worker-type, prefill]",
            ),
            "names in its `args` `--worker-type`",
        ),
        // The harness writes no rendezvous, which a pair worker asks of every request.
        (
            valid.replace("{ as: one }", "{ as: one, to: p1 }"),
            "step 1 of the script: a send `to` a prefill or decode worker is not supported yet",
        ),
        (
            valid.replace("{ as: one }", "{ as: one, to: d1 }"),
            "step 1 of the script: a send `to` a prefill or decode worker is not supported yet",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn encode_worker_role_is_accepted_and_validated() {
    let valid = "
shows: An EPD cell.
workers:
  - name: e1
    wire: grpc
    role: encode
  - name: e2
    wire: grpc
    role: encode
    joins: later
  - name: p1
    wire: grpc
    role: prefill
  - name: d1
    wire: grpc
    role: decode
script:
  - join: e2
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
";
    let cell = parse(valid).unwrap();
    assert_eq!(cell.workers[0].role, Some(Some(Role::Encode)));
    assert_eq!(cell.workers[1].role, Some(Some(Role::Encode)));
    assert_eq!(cell.workers[2].role, Some(Some(Role::Prefill)));
    assert_eq!(cell.workers[3].role, Some(Some(Role::Decode)));

    let minimal = "
shows: Minimal EPD cell.
workers:
  - name: e1
    wire: grpc
    role: encode
  - name: p1
    wire: grpc
    role: prefill
  - name: d1
    wire: grpc
    role: decode
script:
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
";
    parse(minimal).unwrap();

    assert!(parse(&format!("controller: {{ replicas: [lead] }}\n{minimal}")).is_ok());

    for (text, want) in [
        (
            minimal.replace("  - name: e1\n    wire: grpc\n", "  - name: e1\n"),
            "`encode` workers require `wire: grpc`",
        ),
        (
            minimal.replace("role: prefill", "role: single"),
            "mixes `single` with `prefill`, `decode` or `encode`",
        ),
        (
            minimal.replace("role: decode", "role: encode"),
            "at least one `prefill` and at least one `decode`",
        ),
        (
            minimal.replace("role: prefill", "role: encode"),
            "at least one `prefill` and at least one `decode`",
        ),
        (
            "shows: Encode only.\nworkers:\n  - { name: e1, wire: grpc, role: encode }\n\
             script: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n"
                .to_string(),
            "at least one `prefill` and at least one `decode`",
        ),
        (
            "shows: Encode joins later only.\nworkers:\n  - { name: e1, wire: grpc, role: encode, joins: later }\n\
             \x20 - { name: p1, wire: grpc, role: prefill }\n  - { name: d1, wire: grpc, role: decode }\n\
             script: [{ join: e1 }, { send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n"
                .to_string(),
            "must start with at least one `encode` worker",
        ),
        (
            minimal.replace(
                "    role: encode",
                "    role: encode\n    args: [--worker-type, encode]",
            ),
            "names in its `args` `--worker-type`",
        ),
        (
            format!("gateway: {{ args: [--epd-disaggregation] }}\n{minimal}"),
            "`gateway.args` names `--epd-disaggregation`: the harness sets it",
        ),
        (
            format!("gateway: {{ args: [--encode, \"grpc://127.0.0.1:9\"] }}\n{minimal}"),
            "`gateway.args` names `--encode`: the harness sets it",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn epd_refuses_multi_item_in_turn_non_tokenspeed_wire_and_at_once_encode_worker() {
    let base = "
shows: EPD send checks.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      body:
        model: mock-model
        messages:
          - role: assistant
            content:
              - { type: refusal, refusal: no }
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    parse(base).unwrap();
    parse(&base.replace(
        "role: encode }",
        "role: encode, args: [--grpc-wire, tokenspeed] }",
    ))
    .unwrap();

    let single_positional_image = parse(
        &base
            .replace(
                "      count: 2\n",
                "      count: 2\n      path: /v1/messages\n",
            )
            .replace(
                "          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
                "          - [\"user\", [[\"image\", { type: url, url: \"data:image/png;base64,AA==\" }, null]]]",
            ),
    )
    .unwrap();
    let Step::Send(single_send) = &single_positional_image.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        media_item_count(single_send.path.as_deref(), single_send.body.as_ref()),
        1
    );

    let multi_image = base.replace(
        "              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
        "              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }\n\
         \x20             - { type: image_url, image_url: { url: \"data:image/png;base64,BB==\" } }",
    );
    let mixed_messages_images = base
        .replace(
            "      count: 2\n",
            "      count: 2\n      path: /v1/messages\n",
        )
        .replace(
            "          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
            "          - [\"user\", [{ type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }, [\"image\", { type: url, url: \"data:image/png;base64,BB==\" }, null]]]",
        );
    let positional_tool_result_images = base
        .replace(
            "      count: 2\n",
            "      count: 2\n      path: /v1/messages\n",
        )
        .replace(
            "          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
            "          - [\"user\", [{ type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }, [\"tool_result\", \"t1\", [[\"image\", { type: url, url: \"data:image/png;base64,BB==\" }, null]], false, null]]]",
        );
    let sglang_space = base.replace(
        "role: encode }",
        "role: encode, args: [--grpc-wire, sglang] }",
    );
    let sglang_eq = base.replace(
        "role: prefill }",
        "role: prefill, args: [--grpc-wire=sglang] }",
    );
    let sglang_worker_only = sglang_space.replace(", in_turn: true", "");
    let at_once_encode_worker = base
        .replace("      count: 2", "      count: 2\n      at_once: true")
        .replace(", in_turn: true", "");

    for (text, want) in [
        (multi_image, "more than one media item"),
        (mixed_messages_images, "more than one media item"),
        (positional_tool_result_images, "more than one media item"),
        (sglang_space, "non-tokenspeed `--grpc-wire`"),
        (sglang_eq, "non-tokenspeed `--grpc-wire`"),
        (sglang_worker_only, "non-tokenspeed `--grpc-wire`"),
        (at_once_encode_worker, "goes at once"),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn epd_counts_nested_numeric_image_tags_in_messages_tool_results() {
    let base = "
shows: EPD messages tool_result nested tag forms.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      path: /v1/messages
      body:
        model: mock-model
        messages:
          - [\"user\", [[\"tool_result\", \"t1\", [[1, { type: url, url: \"data:image/png;base64,AA==\" }, null], [0, \"ok\", null, null]], false, null]]]
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    let single = parse(base).unwrap();
    let Step::Send(single_send) = &single.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        media_item_count(single_send.path.as_deref(), single_send.body.as_ref()),
        1
    );

    let top_level_numeric = parse(&base.replace(
        "[\"tool_result\", \"t1\", [[1, { type: url, url: \"data:image/png;base64,AA==\" }, null], [0, \"ok\", null, null]], false, null]",
        "[1, { type: url, url: \"data:image/png;base64,AA==\" }, null], { type: 1, source: { type: url, url: \"data:image/png;base64,BB==\" } }",
    ))
    .unwrap();
    let Step::Send(top_level_send) = &top_level_numeric.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        media_item_count(top_level_send.path.as_deref(), top_level_send.body.as_ref()),
        0
    );

    let mixed_positional = base.replace(
        "[[1, { type: url, url: \"data:image/png;base64,AA==\" }, null], [0, \"ok\", null, null]]",
        "[[\"image\", { type: url, url: \"data:image/png;base64,AA==\" }, null], [1, { type: url, url: \"data:image/png;base64,BB==\" }, null]]",
    );
    let mixed_map = base.replace(
        "[\"tool_result\", \"t1\", [[1, { type: url, url: \"data:image/png;base64,AA==\" }, null], [0, \"ok\", null, null]], false, null]",
        "{ type: tool_result, tool_use_id: \"t1\", content: [{ type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }, { type: 1, source: { type: url, url: \"data:image/png;base64,BB==\" } }] }",
    );
    for text in [mixed_positional, mixed_map] {
        let got = refusal(&text);
        assert!(
            got.contains("more than one media item"),
            "expected `more than one media item`, got `{got}`"
        );
    }
}

#[test]
fn epd_messages_media_count_restricts_to_user_turns() {
    let positional_system_tool_result = "
shows: EPD messages ignores system tool_result images.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      path: /v1/messages
      body:
        model: mock-model
        messages:
          - [\"system\", [[\"tool_result\", \"t0\", [[\"image\", { type: url, url: \"data:image/png;base64,AA==\" }, null]], false, null]]]
          - role: user
            content:
              - { type: image, source: { type: url, url: \"data:image/png;base64,BB==\" } }
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    let pos = parse(positional_system_tool_result).unwrap();
    let Step::Send(pos_send) = &pos.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        media_item_count(pos_send.path.as_deref(), pos_send.body.as_ref()),
        1
    );

    let map_system_tool_result = positional_system_tool_result
        .replace("path: /v1/messages", "path: /v1/messages?beta=true")
        .replace(
            "[\"system\", [[\"tool_result\", \"t0\", [[\"image\", { type: url, url: \"data:image/png;base64,AA==\" }, null]], false, null]]]",
            "{ role: system, content: [{ type: tool_result, tool_use_id: \"t0\", content: [{ type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }] }] }",
        );
    let map = parse(&map_system_tool_result).unwrap();
    let Step::Send(map_send) = &map.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        media_item_count(map_send.path.as_deref(), map_send.body.as_ref()),
        1
    );

    let chat_system_image = "
shows: EPD chat counts system images.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      body:
        model: mock-model
        messages:
          - role: system
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,BB==\" } }
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    let got = refusal(chat_system_image);
    assert!(
        got.contains("more than one media item"),
        "expected `more than one media item`, got `{got}`"
    );
}

#[test]
fn epd_normalizes_dot_segment_paths_for_media_item_count() {
    let base = "
shows: EPD normalizes dot segments in request paths.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      path: /v1/./chat/completions
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    let single = parse(base).unwrap();
    let Step::Send(single_send) = &single.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        media_item_count(single_send.path.as_deref(), single_send.body.as_ref()),
        1
    );

    let two_chat_dot = base.replace(
        "- { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
        "- { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }\n              - { type: image_url, image_url: { url: \"data:image/png;base64,BB==\" } }",
    );
    let two_chat_parent = two_chat_dot.replace(
        "path: /v1/./chat/completions",
        "path: /v1/foo/../chat/completions?stream=false",
    );
    let two_messages_dot = "
shows: EPD normalizes dot segments on /v1/messages.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      path: /v1/./messages?beta=true
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }
              - { type: image, source: { type: url, url: \"data:image/png;base64,BB==\" } }
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    for text in [
        two_chat_dot.as_str(),
        two_chat_parent.as_str(),
        two_messages_dot,
    ] {
        let got = refusal(text);
        assert!(
            got.contains("more than one media item"),
            "expected `more than one media item`, got `{got}`"
        );
    }
}

#[test]
fn epd_messages_counts_map_form_user_role_media_items() {
    let single_map_role = "
shows: EPD messages counts map-form user role and ignores map-form system role.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      path: /v1/messages
      body:
        model: mock-model
        messages:
          - role: { system: null }
            content:
              - { type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }
          - role: { user: null }
            content:
              - { type: image, source: { type: url, url: \"data:image/png;base64,BB==\" } }
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    let single = parse(single_map_role).unwrap();
    let Step::Send(single_send) = &single.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        media_item_count(single_send.path.as_deref(), single_send.body.as_ref()),
        1
    );

    let mixed_map_and_string = "
shows: EPD messages counts mixed map-form and string user roles.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: one
      count: 2
      path: /v1/messages
      body:
        model: mock-model
        messages:
          - role: { user: null }
            content:
              - { type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }
          - role: user
            content:
              - { type: image, source: { type: url, url: \"data:image/png;base64,BB==\" } }
expect:
  - answers: { of: one, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
";
    let mixed_positional_and_string = mixed_map_and_string.replace(
        "          - role: { user: null }\n            content:\n              - { type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }",
        "          - [{ user: null }, [{ type: image, source: { type: url, url: \"data:image/png;base64,AA==\" } }]]",
    );
    for text in [mixed_map_and_string, mixed_positional_and_string.as_str()] {
        let got = refusal(text);
        assert!(
            got.contains("more than one media item"),
            "expected `more than one media item`, got `{got}`"
        );
    }
}

#[test]
fn epd_refuses_per_request_encode_checks_after_held_send() {
    let base = "
shows: EPD sends around a held image send.
workers:
  - { name: e1, wire: grpc, role: encode }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: before
      count: 2
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }
  - send:
      as: hold
      open: true
      held: true
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,BB==\" } }
  - until:
      metric: { name: smg_policy_admission_held, is: 1 }
  - send:
      as: after
      count: 2
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,CC==\" } }
expect:
  - answers: { of: before, status: 200, worker: { e1: 2, d1: 2 }, in_turn: true }
  - answers: { of: after, status: 200, worker: { d1: 2 } }
";
    parse(base).unwrap();

    let pair_only = base
        .replace("  - { name: e1, wire: grpc, role: encode }\n", "")
        .replace("worker: { e1: 2, d1: 2 }", "worker: { d1: 2 }")
        .replace(
            "of: after, status: 200, worker: { d1: 2 }",
            "of: after, status: 200, worker: { d1: 2 }, in_turn: true",
        );
    parse(&pair_only).unwrap();

    let after_in_turn = base.replace(
        "of: after, status: 200, worker: { d1: 2 }",
        "of: after, status: 200, worker: { d1: 2 }, in_turn: true",
    );
    let after_encode_worker = base.replace(
        "of: after, status: 200, worker: { d1: 2 }",
        "of: after, status: 200, worker: { e1: 2, d1: 2 }",
    );
    let after_text_in_turn = after_in_turn.replace(
        "      as: after\n      count: 2\n      body:\n        model: mock-model\n        messages:\n          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,CC==\" } }",
        "      as: after\n      count: 2",
    );

    let want = "the send `after` reads each encoder's count around its requests, and the held requests of step 2 may reach an encoder at any time";
    for text in [after_in_turn, after_encode_worker, after_text_in_turn] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn epd_refuses_ends_on_non_held_media_sends() {
    let delayed_encoder = "
shows: Delayed EPD encoder timeout with ends on a non-held image send.
gateway:
  args: [--grpc-request-timeout-secs, \"1\"]
workers:
  - { name: e1, wire: grpc, role: encode, args: [--encode-ms-per-item, \"15000\"] }
  - { name: p1, wire: grpc, role: prefill }
  - { name: d1, wire: grpc, role: decode }
script:
  - send:
      as: slow
      open: true
      body:
        model: mock-model
        messages:
          - role: user
            content:
              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }
      ends: [{ status: 504 }]
expect:
  - metric: { name: smg_http_responses_total, min: 1 }
";
    let with_chat_query = delayed_encoder.replace(
        "      open: true\n",
        "      open: true\n      path: /v1/chat/completions?debug=1\n",
    );
    let with_audio = delayed_encoder.replace(
        "{ type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
        "{ type: audio_url, audio_url: { url: \"data:audio/wav;base64,AA==\" } }",
    );
    let with_array_tool = delayed_encoder.replace(
        "          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
        "          - [\"tool\", [{ type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }], \"c1\"]",
    );
    let want =
        "step 1 of the script: `send.ends` on a non-held EPD media send is not supported yet";
    for text in [
        delayed_encoder.to_string(),
        with_chat_query,
        with_audio,
        with_array_tool,
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }

    let null_ends = delayed_encoder.replace("ends: [{ status: 504 }]", "ends: ~");
    let got_null = refusal(&null_ends);
    assert!(
        got_null.contains("step 1 of the script: `send.ends` is null"),
        "expected null `send.ends` refusal, got `{got_null}`"
    );

    let held_image = delayed_encoder
        .replace("      open: true\n", "      open: true\n      held: true\n")
        .replace(
            "expect:\n  - metric: { name: smg_http_responses_total, min: 1 }",
            "  - until: { metric: { name: smg_policy_admission_held, is: 1 } }\n\
             expect:\n  - metric: { name: smg_policy_admission_requests_total, labels: { result: held }, is: 1 }",
        );
    let text_with_refusal = delayed_encoder.replace(
        "          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
        "          - role: assistant\n            content:\n              - { type: refusal, refusal: no }\n          - role: user\n            content: hi",
    );
    let default_text = delayed_encoder.replace(
        "      body:\n        model: mock-model\n        messages:\n          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }\n",
        "",
    );
    let without_ends = delayed_encoder.replace("      ends: [{ status: 504 }]\n", "");
    let pd_only = delayed_encoder.replace(
        "  - { name: e1, wire: grpc, role: encode, args: [--encode-ms-per-item, \"15000\"] }\n",
        "",
    );
    let completions = delayed_encoder.replace(
        "      body:\n        model: mock-model\n        messages:\n          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }\n",
        "      path: /v1/completions\n      body: { model: mock-model, prompt: hi }\n",
    );
    let array_tool_text = delayed_encoder.replace(
        "          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
        "          - [\"tool\", \"ok\", \"c1\"]",
    );
    let array_function_media = delayed_encoder.replace(
        "          - role: user\n            content:\n              - { type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }",
        "          - [\"function\", [{ type: image_url, image_url: { url: \"data:image/png;base64,AA==\" } }], \"fn1\"]",
    );
    for (label, text) in [
        ("held image", held_image),
        ("text with assistant refusal", text_with_refusal),
        ("default text", default_text),
        ("non-held image without ends", without_ends),
        ("PD-only image with ends", pd_only),
        ("completions with ends", completions),
        ("array tool text", array_tool_text),
        ("array function media", array_function_media),
    ] {
        parse(&text).unwrap_or_else(|err| panic!("should accept {label}: {err:#}"));
    }
}

#[test]
fn send_cancel_parses_and_refuses_where_it_does_not_apply() {
    let cell = |send: &str| {
        format!(
            "shows: A cell.\nworkers: [{{ name: a }}]\nscript:\n  - send: {send}\n\
             expect:\n  - metric: {{ name: smg_http_responses_total, min: 1 }}\n"
        )
    };
    let held_cell = |send: &str| {
        format!(
            "shows: A cell.\nworkers: [{{ name: a }}]\nscript:\n  - send: {send}\n\
             \x20 - until: {{ metric: {{ name: smg_policy_admission_held, is: 0 }} }}\n\
             expect:\n  - metric: {{ name: smg_policy_admission_requests_total, labels: {{ result: held }}, is: 1 }}\n"
        )
    };
    let after_ms = parse(&cell("{ as: s, open: true, cancel: { after_ms: 250 } }")).unwrap();
    let Step::Send(send) = &after_ms.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        send.cancel,
        Some(Some(Cancel {
            after_ms: Some(250),
            after_events: None,
        }))
    );

    let held = parse(&held_cell(
        "{ as: s, open: true, held: true, cancel: { after_ms: 500 } }",
    ))
    .unwrap();
    let Step::Send(send) = &held.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        send.cancel,
        Some(Some(Cancel {
            after_ms: Some(500),
            after_events: None,
        }))
    );

    let after_events = parse(&cell(
        "{ as: s, open: true, body: { model: mock-model, stream: true }, cancel: { after_events: 2 } }",
    ))
    .unwrap();
    let Step::Send(send) = &after_events.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        send.cancel,
        Some(Some(Cancel {
            after_ms: None,
            after_events: Some(2),
        }))
    );

    for (text, want) in [
        (
            cell("{ as: s, open: true, cancel: ~ }"),
            "step 1 of the script: `send.cancel` is null",
        ),
        (
            cell("{ as: s, open: true, cancel: {} }"),
            "step 1 of the script: `send.cancel` states neither `after_ms` nor `after_events`",
        ),
        (
            cell("{ as: s, open: true, body: { stream: true }, cancel: { after_ms: 10, after_events: 1 } }"),
            "step 1 of the script: `send.cancel` states both `after_ms` and `after_events`",
        ),
        (
            cell("{ as: s, open: true, cancel: { after_ms: 0 } }"),
            "step 1 of the script: `send.cancel.after_ms` is 0",
        ),
        (
            cell("{ as: s, open: true, body: { stream: true }, cancel: { after_events: 0 } }"),
            "step 1 of the script: `send.cancel.after_events` is 0",
        ),
        (
            cell("{ as: s, cancel: { after_ms: 100 } }"),
            "step 1 of the script: a send with `cancel` is open and goes to the gateway",
        ),
        (
            cell("{ as: s, to: a, open: true, cancel: { after_ms: 100 } }"),
            "step 1 of the script: a send with `cancel` is open and goes to the gateway",
        ),
        (
            cell("{ as: s, to: a, open: true, body: { stream: true }, cancel: { after_events: 2 } }"),
            "step 1 of the script: a send with `cancel` is open and goes to the gateway",
        ),
        (
            cell("{ as: s, open: true, cancel: { after_events: 2 } }"),
            "step 1 of the script: `send.cancel.after_events` asks for a stream",
        ),
        (
            cell("{ as: s, open: true, body: { stream: false }, cancel: { after_events: 2 } }"),
            "step 1 of the script: `send.cancel.after_events` asks for a stream",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn metric_since_until_and_rose_are_validated_at_load() {
    let valid = "
shows: Metric marks and deltas.
workers: [{ name: a }]
script:
  - mark: m1
  - send: { as: one }
  - mark: m2
  - send: { as: two }
expect:
  - answers: { of: one, status: 200 }
  - answers: { of: two, status: 200 }
  - metric: { name: smg_count, since: m1, rose: 2 }
  - metric: { name: smg_count, since: m1, until: m2, rose: { min: 1, max: 2 }, is: 1 }
  - metric: { name: smg_count, until: m2, min: 1, max: 2 }
";
    parse(valid).unwrap();

    let held_before = "
shows: Metric read at a mark before a held send.
workers: [{ name: a }]
script:
  - send: { as: prime }
  - mark: before-hold
  - send: { as: q, open: true, held: true }
  - until: { metric: { name: smg_policy_admission_held, is: 1 } }
  - mark: after-hold
expect:
  - answers: { of: prime, status: 200 }
  - metric: { name: smg_router_request_body_path_total, until: before-hold, is: 1 }
";
    parse(held_before).unwrap();

    let ctl = "
shows: Controller marks.
controller: { replicas: [lead] }
workers: [{ name: a }]
script:
  - pause: lead
  - mark: paused
  - resume: lead
  - mark: running
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
  - metric: { name: smg_count, since: paused, rose: 1 }
  - metric: { name: smg_count, of: lead, since: running, rose: 1 }
";
    parse(ctl).unwrap();

    let with_until_step = |words: &str| {
        valid.replace(
            "  - mark: m2",
            &format!("  - until: {{ metric: {{ name: smg_count, {words} }} }}\n  - mark: m2"),
        )
    };
    for (text, want) in [
        (
            valid.replace("since: m1, rose: 2", "since: ~, rose: 2"),
            "`metric.since` is null",
        ),
        (
            valid.replace("until: m2, min: 1", "until: ~, min: 1"),
            "`metric.until` is null",
        ),
        (
            valid.replace("since: m1, rose: 2", "since: m1, rose: ~"),
            "`metric.rose` is null",
        ),
        (
            valid.replace("since: m1, rose: 2", "since: m1, rose: {}"),
            "has `rose` with neither `min` nor `max`",
        ),
        (
            valid.replace("since: m1, rose: 2", "since: m1, rose: .nan"),
            "expects a value that is no number",
        ),
        (
            valid.replace("rose: { min: 1, max: 2 }", "rose: { min: .nan, max: 2 }"),
            "expects a value that is no number",
        ),
        (
            valid.replace("since: m1, rose: 2", "since: m1, is: 2"),
            "names `since` without `rose`",
        ),
        (
            valid.replace("since: m1, rose: 2", "rose: 2"),
            "names `rose` without `since`",
        ),
        (
            valid.replace("until: m2, min: 1, max: 2", "until: m2"),
            "has none of `is`, `min`, `max` and `rose`",
        ),
        (
            valid.replace("since: m1, rose: 2", "since: gone, rose: 2"),
            "no mark is named `gone`",
        ),
        (
            valid.replace("until: m2, min: 1", "until: gone, min: 1"),
            "no mark is named `gone`",
        ),
        (
            valid.replace("since: m1, until: m2", "since: m2, until: m1"),
            "the mark `m1` stands before `m2`",
        ),
        (
            valid.replace("since: m1, until: m2", "since: m1, until: m1"),
            "`since` and `until` both name the mark `m1`",
        ),
        (
            with_until_step("since: m1, rose: 1"),
            "`metric.since` in `until` is not supported yet",
        ),
        (
            with_until_step("until: m1, is: 1"),
            "`metric.until` in `until` is not supported yet",
        ),
        (
            with_until_step("rose: 1"),
            "`metric.rose` in `until` is not supported yet",
        ),
        (
            held_before.replace("until: before-hold", "until: after-hold"),
            "at the mark `after-hold`, after step 3: name an earlier mark in `until`, or read it in an `until` step",
        ),
        (
            ctl.replace("of: lead, since: running", "of: lead, since: paused"),
            "the controller replica is not running at mark `paused`",
        ),
        (
            ctl.replace(
                "of: lead, since: running, rose: 1",
                "of: lead, until: paused, is: 1",
            ),
            "the controller replica is not running at mark `paused`",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn send_ends_parses_and_refuses_where_it_does_not_apply() {
    let cell = |send: &str| {
        format!(
            "shows: A cell.\nworkers: [{{ name: a }}]\nscript:\n  - send: {send}\n\
             expect:\n  - metric: {{ name: smg_http_responses_total, min: 1 }}\n"
        )
    };
    let parsed = parse(&cell(
        "{ as: s, open: true, ends: [{ status: 503, code: policy_preempted }, { status: 429 }] }",
    ))
    .unwrap();
    let Step::Send(send) = &parsed.script[0] else {
        panic!("expected send step");
    };
    assert_eq!(
        send.ends,
        Some(Some(vec![
            Ending {
                status: 503,
                code: Some("policy_preempted".to_string()),
            },
            Ending {
                status: 429,
                code: None,
            },
        ]))
    );

    let direct = parse(&cell(
        "{ as: s, to: a, open: true, ends: [{ status: 503 }] }",
    ))
    .unwrap();
    assert!(matches!(direct.script[0], Step::Send(_)));

    for (text, want) in [
        (
            cell("{ as: s, open: true, ends: ~ }"),
            "step 1 of the script: `send.ends` is null",
        ),
        (
            cell("{ as: s, open: true, ends: [] }"),
            "step 1 of the script: `send.ends` names no outcome",
        ),
        (
            cell("{ as: s, ends: [{ status: 503 }] }"),
            "step 1 of the script: a send with `ends` is open",
        ),
        (
            cell("{ as: s, open: true, ends: [{ status: 99 }] }"),
            "step 1 of the script: `send.ends` names status 99",
        ),
        (
            cell("{ as: s, open: true, ends: [{ status: 600 }] }"),
            "step 1 of the script: `send.ends` names status 600",
        ),
        (
            cell("{ as: s, open: true, ends: [{ status: 200 }] }"),
            "step 1 of the script: `send.ends` names success status 200",
        ),
        (
            cell("{ as: s, open: true, ends: [{ status: 503, code: \"\" }] }"),
            "step 1 of the script: `send.ends` names an empty `code`",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn malformed_metric_names_and_empty_difference_operands_are_refused() {
    for bad in ["jobs - errors", "jobs{} - ", "", "{} - jobs"] {
        let text = format!(
            "shows: Bad metric name.\nworkers: [{{ name: a }}]\nscript: [{{ mark: m1 }}]\n\
             expect:\n  - metric: {{ name: '{bad}', since: m1, rose: 0 }}\n"
        );
        let got = refusal(&text);
        assert!(
            got.contains("is not a valid series name"),
            "`{bad}`: got `{got}`"
        );
    }
}

#[test]
fn controller_metric_rose_across_controller_restart_is_refused() {
    let base = "
shows: Controller restart across marks.
controller: { replicas: [lead] }
workers: [{ name: a }]
script:
  - mark: m1
  - restart: lead
  - mark: m2
  - send: { as: one }
expect:
  - answers: { of: one, status: 200 }
  - metric: { name: smg_ctl, of: lead, until: m1, is: 1 }
  - metric: { name: smg_ctl, of: lead, since: m2, rose: 1 }
";
    parse(base).unwrap();

    for (entry, want) in [
        (
            "of: lead, since: m1, rose: 1",
            "restarted after mark `m1`: `rose` cannot span a restart",
        ),
        (
            "of: lead, since: m1, until: m2, rose: 1",
            "restarted after mark `m1`: `rose` cannot span a restart",
        ),
    ] {
        let text = base.replace("of: lead, since: m2, rose: 1", entry);
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn an_open_send_of_a_chat_body_over_grpc_is_accepted() {
    let grpc = |send: &str| {
        format!(
            "
shows: Open send with body over gRPC.
workers:
  - name: a
    wire: grpc
script:
  - send: {{ {send} }}
expect:
  - received: {{ a: 1 }}
"
        )
    };
    let chat =
        "{ model: mock-model, n: 3, max_tokens: 4, messages: [{ role: user, content: hi }] }";
    for send in [
        format!("as: s, open: true, body: {chat}"),
        format!("as: s, open: true, path: /v1/chat/completions, body: {chat}"),
        format!("as: s, open: true, path: /v1/chat/completions?foo=1, body: {chat}"),
    ] {
        parse(&grpc(&send)).unwrap_or_else(|err| panic!("should accept `{send}`: {err:#}"));
    }

    let pair = |send: &str| {
        format!(
            "
shows: Open send with body over disaggregated gRPC.
workers:
  - name: p1
    role: prefill
    wire: grpc
  - name: d1
    role: decode
    wire: grpc
script:
  - send: {{ {send} }}
expect:
  - received: {{ p1: 1, d1: 1 }}
"
        )
    };
    for send in [
        "as: s, open: true, body: { model: mock-model, messages: [{ role: user, content: hi }] }",
        "as: s, open: true, body: { model: mock-model, n: ~, messages: [{ role: user, content: hi }] }",
        "as: s, open: true, body: { model: mock-model, n: 1, messages: [{ role: user, content: hi }] }",
    ] {
        parse(&pair(send)).unwrap_or_else(|err| panic!("should accept `{send}`: {err:#}"));
    }
}

#[test]
fn an_open_send_of_a_single_prompt_completion_over_grpc_is_accepted() {
    let grpc = |send: &str| {
        format!(
            "
shows: Open send with single-prompt completion over gRPC.
workers:
  - name: a
    wire: grpc
script:
  - send: {{ {send} }}
expect:
  - received: {{ a: 1 }}
"
        )
    };
    for send in [
        "as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: hello, n: 3 }",
        "as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: [1, 2, 3] }",
    ] {
        parse(&grpc(send)).unwrap_or_else(|err| panic!("should accept `{send}`: {err:#}"));
    }

    let pair = |send: &str| {
        format!(
            "
shows: Open send with single-prompt completion over disaggregated gRPC.
workers:
  - name: p1
    role: prefill
    wire: grpc
  - name: d1
    role: decode
    wire: grpc
script:
  - send: {{ {send} }}
expect:
  - received: {{ p1: 1, d1: 1 }}
"
        )
    };
    for send in [
        "as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: hello, n: 1 }",
        "as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: hello }",
    ] {
        parse(&pair(send)).unwrap_or_else(|err| panic!("should accept `{send}`: {err:#}"));
    }
}

#[test]
fn an_open_send_of_a_batch_or_ambiguous_body_over_grpc_is_refused() {
    let grpc = |send: &str| {
        format!(
            "
shows: Open send with batch or ambiguous body over gRPC.
workers:
  - name: a
    wire: grpc
script:
  - send: {{ {send} }}
expect:
  - received: {{ a: 1 }}
"
        )
    };
    let pair = |send: &str| {
        format!(
            "
shows: Open send with multi-sample body over disaggregated gRPC.
workers:
  - name: p1
    role: prefill
    wire: grpc
  - name: d1
    role: decode
    wire: grpc
script:
  - send: {{ {send} }}
expect:
  - received: {{ p1: 1, d1: 1 }}
"
        )
    };
    let closed = |send: &str| {
        format!(
            "
shows: Closed batch send over gRPC stays accepted.
workers:
  - name: a
    wire: grpc
script:
  - send: {{ {send} }}
expect:
  - answers: {{ of: s, status: 200 }}
"
        )
    };
    for send in [
        "as: s, path: /v1/completions, body: { model: mock-model, prompt: [a, b] }",
        "as: s, path: /v1/embeddings, body: { model: mock-model, input: [a, b] }",
    ] {
        parse(&closed(send))
            .unwrap_or_else(|err| panic!("closed `{send}` stays accepted: {err:#}"));
    }

    for (text, want) in [
        (
            grpc("as: s, open: true, body: ~"),
            "an open send of a non-object `body` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, body: [1, 2]"),
            "an open send of a non-object `body` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, body: hello"),
            "an open send of a non-object `body` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, body: {}"),
            "an open send of a `body` without `messages` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, body: { model: mock-model, messages: [] }"),
            "an open send of a `body` without `messages` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: [a, b] }"),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/completions?x=1, body: { model: mock-model, prompt: [a, b] }"),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: [a] }"),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: [[1, 2], [3, 4]] }"),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: [] }"),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: [-1, 2] }"),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/completions, body: { model: mock-model }"),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers is not supported yet",
        ),
        (
            pair("as: s, open: true, body: { model: mock-model, n: 3, messages: [{ role: user, content: hi }] }"),
            "an open send with `n` other than 1 to disaggregated gRPC workers is not supported yet",
        ),
        (
            pair("as: s, open: true, path: /v1/completions, body: { model: mock-model, prompt: hi, n: 3 }"),
            "an open send with `n` other than 1 to disaggregated gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/decisions, body: { model: mock-model, input: hi, questions: [{ name: q1 }, { name: q2 }] }"),
            "an open send of a `body` on a route other than `/v1/chat/completions` or `/v1/completions` to a gateway of gRPC workers is not supported yet",
        ),
        (
            grpc("as: s, open: true, path: /v1/responses, body: { model: mock-model, input: hi }"),
            "an open send of a `body` on a route other than `/v1/chat/completions` or `/v1/completions` to a gateway of gRPC workers is not supported yet",
        ),
    ] {
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn an_open_send_on_embeddings_or_classify_over_grpc_is_refused() {
    let want = "an open send of a `body` on a route other than `/v1/chat/completions` or `/v1/completions` to a gateway of gRPC workers is not supported yet";
    for send in [
        "as: s, open: true, path: /v1/embeddings, body: { model: mock-model, input: hello }",
        "as: s, open: true, path: /v1/embeddings, body: { model: mock-model, input: [1, 2, 3] }",
        "as: s, open: true, path: /v1/embeddings, body: { model: mock-model, input: [a, b] }",
        "as: s, open: true, path: /v1/classify, body: { model: mock-model, input: hello }",
        "as: s, open: true, path: /v1/classify, body: { model: mock-model, input: [a, b] }",
    ] {
        let text = format!(
            "shows: Refused open embed.\nworkers: [{{ name: a, wire: grpc }}]\nscript: [{{ send: {{ {send} }} }}]\nexpect: [{{ received: {{ a: 1 }} }}]\n"
        );
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn an_open_send_on_messages_over_grpc_is_refused() {
    let want = "an open send of a `body` on a route other than `/v1/chat/completions` or `/v1/completions` to a gateway of gRPC workers is not supported yet";
    for send in [
        "as: s, open: true, path: /v1/messages, body: { model: mock-model, max_tokens: 0, messages: [{ role: user, content: hi }] }",
        "as: s, open: true, path: /v1/messages, body: { model: mock-model, max_tokens: 4, messages: [{ role: user, content: hi }] }",
    ] {
        let text = format!(
            "shows: Refused open messages.\nworkers: [{{ name: a, wire: grpc }}]\nscript: [{{ send: {{ {send} }} }}]\nexpect: [{{ received: {{ a: 1 }} }}]\n"
        );
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn an_open_send_on_generate_over_grpc_is_refused() {
    let want = "an open send of a `body` on a route other than `/v1/chat/completions` or `/v1/completions` to a gateway of gRPC workers is not supported yet";
    for send in [
        "as: s, open: true, path: /generate, body: { text: hello }",
        "as: s, open: true, path: /generate, body: { input_ids: [1, 2, 3] }",
        "as: s, open: true, path: /generate, body: { text: hello, sampling_params: { n: 3 } }",
    ] {
        let text = format!(
            "shows: Refused open generate.\nworkers: [{{ name: a, wire: grpc }}]\nscript: [{{ send: {{ {send} }} }}]\nexpect: [{{ received: {{ a: 1 }} }}]\n"
        );
        let got = refusal(&text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn send_ends_refuses_shared_request_ids_and_empty_grpc_rid() {
    let shared = "\
shows: A cell.
workers: [{ name: a }]
script:
  - send: { as: s, open: true, count: 2, headers: { x-request-id: same }, ends: [{ status: 413 }] }
expect:
  - metric: { name: smg_http_responses_total, min: 1 }
";
    let got = refusal(shared);
    assert!(
        got.contains("step 1 of the script:")
            && got.contains("one literal `x-request-id`")
            && got.contains("`send.ends`"),
        "unexpected refusal: {got}"
    );

    let empty_grpc_rid = "\
shows: A cell.
workers: [{ name: a, wire: grpc }]
script:
  - send: { as: s, open: true, count: 1, body: { model: mock-model, rid: \"\", messages: [{ role: user, content: hi }] }, ends: [{ status: 400 }] }
expect:
  - metric: { name: smg_http_responses_total, min: 1 }
";
    let got = refusal(empty_grpc_rid);
    assert!(
        got.contains("step 1 of the script:")
            && got.contains("empty `body.rid`")
            && got.contains("`send.ends`"),
        "unexpected refusal: {got}"
    );
}

#[test]
fn answers_stream_fault_and_until_aborts_parse_and_refuse_invalid_forms() {
    let ok = "\
shows: Requests in motion.
workers:
  - name: a
    args: [--engine, realistic]
script:
  - fault: { worker: a, status: 503, count: 1 }
  - until: { aborts: { worker: a, count: 1 } }
  - send: { as: one, body: { model: mock-model, stream: true, messages: [{ role: user, content: hi }] } }
expect:
  - answers: { of: one, status: 200, stream: { events: { min: 1 }, done: true, usage: true, error: false } }
";
    let cell = parse(ok).unwrap();
    assert!(matches!(cell.script[0], Step::Fault(_)));
    assert!(matches!(
        cell.script[1],
        Step::Until(Until {
            condition: Condition::Aborts(_),
            ..
        })
    ));

    for (edit_from, edit_to, want) in [
        (
            "args: [--engine, realistic]",
            "args: []",
            "`fault` requires `--engine realistic`",
        ),
        (
            "aborts: { worker: a, count: 1 }",
            "aborts: { worker: a, count: { min: 0 } }",
            "`until.aborts.count` holds of every number",
        ),
        (
            "stream: { events: { min: 1 }, done: true, usage: true, error: false }",
            "stream: ~",
            "`answers.stream` is null",
        ),
        (
            "stream: { events: { min: 1 }, done: true, usage: true, error: false }",
            "stream: {}",
            "`answers.stream` names no field",
        ),
        (
            "stream: { events: { min: 1 }, done: true, usage: true, error: false }",
            "stream: { events: { min: 0 } }",
            "`answers.stream.events` holds of all",
        ),
    ] {
        let got = refusal(&ok.replacen(edit_from, edit_to, 1));
        assert!(got.contains(want), "{edit_to}: {got}");
    }

    let after_kill = "\
shows: Fault on killed worker.
workers: [{ name: a, args: [--engine, realistic] }]
script:
  - kill: a
  - fault: { worker: a, status: 503 }
  - restart: a
  - send: { as: one }
expect: [{ answers: { of: one, status: 200 } }]
";
    let got = refusal(after_kill);
    assert!(got.contains("is not running"), "{got}");
}

#[test]
fn answers_stream_requires_streamed_body_and_modeled_route() {
    let make = |send: &str| {
        format!(
            "shows: Stream load check.\nworkers: [{{ name: a }}]\n\
             script: [{{ send: {send} }}]\n\
             expect: [{{ answers: {{ of: s, status: 200, stream: {{ done: true }} }} }}]\n"
        )
    };
    for (send, want) in [
        ("{ as: s }", "body.stream: true"),
        ("{ as: s, body: { stream: false } }", "body.stream: true"),
        (
            "{ as: s, path: /v1/responses, body: { stream: true } }",
            "/v1/responses",
        ),
        (
            "{ as: s, path: '/v1/responses?x=1', body: { stream: true } }",
            "/v1/responses",
        ),
    ] {
        let got = refusal(&make(send));
        assert!(got.contains(want), "{send}: {got}");
    }
    for path in [
        "/v1/chat/completions?x=1",
        "/v1/messages?x=1#frag",
        "/generate?x=1",
        "/v1/completions?x=1",
    ] {
        let send = format!("{{ as: s, path: '{path}', body: {{ stream: true }} }}");
        parse(&make(&send)).unwrap_or_else(|e| panic!("{path}: {e:#}"));
    }
}

#[test]
fn remote_tokenizer_calls_expectation_and_zero_gateways_under_controller_validate() {
    let ok = "\
shows: Standalone controller registers a gRPC worker without fetching its tokenizer.
controller: { replicas: [lead] }
gateways: []
workers: [{ name: a, wire: grpc, tokenizer: remote }]
script:
  - until: { metric: { of: lead, name: smg_policy_admission_load_limit_workers, is: 1 } }
expect:
  - calls: { method: get_tokenizer, worker: { a: 0 } }
  - calls: { method: get_model_info, worker: { a: { min: 1 } } }
";
    let parsed = parse(ok).unwrap();
    assert!(parsed.gateway_names().is_empty());
    assert!(parsed.harness_flags().next().is_none());

    for (text, want) in [
        (
            "shows: A.\nworkers: [{ name: a, tokenizer: remote }]\nscript: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n",
            "`tokenizer: remote` requires `wire: grpc`",
        ),
        (
            "shows: A.\ncontroller: { replicas: [lead] }\ngateways: []\nworkers: [{ name: a }]\nscript: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n",
            "the cell has no gateway to send `one` to",
        ),
        (
            "shows: A.\ncontroller: { replicas: [lead] }\ngateways: []\nworkers: [{ name: a }]\nscript: [{ until: { metric: { name: smg_policy_hosts, is: 0 } } }]\nexpect: [{ calls: { method: get_tokenizer, worker: { a: 0 } } }]\n",
            "set `metric.of` to the controller replica",
        ),
        (
            "shows: A.\nworkers: [{ name: a, wire: grpc }]\nscript: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }, { calls: { method: get_tokenizer, worker: { gone: 0 } } }]\n",
            "no worker is named `gone`",
        ),
    ] {
        let got = refusal(text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn zero_gateways_refuses_leave_replace_spec_and_report_read() {
    for (text, want) in [
        (
            "shows: A.\ncontroller: { replicas: [lead] }\ngateways: []\nworkers: [{ name: a }]\nscript: [{ leave: a }]\nexpect: [{ calls: { method: get_tokenizer, worker: { a: 0 } } }]\n",
            "`leave` with no gateway is not supported yet",
        ),
        (
            "shows: A.\ncontroller: { replicas: [lead] }\ngateways: []\nworkers: [{ name: a }]\nscript: [{ replace: a }]\nexpect: [{ calls: { method: get_tokenizer, worker: { a: 0 } } }]\n",
            "`replace` with no gateway is not supported yet",
        ),
        (
            "shows: A.\ncontroller: { replicas: [lead] }\ngateways: []\nworkers: [{ name: a }]\nscript: [{ spec: { file: other.yaml } }]\nexpect: [{ calls: { method: get_tokenizer, worker: { a: 0 } } }]\n",
            "`spec` under `controller` is not supported yet",
        ),
        (
            "shows: A.\ncontroller: { replicas: [lead] }\ngateways: []\nworkers: [{ name: a }]\nscript: [{ until: { report_read: { worker: a, running: 0 } } }]\nexpect: [{ calls: { method: get_tokenizer, worker: { a: 0 } } }]\n",
            "`until.report_read` under `controller` is not supported yet",
        ),
    ] {
        let got = refusal(text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn remote_tokenizer_refuses_trtllm_wire_and_advertised_flag() {
    for (text, want) in [
        (
            "shows: A.\nworkers: [{ name: a, wire: grpc, tokenizer: remote, args: [--grpc-wire, trtllm] }]\nscript: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n",
            "`tokenizer: remote` is not served on `--grpc-wire trtllm`",
        ),
        (
            "shows: A.\nworkers: [{ name: a, wire: grpc, tokenizer: remote, args: [--grpc-wire=trtllm] }]\nscript: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n",
            "`tokenizer: remote` is not served on `--grpc-wire trtllm`",
        ),
        (
            "shows: A.\nworkers: [{ name: a, wire: grpc, args: [--advertised-tokenizer-path, /tmp/t] }]\nscript: [{ send: { as: one } }]\nexpect: [{ answers: { of: one, status: 200 } }]\n",
            "`--advertised-tokenizer-path`",
        ),
    ] {
        let got = refusal(text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }

    let ok_vllm = "\
shows: Remote tokenizer works on vllm wire.
workers: [{ name: a, wire: grpc, tokenizer: remote, args: [--grpc-wire, vllm] }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    parse(ok_vllm).unwrap();
}

#[test]
fn send_method_accepts_get_and_post_and_rejects_get_with_body_or_prompt() {
    let ok = "\
shows: Explicit GET and POST methods parse.
workers: [{ name: a }]
script:
  - send: { as: probe, path: /health_generate, method: GET }
  - send: { as: post, path: /v1/chat/completions, method: POST }
expect:
  - answers: { of: probe, status: 200 }
  - answers: { of: post, status: 200 }
";
    let parsed = parse(ok).unwrap();
    let Step::Send(probe) = &parsed.script[0] else {
        panic!("expected send");
    };
    let Step::Send(post) = &parsed.script[1] else {
        panic!("expected send");
    };
    assert_eq!(probe.method, SendMethod::Get);
    assert_eq!(post.method, SendMethod::Post);

    for (text, want) in [
        (
            "shows: A.\nworkers: [{ name: a }]\nscript: [{ send: { as: p, path: /health_generate, method: GET, body: {} } }]\nexpect: [{ answers: { of: p, status: 200 } }]\n",
            "a GET send takes neither `body` nor `prompt_tokens`",
        ),
        (
            "shows: A.\nworkers: [{ name: a }]\nscript: [{ send: { as: p, path: /health_generate, method: GET, prompt_tokens: 4 } }]\nexpect: [{ answers: { of: p, status: 200 } }]\n",
            "a GET send takes neither `body` nor `prompt_tokens`",
        ),
        (
            "shows: A.\nworkers: [{ name: a }]\nscript: [{ send: { as: p, method: DELETE } }]\nexpect: [{ answers: { of: p, status: 200 } }]\n",
            "unknown variant `DELETE`",
        ),
    ] {
        let got = refusal(text);
        assert!(got.contains(want), "expected `{want}`, got `{got}`");
    }
}

#[test]
fn fault_load_check_rejects_flag_value_shaped_engine_arg() {
    let cell_with = |args: &str| {
        format!(
            "shows: Fault CLI check.\n\
             workers: [{{ name: a, args: [{args}] }}]\n\
             script:\n\
               - fault: {{ worker: a, status: 503, count: 1 }}\n\
               - send: {{ as: one }}\n\
             expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
        )
    };
    for args in [
        "--model, --engine=realistic",
        "--engine=realistic",
        "--model, --engine, realistic",
    ] {
        let got = refusal(&cell_with(args));
        assert!(
            got.contains("`fault` requires `--engine realistic`"),
            "{args}: {got}"
        );
    }
}

#[test]
fn fault_load_check_accepts_realistic_after_flag_named_model() {
    let text = "\
shows: Fault CLI check with flag-shaped model name.
workers: [{ name: a, args: [--model, --engine, --engine, realistic] }]
script:
  - fault: { worker: a, status: 503, count: 1 }
  - send: { as: one }
expect: [{ answers: { of: one, status: 200 } }]
";
    parse(text).unwrap();
}

#[test]
fn fault_after_tokens_rejected_on_encode_and_prefill_workers() {
    let epd = |fault: &str| {
        format!(
            "shows: EPD fault validation.\n\
             workers:\n\
               - {{ name: enc, wire: grpc, role: encode, args: [--engine, realistic] }}\n\
               - {{ name: pre, wire: grpc, role: prefill, args: [--engine, realistic] }}\n\
               - {{ name: dec, wire: grpc, role: decode, args: [--engine, realistic] }}\n\
             script:\n\
               - fault: {fault}\n\
               - send: {{ as: one }}\n\
             expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
        )
    };
    for (fault, role) in [
        ("{ worker: enc, status: 503, after_tokens: 2 }", "encode"),
        ("{ worker: enc, finish: error, after_tokens: 1 }", "encode"),
        ("{ worker: pre, status: 503, after_tokens: 2 }", "prefill"),
        ("{ worker: pre, finish: error, after_tokens: 1 }", "prefill"),
    ] {
        let got = refusal(&epd(fault));
        assert!(
            got.contains("`fault.after_tokens`") && got.contains(role),
            "{fault}: {got}"
        );
    }
    for fault in [
        "{ worker: enc, status: 503, count: 1 }",
        "{ worker: enc, status: 503, after_tokens: 0 }",
        "{ worker: pre, status: 503, count: 1 }",
        "{ worker: pre, status: 503, after_tokens: 0 }",
        "{ worker: dec, status: 500, after_tokens: 2, count: 1 }",
        "{ worker: dec, finish: error, after_tokens: 2 }",
    ] {
        parse(&epd(fault)).unwrap_or_else(|e| panic!("{fault}: {e:#}"));
    }

    let pd = "\
shows: PD prefill fault validation.
workers:
  - { name: pre, role: prefill, args: [--engine, realistic] }
  - { name: dec, role: decode, args: [--engine, realistic] }
script:
  - fault: { worker: pre, status: 503, after_tokens: 2 }
  - send: { as: one }
expect: [{ answers: { of: one, status: 200 } }]
";
    let got = refusal(pd);
    assert!(
        got.contains("`fault.after_tokens`") && got.contains("prefill"),
        "{got}"
    );
}
