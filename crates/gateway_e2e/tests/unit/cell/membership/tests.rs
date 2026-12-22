use crate::cell::parse;

fn under_a_controller(script: &str) -> String {
    format!(
        "shows: A cell.\ncontroller: {{ replicas: [lead] }}\nworkers: [{{ name: a }}]\n\
         script: {script}\nexpect: [{{ answers: {{ of: s, status: 200 }} }}]"
    )
}

fn refusal(script: &str) -> String {
    let refused = parse(&under_a_controller(script)).expect_err("the cell file is refused");
    format!("{refused:#}")
}

#[test]
fn a_script_ends_freezes_wakes_and_starts_the_controller_replica_again() {
    let whole = "[{ kill: lead }, { restart: lead }, { pause: lead }, { resume: lead }, \
                 { restart: lead }, { pause: lead }, { restart: lead }, { pause: lead }, \
                 { kill: lead }, { restart: lead }, { send: { as: s } }]";
    parse(&under_a_controller(whole)).unwrap();
    let gateway_read =
        "[{ kill: lead }, { until: { metric: { name: smg_policy_hosts, is: 1 } } }, \
                        { restart: lead }, { send: { as: s } }]";
    parse(&under_a_controller(gateway_read)).unwrap();
}

#[test]
fn a_step_of_the_controller_replica_is_refused_from_a_state_it_cannot_leave() {
    let stopped = "the controller replica `lead` is already stopped";
    let not_running = "the controller replica `lead` is not running";
    let not_frozen = "the controller replica `lead` is not frozen";
    let ends = "the script ends with the controller replica not running: the rules read its page";
    let unread = "the controller replica is not running: its page cannot be read";
    let metric = "{ until: { metric: { of: lead, name: smg_policy_hosts, is: 1 } } }";
    let cases = [
        ("[{ kill: lead }, { kill: lead }]", 2, stopped),
        ("[{ pause: lead }, { pause: lead }]", 2, not_running),
        ("[{ kill: lead }, { pause: lead }]", 2, not_running),
        ("[{ resume: lead }]", 1, not_frozen),
        ("[{ kill: lead }, { resume: lead }]", 2, not_frozen),
        (&format!("[{{ kill: lead }}, {metric}]"), 2, unread),
        (&format!("[{{ pause: lead }}, {metric}]"), 2, unread),
    ];
    for (script, step, want) in cases {
        assert_eq!(
            refusal(script),
            format!("step {step} of the script: {want}"),
            "{script}"
        );
    }
    for script in [
        "[{ kill: lead }, { send: { as: s } }]",
        "[{ pause: lead }, { send: { as: s } }]",
    ] {
        assert_eq!(refusal(script), ends, "{script}");
    }
}

#[test]
fn only_the_controller_replica_is_frozen_and_woken() {
    let cases = [
        ("pause: a", "`pause` of a worker is not supported yet"),
        ("resume: a", "`resume` of a worker is not supported yet"),
        (
            "pause: gateway",
            "`pause` of a gateway is not supported yet",
        ),
        (
            "resume: gateway",
            "`resume` of a gateway is not supported yet",
        ),
        ("pause: ghost", "no worker is named `ghost`"),
    ];
    for (step, want) in cases {
        assert_eq!(
            refusal(&format!("[{{ {step} }}, {{ send: {{ as: s }} }}]")),
            format!("step 1 of the script: {want}"),
            "{step}"
        );
    }
    let alone =
        "shows: A cell.\nworkers: [{ name: a }]\nscript: [{ pause: lead }, { send: { as: s } }]\n\
                 expect: [{ answers: { of: s, status: 200 } }]";
    let refused = format!("{:#}", parse(alone).unwrap_err());
    assert_eq!(refused, "step 1 of the script: no worker is named `lead`");
}

/// Behind a `kill` or a `pause` of the controller replica, a worker change or a restarted worker's
/// health reaches no gateway, so the step would wait out its time.
#[test]
fn a_worker_joins_leaves_restarts_or_is_replaced_only_while_the_controller_replica_runs() {
    let cell = |script: &str| {
        format!(
            "shows: A cell.\ncontroller: {{ replicas: [lead] }}\n\
             workers: [{{ name: a }}, {{ name: b, joins: later }}]\nscript: {script}\n\
             expect: [{{ answers: {{ of: s, status: 200 }} }}]"
        )
    };
    let refused = "step 2 of the script: the controller replica is not running: no gateway \
                   learns of a worker's change until it runs";
    for (stop, start) in [("kill", "restart"), ("pause", "resume")] {
        for (change, later) in [
            ("join: b", ""),
            ("leave: a", ", { join: b }"),
            ("replace: a", ", { join: b }"),
            ("restart: a", ", { join: b }"),
        ] {
            let script = format!(
                "[{{ {stop}: lead }}, {{ {change} }}, {{ {start}: lead }}{later}, \
                 {{ send: {{ as: s }} }}]"
            );
            let loaded = parse(&cell(&script)).map(|_| ());
            let refusal = loaded.expect_err(&format!("the cell loaded: {script}"));
            assert_eq!(format!("{refusal:#}"), refused, "{script}");
        }
    }
    let behind = "[{ kill: lead }, { restart: lead }, { pause: lead }, { resume: lead }, \
                  { join: b }, { restart: a }, { replace: a }, { leave: a }, { send: { as: s } }]";
    parse(&cell(behind)).unwrap();
    let ended = "[{ kill: lead }, { kill: a }, { restart: lead }, { restart: a }, { join: b }, \
                 { send: { as: s } }]";
    parse(&cell(ended)).unwrap();
}

#[test]
fn no_worker_bears_the_name_of_the_controller_replica() {
    let named = |controller: &str| {
        format!(
            "shows: A cell.\n{controller}workers: [{{ name: lead }}]\n\
             script: [{{ kill: lead }}, {{ restart: lead }}, {{ send: {{ as: s }} }}]\n\
             expect: [{{ answers: {{ of: s, status: 200 }} }}]"
        )
    };
    let loaded = parse(&named("controller: { replicas: [lead] }\n")).map(|_| ());
    let refused = loaded.expect_err("the cell loaded with two processes named `lead`");
    assert_eq!(
        format!("{refused:#}"),
        "a worker and the controller replica are both named `lead`"
    );
    parse(&named("")).unwrap();
}

#[test]
fn a_script_kills_restarts_and_replaces_a_gateway_under_a_controller() {
    let cell = |script: &str| {
        format!(
            "shows: A cell.\ncontroller: {{ replicas: [lead] }}\ngateways: [g1, g2]\n\
             workers: [{{ name: a }}]\nscript: {script}\n\
             expect: [{{ answers: {{ of: s, status: 200 }} }}]"
        )
    };
    let whole = "[{ kill: g1 }, { send: { as: s, via: g2 } }, \
                  { until: { metric: { of: lead, name: smg_policy_hosts, is: 1 } } }, \
                  { until: { metric: { of: g2, name: smg_policy_hosts, is: 1 } } }, \
                  { until: { ready: g2 } }, \
                  { restart: g1 }, { restart: g1 }, { replace: g1 }, \
                  { kill: g1 }, { replace: g1 }]";
    parse(&cell(whole)).unwrap();
    let default_gw = "[{ kill: gateway }, { restart: gateway }, { replace: gateway }, \
                       { send: { as: s } }]";
    parse(&under_a_controller(default_gw)).unwrap();
}

#[test]
fn a_gateway_step_is_refused_from_a_state_it_cannot_leave() {
    let cell = |script: &str| {
        format!(
            "shows: A cell.\ncontroller: {{ replicas: [lead] }}\ngateways: [g1, g2]\n\
             workers: [{{ name: a }}, {{ name: b, joins: later }}]\nscript: {script}\n\
             expect: [{{ answers: {{ of: s, status: 200 }} }}]"
        )
    };
    let refuse = |script: &str| format!("{:#}", parse(&cell(script)).unwrap_err());
    let cases = [
        (
            "[{ kill: g1 }, { kill: g1 }, { restart: g1 }, { join: b }, { send: { as: s } }]",
            "step 2 of the script: the gateway `g1` is already stopped",
        ),
        (
            "[{ kill: g1 }, { send: { as: s, via: g1 } }, { restart: g1 }, { join: b }]",
            "step 2 of the script: the gateway `g1` is not running",
        ),
        (
            "[{ kill: g1 }, { send: { as: s } }, { restart: g1 }, { join: b }]",
            "step 2 of the script: the gateway `g1` is not running",
        ),
        (
            "[{ kill: g1 }, { until: { metric: { of: g1, name: smg_policy_hosts, is: 1 } } }, { restart: g1 }, { join: b }, { send: { as: s } }]",
            "step 2 of the script: the gateway `g1` is not running: its page cannot be read",
        ),
        (
            "[{ kill: g1 }, { until: { metric: { of: each, name: smg_policy_hosts, is: 1 } } }, { restart: g1 }, { join: b }, { send: { as: s } }]",
            "step 2 of the script: the gateway `g1` is not running: its page cannot be read",
        ),
        (
            "[{ kill: g1 }, { until: { ready: g1 } }, { restart: g1 }, { join: b }, { send: { as: s } }]",
            "step 2 of the script: the gateway `g1` is not running",
        ),
        (
            "[{ kill: g1 }, { until: { ready: each } }, { restart: g1 }, { join: b }, { send: { as: s } }]",
            "step 2 of the script: the gateway `g1` is not running",
        ),
        (
            "[{ kill: g1 }, { join: b }, { restart: g1 }, { send: { as: s } }]",
            "step 2 of the script: the gateway `g1` is not running: it cannot report a worker's change until it runs",
        ),
        (
            "[{ kill: lead }, { restart: g1 }, { restart: lead }, { join: b }, { send: { as: s } }]",
            "step 2 of the script: the controller replica is not running: a gateway cannot learn its workers until it runs",
        ),
        (
            "[{ pause: lead }, { replace: g1 }, { resume: lead }, { join: b }, { send: { as: s } }]",
            "step 2 of the script: the controller replica is not running: a gateway cannot learn its workers until it runs",
        ),
        (
            "[{ kill: g1 }, { send: { as: s, via: g2 } }, { join: b }]",
            "step 3 of the script: the gateway `g1` is not running: it cannot report a worker's change until it runs",
        ),
    ];
    for (script, want) in cases {
        assert_eq!(refuse(script), want, "{script}");
    }
    let ends = "[{ kill: g1 }, { send: { as: s, via: g2 } }]";
    let no_later = format!(
        "shows: A cell.\ncontroller: {{ replicas: [lead] }}\ngateways: [g1, g2]\n\
         workers: [{{ name: a }}]\nscript: {ends}\n\
         expect: [{{ answers: {{ of: s, status: 200 }} }}]"
    );
    assert_eq!(
        format!("{:#}", parse(&no_later).unwrap_err()),
        "the script ends with the gateway `g1` not running: the rules read its page"
    );
}

#[test]
fn no_worker_bears_the_name_of_a_gateway() {
    let text = "shows: A cell.\ncontroller: { replicas: [lead] }\ngateways: [g1]\n\
                workers: [{ name: g1 }]\nscript: [{ send: { as: s } }]\n\
                expect: [{ answers: { of: s, status: 200 } }]";
    let refused = format!("{:#}", parse(text).unwrap_err());
    assert_eq!(refused, "a worker and a gateway are both named `g1`");
}

#[test]
fn metric_rose_across_gateway_restart_or_replace_is_refused() {
    let make = |script: &str, expect: &str| {
        format!(
            "shows: Metric rose across gateway restart.\n\
             controller: {{ replicas: [lead] }}\n\
             gateways: [g1, g2]\n\
             workers: [{{ name: a }}]\n\
             script: {script}\n\
             expect: {expect}"
        )
    };
    let refuse =
        |script: &str, expect: &str| format!("{:#}", parse(&make(script, expect)).unwrap_err());
    for op in ["restart", "replace"] {
        let s = format!(
            "[{{ mark: m }}, {{ send: {{ as: s, via: g1 }} }}, {{ {op}: g1 }}, {{ mark: after }}]"
        );
        for (of, gw) in [("of: g1, ", "g1"), ("", "g1"), ("of: each, ", "g1")] {
            let to_end = format!(
                "[{{ answers: {{ of: s, status: 200 }} }}, {{ metric: {{ {of}name: smg_worker_selection_total, since: m, rose: 1 }} }}]"
            );
            assert_eq!(
                refuse(&s, &to_end),
                format!("entry 2 of the expected answers: the gateway `{gw}` restarted or was replaced after mark `m`: `rose` cannot span a restart"),
                "{op} / {of} to end"
            );
            let to_mark = format!(
                "[{{ answers: {{ of: s, status: 200 }} }}, {{ metric: {{ {of}name: smg_worker_selection_total, since: m, until: after, rose: 1 }} }}]"
            );
            assert_eq!(
                refuse(&s, &to_mark),
                format!("entry 2 of the expected answers: the gateway `{gw}` restarted or was replaced after mark `m`: `rose` cannot span a restart"),
                "{op} / {of} to mark"
            );
        }
        // Same-generation spans (before restart, after restart, or on untouched g2) remain accepted.
        let valid = format!(
            "[{{ mark: m }}, {{ send: {{ as: s, via: g1 }} }}, {{ mark: before }}, {{ {op}: g1 }}, {{ mark: after }}, {{ send: {{ as: t, via: g1 }} }}]"
        );
        let ok_expect = "[{ answers: { of: s, status: 200 } }, { answers: { of: t, status: 200 } }, \
            { metric: { of: g1, name: smg_worker_selection_total, since: m, until: before, rose: 1 } }, \
            { metric: { of: g1, name: smg_worker_selection_total, since: after, rose: 1 } }, \
            { metric: { of: g2, name: smg_worker_selection_total, since: m, rose: 0 } }]";
        parse(&make(&valid, ok_expect)).unwrap();
    }
}

#[test]
fn metric_mark_while_gateway_is_stopped_is_refused() {
    let make = |expect: &str| {
        format!(
            "shows: Metric mark while gateway is stopped.\n\
             controller: {{ replicas: [lead] }}\n\
             gateways: [g1, g2]\n\
             workers: [{{ name: a }}]\n\
             script: [{{ kill: g1 }}, {{ mark: down }}, {{ send: {{ as: s, via: g2 }} }}, {{ restart: g1 }}]\n\
             expect: {expect}"
        )
    };
    let refuse = |expect: &str| format!("{:#}", parse(&make(expect)).unwrap_err());
    for of in ["of: g1, ", "", "of: each, "] {
        let until_down = format!(
            "[{{ answers: {{ of: s, status: 200 }} }}, {{ metric: {{ {of}name: smg_worker_selection_total, until: down, is: 0 }} }}]"
        );
        assert_eq!(
            refuse(&until_down),
            "entry 2 of the expected answers: the gateway `g1` is not running at mark `down`",
            "{of} until"
        );
        let since_down = format!(
            "[{{ answers: {{ of: s, status: 200 }} }}, {{ metric: {{ {of}name: smg_worker_selection_total, since: down, rose: 0 }} }}]"
        );
        assert_eq!(
            refuse(&since_down),
            "entry 2 of the expected answers: the gateway `g1` is not running at mark `down`",
            "{of} since"
        );
    }
    // Timing-only mark or reading running g2 at `down` stays allowed.
    parse(&make(
        "[{ answers: { of: s, status: 503, headers: { retry-after: { min: 1, less_seconds_since: down } } } }, \
          { metric: { of: g2, name: smg_worker_selection_total, until: down, is: 0 } }]",
    ))
    .unwrap();
}
