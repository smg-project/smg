use crate::cell::parse;

/// A cell under the controller `lead` whose script is `script`.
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
    // A gateway's page is read whatever the controller's process does.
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
    // With no controller, the name is no process of the cell.
    let alone =
        "shows: A cell.\nworkers: [{ name: a }]\nscript: [{ pause: lead }, { send: { as: s } }]\n\
                 expect: [{ answers: { of: s, status: 200 } }]";
    let refused = format!("{:#}", parse(alone).unwrap_err());
    assert_eq!(refused, "step 1 of the script: no worker is named `lead`");
}

/// Under a controller a worker's change reaches a gateway through the
/// controller alone, and so does a restarted worker's health: behind a `kill`
/// or a `pause` the step would wait out its time on the gateways.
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
    // Once the replica runs again, each of the four loads.
    let behind = "[{ kill: lead }, { restart: lead }, { pause: lead }, { resume: lead }, \
                  { join: b }, { restart: a }, { replace: a }, { leave: a }, { send: { as: s } }]";
    parse(&cell(behind)).unwrap();
    // A worker ends at any time: no gateway is asked.
    let ended = "[{ kill: lead }, { kill: a }, { restart: lead }, { restart: a }, { join: b }, \
                 { send: { as: s } }]";
    parse(&cell(ended)).unwrap();
}

/// A `kill` or a `restart` of a name reaches the controller replica of that
/// name first: a worker of the same name could not be told apart from it.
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
    // With no controller the name is the worker's own.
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
