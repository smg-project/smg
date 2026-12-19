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
