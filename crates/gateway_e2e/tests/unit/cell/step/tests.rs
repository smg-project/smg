use super::*;
use crate::cell::parse;

#[test]
fn an_until_reads_the_gateway_that_is_to_answer_ready() {
    let until: Until = serde_yaml::from_str("{ ready: each, within_ms: 400 }").unwrap();
    assert_eq!(until.condition, Condition::Ready("each".to_string()));
    assert_eq!(until.condition.word(), "ready");
    assert_eq!(until.within_ms, 400);
    let refused = serde_yaml::from_str::<Until>("{ ready: ~ }").unwrap_err();
    assert!(
        refused.to_string().contains("`until` waits for one of"),
        "{refused}"
    );
}

#[test]
fn a_wait_for_ready_names_a_gateway_or_each() {
    let cell = |ready: &str| {
        format!(
            "shows: A cell.\ncontroller: {{ replicas: [lead] }}\ngateways: [g1, g2]\n\
             workers: [{{ name: a }}]\nscript: [{{ until: {{ ready: {ready} }} }}, \
             {{ send: {{ as: s }} }}]\nexpect: [{{ answers: {{ of: s, status: 200 }} }}]"
        )
    };
    parse(&cell("each")).unwrap();
    parse(&cell("g2")).unwrap();
    for other in ["lead", "a", "gateway"] {
        let refused = format!("{:#}", parse(&cell(other)).unwrap_err());
        assert_eq!(
            refused,
            format!("step 1 of the script: no gateway is named `{other}`")
        );
    }
}

#[test]
fn a_pause_and_a_resume_read_as_steps_of_a_process() {
    let steps: Vec<Step> = serde_yaml::from_str("[{ pause: lead }, { resume: lead }]").unwrap();
    let lead = || "lead".to_string();
    assert_eq!(steps, [Step::Pause(lead()), Step::Resume(lead())]);
    for word in ["pause", "resume"] {
        let refused = serde_yaml::from_str::<Step>(&format!("{{ {word}: ~ }}")).unwrap_err();
        assert!(
            refused.to_string().contains("a step is one of"),
            "{refused}"
        );
    }
}

#[test]
fn a_health_step_names_a_running_worker_of_either_wire() {
    let cell = |workers: &str, steps: &str| {
        format!(
            "shows: A cell.\nworkers: [{workers}]\nscript: [{steps}, {{ send: {{ as: s }} }}]\n\
             expect: [{{ answers: {{ of: s, status: 200 }} }}]"
        )
    };
    let off = "{ health: { worker: b, serving: false } }";
    for workers in [
        "{ name: a }, { name: b }",
        "{ name: a, wire: grpc }, { name: b, wire: grpc }",
    ] {
        let read = parse(&cell(workers, off)).unwrap();
        let health = Health {
            worker: "b".to_string(),
            serving: false,
        };
        assert_eq!(read.script[0], Step::Health(health), "{workers}");
    }
    for (workers, steps, said) in [
        (
            "{ name: a }",
            "{ health: { worker: gone, serving: true } }",
            "step 1 of the script: no worker is named `gone`",
        ),
        (
            "{ name: a }, { name: b }",
            "{ kill: b }, { health: { worker: b, serving: true } }",
            "step 2 of the script: the worker `b` is not running",
        ),
        (
            "{ name: a }, { name: b, joins: later }",
            "{ health: { worker: b, serving: true } }, { join: b }",
            "step 1 of the script: the worker `b` has not joined yet",
        ),
        (
            "{ name: a }",
            "{ health: { worker: a } }",
            "missing field `serving`",
        ),
        ("{ name: a }", "{ health: ~ }", "a step is one of"),
    ] {
        let refused = format!("{:#}", parse(&cell(workers, steps)).unwrap_err());
        assert!(refused.contains(said), "{steps}: {refused}");
    }
}
