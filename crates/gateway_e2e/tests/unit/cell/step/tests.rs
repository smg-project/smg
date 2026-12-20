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
