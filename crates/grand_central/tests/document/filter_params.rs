//! A document supplies the parameters of a filter registered by its host.

use smg_grand_central::{
    document::{FilterSpec, PolicySpec, API_VERSION},
    engine::{
        Candidate, Constraints, Decision, Filter, PoolFacts, RequestFacts, Scratch, WorkerId,
    },
    stages::{StageBuild, StageError, StageRegistry},
};

/// Keeps the workers with `slots` of their eight request slots free.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MinFree {
    slots: u32,
}

impl Filter for MinFree {
    fn name(&self) -> &'static str {
        "min-free"
    }

    fn keep(&self, _: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        candidate.in_flight.saturating_add(self.slots) <= 8
    }
}

#[test]
fn a_yaml_parameter_moves_the_rows_kept() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("min-free", |build: &mut StageBuild<'_>| {
            let rule: MinFree = build.params()?;
            if rule.slots == 0 {
                return Err(StageError::bad("slots", rule.slots, "above zero"));
            }
            Ok(Box::new(rule))
        })
        .expect("a free name");
    // One healthy row with six of its eight slots taken.
    let mut row = Candidate::default();
    row.id = WorkerId(89);
    row.in_flight = 6;
    row.health.healthy = true;
    let rows = [row];
    let decide = |slots: u32| {
        let document: PolicySpec = serde_yaml::from_str(&format!(
            "apiVersion: {API_VERSION}
profiles:
  default:
    filter:
      - healthy
      - min-free: {{ slots: {slots} }}
    pick: random
"
        ))
        .expect("a well-formed document");
        let engine = document.validate_in(&catalog, &[]).expect("validates");
        let mut pool = PoolFacts::default();
        pool.pool_size = rows.len() as u32;
        engine.decide(
            &RequestFacts::default(),
            &pool,
            &rows,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    // The document asks two free slots: the row has them and is the pick.
    let kept = decide(2);
    let target = kept
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target");
    assert_eq!(target.id, WorkerId(89));
    // It asks three: the filter leaves nobody, and the shed names it.
    let Decision::Shed(shed) = decide(3) else {
        panic!("the row lacks three free slots");
    };
    assert_eq!(shed.emptied_by, "min-free");
}

/// A document whose one binding decides by a profile with `filter` written in.
fn capacity_document(filter: &str, overload: &str) -> Result<PolicySpec, serde_yaml::Error> {
    serde_yaml::from_str(&format!(
        "apiVersion: {API_VERSION}
profiles:
  default:
    filter: [healthy, {filter}]
    pick: round-robin
bindings:
  - match: {{ model: \"*\" }}
    profile: default
{overload}"
    ))
}

#[test]
fn capacity_accepts_a_refusal_and_refuses_unknown_keys() {
    let refusing = "{has-capacity: {refuse_when_all_overloaded: true}}";
    let document = capacity_document(refusing, "").expect("the parameter form parses");
    let written = serde_yaml::to_string(&document.profiles["default"].filter).expect("writes");
    assert!(
        written.contains("refuse_when_all_overloaded: true"),
        "{written}"
    );
    document.validate().expect("the parameter form builds");
    let unknown = capacity_document("{has-capacity: {refuse: true}}", "")
        .expect_err("an unknown key is refused")
        .to_string();
    assert!(unknown.contains("unknown field `refuse`"), "{unknown}");
}

#[test]
fn capacity_accepts_an_omitted_refusal_but_requires_a_boolean_when_present() {
    for (params, accepted) in [
        ("{}", true),
        (r#"{"refuse_when_all_overloaded":false}"#, true),
        (r#"{"refuse_when_all_overloaded":true}"#, true),
        (r#"{"refuse_when_all_overloaded":null}"#, false),
    ] {
        let entry = format!(r#"{{"has-capacity":{params}}}"#);
        assert_eq!(
            serde_json::from_str::<FilterSpec>(&entry).is_ok(),
            accepted,
            "{entry}"
        );
        assert_eq!(
            serde_yaml::from_str::<FilterSpec>(&entry).is_ok(),
            accepted,
            "{entry}"
        );
    }
    let blank = "has-capacity:\n  refuse_when_all_overloaded:\n";
    assert!(serde_yaml::from_str::<FilterSpec>(blank).is_err());
}

#[test]
fn a_refusal_that_differs_from_the_bindings_shed_word_is_refused() {
    let shed = "    overload: { shed_when_all_vetoed: true }\n";
    let steering = "{has-capacity: {refuse_when_all_overloaded: false}}";
    let document = capacity_document(&format!("not-overloaded, {steering}"), shed).expect("parses");
    let refused = document.validate().expect_err("two words for one binding");
    assert!(
        refused.to_string().contains("refuse_when_all_overloaded"),
        "{refused}"
    );
    let agreeing = "{has-capacity: {refuse_when_all_overloaded: true}}";
    capacity_document(&format!("not-overloaded, {agreeing}"), shed)
        .expect("parses")
        .validate()
        .expect("one word");
}
