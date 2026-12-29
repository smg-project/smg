use smg_grand_central::{
    document::{FilterSpec, PolicySpec, API_VERSION},
    engine::{
        Candidate, Constraints, Decision, Filter, PoolFacts, RequestFacts, Scratch, WorkerId,
    },
    stages::{StageBuild, StageError, StageRegistry},
};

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
    let kept = decide(2);
    let target = kept
        .pick()
        .expect("a pick")
        .targets
        .first()
        .expect("a target");
    assert_eq!(target.id, WorkerId(89));
    let Decision::Shed(shed) = decide(3) else {
        panic!("the row lacks three free slots");
    };
    assert_eq!(shed.emptied_by, "min-free");
}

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

#[test]
fn capacity_accepts_a_refusal_block_and_validates_its_fields() {
    let block = "{has-capacity: {refuse_when_all_overloaded: true, refusal: {status: 529, headers: {x-busy: workers}}}}";
    let document = capacity_document(block, "").expect("has-capacity.refusal parses");
    let written = serde_yaml::to_string(&document.profiles["default"].filter).expect("writes");
    assert!(written.contains("status: 529"), "{written}");
    assert!(written.contains("x-busy: workers"), "{written}");
    let refused = document
        .validate()
        .expect_err("a host without answering_refusal_blocks refuses the block");
    assert_eq!(
        refused.field_path(),
        "profiles.default.filter[1].has-capacity.refusal"
    );
    #[cfg(feature = "in-process")]
    {
        let answers = StageRegistry::builtin().answering_refusal_blocks();
        document
            .validate_in(&answers, &[])
            .expect("a host answering refusal blocks accepts it");
    }
    let bad_status = capacity_document("{has-capacity: {refusal: {status: 200}}}", "")
        .expect("bad status parses");
    assert_eq!(
        bad_status
            .validate()
            .expect_err("200 is outside 400..=599")
            .field_path(),
        "profiles.default.filter[1].has-capacity.refusal.status"
    );
    let kept_header = capacity_document(
        "{has-capacity: {refusal: {headers: {retry-after: \"5\"}}}}",
        "",
    )
    .expect("reserved header parses");
    assert_eq!(
        kept_header
            .validate()
            .expect_err("retry-after is host-owned")
            .field_path(),
        "profiles.default.filter[1].has-capacity.refusal.headers"
    );
    let empty = capacity_document(
        "{has-capacity: {refuse_when_all_overloaded: true, refusal: {}}}",
        "",
    )
    .expect("empty refusal parses");
    let plain = capacity_document("{has-capacity: {refuse_when_all_overloaded: true}}", "")
        .expect("plain parses");
    assert_eq!(
        serde_json::to_string(&empty).expect("json"),
        serde_json::to_string(&plain).expect("json")
    );
    assert_eq!(
        empty.digest().expect("digest"),
        plain.digest().expect("digest")
    );
}

#[test]
fn has_capacity_limits_validates_valid_metrics_and_rejects_invalid_rules() {
    let valid_yaml = format!(
        "apiVersion: {API_VERSION}
signals:
  kv_used: {{ unit: tokens }}
  kv_cap: {{ unit: tokens }}
profiles:
  default:
    filter:
      - healthy
      - has-capacity:
          limits:
            - limit: 4
              headroom_percent: 25
              metrics:
                - name: candidate.in_flight
                - name: load.queued
                  multiplier: 0.5
            - limit: 1000
              headroom_percent: 10
              metrics:
                - name: load.running
                  multiplier: 100
                - name: request.prompt_tokens
                - name: request.max_output_tokens
            - limit: load.max_running
              headroom_percent: 20
              metrics:
                - name: candidate.in_flight
            - limit: signal.kv_cap
              headroom_percent: 10
              metrics:
                - name: signal.kv_used
          refuse_when_all_overloaded: true
          refusal:
            status: 529
            headers:
              x-busy: profile-limits
    pick: round-robin
bindings:
  - match: {{ model: \"*\" }}
    profile: default
"
    );
    let doc: PolicySpec = serde_yaml::from_str(&valid_yaml).expect("valid limits spec parses");
    assert_eq!(
        doc.validate()
            .expect_err("stock catalog rejects refusal block")
            .field_path(),
        "profiles.default.filter[1].has-capacity.refusal"
    );
    #[cfg(feature = "in-process")]
    {
        let catalog = StageRegistry::builtin().answering_refusal_blocks();
        let engine = doc
            .validate_in(&catalog, &[])
            .expect("host answering refusal blocks accepts limits + refusal");
        assert!(engine.needs().loads);
        assert!(engine.needs().prompt_size);
        assert!(engine.needs().signal_cells);
    }

    let empty = capacity_document("{has-capacity: {limits: []}}", "").expect("empty limits parses");
    let plain = capacity_document("{has-capacity: {}}", "").expect("plain parses");
    assert_eq!(
        serde_json::to_string(&empty).expect("json"),
        serde_json::to_string(&plain).expect("json")
    );
    assert_eq!(
        empty.digest().expect("digest"),
        plain.digest().expect("digest")
    );

    let invalid_cases = [
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: load.queued}], reopen_at_percent: 90}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].reopen_at_percent",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: sent.requests}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: sent.tokens}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: sent.uncached_tokens}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: sent.in_flight}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: request.unknown}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: candidate.unknown}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: signal.missing}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: load.queued}, {name: load.queued}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[1].name",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: []}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics",
        ),
        (
            "{has-capacity: {limits: [{limit: 1000, metrics: [{name: request.prompt_tokens}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics",
        ),
        (
            "{has-capacity: {limits: [{metrics: [{name: load.queued}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].limit",
        ),
        (
            "{has-capacity: {limits: [{limit: 0, metrics: [{name: load.queued}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].limit",
        ),
        (
            "{has-capacity: {limits: [{limit: 1e13, metrics: [{name: load.queued}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].limit",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: load.queued, multiplier: 0}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].multiplier",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, metrics: [{name: load.queued, multiplier: -1}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].metrics[0].multiplier",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, headroom_percent: -1, metrics: [{name: load.queued}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].headroom_percent",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, headroom_percent: 100, metrics: [{name: load.queued}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].headroom_percent",
        ),
        (
            "{has-capacity: {limits: [{limit: 4, headroom_percent: 10.5, metrics: [{name: load.queued}]}]}}",
            "profiles.default.filter[1].has-capacity.limits[0].headroom_percent",
        ),
        (
            "{has-capacity: {limits: [\
                {limit: 1, metrics: [{name: load.queued}]},\
                {limit: 2, metrics: [{name: load.queued}]},\
                {limit: 3, metrics: [{name: load.queued}]},\
                {limit: 4, metrics: [{name: load.queued}]},\
                {limit: 5, metrics: [{name: load.queued}]},\
                {limit: 6, metrics: [{name: load.queued}]},\
                {limit: 7, metrics: [{name: load.queued}]}\
            ]}}",
            "profiles.default.filter[1].has-capacity.limits",
        ),
    ];
    for (entry, expected_path) in invalid_cases {
        let doc = capacity_document(entry, "").unwrap_or_else(|e| panic!("parse {entry}: {e}"));
        let err = match doc.validate() {
            Err(err) => err,
            Ok(_) => panic!("expected validation error for {entry}"),
        };
        assert_eq!(err.field_path(), expected_path, "{entry}: {err}");
    }
}

#[test]
fn has_capacity_limits_filters_steers_refuses_and_keeps_empty_limits_inert() {
    use smg_grand_central::engine::{LiftedVeto, LoadRow, ShedReason};

    let build = |filter: &str| {
        let yaml = format!(
            "apiVersion: {API_VERSION}
profiles:
  default:
    filter: [healthy, {filter}]
    score: [least-requests]
    pick: best
bindings:
  - match: {{ model: \"*\" }}
    profile: default
"
        );
        let doc: PolicySpec = serde_yaml::from_str(&yaml).expect("spec parses");
        doc.validate().expect("spec validates")
    };
    let row = |pos: u32, in_flight: u32, load: Option<LoadRow>, overloaded: bool| {
        let mut c = Candidate::default();
        c.position = pos;
        c.id = WorkerId(100 + u64::from(pos));
        c.in_flight = in_flight;
        c.health.healthy = true;
        c.health.overloaded = overloaded;
        c.has_capacity = true;
        c.load = load;
        c
    };
    let decide = |engine: &smg_grand_central::engine::Engine,
                  facts: &RequestFacts<'_>,
                  rows: &[Candidate]| {
        let mut pool = PoolFacts::default();
        pool.pool_size = rows.len() as u32;
        engine.decide(
            facts,
            &pool,
            rows,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };

    // candidate.in_flight + request.prompt_tokens + headroom_percent (1000 * 0.9 = 900).
    let filter_steer = "{has-capacity: {limits: [{limit: 1000, headroom_percent: 10, metrics: [\
        {name: candidate.in_flight, multiplier: 100}, \
        {name: request.prompt_tokens}, \
        {name: request.max_output_tokens}]}]}}";
    let filter_shed = "{has-capacity: {refuse_when_all_overloaded: true, limits: [{limit: 1000, headroom_percent: 10, metrics: [\
        {name: candidate.in_flight, multiplier: 100}, \
        {name: request.prompt_tokens}, \
        {name: request.max_output_tokens}]}]}}";
    let steer_engine = build(filter_steer);
    let shed_engine = build(filter_shed);

    // Worker 0 has in_flight 5 (500), worker 1 has in_flight 1 (100) and health.overloaded = true.
    // Profile's own limits govern alone (ignoring health.overloaded).
    let rows = [row(0, 5, None, false), row(1, 1, None, true)];
    let mut facts = RequestFacts::default();
    facts.prompt_tokens = 399;
    // Worker 0: 500 + 399 = 899 < 900 (kept); worker 1: 100 + 399 = 499 < 900 (kept, fewer requests -> picked).
    let decision = decide(&steer_engine, &facts, &rows);
    let pick = decision.pick().expect("pick");
    assert_eq!(pick.targets.first().expect("t").id, WorkerId(101));
    assert_eq!(pick.trace.lifted, LiftedVeto::None);

    // Prompt 400 -> worker 0 hits exact ceiling 900 (dropped); only worker 1 stays.
    let rows_prefer_0 = [row(0, 5, None, false), row(1, 4, None, false)];
    facts.prompt_tokens = 400;
    // Worker 0: 500 + 400 = 900 (dropped); worker 1: 400 + 400 = 800 < 900 (kept).
    let decision = decide(&shed_engine, &facts, &rows_prefer_0);
    let pick = decision.pick().expect("worker 1 kept");
    assert_eq!(pick.targets.first().expect("t").id, WorkerId(101));

    // Prompt 500 -> both at/over ceiling 900.
    facts.prompt_tokens = 500;
    // Steer falls back via profile scorer (least-requests -> worker 1) with LiftedVeto::Overload.
    let decision = decide(&steer_engine, &facts, &rows_prefer_0);
    let steered = decision.pick().expect("steered fallback");
    assert_eq!(steered.targets.first().expect("t").id, WorkerId(101));
    assert_eq!(steered.trace.lifted, LiftedVeto::Overload);
    // Shed refuses as Saturated ("not-overloaded").
    let Decision::Shed(shed) = decide(&shed_engine, &facts, &rows_prefer_0) else {
        panic!("expected shed when all workers at limit");
    };
    assert_eq!(shed.reason, ShedReason::Saturated);
    assert_eq!(shed.emptied_by, "not-overloaded");

    // Empty limits behaves identically to bare has-capacity (honors health.overloaded).
    let empty_engine = build("{has-capacity: {limits: [], refuse_when_all_overloaded: true}}");
    let overloaded_rows = [row(0, 0, None, true)];
    let Decision::Shed(shed) = decide(&empty_engine, &RequestFacts::default(), &overloaded_rows)
    else {
        panic!("empty limits should keep bare has-capacity overload check");
    };
    assert_eq!(shed.reason, ShedReason::Saturated);
}
