use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::SpecError,
    engine::{
        decision::LimitAmount,
        in_process::{take_unfiled, take_would_refuse},
    },
    service::controller::{
        decision_slots::tests::encode::{frame_of, member_of, ENCODED, PUSHING},
        replication::election::taken,
        Controller,
    },
};

mod led_before;
mod trued;

fn admitting(pair: bool, generation: u64, admission: &Value) -> PolicySpec {
    let (profiles, bindings) = if pair {
        (
            json!({
                "prefills": { "filter": ["healthy"], "pick": "random" },
                "decodes": { "filter": ["healthy"], "pick": "random" }
            }),
            json!([
                { "plan": "pd-pair",
                  "profile": { "prefill": "prefills", "decode": "decodes" },
                  "admission": "batch" },
                { "profile": "prefills" }
            ]),
        )
    } else {
        (
            json!({ "turns": { "filter": ["healthy"], "pick": "round-robin" } }),
            json!([{ "match": { "model": "*" }, "profile": "turns", "admission": "batch" }]),
        )
    };
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": profiles,
        "admissions": { "batch": admission },
        "bindings": bindings
    });
    serde_json::from_value(written).expect("a well-formed document")
}

fn limiting(pair: bool, generation: u64, share: f64, limits: &Value) -> PolicySpec {
    let admission = json!({ "share": share, "rate_limits": limits });
    admitting(pair, generation, &admission)
}

fn served_spec(document: &PolicySpec) -> AppliedSpec {
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    staged(document, &catalog)
}

fn judged(document: &PolicySpec) -> Result<AppliedSpec, SpecError> {
    let digest = document.digest().expect("the document digests");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    AppliedSpec::validate_digested(document, digest, &catalog, &[])
}

fn refused(document: &PolicySpec) -> SpecError {
    judged(document).expect_err("a refused document")
}

fn series_of(store: &MemoryStore) -> String {
    let mut page = String::new();
    store.deciding(|world| world.applied().render_series(&mut page));
    page
}

fn counted(page: &str, place: usize, result: &str) -> u64 {
    let name = "smg_policy_admission_rate_limit_requests_total";
    let row = format!(r#"{name}{{admission="batch",rate_limit="{place}",result="{result}""#);
    let rows: Vec<&str> = page.lines().filter(|line| line.starts_with(&row)).collect();
    assert!(!rows.is_empty(), "no row {row} on the page:\n{page}");
    let count = |line: &&str| -> u64 {
        let (_, count) = line.rsplit_once(' ').expect("a row's count");
        count.parse().expect("a count")
    };
    rows.iter().map(count).sum()
}

fn sized(mut frame: proto::DecideRequest, size: u32, attempt: u32) -> proto::DecideRequest {
    frame.body_tokens = size;
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.attempt = attempt;
    frame
}

fn limited(decision: &Decision) -> Option<u16> {
    match decision {
        Decision::Shed(shed) => {
            let named =
                (shed.reason, shed.emptied_by) == (ShedReason::FlowLimit, "admission-limit");
            (named && !shed.wait_allowed && shed.side.is_none()).then_some(shed.retry_after_secs)
        }
        Decision::Pick(_) | Decision::Queue(_) => None,
    }
}

fn lacking(decision: &Decision) -> Option<LimitAmount> {
    match decision {
        Decision::Shed(shed) if shed.emptied_by == "admission-limit" => shed.amount,
        Decision::Shed(_) | Decision::Pick(_) | Decision::Queue(_) => None,
    }
}

#[test]
fn a_frame_is_charged_at_its_controller_by_the_size_it_states() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    let limits = json!([
        { "by": "admission", "requests_per_minute": 100, "tokens_per_minute": 100 },
        { "tokens_per_minute": 50 }
    ]);
    let applied = store.apply(served_spec(&limiting(false, 1, 1.0, &limits)));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8, size: u32, attempt: u32| {
        let frame = sized(frame_for(MODEL, id, u64::from(id)), size, attempt);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        let _unfiled = take_unfiled();
        let _lacked = take_would_refuse();
        decision
    };
    let page = series_of(&store);
    assert!(page.contains("# TYPE smg_policy_admission_rate_limit_requests_total counter\n"));
    assert!(page.contains(
        "smg_policy_admission_rate_limit_counters{admission=\"batch\",rate_limit=\"0\"} 1\n"
    ));
    assert_eq!(counted(&page, 0, "passed"), 0, "nothing charged yet");

    assert!(decided(1, 30, 0).pick().is_some());
    assert!(decided(2, 30, 0).pick().is_some());
    assert!(decided(3, 60, 0).pick().is_some());
    let page = series_of(&store);
    let counts = |page: &str| ["passed", "would-refuse"].map(|result| counted(page, 0, result));
    assert_eq!(
        counts(&page),
        [2, 1],
        "the size the frame states is charged"
    );
    assert!(decided(4, 0, 0).pick().is_some());
    assert_eq!(counts(&series_of(&store)), [3, 1]);
    assert!(decided(5, 60, 1).pick().is_some());
    let page = series_of(&store);
    assert_eq!(counts(&page), [3, 1], "a retry is not judged");
    assert_eq!(counted(&page, 1, "no-tenant"), 2);
    assert_eq!(counted(&page, 1, "would-refuse"), 2);
    assert_eq!(counted(&page, 1, "passed"), 0);
    let mut named = sized(frame_for(MODEL, 6, 6), 20, 0);
    let facts = named.facts.as_mut().expect("the case's frame has facts");
    let acme = proto::identity::Form::Plain("acme".to_owned());
    facts.tenant = Some(proto::Identity { form: Some(acme) });
    let decision = served(&store, &objects, named, GATEWAY, (now, now), None);
    assert!(decision.pick().is_some());
    let page = series_of(&store);
    let by_tenant = ["passed", "no-tenant", "would-refuse"].map(|result| counted(&page, 1, result));
    assert_eq!(by_tenant, [1, 2, 2]);
}

/// The hint gives seconds until the budget has room. Zero here means no retry can fit the frame.
#[test]
fn a_frame_over_a_limit_in_enforce_is_refused_at_its_controller() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    // A gateway deciding alone at half share gets one request and five tokens per minute.
    let limits = json!([
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" },
        { "by": "admission", "tokens_per_minute": 10, "mode": "enforce" }
    ]);
    let applied = store.apply(served_spec(&limiting(false, 1, 0.5, &limits)));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8, size: u32| {
        let frame = sized(frame_for(MODEL, id, u64::from(id)), size, 0);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        let _unfiled = take_unfiled();
        decision
    };
    let over = decided(1, 11);
    assert_eq!(limited(&over), Some(0), "no retry helps");
    assert_eq!(lacking(&over), Some(LimitAmount::Tokens));
    assert!(decided(2, 6).pick().is_some());
    assert!(decided(3, 4).pick().is_some());
    let fourth = decided(4, 0);
    assert_eq!(lacking(&fourth), Some(LimitAmount::Requests));
    let hint = limited(&fourth).expect("the frame is over the whole budget");
    assert!((1..=30).contains(&hint), "{hint} seconds");
    let page = series_of(&store);
    let counts = |place: usize| ["passed", "refused"].map(|result| counted(&page, place, result));
    assert_eq!([counts(0), counts(1)], [[2, 1], [2, 1]]);
}

#[test]
fn a_frame_is_judged_by_the_bucket_of_its_limits_seconds_of_burst() {
    let deciding = |amount: &str, a_minute: u32| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        for name in ["w0", "w1"] {
            ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
        }
        let stated = json!({ "by": "admission", amount: a_minute, "burst_s": 2 });
        let mut limits = json!([stated]);
        limits[0]["mode"] = json!("enforce");
        let applied = store.apply(served_spec(&limiting(false, 1, 0.5, &limits)));
        applied.expect("above the unbound start");
        let now = Instant::now();
        move |id: u8, size: u32| {
            let frame = sized(frame_for(MODEL, id, u64::from(id)), size, 0);
            let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
            let _unfiled = take_unfiled();
            (limited(&decision), lacking(&decision))
        }
    };
    let decided = deciding("requests_per_minute", 60);
    assert_eq!(decided(1, 0), (None, None));
    assert_eq!(decided(2, 0), (None, None));
    assert_eq!(decided(3, 0), (Some(1), Some(LimitAmount::Requests)));
    // Four tokens leave two in debt. The next token needs three seconds of refill.
    let decided = deciding("tokens_per_minute", 60);
    assert_eq!(decided(1, 61), (Some(0), Some(LimitAmount::Tokens)));
    assert_eq!(decided(2, 4), (None, None));
    assert_eq!(decided(3, 1), (Some(3), Some(LimitAmount::Tokens)));
}

#[test]
fn a_pairs_frame_is_charged_and_refused_at_its_controller() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for (name, role) in [("p0", Role::Prefill), ("d0", Role::Decode)] {
        side_member(&store, &objects, name, role, None);
    }
    let limits = json!([
        { "by": "admission", "tokens_per_minute": 20 },
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" }
    ]);
    let applied = store.apply(served_spec(&limiting(true, 1, 1.0, &limits)));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let decided = |n: u8, size: u32| {
        let frame = sized(at_prefill(n, WireModes::HTTP, None), size, 0);
        let decision = served_pair(&store, &objects, frame, GATEWAY, now);
        let _lacked = take_would_refuse();
        decision
    };
    assert_eq!(pairs_of(&decided(1, 15)).len(), 1);
    assert_eq!(pairs_of(&decided(2, 15)).len(), 1);
    let page = series_of(&store);
    let tokens = ["passed", "would-refuse"].map(|result| counted(&page, 0, result));
    assert_eq!(
        tokens,
        [1, 1],
        "a pair is charged the size its frame states"
    );
    let hint = limited(&decided(3, 1)).expect("the third pair is refused");
    assert!((1..=30).contains(&hint), "{hint} seconds");
    let page = series_of(&store);
    let requests = ["passed", "refused"].map(|result| counted(&page, 1, result));
    assert_eq!(requests, [2, 1]);
}

#[test]
fn a_controllers_catalog_takes_limits_and_keeps_one_refusal() {
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    let limits = json!([{ "by": "admission", "requests_per_minute": 5 }]);
    let alone = judged(&limiting(false, 1, 0.25, &limits));
    assert!(alone.is_ok(), "limits alone are taken");
    let lined = |mode: &str| {
        json!({
            "load_limits": { "single": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "mode": mode,
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
            "rate_limits": limits
        })
    };
    let counted = judged(&admitting(false, 1, &lined("count-only")));
    assert!(
        counted.is_ok(),
        "rate limits beside a load limit under count-only"
    );
    let held = judged(&admitting(false, 1, &lined("enforce")));
    assert!(
        held.is_ok(),
        "rate limits beside a load limit under enforce"
    );
    let starved = json!([{ "by": "admission", "tokens_per_minute": 9, "mode": "enforce" }]);
    let told = lacks(
        "admissions.batch.rate_limits[0].mode",
        "a rate limit in `enforce` whose amount times `share` is under 1",
    );
    assert_eq!(refused(&limiting(false, 1, 0.1, &starved)), told);
    let counted = json!([{ "by": "admission", "tokens_per_minute": 9 }]);
    assert!(judged(&limiting(false, 1, 0.1, &counted)).is_ok());
}

fn naming(mut frame: proto::DecideRequest, number: u32) -> proto::DecideRequest {
    frame.named_worker = Some(number);
    frame
}

fn counting(stock: &PolicySpec) -> PolicySpec {
    let mut written = serde_json::to_value(stock).expect("the document serializes");
    written["generation"] = json!(1);
    let limit = json!({ "by": "admission", "tokens_per_minute": 10 });
    written["admissions"] = json!({ "batch": { "rate_limits": [limit] } });
    written["bindings"][0]["admission"] = json!("batch");
    serde_json::from_value(written).expect("a well-formed document")
}

fn store_serving(document: &PolicySpec) -> Arc<MemoryStore> {
    let store = Arc::new(MemoryStore::new());
    let applied = store.apply(served_spec(document));
    applied.expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    store
}

fn charged(store: &MemoryStore) -> [u64; 2] {
    let page = series_of(store);
    ["passed", "would-refuse"].map(|result| counted(&page, 0, result))
}

#[test]
fn a_frame_that_names_its_worker_is_charged_by_the_size_it_states() {
    let now = Instant::now();
    let limits = json!([{ "by": "admission", "tokens_per_minute": 10 }]);
    let store = store_serving(&limiting(false, 1, 1.0, &limits));
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    let frame = naming(sized(frame_for(MODEL, 1, 1), 11, 0), 0);
    let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
    assert!(decision.pick().is_some());
    assert_eq!(charged(&store), [0, 1], "under no target source");
    assert_eq!(take_would_refuse(), Some(LimitAmount::Tokens));

    let ring = PolicySpec::preset("consistent_hashing").expect("a preset of this build");
    let store = store_serving(&counting(&ring));
    let objects = holder(&store);
    let names = ["s0", "s1", "s2"];
    for name in names {
        side_member(&store, &objects, name, Role::Single, None);
    }
    let asked = |id: u8| {
        let frame = naming(sized(frame_for(PAIRED, id, u64::from(id)), 11, 0), 1);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        assert_eq!(take_would_refuse(), Some(LimitAmount::Tokens), "{id}");
        decision
    };
    assert!(asked(1).pick().is_some());
    assert_eq!(charged(&store), [0, 1], "at the place its number reaches");
    // When all workers are overloaded the decision falls back to the unnamed path.
    for name in names {
        let object = objects
            .registry()
            .get_by_url(&format!("http://{name}:8000"));
        object.expect("its object").set_overloaded(true);
    }
    assert!(asked(2).pick().is_some());
    assert_eq!(charged(&store), [0, 2], "where no worker can be counted");
}

#[test]
fn a_pairs_frame_that_names_its_worker_is_charged_by_the_size_it_states() {
    let now = Instant::now();
    let limits = json!([{ "by": "admission", "tokens_per_minute": 10 }]);
    let stock = |prefill: &str, decode: &str| {
        let stock = PolicySpec::pair_presets(prefill, decode).expect("presets of this build");
        counting(&stock)
    };
    let documents = [
        limiting(true, 1, 1.0, &limits),
        stock("consistent_hashing", "consistent_hashing"),
        stock("round_robin", "consistent_hashing"),
    ];
    for (road, document) in documents.iter().enumerate() {
        let store = store_serving(document);
        let objects = holder(&store);
        for (name, role) in [("p0", Role::Prefill), ("d0", Role::Decode)] {
            side_member(&store, &objects, name, role, None);
        }
        let frame = naming(sized(at_prefill(1, WireModes::HTTP, None), 11, 0), 0);
        let decision = served_pair(&store, &objects, frame, GATEWAY, now);
        assert_eq!(pairs_of(&decision).len(), 1, "road {road}");
        assert_eq!(charged(&store), [0, 1], "road {road}");
        let lacked = take_would_refuse();
        assert_eq!(lacked, Some(LimitAmount::Tokens), "road {road}");
    }
}

fn encoding(generation: u64, limits: &Value) -> PolicySpec {
    let sides = json!({ "encode": "encoders", "prefill": "prefills", "decode": "decodes" });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "profiles": {
            "encoders": { "filter": ["healthy"], "pick": "random" },
            "prefills": { "filter": ["healthy"], "pick": "random" },
            "decodes": { "filter": ["healthy"], "pick": "random" }
        },
        "admissions": { "batch": { "rate_limits": limits } },
        "bindings": [{ "plan": "epd", "profile": sides, "admission": "batch" }]
    });
    serde_json::from_value(written).expect("a well-formed document")
}

#[test]
fn an_encode_requests_frame_is_charged_and_refused_at_its_controller() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for (name, role) in [
        ("e0", Role::Encode),
        ("p0", Role::Prefill),
        ("d0", Role::Decode),
    ] {
        member_of(&store, &objects, ENCODED, name, role, PUSHING);
    }
    let limits = json!([{ "by": "admission", "tokens_per_minute": 10, "mode": "enforce" }]);
    let applied = store.apply(served_spec(&encoding(1, &limits)));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let decided = |n: u8, size: u32| {
        let frame = sized(frame_of(ENCODED, n, 1, WireModes::NONE, None), size, 0);
        encode::served_encode(&store, &objects, frame, GATEWAY, now)
    };
    let (first, placed) = decided(1, 6);
    assert_eq!(pairs_of(&first).len(), 1, "{first:?}");
    assert_eq!(encode::encoders_of(placed.as_ref()).len(), 1);
    let (second, placed) = decided(2, 6);
    let hint = limited(&second).expect("the second frame is over the budget");
    assert!((1..=60).contains(&hint), "{hint} seconds");
    assert!(
        encode::encoders_of(placed.as_ref()).is_empty(),
        "a refused frame places no item"
    );
    assert_eq!(limited(&decided(3, 11).0), Some(0), "no retry helps");
    let page = series_of(&store);
    let counts = ["passed", "refused"].map(|result| counted(&page, 0, result));
    assert_eq!(counts, [1, 2], "each frame is charged the size it states");
}

#[test]
fn a_named_tenants_own_amounts_judge_its_frames_at_the_controller() {
    use crate::{document::TenantSpec, engine::view::fingerprint};

    let limits = json!([{
        "requests_per_minute": 2,
        "tokens_per_minute": 1000,
        "mode": "enforce",
        "tenants": {
            "team-a": { "requests_per_minute": 5, "tokens_per_minute": 2100 }
        }
    }]);
    let mut document = limiting(false, 1, 1.0, &limits);
    document
        .tenants
        .insert("team-a".to_owned(), TenantSpec::default());
    let store = store_serving(&document);
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    let now = Instant::now();
    let decided = |id: u8, tenant: proto::identity::Form, size: u32| {
        let mut frame = sized(frame_for(MODEL, id, u64::from(id)), size, 0);
        let facts = frame.facts.as_mut().expect("the frame has facts");
        facts.tenant = Some(proto::Identity { form: Some(tenant) });
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        let _unfiled = take_unfiled();
        decision
    };
    let plain = |name: &str| proto::identity::Form::Plain(name.to_owned());
    let hashed = |name: &str| proto::identity::Form::Hash(fingerprint(name.as_bytes()));

    let over_plain = decided(1, plain("team-b"), 1001);
    assert_eq!(limited(&over_plain), Some(0));
    assert_eq!(lacking(&over_plain), Some(LimitAmount::Tokens));

    for id in 2..=4 {
        assert!(decided(id, plain("team-a"), 400).pick().is_some());
    }
    for id in 5..=6 {
        assert!(decided(id, hashed("team-a"), 400).pick().is_some());
    }
    let sixth = decided(7, hashed("team-a"), 100);
    assert_eq!(lacking(&sixth), Some(LimitAmount::Requests));
    let hint = limited(&sixth).expect("team-a spent its own five requests");
    assert!((8..=12).contains(&hint), "{hint} seconds");

    for id in 8..=9 {
        assert!(decided(id, plain("team-b"), 400).pick().is_some());
    }
    let third = decided(10, plain("team-b"), 100);
    assert_eq!(lacking(&third), Some(LimitAmount::Requests));
    let hint = limited(&third).expect("team-b spent the limit's two requests");
    assert!((25..=30).contains(&hint), "{hint} seconds");
}

#[test]
fn an_enforced_tenant_limit_refuses_no_tenant_frames_past_its_default_fallback_budget() {
    use crate::document::TenantSpec;

    let limits = json!([{
        "requests_per_minute": 2,
        "tokens_per_minute": 100,
        "mode": "enforce",
        "tenants": {
            "team-a": { "requests_per_minute": 5, "tokens_per_minute": 500 }
        }
    }]);
    let mut document = limiting(false, 1, 1.0, &limits);
    document
        .tenants
        .insert("team-a".to_owned(), TenantSpec::default());
    let store = store_serving(&document);
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    let now = Instant::now();
    let decided = |id: u8, size: u32| {
        let frame = sized(frame_for(MODEL, id, u64::from(id)), size, 0);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        let _unfiled = take_unfiled();
        decision
    };
    assert!(decided(1, 60).pick().is_some());
    let over_tokens = decided(2, 60);
    assert_eq!(lacking(&over_tokens), Some(LimitAmount::Tokens));
    assert!(limited(&over_tokens).is_some_and(|hint| (10..=12).contains(&hint)));
    assert!(decided(3, 40).pick().is_some());
    let over_reqs = decided(4, 0);
    assert_eq!(lacking(&over_reqs), Some(LimitAmount::Requests));
    assert!(limited(&over_reqs).is_some_and(|hint| (25..=30).contains(&hint)));
    let page = series_of(&store);
    assert_eq!(counted(&page, 0, "no-tenant"), 2);
    assert_eq!(counted(&page, 0, "refused"), 2);
    assert_eq!(counted(&page, 0, "passed"), 0);
}
