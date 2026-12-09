//! The cases of an admission's limits under a served controller. A frame
//! is charged at the ask its controller decides, once, in each limit of
//! its binding's admission, by the size the frame states of its request's
//! body. A limit in `enforce` refuses a frame over its budget: a single
//! request's, a pair's and an encode request's. The controller builds each
//! budget with the rate limit's whole amount, and its catalog takes rate limits
//! beside a load limit under either mode. A frame that names its worker is
//! charged the same on each road its number takes.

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
        Controller,
    },
};

mod trued;

/// The document of generation `generation` whose first binding names the
/// admission `batch`, written as `admission`: a single request's document
/// that decides by turns, or the pair plan's by seeded draws.
fn admitting(pair: bool, generation: u64, admission: &Value) -> PolicySpec {
    let (profiles, bindings) = if pair {
        (
            json!({
                "prefills": { "filter": ["healthy"], "pick": "random" },
                "decodes": { "filter": ["healthy"], "pick": "random" }
            }),
            json!([
                { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair",
                  "profiles": { "prefill": "prefills", "decode": "decodes" },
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
        "view": { "max_report_age_ms": 15000 },
        "profiles": profiles,
        "admissions": { "batch": admission },
        "bindings": bindings
    });
    serde_json::from_value(written).expect("a well-formed document")
}

/// [`admitting`] under an admission that is on with no load limit: `limits`, at
/// `share`.
fn limiting(pair: bool, generation: u64, share: f64, limits: &Value) -> PolicySpec {
    let admission = json!({ "share": share, "rate_limits": limits });
    admitting(pair, generation, &admission)
}

/// `document` as a controller's store applies it: validated over the
/// catalog a controller serves.
fn served_spec(document: &PolicySpec) -> AppliedSpec {
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    staged(document, &catalog)
}

/// `document` as the catalog a controller serves judges it.
fn judged(document: &PolicySpec) -> Result<AppliedSpec, SpecError> {
    let digest = document.digest().expect("the document digests");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    AppliedSpec::validate_digested(document, digest, &catalog, &[])
}

/// What the catalog a controller serves refuses `document` for.
fn refused(document: &PolicySpec) -> SpecError {
    judged(document).expect_err("a refused document")
}

/// What the store's engine writes of its admissions on the controller's
/// metrics page.
fn series_of(store: &MemoryStore) -> String {
    let mut page = String::new();
    store.deciding(|world| world.applied().render_series(&mut page));
    page
}

/// The count `page` states under `result` for the limit at `place` of the
/// admission `batch`: its one row, or the sum of its rows by amount, which
/// a refusal's two results are told by.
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

/// `frame` with `size` for its body's tokens, at the decision `attempt` of
/// its request.
fn sized(mut frame: proto::DecideRequest, size: u32, attempt: u32) -> proto::DecideRequest {
    frame.body_tokens = size;
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.attempt = attempt;
    frame
}

/// The hint of a shed under the limits' name; `None` for any other answer.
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

/// The amount that a shed under the limits' name says had no room, as the
/// controller's engine decides it; `None` for any other answer.
fn lacking(decision: &Decision) -> Option<LimitAmount> {
    match decision {
        Decision::Shed(shed) if shed.emptied_by == "admission-limit" => shed.amount,
        Decision::Shed(_) | Decision::Pick(_) | Decision::Queue(_) => None,
    }
}

/// A single request's frame is charged where its controller decides it,
/// once, in each limit of its binding's admission: one request, and the
/// size the frame states of its body. A frame that states no size is
/// charged no token, and a retry nothing. A frame that states no tenant
/// passes a limit by tenant uncounted, and one that states its tenant is
/// charged in that tenant's budget. The store's engine writes both
/// families on the controller's page.
#[test]
fn a_frame_is_charged_at_its_controller_by_the_size_it_states() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    // A hundred tokens a minute for the admission, and fifty a tenant.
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
        // The case files no lease and stands in no decider's answer. It
        // takes what a charged frame's decision left with this thread: the
        // word of its charge, as a filing does, and the amount that a
        // counted limit lacked, as a decider does behind each decision.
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

    // Thirty tokens twice leave forty of the hundred.
    assert!(decided(1, 30, 0).pick().is_some());
    assert!(decided(2, 30, 0).pick().is_some());
    // Sixty have no room: the limit is only counted, so the frame is
    // decided all the same, and charged nothing there.
    assert!(decided(3, 60, 0).pick().is_some());
    let page = series_of(&store);
    let counts = |page: &str| ["passed", "would-refuse"].map(|result| counted(page, 0, result));
    assert_eq!(
        counts(&page),
        [2, 1],
        "the size the frame states is charged"
    );
    // A frame that states no size is charged one request and no token.
    assert!(decided(4, 0, 0).pick().is_some());
    assert_eq!(counts(&series_of(&store)), [3, 1]);
    // A retry is charged nothing: its first attempt was.
    assert!(decided(5, 60, 1).pick().is_some());
    let page = series_of(&store);
    assert_eq!(counts(&page), [3, 1], "a retry is not judged");
    // No frame stated a tenant: each passed the limit by tenant uncounted.
    assert_eq!(counted(&page, 1, "no-tenant"), 4);
    assert_eq!(counted(&page, 1, "passed"), 0);
    // A frame that states its tenant is charged in that tenant's budget.
    let mut named = sized(frame_for(MODEL, 6, 6), 20, 0);
    let facts = named.facts.as_mut().expect("the case's frame has facts");
    let acme = proto::identity::Form::Plain("acme".to_owned());
    facts.tenant = Some(proto::Identity { form: Some(acme) });
    let decision = served(&store, &objects, named, GATEWAY, (now, now), None);
    assert!(decision.pick().is_some());
    let page = series_of(&store);
    let by_tenant = ["passed", "no-tenant"].map(|result| counted(&page, 1, result));
    assert_eq!(by_tenant, [1, 4]);
}

/// A limit in `enforce` refuses a single request's frame over its budget
/// where its controller decides it: the frame is answered a shed with the
/// reason of a flow limit, under the limits' name, with the seconds until
/// the budget has room. The budget is the limit's whole amount, whatever
/// `share` the admission states: a controller counts for every gateway. A
/// frame that asks more tokens than a whole budget is told that no retry
/// helps, by a hint of zero. The engine's shed names the amount that had
/// no room.
#[test]
fn a_frame_over_a_limit_in_enforce_is_refused_at_its_controller() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for name in ["w0", "w1"] {
        ready(&store, &objects, name, MODEL, Role::Single, WireModes::HTTP);
    }
    // Two requests and ten tokens a minute at a share of a half: one
    // request and five tokens for a gateway that decides alone, and the
    // whole of each for the controller.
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
        // The case files no lease. It takes the word that a charged
        // frame's decision left with this thread, as a filing does.
        let _unfiled = take_unfiled();
        decision
    };
    // Eleven tokens never fit the ten: no retry helps.
    let over = decided(1, 11);
    assert_eq!(limited(&over), Some(0), "no retry helps");
    assert_eq!(lacking(&over), Some(LimitAmount::Tokens));
    // Six tokens are over a gateway's five, and within the controller's ten.
    assert!(decided(2, 6).pick().is_some());
    assert!(decided(3, 4).pick().is_some());
    // The next frame is over the two requests a minute.
    let fourth = decided(4, 0);
    assert_eq!(lacking(&fourth), Some(LimitAmount::Requests));
    let hint = limited(&fourth).expect("the frame is over the whole budget");
    assert!((1..=30).contains(&hint), "{hint} seconds");
    // A refused frame charges no limit, and a limit with room counts
    // nothing for a frame that the other refused.
    let page = series_of(&store);
    let counts = |place: usize| ["passed", "refused"].map(|result| counted(&page, place, result));
    assert_eq!([counts(0), counts(1)], [[2, 1], [2, 1]]);
}

/// A limit's seconds of burst hold where a controller decides the frame:
/// each bucket is that part of the limit's whole amount, whatever `share`
/// the admission states. A wave of frames passes what the bucket holds,
/// and the next is told the seconds until the bucket has room. A frame
/// larger than the bucket passes a full bucket, and the one behind it
/// waits its debt out. One over a minute's amount is told that no retry
/// helps, whatever the bucket holds.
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
            // The case files no lease, as the case above.
            let _unfiled = take_unfiled();
            (limited(&decision), lacking(&decision))
        }
    };
    // Sixty requests a minute under two seconds of burst: a bucket of two,
    // which fills one a second.
    let decided = deciding("requests_per_minute", 60);
    assert_eq!(decided(1, 0), (None, None));
    assert_eq!(decided(2, 0), (None, None));
    assert_eq!(decided(3, 0), (Some(1), Some(LimitAmount::Requests)));
    // Sixty tokens a minute under two seconds of burst: a bucket of two.
    // Sixty-one are over a minute's amount. Four pass the full bucket, and
    // the next frame waits until they are paid and it has room.
    let decided = deciding("tokens_per_minute", 60);
    assert_eq!(decided(1, 61), (Some(0), Some(LimitAmount::Tokens)));
    assert_eq!(decided(2, 4), (None, None));
    assert_eq!(decided(3, 1), (Some(3), Some(LimitAmount::Tokens)));
}

/// A pair's frame is charged and refused where its controller decides it,
/// as a single request's is: once, by the size the frame states, ahead of
/// its two sides. A pair over a limit in `enforce` is answered the limits'
/// shed, and names no side.
#[test]
fn a_pairs_frame_is_charged_and_refused_at_its_controller() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    for (name, role) in [("p0", Role::Prefill), ("d0", Role::Decode)] {
        side_member(&store, &objects, name, role, None);
    }
    // Twenty tokens a minute are counted, and two requests are enforced.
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
        // The case stands in no decider's answer: it takes the amount that
        // a counted limit lacked, as a decider does behind each decision.
        let _lacked = take_would_refuse();
        decision
    };
    assert_eq!(pairs_of(&decided(1, 15)).len(), 1);
    // The second pair's fifteen tokens have no room of the five left: the
    // counted limit says so, and the pair is decided all the same.
    assert_eq!(pairs_of(&decided(2, 15)).len(), 1);
    let page = series_of(&store);
    let tokens = ["passed", "would-refuse"].map(|result| counted(&page, 0, result));
    assert_eq!(
        tokens,
        [1, 1],
        "a pair is charged the size its frame states"
    );
    // The third pair is over the two requests that are enforced.
    let hint = limited(&decided(3, 1)).expect("the third pair is refused");
    assert!((1..=30).contains(&hint), "{hint} seconds");
    let page = series_of(&store);
    let requests = ["passed", "refused"].map(|result| counted(&page, 1, result));
    assert_eq!(requests, [2, 1]);
}

/// The catalog a controller serves takes an admission's rate limits, alone and
/// beside a load limit under either mode. It takes the admission's `enforce`,
/// limits and all: a controller holds requests, for the gateways that say
/// they do. It refuses a limit in `enforce` whose amount times a `share`
/// written as a number is under 1 as a gateway's does, by the limit's
/// path: the document is one
/// for the fleet, and each gateway would refuse it.
#[test]
fn a_controllers_catalog_takes_limits_and_keeps_one_refusal() {
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    let limits = json!([{ "by": "admission", "requests_per_minute": 5 }]);
    let alone = judged(&limiting(false, 1, 0.25, &limits));
    assert!(alone.is_ok(), "limits alone are taken");
    // The same rate limits beside a load limit: under `count-only` both
    // halves run.
    let lined = |mode: &str| {
        json!({
            "load_limits": [{ "used": { "sent.requests": 1.0 }, "capacity_per_worker": 4.0 }],
            "scheduler": {
                "mode": mode,
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }],
            },
            "rate_limits": limits
        })
    };
    let counted = judged(&admitting(false, 1, &lined("count-only")));
    assert!(
        counted.is_ok(),
        "rate limits beside a load limit under count-only"
    );
    // A controller holds requests: the hold's `enforce` is taken too.
    let held = judged(&admitting(false, 1, &lined("enforce")));
    assert!(
        held.is_ok(),
        "rate limits beside a load limit under enforce"
    );
    // Nine tokens at a share of a tenth are under one token at a gateway.
    let starved = json!([{ "by": "admission", "tokens_per_minute": 9, "mode": "enforce" }]);
    let told = lacks(
        "admissions.batch.rate_limits[0].mode",
        "a rate limit in `enforce` whose amount times `share` is under 1",
    );
    assert_eq!(refused(&limiting(false, 1, 0.1, &starved)), told);
    // Only counted, the same amount is taken.
    let counted = json!([{ "by": "admission", "tokens_per_minute": 9 }]);
    assert!(judged(&limiting(false, 1, 0.1, &counted)).is_ok());
}

/// `frame` with its request's worker named by `number`.
fn naming(mut frame: proto::DecideRequest, number: u32) -> proto::DecideRequest {
    frame.named_worker = Some(number);
    frame
}

/// The stock document `stock` as generation 1, with its first binding
/// under the admission `batch`: on, with no load limit, and one rate limit that
/// counts ten tokens a minute for the admission.
fn counting(stock: &PolicySpec) -> PolicySpec {
    let mut written = serde_json::to_value(stock).expect("the document serializes");
    written["generation"] = json!(1);
    let limit = json!({ "by": "admission", "tokens_per_minute": 10 });
    written["admissions"] = json!({ "batch": { "rate_limits": [limit] } });
    written["bindings"][0]["admission"] = json!("batch");
    serde_json::from_value(written).expect("a well-formed document")
}

/// A store under `document` as a controller's store applies it, which
/// mints leases under term 1 and holds no member yet.
fn store_serving(document: &PolicySpec) -> Arc<MemoryStore> {
    let store = Arc::new(MemoryStore::new());
    let applied = store.apply(served_spec(document));
    applied.expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    store
}

/// What the first limit of `store`'s admission counted: the frames it
/// passed, and the frames it had no room for.
fn charged(store: &MemoryStore) -> [u64; 2] {
    let page = series_of(store);
    ["passed", "would-refuse"].map(|result| counted(&page, 0, result))
}

/// A single request's frame that names its worker is charged by the size
/// it states on each road its number takes: under a binding that names no
/// target source, at the place the number reaches, and where no worker can
/// be counted. The limit counts ten tokens a minute: a frame of eleven is
/// counted over, and one charged no size would pass. On each road the
/// frame's decision leaves the amount that the limit lacked with its
/// thread: the case takes it, as a decider does behind each decision.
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

    // The stock hash ring document's binding names a target source.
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
    // Every worker over its thresholds leaves none to count: the frame is
    // decided as one that names no worker.
    for name in names {
        let object = objects
            .registry()
            .get_by_url(&format!("http://{name}:8000"));
        object.expect("its object").set_overloaded(true);
    }
    assert!(asked(2).pick().is_some());
    assert_eq!(charged(&store), [0, 2], "where no worker can be counted");
}

/// A pair's frame that names its worker is charged by the size it states
/// on each road its number takes: under a binding that names no target
/// source, where both sides read the number, and where the decode's side
/// alone reads it. On each road the pair's decision leaves the amount
/// that the limit lacked with its thread.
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

/// The encode plan's document of generation `generation` whose binding
/// names the admission `batch`: on, with no load limit, `limits` at a whole
/// share.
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
        "bindings": [{ "plan": "epd", "profiles": sides, "admission": "batch" }]
    });
    serde_json::from_value(written).expect("a well-formed document")
}

/// An encode request's frame is charged where its controller decides it,
/// by the size the frame states of its request's body, as a single
/// request's and a pair's are, and as a gateway that decides alone charges
/// it. A limit of tokens in `enforce` refuses a frame over its budget: the
/// answer is the limits' shed, and it places no item. A frame that asks
/// more tokens than a whole budget is told that no retry helps.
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
    // Ten tokens a minute for the admission, enforced.
    let limits = json!([{ "by": "admission", "tokens_per_minute": 10, "mode": "enforce" }]);
    let applied = store.apply(served_spec(&encoding(1, &limits)));
    applied.expect("above the unbound start");
    let now = Instant::now();
    let decided = |n: u8, size: u32| {
        let frame = sized(frame_of(ENCODED, n, 1, WireModes::NONE, None), size, 0);
        encode::served_encode(&store, &objects, frame, GATEWAY, now)
    };
    // Six tokens fit the ten: the frame is decided, and its item placed.
    let (first, placed) = decided(1, 6);
    assert_eq!(pairs_of(&first).len(), 1, "{first:?}");
    assert_eq!(encode::encoders_of(placed.as_ref()).len(), 1);
    // The next six have no room of the four left.
    let (second, placed) = decided(2, 6);
    let hint = limited(&second).expect("the second frame is over the budget");
    assert!((1..=60).contains(&hint), "{hint} seconds");
    assert!(
        encode::encoders_of(placed.as_ref()).is_empty(),
        "a refused frame places no item"
    );
    // Eleven tokens never fit the ten: no retry helps.
    assert_eq!(limited(&decided(3, 11).0), Some(0), "no retry helps");
    let page = series_of(&store);
    let counts = ["passed", "refused"].map(|result| counted(&page, 0, result));
    assert_eq!(counts, [1, 2], "each frame is charged the size it states");
}
