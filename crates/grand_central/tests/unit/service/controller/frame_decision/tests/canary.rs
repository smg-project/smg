use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::*;
use crate::{
    document::spec::{ShadowSpec, SpecError},
    engine::{
        decision::PROFILE_OVERRIDE,
        decision_engine::Decided,
        fingerprint,
        in_process::{lists::PublishedList, InProcess},
    },
    service::{
        controller::{
            decision_slots::tests::encode::{frame_of, member_of, ENCODED, PUSHING},
            frame_decision::decide_encode,
            Controller,
        },
        proto::identity::Form,
    },
    Draw,
};

const LIVE: u16 = 0;
const NEXT: u16 = 1;

fn document(own: &str, second: &str, by: &str) -> PolicySpec {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "view": {{ "headers": ["x-session-id", "x-canary"] }},
          "tenants": {{ "acme": {{}} }},
          "profiles": {{
            "live": {{ "pick": "{own}" }},
            "next": {{ "pick": "{second}" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "*" }}, "profile": "live",
               "canary": {{ "profile": "next", {by} }} }}
          ]
        }}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    document.generation = 1;
    document
}

fn drawn(opened: u64, percent: u8) -> bool {
    Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(percent)
}

#[test]
fn a_canary_takes_one_side_of_a_seed_and_of_a_key_at_a_controller_as_in_a_hosts_own_engine() {
    let document = document("random", "random", r#""percent": 50"#);
    let applied = || AppliedSpec::validate(&document).expect("the document validates");
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store.apply(applied()).expect("above the unbound start");
    let engine = InProcess::new(applied());
    let pool: Arc<[Arc<dyn Worker>]> = (0..3)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect();
    let members = PublishedList::new(pool);
    let now = Instant::now();
    let sides = |frame: proto::DecideRequest| {
        let served = served(&store, &objects, frame.clone(), GATEWAY, (now, now), None);
        let checked = Checked::new(frame).expect("a frame the record holds");
        let mut lists = Lists::default();
        let read = lists.of(&checked);
        let list = WorkerLists::Single(members.lent());
        let maker = FrameRequest::new(&checked, &read, BUDGET, list);
        let Decided::Whole(whole, _) = engine.decide_at(&maker, || now).expect("an answer") else {
            panic!("a binding that names a canary takes the whole decision");
        };
        (
            served.trace().made_under(),
            whole.decision.trace().made_under(),
        )
    };
    let mut taken = [0_u32; 2];
    for seed in 0..400 {
        let under = if drawn(seed, 50) { NEXT } else { LIVE };
        let frame = frame_for(MODEL, 1, seed);
        assert_eq!(sides(frame), (Some(under), Some(under)), "seed {seed}");
        taken[0] += u32::from(under == NEXT);
    }
    for key in 1..=400 {
        let first = sides(keyed(frame_for(MODEL, 1, 1), key));
        assert_eq!(first.0, first.1, "key {key}");
        for seed in [2, 3] {
            let frame = keyed(frame_for(MODEL, 1, seed), key);
            assert_eq!(sides(frame), first, "key {key} at seed {seed}");
        }
        taken[1] += u32::from(first.0 == Some(NEXT));
    }
    assert!(
        taken.iter().all(|taken| (150..=250).contains(taken)),
        "{taken:?} of 400 seeds and of 400 keys at a share of 50"
    );
}

#[test]
fn a_canary_by_a_header_reads_a_frames_header_at_the_views_place() {
    let by = r#""header": { "name": "x-canary", "values": ["on"] }"#;
    let document = document("random", "random", by);
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    let now = Instant::now();
    let carrying = |seed: u64, headers: &[(u32, &str)]| {
        let mut frame = frame_for(MODEL, 1, seed);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.headers = headers
            .iter()
            .map(|&(name, value)| proto::Header {
                name,
                value: value.to_owned(),
            })
            .collect();
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        decision.trace().made_under()
    };
    for seed in 0..32 {
        assert_eq!(carrying(seed, &[(1, "on")]), Some(NEXT), "seed {seed}");
        assert_eq!(carrying(seed, &[]), Some(LIVE), "seed {seed}");
        assert_eq!(carrying(seed, &[(1, "off")]), Some(LIVE), "seed {seed}");
        assert_eq!(carrying(seed, &[(0, "on")]), Some(LIVE), "seed {seed}");
        let twice = [(1, "on"), (1, "off")];
        assert_eq!(carrying(seed, &twice), Some(NEXT), "seed {seed}");
        let twice = [(1, "off"), (1, "on")];
        assert_eq!(carrying(seed, &twice), Some(LIVE), "seed {seed}");
    }
}

#[test]
fn a_canary_by_tenants_reads_the_tenant_a_frame_states() {
    let document = document("random", "random", r#""tenants": ["acme"]"#);
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    let now = Instant::now();
    let stating = |seed: u64, form: Option<Form>| {
        let mut frame = frame_for(MODEL, 1, seed);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.tenant = form.map(|form| proto::Identity { form: Some(form) });
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        decision.trace().made_under()
    };
    let plain = |name: &str| Some(Form::Plain(name.to_owned()));
    let acme = Some(Form::Hash(fingerprint(b"acme")));
    for seed in 0..32 {
        assert_eq!(stating(seed, plain("acme")), Some(NEXT), "seed {seed}");
        assert_eq!(stating(seed, acme.clone()), Some(NEXT), "seed {seed}");
        assert_eq!(stating(seed, plain("other")), Some(LIVE), "seed {seed}");
        assert_eq!(stating(seed, None), Some(LIVE), "seed {seed}");
        assert_eq!(stating(seed, plain("")), Some(LIVE), "seed {seed}");
        let zero = Some(Form::Hash(0));
        assert_eq!(stating(seed, zero), Some(LIVE), "seed {seed}");
    }
}

#[test]
fn a_controllers_catalog_says_no_word_of_a_caller_or_of_a_lone_requests_phase() {
    let served = Controller::served_catalog(StageRegistry::builtin());
    let print = format!("{served:?}");
    assert!(print.contains("resolves_callers: false"), "{print}");
    let answered = |bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","tenants":{{"acme":{{}}}},
                "profiles":{{"live":{{"pick":"random"}},"next":{{"pick":"random"}}}},
                "bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
        document.validate_in(&served, &[]).err()
    };
    for bindings in [
        r#"{"match":{"model":"*","tenant":"acme"},"profile":"live"}"#,
        r#"{"match":{"model":"*","priority":{"min":1,"max":99}},"profile":"live"}"#,
        r#"{"match":{"model":"*"},"profile":"live","canary":{"profile":"next","tenants":["acme"]}}"#,
    ] {
        assert_eq!(answered(bindings), None, "{bindings}");
    }
}

#[test]
fn a_canary_with_a_ring_of_its_own_is_accepted_at_a_controller() {
    let preset = |name: &str| PolicySpec::preset(name).expect("a preset of this build");
    let mut document = preset("consistent_hashing");
    document.generation = 1;
    let ring = document.profiles.clone().into_values().next();
    let own = preset("random").profiles.into_values().next();
    document.profiles.clear();
    document
        .profiles
        .insert("live".into(), own.expect("the preset's profile"));
    document
        .profiles
        .insert("next".into(), ring.expect("the ring preset's profile"));
    document.view.headers.push("x-canary".to_owned());
    let by = serde_json::json!({
        "profile": "next",
        "header": { "name": "x-canary", "values": ["on"] }
    });
    let binding = &mut document.bindings[0];
    binding.profile = Some("live".into());
    binding.canary = serde_json::from_value(by).ok();
    assert!(binding.canary.is_some(), "a canary of this build");
    let stock = StageRegistry::builtin();
    assert_eq!(document.validate_in(&stock, &[]).err(), None);
    let catalog = Controller::served_catalog(stock);
    assert_eq!(document.validate_in(&catalog, &[]).err(), None);
}

#[test]
fn a_canarys_pick_is_leased_and_its_stage_hears_the_issue() {
    let kept = Arc::new(Mutex::new(Vec::new()));
    let told = Arc::clone(&kept);
    let mut catalog = StageRegistry::builtin();
    let stage = move || -> Box<dyn Picker> { Box::new(Told(Arc::clone(&told))) };
    catalog.picker("told", stage).expect("a free name");
    let document = document("random", "told", r#""percent": 100"#);
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let request = Checked::new(frame_for(MODEL, 1, 1)).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (decision, lease) = store.deciding(|world| {
        let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue(&store, world, &objects, &taken, 1, &decision, booked);
        let lease = filed.expect("the store files it");
        (decision, lease.expect("a pick's lease"))
    });
    assert_eq!(decision.trace().made_under(), Some(NEXT));
    assert_eq!(Some(lease.booked), first(&decision), "on the canary's pick");
    let heard = kept.lock();
    assert_eq!(heard.len(), 1, "the canary's stage heard one issue");
    assert_eq!(heard[0].id, lease.id, "of the lease on file");
}

#[test]
fn a_binding_whose_canary_may_refuse_by_reports_applies_what_waits_at_the_other_files() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("by-reports", || Box::new(ByReports))
        .expect("a free name");
    let cases = [
        (["random", "by-reports"], LookOutcome::Quiet),
        (["by-reports", "random"], LookOutcome::Quiet),
        (["random", "random"], LookOutcome::Fed),
    ];
    let left = (0..).find(|&seed| !drawn(seed, 50));
    let left = left.expect("a seed a share of fifty leaves");
    for (picks, waited) in cases {
        let document = document(picks[0], picks[1], r#""percent": 50"#);
        let store = Arc::new(MemoryStore::new().with_decision_slots(2));
        let objects = holder(&store);
        store
            .apply(staged(&document, &catalog))
            .expect("above the unbound start");
        let member = member(&store, &objects, 0);
        MemoryStore::set_term(&store, 1);
        let mut watch = a_frame_under_the_second_files_watch(&store, member);
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let now = Instant::now();
        let frame = frame_for(BOOKED, 1, left);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), Some(&place));
        assert_eq!(decision.trace().made_under(), Some(LIVE), "{picks:?}");
        assert_eq!(watch.look(), waited, "{picks:?}");
    }
}

fn matched(second: &str) -> PolicySpec {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "profiles": {{
            "live": {{ "pick": "random" }},
            "next": {{ "pick": "{second}" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "*", "prompt_tokens": {{ "min": 100 }} }}, "profile": "live",
               "canary": {{ "profile": "next", "percent": 100 }} }},
            {{ "match": {{ "model": "*" }}, "profile": "live" }}
          ]
        }}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    document.generation = 1;
    document
}

fn sized(mut frame: proto::DecideRequest, tokens: u32) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.prompt_tokens = tokens;
    frame
}

#[test]
fn a_canary_beside_a_request_match_decides_the_frames_of_its_own_binding() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    let spec = AppliedSpec::validate(&matched("random")).expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    let now = Instant::now();
    let under = |seed: u64, tokens: u32| {
        let frame = sized(frame_for(MODEL, 1, seed), tokens);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
        decision.trace().made_under()
    };
    for seed in 0..32 {
        assert_eq!(under(seed, 100), Some(NEXT), "seed {seed}");
        assert_eq!(under(seed, 99), Some(LIVE), "seed {seed}");
    }
}

#[test]
fn a_matched_models_canary_that_may_refuse_by_reports_gives_the_model_its_word() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("by-reports", || Box::new(ByReports))
        .expect("a free name");
    let cases = [
        ("by-reports", LookOutcome::Quiet),
        ("random", LookOutcome::Fed),
    ];
    for (second, waited) in cases {
        let store = Arc::new(MemoryStore::new().with_decision_slots(2));
        let objects = holder(&store);
        store
            .apply(staged(&matched(second), &catalog))
            .expect("above the unbound start");
        let member = member(&store, &objects, 0);
        MemoryStore::set_term(&store, 1);
        let mut watch = a_frame_under_the_second_files_watch(&store, member);
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let now = Instant::now();
        let frame = sized(frame_for(BOOKED, 1, 1), 10);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), Some(&place));
        assert_eq!(decision.trace().made_under(), Some(LIVE), "{second}");
        assert_eq!(watch.look(), waited, "{second}");
    }
}

type Seen = Arc<Mutex<Vec<Vec<WorkerId>>>>;

#[derive(Debug)]
struct Shown(Seen);

impl Lifecycle for Shown {}

impl DecisionScope for Shown {
    fn open(&self, _: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        let stalled = rows.iter().filter(|row| row.health.stalled);
        self.0.lock().push(stalled.map(|row| row.id).collect());
    }

    fn close(&self) {}
}

impl Filter for Shown {
    fn name(&self) -> &'static str {
        "shown"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

#[test]
fn a_canary_that_shows_its_rows_decides_a_vetoed_frame_at_a_controller() {
    let seen = Seen::default();
    let shown = Arc::clone(&seen);
    let mut catalog = StageRegistry::builtin();
    let stage = move || -> Box<dyn Filter> { Box::new(Shown(Arc::clone(&shown))) };
    catalog.filter("shown", stage).expect("a free name");
    catalog
        .picker("by-reports", || Box::new(ByReports))
        .expect("a free name");
    let both = |mut document: PolicySpec| {
        for profile in document.profiles.values_mut() {
            profile.filter.push("healthy".into());
        }
        let next = document.profiles.get_mut("next");
        let next = next.expect("the canary's profile");
        next.filter.push("shown".into());
        document
    };
    let shared = document("random", "by-reports", r#""percent": 50"#);
    let documents = [(both(shared), false), (both(matched("by-reports")), true)];
    for (document, by_size) in documents {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let (singles, _) = fleet(&store, &objects);
        let spec = staged(&document, &catalog);
        let (_, written, by_reports) = spec.engine().reads_for(MODEL, Phase::Single);
        assert!(written && by_reports, "by size {by_size}: both words");
        store.apply(spec).expect("above the unbound start");
        let now = Instant::now();
        let vetoed = singles[0];
        store.gateway_veto(GATEWAY, vetoed, Some(now + Duration::from_secs(60)));
        let mut taken = 0;
        for seed in 0..64 {
            let long = seed % 2 == 0;
            let (frame, canary) = match (frame_for(MODEL, 1, seed), by_size) {
                (frame, true) => (sized(frame, if long { 100 } else { 99 }), long),
                (frame, false) => (frame, drawn(seed, 50)),
            };
            let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
            let under = if canary { NEXT } else { LIVE };
            assert_eq!(decision.trace().made_under(), Some(under), "seed {seed}");
            let pick = decision.pick().expect("a pick, not a decline");
            let free = pick.targets.iter().all(|target| target.id != vetoed);
            assert!(free, "seed {seed}: {decision:?}");
            taken += usize::from(canary);
            assert_eq!(seen.lock().len(), taken, "seed {seed}: the canary's alone");
        }
        assert!((1..64).contains(&taken), "{taken} of 64, by size {by_size}");
        let seen = mem::take(&mut *seen.lock());
        assert_eq!(seen, vec![vec![vetoed]; taken], "by size {by_size}");
    }
}

#[test]
fn a_controller_takes_a_canary_under_a_pairs_plan_over_whatever_catalog_it_is_handed() {
    let served = Controller::served_catalog(StageRegistry::builtin());
    let stock = StageRegistry::builtin();
    let refused = |spec: &PolicySpec, over: &StageRegistry| match spec.validate_in(over, &[]) {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("not refused as lacking: {:?}", other.err()),
    };
    let tenants = document("random", "random", r#""tenants": ["acme"]"#);
    assert!(tenants.validate_in(&served, &[]).is_ok());
    let at = "bindings[0].canary.tenants".to_owned();
    assert_eq!(refused(&tenants, &stock), (at, "a canary by tenants"));
    let pair: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": { "live": { "pick": "random" }, "next": { "pick": "random" } },
          "bindings": [
            { "match": { "model": "*" }, "plan": "pd-pair",
              "profile": { "prefill": "live", "decode": "live" },
              "canary": { "profile": { "decode": "next" }, "percent": 5 } }
          ]
        }"#,
    )
    .expect("a policy document");
    // A bare registry lacks first-decision following and rejects pair canaries.
    let at = "bindings[0].canary".to_owned();
    let lacks = "a canary under the pd-pair plan";
    assert_eq!(refused(&pair, &stock), (at, lacks));
    let says = StageRegistry::builtin().following_first_decisions();
    assert!(pair.validate_in(&says, &[]).is_ok());
    assert!(pair.validate_in(&served, &[]).is_ok());
    let served_over = Controller::served_catalog(says);
    assert!(pair.validate_in(&served_over, &[]).is_ok());
    let mut epd = serde_json::to_value(&pair).expect("the document serializes");
    epd["bindings"][0]["plan"] = "epd".into();
    epd["bindings"][0]["profile"]["encode"] = "live".into();
    let epd: PolicySpec = serde_json::from_value(epd).expect("a policy document");
    let at = "bindings[0].canary".to_owned();
    let lacks = "a canary under the epd plan";
    assert_eq!(refused(&epd, &stock), (at, lacks));
    assert!(epd.validate_in(&served, &[]).is_ok());
    assert!(epd.validate_in(&served_over, &[]).is_ok());
    let share = document("random", "random", r#""percent": 5"#);
    assert!(share.validate_in(&served, &[]).is_ok());
}

#[test]
fn a_pairs_canary_decides_both_calls_of_a_pair_at_a_controller() {
    const DECODES: u16 = 0;
    const NEXT_DECODES: u16 = 1;
    const NEXT_PREFILLS: u16 = 2;
    const PREFILLS: u16 = 3;
    let document: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "decodes": { "pick": "random" },
            "next-decodes": { "pick": "random" },
            "next-prefills": { "pick": "random" },
            "prefills": { "pick": "random" }
          },
          "bindings": [
            { "plan": "pd-pair",
              "profile": { "prefill": "prefills", "decode": "decodes" },
              "canary": { "percent": 50,
                "profile": { "prefill": "next-prefills", "decode": "next-decodes" } } },
            { "profile": "prefills" }
          ]
        }"#,
    )
    .expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &served))
        .expect("above the unbound start");
    side_member(&store, &objects, "p0", Role::Prefill, None);
    side_member(&store, &objects, "d0", Role::Decode, None);
    MemoryStore::set_term(&store, 1);
    let mut now = Instant::now();
    let mut taken = 0_u32;
    for n in 1..=200_u8 {
        let mut frame = at_prefill(n, WireModes::NONE, None);
        frame.decode_later = true;
        let (first, prefill, _) = leased_pair(&store, &objects, frame, now);
        let canary = drawn(u64::from(n), 50);
        let (prefills, decodes) = if canary {
            (NEXT_PREFILLS, NEXT_DECODES)
        } else {
            (PREFILLS, DECODES)
        };
        assert_eq!(first.trace().made_under(), Some(prefills), "pair {n}");
        if n % 4 == 0 {
            now += DISPATCH_TTL + Duration::from_secs(1);
            assert!(!store.expire(now).is_empty(), "pair {n} waited out");
            assert!(store.get(GATEWAY, prefill.id).is_none(), "pair {n}");
        }
        let sent = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            since_decision_micros: 0,
        };
        assert!(MemoryStore::dispatched(
            &store, GATEWAY, prefill.id, sent, now
        ));
        // Change the decode seed so a fresh draw would sometimes pick the wrong profile.
        let frame = at_call(n.wrapping_add(100), prefill.id, WireModes::NONE, None);
        let (again, issued) = leased_call(&store, &objects, frame, now);
        assert_eq!(again.trace().made_under(), Some(decodes), "pair {n}'s call");
        assert!(issued.is_some(), "pair {n}'s decode side is issued");
        taken += u32::from(canary);
    }
    assert!(
        (70..=130).contains(&taken),
        "{taken} of 200 pairs at a share of 50"
    );
}

#[test]
fn a_pairs_decode_call_runs_the_canary_decode_profile_of_the_binding_its_frame_finds() {
    const DECODES: u16 = 0;
    const LONG_DECODES: u16 = 1;
    const PREFILLS: u16 = 2;
    const SHORT_DECODES: u16 = 3;
    for both in [true, false] {
        let canary = r#", "canary": { "percent": 100, "profile": { "decode": "short-decodes" } }"#;
        let short = if both { canary } else { "" };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{
                "decodes": {{ "pick": "random" }},
                "long-decodes": {{ "pick": "random" }},
                "prefills": {{ "pick": "random" }},
                "short-decodes": {{ "pick": "random" }}
              }},
              "bindings": [
                {{ "match": {{ "prompt_tokens": {{ "min": 100 }} }},
                  "plan": "pd-pair",
                  "profile": {{ "prefill": "prefills", "decode": "decodes" }},
                  "canary": {{ "percent": 100, "profile": {{ "decode": "long-decodes" }} }} }},
                {{ "plan": "pd-pair",
                  "profile": {{ "prefill": "prefills", "decode": "decodes" }}{short} }},
                {{ "profile": "prefills" }}
              ]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
        let served = Controller::served_catalog(StageRegistry::builtin());
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(staged(&document, &served))
            .expect("above the unbound start");
        side_member(&store, &objects, "p0", Role::Prefill, None);
        side_member(&store, &objects, "d0", Role::Decode, None);
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let short_decodes = if both { SHORT_DECODES } else { DECODES };
        let canarys = |tokens: u32| {
            if tokens >= 100 {
                LONG_DECODES
            } else {
                short_decodes
            }
        };
        let sizes = [(100, 100), (100, 99), (99, 99), (99, 100)];
        for (n, (first, again)) in (1_u8..).zip(sizes) {
            let stated = (first, again, both);
            let mut frame = sized(at_prefill(n, WireModes::NONE, None), first);
            frame.decode_later = true;
            let (decided, prefill, _) = leased_pair(&store, &objects, frame, now);
            assert_eq!(decided.trace().made_under(), Some(PREFILLS), "{stated:?}");
            let sent = Dispatch {
                side: Side::Prefill,
                target_index: 0,
                since_decision_micros: 0,
            };
            assert!(MemoryStore::dispatched(
                &store, GATEWAY, prefill.id, sent, now
            ));
            let frame = sized(at_call(n, prefill.id, WireModes::NONE, None), again);
            let (called, issued) = leased_call(&store, &objects, frame, now);
            let under = first >= 100 || both;
            let decodes = if under { canarys(again) } else { DECODES };
            assert_eq!(called.trace().made_under(), Some(decodes), "{stated:?}");
            assert!(issued.is_some(), "{stated:?}: the decode side is issued");
        }
    }
}

#[test]
fn an_encode_requests_canary_decides_both_calls_of_its_pair_at_a_controller() {
    const DECODES: u16 = 0;
    const NEXT_DECODES: u16 = 2;
    const NEXT_PREFILLS: u16 = 3;
    const PREFILLS: u16 = 4;
    let document: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {
            "decodes": { "filter": ["healthy"], "pick": "random" },
            "encoders": { "filter": ["healthy"], "pick": "random" },
            "next-decodes": { "filter": ["healthy"], "pick": "random" },
            "next-prefills": { "filter": ["healthy"], "pick": "random" },
            "prefills": { "filter": ["healthy"], "pick": "random" }
          },
          "bindings": [
            { "plan": "epd",
              "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "percent": 50,
                "profile": { "prefill": "next-prefills", "decode": "next-decodes" } } }
          ]
        }"#,
    )
    .expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &served))
        .expect("above the unbound start");
    for (name, role) in [
        ("p0", Role::Prefill),
        ("d0", Role::Decode),
        ("e0", Role::Encode),
    ] {
        member_of(&store, &objects, ENCODED, name, role, PUSHING);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let loads = Arc::new(LoadSnapshot::default());
    let mut taken = 0_u32;
    for n in 1..=200_u8 {
        let mut frame = frame_of(ENCODED, n, 1, WireModes::NONE, None);
        frame.decode_later = true;
        let request = Checked::new(frame).expect("a frame the record holds");
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let asked = taken_at(&request, GATEWAY, (now, now), None);
        let (first, prefill) = store.deciding(|world| {
            let decided = decide_encode(&store, world, &objects, &asked, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            let filed = issue_pair(&store, world, &objects, &asked, 1, &decision, booked);
            let (prefill, _) = filed.expect("the store's own term").expect("a pick");
            (decision, prefill)
        });
        let canary = drawn(u64::from(n), 50);
        let (prefills, decodes) = if canary {
            (NEXT_PREFILLS, NEXT_DECODES)
        } else {
            (PREFILLS, DECODES)
        };
        assert_eq!(first.trace().made_under(), Some(prefills), "request {n}");
        let sent = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            since_decision_micros: 0,
        };
        assert!(MemoryStore::dispatched(
            &store, GATEWAY, prefill.id, sent, now
        ));
        let mut call = frame_of(ENCODED, n.wrapping_add(100), 1, WireModes::NONE, None);
        call.encode = None;
        call.decode_of = Some(prefill.id.0);
        let (again, issued) = leased_call(&store, &objects, call, now);
        assert_eq!(
            again.trace().made_under(),
            Some(decodes),
            "request {n}'s call"
        );
        assert!(issued.is_some(), "request {n}'s decode side is issued");
        taken += u32::from(canary);
    }
    assert!(
        (70..=130).contains(&taken),
        "{taken} of 200 requests at a share of 50"
    );
}

#[test]
fn an_encode_requests_canary_by_tenants_decides_both_calls_of_its_pair_at_a_controller() {
    const DECODES: u16 = 0;
    const NEXT_DECODES: u16 = 2;
    const NEXT_PREFILLS: u16 = 3;
    const PREFILLS: u16 = 4;
    let document: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "tenants": { "acme": {} },
          "profiles": {
            "decodes": { "filter": ["healthy"], "pick": "random" },
            "encoders": { "filter": ["healthy"], "pick": "random" },
            "next-decodes": { "filter": ["healthy"], "pick": "random" },
            "next-prefills": { "filter": ["healthy"], "pick": "random" },
            "prefills": { "filter": ["healthy"], "pick": "random" }
          },
          "bindings": [
            { "plan": "epd",
              "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "tenants": ["acme"],
                "profile": { "prefill": "next-prefills", "decode": "next-decodes" } } }
          ]
        }"#,
    )
    .expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let taken = document.validate_in(&served, &[]);
    assert!(
        taken.is_ok(),
        "the served catalog refuses the spec: {:?}",
        taken.err()
    );
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &served))
        .expect("above the unbound start");
    for (name, role) in [
        ("p0", Role::Prefill),
        ("d0", Role::Decode),
        ("e0", Role::Encode),
    ] {
        member_of(&store, &objects, ENCODED, name, role, PUSHING);
    }
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let loads = Arc::new(LoadSnapshot::default());
    let plain = |name: &str| {
        Some(proto::Identity {
            form: Some(Form::Plain(name.to_owned())),
        })
    };
    for n in 1..=24_u8 {
        let listed = n % 3 == 0;
        let tenant = match n % 3 {
            0 => plain("acme"),
            1 => plain("other"),
            _ => None,
        };
        let mut frame = frame_of(ENCODED, n, 1, WireModes::NONE, None);
        frame.decode_later = true;
        frame.facts.get_or_insert_with(Default::default).tenant = tenant;
        let request = Checked::new(frame).expect("a frame the record holds");
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let asked = taken_at(&request, GATEWAY, (now, now), None);
        let (first, prefill) = store.deciding(|world| {
            let decided = decide_encode(&store, world, &objects, &asked, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            let filed = issue_pair(&store, world, &objects, &asked, 1, &decision, booked);
            let (prefill, _) = filed.expect("the store's own term").expect("a pick");
            (decision, prefill)
        });
        let (prefills, decodes) = if listed {
            (NEXT_PREFILLS, NEXT_DECODES)
        } else {
            (PREFILLS, DECODES)
        };
        assert_eq!(first.trace().made_under(), Some(prefills), "request {n}");
        let sent = Dispatch {
            side: Side::Prefill,
            target_index: 0,
            since_decision_micros: 0,
        };
        assert!(MemoryStore::dispatched(
            &store, GATEWAY, prefill.id, sent, now
        ));
        // Send the opposite tenant eligibility to catch a fresh lookup.
        let mut call = frame_of(ENCODED, n.wrapping_add(100), 1, WireModes::NONE, None);
        call.encode = None;
        call.decode_of = Some(prefill.id.0);
        call.facts.get_or_insert_with(Default::default).tenant = if listed {
            plain("other")
        } else {
            plain("acme")
        };
        let (again, issued) = leased_call(&store, &objects, call, now);
        assert_eq!(
            again.trace().made_under(),
            Some(decodes),
            "request {n}'s call"
        );
        assert!(issued.is_some(), "request {n}'s decode side is issued");
    }
}

#[test]
fn an_encode_requests_decode_call_runs_the_canary_decode_profile_of_the_binding_its_frame_finds() {
    const DECODES: u16 = 0;
    const LONG_DECODES: u16 = 2;
    const PREFILLS: u16 = 3;
    const SHORT_DECODES: u16 = 4;
    for both in [true, false] {
        let canary = r#", "canary": { "percent": 100, "profile": { "decode": "short-decodes" } }"#;
        let short = if both { canary } else { "" };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{
                "decodes": {{ "filter": ["healthy"], "pick": "random" }},
                "encoders": {{ "filter": ["healthy"], "pick": "random" }},
                "long-decodes": {{ "filter": ["healthy"], "pick": "random" }},
                "prefills": {{ "filter": ["healthy"], "pick": "random" }},
                "short-decodes": {{ "filter": ["healthy"], "pick": "random" }}
              }},
              "bindings": [
                {{ "match": {{ "prompt_tokens": {{ "min": 100 }} }}, "plan": "epd",
                  "profile": {{ "encode": "encoders", "prefill": "prefills", "decode": "decodes" }},
                  "canary": {{ "percent": 100, "profile": {{ "decode": "long-decodes" }} }} }},
                {{ "plan": "epd",
                  "profile": {{ "encode": "encoders", "prefill": "prefills", "decode": "decodes" }}
                  {short} }}
              ]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
        let served = Controller::served_catalog(StageRegistry::builtin());
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(staged(&document, &served))
            .expect("above the unbound start");
        for (name, role) in [
            ("p0", Role::Prefill),
            ("d0", Role::Decode),
            ("e0", Role::Encode),
        ] {
            member_of(&store, &objects, ENCODED, name, role, PUSHING);
        }
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let loads = Arc::new(LoadSnapshot::default());
        let short_decodes = if both { SHORT_DECODES } else { DECODES };
        let canarys = |tokens: u32| {
            if tokens >= 100 {
                LONG_DECODES
            } else {
                short_decodes
            }
        };
        let sizes = [(100, 100), (100, 99), (99, 99), (99, 100)];
        for (n, (first, again)) in (1_u8..).zip(sizes) {
            let stated = (first, again, both);
            let mut frame = sized(frame_of(ENCODED, n, 1, WireModes::NONE, None), first);
            frame.decode_later = true;
            let request = Checked::new(frame).expect("a frame the record holds");
            let (mut frames, own) = (FrameBuffers::default(), Part::default());
            let asked = taken_at(&request, GATEWAY, (now, now), None);
            let (decided, prefill) = store.deciding(|world| {
                let decided =
                    decide_encode(&store, world, &objects, &asked, &mut frames, &loads, &own);
                let (decision, booked) = decided.expect("the engine decides");
                let filed = issue_pair(&store, world, &objects, &asked, 1, &decision, booked);
                let (prefill, _) = filed.expect("the store's own term").expect("a pick");
                (decision, prefill)
            });
            assert_eq!(decided.trace().made_under(), Some(PREFILLS), "{stated:?}");
            let sent = Dispatch {
                side: Side::Prefill,
                target_index: 0,
                since_decision_micros: 0,
            };
            assert!(MemoryStore::dispatched(
                &store, GATEWAY, prefill.id, sent, now
            ));
            let mut call = sized(frame_of(ENCODED, n, 1, WireModes::NONE, None), again);
            call.encode = None;
            call.decode_of = Some(prefill.id.0);
            let (called, issued) = leased_call(&store, &objects, call, now);
            let under = first >= 100 || both;
            let decodes = if under { canarys(again) } else { DECODES };
            assert_eq!(called.trace().made_under(), Some(decodes), "{stated:?}");
            assert!(issued.is_some(), "{stated:?}: the decode side is issued");
        }
    }
}

#[test]
fn a_served_controller_accepts_a_single_canary_with_a_ring_of_its_own() {
    let preset = |name: &str| PolicySpec::preset(name).expect("a preset of this build");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    for (live, canary, depth, matched) in [
        ("least_load", "consistent_hashing", None, false),
        ("least_load", "prefix_hash", None, false),
        ("consistent_hashing", "prefix_hash", None, false),
        ("prefix_hash", "consistent_hashing", None, false),
        ("prefix_hash", "prefix_hash", Some(16), false),
        ("consistent_hashing", "prefix_hash", None, true),
        ("prefix_hash", "prefix_hash", Some(16), true),
    ] {
        let mut document = preset(live);
        let other = preset(canary);
        document.view = other.view.clone();
        document.index = other.index.clone();
        document.view.headers.push("x-canary".to_owned());
        let (_, mut profile) = other.profiles.into_iter().next().expect("its profile");
        if let Some(depth) = depth {
            let stage = serde_json::json!({ "consistent-hash": { "prefix_tokens": depth } });
            profile.score[0] = serde_json::from_value(stage).expect("a ring stage");
        }
        document.profiles.insert("zz-next".to_owned(), profile);
        let by = serde_json::json!({
            "profile": "zz-next",
            "header": { "name": "x-canary", "values": ["on"] }
        });
        document.bindings[0].canary = serde_json::from_value(by).ok();
        if matched {
            let mut fallback = document.bindings[0].clone();
            fallback.canary = None;
            document.bindings[0].matcher.prompt_tokens =
                serde_json::from_value(serde_json::json!({ "min": 64 })).ok();
            document.bindings.push(fallback);
        }
        document.generation = 1;
        assert_eq!(
            document.validate_in(&catalog, &[]).err(),
            None,
            "{canary} behind {live}, depth={depth:?}, matched={matched}"
        );
    }
}

#[test]
fn a_controller_places_a_canary_with_a_ring_of_its_own_by_canary_ring_positions() {
    const KNOWN: [(u64, usize); 3] = [
        (0xf73b_ad05_1bc2_1359, 2),
        (0xdda2_2bac_6f8c_d08f, 0),
        (0x96f9_2799_c8b2_8a93, 1),
    ];
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let spec_of = |live: &str, canary: &str, extra_binding: Option<&str>| {
        let mut document = PolicySpec::preset(live).expect("a preset");
        let other = PolicySpec::preset(canary).expect("a preset");
        document.view = other.view.clone();
        document.index = other.index.clone();
        document.view.headers = vec!["x-canary".to_owned()];
        let (_, own) = document.profiles.clone().into_iter().next().expect("own");
        let (_, next) = other.profiles.into_iter().next().expect("next");
        document.profiles.clear();
        document.profiles.insert("live".into(), own);
        document.profiles.insert("next".into(), next);
        document.bindings[0].profile = Some("live".into());
        let by = serde_json::json!({
            "profile": "next",
            "header": { "name": "x-canary", "values": ["on"] }
        });
        document.bindings[0].canary = serde_json::from_value(by).ok();
        if let Some(shadow) = extra_binding {
            let shade = PolicySpec::preset("random")
                .expect("random")
                .profiles
                .into_values()
                .next()
                .expect("profile");
            document.profiles.insert(shadow.into(), shade);
            let mut fallback = document.bindings[0].clone();
            fallback.canary = None;
            document.bindings[0].matcher.prompt_tokens =
                serde_json::from_value(serde_json::json!({ "min": 64 })).ok();
            document.bindings[0].compare = Some(ShadowSpec::Profile(shadow.into()));
            document.bindings.push(fallback);
        }
        document.generation = 1;
        staged(&document, &catalog)
    };
    let make_frame =
        |id: u8, tokens: u32, canary: bool, live_places: &[u64], canary_places: &[u64]| {
            let mut frame = keyed(frame_for(MODEL, id, u64::from(id)), 17);
            let facts = frame.facts.as_mut().expect("facts");
            facts.prompt_tokens = tokens;
            facts.block_hashes = vec![101, 202, 303, 404];
            facts.ring_positions = live_places.to_vec();
            if canary {
                facts.headers.push(proto::Header {
                    name: 0,
                    value: "on".to_owned(),
                });
            }
            frame.canary_ring_positions = canary_places.to_vec();
            frame
        };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    store
        .apply(spec_of("consistent_hashing", "prefix_hash", None))
        .expect("apply two-form canary");
    let now = Instant::now();
    for (n, &(live_pos, live_owner)) in (1_u8..).zip(&KNOWN) {
        let (canary_pos, canary_owner) = KNOWN[usize::from(n) % KNOWN.len()];
        let base = served(
            &store,
            &objects,
            make_frame(n, 128, false, &[live_pos], &[canary_pos]),
            GATEWAY,
            (now, now),
            None,
        );
        assert_eq!(base.trace().made_under(), Some(LIVE));
        assert_eq!(first(&base), Some(singles[live_owner]), "baseline {n}");

        let taken = served(
            &store,
            &objects,
            make_frame(n + 10, 128, true, &[live_pos], &[canary_pos]),
            GATEWAY,
            (now, now),
            None,
        );
        assert_eq!(taken.trace().made_under(), Some(NEXT));
        assert_eq!(first(&taken), Some(singles[canary_owner]), "canary {n}");
    }
    let fallback: Vec<_> = KNOWN
        .iter()
        .enumerate()
        .map(|(i, &(live_pos, _))| {
            let d = served(
                &store,
                &objects,
                make_frame(30 + i as u8, 128, true, &[live_pos], &[]),
                GATEWAY,
                (now, now),
                None,
            );
            assert_eq!(d.trace().made_under(), Some(NEXT));
            first(&d).expect("older gateway fallback picks")
        })
        .collect();
    assert!(
        fallback.windows(2).all(|w| w[0] == w[1]),
        "empty canary_ring_positions ignores live ring_positions: {fallback:?}"
    );

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    store
        .apply(spec_of("least_load", "consistent_hashing", None))
        .expect("apply ring-behind-non-ring");
    for (n, &(canary_pos, canary_owner)) in (1_u8..).zip(&KNOWN) {
        let taken = served(
            &store,
            &objects,
            make_frame(n, 128, true, &[], &[canary_pos]),
            GATEWAY,
            (now, now),
            None,
        );
        assert_eq!(taken.trace().made_under(), Some(NEXT));
        assert_eq!(
            first(&taken),
            Some(singles[canary_owner]),
            "canary behind non-ring {n}"
        );
    }

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    store
        .apply(spec_of("consistent_hashing", "prefix_hash", Some("shade")))
        .expect("apply fact-matched canary with shadow");
    let (live_pos, live_owner) = KNOWN[0];
    let (canary_pos, canary_owner) = KNOWN[1];
    let (base, base_booked) = served_booked(
        &store,
        &objects,
        make_frame(1, 128, false, &[live_pos], &[canary_pos]),
        GATEWAY,
        (now, now),
        None,
    );
    assert_eq!(
        (base.trace().made_under(), first(&base)),
        (Some(LIVE), Some(singles[live_owner]))
    );
    assert!(base_booked.said.is_some(), "baseline runs shadow");
    let (taken, taken_booked) = served_booked(
        &store,
        &objects,
        make_frame(2, 128, true, &[live_pos], &[canary_pos]),
        GATEWAY,
        (now, now),
        None,
    );
    assert_eq!(
        (taken.trace().made_under(), first(&taken)),
        (Some(NEXT), Some(singles[canary_owner]))
    );
    assert!(taken_booked.said.is_none(), "canary skips shadow");
    let short = served(
        &store,
        &objects,
        make_frame(3, 16, true, &[live_pos], &[canary_pos]),
        GATEWAY,
        (now, now),
        None,
    );
    assert_eq!(
        (short.trace().made_under(), first(&short)),
        (Some(LIVE), Some(singles[live_owner]))
    );
}

#[test]
fn estimated_bindings_must_agree_on_canary_alt_hash_ring_under_controller() {
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let parse = |bindings: &str| {
        let extra = if bindings.contains("ring_b") {
            r#","ring_b": { "filter": ["healthy"], "score": [{ "consistent-hash": { "prefix_tokens": 16 } }], "pick": "best" }"#
        } else {
            ""
        };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{
                "live": {{ "filter": ["healthy"], "pick": "random" }},
                "ring_a": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 256 }} }}], "pick": "best" }}
                {extra}
              }},
              "bindings": [{bindings}]
            }}"#
        );
        let doc: PolicySpec = serde_json::from_str(&text).expect("spec");
        doc.validate_in(&catalog, &[]).err()
    };
    let what = "a reading of a hash ring chosen by a request's estimated uncached tokens";
    assert_eq!(
        parse(
            r#"{"match":{"model":"m","uncached_tokens":{"min":64}},"profile":"live","canary":{"profile":"ring_a","percent":10}},
               {"match":{"model":"m"},"profile":"live","canary":{"profile":"ring_b","percent":10}}"#
        ),
        Some(SpecError::NotAlikeInBuild {
            path: "bindings[1].canary.profile".to_owned(),
            what,
            other: 0,
        })
    );
    assert_eq!(
        parse(
            r#"{"match":{"model":"m","uncached_tokens":{"min":64}},"profile":"live","canary":{"profile":"ring_a","percent":10}},
               {"match":{"model":"m"},"profile":"live"}"#
        ),
        Some(SpecError::NotAlikeInBuild {
            path: "bindings[1].profile".to_owned(),
            what,
            other: 0,
        })
    );
    assert_eq!(
        parse(
            r#"{"match":{"model":"m","uncached_tokens":{"max":64}},"profile":"live","canary":{"profile":"ring_a","percent":10}}"#
        ),
        Some(SpecError::NotInBuild {
            path: "bindings[0].canary.profile".to_owned(),
            what,
        })
    );
    assert_eq!(
        parse(
            r#"{"match":{"model":"m","uncached_tokens":{"min":64}},"profile":"live","override":"allowed","canary":{"profile":"ring_a","percent":10}},
               {"match":{"model":"m"},"profile":"live","canary":{"profile":"ring_a","percent":50}}"#
        ),
        None
    );
}

#[test]
fn estimated_bindings_reject_mismatched_canary_target_eligibility_under_controller() {
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let parse = |first_val: &str, second_val: &str| {
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "view": {{
                "headers": ["x-can"],
                "routing_key": {{
                  "sources": [
                    {{ "header": "x-session" }},
                    {{ "header": "x-target", "target": true }}
                  ]
                }}
              }},
              "profiles": {{
                "live": {{ "filter": ["healthy"], "pick": "round-robin" }},
                "plain": {{ "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" }}
              }},
              "bindings": [
                {{
                  "match": {{ "model": "m", "uncached_tokens": {{ "min": 64 }} }},
                  "profile": "live",
                  "canary": {{ "profile": "plain", "header": {{ "name": "x-can", "values": ["{first_val}"] }} }}
                }},
                {{
                  "match": {{ "model": "m" }},
                  "profile": "live",
                  "canary": {{ "profile": "plain", "header": {{ "name": "x-can", "values": ["{second_val}"] }} }}
                }}
              ]
            }}"#
        );
        let doc: PolicySpec = serde_json::from_str(&text).expect("spec");
        doc.validate_in(&catalog, &[]).err()
    };
    assert_eq!(
        parse("a", "b"),
        Some(SpecError::NotInBuild {
            path: "view.routing_key.sources[1].target".to_owned(),
            what: "a target source chosen by a request's estimated uncached tokens",
        })
    );
    assert_eq!(parse("a", "a"), None);
}

#[test]
fn estimated_bindings_accept_multi_depth_canary_without_separate_ring_positions() {
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let parse = |bindings: &str| {
        let mut profiles = vec![r#""plain": { "filter": ["healthy"], "pick": "random" }"#];
        if bindings.contains("\"live\"") {
            profiles.push(
                r#""live": {
                  "filter": ["healthy"],
                  "score": [
                    { "consistent-hash": { "prefix_tokens": 256 } },
                    { "consistent-hash": { "prefix_tokens": 512 } }
                  ],
                  "pick": "best"
                }"#,
            );
        }
        if bindings.contains("\"next\"") {
            profiles.push(
                r#""next": {
                  "filter": ["healthy"],
                  "score": [
                    { "consistent-hash": { "prefix_tokens": 256 } },
                    { "consistent-hash": { "prefix_tokens": 512 } }
                  ],
                  "pick": "best"
                }"#,
            );
        }
        if bindings.contains("\"one_head\"") {
            profiles.push(
                r#""one_head": {
                  "filter": ["healthy"],
                  "score": [{ "consistent-hash": { "prefix_tokens": 256 } }],
                  "pick": "best"
                }"#,
            );
        }
        let profiles = profiles.join(",");
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": {{{profiles}}},
              "bindings": [{bindings}]
            }}"#
        );
        let doc: PolicySpec = serde_json::from_str(&text).expect("spec");
        doc.validate_in(&catalog, &[])
    };
    let same_apart = parse(
        r#"{"match":{"model":"m","uncached_tokens":{"min":64}},"profile":"live","canary":{"profile":"next","percent":10}},
           {"match":{"model":"m"},"profile":"live"}"#,
    )
    .expect("multi-depth canary without lent positions stays valid");
    assert!(!same_apart.canary_places_apart());

    let alone_apart = parse(
        r#"{"match":{"model":"m","uncached_tokens":{"max":64}},"profile":"plain","canary":{"profile":"next","percent":10}}"#,
    )
    .expect("multi-depth canary behind max needs no lent positions");
    assert!(alone_apart.canary_places_apart());

    let no_canary = parse(r#"{"match":{"model":"m"},"profile":"plain"}"#).expect("no canary");
    assert!(!no_canary.canary_places_apart());

    let head_canary = parse(
        r#"{"match":{"model":"m","uncached_tokens":{"min":64}},"profile":"live","canary":{"profile":"one_head","percent":10}},
           {"match":{"model":"m"},"profile":"live"}"#,
    )
    .err();
    assert_eq!(
        head_canary,
        Some(SpecError::NotAlikeInBuild {
            path: "bindings[1].profile".to_owned(),
            what: "a reading of a hash ring chosen by a request's estimated uncached tokens",
            other: 0,
        })
    );
}

#[test]
fn estimated_bindings_with_canary_target_allow_non_ring_profile_override() {
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let spec_for = |bound: &str, canary: &str| {
        let canary_field = if canary.is_empty() {
            String::new()
        } else {
            format!(r#", "canary": {canary}"#)
        };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "view": {{
                "routing_key": {{
                  "sources": [
                    {{ "header": "x-session" }},
                    {{ "header": "x-target", "target": true }}
                  ]
                }}
              }},
              "profiles": {{
                "live": {{ "filter": ["healthy"], "pick": "round-robin" }},
                "other": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "plain": {{ "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" }}
              }},
              "bindings": [
                {{
                  "match": {{ "model": "{MODEL}", "uncached_tokens": {{ {bound} }} }},
                  "profile": "live",
                  "override": "allowed"{canary_field}
                }},
                {{
                  "match": {{ "model": "{MODEL}" }},
                  "profile": "live",
                  "override": "allowed"{canary_field}
                }}
              ]
            }}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("spec")
    };
    let share = r#"{ "profile": "plain", "percent": 5 }"#;
    let now = Instant::now();
    for bound in [r#""min": 64"#, r#""max": 64"#] {
        let doc = spec_for(bound, share);
        let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates");
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        fleet(&store, &objects);
        store.apply(applied).expect("apply");
        for (id, tokens, target) in [(1, 128, None), (2, 32, None), (3, 128, Some(1))] {
            let mut req = frame_for(MODEL, id, u64::from(id));
            req.facts.as_mut().expect("facts").prompt_tokens = tokens;
            req.named_profile = b"other".to_vec();
            req.named_worker = target;
            let decision = served(&store, &objects, req, GATEWAY, (now, now), None);
            assert_eq!(
                shed_of(&decision),
                None,
                "{bound} tokens={tokens} target={target:?} must not decline {PROFILE_OVERRIDE}"
            );
            assert_eq!(decision.trace().made_under(), Some(1), "{bound} uses other");
        }
    }

    let placing = StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles();
    let has_plain_on_fallback = |canary: &str| {
        let doc = spec_for(r#""min": 64"#, canary);
        let mut applied = AppliedSpec::validate_in(&doc, &placing, &[]).expect("validates");
        applied
            .take_named()
            .iter()
            .any(|n| n.binding == 1 && &*n.name == "plain" && n.spec.is_some())
    };
    assert!(
        !has_plain_on_fallback(""),
        "fallback plain override must still be refused when whole-prompt binding reads no target"
    );
    assert!(
        has_plain_on_fallback(share),
        "fallback plain override is safe when whole-prompt binding's percent canary reads target"
    );
}
