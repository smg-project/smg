//! The cases of a binding's canary through a controller's deciding call. A
//! `single` binding's canary decides its requests here as it does in a
//! host's own process: by the key or the seed a frame carries, by the
//! tenant it states, or by a header of the frame. So in a spec that matches
//! by a request, for the frames of its own binding. A canary profile that
//! reads a hash ring by a place of its own is refused: a frame states one
//! list of ring places, the binding's own profile's. A `pd-pair` binding's
//! canary decides a pair at its first decision, and the pair's decode call
//! follows the word the file of leases keeps of it. So an `epd` binding's,
//! whose pair is an encode request's.

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::*;
use crate::{
    document::spec::SpecError,
    engine::{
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

/// The place of the binding's own profile among the document's, which
/// orders its profiles by name.
const LIVE: u16 = 0;
/// The place of the canary's profile.
const NEXT: u16 = 1;

/// A document of one binding of every model. Its own profile, `live`,
/// picks by `own`. Its canary's, `next`, picks by `second`, for the
/// requests `by` names. The view lists the canary's header second.
fn document(own: &str, second: &str, by: &str) -> PolicySpec {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "view": {{ "headers": ["x-session-id", "x-canary"] }},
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

/// The rule of the draw, written out: the first value of the canary's
/// stream of `opened`, in a hundred, stands under the share.
fn drawn(opened: u64, percent: u8) -> bool {
    Draw::for_stage(opened, "canary").next_u64() % 100 < u64::from(percent)
}

/// One side whoever decides. A frame that carries no key is the canary's
/// by its seed, and one that carries a key by the key's fingerprint, at
/// every seed. The controller's deciding call and a host's own engine
/// under the same spec put a frame on the same side, the one the draw's
/// rule names. About half of the seeds, and of the keys, fall to a share
/// of fifty.
#[test]
fn a_canary_takes_one_side_of_a_seed_and_of_a_key_at_a_controller_as_in_a_hosts_own_engine() {
    let document = document("random", "random", r#""percent": 50"#);
    let applied = || AppliedSpec::validate(&document).expect("the document validates");
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store.apply(applied()).expect("above the unbound start");
    // A host's own engine under the same spec, over a list of its own.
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
    // A key's side is the one its fingerprint draws, whatever the seed: the
    // two ends agree on it, and it stands at each seed.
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

/// A canary by a header reads a frame's header as a binding's
/// `match.header` does: at the place the view lists it, by the first value
/// where the frame carries it twice. A frame that carries it not, with
/// another value or at another place is the binding's own profile's.
/// Nothing is drawn: the side is the same at every seed.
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
    // A frame names a header by its place in the view: `x-canary` is at 1.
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
        // Sent twice: the first value is the header's.
        let twice = [(1, "on"), (1, "off")];
        assert_eq!(carrying(seed, &twice), Some(NEXT), "seed {seed}");
        let twice = [(1, "off"), (1, "on")];
        assert_eq!(carrying(seed, &twice), Some(LIVE), "seed {seed}");
    }
}

/// A canary by tenants reads the tenant a frame states, as a binding's
/// `match.tenant` does: by its plain name and by the name's fingerprint. A
/// frame of another tenant, of none, of an empty name or of a fingerprint
/// of zero is the binding's own profile's. Nothing is drawn: the side is
/// the same at every seed. The spec stands over the catalog a controller
/// validates a document over, which says that it states each request's
/// tenant.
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

/// A controller's catalog says no word of what a caller can be, and none
/// of the phase a lone request is asked at: the controller checks no
/// caller, and a frame names its own phase. So the validator asks nothing
/// more over it. It takes a tenant of any text, a band of any numbers, a
/// canary of any tenant, and a shadow whose binding leaves the `single`
/// phase out, as it did before a catalog could say either word.
#[test]
fn a_controllers_catalog_says_no_word_of_a_caller_or_of_a_lone_requests_phase() {
    let served = Controller::served_catalog(StageRegistry::builtin());
    let print = format!("{served:?}");
    for unsaid in [
        "resolves_callers: false",
        "asks_singles_at_the_single_phase: false",
    ] {
        assert!(print.contains(unsaid), "{unsaid}: {print}");
    }
    let answered = |bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1",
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
        concat!(
            r#"{"match":{"model":"*","phase":["decode"]},"profile":"live","shadow":"next"},"#,
            r#"{"match":{"model":"*"},"profile":"live"}"#
        ),
    ] {
        assert_eq!(answered(bindings), None, "{bindings}");
    }
}

/// A canary profile with a hash ring place of its own is refused at a
/// controller, by the canary's path. A frame states one list of ring
/// places, by the word of the binding's own profile, and the controller
/// lends its ring to a frame that states one. The canary profile's ring
/// stage would place a keyed frame on its own ring, where a host's own
/// process places it on the host's. The document is the
/// `consistent_hashing` preset's with the `random` preset's profile as its
/// binding's own, and the ring profile as the binding's canary for the
/// frames that carry a header. A catalog that lends no ring takes it.
#[test]
fn a_canary_with_a_ring_of_its_own_is_refused_at_a_controller() {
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
    // The view lists the canary's header.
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
    // The catalog a controller validates a document over.
    let catalog = Controller::served_catalog(stock);
    let refused = match document.validate_in(&catalog, &[]) {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("not refused as lacking: {:?}", other.err()),
    };
    let lacks = "a canary profile that reads a hash ring by a place of its own";
    assert_eq!(refused, ("bindings[0].canary.profile".to_owned(), lacks));
}

/// A canary's decision is a live one at a controller: the lease of its
/// pick is filed, and the canary profile's stage hears the issue under the
/// store's hold of the file's turn, as a stage of the binding's own
/// profile would.
#[test]
fn a_canarys_pick_is_leased_and_its_stage_hears_the_issue() {
    let kept = Arc::new(Mutex::new(Vec::new()));
    let told = Arc::clone(&kept);
    let mut catalog = StageRegistry::builtin();
    let stage = move || -> Box<dyn Picker> { Box::new(Told(Arc::clone(&told))) };
    catalog.picker("told", stage).expect("a free name");
    // A share of a hundred: every request is the canary's.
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
        let filed = issue(&store, world, &taken, 1, &decision, booked);
        let lease = filed.expect("the store files it");
        (decision, lease.expect("a pick's lease"))
    });
    assert_eq!(decision.trace().made_under(), Some(NEXT));
    assert_eq!(Some(lease.booked), first(&decision), "on the canary's pick");
    let heard = kept.lock();
    assert_eq!(heard.len(), 1, "the canary's stage heard one issue");
    assert_eq!(heard[0].id, lease.id, "of the lease on file");
}

/// A binding one of whose two profiles holds a stage that may refuse by a
/// report of leases is decided behind an apply of what waits at the other
/// files, where its decider lent its place. The word is the binding's,
/// whichever profile decides a request: under a canary profile that alone
/// holds such a stage, a request the canary leaves asks the apply too.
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
    // A seed the canary leaves: the binding's own profile decides it.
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
        // The first file's decision, its place lent.
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let now = Instant::now();
        let frame = frame_for(BOOKED, 1, left);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), Some(&place));
        assert_eq!(decision.trace().made_under(), Some(LIVE), "{picks:?}");
        assert_eq!(watch.look(), waited, "{picks:?}");
    }
}

/// A document that matches by a request. Its first binding takes a prompt
/// of a hundred tokens or more, and its canary, `next`, every such request:
/// it picks by `second`. The binding behind takes every other request.
/// Both name `live` as their own profile.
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

/// `frame` with its prompt's size stated.
fn sized(mut frame: proto::DecideRequest, tokens: u32) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.prompt_tokens = tokens;
    frame
}

/// A canary in a spec that matches by a request decides the frames of its
/// own binding, as in a host's own process: here every long prompt, and no
/// short one.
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

/// No one binding answers for a model whose bindings match by a request,
/// so the word of a stage that may refuse by a report of leases is the
/// union over the bindings a request of the model can take, their canaries'
/// among them. Under a canary profile that alone holds such a stage, a
/// request the binding behind takes asks the apply too.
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
        // The first file's decision, its place lent: a short prompt, which
        // the binding behind takes.
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let now = Instant::now();
        let frame = sized(frame_for(BOOKED, 1, 1), 10);
        let decision = served(&store, &objects, frame, GATEWAY, (now, now), Some(&place));
        assert_eq!(decision.trace().made_under(), Some(LIVE), "{second}");
        assert_eq!(watch.look(), waited, "{second}");
    }
}

/// What a scope was shown at each decision that opened it: the workers
/// whose own rows carried the stalled bit.
type Seen = Arc<Mutex<Vec<Vec<WorkerId>>>>;

/// A filter of a host's own build that opens a scope over the rows, as a
/// plugin's stage does. It keeps every row and notes what it was shown.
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

/// A canary profile that holds a stage shown its rows, as a plugin's is,
/// decides its frames at a controller as in a host's own process. The
/// stage is asked for the frames the canary takes and for no other. A veto
/// of the asking gateway is written into the rows the stage is shown, and
/// the frame is decided: the engine declines a profile that shows its rows
/// over a veto stated beside them.
///
/// That its rows are written is the binding's word, whichever profile
/// decides a request, as its word of a late report is. The canary's
/// profile here holds a stage of each kind, and the binding says both
/// words. In a spec that matches by a request they are the model's, over
/// the bindings a request of it can take: a frame the binding behind takes
/// is decided under the veto too, by a profile that shows no row.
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
    // Each profile keeps the healthy workers, as a veto asks. The canary's
    // then shows its rows.
    let both = |mut document: PolicySpec| {
        for profile in document.profiles.values_mut() {
            profile.filter.push("healthy".into());
        }
        let next = document.profiles.get_mut("next");
        let next = next.expect("the canary's profile");
        next.filter.push("shown".into());
        document
    };
    // A share of fifty of every frame, then every long prompt of a spec
    // that matches by a request's size.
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
        // Each opening was shown the veto in the vetoed worker's own row.
        let seen = mem::take(&mut *seen.lock());
        assert_eq!(seen, vec![vec![vetoed]; taken], "by size {by_size}");
    }
}

/// What a controller takes of a canary, by the catalog it validates a
/// document over. A canary under a pair's plan is taken over whatever
/// catalog the controller is handed: it says of itself that a later
/// decode follows its pair's first decision, by its file of leases. A
/// share and a list of tenants on a binding of one profile are served.
/// The stock table alone, which says no word of its host, refuses the
/// pair's canary and the tenants, each by its path and its words.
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
              "profiles": { "prefill": "live", "decode": "live" },
              "canary": { "profiles": { "decode": "next" }, "percent": 5 } }
          ]
        }"#,
    )
    .expect("a policy document");
    // The stock table refuses it: no catalog takes a pair's canary but one
    // that says a later decode is handed its pair's first decision.
    let at = "bindings[0].canary".to_owned();
    let lacks = "a canary under the pd-pair plan";
    assert_eq!(refused(&pair, &stock), (at, lacks));
    let says = StageRegistry::builtin().following_first_decisions();
    assert!(pair.validate_in(&says, &[]).is_ok());
    // The controller says that word of itself, over the stock table and
    // over a catalog that says it already: it decides a later decode off
    // a file of leases, which keeps the pair's word of its canary.
    assert!(pair.validate_in(&served, &[]).is_ok());
    let served_over = Controller::served_catalog(says);
    assert!(pair.validate_in(&served_over, &[]).is_ok());
    // An `epd` binding's canary is its pair's: the stock table refuses it
    // in that plan's words, and the controller takes it as it takes a
    // pair's, over the stock table and over a catalog that says the word.
    let mut epd = serde_json::to_value(&pair).expect("the document serializes");
    epd["bindings"][0]["plan"] = "epd".into();
    epd["bindings"][0]["profiles"]["encode"] = "live".into();
    let epd: PolicySpec = serde_json::from_value(epd).expect("a policy document");
    let at = "bindings[0].canary".to_owned();
    let lacks = "a canary under the epd plan";
    assert_eq!(refused(&epd, &stock), (at, lacks));
    assert!(epd.validate_in(&served, &[]).is_ok());
    assert!(epd.validate_in(&served_over, &[]).is_ok());
    // A share on a binding of one profile is served.
    let share = document("random", "random", r#""percent": 5"#);
    assert!(share.validate_in(&served, &[]).is_ok());
}

/// A `pd-pair` binding's canary at a controller's two calls. The pair's
/// first decision asks the canary, by the seed its frame states, and the
/// file of leases keeps the answer beside the pair's decode side. The
/// decode call's decision follows that word and asks the canary nothing:
/// a pair the canary took runs the canary's decode profile there, and a
/// pair it left the binding's own, whatever seed the call's frame states.
/// A pair whose prefill is sent behind its dispatch deadline is filed
/// again with the word, and its call follows it as well. About half of
/// the pairs fall to a share of fifty.
#[test]
fn a_pairs_canary_decides_both_calls_of_a_pair_at_a_controller() {
    // The places of the four profiles, which a document orders by name.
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
            { "match": { "phase": ["prefill", "decode"] }, "plan": "pd-pair",
              "profiles": { "prefill": "prefills", "decode": "decodes" },
              "canary": { "percent": 50,
                "profiles": { "prefill": "next-prefills", "decode": "next-decodes" } } },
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
        // The pair's first frame states the seed `n`, and its decode for
        // later: the decode side is filed chosen.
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
        // Every fourth pair's prefill is sent behind its dispatch deadline:
        // the deadline's end takes the pair off the file, and the late
        // dispatch files it again with its first decision's word of the
        // canary.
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
        // The call's frame states another seed than the pair's first.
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

/// Two `pd-pair` bindings by a prompt's size at a controller's two calls,
/// whose canaries name a decode profile each. A prompt of a hundred tokens
/// or more takes the first binding, and every other pair the second. Each
/// canary takes every pair of its binding. The pair's first decision asks
/// the canary of the binding its frame's facts find, and the file of
/// leases keeps the answer. The decode call's decision follows that word,
/// and runs the canary's decode profile of the binding its own frame's
/// facts find. A call that states the first frame's size runs the decode
/// profile of the canary that took the pair, and one that states the other
/// size the other binding's canary's.
///
/// Where the second binding names no canary, a call that finds it runs the
/// bindings' own decode profile. A pair that binding took is no canary's,
/// and its call runs the bindings' own under either binding.
#[test]
fn a_pairs_decode_call_runs_the_canary_decode_profile_of_the_binding_its_frame_finds() {
    // The places of the four profiles, which a document orders by name.
    const DECODES: u16 = 0;
    const LONG_DECODES: u16 = 1;
    const PREFILLS: u16 = 2;
    const SHORT_DECODES: u16 = 3;
    for both in [true, false] {
        let canary = r#", "canary": { "percent": 100, "profiles": { "decode": "short-decodes" } }"#;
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
                {{ "match": {{ "phase": ["prefill", "decode"], "prompt_tokens": {{ "min": 100 }} }},
                  "plan": "pd-pair",
                  "profiles": {{ "prefill": "prefills", "decode": "decodes" }},
                  "canary": {{ "percent": 100, "profiles": {{ "decode": "long-decodes" }} }} }},
                {{ "match": {{ "phase": ["prefill", "decode"] }}, "plan": "pd-pair",
                  "profiles": {{ "prefill": "prefills", "decode": "decodes" }}{short} }},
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
        // The decode profile a canary's pair runs under the binding a
        // frame of `tokens` finds.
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
            // The short prompts' pair is no canary's where its binding
            // names none.
            let under = first >= 100 || both;
            let decodes = if under { canarys(again) } else { DECODES };
            assert_eq!(called.trace().made_under(), Some(decodes), "{stated:?}");
            assert!(issued.is_some(), "{stated:?}: the decode side is issued");
        }
    }
}

/// An `epd` binding's canary at a controller's two calls. The canary is
/// its pair's: the encode request's first decision asks it, by the seed
/// the frame states, and the door that files any pair files the answer
/// with this one. The decode call that names the lease follows that word
/// and asks the canary nothing. A request the canary took runs the
/// canary's profile on each side of its pair, and one it left the
/// binding's own, whatever seed the call's frame states. About half of
/// the requests fall to a share of fifty.
#[test]
fn an_encode_requests_canary_decides_both_calls_of_its_pair_at_a_controller() {
    // The places of the pair's four profiles among the document's five,
    // which it orders by name: `encoders` stands second.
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
              "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "percent": 50,
                "profiles": { "prefill": "next-prefills", "decode": "next-decodes" } } }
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
        // The request's frame states the seed `n`, one item, and its decode
        // for later: the decode side is filed chosen.
        let mut frame = frame_of(ENCODED, n, 1, WireModes::NONE, None);
        frame.decode_later = true;
        let request = Checked::new(frame).expect("a frame the record holds");
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let asked = taken_at(&request, GATEWAY, (now, now), None);
        let (first, prefill) = store.deciding(|world| {
            let decided = decide_encode(&store, world, &objects, &asked, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            let filed = issue_pair(&store, world, &asked, 1, &decision, booked);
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
        // The call's frame is the request's own at another seed, less its
        // items: a decode call states none.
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

/// An `epd` binding's canary by tenants at a controller's two calls. The
/// listed tenant's encode request is the canary's at its first decision,
/// and its decode call follows the lease's word, whatever tenant that
/// call's frame states. Every other request is the binding's own, though
/// its call states the listed tenant.
#[test]
fn an_encode_requests_canary_by_tenants_decides_both_calls_of_its_pair_at_a_controller() {
    // The places of the pair's four profiles, as in the case above.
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
              "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" },
              "canary": { "tenants": ["acme"],
                "profiles": { "prefill": "next-prefills", "decode": "next-decodes" } } }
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
        // Every third request states the listed tenant, the next another
        // tenant, and the last none.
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
            let filed = issue_pair(&store, world, &asked, 1, &decision, booked);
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
        // The call's frame states the other tenant: the listed one for a
        // pair the canary left, and another for a pair it took.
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

/// Two `epd` bindings by a prompt's size at a controller's two calls,
/// whose canaries name a decode profile each. A prompt of a hundred tokens
/// or more takes the first binding, and every other request the second.
/// Each canary takes every request of its binding. The encode request's
/// first decision asks the canary of the binding its frame's facts find,
/// and the file of leases keeps the answer. The decode call's decision
/// follows that word, and runs the canary's decode profile of the binding
/// its own frame's facts find. A call that states the first frame's size
/// runs the decode profile of the canary that took the pair, and one that
/// states the other size the other binding's canary's.
///
/// Where the second binding names no canary, a call that finds it runs the
/// bindings' own decode profile. A request that binding took is no
/// canary's, and its call runs the bindings' own under either binding.
#[test]
fn an_encode_requests_decode_call_runs_the_canary_decode_profile_of_the_binding_its_frame_finds() {
    // The places of the pair's four profiles among the document's five,
    // which it orders by name: `encoders` stands second.
    const DECODES: u16 = 0;
    const LONG_DECODES: u16 = 2;
    const PREFILLS: u16 = 3;
    const SHORT_DECODES: u16 = 4;
    for both in [true, false] {
        let canary = r#", "canary": { "percent": 100, "profiles": { "decode": "short-decodes" } }"#;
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
                  "profiles": {{ "encode": "encoders", "prefill": "prefills", "decode": "decodes" }},
                  "canary": {{ "percent": 100, "profiles": {{ "decode": "long-decodes" }} }} }},
                {{ "plan": "epd",
                  "profiles": {{ "encode": "encoders", "prefill": "prefills", "decode": "decodes" }}{short} }}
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
        // The decode profile a canary's pair runs under the binding a
        // frame of `tokens` finds.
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
            // The request's frame states one item, and its decode for
            // later: the decode side is filed chosen.
            let mut frame = sized(frame_of(ENCODED, n, 1, WireModes::NONE, None), first);
            frame.decode_later = true;
            let request = Checked::new(frame).expect("a frame the record holds");
            let (mut frames, own) = (FrameBuffers::default(), Part::default());
            let asked = taken_at(&request, GATEWAY, (now, now), None);
            let (decided, prefill) = store.deciding(|world| {
                let decided =
                    decide_encode(&store, world, &objects, &asked, &mut frames, &loads, &own);
                let (decision, booked) = decided.expect("the engine decides");
                let filed = issue_pair(&store, world, &asked, 1, &decision, booked);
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
            // The call's frame is the request's own at its own size, less
            // its items: a decode call states none.
            let mut call = sized(frame_of(ENCODED, n, 1, WireModes::NONE, None), again);
            call.encode = None;
            call.decode_of = Some(prefill.id.0);
            let (called, issued) = leased_call(&store, &objects, call, now);
            // The short prompts' request is no canary's where its binding
            // names none.
            let under = first >= 100 || both;
            let decodes = if under { canarys(again) } else { DECODES };
            assert_eq!(called.trace().made_under(), Some(decodes), "{stated:?}");
            assert!(issued.is_some(), "{stated:?}: the decode side is issued");
        }
    }
}
