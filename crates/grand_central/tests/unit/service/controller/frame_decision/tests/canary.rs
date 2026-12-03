//! The cases of a binding's canary through a controller's deciding call. A
//! `single` binding's canary decides its requests here as it does in a
//! host's own process: by the key or the seed a frame carries, by the
//! tenant it states, or by a header of the frame. So in a spec that matches
//! by a request, for the frames of its own binding.

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::*;
use crate::{
    document::spec::SpecError,
    engine::{
        decision_engine::Decided,
        fingerprint,
        in_process::{lists::PublishedList, InProcess},
    },
    service::{controller::Controller, proto::identity::Form},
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

/// What a controller still refuses of a canary, by the catalog it
/// validates a document over: a canary under a pair's plan, by its path
/// and its words, also over a catalog that says a later decode is handed
/// its pair's first decision. A share and a list of tenants on a binding of one
/// profile are served. The stock table alone, which says no word of its
/// host, refuses the tenants by their path.
#[test]
fn a_controller_still_refuses_a_canary_under_a_pairs_plan() {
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
    let at = || "bindings[0].canary".to_owned();
    let lacks = "a canary under the pd-pair plan";
    assert_eq!(refused(&pair, &served), (at(), lacks));
    // The stock table refuses it too: no catalog takes a pair's canary but
    // one that says a later decode is handed its pair's first decision.
    assert_eq!(refused(&pair, &stock), (at(), lacks));
    let says = StageRegistry::builtin().following_first_decisions();
    assert!(pair.validate_in(&says, &[]).is_ok());
    // The controller takes that word off whatever catalog it is handed: it
    // decides a later decode off a file of leases, which keeps no word of
    // the pair's first decision.
    let served_over = Controller::served_catalog(says);
    assert_eq!(refused(&pair, &served_over), (at(), lacks));
    // An `epd` binding's canary is its pair's: a catalog that says the
    // word takes it, and the controller refuses it in that plan's words.
    let mut epd = serde_json::to_value(&pair).expect("the document serializes");
    epd["bindings"][0]["plan"] = "epd".into();
    epd["bindings"][0]["profiles"]["encode"] = "live".into();
    let epd: PolicySpec = serde_json::from_value(epd).expect("a policy document");
    let says = StageRegistry::builtin().following_first_decisions();
    assert!(epd.validate_in(&says, &[]).is_ok());
    let lacks = "a canary under the epd plan";
    assert_eq!(refused(&epd, &served_over), (at(), lacks));
    // A share on a binding of one profile is served.
    let share = document("random", "random", r#""percent": 5"#);
    assert!(share.validate_in(&served, &[]).is_ok());
}
