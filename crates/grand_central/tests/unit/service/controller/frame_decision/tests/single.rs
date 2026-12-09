//! The cases of a single request's frame, and of a frame that stands alone.
//! A single request's ask [`decide`] as a deciding thread asks it, in the
//! world of one load of a store, over the worker objects the store's holder
//! lays. One asks the engine's entry that [`decide`] asks, over the same
//! objects, for a request whose host states what the workers hold of its
//! prompt. One asks which documents are given the load snapshot. Two ask
//! [`decide_alone`] for a prefill and for a decode frame that stands alone.
//! One holds that a controller refuses a second profile that reads who
//! holds a prompt by rows of its own. One holds that it says no word of a
//! lent ring, and one that it refuses a canary that reads a ring by a place
//! of its own.

use smg_worker::kv_events::port::BatchOutcome;

use super::*;
use crate::{
    document::spec::SpecError,
    engine::{
        decision::{Overlap, OverlapSource},
        in_process::LendsLists,
    },
    service::controller::{workers::worker_objects::WorkerObjects, Controller},
    store::Signals,
    worker_host::tests::stored_chain,
};

/// A decision whose stages refuse by no report reads no place, though its
/// decider lent one: a frame left under another file's watch stays there
/// for that file's thread, and the decision takes no turn at it.
#[test]
fn a_served_decision_whose_stages_refuse_by_no_report_applies_nothing_at_the_other_files() {
    let store = Arc::new(MemoryStore::new().with_decision_slots(2));
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let member = member(&store, &objects, 0);
    MemoryStore::set_term(&store, 1);
    let mut watch = a_frame_under_the_second_files_watch(&store, member);
    // The first file's decision, its place lent, under the preset's stages:
    // each says it refuses by no report.
    let _acting = DecisionSlot::new(0).enter();
    let place = store.at_work();
    let now = Instant::now();
    let frame = frame_for(BOOKED, 1, 1);
    let decision = served(&store, &objects, frame, GATEWAY, (now, now), Some(&place));
    assert_eq!(first(&decision), Some(member), "its one worker is picked");
    assert_eq!(
        watch.look(),
        LookOutcome::Fed,
        "the frame waited for its file's look"
    );
}

/// A key under a sessions rule with an in-flight cap keeps an owner over
/// its thresholds in a decision this service makes, as under a host that
/// counts its requests. The leases this service holds count the key's
/// requests on each worker, and the request its maker makes says so: the
/// cap can hand the key on, so the veto is lifted for the key. With the
/// cap's two requests of the key on file on its owner, the key goes to
/// another worker.
#[test]
fn a_served_key_under_a_capped_rule_keeps_an_owner_over_its_thresholds_below_its_cap() {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset of this build");
    let manual = PolicySpec::preset("manual").expect("a preset of this build");
    let rule = manual.rule(0).cloned();
    let mut rule = rule.expect("the manual preset's rule");
    rule.assignment = Assignment::Delegate;
    rule.inflight_cap = 2;
    document.generation = 1;
    document.view.headers = manual.view.headers.clone();
    let binding = document.bindings.first_mut().expect("the preset's binding");
    // The rule names the key's header, so the ring's own sources go: a
    // binding names them once.
    binding.routing_key = None;
    document.set_rule(0, Some(rule));
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    let now = Instant::now();
    // The worker a request of the one key is sent to.
    let decided = |id: u8| {
        let frame = keyed(frame_for(MODEL, id, u64::from(id)), 17);
        first(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    let owner = decided(1).expect("a pick over a free pool");
    assert_eq!(decided(2), Some(owner), "the key has one owner");
    let named = singles.iter().position(|&single| single == owner);
    let named = named.expect("a worker of the fleet's singles");
    // The owner's object reads over its thresholds, as a load monitor's
    // verdict leaves it.
    let url = format!("http://w{named}:8000");
    let object = objects.registry().get_by_url(&url).expect("its object");
    object.set_overloaded(true);
    assert!(object.is_overloaded(), "the owner reads overloaded");
    assert_eq!(
        decided(3),
        Some(owner),
        "the cap's count stands, so the key keeps its owner"
    );
    // The cap's two requests of the key on file on its owner: the frame's
    // session is the number its key hashes to.
    MemoryStore::set_term(&store, 1);
    for id in 1..=2 {
        file_of(&store, id, owner, Session::from_raw(17), now);
    }
    let next = decided(4).expect("a pick beside two workers under their thresholds");
    assert_ne!(next, owner, "the key's owner is at its cap");
}

/// A decision reads one count a worker: the count its records took is
/// kept, and a lease filed after it moves nothing the decision's stages
/// read. Two leases are filed on the worker that held the fewest, after a
/// stage's first reads and before the `count-first` picker's pick: the
/// picker still names that worker. The next decision reads the two.
#[test]
fn a_served_lease_filed_after_a_records_first_read_moves_nothing_the_decision_reads() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let late = Arc::new(Mutex::new(Vec::new()));
    let read = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let (kept, filed, own) = (Arc::clone(&read), Arc::clone(&late), Arc::downgrade(&store));
    let stage = move || -> Box<dyn Filter> {
        Box::new(Late {
            store: Weak::clone(&own),
            late: Arc::clone(&filed),
            read: Arc::clone(&kept),
        })
    };
    catalog.filter("late", stage).expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "count-first".into();
    profile.filter.push("late".into());
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    let members: Vec<WorkerId> = (0..3).map(|i| member(&store, &objects, i)).collect();
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    for (target, id) in [members[0], members[2], members[2]].into_iter().zip(1..) {
        file(&store, id, target, now);
    }
    let fewest = members[1];
    *late.lock() = vec![fewest, fewest];
    let frame = frame_for(BOOKED, 1, 1);
    let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
    let before = by_id(&members, &[1, 0, 2]);
    assert_eq!(
        read.lock()[0],
        [before.clone(), before],
        "a decision reads one count a worker"
    );
    assert_eq!(first(&decision), Some(fewest), "the picker read it too");
    let frame = frame_for(BOOKED, 2, 2);
    let next = served(&store, &objects, frame, GATEWAY, (now, now), None);
    assert_eq!(read.lock()[1][0], by_id(&members, &[1, 2, 2]));
    assert_eq!(first(&next), Some(members[0]), "the next reads the two");
}

/// The engine's own placement by the fewest requests reads the leases on
/// file as a stage does, with nothing declared: a profile whose picker
/// leaves the placement to its rule, under no rule and under a rule that
/// delegates, and a sessions rule that assigns `min_load`. Each places a
/// request on the worker that holds the fewest leases, whatever the
/// request's seed.
#[test]
fn a_served_placement_by_the_fewest_requests_reads_the_leases_on_file() {
    let ruled = |assignment: Assignment, pick: &str| {
        let mut document = PolicySpec::preset("manual").expect("a preset of this build");
        let rule = document.rule_mut(0);
        rule.expect("the preset's rule").assignment = assignment;
        let profile = document.profiles.get_mut("manual");
        profile.expect("the preset's profile").pick = pick.into();
        document
    };
    let unruled = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"manual"}}}"#;
    let mut unruled: PolicySpec = serde_json::from_str(unruled).expect("a document");
    unruled.generation = 1;
    let (delegate, min_load) = (Assignment::Delegate, Assignment::MinLoad);
    let cases = [
        ("no rule", unruled, false),
        ("a rule that delegates", ruled(delegate, "manual"), false),
        (
            "a rule that delegates, a key",
            ruled(delegate, "manual"),
            true,
        ),
        ("min_load", ruled(min_load, "random"), true),
        (
            "min_load, the placement its rule's",
            ruled(min_load, "manual"),
            true,
        ),
    ];
    for (name, document, has_key) in cases {
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let (store, objects, members, now) = booked(spec, &[2, 0, 3]);
        for seed in 1..=16u8 {
            let mut frame = frame_for(BOOKED, seed, u64::from(seed));
            if has_key {
                frame = keyed(frame, u64::from(seed));
            }
            let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
            assert_eq!(first(&decision), Some(members[1]), "{name}, seed {seed}");
        }
    }
}

/// What the engine is handed for one request, as a stage reads it: the
/// decision's instant and what is left of the budget, the candidates, and
/// those of them its filters kept.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Handed {
    now_micros: u64,
    budget_micros: u32,
    candidates: Vec<WorkerId>,
    kept: Vec<WorkerId>,
}

/// The `random` picker, keeping what each decision is handed.
#[derive(Debug)]
struct Hands(Arc<Mutex<Vec<Handed>>>);

impl Lifecycle for Hands {}

impl Picker for Hands {
    fn name(&self) -> &'static str {
        "hands"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let mut all: Vec<WorkerId> = candidates.iter().map(|row| row.id).collect();
        let passed = kept.iter().filter_map(|&at| candidates.get(at as usize));
        let mut passed: Vec<WorkerId> = passed.map(|row| row.id).collect();
        all.sort_unstable();
        passed.sort_unstable();
        self.0.lock().push(Handed {
            now_micros: facts.now_micros,
            budget_micros: facts.budget_micros,
            candidates: all,
            kept: passed,
        });
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

/// The engine is handed the asking gateway's vetoes as they stand at the
/// decider's instant, that instant on its own clock, and what is left of
/// the request's budget. A veto is its gateway's alone, and it stands at
/// the decision's instant or it holds no worker out. A model no member
/// serves is decided over no worker: no stage is asked.
#[test]
fn a_served_decision_is_handed_its_gateways_vetoes_its_instant_and_the_budget_left() {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let kept = Arc::clone(&heard);
    let stage = move || -> Box<dyn Picker> { Box::new(Hands(Arc::clone(&kept))) };
    catalog.picker("hands", stage).expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "hands".into();
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (mut singles, _) = fleet(&store, &objects);
    singles.sort_unstable();
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    let taken = Instant::now();
    let now = taken + Duration::from_secs(3);
    // Received so long before its taking that 1,234 microseconds of the
    // budget are left.
    let waited = BUDGET - Duration::from_micros(1_234);
    // One decision, and what its picker was handed where it was asked.
    let handed = |model: &str, gateway: GatewayId, at: Instant| {
        let frame = frame_for(model, 1, 1);
        let decision = served(&store, &objects, frame, gateway, (at - waited, at), None);
        let mut asked = mem::take(&mut *heard.lock());
        assert!(asked.len() <= 1, "a decision asks its picker once");
        (decision, asked.pop())
    };
    let micros = |at: Instant| store.deciding(|world| world.front().clock().micros(at));
    let whole = Handed {
        now_micros: micros(now),
        budget_micros: 1_234,
        candidates: singles.clone(),
        kept: singles.clone(),
    };
    assert_eq!(handed(MODEL, GATEWAY, now).1, Some(whole.clone()));

    let vetoed = singles[1];
    store.gateway_veto(GATEWAY, vetoed, Some(taken + Duration::from_secs(60)));
    let held_out = Handed {
        kept: vec![singles[0], singles[2]],
        ..whole.clone()
    };
    let standing = handed(MODEL, GATEWAY, now).1;
    assert_eq!(standing, Some(held_out), "a standing veto");
    let theirs = handed(MODEL, OTHER, now).1;
    assert_eq!(theirs, Some(whole.clone()), "the veto is its gateway's");
    let ended = taken + Duration::from_secs(61);
    let after = Handed {
        now_micros: micros(ended),
        ..whole
    };
    let past = handed(MODEL, GATEWAY, ended).1;
    assert_eq!(past, Some(after), "a veto that ended");

    let (nobody, asked) = handed("model-nobody-serves", GATEWAY, now);
    assert_eq!(first(&nobody), None, "no worker to name");
    assert_eq!(asked, None, "decided over no worker");
}

/// A decision runs under the generation of the world it read, whatever
/// generation the store applies meanwhile. The store keeps one engine, and
/// that engine holds the later generation by the time this decision asks:
/// the decision is made by its world's stage all the same, its lease is
/// filed under its world's generation, and the stage that made the pick
/// hears the issue. The later generation's stage is asked nothing.
#[test]
fn a_decision_whose_world_a_generation_replaced_is_decided_and_filed_under_its_worlds() {
    let did = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let (built, kept) = (AtomicU32::new(0), Arc::clone(&did));
    let stage = move || -> Box<dyn Picker> {
        let made = built.fetch_add(1, Ordering::Relaxed);
        let did = Arc::clone(&kept);
        Box::new(Which { made, did })
    };
    catalog.picker("which", stage).expect("a free name");
    // The second generation states the profile another way, so its picker
    // is an object of its own.
    let spec = |generation: u64, filters: &str| {
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "profiles": {{ "only": {{ "filter": [{filters}], "pick": "which" }} }},
              "bindings": [ {{ "match": {{ "model": "*" }}, "profile": "only" }} ]
            }}"#
        );
        let mut document: PolicySpec = serde_json::from_str(&text).expect("a document");
        document.generation = generation;
        staged(&document, &catalog)
    };
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store.apply(spec(1, "")).expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let request = Checked::new(frame_for(MODEL, 1, 1)).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let next = spec(2, r#""healthy""#);
    let (decision, lease) = store.deciding(|world| {
        // A generation starts while the decision holds its world.
        store.apply(next).expect("a later generation");
        let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue(&store, world, &taken, 1, &decision, booked);
        let lease = filed.expect("the store files it");
        (decision, lease.expect("a pick's lease"))
    });
    let pick = decision.pick().expect("a pick");
    assert_eq!(pick.trace.generation, 1, "decided under its world's");
    assert_eq!(lease.generation, 1, "and filed under it");
    let did = did.lock();
    let [(picker, "picked", _), (hearer, "issued", 1)] = did[..] else {
        panic!("one pick and the issue of its lease: {did:?}");
    };
    assert_eq!(picker, hearer, "the stage that picked heard the issue");
    let standing = store.deciding(|world| world.spec().generation());
    assert_eq!(standing, 2, "the later generation stands");
}

/// A frame's request with its host's own word of what the workers hold of
/// the prompt: the rows it names, or the column it fills.
struct Fed<'a> {
    frame: FrameRequest<'a>,
    named: Option<AffinityRows<'a>>,
    column: &'a [AffinityFacts],
}

impl RequestMaker for Fed<'_> {
    fn model(&self) -> &str {
        self.frame.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        let mut request = self.frame.make(spec);
        request.facts.named = self.named;
        request.facts.affinity = self.column;
        request
    }
}

impl LendsLists for Fed<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.frame.workers()
    }
}

/// One document, one list, one answer on both feeds. The entry a frame's
/// decision asks takes a host's own word of what the workers hold of a
/// prompt, as rows it names or as a column filled from them, and decides
/// alike by either. The profile takes no sample, so its rows are named
/// under no cap. Twenty of the list's twenty-eight workers hold the
/// request's first block and eight of those its second, and all twenty are
/// named. Each seed's pick is one of the deepest holders on either feed,
/// the same one, and the deepest tie.
#[test]
fn a_served_request_decides_by_the_rows_named_under_no_cap_as_by_the_column_filled_from_them() {
    let document: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "score": ["prefix-affinity"], "pick": "best" } },
          "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("a document of this build");
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let cap = spec.engine().affinity_rows_cap(BOOKED, Phase::Single);
    assert_eq!(cap, u32::MAX, "a profile that takes no sample");
    store.apply(spec).expect("above the unbound start");
    for i in 0..28 {
        member(&store, &objects, i);
    }
    // The rows by their place in the list: the first eight hold both of
    // the request's blocks, the next twelve its first.
    let depth = |row: u32| if row < 8 { 2 } else { 1 };
    let holder = |row: u32| AffinityHolder {
        row,
        overlap_blocks: depth(row),
        predicted_blocks: 0,
    };
    let holders: Vec<AffinityHolder> = (0..20).map(holder).collect();
    let named = AffinityRows {
        holders: &holders,
        ..AffinityRows::default()
    };
    // The column a host fills from the same holders.
    let mut column = vec![AffinityFacts::default(); 28];
    for holder in &holders {
        column[holder.row as usize].overlap_blocks = holder.overlap_blocks;
    }
    let now = Instant::now();
    let mut picked = BTreeSet::new();
    for seed in 1..=64 {
        let mut frame = frame_for(BOOKED, 1, seed);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.block_hashes = vec![1, 2];
        facts.hash_kind = proto::HashKind::Token.into();
        let request = Checked::new(frame).expect("a frame the record holds");
        let mut lists = Lists::default();
        let read = lists.of(&request);
        // The place of the first target in the list.
        let first = |named: Option<AffinityRows<'_>>, column: &[AffinityFacts]| -> u32 {
            store.deciding(|world| {
                let generation = objects.registry().model_generation(BOOKED);
                let generation = generation.as_deref().expect("the model's list");
                let lent = objects.lent(generation, Role::Single);
                let frame = FrameRequest::new(&request, &read, BUDGET, WorkerLists::Single(lent));
                let fed = Fed {
                    frame,
                    named,
                    column,
                };
                let decided = world.front().decide_without_lease(&fed, now);
                let (decision, _) = decided.expect("the engine decides");
                let pick = decision.pick().expect("a pick over a ready list");
                let first = pick.targets.first().expect("a pick names a target");
                first.position
            })
        };
        let to = first(Some(named), &[]);
        assert_eq!(to, first(None, &column), "seed {seed}");
        assert!(to < 8, "seed {seed} went to the worker at {to}");
        picked.insert(to);
    }
    assert!(picked.len() > 1, "the deepest holders tie: {picked:?}");
}

/// A frame's request is given the snapshot where its document reads load
/// reports and no stage of it keeps them: the three load-led presets, and
/// a document that holds the resident-work stage, which keeps none. A
/// document that reads no report is given none, and neither is one that
/// holds a stage that keeps the reports it is told: a stage of the cases'
/// own, since no stage of this build keeps them.
#[test]
fn a_request_is_given_the_snapshot_where_its_document_reads_reports_and_keeps_none() {
    let applied = |document: &str| {
        let document: PolicySpec =
            serde_json::from_str(document).expect("a document of this build");
        AppliedSpec::validate(&document).expect("the document validates")
    };
    for name in ["least_load", "power_of_two", "cache_aware"] {
        assert!(hands_reports(&preset(name, 1)), "{name} reads load reports");
    }
    let unread = applied(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" } },
          "bindings": [{ "profile": "p" }]
        }"#,
    );
    assert!(!hands_reports(&unread), "the document reads no report");
    let resident = applied(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": {
            "score": ["least-load", { "resident-work": { "request_tokens": 512 } }],
            "pick": "best"
          } },
          "bindings": [{ "profile": "p" }]
        }"#,
    );
    assert!(
        hands_reports(&resident),
        "the resident-work stage keeps no report"
    );
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("keeps-reports", || Box::new(KeepsReports))
        .expect("a free name");
    let keeping: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "score": ["least-load", "keeps-reports"], "pick": "best" } },
          "bindings": [{ "profile": "p" }]
        }"#,
    )
    .expect("a document of this build");
    assert!(
        !hands_reports(&staged(&keeping, &catalog)),
        "a stage of the document keeps reports"
    );
}

/// A prefill frame, and a decode frame that names no lease, stand alone
/// under a plan of one profile. Each is decided over the list of its own
/// phase's role, and that list is the asking gateway's to take by that
/// role's reach and standing vetoes. On each side another gateway alone
/// dials one worker and the asking gateway vetoes another, at places that
/// differ between the sides. Every frame is answered a pick whose every
/// target is the one worker left of its own side, with no decode beside
/// it: no worker of the other side and none of the single role is named.
/// The other gateway dials every worker and vetoes none: its picks name
/// the three of the frame's side.
#[test]
fn a_frame_that_stands_alone_takes_its_own_phases_list_by_that_roles_places_and_vetoes() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let member = |name: &str, role, only| side_member(&store, &objects, name, role, only);
    let (prefill, decode) = (Role::Prefill, Role::Decode);
    let prefills = [
        member("p0", prefill, None),
        member("p1", prefill, Some(OTHER)),
        member("p2", prefill, None),
    ];
    let decodes = [
        member("d0", decode, None),
        member("d1", decode, None),
        member("d2", decode, Some(OTHER)),
    ];
    member("s0", Role::Single, None);
    let now = Instant::now();
    let until = Some(now + Duration::from_secs(60));
    store.gateway_veto(GATEWAY, prefills[2], until);
    store.gateway_veto(GATEWAY, decodes[0], until);
    let named = |gateway: GatewayId, phase: proto::Phase| -> BTreeSet<WorkerId> {
        let mut named = BTreeSet::new();
        for n in 1..=64 {
            let asking = (gateway, now);
            let answer = served_alone(&store, &objects, alone_at(n, phase), asking, None);
            let Decision::Pick(pick) = &answer else {
                panic!("frame {n} at {phase:?} is answered no pick: {answer:?}");
            };
            let alone = pick.targets.iter().all(|target| target.pair.is_none());
            assert!(alone, "no decode beside a target: {answer:?}");
            named.extend(pick.targets.iter().map(|target| target.id));
        }
        named
    };
    let (ahead, behind) = (proto::Phase::Prefill, proto::Phase::Decode);
    assert_eq!(named(GATEWAY, ahead), BTreeSet::from([prefills[0]]));
    assert_eq!(named(GATEWAY, behind), BTreeSet::from([decodes[1]]));
    assert_eq!(named(OTHER, ahead), BTreeSet::from(prefills));
    assert_eq!(named(OTHER, behind), BTreeSet::from(decodes));
}

/// A pick that is no member of the store meets the store's word on the
/// decision's term first, as a member's pick does. Under a term the store
/// left behind and under one it has not taken, the two picks meet one
/// refusal. Under the store's own term the pick is refused as no member,
/// and nothing went on file.
#[test]
fn a_pick_of_no_member_meets_the_stores_word_on_its_term_first() {
    use crate::store::LeaseRefused;

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let worker = member(&store, &objects, 0);
    MemoryStore::set_term(&store, 2);
    let now = Instant::now();
    let request = Checked::new(frame_for(BOOKED, 1, 1)).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let loads = Arc::new(LoadSnapshot::default());
    // The refusal the worker's pick meets under `term`.
    let refused = |term: u64| {
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        store.deciding(|world| {
            let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            assert_eq!(first(&decision), Some(worker), "its one worker");
            issue(&store, world, &taken, term, &decision, booked).err()
        })
    };
    let behind = Some(LeaseRefused::Unminted { lease: 1, store: 2 });
    let ahead = Some(LeaseRefused::TermAhead { lease: 3, store: 2 });
    assert_eq!([refused(1), refused(3)], [behind, ahead], "a member's");
    // The row leaves around the holder: the object stands, and neither
    // the standing world nor the store's table lists its worker.
    let row = objects.read_row(worker).expect("the row");
    store.remove_handed(row).expect("removed");
    assert_eq!([refused(1), refused(3)], [behind, ahead], "no member's");
    assert_eq!(refused(2), Some(LeaseRefused::NoMember));
    assert_eq!(store.live(GATEWAY), 0, "a lease went on file");
}

/// A pick made under a world that lists its worker is filed as any
/// member's is, where the worker's row left behind the decision's read:
/// that world lists it, and its worker's count is booked. The store's
/// slower lookup, which lists it no more by then, is not asked.
#[test]
fn a_pick_under_a_world_that_lists_its_worker_is_filed_behind_the_rows_leave() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let worker = member(&store, &objects, 0);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let request = Checked::new(frame_for(BOOKED, 1, 1)).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let loads = Arc::new(LoadSnapshot::default());
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let filed = store.deciding(|world| {
        let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        assert_eq!(first(&decision), Some(worker), "its one worker");
        // The row leaves around the holder while the decision holds its
        // world: that world lists the worker, and the store's lookup does
        // no more.
        let row = objects.read_row(worker).expect("the row");
        store.remove_handed(row).expect("removed");
        assert!(world.lists(worker), "the decision's world");
        assert!(!store.lists(worker), "the store lists it");
        assert_eq!(load_of(&objects, worker), 0, "a lease books the count");
        issue(&store, world, &taken, 1, &decision, booked)
    });
    let lease = filed.expect("the store files it").expect("a pick's lease");
    assert_eq!(lease.booked, worker);
    // The lease books its worker's count.
    assert_eq!((store.live(GATEWAY), load_of(&objects, worker)), (1, 1));
    // It ends as any lease ends, here at its gateway's word, and frees
    // what it booked and no more.
    let ended = ReleaseReason::ClientGone;
    assert!(store.released(GATEWAY, lease.id, None, ended));
    assert_eq!((store.live(GATEWAY), load_of(&objects, worker)), (0, 0));
}

/// A document of one profile whose `least-load` reads its count of sends
/// under a mean prefill of 64 tokens, beside a `prefix-affinity` that
/// writes `spill.uncached_credit` as `credit` says.
fn crediting(credit: bool) -> AppliedSpec {
    let document = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {{ "p": {{
            "score": [
              {{ "least-load": {{ "mean_prefill_tokens": 64 }} }},
              {{ "prefix-affinity": {{ "spill": {{ "uncached_credit": {credit} }} }} }}
            ],
            "pick": "best"
          }} }},
          "bindings": [{{ "profile": "p" }}]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    AppliedSpec::validate(&document).expect("the document validates")
}

/// The tokens the count of sends in force holds on `worker`, read under
/// no report and at the clock's start: no send is ended or aged.
fn sent_tokens(store: &MemoryStore, worker: WorkerId) -> u64 {
    let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    let row = Candidate {
        id: worker,
        ..Candidate::default()
    };
    count.read(&RequestFacts::default(), &row).tokens
}

/// A served send to a worker that holds the request's head counts the
/// prompt left to prefill, under a document that writes the uncached
/// credit. The controller's index of cache events says that its one
/// worker stored a chain of 256 blocks. A request states those blocks and
/// as many again behind them: its pick states half of its blocks held, by
/// the index, the lease's record keeps the statement, and the dispatch the
/// file tells is lent it. The send counts the half left. Under the same
/// document with the word off the record keeps no statement, and the send
/// counts whole.
#[test]
fn a_served_send_to_a_holder_counts_the_prompt_left_to_prefill_under_the_credit() {
    for credit in [true, false] {
        // The store is lent its holder's indexes, as a controller's build
        // lends them.
        let store = Arc::new(MemoryStore::new());
        let workers = WorkerObjects::new(Arc::clone(&store));
        store.lend_cache_indexes(workers.cache_indexes());
        let (objects, tables) = (workers.holder(), workers.kv_tables());
        store
            .apply(crediting(credit))
            .expect("above the unbound start");
        let key = "http://events:8000".to_owned();
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        let worker = written_ready(&store, &objects, facts);
        let head: Vec<u64> = (1..=256).collect();
        assert_eq!(
            stored_chain(&tables, worker, 1, &head),
            BatchOutcome::Applied
        );
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let hand = open(&store, GATEWAY);
        // A prompt of 512 blocks of sixteen tokens whose first 256 are
        // the stored ones: decided, leased and sent on its pick's first
        // target.
        let mut frame = frame_for(BOOKED, 1, 1);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.block_hashes = (1..=512).collect();
        facts.hash_kind = proto::HashKind::Token.into();
        facts.prompt_tokens = 512 * 16;
        let request = Checked::new(frame).expect("a frame the record holds");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let (stated, lease) = store.deciding(|world| {
            let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            let stated = decision.pick().expect("a pick over a ready list").overlap();
            let filed = issue(&store, world, &taken, 1, &decision, booked);
            let lease = filed.expect("the store files it");
            (stated, lease.expect("a pick's lease"))
        });
        assert_eq!(lease.booked, worker, "its one worker");
        let held = (stated.blocks, stated.of, stated.source);
        let half = (256, 512, OverlapSource::Index);
        assert_eq!(held, half, "the index names the head's holder");
        let word = sent(&lease, proto::Side::Single, 0);
        lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
        let left = if credit { 4_096 } else { 8_192 };
        assert_eq!(sent_tokens(&store, worker), left, "the word {credit}");
    }
}

/// A served dispatch that takes a target behind its pick's first counts
/// whole under the credit: a pick states what its first target holds, and
/// nothing of another. The record of a pick of two workers keeps that the
/// first holds three quarters of a prompt of 4,096 tokens. A dispatch on
/// the first counts the quarter left, and one on the second the whole
/// prompt. The record of the same pick that keeps no statement counts
/// whole on the first too.
#[test]
fn a_served_dispatch_behind_its_picks_first_target_counts_whole_under_the_credit() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting(true))
        .expect("above the unbound start");
    let (first, second) = (member(&store, &objects, 0), member(&store, &objects, 1));
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let hand = open(&store, GATEWAY);
    let mut targets = Targets::new();
    for id in [first, second] {
        targets.push(Target {
            id,
            ..Target::default()
        });
    }
    let stated = Overlap {
        blocks: 192,
        of: 256,
        source: OverlapSource::Index,
        ..Overlap::NONE
    };
    // The lease `id` filed under `picked`, and its dispatch on the pick's
    // target at `index`.
    let sent_at = |id: u64, picked: PickRecord, index: u32| {
        let filed = store.issue(LeaseRecord {
            lease: Lease {
                id: LeaseId(id),
                tokens: 4_096,
                ..Lease::default()
            },
            gateway: GATEWAY,
            request: id,
            target: first,
            picked,
            decode: None,
            untold: false,
            term: 1,
            issued_at: now,
            dispatch_deadline: now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        });
        assert_eq!(filed, Ok(()));
        let word = proto::Dispatched {
            target_index: index,
            ..a_dispatched(id)
        };
        lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
    };
    let stating = PickRecord::of(&targets).stating(stated);
    sent_at(1, stating, 0);
    assert_eq!(sent_tokens(&store, first), 1_024, "the quarter left");
    sent_at(2, stating, 1);
    assert_eq!(sent_tokens(&store, second), 4_096, "behind the first");
    sent_at(3, PickRecord::of(&targets), 0);
    let whole = sent_tokens(&store, first);
    assert_eq!(whole, 1_024 + 4_096, "a record that keeps no statement");
}

/// A controller says no word of who holds a prompt by a profile's own
/// rows: no case shows that a frame's decision reads them. So it takes
/// the word off whatever catalog it is handed. It refuses the later of
/// two profiles that read rows of their own for one model's requests, by
/// the field that names it, in the words of a host that keeps one table.
#[test]
fn a_controller_refuses_a_second_holders_profile_by_rows_of_its_own_over_any_catalog() {
    let aware = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let aware = aware.profiles.into_values().next().expect("its profile");
    let mut apart = aware.clone();
    apart.filter.truncate(1);
    let mut spec: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {},
          "bindings": [
            { "match": { "model": "m", "prompt_tokens": { "min": 1 } }, "profile": "held" },
            { "profile": "apart" }
          ]
        }"#,
    )
    .expect("a policy document");
    spec.profiles
        .extend([("held".to_owned(), aware), ("apart".to_owned(), apart)]);
    let says = StageRegistry::builtin().reading_holders_by_profile();
    assert!(spec.validate_in(&says, &[]).is_ok());
    for handed in [StageRegistry::builtin(), says] {
        let served = Controller::served_catalog(handed);
        let refused = match spec.validate_in(&served, &[]) {
            Err(SpecError::NotInBuild { path, what }) => (path, what),
            other => panic!("not refused as lacking: {:?}", other.err()),
        };
        let at = "bindings[1].profile".to_owned();
        let lacks = "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";
        assert_eq!(refused, (at, lacks));
    }
}

/// A controller takes a request's estimated uncached tokens itself, where
/// it decides a single request's frame: no frame carries an estimate. So
/// it says the word over whatever catalog it is handed. It takes a match
/// by the estimate on a binding of the plan `single`, alone and beside an
/// admission that holds requests. Under a plan of several sides it refuses
/// the field by the field's own path, in the words of a host that takes no
/// estimate: no pair's frame and no encode request's is estimated. Beside
/// `override: allowed` it refuses that word by its own path: a frame's
/// name was read where no estimate chose its binding.
#[test]
fn a_controller_takes_a_match_by_the_estimate_on_a_single_binding_over_any_catalog() {
    // A document whose first binding matches by the estimate and states
    // `rest` beside its match, with the admission `batch` where `held`.
    let shaped = |held: bool, rest: &str| {
        let admissions = r#""admissions": { "batch": {
            "load_limits": [{ "used": { "sent.requests": 1 }, "capacity_per_worker": 2 }],
            "scheduler": { "mode": "enforce", "retry_after_s": { "min": 1, "max": 2 },
              "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }] } } },"#;
        let admissions = if held { admissions } else { "" };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "profiles": {{ "cold": {{ "pick": "random" }}, "warm": {{ "pick": "random" }} }},
              {admissions}
              "bindings": [
                {{ "match": {{ "model": "m", "uncached_tokens": {{ "min": 4096 }} }}, {rest} }},
                {{ "profile": "warm" }}
              ]
            }}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("a policy document")
    };
    let says = || StageRegistry::builtin().estimating_uncached_tokens();
    let alone = r#""profile": "cold""#;
    assert!(shaped(false, alone).validate_in(&says(), &[]).is_ok());
    let taken = [
        (false, alone),
        (true, r#""profile": "cold", "admission": "batch""#),
    ];
    let field = "bindings[0].match.uncached_tokens";
    let refused = [
        (
            r#""profile": "cold", "override": "allowed""#,
            "bindings[0].override",
            "a profile that a request names where its estimated uncached tokens choose its binding",
        ),
        (
            r#""plan": "pd-pair", "profile": { "prefill": "cold", "decode": "warm" }"#,
            field,
            "the uncached-tokens matcher",
        ),
        (
            r#""plan": "epd",
               "profile": { "encode": "cold", "prefill": "warm", "decode": "warm" }"#,
            field,
            "the uncached-tokens matcher",
        ),
    ];
    for handed in [StageRegistry::builtin(), says()] {
        let served = Controller::served_catalog(handed);
        for (held, rest) in taken {
            let checked = shaped(held, rest).validate_in(&served, &[]);
            assert!(checked.is_ok(), "{rest}: {:?}", checked.err());
        }
        for (rest, at, lacks) in refused {
            let told = match shaped(false, rest).validate_in(&served, &[]) {
                Err(SpecError::NotInBuild { path, what }) => (path, what),
                other => panic!("{rest}: not refused as lacking: {:?}", other.err()),
            };
            assert_eq!(told, (at.to_owned(), lacks), "{rest}");
        }
    }
}

/// A frame is made where no estimate is taken: its key and its places on
/// its gateway's ring were read off the binding that its whole prompt
/// finds. So a controller holds each two bindings that the estimate tells
/// apart to one key and to one reading of a hash ring. Two that differ are
/// refused by the later binding's field, with the place of the earlier
/// one. Two bindings that a fact of the frame tells apart keep a key each,
/// in the same document: the frame states that fact at both ends.
#[test]
fn a_controller_holds_the_bindings_an_estimate_tells_apart_to_what_a_frame_states() {
    // A document whose two profiles read the ring as `rings` say, and whose
    // first two bindings take one model's requests: the first by the
    // estimate with `first` beside it, the second with `second`. Its two
    // last bindings take another model's, the first of them by the
    // prompt's size, with a key each. Its view lists the header that a
    // case's sessions rule names.
    let shaped = |rings: [&str; 2], first: &str, second: &str| {
        let profile =
            |score: &str| format!(r#"{{ "filter": ["healthy"], {score} "pick": "best" }}"#);
        let [cold, warm] = rings.map(profile);
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "view": {{ "headers": ["x-session"] }},
              "profiles": {{ "cold": {cold}, "warm": {warm} }},
              "sessions": {{ "sticky": {{ "sticky_header": "x-session" }} }},
              "bindings": [
                {{ "match": {{ "model": "m", "uncached_tokens": {{ "min": 4096 }} }}, {first} }},
                {{ "match": {{ "model": "m" }}, {second} }},
                {{ "match": {{ "model": "n", "prompt_tokens": {{ "min": 4096 }} }},
                  "profile": "cold", "routing_key": {{ "sources": [{{ "header": "x-long" }}] }} }},
                {{ "match": {{ "model": "n" }},
                  "profile": "cold", "routing_key": {{ "sources": [{{ "header": "x-short" }}] }} }}
              ]
            }}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("a policy document")
    };
    let served = Controller::served_catalog(StageRegistry::builtin());
    let checked = |rings, first: &str, second: &str| {
        let checked = shaped(rings, first, second).validate_in(&served, &[]);
        checked.map(|_| ()).map_err(|refusal| match refusal {
            SpecError::NotAlikeInBuild { path, what, other } => (path, what, other),
            other => panic!("not refused as unlike: {other:?}"),
        })
    };
    let plain = ["", ""];
    let (cold, warm) = (r#""profile": "cold""#, r#""profile": "warm""#);
    assert_eq!(checked(plain, cold, warm), Ok(()));

    // One key: the same sources on both, or none on either.
    let key = "a key chosen by a request's estimated uncached tokens";
    let keyed =
        |header: &str| format!(r#""routing_key": {{ "sources": [{{ "header": "{header}" }}] }}"#);
    let with = |profile: &str, rest: &str| format!("{profile}, {rest}");
    let (one, other) = (keyed("x-session"), keyed("x-user"));
    assert_eq!(checked(plain, &with(cold, &one), &with(warm, &one)), Ok(()));
    let told = |field: &str| Err((format!("bindings[1].{field}"), key, 0));
    let apart = checked(plain, &with(cold, &one), &with(warm, &other));
    assert_eq!(apart, told("routing_key"));
    assert_eq!(checked(plain, &with(cold, &one), warm), told("routing_key"));
    let sticky = r#""sessions": "sticky""#;
    assert_eq!(checked(plain, cold, &with(warm, sticky)), told("sessions"));
    let both = checked(plain, &with(cold, sticky), &with(warm, sticky));
    assert_eq!(both, Ok(()));

    // One reading of the ring: the same rule on both, one profile on both,
    // or no ring on either.
    let ring = "a reading of a hash ring chosen by a request's estimated uncached tokens";
    let hashed = |tokens: u32| {
        format!(r#""score": [{{ "consistent-hash": {{ "prefix_tokens": {tokens} }} }}],"#)
    };
    let (near, wide) = (hashed(256), hashed(512));
    let (near, wide) = (near.as_str(), wide.as_str());
    let unlike = || Err(("bindings[1].profile".to_owned(), ring, 0));
    assert_eq!(checked([near, near], cold, warm), Ok(()));
    assert_eq!(checked([near, wide], cold, warm), unlike());
    assert_eq!(checked([near, ""], cold, warm), unlike());
    assert_eq!(checked(["", wide], cold, warm), unlike());
    assert_eq!(checked([near, ""], cold, cold), Ok(()));
}

/// A controller answers no request. The gateway that asked answers a
/// refusal by the `refusal` block of the binding that the request's whole
/// prompt finds, in its own copy of the document. So a controller holds
/// each two bindings that the estimate tells apart to one answer of a
/// refusal: a
/// rate limit's, by each amount that a limit in `enforce` of either
/// states, and the scheduler's. Two that answer apart are refused by the
/// later binding's `admission`, with the place of the earlier one. A block
/// that writes the place's own status answers as a place that writes none,
/// and a binding that names no admission answers by each place's own. So
/// does the end where no binding takes the request: a binding whose
/// estimate leaves a request to none is refused a written block by its own
/// `admission`.
///
/// Two bindings that a stated fact of the request tells apart, here two
/// ranges of the priority band that share no value, take no request in
/// common by any estimate: each answers by its own block. Two ranges that
/// share a band are held to one answer as before.
#[test]
fn a_controller_holds_the_bindings_an_estimate_tells_apart_to_one_answer_of_a_refusal() {
    // A document of two admissions, each of one limit of requests in
    // `enforce` with what `blocks` writes behind its budget. Its first
    // binding takes a model's requests by the estimate's `range` under the
    // first admission, and `behind` is the binding behind it, or nothing.
    // Its last binding takes another model's under the second admission.
    let shaped = |blocks: [&str; 2], range: &str, behind: &str| {
        let limited = |block: &str| {
            let limit = format!(r#"{{ "requests_per_minute": 600, "mode": "enforce"{block} }}"#);
            format!(r#"{{ "rate_limits": [{limit}] }}"#)
        };
        let [first, second] = blocks.map(limited);
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "profiles": {{ "p": {{ "pick": "random" }} }},
              "admissions": {{ "first": {first}, "second": {second} }},
              "bindings": [
                {{ "match": {{ "model": "m", "uncached_tokens": {range} }},
                  "profile": "p", "admission": "first" }},
                {behind}
                {{ "match": {{ "model": "n" }}, "profile": "p", "admission": "second" }}
              ]
            }}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("a policy document")
    };
    let served = Controller::served_catalog(StageRegistry::builtin());
    let checked = |blocks, range: &str, behind: &str| {
        let checked = shaped(blocks, range, behind).validate_in(&served, &[]);
        checked.map(|_| ()).map_err(|refusal| match refusal {
            SpecError::NotAlikeInBuild { path, what, other } => (path, what, Some(other)),
            SpecError::NotInBuild { path, what } => (path, what, None),
            other => panic!("not refused by the estimate's rule: {other:?}"),
        })
    };
    let what = "the answer of a refusal chosen by a request's estimated uncached tokens";
    let (none, busy) = ("", r#", "refusal": { "status": 529 }"#);
    let own = r#", "refusal": { "status": 429 }"#;
    let lower = r#"{ "min": 4096 }"#;
    let under = r#"{ "match": { "model": "m" }, "profile": "p", "admission": "second" },"#;
    let bare = r#"{ "match": { "model": "m" }, "profile": "p" },"#;

    // One answer: the same block on both, or the place's own on both.
    assert_eq!(checked([busy, busy], lower, under), Ok(()));
    assert_eq!(checked([none, own], lower, under), Ok(()));
    assert_eq!(checked([none, busy], lower, bare), Ok(()));
    let apart = || Err(("bindings[1].admission".to_owned(), what, Some(0)));
    assert_eq!(checked([busy, none], lower, under), apart());
    assert_eq!(checked([none, busy], lower, under), apart());
    assert_eq!(checked([busy, none], lower, bare), apart());

    // The end where no binding takes the request answers by each place's
    // own.
    let upper = r#"{ "max": 4096 }"#;
    assert_eq!(checked([none, busy], upper, ""), Ok(()));
    let alone = Err(("bindings[0].admission".to_owned(), what, None));
    assert_eq!(checked([busy, none], upper, ""), alone);

    // The first binding takes the bands up to 0 alone. A binding behind it
    // that takes the bands from 1 shares no request with it, and one that
    // takes the bands from 0 shares the requests of band 0.
    let low = r#"{ "min": 4096 }, "priority": { "max": 0 }"#;
    let banded = |least: i32| {
        let matched = format!(r#"{{ "model": "m", "priority": {{ "min": {least} }} }}"#);
        format!(r#"{{ "match": {matched}, "profile": "p", "admission": "second" }},"#)
    };
    assert_eq!(checked([busy, none], low, &banded(1)), Ok(()));
    assert_eq!(checked([busy, none], low, &banded(0)), apart());
}

/// A request's whole prompt may find no binding where its frame is made: a
/// binding states an upper end of the estimate, and no binding takes what
/// it leaves. That frame states no key and no place on a ring, and the
/// estimate may still give the request to the binding. So a controller
/// refuses a key on such a binding, and a profile that reads a hash ring,
/// each by the binding's own field. A lower end alone leaves no such
/// request, and neither does a binding behind it that takes every request.
/// A target source that the estimate could choose where the whole prompt
/// finds no binding that names it is refused first, by the source's path.
///
/// A request names its profile on neither of two bindings that share a
/// request: the later one is refused by the word's path too.
#[test]
fn a_controller_holds_an_estimates_binding_to_the_frame_of_no_binding() {
    // A document of two profiles, the first of which reads the ring as
    // `ring` says. Its first binding takes a model's requests by the
    // estimate's `range`, with `rest` beside its profile. `behind` is the
    // binding behind it, or nothing. Its view lists the header of a key.
    let shaped = |ring: &str, range: &str, rest: &str, behind: &str| {
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "view": {{ "headers": ["x-session"] }},
              "profiles": {{
                "cold": {{ "filter": ["healthy"], {ring} "pick": "best" }},
                "warm": {{ "filter": ["healthy"], "pick": "best" }}
              }},
              "sessions": {{ "sticky": {{ "sticky_header": "x-session" }} }},
              "bindings": [
                {{ "match": {{ "model": "m", "uncached_tokens": {range} }},
                  "profile": "cold"{rest} }}
                {behind}
              ]
            }}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("a policy document")
    };
    let served = Controller::served_catalog(StageRegistry::builtin());
    let checked = |ring, range, rest: &str, behind: &str| {
        let checked = shaped(ring, range, rest, behind).validate_in(&served, &[]);
        checked.map(|_| ()).map_err(|refusal| match refusal {
            SpecError::NotInBuild { path, what } => (path, what),
            other => panic!("not refused as lacking: {other:?}"),
        })
    };
    let (most, least) = (r#"{ "max": 2048 }"#, r#"{ "min": 2048 }"#);
    let keyed = r#", "routing_key": { "sources": [{ "header": "x-session" }] }"#;
    let sticky = r#", "sessions": "sticky""#;
    let told = |at: &str, what: &'static str| Err((at.to_owned(), what));

    // An upper end, and nothing behind it: a longer prompt's frame states
    // no key.
    let key = "a key chosen by a request's estimated uncached tokens";
    assert_eq!(
        checked("", most, keyed, ""),
        told("bindings[0].routing_key", key)
    );
    assert_eq!(
        checked("", most, sticky, ""),
        told("bindings[0].sessions", key)
    );
    assert_eq!(checked("", most, "", ""), Ok(()));
    // And no place on a ring.
    let hashed = r#""score": [{ "consistent-hash": { "prefix_tokens": 256 } }],"#;
    let ring = "a reading of a hash ring chosen by a request's estimated uncached tokens";
    assert_eq!(
        checked(hashed, most, "", ""),
        told("bindings[0].profile", ring)
    );
    // A lower end alone: the whole prompt finds the binding wherever the
    // estimate does.
    assert_eq!(checked("", least, keyed, ""), Ok(()));
    assert_eq!(checked(hashed, least, "", ""), Ok(()));
    // A binding behind it takes every request, under the same key: a
    // frame states that key at either end.
    let same = format!(r#", {{ "profile": "warm"{keyed} }}"#);
    assert_eq!(checked("", most, keyed, &same), Ok(()));

    // A target source on a binding that states an upper end is refused
    // first, by the source's own path: a request over that end could carry
    // a number that no binding reads. One that the binding behind names
    // too stands. Under a lower end the whole prompt finds the binding, so
    // a source on the binding behind alone is the one refused.
    let target = "a target source chosen by a request's estimated uncached tokens";
    let numbered = concat!(
        r#", "routing_key": { "sources": ["#,
        r#"{ "header": "x-session" }, { "header": "x-target", "target": true }] }"#
    );
    let source = |at: usize| format!("bindings[{at}].routing_key.sources[1].target");
    assert_eq!(checked("", most, numbered, ""), told(&source(0), target));
    assert_eq!(checked("", most, numbered, &same), told(&source(0), target));
    let alike = format!(r#", {{ "profile": "warm"{numbered} }}"#);
    assert_eq!(checked("", most, numbered, &alike), Ok(()));
    assert_eq!(checked("", least, numbered, &alike), Ok(()));
    assert_eq!(checked("", least, keyed, &alike), told(&source(1), target));

    // No request names its profile on the later of two that share one.
    let named = r#", { "match": { "model": "m" }, "profile": "warm", "override": "allowed" }"#;
    let name =
        "a profile that a request names where its estimated uncached tokens choose its binding";
    assert_eq!(
        checked("", least, "", named),
        told("bindings[1].override", name)
    );
}

/// A controller lends its ring to a request whose frame states its place,
/// and a frame may state none. So it says no word that it lends its ring
/// to every request, and takes that word off whatever catalog it is
/// handed. It holds a prefix depth to the view's blocks, by the depth's
/// path and in the stock check's sentence.
#[test]
fn a_controller_says_no_word_of_a_lent_ring_over_any_catalog() {
    let depth: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "view": { "block_size": 512 },
          "profiles": {
            "p": { "score": [{ "consistent-hash": { "prefix_tokens": 256 } }], "pick": "best" }
          }
        }"#,
    )
    .expect("a policy document");
    let lender = StageRegistry::builtin().lending_rings();
    assert_eq!(depth.validate_in(&lender, &[]).err(), None);
    for handed in [StageRegistry::builtin(), lender] {
        let served = Controller::served_catalog(handed);
        let held = depth.validate_in(&served, &[]).err();
        let sentence = "profiles.p.score[0].consistent-hash.prefix_tokens = 256 is not at least one block of view.block_size";
        assert_eq!(held.map(|held| held.to_string()), Some(sentence.to_owned()));
    }
}

/// A controller's frame states one list of ring places, by the word of the
/// binding's own profile, and the controller lends its ring to a request
/// whose frame states one. A request that a canary takes would be decided
/// over that list, where a host's own process places it by the canary
/// profile's own word. So a controller refuses a canary whose profile
/// reads a ring by a place of its own, by the canary's path and over
/// whatever catalog it is handed: behind an own profile that reads no
/// ring, behind one that reads the ring by the other form, either way,
/// and behind one of the prefix form that cuts a request at another
/// depth. A catalog that lends no ring takes each. Beside each the
/// controller takes a canary that reads no more of a ring than its
/// binding's own profile is stated.
#[test]
fn a_controller_refuses_a_canary_that_reads_a_ring_by_a_place_of_its_own_over_any_catalog() {
    let refused_in = |catalog: &StageRegistry, live: &str, canary: &str, depth: Option<u32>| {
        let mut document = PolicySpec::preset(live).expect("a built-in preset");
        let other = PolicySpec::preset(canary).expect("a built-in preset");
        document.view = other.view.clone();
        document.index = other.index.clone();
        let (_, mut profile) = other.profiles.into_iter().next().expect("its profile");
        if let Some(depth) = depth {
            let stage = serde_json::json!({ "consistent-hash": { "prefix_tokens": depth } });
            profile.score[0] = serde_json::from_value(stage).expect("a ring stage");
        }
        let share = serde_json::json!({ "profile": "zz-next", "percent": 5 });
        document.profiles.insert("zz-next".to_owned(), profile);
        document.bindings[0].canary = serde_json::from_value(share).ok();
        document.generation = 1;
        match document.validate_in(catalog, &[]) {
            Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
            Ok(_) => None,
            Err(other) => panic!("refused as {other:?}"),
        }
    };
    let apart = Some((
        "bindings[0].canary.profile".to_owned(),
        "a canary profile that reads a hash ring by a place of its own",
    ));
    // Each shape, and beside it a canary of the same binding that is taken.
    let shapes = [
        (("least_load", "consistent_hashing", None), "power_of_two"),
        (("least_load", "prefix_hash", None), "power_of_two"),
        (
            ("consistent_hashing", "prefix_hash", None),
            "consistent_hashing",
        ),
        (("prefix_hash", "consistent_hashing", None), "prefix_hash"),
        (("prefix_hash", "prefix_hash", Some(16)), "prefix_hash"),
    ];
    let stock = StageRegistry::builtin();
    for ((live, canary, depth), _) in shapes {
        assert_eq!(
            refused_in(&stock, live, canary, depth),
            None,
            "{canary} behind {live}"
        );
    }
    let lender = StageRegistry::builtin().lending_rings();
    let by_calls = StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls();
    for handed in [stock, lender, by_calls] {
        let served = Controller::served_catalog(handed);
        for ((live, canary, depth), beside) in shapes {
            let shape = format!("{canary} behind {live}, {depth:?}");
            assert_eq!(refused_in(&served, live, canary, depth), apart, "{shape}");
            assert_eq!(
                refused_in(&served, live, beside, None),
                None,
                "beside {shape}"
            );
        }
    }
}
