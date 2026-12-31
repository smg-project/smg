use smg_worker::kv_events::port::BatchOutcome;

use super::*;
use crate::{
    document::spec::SpecError,
    engine::{
        decision::{Overlap, OverlapSource},
        in_process::LendsLists,
        LoadRow,
    },
    service::controller::{
        lifecycle::tests::a_released, workers::worker_objects::WorkerObjects, Controller,
    },
    store::Signals,
    tracking::CreditedDispatches,
    worker_host::tests::stored_chain,
};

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
    document.view.routing_key = None;
    document.set_rule(0, Some(rule));
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8| {
        let frame = keyed(frame_for(MODEL, id, u64::from(id)), 17);
        first(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    let owner = decided(1).expect("a pick over a free pool");
    assert_eq!(decided(2), Some(owner), "the key has one owner");
    let named = singles.iter().position(|&single| single == owner);
    let named = named.expect("a worker of the fleet's singles");
    let url = format!("http://w{named}:8000");
    let object = objects.registry().get_by_url(&url).expect("its object");
    object.set_overloaded(true);
    assert!(object.is_overloaded(), "the owner reads overloaded");
    assert_eq!(
        decided(3),
        Some(owner),
        "the cap's count stands, so the key keeps its owner"
    );
    // The frame's session number must match the key's hash.
    MemoryStore::set_term(&store, 1);
    for id in 1..=2 {
        file_of(&store, id, owner, Session::from_raw(17), now);
    }
    let next = decided(4).expect("a pick beside two workers under their thresholds");
    assert_ne!(next, owner, "the key's owner is at its cap");
}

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

#[derive(Clone, Debug, PartialEq, Eq)]
struct Handed {
    now_micros: u64,
    budget_micros: u32,
    candidates: Vec<WorkerId>,
    kept: Vec<WorkerId>,
}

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
    let waited = BUDGET - Duration::from_micros(1_234);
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
        store.apply(next).expect("a later generation");
        let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue(&store, world, &objects, &taken, 1, &decision, booked);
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
    let refused = |term: u64| {
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        store.deciding(|world| {
            let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            assert_eq!(first(&decision), Some(worker), "its one worker");
            issue(&store, world, &objects, &taken, term, &decision, booked).err()
        })
    };
    let behind = Some(LeaseRefused::Unminted { lease: 1, store: 2 });
    let ahead = Some(LeaseRefused::TermAhead { lease: 3, store: 2 });
    assert_eq!([refused(1), refused(3)], [behind, ahead], "a member's");
    // Keep the object alive after both the current world and the store table lose its row.
    let row = objects.read_row(worker).expect("the row");
    store.remove_handed(row).expect("removed");
    assert_eq!([refused(1), refused(3)], [behind, ahead], "no member's");
    assert_eq!(refused(2), Some(LeaseRefused::NoMember));
    assert_eq!(store.live(GATEWAY), 0, "a lease went on file");
}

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
        let row = objects.read_row(worker).expect("the row");
        store.remove_handed(row).expect("removed");
        assert!(world.lists(worker), "the decision's world");
        assert!(!store.lists(worker), "the store lists it");
        assert_eq!(load_of(&objects, worker), 0, "a lease books the count");
        issue(&store, world, &objects, &taken, 1, &decision, booked)
    });
    let lease = filed.expect("the store files it").expect("a pick's lease");
    assert_eq!(lease.booked, worker);
    assert_eq!((store.live(GATEWAY), load_of(&objects, worker)), (1, 1));
    let ended = ReleaseReason::ClientGone;
    assert!(store.released(GATEWAY, lease.id, None, ended));
    assert_eq!((store.live(GATEWAY), load_of(&objects, worker)), (0, 0));
}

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

fn sent_tokens(store: &MemoryStore, worker: WorkerId) -> u64 {
    let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    let row = Candidate {
        id: worker,
        ..Candidate::default()
    };
    count.read(&RequestFacts::default(), &row).tokens
}

#[test]
fn a_served_send_to_a_holder_counts_the_prompt_left_to_prefill_under_the_credit() {
    for credit in [true, false] {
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
        // Each block represents 16 tokens.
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
            let filed = issue(&store, world, &objects, &taken, 1, &decision, booked);
            let lease = filed.expect("the store files it");
            (stated, lease.expect("a pick's lease"))
        });
        assert_eq!(lease.booked, worker, "its one worker");
        let held = (stated.blocks, stated.of, stated.source);
        let half = (256, 512, OverlapSource::Index);
        assert_eq!(held, half, "the index names the head's holder");
        let left = if credit { 4_096 } else { 8_192 };
        assert_eq!(
            sent_tokens(&store, worker),
            left,
            "at the issue, the word {credit}"
        );
        let word = sent(&lease, proto::Side::Single, 0);
        lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
        assert_eq!(sent_tokens(&store, worker), left, "the word {credit}");
    }
}

#[test]
fn a_native_hard_exclusion_keeps_prefix_credit_and_named_worker_enforcement() {
    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let encoded = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: BOOKED.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("valid native capabilities");

    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store
        .apply(crediting(true))
        .expect("above the unbound start");
    let make_worker = |key: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            wire_modes: WireModes::GRPC,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        facts.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            encoded.clone(),
        );
        written_ready(&store, &objects, facts)
    };
    let cached = make_worker("grpc://events-cached:50051");
    let other = make_worker("grpc://events-other:50051");
    let head: Vec<u64> = (1..=256).collect();
    assert_eq!(
        stored_chain(&tables, cached, 1, &head),
        BatchOutcome::Applied
    );
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let _hand = open(&store, GATEWAY);
    let mut frame = frame_for(BOOKED, 1, 1);
    frame.demands = Some(proto::Demands {
        native_realtime: true,
        ..proto::Demands::default()
    });
    frame.tried_engines = vec![other.0];
    frame.named_worker = Some(0);
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.block_hashes = (1..=512).collect();
    facts.hash_kind = proto::HashKind::Token.into();
    facts.prompt_tokens = 512 * 16;
    let request = Checked::new(frame).expect("named native frame with tried_engines passes");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (stated, lease) = store.deciding(|world| {
        let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let stated = decision.pick().expect("a pick over a ready list").overlap();
        let filed = issue(&store, world, &objects, &taken, 1, &decision, booked);
        (stated, filed.expect("files").expect("lease"))
    });
    assert_eq!(lease.booked, cached, "picks unexcluded cached holder");
    assert_eq!(
        (stated.blocks, stated.of, stated.source),
        (256, 512, OverlapSource::Index),
        "hard exclusion must preserve prefix affinity lookup"
    );
    assert_eq!(
        sent_tokens(&store, cached),
        4_096,
        "uncached credit still deducts the 256 cached blocks"
    );
}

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

fn filed_at(store: &MemoryStore, objects: &Objects<Members>, id: u8, now: Instant) -> Lease {
    let frame = frame_for(BOOKED, id, u64::from(id));
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue(store, world, objects, &taken, 1, &decision, booked);
        filed.expect("the store files it").expect("a pick's lease")
    })
}

fn read_at(store: &MemoryStore, row: &Candidate, now_micros: u64) -> CreditedDispatches {
    let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    let facts = RequestFacts {
        now_micros,
        ..RequestFacts::default()
    };
    count.read(&facts, row)
}

fn sent_requests(store: &MemoryStore, worker: WorkerId) -> u32 {
    let row = Candidate {
        id: worker,
        ..Candidate::default()
    };
    read_at(store, &row, 0).requests
}

#[test]
fn a_served_single_is_counted_at_its_issue_and_its_dispatch_to_its_first_target_counts_none() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting(false))
        .expect("above the unbound start");
    member(&store, &objects, 0);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let lease = filed_at(&store, &objects, 1, now);
    let record = store.get(GATEWAY, lease.id).expect("the lease is on file");
    assert!(
        record.picked.issue_counted(),
        "the record says the issue was counted"
    );
    assert_eq!(
        sent_requests(&store, lease.booked),
        1,
        "counted with no dispatch"
    );

    let hand = open(&store, GATEWAY);
    let word = sent(&lease, proto::Side::Single, 0);
    lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
    assert_eq!(
        sent_requests(&store, lease.booked),
        1,
        "the dispatch counts it no more"
    );
}

#[test]
fn a_single_counted_at_its_issue_is_counted_at_its_dispatch_behind_its_picks_first_target() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting(false))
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
    let sent_at = |id: u64, index: u32| {
        let filed = store.issue(LeaseRecord {
            lease: Lease {
                id: LeaseId(id),
                ..Lease::default()
            },
            gateway: GATEWAY,
            request: id,
            target: first,
            picked: PickRecord::of(&targets).counting_issue(true),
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
    sent_at(1, 0);
    assert_eq!(sent_requests(&store, first), 0, "its issue took it");
    sent_at(2, 1);
    assert_eq!(sent_requests(&store, second), 1, "counted where it went");
    assert_eq!(sent_requests(&store, first), 0, "and nothing on the first");
}

#[test]
fn a_served_single_that_is_never_sent_counts_until_its_workers_next_report() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting(false))
        .expect("above the unbound start");
    member(&store, &objects, 0);
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let lease = filed_at(&store, &objects, 1, now);
    let hand = open(&store, GATEWAY);
    lifecycle::released(&store, &hand, &a_released(lease.id.0)).expect("the frame reads");
    assert_eq!(store.live(GATEWAY), 0, "the lease left the file");
    assert_eq!(
        sent_requests(&store, lease.booked),
        1,
        "its issue counts on"
    );

    let reported = Candidate {
        id: lease.booked,
        load: Some(LoadRow::default()),
        load_sampled_at_micros: lease.issued_micros,
        ..Candidate::default()
    };
    let later = lease.issued_micros + 1_000;
    assert_eq!(
        read_at(&store, &reported, later),
        CreditedDispatches::default(),
        "a report sampled at the issue ends it"
    );
}

#[test]
fn a_single_issued_behind_a_resize_does_not_recreate_the_old_ranks_credit_row() {
    use crate::{
        service::controller::decision_slots::tests::written_ready,
        store::{MembershipChange, Registrant, WorkerFacts},
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting(false))
        .expect("above the unbound start");
    let facts = WorkerFacts {
        key: "http://dp0:8000".to_owned(),
        engine: "http://dp0:8000".to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec![BOOKED.to_owned()],
        dp_size: 2,
        dp_rank: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    let worker = written_ready(&store, &objects, facts.clone());
    MemoryStore::set_term(&store, 1);

    let now = Instant::now();
    let request = Checked::new(frame_for(BOOKED, 1, 1)).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let lease = store.deciding(|world| {
        let decided = decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let picked = decision
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target");
        assert_eq!((picked.id, picked.dp_rank), (worker, 1));

        let resized = WorkerFacts {
            dp_size: 1,
            dp_rank: 0,
            ..facts
        };
        let change = objects.upsert(&store, resized, Registrant::Control);
        assert_eq!(change, Some(MembershipChange::Resized { id: worker }));
        assert!(store.lists(worker), "the id still stands in the store");
        assert!(!objects.lists_rank(worker, 1), "the old rank left");
        assert!(objects.lists_rank(worker, 0), "the new rank stands");

        issue(&store, world, &objects, &taken, 1, &decision, booked)
            .expect("the store files it")
            .expect("a pick's lease")
    });
    assert_eq!(lease.booked, worker);
    let stale_rank = Candidate {
        id: worker,
        dp_rank: 1,
        ..Candidate::default()
    };
    assert_eq!(
        read_at(&store, &stale_rank, 0).requests,
        0,
        "a resize keeps the old rank out of the credit tally"
    );
}

#[test]
fn a_standalone_prefill_or_decode_frame_is_counted_at_its_issue_and_not_again_at_dispatch() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(crediting(false))
        .expect("above the unbound start");
    let prefill = ready(
        &store,
        &objects,
        "p0",
        BOOKED,
        Role::Prefill,
        WireModes::HTTP,
    );
    let decode = ready(
        &store,
        &objects,
        "d0",
        BOOKED,
        Role::Decode,
        WireModes::HTTP,
    );
    MemoryStore::set_term(&store, 1);
    let hand = open(&store, GATEWAY);
    let now = Instant::now();
    let loads = Arc::new(LoadSnapshot::default());

    for (n, (phase, expected)) in (1u8..).zip([
        (proto::Phase::Prefill, prefill),
        (proto::Phase::Decode, decode),
    ]) {
        let mut frame = frame_for(BOOKED, n, u64::from(n));
        frame.facts.as_mut().expect("facts").phase = phase.into();
        let request = Checked::new(frame).expect("a valid frame");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let lease = store.deciding(|world| {
            let decided = decide_alone(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            issue(&store, world, &objects, &taken, 1, &decision, booked)
                .expect("the store files it")
                .expect("a pick's lease")
        });
        assert_eq!(lease.booked, expected, "{phase:?}");
        let record = store.get(GATEWAY, lease.id).expect("on file");
        assert!(record.picked.issue_counted(), "{phase:?}: counted at issue");
        assert_eq!(sent_requests(&store, expected), 1, "{phase:?}: at issue");

        let word = sent(&lease, proto::Side::Single, 0);
        lifecycle::dispatched(&store, &hand, &word, now).expect("the frame reads");
        assert_eq!(
            sent_requests(&store, expected),
            1,
            "{phase:?}: dispatch adds nothing"
        );
    }
}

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

#[test]
fn a_controller_takes_a_match_by_the_estimate_on_a_single_binding_over_any_catalog() {
    let shaped = |held: bool, rest: &str, fallback: &str| {
        let admissions = r#""admissions": { "batch": {
            "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": { "retry_after_s": { "min": 1, "max": 2 },
              "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }] } } },"#;
        let admissions = if held { admissions } else { "" };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "profiles": {{ "cold": {{ "pick": "random" }}, "warm": {{ "pick": "random" }} }},
              {admissions}
              "bindings": [
                {{ "match": {{ "model": "m", "uncached_tokens": {{ "min": 4096 }} }}, {rest} }},
                {{ {fallback} }}
              ]
            }}"#
        );
        serde_json::from_str::<PolicySpec>(&text).expect("a policy document")
    };
    let says = || StageRegistry::builtin().estimating_uncached_tokens();
    let alone = r#""profile": "cold""#;
    let warm = r#""profile": "warm""#;
    let pair = r#""plan": "pd-pair", "profile": { "prefill": "cold", "decode": "warm" }"#;
    let epd =
        r#""plan": "epd", "profile": { "encode": "cold", "prefill": "warm", "decode": "warm" }"#;
    assert!(shaped(false, alone, warm).validate_in(&says(), &[]).is_ok());
    let taken = [
        (false, alone, warm),
        (true, r#""profile": "cold", "admission": "batch""#, warm),
        (false, pair, pair),
        (false, epd, epd),
        (false, r#""profile": "cold", "override": "allowed""#, warm),
        (
            false,
            r#""plan": "pd-pair", "profile": { "prefill": "cold", "decode": "warm" }, "override": "allowed""#,
            pair,
        ),
        (
            false,
            r#""plan": "epd",
               "profile": { "encode": "cold", "prefill": "warm", "decode": "warm" },
               "override": "allowed""#,
            epd,
        ),
    ];
    for handed in [StageRegistry::builtin(), says()] {
        let served = Controller::served_catalog(handed);
        for (held, rest, fallback) in taken {
            let checked = shaped(held, rest, fallback).validate_in(&served, &[]);
            assert!(checked.is_ok(), "{rest}: {:?}", checked.err());
        }
    }
}

#[test]
fn a_controller_holds_the_bindings_an_estimate_tells_apart_to_what_a_frame_states() {
    let shaped = |rings: [&str; 2], first: &str, second: &str| {
        let profile =
            |score: &str| format!(r#"{{ "filter": ["healthy"], {score} "pick": "best" }}"#);
        let [cold, warm] = rings.map(profile);
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "view": {{
                "headers": ["x-session"],
                "routing_key": {{ "sources": [{{ "header": "x-session" }}] }}
              }},
              "profiles": {{ "cold": {cold}, "warm": {warm}, "plain": {{ "filter": ["healthy"], "pick": "best" }} }},
              "sessions": {{
                "long": {{ "issue_session_id": true }},
                "short": {{}},
                "session": {{ "issue_session_id": true }},
                "user": {{}}
              }},
              "bindings": [
                {{ "match": {{ "model": "m", "uncached_tokens": {{ "min": 4096 }} }}, {first} }},
                {{ "match": {{ "model": "m" }}, {second} }},
                {{ "match": {{ "model": "n", "prompt_tokens": {{ "min": 4096 }} }},
                  "profile": "cold", "sessions": "long" }},
                {{ "match": {{ "model": "n" }}, "profile": "cold", "sessions": "short" }}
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

    let key = "a key chosen by a request's estimated uncached tokens";
    let keyed = |rule: &str| format!(r#""sessions": "{rule}""#);
    let with = |profile: &str, rule: &str| format!("{profile}, {rule}");
    let (one, other) = (keyed("session"), keyed("user"));
    assert_eq!(checked(plain, &with(cold, &one), &with(warm, &one)), Ok(()));
    let apart = || Err(("bindings[1].sessions".to_owned(), key, 0));
    let different = checked(plain, &with(cold, &one), &with(warm, &other));
    assert_eq!(different, apart());
    assert_eq!(checked(plain, &with(cold, &one), warm), apart());
    assert_eq!(checked(plain, cold, &with(warm, &one)), apart());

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

    let pair = |p: &str, d: &str| {
        format!(r#""plan": "pd-pair", "profile": {{ "prefill": "{p}", "decode": "{d}" }}"#)
    };
    assert_eq!(
        checked([near, near], &pair("cold", "cold"), &pair("warm", "warm")),
        Ok(())
    );
    assert_eq!(
        checked([near, ""], &pair("cold", "warm"), &pair("warm", "warm")),
        unlike()
    );
    assert_eq!(
        checked(["", wide], &pair("cold", "cold"), &pair("cold", "warm")),
        unlike()
    );
    assert_eq!(
        checked([near, wide], &pair("cold", "cold"), &pair("warm", "warm")),
        unlike()
    );

    let epd = |e: &str, p: &str, d: &str| {
        format!(
            r#""plan": "epd", "profile": {{ "encode": "{e}", "prefill": "{p}", "decode": "{d}" }}"#
        )
    };
    let keyed_ring = r#""score": ["consistent-hash"],"#;
    assert_eq!(
        checked(
            [keyed_ring, keyed_ring],
            &epd("cold", "cold", "cold"),
            &epd("warm", "warm", "warm")
        ),
        Ok(())
    );
    assert_eq!(
        checked(
            ["", keyed_ring],
            &epd("cold", "cold", "cold"),
            &epd("warm", "cold", "cold")
        ),
        unlike()
    );
    assert_eq!(
        checked(
            [keyed_ring, near],
            &epd("cold", "plain", "plain"),
            &epd("warm", "plain", "plain")
        ),
        unlike()
    );
}

#[test]
fn a_controller_holds_an_estimates_binding_to_the_frame_of_no_binding() {
    let shaped = |ring: &str, range: &str, key: &str, rest: &str, behind: &str| {
        let rules = if rest.is_empty() {
            ""
        } else {
            r#""sessions": { "sticky": {} },"#
        };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "view": {{ "headers": ["x-session"]{key} }},
              "profiles": {{
                "cold": {{ "filter": ["healthy"], {ring} "pick": "best" }},
                "warm": {{ "filter": ["healthy"], "pick": "best" }}
              }},
              {rules}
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
    let checked = |ring, range, key: &str, rest: &str, behind: &str| {
        let checked = shaped(ring, range, key, rest, behind).validate_in(&served, &[]);
        checked.map(|_| ()).map_err(|refusal| match refusal {
            SpecError::NotInBuild { path, what } => (path, what),
            other => panic!("not refused as lacking: {other:?}"),
        })
    };
    let (most, least) = (r#"{ "max": 2048 }"#, r#"{ "min": 2048 }"#);
    let keyed = r#", "routing_key": { "sources": [{ "header": "x-session" }] }"#;
    let sticky = r#", "sessions": "sticky""#;
    let told = |at: &str, what: &'static str| Err((at.to_owned(), what));

    let key = "a key chosen by a request's estimated uncached tokens";
    assert_eq!(
        checked("", most, keyed, "", ""),
        told("view.routing_key", key)
    );
    assert_eq!(
        checked("", most, keyed, sticky, ""),
        told("view.routing_key", key)
    );
    assert_eq!(checked("", most, "", "", ""), Ok(()));
    let hashed = r#""score": [{ "consistent-hash": { "prefix_tokens": 256 } }],"#;
    let ring = "a reading of a hash ring chosen by a request's estimated uncached tokens";
    assert_eq!(
        checked(hashed, most, "", "", ""),
        told("bindings[0].profile", ring)
    );
    // A lower bound alone matches the full prompt whenever it matches the estimate.
    assert_eq!(checked("", least, keyed, "", ""), Ok(()));
    assert_eq!(checked(hashed, least, "", "", ""), Ok(()));
    // The fallback supplies the same key even above the upper bound.
    let fallback = r#", { "profile": "warm" }"#;
    assert_eq!(checked("", most, keyed, "", fallback), Ok(()));

    // When only the estimate selects the ring without a prefix, the frame may lack a target number.
    // Reject its source before the key, even with a fallback that ignores the number.
    let target = "a target source chosen by a request's estimated uncached tokens";
    let numbered = concat!(
        r#", "routing_key": { "sources": ["#,
        r#"{ "header": "x-session" }, { "header": "x-target", "target": true }] }"#
    );
    let source = "view.routing_key.sources[1].target";
    let plain = r#""score": ["consistent-hash"],"#;
    assert_eq!(checked(plain, most, numbered, "", ""), told(source, target));
    let behind = checked(plain, most, numbered, "", fallback);
    assert_eq!(behind, told(source, target));
    let unread = checked("", most, numbered, "", "");
    assert_eq!(unread, told("view.routing_key", key));
    assert_eq!(checked("", most, numbered, "", fallback), Ok(()));
    assert_eq!(checked("", least, numbered, "", fallback), Ok(()));

    let named = r#", { "match": { "model": "m" }, "profile": "warm", "override": "allowed" }"#;
    assert_eq!(checked("", least, "", "", named), Ok(()));

    let epd_alone: PolicySpec = serde_json::from_str(
        r#"{
          "apiVersion": "smg.policy/v1",
          "profiles": {
            "enc": { "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" },
            "plain": { "filter": ["healthy"], "pick": "best" }
          },
          "bindings": [{
            "match": { "model": "m", "uncached_tokens": { "max": 2048 } },
            "plan": "epd",
            "profile": { "encode": "enc", "prefill": "plain", "decode": "plain" }
          }]
        }"#,
    )
    .expect("a policy document");
    let refused = epd_alone.validate_in(&served, &[]).err();
    assert!(
        matches!(
            refused,
            Some(SpecError::NotInBuild { ref path, what })
                if path == "bindings[0].profile" && what == ring
        ),
        "epd encode ring alone under max must be refused: {refused:?}"
    );
}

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

#[test]
fn a_controller_accepts_a_canary_that_reads_a_ring_by_a_place_of_its_own_over_any_catalog() {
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
    let lender = StageRegistry::builtin().lending_rings();
    for ((live, canary, depth), _) in shapes {
        assert_eq!(
            refused_in(&stock, live, canary, depth),
            None,
            "{canary} behind {live}"
        );
        assert_eq!(
            refused_in(&lender, live, canary, depth),
            apart,
            "lender refuses {canary} behind {live}"
        );
    }
    let by_calls = StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls();
    for handed in [stock, lender, by_calls] {
        let served = Controller::served_catalog(handed);
        for ((live, canary, depth), beside) in shapes {
            let shape = format!("{canary} behind {live}, {depth:?}");
            assert_eq!(refused_in(&served, live, canary, depth), None, "{shape}");
            assert_eq!(
                refused_in(&served, live, beside, None),
                None,
                "beside {shape}"
            );
        }
    }
}

#[test]
fn stale_tried_engines_at_attempt_zero_takes_no_round_robin_turn() {
    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("round_robin", 1))
        .expect("above the unbound start");
    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let encoded = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: BOOKED.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("encode caps");
    let workers: Vec<WorkerId> = (0..40)
        .map(|i| {
            let key = format!("grpc://stale-rr-{i:02}:50051");
            let mut facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                wire_modes: WireModes::GRPC,
                models: vec![BOOKED.to_owned()],
                dp_size: 1,
                ..WorkerFacts::default()
            };
            facts.labels.insert(
                REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
                encoded.clone(),
            );
            written_ready(&store, &objects, facts)
        })
        .collect();
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let _hand = open(&store, GATEWAY);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let mut seq = 1_u8;
    let mut run_frame = |stale: bool| {
        let mut frame = frame_for(BOOKED, seq, u64::from(seq));
        seq += 1;
        if stale {
            frame.demands = Some(proto::Demands {
                native_realtime: true,
                ..proto::Demands::default()
            });
            frame.tried_engines = vec![0xDEAD_BEEF_CAFE_0001];
        }
        let request = Checked::new(frame).expect("valid frame");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        store.deciding(|world| {
            let (decision, _) = decide(&store, world, &objects, &taken, &mut frames, &loads, &own)
                .expect("decides");
            decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("t")
                .id
        })
    };
    let mut firsts = Vec::new();
    for _ in 0..8 {
        firsts.push(run_frame(false));
        let _ = run_frame(true);
    }
    let start = workers
        .iter()
        .position(|&id| id == firsts[0])
        .expect("in pool");
    let expected: Vec<WorkerId> = (0..8)
        .map(|i| workers[(start + i) % workers.len()])
        .collect();
    assert_eq!(firsts, expected);

    // Exact native retries with identical surviving workers share one round-robin rotation even
    // when one carries an extra departed or duplicate worker ID in `tried`.
    let mut run_exact = |tried: Vec<u64>| {
        let mut frame = frame_for(BOOKED, seq, u64::from(seq));
        seq += 1;
        let facts = frame.facts.as_mut().expect("facts");
        facts.attempt = 1;
        facts.tried = tried;
        frame.demands = Some(proto::Demands {
            native_realtime: true,
            ..proto::Demands::default()
        });
        let request = Checked::new(frame).expect("valid frame");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        store.deciding(|world| {
            let (decision, _) = decide(&store, world, &objects, &taken, &mut frames, &loads, &own)
                .expect("decides");
            decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("t")
                .id
        })
    };
    let base_tried = vec![workers[9].0, workers[10].0, workers[11].0];
    let mut with_departed = base_tried.clone();
    with_departed.push(workers[9].0);
    with_departed.push(0xDEAD_BEEF_CAFE_0002);
    let pick_a = run_exact(base_tried);
    let pick_b = run_exact(with_departed);
    let mut next = (workers
        .iter()
        .position(|&id| id == pick_a)
        .expect("pick_a in pool")
        + 1)
        % workers.len();
    while (9..=11).contains(&next) {
        next = (next + 1) % workers.len();
    }
    assert_eq!(
        pick_b, workers[next],
        "departed or duplicate exact IDs must not split round-robin retry rotation"
    );
}

#[test]
fn controller_narrowed_gateway_projection_reuses_cached_places_key_across_retries() {
    use std::cell::Cell;

    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    use crate::{
        engine::framework::{DRAWN_FALLBACK_SCANS, HARD_CANDIDATE_READS},
        policies::round_robin::SET_KEY_READS,
        store::Reachability,
    };

    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let encoded = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: BOOKED.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("encode caps");

    let other_gateway = GatewayId(GATEWAY.0 + 1);
    for size in [18usize, 66, 258] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(preset("round_robin", 1))
            .expect("above the unbound start");
        let mut reachable = Vec::new();
        for i in 0..size {
            let key = format!("grpc://proj-{size}-{i:03}:50051");
            let mut facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                wire_modes: WireModes::GRPC,
                models: vec![BOOKED.to_owned()],
                dp_size: 1,
                reachable_from: if i % 3 == 2 {
                    Reachability::Gateway(other_gateway)
                } else {
                    Reachability::Any
                },
                ..WorkerFacts::default()
            };
            facts.labels.insert(
                REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
                encoded.clone(),
            );
            let id = written_ready(&store, &objects, facts);
            if i % 3 != 2 {
                reachable.push(id);
            }
        }
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let _hand = open(&store, GATEWAY);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let mut seq = 1u8;
        let mut run_retry = || {
            let mut frame = frame_for(BOOKED, seq, u64::from(seq));
            seq = seq.wrapping_add(1);
            let facts = frame.facts.as_mut().expect("facts");
            facts.attempt = 1;
            facts.tried = vec![reachable[0].0];
            frame.demands = Some(proto::Demands {
                native_realtime: true,
                ..proto::Demands::default()
            });
            let request = Checked::new(frame).expect("valid frame");
            let taken = taken_at(&request, GATEWAY, (now, now), None);
            store.deciding(|world| {
                let (decision, _) =
                    decide(&store, world, &objects, &taken, &mut frames, &loads, &own)
                        .expect("decides");
                decision
                    .pick()
                    .expect("pick")
                    .targets
                    .first()
                    .expect("target")
                    .id
            })
        };
        // Published snapshot projection keys avoid any `RoundRobin::set_key` scan even on cold retries.
        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let first = run_retry();
        assert_ne!(first, reachable[0]);
        assert!(reachable.contains(&first));
        assert_eq!(SET_KEY_READS.with(Cell::get), 0, "cold size={size}");
        assert!(
            HARD_CANDIDATE_READS.with(Cell::get) <= 10,
            "cold size={size}"
        );
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0, "cold size={size}");

        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let picked = run_retry();
        assert_ne!(picked, reachable[0]);
        assert!(reachable.contains(&picked));
        assert_eq!(SET_KEY_READS.with(Cell::get), 0, "warm size={size}");
        assert!(
            HARD_CANDIDATE_READS.with(Cell::get) <= 10,
            "warm size={size}"
        );
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0, "warm size={size}");
    }

    // Mixed-policy document without warming: a non-round-robin binding must never hash the
    // projection even when an unrelated model binding uses round-robin.
    for size in [18usize, 66, 258] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let text = format!(
            r#"{{
          "apiVersion": "smg.policy/v1",
          "profiles": {{
            "rr": {{ "filter": ["healthy", "not-tried"], "pick": "round-robin" }},
            "rnd": {{ "filter": ["healthy", "not-tried"], "pick": "random" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "rr-only-model" }}, "profile": "rr" }},
            {{ "match": {{ "model": "{BOOKED}" }}, "profile": "rnd" }}
          ]
        }}"#
        );
        let mut document: PolicySpec = serde_json::from_str(&text).expect("mixed policy document");
        document.generation = 1;
        let spec = AppliedSpec::validate(&document).expect("mixed policy validates");
        store.apply(spec).expect("apply mixed policy");
        let mut reachable = Vec::new();
        for i in 0..size {
            let key = format!("grpc://mixed-{size}-{i:03}:50051");
            let mut facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                wire_modes: WireModes::GRPC,
                models: vec![BOOKED.to_owned()],
                dp_size: 1,
                reachable_from: if i % 3 == 2 {
                    Reachability::Gateway(other_gateway)
                } else {
                    Reachability::Any
                },
                ..WorkerFacts::default()
            };
            facts.labels.insert(
                REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
                encoded.clone(),
            );
            let id = written_ready(&store, &objects, facts);
            if i % 3 != 2 {
                reachable.push(id);
            }
        }
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let _hand = open(&store, GATEWAY);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let mut frame = frame_for(BOOKED, 1, 1);
        let facts = frame.facts.as_mut().expect("facts");
        facts.attempt = 1;
        facts.tried = vec![reachable[0].0];
        frame.demands = Some(proto::Demands {
            native_realtime: true,
            ..proto::Demands::default()
        });
        let request = Checked::new(frame).expect("valid frame");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        SET_KEY_READS.with(|r| r.set(0));
        HARD_CANDIDATE_READS.with(|r| r.set(0));
        DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
        let picked = store.deciding(|world| {
            let (decision, _) = decide(&store, world, &objects, &taken, &mut frames, &loads, &own)
                .expect("decides");
            decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .id
        });
        assert_ne!(picked, reachable[0]);
        assert!(reachable.contains(&picked));
        assert_eq!(
            SET_KEY_READS.with(Cell::get),
            0,
            "cold non-RR binding in mixed-policy doc must not hash projection (size={size})"
        );
        assert!(
            HARD_CANDIDATE_READS.with(Cell::get) <= 10,
            "mixed size={size}"
        );
        assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0, "mixed size={size}");
    }

    // Cold Any + Gateway(GATEWAY) merge on a non-RR binding and an ordinary request followed by a
    // hard retry against the same cached merge do zero name/DP table rebuilds on the decision path.
    use crate::engine::{records::EXCLUDED_RANK_READS, view::PROJECTED_ENGINES_BUILDS};
    for size in [18usize, 66, 258] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        let text = format!(
            r#"{{
          "apiVersion": "smg.policy/v1",
          "profiles": {{
            "rr": {{ "filter": ["healthy", "not-tried"], "pick": "round-robin" }},
            "rnd": {{ "filter": ["healthy", "not-tried"], "pick": "random" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "rr-only-model" }}, "profile": "rr" }},
            {{ "match": {{ "model": "{BOOKED}" }}, "profile": "rnd" }}
          ]
        }}"#
        );
        let mut document: PolicySpec = serde_json::from_str(&text).expect("mixed policy");
        document.generation = 1;
        let spec = AppliedSpec::validate(&document).expect("mixed policy validates");
        store.apply(spec).expect("apply mixed policy");
        let mut reachable = Vec::new();
        for i in 0..size {
            let key = format!("grpc://local-mix-{size}-{i:03}:50051");
            let reach = match i % 3 {
                0 => Reachability::Any,
                1 => Reachability::Gateway(GATEWAY),
                _ => Reachability::Gateway(other_gateway),
            };
            let mut facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                wire_modes: WireModes::GRPC,
                models: vec![BOOKED.to_owned()],
                dp_size: 1,
                reachable_from: reach,
                ..WorkerFacts::default()
            };
            facts.labels.insert(
                REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
                encoded.clone(),
            );
            let id = written_ready(&store, &objects, facts);
            if i % 3 != 2 {
                reachable.push(id);
            }
        }
        MemoryStore::set_term(&store, 1);
        let now = Instant::now();
        let _hand = open(&store, GATEWAY);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let mut frame = frame_for(BOOKED, 1, 1);
        let facts = frame.facts.as_mut().expect("facts");
        facts.attempt = 1;
        facts.tried = vec![reachable[0].0];
        frame.demands = Some(proto::Demands {
            native_realtime: true,
            ..proto::Demands::default()
        });
        let request = Checked::new(frame).expect("valid frame");
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        SET_KEY_READS.with(|r| r.set(0));
        PROJECTED_ENGINES_BUILDS.with(|n| n.set(0));
        let picked = store.deciding(|world| {
            let (decision, _) = decide(&store, world, &objects, &taken, &mut frames, &loads, &own)
                .expect("decides");
            decision
                .pick()
                .expect("pick")
                .targets
                .first()
                .expect("target")
                .id
        });
        assert_ne!(picked, reachable[0]);
        assert!(reachable.contains(&picked));
        assert_eq!(
            SET_KEY_READS.with(Cell::get),
            0,
            "cold Any+Gateway(gw) non-RR retry must not hash set_key (size={size})"
        );
        assert_eq!(
            PROJECTED_ENGINES_BUILDS.with(Cell::get),
            0,
            "cold Any+Gateway(gw) non-RR retry must not build ProjectedEngines (size={size})"
        );
    }

    // Controller projected multi-rank DP retries (including ordinary request followed by a hard
    // retry against the same cached Any + Gateway(gw) merge) use composed EngineIndex with zero
    // decision-path builds or rank walks for both round-robin and non-round-robin policies.
    for policy in ["round_robin", "random"] {
        for dp_size in [6usize, 32, 128] {
            let dp_encoded = NativeRealtimeCapabilities {
                protocol_version: REALTIME_PROTOCOL_VERSION,
                min_protocol_version: REALTIME_PROTOCOL_VERSION,
                max_protocol_version: REALTIME_PROTOCOL_VERSION,
                engine: "vllm".to_owned(),
                model_id: BOOKED.to_owned(),
                model_revision: String::new(),
                operations: vec![RealtimeOperation::Transcription],
                supported_input_formats: vec![pcm16k],
                native_input_format: pcm16k,
                supported_turn_detection: vec![RealtimeTurnDetection::Manual],
                max_sessions: 4,
                data_parallel_size: dp_size as u32,
                available_dp_ranks: (0..dp_size as u32).collect(),
                limits: RealtimeSessionLimits::default(),
                emits_provisional_partials: false,
                supports_language_hint: false,
                supports_prompt_hint: false,
                emits_pre_commit_partials: false,
                segment_duration_ms: None,
            }
            .encode_label()
            .expect("encode dp caps");
            let store = Arc::new(MemoryStore::new());
            let objects = holder(&store);
            store.apply(preset(policy, 1)).expect("apply policy");
            let mut group0 = Vec::new();
            let mut reachable_other = Vec::new();
            for group in 0..3usize {
                let engine = format!("grpc://ctrl-dp-{policy}-{dp_size}-g{group}:50051");
                for rank in 0..dp_size {
                    let key = format!("{engine}#{rank}");
                    let reach = if rank.is_multiple_of(2) {
                        Reachability::Any
                    } else if rank == 1 {
                        Reachability::Gateway(GATEWAY)
                    } else {
                        Reachability::Gateway(other_gateway)
                    };
                    let mut facts = WorkerFacts {
                        key,
                        engine: engine.clone(),
                        incarnation: 1,
                        wire_modes: WireModes::GRPC,
                        models: vec![BOOKED.to_owned()],
                        dp_rank: rank as u16,
                        dp_size: dp_size as u16,
                        reachable_from: reach,
                        ..WorkerFacts::default()
                    };
                    facts.labels.insert(
                        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
                        dp_encoded.clone(),
                    );
                    let id = written_ready(&store, &objects, facts);
                    if group == 0 {
                        group0.push(id);
                    } else if rank.is_multiple_of(2) || rank == 1 {
                        reachable_other.push(id);
                    }
                }
            }
            MemoryStore::set_term(&store, 1);
            let now = Instant::now();
            let _hand = open(&store, GATEWAY);
            let (mut frames, own) = (FrameBuffers::default(), Part::default());
            let loads = Arc::new(LoadSnapshot::default());
            // First issue an ordinary request to cache the merged Any + Gateway(GATEWAY) positions.
            let ordinary_req = Checked::new(frame_for(BOOKED, 1, 1)).expect("valid ordinary frame");
            let ordinary_taken = taken_at(&ordinary_req, GATEWAY, (now, now), None);
            PROJECTED_ENGINES_BUILDS.with(|n| n.set(0));
            store.deciding(|world| {
                let (decision, _) = decide(
                    &store,
                    world,
                    &objects,
                    &ordinary_taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("ordinary decides");
                assert!(decision.pick().is_some());
            });
            assert_eq!(PROJECTED_ENGINES_BUILDS.with(Cell::get), 0);

            // Exact-rank-only retry against the cached Any + Gateway(GATEWAY) merge also does zero
            // decision-path builds or rank/key scans.
            let mut exact_frame = frame_for(BOOKED, 1, 1);
            let exact_facts = exact_frame.facts.as_mut().expect("facts");
            exact_facts.attempt = 1;
            exact_facts.tried = vec![group0[0].0];
            exact_frame.demands = Some(proto::Demands {
                native_realtime: true,
                ..proto::Demands::default()
            });
            let exact_req = Checked::new(exact_frame).expect("valid exact frame");
            let exact_taken = taken_at(&exact_req, GATEWAY, (now, now), None);
            PROJECTED_ENGINES_BUILDS.with(|n| n.set(0));
            EXCLUDED_RANK_READS.with(|r| r.set(0));
            SET_KEY_READS.with(|r| r.set(0));
            HARD_CANDIDATE_READS.with(|r| r.set(0));
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            let exact_pick = store.deciding(|world| {
                let (decision, _) = decide(
                    &store,
                    world,
                    &objects,
                    &exact_taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("exact decides");
                decision
                    .pick()
                    .expect("pick")
                    .targets
                    .first()
                    .expect("target")
                    .id
            });
            assert_ne!(exact_pick, group0[0]);
            assert_eq!(PROJECTED_ENGINES_BUILDS.with(Cell::get), 0);
            assert_eq!(EXCLUDED_RANK_READS.with(Cell::get), 0);
            assert_eq!(SET_KEY_READS.with(Cell::get), 0);
            assert!(HARD_CANDIDATE_READS.with(Cell::get) <= 10);
            assert_eq!(DRAWN_FALLBACK_SCANS.with(Cell::get), 0);

            let mut frame = frame_for(BOOKED, 1, 1);
            let facts = frame.facts.as_mut().expect("facts");
            facts.attempt = 1;
            frame.tried_engines = vec![group0[0].0];
            frame.demands = Some(proto::Demands {
                native_realtime: true,
                ..proto::Demands::default()
            });
            let request = Checked::new(frame).expect("valid frame");
            let taken = taken_at(&request, GATEWAY, (now, now), None);
            PROJECTED_ENGINES_BUILDS.with(|n| n.set(0));
            EXCLUDED_RANK_READS.with(|r| r.set(0));
            SET_KEY_READS.with(|r| r.set(0));
            HARD_CANDIDATE_READS.with(|r| r.set(0));
            DRAWN_FALLBACK_SCANS.with(|s| s.set(0));
            let picked = store.deciding(|world| {
                let (decision, _) =
                    decide(&store, world, &objects, &taken, &mut frames, &loads, &own)
                        .expect("decides");
                decision
                    .pick()
                    .expect("pick")
                    .targets
                    .first()
                    .expect("target")
                    .id
            });
            assert!(reachable_other.contains(&picked));
            assert_eq!(
                PROJECTED_ENGINES_BUILDS.with(Cell::get),
                0,
                "hard retry against cached mixed merge must not build ProjectedEngines ({policy} dp_size={dp_size})"
            );
            assert_eq!(
                EXCLUDED_RANK_READS.with(Cell::get),
                0,
                "controller projected DP retry must not walk engine ranks ({policy} dp_size={dp_size})"
            );
            assert_eq!(
                SET_KEY_READS.with(Cell::get),
                0,
                "{policy} dp_size={dp_size}"
            );
            assert!(
                HARD_CANDIDATE_READS.with(Cell::get) <= 10,
                "{policy} dp_size={dp_size}"
            );
            assert_eq!(
                DRAWN_FALLBACK_SCANS.with(Cell::get),
                0,
                "{policy} dp_size={dp_size}"
            );
        }
    }
}

#[test]
fn a_resized_vetoed_worker_rekeys_expiry_totals_and_handles_stale_worlds() {
    use std::cell::Cell;

    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    use crate::{
        service::controller::{
            decision_slots::tests::written_ready, frame_decision::TAKEN_OF_MEMBERS_CALLS,
            gateway_places::INLINE_VETO_DIGEST_CALLS,
        },
        store::{MembershipChange, Position, Registrant, WorkerFacts},
    };

    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let make_caps = |model: &str, dp_size: u32| {
        NativeRealtimeCapabilities {
            protocol_version: REALTIME_PROTOCOL_VERSION,
            min_protocol_version: REALTIME_PROTOCOL_VERSION,
            max_protocol_version: REALTIME_PROTOCOL_VERSION,
            engine: "vllm".to_owned(),
            model_id: model.to_owned(),
            model_revision: String::new(),
            operations: vec![RealtimeOperation::Transcription],
            supported_input_formats: vec![pcm16k],
            native_input_format: pcm16k,
            supported_turn_detection: vec![RealtimeTurnDetection::Manual],
            max_sessions: 4,
            data_parallel_size: dp_size,
            available_dp_ranks: (0..dp_size).collect(),
            limits: RealtimeSessionLimits::default(),
            emits_provisional_partials: false,
            supports_language_hint: false,
            supports_prompt_hint: false,
            emits_pre_commit_partials: false,
            segment_duration_ms: None,
        }
        .encode_label()
        .expect("encode realtime caps")
    };
    let caps_dp2 = make_caps(BOOKED, 2);
    let caps_dp1 = make_caps(BOOKED, 1);
    let caps_other = make_caps("other-model", 1);

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("round_robin", 1))
        .expect("apply round_robin");
    let make_native = |key: &str, model: &str, dp_size: u16, dp_rank: u16, caps: &str| {
        let mut facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            models: vec![model.to_owned()],
            dp_size,
            dp_rank,
            ..WorkerFacts::default()
        };
        facts.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            caps.to_owned(),
        );
        facts
    };
    let facts0 = make_native("grpc://resize-veto-0:50051", BOOKED, 2, 1, &caps_dp2);
    let worker0 = written_ready(&store, &objects, facts0.clone());
    let worker1 = written_ready(
        &store,
        &objects,
        make_native("grpc://resize-veto-1:50051", BOOKED, 1, 0, &caps_dp1),
    );
    let worker2 = written_ready(
        &store,
        &objects,
        make_native("grpc://resize-veto-2:50051", BOOKED, 1, 0, &caps_dp1),
    );
    let worker3 = written_ready(
        &store,
        &objects,
        make_native("grpc://resize-veto-3:50051", BOOKED, 1, 0, &caps_dp1),
    );
    // Unrelated model pool to prove single-worker resize does not invalidate other models' totals.
    let other0 = written_ready(
        &store,
        &objects,
        make_native("grpc://other-0:50051", "other-model", 1, 0, &caps_other),
    );
    let other1 = written_ready(
        &store,
        &objects,
        make_native("grpc://other-1:50051", "other-model", 1, 0, &caps_other),
    );
    let other2 = written_ready(
        &store,
        &objects,
        make_native("grpc://other-2:50051", "other-model", 1, 0, &caps_other),
    );
    MemoryStore::set_term(&store, 1);

    let other_gateway = GatewayId(GATEWAY.0 + 1);
    let now = Instant::now();
    store.gateway_veto(GATEWAY, worker0, Some(now + Duration::from_secs(60)));
    store.gateway_veto(other_gateway, other0, Some(now + Duration::from_secs(60)));
    let _hand = open(&store, GATEWAY);
    let _other_hand = open(&store, other_gateway);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());

    let mut frame = frame_for(BOOKED, 1, 1);
    let facts = frame.facts.as_mut().expect("facts");
    facts.attempt = 1;
    facts.tried = vec![worker1.0];
    frame.demands = Some(proto::Demands {
        native_realtime: true,
        ..proto::Demands::default()
    });
    let request = Checked::new(frame).expect("valid native retry frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);

    let ord_req = Checked::new(frame_for(BOOKED, 2, 2)).expect("ordinary frame");
    let ord_taken = taken_at(&ord_req, GATEWAY, (now, now), None);

    let mut other_frame = frame_for("other-model", 3, 3);
    let other_facts = other_frame.facts.as_mut().expect("facts");
    other_facts.attempt = 1;
    other_facts.tried = vec![other1.0];
    other_frame.demands = Some(proto::Demands {
        native_realtime: true,
        ..proto::Demands::default()
    });
    let other_req = Checked::new(other_frame).expect("other native retry frame");
    let other_taken = taken_at(&other_req, other_gateway, (now, now), None);

    // Warm both whole-run join caches before resizing worker0.
    let stale_world = store.snapshot();
    let warm_pick = decide(
        &store,
        &stale_world,
        &objects,
        &taken,
        &mut frames,
        &loads,
        &own,
    )
    .expect("warm decides")
    .0
    .pick()
    .expect("warm pick")
    .targets
    .first()
    .expect("target")
    .id;
    assert!(warm_pick == worker2 || warm_pick == worker3);
    let warm_other = decide(
        &store,
        &stale_world,
        &objects,
        &other_taken,
        &mut frames,
        &loads,
        &own,
    )
    .expect("warm other decides")
    .0
    .pick()
    .expect("warm other pick")
    .targets
    .first()
    .expect("target")
    .id;
    assert_eq!(warm_other, other2);

    // Resize worker0 in place from rank 1 to rank 0.
    let mut resized = WorkerFacts {
        dp_size: 1,
        dp_rank: 0,
        ..facts0
    };
    resized
        .labels
        .insert(REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(), caps_dp1);
    let change = objects.upsert(&store, resized, Registrant::Control);
    assert_eq!(change, Some(MembershipChange::Resized { id: worker0 }));
    assert_eq!(objects.last_resized_worker(), worker0.0);

    // A same-rank standby relabel of a store-only worker (absent from `objects`) must not
    // overwrite `last_resized_worker` when `store.rank_epoch()` does not advance.
    let store_only_facts = make_native("grpc://store-only:50051", "store-only", 1, 0, &caps_other);
    let store_only_id = match store.upsert(store_only_facts) {
        MembershipChange::Registered { id } => id,
        other => panic!("expected store-only registration, got {other:?}"),
    };
    let mut relabel_row = store.row(store_only_id).expect("store-only row");
    relabel_row.revision += 1;
    let rank_epoch_before = store.rank_epoch();
    let next_epoch = store.epoch() + 1;
    let followed = objects.follow_at(
        &store,
        Position {
            term: 1,
            seq: next_epoch,
        },
        next_epoch,
        MembershipChange::Relabelled { id: store_only_id },
        Some(relabel_row),
    );
    assert!(followed);
    assert_eq!(store.rank_epoch(), rank_epoch_before);
    assert_eq!(
        objects.last_resized_worker(),
        worker0.0,
        "same-rank relabel must not overwrite last_resized_worker"
    );

    // Ordinary requests and retries holding the stale world must never trigger taken_of_members.
    TAKEN_OF_MEMBERS_CALLS.with(|n| n.set(0));
    INLINE_VETO_DIGEST_CALLS.with(|n| n.set(0));
    let _ = decide(
        &store,
        &stale_world,
        &objects,
        &ord_taken,
        &mut frames,
        &loads,
        &own,
    )
    .expect("ordinary stale world decides");
    assert_eq!(
        TAKEN_OF_MEMBERS_CALLS.with(Cell::get),
        0,
        "rank-only resize must not trigger membership scans for ordinary requests"
    );
    assert_eq!(INLINE_VETO_DIGEST_CALLS.with(Cell::get), 0);

    // Unrelated model keeps using cached ExpiryTotals even while holding stale_world.
    INLINE_VETO_DIGEST_CALLS.with(|n| n.set(0));
    let other_pick = decide(
        &store,
        &stale_world,
        &objects,
        &other_taken,
        &mut frames,
        &loads,
        &own,
    )
    .expect("other model stale world decides")
    .0
    .pick()
    .expect("other pick")
    .targets
    .first()
    .expect("target")
    .id;
    assert_eq!(other_pick, other2);
    assert_eq!(TAKEN_OF_MEMBERS_CALLS.with(Cell::get), 0);
    assert_eq!(
        INLINE_VETO_DIGEST_CALLS.with(Cell::get),
        0,
        "unrelated model must keep using cached ExpiryTotals without inline recomputation"
    );

    // Affected model holding stale_world computes inline digest without taken_of_members.
    INLINE_VETO_DIGEST_CALLS.with(|n| n.set(0));
    let stale_pick = decide(
        &store,
        &stale_world,
        &objects,
        &taken,
        &mut frames,
        &loads,
        &own,
    )
    .expect("stale world decides")
    .0
    .pick()
    .expect("stale pick")
    .targets
    .first()
    .expect("target")
    .id;
    assert!(stale_pick == worker2 || stale_pick == worker3);
    assert_eq!(TAKEN_OF_MEMBERS_CALLS.with(Cell::get), 0);
    assert_eq!(
        INLINE_VETO_DIGEST_CALLS.with(Cell::get),
        1,
        "affected model holding stale_world must recompute inline digest"
    );

    // Fresh worlds while worker0 still holds rank 0 carry the rekeyed ExpiryTotals and match a
    // renewed veto without splitting the survivor rotation.
    let pick_fresh = |frames: &mut FrameBuffers| {
        store.deciding(|world| {
            decide(&store, world, &objects, &taken, frames, &loads, &own)
                .expect("fresh decides")
                .0
                .pick()
                .expect("fresh pick")
                .targets
                .first()
                .expect("target")
                .id
        })
    };
    let first = pick_fresh(&mut frames);
    assert!(first == worker2 || first == worker3);
    store.gateway_veto(GATEWAY, worker0, Some(now + Duration::from_secs(120)));
    let second = pick_fresh(&mut frames);
    assert_ne!(
        second, first,
        "renewing the resized worker's veto must continue the same survivor rotation"
    );
    assert!(second == worker2 || second == worker3);

    // An out-of-band store-only resize followed by a same-rank holder relabel of that worker
    // publishes `oob_id` from the store, and a subsequent held resize of `worker0` publishes
    // `worker0` so snapshots taken after the store-only resize keep unrelated models' cached totals.
    let oob_facts = make_native(
        "grpc://store-only-b:50051",
        "store-only-b",
        1,
        0,
        &caps_other,
    );
    let oob_id = match store.upsert(oob_facts.clone()) {
        MembershipChange::Registered { id } => id,
        other => panic!("expected store-only-b registration, got {other:?}"),
    };
    let mut oob_resized = oob_facts;
    oob_resized.dp_size = 2;
    oob_resized.dp_rank = 1;
    oob_resized.labels.insert(
        REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
        make_caps("store-only-b", 2),
    );
    assert_eq!(
        store.upsert(oob_resized),
        MembershipChange::Resized { id: oob_id }
    );
    let after_oob_world = store.snapshot();
    // Held resize of worker0 while objects was behind store.rank_epoch() still attributes
    // the epoch delta from `after_oob_world` solely to `worker0`.
    let mut resized_again = make_native("grpc://resize-veto-0:50051", BOOKED, 2, 1, &caps_dp2);
    resized_again.incarnation = 1;
    assert_eq!(
        objects.upsert(&store, resized_again, Registrant::Control),
        Some(MembershipChange::Resized { id: worker0 })
    );
    assert_eq!(
        objects.last_resized_worker(),
        worker0.0,
        "held resize after a store-only resize must publish the newly resized worker id"
    );
    INLINE_VETO_DIGEST_CALLS.with(|n| n.set(0));
    let after_oob_other = decide(
        &store,
        &after_oob_world,
        &objects,
        &other_taken,
        &mut frames,
        &loads,
        &own,
    )
    .expect("other model after-oob stale world decides")
    .0
    .pick()
    .expect("other pick")
    .targets
    .first()
    .expect("target")
    .id;
    assert_eq!(after_oob_other, other2);
    assert_eq!(
        INLINE_VETO_DIGEST_CALLS.with(Cell::get),
        0,
        "snapshot taken after store-only resize must keep unrelated models' cached ExpiryTotals"
    );

    // A second store-only resize followed by a same-rank holder relabel syncs `oob_id`.
    let mut oob_resized_back = make_native(
        "grpc://store-only-b:50051",
        "store-only-b",
        1,
        0,
        &caps_other,
    );
    oob_resized_back.incarnation = 1;
    assert_eq!(
        store.upsert(oob_resized_back),
        MembershipChange::Resized { id: oob_id }
    );
    let mut relabel_after_oob = store.row(oob_id).expect("resized store-only-b row");
    relabel_after_oob.revision += 1;
    let oob_epoch = store.epoch() + 1;
    assert!(objects.follow_at(
        &store,
        Position {
            term: 1,
            seq: oob_epoch,
        },
        oob_epoch,
        MembershipChange::Relabelled { id: oob_id },
        Some(relabel_after_oob),
    ));
    assert_eq!(
        objects.last_resized_worker(),
        oob_id.0,
        "same-rank relabel after an out-of-band store resize must sync store.last_resized_worker"
    );
}
