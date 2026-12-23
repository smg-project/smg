mod admission;
mod ahead;
#[cfg(feature = "follower")]
mod asked;
mod bare;
mod binding_labels;
mod by_answer;
mod drawn;
mod encode;
mod first_ask;
mod followed_pin;
mod issued;
mod kept_names;
mod key_first;
mod key_read;
mod lent_ring;
mod lent_ring_canary;
mod lent_ring_shadows;
mod no_hash_cell;
mod noted_read;
mod overriding;
mod pair;
mod prompt_entry;
mod refusal;
mod request;
mod request_match;
mod ring_owner;
mod ruled_figures;
mod ruled_ring;
mod ruled_sticky;
mod target;
mod unleased;

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeSet, HashMap},
    fmt, ptr,
    sync::{
        atomic::{self, AtomicU32},
        OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

use http::{HeaderMap, HeaderName, HeaderValue};
use openai_protocol::worker::WorkerStatus;
use parking_lot::Mutex;
use smg_worker::{
    load::state::{one_rank_load, TestFeed},
    test_support::ready_worker,
};
use tokio::time::sleep;

use super::{
    single::{ask, charged_ahead, owing},
    *,
};
use crate::{
    document::spec::{
        Assignment, BoundedLoadParams, ConsistentHashParams, DecodePick, FilterSpec, KeySourceSpec,
        Needs, OverloadSpec, PolicySpec, Recovery, RoutingKeySpec, ScoreStage, SessionsSpec,
        ShadowSpec, MANUAL_SESSION_HEADER,
    },
    engine::{
        decision::{
            Queue, Shed, Target, Targets, Trace, ADMISSION, ADMISSION_CLOSED, ADMISSION_LIMIT,
            BINDING, PROFILE_OVERRIDE, TARGET_WORKER,
        },
        decision_engine::{Decided, DecisionEngine},
        demands::Demands,
        framework::{EncodeItems, Filter, Picker, Place, PoolWord, Scorer, TieBand, DRAW_FROM},
        in_process::{
            lists::PublishedList,
            made::Places,
            request::{HeaderRead, Prompt, PromptEntry, RuleCell, WorkerRule},
            single::tests::{keyed_cache_aware, ruled_ahead},
            unplaced::Declined,
            LendsLists,
        },
        prompt_hashes::HashSeeds,
        records::worker_id,
        view::{fingerprint, Candidate, FixedFacts, HashKind, MediaCounts, WireModes},
        CacheIndex, CacheIndexes, EncodeLists, PairAdmission, PairLists, PartnerClasses,
    },
    policies::{
        consistent_hashing::{tests::InOrder as Lent, Head},
        prefix_hash::HeadRule,
    },
    stages::{pickers::push_drawn, registry::StageRegistry, Lifecycle},
    tracking::lease::{EventSet, Lease, Outcome, Side},
};

const MODEL: &str = "model-a";

fn engine_of(document: &PolicySpec) -> InProcess {
    InProcess::new(AppliedSpec::validate(document).expect("the document validates"))
}

fn hosted(engine: InProcess) -> &'static InProcess {
    Box::leak(Box::new(engine))
}

/// Events in order. Dispatch records the actual target. Other events record the booked worker.
type Heard = Arc<Mutex<Vec<(String, WorkerId)>>>;

type Budgets = Arc<Mutex<Vec<u32>>>;

#[derive(Debug)]
struct InOrder {
    heard: Heard,
    budgets: Budgets,
    panics: bool,
}

impl Lifecycle for InOrder {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        let heard = format!("issued at {}", lease.target_index);
        self.heard.lock().push((heard, lease.booked));
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        let heard = format!("dispatched at {}", lease.target_index);
        self.heard.lock().push((heard, target.id));
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        let heard = format!("completed {:?}", outcome.class);
        self.heard.lock().push((heard, lease.booked));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        let heard = format!("released {reason:?}");
        self.heard.lock().push((heard, lease.booked));
    }
}

impl Picker for InOrder {
    fn name(&self) -> &'static str {
        "in-order"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        assert!(!self.panics, "this picker panics");
        self.budgets.lock().push(facts.budget_micros);
        push_drawn(candidates, kept, out);
    }
}

fn in_order(panics: bool) -> (&'static InProcess, Heard) {
    let (engine, heard, _) = in_order_budgets(panics);
    (engine, heard)
}

fn in_order_budgets(panics: bool) -> (&'static InProcess, Heard, Budgets) {
    in_order_edited(panics, |_| {})
}

/// Remove `healthy` before `edit` so unready workers can reach the picker.
fn in_order_edited(
    panics: bool,
    edit: impl FnOnce(&mut PolicySpec),
) -> (&'static InProcess, Heard, Budgets) {
    let (heard, budgets) = (Heard::default(), Budgets::default());
    let (kept, told) = (Arc::clone(&heard), Arc::clone(&budgets));
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("in-order", move || {
        Box::new(InOrder {
            heard: Arc::clone(&kept),
            budgets: Arc::clone(&told),
            panics,
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    let profile = profile.expect("the preset's profile");
    profile.pick = "in-order".into();
    profile
        .filter
        .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    edit(&mut document);
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (hosted(engine), heard, budgets)
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn pair_of<'a>(members: &'a PublishedList, classes: &'a PartnerClasses) -> PairLists<'a> {
    PairLists {
        prefill: members.lent(),
        decode: members.lent(),
        classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    }
}

fn three_of(pair: PairLists<'_>) -> WorkerLists<'_> {
    WorkerLists::Encode(EncodeLists {
        pair,
        encoders: pair.prefill,
        encoders_places: None,
        encoders_stalled: &[],
        encoders_held: &[],
        facts: &[],
        prefill_classes: &[],
        prepared_input: false,
    })
}

fn preset(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    engine_of(&document)
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..workers)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect()
}

#[derive(Debug, Default)]
struct Shares {
    plain: [[u32; 3]; 2],
    ruled: [[u32; 3]; 2],
}

impl Shares {
    fn of(rounds: usize, plain: usize, mut place: impl FnMut(bool) -> [usize; 2]) -> Self {
        let mut shares = Self::default();
        for _ in 0..rounds {
            for turn in 0..=plain {
                let ruled = turn == plain;
                let at = place(ruled);
                let kind = if ruled {
                    &mut shares.ruled
                } else {
                    &mut shares.plain
                };
                kind[0][at[0]] += 1;
                kind[1][at[1]] += 1;
            }
        }
        shares
    }
}

fn holds_the_turn_among_the_rules_workers(
    case: &str,
    list: usize,
    refused: usize,
    mut placed: impl FnMut() -> [usize; 2],
) {
    let six: Vec<[usize; 2]> = (0..6).map(|_| placed()).collect();
    let narrowed: Vec<usize> = six.iter().map(|at| at[list]).collect();
    let (one, other) = (narrowed[0], narrowed[1]);
    assert!(
        one != refused && other != refused && one != other,
        "{case}: {six:?}"
    );
    let about = [one, other, one, other, one, other];
    assert_eq!(narrowed, about, "{case}");
    let whole: Vec<usize> = six.iter().map(|at| at[1 - list]).collect();
    let in_turn: Vec<usize> = (0..6).map(|turn| (whole[0] + turn) % 3).collect();
    assert_eq!(whole, in_turn, "{case}: the other list");
    let mut shares = [[0; 3]; 2];
    for _ in 0..600 {
        let at = placed();
        shares[0][at[0]] += 1;
        shares[1][at[1]] += 1;
    }
    let mut even = [[200; 3]; 2];
    even[list] = [300; 3];
    even[list][refused] = 0;
    assert_eq!(shares, even, "{case}");
}

fn holds_no_turn_of_the_narrowed_list(
    case: &str,
    list: usize,
    refused: usize,
    placed: impl FnMut(bool) -> [usize; 2],
) {
    let shares = Shares::of(600, 2, placed);
    let no_rule = "the requests with no rule";
    assert_eq!(shares.plain[list], [400; 3], "{case}: {no_rule}");
    let mut even = [300; 3];
    even[refused] = 0;
    assert_eq!(shares.ruled[list], even, "{case}: the ruled ones");
    let whole = 1 - list;
    let third = shares.ruled[whole].iter().position(|&taken| taken == 600);
    let third = third.expect("the ruled ones take one worker of the other list");
    let mut two = [600; 3];
    two[third] = 0;
    assert_eq!(shares.plain[whole], two, "{case}: the other list");
}

fn trip(worker: &Arc<dyn Worker>) {
    for _ in 0..64 {
        if !worker.circuit_breaker_can_execute() {
            break;
        }
        worker.record_circuit_breaker_outcome(false);
    }
    assert!(worker.routing_state().healthy && !ready(worker.as_ref()));
}

/// The last pass on this thread leaves passing indices in list order. Each pass clears `PASSED`
/// first, so the sentinel distinguishes no pass (`None`) from an empty pass.
fn passed_by<T>(asked: impl FnOnce() -> T) -> (Option<Vec<u32>>, T) {
    use crate::engine::in_process::PASSED;
    const NO_PLACE: u32 = u32::MAX;
    PASSED.set(vec![NO_PLACE]);
    let answer = asked();
    let kept = PASSED.take();
    ((kept != [NO_PLACE]).then_some(kept), answer)
}

fn keyed() -> InProcess {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let header = |name: &str, client| KeySourceSpec {
        header: Some(name.to_owned()),
        client,
        ..KeySourceSpec::default()
    };
    let rid = KeySourceSpec {
        rid: true,
        ..KeySourceSpec::default()
    };
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![
            header("x-conversation", false),
            rid,
            header("x-client", true),
        ],
        strip_lineage: false,
    });
    engine_of(&document)
}

#[test]
fn a_decision_that_placed_nothing_says_why() {
    assert!(picked(&Decision::Pick(Pick::default())).is_ok());
    for side in [None, Some(PairSide::Prefill), Some(PairSide::Decode)] {
        let shed = Shed {
            reason: ShedReason::Saturated,
            emptied_by: "has-capacity",
            retry_after_secs: 7,
            wait_allowed: false,
            amount: None,
            side,
            trace: Trace::default(),
        };
        let said = Unplaced::Shed {
            reason: ShedReason::Saturated,
            emptied_by: "has-capacity",
            retry_after_secs: 7,
            side,
        };
        assert_eq!(picked(&Decision::Shed(shed)).err(), Some(said));
    }
    assert_eq!(size_of::<Unplaced>(), 24);
    let queue = Queue {
        ticket: 1,
        max_wait_micros: 9,
        trace: Trace::default(),
    };
    assert_eq!(
        picked(&Decision::Queue(queue)).err(),
        Some(Unplaced::Queued)
    );
    let held = Ticket {
        id: 1,
        max_wait_micros: 9,
    };
    assert_eq!(
        picked_own(&Decision::Queue(queue)).err(),
        Some(Unplaced::Held(held))
    );
    assert!(picked_own(&Decision::Pick(Pick::default())).is_ok());
}

#[test]
fn a_plain_request_is_placed_on_the_worker_at_its_place() {
    let engine = hosted(preset("round_robin"));
    let alone = matches!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::Alone(_)
    );
    assert!(alone, "one pick decides the place");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [("x-conversation", "talk-7")];
    let request = PlaceRequest {
        headers: &headers,
        request_id: Some("request-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut turns = [0_u32; 4];
    for _ in 0..8 {
        let placement = engine.place(&request).expect("a placement");
        let at = list
            .iter()
            .position(|worker| Arc::ptr_eq(worker, &placement.worker));
        turns[at.expect("a worker of the list")] += 1;
        assert!(!placement.owes_events() && placement.decode.is_none());
        assert_eq!(
            (placement.profile, placement.routing_key),
            ("round_robin", None)
        );
    }
    assert_eq!(turns, [2; 4], "every worker takes its turn");

    list[1].set_status(WorkerStatus::NotReady);
    for turn in 0..8 {
        let placement = engine.place(&request).expect("a placement");
        assert!(!Arc::ptr_eq(&placement.worker, &list[1]), "turn {turn}");
    }
}

/// The spare sorts first so the bound profile has index 1.
fn spared(name: &str) -> &'static InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    let spare = document.profiles[name].clone();
    document.profiles.insert("a_spare".to_owned(), spare);
    hosted(engine_of(&document))
}

fn placed(engine: &'static InProcess) -> Placement<'static> {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    engine.place(&request).expect("a placement").kept()
}

#[test]
fn a_placement_names_the_profile_that_picked_by_its_label() {
    let alone_at = |engine: &InProcess| match engine.spec().place_for(MODEL, Phase::Single) {
        Place::Alone(profile) => Some(profile.0),
        _ => None,
    };
    let (turns, again) = (spared("round_robin"), spared("round_robin"));
    let (passes, draws) = (spared("passthrough"), spared("power_of_two"));
    let at = [alone_at(turns), alone_at(passes), alone_at(draws)];
    assert_eq!(at, [Some(1), Some(1), None]);

    let first = placed(turns);
    assert_eq!(first.profile, "round_robin");
    let same = ptr::eq(first.profile, placed(again).profile);
    assert!(same, "one string a name");
    assert_eq!(placed(passes).profile, "passthrough");
    assert_eq!(placed(draws).profile, "power_of_two");
}

#[test]
fn a_placement_states_what_its_pick_states_of_the_worker_taken() {
    use crate::engine::decision::{Overlap, OverlapSource};

    let engine = hosted(InProcess::new(keyed_cache_aware(1)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let prompt = Prompt {
        tokens: Some(&tokens),
        ..Prompt::NONE
    };
    let mut request = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let first = engine.place(&request).expect("a placement");
    let of = first.overlap.of;
    assert_ne!(of, 0, "a miss is stated of the request's blocks");
    let miss = Overlap {
        of,
        ..Overlap::NONE
    };
    assert_eq!(first.overlap, miss);

    let again = engine.place(&request).expect("a placement");
    let held = Overlap {
        blocks: of,
        source: OverlapSource::Predictor,
        ..miss
    };
    assert_eq!((again.id(), again.overlap), (first.id(), held));
    assert_eq!(again.kept().overlap, held, "a kept placement states it too");

    // These stages order by row, so the rule sees the list before the decision. Reject the holder
    // only at the pick. Its overlap describes just the first target and cannot follow a veto.
    let holder = first.id();
    let asked = Cell::new(0);
    let turns = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        asked.get() <= 4 || worker_id(worker) != holder
    };
    request.admits = Some(&turns);
    let moved = engine.place(&request).expect("a placement");
    assert_ne!(moved.id(), holder);
    assert_eq!(asked.get(), 6, "the list, the first target, the next");
    assert_eq!(moved.overlap, Overlap::NONE);
    let behind = moved.id();
    drop(moved);

    // Exclude the holder before scoring so the previous fallback comes first. The sent-prefix
    // record credits that worker with the entire prompt.
    asked.set(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != holder
    };
    request.admits = Some(&admits);
    let among = engine.place(&request).expect("a placement");
    assert_eq!(asked.get(), 5, "the list, then the pick");
    assert_eq!((among.id(), among.overlap), (behind, held));

    request.admits = None;
    let plain = hosted(preset("round_robin"));
    let placed = plain.place(&request).expect("a placement");
    assert_eq!(placed.overlap, Overlap::NONE);
}

#[test]
fn a_trace_names_its_best_rows_for_whoever_can_read_them() {
    let list = pool(DRAW_FROM);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest {
        explain_id: Some("host-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let kept =
        |engine: &'static InProcess| format!("{:?}", engine.place(&request).expect("a placement"));
    let handed = |engine: &'static InProcess| {
        let handed = engine.decide_at(&Made::new(engine, &request, &[]), Instant::now);
        let handed = handed
            .ok()
            .and_then(Decided::whole)
            .expect("a whole decision");
        handed.0.decision.pick().expect("a pick").trace.top_len
    };
    let scores = hosted(preset("least_load"));
    assert!(!kept(scores).contains("top_len"), "no decision is kept");
    assert_eq!(handed(scores), 3, "a caller reads them");
    let draws = hosted(preset("power_of_two"));
    assert!(!kept(draws).contains("top_len"), "no decision is kept");
    let again = PlaceRequest {
        attempt: 1,
        explain_id: Some("host-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let again = format!("{:?}", draws.place(&again).expect("a placement"));
    assert!(!again.contains("top_len"), "nor of a request the call made");
    let shadowed = |name: &str| {
        let mut document = PolicySpec::preset(name).expect("a built-in preset");
        let twin = document.profiles.values().next().cloned();
        document
            .profiles
            .insert("twin".into(), twin.expect("the preset's profile"));
        document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
        document.generation = 1;
        hosted(engine_of(&document))
    };
    let scored = shadowed("least_load");
    assert!(kept(scored).contains("top_len: 0"), "nobody reads them");
    assert_eq!(handed(scored), 3, "a caller reads them behind it");
    let drawn = shadowed("power_of_two");
    assert!(kept(drawn).contains("top_len: 0"), "nor behind a draw");
    // `bucket` listens for issue events but picks alone by default. Add scoring to produce rows.
    let mut document = PolicySpec::preset("bucket").expect("a built-in preset");
    let profile = document.profiles.get_mut("bucket");
    let profile = profile.expect("the preset's profile");
    profile.score.push("least-load".into());
    document.generation = 1;
    let books = hosted(engine_of(&document));
    assert!(kept(books).contains("top_len: 3"), "a stage is handed them");
    let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
    document.generation = 1;
    document.explain.sample = 1;
    let sampled = hosted(engine_of(&document));
    assert!(
        kept(sampled).contains("top_len: 3"),
        "a sample is kept of them"
    );
    let record = sampled.explained(b"host-1").expect("the decision is kept");
    let pick = record.decision.pick().expect("a pick");
    assert_eq!(pick.trace.top_len, 3, "the record names them");
}

/// `place` callers must omit worker ids. Retries identify tried workers by address fingerprint.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "states no worker id of its own")]
fn a_caller_that_states_worker_ids_is_told_in_a_debug_build() {
    let engine = hosted(preset("round_robin"));
    let list = pool(2);
    let mut stated = 6;
    let members = PublishedList::with_facts(Arc::clone(&list), |_| {
        stated += 1;
        FixedFacts {
            id: Some(WorkerId(stated)),
            ..FixedFacts::default()
        }
    });
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let _ = engine.place(&request);
}

#[tokio::test(start_paused = true)]
async fn a_decision_reads_the_load_snapshot_the_engines_task_keeps() {
    let engine = hosted(preset("least_load"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let reports: HashMap<_, _> = (0..4)
        .map(|at| {
            let queued = if at == 2 { 0 } else { 90_000 };
            let url = format!("http://worker-{at}:8000");
            (url, one_rank_load(queued, 0.1, 1_000.0))
        })
        .collect();
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(&reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    sleep(Duration::from_millis(1)).await;
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for turn in 0..16 {
        let placement = engine.place(&request).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[2]), "turn {turn}");
    }
    task.abort();
}

fn given_up(first: WorkerId) -> [(String, WorkerId); 2] {
    [
        ("issued at 0".to_owned(), first),
        ("released CommitFailed".to_owned(), first),
    ]
}

#[test]
fn a_request_with_no_worker_is_answered_why() {
    let engine = hosted(preset("round_robin"));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let shed = |reason, emptied_by| {
        Some(Unplaced::Shed {
            reason,
            emptied_by,
            retry_after_secs: 1,
            side: None,
        })
    };
    let none = PlaceRequest::of(MODEL, WorkerLists::None);
    assert_eq!(
        engine.place(&none).err(),
        shed(ShedReason::NoEndpoints, "none")
    );
    let demands = Demands {
        vision: true,
        ..Demands::default()
    };
    let demanding = PlaceRequest {
        demands,
        ..PlaceRequest::of(MODEL, lists)
    };
    assert_eq!(
        engine.place(&demanding).err(),
        shed(ShedReason::NoEndpoints, "vision")
    );
    let asked = Cell::new(0);
    let admits = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    let encoding = PlaceRequest {
        encode: Some(EncodeItems::default()),
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, lists)
    };
    assert_eq!(
        engine.place(&encoding).err(),
        shed(ShedReason::PolicyDeclined, "encode-items")
    );
    assert_eq!(asked.get(), 0, "the rule of a declined request");
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let plain = PlaceRequest::of(MODEL, lists);
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = engine.place(&plain).err()
    else {
        panic!("a shed");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "healthy"));

    let (faulty, _) = in_order(true);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    assert_eq!(
        faulty.place(&request).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    assert_eq!(faulty.faults(), 1);
}

#[test]
fn a_decline_is_read_by_its_name_in_one_method() {
    let shed = |reason, emptied_by, side| Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        side,
    };
    let read_for = |reason, emptied_by, side| shed(reason, emptied_by, side).declined();
    let read = |reason, emptied_by| read_for(reason, emptied_by, None);
    let by = |name| Some(Declined::By(name));
    let prefills = Some(PairSide::Prefill);
    let unbound = read(ShedReason::PolicyDeclined, BINDING);
    assert_eq!(unbound, Some(Declined::Unbound));
    let sided = read_for(ShedReason::PolicyDeclined, BINDING, prefills);
    assert_eq!(sided, by("binding"));
    let profile = Some(Declined::Profile);
    assert_eq!(read(ShedReason::PolicyDeclined, PROFILE_OVERRIDE), profile);
    let decodes = Some(PairSide::Decode);
    let sided = read_for(ShedReason::PolicyDeclined, PROFILE_OVERRIDE, decodes);
    assert_eq!(sided, profile);
    assert_eq!(read(ShedReason::NoEndpoints, PROFILE_OVERRIDE), None);
    assert_eq!(read(ShedReason::PolicyDeclined, "a-picker"), by("a-picker"));
    let named = by("target-worker");
    assert_eq!(read(ShedReason::PolicyDeclined, TARGET_WORKER), named);
    assert_eq!(read(ShedReason::NoEndpoints, TARGET_WORKER), named);
    assert_eq!(read(ShedReason::NoEndpoints, BINDING), None);
    assert_eq!(read(ShedReason::Saturated, "overload"), None);
    for typed in [ADMISSION, ADMISSION_CLOSED, ADMISSION_LIMIT] {
        let typed_shed = shed(ShedReason::PolicyDeclined, typed, None);
        assert!(typed_shed.refusal().is_some(), "{typed}");
        assert_eq!(typed_shed.declined(), None, "{typed}");
    }
    assert_eq!(Unplaced::NoWorkers.declined(), None);
    assert_eq!(Unplaced::Queued.declined(), None);
    assert_eq!(Unplaced::PrefillsFull.declined(), None);
    assert_eq!(Unplaced::Refused(DecisionRefused::Faulted).declined(), None);
}

#[test]
fn a_placement_names_the_routing_value_its_document_derived() {
    let engine = hosted(keyed());
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let by_id = PlaceRequest {
        request_id: Some("request-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&by_id).expect("a placement");
    assert_eq!(placement.routing_key, Some("request-1"));
    let again = engine.place(&by_id).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &again.worker));

    let headers = [("x-conversation", "talk-7")];
    let by_header = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&by_header).expect("a placement");
    assert_eq!(placement.routing_key, None);
    let kept: Placement<'static> = placement.kept();
    assert!(kept.routing_key.is_none());
}

#[derive(Debug)]
struct Unasked;

impl LentRing for Unasked {
    fn position(&self, key: &str) -> u64 {
        panic!("the ring was asked where {key} stands");
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        panic!("the ring was asked where the head {head:?} stands");
    }

    fn walk(&self, position: u64, _: &mut dyn FnMut(&str) -> bool) {
        panic!("the ring was walked from {position}");
    }
}

#[derive(Debug)]
struct Headless;

impl LentRing for Headless {
    fn position(&self, key: &str) -> u64 {
        panic!("the ring was asked where {key} stands");
    }

    fn walk(&self, position: u64, _: &mut dyn FnMut(&str) -> bool) {
        panic!("the ring was walked from {position}");
    }
}

fn prefixed_by_id(boundaries: &[u32], rule: Option<SessionsSpec>) -> InProcess {
    let mut document = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    document.view.boundaries = boundaries.to_vec();
    document.view.headers.push("x-smg-routing-key".to_owned());
    let header = KeySourceSpec {
        header: Some("x-smg-routing-key".to_owned()),
        ..KeySourceSpec::default()
    };
    let rid = KeySourceSpec {
        rid: true,
        ..KeySourceSpec::default()
    };
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![header, rid],
        strip_lineage: true,
    });
    document.set_rule(0, rule);
    engine_of(&document)
}

#[derive(Debug)]
struct ByDepth {
    shallowest: String,
    deeper: String,
}

impl LentRing for ByDepth {
    fn position(&self, key: &str) -> u64 {
        panic!("the ring was asked where {key} stands");
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        match head {
            Head::Tokens(ids) => Some(ids.len() as u64),
            Head::Text(_) => None,
        }
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let from_sixteen = position == 16;
        let _ = take(if from_sixteen {
            &self.shallowest
        } else {
            &self.deeper
        });
    }
}

#[derive(Debug)]
struct Scripted(&'static [Option<u64>], AtomicU32);

impl LentRing for Scripted {
    fn position(&self, key: &str) -> u64 {
        panic!("the ring was asked where {key} stands");
    }

    fn head_position(&self, _: Head<'_>) -> Option<u64> {
        let at = self.1.fetch_add(1, atomic::Ordering::Relaxed);
        self.0.get(at as usize).copied().flatten()
    }

    fn walk(&self, position: u64, _: &mut dyn FnMut(&str) -> bool) {
        panic!("the ring was walked from {position}");
    }
}

#[test]
fn a_dispatch_across_a_new_document_settles_its_decisions_claim() {
    let stated = |pair, generation| {
        let mut document = PolicySpec::preset("manual").expect("a built-in preset");
        let mut rule = document.rule(0).cloned().expect("the stock rule");
        rule.assignment = Assignment::MinLoad;
        if pair {
            document = PolicySpec::pair_presets("manual", "manual").expect("the pair presets");
        }
        document.generation = generation;
        document.set_rule(0, Some(rule));
        AppliedSpec::validate(&document).expect("the document validates")
    };
    let members = PublishedList::new(pool(4));
    let decodes = (0..4).map(|at| ready_worker(&format!("http://decode-{at}:8000"), MODEL));
    let decodes = PublishedList::new(decodes.collect());
    let classes = PartnerClasses::number(4, [&[0_u32, 1, 2, 3][..]; 4]);
    let pair = PairLists {
        decode: decodes.lent(),
        ..pair_of(&members, &classes)
    };
    for (lists, sides) in [
        (WorkerLists::Single(members.lent()), &[Side::Single][..]),
        (WorkerLists::Pair(pair), &[Side::Prefill, Side::Decode][..]),
    ] {
        let paired = sides.len() == 2;
        let engine = hosted(InProcess::new(stated(paired, 1)));
        let refused = Cell::new(None);
        let admits = |worker: &dyn Worker| {
            let id = worker_id(worker);
            if refused.get().is_none() && worker.url().contains("decode") == paired {
                refused.set(Some(id));
                let applied = engine.apply(stated(paired, 2));
                applied.expect("a number above the standing one");
            }
            refused.get() != Some(id)
        };
        let headers = [(MANUAL_SESSION_HEADER, "talk-across")];
        let keyed = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, lists)
        };
        let ruled = PlaceRequest {
            admits: Some(&admits),
            made: Default::default(),
            ..keyed
        };
        let mut placement = engine.place(&ruled).expect("a placement");
        for side in sides {
            placement.sent(*side);
        }
        let sent = (placement.id(), placement.decode_id());
        assert!(refused
            .get()
            .is_some_and(|id| id != sent.0 && Some(id) != sent.1));
        let next = engine.place(&keyed).expect("a placement");
        assert_eq!(
            (next.id(), next.decode_id()),
            sent,
            "the pins are the workers the request was sent to"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rescoring_same_snapshot_after_paused_advance_preserves_dispatch_credit() {
    use crate::policies::power_of_two::PowerOfTwoMetric;

    let doc = PolicySpec::power_of_two(PowerOfTwoMetric::ResidentTokens {
        request_tokens: 1_000,
    })
    .expect("resident-work preset");
    let engine = hosted(engine_of(&doc));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let report = |resident: i64| {
        let mut r = one_rank_load(0, 0.1, 1_000.0);
        r.loads[0].num_resident_tokens = Some(resident);
        r
    };
    let reports: HashMap<_, _> = [
        ("http://worker-0:8000".to_owned(), report(100)),
        ("http://worker-1:8000".to_owned(), report(500)),
    ]
    .into_iter()
    .collect();
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    tokio::task::yield_now().await;

    tokio::time::advance(Duration::from_secs(10)).await;
    feed.publish(&reports);
    sleep(Duration::from_millis(1)).await;
    assert!(engine.loads.newest().is_some());

    let tokens = vec![1_u32; 2_000];
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };

    let mut first = engine.place(&request).expect("first placement");
    assert!(Arc::ptr_eq(&first.worker, &list[0]));
    tokio::time::advance(Duration::from_millis(2)).await;
    first.sent(Side::Single);

    let second = engine.place(&request).expect("second placement");
    assert!(
        Arc::ptr_eq(&second.worker, &list[1]),
        "rescoring the older snapshot must preserve worker-0 dispatch credit"
    );

    let prev = Arc::clone(engine.loads.newest().as_ref().expect("snapshot"));
    feed.publish(&reports);
    for _ in 0..8 {
        if engine
            .loads
            .newest()
            .as_ref()
            .is_some_and(|s| !Arc::ptr_eq(s, &prev))
        {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(!Arc::ptr_eq(
        engine.loads.newest().as_ref().expect("snapshot"),
        &prev
    ));

    let mut boundary = engine.place(&request).expect("boundary placement");
    assert!(Arc::ptr_eq(&boundary.worker, &list[0]));
    tokio::time::advance(Duration::from_millis(1)).await;
    boundary.sent(Side::Single);

    let after_boundary = engine.place(&request).expect("after-boundary placement");
    assert!(
        Arc::ptr_eq(&after_boundary.worker, &list[1]),
        "dispatch after paused advance must outlive a snapshot stamped at decision time"
    );

    tokio::time::advance(Duration::from_millis(1)).await;
    feed.publish(&reports);
    sleep(Duration::from_millis(1)).await;
    let released = engine.place(&request).expect("released placement");
    assert!(
        Arc::ptr_eq(&released.worker, &list[0]),
        "a newer report must release the earlier dispatch credit"
    );
    task.abort();

    #[derive(Debug)]
    struct DispatchLag(Arc<Mutex<Vec<(Side, u32)>>>);

    impl Lifecycle for DispatchLag {
        fn hears(&self) -> EventSet {
            EventSet::NONE.with(crate::tracking::EventKind::Dispatched)
        }

        fn on_dispatched(&self, _: &Lease, _: &Target, side: Side, since_decision_micros: u32) {
            self.0.lock().push((side, since_decision_micros));
        }
    }

    impl Picker for DispatchLag {
        fn name(&self) -> &'static str {
            "dispatch-lag"
        }

        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            push_drawn(candidates, kept, out);
        }
    }

    let lags = Arc::new(Mutex::new(Vec::new()));
    let kept_lags = Arc::clone(&lags);
    let mut stages = StageRegistry::builtin();
    stages
        .picker("dispatch-lag", move || {
            Box::new(DispatchLag(Arc::clone(&kept_lags)))
        })
        .expect("free picker name");
    let mut pair_doc = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair preset");
    pair_doc
        .profiles
        .values_mut()
        .next()
        .expect("pair profile")
        .pick = "dispatch-lag".into();
    let pair_spec = AppliedSpec::validate_in(&pair_doc, &stages, &[]).expect("pair spec");
    let pair_engine = hosted(InProcess::new(pair_spec));
    let decodes = PublishedList::new(
        (0..2)
            .map(|at| ready_worker(&format!("http://decode-{at}:8000"), MODEL))
            .collect(),
    );
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..]; 2]);
    let pair_lists = PairLists {
        decode: decodes.lent(),
        ..pair_of(&members, &classes)
    };
    let pair_req = PlaceRequest::of(MODEL, WorkerLists::Pair(pair_lists));
    let mut placed_pair = pair_engine.place(&pair_req).expect("pair placement");
    tokio::time::advance(Duration::from_millis(2)).await;
    placed_pair.sent(Side::Prefill);
    tokio::time::advance(Duration::from_millis(3)).await;
    placed_pair.sent(Side::Decode);
    assert_eq!(
        lags.lock().as_slice(),
        &[(Side::Prefill, 2_000), (Side::Decode, 5_000)]
    );

    let ll_engine = hosted(preset("least_load"));
    let ll_reports: HashMap<_, _> = [
        (
            "http://worker-0:8000".to_owned(),
            one_rank_load(0, 0.1, 1_000.0),
        ),
        (
            "http://worker-1:8000".to_owned(),
            one_rank_load(500, 0.1, 1_000.0),
        ),
    ]
    .into_iter()
    .collect();
    let mut ll_channel = None;
    let ll_feed = TestFeed::attached_to(|loads| ll_channel = loads);
    ll_feed.publish(&ll_reports);
    ll_engine.set_loads(ll_channel.expect("least-load feed"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let ll_task = tokio::spawn(ll_engine.run());
    for _ in 0..8 {
        if ll_engine.loads.newest().is_some() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(ll_engine.loads.newest().is_some());
    let mut ll_first = ll_engine.place(&request).expect("least-load placement");
    assert!(Arc::ptr_eq(&ll_first.worker, &list[0]));
    tokio::time::advance(Duration::from_millis(1)).await;
    ll_first.sent(Side::Single);
    let ll_second = ll_engine
        .place(&request)
        .expect("least-load rescore placement");
    assert!(
        Arc::ptr_eq(&ll_second.worker, &list[1]),
        "unleased send_said dispatch credit must survive rescoring the same snapshot"
    );
    ll_task.abort();
}

#[test]
fn in_process_place_and_sent_do_not_panic_outside_tokio_runtime() {
    use crate::policies::power_of_two::PowerOfTwoMetric;

    thread::spawn(|| {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .expect("paused runtime");
        rt.block_on(async {
            tokio::time::advance(Duration::from_secs(10)).await;
        });
    })
    .join()
    .expect("paused thread");

    let doc = PolicySpec::power_of_two(PowerOfTwoMetric::ResidentTokens {
        request_tokens: 1_000,
    })
    .expect("resident-work preset");
    let engine = hosted(engine_of(&doc));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut placement = engine.place(&request).expect("sync placement");
    placement.sent(Side::Single);
    placement.ended(
        Side::Single,
        Outcome::reported(200, crate::tracking::TransportClass::Ok),
    );

    let ll_engine = hosted(preset("least_load"));
    let mut unleased = ll_engine.place(&request).expect("sync unleased placement");
    unleased.sent(Side::Single);
    unleased.ended(
        Side::Single,
        Outcome::reported(200, crate::tracking::TransportClass::Ok),
    );
}
