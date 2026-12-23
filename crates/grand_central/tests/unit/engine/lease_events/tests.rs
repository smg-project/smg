use std::{
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::Instant,
};

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::{holding, released_pools, DECODE_POOL, FIRST_POOL};
use crate::{
    document::spec::{AppliedSpec, Assignment, PolicySpec, ProfileNames, RulePlaced},
    engine::{
        decision::{Decision, Overlap, OverlapSource, Pick, PlacedBy, Target, Targets},
        decision_engine::{Request, RequestMaker},
        framework::{Picker, TieBand},
        in_process::{lists::PublishedList, InProcess, LendsLists, WorkerLists},
        view::{Candidate, Constraints, Identity, RequestFacts},
    },
    policies::{power_of_two::PowerOfTwoMetric, random::Random},
    stages::{registry::StageRegistry, Lifecycle},
    store::GatewayId,
    tracking::{
        lease::{EventSet, Lease, Outcome, ReleaseReason, Side, TransportClass},
        DecisionGuard,
    },
};

const MODEL: &str = "model-a";
const EVERY: [u32; 3] = [0, 1, 2];

#[derive(Debug, Default)]
struct Heard {
    issued: AtomicU32,
    dispatched: AtomicU32,
}

impl Heard {
    fn words(&self) -> (u32, u32) {
        let read = |word: &AtomicU32| word.load(Ordering::Relaxed);
        (read(&self.issued), read(&self.dispatched))
    }
}

#[derive(Debug)]
struct Hears(Arc<Heard>);

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        self.0.issued.fetch_add(1, Ordering::Relaxed);
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        self.0.dispatched.fetch_add(1, Ordering::Relaxed);
    }
}

impl Picker for Hears {
    fn name(&self) -> &'static str {
        "hears"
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
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

fn ruled(stock: PolicySpec, assignment: Assignment, kept: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    let name = stock.profiles.keys().next().expect("a profile").clone();
    document.profiles = stock.profiles;
    document.bindings[0].profile = Some(ProfileNames::One(name));
    let rule = document.rule_mut(0).expect("the stock rule");
    rule.assignment = assignment;
    rule.inflight_cap = 2;
    rule.rule_placed = kept;
    document.generation = 1;
    document
}

fn hearing(assignment: Assignment, kept: RulePlaced, heard: &Arc<Heard>) -> InProcess {
    let mut stages = StageRegistry::builtin();
    let counted = Arc::clone(heard);
    let added = stages.picker("hears", move || Box::new(Hears(Arc::clone(&counted))));
    added.expect("a free name");
    let random = PolicySpec::preset("random").expect("a built-in preset");
    let mut document = ruled(random, assignment, kept);
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "hears".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    InProcess::new(spec.expect("the stages hold the picker"))
}

struct Asks<'a> {
    request: Request<'a>,
    members: &'a PublishedList,
}

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.members.lent())
    }
}

type Held<'e> = Vec<DecisionGuard<&'e InProcess>>;

/// Even a constraint listing every place forces the full decision path.
fn sent<'e>(
    engine: &'e InProcess,
    list: &[Arc<dyn Worker>],
    members: &PublishedList,
    (key, take, places): (&'static str, usize, bool),
    held: &mut Held<'e>,
) -> (usize, PlacedBy) {
    let session_key = match key {
        "" => Identity::NONE,
        key => Identity::plain(key),
    };
    let constraints = Constraints {
        places: places.then_some(&EVERY[..]),
        ..Constraints::default()
    };
    let asks = Asks {
        request: Request {
            id: b"request",
            facts: RequestFacts {
                model: MODEL,
                seed: held.len() as u64,
                prompt_tokens: 1_000,
                session_key,
                ..RequestFacts::default()
            },
            constraints,
        },
        members,
    };
    let now = Instant::now();
    let mut guard =
        DecisionGuard::decide_under(engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let by = guard.decision().pick().expect("a pick").placed_by();
    let target = guard.take(take).expect("the target the host takes");
    guard.dispatched(now);
    let place = target.position as usize;
    list[place].increment_load();
    if !key.is_empty() {
        list[place].increment_routing_key_load(key);
    }
    held.push(guard);
    (place, by)
}

fn three_workers() -> Arc<[Arc<dyn Worker>]> {
    (0..3)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect()
}

#[test]
fn a_stage_hears_no_issue_and_no_dispatch_of_a_request_its_rule_keeps_from_it() {
    let words = [RulePlaced::Untold, RulePlaced::Told];
    let assignments = [Assignment::Delegate, Assignment::MinLoad];
    for (kept, assignment) in words.into_iter().flat_map(|w| assignments.map(|a| (w, a))) {
        let case = format!("{kept:?}, {assignment:?}");
        let heard = Arc::new(Heard::default());
        let engine = hearing(assignment, kept, &heard);
        let list = three_workers();
        let members = PublishedList::new(Arc::clone(&list));
        let mut held = Held::new();
        let mut told = (0, 0);
        let mut send = |asked: (&'static str, usize, bool), placed: PlacedBy, what: &str| {
            let (place, by) = sent(&engine, &list, &members, asked, &mut held);
            assert_eq!(by, placed, "{case}: {what}");
            if by == PlacedBy::Stages || kept == RulePlaced::Told {
                told = (told.0 + 1, told.1 + 1);
            }
            assert_eq!(heard.words(), told, "{case}: {what}");
            place
        };
        let own = assignment != Assignment::Delegate;
        let placed = if own {
            PlacedBy::Rule
        } else {
            PlacedBy::Stages
        };
        let first = send(("a-key", 0, false), placed, "a new key");
        assert_eq!(
            send(("a-key", 0, false), PlacedBy::Rule, "its pin"),
            first,
            "{case}"
        );
        if own {
            let second = send(("a-key", 0, false), PlacedBy::Rule, "at the cap");
            assert_ne!(second, first, "{case}: at the cap");
            let next = send(("a-key", 0, false), PlacedBy::Rule, "the moved pin");
            assert_eq!(next, second, "{case}");
            let taken = send(("b-key", 1, false), PlacedBy::Rule, "a second target");
            let next = send(("b-key", 0, false), PlacedBy::Rule, "the pin it made");
            assert_eq!(next, taken, "{case}");
        }
        let third = send(("c-key", 0, false), placed, "a third key");
        let held_to = send(
            ("c-key", 0, true),
            PlacedBy::Rule,
            "its pin, held to places",
        );
        assert_eq!(held_to, third, "{case}");
        send(("", 0, false), PlacedBy::Stages, "no key");
    }
}

#[test]
fn the_end_of_a_request_kept_from_the_profile_moves_no_count_of_a_stock_stage() {
    let resident = PowerOfTwoMetric::ResidentTokens {
        request_tokens: 256,
    };
    // `bucket` books workers in pair partitions, which the single plan lacks.
    let stock = [
        ("least_load", PolicySpec::preset("least_load"), true),
        ("bucket", PolicySpec::preset("bucket"), false),
        ("resident-work", PolicySpec::power_of_two(resident), true),
    ];
    for (name, document, counts_singles) in stock {
        let document = ruled(
            document.expect("a built-in preset"),
            Assignment::Delegate,
            RulePlaced::Untold,
        );
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine = InProcess::new(spec);
        let list = three_workers();
        let members = PublishedList::new(Arc::clone(&list));
        let mut held = Held::new();
        // The dump includes the session table, so use a keyless request to isolate stage counts.
        let counts = || format!("{:?}", engine.spec().engine());
        let before = counts();
        let (_, by) = sent(&engine, &list, &members, ("", 0, false), &mut held);
        assert_eq!(by, PlacedBy::Stages, "{name}");
        let moved = counts() != before;
        assert_eq!(moved, counts_singles, "{name}: a request the stages placed");
        for key in ["a-key", "b-key", "c-key"] {
            for placed in [PlacedBy::Stages, PlacedBy::Rule] {
                let (_, by) = sent(&engine, &list, &members, (key, 0, false), &mut held);
                assert_eq!(by, placed, "{name}: {key}");
            }
        }
        let standing = counts();
        let now = Instant::now();
        for (nth, mut guard) in held.drain(..).rev().enumerate() {
            let served = {
                let pick = guard.decision().pick().expect("a pick");
                pick.targets.first().expect("a target").id
            };
            // The kinds alternate, so the four-step cycle both completes and releases each kind.
            if matches!(nth % 4, 0 | 3) {
                let outcome = Outcome {
                    served,
                    tokens_in: 1_000,
                    tokens_out: 64,
                    ..Outcome::reported(200, TransportClass::Ok)
                };
                guard.completed(&outcome, now);
            } else {
                guard.released(ReleaseReason::ClientGone, now);
            }
            assert_eq!(counts(), standing, "{name}: end {nth}");
        }
    }
}

/// The prefill's release alone ends the prefills' part, and the decodes' leaves as at the
/// prefill's end. A decode that stood chosen leaves with its prefill by name.
#[test]
fn a_pairs_release_ends_a_pool_for_each_side_it_ends() {
    const BOTH: u8 = FIRST_POOL | DECODE_POOL;
    for chosen in [false, true] {
        assert_eq!(released_pools(None, chosen), (BOTH, false));
        let named = |side| released_pools(Some(side), chosen);
        assert_eq!(named(Side::Decode), (DECODE_POOL, false));
        assert_eq!(named(Side::Single), (0, false));
        assert_eq!(named(Side::Encode), (0, false));
    }
    let prefill = Some(Side::Prefill);
    assert_eq!(released_pools(prefill, false), (FIRST_POOL, true));
    assert_eq!(released_pools(prefill, true), (BOTH, false));
}

fn stating(blocks: u16, of: u16) -> Decision {
    let mut targets = Targets::new();
    targets.push(Target::default());
    targets.state(Overlap {
        blocks,
        of,
        source: OverlapSource::Index,
        margin_held: false,
    });
    Decision::Pick(Pick {
        targets,
        ..Pick::default()
    })
}

#[test]
fn a_dispatchs_holding_is_its_decisions_share_of_the_tokens_its_lease_states() {
    let lease = |tokens: u32, target_index: u8| Lease {
        target_index,
        tokens,
        ..Lease::default()
    };
    assert_eq!(holding(&stating(128, 256), &lease(4_096, 0)), 2_048);
    assert_eq!(holding(&stating(256, 256), &lease(4_096, 0)), 4_096);
    assert_eq!(holding(&stating(1, 3), &lease(1_000, 0)), 333);
    assert_eq!(holding(&stating(300, 256), &lease(4_096, 0)), 4_096);
    assert_eq!(holding(&stating(0, 256), &lease(4_096, 0)), 0);
    assert_eq!(holding(&stating(128, 0), &lease(4_096, 0)), 0);
    assert_eq!(holding(&stating(128, 256), &lease(0, 0)), 0);
    assert_eq!(holding(&stating(128, 256), &lease(4_096, 1)), 0);
    assert_eq!(
        holding(&Decision::Pick(Pick::default()), &lease(4_096, 0)),
        0
    );
}

mod deferred_wake_panics {
    use std::{
        panic::panic_any,
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
            Arc,
        },
    };

    use serde_json::{json, Value};
    use smg_worker::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        test_support::no_health_check,
        worker::{WorkerSpec, WorkerStatus, WorkerType},
    };

    use super::MODEL;
    use crate::{
        document::spec::{Admission, AppliedSpec, DecodePick, PolicySpec},
        engine::{
            framework::admission::{
                booked::tests::{booked, on_workers, records, worker_on_reader},
                on_readiness_check,
            },
            in_process::{lists::PublishedList, InProcess, SpecHandle, WorkerLists},
            records::WorkerVerdict,
            view::{Role, WorkerId},
            PairAdmission, PairLists, PartnerClasses, PlaceRequest,
        },
        stages::registry::StageRegistry,
        tracking::{
            lease::{Outcome, Side, TransportClass},
            PlacedPair, Stated,
        },
    };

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

    fn holding_spec(mut document: PolicySpec, generation: u64, load_limits: Value) -> PolicySpec {
        let written = json!({
            "load_limits": load_limits,
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        });
        let admission: Admission = serde_json::from_value(written).expect("well-formed admission");
        document.generation = generation;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document
    }

    fn validated(document: &PolicySpec) -> AppliedSpec {
        let catalog = StageRegistry::builtin()
            .holding_requests()
            .counting_worker_load();
        AppliedSpec::validate_in(document, &catalog, &[]).expect("spec validates")
    }

    fn hosted(document: &PolicySpec) -> &'static InProcess {
        Box::leak(Box::new(InProcess::new(validated(document))))
    }

    fn after_prefill_pairs(generation: u64) -> PolicySpec {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut document = holding_spec(presets, generation, load_limits);
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        document
    }

    fn shared_prefill_and_decode(tag: &str) -> (Arc<dyn Worker>, Arc<dyn Worker>, Arc<dyn Worker>) {
        let prefill_spec = || WorkerSpec {
            worker_type: WorkerType::Prefill,
            ..WorkerSpec::new(format!("grpc://{tag}-prefill:9000"))
        };
        let retired: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::from_spec(prefill_spec())
                .health_config(no_health_check())
                .build(),
        );
        retired.set_status(WorkerStatus::Ready);
        let prefill: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::from_spec(prefill_spec())
                .health_config(no_health_check())
                .build(),
        );
        assert!(prefill.inherit_shared_state_from(&*retired));
        retired.abort_background_tasks();
        let decode: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::from_spec(WorkerSpec {
                worker_type: WorkerType::Decode,
                ..WorkerSpec::new(format!("grpc://{tag}-decode:9000"))
            })
            .health_config(no_health_check())
            .build(),
        );
        decode.set_status(WorkerStatus::Ready);
        (retired, prefill, decode)
    }

    struct PanickingObserver {
        woke: Arc<AtomicBool>,
        booked_in_wake: Arc<AtomicUsize>,
        decode_overloaded_in_wake: Arc<AtomicBool>,
    }

    fn install_panicking_observer(
        retired: &Arc<dyn Worker>,
        prefill: &Arc<dyn Worker>,
        watched: SpecHandle,
        decode_id: WorkerId,
        message: &'static str,
    ) -> PanickingObserver {
        let doc = holding_spec(
            PolicySpec::preset("round_robin").expect("preset"),
            1,
            json!({ "single": [{ "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        );
        let spec = validated(&doc);
        let woke = Arc::new(AtomicBool::new(false));
        let booked_in_wake = Arc::new(AtomicUsize::new(usize::MAX));
        let decode_overloaded_in_wake = Arc::new(AtomicBool::new(true));
        let woke_cb = Arc::clone(&woke);
        let booked_cb = Arc::clone(&booked_in_wake);
        let over_cb = Arc::clone(&decode_overloaded_in_wake);
        spec.engine()
            .admitted()
            .expect("other admitted")
            .share_in_flight_wake(
                1,
                Arc::new(move || {
                    woke_cb.store(true, SeqCst);
                    let admitted = watched.engine().admitted().expect("watched admitted");
                    booked_cb.store(booked(admitted), SeqCst);
                    let limits = admitted.load_limits(0, MODEL).expect("model limits");
                    let over = admitted
                        .verdicts(&limits, None)
                        .overloaded(Role::Decode, (decode_id, 0))
                        .unwrap_or(true);
                    over_cb.store(over, SeqCst);
                    panic_any(message);
                }),
            );
        let other: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let single_list = PublishedList::new(Arc::from([Arc::clone(prefill)]));
        let place_req = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(single_list.lent()))
        };
        drop(other.place(&place_req).expect("other staffs prefill"));
        let other_spec = other.spec();
        let other_admitted = other_spec.engine().admitted().expect("other admitted");
        assert_eq!(on_workers(other_admitted).0, [vec![0.0]]);
        {
            let _mark = on_readiness_check(|_| panic_any("mark other not ready"));
            retired.republish_state();
            let _ = prefill.routing_state();
        }
        assert_eq!(
            on_workers(other_admitted).0,
            [Vec::<f64>::new()],
            "other membership must stand NOT_READY so a Ready republish reopens it"
        );
        PanickingObserver {
            woke,
            booked_in_wake,
            decode_overloaded_in_wake,
        }
    }

    fn pair_request<'a>(
        model: &'a str,
        prefills: &'a PublishedList,
        decodes: &'a PublishedList,
        classes: &'a PartnerClasses,
    ) -> PlaceRequest<'a> {
        let lists = PairLists {
            prefill: prefills.lent(),
            decode: decodes.lent(),
            classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        PlaceRequest {
            priority: -100,
            decode_again: true,
            ..PlaceRequest::of(model, WorkerLists::Pair(lists))
        }
    }

    #[test]
    fn split_after_prefill_release_unbooks_decode_when_prefill_deferred_wake_panics() {
        let (retired, prefill, decode) = shared_prefill_and_decode("split-release");
        let decode_id = WorkerId::from_address(decode.url());
        let engine = hosted(&after_prefill_pairs(1));
        let obs = install_panicking_observer(
            &retired,
            &prefill,
            engine.spec(),
            decode_id,
            "pair_released deferred wake panic",
        );

        let prefills = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
        let decodes = PublishedList::new(Arc::from([Arc::clone(&decode)]));
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let req = pair_request(MODEL, &prefills, &decodes, &classes);

        let placement = engine.place(&req).expect("room on both pools");
        assert!(placement.decode_chosen());
        let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("split pair");

        let spec = engine.spec();
        let admitted = spec.engine().admitted().expect("admitted");
        let decode_on = worker_on_reader(admitted, 1);
        assert_eq!(booked(admitted), 1);
        assert_eq!(decode_on(), 1);

        // Dropping the unissued Later decode emits no event; prefill's release must run `left`.
        drop(pair.decode);
        assert_eq!(booked(admitted), 1);
        assert_eq!(decode_on(), 1);

        let fired = Arc::new(AtomicBool::new(false));
        let retired_cb = Arc::clone(&retired);
        let fired_cb = Arc::clone(&fired);
        let _hook = on_readiness_check(move |_| {
            if !fired_cb.swap(true, SeqCst) {
                retired_cb.republish_state();
            }
        });

        drop(pair.prefill);
        drop(_hook);

        assert!(fired.load(SeqCst), "prefill readiness hook must fire");
        assert!(obs.woke.load(SeqCst), "panicking wake must drain");
        assert_eq!(engine.unheard(), 1, "word_caught captures wake panic");
        assert_eq!(
            obs.booked_in_wake.load(SeqCst),
            0,
            "decode booking must end before deferred observers drain"
        );
        assert!(
            !obs.decode_overloaded_in_wake.load(SeqCst),
            "decode pool must reopen before deferred observers drain"
        );
        assert_eq!(booked(admitted), 0, "decode booking must not strand");
        assert_eq!(records(admitted), 0, "no booking record may remain");
        assert_eq!(decode_on(), 0, "decode unsent tally must be released");
        assert_eq!(on_workers(admitted).0, [vec![0.0], vec![0.0]]);
        drop(
            engine
                .place(&req)
                .expect("subsequent pair places once decode booking clears"),
        );
    }

    #[test]
    fn split_after_prefill_release_behind_reload_unbooks_decode_when_prefill_deferred_wake_panics()
    {
        let (retired, prefill, decode) = shared_prefill_and_decode("split-behind");
        let decode_id = WorkerId::from_address(decode.url());
        let engine = hosted(&after_prefill_pairs(1));
        let earlier = engine.spec();
        let obs = install_panicking_observer(
            &retired,
            &prefill,
            engine.spec(),
            decode_id,
            "unbooked_behind deferred wake panic",
        );

        let prefills = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
        let decodes = PublishedList::new(Arc::from([Arc::clone(&decode)]));
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let req = pair_request(MODEL, &prefills, &decodes, &classes);

        let placement = engine.place(&req).expect("room on both pools");
        assert!(placement.decode_chosen());
        let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("split pair");
        let earlier_admitted = earlier.engine().admitted().expect("earlier admitted");
        let decode_on = worker_on_reader(earlier_admitted, 1);

        drop(pair.decode);
        engine
            .apply(validated(&after_prefill_pairs(2)))
            .expect("reload applies");
        assert_eq!(booked(earlier_admitted), 1);
        assert_eq!(decode_on(), 1);

        let fired = Arc::new(AtomicBool::new(false));
        let retired_cb = Arc::clone(&retired);
        let fired_cb = Arc::clone(&fired);
        let _hook = on_readiness_check(move |_| {
            if !fired_cb.swap(true, SeqCst) {
                retired_cb.republish_state();
            }
        });

        drop(pair.prefill);
        drop(_hook);

        assert!(fired.load(SeqCst), "prefill readiness hook must fire");
        assert!(obs.woke.load(SeqCst), "panicking wake must drain");
        assert_eq!(engine.unheard(), 1, "word_caught captures wake panic");
        assert_eq!(
            obs.booked_in_wake.load(SeqCst),
            0,
            "decode booking must end before deferred observers drain"
        );
        assert!(
            !obs.decode_overloaded_in_wake.load(SeqCst),
            "decode pool must reopen before deferred observers drain"
        );
        assert_eq!(
            booked(earlier_admitted),
            0,
            "decode booking must not strand"
        );
        assert_eq!(records(earlier_admitted), 0, "no booking record may remain");
        assert_eq!(decode_on(), 0, "decode unsent tally must be released");
        assert_eq!(on_workers(earlier_admitted).0, [vec![0.0], vec![0.0]]);
    }

    #[test]
    fn pair_prefill_completion_unbooks_unissued_decode_when_multi_member_deferred_wake_panics() {
        let (retired, prefill, decode) = shared_prefill_and_decode("pair-completed");
        let decode_id = WorkerId::from_address(decode.url());
        let engine = hosted(&after_prefill_pairs(1));
        let obs = install_panicking_observer(
            &retired,
            &prefill,
            engine.spec(),
            decode_id,
            "pair_send_ended deferred wake panic",
        );

        let prefills_other = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
        let decodes_other = PublishedList::new(Arc::from([Arc::clone(&decode)]));
        let prefills = PublishedList::new(Arc::from([Arc::clone(&prefill)]));
        let decodes = PublishedList::new(Arc::from([Arc::clone(&decode)]));
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let req_other = pair_request("model-b", &prefills_other, &decodes_other, &classes);
        let req = pair_request(MODEL, &prefills, &decodes, &classes);

        // Staff prefill in a second model's admission so `rejudge_ended` sees `members.len() > 1`.
        drop(engine.place(&req_other).expect("model-b staffs prefill"));

        let mut placement = engine.place(&req).expect("room on both pools");
        assert!(placement.decode_chosen());
        placement.sent(Side::Prefill);

        let spec = engine.spec();
        let admitted = spec.engine().admitted().expect("admitted");
        let decode_on = worker_on_reader(admitted, 1);
        assert_eq!(booked(admitted), 1, "unissued decode stays booked");
        assert_eq!(decode_on(), 1);

        let fired = Arc::new(AtomicBool::new(false));
        let retired_cb = Arc::clone(&retired);
        let fired_cb = Arc::clone(&fired);
        let _hook = on_readiness_check(move |_| {
            if !fired_cb.swap(true, SeqCst) {
                retired_cb.republish_state();
            }
        });

        let outcome = Outcome {
            side: Side::Prefill,
            served: placement.id(),
            ..Outcome::reported(200, TransportClass::Ok)
        };
        placement.ended(Side::Prefill, outcome);
        drop(_hook);

        assert!(fired.load(SeqCst), "prefill readiness hook must fire");
        assert!(obs.woke.load(SeqCst), "panicking wake must drain");
        assert_eq!(engine.unheard(), 1, "word_caught captures wake panic");
        assert_eq!(
            obs.booked_in_wake.load(SeqCst),
            0,
            "decode booking must end before deferred observers drain"
        );
        assert!(
            !obs.decode_overloaded_in_wake.load(SeqCst),
            "decode pool must reopen before deferred observers drain"
        );
        assert_eq!(booked(admitted), 0, "unissued decode must not strand");
        assert_eq!(records(admitted), 0, "no booking record may remain");
        assert_eq!(decode_on(), 0, "decode unsent tally must be released");
        drop(placement);
        drop(
            engine
                .place(&req)
                .expect("subsequent pair places once unissued decode clears"),
        );
    }

    fn preemptible_single_spec() -> PolicySpec {
        let written = json!({
            "load_limits": {
                "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
            },
            "scheduler": {
                "mode": "enforce",
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [
                    { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
                    { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
                ],
            },
        });
        let admission: Admission = serde_json::from_value(written).expect("well-formed admission");
        let mut document = PolicySpec::preset("round_robin").expect("preset");
        document.generation = 1;
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        document
    }

    fn shared_single(tag: &str) -> (Arc<dyn Worker>, Arc<dyn Worker>) {
        let spec = || WorkerSpec::new(format!("http://{tag}:8000"));
        let retired: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::from_spec(spec())
                .health_config(no_health_check())
                .build(),
        );
        retired.set_status(WorkerStatus::Ready);
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::from_spec(spec())
                .health_config(no_health_check())
                .build(),
        );
        assert!(worker.inherit_shared_state_from(&*retired));
        retired.abort_background_tasks();
        (retired, worker)
    }

    fn install_single_panicking_observer(
        worker: &Arc<dyn Worker>,
        message: &'static str,
    ) -> Arc<AtomicBool> {
        // Use a `sent.requests` rule so `other` registers only a readiness observer (no load
        // observer that would fire during `WorkerLoadGuard`'s `decrement_load` before `restated_of`).
        let doc = holding_spec(
            PolicySpec::preset("round_robin").expect("preset"),
            1,
            json!({ "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }] }),
        );
        let spec = validated(&doc);
        let woke = Arc::new(AtomicBool::new(false));
        let woke_cb = Arc::clone(&woke);
        spec.engine()
            .admitted()
            .expect("other admitted")
            .share_in_flight_wake(
                1,
                Arc::new(move || {
                    woke_cb.store(true, SeqCst);
                    panic_any(message);
                }),
            );
        let other: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let list = PublishedList::new(Arc::from([Arc::clone(worker)]));
        let req = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        };
        drop(other.place(&req).expect("other staffs worker"));
        woke
    }

    #[test]
    fn listed_guard_drop_catches_deferred_readiness_wake_panic_as_unheard() {
        use std::{
            future::Future,
            pin::pin,
            task::{Context, Poll, Waker},
        };

        use tokio::runtime::Builder;

        use crate::{
            engine::{Turn, Unplaced},
            tracking::{Placed, Placement, RequestEnd},
        };

        let rt = Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("current-thread runtime");
        let _entered = rt.enter();

        let (retired, worker) = shared_single("listed-guard-drop");
        let engine = hosted(&preemptible_single_spec());
        let woke =
            install_single_panicking_observer(&worker, "listed_guard_dropped deferred wake panic");

        let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));
        let low = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        };
        let (placed, preemptible) = engine.preemptible(|| engine.place(&low).map(Placement::kept));
        assert!(preemptible.is_some());
        let placed = placed.expect("first listed request places at 1/1");
        let guard = Placed::by_engine(
            Arc::clone(&placed.worker),
            Some(Box::new(placed.kept().sides().0)),
            None,
        )
        .guard(None);
        let _end = RequestEnd::of(&guard);

        let Err(Unplaced::Held(ticket)) = engine.place(&low) else {
            panic!("second request must wait at 1/1");
        };
        let noop = Waker::noop();
        let mut cx = Context::from_waker(noop);
        let mut turn = pin!(engine.turn(ticket));
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        // Mark memberships NOT_READY while keeping STALE_BIT set so `restated_of` inside
        // `GuardHold::drop` republishes readiness and queues `other`'s panicking wake.
        {
            let _mark = on_readiness_check(|_| panic_any("mark not ready"));
            retired.republish_state();
        }

        drop(guard);
        assert!(woke.load(SeqCst), "panicking deferred wake must drain");
        assert_eq!(engine.unheard(), 1, "word_caught must record wake panic");
        assert_eq!(
            turn.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "fallback wake must still notify waiting ticket"
        );
        drop((preemptible, _end));
    }

    #[test]
    fn evicted_listed_guard_drop_catches_deferred_readiness_wake_panic_as_unheard() {
        use std::{
            future::Future,
            pin::pin,
            task::{Context, Poll, Waker},
        };

        use tokio::runtime::Builder;

        use crate::{
            engine::{Turn, Unplaced},
            tracking::{Placed, Placement, RequestEnd},
        };

        let rt = Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("current-thread runtime");
        let _entered = rt.enter();

        let (retired, worker) = shared_single("evicted-guard-drop");
        let engine = hosted(&preemptible_single_spec());
        let woke =
            install_single_panicking_observer(&worker, "hand_evicted_room deferred wake panic");

        let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));
        let low = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        };
        let high = PlaceRequest {
            priority: -1,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        };
        let (placed, preemptible) = engine.preemptible(|| engine.place(&low).map(Placement::kept));
        assert!(preemptible.is_some());
        let placed = placed.expect("listed low-priority request places at 1/1");
        let guard = Placed::by_engine(
            Arc::clone(&placed.worker),
            Some(Box::new(placed.kept().sides().0)),
            None,
        )
        .guard(None);
        let _end = RequestEnd::of(&guard);

        let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
            panic!("high-priority arrival must evict low-priority request and wait for its guard");
        };
        let noop = Waker::noop();
        let mut cx = Context::from_waker(noop);
        let mut turn = pin!(engine.turn(ticket));
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        {
            let _mark = on_readiness_check(|_| panic_any("mark not ready"));
            retired.republish_state();
        }

        drop(guard);
        assert!(woke.load(SeqCst), "panicking deferred wake must drain");
        assert_eq!(engine.unheard(), 1, "word_caught must record wake panic");
        assert_eq!(
            turn.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "evicted handoff must still wake the preempting ticket"
        );
        drop((preemptible, _end));
    }
}
