//! For single requests, `Told` (the default) lets subscribers hear issue and dispatch even when the
//! sessions rule alone placed the request. Like the gateway's sticky map, `Untold` hides those
//! events for such pins and assignments. Either way, dispatch pins the key to the worker used.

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

/// The cap applies per key per worker.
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
/// `held` keeps the request in flight. Only nonempty keys count toward the per-key cap.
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
            // The rule still owns the pick when the host takes its second target.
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

/// With `Untold`, stages can hear a request end without hearing its issue or dispatch.
#[test]
fn the_end_of_a_request_kept_from_the_profile_moves_no_count_of_a_stock_stage() {
    let resident = PowerOfTwoMetric::ResidentTokens {
        request_tokens: 256,
    };
    // Stage placements affect the send tally and resident credit. Neither changes on completion
    // or release. `bucket` books workers in pair partitions, which the single plan lacks.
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
        // The reverse order and four-step cycle cover both ways to end each kind of placement.
        for (nth, mut guard) in held.drain(..).rev().enumerate() {
            let served = {
                let pick = guard.decision().pick().expect("a pick");
                pick.targets.first().expect("a target").id
            };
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

/// Only the first target gets credit, up to the lease's prompt size. No share or size means zero.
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
