use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load, LoadSnapshot},
    worker::WorkerStatus,
};

use super::super::single::{
    self,
    tests::{
        answered, decided, lending,
        placement_map::{hashed_document, lending_map_of, lending_under},
        pool, Asks, MODEL,
    },
};
use crate::{
    document::spec::{
        AffinitySource, AppliedSpec, Assignment, BestParams, PickStage, PolicySpec,
        PrefixAffinityParams, ProfileSpec, ScoreSpec, ScoreStage, ShadowSpec, WarmupSliceParams,
    },
    engine::{
        decision::{Decision, ShadowKind, ShedReason, Targets},
        decision_engine::{Decided, Decides, DecisionEngine, Request},
        demands::Demands,
        explain::shadow::{
            ShadowCount, ShadowCounts, ShadowSide, Shadowed, ShadowsRead, SHADOW_FLOOR,
        },
        framework::{DecisionScope, Filter, Picker, ShadowRows, TieBand},
        in_process::{lists::PublishedList, InProcess},
        prompt_hashes::HashSeeds,
        records::worker_id,
        sticky_sessions::SessionVerdict,
        view::{
            AffinityHolder, AffinityRows, Candidate, Cap, Constraints, Identity, Phase, PoolFacts,
            RequestFacts, TreeMatch, WorkerId,
        },
    },
    stages::{lifecycle::Lifecycle, pickers::target_of, registry::StageRegistry},
    store::GatewayId,
    tracking::{
        lease::{EventKind, EventSet, Lease, LeaseId, Outcome, Side, TransportClass},
        DecisionGuard,
    },
};

fn request<'a>(seed: u64) -> Request<'a> {
    let mut request = single::tests::request();
    request.facts.seed = seed;
    request
}

fn placed(engine: &InProcess, list: &Arc<[Arc<dyn Worker>]>, request: Request<'_>) -> Decision {
    let members = PublishedList::new(Arc::clone(list));
    decided(engine, &Asks::of(request, Some(&members))).decision
}

fn first(decision: &Decision) -> u32 {
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

fn kinds(engine: &InProcess) -> [u64; 4] {
    kinds_at(engine, 0)
}

fn kinds_at(engine: &InProcess, binding: u32) -> [u64; 4] {
    engine.shadow_kinds(binding)
}

impl InProcess {
    pub(crate) fn shadow_kinds(&self, binding: u32) -> [u64; 4] {
        let mut kinds = [0; 4];
        let _ = self.shadow_counts(|count| {
            if (count.binding, count.side) == (binding, ShadowSide::Single) {
                kinds[count.kind.index()] = count.count;
            }
        });
        kinds
    }

    pub(crate) fn pair_shadow_kinds(&self) -> BTreeMap<u32, [[u64; 4]; 3]> {
        let mut kinds = BTreeMap::<u32, [[u64; 4]; 3]>::new();
        let _ = self.shadow_counts(|count| {
            let side = match count.side {
                ShadowSide::Prefill => 0,
                ShadowSide::Decode => 1,
                ShadowSide::DecodeAgain => 2,
                other => return assert_eq!(count.count, 0, "{other:?} counts none"),
            };
            kinds.entry(count.binding).or_default()[side][count.kind.index()] = count.count;
        });
        kinds
    }
}

fn engine_of(document: PolicySpec, stages: &StageRegistry) -> InProcess {
    InProcess::new(spec_at(1, document, stages))
}

fn spec_at(number: u64, mut document: PolicySpec, stages: &StageRegistry) -> AppliedSpec {
    document.generation = number;
    let spec = AppliedSpec::validate_in(&document, stages, &[]);
    spec.expect("the document validates")
}

fn with_shadow_profile(preset: &str, twin: ProfileSpec) -> PolicySpec {
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
    document
}

fn profile_of(preset: &str) -> ProfileSpec {
    let document = PolicySpec::preset(preset).expect("a built-in preset");
    let profile = document.profiles.into_values().next();
    profile.expect("the preset's profile")
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Rule {
    Place(usize),
    Nobody,
    Panics,
    IssuePanics,
}

pub(crate) type Heard = Arc<Mutex<Vec<(&'static str, WorkerId)>>>;

#[derive(Debug)]
pub(crate) struct Takes {
    pub(crate) name: &'static str,
    pub(crate) rule: Rule,
    pub(crate) asked: Arc<AtomicU64>,
    pub(crate) named: Arc<AtomicU64>,
    pub(crate) heard: Heard,
}

impl Lifecycle for Takes {
    fn hears(&self) -> EventSet {
        EventSet::NONE.with(EventKind::Issued)
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        assert!(
            !matches!(self.rule, Rule::IssuePanics),
            "the case's own panic, at a lease's issue"
        );
        self.heard.lock().push((self.name, lease.booked));
    }
}

impl Picker for Takes {
    fn name(&self) -> &'static str {
        self.name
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
        self.asked.fetch_add(1, Ordering::Relaxed);
        let named = u64::from(facts.named.is_some());
        self.named.fetch_add(named, Ordering::Relaxed);
        let place = match self.rule {
            Rule::Place(place) => place,
            Rule::IssuePanics => 0,
            Rule::Nobody => return,
            Rule::Panics => panic!("the case's own panic, inside a shadow"),
        };
        for &row in kept.iter().skip(place).take(2) {
            out.push(target_of(&candidates[row as usize]));
        }
    }
}

#[derive(Default)]
struct Seen {
    asked: [Arc<AtomicU64>; 2],
    named: [Arc<AtomicU64>; 2],
    heard: Heard,
}

impl Seen {
    fn stages(&self, live: Rule, shadow: Rule) -> StageRegistry {
        let mut stages = StageRegistry::builtin();
        for (at, name, rule) in [(0, "takes-live", live), (1, "takes-shadow", shadow)] {
            let (asked, named) = (Arc::clone(&self.asked[at]), Arc::clone(&self.named[at]));
            let heard = Arc::clone(&self.heard);
            let added = stages.picker(name, move || -> Box<dyn Picker> {
                Box::new(Takes {
                    name,
                    rule,
                    asked: Arc::clone(&asked),
                    named: Arc::clone(&named),
                    heard: Arc::clone(&heard),
                })
            });
            added.expect("a free name");
        }
        stages
    }

    fn shadows(&self) -> u64 {
        self.asked[1].load(Ordering::Relaxed)
    }
}

fn bed_of(
    preset: &str,
    live: Rule,
    shadow: Option<Rule>,
    edit: impl FnOnce(&mut PolicySpec),
) -> (InProcess, Seen) {
    let (document, stages, seen) = bed_document(preset, live, shadow, edit);
    (engine_of(document, &stages), seen)
}

fn bed_document(
    preset: &str,
    live: Rule,
    shadow: Option<Rule>,
    edit: impl FnOnce(&mut PolicySpec),
) -> (PolicySpec, StageRegistry, Seen) {
    let seen = Seen::default();
    let stages = seen.stages(live, shadow.unwrap_or(Rule::Nobody));
    let mut profile = profile_of(preset);
    profile.pick = "takes-live".into();
    let mut twin = profile.clone();
    twin.pick = "takes-shadow".into();
    let mut document = match shadow {
        Some(_) => with_shadow_profile(preset, twin),
        None => PolicySpec::preset(preset).expect("a built-in preset"),
    };
    let own = document.profiles.get_mut(preset);
    *own.expect("the preset's profile") = profile;
    edit(&mut document);
    (document, stages, seen)
}

fn bed(live: Rule, shadow: Rule) -> (InProcess, Seen) {
    bed_of("random", live, Some(shadow), |_| {})
}

#[test]
fn a_shadow_that_picks_another_worker_is_counted_and_the_live_answer_served() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(1));
    let members = PublishedList::new(Arc::clone(&list));
    let answer = decided(&engine, &Asks::of(request(7), Some(&members)));
    assert_eq!(kinds(&engine), [0, 1, 0, 0]);
    assert_eq!(seen.shadows(), 1);
    let pick = answer.decision.pick().expect("a pick");
    let live = pick.targets.first().expect("a target").id;
    let lease = answer.lease.expect("a lease").lease;
    assert_eq!((lease.booked, lease.id.0), (live, LeaseId::OWN + 1));
    let heard = [("takes-live", live), ("takes-shadow", live)];
    assert_eq!(*seen.heard.lock(), heard);
    let next = decided(&engine, &Asks::of(request(7), Some(&members)));
    assert_eq!(
        next.lease.expect("a lease").lease.id.0,
        LeaseId::OWN + 2,
        "one id taken"
    );

    let (agreeing, _) = bed(Rule::Place(0), Rule::Place(0));
    assert_eq!(placed(&agreeing, &list, request(7)), answer.decision);
    assert_eq!(kinds(&agreeing), [1, 0, 0, 0]);
    let (unshadowed, seen) = bed_of("random", Rule::Place(0), None, |_| {});
    assert_eq!(placed(&unshadowed, &list, request(7)), answer.decision);
    assert_eq!(kinds(&unshadowed), [0; 4]);
    assert_eq!(seen.shadows(), 0);
}

#[test]
fn a_kept_decisions_record_names_the_worker_its_shadow_picked() {
    let list = pool(3);
    let keep_each = |document: &mut PolicySpec| document.explain.sample = 1;
    let (engine, _) = bed_of("random", Rule::Place(0), Some(Rule::Place(1)), keep_each);
    let live = placed(&engine, &list, request(7));
    assert_eq!(first(&live), 0, "the live pick");
    let record = engine.explained(b"request").expect("the pick is kept");
    assert_eq!(record.decision, live);
    let said = (record.shadow, record.shadow_target);
    let second = worker_id(list[1].as_ref());
    assert_eq!(said, (Some(ShadowKind::OtherTarget), Some(second)));
}

#[test]
fn the_shadow_counts_start_at_zero_under_a_new_document() {
    let list = pool(3);
    let (engine, _) = bed(Rule::Place(0), Rule::Place(1));
    let _ = placed(&engine, &list, request(7));
    assert_eq!(kinds(&engine), [0, 1, 0, 0]);

    let (live, shadow) = (Rule::Place(0), Some(Rule::Place(0)));
    let (document, stages, _) = bed_document("random", live, shadow, |_| {});
    let applied = engine.apply(spec_at(2, document, &stages));
    applied.expect("a number above the standing one");
    assert_eq!(kinds(&engine), [0; 4], "the new document's own count");
    let _ = placed(&engine, &list, request(7));
    assert_eq!(kinds(&engine), [1, 0, 0, 0]);
}

#[test]
fn a_shadow_of_another_outcome_changes_nothing_of_the_live_answer() {
    let list = pool(3);
    let (unshadowed, _) = bed_of("random", Rule::Place(0), None, |_| {});
    let (engine, _) = bed(Rule::Place(0), Rule::Nobody);
    let answer = placed(&engine, &list, request(7));
    assert_eq!(answer, placed(&unshadowed, &list, request(7)));
    assert_eq!(kinds(&engine), [0, 0, 1, 0]);

    let (engine, seen) = bed(Rule::Nobody, Rule::Place(0));
    let members = PublishedList::new(Arc::clone(&list));
    let answer = decided(&engine, &Asks::of(request(7), Some(&members)));
    assert!(matches!(answer.decision, Decision::Shed(_)), "{answer:?}");
    assert!(answer.lease.is_none());
    assert!(seen.heard.lock().is_empty(), "no lease, no issue");
    assert_eq!(seen.shadows(), 1);
    assert_eq!(kinds(&engine), [0, 0, 1, 0]);
}

#[test]
fn a_request_refused_ahead_of_the_decision_has_no_shadow() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(1));
    let shed = |stated| match placed(&engine, &list, stated) {
        Decision::Shed(shed) => Ok((shed.reason, shed.emptied_by)),
        decision => Err(decision.pick().is_some()),
    };
    let mut hinted = request(7);
    hinted.constraints.subset_hint = Some(2);
    assert_eq!(
        shed(hinted),
        Ok((ShedReason::PolicyDeclined, "subset-hint"))
    );
    let mut demanding = request(7);
    demanding.constraints.demands = Demands {
        vision: true,
        ..Demands::default()
    };
    assert_eq!(shed(demanding), Ok((ShedReason::NoEndpoints, "vision")));
    assert_eq!(seen.shadows(), 0);
    assert_eq!(kinds(&engine), [0; 4]);
}

#[test]
fn a_budget_under_the_floor_skips_the_shadow_and_keeps_the_answer() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(1));
    let floor = u32::try_from(SHADOW_FLOOR.as_micros()).expect("a floor in microseconds");
    let budgeted = |micros: u32| {
        let mut stated = request(7);
        stated.facts.budget_micros = micros;
        stated
    };
    let short = placed(&engine, &list, budgeted(floor - 1));
    assert_eq!(seen.shadows(), 0);
    assert_eq!(kinds(&engine), [0, 0, 0, 1]);
    for stated in [budgeted(floor), request(7)] {
        assert_eq!(first(&placed(&engine, &list, stated)), first(&short));
    }
    assert_eq!(seen.shadows(), 2);
    assert_eq!(kinds(&engine), [0, 2, 0, 1]);
}

#[test]
fn a_shadow_that_panics_leaves_the_live_answer_and_counts_a_fault() {
    let list = pool(3);
    let (unshadowed, _) = bed_of("random", Rule::Place(0), None, |_| {});
    let (engine, seen) = bed(Rule::Place(0), Rule::Panics);
    let members = PublishedList::new(Arc::clone(&list));
    for faults in 1..=2 {
        let answer = decided(&engine, &Asks::of(request(7), Some(&members)));
        // The twin's decision takes the thread's run of ids: the engine's
        // next answer takes a new run of its own counter.
        assert_eq!(answer.decision, placed(&unshadowed, &list, request(7)));
        let lease = answer.lease.expect("the live pick's lease").lease;
        let id = LeaseId::OWN + (faults - 1) * single::ID_RUN + 1;
        assert_eq!(lease.id.0, id, "a run is issued under its own engine");
        assert_eq!(engine.faults(), faults);
        assert_eq!(kinds(&engine), [0; 4]);
    }
    assert_eq!(seen.heard.lock().len(), 4, "each issue, at both stages");
}

#[test]
fn a_decision_whose_issue_panics_counts_its_shadow() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::IssuePanics, Rule::Place(1));
    let members = PublishedList::new(Arc::clone(&list));
    let answer = decided(&engine, &Asks::of(request(7), Some(&members)));
    let pick = answer.decision.pick().expect("a pick");
    let live = pick.targets.first().expect("a target").id;
    let lease = answer.lease.expect("the live pick's lease").lease;
    assert_eq!((lease.booked, lease.id.0), (live, LeaseId::OWN + 1));
    assert_eq!(seen.shadows(), 1, "the shadow profile ran");
    assert_eq!((engine.faults(), engine.unheard()), (0, 1));
    assert_eq!(kinds(&engine), [0, 1, 0, 0]);
    // The live profile's stage panicked: the stage behind it heard nothing.
    assert!(seen.heard.lock().is_empty());
}

#[test]
fn a_decision_without_a_lease_answers_what_its_shadow_said() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(1));
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(7), Some(&members));
    let answer = engine.decide_without_lease(&asks, Instant::now());
    let (alone, said) = answer.expect("a decision");
    assert_eq!(seen.shadows(), 1, "the shadow profile ran");
    let pick = alone.pick().expect("a pick");
    let alternate = pick.targets.as_slice().get(1).expect("an alternate").id;
    let said_of = Shadowed {
        binding: 0,
        kind: ShadowKind::OtherTarget,
        first: Some(alternate),
    };
    assert_eq!(said, Some(said_of));
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
    assert!(seen.heard.lock().is_empty(), "no lease, no issue");

    let (leasing, _) = bed(Rule::Place(0), Rule::Place(1));
    assert_eq!(placed(&leasing, &list, request(7)), alone);
}

#[test]
fn a_shadow_beside_a_decision_without_a_lease_is_counted_by_its_caller() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(1));
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(7), Some(&members));
    let answer = engine.decide_without_lease(&asks, Instant::now());
    let (_, said) = answer.expect("a decision");
    assert!(said.is_some(), "the shadow's word");
    assert!(
        engine.in_force().shadow_tables().get().is_none(),
        "nothing counted yet"
    );
    assert_eq!(kinds(&engine), [0; 4]);
    engine.count_shadow(said);
    assert_eq!(kinds(&engine), [0, 1, 0, 0]);

    let answer = engine.decide_without_lease(&asks, Instant::now());
    let (_, dropped) = answer.expect("a decision");
    assert!(dropped.is_some(), "the shadow's word");
    assert_eq!(seen.shadows(), 2);
    assert_eq!(kinds(&engine), [0, 1, 0, 0]);

    let (unshadowed, seen) = bed_of("random", Rule::Place(0), None, |_| {});
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(7), Some(&members));
    let answer = unshadowed.decide_without_lease(&asks, Instant::now());
    let (_, none) = answer.expect("a decision");
    assert_eq!(none, None);
    unshadowed.count_shadow(none);
    assert_eq!(seen.shadows(), 0);
    assert!(unshadowed.in_force().shadow_tables().get().is_none());
}

#[test]
fn a_shadow_beside_a_request_match_is_answered_by_the_entry_that_issues_no_lease() {
    let text = r#"{"apiVersion":"smg.policy/v1",
        "profiles":{
          "live":{"filter":["healthy"],"pick":"round-robin"},
          "rest":{"filter":["healthy"],"pick":"round-robin"},
          "twin":{"filter":["healthy"],"pick":"random"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"rest"},
          {"match":{"model":"*"},"profile":"live","compare":"twin"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = engine_of(document, &StageRegistry::builtin());
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let sized = |seed: u64, tokens: u32| {
        let mut request = request(seed);
        request.facts.prompt_tokens = tokens;
        request
    };
    let counted = |binding: u32| kinds_at(&engine, binding).iter().sum::<u64>();

    let short = Asks::of(sized(7, 0), Some(&members));
    let answer = engine.decide_without_lease(&short, Instant::now());
    let (decision, said) = answer.expect("a decision");
    assert!(decision.pick().is_some());
    let said = said.expect("the shadow's word");
    assert_eq!(said.binding, 1, "the request's own binding");
    assert_eq!(counted(1), 0, "nothing counted yet");
    engine.count_shadow(Some(said));
    assert_eq!((counted(0), counted(1)), (0, 1));

    let long = Asks::of(sized(7, 8), Some(&members));
    let answer = engine.decide_without_lease(&long, Instant::now());
    let (decision, said) = answer.expect("a decision");
    assert!(decision.pick().is_some());
    assert_eq!(said, None, "the first binding names no shadow");

    let _ = placed(&engine, &list, sized(8, 0));
    let _ = placed(&engine, &list, sized(8, 8));
    assert_eq!((counted(0), counted(1)), (0, 2));
}

#[test]
fn a_shadows_word_is_counted_under_the_document_its_decision_ran_under() {
    let list = pool(3);
    let rules = (Rule::Place(0), Some(Rule::Place(1)));
    let (document, stages, _) = bed_document("random", rules.0, rules.1, |_| {});
    let engine = engine_of(document.clone(), &stages);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(7), Some(&members));
    let held = engine.spec();
    let own = held.under(&engine);
    let answer = own.decide_without_lease(&asks, Instant::now());
    let (_, said) = answer.expect("a decision");
    assert!(said.is_some(), "the shadow's word");
    let next = spec_at(2, document, &stages);
    engine.apply(next).expect("a later document");
    own.count_shadow(said);
    assert_eq!(kinds(&engine), [0; 4], "the document in force said no word");
    let counts = held.0.shadow_tables().get();
    let counts = counts.expect("the decision's document counted its word");
    let other_target = counts.of(0, ShadowSide::Single, ShadowKind::OtherTarget);
    assert_eq!(other_target.load(Ordering::Relaxed), 1);
}

#[test]
fn a_shed_without_a_lease_answers_its_shadows_word_for_the_count() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Nobody, Rule::Place(0));
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(7), Some(&members));
    let answer = engine.decide_without_lease(&asks, Instant::now());
    let (shed, said) = answer.expect("a decision");
    assert!(matches!(shed, Decision::Shed(_)), "{shed:?}");
    assert_eq!(seen.shadows(), 1);
    let said = said.expect("the shadow's word");
    assert_eq!((said.binding, said.kind), (0, ShadowKind::OtherOutcome));
    assert!(said.first.is_some(), "the shadow's own pick");
    assert_eq!(kinds(&engine), [0; 4]);
    engine.count_shadow(Some(said));
    assert_eq!(kinds(&engine), [0, 0, 1, 0]);

    let (leasing, _) = bed(Rule::Nobody, Rule::Place(0));
    assert_eq!(placed(&leasing, &list, request(7)), shed);
    assert_eq!(kinds(&leasing), [0, 0, 1, 0]);
}

#[test]
fn a_shadow_decides_under_its_requests_constraints() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(0));
    let members = PublishedList::new(Arc::clone(&list));
    let unreached = [worker_id(list[0].as_ref())];
    let mut asked = request(7);
    asked.constraints.excluded = &unreached;
    let answer = decided(&engine, &Asks::of(asked, Some(&members)));
    assert_eq!(first(&answer.decision), 1, "the worker behind the first");
    assert_eq!(seen.shadows(), 1);
    assert_eq!(kinds(&engine), [1, 0, 0, 0], "the shadow agrees");
}

#[test]
fn what_a_shadow_said_names_its_binding_its_kind_and_its_first_target() {
    let list = pool(3);
    let (engine, _) = bed(Rule::Place(0), Rule::Place(1));
    let members = PublishedList::new(Arc::clone(&list));
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    let word = word.expect("the binding's compare profile");
    let mut asked = request(7);
    let maker = Asks::of(asked, Some(&members));
    let now = Instant::now();
    let made = engine.members_of(members.lent());
    let (decision, said) = super::decide(
        engine.loaded(),
        &mut asked,
        made,
        &maker,
        None,
        None,
        now,
        word,
        single::Unstepped,
    );
    let pick = decision.pick().expect("a pick");
    let alternate = pick.targets.as_slice().get(1).expect("an alternate").id;
    let said_of = Shadowed {
        binding: 0,
        kind: ShadowKind::OtherTarget,
        first: Some(alternate),
    };
    assert_eq!(said, Some(said_of));
    assert_eq!(kinds(&engine), [0; 4]);
}

#[test]
fn a_shadow_leaves_a_pick_of_two_as_it_is_under_the_floor_of_the_draws() {
    let stages = StageRegistry::builtin();
    let engine = engine_of(
        with_shadow_profile("power_of_two", profile_of("power_of_two")),
        &stages,
    );
    let unshadowed = engine_of(
        PolicySpec::preset("power_of_two").expect("a built-in preset"),
        &stages,
    );
    for workers in [8, 12] {
        let list = pool(workers);
        let reports = (0..workers).map(|at| {
            let queued = i32::try_from(at * 7 % 13).expect("a small count") * 4_000;
            let url = format!("http://worker-{at}:8000");
            (url, one_rank_load(queued, 0.1, 1_000.0))
        });
        let snapshot = LoadSnapshot::from_loads_for_test(reports.collect());
        let answer = |engine: &InProcess, loads: &Option<Arc<LoadSnapshot>>, seed: u64| {
            let members = PublishedList::with_summary(
                Arc::clone(&list),
                smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
            );
            let asks = Asks {
                loads: loads.clone(),
                ..Asks::of(request(seed), Some(&members))
            };
            match answered(engine, &asks).whole() {
                Some((decided, _)) => decided.decision,
                None => {
                    let whole = engine.decide_without_lease(&asks, Instant::now());
                    whole.expect("a whole decision").0
                }
            }
        };
        for loads in [None, Some(Arc::clone(&snapshot))] {
            for seed in 0..64 {
                let (with, without) = (
                    answer(&engine, &loads, seed),
                    answer(&unshadowed, &loads, seed),
                );
                assert!(without.trace().drew_first(), "{workers} workers: a draw");
                assert!(!with.trace().drew_first(), "{workers} workers: the pass");
                assert_eq!(
                    with.pick().map(|pick| &pick.targets),
                    without.pick().map(|pick| &pick.targets),
                    "{workers} workers, seed {seed}, reports {}",
                    loads.is_some()
                );
                assert_eq!(without.pick().expect("a pick").targets.len(), 2);
            }
        }
    }
}

#[test]
fn a_shadow_equal_to_the_live_profile_agrees_at_every_seed() {
    use crate::engine::framework::DRAW_FROM;

    const WORKERS: usize = 2 * DRAW_FROM;
    let list = pool(WORKERS);
    let reports = (0..WORKERS).map(|at| {
        let queued = i32::try_from(at * 7 % 13).expect("a small count") * 4_000;
        let url = format!("http://worker-{at}:8000");
        (url, one_rank_load(queued, 0.1, 1_000.0))
    });
    let snapshot = LoadSnapshot::from_loads_for_test(reports.collect());
    let stages = StageRegistry::builtin();
    let answer = |engine: &InProcess, loads: &Option<Arc<LoadSnapshot>>, seed: u64| {
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks {
            loads: loads.clone(),
            ..Asks::of(request(seed), Some(&members))
        };
        match answered(engine, &asks).whole() {
            Some((decided, _)) => decided.decision,
            None => {
                let whole = engine.decide_without_lease(&asks, Instant::now());
                whole.expect("a whole decision").0
            }
        }
    };
    for preset in ["least_load", "power_of_two", "random"] {
        let engine = engine_of(with_shadow_profile(preset, profile_of(preset)), &stages);
        let unshadowed = engine_of(
            PolicySpec::preset(preset).expect("a built-in preset"),
            &stages,
        );
        for loads in [None, Some(Arc::clone(&snapshot))] {
            for seed in 0..64 {
                assert_eq!(
                    answer(&engine, &loads, seed),
                    answer(&unshadowed, &loads, seed),
                    "{preset}, seed {seed}, reports {}",
                    loads.is_some()
                );
            }
        }
        assert_eq!(kinds(&engine), [128, 0, 0, 0], "{preset}");
    }
}

#[test]
fn a_plain_request_of_a_binding_with_a_shadow_takes_the_whole_decision() {
    let stages = StageRegistry::builtin();
    let list = pool(4);
    let mut document = with_shadow_profile("round_robin", profile_of("round_robin"));
    let mut named = document.bindings[0].clone();
    named.matcher.model = "alpha-*".to_owned();
    named.compare = None;
    document.bindings.insert(0, named);
    let engine = engine_of(document, &stages);
    let members = PublishedList::new(Arc::clone(&list));

    let asks = Asks::of(request(7), Some(&members));
    let mut seen = [0_u32; 4];
    for _ in 0..8 {
        seen[first(&decided(&engine, &asks).decision) as usize] += 1;
    }
    assert_eq!(seen, [2; 4], "every worker takes its turn");
    assert_eq!(asks.made.get(), 8, "each request is made");
    assert_eq!(kinds_at(&engine, 1).iter().sum::<u64>(), 8);
    assert_eq!(kinds_at(&engine, 1)[3], 0, "each shadow profile ran");

    let other = PublishedList::new(Arc::clone(&list));
    let mut unshadowed = request(7);
    unshadowed.facts.model = "alpha-1";
    let asks = Asks::of(unshadowed, Some(&other));
    assert!(matches!(answered(&engine, &asks), Decided::Alone(_)));
    assert_eq!(asks.made.get(), 0, "the pick read no fact of a request");
    let tried = [WorkerId(1)];
    let mut retry = unshadowed;
    retry.facts.tried = &tried;
    let asks = Asks::of(retry, Some(&other));
    assert!(decided(&engine, &asks).decision.pick().is_some());
    assert_eq!(kinds_at(&engine, 0), [0; 4]);
    assert_eq!(kinds_at(&engine, 1).iter().sum::<u64>(), 8);

    let asks = Asks::of(retry, Some(&members));
    assert!(decided(&engine, &asks).decision.pick().is_some());
    assert_eq!(kinds_at(&engine, 1).iter().sum::<u64>(), 8);
    let _ = decided(&engine, &Asks::of(request(7), Some(&other)));
    assert_eq!(kinds_at(&engine, 1).iter().sum::<u64>(), 9);
    assert_eq!(kinds_at(&engine, 0), [0; 4]);
}

#[test]
fn a_shadow_leaves_the_live_rotation_one_turn_a_request() {
    let stages = StageRegistry::builtin();
    for workers in [3, 16, 64] {
        let document = with_shadow_profile("round_robin", profile_of("round_robin"));
        let engine = engine_of(document, &stages);
        let members = PublishedList::new(pool(workers));
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(Ordering::Relaxed);
        let asks = Asks::of(request(7), Some(&members));
        let places: Vec<usize> = (0..2 * workers)
            .map(|_| first(&decided(&engine, &asks).decision) as usize)
            .collect();
        let in_turn: Vec<usize> = (0..2 * workers)
            .map(|turn| (places[0] + turn) % workers)
            .collect();
        assert_eq!(places, in_turn, "{workers} workers");
        let turned = word.load(Ordering::Relaxed) - before;
        assert_eq!(turned, 2 * workers as u64, "{workers} workers");
        assert_eq!(kinds(&engine)[3], 0, "each shadow profile ran");
        assert_eq!(kinds(&engine).iter().sum::<u64>(), 2 * workers as u64);
    }
}

#[test]
fn a_shadow_writes_nothing_to_the_record_of_sent_prefixes() {
    let seen = Seen::default();
    let stages = seen.stages(Rule::Nobody, Rule::Place(0));
    let mut twin = profile_of("random");
    twin.pick = "takes-shadow".into();
    let keyed = single::tests::keyed_by_block;
    let engine = engine_of(keyed(with_shadow_profile("cache_aware", twin)), &stages);
    let unshadowed = engine_of(
        keyed(PolicySpec::preset("cache_aware").expect("a built-in preset")),
        &stages,
    );
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::Unnamed)));

    let list = pool(8);
    let (members, plain) = (
        PublishedList::new(Arc::clone(&list)),
        PublishedList::new(Arc::clone(&list)),
    );
    let prompt = |start: u32| (start..start + 1_024).collect::<Vec<u32>>();
    let sent = |tokens: &[u32], seed: u64| {
        let answer = |engine: &InProcess, members: &PublishedList| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request(seed);
            hashes.write_to(&mut asked.facts);
            decided(engine, &Asks::of(asked, Some(members))).decision
        };
        let shadowed = answer(&engine, &members);
        assert_eq!(shadowed, answer(&unshadowed, &plain), "seed {seed}");
        first(&shadowed)
    };
    let prompts: Vec<Vec<u32>> = (1..=16).map(|at| prompt(at * 100_000)).collect();
    let picks: Vec<u32> = (0_u64..)
        .zip(&prompts)
        .map(|(seed, tokens)| sent(tokens, seed))
        .collect();
    // The shadow takes the first worker each time: a record that kept its
    // pick would send every prompt there.
    assert!(picks.iter().any(|&position| position != 0), "{picks:?}");
    for seed in 100..108 {
        for (tokens, &position) in prompts.iter().zip(&picks) {
            assert_eq!(sent(tokens, seed), position, "seed {seed}");
        }
    }
    let asked = 16 + 8 * 16;
    assert_eq!(seen.shadows(), asked);
    assert_eq!(kinds(&engine).iter().sum::<u64>(), asked);
    assert_eq!(kinds(&engine)[3], 0, "each shadow profile ran");
    let named = seen.named[1].load(Ordering::Relaxed);
    assert_eq!(named, 0, "the shadow profile is handed no affinity row");
    assert_eq!(engine.affinity().left_out(), 0);
}

#[test]
fn a_shadow_that_reads_no_affinity_runs_without_the_live_profiles_rows() {
    let seen = Seen::default();
    let stages = seen.stages(Rule::Place(0), Rule::Place(0));
    let mut live = profile_of("cache_aware");
    live.pick = "takes-live".into();
    let mut twin = profile_of("random");
    twin.pick = "takes-shadow".into();
    let mut document = with_shadow_profile("cache_aware", twin);
    let own = document.profiles.get_mut("cache_aware");
    *own.expect("the preset's profile") = live;
    let engine = engine_of(document, &stages);
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::Unnamed)));

    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_024).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    for seed in 0..2 {
        let mut asked = request(seed);
        hashes.write_to(&mut asked.facts);
        let _ = decided(&engine, &Asks::of(asked, Some(&members)));
    }
    let load = |count: &Arc<AtomicU64>| count.load(Ordering::Relaxed);
    assert_eq!(seen.asked.each_ref().map(load), [2, 2]);
    assert_eq!(seen.named.each_ref().map(load), [2, 0]);
    assert_eq!(kinds(&engine), [2, 0, 0, 0]);
}

#[test]
fn a_shadow_that_reads_the_live_profiles_rows_is_handed_them() {
    let seen = Seen::default();
    let stages = seen.stages(Rule::Place(0), Rule::Place(0));
    let mut live = profile_of("cache_aware");
    live.pick = "takes-live".into();
    let mut twin = live.clone();
    twin.pick = "takes-shadow".into();
    let mut document = with_shadow_profile("cache_aware", twin);
    let own = document.profiles.get_mut("cache_aware");
    *own.expect("the preset's profile") = live;
    let engine = engine_of(document, &stages);
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::Same)));

    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_024).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    for seed in 0..2 {
        let mut asked = request(seed);
        hashes.write_to(&mut asked.facts);
        let _ = decided(&engine, &Asks::of(asked, Some(&members)));
    }
    let load = |count: &Arc<AtomicU64>| count.load(Ordering::Relaxed);
    assert_eq!(seen.asked.each_ref().map(load), [2, 2]);
    assert_eq!(seen.named.each_ref().map(load), [2, 2]);
    assert_eq!(kinds(&engine), [2, 0, 0, 0]);
}

#[test]
fn a_shadow_with_other_affinity_rows_than_the_live_profile_is_skipped() {
    let stages = StageRegistry::builtin();
    let shadowed = |live: &str, turn: &dyn Fn(&mut ProfileSpec)| {
        let mut twin = profile_of("cache_aware");
        turn(&mut twin);
        let engine = engine_of(with_shadow_profile(live, twin), &stages);
        let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
        let _ = placed(&engine, &pool(3), request(7));
        (word.map(|(_, rows)| rows), kinds(&engine))
    };
    let sample = |sample: u32| {
        move |twin: &mut ProfileSpec| twin.pick = PickStage::Best(BestParams { sample }).into()
    };
    let ruling = |twin: &mut ProfileSpec| {
        let slice = WarmupSliceParams {
            weight: 8.0,
            secs: Some(120),
            ..WarmupSliceParams::default()
        };
        twin.score.insert(0, ScoreStage::WarmupSlice(slice).into());
    };
    let record = |twin: &mut ProfileSpec| {
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        twin.score[0] = ScoreStage::PrefixAffinity(prefix).into();
    };
    let apart = (Some(ShadowRows::Apart), [0, 0, 0, 1]);
    assert_eq!(shadowed("cache_aware", &ruling), apart);
    assert_eq!(shadowed("cache_aware", &record), apart);
    let own = (Some(ShadowRows::Own), [0, 0, 0, 1]);
    assert_eq!(shadowed("cache_aware", &sample(8)), own);
    assert_eq!(shadowed("random", &|_| {}), own);
    let (word, kinds) = shadowed("cache_aware", &sample(16));
    assert_eq!(word, Some(ShadowRows::Same));
    assert_eq!((kinds.iter().sum::<u64>(), kinds[3]), (1, 0), "{kinds:?}");
}

fn lending_with_a_twin(turn: &dyn Fn(&mut ProfileSpec)) -> InProcess {
    let mut document = hashed_document(None);
    let live = document.profiles.get_mut("cache_aware");
    let live = live.expect("the preset's profile");
    live.pick = "best".into();
    let mut twin = live.clone();
    turn(&mut twin);
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
    let (engine, _) = lending_under(&document);
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::Same)));
    engine
}

#[test]
fn a_shadow_held_to_another_test_is_skipped_inside_a_lent_placement_map() {
    let counted = |turn: &dyn Fn(&mut ProfileSpec)| {
        let engine = lending_with_a_twin(turn);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        // Every send is decided at one instant: a holder's lifetime is
        // counted from it, whatever the pace of the test's run.
        let now = Instant::now();
        let sent = |tokens: &[u32], tried: &[WorkerId]| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request(7);
            hashes.write_to(&mut asked.facts);
            asked.facts.tried = tried;
            let asks = Asks {
                key: Some(tokens),
                ..Asks::of(asked, Some(&members))
            };
            let answered = engine.decide_under(GatewayId::LOCAL, &asks, now);
            let whole = answered.expect("an answer").whole();
            let went = first(&whole.expect("a whole decision").0.decision);
            (went, kinds(&engine))
        };
        let reaches: Vec<u32> = (0..256).collect();
        let (holder, missed) = sent(&reaches, &[]);
        (0..5).for_each(|_| list[holder as usize].increment_load());
        let (again, held) = sent(&reaches, &[]);
        assert_eq!(again, holder, "the head names its holder");
        let tried = [worker_id(list[holder as usize].as_ref())];
        let (other, retried) = sent(&reaches, &tried);
        assert_ne!(other, holder, "a retry leaves the worker it tried");
        let (_, two) = sent(&reaches, &[]);
        let (_, short) = sent(&reaches[..32], &[]);
        [missed, held, retried, two, short]
    };
    let [missed, held, retried, two, short] = counted(&|twin| {
        twin.filter.pop();
    });
    assert_eq!(missed, [0, 0, 0, 1], "a boundary reached, nobody named");
    assert_eq!(held, [0, 0, 0, 2], "a boundary reached, a holder named");
    assert_eq!(retried, [0, 0, 0, 3], "a retry that left the holder");
    assert_eq!(two, [0, 0, 0, 4], "a boundary reached, two holders named");
    assert_eq!((short.iter().sum::<u64>(), short[3]), (5, 4), "{short:?}");

    for (ran, counts) in (1..).zip(counted(&|_| {})) {
        let read = (counts.iter().sum::<u64>(), counts[3]);
        assert_eq!(read, (ran, 0), "{counts:?}");
    }
}

#[test]
fn a_shadows_skip_inside_a_lent_map_asks_the_requests_own_binding() {
    let mut document = hashed_document(None);
    let live = document.profiles.get_mut("cache_aware");
    let live = live.expect("the preset's profile");
    live.pick = "best".into();
    let alike = live.clone();
    let mut other = alike.clone();
    other.filter.pop();
    document.profiles.insert("alike".into(), alike);
    document.profiles.insert("other".into(), other);
    let mut ahead = document.bindings[0].clone();
    ahead.matcher.model = "another-model".into();
    ahead.compare = Some(ShadowSpec::Profile("alike".into()));
    document.bindings[0].compare = Some(ShadowSpec::Profile("other".into()));
    document.bindings.insert(0, ahead);
    let (engine, _) = lending_under(&document);
    let word = |model| engine.spec().engine().shadow_for(model, Phase::Single);
    assert_eq!(word("another-model"), Some((0, ShadowRows::Same)));
    assert_eq!(word(MODEL), Some((1, ShadowRows::Same)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
    let mut asked = request(7);
    hashes.write_to(&mut asked.facts);
    let asks = Asks {
        key: Some(&tokens),
        ..Asks::of(asked, Some(&members))
    };
    let answered = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
    let whole = answered.expect("an answer").whole();
    assert!(whole.is_some(), "a whole decision");
    assert_eq!(kinds_at(&engine, 1), [0, 0, 0, 1], "skipped by its own");
    assert_eq!(kinds_at(&engine, 0), [0; 4], "the binding ahead: none");
}

#[test]
fn a_shadow_held_to_another_test_runs_behind_a_lent_trees_match() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let live = document.profiles.get_mut("cache_aware");
    let live = live.expect("the preset's profile");
    live.pick = "best".into();
    let mut twin = live.clone();
    twin.filter.pop();
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let (engine, _) = lending(spec);
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::Same)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let sent = |seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        let mut asked = request(seed);
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            key: Some(&tokens),
            ..Asks::of(asked, Some(&members))
        };
        first(&decided(&engine, &asks).decision)
    };
    let holder = sent(7);
    for seed in 8..16 {
        assert_eq!(sent(seed), holder, "seed {seed}");
    }
    let kinds = kinds(&engine);
    assert_eq!((kinds.iter().sum::<u64>(), kinds[3]), (9, 0), "{kinds:?}");
}

#[test]
fn a_shadow_runs_beside_the_rows_a_requests_host_named() {
    let engine = lending_with_a_twin(&|twin| {
        twin.filter.pop();
    });
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    (0..5).for_each(|_| list[1].increment_load());
    let holder = |row| AffinityHolder {
        row,
        overlap_blocks: 0,
        predicted_blocks: 0,
    };
    let holders = [holder(1), holder(2)];
    let named = |holders, matched| AffinityRows {
        holders,
        warming: &[],
        thin: false,
        mean_in_flight: None,
        drawn_idle_peer: false,
        tree: Some(TreeMatch::head(matched, 256)),
        cap: Cap::Unsaid,
        cut: false,
    };
    let mut asked = request(7);
    asked.facts.named = Some(named(&holders[..1], 64));
    let decision = decided(&engine, &Asks::of(asked, Some(&members))).decision;
    assert_eq!(first(&decision), 1, "the worker its host named");
    assert_eq!(kinds(&engine), [1, 0, 0, 0]);

    let more: [(&[AffinityHolder], u32); 2] = [(&[], 64), (&[], 0)];
    for (ran, (holders, matched)) in (2..).zip(more) {
        let mut asked = request(ran);
        asked.facts.named = Some(named(holders, matched));
        let _ = decided(&engine, &Asks::of(asked, Some(&members)));
        let kinds = kinds(&engine);
        let read = (kinds.iter().sum::<u64>(), kinds[3]);
        assert_eq!(read, (ran, 0), "{kinds:?}");
    }

    // A decision that read only the first row, or a shadow handed no row, would take a worker that
    // holds none.
    list[1].set_status(WorkerStatus::NotReady);
    (0..5).for_each(|_| list[2].increment_load());
    let before = kinds(&engine);
    let mut asked = request(4);
    asked.facts.named = Some(named(&holders, 64));
    let decision = decided(&engine, &Asks::of(asked, Some(&members))).decision;
    assert_eq!(first(&decision), 2, "the second its host named");
    let agreed = [before[0] + 1, before[1], before[2], before[3]];
    assert_eq!(kinds(&engine), agreed, "the shadow agrees beside two");
}

#[test]
fn a_shadow_under_a_sessions_rule_moves_no_session_pin() {
    let (engine, _) = bed_of("manual", Rule::Place(0), Some(Rule::Place(1)), |document| {
        let rule = document.rule_mut(0);
        rule.expect("the preset's rule").assignment = Assignment::Delegate;
    });
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let mut keyed = request(7);
    keyed.facts.session_key = Identity::hashed(7);
    let asks = Asks::of(keyed, Some(&members));
    let now = Instant::now();
    let mut held =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
    let placed = *held.decision().pick().expect("a pick");
    let owner = placed.targets.first().expect("a target").id;
    assert_eq!(placed.session_verdict, SessionVerdict::Claimed(owner));
    assert_eq!(kinds(&engine), [0, 1, 0, 0]);
    let taken = held.take(0).expect("the first target");
    held.dispatched(now);
    held.completed(
        &Outcome {
            side: Side::Single,
            served: taken.id,
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            tokens_in: 0,
            tokens_out: 0,
            duration_micros: 0,
            tokens_cached: 0,
        },
        now,
    );
    drop(held);

    let next = decided(&engine, &asks).decision;
    let pick = next.pick().expect("a pick");
    let stayed = pick.targets.first().expect("a target").id;
    assert_eq!(
        (stayed, pick.session_verdict),
        (owner, SessionVerdict::Pinned)
    );
    assert_eq!(kinds(&engine), [1, 1, 0, 0]);
    assert_eq!(engine.spec().engine().sessions().len(), 1);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn the_shadow_counts_of_every_thread_are_read_as_one() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(1));
    assert!(
        engine.in_force().shadow_tables().get().is_none(),
        "no count yet"
    );
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let members = PublishedList::new(Arc::clone(&list));
                let asks = Asks::of(request(7), Some(&members));
                for _ in 0..25 {
                    let _ = decided(&engine, &asks);
                }
            });
        }
    });
    assert_eq!(kinds(&engine), [0, 100, 0, 0]);
    assert_eq!(seen.shadows(), 100);

    let (unshadowed, _) = bed_of("random", Rule::Place(0), None, |_| {});
    let _ = placed(&unshadowed, &list, request(7));
    assert!(unshadowed.in_force().shadow_tables().get().is_none());
}

fn told(engine: &InProcess) -> Vec<ShadowCount> {
    let mut told = Vec::new();
    let number = engine.shadow_counts(|count| told.push(count));
    assert_eq!(number, engine.applied(), "the document's own number");
    told
}

fn counts_of(binding: u32, side: ShadowSide, counts: [u64; 4]) -> Vec<ShadowCount> {
    let counts = ShadowKind::ALL.into_iter().zip(counts);
    let count = |(kind, count)| ShadowCount {
        binding,
        side,
        kind,
        count,
    };
    counts.map(count).collect()
}

#[test]
fn a_host_is_told_each_count_of_a_binding_that_names_a_shadow_and_zeros_too() {
    let list = pool(3);
    let ahead = |document: &mut PolicySpec| {
        let mut ahead = document.bindings[0].clone();
        ahead.matcher.model = "another-model".into();
        ahead.compare = None;
        document.bindings.insert(0, ahead);
    };
    let (engine, _) = bed_of("random", Rule::Place(0), Some(Rule::Place(1)), ahead);
    assert_eq!(told(&engine), counts_of(1, ShadowSide::Single, [0; 4]));
    assert!(
        engine.in_force().shadow_tables().get().is_none(),
        "no table"
    );
    for seed in 0..3 {
        let _ = placed(&engine, &list, request(seed));
    }
    assert_eq!(
        told(&engine),
        counts_of(1, ShadowSide::Single, [0, 3, 0, 0])
    );
    assert_eq!(kinds_at(&engine, 1), [0, 3, 0, 0]);

    let (unshadowed, _) = bed_of("random", Rule::Place(0), None, |_| {});
    let _ = placed(&unshadowed, &list, request(7));
    assert_eq!(told(&unshadowed), []);
    let number = |engine: &InProcess| engine.shadow_counts(|_| {});
    assert_eq!(number(&engine), number(&engine));
    assert_ne!(number(&engine), number(&unshadowed));
}

fn grown(engine: &InProcess, last: &mut ShadowsRead) -> [u64; 4] {
    let (mut grown, mut told) = ([0; 4], 0);
    let held = engine.spec();
    held.under(engine).shadow_growth(last, |count, grew| {
        assert_eq!((count.binding, count.side), (0, ShadowSide::Single));
        grown[count.kind.index()] = grew;
        told += 1;
    });
    assert_eq!(told, 4, "each kind is told");
    grown
}

#[test]
fn a_hosts_record_of_its_reads_tells_what_each_shadow_count_grew_by() {
    let list = pool(3);
    let (engine, _) = bed(Rule::Place(0), Rule::Place(1));
    let mut last = ShadowsRead::default();
    assert_eq!(grown(&engine, &mut last), [0; 4], "nothing counted yet");
    for seed in 0..2 {
        let _ = placed(&engine, &list, request(seed));
    }
    assert_eq!(grown(&engine, &mut last), [0, 2, 0, 0]);
    assert_eq!(grown(&engine, &mut last), [0; 4], "nothing between");
    let _ = placed(&engine, &list, request(2));
    assert_eq!(grown(&engine, &mut last), [0, 1, 0, 0]);

    let (live, shadow) = (Rule::Place(0), Some(Rule::Place(1)));
    let (document, stages, _) = bed_document("random", live, shadow, |_| {});
    let applied = engine.apply(spec_at(2, document, &stages));
    applied.expect("a number above the standing one");
    let _ = placed(&engine, &list, request(7));
    assert_eq!(kinds(&engine), [0, 1, 0, 0], "the new document's own");
    assert_eq!(grown(&engine, &mut last), [0, 1, 0, 0], "added whole");
    assert_eq!(grown(&engine, &mut last), [0; 4]);

    let mut other = ShadowsRead::default();
    assert_eq!(grown(&engine, &mut other), [0, 1, 0, 0], "its own start");
    for fallen in counts_of(0, ShadowSide::Single, [0; 4]) {
        assert_eq!(other.grew(fallen), 0, "a count that read less");
    }
}

#[test]
fn a_pairs_binding_is_told_by_each_side_that_names_a_shadow() {
    let shadowing = |named: &[(&str, &str)]| {
        let pair = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = pair.expect("the pair presets");
        for (side, twin) in named {
            let twin_of = document.profiles[*side].clone();
            document.profiles.insert((*twin).into(), twin_of);
        }
        let sides = named
            .iter()
            .map(|(side, twin)| ((*side).into(), (*twin).into()));
        document.bindings[0].compare = Some(ShadowSpec::Sides(sides.collect()));
        engine_of(document, &StageRegistry::builtin())
    };
    let zeros = |sides: &[ShadowSide]| {
        let rows = sides.iter().map(|side| counts_of(0, *side, [0; 4]));
        rows.collect::<Vec<_>>().concat()
    };
    let (prefill, decode) = (("prefill", "twin"), ("decode", "other-twin"));
    let later = [ShadowSide::Decode, ShadowSide::DecodeAgain];
    assert_eq!(told(&shadowing(&[prefill])), zeros(&[ShadowSide::Prefill]));
    assert_eq!(told(&shadowing(&[decode])), zeros(&later));
    let both = [ShadowSide::Prefill, later[0], later[1]];
    let engine = shadowing(&[prefill, decode]);
    assert_eq!(told(&engine), zeros(&both));

    let document = engine.in_force();
    let tables = document.shadow_tables();
    let tables = tables.get_or_init(Box::<ShadowCounts>::default);
    let mut written = Vec::new();
    for (side, tens) in both.into_iter().zip([10, 20, 30]) {
        for (kind, count) in ShadowKind::ALL.into_iter().zip(tens..) {
            tables.of(0, side, kind).store(count, Ordering::Relaxed);
        }
        written.push(counts_of(0, side, [tens, tens + 1, tens + 2, tens + 3]));
    }
    assert_eq!(told(&engine), written.concat());
    let labels = ShadowSide::ALL.map(ShadowSide::as_str);
    assert_eq!(labels, ["single", "prefill", "decode", "decode-again"]);
}

#[test]
fn the_bindings_from_the_sixteenth_on_are_told_as_one_row() {
    let list = pool(3);
    let eighteen = |document: &mut PolicySpec| {
        let shadowed = document.bindings.pop().expect("the preset's binding");
        for at in 0..18 {
            let mut binding = shadowed.clone();
            if at != 16 {
                binding.matcher.model = format!("model-{at}");
            }
            if ![2, 15, 16].contains(&at) {
                binding.compare = None;
            }
            document.bindings.push(binding);
        }
    };
    let (engine, _) = bed_of("random", Rule::Place(0), Some(Rule::Place(1)), eighteen);
    for seed in 0..2 {
        let _ = placed(&engine, &list, request(seed));
    }
    let rows = [
        counts_of(2, ShadowSide::Single, [0; 4]),
        counts_of(15, ShadowSide::Single, [0, 2, 0, 0]),
    ];
    assert_eq!(told(&engine), rows.concat());
}

#[test]
fn a_binding_behind_the_sixteenth_that_alone_names_a_shadow_is_told() {
    let list = pool(3);
    let eighteen = |document: &mut PolicySpec| {
        let shadowed = document.bindings.pop().expect("the preset's binding");
        for at in 0..18 {
            let mut binding = shadowed.clone();
            if at != 16 {
                binding.matcher.model = format!("model-{at}");
                binding.compare = None;
            }
            document.bindings.push(binding);
        }
    };
    let (engine, _) = bed_of("random", Rule::Place(0), Some(Rule::Place(1)), eighteen);
    let last_row = |counts| counts_of(15, ShadowSide::Single, counts);
    assert_eq!(told(&engine), last_row([0; 4]), "zeros ahead of a decision");
    for seed in 0..2 {
        let _ = placed(&engine, &list, request(seed));
    }
    assert_eq!(told(&engine), last_row([0, 2, 0, 0]));
}

type Opens = Arc<Mutex<Vec<(u32, Vec<u32>)>>>;

const FRAME: u32 = 20_000;

#[derive(Debug)]
struct Framed {
    name: &'static str,
    opens: Opens,
}

impl DecisionScope for Framed {
    fn open(&self, facts: &RequestFacts<'_>, rows: &[Candidate], _: &PoolFacts<'_>) {
        if self.name == "waits" {
            thread::sleep(Duration::from_micros(u64::from(FRAME) * 3 / 2));
            return;
        }
        let stalled = rows.iter().filter(|row| row.health.stalled);
        let stalled = stalled.map(|row| row.position).collect();
        self.opens.lock().push((facts.budget_micros, stalled));
    }

    fn close(&self) {}

    fn frame_micros(&self) -> u32 {
        FRAME
    }
}

impl Filter for Framed {
    fn name(&self) -> &'static str {
        self.name
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        self.name == "framed-by-row"
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

fn framed_into(stages: &mut StageRegistry) -> Opens {
    let opens = Opens::default();
    for name in ["framed", "waits", "framed-by-row"] {
        let kept = Arc::clone(&opens);
        let added = stages.filter(name, move || {
            Box::new(Framed {
                name,
                opens: Arc::clone(&kept),
            })
        });
        added.expect("a free name");
    }
    opens
}

fn framed_stages() -> (StageRegistry, Opens) {
    let mut stages = StageRegistry::builtin();
    let opens = framed_into(&mut stages);
    (stages, opens)
}

fn framed_document(preset: &str, waits: bool) -> PolicySpec {
    let mut twin = profile_of(preset);
    twin.filter.push("framed".into());
    let mut document = with_shadow_profile(preset, twin);
    if waits {
        let own = document.profiles.get_mut(preset);
        let own = own.expect("the preset's profile");
        own.filter.push("waits".into());
    }
    document
}

fn handed(opens: &Opens) -> Vec<(u32, Vec<u32>)> {
    std::mem::take(&mut *opens.lock())
}

#[test]
fn a_shadow_that_shows_its_rows_is_asked_once_for_each_request() {
    let list = pool(3);
    let (stages, opens) = framed_stages();
    let engine = engine_of(framed_document("least_load", false), &stages);
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::SameShown)));
    let preset = PolicySpec::preset("least_load").expect("a built-in preset");
    let unshadowed = engine_of(preset, &stages);
    for seed in 0..16 {
        let answer = placed(&engine, &list, request(seed));
        let alone = placed(&unshadowed, &list, request(seed));
        assert_eq!(answer, alone, "seed {seed}");
    }
    let handed = handed(&opens);
    assert_eq!(handed.len(), 16, "one open a request");
    let widest = |(budget, _): &(u32, Vec<u32>)| *budget > u32::MAX / 2;
    assert!(handed.iter().all(widest), "{handed:?}");
    let said = kinds(&engine);
    assert_eq!((said.iter().sum::<u64>(), said[3]), (16, 0), "{said:?}");
}

#[test]
fn a_request_without_the_frame_left_skips_a_shadow_that_shows_its_rows() {
    let list = pool(3);
    let (stages, opens) = framed_stages();
    let floor = u32::try_from(SHADOW_FLOOR.as_micros()).expect("a floor in microseconds");
    let budgeted = |micros: u32| {
        let mut stated = request(7);
        stated.facts.budget_micros = micros;
        stated
    };
    let wide = 60_000_000;
    let engine = engine_of(framed_document("least_load", false), &stages);
    let short = placed(&engine, &list, budgeted(floor + FRAME - 1));
    assert!(handed(&opens).is_empty(), "the frame is not left");
    assert_eq!(kinds(&engine), [0, 0, 0, 1]);
    let asked = placed(&engine, &list, budgeted(wide));
    assert_eq!(first(&asked), first(&short), "the live answer");
    let under = handed(&opens);
    assert_eq!(under.len(), 1);
    assert!((FRAME..=wide - floor).contains(&under[0].0), "{under:?}");
    assert_eq!(kinds(&engine)[3], 1, "no second skip");

    let waiting = engine_of(framed_document("least_load", true), &stages);
    let held = floor + 2 * FRAME;
    let _ = placed(&waiting, &list, budgeted(held));
    assert!(
        handed(&opens).is_empty(),
        "the live decision spent the frame"
    );
    assert_eq!(kinds(&waiting), [0, 0, 0, 1]);
    let _ = placed(&waiting, &list, budgeted(wide));
    assert_eq!(handed(&opens).len(), 1);
    assert_eq!(kinds(&waiting)[3], 1, "no second skip");
}

#[test]
fn a_shadow_that_shows_its_rows_is_shown_a_veto_written_into_the_rows() {
    let list = pool(4);
    let (stages, opens) = framed_stages();
    let engine = engine_of(framed_document("least_load", false), &stages);
    let preset = PolicySpec::preset("least_load").expect("a built-in preset");
    let unshadowed = engine_of(preset, &stages);
    let vetoed = |seed: u64| {
        let mut stated = request(seed);
        stated.constraints.stalled = &[1, 3];
        stated.constraints.held = &[3];
        stated
    };
    for seed in 0..8 {
        let answer = first(&placed(&engine, &list, vetoed(seed)));
        assert!([0, 2].contains(&answer), "seed {seed}: {answer}");
        let alone = first(&placed(&unshadowed, &list, vetoed(seed)));
        assert_eq!(answer, alone, "seed {seed}");
    }
    let handed = handed(&opens);
    assert_eq!(handed.len(), 8, "asked under the veto");
    let shown = |(_, stalled): &(u32, Vec<u32>)| stalled == &[1, 3];
    assert!(handed.iter().all(shown), "{handed:?}");
    assert_eq!(kinds(&engine)[3], 0, "none skipped");
}

#[test]
fn a_shadow_that_shows_its_rows_and_sheds_is_counted_beside_the_live_answer() {
    let list = pool(3);
    let framed = |document: &mut PolicySpec| {
        let twin = document.profiles.get_mut("twin");
        let twin = twin.expect("the shadow profile");
        twin.filter.push("framed".into());
    };
    let (live, shadow) = (Rule::Place(0), Some(Rule::Nobody));
    let (document, mut stages, seen) = bed_document("random", live, shadow, framed);
    let opens = framed_into(&mut stages);
    let engine = engine_of(document, &stages);
    let (unshadowed, _) = bed_of("random", Rule::Place(0), None, |_| {});
    let answer = placed(&engine, &list, request(7));
    assert_eq!(answer, placed(&unshadowed, &list, request(7)));
    assert_eq!(handed(&opens).len(), 1, "the shadow was asked");
    assert_eq!(seen.shadows(), 1);
    assert_eq!(kinds(&engine), [0, 0, 1, 0], "another outcome, counted");
}

#[test]
fn a_shadow_that_shows_its_rows_under_another_test_is_skipped_inside_a_lent_placement_map() {
    let (stages, opens) = framed_stages();
    let mut document = hashed_document(None);
    let live = document.profiles.get_mut("cache_aware");
    let live = live.expect("the preset's profile");
    live.pick = "best".into();
    for stage in &mut live.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(params)) = stage {
            params.decay = Some(0.5);
        }
    }
    let mut twin = live.clone();
    twin.filter.push("framed-by-row".into());
    twin.pick = PickStage::Best(BestParams { sample: 2 }).into();
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
    let (engine, _) = lending_map_of(spec_at(1, document, &stages));
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::SameShown)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let sent = |tokens: &[u32]| {
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut asked = request(7);
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            key: Some(tokens),
            ..Asks::of(asked, Some(&members))
        };
        let answered = engine.decide_under(GatewayId::LOCAL, &asks, now);
        let _ = answered.expect("an answer").whole();
        (kinds(&engine), handed(&opens).len())
    };
    let reaches: Vec<u32> = (0..256).collect();
    let skipped = sent(&reaches);
    assert_eq!(skipped, ([0, 0, 0, 1], 0), "a boundary reached: no scope");
    let (short, opened) = sent(&reaches[..32]);
    let ran = (short.iter().sum::<u64>(), short[3], opened);
    assert_eq!(ran, (2, 1, 1), "no boundary reached: {short:?}");
}
