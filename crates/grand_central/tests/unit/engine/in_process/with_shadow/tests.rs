//! The cases of a shadow profile's decision after a single decision in a
//! gateway's own process: each made through the engine's own entry, over a
//! list of worker objects. A shadow's answer is counted and never served:
//! the answer a request is given is the live profile's whole decision.
//! Where that decision draws by the request's seed it is held to the one
//! the same document gives with no shadow named. A rotation's whole
//! decision takes its list's own turn, the one a pick alone takes.
//!
//! The classic router asks the one policy of a request's model
//! (`select_pass`, model_gateway/src/routers/common/placement.rs) and
//! runs no second one beside it. So a shadow's
//! count is the engine's own answer in every case here, and what the
//! request is served is not changed by it.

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
        answered, decided, hashed_document, lending, lending_map_of, lending_under, pool, Asks,
        MODEL,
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

/// A first attempt of [`MODEL`] that states nothing but its seed.
fn request<'a>(seed: u64) -> Request<'a> {
    let mut request = single::tests::request();
    request.facts.seed = seed;
    request
}

/// The whole decision of `request` over a value `engine` makes of `list`.
fn placed(engine: &InProcess, list: &Arc<[Arc<dyn Worker>]>, request: Request<'_>) -> Decision {
    let members = PublishedList::new(Arc::clone(list));
    decided(engine, &Asks::of(request, Some(&members))).decision
}

/// The first target of a decision's pick, by its place in the list.
fn first(decision: &Decision) -> u32 {
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

/// The engine's counts of the first binding's shadow decisions: agreed,
/// another target, another outcome, skipped.
fn kinds(engine: &InProcess) -> [u64; 4] {
    kinds_at(engine, 0)
}

/// [`kinds`] of the binding at `binding`.
fn kinds_at(engine: &InProcess, binding: u32) -> [u64; 4] {
    engine.shadow_kinds(binding)
}

impl InProcess {
    /// The counts of the shadows beside the single requests of the binding
    /// at `binding`, read as a host is told them ([`Self::shadow_counts`]):
    /// agreed, another target, another outcome, skipped. Zeros for a
    /// binding that names no shadow. The one helper of the crate's cases.
    pub(crate) fn shadow_kinds(&self, binding: u32) -> [u64; 4] {
        let mut kinds = [0; 4];
        let _ = self.shadow_counts(|count| {
            if (count.binding, count.side) == (binding, ShadowSide::Single) {
                kinds[count.kind.index()] = count.count;
            }
        });
        kinds
    }

    /// The counts of the shadows beside the pairs of each binding that
    /// names one, read as a host is told them ([`Self::shadow_counts`]):
    /// the prefill's and the decode's beside a first decision, then the
    /// decode's beside a decode decided again. Each is agreed, another
    /// target, another outcome, skipped. A host is told no count of a
    /// binding that names no shadow.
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

/// The engine of `document`, under the first generation.
fn engine_of(document: PolicySpec, stages: &StageRegistry) -> InProcess {
    InProcess::new(spec_at(1, document, stages))
}

/// `document` as applied under the generation `number`.
fn spec_at(number: u64, mut document: PolicySpec, stages: &StageRegistry) -> AppliedSpec {
    document.generation = number;
    let spec = AppliedSpec::validate_in(&document, stages, &[]);
    spec.expect("the document validates")
}

/// `preset`'s document with the profile `twin` named as its binding's
/// shadow. The name sorts after every preset's own, so the live profile
/// keeps its position in the document, and a decision's trace names it as
/// it does with no shadow.
fn with_shadow_profile(preset: &str, twin: ProfileSpec) -> PolicySpec {
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    document
}

/// The one profile of `preset`'s document.
fn profile_of(preset: &str) -> ProfileSpec {
    let document = PolicySpec::preset(preset).expect("a built-in preset");
    let profile = document.profiles.into_values().next();
    profile.expect("the preset's profile")
}

/// What a case's picker does with a decision.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Rule {
    /// Takes the row at this place among the rows kept, and the row behind
    /// it as its alternate.
    Place(usize),
    /// Takes nobody: its profile declines.
    Nobody,
    /// Panics.
    Panics,
    /// Takes the first row kept and the row behind it, and panics where
    /// it hears the issue of a lease.
    IssuePanics,
}

/// What the stages of a case heard of the leases issued: the stage, and
/// the worker its lease books, by its id.
pub(crate) type Heard = Arc<Mutex<Vec<(&'static str, WorkerId)>>>;

/// A picker under a case's rule. It counts the decisions it picks for and
/// those that hand it affinity rows, and keeps the lease issues it hears.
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

/// What a case reads of its two pickers: the live profile's and the shadow
/// profile's.
#[derive(Default)]
struct Seen {
    /// The decisions that asked each picker.
    asked: [Arc<AtomicU64>; 2],
    /// Those of them that handed it named rows.
    named: [Arc<AtomicU64>; 2],
    heard: Heard,
}

impl Seen {
    /// The stages that hold the two pickers, under the names `takes-live`
    /// and `takes-shadow`.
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

    /// How many decisions asked the shadow profile's picker.
    fn shadows(&self) -> u64 {
        self.asked[1].load(Ordering::Relaxed)
    }
}

/// The engine of `preset`'s document with the picker `live` in its pick's
/// place and, where `shadow` names a rule, a second profile of the same
/// stages under that picker as its binding's shadow. `edit` has the
/// document before it is validated.
fn bed_of(
    preset: &str,
    live: Rule,
    shadow: Option<Rule>,
    edit: impl FnOnce(&mut PolicySpec),
) -> (InProcess, Seen) {
    let (document, stages, seen) = bed_document(preset, live, shadow, edit);
    (engine_of(document, &stages), seen)
}

/// The document of [`bed_of`]'s engine, the stages it names, and what they
/// see.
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

/// [`bed_of`] under the `random` preset's stages, with a shadow.
fn bed(live: Rule, shadow: Rule) -> (InProcess, Seen) {
    bed_of("random", live, Some(shadow), |_| {})
}

/// A shadow that picks another worker is counted as one, and the answer is
/// the live profile's: the decision given beside a shadow that agrees, and
/// the one the document gives with no shadow. One lease is issued, on the
/// live pick's worker, and the stages of both profiles hear that issue and
/// no other.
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

/// A kept decision's record holds what its shadow said and the worker the
/// shadow picked first. The document keeps every pick of a request that an
/// id names. The live profile takes the first worker of the list and the
/// shadow the second. The record names the second as the shadow's target.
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

/// The shadow decisions are counted under the document that made them: a
/// document put in force on the running engine starts its count at zero,
/// and counts its own.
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

/// A shadow that sheds leaves the live pick as it was decided. A live
/// decision that sheds is answered as its shed, with no lease, whatever its
/// shadow picks. Each is counted as another outcome.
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

/// A request that states what no stage here runs is refused under that
/// stage's name, as it is where no shadow is named. No profile decided it:
/// the shadow's picker does not run, and no shadow decision is counted.
/// A request whose demand no worker of the list meets is shed ahead of
/// the decision alike, under the demand's stage.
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
    // The list's host said nothing of its workers: none takes images.
    let mut demanding = request(7);
    demanding.constraints.demands = Demands {
        vision: true,
        ..Demands::default()
    };
    assert_eq!(shed(demanding), Ok((ShedReason::NoEndpoints, "vision")));
    assert_eq!(seen.shadows(), 0);
    assert_eq!(kinds(&engine), [0; 4]);
}

/// A request with less than the floor of its stated budget keeps it for its
/// answer: its shadow profile does not run, and is counted as skipped. At
/// the floor, and with no budget stated, the shadow profile runs. The
/// answer is the same each time.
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

/// A shadow that panics costs its request nothing: the answer and its lease
/// are the live decision's, the fault is counted with the engine's, no
/// shadow decision is counted, and the next request is decided.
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

/// A shadow decision is counted behind the issue of its live decision's
/// lease. A stage that panics at that issue is held and counted with the
/// words a stage did not hear: the request keeps its decision and its
/// lease, no fault is counted, and the shadow that ran beside it is counted
/// as beside any decision. Before, the request had no decision and its
/// shadow counted nothing.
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
    // The shadow's picker takes the row behind the live pick's.
    assert_eq!(kinds(&engine), [0, 1, 0, 0]);
    // The live profile's stage panicked: the stage behind it heard nothing.
    assert!(seen.heard.lock().is_empty());
}

/// The entry that issues no lease runs a binding's shadow behind the live
/// decision, as the leasing entry does, and answers what the shadow said
/// beside the live profile's whole decision: its binding, how it compares
/// and its first target. No id is taken and no stage hears an issue. The
/// leasing entry of an engine made alike gives the same decision.
#[test]
fn a_decision_without_a_lease_answers_what_its_shadow_said() {
    let list = pool(3);
    let (engine, seen) = bed(Rule::Place(0), Rule::Place(1));
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(7), Some(&members));
    let answer = engine.decide_without_lease(&asks, Instant::now());
    let (alone, said) = answer.expect("a decision");
    assert_eq!(seen.shadows(), 1, "the shadow profile ran");
    // The shadow's picker takes the row behind the live pick's: the live
    // pick's alternate.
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

/// What a shadow said beside a decision with no lease is counted when the
/// entry's caller says so, and not before: the caller counts behind its own
/// filing of the lease, as the leasing entry counts behind its issue. One
/// call counts one shadow decision, and a caller whose filing failed calls
/// nothing. A decision that had no shadow hands none back, and counting
/// that allocates no table.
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

    // A filing that failed: the word is dropped, and nothing more counts.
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

/// Under a document that matches by a fact of the request a shadow is its
/// binding's, and the entry that issues no lease answers its word as the
/// leasing entry counts it: the entry a controller's deciding thread asks.
/// Here long prompts are the first binding's, which names no shadow, and
/// every other request is the second's, which names one. A short prompt's
/// decision answers the shadow's word under the second binding's position,
/// and its caller counts it there. A long prompt's answers none. The
/// leasing entry counts a short prompt's shadow by itself, under the same
/// position.
#[test]
fn a_shadow_beside_a_request_match_is_answered_by_the_entry_that_issues_no_lease() {
    let text = r#"{"apiVersion":"smg.policy/v1",
        "profiles":{
          "live":{"filter":["healthy"],"pick":"round-robin"},
          "rest":{"filter":["healthy"],"pick":"round-robin"},
          "twin":{"filter":["healthy"],"pick":"random"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"rest"},
          {"match":{"model":"*"},"profile":"live","shadow":"twin"}]}"#;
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

    // The leasing entry counts by itself.
    let _ = placed(&engine, &list, sized(8, 0));
    let _ = placed(&engine, &list, sized(8, 8));
    assert_eq!((counted(0), counted(1)), (0, 2));
}

/// A shadow's word is counted in the tables of the document its decision
/// ran under, also where another document was put in force between the
/// decision and its caller's filing: the caller counts through the value
/// its decision ran under, as a store's world hands it. The document in
/// force by then holds another binding's tables, and no word of this
/// decision lands there.
#[test]
fn a_shadows_word_is_counted_under_the_document_its_decision_ran_under() {
    let list = pool(3);
    let rules = (Rule::Place(0), Some(Rule::Place(1)));
    let (document, stages, _) = bed_document("random", rules.0, rules.1, |_| {});
    let engine = engine_of(document.clone(), &stages);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(7), Some(&members));
    // The decision's own hold of its document, as a world keeps one.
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

/// A live decision that sheds files no lease, and the entry still answers
/// what its shadow said beside the shed: another outcome, with the shadow's
/// own first target. Its caller counts that all the same, as the leasing
/// entry counts a live shed's shadow.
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

/// A shadow profile decides under its request's own constraints: a worker
/// the host just failed to reach is no pick of the shadow's either. So a
/// shadow that takes the place the live profile takes agrees with it.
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

/// What a shadow said is handed to the caller that counts it: its
/// binding's position, how it compares with the live decision, and the
/// first target of its own pick. Nothing is counted ahead of that caller's
/// issue.
#[test]
fn what_a_shadow_said_names_its_binding_its_kind_and_its_first_target() {
    let list = pool(3);
    let (engine, _) = bed(Rule::Place(0), Rule::Place(1));
    let members = PublishedList::new(Arc::clone(&list));
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    let word = word.expect("the binding's shadow");
    let mut asked = request(7);
    // The request's maker, which names no entry in a token tree.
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
    // The shadow's picker takes the row behind the live pick's: the live
    // pick's alternate.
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

/// Under the floor every profile draws from, a pick of two draws with no
/// shadow and is decided by the whole pass with one, whose records are all
/// written. The two hand out the same workers in the same order at every
/// seed, also where the two drawn tie: the draw leaves the order of the two
/// to the request's own seed, as the pass does. With no load report every
/// worker ties.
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

/// A shadow profile equal to the live one agrees with it on every decision
/// of a run: both read the records written once for the two of them. The
/// answers are the ones the document gives with no shadow, with and without
/// load reports. Over a list this size a profile that draws writes, with no
/// shadow, the records of the workers it draws alone. With a shadow every
/// worker's record is written, and the draw is made over them: the same
/// workers are picked, in the same order.
#[test]
fn a_shadow_equal_to_the_live_profile_agrees_at_every_seed() {
    use crate::engine::framework::DRAW_FROM;

    const WORKERS: usize = 2 * DRAW_FROM;
    let list = pool(WORKERS);
    // Queues of every length, no two workers in a row alike.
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
        // A plain `random` request with no shadow is answered a place: its
        // whole decision is the one the entry that issues no lease makes.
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

/// Round robin's plain request is answered by one pick of its picker, with
/// no request made. Under a binding that names a shadow it is made and
/// takes the whole decision, where its shadow profile runs: the live
/// profile still takes the workers in turn. A binding of the same document
/// that names no shadow keeps its one-pick answer, and its made requests
/// count no shadow decision.
#[test]
fn a_plain_request_of_a_binding_with_a_shadow_takes_the_whole_decision() {
    let stages = StageRegistry::builtin();
    let list = pool(4);
    let mut document = with_shadow_profile("round_robin", profile_of("round_robin"));
    let mut named = document.bindings[0].clone();
    named.matcher.model = "alpha-*".to_owned();
    named.shadow = None;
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

    // The first binding names no shadow: a list of its model is another
    // value, as a gateway's list is one model's.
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

    // A list value keeps the word of its first request's model. A request
    // of the other model over it is answered by the document at its call:
    // no shadow for the first binding's, one for the second binding's.
    let asks = Asks::of(retry, Some(&members));
    assert!(decided(&engine, &asks).decision.pick().is_some());
    assert_eq!(kinds_at(&engine, 1).iter().sum::<u64>(), 8);
    let _ = decided(&engine, &Asks::of(request(7), Some(&other)));
    assert_eq!(kinds_at(&engine, 1).iter().sum::<u64>(), 9);
    assert_eq!(kinds_at(&engine, 0), [0; 4]);
}

/// Round robin under a binding that names a shadow takes its list's workers
/// one after the other, as its one pick does with no shadow named: the
/// whole decision takes the list's own turn at every size, and the shadow's
/// run, a round robin of its own, moves no turn of it. So the list's word
/// moves once a request. The classic router turns the list it is handed
/// whole (`model_gateway/src/policies/round_robin.rs:151`) and runs no
/// second policy beside it.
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

/// Under a hash index and a host that lends no placement map, the default
/// policy's prompt goes back to the worker it was sent to, by the engine's
/// record of sent prefixes. Its shadow writes nothing there: each prompt
/// returns to its live pick at every seed, never to the worker the shadow
/// picked, and every answer is the one the document gives with no shadow.
/// The shadow profile reads no affinity column, so it runs without the
/// rows named for the live one.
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

/// A shadow profile that reads no affinity column, under a live profile
/// that is handed affinity rows, runs without them: the rows would turn a
/// sampling picker's pick to a draw. The live profile's picker is handed
/// the rows at the same decisions.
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

/// A shadow profile that reads the live profile's own rows is handed them:
/// under one sample and one ruling the two are named the same rows, and the
/// shadow's picker sees them at each decision.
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

/// A list keeps one ruling of its warming rows and one record of sent
/// prefixes: the live profile's. A shadow profile of another ruling, or one
/// that reads the record alone where the live profile reads cache events
/// too, does not run. Nor does one that would be handed affinity rows of
/// its own: a profile of another sample, and one that reads who holds the
/// prompt under a live profile that reads no affinity. Each is counted as
/// skipped. A shadow profile of the live profile's own sample and ruling
/// runs over the same rows.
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
        twin.score[0] = ScoreStage::WarmupSlice(slice).into();
    };
    let record = |twin: &mut ProfileSpec| {
        let prefix = PrefixAffinityParams {
            weight: 4.0,
            source: Some(AffinitySource::Predictor),
            ..PrefixAffinityParams::default()
        };
        twin.score[1] = ScoreStage::PrefixAffinity(prefix).into();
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

/// An engine over a host that lends its placement map, under a hash
/// index, whose one binding names a shadow: a copy of the live profile as
/// `turn` leaves it. The live profile's bare picker takes no sample, so
/// its rows are named under a cap that cannot fill, where the shadow's
/// word compares no test: the shadow reads the live profile's rows
/// ([`ShadowRows::Same`]) whatever its filters.
fn lending_with_a_twin(turn: &dyn Fn(&mut ProfileSpec)) -> InProcess {
    let mut document = hashed_document(None);
    let live = document.profiles.get_mut("cache_aware");
    let live = live.expect("the preset's profile");
    live.pick = "best".into();
    let mut twin = live.clone();
    turn(&mut twin);
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    let (engine, _) = lending_under(&document);
    let word = engine.spec().engine().shadow_for(MODEL, Phase::Single);
    assert_eq!(word, Some((0, ShadowRows::Same)));
    engine
}

/// Inside a placement map its host lends, a head stands by the live
/// profile's test of a worker, whatever the profile's sample. A shadow
/// profile of other filters that takes no sample reads the live profile's
/// rows by its word ([`ShadowRows::Same`]), yet its own test could name
/// another head, and no caller names a shadow rows of its own. So for a
/// request that reaches a boundary of the map it is counted as skipped,
/// and nothing is counted as agreed: behind a request the map holds
/// nothing of, behind the same request again, whose head then names its
/// holder, behind a retry of it that tried that holder, and behind the
/// request once more, whose head then names two holders. A request that
/// reaches no boundary is named nobody under either test, and its shadow
/// runs. A shadow of the live profile's own filters runs for every one
/// of them.
#[test]
fn a_shadow_held_to_another_test_is_skipped_inside_a_lent_placement_map() {
    // The counts behind a request of 256 tokens, behind that request
    // again, behind a retry of it, behind the request once more, and
    // behind one of 32 tokens: the document's first boundary stands at 64
    // tokens.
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
        // The worker the request went to then holds five requests where
        // the others hold none: the request goes back to it by the map
        // alone.
        (0..5).for_each(|_| list[holder as usize].increment_load());
        let (again, held) = sent(&reaches, &[]);
        assert_eq!(again, holder, "the head names its holder");
        // A retry that tried the holder leaves it and is written beside
        // it, so the head then names two holders.
        let tried = [worker_id(list[holder as usize].as_ref())];
        let (other, retried) = sent(&reaches, &tried);
        assert_ne!(other, holder, "a retry leaves the worker it tried");
        let (_, two) = sent(&reaches, &[]);
        let (_, short) = sent(&reaches[..32], &[]);
        [missed, held, retried, two, short]
    };
    // Agreed, another target, another outcome, skipped.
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

/// The skip asks whether a shadow is held as its live profile is of the
/// binding the request is decided by, not of the document's first. The
/// binding ahead is another model's, and its shadow holds the live
/// profile's own filters: that one would run. The request's binding names
/// a shadow of other filters. Behind a request that reaches a boundary of
/// the lent map its shadow is counted as skipped, and the binding ahead
/// counts nothing.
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
    ahead.shadow = Some(ShadowSpec::Profile("alike".into()));
    document.bindings[0].shadow = Some(ShadowSpec::Profile("other".into()));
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

/// A lent token tree's match came by no test of the live profile: the
/// tree names the workers that hold the prompt, whatever a filter says of
/// them. So a shadow of other filters that reads the live profile's rows
/// runs behind a request the tree names a holder for, as behind one it
/// names nobody for. The skip reads a head priced by its whole count
/// ([`TreeMatch::counted`]), as a lent placement map's head is priced,
/// and a tree's match is priced by blocks.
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
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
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
    // The prompt goes back to its worker at every seed: the tree's match
    // names that worker.
    let holder = sent(7);
    for seed in 8..16 {
        assert_eq!(sent(seed), holder, "seed {seed}");
    }
    // Agreed, another target, another outcome, skipped.
    let kinds = kinds(&engine);
    assert_eq!((kinds.iter().sum::<u64>(), kinds[3]), (9, 0), "{kinds:?}");
}

/// Rows a request's host named itself came by no test of the live
/// profile: the engine's lookup is passed for them, inside no lent map.
/// So a shadow that reads the live profile's rows runs beside them
/// whatever its filters, and reads those rows. The host states a match
/// priced by its whole count ([`TreeMatch::counted`]), as a lent placement
/// map's head is priced, and names one worker, which holds five requests
/// where the others hold none. The live answer follows that worker and
/// the shadow agrees: a shadow that read no row would leave it. A shadow
/// runs too beside such a match whose host names no holder and beside a
/// match of nothing: what a host names is its own, whatever it holds.
/// Beside two holders, the first away and the second with five requests,
/// the live answer follows the second and the shadow agrees: both read
/// the second row as they read the first.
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
        tree: Some(TreeMatch::head(matched, 256)),
        cap: Cap::Unsaid,
        drawn_reported_mean: 0.0,
        drawn_min_backlog: 0,
        drawn_flags: 0,
    };
    let mut asked = request(7);
    asked.facts.named = Some(named(&holders[..1], 64));
    let decision = decided(&engine, &Asks::of(asked, Some(&members))).decision;
    assert_eq!(first(&decision), 1, "the worker its host named");
    // Agreed, another target, another outcome, skipped.
    assert_eq!(kinds(&engine), [1, 0, 0, 0]);

    // No holder, and a match of nothing.
    let more: [(&[AffinityHolder], u32); 2] = [(&[], 64), (&[], 0)];
    for (ran, (holders, matched)) in (2..).zip(more) {
        let mut asked = request(ran);
        asked.facts.named = Some(named(holders, matched));
        let _ = decided(&engine, &Asks::of(asked, Some(&members)));
        let kinds = kinds(&engine);
        let read = (kinds.iter().sum::<u64>(), kinds[3]);
        assert_eq!(read, (ran, 0), "{kinds:?}");
    }

    // Two holders: the first is away, and the second holds five requests
    // beside two workers that hold none. A decision that read the first
    // row alone, and a shadow that was handed no row, would each take a
    // worker that holds none.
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

/// A fresh key under a sessions rule is the shadow profile's to place too.
/// It reads the sessions as the live decision found them, with no pin, and
/// picks its own worker. The key is pinned where the live answer was sent
/// and nowhere else: its next request stays, and the shadow follows that
/// pin too. The shadow claims no pin of its own.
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

/// Every thread counts its shadow decisions in the engine's one table:
/// four threads' counts are all read by a thread that counted none. A
/// document that names no shadow allocates no table.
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

/// Every count a host is told of `engine` ([`InProcess::shadow_counts`]),
/// in the order it is told them.
fn told(engine: &InProcess) -> Vec<ShadowCount> {
    let mut told = Vec::new();
    let number = engine.shadow_counts(|count| told.push(count));
    assert_eq!(number, engine.applied(), "the document's own number");
    told
}

/// The four counts of one row and side, as a host is told them.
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

/// What a host is told of the counts: the four kinds of the one binding
/// that names a shadow, by its position and beside a single request. They
/// are zeros before the first decision, and reading them allocates no
/// table. Behind three decisions they are the engine's counts. The binding
/// ahead, which names no shadow, is in no count, and a document that names
/// none tells nothing. Each engine answers its own document's number.
#[test]
fn a_host_is_told_each_count_of_a_binding_that_names_a_shadow_and_zeros_too() {
    let list = pool(3);
    let ahead = |document: &mut PolicySpec| {
        let mut ahead = document.bindings[0].clone();
        ahead.matcher.model = "another-model".into();
        ahead.shadow = None;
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

/// What the counts of the first binding's single requests grew by since
/// `last` read them, under the document in force on `engine`
/// (`Loaded::shadow_growth`): agreed, another target, another outcome,
/// skipped. Each kind is told once, a count of zero too.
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

/// A host that shows the counts as series that only rise adds what each
/// count grew by between two reads. Its first read tells every count of
/// the binding with no growth. A read behind it tells what was counted
/// since the read before, and a read with nothing counted between tells
/// none. A document put in force later starts its counts at zero: its one
/// count is told whole, though it reads under the three the record last
/// kept of the document before. A record of its own reads the engine from
/// its own start, and a count that read less would add nothing.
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

/// A pair's binding is told by the sides that name a shadow. Its prefill
/// side is one table. Its decode side is two: beside the pair's first
/// decision, and beside a decode decided again. Each table's counts are
/// told under its own side and kind: here every count of the three tables
/// is written with a number of its own. The four sides are labelled
/// `single`, `prefill`, `decode` and `decode-again`.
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
        document.bindings[0].shadow = Some(ShadowSpec::Sides(sides.collect()));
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

/// The bindings from the sixteenth on count in the last row, and a host is
/// told that row once, behind the rows ahead of it. Here the third, the
/// sixteenth and the seventeenth binding name a shadow, the eighteenth
/// names none, and the requests are the seventeenth's.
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
                binding.shadow = None;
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

/// A binding behind the sixteenth is told in the last row where it alone
/// names a shadow. The scan of the bindings does not end with the rows.
/// Here the seventeenth binding alone names one, the eighteenth names none,
/// and the requests are the seventeenth's.
#[test]
fn a_binding_behind_the_sixteenth_that_alone_names_a_shadow_is_told() {
    let list = pool(3);
    let eighteen = |document: &mut PolicySpec| {
        let shadowed = document.bindings.pop().expect("the preset's binding");
        for at in 0..18 {
            let mut binding = shadowed.clone();
            if at != 16 {
                binding.matcher.model = format!("model-{at}");
                binding.shadow = None;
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

/// What each open of a case's scope was handed: the request's budget, and
/// the places whose own stalled bit was set.
type Opens = Arc<Mutex<Vec<(u32, Vec<u32>)>>>;

/// The frame the scopes of these cases state: twenty milliseconds.
const FRAME: u32 = 20_000;

/// A filter of a host's own build that opens a scope over the rows, as a
/// plugin's stage does, and states [`FRAME`]. It keeps every row. Under
/// the name `framed` it keeps what each open was handed. Under the name
/// `waits` its open takes a frame and a half on the clock and keeps
/// nothing: a live decision's wait for a plugin of its own. Under the name
/// `framed-by-row` it is `framed` that answers row by row, as a host's own
/// stage may and a plugin's does not.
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

/// Adds the stages `framed`, `waits` and `framed-by-row` ([`Framed`]) to
/// `stages`, and answers what the scopes of the two framed ones are handed.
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

/// The crate's own stages with those of [`framed_into`].
fn framed_stages() -> (StageRegistry, Opens) {
    let mut stages = StageRegistry::builtin();
    let opens = framed_into(&mut stages);
    (stages, opens)
}

/// `preset`'s document with a shadow profile of the preset's own stages
/// and the stage `framed`. Under `waits` the binding's own profile holds
/// the stage `waits`.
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

/// What the scopes of a case were handed since the last read.
fn handed(opens: &Opens) -> Vec<(u32, Vec<u32>)> {
    std::mem::take(&mut *opens.lock())
}

/// A shadow profile may hold a stage that shows its rows to a plugin. The
/// engine opens the stage's scope once for each request of the binding,
/// behind the live decision, and the answer is the one the document gives
/// with no shadow. The list's word of such a shadow is its own. With no
/// budget stated the scope is handed the widest one, less what the live
/// decision took and the floor.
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

/// A request waits for a shadow's plugin as it waits for a live one's, and
/// a shadow's answer is only counted. So a shadow profile that shows its
/// rows is asked only of a request that has the plugin's frame left beside
/// the floor: a budget a microsecond short of the two skips it, counted as
/// skipped, however fast the live decision. What is left is read behind
/// the live decision. So a budget that held the frame at the receipt does
/// not hold it behind a live decision that waited a frame and a half for a
/// plugin of its own, and that shadow is skipped too. Under a wide budget
/// each is asked, and handed what is left less the floor.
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

/// A standing veto its host states beside the rows is written into them
/// for a binding whose shadow profile shows its rows: the shadow is asked
/// under the veto, its stage reads the bits in the rows, and the live
/// answer is the one the document gives with no shadow, on a worker the
/// veto leaves.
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

/// A shadow profile that shows its rows and sheds, as one whose plugin
/// fails closed does, has decided: its outcome is counted as another one,
/// and the live answer stands as the document gives it with no shadow.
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

/// Inside a placement map its host lends, a shadow profile that shows its
/// rows to a plugin is held as one that shows none
/// ([`a_shadow_held_to_another_test_is_skipped_inside_a_lent_placement_map`]).
/// The shadow here holds a host's own stage that opens a scope and answers
/// row by row. So it draws first, and beside a scorer that weighs every
/// holder its rows are named under a cap that cannot fill, as the live
/// profile's are: its word is the live rows shown
/// ([`ShadowRows::SameShown`]), which compares no test. Its own test of a
/// row is not known to be the live profile's. So behind a request that
/// reaches a boundary of the map it is counted as skipped, and its scope is
/// not opened. A request that reaches none is named nobody under either
/// test: its shadow runs, and the scope opens once.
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
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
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
