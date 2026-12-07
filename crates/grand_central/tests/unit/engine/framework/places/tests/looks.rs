//! The looks of the rule for a list a hard filter leaves nobody of, over a
//! list a request is held to places of: each reads the rows at the places
//! and opens a pass for a veto one of those rows carries.

use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc,
};

use super::{facts, of, pool, single, stating};
use crate::{
    document::spec::Needs,
    engine::{
        decision::{Decision, LiftedVeto},
        framework::{Engine, Filter, Profile},
        view::{Candidate, Constraints, RequestFacts},
        Scratch,
    },
    policies::random::Random,
    stages::filters::{Healthy, NotOverloaded},
};

/// A host's filter that keeps every row and counts the rows it is asked
/// about. Listed first, it is asked of each row a pass opens its set with:
/// its count over the places says how many passes ran.
#[derive(Debug)]
struct Asked(Arc<AtomicU32>);

impl Filter for Asked {
    fn name(&self) -> &'static str {
        "asked"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        true
    }
}

/// A host's hard filter that keeps a row in a pass that lifts the overload
/// veto and in no other: what a pass of the rule can gain a request beside
/// the veto it lifts.
#[derive(Debug)]
struct Lifted;

impl Filter for Lifted {
    fn name(&self) -> &'static str {
        "lifted"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, cx: &Constraints<'_>) -> bool {
        cx.overload_lifted
    }
}

/// An engine of one profile under the `random` picker: `filters` in the
/// order given.
fn engine_of(filters: Vec<Box<dyn Filter>>) -> Engine {
    let profile = Profile {
        name: "looked".into(),
        filters,
        scorers: vec![],
        picker: Box::new(Random),
    };
    Engine::new(vec![profile], vec![single(None)], 1, Needs::default())
}

/// [`engine_of`] with the counting filter ahead of `stock`.
fn counting(stock: Vec<Box<dyn Filter>>) -> (Engine, Arc<AtomicU32>) {
    let asked = Arc::new(AtomicU32::new(0));
    let mut filters: Vec<Box<dyn Filter>> = vec![Box::new(Asked(Arc::clone(&asked)))];
    filters.extend(stock);
    (engine_of(filters), asked)
}

/// Eight rows of which the two at the places 1 and 4 are not ready: no
/// veto the rule lifts stands on them.
fn places_not_ready() -> Vec<Candidate> {
    let mut rows = pool(8);
    rows[1].health.healthy = false;
    rows[4].health.healthy = false;
    rows
}

/// A request held to two places whose workers are not ready is shed behind
/// one pass over them. A worker at no place that carries the doubt alone
/// would be gained by no lift: the rule opens no pass for it.
#[test]
fn a_doubted_worker_at_no_place_opens_no_pass_of_the_rule() {
    let (engine, asked) = counting(vec![Box::new(Healthy), Box::new(NotOverloaded)]);
    let mut rows = places_not_ready();
    rows[6].health.stalled = true;
    let (cx, mut scratch) = (stating(&[1, 4]), Scratch::new());
    let decision = engine.decide(&facts(1), &of(&rows), &rows, &cx, &mut scratch);
    assert!(decision.pick().is_none(), "{decision:?}");
    assert_eq!(asked.load(Ordering::Relaxed), 2, "one pass over the places");
}

/// So is one whose worker at no place stands in the host's mask: the mask
/// doubts a row the request may take, or opens no pass.
#[test]
fn a_worker_at_no_place_in_the_hosts_mask_opens_no_pass_of_the_rule() {
    let (engine, asked) = counting(vec![Box::new(Healthy), Box::new(NotOverloaded)]);
    let rows = places_not_ready();
    let cx = Constraints {
        stalled: &[6],
        ..stating(&[1, 4])
    };
    let decision = engine.decide(&facts(1), &of(&rows), &rows, &cx, &mut Scratch::new());
    assert!(decision.pick().is_none(), "{decision:?}");
    assert_eq!(asked.load(Ordering::Relaxed), 2, "one pass over the places");
}

/// Under a profile that lists the overload veto ahead of the health stage,
/// a worker at no place that is over its thresholds opens no pass that
/// lifts that veto.
#[test]
fn a_worker_over_its_thresholds_at_no_place_opens_no_pass_of_the_rule() {
    let (engine, asked) = counting(vec![Box::new(NotOverloaded), Box::new(Healthy)]);
    let mut rows = places_not_ready();
    rows[6].health.overloaded = true;
    let (cx, mut scratch) = (stating(&[1, 4]), Scratch::new());
    let decision = engine.decide(&facts(1), &of(&rows), &rows, &cx, &mut scratch);
    assert!(decision.pick().is_none(), "{decision:?}");
    assert_eq!(asked.load(Ordering::Relaxed), 2, "one pass over the places");
}

/// Where a place's own worker carries the doubt, the rule's pass is opened
/// and takes it: two passes over the two places.
#[test]
fn a_doubted_worker_at_a_place_opens_the_rules_pass() {
    let (engine, asked) = counting(vec![Box::new(Healthy), Box::new(NotOverloaded)]);
    let mut rows = pool(8);
    rows[1].health.healthy = false;
    rows[4].health.stalled = true;
    let (cx, mut scratch) = (stating(&[1, 4]), Scratch::new());
    let decision = engine.decide(&facts(1), &of(&rows), &rows, &cx, &mut scratch);
    let pick = decision.pick().expect("the doubted place takes it");
    assert_eq!(pick.targets.iter().next().map(|t| t.position), Some(4));
    assert_eq!(pick.trace.lifted, LiftedVeto::Liveness);
    assert_eq!(asked.load(Ordering::Relaxed), 4, "the pass and the rule's");
}

/// A pass that lifts the overload veto is opened for a worker at a place
/// that is over its thresholds, and for no worker at no place. A host's own
/// hard filter that answers by the lift is asked so in the first alone: a
/// request whose places hold no worker over its thresholds is shed where
/// that filter emptied them, whatever a worker at no place carries.
#[test]
fn a_hosts_filter_is_asked_under_a_lifted_veto_for_a_places_own_worker_alone() {
    let filters = || -> Vec<Box<dyn Filter>> {
        vec![Box::new(Healthy), Box::new(NotOverloaded), Box::new(Lifted)]
    };
    let decided = |over: usize| {
        let mut rows = pool(8);
        rows[over].health.overloaded = true;
        let (cx, mut scratch) = (stating(&[1, 4]), Scratch::new());
        engine_of(filters()).decide(&facts(1), &of(&rows), &rows, &cx, &mut scratch)
    };
    // The worker over its thresholds is at no place: no pass lifts the
    // veto, and the host's filter keeps no place.
    let shed = decided(6);
    assert!(
        matches!(&shed, Decision::Shed(shed) if shed.emptied_by == "lifted"),
        "{shed:?}"
    );
    // It is at a place: the pass that lifts the veto keeps both places.
    let steered = decided(4);
    let pick = steered.pick().expect("a place takes it");
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert!(pick.targets.iter().all(|t| [1, 4].contains(&t.position)));
}
