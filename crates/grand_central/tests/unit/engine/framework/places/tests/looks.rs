//! When a hard filter empties this single pool, only vetoes at held places can trigger fallback.
//! These passes ignore the tried list. A liveness veto can come from a row or the host mask.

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
    stages::filters::{HasCapacity, Healthy, NotOverloaded},
};

/// Put this filter first so calls divided by the number of held places count passes.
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

/// A hard filter can benefit from an overload lift even if it did not set the veto.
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

fn engine_of(filters: Vec<Box<dyn Filter>>) -> Engine {
    let profile = Profile {
        name: "looked".into(),
        filters,
        scorers: vec![],
        picker: Box::new(Random),
    };
    Engine::new(vec![profile], vec![single(None)], 1, Needs::default())
}

fn counting(stock: Vec<Box<dyn Filter>>) -> (Engine, Arc<AtomicU32>) {
    let asked = Arc::new(AtomicU32::new(0));
    let mut filters: Vec<Box<dyn Filter>> = vec![Box::new(Asked(Arc::clone(&asked)))];
    filters.extend(stock);
    (engine_of(filters), asked)
}

/// Neither unhealthy row has a veto the rule can lift.
fn places_not_ready() -> Vec<Candidate> {
    let mut rows = pool(8);
    rows[1].health.healthy = false;
    rows[4].health.healthy = false;
    rows
}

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

/// Overload at one held place lifts the veto for both here. Overload elsewhere cannot trigger it.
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
    let shed = decided(6);
    assert!(
        matches!(&shed, Decision::Shed(shed) if shed.emptied_by == "lifted"),
        "{shed:?}"
    );
    let steered = decided(4);
    let pick = steered.pick().expect("a place takes it");
    assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
    assert!(pick.targets.iter().all(|t| [1, 4].contains(&t.position)));
}

/// This hard filter exposes whether the pass set aside the tried list.
#[derive(Debug)]
struct Untried;

impl Filter for Untried {
    fn name(&self) -> &'static str {
        "untried"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        !facts.tried.contains(&row.id)
    }
}

fn behind_stock(own: Vec<Box<dyn Filter>>) -> Engine {
    let mut filters: Vec<Box<dyn Filter>> = vec![Box::new(Healthy), Box::new(NotOverloaded)];
    filters.extend(own);
    engine_of(filters)
}

fn shed_at(decision: &Decision, stage: &str) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == stage)
}

type Veto = fn(&mut Candidate);

#[test]
fn a_doubt_at_no_place_asks_a_hosts_filter_under_no_lift() {
    let engine = behind_stock(vec![Box::new(Lifted)]);
    let mut scratch = Scratch::new();
    let mut rows = pool(8);
    rows[6].health.stalled = true;
    let cx = stating(&[1, 4]);
    let by_bit = engine.decide(&facts(1), &of(&rows), &rows, &cx, &mut scratch);
    assert!(shed_at(&by_bit, "lifted"), "{by_bit:?}");
    let rows = pool(8);
    let masked = Constraints {
        stalled: &[6],
        ..stating(&[1, 4])
    };
    let by_mask = engine.decide(&facts(1), &of(&rows), &rows, &masked, &mut scratch);
    assert!(shed_at(&by_mask, "lifted"), "{by_mask:?}");
}

#[test]
fn a_veto_at_no_place_sets_no_tried_list_aside() {
    let engine = behind_stock(vec![Box::new(Untried)]);
    let vetoes: [(&str, Veto); 3] = [
        ("none", |_| {}),
        ("over its thresholds", |row| row.health.overloaded = true),
        ("doubted", |row| row.health.stalled = true),
    ];
    for (veto, set) in vetoes {
        let mut rows = pool(8);
        set(&mut rows[6]);
        let gone = [rows[1].id, rows[4].id];
        let request = RequestFacts {
            attempt: 1,
            tried: &gone,
            ..facts(1)
        };
        let (cx, mut scratch) = (stating(&[1, 4]), Scratch::new());
        let decision = engine.decide(&request, &of(&rows), &rows, &cx, &mut scratch);
        assert!(shed_at(&decision, "untried"), "{veto}: {decision:?}");
    }
}

/// A spurious overload lift would let both rows past `Lifted` and blame `HasCapacity` instead.
#[test]
fn a_shed_names_the_stage_that_refused_the_places() {
    let engine = behind_stock(vec![Box::new(Lifted), Box::new(HasCapacity)]);
    let mut rows = pool(8);
    rows[6].health.overloaded = true;
    rows[1].has_capacity = false;
    rows[4].has_capacity = false;
    let (cx, mut scratch) = (stating(&[1, 4]), Scratch::new());
    let decision = engine.decide(&facts(1), &of(&rows), &rows, &cx, &mut scratch);
    assert!(shed_at(&decision, "lifted"), "{decision:?}");
}
