//! Local placement counts the shed it returns, including a refusal of stray encode items.
//! A whole decision from `decide_at` counts its shed on handoff to the host.

use std::{sync::Arc, thread, time::Instant};

use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::Decision,
        decision_engine::{Decided, Plain, Request, RequestMaker},
        in_process::{
            lists::PublishedList,
            task::tests::{url, MODEL},
            LendsLists, WorkerLists,
        },
        view::RequestFacts,
        Demands, EncodeItems, PlaceRequest,
    },
    stages::registry::StageRegistry,
};

fn told(sheds: &Sheds) -> Vec<(ShedReason, &'static str, u64)> {
    let mut rows = Vec::new();
    sheds.told(|reason, name, count| rows.push((reason, name, count)));
    rows
}

/// A name with an address of its own, as a document's stage has one.
fn named(name: String) -> &'static str {
    Box::leak(name.into_boxed_str())
}

/// Show nonzero counts by name in first-shed order (`other` last), then by reason within each name.
#[test]
fn a_shed_counts_under_its_reason_and_its_name() {
    let sheds = Sheds::new();
    assert!(told(&sheds).is_empty(), "nothing counted");
    sheds.count(ShedReason::Deadline, "healthy");
    sheds.count(ShedReason::Saturated, "has-capacity");
    sheds.count(ShedReason::NoEndpoints, "healthy");
    sheds.count(ShedReason::NoEndpoints, "healthy");
    assert_eq!(
        told(&sheds),
        [
            (ShedReason::NoEndpoints, "healthy", 2),
            (ShedReason::Deadline, "healthy", 1),
            (ShedReason::Saturated, "has-capacity", 1),
        ]
    );
}

#[test]
fn one_name_holds_one_row_whatever_its_address() {
    let sheds = Sheds::new();
    sheds.count(ShedReason::NoEndpoints, "healthy");
    sheds.count(ShedReason::NoEndpoints, named("healthy".to_owned()));
    assert_eq!(told(&sheds), [(ShedReason::NoEndpoints, "healthy", 2)]);
}

#[test]
fn a_name_behind_the_sixty_fourth_counts_as_other() {
    let sheds = Sheds::new();
    let names: Vec<_> = (0..NAMES + 6)
        .map(|at| named(format!("stage-{at}")))
        .collect();
    for name in &names {
        sheds.count(ShedReason::Saturated, name);
    }
    sheds.count(ShedReason::Saturated, names[0]);
    let rows = told(&sheds);
    assert_eq!(rows.len(), NAMES + 1, "a row a name, and the last");
    assert_eq!(rows[0], (ShedReason::Saturated, names[0], 2));
    let last = NAMES - 1;
    assert_eq!(rows[last], (ShedReason::Saturated, names[last], 1));
    assert_eq!(rows[NAMES], (ShedReason::Saturated, OTHER, 6));
}

/// A literal `other` shares the overflow row without using a name slot.
#[test]
fn a_stage_named_other_counts_in_the_last_row() {
    let sheds = Sheds::new();
    sheds.count(ShedReason::FlowLimit, named("other".to_owned()));
    for at in 0..=NAMES {
        sheds.count(ShedReason::FlowLimit, named(format!("stage-{at}")));
    }
    let rows = told(&sheds);
    assert_eq!(rows.len(), NAMES + 1);
    assert_eq!(rows[NAMES], (ShedReason::FlowLimit, OTHER, 2));
}

#[test]
fn threads_that_count_a_new_name_at_once_share_its_row() {
    let sheds = Sheds::new();
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..1000 {
                    sheds.count(ShedReason::Saturated, "has-capacity");
                    sheds.count(ShedReason::NoEndpoints, "healthy");
                }
            });
        }
    });
    let mut rows = told(&sheds);
    rows.sort_by_key(|&(_, name, _)| name);
    assert_eq!(
        rows,
        [
            (ShedReason::Saturated, "has-capacity", 8000),
            (ShedReason::NoEndpoints, "healthy", 8000),
        ]
    );
}

#[test]
fn a_shed_taken_back_counts_one_less() {
    let sheds = Sheds::new();
    sheds.count(ShedReason::NoEndpoints, "healthy");
    sheds.count(ShedReason::NoEndpoints, "healthy");
    sheds.take_back(ShedReason::NoEndpoints, named("healthy".to_owned()));
    sheds.take_back(ShedReason::Saturated, "healthy");
    sheds.take_back(ShedReason::NoEndpoints, "has-capacity");
    assert_eq!(told(&sheds), [(ShedReason::NoEndpoints, "healthy", 1)]);

    // Taking back an unseen name must not reserve its place in the order.
    sheds.count(ShedReason::Deadline, "later");
    sheds.count(ShedReason::NoEndpoints, "has-capacity");
    assert_eq!(
        told(&sheds),
        [
            (ShedReason::NoEndpoints, "healthy", 1),
            (ShedReason::Deadline, "later", 1),
            (ShedReason::NoEndpoints, "has-capacity", 1),
        ]
    );
}

/// An extra take-back leaves no debt against the next shed.
#[test]
fn a_take_back_at_zero_stays_at_zero() {
    let sheds = Sheds::new();
    sheds.count(ShedReason::Deadline, "healthy");
    sheds.take_back(ShedReason::Deadline, "healthy");
    sheds.take_back(ShedReason::Deadline, "healthy");
    assert!(told(&sheds).is_empty(), "no count of zero is told");
    sheds.count(ShedReason::Deadline, "healthy");
    assert_eq!(told(&sheds), [(ShedReason::Deadline, "healthy", 1)]);
}

#[test]
fn a_shed_counted_as_other_is_taken_back_there() {
    let sheds = Sheds::new();
    let names: Vec<_> = (0..NAMES + 2)
        .map(|at| named(format!("stage-{at}")))
        .collect();
    for name in &names {
        sheds.count(ShedReason::Saturated, name);
    }
    sheds.count(ShedReason::Saturated, named("other".to_owned()));
    sheds.take_back(ShedReason::Saturated, names[NAMES + 1]);
    sheds.take_back(ShedReason::Saturated, named("other".to_owned()));
    let rows = told(&sheds);
    assert_eq!(rows.len(), NAMES + 1, "a row a name, and the last");
    assert_eq!(rows[NAMES], (ShedReason::Saturated, OTHER, 1));
}

/// A scrape before a take-back sets a floor until the actual count catches up.
#[test]
fn a_scrape_behind_a_take_back_is_told_no_lower_count() {
    let sheds = Sheds::new();
    let healthy = |count: u64| [(ShedReason::NoEndpoints, "healthy", count)];
    sheds.count(ShedReason::NoEndpoints, "healthy");
    sheds.count(ShedReason::NoEndpoints, "healthy");
    assert_eq!(told(&sheds), healthy(2), "the scrape between");
    sheds.take_back(ShedReason::NoEndpoints, "healthy");
    assert_eq!(told(&sheds), healthy(2), "the scrape behind it");
    sheds.count(ShedReason::NoEndpoints, "healthy");
    assert_eq!(told(&sheds), healthy(2), "the next shed is that number");
    sheds.count(ShedReason::NoEndpoints, "healthy");
    assert_eq!(told(&sheds), healthy(3));
}

fn engine() -> &'static InProcess {
    let document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let applied = AppliedSpec::validate_in(&document, &StageRegistry::builtin(), &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// In these cases only sheds contribute to `render_admissions`.
fn page(engine: &InProcess) -> String {
    let mut page = String::new();
    engine.render_admissions(&mut page);
    page
}

const HEAD: &str = "# HELP smg_policy_sheds_total Sheds answered, by reason and by the stage or \
                    check that stopped the decision.\n# TYPE smg_policy_sheds_total counter\n";

fn row(reason: &str, name: &str, count: u64) -> String {
    format!("smg_policy_sheds_total{{reason=\"{reason}\",name=\"{name}\"}} {count}\n")
}

pub(in crate::engine::in_process) fn rows(engine: &InProcess) -> Vec<String> {
    let family = |row: &&str| row.starts_with("smg_policy_sheds_total{");
    let page = page(engine);
    page.lines().filter(family).map(str::to_owned).collect()
}

/// An empty override delegates to `place`. Here a nonempty name leaves the locked binding in force.
#[test]
fn a_placing_call_counts_the_shed_it_answers_and_no_placement() {
    let engine = engine();
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let lists = WorkerLists::Single(members.lent());
    let placed = engine.place(&PlaceRequest::of(MODEL, lists));
    assert!(placed.is_ok(), "two ready workers");
    assert_eq!(page(engine), "", "a placement counts nothing");

    let sheds = |request: &PlaceRequest<'_>| {
        let answer = engine.place(request).map(|_| ());
        assert!(matches!(answer, Err(Unplaced::Shed { .. })), "{answer:?}");
    };
    let none = PlaceRequest::of(MODEL, WorkerLists::None);
    let demanding = PlaceRequest {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, lists)
    };
    let encoding = PlaceRequest {
        encode: Some(EncodeItems::default()),
        ..PlaceRequest::of(MODEL, lists)
    };
    for request in [&none, &demanding, &encoding, &none] {
        sheds(request);
    }
    let counted = |none: u64| {
        let rows = [
            row("no-endpoints", "none", none),
            row("no-endpoints", "vision", 1),
            row("policy-declined", "encode-items", 1),
        ];
        format!("{HEAD}{}", rows.concat())
    };
    assert_eq!(page(engine), counted(2));

    for name in [&b""[..], b"no-such-profile"] {
        let answer = engine.place_overriding(&none, name).map(|_| ());
        assert!(matches!(answer, Err(Unplaced::Shed { .. })), "{answer:?}");
    }
    assert_eq!(page(engine), counted(4), "once a call");
    drop(placed);
}

/// On retry the host takes back the discarded shed at either entry. Other misses undo no shed.
#[test]
fn a_host_takes_back_a_shed_that_is_not_its_answer() {
    let engine = engine();
    let none = PlaceRequest::of(MODEL, WorkerLists::None);
    let first = engine.place(&none).map(|_| ()).expect_err("no worker");
    engine.take_back(&first);
    assert_eq!(page(engine), "", "the first ask's shed is taken back");
    let second = engine.place(&none).map(|_| ()).expect_err("no worker");
    assert!(matches!(second, Unplaced::Shed { .. }), "{second:?}");
    let once = format!("{HEAD}{}", row("no-endpoints", "none", 1));
    assert_eq!(page(engine), once, "the call's answer, once");

    let named = engine.place_overriding(&none, b"no-such-profile");
    let named = named.map(|_| ()).expect_err("no worker");
    assert!(matches!(named, Unplaced::Shed { .. }), "{named:?}");
    engine.take_back(&named);
    for miss in [Unplaced::PrefillsFull, Unplaced::NoWorkers] {
        engine.take_back(&miss);
    }
    assert_eq!(page(engine), once, "the named shed, and no other miss");
}

struct Hands<'a>(Request<'a>, WorkerLists<'a>);

impl RequestMaker for Hands<'_> {
    fn model(&self) -> &str {
        self.0.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.0
    }

    fn plain(&self) -> Option<Plain> {
        self.0.plain()
    }
}

impl LendsLists for Hands<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.1
    }
}

#[test]
fn a_whole_decision_counts_its_shed_and_a_place_counts_nothing() {
    let engine = engine();
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let decided = |lists| {
        let facts = RequestFacts {
            model: MODEL,
            ..RequestFacts::default()
        };
        let maker = Hands(Request::of(b"asked", facts), lists);
        engine.decide_at(&maker, Instant::now).expect("a decision")
    };
    let placed = decided(WorkerLists::Single(members.lent()));
    assert!(matches!(placed, Decided::Alone(_)), "one pick");
    assert_eq!(page(engine), "", "a place counts nothing");

    for count in 1..=2 {
        let shed = decided(WorkerLists::None);
        let Decided::Whole(outcome, _) = shed else {
            panic!("a whole decision over no worker");
        };
        assert!(matches!(outcome.decision, Decision::Shed(_)), "a shed");
        let rows = row("no-endpoints", "none", count);
        assert_eq!(page(engine), format!("{HEAD}{rows}"));
    }
}
