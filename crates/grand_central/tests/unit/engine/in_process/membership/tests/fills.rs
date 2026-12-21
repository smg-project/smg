use std::{
    mem,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use parking_lot::Mutex;
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    registry::{Generation, WorkerRegistry},
    test_support::{no_health_check, ready_worker},
    worker::WorkerStatus,
};

use super::{handed, id, in_id_order, started, told, url, Follow, MODEL};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision_engine::{Decides, DecisionEngine, DecisionRefused, Request, RequestMaker},
        in_process::{
            lists::{LentList, ListCell, ModelLists},
            single::tests::{hearing, hearing_spec_at, request, Heard},
            InProcess, LendsLists, WorkerLists,
        },
        view::FixedFacts,
    },
    store::GatewayId,
};

const OTHER: &str = "model-b";

#[derive(Debug)]
pub(in crate::engine::in_process) struct Celled {
    all: Arc<[Arc<dyn Worker>]>,
    cell: ListCell,
    rest: Arc<[Arc<dyn Worker>]>,
    rest_cell: ListCell,
}

impl Generation for Celled {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        let rest = members.iter().skip(1).cloned().collect();
        Self {
            all: members,
            cell: ListCell::default(),
            rest,
            rest_cell: ListCell::default(),
        }
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.all
    }
}

/// Registration helpers require a free `url(at)`.
#[derive(Debug)]
pub(in crate::engine::in_process) struct Program {
    pub(in crate::engine::in_process) registry: Arc<WorkerRegistry<Celled>>,
    asked: Mutex<Vec<String>>,
    short: AtomicBool,
    derived: AtomicBool,
    panics: AtomicBool,
    two: [FixedFacts; 2],
}

impl Program {
    pub(in crate::engine::in_process) fn of(workers: usize) -> Arc<Self> {
        let program = Self {
            registry: Arc::new(WorkerRegistry::new()),
            asked: Mutex::default(),
            short: AtomicBool::new(false),
            derived: AtomicBool::new(false),
            panics: AtomicBool::new(false),
            two: [FixedFacts::default(); 2],
        };
        for at in 0..workers {
            program.register(at);
        }
        Arc::new(program)
    }

    pub(in crate::engine::in_process) fn register(&self, at: usize) {
        self.register_under(at, MODEL);
    }

    fn register_under(&self, at: usize, model: &str) {
        let registered = self.registry.register(ready_worker(&url(at), model));
        registered.expect("a free address");
    }

    fn register_both(&self, at: usize) {
        let worker = <BasicWorkerBuilder>::new(url(at))
            .models(vec![ModelCard::new(MODEL), ModelCard::new(OTHER)])
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        let registered = self.registry.register(Arc::new(worker));
        registered.expect("a free address");
    }

    fn remove(&self, at: usize) {
        let removed = self.registry.remove_by_url(&url(at));
        removed.expect("the worker was removed");
    }

    fn replace(&self, at: usize, model: &str) {
        let standing = self.registry.get_id_by_url(&url(at));
        let standing = standing.expect("a worker there");
        let next = ready_worker(&url(at), model);
        assert!(self.registry.replace(&standing, next));
    }

    pub(in crate::engine::in_process) fn published(&self) -> Arc<Celled> {
        let published = self.registry.model_generation(MODEL);
        published.expect("the model has workers")
    }

    fn lent<'a>(&'a self, lists: &'a Celled) -> LentList<'a> {
        let short = self.short.load(Ordering::Relaxed);
        LentList {
            workers: &lists.all,
            cell: &lists.cell,
            facts: short.then_some(&self.two[..]),
        }
    }

    fn lent_rest<'a>(&'a self, lists: &'a Celled) -> LentList<'a> {
        LentList {
            workers: &lists.rest,
            cell: &lists.rest_cell,
            ..self.lent(lists)
        }
    }

    pub(in crate::engine::in_process) fn asked(&self) -> Vec<String> {
        mem::take(&mut *self.asked.lock())
    }
}

impl ModelLists for Program {
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
        self.asked.lock().push(model.to_owned());
        let panics = self.panics.load(Ordering::Relaxed) && model == MODEL;
        assert!(!panics, "the program's own code panics for the model");
        // Release the registry guard before filling any cell.
        let Some(lists) = self.registry.model_generation(model) else {
            return;
        };
        hand(self.lent(&lists));
        if self.derived.load(Ordering::Relaxed) {
            hand(self.lent_rest(&lists));
        }
    }
}

struct Lends<'a>(Request<'a>, LentList<'a>);

impl RequestMaker for Lends<'_> {
    fn model(&self) -> &str {
        self.0.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.0
    }
}

impl LendsLists for Lends<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.1)
    }
}

fn filling(program: &Arc<Program>) -> (InProcess, Heard, Option<Follow>) {
    let (engine, heard) = hearing(false);
    engine.set_registry(handed(&program.registry));
    engine.set_lists(Arc::clone(program) as Arc<dyn ModelLists>);
    let follow = started(&engine);
    assert!(follow.is_some(), "a registry was handed");
    (engine, heard, follow)
}

pub(in crate::engine::in_process) fn answered(
    engine: &InProcess,
    program: &Program,
    lists: &Celled,
) -> [bool; 2] {
    let maker = Lends(request(), program.lent(lists));
    let now = Instant::now();
    let leased = engine.decide_under(GatewayId::LOCAL, &maker, now);
    let bare = engine.decide_without_lease(&maker, now);
    for refused in [leased.as_ref().err(), bare.as_ref().err()] {
        let faulted = matches!(refused, None | Some(DecisionRefused::Faulted));
        assert!(faulted, "an answer, or a fault");
    }
    [leased.is_ok(), bare.is_ok()]
}

#[test]
fn the_start_and_each_word_of_a_registration_fill_a_models_cell_ahead_of_its_requests() {
    let program = Program::of(2);
    let (engine, _heard, mut follow) = filling(&program);
    let later = Program::of(0);
    engine.set_lists(Arc::clone(&later) as Arc<dyn ModelLists>);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 1);
    let standing = program.published();
    assert_eq!(answered(&engine, &program, &standing), [true; 2]);
    assert_eq!(engine.values_made(), 1, "the requests read the cell");

    program.register(2);
    let newer = program.published();
    assert!(!Arc::ptr_eq(&standing, &newer));
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 2, "the word filled the new cell");
    assert_eq!(answered(&engine, &program, &newer), [true; 2]);
    assert_eq!(engine.values_made(), 2, "the requests read the cell");
    assert_eq!(engine.upkeep_faults(), 0);
    assert!(later.asked().is_empty(), "the first hand-over stands");
}

#[test]
fn a_new_documents_lists_are_filled_at_the_follows_next_upkeep() {
    let program = Program::of(2);
    let (engine, _heard, mut follow) = filling(&program);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 1);

    let (next, _) = hearing_spec_at(2);
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");
    engine.follow_registry(&mut follow);
    assert_eq!(program.asked(), [MODEL], "the model is asked again");
    assert_eq!(engine.values_made(), 2, "its value under the new document");
    let standing = program.published();
    assert_eq!(answered(&engine, &program, &standing), [true; 2]);
    assert_eq!(engine.values_made(), 2, "the requests read the cell");
    assert_eq!(engine.upkeep_faults(), 0);
}

#[test]
fn a_removal_and_a_replacement_fill_the_cell_of_the_list_they_publish() {
    let program = Program::of(3);
    let (engine, _heard, mut follow) = filling(&program);
    assert_eq!((program.asked().len(), engine.values_made()), (1, 1));

    program.remove(0);
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 2);

    program.replace(1, MODEL);
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 3);
    let lists = program.published();
    assert_eq!(answered(&engine, &program, &lists), [true; 2]);
    assert_eq!(engine.values_made(), 3, "the requests read the cell");

    program.replace(2, OTHER);
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL, OTHER]);
    assert_eq!(engine.values_made(), 5, "a value a model");

    program.remove(1);
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL], "the word's model alone");
    assert_eq!(engine.values_made(), 5, "no list stands: none was made");
    assert!(program.registry.model_generation(MODEL).is_none());
}

#[test]
fn a_word_of_a_worker_of_two_models_asks_both_models_lists() {
    let program = Program::of(1);
    let (engine, _heard, mut follow) = filling(&program);
    assert_eq!((program.asked().len(), engine.values_made()), (1, 1));

    program.register_both(1);
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL, OTHER]);
    assert_eq!(engine.values_made(), 3, "a value a model");
}

#[test]
fn words_that_stand_ready_together_ask_each_models_lists_once() {
    let program = Program::of(1);
    let (engine, heard, mut follow) = filling(&program);
    assert_eq!((program.asked().len(), engine.values_made()), (1, 1));
    drop(told(&heard));

    program.register(1);
    program.register_under(2, OTHER);
    program.register(3);
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL, OTHER], "an ask a model");
    assert_eq!(engine.values_made(), 3, "each model's last list was filled");
    let joined: Vec<_> = (1..4).map(|at| ("joined", id(at))).collect();
    assert_eq!(told(&heard), joined);
}

#[test]
fn the_upkeep_pays_what_is_owed_with_words_still_standing() {
    let program = Program::of(1);
    let (engine, _heard, mut follow) = filling(&program);
    assert_eq!((program.asked().len(), engine.values_made()), (1, 1));

    program.register(1);
    program.register(2);
    let first = follow.as_mut().and_then(Follow::ready).expect("a word");
    engine.heard(follow.as_mut(), first);
    assert!(program.asked().is_empty(), "a word still stands");
    assert_eq!(engine.values_made(), 1);

    engine.follow_registry(&mut follow);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 2);

    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 2, "the ask read the cell");
}

#[test]
fn an_engine_handed_no_lists_fills_no_cell_ahead() {
    let program = Program::of(2);
    let (engine, _heard) = hearing(false);
    engine.set_registry(handed(&program.registry));
    let mut follow = started(&engine).expect("a registry was handed");
    program.register(2);
    let word = follow.ready().expect("a word");
    assert!(engine.tells(&mut follow, word));
    assert!(follow.owed.is_empty());
    assert!(program.asked().is_empty());
    assert_eq!(engine.values_made(), 0);
    let lists = program.published();
    assert_eq!(answered(&engine, &program, &lists), [true; 2]);
    assert_eq!(engine.values_made(), 1, "the first request filled the cell");
}

#[test]
fn lists_handed_behind_the_follows_start_fill_the_standing_lists_at_the_next_upkeep() {
    let program = Program::of(2);
    let (engine, _heard) = hearing(false);
    engine.set_registry(handed(&program.registry));
    let mut follow = started(&engine);
    assert!(program.asked().is_empty());

    engine.set_lists(Arc::clone(&program) as Arc<dyn ModelLists>);
    engine.follow_registry(&mut follow);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 1);
    engine.follow_registry(&mut follow);
    assert!(program.asked().is_empty());

    program.register(2);
    engine.follow_so_far(&mut follow);
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!(engine.values_made(), 2);
}

#[test]
fn a_fill_refused_for_its_facts_is_held_and_counted_and_costs_the_fill_alone() {
    let program = Program::of(3);
    program.short.store(true, Ordering::Relaxed);
    program.derived.store(true, Ordering::Relaxed);
    let (engine, heard, mut follow) = filling(&program);
    // Two facts fit only the derived list, which must still be filled after the first panic.
    assert_eq!(program.asked(), [MODEL]);
    assert_eq!((engine.upkeep_faults(), engine.values_made()), (1, 1));
    let joined = [("joined", id(0)), ("joined", id(1)), ("joined", id(2))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(joined.to_vec()));
    assert!(!follow.as_ref().expect("a follow").unread);

    let lists = program.published();
    assert_eq!(answered(&engine, &program, &lists), [false; 2]);
    assert_eq!(engine.faults(), 2, "one fault a call");
    assert_eq!(engine.values_made(), 1, "the refused cell took no value");

    program.register(3);
    engine.follow_so_far(&mut follow);
    assert_eq!((engine.upkeep_faults(), engine.values_made()), (3, 1));
    assert_eq!(told(&heard), [("joined", id(3))]);
    assert!(!follow.as_ref().expect("a follow").unread);

    program.short.store(false, Ordering::Relaxed);
    program.register(4);
    engine.follow_so_far(&mut follow);
    assert_eq!((engine.upkeep_faults(), engine.values_made()), (3, 3));
    let lists = program.published();
    assert_eq!(answered(&engine, &program, &lists), [true; 2]);
    assert_eq!((engine.faults(), engine.values_made()), (2, 3));
}

#[test]
fn a_panic_of_the_programs_own_code_costs_its_models_fills_alone() {
    let program = Program::of(1);
    program.register_under(1, OTHER);
    program.panics.store(true, Ordering::Relaxed);
    let (engine, heard, follow) = filling(&program);
    assert_eq!(program.asked(), [MODEL, OTHER]);
    assert_eq!((engine.upkeep_faults(), engine.values_made()), (1, 1));
    let joined = [("joined", id(0)), ("joined", id(1))];
    assert_eq!(in_id_order(told(&heard)), in_id_order(joined.to_vec()));
    assert!(!follow.as_ref().expect("a follow").unread);
}

#[test]
fn upkeep_populates_the_list_ring_before_the_first_unlent_keyed_request() {
    use std::cell::Cell;

    use crate::{
        document::spec::PolicySpec,
        engine::{
            records::RECORDS_WRITTEN,
            view::{Identity, RequestFacts},
        },
    };

    let program = Program::of(8);
    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    let engine = InProcess::new(spec);
    engine.set_registry(handed(&program.registry));
    engine.set_lists(Arc::clone(&program) as Arc<dyn ModelLists>);
    let mut follow = started(&engine);
    assert!(follow.is_some());
    assert_eq!(engine.values_made(), 1);

    let keyed_req = || {
        Request::of(
            b"req",
            RequestFacts {
                model: MODEL,
                session_key: Identity::hashed(7),
                ..RequestFacts::default()
            },
        )
    };

    let standing = program.published();
    {
        let doc = engine.in_force();
        let members = engine
            .under(&doc)
            .members_kept(program.lent(&standing))
            .expect("upkeep filled the list cell");
        let records = members.records(&doc.spec, engine.clock());
        assert!(
            records.ring().is_some(),
            "upkeep must prepare the list ring before any keyed request arrives"
        );
    }

    RECORDS_WRITTEN.with(|c| c.set(0));
    let maker = Lends(keyed_req(), program.lent(&standing));
    let (decision, _) = engine
        .decide_without_lease(&maker, Instant::now())
        .expect("a pick");
    assert!(decision.pick().expect("a pick").trace.drew_first());
    assert_eq!(
        engine.values_made(),
        1,
        "request read the upkeep-filled cell"
    );
    assert_eq!(
        RECORDS_WRITTEN.with(Cell::get),
        4,
        "decision path reads only the walked target rows"
    );

    program.register(8);
    let newer = program.published();
    engine.follow_so_far(&mut follow);
    assert_eq!(engine.values_made(), 2);
    {
        let doc = engine.in_force();
        let members = engine
            .under(&doc)
            .members_kept(program.lent(&newer))
            .expect("upkeep filled the republished list cell");
        let records = members.records(&doc.spec, engine.clock());
        assert!(
            records.ring().is_some(),
            "upkeep must prepare the republished list ring off the request path"
        );
    }
    let maker = Lends(keyed_req(), program.lent(&newer));
    let (decision, _) = engine
        .decide_without_lease(&maker, Instant::now())
        .expect("a pick");
    assert!(decision.pick().expect("a pick").trace.drew_first());
    assert_eq!(engine.values_made(), 2);
}

#[test]
fn upkeep_skips_list_rings_for_unrelated_models() {
    use crate::{
        document::spec::{BindingSpec, Match, PolicySpec, ProfileNames},
        engine::view::{Identity, RequestFacts},
    };

    let program = Program::of(4);
    program.register_under(10, OTHER);
    program.register_under(11, OTHER);

    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.generation = 1;
    let rr = PolicySpec::preset("round_robin")
        .expect("round_robin preset")
        .profiles
        .remove("round_robin")
        .expect("round_robin profile");
    document.profiles.insert("round_robin".into(), rr);
    document.bindings = vec![
        BindingSpec {
            matcher: Match {
                model: MODEL.into(),
                ..Match::default()
            },
            profile: Some(ProfileNames::One("consistent_hashing".into())),
            ..BindingSpec::default()
        },
        BindingSpec {
            matcher: Match {
                model: OTHER.into(),
                ..Match::default()
            },
            profile: Some(ProfileNames::One("round_robin".into())),
            ..BindingSpec::default()
        },
    ];
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(spec);
    engine.set_registry(handed(&program.registry));
    engine.set_lists(Arc::clone(&program) as Arc<dyn ModelLists>);
    let follow = started(&engine);
    assert!(follow.is_some());

    let standing = program.published();
    let other_standing = program
        .registry
        .model_generation(OTHER)
        .expect("other model has workers");
    {
        let doc = engine.in_force();
        let ch_members = engine
            .under(&doc)
            .members_kept(program.lent(&standing))
            .expect("upkeep filled consistent-hashing model");
        assert!(
            ch_members
                .records(&doc.spec, engine.clock())
                .ring()
                .is_some(),
            "upkeep must prebuild ring for consistent-hashing model"
        );
        let rr_members = engine
            .under(&doc)
            .members_kept(program.lent(&other_standing))
            .expect("upkeep filled round-robin model");
        assert!(
            rr_members
                .records(&doc.spec, engine.clock())
                .ring()
                .is_none(),
            "upkeep must not build a list ring for an unrelated round-robin model"
        );
    }

    let maker = Lends(
        Request::of(
            b"req",
            RequestFacts {
                model: OTHER,
                session_key: Identity::hashed(7),
                ..RequestFacts::default()
            },
        ),
        program.lent(&other_standing),
    );
    let _ = engine
        .decide_without_lease(&maker, Instant::now())
        .expect("round-robin request decides");
    {
        let doc = engine.in_force();
        let rr_members = engine
            .under(&doc)
            .members_kept(program.lent(&other_standing))
            .expect("round-robin cell stays filled");
        assert!(
            rr_members
                .records(&doc.spec, engine.clock())
                .ring()
                .is_none(),
            "unrelated round-robin request must not build a list ring"
        );
    }
}

#[test]
fn request_racing_upkeep_does_not_build_list_ring() {
    use std::cell::Cell;

    use crate::{
        document::spec::PolicySpec,
        engine::{
            records::RECORDS_WRITTEN,
            view::{Identity, RequestFacts},
        },
    };

    let program = Program::of(4);
    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset");
    document.generation = 1;
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("the preset validates"));
    engine.set_registry(handed(&program.registry));
    engine.set_lists(Arc::clone(&program) as Arc<dyn ModelLists>);
    let mut follow = started(&engine);
    assert!(follow.is_some());

    program.register(4);
    let newer = program.published();
    let keyed_req = || {
        Request::of(
            b"req",
            RequestFacts {
                model: MODEL,
                session_key: Identity::hashed(7),
                ..RequestFacts::default()
            },
        )
    };
    let maker = Lends(keyed_req(), program.lent(&newer));
    let _ = engine
        .decide_without_lease(&maker, Instant::now())
        .expect("racing request still decides");
    {
        let doc = engine.in_force();
        let members = engine
            .under(&doc)
            .members_kept(program.lent(&newer))
            .expect("racing request filled cell");
        assert!(
            members.records(&doc.spec, engine.clock()).ring().is_none(),
            "request racing ahead of upkeep must not build the list ring on the request thread"
        );
    }

    engine.follow_so_far(&mut follow);
    {
        let doc = engine.in_force();
        let members = engine
            .under(&doc)
            .members_kept(program.lent(&newer))
            .expect("cell stays filled");
        assert!(
            members.records(&doc.spec, engine.clock()).ring().is_some(),
            "upkeep must populate the list ring off the request path even on an already-filled cell"
        );
    }

    RECORDS_WRITTEN.with(|c| c.set(0));
    let (decision, _) = engine
        .decide_without_lease(&maker, Instant::now())
        .expect("post-upkeep request walks ring");
    assert!(decision.pick().expect("a pick").trace.drew_first());
    assert_eq!(RECORDS_WRITTEN.with(Cell::get), 4);
}
