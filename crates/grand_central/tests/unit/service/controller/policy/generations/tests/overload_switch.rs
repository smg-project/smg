//! Controller validation and the effect of each generation's overload switch on worker objects.

use std::{sync::Arc, time::Duration};

use smg_worker::{
    health::overload::OverloadThresholds, identity::basic::Worker, registry::WorkerRegistry,
    worker::WorkerStatus as ObjectStatus,
};

use super::{
    super::{states_on, Generations, Lag},
    bind, election, enforce, followed, generations, generations_under, roll_back, sent, switched,
    switched_by, yaml, DIFFERS,
};
use crate::{
    document::{
        operator::{
            test_support::{standing, stock},
            DocumentManager, Format, SpecRejected,
        },
        spec::AppliedSpec,
    },
    engine::{framework::admission::edges::tests::logged, view::WorkerId, ListCell, Role},
    service::{controller::Controller, elector::Fence},
    stages::registry::StageRegistry,
    store::{MemoryStore, Registrant, WorkerFacts, WorkerStatus},
    worker_host::{Members, Objects},
};

/// Apply and dry run must name the first conflicting binding in the same terms as startup.
#[test]
fn a_document_whose_bindings_differ_on_the_overload_switch_is_refused_in_its_words() {
    let (store, door) = generations();
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    yaml(&door, switched(None, None)).expect("no block");
    yaml(&door, switched(Some(true), None)).expect("one word, by a block and by none");
    let own = standing(&store);
    assert_eq!(own.0, 3);

    let refused = yaml(&door, switched(Some(false), None)).expect_err("they differ");
    assert_eq!(refused.to_string(), DIFFERS);
    let SpecRejected::Invalid(invalid) = &refused else {
        panic!("the pass refuses it: {refused:?}");
    };
    assert_eq!(invalid.field_path(), "bindings[1].overload.enabled");
    let refused = yaml(&door, switched(None, Some(false))).expect_err("they differ");
    let other = DIFFERS.replace("true is not the false", "false is not the true");
    assert_eq!(refused.to_string(), other);
    assert_eq!(standing(&store), own, "the standing generation stays");

    let differs = switched(Some(false), None);
    let dry = door.dry_run("", differs.as_bytes(), Format::Yaml);
    let would = dry.expect("no guard").would_run;
    assert_eq!(
        would.map_err(|refused| refused.to_string()),
        Err(DIFFERS.to_owned())
    );
    assert_eq!(standing(&store), own, "a dry run applies nothing");
}

/// Uncached credit uses the first target's overlap on the lease to count only remaining prefill.
#[test]
fn a_document_that_writes_the_uncached_credit_passes_every_pass_of_a_controllers_door() {
    let credited = |credit: bool| {
        let head = "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    score:\n      - least-load\n";
        let stage = "      - prefix-affinity:\n          spill:\n            uncached_credit: ";
        format!("{head}{stage}{credit}\n    pick: best\nbindings:\n  - profile: p\n")
    };
    let credits =
        |store: &MemoryStore| store.deciding(|world| world.spec().engine().credits_a_remainder());
    let (store, door) = generations();
    yaml(&door, credited(false)).expect("the word off");
    assert!(!credits(&store), "the word off credits nothing");
    let dry = door.dry_run("", credited(true).as_bytes(), Format::Yaml);
    let would = dry.expect("no guard").would_run;
    assert_eq!(would.err().map(|refused| refused.to_string()), None);
    assert!(!credits(&store), "a dry run applies nothing");
    yaml(&door, credited(true)).expect("the credit");
    assert_eq!(standing(&store).0, 2);
    assert!(credits(&store), "a source's hand");

    let dir = tempfile::tempdir().expect("a temp dir");
    {
        let (_, earlier) = generations();
        bind(&earlier, dir.path());
        enforce(&earlier, credited(false)).expect("on file");
        enforce(&earlier, credited(true)).expect("an enforce");
    }
    let (store, door) = generations();
    bind(&door, dir.path());
    assert_eq!(standing(&store).0, 2, "the newest generation on file");
    assert!(credits(&store), "a bind");
    enforce(&door, credited(false)).expect("a changed document");
    assert!(!credits(&store));
    roll_back(&door, 2).expect("on file");
    assert!(credits(&store), "a rollback");

    let (_, leader) = generations();
    yaml(&leader, credited(true)).expect("the credit");
    let elector = election();
    let (store, standby) = generations_under(elector.fence());
    followed(&standby, &sent(&leader)).expect("above the unbound one");
    assert!(credits(&store), "a followed generation");
}

/// Load updates let the engine reassess limits. The controller can hold requests for `enforce`.
#[test]
fn a_controllers_door_takes_an_admission_under_count_only_and_under_enforce() {
    let admitting = |mode: &str| {
        let head = "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    pick: random\n";
        let lines = "    load_limits:\n      single:\n        - limit: 4\n";
        let room = "          metrics: [{ name: sent.requests }]\n    scheduler:\n";
        let mode = format!("      mode: {mode}\n");
        let hint = "      retry_after_s: { min: 1, max: 2 }\n      queues:\n";
        let queue = "        - priority: -1\n          size: 8\n";
        let wait = "          timeout_ms: 60000\n";
        let bindings = "bindings:\n  - profile: p\n    admission: batch\n";
        format!("{head}admissions:\n  batch:\n{lines}{room}{mode}{hint}{queue}{wait}{bindings}")
    };
    let store = Arc::new(MemoryStore::new());
    let served = Controller::served_catalog(StageRegistry::builtin());
    let door = Generations::new(Arc::clone(&store), Arc::new(served));
    yaml(&door, admitting("count-only")).expect("an admission under count-only");
    let own = standing(&store);

    let dry = door.dry_run("", admitting("enforce").as_bytes(), Format::Yaml);
    let would = dry.expect("no guard").would_run;
    let would = would.map(|_| ()).map_err(|refused| refused.to_string());
    assert_eq!(would, Ok(()), "the pass takes it");
    assert_eq!(standing(&store), own, "a dry run applies nothing");

    yaml(&door, admitting("enforce")).expect("an admission under enforce");
    assert_ne!(
        standing(&store),
        own,
        "the apply runs as a later generation"
    );
}

const START: OverloadThresholds = OverloadThresholds {
    waiting_requests: Some(8),
    token_usage: Some(0.8),
};

fn stating() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    stating_under(None)
}

fn stating_under(
    fence: Option<Arc<Fence>>,
) -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let holder = Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START);
    let holder = Arc::new(holder);
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(Arc::clone(&store), stock(), Arc::clone(&holder), fence, lag);
    (store, holder, door)
}

/// Omit worker thresholds so the holder's defaults determine them.
fn register(store: &MemoryStore, holder: &Objects<Members>, url: &str) -> WorkerId {
    let facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let written = holder.upsert(store, facts, Registrant::Control);
    written.expect("the store takes the registration").id()
}

fn told(store: &MemoryStore, holder: &Objects<Members>, row: WorkerId) -> WorkerStatus {
    holder.told_row(store, row).expect("the row").status
}

fn object(holder: &Objects<Members>, url: &str) -> Arc<dyn Worker> {
    holder.registry().get_by_url(url).expect("an object")
}

fn stated(holder: &Objects<Members>, url: &str) -> OverloadThresholds {
    object(holder, url).metadata().overload
}

/// On replacement, the leader must copy the object's status to the row before apply returns.
#[test]
fn an_applied_document_states_its_overload_switch_on_the_holder() {
    let (a, b) = ("http://a:8000", "http://b:8000");
    let none = OverloadThresholds::default();
    let (store, holder, door) = stating();
    let row = register(&store, &holder, a);
    assert_eq!(stated(&holder, a), START, "the unbound start says on");
    let unbound = object(&holder, a);
    yaml(&door, switched(Some(true), None)).expect("one word");
    assert!(Arc::ptr_eq(&object(&holder, a), &unbound));

    // Model a health update that reaches the object before replacement but misses the row.
    unbound.set_status(ObjectStatus::Ready);
    assert_eq!(told(&store, &holder, row), WorkerStatus::Pending);
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    assert_eq!(stated(&holder, a), none, "stated when the apply returns");
    assert_eq!(
        told(&store, &holder, row),
        WorkerStatus::Ready,
        "and settled"
    );
    let off = object(&holder, a);
    assert_eq!(off.status(), ObjectStatus::Ready);
    let other = switched_by("round-robin", Some(false), Some(false));
    yaml(&door, other).expect("off again");
    assert!(Arc::ptr_eq(&object(&holder, a), &off));

    let other = switched_by("round-robin", Some(false), None);
    yaml(&door, other).expect_err("they differ");
    assert!(Arc::ptr_eq(&object(&holder, a), &off));

    yaml(&door, switched(Some(false), Some(false))).expect("off");
    yaml(&door, switched(None, None)).expect("on");
    assert_eq!(stated(&holder, a), START);
    register(&store, &holder, b);
    assert_eq!(stated(&holder, b), START, "built by the word that stands");
    assert_eq!(standing(&store).0, 5);
}

/// If stock validation lets conflicting switches through, the hook defaults to on in either order.
#[test]
fn a_document_past_the_pass_whose_bindings_differ_keeps_the_starts_default() {
    let a = "http://a:8000";
    let none = OverloadThresholds::default();
    let store = Arc::new(MemoryStore::new());
    let holder = Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START);
    let holder = Arc::new(holder);
    let stock_pass = AppliedSpec::validate_digested;
    let door = DocumentManager::validating(Arc::clone(&store), stock(), Vec::new(), stock_pass);
    let entered = states_on(Arc::clone(&holder), None);
    let door = Generations::over(door.telling(entered), None, Lag::new(Duration::ZERO).1);
    register(&store, &holder, a);
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    assert_eq!(stated(&holder, a), none);
    yaml(&door, switched(Some(false), None)).expect("the stock pass takes it");
    assert_eq!(stated(&holder, a), START, "the default is back on");
    let differ = object(&holder, a);
    yaml(&door, switched(None, Some(false))).expect("the other one first");
    assert!(Arc::ptr_eq(&object(&holder, a), &differ), "on stands");
}

/// Disabling defaults at bind rebuilds workers using them. New workers start without defaults.
#[test]
fn a_spec_stores_bind_and_its_writes_state_the_overload_switch_on_the_holder() {
    let (a, b) = ("http://a:8000", "http://b:8000");
    let none = OverloadThresholds::default();
    let dir = tempfile::tempdir().expect("a temp dir");
    {
        let (_, earlier) = generations();
        bind(&earlier, dir.path());
        enforce(&earlier, switched(Some(false), Some(false))).expect("on file");
    }
    let (store, holder, door) = stating();
    register(&store, &holder, a);
    assert_eq!(stated(&holder, a), START);
    bind(&door, dir.path());
    assert_eq!(standing(&store).0, 1, "the newest generation on file");
    assert_eq!(stated(&holder, a), none, "stated at the bind");
    register(&store, &holder, b);
    assert_eq!(stated(&holder, b), none, "built once, by the word");
    enforce(&door, switched(None, None)).expect("a changed document");
    assert_eq!((stated(&holder, a), stated(&holder, b)), (START, START));
    roll_back(&door, 1).expect("on file");
    assert_eq!((stated(&holder, a), stated(&holder, b)), (none, none));
}

/// When a standby replaces an object, it takes the row's status without writing the row.
#[test]
fn a_followed_generation_states_its_overload_switch_on_the_holder() {
    let a = "http://a:8000";
    let none = OverloadThresholds::default();
    let (_, leader) = generations();
    yaml(&leader, switched(Some(false), Some(false))).expect("every binding off");
    let elector = election();
    let (store, holder, standby) = stating_under(Some(elector.fence()));
    let row = register(&store, &holder, a);
    let revision = holder.read_row(row).expect("the row").revision;
    holder.connect_row(&store, row, revision);
    assert_eq!(told(&store, &holder, row), WorkerStatus::Ready);
    let before = object(&holder, a);
    before.increment_load();
    before.set_status(ObjectStatus::NotReady);
    let id = holder.registry().get_id_by_url(a);
    followed(&standby, &sent(&leader)).expect("above the unbound one");
    let after = object(&holder, a);
    assert!(!Arc::ptr_eq(&before, &after), "laid again");
    assert_eq!(stated(&holder, a), none);
    assert_eq!(holder.registry().get_id_by_url(a), id, "the same id");
    assert_eq!(
        told(&store, &holder, row),
        WorkerStatus::Ready,
        "no row is written"
    );
    assert_eq!((after.status(), after.load()), (ObjectStatus::Ready, 1));
    yaml(&leader, switched(None, None)).expect("a changed document");
    followed(&standby, &sent(&leader)).expect("above the first");
    assert_eq!(stated(&holder, a), START);
}

#[test]
fn a_door_with_no_hook_states_no_word_on_a_holder() {
    let a = "http://a:8000";
    let (store, door) = generations();
    let holder: Objects<Members> =
        Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START);
    register(&store, &holder, a);
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    assert_eq!(standing(&store).0, 1);
    assert_eq!(stated(&holder, a), START, "nobody stated the word");
}

fn cell_values(cell: &ListCell) -> usize {
    let shown = format!("{cell:?}");
    let after = shown.split("values: ").nth(1).expect("formatted count");
    let digits = after.split(',').next().expect("count before comma");
    digits.parse().expect("numeric value count")
}

/// Repeated controller applies with unchanged membership and overload switch republish fresh cells.
#[test]
fn controller_applies_republish_worker_lists_with_fresh_cells() {
    let a = "http://a:8000";
    let (store, holder, door) = stating();
    register(&store, &holder, a);

    let said = logged(|| {
        for generation in 1..=20 {
            let pick = if generation % 2 == 0 {
                "round-robin"
            } else {
                "random"
            };
            yaml(&door, switched_by(pick, None, None)).expect("applies");
            let world = store.snapshot();
            let model_gen = holder
                .registry()
                .model_generation("m")
                .expect("model generation");
            let global_gen = holder.registry().global_generation();
            let model_lent = holder.lent(&model_gen, Role::Single);
            let global_lent = holder.lent(&global_gen, Role::Single);
            let _ = world.front().members_of(model_lent);
            let _ = world.front().members_of(global_lent);
            assert_eq!(
                cell_values(model_lent.cell),
                1,
                "generation {generation}: model list cell holds one value"
            );
            assert_eq!(
                cell_values(global_lent.cell),
                1,
                "generation {generation}: global list cell holds one value"
            );
        }
    });
    assert_eq!(
        said.lines()
            .filter(|line| line.contains("republish lists after InProcess::apply"))
            .count(),
        0,
        "controller republish emits no chain-growth warning: {said}"
    );
}
