//! Hosts must publish each worker list again with a fresh `ListCell` after `InProcess::apply`,
//! because reusing one cell appends an entry per document that stays allocated and walked past.

use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::Members,
};
use smg_worker::{identity::basic::Worker, test_support::WorkerRegistry};

use super::{measure, published_with, Host, Run};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rebuilt {
    Validate,
    Apply,
    List,
}

static STATED: OnceLock<Rebuilt> = OnceLock::new();

pub(super) fn named(value: &str) {
    let what = match value {
        "validate" => Rebuilt::Validate,
        "apply" => Rebuilt::Apply,
        "list" => Rebuilt::List,
        other => panic!("no rebuild {other}"),
    };
    assert!(STATED.set(what).is_ok(), "one --rebuild");
}

pub(super) fn fits(run: &Run) {
    if STATED.get().is_none() {
        return;
    }
    let every_turn = run.entry == "decide_at"
        && run.cell.uses_standard_loop()
        && run.callers == 1
        && run.seconds == 0
        && run.lists == 1
        && run.engines == 1
        && run.admission.is_none()
        && run.limit.is_none();
    assert!(
        every_turn,
        "--rebuild requires one caller counting decisions at decide_at on a single-request cell \
         without a custom loop, with one list, one engine and no admission or limit"
    );
}

pub(super) fn measured(
    run: &Run,
    host: &Host,
    publish: impl Fn() + Sync,
    document: &PolicySpec,
    validate: impl Fn(&PolicySpec) -> AppliedSpec + Sync,
    workers: &Arc<[Arc<dyn Worker>]>,
) -> bool {
    let Some(&what) = STATED.get() else {
        return false;
    };
    let registry = Arc::new(WorkerRegistry::new());
    for worker in workers.iter() {
        registry
            .register(Arc::clone(worker))
            .expect("a free address");
    }
    host.engine.set_registry(registry as Arc<dyn Members>);
    let next = Mutex::new(document.clone());
    let decide = |seed| {
        if what != Rebuilt::List {
            let spec = {
                let mut next = next.lock();
                next.generation += 1;
                validate(&next)
            };
            if what == Rebuilt::Apply {
                host.engine
                    .apply(spec)
                    .expect("a generation above the standing one");
            }
        }
        let fresh = Host {
            list: published_with(workers, host.list.summary().cloned()),
            ..*host
        };
        fresh.place(seed, None)
    };
    measure(run, host, publish, None::<fn() -> u64>, decide);
    true
}

pub(super) fn word() -> &'static str {
    match STATED.get().copied() {
        None => "",
        Some(Rebuilt::Validate) => " rebuild=validate",
        Some(Rebuilt::Apply) => " rebuild=apply",
        Some(Rebuilt::List) => " rebuild=list",
    }
}
