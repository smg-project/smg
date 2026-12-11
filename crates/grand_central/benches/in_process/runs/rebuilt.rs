//! `--rebuild WHAT`: a turn that builds again what a host builds rarely, in
//! the place of a turn's request alone.
//!
//! Each turn then places one request, as the cell's own turn does.
//!
//! - `validate`: the cell's document, with its generation one higher,
//!   validated over the cell's catalog. Nothing is applied.
//! - `apply`: that document validated and applied to the engine
//!   ([`InProcess::apply`]). Less `validate`, it is what an apply costs,
//!   with what the decision behind it builds again.
//! - `list`: the cell's workers published as a new list, and the request
//!   placed through it. Less the cell's own turn, it is what a list's first
//!   decision builds: its rows from the workers and their reports.
//!
//! The rows of an old list go with it: a run that keeps memory a turn here
//! keeps it for each list or each document it was handed.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, OnceLock,
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::InProcess,
};
use smg_worker::identity::basic::Worker;
use tokio::runtime::Runtime;

use super::{measure, published, Host, Run};

/// What a turn builds again.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rebuilt {
    Validate,
    Apply,
    List,
}

static STATED: OnceLock<Rebuilt> = OnceLock::new();

/// Reads `--rebuild`.
pub(super) fn named(value: &str) {
    let what = match value {
        "validate" => Rebuilt::Validate,
        "apply" => Rebuilt::Apply,
        "list" => Rebuilt::List,
        other => panic!("no rebuild {other}"),
    };
    STATED.set(what).ok().expect("one --rebuild");
}

/// What the run builds again, where it states it.
fn stated() -> Option<Rebuilt> {
    STATED.get().copied()
}

/// Measures the run's turns where it states `--rebuild`, by the engine's
/// own entry; hands `upkeep` back where it states none.
pub(super) fn measured(
    run: &Run,
    host: &Host,
    upkeep: Runtime,
    publish: impl Fn() + Sync,
    document: &PolicySpec,
    validated: fn(&PolicySpec) -> AppliedSpec,
    workers: &Arc<[Arc<dyn Worker>]>,
) -> Option<Runtime> {
    let Some(what) = stated() else {
        return Some(upkeep);
    };
    assert!(
        run.entry == "decide_at",
        "--rebuild at the engine's own entry"
    );
    // A list converts its reports once its requests have looked up as many
    // as it holds: a list or a document new at every turn never does, and
    // no probe waits for it.
    let decide = |seed| turn(what, host, document, validated, workers, seed);
    measure(run, host, upkeep, publish, || 1, decide);
    None
}

/// The generation the next turn's document states: above the one the
/// engine started with.
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// One turn of a run that builds `what` again.
fn turn(
    what: Rebuilt,
    host: &Host,
    document: &PolicySpec,
    validated: fn(&PolicySpec) -> AppliedSpec,
    workers: &Arc<[Arc<dyn Worker>]>,
    seed: u64,
) -> Option<u32> {
    match what {
        Rebuilt::Validate | Rebuilt::Apply => {
            let mut next = document.clone();
            next.generation = GENERATION.fetch_add(1, Ordering::Relaxed) + 1;
            let spec = validated(&next);
            if what == Rebuilt::Apply {
                apply(host.engine, spec);
            }
            host.place(seed, None)
        }
        Rebuilt::List => {
            let list = Host {
                engine: host.engine,
                list: published(workers),
                request: host.request,
                plain: host.plain,
            };
            list.place(seed, None)
        }
    }
}

fn apply(engine: &InProcess, spec: AppliedSpec) {
    engine
        .apply(spec)
        .expect("a generation above the standing one");
}

/// The word the line adds: what the run builds again.
pub(super) fn word() -> &'static str {
    match stated() {
        None => "",
        Some(Rebuilt::Validate) => " rebuild=validate",
        Some(Rebuilt::Apply) => " rebuild=apply",
        Some(Rebuilt::List) => " rebuild=list",
    }
}
