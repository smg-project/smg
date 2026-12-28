use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};

use smg_grand_central::engine::{RuleCell, WorkerRule};
use smg_worker::identity::basic::Worker;

use super::Run;

pub(super) const ENTRY: &str = "place_ruled";

pub(super) const HELD: &str = "place_held";

pub(super) const ALONE: &str = "place_alone";

pub(super) const BUT_FIRST: &str = "place_but_first";

pub(super) const KEPT: &str = "place_ruled_kept";

pub(super) const BUT_FIRST_KEPT: &str = "place_but_first_kept";

pub(super) fn names(entry: &str) -> bool {
    matches!(
        entry,
        ENTRY | HELD | ALONE | BUT_FIRST | KEPT | BUT_FIRST_KEPT
    )
}

pub(super) type Kept = Option<&'static RuleCell>;

fn lends_a_cell(run: &Run) -> bool {
    matches!(run.entry.as_str(), KEPT | BUT_FIRST_KEPT)
}

pub(super) fn kept(run: &Run) -> Kept {
    lends_a_cell(run).then(|| &*Box::leak(Box::new(RuleCell::new())))
}

static FIRST_OUT: AtomicBool = AtomicBool::new(false);

static PREFILLS: AtomicBool = AtomicBool::new(false);

static LENT: AtomicBool = AtomicBool::new(false);

static STATED: AtomicBool = AtomicBool::new(false);

static LAST: OnceLock<String> = OnceLock::new();

pub(super) fn stated(run: &Run) -> bool {
    let stated = names(&run.entry);
    if run.entry == HELD {
        LAST.get_or_init(|| format!("-{:04}:8000", run.workers - 1));
    }
    PREFILLS.store(run.entry == ALONE, Ordering::Relaxed);
    let but_first = matches!(run.entry.as_str(), BUT_FIRST | BUT_FIRST_KEPT);
    FIRST_OUT.store(but_first, Ordering::Relaxed);
    LENT.store(lends_a_cell(run), Ordering::Relaxed);
    STATED.store(stated, Ordering::Relaxed);
    stated
}

pub(super) fn admits(stated: bool) -> Option<WorkerRule<'static>> {
    let every: WorkerRule<'static> = &|_| true;
    let last: WorkerRule<'static> = &|worker: &dyn Worker| {
        LAST.get()
            .is_some_and(|ends| worker.url().ends_with(ends.as_str()))
    };
    let behind: WorkerRule<'static> = &|worker: &dyn Worker| {
        let url = worker.url();
        url.starts_with("http://prefill-") && !url.ends_with("-0000:8000")
    };
    let but_first: WorkerRule<'static> =
        &|worker: &dyn Worker| !worker.url().ends_with("-0000:8000");
    stated.then(|| {
        if FIRST_OUT.load(Ordering::Relaxed) {
            but_first
        } else if PREFILLS.load(Ordering::Relaxed) {
            behind
        } else if LAST.get().is_some() {
            last
        } else {
            every
        }
    })
}

pub(super) fn word() -> Option<&'static str> {
    let lent = LENT.load(Ordering::Relaxed);
    let word = if FIRST_OUT.load(Ordering::Relaxed) {
        if lent {
            " entry=place_but_first_kept"
        } else {
            " entry=place_but_first"
        }
    } else if PREFILLS.load(Ordering::Relaxed) {
        " entry=place_alone"
    } else if LAST.get().is_some() {
        " entry=place_held"
    } else if lent {
        " entry=place_ruled_kept"
    } else {
        " entry=place_ruled"
    };
    STATED.load(Ordering::Relaxed).then_some(word)
}
