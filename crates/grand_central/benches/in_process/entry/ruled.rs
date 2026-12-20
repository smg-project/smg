//! Compare `place_ruled` (admit all), `place_held` (last worker per list) and
//! `place_but_first` (all but the first per list) with `place` on the same cell.
//!
//! When the rule checks picks first, accepting the first decision avoids checking the lists
//! against the rule. If the picks fail the rule, the call can check the lists and decide
//! again among admitted workers. For a rejected single `passthrough` pick, the rule continues
//! in list order without another decision if it finds an eligible worker. On open lists it
//! reaches the last worker for `place_held` and the second for `place_but_first` if present.
//!
//! For single requests, a picker that takes turns or a scorer that orders by rows normally
//! checks the list before deciding among admitted workers. `place_ruled` also checks the
//! pick. With `place_but_first` the turn-taking picker reads each admitted worker once.
//! A plain request without a time budget can use a two-worker draw on at least 16 workers. The
//! rule then checks drawn workers and the call can fall back to the list if draws fail.
//!
//! Pair and encode rules apply only to prefills and decodes. Both lists are checked before
//! the first decision if a profile that may decide either side holds it to the rule. This
//! includes pickers that take turns and row-ordering scorers without a two-row draw. See
//! `kept` for verdict reuse. With `place_ruled` and `--refused limit`, a pair checks both
//! lists before waiting for prefill room. An early check keeps the first wait. A check after
//! the decision needs a second decision to establish the wait.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};

use smg_grand_central::engine::{RuleCell, WorkerRule};
use smg_worker::identity::basic::Worker;

use super::Run;

pub(super) const ENTRY: &str = "place_ruled";

pub(super) const HELD: &str = "place_held";

/// Pair only. Reject the open first prefill and all decodes. A retry is then restricted to
/// overloaded prefills, so the binding's rule for a fully overloaded list sheds the request.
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

/// Call once per fleet. In pair and encode `_kept` runs the first request checks both lists
/// and later requests read the verdict. Compare with the corresponding uncached entry.
/// Single requests lend no cell.
pub(super) fn kept(run: &Run) -> Kept {
    lends_a_cell(run).then(|| &*Box::leak(Box::new(RuleCell::new())))
}

static FIRST_OUT: AtomicBool = AtomicBool::new(false);

static PREFILLS: AtomicBool = AtomicBool::new(false);

static LENT: AtomicBool = AtomicBool::new(false);

static STATED: AtomicBool = AtomicBool::new(false);

/// `place_held` relies on all lists it checks using the same numbering and address suffix.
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
