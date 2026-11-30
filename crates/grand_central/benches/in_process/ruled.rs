//! `--entry place_ruled`: the one call ([`super::place`]) asked with a
//! route's own rule stated, one that admits every worker. What stating a
//! rule costs a request is this entry's count less the `place` entry's.
//! In a pair's cell under `--refused limit` every call waits for a
//! prefill's room: the rule is asked of both lists before the call waits,
//! and one decision more says the wait. What that costs a waiting call is
//! this entry's count less the `place` entry's there.
//!
//! `--entry place_held`: the one call asked with a rule that takes the
//! last worker of each list and no other. A request's first decision names
//! workers the rule refuses, the rule is asked of each list, and the call
//! decides again among the workers it takes. What that costs a request is
//! this entry's count less the `place` entry's. A first decision that
//! names the rule's workers is taken at once, and asks the rule of no
//! list. A single request under a picker that takes turns is the
//! exception: its rule is asked of its list ahead of its first decision.
//!
//! A single request's cell, a pair's and an encode request's take both
//! entries. An encode request's rule is its pair's: it is asked of the
//! prefills and of the decodes, and of no encoder. An encode request's
//! cell whose request states a hard demand takes neither entry: the one
//! call's request there states none.
//!
//! `--entry place_alone`, in a pair's cell alone: the one call asked with
//! a rule that takes every prefill behind the list's first and no decode.
//! The cell puts those prefills over their thresholds, under a binding
//! that sheds a list wholly over them. A request's first decision names
//! the open first prefill, which the rule refuses; the rule is asked of
//! both lists; and one decision more, held to the rule's prefills, sheds
//! the request. What that decision costs a request is this entry's count
//! on a change that asks it less the count on one that does not.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};

use smg_grand_central::engine::WorkerRule;
use smg_worker::identity::basic::Worker;

use super::Run;

/// The word of `--entry` that asks the one call with a rule that admits
/// every worker.
pub(super) const ENTRY: &str = "place_ruled";

/// The word of `--entry` that asks the one call with a rule that takes the
/// last worker of each list alone.
pub(super) const HELD: &str = "place_held";

/// The word of `--entry` that asks the one call with a rule that takes
/// every prefill behind the first, and no decode.
pub(super) const ALONE: &str = "place_alone";

/// Whether `entry` asks the one call with a route's rule stated.
pub(super) fn names(entry: &str) -> bool {
    matches!(entry, ENTRY | HELD | ALONE)
}

/// Whether this run's rule takes the prefills behind the first alone
/// ([`ALONE`]).
static PREFILLS: AtomicBool = AtomicBool::new(false);

/// Whether this run's requests state a rule: what the result line's word
/// says.
static STATED: AtomicBool = AtomicBool::new(false);

/// How the address of each list's last worker ends, under a run whose rule
/// takes that worker alone ([`HELD`]): a cell numbers the workers of each
/// list its rule is asked of alike. Unset under every other run.
static LAST: OnceLock<String> = OnceLock::new();

/// Whether `run` asks the one call with a rule stated.
pub(super) fn stated(run: &Run) -> bool {
    let stated = names(&run.entry);
    if run.entry == HELD {
        LAST.get_or_init(|| format!("-{:04}:8000", run.workers - 1));
    }
    PREFILLS.store(run.entry == ALONE, Ordering::Relaxed);
    STATED.store(stated, Ordering::Relaxed);
    stated
}

/// The route's rule a request states: the run's where its run states one,
/// and none otherwise. It admits every worker, under [`HELD`] the last
/// worker of each list alone, and under [`ALONE`] every prefill behind
/// its list's first and no decode.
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
    stated.then(|| {
        if PREFILLS.load(Ordering::Relaxed) {
            behind
        } else if LAST.get().is_some() {
            last
        } else {
            every
        }
    })
}

/// The result line's word for a run that states a rule.
pub(super) fn word() -> Option<&'static str> {
    let word = if PREFILLS.load(Ordering::Relaxed) {
        " entry=place_alone"
    } else if LAST.get().is_some() {
        " entry=place_held"
    } else {
        " entry=place_ruled"
    };
    STATED.load(Ordering::Relaxed).then_some(word)
}
