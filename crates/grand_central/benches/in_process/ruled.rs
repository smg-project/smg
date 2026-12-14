//! `--entry place_ruled`: the one call ([`super::place`]) asked with a
//! route's own rule stated, one that admits every worker. What stating a
//! rule costs a request is this entry's count less the `place` entry's.
//! A single request under a picker that takes turns, or under a scorer
//! that orders by its rows, has its rule asked of every worker of its
//! list ahead of its first decision, and of its pick behind that.
//! Under a picker that draws two workers, over sixteen workers or more,
//! such a request's place is drawn among the workers its rule takes: the
//! rule is asked of the workers drawn, and of the list only where the
//! draws name no place.
//! In a pair's cell under `--refused limit` every call waits for a
//! prefill's room: the rule is asked of both lists before the call waits.
//! Where a profile that may decide a side of the pair holds it, it is asked
//! ahead of the first decision, whose wait stands: by a picker that takes
//! turns, or by a scorer that orders the side by its rows where the picker
//! draws no two rows. Under any other it is
//! asked behind that decision, and one decision more says the wait. What
//! that costs a waiting call is this entry's count less the `place`
//! entry's there.
//!
//! `--entry place_held`: the one call asked with a rule that takes the
//! last worker of each list and no other. A request's first decision names
//! workers the rule refuses, the rule is asked of each list, and the call
//! decides again among the workers it takes. What that costs a request is
//! this entry's count less the `place` entry's. A first decision that
//! names the rule's workers is taken at once, and asks the rule of no
//! list. A single request under a picker that takes turns, or under a
//! scorer that orders by its rows, is the
//! exception: its rule is asked of its list ahead of its first decision.
//! So is one under `passthrough`: the rule is asked on of the list in its
//! order behind the pick it refused, as far as the last worker, which is
//! the request's place, and no decision is made again.
//! So is a pair or an encode request where a profile that may decide a
//! side of its pair holds it. Its rule is asked of both of the pair's
//! lists ahead of its first decision, under every entry that states one,
//! and that decision is made among the workers the rule takes.
//!
//! `--entry place_but_first`: the one call asked with a rule that refuses
//! the first worker of each list and no other. Under a picker that takes
//! turns a single request's rule is asked of its list ahead of its first
//! ask, and the request is picked among the workers the rule takes: each
//! of them is read once. What a rule that refuses one worker costs such a
//! request is this entry's count less the `place` entry's. Under a scorer
//! that orders by its rows the rule is asked of the list ahead too, and
//! the request is decided whole among the workers the rule takes, but
//! where its place is drawn among them (above). Under a
//! profile that holds no request so, the rule is asked of the pick, and
//! of the list
//! where the pick is the worker it refuses. Under `passthrough` the pick
//! is the list's first worker: the rule is asked of it and of the next
//! one, which is the request's place.
//!
//! `--entry place_ruled_kept` and `--entry place_but_first_kept`: the
//! entry each is named for, with a cell lent beside the rule
//! ([`RuleCell`]) in a pair's cell and an encode request's. The run's
//! first request asks the rule of both lists, and every later one reads
//! the cell. What a kept verdict spares a request is the named entry's
//! count less this one's. A single request's cell lends no cell: its
//! count is the named entry's.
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

use smg_grand_central::engine::{RuleCell, WorkerRule};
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

/// The word of `--entry` that asks the one call with a rule that refuses
/// the first worker of each list and no other.
pub(super) const BUT_FIRST: &str = "place_but_first";

/// The word of `--entry` that asks [`ENTRY`]'s call with a cell lent
/// beside its rule.
pub(super) const KEPT: &str = "place_ruled_kept";

/// The word of `--entry` that asks [`BUT_FIRST`]'s call with a cell lent
/// beside its rule.
pub(super) const BUT_FIRST_KEPT: &str = "place_but_first_kept";

/// Whether `entry` asks the one call with a route's rule stated.
pub(super) fn names(entry: &str) -> bool {
    matches!(
        entry,
        ENTRY | HELD | ALONE | BUT_FIRST | KEPT | BUT_FIRST_KEPT
    )
}

/// The cell a pair's cell or an encode request's lends beside its rule,
/// where the run's entry lends one.
pub(super) type Kept = Option<&'static RuleCell>;

/// Whether `run`'s requests lend a cell beside their rule ([`KEPT`],
/// [`BUT_FIRST_KEPT`]).
fn lends_a_cell(run: &Run) -> bool {
    matches!(run.entry.as_str(), KEPT | BUT_FIRST_KEPT)
}

/// The cell `run`'s requests lend beside their rule, where they lend one
/// ([`lends_a_cell`]): one for the one fleet the run builds. Each call
/// makes a cell, and a run's cell calls it once.
pub(super) fn kept(run: &Run) -> Kept {
    lends_a_cell(run).then(|| &*Box::leak(Box::new(RuleCell::new())))
}

/// Whether this run's rule refuses each list's first worker alone
/// ([`BUT_FIRST`]).
static FIRST_OUT: AtomicBool = AtomicBool::new(false);

/// Whether this run's rule takes the prefills behind the first alone
/// ([`ALONE`]).
static PREFILLS: AtomicBool = AtomicBool::new(false);

/// Whether this run lends a cell beside its rule ([`KEPT`],
/// [`BUT_FIRST_KEPT`]).
static LENT: AtomicBool = AtomicBool::new(false);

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
    let but_first = matches!(run.entry.as_str(), BUT_FIRST | BUT_FIRST_KEPT);
    FIRST_OUT.store(but_first, Ordering::Relaxed);
    LENT.store(lends_a_cell(run), Ordering::Relaxed);
    STATED.store(stated, Ordering::Relaxed);
    stated
}

/// The route's rule a request states: the run's where its run states one,
/// and none otherwise. It admits every worker, under [`HELD`] the last
/// worker of each list alone, under [`BUT_FIRST`] every worker but each
/// list's first, and under [`ALONE`] every prefill behind its list's first
/// and no decode.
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

/// The result line's word for a run that states a rule.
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
