//! `--put-out N`: the cells of an admission whose scheduler has a queue
//! that lets its bands put a placed request out (`can_preempt`), and of the
//! call that takes a host's wait for it (`InProcess::preemptible`).
//!
//! The switch takes a single request's cell at the one call (`--entry
//! place`), under an admission that holds the requests' band under
//! `enforce`, beside no `--bands`, `--order` or `--reserve`:
//!
//! - `1`: the queue of the requests' own band says the word. A request with
//!   room is judged under the word, and its host takes no wait: it is
//!   listed nowhere. A request that takes a ticket has the right and finds
//!   nobody listed: it reads the list's counts, and no listing.
//! - `2`: that queue, and each request is of the band under it, whose own
//!   queue lets its requests be put out (`preemptible`), placed through
//!   the call that takes the wait: it is listed where it is placed, and
//!   leaves the list at its end.
//! - `3`: no queue says the word, and each request is placed through the
//!   call that takes the wait: what that call costs a spec that never
//!   asked for it.
//! - `4`: that queue, in a run of `enforced-turn`: each turn puts one
//!   request out ([`out`]).

use smg_grand_central::{
    engine::{PlaceRequest, Ticket, Unplaced, WorkerLists},
    policies::consistent_hashing::LentRing,
    tracking::Placement,
};

use super::{admitted::Ticketed, place, ruled, Host, Run, MODEL};

/// The band of a request that the queue's bands may put out: the one under
/// the band of the cell's requests, which the queue names.
const BELOW: i32 = -1;

/// The words of the queue that this run's scheduler lists for the band of
/// the cell's requests, which says `can_preempt`: `None` for a run whose
/// spec does not say the word. The queue keeps the cap `waiting` and the
/// wait of the other bands' queue. That one holds every band under the
/// requests', so the queue stands over a held band.
pub(super) fn queue(run: &Run, waiting: usize) -> Option<String> {
    let says = matches!(run.put_out, 1 | 2 | 4);
    says.then(|| format!(r#""size":{waiting},"timeout_ms":1000,"can_preempt":true"#))
}

/// Stops a run that states `--put-out` beside what the switch does not
/// take.
pub(super) fn fits(run: &Run) {
    if run.put_out == 0 {
        return;
    }
    assert!(
        run.admission == Some(true) && run.enforced,
        "--put-out: an admission under `enforce` that holds the requests' band"
    );
    assert!(
        !run.bands && run.order.is_none() && run.reserve == 0,
        "--put-out: beside no --bands, --order or --reserve"
    );
    assert!(
        run.entry == "place",
        "--put-out: the one call, --entry place"
    );
    assert!(
        !matches!(run.put_out, 2 | 3) || run.ticketed == Ticketed::No,
        "--put-out 2 and 3: requests with room, under --admission enforced"
    );
    assert!(
        run.put_out != 4 || run.ticketed == Ticketed::Turn,
        "--put-out 4: a run of enforced-turn"
    );
}

/// Whether this run's requests with room are placed through the entry that
/// takes the wait, and whether each is of the band that may be put out:
/// `None` for a run that places by the plain call.
pub(super) fn stated(run: &Run) -> Option<bool> {
    match run.put_out {
        2 => Some(true),
        3 => Some(false),
        _ => None,
    }
}

/// One request by the one call, through the call that takes its host's
/// wait: the request of [`place::one`], and its words. Under `LISTED` it
/// is of the band under the queue that says the word ([`BELOW`]), whose
/// own queue lets its requests be put out, so it is listed where it is
/// placed. The placement ends first, and the wait is
/// let go behind it: a request that nobody put out leaves the list there.
pub(super) fn one<const LISTED: bool>(
    host: &Host,
    rule: bool,
    ring: Option<&'static dyn LentRing>,
) -> Option<u32> {
    let admits = ruled::admits(rule);
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&place::PROMPT);
        request.prompt.entry = Some(&place::Whole);
        request.admits = admits;
        request.ring = ring;
        if LISTED {
            request.priority = BELOW;
        }
        request
    };
    let (mut answer, wait) = host.engine.preemptible(|| host.engine.place(&request));
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        place::said(placement);
    }
    drop(answer);
    drop(wait);
    Some(0)
}

/// A request of the band `priority` by the one call, with the ticket it
/// hands back.
fn asked<'h>(
    host: &'h Host,
    ticket: Option<Ticket>,
    priority: i32,
) -> Result<Placement<'h>, Unplaced> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.prompt.tokens = Some(&place::PROMPT);
    request.prompt.entry = Some(&place::Whole);
    request.ticket = ticket;
    request.priority = priority;
    host.engine.place(&request)
}

/// One turn of `--put-out 4`. A request of the band under the queue fills
/// the load limit on the one worker that the run left free
/// (`admitted::stand`), placed through the call that takes the wait: it is
/// listed. An arrival of the queue's band finds the load limit full: it
/// puts that request out, and takes a ticket. The host ends the request
/// put out and lets its wait go, which hands the room to the ticket: its
/// turn comes, and the arrival is placed with it. The host asks its wait
/// for nothing, so no ticket of a put-back is filed. That placement is
/// given up ahead of its send, so the next turn finds the load limit free.
fn out(host: &Host) {
    let (filled, wait) = host.engine.preemptible(|| asked(host, None, BELOW));
    let filled = filled.expect("the load limit is free where a turn starts");
    let waits = match asked(host, None, 0) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full, so the arrival takes a ticket: {other:?}"),
    };
    drop(filled);
    drop(wait);
    let placed = asked(host, Some(waits), 0).expect("the ticket's turn came");
    drop(placed);
}

/// The turn of a run of `--put-out 4`: `None` for every other run.
pub(super) fn turn_of(run: &Run) -> Option<fn(&Host)> {
    (run.put_out == 4).then_some(out as fn(&Host))
}

/// The word a run under `--put-out` adds to its result line.
pub(super) fn word(run: &Run) -> String {
    match run.put_out {
        0 => String::new(),
        stated => format!(" put_out={stated}"),
    }
}
