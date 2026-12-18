//! `--put-out` measures preemption and the cost of taking a host wait in a single-request
//! `place` cell. See `fits` for the admission and queue restrictions.
//!
//! - `1` grants preemption without taking a wait. No placement is listed, so a ticket
//!   checks the counts without reading a listing.
//! - `2` lists lower-priority placements through `InProcess::preemptible`.
//! - `3` measures that same call with no queue granting preemption.
//! - `4` measures one preemption per `enforced-turn` (see `out`).

use smg_grand_central::{
    engine::{PlaceRequest, Ticket, Unplaced, WorkerLists},
    policies::consistent_hashing::LentRing,
    tracking::Placement,
};

use super::{admitted::Ticketed, place, ruled, Host, Run, MODEL};

/// Priority immediately below the queue that can preempt.
const BELOW: i32 = -1;

/// Use the same size and timeout as the queue covering all lower priorities.
pub(super) fn queue(run: &Run, waiting: usize) -> Option<String> {
    let says = matches!(run.put_out, 1 | 2 | 4);
    says.then(|| format!(r#""size":{waiting},"timeout_ms":1000,"can_preempt":true"#))
}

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

/// For requests with room, `Some` takes a wait and `true` selects the preemptible priority.
/// `None` uses plain placement.
pub(super) fn stated(run: &Run) -> Option<bool> {
    match run.put_out {
        2 => Some(true),
        3 => Some(false),
        _ => None,
    }
}

/// As in `place::one`, with a host wait. End the placement before dropping the wait so a
/// listed request that escaped preemption leaves the list.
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

/// The lower-priority request fills the worker `admitted::stand` left free. Priority 0
/// preempts it and takes a ticket. End the placement and release its wait to hand the room
/// to that ticket. Leaving the wait unread avoids filing a put-back ticket. Drop the retry
/// before send so the next turn starts with room.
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

pub(super) fn turn_of(run: &Run) -> Option<fn(&Host)> {
    (run.put_out == 4).then_some(out as fn(&Host))
}

pub(super) fn word(run: &Run) -> String {
    match run.put_out {
        0 => String::new(),
        stated => format!(" put_out={stated}"),
    }
}
