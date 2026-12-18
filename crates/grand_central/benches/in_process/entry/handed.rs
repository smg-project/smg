//! `--entry place_handed` measures placement with allocation and release on different
//! threads. As in the gateway, each side stays with its send and ends on drop. The benchmark
//! omits the load guard, response and runtime. `allocations_per_decision` counts caller
//! allocations. Plain and pair cells use this entry without a rule or named worker.
//!
//! Each caller, including the warmup thread, starts its own receiver on the first handoff.
//! As in the gateway, requests owing no events keep no sides. A run of such requests starts
//! no receiver. Timing ends with the callers. Pending drops may happen later or never if
//! the process exits first.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{sync_channel, SyncSender},
    },
    thread,
};

use smg_grand_central::tracking::{Placement, PlacementSide};

use super::Run;

pub(super) const ENTRY: &str = "place_handed";

/// A full queue blocks the next handoff, bounding the caller's lead at `AHEAD + 1` requests.
const AHEAD: usize = 256;

type Kept = (Box<PlacementSide>, Option<Box<PlacementSide>>);

static STATED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static HAND: SyncSender<Kept> = {
        let (hand, kept) = sync_channel::<Kept>(AHEAD);
        thread::spawn(move || kept.into_iter().for_each(drop));
        hand
    };
}

pub(super) fn stated(run: &Run) -> bool {
    let stated = run.entry == ENTRY;
    STATED.store(stated, Ordering::Relaxed);
    stated
}

/// Dispatch each boxed side before handoff. `None` means the receiver is gone.
pub(super) fn over(placement: Placement<'_>) -> Option<u32> {
    let (first, second) = placement.kept().sides();
    let mut first = Box::new(first);
    let mut second = second.map(Box::new);
    first.sent();
    if let Some(side) = &mut second {
        side.sent();
    }
    HAND.with(|hand| hand.send((first, second))).ok()?;
    Some(0)
}

pub(super) fn word() -> Option<&'static str> {
    STATED
        .load(Ordering::Relaxed)
        .then_some(" entry=place_handed")
}
