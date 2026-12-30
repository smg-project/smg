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
