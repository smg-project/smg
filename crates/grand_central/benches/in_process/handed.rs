//! `--entry place_handed`: the one call ([`super::place`]) asked as the
//! `place` entry asks it, by a host that keeps each side of a request with
//! its send and lets it go on another thread.
//!
//! A caller places the request, splits the placement into its sides and
//! boxes each, as a gateway keeps a side with a worker's load guard. It says
//! each side's dispatch and hands the boxes to a thread of its own, which
//! lets them go: each side's end is said there, and what the request
//! allocated on the caller's thread is freed there. A run of `--callers N`
//! so holds `N` threads that place and `N` that let go. A caller waits where
//! it is [`AHEAD`] requests ahead of its thread. A request of which nothing
//! is owed keeps no side, as a gateway keeps none: nothing is handed.
//!
//! The cell shows what a count of one thread cannot: an allocation made on
//! one thread and freed on another. It takes a plain cell and a pair's, with
//! no rule and no named worker. It is no served request's route: no load
//! guard, no response and no runtime stand in it. The result line's
//! `allocations_per_decision` is what the callers' threads allocated.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{sync_channel, SyncSender},
    },
    thread,
};

use smg_grand_central::tracking::{Placement, PlacementSide};

use super::Run;

/// The word of `--entry` that asks the one call and hands each request's
/// sides to another thread.
pub(super) const ENTRY: &str = "place_handed";

/// How many requests a caller may be ahead of the thread that lets its
/// requests go.
const AHEAD: usize = 256;

/// A request's sides as its host keeps them: a single request's one side,
/// or a pair's two.
type Kept = (Box<PlacementSide>, Option<Box<PlacementSide>>);

/// Whether this run's requests are handed to another thread: what the
/// result line's word says.
static STATED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The calling thread's hand to the thread that lets its requests go.
    /// That thread is started at the caller's first request, and ends when
    /// the caller does.
    static HAND: SyncSender<Kept> = {
        let (hand, kept) = sync_channel::<Kept>(AHEAD);
        // Each side says its end at its drop, on this thread.
        thread::spawn(move || kept.into_iter().for_each(drop));
        hand
    };
}

/// Whether `run` hands each request's sides to another thread.
pub(super) fn stated(run: &Run) -> bool {
    let stated = run.entry == ENTRY;
    STATED.store(stated, Ordering::Relaxed);
    stated
}

/// The sides of `placement` as a host keeps them, each in a box of its own
/// and its dispatch said, handed to the calling thread's other thread.
/// `None` where that thread is gone.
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

/// The result line's word for a run that hands its requests' sides on.
pub(super) fn word() -> Option<&'static str> {
    STATED
        .load(Ordering::Relaxed)
        .then_some(" entry=place_handed")
}
