//! The sheds the engine answers, counted by reason and by name.
//!
//! A shed bears a reason ([`ShedReason`]) and the name of the stage or the
//! check that stopped its decision. The engine counts each shed where its
//! answer to a host is final, and a scrape reads the counts as one family
//! ([`InProcess::render_series`]):
//!
//! - **The placing call** counts the shed it answers its host, at its two
//!   doors ([`InProcess::place`], [`InProcess::place_overriding`]). A call
//!   may decide more than once, and may take a decision's shed back or
//!   answer it under another name: the call's answer alone is counted,
//!   once. Every other placing door falls to one of the two where this
//!   engine decides.
//! - **A whole decision that a host asks for** counts its shed where it is
//!   handed over ([`InProcess::decide_at`],
//!   [`InProcess::decide_encode_at`]).
//! - **A controller** counts the shed of a decision at the one place its
//!   answer leaves from ([`Loaded::count_answered`]), so a decision that
//!   is answered `Busy` in its stead counts nothing.
//! - **A pair's decode decided again** counts nothing, in a host's own
//!   process ([`InProcess::decode_placed`]) and at a controller: a call
//!   that takes no decode leaves the pair as it stood, and its host keeps
//!   the decode first decided. No request is refused by it.
//! - **A host that asks a request once more** inside its own call, behind
//!   a shed a placing call answered it, takes that shed's count back
//!   ([`InProcess::take_back`]). Its call then counts its answer once, as
//!   a placing call does. A scrape that read the count meanwhile is told
//!   no lower number behind it ([`Sheds::told`]).
//!
//! The engine that decides a shed counts it. A host that places by its
//! controller's answer counts nothing for a shed that answer states: the
//! controller counted it. Where that host's own engine decides the request,
//! or refuses a ticket of its own, the host counts.
//!
//! A count is the engine's own, for its life: it goes on across the
//! documents put in force, as the count of the tenants' cuts does. The table
//! keeps [`NAMES`] names, in the order their first shed came. A document
//! names its own stages and a host its plugins', so a name behind those
//! counts under [`OTHER`] and the page stays bounded.
//!
//! No request that its first ask places runs any of this module. A request
//! that is shed pays the lookup of its name among the names kept, and one
//! addition. A shed that its host takes back pays one lookup and one
//! subtraction more, whatever the host's next ask answers.

use std::{
    array,
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
};

use super::{unplaced::Unplaced, InProcess, Loaded};
#[cfg(feature = "controller")]
use crate::engine::decision::Decision;
use crate::engine::decision::ShedReason;

/// How many names the table keeps a count for. A shed under a later name
/// counts under [`OTHER`].
const NAMES: usize = 64;

/// The name a shed counts under where the table keeps [`NAMES`] others. A
/// stage that bears this very name counts here too: the page holds one row
/// of it.
const OTHER: &str = "other";

/// The reasons of a shed, in the order of a name's counts ([`place`]).
const REASONS: [ShedReason; 5] = [
    ShedReason::Saturated,
    ShedReason::FlowLimit,
    ShedReason::NoEndpoints,
    ShedReason::PolicyDeclined,
    ShedReason::Deadline,
];

/// A reason's place in a name's counts, under the length of [`REASONS`].
/// Every reason is named here: one added to the enum does not build until
/// it takes a place.
const fn place(reason: ShedReason) -> usize {
    match reason {
        ShedReason::Saturated => 0,
        ShedReason::FlowLimit => 1,
        ShedReason::NoEndpoints => 2,
        ShedReason::PolicyDeclined => 3,
        ShedReason::Deadline => 4,
    }
}

/// The sheds an engine answered, a count for each reason of each name.
#[derive(Debug)]
pub(super) struct Sheds {
    /// The names counted so far, in the order their first shed came: each
    /// is written once, into the first place that is free.
    names: [OnceLock<&'static str>; NAMES],
    /// A name's counts by reason, at the name's place. The last row is
    /// [`OTHER`]'s.
    counts: [[AtomicU64; REASONS.len()]; NAMES + 1],
    /// The highest number a scrape was told of each count, at the count's
    /// place ([`Self::told`]): a count taken back behind a scrape
    /// ([`Self::take_back`]) is told no lower at the next.
    read: [[AtomicU64; REASONS.len()]; NAMES + 1],
}

impl Sheds {
    /// A table that counted nothing, on the heap: an engine holds one
    /// pointer of it.
    pub(super) fn new() -> Box<Self> {
        Box::new(Self {
            names: array::from_fn(|_| OnceLock::new()),
            counts: array::from_fn(|_| array::from_fn(|_| AtomicU64::new(0))),
            read: array::from_fn(|_| array::from_fn(|_| AtomicU64::new(0))),
        })
    }

    /// Counts one shed for `reason` under `name`: the lookup of the name,
    /// and one addition.
    fn count(&self, reason: ShedReason, name: &'static str) {
        self.counts[self.row(name)][place(reason)].fetch_add(1, Ordering::Relaxed);
    }

    /// Takes one shed back from `reason` under `name`, where the table
    /// counted one: a count at zero stays at zero. The name is read among
    /// the names kept and takes no place of its own: one the table keeps no
    /// row for counted under [`OTHER`], and is taken back there.
    fn take_back(&self, reason: ShedReason, name: &'static str) {
        let mut names = self.names.iter().map_while(OnceLock::get);
        let row = names.position(|kept| *kept == name).unwrap_or(NAMES);
        let less = |count: u64| count.checked_sub(1);
        let count = &self.counts[row][place(reason)];
        // A count at zero is left as it stands: the update's refusal says
        // so, and nothing reads it.
        let _ = count.try_update(Ordering::Relaxed, Ordering::Relaxed, less);
    }

    /// The row `name` counts in: its own, which a new name takes as the
    /// first free one, and [`OTHER`]'s where none is free. A place another
    /// thread took meanwhile is read as it stands, so one name holds one
    /// row.
    fn row(&self, name: &'static str) -> usize {
        if name == OTHER {
            return NAMES;
        }
        let kept = |place: &OnceLock<&'static str>| *place.get_or_init(|| name) == name;
        self.names.iter().position(kept).unwrap_or(NAMES)
    }

    /// Tells each count that stands above zero, with its reason and its
    /// name: the names in the order their first shed came, [`OTHER`] last,
    /// and a name's counts in the reasons' order.
    ///
    /// A count is told no lower than a scrape was told it before: the page
    /// is a counter's, and every rate takes a counter that reads lower for
    /// a restart. Sheds that a scrape read ahead of their take-back
    /// ([`Self::take_back`]) so stand on the page until the sheds that
    /// follow under their reason and name reach that number.
    fn told(&self, mut tell: impl FnMut(ShedReason, &'static str, u64)) {
        let names = self.names.iter().map_while(OnceLock::get).copied();
        for (name, row) in names.zip(0..).chain([(OTHER, NAMES)]) {
            let counts = self.counts[row].iter().zip(&self.read[row]);
            for (reason, (count, read)) in REASONS.into_iter().zip(counts) {
                let count = count.load(Ordering::Relaxed);
                let count = read.fetch_max(count, Ordering::Relaxed).max(count);
                if count > 0 {
                    tell(reason, name, count);
                }
            }
        }
    }
}

impl InProcess {
    /// Counts one shed this engine answers, for `reason` under `name`.
    /// Out of line and cold: a request that is placed runs none of it.
    #[cold]
    #[inline(never)]
    pub(super) fn count_shed(&self, reason: ShedReason, name: &'static str) {
        self.sheds.count(reason, name);
    }

    /// [`Self::count_shed`] of `unplaced` where it is a shed. Any other
    /// answer counts nothing: a request that waits on a ticket, one the
    /// engine refused to decide, and one with no worker for its asks.
    #[cold]
    #[inline(never)]
    pub(super) fn count_unplaced(&self, unplaced: &Unplaced) {
        if let Unplaced::Shed {
            reason, emptied_by, ..
        } = *unplaced
        {
            self.sheds.count(reason, emptied_by);
        }
    }

    /// A host's word that `shed`, which a placing call of this engine
    /// answered it, is not its request's answer: the shed's count is taken
    /// back, and any other miss does nothing.
    ///
    /// The host asks the request once more inside its own call, and that
    /// ask's answer counts as any placing call's does ([`Self::place`]): the
    /// host's call counts its answer once. A scrape that read the count
    /// meanwhile is told no lower number behind it.
    #[cold]
    #[inline(never)]
    pub fn take_back(&self, shed: &Unplaced) {
        if let Unplaced::Shed {
            reason, emptied_by, ..
        } = *shed
        {
            self.sheds.take_back(reason, emptied_by);
        }
    }

    /// [`Self::count_shed`] of `decision` where it is a shed. A pick and a
    /// queue count nothing. A controller alone hands a decision over so
    /// ([`Loaded::count_answered`]).
    #[cfg(feature = "controller")]
    #[cold]
    #[inline(never)]
    pub(super) fn count_decided(&self, decision: &Decision) {
        if let Decision::Shed(shed) = decision {
            self.sheds.count(shed.reason, shed.emptied_by);
        }
    }

    /// The sheds this engine answered, as its page tells them: each count
    /// above zero, with its reason and its name ([`Sheds::told`]).
    pub(super) fn sheds_told(&self, tell: impl FnMut(ShedReason, &'static str, u64)) {
        self.sheds.told(tell);
    }
}

/// A shed's count that the placing call owes ([`InProcess::place`]): it is
/// counted as this value drops, behind the hand-over of the call's answer.
///
/// The door makes the value of the two words of a shed it answers, and
/// hands the answer on. A count ahead of the hand-over is a call made
/// while the door still holds the answer: the answer then stood in a room
/// of the door's own and was copied out to its host on every call, placed
/// or shed. The first build of this count did so, and every placing call
/// read 25 to 30 instructions more, counted with Callgrind. Counted behind
/// the hand-over, the answer is written once, into the host's room, and a
/// placed request pays the test alone.
///
/// The door makes it by its fields: a function that made it would be such
/// a call too.
pub(super) struct Owed<'e> {
    /// The engine whose table counts the shed.
    pub(super) engine: &'e InProcess,
    /// The shed's reason.
    pub(super) reason: ShedReason,
    /// The name the shed is answered under.
    pub(super) name: &'static str,
}

impl Drop for Owed<'_> {
    fn drop(&mut self) {
        self.engine.count_shed(self.reason, self.name);
    }
}

impl Loaded<'_, '_> {
    /// Counts `decision` where it is a shed, for a host that hands the
    /// decision over itself ([`InProcess::count_decided`]): a controller's
    /// deciding thread, where its answer leaves.
    #[cfg(feature = "controller")]
    pub(crate) fn count_answered(self, decision: &Decision) {
        self.object.count_decided(decision);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/sheds/tests.rs"]
pub(super) mod tests;
