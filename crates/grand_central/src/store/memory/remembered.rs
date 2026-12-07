//! The leases a file remembers behind the end their dispatch deadline gave
//! them, so a dispatch said late is counted.
//!
//! A lease has [`DISPATCH_TTL`](crate::tracking::lease::DISPATCH_TTL) for
//! its dispatch. Past it the file ends each side that waits: the count is
//! given back and the engine is told the release. That end stands. Its host
//! may still send the request: it waited for something ahead of its send,
//! and its send comes late. The worker then runs a request the file no
//! longer holds, so no count reads it and no end of it is heard.
//!
//! So a file keeps a lease that end took off the file, as the end found it
//! ([`Remembered::keep`]): a single's lease, and a pair's each side of
//! which waited, stood chosen or had ended. A dispatch on the first side
//! that waited files it again ([`Remembered::take`]), and from there it is
//! a lease on file: the record's own side, or a pair's decode where its
//! prefill had ended.
//!
//! **A pair with a side in flight** stays on file by that side, and is
//! kept too, as the end found it: the side that waited reads issued, and
//! the other dispatched. While the lease stands on file, a dispatch on the
//! side its deadline ended takes that side up again there, and the kept
//! lease leaves. Where the side in flight ends first, the lease leaves the
//! file and its end is written here ([`Remembered::settle`]): from there it
//! is a lease that left the file, as above. A kept lease whose side still
//! reads dispatched while no lease stands on file left the file whole, by
//! a release, a record filed over it or its gateway's end: it files
//! nothing, and leaves at the dispatch that names it.
//!
//! One pair is not kept: a pair a side of which another word released as
//! abandoned. It leaves the file as it did: a lease filed again is told by
//! that state.
//!
//! **Two bounds, whichever comes first.** A file remembers a lease for
//! [`REMEMBERED_FOR`] from its end, and the last [`REMEMBERED`] ends at
//! most. Past either, a dispatch that names the lease meets none, as it did
//! before the file remembered any. A lease a gateway's page says was sent
//! stands outside the second bound (`Remembered::hold`, a served
//! controller's): its restore hands its dispatch with it.
//!
//! **The ways out.** A dispatch files the lease again. A release or an end
//! that names it says no send will come, and a record filed under its key
//! takes its place ([`Remembered::forget`]). Its gateway is let go, or its
//! gateway's pages are restored ([`Remembered::forget_gateways`]). Its file
//! is emptied ([`Remembered::clear`]).
//!
//! **No walk at an end or a dispatch.** Each end takes one place in the
//! order of the ends, and a lease is found by its key. A lease that leaves
//! ahead of its place leaves the place behind, empty: the front lets it go
//! when it reaches it. The places are the bound: a file keeps the last
//! [`REMEMBERED`] ends, whether or not a dispatch came for them since. An
//! end lets [`AGED_AN_END`] aged places go at most. The sweep that ends due
//! leases lets every aged place go, from the front
//! ([`Remembered::forget_aged`]): no timer runs for it. A gateway that is
//! let go takes one pass over what its files remember.
//!
//! A file that remembers nothing holds no table, with one exception. Both
//! are let go when the last place leaves and no held lease is left, and
//! when a dispatch takes the last held lease of a file with no place. A
//! held lease that leaves another way leaves them behind, empty: a word
//! that forgets it, its age at a read, its gateway let go. They stand
//! until the file's next place leaves, or a dispatch takes its next held
//! lease. The file itself holds one word for them ([`Remembered`]), so a
//! file of leases keeps its size.

use std::{collections::VecDeque, time::Instant};

use rustc_hash::FxHashMap;

use super::{FirstSaid, Key};
use crate::{
    store::{
        leases::{LeaseState, Sides},
        GatewayId,
    },
    tracking::lease::{Side, REMEMBERED, REMEMBERED_FOR},
};

/// One lease as the end of its dispatch deadline found it: both its parts,
/// whether its sides booked their key's requests ([`Kept::keyed`]), and
/// when that end came.
pub(super) struct Kept {
    /// Both parts as the end found them: each side that waited still reads
    /// issued, so the lease is filed again as it stood. A side that was in
    /// flight reads dispatched until its end is written
    /// ([`Remembered::settle`]).
    pub(super) sides: Sides,
    /// Whether the lease counted for its key on file, as its filing said:
    /// filed again, it counts the same.
    pub(super) keyed: bool,
    /// Whether the binding's canary decided the pair, as the door of the
    /// pair's decision filed it beside the decode side. `sides` holds no
    /// such word, so it is kept here: filed again, the pair's decode call
    /// follows the same decision. No single's lease says it.
    pub(super) canary: bool,
    /// The pair's first decision's word of the row of its prefill, as that
    /// door filed it beside the decode side: kept here as the canary's
    /// word is, so the pair filed again is held to the same row. `0` says
    /// none, and no single's lease says one.
    pub(super) prefill_row: u64,
    /// When the deadline's pass ended it: its age counts from here.
    ended: Instant,
}

/// The leases one file remembers, and the order their ends came in: one
/// word in the file, empty while the file remembers nothing. The two
/// tables stand behind it from the first end kept to the last place's
/// leave ([`Tables`]).
#[derive(Default)]
pub(super) struct Remembered(Option<Box<Tables>>);

/// The two tables of a file that remembers a lease.
#[derive(Default)]
struct Tables {
    /// Each remembered lease by its key.
    leases: FxHashMap<Key, Box<Kept>>,
    /// One place an end, the oldest first: when it came and whose it was.
    /// A place whose lease left since names no lease of `leases`, or one a
    /// later end kept under the same key: its instant tells the two apart.
    order: VecDeque<(Instant, Key)>,
}

/// The aged places one end lets go at most ([`Remembered::keep`]): two for
/// the one it adds, so the aged ones leave under any run of ends, and no
/// end walks the order.
const AGED_AN_END: usize = 2;

impl Remembered {
    /// Keeps the lease the deadline's pass ended at `ended`, under `key`,
    /// as the pass found it: with `keyed`, and with `said`, a pair's two
    /// words of its first decision ([`Kept::canary`],
    /// [`Kept::prefill_row`]). Aged places leave
    /// first, [`AGED_AN_END`] of them at most, then the oldest place where
    /// the file holds [`REMEMBERED`]. `true` where the first place is new:
    /// its file's pass is asked for it.
    pub(super) fn keep(
        &mut self,
        key: Key,
        sides: Sides,
        keyed: bool,
        said: FirstSaid,
        ended: Instant,
    ) -> bool {
        self.let_aged_go(ended, AGED_AN_END);
        let places = self.0.as_deref().map_or(0, |tables| tables.order.len());
        if places >= REMEMBERED {
            self.let_first_go();
        }
        let tables = self.0.get_or_insert_with(Box::default);
        let first = tables.order.is_empty();
        tables.order.push_back((ended, key));
        let (canary, prefill_row) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            prefill_row,
            ended,
        };
        tables.leases.insert(key, Box::new(kept));
        first
    }

    /// The lease remembered under `key`, read at `now`: `None` where the
    /// file remembers none, and for one at its age, which leaves here.
    pub(super) fn get(&mut self, key: &Key, now: Instant) -> Option<&Kept> {
        let tables = self.0.as_mut()?;
        let aged = aged(tables.leases.get(key)?.ended, now);
        if aged {
            tables.leases.remove(key);
            return None;
        }
        tables.leases.get(key).map(|kept| &**kept)
    }

    /// Holds the lease a gateway's page says was sent, under `key`, as
    /// [`Self::keep`] keeps one, and in no place of the order. So the
    /// bound of the places lets it go for no later end, and the dispatch
    /// its restore hands in the same step finds it ([`Self::take`]). Its
    /// age counts from `held` all the same. One the file remembers under
    /// the key leaves its place behind, empty, and its pair's two words
    /// of its first decision stay with the lease (`said`): a page states
    /// neither.
    #[cfg(feature = "controller")]
    pub(super) fn hold(
        &mut self,
        key: Key,
        sides: Sides,
        keyed: bool,
        said: FirstSaid,
        held: Instant,
    ) {
        let (canary, prefill_row) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            prefill_row,
            ended: held,
        };
        let tables = self.0.get_or_insert_with(Box::default);
        tables.leases.insert(key, Box::new(kept));
    }

    /// Takes the lease remembered under `key` out, for the dispatch that
    /// files it again. Its place stays behind, empty. A held lease stands
    /// in no place: the last one out of a file with no place takes both
    /// tables with it.
    pub(super) fn take(&mut self, key: &Key) -> Option<Kept> {
        let tables = self.0.as_mut()?;
        let kept = tables.leases.remove(key)?;
        if tables.order.is_empty() && tables.leases.is_empty() {
            self.clear();
        }
        Some(*kept)
    }

    /// A release or an end names `key`, or a record is filed under it: no
    /// send will come for the lease, and the file remembers it no more. A
    /// file that holds no table hashes no key. The tables are not let go
    /// here: where the lease was a held one, the last of a file with no
    /// place, they stand empty until the file's next place leaves.
    pub(super) fn forget(&mut self, key: &Key) {
        if let Some(tables) = &mut self.0 {
            tables.leases.remove(key);
        }
    }

    /// Writes the end `side` took into the pair remembered under `key`:
    /// the lease was kept while that side was in flight on file, and it
    /// left the file at that side's end, `ended`. From here it reads as a
    /// lease that left the file, at its own age: the side its deadline
    /// ended reads issued, and `side` as it ended. A file that remembers
    /// no lease under the key writes nothing: the lease passed a bound.
    ///
    /// A served controller's restore writes one more end so: a prefill
    /// that still waits in a pair the file remembers, where its gateway's
    /// pages list the decode alone (`MemoryStore::remember`).
    pub(super) fn settle(&mut self, key: &Key, side: Side, ended: LeaseState) {
        let Some(tables) = &mut self.0 else {
            return;
        };
        let Some(kept) = tables.leases.get_mut(key) else {
            return;
        };
        match &mut kept.sides.decode {
            Some(decode) if side == Side::Decode => decode.state = ended,
            _ => kept.sides.record.state = ended,
        }
    }

    /// Lets the places at their age at `now` go, from the front, with the
    /// leases they still name: the sweep's, once a pass of a file. A place
    /// inside its age ends the pass: the places stand in the order of
    /// their ends.
    pub(super) fn forget_aged(&mut self, now: Instant) {
        self.let_aged_go(now, usize::MAX);
    }

    /// [`Self::forget_aged`] over `places` of them at most.
    fn let_aged_go(&mut self, now: Instant, places: usize) {
        for _ in 0..places {
            let first = self.0.as_deref().and_then(|tables| tables.order.front());
            if !first.is_some_and(|&(ended, _)| aged(ended, now)) {
                return;
            }
            self.let_first_go();
        }
    }

    /// The key of each lease the file remembers. A term's rise keeps the
    /// table that names the file of a term one of them is of, as it keeps
    /// a filed lease's: a dispatch can file the lease again.
    pub(super) fn keys(&self) -> impl Iterator<Item = &Key> {
        self.0.iter().flat_map(|tables| tables.leases.keys())
    }

    /// When the first place reaches its age: the instant its file's pass
    /// is next asked for. `None` for a file that remembers nothing.
    pub(super) fn first_leaves(&self) -> Option<Instant> {
        let &(ended, _) = self.0.as_deref()?.order.front()?;
        ended.checked_add(REMEMBERED_FOR)
    }

    /// The gateways of `gone`, sorted, are let go: their leases leave. One
    /// pass over what the file remembers, under its turn.
    pub(super) fn forget_gateways(&mut self, gone: &[GatewayId]) {
        if let Some(tables) = &mut self.0 {
            let leases = &mut tables.leases;
            leases.retain(|(gateway, _), _| gone.binary_search(gateway).is_err());
        }
    }

    /// The file is emptied: it remembers nothing.
    pub(super) fn clear(&mut self) {
        self.0 = None;
    }

    /// The first place leaves, with the lease it still names: the one kept
    /// at that place's own instant. A lease a later end kept under the
    /// same key stands, and so does a held one. The last place takes both
    /// tables with it, where no held lease is left.
    fn let_first_go(&mut self) {
        let Some(tables) = &mut self.0 else {
            return;
        };
        if let Some((ended, key)) = tables.order.pop_front() {
            let leases = &mut tables.leases;
            if leases.get(&key).is_some_and(|kept| kept.ended == ended) {
                leases.remove(&key);
            }
        }
        if tables.order.is_empty() && tables.leases.is_empty() {
            self.clear();
        }
    }

    /// How many leases the file remembers, and how many places stand.
    #[cfg(test)]
    pub(super) fn held(&self) -> (usize, usize) {
        let held = |tables: &Tables| (tables.leases.len(), tables.order.len());
        self.0.as_deref().map_or((0, 0), held)
    }

    /// The room each of the two tables holds, in leases and in places.
    #[cfg(test)]
    fn room(&self) -> (usize, usize) {
        let room = |tables: &Tables| (tables.leases.capacity(), tables.order.capacity());
        self.0.as_deref().map_or((0, 0), room)
    }
}

/// Whether a lease ended at `ended` stands at its age at `now`.
fn aged(ended: Instant, now: Instant) -> bool {
    now.saturating_duration_since(ended) >= REMEMBERED_FOR
}

#[cfg(test)]
#[path = "../../../tests/unit/store/memory/remembered/tests.rs"]
mod tests;
