//! The kinds of worker a list holds, by what each states for a request's
//! hard demands.
//!
//! Workers registered alike state the same things: one runtime, one
//! window, the same word on images. So a list of many workers holds few
//! kinds, and a demand is judged alike of every worker of a kind. A list's
//! records keep its kinds, made once a list ([`Kinds::of`]). A demand that
//! a worker of the list fails is then judged once a kind, and the places
//! of the kinds that meet it are kept with no row judged
//! ([`Kinds::meeting`]).
//!
//! The rows of a kind are a set a rotation turns: the workers a request
//! is picked among where that kind alone meets its demand. The list keeps
//! the key of each such set, made with the kinds, so that pick folds no
//! row ([`Kinds::key_at`]). It lends the places of that kind as it keeps
//! them to the call that is held to them, so the hold allocates nothing
//! and copies no place ([`Kinds::held_to`]).

use super::HeldPlaces;
use crate::engine::demands::{DemandFacts, Demands, UnmetDemand};

/// The most kinds a list's records keep: a judgement's answers stand in
/// one word, a bit a kind. A list that holds more keeps none, and its rows
/// are judged one by one.
const MOST: usize = u64::BITS as usize;

/// What a worker states for a request's hard demands: whether it takes
/// images, the bit its row carries, and the facts it states beside its
/// row.
pub(super) type Stated = (bool, DemandFacts);

/// The kinds of worker a list holds. The workers that state one thing for
/// a request's hard demands ([`Stated`]) are one kind, numbered in the
/// order the list first holds one of them.
///
/// Made once a list, from the half of its records no request changes. A
/// list holds as many kinds as its workers state different things: two
/// where it mixes two runtimes, and seldom more than a few.
#[derive(Debug)]
pub(super) struct Kinds {
    /// What each kind's workers state.
    stated: Box<[Stated]>,
    /// Each row's kind, by its place in the list.
    of_row: Box<[u8]>,
    /// The places of each kind's rows, ascending, one kind behind another.
    places: Box<[u32]>,
    /// Where each kind's places end in `places`.
    ends: Box<[u32]>,
    /// The key of the set of each kind's rows, as a rotation keys the rows
    /// a pass kept: folded once, of the kind's rows in the order of its
    /// places ([`Self::of`]).
    keys: Box<[u64]>,
}

impl Kinds {
    /// The kinds of a list of `rows` workers, whose worker at each place
    /// states what `stated_at` answers for the place. `key_of` answers the
    /// key of the set of the rows at the places it is handed, in their
    /// order: it is asked once a kind, of the kind's places.
    ///
    /// `None` for a list of one kind, and for a list of no worker. Every
    /// worker of such a list is judged alike, and its rows are few to
    /// judge where a request comes to them: the list allocates nothing
    /// here. `None` for a list of more kinds than a judgement's word
    /// holds, too.
    pub(super) fn of(
        rows: usize,
        stated_at: impl Fn(usize) -> Stated,
        key_of: impl Fn(&[u32]) -> u64,
    ) -> Option<Self> {
        if rows == 0 {
            return None;
        }
        let first = stated_at(0);
        // The first row of a second kind: nothing is kept ahead of it.
        let second = (1..rows).find(|&place| stated_at(place) != first)?;
        let mut stated = vec![first];
        let mut of_row = vec![0u8; rows];
        for (place, kind_of) in of_row.iter_mut().enumerate().skip(second) {
            let row = stated_at(place);
            let kind = match stated.iter().position(|kind| *kind == row) {
                Some(kind) => kind,
                None if stated.len() == MOST => return None,
                None => {
                    stated.push(row);
                    stated.len() - 1
                }
            };
            *kind_of = kind as u8;
        }
        // Each kind's count of rows, then where its places start.
        let mut next = vec![0u32; stated.len()];
        for &kind in &of_row {
            if let Some(count) = next.get_mut(usize::from(kind)) {
                *count += 1;
            }
        }
        let mut start = 0;
        for count in &mut next {
            let held = *count;
            *count = start;
            start += held;
        }
        // Every row in the list's order: a kind's places are ascending.
        // Each kind's start moves to its end.
        let mut places = vec![0u32; rows];
        for (place, &kind) in (0u32..).zip(&of_row) {
            let Some(at) = next.get_mut(usize::from(kind)) else {
                continue;
            };
            if let Some(slot) = places.get_mut(*at as usize) {
                *slot = place;
            }
            *at += 1;
        }
        let mut kinds = Self {
            stated: stated.into(),
            of_row: of_row.into(),
            places: places.into(),
            ends: next.into(),
            keys: Box::default(),
        };
        let keys = (0..kinds.stated.len()).map(|kind| key_of(kinds.places_of(kind)));
        let keys: Box<[u64]> = keys.collect();
        kinds.keys = keys;
        Some(kinds)
    }

    /// The places of the list whose worker meets `demands`, pushed onto
    /// `kept`, and the demand that left the others out: what a walk of the
    /// list's rows keeps and answers
    /// ([`PoolRecords::meeting`](super::PoolRecords::meeting)), to the
    /// letter.
    ///
    /// The demands are judged once a kind. Of every place, each kind is
    /// judged: where one kind meets the demands its places are copied as
    /// they stand, and where several do each row's kind is read, in the
    /// list's order. Of `among` alone, a kind is judged at the first of
    /// those places that is of it, and each place is kept by its row's
    /// kind, in the places' order: a kind none of them is of is not
    /// judged, so a request held to one place is judged once, as a walk of
    /// that place judges it. A place the list does not hold is passed
    /// over.
    ///
    /// The answer is the last of the demands that the kinds left out fail
    /// first ([`UnmetDemand`]), among the kinds a place judged is of:
    /// every kind where every place is judged, since each kind holds a
    /// row.
    pub(super) fn meeting(
        &self,
        demands: Demands,
        among: Option<&[u32]>,
        kept: &mut Vec<u32>,
    ) -> Option<UnmetDemand> {
        let Some(among) = among else {
            let (meet, unmet) = self.judged(demands);
            if meet.is_power_of_two() {
                kept.extend_from_slice(self.places_of(meet.trailing_zeros() as usize));
            } else if meet != 0 {
                self.keep_several(meet, kept);
            }
            return unmet;
        };
        // The kinds that meet the demands, a bit a kind.
        let mut meet = 0u64;
        let mut unmet = None;
        // The kinds judged so far, a bit a kind: one of the places is of
        // each.
        let mut judged = 0u64;
        for &place in among {
            let Some(&kind) = self.of_row.get(place as usize) else {
                continue;
            };
            let bit = 1u64 << kind;
            if judged & bit == 0 {
                judged |= bit;
                let Some(&(vision, facts)) = self.stated.get(usize::from(kind)) else {
                    continue;
                };
                match demands.unmet_by(vision, facts) {
                    None => meet |= bit,
                    failed => unmet = unmet.max(failed),
                }
            }
            if meet & bit != 0 {
                kept.push(place);
            }
        }
        unmet
    }

    /// [`Self::meeting`] of every place for a holder of the places: what
    /// that judgement keeps and answers, with the places as their holder
    /// keeps them ([`HeldPlaces`]). Where one kind alone meets the demands
    /// its places are lent as the list keeps them: nothing is allocated,
    /// no place is copied and nothing is written. Where several kinds do,
    /// their places are written into a list of the holder's own, sized for
    /// the list. No places where no kind meets the demands.
    pub(super) fn held_to(
        &self,
        demands: Demands,
    ) -> (Option<UnmetDemand>, Option<HeldPlaces<'_>>) {
        let (meet, unmet) = self.judged(demands);
        if meet == 0 {
            return (unmet, None);
        }
        if meet.is_power_of_two() {
            let alone = self.places_of(meet.trailing_zeros() as usize);
            debug_assert!(!alone.is_empty(), "each kind holds a row");
            return (unmet, Some(HeldPlaces::Lent(alone)));
        }
        let mut kept = Vec::with_capacity(self.of_row.len());
        self.keep_several(meet, &mut kept);
        (unmet, Some(HeldPlaces::Own(kept)))
    }

    /// The kinds whose workers meet `demands`, a bit a kind, and the last
    /// of the demands that the other kinds fail first: the judgement of
    /// every place, once a kind, with no place kept. Built into its two
    /// callers ([`Self::meeting`], [`Self::held_to`]): each runs the walk
    /// in its own lines.
    #[inline(always)]
    fn judged(&self, demands: Demands) -> (u64, Option<UnmetDemand>) {
        let mut meet = 0u64;
        let mut unmet = None;
        for (kind, &(vision, facts)) in self.stated.iter().enumerate() {
            match demands.unmet_by(vision, facts) {
                None => meet |= 1 << kind,
                failed => unmet = unmet.max(failed),
            }
        }
        (meet, unmet)
    }

    /// The places of the rows of the several kinds of `meet`, pushed onto
    /// `kept` in the list's order: each row's kind is read. Built into its
    /// two callers.
    #[inline(always)]
    fn keep_several(&self, meet: u64, kept: &mut Vec<u32>) {
        let rows = (0u32..).zip(&self.of_row);
        let met = rows.filter(|&(_, &kind)| (meet >> kind) & 1 != 0);
        kept.extend(met.map(|(place, _)| place));
    }

    /// The key of the set of the rows at `places`, where they are every
    /// row of one kind in the list's order ([`Self::of`]): what a
    /// judgement of every place keeps where one kind alone meets the
    /// demands ([`Self::meeting`]), and what a rule keeps that takes the
    /// workers of one kind. It is the key a rotation folds of those rows,
    /// answered as the list keeps it.
    ///
    /// Places the list lent are the kind's own, known by where they stand
    /// ([`Self::held_to`]): no place is compared. Any others are held to
    /// the kind's, compared as they stand, four bytes a place: places that
    /// are as many as a kind's and are not its rows have no key here.
    /// `None` for those, for the rows of several kinds, and for no place.
    ///
    /// Asked by whoever turns the set, of the places it holds: nothing is
    /// told by the judgement that kept them. Told there, beside the
    /// judgement's answer, the key cost every judgement 38 instructions,
    /// counted with Callgrind: the walk went out of the line of its one
    /// caller.
    #[inline]
    pub(super) fn key_at(&self, places: &[u32]) -> Option<u64> {
        let kind = usize::from(*self.of_row.get(*places.first()? as usize)?);
        let own = self.places_of(kind);
        if !std::ptr::eq(own, places) && own != places {
            return None;
        }
        self.keys.get(kind).copied()
    }

    /// The places of the rows of `kind`, ascending. None for a kind the
    /// list does not hold.
    fn places_of(&self, kind: usize) -> &[u32] {
        let before = kind.checked_sub(1).and_then(|before| self.ends.get(before));
        let start = before.copied().unwrap_or(0) as usize;
        let end = self.ends.get(kind).copied().unwrap_or(0) as usize;
        self.places.get(start..end).unwrap_or_default()
    }

    /// How many kinds the list holds: two at the least.
    #[cfg(test)]
    pub(super) fn count(&self) -> usize {
        self.stated.len()
    }
}
