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
}

impl Kinds {
    /// The kinds of a list of `rows` workers, whose worker at each place
    /// states what `stated_at` answers for the place.
    ///
    /// `None` for a list of one kind, and for a list of no worker. Every
    /// worker of such a list is judged alike, and its rows are few to
    /// judge where a request comes to them: the list allocates nothing
    /// here. `None` for a list of more kinds than a judgement's word
    /// holds, too.
    pub(super) fn of(rows: usize, stated_at: impl Fn(usize) -> Stated) -> Option<Self> {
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
        Some(Self {
            stated: stated.into(),
            of_row: of_row.into(),
            places: places.into(),
            ends: next.into(),
        })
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
        // The kinds that meet the demands, a bit a kind.
        let mut meet = 0u64;
        let mut unmet = None;
        let Some(among) = among else {
            for (kind, &(vision, facts)) in self.stated.iter().enumerate() {
                match demands.unmet_by(vision, facts) {
                    None => meet |= 1 << kind,
                    failed => unmet = unmet.max(failed),
                }
            }
            if meet.is_power_of_two() {
                kept.extend_from_slice(self.places_of(meet.trailing_zeros() as usize));
            } else if meet != 0 {
                let rows = (0u32..).zip(&self.of_row);
                let met = rows.filter(|&(_, &kind)| (meet >> kind) & 1 != 0);
                kept.extend(met.map(|(place, _)| place));
            }
            return unmet;
        };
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
