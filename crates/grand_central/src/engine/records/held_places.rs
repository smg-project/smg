//! The places of a list that a request is held to, as their holder keeps
//! them.

use std::ops::Deref;

/// The places of a list that a request is held to, ascending: a list of
/// the holder's own, or every place of one kind of the list's workers,
/// lent by the list's records for as long as the list is lent
/// ([`PoolRecords::held_to`]).
///
/// Read as a slice, whichever it is. Places that are lent cost their
/// holder no allocation and no copy, and nothing is written for them: the
/// list keeps no count of their holders.
///
/// [`PoolRecords::held_to`]: super::PoolRecords::held_to
#[derive(Debug)]
pub(crate) enum HeldPlaces<'l> {
    /// The holder's own list of the places.
    Own(Vec<u32>),
    /// Every place of one kind of the list's workers, as the list's
    /// records keep them.
    Lent(&'l [u32]),
}

impl Deref for HeldPlaces<'_> {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        match self {
            Self::Own(places) => places,
            Self::Lent(places) => places,
        }
    }
}

impl From<Vec<u32>> for HeldPlaces<'_> {
    fn from(places: Vec<u32>) -> Self {
        Self::Own(places)
    }
}
