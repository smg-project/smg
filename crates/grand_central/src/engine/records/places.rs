//! A list's places by worker id.

use rustc_hash::FxHashMap;

use crate::engine::view::WorkerId;

/// Each id of a list with its first worker place, and under the controller the unique list in
/// rising order of id. When two rows carry one id, `unique` is false so [`Self::of_id`],
/// [`Self::by_id`] and [`Self::ascending`] stay empty while [`Self::first_of_id`] still resolves
/// in O(1).
#[derive(Debug, Default)]
pub(super) struct Places {
    by_id: FxHashMap<WorkerId, u32>,
    unique: bool,
    #[cfg(feature = "controller")]
    ascending: Box<[(WorkerId, u32)]>,
}

impl Places {
    pub(super) fn of(ids: &[WorkerId]) -> Self {
        let mut by_id = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        let mut unique = true;
        for (&id, place) in ids.iter().zip(0u32..) {
            // Keep the first row per id; a duplicate disables unique-id lookup.
            by_id
                .entry(id)
                .and_modify(|_| unique = false)
                .or_insert(place);
        }
        #[cfg(feature = "controller")]
        let ascending = if unique {
            let mut ascending: Vec<(WorkerId, u32)> = ids.iter().copied().zip(0u32..).collect();
            ascending.sort_unstable();
            ascending.into()
        } else {
            Box::default()
        };
        Self {
            by_id,
            unique,
            #[cfg(feature = "controller")]
            ascending,
        }
    }

    pub(super) fn of_id(&self, id: WorkerId) -> Option<u32> {
        self.unique.then(|| self.by_id.get(&id).copied()).flatten()
    }

    /// The first row carrying `id`, even when two rows of the list share an id.
    pub(super) fn first_of_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id.get(&id).copied()
    }

    /// Whether no id has a unique place: the list is empty, or two of its rows carry one id.
    pub(super) fn is_empty(&self) -> bool {
        !self.unique || self.by_id.is_empty()
    }

    #[cfg(feature = "controller")]
    pub(super) fn ascending(&self) -> &[(WorkerId, u32)] {
        &self.ascending
    }

    /// Prebuilt id-to-row index, or `None` when two rows carry one id.
    pub(super) fn by_id(&self) -> Option<&FxHashMap<WorkerId, u32>> {
        self.unique.then_some(&self.by_id)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/records/places/tests.rs"]
mod tests;
