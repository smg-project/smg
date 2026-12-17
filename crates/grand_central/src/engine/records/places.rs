//! A list's places by worker id.

use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;

use crate::engine::view::WorkerId;

/// Each id of a list with its worker's place, as a map and, under the controller, in rising order
/// of id. Empty where two rows of the list carry one id; [`Self::first_of_id`] still resolves
/// each id to its first place in O(1) via a fallback map built only when a duplicate occurs.
#[derive(Debug, Default)]
pub(super) struct Places {
    by_id: FxHashMap<WorkerId, u32>,
    first_by_id: Option<Box<FxHashMap<WorkerId, u32>>>,
    #[cfg(feature = "controller")]
    ascending: Box<[(WorkerId, u32)]>,
}

impl Places {
    pub(super) fn of(ids: &[WorkerId]) -> Self {
        let mut by_id = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        let mut duplicated = false;
        for (&id, place) in ids.iter().zip(0u32..) {
            // An id two rows carry names neither of them for unique-id lookups,
            // while keeping each id's first place for O(1) session-hit fallback.
            match by_id.entry(id) {
                Entry::Vacant(slot) => {
                    slot.insert(place);
                }
                Entry::Occupied(_) => duplicated = true,
            }
        }
        if duplicated {
            return Self {
                by_id: FxHashMap::default(),
                first_by_id: Some(Box::new(by_id)),
                #[cfg(feature = "controller")]
                ascending: Box::default(),
            };
        }
        #[cfg(feature = "controller")]
        let ascending = {
            let mut ascending: Vec<(WorkerId, u32)> = ids.iter().copied().zip(0u32..).collect();
            ascending.sort_unstable();
            ascending.into()
        };
        Self {
            by_id,
            first_by_id: None,
            #[cfg(feature = "controller")]
            ascending,
        }
    }

    pub(super) fn of_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id.get(&id).copied()
    }

    /// First place of `id` in the list, including when two rows share an id.
    pub(super) fn first_of_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id
            .get(&id)
            .or_else(|| self.first_by_id.as_deref().and_then(|map| map.get(&id)))
            .copied()
    }

    /// Whether no id has a place: the list is empty, or two of its rows carry one id.
    pub(super) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    #[cfg(feature = "controller")]
    pub(super) fn ascending(&self) -> &[(WorkerId, u32)] {
        &self.ascending
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/records/places/tests.rs"]
mod tests;
