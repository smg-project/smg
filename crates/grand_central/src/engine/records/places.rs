//! A list's places by worker id.

use std::collections::hash_map::Entry;

use rustc_hash::FxHashMap;

use crate::engine::view::WorkerId;

/// Each id of a list with its worker's place, as a map and, under the controller, in rising order
/// of id. Empty where two rows of the list carry one id; [`Self::places_of_id`] still resolves
/// each id to all of its places in list order via a fallback map built only when a duplicate occurs.
#[derive(Debug, Default)]
pub(super) struct Places {
    by_id: FxHashMap<WorkerId, u32>,
    all_by_id: Option<Box<FxHashMap<WorkerId, Vec<u32>>>>,
    #[cfg(feature = "controller")]
    ascending: Box<[(WorkerId, u32)]>,
}

impl Places {
    pub(super) fn of(ids: &[WorkerId]) -> Self {
        let mut by_id = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        let mut duplicated = false;
        for (&id, place) in ids.iter().zip(0u32..) {
            // An id two rows carry names neither of them for unique-id lookups,
            // while keeping all places per id for O(1) session-hit fallback.
            match by_id.entry(id) {
                Entry::Vacant(slot) => {
                    slot.insert(place);
                }
                Entry::Occupied(_) => duplicated = true,
            }
        }
        if duplicated {
            let mut all_by_id: FxHashMap<WorkerId, Vec<u32>> =
                FxHashMap::with_capacity_and_hasher(by_id.len(), Default::default());
            for (&id, place) in ids.iter().zip(0u32..) {
                all_by_id.entry(id).or_default().push(place);
            }
            return Self {
                by_id: FxHashMap::default(),
                all_by_id: Some(Box::new(all_by_id)),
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
            all_by_id: None,
            #[cfg(feature = "controller")]
            ascending,
        }
    }

    pub(super) fn of_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id.get(&id).copied()
    }

    /// All places of `id` in list order, including when multiple rows share an id.
    pub(super) fn places_of_id(&self, id: WorkerId) -> &[u32] {
        if let Some(place) = self.by_id.get(&id) {
            return std::slice::from_ref(place);
        }
        self.all_by_id
            .as_deref()
            .and_then(|map| map.get(&id))
            .map_or(&[], Vec::as_slice)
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
