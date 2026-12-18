//! A list's places by worker id.

use rustc_hash::FxHashMap;

use crate::engine::view::WorkerId;

/// Each id of a list with its worker's place, as a map and, under the controller, in rising order
/// of id. Empty where two rows of the list carry one id.
#[derive(Debug, Default)]
pub(super) struct Places {
    by_id: FxHashMap<WorkerId, u32>,
    #[cfg(feature = "controller")]
    ascending: Box<[(WorkerId, u32)]>,
}

impl Places {
    pub(super) fn of(ids: &[WorkerId]) -> Self {
        let mut by_id = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        for (&id, place) in ids.iter().zip(0u32..) {
            // An id two rows carry names neither of them.
            if by_id.insert(id, place).is_some() {
                return Self::default();
            }
        }
        #[cfg(feature = "controller")]
        let ascending = {
            let mut ascending: Vec<(WorkerId, u32)> = ids.iter().copied().zip(0u32..).collect();
            ascending.sort_unstable();
            ascending.into()
        };
        Self {
            by_id,
            #[cfg(feature = "controller")]
            ascending,
        }
    }

    pub(super) fn of_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id.get(&id).copied()
    }

    /// Whether no id has a place: the list is empty, or two of its rows carry one id.
    pub(super) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    #[cfg(feature = "controller")]
    pub(super) fn ascending(&self) -> &[(WorkerId, u32)] {
        &self.ascending
    }

    /// Prebuilt id-to-row index; empty if the list has duplicate ids.
    pub(super) fn by_id(&self) -> &FxHashMap<WorkerId, u32> {
        &self.by_id
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/records/places/tests.rs"]
mod tests;
