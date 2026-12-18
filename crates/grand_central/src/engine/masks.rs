//! Ascending position cursors for standing-veto full passes.

#[cfg(test)]
thread_local! {
    static CURSOR_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_cursor_steps() -> usize {
    CURSOR_STEPS.with(|c| c.replace(0))
}

/// Cursor over a sorted, ascending slice of row positions: amortized O(1) per
/// step across a dense pass.
///
/// Callers must pass positions in non-decreasing order; querying a position
/// behind an earlier one silently answers `false` in release builds and panics
/// in debug builds.
pub(crate) struct AscendingMask<'a> {
    sorted: &'a [u32],
    #[cfg(debug_assertions)]
    last: u32,
}

impl<'a> AscendingMask<'a> {
    #[inline]
    pub(crate) const fn new(sorted: &'a [u32]) -> Self {
        Self {
            sorted,
            #[cfg(debug_assertions)]
            last: 0,
        }
    }

    /// Whether a cursor walk over `mask_len` sorted positions costs no more
    /// comparisons than `queries` binary searches.
    #[inline]
    pub(crate) const fn cheaper(queries: usize, mask_len: usize) -> bool {
        if mask_len == 0 || queries == 0 {
            return false;
        }
        let steps_per_search = (mask_len.ilog2() as usize) + 1;
        queries.saturating_mul(steps_per_search) >= mask_len
    }

    #[inline]
    pub(crate) fn contains(&mut self, position: u32) -> bool {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                position >= self.last,
                "AscendingMask queried out of order: {position} after {}",
                self.last
            );
            self.last = position;
        }
        while let Some((&head, tail)) = self.sorted.split_first() {
            #[cfg(test)]
            CURSOR_STEPS.with(|c| c.set(c.get() + 1));
            if head < position {
                self.sorted = tail;
            } else {
                return head == position;
            }
        }
        false
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/masks/tests.rs"]
mod tests;
