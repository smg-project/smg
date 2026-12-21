use std::cmp::Ordering;

#[cfg(test)]
thread_local! {
    static CURSOR_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_cursor_steps() -> usize {
    CURSOR_STEPS.with(|c| c.replace(0))
}

/// Callers must pass positions in non-decreasing order; a position behind an earlier one answers
/// `false` in release builds and panics in debug builds.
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
        let Some((&head, tail)) = self.sorted.split_first() else {
            return false;
        };
        #[cfg(test)]
        CURSOR_STEPS.with(|c| c.set(c.get() + 1));
        if head >= position {
            return head == position;
        }
        self.sorted = tail;
        let Some((&head, tail)) = self.sorted.split_first() else {
            return false;
        };
        #[cfg(test)]
        CURSOR_STEPS.with(|c| c.set(c.get() + 1));
        if head >= position {
            return head == position;
        }
        self.sorted = tail;
        self.seek(position)
    }

    #[cold]
    #[inline(never)]
    fn seek(&mut self, position: u32) -> bool {
        let len = self.sorted.len();
        if len == 0 {
            return false;
        }
        let mut lo = 0usize;
        let mut step = 1usize;
        let hi = loop {
            let probe = lo.saturating_add(step - 1).min(len - 1);
            #[cfg(test)]
            CURSOR_STEPS.with(|c| c.set(c.get() + 1));
            let Some(&value) = self.sorted.get(probe) else {
                self.sorted = &[];
                return false;
            };
            match value.cmp(&position) {
                Ordering::Less => {
                    lo = probe + 1;
                    if lo == len {
                        self.sorted = &[];
                        return false;
                    }
                    step = step.saturating_mul(2);
                }
                Ordering::Equal => {
                    self.sorted = self.sorted.get(probe..).unwrap_or_default();
                    return true;
                }
                Ordering::Greater => break probe,
            }
        };
        let window = self.sorted.get(lo..hi).unwrap_or_default();
        let at = lo
            + window.partition_point(|&p| {
                #[cfg(test)]
                CURSOR_STEPS.with(|c| c.set(c.get() + 1));
                p < position
            });
        self.sorted = self.sorted.get(at..).unwrap_or_default();
        self.sorted.first() == Some(&position)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/masks/tests.rs"]
mod tests;
