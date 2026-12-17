//! Constant-time standing-veto lookup masks and ascending position cursors.

use super::view::Constraints;

#[cfg(any(feature = "controller", test))]
mod tls {
    use std::cell::RefCell;

    const SLOTS: usize = 4;

    struct Bits {
        words: Vec<u64>,
        used: usize,
        ptr: usize,
        len: usize,
    }

    impl Bits {
        const fn new() -> Self {
            Self {
                words: Vec::new(),
                used: 0,
                ptr: 0,
                len: 0,
            }
        }

        fn reset(&mut self) {
            if let Some(active) = self.words.get_mut(..self.used) {
                active.fill(0);
            }
            self.used = 0;
            self.ptr = 0;
            self.len = 0;
        }

        fn replace(&mut self, positions: &[u32]) {
            self.reset();
            if positions.is_empty() {
                return;
            }
            let needed = positions
                .iter()
                .map(|&p| p as usize / 64)
                .max()
                .unwrap_or(0)
                + 1;
            if self.words.len() < needed {
                self.words.resize(needed, 0);
            }
            for &pos in positions {
                if let Some(word) = self.words.get_mut(pos as usize / 64) {
                    *word |= 1u64 << (pos % 64);
                }
            }
            self.used = needed;
            self.ptr = positions.as_ptr().addr();
            self.len = positions.len();
        }

        #[inline]
        fn matches(&self, slice: &[u32]) -> bool {
            !slice.is_empty() && self.len == slice.len() && self.ptr == slice.as_ptr().addr()
        }

        #[inline]
        fn contains(&self, pos: u32) -> bool {
            self.words
                .get(pos as usize / 64)
                .is_some_and(|&w| w & (1u64 << (pos % 64)) != 0)
        }
    }

    thread_local! {
        static RING: RefCell<([(Bits, Bits); SLOTS], usize)> = const {
            RefCell::new((
                [
                    (Bits::new(), Bits::new()),
                    (Bits::new(), Bits::new()),
                    (Bits::new(), Bits::new()),
                    (Bits::new(), Bits::new()),
                ],
                0,
            ))
        };
    }

    pub(crate) fn install(stalled: &[u32], held: &[u32]) -> usize {
        let ptr = stalled.as_ptr().addr();
        RING.with(|cell| {
            let (slots, next) = &mut *cell.borrow_mut();
            let slot = slots
                .iter()
                .position(|(s, _)| s.ptr == ptr)
                .unwrap_or_else(|| {
                    let at = *next;
                    *next = (at + 1) % SLOTS;
                    at
                });
            slots[slot].0.replace(stalled);
            slots[slot].1.replace(held);
        });
        ptr
    }

    pub(crate) fn clear(ptr: usize) {
        if ptr == 0 {
            return;
        }
        let _ = RING.try_with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                for (stalled, held) in &mut guard.0 {
                    if stalled.ptr == ptr {
                        stalled.reset();
                        held.reset();
                    }
                }
            }
        });
    }

    #[inline]
    pub(crate) fn contains_stalled(stalled: &[u32], pos: u32) -> Option<bool> {
        RING.with(|cell| {
            let guard = cell.borrow();
            guard.0.iter().find_map(|(s, h)| {
                if s.matches(stalled) {
                    Some(s.contains(pos))
                } else if h.matches(stalled) {
                    Some(h.contains(pos))
                } else {
                    None
                }
            })
        })
    }
}

#[cfg(any(feature = "controller", test))]
pub(crate) fn install_veto_masks(stalled: &[u32], held: &[u32]) -> usize {
    tls::install(stalled, held)
}

#[cfg(any(feature = "controller", test))]
pub(crate) fn clear_veto_masks(ptr: usize) {
    tls::clear(ptr);
}

impl Constraints<'_> {
    /// Whether a standing veto of this host masks the row at `position`,
    /// beside the row's own stalled bit. A decision under no such veto pays
    /// the first test alone.
    #[inline]
    pub fn masks(&self, position: u32) -> bool {
        if self.stalled.is_empty() {
            return false;
        }
        #[cfg(any(feature = "controller", test))]
        if self.masked_bits {
            if let Some(hit) = tls::contains_stalled(self.stalled, position) {
                return hit;
            }
        }
        self.stalled.binary_search(&position).is_ok()
    }
}

/// Cursor over an ascending slice of row positions: amortized O(1) per step.
pub(crate) struct AscendingMask<'a>(&'a [u32]);

impl<'a> AscendingMask<'a> {
    #[inline]
    pub(crate) const fn new(sorted: &'a [u32]) -> Self {
        Self(sorted)
    }

    #[inline]
    pub(crate) fn contains(&mut self, position: u32) -> bool {
        while let Some((&head, tail)) = self.0.split_first() {
            if head < position {
                self.0 = tail;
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
