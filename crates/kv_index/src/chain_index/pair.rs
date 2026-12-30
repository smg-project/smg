//! Single hash-array size classes and header packing: `[used:20 | class:8 | refs:36]`.

use super::*;

const CLASS_CAPACITY: [u32; 256] = {
    let mut table = [WORD_CHUNK as u32; 256];
    let mut class = 0;
    while class < ARRAY_CLASSES {
        table[class] = if class < FINE_ARRAY_CLASSES {
            4 * (class + 2)
        } else if class < SMALL_ARRAY_CLASSES {
            8 * (class - FINE_ARRAY_CLASSES + 5)
        } else {
            let above = class - SMALL_ARRAY_CLASSES;
            let low = 1usize << (7 + above / 4);
            low + (above % 4 + 1) * (low / 4)
        } as u32;
        class += 1;
    }
    table
};

#[inline]
pub(super) fn class_capacity(class: usize) -> usize {
    CLASS_CAPACITY[class & 0xFF] as usize
}

pub(super) const ARRAY_USED_MASK: u64 = (1 << 20) - 1;
const ARRAY_CLASS_SHIFT: u32 = 20;
pub(super) const ARRAY_REF_SHIFT: u32 = 28;
pub(super) const ARRAY_REF_ONE: u64 = 1u64 << ARRAY_REF_SHIFT;

const _: () = assert!(WORD_CHUNK == 1 << 20);
const _: () = assert!(ARRAY_CLASSES <= 256);
const _: () = assert!((RUN_DIR * RUN_CHUNK) as u64 <= (u64::MAX >> ARRAY_REF_SHIFT));

#[inline]
pub(super) fn pack_array(used: u32, class: usize, refs: u64) -> u64 {
    debug_assert!(u64::from(used) <= ARRAY_USED_MASK);
    debug_assert!(class < ARRAY_CLASSES);
    debug_assert!(refs <= (u64::MAX >> ARRAY_REF_SHIFT));
    (refs << ARRAY_REF_SHIFT) + ((class as u64) << ARRAY_CLASS_SHIFT) + u64::from(used)
}

#[inline]
pub(super) fn unpack_array(header: u64) -> (u32, usize) {
    (
        (header & ARRAY_USED_MASK) as u32,
        (header >> ARRAY_CLASS_SHIFT) as u8 as usize,
    )
}
