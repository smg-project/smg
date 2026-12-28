//! The program's own `memcmp` and `bcmp`, which `cmp` and `==` of two byte strings call.
//! Under 32 bytes, glibc's x86-64 `memcmp` reads a whole vector of each operand, and takes a
//! longer path where such a read could cross a page: a decision's count then follows where
//! its strings lie. These compare such lengths by loads that stay inside both operands, so
//! the count follows the length and the bytes alone. From 32 bytes they call the library's.

#![expect(unsafe_code, reason = "the program's own `memcmp`, by raw loads")]

use std::{
    ffi::{c_char, c_int, c_void},
    ptr,
    sync::atomic::{AtomicPtr, Ordering},
};

type Compare = unsafe extern "C" fn(*const c_void, *const c_void, usize) -> c_int;

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// The C library's `memcmp`, or `find` until the first long compare has looked it up. A long
/// compare is one jump through it, so a short compare makes no call and saves no register.
static LIBRARY: AtomicPtr<c_void> = AtomicPtr::new(find as Compare as *mut c_void);

/// Finds the next `memcmp` behind this program's (`RTLD_NEXT`), keeps it, and asks it.
unsafe extern "C" fn find(a: *const c_void, b: *const c_void, n: usize) -> c_int {
    let behind = ptr::without_provenance_mut(usize::MAX);
    // SAFETY: a lookup by a name that ends in NUL.
    let found = unsafe { dlsym(behind, c"memcmp".as_ptr()) };
    assert!(!found.is_null(), "the C library's memcmp");
    LIBRARY.store(found, Ordering::Relaxed);
    // SAFETY: the caller's operands, to the `memcmp` they were meant for.
    unsafe { library(a, b, n) }
}

/// The caller gives `n` readable bytes at `a` and at `b`.
#[inline(always)]
unsafe fn library(a: *const c_void, b: *const c_void, n: usize) -> c_int {
    // SAFETY: `LIBRARY` holds `find` or the symbol it found, both of this type.
    let next =
        unsafe { std::mem::transmute::<*mut c_void, Compare>(LIBRARY.load(Ordering::Relaxed)) };
    // SAFETY: the caller's two operands of `n` bytes.
    unsafe { next(a, b, n) }
}

/// The order of two operands by their first `$word` and their last, which may overlap it:
/// the two cover every byte of a length from one word to two.
macro_rules! by_ends {
    ($word:ty, $a:ident, $b:ident, $n:ident) => {{
        for at in [0, $n - size_of::<$word>()] {
            let read = |from: *const u8| from.add(at).cast::<$word>().read_unaligned();
            let (x, y) = (read($a), read($b));
            if x != y {
                // Read as big-endian numbers, two words order as their bytes do.
                let before = <$word>::from_be(x) < <$word>::from_be(y);
                return if before { -1 } else { 1 };
            }
        }
        0
    }};
}

/// `memcmp`'s answer. The lengths a decision compares most, 8 to 31 bytes, come first.
/// The caller gives `n` readable bytes at `a` and at `b`.
#[inline(always)]
pub(crate) unsafe fn compare(a: *const u8, b: *const u8, n: usize) -> c_int {
    // SAFETY: every read below lies inside the `n` bytes of its operand.
    unsafe {
        if n >= 16 {
            if n < 32 {
                by_ends!(u128, a, b, n)
            } else {
                library(a.cast(), b.cast(), n)
            }
        } else if n >= 8 {
            by_ends!(u64, a, b, n)
        } else if n >= 4 {
            by_ends!(u32, a, b, n)
        } else if n >= 2 {
            by_ends!(u16, a, b, n)
        } else if n == 1 {
            c_int::from(*a) - c_int::from(*b)
        } else {
            0
        }
    }
}

#[no_mangle]
unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int {
    // SAFETY: `memcmp`'s caller gives `n` readable bytes at each operand.
    unsafe { compare(a.cast(), b.cast(), n) }
}

#[no_mangle]
unsafe extern "C" fn bcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int {
    // SAFETY: `bcmp`'s caller gives `n` readable bytes at each operand.
    unsafe { compare(a.cast(), b.cast(), n) }
}
