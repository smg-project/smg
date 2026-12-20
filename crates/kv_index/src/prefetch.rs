#![deny(unsafe_op_in_unsafe_fn)]

/// Sound for any pointer: a prefetch instruction never faults and has no effect on program state.
#[inline(always)]
#[cfg_attr(
    any(target_arch = "aarch64", target_arch = "x86_64"),
    expect(
        unsafe_code,
        reason = "a prefetch instruction is a hint: it never faults, reads nothing, writes nothing"
    )
)]
pub fn prefetch_read<T>(pointer: *const T) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `prfm pldl1keep` is a hint that never faults, whatever the address holds; it
        // reads no memory, writes no memory and no register, and touches no flags.
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{address}]",
                address = in(reg) pointer,
                options(nostack, preserves_flags, readonly)
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `prefetcht0` is a hint that never faults, whatever the address holds.
        unsafe {
            use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch::<{ _MM_HINT_T0 }>(pointer.cast::<i8>());
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = pointer;
    }
}

#[cfg(test)]
#[path = "../tests/unit/prefetch/tests.rs"]
mod tests;
