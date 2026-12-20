use super::prefetch_read;

#[test]
fn prefetching_a_stack_value_is_harmless() {
    let value = [7u64; 16];
    prefetch_read(value.as_ptr());
    prefetch_read(&value[15]);
    assert_eq!(value[3], 7);
}

#[test]
fn prefetching_dangling_and_null_pointers_does_not_fault() {
    let dangling = 0x7f00_0000_0000usize as *const u64;
    prefetch_read(dangling);
    prefetch_read(core::ptr::null::<u64>());
    prefetch_read(usize::MAX as *const u8);
}
