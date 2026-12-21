use super::*;

pub(crate) fn snap_gen(fence: &RetiredFence) -> (u64, usize) {
    let ptr = fence
        .1
        .load()
        .as_deref()
        .map_or(0, |s| Arc::as_ptr(&s.2) as usize);
    (fence.0.load(Ordering::Acquire) >> 2, ptr)
}
