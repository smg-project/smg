use std::cell::Cell;

use super::*;

thread_local! {
    static FENCE_PROBES: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn record_probe() {
    FENCE_PROBES.set(FENCE_PROBES.get() + 1);
}

pub(crate) fn take_probes() -> usize {
    FENCE_PROBES.replace(0)
}

pub(crate) fn snap_gen(fence: &RetiredFence) -> (u64, usize) {
    let ptr = fence
        .snap
        .load()
        .as_deref()
        .map_or(0, |s| Arc::as_ptr(&s.fenced) as usize);
    (fence.state.load(Ordering::Acquire) >> 2, ptr)
}
