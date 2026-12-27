//! A host in process states no budget by `0`, but a stage reads `0` as no time left, so a stage is
//! shown the widest value where the host stated none.

#[inline]
pub(super) const fn shown(stated: u32) -> u32 {
    match stated {
        0 => u32::MAX,
        stated => stated,
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/budget/tests.rs"]
mod tests;
