//! Inline byte-slice equality for short model and header names without calling `bcmp`.

#[inline(always)]
fn ends_eq<const N: usize>(a: &[u8], b: &[u8]) -> bool {
    a.first_chunk::<N>() == b.first_chunk::<N>() && a.last_chunk::<N>() == b.last_chunk::<N>()
}

#[inline(never)]
pub(super) fn outlined_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && match a.len() {
            17..=32 => ends_eq::<16>(a, b),
            8..=16 => ends_eq::<8>(a, b),
            4..=7 => ends_eq::<4>(a, b),
            2..=3 => ends_eq::<2>(a, b),
            1 => a[0] == b[0],
            0 => true,
            _ => a == b,
        }
}

#[inline(always)]
pub(super) fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && if (8..=16).contains(&a.len()) {
            ends_eq::<8>(a, b)
        } else {
            outlined_bytes(a, b)
        }
}

#[inline(always)]
pub(super) fn eq(a: &str, b: &str) -> bool {
    bytes_eq(a.as_bytes(), b.as_bytes())
}

#[inline(always)]
pub(super) fn outlined(a: &str, b: &str) -> bool {
    outlined_bytes(a.as_bytes(), b.as_bytes())
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/short_eq/tests.rs"]
mod tests;
