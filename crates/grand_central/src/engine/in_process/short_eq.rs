//! Inline byte-slice equality for short model and header names without calling `bcmp`.

#[inline(always)]
fn ends_eq<const N: usize>(a: &[u8], b: &[u8]) -> bool {
    debug_assert!(
        a.len() >= N && b.len() >= N,
        "both slices are at least a chunk long"
    );
    a.first_chunk::<N>() == b.first_chunk::<N>() && a.last_chunk::<N>() == b.last_chunk::<N>()
}

#[inline(always)]
fn chunk16_xor(a: Option<&[u8; 16]>, b: Option<&[u8; 16]>) -> u128 {
    match (a, b) {
        (Some(&x), Some(&y)) => u128::from_ne_bytes(x) ^ u128::from_ne_bytes(y),
        _ => 1,
    }
}

#[inline(always)]
fn ends16_xor(a: &[u8], b: &[u8]) -> u128 {
    debug_assert!(
        a.len() >= 16 && b.len() >= 16,
        "both slices are at least a chunk long"
    );
    chunk16_xor(a.first_chunk(), b.first_chunk()) | chunk16_xor(a.last_chunk(), b.last_chunk())
}

#[inline(always)]
fn ends32_eq(a: &[u8], b: &[u8]) -> bool {
    debug_assert!(
        a.len() >= 32 && b.len() >= 32,
        "both slices are at least a chunk long"
    );
    let head = a.first_chunk::<32>().zip(b.first_chunk::<32>());
    let tail = a.last_chunk::<32>().zip(b.last_chunk::<32>());
    matches!((head, tail), (Some((a0, b0)), Some((a1, b1))) if (ends16_xor(a0, b0) | ends16_xor(a1, b1)) == 0)
}

#[inline(never)]
fn outlined_bytes(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    len == b.len()
        && if len > 16 {
            match len {
                17..=32 => ends16_xor(a, b) == 0,
                33..=64 => ends32_eq(a, b),
                _ => a == b,
            }
        } else {
            match len {
                8..=16 => ends_eq::<8>(a, b),
                4..=7 => ends_eq::<4>(a, b),
                2..=3 => ends_eq::<2>(a, b),
                1 => a[0] == b[0],
                _ => true,
            }
        }
}

#[inline(always)]
fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && if (8..=16).contains(&a.len()) {
            ends_eq::<8>(a, b)
        } else {
            outlined_bytes(a, b)
        }
}

/// Inline the 8..=16 byte compare into a per-decision hot caller.
#[inline(always)]
pub(super) fn eq(a: &str, b: &str) -> bool {
    bytes_eq(a.as_bytes(), b.as_bytes())
}

/// Keep colder call sites to a single outlined `call`.
#[inline(always)]
pub(super) fn outlined(a: &str, b: &str) -> bool {
    outlined_bytes(a.as_bytes(), b.as_bytes())
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/short_eq/tests.rs"]
mod tests;
