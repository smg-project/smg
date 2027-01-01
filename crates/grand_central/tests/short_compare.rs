#![cfg(all(
    target_os = "linux",
    target_env = "gnu",
    not(target_feature = "crt-static")
))]

#[path = "../benches/common/short_compare.rs"]
mod short_compare;

use std::{cmp::Ordering, hint::black_box};

#[expect(unsafe_code, reason = "the routine takes raw operands")]
fn order(a: &[u8], b: &[u8]) -> Ordering {
    assert_eq!(a.len(), b.len());
    // SAFETY: both slices hold `a.len()` readable bytes.
    let answer = unsafe { short_compare::compare(a.as_ptr(), b.as_ptr(), a.len()) };
    answer.cmp(&0)
}

/// The order byte by byte. This program's `cmp` of two slices is the routine under test,
/// and each byte is hidden so that no compiler makes this loop a call of it.
fn bytewise(a: &[u8], b: &[u8]) -> Ordering {
    let differing = a.iter().zip(b).find(|(x, y)| black_box(x) != y);
    differing.map_or(Ordering::Equal, |(x, y)| x.cmp(y))
}

/// Lengths up to 48 cover each width's two ends and the library's part. The bytes around an
/// operand differ, so a read outside it would change an answer. A second byte that differs
/// the other way, behind the first, shows a word read in the wrong byte order.
#[test]
fn every_short_length_orders_as_the_bytes_do() {
    for len in 0..=48_usize {
        for shift in 0..8_usize {
            let bytes = |salt: u8| -> Vec<u8> {
                let byte = |at: usize| (at.wrapping_mul(37) ^ (at >> 3)) as u8;
                let mut held = vec![salt; shift];
                held.extend((0..len).map(byte));
                held.push(!salt);
                held
            };
            let (first, mut second) = (bytes(1), bytes(2));
            let (a, b) = (&first[shift..shift + len], shift..shift + len);
            assert_eq!(
                order(a, &second[b.clone()]),
                Ordering::Equal,
                "{len} at {shift}"
            );
            for at in 0..len {
                for other in [0x00, 0x7f, 0x80, 0xff] {
                    second[shift + at] = other;
                    for behind in at..len {
                        for far in [0x00, 0xff] {
                            let kept = second[shift + behind];
                            if behind > at {
                                second[shift + behind] = far;
                            }
                            let expected = bytewise(a, &second[b.clone()]);
                            let answer = order(a, &second[b.clone()]);
                            assert_eq!(answer, expected, "{len} at {shift}: {at}, {behind}");
                            assert_eq!(order(&second[b.clone()], a), expected.reverse());
                            second[shift + behind] = kept;
                        }
                    }
                    second[shift + at] = a[at];
                }
            }
        }
    }
}
