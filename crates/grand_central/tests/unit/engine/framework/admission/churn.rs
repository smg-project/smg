//! A load limit's sums under a seeded churn of parts, against sums made fresh of the parts left.

use super::{
    super::{Exact, LoadLimitSums},
    *,
};
use crate::document::spec::LOAD_LIMIT_MAX;

/// A seeded sequence (SplitMix64): the same steps on every run.
pub(super) struct Seeded(pub(super) u64);

impl Seeded {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

type Parts = (f64, f64, f64);

fn published(sums: &LoadLimitSums) -> [u64; 3] {
    let (held, ceiling, sent) = sums.whole_and_sent();
    [held.to_bits(), ceiling.to_bits(), sent.to_bits()]
}

fn fresh(parts: impl IntoIterator<Item = Parts>) -> [u64; 3] {
    let sums = LoadLimitSums::default();
    for part in parts {
        sums.restated(&mut None, Some(part));
    }
    published(&sums)
}

/// A value at either bound, 2^-60 to 2^60 apart from another, or one no part states.
fn a_value(seeded: &mut Seeded) -> f64 {
    let fraction = 1.0 + seeded.below(1 << 52) as f64 / (1u64 << 52) as f64;
    let odd = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.5,
        -0.0,
        5e-324,
        2f64.powi(-110),
        1.15e-30,
        1.0e-32,
    ];
    match seeded.below(16) {
        0 => 0.0,
        1 => LOAD_LIMIT_MAX,
        2 => 1e-12,
        3 => 1e30,
        at @ 4..=12 => odd[at as usize - 4],
        _ => fraction * 2f64.powi(seeded.below(121) as i32 - 60),
    }
}

/// A sum in steps of 2^-166, the highest of five limbs first: counted apart from [`Exact`], from
/// each double's significand and exponent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Wide([u64; 5]);

impl Wide {
    /// The steps of `x`, at least 0 and finite, rounded down.
    fn of(x: f64) -> Self {
        let bits = x.to_bits();
        let (exponent, fraction) = (((bits >> 52) & 0x7ff) as i32, bits & ((1 << 52) - 1));
        let (significand, shift) = if exponent == 0 {
            (fraction, 166 - 1074)
        } else {
            (fraction | 1 << 52, exponent - 1075 + 166)
        };
        let mut wide = Self::default();
        if shift < 0 {
            wide.0[4] = significand.checked_shr(shift.unsigned_abs()).unwrap_or(0);
        } else {
            let (limb, bit) = (4 - shift as usize / 64, shift as u32 % 64);
            wide.0[limb] |= significand << bit;
            if bit > 0 {
                wide.0[limb - 1] |= significand >> (64 - bit);
            }
        }
        wide
    }

    fn plus(self, other: Self) -> Self {
        let (mut out, mut carry) = (Self::default(), false);
        for at in (0..5).rev() {
            let (sum, over) = self.0[at].overflowing_add(other.0[at]);
            let (sum, again) = sum.overflowing_add(u64::from(carry));
            (out.0[at], carry) = (sum, over || again);
        }
        out
    }

    fn apart(self, other: Self) -> Self {
        let (high, low) = if self > other {
            (self, other)
        } else {
            (other, self)
        };
        let (mut out, mut borrow) = (Self::default(), false);
        for at in (0..5).rev() {
            let (less, under) = high.0[at].overflowing_sub(low.0[at]);
            let (less, again) = less.overflowing_sub(u64::from(borrow));
            (out.0[at], borrow) = (less, under || again);
        }
        out
    }
}

/// A use or sends part as the sums read it: under 0 as 0, over 1e27 or no number as 1e27.
fn read(x: f64) -> f64 {
    if x.is_nan() {
        1e27
    } else {
        x.clamp(0.0, 1e27)
    }
}

/// Whether `published` is within one unit in its last place of the sum of `parts` as read: a
/// sum under 0 or of no finite number is near nothing, as [`Wide::of`] reads no sign.
fn near(published: f64, parts: impl IntoIterator<Item = f64>) -> bool {
    if !(published.is_finite() && published >= 0.0) {
        return false;
    }
    let truth = parts
        .into_iter()
        .fold(Wide::default(), |sum, part| sum.plus(Wide::of(part)));
    let step = f64::from_bits(published.to_bits() + 1) - published;
    Wide::of(published).apart(truth) <= Wide::of(step)
}

/// Each word against the true sum of `parts`: the ceiling infinity where one is unbound.
fn true_to(words: [u64; 3], parts: &[Parts]) {
    let [held, ceiling, sent] = words.map(f64::from_bits);
    assert!(
        near(held, parts.iter().map(|part| read(part.0))),
        "use {held}: {parts:?}"
    );
    assert!(
        near(sent, parts.iter().map(|part| read(part.2))),
        "sends {sent}: {parts:?}"
    );
    if parts.iter().any(|part| part.1 == f64::INFINITY) {
        assert_eq!(ceiling, f64::INFINITY);
    } else {
        let finite = parts
            .iter()
            .map(|part| if part.1.is_nan() { 0.0 } else { read(part.1) });
        assert!(near(ceiling, finite), "ceiling {ceiling}: {parts:?}");
    }
}

/// Joins, changes and leaves of sixteen workers' parts, one ceiling in eight unbound.
fn churned(seed: u64, steps: usize) {
    let sums = LoadLimitSums::default();
    let mut seeded = Seeded(seed);
    let mut parts: Vec<Option<Parts>> = vec![None; 16];
    for step in 0..steps {
        let at = seeded.below(parts.len() as u64) as usize;
        let next = (parts[at].is_none() || seeded.below(3) != 0).then(|| {
            let ceiling = if seeded.below(8) == 0 {
                f64::INFINITY
            } else {
                a_value(&mut seeded)
            };
            (a_value(&mut seeded), ceiling, a_value(&mut seeded))
        });
        sums.restated(&mut parts[at], next);
        let mut left: Vec<Parts> = parts.iter().flatten().copied().collect();
        for i in (1..left.len()).rev() {
            left.swap(i, seeded.below(i as u64 + 1) as usize);
        }
        let unbound = left.iter().filter(|part| part.1 == f64::INFINITY).count();
        assert_eq!(
            sums.workers.load(Relaxed) as usize,
            left.len(),
            "step {step}"
        );
        assert_eq!(sums.unbound.load(Relaxed) as usize, unbound, "step {step}");
        true_to(published(&sums), &left);
        assert_eq!(published(&sums), fresh(left), "seed {seed}, step {step}");
    }
}

/// Whatever order the parts came, changed and left in, the sums read as fresh ones of the rest.
#[test]
fn the_sums_under_a_seeded_churn_read_as_fresh_sums_of_the_parts_left() {
    for seed in 1..=8 {
        churned(seed, 2_000);
    }
}

/// The words after restates of `(worker, value)` in all three, and of fresh sums of the parts left.
fn after(steps: &[(usize, Option<f64>)]) -> ([u64; 3], [u64; 3]) {
    let sums = LoadLimitSums::default();
    let mut parts = [None; 3];
    for &(at, value) in steps {
        sums.restated(&mut parts[at], value.map(|value| (value, value, value)));
    }
    let left: Vec<Parts> = parts.into_iter().flatten().collect();
    true_to(published(&sums), &left);
    (published(&sums), fresh(left))
}

/// The three sequences of the review, each of which left a sum off the parts it counted.
#[test]
fn the_reviews_sequences_read_as_fresh_sums() {
    let u = 2f64.powi(-69);
    let (a, b, c) = (0, 1, 2);
    let cases = [
        (
            "two far-apart parts restated small",
            vec![
                (a, Some(2f64.powi(39))),
                (b, Some(2f64.powi(-15))),
                (a, Some(3.0 * u)),
                (b, Some(u)),
            ],
        ),
        (
            "a small part left behind two that leave",
            vec![
                (a, Some(2f64.powi(39))),
                (b, Some(2f64.powi(-15))),
                (c, Some(u)),
                (a, Some(3.0 * u)),
                (b, None),
                (a, None),
            ],
        ),
        (
            "one worker's use, from 10000 down to a tenth of 3",
            [100_000.0, 3.0, 2.0, 3.0]
                .map(|queued| (a, Some(queued * 0.1)))
                .to_vec(),
        ),
    ];
    let off: Vec<_> = cases
        .into_iter()
        .map(|(case, steps)| (case, after(&steps)))
        .filter(|(_, (sums, fresh))| sums != fresh)
        .map(|(case, (sums, fresh))| (case, sums.map(f64::from_bits), fresh.map(f64::from_bits)))
        .collect();
    assert!(off.is_empty(), "{off:?}");
}

/// Two workers of 1, one restated to 1e17 and back: the sums read 2, where a sum of doubles,
/// 1 + 1 then + (1e17 - 1) then + (1 - 1e17), reads 0.
#[test]
fn two_workers_of_one_read_two_behind_a_restate_to_1e17_and_back() {
    let (a, b) = (0, 1);
    let steps = [(a, 1.0), (b, 1.0), (a, 1e17), (a, 1.0)].map(|(at, part)| (at, Some(part)));
    let (sums, fresh) = after(&steps);
    assert_eq!(sums, fresh);
    assert_eq!(sums.map(f64::from_bits), [2.0; 3]);
    let doubles: f64 = [1.0, 1.0, 1e17 - 1.0, 1.0 - 1e17].iter().sum();
    assert_eq!(doubles, 0.0, "the drift the exact sums keep out");
}

#[test]
fn a_tiny_part_survives_a_carry_and_the_other_workers_departure() {
    let small = 3.0 * 2f64.powi(-104);
    let steps = [(0, Some(small)), (1, Some(small)), (0, None)];
    let (sums, fresh) = after(&steps);
    assert_eq!(sums.map(f64::from_bits), [small; 3]);
    assert_eq!(sums, fresh);
}

/// Two sums a 64th's carry apart: the larger, once its steps are carried, reads no lower.
#[test]
fn a_larger_sum_reads_no_lower() {
    let at = (1u128 << 65) + (1 << 12);
    let smaller = Exact {
        sixty_fourths: at + 1,
        ..Exact::default()
    };
    let larger = Exact {
        sixty_fourths: at - 1,
        steps: (2 << 96) + 5,
        ..Exact::default()
    };
    assert!(
        larger.value() >= smaller.value(),
        "{} under {}",
        larger.value(),
        smaller.value()
    );
}

/// The check of a published sum reads its sign: -1 is not near a part of 1.
#[test]
fn a_negative_or_unbounded_sum_is_near_no_parts() {
    assert!(near(1.0, [1.0]));
    for off in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(!near(off, [1.0]), "{off}");
    }
}

/// Two idle workers at the largest limit sum to a finite ceiling that a one-unit request fits,
/// as the second goes stale and comes back. The request asks one unit by `sent.requests`.
#[test]
fn two_workers_at_the_largest_limit_sum_to_a_ceiling_a_request_fits() {
    let terms = [
        (CostTerm::Load(LoadField::Queued), 1.0),
        (CostTerm::SentRequests, 1.0),
    ];
    let room = room(vec![load_limit(&terms, LOAD_LIMIT_MAX, None)], 2);
    let start = Instant::now();
    let idle = room.loads(&[(0, 0), (1, 0)], start);
    room.staffed(&idle, start);
    assert_eq!(room.first(), (0.0, 2.0 * LOAD_LIMIT_MAX, 2));
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
    let later = start + MAX_AGE;
    let after = later + Duration::from_millis(1);
    room.admitted
        .reported(&room.loads(&[(0, 0)], later), &room.clock, later);
    room.admitted.swept(&room.clock, after);
    assert_eq!(room.first(), (0.0, LOAD_LIMIT_MAX, 1));
    room.admitted
        .reported(&room.loads(&[(1, 0)], after), &room.clock, after);
    assert_eq!(room.first(), (0.0, 2.0 * LOAD_LIMIT_MAX, 2));
    assert_eq!(
        judge(&room.load_limits, &request(-100)),
        Some(Judged::Passed)
    );
}
