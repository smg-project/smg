use super::{bit, Ended, Limit, Parted, KINDS, LIMITS, LIMIT_BITS};
use crate::document::spec::MAX_ADMISSIONS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Again {
    No = 0,
    Sized = 1 << LIMIT_BITS,
    Taking = 1 << (LIMIT_BITS + 1),
    Unsized = 1 << (LIMIT_BITS + 2),
}

/// The cached part rounds down for bodies of 65,536 tokens or more; charge the rounded part as
/// cached and the rest as uncached so settlement matches the charge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    tokens: u32,
    units: u16,
}

impl Held {
    pub(crate) fn of(tokens: u32, cached: u32) -> Self {
        let units = cached.min(tokens) >> shift(tokens);
        let units = u16::try_from(units).unwrap_or(u16::MAX);
        Self { tokens, units }
    }

    pub(crate) const fn cached(self) -> u32 {
        (self.units as u32) << shift(self.tokens)
    }

    pub(super) fn parted(self) -> Parted {
        Parted {
            tokens: f64::from(self.tokens),
            cached: f64::from(self.cached()),
        }
    }
}

const fn shift(tokens: u32) -> u32 {
    (u32::BITS - tokens.leading_zeros()).saturating_sub(u16::BITS)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Charged {
    tenant: u64,
    tokens: u32,
    cached: u16,
    /// Low `LIMIT_BITS` bits hold the admission index; high bits hold each limit's overflow mark.
    admission: u8,
    /// One bit per token limit by position in the admission's list ([`LIMITS`]).
    /// The high bits encode [`Again`]. A record with no limit bits has no other marks.
    pub(super) marks: u8,
}

impl Charged {
    pub(crate) const NONE: Self = Self {
        tenant: 0,
        tokens: 0,
        cached: 0,
        admission: 0,
        marks: 0,
    };

    /// Pass the first decision's charge mask from [`super::judge_marking`] or
    /// [`super::judge_estimated`]. Only token limits need settlement.
    pub(crate) fn first(
        limits: &[Limit],
        admission: usize,
        charged: u8,
        tenant: u64,
        tokens: u32,
    ) -> Self {
        let mask = of_tokens(limits);
        Self::of(
            admission,
            (charged & mask, (charged >> LIMIT_BITS) & mask),
            tenant,
            tokens,
        )
    }

    /// Set `gives` only if the caller knows the current limits applied at the first charge; leave
    /// it false for retries, host-declared repeats and tickets under a new spec.
    pub(crate) fn again(
        limits: &[Limit],
        admission: usize,
        tenant: u64,
        tokens: u32,
        gives: bool,
    ) -> Self {
        let word = Self::of(admission, (of_tokens(limits), 0), tenant, tokens);
        let again = match tokens {
            _ if !word.any() => Again::No,
            0 => Again::Unsized,
            _ if gives => Again::Sized,
            _ => Again::Taking,
        };
        Self {
            marks: word.marks | again as u8,
            ..word
        }
    }

    #[must_use]
    pub(crate) fn holding(self, cached: u32) -> Self {
        Self {
            cached: Held::of(self.tokens, cached).units,
            ..self
        }
    }

    fn of(admission: usize, (limits, overflow): (u8, u8), tenant: u64, tokens: u32) -> Self {
        if admission >= MAX_ADMISSIONS || limits == 0 {
            return Self::NONE;
        }
        Self {
            tenant,
            tokens,
            cached: 0,
            admission: (admission as u8) | (overflow << LIMIT_BITS),
            marks: limits,
        }
    }

    pub(crate) const fn any(&self) -> bool {
        self.marks != 0
    }

    pub(crate) const fn admission(&self) -> usize {
        (self.admission & LIMITS) as usize
    }

    fn settle_one(&self, limit: &Limit, place: usize, end: impl super::End, now: u64, again: bool) {
        if (self.admission >> LIMIT_BITS) & bit(place) != 0 {
            limit.true_up_overflow(end, now);
        } else {
            limit.true_up(self.tenant, end, now, again);
        }
    }

    pub(crate) const fn cached(&self) -> u32 {
        let held = Held {
            tokens: self.tokens,
            units: self.cached,
        };
        held.cached()
    }

    /// Only valid for the three rebuilt forms. `Again::No` has no bit to test.
    pub(super) const fn is(&self, again: Again) -> bool {
        self.marks & again as u8 != 0
    }
}

fn of_tokens(limits: &[Limit]) -> u8 {
    let trues = Limit::counts_tokens;
    let places = limits.iter().enumerate().filter(|(_, limit)| trues(limit));
    places.fold(0, |word, (place, _)| word | bit(place))
}

/// Cached tokens are part of the prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EndCounts {
    pub(crate) tokens_in: u32,
    pub(crate) tokens_out: u32,
    pub(crate) tokens_cached: u32,
}

/// Settle the marked limits; on an `unclean` end keep input reservations and undo cached estimates.
pub(crate) fn true_up(
    limits: &[Limit],
    by_kind: bool,
    charged: Charged,
    counts: EndCounts,
    unclean: bool,
    now: impl FnOnce() -> u64,
) {
    let stated = !charged.is(Again::Unsized) && counts.tokens_in != 0;
    let prompt = if stated {
        let diff = f64::from(counts.tokens_in) - f64::from(charged.tokens);
        if unclean {
            diff.max(0.0)
        } else {
            diff
        }
    } else {
        0.0
    };
    let delta = prompt + f64::from(counts.tokens_out);
    // Even at zero net change, a reported prompt can shift spend between input budgets
    // and limits by kind still count usage.
    if delta == 0.0 || (delta < 0.0 && charged.is(Again::Taking)) {
        let read = by_kind
            && (counts.tokens_in != 0
                || counts.tokens_out != 0
                || (unclean && charged.cached() != 0));
        if !read {
            return;
        }
    }
    let now = now();
    if by_kind {
        let shift = match (unclean, stated) {
            (true, _) => (0, charged.cached()),
            (false, true) => (counts.tokens_cached.min(counts.tokens_in), charged.cached()),
            (false, false) => (0, 0),
        };
        true_up_by_kind(limits, charged, shift, delta, counts, now);
        return;
    }
    let again = charged.marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            charged.settle_one(limit, place, delta, now, again);
        }
    }
}

#[inline(never)]
fn true_up_by_kind(
    limits: &[Limit],
    word: Charged,
    (held, charged): (u32, u32),
    delta: f64,
    read: EndCounts,
    now: u64,
) {
    let marks = word.marks;
    let input = read.tokens_in;
    let cached = read.tokens_cached.min(input);
    let output = f64::from(read.tokens_out);
    // Integer counts below 2^53 make the subtraction exact.
    let prompt = delta - output;
    let (held, charged) = (f64::from(held), f64::from(charged));
    let mut deltas = [
        delta,
        output,
        prompt - held + charged,
        held - charged,
        prompt,
    ];
    if marks & Again::Taking as u8 != 0 {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        kinds: [input - cached, cached, read.tokens_out].map(u64::from),
    };
    let again = marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if marks & bit(place) != 0 {
            word.settle_one(limit, place, &end, now, again);
        }
    }
}

/// A retry settles against a wholly uncached body, so the unconfirmed cached part is charged as
/// uncached.
#[cold]
#[inline(never)]
pub(crate) fn untrued(limits: &[Limit], charged: Charged, now: impl FnOnce() -> u64) {
    let cached = charged.cached();
    if cached == 0 {
        return;
    }
    let part = f64::from(cached);
    let mut deltas = [0.0, 0.0, part, -part, 0.0];
    if charged.is(Again::Taking) {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        kinds: [0; KINDS.len()],
    };
    let again = charged.marks & !LIMITS != 0;
    let now = now();
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            charged.settle_one(limit, place, &end, now, again);
        }
    }
}
