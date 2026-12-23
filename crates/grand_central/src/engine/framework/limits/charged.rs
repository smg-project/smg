use super::{bit, Ended, Limit, Parted, KINDS, LIMITS, LIMIT_BITS, REFUNDABLE};
use crate::document::spec::RateLimitBy;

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
        Self::of(
            admission,
            charged & of_tokens(limits, tenant),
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
        let word = Self::of(admission, of_tokens(limits, tenant), tenant, tokens);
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

    /// `prev.marks` indexes the charging list by position, valid here only because `Admitted::succeed` pairs limits by position and restarts `carried_since` otherwise.
    pub(crate) fn turned(
        limits: &[Limit],
        admission: usize,
        under: u64,
        prev: Self,
        tenant: u64,
        tokens: u32,
    ) -> Self {
        let (active, m) = (of_tokens(limits, tenant), prev.marks & LIMITS);
        let mut gives = 0;
        if tokens != 0 && m != 0 && tokens == prev.tokens && under != u64::MAX {
            let m = m & active;
            for (p, l) in limits.iter().take(LIMIT_BITS).enumerate() {
                let by = l.by != RateLimitBy::Tenant || (tenant != 0 && tenant == prev.tenant);
                if m & bit(p) != 0 && by && l.carried_since().iter().any(|&s| s <= under) {
                    gives |= bit(p);
                }
            }
        }
        let word = Self::of(admission, active, tenant, tokens);
        if gives == 0 || !word.any() {
            return Self::again(limits, admission, tenant, tokens, false);
        }
        let (stamps, len) = carried_stamps(limits);
        let rank = stamps[..len].partition_point(|&s| s <= under);
        Self {
            admission: word.admission | (gives << LIMIT_BITS),
            marks: word.marks | (((rank - 1) as u8) << LIMIT_BITS),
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

    fn of(admission: usize, limits: u8, tenant: u64, tokens: u32) -> Self {
        let Ok(admission) = u8::try_from(admission) else {
            return Self::NONE;
        };
        if limits == 0 || admission > LIMITS {
            return Self::NONE;
        }
        Self {
            tenant,
            tokens,
            cached: 0,
            admission,
            marks: limits,
        }
    }

    pub(crate) const fn any(&self) -> bool {
        self.marks != 0
    }

    pub(crate) const fn admission(&self) -> usize {
        (self.admission & LIMITS) as usize
    }

    const fn is_again(&self) -> bool {
        (self.admission >> LIMIT_BITS) != 0 || (self.marks & !LIMITS) != 0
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
        let g = self.admission >> LIMIT_BITS != 0;
        (!g && self.marks & again as u8 != 0) || (g && matches!(again, Again::Sized))
    }
}

fn carried_stamps(limits: &[Limit]) -> ([u64; LIMIT_BITS * REFUNDABLE.len()], usize) {
    let (mut stamps, mut len) = ([u64::MAX; LIMIT_BITS * REFUNDABLE.len()], 0);
    for l in limits.iter().take(LIMIT_BITS) {
        for s in l.carried_since() {
            if s != u64::MAX && !stamps[..len].contains(&s) {
                stamps[len] = s;
                len += 1;
            }
        }
    }
    stamps[..len].sort_unstable();
    (stamps, len)
}

fn refund_rule(c: Charged, limits: &[Limit]) -> (u8, u64) {
    let g = c.admission >> LIMIT_BITS;
    if g == 0 {
        return (u8::from(!c.is(Again::Taking)) * LIMITS, u64::MAX);
    }
    let ((stamps, len), i) = (carried_stamps(limits), (c.marks >> LIMIT_BITS) as usize);
    stamps[..len].get(i).map_or((0, 0), |&cut| (g, cut))
}

fn settle_ended(limits: &[Limit], c: Charged, end: Ended, now: u64) {
    let (again, (gives, cut)) = (c.is_again(), refund_rule(c, limits));
    for (p, l) in limits.iter().enumerate() {
        if c.marks & bit(p) != 0 {
            let (mut deltas, carried) = (end.deltas, l.carried_since());
            for (s, a) in REFUNDABLE.into_iter().enumerate() {
                if gives & bit(p) == 0 || carried[s] > cut {
                    deltas[a as usize - 1] = deltas[a as usize - 1].max(0.0);
                }
            }
            l.true_up(c.tenant, &Ended { deltas, ..end }, now, again);
        }
    }
}

fn of_tokens(limits: &[Limit], tenant: u64) -> u8 {
    let trues =
        |limit: &Limit| limit.counts_tokens() && (tenant != 0 || limit.by != RateLimitBy::Tenant);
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

/// Settle the marked limits on success only; for failed or abandoned requests use [`untrued`].
pub(crate) fn true_up(
    limits: &[Limit],
    by_kind: bool,
    charged: Charged,
    counts: EndCounts,
    now: impl FnOnce() -> u64,
) {
    let stated = !charged.is(Again::Unsized) && counts.tokens_in != 0;
    let prompt = if stated {
        f64::from(counts.tokens_in) - f64::from(charged.tokens)
    } else {
        0.0
    };
    let delta = prompt + f64::from(counts.tokens_out);
    // Even at zero net change, a reported prompt can shift spend between input budgets
    // and limits by kind still count usage.
    if delta == 0.0 || (delta < 0.0 && charged.is(Again::Taking)) {
        let read = by_kind && (counts.tokens_in != 0 || counts.tokens_out != 0);
        if !read {
            return;
        }
    }
    let now = now();
    if by_kind {
        let settled = stated.then_some(charged.cached());
        true_up_by_kind(limits, charged, settled, delta, counts, now);
        return;
    }
    let (again, (gives, cut)) = (charged.is_again(), refund_rule(charged, limits));
    for (place, limit) in limits.iter().enumerate() {
        let ok = delta >= 0.0 || (gives & bit(place) != 0 && limit.carried_since()[0] <= cut);
        if charged.marks & bit(place) != 0 && ok {
            limit.true_up(charged.tenant, delta, now, again);
        }
    }
}

#[inline(never)]
fn true_up_by_kind(
    limits: &[Limit],
    word: Charged,
    charged: Option<u32>,
    delta: f64,
    read: EndCounts,
    now: u64,
) {
    let input = read.tokens_in;
    let cached = read.tokens_cached.min(input);
    let output = f64::from(read.tokens_out);
    // Integer counts below 2^53 make the subtraction exact.
    let prompt = delta - output;
    let (held, charged) = charged.map_or((0.0, 0.0), |charged| {
        (f64::from(cached), f64::from(charged))
    });
    let deltas = [
        delta,
        output,
        prompt - held + charged,
        held - charged,
        prompt,
    ];
    let end = Ended {
        deltas,
        kinds: [input - cached, cached, read.tokens_out].map(u64::from),
    };
    settle_ended(limits, word, end, now);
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
    let end = Ended {
        deltas: [0.0, 0.0, part, -part, 0.0],
        kinds: [0; KINDS.len()],
    };
    settle_ended(limits, charged, end, now());
}
