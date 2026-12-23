use super::{bit, Ended, Limit, Parted, KINDS, LIMITS, LIMIT_BITS, REFUNDABLE};
use crate::document::spec::{RateLimitBy, MAX_ADMISSIONS};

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
    /// Low `LIMIT_BITS` bits hold the admission index; high bits hold overflow (`first`) or refund (`turned`) marks.
    admission: u8,
    /// One bit per token limit by position in the admission's list ([`LIMITS`]).
    /// High bits hold [`Again`] or, when `turned`, the `carried_since` rank (`1..=15`).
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

    /// `prev.marks` indexes the charging list by position, valid here only because `Admitted::succeed` pairs limits by position and restarts `carried_since` otherwise.
    pub(crate) fn turned(l: &[Limit], a: usize, (u, p): (u64, Self), (t, tok): (u64, u32)) -> Self {
        let ov = u8::from(p.marks & !LIMITS == 0) * (p.admission >> LIMIT_BITS);
        let (active, ok) = (of_tokens(l), tok != 0 && tok == p.tokens && u != u64::MAX);
        let (m, mut gives) = (u8::from(ok) * (p.marks & active & !ov), 0);
        for (i, lim) in l.iter().take(LIMIT_BITS).enumerate() {
            let by = lim.by != RateLimitBy::Tenant || t == p.tenant;
            if m & bit(i) != 0 && by && lim.carried_since().iter().any(|&s| s <= u) {
                gives |= bit(i);
            }
        }
        let mut word = Self::of(a, (active, 0), t, tok);
        if gives == 0 || !word.any() {
            return Self::again(l, a, t, tok, false);
        }
        let (stamps, len) = carried_stamps(l, gives);
        let rank = stamps[..len].partition_point(|&s| s <= u);
        if gives == active && rank == len {
            return Self::again(l, a, t, tok, true);
        }
        word.admission |= gives << LIMIT_BITS;
        word.marks |= (rank as u8) << LIMIT_BITS;
        word
    }
    pub(crate) const fn only(self, ok: bool) -> Self {
        [Self::NONE, self][ok as usize]
    }
    pub(crate) fn untrued_at(mut self, l: &[Limit], p: usize, u: u64, cur: u64, now: u64) {
        if u != cur {
            self = Self::turned(l, p, (u, self), (self.tenant, self.tokens)).holding(self.cached());
        }
        untrued(l, self, || now);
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
        if !again && (self.admission >> LIMIT_BITS) & bit(place) != 0 {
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
        let t = self.marks & !LIMITS != 0 && self.admission >> LIMIT_BITS != 0;
        (!t && self.marks & again as u8 != 0) || (t && matches!(again, Again::Sized))
    }
}

const _: () = assert!(LIMIT_BITS * REFUNDABLE.len() <= 1 << (u8::BITS as usize - LIMIT_BITS));
fn carried_stamps(limits: &[Limit], mask: u8) -> ([u64; LIMIT_BITS * REFUNDABLE.len()], usize) {
    let (mut stamps, mut len) = ([u64::MAX; LIMIT_BITS * REFUNDABLE.len()], 0);
    for (p, l) in limits.iter().take(LIMIT_BITS).enumerate() {
        for s in l.carried_since() {
            if mask & bit(p) != 0 && s != u64::MAX && !stamps[..len].contains(&s) {
                (stamps[len], len) = (s, len + 1);
            }
        }
    }
    stamps[..len].sort_unstable();
    (stamps, len)
}

fn refund_rule(c: Charged, limits: &[Limit]) -> (u8, u64) {
    let (g, r) = (c.admission >> LIMIT_BITS, (c.marks >> LIMIT_BITS) as usize);
    if g == 0 || r == 0 {
        return (u8::from(!c.is(Again::Taking)) * LIMITS, u64::MAX);
    }
    let (stamps, len) = carried_stamps(limits, g);
    stamps[..len].get(r - 1).map_or((0, 0), |&cut| (g, cut))
}

fn settle_ended(limits: &[Limit], c: Charged, end: Ended, now: u64) {
    let (again, (gives, cut)) = (c.marks & !LIMITS != 0, refund_rule(c, limits));
    for (p, l) in limits.iter().enumerate() {
        if c.marks & bit(p) != 0 {
            let (mut deltas, carried) = (end.deltas, l.carried_since());
            for (s, a) in REFUNDABLE.into_iter().enumerate() {
                if gives & bit(p) == 0 || carried[s] > cut {
                    deltas[a as usize - 1] = deltas[a as usize - 1].max(0.0);
                }
            }
            c.settle_one(l, p, &Ended { deltas, ..end }, now, again);
        }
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
    let (again, (gives, cut)) = (charged.marks & !LIMITS != 0, refund_rule(charged, limits));
    for (place, limit) in limits.iter().enumerate() {
        let ok = delta >= 0.0 || (gives & bit(place) != 0 && limit.carried_since()[0] <= cut);
        if charged.marks & bit(place) != 0 && ok {
            charged.settle_one(limit, place, delta, now, again);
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
    let deltas = [0.0, 0.0, part, -part, 0.0];
    let end = Ended {
        deltas,
        kinds: [0; KINDS.len()],
    };
    settle_ended(limits, charged, end, now());
}
