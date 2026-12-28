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
        let ov = u8::from(p.is_first()) * (p.admission >> LIMIT_BITS);
        let (active, ok) = (of_tokens(l), tok != 0 && tok == p.tokens && u != u64::MAX);
        let (m, mut gives) = (u8::from(ok) * (p.marks & active & !ov), 0);
        for (i, lim) in l.iter().take(LIMIT_BITS).enumerate() {
            let hit = m & bit(i) != 0 && (lim.by != RateLimitBy::Tenant || t == p.tenant);
            gives |= u8::from(hit && lim.carried_since().iter().any(|&s| s <= u)) * bit(i);
        }
        let mut word = Self::of(a, (active, 0), t, tok);
        let (stamps, len) = carried_stamps(l, gives);
        let rank = stamps[..len].partition_point(|&s| s <= u);
        if gives == 0 || !word.any() || (gives == active && rank == len) {
            return Self::again(l, a, t, tok, gives != 0 && word.any());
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
    pub(crate) const fn is_first(&self) -> bool {
        self.marks != 0 && self.marks & !LIMITS == 0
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
        let p = self.marks & !LIMITS != 0 && self.admission >> LIMIT_BITS != 0;
        (matches!(again, Again::Sized) && p) || (self.marks & again as u8 != 0 && !p)
    }
}
const _: () = assert!(LIMIT_BITS * REFUNDABLE.len() <= 1 << (u8::BITS as usize - LIMIT_BITS));
fn carried_stamps(limits: &[Limit], mask: u8) -> ([u64; LIMIT_BITS * REFUNDABLE.len()], usize) {
    let (mut stamps, mut len) = ([u64::MAX; LIMIT_BITS * REFUNDABLE.len()], 0);
    for (p, l) in limits.iter().take(LIMIT_BITS).enumerate() {
        for s in l.carried_since() {
            (mask & bit(p) != 0 && s != u64::MAX && !stamps[..len].contains(&s))
                .then(|| (stamps[len], len) = (s, len + 1));
        }
    }
    stamps[..len].sort_unstable();
    (stamps, len)
}
#[cold]
fn settle_turned(limits: &[Limit], c: Charged, end: impl super::End, now: u64) {
    let (g, r) = (c.admission >> LIMIT_BITS, (c.marks >> LIMIT_BITS) as usize);
    let (stamps, len) = carried_stamps(limits, g);
    let (gives, cut) = stamps[..len].get(r - 1).map_or((0, 0), |&cut| (g, cut));
    for (p, l) in limits.iter().enumerate() {
        if c.marks & bit(p) != 0 {
            let (mut d, kinds, cs) = (end.deltas(), end.kinds(), l.carried_since());
            for (s, i) in REFUNDABLE.into_iter().map(|a| a as usize - 1).enumerate() {
                (gives & bit(p) == 0 || cs[s] > cut).then(|| d[i] = d[i].max(0.0));
            }
            let any = d != [0.0; 5] || kinds != [0; KINDS.len()];
            any.then(|| c.settle_one(l, p, &Ended { deltas: d, kinds }, now, true));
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
    if again && delta < 0.0 && charged.admission >> LIMIT_BITS != 0 {
        return settle_turned(limits, charged, delta, now);
    }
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
    if word.is(Again::Taking) {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        kinds: [input - cached, cached, read.tokens_out].map(u64::from),
    };
    let again = marks & !LIMITS != 0;
    if again && word.admission >> LIMIT_BITS != 0 {
        return settle_turned(limits, word, &end, now);
    }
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
    if again && charged.admission >> LIMIT_BITS != 0 {
        return settle_turned(limits, charged, &end, now);
    }
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            charged.settle_one(limit, place, &end, now, again);
        }
    }
}
