//! [`Charged`] carries an admission's token charge from decision to lease end.

use super::{bit, Ended, Limit, Parted, KINDS, LIMITS, LIMIT_BITS};
use crate::document::spec::RateLimitBy;

/// Each form rebuilt by [`Charged::again`] has one bit above the limit bits in [`Charged::marks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Again {
    /// The original charge names the limits that can take more or refund tokens.
    No = 0,
    /// Rebuilt with the current size under the original limits. Refunds are subject to
    /// the tenant exception in [`super::Tenants::true_up`].
    Sized = 1 << LIMIT_BITS,
    /// The original limits are uncertain. Use the current size and take only positive
    /// adjustments to each budget. No counter may refund tokens.
    Taking = 1 << (LIMIT_BITS + 1),
    /// No size on rebuild. Settle only the output, even if the end reports a prompt.
    Unsized = 1 << (LIMIT_BITS + 2),
}

/// Body size and a 16-bit cached estimate capped at the body size.
/// The cached part is exact for bodies under 65,536 tokens. For longer bodies,
/// round down in units that double for each extra bit of body size ([`shift`]).
/// The rounding error is at most one part in 32,768 of the body.
/// Charge the rounded part as cached and the rest to the costlier uncached budget so
/// settlement can correct each input budget against exactly what was charged.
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

/// A 16-byte record of one admission's token charge. For a previously charged request,
/// later decisions of the call, retries and ticket turns receive no original record.
/// [`Self::again`] rebuilds it without a second charge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Charged {
    /// Tenant fingerprint used as the counter key, zero if the request names no tenant.
    tenant: u64,
    /// Body tokens reported by the host at the first decision or on rebuild. Zero if absent.
    tokens: u32,
    /// Cached tokens in [`Held`] units, zero without an estimate.
    cached: u16,
    /// Index among admissions in the spec that state a limit.
    admission: u8,
    /// One bit per token limit by position in the admission's list ([`LIMITS`]).
    /// The high bits encode [`Again`]. A record with no limit bits has no other marks.
    pub(super) marks: u8,
}

impl Charged {
    /// No token limit charged the request. No record is kept and no limit reads its end.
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

    /// Rebuild from the current body size and all token limits applicable to this tenant.
    /// The mask may include a limit that did not charge the request, such as a non-enforcing
    /// limit without room or a tenant limit that passed it uncounted. Once a shard passes
    /// any tenant uncounted, it withholds refunds on rebuilt charges for the life of its
    /// counters to protect later charges to the same tenant ([`super::Tenants::true_up`]).
    ///
    /// Set `gives` only if the caller knows the current limits applied at the first charge,
    /// as for a later decision on a first attempt that arrived with its call, or a ticket
    /// under its issuing spec. For retries, host-declared repeats and tickets under a new
    /// spec, a limit may have started counting tokens since the charge. Leave `gives` false.
    /// With no stated size, [`Again::Unsized`] leaves any original prompt charge in place.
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

    /// Supply the cached tokens charged by [`super::judge_estimated`] or, on rebuild,
    /// the part the caller retained, as a ticket does for its turn. The [`Held`] cap
    /// leaves no cached tokens on a record without a limit or prompt.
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
        if limits == 0 {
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
        self.admission as usize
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

/// Tenant limits never count requests without a tenant.
fn of_tokens(limits: &[Limit], tenant: u64) -> u8 {
    let trues =
        |limit: &Limit| limit.counts_tokens() && (tenant != 0 || limit.by != RateLimitBy::Tenant);
    let places = limits.iter().enumerate().filter(|(_, limit)| trues(limit));
    places.fold(0, |word, (place, _)| word | bit(place))
}

/// Token counts at a successful end. Cached tokens are part of the prompt.
/// An omitted count is zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EndCounts {
    pub(crate) tokens_in: u32,
    pub(crate) tokens_out: u32,
    pub(crate) tokens_cached: u32,
}

/// Settle the marked limits on success only. For failed or abandoned requests use [`untrued`].
/// `by_kind` must say whether any limit in the list [counts by kind](Limit::counts_by_kind).
///
/// Add the output tokens. If the end reports a prompt and the record is not [`Again::Unsized`],
/// also adjust for the difference between reported and recorded prompt sizes.
/// Otherwise leave all input budgets as charged; limits by kind still count a reported prompt.
/// Refunds depend on [`Again`] and the tenant shard ([`super::Tenants::true_up`]).
///
/// Read `now` once for all limits. Skip it if the end reports neither prompt nor output.
/// Without a limit by kind, also skip it for a zero adjustment or a refund
/// suppressed by [`Again::Taking`].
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
        // Pass the fields separately to avoid spilling the whole record on the plain path.
        let (marks, tenant, cached) = (charged.marks, charged.tenant, charged.cached());
        let settled = stated.then_some(cached);
        true_up_by_kind(limits, marks, tenant, settled, delta, counts, now);
        return;
    }
    let again = charged.marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            limit.true_up(charged.tenant, delta, now, again);
        }
    }
}

/// `charged` is the cached portion of the charge in tokens, or `None` where the budgets take
/// none of the prompt; usage by kind still counts it. [`true_up`] skips an end with no tokens.
/// Plain limits read only the total adjustment, `delta`. Limits by kind also settle
/// each budget and count usage by kind even when [`Again::Taking`] suppresses refunds.
#[inline(never)]
fn true_up_by_kind(
    limits: &[Limit],
    marks: u8,
    tenant: u64,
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
    // The estimate splits the full input charge between cached and uncached budgets.
    // Output starts at zero. Only a settled prompt can change the split here.
    let (held, charged) = charged.map_or((0.0, 0.0), |charged| {
        (f64::from(cached), f64::from(charged))
    });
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
            limit.true_up(tenant, &end, now, again);
        }
    }
}

/// On failure or abandonment, keep the charge under the request's admission limits.
/// A retry or later ask of the call may follow. It receives no estimate and settles
/// against a wholly uncached body, so charge the unconfirmed cached part as uncached.
/// Refund that part to the cached budget unless [`Again::Taking`] or the tenant rule
/// in [`super::Tenants::true_up`] forbids it.
///
/// Usage is unknown, so count no tokens by kind. With no cached part, including under
/// lists without a limit by kind, leave the budgets alone and skip the clock read.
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
            limit.true_up(charged.tenant, &end, now, again);
        }
    }
}
