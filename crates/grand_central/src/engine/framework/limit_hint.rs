//! The retry hint of a request that a rate limit refused.
//!
//! A limit keeps two budgets, one of requests and one of tokens: an amount
//! a minute times its admission's share, or over the count of hosts that
//! the share follows, filled again evenly through the minute. A request
//! that a limit in `enforce` refuses is shed under
//! [`ADMISSION_LIMIT`](crate::engine::decision::ADMISSION_LIMIT) with a
//! hint: the seconds until every budget that refused it has room for it,
//! from 1 up to 65535. Zero says that no retry helps: the request asks
//! more than the whole amount that its limit states.
//!
//! A budget's bucket holds its limit's seconds of burst of the amount: the
//! whole budget where the limit states none. A request needs room in the
//! bucket for what it asks, or the whole bucket where it asks more than
//! the bucket holds ([`Lack::room`]). The hint is what the bucket lacks
//! for that, over what a second fills, rounded up and one second at
//! least; and no wait at all for a need over the stated amount.
//!
//! A host that holds a share of a limit keeps that share of each amount as
//! its budget. A request may ask more than that budget, up to the amount
//! as the limit states it ([`Lack::bound`]): it then needs the whole
//! bucket as any request over the bucket does, takes its whole ask, and
//! the refill pays what crosses the bucket.
//!
//! With a bucket of the whole budget the rule is a token bucket's, as the
//! SMG gateway's own limiter keeps it.

/// The seconds of a minute, as a budget's refill counts them, and the most
/// seconds of burst that a bucket holds.
pub(crate) const MINUTE_SECS: f64 = 60.0;

/// The most seconds a hint says: the width of a shed's hint.
const MOST_SECS: f64 = 65_535.0;

/// What a request asks of one budget of a limit, and how the budget stood
/// when the limit looked at it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Lack {
    /// What the request asks of the budget: one request, or its tokens.
    pub(crate) asked: f64,
    /// What was spent of the budget, behind its refill.
    pub(crate) spent: f64,
    /// The whole budget: the amount a minute times the share, or over the
    /// count of hosts that the share follows. Infinite where the limit
    /// states no such amount.
    pub(crate) budget: f64,
    /// What the budget's bucket holds at the most: the whole budget, or
    /// the part of it that the limit's seconds of burst fill. Where the
    /// share follows a count of hosts it holds one part in 2^40 over
    /// that, which is no whole ask more.
    pub(crate) bucket: f64,
    /// The most a request may ask of the budget: the amount a minute as
    /// the limit states it, at a share of one. It is the budget itself
    /// where the host holds the whole share, and infinite where the limit
    /// states no such amount. Read for a request that does not fit alone.
    pub(crate) bound: f64,
}

/// How long one budget keeps a request out. The order is the one a hint
/// reads: no wait, then a longer wait over a shorter one, then never over
/// every wait. So the greatest of a request's waits is the one its
/// refusal says ([`Wait::hint`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Wait {
    /// The budget has room for the request.
    None,
    /// Room comes back in this many seconds, one at least.
    Secs(u16),
    /// No wait brings room: the request asks more than the whole amount
    /// that its limit states.
    Never,
}

impl Lack {
    /// Whether the request fits the bucket as it stands: the one compare a
    /// limit made before a bucket could be short, against the bucket where
    /// the whole budget stood. Such a request has room. Nothing spent is
    /// under zero and no bucket holds a whole ask more than its budget, so
    /// it asks no more than either. That is the common request, and the
    /// one test it pays. Under a bucket of the whole budget no other
    /// request has room.
    #[inline(always)]
    fn fits(self) -> bool {
        self.spent + self.asked <= self.bucket
    }

    /// Whether the budget has room for the request: the bucket holds it
    /// ([`Self::fits`]), or it asks more than the bucket holds and no more
    /// than the amount its limit states ([`Self::bound`]), and the bucket
    /// stands full. Such a request takes its whole ask, and the refill
    /// pays what crosses the bucket. So a host that holds a share of the
    /// limit passes a request over its own budget from a full counter,
    /// where it asks no more than the limit as written. It says so exactly
    /// where [`Self::wait`] says no wait.
    ///
    /// Inline, and a request that does not fit is said to be the rare one:
    /// one that fits then pays its compare and no call, in each of a
    /// counter's amounts.
    #[inline(always)]
    pub(crate) fn room(self) -> bool {
        if self.fits() {
            return true;
        }
        std::hint::cold_path();
        self.asked > self.bucket
            && self.asked <= self.bound
            && self.spent + self.bucket <= self.bucket
    }

    /// How long this budget keeps the request out.
    ///
    /// The budget fills its whole amount in a minute, whatever its bucket
    /// holds. A request counts in the bucket for what it asks, or for the
    /// whole bucket where it asks more than the bucket holds. So what the
    /// bucket lacks for it comes back in that part of a minute, rounded up
    /// to a whole second and counted as one second at least. The count
    /// stops at 65535: a budget in debt by more says the most a hint
    /// holds. A request that asks more than the amount its limit states
    /// is never taken, whatever the bucket holds.
    ///
    /// A bucket that is no number holds nothing and is never full: the
    /// budget of a limit whose share follows a count that no host stated
    /// yet. Every compare with it says no, so no request fits it and none
    /// has room, and what it lacks is no number either: that reads as
    /// one second, the least a wait says. A count ends it, and no refill.
    ///
    /// Inline for the same reason as [`Self::room`].
    #[inline(always)]
    pub(crate) fn wait(self) -> Wait {
        if self.fits() {
            return Wait::None;
        }
        std::hint::cold_path();
        if self.asked > self.bound {
            return Wait::Never;
        }
        let missing = self.spent + self.asked.min(self.bucket) - self.bucket;
        if missing <= 0.0 {
            return Wait::None;
        }
        let secs = (missing * MINUTE_SECS / self.budget).ceil();
        // No number reads as the lower end: `max` answers its other side.
        #[expect(
            clippy::manual_clamp,
            reason = "a `clamp` answers no number for no number, and a wait is one second at least"
        )]
        let secs = secs.max(1.0).min(MOST_SECS);
        // The cast keeps a whole number inside the two ends named above.
        Wait::Secs(secs as u16)
    }
}

impl Wait {
    /// The hint of a shed under the limits' name, where this is the
    /// longest wait among the budgets that refused the request: its
    /// seconds, and zero where one of them is never taken.
    ///
    /// A refusal names a budget that lacks. With none the hint is one: zero
    /// is said only of a request no retry helps.
    pub(crate) const fn hint(self) -> u16 {
        match self {
            Self::Never => 0,
            Self::Secs(secs) => secs,
            Self::None => 1,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/limit_hint/tests.rs"]
mod tests;
