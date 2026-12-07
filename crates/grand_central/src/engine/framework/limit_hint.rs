//! The retry hint of a request that a rate limit refused.
//!
//! A limit keeps two budgets, one of requests and one of tokens: an amount
//! a minute times its admission's share, filled again evenly through the
//! minute. A request that a limit in `enforce` refuses is shed under
//! [`ADMISSION_LIMIT`](crate::engine::decision::ADMISSION_LIMIT) with a
//! hint: the seconds until every budget that refused it has room for it,
//! from 1 up to 65535. Zero says that no retry helps: the request asks
//! more than a whole budget.
//!
//! The rule is a token bucket's, as the SMG gateway's own limiter keeps
//! it: what is needed less what is available, over what a second fills,
//! rounded up and one second at least; and no wait at all for a need over
//! the bucket's size.

/// The seconds of a minute, as a budget's refill counts them.
const MINUTE_SECS: f64 = 60.0;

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
    /// The whole budget: the amount a minute times the share. Infinite
    /// where the limit states no such amount.
    pub(crate) budget: f64,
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
    /// No wait brings room: the request asks more than the whole budget.
    Never,
}

impl Lack {
    /// How long this budget keeps the request out.
    ///
    /// The budget fills its whole amount in a minute. So what the request
    /// lacks of it, `spent + asked - budget`, comes back in that part of a
    /// minute, rounded up to a whole second and counted as one second at
    /// least. The count stops at 65535: a budget in debt by more says the
    /// most a hint holds.
    pub(crate) fn wait(self) -> Wait {
        if self.asked > self.budget {
            return Wait::Never;
        }
        let missing = self.spent + self.asked - self.budget;
        if missing <= 0.0 {
            return Wait::None;
        }
        let secs = (missing * MINUTE_SECS / self.budget).ceil();
        // The cast keeps a whole number inside the two ends the clamp names.
        Wait::Secs(secs.clamp(1.0, MOST_SECS) as u16)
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
