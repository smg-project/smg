//! A request refused by a rate limit in `enforce` mode is shed under
//! [`ADMISSION_LIMIT`](crate::engine::decision::ADMISSION_LIMIT) with a retry hint.
//! [`Wait::hint`] uses the longest wait among the request and token budgets that refused it.
//!
//! With the whole share and a bucket holding the full minute's budget, the rule matches
//! the SMG gateway's token bucket.

/// Time in seconds to refill the whole budget. Also the maximum burst duration.
pub(crate) const MINUTE_SECS: f64 = 60.0;

/// The retry hint must fit in a shed's 16-bit field.
const MOST_SECS: f64 = 65_535.0;

/// One budget at admission. Unspecified amounts have infinite budget and bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Lack {
    /// One request or the tokens asked of this budget.
    pub(crate) asked: f64,
    /// Outstanding spend after refill, including any debt.
    pub(crate) spent: f64,
    /// Per-minute amount times the admission's share, or divided by the host count it follows.
    pub(crate) budget: f64,
    /// Capacity at the refill rate for the burst duration. Defaults to a full minute.
    pub(crate) bucket: f64,
    /// Maximum per request, equal to the stated per-minute amount at full share.
    pub(crate) bound: f64,
}

/// Keep this order so `Never` outranks any delay when taking the maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Wait {
    None,
    /// Whole seconds, at least one.
    Secs(u16),
    /// The request exceeds the stated amount even at a full share.
    Never,
}

impl Lack {
    /// Spend is nonnegative and capacity cannot exceed the budget, so a fit is within
    /// budget. With a full share and a full-minute bucket, every request with room fits.
    #[inline(always)]
    fn fits(self) -> bool {
        self.spent + self.asked <= self.bucket
    }

    /// Must agree with [`Self::wait`] returning [`Wait::None`].
    /// A request larger than the bucket, even larger than the host's budget, can pass
    /// only with a full bucket and within [`Self::bound`]. The full amount is charged,
    /// leaving the refill to pay the excess.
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

    /// Requests above the stated amount get [`Wait::Never`]. For a refillable shortfall,
    /// round the time until [`Self::room`] up to whole seconds, capped at 65,535.
    /// Even a short bucket refills evenly at one budget per minute.
    ///
    /// If the share follows a host count that nobody has supplied, a stated amount's
    /// NaN bucket admits nothing and never counts as full. Within the bound, `max`
    /// maps the NaN shortfall to one second. Only a host count can end that wait.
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
        #[expect(
            clippy::manual_clamp,
            reason = "a `clamp` answers no number for no number, and a wait is one second at least"
        )]
        let secs = secs.max(1.0).min(MOST_SECS);
        Wait::Secs(secs as u16)
    }
}

impl Wait {
    /// Call on the longest wait. Zero is reserved for requests no retry can help,
    /// so even a refusal with no recorded shortfall gets a one-second hint.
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
