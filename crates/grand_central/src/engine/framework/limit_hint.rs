pub(crate) const MINUTE_SECS: f64 = 60.0;

/// The retry hint must fit in a shed's 16-bit field.
const MOST_SECS: f64 = 65_535.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Lack {
    pub(crate) asked: f64,
    pub(crate) spent: f64,
    pub(crate) budget: f64,
    pub(crate) bucket: f64,
    pub(crate) bound: f64,
}

/// Keep this order so `Never` outranks any delay when taking the maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Wait {
    None,
    Secs(u16),
    Never,
}

impl Lack {
    #[inline(always)]
    fn fits(self) -> bool {
        self.spent + self.asked <= self.bucket
    }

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

    /// With no host count supplied, the NaN bucket admits nothing and `max` maps the NaN shortfall
    /// to one second; only a host count can end that wait.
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
