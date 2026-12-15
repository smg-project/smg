//! Settings shared by all plugin kinds. Each row uses the lifecycle's own `EventSet`
//! to select which events the plugin receives.

pub(crate) use crate::tracking::lease::EventSet;

/// How a tenant or a session key reaches the plugin: withheld, as its
/// fingerprint (the default), or in the clear when the host holds it so.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reveal {
    None,
    #[default]
    Hash,
    Plain,
}

/// A plugin selects headers by bit position in the spec's allow-list (up to 256 names).
/// The default set is empty.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeaderSet([u64; 4]);

impl HeaderSet {
    pub const NONE: Self = Self([0; 4]);

    pub const ALL: Self = Self([u64::MAX; 4]);

    pub fn of(positions: impl IntoIterator<Item = u8>) -> Self {
        let mut set = Self::NONE;
        for p in positions {
            set.0[usize::from(p >> 6)] |= 1 << (p & 63);
        }
        set
    }

    pub const fn contains(&self, position: u8) -> bool {
        self.0[(position >> 6) as usize] & (1 << (position & 63)) != 0
    }
}

/// By default a plugin sees tenant and session key fingerprints and no headers.
/// Outside this crate, set fields on the default and end patterns with `..` to allow new fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Exposure {
    pub tenant: Reveal,
    pub session_key: Reveal,
    pub headers: HeaderSet,
}

/// Failure policy when a plugin cannot answer and the stage has no fallback.
/// The host's plugin row and the spec's `plugins.<name>.failure` use the same type.
pub use crate::document::spec::PluginFailure as Failure;

/// The breaker opens at the failure threshold (default 5 in 10 s). Traps, invalid answers
/// and budget exhaustion under the plugin's own bounds count at most once per decision.
/// A moving p50 above 50% or p99 (second slowest) above 100% can also open the breaker.
/// Each sample divides the plugin's charge for one decision by the sum of its full frames
/// capped at the initial budget. A denominator at least twice the charge keeps the sample
/// at or below 50%. Even without a stated budget, timely answers can trip the p50 rule.
/// During cool-down (default 30 s), stages fall back without calling the plugin.
/// Outside this crate, set fields on the default and end patterns with `..` to allow new fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BreakerSpec {
    pub failures: u32,
    pub window_micros: u64,
    pub cooldown_micros: u64,
}

impl Default for BreakerSpec {
    fn default() -> Self {
        Self {
            failures: 5,
            window_micros: 10_000_000,
            cooldown_micros: 30_000_000,
        }
    }
}

/// Clamp each stage call's frame to the supplied request budget and convert it to fuel only here.
/// Zero `micros` selects [`Self::DEFAULT_MICROS`], bounding calls even without a request budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FrameBudget {
    pub micros: u32,
    pub fuel_per_micro: u64,
}

impl FrameBudget {
    /// 100 ms in microseconds, matching the default connect frame and guest `init`.
    /// With no request behind it, guest `observe` has its own default frame.
    pub const DEFAULT_MICROS: u32 = 100_000;

    pub fn frame_micros(self, request_budget_micros: u32) -> u32 {
        let own = match self.micros {
            0 => Self::DEFAULT_MICROS,
            own => own,
        };
        own.min(request_budget_micros)
    }

    /// Fuel for the clamped frame. Zero means no call.
    pub fn fuel_for(self, request_budget_micros: u32) -> u64 {
        self.fuel_of(self.frame_micros(request_budget_micros))
    }

    /// The fuel of `micros` of wall time at this calibration.
    pub fn fuel_of(self, micros: u32) -> u64 {
        u64::from(micros).saturating_mul(self.fuel_per_micro)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/shared/config/tests.rs"]
mod tests;
