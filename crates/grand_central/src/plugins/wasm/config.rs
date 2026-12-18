//! The host configures the plugin before loading it, including its source, memory cap and budget.
//! A policy spec refers to this configuration only by the loaded plugin's [name](PluginSpec::name).

use std::fmt;

use crate::document::spec::Needs;
pub(crate) use crate::{
    plugins::shared::config::{BreakerSpec, EventSet, Exposure, Failure, FrameBudget, Reveal},
    tracking::lease::EventKind,
};

/// The host accepts one `smg:policy` major and minors from [`Abi::FLOOR_MINOR`] through
/// [`Abi::SUPPORTED_MINOR`]. A 1.x minor may add host functions, interfaces or worlds
/// a module need not use. Changing a published shape in place requires a new major.
/// Until a world ships, a shape change bumps both the minor and the floor so the host
/// rejects incompatible types by version.
///
/// Outside this crate, use [`Abi::of`] or a constant and match with `..` to allow new fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub struct Abi {
    pub major: u32,
    pub minor: u32,
}

impl Abi {
    pub const MAJOR: u32 = 1;
    pub const FLOOR_MINOR: u32 = 3;
    pub const SUPPORTED_MINOR: u32 = 3;

    pub const V1_1: Self = Self { major: 1, minor: 1 };
    pub const V1_2: Self = Self { major: 1, minor: 2 };
    pub const V1_3: Self = Self { major: 1, minor: 3 };

    /// Neither number has a neutral value. Construction is unchecked (see [`Self::accepted`]).
    #[inline]
    #[must_use]
    pub const fn of(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    pub fn accepted(self) -> bool {
        self.major == Self::MAJOR
            && (Self::FLOOR_MINOR..=Self::SUPPORTED_MINOR).contains(&self.minor)
    }

    pub(crate) fn accepted_range() -> String {
        let (major, floor, newest) = (Self::MAJOR, Self::FLOOR_MINOR, Self::SUPPORTED_MINOR);
        if floor == newest {
            format!("{major}.{newest}")
        } else {
            format!("{major}.{floor} to {major}.{newest}")
        }
    }

    /// `major.minor` of a `major.minor.patch` suffix; the patch is dropped.
    pub(crate) fn parse(version: &str) -> Option<Self> {
        let mut parts = version.split('.');
        let major = parts.next()?.parse().ok()?;
        let minor = parts.next()?.parse().ok()?;
        Some(Self { major, minor })
    }
}

impl fmt::Display for Abi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Each plugin instance gets its own quota of lines per second. Levels below the cap are
/// raised to it (0 error, 1 warn, 2 info, 3 debug, 4 or higher trace).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LogLimit {
    pub level_cap: u8,
    pub per_second: u32,
}

impl Default for LogLimit {
    fn default() -> Self {
        Self {
            level_cap: 2,
            per_second: 10,
        }
    }
}

/// Set [`Self::budget_micros`] to at least twice a call's usual time. The latency breaker
/// compares the plugin's time per decision with the sum of its frames, capped at the
/// decision's initial budget. One stage and its decision constructor count as two frames.
///
/// In [`Self::needs`], the plugin declares what the host must supply. The host cannot
/// infer these inputs from the component. They may include hashes, loads, headers, media
/// and the affinity column behind each candidate's five affinity facts.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PluginSpec {
    /// The name the trace and the shed carry as the stage.
    pub name: String,
    /// The process starter supplies the bytes. The host reads no path.
    pub component: Vec<u8>,
    /// The spec's `abi` pin; `None` accepts any version in the host's range.
    pub abi: Option<Abi>,
    /// Passed to `init` once per instance.
    pub config: Vec<u8>,
    /// The linear-memory cap of one instance, in MiB.
    pub memory_mib: u32,
    /// Microseconds per stage call. Zero selects [`FrameBudget::DEFAULT_MICROS`].
    /// The remaining decision budget limits the grant. The breaker sums frames before that limit.
    pub budget_micros: u32,
    /// The host's calibration of fuel to wall time on the reference host.
    pub fuel_per_micro: u64,
    pub view: Exposure,
    /// Declare token or text hashes to see up to the first [`crate::document::MAX_BLOCK_HASHES`]
    /// request block hashes. Declare neither and the view gets none, whatever other stages read.
    pub needs: Needs,
    /// The counters the plugin may add to, by id; a name per id.
    pub metrics: Vec<String>,
    /// A nonempty list makes this plugin's scorers and pickers request lifecycle callbacks.
    /// Only listed events reach `observe` (none by default). Filter-only plugins receive none.
    pub observes: EventSet,
    pub failure: Failure,
    pub log: LogLimit,
    pub breaker: BreakerSpec,
}

impl PluginSpec {
    pub const DEFAULT_MEMORY_MIB: u32 = 16;

    /// On the reference host, guests used 524 (record with host calls), 1,190 (tight loop) and
    /// 1,290 (packed) fuel per wall µs. We round down from the median to fit the loop's budget.
    pub const DEFAULT_FUEL_PER_MICRO: u64 = 1_000;

    /// A plugin of `name` over `component` with every default.
    pub fn new(name: impl Into<String>, component: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            component,
            abi: None,
            config: Vec::new(),
            memory_mib: Self::DEFAULT_MEMORY_MIB,
            budget_micros: 0,
            fuel_per_micro: Self::DEFAULT_FUEL_PER_MICRO,
            view: Exposure::default(),
            needs: Needs::default(),
            metrics: Vec::new(),
            observes: EventSet::default(),
            failure: Failure::default(),
            log: LogLimit::default(),
            breaker: BreakerSpec::default(),
        }
    }

    pub fn frame(&self) -> FrameBudget {
        FrameBudget {
            micros: self.budget_micros,
            fuel_per_micro: self.fuel_per_micro,
        }
    }

    /// Pass the remaining decision budget in µs. Zero fuel means no call.
    /// [`FrameBudget::fuel_for`] meters the clamped frame at `fuel_per_micro`.
    pub fn fuel_for(&self, request_budget_micros: u32) -> u64 {
        self.frame().fuel_for(request_budget_micros)
    }

    /// Frame per stage call in µs for the latency breaker, capped at the supplied decision budget.
    pub fn frame_micros(&self, request_budget_micros: u32) -> u32 {
        self.frame().frame_micros(request_budget_micros)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/wasm/config/tests.rs"]
mod tests;
