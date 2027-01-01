use std::fmt;

use crate::document::spec::Needs;
pub(crate) use crate::{
    plugins::shared::config::{BreakerSpec, EventSet, Exposure, Failure, FrameBudget, Reveal},
    tracking::lease::EventKind,
};

/// Changing a published shape in place requires a new major; until a world ships, a shape change
/// bumps both the minor and the floor.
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

    pub(crate) fn parse(version: &str) -> Option<Self> {
        // SemVer 2.0.0 §10 build metadata never affects compatibility; require valid metadata on a
        // full MAJOR.MINOR.PATCH core when `+` is present.
        let (core, build) = match version.split_once('+') {
            Some((core, meta)) => (core, Some(meta)),
            None => (version, None),
        };
        if let Some(meta) = build {
            if !valid_build_metadata(meta) {
                return None;
            }
        }
        let mut parts = core.split('.');
        let major = parse_component(parts.next()?)?;
        let minor = parse_component(parts.next()?)?;
        match parts.next() {
            Some(patch) => {
                parse_component(patch)?;
                if parts.next().is_some() {
                    return None;
                }
            }
            None if build.is_some() => return None,
            None => {}
        }
        Some(Self { major, minor })
    }
}

fn parse_component(part: &str) -> Option<u32> {
    part.bytes()
        .all(|b| b.is_ascii_digit())
        .then(|| part.parse().ok())
        .flatten()
}

fn valid_build_metadata(meta: &str) -> bool {
    meta.split('.')
        .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
}

impl fmt::Display for Abi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Levels below the cap are raised to it (0 error, 1 warn, 2 info, 3 debug, 4 or higher trace).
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

/// How to load one WebAssembly plugin; set [`Self::budget_micros`] to at least twice a call's usual
/// time.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PluginSpec {
    pub name: String,
    pub component: Vec<u8>,
    /// The spec's `abi` pin; `None` accepts any version in the host's range.
    pub abi: Option<Abi>,
    pub config: Vec<u8>,
    /// The linear-memory cap of one instance, in MiB.
    pub memory_mib: u32,
    /// Microseconds per stage call. Zero selects [`FrameBudget::DEFAULT_MICROS`].
    pub budget_micros: u32,
    pub fuel_per_micro: u64,
    pub view: Exposure,
    pub needs: Needs,
    pub metrics: Vec<String>,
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

    /// The fuel one stage call may burn, given the decision's remaining budget in microseconds.
    pub fn fuel_for(&self, request_budget_micros: u32) -> u64 {
        self.frame().fuel_for(request_budget_micros)
    }

    /// The time one stage call may take, in microseconds: the plugin's budget, capped at the
    /// decision's remaining `request_budget_micros`.
    pub fn frame_micros(&self, request_budget_micros: u32) -> u32 {
        self.frame().frame_micros(request_budget_micros)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/wasm/config/tests.rs"]
mod tests;
