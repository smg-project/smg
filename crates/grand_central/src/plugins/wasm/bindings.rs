//! Both `smg:policy` worlds share `types` and `host` so each guest value has one Rust type.
//! Borrowing lets the host lower slices and strings without copying them first.

use std::{sync::Arc, time::Instant};

use wasmtime::StoreLimits;

use super::config::LogLimit;
use crate::{plugins::shared::Counters, Draw};

pub(crate) mod record {
    wasmtime::component::bindgen!({
        path: "contracts/smg-policy.wit",
        world: "policy",
        ownership: Borrowing { duplicate_if_necessary: false },
        additional_derives: [PartialEq],
    });
}

pub(crate) mod packed {
    wasmtime::component::bindgen!({
        path: "contracts/smg-policy.wit",
        world: "policy-packed",
        ownership: Borrowing { duplicate_if_necessary: false },
        additional_derives: [PartialEq],
        with: {
            "smg:policy/types@1.3.0": super::record::smg::policy::types,
            "smg:policy/host@1.3.0": super::record::smg::policy::host,
        },
    });
}

pub(crate) use record::smg::policy::types as wit;

pub(crate) struct HostState {
    pub(crate) limits: StoreLimits,
    pub(crate) name: &'static str,
    /// `now-micros` stays fixed for replay across a decision's stages. Outside a decision,
    /// `None` selects the live clock.
    pub(crate) decision_micros: Option<u64>,
    /// Stages draw from the decision's seed. `observe` uses the instance's own sequence.
    pub(crate) draw: Draw,
    /// The counters the spec declared for the plugin, by id.
    pub(crate) counters: Counters,
    pub(crate) log: LogGate,
    pub(crate) clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    pub(crate) watch: Watch,
}

/// A watched call counts thread CPU microseconds. Time off the CPU belongs to the host
/// because guests cannot wait on their own. They have no WASI, counters and draws return
/// immediately, and only the host can wait in clock or log imports.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Watch {
    pub(crate) bound_micros: u64,
    /// False for `init` and on hosts without a thread clock. The wall deadline applies then.
    pub(crate) watched: bool,
    /// Thread CPU microseconds at entry. Only an armed thread takes this reading.
    pub(crate) start: Option<u64>,
    /// For a watched call without an entry reading, CPU time before the first tick is unknown.
    /// The bound counts from that tick.
    pub(crate) first_tick: Option<u64>,
}

pub(crate) struct LogGate {
    limit: LogLimit,
    tokens: u32,
    refilled_at: Instant,
}

impl LogGate {
    pub(crate) fn new(limit: LogLimit, now: Instant) -> Self {
        Self {
            tokens: limit.per_second,
            limit,
            refilled_at: now,
        }
    }

    fn admit(&mut self, now: Instant) -> bool {
        if now.duration_since(self.refilled_at).as_secs() >= 1 {
            self.tokens = self.limit.per_second;
            self.refilled_at = now;
        }
        if self.tokens == 0 {
            return false;
        }
        self.tokens -= 1;
        true
    }
}

fn capped_level(level: u8, cap: u8) -> u8 {
    level.max(cap)
}

impl record::smg::policy::host::Host for HostState {
    fn log(&mut self, level: u8, msg: String) {
        let now = Instant::now();
        if !self.log.admit(now) {
            return;
        }
        let plugin = self.name;
        match capped_level(level, self.log.limit.level_cap) {
            0 => tracing::error!(plugin, "{msg}"),
            1 => tracing::warn!(plugin, "{msg}"),
            2 => tracing::info!(plugin, "{msg}"),
            3 => tracing::debug!(plugin, "{msg}"),
            _ => tracing::trace!(plugin, "{msg}"),
        }
    }

    fn now_micros(&mut self) -> u64 {
        match self.decision_micros {
            Some(micros) => micros,
            None => (self.clock)(),
        }
    }

    fn counter(&mut self, id: u32, by: u64) {
        self.counters.add(id, by);
    }

    fn random_u64(&mut self) -> u64 {
        self.draw.next_u64()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/wasm/bindings/tests.rs"]
mod tests;
