use super::*;
use crate::{
    config::{
        types::{ManualAssignmentMode, RoutingKeyOverrideConfig, RoutingMode},
        RouterConfig,
    },
    routers::common::placement::hold::placing_by,
};

fn settings(mode: WorkerSelectionMode, policy: PolicyConfig) -> RouterConfig {
    let mode = match mode {
        WorkerSelectionMode::Regular => RoutingMode::Regular {
            worker_urls: vec![],
        },
        WorkerSelectionMode::PrefillDecode => RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        WorkerSelectionMode::EncodePrefillDecode => RoutingMode::EncodePrefillDecode {
            encode_urls: vec![],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
    };
    RouterConfig {
        mode,
        policy,
        connection_mode: ConnectionMode::Grpc,
        ..RouterConfig::default()
    }
}

pub(crate) fn in_turns(mode: WorkerSelectionMode) -> PolicyRegistry {
    let settings = settings(mode, PolicyConfig::RoundRobin);
    placing_by(&settings, &WorkerRegistry::new())
}

/// An engine that refuses a pool whose every worker is over its thresholds, if `shed`.
pub(crate) fn shedding(
    mode: WorkerSelectionMode,
    policy: PolicyConfig,
    shed: bool,
) -> PolicyRegistry {
    let settings = RouterConfig {
        worker_overload_shed: shed,
        ..settings(mode, policy)
    };
    placing_by(&settings, &WorkerRegistry::new())
}

/// An engine that takes turns and keeps a key on its worker, under the routing key override.
pub(crate) fn keyed(assignment_mode: ManualAssignmentMode) -> PolicyRegistry {
    let settings = RouterConfig {
        routing_key_override: RoutingKeyOverrideConfig {
            enabled: true,
            assignment_mode,
            ..Default::default()
        },
        ..settings(WorkerSelectionMode::Regular, PolicyConfig::RoundRobin)
    };
    placing_by(&settings, &WorkerRegistry::new())
}

/// An engine that reads the text the workers of `registry` were sent.
pub(crate) fn cache_aware(mode: WorkerSelectionMode, registry: &WorkerRegistry) -> PolicyRegistry {
    let policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
    placing_by(&settings(mode, policy), registry)
}
