//! In these gRPC rows the gateway keeps different known runtimes apart. If an open prefill
//! has an open partner on its own known runtime, only such prefills compete under the policy.
//! Prefill admission checks just those candidates. If all are at capacity the request waits.
//! The selected prefill takes a decode on its own runtime.
//!
//! If no such pair is open, every open prefill can use any of its open partners.
//! The least-loaded default gives no runtime preference among partners.
//!
//! Both replays in [`pair_select`](super::pair_select) must match every answer without draws.
//! Both put partners on the prefill's own known runtime first. The controller's replay
//! uses the store's pairing rule to derive classes from wire, runtime and transport
//! independently of the other replay's numbering.

pub use super::pair_select::replay_rows;
use super::pair_select::replay_rows_by_rule;

pub const POLICY: &str = "pair-runtime";

#[test]
fn the_runtime_rows_replay_answer_for_answer() {
    let (rows, found) = replay_rows(INLINE, "inline");
    assert_eq!(rows, 10);
    assert_eq!(found, Vec::<String>::new());
}

#[test]
fn the_runtime_rows_replay_over_the_classes_the_pairing_rule_derives() {
    let (rows, found) = replay_rows_by_rule(INLINE, "inline");
    assert_eq!(rows, 10);
    assert_eq!(found, Vec::<String>::new());
}

pub const INLINE: &str = r#"{
  "recorded_from": "adf621bcfd7c1a7921435a008a58fc297eff6747",
  "policy": "pair-runtime",
  "rows": [
    {
      "name": "runtime-a-pair-on-one-known-runtime-goes-first",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}]}
    },
    {
      "name": "runtime-the-known-prefill-at-its-bound-keeps-the-request",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "prefill_bound": 4,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 4, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "prefill", "why": "at_capacity"}}, {"none": {"role": "prefill", "why": "at_capacity"}}]}
    },
    {
      "name": "runtime-the-known-prefill-not-ready-leaves-every-pair",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 0, "state": "down", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [0, 0]}, {"pair": [0, 0]}]}
    },
    {
      "name": "runtime-the-known-prefill-over-leaves-every-pair",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 0, "state": "over", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [0, 0]}, {"pair": [0, 0]}]}
    },
    {
      "name": "runtime-the-known-decode-not-ready-pairs-with-any-partner",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 5, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 0, "state": "down", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 0]}, {"pair": [1, 0]}]}
    },
    {
      "name": "runtime-every-decode-over-keeps-the-known-pair",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "over", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "over", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}]}
    },
    {
      "name": "runtime-every-decode-over-under-shedding",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": true,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "over", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "over", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"none": {"role": "decode", "why": "overloaded"}}, {"none": {"role": "decode", "why": "overloaded"}}]}
    },
    {
      "name": "runtime-every-prefill-over-pairs-by-load-with-any-partner",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 5, "state": "over", "transport": null, "runtime": "unknown"},
        {"in_flight": 0, "state": "over", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 0]}, {"pair": [1, 0]}]}
    },
    {
      "name": "runtime-two-known-runtimes-pair-apart",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 2, "state": "free", "transport": null, "runtime": "other"},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "other"}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 0]}, {"pair": [1, 0]}]}
    },
    {
      "name": "runtime-a-known-prefill-with-no-partner-on-its-runtime-stands-behind",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "shed": false,
      "wire": "grpc",
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "other"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 0, "state": "free", "transport": null, "runtime": "unknown"},
        {"in_flight": 3, "state": "free", "transport": null}
      ],
      "requests": 2,
      "outcome": {"sequence": [{"pair": [1, 1]}, {"pair": [1, 1]}]}
    }
  ]
}"#;
