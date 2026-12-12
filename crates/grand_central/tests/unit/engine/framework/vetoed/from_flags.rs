//! Ring picks under the gateway's flags with shedding off.

use super::*;
use crate::{
    document::{ModeSettings, PolicySettings, RoutingSettings},
    engine::view::Role,
};

fn ring_flags() -> RoutingSettings {
    RoutingSettings {
        policy: PolicySettings::ConsistentHashing,
        ..RoutingSettings::default()
    }
}

#[test]
fn a_saved_bare_ring_needs_the_key_to_keep_an_overloaded_owner() {
    let mut saved: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
view:
  routing_key:
    sources:
      - {header: x-smg-routing-key}
      - {header: x-forwarded-for, client: true}
      - {header: cookie, client: true}
      - {header: x-smg-target-worker, target: true}
profiles:
  consistent_hashing:
    filter: [healthy, not-overloaded, not-tried]
    score: [consistent-hash]
    pick: best
bindings:
  - {match: {model: "*"}, profile: consistent_hashing}"#,
    )
    .expect("the saved ring");
    let before = saved.validate().expect("a bare ring");
    let profile = saved
        .profiles
        .get_mut("consistent_hashing")
        .expect("a ring");
    profile.score =
        serde_yaml::from_str("[{consistent-hash: {session_key_keeps_overloaded_owner: true}}]")
            .expect("the explicit setting");
    assert_eq!(
        saved,
        ring_flags().policy_document().expect("the printed policy")
    );
    let after = saved.validate().expect("the upgraded ring");
    let session = keyed("k1");
    let mut pool = [free(0, 1), free(1, 1), free(2, 1)];
    let ring = ring_order(&before, &session, &pool);
    pool[ring[0] as usize].health.overloaded = true;
    assert_eq!(order(&decide(&before, &session, &pool))[0], ring[1]);
    assert_eq!(order(&decide(&after, &session, &pool))[0], ring[0]);
}

#[derive(Clone, Copy, Debug)]
enum Takes {
    Owner,
    NextFree,
    FewestInFlight,
    AnyFree,
}

#[test]
fn the_ring_spec_from_flags_places_each_row_of_the_overload_table() {
    use Takes::{AnyFree, FewestInFlight, NextFree, Owner};

    let regular = ring_flags();
    let many = RoutingSettings {
        enable_igw: true,
        ..regular.clone()
    };
    let pair = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: None,
        },
        ..regular.clone()
    };
    let session = keyed("k1");
    let client = RequestFacts {
        client_key: session.session_key.hash,
        ..facts(1)
    };
    // Each pair gives the pick with the owner alone overloaded, then with every worker over.
    let single = [
        ("R1/R2", session, Owner, Owner),
        ("R3/R4", client, NextFree, FewestInFlight),
        ("R5/R6", facts(1), AnyFree, FewestInFlight),
    ];
    // HTTP token counts use the single plan over prefill workers.
    let prefill = [
        ("R7/R8", session, NextFree, FewestInFlight),
        ("R9/R10", client, NextFree, FewestInFlight),
        ("R11/R12", facts(1), AnyFree, FewestInFlight),
    ];
    for (gateway, settings, role, rows) in [
        ("regular", &regular, Role::Single, &single),
        ("many routers", &many, Role::Single, &single),
        ("many routers", &many, Role::Prefill, &prefill),
        ("pair", &pair, Role::Prefill, &prefill),
    ] {
        let spec = settings.policy_document().expect("the flags' spec");
        let engine = spec.validate().expect("the flags' spec builds");
        let mut workers = [0, 1, 2, 3].map(|at| Candidate {
            role,
            ..free(at, 3)
        });
        let ring = ring_order(&engine, &session, &workers);
        // The fallback must differ from both ring picks.
        workers[ring[2] as usize].in_flight = 1;
        for &(cells, request, partial, all) in rows {
            for (all_over, takes) in [(false, partial), (true, all)] {
                for worker in &mut workers {
                    worker.health.overloaded = all_over || worker.position == ring[0];
                }
                let expected = workers.map(|worker| match takes {
                    Owner => worker.position == ring[0],
                    NextFree => worker.position == ring[1],
                    FewestInFlight => worker.position == ring[2],
                    AnyFree => !worker.health.overloaded,
                });
                let mut seen = [false; 4];
                for seed in 1..=32 {
                    let request = RequestFacts { seed, ..request };
                    let picked = order(&decide(&engine, &request, &workers))[0];
                    seen[picked as usize] = true;
                }
                assert_eq!(
                    seen, expected,
                    "{cells}, {gateway}, {role:?}, all over = {all_over}, {takes:?}"
                );
            }
        }
    }
}
