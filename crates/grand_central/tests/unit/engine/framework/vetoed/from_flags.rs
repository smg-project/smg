//! Ring picks under the gateway's flags with shedding off.

use super::*;
use crate::{
    document::{ModeSettings, PolicySettings, RoutingSettings, RoutingSettingsError},
    engine::view::Role,
};

fn ring_flags() -> RoutingSettings {
    RoutingSettings {
        policy: PolicySettings::ConsistentHashing,
        ..unlimited()
    }
}

/// The worker flags supply the only overload verdict in these cases.
fn unlimited() -> RoutingSettings {
    RoutingSettings {
        worker_overload_waiting_requests: None,
        worker_overload_token_usage: None,
        ..RoutingSettings::default()
    }
}

#[test]
fn a_saved_v1_ring_and_the_printed_preset_keep_the_same_overloaded_owner() {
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
    let settings = RoutingSettings {
        policy_spec: Some(saved.clone()),
        ..ring_flags()
    };
    let active = settings
        .policy_document_in_force(&unlimited())
        .expect("the settings agree with the saved ring");
    assert_eq!(active, saved);
    assert_eq!(
        active
            .digest()
            .expect("the saved policy's digest")
            .to_string(),
        "sha256:bebde0be848703143a30d748fc084514815be2aa6ace5e1a623142a0674882da"
    );
    let before = active.validate().expect("a bare ring");
    let profile = saved
        .profiles
        .get_mut("consistent_hashing")
        .expect("a ring");
    profile.score =
        serde_yaml::from_str("[{consistent-hash: {session_key_keeps_overloaded_owner: true}}]")
            .expect("the explicit setting");
    saved.bindings[0].overload = Some(OverloadSpec {
        enabled: false,
        ..OverloadSpec::default()
    });
    assert_eq!(
        saved,
        ring_flags().policy_document().expect("the printed policy")
    );
    let after = saved.validate().expect("the printed ring");
    let session = keyed("k1");
    let mut pool = [free(0, 1), free(1, 1), free(2, 1)];
    let ring = ring_order(&before, &session, &pool);
    pool[ring[0] as usize].health.overloaded = true;
    for (form, engine) in [("saved", &before), ("printed", &after)] {
        assert_eq!(
            order(&decide(engine, &session, &pool))[0],
            ring[0],
            "{form}"
        );
    }
}

#[test]
fn startup_compares_each_saved_ring_with_the_settings_of_its_own_profile() {
    let settings = RoutingSettings {
        enable_igw: true,
        ..ring_flags()
    };
    let mut saved = settings.policy_document().expect("the gateway's profiles");
    saved.generation = 7;
    for profile in saved.profiles.values_mut() {
        profile.score = vec!["consistent-hash".into()];
    }
    for (score, conflict) in [
        ("[consistent-hash]", None),
        ("[{consistent-hash: {}}]", None),
        (
            "[{consistent-hash: {session_key_keeps_overloaded_owner: true}}]",
            None,
        ),
        (
            "[{consistent-hash: {session_key_keeps_overloaded_owner: false}}]",
            Some("session_key_keeps_overloaded_owner"),
        ),
        ("[{consistent-hash: {weight: 2}}]", Some("weight")),
    ] {
        let prefill = saved.profiles.get_mut("prefill").expect("a prefill side");
        prefill.score = serde_yaml::from_str(score).expect("a ring");
        let config = RoutingSettings {
            policy_spec: Some(saved.clone()),
            ..settings.clone()
        };
        let active = config.policy_document_in_force(&unlimited());
        if let Some(field) = conflict {
            let Err(RoutingSettingsError::Disagreement { at, .. }) = active else {
                panic!("{score} must conflict with the preset");
            };
            assert_eq!(
                at,
                format!("profiles.prefill.score[0].consistent-hash.{field}")
            );
        } else {
            let active = active.expect("each ring agrees with its preset");
            assert_eq!(active, saved, "{score}");
            assert_eq!(active.digest(), saved.digest(), "{score}");
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Takes {
    Owner,
    NextFree,
    AnyWorker,
    AnyFree,
}

#[test]
fn the_ring_spec_from_flags_places_each_row_of_the_overload_table() {
    use Takes::{AnyFree, AnyWorker, NextFree, Owner};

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
        ("R3/R4", client, NextFree, Owner),
        ("R5/R6", facts(1), AnyFree, AnyWorker),
    ];
    // HTTP token counts use the single plan over prefill workers.
    let prefill = [
        ("R7/R8", session, NextFree, Owner),
        ("R9/R10", client, NextFree, Owner),
        ("R11/R12", facts(1), AnyFree, AnyWorker),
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
                    AnyWorker => true,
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
