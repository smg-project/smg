//! The cases of a shadow this gateway would load and never run, as the
//! check over its table refuses it: at a start, and at every later check
//! over that table, a spec a controller pushes among them.

use super::*;

/// A spec whose first binding names `profile` and the shadow `shadow` and
/// is scoped to `phases`, the names of a JSON list, ahead of a binding that
/// takes every request. It holds the profiles `p` and `q`.
fn shadowed(phases: &str, profile: &str, shadow: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}},
                         "q":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[{{"match":{{"model":"*","phase":{phases}}},
                          "profile":"{profile}","shadow":"{shadow}"}},
                        {{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// The refusal of the first binding's shadow.
fn outside() -> SpecError {
    SpecError::NotInBuild {
        path: "bindings[0].shadow".to_owned(),
        what: "a shadow outside the single phase",
    }
}

/// This gateway's table says it asks a single request at the `single`
/// phase alone. So the check over the table refuses a shadow by one profile
/// whose binding leaves that phase out, by itself and with no call of the
/// start's own behind it: so does every door that checks over the table, a
/// controller's push among them. A table made over one a host handed in
/// refuses the same. Under no phase list, and under one that holds
/// `single`, the shadow is taken.
///
/// The start's own call stays. Over a table that does not say so the check
/// takes the spec, as the crate's validator does, and the start refuses it
/// in the same words.
#[test]
fn the_check_over_the_table_refuses_a_shadow_outside_the_single_phase() {
    let config = RouterConfig::default();
    let never_runs = shadowed(r#"["decode"]"#, "p", "q");
    for own in [None, Some(StageRegistry::builtin())] {
        let table = config.stage_table(own);
        let checked = |spec: &PolicySpec| AppliedSpec::validate_in(spec, &table, &[]).map(|_| ());
        assert_eq!(checked(&never_runs), Err(outside()));
        assert_eq!(checked(&shadowed("[]", "p", "q")), Ok(()));
        let beside_single = shadowed(r#"["single","decode"]"#, "p", "q");
        assert_eq!(checked(&beside_single), Ok(()));
    }

    let stock = StageRegistry::builtin();
    assert!(AppliedSpec::validate_in(&never_runs, &stock, &[]).is_ok());
    let started = config.hosted_policy(&never_runs, &stock);
    assert_eq!(started.err(), Some(outside()));
}

/// The table's word is asked ahead of the document's own check, so it reads
/// a spec that check has not passed. A spec that holds such a shadow beside
/// a fault of the document's own check, a profile it names and does not
/// hold, is refused over this gateway's table by its shadow. Over a table
/// that does not say the word the document's own check names its fault
/// first. Each ends in a refusal.
#[test]
fn a_shadow_beside_a_fault_of_the_documents_own_check_is_refused_by_its_shadow() {
    let config = RouterConfig::default();
    let (table, stock) = (config.stage_table(None), StageRegistry::builtin());
    for (profile, shadow) in [("nowhere", "q"), ("p", "nowhere"), ("nowhere", "nowhere")] {
        let spec = shadowed(r#"["decode"]"#, profile, shadow);
        let judged = config.hosted_policy(&spec, &table).err();
        assert_eq!(judged, Some(outside()), "{profile} {shadow}");
        let own = config.hosted_policy(&spec, &stock).err();
        assert!(
            matches!(&own, Some(fault) if *fault != outside()),
            "{profile} {shadow}: {own:?}"
        );
    }
}
