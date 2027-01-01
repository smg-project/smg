use std::collections::BTreeMap;

use super::{
    super::{left_models, UNKNOWN_MODEL_ID},
    facts,
};
use crate::{engine::view::Role, store::WorkerFacts};

fn cardless(role: Role, label: Option<&str>) -> WorkerFacts {
    let mut labels = BTreeMap::new();
    if let Some(model) = label {
        labels.insert("model_id".to_owned(), model.to_owned());
    }
    WorkerFacts {
        labels,
        ..facts("http://a:8000", role, &[])
    }
}

fn explicit_with_label(role: Role, models: &[&str], label: Option<&str>) -> WorkerFacts {
    let mut labels = BTreeMap::new();
    if let Some(model) = label {
        labels.insert("model_id".to_owned(), model.to_owned());
    }
    WorkerFacts {
        labels,
        ..facts("http://a:8000", role, models)
    }
}

#[test]
fn explicit_to_cardless_retains_matching_model_and_drops_departed_ones() {
    assert!(
        left_models(
            &mut facts("http://a:8000", Role::Single, &["m1"]),
            &cardless(Role::Single, Some("m1")),
        )
        .is_empty(),
        "explicit m1 relabeled to cardless model_id=m1 must stay retained"
    );
    assert!(
        left_models(
            &mut facts("http://a:8000", Role::Single, &[UNKNOWN_MODEL_ID]),
            &cardless(Role::Single, None),
        )
        .is_empty(),
        "explicit unknown relabeled to unlabeled cardless must stay retained"
    );
    assert_eq!(
        left_models(
            &mut facts("http://a:8000", Role::Single, &["m1", "m2"]),
            &cardless(Role::Single, Some("m1")),
        ),
        vec!["m2".to_owned()],
        "explicit [m1, m2] relabeled to cardless m1 must only leave m2"
    );
    assert_eq!(
        left_models(
            &mut facts("http://a:8000", Role::Single, &["m1"]),
            &cardless(Role::Single, Some("m2")),
        ),
        vec!["m1".to_owned()],
        "explicit m1 relabeled to cardless m2 must emit departure of m1"
    );
    assert_eq!(
        left_models(
            &mut facts("http://a:8000", Role::Single, &["m1"]),
            &cardless(Role::Single, None),
        ),
        vec!["m1".to_owned()],
        "explicit m1 relabeled to unlabeled cardless (unknown) must emit departure of m1"
    );
}

#[test]
fn explicit_and_cardless_transitions_agree_across_directions_and_role_changes() {
    // Cardless -> explicit: matching retains, non-matching leaves.
    assert!(left_models(
        &mut cardless(Role::Single, Some("m1")),
        &facts("http://a:8000", Role::Single, &["m1", "m2"]),
    )
    .is_empty());
    assert_eq!(
        left_models(
            &mut cardless(Role::Single, Some("m1")),
            &facts("http://a:8000", Role::Single, &["m2"]),
        ),
        vec!["m1".to_owned()]
    );
    assert!(left_models(
        &mut cardless(Role::Single, None),
        &facts("http://a:8000", Role::Single, &[UNKNOWN_MODEL_ID]),
    )
    .is_empty());

    // Explicit -> explicit: only removed models leave, and model_id label is ignored when cards exist.
    assert_eq!(
        left_models(
            &mut explicit_with_label(Role::Single, &["m1", "m2"], Some("m2")),
            &explicit_with_label(Role::Single, &["m2", "m3"], Some("m1")),
        ),
        vec!["m1".to_owned()]
    );

    // Role change always emits every prior effective model in every direction.
    assert_eq!(
        left_models(
            &mut facts("http://a:8000", Role::Single, &["m1"]),
            &cardless(Role::Prefill, Some("m1")),
        ),
        vec!["m1".to_owned()]
    );
    assert_eq!(
        left_models(
            &mut cardless(Role::Single, Some("m1")),
            &facts("http://a:8000", Role::Prefill, &["m1"]),
        ),
        vec!["m1".to_owned()]
    );
    assert_eq!(
        left_models(
            &mut cardless(Role::Single, Some("m1")),
            &cardless(Role::Decode, Some("m1")),
        ),
        vec!["m1".to_owned()]
    );
    assert_eq!(
        left_models(
            &mut facts("http://a:8000", Role::Single, &["m1", "m2"]),
            &facts("http://a:8000", Role::Decode, &["m1", "m2"]),
        ),
        vec!["m1".to_owned(), "m2".to_owned()]
    );
}
