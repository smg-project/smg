//! Public model metadata is optional: it must not prevent an otherwise
//! admissible worker from registering or refreshing its row.

use smg_worker::{labels::MODEL_OBJECTS_LABEL, registry::WorkerRegistry};

use super::*;

fn catalog(bytes: usize) -> String {
    let mut model = serde_json::json!({
        "m": {
            "id": "m", "object": "model", "created": 7, "owned_by": "engine",
            "max_model_len": 8192, "parent": null, "extension": ""
        }
    });
    let empty = serde_json::to_string(&model).expect("the catalog").len();
    model["m"]["extension"] = serde_json::json!("x".repeat(bytes - empty));
    let json = serde_json::to_string(&model).expect("the catalog");
    assert_eq!(json.len(), bytes);
    json
}

fn built(bytes: usize) -> Arc<dyn Worker> {
    Arc::new(
        <BasicWorkerBuilder>::new(URL)
            .model(ModelCard::new("m").with_context_length(8192))
            .label("served_model_name", "m")
            .label("max_model_len", "8192")
            .label(MODEL_OBJECTS_LABEL, catalog(bytes))
            .build(),
    )
}

fn held() -> (Arc<Objects<Members>>, HolderDoor) {
    let store = Arc::new(MemoryStore::default());
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let door = HolderDoor::new(store, Arc::clone(&objects));
    (objects, door)
}

fn check_object(objects: &Objects<Members>, cached: bool) {
    let worker = objects.registry().get_by_url(URL).expect("the worker");
    let card = worker.models().into_iter().next().expect("the model");
    assert_eq!(card.id, "m");
    assert_eq!(card.context_length, Some(8192));
    assert_eq!(card.upstream_model.is_some(), cached);
    if let Some(model) = card.upstream_model {
        let json = serde_json::to_value(model).expect("public model object");
        assert_eq!(json["created"], 7);
        assert_eq!(json["owned_by"], "engine");
        assert_eq!(json["parent"], serde_json::Value::Null);
        assert!(json["extension"].as_str().is_some());
    }
}

#[test]
fn a_catalog_over_the_label_bound_leaves_identity_and_context_registered() {
    for bytes in [
        WorkerFacts::LABEL_VALUE_BYTES,
        WorkerFacts::LABEL_VALUE_BYTES + 1,
        8192,
    ] {
        let (objects, door) = held();
        let maker = Registrant::Control;
        let wrote = door.found_built(&maker, Precondition::Absent, &built(bytes), None);
        assert!(
            matches!(wrote, Ok(MembershipWriteOutcome::Registered(_))),
            "{bytes}: {wrote:?}"
        );
        let row = objects.read_row_under(URL).expect("registered row");
        let cached = bytes <= WorkerFacts::LABEL_VALUE_BYTES;
        assert_eq!(row.facts.labels.contains_key(MODEL_OBJECTS_LABEL), cached);
        assert_eq!(row.facts.models, ["m"]);
        assert_eq!(row.facts.bounded(&maker), Ok(()));
        check_object(&objects, cached);
    }
}

#[test]
fn the_optional_catalog_cannot_be_a_rows_129th_label() {
    let (objects, door) = held();
    let maker = Registrant::Control;
    let mut facts = found::facts(built(256).as_ref(), None);
    facts.labels.remove(MODEL_OBJECTS_LABEL);
    while facts.labels.len() < WorkerFacts::LABELS {
        facts
            .labels
            .insert(format!("label-{}", facts.labels.len()), "x".to_owned());
    }
    let required = facts.labels.clone();
    facts
        .labels
        .insert(MODEL_OBJECTS_LABEL.to_owned(), catalog(256));
    let wrote = door.found(&maker, Precondition::Absent, URL, &|_| facts.clone());
    assert!(
        matches!(wrote, Ok(MembershipWriteOutcome::Registered(_))),
        "{wrote:?}"
    );
    let row = objects.read_row_under(URL).expect("registered row");
    assert_eq!(row.facts.labels, required);
    assert_eq!(row.facts.bounded(&maker), Ok(()));
    check_object(&objects, false);
}

#[test]
fn the_catalog_respects_the_whole_row_budget_including_its_maker() {
    let provider = Registrant::provider("file", "k".repeat(256)).expect("provider");
    for maker in [Registrant::Control, provider] {
        for over in [0, 1] {
            let (objects, door) = held();
            let mut facts = found::facts(built(512).as_ref(), None);
            for index in 0..3 {
                facts
                    .labels
                    .insert(format!("fill-{index}"), "x".repeat(3900));
            }
            facts.labels.insert("last".to_owned(), String::new());
            let remaining = WorkerFacts::ROW_BYTES - facts.weight(&maker);
            facts
                .labels
                .insert("last".to_owned(), "x".repeat(remaining + over));
            assert_eq!(facts.weight(&maker), WorkerFacts::ROW_BYTES + over);
            if matches!(maker, Registrant::Provider(_)) {
                assert!(facts.weight(&Registrant::Control) < WorkerFacts::ROW_BYTES);
            }
            let original = facts.labels.clone();
            let wrote = door.found(&maker, Precondition::Absent, URL, &|_| facts.clone());
            assert!(
                matches!(wrote, Ok(MembershipWriteOutcome::Registered(_))),
                "{wrote:?}"
            );
            let row = objects.read_row_under(URL).expect("registered row");
            assert_eq!(row.facts.bounded(&maker), Ok(()));
            if over == 0 {
                assert_eq!(row.facts.labels, original);
                assert_eq!(row.facts.weight(&maker), WorkerFacts::ROW_BYTES);
            } else {
                let mut expected = original;
                expected.remove(MODEL_OBJECTS_LABEL);
                assert_eq!(row.facts.labels, expected);
            }
            check_object(&objects, over == 0);
        }
    }
}

#[test]
fn omitting_a_catalog_does_not_accept_another_invalid_label() {
    let (objects, door) = held();
    let mut facts = found::facts(built(8192).as_ref(), None);
    facts.labels.insert(
        "invalid".to_owned(),
        "x".repeat(WorkerFacts::LABEL_VALUE_BYTES + 1),
    );
    let wrote = door.found(&Registrant::Control, Precondition::Absent, URL, &|_| {
        facts.clone()
    });
    assert_eq!(
        wrote,
        Err(MembershipWriteRefused::Past(FactPastBound {
            fact: "labels",
            why: "a label's value is at most 4096 bytes",
        }))
    );
    assert!(objects.read_row_under(URL).is_none());
}

#[test]
fn oversized_refreshes_keep_the_engine_id_and_compare_the_admitted_facts() {
    use MembershipWriteOutcome::{InPlace, Registered, Unmoved};

    let (objects, door) = held();
    let maker = Registrant::Control;
    let first: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::from_spec(built(256).metadata().spec.as_ref().clone())
            .kv_engine_id("engine-1")
            .build(),
    );
    let wrote = door.found_built(&maker, Precondition::Absent, &first, None);
    let row = objects.read_row_under(URL).expect("registered row");
    assert_eq!(wrote, Ok(Registered(row.id)));

    let oversized = built(8192);
    let wrote = door.found_built(
        &maker,
        Precondition::AtRevision(standing(&row)),
        &oversized,
        Some(Over::Updated(&first)),
    );
    assert_eq!(wrote, Ok(InPlace(row.id)));
    let refreshed = objects.read_row_under(URL).expect("refreshed row");
    assert_eq!(
        refreshed
            .facts
            .labels
            .get("kv_engine_id")
            .map(String::as_str),
        Some("engine-1")
    );
    check_object(&objects, false);

    for over in [
        None,
        Some(Over::Updated(&first)),
        Some(Over::Replaced(&first)),
    ] {
        let wrote = door.found_built(
            &maker,
            Precondition::AtRevision(standing(&refreshed)),
            &oversized,
            over,
        );
        assert_eq!(wrote, Ok(Unmoved(row.id)));
        assert_eq!(objects.read_row_under(URL), Some(refreshed.clone()));
    }

    let wrote = door.found_built(&maker, Precondition::Any, &built(256), None);
    assert_eq!(wrote, Ok(InPlace(row.id)));
    check_object(&objects, true);
}

#[test]
fn an_optional_catalog_yields_to_a_remembered_engine_id_at_the_bound() {
    for fill_labels in [true, false] {
        let (objects, door) = held();
        let maker = Registrant::Control;
        let mut first = found::facts(built(256).as_ref(), None);
        first
            .labels
            .insert("kv_engine_id".to_owned(), "engine-1".to_owned());
        let wrote = door.found(&maker, Precondition::Absent, URL, &|_| first.clone());
        assert!(matches!(wrote, Ok(MembershipWriteOutcome::Registered(_))));
        let mut next = first;
        next.labels.remove("kv_engine_id");
        if fill_labels {
            while next.labels.len() < WorkerFacts::LABELS {
                next.labels
                    .insert(format!("label-{}", next.labels.len()), "x".to_owned());
            }
        } else {
            for index in 0..3 {
                next.labels
                    .insert(format!("fill-{index}"), "x".repeat(3900));
            }
            next.labels.insert("last".to_owned(), String::new());
            let remaining = WorkerFacts::ROW_BYTES - next.weight(&maker);
            next.labels.insert("last".to_owned(), "x".repeat(remaining));
        }
        assert_eq!(
            next.bounded(&maker),
            Ok(()),
            "the incoming catalog fits alone"
        );
        let wrote = door.found(&maker, Precondition::Any, URL, &|_| next.clone());
        let row = objects.read_row_under(URL).expect("updated row");
        assert_eq!(wrote, Ok(MembershipWriteOutcome::InPlace(row.id)));
        assert_eq!(
            row.facts.labels.get("kv_engine_id").map(String::as_str),
            Some("engine-1")
        );
        assert!(!row.facts.labels.contains_key(MODEL_OBJECTS_LABEL));
        assert_eq!(row.facts.bounded(&maker), Ok(()));
        check_object(&objects, false);
        assert_eq!(
            door.found(&maker, Precondition::Any, URL, &|_| next.clone()),
            Ok(MembershipWriteOutcome::Unmoved(row.id)),
        );
        assert_eq!(objects.read_row_under(URL), Some(row));
    }
}

#[test]
fn a_remembered_engine_id_that_cannot_fit_leaves_the_admissible_catalog() {
    let (objects, door) = held();
    let maker = Registrant::Control;
    let mut first = found::facts(built(256).as_ref(), None);
    first.labels.insert(
        "kv_engine_id".to_owned(),
        "k".repeat(WorkerFacts::LABEL_VALUE_BYTES),
    );
    assert_eq!(first.bounded(&maker), Ok(()));
    let wrote = door.found(&maker, Precondition::Absent, URL, &|_| first.clone());
    assert!(matches!(wrote, Ok(MembershipWriteOutcome::Registered(_))));

    let mut next = first;
    next.labels.remove("kv_engine_id");
    for index in 0..3 {
        next.labels
            .insert(format!("fill-{index}"), "x".repeat(3900));
    }
    next.labels.insert("last".to_owned(), String::new());
    let remaining = WorkerFacts::ROW_BYTES - next.weight(&maker);
    next.labels.insert("last".to_owned(), "x".repeat(remaining));
    assert_eq!(next.bounded(&maker), Ok(()));
    let wrote = door.found(&maker, Precondition::Any, URL, &|_| next.clone());
    let row = objects.read_row_under(URL).expect("updated row");
    assert_eq!(wrote, Ok(MembershipWriteOutcome::InPlace(row.id)));
    assert!(row.facts.labels.contains_key(MODEL_OBJECTS_LABEL));
    assert_eq!(row.facts.labels, next.labels);
    assert_eq!(row.facts.bounded(&maker), Ok(()));
    check_object(&objects, true);
    assert_eq!(
        door.found(&maker, Precondition::Any, URL, &|_| next.clone()),
        Ok(MembershipWriteOutcome::Unmoved(row.id)),
    );
    assert_eq!(objects.read_row_under(URL), Some(row));
}
