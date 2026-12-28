use std::sync::Arc;

use super::{
    super::{Generations, Unanswered},
    generations, yaml,
};
use crate::{
    document::{
        operator::{
            test_support::{standing, stock, LEAST_LOAD, RANDOM},
            ApplyOutcome, EnforceRefused, NotHeld,
        },
        spec::{AppliedSpec, PolicySpec},
    },
    service::{controller::wire, proto},
};

#[test]
fn the_read_answer_is_the_sources_bytes_beside_the_number_and_the_digest() {
    let (store, generations) = generations();
    let nothing = NotHeld {
        asked: 0,
        held: None,
        standing: 0,
        on_file: None,
    };
    assert_eq!(generations.document(0), Err(nothing));
    assert!(matches!(
        generations.read(0),
        Err(Unanswered::Manager(EnforceRefused::NotHeld(err))) if err == nothing
    ));

    let written = format!("# routed by load\n{LEAST_LOAD}").into_bytes();
    assert_eq!(
        yaml(&generations, written.clone()),
        Ok(ApplyOutcome::Generation(1))
    );
    let (_, Some(digest)) = standing(&store) else {
        panic!("an applied generation has a digest");
    };
    for wanted in [0, 1] {
        let answer = generations.read(wanted).expect("the standing document");
        assert_eq!(answer.generation, 1);
        assert_eq!(answer.digest, digest.to_string());
        assert_eq!(
            answer.document, written,
            "the bytes as the source wrote them"
        );
        assert_eq!(answer.format, "yaml");
        assert_eq!(answer.mode, i32::from(proto::ApplyMode::Enforce));
        assert!(answer.applied_unix_micros > 0);
        assert!(answer.acks.is_empty());
    }

    let older = generations.document(2).expect_err("no generation 2");
    assert_eq!(
        older.to_string(),
        "no document is held for generation 2: the spec source's document is generation 1, generation 1 stands, and the standing generation's document alone is retained"
    );
    assert!(matches!(
        generations.read(2),
        Err(Unanswered::Manager(EnforceRefused::NotHeld(err))) if err == older
    ));

    let mut preset = PolicySpec::preset("random").expect("a preset");
    preset.generation = 7;
    store
        .apply(AppliedSpec::validate(&preset).expect("a preset validates"))
        .expect("above the standing one");
    let behind = NotHeld {
        asked: 7,
        held: Some(1),
        standing: 7,
        on_file: None,
    };
    assert_eq!(generations.document(0), Err(behind));
}

#[test]
fn the_status_names_the_standing_generation() {
    let (_store, sourceless) = generations();
    assert_eq!(sourceless.status(), None);

    let (_store, file) = generations();
    yaml(&file, LEAST_LOAD).expect("it runs");
    let status = file.status().map(wire::spec_status).expect("a source");
    assert!(status.applied_unix_micros > 0, "{status:?}");
    assert_eq!(
        status,
        proto::SpecStatus {
            generation: 1,
            digest: file.standing().1.expect("a digest").to_string(),
            applied_unix_micros: status.applied_unix_micros,
            mode: proto::ApplyMode::Enforce.into(),
            retained: Vec::new(),
            source: "file".to_owned(),
        }
    );
}

#[test]
fn the_status_tells_no_time_of_a_document_its_door_does_not_hold() {
    let (store, first) = generations();
    yaml(&first, LEAST_LOAD).expect("it runs");
    let second = Generations::new(Arc::clone(&store), stock());
    yaml(&second, RANDOM).expect("it runs");
    let (generation, digest) = first.standing();
    assert_eq!(generation, 2);
    assert_eq!(
        first.status().map(wire::spec_status),
        Some(proto::SpecStatus {
            generation,
            digest: digest.expect("a digest").to_string(),
            source: "file".to_owned(),
            ..proto::SpecStatus::default()
        })
    );
    let told = second.status().map(wire::spec_status).expect("a source");
    assert_eq!(told.mode, i32::from(proto::ApplyMode::Enforce));
    assert!(told.applied_unix_micros > 0, "{told:?}");
}
