use std::collections::BTreeSet;

use super::{applied, stored};
use crate::{
    document::operator::{
        test_support::{needs_rows, standing, LEAST_LOAD},
        Format,
    },
    service::{
        controller::{
            spec_store::tests::{name_of, names},
            wire,
        },
        proto,
    },
};

#[test]
fn an_enforce_is_persisted_and_runs_as_the_next_generation() {
    let (dir, store, generations) = stored();
    assert!(generations.writable() && generations.bound());
    assert_eq!(standing(&store), (0, None));

    let first = generations
        .enforce("", LEAST_LOAD.into(), Format::Yaml)
        .expect("no guard");
    let (number, digest) = first.ran.expect("it runs");
    assert_eq!((number, first.standing), (1, (0, None)));
    assert_eq!(standing(&store), (1, Some(digest)));
    assert_eq!(names(dir.path()), BTreeSet::from([name_of(1, "yaml")]));
    let on_file = std::fs::read(dir.path().join(name_of(1, "yaml"))).expect("the file");
    assert_eq!(on_file, LEAST_LOAD.as_bytes());
    let read = generations.document(0).expect("the standing document");
    assert_eq!(
        (read.generation, read.document.as_slice()),
        (1, LEAST_LOAD.as_bytes())
    );
    let needs = first.needs.map(wire::needs_diff).expect("the diff");
    assert_eq!(needs.before, Some(proto::NeedsSummary::default()));
    let runs = wire::needs_summary(needs_rows(store.snapshot().spec().engine()));
    assert_eq!(needs.after, Some(runs));

    let json = r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}}}"#;
    let second = generations
        .enforce("", json.into(), Format::Json)
        .expect("no guard");
    assert_eq!(second.ran.map(|(number, _)| number), Ok(2));
    let both = BTreeSet::from([name_of(1, "yaml"), name_of(2, "json")]);
    assert_eq!(names(dir.path()), both);
    assert_eq!(generations.apply_counts(), applied(2, 0));
}
