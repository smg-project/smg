use super::{enforce, followed, generations, sent, stored};
use crate::document::operator::{
    test_support::{standing, with_line, LEAST_LOAD, RANDOM},
    Format,
};

#[test]
fn a_file_is_held_to_the_base_of_the_audit_its_replica_follows() {
    let (_dir, _, leader) = stored();
    enforce(&leader, LEAST_LOAD).expect("the base document");
    let audited = leader
        .audit("", RANDOM.into(), Format::Yaml)
        .expect("no guard")
        .ran;
    assert_eq!(audited.map(|ran| ran.0), Ok(2));
    let told = sent(&leader);
    let written = format!("{LEAST_LOAD}bindings:\n  - profile: default\n");
    let files: [(Vec<u8>, bool, &str); 6] = [
        (LEAST_LOAD.into(), true, "the base, under no line"),
        (
            written.into(),
            true,
            "the base, its one binding written out",
        ),
        (
            with_line(LEAST_LOAD, 1),
            true,
            "the base, under a lower number",
        ),
        (
            with_line(LEAST_LOAD, 2),
            false,
            "the base, under the audit's own",
        ),
        (
            with_line(LEAST_LOAD, 9),
            false,
            "the base, under a higher number",
        ),
        (RANDOM.into(), false, "another document"),
    ];
    for (file, stood, what) in files {
        let (store, door) = generations();
        door.defer(file.clone(), Format::Yaml)
            .expect("a file that runs");
        assert!(!door.source_stood(), "passed, never applied: {what}");
        followed(&door, &told).expect("above no generation");
        assert_eq!(door.source_stood(), stood, "at the entry: {what}");
        assert_eq!(standing(&store).0, 2);
        assert!(door.status().expect("a source").audit, "a standby says it");

        let (store, door) = generations();
        followed(&door, &told).expect("above no generation");
        door.shown(None, Format::Yaml);
        assert!(!door.source_stood(), "a file no look could read");
        let before = (door.status(), door.apply_counts());
        door.shown(Some(file.as_slice()), Format::Yaml);
        assert_eq!(door.source_stood(), stood, "at a showing: {what}");
        assert_eq!((door.status(), door.apply_counts()), before, "{what}");
        assert_eq!(standing(&store).0, 2, "a hand applies nothing");
    }
}
