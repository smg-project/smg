//! A rejected spec, failed lookup or oversized file leaves the running generation in place.
//! The leader reports each settled rejection once while the state and leadership stay unchanged.
//! See `read_whole` for retries when reading an existing file fails.

use super::*;

/// Applying an edit requires matching file identities and byte digests at least one poll apart.
#[test]
fn a_changed_file_is_read_once_it_stood_still_for_one_poll() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();
    assert_eq!(file.poll(), Look::Same);

    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(file.poll(), Look::Settling);
    assert_eq!(bed.generation(), 1, "not read at the look that saw it move");
    assert_eq!(file.poll(), Look::Read(Ok(ApplyOutcome::Generation(2))));
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
    assert_eq!(file.poll(), Look::Same);

    fs::write(&bed.path, with_line(LEAST_LOAD, 9)).expect("the first write");
    assert_eq!(file.poll(), Look::Settling);
    fs::write(&bed.path, with_line(RANDOM, 11)).expect("the second write");
    assert_eq!(file.poll(), Look::Settling, "it moved since the last look");
    assert_eq!(bed.generation(), 2);
    assert_eq!(file.poll(), Look::Read(Ok(ApplyOutcome::Generation(11))));
    assert_eq!(file.poll(), Look::Same);
}

/// If the file reverts before settling, the same edit must settle again when it returns.
#[cfg(unix)]
#[test]
fn a_state_that_left_is_forgotten() {
    use std::os::unix::fs::symlink;

    let bed = bed(b"");
    let mount = bed.dir.path().join("mount");
    for (version, document) in [("..v1", LEAST_LOAD), ("..v2", RANDOM)] {
        fs::create_dir_all(mount.join(version)).expect("the version's directory");
        fs::write(mount.join(version).join("policy.yaml"), document).expect("the file");
    }
    let turn = |version: &str| {
        let staged = mount.join("..data_tmp");
        symlink(version, &staged).expect("the staged link");
        fs::rename(&staged, mount.join("..data")).expect("the swap");
    };
    turn("..v1");
    symlink("..data/policy.yaml", mount.join("policy.yaml")).expect("the file's link");
    let mut file = SpecFile::start(mount.join("policy.yaml"), Arc::clone(&bed.generations))
        .expect("a valid document");

    turn("..v2");
    assert_eq!(file.poll(), Look::Settling);
    turn("..v1");
    assert_eq!(file.poll(), Look::Same, "as it was last read");
    turn("..v2");
    assert_eq!(file.poll(), Look::Settling, "it waits its poll again");
    assert_eq!(bed.generation(), 1);
    assert_eq!(file.poll(), Look::Read(Ok(ApplyOutcome::Generation(2))));
}

/// A ConfigMap swaps `..data` by rename, changing the target even if size and timestamps match.
#[cfg(unix)]
#[test]
fn a_swapped_link_is_the_next_generation() {
    use std::os::unix::fs::symlink;

    let bed = bed(b"");
    let mount = bed.dir.path().join("mount");
    fs::create_dir(&mount).expect("the mount");
    let publish = |version: &str, document: &str| {
        fs::create_dir(mount.join(version)).expect("the version's directory");
        fs::write(mount.join(version).join("policy.yaml"), document).expect("the file");
        symlink(version, mount.join("..data_tmp")).expect("the staged link");
        fs::rename(mount.join("..data_tmp"), mount.join("..data")).expect("the swap");
    };
    publish("..version_1", LEAST_LOAD);
    symlink("..data/policy.yaml", mount.join("policy.yaml")).expect("the file's link");

    let mut file = SpecFile::start(mount.join("policy.yaml"), Arc::clone(&bed.generations))
        .expect("a valid document");
    assert_eq!(bed.generation(), 1);
    assert_eq!(file.poll(), Look::Same);

    publish("..version_2", RANDOM);
    fs::remove_dir_all(mount.join("..version_1")).expect("the old version goes");
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(bed.answered().2, RANDOM.as_bytes());
    assert_eq!(file.poll(), Look::Same);
}

#[test]
fn a_rejected_state_is_one_event_however_long_it_stands() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();

    replace(
        &bed.path,
        LEAST_LOAD.replace("[healthy]", "[nowhere]").as_bytes(),
    );
    assert!(matches!(
        settle(&mut file),
        Err(SpecRejected::Invalid(SpecError::UnknownFilter { .. }))
    ));
    for _ in 0..10 {
        assert_eq!(file.poll(), Look::Same);
    }
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());

    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(bed.rejected(), 1);
}

/// A file already over the limit at lookup is rejected by size before reading its contents.
#[test]
fn a_file_that_is_gone_or_over_the_bound_is_a_rejected_state() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();

    fs::remove_file(&bed.path).expect("the file goes");
    assert!(matches!(
        settle(&mut file),
        Err(SpecRejected::Unreadable(_))
    ));
    assert_eq!(file.poll(), Look::Same);
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));

    let over = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits") + 5;
    fs::write(&bed.path, vec![b'#'; over]).expect("the file");
    assert_eq!(
        settle(&mut file),
        Err(SpecRejected::TooLarge(MAX_DOCUMENT_BYTES + 5))
    );
    assert_eq!(file.poll(), Look::Same);
    assert_eq!((bed.rejected(), bed.generation()), (2, 1));

    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(2)));
    assert_eq!(bed.rejected(), 2);
}

/// Reload checks `kind` even at the same digest and bounds YAML alias expansion as startup does.
#[test]
fn a_file_the_door_refuses_is_a_rejected_state_though_its_digest_stands() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();

    replace(
        &bed.path,
        format!("kind: PolicySpec\n{LEAST_LOAD}").as_bytes(),
    );
    assert_eq!(
        settle(&mut file),
        Err(SpecRejected::Invalid(SpecError::Kind(
            "PolicySpec".to_owned()
        )))
    );
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));

    replace(&bed.path, long_text_under_aliases(8_192, 2_048).as_bytes());
    match settle(&mut file) {
        Err(SpecRejected::Unparsed { format: "yaml", .. }) => {}
        other => panic!("the look read it as {other:?}"),
    }
    assert_eq!(file.poll(), Look::Same);
    assert_eq!((bed.rejected(), bed.generation()), (2, 1));
    assert_eq!(bed.answered().2, LEAST_LOAD.as_bytes());
}

#[test]
fn a_file_whose_document_faults_is_a_rejected_state() {
    let bed = bed_validating(LEAST_LOAD.as_bytes(), faulting);
    let mut file = bed.start();

    replace(&bed.path, RANDOM.as_bytes());
    assert_eq!(
        settle(&mut file),
        Err(SpecRejected::Faulted("a fault of the validator".to_owned()))
    );
    assert_eq!(file.poll(), Look::Same);
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));

    replace(&bed.path, &with_line(LEAST_LOAD, 3));
    assert_eq!(settle(&mut file), Ok(ApplyOutcome::Generation(3)));
    assert_eq!(bed.rejected(), 1);
}

/// The leader reports only the fifth consecutive unsettled poll. A settled poll resets the count.
#[test]
fn a_file_that_never_rests_is_told_once() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();
    let mut writes = 0;
    let mut restless = |file: &mut SpecFile| {
        file.poll_looking(|path| {
            writes += 1;
            let grown = format!("{RANDOM}#{}\n", "x".repeat(writes));
            fs::write(path, grown).expect("the file");
            look(path)
        })
    };

    for _ in 1..RESTLESS_LOOKS {
        assert_eq!(restless(&mut file), Look::Settling);
    }
    assert_eq!(restless(&mut file), Look::Restless);
    for _ in 0..100 {
        assert_eq!(restless(&mut file), Look::Settling);
    }
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));

    assert_eq!(file.poll(), Look::Read(Ok(ApplyOutcome::Generation(2))));
    assert_eq!(file.poll(), Look::Same);
    for _ in 1..RESTLESS_LOOKS {
        assert_eq!(restless(&mut file), Look::Settling);
    }
    assert_eq!(restless(&mut file), Look::Restless);
    assert_eq!((bed.rejected(), bed.generation()), (2, 2));
}

#[test]
fn a_look_that_finds_the_file_as_last_read_ends_the_restless_count() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();
    // A look that finds another state each time, no file behind it.
    let mut moves = 0;
    let mut moved = |file: &mut SpecFile| {
        file.poll_looking(|_| {
            moves += 1;
            Seen::Unreadable(format!("moved {moves}"))
        })
    };

    for _ in 0..4 {
        assert_eq!(moved(&mut file), Look::Settling);
    }
    assert_eq!(file.poll(), Look::Same);
    for _ in 0..4 {
        assert_eq!(moved(&mut file), Look::Settling, "the run began again");
    }
    assert_eq!(moved(&mut file), Look::Restless, "the fifth look in a row");
    assert_eq!((bed.rejected(), bed.generation()), (1, 1));
}

#[test]
fn a_read_ends_the_restless_count() {
    let bed = bed(LEAST_LOAD.as_bytes());
    let mut file = bed.start();
    let mut writes = 0;
    let mut restless = |file: &mut SpecFile| {
        file.poll_looking(|path| {
            writes += 1;
            let grown = format!("{RANDOM}#{}\n", "x".repeat(writes));
            fs::write(path, grown).expect("the file");
            look(path)
        })
    };

    for _ in 1..RESTLESS_LOOKS {
        assert_eq!(restless(&mut file), Look::Settling);
    }
    assert_eq!(file.poll(), Look::Read(Ok(ApplyOutcome::Generation(2))));
    for _ in 1..RESTLESS_LOOKS {
        assert_eq!(restless(&mut file), Look::Settling, "the run began again");
    }
    assert_eq!(
        restless(&mut file),
        Look::Restless,
        "the fifth look in a row"
    );
    assert_eq!((bed.rejected(), bed.generation()), (1, 2));
}
