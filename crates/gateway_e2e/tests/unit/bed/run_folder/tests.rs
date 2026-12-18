use super::*;
use crate::{bed::tests::not_made_by_a_run, cell::SPEC_FILE};

/// An empty folder that stands is taken as a run folder, and given the
/// marker before anything else is written there.
#[test]
fn an_empty_folder_is_taken_and_given_the_marker() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("empty");
    fs::create_dir(&dir).unwrap();
    own_run_folder(&dir).unwrap();
    let marker = dir.join(RUN_MARKER);
    assert!(marker.is_file() && !marker.is_symlink());
    assert_eq!(fs::read_to_string(&marker).unwrap(), RUN_MARKER_TEXT);
    // The marker makes the folder the harness's own from then on.
    fs::write(dir.join("worker-only.log"), "").unwrap();
    own_run_folder(&dir).unwrap();
}

/// A marker that is not the whole text a run writes is no marker: an
/// earlier run that failed while writing it did not make the folder its
/// own.
#[test]
fn a_marker_that_is_not_whole_makes_no_run_folder() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("cut");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join(RUN_MARKER), &RUN_MARKER_TEXT[..4]).unwrap();
    fs::write(dir.join(SPEC_FILE), "the user's own\n").unwrap();
    let refused = format!("{:#}", own_run_folder(&dir).unwrap_err());
    assert_eq!(refused, not_made_by_a_run(&dir));
}
