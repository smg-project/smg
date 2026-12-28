use std::{fmt::Write as _, io, sync::Arc};
#[cfg(unix)]
use std::{path::Path, process::Command};

use parking_lot::Mutex;

#[cfg(feature = "controller")]
pub(crate) use crate::document::operator::document_manager::{needs_rows, Validate};
use crate::{
    document::spec::{AppliedSpec, Digest, PolicySpec, SpecError},
    stages::StageRegistry,
    store::MemoryStore,
};

/// A document in the form of the design's example: no `generation` line.
pub(crate) const LEAST_LOAD: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [least-load]\n    pick: best\n";
pub(crate) const RANDOM: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

pub(crate) fn with_line(document: &str, line: u64) -> Vec<u8> {
    format!("generation: {line}\n{document}").into_bytes()
}

pub(crate) fn padded(document: &str, len: usize) -> Vec<u8> {
    let mut bytes = document.as_bytes().to_vec();
    assert!(len > bytes.len() + 1, "no room for a comment line");
    bytes.push(b'#');
    bytes.resize(len - 1, b'x');
    bytes.push(b'\n');
    bytes
}

pub(crate) fn long_text_under_aliases(text: usize, aliases: usize) -> String {
    let mut document = String::with_capacity(text + 4 * aliases + 256);
    document.push_str(LEAST_LOAD);
    document.push_str("view:\n  headers: [&h ");
    document.extend(std::iter::repeat_n('x', text));
    for _ in 0..aliases {
        document.push_str(",*h ");
    }
    document.push_str("]\n");
    document
}

pub(crate) fn stock() -> Arc<StageRegistry> {
    Arc::new(StageRegistry::builtin())
}

pub(crate) fn faulting(
    document: &PolicySpec,
    digest: Digest,
    catalog: &StageRegistry,
    denied_headers: &[&str],
) -> Result<AppliedSpec, SpecError> {
    let random = document
        .profiles
        .values()
        .any(|profile| profile.pick == "random".into());
    assert!(!random, "a fault of the validator");
    AppliedSpec::validate_digested(document, digest, catalog, denied_headers)
}

pub(crate) fn standing(store: &MemoryStore) -> (u64, Option<Digest>) {
    let world = store.snapshot();
    (world.spec().generation(), world.spec().digest())
}

pub(crate) fn bound_to(n: u64) -> String {
    format!("{LEAST_LOAD}bindings:\n  - match: {{ model: \"model-{n}\" }}\n    profile: default\n")
}

/// The program makes the pipe because the linked system-call crate has no call for one on every
/// system it builds on.
#[cfg(unix)]
pub(crate) fn pipe_at(path: &Path) {
    let made = Command::new("mkfifo")
        .arg(path)
        .status()
        .expect("mkfifo runs");
    assert!(made.success(), "mkfifo: {made}");
}

#[derive(Clone, Default)]
pub(crate) struct Logged(pub(crate) Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) fn document_of(bytes: usize) -> (Vec<u8>, u32) {
    let mut text = format!("{LEAST_LOAD}bindings:\n");
    let mut bindings = 0;
    while text.len() < bytes {
        let _ = write!(
            text,
            "  - match: {{ model: \"tenant-{bindings:06}/model\" }}\n    profile: default\n"
        );
        bindings += 1;
    }
    (text.into_bytes(), bindings)
}
