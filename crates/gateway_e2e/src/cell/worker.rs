//! A cell's mock worker: its words in the cell file, and their check.

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Result};
use serde::Deserialize;

use super::REQUEST_NUMBER;

/// One mock worker: a process of its own that speaks HTTP to the gateway.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    /// The cell's own name of the worker: small letters, digits and dashes.
    pub name: String,
    /// Words added to the mock worker's command line, behind the harness's
    /// own: how this worker behaves.
    #[serde(default)]
    pub args: Vec<String>,
}

impl Worker {
    /// Checks the worker's name and words, and adds its name to `workers`,
    /// the names of the workers checked before it.
    pub(super) fn check<'a>(&'a self, workers: &mut BTreeSet<&'a str>) -> Result<()> {
        let name = self.name.as_str();
        ensure!(
            is_plain_name(name),
            "the worker name `{name}` is not small letters, digits and dashes"
        );
        ensure!(
            name != REQUEST_NUMBER,
            "the worker name `{REQUEST_NUMBER}` is the placeholder of a request's number"
        );
        ensure!(workers.insert(name), "two workers are named `{name}`");
        // The worker's address, ports and listeners are the harness's:
        // every flag that moves or opens one ends in one of these.
        let listener = |word: &&String| {
            word.starts_with("--")
                && (*word == "--host" || word.ends_with("-port") || word.ends_with("-count"))
        };
        if let Some(word) = self.args.iter().find(listener) {
            bail!("the worker `{name}` names in its `args` `{word}`: its address, ports and listeners are the harness's");
        }
        Ok(())
    }
}

/// Small letters, digits and dashes, and at least one of them.
fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}
