//! A cell's mock worker: its words in the cell file, and their check.

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use super::{
    expectations::COUNT_WORDS, first_named, first_written, not_supported_yet, HarnessFlag, Step,
    REQUEST_NUMBER,
};
use crate::written::{key_written, Written};

/// One mock worker: a process of its own that speaks HTTP or gRPC to the
/// gateway.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    /// The cell's own name of the worker: small letters, digits and dashes.
    pub name: String,
    /// Words added to the mock worker's command line, behind the harness's
    /// own: how this worker behaves.
    #[serde(default)]
    pub args: Vec<String>,
    /// The wire the worker speaks. Unwritten, HTTP.
    #[serde(default, deserialize_with = "key_written")]
    pub wire: Written<Wire>,
    /// The part of a request the worker serves. Unwritten, the whole.
    #[serde(default, deserialize_with = "key_written")]
    pub role: Written<Role>,
    /// The worker's data-parallel ranks. Unwritten, one.
    #[serde(default, deserialize_with = "key_written")]
    pub ranks: Written<u32>,
    /// The external provider the worker is registered as.
    #[serde(default, deserialize_with = "key_written")]
    pub provider: Written<Provider>,
    /// When the worker starts. Unwritten, with the bed.
    #[serde(default, deserialize_with = "key_written")]
    pub joins: Written<Joins>,
}

impl Worker {
    /// Checks the worker's name and words, these against the flags `harness`
    /// sets, and adds its name to `workers`, the names checked before it.
    pub(super) fn check<'a>(
        &'a self,
        workers: &mut BTreeSet<&'a str>,
        harness: impl Iterator<Item = HarnessFlag>,
    ) -> Result<()> {
        let name = self.name.as_str();
        ensure!(
            is_plain_name(name),
            "the worker name `{name}` is not small letters, digits and dashes"
        );
        ensure!(
            name != REQUEST_NUMBER,
            "the worker name `{REQUEST_NUMBER}` is the placeholder of a request's number"
        );
        ensure!(
            !COUNT_WORDS.contains(&name),
            "the worker name `{name}` is a word of the format"
        );
        ensure!(
            self.joins != Some(None),
            "the worker `{name}`: `joins` is null: write `at-start` or `later`, or leave the key out"
        );
        let unsupported = first_written([
            (self.role.is_some(), "`workers[].role`"),
            (self.ranks.is_some(), "`workers[].ranks`"),
            (self.provider.is_some(), "`workers[].provider`"),
        ]);
        if let Some(word) = unsupported {
            return Err(not_supported_yet(word)).with_context(|| format!("the worker `{name}`"));
        }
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
        for flag in harness {
            let words = flag.worker_words().iter().copied();
            if let Some(word) = first_named(&self.args, words) {
                bail!(
                    "the worker `{name}` names in its `args` `{word}`: the harness sets {}",
                    flag.sets()
                );
            }
        }
        Ok(())
    }

    /// Whether the worker speaks gRPC to the gateway.
    pub(crate) fn speaks_grpc(&self) -> bool {
        self.wire == Some(Some(Wire::Grpc))
    }

    /// Whether the worker starts at a `join` step rather than with the bed.
    pub(crate) fn starts_later(&self) -> bool {
        self.joins.flatten() == Some(Joins::Later)
    }
}

/// What a cell with a gRPC worker asks that the bed cannot run yet: the
/// gateway serves one wire, the harness sends HTTP alone, and a gRPC gateway
/// splits a batch into a worker request each, which an open send's wait counts.
pub(super) fn unsupported_over_grpc(workers: &[Worker], script: &[Step]) -> Option<&'static str> {
    if !workers.iter().any(Worker::speaks_grpc) {
        return None;
    }
    let sends = || {
        script.iter().filter_map(|step| match step {
            Step::Send(send) => Some(send),
            _ => None,
        })
    };
    first_written([
        (
            !workers.iter().all(Worker::speaks_grpc),
            "workers of two wires",
        ),
        (
            sends().any(|send| send.to.is_some()),
            "a send `to` a gRPC worker",
        ),
        (
            sends().any(|send| send.open && send.body.is_some()),
            "an open send of a `body` to a gateway of gRPC workers",
        ),
    ])
}

/// Small letters, digits and dashes, and at least one of them.
pub(crate) fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// The wire between the gateway and a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Wire {
    Http,
    Grpc,
}

/// The part of a request a worker serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Single,
    Prefill,
    Decode,
    Encode,
}

/// An external provider's API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    /// OpenAI's API, which the mock worker's chat route speaks.
    Openai,
}

/// When a worker starts and is registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Joins {
    /// With the bed.
    AtStart,
    /// At a `join` step.
    Later,
}
