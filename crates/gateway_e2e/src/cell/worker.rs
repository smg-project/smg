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
        ensure!(
            self.role != Some(None),
            "the worker `{name}`: `role` is null: write `single`, `prefill`, `decode` or `encode`, or leave the key out"
        );
        let unsupported = first_written([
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
        if let Some(word) = first_named(&self.args, ["--worker-type"]) {
            bail!(
                "the worker `{name}` names in its `args` `{word}`: write `workers[].role` instead"
            );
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

    /// The part of a request the worker serves. Unwritten, `single`.
    pub(crate) fn role(&self) -> Role {
        self.role.flatten().unwrap_or(Role::Single)
    }

    /// Whether the worker serves a disaggregated role (`prefill`, `decode` or `encode`).
    pub(crate) fn is_disaggregated(&self) -> bool {
        self.role() != Role::Single
    }

    /// Whether the worker opens a bootstrap port for KV or embedding handoff.
    pub(crate) fn needs_bootstrap_port(&self) -> bool {
        matches!(self.role(), Role::Prefill | Role::Encode)
    }
}

/// Checks worker roles across the cell: no mixing `single` with disaggregated
/// roles, `wire: grpc` for `encode`, at least one starting worker per required
/// role, and no disaggregated roles under `controller` yet.
pub(super) fn check_roles(workers: &[Worker], has_controller: bool) -> Result<()> {
    if !workers.iter().any(Worker::is_disaggregated) {
        return Ok(());
    }
    ensure!(
        !workers.iter().any(|worker| worker.role() == Role::Single),
        "`workers` mixes `single` with `prefill`, `decode` or `encode` roles"
    );
    let has_encode = workers.iter().any(|worker| worker.role() == Role::Encode);
    if has_encode {
        ensure!(
            workers
                .iter()
                .filter(|worker| worker.role() == Role::Encode)
                .all(Worker::speaks_grpc),
            "`encode` workers require `wire: grpc`"
        );
    }
    let has_prefill = workers.iter().any(|worker| worker.role() == Role::Prefill);
    let has_decode = workers.iter().any(|worker| worker.role() == Role::Decode);
    ensure!(
        has_prefill && has_decode,
        "disaggregated `workers` must include at least one `prefill` and at least one `decode` worker"
    );
    let prefill_at_start = workers
        .iter()
        .any(|worker| worker.role() == Role::Prefill && !worker.starts_later());
    let decode_at_start = workers
        .iter()
        .any(|worker| worker.role() == Role::Decode && !worker.starts_later());
    ensure!(
        prefill_at_start && decode_at_start,
        "disaggregated `workers` must start with at least one `prefill` and at least one `decode` worker"
    );
    if has_encode {
        let encode_at_start = workers
            .iter()
            .any(|worker| worker.role() == Role::Encode && !worker.starts_later());
        ensure!(
            encode_at_start,
            "disaggregated `workers` with `encode` must start with at least one `encode` worker"
        );
    }
    if has_controller {
        return Err(not_supported_yet("worker roles under `controller`"));
    }
    Ok(())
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

impl Role {
    /// The gateway and mock-worker word for this role.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Single => "regular",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
        }
    }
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
