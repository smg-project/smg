use std::collections::BTreeSet;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;

use super::{
    expectations::COUNT_WORDS, first_named, first_written, not_supported_yet, HarnessFlag, Step,
    REQUEST_NUMBER,
};
use crate::{
    invariants::rate_limit::flag_value,
    written::{key_written, Written},
};

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    pub name: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default, deserialize_with = "key_written")]
    pub wire: Written<Wire>,
    #[serde(default, deserialize_with = "key_written")]
    pub tokenizer: Written<TokenizerSource>,
    #[serde(default, deserialize_with = "key_written")]
    pub role: Written<Role>,
    #[serde(default, deserialize_with = "key_written")]
    pub ranks: Written<u32>,
    #[serde(default, deserialize_with = "key_written")]
    pub provider: Written<Provider>,
    #[serde(default, deserialize_with = "key_written")]
    pub joins: Written<Joins>,
}

impl Worker {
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
        ensure!(
            self.tokenizer != Some(None),
            "the worker `{name}`: `tokenizer` is null: write `local` or `remote`, or leave the key out"
        );
        ensure!(
            self.speaks_grpc() || !self.remote_tokenizer(),
            "the worker `{name}`: `tokenizer: remote` requires `wire: grpc`"
        );
        ensure!(
            !self.remote_tokenizer() || flag_value(&self.args, "--grpc-wire") != Some("trtllm"),
            "the worker `{name}`: `tokenizer: remote` is not served on `--grpc-wire trtllm`: \
             that wire states no tokenizer path"
        );
        ensure!(
            self.provider != Some(None),
            "the worker `{name}`: `provider` is null: write `openai`, or leave the key out"
        );
        let provider = self.is_provider();
        let unsupported = first_written([
            (self.ranks.is_some(), "`workers[].ranks`"),
            (
                provider && !self.starts_later(),
                "`workers[].provider` without `joins: later`",
            ),
            (
                provider && (self.speaks_grpc() || self.is_disaggregated()),
                "`workers[].provider` with `wire: grpc` or a `role`",
            ),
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
        if self.speaks_grpc() {
            if let Some(word) = first_named(
                &self.args,
                [
                    "--tokenizer",
                    "--advertised-tokenizer-path",
                    "--tokenizer-bundle",
                ],
            ) {
                bail!(
                    "the worker `{name}` names in its `args` `{word}`: the harness sets the \
                     tokenizer for a cell with a gRPC worker"
                );
            }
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

    pub(crate) fn speaks_grpc(&self) -> bool {
        self.wire == Some(Some(Wire::Grpc))
    }

    pub(crate) fn remote_tokenizer(&self) -> bool {
        self.tokenizer.flatten() == Some(TokenizerSource::Remote)
    }

    pub(crate) fn is_provider(&self) -> bool {
        self.provider.flatten().is_some()
    }

    pub(crate) fn starts_later(&self) -> bool {
        self.joins.flatten() == Some(Joins::Later)
    }

    pub(crate) fn role(&self) -> Role {
        self.role.flatten().unwrap_or(Role::Single)
    }

    pub(crate) fn is_disaggregated(&self) -> bool {
        self.role() != Role::Single
    }

    pub(crate) fn needs_bootstrap_port(&self) -> bool {
        matches!(self.role(), Role::Prefill | Role::Encode)
    }

    pub(crate) fn mock_flag_value(&self, flag: &str) -> Option<&str> {
        let mut found = None;
        let mut iter = self.args.iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--zmq-lockstep" => {}
                "-h" | "--help" => return None,
                other => {
                    let value = iter.next().map(String::as_str);
                    if other == flag {
                        found = value;
                    }
                }
            }
        }
        found
    }

    pub(crate) fn is_realistic(&self) -> bool {
        self.mock_flag_value("--engine") == Some("realistic")
    }

    pub(crate) fn non_tokenspeed_wire(&self) -> bool {
        let (mut wire, mut args) = (None, self.args.iter());
        while let Some(arg) = args.next() {
            if arg == "--grpc-wire" {
                wire = args.next().map(String::as_str);
            } else if let Some(v) = arg.strip_prefix("--grpc-wire=") {
                wire = Some(v);
            }
        }
        wire.is_some_and(|w| w != "tokenspeed")
    }
}

pub(super) fn check_roles(workers: &[Worker]) -> Result<()> {
    if !workers.iter().any(Worker::is_disaggregated) {
        return Ok(());
    }
    ensure!(
        !workers.iter().any(|worker| worker.role() == Role::Single),
        "`workers` mixes `single` with `prefill`, `decode` or `encode` roles"
    );
    ensure!(
        workers
            .iter()
            .all(|w| w.role() != Role::Encode || w.speaks_grpc()),
        "`encode` workers require `wire: grpc`"
    );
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
    ensure!(
        !workers.iter().any(|w| w.role() == Role::Encode)
            || workers
                .iter()
                .any(|w| w.role() == Role::Encode && !w.starts_later()),
        "disaggregated `workers` with `encode` must start with at least one `encode` worker"
    );
    Ok(())
}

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
    ])
    .or_else(|| {
        let pair = workers.iter().any(Worker::is_disaggregated);
        sends()
            .filter(|send| send.open)
            .find_map(|s| unsupported_open_body(s.path.as_deref(), s.body.as_ref()?, pair))
    })
}

fn unsupported_open_body(path: Option<&str>, body: &Value, pair: bool) -> Option<&'static str> {
    if !body.is_object() {
        return Some("an open send of a non-object `body` to a gateway of gRPC workers");
    }
    let route = path.unwrap_or(crate::script::CHAT);
    let route = route.split(['?', '#']).next()?;
    let is_id = |x: &Value| x.as_u64().is_some_and(|n| n <= u64::from(u32::MAX));
    let is_ids =
        |v: &Value| matches!(v, Value::Array(xs) if !xs.is_empty() && xs.iter().all(is_id));
    let (ok, err) = match route {
        "/v1/chat/completions" => (
            body["messages"].as_array().is_some_and(|m| !m.is_empty()),
            "an open send of a `body` without `messages` to a gateway of gRPC workers",
        ),
        "/v1/completions" => (
            body["prompt"].is_string() || is_ids(&body["prompt"]),
            "an open send of a batched or non-single `prompt` to a gateway of gRPC workers",
        ),
        _ => {
            return Some(
                "an open send of a `body` on a route other than `/v1/chat/completions` or `/v1/completions` to a gateway of gRPC workers",
            );
        }
    };
    if !ok {
        return Some(err);
    }
    let bad_n = !body["n"].is_null() && body["n"].as_u64() != Some(1);
    (pair && bad_n).then_some("an open send with `n` other than 1 to disaggregated gRPC workers")
}

pub(crate) fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Wire {
    Http,
    Grpc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TokenizerSource {
    Local,
    Remote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Single,
    Prefill,
    Decode,
    Encode,
}

impl Role {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Single => "regular",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    Openai,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Joins {
    AtStart,
    Later,
}
