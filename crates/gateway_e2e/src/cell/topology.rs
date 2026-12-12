//! The processes a cell states: its gateway, its controller and its mock
//! workers.

use serde::Deserialize;

use super::first_written;
use crate::written::{key_written, Written};

/// The gateway's own settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gateway {
    /// Words added to the gateway's command line, behind the harness's own.
    #[serde(default)]
    pub args: Vec<String>,
}

/// The controller the gateways ask for each decision.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controller {
    /// The replicas' names, the first one leading at the start.
    pub replicas: Vec<String>,
    /// Whether the standbys copy the leader's state. Unwritten, they do.
    pub copies: Option<bool>,
    /// The replica the gateways dial. Unwritten, the last one.
    pub dial: Option<String>,
}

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
    /// The wire the worker speaks.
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
    /// The first word the worker writes that the harness does not run.
    pub(super) fn unsupported(&self) -> Option<&'static str> {
        first_written([
            (self.wire.is_some(), "`workers[].wire`"),
            (self.role.is_some(), "`workers[].role`"),
            (self.ranks.is_some(), "`workers[].ranks`"),
            (self.provider.is_some(), "`workers[].provider`"),
            (self.joins.is_some(), "`workers[].joins`"),
        ])
    }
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
