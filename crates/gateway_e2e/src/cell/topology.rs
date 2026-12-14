//! The gateway and controller a cell declares.

use serde::Deserialize;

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
