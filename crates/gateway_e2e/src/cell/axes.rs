use serde::Deserialize;

use super::Wire;
use crate::written::{key_written, Written};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AxisValues {
    pub mode: Option<Mode>,
    pub wire: Option<Wire>,
    pub gateways: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    InProcess,
    Controller,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotUnder {
    #[serde(default, deserialize_with = "key_written")]
    pub file: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    pub mode: Written<Mode>,
    #[serde(default, deserialize_with = "key_written")]
    pub wire: Written<Wire>,
    #[serde(default, deserialize_with = "key_written")]
    pub gateways: Written<u32>,
    #[serde(default, deserialize_with = "key_written")]
    pub why: Written<String>,
}

impl NotUnder {
    pub(super) fn has_axes(&self) -> bool {
        self.mode.is_some() || self.wire.is_some() || self.gateways.is_some()
    }
}
