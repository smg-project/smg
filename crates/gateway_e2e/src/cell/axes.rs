//! The axes a cell may be run over, and the cases a cell names by their
//! values.

use serde::Deserialize;

use super::Wire;
use crate::written::{key_written, Written};

/// Values of the axes: a case is the cell run under one value of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AxisValues {
    pub mode: Option<Mode>,
    pub wire: Option<Wire>,
    /// How many gateways.
    pub gateways: Option<u32>,
}

/// Where the decisions are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// In each gateway.
    InProcess,
    /// In a controller the gateways ask.
    Controller,
}

/// A neighbouring spec the cell must fail under, or an axis case the cell is
/// not run in (not supported yet).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotUnder {
    /// A plain file name in the cell's folder holding a neighbouring spec
    /// under which the cell's expectations must fail.
    #[serde(default, deserialize_with = "key_written")]
    pub file: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    pub mode: Written<Mode>,
    #[serde(default, deserialize_with = "key_written")]
    pub wire: Written<Wire>,
    #[serde(default, deserialize_with = "key_written")]
    pub gateways: Written<u32>,
    /// Why the cell must fail under that spec, or does not mean the same in
    /// those cases.
    #[serde(default, deserialize_with = "key_written")]
    pub why: Written<String>,
}

impl NotUnder {
    pub(super) fn has_axes(&self) -> bool {
        self.mode.is_some() || self.wire.is_some() || self.gateways.is_some()
    }
}
