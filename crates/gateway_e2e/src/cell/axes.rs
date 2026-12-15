//! The axes a cell may be run over, and the cases a cell names by their
//! values.

use serde::Deserialize;

use super::Wire;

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

/// Cases the cell is not run in: those with every value named.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotUnder {
    pub mode: Option<Mode>,
    pub wire: Option<Wire>,
    pub gateways: Option<u32>,
    /// Why the cell does not mean the same in those cases.
    pub why: String,
}
