//! The `fault` step: arms or clears a worker's `/admin/fault/{worker}/fail` hook.

use anyhow::{ensure, Result};
use reqwest::Client;
use serde::Deserialize;

use crate::bed::Bed;

/// Request fault armed on a realistic mock worker via `POST /admin/fault/{worker}/fail`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaultStep {
    pub worker: String,
    pub status: Option<u16>,
    pub count: Option<u32>,
    pub after_tokens: Option<u32>,
    pub finish: Option<String>,
    pub stall_ms: Option<u64>,
}

impl FaultStep {
    pub(crate) fn check(&self, known: &impl Fn(&str) -> Result<()>, realistic: bool) -> Result<()> {
        known(&self.worker)?;
        let (st, fin) = (self.status.unwrap_or(0), self.finish.as_deref());
        let clr = self.status == Some(0) && self.stall_ms.unwrap_or(0) == 0 && fin.is_none();
        ensure!(realistic, "`fault` requires `--engine realistic`");
        ensure!(
            st == 0 || (400..=599).contains(&st),
            "`fault.status` must be 0 or 400..=599"
        );
        ensure!(self.count != Some(0), "`fault.count` must be at least 1");
        ensure!(
            fin.is_none_or(|f| f == "error"),
            "`fault.finish` must be `error`"
        );
        let ok_after = self.after_tokens.is_none() || st != 0 || fin.is_some();
        ensure!(ok_after, "`fault.after_tokens` needs `status` or `finish`");
        let any = self.status.is_some() || self.stall_ms.is_some() || fin.is_some();
        ensure!(any, "`fault` sets no action");
        let ok_clr = !clr || (self.count.is_none() && self.after_tokens.is_none());
        ensure!(ok_clr, "`fault` clear takes no `count` or `after_tokens`");
        Ok(())
    }

    pub(crate) fn query(&self) -> String {
        let p = [
            self.status.map(|v| format!("status={v}")),
            self.count.map(|v| format!("count={v}")),
            self.after_tokens.map(|v| format!("after_tokens={v}")),
            self.finish.as_ref().map(|v| format!("finish={v}")),
            self.stall_ms.map(|v| format!("stall_ms={v}")),
        ];
        p.into_iter().flatten().collect::<Vec<_>>().join("&")
    }
}

/// Arms or clears the step's fault hook on its mock worker.
pub(crate) async fn run(fault: &FaultStep, bed: &Bed, client: &Client) -> Result<()> {
    bed.set_fault(client, bed.worker(&fault.worker)?, &fault.query())
        .await
}

#[cfg(test)]
#[path = "../tests/unit/faults/tests.rs"]
mod tests;
