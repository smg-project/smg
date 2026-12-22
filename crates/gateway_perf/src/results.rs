//! A cell run's results, as `results.json` holds them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// One side of `results.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SideResults {
    pub binary: String,
    pub runs: Vec<BTreeMap<String, f64>>,
    pub seconds: Vec<f64>,
}

/// `results.json`: the shape `scripts/bench_gate.py compare` reads. Per side one run per
/// repeat, each run a map of `<path>/<metric>` to its per-request value; `unit` is ""
/// (the ids carry their units) where a criterion file has none (nanoseconds).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Results {
    pub base: SideResults,
    pub bench_args: Vec<String>,
    pub filter: Option<String>,
    pub note: String,
    pub order: Vec<String>,
    pub pr: SideResults,
    pub repeats: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl Results {
    pub fn side(&self, side: &str) -> &SideResults {
        if side == "base" {
            &self.base
        } else {
            &self.pr
        }
    }
}
