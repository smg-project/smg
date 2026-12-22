use serde::{Deserialize, Serialize};

/// Gossiped as positional bincode: keep the field order, and give a new field a legacy layout in
/// the gateway's `worker_sync` adapter. `Eq`/`Hash` are omitted because `load: f64` can be NaN.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct WorkerState {
    pub worker_id: String,
    pub model_id: String,
    pub url: String,
    pub health: bool,
    pub load: f64,
    pub version: u64,
    /// Opaque JSON-serialized `WorkerSpec` from the gateway (JSON because its serde-skip attributes
    /// don't round-trip positional formats); empty on old nodes.
    #[serde(default)]
    pub spec: Vec<u8>,
    #[serde(default)]
    pub owner: String,
}
