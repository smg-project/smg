//! What the gateway lends the Grand Central engine: the hash ring, the lent trees, and the host
//! of the workers' policy labels.

use openai_protocol::UNKNOWN_MODEL_ID;

pub mod hash_ring;
pub(crate) mod kept_rings;
pub(crate) mod labels;
pub(crate) mod lent_trees;

#[inline]
pub(crate) fn normalize_model_key(model_id: &str) -> &str {
    if model_id.is_empty() {
        UNKNOWN_MODEL_ID
    } else {
        model_id
    }
}
