//! The model list an HTTP worker answers at `/v1/models`, as a registration
//! reads it.

use std::collections::HashMap;

use serde::Deserialize;
use tracing::warn;

/// Public model objects carried through the existing discovery/refresh pipeline.
pub(super) const MODEL_OBJECTS_LABEL: &str = "upstream_model_objects";

/// Bound the public metadata copied into worker labels and per-rank cards.
pub(super) const MAX_MODEL_OBJECTS_BYTES: usize = 64 * 1024;

/// Single entry from `/v1/models`.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "serde_json::Value")]
pub(super) struct ModelsResponseEntry {
    pub owned_by: Option<String>,
    pub id: Option<String>,
    pub root: Option<String>,
    pub max_model_len: Option<usize>,
    pub model_object: serde_json::Value,
}

impl TryFrom<serde_json::Value> for ModelsResponseEntry {
    type Error = serde_json::Error;

    /// Keep original fields until card creation can supply provider-aware defaults.
    fn try_from(raw: serde_json::Value) -> Result<Self, Self::Error> {
        if !raw.is_object() {
            return Err(serde::de::Error::custom("model entry must be an object"));
        }
        #[derive(Deserialize)]
        struct Identity {
            owned_by: Option<String>,
            id: Option<String>,
            root: Option<String>,
            max_model_len: Option<usize>,
        }
        let identity: Identity = serde_json::from_value(raw.clone())?;
        if identity.id.is_none()
            && identity.owned_by.is_none()
            && identity.root.is_none()
            && identity.max_model_len.is_none()
        {
            return Err(serde::de::Error::custom(
                "model entry has no identity fields",
            ));
        }
        Ok(Self {
            owned_by: identity.owned_by,
            id: identity.id,
            root: identity.root,
            max_model_len: identity.max_model_len,
            model_object: raw,
        })
    }
}

/// `/v1/models` response wrapper.
#[derive(Debug, Clone, Deserialize)]
pub(super) struct ModelsResponse {
    #[serde(deserialize_with = "ModelsResponse::deserialize_entries")]
    pub data: Vec<ModelsResponseEntry>,
}

impl ModelsResponse {
    /// A malformed sibling must not discard valid public model objects. Keep
    /// their order, but fail a wholly malformed nonempty catalog so a strict
    /// refresh cannot mistake a failed read for an empty catalog.
    fn deserialize_entries<'de, D>(deserializer: D) -> Result<Vec<ModelsResponseEntry>, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Vec::<serde_json::Value>::deserialize(deserializer)?;
        let was_empty = raw.is_empty();
        let entries: Vec<_> = raw
            .into_iter()
            .filter_map(|entry| ModelsResponseEntry::try_from(entry).ok())
            .collect();
        if !was_empty && entries.is_empty() {
            return Err(serde::de::Error::custom(
                "model catalog has no valid entries",
            ));
        }
        Ok(entries)
    }

    /// Cache a bounded catalog, keeping the first occurrence of each model ID.
    /// Oversized metadata is omitted; identity and context discovery still proceed.
    pub(super) fn record_model_objects(&self, labels: &mut HashMap<String, String>) {
        labels.remove(MODEL_OBJECTS_LABEL);
        let mut models = HashMap::new();
        for entry in &self.data {
            if let Some(id) = &entry.id {
                models.entry(id).or_insert(&entry.model_object);
            }
        }
        if !models.is_empty() {
            if let Ok(json) = serde_json::to_string(&models) {
                if json.len() <= MAX_MODEL_OBJECTS_BYTES {
                    labels.insert(MODEL_OBJECTS_LABEL.to_string(), json);
                } else {
                    warn!("Skipping public model metadata larger than {MAX_MODEL_OBJECTS_BYTES} bytes");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
