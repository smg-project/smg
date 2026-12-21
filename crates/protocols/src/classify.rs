//! Classify API protocol definitions.
//!
//! This module defines the request and response types for the `/v1/classify` API,
//! which is compatible with the serving engine's classification endpoint.
//!
//! Classification reuses the embedding backend - the scheduler returns logits as
//! "embeddings", and the classify layer applies softmax + label mapping.

use serde::{ser::SerializeStruct, Deserialize, Serialize, Serializer};
use serde_json::Value;
use validator::Validate;

use super::{
    common::{routing_text_of_input, GenerationRequest, UsageInfo},
    embedding::validate_input,
    validated::Normalizable,
};

/// Classification request - compatible with the serving engine's /v1/classify API.
/// Its one rule is the public API's rule on `input` (`validate_input`: its
/// shapes and the count bound of a batch; the embeddings route's array of
/// objects is not among its shapes, as no engine takes one here):
/// the validated extractor answers a body outside it in the gateway's error
/// envelope before any worker sees it.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Validate, schemars::JsonSchema)]
pub struct ClassifyRequest {
    /// ID of the model to use
    pub model: String,

    /// Input can be a string, array of strings, or token IDs
    /// - Single string: "text to classify"
    /// - Array of strings: ["text1", "text2"]
    /// - Token IDs: [1, 2, 3] (advanced usage)
    ///
    /// Nothing empty: the public API's shape rule, shared with the embeddings route.
    #[validate(custom(function = "validate_input"))]
    pub input: Value,

    /// Optional user identifier
    pub user: Option<String>,

    /// Engine extension: request id for tracking
    pub rid: Option<String>,

    /// Engine extension: request priority
    pub priority: Option<i32>,

    /// Additional fields not explicitly defined above (e.g. engine-specific parameters)
    #[serde(flatten)]
    pub other: serde_json::Map<String, Value>,
}

impl Normalizable for ClassifyRequest {}

impl GenerationRequest for ClassifyRequest {
    fn rid(&self) -> Option<&str> {
        self.rid.as_deref()
    }

    fn is_stream(&self) -> bool {
        false // Classification is always non-streaming
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn extract_text_for_routing(&self) -> String {
        routing_text_of_input(&self.input)
    }
}

/// Single classification result
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ClassifyData {
    /// Index of this result (for batch requests)
    pub index: u32,
    /// Predicted class label (from id2label mapping)
    pub label: String,
    /// Probability distribution over all classes (softmax of logits)
    pub probs: Vec<f32>,
    /// Number of classes
    pub num_classes: u32,
}

/// Classification response
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ClassifyResponse {
    /// Unique request ID (format: "classify-{uuid}")
    pub id: String,
    /// Always "list"
    pub object: String,
    /// Unix timestamp (seconds since epoch)
    pub created: u64,
    /// Model name
    pub model: String,
    /// Classification results (one per input in batch)
    pub data: Vec<ClassifyData>,
    /// Token usage info
    pub usage: UsageInfo,
}

#[repr(transparent)]
struct SerSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SerSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl Serialize for ClassifyData {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            index,
            label,
            probs,
            num_classes,
        } = self;
        let mut state = serializer.serialize_struct("ClassifyData", 4)?;
        state.serialize_field("index", &SerSlot::<0, u32>(index))?;
        state.serialize_field("label", &SerSlot::<1, str>(label.as_str()))?;
        state.serialize_field("probs", &SerSlot::<2, [f32]>(probs.as_slice()))?;
        state.serialize_field("num_classes", &SerSlot::<3, u32>(num_classes))?;
        state.end()
    }
}

impl Serialize for ClassifyResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            id,
            object,
            created,
            model,
            data,
            usage,
        } = self;
        let mut state = serializer.serialize_struct("ClassifyResponse", 6)?;
        state.serialize_field("id", &SerSlot::<4, str>(id.as_str()))?;
        state.serialize_field("object", &SerSlot::<5, str>(object.as_str()))?;
        state.serialize_field("created", &SerSlot::<6, u64>(created))?;
        state.serialize_field("model", &SerSlot::<7, str>(model.as_str()))?;
        state.serialize_field("data", &SerSlot::<8, [ClassifyData]>(data.as_slice()))?;
        state.serialize_field("usage", &SerSlot::<9, UsageInfo>(usage))?;
        state.end()
    }
}

impl ClassifyResponse {
    /// Create a new ClassifyResponse with the given data
    pub fn new(
        id: String,
        model: String,
        created: u64,
        data: Vec<ClassifyData>,
        usage: UsageInfo,
    ) -> Self {
        Self {
            id,
            object: "list".to_string(),
            created,
            model,
            data,
            usage,
        }
    }
}
