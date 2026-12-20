//! Classify reuses the embedding stages, as the scheduler treats classify as an embedding request
//! and returns logits.

pub(crate) mod response_processing;

pub(crate) use response_processing::ClassifyResponseProcessingStage;
