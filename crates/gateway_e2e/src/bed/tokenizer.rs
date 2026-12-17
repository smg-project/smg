//! The tokenizer of a bed's gRPC workers. The gateway loads a worker's
//! tokenizer from the path its model info names, else from the gateway's
//! own `--tokenizer-path`. A mock names its model id unless the bed names
//! this one, and on the trtllm wire names none: so the bed names it to both.

/// A word-level tokenizer with a chat template: the words the harness sends
/// and the token ids a canned worker answers with.
pub(super) const TOKENIZER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/tokenizer");
