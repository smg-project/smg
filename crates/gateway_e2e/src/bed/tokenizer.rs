//! The tokenizer a bed's gateway takes where the cell has a gRPC worker: a
//! mock gRPC worker serves none, and the gateway tokenizes for that wire.

/// A word-level tokenizer with a chat template: the words the harness sends
/// and the token ids a canned worker answers with.
pub(super) const TOKENIZER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/tokenizer");
