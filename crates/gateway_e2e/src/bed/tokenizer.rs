//! The tokenizer a bed's mock gRPC worker names as its own. The gateway
//! tokenizes for that wire with the files a worker names, and a mock given
//! none names its model id, which is no tokenizer the gateway can load.

/// A word-level tokenizer with a chat template: the words the harness sends
/// and the token ids a canned worker answers with.
pub(super) const TOKENIZER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/tokenizer");
