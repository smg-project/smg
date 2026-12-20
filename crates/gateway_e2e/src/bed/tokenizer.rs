//! The gateway loads a worker's tokenizer from its model info path, else from `--tokenizer-path`. A
//! mock names its model id there unless the bed names this one, and none on the trtllm wire, so the
//! bed names it to both.

pub(super) const TOKENIZER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/tokenizer");
