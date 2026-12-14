//! The policy spec fuzz harness: a document either is refused with a reason or makes one decision.
//!
//! [`run`] reads the bytes as YAML the way the operator does, validates the spec and, where it
//! validates, builds the engine and asks it for one decision. A refusal must carry a message, and
//! nothing on the way may panic (#11404).

mod decision;
pub mod shaped;

pub use libfuzzer_sys::fuzz_target;
use smg_grand_central::{
    document::operator::{Format, SpecRejected},
    engine::Decision,
};

/// Read the exact bytes the operator receives, including malformed or oversized documents.
pub fn run(data: &[u8]) {
    let _ = check(data);
}

fn check(data: &[u8]) -> Result<Decision, SpecRejected> {
    let spec = Format::Yaml.read(data).inspect_err(|error| {
        // Display adds the format and field path even if the reader supplied no reason.
        if let SpecRejected::Unparsed { message, .. } = error {
            assert!(!message.trim().is_empty(), "empty parser message");
        } else {
            assert!(!error.to_string().trim().is_empty(), "empty read error");
        }
    })?;
    let engine = spec.validate().inspect_err(|error| {
        assert!(
            !error.to_string().trim().is_empty(),
            "empty validation error"
        );
    })?;
    Ok(decision::exercise(&spec, &engine))
}

#[cfg(test)]
#[path = "../tests/unit/tests.rs"]
mod tests;
