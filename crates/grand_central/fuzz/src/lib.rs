//! The policy spec fuzz harness: a document is either refused with a message or makes one decision.
//!
//! [`run`] reads the bytes as YAML the way a host reads its spec file, validates the spec into a
//! generation and asks that generation's engine for one decision. A refusal carries a message,
//! and nothing on the way panics (#11404). An assertion that fails names its class after the word
//! `breach`, so a run's failures can be told apart by their text.
//!
//! The validation is over the stock catalog. That catalog refuses, as not in this build, what
//! only a host can state: a tenant, a held request, a named profile, an issued session id. A
//! gateway's own catalog takes those, so the checks behind them are out of this harness's reach.

mod decision;
pub mod shaped;

pub use libfuzzer_sys::fuzz_target;
use smg_grand_central::{
    document::{
        operator::{Format, SpecRejected},
        AppliedSpec,
    },
    engine::{Decision, EncodePlaced},
};

/// One document through the reader, the validator and one decision, whatever its bytes.
pub fn run(data: &[u8]) {
    let _ = check(data);
}

fn check(data: &[u8]) -> Result<Decision, SpecRejected> {
    let spec = Format::Yaml.read(data).inspect_err(|error| {
        // The reader's own words: `Display` puts the form and the field's path before them, so
        // the whole text is never empty.
        if let SpecRejected::Unparsed { message, .. } = error {
            assert!(
                !message.trim().is_empty(),
                "breach empty-reader-message: {error:?}"
            );
        }
    })?;
    let applied = AppliedSpec::validate(&spec).inspect_err(|error| {
        // Every refusal of the validator writes fixed words today: this holds a later one to it.
        assert!(
            !error.to_string().trim().is_empty(),
            "breach empty-validator-message: {error:?}"
        );
    })?;
    let mut placed = EncodePlaced::new();
    Ok(decision::decide_once(&spec, applied.engine(), &mut placed))
}

#[cfg(test)]
#[path = "../tests/unit/tests.rs"]
mod tests;
