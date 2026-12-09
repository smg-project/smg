//! The folder `tests/specs`: whole specs, one a file, through the parser
//! and the validator. A spec the validator takes stands in [`DIGESTS`]
//! beside its digest, and one that is refused stands in [`REFUSALS`] beside
//! the refusal's words. A digest moves only with what a spec says, so a
//! change that moves one here changes how a written spec is read. A file
//! with no row and a row with no file both fail the case.

use std::{collections::BTreeMap, fs, path::Path};

use smg_grand_central::document::PolicySpec;

/// The specs the validator takes, each beside its digest. The first four
/// digests were taken on the build before a spec listed `admissions`: a
/// spec that names no admission keeps its digest, and so does one that
/// writes the block v1 reserved on a binding.
const DIGESTS: &[(&str, &str)] = &[
    (
        "admission-bare-key.yaml",
        "sha256:b9b2a7f0233207bc85d26d38b30835001d9f4e65a7ef18f1fe46414a28eb4c54",
    ),
    (
        "admission-empty-block.yaml",
        "sha256:542e4f484e5ca0fba9ab79a798e38cbbc688181f9b0989cd26b25955836b6729",
    ),
    (
        "admission-off-block.yaml",
        "sha256:542e4f484e5ca0fba9ab79a798e38cbbc688181f9b0989cd26b25955836b6729",
    ),
    (
        "one-profile.yaml",
        "sha256:b4007a1f2c4771477242f793bfa293febfae52e62c894d1cd5ea6dfb2bdb4b18",
    ),
    (
        "pair-and-single.yaml",
        "sha256:9c143a681269f483d3d3e5154789aed9a3248ae3668a09d1a3938da247ed09b6",
    ),
    (
        "single-and-overload.yaml",
        "sha256:a9e3f536b2d6b683b8c0c79b6922668222661c3b9a27ae9033790e40c82e7a99",
    ),
    // One model's pair binding and its single binding, beside two
    // admissions that no binding names: both are off.
    (
        "pair-and-single-admissions.yaml",
        "sha256:8933522e5389ac51b851434dca3b3582da857f7e2bd72b22cd744cf9be0bb9c7",
    ),
];

/// The specs that are refused, each beside the refusal's words: the
/// parser's, or the validator's.
const REFUSALS: &[(&str, &str)] = &[
    (
        "admission-on-block.yaml",
        "bindings[0].admission.enabled: the block is reserved and stays off: name an admission of `admissions` instead",
    ),
    (
        "no-api-version.yaml",
        "missing field `apiVersion` at line 2 column 1",
    ),
];

/// A spec's digest, or the words it is refused in.
fn verdict(text: &str) -> Result<String, String> {
    let spec: PolicySpec = serde_yaml::from_str(text).map_err(|err| err.to_string())?;
    spec.validate().map_err(|err| err.to_string())?;
    let digest = spec.digest().map_err(|err| err.to_string())?;
    Ok(digest.to_string())
}

#[test]
fn every_spec_of_the_folder_keeps_its_digest_or_its_refusal() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/specs");
    let found: BTreeMap<String, Result<String, String>> = fs::read_dir(&dir)
        .expect("the folder is readable")
        .map(|entry| {
            let path = entry.expect("an entry is readable").path();
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let text = fs::read_to_string(&path).expect("a spec is readable");
            (name, verdict(&text))
        })
        .collect();
    let taken = DIGESTS
        .iter()
        .map(|(name, digest)| ((*name).to_owned(), Ok((*digest).to_owned())));
    let refused = REFUSALS
        .iter()
        .map(|(name, words)| ((*name).to_owned(), Err((*words).to_owned())));
    let listed: BTreeMap<String, Result<String, String>> = taken.chain(refused).collect();
    assert_eq!(
        listed.len(),
        DIGESTS.len() + REFUSALS.len(),
        "a spec is listed twice"
    );
    assert_eq!(
        found, listed,
        "the folder's specs, each with its digest or its refusal, against the two lists"
    );
}
