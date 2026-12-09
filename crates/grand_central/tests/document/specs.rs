//! The folder `tests/specs`: whole specs, one a file, through the parser
//! and the validator. A spec the validator takes stands in [`DIGESTS`]
//! beside its digest, and one that is refused stands in [`REFUSALS`] beside
//! the refusal's words. Each digest pins the canonical JSON of its spec.
//! A file with no row and a row with no file both fail the case.

use std::{collections::BTreeMap, fs, path::Path};

use smg_grand_central::document::PolicySpec;

/// The specs the validator takes, each beside its digest.
const DIGESTS: &[(&str, &str)] = &[
    (
        "admission-bare-key.yaml",
        "sha256:c723b62ee0441f9338b60302452fdac8bbcde8e584cbbac4c28e3cba50a30f33",
    ),
    (
        "one-profile.yaml",
        "sha256:b4007a1f2c4771477242f793bfa293febfae52e62c894d1cd5ea6dfb2bdb4b18",
    ),
    (
        "pair-and-single.yaml",
        "sha256:7b7eaab4869e65ae517fc7121c4fe24cd56a2022a305ff639cbc60bb76d3eb40",
    ),
    (
        "single-and-overload.yaml",
        "sha256:88d55c45bbc072a2103dbb0c56b6aa5971caa125015fbe1b582afd5b1442d5e7",
    ),
    // One model's pair binding and its single binding, beside two
    // admissions that no binding names: both are off. Each one's queue
    // states one priority value.
    (
        "pair-and-single-admissions.yaml",
        "sha256:f020c55e0d66fac5da48701b7fc93789fed6cc28a79fb30f1ef05b293581f652",
    ),
];

/// The specs that are refused, each beside the refusal's words: the
/// parser's, or the validator's.
const REFUSALS: &[(&str, &str)] = &[(
    "no-api-version.yaml",
    "missing field `apiVersion` at line 2 column 1",
)];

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
