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
        "sha256:2059651ae799e2a8b87b369bece343fce46a102f351fdc7e71358fe7951a1eb1",
    ),
    (
        "one-profile.yaml",
        "sha256:ecd550ee37486c71cbae1817f075ae165d9823e45a2599f52db99cf87fba9437",
    ),
    (
        "pair-and-single.yaml",
        "sha256:332785c1887841d0fa9e7058a6269da7f7104abfc3d8967369a6430255ceb60c",
    ),
    (
        "single-and-overload.yaml",
        "sha256:291d767c2abcb2cb50902cae18c511ddfc0d5014b1d4b758dcf96f6065023d04",
    ),
    // One model's pair binding and its single binding, beside two
    // admissions that no binding names: both are off.
    (
        "pair-and-single-admissions.yaml",
        "sha256:a6b99a3f7a4f5ef61bc0a60b6d35495f021c9b7ed11ac4428da4913754ffa623",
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
