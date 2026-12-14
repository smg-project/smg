//! A document's digest ([`Digest`]) and the canonical form it hashes.

use std::{collections::BTreeMap, fmt, io};

use serde::Serialize;
use sha2::{Digest as _, Sha256};

use super::{
    is_default, Admission, BindingSpec, ExplainSpec, IndexSpec, NamedPlugin, PlansSpec, PolicySpec,
    PrioritySpec, ProfileSpec, RoutingKeySpec, SessionsSpec, SignalSpec, SpecError, TenantSpec,
    ViewSpec,
};

impl PolicySpec {
    /// The document's digest ([`Digest`]): a change of the file's form or of
    /// the `generation` line leaves it as it was, and any other change to a
    /// document the validator admits moves it. A `kind` line is in no
    /// canonical form and so in no digest: one with a value is refused,
    /// and equal digests say nothing of a document that was not validated.
    pub fn digest(&self) -> Result<Digest, SpecError> {
        let mut hash = Sha256::new();
        serde_json::to_writer(HashWriter(&mut hash), &self.lineless())
            .map_err(|error| SpecError::NoCanonicalForm(error.to_string()))?;
        Ok(Digest(hash.finalize().into()))
    }

    /// The document's canonical form, borrowed: a digest copies none of the
    /// document. Every field is named here, so a field the type gains does
    /// not compile until this form takes it or leaves it out by name.
    fn lineless(&self) -> Lineless<'_> {
        let Self {
            api_version,
            generation: _,
            kind: _,
            view,
            index,
            signals,
            plugins,
            profiles,
            sessions,
            admissions,
            tenants,
            plans,
            bindings,
            explain,
        } = self;
        Lineless {
            api_version,
            generation: 0,
            view: ViewHashed::of(view),
            index,
            signals,
            plugins,
            profiles,
            sessions,
            admissions,
            tenants,
            plans,
            bindings,
            explain,
        }
    }
}

/// A document's canonical form ([`Digest`]) by reference: [`PolicySpec`]'s
/// fields in its order and under its attributes, the `generation` line
/// zeroed and no `kind` line. It serializes as the document itself does
/// under a zeroed line, byte for byte, but for one key of its view
/// ([`ViewHashed`]).
#[derive(Serialize)]
struct Lineless<'a> {
    #[serde(rename = "apiVersion")]
    api_version: &'a str,
    generation: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    view: Option<ViewHashed<'a>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    index: &'a BTreeMap<String, IndexSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    signals: &'a BTreeMap<String, SignalSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    plugins: &'a BTreeMap<String, NamedPlugin>,
    profiles: &'a BTreeMap<String, ProfileSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    sessions: &'a BTreeMap<String, SessionsSpec>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    admissions: &'a BTreeMap<String, Admission>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    tenants: &'a BTreeMap<String, TenantSpec>,
    #[serde(skip_serializing_if = "is_default::<PlansSpec>")]
    plans: &'a PlansSpec,
    bindings: &'a [BindingSpec],
    #[serde(skip_serializing_if = "is_default::<ExplainSpec>")]
    explain: &'a ExplainSpec,
}

/// A view's canonical form by reference: [`ViewSpec`]'s fields in its order
/// and under its attributes, but for the runtime list's key, which is its
/// first name, `engines`. So a document that lists runtimes keeps the
/// digest it had under that name, whichever key it writes the list under.
#[derive(Serialize)]
struct ViewHashed<'a> {
    headers: &'a [String],
    #[serde(skip_serializing_if = "is_default::<PrioritySpec>")]
    priority: &'a PrioritySpec,
    #[serde(skip_serializing_if = "Option::is_none")]
    block_size: Option<u32>,
    boundaries: &'a [u32],
    max_block_hashes: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_report_age_ms: Option<u64>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    labels: &'a [String],
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    zones: &'a [String],
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    engines: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    routing_key: Option<&'a RoutingKeySpec>,
}

impl<'a> ViewHashed<'a> {
    /// The canonical form of `view`, or none where the view states nothing:
    /// the document itself then writes no view. Every field is named here,
    /// so a field the view gains does not compile until this form takes it.
    fn of(view: &'a ViewSpec) -> Option<Self> {
        let ViewSpec {
            headers,
            priority,
            block_size,
            boundaries,
            max_block_hashes,
            max_report_age_ms,
            labels,
            zones,
            engines,
            routing_key,
        } = view;
        (!is_default(view)).then_some(Self {
            headers,
            priority,
            block_size: *block_size,
            boundaries,
            max_block_hashes: *max_block_hashes,
            max_report_age_ms: *max_report_age_ms,
            labels,
            zones,
            engines,
            routing_key: routing_key.as_ref(),
        })
    }
}

/// A document's digest: SHA-256 over its canonical bytes, which are the
/// document's JSON as [`PolicySpec`] serializes (its maps ordered, its fields
/// in the type's order) with the `generation` line zeroed. One key differs:
/// the view's runtime list is hashed under the key's first name, `engines`,
/// so a document keeps the digest it had under that name. Two files that
/// parse into one document share it whatever their form (YAML or JSON, the
/// order of their keys, their comments), and a document applied again under
/// a higher number keeps it. It is written `sha256:` and 64 hex digits.
///
/// The canonical bytes are this build's: two builds whose schema differs may
/// print two digests for one file.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Digest([u8; 32]);

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("sha256:")?;
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl Digest {
    /// SHA-256 over `bytes` as they stand, written as a document's digest
    /// is: what an operator reads of the component a plugin was loaded
    /// from. Built where a controller's snapshot can tell it: with the
    /// WebAssembly kind, and for the snapshot's own cases.
    #[cfg(all(feature = "controller", any(test, feature = "wasm")))]
    pub(crate) fn of(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }
}

/// What a serializer writes, fed to a hash: the canonical bytes are never
/// held whole.
struct HashWriter<'a>(&'a mut Sha256);

impl io::Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/spec/digest/tests.rs"]
mod tests;
