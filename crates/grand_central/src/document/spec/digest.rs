use std::{collections::BTreeMap, fmt, io};

use serde::Serialize;
use sha2::{Digest as _, Sha256};

use super::{
    is_default, Admission, BindingSpec, ExplainSpec, IndexSpec, NamedPlugin, PlansSpec, PolicySpec,
    PrioritySpec, ProfileSpec, RoutingKeySpec, SessionsSpec, SignalSpec, SpecError, TenantSpec,
    ViewSpec,
};

impl PolicySpec {
    /// Validated specs that differ beyond `generation` have different [`Digest`] values; hashing
    /// ignores `kind`, and equal digests say nothing about unvalidated specs.
    pub fn digest(&self) -> Result<Digest, SpecError> {
        let mut hash = Sha256::new();
        serde_json::to_writer(HashWriter(&mut hash), &self.lineless())
            .map_err(|error| SpecError::NoCanonicalForm(error.to_string()))?;
        Ok(Digest(hash.finalize().into()))
    }

    /// Destructure both the spec and its view exhaustively so new fields force a hashing decision.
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

/// Borrow the spec without copying it. Field order and serde attributes must reproduce
/// [`PolicySpec`] JSON byte for byte, subject to the exceptions in [`Digest`].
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

/// Match [`ViewSpec`] field order and serde attributes except for the runtime key (see [`Digest`]).
#[derive(Serialize)]
struct ViewHashed<'a> {
    headers: &'a [String],
    #[serde(skip_serializing_if = "PrioritySpec::is_default")]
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

/// The `max_block_hashes` default before 4,096; only a view of this cap with all else default is
/// left out, so it keeps the digest earlier builds gave it.
const V1_BASELINE_MAX_BLOCK_HASHES: u32 = 256;

impl<'a> ViewHashed<'a> {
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
        let is_v1_baseline = *max_block_hashes == V1_BASELINE_MAX_BLOCK_HASHES
            && headers.is_empty()
            && block_size.is_none()
            && boundaries.is_empty()
            && max_report_age_ms.is_none()
            && labels.is_empty()
            && zones.is_empty()
            && engines.is_empty()
            && routing_key.is_none()
            && priority.is_default();
        (!is_v1_baseline).then_some(Self {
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

/// SHA-256 of [`PolicySpec`] JSON in field order with sorted maps, `generation` zero, `kind`
/// omitted and `runtimes` hashed as `engines`.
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
    #[cfg(all(feature = "controller", any(test, feature = "wasm")))]
    pub(crate) fn of(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }
}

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
