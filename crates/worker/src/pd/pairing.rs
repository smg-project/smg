//! PD pairing descriptors: what a prefill and a decode must agree on for a KV handoff to work.
//!
//! A rendezvous only succeeds between two workers of one runtime that share a KV transport
//! (NIXL vs Mooncake) and a compatible KV layout, and normally an engine version.
//!
//! - Each PD worker carries a [`PdPairing`] derived from the labels its engine reports at
//!   discovery, or from an explicit `pairing_protocol` the operator sets: on the worker spec,
//!   as a worker label, or in the engine's environment (`SMG_PAIRING_PROTOCOL`, which the gRPC
//!   servicers report in server info, so it reaches the same label).
//! - Placement pairs a prefill only with a decode whose descriptor is compatible.
//! - [`PdPairingMode::Lenient`] refuses only a known difference in runtime, transport or a KV
//!   layout fact, so a fleet that reports nothing keeps working and a rolling engine upgrade
//!   keeps pairing.
//! - [`PdPairingMode::Strict`] also refuses a component one side does not report and a version
//!   difference.
//! - [`PdPairingMode::Off`] checks only prepared inputs and the NIXL Push handshake.
//!
//! The mode judges the KV handoff alone. What a wire cannot carry at all (a pair of two known
//! runtimes where the requests are runtime-specific) is that wire's fact: it holds in every
//! mode, where the pairs are made (the host's pair index).

use std::collections::HashMap;

pub use crate::settings::PdPairingMode;
use crate::{
    identity::{
        basic::{MORIIO_MODE_LABEL, NIXL_PUSH_CONNECTOR},
        metadata::NixlPushEndpoint,
    },
    pd::prepared_input::PAIRING_KEY_LABEL,
    worker::{RuntimeType, WorkerSpec},
};

/// A worker label wins over a reported value, since config labels are merged over discovered ones.
pub const PAIRING_PROTOCOL_LABEL: &str = "pairing_protocol";

/// One engine's `block_size` is the page size.
const LAYOUT_FACTS: [(&str, &str, &[&str]); 4] = [
    ("dtype", "kv_cache_dtype", &[]),
    ("page", "page_size", &["block_size"]),
    ("attn", "attention_backend", &["dsv4_attn_backend"]),
    ("model", "model_dtype", &["dtype"]),
];

/// A reader that keeps a place a fact holds its own list to this one.
pub fn layout_labels() -> impl Iterator<Item = &'static str> {
    LAYOUT_FACTS.iter().map(|(_, label, _)| *label)
}

/// The component two descriptors disagree on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairingMismatch {
    Runtime,
    Explicit,
    Transport,
    Version,
    KvLayout(&'static str),
    PreparedInput,
    Unknown(&'static str),
}

impl PairingMismatch {
    /// The component, for logs and the placement failure.
    pub fn describe(self) -> String {
        match self {
            Self::Runtime => "runtime".to_string(),
            Self::Explicit => "pairing_protocol".to_string(),
            Self::Transport => "transport".to_string(),
            Self::Version => "version".to_string(),
            Self::KvLayout(fact) => fact.to_string(),
            Self::PreparedInput => "prepared_input".to_string(),
            Self::Unknown(component) => format!("unknown {component}"),
        }
    }
}

/// How a KV transport moves blocks between the workers of a pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvTransferProfile {
    P2p,
    /// The gateway tags no side, hands no bootstrap port and probes none; whether the blocks arrive
    /// is the store's business.
    Store,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Agreement {
    Agree,
    Differ,
    OneSided,
    Unreported,
}

impl Agreement {
    fn of(mine: Option<&str>, theirs: Option<&str>) -> Self {
        match (mine, theirs) {
            (Some(a), Some(b)) if a == b => Self::Agree,
            (Some(_), Some(_)) => Self::Differ,
            (None, None) => Self::Unreported,
            _ => Self::OneSided,
        }
    }

    fn hard_fact(
        self,
        differ: PairingMismatch,
        name: &'static str,
        strict: bool,
        unreported: Unreported,
    ) -> Option<PairingMismatch> {
        let unknown = strict.then_some(PairingMismatch::Unknown(name));
        match self {
            Self::Differ => Some(differ),
            Self::OneSided => unknown,
            Self::Unreported if unreported == Unreported::Unknown => unknown,
            Self::Agree | Self::Unreported => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unreported {
    Unknown,
    NotAFact,
}

/// What one PD worker offers a rendezvous partner.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PdPairing {
    runtime: RuntimeType,
    nixl_push: bool,
    explicit: Option<String>,
    prepared: Option<String>,
    transport: Option<String>,
    profile: Option<KvTransferProfile>,
    version: Option<String>,
    kv_layout: [Option<String>; LAYOUT_FACTS.len()],
}

impl PdPairing {
    /// Derive the descriptor from a worker's spec and discovered labels.
    pub fn derive(spec: &WorkerSpec) -> Self {
        let labels = &spec.labels;
        let explicit = spec
            .pairing_protocol
            .as_deref()
            .or_else(|| labels.get(PAIRING_PROTOCOL_LABEL).map(String::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let transport = transport_of(spec);
        let profile = profile_of(spec, transport.is_some());
        Self {
            runtime: spec.runtime_type,
            nixl_push: spec.runtime_type == RuntimeType::Vllm
                && vllm_connector(spec) == Some(NIXL_PUSH_CONNECTOR),
            explicit,
            prepared: non_empty(labels.get(PAIRING_KEY_LABEL)),
            transport,
            profile,
            version: non_empty(labels.get("version")),
            kv_layout: kv_layout_of(labels),
        }
    }

    /// The operator-set protocol, when there is one.
    pub fn explicit(&self) -> Option<&str> {
        self.explicit.as_deref()
    }

    /// The prepared-input contract the worker states, when it states one.
    pub fn prepared(&self) -> Option<&str> {
        self.prepared.as_deref()
    }

    /// The KV transport, when known.
    pub fn transport(&self) -> Option<&str> {
        self.transport.as_deref()
    }

    /// How the transport moves blocks between the workers, when the transport is known.
    pub fn profile(&self) -> Option<KvTransferProfile> {
        self.profile
    }

    /// The engine version, when reported.
    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    /// The runtime the worker registered with.
    pub fn runtime(&self) -> RuntimeType {
        self.runtime
    }

    /// The KV layout facts the worker reported, each under its label, in the facts' own order.
    pub fn kv_layout(&self) -> impl Iterator<Item = (&'static str, &str)> + '_ {
        LAYOUT_FACTS
            .iter()
            .zip(&self.kv_layout)
            .filter_map(|((_, label, _), value)| Some((*label, value.as_deref()?)))
    }

    /// Version is left out: it only counts under strict mode, and a rolling upgrade would otherwise
    /// show two keys for workers that do pair.
    pub fn key(&self) -> String {
        let mut base = if let Some(explicit) = &self.explicit {
            explicit.clone()
        } else {
            let mut out = format!(
                "{}/{}/",
                self.runtime.as_str(),
                self.transport.as_deref().unwrap_or("?"),
            );
            let mut first = true;
            for ((short, _, _), value) in LAYOUT_FACTS.iter().zip(&self.kv_layout) {
                if let Some(value) = value {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    out.push_str(short);
                    out.push('=');
                    out.push_str(value);
                }
            }
            if first {
                out.push('?');
            }
            out
        };
        if let Some(prepared) = &self.prepared {
            let short = &prepared[..prepared.floor_char_boundary(12)];
            base.push_str("+prepared=");
            base.push_str(short);
        }
        base
    }

    /// A worker whose runtime probe failed has an unknown runtime, not a different one.
    fn runtime_agreement(&self, other: &Self) -> Agreement {
        let runtime = |runtime: RuntimeType| runtime.is_specified().then(|| runtime.as_str());
        Agreement::of(runtime(self.runtime), runtime(other.runtime))
    }

    /// Whether both workers' runtimes are known and differ: the one fact no pairing mode switches
    /// off on a wire whose requests are runtime-specific.
    pub fn runtime_differs(&self, other: &Self) -> bool {
        self.runtime_agreement(other) == Agreement::Differ
    }

    #[cfg(test)]
    pub fn compatible(&self, other: &Self, mode: PdPairingMode) -> bool {
        self.mismatch(other, mode).is_none()
    }

    /// Prepared-input compatibility is checked in every mode, including `Off`: a managed worker
    /// cannot pair with an unmanaged worker or a different prepared contract.
    pub fn mismatch(&self, other: &Self, mode: PdPairingMode) -> Option<PairingMismatch> {
        if self.prepared != other.prepared {
            return Some(PairingMismatch::PreparedInput);
        }
        // Only a matching Push peer can register the destination blocks, even with
        // pairing off or a common operator-supplied protocol. Transport includes TP.
        if self.nixl_push != other.nixl_push
            || (self.nixl_push && self.transport != other.transport)
        {
            return Some(PairingMismatch::Transport);
        }
        if mode == PdPairingMode::Off {
            return None;
        }
        let strict = mode == PdPairingMode::Strict;
        if let Some(mismatch) = self.runtime_agreement(other).hard_fact(
            PairingMismatch::Runtime,
            "runtime",
            strict,
            Unreported::Unknown,
        ) {
            return Some(mismatch);
        }
        // Two explicit protocols are compared whole and equal ones settle the pair; one explicit
        // protocol cannot be checked against derived facts: strict refuses, lenient falls through.
        match Agreement::of(self.explicit.as_deref(), other.explicit.as_deref()) {
            Agreement::Agree => return None,
            Agreement::Differ => return Some(PairingMismatch::Explicit),
            Agreement::OneSided if strict => {
                return Some(PairingMismatch::Unknown("pairing_protocol"))
            }
            Agreement::OneSided | Agreement::Unreported => {}
        }
        if let Some(mismatch) = Agreement::of(self.transport.as_deref(), other.transport.as_deref())
            .hard_fact(
                PairingMismatch::Transport,
                "transport",
                strict,
                Unreported::Unknown,
            )
        {
            return Some(mismatch);
        }
        for (((_, label, _), mine), theirs) in LAYOUT_FACTS
            .iter()
            .zip(&self.kv_layout)
            .zip(&other.kv_layout)
        {
            let agreement = Agreement::of(mine.as_deref(), theirs.as_deref());
            if let Some(mismatch) = agreement.hard_fact(
                PairingMismatch::KvLayout(label),
                label,
                strict,
                Unreported::NotAFact,
            ) {
                return Some(mismatch);
            }
        }
        let versions = Agreement::of(self.version.as_deref(), other.version.as_deref());
        (strict && versions == Agreement::Differ).then_some(PairingMismatch::Version)
    }
}

fn non_empty(value: Option<&String>) -> Option<String> {
    value
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn vllm_connector(spec: &WorkerSpec) -> Option<&str> {
    spec.kv_connector
        .as_deref()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            spec.labels
                .get("kv_connector")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
        })
}

fn profile_of(spec: &WorkerSpec, transport_known: bool) -> Option<KvTransferProfile> {
    match spec.runtime_type {
        RuntimeType::Vllm => vllm_connector(spec).map(connector_profile),
        RuntimeType::Sglang | RuntimeType::TokenSpeed => {
            transport_known.then_some(KvTransferProfile::P2p)
        }
        RuntimeType::Trtllm
        | RuntimeType::Mlx
        | RuntimeType::Generic
        | RuntimeType::External
        | RuntimeType::Unspecified => None,
    }
}

/// LMCache and offloading connectors are not listed: their blocks stay in the engine or need a
/// per-pair push, so they keep the unknown-connector handling.
const STORE_CONNECTORS: [&str; 2] = ["MooncakeStoreConnector", "SharedStorageConnector"];
const STORE_CONNECTOR_FAMILIES: [&str; 2] = ["FlexKV", "HF3FS"];

/// A name not in the store table is a rendezvous connector, which the request path's passthrough of
/// an unknown connector assumes.
pub fn connector_profile(connector: &str) -> KvTransferProfile {
    let connector = connector.trim();
    if STORE_CONNECTORS.contains(&connector)
        || STORE_CONNECTOR_FAMILIES
            .iter()
            .any(|family| connector.starts_with(family))
    {
        KvTransferProfile::Store
    } else {
        KvTransferProfile::P2p
    }
}

fn transport_of(spec: &WorkerSpec) -> Option<String> {
    let labels = &spec.labels;
    match spec.runtime_type {
        RuntimeType::Vllm => vllm_connector(spec)
            .map(|connector| normalise_connector(connector, spec))
            // MoRI-IO READ and WRITE engines cannot hand KV to each other.
            .map(|transport| {
                match (transport.as_str(), non_empty(labels.get(MORIIO_MODE_LABEL))) {
                    ("moriio", Some(mode)) => format!("moriio-{}", mode.to_ascii_lowercase()),
                    _ => transport,
                }
            }),
        RuntimeType::Sglang => {
            non_empty(labels.get("disaggregation_transfer_backend")).map(|s| s.to_ascii_lowercase())
        }
        RuntimeType::TokenSpeed => Some(
            non_empty(labels.get("disaggregation_transfer_backend"))
                .map_or_else(|| "mooncake".to_string(), |s| s.to_ascii_lowercase()),
        ),
        RuntimeType::Trtllm
        | RuntimeType::Mlx
        | RuntimeType::Generic
        | RuntimeType::External
        | RuntimeType::Unspecified => None,
    }
}

const CONNECTOR_TRANSPORTS: [&str; 3] = ["nixl", "mooncake", "moriio"];

/// Workers that meet in a store cannot hand KV to workers that rendezvous; a name with no known
/// transport is kept lower-cased so two workers naming it still pair.
fn normalise_connector(connector: &str, spec: &WorkerSpec) -> String {
    if connector == NIXL_PUSH_CONNECTOR {
        return NixlPushEndpoint::tp_size(spec)
            .map_or_else(|| "nixl-push".to_owned(), |tp| format!("nixl-push-tp{tp}"));
    }
    let lower = connector.to_ascii_lowercase();
    let Some(family) = CONNECTOR_TRANSPORTS
        .iter()
        .find(|transport| lower.contains(*transport))
    else {
        return lower;
    };
    match connector_profile(connector) {
        KvTransferProfile::P2p => (*family).to_string(),
        KvTransferProfile::Store => format!("{family}-store"),
    }
}

/// Returns `None` for unresolved `auto` so lenient pairing treats it as unreported rather than a
/// mismatch.
fn normalise_model_dtype(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    let stripped = lower.strip_prefix("torch.").unwrap_or(lower.as_str());
    match stripped {
        "auto" => None,
        "half" | "fp16" => Some("float16".to_string()),
        "bf16" => Some("bfloat16".to_string()),
        "float" | "fp32" => Some("float32".to_string()),
        other => Some(other.to_string()),
    }
}

fn kv_layout_of(labels: &HashMap<String, String>) -> [Option<String>; LAYOUT_FACTS.len()] {
    std::array::from_fn(|idx| {
        let (short, label, aliases) = LAYOUT_FACTS[idx];
        std::iter::once(label)
            .chain(aliases.iter().copied())
            .find_map(|name| {
                let value = non_empty(labels.get(name))?;
                if short == "model" {
                    normalise_model_dtype(&value)
                } else {
                    Some(value.to_ascii_lowercase())
                }
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    mod layout_parity_tests;

    fn spec(runtime: RuntimeType, labels: &[(&str, &str)]) -> WorkerSpec {
        let mut spec = WorkerSpec::new("grpc://w:1");
        spec.runtime_type = runtime;
        spec.labels = labels
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        spec
    }

    #[test]
    fn a_connector_runtime_derives_transport_from_the_connector_and_layout_from_the_labels() {
        let mut s = spec(
            RuntimeType::Vllm,
            &[
                ("version", "0.27.1"),
                ("kv_cache_dtype", "auto"),
                ("block_size", "16"),
                ("attention_backend", "FLASH_ATTN"),
                ("model_dtype", "torch.bfloat16"),
            ],
        );
        s.kv_connector = Some("NixlConnector".to_string());
        let pairing = PdPairing::derive(&s);
        assert_eq!(pairing.transport(), Some("nixl"));
        assert_eq!(pairing.version(), Some("0.27.1"));
        assert_eq!(
            pairing.key(),
            "vllm/nixl/dtype=auto,page=16,attn=flash_attn,model=bfloat16"
        );
        let s = spec(
            RuntimeType::Vllm,
            &[("kv_connector", "MooncakeStoreConnector")],
        );
        assert_eq!(PdPairing::derive(&s).transport(), Some("mooncake-store"));
    }

    #[test]
    fn a_connectors_name_says_whether_its_workers_rendezvous_or_meet_in_a_store() {
        let vllm = |connector: &str| {
            let mut s = spec(RuntimeType::Vllm, &[]);
            s.kv_connector = Some(connector.to_string());
            PdPairing::derive(&s)
        };
        for (connector, profile) in [
            ("MooncakeConnector", KvTransferProfile::P2p),
            ("NixlConnector", KvTransferProfile::P2p),
            ("NixlPullConnector", KvTransferProfile::P2p),
            (NIXL_PUSH_CONNECTOR, KvTransferProfile::P2p),
            ("MoRIIOConnector", KvTransferProfile::P2p),
            ("P2pNcclConnector", KvTransferProfile::P2p),
            ("MooncakeStoreConnector", KvTransferProfile::Store),
            ("SharedStorageConnector", KvTransferProfile::Store),
            ("FlexKVConnectorV1", KvTransferProfile::Store),
            ("HF3FSKVConnector", KvTransferProfile::Store),
            ("OffloadingConnector", KvTransferProfile::P2p),
            ("SimpleCPUOffloadConnector", KvTransferProfile::P2p),
            ("LMCacheConnectorV1", KvTransferProfile::P2p),
            ("LMCacheMPConnector", KvTransferProfile::P2p),
        ] {
            assert_eq!(connector_profile(connector), profile, "{connector}");
            assert_eq!(vllm(connector).profile(), Some(profile), "{connector}");
        }
        let sglang = spec(
            RuntimeType::Sglang,
            &[("disaggregation_transfer_backend", "mooncake")],
        );
        assert_eq!(
            PdPairing::derive(&sglang).profile(),
            Some(KvTransferProfile::P2p)
        );
        assert_eq!(
            PdPairing::derive(&spec(RuntimeType::TokenSpeed, &[])).profile(),
            Some(KvTransferProfile::P2p)
        );
        assert_eq!(
            PdPairing::derive(&spec(RuntimeType::Vllm, &[])).profile(),
            None
        );
        assert_eq!(
            PdPairing::derive(&spec(RuntimeType::Sglang, &[])).profile(),
            None
        );
    }

    #[test]
    fn a_store_connector_is_its_own_transport_and_never_pairs_with_a_rendezvous_worker() {
        let vllm = |connector: &str| {
            let mut s = spec(RuntimeType::Vllm, &[]);
            s.kv_connector = Some(connector.to_string());
            PdPairing::derive(&s)
        };
        let store = vllm("MooncakeStoreConnector");
        let rendezvous = vllm("MooncakeConnector");
        assert_eq!(store.transport(), Some("mooncake-store"));
        assert_eq!(store.key(), "vllm/mooncake-store/?");
        assert_eq!(rendezvous.transport(), Some("mooncake"));
        for mode in [PdPairingMode::Lenient, PdPairingMode::Strict] {
            assert_eq!(
                store.mismatch(&rendezvous, mode),
                Some(PairingMismatch::Transport)
            );
            assert_eq!(
                rendezvous.mismatch(&store, mode),
                Some(PairingMismatch::Transport)
            );
            assert!(store.compatible(&store.clone(), mode));
        }
        assert!(store.compatible(&rendezvous, PdPairingMode::Off));
        assert_eq!(
            vllm("SharedStorageConnector").transport(),
            Some("sharedstorageconnector")
        );
    }

    #[test]
    fn moriio_read_and_write_engines_never_pair() {
        let moriio = |mode: Option<&str>| {
            let labels: Vec<(&str, &str)> = mode.map(|m| ("moriio_mode", m)).into_iter().collect();
            let mut s = spec(RuntimeType::Vllm, &labels);
            s.kv_connector = Some("MoRIIOConnector".to_string());
            PdPairing::derive(&s)
        };
        let (read, write, unknown) = (moriio(Some("read")), moriio(Some("WRITE")), moriio(None));
        assert_eq!(read.transport(), Some("moriio-read"));
        assert_eq!(write.transport(), Some("moriio-write"));
        assert_eq!(unknown.transport(), Some("moriio"));
        assert_eq!(
            read.mismatch(&write, PdPairingMode::Lenient),
            Some(PairingMismatch::Transport)
        );
        assert!(read.compatible(&moriio(Some("Read")), PdPairingMode::Strict));
    }

    #[test]
    fn the_backend_runtimes_derive_transport_from_the_transfer_backend() {
        let sglang = spec(
            RuntimeType::Sglang,
            &[
                ("disaggregation_transfer_backend", "nixl"),
                ("version", "0.5.18"),
                ("page_size", "64"),
            ],
        );
        assert_eq!(PdPairing::derive(&sglang).key(), "sglang/nixl/page=64");
        // This runtime has only Mooncake, so an unreported backend is Mooncake.
        let tokenspeed = spec(RuntimeType::TokenSpeed, &[("version", "0.3.0")]);
        assert_eq!(
            PdPairing::derive(&tokenspeed).key(),
            "tokenspeed/mooncake/?"
        );
    }

    #[test]
    fn an_explicit_protocol_is_the_whole_key() {
        let mut s = spec(RuntimeType::Vllm, &[("version", "0.27.1")]);
        s.pairing_protocol = Some("blue".to_string());
        assert_eq!(PdPairing::derive(&s).key(), "blue");
        let labelled = spec(
            RuntimeType::Vllm,
            &[("pairing_protocol", " green "), ("version", "0.1.0")],
        );
        assert_eq!(PdPairing::derive(&labelled).key(), "green");
    }

    #[test]
    fn transports_versions_and_layouts_must_match_when_both_are_known() {
        let nixl = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("disaggregation_transfer_backend", "nixl"),
                ("version", "1"),
                ("kv_cache_dtype", "auto"),
            ],
        ));
        let mooncake = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("disaggregation_transfer_backend", "mooncake"),
                ("version", "1"),
                ("kv_cache_dtype", "auto"),
            ],
        ));
        assert_eq!(
            nixl.mismatch(&mooncake, PdPairingMode::Lenient),
            Some(PairingMismatch::Transport)
        );
        let older = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("disaggregation_transfer_backend", "nixl"),
                ("version", "0"),
                ("kv_cache_dtype", "auto"),
            ],
        ));
        assert!(nixl.compatible(&older, PdPairingMode::Lenient));
        assert_eq!(
            nixl.mismatch(&older, PdPairingMode::Strict),
            Some(PairingMismatch::Version)
        );
        let fp8 = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("disaggregation_transfer_backend", "nixl"),
                ("version", "1"),
                ("kv_cache_dtype", "fp8_e5m2"),
            ],
        ));
        assert_eq!(
            fp8.mismatch(&nixl, PdPairingMode::Lenient),
            Some(PairingMismatch::KvLayout("kv_cache_dtype"))
        );
        assert_eq!(
            fp8.mismatch(&nixl, PdPairingMode::Strict),
            Some(PairingMismatch::KvLayout("kv_cache_dtype"))
        );
        assert!(nixl.compatible(&nixl.clone(), PdPairingMode::Strict));
    }

    #[test]
    fn a_layout_fact_one_side_omits_is_unknown_and_one_neither_reports_is_not_a_fact() {
        let requested = PdPairing::derive(&spec(
            RuntimeType::Vllm,
            &[
                ("kv_connector", "NixlConnector"),
                ("kv_cache_dtype", "auto"),
                ("attention_backend", "FLASH_ATTN"),
            ],
        ));
        let auto = PdPairing::derive(&spec(
            RuntimeType::Vllm,
            &[
                ("kv_connector", "NixlConnector"),
                ("kv_cache_dtype", "auto"),
            ],
        ));
        assert!(requested.compatible(&auto, PdPairingMode::Lenient));
        assert_eq!(
            requested.mismatch(&auto, PdPairingMode::Strict),
            Some(PairingMismatch::Unknown("attention_backend"))
        );
        assert!(auto.compatible(&auto.clone(), PdPairingMode::Strict));
    }

    #[test]
    fn unknown_components_pair_leniently_and_fail_strictly() {
        let known = PdPairing::derive(&spec(
            RuntimeType::Vllm,
            &[("kv_connector", "NixlConnector"), ("version", "0.27.1")],
        ));
        let silent = PdPairing::derive(&spec(RuntimeType::Vllm, &[]));
        assert!(known.compatible(&silent, PdPairingMode::Lenient));
        assert_eq!(
            known.mismatch(&silent, PdPairingMode::Strict),
            Some(PairingMismatch::Unknown("transport"))
        );
        let mut asserted = spec(RuntimeType::Vllm, &[("kv_connector", "NixlConnector")]);
        asserted.pairing_protocol = Some("blue".to_string());
        let asserted = PdPairing::derive(&asserted);
        assert!(asserted.compatible(&known, PdPairingMode::Lenient));
        assert_eq!(
            asserted.mismatch(&known, PdPairingMode::Strict),
            Some(PairingMismatch::Unknown("pairing_protocol"))
        );
        let mooncake = PdPairing::derive(&spec(
            RuntimeType::Vllm,
            &[("kv_connector", "MooncakeConnector")],
        ));
        assert_eq!(
            asserted.mismatch(&mooncake, PdPairingMode::Lenient),
            Some(PairingMismatch::Transport)
        );
        let other = PdPairing::derive(&{
            let mut s = spec(RuntimeType::Vllm, &[]);
            s.pairing_protocol = Some("red".to_string());
            s
        });
        assert_eq!(
            asserted.mismatch(&other, PdPairingMode::Lenient),
            Some(PairingMismatch::Explicit)
        );
    }

    #[test]
    fn different_runtimes_never_pair_but_an_undetected_one_is_unknown() {
        let sglang = PdPairing::derive(&spec(RuntimeType::Sglang, &[]));
        let vllm = PdPairing::derive(&spec(RuntimeType::Vllm, &[]));
        assert_eq!(
            sglang.mismatch(&vllm, PdPairingMode::Lenient),
            Some(PairingMismatch::Runtime)
        );
        let undetected = PdPairing::derive(&spec(RuntimeType::Unspecified, &[]));
        assert!(vllm.compatible(&undetected, PdPairingMode::Lenient));
        assert_eq!(
            vllm.mismatch(&undetected, PdPairingMode::Strict),
            Some(PairingMismatch::Unknown("runtime"))
        );
    }

    #[test]
    fn off_pairs_anything() {
        let nixl = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[("disaggregation_transfer_backend", "nixl")],
        ));
        let mooncake = PdPairing::derive(&spec(
            RuntimeType::Vllm,
            &[("kv_connector", "MooncakeConnector")],
        ));
        assert_eq!(
            nixl.mismatch(&mooncake, PdPairingMode::Lenient),
            Some(PairingMismatch::Runtime)
        );
        assert!(nixl.compatible(&mooncake, PdPairingMode::Off));
    }

    #[test]
    fn prepared_input_mismatch_refuses_mixed_pairs_in_every_mode() {
        let managed = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[("sglang_prepared_key", "contract-a")],
        ));
        let managed_same = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[("sglang_prepared_key", "contract-a")],
        ));
        let managed_other = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[("sglang_prepared_key", "contract-b")],
        ));
        let unmanaged_a = PdPairing::derive(&spec(RuntimeType::Sglang, &[]));
        let unmanaged_b = PdPairing::derive(&spec(RuntimeType::Sglang, &[]));
        for mode in [
            PdPairingMode::Off,
            PdPairingMode::Lenient,
            PdPairingMode::Strict,
        ] {
            assert_eq!(
                managed.mismatch(&unmanaged_a, mode),
                Some(PairingMismatch::PreparedInput)
            );
            assert_eq!(
                managed.mismatch(&managed_other, mode),
                Some(PairingMismatch::PreparedInput)
            );
        }
        assert_eq!(PairingMismatch::PreparedInput.describe(), "prepared_input");
        assert!(managed.key().ends_with("+prepared=contract-a"));
        assert!(!unmanaged_a.key().contains("+prepared="));
        assert!(managed.compatible(&managed_same, PdPairingMode::Lenient));
        assert!(managed.compatible(&managed_same, PdPairingMode::Off));
        assert!(unmanaged_a.compatible(&unmanaged_b, PdPairingMode::Off));
        assert!(unmanaged_a.compatible(&unmanaged_b, PdPairingMode::Lenient));
    }

    #[test]
    fn a_mismatch_describes_its_component() {
        assert_eq!(PairingMismatch::Transport.describe(), "transport");
        assert_eq!(
            PairingMismatch::KvLayout("page_size").describe(),
            "page_size"
        );
        assert_eq!(
            PairingMismatch::Unknown("attention_backend").describe(),
            "unknown attention_backend"
        );
    }

    #[test]
    fn dsv4_attn_backend_and_dtype_aliases_feed_canonical_layout_facts() {
        let a = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("version", "0.5.23"),
                ("disaggregation_transfer_backend", "mooncake"),
                ("kv_cache_dtype", "fp8_e4m3"),
                ("page_size", "256"),
                ("dsv4_attn_backend", "flashmla_mega"),
                ("dtype", "bfloat16"),
            ],
        ));
        let same = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("version", "0.5.23"),
                ("disaggregation_transfer_backend", "mooncake"),
                ("kv_cache_dtype", "fp8_e4m3"),
                ("page_size", "256"),
                ("attention_backend", "flashmla_mega"),
                ("model_dtype", "bfloat16"),
            ],
        ));
        let other_attn = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("version", "0.5.23"),
                ("disaggregation_transfer_backend", "mooncake"),
                ("kv_cache_dtype", "fp8_e4m3"),
                ("page_size", "256"),
                ("dsv4_attn_backend", "fa3"),
                ("dtype", "bfloat16"),
            ],
        ));
        let other_dtype = PdPairing::derive(&spec(
            RuntimeType::Sglang,
            &[
                ("version", "0.5.23"),
                ("disaggregation_transfer_backend", "mooncake"),
                ("kv_cache_dtype", "fp8_e4m3"),
                ("page_size", "256"),
                ("dsv4_attn_backend", "flashmla_mega"),
                ("dtype", "float16"),
            ],
        ));
        assert!(a.compatible(&same, PdPairingMode::Strict));
        assert_eq!(
            a.mismatch(&other_attn, PdPairingMode::Lenient),
            Some(PairingMismatch::KvLayout("attention_backend"))
        );
        assert_eq!(
            a.mismatch(&other_dtype, PdPairingMode::Lenient),
            Some(PairingMismatch::KvLayout("model_dtype"))
        );
    }

    #[test]
    fn nixl_push_only_pairs_with_push_even_if_the_operator_disables_pairing() {
        let pair = |name: &str| {
            let mut worker = spec(RuntimeType::Vllm, &[]);
            worker.kv_connector = Some(name.to_owned());
            PdPairing::derive(&worker)
        };
        let pull = pair("NixlConnector");
        let push = pair(NIXL_PUSH_CONNECTOR);
        assert!(pull.compatible(&pair("NixlPullConnector"), PdPairingMode::Lenient));
        assert!(!pull.compatible(&push, PdPairingMode::Lenient));
        assert!(push.compatible(&push, PdPairingMode::Lenient));
        assert!(!pull.compatible(&push, PdPairingMode::Off));
        assert!(!push.compatible(&pull, PdPairingMode::Off));
        assert!(push.compatible(&push, PdPairingMode::Off));
        let mut pull = pull;
        let mut push = push;
        pull.explicit = Some("common".to_owned());
        push.explicit = pull.explicit.clone();
        assert!(!pull.compatible(&push, PdPairingMode::Strict));
    }

    #[test]
    fn nixl_push_placement_matches_the_numeric_tensor_parallel_size() {
        let pair = |connector: &str, tp: &str| {
            let worker = spec(
                RuntimeType::Vllm,
                &[("kv_connector", connector), ("nixl_tp_size", tp)],
            );
            PdPairing::derive(&worker)
        };
        let eight = pair(NIXL_PUSH_CONNECTOR, "8");
        let one = pair(NIXL_PUSH_CONNECTOR, "1");
        assert_eq!(eight, pair(NIXL_PUSH_CONNECTOR, " 08 "));
        for mode in [PdPairingMode::Lenient, PdPairingMode::Strict] {
            assert_eq!(one.mismatch(&eight, mode), Some(PairingMismatch::Transport));
        }
        assert!(!one.compatible(&eight, PdPairingMode::Off));
        for connector in ["NixlConnector", "NixlPullConnector", "MooncakeConnector"] {
            assert_eq!(pair(connector, "1"), pair(connector, "8"));
        }
    }

    #[test]
    fn model_dtype_canonicalizes_spellings_and_treats_auto_as_unreported() {
        let base = |dtype_key: &str, dtype_val: &str| {
            PdPairing::derive(&spec(
                RuntimeType::Sglang,
                &[
                    ("version", "0.5.23"),
                    ("disaggregation_transfer_backend", "mooncake"),
                    ("kv_cache_dtype", "fp8_e4m3"),
                    ("page_size", "256"),
                    ("attention_backend", "flashmla_mega"),
                    (dtype_key, dtype_val),
                ],
            ))
        };

        assert!(base("dtype", "half")
            .compatible(&base("model_dtype", "torch.float16"), PdPairingMode::Strict));
        assert!(base("dtype", "bf16").compatible(
            &base("model_dtype", "torch.bfloat16"),
            PdPairingMode::Strict
        ));
        assert!(base("dtype", "float")
            .compatible(&base("model_dtype", "torch.float32"), PdPairingMode::Strict));

        let auto = base("dtype", "auto");
        let bf16 = base("model_dtype", "bfloat16");
        assert!(auto.kv_layout().all(|(k, _)| k != "model_dtype"));
        assert!(auto.compatible(&bf16, PdPairingMode::Lenient));
        assert_eq!(
            auto.mismatch(&bf16, PdPairingMode::Strict),
            Some(PairingMismatch::Unknown("model_dtype"))
        );
    }
}
