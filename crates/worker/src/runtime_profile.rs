//! Static per-runtime capabilities held in [`PROFILES`].
//!
//! Each `RuntimeType` fills one row of [`PROFILES`] via `runtime_profiles!`, so a new runtime
//! does not build until its row decides each capability held here.

use crate::worker::RuntimeType;

/// How an encode worker's output reaches the prefill side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeHandoff {
    PreparedInput,
    Rendezvous,
    Push,
}

#[cfg(any(test, feature = "runtime"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillBootstrapPolicy {
    Always,
    MooncakeOnly,
}

#[cfg(any(test, feature = "workflow"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MetadataRead {
    /// The server's and the model's info routes (each under its older spelling too), then the
    /// model list for what they left open. Also how a runtime with no row is read.
    InfoRoutes,
    ModelListAndPath,
}

#[cfg(any(test, feature = "workflow"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GrpcRanks {
    reach: u8,
    detection: u8,
}

#[cfg(any(test, feature = "workflow"))]
#[derive(Clone, Copy)]
enum GrpcOrder {
    Reach,
    Detection,
}

#[cfg(any(test, feature = "workflow"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ZmqProfile {
    order: u8,
    supports_disaggregation: bool,
}

#[cfg(any(test, feature = "workflow"))]
impl ZmqProfile {
    pub(crate) const fn order(self) -> u8 {
        self.order
    }

    pub(crate) const fn supports_disaggregation(self) -> bool {
        self.supports_disaggregation
    }
}

#[cfg(any(test, feature = "workflow"))]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct HttpProbeProfile {
    order: u8,
    owners: &'static [&'static str],
    path: &'static str,
    legacy_path: Option<&'static str>,
    metadata: MetadataRead,
    reports_dp: bool,
}

#[cfg(any(test, feature = "workflow"))]
impl HttpProbeProfile {
    pub(crate) const fn order(&self) -> u8 {
        self.order
    }
    pub(crate) const fn owners(&self) -> &'static [&'static str] {
        self.owners
    }
    pub(crate) const fn path(&self) -> &'static str {
        self.path
    }
    pub(crate) const fn legacy_path(&self) -> Option<&'static str> {
        self.legacy_path
    }
    pub(crate) const fn metadata(&self) -> MetadataRead {
        self.metadata
    }
    pub(crate) const fn reports_dp(&self) -> bool {
        self.reports_dp
    }
}

#[cfg(any(test, feature = "workflow"))]
#[derive(Debug, PartialEq, Eq)]
struct WorkflowProfile {
    default_runtime: bool,
    http_fallback: bool,
    /// The gRPC wire accepts rank pins independently of its width report, as vLLM's does.
    grpc_dp_width_fallback: bool,
    grpc_ranks: Option<GrpcRanks>,
    zmq: Option<ZmqProfile>,
    http_probe: Option<HttpProbeProfile>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RuntimeProfile {
    runtime: RuntimeType,
    /// What `RuntimeType::as_str` answers; a parse also takes each of `aliases`, ASCII case ignored.
    name: &'static str,
    aliases: &'static [&'static str],
    encode_handoff: Option<EncodeHandoff>,
    #[cfg(any(test, feature = "runtime"))]
    self_hosted: bool,
    /// The request fields the runtime's gRPC wire carries to partition its prefix cache.
    #[cfg(any(test, feature = "runtime"))]
    cache_partition_fields: &'static [&'static str],
    #[cfg(any(test, feature = "runtime"))]
    prefill_bootstrap: PrefillBootstrapPolicy,
    #[cfg(any(test, feature = "workflow"))]
    workflow: WorkflowProfile,
}

macro_rules! runtime_profiles {
    ($(
        RuntimeType::$variant:ident => {
            name: $name:literal,
            aliases: $aliases:expr,
            default_runtime: $default:expr,
            http_fallback: $http_fallback:expr,
            self_hosted: $self_hosted:expr,
            cache_partition_fields: $cache_partition:expr,
            encode_handoff: $handoff:expr,
            prefill_bootstrap: $bootstrap:ident,
            grpc_dp_width_fallback: $dp_fallback:expr,
            grpc_ranks: $grpc_ranks:expr,
            zmq: $zmq:expr,
            http_probe: $http:expr $(,)?
        }
    ),+ $(,)?) => {
        #[repr(usize)]
        enum ProfileSlot { $($variant,)+ }
        const PROFILE_COUNT: usize = 0 $(+ { let _ = ProfileSlot::$variant; 1 })+;
        const PROFILES: [RuntimeProfile; PROFILE_COUNT] = [
            $(RuntimeProfile {
                runtime: RuntimeType::$variant,
                name: $name,
                aliases: $aliases,
                encode_handoff: $handoff,
                #[cfg(any(test, feature = "runtime"))]
                self_hosted: $self_hosted,
                #[cfg(any(test, feature = "runtime"))]
                cache_partition_fields: $cache_partition,
                #[cfg(any(test, feature = "runtime"))]
                prefill_bootstrap: PrefillBootstrapPolicy::$bootstrap,
                #[cfg(any(test, feature = "workflow"))]
                workflow: WorkflowProfile {
                    default_runtime: $default,
                    http_fallback: $http_fallback,
                    grpc_dp_width_fallback: $dp_fallback,
                    grpc_ranks: $grpc_ranks,
                    zmq: $zmq,
                    http_probe: $http,
                },
            }),+
        ];
        impl RuntimeProfile {
            #[cfg(any(test, feature = "runtime"))]
            pub(crate) const COUNT: usize = PROFILE_COUNT;

            pub(crate) const fn of(runtime: RuntimeType) -> &'static Self {
                let slot = match runtime {
                    $(RuntimeType::$variant => ProfileSlot::$variant as usize,)+
                };
                &PROFILES[slot]
            }
        }
    };
}

runtime_profiles! {
    RuntimeType::Unspecified => {
        name: "unspecified",
        aliases: &[],
        default_runtime: false,
        http_fallback: false,
        self_hosted: true,
        cache_partition_fields: &[],
        encode_handoff: None,
        prefill_bootstrap: Always,
        grpc_dp_width_fallback: false,
        grpc_ranks: None,
        zmq: None,
        http_probe: None,
    },
    RuntimeType::Sglang => {
        name: "sglang",
        aliases: &[],
        default_runtime: true,
        http_fallback: false,
        self_hosted: true,
        cache_partition_fields: &["cache_salt", "extra_key"],
        encode_handoff: Some(EncodeHandoff::PreparedInput),
        prefill_bootstrap: Always,
        grpc_dp_width_fallback: false,
        grpc_ranks: Some(GrpcRanks { reach: 0, detection: 0 }),
        zmq: Some(ZmqProfile { order: 2, supports_disaggregation: false }),
        http_probe: Some(HttpProbeProfile {
            order: 1,
            owners: &["sglang", "nvidia"],
            path: "/server_info",
            legacy_path: Some("/get_server_info"),
            metadata: MetadataRead::InfoRoutes,
            reports_dp: true,
        }),
    },
    RuntimeType::Vllm => {
        name: "vllm",
        aliases: &[],
        default_runtime: false,
        http_fallback: false,
        self_hosted: true,
        cache_partition_fields: &["cache_salt"],
        encode_handoff: Some(EncodeHandoff::Push),
        prefill_bootstrap: MooncakeOnly,
        grpc_dp_width_fallback: true,
        grpc_ranks: Some(GrpcRanks { reach: 1, detection: 1 }),
        zmq: Some(ZmqProfile { order: 0, supports_disaggregation: false }),
        http_probe: Some(HttpProbeProfile {
            order: 0,
            owners: &["vllm"],
            path: "/version",
            legacy_path: None,
            metadata: MetadataRead::ModelListAndPath,
            reports_dp: false,
        }),
    },
    RuntimeType::Trtllm => {
        name: "trtllm",
        aliases: &["tensorrt-llm"],
        default_runtime: false,
        http_fallback: false,
        self_hosted: true,
        cache_partition_fields: &[],
        encode_handoff: None,
        prefill_bootstrap: Always,
        grpc_dp_width_fallback: false,
        grpc_ranks: Some(GrpcRanks { reach: 2, detection: 2 }),
        zmq: None,
        http_probe: None,
    },
    RuntimeType::Mlx => {
        name: "mlx",
        aliases: &[],
        default_runtime: false,
        http_fallback: false,
        self_hosted: true,
        cache_partition_fields: &[],
        encode_handoff: None,
        prefill_bootstrap: Always,
        grpc_dp_width_fallback: false,
        grpc_ranks: Some(GrpcRanks { reach: 3, detection: 4 }),
        zmq: None,
        http_probe: None,
    },
    RuntimeType::TokenSpeed => {
        name: "tokenspeed",
        aliases: &[],
        default_runtime: false,
        http_fallback: false,
        self_hosted: true,
        cache_partition_fields: &[],
        encode_handoff: Some(EncodeHandoff::Rendezvous),
        prefill_bootstrap: Always,
        grpc_dp_width_fallback: false,
        grpc_ranks: Some(GrpcRanks { reach: 4, detection: 3 }),
        zmq: Some(ZmqProfile { order: 1, supports_disaggregation: true }),
        http_probe: None,
    },
    RuntimeType::Generic => {
        name: "generic",
        aliases: &[],
        default_runtime: false,
        http_fallback: true,
        self_hosted: true,
        cache_partition_fields: &[],
        encode_handoff: None,
        prefill_bootstrap: Always,
        grpc_dp_width_fallback: false,
        grpc_ranks: None,
        zmq: None,
        http_probe: None,
    },
    RuntimeType::External => {
        name: "external",
        aliases: &[],
        default_runtime: false,
        http_fallback: false,
        self_hosted: false,
        cache_partition_fields: &[],
        encode_handoff: None,
        prefill_bootstrap: Always,
        grpc_dp_width_fallback: false,
        grpc_ranks: None,
        zmq: None,
        http_probe: None,
    },
}

impl RuntimeProfile {
    pub(crate) const fn encode_handoff(&self) -> Option<EncodeHandoff> {
        self.encode_handoff
    }
}

impl RuntimeType {
    /// Static string form, identical to `Display`. For hot-path metric labels
    /// that must avoid per-call allocation/interning.
    pub fn as_str(self) -> &'static str {
        RuntimeProfile::of(self).name
    }
}

impl std::fmt::Display for RuntimeType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for RuntimeType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        PROFILES
            .iter()
            .find(|profile| {
                std::iter::once(&profile.name)
                    .chain(profile.aliases)
                    .any(|name| s.eq_ignore_ascii_case(name))
            })
            .map(|profile| profile.runtime)
            .ok_or_else(|| format!("Unknown runtime type: {s}"))
    }
}

#[cfg(any(test, feature = "runtime"))]
impl RuntimeProfile {
    pub(crate) const fn is_self_hosted(&self) -> bool {
        self.self_hosted
    }

    pub(crate) const fn prefill_bootstrap_policy(&self) -> PrefillBootstrapPolicy {
        self.prefill_bootstrap
    }

    pub(crate) const fn cache_partition_fields(&self) -> &'static [&'static str] {
        self.cache_partition_fields
    }
}

#[cfg(any(test, feature = "workflow"))]
impl RuntimeProfile {
    pub(crate) const fn all() -> &'static [Self] {
        &PROFILES
    }

    pub(crate) const fn runtime(&self) -> RuntimeType {
        self.runtime
    }

    pub(crate) fn by_str(id: &str) -> Option<&'static Self> {
        PROFILES.iter().find(|profile| profile.name == id)
    }

    pub(crate) const fn default_runtime() -> RuntimeType {
        let (mut found, mut count, mut i) = (PROFILES[0].runtime, 0usize, 0);
        while i < PROFILES.len() {
            if PROFILES[i].workflow.default_runtime {
                found = PROFILES[i].runtime;
                count += 1;
            }
            i += 1;
        }
        assert!(count == 1, "expected exactly one default runtime");
        found
    }

    pub(crate) const fn http_fallback_runtime() -> RuntimeType {
        let (mut found, mut count, mut i) = (PROFILES[0].runtime, 0usize, 0);
        while i < PROFILES.len() {
            if PROFILES[i].workflow.http_fallback {
                found = PROFILES[i].runtime;
                count += 1;
            }
            i += 1;
        }
        assert!(count == 1, "expected exactly one HTTP fallback runtime");
        found
    }

    pub(crate) const fn supports_grpc_dp_width_fallback(&self) -> bool {
        self.workflow.grpc_dp_width_fallback
    }

    pub(crate) const fn zmq(&self) -> Option<ZmqProfile> {
        self.workflow.zmq
    }

    pub(crate) const fn http_probe(&self) -> Option<&HttpProbeProfile> {
        self.workflow.http_probe.as_ref()
    }

    pub(crate) const fn http_probe_count() -> usize {
        let (mut count, mut i) = (0, 0);
        while i < PROFILES.len() {
            count += PROFILES[i].workflow.http_probe.is_some() as usize;
            i += 1;
        }
        count
    }

    pub(crate) const fn grpc_runtime_count() -> usize {
        let (mut count, mut i) = (0, 0);
        while i < PROFILES.len() {
            count += PROFILES[i].workflow.grpc_ranks.is_some() as usize;
            i += 1;
        }
        count
    }

    const fn ordered_grpc_runtimes<const N: usize>(order: GrpcOrder) -> [RuntimeType; N] {
        let (mut out, mut seen, mut i) = ([Self::default_runtime(); N], [false; N], 0);
        while i < PROFILES.len() {
            if let Some(ranks) = PROFILES[i].workflow.grpc_ranks {
                let idx = match order {
                    GrpcOrder::Reach => ranks.reach,
                    GrpcOrder::Detection => ranks.detection,
                } as usize;
                assert!(idx < N && !seen[idx], "invalid gRPC runtime rank");
                out[idx] = PROFILES[i].runtime;
                seen[idx] = true;
            }
            i += 1;
        }
        let mut k = 0;
        while k < N {
            assert!(seen[k], "gap in gRPC runtime ranks");
            k += 1;
        }
        out
    }

    pub(crate) const fn grpc_reach_runtimes<const N: usize>() -> [RuntimeType; N] {
        Self::ordered_grpc_runtimes(GrpcOrder::Reach)
    }

    pub(crate) const fn grpc_detection_runtimes<const N: usize>() -> [RuntimeType; N] {
        Self::ordered_grpc_runtimes(GrpcOrder::Detection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_runtime_profile_round_trips_by_variant_and_canonical_name() {
        for profile in RuntimeProfile::all() {
            let runtime = profile.runtime();
            assert_eq!(RuntimeProfile::of(runtime), profile);
            assert_eq!(RuntimeProfile::by_str(runtime.as_str()), Some(profile));
            assert_eq!(
                RuntimeProfile::by_str(&runtime.as_str().to_uppercase()),
                None
            );
        }
        assert_eq!(RuntimeProfile::all().len(), 8);
        assert_eq!(RuntimeProfile::by_str("unknown"), None);
    }

    #[test]
    fn runtime_names_display_and_parse_back_in_any_case() {
        let named = [
            (RuntimeType::Unspecified, "unspecified"),
            (RuntimeType::Sglang, "sglang"),
            (RuntimeType::Vllm, "vllm"),
            (RuntimeType::Trtllm, "trtllm"),
            (RuntimeType::Mlx, "mlx"),
            (RuntimeType::TokenSpeed, "tokenspeed"),
            (RuntimeType::Generic, "generic"),
            (RuntimeType::External, "external"),
        ];
        assert_eq!(named.len(), RuntimeProfile::COUNT);
        for (runtime, name) in named {
            assert_eq!(runtime.as_str(), name);
            assert_eq!(runtime.to_string(), name);
            assert_eq!(name.parse(), Ok(runtime));
            assert_eq!(name.to_uppercase().parse(), Ok(runtime));
        }
        assert_eq!("TensorRT-LLM".parse(), Ok(RuntimeType::Trtllm));
        assert_eq!(
            "tensorrt".parse::<RuntimeType>(),
            Err("Unknown runtime type: tensorrt".to_owned())
        );
    }

    #[test]
    fn runtime_profiles_match_expected_capabilities_and_ordering() {
        assert_eq!(RuntimeProfile::default_runtime(), RuntimeType::Sglang);
        assert_eq!(
            RuntimeProfile::http_fallback_runtime(),
            RuntimeType::Generic
        );
        assert!(!RuntimeProfile::of(RuntimeType::External).is_self_hosted());
        for profile in RuntimeProfile::all() {
            assert_eq!(
                profile.is_self_hosted(),
                profile.runtime() != RuntimeType::External
            );
            assert_eq!(
                profile.supports_grpc_dp_width_fallback(),
                profile.runtime() == RuntimeType::Vllm
            );
            assert_eq!(
                profile.prefill_bootstrap_policy(),
                if profile.runtime() == RuntimeType::Vllm {
                    PrefillBootstrapPolicy::MooncakeOnly
                } else {
                    PrefillBootstrapPolicy::Always
                }
            );
        }
        assert_eq!(
            RuntimeProfile::grpc_reach_runtimes::<{ RuntimeProfile::grpc_runtime_count() }>(),
            [
                RuntimeType::Sglang,
                RuntimeType::Vllm,
                RuntimeType::Trtllm,
                RuntimeType::Mlx,
                RuntimeType::TokenSpeed,
            ]
        );
        assert_eq!(
            RuntimeProfile::grpc_detection_runtimes::<{ RuntimeProfile::grpc_runtime_count() }>(),
            [
                RuntimeType::Sglang,
                RuntimeType::Vllm,
                RuntimeType::Trtllm,
                RuntimeType::TokenSpeed,
                RuntimeType::Mlx,
            ]
        );
        assert_eq!(
            RuntimeProfile::of(RuntimeType::Sglang).encode_handoff(),
            Some(EncodeHandoff::PreparedInput)
        );
        assert_eq!(
            RuntimeProfile::of(RuntimeType::Vllm).encode_handoff(),
            Some(EncodeHandoff::Push)
        );
        assert_eq!(
            RuntimeProfile::of(RuntimeType::TokenSpeed).encode_handoff(),
            Some(EncodeHandoff::Rendezvous)
        );
        let zmq_vllm = RuntimeProfile::of(RuntimeType::Vllm)
            .zmq()
            .expect("vLLM ZMQ profile");
        let zmq_ts = RuntimeProfile::of(RuntimeType::TokenSpeed)
            .zmq()
            .expect("TokenSpeed ZMQ profile");
        let zmq_sglang = RuntimeProfile::of(RuntimeType::Sglang)
            .zmq()
            .expect("SGLang ZMQ profile");
        assert_eq!(
            (zmq_vllm.order(), zmq_vllm.supports_disaggregation()),
            (0, false)
        );
        assert_eq!(
            (zmq_ts.order(), zmq_ts.supports_disaggregation()),
            (1, true)
        );
        assert_eq!(
            (zmq_sglang.order(), zmq_sglang.supports_disaggregation()),
            (2, false)
        );
        assert_eq!(
            RuntimeProfile::of(RuntimeType::Sglang).cache_partition_fields(),
            ["cache_salt", "extra_key"]
        );
        assert_eq!(
            RuntimeProfile::of(RuntimeType::Vllm).cache_partition_fields(),
            ["cache_salt"]
        );
        assert_eq!(RuntimeProfile::http_probe_count(), 2);
        let vllm_http = RuntimeProfile::of(RuntimeType::Vllm)
            .http_probe()
            .expect("vLLM HTTP probe");
        assert_eq!(
            (
                vllm_http.order(),
                vllm_http.owners(),
                vllm_http.path(),
                vllm_http.legacy_path(),
                vllm_http.metadata(),
                vllm_http.reports_dp()
            ),
            (
                0,
                &["vllm"][..],
                "/version",
                None,
                MetadataRead::ModelListAndPath,
                false
            )
        );
        let sglang_http = RuntimeProfile::of(RuntimeType::Sglang)
            .http_probe()
            .expect("SGLang HTTP probe");
        assert_eq!(
            (
                sglang_http.order(),
                sglang_http.owners(),
                sglang_http.path(),
                sglang_http.legacy_path(),
                sglang_http.metadata(),
                sglang_http.reports_dp()
            ),
            (
                1,
                &["sglang", "nvidia"][..],
                "/server_info",
                Some("/get_server_info"),
                MetadataRead::InfoRoutes,
                true
            )
        );
    }
}
