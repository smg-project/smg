//! Static per-runtime capabilities for the worker crate.
//!
//! Each `RuntimeType` fills one row of [`PROFILES`] via `runtime_profiles!`, so adding a runtime
//! requires deciding every static worker capability here instead of updating scattered matches.

use crate::worker::RuntimeType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncodeHandoffKind {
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
pub(crate) struct ZmqProfile {
    order: u8,
    supports_disaggregation: bool,
}

#[cfg(any(test, feature = "workflow"))]
impl ZmqProfile {
    const fn new(order: u8, supports_disaggregation: bool) -> Self {
        Self {
            order,
            supports_disaggregation,
        }
    }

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
    const fn new(
        order: u8,
        owners: &'static [&'static str],
        path: &'static str,
        legacy_path: Option<&'static str>,
        metadata: MetadataRead,
        reports_dp: bool,
    ) -> Self {
        Self {
            order,
            owners,
            path,
            legacy_path,
            metadata,
            reports_dp,
        }
    }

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
    runtime: RuntimeType,
    default_runtime: bool,
    grpc_dp_width_fallback: bool,
    grpc_ranks: Option<(u8, u8)>,
    zmq: Option<ZmqProfile>,
    http_probe: Option<HttpProbeProfile>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RuntimeProfile {
    encode_handoff: Option<EncodeHandoffKind>,
    #[cfg(any(test, feature = "runtime"))]
    self_hosted: bool,
    #[cfg(any(test, feature = "runtime"))]
    prefill_bootstrap: PrefillBootstrapPolicy,
    #[cfg(any(test, feature = "workflow"))]
    workflow: WorkflowProfile,
}

macro_rules! runtime_profiles {
    ($(
        RuntimeType::$variant:ident => (
            $default:expr,
            $self_hosted:expr,
            $handoff:expr,
            $bootstrap:ident,
            $dp_fallback:expr,
            $grpc_ranks:expr,
            $zmq:expr,
            $http:expr $(,)?
        )
    ),+ $(,)?) => {
        #[repr(usize)]
        enum ProfileSlot { $($variant,)+ }
        const PROFILE_COUNT: usize = 0 $(+ { let _ = ProfileSlot::$variant; 1 })+;
        const PROFILES: [RuntimeProfile; PROFILE_COUNT] = [
            $(RuntimeProfile {
                encode_handoff: $handoff,
                #[cfg(any(test, feature = "runtime"))]
                self_hosted: $self_hosted,
                #[cfg(any(test, feature = "runtime"))]
                prefill_bootstrap: PrefillBootstrapPolicy::$bootstrap,
                #[cfg(any(test, feature = "workflow"))]
                workflow: WorkflowProfile {
                    runtime: RuntimeType::$variant,
                    default_runtime: $default,
                    grpc_dp_width_fallback: $dp_fallback,
                    grpc_ranks: $grpc_ranks,
                    zmq: $zmq,
                    http_probe: $http,
                },
            }),+
        ];
        impl RuntimeProfile {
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
    RuntimeType::Unspecified => (false, true, None, Always, false, None, None, None),
    RuntimeType::Sglang => (
        true,
        true,
        Some(EncodeHandoffKind::PreparedInput),
        Always,
        false,
        Some((0, 0)),
        Some(ZmqProfile::new(2, false)),
        Some(HttpProbeProfile::new(1, &["sglang", "nvidia"], "/server_info", Some("/get_server_info"), MetadataRead::InfoRoutes, true)),
    ),
    RuntimeType::Vllm => (
        false,
        true,
        Some(EncodeHandoffKind::Push),
        MooncakeOnly,
        true,
        Some((1, 1)),
        Some(ZmqProfile::new(0, false)),
        Some(HttpProbeProfile::new(0, &["vllm"], "/version", None, MetadataRead::ModelListAndPath, false)),
    ),
    RuntimeType::Trtllm => (false, true, None, Always, false, Some((2, 2)), None, None),
    RuntimeType::Mlx => (false, true, None, Always, false, Some((3, 4)), None, None),
    RuntimeType::TokenSpeed => (false, true, Some(EncodeHandoffKind::Rendezvous), Always, false, Some((4, 3)), Some(ZmqProfile::new(1, true)), None),
    RuntimeType::Generic => (false, true, None, Always, false, None, None, None),
    RuntimeType::External => (false, false, None, Always, false, None, None, None),
}

impl RuntimeProfile {
    pub(crate) const fn encode_handoff(&self) -> Option<EncodeHandoffKind> {
        self.encode_handoff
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
}

#[cfg(any(test, feature = "workflow"))]
impl RuntimeProfile {
    pub(crate) const fn all() -> &'static [Self] {
        &PROFILES
    }

    pub(crate) const fn runtime(&self) -> RuntimeType {
        self.workflow.runtime
    }

    pub(crate) fn by_str(id: &str) -> Option<&'static Self> {
        PROFILES
            .iter()
            .find(|profile| profile.workflow.runtime.as_str() == id)
    }

    pub(crate) const fn default_runtime() -> RuntimeType {
        let (mut found, mut count, mut i) = (PROFILES[0].workflow.runtime, 0usize, 0);
        while i < PROFILES.len() {
            if PROFILES[i].workflow.default_runtime {
                found = PROFILES[i].workflow.runtime;
                count += 1;
            }
            i += 1;
        }
        assert!(count == 1, "expected exactly one default runtime");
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

    pub(crate) const fn ordered_grpc_runtimes<const N: usize>(detection: bool) -> [RuntimeType; N] {
        let (mut out, mut seen, mut i) = ([Self::default_runtime(); N], [false; N], 0);
        while i < PROFILES.len() {
            if let Some((rank, det_rank)) = PROFILES[i].workflow.grpc_ranks {
                let idx = if detection { det_rank } else { rank } as usize;
                assert!(idx < N && !seen[idx], "invalid gRPC runtime rank");
                out[idx] = PROFILES[i].workflow.runtime;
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
    fn runtime_profiles_match_expected_capabilities_and_ordering() {
        assert_eq!(RuntimeProfile::default_runtime(), RuntimeType::Sglang);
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
            RuntimeProfile::ordered_grpc_runtimes::<{ RuntimeProfile::grpc_runtime_count() }>(
                false
            ),
            [
                RuntimeType::Sglang,
                RuntimeType::Vllm,
                RuntimeType::Trtllm,
                RuntimeType::Mlx,
                RuntimeType::TokenSpeed,
            ]
        );
        assert_eq!(
            RuntimeProfile::ordered_grpc_runtimes::<{ RuntimeProfile::grpc_runtime_count() }>(true),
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
            Some(EncodeHandoffKind::PreparedInput)
        );
        assert_eq!(
            RuntimeProfile::of(RuntimeType::Vllm).encode_handoff(),
            Some(EncodeHandoffKind::Push)
        );
        assert_eq!(
            RuntimeProfile::of(RuntimeType::TokenSpeed).encode_handoff(),
            Some(EncodeHandoffKind::Rendezvous)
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
