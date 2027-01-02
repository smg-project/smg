pub(super) use crate::runtime_profile::MetadataRead;
use crate::{identity::basic::RuntimeType, runtime_profile::RuntimeProfile};

pub(super) struct ZmqRuntime {
    pub(super) supports_disaggregation: bool,
}

pub(super) fn zmq_runtime(runtime: RuntimeType) -> Option<ZmqRuntime> {
    RuntimeProfile::of(runtime).zmq().map(|zmq| ZmqRuntime {
        supports_disaggregation: zmq.supports_disaggregation(),
    })
}

pub(super) fn zmq_runtime_names() -> String {
    let mut rows: Vec<(u8, &'static str)> = RuntimeProfile::all()
        .iter()
        .filter_map(|p| p.zmq().map(|z| (z.order(), p.runtime().as_str())))
        .collect();
    rows.sort_by_key(|(order, _)| *order);
    let names: Vec<&str> = rows.into_iter().map(|(_, name)| name).collect();
    match names.as_slice() {
        [] => String::new(),
        [only] => (*only).to_string(),
        [head @ .., last] => format!("{} and {last}", head.join(", ")),
    }
}

#[derive(Clone, Copy)]
pub(super) struct HttpRuntime {
    pub(super) runtime: RuntimeType,
    pub(super) owners: &'static [&'static str],
    pub(super) path: &'static str,
    pub(super) legacy_path: Option<&'static str>,
    pub(super) metadata: MetadataRead,
    pub(super) reports_dp: bool,
}

const HTTP_RUNTIME_COUNT: usize = RuntimeProfile::http_probe_count();
const GRPC_RUNTIME_COUNT: usize = RuntimeProfile::grpc_runtime_count();

const fn build_http_runtimes() -> [HttpRuntime; HTTP_RUNTIME_COUNT] {
    let profiles = RuntimeProfile::all();
    let mut out = [HttpRuntime {
        runtime: RuntimeProfile::default_runtime(),
        owners: &[],
        path: "",
        legacy_path: None,
        metadata: MetadataRead::InfoRoutes,
        reports_dp: false,
    }; HTTP_RUNTIME_COUNT];
    let mut seen = [false; HTTP_RUNTIME_COUNT];
    let mut i = 0;
    while i < profiles.len() {
        if let Some(probe) = profiles[i].http_probe() {
            let idx = probe.order() as usize;
            assert!(idx < HTTP_RUNTIME_COUNT, "HTTP probe order out of bounds");
            assert!(!seen[idx], "duplicate HTTP probe order");
            out[idx] = HttpRuntime {
                runtime: profiles[i].runtime(),
                owners: probe.owners(),
                path: probe.path(),
                legacy_path: probe.legacy_path(),
                metadata: probe.metadata(),
                reports_dp: probe.reports_dp(),
            };
            seen[idx] = true;
        }
        i += 1;
    }
    let mut k = 0;
    while k < HTTP_RUNTIME_COUNT {
        assert!(seen[k], "gap in HTTP probe order");
        k += 1;
    }
    out
}

/// Where two rows' paths both answer, the worker runs the earlier row's runtime: a later row's path
/// may be served by an earlier row's runtime too.
pub(super) const HTTP_RUNTIMES: [HttpRuntime; HTTP_RUNTIME_COUNT] = build_http_runtimes();

pub(super) const GRPC_RUNTIMES: [RuntimeType; GRPC_RUNTIME_COUNT] =
    RuntimeProfile::grpc_reach_runtimes();

/// The runtimes a gRPC detection asks one after another, in that order. The same five as
/// [`GRPC_RUNTIMES`], the last two swapped; each list's failure text follows its own order.
pub(super) const GRPC_DETECTION_ORDER: [RuntimeType; GRPC_RUNTIME_COUNT] =
    RuntimeProfile::grpc_detection_runtimes();

pub(super) const DEFAULT_RUNTIME: RuntimeType = RuntimeProfile::default_runtime();

pub(super) fn http_runtime(runtime_type: &str) -> Option<&'static HttpRuntime> {
    HTTP_RUNTIMES
        .iter()
        .find(|row| row.runtime.as_str() == runtime_type)
}

pub(super) fn reports_dp(runtime_type: &str) -> bool {
    http_runtime(runtime_type).is_some_and(|row| row.reports_dp)
}

pub(super) fn runtime_of_owner(owner: &str) -> Option<RuntimeType> {
    HTTP_RUNTIMES
        .iter()
        .find(|row| row.owners.contains(&owner))
        .map(|row| row.runtime)
}

pub(super) fn listed(runtimes: &[RuntimeType]) -> String {
    runtimes
        .iter()
        .map(|runtime| runtime.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_owner_names_the_runtime_of_its_row() {
        for row in &HTTP_RUNTIMES {
            for owner in row.owners {
                assert_eq!(runtime_of_owner(owner), Some(row.runtime), "{owner}");
            }
        }
        assert_eq!(runtime_of_owner("self_hosted"), None);
    }

    #[test]
    fn the_two_grpc_lists_hold_the_same_runtimes() {
        let sorted = |runtimes: &[RuntimeType]| {
            let mut ids: Vec<&str> = runtimes.iter().map(|runtime| runtime.as_str()).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        };
        assert_eq!(sorted(&GRPC_RUNTIMES), sorted(&GRPC_DETECTION_ORDER));
        assert_eq!(sorted(&GRPC_RUNTIMES).len(), GRPC_RUNTIMES.len());
    }

    #[test]
    fn grpc_lists_preserve_exact_reach_and_detection_order() {
        assert_eq!(
            GRPC_RUNTIMES,
            [
                RuntimeType::Sglang,
                RuntimeType::Vllm,
                RuntimeType::Trtllm,
                RuntimeType::Mlx,
                RuntimeType::TokenSpeed,
            ]
        );
        assert_eq!(
            GRPC_DETECTION_ORDER,
            [
                RuntimeType::Sglang,
                RuntimeType::Vllm,
                RuntimeType::Trtllm,
                RuntimeType::TokenSpeed,
                RuntimeType::Mlx,
            ]
        );
    }

    #[test]
    fn a_list_is_named_in_its_own_order() {
        let listed_ids = listed(&GRPC_DETECTION_ORDER);
        let ids: Vec<&str> = listed_ids.split(", ").collect();
        assert_eq!(ids.len(), GRPC_DETECTION_ORDER.len());
        for (id, runtime) in ids.iter().zip(GRPC_DETECTION_ORDER) {
            assert_eq!(*id, runtime.as_str());
        }
    }

    #[test]
    fn a_row_is_found_by_its_runtimes_id() {
        for row in &HTTP_RUNTIMES {
            let found = http_runtime(row.runtime.as_str()).map(|found| found.runtime);
            assert_eq!(found, Some(row.runtime));
            assert!(http_runtime(&row.runtime.as_str().to_uppercase()).is_none());
        }
        assert!(http_runtime("a-runtime-with-no-row").is_none());
        let default = http_runtime(DEFAULT_RUNTIME.as_str()).map(|row| row.metadata);
        assert_eq!(default, Some(MetadataRead::InfoRoutes));
    }

    #[test]
    fn a_runtime_reports_its_dp_size_where_its_row_says_so() {
        for row in &HTTP_RUNTIMES {
            assert_eq!(reports_dp(row.runtime.as_str()), row.reports_dp);
        }
        assert!(!reports_dp("a-runtime-with-no-row"));
        assert!(HTTP_RUNTIMES.iter().any(|row| row.reports_dp));
    }
}
