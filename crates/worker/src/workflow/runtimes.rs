use crate::identity::basic::RuntimeType;

pub(super) struct ZmqRuntime {
    runtime: RuntimeType,
    pub(super) supports_disaggregation: bool,
}

const ZMQ_RUNTIMES: [ZmqRuntime; 3] = [
    ZmqRuntime {
        runtime: RuntimeType::Vllm,
        supports_disaggregation: false,
    },
    ZmqRuntime {
        runtime: RuntimeType::TokenSpeed,
        supports_disaggregation: true,
    },
    ZmqRuntime {
        runtime: RuntimeType::Sglang,
        supports_disaggregation: false,
    },
];

pub(super) fn zmq_runtime(runtime: RuntimeType) -> Option<&'static ZmqRuntime> {
    ZMQ_RUNTIMES.iter().find(|row| row.runtime == runtime)
}

pub(super) fn zmq_runtime_names() -> String {
    let [first, second, last] = ZMQ_RUNTIMES.map(|row| row.runtime.as_str());
    format!("{first}, {second} and {last}")
}

pub(super) struct HttpRuntime {
    pub(super) runtime: RuntimeType,
    pub(super) owners: &'static [&'static str],
    pub(super) path: &'static str,
    pub(super) legacy_path: Option<&'static str>,
    pub(super) metadata: MetadataRead,
    pub(super) reports_dp: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MetadataRead {
    /// The server's and the model's info routes (each under its older spelling too), then the
    /// model list for what they left open. Also how a runtime with no row is read.
    InfoRoutes,
    ModelListAndPath,
}

/// Where two rows' paths both answer, the worker runs the earlier row's runtime: a later row's path
/// may be served by an earlier row's runtime too.
pub(super) const HTTP_RUNTIMES: [HttpRuntime; 2] = [
    HttpRuntime {
        runtime: RuntimeType::Vllm,
        owners: &["vllm"],
        path: "/version",
        legacy_path: None,
        metadata: MetadataRead::ModelListAndPath,
        reports_dp: false,
    },
    HttpRuntime {
        runtime: RuntimeType::Sglang,
        owners: &["sglang", "nvidia"],
        path: "/server_info",
        legacy_path: Some("/get_server_info"),
        metadata: MetadataRead::InfoRoutes,
        reports_dp: true,
    },
];

pub(super) const GRPC_RUNTIMES: [RuntimeType; 5] = [
    RuntimeType::Sglang,
    RuntimeType::Vllm,
    RuntimeType::Trtllm,
    RuntimeType::Mlx,
    RuntimeType::TokenSpeed,
];

/// The runtimes a gRPC detection asks one after another, in that order. The same five as
/// [`GRPC_RUNTIMES`], the last two swapped; each list's failure text follows its own order.
pub(super) const GRPC_DETECTION_ORDER: [RuntimeType; 5] = [
    RuntimeType::Sglang,
    RuntimeType::Vllm,
    RuntimeType::Trtllm,
    RuntimeType::TokenSpeed,
    RuntimeType::Mlx,
];

pub(super) const DEFAULT_RUNTIME: RuntimeType = RuntimeType::Sglang;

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
