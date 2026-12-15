use std::sync::Arc;

use smg_worker::test_support::BasicWorkerBuilder;

use super::{desired_state_of, drop_foreign_addresses, key, published, DiscoveryKind, TestHost};

/// A listed address meets another maker's row by host and port, whatever
/// scheme either states, and only the free address stays to register.
#[test]
fn a_listed_address_meets_another_makers_row_under_either_wire() {
    let (host, _jobs) = TestHost::applying();
    for url in ["grpc://10.0.0.1:8000", "http://10.0.0.2:8000"] {
        host.registry
            .register_or_replace(Arc::new(BasicWorkerBuilder::new(url).build()));
    }
    let mut desired = desired_state_of(&[
        published("10.0.0.1:8000", "bare-over-grpc"),
        published("10.0.0.2:8000", "bare-over-http"),
        published("http://10.0.0.1:8000", "http-over-grpc"),
        published("10.0.0.3:8000", "free"),
    ]);

    drop_foreign_addresses(&mut desired, host.as_ref(), DiscoveryKind::File);

    let left: Vec<&str> = desired
        .workers
        .values()
        .map(|worker| worker.discovery_id.as_str())
        .collect();
    assert_eq!(left, ["free"]);
    assert!(desired.workers.contains_key(&key("10.0.0.3:8000")));
}
