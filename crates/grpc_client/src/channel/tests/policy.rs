use std::collections::{HashMap, HashSet};

use smg_worker::{
    connection::{
        backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        http_client::STALE_POOL_TLS_POLICY,
    },
    inference_pool::InferencePoolKey,
};
use tonic::body::Body;

use super::*;

#[test]
fn a_retired_decode_takes_precedence_over_a_stale_tls_policy() {
    let pool = InferencePoolKey::new("ml", "workers").expect("a pool");
    let registry = Arc::new(PoolBackendTlsRegistry::new());
    registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
    let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&registry), pool);
    let dial = EngineDial::default().with_policy_guard(Some(guard));
    let mut live =
        Channel::unconnected_with("grpc://localhost:8000", DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("a plaintext channel");
    let mut retired = live.clone();
    live.add_send_check(|| Ok(()));
    retired.add_send_check(|| Err("retired"));
    let check = |channel: &Channel| {
        channel
            .policy
            .as_ref()
            .expect("combined send policy")
            .check()
    };
    assert_eq!(check(&live), Ok(()));
    registry.replace(HashMap::new());
    assert_eq!(check(&live), Err(STALE_POOL_TLS_POLICY));
    assert_eq!(check(&retired), Err("retired"));
}

#[tokio::test]
async fn a_call_waiting_for_a_connection_rechecks_plaintext_before_sending() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let pool = InferencePoolKey::new("ml", "workers").expect("a pool");
    let url = peer.url.replacen("http://", "grpc://", 1);
    for key in [Some("worker-key"), None] {
        let registry = Arc::new(PoolBackendTlsRegistry::new());
        registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
        let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&registry), pool.clone());
        let dial = EngineDial::for_key(key).with_policy_guard(Some(guard));
        let channel = Channel::unconnected_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("a plaintext channel");
        let held = channel.shared.dial.lock().await;
        let mut send = channel
            .clone()
            .call(request("/service/Abort", Body::empty()));
        assert!(futures::poll!(&mut send).is_pending());
        registry.replace(HashMap::new());
        drop(held);
        let error = send.await.expect_err("sent after revocation");
        let status = tonic::Status::from_error(error);
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert_eq!(status.message(), STALE_POOL_TLS_POLICY);
        assert_eq!(peer.requests.load(Ordering::SeqCst), 0);
    }
    peer.stop().await;
}
