use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};

use futures::StreamExt;
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{transport, Code, Request};
use tonic_health::pb::{health_client::HealthClient, health_server::HealthServer};

use super::*;

fn instance_id<T>(response: &Response<T>) -> Option<&str> {
    response
        .metadata()
        .get(INSTANCE_ID_METADATA_KEY)
        .and_then(|value| value.to_str().ok())
}

#[tokio::test]
async fn watch_rejects_unknown_service_before_opening_a_stream() {
    let probes = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&probes);
    let reporter = HealthReporter::new(
        &["", "svc.known"],
        Arc::new(move || {
            count.fetch_add(1, Ordering::Relaxed);
            true
        }),
    );

    let watch_err = match reporter
        .watch(Request::new(HealthCheckRequest {
            service: "svc.unknown".to_string(),
        }))
        .await
    {
        Ok(_) => panic!("watch must fail immediately for an unregistered service"),
        Err(status) => status,
    };
    assert_eq!(watch_err.code(), Code::NotFound);
    assert!(
        watch_err.message().contains("svc.unknown"),
        "unexpected message: {}",
        watch_err.message()
    );

    let check_err = reporter
        .check(Request::new(HealthCheckRequest {
            service: "svc.unknown".to_string(),
        }))
        .await
        .expect_err("check must reject an unregistered service");
    assert_eq!(check_err.code(), Code::NotFound);
    assert!(
        check_err.message().contains("svc.unknown"),
        "unexpected message: {}",
        check_err.message()
    );
    assert_eq!(
        probes.load(Ordering::Relaxed),
        0,
        "unknown service checks must not invoke the serving predicate"
    );
}

#[tokio::test(start_paused = true)]
async fn watch_emits_instance_id_and_tracks_serving_transitions_without_duplicates() {
    let serving = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&serving);
    let reporter = HealthReporter::new(
        &["", "svc.known"],
        Arc::new(move || flag.load(Ordering::Relaxed)),
    );
    let other = HealthReporter::new(&["", "svc.known"], Arc::new(|| true));

    let check_resp = reporter
        .check(Request::new(HealthCheckRequest {
            service: String::new(),
        }))
        .await
        .expect("check empty service");
    assert_eq!(
        check_resp.get_ref().status,
        ServingStatus::NotServing as i32
    );
    let expected_id = instance_id(&check_resp)
        .expect("check response must include smg-instance-id")
        .to_owned();

    let watch_resp = reporter
        .watch(Request::new(HealthCheckRequest {
            service: "svc.known".to_string(),
        }))
        .await
        .expect("watch known service");
    assert_eq!(instance_id(&watch_resp), Some(expected_id.as_str()));

    let other_watch = other
        .watch(Request::new(HealthCheckRequest {
            service: String::new(),
        }))
        .await
        .expect("watch other reporter");
    let other_id = instance_id(&other_watch).expect("other watch must include smg-instance-id");
    assert_ne!(other_id, expected_id);

    let mut stream = watch_resp.into_inner();
    let first = tokio::time::timeout(Duration::from_millis(1), stream.next())
        .await
        .expect("first watch status must arrive without waiting for the poll interval")
        .expect("watch stream must yield initial status")
        .expect("initial status must be Ok");
    assert_eq!(first.status, ServingStatus::NotServing as i32);

    assert!(
        tokio::time::timeout(HEALTH_WATCH_INTERVAL * 3, stream.next())
            .await
            .is_err(),
        "unchanged serving state must not emit duplicate watch responses"
    );

    serving.store(true, Ordering::Relaxed);
    let second = tokio::time::timeout(HEALTH_WATCH_INTERVAL * 2, stream.next())
        .await
        .expect("watch must observe Serving transition")
        .expect("stream stays open")
        .expect("Serving update must be Ok");
    assert_eq!(second.status, ServingStatus::Serving as i32);

    let known_check = reporter
        .check(Request::new(HealthCheckRequest {
            service: "svc.known".to_string(),
        }))
        .await
        .expect("check known service");
    assert_eq!(known_check.get_ref().status, ServingStatus::Serving as i32);

    serving.store(false, Ordering::Relaxed);
    let third = tokio::time::timeout(HEALTH_WATCH_INTERVAL * 2, stream.next())
        .await
        .expect("watch must observe NotServing transition")
        .expect("stream stays open")
        .expect("NotServing update must be Ok");
    assert_eq!(third.status, ServingStatus::NotServing as i32);
}

#[tokio::test]
async fn watch_over_grpc_rejects_unknown_service_and_carries_instance_id_on_known() {
    let reporter = HealthReporter::new(&["", "svc.known"], Arc::new(|| true));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let server = tokio::spawn(
        transport::Server::builder()
            .add_service(HealthServer::new(reporter))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );

    let mut client = HealthClient::new(crate::testing::grpc_channel(addr.to_string()).await);
    let check_resp = client
        .check(HealthCheckRequest {
            service: String::new(),
        })
        .await
        .expect("grpc check");
    let expected_id = instance_id(&check_resp)
        .expect("grpc check must include smg-instance-id")
        .to_owned();
    assert_eq!(check_resp.get_ref().status, ServingStatus::Serving as i32);

    let unknown_err = client
        .watch(HealthCheckRequest {
            service: "svc.unknown".to_string(),
        })
        .await
        .expect_err("grpc watch must fail immediately on unknown service");
    assert_eq!(unknown_err.code(), Code::NotFound);
    assert!(
        unknown_err.message().contains("svc.unknown"),
        "unexpected wire message: {}",
        unknown_err.message()
    );

    let watch_resp = client
        .watch(HealthCheckRequest {
            service: "svc.known".to_string(),
        })
        .await
        .expect("grpc watch on known service");
    assert_eq!(instance_id(&watch_resp), Some(expected_id.as_str()));

    let mut stream = watch_resp.into_inner();
    let initial = tokio::time::timeout(Duration::from_secs(2), stream.message())
        .await
        .expect("initial grpc watch message within 2s")
        .expect("initial grpc watch message")
        .expect("stream yielded message");
    assert_eq!(initial.status, ServingStatus::Serving as i32);

    server.abort();
}
