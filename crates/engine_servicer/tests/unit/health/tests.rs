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

#[tokio::test(start_paused = true)]
async fn watch_reports_service_unknown_and_stays_open_for_unknown_service() {
    let probes = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&probes);
    let reporter = HealthReporter::new(
        &["", "svc.known"],
        Arc::new(move || {
            count.fetch_add(1, Ordering::Relaxed);
            true
        }),
    );

    let watch_resp = reporter
        .watch(Request::new(HealthCheckRequest {
            service: "svc.unknown".to_string(),
        }))
        .await
        .expect("watch must stay open for an unregistered service");
    let watch_id = instance_id(&watch_resp)
        .expect("unknown-service watch response must include smg-instance-id")
        .to_owned();

    let mut stream = watch_resp.into_inner();
    let first = tokio::time::timeout(Duration::from_millis(1), stream.next())
        .await
        .expect("SERVICE_UNKNOWN must arrive immediately")
        .expect("watch stream must yield an initial item")
        .expect("unknown-service watch item must be Ok, not an RPC error");
    assert_eq!(first.status, ServingStatus::ServiceUnknown as i32);

    assert!(
        tokio::time::timeout(HEALTH_WATCH_INTERVAL * 3, stream.next())
            .await
            .is_err(),
        "unknown-service watch stream must stay open without emitting further messages"
    );

    let check_err = reporter
        .check(Request::new(HealthCheckRequest {
            service: "svc.unknown".to_string(),
        }))
        .await
        .expect_err("unary check must reject an unregistered service");
    assert_eq!(check_err.code(), Code::NotFound);
    assert!(
        check_err.message().contains("svc.unknown"),
        "unexpected message: {}",
        check_err.message()
    );
    assert_eq!(
        probes.load(Ordering::Relaxed),
        0,
        "unknown-service check and watch must not invoke the serving predicate"
    );

    let known_check = reporter
        .check(Request::new(HealthCheckRequest {
            service: String::new(),
        }))
        .await
        .expect("check empty service");
    assert_eq!(instance_id(&known_check), Some(watch_id.as_str()));
}

#[tokio::test(start_paused = true)]
async fn watch_emits_instance_id_and_tracks_serving_transitions_without_duplicates() {
    let serving = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&serving);
    let reporter = HealthReporter::new(
        &["", "svc.known"],
        Arc::new(move || flag.load(Ordering::Relaxed)),
    );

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
async fn watch_over_grpc_reports_service_unknown_and_carries_instance_id() {
    let probes = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&probes);
    let reporter = HealthReporter::new(
        &["", "svc.known"],
        Arc::new(move || {
            count.fetch_add(1, Ordering::Relaxed);
            true
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let server = tokio::spawn(
        transport::Server::builder()
            .add_service(HealthServer::new(reporter))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );

    let mut client = HealthClient::new(crate::testing::grpc_channel(addr.to_string()).await);
    let unknown_resp = client
        .watch(HealthCheckRequest {
            service: "svc.unknown".to_string(),
        })
        .await
        .expect("grpc watch must stay open for an unknown service");
    let unknown_id = instance_id(&unknown_resp)
        .expect("grpc unknown-service watch must include smg-instance-id")
        .to_owned();
    let mut unknown_stream = unknown_resp.into_inner();
    let unknown_msg = tokio::time::timeout(Duration::from_secs(2), unknown_stream.message())
        .await
        .expect("SERVICE_UNKNOWN within 2s")
        .expect("grpc watch item must be Ok")
        .expect("grpc watch stream must yield SERVICE_UNKNOWN");
    assert_eq!(unknown_msg.status, ServingStatus::ServiceUnknown as i32);
    assert!(
        tokio::time::timeout(HEALTH_WATCH_INTERVAL * 2, unknown_stream.message())
            .await
            .is_err(),
        "grpc unknown-service watch stream must stay open without a second message"
    );
    assert_eq!(
        probes.load(Ordering::Relaxed),
        0,
        "grpc unknown-service watch must not invoke the serving predicate"
    );

    let check_err = client
        .check(HealthCheckRequest {
            service: "svc.unknown".to_string(),
        })
        .await
        .expect_err("grpc unary check must reject an unknown service");
    assert_eq!(check_err.code(), Code::NotFound);
    assert!(
        check_err.message().contains("svc.unknown"),
        "unexpected wire message: {}",
        check_err.message()
    );
    assert_eq!(probes.load(Ordering::Relaxed), 0);

    let check_resp = client
        .check(HealthCheckRequest {
            service: String::new(),
        })
        .await
        .expect("grpc check");
    assert_eq!(instance_id(&check_resp), Some(unknown_id.as_str()));
    assert_eq!(check_resp.get_ref().status, ServingStatus::Serving as i32);

    let watch_resp = client
        .watch(HealthCheckRequest {
            service: "svc.known".to_string(),
        })
        .await
        .expect("grpc watch on known service");
    assert_eq!(instance_id(&watch_resp), Some(unknown_id.as_str()));

    let mut stream = watch_resp.into_inner();
    let initial = tokio::time::timeout(Duration::from_secs(2), stream.message())
        .await
        .expect("initial grpc watch message within 2s")
        .expect("initial grpc watch message")
        .expect("stream yielded message");
    assert_eq!(initial.status, ServingStatus::Serving as i32);

    drop(unknown_stream);
    drop(stream);
    server.abort();
}
