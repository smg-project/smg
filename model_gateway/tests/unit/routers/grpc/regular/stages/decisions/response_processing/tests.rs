use std::{sync::Arc, time::Instant};

use smg_worker::{identity::basic::Worker, test_support::no_health_check};

use super::*;
use crate::routers::grpc::{
    backend_client::BasicWorkerBuilder,
    proto_wrapper::ENGINE_ERROR_MESSAGE,
    regular::streaming::tests::eof::failed_stream,
    testing::{call_ended, PeerEnd},
};

#[tokio::test]
async fn a_score_lost_with_its_connection_takes_the_worker_out() {
    let question = DecisionQuestionSpec {
        label_ids: vec![1, 2],
        input_tokens: 4,
    };
    for (status, out) in [
        (call_ended(PeerEnd::Dies).await, true),
        (tonic::Status::internal(ENGINE_ERROR_MESSAGE), false),
    ] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://engine:1")
                .health_config(no_health_check())
                .build(),
        );
        let (stream, engine) = failed_stream(status).await;
        let result = ExecutionResult::Single {
            stream: stream.tracked(Arc::clone(&worker), 4, false),
            dispatch_start: Instant::now(),
        };
        assert!(collect_score(result, &question).await.is_err());
        assert_eq!(worker.is_available(), !out);
        engine.abort();
    }
}
