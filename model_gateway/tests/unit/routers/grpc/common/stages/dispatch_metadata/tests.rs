use std::sync::Arc;

use smg_worker::identity::basic::{RuntimeType, Worker};

use super::*;
use crate::{
    observability::{
        logging::test_support::test_subscriber,
        selection_tag::{PickClass, DEEPEST_HOLDER, NOT_DEEPEST},
    },
    routers::grpc::{
        backend_client::BasicWorkerBuilder, context::ExecutionPlanKind,
        proto_wrapper::ProtoGenerateRequest,
    },
};

fn worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(BasicWorkerBuilder::new(url).build())
}

fn class(outcome: &'static str) -> PickClass {
    PickClass {
        selection: "cache-aware-default",
        outcome,
    }
}

#[tokio::test]
async fn an_attempt_carries_the_class_of_the_pick_that_chose_its_worker() {
    let plan = ExecutionPlan::generate(
        ExecutionPlanKind::Single,
        ProtoGenerateRequest::Vllm(Box::default()),
    );
    let (first, retry) = (worker("grpc://a:30000"), worker("grpc://b:30000"));
    let single = |worker: &Arc<dyn Worker>| WorkerSelection::Single {
        worker: Arc::clone(worker).into(),
    };
    let selection = |workers: &WorkerSelection| {
        prepare_dispatch_metadata(&plan, "m", Some(workers), 0).selection
    };
    selection_tag::note(&first, class(DEEPEST_HOLDER));
    assert_eq!(selection(&single(&first)), None);
    let attempts = selection_tag::scope(async {
        selection_tag::note(&first, class(DEEPEST_HOLDER));
        let first_attempt = selection(&single(&first));
        selection_tag::clear();
        let unpicked = selection(&single(&first));
        selection_tag::note(&retry, class(NOT_DEEPEST));
        (
            first_attempt,
            unpicked,
            selection(&single(&retry)),
            selection(&single(&first)),
        )
    })
    .await;
    assert_eq!(
        attempts,
        (
            Some(class(DEEPEST_HOLDER)),
            None,
            Some(class(NOT_DEEPEST)),
            None
        )
    );
}

#[tokio::test]
async fn a_pairs_attempt_carries_the_class_of_its_prefills_pick() {
    let plan = ExecutionPlan::generate(
        ExecutionPlanKind::Single,
        ProtoGenerateRequest::Vllm(Box::default()),
    );
    let (prefill, decode) = (worker("grpc://p:30000"), worker("grpc://d:30000"));
    let pair = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&decode).into(),
        runtime_type: RuntimeType::Vllm,
    };
    let read = selection_tag::scope(async {
        selection_tag::note(&decode, class(DEEPEST_HOLDER));
        let decode_only = prepare_dispatch_metadata(&plan, "m", Some(&pair), 0).selection;
        selection_tag::note(&prefill, class(NOT_DEEPEST));
        (
            decode_only,
            prepare_dispatch_metadata(&plan, "m", Some(&pair), 0).selection,
        )
    })
    .await;
    assert_eq!(read, (None, Some(class(NOT_DEEPEST))));
}

#[test]
fn an_attempt_keeps_the_span_of_its_request() {
    let _subscriber = test_subscriber(tracing_subscriber::fmt::layer().with_writer(std::io::sink));
    let plan = ExecutionPlan::generate(
        ExecutionPlanKind::Single,
        ProtoGenerateRequest::Vllm(Box::default()),
    );
    let request = tracing::info_span!("http_request");
    let kept = request.in_scope(|| prepare_dispatch_metadata(&plan, "m", None, 0).span);
    assert!(request.id().is_some());
    assert_eq!(kept.id(), request.id());
}
