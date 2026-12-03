use std::sync::Arc;

use smg_worker::identity::basic::{RuntimeType, Worker};

use super::*;
use crate::{
    policies::selection_tag::{PickClass, DEEPEST_HOLDER, NOT_DEEPEST},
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

/// Each attempt's metadata carries the class of the pick that chose its own
/// worker: a retry's reselection reads its own pick, never the failed
/// attempt's, and a worker no cache-aware decision chose reads none.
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
    // Outside the pipeline's scope no pick is noted.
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

/// A pair's attempt carries the class of its prefill's pick: the prefill is
/// where its prompt is computed.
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
