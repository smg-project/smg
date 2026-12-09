//! The request ids a plan stamps on its attempts: the caller's rid, the middleware's id or a minted
//! one, stable or suffixed per attempt as the mode asks.

use std::sync::Arc;

use openai_protocol::chat::ChatCompletionRequest;

use super::*;
use crate::{
    routers::{
        common::placement::hold::in_a_second_run, error::extract_error_code_from_response,
        grpc::common::stages::prepare_dispatch_metadata,
    },
    tenant::TenantKey,
};

fn chat_request_type(rid: Option<&str>) -> RequestType {
    RequestType::Chat(Arc::new(ChatCompletionRequest {
        rid: rid.map(str::to_string),
        ..Default::default()
    }))
}

fn meta_with_request_id(id: &str) -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(RequestId(id.to_string()))
}

fn single_plan(request_id: &str) -> ExecutionPlan {
    use smg_grpc_client::sglang_proto;

    use crate::routers::grpc::proto_wrapper::ProtoRequest;
    let request = ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
        request_id: request_id.to_string(),
        ..Default::default()
    }));
    ExecutionPlan::Single(ProtoRequest::Generate(request))
}

fn batch_plan(shared: &str, sub_ids: &[String]) -> ExecutionPlan {
    use smg_grpc_client::sglang_proto;

    use crate::routers::grpc::context::ExecutionPlanKind;
    ExecutionPlan::Batch {
        kind: ExecutionPlanKind::Single,
        shared_request_id: shared.to_string(),
        requests: sub_ids
            .iter()
            .map(|id| {
                ProtoGenerateRequest::Sglang(Box::new(sglang_proto::GenerateRequest {
                    request_id: id.clone(),
                    ..Default::default()
                }))
            })
            .collect(),
    }
}

fn plan_ids(plan: &ExecutionPlan) -> (String, Vec<String>) {
    match plan {
        ExecutionPlan::Batch {
            shared_request_id,
            requests,
            ..
        } => (
            shared_request_id.clone(),
            requests
                .iter()
                .map(|r| r.request_id().to_string())
                .collect(),
        ),
        other => (other.request_id().to_string(), Vec::new()),
    }
}

#[test]
fn rid_is_used_exactly_outside_pd_and_stays_stable_on_restamp() {
    let request_type = chat_request_type(Some("client-rid"));
    let meta = meta_with_request_id("chatcmpl-mw");

    let (id, stamp) = resolve_request_id_stamp(&request_type, Some(&meta), "chatcmpl-", false);
    assert_eq!(id, "client-rid");

    let mut plan = single_plan(&id);
    stamp.restamp(&mut plan).unwrap();
    assert_eq!(
        plan.request_id(),
        "client-rid",
        "rid is the caller's contract"
    );
}

#[test]
fn rid_gets_per_attempt_suffix_in_pd() {
    let request_type = chat_request_type(Some("client-rid"));

    let (id, stamp) = resolve_request_id_stamp(&request_type, None, "chatcmpl-", true);
    assert!(id.starts_with("client-rid-") && id != "client-rid");

    let mut plan = single_plan(&id);
    stamp.restamp(&mut plan).unwrap();
    let restamped = plan.request_id().to_string();
    assert!(restamped.starts_with("client-rid-"));
    assert_ne!(restamped, id, "each attempt gets a fresh engine id");
}

#[test]
fn middleware_id_is_base_with_per_execution_suffix() {
    let request_type = chat_request_type(None);
    let meta = meta_with_request_id("chatcmpl-mw");

    let (first, stamp) = resolve_request_id_stamp(&request_type, Some(&meta), "chatcmpl-", false);
    assert!(first.starts_with("chatcmpl-mw-"));

    let mut plan = single_plan(&first);
    stamp.restamp(&mut plan).unwrap();
    let second = plan.request_id().to_string();
    assert!(second.starts_with("chatcmpl-mw-"));
    assert_ne!(first, second);
}

/// A suffixed stamp keeps the base's length, not its text: each attempt
/// reads the base from the id the attempt before it left on the plan,
/// whatever bytes the base holds.
#[test]
fn a_suffixed_stamp_reads_its_base_from_each_attempts_id() {
    let request_type = chat_request_type(Some("rid-é"));
    let (first, stamp) = resolve_request_id_stamp(&request_type, None, "chatcmpl-", true);

    let mut plan = single_plan(&first);
    let mut seen = vec![first];
    for _ in 0..3 {
        stamp.restamp(&mut plan).unwrap();
        let id = plan.request_id().to_string();
        let suffix = id.strip_prefix("rid-é-").expect("the base and a suffix");
        uuid::Uuid::parse_str(suffix).expect("a uuid suffix");
        assert!(!seen.contains(&id), "each attempt gets a fresh engine id");
        seen.push(id);
    }
}

/// A suffixed stamp over a plan whose id is not its base and one uuid is a
/// build-stage wiring bug: an error that leaves the plan's id alone, not an
/// id minted from other text.
#[test]
fn a_suffixed_stamp_over_another_id_is_an_error() {
    let request_type = chat_request_type(None);
    let meta = meta_with_request_id("chatcmpl-mw");
    let (id, stamp) = resolve_request_id_stamp(&request_type, Some(&meta), "chatcmpl-", false);
    let uuid = id
        .strip_prefix("chatcmpl-mw-")
        .expect("the base and a suffix");

    let prefixed = format!("x{id}");
    let other_separator = format!("chatcmpl-mw+{uuid}");
    // The base's length falls inside this id's two-byte letter.
    let split_letter = format!("chatcmpl-mé{uuid}");
    // A tail of a uuid's length that is not a uuid.
    let not_a_uuid = format!("chatcmpl-mw-{}", "x".repeat(uuid.len()));
    for other in [
        "",
        "chatcmpl-mw",
        prefixed.as_str(),
        other_separator.as_str(),
        split_letter.as_str(),
        not_a_uuid.as_str(),
    ] {
        let mut plan = single_plan(other);
        let response = stamp
            .restamp(&mut plan)
            .expect_err("an id of another shape must fail");
        assert_eq!(
            extract_error_code_from_response(&response),
            "id_stamp_plan_mismatch"
        );
        assert_eq!(plan.request_id(), other, "the plan's id stays as it was");
    }
}

/// An engine id is written once, into a buffer of its exact size: the text
/// reads `{base}-{uuid}` or `{prefix}{uuid}` as before, with no growth on
/// the way.
#[test]
fn an_engine_id_is_written_once_at_its_exact_size() {
    let uuid = uuid::Uuid::now_v7();
    let suffixed = suffixed_id("chatcmpl-mw", uuid);
    assert_eq!(suffixed, format!("chatcmpl-mw-{uuid}"));
    assert_eq!(
        suffixed.capacity(),
        suffixed.len(),
        "one buffer of the id's size, no growth"
    );
    let minted = minted_id("chatcmpl-", uuid);
    assert_eq!(minted, format!("chatcmpl-{uuid}"));
    assert_eq!(minted.capacity(), minted.len());
}

/// The suffix a request's engine id gets is stamped at the request's own
/// time (its charge id's: the one wall-clock read the edge made for it), not
/// at a read of its own; a request without meta reads the clock.
#[test]
fn the_engine_id_suffix_is_stamped_at_the_requests_time() {
    let request_type = chat_request_type(None);
    let mut meta = meta_with_request_id("chatcmpl-mw");
    meta.request_charge_id = uuid::Uuid::new_v7(uuid::Timestamp::from_unix(
        uuid::NoContext,
        1_700_000_000,
        0,
    ));
    assert_eq!(request_wall_clock(Some(&meta)), (1_700_000_000, 0));

    let (id, _) = resolve_request_id_stamp(&request_type, Some(&meta), "chatcmpl-", false);
    let suffix = id
        .strip_prefix("chatcmpl-mw-")
        .expect("the middleware id and a suffix");
    let stamp = uuid::Uuid::parse_str(suffix)
        .expect("a uuid suffix")
        .get_timestamp()
        .expect("a version-7 uuid carries its time");
    assert_eq!(stamp.to_unix().0, 1_700_000_000);

    let before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let (seconds, _) = request_wall_clock(None);
    assert!((before..=before + 1).contains(&seconds));
}

#[test]
fn falls_back_to_prefixed_mint_without_rid_or_middleware_id() {
    let request_type = chat_request_type(None);
    let meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let (id, stamp) = resolve_request_id_stamp(&request_type, Some(&meta), "chatcmpl-", false);
    assert!(id.starts_with("chatcmpl-"));

    let mut plan = single_plan(&id);
    stamp.restamp(&mut plan).unwrap();
    assert!(plan.request_id().starts_with("chatcmpl-"));
    assert_ne!(plan.request_id(), id, "minted ids are fresh per attempt");
}

#[test]
fn batch_rid_subs_stay_stable_outside_pd() {
    let request_type = chat_request_type(Some("client-rid"));
    let (shared, stamp) = resolve_batch_id_stamp(&request_type, None, "cmpl_", false);
    assert_eq!(shared, "client-rid");
    assert!(!stamp.unique_subs);

    let subs: Vec<String> = (0..2).map(|i| batch_sub_id(&shared, i, false)).collect();
    assert_eq!(subs, ["client-rid-p0", "client-rid-p1"]);

    let mut plan = batch_plan(&shared, &subs);
    IdStamp::Batch(stamp).restamp(&mut plan).unwrap();
    assert_eq!(plan_ids(&plan), (shared, subs), "rid batch ids are stable");
}

#[test]
fn batch_middleware_subs_are_unique_per_attempt_under_stable_shared() {
    let request_type = chat_request_type(None);
    let meta = meta_with_request_id("mw-id");
    let (shared, stamp) = resolve_batch_id_stamp(&request_type, Some(&meta), "cmpl_", false);
    assert_eq!(shared, "mw-id");
    assert!(stamp.unique_subs);

    let subs: Vec<String> = (0..2)
        .map(|i| batch_sub_id(&shared, i, stamp.unique_subs))
        .collect();
    let mut plan = batch_plan(&shared, &subs);
    IdStamp::Batch(stamp).restamp(&mut plan).unwrap();
    let (restamped_shared, restamped_subs) = plan_ids(&plan);
    assert_eq!(restamped_shared, "mw-id");
    for (i, (before, after)) in subs.iter().zip(&restamped_subs).enumerate() {
        assert!(after.starts_with(&format!("mw-id-p{i}-")));
        assert_ne!(before, after, "sub engine ids must be fresh per attempt");
    }
}

#[test]
fn batch_minted_shared_is_fresh_per_attempt() {
    let request_type = chat_request_type(None);
    let (shared, stamp) = resolve_batch_id_stamp(&request_type, None, "cmpl_", false);
    assert!(shared.starts_with("cmpl_"));
    assert!(stamp.stable_shared.is_none());

    let subs: Vec<String> = (0..2).map(|i| batch_sub_id(&shared, i, false)).collect();
    let mut plan = batch_plan(&shared, &subs);
    IdStamp::Batch(stamp).restamp(&mut plan).unwrap();
    let (restamped_shared, restamped_subs) = plan_ids(&plan);
    assert!(restamped_shared.starts_with("cmpl_"));
    assert_ne!(restamped_shared, shared);
    assert_eq!(
        restamped_subs,
        [
            format!("{restamped_shared}-p0"),
            format!("{restamped_shared}-p1")
        ]
    );
}

/// A request that a queue of the policy spec put back names itself to its
/// worker by an id of its second run's own, and to its client by its own
/// `rid`. Every answer and every frame of a stream reads the one id of
/// the attempt's metadata. A second run that names a `rid` is sent
/// `{rid}-{uuid}`, and that id names the bare `rid`, on a retry too. A
/// second run that names none is stamped as a first run is: nothing of
/// the put-back shows. A first run is sent its bare `rid`.
#[tokio::test]
async fn a_second_run_is_suffixed_for_its_worker_and_names_its_client_its_own_rid() {
    let answers = |plan: &ExecutionPlan, stamp: &IdStamp| {
        prepare_dispatch_metadata(plan, stamp, "model", None, 0).request_id
    };
    in_a_second_run(async {
        let named = chat_request_type(Some("client-rid"));
        let (sent, stamp) = resolve_request_id_stamp(&named, None, "chatcmpl-", false);
        assert!(sent.starts_with("client-rid-"), "{sent}");
        let mut plan = single_plan(&sent);
        assert_eq!(answers(&plan, &stamp), "client-rid");
        stamp.restamp(&mut plan).unwrap();
        assert_eq!(plan.request_id(), sent, "a retry of that run keeps its id");
        assert_eq!(answers(&plan, &stamp), "client-rid");
        let unnamed = chat_request_type(None);
        let (sent, stamp) = resolve_request_id_stamp(&unnamed, None, "chatcmpl-", false);
        assert!(matches!(stamp, IdStamp::Minted { .. }));
        assert_eq!(answers(&single_plan(&sent), &stamp), sent);
    })
    .await;
    let named = chat_request_type(Some("client-rid"));
    let (sent, stamp) = resolve_request_id_stamp(&named, None, "chatcmpl-", false);
    assert_eq!(answers(&single_plan(&sent), &stamp), "client-rid");
    assert!(matches!(stamp, IdStamp::Exact));
}

/// A batch that names its own `rid` outside PD sends the sub-requests of
/// its second run under ids of that run alone: the first run's aborts may
/// still be on their way under the bare ones. The shared id, which the
/// answer names, stays the client's, and a retry of that run mints the sub
/// ids anew.
#[tokio::test]
async fn a_second_runs_batch_names_each_sub_request_by_an_id_of_its_own() {
    in_a_second_run(async {
        let named = chat_request_type(Some("client-rid"));
        let (shared, stamp) = resolve_batch_id_stamp(&named, None, "cmpl_", false);
        assert_eq!(shared, "client-rid");
        assert!(stamp.unique_subs);
        let subs: Vec<String> = (0..2).map(|i| batch_sub_id(&shared, i, true)).collect();
        let bare = ["client-rid-p0-", "client-rid-p1-"];
        let suffixed = |subs: &[String]| {
            subs.iter()
                .zip(bare)
                .all(|(sub, bare)| sub.starts_with(bare))
        };
        assert!(suffixed(&subs), "{subs:?}");
        let mut plan = batch_plan(&shared, &subs);
        IdStamp::Batch(stamp).restamp(&mut plan).unwrap();
        let (answered, fresh) = plan_ids(&plan);
        assert_eq!(answered, "client-rid");
        assert!(suffixed(&fresh), "{fresh:?}");
        assert_ne!(fresh, subs, "a retry of that run mints its sub ids anew");
    })
    .await;
}
