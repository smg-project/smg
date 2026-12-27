//! The policy spec's calls on a replica's control listener, and the waits tests share.

use std::{fmt::Debug, future::Future, time::Duration};

use smg_grand_central::service::proto::{
    grand_central_client::GrandCentralClient, ApplyMode, ApplyRequest, ApplyResult,
    GetPolicySpecRequest, PolicySpecDocument,
};
use tokio::time;
use tonic::{metadata::AsciiMetadataValue, Request, Response, Status};

use crate::{
    net::http_get,
    replicas::{Replica, ROOM},
};

pub const PACE: Duration = Duration::from_millis(50);

pub const LEAST_LOAD: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [least-load]\n    pick: best\n";

pub const RANDOM: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

pub async fn inside<T>(what: &str, wait: impl Future<Output = T>) -> T {
    time::timeout(ROOM, wait).await.expect(what)
}

pub async fn control(
    replica: &Replica,
) -> Result<GrandCentralClient<tonic::transport::Channel>, Status> {
    let dial = GrandCentralClient::connect(format!("http://{}", replica.control));
    inside("the control listener's connection", dial)
        .await
        .map_err(|error| Status::unavailable(error.to_string()))
}

pub fn as_operator<T>(message: T) -> Request<T> {
    let mut request = Request::new(message);
    request.metadata_mut().insert(
        "x-smg-principal",
        AsciiMetadataValue::from_static("operator-a"),
    );
    request
}

pub async fn read(replica: &Replica, generation: u64) -> Result<PolicySpecDocument, Status> {
    let mut client = control(replica).await?;
    let call = client.get_policy_spec(as_operator({
        let mut get_policy_spec_request = GetPolicySpecRequest::default();
        get_policy_spec_request.generation = generation;
        get_policy_spec_request
    }));
    inside("the read call's answer", call)
        .await
        .map(Response::into_inner)
}

pub async fn apply(
    replica: &Replica,
    mode: ApplyMode,
    document: &str,
) -> Result<ApplyResult, Status> {
    apply_over(replica, mode, document, "").await
}

pub async fn apply_over(
    replica: &Replica,
    mode: ApplyMode,
    document: &str,
    expected: &str,
) -> Result<ApplyResult, Status> {
    let mut request = ApplyRequest::default();
    request.document = document.as_bytes().to_vec();
    "yaml".clone_into(&mut request.format);
    request.mode = mode.into();
    request.expected_digest = expected.to_owned();
    let mut client = control(replica).await?;
    let call = client.apply_policy_spec(as_operator(request));
    inside("the apply call's answer", call)
        .await
        .map(Response::into_inner)
}

pub async fn until<T: Debug, F: Future<Output = T>>(
    mut probe: impl FnMut() -> F,
    met: impl Fn(&T) -> bool,
) -> Result<T, String> {
    // The runtime's clock: a case that holds it passes the room at once.
    let started = time::Instant::now();
    let mut last = None;
    loop {
        let left = ROOM.saturating_sub(started.elapsed());
        if left.is_zero() {
            return Err(format!("not met in {ROOM:?}; the last answer: {last:?}"));
        }
        let Ok(answer) = time::timeout(left, probe()).await else {
            return Err(format!("no answer in {ROOM:?}; the last one: {last:?}"));
        };
        if met(&answer) {
            return Ok(answer);
        }
        last = Some(answer);
        time::sleep(PACE).await;
    }
}

pub async fn answers(replica: &Replica, generation: u64) -> PolicySpecDocument {
    let asked = until(
        || read(replica, 0),
        |answer| matches!(answer, Ok(document) if document.generation == generation),
    );
    asked
        .await
        .expect("the read call answers the generation")
        .expect("an answer")
}

pub async fn page(replica: &Replica, path: &str, line: Option<&str>) -> String {
    let asked = until(
        || http_get(replica.admin, path),
        |page| match (page, line) {
            (Ok((200, body)), Some(line)) => body.lines().any(|rendered| rendered == line),
            (Ok((200, _)), None) => true,
            _ => false,
        },
    );
    asked.await.expect("the page").expect("an answer").1
}
