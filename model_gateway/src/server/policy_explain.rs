//! `GET /policy/explain/{request_id}`: the newest routing decision Grand Central kept of one
//! request; under a controller only this gateway's own engine's decisions are here.

use std::{collections::HashMap, sync::Arc};

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use smg_grand_central::engine::{worker_id, WorkerId};
use smg_worker::identity::basic::Worker;

use super::AppState;
use crate::admin::{json::refusal, params::AdminPath};

const OFF: (&str, &str) = (
    "GRAND_CENTRAL_OFF",
    "Grand Central is off: no routing decision is kept",
);

const NO_SAMPLE: (&str, &str) = (
    "EXPLAIN_SAMPLE_OFF",
    "The policy spec keeps no sample: it sets no explain.sample",
);

const NOT_KEPT: (&str, &str) = (
    "DECISION_NOT_KEPT",
    "No decision of that request id is in the ring",
);

const NOT_KEPT_HERE: (&str, &str) = (
    NOT_KEPT.0,
    "No decision of that request id is in the ring. This gateway is under a Grand Central \
     controller (--grand-central-address): the controller's Explain call answers for a \
     request the controller placed, by its request_id and the gateway_id",
);

fn not_found((code, reason): (&str, &str)) -> Response {
    refusal(StatusCode::NOT_FOUND, code, reason.to_string())
}

fn addresses(workers: &[Arc<dyn Worker>]) -> HashMap<WorkerId, &str> {
    workers
        .iter()
        .map(|worker| (worker_id(worker.as_ref()), worker.redacted_url()))
        .collect()
}

/// An id is no secret and no proof of who asked: a client may state any text as its request's id,
/// and of the records kept under one text the newest is read.
pub(super) async fn get(
    State(state): State<Arc<AppState>>,
    AdminPath(request_id): AdminPath<String>,
) -> Response {
    let Some(engine) = state.context.policy_registry.engine() else {
        return not_found(OFF);
    };
    let spec = engine.spec();
    if spec.engine().explain_sample() == 0 {
        return not_found(NO_SAMPLE);
    }
    let Some(record) = engine.explained(request_id.as_bytes()) else {
        let Some(name) = &state.context.stated_name else {
            return not_found(NOT_KEPT);
        };
        let (code, reason) = NOT_KEPT_HERE;
        return refusal(StatusCode::NOT_FOUND, code, format!("{reason} {name}"));
    };
    let workers = state.context.worker_registry.get_all();
    let addresses = addresses(&workers);
    let address = |id: WorkerId| addresses.get(&id).map(|url| (*url).to_string());
    Json(record.json(spec.engine(), &address)).into_response()
}

#[cfg(test)]
#[path = "../../tests/unit/server/policy_explain/tests.rs"]
mod tests;
