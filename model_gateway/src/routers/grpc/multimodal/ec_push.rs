//! Push handoff of an encode-prefill-decode request: the encoder answers first with the expanded
//! prompt and one transfer handle per media hash, then prefill consumes them.

use std::sync::Arc;

use axum::response::Response;
use serde_json::json;
use smg_grpc_client::vllm_proto as vllm;
use smg_worker::{
    health::liveness, identity::basic::Worker, metrics::writers::Metrics as WorkerMetrics,
};
use uuid::Uuid;

use crate::routers::{
    common::placement::CountAtSend,
    error,
    grpc::{
        backend_client::get_backend_client,
        context::EncodeWorkerAssignment,
        proto_wrapper::{ProtoGenerateRequest, ProtoGenerateResponse},
        utils::{
            stream_failure::cool_down_stream,
            tonic_ext::{LogStatus, TonicStatusExt},
        },
    },
};

mod images;

pub(crate) struct PushEncodePlan {
    pub(crate) encoder: Arc<dyn Worker>,
    pub(crate) destination: Option<String>,
    pub(crate) fanout: Option<ImageFanout>,
}

pub(crate) struct ImageFanout {
    pub(crate) anchor: u32,
    pub(crate) assignments: Vec<EncodeWorkerAssignment>,
}

impl PushEncodePlan {
    pub(crate) async fn encode(
        self,
        request: &mut ProtoGenerateRequest,
        count: CountAtSend,
    ) -> Result<Vec<PushCleanup>, Response> {
        let Some(mut groups) = self
            .fanout
            .as_ref()
            .and_then(|fanout| images::split(request, &fanout.assignments, fanout.anchor))
        else {
            let cleanup = self.encode_on(&self.encoder, request, count).await?;
            return Ok(vec![cleanup]);
        };
        // One leg per group, and one for the whole prompt below.
        let mut legs = count.legs(groups.len() + 1);
        let calls = groups
            .iter_mut()
            .zip(legs.by_ref())
            .map(|(group, count)| self.encode_on(&group.worker, &mut group.request, count));
        let cleanups = futures::future::try_join_all(calls).await?;
        if let Some(merged) = images::merge(
            request,
            &groups,
            self.fanout.as_ref().map(|fanout| fanout.anchor),
        ) {
            *request = merged;
            return Ok(cleanups);
        }
        // A processor may update tokens outside the image anchor. Preserve its
        // full-prompt behavior rather than guessing how to splice those edits.
        tracing::debug!("Encoder prompt updates require single-worker encoding");
        drop(cleanups);
        let count = legs.next().unwrap_or_default();
        let cleanup = self.encode_on(&self.encoder, request, count).await?;
        Ok(vec![cleanup])
    }

    async fn encode_on(
        &self,
        worker: &Arc<dyn Worker>,
        request: &mut ProtoGenerateRequest,
        count: CountAtSend,
    ) -> Result<PushCleanup, Response> {
        let ProtoGenerateRequest::Vllm(original) = request else {
            return Err(error::internal_error(
                "ec_request_type",
                "Expected a vLLM request",
            ));
        };
        let (encoder, mut params) =
            encoder_request(original, worker.as_ref(), self.destination.as_deref());
        let cleanup = PushCleanup::new(&params);
        let backend = get_backend_client(worker.as_ref())
            .await
            .map_err(|e| error::service_unavailable("ec_encoder_connection", e.to_string()))?
            .ok_or_else(|| {
                error::service_unavailable("ec_encoder_connection", "Encoder is not connected")
            })?;
        let mut client = backend.as_ref().clone();
        let encoder = ProtoGenerateRequest::Vllm(Box::new(encoder));
        WorkerMetrics::record_worker_request(worker.as_ref());
        let sent = client
            .generate_with_cache_session(encoder, None, count)
            .await;
        let mut stream =
            cool_down_stream(sent, Some(worker)).map_err(|e| encode_start_failure(&e))?;
        while let Some(reply) = stream.next().await {
            let reply =
                reply.map_err(|e| e.to_http_error("ec_encode_failed", e.message().to_string()))?;
            let ProtoGenerateResponse::Vllm(reply) = reply else {
                return Err(error::internal_error(
                    "ec_encode_response",
                    "Expected a vLLM encoder reply",
                ));
            };
            let Some(vllm::generate_response::Response::Complete(complete)) = reply.response else {
                continue;
            };
            if complete.finish_reason == "error" {
                return Err(error::bad_gateway("ec_encode_failed", "Encoder failed"));
            }
            let connector = worker
                .metadata()
                .spec
                .labels
                .get("ec_connector")
                .map(String::as_str)
                .unwrap_or("");
            apply_completion(request, complete, &mut params, connector)?;
            stream.mark_completed();
            liveness::on_decoded_contact(worker);
            return Ok(cleanup);
        }
        Err(error::bad_gateway(
            "ec_encode_incomplete",
            "Encoder closed without a completion",
        ))
    }
}

/// A failed dial's status names the encoder's address for the log; the client's answer omits it.
fn encode_start_failure(status: &tonic::Status) -> Response {
    tracing::warn!(error = %LogStatus(status), "The encoder did not start the encode call");
    tracing::debug!(error = %status, "Worker failure text");
    status.to_http_error("ec_encode_failed", status.client_message().to_string())
}

/// A Mooncake consumer must advertise a destination before E reserves buffers.
pub(crate) fn push_destination(prefill: &dyn Worker) -> Result<Option<String>, Response> {
    let labels = &prefill.metadata().spec.labels;
    let required = labels
        .get("ec_connector")
        .is_some_and(|name| name == "ECMooncakeConnector");
    if !required {
        return Ok(None);
    }
    let addrs = labels.get("ec_zmq_addrs").ok_or_else(|| {
        error::service_unavailable(
            "ec_consumer_address",
            "Mooncake consumer has no EC destination",
        )
    })?;
    let addrs: Vec<String> = serde_json::from_str(addrs)
        .map_err(|e| error::internal_error("ec_consumer_address", e.to_string()))?;
    consumer_address(&addrs, prefill.dp_rank())
        .map(|addr| Some(addr.to_owned()))
        .ok_or_else(|| {
            error::service_unavailable(
                "ec_consumer_address",
                "No EC destination for the selected DP rank",
            )
        })
}

/// Resolve global rank slots, allowing an unranked worker only one destination.
fn consumer_address(addrs: &[String], rank: Option<usize>) -> Option<&str> {
    if let Some(rank) = rank {
        return addrs
            .get(rank)
            .map(String::as_str)
            .filter(|addr| !addr.is_empty());
    }
    let mut managed = addrs.iter().filter(|addr| !addr.is_empty());
    let addr = managed.next()?;
    managed.next().is_none().then_some(addr.as_str())
}

/// Moves the prompt's ids and media out of `original`: after a failed encode it has none.
fn encoder_request(
    original: &mut vllm::GenerateRequest,
    worker: &dyn Worker,
    destination: Option<&str>,
) -> (vllm::GenerateRequest, serde_json::Value) {
    let sampling_params = original.sampling_params.take();
    let kv_transfer_params = original.kv_transfer_params.take();
    let kv_transfer_params_json = original.kv_transfer_params_json.take();
    let media_refs = original.media_refs.take();
    let mm_inputs = original.mm_inputs.take();
    let extra_mm_inputs = std::mem::take(&mut original.extra_mm_inputs);
    let input_ids = match original.input.as_mut() {
        Some(vllm::generate_request::Input::Tokenized(prompt)) => {
            std::mem::take(&mut prompt.input_ids)
        }
        _ => Vec::new(),
    };
    let mut encoder = original.clone();
    original.sampling_params = sampling_params;
    original.kv_transfer_params = kv_transfer_params;
    original.kv_transfer_params_json = kv_transfer_params_json;
    if let Some(vllm::generate_request::Input::Tokenized(prompt)) = encoder.input.as_mut() {
        prompt.input_ids = input_ids;
    }
    encoder.media_refs = media_refs;
    encoder.mm_inputs = mm_inputs;
    encoder.extra_mm_inputs = extra_mm_inputs;
    encoder.request_id = format!("{}-encode-{}", encoder.request_id, Uuid::now_v7());
    encoder.stream = false;
    encoder.data_parallel_rank = worker.dp_rank().map(|rank| rank as i32);
    encoder.sampling_params = Some(vllm::SamplingParams {
        max_tokens: Some(1),
        n: 1,
        ignore_eos: true,
        ..Default::default()
    });
    let mut params = json!({});
    // Mooncake PUSH needs the exact selected DP replica, not the HTTP endpoint.
    // PULL connectors leave this list empty and return their handles from E.
    if let Some(addr) = destination {
        params["consumer_zmq"] = json!(addr);
        let count = encoder.media_refs.as_ref().map_or_else(
            || {
                encoder
                    .mm_inputs
                    .iter()
                    .chain(&encoder.extra_mm_inputs)
                    .map(|mm| mm.mm_hashes.len())
                    .sum()
            },
            |refs| refs.items.len(),
        );
        params["ec_items"] = (0..count)
            .map(|_| json!({"transfer_id": Uuid::now_v7().to_string()}))
            .collect();
    }
    encoder.ec_transfer_params_json = Some(params.to_string());
    (encoder, params)
}

pub(crate) fn apply_completion(
    request: &mut ProtoGenerateRequest,
    complete: vllm::GenerateComplete,
    params: &mut serde_json::Value,
    connector: &str,
) -> Result<(), Response> {
    let identity = complete.media_identity.ok_or_else(|| {
        error::bad_gateway("ec_metadata_missing", "Encoder returned no media identity")
    })?;
    let handles = complete.ec_transfer_params_json.ok_or_else(|| {
        error::bad_gateway(
            "ec_handles_missing",
            "Encoder returned no EC transfer handles",
        )
    })?;
    let mut handles: serde_json::Value = serde_json::from_str(&handles)
        .map_err(|e| error::bad_gateway("ec_handles_invalid", e.to_string()))?;
    if !handles.is_object() {
        return Err(error::bad_gateway(
            "ec_handles_invalid",
            "Expected an EC handle object",
        ));
    }
    for hash in identity
        .mm_inputs
        .iter()
        .chain(&identity.extra_mm_inputs)
        .flat_map(|mm| &mm.mm_hashes)
    {
        let handle = handles.get(hash).filter(|handle| {
            handle.is_object() && handle.as_object().is_some_and(|h| !h.is_empty())
        });
        let valid = handle.is_some_and(|handle| {
            connector != "ECCPUConnector"
                || (handle["peer_host"]
                    .as_str()
                    .is_some_and(|host| !host.is_empty())
                    && handle["peer_port"]
                        .as_u64()
                        .is_some_and(|port| (1..=65535).contains(&port)))
        });
        if !valid {
            return Err(error::bad_gateway(
                "ec_handles_invalid",
                format!("Missing or invalid EC handle for {hash}"),
            ));
        }
    }
    if let Some(items) = params
        .get_mut("ec_items")
        .and_then(serde_json::Value::as_array_mut)
    {
        let mut features: Vec<_> = identity
            .mm_inputs
            .as_ref()
            .into_iter()
            .chain(identity.extra_mm_inputs.iter())
            .flat_map(|mm| {
                mm.mm_placeholders
                    .iter()
                    .zip(&mm.mm_hashes)
                    .map(|(range, hash)| (range.offset, hash))
            })
            .collect();
        features.sort_by_key(|(offset, _)| *offset);
        if features.len() != items.len() {
            return Err(error::bad_gateway(
                "ec_item_count",
                "Encoder media count changed",
            ));
        }
        for (item, (_, hash)) in items.iter_mut().zip(features) {
            item["mm_hash"] = json!(hash);
        }
        // A hash-keyed response collapses duplicates; retain every push ID.
        handles["ec_items"] = json!(items);
    }
    if !request.apply_media_identity(identity) {
        return Err(error::bad_gateway(
            "ec_metadata_invalid",
            "Encoder returned an invalid media identity",
        ));
    }
    if let ProtoGenerateRequest::Vllm(request) = request {
        request.ec_transfer_params_json = Some(handles.to_string());
    }
    Ok(())
}

pub(crate) struct PushCleanup(Option<(String, Vec<String>)>);

impl PushCleanup {
    /// Prefill accepted the handoff; its engine now owns the reservations.
    pub(crate) fn disarm(&mut self) {
        self.0 = None;
    }

    pub(crate) fn new(params: &serde_json::Value) -> Self {
        Self(params["consumer_zmq"].as_str().map(|addr| {
            (
                addr.to_owned(),
                params["ec_items"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|item| item["transfer_id"].as_str().map(str::to_owned))
                    .collect(),
            )
        }))
    }
}

impl Drop for PushCleanup {
    fn drop(&mut self) {
        let Some((addr, ids)) = self.0.take() else {
            return;
        };
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                addr = %addr,
                transfers = ids.len(),
                "PushCleanup dropped without a Tokio runtime; skipping detached EC release"
            );
            return;
        };
        // Detached best-effort cleanup outlives request cancellation and is not awaited on shutdown.
        handle.spawn(async move {
            match tokio::time::timeout(std::time::Duration::from_secs(2), release_push(&addr, &ids))
                .await
            {
                Ok(Ok(())) => {}
                result => tracing::warn!(?result, "Failed to release unused EC transfers"),
            }
        });
    }
}

/// Use Mooncake's cancellation protocol without abandoning an active remote write.
async fn release_push(addr: &str, ids: &[String]) -> anyhow::Result<()> {
    let peers = control_request(addr, json!({"op": "peers"}), &mut None).await?;
    let ports = peers["ports"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Invalid EC peers"))?;
    anyhow::ensure!(!ports.is_empty(), "Empty EC peers");
    let (host, _) = addr
        .rsplit_once(':')
        .ok_or_else(|| anyhow::anyhow!("Invalid EC address"))?;
    let failures = futures::future::join_all(ports.iter().map(|port| async move {
        let Some(port) = port.as_u64().filter(|port| (1..=65535).contains(port)) else {
            return vec![format!("Invalid EC peer port: {port}")];
        };
        let shard = format!("{host}:{port}");
        let mut socket = None;
        let mut failures = Vec::new();
        for id in ids {
            let result = tokio::time::timeout(
                std::time::Duration::from_millis(250),
                control_request(
                    &shard,
                    json!({"op": "cancel", "transfer_id": id, "reservation_id": ""}),
                    &mut socket,
                ),
            )
            .await;
            if !matches!(result, Ok(Ok(_))) {
                failures.push(format!("{shard}/{id}: {result:?}"));
                socket = None;
            }
        }
        failures
    }))
    .await
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    anyhow::ensure!(failures.is_empty(), "EC cleanup failed: {failures:?}");
    Ok(())
}

/// Exchange one JSON control frame; the caller bounds the complete cleanup.
async fn control_request(
    addr: &str,
    payload: serde_json::Value,
    connection: &mut Option<zeromq::ReqSocket>,
) -> anyhow::Result<serde_json::Value> {
    use zeromq::{Socket, SocketRecv, SocketSend};
    if connection.is_none() {
        let mut socket = zeromq::ReqSocket::new();
        socket.connect(addr).await?;
        *connection = Some(socket);
    }
    let socket = connection
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("EC connection missing"))?;
    socket.send(payload.to_string().into()).await?;
    let reply = socket.recv().await?;
    let reply: serde_json::Value = serde_json::from_slice(
        reply
            .get(0)
            .ok_or_else(|| anyhow::anyhow!("Empty EC response"))?,
    )?;
    anyhow::ensure!(reply["ok"] == true, "EC control rejected request: {reply}");
    Ok(reply["result"].clone())
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/ec_push/tests.rs"]
mod tests;
