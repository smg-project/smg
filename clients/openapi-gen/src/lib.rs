//! The gateway's OpenAPI 3.1 document, built from the protocol crate's types.

use std::collections::BTreeMap;

use schemars::{schema_for, Schema};
use serde::Serialize;
use serde_json::Value;

#[derive(Serialize)]
pub struct OpenApiDoc {
    openapi: String,
    info: Info,
    paths: BTreeMap<String, PathItem>,
    components: Components,
}

#[derive(Serialize)]
struct Info {
    title: String,
    version: String,
    description: String,
}

#[derive(Serialize)]
struct Components {
    schemas: BTreeMap<String, Value>,
    #[serde(rename = "securitySchemes")]
    security_schemes: BTreeMap<String, SecurityScheme>,
}

#[derive(Serialize)]
struct SecurityScheme {
    #[serde(rename = "type")]
    scheme_type: String,
    scheme: String,
    description: String,
}

const BEARER_SCHEME: &str = "bearerAuth";

fn bearer_scheme() -> BTreeMap<String, SecurityScheme> {
    BTreeMap::from([(
        BEARER_SCHEME.to_string(),
        SecurityScheme {
            scheme_type: "http".to_string(),
            scheme: "bearer".to_string(),
            description: "A control-plane API key or JWT. The admin role reaches every \
                          method, the user role GET and HEAD."
                .to_string(),
        },
    )])
}

#[derive(Default, Serialize)]
struct PathItem {
    #[serde(skip_serializing_if = "Option::is_none")]
    get: Option<Operation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    post: Option<Operation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    put: Option<Operation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    patch: Option<Operation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    delete: Option<Operation>,
}

impl PathItem {
    fn operation_mut(&mut self, method: &str) -> Option<&mut Operation> {
        match method {
            "GET" => self.get.as_mut(),
            "POST" => self.post.as_mut(),
            "PUT" => self.put.as_mut(),
            "PATCH" => self.patch.as_mut(),
            "DELETE" => self.delete.as_mut(),
            _ => None,
        }
    }
}

#[derive(Serialize)]
struct Operation {
    #[serde(rename = "operationId")]
    operation_id: String,
    summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameters: Option<Vec<Parameter>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(rename = "requestBody")]
    request_body: Option<RequestBody>,
    responses: BTreeMap<String, Response>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    deprecated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    security: Option<Vec<BTreeMap<String, Vec<String>>>>,
}

impl Operation {
    fn deprecated(mut self) -> Self {
        self.deprecated = true;
        self
    }
}

#[derive(Clone, Serialize)]
struct Parameter {
    name: String,
    #[serde(rename = "in")]
    location: String,
    required: bool,
    schema: ParameterSchema,
}

#[derive(Clone, Serialize)]
struct ParameterSchema {
    #[serde(rename = "type")]
    schema_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    items: Option<Box<ParameterSchema>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<&'static str>,
    #[serde(rename = "enum", skip_serializing_if = "Option::is_none")]
    values: Option<&'static [&'static str]>,
}

impl ParameterSchema {
    fn of(schema_type: &str) -> Self {
        Self {
            schema_type: schema_type.to_string(),
            items: None,
            format: None,
            values: None,
        }
    }

    fn array_of(item_type: &str) -> Self {
        Self {
            schema_type: "array".to_string(),
            items: Some(Box::new(Self::of(item_type))),
            format: None,
            values: None,
        }
    }
}

#[derive(Serialize)]
struct RequestBody {
    required: bool,
    content: BTreeMap<String, MediaType>,
}

#[derive(Serialize)]
struct MediaType {
    schema: Value,
}

#[derive(Serialize)]
struct Response {
    description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<BTreeMap<String, MediaType>>,
}

/// Rewrites `#/$defs/X` to `#/components/schemas/X` and replaces boolean `true` in
/// `anyOf`/`oneOf`/`allOf` arrays with `{}`, for OpenAPI compatibility.
fn fixup_schema(value: &mut Value) {
    match value {
        Value::String(s) => {
            if let Some(rest) = s.strip_prefix("#/$defs/") {
                *s = format!("#/components/schemas/{rest}");
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                fixup_schema(item);
            }
        }
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if matches!(k.as_str(), "anyOf" | "oneOf" | "allOf") {
                    if let Value::Array(arr) = v {
                        for item in arr.iter_mut() {
                            if *item == Value::Bool(true) {
                                *item = Value::Object(serde_json::Map::new());
                            } else {
                                fixup_schema(item);
                            }
                        }
                        continue;
                    }
                }
                fixup_schema(v);
            }
        }
        _ => {}
    }
}

/// schemars 1.0 returns one `Schema` holding the root inline, plus `$defs` for referenced
/// subschemas and a `$schema` meta-schema key.
fn collect_schema(root: Schema, schemas: &mut BTreeMap<String, Value>) -> anyhow::Result<String> {
    let mut root_value = root.to_value();
    let Value::Object(map) = &mut root_value else {
        anyhow::bail!("expected schema object, got {root_value}");
    };

    let title = match map.get("title") {
        Some(Value::String(t)) => t.clone(),
        _ => "Unknown".to_string(),
    };

    let defs = map.remove("$defs");
    map.remove("$schema");

    if let Some(Value::Object(defs)) = defs {
        for (name, mut value) in defs {
            fixup_schema(&mut value);
            schemas.insert(name, value);
        }
    }

    fixup_schema(&mut root_value);
    schemas.insert(title.clone(), root_value);

    Ok(title)
}

fn schema_ref(name: &str) -> Value {
    serde_json::json!({ "$ref": format!("#/components/schemas/{name}") })
}

fn json_content(name: &str) -> BTreeMap<String, MediaType> {
    inline_content(schema_ref(name))
}

fn inline_content(schema: Value) -> BTreeMap<String, MediaType> {
    BTreeMap::from([("application/json".to_string(), MediaType { schema })])
}

fn json_body(name: &str) -> RequestBody {
    RequestBody {
        required: true,
        content: json_content(name),
    }
}

fn optional_json_body(name: &str) -> RequestBody {
    RequestBody {
        required: false,
        content: json_content(name),
    }
}

fn json_response(name: &str, desc: &str) -> BTreeMap<String, Response> {
    status_response("200", name, desc)
}

fn status_response(status: &str, name: &str, desc: &str) -> BTreeMap<String, Response> {
    BTreeMap::from([(
        status.to_string(),
        Response {
            description: desc.to_string(),
            content: Some(json_content(name)),
        },
    )])
}

fn inline_response(desc: &str, schema: Value) -> BTreeMap<String, Response> {
    BTreeMap::from([("200".to_string(), inline_status_response(desc, schema))])
}

fn inline_status_response(desc: &str, schema: Value) -> Response {
    Response {
        description: desc.to_string(),
        content: Some(inline_content(schema)),
    }
}

fn failed_worker_item(worker_desc: &str, error_desc: &str) -> Value {
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "worker": {"type": "string", "description": worker_desc},
            "error": {"type": "string", "description": error_desc}
        },
        "required": ["worker", "error"]
    })
}

fn flush_cache_schema(status: &str, description: &str, extra: &[(&str, Value)]) -> Value {
    let mut properties = serde_json::Map::from_iter([
        (
            "status".to_string(),
            serde_json::json!({"type": "string", "enum": [status]}),
        ),
        (
            "message".to_string(),
            serde_json::json!({"type": "string", "description": "Summary of the cache flush operation"}),
        ),
        (
            "workers_flushed".to_string(),
            serde_json::json!({"type": "integer", "minimum": 0, "description": "Number of workers whose cache flush succeeded"}),
        ),
        (
            "total_http_workers".to_string(),
            serde_json::json!({"type": "integer", "minimum": 0, "description": "Number of registered HTTP workers"}),
        ),
        (
            "total_grpc_workers".to_string(),
            serde_json::json!({"type": "integer", "minimum": 0, "description": "Number of registered gRPC workers, plus direct-ZMQ workers with an available flush-capable connection"}),
        ),
        (
            "total_zmq_workers_skipped".to_string(),
            serde_json::json!({"type": "integer", "minimum": 0, "description": "Number of registered direct-ZMQ workers skipped because no flush-capable connection was available (including transports without cache flush or pending handshakes)"}),
        ),
        (
            "total_workers".to_string(),
            serde_json::json!({"type": "integer", "minimum": 0, "description": "Total number of registered workers"}),
        ),
        (
            "controller_cache".to_string(),
            serde_json::json!({
                "type": "string",
                "enum": ["unsupported"],
                "description": "Present when a remote Grand Central controller did not implement FlushWorkerCache and controller prefix caches could not be cleared"
            }),
        ),
    ]);
    let mut required = vec![
        "status",
        "message",
        "workers_flushed",
        "total_http_workers",
        "total_grpc_workers",
        "total_zmq_workers_skipped",
        "total_workers",
    ];
    for (name, schema) in extra {
        properties.insert((*name).to_string(), schema.clone());
        required.push(name);
    }
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "description": description,
        "properties": properties,
        "required": required
    })
}

fn flush_cache_responses() -> BTreeMap<String, Response> {
    let successful = serde_json::json!({
        "type": "array",
        "description": "Worker addresses whose cache flush succeeded, with credentials and query parameters masked",
        "items": {"type": "string"}
    });
    let failed_item = failed_worker_item(
        "Worker address with credentials and query parameters masked",
        "Error reported while flushing the worker's cache",
    );
    let partial_failed = serde_json::json!({
        "type": "array",
        "description": "Workers whose cache flush failed",
        "minItems": 1,
        "items": failed_item.clone()
    });
    let error_failed = serde_json::json!({
        "type": "array",
        "description": "Workers whose cache flush failed; empty when every worker flush succeeded before gateway cleanup failed",
        "items": failed_item
    });
    let cleanup_error = serde_json::json!({
        "type": "string",
        "description": "Error from clearing the gateway's local policy caches after flushing workers"
    });
    BTreeMap::from([
        (
            "200".to_string(),
            inline_status_response(
                "No attempted worker cache flush failed (every attempted worker flushed, or no flush-capable worker connection was available)",
                flush_cache_schema(
                    "success",
                    "Cache flush completed with no failed worker attempts",
                    &[],
                ),
            ),
        ),
        (
            "206".to_string(),
            inline_status_response(
                "At least one worker failed to flush its cache; per-worker outcomes are in successful and failed",
                flush_cache_schema(
                    "partial_success",
                    "Cache flush failed on at least one worker",
                    &[("successful", successful.clone()), ("failed", partial_failed)],
                ),
            ),
        ),
        (
            "500".to_string(),
            inline_status_response(
                "Workers were flushed, but clearing the gateway's local policy caches failed; per-worker outcomes are preserved",
                flush_cache_schema(
                    "error",
                    "Gateway policy cache cleanup failed after flushing workers",
                    &[
                        ("cache_cleanup_error", cleanup_error),
                        ("successful", successful),
                        ("failed", error_failed),
                    ],
                ),
            ),
        ),
    ])
}

fn profile_schema(status: &str, description: &str, extra: &[(&str, Value)]) -> Value {
    let mut properties = serde_json::Map::from_iter([
        (
            "status".to_string(),
            serde_json::json!({"type": "string", "enum": [status]}),
        ),
        (
            "message".to_string(),
            serde_json::json!({"type": "string", "description": "Summary of the profiling operation"}),
        ),
        (
            "workers_profiled".to_string(),
            serde_json::json!({"type": "integer", "minimum": 0, "description": "Number of workers on which the profiling operation succeeded"}),
        ),
        (
            "total_workers".to_string(),
            serde_json::json!({"type": "integer", "minimum": 0, "description": "Number of targeted workers"}),
        ),
    ]);
    let mut required = vec!["status", "message", "workers_profiled", "total_workers"];
    for (name, schema) in extra {
        properties.insert((*name).to_string(), schema.clone());
        required.push(name);
    }
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "description": description,
        "properties": properties,
        "required": required
    })
}

fn profile_responses(
    ok_desc: &str,
    partial_desc: &str,
    worker_error_name: &str,
    error_name: &str,
) -> BTreeMap<String, Response> {
    let successful = serde_json::json!({
        "type": "array",
        "description": "Worker addresses on which the profiling operation succeeded, with credentials and query parameters masked",
        "items": {"type": "string"}
    });
    let failed = serde_json::json!({
        "type": "array",
        "description": "Workers on which the profiling operation failed",
        "minItems": 1,
        "items": failed_worker_item(
            "Worker address with credentials and query parameters masked",
            "Error reported for this worker",
        )
    });
    BTreeMap::from([
        (
            "200".to_string(),
            inline_status_response(ok_desc, profile_schema("success", ok_desc, &[])),
        ),
        (
            "206".to_string(),
            inline_status_response(
                partial_desc,
                profile_schema(
                    "partial_success",
                    partial_desc,
                    &[("successful", successful), ("failed", failed)],
                ),
            ),
        ),
        (
            "400".to_string(),
            Response {
                description: "Malformed or invalid JSON request body".to_string(),
                content: Some(json_content(worker_error_name)),
            },
        ),
        (
            "404".to_string(),
            inline_status_response(
                "No workers are registered, or no registered worker matched the requested url",
                profile_schema(
                    "error",
                    "No matching workers were available for profiling",
                    &[],
                ),
            ),
        ),
        (
            "413".to_string(),
            inline_status_response(
                "Request body exceeded the payload limit (streamed overrun returns WorkerErrorResponse; declared Content-Length over the limit returns ErrorResponse)",
                serde_json::json!({
                    "oneOf": [schema_ref(worker_error_name), schema_ref(error_name)]
                }),
            ),
        ),
        (
            "415".to_string(),
            Response {
                description: "Unsupported Content-Encoding on the request body".to_string(),
                content: Some(json_content(worker_error_name)),
            },
        ),
    ])
}

fn refused_with(
    mut responses: BTreeMap<String, Response>,
    name: &str,
) -> BTreeMap<String, Response> {
    responses.insert(
        "4XX".to_string(),
        Response {
            description: "The request was refused; the body says why".to_string(),
            content: Some(json_content(name)),
        },
    );
    responses
}

const DRAIN_SCOPE: &str = "For this registration, stopped prevents new regular HTTP serving handoffs by this gateway, not later socket writes by admitted attempts. \
    drained additionally means all owners of uploads and upstream and downstream responses have finished or been dropped. An idle registration can go directly to drained. \
    A PATCH, label refresh or replacement can create a new registration at the same URL. Even when the new registration is drained, work admitted under an earlier registration may still be running on the same backend. \
    Receipts also exclude realtime sessions, /engine_metrics, cache flush, profiling, health probes, other management traffic and detached backend work.";

fn worker_drain_schema(status: bool) -> Value {
    let mut properties = serde_json::json!({
        "worker_id": {"type": "string"},
        "registration_revision": {"type": "integer", "minimum": 0, "maximum": u64::MAX},
        "gateway_instance_id": {
            "type": "string", "format": "uuid",
            "description": "The issuing gateway's instance_id returned by /inflight"
        },
        "receipt_id": {"type": "string", "format": "uuid"},
        "status_url": {"type": "string", "description": "Relative path to poll on the issuing gateway"}
    });
    let mut required = vec![
        "worker_id",
        "registration_revision",
        "gateway_instance_id",
        "receipt_id",
        "status_url",
    ];
    if status {
        properties["state"] = serde_json::json!({
            "type": "string",
            "enum": ["pending", "stopped", "drained", "not_proven"],
            "description": format!("pending does not prove a fence and can persist after a failed job. {DRAIN_SCOPE} not_proven means this registration was removed or replaced before fencing.")
        });
        properties["reason"] = serde_json::json!({
            "type": "string", "enum": ["registration_changed"],
            "description": "Present only when state is not_proven"
        });
        required.push("state");
    }
    serde_json::json!({
        "type": "object", "additionalProperties": false,
        "properties": properties, "required": required
    })
}

fn plain_text() -> MediaType {
    MediaType {
        schema: serde_json::json!({"type": "string"}),
    }
}

fn drain_middleware_responses(edge_error: &str) -> BTreeMap<String, Response> {
    let mut content = json_content(edge_error);
    content.insert("text/plain".into(), plain_text());
    let mut responses = status_response(
        "413",
        edge_error,
        "request_body_too_large: declared Content-Length exceeds the gateway limit",
    );
    responses.insert("401".into(), Response {
        description: "Missing or invalid credentials. Control-plane authentication returns plain text; the shared-key fallback returns JSON with error.code invalid_api_key.".into(),
        content: Some(content),
    });
    responses
}

fn worker_deletion_responses(worker_error: &str, edge_error: &str) -> BTreeMap<String, Response> {
    let accepted = inline_status_response(
        "Removal queued or deferred, not necessarily fenced. Losing this response does not cancel an accepted job. \
         Repeated strict DELETEs for the same registration reuse its receipt without extending its lifetime of up to 48 hours from the original reservation. \
         At capacity the gateway evicts the oldest eligible terminal receipt (drained or not_proven) at reservation time. \
         Receipts with submissions in progress and live pending or stopped receipts are not eligible.",
        serde_json::json!({
            "type": "object", "additionalProperties": false,
            "properties": {
                "status": {"type": "string", "enum": ["accepted"]},
                "worker_id": {"type": "string"},
                "message": {"type": "string"},
                "drain": schema_ref("DrainReceipt")
            },
            "required": ["status", "worker_id", "message"]
        }),
    );
    let mut responses = refused_with(drain_middleware_responses(edge_error), worker_error);
    responses.insert("202".into(), accepted);
    responses.insert(
        "403".into(),
        Response {
            description: "The control-plane admin role is required to remove a worker.".into(),
            content: Some(BTreeMap::from([("text/plain".into(), plain_text())])),
        },
    );
    responses.insert("503".into(), inline_status_response(
        "A top-level code of WORKER_DRAIN_RECEIPTS_FULL means a new receipt was required but none of the gateway's 4,096 slots could be reclaimed. This request submitted no removal. An error.code of server_shutting_down means the gateway stopped waiting for an answer; the removal may still run.",
        serde_json::json!({"oneOf": [schema_ref(worker_error), schema_ref(edge_error)]}),
    ));
    for (code, description) in [
        ("400", "BAD_REQUEST: invalid worker UUID, unknown query key, or duplicate or invalid drain_mode. Only drain_mode=strict is accepted. Strict removal requires health.drain_settle_secs below 86400 seconds."),
        ("404", "WORKER_NOT_FOUND: the worker ID is unknown"),
        ("409", "WORKER_CONTROLLER_OWNED: the controller owns the worker list; WORKER_DRAIN_UNSUPPORTED: strict removal requires one locally managed regular HTTP worker in regular HTTP mode, without IGW, external providers, mesh imports, discovery ownership, DP ranks or Realtime support"),
        ("500", "INTERNAL_SERVER_ERROR: the removal could not be queued. If an audited mutation task fails to return an answer, the response has no body."),
    ] {
        responses.extend(status_response(code, worker_error, description));
    }
    responses
}

fn no_content_response(desc: &str) -> BTreeMap<String, Response> {
    let mut responses = BTreeMap::new();
    responses.insert(
        "204".to_string(),
        Response {
            description: desc.to_string(),
            content: None,
        },
    );
    responses
}

fn path_param(name: &str) -> Parameter {
    Parameter {
        name: name.to_string(),
        location: "path".to_string(),
        required: true,
        schema: ParameterSchema::of("string"),
    }
}

fn uuid_path_param(name: &str) -> Parameter {
    let mut parameter = path_param(name);
    parameter.schema.format = Some("uuid");
    parameter
}

fn optional_query_param(name: &str) -> Parameter {
    typed_query_param(name, ParameterSchema::of("string"))
}

fn typed_query_param(name: &str, schema: ParameterSchema) -> Parameter {
    Parameter {
        name: name.to_string(),
        location: "query".to_string(),
        required: false,
        schema,
    }
}

fn operation(
    op_id: &str,
    summary: &str,
    params: Option<Vec<Parameter>>,
    request_body: Option<RequestBody>,
    responses: BTreeMap<String, Response>,
) -> Operation {
    Operation {
        operation_id: op_id.to_string(),
        summary: summary.to_string(),
        parameters: params,
        request_body,
        responses,
        deprecated: false,
        security: None,
    }
}

fn post_endpoint(op_id: &str, summary: &str, req_name: &str, resp_name: &str) -> PathItem {
    PathItem {
        post: Some(operation(
            op_id,
            summary,
            None,
            Some(json_body(req_name)),
            json_response(resp_name, summary),
        )),
        ..PathItem::default()
    }
}

fn get_endpoint(op_id: &str, summary: &str, resp_name: &str) -> PathItem {
    PathItem {
        get: Some(operation(
            op_id,
            summary,
            None,
            None,
            json_response(resp_name, summary),
        )),
        ..PathItem::default()
    }
}

pub const CONTROL_PLANE_ROUTES: &[(&str, &str)] = &[
    ("GET", "/inflight"),
    ("GET", "/config"),
    ("POST", "/secrets/reload"),
    ("GET", "/rate-limits/tenants"),
    ("PUT", "/rate-limits/tenants"),
    ("POST", "/flush_cache"),
    ("POST", "/start_profile"),
    ("POST", "/stop_profile"),
    ("POST", "/heap_profile"),
    ("GET", "/get_loads"),
    ("POST", "/parse/function_call"),
    ("POST", "/parse/reasoning"),
    ("GET", "/policy/explain/{request_id}"),
    ("POST", "/wasm"),
    ("GET", "/wasm"),
    ("DELETE", "/wasm/{module_uuid}"),
    ("POST", "/v1/tokenizers"),
    ("GET", "/v1/tokenizers"),
    ("GET", "/v1/tokenizers/{tokenizer_id}"),
    ("DELETE", "/v1/tokenizers/{tokenizer_id}"),
    ("GET", "/v1/tokenizers/{tokenizer_id}/status"),
    ("POST", "/workers"),
    ("GET", "/workers"),
    ("GET", "/workers/{worker_id}"),
    ("PUT", "/workers/{worker_id}"),
    ("PATCH", "/workers/{worker_id}"),
    ("DELETE", "/workers/{worker_id}"),
    ("GET", "/worker-drains/{gateway_instance_id}/{receipt_id}"),
];

pub const RL_CONTROL_PLANE_ROUTES: &[(&str, &str)] = &[
    ("GET", "/v1/rl/workers"),
    ("GET", "/v1/rl/workers/{worker_id}"),
    ("GET", "/v1/rl/workers/{worker_id}/engine/{path}"),
    ("POST", "/v1/rl/workers/{worker_id}/engine/{path}"),
    ("GET", "/v1/rl/engine/{path}"),
    ("POST", "/v1/rl/engine/{path}"),
];

pub fn document() -> anyhow::Result<OpenApiDoc> {
    let mut schemas = BTreeMap::new();
    let mut paths = BTreeMap::new();

    use openai_protocol::common::{Detail, ErrorDetail, ErrorResponse};
    let error_name = collect_schema(schema_for!(ErrorResponse), &mut schemas)?;
    collect_schema(schema_for!(ErrorDetail), &mut schemas)?;
    collect_schema(schema_for!(Detail), &mut schemas)?;

    use openai_protocol::chat::*;
    let req_name = collect_schema(schema_for!(ChatCompletionRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(ChatCompletionResponse), &mut schemas)?;
    collect_schema(schema_for!(ChatCompletionStreamResponse), &mut schemas)?;
    paths.insert(
        "/v1/chat/completions".to_string(),
        post_endpoint(
            "createChatCompletion",
            "Create chat completion",
            &req_name,
            &resp_name,
        ),
    );

    use openai_protocol::completion::*;
    let req_name = collect_schema(schema_for!(CompletionRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(CompletionResponse), &mut schemas)?;
    collect_schema(schema_for!(CompletionStreamResponse), &mut schemas)?;
    paths.insert(
        "/v1/completions".to_string(),
        post_endpoint(
            "createCompletion",
            "Create completion",
            &req_name,
            &resp_name,
        ),
    );

    use openai_protocol::embedding::*;
    let req_name = collect_schema(schema_for!(EmbeddingRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(EmbeddingResponse), &mut schemas)?;
    paths.insert(
        "/v1/embeddings".to_string(),
        post_endpoint("createEmbedding", "Create embedding", &req_name, &resp_name),
    );

    use openai_protocol::rerank::*;
    let req_name = collect_schema(schema_for!(RerankRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(RerankResponse), &mut schemas)?;
    paths.insert(
        "/v1/rerank".to_string(),
        post_endpoint("createRerank", "Rerank documents", &req_name, &resp_name),
    );

    use openai_protocol::messages::*;
    let req_name = collect_schema(schema_for!(CreateMessageRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(Message), &mut schemas)?;
    collect_schema(schema_for!(MessageStreamEvent), &mut schemas)?;
    paths.insert(
        "/v1/messages".to_string(),
        post_endpoint(
            "createMessage",
            "Create message (Anthropic)",
            &req_name,
            &resp_name,
        ),
    );
    let req_name = collect_schema(schema_for!(CountMessageTokensRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(CountMessageTokensResponse), &mut schemas)?;
    paths.insert(
        "/v1/messages/count_tokens".to_string(),
        post_endpoint(
            "countMessageTokens",
            "Count message tokens (Anthropic)",
            &req_name,
            &resp_name,
        ),
    );

    use openai_protocol::responses::*;
    let req_name = collect_schema(schema_for!(ResponsesRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(ResponsesResponse), &mut schemas)?;
    paths.insert(
        "/v1/responses".to_string(),
        post_endpoint("createResponse", "Create response", &req_name, &resp_name),
    );
    let response_id_param = vec![path_param("response_id")];
    paths.insert(
        "/v1/responses/{response_id}".to_string(),
        PathItem {
            get: Some(operation(
                "getResponse",
                "Get a response by ID",
                Some(response_id_param.clone()),
                None,
                json_response(&resp_name, "Get a response by ID"),
            )),
            delete: Some(operation(
                "deleteResponse",
                "Delete a response",
                Some(response_id_param.clone()),
                None,
                no_content_response("Response deleted"),
            )),
            ..PathItem::default()
        },
    );
    paths.insert(
        "/v1/responses/{response_id}/cancel".to_string(),
        PathItem {
            post: Some(operation(
                "cancelResponse",
                "Cancel an in-progress response. HTTP fan-out skips strictly fenced regular workers. \
                 Decode workers and exempt workers are unaffected. Drain receipts do not track detached backend work.",
                Some(response_id_param.clone()),
                None,
                {
                    let mut responses = json_response(
                        &resp_name,
                        "The first 2xx ends the search. Otherwise a worker refusal takes priority over a transport or body read failure, and either takes priority over a 404. Skipped workers do not count.",
                    );
                    for (status, reason) in [
                        ("404", "A 404 can miss the response holder if that worker was skipped. It does not prove the response is absent or cancelled."),
                        ("503", "When all targeted branches are strictly fenced, the gateway returns a local error with error.code worker_draining without contacting a worker."),
                    ] {
                        responses.insert(status.into(), Response {
                            description: format!("{reason} Local errors use JSON {error_name}. An attempted worker's failure can instead pass through with its own media type and body, including arbitrary JSON."),
                            content: Some(BTreeMap::from([("*/*".into(), MediaType { schema: serde_json::json!({}) })])),
                        });
                    }
                    responses
                },
            )),
            ..PathItem::default()
        },
    );
    let mut input_items_content = BTreeMap::new();
    input_items_content.insert(
        "application/json".to_string(),
        MediaType {
            schema: serde_json::json!({
                "type": "object",
                "description": "Paginated list envelope with {object, data, first_id, last_id, has_more}"
            }),
        },
    );
    let mut input_items_responses = BTreeMap::new();
    input_items_responses.insert(
        "200".to_string(),
        Response {
            description: "List input items for a response".to_string(),
            content: Some(input_items_content),
        },
    );
    paths.insert(
        "/v1/responses/{response_id}/input_items".to_string(),
        PathItem {
            get: Some(operation(
                "listResponseInputItems",
                "List input items for a response",
                Some(
                    response_id_param
                        .into_iter()
                        .chain([
                            typed_query_param("limit", ParameterSchema::of("integer")),
                            optional_query_param("order"),
                            optional_query_param("after"),
                            typed_query_param("include", ParameterSchema::array_of("string")),
                        ])
                        .collect(),
                ),
                None,
                input_items_responses,
            )),
            ..PathItem::default()
        },
    );

    use openai_protocol::classify::*;
    let req_name = collect_schema(schema_for!(ClassifyRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(ClassifyResponse), &mut schemas)?;
    collect_schema(schema_for!(ClassifyData), &mut schemas)?;
    paths.insert(
        "/v1/classify".to_string(),
        post_endpoint("classify", "Classify text", &req_name, &resp_name),
    );

    use openai_protocol::parser::*;
    let req_name = collect_schema(schema_for!(ParseFunctionCallRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(ParseFunctionCallResponse), &mut schemas)?;
    paths.insert(
        "/parse/function_call".to_string(),
        post_endpoint(
            "parseFunctionCall",
            "Parse function calls from model output",
            &req_name,
            &resp_name,
        ),
    );
    let req_name = collect_schema(schema_for!(SeparateReasoningRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(SeparateReasoningResponse), &mut schemas)?;
    paths.insert(
        "/parse/reasoning".to_string(),
        post_endpoint(
            "separateReasoning",
            "Separate reasoning from model output",
            &req_name,
            &resp_name,
        ),
    );

    // Worker mutation endpoints return 202 Accepted with ad-hoc JSON, not WorkerApiResponse, and
    // list returns a different stats shape than WorkerListResponse, so inline schemas are used.
    use openai_protocol::worker::*;
    let worker_spec_name = collect_schema(schema_for!(WorkerSpec), &mut schemas)?;
    let worker_info_name = collect_schema(schema_for!(WorkerInfo), &mut schemas)?;
    let worker_update_name = collect_schema(schema_for!(WorkerUpdateRequest), &mut schemas)?;
    let worker_error_name = collect_schema(schema_for!(WorkerErrorResponse), &mut schemas)?;
    schemas.insert("DrainReceipt".to_string(), worker_drain_schema(false));
    schemas.insert("DrainStatus".to_string(), worker_drain_schema(true));

    let worker_accepted_schema = serde_json::json!({
        "type": "object",
        "description": "202 Accepted response with {status, worker_id, message/url/location}",
        "properties": {
            "status": {"type": "string"},
            "worker_id": {"type": "string"},
            "message": {"type": "string"},
            "url": {"type": "string"},
            "location": {"type": "string"}
        }
    });
    let worker_accepted_response = |desc: &str| -> BTreeMap<String, Response> {
        let mut responses = BTreeMap::new();
        let mut content = BTreeMap::new();
        content.insert(
            "application/json".to_string(),
            MediaType {
                schema: worker_accepted_schema.clone(),
            },
        );
        responses.insert(
            "202".to_string(),
            Response {
                description: desc.to_string(),
                content: Some(content),
            },
        );
        responses
    };

    let worker_list_schema = serde_json::json!({
        "type": "object",
        "description": "Worker list with stats",
        "properties": {
            "workers": {
                "type": "array",
                "items": { "$ref": format!("#/components/schemas/{worker_info_name}") }
            },
            "total": {"type": "integer"},
            "stats": {
                "type": "object",
                "properties": {
                    "prefill_count": {"type": "integer"},
                    "decode_count": {"type": "integer"},
                    "regular_count": {"type": "integer"}
                }
            }
        }
    });
    let mut worker_list_content = BTreeMap::new();
    worker_list_content.insert(
        "application/json".to_string(),
        MediaType {
            schema: worker_list_schema,
        },
    );
    let mut worker_list_responses = BTreeMap::new();
    worker_list_responses.insert(
        "200".to_string(),
        Response {
            description: "List all workers".to_string(),
            content: Some(worker_list_content),
        },
    );

    paths.insert(
        "/workers".to_string(),
        PathItem {
            get: Some(operation(
                "listWorkers",
                "List the workers, or with format=manifest the file provider's manifest",
                Some(vec![
                    optional_query_param("model"),
                    optional_query_param("format"),
                    optional_query_param("origin"),
                ]),
                None,
                refused_with(worker_list_responses, &worker_error_name),
            )),
            post: Some(operation(
                "createWorker",
                "Register a new worker",
                None,
                Some(json_body(&worker_spec_name)),
                refused_with(
                    worker_accepted_response("Worker creation accepted"),
                    &worker_error_name,
                ),
            )),
            ..PathItem::default()
        },
    );
    let worker_id_param = vec![path_param("worker_id")];
    paths.insert(
        "/workers/{worker_id}".to_string(),
        PathItem {
            post: None,
            get: Some(operation(
                "getWorker",
                "Get worker by ID",
                Some(worker_id_param.clone()),
                None,
                refused_with(
                    json_response(&worker_info_name, "Get worker by ID"),
                    &worker_error_name,
                ),
            )),
            put: Some(operation(
                "replaceWorker",
                "Replace a worker: its whole spec, re-registered",
                Some(worker_id_param.clone()),
                Some(json_body(&worker_spec_name)),
                refused_with(
                    worker_accepted_response("Worker replacement accepted"),
                    &worker_error_name,
                ),
            )),
            patch: Some(operation(
                "updateWorker",
                "Update a worker: priority, cost, labels, API key or health checks",
                Some(worker_id_param.clone()),
                Some(json_body(&worker_update_name)),
                {
                    let mut responses = refused_with(
                        worker_accepted_response("Worker update accepted"),
                        &worker_error_name,
                    );
                    responses.extend(status_response(
                        "409",
                        &worker_error_name,
                        "Worker update conflict. WORKER_ALREADY_EXISTS with Retry-After means this registration is permanently fenced. Do not retry PATCH. Retry DELETE with drain_mode=strict after the indicated delay only if removal failed and the same registration is still current.",
                    ));
                    responses
                },
            )),
            delete: Some(operation(
                "deleteWorker",
                &format!("Remove a worker. Omit drain_mode for ordinary removal without a receipt. drain_mode=strict targets only the observed registration and returns a gateway-local receipt. Once applied, its dispatch fence is permanent even if removal fails. A replacement registration is not removed. An unsent request refused by this fence receives 503 worker_draining without retry or reselection. Ordinary removal and replacement do not install this fence. {DRAIN_SCOPE}"),
                Some({
                    let mut params = worker_id_param;
                    params.push(typed_query_param("drain_mode", ParameterSchema {
                        values: Some(&["strict"]),
                        ..ParameterSchema::of("string")
                    }));
                    params
                }),
                None,
                worker_deletion_responses(&worker_error_name, &error_name),
            )),
        },
    );
    paths.insert(
        "/worker-drains/{gateway_instance_id}/{receipt_id}".to_string(),
        PathItem {
            get: Some(operation(
                "getWorkerDrain",
                "Read a worker drain receipt on the issuing gateway",
                Some(vec![uuid_path_param("gateway_instance_id"), uuid_path_param("receipt_id")]),
                None,
                {
                    let mut responses = drain_middleware_responses(&error_name);
                    responses.extend(json_response("DrainStatus", "Current registration status on the issuing gateway. Cache-Control: no-store covers receipt lookup, authentication and UUID validation responses, not errors generated by outer middleware."));
                    responses.extend(status_response("400", &worker_error_name, "BAD_REQUEST: invalid gateway or receipt UUID"));
                    responses.extend(status_response("404", &worker_error_name, "WORKER_DRAIN_NOT_FOUND: missing, expired, evicted or foreign receipt; not proof of completion"));
                    responses.extend(status_response("503", &error_name, "server_shutting_down: the gateway stopped waiting for the lookup"));
                    responses
                },
            )),
            ..PathItem::default()
        },
    );

    paths.insert(
        "/flush_cache".to_string(),
        PathItem {
            post: Some(operation(
                "flushCache",
                "Flush the KV cache of every worker",
                None,
                None,
                flush_cache_responses(),
            )),
            ..PathItem::default()
        },
    );
    let start_profile_name = collect_schema(schema_for!(StartProfileRequest), &mut schemas)?;
    let stop_profile_name = collect_schema(schema_for!(StopProfileRequest), &mut schemas)?;
    paths.insert(
        "/start_profile".to_string(),
        PathItem {
            post: Some(operation(
                "startProfile",
                "Start a profiling run on every worker, or on the one `url` names",
                None,
                Some(optional_json_body(&start_profile_name)),
                profile_responses(
                    "Profiling started on every targeted worker",
                    "Profiling failed to start on at least one targeted worker; per-worker outcomes are in successful and failed",
                    &worker_error_name,
                    &error_name,
                ),
            )),
            ..PathItem::default()
        },
    );
    paths.insert(
        "/stop_profile".to_string(),
        PathItem {
            post: Some(operation(
                "stopProfile",
                "Stop the profiling run on every worker, or on the one `url` names",
                None,
                Some(optional_json_body(&stop_profile_name)),
                profile_responses(
                    "Profiling stopped on every targeted worker",
                    "Profiling failed to stop on at least one targeted worker; per-worker outcomes are in successful and failed",
                    &worker_error_name,
                    &error_name,
                ),
            )),
            ..PathItem::default()
        },
    );
    let mut heap_profile_responses = inline_response(
        "The profile was written",
        serde_json::json!({
            "type": "object",
            "description": "Where the heap profile of the gateway process was written",
            "properties": {
                "path": {"type": "string"},
                "prof_active": {"type": "boolean", "description": "Whether the allocator was sampling at the dump"}
            },
            "required": ["path", "prof_active"]
        }),
    );
    heap_profile_responses.insert(
        "default".to_string(),
        Response {
            description:
                "No profile: the build lacks the profiling feature (501), no directory is \
                          configured (404), the allocator is not sampling or the dump failed"
                    .to_string(),
            content: Some(json_content(&error_name)),
        },
    );
    paths.insert(
        "/heap_profile".to_string(),
        PathItem {
            post: Some(operation(
                "dumpHeapProfile",
                "Write a heap profile of the gateway process",
                None,
                None,
                heap_profile_responses,
            )),
            ..PathItem::default()
        },
    );
    paths.insert(
        "/inflight".to_string(),
        PathItem {
            get: Some(operation(
                "listInflightRequests",
                "The requests in flight on this gateway, by process-local id",
                None,
                None,
                inline_response(
                    "The in-flight snapshot",
                    serde_json::json!({
                        "type": "object",
                        "properties": {
                            "instance_id": {"type": "string", "format": "uuid"},
                            "request_ids": {"type": "array", "items": {"type": "integer", "minimum": 0}}
                        },
                        "required": ["instance_id", "request_ids"]
                    }),
                ),
            )),
            ..PathItem::default()
        },
    );

    paths.insert(
        "/config".to_string(),
        PathItem {
            get: Some(operation(
                "getEffectiveConfig",
                "The effective configuration with every secret redacted: the admin role alone, mounted only with control-plane authentication",
                None,
                None,
                inline_response(
                    "The redacted configuration view: the build identity, the secret sources and the configuration",
                    serde_json::json!({
                        "type": "object",
                        "properties": {
                            "build": {"type": "object"},
                            "secret_sources": {"type": "object"},
                            "config": {"type": "object"}
                        },
                        "required": ["build", "secret_sources", "config"]
                    }),
                ),
            )),
            ..PathItem::default()
        },
    );

    paths.insert(
        "/secrets/reload".to_string(),
        PathItem {
            post: Some(operation(
                "reloadSecrets",
                "Read the key files the start read again and put their keys in force, for the requests the gateway accepts; the shared key it sends upstream to its workers keeps the start's value until a restart. The admin role alone, mounted only with control-plane authentication",
                None,
                None,
                {
                    let mut responses = inline_response(
                        "The files read with their entry counts, and whether the serving and the control-plane key sets changed",
                        serde_json::json!({
                            "type": "object",
                            "properties": {
                                "files": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "setting": {"type": "string"},
                                            "path": {"type": "string"},
                                            "entries": {"type": "integer"}
                                        },
                                        "required": ["setting", "path", "entries"]
                                    }
                                },
                                "serving_changed": {"type": "boolean"},
                                "control_plane_changed": {"type": "boolean"}
                            },
                            "required": ["files", "serving_changed", "control_plane_changed"]
                        }),
                    );
                    responses.insert(
                        "409".to_string(),
                        Response {
                            description: "No key was read from a file at start; nothing to reload"
                                .to_string(),
                            content: None,
                        },
                    );
                    responses.insert(
                        "422".to_string(),
                        Response {
                            description: "A file could not be used (unreadable, unparsable, or a key set the start's rules refuse); every key in force stands. The body names the field and the path, never the content"
                                .to_string(),
                            content: None,
                        },
                    );
                    responses
                },
            )),
            ..PathItem::default()
        },
    );

    let tenant_policy = serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "description": "One tenant's limits: the default policy carries no tenant_key, every other entry one",
        "properties": {
            "tenant_key": {"type": "string", "description": "auth:<id>, header:<id>, ip:<address> or anonymous"},
            "tokens_per_minute": {"type": "integer", "minimum": 1},
            "requests_per_minute": {"type": "integer", "minimum": 1},
            "model_rules": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "rule_id": {"type": "string"},
                        "matcher": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "type": {"type": "string", "enum": ["exact", "prefix"]},
                                "value": {"type": "string"}
                            },
                            "required": ["type", "value"]
                        },
                        "tokens_per_minute": {"type": "integer", "minimum": 1},
                        "requests_per_minute": {"type": "integer", "minimum": 1}
                    },
                    "required": ["rule_id", "matcher", "tokens_per_minute", "requests_per_minute"]
                }
            }
        },
        "required": ["tokens_per_minute", "requests_per_minute"]
    });
    let rate_limit_document = serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "description": "The tenant rate-limit policy: the shape of the start's YAML file",
        "properties": {
            "default_policy": tenant_policy.clone(),
            "tenants": {"type": "array", "items": tenant_policy}
        },
        "required": ["default_policy"]
    });
    let revision_fields = serde_json::json!({
        "revision": {"type": "integer", "description": "1 for the start's file, one more per applied write"},
        "etag": {"type": "string", "description": "The quoted SHA-256 of the document as JSON; the ETag header and the If-Match of a write"},
        "applied_at": {"type": "string", "format": "date-time"},
        "principal": {"type": "string", "description": "The control-plane principal that applied the revision, or startup"}
    });
    let mut revision_record = serde_json::json!({
        "type": "object",
        "description": "The document in force and the record of its application",
        "properties": {"document": rate_limit_document.clone()},
        "required": ["document", "revision", "etag", "applied_at", "principal"]
    });
    let mut write_answer = serde_json::json!({
        "type": "object",
        "description": "The revision in force after the write and what the document given means against the one it was checked against",
        "properties": {
            "applied": {"type": "boolean", "description": "false for a dry run: nothing was swapped and the revision stands"},
            "summary": {
                "type": "object",
                "properties": {
                    "tenants": {"type": "integer"},
                    "model_rules": {"type": "integer"},
                    "default_tokens_per_minute": {"type": "integer"},
                    "default_requests_per_minute": {"type": "integer"}
                },
                "required": ["tenants", "model_rules", "default_tokens_per_minute", "default_requests_per_minute"]
            },
            "changes": {
                "type": "object",
                "properties": {
                    "tenants_added": {"type": "array", "items": {"type": "string"}},
                    "tenants_removed": {"type": "array", "items": {"type": "string"}},
                    "tenants_changed": {"type": "array", "items": {"type": "string"}},
                    "default_changed": {"type": "boolean"}
                },
                "required": ["tenants_added", "tenants_removed", "tenants_changed", "default_changed"]
            },
            "buckets": {
                "type": "object",
                "description": "What the application did to the live buckets; absent on a dry run",
                "properties": {
                    "kept": {"type": "integer", "description": "Buckets whose limits stand, kept with their fill"},
                    "replaced": {"type": "integer", "description": "Buckets at new limits, their spending carried"},
                    "dropped": {"type": "integer", "description": "Buckets of a scope the document no longer names"}
                },
                "required": ["kept", "replaced", "dropped"]
            }
        },
        "required": ["applied", "revision", "etag", "applied_at", "principal", "summary", "changes"]
    });
    for (record, fields) in [
        (&mut revision_record, &revision_fields),
        (&mut write_answer, &revision_fields),
    ] {
        if let (Some(properties), Some(fields)) =
            (record["properties"].as_object_mut(), fields.as_object())
        {
            properties.extend(fields.clone());
        }
    }
    let refused = |description: &str| Response {
        description: description.to_string(),
        content: Some(json_content(&worker_error_name)),
    };
    paths.insert(
        "/rate-limits/tenants".to_string(),
        PathItem {
            get: Some(operation(
                "getTenantRateLimits",
                "The tenant rate-limit document in force with its revision and ETag: the admin role alone, mounted only with control-plane authentication",
                None,
                None,
                {
                    let mut responses = inline_response(
                        "The document, its revision, ETag, application time and principal; the same ETag and x-smg-config-revision in the headers",
                        revision_record,
                    );
                    responses.insert(
                        "409".to_string(),
                        refused("No tenant rate limiter is configured, or the backend in use holds no document"),
                    );
                    responses
                },
            )),
            put: Some(operation(
                "putTenantRateLimits",
                "Replace the tenant rate-limit document against the ETag read: checked as the start checks its file, applied as the next revision with the live buckets' fill kept where their limits stand; dry_run=true answers the changes and applies nothing",
                Some(vec![
                    // The precondition of every write and dry run: the ETag read;
                    // without it the route answers 428.
                    Parameter {
                        name: "If-Match".to_string(),
                        location: "header".to_string(),
                        required: true,
                        schema: ParameterSchema::of("string"),
                    },
                    Parameter {
                        name: "dry_run".to_string(),
                        location: "query".to_string(),
                        required: false,
                        schema: ParameterSchema::of("boolean"),
                    },
                ]),
                Some(RequestBody {
                    required: true,
                    content: inline_content(rate_limit_document),
                }),
                {
                    let mut responses = inline_response(
                        "The revision in force after the write (the new one, or the live one on a dry run), the document's summary and its changes against the revision checked",
                        write_answer,
                    );
                    responses.insert(
                        "400".to_string(),
                        refused("The body is not the document, or the document fails the checks the start applies to its file (INVALID_DOCUMENT); the error names the field"),
                    );
                    responses.insert(
                        "409".to_string(),
                        refused("No tenant rate limiter is configured, or the backend in use takes no new policy while running"),
                    );
                    responses.insert(
                        "412".to_string(),
                        refused("If-Match names another revision; the live ETag and revision are in the headers"),
                    );
                    responses.insert(
                        "428".to_string(),
                        refused("If-Match is missing or `*`; read the document first"),
                    );
                    responses
                },
            )),
            ..PathItem::default()
        },
    );

    let wasm_descriptor = serde_json::json!({
        "type": "object",
        "description": "A module to load, and after the load its result",
        "properties": {
            "name": {"type": "string"},
            "file_path": {"type": "string"},
            "module_type": {"type": "string", "enum": ["Middleware"]},
            "attach_points": {"type": "array", "items": {"type": "object", "additionalProperties": true}},
            "add_result": {
                "description": "`{\"Success\": \"<uuid>\"}` or `{\"Error\": \"<reason>\"}`, after the load",
                "type": "object",
                "additionalProperties": true
            }
        },
        "required": ["name", "file_path", "module_type", "attach_points"]
    });
    let wasm_modules = |desc: &str| {
        serde_json::json!({
            "type": "object",
            "description": desc,
            "properties": {"modules": {"type": "array", "items": wasm_descriptor}},
            "required": ["modules"]
        })
    };
    let mut wasm_added = inline_response(
        "Every module loaded; each carries its uuid in `add_result`",
        wasm_modules("The modules with their results"),
    );
    wasm_added.insert(
        "400".to_string(),
        Response {
            description: "A module failed to load; each carries its result in `add_result`. A refused body answers the error envelope instead.".to_string(),
            content: Some(inline_content(serde_json::json!({
                "oneOf": [
                    wasm_modules("The modules with their results"),
                    schema_ref(&worker_error_name)
                ]
            }))),
        },
    );
    paths.insert(
        "/wasm".to_string(),
        PathItem {
            post: Some(operation(
                "addWasmModules",
                "Load WASM modules; 200 when every module loaded, 400 with the per-module result otherwise",
                None,
                Some(RequestBody {
                    required: true,
                    content: inline_content(wasm_modules("The modules to load")),
                }),
                refused_with(wasm_added, &worker_error_name),
            )),
            get: Some(operation(
                "listWasmModules",
                "The loaded WASM modules and their execution metrics",
                None,
                None,
                inline_response(
                    "The modules and the metrics",
                    serde_json::json!({
                        "type": "object",
                        "properties": {
                            "modules": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "module_uuid": {"type": "string", "format": "uuid"},
                                        "module_meta": {"type": "object", "additionalProperties": true}
                                    },
                                    "required": ["module_uuid", "module_meta"]
                                }
                            },
                            "metrics": {
                                "type": "object",
                                "properties": {
                                    "total_executions": {"type": "integer", "minimum": 0},
                                    "successful_executions": {"type": "integer", "minimum": 0},
                                    "failed_executions": {"type": "integer", "minimum": 0},
                                    "total_execution_time_ms": {"type": "integer", "minimum": 0},
                                    "max_execution_time_ms": {"type": "integer", "minimum": 0},
                                    "average_execution_time_ms": {"type": "number"}
                                }
                            }
                        },
                        "required": ["modules", "metrics"]
                    }),
                ),
            )),
            ..PathItem::default()
        },
    );
    paths.insert(
        "/wasm/{module_uuid}".to_string(),
        PathItem {
            delete: Some(operation(
                "removeWasmModule",
                "Unload a WASM module by uuid",
                Some(vec![path_param("module_uuid")]),
                None,
                refused_with(
                    BTreeMap::from([(
                        "200".to_string(),
                        Response {
                            description: "The module was removed".to_string(),
                            content: None,
                        },
                    )]),
                    &worker_error_name,
                ),
            )),
            ..PathItem::default()
        },
    );

    // A gateway under a controller answers both routes 409 in the worker routes' error body; the
    // alias's 401 is the admin key's own answer and is not declared here.
    let worker_load_name = collect_schema(schema_for!(WorkerLoadResponse), &mut schemas)?;
    let loads_operation = |op_id: &str, summary: &str| {
        let mut responses = json_response(&worker_load_name, summary);
        responses.extend(status_response(
            "409",
            &worker_error_name,
            "The gateway is under a controller and polls no worker's load; the code is `LOADS_CONTROLLER_OWNED`",
        ));
        operation(
            op_id,
            summary,
            Some(vec![optional_query_param("model")]),
            None,
            responses,
        )
    };
    paths.insert(
        "/loads".to_string(),
        PathItem {
            get: Some(loads_operation(
                "getLoads",
                "Cached engine load for every worker, plus a fleet aggregate",
            )),
            ..PathItem::default()
        },
    );
    paths.insert(
        "/get_loads".to_string(),
        PathItem {
            get: Some(loads_operation("getLoadsLegacy", "Deprecated alias of /loads").deprecated()),
            ..PathItem::default()
        },
    );

    // `{path}` is the engine route and may contain slashes; the body is free-form; the per-worker
    // proxy mirrors the engine's status, hence the `default` response.
    use openai_protocol::rl::*;
    let rl_workers_name = collect_schema(schema_for!(RlWorkersResponse), &mut schemas)?;
    let rl_entry_name = collect_schema(schema_for!(RlWorkerEntry), &mut schemas)?;
    let rl_outcome_name = collect_schema(schema_for!(RlCallOutcome), &mut schemas)?;
    let rl_fanout_name = collect_schema(schema_for!(RlFanoutResponse), &mut schemas)?;
    let engine_body = || {
        let mut content = BTreeMap::new();
        content.insert(
            "application/json".to_string(),
            MediaType {
                schema: serde_json::json!({
                    "type": "object",
                    "description": "Engine-defined request body, forwarded verbatim",
                    "additionalProperties": true
                }),
            },
        );
        RequestBody {
            required: false,
            content,
        }
    };
    paths.insert(
        "/v1/rl/workers".to_string(),
        get_endpoint(
            "listRlWorkers",
            "List workers for RL control: engine, topology, health, weight version, capabilities",
            &rl_workers_name,
        ),
    );
    paths.insert(
        "/v1/rl/workers/{worker_id}".to_string(),
        PathItem {
            get: Some(operation(
                "getRlWorker",
                "Get one worker for RL control",
                Some(vec![path_param("worker_id")]),
                None,
                json_response(&rl_entry_name, "Get one worker for RL control"),
            )),
            ..PathItem::default()
        },
    );
    let rl_proxy = |op_id: &str, body: Option<RequestBody>| {
        let mut responses =
            json_response(&rl_outcome_name, "The engine's status and body, wrapped");
        responses.insert(
            "default".to_string(),
            Response {
                description: "The engine answered a non-2xx status, wrapped the same way"
                    .to_string(),
                content: Some(json_content(&rl_outcome_name)),
            },
        );
        operation(
            op_id,
            "Proxy one engine-native route to one worker",
            Some(vec![path_param("worker_id"), path_param("path")]),
            body,
            responses,
        )
    };
    paths.insert(
        "/v1/rl/workers/{worker_id}/engine/{path}".to_string(),
        PathItem {
            get: Some(rl_proxy("proxyRlEngineRouteGet", None)),
            post: Some(rl_proxy("proxyRlEngineRoute", Some(engine_body()))),
            ..PathItem::default()
        },
    );
    let rl_fanout = |op_id: &str, body: Option<RequestBody>| {
        let mut responses = json_response(&rl_fanout_name, "Every selected worker succeeded");
        responses.insert(
            "207".to_string(),
            Response {
                description: "At least one selected worker failed; see `failed`".to_string(),
                content: Some(json_content(&rl_fanout_name)),
            },
        );
        let selector = Parameter {
            name: "selector".to_string(),
            location: "query".to_string(),
            required: true,
            schema: ParameterSchema::of("string"),
        };
        operation(
            op_id,
            "Fan one engine-native route out to every worker matching `selector`",
            Some(vec![path_param("path"), selector]),
            body,
            responses,
        )
    };
    paths.insert(
        "/v1/rl/engine/{path}".to_string(),
        PathItem {
            get: Some(rl_fanout("fanoutRlEngineRouteGet", None)),
            post: Some(rl_fanout("fanoutRlEngineRoute", Some(engine_body()))),
            ..PathItem::default()
        },
    );

    use openai_protocol::generate::*;
    let req_name = collect_schema(schema_for!(GenerateRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(GenerateResponse), &mut schemas)?;
    paths.insert(
        "/generate".to_string(),
        post_endpoint(
            "generate",
            "Generate (SGLang native)",
            &req_name,
            &resp_name,
        ),
    );

    use openai_protocol::tokenize::*;
    let req_name = collect_schema(schema_for!(TokenizeRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(TokenizeResponse), &mut schemas)?;
    paths.insert(
        "/v1/tokenize".to_string(),
        post_endpoint("tokenize", "Tokenize text", &req_name, &resp_name),
    );

    let req_name = collect_schema(schema_for!(DetokenizeRequest), &mut schemas)?;
    let resp_name = collect_schema(schema_for!(DetokenizeResponse), &mut schemas)?;
    paths.insert(
        "/v1/detokenize".to_string(),
        post_endpoint("detokenize", "Detokenize tokens", &req_name, &resp_name),
    );

    let add_tokenizer_name = collect_schema(schema_for!(AddTokenizerRequest), &mut schemas)?;
    let tokenizer_added_name = collect_schema(schema_for!(AddTokenizerResponse), &mut schemas)?;
    let tokenizer_list_name = collect_schema(schema_for!(ListTokenizersResponse), &mut schemas)?;
    let tokenizer_info_name = collect_schema(schema_for!(TokenizerInfo), &mut schemas)?;
    let tokenizer_removed_name =
        collect_schema(schema_for!(RemoveTokenizerResponse), &mut schemas)?;
    let mut tokenizer_added = status_response(
        "202",
        &tokenizer_added_name,
        "The load was queued; `id` names the tokenizer, `/status` follows it",
    );
    tokenizer_added.extend(status_response(
        "409",
        &worker_error_name,
        "A tokenizer of that name exists; the error names its id",
    ));
    paths.insert(
        "/v1/tokenizers".to_string(),
        PathItem {
            post: Some(operation(
                "addTokenizer",
                "Load a tokenizer from a path or a hub id",
                None,
                Some(json_body(&add_tokenizer_name)),
                refused_with(tokenizer_added, &worker_error_name),
            )),
            get: Some(operation(
                "listTokenizers",
                "The loaded tokenizers",
                None,
                None,
                json_response(&tokenizer_list_name, "The loaded tokenizers"),
            )),
            ..PathItem::default()
        },
    );
    let tokenizer_id_param = vec![path_param("tokenizer_id")];
    paths.insert(
        "/v1/tokenizers/{tokenizer_id}".to_string(),
        PathItem {
            get: Some(operation(
                "getTokenizer",
                "One loaded tokenizer, by id or name",
                Some(tokenizer_id_param.clone()),
                None,
                refused_with(
                    json_response(&tokenizer_info_name, "The tokenizer"),
                    &worker_error_name,
                ),
            )),
            delete: Some(operation(
                "removeTokenizer",
                "Unload a tokenizer, by id or name",
                Some(tokenizer_id_param.clone()),
                None,
                refused_with(
                    json_response(&tokenizer_removed_name, "The tokenizer was removed"),
                    &worker_error_name,
                ),
            )),
            ..PathItem::default()
        },
    );
    paths.insert(
        "/v1/tokenizers/{tokenizer_id}/status".to_string(),
        PathItem {
            get: Some(operation(
                "getTokenizerStatus",
                "Where a queued tokenizer load stands: pending, processing, completed or failed",
                Some(tokenizer_id_param),
                None,
                refused_with(
                    json_response(&tokenizer_added_name, "The load's status"),
                    &worker_error_name,
                ),
            )),
            ..PathItem::default()
        },
    );

    paths.insert(
        "/policy/explain/{request_id}".to_string(),
        PathItem {
            get: Some(operation(
                "explainRoutingDecision",
                "The newest routing decision Grand Central kept of one request, where the policy spec sets explain.sample",
                Some(vec![path_param("request_id")]),
                None,
                refused_with(
                    inline_response(
                        "The kept decision, each worker with its address",
                        serde_json::json!({
                            "type": "object",
                            "properties": {"decision": {"type": "object"}},
                            "required": ["decision"]
                        }),
                    ),
                    &worker_error_name,
                ),
            )),
            ..PathItem::default()
        },
    );

    use openai_protocol::models::ListModelsResponse as OpenAIListModelsResponse;
    let resp_name = collect_schema(schema_for!(OpenAIListModelsResponse), &mut schemas)?;
    paths.insert(
        "/v1/models".to_string(),
        get_endpoint("listModels", "List available models", &resp_name),
    );

    let bearer = vec![BTreeMap::from([(BEARER_SCHEME.to_string(), Vec::new())])];
    for (method, path) in CONTROL_PLANE_ROUTES.iter().chain(RL_CONTROL_PLANE_ROUTES) {
        let operation = paths
            .get_mut(*path)
            .and_then(|item: &mut PathItem| item.operation_mut(method))
            .ok_or_else(|| {
                anyhow::anyhow!("{method} {path} is a control-plane route without an operation")
            })?;
        operation.security = Some(bearer.clone());
    }

    Ok(OpenApiDoc {
        openapi: "3.1.0".to_string(),
        info: Info {
            title: "SMG (Shepherd Model Gateway) API".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            description: "OpenAI-compatible API with Anthropic Messages and SGLang native support"
                .to_string(),
        },
        paths,
        components: Components {
            schemas,
            security_schemes: bearer_scheme(),
        },
    })
}

#[cfg(test)]
#[path = "../tests/unit/tests.rs"]
mod tests;
