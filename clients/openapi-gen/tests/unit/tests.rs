use std::collections::BTreeSet;

use serde_json::json;

use super::*;

fn document_value() -> Value {
    serde_json::to_value(document().expect("the document builds")).expect("it serializes")
}

fn listed_routes() -> BTreeSet<(String, String)> {
    CONTROL_PLANE_ROUTES
        .iter()
        .chain(RL_CONTROL_PLANE_ROUTES)
        .map(|(method, path)| (method.to_lowercase(), path.to_string()))
        .collect()
}

#[test]
fn every_control_plane_route_has_an_operation_that_takes_the_bearer() {
    let doc = document_value();

    for (method, path) in listed_routes() {
        let operation = &doc["paths"][&path][&method];
        assert!(operation.is_object(), "{method} {path} has no operation");
        assert_eq!(
            operation["security"],
            json!([{ BEARER_SCHEME: [] }]),
            "{method} {path} does not take the bearer"
        );
    }
    assert_eq!(
        doc["components"]["securitySchemes"][BEARER_SCHEME]["scheme"],
        json!("bearer")
    );
}

#[test]
fn only_the_listed_routes_take_the_bearer() {
    let doc = document_value();
    let listed = listed_routes();

    for (path, item) in doc["paths"].as_object().expect("the paths") {
        for (method, operation) in item.as_object().expect("a path item") {
            let takes_bearer = operation.get("security").is_some();
            assert_eq!(
                takes_bearer,
                listed.contains(&(method.clone(), path.clone())),
                "{method} {path}: takes the bearer {takes_bearer}, listed otherwise"
            );
        }
    }
}

#[test]
fn the_worker_routes_take_the_types_the_gateway_reads() {
    let doc = document_value();
    let item = &doc["paths"]["/workers/{worker_id}"];
    let body_schema = |method: &str| {
        item[method]["requestBody"]["content"]["application/json"]["schema"]["$ref"].clone()
    };

    assert_eq!(body_schema("put"), json!("#/components/schemas/WorkerSpec"));
    assert_eq!(
        body_schema("patch"),
        json!("#/components/schemas/WorkerUpdateRequest")
    );
    assert_eq!(
        item["delete"]["responses"]["4XX"]["content"]["application/json"]["schema"]["$ref"],
        json!("#/components/schemas/WorkerErrorResponse")
    );
    assert_eq!(
        doc["paths"]["/workers"]["get"]["parameters"][0]["name"],
        json!("model")
    );
}

#[test]
fn worker_drain_contract() {
    let doc = document_value();
    let worker = "/workers/{worker_id}";
    let drain = "/worker-drains/{gateway_instance_id}/{receipt_id}";
    let delete = &doc["paths"][worker]["delete"];
    let get = &doc["paths"][drain]["get"];
    assert_eq!(delete["operationId"], "deleteWorker");
    assert_eq!(
        delete["parameters"],
        json!([
            {"name":"worker_id", "in":"path", "required":true, "schema":{"type":"string"}},
            {"name":"report_drain", "in":"query", "required":false, "schema":{"type":"boolean","default":false}}
        ])
    );
    assert_eq!(get["operationId"], "getWorkerDrain");
    assert_eq!(
        get["parameters"],
        json!([
            {"name":"gateway_instance_id", "in":"path", "required":true, "schema":{"type":"string","format":"uuid"}},
            {"name":"receipt_id", "in":"path", "required":true, "schema":{"type":"string","format":"uuid"}}
        ])
    );

    let accepted = response_schema(&doc, worker, "delete", "202").expect("accepted removal");
    assert_eq!(
        accepted["required"],
        json!(["status", "worker_id", "message"])
    );
    assert_eq!(accepted["properties"]["drain"], schema_ref("DrainReceipt"));
    for (path, method) in [("/workers", "post"), (worker, "put"), (worker, "patch")] {
        let schema = response_schema(&doc, path, method, "202").expect("accepted worker write");
        assert!(schema["properties"].get("drain").is_none());
    }

    assert_eq!(
        response_schema(&doc, drain, "get", "200").expect("status"),
        &schema_ref("DrainStatus")
    );
    let receipt = &doc["components"]["schemas"]["DrainReceipt"];
    let status = &doc["components"]["schemas"]["DrainStatus"];
    let mut fields = vec![
        "worker_id",
        "registration_revision",
        "gateway_instance_id",
        "receipt_id",
        "status_url",
    ];
    assert_eq!(receipt["required"], json!(fields));
    for field in &fields {
        let property = &receipt["properties"][*field];
        assert_eq!(property, &status["properties"][*field]);
        assert_eq!(
            property["type"],
            if *field == "registration_revision" {
                "integer"
            } else {
                "string"
            }
        );
    }
    assert_eq!(
        receipt["properties"]["registration_revision"]["maximum"],
        json!(u64::MAX)
    );
    fields.push("state");
    assert_eq!(status["required"], json!(fields));
    assert_eq!(
        status["properties"]["state"]["enum"],
        json!(["pending", "stopped", "drained", "not_proven"])
    );
    assert_eq!(
        status["properties"]["reason"]["enum"],
        json!(["registration_changed"])
    );
    for (path, method, codes) in [
        (worker, "patch", &["409"][..]),
        (worker, "delete", &["400", "404", "409", "500"][..]),
        (drain, "get", &["400", "404"][..]),
    ] {
        for code in codes {
            assert_eq!(
                response_schema(&doc, path, method, code).expect("refusal"),
                &schema_ref("WorkerErrorResponse")
            );
        }
    }
}

#[test]
fn worker_drain_retention_and_eviction_are_disclosed() {
    let doc = document_value();
    let delete = &doc["paths"]["/workers/{worker_id}"]["delete"]["responses"];
    let accepted = delete["202"]["description"].as_str().expect("retention");
    for detail in [
        "reuse",
        "without extending",
        "up to 48 hours",
        "oldest eligible terminal",
        "drained",
        "not_proven",
    ] {
        assert!(accepted.contains(detail), "{detail}: {accepted}");
    }
    let full = delete["503"]["description"].as_str().expect("capacity");
    assert!(full.contains("WORKER_DRAIN_RECEIPTS_FULL") && full.contains("reclaimed"));
    let missing = &doc["paths"]["/worker-drains/{gateway_instance_id}/{receipt_id}"]["get"]
        ["responses"]["404"];
    assert!(missing["description"]
        .as_str()
        .expect("lookup failure")
        .contains("evicted"));
}

#[test]
fn worker_drain_cancellation_distinguishes_skipped_holders_from_attempted_failures() {
    let doc = document_value();
    let path = "/v1/responses/{response_id}/cancel";
    let cancel = &doc["paths"][path]["post"];
    assert_eq!(cancel["operationId"], "cancelResponse");
    assert_eq!(
        response_schema(&doc, path, "post", "200").expect("success"),
        &schema_ref("ResponsesResponse")
    );
    let responses = &cancel["responses"];
    for code in ["404", "503"] {
        let error = &responses[code];
        let description = error["description"].as_str().expect("cancellation error");
        assert!(description.contains("ErrorResponse") && description.contains("pass through"));
        assert_eq!(error["content"]["*/*"]["schema"], json!({}));
        assert!(error["content"].get("application/json").is_none());
    }
    let unavailable = responses["503"]["description"]
        .as_str()
        .expect("all skipped");
    assert!(unavailable.contains("worker_draining"));
    let missing = responses["404"]["description"]
        .as_str()
        .expect("possible miss");
    assert!(missing.contains("skipped"));
}

#[test]
fn worker_drain_middleware_errors_use_their_own_wire_formats() {
    let doc = document_value();
    let worker = "/workers/{worker_id}";
    let drain = "/worker-drains/{gateway_instance_id}/{receipt_id}";
    let edge_error = schema_ref("ErrorResponse");
    for (path, method) in [(worker, "delete"), (drain, "get")] {
        let unauthorized = &doc["paths"][path][method]["responses"]["401"]["content"];
        assert_eq!(unauthorized["text/plain"]["schema"]["type"], "string");
        assert_eq!(unauthorized["application/json"]["schema"], edge_error);
        assert_eq!(
            response_schema(&doc, path, method, "413").expect("body limit"),
            &edge_error
        );
    }
    let delete = &doc["paths"][worker]["delete"]["responses"];
    assert_eq!(
        delete["403"]["content"],
        json!({"text/plain": {"schema": {"type": "string"}}})
    );
    assert_eq!(
        response_schema(&doc, drain, "get", "503").expect("shutdown"),
        &edge_error
    );
    let unavailable = response_schema(&doc, worker, "delete", "503").expect("capacity or shutdown");
    assert_eq!(
        unavailable["oneOf"],
        json!([schema_ref("WorkerErrorResponse"), edge_error])
    );
}

#[test]
fn the_input_items_list_names_its_paging_parameters() {
    let doc = document_value();
    let parameters: Vec<_> = doc["paths"]["/v1/responses/{response_id}/input_items"]["get"]
        ["parameters"]
        .as_array()
        .expect("the parameters")
        .iter()
        .map(|parameter| {
            (
                parameter["name"].as_str().unwrap_or(""),
                parameter["in"].as_str().unwrap_or(""),
                parameter["required"].as_bool(),
                parameter["schema"]["type"].as_str().unwrap_or(""),
                parameter["schema"]["items"]["type"].as_str(),
            )
        })
        .collect();
    assert_eq!(
        parameters,
        vec![
            ("response_id", "path", Some(true), "string", None),
            ("limit", "query", Some(false), "integer", None),
            ("order", "query", Some(false), "string", None),
            ("after", "query", Some(false), "string", None),
            ("include", "query", Some(false), "array", Some("string")),
        ]
    );
}

#[test]
fn the_rate_limit_document_write_declares_its_precondition_header() {
    let doc = document_value();
    let parameters = doc["paths"]["/rate-limits/tenants"]["put"]["parameters"]
        .as_array()
        .expect("the write's parameters")
        .clone();
    let if_match = parameters
        .iter()
        .find(|parameter| parameter["name"] == json!("If-Match"))
        .expect("the If-Match parameter");
    assert_eq!(if_match["in"], json!("header"));
    assert_eq!(if_match["required"], json!(true));
    assert_eq!(if_match["schema"]["type"], json!("string"));
    assert!(
        parameters
            .iter()
            .any(|parameter| parameter["name"] == json!("dry_run")),
        "the dry run stays declared"
    );
}

#[test]
fn the_module_and_tokenizer_routes_refuse_in_the_worker_envelope() {
    let doc = document_value();
    let envelope = json!("#/components/schemas/WorkerErrorResponse");
    for (path, method, status) in [
        ("/v1/tokenizers", "post", "409"),
        ("/v1/tokenizers", "post", "4XX"),
        ("/v1/tokenizers/{tokenizer_id}", "get", "4XX"),
        ("/v1/tokenizers/{tokenizer_id}", "delete", "4XX"),
        ("/v1/tokenizers/{tokenizer_id}/status", "get", "4XX"),
        ("/wasm", "post", "4XX"),
        ("/wasm/{module_uuid}", "delete", "4XX"),
    ] {
        assert_eq!(
            doc["paths"][path][method]["responses"][status]["content"]["application/json"]
                ["schema"]["$ref"],
            envelope,
            "{method} {path} {status}"
        );
    }
}

#[test]
fn the_kept_decision_route_names_its_parameter_and_refuses_in_the_worker_envelope() {
    let doc = document_value();
    let get = &doc["paths"]["/policy/explain/{request_id}"]["get"];
    assert_eq!(
        get["parameters"],
        json!([{"name": "request_id", "in": "path", "required": true, "schema": {"type": "string"}}]),
        "{get}"
    );
    let answer = &get["responses"]["200"]["content"]["application/json"]["schema"];
    assert_eq!(answer["required"], json!(["decision"]), "{get}");
    assert_eq!(
        get["responses"]["4XX"]["content"]["application/json"]["schema"]["$ref"],
        json!("#/components/schemas/WorkerErrorResponse"),
        "{get}"
    );
}

/// The explicit 400 hides the 4XX range, so the document declares both the per-module results and
/// the refusal envelope under it.
#[test]
fn the_wasm_load_400_declares_the_per_module_shape_and_the_envelope() {
    let doc = document_value();
    let schema =
        &doc["paths"]["/wasm"]["post"]["responses"]["400"]["content"]["application/json"]["schema"];
    let shapes = schema["oneOf"]
        .as_array()
        .unwrap_or_else(|| panic!("the 400 carries no oneOf: {schema}"));
    assert_eq!(shapes.len(), 2, "{schema}");
    assert_eq!(shapes[0]["required"], json!(["modules"]));
    assert_eq!(
        shapes[1]["$ref"],
        json!("#/components/schemas/WorkerErrorResponse")
    );
}

/// The loads routes declare no `4XX`: the alias's 401 is the admin key's own answer, in a body of
/// its own.
#[test]
fn the_loads_routes_refuse_in_the_worker_envelope() {
    let doc = document_value();
    for path in ["/loads", "/get_loads"] {
        let responses = &doc["paths"][path]["get"]["responses"];
        assert_eq!(
            responses["200"]["content"]["application/json"]["schema"]["$ref"],
            json!("#/components/schemas/WorkerLoadResponse"),
            "{path}: {responses}"
        );
        assert_eq!(
            responses["409"]["content"]["application/json"]["schema"]["$ref"],
            json!("#/components/schemas/WorkerErrorResponse"),
            "{path}: {responses}"
        );
        assert!(responses["4XX"].is_null(), "{path}: {responses}");
    }
}

const SUPPORTED_SCHEMA_KEYS: &[&str] = &[
    "$ref",
    "oneOf",
    "type",
    "enum",
    "minimum",
    "required",
    "properties",
    "additionalProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "description",
    "title",
];

const SUPPORTED_SCHEMA_TYPES: &[&str] = &[
    "object", "array", "string", "integer", "number", "boolean", "null",
];

fn check_schema_supported(
    doc: &Value,
    schema: &Value,
    at: &str,
    seen_refs: &mut BTreeSet<String>,
) -> Result<(), String> {
    let schema_obj = schema
        .as_object()
        .ok_or_else(|| format!("{at}: expected schema object, got {schema}"))?;
    for key in schema_obj.keys() {
        if !SUPPORTED_SCHEMA_KEYS.contains(&key.as_str()) {
            return Err(format!("{at}: unsupported schema keyword `{key}`"));
        }
    }
    if let Some(reference) = schema_obj.get("$ref") {
        for key in schema_obj.keys() {
            if !matches!(key.as_str(), "$ref" | "description" | "title") {
                return Err(format!("{at}: unsupported $ref sibling keyword `{key}`"));
            }
        }
        let reference = reference
            .as_str()
            .ok_or_else(|| format!("{at}: non-string $ref {reference}"))?;
        let name = reference
            .strip_prefix("#/components/schemas/")
            .ok_or_else(|| format!("{at}: unsupported $ref {reference}"))?;
        let target = doc["components"]["schemas"]
            .get(name)
            .ok_or_else(|| format!("{at}: unresolved $ref {reference}"))?;
        if seen_refs.insert(reference.to_string()) {
            check_schema_supported(doc, target, at, seen_refs)?;
        }
        return Ok(());
    }
    if let Some(expected_type) = schema_obj.get("type") {
        let valid = match expected_type {
            Value::String(kind) => SUPPORTED_SCHEMA_TYPES.contains(&kind.as_str()),
            Value::Array(kinds) => {
                !kinds.is_empty()
                    && kinds.iter().all(|kind| {
                        kind.as_str()
                            .is_some_and(|name| SUPPORTED_SCHEMA_TYPES.contains(&name))
                    })
            }
            _ => false,
        };
        if !valid {
            return Err(format!("{at}: unsupported schema type {expected_type}"));
        }
    }
    if let Some(additional) = schema_obj.get("additionalProperties") {
        if !additional.is_boolean() {
            return Err(format!(
                "{at}: unsupported non-boolean additionalProperties {additional}"
            ));
        }
    }
    if let Some(branches) = schema_obj.get("oneOf") {
        let branches = branches
            .as_array()
            .ok_or_else(|| format!("{at}: non-array oneOf {branches}"))?;
        for (idx, branch) in branches.iter().enumerate() {
            check_schema_supported(doc, branch, &format!("{at}.oneOf[{idx}]"), seen_refs)?;
        }
    }
    if let Some(props) = schema_obj.get("properties") {
        let props = props
            .as_object()
            .ok_or_else(|| format!("{at}: non-object properties {props}"))?;
        for (key, prop_schema) in props {
            check_schema_supported(doc, prop_schema, &format!("{at}.{key}"), seen_refs)?;
        }
    }
    if let Some(prefix) = schema_obj.get("prefixItems") {
        let prefix = prefix
            .as_array()
            .ok_or_else(|| format!("{at}: non-array prefixItems {prefix}"))?;
        for (idx, item_schema) in prefix.iter().enumerate() {
            check_schema_supported(doc, item_schema, &format!("{at}[{idx}]"), seen_refs)?;
        }
    }
    if let Some(item_schema) = schema_obj.get("items") {
        check_schema_supported(doc, item_schema, &format!("{at}[]"), seen_refs)?;
    }
    Ok(())
}

fn validate_against_schema(
    doc: &Value,
    schema: &Value,
    instance: &Value,
    at: &str,
) -> Result<(), String> {
    let mut seen_refs = BTreeSet::new();
    check_schema_supported(doc, schema, at, &mut seen_refs)?;
    validate_against_schema_inner(doc, schema, instance, at)
}

fn validate_against_schema_inner(
    doc: &Value,
    schema: &Value,
    instance: &Value,
    at: &str,
) -> Result<(), String> {
    if let Some(name) = schema
        .get("$ref")
        .and_then(Value::as_str)
        .and_then(|reference| reference.strip_prefix("#/components/schemas/"))
    {
        if let Some(target) = doc["components"]["schemas"].get(name) {
            return validate_against_schema_inner(doc, target, instance, at);
        }
    }

    if let Some(branches) = schema.get("oneOf").and_then(Value::as_array) {
        let mut matches = 0usize;
        let mut errors = Vec::new();
        for (idx, branch) in branches.iter().enumerate() {
            match validate_against_schema_inner(
                doc,
                branch,
                instance,
                &format!("{at}.oneOf[{idx}]"),
            ) {
                Ok(()) => matches += 1,
                Err(err) => errors.push(err),
            }
        }
        if matches != 1 {
            return Err(format!(
                "{at}: expected exactly 1 oneOf branch to match, got {matches} ({})",
                errors.join("; ")
            ));
        }
    }

    if let Some(expected_type) = schema.get("type") {
        let allowed: Vec<&str> = match expected_type {
            Value::String(kind) => vec![kind.as_str()],
            Value::Array(kinds) => kinds.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        let matched = allowed.iter().any(|kind| match *kind {
            "object" => instance.is_object(),
            "array" => instance.is_array(),
            "string" => instance.is_string(),
            "integer" => instance.is_i64() || instance.is_u64(),
            "number" => instance.is_number(),
            "boolean" => instance.is_boolean(),
            "null" => instance.is_null(),
            _ => false,
        });
        if !matched {
            return Err(format!(
                "{at}: expected type {expected_type}, got {instance}"
            ));
        }
    }

    if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
        if !allowed.contains(instance) {
            return Err(format!(
                "{at}: value {instance} not in enum {}",
                Value::Array(allowed.clone())
            ));
        }
    }

    if let Some(minimum) = schema.get("minimum").and_then(Value::as_f64) {
        if let Some(actual) = instance.as_f64() {
            if actual < minimum {
                return Err(format!("{at}: value {actual} is below minimum {minimum}"));
            }
        }
    }

    if let Some(obj) = instance.as_object() {
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for field in required.iter().filter_map(Value::as_str) {
                if !obj.contains_key(field) {
                    return Err(format!("{at}: missing required property `{field}`"));
                }
            }
        }
        let properties = schema.get("properties").and_then(Value::as_object);
        if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
            for key in obj.keys() {
                if !properties.is_some_and(|props| props.contains_key(key)) {
                    return Err(format!("{at}: unexpected property `{key}`"));
                }
            }
        }
        if let Some(props) = properties {
            for (key, value) in obj {
                if let Some(prop_schema) = props.get(key) {
                    validate_against_schema_inner(doc, prop_schema, value, &format!("{at}.{key}"))?;
                }
            }
        }
    }

    if let Some(arr) = instance.as_array() {
        if let Some(min_items) = schema.get("minItems").and_then(Value::as_u64) {
            if (arr.len() as u64) < min_items {
                return Err(format!(
                    "{at}: array length {} is below minItems {min_items}",
                    arr.len()
                ));
            }
        }
        if let Some(max_items) = schema.get("maxItems").and_then(Value::as_u64) {
            if (arr.len() as u64) > max_items {
                return Err(format!(
                    "{at}: array length {} exceeds maxItems {max_items}",
                    arr.len()
                ));
            }
        }
        if let Some(prefix) = schema.get("prefixItems").and_then(Value::as_array) {
            for (idx, item_schema) in prefix.iter().enumerate() {
                if let Some(item) = arr.get(idx) {
                    validate_against_schema_inner(doc, item_schema, item, &format!("{at}[{idx}]"))?;
                }
            }
        }
        if let Some(item_schema) = schema.get("items") {
            for (idx, item) in arr.iter().enumerate() {
                validate_against_schema_inner(doc, item_schema, item, &format!("{at}[{idx}]"))?;
            }
        }
    }

    Ok(())
}

fn response_schema<'a>(
    doc: &'a Value,
    path: &str,
    method: &str,
    status: &str,
) -> Result<&'a Value, String> {
    doc["paths"][path][method]["responses"][status]["content"]["application/json"]
        .get("schema")
        .filter(|schema| schema.is_object())
        .ok_or_else(|| format!("{method} {path} {status}: missing application/json schema"))
}

#[test]
fn flush_cache_responses_match_wire_shapes_for_200_206_and_500() {
    let doc = document_value();
    let responses = doc["paths"]["/flush_cache"]["post"]["responses"]
        .as_object()
        .expect("/flush_cache responses");
    let statuses: BTreeSet<&str> = responses.keys().map(String::as_str).collect();
    assert_eq!(statuses, BTreeSet::from(["200", "206", "500"]));

    let ok_schema = response_schema(&doc, "/flush_cache", "post", "200").expect("200 schema");
    let partial_schema = response_schema(&doc, "/flush_cache", "post", "206").expect("206 schema");
    let err_schema = response_schema(&doc, "/flush_cache", "post", "500").expect("500 schema");
    for (status, schema) in [
        ("200", ok_schema),
        ("206", partial_schema),
        ("500", err_schema),
    ] {
        assert!(
            schema.get("$ref").is_none(),
            "/flush_cache {status} should declare an inline wire schema: {schema}"
        );
    }

    let ok_body = json!({
        "status": "success",
        "message": "Successfully flushed cache on all 2 workers",
        "workers_flushed": 2,
        "total_http_workers": 1,
        "total_grpc_workers": 1,
        "total_zmq_workers_skipped": 0,
        "total_workers": 2
    });
    let zero_workers_body = json!({
        "status": "success",
        "message": "No cache-flush-capable workers available (1 ZMQ workers skipped: no cache-flush RPC)",
        "workers_flushed": 0,
        "total_http_workers": 0,
        "total_grpc_workers": 0,
        "total_zmq_workers_skipped": 1,
        "total_workers": 1
    });
    let partial_body = json!({
        "status": "partial_success",
        "message": "Cache flush: 1 succeeded, 1 failed",
        "workers_flushed": 1,
        "total_http_workers": 2,
        "total_grpc_workers": 0,
        "total_zmq_workers_skipped": 0,
        "total_workers": 2,
        "successful": ["http://***@worker1:8000"],
        "failed": [{"worker": "http://***@worker2:8000", "error": "timeout"}]
    });
    let err_all_ok_body = json!({
        "status": "error",
        "message": "Successfully flushed cache on all 1 workers; gateway cache cleanup failed: task panicked",
        "cache_cleanup_error": "task panicked",
        "workers_flushed": 1,
        "total_http_workers": 1,
        "total_grpc_workers": 0,
        "total_zmq_workers_skipped": 0,
        "total_workers": 1,
        "successful": ["http://***@worker1:8000"],
        "failed": []
    });
    let err_partial_body = json!({
        "status": "error",
        "message": "Cache flush: 1 succeeded, 1 failed; gateway cache cleanup failed: task panicked",
        "cache_cleanup_error": "task panicked",
        "workers_flushed": 1,
        "total_http_workers": 2,
        "total_grpc_workers": 0,
        "total_zmq_workers_skipped": 0,
        "total_workers": 2,
        "successful": ["http://***@worker1:8000"],
        "failed": [{"worker": "http://***@worker2:8000", "error": "timeout"}]
    });

    for (label, schema, body) in [
        ("200", ok_schema, &ok_body),
        ("200 zero workers", ok_schema, &zero_workers_body),
        ("206", partial_schema, &partial_body),
        ("500 all ok", err_schema, &err_all_ok_body),
        ("500 partial", err_schema, &err_partial_body),
    ] {
        validate_against_schema(&doc, schema, body, label)
            .unwrap_or_else(|err| panic!("valid {label} body rejected: {err}"));
    }

    for (label, schema, base) in [
        ("200 unsupported controller_cache", ok_schema, &ok_body),
        (
            "206 unsupported controller_cache",
            partial_schema,
            &partial_body,
        ),
        (
            "500 unsupported controller_cache",
            err_schema,
            &err_all_ok_body,
        ),
    ] {
        let mut with_unsupported = base.clone();
        with_unsupported["controller_cache"] = json!("unsupported");
        validate_against_schema(&doc, schema, &with_unsupported, label)
            .unwrap_or_else(|err| panic!("valid {label} body rejected: {err}"));

        let mut with_invalid = base.clone();
        with_invalid["controller_cache"] = json!("other");
        assert!(validate_against_schema(&doc, schema, &with_invalid, label)
            .unwrap_err()
            .contains("not in enum"));
    }

    let mut ok_with_extra = ok_body.clone();
    ok_with_extra["successful"] = json!([]);
    assert!(
        validate_against_schema(&doc, ok_schema, &ok_with_extra, "200 extra")
            .unwrap_err()
            .contains("unexpected property `successful`")
    );

    let legacy_struct_shape = json!({
        "successful": ["http://worker1:8000"],
        "failed": [["http://worker2:8000", "timeout"]],
        "total_workers": 2,
        "http_workers": 2,
        "grpc_workers": 0,
        "zmq_workers": 0,
        "message": "old shape"
    });
    assert!(
        validate_against_schema(&doc, ok_schema, &legacy_struct_shape, "200 legacy")
            .unwrap_err()
            .contains("missing required property `status`")
    );

    let mut ok_negative = ok_body;
    ok_negative["workers_flushed"] = json!(-1);
    assert!(
        validate_against_schema(&doc, ok_schema, &ok_negative, "200 negative")
            .unwrap_err()
            .contains("below minimum")
    );

    let mut partial_tuple_failed = partial_body.clone();
    partial_tuple_failed["failed"] = json!([["http://worker2:8000", "timeout"]]);
    assert!(
        validate_against_schema(&doc, partial_schema, &partial_tuple_failed, "206 tuple")
            .unwrap_err()
            .contains("expected type \"object\"")
    );

    let mut partial_empty_failed = partial_body.clone();
    partial_empty_failed["failed"] = json!([]);
    assert!(
        validate_against_schema(&doc, partial_schema, &partial_empty_failed, "206 empty")
            .unwrap_err()
            .contains("below minItems 1")
    );

    let mut partial_wrong_status = partial_body;
    partial_wrong_status["status"] = json!("success");
    assert!(
        validate_against_schema(&doc, partial_schema, &partial_wrong_status, "206 status")
            .unwrap_err()
            .contains("not in enum")
    );

    let mut err_missing_cleanup = err_all_ok_body.clone();
    err_missing_cleanup
        .as_object_mut()
        .expect("500 object")
        .remove("cache_cleanup_error");
    assert!(
        validate_against_schema(&doc, err_schema, &err_missing_cleanup, "500 missing")
            .unwrap_err()
            .contains("missing required property `cache_cleanup_error`")
    );

    let mut err_wrong_status = err_all_ok_body.clone();
    err_wrong_status["status"] = json!("partial_success");
    assert!(
        validate_against_schema(&doc, err_schema, &err_wrong_status, "500 status")
            .unwrap_err()
            .contains("not in enum")
    );

    let mut err_tuple_failed = err_all_ok_body;
    err_tuple_failed["failed"] = json!([["http://worker2:8000", "timeout"]]);
    assert!(
        validate_against_schema(&doc, err_schema, &err_tuple_failed, "500 tuple")
            .unwrap_err()
            .contains("expected type \"object\"")
    );

    for (status, schema) in [("206", partial_schema), ("500", err_schema)] {
        let successful_desc = schema["properties"]["successful"]["description"]
            .as_str()
            .expect("successful description");
        let failed_worker_desc = schema["properties"]["failed"]["items"]["properties"]["worker"]
            ["description"]
            .as_str()
            .expect("failed worker description");
        for desc in [successful_desc, failed_worker_desc] {
            assert!(
                desc.contains("credentials") && desc.contains("query"),
                "/flush_cache {status} description should explain URL masking: {desc}"
            );
        }
    }

    let ok_desc = responses["200"]["description"]
        .as_str()
        .expect("200 response description");
    assert!(
        ok_desc.contains("attempted"),
        "/flush_cache 200 description should clarify attempted flushes: {ok_desc}"
    );
    let grpc_desc = ok_schema["properties"]["total_grpc_workers"]["description"]
        .as_str()
        .expect("total_grpc_workers description");
    assert!(
        grpc_desc.contains("gRPC workers, plus direct-ZMQ workers")
            && grpc_desc.contains("connection"),
        "total_grpc_workers description should qualify only direct-ZMQ workers: {grpc_desc}"
    );
    let zmq_skipped_desc = ok_schema["properties"]["total_zmq_workers_skipped"]["description"]
        .as_str()
        .expect("total_zmq_workers_skipped description");
    assert!(
        zmq_skipped_desc.contains("connection") && zmq_skipped_desc.contains("handshake"),
        "total_zmq_workers_skipped description should cover unavailable connections and pending handshakes: {zmq_skipped_desc}"
    );
}

#[test]
fn profile_routes_responses_match_wire_shapes_for_200_206_and_404() {
    let doc = document_value();

    let ok_body = json!({
        "status": "success",
        "message": "Successfully started profiling on all 2 workers",
        "workers_profiled": 2,
        "total_workers": 2
    });
    let partial_body = json!({
        "status": "partial_success",
        "message": "Profile start: 1 succeeded, 1 failed",
        "workers_profiled": 1,
        "total_workers": 2,
        "successful": ["http://***@worker1:8000"],
        "failed": [{"worker": "http://***@worker2:8000", "error": "timeout"}]
    });
    let not_found_body = json!({
        "status": "error",
        "message": "No workers available for profiling",
        "workers_profiled": 0,
        "total_workers": 0
    });

    for (path, req_ref) in [
        ("/start_profile", "#/components/schemas/StartProfileRequest"),
        ("/stop_profile", "#/components/schemas/StopProfileRequest"),
    ] {
        let op = &doc["paths"][path]["post"];
        assert_eq!(
            op["requestBody"]["content"]["application/json"]["schema"]["$ref"],
            json!(req_ref),
            "{path} request body ref"
        );
        let responses = op["responses"].as_object().expect("profile responses");
        let statuses: BTreeSet<&str> = responses.keys().map(String::as_str).collect();
        for status in ["200", "206", "404"] {
            assert!(
                statuses.contains(status),
                "{path} missing profiling status {status}: {statuses:?}"
            );
        }
        assert!(
            !statuses.contains("4XX"),
            "{path} must not declare a 4XX wildcard that misrepresents auth or edge 413 bodies: {statuses:?}"
        );
        for (status, code) in [("400", "BAD_REQUEST"), ("415", "UNSUPPORTED_MEDIA_TYPE")] {
            let schema =
                response_schema(&doc, path, "post", status).unwrap_or_else(|err| panic!("{err}"));
            assert_eq!(
                schema["$ref"],
                json!("#/components/schemas/WorkerErrorResponse"),
                "{path} {status} should reference WorkerErrorResponse"
            );
            validate_against_schema(
                &doc,
                schema,
                &json!({"error": "Refused request body", "code": code}),
                &format!("{path} {status}"),
            )
            .unwrap_or_else(|err| panic!("valid {path} {status} refusal rejected: {err}"));
        }
        let too_large_schema =
            response_schema(&doc, path, "post", "413").unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(
            too_large_schema["oneOf"],
            json!([
                {"$ref": "#/components/schemas/WorkerErrorResponse"},
                {"$ref": "#/components/schemas/ErrorResponse"}
            ]),
            "{path} 413 should accept WorkerErrorResponse or ErrorResponse"
        );
        validate_against_schema(
            &doc,
            too_large_schema,
            &json!({"error": "Request body exceeded the payload limit", "code": "PAYLOAD_TOO_LARGE"}),
            &format!("{path} 413 worker"),
        )
        .unwrap_or_else(|err| panic!("valid {path} 413 WorkerErrorResponse rejected: {err}"));
        validate_against_schema(
            &doc,
            too_large_schema,
            &json!({
                "error": {
                    "message": "Request body exceeded the payload limit (max_payload_size)",
                    "type": "invalid_request_error",
                    "param": null,
                    "code": "request_body_too_large"
                }
            }),
            &format!("{path} 413 edge"),
        )
        .unwrap_or_else(|err| panic!("valid {path} 413 ErrorResponse rejected: {err}"));
        assert!(validate_against_schema(
            &doc,
            too_large_schema,
            &json!({"error": 123}),
            "413 invalid"
        )
        .unwrap_err()
        .contains("expected exactly 1 oneOf branch to match, got 0"));

        let ok_schema = response_schema(&doc, path, "post", "200").expect("200 schema");
        let partial_schema = response_schema(&doc, path, "post", "206").expect("206 schema");
        let not_found_schema = response_schema(&doc, path, "post", "404").expect("404 schema");
        for (status, schema) in [
            ("200", ok_schema),
            ("206", partial_schema),
            ("404", not_found_schema),
        ] {
            assert!(
                schema.get("$ref").is_none(),
                "{path} {status} should declare an inline wire schema: {schema}"
            );
        }

        for (label, schema, body) in [
            ("200", ok_schema, &ok_body),
            ("206", partial_schema, &partial_body),
            ("404", not_found_schema, &not_found_body),
        ] {
            validate_against_schema(&doc, schema, body, &format!("{path} {label}"))
                .unwrap_or_else(|err| panic!("valid {path} {label} body rejected: {err}"));
        }

        let mut ok_with_extra = ok_body.clone();
        ok_with_extra["successful"] = json!([]);
        assert!(
            validate_against_schema(&doc, ok_schema, &ok_with_extra, "200 extra")
                .unwrap_err()
                .contains("unexpected property `successful`")
        );

        let mut ok_negative = ok_body.clone();
        ok_negative["workers_profiled"] = json!(-1);
        assert!(
            validate_against_schema(&doc, ok_schema, &ok_negative, "200 negative")
                .unwrap_err()
                .contains("below minimum")
        );

        let mut partial_tuple = partial_body.clone();
        partial_tuple["failed"] = json!([["http://worker2:8000", "timeout"]]);
        assert!(
            validate_against_schema(&doc, partial_schema, &partial_tuple, "206 tuple")
                .unwrap_err()
                .contains("expected type \"object\"")
        );

        let mut partial_empty = partial_body.clone();
        partial_empty["failed"] = json!([]);
        assert!(
            validate_against_schema(&doc, partial_schema, &partial_empty, "206 empty")
                .unwrap_err()
                .contains("below minItems 1")
        );

        let mut partial_wrong_status = partial_body.clone();
        partial_wrong_status["status"] = json!("success");
        assert!(
            validate_against_schema(&doc, partial_schema, &partial_wrong_status, "206 status")
                .unwrap_err()
                .contains("not in enum")
        );

        let mut not_found_wrong_status = not_found_body.clone();
        not_found_wrong_status["status"] = json!("success");
        assert!(validate_against_schema(
            &doc,
            not_found_schema,
            &not_found_wrong_status,
            "404 status"
        )
        .unwrap_err()
        .contains("not in enum"));

        let mut not_found_with_extra = not_found_body.clone();
        not_found_with_extra["failed"] = json!([]);
        assert!(validate_against_schema(
            &doc,
            not_found_schema,
            &not_found_with_extra,
            "404 extra"
        )
        .unwrap_err()
        .contains("unexpected property `failed`"));

        let successful_desc = partial_schema["properties"]["successful"]["description"]
            .as_str()
            .expect("successful description");
        let failed_worker_desc = partial_schema["properties"]["failed"]["items"]["properties"]
            ["worker"]["description"]
            .as_str()
            .expect("failed worker description");
        for desc in [successful_desc, failed_worker_desc] {
            assert!(
                desc.contains("credentials") && desc.contains("query"),
                "{path} 206 description should explain URL masking: {desc}"
            );
        }
    }
}

#[test]
fn flush_cache_and_profile_do_not_expose_internal_rust_struct_schemas_or_wording() {
    let doc = document_value();
    let schemas = doc["components"]["schemas"]
        .as_object()
        .expect("components.schemas");
    assert!(
        !schemas.contains_key("FlushCacheResult"),
        "FlushCacheResult wire-mismatched struct schema should not be emitted"
    );
    assert!(
        !schemas.contains_key("ProfileResult"),
        "ProfileResult wire-mismatched struct schema should not be emitted"
    );
    let rendered = serde_json::to_string(&doc).expect("serialize doc");
    assert!(
        !rendered.contains("redacted_url"),
        "OpenAPI document leaked Rust method name `redacted_url`"
    );
    assert!(
        !rendered.contains("registry key"),
        "OpenAPI document leaked internal wording `registry key`"
    );
}

#[test]
fn schema_validator_fails_closed_on_unsupported_keywords() {
    let doc = document_value();
    for (label, schema, instance, expected) in [
        (
            "anyOf",
            json!({"anyOf": [{"type": "string"}]}),
            json!("ok"),
            "unsupported schema keyword `anyOf`",
        ),
        (
            "allOf",
            json!({"allOf": [{"type": "string"}]}),
            json!("ok"),
            "unsupported schema keyword `allOf`",
        ),
        (
            "const",
            json!({"type": "string", "const": "success"}),
            json!("success"),
            "unsupported schema keyword `const`",
        ),
        (
            "maximum",
            json!({"type": "integer", "maximum": 1}),
            json!(0),
            "unsupported schema keyword `maximum`",
        ),
        (
            "schema additionalProperties",
            json!({"type": "object", "additionalProperties": {"type": "string"}}),
            json!({"extra": "ok"}),
            "unsupported non-boolean additionalProperties",
        ),
        (
            "oneOf ambiguous",
            json!({"oneOf": [{"type": "string"}, {"type": "string"}]}),
            json!("ok"),
            "expected exactly 1 oneOf branch to match, got 2",
        ),
        (
            "oneOf nested unsupported keyword",
            json!({"oneOf": [{"type": "string"}, {"const": "ok"}]}),
            json!("ok"),
            "unsupported schema keyword `const`",
        ),
        (
            "oneOf nested unresolved ref",
            json!({"oneOf": [{"type": "string"}, {"$ref": "#/components/schemas/NoSuchSchema"}]}),
            json!("ok"),
            "unresolved $ref #/components/schemas/NoSuchSchema",
        ),
        (
            "oneOf nested unsupported property keyword",
            json!({"oneOf": [{"type": "string"}, {"type": "object", "properties": {"x": {"const": 1}}}]}),
            json!("ok"),
            "unsupported schema keyword `const`",
        ),
        (
            "oneOf unknown type name",
            json!({"oneOf": [{"type": "string"}, {"type": "bogus"}]}),
            json!("ok"),
            "unsupported schema type",
        ),
    ] {
        let err = validate_against_schema(&doc, &schema, &instance, label)
            .expect_err(&format!("{label} should fail closed"));
        assert!(
            err.contains(expected),
            "{label}: expected `{expected}`, got `{err}`"
        );
    }
}
