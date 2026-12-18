//! Kimi K3 refuses a strict tool whose parameters no finite arguments
//! satisfy. The check is one-sided: it refuses what it proves endless and
//! serves the rest. The test normalizes first and then validates, as the
//! HTTP extractor does.
use std::time::{Duration, Instant};

use openai_protocol::{chat::ChatCompletionRequest, validated::Normalizable};
use serde_json::{json, Map, Value};
use validator::Validate;

const K3: &str = "kimi-k3";

/// A request to `model` with one tool on the request.
fn with_tool(model: &str, strict: Option<bool>, parameters: Value) -> Value {
    let mut function = json!({"name": "walk", "parameters": parameters});
    if let Some(strict) = strict {
        function["strict"] = json!(strict);
    }
    json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": function}]
    })
}

/// A strict tool to K3 on the request.
fn strict(parameters: Value) -> Value {
    with_tool(K3, Some(true), parameters)
}

/// `request` parsed and normalized, ready to validate.
#[expect(clippy::expect_used, reason = "test helper")]
fn parsed(request: Value) -> ChatCompletionRequest {
    let mut req: ChatCompletionRequest = serde_json::from_value(request).expect("request");
    req.normalize();
    req
}

/// The `invalid_function_parameters` refusal of `req`, as its field and its
/// message.
fn refusal(req: &ChatCompletionRequest) -> Option<(String, String)> {
    let errors = req.validate().err()?;
    errors
        .field_errors()
        .values()
        .flat_map(|errors| errors.iter())
        .find(|error| error.code == "invalid_function_parameters")
        .map(|error| {
            let field = error.params.get("field").and_then(Value::as_str);
            let message = error.message.as_deref().unwrap_or_default();
            (field.unwrap_or_default().to_owned(), message.to_owned())
        })
}

/// A node whose `next` is required and is the node again.
fn self_loop(reference: &str) -> Value {
    json!({
        "type": "object",
        "properties": {"next": {"$ref": reference}},
        "required": ["next"]
    })
}

/// An object whose `name` property is required and has `schema`.
fn requiring(schema: Value) -> Value {
    json!({"type": "object", "properties": {"name": schema}, "required": ["name"]})
}

/// `schema` with `defs` as its `$defs`.
fn with_defs(mut schema: Value, defs: Value) -> Value {
    schema["$defs"] = defs;
    schema
}

#[test]
fn a_strict_k3_tool_that_no_finite_arguments_satisfy_is_refused() {
    let refused = [
        (
            "a required property that refers to #",
            strict(self_loop("#")),
        ),
        (
            "the same through $defs",
            strict(with_defs(
                requiring(json!({"$ref": "#/$defs/node"})),
                json!({"node": self_loop("#/$defs/node")}),
            )),
        ),
        (
            "two definitions that need each other",
            strict(with_defs(
                requiring(json!({"$ref": "#/$defs/a"})),
                json!({
                    "a": requiring(json!({"$ref": "#/$defs/b"})),
                    "b": requiring(json!({"$ref": "#/$defs/a"}))
                }),
            )),
        ),
        (
            "children required with minItems 1 and items back to the node",
            strict(requiring(
                json!({"type": "array", "minItems": 1, "items": {"$ref": "#"}}),
            )),
        ),
        (
            "a loop through allOf",
            strict(requiring(json!({"allOf": [{"$ref": "#"}]}))),
        ),
        (
            "an anyOf whose every branch loops",
            strict(requiring(json!({"anyOf": [
                {"$ref": "#"},
                {"type": "array", "minItems": 2, "items": {"$ref": "#"}}
            ]}))),
        ),
    ];
    for (case, request) in refused {
        let (field, message) = refusal(&parsed(request)).unwrap_or_default();
        assert_eq!(field, "tools[0].function.parameters", "{case}");
        assert_eq!(
            message,
            "Invalid schema for function 'walk' (tools[0].function.parameters): every value \
             needs another copy of itself, so no finite arguments satisfy it",
            "{case}"
        );
    }

    // A tool declared on a system message is judged too, and its place named.
    let on_system = json!({
        "model": K3,
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "", "tools": [{"type": "function", "function": {
                "name": "walk", "strict": true, "parameters": self_loop("#")
            }}]}
        ]
    });
    let (field, message) = refusal(&parsed(on_system)).unwrap_or_default();
    assert_eq!(field, "messages[2].tools[0].function.parameters");
    assert!(
        message.contains("(messages[2].tools[0].function.parameters)"),
        "{message}"
    );
}

#[test]
fn a_strict_k3_tool_the_check_does_not_prove_endless_is_served() {
    let served = [
        (
            "the same recursion with the property optional",
            strict(json!({"type": "object", "properties": {"next": {"$ref": "#"}}})),
        ),
        (
            "anyOf with null",
            strict(requiring(
                json!({"anyOf": [{"$ref": "#"}, {"type": "null"}]}),
            )),
        ),
        (
            "type [object, null]",
            strict(json!({
                "type": ["object", "null"],
                "properties": {"next": {"$ref": "#"}},
                "required": ["next"]
            })),
        ),
        (
            "minItems 0",
            strict(requiring(
                json!({"type": "array", "minItems": 0, "items": {"$ref": "#"}}),
            )),
        ),
        (
            "prefixItems beside items",
            strict(requiring(json!({
                "type": "array",
                "minItems": 1,
                "prefixItems": [{"type": "string"}],
                "items": {"$ref": "#"}
            }))),
        ),
        (
            // Inside the embedded resource `#/$defs/item` is its own string.
            "an embedded $id",
            strict(with_defs(
                requiring(json!({
                    "$id": "https://example.com/item",
                    "allOf": [{"$ref": "#/$defs/item"}],
                    "$defs": {"item": {"type": "string"}}
                })),
                json!({"item": self_loop("#/$defs/item")}),
            )),
        ),
        (
            "a keyword beside $ref",
            strict(with_defs(
                requiring(json!({
                    "$ref": "#/$defs/leaf",
                    "type": "object",
                    "properties": {"again": {"$ref": "#"}},
                    "required": ["again"]
                })),
                json!({"leaf": {"type": "string"}}),
            )),
        ),
        (
            // OpenAPI's `"nullable": true` admits `null`, so `{"name": null}` is a call.
            "a nullable node",
            strict(with_defs(
                requiring(json!({"$ref": "#/$defs/node"})),
                json!({"node": {
                    "type": "object",
                    "nullable": true,
                    "properties": {"next": {"$ref": "#/$defs/node"}},
                    "required": ["next"]
                }}),
            )),
        ),
        (
            "a nullable allOf of a reference, as zod writes it",
            strict(requiring(
                json!({"allOf": [{"$ref": "#"}], "nullable": true}),
            )),
        ),
        ("strict false", with_tool(K3, Some(false), self_loop("#"))),
        ("strict absent", with_tool(K3, None, self_loop("#"))),
        (
            "another model than K3",
            with_tool("moonshotai/kimi-k2", Some(true), self_loop("#")),
        ),
        (
            "served by design: dependentRequired is not read",
            strict(json!({
                "type": "object",
                "properties": {"kind": {"type": "string"}, "next": {"$ref": "#"}},
                "required": ["kind"],
                "dependentRequired": {"kind": ["next"]}
            })),
        ),
        (
            "served by design: minProperties is not read",
            strict(json!({
                "type": "object",
                "properties": {"next": {"$ref": "#"}},
                "minProperties": 1,
                "additionalProperties": false
            })),
        ),
        (
            "served by design: an id in examples",
            strict(with_defs(
                json!({
                    "type": "object",
                    "properties": {
                        "name": {"$ref": "#/$defs/node"},
                        "sample": {"type": "object", "examples": [{"id": "demo"}]}
                    },
                    "required": ["name"]
                }),
                json!({"node": self_loop("#/$defs/node")}),
            )),
        ),
        (
            "served by design: a nullable root",
            strict(with_defs(
                json!({
                    "type": "object",
                    "nullable": true,
                    "properties": {"name": {"$ref": "#/$defs/node"}},
                    "required": ["name"]
                }),
                json!({"node": self_loop("#/$defs/node")}),
            )),
        ),
    ];
    for (case, request) in served {
        let result = parsed(request).validate();
        assert!(result.is_ok(), "{case}: {result:?}");
    }
}

/// Each definition needs the next. Ending in a loop they are refused; ending
/// in a string they are served, the finite value carried back up the chain.
/// The check reads each once, so 10,000 of them take far less than a second.
#[test]
fn a_chain_of_ten_thousand_definitions_is_judged_in_well_under_a_second() {
    const LENGTH: usize = 10_000;
    let endings = [
        (requiring(json!({"$ref": "#/$defs/d0"})), true),
        (json!({"type": "string"}), false),
    ];
    for (last, endless) in endings {
        let mut defs: Map<String, Value> = (0..LENGTH - 1)
            .map(|i| {
                let next = json!({"$ref": format!("#/$defs/d{}", i + 1)});
                (format!("d{i}"), requiring(next))
            })
            .collect();
        defs.insert(format!("d{}", LENGTH - 1), last);
        let req = parsed(strict(with_defs(
            requiring(json!({"$ref": "#/$defs/d0"})),
            Value::Object(defs),
        )));
        let started = Instant::now();
        let result = req.validate();
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_millis(500), "{elapsed:?}");
        if endless {
            let (field, _) = refusal(&req).unwrap_or_default();
            assert_eq!(field, "tools[0].function.parameters", "{result:?}");
        } else {
            assert!(result.is_ok(), "{result:?}");
        }
    }
}
