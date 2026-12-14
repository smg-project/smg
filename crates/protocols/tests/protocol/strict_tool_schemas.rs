use openai_protocol::chat::ChatCompletionRequest;
use serde_json::{json, Value};
use validator::Validate;

use super::error_codes;

#[expect(clippy::expect_used, reason = "test helper")]
fn strict_tool_request(model: &str, strict: bool, parameters: &Value) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {
            "name": "plan", "strict": strict, "parameters": parameters}}]
    }))
    .expect("request deserializes")
}

fn assert_strict_tool_verdict(parameters: &Value, refusal: bool) {
    let codes = error_codes(&strict_tool_request("kimi-k3", true, parameters));
    let expected: &[&str] = if refusal {
        &["invalid_function_parameters"]
    } else {
        &[]
    };
    assert_eq!(codes.as_slice(), expected, "{parameters}");
}

/// An object whose required property is the object again: no finite value.
fn endless_link() -> Value {
    json!({"type": "object", "properties": {"tail": {"$ref": "#/$defs/Link"}},
           "required": ["tail"]})
}

/// Strict tool schemas no finite value satisfies, each by its shape.
fn endless_schemas() -> [(&'static str, Value); 46] {
    let link = endless_link();
    [
        (
            "a required self cycle behind an optional property",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a required cycle of two objects",
            json!({"type": "object", "properties": {"start": {"$ref": "#/$defs/Even"}},
                   "required": ["start"], "$defs": {
                       "Even": {"type": "object", "properties": {"odd": {"$ref": "#/$defs/Odd"}},
                                "required": ["odd"]},
                       "Odd": {"type": "object", "properties": {"even": {"$ref": "#/$defs/Even"}},
                               "required": ["even"]}}}),
        ),
        (
            "a required cycle through an array of minItems 1",
            json!({"type": "object", "properties": {"tree": {"$ref": "#/$defs/Tree"}},
                   "required": ["tree"], "$defs": {
                       "Tree": {"type": "object", "properties": {"kids": {"$ref": "#/$defs/Kids"}},
                                "required": ["kids"]},
                       "Kids": {"type": "array", "minItems": 1,
                                "items": {"$ref": "#/$defs/Tree"}}}}),
        ),
        (
            "a required self cycle beside a string",
            json!({"type": "object",
                   "properties": {"name": {"type": "string"}, "chain": {"$ref": "#/$defs/Link"}},
                   "required": ["name", "chain"], "$defs": {"Link": link}}),
        ),
        (
            "an object whose one alternative cycles",
            json!({"type": "object", "properties": {"wrap": {"$ref": "#/$defs/Wrap"}},
                   "required": ["wrap"], "$defs": {"Link": link, "Wrap": {
                       "type": "object", "properties": {"note": {"type": "string"}},
                       "anyOf": [{"$ref": "#/$defs/Link"}]}}}),
        ),
        (
            "an object without a type whose one alternative cycles",
            json!({"type": "object", "properties": {"wrap": {"$ref": "#/$defs/Wrap"}},
                   "required": ["wrap"], "$defs": {"Link": link, "Wrap": {
                       "properties": {"note": {"type": "string"}},
                       "anyOf": [{"$ref": "#/$defs/Link"}]}}}),
        ),
        (
            "an array of minItems 1 of a cycle beside an array alternative",
            json!({"type": "object", "properties": {"list": {"$ref": "#/$defs/List"}},
                   "required": ["list"], "$defs": {"Link": link, "List": {
                       "type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Link"},
                       "anyOf": [{"type": "array"}]}}}),
        ),
        (
            "a required self cycle behind additionalProperties written first",
            json!({"type": "object", "additionalProperties": {"type": "string"},
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "required": ["head"],
                   "$defs": {"Link": link}}),
        ),
        (
            "a self cycle an allOf branch requires",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "allOf": [{"required": ["next"]}]}),
        ),
        (
            "a required self cycle an allOf branch gives",
            json!({"type": "object", "required": ["next"],
                   "allOf": [{"properties": {"next": {"$ref": "#"}}}]}),
        ),
        (
            "a required type list of object and array, each kind needing a cycle",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"], "minItems": 1,
                       "properties": {"link": {"$ref": "#/$defs/Link"}},
                       "items": {"$ref": "#/$defs/Link"}}},
                   "required": ["node"], "$defs": {"Link": link}}),
        ),
        (
            "a self cycle split over the allOf branches of a schema with no type",
            json!({"allOf": [{"type": "object", "properties": {"next": {"$ref": "#"}}},
                             {"required": ["next"]}]}),
        ),
        (
            "the same split where the branch names the object type as a list of one",
            json!({"allOf": [{"type": ["object"], "properties": {"next": {"$ref": "#"}}},
                             {"required": ["next"]}]}),
        ),
        (
            "an array whose minItems reaches past its prefix, of items that cycle",
            json!({"type": "object", "properties": {"expr": {"$ref": "#/$defs/Expr"}},
                   "required": ["expr"], "$defs": {"Expr": {
                       "type": "array", "prefixItems": [{"type": "string"}],
                       "items": {"$ref": "#/$defs/Expr"}, "minItems": 2}}}),
        ),
        (
            "an array of minItems 1 whose first prefix entry is the array again",
            json!({"type": "object", "properties": {"expr": {"$ref": "#/$defs/Expr"}},
                   "required": ["expr"], "$defs": {"Expr": {
                       "type": "array", "prefixItems": [{"$ref": "#/$defs/Expr"}],
                       "items": {"$ref": "#/$defs/Expr"}, "minItems": 1}}}),
        ),
        (
            "an optional array whose one prefix entry recurses without end",
            json!({"type": "object", "properties": {"xs": {
                       "type": "array", "prefixItems": [{"$ref": "#/$defs/Link"}]}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a type list of object and array whose array needs its prefix entry",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"], "minItems": 1,
                       "properties": {"link": {"$ref": "#/$defs/Link"}},
                       "prefixItems": [{"$ref": "#/$defs/Link"}]}},
                   "required": ["node"], "$defs": {"Link": link}}),
        ),
        (
            "a type list that an allOf branch narrows to object",
            json!({"type": ["object", "null"], "allOf": [{"type": "object"}],
                   "required": ["next"], "properties": {"next": {"$ref": "#"}}}),
        ),
        (
            "an array whose minItems an allOf branch gives and whose items are the root",
            json!({"type": "object", "properties": {"kids": {
                       "type": "array", "items": {"$ref": "#"}, "allOf": [{"minItems": 1}]}},
                   "required": ["kids"]}),
        ),
        (
            "a required name in an allOf inside an allOf branch",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "allOf": [{"allOf": [{"required": ["next"]}]}]}),
        ),
        (
            "an alternative of one branch that gives the property the schema requires",
            json!({"type": "object", "required": ["next"],
                   "oneOf": [{"properties": {"next": {"$ref": "#"}}}]}),
        ),
        (
            "an alternative that cycles beside one that conflicts with the type",
            json!({"type": "object", "properties": {"wrap": {"$ref": "#/$defs/Wrap"}},
                   "required": ["wrap"], "$defs": {"Link": link, "Wrap": {
                       "type": "object",
                       "anyOf": [{"$ref": "#/$defs/Link"}, {"type": "null"}]}}}),
        ),
        (
            "a reference whose pointer is percent-encoded",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/My%20Link"}},
                   "required": ["head"], "$defs": {"My Link": {
                       "type": "object", "properties": {"tail": {"$ref": "#/$defs/My%20Link"}},
                       "required": ["tail"]}}}),
        ),
        (
            "a property that an allOf branch narrows to object",
            json!({"type": "object", "required": ["next"],
                   "properties": {"next": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}},
                   "allOf": [{"properties": {"next": {"type": "object"}}}]}),
        ),
        (
            "an item that an allOf branch narrows to object",
            json!({"type": "object", "properties": {"kids": {
                       "type": "array", "minItems": 1,
                       "items": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
                       "allOf": [{"items": {"type": "object"}}]}},
                   "required": ["kids"]}),
        ),
        (
            "a minItems written as a float",
            json!({"type": "object", "properties": {"kids": {
                       "type": "array", "minItems": 1.0, "items": {"$ref": "#"}}},
                   "required": ["kids"]}),
        ),
        (
            "an array or an object, where the alternatives that suit each kind cycle",
            json!({"type": "object", "properties": {"x": {
                       "anyOf": [{"$ref": "#"}, {"type": "array"}],
                       "minItems": 1, "items": {"$ref": "#"}}},
                   "required": ["x"]}),
        ),
        (
            "a required self cycle beside a property named $id",
            json!({"type": "object", "required": ["next"],
                   "properties": {"$id": {"type": "string"}, "next": {"$ref": "#"}}}),
        ),
        (
            "an object or an integer, whose alternative is a fractional constant",
            json!({"type": "object", "required": ["next"], "properties": {"next": {
                       "type": ["object", "integer"],
                       "anyOf": [{"$ref": "#"}, {"const": 1.5}]}}}),
        ),
        (
            "an entry that two prefixes and an items describe together",
            json!({"type": "object", "properties": {"xs": {
                       "type": "array", "minItems": 3, "prefixItems": [{}],
                       "items": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/Link"}]},
                       "allOf": [{"prefixItems": [{}, {}, {"type": "object"}]}]}},
                   "required": ["xs"], "$defs": {"Link": link}}),
        ),
        (
            "a property whose two declarations are each endless in the kind the other leaves",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"],
                       "properties": {"link": {"$ref": "#/$defs/Link"}}}},
                   "required": ["node"], "$defs": {"Link": link},
                   "allOf": [{"properties": {"node": {
                       "minItems": 1, "items": {"$ref": "#/$defs/Link"}}}}]}),
        ),
        (
            "an alternative that conflicts with the type beside the one that gives the property",
            json!({"type": "object", "required": ["next"],
                   "oneOf": [{"properties": {"next": {"$ref": "#"}}}, {"type": "null"}]}),
        ),
        (
            "an optional property declared by the only compatible alternative",
            json!({"type": "object", "anyOf": [
                       {"properties": {"head": {"$ref": "#/$defs/Link"}}}, {"type": "null"}],
                   "$defs": {"Link": link}}),
        ),
        (
            "an optional prefix entry declared by the only compatible alternative",
            json!({"type": "array", "oneOf": [
                       {"prefixItems": [{"$ref": "#/$defs/Link"}]}, {"type": "null"}],
                   "$defs": {"Link": link}}),
        ),
        (
            "a null constant excluded by its enum beside a required reference",
            json!({"type": "object", "required": ["next"], "properties": {"next": {
                       "anyOf": [{"$ref": "#"},
                                 {"type": "null", "enum": ["never"], "const": null}]}}}),
        ),
        (
            "an integral enum excluded by a fractional constant beside a required reference",
            json!({"type": "object", "required": ["next"], "properties": {"next": {
                       "oneOf": [{"$ref": "#"}, {"enum": [1], "const": 1.5}]}}}),
        ),
        (
            "a required self cycle beside a reference whose target gives the property",
            json!({"type": "object", "required": ["next"], "$ref": "#/$defs/Next",
                   "$defs": {"Next": {"properties": {"next": {"$ref": "#"}}}}}),
        ),
        (
            "two alternatives that each give the property the schema requires",
            json!({"type": "object", "required": ["next"], "oneOf": [
                {"properties": {"next": {"$ref": "#"}}},
                {"properties": {"next": {"$ref": "#"}, "note": {"type": "string"}}}]}),
        ),
        (
            "alternatives that are references to an endless schema",
            json!({"type": "object", "properties": {"value": {"anyOf": [
                       {"$ref": "#/$defs/Link"},
                       {"$ref": "#/$defs/Link", "description": "again"}]}},
                   "required": ["value"], "$defs": {"Link": link}}),
        ),
        (
            "alternatives that each require a property that leads back",
            json!({"type": "object",
                   "properties": {"left": {"$ref": "#"}, "right": {"$ref": "#"}},
                   "anyOf": [{"required": ["left"]}, {"required": ["right"]}]}),
        ),
        (
            "a required self cycle through an empty reference",
            json!({"$id": "https://example.org/s", "type": "object", "required": ["next"],
                   "properties": {"next": {"$ref": ""}}}),
        ),
        (
            "a required self cycle through the $id of the root",
            json!({"$id": "https://example.org/s", "type": "object", "required": ["next"],
                   "properties": {"next": {"$ref": "https://example.org/s#"}}}),
        ),
        (
            "a reference to a root identifier that ends in an empty fragment",
            json!({"$id": "https://example.org/s#", "type": "object", "required": ["next"],
                   "properties": {"next": {"$ref": "https://example.org/s"}}}),
        ),
        (
            "a reference to a pointer on a root identifier that ends in an empty fragment",
            json!({"$id": "https://example.org/s#", "type": "object", "required": ["next"],
                   "properties": {"next": {"$ref": "https://example.org/s#/$defs/Link"}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a root that is a reference to a definition that requires itself",
            json!({"$ref": "#/$defs/Tree", "$defs": {"Tree": {
                       "type": "object", "required": ["parent"],
                       "properties": {"parent": {"$ref": "#/$defs/Tree"}}}}}),
        ),
        (
            "a required self cycle beside data that names an $id",
            json!({"type": "object", "required": ["next"],
                   "dependentRequired": {"$id": ["next"]}, "x-note": {"$id": "urn:note"},
                   "properties": {"next": {"$ref": "#"}}}),
        ),
    ]
}

#[test]
fn k3_refuses_a_strict_tool_schema_no_finite_value_satisfies() {
    let served: Vec<&str> = endless_schemas()
        .iter()
        .filter(|(_, parameters)| {
            error_codes(&strict_tool_request("kimi-k3", true, parameters))
                != ["invalid_function_parameters"]
        })
        .map(|(shape, _)| *shape)
        .collect();
    assert!(
        served.is_empty(),
        "served though no finite value satisfies them: {served:?}"
    );
    let [(_, parameters), ..] = endless_schemas();
    let refusal = strict_tool_request("kimi-k3", true, &parameters).validate();
    let message = refusal.err().map(|errors| errors.to_string());
    assert!(
        message
            .as_deref()
            .is_some_and(|message| message.contains("tools[0].function.parameters")),
        "{message:?}"
    );
}

#[test]
fn k3_serves_strict_tool_schemas_whose_recursion_ends() {
    let link = endless_link();
    let finite = [
        (
            "an optional self reference",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Node"}},
                   "$defs": {"Node": {"type": "object",
                                      "properties": {"tail": {"$ref": "#/$defs/Node"}}}}}),
        ),
        (
            "a required array of the root that may be empty",
            json!({"type": "object",
                   "properties": {"kids": {"type": "array", "items": {"$ref": "#"}}},
                   "required": ["kids"]}),
        ),
        (
            "a required cycle through an array that may be empty",
            json!({"type": "object", "properties": {"tree": {"$ref": "#/$defs/Tree"}},
                   "required": ["tree"], "$defs": {
                       "Tree": {"type": "object", "properties": {"kids": {"$ref": "#/$defs/Kids"}},
                                "required": ["kids"]},
                       "Kids": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}}),
        ),
        (
            "an optional self reference of an object without a type",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Node"}},
                   "required": ["head"], "$defs": {"Node": {
                       "properties": {"tail": {"$ref": "#/$defs/Node"}}}}}),
        ),
        (
            "an array without a type of itself that may be empty",
            json!({"type": "object", "properties": {"nest": {"$ref": "#/$defs/Nest"}},
                   "required": ["nest"], "$defs": {"Nest": {"items": {"$ref": "#/$defs/Nest"}}}}),
        ),
        (
            "an alternative that ends beside one that cycles",
            json!({"type": "object", "properties": {"wrap": {"$ref": "#/$defs/Wrap"}},
                   "required": ["wrap"], "$defs": {"Link": link, "Wrap": {
                       "type": "object", "properties": {"note": {"type": "string"}},
                       "anyOf": [{"$ref": "#/$defs/Link"}, {"required": ["note"]}]}}}),
        ),
        (
            "an alternative and a reference to the same string",
            json!({"type": "object", "properties": {"word": {"$ref": "#/$defs/Word"}},
                   "required": ["word"], "$defs": {
                       "Text": {"type": "string"},
                       "Word": {"anyOf": [{"$ref": "#/$defs/Text"}], "$ref": "#/$defs/Text"}}}),
        ),
        (
            "alternatives that conflict with the type, which is not judged",
            json!({"type": "object", "properties": {"value": {
                "type": "string", "anyOf": [{"type": "integer"}, {"type": "boolean"}]}}}),
        ),
        (
            "a type list whose object holds an endless property, where null may stand",
            json!({"type": "object", "properties": {"node": {"type": ["object", "null"],
                   "properties": {"link": {"$ref": "#/$defs/Link"}}}},
                   "$defs": {"Link": link}}),
        ),
        (
            "the same choice written as anyOf",
            json!({"type": "object", "properties": {"node": {"anyOf": [
                       {"type": "object", "properties": {"link": {"$ref": "#/$defs/Link"}}},
                       {"type": "null"}]}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a cycle split over allOf branches none of which names the object type",
            json!({"type": "object", "properties": {
                       "maybe": {"allOf": [
                           {"type": ["object", "null"],
                            "properties": {"next": {"$ref": "#/properties/maybe"}}},
                           {"required": ["next"]}]},
                       "loose": {"allOf": [
                           {"properties": {"next": {"$ref": "#/properties/loose"}}},
                           {"required": ["next"]}]}}}),
        ),
        (
            "a self cycle split over allOf branches whose type list also names null",
            json!({"allOf": [{"type": ["object", "null"], "properties": {"next": {"$ref": "#"}}},
                             {"required": ["next"]}]}),
        ),
        (
            "a required type list of object and array whose array may be empty",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"],
                       "properties": {"link": {"$ref": "#/$defs/Link"}},
                       "items": {"$ref": "#/$defs/Link"}}},
                   "required": ["node"], "$defs": {"Link": link}}),
        ),
        (
            "an array whose prefix reaches its minItems, of items that cycle",
            json!({"type": "object", "properties": {"expr": {"$ref": "#/$defs/Expr"}},
                   "required": ["expr"], "$defs": {"Expr": {
                       "type": "array", "prefixItems": [{"type": "string"}],
                       "items": {"$ref": "#/$defs/Expr"}, "minItems": 1}}}),
        ),
        (
            "an array of minItems 1 of itself first, where an allOf branch allows null",
            json!({"type": "object", "properties": {"node": {
                       "minItems": 1, "prefixItems": [{"$ref": "#/properties/node"}],
                       "allOf": [{"type": ["array", "null"]}]}},
                   "required": ["node"]}),
        ),
        (
            "the same through items, where the $ref target allows null",
            json!({"type": "object", "properties": {"node": {
                       "minItems": 1, "items": {"$ref": "#/properties/node"},
                       "$ref": "#/$defs/Maybe"}},
                   "required": ["node"], "$defs": {"Maybe": {"type": ["array", "null"]}}}),
        ),
        (
            "a required self cycle of an object, where an allOf branch allows null",
            json!({"type": "object", "properties": {"node": {
                       "properties": {"next": {"$ref": "#/properties/node"}}, "required": ["next"],
                       "allOf": [{"type": ["object", "null"]}]}},
                   "required": ["node"]}),
        ),
        (
            "a required self cycle in an allOf branch that has no type, beside one that allows null",
            json!({"type": "object", "properties": {"node": {"allOf": [
                       {"type": ["object", "null"]},
                       {"properties": {"next": {"$ref": "#/properties/node"}},
                        "required": ["next"]}]}},
                   "required": ["node"]}),
        ),
        (
            "a required self cycle beside an anyOf that allows null",
            json!({"type": "object", "properties": {"node": {
                       "properties": {"next": {"$ref": "#/properties/node"}}, "required": ["next"],
                       "anyOf": [{"type": "object"}, {"type": "null"}]}},
                   "required": ["node"]}),
        ),
        (
            "the same beside a oneOf of a null constant",
            json!({"type": "object", "properties": {"node": {
                       "properties": {"next": {"$ref": "#/properties/node"}}, "required": ["next"],
                       "oneOf": [{"type": "object"}, {"const": null}]}},
                   "required": ["node"]}),
        ),
        (
            "alternatives that cycle beside a type list that allows null",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "null"], "anyOf": [
                           {"properties": {"next": {"$ref": "#/properties/node"}},
                            "required": ["next"]},
                           {"properties": {"last": {"$ref": "#/properties/node"}},
                            "required": ["last"]}]}},
                   "required": ["node"]}),
        ),
        (
            "the same through two references, where the target allows null",
            json!({"type": "object", "properties": {"node": {
                       "minItems": 1, "items": {"$ref": "#/properties/node"},
                       "$ref": "#/$defs/Maybe"}},
                   "required": ["node"], "$defs": {
                       "Maybe": {"$ref": "#/$defs/Nullable"},
                       "Nullable": {"type": ["array", "null"]}}}),
        ),
        (
            "a required self cycle beside an untyped alternative and one that allows null",
            json!({"type": "object", "properties": {"node": {
                       "properties": {"next": {"$ref": "#/properties/node"}}, "required": ["next"],
                       "anyOf": [{"required": ["tag"]}, {"type": "null"}]}},
                   "required": ["node"]}),
        ),
        (
            "an untyped array of itself, named by an allOf of an object",
            json!({"type": "object", "allOf": [{"$ref": "#/$defs/Tail"}],
                   "$defs": {"Tail": {"minItems": 1, "items": {"$ref": "#"}}}}),
        ),
        (
            "a type list that allows null, given as the only branch of an allOf",
            json!({"allOf": [{"type": ["object", "null"], "required": ["next"],
                              "properties": {"next": {"$ref": "#"}}}]}),
        ),
        (
            "an item that an allOf branch gives a prefix entry that items of another part cover",
            json!({"type": "object", "properties": {"xs": {
                       "type": "array", "minItems": 2, "items": {"type": "object"},
                       "allOf": [{"prefixItems": [
                           {}, {"minItems": 1, "items": {"$ref": "#"}}]}]}},
                   "required": ["xs"]}),
        ),
        (
            "a reference inside a schema with an $id of its own",
            json!({"type": "object", "properties": {"value": {
                       "$id": "https://example.org/s", "type": "object",
                       "required": ["value", "copy"],
                       "properties": {"value": {"type": "integer"},
                                      "copy": {"$ref": "#/properties/value"}}}},
                   "required": ["value"]}),
        ),
        (
            "an object without a type that requires itself, which null satisfies",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "required": ["head"], "$defs": {"Link": {
                       "properties": {"tail": {"$ref": "#/$defs/Link"}}, "required": ["tail"]}}}),
        ),
        (
            "an array without a type of minItems 1 of itself, which null satisfies",
            json!({"type": "object", "properties": {"nest": {"$ref": "#/$defs/Nest"}},
                   "required": ["nest"], "$defs": {"Nest": {
                       "minItems": 1, "items": {"$ref": "#/$defs/Nest"}}}}),
        ),
        (
            "an array without a type whose prefix entry recurses, which null satisfies",
            json!({"type": "object", "properties": {"xs": {
                       "prefixItems": [{"$ref": "#/$defs/Link"}]}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a property whose two declarations meet in an array that may be empty",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"],
                       "properties": {"link": {"$ref": "#/$defs/Link"}}}},
                   "required": ["node"], "$defs": {"Link": link},
                   "allOf": [{"properties": {"node": {"items": {"$ref": "#/$defs/Link"}}}}]}),
        ),
        (
            "an alternative that conflicts with the type, where the one left requires nothing",
            json!({"type": "object",
                   "oneOf": [{"properties": {"next": {"$ref": "#"}}}, {"type": "null"}]}),
        ),
        (
            "two compatible alternatives, one with an optional endless property",
            json!({"type": "object", "anyOf": [
                       {"properties": {"head": {"$ref": "#/$defs/Link"}}}, {}],
                   "$defs": {"Link": link}}),
        ),
        (
            "a null constant included in its enum can terminate recursion",
            json!({"type": "object", "required": ["next"], "properties": {"next": {
                       "anyOf": [{"$ref": "#"},
                                 {"type": "null", "enum": ["value", null], "const": null}]}}}),
        ),
        (
            "an entry that two prefixes and an items describe together, where null may stand",
            json!({"type": "object", "properties": {"xs": {
                       "type": "array", "minItems": 3, "prefixItems": [{}],
                       "items": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/Link"}]},
                       "allOf": [{"prefixItems": [{}, {}, {}]}]}},
                   "required": ["xs"], "$defs": {"Link": link}}),
        ),
        (
            "a reference whose target gives the property, which the schema does not require",
            json!({"type": "object", "$ref": "#/$defs/Next",
                   "$defs": {"Next": {"properties": {"next": {"$ref": "#"}}}}}),
        ),
        (
            "two alternatives, one of which gives the required property a string",
            json!({"type": "object", "required": ["next"], "oneOf": [
                {"properties": {"next": {"$ref": "#"}}},
                {"properties": {"next": {"type": "string"}}}]}),
        ),
        (
            "alternatives that are references to an object and to a string",
            json!({"type": "object", "properties": {"value": {"anyOf": [
                       {"$ref": "#/$defs/Shape"}, {"$ref": "#/$defs/Word"}]}},
                   "required": ["value"], "$defs": {
                       "Shape": {"type": "object", "properties": {"side": {"type": "number"}}},
                       "Word": {"type": "string"}}}),
        ),
        (
            "alternatives that require a property that leads back, beside one that requires none",
            json!({"type": "object",
                   "properties": {"left": {"$ref": "#"}, "right": {"$ref": "#"}},
                   "anyOf": [{"required": ["left"]}, {"required": ["right"]}, {}]}),
        ),
        (
            "a root that is a reference to a definition whose children may be empty",
            json!({"$ref": "#/$defs/Tree", "$defs": {"Tree": {
                       "type": "object", "required": ["children"],
                       "properties": {"children": {
                           "type": "array", "items": {"$ref": "#/$defs/Tree"}}}}}}),
        ),
    ];
    let refused: Vec<&str> = finite
        .iter()
        .filter(|(_, parameters)| {
            !error_codes(&strict_tool_request("kimi-k3", true, parameters)).is_empty()
        })
        .map(|(shape, _)| *shape)
        .collect();
    assert!(
        refused.is_empty(),
        "refused though a finite value satisfies them: {refused:?}"
    );
}

#[test]
fn strict_tool_ref_siblings_follow_the_declared_dialect() {
    for (dialect, refusal) in [
        ("http://json-schema.org/draft-07/schema#", false),
        ("https://json-schema.org/draft-06/schema", false),
        ("http://json-schema.org/draft-04/schema#", false),
        ("https://json-schema.org/draft/2019-09/schema", true),
        ("https://json-schema.org/draft/2020-12/schema", true),
    ] {
        let reference = json!({"$ref": "#", "required": ["next"]});
        for property in [&reference, &json!({"allOf": [reference]})] {
            let parameters = json!({
                "$schema": dialect, "type": "object", "properties": {"next": property}
            });
            assert_strict_tool_verdict(&parameters, refusal);
        }
    }
}

#[test]
fn strict_tool_array_positions_follow_the_declared_dialect() {
    for (dialect, prefix, tail) in [
        (
            "http://json-schema.org/draft-04/schema#",
            "items",
            "additionalItems",
        ),
        (
            "http://json-schema.org/draft-07/schema#",
            "items",
            "additionalItems",
        ),
        (
            "https://json-schema.org/draft/2019-09/schema",
            "items",
            "additionalItems",
        ),
        (
            "https://json-schema.org/draft/2020-12/schema",
            "prefixItems",
            "items",
        ),
    ] {
        for (min, first, refusal) in [
            (1, json!({"$ref": "#"}), true),
            (1, json!({"type": "string"}), false),
            (2, json!({"type": "string"}), true),
        ] {
            let schema = json!({"$schema": dialect, "type": "array", "minItems": min,
                                (prefix): [first], (tail): {"$ref": "#"}});
            assert_strict_tool_verdict(&schema, refusal);
        }
        let ignored = if prefix == "items" {
            "prefixItems"
        } else {
            "additionalItems"
        };
        let schema = json!({"$schema": dialect, "type": "array", "minItems": 1,
                            (ignored): [{"$ref": "#"}]});
        assert_strict_tool_verdict(&schema, false);
    }
}

#[test]
fn strict_tool_references_use_the_document_resource_and_anchor() {
    for (dialect, id) in [
        ("http://json-schema.org/draft-04/schema#", "id"),
        ("http://json-schema.org/draft-07/schema#", "$id"),
        ("https://json-schema.org/draft/2020-12/schema", "$id"),
    ] {
        let uri = "https://example.org/tool";
        let root = json!({"$schema": dialect, (id): uri, "type": "object",
                          "required": ["next"], "properties": {"next": {"$ref": uri}}});
        assert_strict_tool_verdict(&root, true);
        let nested = json!({"$schema": dialect, "type": "object", "properties": {"value": {
            (id): uri, "type": "object", "required": ["value", "copy"],
            "properties": {"value": {"type": "integer"},
                           "copy": {"$ref": "#/properties/value"}}}},
            "required": ["value"]});
        assert_strict_tool_verdict(&nested, false);
    }
    for reference in ["#Node", "#%4Eode", "https://example.org/tool#Node"] {
        let schema = json!({
            "$id": "https://example.org/tool", "type": "object",
            "required": ["head"], "properties": {"head": {"$ref": reference}},
            "$defs": {"Link": {"$anchor": "Node", "type": "object", "required": ["next"],
                               "properties": {"next": {"$ref": reference}}}}
        });
        assert_strict_tool_verdict(&schema, true);
    }
}

#[test]
fn strict_tool_alternatives_need_a_possible_terminating_value() {
    for (key, branch_a, branch_b, refusal) in [
        (
            "anyOf",
            json!({"type": ["object", "null"]}),
            json!({"const": null}),
            false,
        ),
        (
            "oneOf",
            json!({"type": ["object", "null"]}),
            json!({"const": null}),
            true,
        ),
        (
            "oneOf",
            json!({"type": "object"}),
            json!({"const": null}),
            false,
        ),
        (
            "oneOf",
            json!({"type": ["object", "boolean"]}),
            json!({"const": true}),
            false,
        ),
        (
            "oneOf",
            json!({"type": ["object", "boolean"]}),
            json!({"enum": [true, false]}),
            true,
        ),
        (
            "oneOf",
            json!({"type": ["object", "string"]}),
            json!({"type": "string"}),
            true,
        ),
        (
            "oneOf",
            json!({"type": ["object", "string"]}),
            json!({"const": "end"}),
            false,
        ),
        (
            "oneOf",
            json!({"type": ["object", "null"], "not": {"type": "null"}}),
            json!({"const": null}),
            false,
        ),
    ] {
        let schema = json!({"type": "object", "required": ["next"], "properties": {"next": {
            "required": ["next"], "properties": {"next": {"$ref": "#"}},
            (key): [branch_a, branch_b]
        }}});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (key, type_, refusal) in [
        ("anyOf", json!("object"), true),
        ("oneOf", json!("object"), true),
        ("anyOf", json!(["object", "null"]), false),
    ] {
        let schema = json!({
            "type": "object", "required": ["next"], "properties": {"next": {"type": type_}},
            (key): [{"properties": {"next": {"$ref": "#"}}},
                    {"properties": {"next": {"type": "null"}}}]
        });
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (required, refusal) in [("object", true), ("null", false)] {
        let schema = json!({
            "type": "object", "required": ["tag"], "properties": {"tag": {"type": required}},
            "anyOf": [
                {"properties": {"next": {"$ref": "#/$defs/Link"}}},
                {"properties": {"tag": {"type": "null"}}}
            ],
            "$defs": {"Link": endless_link()}
        });
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn only_a_strict_tool_of_k3_has_its_schema_judged_for_recursion() {
    for (shape, parameters) in endless_schemas() {
        let loose = error_codes(&strict_tool_request("kimi-k3", false, &parameters));
        assert!(loose.is_empty(), "{shape}, not strict: {loose:?}");
        for model in ["kimi-k2.5", "moonshot-v1-8k"] {
            let codes = error_codes(&strict_tool_request(model, true, &parameters));
            assert!(codes.is_empty(), "{shape} on {model}: {codes:?}");
        }
    }
}

#[test]
fn k3_judges_the_strict_tools_of_system_and_developer_messages_alike() {
    let [(_, parameters), ..] = endless_schemas();
    for role in ["system", "developer"] {
        let request = serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "kimi-k3",
            "messages": [
                {"role": role, "content": "", "tools": [{"type": "function", "function": {
                    "name": "plan", "strict": true, "parameters": parameters}}]},
                {"role": "user", "content": "hi"}
            ]
        }));
        let message = request
            .ok()
            .and_then(|request| request.validate().err())
            .map(|errors| errors.to_string());
        assert!(
            message.as_deref().is_some_and(|message| {
                message.contains("messages[0].tools[0].function.parameters")
            }),
            "{role}: {message:?}"
        );
    }
}
