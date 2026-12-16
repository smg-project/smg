use openai_protocol::chat::ChatCompletionRequest;
use serde_json::{json, Value};
use validator::Validate;

use super::{declaring, error_codes, named, normalized_request};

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

fn assert_strict_tool_field(request: &ChatCompletionRequest, field: &str) {
    let result = request.validate();
    assert!(
        result.as_ref().is_err_and(|errors| {
            errors
                .field_errors()
                .values()
                .flat_map(|list| list.iter())
                .any(|error| {
                    error.code == "invalid_function_parameters"
                        && error.params.get("field").and_then(Value::as_str) == Some(field)
                        && error
                            .message
                            .as_deref()
                            .is_some_and(|message| message.contains(field))
                })
        }),
        "expected invalid_function_parameters at {field}, got {result:?}"
    );
}

/// An object whose required property is the object again: no finite value.
fn endless_link() -> Value {
    json!({"type": "object", "properties": {"tail": {"$ref": "#/$defs/Link"}},
           "required": ["tail"]})
}

/// Strict tool schemas no finite value satisfies, each by its shape.
fn endless_schemas() -> [(&'static str, Value); 56] {
    let link = endless_link();
    [
        (
            "a required self cycle behind an optional property",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "$defs": {"Link": link}}),
        ),
        (
            "the same optional property beside a chain of names that fills the size",
            json!({"type": "object", "maxProperties": 3,
                   "properties": {"head": {"$ref": "#/$defs/Link"}, "a": {}, "b": {}, "c": {}},
                   "dependentRequired": {"a": ["b"], "b": ["c"]}, "$defs": {"Link": link}}),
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
            "one of seventeen size caps leaves only sixteen recursive names",
            json!({"type": "object", "additionalProperties": {"$ref": "#"},
                   "oneOf": (0..=16).map(|cap| json!({"maxProperties": cap}))
                       .collect::<Vec<_>>()}),
        ),
        (
            "an optional array's second prefix entry that every branch holds recurses",
            json!({"type": "object", "properties": {"xs": {
                       "type": "array", "prefixItems": [{}, {"$ref": "#/$defs/Link"}],
                       "anyOf": [{}, {}]}},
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
        (
            "a required self cycle beside a required choice of a hundred constants",
            json!({"type": "object", "required": ["next", "code"], "properties": {
                       "next": {"$ref": "#"},
                       "code": {"anyOf": (0..100)
                           .map(|at| json!({"const": format!("c{at}")}))
                           .collect::<Vec<_>>()}}}),
        ),
        (
            "a oneOf that leaves only an object and an array, each of which recurses",
            json!({"oneOf": [true, {"type": ["string", "number", "boolean", "null"]}],
                   "required": ["next"], "properties": {"next": {"$ref": "#"}},
                   "minItems": 1, "items": {"$ref": "#"}}),
        ),
        (
            "a oneOf whose looser size bounds leave a name that needs the empty object",
            json!({"type": "object", "minProperties": 3, "properties": {"next": {"$ref": "#"}},
                   "dependentSchemas": {"x": {"$ref": "#/oneOf/0"}},
                   "oneOf": [{"const": {}}, {"maxProperties": 1}, {"maxProperties": 2},
                             {"required": ["x"]}, {"required": ["next"]}]}),
        ),
        (
            "tied size bounds, the empty object first, beside a name that needs it",
            empty_beside_tied_caps([0, 1, 2]),
        ),
        (
            "tied size bounds, the empty object last, beside a name that needs it",
            empty_beside_tied_caps([1, 2, 0]),
        ),
        (
            "a oneOf whose tightest size caps tie, beside a recursive branch",
            json!({"type": "object", "minProperties": 2, "properties": {"next": {"$ref": "#"}},
                   "oneOf": [{"maxProperties": 1}, {"maxProperties": 2}, {"maxProperties": 3},
                             {"not": {"minProperties": 4}}, {"required": ["next"]}]}),
        ),
        (
            "a oneOf whose tightest size floors tie, beside a recursive branch",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "oneOf": [{"minProperties": 5}, {"minProperties": 4}, {"minProperties": 3},
                             {"not": {"maxProperties": 2}}, {"required": ["next"]}]}),
        ),
    ]
}

/// Three `oneOf` members that each admit only the empty object, in the given order.
fn empty_beside_tied_caps(order: [usize; 3]) -> Value {
    let caps = [
        json!({"$ref": "#/$defs/Empty"}),
        json!({"maxProperties": 0}),
        json!({"additionalProperties": false}),
    ];
    let mut one_of: Vec<_> = order.iter().map(|&at| caps[at].clone()).collect();
    one_of.extend([json!({"required": ["x"]}), json!({"required": ["next"]})]);
    json!({"type": "object", "minProperties": 3, "properties": {"next": {"$ref": "#"}},
           "dependentSchemas": {"x": {"$ref": "#/$defs/Empty"}},
           "$defs": {"Empty": {"const": {}}}, "oneOf": one_of})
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
    let request = strict_tool_request("kimi-k3", true, &parameters);
    assert_strict_tool_field(&request, "tools[0].function.parameters");
}

#[test]
fn k3_serves_strict_tool_schemas_whose_recursion_ends() {
    let link = endless_link();
    let mut names: serde_json::Map<String, Value> = (0..8)
        .flat_map(|i| [format!("a{i}"), format!("b{i}")])
        .map(|name| (name, json!({"type": "string"})))
        .collect();
    names.insert("meta".to_owned(), json!({"$ref": "#/$defs/Meta"}));
    let either_name: Vec<_> = (0..8)
        .map(|i| json!({"anyOf": [{"required": [format!("a{i}")]}, {"required": [format!("b{i}")]}]}))
        .collect();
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
        (
            "choice lists beside a reference that closes no cycle",
            json!({"type": "object", "properties": names, "allOf": either_name,
                   "$defs": {"Meta": {"type": "object", "properties": {"note": {"type": "string"}}}}}),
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
fn strict_tool_a_keyword_its_dialect_lacks_bounds_no_size() {
    let held = json!({"type": "array", "not": {"maxItems": 0}, "items": {"$ref": "#"},
                      "allOf": [{"const": []}]});
    let missed = json!({"type": "array", "items": {"$ref": "#"}, "not": {"const": []}});
    for (draft, held_refused, missed_refused) in [
        ("draft-04", true, false),
        ("draft-07", false, true),
        ("draft/2020-12", false, true),
    ] {
        for (mut schema, refusal) in [
            (held.clone(), held_refused),
            (missed.clone(), missed_refused),
        ] {
            schema["$schema"] = json!(format!("https://json-schema.org/{draft}/schema"));
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
}

#[test]
fn strict_tool_required_names_use_each_parts_property_rules() {
    let recursive = json!({"$ref": "#"});
    for (part, refusal) in [
        (json!({"additionalProperties": recursive}), true),
        (json!({"additionalProperties": {"type": "string"}}), false),
        (
            json!({"properties": {"next": {}}, "additionalProperties": recursive}),
            false,
        ),
        (
            json!({"properties": {"other": {}}, "additionalProperties": recursive}),
            true,
        ),
        (
            json!({"patternProperties": {"^next$": {}}, "additionalProperties": recursive}),
            false,
        ),
        (
            json!({"patternProperties": {"ext": {}}, "additionalProperties": recursive}),
            false,
        ),
        (
            json!({"patternProperties": {"^other": {}}, "additionalProperties": recursive}),
            true,
        ),
        (
            json!({"patternProperties": {"^n[a-z]+$": {}}, "additionalProperties": recursive}),
            false,
        ),
        (
            json!({"properties": {"next": {}}, "patternProperties": {"^n": recursive}}),
            true,
        ),
        (
            json!({"properties": {"next": {}}, "allOf": [{"additionalProperties": recursive}]}),
            true,
        ),
        (
            json!({"properties": {"next": {"type": "object"}},
                   "allOf": [{"additionalProperties": {"anyOf": [recursive, {"type": "null"}]}}]}),
            true,
        ),
    ] {
        for mut schema in [
            part.clone(),
            json!({"allOf": [part]}),
            json!({
                "$ref": "#/$defs/Node", "$defs": {"Node": part}
            }),
        ] {
            schema["type"] = json!("object");
            schema["required"] = json!(["next"]);
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
    for schema in [
        json!({"type": "object", "additionalProperties": recursive}),
        json!({"type": ["object", "null"], "required": ["next"], "additionalProperties": recursive}),
    ] {
        assert_strict_tool_verdict(&schema, false);
    }
}

#[test]
fn strict_tool_required_names_follow_active_dependencies_to_closure() {
    for (dialect, keyword) in [
        ("http://json-schema.org/draft-04/schema#", "dependencies"),
        ("http://json-schema.org/draft-06/schema#", "dependencies"),
        ("http://json-schema.org/draft-07/schema#", "dependencies"),
        (
            "https://json-schema.org/draft/2019-09/schema",
            "dependentRequired",
        ),
        (
            "https://json-schema.org/draft/2020-12/schema",
            "dependentRequired",
        ),
    ] {
        let ignored = if keyword == "dependencies" {
            "dependentRequired"
        } else {
            "dependencies"
        };
        for (part, refusal) in [
            (json!({(keyword): {"tag": ["next"]}}), true),
            (json!({(keyword): {"next": ["tag"]}}), false),
            (json!({(keyword): {"other": ["next"]}}), false),
            (json!({(ignored): {"tag": ["next"]}}), false),
            (json!({(keyword): {"tag": ["via"], "via": ["tag"]}}), false),
            (
                json!({(keyword): {"via": ["tag", "next"], "tag": ["via"]}}),
                true,
            ),
            (
                json!({"allOf": [{(keyword): {"via": ["next"]}},
                              {(keyword): {"tag": ["via"]}}]}),
                true,
            ),
            (
                json!({"allOf": [{(keyword): {"tag": ["via"]}},
                              {(keyword): {"tag": ["next"]}}]}),
                true,
            ),
        ] {
            for mut schema in [
                part.clone(),
                json!({"allOf": [{"$ref": "#/definitions/Rule"}],
                                                     "definitions": {"Rule": part}}),
            ] {
                schema["$schema"] = json!(dialect);
                schema["type"] = json!("object");
                schema["required"] = json!(["tag"]);
                schema["properties"] = json!({"next": {"$ref": "#"}});
                assert_strict_tool_verdict(&schema, refusal);
                schema["type"] = json!(["object", "null"]);
                assert_strict_tool_verdict(&schema, false);
            }
        }
    }
    for (trigger, refusal) in [
        (json!({"required": ["tag"]}), true),
        (
            json!({"anyOf": [{"required": ["tag"]}, {"required": ["alt"]}]}),
            false,
        ),
        (
            json!({"anyOf": [{"required": ["tag"]}, {"type": "array"}]}),
            true,
        ),
    ] {
        let schema = json!({"type": "object", "allOf": [trigger],
            "dependentRequired": {"tag": ["next"]}, "patternProperties": {"^n": {"$ref": "#"}}});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (value, refusal) in [(json!({"tag": 1}), true), (json!({"other": 1}), false)] {
        let schema = json!({"type": "object", "required": ["next"], "properties": {"next": {
            "anyOf": [{"$ref": "#"}, {"const": value, "dependentRequired": {"tag": ["x"]}}]
        }}});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (dependencies, minimum, refusal) in [
        (json!({"tag": ["next"]}), 0, false),
        (json!({"tag": ["next"]}), 1, false),
        (json!({"tag": ["next"]}), 2, true),
        (json!({"tag": ["via"], "via": ["next"]}), 1, true),
        (json!({"tag": ["via"], "via": ["tag"]}), 2, false),
        (json!({"tag": ["via"], "via": ["tag", "next"]}), 1, true),
    ] {
        for declaration in [
            json!({"properties": {"next": {"$ref": "#"}}}),
            json!({"patternProperties": {"^next$": {"$ref": "#"}}}),
        ] {
            let mut schema = declaration;
            schema["type"] = json!("object");
            schema["minProperties"] = json!(minimum);
            schema["properties"]["tag"] = json!({});
            schema["properties"]["via"] = json!({});
            schema["additionalProperties"] = json!(false);
            schema["allOf"] = json!([{"dependentRequired": dependencies}]);
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
}

#[test]
fn strict_tool_optional_properties_follow_the_same_rules_as_required_ones() {
    let link = json!({"$ref": "#/$defs/Link"});
    for (rules, refusal) in [
        (json!({"patternProperties": {"^head$": link}}), true),
        (json!({"patternProperties": {"^tail$": link}}), false),
        (json!({"allOf": [{"additionalProperties": link}]}), true),
        (json!({"additionalProperties": link}), false),
        (
            json!({"allOf": [{"patternProperties": {"head": {}}, "additionalProperties": link}]}),
            false,
        ),
        (
            json!({"patternProperties": {"^h": {"anyOf": [link, {"type": "null"}]},
                                        "d$": {"type": "object"}}}),
            true,
        ),
        (
            json!({"patternProperties": {"^h": link, "d$": {"type": "null"}}}),
            false,
        ),
    ] {
        for required in [json!([]), json!(["head"])] {
            let mut schema = rules.clone();
            schema["type"] = json!("object");
            schema["properties"] = json!({"head": {}});
            schema["required"] = required;
            schema["$defs"] = json!({"Link": endless_link()});
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
}

#[test]
fn strict_tool_object_size_counts_distinct_eligible_names() {
    let recursive = json!({"$ref": "#"});
    for (fields, min, refusal) in [
        (json!({}), 0, false),
        (json!({}), 1, true),
        (json!({}), u64::MAX, true),
        (json!({"properties": {"end": {}}}), 1, false),
        (json!({"properties": {"end": {}}}), 2, true),
        (json!({"patternProperties": {"^end$": {}}}), 1, false),
        (json!({"patternProperties": {"^end$": {}}}), 2, true),
        (json!({"patternProperties": {"^end": {}}}), 2, false),
        (json!({"patternProperties": {"": recursive}}), 1, true),
        (
            json!({"patternProperties": {"^end$": {}},
                   "allOf": [{"additionalProperties": recursive}]}),
            1,
            true,
        ),
        (
            json!({"patternProperties": {"^end": {}},
                   "allOf": [{"additionalProperties": recursive}]}),
            1,
            true,
        ),
        (
            json!({"properties": {"end": {}}, "required": ["end", "end"],
                   "allOf": [{"properties": {"end": {}}}]}),
            2,
            true,
        ),
        (json!({"properties": {"end": {}, "never": false}}), 2, true),
        (
            json!({"properties": {"end": {}}, "allOf": [{"additionalProperties": recursive}]}),
            1,
            true,
        ),
    ] {
        let mut part = fields;
        part["additionalProperties"] = recursive.clone();
        for mut schema in [part.clone(), json!({"allOf": [part]})] {
            schema["type"] = json!("object");
            schema["minProperties"] = json!(min);
            assert_strict_tool_verdict(&schema, refusal);
            schema["type"] = json!(["object", "null"]);
            assert_strict_tool_verdict(&schema, false);
        }
    }
    for (min, refusal) in [(1, false), (2, true)] {
        let schema = json!({"type": "object", "minProperties": min, "additionalProperties": false,
                            "properties": {"end": {}, "next": recursive}});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_names_that_require_each_other_fit_the_size_limits_together() {
    let recursive = json!({"$ref": "#"});
    let pairs = json!({"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]});
    let chains = json!({"a": ["b"], "c": ["d"]});
    for (dependencies, minimum, maximum, additional, refusal) in [
        (&pairs, 3, 3, &recursive, true),
        (&pairs, 3, 4, &recursive, false),
        (&pairs, 2, 2, &recursive, false),
        (&pairs, 3, 3, &json!({}), false),
        (&chains, 3, 3, &recursive, false),
    ] {
        let schema = json!({"type": "object", "minProperties": minimum,
            "maxProperties": maximum, "properties": {"a": {}, "b": {}, "c": {}, "d": {}},
            "dependentRequired": dependencies, "additionalProperties": additional});
        assert_strict_tool_verdict(&schema, refusal);
    }
    // A name no value can hold joins no group, also from a branch read in the object's place.
    let impossible = json!({"properties": {"e": false}});
    for part in [impossible.clone(), json!({"anyOf": [impossible, false]})] {
        let schema = json!({"type": "object", "minProperties": 3, "maxProperties": 3,
            "properties": {"a": {}, "b": {}, "c": {}, "d": {}}, "dependentRequired": pairs,
            "additionalProperties": recursive, "allOf": [part]});
        assert_strict_tool_verdict(&schema, true);
    }
    // A count only a recursive name reaches needs that name.
    let more_pairs = json!({"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"], "e": ["f"],
                            "f": ["e"]});
    for (maximum, refusal) in [(3, true), (4, false)] {
        let schema = json!({"type": "object", "minProperties": 3, "maxProperties": maximum,
            "properties": {"a": {}, "b": {}, "c": {}, "d": {}, "e": false, "f": false,
                           "next": recursive},
            "dependentRequired": more_pairs, "additionalProperties": false});
        assert_strict_tool_verdict(&schema, refusal);
    }
    // A count past the largest sum of pairs needs a single name, any of them.
    for (single, refusal) in [(&recursive, true), (&json!({}), false)] {
        let schema = json!({"type": "object", "minProperties": 3, "maxProperties": 3,
            "properties": {"a": {}, "b": {}, "c": {}, "d": {}, "l": single, "r": single},
            "dependentRequired": pairs, "additionalProperties": false});
        assert_strict_tool_verdict(&schema, refusal);
    }
    // An odd count of pairs and triples needs a triple, any of them.
    let rings = json!({"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"], "k": ["l"], "l": ["k"],
                       "e": ["f"], "f": ["g"], "g": ["e"], "h": ["i"], "i": ["j"], "j": ["h"]});
    for (triple, refusal) in [(&recursive, true), (&json!({}), false)] {
        let schema = json!({"type": "object", "minProperties": 5, "maxProperties": 5,
            "properties": {"a": {}, "b": {}, "c": {}, "d": {}, "k": {}, "l": {},
                           "e": recursive, "f": recursive, "g": recursive, "h": triple,
                           "i": triple, "j": triple},
            "dependentRequired": rings, "additionalProperties": false});
        assert_strict_tool_verdict(&schema, refusal);
    }
    // Each size alone may need none of its groups while every count needs a recursive one.
    let mixed = json!({"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"], "e": ["f"], "f": ["g"],
                       "g": ["e"]});
    for (single, refusal) in [(&recursive, true), (&json!({}), false)] {
        let schema = json!({"type": "object", "minProperties": 3, "maxProperties": 3,
            "properties": {"a": {}, "b": {}, "c": {}, "d": {}, "s": single, "e": recursive,
                           "f": recursive, "g": recursive},
            "dependentRequired": mixed, "additionalProperties": false});
        assert_strict_tool_verdict(&schema, refusal);
    }
    // Other names fill that gap only if one of them is finite.
    for (additional, refusal) in [(&recursive, true), (&json!({}), false)] {
        let schema = json!({"type": "object", "minProperties": 3, "maxProperties": 3,
            "properties": {"a": {}, "b": {}, "c": {}, "d": {}}, "dependentRequired": pairs,
            "additionalProperties": additional, "allOf": [{"properties": {"e": {}}}]});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_min_properties_can_require_a_patterned_name() {
    let recursive = json!({"$ref": "#"});
    for (patterns, additional, min, refusal) in [
        (json!({"^x": recursive}), json!(false), 1, true),
        (json!({"x$": recursive}), json!(false), 1, true),
        (json!({"x": recursive}), json!(false), 1, true),
        (json!({"^x": recursive}), json!(false), 0, false),
        (json!({"^x": recursive}), json!(true), 1, false),
        (json!({"^x": recursive}), recursive.clone(), 1, true),
        (
            json!({"^x": recursive, "^y": recursive}),
            json!(false),
            1,
            true,
        ),
        (
            json!({"^x": recursive, "^y": {}}),
            json!(false),
            u64::MAX,
            false,
        ),
        (json!({"^x": recursive, "^xy": {}}), json!(false), 1, true),
        (json!({"^x": {}, "^xy": recursive}), json!(false), 1, false),
        (
            json!({"^x": recursive, "^end$": {}}),
            json!(false),
            1,
            false,
        ),
        (json!({"^x": recursive, "^end$": {}}), json!(false), 2, true),
    ] {
        let rule = json!({"patternProperties": patterns, "additionalProperties": additional});
        for mut schema in [rule.clone(), json!({"allOf": [rule]})] {
            schema["type"] = json!("object");
            schema["minProperties"] = json!(min);
            assert_strict_tool_verdict(&schema, refusal);
            schema["type"] = json!(["object", "null"]);
            assert_strict_tool_verdict(&schema, false);
        }
    }
    for (part, refusal) in [
        (json!({"patternProperties": {"^x": recursive}}), true),
        (json!({"patternProperties": {"^y": recursive}}), false),
        (
            json!({"properties": {"end": {}}, "additionalProperties": recursive}),
            true,
        ),
        (json!({"properties": {"end": {}}}), false),
    ] {
        let schema = json!({"type": "object", "minProperties": 2, "required": ["end"],
            "properties": {"end": {}}, "patternProperties": {"^x": {}},
            "additionalProperties": false, "allOf": [part]});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (pattern, refusal) in [("^x", true), ("y$", true), ("xy", false), ("x", true)] {
        let prefix = json!({"patternProperties": {"^x": {}}, "additionalProperties": false});
        let suffix = json!({"patternProperties": {"y$": {}}, "additionalProperties": false});
        let rule = json!({"patternProperties": {(pattern): recursive}});
        for parts in [json!([prefix, suffix, rule]), json!([rule, suffix, prefix])] {
            let schema = json!({"type": "object", "minProperties": 1, "allOf": parts});
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
}

#[test]
fn strict_tool_contains_requires_a_match_in_its_own_dialect() {
    for (dialect, supports_contains, supports_minimum) in [
        ("http://json-schema.org/draft-04/schema#", false, false),
        ("http://json-schema.org/draft-06/schema#", true, false),
        ("http://json-schema.org/draft-07/schema#", true, false),
        ("https://json-schema.org/draft/2019-09/schema", true, true),
        ("https://json-schema.org/draft/2020-12/schema", true, true),
    ] {
        let mut schema = json!({"$schema": dialect, "type": "array", "contains": {"$ref": "#"}});
        assert_strict_tool_verdict(&schema, supports_contains);
        schema["minContains"] = json!(0);
        assert_strict_tool_verdict(&schema, supports_contains && !supports_minimum);
        schema["minContains"] = json!(u64::MAX);
        assert_strict_tool_verdict(&schema, supports_contains);
    }
    for (schema, refusal) in [
        (json!({"type": "array", "contains": {"$ref": "#"}}), true),
        (
            json!({"type": ["array", "null"], "contains": {"$ref": "#"}}),
            false,
        ),
        (
            json!({"type": "array", "contains": {"$ref": "#"}, "minContains": 0.0}),
            false,
        ),
        (
            json!({"type": "array", "contains": {"$ref": "#"}, "allOf": [{"minContains": 0}]}),
            true,
        ),
        (
            json!({"type": "array", "items": {"$ref": "#"}, "allOf": [{"contains": true}]}),
            true,
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "null"}], "items": {"$ref": "#"},
                   "contains": true, "minContains": 1}),
            false,
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "null"}], "items": {"$ref": "#"},
                   "contains": true, "minContains": 2}),
            true,
        ),
        (
            json!({"type": "array", "items": {"type": "array"},
                   "contains": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}}),
            true,
        ),
        (
            json!({"type": "array", "maxItems": 1, "prefixItems": [{"type": "array"}],
                   "contains": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}}),
            true,
        ),
        (
            json!({"type": "array", "maxItems": 2, "prefixItems": [{"type": "array"}],
                   "contains": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}}),
            false,
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "array"}, {}], "items": false,
                   "allOf": [{"contains": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
                              "minContains": 2}]}),
            true,
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "array"}, {}], "items": false,
                   "allOf": [{"contains": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
                              "minContains": 1}]}),
            false,
        ),
        (
            json!({"type": "array", "maxItems": 1, "prefixItems": [{"type": "null"}],
                   "items": {"type": "object"},
                   "contains": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/Link"}]},
                   "$defs": {"Link": {"type": "object", "required": ["next"],
                                      "properties": {"next": {"$ref": "#/$defs/Link"}}}}}),
            false,
        ),
        (
            json!({"type": "object", "required": ["next"], "properties": {"next": {
                "anyOf": [{"$ref": "#"}, {"type": "array", "maxItems": 0, "contains": true}]
            }}}),
            true,
        ),
        (
            json!({"type": "array", "allOf": [
                {"contains": {"type": "string"}}, {"contains": {"type": "number"}}]}),
            false,
        ),
    ] {
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_contains_bounds_apply_to_the_same_array_positions() {
    let nullable = json!({"anyOf": [{"$ref": "#"}, {"type": "null"}]});
    for (dialect, bounded) in [
        ("http://json-schema.org/draft-04/schema#", false),
        ("http://json-schema.org/draft-07/schema#", false),
        ("https://json-schema.org/draft/2019-09/schema", true),
        ("https://json-schema.org/draft/2020-12/schema", true),
    ] {
        for (minimum, maximum) in [(1, 0), (1, 1), (2, 1), (2, 2), (3, 2)] {
            let rule = json!({"contains": {"type": "null"}, "minContains": 0,
                              "maxContains": maximum});
            for mut schema in [rule.clone(), json!({"allOf": [rule]})] {
                schema["$schema"] = json!(dialect);
                schema["type"] = json!("array");
                schema["minItems"] = json!(minimum);
                schema["items"] = nullable.clone();
                assert_strict_tool_verdict(&schema, bounded && minimum > maximum);
            }
        }
    }
    for (part, refusal) in [
        (
            json!({"contains": {"type": "null"}, "minContains": 0, "maxContains": 0}),
            true,
        ),
        (
            json!({"contains": {"const": null}, "minContains": 0, "maxContains": 1}),
            false,
        ),
        (
            json!({"contains": {"type": "boolean"}, "minContains": 0, "maxContains": 0}),
            false,
        ),
        (
            json!({"contains": {"type": "null"}, "minContains": 0, "allOf": [{"maxContains": 0}]}),
            false,
        ),
        (json!({"maxContains": 0}), false),
    ] {
        let schema = json!({"type": "array", "minItems": 1, "prefixItems": [nullable],
                            "allOf": [part]});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (exit, refusal) in [
        (json!({"const": "end"}), true),
        (json!({"enum": ["end", "other"]}), false),
        (json!({"const": "other"}), false),
    ] {
        let schema = json!({"type": "array", "minItems": 1,
            "items": {"anyOf": [{"$ref": "#"}, exit]},
            "contains": {"const": "end"}, "minContains": 0, "maxContains": 0});
        assert_strict_tool_verdict(&schema, refusal);
    }
    let done = json!({"type": "object", "required": ["done"]});
    let text = json!({"type": "string", "minLength": 1});
    for (exit, counted, same) in [
        (
            done.clone(),
            json!({"type": "object", "required": ["done"], "description": "stop"}),
            true,
        ),
        (
            done,
            json!({"type": "object", "required": ["other"]}),
            false,
        ),
        (text.clone(), text, true),
    ] {
        for candidate in [exit.clone(), json!({"allOf": [{"$ref": "#/$defs/End"}]})] {
            for (minimum, maximum) in [(1, 0), (1, 1), (2, 1)] {
                let schema = json!({"type": "array", "minItems": minimum,
                    "items": {"anyOf": [{"$ref": "#"}, candidate]},
                    "contains": counted, "minContains": 0, "maxContains": maximum,
                    "$defs": {"End": exit}});
                assert_strict_tool_verdict(&schema, same && minimum > maximum);
            }
        }
    }
    for (maximum, refusal) in [(1, true), (2, false)] {
        let schema = json!({"type": "array", "minItems": 2, "prefixItems": [{"const": null}],
            "items": nullable, "contains": {"type": "null"}, "maxContains": maximum});
        assert_strict_tool_verdict(&schema, refusal);
        let schema = json!({"type": "array", "items": nullable,
            "contains": {"type": "null"}, "minContains": 0, "maxContains": maximum,
            "allOf": [{"contains": {"type": ["array", "null"]}, "minContains": 2}]});
        assert_strict_tool_verdict(&schema, refusal);
        let exit =
            json!({"const": [null, null], "contains": {"type": "null"}, "maxContains": maximum});
        let schema = json!({"type": "object", "required": ["next"], "properties": {
            "next": {"anyOf": [{"$ref": "#"}, exit]}}});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_contains_matches_only_eligible_positions() {
    let null_only = json!({"type": "null"});
    let array = json!({"type": "array"});
    for (prefix, count, refusal) in [
        (json!([null_only]), 1, true),
        (json!([array]), 1, false),
        (json!([null_only, array]), 1, false),
        (json!([null_only, array]), 2, true),
        (json!([array, null_only, array]), 2, false),
        (json!([array, null_only, array]), 3, true),
        (json!([null_only, null_only]), 0, false),
        (json!([null_only, null_only]), u64::MAX, true),
    ] {
        for (dialect, tuple, tail) in [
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
            let mut schema = json!({"$schema": dialect, "type": "array", (tuple): prefix,
                                    (tail): {"$ref": "#"}, "contains": array, "minContains": count});
            assert_strict_tool_verdict(&schema, refusal);
            schema["allOf"] = json!([{"contains": array, "minContains": count}]);
            schema["minContains"] = json!(0);
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
    for (max, refusal) in [(2, true), (3, false)] {
        let schema = json!({"type": "array", "maxItems": max,
            "prefixItems": [null_only, {"anyOf": [null_only, {"$ref": "#"}]}, array],
            "contains": array});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (count, refusal) in [(1, false), (2, true)] {
        let schema = json!({"type": "array", "prefixItems": [array, null_only, {"$ref": "#"}],
            "items": false, "contains": array, "minContains": count});
        assert_strict_tool_verdict(&schema, refusal);
    }
    let blocked = json!({"type": "array", "prefixItems": [null_only, {"$ref": "#"}, array],
                         "contains": array});
    assert_strict_tool_verdict(&blocked, true);
}

#[test]
fn strict_tool_contains_shares_a_position_only_for_compatible_matches() {
    let array = json!({"type": "array"});
    let null_only = json!({"type": "null"});
    for (prefix, count, other, refusal) in [
        (json!([{}]), 1, null_only.clone(), true),
        (json!([{}, {}]), 1, null_only.clone(), false),
        (json!([{}, {"type": "string"}]), 1, null_only.clone(), true),
        (json!([{}, {}]), 2, null_only.clone(), true),
        (json!([{}, {}, {}]), 2, null_only.clone(), false),
        (json!([{}]), 1, json!({"type": ["null", "array"]}), false),
        (json!([{}, {}]), 2, array.clone(), false),
        (json!([{}]), 1, json!({"$ref": "#/$defs/Null"}), true),
    ] {
        let mut arrays = json!({"contains": array});
        if count != 1 {
            arrays["minContains"] = json!(count);
        }
        let other_match = json!({"contains": other});
        for (first, second) in [(arrays.clone(), other_match.clone()), (other_match, arrays)] {
            let mut schema = first;
            schema["type"] = json!("array");
            schema["prefixItems"] = json!(prefix);
            schema["items"] = json!({"$ref": "#"});
            schema["allOf"] = json!([second]);
            if other.get("$ref").is_some() {
                schema["$defs"] = json!({"Null": null_only});
            }
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
    for (prefix, refusal) in [
        (json!([{}, {}]), true),
        (json!([{}, {}, {}]), false),
        (json!([{}, {"type": "string"}, {"type": "string"}]), true),
        (json!([{}, {}, {"type": "string"}]), false),
    ] {
        let schema = json!({"type": "array", "prefixItems": prefix,
            "items": {"$ref": "#"}, "contains": array,
            "allOf": [{"contains": null_only}, {"contains": {"type": "string"}}]});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (slot, refusal) in [
        (json!({"type": ["array", "null"]}), true),
        (json!({}), false),
    ] {
        let schema = json!({"type": "array", "prefixItems": [slot], "items": {"$ref": "#"},
            "contains": {"type": ["array", "string"]},
            "allOf": [{"contains": {"type": ["null", "string"]}}]});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (second, refusal) in [
        (json!(["array", "string"]), true),
        (json!(["array", "string", "null"]), false),
    ] {
        let schema = json!({"type": "array", "items": {"$ref": "#"},
            "prefixItems": [{"type": ["array", "null", "boolean"]}, {"type": second}],
            "contains": {"type": "boolean"},
            "allOf": [{"contains": {"type": ["string", "null"]}},
                      {"contains": {"type": ["array", "null"]}}]});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (min, refusal) in [(0, false), (1, true)] {
        let schema = json!({"type": "array", "prefixItems": [{}], "items": {"$ref": "#"},
            "contains": {"const": []},
            "allOf": [{"contains": {"type": "array", "minItems": min}}]});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (max, last, refusal) in [(2, "x", false), (2, "z", true), (3, "z", false)] {
        let exit = json!({"type": "array", "maxItems": max, "contains": {"const": "x"},
            "allOf": [{"contains": {"const": "y"}}, {"contains": {"const": last}}]});
        let schema = json!({"type": "object", "required": ["next"],
            "properties": {"next": {"anyOf": [{"$ref": "#"}, exit]}}});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_references_use_the_document_resource_and_anchor() {
    for (dialect, id, ignores_ref_siblings) in [
        ("http://json-schema.org/draft-04/schema#", "id", true),
        ("http://json-schema.org/draft-06/schema#", "$id", true),
        ("http://json-schema.org/draft-07/schema#", "$id", true),
        ("https://json-schema.org/draft/2019-09/schema", "$id", false),
        ("https://json-schema.org/draft/2020-12/schema", "$id", false),
    ] {
        let uri = "https://example.org/tool";
        for (reference, refusal) in [
            ("https://example.org/schemas/node.json", true),
            ("node.json", true),
            ("./node.json#", true),
            ("../schemas/node.json", true),
            ("/schemas/node.json#/definitions/Node", true),
            ("../node.json", false),
            ("node.json?version=2", false),
            ("//other.example.org/schemas/node.json", false),
        ] {
            let root = json!({"$schema": dialect, (id): "https://example.org/schemas/node.json",
                              "type": "object", "required": ["next"],
                              "properties": {"next": {"$ref": reference}},
                              "definitions": {"Node": {"$ref": "#"}}});
            assert_strict_tool_verdict(&root, refusal);
        }
        let nested = json!({"$schema": dialect, "type": "object", "properties": {"value": {
            (id): uri, "type": "object", "required": ["value", "copy"],
            "properties": {"value": {"type": "integer"},
                           "copy": {"$ref": "#/properties/value"}}}},
            "required": ["value"]});
        assert_strict_tool_verdict(&nested, false);
        let beside_nested = json!({"$schema": dialect, "type": "object",
                                   "required": ["next", "value"],
                                   "properties": {"next": {"$ref": "#"},
                                                  "value": nested["properties"]["value"]}});
        assert_strict_tool_verdict(&beside_nested, true);
        let unused = json!({"$schema": dialect, "type": "object", "required": ["next"],
                            "properties": {"next": {
                                "$ref": "#", "allOf": [{(id): "urn:example:unused"}]}}});
        assert_strict_tool_verdict(&unused, true);
        let beside_ref = json!({"$schema": dialect, "type": "object", "required": ["next"],
                                "properties": {"next": {"$ref": "#", (id): "urn:example:beside"}}});
        assert_strict_tool_verdict(&beside_ref, ignores_ref_siblings);
        if ignores_ref_siblings {
            let mut pointed = json!({
                "$schema": dialect, "$ref": "#/definitions/Node",
                "definitions": {"Node": nested["properties"]["value"]},
                "properties": {"value": {"$ref": "#/definitions/Node"}}
            });
            assert_strict_tool_verdict(&pointed, false);
            pointed["definitions"]["Node"] = json!({
                "type": "object", "required": ["copy"],
                "properties": {"copy": {"$ref": "#/properties/value"}}
            });
            assert_strict_tool_verdict(&pointed, true);
        }
    }
    let embedded = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "required": ["next"], "properties": {"next": {"$ref": "#"}},
        "anyOf": [{"type": "object"}, {
            "$id": "https://example.org/old", "$schema": "http://json-schema.org/draft-04/schema#",
            "type": "string", "const": 1
        }]
    });
    assert_strict_tool_verdict(&embedded, false);
    for reference in [
        "#Node",
        "#%4Eode",
        "tool#Node",
        "https://example.org/tool#Node",
    ] {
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
fn strict_tool_local_references_follow_their_dialect() {
    for (dialect, dynamic, recursive) in [
        ("http://json-schema.org/draft-07/schema#", false, false),
        ("https://json-schema.org/draft/2019-09/schema", false, true),
        ("https://json-schema.org/draft/2020-12/schema", true, false),
    ] {
        for (reference, refusal) in [
            (json!({"$dynamicRef": "#node"}), dynamic),
            (json!({"$dynamicRef": "node.json#%6Eode"}), dynamic),
            (json!({"$dynamicRef": "#/$defs/Node"}), dynamic),
            (json!({"$recursiveRef": "#"}), recursive),
            (json!({"$dynamicRef": "other.json#node"}), false),
            (json!({"$dynamicRef": "#elsewhere"}), false),
            (
                json!({"$ref": "#/$defs/Any", "$dynamicRef": "#node"}),
                dynamic,
            ),
            (json!({"$dynamicRef": "#/$defs/Any", "$ref": "#"}), true),
        ] {
            let mut schema = json!({"$schema": dialect, "$id": "https://example.org/node.json",
                "$dynamicAnchor": "node", "$recursiveAnchor": true, "type": "object",
                "required": ["next"], "properties": {"next": reference},
                "$defs": {"Node": {"$ref": "#"}, "Any": {}}});
            assert_strict_tool_verdict(&schema, refusal);
            schema["properties"]["next"] = json!({"anyOf": [reference, {"type": "null"}]});
            assert_strict_tool_verdict(&schema, false);
        }
    }
    let embedded = json!({"type": "object", "required": ["next"],
        "properties": {"next": {"$dynamicRef": "#node"}},
        "$defs": {"Other": {"$id": "urn:other", "$dynamicAnchor": "node", "$ref": "#"}}});
    assert_strict_tool_verdict(&embedded, false);
}

#[test]
fn strict_tool_a_keyword_every_value_meets_narrows_no_negated_kind() {
    for (exit, negated, refusal) in [
        ("string", json!({"type": "string", "minLength": 0}), true),
        ("string", json!({"type": "string", "minLength": 1}), false),
        ("array", json!({"type": "array", "items": true}), true),
        ("array", json!({"type": "array", "minItems": 0}), true),
        ("array", json!({"type": "array", "minItems": 1}), false),
    ] {
        let next = json!({"anyOf": [{"$ref": "#"}, {"type": exit}], "not": negated});
        let schema = json!({"type": "object", "required": ["next"],
                            "properties": {"next": next}});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_literal_exits_must_satisfy_every_constraint_on_the_value() {
    for (left, right, refusal) in [
        (json!({"const": "x"}), json!({"enum": ["y"]}), true),
        (json!({"const": "x"}), json!({"const": "y"}), true),
        (json!({"enum": ["x", "y"]}), json!({"enum": ["z"]}), true),
        (
            json!({"enum": ["x", "y"]}),
            json!({"enum": ["y", "z"]}),
            false,
        ),
        (json!({"const": 1}), json!({"enum": [1.0]}), false),
        (json!({"enum": [1.25, 2]}), json!({"enum": [1.5, 3]}), true),
        (
            json!({"const": {"a": [1]}}),
            json!({"enum": [{"a": [1.0]}]}),
            false,
        ),
        (json!({"const": ["x"]}), json!({"enum": [["y"]]}), true),
    ] {
        for exit in [
            json!({"allOf": [left, right]}),
            json!({"allOf": [right, {"allOf": [left]}]}),
            json!({"$ref": "#/$defs/Left", "allOf": [right]}),
        ] {
            let schema = json!({"type": "object", "required": ["next"],
                "properties": {"next": {"anyOf": [{"$ref": "#"}, exit]}},
                "$defs": {"Left": left}});
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
    for (value, refusal) in [("x", false), ("y", true)] {
        let first = json!({"anyOf": [{"$ref": "#"}, {"const": "x"}]});
        let second = json!({"anyOf": [{"$ref": "#"}, {"enum": [value]}]});
        let schema = json!({"type": "object", "required": ["next"],
            "properties": {"next": first}, "allOf": [{"properties": {"next": second}}]});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (choice, refusal) in [
        (json!({"oneOf": [{"const": "x"}, {"enum": ["x"]}]}), true),
        (
            json!({"oneOf": [{"const": "x"}, {"enum": ["x", "y"]}]}),
            false,
        ),
        (
            json!({"const": "x", "oneOf": [{"type": "string"}, {"enum": ["x"]}]}),
            true,
        ),
        (
            json!({"const": "y", "oneOf": [{"type": "string"}, {"enum": ["x"]}]}),
            false,
        ),
        (json!({"anyOf": [{"const": "x"}, {"enum": ["x"]}]}), false),
    ] {
        let schema = json!({"type": "object", "required": ["next"],
            "properties": {"next": {"anyOf": [{"$ref": "#"}, choice]}}});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_container_literals_must_satisfy_their_children() {
    for (constraint, value, refusal) in [
        (json!({"required": ["next"]}), json!({}), true),
        (json!({"required": ["next"]}), json!({"next": null}), false),
        (json!({"minProperties": 1}), json!({}), true),
        (json!({"maxProperties": 1}), json!({"x": 1, "y": 2}), true),
        (
            json!({"properties": {"next": {}}, "additionalProperties": false}),
            json!({"x": 1}),
            true,
        ),
        (
            json!({"properties": {"tag": {"const": "end"}}}),
            json!({"tag": "bad"}),
            true,
        ),
        (
            json!({"properties": {"tag": {"const": "end"}}}),
            json!({"tag": "end"}),
            false,
        ),
        (
            json!({"patternProperties": {"^tag$": {"type": "string"}}}),
            json!({"tag": 1}),
            true,
        ),
        (json!({"minItems": 1}), json!([]), true),
        (json!({"maxItems": 0}), json!([1]), true),
        (json!({"items": {"type": "null"}}), json!([null, 1]), true),
        (
            json!({"items": {"type": "null"}}),
            json!([null, null]),
            false,
        ),
        (json!({"prefixItems": [{"const": 1}]}), json!([2]), true),
        (json!({"contains": {"const": 1}}), json!([2]), true),
        (json!({"contains": {"const": 1}}), json!([2, 1.0]), false),
        (json!({"required": ["next"]}), json!([]), false),
    ] {
        for literal in [json!({"const": value}), json!({"enum": [value]})] {
            let mut child = constraint.clone();
            child["anyOf"] = json!([{"$ref": "#"}, literal]);
            let schema = json!({"type": "object", "required": ["next"],
                                "properties": {"next": child}});
            assert_strict_tool_verdict(&schema, refusal);
        }
    }
    for (second, refusal) in [(json!({"x": 2}), true), (json!({"x": 1}), false)] {
        let schema = json!({"type": "object", "required": ["next"], "properties": {"next": {
            "anyOf": [{"$ref": "#"}, {"enum": [{}, second]}],
            "allOf": [{"required": ["x"]}, {"properties": {"x": {"const": 1}}}]
        }}});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_one_of_counts_matches_for_the_actual_literal() {
    for (value, constraint, refusal) in [
        (json!([1]), json!({"minItems": 1}), true),
        (json!([1]), json!({"minItems": 2}), false),
        (json!([]), json!({"maxItems": 0}), true),
        (json!([1]), json!({"maxItems": 0}), false),
        (json!([1]), json!({"items": {"type": "integer"}}), true),
        (json!([1]), json!({"items": {"type": "string"}}), false),
        (json!({"tag": 1}), json!({"required": ["tag"]}), true),
        (json!({"tag": 1}), json!({"required": ["other"]}), false),
        (
            json!({"tag": 1}),
            json!({"properties": {"tag": {"const": 1}}}),
            true,
        ),
        (
            json!({"tag": 2}),
            json!({"properties": {"tag": {"const": 1}}}),
            false,
        ),
        (json!({"tag": 1}), json!({"minProperties": 1}), true),
        (json!({}), json!({"minProperties": 1}), false),
        (json!("x"), json!({"minLength": 1}), true),
        (json!("x"), json!({"minLength": 2}), false),
        (json!("x"), json!({"type": "unknown"}), false),
    ] {
        let kind = match value {
            Value::Array(_) => "array",
            Value::Object(_) => "object",
            _ => "string",
        };
        for second in [
            constraint.clone(),
            json!({"allOf": [{"$ref": "#/$defs/Check"}]}),
        ] {
            for key in ["oneOf", "anyOf"] {
                let choice = json!({(key): [{"type": kind}, second]});
                for exit in [
                    json!({"const": value, (key): choice[key]}),
                    json!({"allOf": [{"enum": [value]}, choice]}),
                ] {
                    let schema = json!({"type": "object", "required": ["next"],
                        "properties": {"next": {"anyOf": [{"$ref": "#"}, exit]}},
                        "$defs": {"Check": constraint}});
                    assert_strict_tool_verdict(&schema, key == "oneOf" && refusal);
                }
            }
        }
    }
    for (second, refusal) in [(json!([2]), true), (json!([]), false)] {
        let exit = json!({"enum": [[1], second], "oneOf": [{"type": "array"}, {"minItems": 1}]});
        let schema = json!({"type": "object", "required": ["next"],
            "properties": {"next": {"anyOf": [{"$ref": "#"}, exit]}}});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (draft, refusal) in [("draft-04", false), ("draft-07", true)] {
        let exit = json!({"enum": [1.0], "oneOf": [{"type": "number"}, {"type": "integer"}]});
        let schema = json!({"$schema": format!("http://json-schema.org/{draft}/schema#"),
            "type": "object", "required": ["next"],
            "properties": {"next": {"anyOf": [{"$ref": "#"}, exit]}}});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_one_of_cannot_exit_through_repeated_references() {
    let end = json!({"$ref": "#/$defs/End"});
    for exit in [
        json!({"type": "object", "required": ["done"]}),
        json!({"type": "array", "minItems": 1}),
        json!({"type": "string", "minLength": 1}),
    ] {
        for duplicate in [
            end.clone(),
            json!({"$ref": "#exit", "description": "same target"}),
            json!({"$ref": "#/$defs/Alias"}),
            json!({"$dynamicRef": "#exit"}),
        ] {
            for (keyword, refusal) in [("oneOf", true), ("anyOf", false)] {
                let mut schema = json!({"type": "object", "required": ["next"],
                    "properties": {"next": {(keyword): [{"$ref": "#"}, end, duplicate]}},
                    "$defs": {"End": exit, "Alias": end}});
                schema["$defs"]["End"]["$dynamicAnchor"] = json!("exit");
                assert_strict_tool_verdict(&schema, refusal);
                schema["properties"]["next"][keyword] = json!([end, duplicate, {"type": "null"}]);
                assert_strict_tool_verdict(&schema, false);
            }
        }
    }
    for other in [
        json!({"$ref": "#/$defs/End", "required": ["also"]}),
        json!({"$ref": "#/$defs/Other"}),
    ] {
        let schema = json!({"type": "object", "required": ["next"],
            "properties": {"next": {"oneOf": [{"$ref": "#"}, end, other]}},
            "$defs": {"End": {"type": "object", "required": ["done"]},
                      "Other": {"type": "object", "required": ["other"]}}});
        assert_strict_tool_verdict(&schema, false);
    }
}

#[test]
fn strict_tool_one_of_needs_a_unique_match_even_for_inline_copies() {
    let done = json!({"type": "object", "required": ["done"]});
    for exit in [
        done.clone(),
        json!({"type": "array", "minItems": 1}),
        json!({"type": "string", "minLength": 1}),
        json!({"type": "object", "properties": {"tag": {"const": "end"}}}),
    ] {
        let reference = json!({"$ref": "#/$defs/End"});
        for pair in [
            json!([exit, exit]),
            json!([exit, reference]),
            json!([reference, {"$ref": "#/$defs/Copy"}]),
        ] {
            for (key, refusal) in [("oneOf", true), ("anyOf", false)] {
                let schema = json!({"type": "object", "required": ["next"],
                    "properties": {"next": {(key): [{"$ref": "#"}, pair[0], pair[1]]}},
                    "$defs": {"End": exit, "Copy": exit}});
                assert_strict_tool_verdict(&schema, refusal);
            }
        }
    }
    for (others, refusal) in [
        (json!([done]), true),
        (json!([{"required": ["done"], "type": "object"}]), true),
        (json!([done, done]), true),
        (json!([done, {"type": "null"}]), false),
        (json!([{"type": "object", "required": ["other"]}]), false),
    ] {
        let mut branches = vec![json!({"$ref": "#"}), done.clone()];
        branches.extend(others.as_array().into_iter().flatten().cloned());
        let schema = json!({"type": "object", "required": ["next"],
            "properties": {"next": {"oneOf": branches}}});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (resource, refusal) in [("A", true), ("B", false)] {
        let schema = json!({"type": "object", "required": ["next"], "properties": {"next": {
            "oneOf": [{"$ref": "#"}, {"$ref": "#/$defs/A/$defs/Exit"},
                      {"$ref": format!("#/$defs/{resource}/$defs/Exit")}]
        }}, "$defs": {
            "A": {"$id": "urn:a", "type": "string", "$defs": {"Exit": {"$ref": "#"}}},
            "B": {"$id": "urn:b", "type": "number", "$defs": {"Exit": {"$ref": "#"}}}
        }});
        assert_strict_tool_verdict(&schema, refusal);
    }
}

#[test]
fn strict_tool_one_of_ignores_annotations_only_on_schema_objects() {
    let done = json!({"type": "object", "required": ["done"]});
    for (left, right, refusal) in [
        (
            done.clone(),
            json!({"type": "object", "required": ["done"], "description": "stop"}),
            true,
        ),
        (
            json!({"allOf": [done]}),
            json!({"allOf": [
            {"title": "stop", "required": ["done"], "type": "object"}]}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"tag": {"const": "x"}}}),
            json!({"type": "object", "properties": {"tag": {"const": "x", "default": "y"}}}),
            true,
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "string", "examples": ["one"]}]}),
            json!({"type": "array", "prefixItems": [{"type": "string", "$comment": "hello"}]}),
            true,
        ),
        (
            json!({"type": "object", "properties": {"description": {"const": "x"}}}),
            json!({"type": "object", "properties": {"description": {"const": "y"}}}),
            false,
        ),
        (
            json!({"const": {"description": "x"}}),
            json!({"const": {"description": "y"}}),
            false,
        ),
        (
            json!({"enum": [{"title": "x"}]}),
            json!({"enum": [{"title": "y"}]}),
            false,
        ),
        (
            json!({"type": "array", "prefixItems": [{"const": "x"}]}),
            json!({"type": "array", "prefixItems": [{"const": "y"}]}),
            false,
        ),
    ] {
        for other in [right.clone(), json!({"$ref": "#/$defs/Other"})] {
            for keyword in ["oneOf", "anyOf"] {
                let schema = json!({"type": "object", "required": ["next"],
                    "properties": {"next": {(keyword): [{"$ref": "#"}, left, other]}},
                    "$defs": {"Other": right}});
                assert_strict_tool_verdict(&schema, keyword == "oneOf" && refusal);
            }
        }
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
        (
            "oneOf",
            json!({"type": ["object", "array"]}),
            json!({"type": "array"}),
            true,
        ),
        (
            "oneOf",
            json!({"type": ["object", "array"]}),
            json!({"type": "array", "minItems": 1}),
            false,
        ),
        (
            "oneOf",
            json!({"type": ["object", "array"], "required": ["tag"]}),
            json!({"allOf": [{"type": "array"}]}),
            true,
        ),
        (
            "anyOf",
            json!({"type": "object"}),
            json!({"const": "x", "enum": ["y"]}),
            true,
        ),
        (
            "anyOf",
            json!({"type": "object"}),
            json!({"const": 9_007_199_254_740_993_u64, "enum": [9_007_199_254_740_992_u64]}),
            true,
        ),
        (
            "anyOf",
            json!({"type": "object"}),
            json!({"const": 1, "enum": [1.0]}),
            false,
        ),
    ] {
        let schema = json!({"type": "object", "required": ["next"], "properties": {"next": {
            "required": ["next"], "properties": {"next": {"$ref": "#"}},
            (key): [branch_a, branch_b]
        }}});
        assert_strict_tool_verdict(&schema, refusal);
    }
    for (branch, refusal) in [
        (json!({"type": "object"}), true),
        (json!({"type": "object", "required": ["tag"]}), false),
    ] {
        let schema = json!({
            "oneOf": [{"type": ["array", "object"]}, {"$ref": "#/$defs/Exit"}],
            "minItems": 1, "items": {"$ref": "#"}, "$defs": {"Exit": branch}
        });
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
        for (model, strict) in [("kimi-k3", true), ("kimi-k3", false), ("kimi-k2.5", true)] {
            let plan = json!({"type": "function", "function": {
                "name": "plan", "strict": strict, "parameters": parameters}});
            let user = json!({"role": "user", "content": "hi"});
            for (messages, field) in [
                (
                    json!([
                        declaring(role, json!(""), std::slice::from_ref(&plan)),
                        user
                    ]),
                    "messages[0].tools[0].function.parameters",
                ),
                (
                    json!([user, declaring(role, json!(""), &[named("first"), plan])]),
                    "messages[1].tools[1].function.parameters",
                ),
            ] {
                let request = normalized_request(json!({"model": model, "messages": messages}));
                if strict && model == "kimi-k3" {
                    assert_strict_tool_field(&request, field);
                } else {
                    assert!(request.validate().is_ok(), "{model} {role} {strict}");
                }
            }
        }
    }
}
