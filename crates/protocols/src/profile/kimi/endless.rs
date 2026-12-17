//! A strict K3 tool whose parameters no finite arguments satisfy: every value
//! needs another value of the same schema, with no way to stop. No call can
//! follow such a schema, so `strict` cannot be honored: the tool is refused.
//!
//! The rule is ONE-SIDED. A tool is refused only where the check has proven
//! that no finite value exists; every keyword it does not read counts as
//! satisfiable, and the tool is served. Only the root schema of the
//! parameters is judged: an optional property with an endless schema is
//! served, as a call can leave it out.
//!
//! What a value of a schema needs, all of them:
//! - with OpenAPI's `"nullable": true`, nothing: `null` is a value;
//! - with `$ref`, its target and nothing else of the schema (drafts up to 7
//!   ignore the keywords beside it). Only a string `#` or `#/...` without `%`
//!   is read, from the root of the parameters; any other needs nothing;
//! - with `"type": "object"`, the schema of each `required` name that
//!   `properties` holds;
//! - with `"type": "array"`, a `minItems` above zero, an object `items` and
//!   no `prefixItems`, the `items` schema;
//! - each `allOf` branch;
//! - one branch of `anyOf`, and one of `oneOf`: each is a choice.
//!
//! A schema has a finite value once all its needs and one branch of each of
//! its choices have one. The check grows that set from the schemas that need
//! nothing, each schema read once, so its cost is linear in the schema. A
//! tool with a string `$id` or `id` anywhere below the root, `examples`
//! included, is served: an embedded `$id` can change what `#` means.
//!
//! Not read, on purpose: `if`/`then`/`else`, `not`, `dependentRequired`,
//! `patternProperties`, `propertyNames`, `minProperties`, `contains`,
//! `prefixItems`, `const`, `enum`, `$dynamicRef`, a list of types, and size
//! bounds that conflict.

use std::collections::HashMap;

use serde_json::Value;

use crate::{
    chat::{ChatCompletionRequest, ChatMessage},
    common::{invalid_at, Tool},
    ext::kimi::DeclaredTools,
};

/// Refuses the first strict tool, of the request or declared on a system or
/// developer message, whose parameters no finite arguments satisfy.
pub(super) fn validate_strict_tools(
    req: &ChatCompletionRequest,
) -> Result<(), validator::ValidationError> {
    for (index, tool) in req.tools.as_deref().into_iter().flatten().enumerate() {
        validate_tool(tool, || format!("tools[{index}]"))?;
    }
    for (at, message) in req.messages.iter().enumerate() {
        let declared = match message {
            ChatMessage::System { ext, .. } => ext.tools.as_ref().and_then(DeclaredTools::typed),
            ChatMessage::Developer { ext, .. } => ext.tools.as_ref().and_then(DeclaredTools::typed),
            _ => None,
        };
        for (index, tool) in declared.into_iter().flatten().enumerate() {
            validate_tool(tool, || format!("messages[{at}].tools[{index}]"))?;
        }
    }
    Ok(())
}

/// `place` names where the request holds `tool`.
fn validate_tool(
    tool: &Tool,
    place: impl FnOnce() -> String,
) -> Result<(), validator::ValidationError> {
    let Some(parameters) = tool.function.parameters.as_ref() else {
        return Ok(());
    };
    if tool.function.strict != Some(true)
        || has_finite_value(parameters)
        || has_embedded_id(parameters)
    {
        return Ok(());
    }
    let field = format!("{}.function.parameters", place());
    let message = format!(
        "Invalid schema for function '{}' ({field}): every value needs another copy of \
         itself, so no finite arguments satisfy it",
        tool.function.name
    );
    Err(invalid_at(field, "invalid_function_parameters", message))
}

/// Whether the check finds a finite value of `root`. Each need is a group of
/// one branch, each choice a group of its branches; a schema has a finite
/// value once every group of it has one finite branch.
fn has_finite_value(root: &Value) -> bool {
    // Each schema read once, by its place in the parameters; schema 0 is the root.
    let mut ids = HashMap::from([(std::ptr::from_ref(root), 0)]);
    let mut schemas = vec![root];
    // Per schema: its groups with no finite branch yet.
    let mut open = Vec::new();
    // Per schema: the groups it is a branch of, as (schema, group).
    let mut waiting: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
    // Per group: whether one of its branches has a finite value.
    let mut met = Vec::new();
    while let Some(&schema) = schemas.get(open.len()) {
        let groups = groups_of(root, schema);
        open.push(groups.len());
        for branches in groups {
            met.push(false);
            for branch in branches {
                let next = schemas.len();
                let id = *ids.entry(std::ptr::from_ref(branch)).or_insert(next);
                if id == next {
                    schemas.push(branch);
                    waiting.push(Vec::new());
                }
                waiting[id].push((open.len() - 1, met.len() - 1));
            }
        }
    }
    let mut finite: Vec<usize> = (0..open.len()).filter(|&id| open[id] == 0).collect();
    while let Some(id) = finite.pop() {
        for &(parent, group) in &waiting[id] {
            if !std::mem::replace(&mut met[group], true) {
                open[parent] -= 1;
                if open[parent] == 0 {
                    finite.push(parent);
                }
            }
        }
    }
    open[0] == 0
}

/// The groups of `schema` (see the module doc): each need a group of one,
/// each choice a group of its branches. A non-object schema has none.
fn groups_of<'a>(root: &'a Value, schema: &'a Value) -> Vec<&'a [Value]> {
    let mut groups = Vec::new();
    let Some(schema) = schema.as_object() else {
        return groups;
    };
    if schema.get("nullable").and_then(Value::as_bool) == Some(true) {
        return groups;
    }
    if let Some(reference) = schema.get("$ref") {
        let pointer = reference.as_str().filter(|r| !r.contains('%'));
        let target = pointer
            .and_then(|r| r.strip_prefix('#'))
            .and_then(|p| root.pointer(p));
        groups.extend(target.map(std::slice::from_ref));
        return groups;
    }
    let min_items = schema
        .get("minItems")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    match schema.get("type").and_then(Value::as_str) {
        Some("object") => {
            let properties = schema.get("properties").and_then(Value::as_object);
            let required = schema.get("required").and_then(Value::as_array);
            for name in required.into_iter().flatten().filter_map(Value::as_str) {
                let property = properties.and_then(|properties| properties.get(name));
                groups.extend(property.map(std::slice::from_ref));
            }
        }
        Some("array") if min_items > 0.0 && !schema.contains_key("prefixItems") => {
            let items = schema.get("items").filter(|items| items.is_object());
            groups.extend(items.map(std::slice::from_ref));
        }
        _ => {}
    }
    let all_of = schema.get("allOf").and_then(Value::as_array);
    groups.extend(all_of.into_iter().flatten().map(std::slice::from_ref));
    for key in ["anyOf", "oneOf"] {
        // An empty list is no choice the check can prove unmet.
        let branches = schema.get(key).and_then(Value::as_array);
        groups.extend(branches.filter(|b| !b.is_empty()).map(Vec::as_slice));
    }
    groups
}

/// Whether a string `$id` or `id` stands anywhere below `root`: an embedded
/// resource, inside which `#` may mean another schema than the root.
fn has_embedded_id(root: &Value) -> bool {
    let mut stack: Vec<&Value> = root
        .as_object()
        .into_iter()
        .flat_map(|m| m.values())
        .collect();
    while let Some(value) = stack.pop() {
        match value {
            Value::Object(map)
                if ["$id", "id"]
                    .iter()
                    .any(|key| map.get(*key).is_some_and(Value::is_string)) =>
            {
                return true;
            }
            Value::Object(map) => stack.extend(map.values()),
            Value::Array(items) => stack.extend(items),
            _ => {}
        }
    }
    false
}
