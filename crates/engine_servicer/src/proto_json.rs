use prost_types::{value::Kind, ListValue, Struct, Value};

/// Anything but a JSON object, including unparsable text, is an empty `Struct`.
pub(crate) fn struct_from_json(json: &str) -> Struct {
    match serde_json::from_str::<serde_json::Value>(json) {
        Ok(serde_json::Value::Object(map)) => Struct {
            fields: map
                .into_iter()
                .map(|(key, value)| (key, value_from_json(value)))
                .collect(),
        },
        _ => Struct::default(),
    }
}

pub(crate) fn value_from_json(value: serde_json::Value) -> Value {
    let kind = match value {
        serde_json::Value::Null => Kind::NullValue(0),
        serde_json::Value::Bool(flag) => Kind::BoolValue(flag),
        serde_json::Value::Number(number) => Kind::NumberValue(number.as_f64().unwrap_or(0.0)),
        serde_json::Value::String(text) => Kind::StringValue(text),
        serde_json::Value::Array(items) => Kind::ListValue(ListValue {
            values: items.into_iter().map(value_from_json).collect(),
        }),
        serde_json::Value::Object(map) => Kind::StructValue(Struct {
            fields: map
                .into_iter()
                .map(|(key, value)| (key, value_from_json(value)))
                .collect(),
        }),
    };
    Value { kind: Some(kind) }
}

pub(crate) fn is_json_object(json: &str) -> bool {
    matches!(
        serde_json::from_str::<serde_json::Value>(json),
        Ok(serde_json::Value::Object(_))
    )
}

pub(crate) fn number(value: i32) -> Value {
    Value {
        kind: Some(Kind::NumberValue(f64::from(value))),
    }
}

/// The keys match those the Python servicer reports these figures by.
pub(crate) fn insert_capacity(
    scheduler_info: &mut Struct,
    max_total_num_tokens: i32,
    page_size: u64,
    max_running_requests: i32,
) {
    scheduler_info.fields.insert(
        "max_total_num_tokens".to_string(),
        number(max_total_num_tokens),
    );
    scheduler_info.fields.insert(
        "page_size".to_string(),
        number(i32::try_from(page_size).unwrap_or(i32::MAX)),
    );
    scheduler_info.fields.insert(
        "max_running_requests".to_string(),
        number(max_running_requests),
    );
}

#[cfg(test)]
#[path = "../tests/unit/proto_json/tests.rs"]
mod tests;
