use serde_json::Value;

pub(crate) fn is_missing_or_empty(value: Option<&Value>) -> bool {
    match value {
        None => true,
        Some(v) => v.is_null() || v.as_str().is_some_and(|s| s.is_empty()),
    }
}

#[cfg(test)]
#[path = "../tests/unit/json_utils/tests.rs"]
mod tests;
