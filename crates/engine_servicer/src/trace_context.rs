use std::collections::BTreeMap;

use tonic::metadata::MetadataMap;

pub(crate) fn trace_headers(metadata: &MetadataMap) -> Option<BTreeMap<String, String>> {
    let headers: BTreeMap<String, String> = ["traceparent", "tracestate"]
        .into_iter()
        .filter_map(|name| {
            let value = metadata.get(name)?.to_str().ok()?;
            Some((name.to_string(), value.to_string()))
        })
        .collect();
    (!headers.is_empty()).then_some(headers)
}

#[cfg(test)]
#[path = "../tests/unit/trace_context/tests.rs"]
mod tests;
