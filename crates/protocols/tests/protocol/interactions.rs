use openai_protocol::interactions::InteractionsRequest;
use serde_json::json;
use validator::Validate;

/// The `file_search` tool is not supported on Interactions and is refused on
/// `tools` whether sent alone or alongside other tools; `google_search` and a
/// named function pass.
#[test]
fn file_search_tool_is_rejected() {
    for tools in [
        json!([{"type": "file_search"}]),
        json!([
            {"type": "function", "name": "f"},
            {"type": "file_search", "file_search_store_names": ["stores/1"]}
        ]),
    ] {
        let req: InteractionsRequest = serde_json::from_value(json!({
            "model": "gemini-2.5-flash",
            "input": "hi",
            "tools": tools.clone()
        }))
        .expect("a valid Interactions request shape");
        let Err(errors) = req.validate() else {
            panic!("{tools} is accepted");
        };
        let error = &errors.field_errors()["tools"][0];
        assert_eq!(error.code, "file_search_tool_not_supported", "{tools}");
    }

    let valid: InteractionsRequest = serde_json::from_value(json!({
        "model": "gemini-2.5-flash",
        "input": "hi",
        "tools": [{"type": "google_search"}, {"type": "function", "name": "f"}]
    }))
    .expect("a valid Interactions request shape");
    assert!(valid.validate().is_ok());
}
