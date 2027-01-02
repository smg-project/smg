use std::{borrow::Cow, sync::Arc};

use super::*;

fn create_test_tool(name: &str) -> Tool {
    let schema_obj = serde_json::json!({
        "type": "object",
        "properties": {}
    });
    let schema_map = if let serde_json::Value::Object(m) = schema_obj {
        m
    } else {
        serde_json::Map::new()
    };

    Tool::new(
        Cow::Owned(name.to_string()),
        Cow::Owned(format!("Test tool: {name}")),
        Arc::new(schema_map),
    )
}

#[test]
fn test_qualified_tool_name() {
    let name = QualifiedToolName::new("server", "tool");
    assert_eq!(name.server_key(), "server");
    assert_eq!(name.tool_name(), "tool");
    assert_eq!(format!("{name}"), "server:tool");
}

#[test]
fn test_qualified_tool_name_parse() {
    let parsed = QualifiedToolName::parse("brave:web_search").unwrap();
    assert_eq!(parsed.server_key(), "brave");
    assert_eq!(parsed.tool_name(), "web_search");

    assert!(QualifiedToolName::parse("no_colon").is_none());
}

#[test]
fn test_tool_entry_creation() {
    let tool = create_test_tool("my_tool");
    let entry = ToolEntry::from_server_tool("my_server", tool);

    assert_eq!(entry.server_key(), "my_server");
    assert_eq!(entry.tool_name(), "my_tool");
    assert_eq!(entry.category, ToolCategory::Static);
    assert!(!entry.is_expired());
}

#[test]
fn test_tool_entry_with_alias() {
    let tool = create_test_tool("web_search");
    let target = AliasTarget::new(QualifiedToolName::new("brave", "brave_web_search"));
    let entry = ToolEntry::from_server_tool("aliases", tool).with_alias(target);

    assert_eq!(entry.category, ToolCategory::Alias);
    assert!(entry.alias_target.is_some());
    assert_eq!(
        entry.alias_target.unwrap().target.tool_name(),
        "brave_web_search"
    );
}

#[test]
fn test_tool_entry_expiration() {
    let tool = create_test_tool("expiring_tool");
    let entry = ToolEntry::from_server_tool("server", tool).with_ttl(Duration::from_millis(1));

    assert!(!entry.is_expired());

    std::thread::sleep(Duration::from_millis(5));
    assert!(entry.is_expired());
}

#[test]
fn test_arg_mapping() {
    let mapping = ArgMapping::new()
        .with_rename("query", "search_query")
        .with_default("limit", serde_json::json!(10));

    assert_eq!(mapping.renames.len(), 1);
    assert_eq!(mapping.defaults.len(), 1);
}

#[test]
fn qualified_tool_name_serde_roundtrip_borrowed_escaped_owned_bytes_and_invalid() {
    use serde::de::value::{BytesDeserializer, Error as ValueError};

    let cases = [
        (r#""srv:tool""#, "srv", "tool"),
        (r#""srv:ns:tool""#, "srv", "ns:tool"),
        (r#"":tool""#, "", "tool"),
        (r#""srv:""#, "srv", ""),
        (r#""srv\u003atool""#, "srv", "tool"),
        (r#""srv:line1\n\"quoted\"""#, "srv", "line1\n\"quoted\""),
        (r#""サーバ:ツール""#, "サーバ", "ツール"),
    ];

    for (json, server, tool) in cases {
        let expected = QualifiedToolName::new(server, tool);
        let parsed: QualifiedToolName = serde_json::from_str(json).expect("from_str");
        assert_eq!(parsed, expected, "{json}");
        assert_eq!(parsed.server_key(), server);
        assert_eq!(parsed.tool_name(), tool);

        let canonical = format!("{server}:{tool}");
        let encoded = serde_json::to_string(&parsed).expect("to_string");
        assert_eq!(encoded, serde_json::to_string(&canonical).unwrap());
        let mut writer = Vec::new();
        serde_json::to_writer(&mut writer, &parsed).expect("to_writer");
        assert_eq!(writer, encoded.as_bytes());

        let from_val: QualifiedToolName =
            serde_json::from_value(serde_json::json!(canonical)).expect("from_value");
        assert_eq!(from_val, expected);

        let from_rdr: QualifiedToolName =
            serde_json::from_reader(json.as_bytes()).expect("from_reader");
        assert_eq!(from_rdr, expected);

        let from_bytes = QualifiedToolName::deserialize(BytesDeserializer::<ValueError>::new(
            canonical.as_bytes(),
        ))
        .expect("from_bytes");
        assert_eq!(from_bytes, expected);
    }

    for missing_colon in [r#""no_colon""#, r#""""#] {
        let err = serde_json::from_str::<QualifiedToolName>(missing_colon)
            .expect_err("missing colon must fail");
        assert!(
            err.to_string().contains("expected format: server:tool"),
            "{missing_colon}: {err}"
        );
    }

    let bad_bytes_colon =
        QualifiedToolName::deserialize(BytesDeserializer::<ValueError>::new(b"no_colon"))
            .expect_err("bytes without colon must fail");
    assert!(
        bad_bytes_colon
            .to_string()
            .contains("expected format: server:tool"),
        "{bad_bytes_colon}"
    );

    let bad_utf8 =
        QualifiedToolName::deserialize(BytesDeserializer::<ValueError>::new(&[0xff, b':', b't']))
            .expect_err("invalid UTF-8 bytes must fail");
    assert!(bad_utf8.to_string().contains("a string"), "{bad_utf8}");

    for non_string in ["123", "null", "true", "[]", "{}"] {
        let err = serde_json::from_str::<QualifiedToolName>(non_string)
            .expect_err("non-string must fail");
        assert!(err.to_string().contains("a string"), "{non_string}: {err}");
    }
}
