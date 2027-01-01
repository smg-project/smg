use super::*;

#[test]
fn malformed_or_ambiguous_preloaded_adapters_fail_startup() {
    for paths in [
        serde_json::json!(["unresolved-cli-argument"]),
        serde_json::json!([{"lora_id": "id", "lora_name": "name"}]),
        serde_json::json!([{"lora_id": "", "lora_name": "name", "lora_path": "path"}]),
        serde_json::json!([
            {"lora_id": "id-a", "lora_name": "name", "lora_path": "path"},
            {"lora_id": "id-b", "lora_name": "id-a", "lora_path": "other"},
        ]),
        serde_json::json!([
            {"lora_id": "id-a", "lora_name": "id-b", "lora_path": "/p1"},
            {"lora_id": "id-b", "lora_name": "name-b", "lora_path": "/p2"},
        ]),
        serde_json::json!([
            {"lora_id": "id-a", "lora_name": "shared", "lora_path": "/p1"},
            {"lora_id": "id-b", "lora_name": "shared", "lora_path": "/p2"},
        ]),
        serde_json::json!([
            {"lora_id": "id-a", "lora_name": "name-a", "lora_path": "/p1"},
            {"lora_id": "id-a", "lora_name": "name-b", "lora_path": "/p2"},
        ]),
        serde_json::json!([
            {"lora_id": "id-a", "lora_name": "name-a", "lora_path": "/p1"},
            {"lora_id": "id-a", "lora_name": "name-a", "lora_path": "/p1"},
        ]),
        serde_json::json!([
            {"lora_id": "same", "lora_name": "same", "lora_path": "/p1"},
            {"lora_id": "same", "lora_name": "same", "lora_path": "/p2"},
        ]),
    ] {
        let args = serde_json::json!({"enable_lora": true, "lora_paths": paths});
        assert!(matches!(
            PreloadedLoras::from_server_args(&args.to_string()),
            Err(ServicerError::InvalidConfig(_))
        ));
    }
}

#[test]
fn valid_preloaded_adapters_resolve_by_name_and_id_without_duplicates() {
    for blank in ["", "   "] {
        let empty = PreloadedLoras::from_server_args(blank).unwrap();
        assert!(empty.adapters.is_empty());
        assert!(empty.resolve("any").is_err());
    }

    let args = serde_json::json!({
        "enable_lora": true,
        "lora_paths": [
            {"lora_id": "id-a", "lora_name": "name-a", "lora_path": "/p1", "pinned": true},
            {"lora_id": "same", "lora_name": "same", "lora_path": "/p2"},
        ],
    });
    let loras = PreloadedLoras::from_server_args(&args.to_string()).unwrap();
    assert_eq!(loras.adapters.len(), 2);
    assert_eq!(loras.resolve("name-a").unwrap(), "id-a");
    assert_eq!(loras.resolve("id-a").unwrap(), "id-a");
    assert_eq!(loras.resolve("same").unwrap(), "same");
    assert_eq!(loras.resolve("").unwrap(), "");

    let disabled_empty = serde_json::json!({"enable_lora": false, "lora_paths": null});
    let empty = PreloadedLoras::from_server_args(&disabled_empty.to_string()).unwrap();
    assert!(empty.adapters.is_empty());

    let enabled_empty = serde_json::json!({"enable_lora": true, "lora_paths": []});
    assert!(PreloadedLoras::from_server_args(&enabled_empty.to_string())
        .unwrap()
        .adapters
        .is_empty());

    let disabled_with_adapter = serde_json::json!({
        "enable_lora": false,
        "lora_paths": [{"lora_id": "id-a", "lora_name": "name-a", "lora_path": "/p1"}],
    });
    assert!(matches!(
        PreloadedLoras::from_server_args(&disabled_with_adapter.to_string()),
        Err(ServicerError::InvalidConfig(_))
    ));
}
