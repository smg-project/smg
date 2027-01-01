use std::{collections::BTreeSet, path::Path};

use serde_json::Value;

use crate::traits::TokenIdType;

fn eos_id(value: &Value) -> Option<TokenIdType> {
    value.as_u64().and_then(|id| TokenIdType::try_from(id).ok())
}

fn collect_eos_ids(cfg: &Value, ids: &mut BTreeSet<TokenIdType>) {
    match cfg.get("eos_token_id") {
        Some(Value::Array(arr)) => {
            for v in arr {
                if let Some(id) = eos_id(v) {
                    ids.insert(id);
                }
            }
        }
        Some(v) => {
            if let Some(id) = eos_id(v) {
                ids.insert(id);
            }
        }
        None => {}
    }
}

/// Models may define different EOS ids in config.json and generation_config.json; both are merged,
/// as the serving engines do.
pub fn load_eos_token_ids(dir: &Path) -> Vec<TokenIdType> {
    let mut ids = BTreeSet::new();

    for filename in ["config.json", "generation_config.json"] {
        if let Ok(content) = std::fs::read_to_string(dir.join(filename)) {
            if let Ok(cfg) = serde_json::from_str::<Value>(&content) {
                collect_eos_ids(&cfg, &mut ids);
            }
        }
    }

    ids.into_iter().collect()
}

/// Engine grammars for structured outputs terminate on the tokenizer's eos, which can differ from
/// the config files' id, so the stop decoder must know it too.
pub fn with_tokenizer_eos(
    mut ids: Vec<TokenIdType>,
    eos_id: Option<TokenIdType>,
) -> Vec<TokenIdType> {
    if let Some(id) = eos_id {
        if !ids.contains(&id) {
            ids.push(id);
            ids.sort_unstable();
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collect_single_int() {
        let cfg: Value = serde_json::from_str(r#"{"eos_token_id": 42}"#).unwrap();
        let mut ids = BTreeSet::new();
        collect_eos_ids(&cfg, &mut ids);
        assert_eq!(ids.into_iter().collect::<Vec<_>>(), vec![42]);
    }

    #[test]
    fn test_collect_array() {
        let cfg: Value = serde_json::from_str(r#"{"eos_token_id": [10, 20, 30]}"#).unwrap();
        let mut ids = BTreeSet::new();
        collect_eos_ids(&cfg, &mut ids);
        assert_eq!(ids.into_iter().collect::<Vec<_>>(), vec![10, 20, 30]);
    }

    #[test]
    fn test_collect_missing_field() {
        let cfg: Value = serde_json::from_str(r#"{"model_type": "llama"}"#).unwrap();
        let mut ids = BTreeSet::new();
        collect_eos_ids(&cfg, &mut ids);
        assert!(ids.is_empty());
    }

    #[test]
    fn test_merge_deduplicates() {
        let mut ids = BTreeSet::new();
        let cfg1: Value = serde_json::from_str(r#"{"eos_token_id": 100}"#).unwrap();
        let cfg2: Value = serde_json::from_str(r#"{"eos_token_id": [100, 200]}"#).unwrap();
        collect_eos_ids(&cfg1, &mut ids);
        collect_eos_ids(&cfg2, &mut ids);
        assert_eq!(ids.into_iter().collect::<Vec<_>>(), vec![100, 200]);
    }

    #[test]
    fn test_load_from_nonexistent_dir() {
        let ids = load_eos_token_ids(Path::new("/nonexistent/path"));
        assert!(ids.is_empty());
    }

    #[test]
    fn test_with_tokenizer_eos_adds_missing_id_sorted() {
        assert_eq!(
            with_tokenizer_eos(vec![163586], Some(163585)),
            vec![163585, 163586]
        );
    }

    #[test]
    fn test_with_tokenizer_eos_is_idempotent_and_optional() {
        assert_eq!(with_tokenizer_eos(vec![2, 7], Some(7)), vec![2, 7]);
        assert_eq!(with_tokenizer_eos(vec![2, 7], None), vec![2, 7]);
        assert_eq!(with_tokenizer_eos(Vec::new(), Some(1)), vec![1]);
    }

    #[test]
    fn test_collect_ignores_u32_overflow_and_non_u32_values_while_keeping_bounds() {
        for raw in [
            r#"{"eos_token_id": 4294967296}"#,
            r#"{"eos_token_id": 4294967298}"#,
            r#"{"eos_token_id": 18446744073709551615}"#,
            r#"{"eos_token_id": -1}"#,
            r#"{"eos_token_id": 1.5}"#,
            r#"{"eos_token_id": "42"}"#,
            r#"{"eos_token_id": null}"#,
        ] {
            let cfg: Value = serde_json::from_str(raw).unwrap();
            let mut ids = BTreeSet::new();
            collect_eos_ids(&cfg, &mut ids);
            assert!(ids.is_empty(), "expected empty for {raw}, got {ids:?}");
        }

        let mixed: Value = serde_json::from_str(
            r#"{"eos_token_id": [0, 10, 4294967295, 4294967296, 18446744073709551615, -1, 1.5, "99"]}"#,
        )
        .unwrap();
        let mut ids = BTreeSet::new();
        collect_eos_ids(&mixed, &mut ids);
        assert_eq!(ids.into_iter().collect::<Vec<_>>(), vec![0, 10, u32::MAX]);
    }

    #[test]
    fn test_load_eos_token_ids_ignores_out_of_range_ids_across_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"eos_token_id": 4294967296}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"eos_token_id": [2, 4294967297, 4294967295]}"#,
        )
        .unwrap();
        assert_eq!(load_eos_token_ids(dir.path()), vec![2, u32::MAX]);
    }
}
