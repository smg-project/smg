use std::{borrow::Cow, fmt::Write as _};

use smg_worker::inference_pool::InferencePoolKey;

use super::*;

#[test]
fn unscoped_key_borrows_model_id_unchanged() {
    for model_id in [
        "meta-llama/Llama-3.1-8B:lora",
        // Lowercase org/model matches RFC 1123 `{ns}/{name}`; without `\x1f`
        // it must still parse as unscoped.
        "meta-llama/llama-3",
        "llama-3",
    ] {
        let key = scoped_tree_model_key(None, model_id);
        assert!(matches!(key, Cow::Borrowed(_)));
        assert!(std::ptr::eq(key.as_ptr(), model_id.as_ptr()));
        assert_eq!(key.as_ref(), model_id);
        assert_eq!(
            parse_scoped_tree_model_key(&key),
            ParsedTreeModelKey::Unscoped(model_id)
        );

        let view = ScopedTreeModelKey::new(None, model_id);
        assert_eq!(view.to_string(), model_id);
        assert!(matches!(view.to_cow(), Cow::Borrowed(_)));
    }
}

#[test]
fn scoped_key_round_trips_and_isolates_pools_sharing_model_id() {
    let pools = [
        InferencePoolKey::new("ml-serving", "llama3-stable").unwrap(),
        InferencePoolKey::new("ml-serving", "llama3-canary").unwrap(),
        InferencePoolKey::new("prod", "llama3.v2.canary").unwrap(),
    ];

    for model_id in [
        "meta-llama/Llama-3.1-8B:lora",
        "Qwen/Qwen2.5-72B-Instruct",
        "org/model.v2:adapter@rev1",
    ] {
        let unscoped = scoped_tree_model_key(None, model_id);
        let scoped: Vec<_> = pools
            .iter()
            .map(|p| scoped_tree_model_key(Some(p), model_id))
            .collect();

        for (pool, key) in pools.iter().zip(&scoped) {
            assert!(matches!(key, Cow::Owned(_)));
            assert_eq!(
                key.as_ref(),
                format!("{pool}{POOL_MODEL_SEPARATOR}{model_id}")
            );
            assert_ne!(key, &unscoped);
            assert_eq!(
                parse_scoped_tree_model_key(key),
                ParsedTreeModelKey::Scoped {
                    pool: pool.clone(),
                    model_id
                }
            );
        }
        assert_ne!(scoped[0], scoped[1]);
        assert_ne!(scoped[0], scoped[2]);
        assert_ne!(scoped[1], scoped[2]);
    }
}

#[test]
fn scoped_view_formats_into_reused_buffer() {
    let pool = InferencePoolKey::new("ml-serving", "llama3-stable").unwrap();
    let model_id = "meta-llama/Llama-3.1-8B:lora";
    let view = ScopedTreeModelKey::new(Some(&pool), model_id);
    assert_eq!(view.pool(), Some(&pool));
    assert_eq!(view.model_id(), model_id);

    let mut buf = String::with_capacity(64);
    for _ in 0..3 {
        buf.clear();
        write!(buf, "{view}").unwrap();
        assert_eq!(buf, scoped_tree_model_key(Some(&pool), model_id));
    }
    assert_eq!(view.to_cow(), scoped_tree_model_key(Some(&pool), model_id));
    assert_eq!(
        parse_scoped_tree_model_key(&buf),
        ParsedTreeModelKey::Scoped {
            pool: pool.clone(),
            model_id
        }
    );
}

#[test]
fn parse_reports_malformed_scoped_keys_without_stripping() {
    for raw in [
        format!("Upper/pool{POOL_MODEL_SEPARATOR}llama3"),
        format!("no-slash{POOL_MODEL_SEPARATOR}llama3"),
        format!("a/b/c{POOL_MODEL_SEPARATOR}llama3"),
        format!("{POOL_MODEL_SEPARATOR}llama3"),
        format!("ml-serving/llama3-stable{POOL_MODEL_SEPARATOR}"),
    ] {
        assert_eq!(
            parse_scoped_tree_model_key(&raw),
            ParsedTreeModelKey::Malformed(raw.as_str())
        );
    }
}

#[test]
fn model_suffix_containing_separator_round_trips() {
    let pool = InferencePoolKey::new("ml-serving", "llama3-stable").unwrap();
    let model_id = format!("odd{POOL_MODEL_SEPARATOR}model");
    let key = scoped_tree_model_key(Some(&pool), &model_id);
    assert_eq!(
        parse_scoped_tree_model_key(&key),
        ParsedTreeModelKey::Scoped {
            pool,
            model_id: model_id.as_str()
        }
    );
}
