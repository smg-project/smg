use super::*;
use crate::string_tree::NODE_WEIGHT;

fn tenant(name: &str) -> TenantId {
    TenantId::from(name)
}

#[test]
fn a_models_tree_is_made_once_and_a_lookup_makes_none() {
    let trees = ModelTrees::new(4);
    assert!(trees.string_tree("a").is_none());
    assert!(trees.token_tree("a").is_none());
    assert_eq!(
        (trees.string_tree_count(), trees.token_tree_count()),
        (0, 0)
    );

    let string = trees.string_tree_or_new("a");
    assert!(Arc::ptr_eq(&string, &trees.string_tree_or_new("a")));
    assert!(Arc::ptr_eq(&string, &trees.string_tree("a").unwrap()));
    assert!(!Arc::ptr_eq(&string, &trees.string_tree_or_new("b")));
    assert_eq!(
        (trees.string_tree_count(), trees.token_tree_count()),
        (2, 0)
    );

    let token = trees.token_tree_or_new("a");
    assert!(Arc::ptr_eq(&token, &trees.token_tree_or_new("a")));
    assert!(Arc::ptr_eq(&token, &trees.token_tree("a").unwrap()));
    assert_eq!(token.page_size(), 4);
    assert_eq!(ModelTrees::new(0).token_tree_or_new("a").page_size(), 1);
}

#[test]
fn every_models_token_tree_is_handed_out_and_no_string_tree() {
    let trees = ModelTrees::new(4);
    assert!(trees.token_trees().is_empty());
    trees.string_tree_or_new("c");
    let made = [trees.token_tree_or_new("a"), trees.token_tree_or_new("b")];

    let handed = trees.token_trees();
    assert_eq!(handed.len(), 2);
    for tree in &made {
        assert!(handed.iter().any(|other| Arc::ptr_eq(other, tree)));
    }
}

#[test]
fn every_models_string_tree_is_handed_out_and_no_token_tree() {
    let trees = ModelTrees::new(4);
    assert!(trees.string_trees().is_empty());
    trees.token_tree_or_new("c");
    let made = [trees.string_tree_or_new("a"), trees.string_tree_or_new("b")];

    let handed = trees.string_trees();
    assert_eq!(handed.len(), 2);
    for tree in &made {
        assert!(handed.iter().any(|other| Arc::ptr_eq(other, tree)));
    }
}

#[test]
fn a_new_tenant_stands_at_the_root_of_its_models_string_tree() {
    let trees = ModelTrees::new(4);
    trees.add_tenant("a", "w1");

    let string = trees.string_tree("a").unwrap();
    assert_eq!(string.match_prefix_with_counts("any").tenant.as_ref(), "w1");
    assert_eq!(string.get_tenant_char_count().get("w1"), Some(&0));
    let token = trees.token_tree("a").unwrap();
    assert!(token.get_tenant_token_counts().is_empty());
    assert!(trees.string_tree("b").is_none());
}

#[test]
fn a_removal_takes_the_named_tenants_from_the_named_models_alone() {
    let trees = ModelTrees::new(2);
    for model in ["a", "b"] {
        for worker in ["w1", "w2", "w3", "w4"] {
            trees
                .string_tree_or_new(model)
                .insert_text("shared", worker);
            trees
                .token_tree_or_new(model)
                .insert_tokens(&[1, 2], worker);
        }
    }

    trees.remove_tenants_from_model("a", &[tenant("w1"), tenant("w2")]);
    trees.remove_tenant(&tenant("w3"));
    trees.remove_tenants_from_model("c", &[tenant("w4")]);
    assert!(trees.string_tree("c").is_none() && trees.token_tree("c").is_none());

    for (model, left) in [("a", vec!["w4"]), ("b", vec!["w1", "w2", "w4"])] {
        let mut chars: Vec<_> = trees
            .string_tree(model)
            .unwrap()
            .get_tenant_char_count()
            .into_iter()
            .collect();
        let mut tokens: Vec<_> = trees
            .token_tree(model)
            .unwrap()
            .get_tenant_token_counts()
            .into_iter()
            .collect();
        chars.sort();
        tokens.sort();
        let sized = |size: usize| -> Vec<(String, usize)> {
            left.iter()
                .map(|worker| (worker.to_string(), size))
                .collect()
        };
        assert_eq!(chars, sized(6 + NODE_WEIGHT), "model {model}");
        assert_eq!(tokens, sized(2), "model {model}");
    }
}

#[test]
fn an_eviction_bounds_every_tree_and_hands_each_over_once_bounded() {
    let trees = ModelTrees::new(2);
    for model in ["a", "b"] {
        let string = trees.string_tree_or_new(model);
        string.insert_text("first prompt", "w1");
        string.insert_text("second prompt", "w2");
        let token = trees.token_tree_or_new(model);
        token.insert_tokens(&[1, 2, 3, 4], "w1");
        token.insert_tokens(&[5, 6, 7, 8], "w2");
    }
    trees.string_tree_or_new("c").insert_text("short", "w1");

    let mut strings = Vec::new();
    trees.evict_string_trees(13 + NODE_WEIGHT, |model, tree| {
        strings.push((model.to_string(), tree.total_char_size()));
    });
    strings.sort();
    let named = |sizes: [(&str, usize); 3]| {
        sizes.map(|(model, chars)| (model.to_string(), chars + NODE_WEIGHT))
    };
    assert_eq!(strings, named([("a", 13), ("b", 13), ("c", 5)]));

    let mut tokens = Vec::new();
    trees.evict_token_trees(4, |model, tree| {
        tokens.push((model.to_string(), tree.total_token_size()));
    });
    tokens.sort();
    assert_eq!(tokens, [("a".to_string(), 4), ("b".to_string(), 4)]);
    assert_eq!(
        trees.string_tree("a").unwrap().total_char_size(),
        13 + NODE_WEIGHT
    );
}

#[test]
fn remove_tenant_where_preserves_kept_models_and_purges_others() {
    let trees = ModelTrees::new(2);
    for model in [
        "kept",
        "purged-both",
        "purged-string-only",
        "purged-token-only",
    ] {
        if model != "purged-token-only" {
            for worker in ["w1", "w2"] {
                trees
                    .string_tree_or_new(model)
                    .insert_text("prompt", worker);
            }
        }
        if model != "purged-string-only" {
            for worker in ["w1", "w2"] {
                trees
                    .token_tree_or_new(model)
                    .insert_tokens(&[1, 2], worker);
            }
        }
    }

    trees.remove_tenant_where(&tenant("w1"), |model| model == "kept");

    let kept_strings = trees.string_tree("kept").unwrap().get_tenant_char_count();
    let kept_tokens = trees.token_tree("kept").unwrap().get_tenant_token_counts();
    assert_eq!(
        kept_strings.get("w1"),
        Some(&(6 + NODE_WEIGHT)),
        "kept model string tree must retain w1"
    );
    assert_eq!(
        kept_tokens.get("w1"),
        Some(&2),
        "kept model token tree must retain w1"
    );
    assert_eq!(kept_strings.get("w2"), Some(&(6 + NODE_WEIGHT)));
    assert_eq!(kept_tokens.get("w2"), Some(&2));

    for model in ["purged-both", "purged-string-only"] {
        let chars = trees.string_tree(model).unwrap().get_tenant_char_count();
        assert_eq!(
            chars.get("w1"),
            None,
            "string tree for {model} must purge w1"
        );
        assert_eq!(chars.get("w2"), Some(&(6 + NODE_WEIGHT)));
    }
    for model in ["purged-both", "purged-token-only"] {
        let tokens = trees.token_tree(model).unwrap().get_tenant_token_counts();
        assert_eq!(
            tokens.get("w1"),
            None,
            "token tree for {model} must purge w1"
        );
        assert_eq!(tokens.get("w2"), Some(&2));
    }

    trees.remove_tenant_where(&tenant("w2"), |model| {
        let _ = trees.string_tree_or_new(&format!("reentrant-{model}"));
        let _ = trees.token_tree_or_new(&format!("reentrant-{model}"));
        true
    });
    assert_eq!(
        trees
            .string_tree("purged-both")
            .unwrap()
            .get_tenant_char_count()
            .get("w2"),
        Some(&(6 + NODE_WEIGHT)),
        "keeping all models must leave every tree untouched"
    );
}
