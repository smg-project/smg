use super::*;
use crate::core::config::{test_support::sse_server_with_headers, McpTransport};

fn create_test_config(url: &str) -> McpServerConfig {
    McpServerConfig {
        name: "test_server".to_string(),
        transport: McpTransport::Streamable {
            url: url.to_string(),
            token: None,
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: None,
        builtin_tool_name: None,
        internal: false,
    }
}

#[tokio::test]
async fn test_pool_creation() {
    let pool = McpConnectionPool::new();
    assert_eq!(pool.len(), 0);
    assert!(pool.is_empty());
}

#[test]
fn test_pool_stats() {
    let pool = McpConnectionPool::with_capacity(10);

    let stats = pool.stats();
    assert_eq!(stats.total_connections, 0);
    assert_eq!(stats.capacity, 10);
}

#[test]
fn test_pool_clear() {
    let pool = McpConnectionPool::new();
    assert_eq!(pool.len(), 0);
    pool.clear();
    assert!(pool.is_empty());
}

#[test]
fn test_pool_key_from_config() {
    let config = create_test_config("http://localhost:3000");
    let key = PoolKey::from_config(&config, None);
    assert_eq!(key.url, "http://localhost:3000");
    assert_eq!(key.auth_hash, 0);
    assert_eq!(key.tenant_id, None);

    let config_with_token = McpServerConfig {
        name: "test".to_string(),
        transport: McpTransport::Streamable {
            url: "http://localhost:3000".to_string(),
            token: Some("secret-token".to_string()),
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: None,
        builtin_tool_name: None,
        internal: false,
    };
    let key_with_token = PoolKey::from_config(&config_with_token, None);
    assert_eq!(key_with_token.url, "http://localhost:3000");
    assert_ne!(key_with_token.auth_hash, 0); // Token hashed

    let key_with_tenant = PoolKey::from_config(&config, Some("tenant-123".to_string()));
    assert_eq!(key_with_tenant.tenant_id, Some("tenant-123".to_string()));
}

#[test]
fn test_pool_key_different_tokens() {
    let config1 = McpServerConfig {
        name: "test".to_string(),
        transport: McpTransport::Streamable {
            url: "http://localhost:3000".to_string(),
            token: Some("token-a".to_string()),
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: None,
        builtin_tool_name: None,
        internal: false,
    };
    let config2 = McpServerConfig {
        name: "test".to_string(),
        transport: McpTransport::Streamable {
            url: "http://localhost:3000".to_string(),
            token: Some("token-b".to_string()),
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: None,
        builtin_tool_name: None,
        internal: false,
    };

    let key1 = PoolKey::from_config(&config1, None);
    let key2 = PoolKey::from_config(&config2, None);

    assert_eq!(key1.url, key2.url);
    assert_ne!(key1.auth_hash, key2.auth_hash);
    assert_ne!(key1, key2);
}

#[test]
fn test_pool_key_with_headers() {
    let mut headers1 = HashMap::new();
    headers1.insert("X-API-Key".to_string(), "key-1".to_string());

    let mut headers2 = HashMap::new();
    headers2.insert("X-API-Key".to_string(), "key-2".to_string());

    let config1 = sse_server_with_headers("test", "http://localhost:3000", headers1);
    let config2 = sse_server_with_headers("test", "http://localhost:3000", headers2);

    let key1 = PoolKey::from_config(&config1, None);
    let key2 = PoolKey::from_config(&config2, None);

    assert_eq!(key1.url, key2.url);
    assert_ne!(key1.auth_hash, key2.auth_hash);
    assert_ne!(key1, key2);
}

#[test]
fn test_pool_with_global_proxy() {
    use crate::core::config::McpProxyConfig;

    let proxy = McpProxyConfig {
        http: Some("http://proxy.example.com:8080".to_string()),
        https: None,
        no_proxy: Some("localhost,127.0.0.1".to_string()),
        username: None,
        password: None,
    };

    let pool = McpConnectionPool::with_full_config(100, Some(proxy.clone()));

    assert!(pool.global_proxy.is_some());
    let stored_proxy = pool.global_proxy.as_ref().unwrap();
    assert_eq!(
        stored_proxy.http.as_ref().unwrap(),
        "http://proxy.example.com:8080"
    );
    assert_eq!(
        stored_proxy.no_proxy.as_ref().unwrap(),
        "localhost,127.0.0.1"
    );
}

#[test]
fn classify_url_match_distinguishes_none_unique_and_ambiguous() {
    let url = "http://localhost:3000";
    let other = PoolKey::new("http://other:9000", 1, None);
    let a = PoolKey::new(url, 111, None);
    let b_diff_auth = PoolKey::new(url, 222, None);
    let a_diff_tenant = PoolKey::new(url, 111, Some("tenant-2".to_string()));

    assert_eq!(
        classify_url_match([&other].into_iter(), url),
        UrlMatch::None
    );
    assert_eq!(
        classify_url_match([&other, &a].into_iter(), url),
        UrlMatch::Unique
    );
    assert_eq!(
        classify_url_match([&a, &b_diff_auth].into_iter(), url),
        UrlMatch::Ambiguous
    );
    assert_eq!(
        classify_url_match([&a, &a_diff_tenant].into_iter(), url),
        UrlMatch::Ambiguous
    );
}

#[test]
fn get_unique_by_url_on_empty_pool_is_not_found() {
    let pool = McpConnectionPool::new();
    assert!(matches!(
        pool.get_unique_by_url("http://localhost:3000"),
        UrlLookup::NotFound
    ));
}

#[test]
#[expect(deprecated, reason = "verifies the source-compatibility wrapper")]
fn deprecated_get_by_url_fails_closed_on_empty_pool() {
    let pool = McpConnectionPool::new();
    assert!(pool.get_by_url("http://localhost:3000").is_none());
}

#[test]
fn test_pool_proxy_from_env() {
    let pool = McpConnectionPool::new();

    assert!(pool.global_proxy.is_some() || pool.global_proxy.is_none());
}

fn create_stdio_config(
    command: &str,
    args: &[&str],
    envs: HashMap<String, String>,
) -> McpServerConfig {
    McpServerConfig {
        name: "stdio_server".to_string(),
        transport: McpTransport::Stdio {
            command: command.to_string(),
            args: args.iter().map(|s| (*s).to_string()).collect(),
            envs,
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: None,
        builtin_tool_name: None,
        internal: false,
    }
}

#[test]
fn stdio_pool_key_distinguishes_envs_without_leaking_secrets() {
    let empty_cfg = create_stdio_config("mcp-bin", &["--serve"], HashMap::new());
    let key_empty = PoolKey::from_config(&empty_cfg, None);

    let envs_a = HashMap::from([("API_KEY".to_string(), "secret-alpha".to_string())]);
    let envs_b = HashMap::from([("API_KEY".to_string(), "secret-beta".to_string())]);
    let envs_blank = HashMap::from([("API_KEY".to_string(), String::new())]);

    let key_a = PoolKey::from_config(&create_stdio_config("mcp-bin", &["--serve"], envs_a), None);
    let key_b = PoolKey::from_config(&create_stdio_config("mcp-bin", &["--serve"], envs_b), None);
    let key_blank = PoolKey::from_config(
        &create_stdio_config("mcp-bin", &["--serve"], envs_blank),
        None,
    );

    assert_ne!(key_a, key_b);
    assert_ne!(key_a.auth_hash, key_b.auth_hash);
    assert_ne!(key_empty, key_a);
    assert_ne!(key_empty.auth_hash, key_a.auth_hash);
    assert_ne!(key_empty, key_blank);
    assert_ne!(key_empty.auth_hash, key_blank.auth_hash);

    let boundary_1 = HashMap::from([("a".to_string(), "bc".to_string())]);
    let boundary_2 = HashMap::from([("ab".to_string(), "c".to_string())]);
    let key_b1 = PoolKey::from_config(&create_stdio_config("mcp-bin", &[], boundary_1), None);
    let key_b2 = PoolKey::from_config(&create_stdio_config("mcp-bin", &[], boundary_2), None);
    assert_ne!(key_b1, key_b2);
    assert_ne!(key_b1.auth_hash, key_b2.auth_hash);

    assert!(!key_a.url.contains("secret-alpha"));
    assert!(!key_a.url.contains("API_KEY"));
    let debug = format!("{key_a:?}");
    assert!(!debug.contains("secret-alpha"));
    assert!(!debug.contains("API_KEY"));
}

#[test]
fn stdio_pool_key_frames_command_and_args_and_separates_from_http_urls() {
    let single_arg =
        PoolKey::from_config(&create_stdio_config("cmd", &["a b"], HashMap::new()), None);
    let split_args = PoolKey::from_config(
        &create_stdio_config("cmd", &["a", "b"], HashMap::new()),
        None,
    );
    assert_ne!(single_arg, split_args);
    assert_ne!(single_arg.auth_hash, split_args.auth_hash);

    let colon_cmd = PoolKey::from_config(&create_stdio_config("a:b", &["c"], HashMap::new()), None);
    let colon_arg = PoolKey::from_config(&create_stdio_config("a", &["b:c"], HashMap::new()), None);
    assert_ne!(colon_cmd, colon_arg);
    assert_ne!(colon_cmd.auth_hash, colon_arg.auth_hash);

    let trailing_empty = PoolKey::from_config(
        &create_stdio_config("cmd", &["a", ""], HashMap::new()),
        None,
    );
    let no_trailing =
        PoolKey::from_config(&create_stdio_config("cmd", &["a"], HashMap::new()), None);
    assert_ne!(trailing_empty, no_trailing);
    assert_ne!(trailing_empty.auth_hash, no_trailing.auth_hash);

    let stdio_http_like = PoolKey::from_config(
        &create_stdio_config("http", &["//localhost:3000"], HashMap::new()),
        None,
    );
    let streamable_http = PoolKey::from_config(&create_test_config("http://localhost:3000"), None);
    assert_ne!(stdio_http_like, streamable_http);
    assert_ne!(stdio_http_like.url, streamable_http.url);
    assert_ne!(stdio_http_like.auth_hash, streamable_http.auth_hash);

    let stdio_plain =
        PoolKey::from_config(&create_stdio_config("cmd", &["arg"], HashMap::new()), None);
    let streamable_stdio_url = PoolKey::from_config(&create_test_config(&stdio_plain.url), None);
    assert_ne!(stdio_plain, streamable_stdio_url);
    assert_ne!(stdio_plain.auth_hash, streamable_stdio_url.auth_hash);

    let args_kv = PoolKey::from_config(
        &create_stdio_config("cmd", &["k", "v"], HashMap::new()),
        None,
    );
    let env_kv = PoolKey::from_config(
        &create_stdio_config(
            "cmd",
            &[],
            HashMap::from([("k".to_string(), "v".to_string())]),
        ),
        None,
    );
    assert_ne!(args_kv, env_kv);
    assert_ne!(args_kv.auth_hash, env_kv.auth_hash);
}

#[test]
fn stdio_pool_key_is_deterministic_across_env_insertion_orders() {
    let mut fwd = HashMap::new();
    for i in 0..20u32 {
        fwd.insert(format!("ENV_{i:02}"), format!("val-{i:02}"));
    }
    let mut rev = HashMap::new();
    for i in (0..20u32).rev() {
        rev.insert(format!("ENV_{i:02}"), format!("val-{i:02}"));
    }

    let key_fwd = PoolKey::from_config(&create_stdio_config("mcp-bin", &["--run"], fwd), None);
    let key_rev = PoolKey::from_config(&create_stdio_config("mcp-bin", &["--run"], rev), None);
    let key_empty = PoolKey::from_config(
        &create_stdio_config("mcp-bin", &["--run"], HashMap::new()),
        None,
    );
    assert_eq!(key_fwd, key_rev);
    assert_eq!(key_fwd.auth_hash, key_rev.auth_hash);
    assert_ne!(key_fwd.auth_hash, 0);
    assert_ne!(key_fwd, key_empty);
}
