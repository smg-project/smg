use super::{
    backslash_hides_userinfo, redact_http_urls_in_text, redact_urls_in_text, redacted_url,
};

#[test]
fn a_plain_url_reads_byte_for_byte() {
    for plain in [
        "https://api.example.com",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1/messages",
        "http://Worker:3000/",
        "https://example.com/users/@alice",
        "wss://host/v1/realtime",
        "127.0.0.1:8000",
        "search-server",
        "",
    ] {
        let shown = redacted_url(plain);
        assert!(matches!(shown, std::borrow::Cow::Borrowed(_)), "{plain}");
        assert_eq!(shown, plain);
    }
}

#[test]
fn a_userinfo_is_masked_whole_and_a_query_is_cut() {
    for (url, masked) in [
        (
            "https://user:secret@127.0.0.1:1/v1/messages",
            "https://***@127.0.0.1:1/v1/messages",
        ),
        ("https://api-token@host:8000", "https://***@host:8000"),
        ("https://tok-123:x-oauth-basic@host", "https://***@host"),
        (
            "wss://user:secret@127.0.0.1:1/v1/realtime?model=m",
            "wss://***@127.0.0.1:1/v1/realtime",
        ),
        ("http://user:secret@host:8000/", "http://***@host:8000"),
        ("http://host:8000/v1?token=secret", "http://host:8000/v1"),
        ("http://host:8000/v1#secret", "http://host:8000/v1"),
        ("http://host:8000/?x=1", "http://host:8000"),
        ("user:secret@host/sse", "***@host/sse"),
        ("host/x?next=http://user:secret@y", "host/x"),
        ("https:///user:secret@host/sse", "https://***@host/sse"),
        (
            "https://///user:secret@host/sse?api_key=secret",
            "https://***@host/sse",
        ),
        ("https://\\user:secret@host/sse", "https://***@host/sse"),
        ("https:///user:secret@host:99999/sse", "<redacted-url>"),
        ("custom:///user:secret@host/sse", "<redacted-url>"),
        ("https:/user:secret@host/sse", "https://***@host/sse"),
        ("https:/user:secret@host:99999/sse", "<redacted-url>"),
        ("https://ACME\\alice:secret@host/sse", "<redacted-url>"),
        (
            "https://ACME\\alice:secret@host/sse?api_key=secret",
            "<redacted-url>",
        ),
        ("https://user:p@ss\\word@host/sse", "<redacted-url>"),
        ("https://user:1234\\secret@host/sse", "<redacted-url>"),
        ("https://\\ACME\\alice:secret@host/sse", "<redacted-url>"),
        ("https:ACME\\alice:secret@host/sse", "<redacted-url>"),
    ] {
        let shown = redacted_url(url);
        assert_eq!(shown, masked, "{url}");
        for credential in [
            "secret",
            "user",
            "alice",
            "ACME",
            "word",
            "api-token",
            "tok-123",
            "x-oauth-basic",
        ] {
            assert!(!shown.contains(credential), "{url} -> {shown}");
        }
    }
}

#[test]
fn text_without_credentialed_urls_borrows_unchanged() {
    for plain in [
        "",
        "search-server",
        "team@v2",
        "connection refused",
        "bare :// separator",
        "123://user:secret@not-a-scheme",
        "error sending request for url (http://127.0.0.1:8080/mcp), when send initialize request",
    ] {
        let shown = redact_urls_in_text(plain);
        assert!(matches!(shown, std::borrow::Cow::Borrowed(_)), "{plain}");
        assert_eq!(shown, plain);
    }
}

#[test]
fn embedded_urls_in_error_text_are_redacted_while_delimiters_stay() {
    for (raw, expected) in [
        (
            "error sending request for url (http://user:secret@127.0.0.1:1/mcp?api_key=topsecret), when send initialize request",
            "error sending request for url (http://***@127.0.0.1:1/mcp), when send initialize request",
        ),
        (
            "error sending request for url (http://user:a)b@127.0.0.1:1/mcp?api_key=x)y), when send initialize request",
            "error sending request for url (http://***@127.0.0.1:1/mcp), when send initialize request",
        ),
        (
            "server 'https://user:secret@mcp.example.com/sse?api_key=topsecret': unsupported",
            "server 'https://***@mcp.example.com/sse': unsupported",
        ),
        (
            "server 'https:///user:secret@host/sse': unsupported",
            "server 'https://***@host/sse': unsupported",
        ),
        (
            "server 'https://ACME\\alice:secret@host/sse': unsupported",
            "server '<redacted-url>': unsupported",
        ),
        (
            "for url (http://user:secret@[::1]:8080/mcp?api_key=topsecret), next [http://user:secret@[::1]]",
            "for url (http://***@[::1]:8080/mcp), next [http://***@[::1]]",
        ),
        (
            "two: http://user:secret@h1/p,https://tok@h2/q?api_key=topsecret.",
            "two: http://***@h1/p,https://***@h2/q.",
        ),
        (
            "http://h1/a/://b,http://user:pass@h2/c",
            "http://h1/a/://b,http://***@h2/c",
        ),
        (
            "http://h1/1://b,http://user:pass@h2/c",
            "http://h1/1://b,http://***@h2/c",
        ),
        (
            "http://http://user:pass@h2/c",
            "http://http://***@h2/c",
        ),
        (
            "http://host/mcp?filter={}&api_key=secret",
            "http://host/mcp",
        ),
        (
            "{http://host/mcp?filter={}&api_key=secret}",
            "{http://host/mcp}",
        ),
        (
            "http://host/mcp?filter={}",
            "http://host/mcp",
        ),
        (
            "(see https://user:secret@host/mcp?next=https://u2:s2@other/x)",
            "(see https://***@host/mcp)",
        ),
        (
            "quoted \"https://user:secret@host/mcp?api_key=topsecret\" done",
            "quoted \"https://***@host/mcp\" done",
        ),
        (
            "1.https://user:secret@host/mcp?api_key=topsecret -https://tok@h2/x?k=secret",
            "1.https://***@host/mcp -https://***@h2/x",
        ),
        (
            "error sending request for url (http://127.0.0.1:1/mcp?x=`&api_key=secret), when send initialize request",
            "error sending request for url (http://127.0.0.1:1/mcp), when send initialize request",
        ),
        ("`http://host/a?b=1`", "`http://host/a`"),
        ("`http://user:secret@host/a`", "`http://***@host/a`"),
        (
            "`https://one/mcp?k=1`,`https://two/mcp?k=2`",
            "`https://one/mcp`,`https://two/mcp`",
        ),
        (
            "`https://user:secret@one/mcp?k=1`,`https://tok@two/mcp?api_key=topsecret`",
            "`https://***@one/mcp`,`https://***@two/mcp`",
        ),
        ("`http://host/a?k=secret,)`", "`http://host/a`"),
        (
            "`https://host/mcp?x=`&api_key=secret`",
            "`https://host/mcp`",
        ),
        (
            "`https://host/mcp?x=`&api_key=secret`,`https://two/mcp?y=`&api_key=topsecret`",
            "`https://host/mcp`,`https://two/mcp`",
        ),
        (
            "`https://host/mcp?x=`,api_key=secret`",
            "`https://host/mcp`",
        ),
        (
            "`https://user:p`secret@host/mcp`",
            "`https://***@host/mcp`",
        ),
        (
            "(`https://host/mcp?x=`&api_key=secret`), next",
            "(`https://host/mcp`), next",
        ),
    ] {
        let shown = redact_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["secret", "topsecret", "api_key", "user", "pass", "a)b", "x)y", "s2"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn whitespace_free_url_list_is_scanned_in_linear_time() {
    let raw = "a://b,".repeat(50_000);
    let started = std::time::Instant::now();
    let shown = redact_urls_in_text(&raw);
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "expected linear scan of 50_000 tokens, took {elapsed:?}"
    );
    assert!(matches!(shown, std::borrow::Cow::Borrowed(_)));
    assert_eq!(shown, raw);

    let repeated_braces = format!("{{https://a{}x", "}".repeat(50_000));
    let started = std::time::Instant::now();
    let shown = redact_http_urls_in_text(&repeated_braces);
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "expected linear scan of repeated braces, took {elapsed:?}"
    );
    assert!(matches!(shown, std::borrow::Cow::Borrowed(_)));
    assert_eq!(shown, repeated_braces);

    for (label, adversarial) in [
        ("bare http list", "http:a,".repeat(150_000)),
        ("quoted query list", "\"https://a?k=1\",".repeat(65_000)),
        (
            "alternating quoted queries",
            "'https://a?k=1',\"https://a?k=1\",".repeat(32_000),
        ),
        (
            "nested open paren with repeated braces",
            format!("{{https://a?({}x", "}".repeat(1_000_000)),
        ),
        (
            "repeated quote-comma in query",
            format!("\"https://a?{}x", "\",".repeat(500_000)),
        ),
        (
            "repeated quoted named fields",
            format!("\"https://a?{}x", "\",a=\"".repeat(200_000)),
        ),
        (
            "quoted url list with spaced tail",
            format!("{}[\"prod west\"]", "\"https://a?k=1\",".repeat(65_000)),
        ),
        (
            "quoted sibling fields before authority at",
            format!("url=\"https://a{}z=1@host", "\",k=\"x".repeat(150_000)),
        ),
        (
            "invalid host with repeated quoted sibling fields",
            format!("\"https://a:b{}@host", "\",k=\"x".repeat(150_000)),
        ),
        (
            "overflow port with repeated quoted sibling fields",
            format!("\"https://a:99999{}@host", "\",k=\"x".repeat(150_000)),
        ),
        (
            "spaced quoted sibling fields before unquoted at",
            format!("url=\"https://a{}\",z=1@host", "\",k=\"x y".repeat(120_000)),
        ),
    ] {
        let started = std::time::Instant::now();
        let _ = redact_http_urls_in_text(&adversarial);
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "expected linear scan of {label} ({} bytes), took {elapsed:?}",
            adversarial.len()
        );
    }
}

#[test]
fn http_url_scan_keeps_bare_scheme_inside_unresolved_userinfo() {
    for (raw, expected) in [
        (
            "https://alice:one;http:two@host/mcp",
            "https://***@host/mcp",
        ),
        ("wss://alice:one;http:two@host/mcp", "wss://***@host/mcp"),
        (
            "https://alice:one,https:two@host/mcp",
            "https://***@host/mcp",
        ),
        ("https:/alice:one;http:two@host/mcp", "https://***@host/mcp"),
        ("https:alice:one;http:two@host/mcp", "https://***@host/mcp"),
        (
            "https://user:p@ss;http:two@host/mcp",
            "https://***@host/mcp",
        ),
        (
            "https://alice:one;http:two@host/a,https:/bob:three@other/b",
            "https://***@host/a,https://***@other/b",
        ),
        (
            "https://host/mcp,http:bob:three@other/mcp",
            "https://host/mcp,http://***@other/mcp",
        ),
        (
            "https://one,https:/bob:three@other/mcp",
            "https://one,https://***@other/mcp",
        ),
        (
            "https://ACME\\alice:one;http:two@host/mcp",
            "<redacted-url>",
        ),
        (
            "\"https://alice:o\",http:two@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "(https://alice:o),http:two@host/mcp)",
            "(https://***@host/mcp)",
        ),
        (
            "'https://alice:o',http:two@host/mcp?api_key=secret'",
            "'https://***@host/mcp'",
        ),
        (
            "{https://alice:o},https:two@host/mcp}",
            "{https://***@host/mcp}",
        ),
        (
            "\"https://alice:80\",http:\"two@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in [
            "alice",
            "http:two",
            "https:two",
            "p@ss",
            "bob",
            "three",
            "ACME",
            "api_key",
            "secret",
        ] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn quoted_query_with_nested_scheme_strips_trailing_parameters() {
    for (raw, expected) in [
        (
            "'https://host/mcp?filter=in('a','https://two/path')&api_key=test'",
            "'https://host/mcp'",
        ),
        (
            "\"https://host/mcp?filter=in(\"a\",\"https://two/path\")&api_key=test\"",
            "\"https://host/mcp\"",
        ),
        (
            "`https://host/mcp?filter=in(`a`,`https://two/path`)&api_key=test`",
            "`https://host/mcp`",
        ),
        (
            "'https://host/mcp?filter=['a','https://two/path']&api_key=test'",
            "'https://host/mcp'",
        ),
        (
            "'https://host/mcp?a='1','https://two/path'&api_key=test'",
            "'https://host/mcp'",
        ),
        (
            "'https://host/mcp?x=','https://two/path'&api_key=test'",
            "'https://host/mcp'",
        ),
        (
            "`https://host/mcp?x=`,`https://two/path`&api_key=test`",
            "`https://host/mcp`",
        ),
        (
            "`https://host/mcp?x=`&api_key=test`,`https://two/path`&api_key=test`",
            "`https://host/mcp`",
        ),
        (
            "\"https://host/mcp?x=\"a\",api_key=\"test\"\"",
            "\"https://host/mcp\"",
        ),
        (
            "\"https://host/mcp?x=\",api_key=\"test\"\"",
            "\"https://host/mcp\"",
        ),
        (
            "'https://host/mcp?filter=in('a','https://two/path')&api_key=test' (prod)",
            "'https://host/mcp' (prod)",
        ),
        (
            "'https://host/mcp?filter=in('a','https://two/path')&api_key=test','https://three/mcp?k=3'",
            "'https://host/mcp','https://three/mcp'",
        ),
        (
            "url='https://host/mcp?filter=in('a','https://two/path')&api_key=test',env='prod'",
            "url='https://host/mcp',env='prod'",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["api_key", "test", "filter"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
    assert_eq!(
        redact_urls_in_text("`https://host/mcp?filter=in(`a`,`https://two/path`)&api_key=test`"),
        "`https://host/mcp`"
    );
}

#[test]
fn quoted_url_before_adjacent_named_field_preserves_host_and_field() {
    for (raw, expected) in [
        (
            "url=\"https://token@tools.example:8443\",env=\"prod\"",
            "url=\"https://***@tools.example:8443\",env=\"prod\"",
        ),
        (
            "url='https://token@tools.example:8443',env='prod'",
            "url='https://***@tools.example:8443',env='prod'",
        ),
        (
            "url=\"https://token@tools.example:8443\";env=\"prod\"",
            "url=\"https://***@tools.example:8443\";env=\"prod\"",
        ),
        (
            "url=\"https://token@tools.example:8443?api_key=secret\",env=\"prod\"",
            "url=\"https://***@tools.example:8443\",env=\"prod\"",
        ),
        (
            "url=\"https://token@tools.example:8443\",env=prod",
            "url=\"https://***@tools.example:8443\",env=prod",
        ),
        (
            "{\"url\":\"https://token@tools.example:8443\",\"env\":\"prod\"}",
            "{\"url\":\"https://***@tools.example:8443\",\"env\":\"prod\"}",
        ),
        (
            "{\"url\":\"https://token@tools.example:8443?api_key=secret\",\"env\":\"prod\"}",
            "{\"url\":\"https://***@tools.example:8443\",\"env\":\"prod\"}",
        ),
        (
            "url=\"https://qtuser:q\"s3cr3t@tools.example:8443\",env=\"prod\"",
            "url=\"https://***@tools.example:8443\",env=\"prod\"",
        ),
        (
            "url=\"https://host/mcp?x=\"a\",api_key=secret\",env=\"prod\"",
            "url=\"https://host/mcp\",env=\"prod\"",
        ),
        (
            "url=\"https://host/mcp?x=\"a\"\",env=\"prod\"",
            "url=\"https://host/mcp\",env=\"prod\"",
        ),
        (
            "url=\"https://token@tools.example:8443\",env=\"prod env\"",
            "url=\"https://***@tools.example:8443\",env=\"prod env\"",
        ),
        (
            "url=\"https://alice:one;http:two@tools.example:8443\",env=\"prod\"",
            "url=\"https://***@tools.example:8443\",env=\"prod\"",
        ),
        (
            "\"https://qtuser:q\",env=\"prod\"@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in [
            "token", "api_key", "secret", "qtuser", "s3cr3t", "alice", "http:two",
        ] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn http_url_scan_redacts_quoted_and_wrapped_pairs() {
    for (raw, expected) in [
        ("https://pwuser:p<w>s3cr3t@host/pw", "https://***@host/pw"),
        (
            "https://qtuser:q\"s3cr3t@host/qt (prod)",
            "https://***@host/qt (prod)",
        ),
        ("https://host/q?x=\"y\"&api_key=qtok", "https://host/q"),
        (
            "`https://one/mcp?k=1`,`https:/two/mcp?k=2`",
            "`https://one/mcp`,`https://two/mcp`",
        ),
        (
            "{https://user@one:8443},{https://user@two:8443}",
            "{https://***@one:8443},{https://***@two:8443}",
        ),
        (
            "{https://user:p{brace}w@one:8443},{https:/user@two:8443}",
            "{https://***@one:8443},{https://***@two:8443}",
        ),
        ("{https://user:p}s3cr3t@one:8443}", "{https://***@one:8443}"),
        (
            "{https://host/mcp?filter={}},{https://two/mcp?k=2}",
            "{https://host/mcp},{https://two/mcp}",
        ),
        (
            "\"https://qtuser:q\"s3cr3t@one:8443\",\"https:/user@two:8443\"",
            "\"https://***@one:8443\",\"https://***@two:8443\"",
        ),
        (
            "<https://pwuser:p<w>s3cr3t@one/pw>,<https:/user@two/pw>",
            "<https://***@one/pw>,<https://***@two/pw>",
        ),
        (
            "`https://pwuser:p`<w>s3cr3t@host/pw`",
            "`https://***@host/pw`",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["pwuser", "qtuser", "s3cr3t", "qtok", "api_key", "user"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn backslash_before_at_in_authority_is_flagged_but_path_and_post_at_backslashes_are_not() {
    for flagged in [
        "http://127.0.0.1:1\\alice:secret@host/mcp",
        "https://ACME\\alice:secret@host/mcp",
        "https://ACME\\alice:secret@host/sse",
        "https://user:p@ss\\word@host/mcp",
        "https://\\ACME\\alice:secret@host/mcp",
        "https:ACME\\alice:secret@host/sse",
    ] {
        assert!(backslash_hides_userinfo(flagged), "{flagged}");
    }
    for allowed in [
        "http://user:pass@host/mcp?api_key=secret",
        "https://user:secret@host\\x",
        "https://host/a\\b@c",
        "https://\\user:secret@host/mcp",
        "https://example.com/users/@alice",
    ] {
        assert!(!backslash_hides_userinfo(allowed), "{allowed}");
    }
}

#[test]
fn quoted_sibling_field_with_at_preserves_host_without_leaking_userinfo() {
    for (raw, expected) in [
        (
            "url=\"https://tools.example:8443\",owner=\"team@example.org\"",
            "url=\"https://tools.example:8443\",owner=\"team@example.org\"",
        ),
        (
            "url=\"https://token@tools.example:8443\",owner=\"team@example.org\"",
            "url=\"https://***@tools.example:8443\",owner=\"team@example.org\"",
        ),
        (
            "{\"url\":\"https://tools.example:8443\",\"owner\":\"team@example.org\"}",
            "{\"url\":\"https://tools.example:8443\",\"owner\":\"team@example.org\"}",
        ),
        (
            "url='https://tools.example:8443',owner='team@example.org'",
            "url='https://tools.example:8443',owner='team@example.org'",
        ),
        (
            "url=\"https://tools.example:8443\",owner=\"team@example.org\",backup=\"https://tok@two/mcp\"",
            "url=\"https://tools.example:8443\",owner=\"team@example.org\",backup=\"https://***@two/mcp\"",
        ),
        (
            "\"https://alice:pa\",owner=\"team@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "\"https://alice:pa\",env=\"prod\",x=ss@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["token", "tok", "alice", "pa\""] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn query_ending_in_equals_preserves_sibling_fields_while_masking_inner_quotes() {
    for (raw, expected) in [
        (
            "url=\"https://one/mcp?cursor=YQ==\",backup=\"https://two/mcp\"",
            "url=\"https://one/mcp\",backup=\"https://two/mcp\"",
        ),
        (
            "url=\"https://one/mcp?cursor=YQ=\",backup=\"https://two/mcp\"",
            "url=\"https://one/mcp\",backup=\"https://two/mcp\"",
        ),
        (
            "url=\"https://one/mcp?cursor=\",backup=\"https://two/mcp\"",
            "url=\"https://one/mcp\",backup=\"https://two/mcp\"",
        ),
        (
            "{\"url\":\"https://one/mcp?cursor=YQ==\",\"backup\":\"https://two/mcp\"}",
            "{\"url\":\"https://one/mcp\",\"backup\":\"https://two/mcp\"}",
        ),
        (
            "url=\"https://token@one/mcp?a=1&cursor=YQ==\",backup=\"https://tok2@two/mcp?api_key=secret\"",
            "url=\"https://***@one/mcp\",backup=\"https://***@two/mcp\"",
        ),
        (
            "'https://host/mcp?q=',tag='&api_key=test'",
            "'https://host/mcp'",
        ),
        (
            "url='https://host/mcp?q=',tag='&api_key=test'",
            "url='https://host/mcp'",
        ),
        (
            "url='https://host/mcp?q=',tag='&api_key=test',env='prod'",
            "url='https://host/mcp',env='prod'",
        ),
        (
            "\"https://host/mcp?x=\",api_key=\"test\"",
            "\"https://host/mcp\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["token", "tok2", "api_key", "secret", "test"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn adjacent_quoted_urls_with_terminal_period_preserve_both_hosts() {
    for (raw, expected) in [
        (
            "\"https://one/mcp?v=1\",\"https://two/mcp\".",
            "\"https://one/mcp\",\"https://two/mcp\".",
        ),
        (
            "'https://one/mcp?v=1','https://two/mcp'.",
            "'https://one/mcp','https://two/mcp'.",
        ),
        (
            "`https://one/mcp?v=1`,`https://two/mcp`.",
            "`https://one/mcp`,`https://two/mcp`.",
        ),
        (
            "\"https://token@one/mcp?v=1\",\"https://tok2@two/mcp?api_key=secret\".",
            "\"https://***@one/mcp\",\"https://***@two/mcp\".",
        ),
        (
            "\"https://host/mcp?q=\",\"https://two/path\".&api_key=secret",
            "\"https://host/mcp",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["token", "tok2", "api_key", "secret"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
    assert_eq!(
        redact_urls_in_text("`https://one/mcp?v=1`,`https://two/mcp`."),
        "`https://one/mcp`,`https://two/mcp`."
    );
}

#[test]
fn in_query_closer_before_unwrapped_scheme_stays_redacted() {
    for (raw, expected) in [
        (
            "\"https://host/mcp?q=a\",https://x&api_key=secret,\"prod west\"",
            "\"https://host/mcp west\"",
        ),
        (
            "'https://host/mcp?q=a',https://x&api_key=secret,'prod west'",
            "'https://host/mcp west'",
        ),
        (
            "`https://host/mcp?q=a`,https://x&api_key=secret,`prod west`",
            "`https://host/mcp west`",
        ),
        (
            "(https://host/mcp?x=),https://evil&api_key=secret)",
            "(https://host/mcp)",
        ),
        (
            "\"https://host/mcp?q=a\",http:x&api_key=secret,\"prod west\"",
            "\"https://host/mcp west\"",
        ),
        (
            "'https://host/mcp?q=a',https://x&api_key=secret'",
            "'https://host/mcp'",
        ),
        (
            "{https://host/mcp?x=}:http:&api_key=secret}",
            "{https://host/mcp}",
        ),
        (
            "`https://host/mcp?x=`;http:&api_key=secret`",
            "`https://host/mcp`",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["api_key", "secret", "evil"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
    assert_eq!(
        redact_urls_in_text("`https://host/mcp?q=a`,https://x&api_key=secret,`prod west`"),
        "`https://host/mcp west`"
    );
}

#[test]
fn multibyte_char_before_scheme_does_not_panic_and_still_redacts() {
    for plain in [
        "MCP：https://one/mcp",
        "连接https://host/mcp",
        "“https://mcp.example.com/sse”",
    ] {
        let urls = redact_urls_in_text(plain);
        assert!(matches!(urls, std::borrow::Cow::Borrowed(_)), "{plain}");
        assert_eq!(urls, plain);
        let http = redact_http_urls_in_text(plain);
        assert!(matches!(http, std::borrow::Cow::Borrowed(_)), "{plain}");
        assert_eq!(http, plain);
    }
    for (raw, expected) in [
        (
            "MCP：https://user:secret@one/mcp?api_key=k",
            "MCP：https://***@one/mcp",
        ),
        (
            "x «https://user:pw@host/mcp?api_key=k»",
            "x «https://***@host/mcp",
        ),
        (
            "“https://user:pw@host/mcp”",
            "“https://***@host/mcp%E2%80%9D",
        ),
    ] {
        assert_eq!(redact_urls_in_text(raw), expected, "{raw}");
        assert_eq!(redact_http_urls_in_text(raw), expected, "{raw}");
    }
}

#[test]
fn out_of_range_numeric_port_masks_userinfo_across_quoted_sibling_field() {
    for (raw, expected) in [
        (
            "\"https://alice:99999\",owner=\"team@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "\"https://alice:65536\",owner=\"team@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "\"https://alice:\",owner=\"team@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "\"https://[alice\",owner=\"team@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "\"https://:8443\",owner=\"team@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "url=\"https://tools.example:65535\",owner=\"team@example.org\"",
            "url=\"https://tools.example:65535\",owner=\"team@example.org\"",
        ),
        (
            "url=\"https://alice:99999@tools.example:8443\",owner=\"team@example.org\"",
            "url=\"https://***@tools.example:8443\",owner=\"team@example.org\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["alice", "99999", "65536"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn unrelated_owner_after_spaced_annotation_preserves_server_host() {
    for (raw, expected) in [
        (
            "url=\"https://token@one:8443\",env=\"prod west\",owner=ops@example.org",
            "url=\"https://***@one:8443\",env=\"prod west\",owner=ops@example.org",
        ),
        (
            "url=\"https://token@one:8443\",owner=\"team@example.org west\"",
            "url=\"https://***@one:8443\",owner=\"team@example.org west\"",
        ),
        (
            "url=\"https://token@one:8443\",path=\"/a/b\",owner=ops@example.org",
            "url=\"https://***@one:8443\",path=\"/a/b\",owner=ops@example.org",
        ),
        (
            "url=\"https://token@one:8443\",owner=ops@example.org",
            "url=\"https://***@example.org",
        ),
        (
            "url=\"https://a\",k=\"x y\",k=\"x y\",k=\"x y\",z=1@host",
            "url=\"https://a\",k=\"x y\",k=\"x y\",k=\"x y\",z=1@host",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        assert!(!shown.contains("token"), "{raw} -> {shown}");
    }
}

#[test]
fn later_url_query_quotes_do_not_clobber_earlier_server_host() {
    for (raw, expected) in [
        (
            "url=\"https://one:8443\",owner=\"ops@example.org\",backup=https://two/mcp?x=\"a\"&v=1",
            "url=\"https://one:8443\",owner=\"ops@example.org\",backup=https://two/mcp",
        ),
        (
            "url=\"https://token@one:8443\",owner=\"ops@example.org\",backup=https://two/mcp?x=\"a\"&v=1",
            "url=\"https://***@one:8443\",owner=\"ops@example.org\",backup=https://two/mcp",
        ),
        (
            "url='https://one:8443',owner='ops@example.org',backup=https://two/mcp?x='a'&v=1",
            "url='https://one:8443',owner='ops@example.org',backup=https://two/mcp",
        ),
        (
            "url=\"https://one:8443\",owner=\"ops@example.org/mcp\"",
            "url=\"https://one:8443\",owner=\"ops@example.org/mcp\"",
        ),
        (
            "url=\"https://one:8443\",owner=\"ops@example.org/mcp",
            "url=\"https://***@example.org/mcp",
        ),
        (
            "url=\"https://one:8443\",owner=\"ops@example.org\"bad/mcp",
            "url=\"https://***@example.org\"bad/mcp",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        assert!(!shown.contains("token"), "{raw} -> {shown}");
    }
}

#[test]
fn adjacent_urls_with_mixed_quote_styles_preserve_both_hosts() {
    for (raw, expected) in [
        (
            "\"https://one/mcp?v=1\",'https://two/mcp'",
            "\"https://one/mcp\",'https://two/mcp'",
        ),
        (
            "'https://one/mcp?v=1',\"https://two/mcp\"",
            "'https://one/mcp',\"https://two/mcp\"",
        ),
        (
            "\"https://one/mcp?v=1\",`https://two/mcp`",
            "\"https://one/mcp\",`https://two/mcp`",
        ),
        (
            "\"https://token@one/mcp?v=1\",'https://tok2@two/mcp?api_key=secret'.",
            "\"https://***@one/mcp\",'https://***@two/mcp'.",
        ),
        (
            "[\"https://one/mcp?v=1\",'https://two/mcp',\"prod west\"]",
            "[\"https://one/mcp\",'https://two/mcp',\"prod west\"]",
        ),
        (
            "\"https://host/mcp?q=a\",'https://x&api_key=secret,\"prod west\"",
            "\"https://host/mcp west\"",
        ),
        (
            "\"https://host/mcp?q=a\",'https://x'&api_key=secret,\"prod west\"",
            "\"https://host/mcp west\"",
        ),
        (
            "\"https://host/mcp?q=a\",'https://two/mcp',api_key=secret\"",
            "\"https://host/mcp\"",
        ),
        (
            "'https://host/mcp?q=',\"https://two/path\",tag='&api_key=test'",
            "'https://host/mcp'",
        ),
        (
            "\"https://host/mcp?q=\",'https://two/path',tag=\"&api_key=secret\"",
            "\"https://host/mcp\"",
        ),
        (
            "'https://host/mcp?q=a',\"https://two/path\",tag=';api_key=test'",
            "'https://host/mcp'",
        ),
        (
            "\"https://one/mcp?v=1\",'https://two/mcp' channel=\"#ops\"",
            "\"https://one/mcp\",'https://two/mcp' channel=\"#ops\"",
        ),
        (
            "\"https://one/mcp?v=1\",'https://two/mcp'\tchannel=\"#ops\"",
            "\"https://one/mcp\",'https://two/mcp'\tchannel=\"#ops\"",
        ),
        (
            "\"https://one/mcp?v=1\",'https://two/mcp'\x07channel=\"#ops\"",
            "\"https://one/mcp\",'https://two/mcp'\x07channel=\"#ops\"",
        ),
        (
            "url=\"https://one/mcp?k=\",env=prod channel=\"#ops\"",
            "url=\"https://one/mcp\",env=prod channel=\"#ops\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["token", "tok2", "api_key", "secret", "test"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
    assert_eq!(
        redact_urls_in_text("`https://one/mcp?v=1`,'https://two/mcp'"),
        "`https://one/mcp`,'https://two/mcp'"
    );
}

#[test]
fn quoted_url_before_quoted_bare_http_url_preserves_both_hosts() {
    for (raw, expected) in [
        (
            "[\"https://one\",\"http:bob@two/mcp\"]",
            "[\"https://one\",\"http://***@two/mcp\"]",
        ),
        (
            "[\"https://one\",'http:bob@two/mcp']",
            "[\"https://one\",'http://***@two/mcp']",
        ),
        (
            "['https://one','http:bob@two/mcp']",
            "['https://one','http://***@two/mcp']",
        ),
        (
            "[\"https://one:8443\",\"http:bob:pw@two:9443/mcp?k=v\"]",
            "[\"https://one:8443\",\"http://***@two:9443/mcp\"]",
        ),
        (
            "\"https://alice:80\",http:\"two@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
        (
            "\"https://alice:o\",\"http:two@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["bob", "pw", "alice", "k=v"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn closer_held_in_authority_cannot_close_later_query() {
    for (raw, expected) in [
        (
            "\"https://one\";<http:user:pw@two/mcp?x=\",'https://z/',&api_key=QSEC>",
            "\"https://***@two/mcp",
        ),
        (
            "\"https://one\",<http:user:pw@two/mcp?\",'https://z/',&api_key=QSEC>",
            "\"https://***@two/mcp",
        ),
        (
            "`https://one`,http:user:pw@two/mcp?`,tag='api_key=QSEC",
            "`https://***@two/mcp",
        ),
        (
            "\"https://one\",http:user:pw@two/mcp?x=\",\"https://z/\",&api_key=QSEC",
            "\"https://***@two/mcp",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["pw", "QSEC", "api_key"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn literal_quote_in_userinfo_preserves_following_field_and_host() {
    for (raw, expected) in [
        (
            "url='https://o'neil@one/mcp?v=1',backup='https://two/mcp'",
            "url='https://***@one/mcp',backup='https://two/mcp'",
        ),
        (
            "['https://o'neil@one/mcp?v=1','https://two/mcp']",
            "['https://***@one/mcp','https://two/mcp']",
        ),
        (
            "url='https://o'neil:pw@one/mcp?v=1',backup='http:bob@two/mcp'",
            "url='https://***@one/mcp',backup='http://***@two/mcp'",
        ),
        (
            "url='https://user',env=prod@two/mcp?x=',tag='api_key=QSEC'",
            "url='https://***@two/mcp'",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["o'neil", "pw", "bob", "v=1", "QSEC", "api_key"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn in_query_named_field_checks_continuation_after_non_empty_value() {
    for (raw, expected) in [
        (
            "url='https://o'neil@one/mcp?q=foo',tag='&api_key=test'",
            "url='https://***@one/mcp'",
        ),
        (
            "url='https://oneil@one/mcp?q=foo',tag='&api_key=test'",
            "url='https://***@one/mcp'",
        ),
        (
            "url='https://o'neil@one/mcp?q=foo',tag='&api_key=test',env='prod'",
            "url='https://***@one/mcp',env='prod'",
        ),
        (
            "url='https://o'neil@one/mcp?v=1',backup='https://two/mcp'",
            "url='https://***@one/mcp',backup='https://two/mcp'",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["o'neil", "oneil", "api_key", "test", "v=1"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn cached_field_boundary_in_authority_blocks_later_query_close() {
    for (raw, expected) in [
        (
            "url='https://user'',env=prod@two/mcp?x=',tag='api_key=QSEC'",
            "url='https://***@two/mcp'",
        ),
        (
            "url='https://user''','env'=prod@two/mcp?x=',tag='api_key=QSEC'",
            "url='https://***@two/mcp'",
        ),
        (
            "url='https://user''),env=prod@two/mcp?x=',tag='api_key=QSEC'",
            "url='https://***@two/mcp'",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["QSEC", "api_key"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn quote_adjacent_bare_scheme_in_authority_blocks_later_query_close() {
    for (raw, expected) in [
        (
            "\"https://one\"http:user:pw@two/mcp?x=\",\"https://z/\",&api_key=QSEC",
            "\"https://***@two/mcp",
        ),
        (
            "'https://one'http:user:pw@two/mcp?x=','https://z/',&api_key=QSEC",
            "'https://***@two/mcp",
        ),
        (
            "\"https://alice:80\"http:\"two@host/mcp\"",
            "\"https://***@host/mcp\"",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["pw", "QSEC", "api_key", "alice"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn path_quote_before_comma_field_still_masks_query() {
    for (raw, expected) in [
        (
            "url='https://one/Items(name='',id=1)?api_key=test'",
            "url='https://one/Items(name='',id=1)'",
        ),
        (
            "url='https://one/Items(name='',id=1)?api_key=test',env='prod'",
            "url='https://one/Items(name='',id=1)',env='prod'",
        ),
        (
            "url='https://one/Items(name='',id=1)',tag='ok'",
            "url='https://one/Items(name='',id=1)',tag='ok'",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["api_key", "test"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn named_field_continuation_lookahead_stops_at_adjacent_field() {
    for (raw, expected) in [
        (
            "url=\"https://one/mcp?v=1\",backup='https://two/mcp',channel=\"#ops\"",
            "url=\"https://one/mcp\",backup='https://two/mcp',channel=\"#ops\"",
        ),
        (
            "url=\"https://one/mcp?v=1\",env=prod,channel=\"#ops\"",
            "url=\"https://one/mcp\",env=prod,channel=\"#ops\"",
        ),
        (
            "url=\"https://one/mcp?v=1\",owner=o'neil,channel=\"#ops\"",
            "url=\"https://one/mcp\",owner=o'neil,channel=\"#ops\"",
        ),
        (
            "url=\"https://one/mcp?v=1\";backup='https://two/mcp';channel=\"#ops\"",
            "url=\"https://one/mcp\";backup='https://two/mcp';channel=\"#ops\"",
        ),
        (
            "url='https://o'neil@one/mcp?q=foo',tag='&api_key=test'",
            "url='https://***@one/mcp'",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["v=1", "api_key", "test"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}

#[test]
fn percent_encoded_separator_before_bare_http_masks_embedded_credentials() {
    for (raw, expected) in [
        (
            "https://one/path%20https:/alice:secret@two/sse",
            "https://one/path%20https://***@two/sse",
        ),
        (
            "https://one/path%3Chttps:/alice:secret@two/sse",
            "https://one/path%3Chttps://***@two/sse",
        ),
        (
            "https://one/path/https:/alice:secret@two/sse",
            "https://one/path/https://***@two/sse",
        ),
    ] {
        let shown = redact_http_urls_in_text(raw);
        assert_eq!(shown, expected, "{raw}");
        for secret in ["alice", "secret"] {
            assert!(!shown.contains(secret), "{raw} -> {shown}");
        }
    }
}
