use super::*;
use crate::error::RlError;

#[test]
fn accepts_engine_route_shapes() {
    for (raw, want) in [
        ("pause_generation", "pause_generation"),
        ("/pause_generation", "pause_generation"),
        ("update_weights_from_disk", "update_weights_from_disk"),
        ("inference/v1/generate", "inference/v1/generate"),
        ("v1/chat/completions/render", "v1/chat/completions/render"),
        ("server_info", "server_info"),
        ("wake_up", "wake_up"),
    ] {
        assert_eq!(validate_engine_path(raw).unwrap(), want, "{raw}");
    }
}

#[test]
fn rejects_bad_paths() {
    for raw in [
        "",
        "/",
        "//pause",
        "../workers",
        "a/../b",
        "pause?mode=keep",
        "pause#frag",
        "a/b/c/d/e",
        "pause generation",
        "pause%20generation",
        "pause/",
    ] {
        assert!(
            matches!(
                validate_engine_path(raw),
                Err(RlError::InvalidEnginePath(_))
            ),
            "{raw:?} should be rejected"
        );
    }
}

#[test]
fn query_passthrough_drops_only_selector() {
    assert_eq!(passthrough_query(None), None);
    assert_eq!(passthrough_query(Some("")), None);
    assert_eq!(passthrough_query(Some("selector=engine%3Dsglang")), None);
    assert_eq!(
        passthrough_query(Some("mode=keep&selector=engine%3Dsglang&level=2")).as_deref(),
        Some("mode=keep&level=2")
    );
    assert_eq!(
        passthrough_query(Some("tags=weights&tags=kv_cache")).as_deref(),
        Some("tags=weights&tags=kv_cache")
    );
    assert_eq!(
        passthrough_query(Some("selectorx=1")).as_deref(),
        Some("selectorx=1")
    );
    assert_eq!(passthrough_query(Some("flag")).as_deref(), Some("flag"));
}

#[test]
fn validate_engine_path_preserves_error_precedence_and_handles_dos_slash_paths() {
    assert_eq!(
        validate_engine_path("/A.z_0-9/b-1/c_2/d.3").unwrap(),
        "A.z_0-9/b-1/c_2/d.3"
    );

    let dos_slashes = "/".repeat(10_000);
    for (raw, want_msg) in [
        ("", "path is empty"),
        ("/", "path is empty"),
        ("a/b/c/d/e?q=1", "path must not contain `?` or `#`"),
        ("a/b/c/d/e#frag", "path must not contain `?` or `#`"),
        ("a/b//d/e", "path has more than 4 segments"),
        (dos_slashes.as_str(), "path has more than 4 segments"),
        ("//pause", "path has an empty segment"),
        ("a//b", "path has an empty segment"),
        ("pause/", "path has an empty segment"),
        (".", "path must not contain `.` or `..` segments"),
        ("..", "path must not contain `.` or `..` segments"),
        ("a/./b", "path must not contain `.` or `..` segments"),
        ("a/../b", "path must not contain `.` or `..` segments"),
        (
            "a/bad!seg",
            "segment `bad!seg` contains characters outside [A-Za-z0-9._-]",
        ),
    ] {
        match validate_engine_path(raw) {
            Err(RlError::InvalidEnginePath(msg)) => {
                assert_eq!(msg, want_msg, "raw len={}", raw.len());
            }
            other => panic!("expected InvalidEnginePath({want_msg:?}), got {other:?}"),
        }
    }
}

#[test]
fn passthrough_query_handles_edge_cases_and_presizes_exact_capacity() {
    for empty_like in [
        None,
        Some(""),
        Some("&&&"),
        Some("selector"),
        Some("selector="),
        Some("selector=1&selector=2"),
        Some("&&selector=1&&selector&&"),
    ] {
        assert_eq!(passthrough_query(empty_like), None, "{empty_like:?}");
    }

    let big_selector = format!("selector={}&a=1", "x".repeat(4_096));
    for (raw, want, exact_cap) in [
        ("flag", "flag", true),
        (
            "mode=keep&selector=engine%3Dsglang&level=2",
            "mode=keep&level=2",
            false,
        ),
        ("&&selector=1&&a=1&&&selector&&b=2&&", "a=1&b=2", false),
        ("=v&selector=1&k=a=b&z=3", "=v&k=a=b&z=3", false),
        (big_selector.as_str(), "a=1", true),
    ] {
        let got = passthrough_query(Some(raw)).expect(raw);
        assert_eq!(got, want, "raw len={}", raw.len());
        if exact_cap {
            assert_eq!(got.capacity(), got.len(), "{want}");
        } else {
            assert_eq!(got.capacity(), raw.len(), "{want}");
        }
    }
}
