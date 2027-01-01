use crate::error::RlError;

/// Maximum path segments accepted for an engine route (`inference/v1/generate` is 3).
pub const MAX_SEGMENTS: usize = 4;

/// Strip one leading `/` and accept the path only with at most [`MAX_SEGMENTS`] segments of
/// `[A-Za-z0-9._-]`, none empty, `.` or `..`.
pub fn validate_engine_path(raw: &str) -> Result<String, RlError> {
    let path = raw.strip_prefix('/').unwrap_or(raw);
    if path.is_empty() {
        return Err(RlError::InvalidEnginePath("path is empty".to_string()));
    }
    if path.contains('?') || path.contains('#') {
        return Err(RlError::InvalidEnginePath(
            "path must not contain `?` or `#`".to_string(),
        ));
    }
    if path.split('/').nth(MAX_SEGMENTS).is_some() {
        return Err(RlError::InvalidEnginePath(format!(
            "path has more than {MAX_SEGMENTS} segments"
        )));
    }
    for seg in path.split('/') {
        if seg.is_empty() {
            return Err(RlError::InvalidEnginePath(
                "path has an empty segment".to_string(),
            ));
        }
        if seg == ".." || seg == "." {
            return Err(RlError::InvalidEnginePath(
                "path must not contain `.` or `..` segments".to_string(),
            ));
        }
        if !seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        {
            return Err(RlError::InvalidEnginePath(format!(
                "segment `{seg}` contains characters outside [A-Za-z0-9._-]"
            )));
        }
    }
    Ok(path.to_string())
}

/// Forward the caller's query string minus SMG-owned keys, without re-encoding.
pub fn passthrough_query(raw: Option<&str>) -> Option<String> {
    let raw = raw?;
    let mut kept = raw
        .split('&')
        .filter(|pair| !pair.is_empty() && pair.split('=').next() != Some("selector"));
    let first = kept.next()?;
    let Some(second) = kept.next() else {
        return Some(first.to_owned());
    };
    let mut out = String::with_capacity(raw.len());
    out.push_str(first);
    out.push('&');
    out.push_str(second);
    for pair in kept {
        out.push('&');
        out.push_str(pair);
    }
    Some(out)
}

#[cfg(test)]
#[path = "../tests/unit/path/tests.rs"]
mod tests;
