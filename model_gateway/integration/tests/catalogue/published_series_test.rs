//! The series read from the sources match `published_series.txt`: each family a macro, a
//! recorder's method or a hand-written page's `Family` constant describes, its type, the label keys
//! of its record calls and, for a histogram a macro describes, its buckets as the gateway's exporter
//! renders them. Not read: a family or key passed through a variable or added by a helper, and a
//! hand-written page's keys.

#![expect(clippy::expect_used, reason = "test failures should panic")]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
};

use metrics::histogram;
use regex::Regex;
use smg::observability::metrics::{start_prometheus, PrometheusConfig};

use super::{repo_root, rust_files};

const KEPT_LIST: &str = "model_gateway/integration/tests/catalogue/published_series.txt";
const SOURCE_ROOTS: &[&str] = &["model_gateway/src", "crates"];
/// A family named by a literal or by a constant, with or without its module path.
const FAMILY_NAME: &str = r#"^\s*(?:"([a-z][a-z0-9_]*)"|(?:[a-z_][a-z0-9_]*::)*([A-Z][A-Z0-9_]*))"#;

#[derive(Default)]
struct Family {
    types: BTreeSet<String>,
    label_keys: BTreeSet<String>,
    described_by_macro: bool,
}

#[test]
fn the_series_read_from_the_sources_match_the_kept_list() {
    let families = families_in_sources();
    let histograms: Vec<String> = families
        .iter()
        .filter(|(_, family)| family.described_by_macro && family.types.contains("histogram"))
        .map(|(name, _)| name.clone())
        .collect();
    let buckets = rendered_buckets(&histograms);

    let listed: BTreeSet<String> = families
        .iter()
        .map(|(name, family)| {
            let types = family.types.iter().cloned().collect::<Vec<_>>().join("/");
            let keys = family
                .label_keys
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .join(",");
            let mut line = format!("{name} {types} labels={keys}");
            if let Some(rendered) = buckets.get(name) {
                line.push(' ');
                line.push_str(rendered);
            }
            line
        })
        .collect();
    let kept_text =
        fs::read_to_string(repo_root().join(KEPT_LIST)).expect("the kept list is readable");
    let kept: BTreeSet<String> = kept_text
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(str::to_owned)
        .collect();

    let gone: Vec<&String> = kept.difference(&listed).collect();
    let new: Vec<&String> = listed.difference(&kept).collect();
    assert!(
        gone.is_empty() && new.is_empty(),
        "the series read from the sources differ from {KEPT_LIST}: add a new family's line there; for \
         a line changed or removed, name the change as breaking or say why the published series \
         stay the same.\nonly in the list:\n{}\nonly in the code:\n{}",
        lines(&gone),
        lines(&new)
    );
}

fn lines(rows: &[&String]) -> String {
    rows.iter().map(|row| format!("  {row}\n")).collect()
}

/// The families described by a literal or a constant, their types and their record calls' keys.
fn families_in_sources() -> BTreeMap<String, Family> {
    let sources = product_sources();
    let constant = Regex::new(r#"const ([A-Z][A-Z0-9_]*):\s*&str\s*=\s*"([a-z][a-z0-9_]*)""#)
        .expect("a valid pattern");
    let local_constants: Vec<BTreeMap<&str, &str>> = sources
        .iter()
        .map(|(_, code)| {
            constant
                .captures_iter(code)
                .map(|found| {
                    let (_, [name, value]) = found.extract();
                    (name, value)
                })
                .collect()
        })
        .collect();
    let mut constants: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (name, value) in local_constants.iter().flatten() {
        constants.entry(name).or_default().insert(value);
    }
    let family_name = Regex::new(FAMILY_NAME).expect("a valid pattern");
    // A constant of the calling file first, else the workspace's constants of that name where
    // they hold one value.
    let resolve = |file: usize, after: &str| -> Option<String> {
        let found = family_name.captures(after)?;
        if let Some(literal) = found.get(1) {
            return Some(literal.as_str().to_owned());
        }
        let name = found.get(2)?.as_str();
        if let Some(value) = local_constants[file].get(name) {
            return Some((*value).to_owned());
        }
        match constants.get(name) {
            Some(values) if values.len() == 1 => values.first().map(|value| (*value).to_owned()),
            _ => None,
        }
    };

    let describe = Regex::new(
        r"\bdescribe_(counter|gauge|histogram)!\(|\.describe_(counter|gauge|histogram)\(\s*(?:KeyName::from_const_str\()?",
    )
    .expect("a valid pattern");
    let passed_through = Regex::new(r"^\s*[a-z_][a-z0-9_]*\s*[,)]").expect("a valid pattern");
    let mut families: BTreeMap<String, Family> = BTreeMap::new();
    let mut unread = Vec::new();
    for (file, (path, code)) in sources.iter().enumerate() {
        for call in describe.captures_iter(code) {
            let by_macro = call.get(1).is_some();
            let kind = call
                .get(1)
                .or_else(|| call.get(2))
                .expect("each form names its type");
            let after = &code[call.get(0).map_or(0, |m| m.end())..];
            match resolve(file, after) {
                Some(name) => {
                    let family = families.entry(name).or_default();
                    family.types.insert(kind.as_str().to_owned());
                    family.described_by_macro |= by_macro;
                }
                None if !by_macro && passed_through.is_match(after) => {}
                None => unread.push(format!("{}: {}", path.display(), &call[0])),
            }
        }
    }
    let hand_written = Regex::new(
        r#"\bFamily\s*\{\s*name:\s*"([a-z][a-z0-9_]*)",\s*kind:\s*"(counter|gauge|histogram)""#,
    )
    .expect("a valid pattern");
    for (_, code) in &sources {
        for found in hand_written.captures_iter(code) {
            let (_, [name, kind]) = found.extract();
            let family = families.entry(name.to_owned()).or_default();
            family.types.insert(kind.to_owned());
        }
    }
    assert!(
        unread.is_empty(),
        "descriptions whose family is neither a literal nor a constant of one value: {unread:?}"
    );
    assert!(
        families.len() > 150,
        "only {} described families found",
        families.len()
    );

    let record = Regex::new(
        r"\b(?:counter|gauge|histogram)!\(|\bKey::from_parts\(|\.(?:counter|gauge|histogram)\(",
    )
    .expect("a valid pattern");
    // `"key" => value` in a macro; `("key", value)` in a label or a pair.
    let label_key = Regex::new(r#""([a-z_][a-z0-9_]*)"\s*=>|\(\s*"([a-z_][a-z0-9_]*)"\s*,"#)
        .expect("a valid pattern");
    for (file, (_, code)) in sources.iter().enumerate() {
        for call in record.find_iter(code) {
            let arguments = &code[call.end()..];
            let Some(family) = resolve(file, arguments).and_then(|name| families.get_mut(&name))
            else {
                continue;
            };
            for key in label_key.captures_iter(&arguments[..closing_paren(arguments)]) {
                let key = key
                    .get(1)
                    .or_else(|| key.get(2))
                    .expect("each form names its key");
                family.label_keys.insert(key.as_str().to_owned());
            }
        }
    }
    families
}

/// The offset of the `)` that closes a call whose `(` stands just before `text`.
fn closing_paren(text: &str) -> usize {
    let mut depth = 1usize;
    for (offset, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return offset;
                }
            }
            _ => {}
        }
    }
    text.len()
}

/// Every Rust source of the published crates, outside tests, benches and examples, as
/// (path, product code).
fn product_sources() -> Vec<(PathBuf, String)> {
    let root = repo_root();
    let mut files = Vec::new();
    for sub in SOURCE_ROOTS {
        rust_files(&root.join(sub), &mut files);
    }
    let test_path = Regex::new(r"/(tests|benches|examples)/|/tests\.rs$|_tests?\.rs$")
        .expect("a valid pattern");
    files
        .into_iter()
        .filter(|path| !test_path.is_match(&path.to_string_lossy()))
        .map(|path| {
            let text = fs::read_to_string(&path).unwrap_or_default();
            let code = without_test_modules(&without_comments(&text));
            (path, code)
        })
        .collect()
}

/// The text without its comments, and with the braces and parentheses inside its string and
/// character literals blanked, so that those left are the code's own.
fn without_comments(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let blank = |c: char| {
        if matches!(c, '{' | '}' | '(' | ')') {
            ' '
        } else {
            c
        }
    };
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let next = chars.get(i + 1).copied();
        match chars[i] {
            '/' if next == Some('/') => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '/' if next == Some('*') => {
                i += 2;
                while i < chars.len() && !(chars[i] == '*' && chars.get(i + 1) == Some(&'/')) {
                    i += 1;
                }
                i += 2;
            }
            'r' if matches!(next, Some('"' | '#'))
                && (i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '_')) =>
            {
                let hashes = chars[i + 1..].iter().take_while(|c| **c == '#').count();
                if chars.get(i + 1 + hashes) != Some(&'"') {
                    out.push('r');
                    i += 1;
                    continue;
                }
                let end: String = std::iter::once('"')
                    .chain("#".repeat(hashes).chars())
                    .collect();
                let body_start = i + 2 + hashes;
                let rest: String = chars[body_start..].iter().collect();
                let body_len = rest
                    .find(&end)
                    .map_or(rest.len(), |at| rest[..at].chars().count());
                out.extend(chars[i..body_start].iter());
                out.extend(
                    chars[body_start..body_start + body_len]
                        .iter()
                        .map(|c| blank(*c)),
                );
                out.push_str(&end);
                i = body_start + body_len + end.chars().count();
            }
            '"' => {
                out.push('"');
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' {
                        out.push('\\');
                        i += 1;
                    }
                    if let Some(c) = chars.get(i) {
                        out.push(blank(*c));
                    }
                    i += 1;
                }
                out.push('"');
                i += 1;
            }
            '\'' if next == Some('\\') || chars.get(i + 2) == Some(&'\'') => {
                let from = if next == Some('\\') { i + 3 } else { i + 2 };
                let close = chars[from.min(chars.len())..]
                    .iter()
                    .position(|c| *c == '\'')
                    .map_or(chars.len(), |at| from + at);
                out.extend(
                    chars[i..=close.min(chars.len() - 1)]
                        .iter()
                        .map(|c| blank(*c)),
                );
                i = close + 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

/// The code without its `#[cfg(test)]` modules.
fn without_test_modules(code: &str) -> String {
    let start = Regex::new(
        r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([a-z]+\))?\s+)?mod\s+\w+\s*\{",
    )
    .expect("a valid pattern");
    let mut out = String::with_capacity(code.len());
    let mut rest = code;
    while let Some(module) = start.find(rest) {
        out.push_str(&rest[..module.start()]);
        let body = &rest[module.end()..];
        let mut depth = 1usize;
        let mut end = body.len();
        for (offset, c) in body.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = offset + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        rest = &body[end..];
    }
    out.push_str(rest);
    out
}

/// Each histogram family's rendering by the gateway's exporter: its bucket bounds, or `summary`
/// where no bucket list matches it. This test alone installs that exporter in this binary.
fn rendered_buckets(histograms: &[String]) -> BTreeMap<String, String> {
    let handle = start_prometheus(PrometheusConfig {
        port: 0,
        host: "127.0.0.1".to_string(),
        duration_buckets: None,
    });
    for name in histograms {
        histogram!(name.clone(), "snapshot" => "buckets").record(0.0);
    }
    let text = handle.render();
    histograms
        .iter()
        .map(|name| {
            let bucket = format!("{name}_bucket{{snapshot=\"buckets\",le=\"");
            let bounds: Vec<&str> = text
                .lines()
                .filter_map(|line| line.strip_prefix(&bucket))
                .filter_map(|rest| rest.split('"').next())
                .filter(|bound| *bound != "+Inf")
                .collect();
            let rendered = if bounds.is_empty() {
                "summary".to_owned()
            } else {
                format!("buckets={}", bounds.join(","))
            };
            (name.clone(), rendered)
        })
        .collect()
}
