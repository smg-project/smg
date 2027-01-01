//! `published_series.txt` lists each family the scan finds in the product's sources, one per line
//! in the format its header describes.
//! The scan matches record arguments against `FAMILY_NAME` directly or through `closure_calls`.
//! If a name cannot be resolved, the scan skips the record but fails on a description macro.
//! Run `cargo test -p smg-gateway-tests --test catalogue_tests`.

#![expect(clippy::expect_used, reason = "test failures should panic")]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::Context;
use metrics::histogram;
use metrics_exporter_prometheus::PrometheusHandle;
use regex::Regex;
use smg::observability::metrics::{start_prometheus, PrometheusConfig};

use super::{repo_root, rust_files};

const KEPT_LIST: &str = "model_gateway/integration/tests/catalogue/published_series.txt";
const SOURCE_ROOTS: &[&str] = &["model_gateway/src", "crates"];
const FORMAT_OPEN: char = '\x01';
const FORMAT_CLOSE: char = '\x02';
/// Match a lowercase string literal or an uppercase constant name with an optional lowercase path.
/// Require the whole argument so `NAME.trim()` cannot pass for `NAME`.
const FAMILY_NAME: &str =
    r#"^\s*(?:"([a-z][a-z0-9_]*)"|(?:[a-z_][a-z0-9_]*::)*([A-Z][A-Z0-9_]*))\s*(?:[,;)}]|\z)"#;

#[derive(Default)]
struct Family {
    types: BTreeSet<String>,
    recorded_types: BTreeSet<String>,
    label_sets: BTreeSet<String>,
    described_by_macro: bool,
}

impl Family {
    fn record(&mut self, kind: Option<&str>, labels: String) {
        if let Some(kind) = kind {
            self.recorded_types.insert(kind.to_owned());
        }
        self.label_sets.insert(labels);
    }

    fn line(&self, name: &str) -> String {
        let join = |values: &BTreeSet<String>, separator: &str| {
            if values.is_empty() {
                return "?".to_owned();
            }
            values
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(separator)
        };
        let mut line = name.to_owned();
        if !self.types.is_empty() {
            line.push(' ');
            line.push_str(&join(&self.types, "/"));
        }
        let undescribed = &self.recorded_types - &self.types;
        if self.types.is_empty() || !undescribed.is_empty() {
            line.push_str(" recorded=");
            line.push_str(&join(&undescribed, "/"));
        }
        format!("{line} labels={}", join(&self.label_sets, "|"))
    }
}

#[test]
fn the_series_read_from_the_sources_match_the_kept_list() {
    let families = families_in_sources(&product_sources(&repo_root()));
    let described = families
        .values()
        .filter(|family| !family.types.is_empty())
        .count();
    assert!(described > 150, "only {described} described families found");

    let histograms: Vec<String> = families
        .iter()
        .filter(|(_, family)| family.described_by_macro && family.types.contains("histogram"))
        .map(|(name, _)| name.clone())
        .collect();
    let buckets = rendered_buckets(&histograms);

    let listed: BTreeSet<String> = families
        .iter()
        .map(|(name, family)| {
            let mut line = family.line(name);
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

#[test]
fn each_record_contributes_its_own_label_set() {
    for (records, expected) in [
        (r#"counter!(name, "model" => id)"#, "?"),
        (r#"counter!("requests")"#, "-"),
        (r#"counter!("requests", &[])"#, "-"),
        (r#"counter!("requests", vec![])"#, "-"),
        (r#"counter!("requests", labels.clone())"#, "?"),
        (r#"Key::from_parts("requests", labels)"#, "?"),
        (r#"r.counter("requests", &[("rank", rank)])"#, "rank,?"),
        (r#"counter!("requests", "rank" => r, key => id)"#, "rank,?"),
        (r#"counter!("requests", "rank" => value(a, b),)"#, "rank"),
        (r#"counter!("requests", "rank" => ",[]")"#, "rank"),
        (
            r#"const PAGE: Family = Family { name: "requests", kind: "counter", help: "h" };
               counter!("requests")"#,
            "-|?",
        ),
        (
            r#"const PAGE: Family = Family { name: "requests", kind: "counter", help: "h" };
               counter!("requests", "result" => result)"#,
            "?|result",
        ),
        (
            r##"counter!("requests", "result" => result);
                let metric = "requests";
                let _ = writeln!(page, "# TYPE {metric} counter");"##,
            "?|result",
        ),
        (
            r##"counter!("requests");
                { let name = "requests"; }
                let _ = writeln!(page, "# TYPE {name} counter");"##,
            "-",
        ),
        (
            r#"counter!("requests", "worker" => w);
               let publish = |name, labels| {
                   recorder.register_counter(&Key::from_parts(name, labels), &meta)
               };
               publish("requests", labels)"#,
            "?|worker",
        ),
        (
            r#"let emit = |name| { counter!(name, "model" => id) };
               emit("requests")"#,
            "model",
        ),
        (
            r#"let emit = |name| { r.register_counter(&Key::from_name(name), &meta) };
               emit("requests")"#,
            "-",
        ),
        (
            r#"counter!("requests");
               let publish = |other| { counter!(name, other) };
               publish("requests")"#,
            "-",
        ),
        (
            r#"counter!("requests");
               { let emit = |name| { counter!(name, labels) }; emit("other"); }
               emit("requests")"#,
            "-",
        ),
        (
            r#"counter!("requests", "worker" => w, "endpoint" => e);
               counter!("requests", "endpoint" => e, "worker" => w);
               counter!("requests", "worker" => w)"#,
            "endpoint,worker|worker",
        ),
        (
            r#"counter!("requests"); counter!("requests", labels);
               counter!("requests", "model" => id)"#,
            "-|?|model",
        ),
    ] {
        let code = format!(r#"describe_counter!("requests", "help"); {records}"#);
        let families = families_in_sources(&[(PathBuf::new(), without_comments(&code))]);
        assert_eq!(
            families["requests"].line("requests"),
            format!("requests counter labels={expected}"),
            "{records}"
        );
    }
}

#[test]
fn registrations_keep_the_kind_and_the_name_after_a_rename() {
    for (record, expected) in [
        (
            "r.register_gauge(&Key::from_name(NEW), &meta)",
            "new recorded=gauge labels=-",
        ),
        (
            r#"r.register_counter(&Key::from_parts("new", vec![Label::new("kind", k)]), &meta)"#,
            "new recorded=counter labels=kind",
        ),
        (
            "r.register_histogram(&metrics::Key::from_parts(NEW, labels), &meta)",
            "new recorded=histogram labels=?",
        ),
        (
            "let emit = |metric: &'static str| {
                   r.register_counter(&Key::from_parts(metric, labels), &meta)
               };
               emit(NEW)",
            "new recorded=counter labels=?",
        ),
    ] {
        let code = format!(r#"describe_gauge!("old", "help"); const NEW: &str = "new"; {record}"#);
        let families = families_in_sources(&[(PathBuf::new(), without_comments(&code))]);
        let rows: Vec<_> = families
            .iter()
            .map(|(name, family)| family.line(name))
            .collect();
        assert_eq!(rows, [expected, "old gauge labels=?"], "{record}");
    }
}

#[test]
fn type_headers_keep_literals_and_resolve_visible_placeholders() {
    for (page, expected) in [
        (
            r##"writeln!(page, "# TYPE smg_new_total counter");"##,
            Some("smg_new_total counter labels=?"),
        ),
        (
            r##"let name = NEW; writeln!(page, "# TYPE name histogram");"##,
            Some("name histogram labels=?"),
        ),
        (
            r##"let name = NEW;
                let help = "Latency";
                let _ = writeln!(page, "# HELP {name} {help}\n# TYPE {name} histogram");"##,
            Some("new histogram labels=?"),
        ),
        (
            r##"writeln!(page, "# TYPE {NEW} gauge");"##,
            Some("new gauge labels=?"),
        ),
        (
            r##"let name = NEW;
                if empty { return; }
                writeln!(page, "# TYPE {name} histogram");"##,
            Some("new histogram labels=?"),
        ),
        (
            r##"let name = NEW; { writeln!(page, "# TYPE {name} summary"); }"##,
            Some("new summary labels=?"),
        ),
        (
            r##"let name = NEW; { let name = "other"; }
                writeln!(page, "# TYPE {name} gauge");"##,
            Some("new gauge labels=?"),
        ),
        (
            r##"let name = NEW; { let name = "other"; writeln!(page, "# TYPE {name} gauge"); }"##,
            Some("other gauge labels=?"),
        ),
        (
            r##"let name = NEW; let name: &str = "other";
                writeln!(page, "# HELP {name} let name = NEW\n# TYPE {name} gauge");"##,
            Some("other gauge labels=?"),
        ),
        (
            r##"let name = NEW; let name = dynamic(); writeln!(page, "# TYPE {name} gauge");"##,
            None,
        ),
        (
            r##"let mut name = NEW; name = dynamic(); writeln!(page, "# TYPE {name} gauge");"##,
            None,
        ),
        (
            r##"let mut name = NEW; name = NEW.trim(); writeln!(page, "# TYPE {name} gauge");"##,
            None,
        ),
        (
            r##"let name: &str; name = NEW; writeln!(page, "# TYPE {name} gauge");"##,
            Some("new gauge labels=?"),
        ),
        (
            r##"{ let name = NEW; } writeln!(page, "# TYPE {name} gauge");"##,
            None,
        ),
    ] {
        let code = format!(r#"const NEW: &str = "new"; {page}"#);
        assert_eq!(page_rows(&code), expected.as_slice(), "{page}");
    }
}

#[test]
fn type_headers_follow_writes_to_the_same_binding_across_blocks() {
    for change in [
        r#"name = "second";"#,
        "{ name = SECOND; }",
        r#"name = SECOND; { let mut name = "other"; name = "inner"; }"#,
        r#"name = SECOND; name == "other";"#,
        r#"name = SECOND; page.name = "other";"#,
        r#"name = SECOND; let help = "name = UNKNOWN;";"#,
        "name = dynamic(); name = SECOND;",
    ] {
        let code = format!(
            r##"const SECOND: &str = "second";
                let mut name = "first";
                writeln!(page, "# TYPE {{name}} gauge");
                {change}
                writeln!(page, "# TYPE {{name}} gauge");"##
        );
        assert_eq!(
            page_rows(&code),
            ["first gauge labels=?", "second gauge labels=?"],
            "{change}"
        );
    }
}

#[test]
fn literal_contents_cannot_hide_a_later_header_binding() {
    for prefix in [
        r#"const _: char = '"';"#,
        r#"const _: u8 = b'"';"#,
        r##"let _ = r#"a " quote"#;"##,
        r##"let _ = br#"a " quote"#;"##,
        r##"let _ = cr#"a " quote"#;"##,
        r#"let _ = "a \" quote";"#,
        "let _ = \"continued\\\n    string\";",
    ] {
        let code = format!(
            r##"{prefix} let name = "latency"; writeln!(page, "# TYPE {{name}} histogram");"##
        );
        assert_eq!(page_rows(&code), ["latency histogram labels=?"], "{prefix}");
    }
}

fn page_rows(code: &str) -> Vec<String> {
    families_in_sources(&[(PathBuf::new(), without_comments(code))])
        .iter()
        .map(|(name, family)| family.line(name))
        .collect()
}

#[test]
fn recorded_lists_only_types_without_a_matching_description() {
    for (code, expected) in [
        (
            r#"describe_counter!("x", "help"); counter!("x"); gauge!("x");"#,
            "x counter recorded=gauge labels=-",
        ),
        (
            r##"writeln!(page, "# TYPE x gauge"); counter!("x");"##,
            "x gauge recorded=counter labels=-|?",
        ),
        (
            r#"describe_counter!("x", "help"); counter!("x");"#,
            "x counter labels=-",
        ),
        (
            r#"gauge!("x"); counter!("x");"#,
            "x recorded=counter/gauge labels=-",
        ),
    ] {
        assert_eq!(page_rows(code), [expected], "{code}");
    }
}

#[test]
fn a_record_only_rename_keeps_both_names_visible() {
    let code = r#"
        describe_gauge!("old", "help");
        const NEW: &str = "new";
        gauge!(NEW);
        counter!("hits");
        r.histogram("latency", &[("rank", rank)]);
        Key::from_parts("queued", vec![Label::new("kind", value)]);
    "#;
    let families = families_in_sources(&[(PathBuf::new(), code.to_owned())]);
    let rows: Vec<_> = families
        .iter()
        .map(|(name, family)| family.line(name))
        .collect();
    assert_eq!(
        rows,
        [
            "hits recorded=counter labels=-",
            "latency recorded=histogram labels=rank,?",
            "new recorded=gauge labels=-",
            "old gauge labels=?",
            "queued recorded=? labels=kind",
        ]
    );
}

#[test]
fn only_paths_inside_the_checkout_exclude_sources() {
    let temp = tempfile::tempdir().expect("a temporary directory");
    for parent in ["tests", "benches", "examples"] {
        let root = temp.path().join(parent).join("smg");
        let source = root.join("crates/product/src");
        fs::create_dir_all(root.join("model_gateway/src")).expect("gateway source directory");
        fs::create_dir_all(source.join(parent)).expect("nested directory");
        fs::write(source.join("lib.rs"), "product").expect("product file");
        fs::write(source.join(parent).join("nested.rs"), "excluded").expect("nested file");
        for excluded in ["tests.rs", "unit_test.rs", "unit_tests.rs"] {
            fs::write(source.join(excluded), "excluded").expect("excluded file");
        }
        assert_eq!(
            product_sources(&root),
            [(source.join("lib.rs"), "product".to_owned())]
        );
    }
}

#[test]
#[should_panic(expected = "missing_source_root")]
fn an_unreadable_directory_names_the_path() {
    let temp = tempfile::tempdir().expect("a temporary directory");
    rust_files(&temp.path().join("missing_source_root"), &mut Vec::new());
}

#[test]
#[should_panic(expected = "unreadable.rs")]
fn an_unreadable_source_names_the_file() {
    let temp = tempfile::tempdir().expect("a temporary directory");
    for sub in SOURCE_ROOTS {
        fs::create_dir_all(temp.path().join(sub)).expect("source directory");
    }
    fs::write(temp.path().join("crates/unreadable.rs"), [0xff]).expect("invalid UTF-8");
    product_sources(temp.path());
}

#[test]
fn a_distribution_needs_its_type_and_its_own_sample() {
    let summary = "# TYPE probe summary";
    let histogram = "# TYPE probe histogram";
    let count = r#"probe_count{snapshot="buckets"} 1"#;
    let bucket = r#"probe_bucket{snapshot="buckets",le="0.5"} 1"#;
    for (kind, sample, bounds, expected) in [
        ("", "", "", None),
        (summary, "", "", None),
        ("", count, "", None),
        (summary, r#"probe_count{snapshot="other"} 1"#, "", None),
        (summary, r#"probe_count{snapshot="buckets"} 0"#, "", None),
        (histogram, count, "", None),
        (summary, count, "", Some("summary")),
        (histogram, count, bucket, Some("buckets=0.5")),
    ] {
        let text = format!("{kind}\n{sample}\n{bounds}");
        assert_eq!(
            rendered_distribution("probe", &text).as_deref(),
            expected,
            "{text}"
        );
    }
}

#[test]
fn repeated_renders_share_the_global_recorder() {
    let names = ["catalogue_probe".to_owned()];
    let first = rendered_buckets(&names);
    assert_eq!(rendered_buckets(&names), first);
}

/// The families described or recorded under a resolvable name, with their types and label sets.
fn families_in_sources(sources: &[(PathBuf, String)]) -> BTreeMap<String, Family> {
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
        r#"\bFamily\s*\{\s*name:\s*"([a-z][a-z0-9_]*)",\s*kind:\s*"(counter|gauge|histogram|summary)""#,
    )
    .expect("a valid pattern");
    let typed_page = Regex::new(&format!(
        r"(?x) \#\s+TYPE\s+ (?:([\w:]+)|{FORMAT_OPEN}(\w+){FORMAT_CLOSE})
               \s+(counter|gauge|histogram|summary)\b"
    ))
    .expect("a valid pattern");
    let scope_tokens = Regex::new(
        r#"(?x) "[^"]*(?:"|\z)
              | [{}]
              | \blet\s+(?:mut\s+)?(\w+)\s*(?::[^=;{}]+)?[=;]
              | \b(\w+)\s*="#,
    )
    .expect("a valid pattern");
    for (file, (_, code)) in sources.iter().enumerate() {
        let declarations = hand_written.captures_iter(code).map(|found| {
            let (_, [name, kind]) = found.extract();
            (name.to_owned(), kind)
        });
        let headers = typed_page.captures_iter(code).filter_map(|found| {
            let name = if let Some(literal) = found.get(1) {
                literal.as_str().to_owned()
            } else {
                let before = &code[..found.get(0)?.start()];
                resolve(file, visible_binding(before, &found[2], &scope_tokens))?
            };
            Some((name, found.get(3)?.as_str()))
        });
        for (name, kind) in declarations.chain(headers) {
            let family = families.entry(name).or_default();
            family.types.insert(kind.to_owned());
            family.record(Some(kind), "?".to_owned());
        }
    }
    assert!(
        unread.is_empty(),
        "the catalogue scan could not resolve family names in {unread:?}"
    );
    let record = Regex::new(
        r"(?x) \b(counter|gauge|histogram)!\(
             | \.(counter|gauge|histogram)\(
             | (?:\.register_(counter|gauge|histogram)\(\s*&\s*(?:\w+::)*)?
               \bKey::from_(?:name|parts)\(",
    )
    .expect("a valid pattern");
    let closure = Regex::new(r"\blet\s+(\w+)\s*=\s*(?:move\s*)?\|\s*(\w+)\b[^|]*\|\s*\{[^{}]*\z")
        .expect("a valid pattern");
    let label_key = Regex::new(r#"^(?:(?:Label::new)?\(\s*)?"([a-z_][a-z0-9_]*)"\s*(?:=>|,)"#)
        .expect("a valid pattern");
    for (file, (_, code)) in sources.iter().enumerate() {
        for call in record.captures_iter(code) {
            let site = call.get(0).expect("record call");
            let arguments = &code[site.end()..];
            let inside = &arguments[..closing_delimiter(arguments, '(', ')')];
            let (first, labels) = inside.split_once(',').unwrap_or((inside, ""));
            let names = if passed_through.is_match(arguments) {
                closure_calls(&closure, &code[..site.start()], first.trim(), arguments)
            } else {
                vec![first]
            };
            let method = call.get(2);
            let kind = call
                .get(1)
                .or(method)
                .or_else(|| call.get(3))
                .map(|m| m.as_str());
            for name in names.into_iter().filter_map(|arg| resolve(file, arg)) {
                families
                    .entry(name)
                    .or_default()
                    .record(kind, label_set(labels, method.is_some(), &label_key));
            }
        }
    }
    families
}

/// Track simple assignments to the nearest recognized `let`. A `for` variable is not recognized, so
/// an assignment to it counts for an outer `let` of the same name.
/// Without a matching `let`, return the placeholder name for constant lookup.
fn visible_binding<'a>(before: &'a str, variable: &'a str, tokens: &Regex) -> &'a str {
    let mut scopes = vec![None];
    for token in tokens.captures_iter(before) {
        let site = token.get(0).expect("a scope token");
        let after = &before[site.end()..];
        match site.as_str() {
            "{" => scopes.push(None),
            "}" => {
                scopes.pop();
            }
            _ if token.get(1).is_some_and(|name| name.as_str() == variable) => {
                let value = if site.as_str().ends_with(';') {
                    ""
                } else {
                    after
                };
                *scopes.last_mut().expect("a declaration has a scope") = Some(value);
            }
            _ if token.get(2).is_some_and(|name| name.as_str() == variable)
                && before[..site.start()].trim_end().ends_with([';', '{', '}'])
                && !after.starts_with(['=', '>']) =>
            {
                if let Some(value) = scopes.iter_mut().flatten().next_back() {
                    *value = after;
                }
            }
            _ => {}
        }
    }
    scopes.into_iter().flatten().next_back().unwrap_or(variable)
}

/// The arguments of the calls of a `let` closure whose first parameter names the record's family. No
/// other brace may stand between the body's opening brace and the record.
fn closure_calls<'a>(
    closure: &Regex,
    before: &str,
    parameter: &str,
    after: &'a str,
) -> Vec<&'a str> {
    let Some(binding) = closure.captures(before).filter(|m| &m[2] == parameter) else {
        return Vec::new();
    };
    let rest = after
        .get(closing_delimiter(after, '{', '}') + 1..)
        .unwrap_or_default();
    let scope = &rest[..closing_delimiter(rest, '{', '}')];
    let call = Regex::new(&format!(r"(?:^|[^\w.:]){}\s*\(", &binding[1])).expect("a closure name");
    call.find_iter(scope).map(|m| &scope[m.end()..]).collect()
}

fn label_set(labels: &str, wrapper: bool, label_key: &Regex) -> String {
    let labels = labels.trim().trim_end_matches(',').trim_end();
    let entries = labels
        .strip_prefix("&[")
        .or_else(|| labels.strip_prefix("vec!["))
        .and_then(|items| items.strip_suffix(']'))
        .unwrap_or(labels);
    let mut depth = 0;
    let mut keys = BTreeSet::new();
    let mut partial = wrapper;
    for entry in entries.split(|c| {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        c == ',' && depth == 0
    }) {
        let entry = entry.trim();
        if let Some(key) = label_key.captures(entry) {
            keys.insert(key[1].to_owned());
        } else if !entry.is_empty() {
            partial = true;
        }
    }
    let mut keys = keys.into_iter().collect::<Vec<_>>();
    if partial {
        keys.push("?".to_owned());
    }
    if keys.is_empty() {
        "-".to_owned()
    } else {
        keys.join(",")
    }
}

/// The first unmatched closing delimiter, or the end of the source.
fn closing_delimiter(text: &str, open: char, close: char) -> usize {
    let mut depth = 1usize;
    for (offset, c) in text.char_indices() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return offset;
            }
        }
    }
    text.len()
}

/// Scan `SOURCE_ROOTS`, including unpublished crates, but skip test, bench and example paths.
fn product_sources(root: &Path) -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    for sub in SOURCE_ROOTS {
        rust_files(&root.join(sub), &mut files);
    }
    files
        .into_iter()
        .filter(|path| {
            let relative = path
                .strip_prefix(root)
                .expect("a source under the checkout");
            let file = relative.file_name().expect("a Rust file").to_string_lossy();
            !relative
                .iter()
                .any(|part| part == "tests" || part == "benches" || part == "examples")
                && file != "tests.rs"
                && !file.ends_with("_test.rs")
                && !file.ends_with("_tests.rs")
        })
        .map(|path| {
            let text = fs::read_to_string(&path)
                .with_context(|| path.display().to_string())
                .expect("read product source");
            let code = without_test_modules(&without_comments(&text));
            (path, code)
        })
        .collect()
}

/// Protect calls and label lists from literal delimiters while keeping format braces distinct.
fn without_comments(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mask = |c: char| match c {
        '{' => FORMAT_OPEN,
        '}' => FORMAT_CLOSE,
        '(' | ')' | '[' | ']' | ',' | '"' => ' ',
        _ => c,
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
            'r' if matches!(next, Some('"' | '#')) => {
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
                        .map(|c| mask(*c)),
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
                        out.push(mask(*c));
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
                        .map(|c| mask(*c)),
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

/// Each histogram family's rendering by the gateway's exporter, installed once per binary: its
/// bucket bounds, or `summary` where no bucket list matches it.
fn rendered_buckets(histograms: &[String]) -> BTreeMap<String, String> {
    static HANDLE: OnceLock<PrometheusHandle> = OnceLock::new();
    let handle = HANDLE.get_or_init(|| {
        start_prometheus(PrometheusConfig {
            port: 0,
            host: "127.0.0.1".to_string(),
            duration_buckets: None,
        })
    });
    for name in histograms {
        histogram!(name.clone(), "snapshot" => "buckets").record(0.0);
    }
    let text = handle.render();
    histograms
        .iter()
        .map(|name| {
            let rendered = rendered_distribution(name, &text)
                .with_context(|| format!("missing or inconsistent distribution for {name}"))
                .expect("the exporter rendered the recorded sample");
            (name.clone(), rendered)
        })
        .collect()
}

fn rendered_distribution(name: &str, text: &str) -> Option<String> {
    let count = format!("{name}_count{{snapshot=\"buckets\"}} ");
    let samples = text.lines().find_map(|line| line.strip_prefix(&count))?;
    if samples.parse::<u64>().ok()? == 0 {
        return None;
    }
    let prefix = format!("# TYPE {name} ");
    let kind = text.lines().find_map(|line| line.strip_prefix(&prefix))?;
    let bucket = format!("{name}_bucket{{snapshot=\"buckets\",le=\"");
    let bounds: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix(&bucket))
        .filter_map(|rest| rest.split_once('"').map(|(bound, _)| bound))
        .filter(|bound| *bound != "+Inf")
        .collect();
    match (kind, bounds.is_empty()) {
        ("summary", true) => Some("summary".to_owned()),
        ("histogram", false) => Some(format!("buckets={}", bounds.join(","))),
        _ => None,
    }
}
