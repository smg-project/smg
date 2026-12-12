//! Watched names in code need their owner in declarations and paths, including grouped imports.
//! A test may bind `held` regardless of where `#[test]` appears among its attributes.

use std::collections::BTreeSet;

const SOURCES: [(&str, &str); 9] = [
    (
        "sticky_sessions.rs",
        include_str!("../../../../src/engine/sticky_sessions.rs"),
    ),
    ("tests.rs", include_str!("tests.rs")),
    ("claims.rs", include_str!("claims.rs")),
    ("expiry.rs", include_str!("expiry.rs")),
    ("invariants.rs", include_str!("invariants.rs")),
    ("membership.rs", include_str!("membership.rs")),
    ("room_back.rs", include_str!("room_back.rs")),
    ("shards.rs", include_str!("shards.rs")),
    ("vocabulary.rs", include_str!("vocabulary.rs")),
];

const WATCHED: &[&str] = &[
    "hold", "holds", "held", "stand", "stands", "standing", "stood", "told",
];

const TEST_NAMES: &[&str] = &[
    "a_key_is_held_with_the_instant_its_rule_forgets_it",
    "a_removal_from_a_count_below_the_keys_held_stops_in_a_debug_build",
    "an_entry_a_claim_makes_holds_its_pin_to_the_end_its_rule_gives",
    "a_key_that_holds_one_worker_twice_is_walked_by_its_first_write_that_asks",
    "a_moved_claim_of_a_key_that_holds_one_worker_twice_is_read_on_the_walked_entry",
    "a_table_that_holds_no_key_files_no_absence",
    "a_full_table_records_no_further_key_and_answers_the_keys_it_holds",
    "a_withdrawn_claims_lease_told_again_moves_nothing",
];

fn after_block_comment(body: &str) -> &str {
    let mut depth = 1;
    let mut chars = body.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '/' if chars.as_str().starts_with('*') => depth += 1,
            '*' if chars.as_str().starts_with('/') => depth -= 1,
            _ => continue,
        }
        chars.next();
        if depth == 0 {
            break;
        }
    }
    chars.as_str()
}

fn after_literal(source: &str) -> Option<&str> {
    let text = source.strip_prefix(['b', 'c']).unwrap_or(source);
    if let Some(raw) = text.strip_prefix('r') {
        let quoted = raw.trim_start_matches('#');
        let body = quoted.strip_prefix('"')?;
        let hashes = &raw[..raw.len() - quoted.len()];
        return body
            .split_once(&format!("\"{hashes}"))
            .map(|(_, rest)| rest);
    }

    let mut chars = text.chars();
    let quote = chars.next()?;
    // A lifetime has neither an escape nor a closing quote after one character.
    match quote {
        '"' => {}
        '\'' if chars.as_str().starts_with('\\') || chars.clone().nth(1) == Some('\'') => {}
        _ => return None,
    }
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            chars.next();
        } else if ch == quote {
            return Some(chars.as_str());
        }
    }
    None
}

fn tokens(mut source: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    while let Some(first) = source.chars().next() {
        if let Some(rest) = source.strip_prefix("//") {
            source = rest.split_once('\n').map_or("", |(_, rest)| rest);
        } else if let Some(rest) = source.strip_prefix("/*") {
            source = after_block_comment(rest);
        } else if let Some(rest) = after_literal(source) {
            source = rest;
        } else if let Some(rest) = source.strip_prefix("::") {
            tokens.push("::");
            source = rest;
        } else if first.is_alphanumeric() || first == '_' {
            let start = source.strip_prefix("r#").unwrap_or(source);
            let end = start
                .find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(start.len());
            let (word, rest) = start.split_at(end);
            if !first.is_ascii_digit() {
                tokens.push(word);
            }
            source = rest;
        } else {
            let (punctuation, rest) = source.split_at(first.len_utf8());
            if !first.is_whitespace() {
                tokens.push(punctuation);
            }
            source = rest;
        }
    }
    tokens
}

/// The lower-case words of an identifier, in snake or camel case.
fn words(identifier: &str) -> Vec<String> {
    let mut words = Vec::new();
    for part in identifier.split('_').filter(|part| !part.is_empty()) {
        if !part.contains(char::is_lowercase) {
            words.push(part.to_lowercase());
            continue;
        }
        let mut word = String::new();
        for c in part.chars() {
            if c.is_uppercase() && !word.is_empty() {
                words.push(std::mem::take(&mut word));
            }
            word.extend(c.to_lowercase());
        }
        words.push(word);
    }
    words
}

#[derive(PartialEq, Eq)]
enum Scope<'a> {
    Impl(&'a str),
    Variants(&'a str),
    Test,
    Block,
}

impl<'a> Scope<'a> {
    fn at_brace(before: &[&'a str]) -> Self {
        let mut attributes = match before {
            [.., "impl" | "for", item] => return Self::Impl(item),
            [.., "enum", item] | [.., item, "::"] => return Self::Variants(item),
            [attributes @ .., "fn", _, "(", ")"] => attributes,
            _ => return Self::Block,
        };
        while attributes.ends_with(&["]"]) {
            let Some(start) = attributes.iter().rposition(|&token| token == "#") else {
                break;
            };
            if attributes[start..] == ["#", "[", "test", "]"] {
                return Self::Test;
            }
            attributes = &attributes[..start];
        }
        Self::Block
    }
}

enum Member {
    Method,
    Function,
    Variant,
}

/// `held` and `holds` mean containment. The `stand` words name an unwritten
/// claim and `told` names a lease notice or the spec's own variant.
fn permitted(name: &str, before: &[&str], next: Option<&str>, scopes: &[Scope<'_>]) -> bool {
    let (owner, kind) = match name {
        "held" | "told_under" => ("SessionTable", Member::Method),
        "holds" => ("Entry", Member::Method),
        "standing" => ("Claim", Member::Function),
        "Standing" => ("Claim", Member::Variant),
        "Told" => ("RulePlaced", Member::Variant),
        _ => return before.ends_with(&["fn"]) && TEST_NAMES.contains(&name),
    };
    let enclosing_impl = scopes.iter().rev().find_map(|scope| match scope {
        Scope::Impl(item) => Some(*item),
        _ => None,
    });
    match before {
        [.., "fn"] => {
            !matches!(kind, Member::Variant) && scopes.last() == Some(&Scope::Impl(owner))
        }
        [.., "Self", "::"] => enclosing_impl == Some(owner),
        [.., item, "::"] => *item == owner,
        [.., receiver, "."] => {
            matches!(kind, Member::Method)
                && next == Some("(")
                && (*receiver != "self" || enclosing_impl == Some(owner))
        }
        [.., "{" | "," | "]"] if matches!(kind, Member::Variant) => {
            scopes.last() == Some(&Scope::Variants(owner))
        }
        _ => name == "held" && scopes.contains(&Scope::Test),
    }
}

fn strays(source: &str) -> BTreeSet<&str> {
    let tokens = tokens(source);
    let mut scopes = Vec::new();
    let mut strays = BTreeSet::new();
    for (index, &name) in tokens.iter().enumerate() {
        let before = &tokens[..index];
        match name {
            "{" => scopes.push(Scope::at_brace(before)),
            "}" => {
                scopes.pop();
            }
            _ if name.starts_with(|c: char| c.is_alphabetic() || c == '_') => {
                let watched = words(name)
                    .iter()
                    .any(|word| WATCHED.contains(&word.as_str()));
                if watched && !permitted(name, before, tokens.get(index + 1).copied(), &scopes) {
                    strays.insert(name);
                }
            }
            _ => {}
        }
    }
    strays
}

#[test]
fn each_watched_word_names_one_thing_in_the_module_and_its_cases() {
    let mut found = BTreeSet::new();
    for (file, source) in SOURCES {
        for name in strays(source) {
            found.insert(format!("{file}: {name}"));
        }
    }
    assert_eq!(found, BTreeSet::new());
}

#[test]
fn only_identifiers_in_code_get_checked_against_their_owner() {
    let cases: &[(&str, &[&str])] = &[
        ("impl Claim { pub(crate) fn standing() {} }", &[]),
        ("impl SessionTable { fn standing(&self) {} }", &["standing"]),
        ("impl Claim {} fn standing() {}", &["standing"]),
        ("impl Claim { fn f() { let standing = 1; } }", &["standing"]),
        ("impl Claim { fn f() { Self::standing(); } }", &[]),
        ("impl Entry { fn f() { Self::standing(); } }", &["standing"]),
        ("Claim::standing(); Claim::Standing(id, pins);", &[]),
        ("SessionTable::standing();", &["standing"]),
        ("self.standing(entry, target);", &["standing"]),
        ("enum Claim { Made, Standing(u8) }", &[]),
        ("enum Pin { Standing }", &["Standing"]),
        ("Pin::Standing; Spec::Told", &["Standing", "Told"]),
        ("use Claim::{Made, Standing};", &[]),
        ("use Pin::{Standing};", &["Standing"]),
        ("use crate::{Claim::{Standing}, RulePlaced::{Told}};", &[]),
        ("use {Claim::{Made}, Pin::{Standing}};", &["Standing"]),
        ("impl Entry { fn holds(&self) {} }", &[]),
        ("impl Lock { fn held(&self) {} }", &["held"]),
        ("impl Claim { fn told_under(&self) {} }", &["told_under"]),
        ("#[test] fn f() { let held = table.held(key); }", &[]),
        (
            r#"#[test] #[should_panic(expected = "pin")] fn f() { let held = table.held(key); }"#,
            &[],
        ),
        ("#[ignore] #[test] fn f() { let held = 1; }", &[]),
        (
            "#[test] #[ignore] #[should_panic] fn f() { let held = 1; }",
            &[],
        ),
        ("#[cfg(test)] fn f() { let held = 1; }", &["held"]),
        (
            "#[test] fn f() {} #[inline] fn g() { let held = 1; }",
            &["held"],
        ),
        ("struct Lock { held: bool }", &["held"]),
        (r#"f("https://worker", told);"#, &["told"]),
        ("/* stood */", &[]),
        ("/* outer /* nested */\n stood */ told", &["told"]),
        ("// stood\ntold", &["told"]),
        ("\"the claim \\\n    stands behind it\"; told", &["told"]),
        (r#""a \" stood"; told"#, &["told"]),
        (r#"'"'; told"#, &["told"]),
        (r##"r#"a " stood"#; told"##, &["told"]),
        (r##"br#"a " stood"#; b'\''; b"stood"; told"##, &["told"]),
        ("fn f<'a>(x: &'a u8) { let r#stood = x; }", &["stood"]),
    ];
    for &(source, expected) in cases {
        let found: Vec<_> = strays(source).into_iter().collect();
        assert_eq!(found, expected, "{source}");
    }
}

#[test]
fn an_identifiers_words_are_read_in_snake_and_camel_case() {
    assert_eq!(words("the_id_that_stands"), ["the", "id", "that", "stands"]);
    assert_eq!(words("HELD_KEYS"), ["held", "keys"]);
    assert_eq!(words("LastReplaced"), ["last", "replaced"]);
    let code = "let held = 1; // stands\nf(\"stood\", told);";
    assert_eq!(
        tokens(code),
        ["let", "held", "=", ";", "f", "(", ",", "told", ")", ";"]
    );
}
