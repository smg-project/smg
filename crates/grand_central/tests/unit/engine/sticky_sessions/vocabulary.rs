//! The words of the table's code: each watched word names one thing in the
//! module and in every case file it pulls in.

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

/// Each watched word and the only identifiers that may carry it. `held` and
/// `holds` say a table, a key or an entry contains something; the `stand`
/// words name `Claim::Standing`, a claim not written; `told` names the word
/// of a lease that reaches the table, and `Told` is the spec's own variant.
const MEANINGS: [(&[&str], &[&str]); 3] = [
    (
        &["hold", "holds", "held"],
        &[
            "held",
            "holds",
            "a_key_is_held_with_the_instant_its_rule_forgets_it",
            "a_removal_from_a_count_below_the_keys_held_stops_in_a_debug_build",
            "an_entry_a_claim_makes_holds_its_pin_to_the_end_its_rule_gives",
            "a_key_that_holds_one_worker_twice_is_walked_by_its_first_write_that_asks",
            "a_moved_claim_of_a_key_that_holds_one_worker_twice_is_read_on_the_walked_entry",
            "a_table_that_holds_no_key_files_no_absence",
            "a_full_table_records_no_further_key_and_answers_the_keys_it_holds",
        ],
    ),
    (
        &["stand", "stands", "standing", "stood"],
        &["Standing", "standing"],
    ),
    (
        &["told"],
        &[
            "told_under",
            "Told",
            "a_withdrawn_claims_lease_told_again_moves_nothing",
        ],
    ),
];

/// The identifiers of a source, outside comments and string literals.
fn identifiers(source: &str) -> impl Iterator<Item = &str> {
    source.lines().flat_map(|line| {
        let code = line.split("//").next().unwrap_or_default();
        code.split('"')
            .step_by(2)
            .flat_map(|outside| outside.split(|c: char| !(c.is_alphanumeric() || c == '_')))
            .filter(|token| token.starts_with(|c: char| c.is_alphabetic() || c == '_'))
    })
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

#[test]
fn each_watched_word_names_one_thing_in_the_module_and_its_cases() {
    let mut strays = BTreeSet::new();
    for (file, source) in SOURCES {
        for identifier in identifiers(source) {
            let words = words(identifier);
            for (watched, allowed) in MEANINGS {
                let carries = words.iter().any(|word| watched.contains(&word.as_str()));
                if carries && !allowed.contains(&identifier) {
                    strays.insert(format!("{file}: {identifier}"));
                }
            }
        }
    }
    assert_eq!(strays, BTreeSet::new());
}

#[test]
fn an_identifiers_words_are_read_in_snake_and_camel_case() {
    assert_eq!(words("the_id_that_stands"), ["the", "id", "that", "stands"]);
    assert_eq!(words("HELD_KEYS"), ["held", "keys"]);
    assert_eq!(words("LastReplaced"), ["last", "replaced"]);
    let code = format!("let held = 1; // stands\nf({q}stood{q}, told);", q = '"');
    let found: Vec<_> = identifiers(&code).collect();
    assert_eq!(found, ["let", "held", "f", "told"]);
}
