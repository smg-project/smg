//! When a binding matches by a request fact, the lookup's own entry names holders only where
//! the request's profile reads them. Single placement makes the same check before the lookup
//! (`place/tests/request_match.rs`). That profile also governs overlap reports for host-filled
//! columns.

use super::*;

/// A boundary at every block lets the cache-aware binding read and record sent prefixes.
fn aware_by_size() -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    by_size(keyed_by_block(document))
}

/// Keep the original binding for prompts of at least four blocks. Shorter prompts use a profile
/// that reads no holders.
fn by_size(mut document: PolicySpec) -> AppliedSpec {
    let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let plain: ProfileSpec = serde_json::from_str(plain).expect("a profile");
    document.profiles.insert("plain".to_owned(), plain);
    let short = document.bindings[0].clone();
    let long = &mut document.bindings[0];
    long.matcher.prompt_tokens = serde_json::from_str(&format!(r#"{{"min":{}}}"#, 4 * BLOCK)).ok();
    assert!(long.matcher.prompt_tokens.is_some());
    document.bindings.push(short);
    document.bindings[1].profile = Some("plain".into());
    AppliedSpec::validate(&document).expect("the document validates")
}

fn kept(bed: &Bed) -> usize {
    let records = bed.affinity.records.lock();
    let record = records.get(MODEL);
    record.map_or(0, |record| record.predictor.read().len())
}

/// Neither picks nor sheds under the plain binding record placements. The cache-aware profile
/// can learn of those placements only through cache events.
#[test]
fn a_request_is_named_its_holders_where_the_profile_that_decides_it_reads_them() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, aware_by_size(), 4);
    let engine = bed.spec.engine();
    assert!(engine.names_by_request(MODEL, Phase::Single));
    let long = prompt(1_000, 4);
    assert_eq!(engine.names_holders(&request(&long, 7, NOW)), 1);
    assert!(bed.holders(&long, NOW).is_empty());
    bed.decide(&request(&long, 7, NOW), Some(1));
    assert_eq!(bed.holders(&long, NOW), [(1, 0, 4)]);
    let held = kept(&bed);
    assert_ne!(held, 0);

    let (short, other) = (prompt(1_000, 3), prompt(5_000, 3));
    assert_eq!(engine.names_holders(&request(&other, 7, NOW)), 0);
    assert_eq!(bed.decide(&request(&other, 7, NOW), Some(2)), None);
    assert_eq!(bed.decide(&request(&short, 7, NOW), Some(3)), None);
    assert_eq!(bed.decide(&request(&other, 7, NOW), None), None);
    assert_eq!(kept(&bed), held, "the record's count does not move");

    assert!(bed.holders(&prompt(5_000, 5), NOW).is_empty());
    assert_eq!(bed.holders(&prompt(1_000, 6), NOW), [(1, 0, 4)]);
    assert_eq!(kept(&bed), held);
}

#[test]
fn a_fed_pick_states_its_overlap_where_the_requests_own_profile_reads_the_holders() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, aware_by_size(), 4);
    let column = [AffinityFacts {
        overlap_blocks: 4,
        ..AffinityFacts::default()
    }; 4];
    let (long, short) = (prompt(1_000, 4), prompt(1_000, 3));
    let own = RequestFacts {
        affinity: &column,
        ..request(&long, 7, NOW)
    };
    let others = RequestFacts {
        affinity: &column,
        ..request(&short, 7, NOW)
    };
    assert_eq!(bed.states(&own, 1), holds(4, 4, OverlapSource::Index));
    assert_eq!(bed.states(&others, 1), Overlap::NONE);
}

/// For long prompts here the table uses the same profile for naming and accounting. After its
/// deadline the index alone decides. The plain binding still names no rows and records no send.
#[test]
fn an_accounting_time_is_read_from_the_profile_a_fact_of_the_request_picks() {
    let (affinity, _, index) = hosted(true);
    let other = prompt(900_000, 4);
    store(&index.expect("the index"), 0, &hashes_of(&other));
    let bed = Bed::new(affinity, by_size(accounted_document(Some(200))), 4);
    let engine = bed.spec.engine();
    assert!(engine.names_by_request(MODEL, Phase::Single));
    assert_eq!(engine.accounting_for(MODEL, Phase::Single), 200);
    let long = prompt(1_000, 4);
    assert!(bed.holders(&long, NOW).is_empty());
    bed.decide(&request(&long, 7, NOW), Some(2));
    assert_eq!(bed.holders(&long, NOW + 200 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&long, NOW + 201 * MS).is_empty());
    let held = kept(&bed);
    assert_eq!(held, 4);

    let short = prompt(5_000, 3);
    assert_eq!(engine.names_holders(&request(&short, 7, NOW)), 0);
    assert_eq!(bed.decide(&request(&short, 7, NOW), Some(3)), None);
    assert_eq!(kept(&bed), held, "the record's count does not move");
}

/// With no request fields, a phase with a holder reader uses the list's table without a
/// per-request check, even for a model whose profile reads no holders.
#[test]
fn a_document_that_states_no_request_field_names_holders_by_its_lists_table() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let plain: ProfileSpec = serde_json::from_str(plain).expect("a profile");
    document.profiles.insert("plain".to_owned(), plain);
    let mut other = document.bindings[0].clone();
    other.matcher.model = "other-*".to_owned();
    other.profile = Some("plain".into());
    document.bindings.insert(0, other);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, spec, 4);
    let engine = bed.spec.engine();

    let asked = prompt(1_000, 4);
    let own = request(&asked, 7, NOW);
    let others = RequestFacts {
        model: "other-1",
        ..own
    };
    assert_eq!(engine.names_holders(&own), 1);
    assert_eq!(engine.names_holders(&others), 0);
    let by_request = |model| engine.names_by_request(model, Phase::Single);
    assert!(!by_request(MODEL) && !by_request("other-1"));
    assert_eq!(bed.decide(&others, Some(2)), None);
    assert!(bed.decide(&own, Some(1)).is_some());
    assert_eq!(bed.holders(&asked, NOW), [(1, 0, 4)]);
}

/// With `asking_by_placing_calls`, the two profiles can use separate caps. Their tables share the
/// model's record, so the wide profile can see both workers the narrow profile sent to, and the
/// list's rows by id, built once for the list and not again for the later set.
#[test]
fn two_profiles_that_read_rows_of_their_own_are_each_named_by_their_own_table() {
    use crate::{
        document::spec::{BestParams, PickStage, ProfileNames},
        stages::registry::StageRegistry,
    };

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    let rest = document.bindings[0].clone();
    let held = rest.profile.as_ref().and_then(ProfileNames::one);
    let held = held.expect("the preset's profile");
    let mut narrow = document.profiles[held].clone();
    narrow.pick = PickStage::Best(BestParams { sample: 1 }).into();
    document.profiles.insert("narrow".to_owned(), narrow);
    let least = format!(r#"{{"min":{}}}"#, 4 * BLOCK);
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(&least).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(rest);
    document.bindings[1].profile = Some("narrow".into());
    assert!(AppliedSpec::validate(&document).is_err());
    let sum = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &sum, &[]).expect("the sum takes it");
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, spec, 4);
    let engine = bed.spec.engine();
    let (long, short) = (prompt(1_000, 4), prompt(5_000, 3));
    assert_eq!(engine.names_holders(&request(&long, 7, NOW)), 1);
    assert_eq!(engine.names_holders(&request(&short, 7, NOW)), 2);

    for target in [1, 2] {
        bed.decide(&request(&long, 7, NOW), Some(target));
        bed.decide(&request(&short, 7, NOW), Some(target));
    }
    let rows = |prompt: &PromptHashes| {
        let mut held = bed.holders(prompt, NOW);
        held.sort_unstable();
        held
    };
    assert_eq!(rows(&long), [(1, 0, 4), (2, 0, 4)]);
    assert_eq!(rows(&short).len(), 1);
    let cap = |pool: &PoolAffinity| pool.table.load().as_deref().map(|table| table.cap);
    let later = bed.pool.later.get().expect("a later set was asked");
    assert_eq!(
        (cap(&bed.pool), later.len(), cap(&later[0])),
        (Some(16), 1, Some(1))
    );
    assert!(
        Arc::ptr_eq(
            bed.pool.rows.get().expect("rows"),
            later[0].rows.get().expect("rows")
        ),
        "one list, one set of its rows"
    );
    let table = |pool: &PoolAffinity| pool.table.load_full().expect("the set's table");
    let (own, theirs) = (table(&bed.pool), table(&later[0]));
    assert!(
        own.by_id.is(&theirs.by_id),
        "the later set's table reads the list's map"
    );
    assert_eq!(rows(&prompt(5_000, 5)), [(1, 0, 3), (2, 0, 3)]);
}
