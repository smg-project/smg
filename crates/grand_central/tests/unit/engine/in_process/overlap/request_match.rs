//! The lookup that names a request's holders under a document one of whose
//! bindings matches by a fact of the request, by its own entry: a request
//! is named them where the profile that decides it reads them, and no
//! other request is. The engine's own single decision asks that ahead of
//! the lookup (`place/tests/request_match.rs`).

use super::*;

/// Prompts of four blocks or more under the cache-aware profile, by a
/// binding that matches by the prompt's size, and every other request
/// under a profile that reads no holder. The index is a hash index with a
/// boundary at every block ([`keyed_by_block`]), so a decision that is
/// named its rows reads and writes the record of sent prefixes.
fn aware_by_size() -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    by_size(keyed_by_block(document))
}

/// `document` with its one binding matched by the prompt's size, four
/// blocks or more, and every other request under a profile that reads no
/// holder.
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

/// How many placements the record of sent prefixes holds for the bed's
/// model: zero where no table asked for the record yet.
fn kept(bed: &Bed) -> usize {
    let records = bed.affinity.records.lock();
    let record = records.get(MODEL);
    record.map_or(0, |record| record.predictor.read().len())
}

/// A request the holders' profile decides is named its rows, and its pick
/// is kept for the worker picked: the prompt's next request names that
/// worker. A request another binding's profile decides is named no row,
/// by a pick or by a shed, and the record's count does not move. So the
/// record knows nothing of a prompt that went by the other binding: a
/// longer prompt that begins with it is named no holder, and the holders'
/// profile learns of it by the workers' cache events alone.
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

    // One block short of the binding's bound, and another prompt of that
    // size: the other binding's.
    let (short, other) = (prompt(1_000, 3), prompt(5_000, 3));
    assert_eq!(engine.names_holders(&request(&other, 7, NOW)), 0);
    assert_eq!(bed.decide(&request(&other, 7, NOW), Some(2)), None);
    assert_eq!(bed.decide(&request(&short, 7, NOW), Some(3)), None);
    assert_eq!(bed.decide(&request(&other, 7, NOW), None), None);
    assert_eq!(kept(&bed), held, "the record's count does not move");

    // What went by the other binding is unknown to the record.
    assert!(bed.holders(&prompt(5_000, 5), NOW).is_empty());
    // What the holders' profile was sent stands, for a longer prompt too.
    assert_eq!(bed.holders(&prompt(1_000, 6), NOW), [(1, 0, 4)]);
    assert_eq!(kept(&bed), held);
}

/// A pick over a column its host filled states what the column says of its
/// worker where the profile that decides the request reads who holds a
/// prompt, and nothing where another binding's profile decides it: the
/// statement goes by the request's own binding, as the naming does.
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

/// The accounting time is read from the profile that reads who holds a
/// prompt, where a binding picks that profile by a fact of the request:
/// the list's table reads its time of the profile its naming goes by. Over
/// a tree index that holds a block of another prompt, a long prompt's pick
/// is named to an equal prompt inside the time, and behind the time the
/// index decides alone. A request the other binding's profile decides is
/// named no row and writes nothing, under the time too.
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

/// Under a document that states no request field every request of a phase
/// a binding of which reads the holders goes to its list's table, as
/// before: a model whose own profile reads none is told so there, and its
/// request is named no row. The request's own word is asked of no such
/// list: it answers by the request's profile all the same.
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

/// Two profiles of one model's requests may each read who holds a prompt
/// by rows of its own, over a catalog that says its host reads holders by
/// the profile: the sum of the placing calls says it. Here prompts of four
/// blocks or more go under the cache-aware profile, which is named sixteen
/// rows a list, and the rest under that profile with a sample of one,
/// which is named one. The list keeps a table for each, and a request is
/// named its holders by its own profile's cap.
///
/// The record of sent prefixes is the model's, and both profiles read it:
/// a long prompt that begins with a short one is named the workers the
/// short one was sent to.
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
    // The stock catalog refuses the later binding, and the sum takes it.
    assert!(AppliedSpec::validate(&document).is_err());
    let sum = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &sum, &[]).expect("the sum takes it");
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, spec, 4);
    let engine = bed.spec.engine();
    let (long, short) = (prompt(1_000, 4), prompt(5_000, 3));
    assert_eq!(engine.names_holders(&request(&long, 7, NOW)), 1);
    assert_eq!(engine.names_holders(&request(&short, 7, NOW)), 2);

    // Each prompt is sent to two workers. The wide profile is named both
    // of its prompt's, and the narrow one a single row.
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
    // The two tables stand apart: the list's own, and the later set's.
    let cap = |pool: &PoolAffinity| pool.table.load().as_deref().map(|table| table.cap);
    let later = bed.pool.later.get().expect("a later set was asked");
    assert_eq!(
        (cap(&bed.pool), later.len(), cap(&later[0])),
        (Some(16), 1, Some(1))
    );
    // What the narrow profile sent is in the model's record: a long prompt
    // that begins with it is named both workers.
    assert_eq!(rows(&prompt(5_000, 5)), [(1, 0, 3), (2, 0, 3)]);
}
