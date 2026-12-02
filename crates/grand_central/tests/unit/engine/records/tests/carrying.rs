//! The cut of a list by the labels a binding of its document holds its
//! workers to (`match.labels`).

use super::*;
use crate::stages::registry::StageRegistry;

/// A worker at `at` whose registration carries `labels`.
fn carrying(at: usize, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let mut made = <BasicWorkerBuilder>::new(url(at)).health_config(no_health_check());
    for &(name, value) in labels {
        made = made.label(name, value);
    }
    Arc::new(made.build())
}

/// A list cuts once, at its making, the places of the rows that carry each
/// mask a binding of its document holds: ascending, a mask its own, and
/// none where no row carries the mask. A request its host holds to places
/// takes the meet of the two, in the places' order, written into its
/// caller's list: a request held to none borrows the cut and writes
/// nothing. A mask no binding holds names no place. Under a document none
/// of whose bindings lists a label, a list cuts nothing.
///
/// A cut is read by its mask's place among the document's masks too,
/// ascending, with the rotation key of the set of its rows: the key a
/// whole decision that kept every one of them turns by.
#[test]
fn a_list_cuts_the_places_of_the_rows_that_carry_each_bindings_labels() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold","zone","pool=fast"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"gold-*","labels":["tier=gold"]},"profile":"turns"},
          {"match":{"model":"zoned-*","labels":["zone","tier=gold"]},"profile":"turns"},
          {"match":{"model":"fast-*","labels":["pool=fast"]},"profile":"turns"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().holding_labels();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let spec = spec.expect("the document validates");
    let workers = vec![
        carrying(0, &[("tier", "gold"), ("zone", "a")]),
        carrying(1, &[("tier", "gold")]),
        carrying(2, &[("zone", "b")]),
        carrying(3, &[]),
        carrying(4, &[("tier", "gold"), ("zone", "c")]),
    ];
    let clock = DecisionClock::new();
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (gold, zoned, fast) = (0b001, 0b011, 0b100);
    let none: [u32; 0] = [];
    let mut kept = Vec::new();
    assert_eq!(pool.carrying_among(gold, None, &mut kept), [0, 1, 4]);
    assert_eq!(pool.carrying_among(zoned, None, &mut kept), [0, 4]);
    assert_eq!(pool.carrying_among(fast, None, &mut kept), none);
    assert!(
        kept.is_empty(),
        "a request held to no place borrows the cut"
    );

    let stated = [1, 2, 4, 9];
    assert_eq!(pool.carrying_among(gold, Some(&stated), &mut kept), [1, 4]);
    assert_eq!(kept, [1, 4]);
    let stated = [1, 2, 3];
    assert_eq!(pool.carrying_among(zoned, Some(&stated), &mut kept), none);
    assert_eq!(pool.carrying_among(gold, Some(&none), &mut kept), none);
    // The mask of `zone` alone is no binding's.
    assert_eq!(pool.carrying_among(0b010, None, &mut kept), none);

    let key = |places: &[u32]| RoundRobin::set_key(pool.fixed(), places);
    assert_eq!(pool.cut_at(0), Some((&[0, 1, 4][..], key(&[0, 1, 4]))));
    assert_eq!(pool.cut_at(1), Some((&[0, 4][..], key(&[0, 4]))));
    assert_eq!(pool.cut_at(2), Some((&none[..], RoundRobin::KEY_OF_NONE)));
    assert_eq!(pool.cut_at(3), None);

    let plain = PoolRecords::new(&workers, &applied("round_robin"), &clock);
    assert!(plain.carrying.is_empty());
}
