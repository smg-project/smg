use super::*;
use crate::stages::registry::StageRegistry;

fn carrying(at: usize, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
    let mut made = <BasicWorkerBuilder>::new(url(at)).health_config(no_health_check());
    for &(name, value) in labels {
        made = made.label(name, value);
    }
    Arc::new(made.build())
}

#[test]
fn a_list_cuts_the_places_of_the_rows_that_carry_each_bindings_labels() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold","zone","pool=fast"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"turns"},
          {"match":{"model":"zoned-*"},"labels":["zone","tier=gold"],"profile":"turns"},
          {"match":{"model":"fast-*"},"labels":["pool=fast"],"profile":"turns"},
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

    #[cfg(feature = "in-process")]
    {
        let gold_cut = pool.carrying(gold);
        assert_eq!(
            pool.bits_of(gold_cut),
            Some(&[(1u64 << 0) | (1u64 << 1) | (1u64 << 4)][..])
        );
        assert_eq!(pool.bits_of(&gold_cut[..2]), None);
        assert_eq!(pool.bits_of(&[0, 1, 4]), None);
        assert_eq!(pool.bits_of(&none), Some(&[][..]));
        let wide: Vec<_> = (0..70)
            .map(|at| {
                let labels: &[(&str, &str)] = if at == 64 { &[("tier", "gold")] } else { &[] };
                carrying(at, labels)
            })
            .collect();
        let wide = PoolRecords::new(&wide, &spec, &clock);
        assert_eq!(wide.bits_of(wide.carrying(gold)), Some(&[0u64, 1u64][..]));
    }
}

#[test]
fn staff_positions_precomputes_winning_positions_per_cut_and_reuses_unique_cuts() {
    let clock = DecisionClock::new();
    let catalog = StageRegistry::builtin().holding_labels();
    let gold = 0b01;

    // 0. Policy without load-limited admissions skips winning_positions even on duplicate IDs.
    let plain_text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"turns"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let plain_doc: PolicySpec = serde_json::from_str(plain_text).expect("a well-formed document");
    let plain_spec = AppliedSpec::validate_in(&plain_doc, &catalog, &[]).expect("validates");
    let _ = take_winning_position_runs();
    let _ = PoolRecords::new(
        &[
            carrying(1, &[("tier", "gold")]),
            carrying(1, &[("tier", "gold")]),
        ],
        &plain_spec,
        &clock,
    );
    assert_eq!(
        take_winning_position_runs(),
        0,
        "policy without load-limited admissions must not run winning_positions"
    );

    // Policy with load-limited admission on both gold and whole-list bindings, plus unadmitted fast.
    let both_text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold","pool=fast"]},
        "admissions":{"batch":{"load_limits":{"single":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]}}},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"turns","admission":"batch"},
          {"match":{"model":"fast-*"},"labels":["pool=fast"],"profile":"turns"},
          {"match":{"model":"*"},"profile":"turns","admission":"batch"}]}"#;
    let both_doc: PolicySpec = serde_json::from_str(both_text).expect("a well-formed document");
    let spec = AppliedSpec::validate_in(&both_doc, &catalog, &[]).expect("validates");

    // 1. Unique IDs: zero winning_positions runs and zero extra allocation.
    let _ = take_winning_position_runs();
    let unique = PoolRecords::new(
        &[
            carrying(0, &[("tier", "gold")]),
            carrying(1, &[]),
            carrying(2, &[("tier", "gold")]),
        ],
        &spec,
        &clock,
    );
    assert_eq!(take_winning_position_runs(), 0);
    assert!(unique.places_by_id().is_some());
    assert_eq!(unique.staff_positions(0), None);
    let unique_gold = unique.staff_positions(gold).expect("gold cut");
    assert_eq!(unique_gold, [0, 2]);
    assert!(ptr::eq(
        unique_gold.as_ptr(),
        unique.carrying(gold).as_ptr()
    ));

    // 2. Duplicate ID outside the label cut: whole list drops earlier duplicate, admitted gold cut
    // reuses `places`, and unadmitted fast cut does not run winning_positions (2 runs total).
    let _ = take_winning_position_runs();
    let outside = PoolRecords::new(
        &[
            carrying(10, &[("pool", "fast")]),
            carrying(10, &[("pool", "fast")]),
            carrying(11, &[("tier", "gold")]),
            carrying(12, &[("tier", "gold")]),
        ],
        &spec,
        &clock,
    );
    assert_eq!(take_winning_position_runs(), 2);
    assert!(outside.places_by_id().is_none());
    assert_eq!(outside.staff_positions(0), Some(&[1, 2, 3][..]));
    let outside_gold = outside.staff_positions(gold).expect("gold cut");
    assert_eq!(outside_gold, [2, 3]);
    assert!(
        ptr::eq(outside_gold.as_ptr(), outside.carrying(gold).as_ptr()),
        "duplicate outside label cut must reuse cut.places with no extra slice"
    );

    // 3. Duplicate (id, dp_rank) inside the cut keeps last occurrence; same ID with distinct dp_rank
    // stays; gold row shadowed by a non-gold duplicate stays in the gold cut.
    let ranked = |at: usize, rank: usize, labels: &[(&str, &str)]| -> Arc<dyn Worker> {
        let mut made = <BasicWorkerBuilder>::new(url(at))
            .health_config(no_health_check())
            .dp_config(rank, 2);
        for &(name, value) in labels {
            made = made.label(name, value);
        }
        Arc::new(made.build())
    };
    let workers = vec![
        ranked(20, 0, &[("tier", "gold")]),
        ranked(21, 0, &[("tier", "gold")]),
        ranked(22, 1, &[("tier", "gold")]),
        carrying(23, &[("tier", "gold")]),
        carrying(23, &[]),
    ];
    let mut index = 0usize;
    let _ = take_winning_position_runs();
    let inside = PoolRecords::with_fixed_facts(&workers, &spec, &clock, |_| {
        let mut facts = FixedFacts::default();
        if index < 3 {
            facts.id = Some(WorkerId(7));
        }
        index += 1;
        facts
    });
    assert_eq!(take_winning_position_runs(), 2);
    assert!(inside.places_by_id().is_none());
    assert_eq!(inside.staff_positions(0), Some(&[1, 2, 4][..]));
    assert_eq!(inside.staff_positions(gold), Some(&[1, 2, 3][..]));
    assert_eq!(inside.carrying(gold), [0, 1, 2, 3]);
}

fn many_mask_spec(admit_mask_one: bool, admit_default: bool) -> AppliedSpec {
    use std::fmt::Write as _;

    let labels: Vec<String> = (0..10).map(|bit| format!("k{bit}")).collect();
    let mut bindings = String::new();
    for mask in 1u64..1024 {
        let chosen: Vec<&str> = labels
            .iter()
            .enumerate()
            .filter(|&(bit, _)| mask & (1 << bit) != 0)
            .map(|(_, name)| name.as_str())
            .collect();
        let labels_json = serde_json::to_string(&chosen).expect("labels serialize");
        let adm = if admit_mask_one && mask == 1 {
            r#","admission":"batch""#
        } else {
            ""
        };
        let _ = write!(
            bindings,
            r#"{{"match":{{"model":"m-{mask}"}},"labels":{labels_json},"profile":"turns"{adm}}},"#
        );
    }
    let default_adm = if admit_default {
        r#","admission":"batch""#
    } else {
        ""
    };
    let _ = write!(
        bindings,
        r#"{{"match":{{"model":"*"}},"profile":"turns"{default_adm}}}"#
    );
    let view_labels = serde_json::to_string(&labels).expect("view labels serialize");
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
        "view":{{"labels":{view_labels}}},
        "admissions":{{"batch":{{"load_limits":{{"single":[{{"limit":2,"metrics":[{{"name":"sent.requests"}}]}}]}}}}}},
        "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
        "bindings":[{bindings}]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().holding_labels();
    AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates")
}

#[test]
fn staff_positions_precomputes_mask_eligibility_without_quadratic_binding_scans() {
    use crate::engine::framework::admission::{
        take_binding_admission_checks, take_staffs_mask_calls,
    };

    let clock = DecisionClock::new();
    let all_labels: Vec<(String, &'static str)> = (0..10).map(|b| (format!("k{b}"), "1")).collect();
    let all_pairs: Vec<(&str, &str)> = all_labels.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let unlabelled = [carrying(1, &[]), carrying(1, &[])];
    let fully_labelled = [carrying(2, &all_pairs), carrying(2, &all_pairs)];

    // 1. 1,023 distinct unadmitted masks + 1 load-limited default (mask 0): O(1) lookup, zero
    // binding inspections or per-mask work in cuts_of whether label cuts are empty or full.
    let _ = take_binding_admission_checks();
    let default_only = many_mask_spec(false, true);
    assert!(
        take_binding_admission_checks() >= 1024,
        "policy construction must inspect bindings once when precomputing staffed_masks"
    );
    assert_eq!(default_only.engine().label_masks().len(), 1023);
    assert!(default_only.engine().staffs_mask(0));
    assert!(!default_only.engine().staffs_mask(1));
    assert!(!default_only.engine().staffs_mask(1023));
    assert_eq!(
        take_binding_admission_checks(),
        0,
        "staffs_mask must not inspect bindings after policy construction"
    );

    for workers in [&unlabelled, &fully_labelled] {
        let _ = take_staffs_mask_calls();
        let _ = take_binding_admission_checks();
        let _ = take_winning_position_runs();
        let pool = PoolRecords::new(workers, &default_only, &clock);
        assert_eq!(
            take_staffs_mask_calls(),
            1,
            "default-only load limit must check only mask 0 in O(1)"
        );
        assert_eq!(
            take_binding_admission_checks(),
            0,
            "default-only PoolRecords::new must perform zero binding inspections"
        );
        assert_eq!(take_winning_position_runs(), 1);
        assert_eq!(pool.staff_positions(0), Some(&[1][..]));
    }

    // 2. 1,022 unadmitted masks + 1 load-limited label mask (0b1) + 1 load-limited default:
    // empty and single-row cuts skip staffs_mask; full cuts check each mask in O(1) and hash only
    // mask 0 and 0b1 with zero binding inspections.
    let _ = take_binding_admission_checks();
    let both = many_mask_spec(true, true);
    assert!(take_binding_admission_checks() >= 1024);
    let one_labelled = [carrying(1, &[]), carrying(1, &[]), carrying(3, &all_pairs)];
    for workers in [&unlabelled[..], &one_labelled[..]] {
        let _ = take_staffs_mask_calls();
        let _ = take_binding_admission_checks();
        let _ = take_winning_position_runs();
        let pool = PoolRecords::new(workers, &both, &clock);
        assert_eq!(
            take_staffs_mask_calls(),
            1,
            "empty and single-row label cuts must skip staffs_mask"
        );
        assert_eq!(take_binding_admission_checks(), 0);
        assert_eq!(take_winning_position_runs(), 1);
        assert!(pool.staff_positions(0).is_some());
    }

    let _ = take_staffs_mask_calls();
    let _ = take_binding_admission_checks();
    let _ = take_winning_position_runs();
    let full_cuts = PoolRecords::new(&fully_labelled, &both, &clock);
    assert_eq!(take_staffs_mask_calls(), 1024);
    assert_eq!(
        take_binding_admission_checks(),
        0,
        "full cuts must perform zero binding inspections during PoolRecords::new"
    );
    assert_eq!(take_winning_position_runs(), 2);
    assert_eq!(full_cuts.staff_positions(0), Some(&[1][..]));
    assert_eq!(full_cuts.staff_positions(0b1), Some(&[1][..]));
    assert_eq!(full_cuts.staff_positions(0b10), Some(&[0, 1][..]));

    // 3. Load-limited label mask (0b1) + unadmitted default: mask 0 must not remain staffed after
    // hold_to_labels moves the admitted binding off mask 0.
    let _ = take_binding_admission_checks();
    let label_only = many_mask_spec(true, false);
    assert!(take_binding_admission_checks() >= 1024);
    assert!(!label_only.engine().staffs_mask(0));
    assert!(label_only.engine().staffs_mask(0b1));
    assert_eq!(take_binding_admission_checks(), 0);
    let _ = take_staffs_mask_calls();
    let _ = take_winning_position_runs();
    let only_labelled = PoolRecords::new(&fully_labelled, &label_only, &clock);
    assert_eq!(take_staffs_mask_calls(), 1024);
    assert_eq!(
        take_binding_admission_checks(),
        0,
        "label-only PoolRecords::new must perform zero binding inspections"
    );
    assert_eq!(take_winning_position_runs(), 1);
    assert_eq!(only_labelled.staff_positions(0), None);
    assert_eq!(only_labelled.staff_positions(0b1), Some(&[1][..]));
}
