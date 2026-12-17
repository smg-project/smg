use super::*;

fn decide_tabled(
    engine: &Engine,
    prefills: &[Candidate],
    decodes: &[Candidate],
    lists: &[&[u32]],
) -> Decision {
    let (ends, classes) = table_of(lists);
    let facts = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    engine.decide_pair(
        &facts,
        &PoolFacts::default(),
        PairPools {
            prefills,
            decodes,
            table: PairTable::new(&ends, &classes),
            ..PairPools::default()
        },
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

#[test]
fn a_class_lists_what_the_table_holds_for_it_and_its_own_number_under_none() {
    let none = PairTable::default();
    assert!(none.is_empty());
    assert_eq!(none.of(&7), [7], "by number");
    assert!(none.of(&0).is_empty(), "class 0 pairs with nothing");

    let (ends, classes) = table_of(&[&[1, 3], &[], &[2]]);
    let table = PairTable::new(&ends, &classes);
    assert!(!table.is_empty());
    assert_eq!(table.of(&1), [1, 3]);
    assert!(table.of(&2).is_empty(), "an empty list");
    assert_eq!(table.of(&3), [2]);
    assert!(table.of(&0).is_empty(), "class 0 under a table");
    assert!(table.of(&4).is_empty(), "a class past the table");
    assert_eq!(table.width(), 4, "one past the largest class named");

    let past = PairTable::new(&[3], &[1, 2]);
    assert!(past.of(&1).is_empty());
    let backwards = PairTable::new(&[2, 1], &[1, 2, 3]);
    assert_eq!(backwards.of(&1), [1, 2]);
    assert!(backwards.of(&2).is_empty());
}

/// A last entry above the total entry count forces the width check to read each list separately.
#[test]
fn a_tables_width_is_one_past_the_largest_class_its_lists_hold() {
    let agree = |table: &PairTable<'_>, width: usize, what: &str| {
        assert_eq!(table.width(), width, "{what}");
        assert_eq!(table.width_by_lists(), width, "{what}, list by list");
    };
    let tables: [(&[&[u32]], usize); 10] = [
        (&[&[1, 4], &[], &[2, 3]], 5),
        (&[&[1], &[2, 4], &[3]], 5),
        (&[&[1, 2], &[3, 4]], 5),
        (&[&[1], &[], &[2]], 3),
        (&[&[1], &[1], &[]], 2),
        (&[&[1, 9], &[2, 3]], 4),
        (&[&[2, 3], &[1, 9]], 4),
        (&[&[1, 3]], 2),
        (&[&[8], &[9]], 1),
        (&[&[], &[]], 1),
    ];
    for (lists, width) in tables {
        let (ends, classes) = table_of(lists);
        agree(
            &PairTable::new(&ends, &classes),
            width,
            &format!("{lists:?}"),
        );
    }
    // Each list depends on its own two ends, even if a previous list was invalid.
    agree(&PairTable::new(&[3], &[1, 2]), 1, "an end past the entries");
    agree(&PairTable::new(&[3, 0, 1], &[2, 1]), 3, "ends out of order");
}

/// At construction, check the table and any first partners once. Report the first failing clause.
#[test]
fn a_hosts_validation_names_the_clause_a_table_fails() {
    let validate = |ends: &[u32], classes: &[u32]| PairTable::new(ends, classes).validate();
    assert_eq!(PairTable::default().validate(), Ok(()), "no table");
    assert_eq!(
        validate(&[2, 2, 3], &[1, 3, 2]),
        Ok(()),
        "an empty list too"
    );
    assert_eq!(
        validate(&[2, 1], &[1, 2, 3]),
        Err(PairTableError::EndsDescend)
    );
    assert_eq!(validate(&[3], &[1, 2]), Err(PairTableError::EndPastLists));
    for (ends, classes) in [
        (&[0, 2][..], &[1, 2, 3, 4][..]),
        (&[1], &[1, 2]),
        (&[], &[1]),
    ] {
        assert_eq!(
            validate(ends, classes),
            Err(PairTableError::EntriesPastEnds),
            "{ends:?}"
        );
    }
    for misnamed in [[2, 1], [1, 1]] {
        assert_eq!(
            validate(&[2], &misnamed),
            Err(PairTableError::ListOutOfOrder),
            "{misnamed:?}"
        );
    }
    for zero in [&[0][..], &[0, 2]] {
        let ends = [zero.len() as u32];
        assert_eq!(validate(&ends, zero), Err(PairTableError::ClassZero));
    }
    assert_eq!(
        validate(&[2], &[1, 3]),
        Err(PairTableError::NumberAboveCount)
    );
    assert_eq!(validate(&[3, 1], &[2, 1]), Err(PairTableError::EndsDescend));
    assert_eq!(validate(&[2], &[0, 0]), Err(PairTableError::ListOutOfOrder));
    assert_eq!(validate(&[2], &[0, 3]), Err(PairTableError::ClassZero));
    assert_eq!(
        PairTableError::NumberAboveCount.to_string(),
        "a list names a number above the count of the lists' entries"
    );
}

#[test]
fn a_hosts_question_names_the_clause_first_partners_fail() {
    let table = PairTable::new(&[2, 4, 5], &[1, 2, 1, 2, 3]);
    let within = |ends: &[u32], classes: &[u32]| FirstPartners::new(ends, classes).within(&table);
    let lists = |clause| Err(FirstPartnersError::Lists(clause));
    assert_eq!(FirstPartners::default().within(&table), Ok(()), "none");
    assert_eq!(within(&[1, 1], &[1]), Ok(()), "one class's alone");
    assert_eq!(within(&[2, 3, 4], &[1, 2, 2, 3]), Ok(()), "every partner");
    // First partners use the table's class numbers, which may exceed their own entry count.
    assert_eq!(within(&[0, 0, 1], &[3]), Ok(()), "above the count");
    assert_eq!(within(&[1, 0], &[1]), lists(PairTableError::EndsDescend));
    assert_eq!(within(&[2], &[1]), lists(PairTableError::EndPastLists));
    assert_eq!(
        within(&[1], &[1, 2]),
        lists(PairTableError::EntriesPastEnds)
    );
    assert_eq!(within(&[2], &[2, 1]), lists(PairTableError::ListOutOfOrder));
    assert_eq!(within(&[1], &[0]), lists(PairTableError::ClassZero));
    let no_partner = Err(FirstPartnersError::NoPartner);
    assert_eq!(within(&[1], &[3]), no_partner);
    assert_eq!(within(&[0, 0, 0, 1], &[1]), no_partner);
    let none = PairTable::default();
    assert_eq!(FirstPartners::new(&[1], &[1]).within(&none), Ok(()));
    assert_eq!(FirstPartners::new(&[1], &[2]).within(&none), no_partner);
    assert_eq!(
        FirstPartnersError::NoPartner.to_string(),
        "a first partner is no partner of its prefill class in the pair table"
    );
}

/// Even with invalid class numbers, the bitset width must stay within the entry count plus one.
#[test]
fn a_number_above_the_count_of_a_tables_entries_is_no_class_of_the_table() {
    let dense = PairTable::new(&[2], &[1, 2]);
    assert_eq!(dense.of(&1), [1, 2]);
    assert_eq!(dense.validate(), Ok(()));
    let above = PairTable::new(&[2], &[1, 3]);
    assert_eq!(above.of(&1), [1]);
    assert_eq!(above.validate(), Err(PairTableError::NumberAboveCount));

    let far = u32::MAX - 1;
    let entries = [1, far, u32::MAX];
    let sparse = PairTable::new(&[3], &entries);
    assert_eq!(sparse.of(&1), [1], "every read asks here");
    assert_eq!(sparse.validate(), Err(PairTableError::NumberAboveCount));
    assert_eq!(sparse.width(), 2);
    let mut scratch = Scratch::new();
    let (classes, marks) = (&mut scratch.classes, &mut scratch.marks);
    sparse.partnered([far].into_iter(), classes, marks);
    assert!(classes.is_empty(), "{classes:?}");
    sparse.partnered([far, 1].into_iter(), classes, marks);
    assert_eq!(*classes, [1]);
    sparse.listed(classes, marks);
    assert_eq!(*classes, [1]);
    assert_eq!(marks.words.len(), 1, "one word of bits");

    let lone = PairTable::new(&[1], &[u32::MAX]);
    assert!(lone.of(&1).is_empty());
    assert_eq!(lone.width(), 1);

    assert_eq!(PairTable::capped(3, 3), 4, "the count is a class");
    assert_eq!(PairTable::capped(far, 3), 4);
    assert_eq!(PairTable::capped(u32::MAX, 0), 1);

    // On unsorted input the cutoff is unreliable, but the size bound still holds.
    for unordered in [[u32::MAX, 1, far], [far, u32::MAX, 1], [2, u32::MAX, far]] {
        let table = PairTable::new(&[3], &unordered);
        assert!(table.width() <= 4, "{unordered:?}: {}", table.width());
        assert_eq!(table.validate(), Err(PairTableError::ListOutOfOrder));
    }
}

/// Lists can retain an invalid zero, even for shed reporting. It must never match a row.
#[test]
fn a_listed_class_zero_is_no_class_of_the_table() {
    let alone = PairTable::new(&[1], &[0]);
    assert_eq!(alone.of(&1), [0], "a read answers the list as it stands");
    assert_eq!(only(alone.of(&1)), None);
    assert!(!classed(alone.of(&1), 0));
    assert_eq!(alone.validate(), Err(PairTableError::ClassZero));
    let beside = PairTable::new(&[2], &[0, 2]);
    assert_eq!(beside.of(&1), [0, 2]);
    assert_eq!(only(beside.of(&1)), None);
    assert!(classed(beside.of(&1), 2));
    assert!(!classed(beside.of(&1), 0));
    assert_eq!(beside.validate(), Err(PairTableError::ClassZero));
    let mut scratch = Scratch::new();
    let (classes, marks) = (&mut scratch.classes, &mut scratch.marks);
    alone.partnered([2].into_iter(), classes, marks);
    assert!(classes.is_empty(), "{classes:?}");
    beside.partnered([2].into_iter(), classes, marks);
    assert_eq!(*classes, [1]);
    beside.listed(classes, marks);
    assert_eq!(*classes, [0, 2]);
    assert!(classed(classes, 2));
    assert!(!classed(classes, 0));
}

#[test]
fn a_set_of_classes_holds_the_numbers_it_was_sized_for() {
    let mut set = ClassBits::default();
    set.reset(130);
    for class in [0, 1, 63, 64, 65, 129] {
        assert!(set.insert(class), "{class}");
    }
    assert!(!set.insert(192), "a number past the set's last word");
    assert!([0, 1, 63, 64, 65, 129].iter().all(|&class| set.has(class)));
    assert!(![2, 62, 66, 128, 192, u32::MAX]
        .iter()
        .any(|&class| set.has(class)));
    assert_eq!(set.classes().collect::<Vec<_>>(), [0, 1, 63, 64, 65, 129]);
    set.reset(1);
    assert_eq!(set.classes().count(), 0);
    assert!(!set.has(1));
}

#[test]
fn a_prefill_pairs_with_the_decodes_of_every_class_its_class_lists() {
    let engine = Engine::new(
        vec![least_requests_profile()],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    // Class 3 serves both prefill classes with one decode row.
    let mut prefills = classed_rows(&[1, 2]);
    let decodes = classed_rows(&[1, 2, 3, 0]);
    let lists: [&[u32]; 2] = [&[1, 3], &[2, 3]];
    prefills[1].in_flight = 5;
    let first = decide_tabled(&engine, &prefills, &decodes, &lists);
    assert_eq!(lead(&first), Some(0));
    assert_eq!(decodes_of(&first), [0, 2], "class 1's decodes: {first:?}");
    prefills[0].in_flight = 9;
    let second = decide_tabled(&engine, &prefills, &decodes, &lists);
    assert_eq!(lead(&second), Some(1));
    assert_eq!(decodes_of(&second), [1, 2], "class 2's decodes: {second:?}");
}

#[test]
fn the_partner_pass_ends_at_the_decode_that_opens_the_tables_last_class() {
    use std::sync::atomic::{AtomicU32, Ordering};

    let lists: [&[u32]; 2] = [&[1], &[2]];
    let (ends, listed) = table_of(&lists);
    let mut scratch = Scratch::new();
    let mut open = [1, 1, 2, 2, 1].into_iter();
    PairTable::new(&ends, &listed).partnered(
        open.by_ref(),
        &mut scratch.classes,
        &mut scratch.marks,
    );
    assert_eq!(scratch.classes, [1, 2]);
    assert_eq!(open.as_slice(), [2, 1]);

    // An external filter still sees all five decodes, then the three in the chosen class.
    static ASKS: AtomicU32 = AtomicU32::new(0);
    #[derive(Debug)]
    struct Asked;
    impl Filter for Asked {
        fn name(&self) -> &'static str {
            "asked"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            ASKS.fetch_add(1, Ordering::Relaxed);
            true
        }
    }
    let engine = Engine::new(
        vec![
            least_requests_profile(),
            Profile {
                filters: vec![Box::new(Asked)],
                ..least_requests_profile()
            },
        ],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    let mut prefills = classed_rows(&[1, 2]);
    prefills[1].in_flight = 5;
    let decodes = classed_rows(&[1, 1, 2, 2, 1]);
    let decision = decide_tabled(&engine, &prefills, &decodes, &lists);
    assert_eq!(decodes_of(&decision), [0, 1, 4]);
    assert_eq!(ASKS.load(Ordering::Relaxed), 5 + 3);
}

#[test]
fn a_table_says_which_classes_pair_where_none_leaves_it_to_the_numbers() {
    let engine = strict_pair_engine();
    let prefills = classed_rows(&[1]);
    let decodes = classed_rows(&[1, 64]);
    let by_number = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(decodes_of(&by_number), [0], "{by_number:?}");
    // Fill the lower classes to put class 64 on a word boundary in a dense table.
    let under: Vec<u32> = (1..=63).collect();
    let by_table = decide_tabled(&engine, &prefills, &decodes, &[&[64], &under]);
    assert_eq!(decodes_of(&by_table), [1], "{by_table:?}");
    let unpartnered = Some((ShedReason::NoEndpoints, "partnered"));
    assert_eq!(
        shed_of(&decide_tabled(&engine, &prefills, &decodes, &[&[]])),
        unpartnered
    );
    let past = classed_rows(&[2]);
    assert_eq!(
        shed_of(&decide_tabled(&engine, &past, &decodes, &[&[1]])),
        unpartnered
    );
}

#[test]
fn a_prefill_class_has_a_partner_when_any_class_it_lists_holds_an_open_decode() {
    let engine = strict_pair_engine();
    let prefills = classed_rows(&[1, 2]);
    let mut decodes = classed_rows(&[1, 2, 3]);
    let lists: [&[u32]; 2] = [&[1, 2], &[3]];
    decodes[0].health.healthy = false;
    decodes[2].health.healthy = false;
    let decision = decide_tabled(&engine, &prefills, &decodes, &lists);
    assert_eq!(lead(&decision), Some(0), "{decision:?}");
    assert_eq!(decodes_of(&decision), [1]);
    decodes[1].health.healthy = false;
    decodes[2].health.healthy = true;
    let decision = decide_tabled(&engine, &prefills, &decodes, &lists);
    assert_eq!(lead(&decision), Some(1), "{decision:?}");
    assert_eq!(decodes_of(&decision), [2]);
}

#[test]
fn under_a_table_a_shed_is_named_by_the_decodes_a_routable_prefill_lists() {
    let engine = strict_pair_engine();
    // The only routable prefill lists the unhealthy decode alone.
    let mut prefills = classed_rows(&[1, 2]);
    prefills[1].health.healthy = false;
    let mut decodes = classed_rows(&[2, 3, 1]);
    decodes[0].health.healthy = false;
    decodes[1].health.overloaded = true;
    let lists: [&[u32]; 2] = [&[2], &[2, 3]];
    assert_eq!(
        shed_of(&decide_tabled(&engine, &prefills, &decodes, &lists)),
        Some((ShedReason::NoEndpoints, "healthy")),
        "the routable prefill's partner names the shed"
    );
    // With both prefills routable, overload removes the last partner. The unlisted decode
    // is below threshold, so the pool is not saturated and `partnered` explains the shed.
    prefills[1].health.healthy = true;
    assert_eq!(
        shed_of(&decide_tabled(&engine, &prefills, &decodes, &lists)),
        Some((ShedReason::NoEndpoints, PARTNERED))
    );
    // Without a table, matching nonzero classes pair. This binding sheds if all are overloaded.
    let mut engine = engine;
    engine.shed_when_all_vetoed(0);
    let prefills = classed_rows(&[100]);
    let mut decodes = classed_rows(&[100]);
    decodes[0].health.overloaded = true;
    assert_eq!(
        shed_of(&decide_pair(&engine, &prefills, &decodes)),
        Some((ShedReason::Saturated, "not-overloaded"))
    );
}

#[test]
fn by_number_a_class_is_found_wherever_its_decode_stands_in_the_pool() {
    let engine = strict_pair_engine();
    let prefills = classed_rows(&[1]);
    let decodes = classed_rows(&[2, 3, 1]);
    let decision = decide_pair(&engine, &prefills, &decodes);
    assert_eq!(decodes_of(&decision), [2], "{decision:?}");
}

#[test]
fn a_scratch_carries_no_class_from_one_pair_decision_into_the_next() {
    let engine = Engine::new(
        vec![Profile {
            name: "first".into(),
            filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
            scorers: vec![],
            picker: Box::new(FirstKept),
        }],
        vec![pair_binding()],
        1,
        Needs::default(),
    );
    let prefills = classed_rows(&[1, 2]);
    let mut decodes = classed_rows(&[1, 2]);
    let (ends, classes) = table_of(&[&[1], &[2]]);
    for table in [PairTable::default(), PairTable::new(&ends, &classes)] {
        let mut scratch = Scratch::new();
        let mut decide = |decodes: &[Candidate]| {
            engine.decide_pair(
                &RequestFacts {
                    model: "m",
                    ..RequestFacts::default()
                },
                &PoolFacts::default(),
                PairPools {
                    prefills: &prefills,
                    decodes,
                    table,
                    ..PairPools::default()
                },
                &Constraints::default(),
                &Constraints::default(),
                &mut scratch,
            )
        };
        decodes[0].health.healthy = true;
        assert_eq!(lead(&decide(&decodes)), Some(0), "each class has a partner");
        decodes[0].health.healthy = false;
        let next = decide(&decodes);
        assert_eq!(lead(&next), Some(1), "{next:?}");
    }
}

#[test]
fn a_class_zero_prefill_pairs_with_no_decode_whoever_hands_it() {
    #[derive(Debug)]
    struct FirstRow;
    impl Lifecycle for FirstRow {}
    impl Picker for FirstRow {
        fn name(&self) -> &'static str {
            "first-row"
        }
        fn pick(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            out: &mut Targets,
        ) {
            if let Some(first) = candidates.first() {
                out.push(target_of(first));
            }
        }
    }
    let engine = Engine::new(
        vec![
            Profile {
                name: "prefill".into(),
                filters: vec![Box::new(Healthy)],
                scorers: vec![],
                picker: Box::new(FirstRow),
            },
            strict_profile(),
        ],
        vec![Binding {
            decode_profile: Some(1),
            ..pair_binding()
        }],
        1,
        Needs::default(),
    );
    // The valid pair keeps the prefill pool open so the picker can return the filtered class 0.
    let prefills = classed_rows(&[0, 1]);
    let decodes = classed_rows(&[0, 1]);
    let lists: [&[u32]; 1] = [&[1]];
    for (decision, how) in [
        (decide_pair(&engine, &prefills, &decodes), "by number"),
        (
            decide_tabled(&engine, &prefills, &decodes, &lists),
            "by a table",
        ),
    ] {
        assert_eq!(
            shed_of(&decision),
            Some((ShedReason::NoEndpoints, "partners")),
            "{how}: {decision:?}"
        );
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    should_panic(expected = "the pair table is not valid: a list names class 0")
)]
fn a_listed_class_zero_stops_a_debug_build_and_pairs_nothing_in_a_release_build() {
    let engine = strict_pair_engine();
    let prefills = classed_rows(&[1]);
    let decodes = classed_rows(&[0, 2]);
    assert_eq!(
        shed_of(&decide_tabled(&engine, &prefills, &decodes, &[&[0]])),
        Some((ShedReason::NoEndpoints, "partnered"))
    );
    let beside = decide_tabled(&engine, &prefills, &decodes, &[&[0, 2]]);
    assert_eq!(decodes_of(&beside), [1], "{beside:?}");
    // An unhealthy class-0 decode cannot explain the loss of a partner.
    let mut down = classed_rows(&[0, 2]);
    down[0].health.healthy = false;
    assert_eq!(
        shed_of(&decide_tabled(&engine, &prefills, &down, &[&[0]])),
        Some((ShedReason::NoEndpoints, "partnered"))
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    should_panic(
        expected = "the pair table is not valid: a list names its classes out of ascending order"
    )
)]
fn a_misnamed_table_stops_a_debug_build_and_costs_a_release_build_its_pairs() {
    let engine = strict_pair_engine();
    let prefills = classed_rows(&[1]);
    // A list out of order: the process stands, whatever the list pairs.
    let decodes = classed_rows(&[1, 2]);
    let decision = decide_tabled(&engine, &prefills, &decodes, &[&[2, 1]]);
    assert!(decision.pick().is_some() || shed_of(&decision).is_some());
}

/// Expansion must preserve worker order, the shed reason and stage, and the survivor count.
#[test]
fn a_table_decides_as_the_same_fleet_spelled_a_decode_row_a_prefill_class() {
    fn engine_of(picker: Box<dyn Picker>) -> Engine {
        let profile = Profile {
            name: "drawn".into(),
            filters: vec![
                Box::new(Healthy),
                Box::new(NotOverloaded),
                Box::new(NotTried),
            ],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker,
        };
        Engine::new(vec![profile], vec![pair_binding()], 1, Needs::default())
    }
    /// Include both unpaired class 0 and a class beyond the table.
    fn row(draw: &mut Draw, position: u32, classes: u32) -> Candidate {
        Candidate {
            pair_class: draw.below(classes as usize + 2) as u32,
            health: Health {
                healthy: draw.below(5) != 0,
                overloaded: draw.below(4) == 0,
                ..Health::default()
            },
            ..candidate(position, draw.below(6) as u32)
        }
    }
    type Said = (
        Option<(ShedReason, &'static str)>,
        Vec<(WorkerId, Option<WorkerId>)>,
        Survivors,
    );
    fn said(decision: &Decision) -> Said {
        match decision {
            Decision::Pick(pick) => (
                None,
                pick.targets
                    .iter()
                    .map(|target| (target.id, target.pair.map(|pair| pair.decode_id)))
                    .collect(),
                pick.trace.survivors,
            ),
            Decision::Shed(shed) => (
                Some((shed.reason, shed.emptied_by)),
                Vec::new(),
                shed.trace.survivors,
            ),
            Decision::Queue(_) => panic!("no profile here queues"),
        }
    }
    let engines = [
        engine_of(Box::new(Best)),
        engine_of(Box::new(PowerOfTwo)),
        engine_of(Box::new(CountFirst)),
    ];
    let mut draw = Draw::new(0x7ab1e);
    let (mut picks, mut sheds) = (0u32, 0u32);
    for fleet in 0..600u64 {
        let prefill_classes = 1 + draw.below(4) as u32;
        let decode_classes = 1 + draw.below(5) as u32;
        let mut lists: Vec<Vec<u32>> = (0..prefill_classes)
            .map(|_| {
                (1..=decode_classes)
                    .filter(|_| draw.below(2) == 0)
                    .collect()
            })
            .collect();
        // A table numbers densely: a class no list drew joins one.
        for class in 1..=decode_classes {
            if !lists.iter().any(|list| list.contains(&class)) {
                let list = &mut lists[draw.below(prefill_classes as usize)];
                list.push(class);
                list.sort_unstable();
            }
        }
        let prefills: Vec<Candidate> = (0..draw.below(6) as u32)
            .map(|position| row(&mut draw, position, prefill_classes))
            .collect();
        let decodes: Vec<Candidate> = (0..draw.below(9) as u32)
            .map(|position| row(&mut draw, position, decode_classes))
            .collect();
        // Keep unlisted decodes in the expanded pool as unpaired rows.
        let mut rows: Vec<Candidate> = Vec::new();
        for decode in &decodes {
            let before = rows.len();
            rows.extend(
                lists
                    .iter()
                    .zip(1u32..)
                    .filter(|(list, _)| decode.pair_class != 0 && list.contains(&decode.pair_class))
                    .map(|(_, pair_class)| Candidate {
                        pair_class,
                        ..*decode
                    }),
            );
            if rows.len() == before {
                rows.push(Candidate {
                    pair_class: 0,
                    ..*decode
                });
            }
        }
        for (row, position) in rows.iter_mut().zip(0u32..) {
            row.position = position;
        }
        let lists: Vec<&[u32]> = lists.iter().map(Vec::as_slice).collect();
        let (ends, classes) = table_of(&lists);
        let excluded: Vec<WorkerId> = (0..draw.below(3) as u64)
            .map(|_| WorkerId(100 + draw.below(9) as u64))
            .collect();
        let cx = Constraints {
            excluded: &excluded,
            ..Constraints::default()
        };
        for (engine, seed) in engines.iter().zip(fleet..) {
            let facts = RequestFacts {
                model: "m",
                seed,
                ..RequestFacts::default()
            };
            let decide = |pools: PairPools<'_>| {
                engine.decide_pair(
                    &facts,
                    &PoolFacts::default(),
                    pools,
                    &cx,
                    &cx,
                    &mut Scratch::new(),
                )
            };
            let tabled = decide(PairPools {
                prefills: &prefills,
                decodes: &decodes,
                table: PairTable::new(&ends, &classes),
                ..PairPools::default()
            });
            let spelled = decide(PairPools {
                prefills: &prefills,
                decodes: &rows,
                ..PairPools::default()
            });
            assert_eq!(
                said(&tabled),
                said(&spelled),
                "fleet {fleet}, seed {seed}: lists {lists:?} over {prefills:?} and {decodes:?}"
            );
            match tabled {
                Decision::Pick(_) => picks += 1,
                _ => sheds += 1,
            }
        }
    }
    assert!(picks >= 300 && sheds >= 300, "{picks} picks, {sheds} sheds");
}
