use super::*;

#[test]
fn an_engines_ranks_are_answered_by_their_rows() {
    let replica = Replica::new();
    let lower = replica.write(rank_facts(A, C, 0));
    let upper = replica.write(rank_facts(B, C, 1));
    let alone = replica.write(facts(D, 1));
    let objects = &replica.objects;
    assert_eq!(objects.rank_row(lower, 0), Some(lower));
    assert_eq!(objects.rank_row(lower, 1), Some(upper));
    assert_eq!(objects.rank_row(lower, 2), None);
    for rank in 0..3 {
        assert_eq!(objects.rank_row(upper, rank), None);
    }
    assert_eq!(objects.rank_row(alone, 0), Some(alone));
    assert_eq!(objects.rank_row(alone, 1), None);
}

#[test]
fn an_engines_rows_are_answered_whole_to_its_rank_0_row() {
    let replica = Replica::new();
    let lower = replica.write(rank_facts(A, C, 0));
    let upper = replica.write(rank_facts(B, C, 1));
    let alone = replica.write(facts(D, 1));
    let objects = &replica.objects;
    assert_eq!(objects.rank_rows(lower), [lower, upper]);
    assert!(objects.rank_rows(upper).is_empty());
    assert_eq!(objects.rank_rows(alone), [alone]);

    replica.remove(B);
    assert_eq!(objects.rank_rows(lower), [lower]);
    assert!(objects.rank_rows(upper).is_empty());
}

#[test]
fn an_engines_ranks_stand_under_an_address_that_ends_in_a_slash() {
    const SLASHED: &str = "http://e:8000/";
    let replica = Replica::new();
    let lower = replica.write(rank_facts(A, SLASHED, 0));
    let upper = replica.write(rank_facts(B, SLASHED, 1));
    assert_eq!(replica.objects.rank_row(lower, 1), Some(upper));

    replica.remove(B);
    assert_eq!(replica.objects.rank_row(lower, 1), None, "the rank left");
    assert_eq!(replica.objects.rank_row(lower, 0), Some(lower));
}

#[test]
fn a_row_stated_again_keeps_its_place_and_a_moved_one_gives_it_up() {
    let replica = Replica::new();
    let lower = replica.write(rank_facts(A, C, 0));
    let first = replica.write(rank_facts(B, C, 1));
    let second = replica.write(rank_facts(D, C, 1));
    let labels = BTreeMap::from([("tier".to_string(), "gold".to_string())]);
    let stated = WorkerFacts {
        labels,
        ..rank_facts(B, C, 1)
    };
    let objects = &replica.objects;
    assert_eq!(replica.write(stated), first);
    assert_eq!(objects.rank_row(lower, 1), Some(first));

    assert_eq!(replica.write(rank_facts(B, C, 2)), first);
    assert_eq!(objects.rank_row(lower, 1), Some(second));
    assert_eq!(objects.rank_row(lower, 2), Some(first));
    assert_eq!(objects.rank_rows(lower).len(), 3, "each row once");
}

#[test]
fn a_rank_row_that_leaves_is_answered_no_longer() {
    let replica = Replica::new();
    let lower = replica.write(rank_facts(A, C, 0));
    let upper = replica.write(rank_facts(B, C, 1));
    assert_eq!(replica.objects.rank_row(lower, 1), Some(upper));

    replica.remove(B);
    assert_eq!(replica.objects.rank_row(lower, 1), None);
    assert_eq!(replica.objects.rank_row(upper, 1), None);
    assert_eq!(replica.objects.rank_row(lower, 0), Some(lower));
}

#[test]
fn a_row_stands_at_its_own_rank_until_it_leaves() {
    let replica = Replica::new();
    let lower = replica.write(rank_facts(A, C, 0));
    let upper = replica.write(rank_facts(B, C, 1));
    let objects = &replica.objects;
    assert!(objects.lists_rank(lower, 0));
    assert!(objects.lists_rank(upper, 1));
    assert!(!objects.lists_rank(lower, 1), "another row's rank");
    assert!(!objects.lists_rank(upper, 0), "another row's rank");

    replica.remove(B);
    assert!(!objects.lists_rank(upper, 1), "a row that left");
    assert!(objects.lists_rank(lower, 0));
}

#[test]
fn a_row_of_width_one_stands_at_the_rank_it_states() {
    let replica = Replica::new();
    let row = replica.write(WorkerFacts {
        dp_rank: 3,
        dp_size: 1,
        ..facts(A, 1)
    });
    assert!(replica.objects.lists_rank(row, 3), "the rank it states");
    assert!(!replica.objects.lists_rank(row, 0), "its object's rank");
}

#[test]
fn a_rank_row_laid_again_is_answered_by_its_new_row() {
    let replica = Replica::new();
    let lower = replica.write(rank_facts(A, C, 0));
    let upper = replica.write(rank_facts(B, C, 1));

    let again = replica.write(WorkerFacts {
        incarnation: 2,
        ..rank_facts(B, C, 1)
    });
    assert_ne!(again, upper);
    assert_eq!(replica.objects.rank_row(lower, 1), Some(again));

    let moved = replica.write(WorkerFacts {
        incarnation: 2,
        dp_rank: 2,
        dp_size: 3,
        ..rank_facts(B, C, 1)
    });
    assert_eq!(moved, again);
    assert_eq!(replica.objects.rank_row(lower, 1), None);
    assert_eq!(replica.objects.rank_row(lower, 2), Some(again));
}
