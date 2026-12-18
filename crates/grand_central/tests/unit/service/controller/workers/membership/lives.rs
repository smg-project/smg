//! A row's life counts from the run's base under a term its log leads.
//! A call naming a life that left must leave every later life alone.

use super::*;
use crate::store::membership::{self, Incarnations};

/// Keep the base bound independent of the implementation.
const BOUND: u64 = 1 << 32;

#[test]
fn a_providers_registration_numbers_its_life_under_the_term_the_log_leads() {
    use super::super::Turn;
    use crate::store::membership::FactPastBound;

    let (store, door) = door_in(TERM + 1);
    let door = Arc::new(door);
    let maker = found("pods/a");
    let stale = ReplicaMembershipWriter::new(Arc::clone(&door), operator(), under(TERM));
    let refusal = Err(MembershipWriteRefused::NotLeading(
        super::super::LEADS_NO_TERM.to_owned(),
    ));
    assert_eq!(stale.found_one(&maker, URL, &|_| found_facts()), refusal);
    assert_eq!(store.epoch(), 0);

    let leading = ReplicaMembershipWriter::new(door, operator(), under(TERM + 1));
    let number = life(TERM + 1, 0);
    assert_eq!(
        leading.found_one(&maker, URL, &|_| found_facts()),
        Ok(MembershipWriteOutcome::Registered(identity(URL, number)))
    );
    let row = leading
        .door
        .objects
        .read_row_under(URL)
        .expect("the registered row");
    assert_eq!(row.facts.incarnation, number);
    let replaced = || WorkerFacts {
        role: Role::Decode,
        ..found_facts()
    };
    assert_eq!(stale.found_one(&maker, URL, &|_| replaced()), refusal);
    assert_eq!(leading.door.objects.read_row_under(URL), Some(row.clone()));
    let new = life(TERM + 1, 1);
    assert_eq!(
        leading.found_one(&maker, URL, &|_| replaced()),
        Ok(MembershipWriteOutcome::Another {
            old: row.id,
            new: identity(URL, new)
        })
    );
    assert_eq!(
        leading
            .door
            .objects
            .read_row_under(URL)
            .expect("the replaced row")
            .facts
            .incarnation,
        new
    );

    let turn = leading.turn(TERM + 1);
    let heavy = WorkerFacts {
        models: vec!["m".repeat(256); 64],
        ..found_facts()
    };
    assert_eq!(
        turn.room(&heavy, &maker),
        Err(MembershipWriteRefused::Past(FactPastBound {
            fact: "row",
            why: "a row is at most 16384 bytes on the wire",
        }))
    );

    let (store, door) = door_in(TERM);
    let hosted = ReplicaMembershipWriter::new(Arc::new(door), operator(), under(TERM));
    let state = |_: Option<&WorkerFacts>| {
        MemoryStore::set_term(store.as_ref(), TERM + 1);
        found_facts()
    };
    assert_eq!(hosted.found_one(&maker, URL, &state), refusal);
    assert_eq!(store.all_rows(), (0, Vec::new()));
    // A life is asked a row at a time: once the term has moved the turn
    // makes none, at whichever row of a registration asks it.
    let turn = hosted.turn(TERM);
    assert_eq!(
        turn.life(),
        Err(MembershipWriteRefused::NotLeading(
            super::super::LEADS_NO_TERM.to_owned()
        ))
    );
}

#[test]
fn a_life_is_numbered_by_the_term_above_its_registration_count() {
    assert_eq!(life(7, 0), (7 << 33) | 1);
    assert_eq!(life(7, 12), (7 << 33) | 13);
    assert_eq!(membership::life(7, 5, 12), (7 << 33) | 18, "from its base");
    // Even the highest base leaves room for this many writes.
    let highest = membership::life(7, BOUND - 1, BOUND - 1);
    assert_eq!(highest, (7 << 33) | ((1 << 33) - 1));
    assert!(
        highest < life(8, 0),
        "a later term stands above every count of an earlier one"
    );

    // Two leaders that take the same URL first number two lives: the
    // pair read at one names no row at the other.
    let (_, earlier) = door_in(7);
    let (_, later) = door_in(8);
    let first = row_of(
        &earlier
            .register(&operator(), under(7), &ask(spec(URL), Mode::Add))
            .expect("registered"),
    );
    let second = row_of(
        &later
            .register(&operator(), under(8), &ask(spec(URL), Mode::Add))
            .expect("registered"),
    );
    assert_eq!(
        (first.incarnation, second.incarnation),
        (life(7, 0), life(8, 0))
    );
    assert_ne!(first.id, second.id);
    assert_eq!(first.revision, second.revision);
    let removal = proto::DeregisterWorkerRequest {
        worker_id: first.id,
        revision: first.revision,
        drain: false,
    };
    let refused = later
        .deregister(&operator(), under(8), &removal)
        .expect_err("another leader's registration");
    assert_eq!(refused.code(), Code::NotFound);
    assert_eq!(
        later.objects.read_row_under(URL).map(|row| row.id.0),
        Some(second.id)
    );
}

#[test]
fn a_life_is_minted_only_under_a_term_its_log_leads() {
    let (store, door) = door();
    let refused = |told: Result<proto::WorkerEvent, Status>| {
        let status = told.expect_err("no life under a term the log does not lead");
        assert_eq!(
            (status.code(), status.message()),
            (Code::Unavailable, super::super::LEADS_NO_TERM)
        );
    };
    // The call was admitted under a term the log has left, or one it
    // has not entered: the two terms are compared at the mint.
    for admitted in [TERM - 1, TERM + 1] {
        let told = door.register(&operator(), under(admitted), &ask(spec(URL), Mode::Add));
        refused(told);
    }
    // The store follows another leader's history at the admitted term:
    // a number under it could be one that leader gave another worker.
    door.log
        .restart(Position {
            seq: 40,
            term: TERM + 1,
        })
        .expect("a place the log takes");
    let told = door.register(&operator(), under(TERM + 1), &ask(spec(URL), Mode::Add));
    refused(told);
    assert_eq!(store.epoch(), 0, "a refused registration writes nothing");
    assert!(store.by_key(URL).is_none());
    // A take above every term the log has seen starts a lead again.
    MemoryStore::set_term(store.as_ref(), TERM + 2);
    let row = row_of(
        &door
            .register(&operator(), under(TERM + 2), &ask(spec(URL), Mode::Add))
            .expect("registered"),
    );
    assert_eq!(row.incarnation, life(TERM + 2, 0));
}

#[test]
fn a_term_or_base_outside_its_bits_cannot_mint_a_life() {
    for (term, base) in [(1 << 31, 0), (7, BOUND), (7, u64::MAX), (u64::MAX, 0)] {
        assert_eq!(membership::life(term, base, 0), 0);
    }
}

const LAST: u64 = (1 << 33) - 1;
const RESTORED: u64 = TERM + 2;

#[test]
fn promotion_starts_a_fresh_count_even_after_an_exhausted_checkpoint() {
    for epoch in [LAST, LAST + 1, LAST - 1, 0] {
        let (store, door) = door();
        assert!(store.restore_from(store::StoreCheckpoint {
            at: Position {
                seq: epoch + 1,
                term: TERM + 1,
            },
            epoch,
            rows: Vec::new(),
        }));
        store.set_term(RESTORED);
        let door = Arc::new(door);
        let writer = ReplicaMembershipWriter::new(Arc::clone(&door), operator(), under(RESTORED));
        writer
            .found_one(&Registrant::Control, URL, &|_| found_facts())
            .expect("a new term has room");
        let first = door.objects.read_row_under(URL).expect("the first row");
        assert_eq!(first.facts.incarnation, life(RESTORED, 0), "epoch {epoch}");
        door.connect_row(first.id, first.revision, RESTORED);
        assert_eq!(store.epoch(), epoch + 2);
        for (term, used) in [(RESTORED, 1), (RESTORED + 1, 0), (RESTORED + 1, 1)] {
            store.set_term(term);
            let next = door
                .register(&operator(), under(term), &ask(spec(URL), Mode::Replace))
                .expect("the next registration");
            assert_eq!(row_of(&next).incarnation, life(term, used), "epoch {epoch}");
        }
    }
}

fn with_counts_left(count: u64) -> (Arc<MemoryStore>, Arc<MembershipCalls>) {
    let (store, mut door) = door_in(RESTORED);
    door.lives = Incarnations::after((RESTORED << 33) | (LAST - count));
    (store, Arc::new(door))
}

#[test]
fn an_exhausted_incarnation_refuses_the_write_and_keeps_the_last_registration() {
    let (store, door) = with_counts_left(1);
    let first = door
        .register(&operator(), under(RESTORED), &ask(spec(URL), Mode::Add))
        .expect("the last count fits");
    let row = row_of(&first);
    assert_eq!(row.incarnation, (RESTORED << 33) | LAST);
    for (url, mode) in [(URL, Mode::Replace), ("grpc://other:8000", Mode::Add)] {
        let refused = door
            .register(&operator(), under(RESTORED), &ask(spec(url), mode))
            .expect_err("no count remains");
        assert_eq!(refused.code(), Code::ResourceExhausted);
        assert_eq!(store.epoch(), 1);
        assert_eq!(
            door.objects.read_row_under(URL).map(|row| row.id.0),
            Some(row.id)
        );
    }
    let hosted = ReplicaMembershipWriter::new(door, operator(), under(RESTORED));
    let other = "grpc://other:8000";
    let refusal = hosted
        .found(&Registrant::Control, Precondition::Absent, other, &|_| {
            WorkerFacts {
                key: other.to_owned(),
                engine: other.to_owned(),
                ..found_facts()
            }
        })
        .expect_err("the replica writer has no count either");
    assert_eq!(
        super::super::refused(&refusal).code(),
        Code::ResourceExhausted
    );
    assert_eq!(store.epoch(), 1);
    store.set_term(RESTORED + 1);
    let next = hosted
        .door
        .register(
            &operator(),
            under(RESTORED + 1),
            &ask(spec(URL), Mode::Replace),
        )
        .expect("a new term has room");
    assert_eq!(row_of(&next).incarnation, life(RESTORED + 1, 0));
}

fn register_ranks(
    door: &Arc<MembershipCalls>,
    hosted: bool,
    mode: Mode,
    width: u16,
    probes: bool,
) -> Result<(), Code> {
    if !hosted {
        let mut spec = wide(URL, u32::from(width));
        if !probes {
            spec.health_policy = unchecked(URL).health_policy;
        }
        return door
            .register(&operator(), under(RESTORED), &ask(spec, mode))
            .map(drop)
            .map_err(|status| status.code());
    }
    let writer = ReplicaMembershipWriter::new(Arc::clone(door), operator(), under(RESTORED));
    let expect = if mode == Mode::Add {
        Precondition::Absent
    } else {
        Precondition::Any
    };
    let ranks: Vec<_> = (0..width)
        .map(|rank| {
            let mut facts = found_facts();
            facts.key = format!("{URL}@{rank}");
            facts.dp_size = width;
            facts.dp_rank = rank;
            facts.health.probes = probes;
            if mode == Mode::Replace {
                facts.role = Role::Decode;
            }
            facts
        })
        .collect();
    let states: Vec<_> = ranks
        .iter()
        .map(|facts| move |_: Option<&WorkerFacts>| facts.clone())
        .collect();
    let rows: Vec<_> = ranks
        .iter()
        .zip(&states)
        .map(|(facts, state)| Stated {
            url: &facts.key,
            state,
        })
        .collect();
    writer
        .rows(&Registrant::Control, expect, &rows)
        .map(drop)
        .map_err(|reason| super::super::refused(&reason).code())
}

#[test]
fn a_rank_registered_during_preparation_cannot_shrink_the_reservation() {
    for room in [1, 2] {
        let (store, door) = with_counts_left(room);
        let writer = ReplicaMembershipWriter::new(Arc::clone(&door), operator(), under(RESTORED));
        let rank = |dp_rank| WorkerFacts {
            key: format!("{URL}@{dp_rank}"),
            dp_rank,
            dp_size: 2,
            ..found_facts()
        };
        let first = rank(0);
        let last = rank(1);
        let rows = [
            Stated {
                url: &first.key,
                state: &|_| first.clone(),
            },
            Stated {
                url: &last.key,
                state: &|standing| {
                    assert!(standing.is_none());
                    let concurrent = WorkerFacts {
                        incarnation: 1,
                        ..last.clone()
                    };
                    door.objects
                        .upsert(&store, concurrent, Registrant::Control)
                        .expect("a concurrent registration");
                    last.clone()
                },
            },
        ];
        let result = writer.rows(&Registrant::Control, Precondition::Any, &rows);
        let earlier = door.objects.read_row_under(&first.key);
        let later = door
            .objects
            .read_row_under(&last.key)
            .expect("the last rank");
        if room == 1 {
            let error = result.expect_err("both ranks need new incarnations");
            assert_eq!(
                super::super::refused(&error).code(),
                Code::ResourceExhausted
            );
            assert!(earlier.is_none(), "the first rank was partially committed");
            assert_eq!(later.facts.incarnation, 1);
        } else {
            result.expect("the original comparison needs both counts");
            let end = (RESTORED << 33) | LAST;
            assert_eq!(earlier.expect("first rank").facts.incarnation, end - 1);
            assert_eq!(later.facts.incarnation, end);
        }
    }
}

#[test]
fn both_writers_reserve_every_new_incarnation_before_writing_any_rank() {
    for hosted in [false, true] {
        for (room, probes) in [(1, true), (0, true), (1, false), (2, true), (2, false)] {
            let (store, door) = with_counts_left(room);
            let before = (store.epoch(), door.place());
            let answer = register_ranks(&door, hosted, Mode::Add, 2, probes);
            let rank = |rank| door.objects.read_row_under(&format!("{URL}@{rank}"));
            if room < 2 {
                assert_eq!(
                    (store.epoch(), door.place()),
                    before,
                    "hosted {hosted}, room {room}"
                );
                assert!(rank(0).is_none() && rank(1).is_none());
                assert_eq!(answer, Err(Code::ResourceExhausted));
            } else {
                answer.expect("connect signals cannot use a reserved count");
                let last = (RESTORED << 33) | LAST;
                assert_eq!(rank(0).expect("first").facts.incarnation, last - 1);
                assert_eq!(rank(1).expect("second").facts.incarnation, last);
            }
        }
    }
}

#[test]
fn only_new_lives_need_counts_when_replacing_or_resizing_ranks() {
    for hosted in [false, true] {
        for (room, mode, width, fits) in [
            (2, Mode::Upsert, 2, true),
            (2, Mode::Upsert, 3, false),
            (3, Mode::Upsert, 3, true),
            (3, Mode::Upsert, 4, false),
            (3, Mode::Replace, 2, false),
            (4, Mode::Replace, 2, true),
        ] {
            let (store, door) = with_counts_left(room);
            register_ranks(&door, hosted, Mode::Add, 2, true).expect("two original ranks");
            let before = (door.objects.all_rows(&store), door.place());
            let answer = register_ranks(&door, hosted, mode, width, true);
            if fits {
                answer.expect("one count per new rank");
                let last = door
                    .objects
                    .read_row_under(&format!("{URL}@{}", width - 1))
                    .expect("last rank");
                assert_eq!(last.facts.incarnation, (RESTORED << 33) | LAST);
            } else {
                assert_eq!((door.objects.all_rows(&store), door.place()), before);
                assert_eq!(answer, Err(Code::ResourceExhausted));
            }
        }
    }
}

#[test]
fn a_ranked_add_over_a_plain_row_stands_before_any_count_is_reserved() {
    for hosted in [false, true] {
        let (_, door) = with_counts_left(2);
        door.register(&operator(), under(RESTORED), &ask(spec(URL), Mode::Add))
            .expect("the plain row spends a count");
        assert_eq!(
            register_ranks(&door, hosted, Mode::Add, 2, true),
            Err(Code::AlreadyExists),
            "hosted {hosted}"
        );
    }
}

#[test]
fn a_run_draws_its_base_below_the_bound_and_apart_from_another_runs() {
    let drawn: Vec<u64> = (0..64)
        .map(|_| {
            let (store, log, _) = journaled(&LeasePlace::Process, 1);
            let objects = holder(&store);
            MembershipCalls::new(store, log, objects).base
        })
        .collect();
    assert!(drawn.iter().all(|&base| base < BOUND), "{drawn:?}");
    let mut apart = drawn.clone();
    apart.sort_unstable();
    apart.dedup();
    assert_eq!(apart.len(), drawn.len(), "{drawn:?}");
}

#[test]
fn two_runs_under_one_term_number_a_urls_lives_apart() {
    // Fix the term so only the base each run draws separates the two counts.
    let run = || {
        let (store, log, _) = journaled(&LeasePlace::Process, 1);
        MemoryStore::set_term(store.as_ref(), 1);
        let door = MembershipCalls::new(Arc::clone(&store), log, holder(&store));
        let first = row_of(
            &door
                .register(&operator(), under(1), &ask(spec(URL), Mode::Add))
                .expect("registered"),
        );
        (store, door, first)
    };
    let (_, earlier, removed) = run();
    let (_, later, standing) = run();
    assert_ne!(removed.incarnation, standing.incarnation);
    assert_ne!(removed.id, standing.id);
    // Inside one run the count keeps its order: a later life has the
    // higher number.
    let next = row_of(
        &earlier
            .register(&operator(), under(1), &ask(spec(URL), Mode::Replace))
            .expect("replaced"),
    );
    assert!(next.incarnation > removed.incarnation);
    // A removal read at the earlier run names no row of the later one.
    let removal = proto::DeregisterWorkerRequest {
        worker_id: removed.id,
        revision: removed.revision,
        drain: false,
    };
    let refused = later
        .deregister(&operator(), under(1), &removal)
        .expect_err("the earlier run's registration");
    assert_eq!(refused.code(), Code::NotFound);
    assert_eq!(
        later.objects.read_row_under(URL).map(|row| row.id.0),
        Some(standing.id)
    );
}

#[test]
fn a_removal_that_arrives_twice_never_takes_the_urls_next_registration() {
    let (_, door) = door();
    let first = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
            .expect("registered"),
    );
    let removal = proto::DeregisterWorkerRequest {
        worker_id: first.id,
        revision: first.revision,
        drain: false,
    };
    door.deregister(&operator(), under(TERM), &removal)
        .expect("removed");
    // The worker registers again before the removal's retry lands (its
    // first answer was lost): a new row, at the revision the first had.
    let second = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
            .expect("registered again"),
    );
    assert_eq!(second.revision, first.revision);
    assert_ne!(second.id, first.id, "a life of its own");
    assert!(second.incarnation > first.incarnation);

    let retried = door
        .deregister(&operator(), under(TERM), &removal)
        .expect_err("the retry names a registration that left");
    assert_eq!(retried.code(), Code::NotFound);
    let stands = door
        .objects
        .read_row_under(URL)
        .expect("the second registration");
    assert_eq!((stands.id.0, stands.revision), (second.id, second.revision));
}

#[test]
fn a_patch_under_a_registration_that_left_never_writes_the_urls_next_one() {
    let (_, door) = door();
    let first = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
            .expect("registered"),
    );
    let removal = proto::DeregisterWorkerRequest {
        worker_id: first.id,
        revision: first.revision,
        drain: false,
    };
    door.deregister(&operator(), under(TERM), &removal)
        .expect("removed");
    let second = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec(URL), Mode::Add))
            .expect("registered again"),
    );
    // A patch its caller made of the first registration, arriving late.
    let late = proto::PatchWorkerRequest {
        worker_id: first.id,
        labels: [("lane".to_owned(), "late".to_owned())].into(),
        revision: first.revision,
        ..Default::default()
    };
    let refused = door
        .patch(&operator(), under(TERM), &late)
        .expect_err("the patch names a registration that left");
    assert_eq!(refused.code(), Code::NotFound);
    let stands = door
        .objects
        .read_row_under(URL)
        .expect("the second registration");
    assert_eq!((stands.id.0, stands.revision), (second.id, second.revision));
    assert!(stands.facts.labels.is_empty());
}
