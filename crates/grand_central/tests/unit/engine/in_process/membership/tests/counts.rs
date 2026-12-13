//! The follow's counts, which a debug build asserts after each event and
//! whole read. Each case forces a count the held workers do not make.

use super::{drain, following, id, register, registry, MODEL};

/// An id counted more often than workers are held under it stops the next
/// event.
#[test]
#[should_panic(expected = "the count under each id is the held workers with that id")]
fn a_count_under_an_id_off_the_held_workers_stops_the_next_event() {
    let registry = registry(1);
    let (engine, _heard, mut follow) = following(&registry);
    follow.under.insert(id(0), 2);
    register(&registry, 1);
    drain(&engine, &mut follow);
}

/// A model counted more often than held workers stated it stops a whole
/// read, asked alone as the upkeep asks it.
#[test]
#[should_panic(expected = "the count of each model is the held workers that stated it")]
fn a_count_of_a_model_off_the_held_workers_stops_a_whole_read() {
    let registry = registry(1);
    let (engine, _heard, mut follow) = following(&registry);
    follow.stated.insert(MODEL.into(), 2);
    engine.read_whole(&mut follow);
}
