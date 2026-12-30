use super::{drain, following, id, register, registry};

#[test]
#[should_panic(expected = "the count under each id is the held workers with that id")]
fn a_count_under_an_id_off_the_held_workers_stops_the_next_event() {
    let registry = registry(1);
    let (engine, _heard, mut follow) = following(&registry);
    follow.under.insert(id(0), 2);
    register(&registry, 1);
    drain(&engine, &mut follow);
}
