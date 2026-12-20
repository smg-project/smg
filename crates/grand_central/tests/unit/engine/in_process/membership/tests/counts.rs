use super::{drain, following, id, register, registry, MODEL};

#[test]
#[should_panic(expected = "the count under each id is the held workers with that id")]
fn a_count_under_an_id_off_the_held_workers_stops_the_next_event() {
    let registry = registry(1);
    let (engine, _heard, mut follow) = following(&registry);
    follow.under.insert(id(0), 2);
    register(&registry, 1);
    drain(&engine, &mut follow);
}

#[test]
#[should_panic(expected = "the count of each model is the held workers that stated it")]
fn a_count_of_a_model_off_the_held_workers_stops_a_whole_read() {
    let registry = registry(1);
    let (engine, _heard, mut follow) = following(&registry);
    follow.stated.insert(MODEL.into(), 2);
    engine.read_whole(&mut follow);
}
