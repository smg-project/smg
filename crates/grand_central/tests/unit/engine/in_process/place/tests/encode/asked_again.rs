//! An encode request with an item asked again inside one call keeps the decode its failed
//! walk could send to, as a pair does.

use super::*;

/// Issue 13297: behind a dead prefill each request asked again took two decode turns.
#[test]
fn an_item_asked_again_behind_a_dead_prefill_takes_one_decode_turn() {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let engine = hosted(engine_of(&document));
    let mut out_of_turn = Vec::new();
    for (prefills, decodes) in [(2, 2), (3, 3), (2, 4)] {
        let three = Three::of([prefills, decodes, 1], |_, _| true);
        three.workers[0][1].set_status(WorkerStatus::NotReady);
        let (facts, classes) = ([PLAIN], vec![1_u32; prefills]);
        let keys = [Identity::plain("01")];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let request = asking(three.lists((&facts, &classes)), items);
        let placed = || three.places(&engine.place(&request).expect("a placement"));
        let taken: Vec<usize> = (0..12).map(|_| placed().1).collect();
        let turns = (0..12).map(|turn| (taken[0] + turn) % decodes);
        if !turns.eq(taken.iter().copied()) {
            out_of_turn.push(format!("{prefills} prefills, {decodes} decodes: {taken:?}"));
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}
