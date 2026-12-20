use super::*;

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

#[test]
fn an_item_asked_again_behind_dead_decodes_takes_one_prefill_turn() {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    let engine = hosted(engine_of(&document));
    let mut defects = Vec::new();
    for (prefills, decodes) in [(2, 5), (2, 6), (3, 5), (2, 8)] {
        let three = Three::of([prefills, decodes, 1], |_, _| true);
        for decode in three.workers[1].iter().take(4) {
            decode.set_status(WorkerStatus::NotReady);
        }
        let (facts, classes) = ([PLAIN], vec![1_u32; prefills]);
        let keys = [Identity::plain("01")];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let request = asking(three.lists((&facts, &classes)), items);
        let placed = || three.places(&engine.place(&request).expect("a placement"));
        let total = 12 * decodes;
        let taken: Vec<usize> = (0..total).map(|_| placed().0).collect();
        let mut counts = vec![0; prefills];
        for &prefill in &taken {
            counts[prefill] += 1;
        }
        let expected = vec![total / prefills; prefills];
        let turns = (0..total).map(|turn| (taken[0] + turn) % prefills);
        if counts != expected || !turns.eq(taken.iter().copied()) {
            defects.push(format!(
                "{prefills}x{decodes}: shares {counts:?}, first {:?}",
                &taken[..12]
            ));
        }
    }
    assert!(defects.is_empty(), "{defects:#?}");
}
