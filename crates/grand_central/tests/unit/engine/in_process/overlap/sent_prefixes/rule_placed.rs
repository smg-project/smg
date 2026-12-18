//! For picks made by the binding's sessions rule alone, `Told` (the default) records the prompt
//! like a stage pick. `Untold` writes it to neither the hashed record nor the host's token tree.
//! The gateway's sticky map bypasses the policy when it places a request itself (`select_sticky`).
//! A followed pin already has an answer. Lookup can change only the first target's overlap.
//! In the tree, a `Told` pick reports its worker's match row. An `Untold` pick states no overlap.

use super::*;

/// Both record paths use the first target accepted by `sends_to`, if any, for picks they record.
#[test]
fn a_pick_the_sessions_rule_placed_is_recorded_by_the_rules_word_at_both_writes() {
    for whole in [false, true] {
        let spec = if whole {
            // The hash case uses named rows. Here different warm-up windows force a whole
            // column. The live prefix stage reads sent prefixes, so the pool keeps the record
            // with or without the shadow, which uses named rows.
            let mut document = PolicySpec::preset("cache_aware").expect("the preset");
            document.generation = 1;
            let twin = document.profiles["cache_aware"].clone();
            document.profiles.insert("twin".into(), twin);
            document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
            let profile = document
                .profiles
                .get_mut("cache_aware")
                .expect("the preset's profile");
            profile.score.push(
                ScoreStage::WarmupSlice(WarmupSliceParams {
                    weight: 1.0,
                    secs: Some(7),
                    ..WarmupSliceParams::default()
                })
                .into(),
            );
            AppliedSpec::validate(&document).expect("the document validates")
        } else {
            recorded("cache_aware")
        };
        let cap = spec.engine().affinity_rows_cap(MODEL, Phase::Single);
        assert_eq!(cap == 0, whole, "the form of the write");
        let record = spec.engine().pool_record_for(MODEL, Phase::Single);
        assert!(record.is_some(), "whole: {whole}: the list keeps a record");
        let (affinity, _, _) = hosted(false);
        let bed = Bed::new(affinity, spec, 4);
        let decided = |asked: &PromptHashes, answer: Decision| {
            let mut held = vec![0; bed.ids.len()];
            let returned = decide(
                &bed.affinity,
                &bed.pool,
                &bed.spec,
                &bed.workers,
                &bed.ids,
                &mut request(asked, 7, NOW),
                None,
                |_| None,
                || None,
                |target| target.position != 3,
                |facts| {
                    assert_eq!(facts.named.is_none(), whole);
                    match facts.named {
                        Some(rows) => {
                            for holder in rows.holders {
                                held[holder.row as usize] = holder.predicted_blocks;
                            }
                        }
                        None => {
                            for (row, worker) in facts.affinity.iter().enumerate() {
                                held[row] = worker.predicted_blocks;
                            }
                        }
                    }
                    answer
                },
            );
            assert_eq!(
                unstated(returned),
                answer,
                "whole: {whole}: the answer handed"
            );
            held
        };
        let (kept, own) = (prompt(1_000, 4), prompt(2_000, 4));
        let untold = ruled(1, bed.ids[1], RulePlaced::Untold);
        assert_eq!(decided(&kept, untold), [0; 4], "whole: {whole}");
        assert_eq!(decided(&kept, untold), [0; 4], "whole: {whole}: kept");
        assert_eq!(decided(&kept, shed()), [0; 4], "whole: {whole}: kept twice");
        let told = ruled(1, bed.ids[1], RulePlaced::Told);
        assert_eq!(decided(&own, told), [0; 4], "whole: {whole}");
        assert_eq!(decided(&own, shed()), [0, 4, 0, 0], "whole: {whole}: told");
        let mut by_stages = picked(2, bed.ids[2]);
        if let Decision::Pick(pick) = &mut by_stages {
            pick.targets.lead(Target {
                position: 3,
                id: bed.ids[3],
                ..Target::default()
            });
        }
        assert_eq!(decided(&kept, by_stages), [0; 4], "whole: {whole}");
        assert_eq!(
            decided(&kept, shed()),
            [0, 0, 4, 0],
            "whole: {whole}: the stages'"
        );
        let (lost, alone) = (prompt(3_000, 4), picked(3, bed.ids[3]));
        assert_eq!(decided(&lost, alone), [0; 4], "whole: {whole}");
        assert_eq!(decided(&lost, shed()), [0; 4], "whole: {whole}: to none");
    }
}

#[test]
fn a_pick_the_sessions_rule_placed_is_written_to_a_tree_by_the_rules_word() {
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, preset("cache_aware"), 4);
    let (kept, own) = (tokens(1_000, 4), tokens(2_000, 4));
    let miss = holds(0, 4, OverlapSource::None);
    let untold = ruled(1, bed.ids[1], RulePlaced::Untold);
    assert_eq!(answered_in_tree(&bed, &kept, untold), Overlap::NONE);
    assert!(
        bed.keyed(&kept, 0, None).is_empty(),
        "kept from the profile"
    );
    let told = ruled(1, bed.ids[1], RulePlaced::Told);
    assert_eq!(answered_in_tree(&bed, &own, told), miss);
    assert_eq!(bed.keyed(&own, 0, None), [(1, 0, 4)], "the rule's, told");
    assert_eq!(stated_in_tree(&bed, &kept, 2), miss);
    assert_eq!(bed.keyed(&kept, 0, None), [(2, 0, 4)], "the stages'");
}
