//! A pick the binding's sessions rule placed alone: the record's two writes
//! and a host's token tree take it by the rule's own word of it.

use super::*;

/// A pick the binding's sessions rule placed alone is recorded by the
/// rule's own word of it, at both of the record's writes: the one behind a
/// decision named its rows under a hash index, and the one behind a
/// decision handed the column whole. A pick the rule keeps from the profile
/// leaves no prefix. One that is the profile's own, the rule's default, is
/// written as a pick by the profile's stages is. A pick is written for the
/// first of its targets its caller sends to (`sends_to`), and for none
/// where it sends to none. The
/// lookup returns the answer it is handed either
/// way, but for what the pick states of its first target
/// ([`a_pick_its_rule_keeps_from_the_profile_states_nothing`]): a pin the
/// keyed entry followed passes through it with its answer made. The live
/// profile of the column form is named no row, and its prefix stage reads
/// sent prefixes: the list keeps the record by that profile's own word,
/// with a shadow beside it or none, and the column shows
/// what that record holds. A gateway's sticky map hands a request it places
/// to no policy, so the policy's record never takes it
/// (`model_gateway/src/policies/registry.rs:791`, `:840`).
#[test]
fn a_pick_the_sessions_rule_placed_is_recorded_by_the_rules_word_at_both_writes() {
    for whole in [false, true] {
        let spec = if whole {
            // The shadow is the preset's profile, named rows. The live
            // profile's two warm-up stages rule by different windows: it is
            // named no row and reads the column whole.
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
        // One decision of `asked` answered `answer`: the blocks the record
        // held for each worker when it was asked. The lookup returns the
        // answer it was handed.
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
                // The caller sends to every worker but the one at 3.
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
        // Kept from the profile: nothing is written, at one decision or two.
        let untold = ruled(1, bed.ids[1], RulePlaced::Untold);
        assert_eq!(decided(&kept, untold), [0; 4], "whole: {whole}");
        assert_eq!(decided(&kept, untold), [0; 4], "whole: {whole}: kept");
        assert_eq!(decided(&kept, shed()), [0; 4], "whole: {whole}: kept twice");
        // The profile's own: written for the rule's worker.
        let told = ruled(1, bed.ids[1], RulePlaced::Told);
        assert_eq!(decided(&own, told), [0; 4], "whole: {whole}");
        assert_eq!(decided(&own, shed()), [0, 4, 0, 0], "whole: {whole}: told");
        // The stages' pick of the first prompt is written as that one was,
        // behind a lead its caller passes over: the worker at 3.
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
        // A pick whose one target its caller passes over: nothing is written.
        let (lost, alone) = (prompt(3_000, 4), picked(3, bed.ids[3]));
        assert_eq!(decided(&lost, alone), [0; 4], "whole: {whole}");
        assert_eq!(decided(&lost, shed()), [0; 4], "whole: {whole}: to none");
    }
}

/// The host's token tree takes the prompt of a pick the binding's sessions
/// rule placed alone by the rule's own word of it, as the record of hashed
/// prefixes does
/// ([`a_pick_the_sessions_rule_placed_is_recorded_by_the_rules_word_at_both_writes`]).
/// A pick the rule keeps from the profile leaves no prompt in the tree. One
/// that is the profile's own is written as a pick by the profile's stages
/// is. The lookup returns the answer it is handed either way, but for what
/// it states of the pick: nothing of one kept from the profile, and its
/// worker's entry of the match's rows of one that is the profile's own. A
/// gateway's sticky map hands a request it places to no policy, so the
/// policy's tree never takes that request's prompt
/// (`model_gateway/src/policies/registry.rs:791`, `:840`).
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
