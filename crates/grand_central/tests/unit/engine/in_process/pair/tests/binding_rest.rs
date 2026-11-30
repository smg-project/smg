//! The cases of a pair decided at rest by its binding's own word
//! ([`Engine::rows_stand_under`](crate::engine::framework::Engine)): under
//! a document another binding of which scores, the pair of a binding whose
//! profiles read no count is written with no read of a worker object.

use super::*;

/// A document of two pair bindings: the pair of [`MODEL`] under the preset
/// `mine` on both sides, and the pair of another model under `other`. The
/// second binding's profiles stand behind the first's, so a decision's
/// trace names the same profiles as under the first binding alone.
pub(super) fn beside(mine: &str, other: &str) -> PolicySpec {
    let pair = |preset| PolicySpec::pair_presets(preset, preset).expect("the pair presets");
    let (mut document, second) = (pair(mine), pair(other));
    let mut binding = second.bindings[0].clone();
    for (side, profile) in second.profiles {
        let name = format!("z-{side}");
        document.profiles.insert(name.clone(), profile);
        binding.profiles.insert(side, name);
    }
    binding.matcher.model = "model-b".into();
    document.bindings[0].matcher.model = MODEL.into();
    document.bindings.push(binding);
    document
}

/// The requests in flight that the calling thread's last pair decision
/// wrote into its rows, a side: none where no worker object was read.
fn counts_read() -> [u32; 2] {
    BUFFERS.with_borrow(|buffers| {
        let read = |rows: &[Candidate]| rows.iter().map(|row| row.in_flight).sum();
        [read(&buffers.rows[0]), read(&buffers.rows[1])]
    })
}

/// A pair whose two profiles read no count rests its rows beside a
/// binding that scores: no worker object is read, and each seed's pick
/// names, target for target, the workers a document that holds the
/// binding alone names. The scoring binding's own pair reads every
/// worker object, as it did.
#[test]
fn a_pair_beside_a_binding_that_scores_is_decided_at_rest_as_alone() {
    let alone = PolicySpec::pair_presets("round_robin", "round_robin");
    let documents = [
        alone.expect("the pair presets"),
        beside("round_robin", "least_load"),
        beside("least_load", "round_robin"),
    ];
    let hosts = documents.map(|document| host_of(document, 4, 4));
    // What a worker object alone knows: a request in flight a side.
    for host in &hosts {
        host.prefills[1].increment_load();
        host.decodes[2].increment_load();
    }
    let [alone, rests, scores] = &hosts;
    for seed in 0..64 {
        let said = [alone, rests].map(|host| {
            let decision = host.decide(&OPEN, seed, None);
            let pick = decision.pick().expect("a pair is picked");
            (format!("{:?}", pick.targets), counts_read())
        });
        assert_eq!(said[0], said[1], "seed {seed}");
        assert_eq!(said[1].1, [0, 0], "seed {seed}: no object is read");
        let decision = scores.decide(&OPEN, seed, None);
        assert!(decision.pick().is_some(), "seed {seed}");
        assert_eq!(counts_read(), [1, 1], "seed {seed}: its stages score");
    }
}

/// A pair runs no stage of its plan's encode profile. Under a document of
/// three sides whose encode side scores, the pair's own entry rests its
/// rows: no worker object is read, and each seed's pick names, target
/// for target, the workers the same two sides name under an encode side
/// that reads no count.
#[test]
fn a_pair_under_an_encode_side_that_scores_is_decided_at_rest() {
    let side = "round_robin";
    let documents = [side, "power_of_two"]
        .map(|encode| PolicySpec::epd_presets(encode, side, side).expect("the presets"));
    let hosts = documents.map(|document| host_of(document, 4, 4));
    // What a worker object alone knows: a request in flight a side.
    for host in &hosts {
        host.prefills[1].increment_load();
        host.decodes[2].increment_load();
    }
    let [whole, scored] = &hosts;
    for seed in 0..64 {
        let said = [whole, scored].map(|host| {
            let decision = host.decide(&OPEN, seed, None);
            let pick = decision.pick().expect("a pair is picked");
            (format!("{:?}", pick.targets), counts_read())
        });
        assert_eq!(said[0], said[1], "seed {seed}");
        assert_eq!(said[1].1, [0, 0], "seed {seed}: no object is read");
    }
}
