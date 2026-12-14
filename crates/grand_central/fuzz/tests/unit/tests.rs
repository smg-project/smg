use smg_grand_central::document::{operator::MAX_DOCUMENT_BYTES, PlanName, SpecError};

use super::*;

/// Pseudo-random inputs of 0 to 64 bytes from a fixed LCG, the same on every run.
fn inputs(count: usize) -> impl Iterator<Item = Vec<u8>> {
    let mut state = 11_404_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state.to_be_bytes()[0]
    };
    (0..count).map(move |_| {
        let len = usize::from(next()) % 65;
        (0..len).map(|_| next()).collect()
    })
}

#[test]
fn an_empty_or_unclosed_document_is_refused_by_the_reader() {
    for document in ["", "profiles: ["] {
        let result = check(document.as_bytes());
        assert!(
            matches!(result, Err(SpecRejected::Unparsed { .. })),
            "the reader refuses {document:?}, got {result:?}"
        );
    }
}

#[test]
fn a_spec_with_an_empty_profiles_map_is_refused_by_the_validator() {
    let result = check(b"apiVersion: smg.policy/v1\nprofiles: {}\n");
    assert!(
        matches!(result, Err(SpecRejected::Invalid(SpecError::Empty))),
        "the validator refuses a spec with no profile as empty, got {result:?}"
    );
}

#[test]
fn a_spec_without_bindings_picks_one_single_worker() {
    let spec = include_bytes!("../../../tests/specs/one-profile.yaml");
    let result = check(spec);
    assert!(
        matches!(
            &result,
            Ok(Decision::Pick(pick)) if pick.targets.first().is_some_and(|target| target.pair.is_none())
        ),
        "the one-profile spec picks a worker with no pair, got {result:?}"
    );
}

#[test]
fn a_pair_binding_picks_a_prefill_and_a_decode_worker() {
    let spec = include_bytes!("../../../tests/specs/pair-and-single.yaml");
    let result = check(spec);
    assert!(
        matches!(
            &result,
            Ok(Decision::Pick(pick)) if pick.targets.first().is_some_and(|target| target.pair.is_some())
        ),
        "the pd-pair binding picks a pair, got {result:?}"
    );
}

#[test]
fn an_epd_binding_places_an_encoder_beside_its_pair() {
    let document = "apiVersion: smg.policy/v1
profiles:
  main: { pick: round-robin }
bindings:
  - match: { model: vision }
    plan: epd
    profile: { encode: main, prefill: main, decode: main }
";
    let spec = Format::Yaml.read(document.as_bytes()).unwrap();
    let applied = AppliedSpec::validate(&spec).unwrap();
    let mut placed = EncodePlaced::new();
    let decision = decision::decide_once(&spec, applied.engine(), &mut placed);
    assert!(
        matches!(
            &decision,
            Decision::Pick(pick) if pick.targets.first().is_some_and(|target| target.pair.is_some())
        ),
        "the epd binding picks a pair, got {decision:?}"
    );
    assert_eq!(
        placed.encoders().len(),
        1,
        "the epd binding places the one encoder"
    );
}

#[test]
fn every_base_unedited_is_checked_without_a_panic() {
    let mut read = 0;
    for document in shaped::bases() {
        let _ = check(document.as_bytes());
        read += 1;
    }
    // Six spec fixtures and 28 corpus items, before the specs the pages show.
    assert!(
        read >= 34,
        "the fixtures and the corpus are bases, of {read}"
    );
}

#[test]
fn empty_bytes_give_the_first_base_unedited_and_it_reaches_a_pick() {
    // The bases are the sorted specs first, so the first is `admission-bare-key.yaml`.
    let spec: serde_yaml::Value =
        serde_yaml::from_str(include_str!("../../../tests/specs/admission-bare-key.yaml")).unwrap();
    let document = shaped::document(&[]);
    assert_eq!(
        document,
        serde_yaml::to_string(&spec).unwrap(),
        "empty bytes give the first spec in path order as it is committed"
    );
    let result = check(document.as_bytes());
    assert!(
        matches!(result, Ok(Decision::Pick(_))),
        "the unedited spec reaches a pick, got {result:?}"
    );
}

#[test]
fn a_second_call_with_the_same_bytes_gives_the_same_document() {
    for bytes in inputs(256) {
        assert_eq!(
            shaped::document(&bytes),
            shaped::document(&bytes),
            "the document for {bytes:?} is the same on a second call"
        );
    }
}

#[test]
fn random_bytes_give_yaml_that_reaches_a_pick_under_each_plan_and_both_kinds_of_refusal() {
    let (mut unread, mut invalid, mut picked) = (0, 0, 0);
    let (mut pair_picks, mut encode_pair_picks) = (0, 0);
    for bytes in inputs(4096) {
        let document = shaped::document(&bytes);
        assert!(
            serde_yaml::from_str::<serde_yaml::Value>(&document).is_ok(),
            "the document for {bytes:?} is YAML:\n{document}"
        );
        assert!(
            (document.len() as u64) < MAX_DOCUMENT_BYTES,
            "the document for {bytes:?} is under the reader's size bound"
        );
        let result = check(document.as_bytes());
        match &result {
            Err(SpecRejected::Unparsed { .. }) => unread += 1,
            Err(SpecRejected::Invalid(_)) => invalid += 1,
            Ok(Decision::Pick(_)) => picked += 1,
            _ => {}
        }
        // The plan of the first binding, which is the one the decision is asked for.
        let plan = Format::Yaml.read(document.as_bytes()).ok().map(|spec| {
            spec.bindings
                .first()
                .map_or(PlanName::Single, |binding| binding.plan.unwrap_or_default())
        });
        if let Ok(Decision::Pick(pick)) = &result {
            let paired = pick
                .targets
                .first()
                .is_some_and(|target| target.pair.is_some());
            match plan {
                Some(PlanName::PdPair) if paired => pair_picks += 1,
                Some(PlanName::Epd) if paired => encode_pair_picks += 1,
                _ => {}
            }
        }
    }
    assert!(picked > 0, "some documents reach a pick");
    assert!(
        pair_picks > 0,
        "some pd-pair documents reach a pick of a pair"
    );
    assert!(
        encode_pair_picks > 0,
        "some epd documents reach a pick of a pair"
    );
    assert!(invalid > 0, "the validator refuses some documents");
    assert!(
        unread > 0,
        "the reader refuses some documents by their shape"
    );
}
