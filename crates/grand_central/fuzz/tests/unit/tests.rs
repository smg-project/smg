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
    // Six spec fixtures and 28 corpus items, and then the specs the pages show. A source that
    // gives no base stops the harness where the bases are read.
    assert!(
        read > 34,
        "the fixtures, the corpus and some page's spec are bases, of {read}"
    );
}

#[test]
fn a_page_gives_its_yaml_blocks_under_either_line_ending() {
    let page = "Text.\n```sh\ncargo test\n```\n- An item:\n\n  ```yaml\n  profiles:\n    main: {}\n  ```\n```yaml\na: 1\n```\n";
    let blocks = ["profiles:\n  main: {}\n", "a: 1\n"];
    assert_eq!(
        shaped::fenced(page),
        blocks,
        "the page gives its two yaml blocks, the indented one without its margin"
    );
    assert_eq!(
        shaped::fenced(&page.replace('\n', "\r\n")),
        blocks,
        "the page gives the same blocks when its lines end in CRLF"
    );
}

#[test]
fn empty_bytes_give_the_first_base_unedited() {
    assert_eq!(
        Some(shaped::document(&[])),
        shaped::bases().next(),
        "empty bytes give the first base as it is written"
    );
}

#[test]
fn an_edit_cut_short_by_the_end_of_the_bytes_leaves_the_edit_before_it() {
    // The first base, two edits: the first removes the root's first entry, and the last byte
    // starts a second at the root with no byte left to choose what it does.
    let document = shaped::document(&[0, 2, 0, 0, 1, 2]);
    assert_ne!(
        Some(document),
        shaped::bases().next(),
        "the first edit stays when the second is cut short"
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
    let (mut unread, mut invalid) = (0, 0);
    let (mut single_picks, mut pair_picks, mut encode_pair_picks) = (0, 0, 0);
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
                Some(PlanName::Single) if !paired => single_picks += 1,
                Some(PlanName::PdPair) if paired => pair_picks += 1,
                Some(PlanName::Epd) if paired => encode_pair_picks += 1,
                _ => {}
            }
        }
    }
    for (count, expected) in [
        (
            single_picks,
            "some single documents reach a pick of one worker",
        ),
        (pair_picks, "some pd-pair documents reach a pick of a pair"),
        (
            encode_pair_picks,
            "some epd documents reach a pick of a pair",
        ),
        (invalid, "the validator refuses some documents"),
        (unread, "the reader refuses some documents by their shape"),
    ] {
        assert!(count > 0, "{expected}");
    }
}
