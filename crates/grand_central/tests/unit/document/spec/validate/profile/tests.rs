use std::collections::BTreeMap;

use super::*;
use crate::{
    document::spec::tests::spec_with_score,
    engine::view::{Candidate, Constraints, Health, LoadRow, RequestFacts, WorkerId},
    load::load_report_reader::LoadReportReader,
    stages::registry::StageRegistry,
};

fn scorer_of(
    stage: &ScoreStage,
    gates: Gates,
    backend_queue: bool,
    boundaries: &[u32],
    from: StageInputs<'_>,
    sent: impl FnOnce() -> Arc<DispatchCredit>,
    at: &At,
) -> Result<Box<dyn Scorer>, SpecError> {
    Ok(scorer_with_ring(stage, gates, backend_queue, boundaries, from, sent, at)?.0)
}

#[test]
fn least_cost_reads_the_compared_rows_whole_behind_a_rank() {
    let spec = spec_with_score(
        r#"{"least-cost":{"terms":{"load.running":7},"unreported":"missing-as-zero"}}"#,
    );
    let catalog = StageRegistry::builtin();
    let entry = &spec.profiles["p"].score[0];
    let from = StageInputs {
        catalog: &catalog,
        reports: LoadReportReader::new(None),
        signals: &[],
        plugins: &BTreeMap::new(),
    };
    let Scored::Typed(stage) = scored(
        entry,
        "p",
        &At::new("profiles.p.score[0]"),
        from,
        SentSettings::default(),
        &mut SentSlot::default(),
    )
    .expect("a built-in scorer") else {
        panic!("a typed scorer");
    };
    let scorer = scorer_of(
        &stage,
        Gates::of(None, None, None),
        false,
        &spec.view.boundaries,
        from,
        || panic!("no term reads sends"),
        &At::new("profiles.p.score[0].least-cost"),
    )
    .expect("valid parameters");
    assert_eq!(scorer.name(), "least-cost");
    assert!(scorer.row_wise());
    assert!(!scorer.front_wise());
}

#[test]
fn a_built_in_stage_is_made_under_the_age_limit_of_the_builds_reading() {
    let spec = spec_with_score(r#"{"resident-work":{"request_tokens":0}}"#);
    let catalog = StageRegistry::builtin();
    let facts = RequestFacts {
        now_micros: 5_000_000,
        ..RequestFacts::default()
    };
    let rows = |age_micros: u64| {
        [(8_000, age_micros), (1_000, 0), (3_000, 0)]
            .into_iter()
            .zip(0u32..)
            .map(|((resident_tokens, age_micros), position)| Candidate {
                position,
                id: WorkerId(1_000 + u64::from(position)),
                health: Health {
                    healthy: true,
                    ..Health::default()
                },
                load: Some(LoadRow {
                    resident_tokens,
                    resident_counted: true,
                    ..LoadRow::default()
                }),
                load_sampled_at_micros: facts.now_micros - age_micros,
                ..Candidate::default()
            })
            .collect::<Vec<_>>()
    };
    let (old, fresh) = (rows(2_000_000), rows(0));
    let room = FilterStage::HasRoom(HasRoomParams {
        used: BTreeMap::from([("load.resident_tokens".to_string(), 1.0)]),
        capacity_per_worker: Some(Capacity::Fixed(8_192.0)),
        headroom: 0.0,
        capacity: None,
    });
    for (limit_ms, reads_the_old_report) in [(None, true), (Some(1_000), false)] {
        let from = StageInputs {
            catalog: &catalog,
            reports: LoadReportReader::new(limit_ms),
            signals: &[],
            plugins: &BTreeMap::new(),
        };
        let Scored::Typed(stage) = scored(
            &spec.profiles["p"].score[0],
            "p",
            &At::new("profiles.p.score[0]"),
            from,
            SentSettings::default(),
            &mut SentSlot::default(),
        )
        .expect("a built-in scorer") else {
            panic!("a typed scorer");
        };
        let scorer = scorer_of(
            &stage,
            Gates::of(None, None, None),
            false,
            &spec.view.boundaries,
            from,
            || panic!("resident-work reads no sends"),
            &At::new("profiles.p.score[0].resident-work"),
        )
        .expect("valid parameters");
        let scores = |rows: &[Candidate]| {
            let mut out = [0.0; 3];
            scorer.score(&facts, rows, &[0, 1, 2], &mut out);
            out
        };
        let (of_old, of_fresh) = (scores(&old), scores(&fresh));
        assert_eq!(
            of_old == of_fresh,
            reads_the_old_report,
            "the scorer under the limit {limit_ms:?} scores {of_old:?} and {of_fresh:?}"
        );
        let filter = filter_of(
            &room,
            from,
            || panic!("the rule reads no sends"),
            &At::new("profiles.p.filter[0].has-room"),
        )
        .expect("a valid rule");
        let cx = Constraints::default();
        assert_eq!(
            filter.keep(&facts, &old[0], &cx),
            reads_the_old_report,
            "the filter under the limit {limit_ms:?}"
        );
        assert!(filter.keep(&facts, &fresh[0], &cx));
    }
}

#[test]
fn a_prefix_ring_is_made_under_the_boundaries_it_is_handed() {
    let spec = spec_with_score(r#"{"consistent-hash":{"prefix_tokens":512}}"#);
    let catalog = StageRegistry::builtin();
    let from = StageInputs {
        catalog: &catalog,
        reports: LoadReportReader::new(None),
        signals: &[],
        plugins: &BTreeMap::new(),
    };
    let Scored::Typed(stage) = scored(
        &spec.profiles["p"].score[0],
        "p",
        &At::new("profiles.p.score[0]"),
        from,
        SentSettings::default(),
        &mut SentSlot::default(),
    )
    .expect("a built-in scorer") else {
        panic!("a typed scorer");
    };
    let scorer = scorer_of(
        &stage,
        Gates::of(None, None, None),
        false,
        &[256, 1_024, 4_096],
        from,
        || panic!("the ring reads no sends"),
        &At::new("profiles.p.score[0].consistent-hash"),
    )
    .expect("valid parameters");
    let rule = scorer.places_by_heads().expect("a ring keyed by a prefix");
    assert_eq!(
        (rule.depth, rule.boundaries),
        (512, &[256, 1_024, 4_096][..])
    );
}
