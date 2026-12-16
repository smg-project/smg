//! Profile send counts treat each side independently. They include stage picks and `Told` rule
//! picks, skip `Untold`, and count prefill at dispatch. A first decode counted at issue adds
//! nothing at dispatch. The gateway policy counts its own placements and skips sticky map picks.

use super::*;

/// `None` means the stages placed that side. Otherwise the sessions rule alone placed it.
fn placed(prefill: Option<RulePlaced>, decode: Option<RulePlaced>) -> Decision {
    let side = |kept: Option<RulePlaced>, ids: &[u64]| {
        let mut targets = Targets::new();
        for (at, &id) in ids.iter().enumerate() {
            targets.push(Target {
                position: at as u32,
                id: WorkerId(id),
                ..Target::default()
            });
        }
        if let Some(kept) = kept {
            targets.by_rule(kept);
        }
        targets
    };
    let prefill = side(prefill, &[1]);
    let mut targets = side(decode, &[101, 102]);
    let first = *prefill.first().expect("a prefill");
    targets.pair_under(&first, SessionVerdict::None, prefill.placing(), false);
    Decision::Pick(Pick {
        targets,
        ..Pick::default()
    })
}

/// These leases carry no session, so the session table stays unchanged across dispatch.
#[test]
fn a_count_of_sends_takes_a_side_by_the_sides_own_word() {
    let document = PolicySpec::pair_presets("least_load", "least_load");
    let document = document.expect("the pair presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = spec.engine();
    let counts = || format!("{engine:?}");
    let decodes = || -> Vec<u32> {
        let row = Candidate {
            id: WorkerId(101),
            ..Default::default()
        };
        let facts = RequestFacts::default();
        let counts = engine.sent_credits.iter();
        counts
            .map(|count| count.read(&facts, &row).requests)
            .collect()
    };
    let words = [None, Some(RulePlaced::Told), Some(RulePlaced::Untold)];
    for (prefill, decode) in words.into_iter().flat_map(|p| words.map(|d| (p, d))) {
        let decision = placed(prefill, decode);
        let before = decodes();
        let issued = issue(engine, &facts(), &decision, LeaseId(9), false);
        let (lease, session) = issued.expect("a pair's lease");
        let told = u32::from(decode != Some(RulePlaced::Untold));
        let stepped: Vec<u32> = before.iter().map(|sends| sends + told).collect();
        assert_eq!(decodes(), stepped, "{prefill:?}, {decode:?}: the issue");
        let taken = first_target(&decision);
        let held = HeldDecision {
            decision: &decision,
            lease: &lease,
            index: 0,
            target: &taken,
            decode: HeldDecode {
                session,
                tokens: lease.tokens,
                chars: lease.chars,
                bytes: lease.bytes,
                chosen: false,
            },
        };
        for (side, kept) in [(Side::Prefill, prefill), (Side::Decode, decode)] {
            let before = counts();
            tell(engine, &held, dispatched(side, 0));
            let counted = counts() != before;
            let told = side == Side::Prefill && kept != Some(RulePlaced::Untold);
            assert_eq!(counted, told, "{prefill:?}, {decode:?}: {side:?}");
        }
    }
}

/// Admission's own counts cover only `Untold` sides, each in its own pool at dispatch.
#[test]
fn the_admissions_own_count_takes_a_kept_side_at_its_dispatch() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    let lines = serde_json::json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
    });
    let written = serde_json::json!({
        "load_limits": lines,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    let named = serde_json::from_value(serde_json::json!("batch"));
    document.bindings[0].admission = Some(named.expect("an admission's name"));
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let catalog = StageRegistry::builtin();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
    let engine = spec.engine();
    let admitted = engine.admitted().expect("an admission that is on");
    let own = || {
        let row = |id: u64| Candidate {
            id: WorkerId(id),
            ..Default::default()
        };
        [
            admitted.untold_sent(0, &row(1)),
            admitted.untold_sent(1, &row(101)),
        ]
    };
    let kept = |word: Option<RulePlaced>| u32::from(word == Some(RulePlaced::Untold));
    let words = [None, Some(RulePlaced::Told), Some(RulePlaced::Untold)];
    for (prefill, decode) in words.into_iter().flat_map(|p| words.map(|d| (p, d))) {
        let decision = placed(prefill, decode);
        let before = own();
        let issued = issue(engine, &facts(), &decision, LeaseId(9), false);
        let (lease, session) = issued.expect("a pair's lease");
        assert_eq!(own(), before, "{prefill:?}, {decode:?}: the issue");
        let taken = first_target(&decision);
        let held = HeldDecision {
            decision: &decision,
            lease: &lease,
            index: 0,
            target: &taken,
            decode: HeldDecode {
                session,
                tokens: lease.tokens,
                chars: lease.chars,
                bytes: lease.bytes,
                chosen: false,
            },
        };
        tell(engine, &held, dispatched(Side::Prefill, 0));
        let stepped = [before[0] + kept(prefill), before[1]];
        assert_eq!(own(), stepped, "{prefill:?}, {decode:?}: the prefill");
        tell(engine, &held, dispatched(Side::Decode, 0));
        let stepped = [stepped[0], stepped[1] + kept(decode)];
        assert_eq!(own(), stepped, "{prefill:?}, {decode:?}: the decode");
    }
}

/// The host reports a switch at dispatch. The first decode stays counted until its worker reports.
#[test]
fn a_decode_sent_to_another_target_is_counted_at_its_dispatch() {
    let document = PolicySpec::pair_presets("least_load", "least_load");
    let document = document.expect("the pair presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = spec.engine();
    let sends = |worker: u64| -> Vec<u32> {
        let row = Candidate {
            id: WorkerId(worker),
            ..Default::default()
        };
        let facts = RequestFacts::default();
        let counts = engine.sent_credits.iter();
        counts
            .map(|count| count.read(&facts, &row).requests)
            .collect()
    };
    let one = vec![1; engine.sent_credits.len().max(1)];
    let decision = placed(None, None);
    let issued = issue(engine, &facts(), &decision, LeaseId(9), false);
    let (lease, session) = issued.expect("a pair's lease");
    assert_eq!(sends(101), one, "the issue");
    assert!(!sends(102).contains(&1), "the alternate at the issue");
    let taken = target_at(&decision, 1);
    let held = HeldDecision {
        decision: &decision,
        lease: &lease,
        index: 1,
        target: &taken,
        decode: HeldDecode {
            session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    tell(engine, &held, dispatched(Side::Decode, 1));
    assert_eq!(sends(102), one, "the decode's dispatch");
    assert_eq!(sends(101), one, "until its worker's next report");
}

/// Uncached credit deducts the held share of lease tokens only for prefill. Decodes do no prefill.
#[test]
fn a_pairs_prefill_send_counts_what_is_left_to_prefill_and_its_decode_send_whole() {
    use crate::{
        document::spec::{ScoreSpec, ScoreStage},
        engine::decision::{Overlap, OverlapSource},
    };
    const PROMPT: u32 = 4_096;
    let document = PolicySpec::pair_presets("cache_aware", "least_load");
    let mut document = document.expect("the pair presets");
    let prefill = document.profiles.get_mut("prefill");
    for stage in &mut prefill.expect("the prefill profile").score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            let spill = prefix.spill.get_or_insert_with(Default::default);
            spill.uncached_credit = Some(true);
        }
    }
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = spec.engine();
    let mut decision = placed(None, None);
    let Decision::Pick(pick) = &mut decision else {
        panic!("the pair's pick");
    };
    pick.targets.state(Overlap {
        blocks: 128,
        of: 256,
        source: OverlapSource::Index,
        margin_held: false,
    });
    let stated = RequestFacts {
        prompt_tokens: PROMPT,
        ..facts()
    };
    let issued = issue(engine, &stated, &decision, LeaseId(9), false);
    let (lease, session) = issued.expect("a pair's lease");
    assert_eq!(lease.tokens, PROMPT);
    let taken = first_target(&decision);
    let held = HeldDecision {
        decision: &decision,
        lease: &lease,
        index: 0,
        target: &taken,
        decode: HeldDecode {
            session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    tell(engine, &held, dispatched(Side::Prefill, 0));
    tell(engine, &held, dispatched(Side::Decode, 0));
    // The decode profile omits the credit and counts both sends in full. Sort that count last.
    let counted = |worker: u64| {
        let row = Candidate {
            id: WorkerId(worker),
            ..Default::default()
        };
        let facts = RequestFacts::default();
        let counts = engine.sent_credits.iter();
        let mut read: Vec<(bool, u64)> = counts
            .map(|count| (!count.credits_remainder(), count.read(&facts, &row).tokens))
            .collect();
        read.sort_unstable();
        read
    };
    let (half, whole) = (u64::from(PROMPT / 2), u64::from(PROMPT));
    assert_eq!(counted(1), [(false, half), (true, whole)], "the prefill");
    assert_eq!(counted(101), [(false, whole), (true, whole)], "the decode");
}
