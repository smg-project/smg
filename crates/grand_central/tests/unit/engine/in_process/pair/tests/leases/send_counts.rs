//! What a count of sends takes of a pair's side: a side by its own word,
//! a kept side at its dispatch in the admissions' own count, a decode sent
//! to another target at its dispatch, and a prefill send at what is left
//! to prefill beside its decode send whole.

use super::*;

/// A pair's pick of one prefill (worker 1) with two decodes (workers
/// 101 and 102), as the forming makes it of its two sides' lists: each
/// side placed by its stages (`None`), or by the sessions rule alone
/// under the rule's word.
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

/// A count of sends takes a side by the side's own word: the prefill at
/// its dispatch, and the decode where the pair's issue is told. It takes
/// a side the stages placed, and one the rule placed and tells its
/// profile of, whatever the other side states. It takes no side the rule
/// keeps from the profile. The dispatch of a decode counted at its issue
/// moves no count. At a dispatch the counts are read as the engine prints
/// them, and no lease here states a session, so the session table stands.
///
/// A gateway's policy counts a request it placed, and none its sticky
/// map placed (`model_gateway/src/policies/registry.rs:794-797`).
#[test]
fn a_count_of_sends_takes_a_side_by_the_sides_own_word() {
    let document = PolicySpec::pair_presets("least_load", "least_load");
    let document = document.expect("the pair presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = spec.engine();
    let counts = || format!("{engine:?}");
    // The sends each count holds of the first decode, worker 101.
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
            // The decode's send was counted at its issue.
            let told = side == Side::Prefill && kept != Some(RulePlaced::Untold);
            assert_eq!(counted, told, "{prefill:?}, {decode:?}: {side:?}");
        }
    }
}

/// Under a document that turns an admission on beside a sessions rule that
/// keeps its picks from the profile, the admissions' own count takes a
/// side by the side's own word, where no count of sends takes it: a side
/// the rule keeps, at its dispatch, the prefill in the prefills' count and
/// the decode in the decodes'. No issue counts a kept decode. A side the
/// stages hear of moves neither count of the admissions' own.
#[test]
fn the_admissions_own_count_takes_a_kept_side_at_its_dispatch() {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    let lines = serde_json::json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 8 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 8 },
    ]);
    let written = serde_json::json!({
        "load_limits": lines,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    let named = serde_json::from_value(serde_json::json!("batch"));
    document.bindings[0].admission = Some(named.expect("an admission's name"));
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.bindings[0].sessions = Some(rule.expect("a sessions rule"));
    let catalog = StageRegistry::builtin().stating_priorities();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
    let engine = spec.engine();
    let admitted = engine.admitted().expect("an admission that is on");
    // The sends the admissions' own counts hold of the prefill, worker 1,
    // and of the first decode, worker 101.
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

/// A host that sends its decode to another target than the pick's first
/// says so at the decode's dispatch, and the counts take that decode
/// there. The first target's decode was counted at the pair's issue, and
/// stays counted until its worker's next report.
#[test]
fn a_decode_sent_to_another_target_is_counted_at_its_dispatch() {
    let document = PolicySpec::pair_presets("least_load", "least_load");
    let document = document.expect("the pair presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let engine = spec.engine();
    // The sends each count holds of a decode worker.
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

/// Under a prefill profile that writes the uncached credit, a count of
/// sends takes a pair's prefill dispatch at what its worker has left to
/// prefill: the tokens the lease states less the share of them the
/// pair's decision says the worker holds. It takes the pair's decode
/// whole where the pair's issue is told, as a decode worker prefills
/// nothing, and once: the decode's dispatch adds nothing. The decode
/// profile writes no such word, so its count is another one, and it
/// takes both sends whole.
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
    // The pair's decision states that its prefill holds half the prompt.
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
    // The tokens each count reads of a worker: the count that credits a
    // remainder first, then the count that counts every send whole.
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
