//! Which worker a weighed profile takes where its filters leave none: the
//! overload tier asks its own scorers, the liveness tier the count in flight.

use super::*;

/// A profile behind the overload veto that scores by `score` and picks `best`.
fn scored_by(score: &str) -> Engine {
    let spec: PolicySpec = serde_yaml::from_str(&format!(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  weighed:
    filter: [healthy, not-overloaded]
    score: {score}
    pick: best
bindings:
  - {{ match: {{model: "*"}}, profile: weighed }}"#
    ))
    .expect("a profile with scorers");
    spec.validate().expect("the profile builds")
}

/// `least-requests` and `fewest-sessions` at the weights given.
fn weighed(requests: u8, sessions: u8) -> Engine {
    scored_by(&format!(
        "[{{least-requests: {{weight: {requests}}}}}, {{fewest-sessions: {{weight: {sessions}}}}}]"
    ))
}

fn holding(row: Candidate, sessions: u16) -> Candidate {
    Candidate {
        active_sessions: sessions,
        ..row
    }
}

/// Worker 0 leads on requests, worker 1 on sessions, and worker 2 sits at
/// 0.6 on both: it wins only where neither weight reaches 1.5 times the
/// other, as at equal weights. At 3:2 it ties worker 0 and the seed draws.
fn three(row: fn(u32, u32) -> Candidate) -> [Candidate; 3] {
    [
        holding(row(0, 0), 10),
        holding(row(1, 10), 0),
        holding(row(2, 4), 4),
    ]
}

/// The weighted average picks alike over workers all over their thresholds
/// and over workers under them.
#[test]
fn weights_pick_alike_whether_or_not_every_worker_is_over_its_thresholds() {
    for (pool, lifted) in [
        (three(over), LiftedVeto::Overload),
        (three(free), LiftedVeto::None),
    ] {
        for ((requests, sessions), first) in [((3, 1), 0), ((1, 3), 1), ((1, 1), 2), ((4, 3), 2)] {
            for seed in 1..=4 {
                let decision = decide(&weighed(requests, sessions), &facts(seed), &pool);
                let case = format!("weights {requests}:{sessions}, {lifted:?}, seed {seed}");
                assert_eq!(order(&decision)[0], first, "{case}");
                let pick = decision.pick().expect("a pick");
                assert_eq!(pick.trace.lifted, lifted, "{case}");
            }
        }
    }
}

/// Over workers all over their thresholds the profile's own scorer chooses,
/// not the count in flight.
#[test]
fn the_overload_tier_takes_the_profiles_score_over_the_count_in_flight() {
    let engine = scored_by("[fewest-sessions]");
    let pool = [holding(over(0, 3), 0), holding(over(1, 1), 9)];
    for seed in 1..=4 {
        let decision = decide(&engine, &facts(seed), &pool);
        assert_eq!(order(&decision), vec![0, 1], "seed {seed}");
        let pick = decision.pick().expect("a pick");
        assert_eq!(pick.trace.lifted, LiftedVeto::Overload, "seed {seed}");
    }
}

/// Over workers all doubted the fewest in flight lead, whatever the
/// profile's own scorer favors.
#[test]
fn the_liveness_tier_takes_the_count_in_flight_over_the_profiles_score() {
    let engine = scored_by("[fewest-sessions]");
    let pool = [holding(doubted(0, 3), 0), holding(doubted(1, 1), 9)];
    for seed in 1..=4 {
        let decision = decide(&engine, &facts(seed), &pool);
        assert_eq!(order(&decision), vec![1, 0], "seed {seed}");
        let pick = decision.pick().expect("a pick");
        assert_eq!(pick.trace.lifted, LiftedVeto::Liveness, "seed {seed}");
    }
}
