use smg_grand_central::{
    document::PolicySpec,
    engine::{Constraints, Phase, RequestFacts, Scratch},
    stages::Lifecycle,
    tracking::{Lease, Side},
};

use super::{allocations_during, fleet, pool};

#[test]
fn warmed_bucket_cut_over_more_distinct_classes_allocates_nothing_during_score() {
    let profile = serde_yaml::from_str(
        "filter: [healthy]\nscore: [{bucket: {abs_threshold: 4294967295, rel_threshold: 1.5, adjust_interval_s: 1}}]\npick: best",
    )
    .expect("bucket profile");
    let engine = PolicySpec::new([("m".to_string(), profile)].into())
        .validate()
        .expect("bucket profile validates");

    let mut view = fleet(4);
    for row in &mut view {
        row.health.healthy = true;
    }
    let pf = pool(4);
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    let req = |tokens: u32, now_micros: u64| {
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.phase = Phase::Prefill;
        facts.prompt_tokens = tokens;
        facts.now_micros = now_micros;
        facts
    };

    // Initial decision lists all 4 workers and sets next_cut_micros = 2s.
    let seed = engine.decide(&req(1, 1_000_000), &pf, &view, &cx, &mut scratch);
    let target = seed.pick().expect("seed routes").targets.as_slice()[0].id;
    let book = |tokens: u32, issued_micros: u64| {
        let mut lease = Lease::default();
        lease.side = Side::Prefill;
        lease.booked = target;
        lease.tokens = tokens;
        lease.issued_micros = issued_micros;
        engine.on_decision_issued(&lease, &seed);
    };

    // Warm with 64 identical 1-token bookings and trigger a due cut at t = 2s.
    for _ in 0..64 {
        book(1, 1_000_000);
    }
    engine
        .decide(&req(1, 2_000_000), &pf, &view, &cx, &mut scratch)
        .pick()
        .expect("warm cut routes");

    // Replace the 64-booking window at t = 10s with 64 distinct sizes 1..=64 (same window length).
    for tokens in 1..=64u32 {
        book(tokens, 10_000_000);
    }

    let (cut_decision, allocs) =
        allocations_during(|| engine.decide(&req(64, 10_000_000), &pf, &view, &cx, &mut scratch));
    let owner_64 = cut_decision
        .pick()
        .expect("64-class cut routes")
        .targets
        .as_slice()[0]
        .id;
    assert_eq!(
        allocs, 0,
        "warmed Bucket::score cut over 64 distinct classes must not allocate"
    );

    let owner_1 = engine
        .decide(&req(1, 10_000_000), &pf, &view, &cx, &mut scratch)
        .pick()
        .expect("size 1 routes")
        .targets
        .as_slice()[0]
        .id;
    assert_ne!(
        owner_1, owner_64,
        "64-class cut must split sizes 1 and 64 across distinct workers"
    );
}
