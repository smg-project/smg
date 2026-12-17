//! Fleet routing through the controller, from registration to engine failures.

use std::{
    collections::{HashMap, HashSet},
    io::Write,
    sync::mpsc,
    time::Instant,
};

use prost::Message as _;
use smg_grand_central::{
    document::{BindingSpec, PolicySpec, ProfileNames, SpecError},
    engine::{Role, WireModes},
    policies::{bucket, power_of_two::PowerOfTwoMetric},
    service::{
        client::{self, blocking, Answer, Client},
        controller::PROTOCOL_VERSION,
        proto::{
            self, completed::Class, decision::Outcome, identity::Form, principal, released,
            DecideRequest, Decision, Dispatched, Identity, OverloadThresholds, Released,
            ShedReason, Side,
        },
    },
    store::WorkerStatus,
};
use tokio::sync::oneshot;
use tonic::Code;

use crate::{
    ask,
    engines::cpu_seconds,
    fleet::{within, DialEnd, Harness, DIAL_TIMEOUT, GATEWAY, POLL_INTERVAL, PROBE_INTERVAL, ROOM},
    for_model, given_up, kept, keyed, monitored,
    net::vm_rss_kib,
    nth, picked, print_of, row_of, session_of, Picked, ASKS, CASE, COUNTED, FLEET, HELD, MODEL,
    SIZED,
};

/// The controller omits the load snapshot if any stage keeps reports. The resident scorer
/// gets it here, so the gate on the spare engine check is stale.
const READS_KEPT_LOADS: bool = false;

/// Reapplying `manual` preserves pins, so this gate is stale. Reusing a seed can repeat
/// a row without a pin. An independent draw would match one time in six.
const KEEPS_PINS_ACROSS_AN_APPLY: bool = false;

/// Maximum encoded `DecideRequest` size in bytes.
const FRAME: usize = 64 * 1024;

/// With six equal ring shares, 256 keys miss a given row less than once in 10^20 runs.
const KEYS: usize = 256;

/// Default tokens per block when the spec omits the block size.
const BLOCK: u32 = 16;

/// A routing key wins. Otherwise hash through the last whole block within 256 tokens.
const HEAD: u32 = 256 / BLOCK;

/// The custom view's 64-token boundary, in blocks.
const STEM: u32 = 64 / BLOCK;

/// With no other bookings on six rows, the next request brings the mean to 14/6.
/// The head's 13 leases exceed that mean by more than the absolute margin of ten.
const LOADED: u64 = 13;

/// Pool rows omit the overload verdict. Infer a veto if the engine misses `rows`
/// consecutive picks, enough for a full round-robin turn over the original pool.
async fn left_out(
    harness: &mut Harness,
    run: &str,
    rows: usize,
    engine: usize,
) -> Result<(), String> {
    let bound = POLL_INTERVAL + ROOM;
    let asked = Instant::now();
    let mut spared = 0;
    for n in 0u64.. {
        if spared == rows {
            return Ok(());
        }
        if asked.elapsed() > bound {
            break;
        }
        let pick = picked(harness, nth(run, n)).await?;
        spared = if pick.engine == engine { 0 } else { spared + 1 };
    }
    Err(format!(
        "a rotation leaves a vetoed engine out for a turn: not within {bound:?}"
    ))
}

/// Without a per-request override, a round-robin pick shows the veto has lifted.
async fn named_again(harness: &mut Harness, run: &str, engine: usize) -> Result<(), String> {
    let bound = POLL_INTERVAL + ROOM;
    let asked = Instant::now();
    for n in 0u64.. {
        if picked(harness, nth(run, n)).await?.engine == engine {
            return Ok(());
        }
        if asked.elapsed() > bound {
            break;
        }
    }
    Err(format!(
        "a rotation names an engine whose veto ended: not within {bound:?}"
    ))
}

/// For a keyed request, return the first target's ID and the released lease's session key.
async fn sessioned(harness: &mut Harness, ask: DecideRequest) -> Result<(u64, u64), String> {
    let before = harness.leases(GATEWAY);
    let answer = harness.client().decide(ask).await;
    let Ok(Answer::Decision(
        Decision {
            leases,
            outcome: Some(Outcome::Pick(pick)),
            ..
        },
        _,
    )) = &answer
    else {
        return Err(format!("no pick: {answer:?}"));
    };
    let ([lease], Some(target)) = (leases.as_slice(), pick.targets.first()) else {
        return Err(format!(
            "a keyed pick carries one lease and a target: {answer:?}"
        ));
    };
    let read = (target.id, lease.session_key);
    given_up(harness, &[lease.id], before).await?;
    Ok(read)
}

/// Each run is (block count, text). Hash through each block so these prompts share
/// hashes only along their common prefix.
fn prompted(mut ask: DecideRequest, runs: &[(u32, u64)]) -> DecideRequest {
    if let Some(facts) = &mut ask.facts {
        let mut through = 0u64;
        for &(blocks, text) in runs {
            for _ in 0..blocks {
                through = (through ^ text)
                    .wrapping_mul(0x0100_0000_01b3)
                    .rotate_left(29)
                    | 1;
                facts.block_hashes.push(through);
            }
        }
    }
    ask
}

fn sized(mut ask: DecideRequest, tokens: u32) -> DecideRequest {
    if let Some(facts) = &mut ask.facts {
        SIZED.clone_into(&mut facts.model);
        facts.phase = proto::Phase::Prefill.into();
        facts.prompt_tokens = tokens;
    }
    ask
}

/// Only size decides here. The window outlasts the case and bookings stay below the threshold.
fn by_size() -> Result<PolicySpec, SpecError> {
    let mut document = PolicySpec::preset("bucket")?;
    for profile in document.profiles.values_mut() {
        let mut sizes = smg_grand_central::document::BucketParams::default();
        sizes.abs_threshold = Some(u32::MAX);
        sizes.adjust_interval_s = Some(3_600);
        profile.score = vec![smg_grand_central::document::ScoreStage::Bucket(sizes).into()];
    }
    Ok(document)
}

/// `preset` with each profile's count of sends holding a send one millisecond. The case gives up
/// each pick unsent, and a controller counts a single from its issue to its worker's next report,
/// a second away: under the limit a pick reads fewer such sends than the busy engine holds.
fn forgetting(preset: &str) -> Result<PolicySpec, SpecError> {
    let mut document = PolicySpec::preset(preset)?;
    for profile in document.profiles.values_mut() {
        profile.sent_ttl_ms = Some(1);
    }
    Ok(document)
}

/// Price each request for COUNTED at the held prompt's length in tokens.
fn by_model() -> Result<PolicySpec, SpecError> {
    let mut document = PolicySpec::preset("round_robin")?;
    let metric = PowerOfTwoMetric::ResidentTokens { request_tokens: 64 };
    let resident = PolicySpec::power_of_two(metric)?;
    for (name, profile) in resident.profiles {
        // First match wins, so COUNTED must precede the round-robin fallback.
        let mut binding = BindingSpec::default();
        COUNTED.clone_into(&mut binding.matcher.model);
        binding.profile = Some(ProfileNames::One(name.clone()));
        document.bindings.insert(0, binding);
        document.profiles.insert(name, profile);
    }
    Ok(document)
}

/// Supply token boundaries in ascending order.
fn bounded_at(tokens: &[u32]) -> Result<PolicySpec, SpecError> {
    let mut document = PolicySpec::preset("prefix_hash")?;
    document.view.boundaries = tokens.to_vec();
    Ok(document)
}

/// Targets are best first. The caller must dispatch on a target and give up the shared lease.
async fn offered(harness: &mut Harness, ask: DecideRequest) -> Result<(Vec<Picked>, u64), String> {
    let answer = harness.client().decide(ask).await;
    let Ok(Answer::Decision(
        Decision {
            leases,
            outcome: Some(Outcome::Pick(pick)),
            ..
        },
        _,
    )) = &answer
    else {
        return Err(format!("no pick: {answer:?}"));
    };
    let [lease] = leases.as_slice() else {
        return Err(format!("a pick to dispatch carries one lease: {leases:?}"));
    };
    let mut rows = Vec::with_capacity(pick.targets.len());
    for target in &pick.targets {
        rows.push(row_of(harness, target.id, target.dp_rank)?);
    }
    Ok((rows, lease.id))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_fleet_registers_its_loads_follow_and_a_dead_engine_leaves_the_healthy_set() {
    let case = async {
        let started = Instant::now();
        let cpu = cpu_seconds();
        let mut harness = Harness::start().await.expect("the harness starts");

        // The client identifies itself on each call by the name it gave at hello.
        let welcome = harness.welcome();
        assert_eq!(welcome.protocol, PROTOCOL_VERSION, "{welcome:?}");
        assert_eq!(welcome.controller_id, "fleet-controller");
        let told = welcome
            .principal
            .as_ref()
            .expect("a welcome names its session's principal");
        assert_eq!(
            (told.subject.as_str(), told.scope(), told.method()),
            (
                "fleet-gateway",
                principal::Scope::Gateway,
                principal::Method::AsTold
            ),
            "{told:?}"
        );
        assert!(
            welcome.grace_period_ms > 0 && welcome.leader_poll_ms > 0,
            "a welcome names its periods: {welcome:?}"
        );
        assert!(
            harness.term_floor() >= 1,
            "the client's floor stands at an answered term before it asks again"
        );

        let leader = harness.leader().await.expect("the leader call");
        assert!(leader.is_leader, "a lone controller leads: {leader:?}");
        assert_eq!(leader.controller_id, "fleet-controller");
        assert!(
            leader.term >= 1,
            "a leader answers under a term: {leader:?}"
        );
        assert_eq!(
            harness.term_floor(),
            leader.term,
            "the client's floor is the leader's term"
        );

        // A probe must mark a rank ready before the monitor samples its load here.
        let engines = harness.register(&FLEET).await.expect("the fleet registers");
        let (busy, dead) = (engines[1], engines[4]);
        let (laden, spare) = (engines[5], engines[6]);
        let ranks: usize = FLEET
            .iter()
            .filter(|shape| shape.model == MODEL)
            .map(|shape| usize::from(shape.ranks))
            .sum();
        let pool = harness.pool(MODEL, Role::Single).expect("the pool");
        assert_eq!(pool.len(), ranks, "every rank is a row: {pool:?}");

        harness.feed();
        let ready = within(
            "every rank is healthy and holds a load report",
            PROBE_INTERVAL + POLL_INTERVAL + ROOM,
            || {
                harness
                    .pool(MODEL, Role::Single)
                    .is_ok_and(|pool| pool.iter().all(|row| row.healthy && row.load.is_some()))
            },
        )
        .await
        .expect("the fleet turns ready");
        let pool = harness.pool(MODEL, Role::Single).expect("the pool");
        assert_eq!(pool.len(), ranks, "{pool:?}");
        for row in &pool {
            let load = row.load.expect("a polled row");
            assert!(
                load.max_running > 0,
                "an engine reports its admission window: {row:?}"
            );
            assert_eq!(
                (load.running, load.queued),
                (0, 0),
                "an idle fleet: {row:?}"
            );
        }
        let mut two: Vec<u16> = pool
            .iter()
            .filter(|row| row.engine == dead)
            .map(|row| row.rank)
            .collect();
        two.sort_unstable();
        assert_eq!(two, [0, 1], "each rank of one engine is a row of its own");

        // The harness applies the spec in process. Decisions go over the gateway's stream.
        harness
            .apply("random")
            .expect("a preset of this build applies");
        picked(&mut harness, ask(b"first"))
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert!(
            harness.term_floor() >= leader.term,
            "an answer's term never lowers the floor"
        );
        // The client enforces the same 256-byte request ID limit as the controller.
        picked(&mut harness, ask(&[7; 256]))
            .await
            .expect("a pick answers an ask over a ready fleet");
        // For oversized frames the client cuts whole hashes from the tail, eight bytes each.
        let mut long = ask(b"long");
        let facts = long.facts.as_mut().expect("the ask states facts");
        facts.block_hashes = (0u64..).take(8_300).collect();
        let over = long.encoded_len() - FRAME;
        picked(&mut harness, long)
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_eq!(
            harness.client().hashes_cut(),
            over.div_ceil(8),
            "{over} bytes over"
        );
        // An invalid phase ends the decision stream. The next request opens a new one.
        let mut wrong = ask(b"wrong");
        wrong.facts.as_mut().expect("the ask states facts").phase = 99;
        let refused = harness.client().decide(wrong).await;
        assert!(
            matches!(&refused, Err(client::Error::Status(status))
                if status.code() == Code::InvalidArgument
                    && status.message().contains("facts.phase")),
            "{refused:?}"
        );
        picked(&mut harness, ask(b"after"))
            .await
            .expect("a pick answers an ask over a ready fleet");

        harness
            .hold(busy, HELD as usize)
            .await
            .expect("the held requests");
        harness
            .hold(laden, HELD as usize)
            .await
            .expect("the held requests");
        let followed = within(
            "the busy engine's row reads its held requests",
            POLL_INTERVAL + POLL_INTERVAL + ROOM,
            || {
                harness.pool(MODEL, Role::Single).is_ok_and(|pool| {
                    pool.iter().any(|row| {
                        row.engine == busy && row.load.is_some_and(|load| load.running == HELD)
                    })
                })
            },
        )
        .await
        .expect("the loads follow");
        let pool = harness.pool(MODEL, Role::Single).expect("the pool");
        for row in pool.iter().filter(|row| row.engine != busy) {
            assert_eq!(
                row.load.map(|load| load.running),
                Some(0),
                "only the busy engine runs requests: {row:?}"
            );
        }

        // Both rows must count resident tokens, even at zero. If only one does, the scorer
        // uses it to price the other row.
        within(
            "the counted pool's rows read their engines' resident tokens",
            POLL_INTERVAL + POLL_INTERVAL + ROOM,
            || {
                harness.pool(COUNTED, Role::Single).is_ok_and(|pool| {
                    pool.len() == 2
                        && pool.iter().all(|row| {
                            row.healthy
                                && row.load.is_some_and(|load| {
                                    load.resident_counted
                                        && (load.resident_tokens > 0) == (row.engine == laden)
                                })
                        })
                })
            },
        )
        .await
        .expect("the resident tokens follow");

        // Pools and decisions read the monitor's snapshots. Engines can report at different times.
        let told = Instant::now();
        monitored(&harness, &engines, told)
            .await
            .expect("the monitor's reports follow");

        harness
            .apply_document(forgetting("least_load").expect("a preset of this build"))
            .expect("the preset applies");
        for n in 0..ASKS {
            let pick = picked(&mut harness, nth("load", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(
                pick.engine, busy,
                "a load-led pick leaves the engine that holds requests: {pick:?}"
            );
        }

        // The picker draws two of five engines. With load ignored, 64 independent uniform
        // picks would all miss the busy engine with probability (4/5)^64, under one in a million.
        harness
            .apply_document(forgetting("power_of_two").expect("a preset of this build"))
            .expect("the preset applies");
        for n in 0..ASKS {
            let pick = picked(&mut harness, nth("two", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(
                pick.engine, busy,
                "of two draws the better load is taken: {pick:?}"
            );
        }

        // Passthrough takes the first surviving row in the host's registration order.
        harness
            .apply("passthrough")
            .expect("a preset of this build applies");
        let registered: [(usize, u16); 2] = [(engines[0], 0), (engines[1], 0)];
        let first = picked(&mut harness, nth("through", 0))
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_eq!(
            (first.engine, first.rank),
            registered[0],
            "a passthrough pick is the first row the host registered: {first:?}"
        );
        for n in 1..8 {
            let again = picked(&mut harness, nth("through", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                again, first,
                "a passthrough pick is one row whatever its seed"
            );
        }
        let mut retry = nth("through", 8);
        let facts = retry.facts.as_mut().expect("the ask states facts");
        facts.tried = vec![first.id];
        facts.attempt = 1;
        let next = picked(&mut harness, retry)
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_eq!(
            (next.engine, next.rank),
            registered[1],
            "past its tried first row a passthrough pick is the second registered: {next:?}"
        );

        // One permille is the lowest positive KV threshold. A sample that includes the held
        // prompts triggers the veto. The gateway can lift it for an individual request.
        harness
            .apply("round_robin")
            .expect("a preset of this build applies");
        let mut least = OverloadThresholds::default();
        least.kv_usage_permille = Some(1);
        harness
            .patch_overload(busy, least)
            .await
            .expect("an operator's patch is taken");
        left_out(&mut harness, "spared", ranks, busy)
            .await
            .expect("an engine at its patched limit leaves the rotation");
        let mut vetoed = HashSet::new();
        for n in (0u64..).take(2 * ranks) {
            let pick = picked(&mut harness, nth("veto", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(pick.engine, busy, "an overloaded engine is no pick");
            vetoed.insert(pick);
        }
        assert_eq!(
            vetoed.len(),
            ranks - 1,
            "a rotation under the veto names every other row: {vetoed:?}"
        );
        let mut lifted = HashSet::new();
        for n in (0u64..).take(2 * ranks) {
            let mut ask = nth("lift", n);
            ask.constraints.get_or_insert_default().overload_lifted = true;
            let pick = picked(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            lifted.insert(pick);
        }
        assert_eq!(
            lifted.len(),
            ranks,
            "the gateway's lift of the veto keeps the overloaded row: {lifted:?}"
        );
        for n in (0u64..).take(ranks) {
            let pick = picked(&mut harness, nth("stood", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(
                pick.engine, busy,
                "the veto stood through both rotations: {pick:?}"
            );
        }
        harness
            .patch_overload(busy, OverloadThresholds::default())
            .await
            .expect("an operator's patch is taken");
        named_again(&mut harness, "regained", busy)
            .await
            .expect("the patch taken back, the engine is a pick again");

        // Round robin must visit every eligible row before repeating one here.
        harness
            .apply("round_robin")
            .expect("a preset of this build applies");
        let mut turns: HashMap<Picked, u32> = HashMap::new();
        for n in (0u64..).take(2 * ranks) {
            let pick = picked(&mut harness, nth("turn", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            *turns.entry(pick).or_default() += 1;
        }
        assert!(
            turns.len() == ranks && turns.values().all(|asks| *asks == 2),
            "two turns of a rotation name each row twice: {turns:?}"
        );

        // An exclusion models a failed connection. The soft `not-tried` filter skips that row
        // while another survives. A zero subset hint and an HTTP-only request each empty
        // this gRPC-only pool before any stage runs, so the shed names the constraint.
        let shunned = first;
        let mut others = HashSet::new();
        for n in (0u64..).take(4 * ranks) {
            let mut ask = nth("shun", n);
            ask.constraints.get_or_insert_default().excluded = vec![shunned.id];
            let pick = picked(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(pick, shunned, "a row the gateway excludes is no pick");
            others.insert(pick);
        }
        assert_eq!(
            others.len(),
            ranks - 1,
            "a rotation under an exclusion names every other row: {others:?}"
        );
        let mut hinted = nth("subset-hint", 0);
        hinted.constraints.get_or_insert_default().subset_hint = Some(0);
        let mut narrowed = nth("wires", 0);
        narrowed.constraints.get_or_insert_default().wire_modes = u32::from(WireModes::HTTP.bits());
        for (name, ask) in [("subset-hint", hinted), ("wires", narrowed)] {
            let answer = harness.client().decide(ask).await;
            assert!(
                matches!(&answer, Ok(Answer::Decision(Decision { outcome: Some(Outcome::Shed(shed)), .. }, _))
                    if shed.reason() == ShedReason::NoEndpoints && shed.emptied_by == name),
                "a constraint that leaves no row sheds under its own name, {name}: {answer:?}"
            );
        }
        let mut wired = nth("wired", 0);
        wired.constraints.get_or_insert_default().wire_modes = u32::from(WireModes::GRPC.bits());
        picked(&mut harness, wired)
            .await
            .expect("a pick answers a gateway that states the rows' wire");

        // LeastRequests counts outstanding leases. That gives the busy engine a turn even
        // though scoring by expected wait skips it here.
        let fewest = PolicySpec::power_of_two(PowerOfTwoMetric::LeastRequests)
            .expect("a form of this build's preset");
        harness
            .apply_document(fewest)
            .expect("a form of this build's preset applies");
        let mut booked = Vec::new();
        for n in (0u64..).take(2 * ranks) {
            let pick = kept(&mut harness, nth("fewest", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            booked.push(pick);
        }
        for round in booked.chunks(ranks) {
            let named: HashSet<Picked> = round.iter().map(|(row, _)| *row).collect();
            assert_eq!(
                named.len(),
                ranks,
                "a round by the fewest requests names each row once: {round:?}"
            );
        }
        assert_eq!(
            harness.leases(GATEWAY),
            booked.len(),
            "a kept lease stands on the store's file"
        );
        // Releasing just the busy engine's leases leaves it at zero and every other row at two.
        let (freed, booked): (Vec<_>, Vec<_>) =
            booked.into_iter().partition(|(row, _)| row.engine == busy);
        let freed: Vec<u64> = freed.into_iter().map(|(_, lease)| lease).collect();
        given_up(&mut harness, &freed, booked.len())
            .await
            .expect("the leases given up leave the file");
        for n in 0..2 {
            let pick = picked(&mut harness, nth("freed", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                pick.engine, busy,
                "the row with the fewest requests in flight is taken: {pick:?}"
            );
        }

        // A tried rank rules out its siblings here. If both unlisted rows survive, the busy
        // row wins on leases, zero to two. Expected wait only breaks ties.
        let (other, _) = booked.first().copied().expect("a kept lease");
        let mut tried: Vec<u64> = booked
            .iter()
            .map(|(row, _)| row.id)
            .filter(|id| *id != other.id)
            .collect();
        tried.sort_unstable();
        tried.dedup();
        let requests = PolicySpec::power_of_two(PowerOfTwoMetric::Requests)
            .expect("a form of this build's preset");
        harness
            .apply_document(requests)
            .expect("a form of this build's preset applies");
        for n in 0..8 {
            let mut retry = nth("requests", n);
            let facts = retry.facts.as_mut().expect("the ask states facts");
            facts.tried.clone_from(&tried);
            facts.attempt = 1;
            let pick = picked(&mut harness, retry)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                pick.engine, busy,
                "of two draws the one with fewer requests in flight is taken: {pick:?}"
            );
        }

        // Without in-flight counts, a keyless prefix pick would hit the busy row one time in six.
        harness
            .apply("prefix_hash")
            .expect("a preset of this build applies");
        for n in 0..8 {
            let pick = picked(&mut harness, nth("keyless", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                pick.engine, busy,
                "a request with no key goes where the fewest requests are in flight: {pick:?}"
            );
        }
        let rest: Vec<u64> = booked.into_iter().map(|(_, lease)| lease).collect();
        given_up(&mut harness, &rest, 0)
            .await
            .expect("the leases given up leave the file");

        // Manual placement draws a new key's first row at random.
        harness
            .apply("manual")
            .expect("a preset of this build applies");
        let stays = picked(&mut harness, keyed(nth("stay", 0), 1))
            .await
            .expect("a pick answers an ask over a ready fleet");
        for n in 1..8 {
            let again = picked(&mut harness, keyed(nth("stay", n), 1))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                again, stays,
                "a session key stays on the worker of its first decision"
            );
        }
        let mut homes = HashSet::new();
        for key in 2..=ASKS {
            let pick = picked(&mut harness, keyed(nth("homes", key), key))
                .await
                .expect("a pick answers an ask over a ready fleet");
            homes.insert(pick);
        }
        assert!(
            homes.len() > 1,
            "{} session keys do not share one worker: {homes:?}",
            ASKS - 1
        );

        // The key initially claims the first target. The store notifies the engine of dispatch
        // and reads the lease under the same lease file lock. Once dispatch is visible, the
        // next decision must see the key move to the target actually used.
        let sticky = ASKS + 1;
        let (offer, sent_lease) = offered(&mut harness, keyed(nth("sent", 0), sticky))
            .await
            .expect("a pick answers an ask over a ready fleet");
        let sent = offer
            .get(1)
            .copied()
            .expect("a key's first placement offers a second target");
        harness
            .dispatch_at(sent_lease, 1)
            .await
            .expect("the store reads the lease dispatched");
        for n in 1..8 {
            let again = picked(&mut harness, keyed(nth("sent", n), sticky))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                again, sent,
                "a key first sent to its second target stays where it was sent"
            );
        }

        // Dispatch to the failover preserves the home row. Excluding it again reuses that failover.
        let away = |run: &str, n: u64| {
            let mut ask = keyed(nth(run, n), sticky);
            ask.constraints = Some({
                let mut constraints = proto::Constraints::default();
                constraints.excluded = vec![sent.id];
                constraints
            });
            ask
        };
        let (offer, away_lease) = offered(&mut harness, away("away", 0))
            .await
            .expect("a pick answers an ask over a ready fleet");
        let failover = offer.first().copied().expect("a pick names a target");
        assert_ne!(failover, sent, "a row the gateway excludes is no pick");
        harness
            .dispatch_at(away_lease, 0)
            .await
            .expect("the store reads the lease dispatched");
        let back = picked(&mut harness, keyed(nth("back", 0), sticky))
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_eq!(
            back, sent,
            "its own row routable again, a key is back on it"
        );
        for n in 1..8 {
            let again = picked(&mut harness, away("away", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                again, failover,
                "a key away from its row returns to its failover"
            );
        }
        given_up(&mut harness, &[sent_lease, away_lease], 0)
            .await
            .expect("the leases given up leave the file");

        let mut pinned = vec![(sticky, sent)];
        let mut held = Vec::new();
        for key in (2 * ASKS..).take(8) {
            let (offer, lease) = offered(&mut harness, keyed(nth("pinned", key), key))
                .await
                .expect("a pick answers an ask over a ready fleet");
            let row = offer.first().copied().expect("a pick names a target");
            harness
                .dispatch_at(lease, 0)
                .await
                .expect("the store reads the lease dispatched");
            pinned.push((key, row));
            held.push(lease);
        }
        given_up(&mut harness, &held, 0)
            .await
            .expect("the leases given up leave the file");
        harness
            .apply("manual")
            .expect("a preset of this build applies");
        for (key, row) in pinned {
            let again = picked(&mut harness, keyed(nth("anew", key), key))
                .await
                .expect("a pick answers an ask over a ready fleet");
            if KEEPS_PINS_ACROSS_AN_APPLY {
                assert_eq!(again, row, "a new generation asks a pinned key on its row");
            }
        }

        // Dispatch to a different target moves the lease count off the first target.
        let fewest = PolicySpec::power_of_two(PowerOfTwoMetric::LeastRequests)
            .expect("a form of this build's preset");
        harness
            .apply_document(fewest)
            .expect("a form of this build's preset applies");
        let (offer, moved) = offered(&mut harness, keyed(nth("moved", 0), sticky + 1))
            .await
            .expect("a pick answers an ask over a ready fleet");
        let claimed = offer.first().copied().expect("a pick names a target");
        let served = offer
            .get(1)
            .copied()
            .expect("a pick by the fewest requests offers a second target");
        harness
            .dispatch_at(moved, 1)
            .await
            .expect("the store reads the lease dispatched");
        let mut moved = vec![moved];
        let mut round = HashSet::new();
        for n in (1u64..).take(ranks - 1) {
            let (row, lease) = kept(&mut harness, nth("moved", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            moved.push(lease);
            round.insert(row);
        }
        assert!(
            round.len() == ranks - 1 && round.contains(&claimed) && !round.contains(&served),
            "a lease dispatched on its second target books that row and frees the first: \
             {claimed:?} then {served:?}, the round {round:?}"
        );
        given_up(&mut harness, &moved, 0)
            .await
            .expect("the leases given up leave the file");

        // Held requests keep producing KV batches. Keep the row where the listener and store
        // agree on sequence and block count. A second read may catch the next batch between
        // the two streams.
        let mut at_rest = None;
        let stored = within(
            "the busy engine's blocks reach its row's index",
            PROBE_INTERVAL + ROOM,
            || {
                at_rest = harness.heard(busy).first().copied().filter(|row| {
                    row.indexed > 0
                        && row.indexed == row.held
                        && row
                            .cursor
                            .is_some_and(|cursor| cursor.applied >= 1 && cursor.applied == row.last)
                });
                at_rest.is_some()
            },
        )
        .await
        .map_err(|bound| {
            format!(
                "{bound}; what refuses its stream: {:?}",
                harness.refused(busy)
            )
        })
        .expect("the KV events follow");
        let fed = at_rest.expect("the wait keeps the row it judged at rest");
        assert!(
            fed.last >= 1
                && fed.cursor.is_some_and(|cursor| {
                    cursor.applied >= fed.last && !cursor.replay_pending && !cursor.degraded
                }),
            "the cursor stands at what the stream delivered: {fed:?}"
        );
        assert!(
            fed.indexed >= 1 && fed.indexed == fed.held,
            "the index holds each block the engine's events left it holding: {fed:?}"
        );
        // A request with no blocks must ignore the preceding request's cache holders.
        let head = harness.head(busy);
        assert!(!head.is_empty(), "the busy engine holds a prompt's head");
        harness
            .apply("cache_aware")
            .expect("a preset of this build applies");
        for n in 0..8 {
            let mut ask = nth("holder", n);
            let facts = ask.facts.as_mut().expect("the ask states facts");
            facts.block_hashes.clone_from(&head);
            let pick = picked(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                pick.engine, busy,
                "a prompt goes to the engine that holds its blocks: {pick:?}"
            );
            let pick = picked(&mut harness, nth("unheld", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(
                pick.engine, busy,
                "a prompt that states no block is placed by the load: {pick:?}"
            );
        }
        for engine in engines.iter().filter(|engine| **engine != busy) {
            for idle in harness.heard(*engine) {
                assert!(
                    idle.last == 0 && idle.indexed == 0 && idle.held == 0,
                    "an engine that stored no block published none: engine {engine} {idle:?}"
                );
            }
        }
        assert_eq!(harness.gaps(), 0, "no stream named a gap");
        assert_eq!(
            harness.snapshot_chunks(),
            0,
            "an engine's own stream carries no snapshot chunk"
        );

        // Keyed ring picks keep their worker even under the veto, so they cannot reveal it.
        // The row's patch spans presets, letting round robin check the veto before and after.
        harness
            .apply("consistent_hashing")
            .expect("a preset of this build applies");
        let mut held = None;
        for key in (ASKS + 1..).take(KEYS) {
            let pick = picked(&mut harness, keyed(nth("held", key), key))
                .await
                .expect("a pick answers an ask over a ready fleet");
            if pick.engine == busy {
                held = Some((key, pick));
                break;
            }
        }
        let (key, row) = held.expect("of 256 routing keys one is the busy engine's");
        harness
            .patch_overload(busy, least)
            .await
            .expect("an operator's patch is taken");
        harness
            .apply("round_robin")
            .expect("a preset of this build applies");
        left_out(&mut harness, "ring-spared", ranks, busy)
            .await
            .expect("an engine at its patched limit leaves the rotation");
        harness
            .apply("consistent_hashing")
            .expect("a preset of this build applies");
        for n in 0..8 {
            let again = picked(&mut harness, keyed(nth("kept", n), key))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                again, row,
                "a session key keeps its ring worker over the veto"
            );
        }
        harness
            .apply("round_robin")
            .expect("a preset of this build applies");
        for n in (0u64..).take(ranks) {
            let pick = picked(&mut harness, nth("ring-stood", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(
                pick.engine, busy,
                "the veto stood through the key's asks: {pick:?}"
            );
        }
        harness
            .patch_overload(busy, OverloadThresholds::default())
            .await
            .expect("an operator's patch is taken");
        named_again(&mut harness, "ring-regained", busy)
            .await
            .expect("the patch taken back, the engine is a pick again");

        // With equal shares on this ring, all 64 keys land on one row less than once in 10^40 runs.
        harness
            .apply("consistent_hashing")
            .expect("a preset of this build applies");
        let owner = picked(&mut harness, keyed(nth("key", 0), 1))
            .await
            .expect("a pick answers an ask over a ready fleet");
        for n in 1..8 {
            let again = picked(&mut harness, keyed(nth("key", n), 1))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(again, owner, "one routing key returns to one worker");
        }
        let mut owners = HashSet::from([owner]);
        for n in 1..ASKS {
            let other = picked(&mut harness, keyed(nth("keys", n), n + 1))
                .await
                .expect("a pick answers an ask over a ready fleet");
            owners.insert(other);
        }
        assert!(
            owners.len() > 1,
            "{ASKS} routing keys do not share one worker: {owners:?}"
        );
        let mut retry = keyed(nth("retry", 0), 1);
        let facts = retry.facts.as_mut().expect("the ask states facts");
        facts.tried = vec![owner.id];
        facts.attempt = 1;
        let next = picked(&mut harness, retry)
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_ne!(next, owner, "a retry leaves the worker it names as tried");

        // For the two forms to name one session, the numeric key must match the plain key's
        // session value for this model and phase.
        assert_eq!(
            (
                print_of("conversation-7"),
                session_of("conversation-7", "model-a")
            ),
            (0xd449_9ecc_c740_2a12, 0x6e88_ff71_cc98_2a42),
            "this case's formulas give the contract's own example"
        );
        let value = session_of("conversation-7", MODEL);
        let mut plain = nth("plain", 0);
        let facts = plain.facts.as_mut().expect("the ask states facts");
        facts.session_key = Some({
            let mut identity = Identity::default();
            identity.form = Some(Form::Plain("conversation-7".to_owned()));
            identity
        });
        let (by_text, text_session) = sessioned(&mut harness, plain)
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_eq!(
            text_session, value,
            "a plain key's lease carries the session the contract's formula gives"
        );
        let (by_value, value_session) = sessioned(&mut harness, keyed(nth("value", 0), value))
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_eq!(
            value_session, value,
            "a key stated by its session's value carries that value on its lease"
        );
        assert_eq!(
            by_value, by_text,
            "a key returns to one worker in either form"
        );

        // Each data-parallel rank has its own ring positions based on its registration key.
        let apart: Vec<u64> = engines
            .iter()
            .filter(|engine| **engine != dead)
            .map(|engine| harness.worker(*engine).map(|id| id.0))
            .collect::<Result<_, _>>()
            .expect("every engine registered its first rank");
        let grouped = |run: &str, n: u64| {
            let mut ask = keyed(nth(run, n), n + 1);
            ask.constraints.get_or_insert_default().excluded = apart.clone();
            ask
        };
        let mut placed = Vec::new();
        for n in 0..ASKS {
            let row = picked(&mut harness, grouped("group", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                row.engine, dead,
                "with every other engine excluded a key names the group: {row:?}"
            );
            placed.push(row);
        }
        let shares: HashSet<u16> = placed.iter().map(|row| row.rank).collect();
        assert_eq!(
            shares.len(),
            2,
            "{ASKS} routing keys do not share one rank of a data-parallel group: {shares:?}"
        );
        for (n, row) in (0..ASKS).zip(&placed) {
            let again = picked(&mut harness, grouped("regroup", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                again, *row,
                "a routing key returns to its rank of a data-parallel group"
            );
        }

        harness
            .apply("prefix_hash")
            .expect("a preset of this build applies");
        let home = picked(&mut harness, prompted(nth("head", 0), &[(HEAD, 1)]))
            .await
            .expect("a pick answers an ask over a ready fleet");
        for n in 1..8 {
            let longer = prompted(nth("head", n), &[(HEAD, 1), (HEAD, ASKS + n)]);
            let again = picked(&mut harness, longer)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(again, home, "one head returns to one worker");
        }
        let mut homes = HashSet::from([home]);
        for n in 1..ASKS {
            let other = picked(&mut harness, prompted(nth("heads", n), &[(HEAD, n + 1)]))
                .await
                .expect("a pick answers an ask over a ready fleet");
            homes.insert(other);
        }
        assert!(
            homes.len() > 1,
            "{ASKS} heads do not share one worker: {homes:?}"
        );
        for n in 0..8 {
            let led = keyed(prompted(nth("led", n), &[(HEAD, n + 1)]), 1);
            let led = picked(&mut harness, led)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(led, owner, "a routing key leads the prefix");
        }
        // A retry that marks the head's owner tried walks to the next worker on the ring.
        let mut walked = HashSet::new();
        for n in 0..8 {
            let mut retry = prompted(nth("walk", n), &[(HEAD, 1), (HEAD, ASKS + n)]);
            let facts = retry.facts.as_mut().expect("the ask states facts");
            facts.tried = vec![home.id];
            facts.attempt = 1;
            let next = picked(&mut harness, retry)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(next, home, "a head's retry leaves the worker it tried");
            walked.insert(next);
        }
        assert_eq!(
            walked.len(),
            1,
            "past the worker it tried a head walks to one worker: {walked:?}"
        );
        // The ring skips an owner above the larger of the two load bounds. With no shorter
        // boundary to try here, the worker with the fewest requests in flight wins.
        let mut loaded = Vec::new();
        for n in 0..LOADED {
            let (row, lease) = kept(&mut harness, prompted(nth("load", n), &[(HEAD, 1)]))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                row, home,
                "inside its bounded load a head's worker keeps it"
            );
            loaded.push(lease);
        }
        let over = picked(&mut harness, prompted(nth("over", 0), &[(HEAD, 1)]))
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_ne!(
            over, home,
            "past its bounded load a head's worker is passed over"
        );
        given_up(&mut harness, &loaded, 0)
            .await
            .expect("the kept leases are given up");
        let back = picked(&mut harness, prompted(nth("back", 0), &[(HEAD, 1)]))
            .await
            .expect("a pick answers an ask over a ready fleet");
        assert_eq!(
            back, home,
            "its load given up, a head returns to its worker"
        );
        // Moving the boundary from head to stem gives these distinct prompts a common key.
        let mut apart = HashSet::new();
        for n in 0..ASKS {
            let ask = prompted(nth("stems", n), &[(STEM, 1), (HEAD - STEM, n + 2)]);
            let pick = picked(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            apart.insert(pick);
        }
        assert!(
            apart.len() > 1,
            "past one stem {ASKS} heads do not share one worker: {apart:?}"
        );
        let at_stem = bounded_at(&[STEM * BLOCK]).expect("a document of this build's preset");
        harness
            .apply_document(at_stem)
            .expect("a document whose view names a boundary applies");
        let mut together = HashSet::new();
        for n in 0..ASKS {
            let ask = prompted(nth("bounded", n), &[(STEM, 1), (HEAD - STEM, n + 2)]);
            let pick = picked(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            together.insert(pick);
        }
        assert_eq!(
            together.len(),
            1,
            "a boundary of the view keys a prompt at its stem: {together:?}"
        );
        // The ring tries the deepest boundary reached. If the head's owner exceeds the load
        // bound here, the ring tries the stem.
        let two =
            bounded_at(&[STEM * BLOCK, HEAD * BLOCK]).expect("a document of this build's preset");
        harness
            .apply_document(two)
            .expect("a document whose view names two boundaries applies");
        let stem = picked(&mut harness, prompted(nth("stem", 0), &[(STEM, 1)]))
            .await
            .expect("a pick answers an ask over a ready fleet");
        let mut found = None;
        for n in 0..ASKS {
            let ask = prompted(nth("grown", n), &[(STEM, 1), (HEAD - STEM, n + 2)]);
            let pick = picked(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            if pick != stem {
                found = Some((n, pick));
                break;
            }
        }
        let (grown, deep) =
            found.expect("of 64 prompts on one stem, another worker than the stem's holds one");
        let mut loaded = Vec::new();
        for n in 0..LOADED {
            let ask = prompted(nth("deep", n), &[(STEM, 1), (HEAD - STEM, grown + 2)]);
            let (row, lease) = kept(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                row, deep,
                "inside its bounded load a prompt's worker keeps it"
            );
            loaded.push(lease);
        }
        for n in 0..8 {
            let ask = prompted(nth("below", n), &[(STEM, 1), (HEAD - STEM, grown + 2)]);
            let below = picked(&mut harness, ask)
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_eq!(
                below, stem,
                "past its loaded worker a prompt lands where its stem is held"
            );
        }
        given_up(&mut harness, &loaded, 0)
            .await
            .expect("the kept leases are given up");

        let bound = by_model().expect("a document of this build's presets");
        harness
            .apply_document(bound)
            .expect("a document of two bindings applies");
        let mut turns: HashMap<Picked, u32> = HashMap::new();
        for n in (0u64..).take(2 * ranks) {
            let pick = picked(&mut harness, nth("bound", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            *turns.entry(pick).or_default() += 1;
            let counted = picked(&mut harness, for_model(nth("counted", n), COUNTED))
                .await
                .expect("a pick answers an ask over a ready fleet");
            if READS_KEPT_LOADS {
                assert_eq!(
                    counted.engine, spare,
                    "the lesser resident work is taken: {counted:?}"
                );
            }
        }
        assert!(
            turns.len() == ranks && turns.values().all(|asks| *asks == 2),
            "under its own binding a rotation names each row twice: {turns:?}"
        );

        // The first bucket decision splits the size range evenly among the three prefill engines.
        within("the prefill pool's rows read healthy", ROOM, || {
            harness
                .pool(SIZED, Role::Prefill)
                .is_ok_and(|pool| pool.len() == 3 && pool.iter().all(|row| row.healthy))
        })
        .await
        .expect("the prefill pool turns ready");
        harness
            .apply_document(by_size().expect("a form of this build's preset"))
            .expect("a form of this build's preset applies");
        let third = bucket::SPAN / 3;
        let mut owners = Vec::new();
        for part in 0u32..3 {
            let tokens = part * third + third / 2;
            let first = u64::from(part) * 8;
            let owner = picked(&mut harness, sized(nth("sized", first), tokens))
                .await
                .expect("a pick answers an ask over a ready fleet");
            for n in 1..8 {
                let again = picked(&mut harness, sized(nth("sized", first + n), tokens))
                    .await
                    .expect("a pick answers an ask over a ready fleet");
                assert_eq!(again, owner, "requests of like size meet on one engine");
            }
            owners.push(owner);
        }
        let apart: HashSet<Picked> = owners.iter().copied().collect();
        assert!(
            apart.len() == 3 && owners.iter().all(|row| engines[7..].contains(&row.engine)),
            "a size from each third of the span has an engine of the pool to itself: {owners:?}"
        );

        // The default balance rule counts tokens booked at issue, even for picks we give up.
        harness
            .apply("bucket")
            .expect("a preset of this build applies");
        let mut round = Vec::new();
        for n in 0..3 {
            let pick = picked(&mut harness, sized(nth("spill", n), third / 2))
                .await
                .expect("a pick answers an ask over a ready fleet");
            round.push(pick);
        }
        assert_eq!(
            round.first(),
            owners.first(),
            "an idle pool places a size on its owner"
        );
        let spilled: HashSet<Picked> = round.iter().copied().collect();
        assert_eq!(
            spilled.len(),
            3,
            "an engine a decision booked gives way to one that booked nothing: {round:?}"
        );

        // Start with healthy ranks to isolate the kill. Check the order of events and record
        // elapsed time separately.
        within("the engine to kill reads healthy", ROOM, || {
            harness.pool(MODEL, Role::Single).is_ok_and(|pool| {
                pool.iter()
                    .filter(|row| row.engine == dead)
                    .all(|row| row.healthy)
            })
        })
        .await
        .expect("a live engine reads healthy");
        let killed = harness.mark();
        let death = harness.kill(dead).await.expect("the kill");
        // Expect one verdict per rank since the kill, whoever probes. Exclude Failed because
        // it follows NotReady only after three more consecutive failures.
        let verdicts = |harness: &Harness| {
            let mut moved = harness.moved(killed).expect("the controller's log");
            moved.retain(|moved| moved.engine == dead && moved.to != WorkerStatus::Failed);
            moved
        };
        within(
            "the death is written, one verdict a rank",
            PROBE_INTERVAL + DIAL_TIMEOUT + ROOM,
            || verdicts(&harness).len() >= 2,
        )
        .await
        .expect("the death is written");
        let written = death.at.elapsed();
        assert_eq!(
            verdicts(&harness)
                .iter()
                .map(|moved| (moved.from, moved.to))
                .collect::<Vec<_>>(),
            [(WorkerStatus::Ready, WorkerStatus::NotReady); 2],
            "one verdict a rank from the kill on"
        );
        within(
            "a dead engine's rows read unhealthy and every other row healthy",
            PROBE_INTERVAL + DIAL_TIMEOUT + ROOM,
            || {
                harness
                    .pool(MODEL, Role::Single)
                    .is_ok_and(|pool| pool.iter().all(|row| row.healthy == (row.engine != dead)))
            },
        )
        .await
        .expect("the death is seen");
        let seen = death.at.elapsed();
        let pool = harness.pool(MODEL, Role::Single).expect("the pool");
        assert_eq!(
            pool.len(),
            ranks,
            "a dead engine's rows stay rows: {pool:?}"
        );
        // The probe verdict removes the dead ranks from consideration, but they stay in the pool.
        harness
            .apply("random")
            .expect("a preset of this build applies");
        for n in 0..ASKS {
            let pick = picked(&mut harness, nth("dead", n))
                .await
                .expect("a pick answers an ask over a ready fleet");
            assert_ne!(
                pick.engine, dead,
                "a dead engine is named by no decision: {pick:?}"
            );
        }

        within(
            "a dead engine's stream is refused at its dial",
            PROBE_INTERVAL + DIAL_TIMEOUT + ROOM,
            || {
                harness
                    .refused(dead)
                    .is_some_and(|refusal| refusal.starts_with("the dial"))
            },
        )
        .await
        .expect("the subscriber keeps what refuses it");

        // The engine keeps its sockets open. The harness must continue probing other engines
        // after one dial timeout. A timeout drops the cached client, so the next dial is fresh.
        let hung = engines[2];
        let hanged = harness.mark();
        let hang = Instant::now();
        harness.hang(hung).expect("the hang");
        within(
            "a hung engine's rows read unhealthy and every live row healthy",
            PROBE_INTERVAL + DIAL_TIMEOUT + ROOM,
            || {
                harness.pool(MODEL, Role::Single).is_ok_and(|pool| {
                    pool.iter()
                        .all(|row| row.healthy == (row.engine != dead && row.engine != hung))
                })
            },
        )
        .await
        .expect("the hang is seen");
        let hung_seen = hang.elapsed();
        let moved = harness.moved(hanged).expect("the controller's log");
        assert_eq!(
            moved
                .iter()
                .filter(|moved| moved.engine == hung && moved.to != WorkerStatus::Failed)
                .map(|moved| (moved.from, moved.to))
                .collect::<Vec<_>>(),
            [(WorkerStatus::Ready, WorkerStatus::NotReady)],
            "one verdict for the hung engine's one rank: {moved:?}"
        );
        within(
            "a dial waits out the hung engine",
            PROBE_INTERVAL + DIAL_TIMEOUT + ROOM,
            || harness.first_unhealthy(hung, 0).is_some(),
        )
        .await
        .expect("a dial of the hung engine ends");
        let turn = harness
            .first_unhealthy(hung, 0)
            .expect("the turn that waited out the bound");
        within("the turn that waited out the bound ends", ROOM, || {
            harness.dialed(turn).len() == FLEET.len()
        })
        .await
        .expect("the turn goes on");
        assert_eq!(
            harness.dialed(turn),
            [
                (engines[0], DialEnd::Answered(true)),
                (busy, DialEnd::Answered(true)),
                (hung, DialEnd::TimedOut),
                (engines[3], DialEnd::Answered(true)),
                (dead, DialEnd::Failed),
                (laden, DialEnd::Answered(true)),
                (spare, DialEnd::Answered(true)),
                (engines[7], DialEnd::Answered(true)),
                (engines[8], DialEnd::Answered(true)),
                (engines[9], DialEnd::Answered(true)),
            ],
            "the turn that waited out the bound went on to every engine"
        );
        let mut others = harness.moved(hanged).expect("the controller's log");
        others.retain(|moved| moved.engine != hung && moved.engine != dead);
        assert!(
            others.is_empty(),
            "no live row moves at the hang: {others:?}"
        );
        harness
            .connect(hung)
            .await
            .expect("a hung engine takes a connection");
        within(
            "a hung engine is dialed again",
            2 * (PROBE_INTERVAL + DIAL_TIMEOUT) + ROOM,
            || harness.ends(hung, turn).len() >= 2,
        )
        .await
        .expect("the next turn dials the hung engine");
        assert_eq!(
            harness.ends(hung, turn)[..2],
            [DialEnd::TimedOut, DialEnd::TimedOut],
            "each dial of a hung engine waits out its bound"
        );

        // These gateway decisions have no controller-issued lease to update. Each completion
        // reports the transport class. Allow for host load on replies and refusals, but give
        // the hung engine only one dial timeout.
        let live = engines[0];
        let class = harness
            .send(live, ROOM)
            .await
            .expect("a live engine is sent");
        assert_eq!(class, Class::Ok, "a live engine answers to the end");
        let class = harness
            .send(dead, ROOM)
            .await
            .expect("a dead engine is sent");
        assert_eq!(class, Class::ConnectFailed, "a dead engine connects none");
        let class = tokio::time::timeout(ROOM, harness.send(hung, DIAL_TIMEOUT))
            .await
            .expect("a hung engine's send ends at the dial bound")
            .expect("a hung engine is sent");
        assert_eq!(class, Class::Timeout, "a hung engine answers nothing");
        // The controller accepts this release even though it never issued that ID. Session
        // frames apply in order, so the next lease's release on this session follows all
        // preceding reports.
        harness
            .client()
            .released({
                let mut built = Released::default();
                built.what = Some(released::What::LeaseId(u64::MAX));
                built.reason = released::Reason::ClientGone.into();
                built
            })
            .await
            .expect("a release is reported");
        picked(&mut harness, nth("reports", 0))
            .await
            .expect("the session outlives a release of a lease not on file");
        // A release missing both lease and ticket ends the sender's session.
        let mut other =
            Client::connect(&format!("http://{}", harness.gateway()), "another-gateway")
                .await
                .expect("a second gateway connects");
        other
            .released(Released::default())
            .await
            .expect("the frame is queued");
        let ended = other
            .session_end()
            .await
            .expect("the controller ends the session inside the client's bound");
        assert_eq!(ended.code(), Code::InvalidArgument, "{ended:?}");
        assert!(
            ended.message().contains("Released.what"),
            "the refusal names the field: {ended:?}"
        );
        // Once read, the terminal status applies to repeat reads and subsequent reports.
        let again = other.session_end().await.expect("the end is told again");
        assert_eq!(
            again.code(),
            Code::InvalidArgument,
            "a second ask reads the status the session ended with: {again:?}"
        );
        let told = other
            .released(Released::default())
            .await
            .expect_err("a report into the ended session is refused");
        assert!(
            matches!(&told, client::Error::Status(status) if status.code() == Code::InvalidArgument),
            "a report into the ended session tells the status it ended with: {told:?}"
        );
        picked(&mut harness, nth("reports", 1))
            .await
            .expect("the first gateway's session stands");

        // The blocking runtime must deliver the dispatch between calls. Keep the client alive
        // and idle until the store sees it, since drop does not wait for queued reports.
        let address = format!("http://{}", harness.gateway());
        let (hold, held) = mpsc::channel::<()>();
        let (told, reporting) = oneshot::channel();
        std::thread::spawn(move || {
            let report =
                blocking::Client::connect(&address, "blocking-gateway").and_then(|mut client| {
                    let lease = match client.decide(ask(b"blocking-report"))? {
                        Answer::Decision(Decision { leases, .. }, _) => {
                            leases.first().map(|lease| lease.id)
                        }
                        Answer::Busy(_) => None,
                    };
                    if let Some(lease_id) = lease {
                        client.dispatched({
                            let mut dispatched = Dispatched::default();
                            dispatched.lease_id = lease_id;
                            dispatched.target_index = 0;
                            dispatched.side = Side::Single.into();
                            dispatched.since_decision_micros = 0;
                            dispatched
                        })?;
                    }
                    Ok((client, lease))
                });
            match report {
                Ok((client, lease)) => {
                    let _ = told.send(Ok(lease));
                    let _ = held.recv();
                    drop(client);
                }
                Err(error) => {
                    let _ = told.send(Err(error.to_string()));
                }
            }
        });
        let lease = tokio::time::timeout(ROOM, reporting)
            .await
            .expect("the blocking client reports inside its bound")
            .expect("the client's thread sends its answer")
            .expect("the blocking client's report")
            .expect("the controller files a lease for the blocking client");
        within(
            "the blocking form's report leaves with no call after it",
            PROBE_INTERVAL + ROOM,
            || harness.dispatched("blocking-gateway", lease),
        )
        .await
        .expect("the blocking gateway's dispatch is read");
        drop(hold);

        // Process CPU and RSS include the mock engines and feeds, so they bound service usage.
        let wall = started.elapsed();
        let mut out = std::io::stdout();
        let rows: usize = FLEET.iter().map(|shape| usize::from(shape.ranks)).sum();
        writeln!(out, "FLEET_ENGINES {} FLEET_RANKS {rows}", FLEET.len()).expect("stdout");
        writeln!(
            out,
            "FLEET_PROBE_INTERVAL_MS {}",
            PROBE_INTERVAL.as_millis()
        )
        .expect("stdout");
        writeln!(out, "FLEET_DIAL_TIMEOUT_MS {}", DIAL_TIMEOUT.as_millis()).expect("stdout");
        writeln!(out, "FLEET_READY_MS {}", ready.as_millis()).expect("stdout");
        writeln!(out, "FLEET_LOADS_FOLLOW_MS {}", followed.as_millis()).expect("stdout");
        writeln!(out, "FLEET_KV_FOLLOW_MS {}", stored.as_millis()).expect("stdout");
        writeln!(out, "FLEET_KV_BATCHES {}", fed.last).expect("stdout");
        writeln!(out, "FLEET_KV_BLOCKS {}", fed.indexed).expect("stdout");
        writeln!(out, "FLEET_DEATH_WRITTEN_MS {}", written.as_millis()).expect("stdout");
        writeln!(out, "FLEET_DEATH_SEEN_MS {}", seen.as_millis()).expect("stdout");
        writeln!(out, "FLEET_HANG_SEEN_MS {}", hung_seen.as_millis()).expect("stdout");
        writeln!(out, "FLEET_WALL_MS {}", wall.as_millis()).expect("stdout");
        writeln!(out, "FLEET_CPU_MS {:.0}", (cpu_seconds() - cpu) * 1_000.0).expect("stdout");
        writeln!(out, "FLEET_RSS_KIB {}", vm_rss_kib()).expect("stdout");

        harness.stop().await.expect("a clean stop");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}
