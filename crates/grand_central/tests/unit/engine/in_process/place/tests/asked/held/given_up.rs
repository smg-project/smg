//! A pick that its gateway gives up, as late or with no target to send
//! to: the host's own engine places the request as one its controller
//! judged. It holds the request nowhere, counts no answer of it and
//! charges it no second time: not at the pick, and not at its end.

use super::*;
use crate::{document::spec::TenantSpec, engine::framework::admission::booked::tests::charged};

/// An engine whose host said that it holds requests, whose own admission
/// runs under `enforce` over one load limit that reads a load report.
/// Under a controller the host hears no report, so that load limit counts
/// no worker: a request the engine judged by it would wait out a ticket.
fn reading() -> InProcess {
    let mut document = admitting("enforce");
    let limit = json!({ "single": [{ "limit": 64, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(limit).expect("a load limit");
    // A spec whose load limit reads a report states a report's oldest age.
    document.view.max_report_age_ms = Some(15_000);
    holds(document)
}

/// What the host's own engine counted and made for its admission: the
/// answers of every band and result together, and the load limits it
/// tells.
fn counted_and_made(host: &Host) -> (u64, usize) {
    let (mut answers, mut made) = (0, 0);
    host.engine.admission_counts(|count| answers += count.count);
    host.engine.admission_load_limits(|_| made += 1);
    (answers, made)
}

/// The placement the host's own engine makes of `request` behind a pick
/// of a row the watch never told: the host gives that pick up as a commit
/// that failed, and says so.
async fn placed_behind_a_pick_given_up<'a>(
    host: &Host,
    peer: &mut Peer,
    request: &PlaceRequest<'a>,
) -> Placement<'a> {
    let told = pick_of(&[WorkerId(999)]);
    let (_, asked) = host.asked(peer, request, told).await;
    let (placed, gave_up) = asked.place_saying(request);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(peer).await, released(Reason::CommitFailed));
    placement
}

/// A pick none of whose targets the gateway can send to is given up, and
/// the host's own engine places the request: its controller judged it and
/// passed it. The host's own load limit counts no worker, and the engine
/// holds the request on no ticket by it. It counts no answer of the
/// request and makes no load limit for it: the request is no arrival of
/// this host's.
#[tokio::test(start_paused = true)]
async fn a_pick_with_no_target_is_placed_by_the_hosts_engine_and_held_nowhere() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(reading(), 2, &peer);
    let request = host.request();
    let placement = placed_behind_a_pick_given_up(&host, &mut peer, &request).await;
    assert_eq!(counted_and_made(&host), (0, 0), "no answer, no load limit");
    drop(placement);
}

/// A pick that comes behind its lease's dispatch deadline is given up as
/// abandoned, and the host's own engine places the request as it places
/// one whose pick had no target: on no ticket, though its own load limit
/// counts no worker, with no answer counted and no load limit made. A
/// span of zero is past at once, so the case waits for nothing.
#[tokio::test(start_paused = true)]
async fn a_late_pick_is_placed_by_the_hosts_engine_and_held_nowhere() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(reading(), 2, &peer);
    let request = host.request();
    let late = spanning(pick_of(&[host.rows[1]]), 0);
    let (_, asked) = host.asked(&mut peer, &request, late).await;
    let (placed, gave_up) = asked.place_saying(&request);
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    let placement = placed.expect("the host's own engine places it");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    assert_eq!(counted_and_made(&host), (0, 0), "no answer, no load limit");
    drop(placement);
}

/// Under `count-only` the host's own engine counts a given-up pick's
/// request no more than under `enforce`: its controller judged it. The
/// engine counts no answer of the request and makes no load limit for
/// it, and an arrival of this host's still counts one answer.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_counts_no_answer_under_count_only() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(admitting("count-only")), 2, &peer);
    let request = host.request();
    let given_up = placed_behind_a_pick_given_up(&host, &mut peer, &request).await;
    assert_eq!(counted_and_made(&host), (0, 0), "no answer, no load limit");
    let arrival = host.engine.place(&request).expect("no request is held");
    assert_eq!(counted_and_made(&host).0, 1, "the arrival's one answer");
    drop((given_up, arrival));
}

/// The host's own load limit of sends holds a given-up pick's request no
/// more than one that reads a report does: its controller counted that
/// request on the fleet's. Two arrivals fill a load limit of two sends,
/// and the engine places the request all the same, on no ticket. It
/// holds the next arrival, as it did.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_is_placed_over_the_hosts_full_load_limit() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the load limit's ceiling is two.
    let mut tight = admitting("enforce");
    let limit = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let batch = tight.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(limit).expect("a load limit");
    let host = Host::of(holds(tight), 2, &peer);
    let request = host.request();
    let first = host.engine.place(&request).expect("room");
    let second = host.engine.place(&request).expect("the last room");
    let given_up = placed_behind_a_pick_given_up(&host, &mut peer, &request).await;
    let arrival = host.engine.place(&request).map(drop);
    assert!(
        matches!(arrival, Err(Unplaced::Held(_))),
        "the load limit is full: {arrival:?}"
    );
    drop((first, second, given_up));
}

/// The host's own rate limits charge a given-up pick's request no second
/// time, and refuse it nowhere: its controller charged it at the pick.
/// Under a limit of one request a minute the engine places that request,
/// and the limit's one request is still the next arrival's. With no room
/// left the engine places a second such request all the same, and the
/// limit refuses the arrival behind it.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_is_charged_no_second_time_by_the_hosts_rate_limits() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let host = Host::of(limited(limits), 2, &peer);
    let request = host.request();
    let first = placed_behind_a_pick_given_up(&host, &mut peer, &request).await;
    let arrival = host.engine.place(&request);
    let arrival = arrival.expect("the limit's one request is the arrival's");
    let second = placed_behind_a_pick_given_up(&host, &mut peer, &request).await;
    let refused = host.engine.place(&request).map(drop);
    let refusal = refused.expect_err("no room").refusal();
    assert!(
        matches!(refusal, Some(Refusal::Limit { .. })),
        "{refusal:?}"
    );
    drop((first, arrival, second));
}

/// An engine whose host said that it holds requests, whose own admission
/// runs under `enforce` and states the rate limits `limits`.
fn limited(limits: serde_json::Value) -> InProcess {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(limits).expect("well-formed limits");
    holds(document)
}

/// [`limited`] with the stages of the preset `cache_aware` under the
/// document's one profile, which then reads the workers that hold a
/// prompt. Where a limit of `limits` states a part of the input, a request of
/// the host's own that states its size is charged inside its decision
/// there, by an estimate.
fn limited_reading(limits: serde_json::Value) -> InProcess {
    let mut document = admitting("enforce");
    let reading = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let stages = reading.profiles.into_values().next();
    let stages = stages.expect("the preset's one profile");
    for profile in document.profiles.values_mut() {
        profile.clone_from(&stages);
    }
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(limits).expect("well-formed limits");
    holds(document)
}

/// The tokens that the first of the host's limits has spent, and how many
/// requests the host's own engine keeps the word of a charge for.
fn spent_and_kept(host: &Host) -> (f64, usize) {
    let document = host.engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    let spent = admitted.limits_of(0)[0].spent(0);
    (spent.unwrap_or_default(), charged(admitted))
}

/// A good end that states a prompt of forty tokens and an answer of a
/// hundred.
fn long_answer() -> Outcome {
    Outcome {
        tokens_in: 40,
        tokens_out: 100,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// The host's own limit of tokens takes nothing of a given-up pick's
/// request, at the pick and at the request's end: its controller charged
/// that request. The engine keeps no word of a charge for it, so a good
/// end that states a long answer leaves the limit as it stood, for a
/// request that states its size and for one that states none. The link
/// tells its controller each end. The host's page counts neither request
/// by a limit's series: a second limit states each kind of token, so the
/// page tells the tokens of its ends too. An arrival of this host's is
/// charged its size, as it was.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_is_trued_up_by_no_limit_of_tokens_of_the_hosts() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let limits = json!([
        { "by": "admission", "tokens_per_minute": 60, "mode": "enforce" },
        {
            "by": "admission",
            "uncached_tokens_per_minute": 1000,
            "cached_tokens_per_minute": 1000,
            "output_tokens_per_minute": 1000,
            "mode": "enforce"
        }
    ]);
    let host = Host::of(limited(limits), 2, &peer);
    for body_tokens in [40, 0] {
        let request = PlaceRequest {
            body_tokens,
            ..host.request()
        };
        let mut given_up = placed_behind_a_pick_given_up(&host, &mut peer, &request).await;
        assert_eq!(spent_and_kept(&host), (0.0, 0), "no charge, no word of one");
        given_up.sent(Side::Single);
        given_up.ended(Side::Single, long_answer());
        assert_eq!(spent_and_kept(&host), (0.0, 0), "its end takes nothing");
        // The link tells its controller that end.
        assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        drop(given_up);
    }
    // The host's page counts neither request by a limit's two series.
    let mut page = String::new();
    host.engine.render_series(&mut page);
    for series in [
        "smg_policy_admission_rate_limit_requests_total{",
        "smg_policy_admission_rate_limit_tokens_total{",
    ] {
        let rows: Vec<_> = page.lines().filter(|row| row.starts_with(series)).collect();
        assert!(!rows.is_empty(), "{series}: {page}");
        for row in rows {
            assert!(row.ends_with(" 0"), "{row}");
        }
    }
    let request = PlaceRequest {
        body_tokens: 40,
        ..host.request()
    };
    let arrival = host.engine.place(&request).expect("the limit has room");
    let (spent, kept) = spent_and_kept(&host);
    assert!((35.0..=40.0).contains(&spent), "{spent} tokens are spent");
    assert_eq!(kept, 1, "the arrival's word stands until its end");
    drop(arrival);
}

/// A given-up pick's request takes no word of a charge on the road of an
/// estimate either. The host's profile reads the workers that hold a
/// prompt and a limit states each kind of token, so a request of the
/// host's own that states its size is charged inside its decision. This
/// one was charged by its controller. At its first attempt and at a
/// retry, a good end that states a long answer leaves the host's limits
/// as they stood, and the engine keeps no word of a charge for it.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_is_trued_up_by_no_limit_under_a_profile_that_reads_holders() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let limits = json!([
        { "by": "admission", "tokens_per_minute": 60, "mode": "enforce" },
        {
            "by": "admission",
            "uncached_tokens_per_minute": 1000,
            "cached_tokens_per_minute": 1000,
            "output_tokens_per_minute": 1000,
            "mode": "enforce"
        }
    ]);
    let host = Host::of(limited_reading(limits), 2, &peer);
    // The retry's first attempt failed on the first worker.
    let tried = [worker_id(host.workers[0].as_ref())];
    for (attempt, tried) in [(0, &tried[..0]), (1, &tried[..])] {
        let request = PlaceRequest {
            attempt,
            tried,
            body_tokens: 40,
            ..host.request()
        };
        let mut given_up = placed_behind_a_pick_given_up(&host, &mut peer, &request).await;
        assert_eq!(
            spent_and_kept(&host),
            (0.0, 0),
            "attempt {attempt}: no word"
        );
        given_up.sent(Side::Single);
        given_up.ended(Side::Single, long_answer());
        assert_eq!(
            spent_and_kept(&host),
            (0.0, 0),
            "attempt {attempt}: its end"
        );
        // The link tells its controller the first attempt's end.
        if attempt == 0 {
            assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        }
        drop(given_up);
    }
}

/// A retry whose pick is given up keeps no word of a charge either. Its
/// controller charged the request at its first decision, and the worker
/// the retry names as tried was that controller's pick. So the host's own
/// limit of tokens takes nothing of the retry at its good end, though the
/// answer is longer than the size the request stated.
#[tokio::test(start_paused = true)]
async fn a_retry_behind_a_pick_given_up_is_trued_up_by_no_limit_of_tokens_of_the_hosts() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let limits = json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]);
    let host = Host::of(limited(limits), 2, &peer);
    // The first attempt's send failed on the first worker.
    let tried = [worker_id(host.workers[0].as_ref())];
    let retried = PlaceRequest {
        attempt: 1,
        tried: &tried,
        body_tokens: 40,
        ..host.request()
    };
    let mut given_up = placed_behind_a_pick_given_up(&host, &mut peer, &retried).await;
    assert_eq!(spent_and_kept(&host), (0.0, 0), "no charge, no word of one");
    given_up.sent(Side::Single);
    given_up.ended(Side::Single, long_answer());
    assert_eq!(spent_and_kept(&host), (0.0, 0), "its end takes nothing");
    drop(given_up);
}

/// An engine whose host said that it holds requests and states tenants,
/// under a document that states every tenant's highest band at [`TOP`]
/// (`tenants`). Its first binding takes the bands above [`TOP`] under a
/// profile of another name, with no admission. So a request that states
/// such a band is decided by the admission's binding only where the
/// engine cuts its band.
fn cutting() -> InProcess {
    let mut document = admitting("enforce");
    let other = PolicySpec::preset("round_robin").expect("a built-in preset");
    let other = other.profiles.into_values().next();
    let other = other.expect("the preset's profile");
    document.profiles.insert("above".into(), other);
    let mut above = document.bindings[0].clone();
    above.admission = None;
    above.profile = Some("above".into());
    above.matcher.priority = Some(Bounds {
        min: Some(TOP + 1),
        max: None,
    });
    document.bindings.insert(0, above);
    let highest = TenantSpec {
        max_priority: Some(TOP),
        ..TenantSpec::default()
    };
    document.tenants.insert("*".to_owned(), highest);
    document.generation = 1;
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

/// The requests that the host's own engine counted as cut to their
/// tenant's highest band, off its page.
fn cuts_counted(host: &Host) -> u64 {
    let mut page = String::new();
    host.engine.render_series(&mut page);
    let row = "smg_policy_tenant_priority_cut_total ";
    let count = page.lines().find_map(|line| line.strip_prefix(row));
    count.expect("the count's row").parse().expect("a count")
}

/// Under a document that states a tenant's highest band the host's own
/// engine cuts the band of a given-up pick's request as it cuts any
/// other: the request is decided by the binding of the band it is cut
/// to. The engine counts no cut of that request: its controller judged
/// it, and counted its own frame by its own document. An arrival of this
/// host's that states the same band is decided by the same binding, and
/// is counted once.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_is_placed_in_its_cut_band_and_its_host_counts_no_cut() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(cutting(), 2, &peer);
    let above = PlaceRequest {
        priority: TOP + 1,
        ..host.request()
    };
    // The placement is the admission's binding's: under the band as the
    // request states it, the first binding's profile would decide it.
    let given_up = placed_behind_a_pick_given_up(&host, &mut peer, &above).await;
    assert_eq!(cuts_counted(&host), 0, "its controller judged the request");
    let arrival = host.engine.place(&above).expect("room");
    assert_eq!(arrival.profile, given_up.profile, "the same binding");
    assert_eq!(cuts_counted(&host), 1, "the arrival's cut alone");
    drop((given_up, arrival));
}
