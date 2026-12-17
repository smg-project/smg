//! When the gateway gives up a late pick or one with no usable target, the controller
//! has already admitted the request. The host places locally without holding it, counting
//! an admission answer or charging it again at placement or completion.

use super::*;
use crate::{document::spec::TenantSpec, engine::framework::admission::booked::tests::charged};

/// The host in this fixture gets no load report. Its enforced limit would count no
/// workers and hold a request judged locally on a ticket.
fn reading() -> InProcess {
    let mut document = admitting("enforce");
    let limit = json!({ "single": [{ "limit": 64, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(limit).expect("a load limit");
    // A spec whose load limit reads a report states a report's oldest age.
    document.view.max_report_age_ms = Some(15_000);
    holds(document)
}

/// Count admission answers across all priorities and results, plus the load limits reported.
fn counted_and_made(host: &Host) -> (u64, usize) {
    let (mut answers, mut made) = (0, 0);
    host.engine.admission_counts(|count| answers += count.count);
    host.engine.admission_load_limits(|_| made += 1);
    (answers, made)
}

/// The watch never reported row 999, forcing a failed commit.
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

fn limited(limits: serde_json::Value) -> InProcess {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch").expect("the admission");
    batch.rate_limits = serde_json::from_value(limits).expect("well-formed limits");
    holds(document)
}

/// With `cache_aware` and a limit on part of the input, the host estimates the charge
/// during a local decision when the request states its size.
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

/// Tokens spent by the first limit and requests with a charge still on file.
fn spent_and_kept(host: &Host) -> (f64, usize) {
    let document = host.engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    let spent = admitted.limits_of(0)[0].spent(0);
    (spent.unwrap_or_default(), charged(admitted))
}

fn long_answer() -> Outcome {
    Outcome {
        tokens_in: 40,
        tokens_out: 100,
        ..Outcome::reported(200, TransportClass::Ok)
    }
}

/// The second limit covers each token kind so the page includes completion tokens too.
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
        assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        drop(given_up);
    }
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
        if attempt == 0 {
            assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        }
        drop(given_up);
    }
}

/// The controller charged the first decision. Its pick is the tried worker whose send failed.
#[tokio::test(start_paused = true)]
async fn a_retry_behind_a_pick_given_up_is_trued_up_by_no_limit_of_tokens_of_the_hosts() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let limits = json!([{ "by": "admission", "tokens_per_minute": 60, "mode": "enforce" }]);
    let host = Host::of(limited(limits), 2, &peer);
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

/// Above `TOP` the first binding bypasses admission. Only a priority cut selects the
/// admission binding for these requests.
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

fn cuts_counted(host: &Host) -> u64 {
    let mut page = String::new();
    host.engine.render_series(&mut page);
    let row = "smg_policy_tenant_priority_cut_total ";
    let count = page.lines().find_map(|line| line.strip_prefix(row));
    count.expect("the count's row").parse().expect("a count")
}

/// The controller counts cuts under its own spec. The host still applies its tenant cap.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_is_placed_in_its_cut_band_and_its_host_counts_no_cut() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(cutting(), 2, &peer);
    let above = PlaceRequest {
        priority: TOP + 1,
        ..host.request()
    };
    let given_up = placed_behind_a_pick_given_up(&host, &mut peer, &above).await;
    assert_eq!(cuts_counted(&host), 0, "its controller judged the request");
    let arrival = host.engine.place(&above).expect("room");
    assert_eq!(arrival.profile, given_up.profile, "the same binding");
    assert_eq!(cuts_counted(&host), 1, "the arrival's cut alone");
    drop((given_up, arrival));
}
