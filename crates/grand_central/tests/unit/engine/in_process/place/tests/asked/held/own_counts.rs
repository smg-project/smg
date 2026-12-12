//! What the host's own engine counts of the host's own ticket: at its mint,
//! at each of its ends, and of the request that waited on it.

use super::*;

/// The page the host's own engine appends for its admission's series.
fn page(host: &Host) -> String {
    let mut page = String::new();
    host.engine.render_series(&mut page);
    page
}

/// What `page` reads in the row `row`: the text behind the row's name and
/// labels.
fn read<'p>(page: &'p str, row: &str) -> &'p str {
    let reads = |line: &'p str| line.strip_prefix(row)?.strip_prefix(' ');
    let found = page.lines().find_map(reads);
    found.unwrap_or_else(|| panic!("no row {row}: {page}"))
}

/// What the host's own engine counted for the admission `batch` in the
/// band 0, as its page shows it: the requests it passed, the requests it
/// held and the requests it shed at the cap and behind the close, the
/// tickets by their five ends, the tickets that wait now, and the waits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counted {
    passed: u64,
    held: u64,
    full: u64,
    closed: u64,
    /// `turn`, `waited`, `closed`, `client` and `abandoned`.
    ends: [u64; 5],
    waiting: u64,
    waits: u64,
}

/// [`Counted`] as the host's page reads now.
fn counted(host: &Host) -> Counted {
    let told = page(host);
    let count = |row: String| read(&told, &row).parse::<u64>().expect("a count");
    let band = r#"{admission="batch",band="0","#;
    let requests = |result: &str| {
        count(format!(
            r#"smg_policy_admission_requests_total{band}result="{result}"}}"#
        ))
    };
    let tickets = |end: &str| {
        count(format!(
            r#"smg_policy_admission_tickets_total{band}end="{end}"}}"#
        ))
    };
    let of = r#"{admission="batch"}"#;
    Counted {
        passed: requests("passed"),
        held: requests("held"),
        full: requests("full"),
        closed: requests("closed"),
        ends: ["turn", "waited", "closed", "client", "abandoned"].map(tickets),
        waiting: count(format!("smg_policy_admission_held{of}")),
        waits: count(format!("smg_policy_admission_wait_seconds_count{of}")),
    }
}

/// The host's own engine counts the ticket it mints itself, by the calls
/// that count its own file's tickets. The request counts as `held` at the
/// mint, and the gauge reads the ticket while it waits. An ask made again
/// that keeps the ticket counts nothing more. A request over the
/// admission's cap counts as `full`.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_counts_as_held_at_its_mint_and_as_full_at_the_cap() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    assert_eq!(counted(&host), Counted::default(), "ahead of any request");
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;
    let minted = Counted {
        held: 1,
        waiting: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), minted);
    // The gauge sums an admission's two files by its name: the tickets
    // of the engine's own file, and the ones the host minted itself.
    let name = |admission: &str| Arc::<str>::from(admission);
    let own_file = vec![(name("batch"), 3), (name("other"), 2)];
    let summed = [(name("batch"), 4), (name("other"), 2)];
    assert_eq!(host.engine.asked_waiting(own_file), summed);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let kept = kept_by(unanswered(&host, &mut peer, &again).await);
    assert_eq!(kept.id, own.id, "the ask made again keeps the ticket");
    assert_eq!(counted(&host), minted, "one `held` a ticket");

    for _ in 1..8 {
        own_ticket(&host, &mut peer, &request).await;
    }
    let refused = unanswered(&host, &mut peer, &request).await;
    assert!(refused.is_err(), "over the cap");
    let full = Counted {
        held: 8,
        full: 1,
        waiting: 8,
        ..Counted::default()
    };
    assert_eq!(counted(&host), full);
}

/// The host's own ticket makes no load limit of its admission: its mint
/// reads the admission's own table. So the upkeep's pass says no warning of
/// a load limit that counts no worker, the host's engine tells no load
/// limit of the model, and its page shows neither series of a load limit.
/// The ticket counts as it did. The model's load limit is made where the
/// host's own engine decides a request of the model, and is told from there
/// with the workers it counts.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_makes_no_load_limit_of_its_admission() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let told = || {
        let mut workers = Vec::new();
        host.engine
            .admission_load_limits(|line| workers.push(line.workers));
        workers
    };
    own_ticket(&host, &mut peer, &request).await;
    let said = logged(|| host.engine.upkeep(Instant::now()));
    assert_eq!(said, "", "no load limit stands for the pass to say");
    assert!(told().is_empty(), "the mint made no load limit");
    let shown = page(&host);
    for series in [
        "smg_policy_admission_load_limit_use_ratio",
        "smg_policy_admission_load_limit_workers",
    ] {
        assert!(!shown.contains(series), "{series}: {shown}");
    }
    let minted = Counted {
        held: 1,
        waiting: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), minted, "the ticket counts as it did");

    // The host's own engine decides a request of the model: its judge
    // asks the list, and the load limit counts the list's two workers.
    let placement = host.engine.place(&request).expect("room");
    assert_eq!(told(), [2], "the load limit the engine's judge reads");
    drop(placement);
}

/// A controller's answer to the ask that states the host's own ticket
/// ends that ticket as a `turn`: its ticket, its pick and its shed alike.
/// The host's own hold is over there, so the gauge lets the request go,
/// and the wait from the mint is told once. The host counts nothing of
/// its controller's ticket, and no shed of its controller's.
#[tokio::test(start_paused = true)]
async fn a_controllers_answer_ends_the_hosts_own_ticket_as_a_turn() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let turns = |ended: u64| Counted {
        held: ended,
        ends: [ended, 0, 0, 0, 0],
        waits: ended,
        ..Counted::default()
    };

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let second = kept_by(asked.place(&again));
    assert_eq!(second.id, TICKET, "its controller's ticket");
    assert_eq!(counted(&host), turns(1), "a ticket takes its place");
    host.engine.give_up(second, ReleaseReason::ClientGone);
    assert_eq!(
        counted(&host),
        turns(1),
        "a controller's ticket counts none"
    );

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(counted(&host), turns(2), "a pick takes its place");
    drop(placement);

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let shed = proto::Shed {
        reason: proto::ShedReason::FlowLimit.into(),
        emptied_by: ADMISSION.to_owned(),
        retry_after_secs: 3,
        ..proto::Shed::default()
    };
    let told = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(shed)),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    assert!(asked.place(&again).is_err(), "its controller's shed");
    assert_eq!(counted(&host), turns(3), "a shed takes its place");
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");
}

/// The host's own ticket ends as `waited` at its longest wait, and its
/// request is refused: no ask is made for it. Its wait is the admission's
/// longest, one second here, whatever its waiter's own deadline. The
/// upkeep's pass ends one that nobody waited on by the same word and the
/// same wait.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_ends_as_waited_at_its_longest_wait() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let waits = |ended: u64| Counted {
        held: ended,
        ends: [0, ended, 0, 0, 0],
        waits: ended,
        ..Counted::default()
    };
    let own = own_ticket(&host, &mut peer, &request).await;
    let late = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(own).await, late);
    assert_eq!(counted(&host), waits(1));
    let told = page(&host);
    let wait = |row: &str| {
        let name = "smg_policy_admission_wait_seconds";
        read(&told, &format!("{name}{row}")).to_owned()
    };
    assert_eq!(wait(r#"_bucket{admission="batch",le="0.5"}"#), "0");
    assert_eq!(wait(r#"_bucket{admission="batch",le="1"}"#), "1");
    assert_eq!(wait(r#"_sum{admission="batch"}"#), "1", "the whole wait");

    let unread = own_ticket(&host, &mut peer, &request).await;
    let behind = Instant::now() + Duration::from_secs(1) + DISPATCH_TTL;
    host.engine.asked_swept(behind + Duration::from_secs(1));
    assert_eq!(counted(&host), waits(2), "nobody gave it up");
    let told = page(&host);
    let sum = read(
        &told,
        r#"smg_policy_admission_wait_seconds_sum{admission="batch"}"#,
    );
    assert_eq!(sum, "2", "its longest wait, and no more");
    assert_eq!(host.engine.turn(unread).await, Turn::Now, "on file no more");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The host's own ticket ends as `client` where its host gives it up, and
/// where the wait on it is dropped: its client left. No word of it goes
/// to the controller.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_given_up_ends_as_its_clients() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let left = |ended: u64| Counted {
        held: ended,
        ends: [0, 0, 0, ended, 0],
        waits: ended,
        ..Counted::default()
    };
    let own = own_ticket(&host, &mut peer, &request).await;
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert_eq!(counted(&host), left(1));
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert_eq!(counted(&host), left(1), "a second word counts none");

    let own = own_ticket(&host, &mut peer, &request).await;
    let mut wait = Box::pin(host.engine.turn(own));
    assert!(poll(wait.as_mut()).is_pending(), "it waits");
    drop(wait);
    assert_eq!(counted(&host), left(2), "a wait let go");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The host's close is the one end of every ticket the host minted
/// itself: one that waits, and one between two waits, whose host is to
/// ask again. Each counts as `closed` there, once, and the gauge lets it
/// go. What ends it on the file later counts nothing more. A request
/// behind the close is shed there, and counts as `closed` among the
/// requests.
#[tokio::test(start_paused = true)]
async fn the_close_ends_every_own_ticket_as_closed_once() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let waiting = own_ticket(&host, &mut peer, &request).await;
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 500_000,
        ..proto::Busy::default()
    });
    let (_, asked) = host.asked_beside(&mut peer, &request, busy, None).await;
    let between = kept_by(asked.place(&request));
    assert_eq!(host.engine.turn(between).await, Turn::Now, "it asks again");
    let held = Counted {
        held: 2,
        waiting: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), held, "between two waits it is held still");

    host.engine.close_admission();
    let closed = Counted {
        held: 2,
        ends: [0, 0, 2, 0, 0],
        waits: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), closed, "each own ticket on file, once");
    let ended = host.engine.turn(waiting).await;
    assert!(matches!(ended, Turn::Closed { .. }), "{ended:?}");
    host.engine.give_up(between, ReleaseReason::ClientGone);
    assert_eq!(counted(&host), closed, "its later end counts none");

    let refused = unanswered(&host, &mut peer, &request).await;
    assert!(refused.is_err(), "behind the close");
    let behind = Counted {
        closed: 1,
        ..closed
    };
    assert_eq!(counted(&host), behind);
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// Two ends stand apart. An ask that no later one mends ends the host's
/// own ticket as a `turn`: under a wait of zero nothing is asked, the
/// hold is over and the host's own engine decides the request at once.
/// No client left, so it is no `client`. The engine's pass counts nothing
/// more among the requests: the mint counted the request `held`. A ticket
/// whose own longest wait ran out ends as `waited`, and nothing decides
/// its request.
#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_ends_the_hosts_own_ticket_as_a_turn() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let placement = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
    let turned = Counted {
        held: 1,
        ends: [1, 0, 0, 0, 0],
        waits: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), turned, "its request goes on, uncounted");
    drop(placement);

    let own = own_ticket(&host, &mut peer, &request).await;
    let ended = host.engine.turn(own).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    let both = Counted {
        held: 2,
        ends: [1, 1, 0, 0, 0],
        waits: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), both, "its longest wait is no turn");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The host's own engine counts no second answer of a request the host
/// held on a ticket of its own: the mint counted that request `held`. A
/// controller's pick that is given up leaves the request to the engine,
/// which places it as one its controller judged and counts nothing more.
/// Where the engine's own load limit holds a request that it judges, the
/// ticket it takes counts as a ticket alone, with no second `held`.
/// Behind the close the engine's refusal counts no `closed` among the
/// requests. A request that states no ticket counts by the engine's
/// answer.
#[tokio::test(start_paused = true)]
async fn the_hosts_engine_counts_no_second_answer_of_a_request_on_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the load limit's ceiling is two.
    let mut tight = admitting("enforce");
    let line = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let batch = tight.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(line).expect("a load limit");
    let host = Host::of(holds(tight), 2, &peer);
    let request = host.request();
    let stating = |own: Ticket| PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };

    // A pick of a row the watch never told is given up, and the engine
    // places the request as one its controller judged: it books no part
    // on the load limit.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let told = pick_of(&[WorkerId(999)]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let first = sent(asked.place(&again).expect("the host's engine decides"));
    assert!(host.decided_itself(&first));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    let turned = Counted {
        held: 1,
        ends: [1, 0, 0, 0, 0],
        waits: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), turned, "a pass behind an answer given up");

    // Two requests that state no ticket take the load limit's two rooms.
    let second = host.engine.place(&request).expect("room");
    let third = host.engine.place(&request).expect("the last room");
    let filled = Counted {
        passed: 2,
        ..turned
    };
    assert_eq!(counted(&host), filled, "two new arrivals' passes");

    // The engine's own load limit holds the next request the host held.
    let own = own_ticket(&host, &mut peer, &request).await;
    let again = stating(own);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let waits = asked.place(&again).map(|_| ());
    let Err(Unplaced::Held(engines)) = waits else {
        panic!("the engine's load limit is full: {waits:?}");
    };
    assert_ne!(engines.id, own.id, "a ticket of the engine's own");
    let held_on = Counted {
        passed: 2,
        held: 2,
        ends: [2, 0, 0, 0, 0],
        waiting: 1,
        waits: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), held_on, "a ticket alone");

    // The close ends the last own ticket and the engine's, and the engine
    // refuses the request that asks again.
    let last = stating(own_ticket(&host, &mut peer, &request).await);
    host.engine.close_admission();
    let refused = unanswered(&host, &mut peer, &last).await;
    assert!(refused.is_err(), "behind the close");
    let closed = Counted {
        passed: 2,
        held: 3,
        ends: [2, 0, 2, 0, 0],
        waits: 4,
        ..Counted::default()
    };
    assert_eq!(counted(&host), closed, "no `closed` among the requests");
    assert!(silent(&mut peer), "no word of the host's own tickets");
    drop((first, second, third));
}

/// A ticket of the engine's own file is the engine's to take at its turn,
/// behind a pick that the host gives up too. No word of the host's own
/// file ends such a ticket, so its request states it to the engine still.
/// The engine takes the request at that turn, and the ticket ends as a
/// `turn`: no client left. The engine counts no second answer of the
/// request, which the host's mint counted `held`.
#[tokio::test(start_paused = true)]
async fn a_pick_given_up_at_its_turn_leaves_the_engines_own_ticket_to_the_engine() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the load limit's ceiling is two.
    let mut tight = admitting("enforce");
    let line = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let batch = tight.admissions.get_mut("batch").expect("the admission");
    batch.load_limits = serde_json::from_value(line).expect("a load limit");
    let host = Host::of(holds(tight), 2, &peer);
    let request = host.request();
    let stating = |own: Ticket| PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let first = host.engine.place(&request).expect("room");
    let second = host.engine.place(&request).expect("the last room");

    // The engine's own load limit holds the request the host held.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let waits = asked.place(&again).map(|_| ());
    let Err(Unplaced::Held(engines)) = waits else {
        panic!("the engine's load limit is full: {waits:?}");
    };
    let held_on = Counted {
        passed: 2,
        held: 1,
        ends: [1, 0, 0, 0, 0],
        waiting: 1,
        waits: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), held_on, "the engine's ticket waits");

    // A room comes free, and the ticket's turn with it. The request is
    // asked again at that turn, and its pick names a row the watch never
    // told.
    drop(first);
    host.engine.upkeep(Instant::now());
    assert_eq!(host.engine.turn(engines).await, Turn::Now);
    let again = stating(engines);
    let told = pick_of(&[WorkerId(999)]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let (placed, gave_up) = asked.place_saying(&again);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let third = placed.expect("the engine takes the request at its turn");
    assert!(host.decided_itself(&third));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    let taken = Counted {
        passed: 2,
        held: 1,
        ends: [2, 0, 0, 0, 0],
        waits: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), taken, "the engine's ticket ends as a turn");
    drop((second, third));
}

/// A spec that turns the admission to `count-only` while the host's own
/// ticket waits counts its request by its own mode, where the host's own
/// engine decides it: the requests' rows are the later mode's, as they
/// are for a request on a ticket of the engine's own file. The ticket
/// ends as a `turn` under the admission's name.
#[tokio::test(start_paused = true)]
async fn a_push_to_count_only_counts_the_request_on_the_hosts_own_ticket_by_its_mode() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;

    let mut next = admitting("count-only");
    next.generation = 2;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");

    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let placement = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
    let told = page(&host);
    let band = r#"{admission="batch",band="0","#;
    let passed = format!(r#"smg_policy_admission_requests_total{band}result="passed"}}"#);
    assert_eq!(read(&told, &passed), "1", "the later mode's row");
    assert!(!told.contains(r#"result="held""#), "{told}");
    let turn = format!(r#"smg_policy_admission_tickets_total{band}end="turn"}}"#);
    assert_eq!(read(&told, &turn), "1", "the own ticket's one end");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// One request's rounds on its host's page. Its first ask gets no answer:
/// the mint counts it `held`, and the gauge reads its ticket. Its
/// controller then queues it: that ticket takes the own ticket's place,
/// which ends as a `turn` and leaves the gauge. An ask that no later one
/// mends gives the controller's ticket up, and the host's own engine
/// decides the request: it counts no second answer of it. Neither does it
/// behind a second queue that took the first one's place, nor behind a
/// pick the host gives up. A request its controller queued at its first
/// ask counts by the engine's answer: no mint counted it.
#[tokio::test(start_paused = true)]
async fn a_controllers_ticket_in_the_own_tickets_place_keeps_the_request_counted() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let stating = |ticket: Ticket| PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let turned = |ended: u64| Counted {
        held: ended,
        ends: [ended, 0, 0, 0, 0],
        waits: ended,
        ..Counted::default()
    };
    // The count of the requests the host placed without its controller.
    let without = |reason: &str| {
        let mut page = String::new();
        host.engine.render_series(&mut page);
        let row = format!("smg_policy_placed_without_controller_total{{reason=\"{reason}\"}} ");
        let count = page.lines().find_map(|line| line.strip_prefix(&row));
        count.map_or(0, |count| count.parse::<u64>().expect("a count"))
    };

    // The mint counts the request, and the gauge reads its ticket.
    let own = own_ticket(&host, &mut peer, &request).await;
    let minted = Counted {
        held: 1,
        waiting: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), minted, "the mint");
    // Its controller's queue takes the own ticket's place.
    let again = stating(own);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let queue = kept_by(asked.place(&again));
    assert_eq!(queue.id, TICKET, "its controller's ticket");
    assert_eq!(counted(&host), turned(1), "the own ticket's one end");
    let unwritten = |host: &Host| {
        let mut page = String::new();
        host.engine.render_series(&mut page);
        !page.contains("smg_policy_placed_without_controller_total")
    };
    assert!(
        unwritten(&host),
        "a held request and a kept ticket count nothing"
    );
    // Under a wait of zero nothing is asked, and no later ask mends it.
    let again = stating(queue);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let why = asked.by_host().expect("no answer").label();
    let first = sent(asked.place(&again).expect("the host's engine decides"));
    assert!(host.decided_itself(&first));
    assert_eq!(without(why), 1, "a ticket given up, placed by the host");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert_eq!(counted(&host), turned(1), "no second answer of it");

    // A second queue takes the first one's place, and keeps the word.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET + 1)).await;
    let again = stating(kept_by(asked.place(&again)));
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET + 2)).await;
    let later = kept_by(asked.place(&again));
    assert_eq!(later.id, TICKET + 2, "the queue's other number");
    let again = stating(later);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let second = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&second));
    let word = given_up(TICKET + 2, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, word);
    assert_eq!(counted(&host), turned(2), "behind a second queue");

    // A pick of a row the watch never told is given up.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET + 3)).await;
    let again = stating(kept_by(asked.place(&again)));
    let told = pick_of(&[WorkerId(999)]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let third = sent(asked.place(&again).expect("the host's engine decides"));
    assert!(host.decided_itself(&third));
    let word = given_up(TICKET + 3, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, word);
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    assert_eq!(counted(&host), turned(3), "behind a pick given up");
    assert_eq!(without("no-target-held"), 1, "a ticket's pick given up");

    // No mint counted a request its controller queued at its first ask.
    let queue = held(&host, &mut peer, &request, queued(TICKET + 4)).await;
    let again = stating(queue);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let fourth = asked.place(&again).expect("the host's engine decides");
    let word = given_up(TICKET + 4, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, word);
    let arrived = Counted {
        passed: 1,
        ..turned(3)
    };
    assert_eq!(counted(&host), arrived, "a new arrival's pass");
    drop((first, second, third, fourth));
    assert!(silent(&mut peer), "a placement let go tells nothing");
}
