use super::*;

#[test]
fn a_ticket_reads_turned_exactly_where_the_file_passes_its_request() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let reads = |model: &str, pools: u8| tickets.turned_for(id, model, pools);
    assert!(!reads(MODEL, 1), "its turn has not come");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(reads(MODEL, 1), "its own turn");
    assert!(reads(MODEL, 1), "the read takes nothing");
    assert!(!reads("model-b", 1), "another model");
    assert!(!reads(MODEL, 3), "other pools");
    let never = tickets.turned_for(id + 1, MODEL, 1);
    assert!(!never, "a number the file never issued");

    let own = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    let passed = tickets.admit(&own, spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert!(!reads(MODEL, 1), "the ticket left the file");
}

#[test]
fn a_turn_is_read_whichever_admission_its_request_is_named_for() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(tickets.turned_for(id, MODEL, 1), "by its model and pools");

    let renamed = Asked {
        ticket: Some(id),
        admission: "renamed",
        ..asked(-100, 1)
    };
    let passed = tickets.admit(&renamed, spec.pool(), &spec, now);
    assert!(
        matches!(passed, Admitted::Passed { .. }),
        "the file passes the turn: {passed:?}"
    );
}

#[test]
fn a_gateways_ticket_reads_as_its_requests_own_waiting_and_turned() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let (north, south) = (GatewayId(7), GatewayId(8));
    let theirs = Asked {
        gateway: north,
        ..asked(-100, 1)
    };
    let id = held(tickets.admit(&theirs, spec.pool(), &spec, now));
    let reads =
        |gateway: GatewayId, admission: &str| tickets.own_for(id, gateway, admission, MODEL, 1);
    assert!(reads(north, ADMISSION), "it waits under its admission");
    assert!(!reads(north, "renamed"), "it waits under another one");
    assert!(!reads(south, ADMISSION), "another gateway, while it waits");
    let again = Asked {
        ticket: Some(id),
        ..theirs
    };
    let answered = tickets.admit(&again, spec.pool(), &spec, now);
    assert_eq!(held(answered), id, "the file answers the ticket again");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(reads(north, ADMISSION), "its own turn");
    assert!(reads(north, "renamed"), "a turn asks no admission's name");
    assert!(!reads(south, ADMISSION), "another gateway, behind its turn");
    let other = tickets.own_for(id, north, ADMISSION, "model-b", 1);
    assert!(!other, "another model");
    let wider = tickets.own_for(id, north, ADMISSION, MODEL, 3);
    assert!(!wider, "other pools");
}

#[test]
fn a_ticket_keeps_what_its_request_was_charged_as_cached_for_its_turn() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    tickets.charged_cached(id, 4_096);
    tickets.charged_cached(id + 1, 7);
    let reads = |model: &str, pools: u8| {
        tickets
            .turned_charged(id, ADMISSION, model, pools)
            .map(|(u, c, here, _)| (u, c, here))
    };
    assert_eq!(reads(MODEL, 1), None, "its turn has not come");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let under = tickets.turned_under(id, MODEL, 1).expect("its own turn");
    assert_eq!(reads(MODEL, 1), Some((under, 4_096, true)));
    assert_eq!(reads("model-b", 1), None, "another model");
    assert_eq!(reads(MODEL, 3), None, "other pools");
    assert_eq!(tickets.turned_charged(id + 1, ADMISSION, MODEL, 1), None);
}

#[test]
fn a_ticket_keeps_the_first_charge_of_its_request_until_one_has_a_cached_part() {
    use crate::{document::spec::RateLimitBy, engine::framework::limits::Limit};

    let limits = [Limit::new(RateLimitBy::Admission, None, Some(60), 1.0)];
    let charge = |tokens| Charged::first(&limits, 0, 1, 0, tokens);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let back = Asked {
        minted_under: PUT_BACK,
        ..asked(-100, 2)
    };
    let back = held(tickets.admit(&back, spec.pool(), &spec, now));
    let kept_by = |id| {
        let file = tickets.file.lock();
        let ticket = &file.tickets[&id];
        (ticket.charged, ticket.charged_cached)
    };
    let kept = || kept_by(id);
    tickets.charged(back, charge(10));
    assert_eq!(kept_by(back), (Charged::NONE, 0), "a put-back keeps none");
    let again = Charged::again(&limits, 0, 0, 10, true).holding(3);
    tickets.charged(id, again);
    assert_eq!(kept(), (Charged::NONE, 0), "a word made again is no charge");
    tickets.charged(id, charge(10));
    tickets.charged(id, again);
    tickets.charged(id, charge(20));
    assert_eq!(kept(), (charge(10), 0), "a later ask's is not kept");
    tickets.charged(id, charge(20).holding(5));
    assert_eq!(kept(), (Charged::NONE, 5), "an estimate stands alone");
    tickets.charged(id, charge(20));
    tickets.charged(id, again);
    assert_eq!(kept(), (Charged::NONE, 5));
}

#[test]
fn a_ticket_filed_for_the_one_found_keeps_its_charge_under_the_same_spec_and_term() {
    use crate::{document::spec::RateLimitBy, engine::framework::limits::Limit};

    let limits = [Limit::new(RateLimitBy::Admission, None, Some(60), 1.0)];
    let charge = Charged::first(&limits, 0, 1, 0, 10);
    let gateway = GatewayId(7);
    found::keep(gateway, 5, Some((1, 2, charge)));
    let files = |id, number, term| found::filed_under(gateway, Some(id), number, term);
    assert_eq!(files(5, 1, 2), (2, charge));
    assert_eq!(files(5, 3, 2), (UNCHARGED, Charged::NONE), "a push");
    assert_eq!(files(5, 1, 4), (UNCHARGED, Charged::NONE), "a term");
    assert_eq!(files(6, 1, 2), (2, Charged::NONE), "another ticket");
}
