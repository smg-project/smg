use super::*;
use crate::service::controller::frame_decision::{self, FrameBuffers};

fn holds(steps: impl IntoIterator<Item = Step>) -> Bed {
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = 1;
    let load_limits = serde_json::json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests", "multiplier": 8 }] }] });
    let spec = holding_with(document, load_limits, StageRegistry::builtin());
    let bed = bed(Some(spec), true, (1, 8), steps);
    let mut workers = BTreeSet::new();
    for id in 7..=9 {
        let fills = at_the_engine(&bed, held_frame(id, None));
        let pick = fills.pick().expect("an idle worker has room");
        let target = pick.targets.first().expect("the pick names a worker");
        assert!(workers.insert(target.id), "one filler per worker");
    }
    bed
}

fn held_frame(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame(id, u64::from(id));
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.ticket = ticket;
    frame.holds_requests = true;
    frame
}

fn ticket_of(decision: &Decision) -> u64 {
    match decision {
        Decision::Queue(queue) => queue.ticket,
        other => panic!("no ticket: {other:?}"),
    }
}

fn at_the_engine(bed: &Bed, frame: proto::DecideRequest) -> Decision {
    let request = checked(frame);
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let decided = store.deciding(|world| {
        frame_decision::decide(store, world, objects, &taken, &mut frames, &loads, &own)
    });
    decided.expect("the engine decides").0
}

fn at_work(bed: &Bed) -> Deciding {
    let mut decider = deciding(bed);
    decider.working = Some(bed.store.at_work());
    decider
}

#[test]
fn a_ticket_whose_answer_leaves_as_busy_is_given_up() {
    let bed = holds([Duration::ZERO, FENCED].map(Step::At));
    let mut decider = at_work(&bed);
    let busy = decider.answer(checked(held_frame(1, None)), GATEWAY, bed.script.taken);
    assert!(matches!(busy, wire::Decided::Frame(_)), "{busy:?}");
    let next = ticket_of(&at_the_engine(&bed, held_frame(2, None)));
    let again = at_the_engine(&bed, held_frame(1, Some(next - 1)));
    assert_eq!(ticket_of(&again), next + 1, "the first was given up");
}

#[test]
fn a_ticket_whose_answer_no_stream_took_is_given_up_and_a_stated_one_stands() {
    let bed = holds([]);
    let mut decider = at_work(&bed);
    let first = ticket_of(&at_the_engine(&bed, held_frame(1, None)));
    assert_eq!(first >> LeaseId::MINTED_UNDER, 1, "under the bed's term");
    let again = decider.answer(
        checked(held_frame(1, Some(first))),
        GATEWAY,
        bed.script.taken,
    );
    let stated = matches!(again, wire::Decided::Decision { minted: None, .. });
    assert!(stated, "the frame's own ticket: {again:?}");
    decider.unsent(GATEWAY, again);
    let stands = at_the_engine(&bed, held_frame(1, Some(first)));
    assert_eq!(ticket_of(&stands), first, "a stated ticket stands");

    let anew = decider.answer(checked(held_frame(2, None)), GATEWAY, bed.script.taken);
    let wire::Decided::Decision {
        minted: Some(ticket),
        ..
    } = anew
    else {
        panic!("a queue answer that minted its ticket: {anew:?}");
    };
    assert_eq!(ticket, first + 1);
    decider.unsent(GATEWAY, anew);
    let gone = at_the_engine(&bed, held_frame(2, Some(ticket)));
    assert_eq!(
        ticket_of(&gone),
        ticket + 1,
        "the unheard ticket was given up"
    );
}
