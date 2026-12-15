//! The registry wildcard covers every worker of the requested role across models. A model name
//! limits that role to workers serving the model. An unserved name gives the decision no list.

use smg_worker::UNKNOWN_MODEL_ID;

use super::*;

const SECOND: &str = "model-b";

const NOBODY: &str = "model-nobody";

fn stating(mut frame: proto::DecideRequest, model: &str) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    model.clone_into(&mut facts.model);
    frame
}

/// Count alternates too. Every frame must yield a pick.
fn singles_named(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: impl Fn(u8) -> proto::DecideRequest,
) -> BTreeSet<WorkerId> {
    let now = Instant::now();
    let mut named = BTreeSet::new();
    for n in 1..=64 {
        let answer = served(store, objects, frame(n), GATEWAY, (now, now), None);
        let Decision::Pick(pick) = &answer else {
            panic!("frame {n} is answered no pick: {answer:?}");
        };
        named.extend(pick.targets.as_slice().iter().map(|target| target.id));
    }
    named
}

/// The prefill and decode arrays both follow model order (`PAIRED`, `SECOND`).
fn two_paired_models() -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    [WorkerId; 2],
    [WorkerId; 2],
) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let first = |name: &str, role| side_member(&store, &objects, name, role, None);
    let second = |name: &str, role| ready(&store, &objects, name, SECOND, role, WireModes::HTTP);
    let prefills = [first("p0", Role::Prefill), second("p1", Role::Prefill)];
    let decodes = [first("d0", Role::Decode), second("d1", Role::Decode)];
    (store, objects, prefills, decodes)
}

/// The host sends no prompt for an unread body and prompt blocks for a parsed one with no model.
#[test]
fn a_frame_that_states_the_wildcard_is_decided_over_every_single_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    // Three singles of the first model, and a worker of each other role.
    let (firsts, _) = fleet(&store, &objects);
    let second = |name: &str| {
        ready(
            &store,
            &objects,
            name,
            SECOND,
            Role::Single,
            WireModes::NONE,
        )
    };
    let seconds = [second("x0"), second("x1")];
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let every: BTreeSet<WorkerId> = firsts.iter().chain(&seconds).copied().collect();
    let unread = |n: u8| frame_for(UNKNOWN_MODEL_ID, n, u64::from(n));
    assert_eq!(singles_named(&store, &objects, unread), every);
    let read = |n: u8| {
        let mut frame = unread(n);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.block_hashes = (1..=8).collect();
        facts.prompt_tokens = 8 * 16;
        frame
    };
    assert_eq!(singles_named(&store, &objects, read), every);
    let named = |model: &'static str| {
        singles_named(&store, &objects, |n| frame_for(model, n, u64::from(n)))
    };
    assert_eq!(named(MODEL), firsts.iter().copied().collect());
    assert_eq!(named(SECOND), BTreeSet::from(seconds));
}

#[test]
fn a_frame_that_states_a_name_nobody_serves_is_shed_over_no_list() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let now = Instant::now();
    let asked = |model: &str| {
        let frame = frame_for(model, 1, 1);
        shed_of(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    let over_none = Some((ShedReason::NoEndpoints, "none"));
    assert_eq!(asked(UNKNOWN_MODEL_ID), over_none, "no worker stands");
    fleet(&store, &objects);
    assert_eq!(asked(NOBODY), over_none, "beside the fleet");
    assert_eq!(
        asked(UNKNOWN_MODEL_ID),
        None,
        "the wildcard names the fleet"
    );
}

/// With the wildcard, the prefill and decode may serve different models.
#[test]
fn a_pairs_frame_that_states_the_wildcard_is_decided_over_every_side_worker() {
    let (store, objects, prefills, decodes) = two_paired_models();
    let now = Instant::now();
    let named = |model: &str| -> BTreeSet<(WorkerId, WorkerId)> {
        let mut named = BTreeSet::new();
        for n in 1..=64 {
            let frame = stating(at_prefill(n, WireModes::NONE, None), model);
            let answer = served_pair(&store, &objects, frame, GATEWAY, now);
            let Decision::Pick(pick) = &answer else {
                panic!("frame {n} for {model} is answered no pick: {answer:?}");
            };
            let pairs = pairs_of(&answer);
            assert_eq!(pairs.len(), pick.targets.len(), "a decode a target");
            named.extend(pairs);
        }
        named
    };
    let every = prefills
        .iter()
        .flat_map(|&p| decodes.iter().map(move |&d| (p, d)));
    let every: BTreeSet<(WorkerId, WorkerId)> = every.collect();
    assert_eq!(named(UNKNOWN_MODEL_ID), every);
    assert_eq!(named(PAIRED), BTreeSet::from([(prefills[0], decodes[0])]));
    assert_eq!(named(SECOND), BTreeSet::from([(prefills[1], decodes[1])]));
}

#[test]
fn a_decode_call_that_states_the_wildcard_is_decided_over_every_decode() {
    let (store, objects, prefills, decodes) = two_paired_models();
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    let held = prefills[0];
    let named = |model: &str| -> BTreeSet<(WorkerId, WorkerId)> {
        let mut named = BTreeSet::new();
        for n in 1..=32 {
            let frame = stating(at_call(n, LeaseId(1), WireModes::NONE, None), model);
            let (asked, given) = ((GATEWAY, now), (&unread, None));
            let answer = served_call(&store, &objects, frame, asked, (held, None), given);
            let Decision::Pick(pick) = &answer else {
                panic!("call {n} for {model} is answered no pick: {answer:?}");
            };
            let pairs = pairs_of(&answer);
            assert_eq!(pairs.len(), pick.targets.len(), "a decode a target");
            named.extend(pairs);
        }
        named
    };
    let every: BTreeSet<(WorkerId, WorkerId)> = decodes.iter().map(|&d| (held, d)).collect();
    assert_eq!(named(UNKNOWN_MODEL_ID), every);
    assert_eq!(named(PAIRED), BTreeSet::from([(held, decodes[0])]));
}
