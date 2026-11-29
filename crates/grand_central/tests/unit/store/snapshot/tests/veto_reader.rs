//! The cases of a publication's reader of one gateway's standing vetoes by
//! worker id ([`StoreSnapshot::gateway_vetoes`]): what a veto written
//! through the store's door reads as.
//!
//! The reader joins a gateway's run to a list of worker ids. Every case
//! but the last reads it over a list of the run's own workers, and states
//! the answer as a worker's id with whether the veto's hold stands: a
//! gateway's vetoes whole, whatever their workers serve. The last case
//! reads over lists that hold other workers too.

use std::time::{Duration, Instant};

use super::{super::StandingVeto, admit, facts, member, StoreSnapshot, ASKER, MODEL};
use crate::{
    engine::view::{Role, WorkerId},
    store::{
        GatewayId, HealthSink, LeasesStore, MembershipChange, MemoryStore, Reachability, VetoWrite,
        WorkerFacts,
    },
};

/// A gateway that asks beside [`ASKER`].
const OTHER: GatewayId = GatewayId(2);

const MS: Duration = Duration::from_millis(1);
const S: Duration = Duration::from_secs(1);

/// A standing veto as these cases state it: its worker's id, and whether
/// its hold stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Read {
    id: WorkerId,
    held: bool,
}

/// A standing veto whose hold stands.
fn hold(id: WorkerId) -> Read {
    Read { id, held: true }
}

/// A standing veto with no hold, or past its hold's end.
fn doubt(id: WorkerId) -> Read {
    Read { id, held: false }
}

/// What `world`'s reader hands `gateway` at `now` over a list of the
/// workers its run names, each at its place in the run. It reads as a
/// decision does, the run whole.
fn read_of(world: &StoreSnapshot, gateway: GatewayId, now: Instant) -> Vec<Read> {
    let run = world.gateway_vetoes(gateway);
    let listed: Vec<(WorkerId, u32)> = run.vetoes.iter().map(|&(id, _)| id).zip(0..).collect();
    let mut read = Vec::new();
    run.standing_among(&listed, now).for_each(|veto| {
        read.push(Read {
            id: listed[veto.place as usize].0,
            held: veto.held,
        });
    });
    read
}

/// The reader's answer in the store's standing publication.
fn read(store: &MemoryStore, gateway: GatewayId, now: Instant) -> Vec<Read> {
    store.with_snapshot(|world| read_of(world, gateway, now))
}

/// A veto with no hold, written through the door a controller writes by.
fn doubted(store: &MemoryStore, gateway: GatewayId, id: WorkerId, until: Instant, now: Instant) {
    let written = store.gateway_veto_noted(gateway, id, Some(until), None, false, now);
    assert_eq!(written, VetoWrite::Written);
}

/// A veto written through today's door is read under its worker's id by
/// the gateway that wrote it, and by no other. The ids ascend whatever the
/// order of the writes.
#[test]
fn a_veto_written_through_the_door_is_read_by_its_workers_id_for_its_gateway_alone() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let mut ids =
        ["http://a:8000", "http://b:8000", "http://c:8000"].map(|key| member(&store, key));
    ids.sort_unstable();
    // No veto stands in the store: nothing to read.
    assert_eq!(read(&store, ASKER, t0), []);

    let until = t0 + 10 * S;
    doubted(&store, ASKER, ids[2], until, t0);
    doubted(&store, ASKER, ids[0], until, t0);
    let own = [doubt(ids[0]), doubt(ids[2])];
    assert_eq!(read(&store, ASKER, t0), own);
    assert_eq!(read(&store, OTHER, t0), []);

    doubted(&store, OTHER, ids[1], until, t0);
    assert_eq!(read(&store, OTHER, t0), [doubt(ids[1])]);
    assert_eq!(read(&store, ASKER, t0), own);
}

/// A veto is read until its end and as held until its hold's end: at its
/// end's instant it stands no more, though the publication still holds its
/// entry. A hold noted past the veto's end is cut to it, and a veto told
/// with no kind holds whole.
#[test]
fn a_veto_is_read_until_its_end_and_held_until_its_holds_end() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let id = member(&store, "http://a:8000");
    let at = |now: Instant| read(&store, ASKER, now);
    let (hold_end, until) = (t0 + 2 * S, t0 + 5 * S);
    let written = store.gateway_veto_noted(ASKER, id, Some(until), Some(hold_end), false, t0);
    assert_eq!(written, VetoWrite::Written);
    assert_eq!(at(t0), [hold(id)]);
    assert_eq!(at(hold_end - MS), [hold(id)]);
    // From the hold's end to the veto's own the worker is doubted alone.
    assert_eq!(at(hold_end), [doubt(id)]);
    assert_eq!(at(until - MS), [doubt(id)]);
    assert_eq!(at(until), []);

    // A hold past the veto's end holds to that end and no longer.
    let later = until + 5 * S;
    let written = store.gateway_veto_noted(ASKER, id, Some(later), Some(later + 60 * S), false, t0);
    assert_eq!(written, VetoWrite::Written);
    assert_eq!(at(later - MS), [hold(id)]);
    assert_eq!(at(later), []);

    // The door that tells no kind: the whole veto holds.
    store.gateway_veto(ASKER, id, Some(until));
    assert_eq!(at(until - MS), [hold(id)]);
    assert_eq!(at(until), []);

    let written = store.gateway_veto_noted(ASKER, id, None, None, false, t0);
    assert_eq!(written, VetoWrite::Written);
    assert_eq!(at(t0), []);
}

/// A gateway that holds no veto reads none, wherever its
/// id falls among the gateways that hold one: under the first, between two
/// and above the last. It never reads another gateway's run, and a holder
/// reads its own. The even ids hold a veto. Up to two holders are asked at
/// the two ends alone, more are walked to from the nearer end by strides,
/// and 161 are found by search.
#[test]
fn a_gateway_with_no_veto_reads_none_wherever_its_id_falls_among_the_holders() {
    for holders in [1, 2, 3, 9, 24, 161] {
        let store = MemoryStore::new();
        let t0 = Instant::now();
        let ids =
            ["http://a:8000", "http://b:8000", "http://c:8000"].map(|key| member(&store, key));
        let until = t0 + 10 * S;
        // The holders veto three workers by turns: a holder's neighbours
        // hold another worker's veto than its own.
        let vetoed = |holder: u64| ids[(holder / 2 % 3) as usize];
        for holder in (2..=2 * holders).step_by(2) {
            doubted(&store, GatewayId(holder), vetoed(holder), until, t0);
        }
        for gateway in 1..=2 * holders + 1 {
            let own = if gateway % 2 == 0 {
                vec![doubt(vetoed(gateway))]
            } else {
                Vec::new()
            };
            assert_eq!(
                read(&store, GatewayId(gateway), t0),
                own,
                "gateway {gateway} among {holders} holders"
            );
        }
    }
}

/// A hold noted past its veto's end is kept as that end. A veto noted again
/// with another hold past the same end changes neither end, so the store
/// publishes no world for it. A hold short of the end is another hold than
/// the one that stands, and its write is published.
#[test]
fn a_hold_noted_again_past_the_same_end_publishes_no_world() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let id = member(&store, "http://a:8000");
    let until = t0 + 5 * S;
    let noted = |hold_end: Instant| {
        let written = store.gateway_veto_noted(ASKER, id, Some(until), Some(hold_end), false, t0);
        assert_eq!(written, VetoWrite::Written);
        store.publications()
    };
    let first = noted(until + S);
    assert_eq!(noted(until + 60 * S), first);
    assert_eq!(noted(until), first);
    assert_eq!(read(&store, ASKER, until - MS), [hold(id)]);
    assert_eq!(noted(until - S), first + 1);
    assert_eq!(read(&store, ASKER, until - MS), [doubt(id)]);
}

/// A veto is read once by its gateway, whatever its worker serves: two
/// models, a model listed twice, another role, or no model. A membership
/// build beside the standing vetoes leaves each read once.
#[test]
fn a_veto_is_read_once_whatever_its_worker_serves() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + S;
    let mut ids = [
        facts("http://a:8000", Role::Single, &["one", "two"]),
        facts("http://b:8000", Role::Single, &["one", "two", "one"]),
        facts("http://c:8000", Role::Prefill, &["one"]),
        facts("http://d:8000", Role::Single, &[]),
    ]
    .map(|facts| admit(&store, facts));
    ids.sort_unstable();
    for id in ids {
        store.gateway_veto(ASKER, id, Some(until));
    }
    assert_eq!(read(&store, ASKER, t0), ids.map(hold));
    // The build of one more member: every veto stands on a member.
    admit(&store, facts("http://e:8000", Role::Single, &["two"]));
    assert_eq!(read(&store, ASKER, t0), ids.map(hold));
    assert_eq!(read(&store, OTHER, t0), []);
}

/// A veto that left is read no more: a departed worker's leaves with its
/// row, a dropped gateway's with the gateway, and one past its end at the
/// next window's publication.
#[test]
fn a_veto_that_left_is_read_no_more() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let mut ids =
        ["http://a:8000", "http://b:8000", "http://c:8000"].map(|key| member(&store, key));
    ids.sort_unstable();
    let [leaving, ending, staying] = ids;
    let (soon, until) = (t0 + 10 * S, t0 + 60 * S);
    doubted(&store, ASKER, leaving, until, t0);
    doubted(&store, ASKER, ending, soon, t0);
    doubted(&store, ASKER, staying, until, t0);
    doubted(&store, OTHER, staying, until, t0);
    let all = [doubt(leaving), doubt(ending), doubt(staying)];
    assert_eq!(read(&store, ASKER, t0), all);

    let revision = store.get(leaving).expect("the row").revision;
    store.remove(leaving, revision).expect("removed");
    store.publish_now();
    assert_eq!(read(&store, ASKER, t0), [doubt(ending), doubt(staying)]);

    // A window's publication at the first veto's end takes its entry out:
    // an ask dated before that end reads it no more. A registration left
    // the build that publication pays.
    store.upsert(facts("http://d:8000", Role::Single, &[MODEL]));
    store.publish(soon);
    assert_eq!(read(&store, ASKER, t0), [doubt(staying)]);

    store.drop_gateways(&[ASKER]);
    assert_eq!(read(&store, ASKER, t0), []);
    assert_eq!(read(&store, OTHER, t0), [doubt(staying)]);
}

/// A veto written inside its worker's registration window stands in the
/// world its write leaves, and pays no build: the build the worker's join
/// left owed stays owed, whatever the window. Here a timed publication
/// opened one that ends an hour on.
#[test]
fn a_veto_written_inside_its_workers_registration_window_stands_and_pays_no_build() {
    let store = MemoryStore::with_publish_window(3_600 * S);
    let t0 = Instant::now();
    let until = t0 + S;
    let join = |key: &str| store.upsert(facts(key, Role::Single, &[MODEL])).id();
    // A timed publication lists the first member and opens the window.
    let listed = join("http://a:8000");
    store.publish(Instant::now());
    assert_eq!(store.filed_members(), 0, "the timed publication built");
    // Two joins behind it: their build is owed, and no world lists either.
    let (first, second) = (join("http://b:8000"), join("http://c:8000"));
    let builds = store.membership_builds();
    let state = || {
        let built = store.membership_builds() - builds;
        (built, store.publish_due().is_some(), store.filed_members())
    };
    assert_eq!(state(), (0, true, 2));

    store.gateway_veto(ASKER, listed, Some(until));
    store.gateway_veto(ASKER, first, Some(until));
    doubted(&store, ASKER, second, until, t0);
    assert_eq!(state(), (0, true, 2), "no veto asks for the build");
    let mut vetoed = [hold(listed), hold(first), doubt(second)];
    vetoed.sort_unstable_by_key(|veto| veto.id);
    assert_eq!(read(&store, ASKER, t0), vetoed);
    // The owed build, paid by an ask, keeps each: its worker is a member.
    store.publish_now();
    assert_eq!(state(), (1, false, 0));
    assert_eq!(read(&store, ASKER, t0), vetoed);
}

/// A listed worker written again under its id with one more model leaves
/// its build owed, as a refresh does, and the veto that stands on it is
/// read as before: a veto names its worker, not a model. A decision in
/// flight across the write holds the world it took before it, and reads
/// the veto there too.
#[test]
fn a_write_in_place_that_adds_a_model_owes_its_build_and_keeps_its_veto() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + 3_600 * S;
    let key = "http://a:8000";
    let id = member(&store, key);
    store.gateway_veto(ASKER, id, Some(until));
    assert_eq!(read(&store, ASKER, t0), [hold(id)]);
    let builds = store.membership_builds();
    let state = || {
        let built = store.membership_builds() - builds;
        (built, store.publish_due().is_some())
    };
    let in_place = MembershipChange::Relabelled { id };

    let refreshed = WorkerFacts {
        max_running: Some(8),
        ..facts(key, Role::Single, &[MODEL])
    };
    assert_eq!(store.upsert(refreshed.clone()), in_place);
    assert_eq!(state(), (0, true), "a refresh owes its build");

    let added = WorkerFacts {
        models: vec![MODEL.to_owned(), "model-b".to_owned()],
        ..refreshed
    };
    let before = store.snapshot();
    assert_eq!(store.upsert(added), in_place);
    assert_eq!(state(), (0, true), "so does the write that adds a model");
    assert_eq!(read(&store, ASKER, t0), [hold(id)], "a veto that stood");
    assert_eq!(read_of(&before, ASKER, t0), [hold(id)], "in flight");

    store.gateway_veto(ASKER, id, None);
    assert_eq!(read(&store, ASKER, t0), []);
    store.gateway_veto(ASKER, id, Some(until));
    assert_eq!(state(), (0, true), "a veto behind the write pays none");
    assert_eq!(read(&store, ASKER, t0), [hold(id)], "a veto behind it");
}

/// A gateway can veto a worker another gateway alone reaches. The reader
/// hands the veto: its caller passes over a worker its own list does not
/// hold.
#[test]
fn a_veto_on_a_worker_its_gateway_does_not_reach_is_read() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + S;
    let register = |key: &str, reachable_from: Reachability| {
        admit(
            &store,
            WorkerFacts {
                reachable_from,
                ..facts(key, Role::Single, &[MODEL])
            },
        )
    };
    let open = register("http://a:8000", Reachability::Any);
    let theirs = register("http://b:8000", Reachability::Gateway(OTHER));
    store.gateway_veto(ASKER, open, Some(until));
    store.gateway_veto(ASKER, theirs, Some(until));
    let mut vetoed = [hold(open), hold(theirs)];
    vetoed.sort_unstable_by_key(|veto| veto.id);
    assert_eq!(read(&store, ASKER, t0), vetoed);
}

/// The reader joins a run to a list by worker id. It hands the vetoes on
/// the list's own workers, each by its place there, and passes over every
/// other, wherever it falls among the list's ids. A veto a call and the
/// run whole answer alike, and so do the whole read's two ways, a walk of
/// the ids and a search for each veto: the rounds hold lists short of, and
/// long past, the ids a veto where it turns to a search.
#[test]
fn a_run_is_joined_to_a_list_by_worker_id_whatever_the_list_holds() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + S;
    let mut ids: Vec<WorkerId> = (0..200)
        .map(|n| {
            let key = format!("http://w{n}:8000");
            admit(&store, facts(&key, Role::Single, &[MODEL]))
        })
        .collect();
    ids.sort_unstable();
    // A round: a gateway of its own vetoes every `vetoed`-th worker in id
    // order, and reads over every `listed`-th from the second on.
    let rounds = [(1, 1), (1, 7), (3, 2), (7, 1), (67, 1), (67, 3), (199, 1)];
    for (round, (vetoed, listed)) in (10..).zip(rounds) {
        let gateway = GatewayId(round);
        let mut on = Vec::new();
        for (nth, &id) in ids.iter().enumerate().step_by(vetoed) {
            let held = nth % 2 == 0;
            if held {
                store.gateway_veto(gateway, id, Some(until));
            } else {
                doubted(&store, gateway, id, until, t0);
            }
            on.push((id, held));
        }
        let list: Vec<(WorkerId, u32)> = ids
            .iter()
            .copied()
            .skip(1)
            .step_by(listed)
            .zip(0..)
            .collect();
        let by_search: Vec<StandingVeto> = on
            .iter()
            .filter_map(|&(id, held)| {
                let at = list.binary_search_by_key(&id, |&(of, _)| of).ok()?;
                Some(StandingVeto {
                    place: list[at].1,
                    held,
                })
            })
            .collect();
        let (by_call, whole) = store.with_snapshot(|world| {
            let run = world.gateway_vetoes(gateway);
            let mut among = run.standing_among(&list, t0);
            let by_call: Vec<StandingVeto> = std::iter::from_fn(|| among.next()).collect();
            let mut whole = Vec::new();
            run.standing_among(&list, t0)
                .for_each(|veto| whole.push(veto));
            (by_call, whole)
        });
        let round = format!("every {vetoed} vetoed, every {listed} listed");
        assert_eq!(by_call, by_search, "a veto a call: {round}");
        assert_eq!(whole, by_search, "the run whole: {round}");
        // Over no list, and for a gateway with no veto, nothing is handed
        // either way.
        let none: Vec<StandingVeto> = store.with_snapshot(|world| {
            let (run, other) = (world.gateway_vetoes(gateway), world.gateway_vetoes(OTHER));
            let mut read = Vec::new();
            read.extend(run.standing_among(&[], t0).next());
            read.extend(other.standing_among(&list, t0).next());
            run.standing_among(&[], t0).for_each(|veto| read.push(veto));
            other
                .standing_among(&list, t0)
                .for_each(|veto| read.push(veto));
            read
        });
        assert_eq!(none, []);
    }
}
