//! The cases of a publication's reader of one gateway's standing vetoes by
//! worker id ([`StoreSnapshot::gateway_vetoes`]): what a veto written
//! through the store's door reads as.
//!
//! Every case reads the reader's answer as a worker's id with whether the
//! veto's hold stands, never as a row of a pool.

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

/// A standing veto whose hold stands.
fn hold(id: WorkerId) -> StandingVeto {
    StandingVeto { id, held: true }
}

/// A standing veto with no hold, or past its hold's end.
fn doubt(id: WorkerId) -> StandingVeto {
    StandingVeto { id, held: false }
}

/// What `world`'s reader hands `gateway` of `model`'s single pool at `now`.
fn read_of(
    world: &StoreSnapshot,
    model: &str,
    gateway: GatewayId,
    now: Instant,
) -> Vec<StandingVeto> {
    world
        .gateway_vetoes(model, Role::Single, gateway)
        .standing_at(now)
        .collect()
}

/// The reader's answer in the store's standing publication.
fn read(store: &MemoryStore, model: &str, gateway: GatewayId, now: Instant) -> Vec<StandingVeto> {
    store.with_snapshot(|world| read_of(world, model, gateway, now))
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
    assert_eq!(read(&store, MODEL, ASKER, t0), []);

    let until = t0 + 10 * S;
    doubted(&store, ASKER, ids[2], until, t0);
    doubted(&store, ASKER, ids[0], until, t0);
    let own = [doubt(ids[0]), doubt(ids[2])];
    assert_eq!(read(&store, MODEL, ASKER, t0), own);
    assert_eq!(read(&store, MODEL, OTHER, t0), []);

    doubted(&store, OTHER, ids[1], until, t0);
    assert_eq!(read(&store, MODEL, OTHER, t0), [doubt(ids[1])]);
    assert_eq!(read(&store, MODEL, ASKER, t0), own);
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
    let at = |now: Instant| read(&store, MODEL, ASKER, now);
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

/// A gateway that holds no veto in a pool reads none there, wherever its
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
                read(&store, MODEL, GatewayId(gateway), t0),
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
    assert_eq!(read(&store, MODEL, ASKER, until - MS), [hold(id)]);
    assert_eq!(noted(until - S), first + 1);
    assert_eq!(read(&store, MODEL, ASKER, until - MS), [doubt(id)]);
}

/// A worker of two pools is read in each pool's ask. A model the store
/// does not know and a role with no pool read nothing.
#[test]
fn a_worker_of_two_pools_is_read_in_each_pools_ask() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + S;
    let both = admit(
        &store,
        facts("http://a:8000", Role::Single, &["one", "two"]),
    );
    let one = admit(&store, facts("http://b:8000", Role::Single, &["one"]));
    store.gateway_veto(ASKER, both, Some(until));
    store.gateway_veto(ASKER, one, Some(until));
    let read_in = |model: &str| read(&store, model, ASKER, t0);
    assert!(read_in("one").contains(&hold(both)) && read_in("one").contains(&hold(one)));
    assert!(read_in("two").contains(&hold(both)));
    assert_eq!(read_in("three"), []);
    let prefills = store.with_snapshot(|world| {
        let vetoes = world.gateway_vetoes("one", Role::Prefill, ASKER);
        vetoes.standing_at(t0).count()
    });
    assert_eq!(prefills, 0);
}

/// A worker that lists a model twice has one place in that model's pool. A
/// veto written on it is read once there, and in the pool of the model it
/// lists behind the double too: a veto's write takes the worker's places
/// pool by pool, and a second place in one pool would end it there. A
/// membership build beside the standing veto reads it once as well.
#[test]
fn a_worker_that_lists_a_model_twice_is_read_once_in_each_pool() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + S;
    let twice = admit(
        &store,
        facts("http://a:8000", Role::Single, &["one", "one", "two"]),
    );
    store.gateway_veto(ASKER, twice, Some(until));
    let read_in = |model: &str| read(&store, model, ASKER, t0);
    assert_eq!(read_in("one"), [hold(twice)]);
    assert_eq!(read_in("two"), [hold(twice)]);
    // The build of one more member derives every run again.
    admit(&store, facts("http://b:8000", Role::Single, &["two"]));
    assert_eq!(read_in("one"), [hold(twice)]);
    assert_eq!(read_in("two"), [hold(twice)]);
}

/// A worker's places stand by pool whatever order it lists its models
/// in. Two workers list two models in opposite orders, so one of them
/// meets the pools against their order: a veto written on each is read
/// in both pools.
#[test]
fn a_worker_that_lists_its_models_against_the_pools_order_is_read_in_each_pool() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + S;
    let forth = admit(
        &store,
        facts("http://a:8000", Role::Single, &["one", "two"]),
    );
    let back = admit(
        &store,
        facts("http://b:8000", Role::Single, &["two", "one"]),
    );
    store.gateway_veto(ASKER, forth, Some(until));
    store.gateway_veto(ASKER, back, Some(until));
    let read_in = |model: &str| read(&store, model, ASKER, t0);
    for model in ["one", "two"] {
        let read = read_in(model);
        assert_eq!(read.len(), 2, "{model}: {read:?}");
        assert!(read.contains(&hold(forth)) && read.contains(&hold(back)));
    }
}

/// A model listed twice with another between is one place in its pool: a
/// veto written on the worker is read once there, through its own write
/// and through a membership build beside it.
#[test]
fn a_worker_that_lists_a_model_twice_with_another_between_is_read_once_in_each_pool() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + S;
    let twice = admit(
        &store,
        facts("http://a:8000", Role::Single, &["one", "two", "one"]),
    );
    store.gateway_veto(ASKER, twice, Some(until));
    let read_in = |model: &str| read(&store, model, ASKER, t0);
    assert_eq!(read_in("one"), [hold(twice)]);
    assert_eq!(read_in("two"), [hold(twice)]);
    // The build of one more member derives every run again.
    admit(&store, facts("http://b:8000", Role::Single, &["two"]));
    assert_eq!(read_in("one"), [hold(twice)]);
    assert_eq!(read_in("two"), [hold(twice)]);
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
    assert_eq!(read(&store, MODEL, ASKER, t0), all);

    let revision = store.get(leaving).expect("the row").revision;
    store.remove(leaving, revision).expect("removed");
    store.publish_now();
    assert_eq!(
        read(&store, MODEL, ASKER, t0),
        [doubt(ending), doubt(staying)]
    );

    // A window's publication at the first veto's end takes its entry out:
    // an ask dated before that end reads it no more. A registration left
    // the build that publication pays.
    store.upsert(facts("http://d:8000", Role::Single, &[MODEL]));
    store.publish(soon);
    assert_eq!(read(&store, MODEL, ASKER, t0), [doubt(staying)]);

    store.drop_gateways(&[ASKER]);
    assert_eq!(read(&store, MODEL, ASKER, t0), []);
    assert_eq!(read(&store, MODEL, OTHER, t0), [doubt(staying)]);
}

/// A veto written inside its worker's registration window stands, in the
/// world its write leaves, in each pool the worker's row names: here one.
/// The door pays the build the worker's join left owed ahead of the veto's
/// publication, whatever the window: here a timed publication opened one
/// that ends an hour on. The build lists every member that waited: a veto
/// on the second of them pays none. A veto on a worker a world lists and a
/// clearing pay none either: the build stays owed.
#[test]
fn a_veto_written_inside_its_workers_registration_window_pays_the_owed_build_once() {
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
    store.gateway_veto(ASKER, first, None);
    assert_eq!(state(), (0, true, 2), "neither asks for the build");
    assert_eq!(read(&store, MODEL, ASKER, t0), [hold(listed)]);

    store.gateway_veto(ASKER, first, Some(until));
    assert_eq!(state(), (1, false, 0), "the first veto inside the window");
    doubted(&store, ASKER, second, until, t0);
    assert_eq!(state(), (1, false, 0), "the second pays none");
    let mut vetoed = [hold(listed), hold(first), doubt(second)];
    vetoed.sort_unstable_by_key(|veto| veto.id);
    assert_eq!(read(&store, MODEL, ASKER, t0), vetoed);
}

/// A listed worker written again under its id with one more model stands in
/// that model's pool when the write returns, under each veto that stands on
/// it: the write pays its own build. A veto written behind the write stands
/// in the new pool too, and pays no build. A write in place that adds no
/// model and takes none off leaves its build owed.
#[test]
fn a_write_in_place_that_adds_a_model_pays_its_build_and_carries_the_vetoes() {
    const ADDED: &str = "model-b";
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + 3_600 * S;
    let key = "http://a:8000";
    let id = member(&store, key);
    store.gateway_veto(ASKER, id, Some(until));
    assert_eq!(read(&store, MODEL, ASKER, t0), [hold(id)]);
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
        models: vec![MODEL.to_owned(), ADDED.to_owned()],
        ..refreshed
    };
    assert_eq!(store.upsert(added), in_place);
    assert_eq!(state(), (1, false), "the write that adds a model pays");
    assert_eq!(
        read(&store, ADDED, ASKER, t0),
        [hold(id)],
        "a veto that stood"
    );

    store.gateway_veto(ASKER, id, None);
    assert_eq!(read(&store, ADDED, ASKER, t0), []);
    store.gateway_veto(ASKER, id, Some(until));
    assert_eq!(state(), (1, false), "a veto behind the write pays none");
    assert_eq!(read(&store, MODEL, ASKER, t0), [hold(id)]);
    assert_eq!(
        read(&store, ADDED, ASKER, t0),
        [hold(id)],
        "a veto behind it"
    );
}

/// The write pays for the model it names whatever else it changes, and by
/// the names it lists, not by their count: one that puts a new name in a
/// doubled name's place, then one that widens its worker too.
#[test]
fn a_model_named_in_place_pays_in_a_doubles_place_and_under_a_new_width() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let until = t0 + 3_600 * S;
    let key = "http://a:8000";
    let id = admit(&store, facts(key, Role::Single, &["one", "one"]));
    store.gateway_veto(ASKER, id, Some(until));
    let builds = store.membership_builds();
    let state = || {
        let built = store.membership_builds() - builds;
        (built, store.publish_due().is_some())
    };

    // The list keeps its length: the second `one` gives its place to `two`.
    let swapped = facts(key, Role::Single, &["one", "two"]);
    let in_place = MembershipChange::Relabelled { id };
    assert_eq!(store.upsert(swapped.clone()), in_place);
    assert_eq!(state(), (1, false), "a new name in a double's place");
    assert_eq!(read(&store, "two", ASKER, t0), [hold(id)]);

    // The width moves with the third model.
    let wider = WorkerFacts {
        dp_size: 2,
        models: vec!["one".to_owned(), "two".to_owned(), "three".to_owned()],
        ..swapped
    };
    assert_eq!(store.upsert(wider), MembershipChange::Resized { id });
    assert_eq!(state(), (2, false), "a new name under a new width");
    assert_eq!(read(&store, "three", ASKER, t0), [hold(id)]);
}

/// A pool names a worker another gateway alone reaches, and a gateway can
/// veto it. The reader hands the veto: its caller passes over a worker its
/// own list does not hold.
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
    assert_eq!(read(&store, MODEL, ASKER, t0), vetoed);
}
