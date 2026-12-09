//! The prefill side's shed under each order of the hard filters. A route's
//! rule can narrow the lists before the call answers.
//!
//! A worker is written as in the pair's rows
//! ([`rows`](super::super::pair::rows)): `o` under its thresholds, `v`
//! over them and `u` not ready, `+` where the rule takes it and `-` where
//! it refuses it, and `x` where it pairs with nobody. One encoder stands
//! open and serves every prefill, and every decode takes images.

use super::{
    super::pair::rows::{partners, stated},
    *,
};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// The encode document with a binding that sheds or steers. The prefill
/// profile can put its overload veto ahead of its health stage.
fn under(veto_first: bool, sheds: bool) -> &'static InProcess {
    let mut document = fewest(DecodePick::default());
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: sheds,
            ..OverloadSpec::default()
        });
    }
    let prefill = document.profiles.get_mut("prefill");
    let filters = &mut prefill.expect("the prefill profile").filter;
    assert_eq!(filters[0].name(), "healthy");
    assert_eq!(filters[1].name(), "has-capacity");
    if veto_first {
        filters.swap(0, 1);
    }
    hearing(document).0
}

/// The request a state asks over its lists.
#[derive(Clone, Copy, Debug)]
enum Asks {
    /// An encode request with one item: the encode pass is laid for it.
    Item,
    /// An encode request with no item, whose decode must take images.
    Image,
    /// An encode request with no item that states references beside an
    /// image: the two together lay the pass.
    Pixels,
    /// A pair's request, over the pair's two lists.
    Pair,
    /// A pair's request that states a runtime, which every worker of its
    /// two lists states too. The demand leaves both lists whole, and the
    /// pair's decision is handed no part: the request is answered as
    /// [`Self::Pair`] is.
    Demand,
}

/// The shed a state expects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Told {
    /// A shed as saturated under the overload veto, for the prefill side.
    Saturated,
    /// A shed with no endpoint under the health stage, for the prefill
    /// side.
    NotReady,
    /// A shed with no endpoint under `partnered`, for the prefill side.
    Unpaired,
}

/// The lists, request, route's rule, binding and hard filter order
/// for one expected shed.
struct State {
    name: &'static str,
    prefills: &'static str,
    decodes: &'static str,
    asks: Asks,
    ruled: bool,
    sheds: bool,
    veto_first: bool,
    told: Told,
}

const fn state(
    name: &'static str,
    lists: (&'static str, &'static str),
    asks: Asks,
    ruled: bool,
    told: Told,
) -> State {
    State {
        name,
        prefills: lists.0,
        decodes: lists.1,
        asks,
        ruled,
        sheds: true,
        veto_first: false,
        told,
    }
}

/// States with a mix of readiness, overload, partner classes and route rules.
const STATES: [State; 17] = [
    state(
        "an item; the rule's prefill pairs with nobody",
        ("v- v+x", "o+"),
        Asks::Item,
        true,
        Told::Saturated,
    ),
    state(
        "an image need; the same lists",
        ("v- v+x", "o+"),
        Asks::Image,
        true,
        Told::Saturated,
    ),
    state(
        "references beside an image; the same lists",
        ("v- v+x", "o+"),
        Asks::Pixels,
        true,
        Told::Saturated,
    ),
    state(
        "an item; the rule's overloaded prefill pairs",
        ("v- v+", "o+"),
        Asks::Item,
        true,
        Told::Saturated,
    ),
    state(
        "an item; one overloaded prefill",
        ("v+", "o+"),
        Asks::Item,
        false,
        Told::Saturated,
    ),
    state(
        "a hard demand; one overloaded prefill",
        ("v+", "o+"),
        Asks::Demand,
        false,
        Told::Saturated,
    ),
    state(
        "a pair; one overloaded prefill",
        ("v+", "o+"),
        Asks::Pair,
        false,
        Told::Saturated,
    ),
    state(
        "a pair; the one prefill is not ready",
        ("u+", "o+"),
        Asks::Pair,
        false,
        Told::NotReady,
    ),
    state(
        "an item; the one prefill is not ready",
        ("u+", "o+"),
        Asks::Item,
        false,
        Told::NotReady,
    ),
    state(
        "a hard demand; a prefill not ready beside one over",
        ("u+ v+", "o+"),
        Asks::Demand,
        false,
        Told::Saturated,
    ),
    state(
        "an item; a prefill not ready beside one over",
        ("u+ v+", "o+"),
        Asks::Item,
        false,
        Told::Saturated,
    ),
    State {
        sheds: false,
        ..state(
            "a pair that steers; no decode is ready",
            ("v+ u+", "u+"),
            Asks::Pair,
            false,
            Told::Unpaired,
        )
    },
    State {
        veto_first: true,
        ..state(
            "a hard demand, the veto first; one prefill not ready beside one over",
            ("u+ v+", "o+"),
            Asks::Demand,
            false,
            Told::Saturated,
        )
    },
    State {
        sheds: false,
        veto_first: true,
        ..state(
            "a pair that steers, the veto first; no decode is ready",
            ("v+ u+", "u+"),
            Asks::Pair,
            false,
            Told::NotReady,
        )
    },
    state(
        "an item; the rule's unready prefill beside one over",
        ("u+ v-", "o+"),
        Asks::Item,
        true,
        Told::NotReady,
    ),
    state(
        "a pair; the rule's unready prefill beside one that stands",
        ("u+ o-", "o+"),
        Asks::Pair,
        true,
        Told::NotReady,
    ),
    state(
        "a hard demand; the one prefill is not ready",
        ("u+", "o+"),
        Asks::Demand,
        false,
        Told::NotReady,
    ),
];

/// The rule takes neither prefill. Both filter orders give the same shed
/// and ask the rule of the same workers.
const RULED: [(State, &str); 2] = [
    (
        state(
            "a hard demand; the rule takes no prefill",
            ("u- v-", "o+"),
            Asks::Demand,
            true,
            Told::Saturated,
        ),
        "p0 p1",
    ),
    (
        State {
            veto_first: true,
            ..state(
                "the same demand and rule, the veto first",
                ("u- v-", "o+"),
                Asks::Demand,
                true,
                Told::Saturated,
            )
        },
        "p0 p1",
    ),
];

/// Engines by hard filter order, then by whether the binding sheds.
type Engines = [[&'static InProcess; 2]; 2];

fn engines() -> Engines {
    [false, true].map(|veto_first| [false, true].map(|sheds| under(veto_first, sheds)))
}

/// The answer of [`heard`].
fn told(engines: Engines, state: &State) -> Told {
    heard(engines, state).0
}

/// What the engine of `engines` for the state's order of the two vetoes
/// and for its binding answers `state`, and the workers the call asked
/// the state's rule of, in the call's order: `p0` names the first
/// prefill and `d0` the first decode. An answer of no shape of [`Told`]
/// stops the case there, with the state's name, and so does a fault of
/// the engine.
fn heard(engines: Engines, state: &State) -> (Told, String) {
    let engine = engines[usize::from(state.veto_first)][usize::from(state.sheds)];
    let (prefills, decodes) = (stated(state.prefills), stated(state.decodes));
    let mut three = Three::of([prefills.len(), decodes.len(), 1], |list, _| list == 1);
    three.partners = partners(&prefills, &decodes);
    let demanded = matches!(state.asks, Asks::Demand);
    if demanded {
        for list in [0, 1] {
            let runtime = |_: &Arc<dyn Worker>| {
                let mut facts = FixedFacts {
                    vision: list == 1,
                    ..FixedFacts::default()
                };
                facts.demands.runtime = 2;
                facts
            };
            let workers = Arc::clone(&three.workers[list]);
            three.published[list] = PublishedList::with_facts(workers, runtime);
        }
    }
    // Each worker of the two lists under the name its ask is told by,
    // and the workers the rule takes.
    let (mut names, mut taken) = (Vec::new(), Vec::new());
    for (list, workers) in [&prefills, &decodes].into_iter().enumerate() {
        for (at, worker) in workers.iter().enumerate() {
            worker.set(three.workers[list][at].as_ref());
            let id = three.id(list, at);
            names.push((id, format!("{}{at}", ["p", "d"][list])));
            if worker.taken {
                taken.push(id);
            }
        }
    }
    let whom = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        whom.borrow_mut().push(id);
        taken.contains(&id)
    };
    let classes = vec![1; prefills.len()];
    let lists = three.lists((&[PLAIN], &classes));
    let items = match state.asks {
        Asks::Item => Some(&KEYS[..]),
        Asks::Image | Asks::Pixels => Some(&[][..]),
        Asks::Pair | Asks::Demand => None,
    };
    let pixels = matches!(state.asks, Asks::Pixels);
    let asked = match items {
        Some(keys) => asking(
            lists,
            EncodeItems {
                keys,
                decode_images: matches!(state.asks, Asks::Image),
                references: pixels,
                ..EncodeItems::default()
            },
        ),
        None => PlaceRequest::of(MODEL, WorkerLists::Pair(lists.pair)),
    };
    let request = PlaceRequest {
        admits: if state.ruled { Some(&admits) } else { None },
        media: MediaCounts {
            images: u16::from(pixels),
            ..MediaCounts::NONE
        },
        demands: Demands {
            runtime: if demanded { 2 } else { 0 },
            ..Demands::default()
        },
        ..asked
    };
    let answered = match engine.place(&request).map(drop) {
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            emptied_by: "has-capacity",
            side: Some(PairSide::Prefill),
            ..
        }) => Told::Saturated,
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "healthy",
            side: Some(PairSide::Prefill),
            ..
        }) => Told::NotReady,
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "partnered",
            side: Some(PairSide::Prefill),
            ..
        }) => Told::Unpaired,
        other => panic!("{}: answered {other:?}", state.name),
    };
    let faults = (engine.faults(), engine.unheard());
    assert_eq!(faults, (0, 0), "{}", state.name);
    // A worker of neither list is told by a mark of its own.
    let mut told = Vec::new();
    for id in whom.borrow().iter() {
        let name = names.iter().find(|(of, _)| of == id);
        told.push(name.map_or("?", |(_, name)| name.as_str()));
    }
    (answered, told.join(" "))
}

/// A shed names the side and stage for the workers the request may take.
#[test]
fn a_refused_prefill_sides_stage_is_read_in_its_filters_order() {
    let engines = engines();
    let answers = STATES.iter().map(|state| (state, told(engines, state)));
    let parted = answers.filter(|(state, answer)| *answer != state.told);
    let parted: Vec<_> = parted
        .map(|(state, answer)| format!("{}: {answer:?}", state.name))
        .collect();
    assert!(parted.is_empty(), "{parted:#?}");
}

/// A hard demand that every worker meets leaves the route's rule both
/// prefills to judge. The ready prefill is overloaded in both orders.
#[test]
fn a_routes_rule_behind_a_hard_demand_is_asked_of_both_prefills() {
    let engines = engines();
    for (state, asked) in &RULED {
        let expected = (state.told, (*asked).to_owned());
        assert_eq!(heard(engines, state), expected, "{}", state.name);
    }
}

/// A host's own filter that reads the request's ring. Shown a ring that
/// holds a worker and a place on it, it keeps the worker the walk from
/// the first such place reaches first, the key's owner. Shown no ring,
/// no place, or a ring that holds no worker, it keeps every row. At each
/// ask that shows it a ring and a place it notes the place it reads,
/// the first.
#[derive(Debug)]
struct KeysOwner(Arc<Mutex<Vec<u64>>>);

impl Filter for KeysOwner {
    fn name(&self) -> &'static str {
        "keys-owner"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        let (Some(ring), Some(&place)) = (facts.ring, facts.ring_positions.first()) else {
            return true;
        };
        self.0.lock().push(place);
        owner_at(ring, place).is_none_or(|owner| row.id == owner)
    }

    fn needs(&self) -> Needs {
        Needs {
            ring: true,
            ..Needs::default()
        }
    }
}

/// The worker a walk of `ring` from `place` reaches first, by the id its
/// address states. `None` on a ring that holds no worker.
fn owner_at(ring: &dyn LentRing, place: u64) -> Option<WorkerId> {
    let mut owner = None;
    ring.walk(place, &mut |address| {
        owner = Some(WorkerId::from_address(address));
        true
    });
    owner
}

/// The prefill filter sees the request's place on the ring. It names
/// the shed when the only prefill is not the key's owner.
#[test]
fn a_hosts_filter_that_reads_the_ring_names_the_prefill_shed() {
    let three = Three::of([1, 1, 1], |list, _| list == 1);
    let name = "keys-owner";
    let mut stages = StageRegistry::builtin();
    let shown = Arc::new(Mutex::new(Vec::new()));
    let noted = Arc::clone(&shown);
    let added = stages.filter(name, move || Box::new(KeysOwner(Arc::clone(&noted))));
    added.expect("a free name");
    let plain = "consistent_hashing";
    let mut document = PolicySpec::pair_presets(plain, plain).expect("the pair presets");
    let prefill = document.profiles.get_mut("prefill");
    let filters = &mut prefill.expect("the prefill profile").filter;
    filters.push(FilterSpec::Name(name.to_owned()));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filter")));
    // The ring holds the pair's two workers, and the walk from the key's
    // place reaches the decode first: the prefill is not the key's owner.
    let addresses = [0, 1].map(|list| three.workers[list][0].url().to_owned());
    let ring = Lent(Vec::from(addresses));
    let place = ring.position("conv-1");
    let owner = owner_at(&ring, place);
    assert_eq!(owner, Some(three.id(1, 0)), "the key's owner");
    let lists = three.lists((&[PLAIN], &[1]));
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.pair))
    };
    let named = match engine.place(&request).map(drop) {
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by,
            side: Some(PairSide::Prefill),
            ..
        }) => emptied_by,
        other => panic!("answered {other:?}"),
    };
    assert_eq!(named, name, "the stage that names the shed");
    // The filter noted a place, and each it noted is the request's own.
    let shown = shown.lock();
    let own = !shown.is_empty() && shown.iter().all(|&at| at == place);
    assert!(own, "the places the filter was shown: {shown:?}");
    assert_eq!(engine.faults(), 0, "no fault");
}
