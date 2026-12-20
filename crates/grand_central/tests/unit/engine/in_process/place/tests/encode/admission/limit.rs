use super::{
    super::pair::rows::{partners, stated},
    *,
};

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

const LIMIT_LAST: [[&str; 3]; 2] = [
    ["healthy", "not-overloaded", "has-capacity"],
    ["not-overloaded", "healthy", "has-capacity"],
];

const LIMIT_FIRST: [[&str; 3]; 2] = [
    ["has-capacity", "healthy", "not-overloaded"],
    ["has-capacity", "not-overloaded", "healthy"],
];

fn under(order: [&'static str; 3], sheds: bool) -> &'static InProcess {
    let mut document = fewest(DecodePick::default());
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: sheds,
            ..OverloadSpec::default()
        });
    }
    let prefill = document.profiles.get_mut("prefill");
    let filters = &mut prefill.expect("the prefill profile").filter;
    let at = |name: &str| {
        let named = FilterSpec::Name(name.to_owned());
        let found = filters.iter().position(|filter| *filter == named);
        found.expect("a filter of the preset")
    };
    let places = [at("healthy"), at("not-overloaded"), at("has-capacity")];
    let rising = places.windows(2).all(|two| two[0] < two[1]);
    assert!(rising, "the preset's order");
    let mut names = order;
    names.sort_unstable();
    assert_eq!(names, ["has-capacity", "healthy", "not-overloaded"]);
    for (place, name) in places.into_iter().zip(order) {
        filters[place] = FilterSpec::Name(name.to_owned());
    }
    hearing(document).0
}

#[derive(Clone, Copy, Debug)]
enum Asks {
    Item,
    Image,
    Pixels,
    Pair,
    Demand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Told {
    Waits,
    Saturated,
    NotReady,
    Unpaired,
    Ruled,
}

struct State {
    name: &'static str,
    prefills: &'static str,
    decodes: &'static str,
    full: usize,
    asks: Asks,
    ruled: bool,
    sheds: bool,
    veto_first: bool,
    told: Told,
}

const fn state(
    name: &'static str,
    lists: (&'static str, &'static str),
    full: usize,
    asks: Asks,
    ruled: bool,
    told: Told,
) -> State {
    State {
        name,
        prefills: lists.0,
        decodes: lists.1,
        full,
        asks,
        ruled,
        sheds: true,
        veto_first: false,
        told,
    }
}

const STATES: [State; 21] = [
    state(
        "an item; the rule's one prefill is full and pairs with nobody",
        ("v- v+x", "o+"),
        1,
        Asks::Item,
        true,
        Told::Saturated,
    ),
    state(
        "an image need; the same lists",
        ("v- v+x", "o+"),
        1,
        Asks::Image,
        true,
        Told::Saturated,
    ),
    state(
        "references beside an image; the same lists",
        ("v- v+x", "o+"),
        1,
        Asks::Pixels,
        true,
        Told::Saturated,
    ),
    state(
        "an item; the rule's one prefill is full and pairs",
        ("v- v+", "o+"),
        1,
        Asks::Item,
        true,
        Told::Saturated,
    ),
    state(
        "an item; the one prefill is full",
        ("v+", "o+"),
        0,
        Asks::Item,
        false,
        Told::Saturated,
    ),
    state(
        "a hard demand; the one prefill is full",
        ("v+", "o+"),
        0,
        Asks::Demand,
        false,
        Told::Saturated,
    ),
    state(
        "a pair; the one prefill is full",
        ("v+", "o+"),
        0,
        Asks::Pair,
        false,
        Told::Saturated,
    ),
    state(
        "a pair; the one prefill is full and not ready",
        ("u+", "o+"),
        0,
        Asks::Pair,
        false,
        Told::NotReady,
    ),
    state(
        "an item; the one prefill is full and not ready",
        ("u+", "o+"),
        0,
        Asks::Item,
        false,
        Told::NotReady,
    ),
    state(
        "a hard demand; a prefill not ready beside one full and over",
        ("u+ v+", "o+"),
        1,
        Asks::Demand,
        false,
        Told::Saturated,
    ),
    state(
        "an item; a prefill not ready beside one full and over",
        ("u+ v+", "o+"),
        1,
        Asks::Item,
        false,
        Told::Saturated,
    ),
    state(
        "a hard demand; the one prefill is full and under its thresholds",
        ("o+", "o+"),
        0,
        Asks::Demand,
        false,
        Told::Waits,
    ),
    state(
        "an item; the one prefill is full and under its thresholds",
        ("o+", "o+"),
        0,
        Asks::Item,
        false,
        Told::Waits,
    ),
    state(
        "a pair; the first prefill is full and under its thresholds",
        ("o+ v+", "o+"),
        0,
        Asks::Pair,
        false,
        Told::Waits,
    ),
    State {
        sheds: false,
        ..state(
            "a pair under a binding that steers; the one prefill is full",
            ("v+", "o+"),
            0,
            Asks::Pair,
            false,
            Told::Waits,
        )
    },
    State {
        sheds: false,
        ..state(
            "a pair under a binding that steers; no decode is ready, and one prefill is full",
            ("v+ u+", "u+"),
            0,
            Asks::Pair,
            false,
            Told::Unpaired,
        )
    },
    State {
        veto_first: true,
        ..state(
            "a hard demand, the veto first; a prefill full and not ready beside one over",
            ("u+ v+", "o+"),
            0,
            Asks::Demand,
            false,
            Told::Saturated,
        )
    },
    State {
        sheds: false,
        veto_first: true,
        ..state(
            "a pair that steers, the veto first; no decode is ready, nor the full prefill",
            ("v+ u+", "u+"),
            1,
            Asks::Pair,
            false,
            Told::NotReady,
        )
    },
    state(
        "an item; the rule's one prefill is full and not ready, beside one over",
        ("u+ v-", "o+"),
        0,
        Asks::Item,
        true,
        Told::NotReady,
    ),
    state(
        "a pair; the rule's one prefill is full and not ready, beside one that stands",
        ("u+ o-", "o+"),
        0,
        Asks::Pair,
        true,
        Told::NotReady,
    ),
    state(
        "a hard demand; the one prefill is full and not ready",
        ("u+", "o+"),
        0,
        Asks::Demand,
        false,
        Told::NotReady,
    ),
];

const RULED: [(State, &str); 2] = [
    (
        state(
            "a hard demand, a rule that takes no prefill; one not ready beside one full and over",
            ("u- v-", "o+"),
            1,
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
                "the same demand and rule, the veto first; one full and not ready beside one over",
                ("u- v-", "o+"),
                0,
                Asks::Demand,
                true,
                Told::Saturated,
            )
        },
        "p0 p1",
    ),
];

type Engines = [[&'static InProcess; 2]; 2];

fn engines(orders: [[&'static str; 3]; 2]) -> Engines {
    orders.map(|order| [false, true].map(|sheds| under(order, sheds)))
}

fn told(engines: Engines, state: &State) -> Told {
    heard(engines, state).0
}

/// `p0` names the first prefill and `d0` the first decode in the returned list of workers the rule
/// was asked of.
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
    let listed = || state.prefills.split_whitespace();
    let full = listed().nth(state.full).filter(|_| state.full < 2);
    let Some(full) = full else {
        panic!("{}: no such prefill", state.name);
    };
    let any = |kind: char| listed().any(|word| word.starts_with(kind));
    let two = !state.ruled && listed().count() == 2 && any('v') && any('u');
    let kept = if state.veto_first { 'u' } else { 'v' };
    let told_apart = !two || full.starts_with(kept);
    assert!(told_apart, "{}: the limit is on {full}", state.name);
    let room: fn(usize) -> bool = match state.full {
        0 => |place| place != 0,
        _ => |place| place != 1,
    };
    let admission = Capacity(room);
    let classes = vec![1; prefills.len()];
    let mut lists = three.lists((&[PLAIN], &classes));
    lists.pair.admission = &admission;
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
        Err(Unplaced::PrefillsFull) => Told::Waits,
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            emptied_by: "not-overloaded",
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
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            side: None,
            ..
        }) => Told::Ruled,
        other => panic!("{}: answered {other:?}", state.name),
    };
    let faults = (engine.faults(), engine.unheard());
    assert_eq!(faults, (0, 0), "{}", state.name);
    let mut told = Vec::new();
    for id in whom.borrow().iter() {
        let name = names.iter().find(|(of, _)| of == id);
        told.push(name.map_or("?", |(_, name)| name.as_str()));
    }
    (answered, told.join(" "))
}

#[test]
fn a_refused_prefill_sides_stage_is_read_with_its_limit_aside() {
    let limit_first = engines(LIMIT_FIRST);
    let answers = STATES.iter().map(|state| (state, told(limit_first, state)));
    let parted = answers.filter(|(state, answer)| *answer != state.told);
    let parted: Vec<_> = parted
        .map(|(state, answer)| format!("{}: {answer:?}", state.name))
        .collect();
    assert!(parted.is_empty(), "{parted:#?}");
}

#[test]
fn the_place_of_the_limit_among_a_profiles_filters_changes_no_answer() {
    let (limit_last, limit_first) = (engines(LIMIT_LAST), engines(LIMIT_FIRST));
    let answers = STATES.iter().map(|state| {
        let (behind, ahead) = (told(limit_last, state), told(limit_first, state));
        (state.name, behind, ahead)
    });
    let parted = answers.filter(|(_, behind, ahead)| behind != ahead);
    let parted: Vec<_> = parted
        .map(|(name, behind, ahead)| format!("{name}: {behind:?} behind, {ahead:?} ahead"))
        .collect();
    assert!(parted.is_empty(), "{parted:#?}");
}

#[test]
fn the_place_of_the_limit_changes_no_ask_of_a_routes_rule_behind_a_hard_demand() {
    let (limit_last, limit_first) = (engines(LIMIT_LAST), engines(LIMIT_FIRST));
    for (state, asked) in &RULED {
        let both = (heard(limit_last, state), heard(limit_first, state));
        let held = || (state.told, (*asked).to_owned());
        assert_eq!(both, (held(), held()), "{}", state.name);
    }
}

#[test]
fn a_routes_rule_is_asked_ahead_of_a_calls_wait() {
    let orders = [engines(LIMIT_LAST), engines(LIMIT_FIRST)];
    for asks in [Asks::Pair, Asks::Demand, Asks::Item] {
        let name = "the rule refuses the one prefill, full and under its thresholds";
        let refused = state(name, ("o-", "o+"), 0, asks, true, Told::Ruled);
        let name = "the rule takes the one prefill, full and under its thresholds";
        let taken = state(name, ("o+", "o+"), 0, asks, true, Told::Waits);
        for engines in orders {
            let answered = heard(engines, &refused);
            assert_eq!(answered, (Told::Ruled, "p0".to_owned()), "{asks:?}");
            let answered = heard(engines, &taken);
            assert_eq!(answered, (Told::Waits, "p0 d0".to_owned()), "{asks:?}");
        }
    }
}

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

fn owner_at(ring: &dyn LentRing, place: u64) -> Option<WorkerId> {
    let mut owner = None;
    ring.walk(place, &mut |address| {
        owner = Some(WorkerId::from_address(address));
        true
    });
    owner
}

#[test]
fn a_hosts_filter_that_reads_the_ring_names_the_shed_behind_the_limit() {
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
    let limit = FilterSpec::Name("has-capacity".to_owned());
    let listed = filters.iter().position(|filter| *filter == limit);
    let behind = listed.expect("the preset lists the limit") + 1;
    filters.insert(behind, FilterSpec::Name(name.to_owned()));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the filter")));
    let addresses = [0, 1].map(|list| three.workers[list][0].url().to_owned());
    let ring = Lent(Vec::from(addresses));
    let place = ring.position("conv-1");
    let owner = owner_at(&ring, place);
    assert_eq!(owner, Some(three.id(1, 0)), "the key's owner");
    let admission = Capacity(|_| false);
    let mut lists = three.lists((&[PLAIN], &[1]));
    lists.pair.admission = &admission;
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
    let shown = shown.lock();
    let own = !shown.is_empty() && shown.iter().all(|&at| at == place);
    assert!(own, "the places the filter was shown: {shown:?}");
    assert_eq!(engine.faults(), 0, "no fault");
}
