//! The cases of an encode request's decision over three lists of worker
//! objects.

use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load, TestFeed},
    model_card::ModelCard,
    test_support::{no_health_check, ready_worker},
    worker::{WorkerLoadResponse, WorkerSpec, WorkerStatus, WorkerType},
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec, ShadowSpec},
    engine::{
        decision::{LiftedVeto, ShedReason, Targets, SUBSET_HINT},
        decision_engine::{Decides, DecisionEngine, HeldDecision, HeldDecode, RequestMaker},
        demands::{DemandFacts, References},
        explain::shadow::ShadowSide,
        framework::{pair_classes::PartnerClasses, DecisionScope, Filter, Picker, TieBand},
        in_process::{lists::PublishedList, pair::PairAdmission},
        prompt_hashes::{HashSeeds, PromptHashes},
        records::worker_id,
        view::{
            Candidate, Constraints, FixedFacts, Identity, MediaCounts, PoolFacts, RequestFacts,
            WireModes, WorkerId,
        },
    },
    stages::{lifecycle::Lifecycle, registry::StageRegistry, Best},
    store::{EncodeHandoff, GatewayId},
    tracking::lease::{EventSet, Lease, LeaseId, Side},
};

mod admitted;
mod by_request;
mod labels;
mod prepared_input;
mod rested;
mod side_shadows;
mod signals;
mod trees;

/// A host's reads of its own admission, as two tests of a place: whether
/// the prefill there has capacity, then whether the decode there has a room.
#[derive(Debug)]
struct Gates(fn(usize) -> bool, fn(usize) -> bool);

impl PairAdmission for Gates {
    fn has_capacity(&self, prefill: usize) -> bool {
        (self.0)(prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        (self.1)(decode)
    }
}

/// A host's three lists of ready workers as it publishes them, each with
/// its cell: the prefills (list `0`), the decodes (`1`), the encoders (`2`). Every
/// prefill pairs with every decode and every gate is open, until a case
/// says otherwise, under the stock encode document.
/// `loads` is the snapshot of load reports the host hands with a decision.
/// `images` says the request states an image, and `video` a video.
/// `excluded` are the workers
/// the host says it just failed to reach. `places` are the places of the
/// prefill list and of the decode list the host holds the request to, and
/// `encoder_places` those of the encoder list.
/// `vetoes` are the places of each of the two its standing vetoes mask, and
/// those of them a hold stands on. `encoder_vetoes` are the same two of the
/// encoder list. `own` is a mask the request states itself: its stalled
/// places, and those a hold stands on. `tried` are the workers a retry says
/// its failed attempts were sent to, and `seed` is the request's seed.
///
/// `prompt` is the request's prompt as its host hashed it, where a case
/// states one.
///
/// `asked` takes the place of each encoder a decision asks its caller of,
/// where a case counts those questions: that caller answers yes to each.
///
/// `demands` are the hard demands the request states.
struct Host {
    engine: InProcess,
    lists: [PublishedList; 3],
    partners: PartnerClasses,
    gates: Gates,
    loads: Option<Arc<LoadSnapshot>>,
    images: bool,
    video: bool,
    excluded: Vec<WorkerId>,
    places: [Option<Vec<u32>>; 2],
    encoder_places: Option<Vec<u32>>,
    vetoes: [[Vec<u32>; 2]; 2],
    encoder_vetoes: [Vec<u32>; 2],
    own: [Vec<u32>; 2],
    tried: Vec<WorkerId>,
    seed: u64,
    prompt: Option<PromptHashes>,
    asked: Option<Mutex<Vec<u32>>>,
    demands: Demands,
}

/// Where the worker at `place` of a host's list `list` answers.
fn url(list: usize, place: usize) -> String {
    format!("http://list-{list}-worker-{place}:8000")
}

/// What an encoder of `class` states: no push, no references.
fn of(class: u32) -> EncoderFacts {
    EncoderFacts {
        class,
        ..EncoderFacts::default()
    }
}

/// The stock encode document: `power_of_two` on each of the three sides.
fn stock() -> PolicySpec {
    let preset = "power_of_two";
    PolicySpec::epd_presets(preset, preset, preset).expect("the presets")
}

/// Load reports of the first two workers of each of the three lists: the
/// worker at place `short` of each reports the shorter queue.
fn queues(short: usize) -> Vec<(String, WorkerLoadResponse)> {
    let report = |list: usize, place: usize| {
        let queued = if place == short { 0 } else { 90_000 };
        (url(list, place), one_rank_load(queued, 0.1, 1_000.0))
    };
    let reports = (0..3).flat_map(|list| [report(list, 0), report(list, 1)]);
    reports.collect()
}

/// A snapshot of those reports, as a host hands one with a decision.
fn reports(short: usize) -> Arc<LoadSnapshot> {
    LoadSnapshot::from_loads_for_test(queues(short))
}

/// The place of the decode a decision pairs its prefill with.
fn decode_of(decision: &Decision) -> Option<usize> {
    let pair = decision.pick().and_then(|pick| pick.targets.first()?.pair);
    pair.map(|pair| pair.decode_position as usize)
}

/// The stage a decision sheds under for want of a worker.
fn gap(decision: &Decision) -> Option<&'static str> {
    match decision {
        Decision::Shed(shed) if shed.reason == ShedReason::NoEndpoints => Some(shed.emptied_by),
        _ => None,
    }
}

/// The side of a pair a decision's shed names.
fn side_of(decision: &Decision) -> Option<PairSide> {
    match decision {
        Decision::Shed(shed) => shed.side,
        _ => None,
    }
}

/// The name a decision is declined under.
fn declined_under(decision: &Decision) -> Option<&'static str> {
    match decision {
        Decision::Shed(shed) if shed.reason == ShedReason::PolicyDeclined => Some(shed.emptied_by),
        _ => None,
    }
}

impl Host {
    fn of(prefills: usize, decodes: usize, encoders: usize) -> Self {
        let spec = AppliedSpec::validate(&stock()).expect("a valid document");
        Self::under(spec, prefills, decodes, encoders)
    }

    /// [`Self::of`], under a document of the case's own.
    fn under(spec: AppliedSpec, prefills: usize, decodes: usize, encoders: usize) -> Self {
        let engine = InProcess::new(spec);
        let counts = [prefills, decodes, encoders];
        // The host says of its workers that the first encoder takes images.
        let sees = url(2, 0);
        let lists = [0, 1, 2].map(|list| {
            let ready = |place| ready_worker(&url(list, place), "model-a");
            let workers = (0..counts[list]).map(ready).collect();
            let facts_of = |worker: &Arc<dyn Worker>| FixedFacts {
                vision: worker.url() == sees,
                ..FixedFacts::default()
            };
            PublishedList::with_facts(workers, facts_of)
        });
        let all: Vec<u32> = (0..decodes as u32).collect();
        let partners = PartnerClasses::number(decodes, (0..prefills).map(|_| all.as_slice()));
        Self {
            engine,
            lists,
            partners,
            gates: Gates(|_| true, |_| true),
            loads: None,
            images: false,
            video: false,
            excluded: Vec::new(),
            places: [None, None],
            encoder_places: None,
            vetoes: Default::default(),
            encoder_vetoes: Default::default(),
            own: Default::default(),
            tried: Vec::new(),
            seed: 0,
            prompt: None,
            asked: None,
            demands: Demands::default(),
        }
    }

    /// The worker at `place` of list `list`.
    fn worker(&self, list: usize, place: usize) -> &Arc<dyn Worker> {
        &self.lists[list].workers()[place]
    }

    /// The host says of the decode at `place` alone that it takes images.
    fn says_the_decode_takes_images(&mut self, place: usize) {
        let (decodes, sees) = (Arc::clone(self.lists[1].workers()), url(1, place));
        let facts_of = |worker: &Arc<dyn Worker>| FixedFacts {
            vision: worker.url() == sees,
            ..FixedFacts::default()
        };
        self.lists[1] = PublishedList::with_facts(decodes, facts_of);
    }

    /// The host says `facts` of each worker of list `list`, by the
    /// worker's place.
    fn says(&mut self, list: usize, facts: impl Fn(usize) -> FixedFacts) {
        let workers = Arc::clone(self.lists[list].workers());
        let mut places = 0..;
        let facts_of = |_: &Arc<dyn Worker>| facts(places.next().unwrap_or_default());
        self.lists[list] = PublishedList::with_facts(workers, facts_of);
    }

    /// The host's three lists, with what it says of its encoders and of its
    /// prefills.
    fn lists<'a>(&'a self, said: (&'a [EncoderFacts], &'a [u32])) -> EncodeLists<'a> {
        let [prefill, decode, encoders] = &self.lists;
        let pair = PairLists {
            prefill: prefill.lent(),
            decode: decode.lent(),
            classes: &self.partners,
            admission: &self.gates,
            prefill_places: self.places[0].as_deref(),
            decode_places: self.places[1].as_deref(),
            prefill_stalled: &self.vetoes[0][0],
            prefill_held: &self.vetoes[0][1],
            decode_stalled: &self.vetoes[1][0],
            decode_held: &self.vetoes[1][1],
        };
        EncodeLists {
            pair,
            encoders: encoders.lent(),
            encoders_places: self.encoder_places.as_deref(),
            encoders_stalled: &self.encoder_vetoes[0],
            encoders_held: &self.encoder_vetoes[1],
            facts: said.0,
            prefill_classes: said.1,
        }
    }

    /// The host's request as the engine's entries take it: made at the
    /// prefill phase over the three lists, held to no wire, its decode
    /// sent with its prefill, with the snapshot the host hands, the image
    /// and the video it states, and its hard demands.
    fn asks<'a>(&'a self, said: (&'a [EncoderFacts], &'a [u32])) -> Asks<'a> {
        Asks {
            lists: WorkerLists::Encode(self.lists(said)),
            phase: Phase::Prefill,
            wires: WireModes::NONE,
            later: false,
            images: self.images,
            video: self.video,
            demands: self.demands,
            loads: self.loads.as_ref(),
        }
    }

    /// [`Self::asks`], over the pair's two lists alone.
    fn asks_as_a_pair<'a>(&'a self, said: (&'a [EncoderFacts], &'a [u32])) -> Asks<'a> {
        Asks {
            lists: WorkerLists::Pair(self.lists(said).pair),
            ..self.asks(said)
        }
    }

    /// One decision over the lists as they stand now, for a request of one
    /// item a key that states the subset hint `hint`. `said` is what the
    /// host says of its encoders and of its prefills. With the decision
    /// come the places of its prefill and of each key's encoder: a target
    /// names its worker by its place in its list and by its own id.
    fn decide(
        &self,
        said: (&[EncoderFacts], &[u32]),
        keys: &[Identity<'_>],
        hint: Option<u32>,
        placed: &mut EncodePlaced,
    ) -> (Decision, Option<usize>, Vec<usize>) {
        let lists = self.lists(said);
        let mut facts = RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            media: MediaCounts {
                images: u16::from(self.images),
                video: u16::from(self.video),
                ..MediaCounts::NONE
            },
            attempt: u8::from(!self.tried.is_empty()),
            tried: &self.tried,
            seed: self.seed,
            ..RequestFacts::default()
        };
        if let Some(prompt) = &self.prompt {
            prompt.write_to(&mut facts);
        }
        let constraints = Constraints {
            subset_hint: hint,
            excluded: &self.excluded,
            demands: self.demands,
            stalled: &self.own[0],
            held: &self.own[1],
            ..Constraints::default()
        };
        let mut request = Request {
            id: b"",
            facts,
            constraints,
        };
        let items = EncodeItems {
            keys,
            ..EncodeItems::default()
        };
        let (engine, now) = (&self.engine, Instant::now());
        let loads = self.loads.as_ref();
        let decision = match &self.asked {
            None => lists.decide(engine, loads, now, &mut request, items, placed),
            // A case that counts the questions of the encoders answers them
            // itself, through the entry that takes its caller's answers.
            Some(asked) => {
                let own = engine.loaded();
                let noted = |place| {
                    asked.lock().push(place);
                    true
                };
                let sides = lists.asked(own);
                let mut decision = undecided();
                lists.decide_over::<false>(
                    own,
                    sides,
                    None,
                    loads,
                    now,
                    &mut request,
                    items,
                    placed,
                    |_| None,
                    |_| true,
                    noted,
                    SessionCountedUnder::default,
                    None,
                    &mut decision,
                );
                decision
            }
        };
        assert_eq!(request.facts.now_micros, engine.clock().micros(now));
        let named = |list: usize, place: u32, id| {
            assert_eq!(worker_id(self.worker(list, place as usize).as_ref()), id);
            place as usize
        };
        let first = decision.pick().and_then(|pick| pick.targets.first());
        let prefill = first.map(|first| {
            let pair = first.pair.expect("a pair");
            named(1, pair.decode_position, pair.decode_id);
            named(0, first.position, first.id)
        });
        let encoders = placed.encoders().iter();
        let encoders = encoders.map(|target| named(2, target.position, target.id));
        (decision, prefill, encoders.collect())
    }
}

/// The pair is picked where an encoder is ready, and each key's encoder is
/// one of the class the chosen prefill names, as the three lists' workers
/// stand at the call. What the host says of an encoder and of a prefill is
/// read by the worker's place in its list.
#[test]
fn an_encode_request_is_decided_over_the_hosts_three_lists_as_they_stand_at_the_call() {
    let host = Host::of(2, 2, 3);
    // Encoders 0 and 1 hand to prefill 0, encoder 2 to prefill 1.
    let said = (&[of(1), of(1), of(2)][..], &[1, 2][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let mut placed = EncodePlaced::new();
    let mut decide = || host.decide(said, &keys, None, &mut placed);
    let (_, prefill, encoders) = decide();
    let class = said.1[prefill.expect("a pick")];
    assert_eq!(encoders.len(), 2);
    assert!(encoders.iter().all(|&at| said.0[at].class == class));
    // A prefill that stopped being ready leaves the other, and its class's
    // one encoder, the last of the list, takes both keys.
    host.worker(0, 0).set_status(WorkerStatus::NotReady);
    let (_, prefill, encoders) = decide();
    assert_eq!((prefill, encoders), (Some(1), vec![2, 2]));
    // That encoder stops too: the pair is picked where an encoder is ready.
    host.worker(0, 0).set_status(WorkerStatus::Ready);
    host.worker(2, 2).set_status(WorkerStatus::NotReady);
    let (_, prefill, encoders) = decide();
    assert_eq!(prefill, Some(0));
    assert!(encoders.iter().all(|&at| at < 2), "{encoders:?}");
    // No encoder is ready: shed under the encode side's stage, no key placed.
    host.worker(2, 0).set_status(WorkerStatus::NotReady);
    host.worker(2, 1).set_status(WorkerStatus::NotReady);
    let (decision, _, encoders) = decide();
    assert_eq!((gap(&decision), encoders.len()), (Some("encoders"), 0));
    // A ready encoder and no decode at all: the shed is the pair's.
    let (alone, said) = (Host::of(1, 0, 1), (&[of(1)][..], &[1][..]));
    let (decision, ..) = alone.decide(said, &keys, None, &mut placed);
    assert_eq!(gap(&decision), Some("partnered"));
}

/// The records of the three lists read the load reports their host hands
/// with the decision: the stock document takes the shorter queue of each
/// list, whichever worker reports it.
#[test]
fn the_three_lists_records_read_the_load_reports_their_host_hands() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for short in [0, 1] {
        host.loads = Some(reports(short));
        let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!((prefill, encoders), (Some(short), vec![short]));
        assert_eq!(decode_of(&decision), Some(short));
    }
    // A request that states an image takes the encoder its host says takes
    // images, whichever reports the shorter queue.
    host.images = true;
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders, vec![0]);
}

/// A prompt of four whole blocks as its host hashes it under `engine`'s
/// document, its tokens counted from `first`.
fn prompt(engine: &InProcess, first: u32) -> PromptHashes {
    let tokens: Vec<u32> = (first..first + 64).collect();
    let seeds = HashSeeds::PLAIN;
    PromptHashes::under_document(&engine.spec(), Some(16), Some(&tokens), None, seeds)
}

/// Under `cache_aware` on the pair's two sides, a prompt sent to an encode
/// request's pair goes to that pair again under any draw: each side reads
/// its own list's column of who was sent the prompt, and its pick is
/// written behind the decision, as a pair's first decision does. The lists
/// are of two sizes, and the engine admits two of the four prefills: a
/// column's entries stay beside the rows admitted. Prompts nobody was sent
/// are placed by their draws, on more than one pair.
#[test]
fn a_prompt_sent_to_an_encode_requests_pair_goes_to_that_pair_again() {
    use std::collections::BTreeSet;

    let aware = "cache_aware";
    let document = PolicySpec::epd_presets("power_of_two", aware, aware).expect("the presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let mut host = Host::under(spec, 4, 3, 2);
    // The second encoder is not ready, so the prefills of its class, the
    // second and the fourth, are not admitted.
    let said = (&[of(1), of(2)][..], &[1, 2, 1, 2][..]);
    host.worker(2, 1).set_status(WorkerStatus::NotReady);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let mut pair_of = |first: u32, seed: u64| {
        host.prompt = Some(prompt(&host.engine, first));
        host.seed = seed;
        let (decision, prefill, _) = host.decide(said, &keys, None, &mut placed);
        (
            prefill.expect("a pick"),
            decode_of(&decision).expect("a pair"),
        )
    };
    let sent = pair_of(1_000, 1);
    for seed in 2..34 {
        assert_eq!(pair_of(1_000, seed), sent, "seed {seed}");
    }
    let fresh: BTreeSet<_> = (0..32_u32)
        .map(|at| pair_of(100_000 + 1_000 * at, u64::from(at)))
        .collect();
    assert!(fresh.len() > 1, "{fresh:?}");
    assert!(
        fresh.iter().all(|&(prefill, _)| prefill % 2 == 0),
        "{fresh:?}"
    );
}

/// A decision that writes where its prompt went asks its caller of an
/// encoder once, however many of the request's items it placed there: two
/// items on the one encoder that is ready are one question, of that
/// encoder's place.
#[test]
fn an_encoder_two_items_are_placed_on_is_asked_of_once() {
    let aware = "cache_aware";
    let document = PolicySpec::epd_presets("power_of_two", aware, aware).expect("the presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let mut host = Host::under(spec, 2, 2, 2);
    // The first encoder is not ready: both items take the second.
    host.worker(2, 0).set_status(WorkerStatus::NotReady);
    host.prompt = Some(prompt(&host.engine, 1_000));
    host.asked = Some(Mutex::default());
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let mut placed = EncodePlaced::new();
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill.is_some(), encoders), (true, vec![1, 1]));
    let asked = host.asked.as_ref().expect("the questions are counted");
    assert_eq!(*asked.lock(), [1]);
}

/// A request whose media is video alone asks vision of its encoder as one
/// that states an image does: its item goes to the encoder its host says
/// takes images, whichever reports the shorter queue, and where the host
/// says it of no encoder the request is refused under the vision gap.
///
/// The classic router asks vision for any pixel item, an image or a video
/// (`is_pixel_modality` and `request_needs_vision`,
/// `model_gateway/src/routers/grpc/multimodal/capability.rs:325-344` on
/// main d6517a4fe), and holds each encoder to it
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:1530`).
#[test]
fn a_request_of_video_alone_takes_the_encoder_that_takes_images() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    // The second encoder reports the shorter queue, and the host says of
    // the first alone that it takes images.
    host.loads = Some(reports(1));
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders, vec![1], "no pixel: the shorter queue");
    host.video = true;
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders, vec![0], "a video: the encoder that takes images");
    // The host says of no encoder that it takes images.
    let encoders = Arc::clone(host.lists[2].workers());
    host.lists[2] = PublishedList::with_facts(encoders, |_| FixedFacts::default());
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some("encode-vision"), 0));
}

/// An encode request's pair is made among first partners while one is
/// ready, as a pair's own request is: the entry hands the pair's decision
/// the first partners its host numbered
/// ([`PartnerClasses::number_first`]). The stock document takes the shorter
/// queue of each list, and the pair that goes first is taken past it.
#[test]
fn an_encode_requests_pair_is_made_among_its_first_partners() {
    let mut host = Host::of(2, 2, 2);
    // Each prefill has an encoder of its own class, and the first worker
    // of each list reports the shorter queue.
    let said = (&[of(1), of(2)][..], &[1, 2][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    host.loads = Some(reports(0));
    let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    assert_eq!(decode_of(&decision), Some(0));
    // Both prefills pair with both decodes, and prefill 1 with decode 1
    // first.
    let both: &[u32] = &[0, 1];
    host.partners = PartnerClasses::number_first(2, [(both, &[][..]), (both, &[1][..])]);
    let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(1), vec![1]));
    assert_eq!(decode_of(&decision), Some(1));
}

/// A pair's lists are narrowed by no subset hint: the pair's own decision
/// sheds a request that states one, and what an earlier decision placed is
/// emptied.
#[test]
fn a_request_that_states_a_subset_hint_is_shed_as_its_pair_and_places_no_key() {
    let host = Host::of(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    let (decision, _, encoders) = host.decide(said, &keys, Some(0), &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some(SUBSET_HINT), 0));
}

/// The encoders' cell is asked where an encoder's rows are read, and by no
/// answer that reads none. A request its pair alone answers and one with
/// no item that its wires decline each leave the cell of a list no
/// decision read empty: neither pays the fill of a list it does not read.
/// The first decision over the three lists fills it.
#[test]
fn an_answer_that_reads_no_encoder_fills_no_encoders_cell() {
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let host = Host::of(1, 1, 1);
    let (decision, _, _) = host.decide(said, &keys, Some(0), &mut placed);
    assert_eq!(gap(&decision), Some(SUBSET_HINT));
    assert!(!host.lists[2].filled(), "the pair's answer read no encoder");
    // The prefills' first worker is dialed over gRPC, and the request
    // states HTTP and no item.
    let (mut wired, _) = hearing(2, 2, 2);
    wired.lists[0] = first_dialed_over_grpc(&wired, 0);
    let of_two = (&[of(1), of(1)][..], &[1, 1][..]);
    let asks = Asks {
        wires: WireModes::HTTP,
        ..wired.asks(of_two)
    };
    let (entry, none, now) = (&wired.engine, EncodeItems::default(), Instant::now());
    let decided = entry.decide_encode_at(&asks, none, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(declined_under(&decided.decision), Some(WIRES));
    assert!(
        !wired.lists[2].filled(),
        "the wires' refusal read no encoder"
    );
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    assert!(host.lists[2].filled(), "the decision read the encoders");
}

/// An encode request's pair is decided among the places its host states
/// for each of its two lists, as a pair's own decision is
/// ([`PairLists::decide`]), and each item's encoder is one at the encoders'
/// places. The worker at place 0 of each list reports the shorter queue, so
/// a list held to no place answers there, and a list held to its second
/// worker answers with that one. A request that states places of its own is
/// declined under the places' name still: one set of places holds no three
/// lists.
#[test]
fn an_encode_request_is_decided_among_the_places_of_each_of_its_lists() {
    let mut host = Host::of(2, 2, 2);
    host.loads = Some(reports(0));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let second = || Some(vec![1]);
    let stated = [
        ([None, None], None, (0, 0, 0)),
        ([second(), None], None, (1, 0, 0)),
        ([None, second()], None, (0, 1, 0)),
        ([None, None], second(), (0, 0, 1)),
        ([second(), second()], second(), (1, 1, 1)),
    ];
    for (places, encoder_places, (prefill, decode, encoder)) in stated {
        (host.places, host.encoder_places) = (places, encoder_places);
        let (decision, at, encoders) = host.decide(said, &keys, None, &mut placed);
        let answered = (at, decode_of(&decision), encoders);
        assert_eq!(answered, (Some(prefill), Some(decode), vec![encoder]));
    }
    // The request's own places name no one of the three lists.
    (host.places, host.encoder_places) = ([None, None], None);
    let lists = host.lists(said);
    let mut request = Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            places: Some(&[0]),
            ..Constraints::default()
        },
    };
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let now = Instant::now();
    let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
    assert_eq!(declined_under(&decision), Some("places"));
    assert!(placed.encoders().is_empty(), "no key stays placed");
}

/// What a worker on `runtime` states beside its list, and no more.
fn on(runtime: u32) -> FixedFacts {
    FixedFacts {
        demands: DemandFacts {
            runtime,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    }
}

/// An encoder as a case of the demands states it, once. What its host says
/// of it beside its list ([`Self::fixed`]) and of its handoff
/// ([`Self::facts`]) are both read from this, so the two say one thing of
/// its references.
#[derive(Clone, Copy)]
struct Enc {
    /// The runtime it is on.
    runtime: u32,
    /// It takes images.
    vision: bool,
    /// It processes media by reference: by its caller's pipeline
    /// (`Some(true)`), or by its own.
    references: Option<bool>,
    /// It pushes, with its role. Else it is a rendezvous encoder.
    pushes: bool,
}

impl Enc {
    /// A rendezvous encoder on `runtime` that takes no image and processes
    /// no reference.
    const fn on(runtime: u32) -> Self {
        Self {
            runtime,
            vision: false,
            references: None,
            pushes: false,
        }
    }

    /// The same encoder, taking images.
    const fn seeing(self) -> Self {
        Self {
            vision: true,
            ..self
        }
    }

    /// The same encoder, pushing with its role.
    const fn pushing(self) -> Self {
        Self {
            pushes: true,
            ..self
        }
    }

    /// The same encoder, processing media by reference: by its caller's
    /// pipeline where `callers`, else by its own.
    const fn processing(self, callers: bool) -> Self {
        Self {
            references: Some(callers),
            ..self
        }
    }

    /// What its host says of it beside its list.
    fn fixed(self) -> FixedFacts {
        FixedFacts {
            vision: self.vision,
            demands: DemandFacts {
                runtime: self.runtime,
                references: self.references.is_some(),
                host_pipeline: self.references == Some(true),
                ..DemandFacts::default()
            },
            ..FixedFacts::default()
        }
    }

    /// What its host says of its handoff: an encoder of class 1.
    fn facts(self) -> EncoderFacts {
        EncoderFacts {
            handoff: if self.pushes {
                EncodeHandoff::Push
            } else {
                EncodeHandoff::Rendezvous
            },
            references: self.references.is_some(),
            ..of(1)
        }
    }
}

/// A fleet for a case of the demands, and what its host says of each
/// encoder's handoff.
type Fleet = (Host, [EncoderFacts; 2]);

/// One prefill and one decode, on the two runtimes given, and two encoders
/// as stated.
fn fleet((prefill, decode): (u32, u32), encoders: [Enc; 2]) -> Fleet {
    let mut host = Host::of(1, 1, 2);
    host.says(0, |_| on(prefill));
    host.says(1, |_| on(decode));
    host.says(2, |place| encoders[place].fixed());
    (host, encoders.map(Enc::facts))
}

/// What a first encode request of one item is answered over a fleet's
/// lists: the place of its item's encoder, or the stage it is shed under
/// for want of a worker. `image` says it holds an image, `reference` that
/// its item is a reference, and `demands` are the hard demands it states.
fn answered(
    (host, said): &Fleet,
    (image, reference): (bool, bool),
    demands: Demands,
) -> Result<usize, &'static str> {
    let keys = [Identity::plain("item")];
    let mut request = Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            media: MediaCounts {
                images: u16::from(image),
                ..MediaCounts::NONE
            },
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands,
            ..Constraints::default()
        },
    };
    let items = EncodeItems {
        keys: &keys,
        references: reference,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let lists = host.lists((&said[..], &[1][..]));
    let now = Instant::now();
    let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
    let encoders = placed.encoders();
    match gap(&decision) {
        Some(stage) => {
            assert!(encoders.is_empty(), "no key stays placed");
            Err(stage)
        }
        None => {
            assert!(decision.pick().is_some(), "no pick: {decision:?}");
            Ok(encoders[0].position as usize)
        }
    }
}

/// An encode request that states a hard demand is held to it a list at a
/// time, as a pair's own request is a side at a time
/// ([`PairLists::decide`]). The request stays on runtime 7. The worker at
/// place 0 of each list reports the shorter queue, so a list every worker
/// of which is on that runtime answers there, and a list whose first worker
/// is on another answers with its second. A list held to places that hold
/// no worker on the runtime sheds the request under the runtime's stage.
///
/// The classic router holds an encode request's encoders and its pair to
/// the wire the request is pinned to
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2505`,
/// `:2565` and `:2589` on main 6ac213f53).
#[test]
fn an_encode_request_that_states_a_demand_is_held_to_it_a_list_at_a_time() {
    let mut host = Host::of(2, 2, 2);
    host.loads = Some(reports(0));
    host.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let elsewhere = [
        ([false, false, false], (0, 0, 0)),
        ([true, false, false], (1, 0, 0)),
        ([false, true, false], (0, 1, 0)),
        ([false, false, true], (0, 0, 1)),
        ([true, true, true], (1, 1, 1)),
    ];
    for (first_elsewhere, (prefill, decode, encoder)) in elsewhere {
        for (list, elsewhere) in first_elsewhere.into_iter().enumerate() {
            host.says(list, |place| {
                on(if elsewhere && place == 0 { 8 } else { 7 })
            });
        }
        let (decision, at, encoders) = host.decide(said, &keys, None, &mut placed);
        let answered = (at, decode_of(&decision), encoders);
        assert_eq!(answered, (Some(prefill), Some(decode), vec![encoder]));
    }
    // A side is judged among the places its host states for it. The host
    // holds the request to the first prefill, which is on another runtime:
    // no prefill at its places is on the request's.
    host.places = [Some(vec![0]), None];
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some("wires"), 0));
}

/// Each list is held to its part of the demand, and a list the demand
/// leaves nobody sheds the request with no endpoint: the encoders' first,
/// under the encode pass's own word, then a side of the pair under the
/// stage of the demand that took its last worker, the prefills' and then
/// the decodes'. A side of the pair is the side the shed names, as its
/// pair alone names it, and the encoders' shed names none. No key stays
/// placed.
///
/// The request carries an item. Its references are its encoders' to meet
/// and no side's of its pair: an encoder takes the media. Its windows are
/// its pair's to meet and no encoder's, and the way its constraint was
/// decided is its decode's alone, as for a pair's own request.
///
/// The classic router holds an encoder to the request's wire, its media
/// and its handoff, and the encoders alone to the media
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2504-2512`
/// and `:2544` on main 6ac213f53). It holds no list of a first attempt to
/// a context window (`EpdDemands`, `:2671-2676`): the engine holds the
/// pair's sides to a window its caller states, so what a gateway states
/// for an encode request is its own to settle.
#[test]
fn a_list_the_demand_leaves_nobody_sheds_an_encode_request_under_that_demands_stage() {
    let mut host = Host::of(1, 1, 1);
    host.demands = Demands {
        references: References::Any,
        input_window: 100,
        decoding: 5,
        ..Demands::default()
    };
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    // What each list's one worker states: whether it processes references,
    // its window, and how it decides a constraint.
    let stating = |references: bool, window: u32, decoding: u8| FixedFacts {
        demands: DemandFacts {
            references,
            window,
            decoding,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    };
    // No worker meets what its list is held to. Each fails one demand, and
    // states what would fail every demand its list is not held to.
    let failing = [
        stating(false, 50, 0),
        stating(false, 0, 0),
        stating(false, 50, 0),
    ];
    let meeting = [
        stating(false, 100, 0),
        stating(false, 100, 5),
        stating(true, 50, 0),
    ];
    let (_, prefill, encoders) = {
        for (list, facts) in meeting.into_iter().enumerate() {
            host.says(list, |_| facts);
        }
        host.decide(said, &keys, None, &mut placed)
    };
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    for (list, facts) in failing.into_iter().enumerate() {
        host.says(list, |_| facts);
    }
    // The encoders', the prefills', the decodes': each list in turn is
    // given the worker that meets its demand.
    for (list, stage, side) in [
        (2, "encode-media", None),
        (0, "context-window", Some(PairSide::Prefill)),
        (1, "decoding", Some(PairSide::Decode)),
    ] {
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!((gap(&decision), encoders.len()), (Some(stage), 0));
        assert_eq!(side_of(&decision), side, "{stage}");
        host.says(list, |_| meeting[list]);
    }
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
}

/// A request with no item takes no encoder: its pair's two lists are held
/// to its demand as a pair's own request holds them, and no encoder is
/// judged. Such a request is a retry behind its encoders. So where no
/// encoder is on the request's runtime it is placed on its pair all the
/// same, and where a side of its pair holds no worker on that runtime it
/// is shed as its pair alone is, for the same side.
///
/// The classic router decides a retry of an encode request as its pair
/// alone, on the wire of the plan it kept
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:772-775`
/// on main 6ac213f53).
#[test]
fn a_request_with_no_item_is_held_to_its_demand_as_its_pair_alone() {
    let mut host = Host::of(2, 2, 1);
    host.loads = Some(reports(0));
    let said = (&[of(1)][..], &[1, 1][..]);
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let asked = || Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            attempt: 1,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands: Demands {
                runtime: 7,
                ..Demands::default()
            },
            ..Constraints::default()
        },
    };
    let no_item = EncodeItems::default();
    // The one encoder is on another runtime, and so is each side's first
    // worker.
    host.says(2, |_| on(8));
    for list in 0..2 {
        host.says(list, |place| on(if place == 0 { 8 } else { 7 }));
    }
    let lists = host.lists(said);
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let first = decision.pick().and_then(|pick| pick.targets.first());
    let prefill = first.map(|first| first.position);
    assert_eq!((prefill, decode_of(&decision)), (Some(1), Some(1)));
    assert!(
        placed.encoders().is_empty(),
        "a request with no item places none"
    );
    // No decode is on the request's runtime.
    host.says(1, |_| on(8));
    let lists = host.lists(said);
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let pair = lists
        .pair
        .decide(&host.engine, None, now, &mut asked(), None);
    assert_eq!(gap(&decision), Some("wires"));
    assert_eq!(gap(&decision), gap(&pair));
    assert_eq!(side_of(&decision), Some(PairSide::Decode));
    assert_eq!(side_of(&decision), side_of(&pair));
    // No prefill is on it either: the prefills' side is named first.
    host.says(0, |_| on(8));
    let lists = host.lists(said);
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let pair = lists
        .pair
        .decide(&host.engine, None, now, &mut asked(), None);
    assert_eq!(side_of(&decision), Some(PairSide::Prefill));
    assert_eq!(side_of(&decision), side_of(&pair));
}

/// One list of an encode request's pair that holds no worker is answered
/// ahead of the request's demand, as its pair alone answers it: one side
/// alone is no pair. Where a hard demand leaves the other list nobody the
/// request is shed as its pair alone is, by reason, by stage and by side:
/// over no candidate and for the side of the list with no worker, and not
/// under the demand's stage for the side the demand left nobody. So it is
/// with no item and with one, behind the encoders' own answers: where no
/// encoder takes the item, the request is shed for its encoders first,
/// and that refusal names no side.
///
/// The gateway's own pair selection names a role with no worker at all
/// ahead of its filter, the prefill's and then the decode's (`pair_pass`
/// in `model_gateway/src/routers/common/placement.rs`: its two tests of
/// `prefill_pool` and of `decode_pool` for a role with no worker).
#[test]
fn a_pair_list_with_no_worker_is_answered_ahead_of_an_encode_requests_demand() {
    let asked = |attempt: u8| Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            attempt,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands: Demands {
                runtime: 7,
                ..Demands::default()
            },
            ..Constraints::default()
        },
    };
    // A refusal's reason, its stage and the side it names.
    let named = |decision: &Decision| match decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by, shed.side)),
        _ => None,
    };
    let keys = [Identity::plain("item")];
    let one_item = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    // No prefill at all, then no decode at all. The other list's two
    // workers are on another runtime than the request's, and the one
    // encoder is on it: it takes the item.
    for (prefills, decodes, side) in [(0, 2, PairSide::Prefill), (2, 0, PairSide::Decode)] {
        let mut host = Host::of(prefills, decodes, 1);
        host.says(usize::from(prefills == 0), |_| on(8));
        host.says(2, |_| on(7));
        let (encoders, classes) = ([of(1)], vec![1; prefills]);
        let lists = host.lists((&encoders[..], &classes[..]));
        let now = Instant::now();
        // A request with no item is a retry behind its encoders.
        for (items, attempt) in [(EncodeItems::default(), 1), (one_item, 0)] {
            let said = format!("{side:?}, {} item", items.keys.len());
            let pair = lists
                .pair
                .decide(&host.engine, None, now, &mut asked(attempt), None);
            // A pair's first decision over no candidate is emptied by no stage.
            let over_none = (ShedReason::NoEndpoints, "none", Some(side));
            assert_eq!(named(&pair), Some(over_none), "{said}: its pair alone");
            let (mut placed, mut request) = (EncodePlaced::new(), asked(attempt));
            let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
            // The refusal whole, its trace too.
            assert_eq!(decision, pair, "{said}");
            assert!(placed.encoders().is_empty(), "{said}: no key stays placed");
        }
        // The one encoder on another runtime than the request's takes no
        // item of it: the encoders' own answer stands first, under the
        // encode pass's own word.
        host.says(2, |_| on(8));
        let lists = host.lists((&encoders[..], &classes[..]));
        let (mut placed, mut request) = (EncodePlaced::new(), asked(0));
        let decision = lists.decide(&host.engine, None, now, &mut request, one_item, &mut placed);
        let encoders_first = (ShedReason::NoEndpoints, "encoders", None);
        assert_eq!(named(&decision), Some(encoders_first), "{side:?}");
    }
}

/// A request's vision is its encoders' to meet where it carries items, and
/// its pair's where it carries none. The first encoder takes images, and no
/// worker of the pair does. With an item the request is placed: an encoder
/// takes its media, and the pair what the encoder hands on. With no item
/// its pair is held to the demand as a pair's own, and is shed under the
/// demand's stage.
///
/// The classic router holds an encoder to the request's media and no side
/// of the pair
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2506`
/// and `:2544` on main 6ac213f53).
#[test]
fn a_requests_vision_is_its_encoders_to_meet_where_it_has_items() {
    let host = Host::of(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let asked = || Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            media: MediaCounts {
                images: 1,
                ..MediaCounts::NONE
            },
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands: Demands {
                vision: true,
                ..Demands::default()
            },
            ..Constraints::default()
        },
    };
    let lists = host.lists(said);
    let with_item = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let decision = lists.decide(
        &host.engine,
        None,
        now,
        &mut asked(),
        with_item,
        &mut placed,
    );
    assert!(decision.pick().is_some(), "not a pick: {decision:?}");
    assert_eq!(placed.encoders().len(), 1);
    let no_item = EncodeItems::default();
    let decision = lists.decide(&host.engine, None, now, &mut asked(), no_item, &mut placed);
    let pair = lists
        .pair
        .decide(&host.engine, None, now, &mut asked(), None);
    assert_eq!(gap(&decision), Some("vision"));
    assert_eq!(gap(&decision), gap(&pair));
    assert!(placed.encoders().is_empty(), "no key stays placed");
}

/// Where an encode request that carries an item is decided as one, a
/// demand whose every part is the encoders' to meet judges no side of its
/// pair. Its vision and its references are its encoders': the pair's
/// sides are held to the rest ([`Demands::beside_encoders`]), which then
/// states nothing, and neither side is judged. A completion's bound
/// beside them judges the decodes alone, and the input's bound each side.
///
/// A side that is judged writes the places it keeps into its decision's
/// list for it: the thread's list here, where no decision is asked
/// inside another. So a list that still holds its mark tells a side
/// this decision's demand did not judge.
#[test]
fn a_demand_for_the_media_alone_judges_no_side_of_the_requests_pair() {
    // A place no list holds: the mark of a list that was not written.
    const MARK: u32 = u32::MAX;
    // Both encoders push with their role and process references by their
    // own pipeline. The first takes images.
    let pushing = Enc::on(0).pushing().processing(false);
    let fleet = fleet((0, 0), [pushing.seeing(), pushing]);
    // The sides of the pair one decision's demand judged, the prefills'
    // and then the decodes', and the place of the encoder its item went
    // to.
    let judged = |media: (bool, bool), demands: Demands| {
        BUFFERS.with_borrow_mut(|buffers| buffers.meeting = [vec![MARK], vec![MARK]]);
        let answer = answered(&fleet, media, demands);
        let sides = BUFFERS.with_borrow(|buffers| {
            let [prefills, decodes] = &buffers.meeting;
            [prefills.as_slice() != [MARK], decodes.as_slice() != [MARK]]
        });
        (sides, answer)
    };
    let (image, both) = ((true, false), (true, true));
    let none = Demands::default();
    let pixels = Demands {
        vision: true,
        ..none
    };
    assert_eq!(judged(image, pixels), ([false, false], Ok(0)), "vision");
    let any = Demands {
        references: References::Any,
        ..pixels
    };
    let neither = ([false, false], Ok(0));
    assert_eq!(judged(both, any), neither, "vision and references");
    let budget = Demands {
        output_window: 1_024,
        ..pixels
    };
    let decodes = ([false, true], Ok(0));
    assert_eq!(judged(image, budget), decodes, "a budget: the decodes");
    let prompt = Demands {
        input_window: 1_024,
        ..pixels
    };
    let each = ([true, true], Ok(0));
    assert_eq!(judged(image, prompt), each, "the input: each side");
}

/// A host hears the encode pass's own two words for the encoders' media,
/// whether it states the demand or not. The encode pass tests an encoder's
/// vision and its media from the request's own facts, and holds an encoder
/// to a demand for either by the same one test: `encode-vision` where no
/// encoder takes images, `encode-media` where none processes media by
/// reference.
///
/// The classic router has one refusal for each of the two, read from its
/// encoders' membership
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2520-2531`
/// and `:2538-2539` on main 6ac213f53).
#[test]
fn an_unmet_demand_of_the_media_says_the_encode_passs_own_word() {
    let mut host = Host::of(1, 1, 1);
    // No encoder takes images, and none processes media by reference.
    host.says(2, |_| FixedFacts::default());
    host.images = true;
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let mut word = |host: &Host, demands: Demands, references: bool| {
        let mut request = Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: Phase::Prefill,
                media: MediaCounts {
                    images: u16::from(!references),
                    ..MediaCounts::NONE
                },
                ..RequestFacts::default()
            },
            constraints: Constraints {
                demands,
                ..Constraints::default()
            },
        };
        let items = EncodeItems {
            keys: &keys,
            references,
            ..EncodeItems::default()
        };
        let lists = host.lists(said);
        let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
        assert!(placed.encoders().is_empty(), "no key is placed");
        gap(&decision)
    };
    let (none, vision) = (
        Demands::default(),
        Demands {
            vision: true,
            ..Demands::default()
        },
    );
    assert_eq!(word(&host, none, false), Some("encode-vision"));
    assert_eq!(word(&host, vision, false), Some("encode-vision"));
    let referring = |references: References| Demands {
        references,
        ..Demands::default()
    };
    assert_eq!(word(&host, none, true), Some("encode-media"));
    for references in [References::Any, References::Caller, References::Worker] {
        assert_eq!(
            word(&host, referring(references), true),
            Some("encode-media")
        );
    }
    // An encoder that processes such media by a pipeline of its own meets
    // no demand for its caller's pipeline: the word is the same.
    host.says(2, |_| FixedFacts {
        demands: DemandFacts {
            references: true,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    });
    let callers = referring(References::Caller);
    assert_eq!(word(&host, callers, true), Some("encode-media"));
}

/// An encoder off the runtime a request stays on is no encoder of that
/// request: the encode pass keeps the runtime in its one test of an
/// encoder, as the rest of the request's wire. What the fleet lacks is
/// then named in the pass's own order over the encoders, and no place of
/// the encoder list is cut ahead of the pass.
///
/// The classic router holds an encoder to the request's wire in its one
/// test of an encoder
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2576`
/// on main ccc411cf0) and names what its encoders lack a rung at a time
/// (`:2587-2613`). Each state below names its rung.
#[test]
fn an_encoder_off_the_requests_runtime_is_no_encoder_of_the_request() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let (image, reference, both) = ((true, false), (false, true), (true, true));
    // Rung 2 (`:2591-2602`): the encoder on the runtime would take the
    // request but for its image. The one that takes images is on another
    // runtime.
    let blind = fleet((7, 7), [Enc::on(7), Enc::on(8).seeing()]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    // The same rung where no encoder takes images.
    let blind = fleet((7, 7), [Enc::on(7), Enc::on(8)]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    // Both on the runtime: the item goes to the one that takes images.
    let seeing = fleet((7, 7), [Enc::on(7), Enc::on(7).seeing()]);
    assert_eq!(answered(&seeing, image, seven), Ok(1));
    // Rung 4 (`:2609-2610`), for an image whose item is a reference. The
    // encoder on the runtime lacks more than vision: it processes no
    // reference. The pushing encoder on another runtime processes them and
    // takes no image, so it does not take the media (`:2606`).
    let far = fleet((7, 7), [Enc::on(7), Enc::on(8).pushing().processing(false)]);
    assert_eq!(answered(&far, both, seven), Err("encode-media"));
    // Rung 3 (`:2603-2608`), for a reference alone: that pushing encoder
    // takes the media, and the rung reads no wire.
    assert_eq!(answered(&far, reference, seven), Err("ec-compatible"));
    // Rung 4: an encoder that processes references and does not push is no
    // pushing encoder for rung 3. The classic router's rendezvous encoder
    // takes no reference, whatever it states (`:2580`).
    let far = fleet((7, 7), [Enc::on(7), Enc::on(8).processing(false)]);
    assert_eq!(answered(&far, reference, seven), Err("encode-media"));
}

/// A demand for the media is named in the pass's order, each part of it
/// with the request's own facts: where an encoder would take the request
/// but for its images, the images are named, whether the request states
/// its vision and its references as demands or not.
///
/// The classic router lifts vision first
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2591-2602`
/// on main ccc411cf0), ahead of its refusal for the media (`:2609-2610`).
/// Its test of the media asks the references, the pipeline's pin and then
/// vision (`MediaDemands::accepts`, `:1566-1568` and `:1575-1577`).
#[test]
fn a_demand_for_the_media_is_named_in_the_passs_order() {
    let both = (true, true);
    // The first encoder pushes with its role, processes references and
    // takes no image. The second is a rendezvous encoder that takes
    // images: it takes no reference (`:2580`).
    let apart = fleet(
        (0, 0),
        [Enc::on(0).pushing().processing(false), Enc::on(0).seeing()],
    );
    let stated = Demands {
        vision: true,
        references: References::Any,
        ..Demands::default()
    };
    let none = Demands::default();
    assert_eq!(answered(&apart, both, none), Err("encode-vision"));
    assert_eq!(answered(&apart, both, stated), Err("encode-vision"));
    // THE PIN. Both encoders push with their role and process references:
    // the first by its own pipeline, and it takes images, the second by
    // its caller's, and it takes none. A request whose references are held
    // to its caller's pipeline (the classic router's `PipelinePin::Only`,
    // `:1586`) leaves the second alone, which would take it but for its
    // image (`:1567`, then `:1576`).
    let pinned = fleet(
        (0, 0),
        [
            Enc::on(0).pushing().processing(false).seeing(),
            Enc::on(0).pushing().processing(true),
        ],
    );
    let callers = Demands {
        references: References::Caller,
        ..Demands::default()
    };
    assert_eq!(answered(&pinned, both, callers), Err("encode-vision"));
    // Under no pin the first takes the request.
    let any = Demands {
        references: References::Any,
        ..Demands::default()
    };
    assert_eq!(answered(&pinned, both, any), Ok(0));
    // No encoder on the pin's side: the one that processes references by
    // its own pipeline would not take the request with its image lifted
    // either, and it does not take the media. Rung 4 (`:2609-2610`).
    let own = fleet((0, 0), [Enc::on(0).pushing().processing(false), Enc::on(0)]);
    assert_eq!(answered(&own, both, callers), Err("encode-media"));
}

/// Where no encoder is on the runtime a request stays on, the gap is named
/// by the rest of the pass's order, which reads no wire: a pushing encoder
/// that takes the media, then the media the request names, then the
/// encoders.
///
/// The classic router's last three rungs
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2603-2613`
/// on main ccc411cf0). Its rung for a pushing encoder asks whether the
/// encoder takes the media (`:2606`, `MediaDemands::accepts`,
/// `:1575-1577`), and reads no wire and no role.
#[test]
fn no_encoder_on_the_requests_runtime_is_named_by_what_stands_registered() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let (image, reference, bare) = ((true, false), (false, true), (false, false));
    // No encoder pushes. Rung 4 (`:2609-2610`) for a request of an image,
    // and rung 5 (`:2611-2612`) for one that names no media: it holds no
    // image, its item is no reference, and it states no pin.
    let plain = fleet((7, 7), [Enc::on(8).seeing(), Enc::on(8)]);
    assert_eq!(answered(&plain, image, seven), Err("encode-media"));
    assert_eq!(answered(&plain, bare, seven), Err("encoders"));
    // An encoder pushes and takes images. Rung 3 (`:2603-2608`) for the
    // image, and for the request that names no media too: under no pin
    // every encoder takes such a request (`:1566-1568`, `:1575-1577`).
    let pushing = fleet((7, 7), [Enc::on(8).seeing().pushing(), Enc::on(8)]);
    assert_eq!(answered(&pushing, image, seven), Err("ec-compatible"));
    assert_eq!(answered(&pushing, bare, seven), Err("ec-compatible"));
    // UNDER A PIN, the request's references held to its caller's pipeline
    // (the classic router's `PipelinePin::Only`, `:1586`), a pushing
    // encoder answers rung 3 on the pin's side alone (`:1567`).
    let pinned = Demands {
        references: References::Caller,
        ..seven
    };
    let callers = fleet((7, 7), [Enc::on(8).pushing().processing(true), Enc::on(8)]);
    assert_eq!(answered(&callers, reference, pinned), Err("ec-compatible"));
    // On the other side it takes no such media, and the request names
    // some: rung 4 (`:1570-1572`).
    let own = fleet((7, 7), [Enc::on(8).pushing().processing(false), Enc::on(8)]);
    assert_eq!(answered(&own, reference, pinned), Err("encode-media"));
}

/// A side of the pair that a demand leaves nobody is said behind every
/// answer for the encoders and ahead of the pair's own: a gap of the
/// encoders' membership first, then encoders none of which is open, then
/// the side's stage. No key is placed.
///
/// The classic router answers its encoders
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2587-2613`
/// on main ccc411cf0) ahead of the pairs (`:2635-2645`) and of the pair's
/// pick (`:2655`).
#[test]
fn a_side_its_demand_leaves_nobody_is_said_behind_the_encoders_answers() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let image = (true, false);
    // The one prefill is on another runtime than the request's. Rung 2
    // (`:2591-2602`): the encoders on the runtime take no image.
    let blind = fleet((8, 7), [Enc::on(7), Enc::on(7)]);
    assert_eq!(answered(&blind, image, seven), Err("encode-vision"));
    // Rung 4 (`:2609-2610`): no encoder is on the runtime either.
    let far = fleet((8, 7), [Enc::on(8).seeing(), Enc::on(8)]);
    assert_eq!(answered(&far, image, seven), Err("encode-media"));
    // Rung 1 (`:2589-2590`): the encoders on the runtime take the request
    // and none is ready.
    let down = fleet((8, 7), [Enc::on(7).seeing(), Enc::on(7).seeing()]);
    for place in 0..2 {
        down.0.worker(2, place).set_status(WorkerStatus::NotReady);
    }
    assert_eq!(answered(&down, image, seven), Err("encoders"));
    // An encoder is open: the side's stage, the prefills' and the decodes'.
    for pair in [(8, 7), (7, 8)] {
        let open = fleet(pair, [Enc::on(7).seeing(), Enc::on(7)]);
        assert_eq!(answered(&open, image, seven), Err("wires"), "{pair:?}");
    }
    // Both sides on the runtime: the item goes to the open encoder.
    let whole = fleet((7, 7), [Enc::on(7).seeing(), Enc::on(7)]);
    assert_eq!(answered(&whole, image, seven), Ok(0));
}

/// A host's places for the encoders stand beside a demand as beside none.
/// The pass reads every encoder for what the model takes, and the places
/// for what this request may reach. An encoder at the places that does not
/// meet the demand, beside one outside them that meets it and takes the
/// request, holds the request off every encoder that takes it. Where no
/// encoder meets the demand, the gap of the membership stands whatever the
/// places are. A side the demand leaves nobody is said ahead of the
/// encoders' places, as a gap of the pair's membership is.
///
/// The classic router states no places of an encoder list, so it has no
/// line for the first state. The last is its rung 4
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2609-2610`
/// on main ccc411cf0).
#[test]
fn a_hosts_places_for_the_encoders_stand_beside_a_demand() {
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let image = (true, false);
    // The host holds the request to the first encoder, which takes images
    // on another runtime. The second takes them on the request's.
    let mut held = fleet((7, 7), [Enc::on(8).seeing(), Enc::on(7).seeing()]);
    held.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&held, image, seven), Err("places"));
    // Held to the second, the item goes there.
    held.0.encoder_places = Some(vec![1]);
    assert_eq!(answered(&held, image, seven), Ok(1));
    // No encoder is on the request's runtime.
    let mut far = fleet((7, 7), [Enc::on(8), Enc::on(8).seeing()]);
    far.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&far, image, seven), Err("encode-media"));
    // The one prefill is on another runtime, and the host holds the request
    // off the encoder that takes it: the side's stage is said first.
    let mut both = fleet((8, 7), [Enc::on(8).seeing(), Enc::on(7).seeing()]);
    both.0.encoder_places = Some(vec![0]);
    assert_eq!(answered(&both, image, seven), Err("wires"));
}

/// A demand leaves what a host states beside each list as it stands. The
/// encoders' mask and the decodes' are read under a demand as under none,
/// and the decodes are judged among the places their host states. The
/// worker at place 0 of each list reports the shorter queue, so with no
/// veto the pair and the encoder are of that place.
#[test]
fn a_demand_leaves_what_a_host_states_beside_each_list_as_it_stands() {
    let mut host = Host::of(2, 2, 2);
    host.loads = Some(reports(0));
    host.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for list in 0..3 {
        host.says(list, |_| on(7));
    }
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let mut at = |host: &Host| {
        let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        ((prefill, decode_of(&decision)), encoders)
    };
    assert_eq!(at(&host), ((Some(0), Some(0)), vec![0]));
    // The first encoder is masked: the key moves alone.
    host.encoder_vetoes = [vec![0], Vec::new()];
    assert_eq!(at(&host), ((Some(0), Some(0)), vec![1]));
    host.encoder_vetoes = Default::default();
    // The first decode is masked: the decode moves alone.
    host.vetoes = [Default::default(), [vec![0], Vec::new()]];
    assert_eq!(at(&host), ((Some(0), Some(1)), vec![0]));
    host.vetoes = Default::default();
    // The host holds the request to the first decode, and the second alone
    // is on its runtime: no decode at its places meets the demand.
    host.says(1, |place| on(if place == 0 { 8 } else { 7 }));
    host.places = [None, Some(vec![0])];
    let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((gap(&decision), encoders.len()), (Some("wires"), 0));
}

/// A stage of the encode profile is handed the encoders' mask and their
/// hold under a demand as under none. No stock stage of the encode side
/// reads a hold, so a filter of the host's own build notes what it is
/// handed.
#[test]
fn a_stage_of_the_encode_profile_reads_the_encoders_hold_under_a_demand() {
    let handed = Handed::default();
    let kept = (Arc::clone(&handed), Arc::new(Mutex::new(false)));
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("reads-vetoes", move || {
            Box::new(ReadsVetoes(Arc::clone(&kept.0), Arc::clone(&kept.1)))
        })
        .expect("a free filter name");
    let said = (&[of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let mut host = filtering("reads-vetoes", true, &catalog, 2);
    for list in 0..3 {
        host.says(list, |_| on(7));
    }
    host.encoder_vetoes = [vec![1], vec![1]];
    let seven = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for demands in [Demands::default(), seven] {
        host.demands = demands;
        let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(encoders.len(), 1, "{demands:?}");
        let read = std::mem::take(&mut *handed.lock());
        assert_eq!(read, [(vec![1], vec![1])], "{demands:?}");
    }
}

/// What an encode request's lists do not decide stands beside a demand as
/// without one, and is the pair's to answer: a subset hint sheds the
/// request under its name, and places or a mask of the request's own
/// decline it under the places' name. No key stays placed.
#[test]
fn a_demand_beside_what_the_lists_do_not_decide_is_answered_as_a_pairs() {
    let host = Host::of(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    let stating = |constraints: Constraints<'static>| Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands,
            ..constraints
        },
    };
    let hint = Constraints {
        subset_hint: Some(0),
        ..Constraints::default()
    };
    let own_places = Constraints {
        places: Some(&[0]),
        ..Constraints::default()
    };
    let own_mask = Constraints {
        stalled: &[0],
        ..Constraints::default()
    };
    let lists = host.lists(said);
    let mut answer = |constraints| {
        let mut request = stating(constraints);
        let decision = lists.decide(&host.engine, None, now, &mut request, items, &mut placed);
        let pair = lists
            .pair
            .decide(&host.engine, None, now, &mut stating(constraints), None);
        assert!(placed.encoders().is_empty(), "no key stays placed");
        let named = |decision: &Decision| match decision {
            Decision::Shed(shed) => (shed.reason, shed.emptied_by),
            other => panic!("not shed: {other:?}"),
        };
        assert_eq!(named(&decision), named(&pair));
        named(&decision)
    };
    assert_eq!(answer(hint), (ShedReason::NoEndpoints, SUBSET_HINT));
    assert_eq!(answer(own_places), (ShedReason::PolicyDeclined, "places"));
    assert_eq!(answer(own_mask), (ShedReason::PolicyDeclined, "places"));
}

/// A retry of an encode request is decided among the places of each list
/// on its wire, where its decode must take images. The first decode is on
/// the wire and takes no image, the second takes images off the wire, and
/// the third takes images on it: the retry's decode is the third. The
/// engine admits the decodes that take images and numbers the places with
/// them, so the place of the first decode opens no other.
///
/// The classic router decides a retry of an encode request as its pair
/// alone, held to the wire of the plan it kept
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:773-782`
/// and `:867-902` on main c0019b84c). It asks the decode's vision there
/// again where the encoders push (`:886-895`), and keeps the decode to the
/// workers on that wire that take images while a pair on the wire has one
/// (`:2431-2438`). Where the wire's decodes take none it hands the decode
/// pool as it is, and its dispatch refuses the side (`:2403-2407`). The
/// engine names that retry `places`. The name tells it from a retry whose
/// wire holds no decode, which is shed as its pair alone is.
#[test]
fn a_retry_of_an_encode_request_takes_a_decode_on_its_wire_that_takes_images() {
    let mut host = Host::of(2, 3, 1);
    // The host says of the second and the third decode that they take
    // images.
    let (decodes, blind) = (Arc::clone(host.lists[1].workers()), url(1, 0));
    host.lists[1] = PublishedList::with_facts(decodes, |worker| FixedFacts {
        vision: worker.url() != blind,
        ..FixedFacts::default()
    });
    let said = (&[of(1)][..], &[1, 1][..]);
    // No item: the first dispatch sent the encode jobs. The decode is held
    // to the ones that take images still.
    let retried = EncodeItems {
        decode_images: true,
        ..EncodeItems::default()
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let asked = || Request {
        id: b"",
        facts: RequestFacts {
            model: "model-a",
            phase: Phase::Prefill,
            attempt: 1,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let mut decode_under = |host: &Host| {
        let lists = host.lists(said);
        let decision = lists.decide(&host.engine, None, now, &mut asked(), retried, &mut placed);
        assert!(placed.encoders().is_empty(), "a retry places no item");
        (gap(&decision), decode_of(&decision))
    };
    // The wire holds the first and the third decode, and both prefills.
    host.places = [Some(vec![0, 1]), Some(vec![0, 2])];
    assert_eq!(decode_under(&host), (None, Some(2)));
    // It holds the first and the second.
    host.places = [Some(vec![0, 1]), Some(vec![0, 1])];
    assert_eq!(decode_under(&host), (None, Some(1)));
    // It holds the first alone: the request is held off every decode that
    // takes images, and no gap of the membership says so.
    host.places = [Some(vec![0, 1]), Some(vec![0])];
    assert_eq!(decode_under(&host), (Some("places"), None));
    // It holds no decode: the retry is shed as its pair alone is.
    host.places = [Some(vec![0, 1]), Some(Vec::new())];
    let pair = host.lists(said).pair;
    let alone = gap(&pair.decide(&host.engine, None, now, &mut asked(), None));
    assert!(alone.is_some_and(|stage| stage != "places"), "{alone:?}");
    assert_eq!(decode_under(&host), (alone, None));
}

/// A list's places that name no worker leave the request no worker of that
/// list. With every worker of the list admitted the pair's own pass reads
/// them, so the request is shed as its pair alone is shed
/// ([`PairLists::decide`]), and no key is placed.
#[test]
fn places_that_name_no_worker_shed_an_encode_request_as_they_shed_its_pair() {
    let mut host = Host::of(2, 2, 1);
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let nobody = || Some(Vec::new());
    for held in [[nobody(), None], [None, nobody()], [nobody(), nobody()]] {
        let asked = || Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: Phase::Prefill,
                seed: 41,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        };
        host.places = [None, None];
        let lists = host.lists(said);
        let decision = lists.decide(&host.engine, None, now, &mut asked(), items, &mut placed);
        assert!(decision.pick().is_some(), "not a pick: {decision:?}");
        host.places = held;
        let lists = host.lists(said);
        let decision = lists.decide(&host.engine, None, now, &mut asked(), items, &mut placed);
        let pair = lists
            .pair
            .decide(&host.engine, None, now, &mut asked(), None);
        let named = |decision: &Decision| match decision {
            Decision::Shed(shed) => (shed.reason, shed.emptied_by),
            other => panic!("not shed under {:?}: {other:?}", host.places),
        };
        assert_eq!(named(&decision), named(&pair));
        assert!(placed.encoders().is_empty(), "{:?}", host.places);
    }
}

/// An encode request's pair reads each side's standing vetoes beside that
/// side's list. The worker at one place of each list reports the shorter
/// queue, so with no veto the pair and the encoder are of that place. A
/// veto on the prefill there, with a hold or without, moves the prefill
/// alone: the decode and the encoder at that place still take the request.
/// A veto on the decode there moves the decode alone. Where the engine
/// admits a part of the prefills for the items, the mask is read as its
/// host numbered it: masking the third prefill leaves the first, the
/// other one an encoder can hand to. A side masked
/// whole is paired by the pair's default, which lifts the liveness veto
/// and never takes a place a hold stands on: under a hold on every place
/// of a side no pair is made, and what was placed is emptied.
#[test]
fn an_encode_requests_pair_reads_each_sides_vetoes() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for held in [false, true] {
        for masked in [0_usize, 1] {
            let other = 1 - masked;
            let on = |place: usize| {
                let mask = vec![place as u32];
                [mask.clone(), if held { mask } else { Vec::new() }]
            };
            host.loads = Some(reports(masked));
            host.vetoes = Default::default();
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(
                (pair, encoders),
                ((Some(masked), Some(masked)), vec![masked])
            );
            // The prefill at the place is vetoed, and no decode.
            host.vetoes = [on(masked), Default::default()];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(pair, (Some(other), Some(masked)), "held {held}");
            assert_eq!(encoders, vec![masked], "held {held}");
            // The decode at the place is vetoed, and no prefill.
            host.vetoes = [Default::default(), on(masked)];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            let pair = (prefill, decode_of(&decision));
            assert_eq!(pair, (Some(masked), Some(other)), "held {held}");
            assert_eq!(encoders, vec![masked], "held {held}");
        }
    }
    // A side masked whole: the pair's default pairs past the mask, and the
    // key is placed. Under a hold on every place of the side no pair is
    // made, and what was placed is emptied.
    let whole = |held: bool| [vec![0, 1], if held { vec![0, 1] } else { Vec::new() }];
    for side in 0..2 {
        host.vetoes = Default::default();
        host.vetoes[side] = whole(false);
        let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(decision.trace().lifted, LiftedVeto::Liveness, "side {side}");
        assert!(prefill.is_some() && encoders.len() == 1, "side {side}");
        host.vetoes[side] = whole(true);
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert!(
            decision.pick().is_none() && encoders.is_empty(),
            "side {side}"
        );
    }
    host.vetoes = [whole(true), Default::default()];
    let (decision, _, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(gap(&decision), Some("healthy"));

    // The second prefill's class holds no encoder: the engine admits the
    // first and the third, and reads the mask by the host's own numbers.
    let mut host = Host::of(3, 1, 1);
    let said = (&[of(1)][..], &[1, 2, 1][..]);
    for (masked, left) in [(2, 0), (0, 2)] {
        host.vetoes = [[vec![masked], Vec::new()], Default::default()];
        for _ in 0..8 {
            let (_, prefill, _) = host.decide(said, &keys, None, &mut placed);
            assert_eq!(prefill, Some(left), "masked {masked}");
        }
    }
    // A mask on the prefill left out masks neither of the two admitted.
    host.vetoes = [[vec![1], Vec::new()], Default::default()];
    let (_, prefill, _) = host.decide(said, &keys, None, &mut placed);
    assert!(matches!(prefill, Some(0 | 2)), "{prefill:?}");
}

/// The encoders read their own list's standing vetoes, stated beside it.
/// The worker at one place of each list reports the shorter queue, so with
/// no veto the pair and the encoder are of that place. A veto on the
/// encoder there, with a hold or without, moves the key alone: the pair
/// stays. A place past the list's end masks nothing. The encode side lifts
/// no such veto: with every encoder masked the request is shed under the
/// encode side's stage, as with no encoder ready, and what was placed is
/// emptied.
#[test]
fn an_encode_requests_encoders_read_their_own_lists_vetoes() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for held in [false, true] {
        for masked in [0_usize, 1] {
            let other = 1 - masked;
            let at = Some(masked);
            host.loads = Some(reports(masked));
            for free in [[vec![], vec![]], [vec![7], vec![7]]] {
                host.encoder_vetoes = free;
                let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
                assert_eq!(
                    ((prefill, decode_of(&decision)), encoders),
                    ((at, at), vec![masked])
                );
            }
            // The encoder at the place is vetoed, and no worker of the pair.
            let mask = vec![masked as u32];
            host.encoder_vetoes = [mask.clone(), if held { mask } else { Vec::new() }];
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            assert_eq!((prefill, decode_of(&decision)), (at, at), "held {held}");
            assert_eq!(encoders, vec![other], "held {held}");
        }
    }
    for holds in [vec![], vec![1], vec![0, 1]] {
        host.encoder_vetoes = [vec![0, 1], holds];
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(
            gap(&decision),
            Some("encoders"),
            "{:?}",
            host.encoder_vetoes
        );
        assert!(encoders.is_empty(), "{:?}", host.encoder_vetoes);
    }
}

/// A mask names places of the encoder list, whatever part of the list a
/// key is offered. The second encoder is of another class than the prefill
/// names, so a key is offered the first and the third: masking the third
/// leaves the first, and masking the first leaves the third. A mask on the
/// encoder left out moves no key: the third encoder reports the shorter
/// queue and keeps the key, though it is the second of the two offered.
/// With both of the class masked the prefill is admitted no more than with
/// neither of them ready, and the two sheds name one stage.
#[test]
fn an_encoders_mask_names_places_of_the_list_under_a_class_that_holds_a_part_of_it() {
    let mut host = Host::of(1, 1, 3);
    let said = (&[of(1), of(2), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for (masked, left) in [(2, 0), (0, 2)] {
        host.encoder_vetoes = [vec![masked], Vec::new()];
        for _ in 0..8 {
            let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
            assert_eq!(encoders, vec![left], "masked {masked}");
        }
    }
    // The encoder of the other class masked, with none and beside it: the
    // key stays on the third encoder, which reports the shorter queue.
    let queued = |place, queued| (url(2, place), one_rank_load(queued, 0.1, 1_000.0));
    host.loads = Some(LoadSnapshot::from_loads_for_test(vec![
        queued(0, 5),
        queued(2, 0),
    ]));
    for masked in [Vec::new(), vec![1]] {
        host.encoder_vetoes = [masked, Vec::new()];
        let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(encoders, vec![2], "{:?}", host.encoder_vetoes);
    }
    host.loads = None;
    // The prefill's class masked whole, beside an encoder of another
    // class that no veto holds back.
    host.encoder_vetoes = [vec![0, 2], Vec::new()];
    let (vetoed, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert!(vetoed.pick().is_none() && encoders.is_empty());
    host.encoder_vetoes = Default::default();
    for place in [0, 2] {
        host.worker(2, place).set_status(WorkerStatus::NotReady);
    }
    let (unready, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert!(unready.pick().is_none() && encoders.is_empty());
    assert!(gap(&vetoed).is_some());
    assert_eq!(gap(&vetoed), gap(&unready));
}

/// The pair is picked where an encoder is open, under the encoders' vetoes
/// as under their readiness: a prefill whose class is masked whole steps
/// aside for the prefill of a class that holds an open encoder, with a
/// hold or without.
#[test]
fn a_prefill_whose_encoders_are_all_vetoed_steps_aside() {
    let mut host = Host::of(2, 2, 3);
    // Encoders 0 and 1 hand to prefill 0, encoder 2 to prefill 1.
    let said = (&[of(1), of(1), of(2)][..], &[1, 2][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for held in [false, true] {
        for (masked, prefill_left) in [(vec![0, 1], 1), (vec![2], 0)] {
            let holds = if held { masked.clone() } else { Vec::new() };
            host.encoder_vetoes = [masked.clone(), holds];
            for _ in 0..8 {
                let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
                assert_eq!(prefill, Some(prefill_left), "{masked:?} held {held}");
                let class = said.1[prefill_left];
                assert_eq!(encoders.len(), 1);
                assert!(
                    encoders.iter().all(|&at| said.0[at].class == class),
                    "{masked:?} held {held}: {encoders:?}"
                );
                assert!(
                    encoders.iter().all(|&at| !masked.contains(&(at as u32))),
                    "{masked:?} held {held}: {encoders:?}"
                );
            }
        }
    }
}

/// The masks and the holds a stage of the encode profile was handed in its
/// constraints, each pair once, in the order it first met them.
type Handed = Arc<Mutex<Vec<(Vec<u32>, Vec<u32>)>>>;

/// A filter of a host's own build that keeps every row and notes the mask
/// and the hold its constraints state, and whether a row it was handed
/// carries a veto's bit of its own.
#[derive(Debug)]
struct ReadsVetoes(Handed, Arc<Mutex<bool>>);

impl Filter for ReadsVetoes {
    fn name(&self) -> &'static str {
        "reads-vetoes"
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
        *self.1.lock() |= row.health.stalled || row.health.breaker_open;
        let handed = (cx.stalled.to_vec(), cx.held.to_vec());
        let mut seen = self.0.lock();
        if !seen.contains(&handed) {
            seen.push(handed);
        }
        true
    }
}

/// A host of one prefill and one decode under the stock encode document
/// whose encode profile holds the filter `filter` of the host's own build:
/// in its stock filters' stead where `alone`, and behind them else.
fn filtering(filter: &'static str, alone: bool, catalog: &StageRegistry, encoders: usize) -> Host {
    let mut document = stock();
    let encode = document.profiles.get_mut("encode");
    let filters = &mut encode.expect("the encode profile").filter;
    if alone {
        filters.clear();
    }
    filters.push(filter.into());
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, catalog, &[]);
    Host::under(spec.expect("a valid document"), 1, 1, encoders)
}

/// A stage of the encode profile reads the encoders' mask and their hold
/// in its constraints. The first encoder is of another class than the
/// prefill names. Where the engine asks which encoders are open, the two
/// are numbered by the list. A key is offered the open encoders of the
/// class, and its stages read the two numbered with those: under a profile
/// whose filters keep a masked encoder open, the third encoder is the
/// second of the two offered. Under the stock filters the masked encoder is
/// not open, so a key is offered the second alone, under no mask. A hold
/// on a part of the mask is handed on as that part. A place past the
/// list's end is handed on as stated and names no encoder. The mask stays
/// beside the rows: no row a stage is handed carries a veto's bit.
#[test]
fn a_stage_of_the_encode_profile_reads_the_encoders_mask_and_hold() {
    let (handed, written) = (Handed::default(), Arc::new(Mutex::new(false)));
    let kept = (Arc::clone(&handed), Arc::clone(&written));
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("reads-vetoes", move || {
            Box::new(ReadsVetoes(Arc::clone(&kept.0), Arc::clone(&kept.1)))
        })
        .expect("a free filter name");
    let said = (&[of(2), of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let read = || std::mem::take(&mut *handed.lock());
    let none = || (Vec::new(), Vec::new());
    // The filter alone: no stage holds a masked encoder back.
    let mut host = filtering("reads-vetoes", true, &catalog, 3);
    host.encoder_vetoes = [vec![2], vec![2]];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [(vec![2], vec![2]), (vec![1], vec![1])]);
    host.encoder_vetoes = [vec![1, 9], Vec::new()];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [(vec![1, 9], Vec::new()), (vec![0], Vec::new())]);
    host.encoder_vetoes = [vec![1, 2], vec![2]];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [(vec![1, 2], vec![2]), (vec![0, 1], vec![1])]);
    host.encoder_vetoes = Default::default();
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders.len(), 1);
    assert_eq!(read(), [none()]);
    // Behind the stock filters: the third encoder, masked under a hold,
    // is not open, and the second takes the key.
    let mut host = filtering("reads-vetoes", false, &catalog, 3);
    host.encoder_vetoes = [vec![2], vec![2]];
    let (_, _, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!(encoders, vec![1]);
    assert_eq!(read(), [(vec![2], vec![2]), none()]);
    assert!(!*written.lock());
}

/// A filter of a host's own build that opens a scope over the rows it is
/// handed, as a plugin's stage does, counts the scopes opened and keeps
/// every row.
#[derive(Debug)]
struct ShownRows(Arc<Mutex<u32>>);

impl Filter for ShownRows {
    fn name(&self) -> &'static str {
        "shown-rows"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

impl DecisionScope for ShownRows {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        *self.0.lock() += 1;
    }

    fn close(&self) {}
}

/// An encode profile that shows its rows to a stage is declined for a
/// request with items under the stage `encode-scope`, with an encoder's
/// veto as with none: no scope is opened over the encoders and no key is
/// placed either way. So no mask need be written into an encoder's record.
#[test]
fn an_encode_profile_that_shows_its_rows_is_declined_under_a_veto_as_under_none() {
    let opened = Arc::new(Mutex::new(0));
    let counted = Arc::clone(&opened);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown-rows", move || {
            Box::new(ShownRows(Arc::clone(&counted)))
        })
        .expect("a free filter name");
    let mut host = filtering("shown-rows", false, &catalog, 2);
    let said = (&[of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    for vetoes in [[vec![], vec![]], [vec![0], vec![]], [vec![0], vec![0]]] {
        host.encoder_vetoes = vetoes;
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(
            declined_under(&decision),
            Some("encode-scope"),
            "{:?}",
            host.encoder_vetoes
        );
        assert!(encoders.is_empty(), "{:?}", host.encoder_vetoes);
        assert_eq!(*opened.lock(), 0, "{:?}", host.encoder_vetoes);
    }
}

/// An encode request that states a mask of its own is declined under the
/// stage `places`, as its pair's own decision declines it, and no key is
/// placed: the mask names places of one list, and each side's vetoes are
/// stated beside its list. So the request is answered alike at its first
/// decision and at its decode asked again, which is the pair's. What a
/// pair is not narrowed by is answered first: a hint of 0 sheds the same
/// request under its own stage. The same place stated beside the prefill
/// list is passed over, and the request is decided.
#[test]
fn an_encode_request_that_states_a_mask_of_its_own_is_declined_under_the_places_name() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    // A key is placed first, so a decline that left it would show.
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert!(prefill.is_some() && encoders.len() == 1);
    for own in [[vec![1], vec![]], [vec![1], vec![1]], [vec![], vec![1]]] {
        host.own = own;
        let (decision, _, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!(declined_under(&decision), Some("places"), "{:?}", host.own);
        assert!(encoders.is_empty(), "{:?}", host.own);
        let (decision, _, _) = host.decide(said, &keys, Some(0), &mut placed);
        assert_eq!(gap(&decision), Some("subset-hint"), "{:?}", host.own);
    }
    host.own = Default::default();
    host.vetoes = [[vec![1], Vec::new()], Default::default()];
    for _ in 0..8 {
        let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert_eq!((prefill, encoders.len()), (Some(0), 1));
    }
}

/// The request's constraints reach each of the three sides: a worker its
/// host excludes steps aside in its own list while another is left, though
/// it reports the shorter queue. The classic router does the same on a
/// pair's two sides for the engines a failed attempt used
/// (`model_gateway/src/routers/common/placement.rs:1492-1493` and
/// `:1568-1569` on main ddd8a44cb). It names no encoder tried
/// (`model_gateway/src/routers/grpc/context.rs:1577-1581`) and places each
/// item with no word of that list
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2324-2338`),
/// so a host that excludes a pair's workers alone reads its answer.
#[test]
fn a_worker_the_requests_host_excludes_steps_aside_in_each_of_the_three_lists() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    host.loads = Some(reports(0));
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    let first = |list| worker_id(host.worker(list, 0).as_ref());
    host.excluded = [0, 1, 2].map(first).to_vec();
    let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(1), vec![1]));
    assert_eq!(decode_of(&decision), Some(1));
}

/// A host whose three lists are each two data-parallel engines of two
/// ranks, engine after engine: the worker at `place` of a list is a rank of
/// that list's engine `place / 2`.
fn ranked() -> Host {
    let mut host = Host::of(4, 4, 4);
    let types = [WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode];
    for (list, worker_type) in types.into_iter().enumerate() {
        let rank = |place: usize| {
            let spec = WorkerSpec {
                worker_type,
                ..WorkerSpec::new(format!("grpc://list-{list}-engine-{}:9000", place / 2))
            };
            let built = <BasicWorkerBuilder>::from_spec(spec).dp_config(place % 2, 2);
            let worker = built.health_config(no_health_check()).build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker) as Arc<dyn Worker>
        };
        let ranks: Arc<[Arc<dyn Worker>]> = (0..4).map(rank).collect();
        host.lists[list] = PublishedList::with_facts(ranks, |_| FixedFacts::default());
    }
    host
}

/// An encode request's retry leaves every rank of the engines it tried,
/// each of its three lists by its own engines, as a pair's retry does over
/// its two. A tried prefill takes its engine's other rank out of the
/// prefills and leaves the decodes and the encoders as they were. A tried
/// decode and a tried encoder do the same on their lists, and the three
/// together move all three. Named the tried rank alone, each list kept its
/// engine's other rank.
#[test]
fn an_encode_requests_retry_leaves_every_rank_of_the_engines_it_tried() {
    use std::collections::BTreeSet;

    let mut host = ranked();
    let said = (&[of(1), of(1), of(1), of(1)][..], &[1, 1, 1, 1][..]);
    let keys = [Identity::plain("item")];
    // One rank of the first engine of each list.
    let rank = |list: usize, place: usize| worker_id(host.worker(list, place).as_ref());
    let (prefill, decode, encoder) = (rank(0, 1), rank(1, 0), rank(2, 1));
    let mut placed = EncodePlaced::new();
    // The engines a retry's prefill, decode and encoder stand on, over the
    // draws of the three lists.
    let mut landed = |tried: &[WorkerId]| {
        let mut on = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
        host.tried = tried.to_vec();
        for seed in 0..32 {
            host.seed = seed;
            let (decision, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
            on[0].insert(prefill.expect("a pick") / 2);
            on[1].insert(decode_of(&decision).expect("a pair") / 2);
            on[2].extend(encoders.iter().map(|&at| at / 2));
        }
        on
    };
    let (both, second) = (BTreeSet::from([0, 1]), BTreeSet::from([1]));
    let untried = [both.clone(), both.clone(), both.clone()];
    assert_eq!(landed(&[]), untried, "nobody tried");
    assert_eq!(
        landed(&[prefill]),
        [second.clone(), both.clone(), both.clone()],
        "the tried prefill's engine steps aside, and no other list moves"
    );
    assert_eq!(
        landed(&[decode]),
        [both.clone(), second.clone(), both.clone()],
        "the tried decode's engine steps aside, and no other list moves"
    );
    assert_eq!(
        landed(&[encoder]),
        [both.clone(), both, second.clone()],
        "the tried encoder's engine steps aside, and no other list moves"
    );
    assert_eq!(
        landed(&[prefill, decode, encoder]),
        [second.clone(), second.clone(), second],
        "three tried workers move all three lists"
    );
}

/// The workers an encode request's retry is decided to have tried stand in
/// the calling thread's own list, as a single request's do. A first
/// attempt takes no list, and neither does a retry over workers that each
/// stand alone. A retry over ranks grows the list once and hands it back
/// behind its decision: the retries behind it allocate nothing for it.
#[test]
fn an_encode_requests_retry_hands_the_threads_list_back() {
    let mut host = ranked();
    let said = (&[of(1), of(1), of(1), of(1)][..], &[1, 1, 1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    // Where the thread's list stands and what it holds room for.
    let kept = || {
        let list = single::TRIED.take();
        let stands = (list.as_ptr(), list.capacity());
        single::TRIED.set(list);
        stands
    };
    let mut asked = |host: &Host| {
        let (decision, ..) = host.decide(said, &keys, None, &mut placed);
        assert!(decision.pick().is_some(), "a pair");
    };
    asked(&host);
    assert_eq!(kept().1, 0, "a first attempt takes no list");
    let mut alone = Host::of(4, 4, 4);
    alone.tried = vec![worker_id(alone.worker(0, 1).as_ref())];
    asked(&alone);
    assert_eq!(kept().1, 0, "nor a retry over workers that stand alone");
    host.tried = vec![worker_id(host.worker(0, 1).as_ref())];
    asked(&host);
    let grown = kept();
    assert!(grown.1 >= 2, "the tried rank and its engine's other rank");
    asked(&host);
    assert_eq!(kept(), grown, "the list is kept as it grew");
}

/// The pair's records take their pair classes and their host's admission
/// by each worker's place in its own list, and the engine's call takes the
/// table of the classes that pair: a decode is its prefill's partner though
/// another reports the shorter queue, and a prefill its host says is at its
/// limit steps aside. The classic router picks an encode request's pair so
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2217-2229`
/// on main ddd8a44cb): it draws the decode from its prefill's partners
/// (`model_gateway/src/routers/common/placement.rs:1551-1553`) and, under
/// its prefill admission, takes a prefill at its limit out before its
/// policy picks (`:1470-1473`).
#[test]
fn the_pair_is_one_its_hosts_classes_pair_and_a_prefill_at_its_limit_steps_aside() {
    let mut host = Host::of(2, 2, 2);
    // Prefill 0 pairs with decode 1 alone, and prefill 1 with decode 0.
    host.partners = PartnerClasses::number(2, [&[1u32][..], &[0][..]]);
    host.loads = Some(reports(0));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (decision, prefill, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, decode_of(&decision)), (Some(0), Some(1)));
    host.gates = Gates(|prefill| prefill != 0, |_| true);
    let (decision, prefill, _) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, decode_of(&decision)), (Some(1), Some(0)));
}

/// A decision asked while this thread's buffers are lent, as a stage asks
/// one from inside its own, takes buffers of its own and answers the same.
#[test]
fn a_decision_asked_inside_a_decision_takes_buffers_of_its_own() {
    let host = Host::of(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (_, prefill, encoders) = BUFFERS.with(|buffers| {
        let _lent = buffers.borrow_mut();
        host.decide(said, &keys, None, &mut placed)
    });
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
}

/// The engine's call is shown the prefill list's pool facts, as a pair's
/// first decision is: a stage of the prefill profile that opens a scope
/// reads the prefill list's size beside its rows, and never the decodes'.
#[test]
fn the_engines_call_is_shown_the_prefill_lists_pool_facts() {
    #[derive(Debug)]
    struct Shown(Arc<Mutex<Vec<(u32, usize)>>>);

    impl Lifecycle for Shown {}

    impl Filter for Shown {
        fn name(&self) -> &'static str {
            "shown-pool"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(self)
        }
    }

    impl DecisionScope for Shown {
        fn open(&self, _: &RequestFacts<'_>, rows: &[Candidate], pool: &PoolFacts<'_>) {
            self.0.lock().push((pool.pool_size, rows.len()));
        }

        fn close(&self) {}
    }

    let shown = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&shown);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown-pool", move || Box::new(Shown(Arc::clone(&kept))))
        .expect("a free filter name");
    let mut document = stock();
    let prefill = document.profiles.get_mut("prefill");
    let filters = &mut prefill.expect("the prefill profile").filter;
    filters.push("shown-pool".into());
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    // One prefill and two decodes: the two lists' sizes differ.
    let host = Host::under(spec.expect("a valid document"), 1, 2, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let mut placed = EncodePlaced::new();
    let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
    assert_eq!((prefill, encoders), (Some(0), vec![0]));
    // The pool's size as its facts say it, and the rows read.
    let shown = shown.lock();
    assert!(
        !shown.is_empty() && shown.iter().all(|&seen| seen == (1, 1)),
        "{shown:?}"
    );
}

/// A host's request as the engine's entries take it: made at `phase` over
/// `lists`, held to `wires`, with whether its decode is sent `later`,
/// whether it states an image (`images`) or a video (`video`), the hard
/// `demands` it states, and the snapshot of `loads` its host gives it,
/// where it gives one.
struct Asks<'a> {
    lists: WorkerLists<'a>,
    phase: Phase,
    wires: WireModes,
    later: bool,
    images: bool,
    video: bool,
    demands: Demands,
    loads: Option<&'a Arc<LoadSnapshot>>,
}

impl RequestMaker for Asks<'_> {
    fn model(&self) -> &str {
        "model-a"
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        Request {
            id: b"",
            facts: RequestFacts {
                model: "model-a",
                phase: self.phase,
                media: MediaCounts {
                    images: u16::from(self.images),
                    video: u16::from(self.video),
                    ..MediaCounts::NONE
                },
                ..RequestFacts::default()
            },
            constraints: Constraints {
                wire_modes: self.wires,
                decode_later: self.later,
                demands: self.demands,
                ..Constraints::default()
            },
        }
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads
    }
}

impl LendsLists for Asks<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.lists
    }
}

/// [`Asks`] under a session key, of a host that counts the key's requests
/// on a worker's object under the name it states.
struct Keyed<'a>(Asks<'a>, SessionCountedUnder);

/// The key of [`Keyed`]'s request, in the clear.
const TALK: &str = "talk-1";

impl RequestMaker for Keyed<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        let mut request = self.0.make(spec);
        request.facts.session_key = Identity::plain(TALK);
        request
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.0.loads()
    }

    fn session_counted_under(&self) -> SessionCountedUnder {
        self.1
    }
}

impl LendsLists for Keyed<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

/// The count of its key's requests each row carried into a stage, with the
/// phase the stage decided for.
type Counts = Arc<Mutex<Vec<(Phase, u16)>>>;

/// A filter of a host's own build that keeps every row and notes the count
/// of the request's key it carries.
#[derive(Debug)]
struct ReadsCounts(Counts);

impl Filter for ReadsCounts {
    fn name(&self) -> &'static str {
        "reads-counts"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.lock().push((facts.phase, row.session_in_flight));
        true
    }
}

/// Under a capped sessions rule each side of an encode request's pair reads
/// the count of its key's requests on a worker's object, as a pair's own
/// decision does. It reads it under the name the request's maker states for
/// that side's session. A maker that says nothing is of a host whose own
/// guard counts: the key's text names both sides. A maker of a host that
/// counts by the decisions it holds says the session's number, and each
/// side keeps a session of its own.
///
/// An encoder's row carries no count under any of those names: an item goes
/// by its side's policy, whatever the request's key.
///
/// The entry of a host that files a pick's lease itself hands its maker's
/// word too ([`Loaded::decide_encode_without_lease`]). Each side reads its
/// count under the name that maker states, and an encoder's row carries
/// none.
///
/// Where the document's one sessions rule states no cap, the document
/// reads no count, and no row carries one, whatever its worker holds,
/// under either entry.
///
/// The classic gateway's sticky map reads the count for the role it pins,
/// under the key's own text, and never for an encoder (`select_sticky` in
/// `model_gateway/src/policies/registry.rs`; an item's policy is asked
/// directly, `assign_encode_workers` in
/// `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
#[test]
fn an_encode_requests_sides_read_their_keys_count_and_its_encoders_none() {
    let counts = Counts::default();
    let kept = Arc::clone(&counts);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("reads-counts", move || {
            Box::new(ReadsCounts(Arc::clone(&kept)))
        })
        .expect("a free filter name");
    let mut document = stock();
    for profile in document.profiles.values_mut() {
        profile.filter.push("reads-counts".into());
    }
    let ruled = PolicySpec::preset("manual").expect("a built-in preset");
    document.bindings[0].sessions = ruled.bindings[0].sessions.clone();
    document.view.headers.push("x-smg-routing-key".to_owned());
    // The rule's cap under the reads below: two, and 65535 under the last
    // two, which is how a document states no cap.
    let cap = std::cell::Cell::new(2);
    let spec = || {
        let mut document = document.clone();
        let rule = document.bindings[0].sessions.as_mut();
        rule.expect("the stock rule").inflight_cap = cap.get();
        let digest = document.digest().expect("a digest");
        let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
        spec.expect("a rule under the three-sided plan")
    };

    // The name of each side's session under each word of a maker.
    let name = |word: SessionCountedUnder, phase| {
        let facts = RequestFacts {
            session_key: Identity::plain(TALK),
            model: "model-a",
            phase,
            ..RequestFacts::default()
        };
        let mut digits = [0; Session::TEXT_LEN];
        let name = word.name(&facts, &mut digits);
        name.expect("a keyed request has a name").to_owned()
    };
    let by_number = SessionCountedUnder::SessionNumber;
    let numbers = [Phase::Prefill, Phase::Decode].map(|side| name(by_number, side));
    assert_ne!(numbers[0], numbers[1], "each side keeps its own session");
    assert_eq!(name(SessionCountedUnder::KeyText, Phase::Decode), TALK);

    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    // The first prefill holds two requests under the first name of `held`
    // and the first decode two under the second. The first encoder holds
    // two under each of them and under the key's own text. What each
    // side's stage then read on its rows, the largest. `leased` names the
    // entry: the one that issues the pick's lease, or the one of a host
    // that files it itself.
    let read = |word: SessionCountedUnder, held: [&str; 2], leased: bool| {
        let host = Host::under(spec(), 2, 2, 2);
        let counted = |list: usize, name: &str| {
            for _ in 0..2 {
                host.worker(list, 0).increment_routing_key_load(name);
            }
        };
        counted(0, held[0]);
        counted(1, held[1]);
        for name in [held[0], held[1], TALK] {
            counted(2, name);
        }
        let asks = Keyed(host.asks(said), word);
        let mut placed = EncodePlaced::new();
        let now = Instant::now();
        counts.lock().clear();
        let picked = if leased {
            let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
            decided.expect("a decision").0.decision.pick().is_some()
        } else {
            let decided = (host.engine).decide_encode_without_lease(&asks, items, &mut placed, now);
            decided.expect("a decision").pick().is_some()
        };
        assert!(picked, "{word:?}, leased {leased}");
        let most = |phase: Phase| {
            let seen = counts.lock();
            let of_phase = seen.iter().filter(|row| row.0 == phase).map(|row| row.1);
            of_phase.max()
        };
        [Phase::Prefill, Phase::Decode, Phase::Encode].map(most)
    };
    let (text, number) = (SessionCountedUnder::KeyText, by_number);
    let [prefill, decode] = [numbers[0].as_str(), numbers[1].as_str()];
    let both = [Some(2), Some(2), Some(0)];
    assert_eq!(read(text, [TALK; 2], true), both, "a guard's count");
    assert_eq!(
        read(number, [prefill, decode], true),
        both,
        "the held decisions'"
    );
    let neither = [Some(0), Some(0), Some(0)];
    assert_eq!(
        read(text, [prefill, decode], true),
        neither,
        "no count of a guard's"
    );
    assert_eq!(
        read(number, [TALK; 2], true),
        neither,
        "no held decision's count"
    );
    // Each side under its own session's number: the other side's is no
    // count of its key.
    assert_eq!(read(number, [decode, prefill], true), neither, "crossed");
    // The entry of a host that files a pick's lease itself reads the same
    // counts, under the name its maker states and under no other.
    assert_eq!(read(text, [TALK; 2], false), both, "unleased, a guard's");
    assert_eq!(
        read(number, [prefill, decode], false),
        both,
        "unleased, the held decisions'"
    );
    assert_eq!(
        read(number, [TALK; 2], false),
        neither,
        "unleased, no held decision's count"
    );
    // The document's one rule states no cap now, and the document reads
    // no count: no row of either side carries one, under either entry.
    cap.set(u16::MAX);
    assert_eq!(read(text, [TALK; 2], true), neither, "no cap");
    assert_eq!(read(text, [TALK; 2], false), neither, "unleased, no cap");
}

/// The side of each issue a stage heard.
type Heard = Arc<Mutex<Vec<Side>>>;

/// A picker that picks as [`Best`] and keeps the side of each issue it
/// hears.
#[derive(Debug)]
struct Hears(Heard);

impl Lifecycle for Hears {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push(lease.side);
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Picker for Hears {
    fn name(&self) -> &'static str {
        "hears"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        rows: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Best.pick(facts, rows, kept, scores, band, out);
    }
}

/// A host under the stock encode document whose encode side picks through
/// a stage that keeps the issues it hears, and those issues. The engine
/// tells a word to the stages of every profile that name it, and this
/// stage names each: it hears them all.
fn hearing(prefills: usize, decodes: usize, encoders: usize) -> (Host, Heard) {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("hears", move || Box::new(Hears(Arc::clone(&kept))))
        .expect("a free picker name");
    let mut document = stock();
    let encode = document.profiles.get_mut("encode");
    encode.expect("the encode profile").pick = "hears".into();
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let host = Host::under(spec.expect("a valid document"), prefills, decodes, encoders);
    (host, heard)
}

/// The places of the pair a decision's first target names.
fn pair_of(decision: &Decision) -> Option<(usize, usize)> {
    let first = decision.pick()?.targets.first()?;
    Some((first.position as usize, decode_of(decision)?))
}

/// The engine's entry answers as the three lists' own decision and issues
/// the pair's lease alone: of two engines made alike, the one asked through
/// the entry names, call by call, the pair and each key's encoder the other
/// names, takes one lease id a request and tells the prefill's issue and
/// the decode's. No word is told of an encoder. The entry that issues
/// nothing names the same and takes no id.
#[test]
fn the_engines_entry_answers_as_the_three_lists_and_issues_the_pairs_lease_alone() {
    let ((alone, unheard), (leasing, heard)) = (hearing(2, 2, 2), hearing(2, 2, 2));
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    // Each engine's answer goes into a list of its own.
    let (mut placed, mut theirs) = (EncodePlaced::new(), EncodePlaced::new());
    let now = Instant::now();
    let places = |placed: &EncodePlaced| -> Vec<usize> {
        let encoders = placed.encoders().iter();
        encoders.map(|target| target.position as usize).collect()
    };
    for _ in 0..3 {
        let (decision, _, encoders) = alone.decide(said, &keys, None, &mut theirs);
        let asks = leasing.asks(said);
        let entry = &leasing.engine;
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, later) = decided.expect("a decision");
        assert!(
            decided.lease.is_some() && !later,
            "the pick's pair is leased"
        );
        assert_eq!(pair_of(&decided.decision), pair_of(&decision));
        assert_eq!((places(&placed), encoders.len()), (encoders, 2));
    }
    assert_eq!(
        leasing.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 3
    );
    assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(3));
    // The entry that issues nothing: the fourth decision of each engine,
    // into a list that holds nothing yet.
    let (decision, _, encoders) = alone.decide(said, &keys, None, &mut theirs);
    let asks = leasing.asks(said);
    let entry = &leasing.engine;
    let mut placed = EncodePlaced::new();
    let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
    assert_eq!(pair_of(&unleased.expect("a decision")), pair_of(&decision));
    assert_eq!((places(&placed), encoders.len()), (encoders, 2));
    assert_eq!(
        leasing.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 3
    );
    assert_eq!((heard.lock().len(), unheard.lock().len()), (6, 0));
}

/// The engine's entries read the load reports a pair's first decision
/// reads: the snapshot the request gives for the call, and for a request
/// that gives none the newest the engine's own task keeps at hand. Under
/// the stock document each of the three lists gives its worker whose queue
/// is the shorter in the reports read, whichever it is, through the entry
/// that issues the pair's lease and through the one that issues nothing. A
/// snapshot the request gives is read in place of the engine's.
///
/// The classic router asks its encode policy for an item's encoder
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2338`
/// on main 7894b7595), and the stock policy scores the two workers it draws
/// by the reports of its own snapshot
/// (`model_gateway/src/policies/power_of_two.rs:136-137`,
/// `model_gateway/src/policies/least_load.rs:918` and `:450`).
#[tokio::test(start_paused = true)]
async fn the_engines_entries_read_the_load_reports_a_pairs_first_decision_reads() {
    let mut host = Host::of(2, 2, 2);
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let now = Instant::now();
    // The place both entries name in each of the three lists: the pair's
    // two, and the item's encoder.
    let named = |host: &Host| {
        let (asks, mut placed) = (host.asks(said), EncodePlaced::new());
        let leased = host
            .engine
            .decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        let leased = (pair_of(&leased.decision), placed.encoders()[0].position);
        let alone = host
            .engine
            .decide_encode_without_lease(&asks, items, &mut placed, now);
        let alone = pair_of(&alone.expect("a decision"));
        assert_eq!(leased, (alone, placed.encoders()[0].position));
        leased
    };
    let at = |short: usize| (Some((short, short)), short as u32);
    for short in [0, 1] {
        host.loads = Some(reports(short));
        assert_eq!(named(&host), at(short));
    }
    // No snapshot given: the newest the engine's task read from the channel
    // its host handed, turned once behind each publication.
    host.loads = None;
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    host.engine.set_loads(channel.expect("the feed's channel"));
    for short in [1, 0] {
        feed.publish(&queues(short).into_iter().collect());
        let step = Duration::from_millis(1);
        assert!(tokio::time::timeout(step, host.engine.run()).await.is_err());
        assert_eq!(named(&host), at(short));
    }
    host.loads = Some(reports(1));
    assert_eq!(named(&host), at(1));
}

/// A request the encode side sheds, and one its wires decline, issue
/// nothing: no lease, no id, no word, and no key stays placed. The pair's
/// two lists are their host's to hand on the request's wires. With one
/// worker of either dialed over another wire than the rest, a request that
/// states one wire alone is declined through both entries, with an item
/// and with none, and one that states both is decided.
///
/// The classic router tests the wire a worker at a time on a pair's two
/// sides (`model_gateway/src/routers/common/placement.rs:1301-1302` on main
/// 384b8fd6b): it passes over the one worker and serves a request held to
/// the other workers' wire by them. The engine declines that request, as it
/// declines a pair one of whose workers is dialed on a wire the request
/// does not state.
#[test]
fn a_request_shed_or_declined_by_its_wires_issues_nothing_and_places_no_key() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    // No encoder is ready: the encode side's shed, as the lists answer it.
    let (host, heard) = hearing(2, 2, 2);
    host.worker(2, 0).set_status(WorkerStatus::NotReady);
    host.worker(2, 1).set_status(WorkerStatus::NotReady);
    let asks = host.asks(said);
    let entry = &host.engine;
    let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("encoders"));
    assert!(decided.lease.is_none() && placed.encoders().is_empty());
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN);
    assert!(heard.lock().is_empty());
    // In each of the pair's two lists in turn, the first worker is dialed
    // over gRPC. Every other worker of the three lists is dialed over HTTP.
    for list in 0..2 {
        let (mut host, heard) = hearing(2, 2, 2);
        host.lists[list] = first_dialed_over_grpc(&host, list);
        let held_to = |wires| Asks {
            wires,
            ..host.asks(said)
        };
        let entry = &host.engine;
        for wires in [WireModes::HTTP, WireModes::GRPC, WireModes::ZMQ] {
            // A request that states both wires is decided, and its key is
            // placed.
            let both = held_to(WireModes::HTTP.union(WireModes::GRPC));
            let decided = entry.decide_encode_at(&both, items, &mut placed, || now);
            let (decided, _) = decided.expect("a decision");
            assert!(decided.lease.is_some(), "list {list}");
            assert_eq!(placed.encoders().len(), 1, "list {list}");
            // One that states one wire is declined, and the key placed
            // before it is gone.
            let asks = held_to(wires);
            let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
            let (leased, _) = leased.expect("a decision");
            let named = declined_under(&leased.decision);
            assert_eq!(named, Some(WIRES), "list {list}, {wires:?}");
            assert!(leased.lease.is_none(), "list {list}, {wires:?}");
            assert!(placed.encoders().is_empty(), "list {list}, {wires:?}");
            let unleased = entry.decide_encode_without_lease(&asks, items, &mut placed, now);
            let named = declined_under(&unleased.expect("a decision"));
            assert_eq!(named, Some(WIRES), "list {list}, {wires:?}");
        }
        // A request with no item held to HTTP reads the same two lists.
        let (asks, none) = (held_to(WireModes::HTTP), EncodeItems::default());
        let decided = entry.decide_encode_at(&asks, none, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(declined_under(&decided.decision), Some(WIRES));
        assert!(decided.lease.is_none(), "list {list}");
        // The decided requests alone took an id and were told.
        assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 3);
        assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(3));
    }
}

/// The encoders are narrowed by the decision, where the pair's two lists
/// are their host's to narrow: an encoder is named by its place in its
/// list, and what its host says of it is laid by that place, so the host
/// has no narrowed list to hand. Of two encoders the first is dialed over
/// gRPC and reports the shorter queue, and the second is dialed over HTTP,
/// as the pair's lists are. A request with an item that states both wires
/// takes the first. One held to HTTP is decided through both entries, and
/// its item is placed on the second at every call. One held to a wire the
/// pair's lists are not dialed on is declined by them.
///
/// The classic router tests an encoder's wire with the rest of what the
/// request asks of it, and keeps the encoders that pass
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2138`
/// and `:2147` on main 384b8fd6b).
#[test]
fn an_item_is_placed_on_an_encoder_dialed_on_a_wire_its_request_states() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let (mut host, heard) = hearing(2, 2, 2);
    host.lists[2] = first_dialed_over_grpc(&host, 2);
    let queue = |url: &str, queued| (url.to_owned(), one_rank_load(queued, 0.1, 1_000.0));
    let queues = vec![queue(host.worker(2, 0).url(), 0), queue(&url(2, 1), 90_000)];
    host.loads = Some(LoadSnapshot::from_loads_for_test(queues));
    let held_to = |wires| Asks {
        wires,
        ..host.asks(said)
    };
    let entry = &host.engine;
    let places = |placed: &EncodePlaced| -> Vec<u32> {
        let encoders = placed.encoders().iter();
        encoders.map(|target| target.position).collect()
    };
    let both = held_to(WireModes::HTTP.union(WireModes::GRPC));
    let decided = entry.decide_encode_at(&both, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some());
    assert_eq!(places(&placed), [0], "the shorter queue");
    let http = held_to(WireModes::HTTP);
    for _ in 0..3 {
        let leased = entry.decide_encode_at(&http, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert!(leased.lease.is_some());
        assert_eq!(places(&placed), [1]);
        let unleased = entry.decide_encode_without_lease(&http, items, &mut placed, now);
        assert!(unleased.expect("a decision").pick().is_some());
        assert_eq!(places(&placed), [1]);
    }
    for wires in [WireModes::GRPC, WireModes::ZMQ] {
        let asks = held_to(wires);
        let leased = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        let named = declined_under(&leased.decision);
        assert_eq!(named, Some(WIRES), "{wires:?}");
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    // The decided requests alone took an id and were told.
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 4);
    assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode].repeat(4));
}

/// Where the encoders' list holds encoders and none is dialed on a wire the
/// request states, a request with an item is declined under the wires'
/// name through both entries: it issues nothing and no key is placed. A
/// request with no item reads no encoder's wire, and is decided over its
/// pair. A list of no encoder is the encode side's own gap, whatever wire
/// the request states.
///
/// The classic router refuses the request with an item too, under a name
/// of its own, since no encoder passes its test of the wire
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2149-2176`
/// on main 384b8fd6b). It holds a request with no item to no encoder
/// (`:2149`, `:2187` and `:2215`).
#[test]
fn encoders_all_on_other_wires_decline_a_request_with_an_item_under_the_wires_name() {
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let (mut host, heard) = hearing(2, 2, 2);
    let encoders: Arc<[Arc<dyn Worker>]> = Arc::new([over_grpc(2, 0), over_grpc(2, 1)]);
    host.lists[2] = PublishedList::new(encoders);
    let entry = &host.engine;
    let http = Asks {
        wires: WireModes::HTTP,
        ..host.asks(said)
    };
    let leased = entry.decide_encode_at(&http, items, &mut placed, || now);
    let (leased, _) = leased.expect("a decision");
    assert_eq!(declined_under(&leased.decision), Some(WIRES));
    assert!(leased.lease.is_none() && placed.encoders().is_empty());
    let unleased = entry.decide_encode_without_lease(&http, items, &mut placed, now);
    assert_eq!(declined_under(&unleased.expect("a decision")), Some(WIRES));
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN);
    assert!(heard.lock().is_empty());
    // With no item the same request is its pair's, and takes no encoder.
    let none = EncodeItems::default();
    let decided = entry.decide_encode_at(&http, none, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some() && placed.encoders().is_empty());
    // A request that states no wire takes an encoder of the list.
    let free = host.asks(said);
    let decided = entry.decide_encode_at(&free, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert!(decided.lease.is_some() && placed.encoders().len() == 1);
    // No encoder at all: the encode side's gap, by its own name.
    let (alone, _) = hearing(1, 1, 0);
    let asks = Asks {
        wires: WireModes::HTTP,
        ..alone.asks((&[], &[1]))
    };
    let decided = (alone.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("encoders"));
}

/// A ready worker of list `list` at `place` that is dialed over gRPC.
fn over_grpc(list: usize, place: usize) -> Arc<dyn Worker> {
    let dialed = <BasicWorkerBuilder>::new(format!("grpc://list-{list}-worker-{place}:9000"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("model-a"))
        .health_config(no_health_check())
        .build();
    dialed.set_status(WorkerStatus::Ready);
    Arc::new(dialed)
}

/// `host`'s list `list` with its first worker dialed over gRPC, as the
/// host publishes a list: its other worker stays.
fn first_dialed_over_grpc(host: &Host, list: usize) -> PublishedList {
    let stays = Arc::clone(host.worker(list, 1));
    let workers: Arc<[Arc<dyn Worker>]> = Arc::new([over_grpc(list, 0), stays]);
    PublishedList::new(workers)
}

/// A decision that panics behind its first placed key leaves no key
/// placed: the encode side's picker places the first key and panics at the
/// second. The engine answers a fault, takes no lease id and tells no stage.
#[test]
fn a_decision_that_panics_behind_a_placed_key_leaves_no_key_placed() {
    #[derive(Debug)]
    struct Falls(AtomicUsize);

    impl Lifecycle for Falls {}

    impl Picker for Falls {
        fn name(&self) -> &'static str {
            "falls"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            rows: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            let picks = self.0.fetch_add(1, Ordering::Relaxed);
            assert!(picks == 0, "the second key's pick");
            Best.pick(facts, rows, kept, scores, band, out);
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("falls", || Box::new(Falls(AtomicUsize::new(0))))
        .expect("a free picker name");
    let mut document = stock();
    let encode = document.profiles.get_mut("encode");
    encode.expect("the encode profile").pick = "falls".into();
    let digest = document.digest().expect("a digest");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let host = Host::under(spec.expect("a valid document"), 1, 1, 2);
    let said = (&[of(1), of(1)][..], &[1][..]);
    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let asks = host.asks(said);
    let now = Instant::now();
    let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    assert_eq!(decided.err(), Some(DecisionRefused::Faulted));
    assert!(placed.encoders().is_empty(), "no key stays placed");
    assert_eq!(host.engine.leases.0.load(Ordering::Relaxed), LeaseId::OWN);
}

/// The decode of `first`, a pair's first decision whose decode is sent
/// later, asked again of `host`'s engine over the lists `asks` hands, a
/// millisecond behind `now`.
fn decode_again(
    host: &Host,
    asks: &impl LendsLists,
    first: DecideOutcome,
    now: Instant,
) -> DecideOutcome {
    let lease = first.lease.expect("the pair's lease").lease;
    let picked = first.decision.pick().expect("a pick");
    let target = *picked.targets.first().expect("a target");
    let held = HeldDecision {
        decision: &first.decision,
        lease: &lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: first.decode_session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: true,
        },
    };
    let call = now + Duration::from_millis(1);
    let decode = (host.engine).decide_decode_under(GatewayId::LOCAL, asks, &held, call);
    decode.expect("a decision")
}

/// An encode request whose decode is sent later: the entry says so with
/// its answer and the prefill's issue alone is told. Its decode asked again
/// over the three lists keeps the prefill and is issued under the pair's
/// lease.
#[test]
fn an_encode_requests_decode_is_asked_again_over_its_three_lists() {
    let (host, heard) = hearing(2, 2, 1);
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let asks = Asks {
        later: true,
        ..host.asks(said)
    };
    let first = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (first, later) = first.expect("a decision");
    assert!(later && first.lease.is_some(), "the prefill is issued");
    assert_eq!(*heard.lock(), [Side::Prefill]);
    let (pair, id) = (
        pair_of(&first.decision).expect("a pair"),
        first.lease.map(|l| l.lease.id),
    );
    assert_eq!(id, Some(LeaseId(LeaseId::OWN + 1)), "the engine's first");
    let decode = decode_again(&host, &asks, first, now);
    assert_eq!(decode.lease.map(|l| l.lease.id), id, "the pair's lease");
    assert_eq!(pair_of(&decode.decision).map(|pair| pair.0), Some(pair.0));
    assert_eq!(*heard.lock(), [Side::Prefill, Side::Decode]);
    assert_eq!(
        host.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 1
    );
}

/// An encode request under a binding that names a decode shadow. Its first
/// decision asks that shadow beside its pair's decision, as a pair's first
/// decision does, and counts it under `decode`. Its decode decided again
/// goes through a pair's own entry, which asks the decode's shadow once
/// more and counts it apart. So a host reads one count under `decode` and
/// one under `decode-again` for such a request.
///
/// Classic picks a pair's decode once, with its prefill
/// (`model_gateway/src/routers/common/placement.rs:3054`, on main
/// `2454cbd2d`). It decides no decode again and runs no second policy
/// beside one, so the count is the engine's own answer.
#[test]
fn an_encode_requests_decode_decided_again_counts_its_decode_shadow() {
    let mut document = stock();
    let decode = document.profiles.get("decode").expect("the decode profile");
    let twin = decode.clone();
    document.profiles.insert("decode-next".to_owned(), twin);
    let sides = BTreeMap::from([("decode".to_owned(), "decode-next".to_owned())]);
    document.bindings[0].shadow = Some(ShadowSpec::Sides(sides));
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let host = Host::under(spec, 2, 2, 1);
    // The counts a host is told, summed by side: a single request's, the
    // prefill's, the decode's, and the decode decided again's.
    let by_side = |host: &Host| {
        let mut sides = [0_u64; 4];
        let _ = host.engine.shadow_counts(|count| {
            let at = match count.side {
                ShadowSide::Single => 0,
                ShadowSide::Prefill => 1,
                ShadowSide::Decode => 2,
                ShadowSide::DecodeAgain => 3,
            };
            sides[at] += count.count;
        });
        sides
    };
    let said = (&[of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    let asks = Asks {
        later: true,
        ..host.asks(said)
    };
    let first = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (first, later) = first.expect("a decision");
    assert!(later && first.lease.is_some(), "the prefill is issued");
    assert_eq!(by_side(&host), [0, 0, 1, 0], "beside the pair's decision");
    let decode = decode_again(&host, &asks, first, now);
    assert!(decode.lease.is_some(), "the decode is issued");
    assert_eq!(by_side(&host), [0, 0, 1, 1], "counted apart");
}

/// What a decode takes is its host's word alone: a request that asks images
/// of its decode is shed under the decodes' stage where its host says so of
/// no decode, and takes the one decode its host says so of.
///
/// The classic router holds a decode to its image label under one runtime
/// alone, and every other decode passes
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2192-2196`
/// on main 4cefb0de5). For a request that asks images of its decode it
/// refuses where a pair exists and no pair's decode passes (`:2202-2207`),
/// and picks among the decodes that pass (`:2211-2216`). A host that says
/// of each decode what that rule answers reads the same.
#[test]
fn a_decode_takes_images_where_its_host_says_so() {
    let mut host = Host::of(1, 2, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        decode_images: true,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let now = Instant::now();
    // The host says of no decode that it takes images.
    let asks = host.asks(said);
    let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(gap(&decided.decision), Some("decode-vision"));
    assert!(decided.lease.is_none() && placed.encoders().is_empty());
    // It says so of the second decode alone, and every request takes it.
    host.says_the_decode_takes_images(1);
    for _ in 0..4 {
        let asks = host.asks(said);
        let decided = (host.engine).decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(decode_of(&decided.decision), Some(1));
        assert_eq!(placed.encoders().len(), 1);
    }
}

/// A request that states the later decode is declined under `decode-later`,
/// through both entries, where its decode is held to the ones that take
/// images: by its demand, or by image references beside an image. A decode
/// asked again takes no items, so that decision would hold it to no decode
/// that takes images. Nothing is issued, no id is taken, no word is told,
/// and the key an earlier decision placed is gone. The decline reads the
/// request's own facts: it stands where no decode of the lists takes
/// images. With its decode sent with its prefill the request is decided,
/// and so is one that states the later decode under no such hold.
///
/// The classic router picks a decode a second time in a retry alone, and
/// states there again the request's image demand of its decode and its
/// media references
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:827-838`
/// on main 3d0315f3d). It prefers a decode that takes images for
/// references beside an image only where a pair has one (`:2211-2212`).
#[test]
fn a_request_whose_decode_is_held_to_images_and_sent_later_is_declined() {
    let (mut host, heard) = hearing(1, 2, 1);
    host.says_the_decode_takes_images(1);
    // The one encoder takes references.
    let takes = [EncoderFacts {
        references: true,
        ..of(1)
    }];
    let said = (&takes[..], &[1][..]);
    let keys = [Identity::plain("item")];
    let plain = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let demands = EncodeItems {
        decode_images: true,
        ..plain
    };
    let refers = EncodeItems {
        references: true,
        ..plain
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    let entry = &host.engine;
    let with_image = |later| Asks {
        later,
        images: true,
        ..host.asks(said)
    };
    for (held, asks) in [(demands, host.asks(said)), (refers, with_image(false))] {
        // Sent with its prefill: decided on the decode that takes images,
        // its key placed, its pair leased.
        let decided = entry.decide_encode_at(&asks, held, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert_eq!(decode_of(&decided.decision), Some(1));
        assert!(decided.lease.is_some() && placed.encoders().len() == 1);
        // Sent later: declined whole by the entry that issues nothing, and
        // that key is gone.
        let later = Asks {
            later: true,
            ..asks
        };
        let unleased = entry.decide_encode_without_lease(&later, held, &mut placed, now);
        let unleased = unleased.expect("a decision");
        assert_eq!(declined_under(&unleased), Some("decode-later"));
        assert!(placed.encoders().is_empty(), "no key stays placed");
        // And by the entry that issues a pair's lease, behind a key placed.
        let decided = entry.decide_encode_at(&asks, held, &mut placed, || now);
        assert!(decided.is_ok() && placed.encoders().len() == 1);
        let leased = entry.decide_encode_at(&later, held, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some("decode-later"));
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    // Two decisions a hold were issued, and no decline said a word.
    assert_eq!(entry.leases.0.load(Ordering::Relaxed), LeaseId::OWN + 4);
    let issued = [Side::Prefill, Side::Decode].repeat(4);
    assert_eq!(*heard.lock(), issued);
    // Under no hold the later decode is stated: a request that asks no
    // images of its decode, and references that state no image.
    for (free, asks) in [(plain, with_image(true)), (refers, host.asks(said))] {
        let later = Asks {
            later: true,
            ..asks
        };
        let decided = entry.decide_encode_at(&later, free, &mut placed, || now);
        let (decided, stated) = decided.expect("a decision");
        assert!(decided.lease.is_some() && stated);
    }
    // The decline reads no list: where no decode takes images, references
    // beside an image are decided with their prefill and declined later.
    let none = Host::of(1, 2, 1);
    let entry = &none.engine;
    let asks = Asks {
        images: true,
        ..none.asks(said)
    };
    let decided = entry.decide_encode_at(&asks, refers, &mut placed, || now);
    assert!(decided.expect("a decision").0.lease.is_some());
    let later = Asks {
        later: true,
        ..asks
    };
    let declined = entry.decide_encode_at(&later, refers, &mut placed, || now);
    let (declined, _) = declined.expect("a decision");
    assert_eq!(declined_under(&declined.decision), Some("decode-later"));
}

/// A request with items leaves the media's part of its hard demand to its
/// encoders, and its first decision holds its pair's sides to the rest. A
/// decode asked again takes no items, so that decision would hold the
/// decode to the whole demand. Such a request that states the later decode
/// is declined under `decode-later`, through both entries: nothing is
/// issued, no word is told, and the key an earlier decision placed is gone.
/// Sent with its prefill it is decided, on a pair no worker of which meets
/// the media's demand. A demand for vision and one for the references are
/// answered alike.
///
/// A demand that names no media leaves nothing to the encoders. A request
/// that states one states the later decode, and its decode asked again is
/// issued, held to the demand as its first decision held it. With no item
/// the request takes no encoder: its pair is held to the whole demand at
/// both decisions, so it is not declined either.
///
/// The classic router admits a pair whole, both sides by one call that
/// states what the request asks of each
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:821-841`
/// on main 3d0315f3d): no decode of its is asked again behind a prefill.
#[test]
fn a_request_whose_media_is_its_encoders_to_meet_is_declined_where_its_decode_is_sent_later() {
    let (mut host, heard) = hearing(1, 1, 1);
    let said = (&[of(1)][..], &[1][..]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    // What the one encoder states, and no worker of the pair: it takes
    // images, and it processes references.
    host.says(2, |_| FixedFacts {
        vision: true,
        demands: DemandFacts {
            references: true,
            ..DemandFacts::default()
        },
        ..FixedFacts::default()
    });
    let vision = Demands {
        vision: true,
        ..Demands::default()
    };
    let references = Demands {
        references: References::Any,
        ..Demands::default()
    };
    for demands in [vision, references] {
        host.demands = demands;
        let entry = &host.engine;
        // Sent with its prefill: decided, its key placed, its pair leased.
        let asks = host.asks(said);
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        let (decided, _) = decided.expect("a decision");
        assert!(
            decided.lease.is_some(),
            "{demands:?}: {:?}",
            decided.decision
        );
        assert_eq!(placed.encoders().len(), 1);
        // Sent later: declined whole by the entry that issues nothing, and
        // that key is gone.
        let later = Asks {
            later: true,
            ..asks
        };
        let unleased = entry.decide_encode_without_lease(&later, items, &mut placed, now);
        let unleased = unleased.expect("a decision");
        assert_eq!(declined_under(&unleased), Some("decode-later"));
        assert!(placed.encoders().is_empty(), "no key stays placed");
        // And by the entry that issues a pair's lease, behind a key placed.
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        assert!(decided.is_ok() && placed.encoders().len() == 1);
        let leased = entry.decide_encode_at(&later, items, &mut placed, || now);
        let (leased, _) = leased.expect("a decision");
        assert_eq!(declined_under(&leased.decision), Some("decode-later"));
        assert!(leased.lease.is_none() && placed.encoders().is_empty());
    }
    // Two decisions a demand were issued, and no decline said a word.
    assert_eq!(
        host.engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN + 4
    );
    let issued = [Side::Prefill, Side::Decode].repeat(4);
    assert_eq!(*heard.lock(), issued);
    // With no item the request takes no encoder, and its pair is held to
    // the whole demand at its first decision: no worker of it processes
    // references.
    let later = Asks {
        later: true,
        ..host.asks(said)
    };
    let alone = EncodeItems::default();
    let unmet = (host.engine).decide_encode_at(&later, alone, &mut placed, || now);
    let (unmet, _) = unmet.expect("a decision");
    assert_eq!(gap(&unmet.decision), Some("references"));
    // A demand that names no media: every worker is on the request's
    // runtime. The later decode is stated, and the decode asked again is
    // issued under the same demand.
    host.demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for list in 0..3 {
        host.says(list, |_| on(7));
    }
    let later = Asks {
        later: true,
        ..host.asks(said)
    };
    let first = (host.engine).decide_encode_at(&later, items, &mut placed, || now);
    let (first, stated) = first.expect("a decision");
    assert!(stated && first.lease.is_some() && placed.encoders().len() == 1);
    let decode = decode_again(&host, &later, first, now);
    assert!(decode.lease.is_some(), "the decode is issued");
}

/// References beside a video hold the decode to the ones that take images
/// as references beside an image do: sent with its prefill the request is
/// decided on the decode its host says takes images, where the other
/// reports the shorter queue and takes the same references with no pixel
/// beside them. One that states
/// the later decode is declined under `decode-later`. The classic router
/// asks vision for an image or a video alike
/// (`model_gateway/src/routers/grpc/multimodal/capability.rs:325-344` on
/// main d6517a4fe).
#[test]
fn references_beside_a_video_hold_the_decode_as_beside_an_image() {
    let mut host = Host::of(1, 2, 1);
    host.says_the_decode_takes_images(1);
    let takes = [EncoderFacts {
        references: true,
        ..of(1)
    }];
    let said = (&takes[..], &[1][..]);
    let keys = [Identity::plain("item")];
    let refers = EncodeItems {
        keys: &keys,
        references: true,
        ..EncodeItems::default()
    };
    let (mut placed, now) = (EncodePlaced::new(), Instant::now());
    // The first decode reports the shorter queue: under no hold it is the
    // pair's.
    host.loads = Some(reports(0));
    let entry = &host.engine;
    let free = entry.decide_encode_at(&host.asks(said), refers, &mut placed, || now);
    let (free, _) = free.expect("a decision");
    assert_eq!(decode_of(&free.decision), Some(0), "no pixel: no hold");
    let with_video = |later| Asks {
        later,
        video: true,
        ..host.asks(said)
    };
    let decided = entry.decide_encode_at(&with_video(false), refers, &mut placed, || now);
    let (decided, _) = decided.expect("a decision");
    assert_eq!(decode_of(&decided.decision), Some(1));
    assert!(decided.lease.is_some() && placed.encoders().len() == 1);
    let later = entry.decide_encode_at(&with_video(true), refers, &mut placed, || now);
    let (later, _) = later.expect("a decision");
    assert_eq!(declined_under(&later.decision), Some("decode-later"));
    assert!(later.lease.is_none() && placed.encoders().is_empty());
}

/// Three lists through the engine's other entries are the pair's two: a
/// request that states no item is decided as its pair, and so is its decode
/// asked again, with a lease and without one. A maker of another phase, of
/// a pair's two lists or of none asks the encode entries for a side on its
/// own, and no key stays placed.
#[test]
fn three_lists_are_the_pairs_two_for_the_other_entries_and_other_lists_are_refused() {
    let (pairs, threes) = (Host::of(2, 2, 1), Host::of(2, 2, 1));
    let said = (&[of(1)][..], &[1, 1][..]);
    let now = Instant::now();
    let whole = |host: &Host, asks: &Asks<'_>| {
        let decided = host.engine.decide_under(GatewayId::LOCAL, asks, now);
        let decided = decided.expect("a decision").whole();
        decided.expect("a whole decision").0
    };
    for _ in 0..3 {
        // Two engines made alike, one handed the pair's two lists, one the
        // three.
        let pair = whole(&pairs, &pairs.asks_as_a_pair(said));
        let three = whole(&threes, &threes.asks(said));
        assert!(three.lease.is_some() && pair_of(&three.decision).is_some());
        assert_eq!(pair_of(&three.decision), pair_of(&pair.decision));
    }
    // The decode asked again, behind a first decision whose decode is sent
    // later: each engine decides it over the lists it was handed.
    let again = |host: &Host, asks: &Asks<'_>| {
        let decode = decode_again(host, asks, whole(host, asks), now);
        assert!(decode.lease.is_some(), "the decode is issued");
        pair_of(&decode.decision)
    };
    let two = Asks {
        later: true,
        ..pairs.asks_as_a_pair(said)
    };
    let three = Asks {
        later: true,
        ..threes.asks(said)
    };
    assert_eq!(again(&threes, &three), again(&pairs, &two));
    // The two entries that issue nothing answer alike: a request with no
    // item, then its decode again behind the target that decision named.
    let unleased = |host: &Host, asks: &Asks<'_>| {
        let first = host.engine.decide_without_lease(asks, now);
        let (first, _) = first.expect("a decision");
        let picked = first.pick().expect("a pick");
        let held = *picked.targets.first().expect("a target");
        let call = now + Duration::from_millis(1);
        let again = host.engine.decide_decode_without_lease(asks, &held, call);
        (pair_of(&first), pair_of(&again.expect("a decision")))
    };
    let (of_two, of_three) = (unleased(&pairs, &two), unleased(&threes, &three));
    assert!(of_three.0.is_some() && of_three.1.is_some());
    assert_eq!(of_three, of_two);
    // The encode entries take the three lists at the prefill phase alone.
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    let entry = &threes.engine;
    let others = [
        threes.asks_as_a_pair(said),
        Asks {
            lists: WorkerLists::None,
            ..threes.asks(said)
        },
        Asks {
            phase: Phase::Single,
            ..threes.asks(said)
        },
        Asks {
            phase: Phase::Decode,
            ..threes.asks(said)
        },
        Asks {
            phase: Phase::Encode,
            ..threes.asks(said)
        },
    ];
    for other in &others {
        // A key placed by a decision is gone behind a refusal.
        let asks = threes.asks(said);
        let decided = entry.decide_encode_at(&asks, items, &mut placed, || now);
        assert!(decided.is_ok() && placed.encoders().len() == 1);
        let leased = entry.decide_encode_at(other, items, &mut placed, || now);
        assert_eq!(leased.err(), Some(DecisionRefused::PairSide));
        assert!(placed.encoders().is_empty(), "no key stays placed");
        let unleased = entry.decide_encode_without_lease(other, items, &mut placed, now);
        assert_eq!(unleased.err(), Some(DecisionRefused::PairSide));
    }
}

/// Equal item keys share an encoder under consistent hashing.
/// Different keys reach both encoders.
/// Excluding the first choice sends both copies to the other encoder.
#[test]
fn equal_keys_are_placed_on_one_encoder() {
    use std::collections::BTreeSet;

    let document = PolicySpec::epd_presets("consistent_hashing", "power_of_two", "power_of_two")
        .expect("the presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let host = Host::under(spec, 1, 1, 2);
    let said = (&[of(1), of(1)][..], &[1][..]);
    let lists = host.lists(said);
    let asks = host.asks(said);
    let (engine, now) = (&host.engine, Instant::now());
    let spec = engine.standing_spec();
    let ids = [0, 1].map(|at| worker_id(host.worker(2, at).as_ref()));
    let mut placed = EncodePlaced::new();
    let mut seen = BTreeSet::new();

    for n in 0..32_u64 {
        let hash = n << 59;
        let keys = [Identity::hashed(hash); 2];
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let mut request = asks.make(spec);
        // Hash zero leaves the choice to the seeded picker.
        request.facts.seed = 7;
        let decision = lists.decide(engine, None, now, &mut request, items, &mut placed);
        let [first, second] = placed.encoders() else {
            panic!("expected two placements for hash {hash}, got {decision:?}");
        };
        assert_eq!(first.id, second.id, "duplicate hash {hash}");
        seen.insert(first.id);

        let excluded = [first.id];
        let other = if first.id == ids[0] { ids[1] } else { ids[0] };
        request.constraints.excluded = &excluded;
        let retry = lists.decide(engine, None, now, &mut request, items, &mut placed);
        let [first, second] = placed.encoders() else {
            panic!("expected two retry placements for hash {hash}, got {retry:?}");
        };
        assert_eq!([first.id, second.id], [other; 2], "retry for hash {hash}");
    }
    assert_eq!(
        seen,
        BTreeSet::from(ids),
        "initial picks reach both encoders"
    );
}

/// The build records the encode picker's need for text.
/// Two requests place their items without asking the picker for its needs again.
#[test]
fn an_encode_profiles_stage_is_asked_what_it_needs_at_the_build_alone() {
    use std::sync::atomic::AtomicBool;

    use crate::document::spec::Needs;

    #[derive(Debug)]
    struct BuildNeeds(Arc<AtomicBool>);

    impl Lifecycle for BuildNeeds {}

    impl Picker for BuildNeeds {
        fn name(&self) -> &'static str {
            "build-needs"
        }

        fn needs(&self) -> Needs {
            assert!(
                !self.0.load(Ordering::Relaxed),
                "needs called after the build"
            );
            Needs {
                text: true,
                ..Needs::default()
            }
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            rows: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            Best.pick(facts, rows, kept, scores, band, out);
        }
    }

    let armed = Arc::new(AtomicBool::new(false));
    let stage = Arc::clone(&armed);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("build-needs", move || {
            Box::new(BuildNeeds(Arc::clone(&stage)))
        })
        .expect("a free picker name");
    let mut document = stock();
    let encode = document
        .profiles
        .get_mut("encode")
        .expect("the encode profile");
    encode.pick = "build-needs".into();
    let digest = document.digest().expect("a digest");
    let spec =
        AppliedSpec::validate_digested(&document, digest, &catalog, &[]).expect("a valid document");
    assert!(
        spec.needs().text,
        "the build records the encode picker's needs"
    );

    let host = Host::under(spec, 1, 1, 1);
    armed.store(true, Ordering::Relaxed);
    let said = (&[of(1)][..], &[1][..]);
    let asks = host.asks(said);
    let keys = [Identity::hashed(11), Identity::hashed(12)];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut placed = EncodePlaced::new();
    for _ in 0..2 {
        host.engine
            .decide_encode_at(&asks, items, &mut placed, Instant::now)
            .expect("an encode decision");
        assert_eq!(
            placed.encoders().len(),
            keys.len(),
            "one placement per item"
        );
    }
    assert_eq!(host.engine.faults(), 0);
}

/// Under a document of three sides whose encode side scores, a pair with
/// no item rests its two lists and an encode request of the same model
/// does not: two words over the same two lists
/// ([`Engine::rows_stand_under`](crate::engine::framework::Engine)).
/// No row a decision wrote at rest stands for one that reads its workers.
/// An encode request decided on the same thread behind such a pair reads
/// every worker object, and its rows carry the counts.
#[test]
fn an_encode_request_behind_a_pair_at_rest_reads_every_worker_object() {
    let side = "round_robin";
    let document = PolicySpec::epd_presets("power_of_two", side, side);
    let document = document.expect("the presets");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    let host = Host::under(spec, 2, 2, 2);
    // What a worker object alone knows: a request in flight a list.
    for list in 0..3 {
        host.worker(list, 0).increment_load();
    }
    let said = (&[of(1), of(1)][..], &[1, 1][..]);
    let keys = [Identity::plain("item-a")];
    let mut placed = EncodePlaced::new();
    // The requests in flight the thread's last decision wrote into its
    // rows, a list: none where no worker object was read.
    let counts_read = || {
        BUFFERS.with_borrow(|buffers| {
            let read = |rows: &[Candidate]| rows.iter().map(|row| row.in_flight).sum::<u32>();
            let [prefills, decodes] = &buffers.rows;
            [
                read(prefills.rows()),
                read(decodes.rows()),
                read(&buffers.encoders),
            ]
        })
    };
    for _ in 0..2 {
        let (_, prefill, encoders) = host.decide(said, &[], None, &mut placed);
        assert!(prefill.is_some() && encoders.is_empty(), "a pair, no item");
        assert_eq!(counts_read()[..2], [0, 0], "the pair's rows rest");
        let (_, prefill, encoders) = host.decide(said, &keys, None, &mut placed);
        assert!(prefill.is_some() && encoders.len() == 1, "an item placed");
        assert_eq!(counts_read(), [1, 1, 1], "every object is read");
    }
}
