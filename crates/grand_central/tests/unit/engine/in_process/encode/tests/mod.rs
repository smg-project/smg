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
        decision::{LiftedVeto, ShedReason, Targets, DECODE_LATER, SUBSET_HINT, WIRES},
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
mod decodes;
mod demands;
mod entries;
mod labels;
mod prepared_input;
mod rested;
mod side_shadows;
mod signals;
mod trees;
mod vetoes;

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
                    NoStep,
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
