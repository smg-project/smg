//! For `encode_` cells, `entry=decide_at` means `InProcess::decide_encode_at`; only the prefill and
//! decode owe dispatch and end events on a leased pair.

use std::{
    array,
    cell::{OnceCell, RefCell},
    ops::Deref,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        Demands, EncodeItems, EncodeLists, EncodePlaced, EncoderFacts, FixedFacts, Identity,
        InProcess, LendsLists, MediaCounts, PairLists, PartnerClasses, PlaceRequest, Plain,
        PublishedList, Request, RequestMaker, WorkerId, WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    stages::StageRegistry,
    store::{EncodeHandoff, GatewayId},
    tracking::{DecisionGuard, Outcome, Placement, Side, TransportClass},
};
use smg_worker::{identity::basic::Worker, load::state::TestFeed, worker::WorkerType};

use super::{
    end_tokens, labelled, measure, mix,
    pair::{self, typed, Open},
    place, published, reports, ruled, signals, Cell, Host, ListOrder, Run, Shadowed, Stated, MODEL,
};

const ITEMS: usize = 4;

const _: () = assert!(ITEMS <= 16, "an item's number stands in four bits");

static ENCODERS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn of(name: &str) -> PolicySpec {
    PolicySpec::epd_presets(name, name, name).expect("a preset's name")
}

pub(super) fn holding() -> PolicySpec {
    let side = "cache_aware";
    PolicySpec::epd_presets("round_robin", side, side).expect("a preset's name")
}

pub(super) fn ringed() -> PolicySpec {
    let side = "round_robin";
    PolicySpec::epd_presets("consistent_hashing", side, side).expect("a preset's name")
}

const TEXTS: usize = 1_024;

pub(super) fn request(seed: u64) -> Request<'static> {
    let mut request = pair::request(seed);
    request.facts.media = images();
    request
}

pub(super) fn seeing(seed: u64) -> Request<'static> {
    let mut request = request(seed);
    request.constraints.demands.vision = true;
    request
}

pub(super) fn words() -> String {
    let encoders = ENCODERS.load(Ordering::Relaxed);
    format!(" items={ITEMS} encoders={encoders}")
}

fn images() -> MediaCounts {
    let mut media = MediaCounts::default();
    media.images = ITEMS as u16;
    media
}

fn keys(seed: u64) -> [Identity<'static>; ITEMS] {
    array::from_fn(|item| Identity::hashed(mix(seed.wrapping_mul(16) | item as u64) | 1))
}

fn end(side: Side, served: WorkerId) -> Outcome {
    let mut end = Outcome::reported(200, TransportClass::Ok).with_served(side, served);
    end.tokens_in = end_tokens();
    end
}

struct Sides {
    decodes: PublishedList,
    classes: PartnerClasses,
    encoders: PublishedList,
    facts: Vec<EncoderFacts>,
    prefill_classes: Vec<u32>,
    prepared_input: bool,
    places: Option<[Vec<u32>; 3]>,
    texts: Option<Vec<(String, u64)>>,
    ring: Option<ListOrder>,
    kept: ruled::Kept,
    /// Placement must carry the same hard demands as the cell's request.
    demands: Demands,
}

struct StatedEncode<'a> {
    stated: Stated<'a>,
    lists: EncodeLists<'a>,
}

impl RequestMaker for StatedEncode<'_> {
    fn model(&self) -> &str {
        MODEL
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.stated.make(spec)
    }

    fn plain(&self) -> Option<Plain> {
        self.stated.plain()
    }
}

impl LendsLists for StatedEncode<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Encode(self.lists)
    }
}

/// A distinct `DecisionGuard` instance keeps single and pair guards at one caller each,
/// independent of whether encode cells are linked.
struct EncodesEngine<'a>(&'a InProcess);

impl Deref for EncodesEngine<'_> {
    type Target = InProcess;

    fn deref(&self) -> &InProcess {
        self.0
    }
}

thread_local! {
    static PLACED: RefCell<EncodePlaced> = RefCell::new(EncodePlaced::new());
}

impl Sides {
    fn lists<'a>(&'a self, host: &'a Host) -> EncodeLists<'a> {
        let places = |list: usize| Some(self.places.as_ref()?[list].as_slice());
        let prefill = host.list.lent();
        let decode = self.decodes.lent();
        let prefill_places = places(0);
        let decode_places = places(1);
        let pair = {
            let mut pair = PairLists::of(prefill, decode, &self.classes, &Open);
            pair.prefill_places = prefill_places;
            pair.decode_places = decode_places;
            pair
        };
        let encoders = self.encoders.lent();
        let encoders_places = places(2);
        let mut encode_lists = EncodeLists::of(pair, encoders, &self.facts, &self.prefill_classes);
        encode_lists.encoders_places = encoders_places;
        encode_lists.prepared_input = self.prepared_input;
        encode_lists
    }

    fn keyed(&self, host: &Host, seed: u64, one_call: bool, rule: bool) -> Option<u32> {
        let texts = self.texts.as_deref()?;
        let keys: [Identity<'_>; ITEMS] = array::from_fn(|item| {
            let turn = (seed as usize).wrapping_mul(ITEMS).wrapping_add(item);
            let (text, hash) = &texts[turn % texts.len()];
            // Use the constructor because the type can gain fields outside the benchmark crate.
            let mut key = Identity::hashed(*hash);
            key.plain = Some(text);
            key
        });
        let ring = self.ring.as_ref().map(|ring| ring as &dyn LentRing);
        let mut items = EncodeItems::default();
        items.keys = &keys;
        items.ring = ring;
        if one_call {
            self.place_items(host, items, ring, rule)
        } else {
            self.decide_items::<true>(host, seed, items)
        }
    }

    fn decide(&self, host: &Host, seed: u64) -> Option<u32> {
        let keys = keys(seed);
        let mut items = EncodeItems::default();
        items.keys = &keys;
        self.decide_items::<false>(host, seed, items)
    }

    /// Return the prefill's list position. `KEYED` gives each caller a separate instance so the
    /// closure borrowing `PLACED` can inline into both turns.
    #[inline(always)]
    fn decide_items<const KEYED: bool>(
        &self,
        host: &Host,
        seed: u64,
        items: EncodeItems<'_>,
    ) -> Option<u32> {
        let stated = StatedEncode {
            stated: Stated {
                host,
                seed,
                prompt: None,
            },
            lists: self.lists(host),
        };
        let dated = OnceCell::new();
        let clock = || *dated.get_or_init(Instant::now);
        let (decided, later) = PLACED.with_borrow_mut(|placed| {
            let answer = host.engine.decide_encode_at(&stated, items, placed, clock);
            answer.ok().filter(|_| placed.encoders().len() == ITEMS)
        })?;
        let target = *decided.decision.pick()?.targets.first()?;
        let decode = target.pair?.decode_id;
        if decided.lease.is_some() {
            let now = *dated.get()?;
            let engine = EncodesEngine(host.engine);
            let mut held = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, now);
            held.dispatched(now);
            held.dispatched_decode(now);
            held.completed(&end(Side::Prefill, target.id), now);
            held.completed(&end(Side::Decode, decode), now);
        }
        Some(target.position)
    }

    fn place(&self, host: &Host, seed: u64, rule: bool) -> Option<u32> {
        let keys = keys(seed);
        let mut items = EncodeItems::default();
        items.keys = &keys;
        self.place_items(host, items, None, rule)
    }

    /// Placement returns workers without positions, so success uses position 0.
    #[inline(always)]
    fn place_items(
        &self,
        host: &Host,
        items: EncodeItems<'_>,
        ring: Option<&dyn LentRing>,
        rule: bool,
    ) -> Option<u32> {
        let media = images();
        let admits = ruled::admits(rule);
        let request = {
            let mut request = PlaceRequest::of(MODEL, WorkerLists::Encode(self.lists(host)));
            request.prompt.tokens = Some(&place::PROMPT);
            request.media = media;
            request.demands = self.demands;
            request.encode = Some(items);
            request.ring = ring;
            request.admits = admits;
            request.admits_kept = self.kept;
            request
        };
        let mut answer = host.engine.place(&request);
        let placement = answer.as_mut().ok()?;
        if placement.encoders.workers().len() != ITEMS {
            return None;
        }
        if placement.owes_events() {
            said(placement);
        }
        Some(0)
    }
}

#[inline(never)]
pub(super) fn said(placement: &mut Placement<'_>) {
    let (prefill, decode) = (placement.id(), placement.decode_id());
    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Prefill, end(Side::Prefill, prefill));
    if let Some(decode) = decode {
        placement.ended(Side::Decode, end(Side::Decode, decode));
    }
}

pub(super) fn runs(run: &Run) -> bool {
    let Cell {
        behind,
        document,
        name,
        request,
        ..
    } = run.cell;
    if !name.starts_with("encode_") {
        return false;
    }
    let other = run.shadow == Shadowed::Other;
    assert!(!other, "an encode cell names no shadow at another model");
    let elsewhere = run.labels_at.is_some();
    assert!(
        !elsewhere,
        "an encode cell lists a label at its first binding"
    );
    assert!(
        run.other_models == 0,
        "an encode cell states no other model"
    );
    assert!(!run.overloaded, "an encode cell's lists are open");
    let one_call = place::asked_with_lists(run, false);
    assert!(
        run.entry != ruled::ALONE,
        "a pair's cell alone takes place_alone"
    );
    assert!(
        !name.starts_with("encode_vision_") || request(0).constraints.demands.vision,
        "a cell named `encode_vision_...` sends a request that demands vision"
    );
    let rule = one_call && ruled::stated(run);
    let side = |side: &str, count: usize, worker_type| -> Arc<[Arc<dyn Worker>]> {
        let url = |at: usize| format!("http://{side}-{at:04}:8000");
        let made = |at: usize| match run.labels {
            every if every != 0 && at.is_multiple_of(every) => {
                labelled::typed(url(at), worker_type)
            }
            _ => typed(url(at), worker_type),
        };
        (0..count).map(made).collect()
    };
    let prefills = side("prefill", run.workers, WorkerType::Prefill);
    let decodes = side("decode", run.workers, WorkerType::Decode);
    let prepared = name.ends_with("_prepared");
    let fewest = if prepared { ITEMS } else { 1 };
    let encoders = side("encoder", (run.workers / 8).max(fewest), WorkerType::Encode);
    ENCODERS.store(encoders.len(), Ordering::Relaxed);
    let mut document = document();
    if run.labels != 0 {
        labelled::held(&mut document, 0);
    }
    if run.shadow == Shadowed::Twin {
        pair::shadow_each_side(&mut document);
    }
    super::admitted::named(run, &mut document);
    let catalog = match run.labels {
        0 => StageRegistry::builtin(),
        _ => labelled::catalog(),
    };
    let validate = super::admitted::validator(run, catalog);
    let spec = validate(&document);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    super::admitted::counted(run, engine);
    behind(engine);
    let partners: Vec<u32> = (0..decodes.len() as u32).collect();
    let every = (0..prefills.len()).map(|_| partners.as_slice());
    let mut sees = FixedFacts::default();
    sees.vision = true;
    let mut class = EncoderFacts::default();
    class.class = 1;
    class.references = false;
    if prepared {
        class.handoff = EncodeHandoff::PreparedInput;
    }
    let sides = Sides {
        classes: PartnerClasses::number(decodes.len(), every),
        decodes: published(&decodes),
        encoders: PublishedList::stating_with_summary(
            Arc::clone(&encoders),
            vec![sees; encoders.len()].into(),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&encoders),
        ),
        facts: vec![class; encoders.len()],
        prefill_classes: vec![class.class; prefills.len()],
        prepared_input: prepared,
        places: name.starts_with("encode_held_").then(|| {
            [prefills.len(), decodes.len(), encoders.len()]
                .map(|workers| (0..workers as u32).collect())
        }),
        texts: name.starts_with("encode_ring").then(|| {
            let text = |key: usize| format!("{:016x}", mix(key as u64));
            let keyed = |text: String| (Identity::plain(&text).hash, text);
            let texts = (0..TEXTS).map(text).map(keyed);
            texts.map(|(hash, text)| (text, hash)).collect()
        }),
        ring: matches!(name, "encode_ring" | "encode_ring_prepared")
            .then(|| ListOrder::of(&encoders)),
        kept: ruled::kept(run),
        demands: request(0).constraints.demands,
    };
    let mut receiver = None;
    let feed = TestFeed::attached_to(|loads| receiver = loads);
    let mut loads = reports(&document, &prefills);
    for report in loads.values_mut() {
        let rank = &mut report.loads[0];
        if rank.gen_throughput > 0.0 {
            rank.prefill_throughput = Some(rank.gen_throughput);
        }
    }
    loads.extend(reports(&document, &decodes));
    loads.extend(reports(&document, &encoders));
    let loads = signals::stated(&document, &decodes, loads);
    feed.publish(&loads);
    engine.set_loads(receiver.expect("the feed's channel"));
    let host = Host {
        engine,
        list: published(&prefills),
        request,
        plain: request(0).plain(),
    };
    let other_lists = [&sides.decodes, &sides.encoders];
    let converted = Some(|| host.conversions_with(&other_lists));
    if sides.texts.is_some() {
        let turn = |seed| sides.keyed(&host, seed, one_call, rule);
        measure(run, &host, || feed.publish(&loads), converted, turn);
        return true;
    }
    measure(
        run,
        &host,
        || feed.publish(&loads),
        converted,
        |seed| {
            if one_call {
                sides.place(&host, seed, rule)
            } else {
                sides.decide(&host, seed)
            }
        },
    );
    true
}
