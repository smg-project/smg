use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::state::{one_rank_load, LoadSnapshot},
    test_support::{no_health_check, ready_worker},
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use super::FrameRequest;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, ShedReason, MAX_TARGETS, SUBSET_HINT},
        decision_engine::{Decided, Plain, Request, RequestMaker},
        framework::pair_classes::PartnerClasses,
        in_process::{lists::PublishedList, InProcess, LendsLists, WorkerLists},
        view::{
            fingerprint, Constraints, FixedFacts, HashKind, Header, Identity, MediaCounts,
            ModelFingerprint, Phase, RequestFacts, SessionCountedUnder, WireModes, WorkerId,
        },
        PairAdmission, PairLists,
    },
    policies::consistent_hashing::LentRing,
    service::{
        controller::wire::{
            tests::{full, kept, made},
            Checked, Lists, Refusal, ENTRY_MARKER_IDS,
        },
        proto::{self, identity::Form},
    },
    worker_host::SentTrees,
};

const MODEL: &str = "model-a";

const LEFT: Duration = Duration::from_micros(1_500);

fn applied(document: &PolicySpec) -> AppliedSpec {
    AppliedSpec::validate(document).expect("the document validates")
}

fn preset(name: &str) -> PolicySpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    document
}

fn engine(name: &str) -> InProcess {
    InProcess::new(applied(&preset(name)))
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..workers)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect()
}

fn typed(url: String, worker_type: WorkerType) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec {
        worker_type,
        ..WorkerSpec::new(url)
    })
    .health_config(no_health_check())
    .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn frame_of(seed: u64, edit: impl FnOnce(&mut proto::DecideRequest)) -> Box<Checked> {
    let mut frame = proto::DecideRequest {
        request_id: vec![1],
        facts: Some(proto::RequestFacts {
            model: MODEL.to_owned(),
            seed,
            ..proto::RequestFacts::default()
        }),
        ..proto::DecideRequest::default()
    };
    edit(&mut frame);
    Checked::new(frame).expect("a frame the record holds")
}

fn edited(edit: impl FnOnce(&mut proto::RequestFacts)) -> proto::DecideRequest {
    let mut frame = full();
    edit(frame.facts.as_mut().expect("the full frame has facts"));
    frame
}

fn making<R>(
    frame: proto::DecideRequest,
    check: impl FnOnce(&RequestFacts<'_>, &Constraints<'_>) -> R,
) -> R {
    let frame = Checked::new(frame).expect("a frame the record holds");
    made(&frame, &mut Lists::default(), LEFT, check)
}

/// An already-built request provides the baseline for the frame maker over the same lists.
struct Stated<'a> {
    request: Request<'a>,
    members: &'a PublishedList,
}

impl RequestMaker for Stated<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }
}

impl LendsLists for Stated<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.members.lent())
    }
}

/// A frame's maker that says its request plain, as no controller's does.
struct SaysPlain<'a>(FrameRequest<'a>);

impl RequestMaker for SaysPlain<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.0.make(spec)
    }

    fn plain(&self) -> Option<Plain> {
        Some(Plain {
            phase: Phase::Single,
            wires: WireModes::NONE,
            prompt_tokens: 0,
        })
    }
}

impl LendsLists for SaysPlain<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}

fn decided(engine: &InProcess, maker: &impl LendsLists, now: Instant) -> Decided {
    engine.decide_at(maker, || now).expect("an answer")
}

fn places(decided: &Decided) -> Vec<u32> {
    match decided {
        Decided::Alone(pick) => vec![pick.place],
        Decided::Whole(whole, _) => match &whole.decision {
            Decision::Pick(pick) => pick.targets.iter().map(|target| target.position).collect(),
            Decision::Shed(_) | Decision::Queue(_) => Vec::new(),
        },
    }
}

fn shed_of(decided: Decided) -> (ShedReason, &'static str) {
    let Decided::Whole(whole, _) = decided else {
        panic!("a whole decision");
    };
    match whole.decision {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by),
        other => panic!("a shed, not {other:?}"),
    }
}

/// The checked frame retains advertised wires and total budget. The made request uses the
/// remaining budget, no wires, and the places the maker was handed.
#[test]
fn every_field_of_a_frame_reaches_the_request_its_maker_makes() {
    // Use a prompt-keyed ring deep enough to retain all three text hashes.
    let spec = applied(&preset("prefix_hash"));
    let frame = Checked::new(full()).expect("a frame the record holds");
    assert_eq!(
        (frame.model(), frame.phase(), frame.seed()),
        ("model-a", Phase::Decode, 24)
    );
    assert_eq!(frame.budget().as_micros(), 2_000);
    assert_eq!(frame.wires(), Some(WireModes::GRPC.union(WireModes::ZMQ)));
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let (may_take, stalled, held) = ([0_u32, 1, 3], [1_u32, 3], [3_u32]);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None).held_to(
        Some(&may_take),
        &stalled,
        &held,
    );
    assert_eq!(maker.model(), "model-a");
    assert!(matches!(maker.workers(), WorkerLists::None));
    assert!(maker.loads().is_none(), "the engine holds the snapshot");

    let Request {
        id,
        facts,
        constraints,
    } = maker.make(&spec);
    assert_eq!(id, [7, 8, 9]);
    assert_eq!(facts.model, "model-a");
    assert_eq!(facts.namespace_seed, 11);
    assert_eq!(facts.tenant, Identity::plain("tenant-a"));
    assert_eq!(facts.tenant.hash, fingerprint(b"tenant-a"));
    assert_eq!(facts.priority, -100);
    assert!(facts.streaming);
    assert_eq!((facts.max_output_tokens, facts.prompt_tokens), (12, 13));
    assert_eq!(facts.block_hashes, [14, 15, 16]);
    assert_eq!(facts.hash_kind, HashKind::Text);
    assert_eq!(facts.session().get(), 17);
    assert_eq!(facts.session_key.plain, None);
    assert_eq!(facts.phase, Phase::Decode);
    assert_eq!(facts.attempt, 2);
    assert_eq!(facts.tried, [WorkerId(18), WorkerId(19)]);
    let headers = [(0, "first"), (255, "last")].map(|(name, value)| Header { name, value });
    assert_eq!(facts.headers, headers);
    let media = MediaCounts {
        images: 20,
        audio: 21,
        video: 22,
        bytes: 23,
    };
    assert_eq!(facts.media, media);
    assert_eq!((facts.seed, facts.block_size), (24, 25));
    assert_eq!(facts.client_key, 29);
    assert!(facts.session_key_from_rid);
    // The request states the budget left, not the frame's 2,000; the engine writes the time.
    assert_eq!((facts.budget_micros, facts.now_micros), (1_500, 0));
    assert!(facts.affinity.is_empty() && facts.named.is_none());
    assert!(facts.signal_cells.is_none());
    // A keyed request fingerprints the model name when computing its session.
    assert_eq!(facts.model_fingerprint, ModelFingerprint::NONE);

    assert_eq!(
        constraints.excluded,
        [WorkerId(26), WorkerId(27), WorkerId(28)]
    );
    assert!(constraints.overload_lifted);
    assert!(!constraints.decode_later);
    // The caller must enforce advertised wires through worker places.
    assert_eq!(constraints.wire_modes, WireModes::NONE);
    assert_eq!(constraints.subset_hint, Some(0));
    assert_eq!(constraints.places, Some(&may_take[..]));
    assert_eq!(
        (constraints.stalled, constraints.held),
        (&stalled[..], &held[..])
    );
    assert!(constraints.demands.is_none());

    let unheld = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
    let free = unheld.make(&spec).constraints;
    assert_eq!(free.places, None);
    assert!(free.stalled.is_empty() && free.held.is_empty());
    let long = FrameRequest::new(
        &frame,
        &lists,
        Duration::from_secs(7_200),
        WorkerLists::None,
    );
    assert_eq!(long.make(&spec).facts.budget_micros, u32::MAX);
    let part = FrameRequest::new(
        &frame,
        &lists,
        Duration::from_nanos(1_999),
        WorkerLists::None,
    );
    assert_eq!(part.make(&spec).facts.budget_micros, 1);
    let answered = Checked::new(full()).expect("a frame the record holds");
    assert_eq!(answered.into_id(), [7, 8, 9]);
}

/// The controller counts keyed requests through decisions on file, using the session number.
#[test]
fn a_keyed_frames_request_says_its_keys_requests_are_counted() {
    let spec = applied(&preset("random"));
    let counted = |key: Option<Form>| {
        let frame = frame_of(1, |frame| {
            let facts = frame.facts.as_mut().expect("the frame has facts");
            facts.session_key = key.map(|form| proto::Identity { form: Some(form) });
        });
        let mut buffers = Lists::default();
        let lists = buffers.of(&frame);
        assert!(!frame.facts(&lists, 0, 0).session_counted);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
        let under = maker.session_counted_under();
        assert_eq!(under, SessionCountedUnder::SessionNumber);
        maker.make(&spec).facts.session_counted
    };
    assert!(counted(Some(Form::Hash(17))));
    let clear = Form::Plain("talk-1".to_owned());
    assert!(counted(Some(clear)));
    assert!(!counted(None));
}

/// Unkeying clears the request-ID provenance and the key's counted flag along with both keys.
#[test]
fn a_request_made_with_no_key_states_neither_of_its_frames_keys() {
    let spec = applied(&preset("random"));
    let frame = Checked::new(full()).expect("a frame the record holds");
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
    let keyed = maker.make(&spec).facts;
    assert!(!keyed.session_key.is_none(), "the frame's key");
    assert_eq!((keyed.client_key, keyed.session_key_from_rid), (29, true));
    assert!(keyed.session_counted);
    let unkeyed = maker.unkeyed();
    let bare = unkeyed.make(&spec).facts;
    assert!(bare.session_key.is_none());
    assert_eq!((bare.client_key, bare.session_key_from_rid), (0, false));
    assert!(!bare.session_counted);
    assert_eq!((bare.model, bare.seed), (keyed.model, keyed.seed));
    assert_eq!((bare.tenant, bare.headers), (keyed.tenant, keyed.headers));
    assert_eq!(bare.block_hashes, keyed.block_hashes);
}

/// Ring positions belong to the key and both sides of a pair read the same list.
#[test]
fn a_request_lent_a_ring_states_its_frames_places_beside_it() {
    #[derive(Debug)]
    struct Lender;

    impl LentRing for Lender {
        fn position(&self, _: &str) -> u64 {
            0
        }

        fn walk(&self, _: u64, _: &mut dyn FnMut(&str) -> bool) {}
    }

    let spec = applied(&preset("random"));
    let frame = Checked::new(full()).expect("a frame the record holds");
    assert_eq!(frame.ring_places(), [30, 31], "the full frame's places");
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
    let bare = maker.make(&spec).facts;
    assert!(bare.ring.is_none(), "a maker lent no ring");
    assert!(bare.ring_positions.is_empty());

    let ring = Lender;
    let lent = maker.lending(Some(&ring));
    let stated = lent.make(&spec).facts;
    assert!(stated.ring.is_some());
    assert_eq!(stated.ring_positions, [30, 31]);
    assert!(
        stated.decode_ring_positions.is_none(),
        "one list, both sides'"
    );
    assert_eq!((stated.model, stated.seed), (bare.model, bare.seed));
    assert_eq!(stated.client_key, bare.client_key);
    assert_eq!(stated.session_key, bare.session_key);

    let unkeyed = lent.unkeyed();
    let keyless = unkeyed.make(&spec).facts;
    assert!(keyless.ring.is_none(), "no key, no place");
    assert!(keyless.ring_positions.is_empty());
}

#[test]
fn a_later_frames_request_holds_nothing_of_an_earlier_frames_lists() {
    let spec = applied(&preset("random"));
    let mut buffers = Lists::default();
    let first = Checked::new(full()).expect("a frame the record holds");
    {
        let lists = buffers.of(&first);
        let maker = FrameRequest::new(&first, &lists, LEFT, WorkerLists::None);
        let Request {
            facts, constraints, ..
        } = maker.make(&spec);
        assert_eq!(
            (
                facts.tried.len(),
                facts.headers.len(),
                constraints.excluded.len()
            ),
            (2, 2, 3)
        );
    }
    let second = frame_of(7, |frame| {
        frame.constraints = Some(proto::Constraints {
            excluded: vec![5],
            ..proto::Constraints::default()
        });
    });
    let lists = buffers.of(&second);
    let maker = FrameRequest::new(&second, &lists, LEFT, WorkerLists::None);
    let Request {
        facts, constraints, ..
    } = maker.make(&spec);
    assert!(facts.tried.is_empty() && facts.headers.is_empty());
    assert_eq!(constraints.excluded, [WorkerId(5)]);
}

/// The buffers keep their capacity after a shorter or empty frame.
#[test]
fn a_decider_makes_request_after_request_on_the_same_buffers() {
    let spec = applied(&preset("random"));
    let mut buffers = Lists::default();
    let lists_of = |buffers: &mut Lists, frame: proto::DecideRequest| {
        let frame = Checked::new(frame).expect("a frame the record holds");
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
        let Request {
            facts, constraints, ..
        } = maker.make(&spec);
        let headers = facts.headers.iter();
        let headers: Vec<(u8, String)> = headers
            .map(|header| (header.name, header.value.to_owned()))
            .collect();
        (facts.tried.to_vec(), headers, constraints.excluded.to_vec())
    };
    // Eight headers distinguish retained capacity from a smaller replacement buffer.
    let long = edited(|facts| {
        facts.headers = (0..8)
            .map(|name| proto::Header {
                name,
                value: "long".to_owned(),
            })
            .collect();
    });
    let (tried, headers, excluded) = lists_of(&mut buffers, long);
    assert_eq!((tried.len(), headers.len(), excluded.len()), (2, 8, 3));
    let (room, standing) = kept(&buffers);
    assert!(room[0] >= 2 && room[1] >= 3 && room[2] >= 8, "{room:?}");
    assert_eq!(standing, 0, "a frame's headers end with its request");
    let shorter = edited(|facts| {
        facts.tried = vec![1];
        facts.headers.truncate(1);
    });
    let (tried, headers, _) = lists_of(&mut buffers, shorter);
    assert_eq!(tried, [WorkerId(1)]);
    assert_eq!(headers, [(0, "first".to_owned())]);
    assert_eq!(kept(&buffers), (room, 0), "the buffers are kept");
    let bare = proto::DecideRequest {
        request_id: vec![1],
        ..proto::DecideRequest::default()
    };
    let (tried, headers, excluded) = lists_of(&mut buffers, bare);
    assert!(tried.is_empty() && headers.is_empty() && excluded.is_empty());
    assert_eq!(kept(&buffers), (room, 0), "the buffers are kept");
}

#[test]
fn a_frame_with_nothing_set_makes_a_request_of_the_records_defaults() {
    // Every request must carry an ID, even when testing defaults.
    let bare = proto::DecideRequest {
        request_id: vec![1],
        ..proto::DecideRequest::default()
    };
    let bare = Checked::new(bare).expect("a frame of its id alone");
    assert_eq!(
        (bare.model(), bare.phase(), bare.seed()),
        ("", Phase::Single, 0)
    );
    assert!(bare.budget().is_zero());
    assert_eq!((bare.wires(), bare.subset()), (None, None));
    made(&bare, &mut Lists::default(), LEFT, |facts, constraints| {
        assert_eq!(facts.model, "");
        assert_eq!(
            (facts.phase, facts.hash_kind),
            (Phase::Single, HashKind::Token)
        );
        assert_eq!(
            (facts.tenant, facts.session_key),
            (Identity::NONE, Identity::NONE)
        );
        assert_eq!(facts.media, MediaCounts::default());
        assert_eq!((facts.seed, facts.block_size), (0, 0));
        assert!(facts.headers.is_empty() && facts.tried.is_empty());
        assert!(facts.block_hashes.is_empty());
        assert!(constraints.excluded.is_empty());
        assert_eq!(constraints.wire_modes, WireModes::NONE);
        assert_eq!(constraints.subset_hint, None);
    });
}

#[test]
fn an_enum_is_made_by_its_number_and_a_number_that_names_no_value_is_refused_by_its_field() {
    for (wire, record) in [
        (proto::Phase::Unspecified, Phase::Single),
        (proto::Phase::Single, Phase::Single),
        (proto::Phase::Prefill, Phase::Prefill),
        (proto::Phase::Decode, Phase::Decode),
        (proto::Phase::Encode, Phase::Encode),
    ] {
        let frame = edited(|facts| facts.phase = wire.into());
        let read = making(frame, |facts, _| facts.phase);
        assert_eq!(read, record, "{wire:?}");
    }
    for (wire, record) in [
        (proto::HashKind::Unspecified, HashKind::Token),
        (proto::HashKind::Token, HashKind::Token),
        (proto::HashKind::Text, HashKind::Text),
    ] {
        let frame = edited(|facts| facts.hash_kind = wire.into());
        let read = making(frame, |facts, _| facts.hash_kind);
        assert_eq!(read, record, "{wire:?}");
    }
    let refused = |frame| Checked::new(frame).expect_err("refused");
    assert_eq!(
        refused(edited(|facts| facts.phase = 5)),
        Refusal::OutOfRange("facts.phase")
    );
    assert_eq!(
        refused(edited(|facts| facts.hash_kind = 3)),
        Refusal::OutOfRange("facts.hash_kind")
    );
    assert_eq!(
        refused(edited(|facts| facts.phase = 5)).to_string(),
        "facts.phase is out of its range in this protocol version"
    );
}

/// Text hashes require their byte window because the view's block size is in tokens.
#[test]
fn a_text_frame_that_states_no_window_is_refused_by_its_field() {
    let refused = |frame| Checked::new(frame).expect_err("refused");
    assert_eq!(
        refused(edited(|facts| facts.block_size = 0)),
        Refusal::OutOfRange("facts.block_size")
    );
    let bare = edited(|facts| {
        facts.block_size = 0;
        facts.block_hashes.clear();
    });
    let read = making(bare, |facts, _| {
        (facts.hash_kind, facts.block_size, facts.block_hashes.len())
    });
    assert_eq!(read, (HashKind::Text, 0, 0), "no hash to price");
    for kind in [proto::HashKind::Token, proto::HashKind::Unspecified] {
        let frame = edited(|facts| {
            facts.hash_kind = kind.into();
            facts.block_size = 0;
        });
        let read = making(frame, |facts, _| (facts.hash_kind, facts.block_size));
        assert_eq!(read, (HashKind::Token, 0), "{kind:?}");
    }
    let stated = edited(|facts| facts.block_size = 64);
    let read = making(stated, |facts, _| (facts.hash_kind, facts.block_size));
    assert_eq!(read, (HashKind::Text, 64));
}

/// Plain tenant names are fingerprinted on read, while supplied fingerprints pass through.
#[test]
fn a_key_is_made_in_the_form_its_frame_carries() {
    let tenant = |form: Option<Form>| {
        let frame = edited(|facts| facts.tenant = Some(proto::Identity { form }));
        making(frame, |facts, _| {
            (facts.tenant.hash, facts.tenant.plain.map(str::to_owned))
        })
    };
    assert_eq!(tenant(Some(Form::Hash(5))), (5, None));
    assert_eq!(
        tenant(Some(Form::Plain("a".to_owned()))),
        (fingerprint(b"a"), Some("a".to_owned()))
    );
    for absent in [None, Some(Form::Hash(0)), Some(Form::Plain(String::new()))] {
        assert_eq!(tenant(absent.clone()), (0, None), "{absent:?}");
    }
    let unset = edited(|facts| facts.session_key = None);
    assert_eq!(making(unset, |facts, _| facts.session_key.hash), 0);
}

/// The hash form is the session's value, already scoped to model and phase, so it
/// is not scoped again.
#[test]
fn a_frames_session_key_names_the_contracts_session_in_either_form() {
    let sessions: [(proto::Phase, u64); 4] = [
        (proto::Phase::Single, 0x6e88_ff71_cc98_2a42),
        (proto::Phase::Prefill, 0x619f_dbb0_c262_9a55),
        (proto::Phase::Decode, 0x3e92_fbbd_183d_f4b6),
        (proto::Phase::Encode, 0x3780_ba54_336a_57d0),
    ];
    let named = |phase: proto::Phase, form: Option<Form>| {
        let frame = edited(|facts| {
            facts.phase = phase.into();
            facts.session_key = Some(proto::Identity { form });
        });
        making(frame, |facts, _| {
            let key = facts.session_key;
            (
                facts.session().get(),
                key.hash,
                key.plain.map(str::to_owned),
            )
        })
    };
    let key = fingerprint(b"conversation-7");
    for (phase, session) in sessions {
        let plain = "conversation-7".to_owned();
        assert_eq!(
            named(phase, Some(Form::Plain(plain.clone()))),
            (session, key, Some(plain)),
            "{phase:?}"
        );
        assert_eq!(
            named(phase, Some(Form::Hash(session))),
            (session, key, None),
            "{phase:?}"
        );
    }
    for absent in [None, Some(Form::Hash(0)), Some(Form::Plain(String::new()))] {
        let read = named(proto::Phase::Single, absent.clone());
        assert_eq!(read, (0, 0, None), "{absent:?}");
    }
    // The one value that would give the fingerprint no key has is no key's
    // session: its frame is refused where it is checked.
    let keyless = edited(|facts| {
        facts.phase = proto::Phase::Single.into();
        facts.session_key = Some(proto::Identity {
            form: Some(Form::Hash(0xc771_96d2_b9cf_9497)),
        });
    });
    let refused = Checked::new(keyless).expect_err("no key's session");
    assert_eq!(refused, Refusal::OutOfRange("facts.session_key.hash"));
}

/// Header names and list length share the view's limit of 256.
#[test]
fn a_count_past_its_records_width_is_made_at_its_widest_and_a_header_past_256_names_is_refused() {
    let frame = edited(|facts| {
        facts.attempt = 256;
        facts.media = Some(proto::MediaCounts {
            images: 65_536,
            audio: u32::MAX,
            video: 65_535,
            bytes: u32::MAX,
        });
    });
    let (attempt, media) = making(frame, |facts, _| (facts.attempt, facts.media));
    assert_eq!(attempt, u8::MAX);
    let widest = MediaCounts {
        images: u16::MAX,
        audio: u16::MAX,
        video: 65_535,
        bytes: u32::MAX,
    };
    assert_eq!(media, widest);
    let frame = edited(|facts| facts.headers[1].name = 256);
    assert_eq!(
        Checked::new(frame).expect_err("a name past the record's"),
        Refusal::OutOfRange("facts.headers.name")
    );
    // An empty header takes two wire bytes and a separate decoded record.
    let headers = |count| edited(|facts| facts.headers = vec![proto::Header::default(); count]);
    let read = making(headers(256), |facts, _| facts.headers.len());
    assert_eq!(read, 256);
    assert_eq!(
        Checked::new(headers(257)).expect_err("a header past a view's names"),
        Refusal::OutOfRange("facts.headers")
    );
    let size = |count| {
        let facts = headers(count).facts.expect("the full frame has facts");
        prost::Message::encoded_len(&facts)
    };
    assert_eq!(size(257) - size(0), 2 * 257);
    // Unknown wire bits are dropped where the frame is read: unknown-only still states wires, none
    // known. The request states none in each case.
    let stating = |bits: u32| {
        let mut frame = full();
        frame
            .constraints
            .as_mut()
            .expect("the full frame has constraints")
            .wire_modes = bits;
        let frame = Checked::new(frame).expect("a frame the record holds");
        let said = made(&frame, &mut Lists::default(), LEFT, |_, constraints| {
            constraints.wire_modes
        });
        (frame.wires(), said)
    };
    assert_eq!(
        stating(0b1_0000_1001),
        (Some(WireModes::HTTP), WireModes::NONE)
    );
    assert_eq!(
        stating(0b1_0000_0000),
        (Some(WireModes::NONE), WireModes::NONE)
    );
    assert_eq!(stating(0), (None, WireModes::NONE));
}

/// Dispatch addresses the answer's targets by index, so the maker asks for a full pick even under
/// a keyed ring.
#[test]
fn a_frames_decision_names_its_alternates() {
    let engine = engine("round_robin");
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let frame = frame_of(7, |_| {});
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::Single(members.lent()));
    assert_eq!(maker.plain(), None);

    let now = Instant::now();
    let named = places(&decided(&engine, &maker, now));
    assert_eq!(named.len(), MAX_TARGETS, "{named:?}");
    let mut apart = named.clone();
    apart.sort_unstable();
    apart.dedup();
    assert_eq!(apart.len(), MAX_TARGETS, "four workers: {named:?}");

    let alone = places(&decided(&engine, &SaysPlain(maker), now));
    assert_eq!(alone.len(), 1, "{alone:?}");

    let ring = self::engine("consistent_hashing");
    let keyed = frame_of(7, |frame| {
        let facts = frame.facts.as_mut().expect("the frame has facts");
        let form = Some(Form::Plain("talk-1".to_owned()));
        facts.session_key = Some(proto::Identity { form });
    });
    let mut buffers = Lists::default();
    let lists = buffers.of(&keyed);
    let maker = FrameRequest::new(&keyed, &lists, LEFT, WorkerLists::Single(members.lent()));
    let named = places(&decided(&ring, &maker, now));
    assert_eq!(named.len(), MAX_TARGETS, "a keyed frame: {named:?}");
}

/// A request told a snapshot picks by its reports; one told none reads the
/// engine's own, empty here.
#[test]
fn a_request_told_a_load_snapshot_is_decided_by_its_reports() {
    let engine = engine("least_load");
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let loads = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://worker-0:8000".to_owned(),
            one_rank_load(900_000, 0.9, 10.0),
        ),
        (
            "http://worker-1:8000".to_owned(),
            one_rank_load(0, 0.1, 10.0),
        ),
    ]);
    let now = Instant::now();
    let mut buffers = Lists::default();
    let (mut told, mut untold) = (Vec::new(), Vec::new());
    for seed in 0..32 {
        let frame = frame_of(seed, |_| {});
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::Single(members.lent()));
        assert!(maker.loads().is_none());
        untold.push(places(&decided(&engine, &maker, now))[0]);
        let maker = maker.reading(&loads);
        assert!(maker.loads().is_some_and(|read| Arc::ptr_eq(read, &loads)));
        told.push(places(&decided(&engine, &maker, now))[0]);
    }
    assert!(told.iter().all(|place| *place == 1), "{told:?}");
    assert!(untold.contains(&0), "{untold:?}");
}

#[test]
fn the_hashes_past_what_the_document_reads_are_cut_and_the_first_kept() {
    let frame = frame_of(7, |frame| {
        let facts = frame.facts.as_mut().expect("the frame has facts");
        facts.block_hashes = (1..=12).collect();
    });
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
    let read = |document: &PolicySpec| {
        let spec = applied(document);
        maker.make(&spec).facts.block_hashes.to_vec()
    };
    // A prefix key 256 tokens deep, in blocks of the view's 32 tokens.
    let mut keyed = preset("prefix_hash");
    keyed.view.block_size = Some(32);
    assert_eq!(read(&keyed), (1..=8).collect::<Vec<u64>>());
    // A stage with no depth of its own reads to the view's cap.
    assert_eq!(read(&preset("cache_aware")), (1..=12).collect::<Vec<u64>>());
    assert_eq!(read(&preset("random")), Vec::<u64>::new());
}

/// Convert spec token depth using the frame's block size, or the view's size for
/// unsized token hashes.
#[test]
fn the_hashes_are_cut_in_blocks_of_the_frames_own_size_and_kind() {
    let mut keyed = preset("prefix_hash");
    keyed.view.block_size = Some(32);
    let spec = applied(&keyed);
    let read = |kind: proto::HashKind, block_size: u32| {
        let frame = frame_of(7, |frame| {
            let facts = frame.facts.as_mut().expect("the frame has facts");
            facts.block_hashes = (1..=40).collect();
            facts.hash_kind = kind.into();
            facts.block_size = block_size;
        });
        let mut buffers = Lists::default();
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
        maker.make(&spec).facts.block_hashes.len()
    };
    let tokens = |block_size: u32| read(proto::HashKind::Token, block_size);
    assert_eq!((tokens(0), tokens(16), tokens(64)), (8, 16, 4));
    // A text's blocks are sized in bytes, four to a token, and a frame that
    // carries a text's hashes states their size.
    let text = |block_size: u32| read(proto::HashKind::Text, block_size);
    assert_eq!((text(32), text(64)), (32, 16));
}

/// Preserve zero so the engine still declines if the caller bypasses `GatewayPlaces::taken`.
#[test]
fn a_hint_of_0_reaches_the_engine_which_refuses_a_single_request_not_answered_for_it() {
    let engine = engine("random");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let frame = frame_of(7, |frame| {
        frame.constraints = Some(proto::Constraints {
            subset_hint: Some(0),
            ..proto::Constraints::default()
        });
    });
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::Single(members.lent()));
    let spec = applied(&preset("random"));
    assert_eq!(maker.make(&spec).constraints.subset_hint, Some(0));
    assert_eq!(
        shed_of(decided(&engine, &maker, Instant::now())),
        (ShedReason::PolicyDeclined, SUBSET_HINT)
    );
}

/// `subset-hint` zero sheds a pair as `NoEndpoints`, as in gateway routing.
#[test]
fn a_pairs_frame_is_decided_over_its_two_lists_and_shed_where_it_hints_0() {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    document.generation = 1;
    let engine = InProcess::new(applied(&document));
    let side = |name: &str, worker_type: WorkerType, count: usize| -> Arc<[Arc<dyn Worker>]> {
        (0..count)
            .map(|at| typed(format!("grpc://{name}-{at}:9000"), worker_type))
            .collect()
    };
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 3);
    let (prefill, decode) = (
        PublishedList::new(Arc::clone(&prefills)),
        PublishedList::new(Arc::clone(&decodes)),
    );
    let all = [0_u32, 1, 2];
    let classes = PartnerClasses::number(3, [&all[..], &all[..]]);
    let pair = PairLists {
        prefill: prefill.lent(),
        decode: decode.lent(),
        classes: &classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let now = Instant::now();
    let asked = |hint: Option<u32>| {
        let frame = frame_of(7, |frame| {
            let facts = frame.facts.as_mut().expect("the frame has facts");
            facts.phase = proto::Phase::Prefill.into();
            frame.constraints = Some(proto::Constraints {
                subset_hint: hint,
                ..proto::Constraints::default()
            });
        });
        let mut buffers = Lists::default();
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::Pair(pair));
        decided(&engine, &maker, now)
    };
    for hint in [None, Some(2)] {
        let Decided::Whole(whole, _) = asked(hint) else {
            panic!("a whole decision");
        };
        let pick = whole.decision.pick().expect("a pick");
        let first = pick.targets.first().expect("a target");
        assert!(first.pair.is_some(), "a prefill with its decode: {first:?}");
    }
    assert_eq!(
        shed_of(asked(Some(0))),
        (ShedReason::NoEndpoints, SUBSET_HINT)
    );
}

/// Address fingerprints cannot substitute for store IDs in tried or excluded lists.
#[test]
fn a_frame_names_a_worker_by_the_stores_id_over_a_list_that_states_it() {
    let engine = engine("random");
    let list = pool(4);
    // The store's id of the worker at each place of the list.
    let stored = |place: usize| WorkerId(1_000 + place as u64);
    let mut place = 0;
    let stating = PublishedList::with_facts(Arc::clone(&list), |_| {
        place += 1;
        FixedFacts {
            id: Some(stored(place - 1)),
            ..FixedFacts::default()
        }
    });
    let silent = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let asked = |members: &PublishedList, seed: u64| {
        let frame = frame_of(seed, |frame| {
            frame.constraints = Some(proto::Constraints {
                excluded: vec![stored(1).0, stored(2).0],
                ..proto::Constraints::default()
            });
        });
        let mut buffers = Lists::default();
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::Single(members.lent()));
        let Decided::Whole(whole, _) = decided(&engine, &maker, now) else {
            panic!("a whole decision");
        };
        let pick = whole.decision.pick().expect("a pick");
        pick.targets.iter().copied().collect::<Vec<_>>()
    };
    let mut unstated = Vec::new();
    for seed in 0..32 {
        for target in asked(&stating, seed) {
            assert!([0, 3].contains(&target.position), "seed {seed}: {target:?}");
            assert_eq!(target.id, stored(target.position as usize), "seed {seed}");
        }
        unstated.extend(asked(&silent, seed).iter().map(|target| target.position));
    }
    assert!(
        unstated.contains(&1) && unstated.contains(&2),
        "{unstated:?}"
    );
}

/// Strip positive hints because the worker-list engine declines requests that carry one.
#[test]
fn a_positive_subset_hint_reaches_no_stage() {
    let engine = engine("random");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let now = Instant::now();
    let asked = |seed: u64, hint: Option<u32>| {
        let frame = frame_of(seed, |frame| {
            frame.constraints = Some(proto::Constraints {
                subset_hint: hint,
                ..proto::Constraints::default()
            });
        });
        let mut buffers = Lists::default();
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::Single(members.lent()));
        places(&decided(&engine, &maker, now))
    };
    for seed in 0..16 {
        let free = asked(seed, None);
        assert!(!free.is_empty(), "a pick at seed {seed}");
        assert_eq!(asked(seed, Some(2)), free, "seed {seed}");
    }

    let stated = Stated {
        request: Request {
            id: &[1],
            facts: RequestFacts {
                model: MODEL,
                ..RequestFacts::default()
            },
            constraints: Constraints {
                subset_hint: Some(2),
                ..Constraints::default()
            },
        },
        members: &members,
    };
    assert_eq!(
        shed_of(decided(&engine, &stated, now)),
        (ShedReason::PolicyDeclined, SUBSET_HINT)
    );
}

/// Rotation state is per engine, so run both sequences in the same order on separate engines.
#[test]
fn a_frame_and_the_equal_request_stated_ahead_decide_alike() {
    for name in ["round_robin", "random", "power_of_two"] {
        let (by_frame, by_request) = (engine(name), engine(name));
        let list = pool(8);
        let (framed, stated) = (
            PublishedList::new(Arc::clone(&list)),
            PublishedList::new(Arc::clone(&list)),
        );
        let now = Instant::now();
        for seed in 0..64 {
            let frame = frame_of(seed, |_| {});
            let mut buffers = Lists::default();
            let lists = buffers.of(&frame);
            let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::Single(framed.lent()));
            let request = Stated {
                request: Request {
                    id: &[1],
                    facts: RequestFacts {
                        model: MODEL,
                        seed,
                        budget_micros: 1_500,
                        ..RequestFacts::default()
                    },
                    constraints: Constraints::default(),
                },
                members: &stated,
            };
            let named = places(&decided(&by_frame, &maker, now));
            assert!(!named.is_empty(), "{name} picks at seed {seed}");
            assert_eq!(
                named,
                places(&decided(&by_request, &request, now)),
                "{name} at seed {seed}"
            );
        }
    }
}

/// Returns the entry's IDs after its partition page and the number of tokens each page represents.
fn entry_of(
    (hashes, block_size, kind): (&[u64], u32, proto::HashKind),
    depth: usize,
    block: u32,
) -> Option<(Vec<u32>, u32)> {
    let frame = frame_of(7, |frame| {
        let facts = frame.facts.as_mut().expect("the frame has facts");
        facts.block_hashes = hashes.to_vec();
        facts.block_size = block_size;
        facts.hash_kind = kind.into();
    });
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
    assert!(
        maker.token_key(2).is_none(),
        "a frame's plain maker names none"
    );
    let named = maker.naming_entry(depth, block);
    let key = named.token_key(2)?;
    assert_eq!(
        key.marker, ENTRY_MARKER_IDS,
        "the frame's partition leads as one page"
    );
    Some((key.tokens[key.marker..].to_vec(), key.page_tokens))
}

const HASHES: [u64; 2] = [0xAAAA_AAAA_1111_1111, 0xBBBB_BBBB_2222_2222];
const TOKENS: proto::HashKind = proto::HashKind::Token;
const TEXT: proto::HashKind = proto::HashKind::Text;

/// The named entry and request use the same hash prefix even when the spec itself reads no hashes.
#[test]
fn a_frames_entry_is_each_block_hash_as_one_page() {
    let (a, b) = ([0x1111_1111, 0xAAAA_AAAA], [0x2222_2222, 0xBBBB_BBBB]);
    let entry = |block_size, depth| entry_of((&HASHES, block_size, TOKENS), depth, 16);
    let whole = [a[0], a[1], b[0], b[1]];
    assert_eq!(entry(4, 2), Some((whole.to_vec(), 4)));
    assert_eq!(
        entry(4, 9),
        Some((whole.to_vec(), 4)),
        "no more than it carries"
    );
    assert_eq!(entry(4, 1), Some((whole[..2].to_vec(), 4)));
    assert_eq!(entry(4, 0), None, "a decision that reads no hash");
    assert_eq!(entry(3, 2), Some((whole.to_vec(), 3)));
    let frame = frame_of(7, |frame| {
        let facts = frame.facts.as_mut().expect("the frame has facts");
        facts.block_hashes = HASHES.to_vec();
    });
    let mut buffers = Lists::default();
    let lists = buffers.of(&frame);
    let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
    let spec = applied(&preset("random"));
    assert!(maker.make(&spec).facts.block_hashes.is_empty());
    let told = maker.naming_entry(1, 16);
    assert_eq!(told.make(&spec).facts.block_hashes, &HASHES[..1]);
}

#[test]
fn a_frame_that_states_no_block_size_names_blocks_of_the_documents_size() {
    let entry = entry_of((&HASHES[..1], 0, TOKENS), 1, 6);
    let (low, high) = (0x1111_1111, 0xAAAA_AAAA);
    assert_eq!(entry, Some((vec![low, high], 6)));
}

/// Token-hash pages fall back to the spec's block size when the frame states none;
/// with neither, no entry.
#[test]
fn a_block_of_one_token_names_its_entry() {
    let tokens = |block_size, block| {
        let entry = entry_of((&HASHES, block_size, TOKENS), 2, block);
        entry.map(|(ids, unit)| (ids.len(), unit))
    };
    assert_eq!(tokens(1, 16), Some((4, 1)));
    assert_eq!(tokens(0, 1), Some((4, 1)));
    assert_eq!(tokens(2, 1), Some((4, 2)));
    assert_eq!(tokens(0, 0), None, "no size to state");
}

/// A text window must represent a whole number of tokens to key a page, regardless of
/// the spec's block size.
#[test]
fn a_frame_of_text_names_its_entry_a_page_a_window() {
    let text = |window| entry_of((&HASHES, window, TEXT), 2, 16);
    let sized = |window| text(window).map(|(ids, unit)| (ids.len(), unit));
    assert_eq!(sized(8), Some((4, 2)));
    assert_eq!(sized(64), Some((4, 16)));
    assert_eq!(sized(4), Some((4, 1)), "a window of one token");
    assert_eq!(sized(6), None, "a window of a token and a half");
    assert_eq!(sized(3), None, "a window under one token");
    let blocks = entry_of((&HASHES, 2, TOKENS), 2, 16);
    assert_eq!(text(8), blocks, "the same pages behind the lead");
}

/// As in `Table::under_one_block`, a lone hash with a stated sub-block token count has no entry.
#[test]
fn a_frame_under_one_block_names_no_entry() {
    let entry_in = |kind: proto::HashKind, hashes: &[u64], tokens: u32, block_size: u32| {
        let frame = frame_of(7, |frame| {
            let facts = frame.facts.as_mut().expect("the frame has facts");
            facts.block_hashes = hashes.to_vec();
            facts.prompt_tokens = tokens;
            facts.block_size = block_size;
            facts.hash_kind = kind.into();
        });
        let mut buffers = Lists::default();
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
        let named = maker.naming_entry(4, 16);
        let key = named.token_key(2);
        key.map(|key| (key.tokens.len() - key.marker) / SentTrees::PAGE)
    };
    let entry = |hashes: &[u64], tokens: u32, size: u32| entry_in(TOKENS, hashes, tokens, size);
    // A window of 32 bytes stands for eight tokens.
    assert_eq!(entry_in(TEXT, &HASHES[..1], 7, 32), None, "under a window");
    assert_eq!(entry_in(TEXT, &HASHES[..1], 8, 32), Some(1));
    assert_eq!(entry(&HASHES[..1], 7, 8), None, "under one of its own");
    assert_eq!(entry(&HASHES[..1], 8, 8), Some(1));
    assert_eq!(entry(&HASHES[..1], 15, 0), None, "under the document's");
    assert_eq!(entry(&HASHES[..1], 16, 0), Some(1));
    assert_eq!(entry(&HASHES[..1], 0, 8), Some(1), "no count stated");
    assert_eq!(entry(&HASHES, 7, 8), Some(2), "a second hash");
}

/// Workers' event hashes omit the partition's extra key, so the marker must
/// separate identical hashes.
#[test]
fn a_frames_entry_is_led_by_its_partitions_page() {
    let keyed = |partition: u64, kind: proto::HashKind| {
        let frame = frame_of(7, |frame| {
            let facts = frame.facts.as_mut().expect("the frame has facts");
            facts.block_hashes = HASHES.to_vec();
            facts.block_size = 4;
            facts.hash_kind = kind.into();
            facts.namespace_seed = partition;
        });
        let mut buffers = Lists::default();
        let lists = buffers.of(&frame);
        let maker = FrameRequest::new(&frame, &lists, LEFT, WorkerLists::None);
        let named = maker.naming_entry(2, 16);
        let key = named.token_key(2).expect("two blocks of four tokens");
        assert_eq!(key.marker, ENTRY_MARKER_IDS);
        key.tokens.into_owned()
    };
    let key_of = |partition| keyed(partition, TOKENS);
    let one = key_of(0x5555_5555_3333_3333);
    let other = key_of(0x6666_6666_3333_3333);
    // What a gateway states for a request of no partition.
    let plain_seed = crate::engine::HashSeeds::PLAIN.partition;
    let plain = key_of(plain_seed);
    let unset = key_of(0);
    assert_eq!(one[..2], [0x3333_3333, 0x5555_5555]);
    assert_eq!(other[..2], [0x3333_3333, 0x6666_6666]);
    let low = u32::try_from(plain_seed & u64::from(u32::MAX)).expect("a half");
    let high = u32::try_from(plain_seed >> 32).expect("a half");
    assert_eq!(plain[..2], [low, high]);
    assert_ne!(plain_seed, 0, "the plain seed is no unset one");
    assert_eq!(unset[..2], [0, 0]);
    assert_eq!(one[2..], other[2..], "the blocks' ids are the same");
    assert_eq!(one.len(), ENTRY_MARKER_IDS + 2 * SentTrees::PAGE);
    let tree = SentTrees::default().token_tree(MODEL);
    tree.insert_tokens(&one, "http://worker-0:8000");
    let matched = |entry: &[u32]| tree.match_prefix_with_counts(entry).matched_token_count;
    assert_eq!(matched(&one), one.len());
    assert_eq!(matched(&other), 0, "another partition");
    assert_eq!(matched(&plain), 0, "no partition");
    assert_eq!(matched(&unset), 0, "no seed stated");
    // A text entry's seed has every bit flipped, so text and token keys part at the first page.
    let text = keyed(0x5555_5555_3333_3333, TEXT);
    assert_eq!(text[..2], [0xCCCC_CCCC, 0xAAAA_AAAA]);
    assert_eq!(text[2..], one[2..], "the windows' ids are the same");
    assert_eq!(matched(&text), 0, "a frame of text");
}

/// The key states the frame's block size as is, even where two blocks' tokens pass 32 bits.
#[test]
fn an_entry_holds_a_page_a_block_whatever_size_its_frame_states() {
    let hashes = [1, 2, 3, 4];
    let entry = |block_size| {
        let entry = entry_of((&hashes, block_size, TOKENS), 4, 16);
        entry.map(|(ids, unit)| (ids.len(), unit))
    };
    for size in [1, 16, 1 << 17, (1 << 17) + 1, u32::MAX] {
        let whole = Some((4 * SentTrees::PAGE, size));
        assert_eq!(entry(size), whole, "blocks of {size}");
    }
}

/// The tree matches pairs of IDs as whole pages, so a shared hash half cannot add a partial block.
#[test]
fn a_block_of_an_odd_count_of_tokens_is_matched_by_its_whole_blocks() {
    let sent = [1, 2, 3, 4, 5];
    for size in [1_u32, 3, 5, 7] {
        let entry = |hashes: &[u64]| {
            let entry = entry_of((hashes, size, TOKENS), 5, 16);
            entry.expect("five blocks").0
        };
        let tree = SentTrees::default().token_tree(MODEL);
        let whole = entry(&sent);
        assert_eq!(whole.len(), 5 * SentTrees::PAGE);
        tree.insert_tokens(&whole, "http://worker-0:8000");
        for shared in 0..=sent.len() {
            let mut next = sent;
            for hash in &mut next[shared..] {
                *hash += 100;
            }
            let found = tree.match_prefix_with_counts(&entry(&next));
            let blocks = found.matched_token_count / SentTrees::PAGE;
            assert_eq!(blocks, shared, "blocks of {size}");
        }
    }
}
