//! This integration test compiles as an external crate. Where a match names every variant,
//! removing `#[non_exhaustive]` makes the wildcard unreachable and fails the lint. One enum
//! and one `oneof` cover the shared `service::proto` attribute in `build.rs`.
//!
//! External callers use `..` for open patterns and build records from constructors,
//! constants, defaults or parsed text. Construction tests protect those entry points.
//! Checking a record's attribute takes a lint, a compile-fail example or review where
//! the lint is suppressed. Policy record tests live in `growing_types_cases/document.rs`.

#![deny(unreachable_patterns)]

#[cfg(feature = "in-process")]
use std::borrow::Cow;
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

#[cfg(feature = "in-process")]
use smg_grand_central::engine::Declined;
#[cfg(feature = "in-process")]
use smg_grand_central::engine::{GivenUp, Refusal, TextKey, TokenKey};
use smg_grand_central::{
    document::Needs,
    engine::{
        Demands, DrawUnit, EncodeMember, HashSeeds, Health, LoadRow, Phase, Plain, PoolWord,
        Profile, Request, RequestFacts, ScoreFront, ScoreSpread, Shortlist, WeightedScorer,
        WireModes, WorkerId,
    },
    load::SignalCell,
    policies::prefix_hash::HeadRule,
    service::elector::{ElectionSettings, LeaseRecord},
    stages::{Best, LeastRequests},
    store::{pairing::PairingDescriptor, EncodeHandoff, EncodeOffer, Position},
    tracking::{EventKind, Membership, Outcome, ReleaseReason, Side, Signal, TransportClass},
};

#[path = "growing_types_cases/document.rs"]
mod document;

const ANOTHER: &str = "another";

#[test]
fn a_match_on_an_event_names_todays_cases_and_keeps_an_arm_for_the_rest() {
    let class = |class: TransportClass| match class {
        TransportClass::Ok => "ok",
        TransportClass::ClientError => "client-error",
        TransportClass::ServerError => "server-error",
        TransportClass::ConnectFailed => "connect-failed",
        TransportClass::Timeout => "timeout",
        TransportClass::Cancelled => "cancelled",
        _ => ANOTHER,
    };
    assert_eq!(class(TransportClass::Timeout), "timeout");

    let reason = |reason: ReleaseReason| match reason {
        ReleaseReason::Abandoned => "abandoned",
        ReleaseReason::LateDecision => "late-decision",
        ReleaseReason::ClientGone => "client-gone",
        ReleaseReason::CommitFailed => "commit-failed",
        ReleaseReason::Expired => "expired",
        ReleaseReason::WorkerRemoved => "worker-removed",
        ReleaseReason::Preempted => "preempted",
        _ => ANOTHER,
    };
    assert_eq!(reason(ReleaseReason::Expired), "expired");

    let kind = |kind: EventKind| match kind {
        EventKind::Issued => "issued",
        EventKind::Dispatched => "dispatched",
        EventKind::Completed => "completed",
        EventKind::Released => "released",
        EventKind::Membership => "membership",
        EventKind::Signal => "signal",
        _ => ANOTHER,
    };
    // A slice keeps the type independent of the number of event kinds.
    let kinds: &[EventKind] = EventKind::ALL;
    let named = kinds.iter().all(|each| kind(*each) != ANOTHER);
    assert!(named, "a kind this file does not name");

    let change = |change: &Membership<'_>| match change {
        Membership::Added(_) => "added",
        Membership::Removed(_) => "removed",
        Membership::Replaced { .. } => "replaced",
        Membership::Relabelled(_) => "relabelled",
        Membership::Resized(_) => "resized",
        Membership::Snapshot(_) => "snapshot",
        Membership::Left { .. } => "left",
        _ => ANOTHER,
    };
    let models = ["a-model".to_owned()];
    assert_eq!(
        change(&Membership::replaced(WorkerId(1), WorkerId(2))),
        "replaced"
    );
    assert_eq!(change(&Membership::left(WorkerId(2), &models)), "left");
    assert_eq!(change(&Membership::Added(WorkerId(3))), "added");

    let signal = |signal: &Signal<'_>| match signal {
        Signal::Load { .. } => "load",
        Signal::Health { .. } => "health",
        Signal::GatewayVeto { .. } => "gateway-veto",
        _ => ANOTHER,
    };
    let told = [
        Signal::load(WorkerId(1), 0, LoadRow::default(), 0),
        Signal::health(WorkerId(1), Health::default()),
        Signal::gateway_veto(WorkerId(1), 500_000),
    ];
    assert_eq!(
        told.each_ref().map(signal),
        ["load", "health", "gateway-veto"]
    );
}

#[test]
fn a_match_on_a_stages_answer_keeps_an_arm_for_the_rest() {
    let spread = |spread: ScoreSpread| match spread {
        ScoreSpread::Any => "any",
        ScoreSpread::Levels(_) => "levels",
        ScoreSpread::Alike => "alike",
        _ => ANOTHER,
    };
    assert_eq!(spread(ScoreSpread::Levels(0.25)), "levels");

    let front = |front: ScoreFront| match front {
        ScoreFront::Unsaid => "unsaid",
        ScoreFront::Alike => "alike",
        ScoreFront::At(_) => "at",
        ScoreFront::Whole => "whole",
        _ => ANOTHER,
    };
    assert_eq!(front(ScoreFront::At(3)), "at");

    let unit = |unit: DrawUnit| match unit {
        DrawUnit::Row => "row",
        DrawUnit::Engine => "engine",
        _ => ANOTHER,
    };
    assert_eq!(unit(DrawUnit::default()), "row");
}

#[cfg(feature = "in-process")]
#[test]
fn a_match_on_the_word_of_an_answer_given_up_keeps_an_arm_for_the_rest() {
    let word = |word: GivenUp| match word {
        GivenUp::PastDeadline => "past-deadline",
        GivenUp::NoTargetHeld => "no-target-held",
        _ => ANOTHER,
    };
    assert_eq!(word(GivenUp::NoTargetHeld), "no-target-held");
}

/// The wildcard also covers admission holds, so this match cannot enforce `#[non_exhaustive]`.
#[cfg(feature = "in-process")]
#[test]
fn a_match_on_a_refusal_names_todays_case_and_keeps_an_arm_for_the_rest() {
    let word = |refusal: Refusal| match refusal {
        Refusal::Limit { retry_after: None } => "limit, no retry helps",
        Refusal::Limit { .. } => "limit",
        _ => ANOTHER,
    };
    let hint = std::num::NonZeroU16::new(7);
    assert_eq!(word(Refusal::Limit { retry_after: hint }), "limit");
    let none = Refusal::Limit { retry_after: None };
    assert_eq!(word(none), "limit, no retry helps");
}

#[cfg(feature = "in-process")]
#[test]
fn a_match_on_a_decline_by_name_keeps_an_arm_for_the_rest() {
    let word = |word: Declined| match word {
        Declined::Unbound => "unbound",
        Declined::Profile => "profile",
        Declined::By(name) => name,
        _ => ANOTHER,
    };
    assert_eq!(word(Declined::Unbound), "unbound");
    assert_eq!(word(Declined::Profile), "profile");
    assert_eq!(word(Declined::By("a-picker")), "a-picker");
}

#[test]
fn an_answer_record_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let Shortlist {
        compared,
        alternates,
        ..
    } = Shortlist::new(2, 1);
    assert_eq!((compared, alternates), (2, 1));
    assert_eq!(Shortlist::all(5), Shortlist::new(5, 0));

    let boundaries = [64, 128];
    let HeadRule {
        depth,
        boundaries: cut,
        ..
    } = HeadRule::new(256, &boundaries);
    assert_eq!((depth, cut), (256, &boundaries[..]));
}

/// Each flag setter must change only its flag. The chain starts at the default, `Needs::NONE`.
#[test]
fn needs_are_written_as_one_chain_a_call_a_flag() {
    assert_eq!(Needs::NONE, Needs::default());
    type Call = fn(Needs) -> Needs;
    type Set = fn(&mut Needs);
    let flags: [(Call, Set); 14] = [
        (Needs::with_text, |needs| needs.text = true),
        (Needs::with_token_hashes, |needs| needs.token_hashes = true),
        (Needs::with_text_hashes, |needs| needs.text_hashes = true),
        (Needs::with_prompt_size, |needs| needs.prompt_size = true),
        (Needs::with_loads, |needs| needs.loads = true),
        (Needs::with_events, |needs| needs.events = true),
        (Needs::with_sent_prefixes, |needs| {
            needs.sent_prefixes = true;
        }),
        (Needs::with_ring, |needs| needs.ring = true),
        (Needs::with_headers, |needs| needs.headers = true),
        (Needs::with_media, |needs| needs.media = true),
        (Needs::with_active_sessions, |needs| {
            needs.active_sessions = true;
        }),
        (Needs::with_session_in_flight, |needs| {
            needs.session_in_flight = true;
        }),
        (Needs::with_affinity, |needs| needs.affinity = true),
        (Needs::with_signal_cells, |needs| needs.signal_cells = true),
    ];
    let (mut chained, mut every) = (Needs::NONE, Needs::NONE);
    for (at, (call, set)) in flags.into_iter().enumerate() {
        let mut alone = Needs::NONE;
        set(&mut alone);
        assert_ne!(alone, Needs::NONE, "flag {at}");
        assert_eq!(call(Needs::NONE), alone, "flag {at}: its call");
        chained = call(chained);
        set(&mut every);
    }
    assert_eq!(chained, every);
    let mut sampled = every;
    sampled.sample = 8;
    assert_eq!(every.with_sample(8), sampled);
}

#[test]
fn an_outcome_is_made_by_its_calls_and_read_by_a_pattern_that_ends_open() {
    let reported = Outcome::reported(503, TransportClass::ServerError);
    assert_eq!(
        (reported.side, reported.served),
        (Side::Single, WorkerId(0))
    );
    let mut outcome = reported.with_served(Side::Decode, WorkerId(7));
    outcome.tokens_out = 12;
    let Outcome {
        side,
        served,
        status,
        class,
        tokens_out,
        ..
    } = outcome;
    assert_eq!(
        (side, served, status, class, tokens_out),
        (
            Side::Decode,
            WorkerId(7),
            503,
            TransportClass::ServerError,
            12
        )
    );
}

#[test]
fn a_plain_request_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let Plain {
        phase,
        wires,
        prompt_tokens,
        ..
    } = Plain::of(Phase::Decode, WireModes::GRPC, 7);
    assert_eq!(
        (phase, wires, prompt_tokens),
        (Phase::Decode, WireModes::GRPC, 7)
    );
}

#[test]
fn an_encode_member_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let offer = EncodeOffer::default();
    let EncodeMember {
        runtime,
        offer: read,
        ..
    } = EncodeMember::of("a runtime", &offer);
    assert_eq!(runtime, "a runtime");
    assert!(std::ptr::eq(read, &offer));
}

/// The default offer states no handoff.
#[test]
fn an_encode_offer_starts_from_its_default_and_takes_a_field_by_assignment() {
    let mut offer = EncodeOffer::default();
    offer.handoff = EncodeHandoff::Push;
    offer.producer = true;
    offer.connector = Some("a connector".to_owned());
    let EncodeOffer {
        handoff,
        producer,
        consumer,
        connector,
        references,
        ..
    } = offer;
    assert_eq!(
        (
            handoff,
            producer,
            consumer,
            connector.as_deref(),
            references
        ),
        (EncodeHandoff::Push, true, false, Some("a connector"), false)
    );
}

/// The default descriptor reports no pairing information.
#[test]
fn a_pairing_descriptor_starts_from_its_default_and_takes_a_field_by_assignment() {
    let mut descriptor = PairingDescriptor::default();
    descriptor.transport = Some("a transport".to_owned());
    let PairingDescriptor {
        protocol,
        transport,
        version,
        kv_layout,
        ..
    } = descriptor;
    assert_eq!(
        (protocol, transport.as_deref(), version),
        (None, Some("a transport"), None)
    );
    assert!(kv_layout.iter().all(Option::is_none));
}

/// The default position precedes every write.
#[test]
fn a_position_starts_from_its_default_and_takes_a_field_by_assignment() {
    let mut position = Position::default();
    position.seq = 9;
    position.term = 2;
    let Position { seq, term, .. } = position;
    assert_eq!((seq, term), (9, 2));
}

#[test]
fn a_signal_cell_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let SignalCell {
        value,
        sampled_at_micros,
        ..
    } = SignalCell::of(2.5, 40);
    assert_eq!(
        (value.to_bits(), sampled_at_micros),
        (2.5_f64.to_bits(), 40)
    );
    assert!(SignalCell::NONE.is_none());
}

#[test]
fn a_pools_word_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let word = AtomicU64::new(3);
    let PoolWord {
        rows, word: read, ..
    } = PoolWord::of(8, &word);
    assert_eq!((rows, read.load(Ordering::Relaxed)), (8, 3));
}

/// `page_tokens` defaults to zero for token IDs. Hosts using other IDs set the page size.
#[cfg(feature = "in-process")]
#[test]
fn a_token_key_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let mut key = TokenKey::of(Cow::Borrowed(&[5, 6, 7]), 1);
    assert_eq!(key.page_tokens, 0, "an id is a token");
    key.page_tokens = 16;
    let TokenKey {
        tokens,
        marker,
        page_tokens,
        ..
    } = key;
    assert_eq!((&tokens[..], marker, page_tokens), (&[5, 6, 7][..], 1, 16));
}

#[cfg(feature = "in-process")]
#[test]
fn a_text_key_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let TextKey { text, marker, .. } = TextKey::of(Cow::Borrowed("a prompt"), 2);
    assert_eq!((&*text, marker), ("a prompt", 2));
}

#[test]
fn a_weighted_scorer_reads_back_the_weight_it_was_started_with() {
    let WeightedScorer { weight, .. } = WeightedScorer::of(Box::new(LeastRequests), 2.5);
    assert_eq!(weight.to_bits(), 2.5_f32.to_bits());
}

#[test]
fn a_profile_reads_back_the_name_it_was_started_with() {
    let Profile {
        name,
        filters,
        scorers,
        ..
    } = Profile::of("a profile".into(), Box::new(Best));
    assert_eq!(name, "a profile");
    assert!(filters.is_empty() && scorers.is_empty());
}

#[test]
fn an_elections_timing_starts_from_its_default_and_takes_a_field_by_assignment() {
    let mut timing = ElectionSettings::default();
    timing.duration = Duration::from_secs(6);
    let ElectionSettings {
        duration,
        renew_period,
        renew_deadline,
        ..
    } = timing;
    assert_eq!(
        (duration, renew_period, renew_deadline),
        (
            Duration::from_secs(6),
            Duration::from_secs(1),
            Duration::from_secs(2)
        )
    );
}

/// The default lease has no holder and term zero.
#[test]
fn a_leases_record_starts_from_its_default_and_takes_a_field_by_assignment() {
    let mut record = LeaseRecord::default();
    record.holder = "controller-0".to_owned();
    record.term = 3;
    let LeaseRecord {
        holder,
        term,
        acquired_at_micros,
        renewed_at_micros,
        duration_ms,
        ..
    } = record;
    assert_eq!(
        (
            holder.as_str(),
            term,
            acquired_at_micros,
            renewed_at_micros,
            duration_ms
        ),
        ("controller-0", 3, 0, 0, 0)
    );
}

#[cfg(any(feature = "wasm", feature = "controller"))]
mod a_plugins_row {
    use smg_grand_central::plugins::shared::{BreakerSpec, Exposure, HeaderSet, Reveal};

    /// By default a plugin sees tenant and session key fingerprints and no headers.
    #[test]
    fn an_exposure_starts_from_its_default_and_takes_a_field_by_assignment() {
        let mut view = Exposure::default();
        view.tenant = Reveal::Plain;
        let Exposure {
            tenant,
            session_key,
            headers,
            ..
        } = view;
        assert_eq!(
            (tenant, session_key, headers),
            (Reveal::Plain, Reveal::Hash, HeaderSet::NONE)
        );
    }

    #[test]
    fn a_breaker_starts_from_its_default_and_takes_a_field_by_assignment() {
        let mut breaker = BreakerSpec::default();
        breaker.failures = 2;
        let BreakerSpec {
            failures,
            window_micros,
            cooldown_micros,
            ..
        } = breaker;
        assert_eq!(
            (failures, window_micros, cooldown_micros),
            (2, 10_000_000, 30_000_000)
        );
    }

    #[cfg(feature = "wasm")]
    #[test]
    fn an_interface_version_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        use smg_grand_central::plugins::wasm::Abi;

        const PINNED: Abi = Abi::of(1, 3);

        let Abi { major, minor, .. } = PINNED;
        assert_eq!((major, minor), (1, 3));
        assert_eq!(PINNED, Abi::V1_3);
    }

    #[cfg(feature = "controller")]
    #[test]
    fn a_plugin_dials_tls_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        use smg_grand_central::plugins::grpc::Tls;

        let Tls {
            server_name,
            ca_pem,
            cert_pem,
            key_pem,
            ..
        } = Tls::of(
            "plugin.internal".to_owned(),
            b"an authority".to_vec(),
            b"a chain".to_vec(),
            b"a key".to_vec(),
        );
        assert_eq!(
            (
                server_name.as_str(),
                &ca_pem[..],
                &cert_pem[..],
                &key_pem[..]
            ),
            (
                "plugin.internal",
                &b"an authority"[..],
                &b"a chain"[..],
                &b"a key"[..]
            )
        );
    }
}

#[cfg(feature = "controller")]
mod a_controllers_start {
    use std::{net::SocketAddr, path::PathBuf};

    use smg_grand_central::service::{
        controller::{Config, ElectionConfig, LeasePlace, Listener, Scope, Tls},
        elector::ElectionSettings,
    };

    fn local(port: u16) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], port))
    }

    #[test]
    fn a_listeners_tls_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let Tls {
            cert,
            key,
            client_ca,
            ..
        } = Tls::of(
            "a chain".into(),
            "a key".into(),
            Some("an authority".into()),
        );
        assert_eq!(
            (cert, key, client_ca),
            (
                PathBuf::from("a chain"),
                PathBuf::from("a key"),
                Some(PathBuf::from("an authority"))
            )
        );
    }

    #[test]
    fn a_listener_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let served = || Tls::of("a chain".into(), "a key".into(), None);
        let Listener {
            name,
            addr,
            scopes,
            tls,
            ..
        } = Listener::of(
            "gateway".to_owned(),
            local(30100),
            vec![Scope::Gateway],
            Some(served()),
        );
        assert_eq!(
            (name.as_str(), addr, &scopes[..], tls),
            (
                "gateway",
                local(30100),
                &[Scope::Gateway][..],
                Some(served())
            )
        );
    }

    /// Hosts supply the controller ID, listeners and admin address. The rest have defaults.
    #[test]
    fn a_configuration_is_made_by_its_call_and_reads_the_crates_values_for_the_rest() {
        let listener = Listener::of(
            "gateway".to_owned(),
            local(30100),
            Scope::ALL.to_vec(),
            None,
        );
        let mut config = Config::of(
            "controller-0".to_owned(),
            vec![listener.clone()],
            local(30103),
        );
        config.decide_shards = 2;
        let Config {
            controller_id,
            listeners,
            admin,
            shutdown_settle,
            shutdown_grace,
            load_poll_interval,
            worker_overload,
            decide_shards,
            election,
            discovery,
            ..
        } = config;
        assert_eq!(
            (controller_id.as_str(), listeners, admin),
            ("controller-0", vec![listener], local(30103))
        );
        assert_eq!(
            (shutdown_settle, shutdown_grace, load_poll_interval),
            (
                Config::DEFAULT_SHUTDOWN_SETTLE,
                Config::DEFAULT_SHUTDOWN_GRACE,
                Config::DEFAULT_LOAD_POLL_INTERVAL
            )
        );
        assert_eq!(worker_overload, Config::DEFAULT_WORKER_OVERLOAD);
        assert_eq!(decide_shards, 2);
        assert_eq!(election, ElectionConfig::default());
        assert!(discovery.is_none());
    }

    /// The default election has one replica leading itself.
    #[test]
    fn an_elections_configuration_starts_from_its_default_and_takes_a_field_by_assignment() {
        let mut election = ElectionConfig::default();
        election.advertise = Some("replica-0:30100".to_owned());
        let ElectionConfig {
            lease,
            settings,
            advertise,
            ..
        } = election;
        assert_eq!(
            (lease, settings, advertise.as_deref()),
            (
                LeasePlace::Process,
                ElectionSettings::default(),
                Some("replica-0:30100")
            )
        );
    }
}

#[cfg(feature = "follower")]
mod a_keepers_start {
    use std::{
        net::{Ipv4Addr, SocketAddr},
        sync::Arc,
    };

    use smg_grand_central::{
        service::worker_follower::{
            ClientIdentity, LinkKeeper, PemFile, Tls, UnderController, WorkerFollowerSettings,
        },
        store::MemoryStore,
        worker_host::{Members, Objects},
    };
    use smg_worker::registry::WorkerRegistry;
    use tokio::net::TcpSocket;

    #[test]
    fn a_pem_file_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let PemFile { setting, path, .. } =
            PemFile::of("--controller-ca", "an authority".to_owned());
        assert_eq!(
            (setting, path.as_str()),
            ("--controller-ca", "an authority")
        );
    }

    #[test]
    fn a_gateways_identity_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let ClientIdentity { cert, key, .. } = ClientIdentity::of(
            PemFile::of("--controller-cert", "a chain".to_owned()),
            PemFile::of("--controller-key", "a key".to_owned()),
        );
        assert_eq!(
            (cert.path.as_str(), key.path.as_str()),
            ("a chain", "a key")
        );
    }

    #[test]
    fn a_keepers_tls_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let root = PemFile::of("--controller-ca", "an authority".to_owned());
        let own = ClientIdentity::of(
            PemFile::of("--controller-cert", "a chain".to_owned()),
            PemFile::of("--controller-key", "a key".to_owned()),
        );
        let Tls {
            ca_cert, identity, ..
        } = Tls::of(root, Some(own));
        let sent = identity.map(|own| own.cert.path);
        assert_eq!(ca_cert.path, "an authority");
        assert_eq!(sent.as_deref(), Some("a chain"));
    }

    #[test]
    fn a_keepers_settings_are_made_by_their_call_and_read_by_a_pattern_that_ends_open() {
        let WorkerFollowerSettings {
            address,
            tls,
            gateway_id,
            ..
        } = WorkerFollowerSettings::of(
            "controller:30100".to_owned(),
            Some(Tls::of(
                PemFile::of("--controller-ca", "an authority".to_owned()),
                None,
            )),
            "gateway-0".to_owned(),
        );
        assert_eq!(
            (address.as_str(), gateway_id.as_str()),
            ("controller:30100", "gateway-0")
        );
        assert_eq!(
            tls.map(|files| files.ca_cert.path).as_deref(),
            Some("an authority")
        );
    }

    #[tokio::test]
    async fn what_a_host_asks_through_is_taken_from_a_cell_and_read_by_a_pattern_that_ends_open() {
        // An address nobody listens at: the keeper's link has no session.
        let socket = TcpSocket::new_v4().unwrap();
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .unwrap();
        let address = socket.local_addr().unwrap().to_string();
        let settings = WorkerFollowerSettings::of(address, None, "gateway-0".to_owned());
        let objects = Arc::new(Objects::<Members>::new(Arc::new(WorkerRegistry::new())));
        let store = Arc::new(MemoryStore::new());
        let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
        let cell = keeper.under_controller(Arc::clone(&objects));
        let under = cell.get().expect("the cell holds what a request asks");
        let UnderController {
            link,
            objects: held,
            ..
        } = &*under;
        assert!(!link.stands() && Arc::ptr_eq(held, &objects));
    }
}

/// `Request::of` uses the default constraints.
#[test]
fn a_hosts_request_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
    let mut facts = RequestFacts::default();
    facts.model = "a model";
    let Request {
        id,
        facts: read,
        constraints,
        ..
    } = Request::of(b"an id", facts);
    assert_eq!((id, read.model), (&b"an id"[..], "a model"));
    assert!(constraints.excluded.is_empty() && constraints.places.is_none());
}

#[test]
fn demands_start_from_their_default_and_take_a_field_by_assignment() {
    let mut demands = Demands::default();
    assert!(demands.is_none());
    demands.vision = true;
    let Demands {
        vision, runtime, ..
    } = demands;
    assert_eq!((vision, runtime), (true, 0));
    assert!(!demands.is_none());
}

/// `HashSeeds::PLAIN` is for requests without a cache partition.
#[test]
fn hash_seeds_start_from_their_constant_and_take_a_field_by_assignment() {
    let mut seeds = HashSeeds::PLAIN;
    seeds.partition = 9;
    let HashSeeds {
        event, partition, ..
    } = seeds;
    assert_eq!((event, partition), (HashSeeds::PLAIN.event, 9));
}

#[cfg(feature = "in-process")]
mod lent {
    use std::sync::Arc;

    use smg_grand_central::engine::{
        CacheIndex, CacheIndexes, EncodeLists, EncoderFacts, HashSeeds, LentList, ListCell,
        Members, PairAdmission, PairLists, PartnerClasses, PlaceRequest, Prompt, PublishedList,
        WorkerData, WorkerLists,
    };
    use smg_worker::{
        identity::basic::Worker,
        load::state::TestFeed,
        registry::{Generation, WorkerRegistry},
    };

    /// No worker: a list's value is never asked in these cases.
    fn nobody() -> Arc<[Arc<dyn Worker>]> {
        Arc::from(Vec::new())
    }

    #[derive(Debug)]
    struct NoLimit;

    impl PairAdmission for NoLimit {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    #[derive(Debug)]
    struct Listed(Arc<[Arc<dyn Worker>]>);

    impl Generation for Listed {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    #[derive(Debug)]
    struct NoIndexes;

    impl CacheIndexes for NoIndexes {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
    }

    /// `LentList::of` supplies no worker facts.
    #[test]
    fn a_lent_list_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let (workers, cell) = (nobody(), ListCell::default());
        let LentList {
            workers: read,
            cell: beside,
            facts,
            ..
        } = LentList::of(&workers, &cell);
        assert!(std::ptr::eq(read, &workers) && std::ptr::eq(beside, &cell));
        assert!(facts.is_none());
    }

    /// `PairLists::of` opens both sides and adds no masks.
    #[test]
    fn a_pairs_lists_are_made_by_their_call_and_read_by_a_pattern_that_ends_open() {
        let (prefills, decodes) = (PublishedList::new(nobody()), PublishedList::new(nobody()));
        let classes = PartnerClasses::number(0, std::iter::empty());
        let PairLists {
            prefill,
            decode,
            classes: read,
            prefill_places,
            decode_places,
            prefill_stalled,
            prefill_held,
            decode_stalled,
            decode_held,
            ..
        } = PairLists::of(prefills.lent(), decodes.lent(), &classes, &NoLimit);
        assert!(std::ptr::eq(prefill.cell, prefills.lent().cell));
        assert!(std::ptr::eq(decode.cell, decodes.lent().cell));
        assert!(std::ptr::eq(read, &classes));
        assert!(prefill_places.is_none() && decode_places.is_none());
        let masked = [prefill_stalled, prefill_held, decode_stalled, decode_held];
        assert!(masked.iter().all(|places| places.is_empty()));
    }

    /// `EncodeLists::of` opens the encoders and adds no masks.
    #[test]
    fn an_encode_requests_lists_are_made_by_their_call_and_read_by_a_pattern_that_ends_open() {
        let (prefills, decodes) = (PublishedList::new(nobody()), PublishedList::new(nobody()));
        let encoders = PublishedList::new(nobody());
        let classes = PartnerClasses::number(0, std::iter::empty());
        let pair = PairLists::of(prefills.lent(), decodes.lent(), &classes, &NoLimit);
        let (of_encoders, prefill_classes) = ([EncoderFacts::default()], [3_u32]);
        let EncodeLists {
            pair: read_pair,
            encoders: read_encoders,
            encoders_places,
            encoders_stalled,
            encoders_held,
            facts,
            prefill_classes: read,
            prepared_input,
            ..
        } = EncodeLists::of(pair, encoders.lent(), &of_encoders, &prefill_classes);
        assert!(std::ptr::eq(read_pair.classes, &classes));
        assert!(std::ptr::eq(read_encoders.cell, encoders.lent().cell));
        assert!(encoders_places.is_none());
        assert!(encoders_stalled.is_empty() && encoders_held.is_empty());
        assert_eq!((facts.len(), read), (1, &prefill_classes[..]));
        assert!(prepared_input);
    }

    #[test]
    fn a_programs_data_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let registry: Arc<WorkerRegistry<Listed>> = Arc::new(WorkerRegistry::new());
        let handed: Arc<dyn Members> = Arc::clone(&registry) as Arc<dyn Members>;
        let mut channel = None;
        let _feed = TestFeed::attached_to(|lent| channel = lent);
        let indexes: Arc<dyn CacheIndexes> = Arc::new(NoIndexes);
        let WorkerData {
            registry: read,
            loads,
            cache_indexes,
            ..
        } = WorkerData::of(handed, channel, Some(indexes));
        assert!(loads.is_some() && cache_indexes.is_some());
        assert_eq!(Arc::strong_count(&registry), 2);
        drop(read);
        assert_eq!(Arc::strong_count(&registry), 1);
    }

    /// Only the model and lists are required at construction.
    #[test]
    fn a_callers_request_is_made_by_its_call_and_read_by_a_pattern_that_ends_open() {
        let mut request = PlaceRequest::of("a model", WorkerLists::None);
        request.streaming = true;
        let PlaceRequest {
            model,
            lists,
            streaming,
            attempt,
            ..
        } = request;
        assert_eq!((model, streaming, attempt), ("a model", true, 0));
        assert!(matches!(lists, WorkerLists::None));
    }

    #[test]
    fn a_prompt_starts_from_its_constant_and_takes_a_field_by_assignment() {
        let mut prompt = Prompt::NONE;
        prompt.text = Some("a prompt");
        let Prompt {
            tokens,
            text,
            seeds,
            entry,
            ..
        } = prompt;
        assert_eq!(
            (tokens, text, seeds),
            (None, Some("a prompt"), HashSeeds::PLAIN)
        );
        assert!(entry.is_none());
    }
}

#[cfg(feature = "protocol")]
#[test]
fn a_match_on_a_wire_enum_or_oneof_keeps_an_arm_for_the_rest() {
    use smg_grand_central::service::proto::{decide_answer::Answer, ApplyMode, Busy, DecideAnswer};

    let mode = |mode: ApplyMode| match mode {
        ApplyMode::Unspecified => "unspecified",
        ApplyMode::Enforce => "enforce",
        ApplyMode::Audit => "audit",
        ApplyMode::DryRun => "dry-run",
        _ => ANOTHER,
    };
    assert_eq!(mode(ApplyMode::Audit), "audit");

    let answer = |answer: &Answer| match answer {
        Answer::Decision(_) => "decision",
        Answer::Busy(_) => "busy",
        Answer::Credit(_) => "credit",
        _ => ANOTHER,
    };
    let mut frame = DecideAnswer::default();
    frame.term = 7;
    frame.answer = Some(Answer::Busy(Busy::default()));
    assert_eq!(frame.answer.as_ref().map(answer), Some("busy"));
    assert_eq!(frame.term, 7);
}
