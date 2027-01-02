use std::{
    future::{ready, Future},
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tokio::{runtime::Builder, time::timeout};
use tokio_stream::StreamExt as _;

use super::{apply_pushes, PushReader};
use crate::{
    document::{
        operator::{
            test_support::{padded, stock, with_line, LEAST_LOAD, RANDOM},
            Format, MAX_DOCUMENT_BYTES,
        },
        spec::{AppliedSpec, Digest},
    },
    engine::InProcess,
    service::{
        client::{tests::Peer, Link},
        proto::{controller_frame, gateway_frame, Hello, ModelHashing, SpecAck, SpecPush},
        protocol::{settings_digest, SpecState},
    },
    stages::StageRegistry,
    store::StaleGeneration,
};

mod lost;
mod redial;

const WAIT: Duration = Duration::from_secs(5);
const TERM: u64 = 4;
const RANDOM_JSON: &str = r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"filter":["healthy"],"pick":"random"}}}"#;
const NO_SUCH_PICKER: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: no-such-picker\n";

fn validated(document: &str, line: u64) -> AppliedSpec {
    let mut read = Format::Yaml
        .read(document.as_bytes())
        .expect("the fixture reads");
    read.generation = line;
    AppliedSpec::validate_in(&read, &stock(), &[]).expect("the stock stages hold it")
}

fn digest_of(document: &str) -> Option<Digest> {
    validated(document, 1).digest()
}

fn runs(engine: &InProcess) -> (u64, Option<Digest>) {
    let spec = engine.spec();
    (spec.generation(), spec.digest())
}

fn counted(engine: &InProcess) -> (u64, u64, u64) {
    let mut page = String::new();
    engine.render_series(&mut page);
    let read = |row: &str| {
        let shown = page
            .lines()
            .find_map(|line| line.strip_prefix(row)?.strip_prefix(' '));
        let shown = shown.unwrap_or_else(|| panic!("no row {row}: {page}"));
        shown.parse::<u64>().expect("a count")
    };
    (
        read("smg_policy_spec_generation"),
        read(r#"smg_policy_spec_apply_total{result="applied"}"#),
        read(r#"smg_policy_spec_apply_total{result="rejected"}"#),
    )
}

fn member(generation: u64, document: &[u8], format: &str) -> controller_frame::Frame {
    controller_frame::Frame::Spec(SpecPush {
        generation,
        document: document.to_vec(),
        format: format.to_owned(),
        ..SpecPush::default()
    })
}

fn push(peer: &Peer, generation: u64, document: &[u8], format: &str) {
    peer.controller(TERM, Some(member(generation, document, format)));
}

async fn answered(peer: &mut Peer, mut reading: impl Future<Output = ()> + Unpin) -> SpecAck {
    let next = async {
        tokio::select! {
            () = &mut reading => unreachable!("the reader of the pushes ended"),
            said = peer.reports.next() => said,
        }
    };
    let said = timeout(WAIT, next).await.expect("an answer in time");
    match said.and_then(|said| said.frame) {
        Some(gateway_frame::Frame::SpecAck(ack)) => ack,
        other => panic!("the session carried {other:?}, no answer to a push"),
    }
}

fn taken(generation: u64) -> SpecAck {
    SpecAck {
        generation,
        accepted: true,
        error: String::new(),
    }
}

fn refused(generation: u64, error: &str) -> SpecAck {
    SpecAck {
        generation,
        accepted: false,
        error: error.to_owned(),
    }
}

#[tokio::test]
async fn a_pushed_document_runs_under_the_engines_own_number_and_is_answered() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let (catalog, puts) = (stock(), AtomicUsize::new(0));
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        puts.fetch_add(1, Relaxed);
        engine.apply(spec)
    }));

    assert_eq!(counted(&engine), (1, 1, 0), "the start's document");
    push(&peer, 7, &with_line(RANDOM, 3), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    assert_eq!(runs(&engine), (2, digest_of(RANDOM)), "not 7, and not 3");
    assert_eq!(puts.load(Relaxed), 1);
    assert_eq!(counted(&engine), (2, 2, 0), "the engine's number, not 7");

    push(&peer, 1, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(1));
    push(&peer, 2, RANDOM_JSON.as_bytes(), "json");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(2));
    assert_eq!(runs(&engine), (2, digest_of(RANDOM)));
    assert_eq!(puts.load(Relaxed), 1, "nothing was applied again");
    assert_eq!(counted(&engine), (2, 2, 0), "neither result");

    push(&peer, 1, LEAST_LOAD.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(1));
    assert_eq!(runs(&engine), (3, digest_of(LEAST_LOAD)));
    assert_eq!(puts.load(Relaxed), 2);
    assert_eq!(counted(&engine), (3, 3, 0));
}

#[tokio::test]
async fn a_refused_push_is_answered_in_the_passs_own_words_and_the_document_stands() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let (catalog, puts) = (stock(), AtomicUsize::new(0));
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, _| {
        puts.fetch_add(1, Relaxed);
        Err(StaleGeneration {
            standing: 5,
            offered: 2,
        })
    }));

    push(&peer, 9, NO_SUCH_PICKER.as_bytes(), "yaml");
    let said = refused(9, "profile \"default\": unknown picker \"no-such-picker\"");
    assert_eq!(answered(&mut peer, &mut reading).await, said);

    let over = usize::try_from(MAX_DOCUMENT_BYTES).unwrap() + 1;
    push(&peer, 10, &padded(RANDOM, over), "yaml");
    let said = refused(10, "the document is 131073 bytes; at most 131072");
    assert_eq!(answered(&mut peer, &mut reading).await, said);

    push(&peer, 11, RANDOM.as_bytes(), "toml");
    let said = refused(11, "not read: the format \"toml\" is neither yaml nor json");
    assert_eq!(answered(&mut peer, &mut reading).await, said);
    assert_eq!(
        puts.load(Relaxed),
        0,
        "no refused document reached the host"
    );
    assert_eq!(counted(&engine), (1, 1, 3), "three refused by the pass");

    push(&peer, 12, RANDOM.as_bytes(), "yaml");
    let said = refused(
        12,
        "generation: generation 2 is not above the standing generation 5",
    );
    assert_eq!(answered(&mut peer, &mut reading).await, said);
    assert_eq!(puts.load(Relaxed), 1);
    assert_eq!(runs(&engine), (1, digest_of(LEAST_LOAD)));
    assert_eq!(counted(&engine), (1, 1, 3), "the host asked no apply");
}

async fn next_hello(peer: &mut Peer) -> Hello {
    drop(peer.redial(1));
    let hello = timeout(WAIT, peer.reports.next()).await.expect("a hello");
    let Some(gateway_frame::Frame::Hello(hello)) = hello.and_then(|said| said.frame) else {
        panic!("the first frame is a Hello");
    };
    hello
}

fn running(document: &str) -> Vec<u8> {
    settings_digest(
        SpecState::Running(digest_of(document)),
        &CircuitBreakerConfig::default(),
        &[],
    )
}

#[tokio::test]
async fn a_hello_after_a_refused_push_states_the_digest_of_the_document_that_stands() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = stock();
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.state_breaker_settings(CircuitBreakerConfig::default());
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));
    push(&peer, 7, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    push(&peer, 8, NO_SUCH_PICKER.as_bytes(), "yaml");
    assert!(!answered(&mut peer, &mut reading).await.accepted);

    let hello = next_hello(&mut peer).await;
    assert_eq!(hello.generation, 7);
    assert_eq!(hello.settings_digest, running(RANDOM));
}

#[tokio::test]
async fn a_hello_after_a_refused_first_push_states_the_document_the_host_runs() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = stock();
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.state_breaker_settings(CircuitBreakerConfig::default());
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));
    push(&peer, 7, NO_SUCH_PICKER.as_bytes(), "yaml");
    assert!(!answered(&mut peer, &mut reading).await.accepted);

    let hello = next_hello(&mut peer).await;
    assert_eq!(hello.generation, 0);
    assert_eq!(hello.settings_digest, running(LEAST_LOAD));
    let unapplied = settings_digest(SpecState::Unapplied, &CircuitBreakerConfig::default(), &[]);
    assert_ne!(hello.settings_digest, unapplied);
}

#[tokio::test]
async fn a_hello_states_a_document_the_host_applied_after_the_last_push() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = stock();
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.state_breaker_settings(CircuitBreakerConfig::default());
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));
    push(&peer, 7, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    engine
        .apply(validated(LEAST_LOAD, 9))
        .expect("a later document is put in force");

    let hello = next_hello(&mut peer).await;
    assert_eq!(hello.settings_digest, running(LEAST_LOAD));
}

#[tokio::test]
async fn a_hello_states_no_digest_until_the_breaker_settings_are_named() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = stock();
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));
    push(&peer, 7, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));

    assert!(next_hello(&mut peer).await.settings_digest.is_empty());
    link.state_breaker_settings(CircuitBreakerConfig::default());
    assert_eq!(next_hello(&mut peer).await.settings_digest, running(RANDOM));
}

#[tokio::test]
async fn a_push_the_hosts_judge_refuses_is_answered_in_the_judges_words() {
    use crate::{
        document::spec::{PolicySpec, SpecError},
        stages::StageRegistry,
    };

    let judge = |document: &PolicySpec| {
        let mut profiles = document.profiles.values();
        if profiles.any(|profile| profile.pick == "random".into()) {
            return Err(SpecError::BadField {
                path: "profiles.default.pick".to_owned(),
                value: "random".to_owned(),
                reason: "a picker this host runs",
            });
        }
        Ok(())
    };
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().judged_by(judge);
    let puts = AtomicUsize::new(0);
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        puts.fetch_add(1, Relaxed);
        engine.apply(spec)
    }));

    push(&peer, 4, RANDOM.as_bytes(), "yaml");
    let words = "profiles.default.pick = random is not a picker this host runs";
    assert_eq!(answered(&mut peer, &mut reading).await, refused(4, words));
    assert_eq!(puts.load(Relaxed), 0, "no apply was reached");
    assert_eq!(runs(&engine), (1, digest_of(LEAST_LOAD)));

    let round_robin = RANDOM.replace("pick: random", "pick: round-robin");
    push(&peer, 5, round_robin.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(5));
    assert_eq!((runs(&engine).0, puts.load(Relaxed)), (2, 1));
}

#[tokio::test]
async fn a_reader_that_starts_behind_a_push_reads_it_and_hands_the_document_on() {
    fn crosses_threads<T: Send>(_: &T) {}

    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = stock();
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut waiting = link.spec_pushes();
    push(&peer, 7, RANDOM.as_bytes(), "yaml");
    timeout(WAIT, waiting.next())
        .await
        .unwrap()
        .expect("a push");

    let mut handed = Vec::new();
    {
        let reading = apply_pushes(&link, &engine, &catalog, &[], |document, spec| {
            handed.push((document.generation, document.profiles.len()));
            engine.apply(spec)
        });
        crosses_threads(&reading);
        let mut reading = pin!(reading);
        assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    }
    assert_eq!(handed, [(2, 1)]);
    assert_eq!(runs(&engine), (2, digest_of(RANDOM)));
}

async fn pushed_under(catalog: Arc<StageRegistry>, text: &str) -> (SpecAck, usize, u64) {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let puts = AtomicUsize::new(0);
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        puts.fetch_add(1, Relaxed);
        engine.apply(spec)
    }));
    push(&peer, 3, text.as_bytes(), "yaml");
    let answer = answered(&mut peer, &mut reading).await;
    (answer, puts.load(Relaxed), runs(&engine).0)
}

#[tokio::test]
async fn a_host_that_does_not_key_by_binding_holds_a_pushed_spec_to_one_key() {
    use crate::{document::spec::SpecError, tests::logs::CapturedLogs};

    const RULED: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk]\n  \
        routing_key: {sources: [{header: x-talk}]}\n\
        profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
        sessions: {sticky: {issue_session_id: true}}\n\
        bindings:\n- match: {prompt_tokens: {min: 8}}\n  profile: default\n  \
        sessions: sticky\n- profile: default\n";
    const REFUSAL: &str = "bindings[1].sessions: a sessions key chosen by a fact of the request \
        is not in this build: it differs from that of bindings[0], which takes requests of the \
        same model";
    let one_key = format!("{RULED}  sessions: sticky\n");

    let logs = CapturedLogs::start();
    let warned = || {
        logs.text()
            .matches("a pushed policy spec is refused: the spec in force stays")
            .count()
    };

    let issuing = Arc::new(StageRegistry::builtin().issuing_session_ids());
    let read = Format::Yaml
        .read(RULED.as_bytes())
        .expect("the fixture reads");
    assert!(matches!(
        AppliedSpec::validate_in(&read, &issuing, &[]),
        Err(SpecError::NotAlikeInBuild { path, other: 0, .. }) if path == "bindings[1].sessions"
    ));

    let kept = (refused(3, REFUSAL), 0, 1);
    let ran = pushed_under(Arc::clone(&issuing), RULED).await;
    assert_eq!(ran, kept, "the document it ran stands");
    assert_eq!(warned(), 1, "one warning");

    let by_binding = Arc::new(
        StageRegistry::builtin()
            .issuing_session_ids()
            .keying_by_binding(),
    );
    assert_eq!(pushed_under(by_binding, RULED).await, (taken(3), 1, 2));
    assert_eq!(pushed_under(issuing, &one_key).await, (taken(3), 1, 2));
    assert_eq!(warned(), 1, "and no second one");
}

const AUTO: &str = "apiVersion: smg.policy/v1\n\
    profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
    admissions:\n  shared:\n    share: auto\n    rate_limits:\n    \
    - by: admission\n      requests_per_minute: 600\n\
    bindings:\n- profile: default\n  admission: shared\n";

/// The welcome tells a grace period, so the link's wait for a first count outlasts the case.
async fn awaits_under(catalog: Arc<StageRegistry>, text: &str) -> bool {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));
    push(&peer, 3, text.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(3));
    engine.awaits_hosts()
}

#[tokio::test]
async fn a_host_that_states_no_count_of_hosts_takes_a_pushed_share_of_auto_as_one_host() {
    let unwritten = AUTO.replace("    share: auto\n", "");
    assert_ne!(unwritten, AUTO, "the fixture writes the word");
    for text in [AUTO, unwritten.as_str()] {
        assert!(!awaits_under(stock(), text).await, "one host alone");
        let stating = Arc::new(StageRegistry::builtin().stating_hosts());
        assert!(awaits_under(stating, text).await, "ahead of a first count");
    }
}

#[tokio::test]
async fn a_hosts_own_document_pushed_to_it_follows_the_count_where_its_start_stood_alone() {
    let numbered = AUTO.replace("share: auto", "share: 0.5");
    assert_ne!(numbered, AUTO, "the fixture writes the word");
    let finding = Arc::new(StageRegistry::builtin().finding_share());
    let validated_in = |document: &str, catalog: &StageRegistry| {
        let mut read = Format::Yaml
            .read(document.as_bytes())
            .expect("the fixture reads");
        read.generation = 1;
        AppliedSpec::validate_in(&read, catalog, &[]).expect("the catalog holds it")
    };
    let shapes = [
        (AUTO, stock(), true, true, true),
        (AUTO, Arc::clone(&finding), true, true, true),
        (AUTO, stock(), false, false, false),
        (AUTO, Arc::clone(&finding), false, false, false),
        (numbered.as_str(), stock(), true, false, false),
        (numbered.as_str(), finding, true, true, false),
    ];
    for (text, start_catalog, stating, applied, awaits) in shapes {
        let engine = InProcess::new(validated_in(text, &start_catalog));
        assert!(!engine.awaits_hosts(), "the start awaits no count");
        let catalog = if stating {
            Arc::new(StageRegistry::builtin().stating_hosts())
        } else {
            stock()
        };
        let puts = AtomicUsize::new(0);
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
            puts.fetch_add(1, Relaxed);
            engine.apply(spec)
        }));
        let runs_under = (1 + u64::from(applied), digest_of(text));

        push(&peer, 5, text.as_bytes(), "yaml");
        assert_eq!(answered(&mut peer, &mut reading).await, taken(5));
        assert_eq!(runs(&engine), runs_under);
        assert_eq!(engine.awaits_hosts(), awaits, "it follows the count");

        push(&peer, 6, text.as_bytes(), "yaml");
        assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
        assert_eq!(runs(&engine), runs_under);
        assert_eq!(puts.load(Relaxed), usize::from(applied), "once at the most");
    }
}

fn hosts(engine: &InProcess) -> u64 {
    let mut page = String::new();
    engine.render_series(&mut page);
    let shown = page
        .lines()
        .find_map(|line| line.strip_prefix("smg_policy_hosts "));
    shown.map_or(0, |count| count.parse().expect("a count"))
}

async fn stated(engine: &InProcess, count: u64, mut reading: impl Future<Output = ()> + Unpin) {
    let shown = async {
        while hosts(engine) != count {
            tokio::select! {
                () = &mut reading => unreachable!("the reader of the pushes ended"),
                () = tokio::task::yield_now() => {}
            }
        }
    };
    timeout(WAIT, shown).await.expect("the count in time");
}

#[tokio::test]
async fn the_reader_states_the_controllers_count_of_gateways_to_the_engine() {
    use std::cell::Cell;

    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let (catalog, at_the_put) = (stock(), Cell::new(0));
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();

    peer.counting(TERM, 3, None);
    let read = async {
        while link.serving_bounds().borrow().0 != 3 {
            tokio::task::yield_now().await;
        }
    };
    timeout(WAIT, read).await.expect("the link reads the frame");
    assert_eq!(hosts(&engine), 0, "no reader stated it yet");
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        at_the_put.set(hosts(&engine));
        engine.apply(spec)
    }));
    stated(&engine, 3, &mut reading).await;

    peer.counting(TERM, 4, None);
    stated(&engine, 4, &mut reading).await;

    push(&peer, 7, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    assert_eq!((at_the_put.get(), hosts(&engine)), (4, 4));

    let pushed = member(8, LEAST_LOAD.as_bytes(), "yaml");
    peer.counting(TERM, 5, Some(pushed));
    assert_eq!(answered(&mut peer, &mut reading).await, taken(8));
    assert_eq!((at_the_put.get(), hosts(&engine)), (5, 5));
}

#[tokio::test]
async fn a_gateway_that_held_a_count_keeps_it_where_a_new_leader_states_none() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));

    push(&peer, 6, AUTO.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    assert!(engine.awaits_hosts(), "no frame stated a count yet");
    peer.counting(TERM, 3, None);
    stated(&engine, 3, &mut reading).await;
    assert!(engine.awaits_hosts(), "ahead of the engine's upkeep");
    engine.upkeep(Instant::now());
    assert!(!engine.awaits_hosts());

    let later = TERM + 1;
    peer.controller(later, None);
    let read = async {
        while link.term_floor() != later {
            tokio::task::yield_now().await;
        }
    };
    timeout(WAIT, read).await.expect("the link reads the term");
    drop(peer.redial(1));
    peer.read_hello().await;

    let slower = AUTO.replace("600", "300");
    peer.controller(later, Some(member(7, slower.as_bytes(), "yaml")));
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    assert_eq!(hosts(&engine), 3, "the count of the leader before");
    assert!(!engine.awaits_hosts(), "the document stands at it");

    peer.counting(later, 2, None);
    stated(&engine, 2, &mut reading).await;
}

#[tokio::test]
async fn a_gateway_under_a_controller_that_states_no_count_is_one_host_from_its_welcome() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let mut peer = Peer::older(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    assert_eq!(
        link.serving_bounds().borrow().0,
        1,
        "one host, at the welcome"
    );
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));

    peer.plain(TERM, Some(member(6, AUTO.as_bytes(), "yaml")));
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    assert_eq!(hosts(&engine), 1, "the reader stated one host");
    assert!(!engine.awaits_hosts(), "one host alone awaits nothing");
}

/// A case under a paused clock polls the reader once, behind the link's own word: a wait that polls
/// the reader in a loop holds the clock, so no timeout ends it.
async fn polled(reading: &mut (impl Future<Output = ()> + Unpin)) {
    tokio::select! {
        biased;
        () = reading => unreachable!("the reader of the pushes ended"),
        () = ready(()) => {}
    }
}

#[tokio::test(start_paused = true)]
async fn a_gateway_awaits_the_count_of_a_controller_that_holds_none_yet() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));

    push(&peer, 6, AUTO.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    assert!(engine.awaits_hosts(), "no frame stated a count");

    let mut counts = link.serving_bounds();
    tokio::time::sleep(Peer::grace() * 100).await;
    polled(&mut reading).await;
    assert_eq!(counts.borrow_and_update().0, 0, "the count is awaited");
    engine.upkeep(Instant::now());
    assert!(engine.awaits_hosts(), "and so it is by the engine");

    peer.counting(TERM, 3, None);
    let told = timeout(WAIT, counts.changed()).await;
    told.expect("the count in time").expect("the link stands");
    polled(&mut reading).await;
    assert_eq!(hosts(&engine), 3, "the reader states it at its next poll");
    engine.upkeep(Instant::now());
    assert!(!engine.awaits_hosts());
}

#[tokio::test(start_paused = true)]
async fn a_gateway_whose_controller_left_ahead_of_a_count_is_one_host_a_grace_period_later() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));

    push(&peer, 6, AUTO.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    assert!(engine.awaits_hosts(), "no frame stated a count");

    let mut counts = link.serving_bounds();
    peer.end_session().await;
    tokio::time::sleep(Peer::grace() - Duration::from_millis(1)).await;
    assert_eq!(counts.borrow_and_update().0, 0, "inside the grace period");
    let ended = timeout(WAIT, counts.changed()).await;
    ended
        .expect("the period's end in time")
        .expect("the link stands");
    assert_eq!(counts.borrow().0, 1, "one host alone");
    polled(&mut reading).await;
    assert_eq!(hosts(&engine), 1, "the reader states it at its next poll");
    engine.upkeep(Instant::now());
    assert!(!engine.awaits_hosts(), "one host alone awaits nothing");
}

#[test]
fn a_delayed_push_reader_leaves_the_replacement_links_hashing_and_count() {
    let runtime = Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("a single-blocking-thread runtime");
    runtime.block_on(async {
        let hashing = |block_size| {
            vec![ModelHashing {
                model: "model-a".to_owned(),
                block_size,
                ..ModelHashing::default()
            }]
        };
        let mut old_peer = Peer::hashing(1, hashing(256));
        old_peer.read_hello().await;
        let new_peer = Peer::hashing(1, hashing(64));
        old_peer.counting(TERM, 1, Some(member(7, &with_line(RANDOM, 3), "yaml")));
        new_peer.counting(TERM, 4, None);
        let mut seen = old_peer.link.spec_pushes();
        timeout(WAIT, seen.next())
            .await
            .expect("the push arrives in time")
            .expect("the link holds the push");
        let mut new_counts = new_peer.link.serving_bounds();
        timeout(WAIT, async {
            while new_counts.borrow_and_update().0 != 4 {
                new_counts.changed().await.expect("the new link stands");
            }
        })
        .await
        .expect("the new link reads its gateway count");
        assert_eq!(old_peer.link.serving_bounds().borrow().0, 1);

        let engine: &'static InProcess =
            Box::leak(Box::new(InProcess::new(validated(LEAST_LOAD, 1))));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let blocker = tokio::task::spawn_blocking(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
        entered_rx
            .recv_timeout(WAIT)
            .expect("blocker occupies the blocking thread");

        let old_puts = Arc::new(AtomicUsize::new(0));
        let puts_in_old = Arc::clone(&old_puts);
        let old_reader = PushReader::start(
            old_peer.link.clone(),
            engine,
            StageRegistry::builtin(),
            Vec::new(),
            move |_, _| {
                puts_in_old.fetch_add(1, Relaxed);
                Ok(())
            },
        );
        let old_checks = HostsCheckObserver::watch(engine, old_reader._writer.generation);
        assert_eq!(engine.affinity().block_size("model-a"), Some(256));
        drop(old_reader);

        let new_reader = PushReader::start(
            new_peer.link.clone(),
            engine,
            StageRegistry::builtin(),
            Vec::new(),
            |_, spec| engine.apply(spec),
        );
        assert_eq!(engine.affinity().block_size("model-a"), Some(64));

        // Release the blocking thread without yielding so the retired reader runs its first poll
        // before the supervisor signals shutdown.
        let _ = release_tx.send(());
        assert!(
            !old_checks.recv("the delayed retired reader reached its entry generation check"),
            "the delayed retired reader must be rejected at entry"
        );
        assert!(
            !old_checks.recv("the delayed retired reader reached its push generation check"),
            "the delayed retired reader must be rejected before applying its stale push"
        );
        assert_eq!(
            engine.affinity().block_size("model-a"),
            Some(64),
            "a delayed retired push reader must not rebind affinity to the old link"
        );
        assert_eq!(
            hosts(engine),
            0,
            "a delayed retired push reader must not write its gateway count after replacement"
        );
        assert_eq!(
            old_puts.load(Relaxed),
            0,
            "a delayed retired push reader must not apply its stale push after replacement"
        );

        blocker.await.expect("blocker exits");
        let _ = timeout(WAIT, async {
            while hosts(engine) != 4 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert_eq!(
            hosts(engine),
            4,
            "a replacement push reader must restore its gateway count after a retired reader runs"
        );
        assert_eq!(
            old_puts.load(Relaxed),
            0,
            "a delayed retired push reader must not apply a push during shutdown"
        );
        assert!(
            timeout(Duration::from_millis(20), old_peer.reports.next())
                .await
                .is_err(),
            "a delayed retired push reader must not acknowledge a skipped push"
        );
        new_reader.stop().await;
    });
}

type HostsObserver = ((usize, Option<u64>), mpsc::Sender<bool>);

static HOSTS_OBSERVERS: parking_lot::Mutex<Vec<HostsObserver>> =
    parking_lot::Mutex::new(Vec::new());

pub(super) fn observe_hosts_check(engine: &InProcess, reader_generation: u64, active: bool) {
    let engine_id = std::ptr::from_ref(engine) as usize;
    let observers = HOSTS_OBSERVERS.lock();
    for ((observed_engine, observed_gen), tx) in observers.iter() {
        if *observed_engine == engine_id
            && observed_gen.is_none_or(|generation| generation == reader_generation)
        {
            let _ = tx.send(active);
        }
    }
}

struct HostsCheckObserver {
    key: (usize, Option<u64>),
    rx: mpsc::Receiver<bool>,
}

impl HostsCheckObserver {
    fn watch(engine: &InProcess, reader_generation: u64) -> Self {
        Self::register((std::ptr::from_ref(engine) as usize, Some(reader_generation)))
    }

    fn watch_engine(engine: &InProcess) -> Self {
        Self::register((std::ptr::from_ref(engine) as usize, None))
    }

    fn register(key: (usize, Option<u64>)) -> Self {
        let (tx, rx) = mpsc::channel();
        HOSTS_OBSERVERS.lock().push((key, tx));
        Self { key, rx }
    }

    fn recv(&self, message: &str) -> bool {
        self.rx.recv_timeout(WAIT).expect(message)
    }
}

impl Drop for HostsCheckObserver {
    fn drop(&mut self) {
        HOSTS_OBSERVERS.lock().retain(|(key, _)| *key != self.key);
    }
}

async fn wait_count(link: &Link, wanted: u32) {
    let mut counts = link.serving_bounds();
    timeout(WAIT, async {
        while counts.borrow_and_update().0 != wanted {
            counts.changed().await.expect("the link stands");
        }
    })
    .await
    .expect("the link reads its gateway count");
}

async fn recv_frame_without_yielding(peer: &mut Peer) -> Option<gateway_frame::Frame> {
    let deadline = Instant::now() + WAIT;
    loop {
        tokio::select! {
            biased;
            said = peer.reports.next() => return said.and_then(|said| said.frame),
            () = ready(()) => {
                assert!(Instant::now() < deadline, "the in-hand push is acknowledged");
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

#[test]
fn a_retired_push_reader_on_another_thread_does_not_overwrite_the_replacement_count() {
    let runtime = Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(2)
        .build()
        .expect("a two-blocking-thread runtime");
    runtime.block_on(async {
        let mut old_peer = Peer::patient(1);
        old_peer.read_hello().await;
        let new_peer = Peer::patient(1);
        old_peer.counting(TERM, 1, Some(member(7, RANDOM.as_bytes(), "yaml")));
        new_peer.counting(TERM, 4, None);

        let mut old_seen = old_peer.link.spec_pushes();
        timeout(WAIT, old_seen.next())
            .await
            .expect("the first old push arrives in time")
            .expect("the old link holds the first push");
        wait_count(&old_peer.link, 1).await;
        wait_count(&new_peer.link, 4).await;

        let engine: &'static InProcess =
            Box::leak(Box::new(InProcess::new(validated(LEAST_LOAD, 1))));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (second_tx, second_rx) = mpsc::channel();
        let mut calls = 0usize;
        let old_reader = PushReader::start(
            old_peer.link.clone(),
            engine,
            StageRegistry::builtin(),
            Vec::new(),
            move |_, spec| {
                calls += 1;
                if calls == 1 {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv();
                } else {
                    let _ = second_tx.send(());
                }
                engine.apply(spec)
            },
        );
        entered_rx
            .recv_timeout(WAIT)
            .expect("the old reader paused inside its first push");
        assert_eq!(hosts(engine), 1, "the old reader stated its initial count");
        let old_checks = HostsCheckObserver::watch(engine, old_reader._writer.generation);

        let round_robin = RANDOM.replace("pick: random", "pick: round-robin");
        old_peer.counting(TERM, 2, Some(member(8, round_robin.as_bytes(), "yaml")));
        wait_count(&old_peer.link, 2).await;
        timeout(WAIT, old_seen.next())
            .await
            .expect("the second old push arrives in time")
            .expect("the old link holds the second push");

        // Avoid yielding so the retired reader polls past shutdown after the replacement marks 4 seen.
        drop(old_reader);
        let new_reader = PushReader::start(
            new_peer.link.clone(),
            engine,
            StageRegistry::builtin(),
            Vec::new(),
            |_, spec| engine.apply(spec),
        );

        let deadline = Instant::now() + WAIT;
        while hosts(engine) != 4 {
            assert!(
                Instant::now() < deadline,
                "the replacement reader published its gateway count on the second thread"
            );
            thread::sleep(Duration::from_millis(1));
        }

        let _ = release_tx.send(());
        assert_eq!(
            recv_frame_without_yielding(&mut old_peer).await,
            Some(gateway_frame::Frame::SpecAck(taken(7)))
        );
        assert!(
            !old_checks.recv("the retired reader reached its generation check for the queued push"),
            "the retired reader must reject the queued stale push"
        );
        assert!(
            second_rx.try_recv().is_err(),
            "a retired push reader must not apply a queued stale push on its blocking thread"
        );
        assert_eq!(
            hosts(engine),
            4,
            "a retired push reader must not overwrite the replacement reader's gateway count"
        );
        assert_eq!(
            runs(engine),
            (2, digest_of(RANDOM)),
            "only the push admitted before retirement may be in force"
        );

        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(
            second_rx.try_recv().is_err(),
            "a retired push reader must not apply a queued stale push during shutdown"
        );
        assert_eq!(
            hosts(engine),
            4,
            "the replacement reader's gateway count must stand without another push"
        );
        assert!(
            timeout(Duration::from_millis(20), old_peer.reports.next())
                .await
                .is_err(),
            "a retired push reader must not acknowledge a skipped stale push"
        );

        new_peer.counting(TERM, 6, None);
        let _ = timeout(WAIT, async {
            while hosts(engine) != 6 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert_eq!(
            hosts(engine),
            6,
            "the replacement reader must keep publishing later gateway counts"
        );
        new_reader.stop().await;
    });
}

#[tokio::test]
async fn a_superseded_push_reader_ignores_count_changes_and_dropping_it_keeps_the_replacement_active(
) {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let mut old_peer = Peer::patient(1);
    old_peer.read_hello().await;
    let new_peer = Peer::patient(1);
    let old_link = old_peer.link.clone();
    let new_link = new_peer.link.clone();

    old_peer.counting(TERM, 1, None);
    new_peer.counting(TERM, 4, None);
    wait_count(&old_link, 1).await;
    wait_count(&new_link, 4).await;

    let mut old_reading = Box::pin(apply_pushes(
        &old_link,
        &engine,
        &catalog,
        &[],
        |_, spec| engine.apply(spec),
    ));
    polled(&mut old_reading).await;
    assert_eq!(hosts(&engine), 1);

    let mut new_reading = pin!(apply_pushes(
        &new_link,
        &engine,
        &catalog,
        &[],
        |_, spec| { engine.apply(spec) }
    ));
    polled(&mut new_reading).await;
    assert_eq!(hosts(&engine), 4);

    let stale_checks = HostsCheckObserver::watch_engine(&engine);
    old_peer.counting(TERM, 2, None);
    wait_count(&old_link, 2).await;
    polled(&mut old_reading).await;
    assert!(
        !stale_checks.recv("the superseded reader reached its count-only generation check"),
        "a superseded reader must reject a count-only update"
    );
    assert_eq!(
        hosts(&engine),
        4,
        "a superseded reader must not overwrite the gateway count on a count-only update"
    );

    let mut old_seen = old_link.spec_pushes();
    old_peer.counting(TERM, 3, Some(member(7, AUTO.as_bytes(), "yaml")));
    wait_count(&old_link, 3).await;
    timeout(WAIT, old_seen.next())
        .await
        .expect("the stale push arrives in time")
        .expect("the old link holds the stale push");
    polled(&mut old_reading).await;
    assert!(
        !stale_checks.recv("the superseded reader reached its push generation check"),
        "a superseded reader must reject a stale push"
    );
    drop(stale_checks);
    assert_eq!(
        hosts(&engine),
        4,
        "a superseded reader must not overwrite the gateway count on a stale push"
    );
    assert_eq!(
        runs(&engine),
        (1, digest_of(LEAST_LOAD)),
        "a superseded reader must not apply a stale push"
    );
    assert!(!engine.awaits_hosts());
    assert!(
        timeout(Duration::from_millis(20), old_peer.reports.next())
            .await
            .is_err(),
        "a superseded reader must not acknowledge a skipped push"
    );

    drop(old_reading);
    new_peer.counting(TERM, 5, None);
    stated(&engine, 5, &mut new_reading).await;
}

#[test]
fn a_stopped_push_reader_without_replacement_skips_stale_push_and_its_count() {
    let runtime = Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("a single-blocking-thread runtime");
    runtime.block_on(async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        push(&peer, 7, RANDOM.as_bytes(), "yaml");

        let mut seen = peer.link.spec_pushes();
        timeout(WAIT, seen.next())
            .await
            .expect("the first push arrives in time")
            .expect("the link holds the first push");

        let engine: &'static InProcess =
            Box::leak(Box::new(InProcess::new(validated(LEAST_LOAD, 1))));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let stale_puts = Arc::new(AtomicUsize::new(0));
        let puts_in_reader = Arc::clone(&stale_puts);
        let mut calls = 0usize;
        let reader = PushReader::start(
            peer.link.clone(),
            engine,
            StageRegistry::builtin(),
            Vec::new(),
            move |_, spec| {
                calls += 1;
                if calls == 1 {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv();
                } else {
                    puts_in_reader.fetch_add(1, Relaxed);
                }
                engine.apply(spec)
            },
        );
        entered_rx
            .recv_timeout(WAIT)
            .expect("an active reader still admits a valid push with no gateway count");
        assert_eq!(hosts(engine), 0, "the first push carried no gateway count");
        let checks = HostsCheckObserver::watch(engine, reader._writer.generation);

        peer.counting(TERM, 2, Some(member(8, AUTO.as_bytes(), "yaml")));
        wait_count(&peer.link, 2).await;
        timeout(WAIT, seen.next())
            .await
            .expect("the second push arrives in time")
            .expect("the link holds the second push");

        let mut stopping = pin!(reader.stop());
        polled(&mut stopping).await;

        let _ = release_tx.send(());
        assert_eq!(
            recv_frame_without_yielding(&mut peer).await,
            Some(gateway_frame::Frame::SpecAck(taken(7)))
        );
        assert!(
            !checks.recv("the stopped reader reached its generation check for the queued push"),
            "the stopped reader must reject the queued stale push"
        );

        timeout(WAIT, stopping).await.expect("stop completes");
        assert_eq!(
            stale_puts.load(Relaxed),
            0,
            "a stopped push reader without a replacement must not apply a stale push"
        );
        assert_eq!(
            runs(engine),
            (2, digest_of(RANDOM)),
            "only the push admitted before stop may be in force"
        );
        assert_eq!(
            hosts(engine),
            0,
            "a stopped push reader must not store its stale gateway count"
        );
        assert!(
            !engine.awaits_hosts(),
            "a stopped push reader must not install share: auto without its gateway count"
        );
        assert!(
            timeout(Duration::from_millis(20), peer.reports.next())
                .await
                .is_err(),
            "a stopped push reader must not acknowledge a skipped stale push"
        );
    });
}

#[tokio::test]
async fn concurrent_bind_engine_keeps_hashing_and_count_ownership_on_the_same_link() {
    use std::sync::{
        atomic::{
            AtomicU64,
            Ordering::{Acquire, Release},
        },
        Barrier,
    };

    let hashing = |block_size| {
        vec![ModelHashing {
            model: "model-a".to_owned(),
            block_size,
            ..ModelHashing::default()
        }]
    };
    let peer_a = Peer::hashing(1, hashing(256));
    let peer_b = Peer::hashing(1, hashing(64));
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let rounds = 4_000;
    let go = Barrier::new(2);
    let bound = Barrier::new(2);
    let checked = Barrier::new(2);
    let gen_a = AtomicU64::new(0);
    let gen_b = AtomicU64::new(0);
    let mut mismatch = None;
    let mut final_ownership = None;

    thread::scope(|scope| {
        let link_a = &peer_a.link;
        let link_b = &peer_b.link;
        let engine = &engine;
        let (go, bound, checked) = (&go, &bound, &checked);
        let (gen_a, gen_b) = (&gen_a, &gen_b);

        scope.spawn(move || {
            for _ in 0..rounds {
                go.wait();
                let writer = super::bind_engine(link_b, engine);
                gen_b.store(writer.generation, Release);
                bound.wait();
                checked.wait();
                drop(writer);
            }
        });

        for round in 0..rounds {
            go.wait();
            let writer = super::bind_engine(link_a, engine);
            gen_a.store(writer.generation, Release);
            bound.wait();
            let (ga, gb) = (gen_a.load(Acquire), gen_b.load(Acquire));
            let expected = if ga > gb { 256 } else { 64 };
            let actual = engine.affinity().block_size("model-a");
            if mismatch.is_none() && (ga == gb || actual != Some(expected)) {
                mismatch = Some((round, ga, gb, actual, expected));
            }
            if round + 1 == rounds {
                let (winner, loser, winner_hosts, loser_hosts) = if ga > gb {
                    (ga, gb, 11, 22)
                } else {
                    (gb, ga, 22, 11)
                };
                let winner_ok = super::state_hosts(engine, winner, winner_hosts);
                let loser_ok = super::state_hosts(engine, loser, loser_hosts);
                final_ownership =
                    Some((winner_ok, loser_ok, hosts(engine), u64::from(winner_hosts)));
            }
            checked.wait();
            drop(writer);
        }
    });

    assert_eq!(
        mismatch, None,
        "hashing cell and gateway-count writer generation must belong to the same link"
    );
    let (winner_ok, loser_ok, stated_hosts, expected_hosts) =
        final_ownership.expect("final round checked ownership");
    assert!(winner_ok, "the active writer generation must be accepted");
    assert!(
        !loser_ok,
        "the superseded writer generation must be rejected"
    );
    assert_eq!(stated_hosts, expected_hosts);
}
