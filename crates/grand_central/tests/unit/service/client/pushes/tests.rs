use std::{
    future::{ready, Future},
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tokio::time::timeout;
use tokio_stream::StreamExt as _;

use super::apply_pushes;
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
        client::tests::Peer,
        proto::{controller_frame, gateway_frame, Hello, SpecAck, SpecPush},
        protocol::{settings_digest, SpecState},
    },
    stages::StageRegistry,
    store::StaleGeneration,
};

mod lost;
mod redial;

const WAIT: Duration = Duration::from_secs(5);
/// A term at the floor of a peer's session.
const TERM: u64 = 4;
/// `RANDOM` as JSON writes it.
const RANDOM_JSON: &str = r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"filter":["healthy"],"pick":"random"}}}"#;
/// A document the stock stages refuse.
const NO_SUCH_PICKER: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: no-such-picker\n";

/// `document` as the stock stages validate it under the number `line`.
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

/// The number and the digest of the document `engine` runs.
fn runs(engine: &InProcess) -> (u64, Option<Digest>) {
    let spec = engine.spec();
    (spec.generation(), spec.digest())
}

/// What `engine`'s page shows of its spec: the generation it runs, the
/// documents it put in force and the documents refused.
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

/// A push of `document` under `generation`, as the member of a frame.
fn member(generation: u64, document: &[u8], format: &str) -> controller_frame::Frame {
    controller_frame::Frame::Spec(SpecPush {
        generation,
        document: document.to_vec(),
        format: format.to_owned(),
        ..SpecPush::default()
    })
}

/// The controller pushes `document` under `generation` on `peer`'s session.
fn push(peer: &Peer, generation: u64, document: &[u8], format: &str) {
    peer.controller(TERM, Some(member(generation, document, format)));
}

/// The session's next frame, which is the reader's answer, read while
/// `reading` is polled: the reader never ends.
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

/// A pushed document runs under the engine's next number, whatever its
/// bytes write and whatever number the controller pushed it under. The
/// document the engine runs already is taken and not applied again, in
/// either form and under any number. A document that differs is put in
/// force under a number the controller used before. The engine's page
/// follows: its gauge reads the engine's own number, each document put in
/// force counts one applied, and the standing document pushed again
/// counts as neither result.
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

    // The controller starts again: its number is 1, its document the same.
    push(&peer, 1, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(1));
    push(&peer, 2, RANDOM_JSON.as_bytes(), "json");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(2));
    assert_eq!(runs(&engine), (2, digest_of(RANDOM)));
    assert_eq!(puts.load(Relaxed), 1, "nothing was applied again");
    assert_eq!(counted(&engine), (2, 2, 0), "neither result");

    // Another document under a number the controller used before.
    push(&peer, 1, LEAST_LOAD.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(1));
    assert_eq!(runs(&engine), (3, digest_of(LEAST_LOAD)));
    assert_eq!(puts.load(Relaxed), 2);
    assert_eq!(counted(&engine), (3, 3, 0));
}

/// A push the document's pass refuses is answered refused in the pass's
/// own words, and the document before stands: one the stages refuse, one
/// over the size bound, and one in a form that is neither name. A refusal
/// of the host's own apply is answered the same way. The engine counts
/// each push its pass refuses as one document refused. A refusal of the
/// host's own is the engine's apply as a rule, which counts its own: this
/// case's host refuses with no apply, so the engine counts nothing for it.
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

    // A document the pass takes, which the host's own apply refuses.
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

/// The hello the link states on its next session.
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

/// A host that refused its first push runs its own document, so its hello states that document
/// and never matches a controller's digest for a peer that has applied nothing.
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

/// A document the host puts in force itself after a push is the one its next hello states.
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

/// A link whose host never named its breaker settings states no digest, engine or not.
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

/// A host's judge on the catalog a push is validated over
/// ([`StageRegistry::judged_by`](crate::stages::StageRegistry::judged_by))
/// is asked ahead of the validator. A pushed document the judge refuses
/// is answered refused in the judge's words: the controller is sent the
/// host's own reason. Nothing reaches the host's apply, and the document
/// the engine runs stays. A document the judge takes is put in force.
#[tokio::test]
async fn a_push_the_hosts_judge_refuses_is_answered_in_the_judges_words() {
    use crate::{
        document::spec::{PolicySpec, SpecError},
        stages::StageRegistry,
    };

    // A host that runs no picker at random.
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

/// A reader that starts behind a push reads that push first: a host
/// spawns its reader behind its link's first session. The host is handed
/// the document by value, under the engine's number, and the reader's
/// future crosses threads where the host's own call does.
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

/// One host under `catalog` whose controller pushes `text` under the
/// number 3: the answer its reader gives the push, how often its apply
/// ran, and the number its engine runs behind the answer.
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

/// A document that states a sessions rule beside a match on a fact of the
/// request, on one of the two bindings a model's requests can take, as a
/// controller that takes one pushes it. A host whose catalog does not say
/// that it keys a request by the request's own binding refuses the push:
/// by the later binding's rule, in the validator's words, which name the
/// earlier binding, with one warning, and the
/// document it ran stands. Such a host may read a key's sources by the
/// model, and would read none there. A host that says the word puts the
/// document in force. With the rule on both bindings the two name one key,
/// and the host that says no word puts that document in force too.
#[tokio::test]
async fn a_host_that_does_not_key_by_binding_holds_a_pushed_spec_to_one_key() {
    use crate::{document::spec::SpecError, tests::logs::CapturedLogs};

    const RULED: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk]\n\
        profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
        sessions: {sticky: {sticky_header: x-talk}}\n\
        bindings:\n- match: {prompt_tokens: {min: 8}}\n  profile: default\n  \
        sessions: sticky\n- profile: default\n";
    const REFUSAL: &str = "bindings[1].sessions: a sessions key chosen by a fact of the request \
        is not in this build: it differs from that of bindings[0], which takes requests of the \
        same model";
    let one_key = format!("{RULED}  sessions: sticky\n");

    // The lines this thread logs: each reader below is polled on it.
    let logs = CapturedLogs::start();
    let warned = || {
        logs.text()
            .matches("a pushed policy spec is refused: the spec in force stays")
            .count()
    };

    // The refusal is the validator's, as not in this build: it names the
    // later binding's rule, and the place of the earlier binding.
    let read = Format::Yaml
        .read(RULED.as_bytes())
        .expect("the fixture reads");
    assert!(matches!(
        AppliedSpec::validate_in(&read, &stock(), &[]),
        Err(SpecError::NotAlikeInBuild { path, other: 0, .. }) if path == "bindings[1].sessions"
    ));

    let kept = (refused(3, REFUSAL), 0, 1);
    let ran = pushed_under(stock(), RULED).await;
    assert_eq!(ran, kept, "the document it ran stands");
    assert_eq!(warned(), 1, "one warning");

    let by_binding = Arc::new(StageRegistry::builtin().keying_by_binding());
    assert_eq!(pushed_under(by_binding, RULED).await, (taken(3), 1, 2));
    // The rule on both bindings: one key, under a host that says no word.
    assert_eq!(pushed_under(stock(), &one_key).await, (taken(3), 1, 2));
    assert_eq!(warned(), 1, "and no second one");
}

/// A document whose admission writes `share: auto` and takes requests, as
/// a controller that takes one pushes it.
const AUTO: &str = "apiVersion: smg.policy/v1\n\
    profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
    admissions:\n  shared:\n    share: auto\n    rate_limits:\n    \
    - by: admission\n      requests_per_minute: 600\n\
    bindings:\n- profile: default\n  admission: shared\n";

/// One host under `catalog` whose controller pushes `text` under the
/// number 3 and states no count: whether its engine awaits a count of
/// hosts behind the push that it took. The controller's welcome tells a
/// grace period, so the link's wait for a first count outlasts the case.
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

/// A host whose catalog does not say that it states a count of hosts takes
/// a pushed [`AUTO`] as one host alone: its engine awaits no count. A host
/// that says the word takes the push too, and its engine awaits the first
/// count. A document that leaves `share` out reads the same under each:
/// `auto` is the value of an admission that writes none.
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

/// A host that started under its controller's own document, pushed to it
/// twice, in three shapes. Under [`AUTO`] the start read `auto` as one host
/// alone, over stages that state no count of hosts. Under a reader whose
/// stages state the count, that document's first push is put in force,
/// under the engine's next number: its `auto` follows the count from
/// there, and the engine awaits a first one. Under a reader whose stages
/// state no count the first push is no change: the host is one host alone
/// still. A document whose admission writes a number has no `auto`, and
/// its first push is no change under either reader. In every shape the
/// second push is the document that the engine runs, and nothing is
/// applied.
#[tokio::test]
async fn a_hosts_own_document_pushed_to_it_follows_the_count_where_its_start_stood_alone() {
    let numbered = AUTO.replace("share: auto", "share: 0.5");
    assert_ne!(numbered, AUTO, "the fixture writes the word");
    // The document, whether the reader's stages state the count, and
    // whether the first push is put in force.
    let shapes = [
        (AUTO, true, true),
        (AUTO, false, false),
        (numbered.as_str(), true, false),
    ];
    for (text, stating, applied) in shapes {
        let engine = InProcess::new(validated(text, 1));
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
        assert_eq!(engine.awaits_hosts(), applied, "it follows the count");

        push(&peer, 6, text.as_bytes(), "yaml");
        assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
        assert_eq!(runs(&engine), runs_under);
        assert_eq!(puts.load(Relaxed), usize::from(applied), "once at the most");
    }
}

/// The count of hosts that `engine`'s page shows as stated to it, and 0
/// where it shows none.
fn hosts(engine: &InProcess) -> u64 {
    let mut page = String::new();
    engine.render_series(&mut page);
    let shown = page
        .lines()
        .find_map(|line| line.strip_prefix("smg_policy_hosts "));
    shown.map_or(0, |count| count.parse().expect("a count"))
}

/// Polls `reading` until `engine`'s page shows `count` hosts: the reader
/// never ends.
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

/// The reader states the controller's count of gateways to the engine as
/// its count of hosts. At its start it states the count that the link read
/// ahead of it. Behind that it states each count that a frame tells: in a
/// frame with no member, and beside a push, whose document is put in force
/// under it. A frame that states none states nothing to the engine: the
/// count before stands.
#[tokio::test]
async fn the_reader_states_the_controllers_count_of_gateways_to_the_engine() {
    use std::cell::Cell;

    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let (catalog, at_the_put) = (stock(), Cell::new(0));
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();

    // A count that the link reads ahead of the reader's start.
    peer.counting(TERM, 3, None);
    let read = async {
        while *link.gateways().borrow() != 3 {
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

    // A frame with no member tells the next one.
    peer.counting(TERM, 4, None);
    stated(&engine, 4, &mut reading).await;

    // A push that states none: the count before stands at its put.
    push(&peer, 7, RANDOM.as_bytes(), "yaml");
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    assert_eq!((at_the_put.get(), hosts(&engine)), (4, 4));

    // A push that states a count: its document is put under that count.
    let pushed = member(8, LEAST_LOAD.as_bytes(), "yaml");
    peer.counting(TERM, 5, Some(pushed));
    assert_eq!(answered(&mut peer, &mut reading).await, taken(8));
    assert_eq!((at_the_put.get(), hosts(&engine)), (5, 5));
}

/// A gateway that held a count keeps it where a new leader states none.
/// The gateway comes fresh: it takes a pushed `share: auto` with no count
/// and awaits one, until the engine's upkeep behind the first. Then the
/// link's next session stands under a later term, and neither its welcome
/// nor its push states a count, as a leader's frames state none for one
/// grace period behind its take. The document that it pushes stands at the
/// count that the leader before told, from its start: the engine awaits
/// nothing. The new leader's first count takes the place of that one.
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

    // A later term: the link's next session stands under it.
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

    // Its welcome stated no count, and its push states none.
    let slower = AUTO.replace("600", "300");
    peer.controller(later, Some(member(7, slower.as_bytes(), "yaml")));
    assert_eq!(answered(&mut peer, &mut reading).await, taken(7));
    assert_eq!(hosts(&engine), 3, "the count of the leader before");
    assert!(!engine.awaits_hosts(), "the document stands at it");

    peer.counting(later, 2, None);
    stated(&engine, 2, &mut reading).await;
}

/// A gateway under a controller of a build before the field: no frame of
/// it states a count, its welcome's among them. The link reads one host
/// off that welcome, and the reader states it at its start. So the engine
/// takes a pushed [`AUTO`] as one host alone and awaits nothing, from the
/// document's first request. In the other direction a gateway of a build
/// before the field reads past it
/// (`a_frame_states_a_count_of_gateways_and_an_older_peer_reads_past_it`).
#[tokio::test]
async fn a_gateway_under_a_controller_that_states_no_count_is_one_host_from_its_welcome() {
    let engine = InProcess::new(validated(LEAST_LOAD, 1));
    let catalog = StageRegistry::builtin().stating_hosts();
    let mut peer = Peer::older(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    assert_eq!(*link.gateways().borrow(), 1, "one host, at the welcome");
    let mut reading = pin!(apply_pushes(&link, &engine, &catalog, &[], |_, spec| {
        engine.apply(spec)
    }));

    peer.plain(TERM, Some(member(6, AUTO.as_bytes(), "yaml")));
    assert_eq!(answered(&mut peer, &mut reading).await, taken(6));
    assert_eq!(hosts(&engine), 1, "the reader stated one host");
    assert!(!engine.awaits_hosts(), "one host alone awaits nothing");
}

/// One poll of `reading`, the reader of the pushes, which never ends. A
/// case under a paused clock reads the link's own word first and polls the
/// reader once behind it: a wait that polls the reader in a loop holds the
/// clock, so no timeout would end it.
async fn polled(reading: &mut (impl Future<Output = ()> + Unpin)) {
    tokio::select! {
        biased;
        () = reading => unreachable!("the reader of the pushes ended"),
        () = ready(()) => {}
    }
}

/// A gateway under a controller that holds no count yet: its welcome
/// states 0, as a leader's does for one grace period behind its take. The
/// engine takes a pushed [`AUTO`] and awaits the count while that session
/// stands, however long: no time makes it one host. The count that comes
/// is stated to the engine, which awaits nothing from its next upkeep.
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

    let mut counts = link.gateways();
    tokio::time::sleep(Peer::grace() * 100).await;
    polled(&mut reading).await;
    assert_eq!(*counts.borrow_and_update(), 0, "the count is awaited");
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

/// A gateway whose controller left ahead of its first count: the session
/// ends while the link holds none, and no controller welcomes the next.
/// The engine awaits the count for one grace period more, the welcome's
/// own. Then the link holds one host and the reader states it: from its
/// next upkeep the engine awaits nothing and takes the whole. So no outage
/// of a controller keeps a request out for good.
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

    let mut counts = link.gateways();
    peer.end_session().await;
    tokio::time::sleep(Peer::grace() - Duration::from_millis(1)).await;
    assert_eq!(*counts.borrow_and_update(), 0, "inside the grace period");
    let ended = timeout(WAIT, counts.changed()).await;
    ended
        .expect("the period's end in time")
        .expect("the link stands");
    assert_eq!(*counts.borrow(), 1, "one host alone");
    polled(&mut reading).await;
    assert_eq!(hosts(&engine), 1, "the reader states it at its next poll");
    engine.upkeep(Instant::now());
    assert!(!engine.awaits_hosts(), "one host alone awaits nothing");
}
