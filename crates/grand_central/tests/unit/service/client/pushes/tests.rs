use std::{
    future::Future,
    pin::pin,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Duration,
};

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
        proto::{controller_frame, gateway_frame, SpecAck, SpecPush},
    },
    store::StaleGeneration,
};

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

/// The controller pushes `document` under `generation` on `peer`'s session.
fn push(peer: &Peer, generation: u64, document: &[u8], format: &str) {
    let push = SpecPush {
        generation,
        document: document.to_vec(),
        format: format.to_owned(),
        ..SpecPush::default()
    };
    peer.controller(TERM, Some(controller_frame::Frame::Spec(push)));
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
    use std::sync::Arc;

    use crate::{
        document::{operator::test_support::Logged, spec::SpecError},
        stages::StageRegistry,
    };

    const RULED: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk]\n\
        profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
        sessions: {sticky: {sticky_header: x-talk}}\n\
        bindings:\n- match: {prompt_tokens: {min: 8}}\n  profile: default\n  \
        sessions: sticky\n- profile: default\n";
    const REFUSAL: &str = "bindings[1].sessions: a sessions key chosen by a fact of the request \
        is not in this build: it differs from that of bindings[0], which takes requests of the \
        same model";
    let one_key = format!("{RULED}  sessions: sticky\n");

    // The lines this thread logs: each reader below is polled on it. A
    // second subscriber stays registered beside the taker, so the line is
    // on whichever thread reached it first.
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _taken = tracing::subscriber::set_default(subscriber);
    let warned = || {
        let said = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
        said.matches("a pushed policy spec is refused: the spec in force stays")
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

    // One host under `catalog`: the answer its reader gives the push, how
    // often its apply ran, and what its engine runs behind the answer.
    let pushed = async |catalog: Arc<StageRegistry>, text: &str| {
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
    };

    let kept = (refused(3, REFUSAL), 0, 1);
    let ran = pushed(stock(), RULED).await;
    assert_eq!(ran, kept, "the document it ran stands");
    assert_eq!(warned(), 1, "one warning");

    let by_binding = Arc::new(StageRegistry::builtin().keying_by_binding());
    assert_eq!(pushed(by_binding, RULED).await, (taken(3), 1, 2));
    // The rule on both bindings: one key, under a host that says no word.
    assert_eq!(pushed(stock(), &one_key).await, (taken(3), 1, 2));
    assert_eq!(warned(), 1, "and no second one");
}
