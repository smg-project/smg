use std::{io, sync::Arc, time::Duration};

use rustls::{version::TLS12, HandshakeKind, NamedGroup, ProtocolVersion};
use tokio::{
    io::{duplex, AsyncReadExt, AsyncWriteExt},
    time::{sleep, timeout},
};
use webpki::EndEntityCert;

use super::*;
use crate::{
    refusal_of,
    testing::{
        bare_client, chain_of, handshake, key_of, lines, stock_client, AnyServer, Authority,
        Dialed, Pair, PlainFiles, ENGINE, GATEWAY, H2, ROUTER,
    },
    Peer, Reloaded, UNREADABLE_GRACE,
};

const ENGINES: &str = "spiffe://example/engine/{model}";

/// Whether the dialing side saw the other side refuse it. In TLS 1.3 the
/// dialer's handshake ends before the acceptor has read its certificate, so
/// the refusal reaches it in the handshake or at its first read.
async fn was_turned_away(dialed: Dialed) -> bool {
    match dialed {
        Err(_) => true,
        Ok((mut stream, _live)) => {
            let mut byte = [0_u8; 1];
            !matches!(stream.read(&mut byte).await, Ok(read) if read > 0)
        }
    }
}

#[tokio::test]
async fn a_peer_that_passes_connects_and_is_named() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    let (mut near, near_live) = dialed.expect("a dial that passes");
    let (mut far, far_live) = accepted.expect("an accept that passes");

    assert_eq!(
        near_live.peer(),
        &Peer {
            serial: pair.listener.serial.clone(),
            uri_name: Some(ENGINE.to_owned()),
            model: Some("org/model-a".to_owned()),
        }
    );
    assert_eq!(
        far_live.peer(),
        &Peer {
            serial: pair.dialer.serial.clone(),
            uri_name: Some(ROUTER.to_owned()),
            model: None,
        }
    );
    for connection in [
        near.get_ref().1.protocol_version(),
        far.get_ref().1.protocol_version(),
    ] {
        assert_eq!(connection, Some(ProtocolVersion::TLSv1_3));
    }
    assert_eq!(near.get_ref().1.alpn_protocol(), Some(&b"h2"[..]));

    near.write_all(b"over the pipe").await.expect("a write");
    near.flush().await.expect("a flush");
    let mut read = [0_u8; 13];
    far.read_exact(&mut read).await.expect("a read");
    assert_eq!(&read, b"over the pipe");

    assert_eq!(pair.dialer_trust.live_connections(), 1);
    assert_eq!(pair.listener_trust.live_connections(), 1);
    drop(near_live);
    drop(far_live);
    assert_eq!(pair.dialer_trust.live_connections(), 0);
    assert_eq!(pair.listener_trust.live_connections(), 0);
}

#[tokio::test]
async fn a_peer_with_another_uri_name_is_refused_at_the_handshake() {
    let pair = Pair::new();
    let router_only = pair.acceptor(&[ROUTER]);
    // The engine passes the three checks, and is none of these names.
    for names in [
        vec![GATEWAY],
        vec!["spiffe://example/engine/org/model-b"],
        vec!["spiffe://example/router*"],
        vec!["spiffe://other/engine/{model}", GATEWAY],
        vec![],
    ] {
        let connector = pair.connector(&names);
        let (dialed, accepted) = handshake(&connector, &router_only).await;
        let error = dialed.expect_err("an engine that is not the name asked");
        assert_eq!(refusal_of(&error), Some(Refusal::WrongName), "{names:?}");
        assert!(accepted.is_err(), "{names:?}");
    }
    // The router passes the three checks, and is no gateway.
    let engines = pair.connector(&[ENGINES]);
    let gateway_only = pair.acceptor(&[GATEWAY]);
    let (dialed, accepted) = handshake(&engines, &gateway_only).await;
    let error = accepted.expect_err("a router that is no gateway");
    assert_eq!(refusal_of(&error), Some(Refusal::WrongName));
    assert!(was_turned_away(dialed).await);
    assert_eq!(pair.dialer_trust.live_connections(), 0);
    assert_eq!(pair.listener_trust.live_connections(), 0);
}

#[tokio::test]
async fn a_certificate_with_no_subject_and_an_unknown_extension_passes() {
    // 1.3.6.1.4.1.55555.7.1, the extension every test certificate carries.
    const UNKNOWN_EXTENSION: &[u8] = &[0x2b, 0x06, 0x01, 0x04, 0x01, 0x83, 0xb2, 0x03, 0x07, 0x01];
    let pair = Pair::new();
    for issued in [&pair.dialer, &pair.listener] {
        let leaf = chain_of(issued).remove(0);
        let parsed = EndEntityCert::try_from(&leaf).expect("a certificate");
        assert!(parsed.subject().is_empty(), "the profile has no subject");
        assert_eq!(parsed.valid_uri_names().count(), 1);
        assert!(leaf
            .windows(UNKNOWN_EXTENSION.len())
            .any(|window| window == UNKNOWN_EXTENSION));
    }
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    assert!(dialed.is_ok() && accepted.is_ok());
}

#[tokio::test]
async fn a_denied_serial_and_an_unlisted_serial_are_refused_at_the_handshake() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    let both = lines(&[&pair.dialer.serial, &pair.listener.serial]);

    // The dialing side refuses the engine.
    pair.dialer_files
        .put("deny.txt", &lines(&[&pair.listener.serial]));
    pair.dialer_trust.reload();
    let (dialed, _accepted) = handshake(&connector, &acceptor).await;
    assert_eq!(
        refusal_of(&dialed.expect_err("a denied engine")),
        Some(Refusal::Denied)
    );
    pair.dialer_files.put("deny.txt", "");
    pair.dialer_files
        .put("allow.txt", &lines(&[&pair.dialer.serial]));
    pair.dialer_trust.reload();
    let (dialed, _accepted) = handshake(&connector, &acceptor).await;
    assert_eq!(
        refusal_of(&dialed.expect_err("an unlisted engine")),
        Some(Refusal::NotAllowed)
    );
    pair.dialer_files.put("allow.txt", &both);
    pair.dialer_trust.reload();

    // The accepting side refuses the router.
    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    pair.listener_trust.reload();
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    assert_eq!(
        refusal_of(&accepted.expect_err("a denied router")),
        Some(Refusal::Denied)
    );
    assert!(was_turned_away(dialed).await);
    pair.listener_files.put("deny.txt", "");
    pair.listener_files.put("allow.txt", "");
    pair.listener_trust.reload();
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    assert_eq!(
        refusal_of(&accepted.expect_err("an unlisted router")),
        Some(Refusal::NotAllowed)
    );
    assert!(was_turned_away(dialed).await);

    pair.listener_files.put("allow.txt", &both);
    pair.listener_trust.reload();
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    assert!(dialed.is_ok() && accepted.is_ok());
}

#[tokio::test]
async fn a_peer_under_another_root_or_with_no_certificate_is_refused() {
    let pair = Pair::new();
    let acceptor = pair.acceptor(&[ROUTER]);

    // A router of another authority, which itself trusts this one's engine.
    let stranger = Authority::new().issue(ROUTER);
    let stranger_files = PlainFiles::new(
        &pair.authority,
        &stranger,
        &[&stranger.serial, &pair.listener.serial],
    );
    pair.listener_files.put(
        "allow.txt",
        &lines(&[&pair.dialer.serial, &stranger.serial]),
    );
    pair.listener_trust.reload();
    let connector = stranger_files
        .trust()
        .connector(Names::one_of([ENGINES]).expect("names"), H2)
        .expect("a connector");
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    assert_eq!(
        refusal_of(&accepted.expect_err("a router of another root")),
        Some(Refusal::NotChained)
    );
    assert!(was_turned_away(dialed).await);

    // A client that presents no certificate at all.
    let (near, far) = duplex(64 * 1024);
    let (dialed, accepted) = tokio::join!(
        TlsConnector::from(bare_client()).connect(no_name(), near),
        acceptor.accept(far)
    );
    let error = accepted.expect_err("a client with no certificate");
    assert_eq!(refusal_of(&error), None, "{error}");
    match dialed {
        Err(_) => {}
        Ok(mut stream) => {
            let mut byte = [0_u8; 1];
            assert!(!matches!(stream.read(&mut byte).await, Ok(read) if read > 0));
        }
    }
}

#[tokio::test]
async fn a_peer_of_tls_1_2_is_refused() {
    let pair = Pair::new();
    let provider = Arc::new(crate::provider());

    let old_client = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&TLS12])
        .expect("a configuration")
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyServer(Arc::clone(&provider))))
        .with_client_auth_cert(chain_of(&pair.dialer), key_of(&pair.dialer))
        .expect("a certificate");
    let acceptor = pair.acceptor(&[ROUTER]);
    let (near, far) = duplex(64 * 1024);
    let (dialed, accepted) = tokio::join!(
        TlsConnector::from(Arc::new(old_client)).connect(no_name(), near),
        acceptor.accept(far)
    );
    assert!(dialed.is_err(), "a TLS 1.2 client was served");
    assert!(accepted.is_err(), "a TLS 1.2 client was served");

    let old_server = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS12])
        .expect("a configuration")
        .with_no_client_auth()
        .with_single_cert(chain_of(&pair.listener), key_of(&pair.listener))
        .expect("a certificate");
    let connector = pair.connector(&[ENGINES]);
    let (near, far) = duplex(64 * 1024);
    let (dialed, accepted) = tokio::join!(
        connector.connect(near),
        TlsAcceptor::from(Arc::new(old_server)).accept(far)
    );
    assert!(dialed.is_err(), "a TLS 1.2 server was dialed");
    assert!(accepted.is_err(), "a TLS 1.2 server was dialed");
}

#[tokio::test]
async fn no_session_is_resumed() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    assert_eq!(acceptor.config().send_tls13_tickets, 0);

    // Its own two ends, one configuration each, three connections in a row.
    for _ in 0..3 {
        let (dialed, accepted) = handshake(&connector, &acceptor).await;
        let (near, _near_live) = dialed.expect("a dial that passes");
        let (far, _far_live) = accepted.expect("an accept that passes");
        assert_eq!(near.get_ref().1.handshake_kind(), Some(HandshakeKind::Full));
        assert_eq!(far.get_ref().1.handshake_kind(), Some(HandshakeKind::Full));
    }

    // A stock client that keeps every ticket it is sent gets none to keep.
    let provider = Arc::new(crate::provider());
    let stock_client = stock_client(&pair.dialer);
    for _ in 0..3 {
        let (near, far) = duplex(64 * 1024);
        let (dialed, accepted) = tokio::join!(
            TlsConnector::from(Arc::clone(&stock_client)).connect(no_name(), near),
            acceptor.accept(far)
        );
        let (mut near, (mut far, _live)) = (
            dialed.expect("a dial that passes"),
            accepted.expect("an accept that passes"),
        );
        // A ticket would follow the handshake: read past it.
        far.write_all(b"served").await.expect("a write");
        far.flush().await.expect("a flush");
        let mut read = [0_u8; 6];
        near.read_exact(&mut read).await.expect("a read");
        assert_eq!(near.get_ref().1.handshake_kind(), Some(HandshakeKind::Full));
    }

    // A stock server that sends tickets has none of them used.
    let stock_server = Arc::new(
        ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&TLS13])
            .expect("a configuration")
            .with_no_client_auth()
            .with_single_cert(chain_of(&pair.listener), key_of(&pair.listener))
            .expect("a certificate"),
    );
    assert!(stock_server.send_tls13_tickets > 0);
    for _ in 0..3 {
        let (near, far) = duplex(64 * 1024);
        let (dialed, accepted) = tokio::join!(
            connector.connect(near),
            TlsAcceptor::from(Arc::clone(&stock_server)).accept(far)
        );
        let ((mut near, _live), mut far) = (
            dialed.expect("a dial that passes"),
            accepted.expect("an accept that passes"),
        );
        far.write_all(b"served").await.expect("a write");
        far.flush().await.expect("a flush");
        let mut read = [0_u8; 6];
        near.read_exact(&mut read).await.expect("a read");
        assert_eq!(near.get_ref().1.handshake_kind(), Some(HandshakeKind::Full));
        assert_eq!(far.get_ref().1.handshake_kind(), Some(HandshakeKind::Full));
    }
}

#[tokio::test]
async fn the_key_exchange_is_the_hybrid_group_with_the_feature_and_x25519_without() {
    let pair = Pair::new();
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    let (near, _near_live) = dialed.expect("a dial that passes");
    let (far, _far_live) = accepted.expect("an accept that passes");
    let expected = if cfg!(feature = "post-quantum") {
        NamedGroup::X25519MLKEM768
    } else {
        NamedGroup::X25519
    };
    for group in [
        near.get_ref().1.negotiated_key_exchange_group(),
        far.get_ref().1.negotiated_key_exchange_group(),
    ] {
        assert_eq!(group.map(|group| group.name()), Some(expected));
    }
}

#[tokio::test]
async fn a_new_set_is_used_at_the_next_handshake() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    let (dialed, _accepted) = handshake(&connector, &acceptor).await;
    let (_stream, live) = dialed.expect("a dial that passes");
    assert_eq!(live.peer().serial, pair.listener.serial);
    drop(live);

    // The engine gets a new certificate and key, and the router's new allow
    // list holds its serial. Neither side builds anything again.
    let renewed = pair.authority.issue(ENGINE);
    pair.listener_files.put("chain.pem", &renewed.chain_pem);
    pair.listener_files.put("key.pem", &renewed.key_pem);
    assert!(matches!(
        pair.listener_trust.reload(),
        Reloaded::Changed { closed: 0, .. }
    ));
    let (dialed, _accepted) = handshake(&connector, &acceptor).await;
    assert_eq!(
        refusal_of(&dialed.expect_err("a serial not yet listed")),
        Some(Refusal::NotAllowed)
    );

    pair.dialer_files
        .put("allow.txt", &lines(&[&pair.dialer.serial, &renewed.serial]));
    pair.dialer_trust.reload();
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    let (_stream, live) = dialed.expect("a dial that passes");
    assert!(accepted.is_ok());
    assert_eq!(live.peer().serial, renewed.serial);
}

#[tokio::test]
async fn a_set_that_does_not_read_admits_nobody() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    let (_near, near_live) = dialed.expect("a dial that passes");
    let (_far, far_live) = accepted.expect("an accept that passes");

    // The dialing side's files stop reading, and still do not read when
    // the set in use is held no longer: its connection closes, and it
    // dials nobody.
    let stopped = std::time::Instant::now();
    pair.dialer_files.put("allow.txt", "Not A Serial\n");
    assert!(matches!(
        pair.dialer_trust.reload_at(stopped),
        Reloaded::Held { .. }
    ));
    assert_eq!(near_live.refusal(), None);
    assert!(matches!(
        pair.dialer_trust.reload_at(stopped + UNREADABLE_GRACE),
        Reloaded::Unreadable { closed: 1, .. }
    ));
    assert_eq!(near_live.refused().await, Refusal::Unreadable);
    assert_eq!(far_live.refusal(), None);
    let (dialed, _accepted) = handshake(&connector, &acceptor).await;
    assert_eq!(
        refusal_of(&dialed.expect_err("a dial under no rules")),
        Some(Refusal::Unreadable)
    );

    // The accepting side's files stop reading the same way: it accepts
    // nobody.
    std::fs::remove_file(pair.listener_files.path("roots.pem")).expect("a removal");
    assert!(matches!(
        pair.listener_trust.reload_at(stopped),
        Reloaded::Held { .. }
    ));
    assert!(matches!(
        pair.listener_trust.reload_at(stopped + UNREADABLE_GRACE),
        Reloaded::Unreadable { closed: 1, .. }
    ));
    assert_eq!(far_live.refused().await, Refusal::Unreadable);
    pair.dialer_files.put(
        "allow.txt",
        &lines(&[&pair.dialer.serial, &pair.listener.serial]),
    );
    pair.dialer_trust.reload();
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    assert!(accepted.is_err());
    assert!(was_turned_away(dialed).await);
    assert_eq!(pair.listener_trust.live_connections(), 0);

    // Files that read again are used, with the configurations of before.
    pair.listener_files
        .put("roots.pem", &pair.authority.root_pem);
    assert!(matches!(
        pair.listener_trust.reload(),
        Reloaded::Changed { .. }
    ));
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    assert!(dialed.is_ok() && accepted.is_ok());
}

/// A dial begun while this side's files do not read is refused before the
/// handshake, even when the files read again while the peer answers. Such
/// a dial has no certificate to be listed with: it would be taken for a
/// connection this side accepted, and no renewal would retire it.
#[tokio::test]
async fn a_dial_begun_under_files_that_do_not_read_is_refused() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    let stopped = std::time::Instant::now();
    pair.dialer_files.put("allow.txt", "Not A Serial\n");
    pair.dialer_trust.reload_at(stopped);
    assert!(matches!(
        pair.dialer_trust.reload_at(stopped + UNREADABLE_GRACE),
        Reloaded::Unreadable { .. }
    ));

    // In this order: the dial begins, the peer answers its first flight,
    // and the files read again before the dial reads that answer.
    let (near, far) = duplex(64 * 1024);
    let (dialed, accepted, reloaded) = tokio::join!(
        biased;
        connector.connect(near),
        acceptor.accept(far),
        async {
            pair.dialer_files.put(
                "allow.txt",
                &lines(&[&pair.dialer.serial, &pair.listener.serial]),
            );
            pair.dialer_trust.reload()
        },
    );
    assert!(matches!(reloaded, Reloaded::Changed { .. }));
    let error = dialed.expect_err("a dial begun under files that do not read is listed");
    assert_eq!(refusal_of(&error), Some(Refusal::Unreadable));
    assert!(accepted.is_err(), "the peer met a handshake");
    assert_eq!(pair.dialer_trust.live_connections(), 0);

    // The next dial is under the files that read.
    let (dialed, accepted) = handshake(&connector, &acceptor).await;
    assert!(dialed.is_ok() && accepted.is_ok());
}

#[tokio::test]
async fn a_connection_to_a_peer_that_no_longer_passes_is_closed() {
    let pair = Pair::new();
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    let (_near, near_live) = dialed.expect("a dial that passes");
    let (_far, far_live) = accepted.expect("an accept that passes");

    // A change that does not concern the peer leaves the connection alone.
    pair.listener_files
        .put("deny.txt", &lines(&[&pair.listener.serial]));
    assert_eq!(
        pair.listener_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 0
        }
    );
    assert_eq!(far_live.refusal(), None);
    assert!(timeout(Duration::from_millis(50), far_live.refused())
        .await
        .is_err());

    // The accepting side's new deny list holds the router.
    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    assert_eq!(
        pair.listener_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 1
        }
    );
    assert_eq!(far_live.refused().await, Refusal::Denied);
    assert_eq!(far_live.refusal(), Some(Refusal::Denied));
    assert_eq!(pair.listener_trust.live_connections(), 0);
    assert_eq!(
        near_live.refusal(),
        None,
        "each side closes by its own files"
    );

    // The dialing side's new allow list no longer holds the engine.
    pair.dialer_files
        .put("allow.txt", &lines(&[&pair.dialer.serial]));
    assert_eq!(
        pair.dialer_trust.reload(),
        Reloaded::Changed {
            checked: 1,
            closed: 1
        }
    );
    assert_eq!(near_live.refused().await, Refusal::NotAllowed);
    assert_eq!(pair.dialer_trust.live_connections(), 0);
}

#[tokio::test]
async fn an_empty_allow_list_closes_every_connection() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    let mut connections = Vec::new();
    for _ in 0..3 {
        let (dialed, accepted) = handshake(&connector, &acceptor).await;
        connections.push((
            dialed.expect("a dial that passes"),
            accepted.expect("an accept that passes"),
        ));
    }
    assert_eq!(pair.listener_trust.live_connections(), 3);

    pair.listener_files.put("allow.txt", "");
    assert_eq!(
        pair.listener_trust.reload(),
        Reloaded::Changed {
            checked: 3,
            closed: 3
        }
    );
    for (_dialed, (_stream, live)) in &connections {
        assert_eq!(live.refused().await, Refusal::NotAllowed);
    }
    assert_eq!(pair.listener_trust.live_connections(), 0);
    assert_eq!(pair.dialer_trust.live_connections(), 3);
}

#[tokio::test]
async fn a_caller_that_runs_the_handshake_itself_lists_its_connection() {
    let pair = Pair::new();
    let connector = pair.connector(&[ENGINES]);
    let acceptor = pair.acceptor(&[ROUTER]);
    let (near, far) = duplex(64 * 1024);
    let (dialed, accepted) = tokio::join!(
        TlsConnector::from(connector.config()).connect(no_name(), near),
        TlsAcceptor::from(acceptor.config()).accept(far)
    );
    let (near, far) = (dialed.expect("a dial"), accepted.expect("an accept"));
    let engine = near.get_ref().1.peer_certificates().expect("a chain");
    let router = far.get_ref().1.peer_certificates().expect("a chain");

    let live = connector.list(engine).expect("an engine that passes");
    assert_eq!(live.peer().serial, pair.listener.serial);
    assert_eq!(
        acceptor.list(router).map(|live| live.peer().clone()).ok(),
        Some(Peer {
            serial: pair.dialer.serial.clone(),
            uri_name: Some(ROUTER.to_owned()),
            model: None,
        })
    );
    // Each end's list holds the other end's kind of peer alone.
    assert_eq!(connector.list(router).err(), Some(Refusal::WrongName));
    assert_eq!(acceptor.list(&[]).err(), Some(Refusal::NotChained));
    assert_eq!(pair.dialer_trust.live_connections(), 1);
    assert_eq!(pair.listener_trust.live_connections(), 0);
}

/// A guarded stream carries bytes while its peer passes. Once the peer
/// passes no more, a task that waits in a read with nothing to read is
/// woken and its read fails with the refusal, and so does a later write.
/// The connection stays listed for as long as the stream lives: the task
/// that accepted it may be gone, as after an HTTP upgrade.
#[tokio::test]
async fn a_guarded_stream_fails_once_its_peer_passes_no_more() {
    let pair = Pair::new();
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    let (mut near, _near_live) = dialed.expect("a dial that passes");
    let (far, far_live) = accepted.expect("an accept that passes");
    let mut far = far_live.guard(far);
    assert_eq!(pair.listener_trust.live_connections(), 1);

    let mut four = [0_u8; 4];
    near.write_all(b"ping").await.expect("a write");
    far.read_exact(&mut four).await.expect("a read");
    assert_eq!(&four, b"ping");
    far.write_all(b"pong").await.expect("a write");
    far.flush().await.expect("a flush");
    near.read_exact(&mut four).await.expect("a read");
    assert_eq!(&four, b"pong");

    // The read ends at the refusal. A read that nothing woke would end
    // where its time limit polls it once more, at the limit itself.
    const LIMIT: Duration = Duration::from_secs(6);
    const WOKEN_WITHIN: Duration = Duration::from_secs(3);
    let asked = std::time::Instant::now();
    let waiting = async {
        let mut byte = [0_u8; 1];
        timeout(LIMIT, far.read(&mut byte)).await
    };
    let denying = async {
        // The read is waiting by now, with nothing to read.
        sleep(Duration::from_millis(50)).await;
        pair.listener_files
            .put("deny.txt", &lines(&[&pair.dialer.serial]));
        pair.listener_trust.reload()
    };
    let (read, reloaded) = tokio::join!(waiting, denying);
    assert_eq!(
        reloaded,
        Reloaded::Changed {
            checked: 1,
            closed: 1
        }
    );
    let took = asked.elapsed();
    assert!(took < WOKEN_WITHIN, "the refusal woke no read: {took:?}");
    let error = read
        .expect("a read within its limit")
        .expect_err("a read of a refused peer's stream");
    assert_eq!(
        refused_as(&error),
        (io::ErrorKind::ConnectionAborted, Some(Refusal::Denied))
    );
    let error = far.write_all(b"more").await.expect_err("a write");
    assert_eq!(
        refused_as(&error),
        (io::ErrorKind::ConnectionAborted, Some(Refusal::Denied))
    );
    assert_eq!(far.live().refusal(), Some(Refusal::Denied));
}

/// What a read or a write of a refused peer's stream fails with.
fn refused_as(error: &io::Error) -> (io::ErrorKind, Option<Refusal>) {
    (
        error.kind(),
        error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<Refusal>())
            .copied(),
    )
}

/// The two halves of a guarded stream may be held by two tasks, as the
/// reader and the writer of an upgraded connection are. A refusal wakes
/// each of them. A reader that waits with nothing to read is woken though
/// the writer's task polled the stream after it: with one wait between the
/// two, the writer's poll would take the reader's place in it.
#[tokio::test]
async fn a_refusal_wakes_the_reader_of_a_split_stream_after_its_writer_wrote() {
    const LIMIT: Duration = Duration::from_secs(6);
    const WOKEN_WITHIN: Duration = Duration::from_secs(3);

    let pair = Pair::new();
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    let (mut near, _near_live) = dialed.expect("a dial that passes");
    let (far, far_live) = accepted.expect("an accept that passes");
    let (mut reader, mut writer) = tokio::io::split(far_live.guard(far));

    #[expect(
        clippy::disallowed_methods,
        reason = "the case is two tasks on one stream: the reader's is this one"
    )]
    let reading = tokio::spawn(async move {
        let mut byte = [0_u8; 1];
        timeout(LIMIT, reader.read(&mut byte)).await
    });
    // The reader waits by now, with nothing to read. The writer's task
    // then polls the stream: a write and a flush that go through.
    sleep(Duration::from_millis(50)).await;
    writer.write_all(b"pong").await.expect("a write");
    writer.flush().await.expect("a flush");
    let mut four = [0_u8; 4];
    near.read_exact(&mut four).await.expect("a read");
    assert_eq!(&four, b"pong");

    let asked = std::time::Instant::now();
    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    pair.listener_trust.reload();
    let read = reading.await.expect("the reader's task");
    let took = asked.elapsed();
    assert!(took < WOKEN_WITHIN, "the refusal woke no reader: {took:?}");
    let error = read
        .expect("a read within its limit")
        .expect_err("a read of a refused peer's stream");
    assert_eq!(
        refused_as(&error),
        (io::ErrorKind::ConnectionAborted, Some(Refusal::Denied))
    );
    let error = writer.write_all(b"more").await.expect_err("a write");
    assert_eq!(
        refused_as(&error),
        (io::ErrorKind::ConnectionAborted, Some(Refusal::Denied))
    );
}

/// A task that waits in a write is woken by the refusal as one that waits
/// in a read is: its peer reads nothing, so the pipe is full and the write
/// has nowhere to go.
#[tokio::test]
async fn a_refusal_wakes_a_task_that_waits_in_a_write() {
    const LIMIT: Duration = Duration::from_secs(6);
    const WOKEN_WITHIN: Duration = Duration::from_secs(3);

    let pair = Pair::new();
    let (dialed, accepted) =
        handshake(&pair.connector(&[ENGINES]), &pair.acceptor(&[ROUTER])).await;
    let (_near, _near_live) = dialed.expect("a dial that passes");
    let (far, far_live) = accepted.expect("an accept that passes");
    let mut far = far_live.guard(far);

    let asked = std::time::Instant::now();
    let writing = async {
        let block = [0_u8; 64 * 1024];
        timeout(LIMIT, async {
            loop {
                far.write_all(&block).await?;
                far.flush().await?;
            }
            #[expect(unreachable_code, reason = "the loop ends at the write that fails")]
            io::Result::Ok(())
        })
        .await
    };
    let denying = async {
        // The write is waiting by now: nobody reads the other end.
        sleep(Duration::from_millis(200)).await;
        pair.listener_files
            .put("deny.txt", &lines(&[&pair.dialer.serial]));
        pair.listener_trust.reload()
    };
    let (written, _) = tokio::join!(writing, denying);
    let took = asked.elapsed();
    assert!(took < WOKEN_WITHIN, "the refusal woke no write: {took:?}");
    let error = written
        .expect("a write that ends within its limit")
        .expect_err("a write to a refused peer's stream");
    assert_eq!(
        refused_as(&error),
        (io::ErrorKind::ConnectionAborted, Some(Refusal::Denied))
    );
}
