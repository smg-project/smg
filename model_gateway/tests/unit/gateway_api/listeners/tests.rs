use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener as StdTcpListener},
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{routing::get, Router};
use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    ec::{EcGroup, EcKey},
    hash::MessageDigest,
    nid::Nid,
    pkey::PKey,
    x509::{extension::SubjectAlternativeName, X509Builder, X509NameBuilder},
};
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer},
    ClientConfig, RootCertStore,
};
use tokio::{
    net::TcpStream,
    sync::{mpsc, Notify},
};

use super::*;
fn http_client_builder() -> reqwest::ClientBuilder {
    crate::server::http_client_builder().no_proxy()
}

fn generate_self_signed(cn: &str, sans: &[&str], serial: u32) -> PemKeyPair {
    let group = EcGroup::from_curve_name(Nid::X9_62_PRIME256V1).unwrap();
    let ec_key = EcKey::generate(&group).unwrap();
    let pkey = PKey::from_ec_key(ec_key).unwrap();

    let mut name = X509NameBuilder::new().unwrap();
    name.append_entry_by_text("CN", cn).unwrap();
    let name = name.build();

    let mut builder = X509Builder::new().unwrap();
    builder.set_version(2).unwrap();
    let serial_bn = BigNum::from_u32(serial).unwrap().to_asn1_integer().unwrap();
    builder.set_serial_number(&serial_bn).unwrap();
    builder.set_subject_name(&name).unwrap();
    builder.set_issuer_name(&name).unwrap();
    builder.set_pubkey(&pkey).unwrap();
    let not_before = Asn1Time::days_from_now(0).unwrap();
    let not_after = Asn1Time::days_from_now(7).unwrap();
    builder.set_not_before(&not_before).unwrap();
    builder.set_not_after(&not_after).unwrap();

    if !sans.is_empty() {
        let mut san = SubjectAlternativeName::new();
        for dns in sans {
            san.dns(dns);
        }
        let ext = san.build(&builder.x509v3_context(None, None)).unwrap();
        builder.append_extension(ext).unwrap();
    }

    builder.sign(&pkey, MessageDigest::sha256()).unwrap();
    let cert = builder.build();

    PemKeyPair {
        cert_pem: cert.to_pem().unwrap(),
        key_pem: pkey.private_key_to_pem_pkcs8().unwrap(),
    }
}

fn leaf_der(pair: &PemKeyPair) -> Vec<u8> {
    CertificateDer::pem_slice_iter(&pair.cert_pem)
        .next()
        .unwrap()
        .unwrap()
        .as_ref()
        .to_vec()
}

fn pick_distinct_unused_ports(count: usize) -> Vec<u16> {
    let listeners: Vec<StdTcpListener> = (0..count)
        .map(|_| StdTcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap())
        .collect();
    listeners
        .iter()
        .map(|l| l.local_addr().unwrap().port())
        .collect()
}

fn tls_client_trusting(pair: &PemKeyPair, hostname: &str, addr: SocketAddr) -> reqwest::Client {
    install_crypto_provider();
    let mut roots = RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(&pair.cert_pem) {
        roots.add(cert.unwrap()).unwrap();
    }
    let tls_cfg = ClientConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    http_client_builder()
        .use_preconfigured_tls(tls_cfg)
        .resolve(hostname, addr)
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap()
}

#[test]
fn sni_precedence_exact_beats_longest_wildcard_beats_default() {
    let exact_cert = generate_self_signed("api.example.com", &["api.example.com"], 1);
    let sub_wild = generate_self_signed("*.sub.example.com", &["*.sub.example.com"], 2);
    let root_wild = generate_self_signed("*.example.com", &["*.example.com"], 3);
    let default_cert = generate_self_signed("default.local", &["default.local"], 4);

    let cfg = SniTableConfig {
        certificates: BTreeMap::from([
            ("API.Example.com.".to_owned(), exact_cert.clone()),
            ("*.sub.example.com".to_owned(), sub_wild.clone()),
            ("*.example.com".to_owned(), root_wild.clone()),
        ]),
        default: Some(default_cert.clone()),
    };
    let resolver = DynamicSniResolver::from_config(&cfg).unwrap();

    // Exact beats wildcard, case-insensitive and ignoring trailing dot.
    assert_eq!(
        resolver
            .resolve_hostname(Some("api.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&exact_cert).as_slice()
    );
    assert_eq!(
        resolver
            .resolve_hostname(Some("API.EXAMPLE.COM."))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&exact_cert).as_slice()
    );

    // More specific wildcard beats broader wildcard.
    assert_eq!(
        resolver
            .resolve_hostname(Some("a.sub.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&sub_wild).as_slice()
    );

    // Broader wildcard matches sibling subdomain.
    assert_eq!(
        resolver
            .resolve_hostname(Some("other.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&root_wild).as_slice()
    );

    // Wildcard *.example.com does NOT match bare apex example.com -> falls back to default.
    assert_eq!(
        resolver.resolve_hostname(Some("example.com")).unwrap().cert[0].as_ref(),
        leaf_der(&default_cert).as_slice()
    );
    assert_eq!(
        resolver.resolve_hostname(None).unwrap().cert[0].as_ref(),
        leaf_der(&default_cert).as_slice()
    );

    // Without a default certificate, unknown SNI returns None (fail closed).
    let no_default = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([("*.example.com".to_owned(), root_wild)]),
        default: None,
    })
    .unwrap();
    assert!(no_default.resolve_hostname(Some("example.com")).is_none());
    assert!(no_default.resolve_hostname(Some("unknown.test")).is_none());
    assert!(no_default.resolve_hostname(None).is_none());
}

#[test]
fn invalid_pem_or_mismatched_key_fails_closed_without_corrupting_active_certs() {
    let good = generate_self_signed("api.example.com", &["api.example.com"], 10);
    let other = generate_self_signed("api.example.com", &["api.example.com"], 11);

    // Debug output redacts private key bytes.
    let debug_str = format!("{good:?}");
    assert!(debug_str.contains("<redacted>"));
    assert!(!debug_str.contains("PRIVATE KEY"));

    let resolver = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([("api.example.com".to_owned(), good.clone())]),
        default: None,
    })
    .unwrap();

    // 1. Corrupt certificate PEM.
    let bad_cert = SniTableConfig {
        certificates: BTreeMap::from([(
            "api.example.com".to_owned(),
            PemKeyPair {
                cert_pem: b"not a pem".to_vec(),
                key_pem: good.key_pem.clone(),
            },
        )]),
        default: None,
    };
    assert!(matches!(
        resolver.update(&bad_cert),
        Err(ListenerError::EmptyCertificateChain | ListenerError::InvalidCertificatePem(_))
    ));

    // 2. Corrupt private key PEM.
    let bad_key = SniTableConfig {
        certificates: BTreeMap::from([(
            "api.example.com".to_owned(),
            PemKeyPair {
                cert_pem: good.cert_pem.clone(),
                key_pem: b"not a key".to_vec(),
            },
        )]),
        default: None,
    };
    assert!(matches!(
        resolver.update(&bad_key),
        Err(ListenerError::InvalidPrivateKey(_))
    ));

    // 3. Mismatched cert and private key.
    let mismatched = SniTableConfig {
        certificates: BTreeMap::from([(
            "api.example.com".to_owned(),
            PemKeyPair {
                cert_pem: good.cert_pem.clone(),
                key_pem: other.key_pem,
            },
        )]),
        default: None,
    };
    assert!(matches!(
        resolver.update(&mismatched),
        Err(ListenerError::KeyMismatch(_))
    ));

    // 4. Malformed wildcard pattern.
    let bad_host = SniTableConfig {
        certificates: BTreeMap::from([("foo.*.example.com".to_owned(), good.clone())]),
        default: None,
    };
    assert!(matches!(
        resolver.update(&bad_host),
        Err(ListenerError::InvalidHostname(_))
    ));

    // Active certificate must remain intact after all rejected updates.
    assert_eq!(
        resolver
            .resolve_hostname(Some("api.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&good).as_slice()
    );
}

#[test]
fn cert_san_hostname_coverage_validation_and_fail_closed_rotation() {
    let api_cert = generate_self_signed("api.example.com", &["api.example.com"], 30);
    let other_cert = generate_self_signed("other.example.com", &["other.example.com"], 31);
    let wild_cert = generate_self_signed("*.example.com", &["*.EXAMPLE.COM"], 32);
    let no_san_cert = generate_self_signed("api.example.com", &[], 33);

    let resolver = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([("api.example.com".to_owned(), api_cert.clone())]),
        default: None,
    })
    .unwrap();

    // Rotating api.example.com to a valid keypair signed for other.example.com fails closed
    // and keeps serving the previous valid certificate.
    let err = resolver
        .update(&SniTableConfig {
            certificates: BTreeMap::from([("api.example.com".to_owned(), other_cert)]),
            default: None,
        })
        .unwrap_err();
    assert!(matches!(
        err,
        ListenerError::CertificateHostnameMismatch(ref h) if h == "api.example.com"
    ));
    assert_eq!(
        resolver
            .resolve_hostname(Some("api.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&api_cert).as_slice()
    );

    // Certificate with no SAN extension at all is rejected even when CN matches.
    let err = resolver
        .update(&SniTableConfig {
            certificates: BTreeMap::from([("api.example.com".to_owned(), no_san_cert)]),
            default: None,
        })
        .unwrap_err();
    assert!(matches!(err, ListenerError::CertificateHostnameMismatch(_)));

    // Wildcard SAN *.example.com covers single-label exact pattern api.example.com and *.example.com.
    resolver
        .update(&SniTableConfig {
            certificates: BTreeMap::from([
                ("api.example.com".to_owned(), wild_cert.clone()),
                ("*.example.com".to_owned(), wild_cert.clone()),
            ]),
            default: None,
        })
        .unwrap();
    assert_eq!(
        resolver
            .resolve_hostname(Some("api.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&wild_cert).as_slice()
    );

    // Wildcard SAN *.example.com must NOT cover bare apex example.com or multi-level a.b.example.com.
    for uncovered in ["example.com", "a.b.example.com", "*.sub.example.com"] {
        let err = DynamicSniResolver::from_config(&SniTableConfig {
            certificates: BTreeMap::from([(uncovered.to_owned(), wild_cert.clone())]),
            default: None,
        })
        .unwrap_err();
        assert!(
            matches!(err, ListenerError::CertificateHostnameMismatch(ref h) if h == uncovered),
            "expected CertificateHostnameMismatch for {uncovered}, got {err:?}"
        );
    }

    // Exact SAN api.example.com must NOT cover wildcard pattern *.example.com.
    let err = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([("*.example.com".to_owned(), api_cert)]),
        default: None,
    })
    .unwrap_err();
    assert!(matches!(
        err,
        ListenerError::CertificateHostnameMismatch(ref h) if h == "*.example.com"
    ));
}

#[test]
fn strict_rfc1123_hostname_validation_and_normalized_duplicates() {
    let label_63 = "a".repeat(63);
    let label_64 = "a".repeat(64);
    let valid_253 = format!("{label_63}.{label_63}.{label_63}.{}", "b".repeat(61));
    assert_eq!(valid_253.len(), 253);
    let invalid_254 = format!("{label_63}.{label_63}.{label_63}.{}", "b".repeat(62));
    assert_eq!(invalid_254.len(), 254);

    for (raw, expected) in [
        ("api.example.com", "api.example.com"),
        ("API.Example-1.com.", "api.example-1.com"),
        ("*.example.com", "*.example.com"),
        ("*.SUB-1.EXAMPLE.COM.", "*.sub-1.example.com"),
        (&format!("{label_63}.example.com"), ""),
        (&valid_253, &valid_253),
        (&format!("{valid_253}."), &valid_253),
    ] {
        let got = normalize_pattern(raw).unwrap_or_else(|e| panic!("expected valid {raw:?}: {e}"));
        if !expected.is_empty() {
            assert_eq!(got, expected);
        }
    }

    let invalid_patterns = [
        String::new(),
        ".".to_owned(),
        "..".to_owned(),
        "*".to_owned(),
        "*.".to_owned(),
        "*..".to_owned(),
        "*.*.example.com".to_owned(),
        "foo.*.example.com".to_owned(),
        "*foo.example.com".to_owned(),
        "api.example.com:443".to_owned(),
        "api_example.com".to_owned(),
        "bücher.example.com".to_owned(),
        "api.exämple.com".to_owned(),
        " api.example.com".to_owned(),
        "api.example.com ".to_owned(),
        "api .example.com".to_owned(),
        "api.example.com#frag".to_owned(),
        "api.example.com/path".to_owned(),
        "-api.example.com".to_owned(),
        "api-.example.com".to_owned(),
        ".example.com".to_owned(),
        "api..example.com".to_owned(),
        "api.example.com..".to_owned(),
        format!("{label_64}.example.com"),
        invalid_254,
    ];
    for raw in invalid_patterns {
        assert!(
            matches!(
                normalize_pattern(&raw),
                Err(ListenerError::InvalidHostname(_))
            ),
            "expected InvalidHostname for {raw:?}"
        );
    }

    // Keys colliding only after normalization must fail with DuplicateHostname.
    let api_cert = generate_self_signed("api.example.com", &["api.example.com"], 40);
    let err = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([
            ("API.example.com".to_owned(), api_cert.clone()),
            ("api.example.com.".to_owned(), api_cert),
        ]),
        default: None,
    })
    .unwrap_err();
    assert!(matches!(
        err,
        ListenerError::DuplicateHostname(ref h) if h == "api.example.com"
    ));

    let wild_cert = generate_self_signed("*.example.com", &["*.example.com"], 41);
    let err = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([
            ("*.EXAMPLE.COM".to_owned(), wild_cert.clone()),
            ("*.example.com.".to_owned(), wild_cert),
        ]),
        default: None,
    })
    .unwrap_err();
    assert!(matches!(
        err,
        ListenerError::DuplicateHostname(ref h) if h == "*.example.com"
    ));
}

#[test]
fn defaults_and_gateway_api_connection_limit_attribution() {
    let cfg = ListenerSetConfig::default();
    assert_eq!(
        cfg.connection_timeouts,
        ConnectionTimeouts::from_secs(30, 90)
    );

    let msg = BoundedListener::GatewayApi.limit_reached();
    assert!(msg.contains("gateway-api"));
    assert!(!msg.contains("--max-connections"));
}

#[tokio::test]
async fn live_tls_cert_rotation_and_dynamic_listener_bind_and_drain() {
    let cert_v1 = generate_self_signed("api.example.com", &["api.example.com"], 21);
    let cert_v2 = generate_self_signed("api.example.com", &["api.example.com"], 22);
    let wild_cert = generate_self_signed("*.wild.example", &["*.wild.example"], 23);

    let router = Router::new().route("/ping", get(|| async { "pong" }));
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_secs(2),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);

    // 1. Bind HTTPS listener on ephemeral port 0 with v1 cert + wildcard cert.
    manager
        .reconcile(vec![ListenerBinding {
            port: 0,
            protocol: ListenerProtocol::Https(SniTableConfig {
                certificates: BTreeMap::from([
                    ("api.example.com".to_owned(), cert_v1.clone()),
                    ("*.wild.example".to_owned(), wild_cert.clone()),
                ]),
                default: None,
            }),
        }])
        .await
        .unwrap();
    let addr = manager.active_addr(0).await.unwrap();
    assert_ne!(addr.port(), 0);

    // Client trusting v1 succeeds; client trusting v2 fails verification.
    let resp = tls_client_trusting(&cert_v1, "api.example.com", addr)
        .get(format!("https://api.example.com:{}/ping", addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");

    assert!(tls_client_trusting(&cert_v2, "api.example.com", addr)
        .get(format!("https://api.example.com:{}/ping", addr.port()))
        .send()
        .await
        .is_err());

    // Wildcard SNI matches *.wild.example.
    let resp = tls_client_trusting(&wild_cert, "svc.wild.example", addr)
        .get(format!("https://svc.wild.example:{}/ping", addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // 2. Live zero-downtime cert swap to v2 on the SAME socket (no rebind!).
    manager
        .reconcile(vec![ListenerBinding {
            port: 0,
            protocol: ListenerProtocol::Https(SniTableConfig {
                certificates: BTreeMap::from([("api.example.com".to_owned(), cert_v2.clone())]),
                default: None,
            }),
        }])
        .await
        .unwrap();
    assert_eq!(manager.active_addr(0).await, Some(addr));

    // Next TLS handshake observes cert v2; v1 is no longer served.
    let resp = tls_client_trusting(&cert_v2, "api.example.com", addr)
        .get(format!("https://api.example.com:{}/ping", addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(tls_client_trusting(&cert_v1, "api.example.com", addr)
        .get(format!("https://api.example.com:{}/ping", addr.port()))
        .send()
        .await
        .is_err());

    // 2b. Reconcile with invalid PEM fails closed without disrupting the live cert v2 listener.
    let bad_reconcile = manager
        .reconcile(vec![ListenerBinding {
            port: 0,
            protocol: ListenerProtocol::Https(SniTableConfig {
                certificates: BTreeMap::from([(
                    "api.example.com".to_owned(),
                    PemKeyPair {
                        cert_pem:
                            b"-----BEGIN CERTIFICATE-----\n!!!bad!!!\n-----END CERTIFICATE-----\n"
                                .to_vec(),
                        key_pem: cert_v2.key_pem.clone(),
                    },
                )]),
                default: None,
            }),
        }])
        .await;
    assert!(bad_reconcile.is_err());
    assert_eq!(manager.active_addr(0).await, Some(addr));
    let resp = tls_client_trusting(&cert_v2, "api.example.com", addr)
        .get(format!("https://api.example.com:{}/ping", addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // 3. Reconciling empty bindings drains and closes the listener cleanly.
    manager.reconcile(vec![]).await.unwrap();
    assert!(manager.active_addr(0).await.is_none());
    assert!(tls_client_trusting(&cert_v2, "api.example.com", addr)
        .get(format!("https://api.example.com:{}/ping", addr.port()))
        .send()
        .await
        .is_err());

    // 4. Plain HTTP listener bind and shutdown_all on ephemeral port 0.
    manager
        .reconcile(vec![ListenerBinding {
            port: 0,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    let http_addr = manager.active_addr(0).await.unwrap();
    let resp = http_client_builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap()
        .get(format!("http://{http_addr}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");

    manager.shutdown_all().await;
    assert!(manager.active_addr(0).await.is_none());
}

#[tokio::test]
async fn reconcile_applies_sni_swap_and_healthy_binds_despite_occupied_port() {
    let cert_v1 = generate_self_signed("api.example.com", &["api.example.com"], 51);
    let cert_v2 = generate_self_signed("api.example.com", &["api.example.com"], 52);

    let router = Router::new().route("/ping", get(|| async { "pong" }));
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_secs(2),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);

    // Reserve the occupied port BEFORE selecting healthy ports so the OS
    // cannot hand `blocker` one of the released healthy ports.
    let blocker = StdTcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let occupied_port = blocker.local_addr().unwrap().port();

    // Bind initial HTTPS listener on an explicit port with cert_v1.
    let ports = pick_distinct_unused_ports(2);
    let https_port = ports[0];
    let new_http_port = ports[1];

    manager
        .reconcile(vec![ListenerBinding {
            port: https_port,
            protocol: ListenerProtocol::Https(SniTableConfig {
                certificates: BTreeMap::from([("api.example.com".to_owned(), cert_v1.clone())]),
                default: None,
            }),
        }])
        .await
        .unwrap();
    let https_addr = manager.active_addr(https_port).await.unwrap();

    // Reconcile rotates cert_v1 -> cert_v2 on https_port, tries to bind occupied_port
    // (listed BEFORE the healthy new port), and adds new_http_port.
    let err = manager
        .reconcile(vec![
            ListenerBinding {
                port: occupied_port,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port: https_port,
                protocol: ListenerProtocol::Https(SniTableConfig {
                    certificates: BTreeMap::from([("api.example.com".to_owned(), cert_v2.clone())]),
                    default: None,
                }),
            },
            ListenerBinding {
                port: new_http_port,
                protocol: ListenerProtocol::Http,
            },
        ])
        .await
        .unwrap_err();

    match err {
        ListenerError::BindErrors(errs) => {
            assert_eq!(errs.len(), 1);
            assert!(matches!(
                &errs[0],
                ListenerError::Bind { addr, .. } if addr.port() == occupied_port
            ));
        }
        other => panic!("expected BindErrors, got {other:?}"),
    }

    // Occupied port was not added to active set.
    assert!(manager.active_addr(occupied_port).await.is_none());

    // Existing HTTPS listener MUST serve the new rotated cert_v2 (and no longer cert_v1).
    assert_eq!(manager.active_addr(https_port).await, Some(https_addr));
    let resp = tls_client_trusting(&cert_v2, "api.example.com", https_addr)
        .get(format!("https://api.example.com:{https_port}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(tls_client_trusting(&cert_v1, "api.example.com", https_addr)
        .get(format!("https://api.example.com:{https_port}/ping"))
        .send()
        .await
        .is_err());

    // Healthy brand-new HTTP port MUST still be bound and serving.
    let new_http_addr = manager.active_addr(new_http_port).await.unwrap();
    let resp = http_client_builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap()
        .get(format!("http://{new_http_addr}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");

    drop(blocker);
    manager.shutdown_all().await;
}

#[tokio::test]
async fn concurrent_drain_signals_all_ports_simultaneously_and_avoids_serial_wait() {
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel::<()>();
    let hold_gate = Arc::new(Notify::new());

    let router = Router::new().route(
        "/hold",
        get({
            let hold_gate = Arc::clone(&hold_gate);
            move || {
                let entered_tx = entered_tx.clone();
                let hold_gate = Arc::clone(&hold_gate);
                async move {
                    let _ = entered_tx.send(());
                    hold_gate.notified().await;
                    "released"
                }
            }
        }),
    );

    let grace = Duration::from_secs(2);
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: grace,
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);

    let ports = pick_distinct_unused_ports(3);
    let (p1, p2, p3) = (ports[0], ports[1], ports[2]);
    manager
        .reconcile(vec![
            ListenerBinding {
                port: p1,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port: p2,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port: p3,
                protocol: ListenerProtocol::Http,
            },
        ])
        .await
        .unwrap();

    let addr1 = manager.active_addr(p1).await.unwrap();
    let addr2 = manager.active_addr(p2).await.unwrap();
    let addr3 = manager.active_addr(p3).await.unwrap();

    let client = http_client_builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    let (r1, r2, r3, (drain_elapsed, probe_elapsed)) = tokio::join!(
        client.get(format!("http://{addr1}/hold")).send(),
        client.get(format!("http://{addr2}/hold")).send(),
        client.get(format!("http://{addr3}/hold")).send(),
        async {
            for _ in 0..3 {
                tokio::time::timeout(Duration::from_secs(3), entered_rx.recv())
                    .await
                    .expect("request did not reach /hold handler")
                    .expect("entered channel closed");
            }

            let started = Instant::now();
            tokio::join!(
                async {
                    manager.shutdown_all().await;
                    started.elapsed()
                },
                async {
                    let deadline = Instant::now() + grace * 3 / 4;
                    while Instant::now() < deadline {
                        if manager.active_addr(p1).await.is_none()
                            && TcpStream::connect(addr2).await.is_err()
                            && TcpStream::connect(addr3).await.is_err()
                        {
                            return started.elapsed();
                        }
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    panic!(
                        "ports 2 and 3 did not immediately stop accepting new connections while port 1 drained"
                    );
                }
            )
        }
    );
    let _ = (r1, r2, r3);

    // All listeners must have dropped their sockets upfront while port 1 was still draining:
    // inside one grace, so a port that refuses only once port 1 drained still fails.
    assert!(
        probe_elapsed < grace * 3 / 4,
        "expected immediate refusal on ports 2 & 3, took {probe_elapsed:?}"
    );
    // Total drain across 3 ports must be ~1x grace (2s), far below sequential 3x (6s).
    assert!(
        drain_elapsed < grace * 2,
        "expected concurrent ~1x grace drain across 3 ports, took {drain_elapsed:?}"
    );
}

#[tokio::test]
async fn reconcile_concurrently_drains_removed_ports_without_holding_lock() {
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel::<()>();
    let hold_gate = Arc::new(Notify::new());

    let router = Router::new()
        .route("/ping", get(|| async { "pong" }))
        .route(
            "/hold",
            get({
                let hold_gate = Arc::clone(&hold_gate);
                move || {
                    let entered_tx = entered_tx.clone();
                    let hold_gate = Arc::clone(&hold_gate);
                    async move {
                        let _ = entered_tx.send(());
                        hold_gate.notified().await;
                        "released"
                    }
                }
            }),
        );

    let grace = Duration::from_secs(2);
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: grace,
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);

    let ports = pick_distinct_unused_ports(3);
    let (p1, p2, keep_port) = (ports[0], ports[1], ports[2]);
    manager
        .reconcile(vec![
            ListenerBinding {
                port: p1,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port: p2,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port: keep_port,
                protocol: ListenerProtocol::Http,
            },
        ])
        .await
        .unwrap();

    let addr1 = manager.active_addr(p1).await.unwrap();
    let addr2 = manager.active_addr(p2).await.unwrap();
    let keep_addr = manager.active_addr(keep_port).await.unwrap();

    let client = http_client_builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    let (r1, r2, (drain_elapsed, probe_elapsed)) = tokio::join!(
        client.get(format!("http://{addr1}/hold")).send(),
        client.get(format!("http://{addr2}/hold")).send(),
        async {
            for _ in 0..2 {
                tokio::time::timeout(Duration::from_secs(3), entered_rx.recv())
                    .await
                    .expect("request did not reach /hold handler")
                    .expect("entered channel closed");
            }

            let started = Instant::now();
            tokio::join!(
                async {
                    manager
                        .reconcile(vec![ListenerBinding {
                            port: keep_port,
                            protocol: ListenerProtocol::Http,
                        }])
                        .await
                        .unwrap();
                    started.elapsed()
                },
                async {
                    let deadline = Instant::now() + grace * 3 / 4;
                    while Instant::now() < deadline {
                        if manager.active_addr(p1).await.is_none()
                            && manager.active_addr(p2).await.is_none()
                            && manager.active_addr(keep_port).await == Some(keep_addr)
                            && TcpStream::connect(addr1).await.is_err()
                            && TcpStream::connect(addr2).await.is_err()
                        {
                            return started.elapsed();
                        }
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    panic!("removed ports did not release lock and refuse connections upfront");
                }
            )
        }
    );
    let _ = (r1, r2);

    // Inside one grace; the drain sits between one grace and the sequential 2x (4s).
    assert!(
        probe_elapsed < grace * 3 / 4,
        "expected immediate refusal and unlocked map during reconcile drain, took {probe_elapsed:?}"
    );
    assert!(
        drain_elapsed < grace * 3 / 2,
        "expected concurrent ~1x grace drain across 2 removed ports, took {drain_elapsed:?}"
    );

    let resp = client
        .get(format!("http://{keep_addr}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");

    manager.shutdown_all().await;
}

#[tokio::test]
async fn reconcile_live_protocol_change_https_to_http_on_same_port() {
    let cert = generate_self_signed("api.example.com", &["api.example.com"], 60);
    let router = Router::new().route("/ping", get(|| async { "pong" }));
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_secs(2),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);

    let port = pick_distinct_unused_ports(1)[0];

    // 1. Start HTTPS on port.
    manager
        .reconcile(vec![ListenerBinding {
            port,
            protocol: ListenerProtocol::Https(SniTableConfig {
                certificates: BTreeMap::from([("api.example.com".to_owned(), cert.clone())]),
                default: None,
            }),
        }])
        .await
        .unwrap();
    let addr = manager.active_addr(port).await.unwrap();
    assert_eq!(addr.port(), port);

    let resp = tls_client_trusting(&cert, "api.example.com", addr)
        .get(format!("https://api.example.com:{port}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");

    // 2. Directly switch HTTPS -> HTTP on the same port with NO intermediate empty reconcile.
    manager
        .reconcile(vec![ListenerBinding {
            port,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    assert_eq!(manager.active_addr(port).await, Some(addr));

    let resp = http_client_builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap()
        .get(format!("http://{addr}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");

    manager.shutdown_all().await;
}

#[tokio::test]
async fn reconcile_rejects_duplicate_port_without_mutating_active_listeners() {
    let router = Router::new().route("/ping", get(|| async { "pong" }));
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_secs(2),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);

    let port = pick_distinct_unused_ports(1)[0];
    manager
        .reconcile(vec![ListenerBinding {
            port,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    let addr = manager.active_addr(port).await.unwrap();

    let err = manager
        .reconcile(vec![
            ListenerBinding {
                port,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port,
                protocol: ListenerProtocol::Http,
            },
        ])
        .await
        .unwrap_err();
    assert!(matches!(err, ListenerError::DuplicatePort(p) if p == port));

    // Existing listener remains live and serving.
    assert_eq!(manager.active_addr(port).await, Some(addr));
    let resp = http_client_builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap()
        .get(format!("http://{addr}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    manager.shutdown_all().await;
}

#[tokio::test]
async fn shutdown_during_protocol_change_drain_leaves_port_closed() {
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel::<()>();
    let hold_gate = Arc::new(Notify::new());
    let router = Router::new().route(
        "/hold",
        get({
            let hold_gate = Arc::clone(&hold_gate);
            move || {
                let entered_tx = entered_tx.clone();
                let hold_gate = Arc::clone(&hold_gate);
                async move {
                    let _ = entered_tx.send(());
                    hold_gate.notified().await;
                    "released"
                }
            }
        }),
    );
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_millis(500),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);
    let cert = generate_self_signed("api.example.com", &["api.example.com"], 61);

    let port = pick_distinct_unused_ports(1)[0];
    manager
        .reconcile(vec![ListenerBinding {
            port,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    let addr = manager.active_addr(port).await.unwrap();

    let client = http_client_builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    let (_held, (change_result, ())) =
        tokio::join!(client.get(format!("http://{addr}/hold")).send(), async {
            tokio::time::timeout(Duration::from_secs(3), entered_rx.recv())
                .await
                .expect("request did not reach /hold handler")
                .expect("entered channel closed");
            tokio::join!(
                // The held request keeps the old HTTP listener draining.
                manager.reconcile(vec![ListenerBinding {
                    port,
                    protocol: ListenerProtocol::Https(SniTableConfig {
                        certificates: BTreeMap::from([("api.example.com".to_owned(), cert)]),
                        default: None,
                    }),
                }]),
                async {
                    let deadline = Instant::now() + Duration::from_millis(400);
                    while manager.active_addr(port).await.is_some() {
                        assert!(
                            Instant::now() < deadline,
                            "protocol change did not start draining"
                        );
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    manager.shutdown_all().await;
                    assert_eq!(manager.active_addr(port).await, None);
                    assert!(TcpStream::connect(addr).await.is_err());
                }
            )
        });
    change_result.unwrap();

    assert_eq!(manager.active_addr(port).await, None);
    assert!(TcpStream::connect(addr).await.is_err());
}

#[tokio::test]
async fn shutdown_signals_untouched_ports_immediately_during_reconcile_drain() {
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel::<()>();
    let hold_gate = Arc::new(Notify::new());
    let router = Router::new().route(
        "/hold",
        get({
            let hold_gate = Arc::clone(&hold_gate);
            move || {
                let entered_tx = entered_tx.clone();
                let hold_gate = Arc::clone(&hold_gate);
                async move {
                    let _ = entered_tx.send(());
                    hold_gate.notified().await;
                    "released"
                }
            }
        }),
    );
    let grace = Duration::from_secs(2);
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: grace,
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);
    let cert = generate_self_signed("api.example.com", &["api.example.com"], 62);

    let ports = pick_distinct_unused_ports(2);
    let (keep_port, change_port) = (ports[0], ports[1]);
    manager
        .reconcile(vec![
            ListenerBinding {
                port: keep_port,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port: change_port,
                protocol: ListenerProtocol::Http,
            },
        ])
        .await
        .unwrap();
    let keep_addr = manager.active_addr(keep_port).await.unwrap();
    let change_addr = manager.active_addr(change_port).await.unwrap();

    let client = http_client_builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    let (_h1, _h2, (reconcile_res, (probe_elapsed, shutdown_elapsed))) = tokio::join!(
        client.get(format!("http://{keep_addr}/hold")).send(),
        client.get(format!("http://{change_addr}/hold")).send(),
        async {
            for _ in 0..2 {
                tokio::time::timeout(Duration::from_secs(3), entered_rx.recv())
                    .await
                    .expect("request did not reach /hold handler")
                    .expect("entered channel closed");
            }
            tokio::join!(
                manager.reconcile(vec![
                    ListenerBinding {
                        port: keep_port,
                        protocol: ListenerProtocol::Http,
                    },
                    ListenerBinding {
                        port: change_port,
                        protocol: ListenerProtocol::Https(SniTableConfig {
                            certificates: BTreeMap::from([(
                                "api.example.com".to_owned(),
                                cert.clone(),
                            )]),
                            default: None,
                        }),
                    },
                ]),
                async {
                    let deadline = Instant::now() + grace * 3 / 4;
                    while manager.active_addr(change_port).await.is_some() {
                        assert!(
                            Instant::now() < deadline,
                            "protocol change did not start draining"
                        );
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    let started = Instant::now();
                    let ((), probe_elapsed) = tokio::join!(manager.shutdown_all(), async {
                        let probe_deadline = Instant::now() + grace * 3 / 4;
                        while Instant::now() < probe_deadline {
                            if TcpStream::connect(keep_addr).await.is_err() {
                                return started.elapsed();
                            }
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                        panic!("untouched port kept accepting connections during reconcile drain");
                    });
                    (probe_elapsed, started.elapsed())
                }
            )
        }
    );
    reconcile_res.unwrap();

    // Inside one grace; the shutdown sits between one grace and the 2x a drain
    // awaited behind the reconcile drain would take.
    assert!(
        probe_elapsed < grace * 3 / 4,
        "expected immediate refusal on untouched port, took {probe_elapsed:?}"
    );
    assert!(
        shutdown_elapsed < grace * 3 / 2,
        "expected ~1x grace drain overlap, took {shutdown_elapsed:?}"
    );
    assert_eq!(manager.active_addr(keep_port).await, None);
    assert_eq!(manager.active_addr(change_port).await, None);
    assert!(TcpStream::connect(keep_addr).await.is_err());
    assert!(TcpStream::connect(change_addr).await.is_err());
}

#[tokio::test]
async fn cancelled_shutdown_during_reconcile_drain_allows_rebind() {
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel::<()>();
    let hold_gate = Arc::new(Notify::new());
    let router = Router::new()
        .route("/ping", get(|| async { "pong" }))
        .route(
            "/hold",
            get({
                let hold_gate = Arc::clone(&hold_gate);
                move || {
                    let entered_tx = entered_tx.clone();
                    let hold_gate = Arc::clone(&hold_gate);
                    async move {
                        let _ = entered_tx.send(());
                        hold_gate.notified().await;
                        "released"
                    }
                }
            }),
        );
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_millis(500),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);
    let cert = generate_self_signed("api.example.com", &["api.example.com"], 63);

    let ports = pick_distinct_unused_ports(2);
    let (keep_port, change_port) = (ports[0], ports[1]);
    manager
        .reconcile(vec![
            ListenerBinding {
                port: keep_port,
                protocol: ListenerProtocol::Http,
            },
            ListenerBinding {
                port: change_port,
                protocol: ListenerProtocol::Http,
            },
        ])
        .await
        .unwrap();
    let keep_addr = manager.active_addr(keep_port).await.unwrap();
    let change_addr = manager.active_addr(change_port).await.unwrap();

    let client = http_client_builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    let (_held, reconcile_res) = tokio::join!(
        client.get(format!("http://{change_addr}/hold")).send(),
        async {
            tokio::time::timeout(Duration::from_secs(3), entered_rx.recv())
                .await
                .expect("request did not reach /hold handler")
                .expect("entered channel closed");
            tokio::join!(
                manager.reconcile(vec![
                    ListenerBinding {
                        port: keep_port,
                        protocol: ListenerProtocol::Http,
                    },
                    ListenerBinding {
                        port: change_port,
                        protocol: ListenerProtocol::Https(SniTableConfig {
                            certificates: BTreeMap::from([(
                                "api.example.com".to_owned(),
                                cert.clone(),
                            )]),
                            default: None,
                        }),
                    },
                ]),
                async {
                    let deadline = Instant::now() + Duration::from_millis(400);
                    while manager.active_addr(change_port).await.is_some() {
                        assert!(
                            Instant::now() < deadline,
                            "protocol change did not start draining"
                        );
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    // Cancel shutdown_all while it awaits `lifecycle`.
                    let timed_out =
                        tokio::time::timeout(Duration::from_millis(50), manager.shutdown_all())
                            .await;
                    assert!(
                        timed_out.is_err(),
                        "expected shutdown_all to time out while reconcile drains"
                    );
                    assert_eq!(manager.active_addr(keep_port).await, None);
                }
            )
        }
    );
    reconcile_res.0.unwrap();

    // Verify `change_port` completed its HTTPS rebind before the next reconcile removes it.
    assert_eq!(manager.active_addr(change_port).await, Some(change_addr));
    let tls_client = tls_client_trusting(&cert, "api.example.com", change_addr);
    let tls_resp = tls_client
        .get(format!("https://api.example.com:{change_port}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(tls_resp.status(), 200);
    assert_eq!(tls_resp.text().await.unwrap(), "pong");

    // A subsequent same-protocol reconcile must reopen `keep_port` instead of
    // treating the drained/cancelled listener as still active.
    manager
        .reconcile(vec![ListenerBinding {
            port: keep_port,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    assert_eq!(manager.active_addr(keep_port).await, Some(keep_addr));
    let resp = client
        .get(format!("http://{keep_addr}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");

    manager.shutdown_all().await;
}

#[test]
fn wildcard_entry_does_not_shadow_default_for_multi_label_subdomain() {
    let wildcard = generate_self_signed("*.example.com", &["*.example.com"], 70);
    let default_cert = generate_self_signed("a.b.example.com", &["a.b.example.com"], 71);

    let resolver = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([("*.example.com".to_owned(), wildcard.clone())]),
        default: Some(default_cert.clone()),
    })
    .unwrap();

    // Single-label subdomain matches `*.example.com`.
    assert_eq!(
        resolver
            .resolve_hostname(Some("b.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&wildcard).as_slice()
    );
    // Multi-label subdomain is NOT covered by `*.example.com` and must fall
    // through to the default certificate.
    assert_eq!(
        resolver
            .resolve_hostname(Some("a.b.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        leaf_der(&default_cert).as_slice()
    );
}

#[test]
fn trailing_dot_dns_san_and_malformed_intermediate_der_are_rejected() {
    let valid = generate_self_signed("*.example.com", &["*.example.com"], 72);
    let valid_leaf = leaf_der(&valid);
    let resolver = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([("*.example.com".to_owned(), valid.clone())]),
        default: None,
    })
    .unwrap();

    // A certificate whose only SAN has a trailing dot must fail validation
    // (rustls-webpki rejects it on clients), leaving the previous cert active.
    let dotted = generate_self_signed("*.EXAMPLE.COM.", &["*.EXAMPLE.COM."], 73);
    let err = resolver
        .update(&SniTableConfig {
            certificates: BTreeMap::from([("*.example.com".to_owned(), dotted)]),
            default: None,
        })
        .unwrap_err();
    assert!(
        matches!(err, ListenerError::CertificateHostnameMismatch(_)),
        "expected CertificateHostnameMismatch for trailing-dot SAN, got {err:?}"
    );
    assert_eq!(
        resolver
            .resolve_hostname(Some("api.example.com"))
            .unwrap()
            .cert[0]
            .as_ref(),
        valid_leaf.as_slice()
    );

    // Valid leaf + valid second certificate succeeds.
    let mut valid_chain = valid.clone();
    valid_chain.cert_pem.extend_from_slice(&valid.cert_pem);
    resolver
        .update(&SniTableConfig {
            certificates: BTreeMap::from([("*.example.com".to_owned(), valid_chain)]),
            default: None,
        })
        .unwrap();
    let expected_chain: Vec<Vec<u8>> = resolver
        .resolve_hostname(Some("api.example.com"))
        .unwrap()
        .cert
        .iter()
        .map(|c| c.as_ref().to_vec())
        .collect();
    assert_eq!(expected_chain.len(), 2);

    // Valid leaf + corrupted intermediate DER PEM block must fail eagerly at
    // update time and keep the previous full certificate chain active.
    let mut bad_chain = valid;
    bad_chain
        .cert_pem
        .extend_from_slice(b"\n-----BEGIN CERTIFICATE-----\nAQIDBA==\n-----END CERTIFICATE-----\n");
    let err = resolver
        .update(&SniTableConfig {
            certificates: BTreeMap::from([("*.example.com".to_owned(), bad_chain)]),
            default: None,
        })
        .unwrap_err();
    assert!(
        matches!(err, ListenerError::InvalidCertificatePem(_)),
        "expected InvalidCertificatePem for corrupted intermediate, got {err:?}"
    );
    let retained_chain: Vec<Vec<u8>> = resolver
        .resolve_hostname(Some("api.example.com"))
        .unwrap()
        .cert
        .iter()
        .map(|c| c.as_ref().to_vec())
        .collect();
    assert_eq!(retained_chain, expected_chain);
}

#[tokio::test]
async fn cancelling_shutdown_all_preserves_graceful_drain_of_inflight_request() {
    let gate = Arc::new(Notify::new());
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel();
    let hold_gate = Arc::clone(&gate);
    let router = Router::new().route(
        "/hold",
        get(move || {
            let hold_gate = Arc::clone(&hold_gate);
            let entered_tx = entered_tx.clone();
            async move {
                let _ = entered_tx.send(());
                hold_gate.notified().await;
                "drained-ok"
            }
        }),
    );
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_secs(3),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);
    let port = pick_distinct_unused_ports(1)[0];
    manager
        .reconcile(vec![ListenerBinding {
            port,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    let addr = manager.active_addr(port).await.unwrap();

    let client = http_client_builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    let (resp_res, ()) = tokio::join!(client.get(format!("http://{addr}/hold")).send(), async {
        tokio::time::timeout(Duration::from_secs(3), entered_rx.recv())
            .await
            .expect("request did not enter /hold")
            .expect("channel closed");
        // Cancel shutdown_all before the in-flight request completes; the
        // listener must keep draining gracefully instead of aborting on drop,
        // and a subsequent shutdown_all must still wait on that pending drain.
        let timed_out =
            tokio::time::timeout(Duration::from_millis(50), manager.shutdown_all()).await;
        assert!(timed_out.is_err());
        let second_timed_out =
            tokio::time::timeout(Duration::from_millis(50), manager.shutdown_all()).await;
        assert!(
            second_timed_out.is_err(),
            "subsequent shutdown_all must still await pending drains"
        );
        gate.notify_waiters();
    });
    let resp = resp_res.expect("in-flight request should finish during graceful drain");
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "drained-ok");
    // Once the in-flight request finishes, shutdown_all completes cleanly.
    tokio::time::timeout(Duration::from_secs(3), manager.shutdown_all())
        .await
        .expect("shutdown_all should finish once pending drain exits");
}

#[test]
fn leading_dot_sni_and_single_label_wildcard_san_are_excluded() {
    let wildcard_cert = generate_self_signed("*.example.com", &["*.example.com"], 701);
    let default_cert = generate_self_signed("fallback.internal", &["fallback.internal"], 702);
    let default_leaf = parse_certified_key(&default_cert).unwrap().cert[0]
        .as_ref()
        .to_vec();

    let resolver = DynamicSniResolver::from_config(&SniTableConfig {
        certificates: BTreeMap::from([("*.example.com".to_owned(), wildcard_cert)]),
        default: Some(default_cert),
    })
    .unwrap();

    // Leading-dot SNI must skip named/wildcard lookup and fall back to default
    // even when a matching wildcard exists.
    for leading_dot in [".example.com", ".api.example.com"] {
        assert_eq!(
            resolver.resolve_hostname(Some(leading_dot)).unwrap().cert[0].as_ref(),
            default_leaf.as_slice(),
            "leading-dot SNI {leading_dot} should fall back to default"
        );
    }

    // Single-label wildcard SAN (`*.com`) must fail closed for both exact
    // pattern `api.com` and wildcard pattern `*.com`.
    let single_label_wildcard = generate_self_signed("*.com", &["*.com"], 703);
    for pattern in ["api.com", "*.com"] {
        let err = DynamicSniResolver::from_config(&SniTableConfig {
            certificates: BTreeMap::from([(pattern.to_owned(), single_label_wildcard.clone())]),
            default: None,
        })
        .unwrap_err();
        assert!(
            matches!(err, ListenerError::CertificateHostnameMismatch(_)),
            "expected CertificateHostnameMismatch for pattern {pattern}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn reconcile_reclaiming_retiring_ephemeral_port_drains_then_binds() {
    let router = Router::new().route("/ping", get(|| async { "pong" }));
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_secs(2),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);
    manager
        .reconcile(vec![ListenerBinding {
            port: 0,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    let ephemeral_port = manager.active_addr(0).await.unwrap().port();

    // Retire port 0 and immediately claim its OS-assigned port explicitly in
    // the same reconcile.
    manager
        .reconcile(vec![ListenerBinding {
            port: ephemeral_port,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    assert_eq!(
        manager.active_addr(ephemeral_port).await.unwrap().port(),
        ephemeral_port
    );
    assert!(manager.active_addr(0).await.is_none());
    let client = http_client_builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();
    let resp = client
        .get(format!("http://127.0.0.1:{ephemeral_port}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");
    manager.shutdown_all().await;
}

#[tokio::test]
async fn reconcile_waits_for_pending_drain_before_rebinding_same_port() {
    let gate = Arc::new(Notify::new());
    let (entered_tx, mut entered_rx) = mpsc::unbounded_channel();
    let hold_gate = Arc::clone(&gate);
    let router = Router::new()
        .route("/ping", get(|| async { "pong" }))
        .route(
            "/hold",
            get(move || {
                let hold_gate = Arc::clone(&hold_gate);
                let entered_tx = entered_tx.clone();
                async move {
                    let _ = entered_tx.send(());
                    hold_gate.notified().await;
                    "held-ok"
                }
            }),
        );
    let cfg = ListenerSetConfig {
        bind_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
        graceful_shutdown_timeout: Duration::from_secs(2),
        ..ListenerSetConfig::default()
    };
    let manager = ListenerManager::new(router, cfg);
    let port = pick_distinct_unused_ports(1)[0];
    manager
        .reconcile(vec![ListenerBinding {
            port,
            protocol: ListenerProtocol::Http,
        }])
        .await
        .unwrap();
    let addr = manager.active_addr(port).await.unwrap();
    let client = http_client_builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    let (held_res, retry_res) =
        tokio::join!(client.get(format!("http://{addr}/hold")).send(), async {
            tokio::time::timeout(Duration::from_secs(3), entered_rx.recv())
                .await
                .expect("request did not reach /hold")
                .expect("channel closed");
            // Cancel a removing reconcile while the listener is still draining.
            let timed_out =
                tokio::time::timeout(Duration::from_millis(50), manager.reconcile(vec![])).await;
            assert!(timed_out.is_err());

            // Retry binding the same port while the old listener is still
            // draining, then release the held request so the drain finishes.
            let (rebind, ()) = tokio::join!(
                manager.reconcile(vec![ListenerBinding {
                    port,
                    protocol: ListenerProtocol::Http,
                }]),
                async {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    gate.notify_waiters();
                }
            );
            rebind
        });
    assert_eq!(held_res.unwrap().text().await.unwrap(), "held-ok");
    retry_res.expect("reconcile retrying a port with a pending drain must wait and succeed");
    assert_eq!(manager.active_addr(port).await, Some(addr));
    let resp = client
        .get(format!("http://{addr}/ping"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), "pong");
    manager.shutdown_all().await;
}
