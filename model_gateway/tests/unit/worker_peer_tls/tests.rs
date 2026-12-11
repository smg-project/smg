//! The start of the rules of `grpcs://` workers: the starts that are
//! refused, and the one that has nothing to start. A start that passes sets
//! the dial of the whole process, so it is tested where a process is the
//! test's own: with the gateway's `grpcs://` routing tests.

use super::WorkerPeerRules;
use crate::config::{PeerRules, RouterConfig, WorkerTlsCaSource, WorkerTlsSourcePaths};

/// A configuration whose three TLS files are under `directory`, with
/// `names` as the names of its workers.
fn config_with(directory: &std::path::Path, names: &[&str]) -> RouterConfig {
    let path = |name: &str| directory.join(name).to_string_lossy().into_owned();
    RouterConfig {
        worker_tls_source_paths: Some(Box::new(WorkerTlsSourcePaths {
            client_cert_path: Some(path("client.pem")),
            client_key_path: Some(path("client-key.pem")),
            ca_certs: vec![WorkerTlsCaSource::new(path("ca.pem"), b"ca")],
            peer_rules: PeerRules {
                names: names.iter().map(|name| (*name).to_string()).collect(),
                ..PeerRules::default()
            },
        })),
        ..RouterConfig::default()
    }
}

#[tokio::test]
async fn a_configuration_without_the_dial_starts_no_rules() {
    let plain = WorkerPeerRules::start(&RouterConfig::default()).expect("nothing to start");
    assert!(plain.is_none());

    // The three files without a name are the HTTP workers' mTLS alone.
    let directory = tempfile::tempdir().expect("a directory");
    let no_name = WorkerPeerRules::start(&config_with(directory.path(), &[]))
        .expect("nothing to start without a name");
    assert!(no_name.is_none());
}

#[tokio::test]
async fn files_that_do_not_read_refuse_the_start() {
    let directory = tempfile::tempdir().expect("a directory");
    let config = config_with(directory.path(), &["spiffe://example/engine/{model}"]);

    let missing = WorkerPeerRules::start(&config).expect_err("no file is there");
    assert!(
        missing.starts_with("the TLS files of grpcs:// workers: "),
        "{missing}"
    );
    assert!(missing.contains("client.pem"), "{missing}");

    for name in ["client.pem", "client-key.pem", "ca.pem"] {
        std::fs::write(directory.path().join(name), b"no certificate").expect("a file");
    }
    let unreadable = WorkerPeerRules::start(&config).expect_err("no file holds a certificate");
    assert!(
        unreadable.starts_with("the TLS files of grpcs:// workers: "),
        "{unreadable}"
    );
}

#[tokio::test]
async fn a_name_that_is_no_rule_refuses_the_start() {
    let directory = tempfile::tempdir().expect("a directory");
    let config = config_with(directory.path(), &["spiffe://example/*/engine"]);
    let refused = WorkerPeerRules::start(&config).expect_err("a star inside the name");
    assert!(refused.starts_with("--worker-peer-names: "), "{refused}");
}
