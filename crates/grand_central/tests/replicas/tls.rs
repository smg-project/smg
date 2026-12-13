use std::{
    ffi::OsStr,
    fs,
    net::{IpAddr, SocketAddr},
};

use axum::{body::Body, routing::post, Router};
use rcgen::{BasicConstraints, CertificateParams, CertifiedIssuer, DnType, IsCa, KeyPair};
use rustls::crypto::ring;
use smg_grand_central::service::proto::{self, replica_frame::Frame};
use tempfile::TempDir;
use tokio::{task::JoinSet, time::timeout};
use tokio_stream::{iter, pending, StreamExt as _};
use tonic::{
    transport::{
        server::TcpIncoming, Certificate, Channel, ClientTlsConfig, Endpoint, Identity, Server,
        ServerTlsConfig,
    },
    Code, Status,
};

use super::{
    document, first_of_the_pair, loopback_alias, mock_engine, net, pair, reads, replicas, series,
    stating, through_the_door, ElectionSettings, GrandCentralClient, Lease, Replica, Slice, CASE,
    CHANGED, DOCUMENT, LEADER, LEADER_ID, NUMBERS, OPERATOR, ROOM, STANDBY, SYNCED,
};

const STANDBY_ID: &str = "fleet-standby";
const OFF: &str = "smg_grand_central_replication_off";
const GENERATION: &str = "smg_policy_spec_generation";

fn authority() -> CertifiedIssuer<'static, KeyPair> {
    let mut params = CertificateParams::default();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params
        .distinguished_name
        .push(DnType::CommonName, "replica authority");
    CertifiedIssuer::self_signed(params, KeyPair::generate().expect("a key")).expect("a CA")
}

fn issue(issuer: &CertifiedIssuer<'_, KeyPair>, names: Vec<String>) -> (String, String) {
    let key = KeyPair::generate().expect("a key");
    let cert = CertificateParams::new(names)
        .expect("alternative names")
        .signed_by(&key, issuer)
        .expect("a certificate");
    (cert.pem(), key.serialize_pem())
}

struct Pair {
    dir: TempDir,
    issuer: CertifiedIssuer<'static, KeyPair>,
}

impl Pair {
    fn new() -> Self {
        let _ = ring::default_provider().install_default();
        let dir = replicas::lease_dir();
        let issuer = authority();
        fs::write(dir.path().join("ca.pem"), issuer.pem()).expect("the CA");
        Self { dir, issuer }
    }

    fn start(&self, place: Option<(IpAddr, u16)>, names: Vec<String>) -> Replica {
        let (id, file) = if matches!(place, Some((STANDBY, _))) {
            (STANDBY_ID, "standby.yaml")
        } else {
            (LEADER_ID, "leader.yaml")
        };
        let dir = self.dir.path();
        let lease = dir.join("lease");
        let spec = dir.join(file);
        fs::write(&spec, DOCUMENT).expect("the first policy");
        let ca = dir.join("ca.pem");
        let cert = dir.join(format!("{id}.pem"));
        let key = dir.join(format!("{id}.key"));
        let (chain, secret) = issue(&self.issuer, names);
        fs::write(&cert, chain).expect("the replica's certificate");
        fs::write(&key, secret).expect("the replica's key");
        let flags = [
            OsStr::new("--spec-file"),
            spec.as_os_str(),
            OsStr::new("--identity-as-told"),
            OsStr::new("control"),
            OsStr::new("--tls-cert"),
            cert.as_os_str(),
            OsStr::new("--tls-key"),
            key.as_os_str(),
            OsStr::new("--replication-client-ca"),
            ca.as_os_str(),
        ];
        match place {
            None => first_of_the_pair(&lease, &flags).0,
            Some(address) => Replica::start_on(
                id,
                address,
                Lease::File(&lease),
                ElectionSettings::default(),
                &flags,
            )
            .expect("the standby starts"),
        }
    }

    fn endpoint(&self, address: SocketAddr, identity: Option<Identity>) -> Endpoint {
        let mut tls =
            ClientTlsConfig::new().ca_certificate(Certificate::from_pem(self.issuer.pem()));
        if let Some(identity) = identity {
            tls = tls.identity(identity);
        }
        Endpoint::from_shared(format!("https://{address}"))
            .expect("a URI")
            .connect_timeout(ROOM)
            .timeout(ROOM)
            .tls_config(tls.timeout(ROOM))
            .expect("TLS")
    }

    async fn control(&self, replica: &Replica) -> GrandCentralClient<Channel> {
        let channel = self.endpoint(replica.control, None).connect().await;
        GrandCentralClient::new(channel.expect("the control listener accepts"))
    }
}

fn names(host: IpAddr, id: &str) -> Vec<String> {
    vec![host.to_string(), id.to_owned()]
}

async fn check_readiness(replica: &Replica, expected: (u16, &str)) {
    let (status, body) = net::http_get(replica.admin, "/readiness")
        .await
        .expect("a readiness probe");
    assert_eq!((status, body.as_str()), expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_standby_can_upgrade_before_its_leader_recognizes_certificate_identities() {
    if !loopback_alias::answers_or_skip(STANDBY, "a_standby_can_upgrade_before_its_leader") {
        return;
    }
    let case = async {
        let pair = Pair::new();
        let mut old = Replica::start(
            "old-leader",
            Lease::File(&pair.dir.path().join("lease")),
            ElectionSettings::default(),
            0,
        )
        .expect("a lease holder");
        assert!(old.logs(|r| r.logged("leading")).await);

        // The old listener accepts the client certificate but places no principal on Replicate.
        let incoming = pair::ports(LEADER)
            .take(NUMBERS)
            .filter(|&port| pair::free(STANDBY, port).expect("the standby's port"))
            .find_map(|port| TcpIncoming::bind(SocketAddr::new(LEADER, port)).ok())
            .expect("a replication port");
        let port = incoming.local_addr().expect("the bound address").port();
        let (cert, key) = issue(&pair.issuer, vec![LEADER.to_string()]);
        let tls = ServerTlsConfig::new()
            .identity(Identity::from_pem(cert, key))
            .client_ca_root(Certificate::from_pem(pair.issuer.pem()));
        let legacy = Router::new().route(
            "/smg.policy.v1.GrandCentral/Replicate",
            post(|| async {
                Status::unauthenticated("the call has no principal").into_http::<Body>()
            }),
        );
        let mut serving = JoinSet::new();
        serving.spawn(
            Server::builder()
                .tls_config(tls)
                .expect("mutual TLS")
                .add_routes(legacy.into())
                .serve_with_incoming(incoming),
        );

        let address = Some((STANDBY, port));
        let mut early = pair.start(address, names(STANDBY, STANDBY_ID));
        let refused = |r: &Replica| {
            r.logged("not ready: the standby is not synced with its leader")
                && r.log()
                    .contains("Unauthenticated: the call has no principal")
        };
        assert!(early.logs(refused).await, "{}", early.log());
        assert_eq!(series(&early, OFF).await, Ok(0.0));
        assert_eq!(series(&early, SYNCED).await, Ok(0.0));
        check_readiness(
            &early,
            (503, r#"{"status":"not ready","reason":"syncing"}"#),
        )
        .await;
        early.terminate().expect("stop the early upgrade");
        assert!(early.exited().expect("the early standby stops").success());

        let staged = pair.start(address, vec![STANDBY.to_string()]);
        assert!(staged.logs(|r| r.logged("ready")).await, "{}", staged.log());
        assert_eq!(series(&staged, OFF).await, Ok(1.0));
        assert_eq!(series(&staged, SYNCED).await, Ok(0.0));
        let ready = (200, r#"{"status":"ready","role":"follower"}"#);
        check_readiness(&staged, ready).await;

        old.terminate().expect("stop the old leader");
        assert!(old.exited().expect("the old leader stops").success());
        serving.shutdown().await;
        assert!(staged.logs(|r| r.logged("leading")).await);
        let upgraded = pair.start(Some((LEADER, port)), names(LEADER, LEADER_ID));
        assert!(reads(&upgraded, SYNCED, 1.0).await, "{}", upgraded.log());
        assert_eq!(series(&upgraded, OFF).await, Ok(0.0));
        check_readiness(&upgraded, ready).await;
    };
    timeout(CASE, Box::pin(case))
        .await
        .expect("the rollout ends");
}

#[tokio::test]
async fn replication_checks_the_authority_and_the_name_in_the_standbys_certificate() {
    if !loopback_alias::answers_or_skip(STANDBY, "replication_checks_the_authority") {
        return;
    }
    let pair = Pair::new();
    let leader = pair.start(None, names(LEADER, LEADER_ID));
    assert!(leader.logs(|r| r.logged("policy spec applied")).await);
    let identity = |issuer: &CertifiedIssuer<'_, KeyPair>| {
        let (cert, key) = issue(issuer, vec![STANDBY_ID.to_owned()]);
        Identity::from_pem(cert, key)
    };
    for client in [None, Some(identity(&authority()))] {
        let endpoint = pair.endpoint(leader.replication, client);
        if let Ok(channel) = endpoint.connect().await {
            let mut peer = GrandCentralClient::new(channel);
            assert!(peer.leader(proto::LeaderRequest::default()).await.is_err());
        }
    }
    let endpoint = pair.endpoint(leader.replication, Some(identity(&pair.issuer)));
    let mut peer = GrandCentralClient::new(endpoint.connect().await.expect("a trusted peer"));
    let hello = |id: &str| {
        let mut hello = proto::ReplicaHello::default();
        id.clone_into(&mut hello.replica_id);
        let mut frame = proto::ReplicaFrame::default();
        frame.frame = Some(Frame::Hello(hello));
        iter([frame]).chain(pending())
    };
    let denied = pair
        .control(&leader)
        .await
        .replicate(stating(hello(OPERATOR)))
        .await
        .expect_err("the control listener cannot serve Replicate");
    assert_eq!(denied.code(), Code::PermissionDenied);
    let refused = peer
        .replicate(stating(hello(OPERATOR)))
        .await
        .expect_err("the header and hello cannot name another replica");
    assert_eq!(refused.code(), Code::Unauthenticated);
    let mut batches = peer
        .replicate(hello(STANDBY_ID))
        .await
        .expect("the certificate names the standby without a header")
        .into_inner();
    timeout(ROOM, batches.message())
        .await
        .expect("a first batch")
        .expect("the stream stays open")
        .expect("the leader sends its log");
}

#[tokio::test]
async fn a_standby_reports_the_certificate_error_for_the_wrong_leader_host() {
    if !loopback_alias::answers_or_skip(STANDBY, "a_standby_reports_the_certificate_error") {
        return;
    }
    let case = async {
        let pair = Pair::new();
        let leader = pair.start(None, names(STANDBY, LEADER_ID));
        assert!(leader.logs(|r| r.logged("policy spec applied")).await);
        let standby = pair.start(
            Some((STANDBY, leader.replication.port())),
            names(STANDBY, STANDBY_ID),
        );
        let mismatch = |replica: &Replica| {
            replica
                .log()
                .lines()
                .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                .any(|entry| {
                    entry["level"] == "WARN"
                        && entry["fields"]["why"].as_str().is_some_and(|why| {
                            why.starts_with("the dial failed:")
                                && why.contains("certificate not valid for name")
                        })
                })
        };
        assert!(standby.logs(mismatch).await, "{}", standby.log());
        assert_eq!(series(&standby, OFF).await, Ok(0.0));
        assert_eq!(series(&standby, SYNCED).await, Ok(0.0));
    };
    timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_synced_tls_standby_keeps_the_workers_and_generation_when_the_leader_is_killed() {
    if !loopback_alias::answers_or_skip(STANDBY, "a_synced_tls_standby") {
        return;
    }
    let case = async {
        let pair = Pair::new();
        let mut leader = pair.start(None, names(LEADER, LEADER_ID));
        assert!(leader.logs(|r| r.logged("policy spec applied")).await);
        assert_eq!(series(&leader, OFF).await, Ok(0.0));
        let mut standby = pair.start(
            Some((STANDBY, leader.replication.port())),
            names(STANDBY, STANDBY_ID),
        );
        assert!(reads(&standby, SYNCED, 1.0).await, "{}", standby.log());
        assert_eq!(series(&standby, OFF).await, Ok(0.0));
        assert!(reads(&standby, GENERATION, 1.0).await);

        let mut control = pair.control(&leader).await;
        let (engine, _stop) = mock_engine(1).await.expect("a worker");
        let worker = through_the_door(&mut control, engine)
            .await
            .expect("the leader registers the worker");
        fs::write(pair.dir.path().join("leader.yaml"), CHANGED)
            .expect("the leader's second policy");
        assert!(reads(&leader, GENERATION, 2.0).await);
        assert!(reads(&standby, GENERATION, 2.0).await);

        let mut follower = pair.control(&standby).await;
        let before = follower
            .leader(proto::LeaderRequest::default())
            .await
            .expect("the standby names the leader")
            .into_inner();
        assert!(before.synced && !before.is_leader);
        assert_eq!(before.controller_id, leader.id);

        leader.kill().expect("SIGKILL");
        leader.exited().expect("the leader is gone");
        assert!(
            standby.logs(|r| r.logged("leading")).await,
            "{}",
            standby.log()
        );
        let after = follower
            .leader(proto::LeaderRequest::default())
            .await
            .expect("the new leader names itself")
            .into_inner();
        assert!(after.is_leader && after.term > before.term);
        assert_eq!(after.controller_id, standby.id);
        let mut ask = proto::SnapshotRequest::default();
        ask.slices = vec![Slice::Workers.into(), Slice::Spec.into()];
        let held = follower
            .get_snapshot(stating(ask))
            .await
            .expect("the new leader answers")
            .into_inner();
        assert_eq!(held.controller_id, standby.id);
        assert_eq!(held.term, after.term);
        assert_eq!(held.workers.len(), 1);
        assert_eq!(held.workers[0].id, worker);
        assert_eq!(held.workers[0].url, format!("http://{engine}"));
        assert_eq!(held.generation, 2);
        assert_eq!(held.spec.expect("the spec").generation, 2);
        let policy = document(&mut follower)
            .await
            .expect("the new leader's policy");
        assert_eq!(policy.document, CHANGED.as_bytes());
        standby.terminate().expect("stop the new leader");
        assert!(standby.exited().expect("the new leader stops").success());
    };
    timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}
