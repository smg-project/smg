//! The registration and removal data's cases.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use wfaas::WorkflowError;

use super::{
    DpInfo, WorkerKind, WorkerList, WorkerRegistrationWorkflowData, WorkerRemovalRequest,
    WorkerRemovalWorkflowData,
};
use crate::{
    identity::basic::ConnectionMode,
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    model_card::ModelCard,
    test_support::WorkerRegistry,
    worker::WorkerSpec,
    workflow::host::{testing::RegistryHost, WorkflowHost},
};

/// A registration with every saved field filled, one entry a map so that its
/// saved text is stable.
fn registration() -> WorkerRegistrationWorkflowData<RegistryHost> {
    WorkerRegistrationWorkflowData {
        config: WorkerSpec::new("http://worker-a:8000"),
        registration_mode: WorkerRegistrationMode::ReplaceById {
            worker_id: "w-1".to_string(),
            expected_revision: 7,
        },
        asker: WorkerJobAsker::Api,
        worker_kind: Some(WorkerKind::Local),
        connection_mode: Some(ConnectionMode::Grpc),
        http2: Some(true),
        http_client_handle: None,
        http_request_base_url: None,
        expected_pool_tls_digest: None,
        pool_tls_policy_guard: None,
        http_client_slot: None,
        detected_runtime_type: Some("runtime-a".to_string()),
        discovered_labels: HashMap::from([("model_id".to_string(), "model-a".to_string())]),
        dp_info: Some(DpInfo {
            dp_size: 2,
            model_id: "model-a".to_string(),
        }),
        host_notes: (),
        model_cards: vec![ModelCard::new("model-a")],
        workers: Some(WorkerList {
            worker_urls: vec!["http://worker-a:8000".to_string()],
        }),
        final_labels: HashMap::from([("tier".to_string(), "a".to_string())]),
        host: None,
        actual_workers: None,
    }
}

fn host() -> Arc<RegistryHost> {
    Arc::new(RegistryHost {
        worker_registry: Arc::new(WorkerRegistry::new()),
    })
}

#[test]
fn the_held_client_is_handed_before_the_host_is_asked() {
    let mut data = registration();
    let held = host()
        .worker_client_cache()
        .get(&data.config.http_pool, true)
        .unwrap();
    data.http_client_handle = Some(Arc::clone(&held));

    // No host stands on the data: the held client answers by itself.
    let client = data.http_client("a_step").unwrap();

    assert!(Arc::ptr_eq(&client, &held));
}

#[test]
fn a_registration_read_back_takes_its_client_from_the_hosts_cache() {
    let mut data = registration();
    data.host = Some(host());

    let first = data.http_client("a_step").unwrap();
    let second = data.http_client("a_step").unwrap();

    // One cache, one pool configuration, one HTTP version: one client.
    assert!(Arc::ptr_eq(&first, &second));
}

#[test]
fn a_registration_with_no_host_and_no_held_client_fails_naming_the_host() {
    let data = registration();

    let error = data.http_client("a_step").unwrap_err();

    assert!(matches!(error, WorkflowError::ContextValueNotFound(name) if name == "host"));
}

const SAVED_REGISTRATION: &str = concat!(
    r#"{"config":{"url":"http://worker-a:8000","worker_type":"regular","connection_mode":"http","runtime_type":"unspecified","priority":50,"cost":1.0,"max_connection_attempts":20}"#,
    r#","registration_mode":{"ReplaceById":{"worker_id":"w-1","expected_revision":7}}"#,
    r#","asker":"Api""#,
    r#","worker_kind":"Local""#,
    r#","connection_mode":"grpc""#,
    r#","http2":true"#,
    r#","detected_runtime_type":"runtime-a""#,
    r#","discovered_labels":{"model_id":"model-a"}"#,
    r#","dp_info":{"dp_size":2,"model_id":"model-a"}"#,
    r#","model_cards":[{"id":"model-a","model_type":["chat","completions","responses","tools"]}]"#,
    r#","workers":{"worker_urls":["http://worker-a:8000"]}"#,
    r#","final_labels":{"tier":"a"}}"#,
);

#[test]
fn a_saved_registration_reads_back_with_its_asker() {
    assert_eq!(
        serde_json::to_string(&registration()).unwrap(),
        SAVED_REGISTRATION
    );

    // What was saved reads back whole, and what is never saved comes back
    // empty.
    let read: WorkerRegistrationWorkflowData<RegistryHost> =
        serde_json::from_str(SAVED_REGISTRATION).unwrap();
    assert_eq!(serde_json::to_string(&read).unwrap(), SAVED_REGISTRATION);
    assert_eq!(read.asker, WorkerJobAsker::Api);
    assert_eq!(read.clone().asker, WorkerJobAsker::Api);
    assert!(read.host.is_none());
    assert!(read.actual_workers.is_none());
    assert!(read.http_client_handle.is_none());
    assert!(read.http_request_base_url.is_none());
}

const SAVED_REMOVAL: &str = concat!(
    r#"{"config":{"url":"http://worker-a:8000","expected_revisions":{"w-1":7}},"asker":"Health","#,
    r#""workers_to_remove":null,"worker_urls":[],"affected_models":[]}"#,
);

#[test]
fn a_saved_removal_reads_back_with_its_asker() {
    let data: WorkerRemovalWorkflowData<RegistryHost> = WorkerRemovalWorkflowData {
        config: WorkerRemovalRequest {
            url: "http://worker-a:8000".to_string(),
            expected_revisions: Some(HashMap::from([("w-1".to_string(), Some(7))])),
        },
        asker: WorkerJobAsker::Health,
        workers_to_remove: None,
        worker_urls: Vec::new(),
        affected_models: Default::default(),
        host: Some(host()),
        actual_workers_to_remove: None,
        drained_workers: Vec::new(),
        removed_workers: Vec::new(),
    };

    assert_eq!(serde_json::to_string(&data).unwrap(), SAVED_REMOVAL);
    let read: WorkerRemovalWorkflowData<RegistryHost> =
        serde_json::from_str(SAVED_REMOVAL).unwrap();
    assert_eq!(serde_json::to_string(&read).unwrap(), SAVED_REMOVAL);
    assert_eq!(read.asker, WorkerJobAsker::Health);
    assert_eq!(read.clone().asker, WorkerJobAsker::Health);
    assert!(read.host.is_none());
}

#[test]
fn saved_worker_data_without_an_asker_is_refused() {
    let registration = SAVED_REGISTRATION.replace(r#","asker":"Api""#, "");
    let removal = SAVED_REMOVAL.replace(r#","asker":"Health""#, "");
    assert!(
        serde_json::from_str::<WorkerRegistrationWorkflowData<RegistryHost>>(&registration)
            .unwrap_err()
            .to_string()
            .contains("missing field `asker`")
    );
    assert!(
        serde_json::from_str::<WorkerRemovalWorkflowData<RegistryHost>>(&removal)
            .unwrap_err()
            .to_string()
            .contains("missing field `asker`")
    );
}

/// A registration enters the workflow with nothing found out about its worker.
#[test]
fn a_new_registration_holds_its_spec_mode_host_and_asker() {
    let host = host();

    let data = WorkerRegistrationWorkflowData::new(
        WorkerSpec::new("http://worker-a:8000"),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&host),
        WorkerJobAsker::Startup,
    );

    assert_eq!(data.config.url, "http://worker-a:8000");
    assert!(matches!(
        data.registration_mode,
        WorkerRegistrationMode::Upsert
    ));
    assert!(Arc::ptr_eq(data.host.as_ref().unwrap(), &host));
    assert_eq!(data.asker, WorkerJobAsker::Startup);
    assert!(data.worker_kind.is_none());
    assert!(data.connection_mode.is_none());
    assert!(data.http2.is_none());
    assert!(data.http_client_handle.is_none());
    assert!(data.http_request_base_url.is_none());
    assert!(data.detected_runtime_type.is_none());
    assert!(data.discovered_labels.is_empty());
    assert!(data.dp_info.is_none());
    assert!(data.model_cards.is_empty());
    assert!(data.workers.is_none());
    assert!(data.final_labels.is_empty());
    assert!(data.actual_workers.is_none());
}

#[test]
fn registration_client_uses_pool_policy_and_fails_closed_when_missing_or_invalid() {
    use openssl::{
        asn1::Asn1Time,
        bn::BigNum,
        hash::MessageDigest,
        pkey::PKey,
        rsa::Rsa,
        x509::{
            extension::{BasicConstraints, KeyUsage},
            X509Builder, X509NameBuilder,
        },
    };

    use crate::{
        connection::backend_tls::BackendTlsPolicyConfig,
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
        test_support::ScriptedConnector,
        workflow::host::{registration_client, testing::ProbingHost},
    };

    fn dummy_ca_pem(cn: &str) -> Vec<u8> {
        let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut name = X509NameBuilder::new().unwrap();
        name.append_entry_by_text("CN", cn).unwrap();
        let name = name.build();
        let mut builder = X509Builder::new().unwrap();
        builder.set_version(2).unwrap();
        let serial = BigNum::from_u32(1).unwrap().to_asn1_integer().unwrap();
        builder.set_serial_number(&serial).unwrap();
        builder.set_subject_name(&name).unwrap();
        builder.set_issuer_name(&name).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(7).unwrap())
            .unwrap();
        builder
            .append_extension(BasicConstraints::new().critical().ca().build().unwrap())
            .unwrap();
        builder
            .append_extension(KeyUsage::new().critical().key_cert_sign().build().unwrap())
            .unwrap();
        builder.sign(&key, MessageDigest::sha256()).unwrap();
        builder.build().to_pem().unwrap()
    }

    let host = ProbingHost::new(false, ScriptedConnector::default());
    let pool_key = InferencePoolKey::new("ml", "llama").unwrap();
    let default_client = host
        .worker_client_cache()
        .get(&WorkerSpec::new("https://10.0.0.1:8443").http_pool, false)
        .unwrap();

    // 1. https:// (and uppercase HTTPS://) inference-pool worker without a policy fails closed.
    for url in ["https://10.0.0.1:8443", "HTTPS://10.0.0.1:8443"] {
        let mut spec = WorkerSpec::new(url);
        spec.labels.insert(
            DISCOVERY_PROVIDER_LABEL.to_string(),
            INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
        );
        spec.labels
            .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());

        let err = registration_client(host.as_ref(), &spec, false, None).unwrap_err();
        assert_eq!(err, "no BackendTLSPolicy for InferencePool ml/llama");

        let data = WorkerRegistrationWorkflowData::new(
            spec,
            WorkerRegistrationMode::Upsert,
            Arc::clone(&host),
            WorkerJobAsker::Api,
        );
        let wf_err = data.http_client("discover_metadata").unwrap_err();
        assert!(
            wf_err
                .to_string()
                .contains("no BackendTLSPolicy for InferencePool ml/llama"),
            "{wf_err}"
        );
    }

    // 2. https:// inference-pool worker with missing or malformed pool label fails closed.
    let mut missing_label = WorkerSpec::new("https://10.0.0.1:8443");
    missing_label.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    let err = registration_client(host.as_ref(), &missing_label, false, None).unwrap_err();
    assert!(err.contains(INFERENCE_POOL_LABEL), "{err}");

    let mut invalid_label = missing_label.clone();
    invalid_label
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "not-a-valid-key".into());
    let err = registration_client(host.as_ref(), &invalid_label, false, None).unwrap_err();
    assert!(err.contains(INFERENCE_POOL_LABEL), "{err}");

    // 3. Once a policy is populated, registration_client and data.http_client build the TLS client.
    let policy = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![dummy_ca_pem("pool-ca-1")],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    host.pool_backend_tls()
        .replace(HashMap::from([(pool_key.clone(), Arc::clone(&policy))]));

    let mut pooled_https = WorkerSpec::new("https://10.0.0.1:8443");
    pooled_https.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    pooled_https
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());

    let tls_target =
        registration_client(host.as_ref(), &pooled_https, false, Some(policy.digest())).unwrap();
    let tls_client = tls_target.client;
    let tls_guard = tls_target
        .policy_guard
        .expect("ProbingHost attaches live PoolTlsPolicyGuard");
    assert!(tls_guard.is_current());
    assert!(!Arc::ptr_eq(&tls_client, &default_client));
    assert_eq!(
        tls_target.request_base_url.as_deref(),
        Some("https://llama.ml.svc:8443")
    );
    // Mismatched expected digest (queued under an earlier policy before rotation)
    // fails closed instead of building a client for the wrong policy.
    let mismatch_digest_err =
        registration_client(host.as_ref(), &pooled_https, false, Some([0xee; 32]))
            .expect_err("expected digest mismatch must fail closed");
    assert!(
        mismatch_digest_err.contains("rotated while registration was queued"),
        "{mismatch_digest_err}"
    );

    let data = WorkerRegistrationWorkflowData::new(
        pooled_https.clone(),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&host),
        WorkerJobAsker::Api,
    );
    let (via_data, via_data_base) = data.http_target("create_worker").unwrap();
    assert!(Arc::ptr_eq(&tls_client, &via_data));
    assert_eq!(via_data_base.as_deref(), Some("https://llama.ml.svc:8443"));

    // Base path is preserved on IPv4 and IPv6 Pod URLs with SNI override.
    let mut ipv4_with_path = pooled_https.clone();
    ipv4_with_path.url = "https://10.0.0.1:8443/v1/".to_string();
    assert_eq!(
        registration_client(host.as_ref(), &ipv4_with_path, false, None)
            .unwrap()
            .request_base_url
            .as_deref(),
        Some("https://llama.ml.svc:8443/v1")
    );

    let mut ipv6_pod = pooled_https.clone();
    ipv6_pod.url = "https://[fd00::1]:8443".to_string();
    assert_eq!(
        registration_client(host.as_ref(), &ipv6_pod, false, None)
            .unwrap()
            .request_base_url
            .as_deref(),
        Some("https://llama.ml.svc:8443")
    );

    // DNS-addressed pool workers validate SNI hostname match (case-insensitively)
    // and fail closed on mismatch.
    let mut dns_match = pooled_https.clone();
    dns_match.url = "https://LLAMA.ML.SVC:8443".to_string();
    assert_eq!(
        registration_client(host.as_ref(), &dns_match, false, None)
            .unwrap()
            .request_base_url,
        None
    );

    let mut dns_mismatch = pooled_https.clone();
    dns_mismatch.url = "https://other.ml.svc:8443".to_string();
    let mismatch_err = registration_client(host.as_ref(), &dns_mismatch, false, None)
        .expect_err("mismatched DNS host must fail closed");
    assert!(
        mismatch_err.contains("does not match worker host"),
        "{mismatch_err}"
    );

    // Rotating the CA invalidates the earlier PoolTlsPolicyGuard immediately
    // and produces a distinct cached TLS client.
    let rotated = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![dummy_ca_pem("pool-ca-2")],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    host.pool_backend_tls()
        .replace(HashMap::from([(pool_key.clone(), rotated)]));
    assert!(
        !tls_guard.is_current(),
        "rotating the pool policy must immediately invalidate prior policy guards"
    );
    let rotated_client = registration_client(host.as_ref(), &pooled_https, false, None)
        .unwrap()
        .client;
    assert!(!Arc::ptr_eq(&tls_client, &rotated_client));

    // IP pool worker without sni_hostname keeps request_base_url = None.
    let no_sni = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![dummy_ca_pem("pool-ca-3")],
        sni_hostname: None,
        ..BackendTlsPolicyConfig::default()
    });
    host.pool_backend_tls()
        .replace(HashMap::from([(pool_key.clone(), no_sni)]));
    assert_eq!(
        registration_client(host.as_ref(), &pooled_https, false, None)
            .unwrap()
            .request_base_url,
        None
    );

    // 4. Non-pool https workers and plaintext pool workers keep the default client.
    let manual_https = WorkerSpec::new("https://10.0.0.2:8443");
    let manual_target = registration_client(host.as_ref(), &manual_https, false, None).unwrap();
    assert!(Arc::ptr_eq(&manual_target.client, &default_client));
    assert!(manual_target.request_base_url.is_none());

    let mut k8s_https = WorkerSpec::new("https://10.0.0.3:8443");
    k8s_https
        .labels
        .insert(DISCOVERY_PROVIDER_LABEL.to_string(), "kubernetes".into());
    k8s_https
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());
    let k8s_target = registration_client(host.as_ref(), &k8s_https, false, None).unwrap();
    assert!(Arc::ptr_eq(&k8s_target.client, &default_client));
    assert!(k8s_target.request_base_url.is_none());

    let mut pooled_http = WorkerSpec::new("http://10.0.0.4:8000");
    pooled_http.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    pooled_http
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());
    // While the TLS policy is still installed for `pool_key`, plaintext
    // registration must be refused fail-closed.
    let rejected = registration_client(host.as_ref(), &pooled_http, false, None)
        .expect_err("plaintext InferencePool registration must fail while TLS policy is active");
    assert!(
        rejected.contains("refusing plaintext registration"),
        "{rejected}"
    );

    // Once the pool is explicitly recorded as plaintext, it uses the default
    // client with a live plaintext guard that fails closed if the pool leaves
    // the snapshot (e.g. last route removed).
    host.pool_backend_tls()
        .replace_snapshot(HashMap::new(), HashSet::from([pool_key.clone()]));
    let http_target = registration_client(host.as_ref(), &pooled_http, false, None).unwrap();
    assert!(Arc::ptr_eq(&http_target.client, &default_client));
    assert!(http_target.request_base_url.is_none());
    let plain_guard = http_target
        .policy_guard
        .expect("plaintext pool worker must carry a live plaintext guard");
    assert!(plain_guard.is_current());

    host.pool_backend_tls().replace(HashMap::new());
    assert!(
        !plain_guard.is_current(),
        "removing pool from snapshot must immediately invalidate plaintext guard"
    );
}
