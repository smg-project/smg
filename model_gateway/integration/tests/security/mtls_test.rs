//! Clients need the test CA to verify the worker. Only the mTLS worker also requires a
//! client certificate, which it verifies against the same CA.

use std::time::Duration;

use rustls::{
    pki_types::{pem::PemObject, CertificateDer, PrivatePkcs8KeyDer},
    ClientConfig, RootCertStore,
};
use serde_json::json;

use crate::common::{
    test_certs::TestCertificates,
    tls_mock_worker::{TlsMockWorker, TlsMockWorkerConfig},
};

fn ensure_crypto_provider() {
    use std::sync::Once;

    use rustls::crypto::ring::default_provider;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let _ = default_provider().install_default();
    });
}

fn create_mtls_client(
    test_certs: &TestCertificates,
) -> Result<reqwest::Client, Box<dyn std::error::Error>> {
    ensure_crypto_provider();

    let ca_certs: Vec<_> = CertificateDer::pem_file_iter(&test_certs.ca_cert_path)?
        .filter_map(|r| r.ok())
        .collect();

    let mut root_store = RootCertStore::empty();
    for cert in ca_certs {
        root_store.add(cert)?;
    }

    let client_certs: Vec<_> = CertificateDer::pem_file_iter(&test_certs.client_cert_path)?
        .filter_map(|r| r.ok())
        .collect();

    let client_key = PrivatePkcs8KeyDer::from_pem_file(&test_certs.client_key_path)?;

    let client_config = ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_client_auth_cert(client_certs, client_key.into())
        .map_err(|e| format!("Failed to build client config: {e}"))?;

    let client = smg::server::http_client_builder()
        .use_preconfigured_tls(client_config)
        .timeout(Duration::from_secs(10))
        .build()?;

    Ok(client)
}

fn create_tls_client(
    test_certs: &TestCertificates,
) -> Result<reqwest::Client, Box<dyn std::error::Error>> {
    ensure_crypto_provider();

    let ca_certs: Vec<_> = CertificateDer::pem_file_iter(&test_certs.ca_cert_path)?
        .filter_map(|r| r.ok())
        .collect();

    let mut root_store = RootCertStore::empty();
    for cert in ca_certs {
        root_store.add(cert)?;
    }

    let client_config = ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();

    let client = smg::server::http_client_builder()
        .use_preconfigured_tls(client_config)
        .timeout(Duration::from_secs(10))
        .build()?;

    Ok(client)
}

fn create_client_without_ca() -> Result<reqwest::Client, Box<dyn std::error::Error>> {
    ensure_crypto_provider();

    let root_store = RootCertStore::empty();
    let client_config = ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();

    let client = smg::server::http_client_builder()
        .use_preconfigured_tls(client_config)
        .timeout(Duration::from_secs(10))
        .build()?;

    Ok(client)
}

#[cfg(test)]
mod mtls_tests {
    use super::*;

    #[tokio::test]
    async fn test_mtls_successful_communication() {
        let certs = TestCertificates::generate().expect("Failed to generate test certificates");

        let mut worker = TlsMockWorker::new(TlsMockWorkerConfig {
            port: 0, // Auto-assign port
            require_client_cert: true,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });

        let worker_url = worker
            .start(
                &certs.server_cert_path,
                &certs.server_key_path,
                Some(&certs.ca_cert_path),
            )
            .await
            .expect("Failed to start mTLS worker");

        let client = create_mtls_client(&certs).expect("Failed to create mTLS client");

        let health_resp = client
            .get(format!("{worker_url}/health"))
            .send()
            .await
            .expect("Health request failed");

        assert!(
            health_resp.status().is_success(),
            "Health check should succeed with mTLS: {}",
            health_resp.status()
        );

        let health_json: serde_json::Value = health_resp.json().await.unwrap();
        assert_eq!(health_json["status"], "healthy");
        assert_eq!(health_json["tls_enabled"], true);

        let payload = json!({
            "text": "Test mTLS request",
            "stream": false
        });

        let gen_resp = client
            .post(format!("{worker_url}/generate"))
            .json(&payload)
            .send()
            .await
            .expect("Generate request failed");

        assert!(
            gen_resp.status().is_success(),
            "Generate should succeed with mTLS: {}",
            gen_resp.status()
        );

        let gen_json: serde_json::Value = gen_resp.json().await.unwrap();
        assert!(gen_json["text"].as_str().is_some());
        assert_eq!(gen_json["meta_info"]["tls_verified"], true);

        worker.stop().await;
    }

    #[tokio::test]
    async fn test_mtls_failure_without_client_cert() {
        let certs = TestCertificates::generate().expect("Failed to generate test certificates");

        let mut worker = TlsMockWorker::new(TlsMockWorkerConfig {
            port: 0,
            require_client_cert: true,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });

        let worker_url = worker
            .start(
                &certs.server_cert_path,
                &certs.server_key_path,
                Some(&certs.ca_cert_path),
            )
            .await
            .expect("Failed to start mTLS worker");

        let client = create_tls_client(&certs).expect("Failed to create TLS-only client");

        let result = client.get(format!("{worker_url}/health")).send().await;

        assert!(
            result.is_err(),
            "Connection should fail without client certificate"
        );

        worker.stop().await;
    }

    #[tokio::test]
    async fn test_tls_server_auth_only() {
        let certs = TestCertificates::generate().expect("Failed to generate test certificates");

        let mut worker = TlsMockWorker::new(TlsMockWorkerConfig {
            port: 0,
            require_client_cert: false,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });

        let worker_url = worker
            .start(
                &certs.server_cert_path,
                &certs.server_key_path,
                None, // No CA needed for client verification
            )
            .await
            .expect("Failed to start TLS worker");

        let client = create_tls_client(&certs).expect("Failed to create TLS client");

        let health_resp = client
            .get(format!("{worker_url}/health"))
            .send()
            .await
            .expect("Health request failed");

        assert!(
            health_resp.status().is_success(),
            "Health check should succeed in TLS-only mode: {}",
            health_resp.status()
        );

        let health_json: serde_json::Value = health_resp.json().await.unwrap();
        assert_eq!(health_json["status"], "healthy");

        let payload = json!({
            "model": "mock-tls-model",
            "messages": [{"role": "user", "content": "Hello TLS"}]
        });

        let chat_resp = client
            .post(format!("{worker_url}/v1/chat/completions"))
            .json(&payload)
            .send()
            .await
            .expect("Chat request failed");

        assert!(
            chat_resp.status().is_success(),
            "Chat should succeed in TLS-only mode: {}",
            chat_resp.status()
        );

        worker.stop().await;
    }

    #[tokio::test]
    async fn test_tls_failure_without_ca_cert() {
        let certs = TestCertificates::generate().expect("Failed to generate test certificates");

        let mut worker = TlsMockWorker::new(TlsMockWorkerConfig {
            port: 0,
            require_client_cert: false,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });

        let worker_url = worker
            .start(&certs.server_cert_path, &certs.server_key_path, None)
            .await
            .expect("Failed to start TLS worker");

        let client = create_client_without_ca().expect("Failed to create client without CA");

        let result = client.get(format!("{worker_url}/health")).send().await;

        assert!(
            result.is_err(),
            "Connection should fail without CA certificate for server verification"
        );

        worker.stop().await;
    }

    #[tokio::test]
    #[expect(clippy::disallowed_methods)]
    async fn test_mtls_concurrent_requests() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let certs = TestCertificates::generate().expect("Failed to generate test certificates");

        let mut worker = TlsMockWorker::new(TlsMockWorkerConfig {
            port: 0,
            require_client_cert: true,
            response_delay_ms: 10, // Small delay to simulate work
            fail_rate: 0.0,
        });

        let worker_url = worker
            .start(
                &certs.server_cert_path,
                &certs.server_key_path,
                Some(&certs.ca_cert_path),
            )
            .await
            .expect("Failed to start mTLS worker");

        let client = Arc::new(create_mtls_client(&certs).expect("Failed to create mTLS client"));
        let success_count = Arc::new(AtomicUsize::new(0));
        let worker_url = Arc::new(worker_url);

        let mut handles = Vec::new();

        for i in 0..10 {
            let client_clone = Arc::clone(&client);
            let success_clone = Arc::clone(&success_count);
            let url_clone = Arc::clone(&worker_url);

            let handle = tokio::spawn(async move {
                let payload = json!({
                    "text": format!("Concurrent mTLS request {i}"),
                    "stream": false
                });

                let resp = client_clone
                    .post(format!("{url_clone}/generate"))
                    .json(&payload)
                    .send()
                    .await;

                if let Ok(response) = resp {
                    if response.status().is_success() {
                        success_clone.fetch_add(1, Ordering::SeqCst);
                    }
                }
            });

            handles.push(handle);
        }

        for handle in handles {
            handle.await.unwrap();
        }

        assert_eq!(
            success_count.load(Ordering::SeqCst),
            10,
            "All concurrent mTLS requests should succeed"
        );

        worker.stop().await;
    }
}

#[cfg(test)]
mod certificate_tests {
    use super::*;

    #[test]
    fn test_certificate_generation() {
        let certs = TestCertificates::generate().expect("Failed to generate certificates");

        assert!(certs.ca_cert_path.exists());
        assert!(certs.ca_key_path.exists());
        assert!(certs.server_cert_path.exists());
        assert!(certs.server_key_path.exists());
        assert!(certs.client_cert_path.exists());
        assert!(certs.client_key_path.exists());

        let ca_cert_content = std::fs::read_to_string(&certs.ca_cert_path).unwrap();
        assert!(ca_cert_content.contains("-----BEGIN CERTIFICATE-----"));
        assert!(ca_cert_content.contains("-----END CERTIFICATE-----"));

        let server_key_content = std::fs::read_to_string(&certs.server_key_path).unwrap();
        assert!(server_key_content.contains("-----BEGIN PRIVATE KEY-----"));
        assert!(server_key_content.contains("-----END PRIVATE KEY-----"));
    }

    #[test]
    fn test_certificate_parsing() {
        ensure_crypto_provider();

        let test_certs = TestCertificates::generate().expect("Failed to generate certificates");

        let ca_certs: Vec<_> = CertificateDer::pem_file_iter(&test_certs.ca_cert_path)
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();
        assert!(!ca_certs.is_empty(), "CA certificate should be parseable");

        let client_certs: Vec<_> = CertificateDer::pem_file_iter(&test_certs.client_cert_path)
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();
        assert!(
            !client_certs.is_empty(),
            "Client certificate should be parseable"
        );

        let keys: Vec<_> = PrivatePkcs8KeyDer::pem_file_iter(&test_certs.client_key_path)
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();
        assert!(!keys.is_empty(), "Client key should be parseable");

        let mut root_store = RootCertStore::empty();
        for cert in ca_certs {
            root_store
                .add(cert)
                .expect("Should be able to add CA cert to store");
        }

        let key = keys.into_iter().next().unwrap();
        let config_result = ClientConfig::builder()
            .with_root_certificates(root_store)
            .with_client_auth_cert(client_certs, key.into());

        assert!(
            config_result.is_ok(),
            "Should be able to create client config with certs"
        );
    }
}
