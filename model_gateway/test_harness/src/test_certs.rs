//! Re-exports [`smg::test_certs::TestCertificates`] for integration tests.

pub use smg::test_certs::TestCertificates;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_certificate_generation() {
        let certs = TestCertificates::generate().expect("Failed to generate certificates");

        // Verify all files exist
        assert!(certs.ca_cert_path.exists(), "CA cert should exist");
        assert!(certs.ca_key_path.exists(), "CA key should exist");
        assert!(certs.server_cert_path.exists(), "Server cert should exist");
        assert!(certs.server_key_path.exists(), "Server key should exist");
        assert!(certs.client_cert_path.exists(), "Client cert should exist");
        assert!(certs.client_key_path.exists(), "Client key should exist");

        // Verify files are not empty
        assert!(
            std::fs::metadata(&certs.ca_cert_path).unwrap().len() > 0,
            "CA cert should not be empty"
        );
        assert!(
            std::fs::metadata(&certs.server_cert_path).unwrap().len() > 0,
            "Server cert should not be empty"
        );
        assert!(
            std::fs::metadata(&certs.client_cert_path).unwrap().len() > 0,
            "Client cert should not be empty"
        );
    }
}
