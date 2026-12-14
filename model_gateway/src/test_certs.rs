//! TLS certificate generation for unit and integration tests.

use std::path::PathBuf;

use openssl::{
    asn1::Asn1Time,
    bn::{BigNum, MsbOption},
    hash::MessageDigest,
    pkey::{PKey, Private},
    rsa::Rsa,
    x509::{
        extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
        X509Builder, X509NameBuilder, X509,
    },
};
use tempfile::TempDir;

/// The `*_str` accessors expose paths for `RouterConfig` builders.
pub struct TestCertificates {
    /// Temporary directory containing the certificate files.
    pub temp_dir: TempDir,
    pub ca_cert_path: PathBuf,
    pub ca_key_path: PathBuf,
    pub server_cert_path: PathBuf,
    pub server_key_path: PathBuf,
    pub client_cert_path: PathBuf,
    pub client_key_path: PathBuf,
}

impl TestCertificates {
    /// Generate mTLS keys and a self-signed root CA that signs the localhost server certificate
    /// and the client authentication certificate.
    pub fn generate() -> Result<Self, Box<dyn std::error::Error>> {
        let temp_dir = TempDir::new()?;
        let base_path = temp_dir.path();

        let ca_key = generate_rsa_key()?;
        let ca_cert = generate_ca_certificate(&ca_key)?;

        let server_key = generate_rsa_key()?;
        let server_cert = generate_server_certificate(&server_key, &ca_cert, &ca_key)?;

        let client_key = generate_rsa_key()?;
        let client_cert = generate_client_certificate(&client_key, &ca_cert, &ca_key)?;

        let ca_cert_path = base_path.join("ca_cert.pem");
        let ca_key_path = base_path.join("ca_key.pem");
        let server_cert_path = base_path.join("server_cert.pem");
        let server_key_path = base_path.join("server_key.pem");
        let client_cert_path = base_path.join("client_cert.pem");
        let client_key_path = base_path.join("client_key.pem");

        std::fs::write(&ca_cert_path, ca_cert.to_pem()?)?;
        std::fs::write(&ca_key_path, ca_key.private_key_to_pem_pkcs8()?)?;
        std::fs::write(&server_cert_path, server_cert.to_pem()?)?;
        std::fs::write(&server_key_path, server_key.private_key_to_pem_pkcs8()?)?;
        std::fs::write(&client_cert_path, client_cert.to_pem()?)?;
        std::fs::write(&client_key_path, client_key.private_key_to_pem_pkcs8()?)?;

        Ok(Self {
            temp_dir,
            ca_cert_path,
            ca_key_path,
            server_cert_path,
            server_key_path,
            client_cert_path,
            client_key_path,
        })
    }

    /// Write a CA-signed mesh certificate with loopback DNS and IP SANs for both listening and
    /// dialing peers. Return the certificate and PKCS#8 key paths in `temp_dir`, in that order.
    pub fn node_identity(
        &self,
        name: &str,
    ) -> Result<(PathBuf, PathBuf), Box<dyn std::error::Error>> {
        let ca_cert = X509::from_pem(&std::fs::read(&self.ca_cert_path)?)?;
        let ca_key = PKey::private_key_from_pem(&std::fs::read(&self.ca_key_path)?)?;
        let key = generate_rsa_key()?;
        let cert = generate_leaf_certificate(name, true, &key, &ca_cert, &ca_key)?;
        let cert_path = self.temp_dir.path().join(format!("{name}_cert.pem"));
        let key_path = self.temp_dir.path().join(format!("{name}_key.pem"));
        std::fs::write(&cert_path, cert.to_pem()?)?;
        std::fs::write(&key_path, key.private_key_to_pem_pkcs8()?)?;
        Ok((cert_path, key_path))
    }

    #[expect(
        clippy::unwrap_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub fn ca_cert_str(&self) -> &str {
        self.ca_cert_path.to_str().unwrap()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub fn server_cert_str(&self) -> &str {
        self.server_cert_path.to_str().unwrap()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub fn server_key_str(&self) -> &str {
        self.server_key_path.to_str().unwrap()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub fn client_cert_str(&self) -> &str {
        self.client_cert_path.to_str().unwrap()
    }

    #[expect(
        clippy::unwrap_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub fn client_key_str(&self) -> &str {
        self.client_key_path.to_str().unwrap()
    }
}

fn generate_rsa_key() -> Result<PKey<Private>, Box<dyn std::error::Error>> {
    let rsa = Rsa::generate(2048)?;
    Ok(PKey::from_rsa(rsa)?)
}

fn generate_ca_certificate(key: &PKey<Private>) -> Result<X509, Box<dyn std::error::Error>> {
    let mut name_builder = X509NameBuilder::new()?;
    name_builder.append_entry_by_text("C", "US")?;
    name_builder.append_entry_by_text("ST", "California")?;
    name_builder.append_entry_by_text("L", "Test City")?;
    name_builder.append_entry_by_text("O", "Test CA Organization")?;
    name_builder.append_entry_by_text("CN", "Test CA")?;
    let name = name_builder.build();

    let mut cert_builder = X509Builder::new()?;
    cert_builder.set_version(2)?; // X509 v3

    let serial = {
        let mut bn = BigNum::new()?;
        bn.rand(128, MsbOption::MAYBE_ZERO, false)?;
        bn.to_asn1_integer()?
    };
    cert_builder.set_serial_number(&serial)?;

    cert_builder.set_subject_name(&name)?;
    cert_builder.set_issuer_name(&name)?; // Self-signed
    cert_builder.set_pubkey(key)?;

    let not_before = Asn1Time::days_from_now(0)?;
    let not_after = Asn1Time::days_from_now(365)?;
    cert_builder.set_not_before(&not_before)?;
    cert_builder.set_not_after(&not_after)?;

    let basic_constraints = BasicConstraints::new().critical().ca().build()?;
    cert_builder.append_extension(basic_constraints)?;

    let key_usage = KeyUsage::new()
        .critical()
        .key_cert_sign()
        .crl_sign()
        .build()?;
    cert_builder.append_extension(key_usage)?;

    cert_builder.sign(key, MessageDigest::sha256())?;

    Ok(cert_builder.build())
}

fn generate_server_certificate(
    key: &PKey<Private>,
    ca_cert: &X509,
    ca_key: &PKey<Private>,
) -> Result<X509, Box<dyn std::error::Error>> {
    generate_leaf_certificate("localhost", false, key, ca_cert, ca_key)
}

/// `client_auth` adds client use to the loopback server certificate for mesh nodes.
fn generate_leaf_certificate(
    common_name: &str,
    client_auth: bool,
    key: &PKey<Private>,
    ca_cert: &X509,
    ca_key: &PKey<Private>,
) -> Result<X509, Box<dyn std::error::Error>> {
    let mut name_builder = X509NameBuilder::new()?;
    name_builder.append_entry_by_text("C", "US")?;
    name_builder.append_entry_by_text("ST", "California")?;
    name_builder.append_entry_by_text("L", "Test City")?;
    name_builder.append_entry_by_text("O", "Test Server Organization")?;
    name_builder.append_entry_by_text("CN", common_name)?;
    let name = name_builder.build();

    let mut cert_builder = X509Builder::new()?;
    cert_builder.set_version(2)?;

    let serial = {
        let mut bn = BigNum::new()?;
        bn.rand(128, MsbOption::MAYBE_ZERO, false)?;
        bn.to_asn1_integer()?
    };
    cert_builder.set_serial_number(&serial)?;

    cert_builder.set_subject_name(&name)?;
    cert_builder.set_issuer_name(ca_cert.subject_name())?;
    cert_builder.set_pubkey(key)?;

    let not_before = Asn1Time::days_from_now(0)?;
    let not_after = Asn1Time::days_from_now(365)?;
    cert_builder.set_not_before(&not_before)?;
    cert_builder.set_not_after(&not_after)?;

    let basic_constraints = BasicConstraints::new().build()?;
    cert_builder.append_extension(basic_constraints)?;

    let key_usage = KeyUsage::new()
        .critical()
        .digital_signature()
        .key_encipherment()
        .build()?;
    cert_builder.append_extension(key_usage)?;

    let mut ext_key_usage = ExtendedKeyUsage::new();
    ext_key_usage.server_auth();
    if client_auth {
        ext_key_usage.client_auth();
    }
    cert_builder.append_extension(ext_key_usage.build()?)?;

    let san = SubjectAlternativeName::new()
        .dns("localhost")
        .ip("127.0.0.1")
        .ip("::1")
        .build(&cert_builder.x509v3_context(Some(ca_cert), None))?;
    cert_builder.append_extension(san)?;

    cert_builder.sign(ca_key, MessageDigest::sha256())?;

    Ok(cert_builder.build())
}

fn generate_client_certificate(
    key: &PKey<Private>,
    ca_cert: &X509,
    ca_key: &PKey<Private>,
) -> Result<X509, Box<dyn std::error::Error>> {
    let mut name_builder = X509NameBuilder::new()?;
    name_builder.append_entry_by_text("C", "US")?;
    name_builder.append_entry_by_text("ST", "California")?;
    name_builder.append_entry_by_text("L", "Test City")?;
    name_builder.append_entry_by_text("O", "Test Client Organization")?;
    name_builder.append_entry_by_text("CN", "Test Client")?;
    let name = name_builder.build();

    let mut cert_builder = X509Builder::new()?;
    cert_builder.set_version(2)?;

    let serial = {
        let mut bn = BigNum::new()?;
        bn.rand(128, MsbOption::MAYBE_ZERO, false)?;
        bn.to_asn1_integer()?
    };
    cert_builder.set_serial_number(&serial)?;

    cert_builder.set_subject_name(&name)?;
    cert_builder.set_issuer_name(ca_cert.subject_name())?;
    cert_builder.set_pubkey(key)?;

    let not_before = Asn1Time::days_from_now(0)?;
    let not_after = Asn1Time::days_from_now(365)?;
    cert_builder.set_not_before(&not_before)?;
    cert_builder.set_not_after(&not_after)?;

    let basic_constraints = BasicConstraints::new().build()?;
    cert_builder.append_extension(basic_constraints)?;

    let key_usage = KeyUsage::new().critical().digital_signature().build()?;
    cert_builder.append_extension(key_usage)?;

    let ext_key_usage = ExtendedKeyUsage::new().client_auth().build()?;
    cert_builder.append_extension(ext_key_usage)?;

    cert_builder.sign(ca_key, MessageDigest::sha256())?;

    Ok(cert_builder.build())
}
