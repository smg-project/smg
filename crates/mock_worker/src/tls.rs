use rustls::crypto::{ring, CryptoProvider};

/// The HTTP clients take the process provider (reqwest's `rustls-no-provider` feature) and panic at
/// build time when there is none.
pub fn install_crypto_provider() {
    if CryptoProvider::get_default().is_none() {
        // An error means another thread installed one in between, which is as good.
        let _ = ring::default_provider().install_default();
    }
}
