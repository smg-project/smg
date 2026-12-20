//! WASM Guest Auth Example for Shepherd Model Gateway. This example demonstrates API key
//! authentication middleware for Shepherd Model Gateway using the WebAssembly Component Model.

wit_bindgen::generate!({
    path: "../../../crates/wasm/src/interface",
    world: "smg",
});

use exports::smg::gateway::{
    middleware_on_request::Guest as OnRequestGuest,
    middleware_on_response::Guest as OnResponseGuest,
};
use smg::gateway::middleware_types::{Action, Request, Response};

const EXPECTED_API_KEY: &str = "secret-api-key-12345";

struct Middleware;

fn find_header_value(
    headers: &[smg::gateway::middleware_types::Header],
    name: &str,
) -> Option<String> {
    headers
        .iter()
        .find(|h| h.name.eq_ignore_ascii_case(name))
        .map(|h| h.value.clone())
}

impl OnRequestGuest for Middleware {
    fn on_request(req: Request) -> Action {
        if req.path.starts_with("/api") || req.path.starts_with("/v1") {
            let api_key = find_header_value(&req.headers, "authorization")
                .and_then(|h| {
                    h.strip_prefix("Bearer ")
                        .or_else(|| h.strip_prefix("ApiKey "))
                        .map(|s| s.to_string())
                })
                .or_else(|| find_header_value(&req.headers, "x-api-key"));

            if api_key.as_deref() != Some(EXPECTED_API_KEY) {
                return Action::Reject(401);
            }
        }

        Action::Continue
    }
}

impl OnResponseGuest for Middleware {
    fn on_response(_resp: Response) -> Action {
        Action::Continue
    }
}

export!(Middleware);
