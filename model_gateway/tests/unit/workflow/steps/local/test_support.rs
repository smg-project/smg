use std::{collections::HashMap, net::Ipv4Addr};

use tokio::net::TcpListener;

pub(crate) fn labels_of(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect()
}

pub(crate) async fn serve_json_routes(
    routes: Vec<(&'static str, http::StatusCode, serde_json::Value)>,
) -> String {
    serve_router(json_router(routes)).await
}

pub(crate) fn json_router(
    routes: Vec<(&'static str, http::StatusCode, serde_json::Value)>,
) -> axum::Router {
    let mut router = axum::Router::new();
    for (path, status, body) in routes {
        router = router.route(
            path,
            axum::routing::get(move || {
                let body = body.clone();
                async move { (status, axum::Json(body)) }
            }),
        );
    }
    router
}

pub(crate) async fn serve_router(router: axum::Router) -> String {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a loopback port of the system's choice");
    let addr = listener.local_addr().expect("the bound address");
    #[expect(
        clippy::disallowed_methods,
        reason = "a test fixture: the stub lives as long as the test's runtime"
    )]
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    format!("http://{addr}")
}
