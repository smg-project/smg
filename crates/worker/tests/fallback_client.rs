#![cfg(feature = "test-util")]

mod no_roots {
    use smg_worker::{
        connection::http_client::no_root_store,
        identity::{basic::Worker, builder::BasicWorkerBuilder},
    };

    #[test]
    fn child_probes_a_plaintext_worker() {
        if std::env::var(no_root_store::CASE).is_err() {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        runtime.block_on(async {
            let app = axum::Router::new().route("/health", axum::routing::get(|| async { "ok" }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind the listener");
            let addr = listener.local_addr().expect("its address");
            #[expect(
                clippy::disallowed_methods,
                reason = "test stub server lives for the duration of the test process"
            )]
            tokio::spawn(async move {
                axum::serve(listener, app).await.expect("serve");
            });

            let builder: BasicWorkerBuilder = BasicWorkerBuilder::new(format!("http://{addr}"));
            let worker = builder.build();
            assert!(worker.http_client_handle_if_initialized().is_none());
            worker
                .check_health_async()
                .await
                .expect("the probe of a plaintext worker passes with no root store");
            let built = worker
                .http_client_handle_if_initialized()
                .expect("the probe built the worker's client");
            assert!(std::sync::Arc::ptr_eq(&worker.http_client(), &built));
        });
    }

    #[test]
    #[cfg_attr(
        any(target_vendor = "apple", windows, target_os = "android"),
        ignore = "the native verifier does not use SSL_CERT_FILE/SSL_CERT_DIR"
    )]
    fn a_worker_built_with_no_client_is_probed_without_a_native_root_store() {
        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_probes_a_plaintext_worker"),
            "probe",
        );
    }
}
