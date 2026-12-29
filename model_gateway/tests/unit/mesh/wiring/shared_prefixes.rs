//! Two gateways joined by a real mesh on loopback: each follows the prompts the other sent.

use std::{net::SocketAddr, time::Instant};

use openai_protocol::model_card::ModelCard;
use smg_mesh::{MeshServerBuilder, MeshServerHandler};
use tokio::net::TcpListener;

use super::*;
use crate::{
    app_context::AppContext,
    config::RouterConfig,
    routers::common::{
        placement::{select_single, PlacementInputs, Stated},
        snapshot::RoutingPool,
    },
};

const MODEL: &str = "m";
const PROMPTS: usize = 8;
const WORKERS: [&str; 4] = [
    "http://w0:8000",
    "http://w1:8000",
    "http://w2:8000",
    "http://w3:8000",
];

fn worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .build(),
    )
}

fn text(prompt: usize) -> String {
    let rest = "is the prompt's own first word, and the rest is the same for all of them. ";
    format!("{prompt} {}", rest.repeat(4))
}

struct Gateway {
    context: AppContext,
    _adapters: Arc<MeshAdapters>,
    mesh: MeshServerHandler,
}

impl Gateway {
    async fn joined(name: &str, grand_central: bool, peers: Vec<SocketAddr>) -> (Self, SocketAddr) {
        let mut config = RouterConfig {
            policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 1 << 20),
            grand_central,
            ..RouterConfig::default()
        };
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None).await;
        let context = context.expect("a context");
        for url in WORKERS {
            let worker = worker(url);
            context.worker_registry.register(worker).expect("a worker");
        }
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let addr = listener.local_addr().expect("its address");
        let (server, mesh) = MeshServerBuilder::new(name.to_owned(), addr, addr, peers).build();
        let adapters = MeshAdapters::start(
            mesh.mesh_kv(),
            name.to_owned(),
            Arc::clone(&context.worker_registry),
            Arc::clone(&mesh.state),
            Arc::clone(&context.policy_registry),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "the member serves for the length of the case"
        )]
        tokio::spawn(async move {
            let _ = server.start_with_listener(listener).await;
        });
        let gateway = Self {
            context,
            _adapters: adapters,
            mesh,
        };
        (gateway, addr)
    }

    fn sends(&self, prompt: usize) -> String {
        let text = text(prompt);
        let placed = select_single(
            &self.context.worker_registry,
            &self.context.policy_registry,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs {
                text: Some(&text),
                ..PlacementInputs::default()
            },
            Stated::nothing,
        );
        placed.expect("a worker").into_worker().url().to_owned()
    }

    fn sends_all(&self) -> Vec<String> {
        (0..PROMPTS).map(|prompt| self.sends(prompt)).collect()
    }

    fn holds(&self) -> usize {
        let policies = &self.context.policy_registry;
        let tree = match policies.lent_trees() {
            Some(trees) => Some(trees.string_tree(MODEL)),
            None => {
                let policy = policies.get_policy_or_default(MODEL);
                let cache_aware = as_cache_aware(policy.as_ref());
                cache_aware
                    .expect("a cache_aware policy")
                    .string_tree(MODEL)
            }
        };
        tree.map_or(0, |tree| tree.total_char_size())
    }
}

/// Sends the prompts through the first gateway again and again until the second holds as much as
/// the first or twenty seconds have passed, then sends each through the second. A round of gossip
/// that finds no peer yet loses what it carries, so one send ahead of the join proves nothing.
async fn assert_followed(first: bool, second: bool) {
    let (a, addr) = Gateway::joined("a", first, Vec::new()).await;
    let (b, _) = Gateway::joined("b", second, vec![addr]).await;
    let holders = a.sends_all();
    let bound = Instant::now() + Duration::from_secs(20);
    while b.holds() < a.holds().max(1) && Instant::now() < bound {
        assert_eq!(a.sends_all(), holders, "the first gateway follows its own");
        sleep(Duration::from_millis(100)).await;
    }
    for (gateway, peer) in [(&a, "b"), (&b, "a")] {
        let status = gateway.mesh.state.read().get(peer).map(smg_mesh::status_of);
        assert_eq!(status, Some(NodeStatus::Alive), "{peer} joined the mesh");
    }
    assert_eq!(
        b.sends_all(),
        holders,
        "the second gateway sends each prefix to the worker the first sent it to"
    );
}

#[tokio::test]
async fn classic_gateways_follow_each_others_text() {
    assert_followed(false, false).await;
}

#[tokio::test]
async fn grand_central_gateways_follow_each_others_text() {
    assert_followed(true, true).await;
}

#[tokio::test]
async fn a_grand_central_gateway_follows_a_classic_ones_text() {
    assert_followed(false, true).await;
}

#[tokio::test]
async fn a_classic_gateway_follows_a_grand_central_ones_text() {
    assert_followed(true, false).await;
}
