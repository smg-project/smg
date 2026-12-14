//! What a start refuses beside a controller's address, of the settings that
//! stand beside the router configuration: the discovery's runtime settings
//! and the mesh. Each writes the worker registry too, and under an address
//! the controller's worker list alone does.

use std::{
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
    time::Duration,
};

use smg_mesh::MeshServerConfig;
use smg_service_discovery::{FileProviderConfig, Roles, RuntimeDiscoveryConfig};

use super::{beside_a_controller, startup, ServerConfig};
use crate::{config::RouterConfig, mesh::discovery::MeshDiscoveryConfig};

/// The words every refusal of the address begins with: its field and its
/// value.
const REFUSED: &str = "Invalid value for field 'grand_central_address': controller:30100 - ";

/// A router configuration under a controller's address.
fn under() -> RouterConfig {
    RouterConfig {
        grand_central: true,
        grand_central_address: Some("controller:30100".to_owned()),
        ..RouterConfig::default()
    }
}

fn discovery() -> RuntimeDiscoveryConfig {
    let file = PathBuf::from("workers.json");
    let config = FileProviderConfig::new(file, Duration::from_secs(1), Some(Roles::Regular));
    RuntimeDiscoveryConfig::File(config.expect("a file provider's settings"))
}

fn mesh() -> MeshServerConfig {
    let loopback = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    MeshServerConfig {
        self_name: "gateway-a".to_owned(),
        bind_addr: loopback,
        advertise_addr: loopback,
        init_peers: Vec::new(),
        mtls_config: None,
    }
}

/// The refusal's words, or `None` where the start goes on.
fn refusal(config: &ServerConfig) -> Option<String> {
    beside_a_controller(config).map(|refused| refused.to_string())
}

/// Under an address the discovery settings are refused first, then the
/// mesh, each by the address's field, its value and the flags to remove. A
/// gateway under no address is held to neither, whatever it brings.
#[test]
fn a_start_under_an_address_refuses_the_discovery_and_the_mesh_beside_it() {
    assert_eq!(refusal(&ServerConfig::minimal(under())), None);
    let discovered = ServerConfig {
        service_discovery_config: Some(discovery()),
        mesh_server_config: Some(mesh()),
        ..ServerConfig::minimal(under())
    };
    assert_eq!(
        refusal(&discovered),
        Some(format!(
            "{REFUSED}the controller supplies the workers: remove --service-discovery and \
             --discovery-provider"
        ))
    );
    let meshed = ServerConfig {
        mesh_server_config: Some(mesh()),
        ..ServerConfig::minimal(under())
    };
    assert_eq!(
        refusal(&meshed),
        Some(format!(
            "{REFUSED}the controller supplies the workers: remove --enable-mesh"
        ))
    );

    let plain = ServerConfig {
        service_discovery_config: Some(discovery()),
        mesh_server_config: Some(mesh()),
        ..ServerConfig::minimal(RouterConfig::default())
    };
    assert_eq!(refusal(&plain), None);
}

/// A watch of router pods that a caller hands in beside an address is
/// refused: the controller alone states the count of gateways.
#[test]
fn a_start_under_an_address_refuses_a_watch_of_router_pods() {
    let selecting = MeshDiscoveryConfig {
        router_selector: [("role".to_owned(), "router".to_owned())].into(),
        ..MeshDiscoveryConfig::default()
    };
    let watching = ServerConfig {
        mesh_discovery_config: Some(selecting),
        ..ServerConfig::minimal(under())
    };
    assert_eq!(
        refusal(&watching),
        Some(format!(
            "{REFUSED}the controller counts the gateways: remove --router-selector"
        ))
    );
    let unselected = ServerConfig {
        mesh_discovery_config: Some(MeshDiscoveryConfig::default()),
        ..ServerConfig::minimal(under())
    };
    assert_eq!(refusal(&unselected), None);
}

/// The start itself refuses a mesh beside an address, in those words, before
/// anything is bound.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_start_refuses_a_mesh_beside_an_address() {
    let meshed = ServerConfig {
        mesh_server_config: Some(mesh()),
        ..ServerConfig::minimal(under())
    };
    let refused = Box::pin(startup(meshed))
        .await
        .expect_err("the start is refused");
    assert_eq!(
        refused.to_string(),
        format!("{REFUSED}the controller supplies the workers: remove --enable-mesh")
    );
}
