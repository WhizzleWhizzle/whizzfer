"""Whizzfer Cluster package: mTLS control plane, hardware/RDMA probes, worker daemon, and installer."""

from .coordinator import (
    ClusterCoordinator,
    DEFAULT_CONTROL_PORT,
    DEFAULT_NODE_LIMITS,
    DEFAULT_WORKER_PORT,
)
from .installer import (
    build_worker_bundle_tarball,
    render_installer_script,
    render_tuning_plist,
    render_worker_launch_agent_plist,
)
from .probes import (
    CLUSTER_REV,
    estimate_bandwidth_gbs,
    extract_thunderbolt_ipv4,
    preflight_warnings,
    probe_local_node,
    run_link_microbenchmark,
)
from .tls import (
    ClusterPKI,
    PairingTokenStore,
    ThreadingTLSHTTPServer,
    build_client_ssl_context,
    build_server_ssl_context,
    cert_fingerprint,
)

__all__ = [
    "CLUSTER_REV",
    "DEFAULT_CONTROL_PORT",
    "DEFAULT_WORKER_PORT",
    "DEFAULT_NODE_LIMITS",
    "ClusterCoordinator",
    "ClusterPKI",
    "PairingTokenStore",
    "ThreadingTLSHTTPServer",
    "WorkerDaemon",
    "build_client_ssl_context",
    "build_server_ssl_context",
    "build_worker_bundle_tarball",
    "cert_fingerprint",
    "estimate_bandwidth_gbs",
    "extract_thunderbolt_ipv4",
    "join_cluster",
    "preflight_warnings",
    "probe_local_node",
    "render_installer_script",
    "render_tuning_plist",
    "render_worker_launch_agent_plist",
    "run_link_microbenchmark",
]


def __getattr__(name: str):
    if name in ("WorkerDaemon", "join_cluster"):
        from . import worker as _worker

        return getattr(_worker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
