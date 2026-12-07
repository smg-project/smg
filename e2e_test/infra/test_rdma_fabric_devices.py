"""Unit tests for RDMA fabric device detection (no GPU, no RDMA hardware)."""

from __future__ import annotations

from types import SimpleNamespace

from infra.process_utils import (
    detect_ib_device,
    detect_rdma_fabric_device_names,
    detect_rdma_fabric_devices,
)


def _make_sysfs(tmp_path, devices: dict[str, str | None]):
    """Lay out a fake /sys/class/infiniband: device name -> bound netdev."""
    root = tmp_path / "infiniband"
    for name, netdev in devices.items():
        net_dir = root / name / "device" / "net"
        if netdev is None:
            # Device present but bound to no netdev at all.
            (root / name / "device").mkdir(parents=True)
            continue
        net_dir.mkdir(parents=True)
        (net_dir / netdev).mkdir()
    return root


def test_selects_fabric_devices_and_skips_vm_nics(tmp_path, monkeypatch):
    # The layout of an OCI H100 host: 16 fabric NICs on rdma0-15, plus two
    # NICs carrying ordinary VM traffic on eth0/eth1.
    devices = {f"mlx5_{i}": f"rdma{i}" for i in range(16)}
    devices["mlx5_16"] = "eth0"
    devices["mlx5_17"] = "eth1"
    root = _make_sysfs(tmp_path, devices)
    monkeypatch.setattr("infra.process_utils.os.listdir", _listdir_under(root))

    found = detect_rdma_fabric_devices()

    assert "mlx5_16:1" not in found
    assert "mlx5_17:1" not in found
    assert len(found) == 16
    assert set(found) == {f"mlx5_{i}:1" for i in range(16)}


def test_device_without_a_netdev_is_skipped(tmp_path, monkeypatch):
    root = _make_sysfs(tmp_path, {"mlx5_0": "rdma0", "mlx5_1": None})
    monkeypatch.setattr("infra.process_utils.os.listdir", _listdir_under(root))

    assert detect_rdma_fabric_devices() == ["mlx5_0:1"]


def test_no_fabric_devices_returns_empty(tmp_path, monkeypatch):
    """Off-cluster, callers must leave UCX to its own defaults."""
    root = _make_sysfs(tmp_path, {"mlx5_0": "eth0"})
    monkeypatch.setattr("infra.process_utils.os.listdir", _listdir_under(root))

    assert detect_rdma_fabric_devices() == []


def test_missing_sysfs_returns_empty(monkeypatch):
    def explode(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr("infra.process_utils.os.listdir", explode)

    assert detect_rdma_fabric_devices() == []


def _listdir_under(root):
    """Redirect listdir of /sys/class/infiniband/... into the fake tree."""
    import os as _os

    real = _os.listdir
    prefix = "/sys/class/infiniband"

    def fake(path):
        text = str(path)
        if text.startswith(prefix):
            return real(str(root) + text[len(prefix) :])
        return real(path)

    return fake


def _fake_ibv_runner(active_devs: set[str], probed: list[str] | None = None):
    """Build a fake subprocess.run enforcing ``ibv_devinfo -d <dev>``."""

    def fake_run(cmd, **_kwargs):
        if cmd == ["ibv_devinfo", "-l"]:
            return SimpleNamespace(returncode=0, stdout="1 HCA found\n", stderr="")
        assert len(cmd) == 3 and cmd[:2] == ["ibv_devinfo", "-d"], f"unexpected cmd: {cmd!r}"
        dev = cmd[2]
        if probed is not None:
            probed.append(dev)
        state = "PORT_ACTIVE (4)" if dev in active_devs else "PORT_DOWN (1)"
        return SimpleNamespace(returncode=0, stdout=f"\tstate:\t\t{state}\n", stderr="")

    return fake_run


def test_detect_rdma_fabric_device_names_natural_order(tmp_path, monkeypatch):
    root = _make_sysfs(tmp_path, {"mlx5_10": "rdma1", "mlx5_2": "rdma0", "mlx5_0": "eth0"})
    monkeypatch.setattr("infra.process_utils.os.listdir", _listdir_under(root))

    assert detect_rdma_fabric_device_names() == ["mlx5_2", "mlx5_10"]


def test_detect_ib_device_prefers_rdma_fabric_over_vm_nic(tmp_path, monkeypatch):
    root = _make_sysfs(
        tmp_path,
        {"mlx5_0": "eth0", "mlx5_2": "rdma0", "mlx5_10": "rdma1"},
    )
    probed: list[str] = []
    monkeypatch.setattr("infra.process_utils.os.listdir", _listdir_under(root))
    monkeypatch.setattr(
        "infra.process_utils.subprocess.run",
        _fake_ibv_runner(active_devs={"mlx5_0", "mlx5_10"}, probed=probed),
    )

    assert detect_ib_device() == "mlx5_10"
    assert probed == ["mlx5_2", "mlx5_10"]


def test_detect_ib_device_returns_none_when_fabric_devices_inactive(tmp_path, monkeypatch):
    root = _make_sysfs(tmp_path, {"mlx5_0": "eth0", "mlx5_2": "rdma0"})
    probed: list[str] = []
    monkeypatch.setattr("infra.process_utils.os.listdir", _listdir_under(root))
    monkeypatch.setattr(
        "infra.process_utils.subprocess.run",
        _fake_ibv_runner(active_devs={"mlx5_0"}, probed=probed),
    )

    assert detect_ib_device() is None
    assert probed == ["mlx5_2"]


def test_detect_ib_device_falls_back_when_no_rdma_netdev(tmp_path, monkeypatch):
    root = _make_sysfs(tmp_path, {"mlx5_0": "ib0", "mlx5_1": "ib1"})
    monkeypatch.setattr("infra.process_utils.os.listdir", _listdir_under(root))
    monkeypatch.setattr(
        "infra.process_utils.subprocess.run",
        _fake_ibv_runner(active_devs={"mlx5_1"}),
    )

    assert detect_ib_device() == "mlx5_1"
