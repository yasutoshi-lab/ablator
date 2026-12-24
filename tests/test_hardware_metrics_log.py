"""Tests for periodic hardware metrics logging to `<run-dir>/logs/hardware.jsonl` (issue #1369)."""

from __future__ import annotations

import math
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import ablator.event_log as event_log_mod
from ablator import cli
from ablator.event_log import (
    HARDWARE_ENABLED_ENV,
    HARDWARE_INTERVAL_ENV,
    CpuUtilizationReader,
    HardwareMetricsSampler,
    collect_gpu_metrics,
    collect_ram_metrics,
    hardware_log_path,
    read_hardware_metrics,
    read_step_events,
)


def test_hardware_sampler_periodic_start_stop_and_cpu_only_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    base_dt = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone(timedelta(hours=9)))
    ticks = {"n": 0}

    def fake_clock() -> datetime:
        ticks["n"] += 1
        return base_dt + timedelta(seconds=ticks["n"])

    with HardwareMetricsSampler(
        tmp_path,
        "edit",
        interval_s=0.05,
        clock=fake_clock,
        gpu_collector=collect_gpu_metrics,
        ram_collector=lambda: {"used_mb": 1024.0, "available_mb": 3072.0, "total_mb": 4096.0},
        cpu_collector=lambda: {"cpu_pct": 12.5},
    ) as sampler:
        assert sampler.path == hardware_log_path(tmp_path)
        assert sampler._thread is not None and sampler._thread.daemon is True
        time.sleep(0.18)

    # Background thread must be cleanly stopped after exiting context manager.
    assert sampler._thread is None

    records = read_hardware_metrics(tmp_path)
    assert len(records) >= 2
    for rec in records:
        assert rec["step"] == "edit"
        assert isinstance(rec["pid"], int) and rec["pid"] > 0
        assert isinstance(rec["ts_unix"], float)
        parsed = datetime.fromisoformat(rec["ts"])
        assert parsed.tzinfo is not None
        assert math.isclose(parsed.timestamp(), rec["ts_unix"], rel_tol=0.0, abs_tol=1e-6)
        assert rec["gpus"] == []
        assert rec["ram"] == {"used_mb": 1024.0, "available_mb": 3072.0, "total_mb": 4096.0}
        assert rec["cpu"] == {"cpu_pct": 12.5}


def test_hardware_sampler_records_multi_gpu_mock_and_cuda_visible_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Force fallback to nvidia-smi path and mock a 3-GPU host.
    monkeypatch.setattr(event_log_mod, "_collect_gpus_pynvml", lambda _vis, _uuids=None: None)
    monkeypatch.setattr(event_log_mod, "_cuda_visible_uuids_from_torch", lambda: None)
    monkeypatch.setattr(event_log_mod.shutil, "which", lambda exe: "/usr/bin/nvidia-smi" if exe == "nvidia-smi" else None)

    fake_smi_out = (
        "0, 00000000:02:00.0, GPU-aaaa-1111, NVIDIA RTX PRO 6000, 12000, 98304, 85, 310.5\n"
        "1, 00000000:01:00.0, GPU-bbbb-2222, NVIDIA RTX PRO 6000, 24000, 98304, 92, 340.0\n"
        "2, 00000000:03:00.0, GPU-cccc-3333, NVIDIA RTX PRO 6000, 512, 98304, 0, [N/A]\n"
    )
    monkeypatch.setattr(
        event_log_mod.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout=fake_smi_out, stderr=""),
    )

    # All GPUs visible under default FASTEST_FIRST before CUDA init: report physical metrics without claiming
    # an unverified CUDA device index.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    sampler = HardwareMetricsSampler(tmp_path, "edit", interval_s=60.0)
    rec = sampler.sample_once()
    assert rec is not None
    assert len(rec["gpus"]) == 3
    assert rec["gpus"][0] == {
        "index": None,
        "nvml_index": 0,
        "scope": "visible_unordered",
        "name": "NVIDIA RTX PRO 6000",
        "mem_used_mb": 12000.0,
        "mem_total_mb": 98304.0,
        "util_pct": 85.0,
        "power_w": 310.5,
    }
    assert rec["gpus"][1]["index"] is None and rec["gpus"][1]["nvml_index"] == 1
    assert rec["gpus"][1]["mem_used_mb"] == 24000.0
    assert rec["gpus"][2]["power_w"] is None

    # Numeric CUDA_VISIBLE_DEVICES under unverified multi-GPU FASTEST_FIRST without Torch UUIDs must not guess
    # a CUDA index, while still preserving NVML/nvidia-smi utilization & power metrics explicitly marked as
    # `scope="host_unfiltered"` so consumers can distinguish them from visible-device metrics.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,GPU-aaaa")
    unverified_numeric = collect_gpu_metrics()
    assert len(unverified_numeric) == 3
    assert all(row["index"] is None and row["scope"] == "host_unfiltered" for row in unverified_numeric)
    assert [row["nvml_index"] for row in unverified_numeric] == [0, 1, 2]
    assert unverified_numeric[0]["util_pct"] == 85.0 and unverified_numeric[0]["power_w"] == 310.5

    # UUID-only CUDA_VISIBLE_DEVICES is independent of CUDA_DEVICE_ORDER even before CUDA init.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-cccc,GPU-aaaa")
    uuid_filtered = collect_gpu_metrics()
    assert len(uuid_filtered) == 2
    assert uuid_filtered[0]["index"] == 0 and uuid_filtered[0]["mem_used_mb"] == 512.0
    assert uuid_filtered[1]["index"] == 1 and uuid_filtered[1]["mem_used_mb"] == 12000.0

    # PCI_BUS_ID ordering is deterministic without initializing PyTorch CUDA (numeric + UUID tokens).
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,GPU-cccc")
    pci_ordered = collect_gpu_metrics()
    assert len(pci_ordered) == 2
    assert pci_ordered[0]["index"] == 0 and pci_ordered[0]["mem_used_mb"] == 24000.0
    assert pci_ordered[1]["index"] == 1 and pci_ordered[1]["mem_used_mb"] == 512.0
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)

    # When PyTorch CUDA is already initialized, torch UUID order wins even under default FASTEST_FIRST.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(event_log_mod, "_cuda_visible_uuids_from_torch", lambda: ["bbbb-2222"])
    ordered = collect_gpu_metrics()
    assert len(ordered) == 1
    assert ordered[0]["index"] == 0 and ordered[0]["mem_used_mb"] == 24000.0

    # Single-GPU host has unambiguous index 0 even under default FASTEST_FIRST before CUDA init.
    monkeypatch.setattr(event_log_mod, "_cuda_visible_uuids_from_torch", lambda: None)
    single_smi_out = "0, 00000000:01:00.0, GPU-solo-0001, NVIDIA RTX PRO 6000, 4096, 98304, 50, 200.0\n"
    monkeypatch.setattr(
        event_log_mod.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout=single_smi_out, stderr=""),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    solo = collect_gpu_metrics()
    assert len(solo) == 1
    assert solo[0]["index"] == 0 and solo[0]["mem_used_mb"] == 4096.0


def test_hardware_sampler_never_initializes_cuda_and_discards_late_sample_on_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import threading
    import torch

    def _forbid_props(*args, **kwargs):
        raise AssertionError("CUDA must not be initialized by hardware sampling")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_props)
    assert event_log_mod._cuda_visible_uuids_from_torch() is None

    # A slow in-flight sample that finishes after stop() is requested must not append a trailing record.
    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def slow_gpu_collector():
        calls["n"] += 1
        if calls["n"] == 2:
            entered.set()
            release.wait(timeout=2.0)
        return []

    sampler = HardwareMetricsSampler(
        tmp_path,
        "edit",
        interval_s=0.02,
        gpu_collector=slow_gpu_collector,
        ram_collector=lambda: {"used_mb": 100.0, "available_mb": 200.0, "total_mb": 300.0},
        cpu_collector=lambda: {"cpu_pct": 1.0},
    )
    sampler.start()
    assert entered.wait(timeout=2.0)

    def _release_soon():
        time.sleep(0.05)
        release.set()

    threading.Thread(target=_release_soon, daemon=True).start()
    sampler.stop(timeout=2.0)
    assert sampler._thread is None
    # Only the initial sample was written; the in-flight sample canceled on stop() was discarded.
    assert len(read_hardware_metrics(tmp_path)) == 1


def test_collect_ram_metrics_parses_meminfo_and_cgroup_v2_and_v1(tmp_path: Path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16777216 kB\n"
        "MemFree:         2097152 kB\n"
        "MemAvailable:    8388608 kB\n",
        encoding="ascii",
    )

    # cgroup v2 hierarchy where leaf has memory.max=max and parent enforces 4096 MiB.
    cg2_root = tmp_path / "cg2"
    parent_dir = cg2_root / "job"
    leaf_dir = parent_dir / "worker"
    leaf_dir.mkdir(parents=True)
    (parent_dir / "memory.max").write_text(str(4096 * 1024 * 1024) + "\n", encoding="ascii")
    (leaf_dir / "memory.max").write_text("max\n", encoding="ascii")
    (leaf_dir / "memory.current").write_text(str(1536 * 1024 * 1024) + "\n", encoding="ascii")
    (leaf_dir / "memory.stat").write_text(
        f"anon {1024 * 1024 * 1024}\nshmem {256 * 1024 * 1024}\n", encoding="ascii"
    )
    (leaf_dir / "memory.events").write_text("low 0\noom_kill 2\n", encoding="ascii")
    proc_cg2 = tmp_path / "proc_cgroup_v2"
    proc_cg2.write_text("0::/job/worker\n", encoding="ascii")

    ram_v2 = collect_ram_metrics(
        meminfo_path=str(meminfo),
        cgroup_v2_root=str(cg2_root),
        cgroup_v1_root=str(tmp_path / "missing_cg1"),
        proc_cgroup=str(proc_cg2),
    )
    assert ram_v2["total_mb"] == 16384.0
    assert ram_v2["available_mb"] == 8192.0
    assert ram_v2["used_mb"] == 8192.0
    assert ram_v2["cgroup_cur_mb"] == 1536.0
    assert ram_v2["cgroup_max_mb"] == 4096.0
    assert ram_v2["cgroup_anon_mb"] == 1024.0
    assert ram_v2["cgroup_shmem_mb"] == 256.0
    assert ram_v2["cgroup_oom_kill"] == 2

    # cgroup v1 fallback.
    cg1_root = tmp_path / "cg1"
    leaf_v1 = cg1_root / "kubepods"
    leaf_v1.mkdir(parents=True)
    (leaf_v1 / "memory.limit_in_bytes").write_text(str(2048 * 1024 * 1024) + "\n", encoding="ascii")
    (leaf_v1 / "memory.usage_in_bytes").write_text(str(512 * 1024 * 1024) + "\n", encoding="ascii")
    (leaf_v1 / "memory.stat").write_text(f"rss {384 * 1024 * 1024}\nshmem {64 * 1024 * 1024}\n", encoding="ascii")
    (leaf_v1 / "memory.oom_control").write_text("oom_kill_disable 0\noom_kill 1\n", encoding="ascii")
    proc_cg1 = tmp_path / "proc_cgroup_v1"
    proc_cg1.write_text("4:memory:/kubepods\n", encoding="ascii")

    ram_v1 = collect_ram_metrics(
        meminfo_path=str(meminfo),
        cgroup_v2_root=str(tmp_path / "missing_cg2"),
        cgroup_v1_root=str(cg1_root),
        proc_cgroup=str(proc_cg1),
    )
    assert ram_v1["cgroup_cur_mb"] == 512.0
    assert ram_v1["cgroup_max_mb"] == 2048.0
    assert ram_v1["cgroup_anon_mb"] == 384.0
    assert ram_v1["cgroup_shmem_mb"] == 64.0
    assert ram_v1["cgroup_oom_kill"] == 1

    # Subtree-mounted cgroup v2 & v1 (mount_root != "/") must strip mount_root from /proc/self/cgroup.
    sub_cg2 = tmp_path / "sub_cg2"
    sub_cg2_leaf = sub_cg2 / "worker"
    sub_cg2_leaf.mkdir(parents=True)
    (sub_cg2 / "memory.max").write_text(str(3072 * 1024 * 1024) + "\n", encoding="ascii")
    (sub_cg2_leaf / "memory.current").write_text(str(768 * 1024 * 1024) + "\n", encoding="ascii")
    (sub_cg2_leaf / "memory.events").write_text("oom_kill 3\n", encoding="ascii")
    mountinfo_v2 = tmp_path / "mountinfo_v2"
    mountinfo_v2.write_text(
        f"42 1 0:29 /kubepods/pod123 {sub_cg2} ro,nosuid - cgroup2 cgroup2 rw\n",
        encoding="ascii",
    )
    proc_sub_v2 = tmp_path / "proc_sub_v2"
    proc_sub_v2.write_text("0::/kubepods/pod123/worker\n", encoding="ascii")
    ram_sub_v2 = collect_ram_metrics(
        meminfo_path=str(meminfo),
        cgroup_v2_root=str(sub_cg2),
        cgroup_v1_root=str(tmp_path / "missing_cg1"),
        proc_cgroup=str(proc_sub_v2),
        proc_mountinfo=str(mountinfo_v2),
    )
    assert ram_sub_v2["cgroup_cur_mb"] == 768.0
    assert ram_sub_v2["cgroup_max_mb"] == 3072.0
    assert ram_sub_v2["cgroup_oom_kill"] == 3

    sub_cg1 = tmp_path / "sub_cg1"
    sub_cg1.mkdir(parents=True)
    (sub_cg1 / "memory.limit_in_bytes").write_text(str(1024 * 1024 * 1024) + "\n", encoding="ascii")
    (sub_cg1 / "memory.usage_in_bytes").write_text(str(256 * 1024 * 1024) + "\n", encoding="ascii")
    mountinfo_v1 = tmp_path / "mountinfo_v1"
    mountinfo_v1.write_text(
        f"43 1 0:30 /docker/abc123 {sub_cg1} rw - cgroup cgroup rw,memory\n",
        encoding="ascii",
    )
    proc_sub_v1 = tmp_path / "proc_sub_v1"
    proc_sub_v1.write_text("4:memory:/docker/abc123\n", encoding="ascii")
    ram_sub_v1 = collect_ram_metrics(
        meminfo_path=str(meminfo),
        cgroup_v2_root=str(tmp_path / "missing_cg2"),
        cgroup_v1_root=str(sub_cg1),
        proc_cgroup=str(proc_sub_v1),
        proc_mountinfo=str(mountinfo_v1),
    )
    assert ram_sub_v1["cgroup_cur_mb"] == 256.0
    assert ram_sub_v1["cgroup_max_mb"] == 1024.0


def test_cpu_utilization_reader_computes_aggregate_pct_without_per_core_fields(tmp_path: Path):
    stat_file = tmp_path / "stat"
    stat_file.write_text("cpu  100 0 50 850 0 0 0 0 10 0\ncpu0 50 0 25 425 0 0 0 0 5 0\n", encoding="ascii")
    reader = CpuUtilizationReader(stat_path=str(stat_file))

    # Advance total by 200 ticks: 50 busy (user+sys), 150 idle -> 25.0%.
    # Guest ticks (+40) and guest_nice (+10) are already included in user/nice and must NOT inflate total/busy.
    stat_file.write_text("cpu  140 0 60 1000 0 0 0 0 50 10\ncpu0 70 0 30 500 0 0 0 0 25 5\n", encoding="ascii")
    reading = reader.read()
    assert reading == {"cpu_pct": 25.0}


def test_hardware_sampler_respects_env_disable_and_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(HARDWARE_ENABLED_ENV, "0")
    disabled = HardwareMetricsSampler(tmp_path, "extract")
    assert disabled.enabled is False
    with disabled:
        pass
    assert not hardware_log_path(tmp_path).exists()

    monkeypatch.setenv(HARDWARE_ENABLED_ENV, "1")
    monkeypatch.setenv(HARDWARE_INTERVAL_ENV, "0")
    zero_int = HardwareMetricsSampler(tmp_path, "extract")
    assert zero_int.enabled is False

    monkeypatch.setenv(HARDWARE_INTERVAL_ENV, "12.5")
    configured = HardwareMetricsSampler(tmp_path, "extract")
    assert configured.enabled is True
    assert configured.interval_s == 12.5


def test_cli_extract_writes_hardware_jsonl_aligned_with_step_events(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv(HARDWARE_INTERVAL_ENV, "5")

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert (
        cli.main(
            [
                "extract",
                "--b1-empty",
                "unfiltered",
                "--no-probe-budget",
                *common,
                "--data-root",
                str(mini_data),
                "--max-new-tokens",
                "6",
                "--n-contrast",
                "4",
                "--seed",
                "0",
                "--layer",
                "1",
            ]
        )
        == 0
    )

    step_events = read_step_events(run_dir, "extract")
    hw_events = read_hardware_metrics(run_dir)
    assert len(step_events) >= 2
    assert len(hw_events) >= 1
    assert all(r["step"] == "extract" for r in hw_events)
    assert all(isinstance(r["ts_unix"], float) for r in hw_events)
    assert all(isinstance(r["gpus"], list) for r in hw_events)
    assert all("used_mb" in r["ram"] for r in hw_events)
    assert all("cpu_pct" in r["cpu"] for r in hw_events)
    # Timestamps are on the same timeline as extract.jsonl.
    assert hw_events[0]["ts_unix"] >= step_events[0]["ts_unix"] - 1.0
    assert hw_events[0]["ts_unix"] <= step_events[-1]["ts_unix"] + 1.0
