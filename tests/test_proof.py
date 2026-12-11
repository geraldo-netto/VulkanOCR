"""The busy-sampler, proven on counters it can actually read."""

import time

import pytest

from vulkanocr.device import VulkanDevice
from vulkanocr.proof import (
    FdinfoSnapshot,
    ProofDevice,
    ProofResult,
    ProofSample,
    busy_sampler,
    drm_fdinfo_snapshot,
    preferred_proof_result,
    process_fdinfo_result,
    proof_sampler,
    system_busy_result,
)


def test_the_sampler_collects_while_the_block_runs_and_stops_after(tmp_path):
    counter = tmp_path / "gpu_busy_percent"
    counter.write_text("37\n")
    with busy_sampler(paths=[counter]) as samples:
        time.sleep(0.08)
    collected = len(samples[counter])
    assert collected >= 2
    assert set(samples[counter]) == {37}
    # Stopped: nothing more arrives after the block.
    time.sleep(0.05)
    assert len(samples[counter]) == collected


def test_a_counter_that_stops_answering_is_skipped_not_fatal(tmp_path):
    vanishing = tmp_path / "gpu_busy_percent"
    vanishing.write_text("nonsense")
    with busy_sampler(paths=[vanishing]) as samples:
        time.sleep(0.05)
    assert samples[vanishing] == []


def test_result_counts_activity_only_from_selected_devices():
    selected = ProofDevice(1, "RX 6600 XT", 0x1002, 0x73FF)
    other = ProofDevice(0, "610M", 0x1002, 0x164E)
    result = ProofResult(
        provider="fake",
        scope="process",
        selected_devices=(selected,),
        samples=(
            ProofSample(other, "drm-engine-compute", 900),
            ProofSample(selected, "drm-engine-compute", 0),
        ),
        supported=True,
    )

    assert result.matching_samples == (ProofSample(selected, "drm-engine-compute", 0),)
    assert result.activity_observed is False


def test_unsupported_result_requires_an_explicit_reason():
    selected = ProofDevice(1, "GPU")

    result = ProofResult(
        provider="fake",
        scope="system",
        selected_devices=(selected,),
        samples=(),
        supported=False,
        unavailable_reason="driver exposes no telemetry counter",
    )

    assert result.supported is False
    assert result.unavailable_reason == "driver exposes no telemetry counter"


def test_missing_busy_counter_returns_explicit_unavailable_state():
    device = VulkanDevice(0, "Intel Arc", 0, 0x8086, 0x56A0)

    result = system_busy_result((device,), {})

    assert result.supported is False
    assert result.samples == ()
    assert result.unavailable_reason == "selected device exposes no gpu_busy_percent counter"


def test_busy_counter_for_another_device_cannot_count_as_selected_activity(tmp_path):
    counter = tmp_path / "card0/device/gpu_busy_percent"
    counter.parent.mkdir(parents=True)
    counter.write_text("91\n")
    (counter.parent / "vendor").write_text("0x1002\n")
    (counter.parent / "device").write_text("0x164e\n")
    selected = VulkanDevice(1, "RX 6600 XT", 0, 0x1002, 0x73FF)

    result = system_busy_result((selected,), {counter: [91]})

    assert result.supported is False
    assert result.activity_observed is False
    assert result.unavailable_reason == "no gpu_busy_percent counter matches the selected device"


def test_drm_fdinfo_returns_selected_process_engine_delta(tmp_path):
    fdinfo = tmp_path / "fdinfo"
    pci = tmp_path / "pci"
    fdinfo.mkdir()
    device_path = pci / "0000:08:00.0"
    device_path.mkdir(parents=True)
    (device_path / "vendor").write_text("0x1002\n")
    (device_path / "device").write_text("0x73ff\n")
    record = fdinfo / "4"
    record.write_text(
        "drm-driver:\tamdgpu\n"
        "drm-client-id:\t17\n"
        "drm-pdev:\t0000:08:00.0\n"
        "drm-engine-compute:\t100 ns\n"
    )
    before = drm_fdinfo_snapshot(fdinfo, pci)
    record.write_text(record.read_text().replace("100 ns", "900 ns"))
    after = drm_fdinfo_snapshot(fdinfo, pci)
    selected = VulkanDevice(1, "RX 6600 XT", 0, 0x1002, 0x73FF)

    result = process_fdinfo_result((selected,), before, after, pci_root=pci)

    assert result.supported is True
    assert result.scope == "process"
    assert result.provider == "drm-fdinfo"
    assert result.matching_samples[0].value == 800
    assert result.activity_observed is True


def test_supported_system_counter_is_explicit_fallback_for_missing_fdinfo():
    selected = ProofDevice(1, "RX 6600 XT", 0x1002, 0x73FF)
    process = ProofResult(
        "drm-fdinfo",
        "process",
        (selected,),
        (),
        False,
        "no process counters",
    )
    system = ProofResult(
        "amd-gpu-busy-percent",
        "system",
        (selected,),
        (ProofSample(selected, "gpu_busy_percent", 80),),
        True,
    )

    result = preferred_proof_result(process, system)

    assert result is system
    assert result.scope == "system"


@pytest.mark.parametrize(
    ("driver", "vendor", "device_id", "metric"),
    [
        ("amdgpu", 0x1002, 0x73FF, "drm-engine-compute"),
        ("i915", 0x8086, 0x56A0, "drm-engine-render"),
    ],
)
def test_amd_and_intel_fdinfo_engine_counters_are_supported(
    tmp_path, driver, vendor, device_id, metric
):
    fdinfo = tmp_path / "fdinfo"
    pci = tmp_path / "pci"
    fdinfo.mkdir()
    pdev = "0000:03:00.0"
    device_path = pci / pdev
    device_path.mkdir(parents=True)
    (device_path / "vendor").write_text(f"0x{vendor:04x}\n")
    (device_path / "device").write_text(f"0x{device_id:04x}\n")
    record = fdinfo / "5"
    prefix = (
        f"drm-driver:\t{driver}\n"
        f"drm-client-id:\t42\n"
        f"drm-pdev:\t{pdev}\n"
    )
    record.write_text(f"{prefix}{metric}:\t100 ns\n")
    selected = VulkanDevice(0, "Selected GPU", 0, vendor, device_id)

    with proof_sampler(
        (selected,), fdinfo_root=fdinfo, pci_root=pci, busy_paths=[]
    ) as capture:
        record.write_text(f"{prefix}{metric}:\t700 ns\n")

    result = capture.finished_result()
    assert result.provider == "drm-fdinfo"
    assert result.scope == "process"
    assert result.activity_observed is True
    assert result.matching_samples == (
        ProofSample(result.matching_samples[0].device, metric, 600),
    )


def test_amd_busy_percent_is_used_as_system_fallback(tmp_path):
    fdinfo = tmp_path / "fdinfo"
    fdinfo.mkdir()
    counter = tmp_path / "drm/card0/device/gpu_busy_percent"
    counter.parent.mkdir(parents=True)
    counter.write_text("63\n")
    (counter.parent / "vendor").write_text("0x1002\n")
    (counter.parent / "device").write_text("0x73ff\n")
    selected = VulkanDevice(0, "RX 6600 XT", 0, 0x1002, 0x73FF)

    with proof_sampler(
        (selected,), fdinfo_root=fdinfo, pci_root=counter.parent.parent, busy_paths=[counter]
    ) as capture:
        time.sleep(0.05)

    result = capture.finished_result()
    assert result.provider == "amd-gpu-busy-percent"
    assert result.scope == "system"
    assert result.activity_observed is True


def test_nvidia_without_engine_or_busy_counters_is_explicitly_unavailable(tmp_path):
    fdinfo = tmp_path / "fdinfo"
    fdinfo.mkdir()
    (fdinfo / "9").write_text(
        "drm-driver:\tnvidia\n"
        "drm-client-id:\t7\n"
        "drm-pdev:\t0000:01:00.0\n"
        "drm-memory-vram:\t1024 KiB\n"
    )
    selected = VulkanDevice(0, "NVIDIA GPU", 0, 0x10DE, 0x2684)

    with proof_sampler((selected,), fdinfo_root=fdinfo, busy_paths=[]) as capture:
        pass

    result = capture.finished_result()
    assert result.provider == "none"
    assert result.supported is False
    assert result.unavailable_reason is not None
    assert "no engine counters" in result.unavailable_reason
    assert "no gpu_busy_percent" in result.unavailable_reason


def test_matching_counter_that_cannot_be_read_is_unavailable(tmp_path):
    counter = tmp_path / "card0/device/gpu_busy_percent"
    counter.parent.mkdir(parents=True)
    (counter.parent / "vendor").write_text("0x1002\n")
    (counter.parent / "device").write_text("0x73ff\n")
    selected = VulkanDevice(0, "RX 6600 XT", 0, 0x1002, 0x73FF)

    result = system_busy_result((selected,), {counter: []}, pci_root=counter.parent.parent)

    assert result.supported is False
    assert result.unavailable_reason == "gpu_busy_percent counter produced no readable samples"


def test_wrong_device_fdinfo_cannot_prove_selected_device(tmp_path):
    fdinfo = tmp_path / "fdinfo"
    pci = tmp_path / "pci"
    fdinfo.mkdir()
    other_path = pci / "0000:03:00.0"
    other_path.mkdir(parents=True)
    (other_path / "vendor").write_text("0x8086\n")
    (other_path / "device").write_text("0x56a0\n")
    (fdinfo / "5").write_text(
        "drm-driver:\ti915\n"
        "drm-client-id:\t42\n"
        "drm-pdev:\t0000:03:00.0\n"
        "drm-engine-render:\t700 ns\n"
    )
    snapshot = drm_fdinfo_snapshot(fdinfo, pci)
    selected = VulkanDevice(0, "RX 6600 XT", 0, 0x1002, 0x73FF)

    result = process_fdinfo_result((selected,), {}, snapshot)

    assert result.supported is False
    assert result.activity_observed is False
    assert result.unavailable_reason == (
        "DRM fdinfo exposes no engine counters for the selected device"
    )


@pytest.mark.parametrize("after_metrics", [None, {"other": 1}, {"drm-engine-render": 5}])
def test_closed_fdinfo_is_distinct_from_zero_delta(tmp_path, after_metrics):
    """VOCR-0152"""
    selected = VulkanDevice(0, "GPU", 0, 0x1002, 0x1234)
    observed = ProofDevice(None, "device", 0x1002, 0x1234, "slot")
    key = ("amdgpu", "1", "slot")
    before: FdinfoSnapshot = {key: (observed, {"drm-engine-render": 5})}
    after: FdinfoSnapshot = {key: (observed, after_metrics)} if after_metrics is not None else {}
    slot = tmp_path / "slot"
    slot.mkdir()
    (slot / "vendor").write_text("0x1002")
    (slot / "device").write_text("0x1234")
    result = process_fdinfo_result((selected,), before, after, pci_root=tmp_path)
    assert result.supported == (after_metrics == {"drm-engine-render": 5})
    assert not result.activity_observed


@pytest.mark.parametrize("provider", ["fdinfo", "sysfs"])
def test_counter_on_unselected_pci_twin_cannot_prove_activity(tmp_path, provider):
    """VOCR-0162"""
    pci = tmp_path / "pci"
    fd = tmp_path / "fd"
    fd.mkdir()
    for slot in ("0000:01:00.0", "0000:02:00.0"):
        node = pci / slot
        node.mkdir(parents=True)
        (node / "vendor").write_text("0x1002")
        (node / "device").write_text("0x1234")
    selected = VulkanDevice(0, "twin", 0, 0x1002, 0x1234)
    other = pci / "0000:02:00.0"
    counter = other / "gpu_busy_percent"
    counter.write_text("85")
    record = "drm-driver: amdgpu\ndrm-client-id: 7\ndrm-pdev: 0000:02:00.0\n"
    if provider == "fdinfo":
        (fd / "2").write_text(record + "drm-engine-render: 1 ns\n")
    with proof_sampler(
        (selected,),
        fdinfo_root=fd,
        pci_root=pci,
        busy_paths=[counter] if provider == "sysfs" else [],
    ) as capture:
        if provider == "fdinfo":
            (fd / "2").write_text(record + "drm-engine-render: 5 ns\n")
        time.sleep(0.03)
    assert not capture.finished_result().supported


def test_benchmark_totals_count_each_drm_client_once(tmp_path, monkeypatch):
    """VOCR-0153"""
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import gpu_proof

    for fd, client in [(1, 5), (2, 5), (3, 6)]:
        (tmp_path / str(fd)).write_text(
            f"drm-driver: example\ndrm-pdev: slot\ndrm-client-id: {client}\n"
            "drm-engine-compute: 100 ns\ndrm-memory-vram: 16 KiB\n"
        )
    entries = list(tmp_path.iterdir())
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(entries))
    totals = gpu_proof.drm_counters()
    assert totals == {"drm-engine-compute":200,"drm-memory-vram":32}


def test_absent_pci_inventory_refuses_ambiguous_fdinfo(tmp_path):
    device = VulkanDevice(0, "gpu", 0, 1, 2)
    observed = ProofDevice(None, "gpu", 1, 2, "slot")
    snapshot: FdinfoSnapshot = {("driver", "client", "slot"): (observed, {"drm-engine-render": 1})}
    result = process_fdinfo_result((device,), snapshot, snapshot, pci_root=tmp_path / "missing")
    assert not result.supported
