"""Worker-process adapter behavior without a GPU or child process."""

import sys
from queue import Queue
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from vulkanocr.device import VulkanDevice
from vulkanocr.engine import OcrEngineError, OcrModels
from vulkanocr.options import InferenceOptions
from vulkanocr.workers import MultiprocessingWorkerFleet, worker_main


class FakeProcess:
    def __init__(self, *, alive=True, exitcode=None):
        self._alive = alive
        self.exitcode = exitcode
        self.started = False

    def start(self):
        self.started = True

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        self._alive = False

    def close(self):
        assert not self._alive

    def terminate(self):
        self._alive = False


class FakeQueue(Queue):
    def __init__(self):
        super().__init__()
        self.closed = False
        self.cancelled = False
        self.sent = []

    def put(self, item, *args, **kwargs):
        self.sent.append(item)
        return super().put(item, *args, **kwargs)

    def close(self):
        self.closed = True

    def cancel_join_thread(self):
        self.cancelled = True


class SilentContext:
    def __init__(self):
        self.queues = []
        self.processes = []
        self.Queue = self._queue
        self.Process = self._process

    def _queue(self):
        queue = FakeQueue()
        self.queues.append(queue)
        return queue

    def _process(self, **_kwargs):
        process = FakeProcess()
        self.processes.append(process)
        return process


def _fleet(replies, devices, processes):
    fleet = MultiprocessingWorkerFleet.__new__(MultiprocessingWorkerFleet)
    fleet._replies = replies
    fleet._devices = {device.index: device for device in devices}
    fleet._requests = {device.index: FakeQueue() for device in devices}
    fleet._processes = {
        device.index: process for device, process in zip(devices, processes, strict=True)
    }
    fleet._names = {device.index: device.name for device in devices}
    fleet._costs = dict.fromkeys(fleet._names, 1.0)
    fleet._inflight = {}
    fleet._response_timeout_s = 120.0
    fleet._closed = False
    fleet._generation = None
    return fleet


def test_worker_error_retires_device_and_preserves_cause():
    replies = FakeQueue()
    replies.put(("error", 1, "RuntimeError('driver reset')"))
    fleet = _fleet(
        replies,
        [SimpleNamespace(index=1, name="iGPU")],
        [FakeProcess(alive=True)],
    )

    with pytest.raises(OcrEngineError) as caught:
        fleet.answer()

    assert caught.value.code == "worker-failed"
    assert "iGPU" in caught.value.detail and "driver reset" in caught.value.detail
    assert fleet.count == 0


def test_dead_worker_is_a_named_refusal():
    fleet = _fleet(
        FakeQueue(),
        [SimpleNamespace(index=0, name="Fast GPU")],
        [FakeProcess(alive=False, exitcode=-9)],
    )

    with pytest.raises(OcrEngineError) as caught:
        fleet.answer()

    assert caught.value.code == "worker-died"
    assert "Fast GPU" in caught.value.detail and "-9" in caught.value.detail


def test_close_is_idempotent_and_reaps_every_process():
    processes = [FakeProcess(), FakeProcess()]
    fleet = _fleet(
        FakeQueue(),
        [SimpleNamespace(index=0, name="A"), SimpleNamespace(index=1, name="B")],
        processes,
    )
    channels = list(fleet._requests.values())

    fleet.close()
    fleet.close()

    assert [channel.sent for channel in channels] == [[None], [None]]
    assert all(not process.is_alive() for process in processes)
    assert all(channel.closed and channel.cancelled for channel in channels)


def test_each_worker_loads_and_closes_one_recognition_only_engine(monkeypatch):
    from vulkanocr import workers

    built = []

    class FakeEngine:
        device_name = "GPU"

        def __init__(self, *_args, **kwargs):
            self.nets = kwargs["nets"]
            self.closed = False
            built.append(self)

        def recognise(self, _patch):
            return ("", 0.0)

        def close(self):
            self.closed = True

    runtime = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ncnn", runtime)
    monkeypatch.setattr(workers, "OcrEngine", FakeEngine)
    monkeypatch.setattr(
        workers,
        "hardware_devices",
        lambda _runtime: (
            SimpleNamespace(index=0, name="GPU 0"),
            SimpleNamespace(index=1, name="GPU 1"),
        ),
    )
    for index in (0, 1):
        requests, replies = Queue(), Queue()
        requests.put(None)
        worker_main(
            index,
            cast(OcrModels, object()),
            InferenceOptions(),
            requests,
            replies,
        )
        assert replies.get()[0] == "ready"

    assert [engine.nets for engine in built] == [("rec",), ("rec",)]
    assert all(engine.closed for engine in built)


def test_live_silent_worker_hits_configured_startup_deadline_and_closes_fleet():
    context = SilentContext()
    device = cast(VulkanDevice, SimpleNamespace(index=0, name="Silent GPU"))

    with pytest.raises(OcrEngineError) as caught:
        MultiprocessingWorkerFleet(
            cast(OcrModels, object()),
            (device,),
            InferenceOptions(),
            context=context,
            ready_timeout_s=0.01,
        )

    assert caught.value.code == "worker-start-timeout"
    assert "0.01 seconds" in caught.value.detail
    assert context.queues[1].sent == [None]
    assert all(queue.closed and queue.cancelled for queue in context.queues)
    assert all(not process.is_alive() for process in context.processes)


def test_live_silent_worker_hits_inference_response_deadline():
    process = FakeProcess(alive=True)
    fleet = _fleet(
        FakeQueue(),
        [SimpleNamespace(index=0, name="Silent GPU")],
        [process],
    )
    fleet._response_timeout_s = 0.01
    fleet.send(0, 4, 7, np.zeros((48, 96, 3), dtype=np.uint8))
    fleet.send(0, 3, 2, np.zeros((48, 48, 3), dtype=np.uint8))

    with pytest.raises(OcrEngineError) as caught:
        fleet.answer()

    assert caught.value.code == "worker-response-timeout"
    assert "0.01 seconds" in caught.value.detail
    assert fleet.count == 0
    assert fleet._inflight == {}
    assert not process.is_alive()


def test_failed_read_cannot_expire_next_page(monkeypatch):
    """VOCR-0133"""
    from vulkanocr import workers

    clock = [0.0]
    monkeypatch.setattr(workers.time, "monotonic", lambda: clock[0])
    replies = FakeQueue()
    fleet = _fleet(
        replies, [VulkanDevice(i, str(i), 0) for i in range(2)], [FakeProcess(), FakeProcess()]
    )
    patch = np.zeros((48, 1, 3), np.uint8)
    for index in range(2):
        fleet.send(index, 1, index, patch)
    replies.put(("error", 1, "failed"))
    replies.put(("done", 0, 1, 0, ("old", 1), 1))
    with pytest.raises(OcrEngineError, match="worker-failed"):
        fleet.answer()
    clock[0] = 130
    fleet.send(0, 2, 0, patch)
    replies.put(("done", 0, 2, 0, ("new", 1), 1))
    assert fleet.answer().generation == 1
    assert fleet.answer().result == ("new", 1)
    assert fleet.count == 1


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
@pytest.mark.parametrize("name", ["ready_timeout_s", "response_timeout_s"])
def test_worker_deadline_requires_finite_value(name, value):
    """VOCR-0141"""

    def disallow_queue():
        pytest.fail("invalid deadline reached queue allocation")

    with pytest.raises(ValueError, match=name):
        MultiprocessingWorkerFleet(
            cast(OcrModels, object()),
            (VulkanDevice(0, "gpu", 0),),
            InferenceOptions(),
            context=SimpleNamespace(Queue=disallow_queue),
            **{name: value},
        )


def _ready_child(index, _models, _options, requests, replies):
    replies.put(("ready", index, "test GPU", 1.0))
    requests.get()


def test_closed_fleets_release_descriptors_while_referenced():
    """VOCR-0138"""
    import multiprocessing as mp
    from pathlib import Path

    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        pytest.skip("requires Linux descriptor accounting")
    context = mp.get_context("spawn")
    # Start the shared resource tracker before measuring per-fleet descriptors.
    warmup = context.Queue()
    warmup.close()
    del warmup
    before = len(list(fd_dir.iterdir()))
    retained = []
    for _ in range(3):
        fleet = MultiprocessingWorkerFleet(
            cast(OcrModels, None),
            (VulkanDevice(0, "test GPU", 0),),
            InferenceOptions(),
            context=context,
            target=_ready_child,
        )
        retained.append(fleet)
        fleet.close()
        fleet.close()
    assert len(list(fd_dir.iterdir())) == before
    assert all(fleet.count == 0 for fleet in retained)


@pytest.mark.parametrize("operation", ["close", "retire"])
def test_unsettled_process_has_a_retryable_cleanup_owner(operation):
    """VOCR-0139"""

    class Stubborn(FakeProcess):
        def join(self, timeout=None):
            pass

        def terminate(self):
            pass

        def kill(self):
            pass

    process = Stubborn()
    fleet = _fleet(FakeQueue(), [VulkanDevice(0, "gpu", 0)], [process])
    with pytest.raises(OcrEngineError, match="worker-shutdown"):
        if operation == "close":
            fleet.close()
        else:
            fleet._retire(0, force=True)
    assert fleet._processes[0] is process
    process._alive = False
    fleet.close()
    assert not fleet._processes


def test_retired_worker_refuses_new_work():
    fleet = _fleet(FakeQueue(), [VulkanDevice(0, "test GPU", 0)], [FakeProcess()])
    fleet._retire(0)
    with pytest.raises(OcrEngineError, match="worker-unavailable"):
        fleet.send(0, 1, 0, np.zeros((48, 2, 3), np.uint8))


def _waiting_child(index, _models, _options, _requests, replies):
    import threading

    replies.put(("ready", index, "test GPU", 1.0))
    threading.Event().wait()


def test_retiring_dead_reader_settles_blocked_request_feeder():
    """VOCR-0138. A full request pipe still has a feeder after its process dies."""
    fleet = MultiprocessingWorkerFleet(
        cast(OcrModels, None), (VulkanDevice(0, "test GPU", 0),), InferenceOptions(),
        target=_waiting_child,
    )
    try:
        fleet.send(0, 1, 0, np.zeros((48, 4096, 3), np.uint8))
        feeder = fleet._requests[0]._thread
        fleet._retire(0, force=True)
        feeder.join(timeout=1)
        assert not feeder.is_alive()
    finally:
        fleet.close()
