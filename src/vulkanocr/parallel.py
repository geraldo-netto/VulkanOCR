"""Read one page with recognition work distributed across hardware GPUs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any, Protocol

import numpy as np

from .device import VulkanDevice, hardware_devices
from .engine import OcrEngine, OcrEngineError, OcrModels, OcrResult, assemble_result
from .options import InferenceOptions
from .policy import FalsePositivePolicy, RecognitionContext
from .scheduling import CropScheduler
from .workers import MultiprocessingWorkerFleet, WorkerFleet


class PrimaryEngine(Protocol):
    @property
    def device_name(self) -> str: ...

    @property
    def devices(self) -> tuple[VulkanDevice, ...]: ...

    def crops(self, rgb: np.ndarray) -> list[tuple]: ...

    def recognise(self, patch: np.ndarray) -> tuple[str, float]: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _ParallelComponents:
    options: InferenceOptions
    primary: PrimaryEngine
    fleet: WorkerFleet | None
    fallback_factory: Callable[[], PrimaryEngine] | None


def _primary_nets(models: OcrModels, device_count: int) -> tuple[str, ...]:
    has_orientation = getattr(models, "orientation_param", None) is not None
    if device_count == 1:
        return ("det", "ori", "rec") if has_orientation else ("det", "rec")
    return ("det", "ori") if has_orientation else ("det",)


def _wire_components(
    models: OcrModels,
    *,
    options: InferenceOptions | None,
    runtime: Any,
    device_provider: Callable[[Any], tuple] | None,
    engine_factory: Callable[..., PrimaryEngine] | None,
    fleet_factory: Callable[..., WorkerFleet] | None,
    worker_ready_timeout_s: float,
    worker_response_timeout_s: float,
) -> _ParallelComponents:
    """Concrete construction kept outside OCR orchestration."""
    if runtime is None:
        try:
            import ncnn as runtime  # type: ignore[no-redef]  # noqa: PLC0415
        except ImportError as error:  # pragma: no cover
            raise OcrEngineError("runtime-missing", "ncnn is not installed") from error
    resolved = options if options is not None else InferenceOptions()
    devices = tuple((device_provider or hardware_devices)(runtime))
    build_engine = engine_factory or OcrEngine
    primary_nets = _primary_nets(models, len(devices))
    primary = build_engine(
        models,
        runtime=runtime,
        options=resolved,
        device=devices[0],
        nets=primary_nets,
    )
    if len(devices) == 1:
        return _ParallelComponents(resolved, primary, None, None)
    try:
        if fleet_factory is None:
            fleet = MultiprocessingWorkerFleet(
                models,
                devices,
                resolved,
                ready_timeout_s=worker_ready_timeout_s,
                response_timeout_s=worker_response_timeout_s,
            )
        else:
            fleet = fleet_factory(models, devices, resolved)
    except BaseException:
        primary.close()
        raise

    def build_fallback() -> PrimaryEngine:
        return build_engine(
            models,
            runtime=runtime,
            options=resolved,
            device=devices[0],
            nets=("rec",),
        )

    return _ParallelComponents(resolved, primary, fleet, build_fallback)


class ParallelOcr:
    """Detect once, schedule recognition crops, assemble in reading order."""

    def __init__(
        self,
        models: OcrModels,
        *,
        options: InferenceOptions | None = None,
        runtime: Any = None,
        device_provider: Callable[[Any], tuple] | None = None,
        engine_factory: Callable[..., PrimaryEngine] | None = None,
        fleet_factory: Callable[..., WorkerFleet] | None = None,
        worker_ready_timeout_s: float = 30.0,
        worker_response_timeout_s: float = 120.0,
        false_positive_policy: FalsePositivePolicy | None = None,
        recognition_context: RecognitionContext | None = None,
    ):
        components = _wire_components(
            models,
            options=options,
            runtime=runtime,
            device_provider=device_provider,
            engine_factory=engine_factory,
            fleet_factory=fleet_factory,
            worker_ready_timeout_s=worker_ready_timeout_s,
            worker_response_timeout_s=worker_response_timeout_s,
        )
        self._options = components.options
        self._primary = components.primary
        self._fleet = components.fleet
        self._fallback_factory = components.fallback_factory
        self._fallback: PrimaryEngine | None = None
        self._generation = 0
        self._closed = False
        self._read_lock = Lock()
        self._false_positive_policy = false_positive_policy
        self._recognition_context = recognition_context

    def _assemble(self, device_name: str, recognised) -> OcrResult:
        return assemble_result(
            device_name,
            recognised,
            false_positive_policy=self._false_positive_policy,
            recognition_context=self._recognition_context,
        )

    @property
    def device_names(self) -> tuple[str, ...]:
        return tuple(device.name for device in self.devices)

    @property
    def devices(self) -> tuple[VulkanDevice, ...]:
        if self._fleet is None:
            return self._primary.devices
        devices = {device.index: device for device in self._primary.devices}
        for device in self._fleet.devices:
            devices.setdefault(device.index, device)
        return tuple(devices.values())

    @property
    def device_name(self) -> str:
        return " + ".join(self.device_names)

    def read(self, rgb: np.ndarray) -> OcrResult:
        """Recognise every text line, crops shared across active workers."""
        if not self._read_lock.acquire(blocking=False):
            raise OcrEngineError("reader-busy", "another operation owns this reader")
        try:
            if self._closed:
                raise OcrEngineError("reader-closed", "this reader is closed")
            return self._read_page(rgb)
        finally:
            self._read_lock.release()

    def _read_page(self, rgb: np.ndarray) -> OcrResult:
        self._generation += 1
        generation = self._generation
        pairs = self._primary.crops(rgb)
        if self._fleet is None:
            return self._assemble(
                self._primary.device_name,
                ((region, self._primary.recognise(patch)) for region, patch in pairs),
            )
        if not pairs:
            return self._assemble(self.device_name, ())
        if self._fleet.count == 0:
            recognizer = self._fallback_recognizer()
            return self._assemble(
                recognizer.device_name,
                ((region, recognizer.recognise(patch)) for region, patch in pairs),
            )
        return self._assemble(self.device_name, self._dispatch(generation, pairs))

    def _fallback_recognizer(self) -> PrimaryEngine:
        if self._fallback is None:
            if self._fallback_factory is None:
                raise OcrEngineError(
                    "worker-unavailable", "no preferred-device recognition fallback is available"
                )
            self._fallback = self._fallback_factory()
        return self._fallback

    def _dispatch(self, generation: int, pairs: list[tuple]) -> list:
        fleet = self._fleet
        if fleet is None:
            raise OcrEngineError("worker-unavailable", "the recognition worker fleet is absent")
        results: list[Any] = [None] * len(pairs)
        scheduler = CropScheduler(fleet.costs, [pair[1].shape[1] for pair in pairs])
        outstanding = 0

        def assign() -> None:
            nonlocal outstanding
            for assignment in scheduler.assignments():
                patch = pairs[assignment.crop_index][1]
                fleet.send(
                    assignment.device_index,
                    generation,
                    assignment.crop_index,
                    patch,
                )
                outstanding += 1

        assign()
        while outstanding:
            reply = fleet.answer()
            if reply.generation != generation:
                continue
            outstanding -= 1
            region, _patch = pairs[reply.crop_index]
            scheduler.complete(reply.device_index, reply.crop_index, reply.elapsed_ms)
            fleet.update_cost(reply.device_index, scheduler.costs[reply.device_index])
            results[reply.crop_index] = (region, reply.result)
            assign()
        return results

    def close(self) -> None:
        with self._read_lock:
            was_closed = self._closed
            self._closed = True
            if self._fleet is not None:
                self._fleet.close()
                self._fleet = None
            elif was_closed:
                return
            if self._fallback is not None:
                self._fallback.close()
            self._primary.close()

    def __enter__(self) -> ParallelOcr:
        return self

    def __exit__(self, *_exception) -> None:
        self.close()


__all__ = ["ParallelOcr", "PrimaryEngine"]
