"""Device policy: hardware only, discrete preferred, software refused."""

from itertools import product

import numpy as np
import pytest

from vulkanocr.device import HardwareVulkanUnavailableError, select_hardware_device


class FakeInfo:
    def __init__(self, name, kind, vendor_id=None, device_id=None):
        self._name = name
        self._kind = kind
        self._vendor_id = vendor_id
        self._device_id = device_id

    def device_name(self):
        return self._name

    def type(self):
        return self._kind

    def vendor_id(self):
        return self._vendor_id

    def device_id(self):
        return self._device_id


class FakeRuntime:
    # Set per test when the engine's loader is under test; typed loosely
    # because each test assigns its own fake class.
    Net: object = None

    def __init__(self, devices):
        self._devices = devices

    def get_gpu_count(self):
        return len(self._devices)

    def get_gpu_info(self, index):
        return self._devices[index]


def test_discrete_wins_over_integrated_regardless_of_order():
    runtime = FakeRuntime([FakeInfo("iGPU", 1), FakeInfo("dGPU", 0)])
    device = select_hardware_device(runtime)
    assert (device.index, device.name, device.kind) == (1, "dGPU", 0)


def test_device_identity_includes_runtime_pci_ids_when_available():
    info = FakeInfo("dGPU", 0, vendor_id=0x1002, device_id=0x73FF)

    device = select_hardware_device(FakeRuntime([info]))

    assert (device.vendor_id, device.device_id) == (0x1002, 0x73FF)


def test_the_software_rasteriser_is_never_selected():
    runtime = FakeRuntime([FakeInfo("llvmpipe", 3), FakeInfo("iGPU", 1)])
    assert select_hardware_device(runtime).name == "iGPU"


def test_software_only_is_a_refusal_not_a_fallback():
    runtime = FakeRuntime([FakeInfo("llvmpipe", 3)])
    with pytest.raises(HardwareVulkanUnavailableError):
        select_hardware_device(runtime)


def test_no_devices_is_a_refusal():
    with pytest.raises(HardwareVulkanUnavailableError):
        select_hardware_device(FakeRuntime([]))


def test_first_of_equal_ranks_is_deterministic():
    runtime = FakeRuntime([FakeInfo("dGPU-a", 0), FakeInfo("dGPU-b", 0)])
    assert select_hardware_device(runtime).name == "dGPU-a"


class _FakeNet:
    def __init__(self):
        self.cleared = 0
        self.opt = type("Opt", (), {})()

    def set_vulkan_device(self, _index):
        self.vulkan_device = _index

    def load_param(self, path):
        return 1 if "refuses" in path else 0

    def load_model(self, path):
        return 1 if "half-broken" in path else 0

    def clear(self):
        self.cleared += 1


class TestTheEngineReleasesWhatItHolds:
    """An engine holds ~700 MiB of VRAM; nothing freed it before (VOCR-0005)."""

    def engine(self, tmp_path, stem="model"):
        from vulkanocr.engine import OcrEngine, OcrModels

        runtime = FakeRuntime([FakeInfo("Radeon", 0)])
        runtime.Net = _FakeNet
        for name in (f"{stem}-det", f"{stem}-rec"):
            (tmp_path / f"{name}.param").write_text("7767517\n")
            (tmp_path / f"{name}.bin").write_bytes(b"")
        keys = tmp_path / "keys.txt"
        keys.write_text("a\nb\n")
        models = OcrModels(tmp_path / f"{stem}-det.param", tmp_path / f"{stem}-rec.param", keys)
        return OcrEngine(models, runtime=runtime)

    def test_close_clears_both_nets_and_is_safe_to_repeat(self, tmp_path):
        engine = self.engine(tmp_path)
        first, second = engine._det, engine._rec
        assert first is not None and second is not None

        engine.close()
        engine.close()

        assert (first.cleared, second.cleared) == (1, 1)
        assert engine._det is None and engine._rec is None

    def test_the_context_manager_closes_on_the_way_out(self, tmp_path):
        with self.engine(tmp_path) as engine:
            held = engine._det
        assert held is not None and held.cleared == 1

    def test_a_failed_second_load_frees_the_first_net(self, tmp_path):
        """The detection net must not be stranded on an object nobody gets."""
        from vulkanocr.engine import OcrEngine, OcrEngineError, OcrModels

        runtime = FakeRuntime([FakeInfo("Radeon", 0)])
        built = []

        class Recording(_FakeNet):
            def __init__(self):
                super().__init__()
                built.append(self)

        runtime.Net = Recording
        for name in ("good-det", "refuses-rec"):
            (tmp_path / f"{name}.param").write_text("7767517\n")
            (tmp_path / f"{name}.bin").write_bytes(b"")
        keys = tmp_path / "keys.txt"
        keys.write_text("a\n")
        models = OcrModels(tmp_path / "good-det.param", tmp_path / "refuses-rec.param", keys)

        import pytest

        with pytest.raises(OcrEngineError):
            OcrEngine(models, runtime=runtime)

        assert [net.cleared >= 1 for net in built] == [True] * len(built)


class TestHardwareDeviceEnumeration:
    """The parallel engine takes every hardware device, best first (VOCR-0034)."""

    def test_all_hardware_devices_come_back_ranked(self):
        from vulkanocr.device import hardware_devices

        runtime = FakeRuntime([FakeInfo("llvmpipe", 3), FakeInfo("iGPU", 1), FakeInfo("dGPU", 0)])
        devices = hardware_devices(runtime)

        assert [d.name for d in devices] == ["dGPU", "iGPU"]
        assert devices[0].index == 2  # ranked by capability, not enumeration order

    def test_the_software_rasteriser_never_joins_the_pool(self):
        from vulkanocr.device import hardware_devices

        with pytest.raises(HardwareVulkanUnavailableError):
            hardware_devices(FakeRuntime([FakeInfo("llvmpipe", 3)]))


class TestHalfAnEngineIsAskedFor:
    """A pool worker only recognises; its detection net was dead weight
    on every device (VOCR-0042)."""

    def engine(self, tmp_path, nets):
        from vulkanocr.engine import OcrEngine, OcrModels

        runtime = FakeRuntime([FakeInfo("Radeon", 0)])
        runtime.Net = _FakeNet
        for name in ("model-det", "model-rec"):
            (tmp_path / f"{name}.param").write_text("7767517\n")
            (tmp_path / f"{name}.bin").write_bytes(b"")
        keys = tmp_path / "keys.txt"
        keys.write_text("a\nb\n")
        models = OcrModels(tmp_path / "model-det.param", tmp_path / "model-rec.param", keys)
        return OcrEngine(models, runtime=runtime, nets=nets)

    def test_a_recognition_only_engine_loads_no_detection_net(self, tmp_path):
        import numpy as np
        import pytest

        from vulkanocr.engine import OcrEngineError

        engine = self.engine(tmp_path, ("rec",))
        assert engine._det is None and engine._rec is not None
        with pytest.raises(OcrEngineError) as refusal:
            engine.detect(np.zeros((4, 4, 3), dtype=np.uint8))
        assert refusal.value.code == "net-unloaded"

    def test_asking_for_no_net_at_all_is_refused(self, tmp_path):
        import pytest

        from vulkanocr.engine import OcrEngineError

        with pytest.raises(OcrEngineError) as refusal:
            self.engine(tmp_path, ())
        assert refusal.value.code == "nets-invalid"

    def test_a_recognition_only_engine_ignores_a_missing_detection_graph(self, tmp_path):
        """The halves asked for are the halves that must exist (VOCR-0052)."""
        from vulkanocr.engine import OcrEngine, OcrModels

        runtime = FakeRuntime([FakeInfo("Radeon", 0)])
        runtime.Net = _FakeNet
        for name in ("model-rec",):
            (tmp_path / f"{name}.param").write_text("7767517\n")
            (tmp_path / f"{name}.bin").write_bytes(b"")
        keys = tmp_path / "keys.txt"
        keys.write_text("a\nb\n")
        models = OcrModels(tmp_path / "absent-det.param", tmp_path / "model-rec.param", keys)

        engine = OcrEngine(models, runtime=runtime, nets=("rec",))
        assert engine._det is None and engine._rec is not None

    def test_an_orientation_only_engine_uses_the_same_options_device_and_lifecycle(self, tmp_path):
        from vulkanocr.engine import OcrEngine, OcrModels
        from vulkanocr.options import InferenceOptions

        runtime = FakeRuntime([FakeInfo("Radeon", 0)])
        runtime.Net = _FakeNet
        orientation = tmp_path / "orientation.param"
        orientation.write_text("7767517\n", encoding="utf-8")
        orientation.with_suffix(".bin").write_bytes(b"")
        keys = tmp_path / "keys.txt"
        keys.write_text("a\nb\n", encoding="utf-8")
        options = InferenceOptions.fp16()
        models = OcrModels(
            tmp_path / "absent-det.param",
            tmp_path / "absent-rec.param",
            keys,
            orientation_param=orientation,
        )

        engine = OcrEngine(models, runtime=runtime, options=options, nets=("ori",))
        held = engine._ori

        assert engine._det is None and engine._rec is None and held is not None
        assert held.vulkan_device == 0
        for name in InferenceOptions.__dataclass_fields__:
            assert getattr(held.opt, name) == getattr(options, name)
        engine.close()
        engine.close()
        assert held.cleared == 1 and engine._ori is None


class TestEngineInputValidation:
    def engine(self, tmp_path, **options):
        from vulkanocr.engine import OcrEngine, OcrModels

        runtime = FakeRuntime([FakeInfo("Radeon", 0)])
        runtime.Net = _FakeNet
        for name in ("model-det", "model-rec"):
            (tmp_path / f"{name}.param").write_text("7767517\n")
            (tmp_path / f"{name}.bin").write_bytes(b"")
        keys = tmp_path / "keys.txt"
        keys.write_text("a\nb\n")
        models = OcrModels(tmp_path / "model-det.param", tmp_path / "model-rec.param", keys)
        return OcrEngine(models, runtime=runtime, **options)

    @pytest.mark.parametrize("shape", [(0, 4, 3), (4, 0, 3)])
    def test_empty_image_dimensions_are_refused_before_detection(self, tmp_path, shape):
        from vulkanocr.engine import OcrEngineError

        with self.engine(tmp_path) as engine, pytest.raises(OcrEngineError) as caught:
            engine.detect(np.empty(shape, dtype=np.uint8))
        assert caught.value.code == "image-invalid"

    @pytest.mark.parametrize("target_size", [0, -1, "not-an-integer", None])
    def test_target_size_must_be_a_positive_integer(self, tmp_path, target_size):
        from vulkanocr.engine import OcrEngineError

        with pytest.raises(OcrEngineError) as caught:
            self.engine(tmp_path, target_size=target_size)
        assert caught.value.code == "target-size-invalid"

    @pytest.mark.parametrize(
        "patch",
        [
            pytest.param(np.zeros((48, 0, 3), dtype=np.uint8), id="empty"),
            pytest.param(np.zeros((47, 10, 3), dtype=np.uint8), id="height"),
            pytest.param(np.zeros((48, 10), dtype=np.uint8), id="channels"),
            pytest.param(np.zeros((48, 10, 3), dtype=np.float32), id="dtype"),
        ],
    )
    def test_invalid_recognition_patches_are_refused_before_ncnn(self, tmp_path, patch):
        from vulkanocr.engine import OcrEngineError

        with self.engine(tmp_path) as engine, pytest.raises(OcrEngineError) as caught:
            engine.recognise(patch)
        assert caught.value.code == "patch-invalid"

    def test_model_dictionary_class_mismatch_is_a_stable_refusal(self, tmp_path):
        from vulkanocr.engine import OcrEngineError

        with self.engine(tmp_path) as engine, pytest.raises(OcrEngineError) as caught:
            engine.decode(np.zeros((4, 5), dtype=np.float32))
        assert caught.value.code == "dictionary-mismatch"
        assert "5 classes" in caught.value.detail

    def test_invalid_detection_output_is_a_stable_refusal(self, tmp_path, monkeypatch):
        from vulkanocr.detection import DetectionOutputError
        from vulkanocr.engine import OcrEngineError

        def incompatible_output(*_args):
            raise DetectionOutputError("detection output has shape (4,)")

        monkeypatch.setattr("vulkanocr.engine.detect_regions", incompatible_output)
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.engine(tmp_path) as engine, pytest.raises(OcrEngineError) as caught:
            engine.detect(image)

        assert caught.value.code == "detection-output-invalid"
        assert caught.value.detail == "detection output has shape (4,)"

    def test_invalid_recognition_output_is_a_stable_refusal(self, tmp_path, monkeypatch):
        from vulkanocr.engine import OcrEngineError
        from vulkanocr.recognition import RecognitionOutputError

        def incompatible_output(*_args):
            raise RecognitionOutputError("recognition output has rank 1")

        monkeypatch.setattr("vulkanocr.engine.patch_logits", incompatible_output)
        patch = np.zeros((48, 8, 3), dtype=np.uint8)
        with self.engine(tmp_path) as engine, pytest.raises(OcrEngineError) as caught:
            engine.logits(patch)

        assert caught.value.code == "recognition-output-invalid"
        assert caught.value.detail == "recognition output has rank 1"

    @pytest.mark.parametrize("stage", ["detection", "recognition", "orientation"])
    def test_native_inference_failures_have_stage_specific_codes(self, stage):
        from vulkanocr.engine import OcrEngine, OcrEngineError
        from vulkanocr.inference import NcnnInferenceError

        native = NcnnInferenceError(stage, "extract", "ncnn returned -1")
        stable = OcrEngine._stable_inference_error(native)

        assert isinstance(stable, OcrEngineError)
        assert stable.code == f"{stage}-inference-failed"
        assert stable.detail == "extract failed: ncnn returned -1"

    @pytest.mark.parametrize(
        ("function", "method", "stage", "shape"),
        [
            ("detect_regions", "detect", "detection", (8, 8, 3)),
            ("patch_logits", "logits", "recognition", (48, 8, 3)),
        ],
    )
    def test_engine_boundaries_translate_native_failures(
        self, tmp_path, monkeypatch, function, method, stage, shape
    ):
        from vulkanocr.engine import OcrEngineError
        from vulkanocr.inference import NcnnInferenceError

        def native_failure(*_args):
            raise NcnnInferenceError(stage, "input", "ncnn returned -2")

        monkeypatch.setattr(f"vulkanocr.engine.{function}", native_failure)
        value = np.zeros(shape, dtype=np.uint8)
        with self.engine(tmp_path) as engine, pytest.raises(OcrEngineError) as caught:
            getattr(engine, method)(value)

        assert caught.value.code == f"{stage}-inference-failed"
        assert caught.value.detail == "input failed: ncnn returned -2"


class TestInferenceOptionsAreApplied:
    _PRECISION_FIELDS = (
        "use_fp16_packed",
        "use_fp16_storage",
        "use_fp16_arithmetic",
        "use_int8_inference",
        "use_int8_packed",
        "use_int8_storage",
        "use_int8_arithmetic",
    )

    def models_and_runtime(self, tmp_path):
        from vulkanocr.engine import OcrModels

        built = []

        class RecordingNet(_FakeNet):
            def __init__(self):
                super().__init__()
                built.append(self)

        runtime = FakeRuntime([FakeInfo("Radeon", 0)])
        runtime.Net = RecordingNet
        for name in ("model-det", "model-rec"):
            (tmp_path / f"{name}.param").write_text("7767517\n")
            (tmp_path / f"{name}.bin").write_bytes(b"")
        keys = tmp_path / "keys.txt"
        keys.write_text("a\nb\n")
        models = OcrModels(tmp_path / "model-det.param", tmp_path / "model-rec.param", keys)
        return models, runtime, built

    def test_every_fp16_and_int8_combination_reaches_every_net(self, tmp_path):
        from vulkanocr import InferenceOptions, OcrEngine

        models, runtime, built = self.models_and_runtime(tmp_path)
        for values in product((False, True), repeat=len(self._PRECISION_FIELDS)):
            expected = dict(zip(self._PRECISION_FIELDS, values, strict=True))
            options = InferenceOptions(**expected)
            with OcrEngine(models, runtime=runtime, options=options):
                nets = built[-2:]
                assert len(nets) == 2
                for net in nets:
                    assert {name: getattr(net.opt, name) for name in expected} == expected
                    assert net.opt.use_vulkan_compute is True
                    assert net.vulkan_device == 0

    def test_vulkan_false_skips_device_pinning(self, tmp_path):
        from vulkanocr import InferenceOptions, OcrEngine

        models, runtime, built = self.models_and_runtime(tmp_path)
        with OcrEngine(
            models,
            runtime=runtime,
            options=InferenceOptions(use_vulkan_compute=False),
        ):
            assert all(not hasattr(net, "vulkan_device") for net in built)
            assert all(net.opt.use_vulkan_compute is False for net in built)


@pytest.fixture
def model_pair(tmp_path):
    from vulkanocr.engine import OcrModels

    for name in ("det", "rec"):
        (tmp_path / f"{name}.param").touch()
        (tmp_path / f"{name}.bin").touch()
    keys = tmp_path / "keys.txt"
    keys.write_text("A\nB\n")
    return OcrModels(tmp_path / "det.param", tmp_path / "rec.param", keys)


def review_runtime():
    runtime = FakeRuntime([FakeInfo("gpu", 0), FakeInfo("software", 3)])
    runtime.Net = _FakeNet
    return runtime


@pytest.mark.parametrize("index", [1, 2, -1])
def test_explicit_device_must_resolve_to_hardware(model_pair, index):
    """VOCR-0132"""
    from vulkanocr import OcrEngine
    from vulkanocr.device import VulkanDevice

    with pytest.raises(HardwareVulkanUnavailableError):
        OcrEngine(model_pair, runtime=review_runtime(), device=VulkanDevice(index, "gpu", 0))
    with OcrEngine(
        model_pair, runtime=review_runtime(), device=VulkanDevice(0, "gpu", 0)
    ) as engine:
        assert engine.device_name == "gpu"


@pytest.mark.parametrize("value", [True, 1.9, float("inf")])
def test_target_size_refuses_coercion(model_pair, value):
    """VOCR-0159"""
    from vulkanocr import OcrEngine, OcrEngineError

    with pytest.raises(OcrEngineError, match="target-size-invalid"):
        OcrEngine(model_pair, runtime=review_runtime(), target_size=value)


def test_precision_applies_to_loaded_components(model_pair):
    """VOCR-0147"""
    from dataclasses import replace

    from vulkanocr import InferenceOptions, OcrEngine, OcrEngineError

    models = replace(
        model_pair, recognizer_required_precision="int8", detector_required_precision="fp32"
    )
    runtime = review_runtime()
    with pytest.raises(OcrEngineError, match="precision"):
        OcrEngine(models, runtime=runtime)
    with OcrEngine(models, runtime=runtime, nets=("det",)):
        pass
    with OcrEngine(models, runtime=runtime, nets=("rec",), options=InferenceOptions.int8()):
        pass


@pytest.mark.parametrize("failure", ["decode", "io"])
def test_dictionary_read_failure_is_stable(model_pair, monkeypatch, failure):
    """VOCR-0148"""
    from pathlib import Path

    from vulkanocr import OcrEngine, OcrEngineError

    model_pair.dictionary.write_bytes(b"\xff")
    if failure == "io":

        def denied(*args, **kwargs):
            raise PermissionError("test denial")

        monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(OcrEngineError, match="dictionary-invalid") as caught:
        OcrEngine(model_pair, runtime=review_runtime())
    assert str(model_pair.dictionary) in str(caught.value)


@pytest.mark.parametrize("includes_blank", [False, True])
def test_dictionary_allows_one_usable_character(model_pair, includes_blank):
    """VOCR-0149"""
    from dataclasses import replace

    from vulkanocr import OcrEngine, OcrEngineError

    models = replace(model_pair, dictionary_includes_blank=includes_blank)
    models.dictionary.write_text(("\n" if includes_blank else "") + "A\n")
    with OcrEngine(models, runtime=review_runtime()) as engine:
        assert engine.decode(np.array([[0, 1]]))[0] == "A"
    models.dictionary.write_text("\n" if includes_blank else "")
    with pytest.raises(OcrEngineError, match="dictionary-invalid"):
        OcrEngine(models, runtime=review_runtime())


def test_explicit_hardware_identity_must_still_match(model_pair):
    """VOCR-0132. A stale index can now point at another hardware GPU."""
    from vulkanocr import OcrEngine
    from vulkanocr.device import VulkanDevice

    with pytest.raises(HardwareVulkanUnavailableError):
        OcrEngine(model_pair, runtime=review_runtime(), device=VulkanDevice(0, "old GPU", 0))
