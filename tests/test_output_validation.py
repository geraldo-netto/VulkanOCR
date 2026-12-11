"""Inference-output failures cross the engine boundary without native execution."""

from types import SimpleNamespace

import numpy as np
import pytest

from vulkanocr.engine import OcrEngine, OcrEngineError, OcrModels
from vulkanocr.options import InferenceOptions


class FakeMat:
    PixelType = SimpleNamespace(PIXEL_RGB2BGR=1)

    @classmethod
    def from_pixels(cls, *_args):
        return cls()

    @classmethod
    def from_pixels_resize(cls, *_args):
        return cls()

    def substract_mean_normalize(self, *_args):
        pass


class FakeNet:
    def __init__(self, output):
        self.output = output
        self.opt = SimpleNamespace()

    def load_param(self, _path):
        return 0

    def load_model(self, _path):
        return 0

    def clear(self):
        pass

    def create_extractor(self):
        return SimpleNamespace(input=lambda *_args: 0, extract=lambda _name: (0, self.output))


@pytest.fixture
def engine_factory(tmp_path):
    for stage in ("det", "rec", "ori"):
        (tmp_path / f"{stage}.param").write_text("7767517\n", encoding="utf-8")
        (tmp_path / f"{stage}.bin").write_bytes(b"")
    keys = tmp_path / "keys.txt"
    keys.write_text("a\nb\n", encoding="utf-8")
    models = OcrModels(
        tmp_path / "det.param", tmp_path / "rec.param", keys,
        orientation_param=tmp_path / "ori.param",
    )

    def build(output):
        runtime = SimpleNamespace(
            Net=lambda: FakeNet(output),
            Mat=FakeMat,
            BorderType=SimpleNamespace(BORDER_CONSTANT=0),
            copy_make_border=lambda *_args: None,
        )
        return OcrEngine(
            models, runtime=runtime, device=SimpleNamespace(index=0, name="test device"),
            options=InferenceOptions(use_vulkan_compute=False), target_size=32,
        )

    return build


OUTPUTS = [
    ("detect", "detection", (1, 32, 32)),
    ("read", "detection", (1, 32, 32)),
    ("logits", "recognition", (2, 3)),
    ("recognise", "recognition", (2, 3)),
    ("decode", "recognition", (2, 3)),
    ("orient", "orientation", (2,)),
]


@pytest.mark.parametrize(("method", "stage", "shape"), OUTPUTS)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_inference_output_is_a_stable_engine_error(
    engine_factory, method, stage, shape, value
):
    output = np.zeros(shape, dtype=np.float32)
    output.flat[-1] = value
    argument = output if method == "decode" else np.zeros((48, 8, 3), dtype=np.uint8)
    with engine_factory(output) as engine, pytest.raises(OcrEngineError) as caught:
        getattr(engine, method)(argument)
    assert caught.value.code == f"{stage}-output-invalid"
    assert caught.value.detail == f"{stage} output contains non-finite values"


@pytest.mark.parametrize(("method", "_stage", "shape"), OUTPUTS)
def test_finite_zero_outputs_remain_valid(engine_factory, method, _stage, shape):
    output = np.zeros(shape, dtype=np.float32)
    argument = output if method == "decode" else np.zeros((48, 8, 3), dtype=np.uint8)
    with engine_factory(output) as engine:
        result = getattr(engine, method)(argument)
    assert result is not None


@pytest.mark.parametrize("classes", [0, 1, 3])
def test_invalid_orientation_class_count_has_a_stable_engine_error(engine_factory, classes):
    with engine_factory(np.zeros(classes)) as engine, pytest.raises(OcrEngineError) as caught:
        engine.orient(np.zeros((48, 8, 3), dtype=np.uint8))
    assert caught.value.code == "orientation-output-invalid"
    assert caught.value.detail == f"orientation output has {classes} classes; expected 2"


@pytest.mark.parametrize("shape", [(), (3,), (0, 3), (2, 1, 3)])
def test_decode_refuses_invalid_matrix(engine_factory, shape):
    """VOCR-0146"""
    with engine_factory(None) as engine, pytest.raises(OcrEngineError, match="recognition-output"):
        engine.decode(np.zeros(shape))


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_detection_refuses_out_of_range_probability(engine_factory, value):
    """VOCR-0145"""
    output = np.full((1, 32, 32), value, np.float32)
    with engine_factory(output) as engine, pytest.raises(OcrEngineError, match="detection-output"):
        engine.detect(np.zeros((32, 32, 3), np.uint8))


def test_orientation_translates_native_failure(engine_factory, monkeypatch):
    from vulkanocr.inference import NcnnInferenceError

    def fail(*_args):
        raise NcnnInferenceError("orientation", "extract", "test failure")

    monkeypatch.setattr("vulkanocr.engine.classify_patch_orientation", fail)
    with (
        engine_factory(None) as engine,
        pytest.raises(OcrEngineError, match="orientation-inference"),
    ):
        engine.orient(np.zeros((48, 16, 3), np.uint8))
