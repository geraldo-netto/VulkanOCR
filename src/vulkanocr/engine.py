"""The engine facade: load once, read many images, Vulkan by default.

The default policy disables fp16 packed, storage, and arithmetic for a measured
fp32 baseline. Callers may select explicit fp16 or int8 options; int8 changes
runtime policy but still requires quantized model artifacts. Disabling Vulkan
is retained as a benchmark seam, not an automatic CPU fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from operator import index
from pathlib import Path
from typing import Any

import numpy as np

from .detection import DetectionOutputError, detect_regions
from .device import VulkanDevice, pinned_hardware_device, select_hardware_device
from .inference import NcnnInferenceError
from .layout import reconstruct_whitespace
from .options import InferenceOptions, Precision, options_for_precision
from .orientation import OrientationOutputError, classify_patch_orientation, rotate_patch
from .policy import FalsePositivePolicy, RecognitionContext
from .recognition import (
    CtcDictionaryMismatchError,
    RecognitionOutputError,
    crop_region,
    decode_ctc,
    patch_logits,
)

DEFAULT_TARGET_SIZE = 640


class OcrEngineError(RuntimeError):
    """A stable engine failure with a code the caller can branch on."""

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True, slots=True)
class OcrModels:
    """Resolved model paths and component-specific runtime facts.

    Ports differ in tensor naming: the nihui PP-OCRv5 graphs use ``in0``/``out0``,
    the Avafly PP-OCRv6 graphs use ``input``/``output``. Naming is data, not a
    code branch, so a new port is a new record rather than a new engine. The
    detector and recognizer each name their own tensors, because independently
    composed components may use different names.
    """

    det_param: Path
    rec_param: Path
    dictionary: Path
    detector_blobs: tuple[str, str] = ("in0", "out0")
    recognizer_blobs: tuple[str, str] = ("in0", "out0")
    dictionary_includes_blank: bool = False
    orientation_param: Path | None = None
    orientation_blobs: tuple[str, str] = ("input", "output")
    orientation_labels: tuple[int, int] = (0, 180)
    detector_required_precision: Precision | None = None
    recognizer_required_precision: Precision | None = None

    @property
    def ctc_offset(self) -> int:
        """How class indices map to the dictionary: 0 when it carries the blank.

        Getting this wrong does not crash — it shifts every character by one
        and produces fluent-looking nonsense — and the ternary that derives it
        used to be written out at eight call sites, each an independent chance
        to invert it. It is a fact about the port, so it lives with the rest
        of the port's facts.
        """
        return 0 if self.dictionary_includes_blank else 1

    def validated(self, nets: tuple[str, ...] = ("det", "rec")) -> OcrModels:
        """These files exist on disk — the halves asked for, dictionary always.

        A recognition-only engine (VOCR-0042) used to be refused over a
        missing detection graph it would never load (VOCR-0052): a half
        engine's contract validates half the catalog entry.
        """
        required: list[Path] = [self.dictionary]
        if "det" in nets:
            required += [self.det_param, self.det_param.with_suffix(".bin")]
        if "rec" in nets:
            required += [self.rec_param, self.rec_param.with_suffix(".bin")]
        if "ori" in nets:
            if self.orientation_param is None:
                raise OcrEngineError(
                    "model-missing", "the selected model profile has no orientation graph"
                )
            required += [
                self.orientation_param,
                self.orientation_param.with_suffix(".bin"),
            ]
        for path in required:
            if not Path(path).is_file():
                raise OcrEngineError(
                    "model-missing",
                    f"model file is absent: {path}\n"
                    "The model graphs are third-party ncnn ports and are not shipped "
                    "with this package. Clone them where THIRD-PARTY.md describes — "
                    "github.com/Avafly/PaddleOCR-ncnn-CPP for PP-OCRv6, "
                    "github.com/nihui/ncnn-android-ppocrv5 for PP-OCRv5 — and point "
                    "VULKANOCR_MODELS_ROOT at the directory that contains them.",
                )
        return self


@dataclass(frozen=True, slots=True)
class OcrLine:
    """One recognised text line in original-image coordinates.

    The box is an oriented rectangle, so its sides are named for what they
    are: ``thickness`` is the stroke-to-stroke height of the text and
    ``length`` its reading-direction extent. The fields were called
    ``width``/``height`` once, and on a horizontal line reported width 54 and
    height 356 — every consumer that drew an axis-aligned box from them got
    it rotated a quarter turn. ``bounding_box()`` is the axis-aligned answer.
    """

    text: str
    confidence: float
    box_score: float
    center_x: float
    center_y: float
    thickness: float
    length: float
    angle: float
    vertical: bool
    reverse_axis: bool = False

    def bounding_box(self) -> tuple[float, float, float, float]:
        """Axis-aligned ``(left, top, right, bottom)`` enclosing the line."""
        import cv2  # noqa: PLC0415 - only needed when somebody asks for a box
        import numpy as np  # noqa: PLC0415

        corners = cv2.boxPoints(
            ((self.center_x, self.center_y), (self.thickness, self.length), self.angle)
        )
        xs, ys = np.asarray(corners)[:, 0], np.asarray(corners)[:, 1]
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


@dataclass(frozen=True, slots=True)
class OcrResult:
    """What one read produced, and what it declined to guess at.

    ``lines`` holds only regions whose decode produced text; a detected box
    that decoded to nothing is counted in ``undecoded_regions`` rather than
    silently vanishing, so a caller can tell "clean page" from "the detector
    saw something the recogniser could not read" — which is exactly how the
    30°–60° rotation bug stayed invisible for as long as it did.
    ``filtered_regions`` separately counts opt-in policy rejections.
    """

    device_name: str
    lines: tuple[OcrLine, ...]
    undecoded_regions: int = 0
    filtered_regions: int = 0


class OcrEngine:
    """Detection + recognition on one hardware Vulkan device, loaded once."""

    def __init__(
        self,
        models: OcrModels,
        *,
        runtime: Any = None,
        target_size: int = DEFAULT_TARGET_SIZE,
        options: InferenceOptions | None = None,
        device: Any = None,
        nets: tuple[str, ...] | None = None,
        false_positive_policy: FalsePositivePolicy | None = None,
        recognition_context: RecognitionContext | None = None,
    ):
        """`runtime` is the ncnn module, or anything shaped like it.

        Typed as `Any` on purpose: it is a seam, not a dependency. The tests
        pass a fake with the three attributes this class touches, and the ncnn
        wheel ships no stubs, so a narrower annotation would describe the
        installed package rather than what this class requires.
        """
        if runtime is None:
            try:
                import ncnn as runtime  # type: ignore[no-redef]  # noqa: PLC0415
            except ImportError as error:  # pragma: no cover - environment boundary
                raise OcrEngineError("runtime-missing", "ncnn is not installed") from error
        self._runtime: Any = runtime
        # The nets choice is checked before it decides what must exist.
        nets = self._resolved_nets(models, nets)
        self._models = models.validated(nets)
        self._target_size = self._validated_target_size(target_size)
        self._options = options if options is not None else InferenceOptions()
        # A caller may pin a specific device — the parallel engine builds one
        # engine per card — otherwise the most capable one is selected.
        self._check_precision(nets)
        self._device = self._resolve_device(runtime, device)
        self._characters = self._load_dictionary(
            models.dictionary, models.dictionary_includes_blank
        )
        self._false_positive_policy = false_positive_policy
        self._recognition_context = recognition_context
        # A caller may ask for half an engine (VOCR-0042): a pool worker only
        # ever recognises, and its unused detection net still held hundreds
        # of MiB of Vulkan allocations on every device.
        self._det = None
        self._ori = None
        self._rec = None
        try:
            if "det" in nets:
                self._det = self._load_net(models.det_param)
            if "ori" in nets:
                if models.orientation_param is None:  # guarded by validated(), narrows the type
                    raise OcrEngineError("model-missing", "orientation graph is absent")
                self._ori = self._load_net(models.orientation_param)
            if "rec" in nets:
                self._rec = self._load_net(models.rec_param)
        except BaseException:
            # A recognition graph that refuses to load must not strand the
            # detection net's ~hundreds of MiB of Vulkan allocations on an
            # object the caller never receives.
            self.close()
            raise

    @property
    def device_name(self) -> str:
        return self._device.name

    @property
    def devices(self) -> tuple[VulkanDevice, ...]:
        """Selected runtime devices, for attributable telemetry providers."""
        return (self._device,)

    def close(self) -> None:
        """Release every loaded net and its Vulkan allocations.

        An engine holds on the order of 700 MiB of VRAM (measured in
        docs/benchmarks.md), and nothing freed it before: a benchmark that
        built engines in a loop accumulated one device's worth per pass.
        Safe to call twice, and called for you by the context manager.
        """
        for name in ("_det", "_ori", "_rec"):
            net = getattr(self, name, None)
            if net is not None:
                net.clear()
                setattr(self, name, None)

    def __enter__(self) -> OcrEngine:
        return self

    def __exit__(self, *_exception) -> None:
        self.close()

    def detect(self, rgb: np.ndarray) -> list:
        """The text regions on one validated RGB image, unrecognised.

        Public because the benchmarks are consumers too: they time the two
        halves apart, and while this seam was private they reached for
        ``engine._det`` and ``engine._runtime`` sixty-five times — code no
        checker could protect from a rename.
        """
        self._validated(rgb)
        if self._det is None:
            raise OcrEngineError("net-unloaded", "this engine was built without the detection net")
        try:
            return detect_regions(
                self._runtime,
                self._det,
                rgb,
                self._target_size,
                self._models.detector_blobs,
            )
        except DetectionOutputError as error:
            raise OcrEngineError("detection-output-invalid", str(error)) from error
        except NcnnInferenceError as error:
            raise self._stable_inference_error(error) from error

    def crops(self, rgb: np.ndarray) -> list[tuple]:
        """Every detected region with its rectified 48-high patch, empties dropped."""
        pairs = []
        for region in self.detect(rgb):
            patch = crop_region(rgb, region)
            if patch.size:
                if self._ori is not None:
                    degrees = self._orientation(patch)
                    patch = rotate_patch(patch, degrees)
                    region = replace(region, reverse_axis=region.corrected_reverse_axis(degrees))
                pairs.append((region, patch))
        return pairs

    def orient(self, patch: np.ndarray) -> np.ndarray:
        """Rotate a rectified line to the recognizer's expected direction."""
        return rotate_patch(patch, self._orientation(patch))

    def _orientation(self, patch: np.ndarray) -> int:
        self._validated_patch(patch)
        if self._ori is None:
            raise OcrEngineError(
                "net-unloaded", "this engine was built without the orientation net"
            )
        try:
            degrees, _confidence = classify_patch_orientation(
                self._runtime,
                self._ori,
                patch,
                self._models.orientation_blobs,
                self._models.orientation_labels,
            )
        except OrientationOutputError as error:
            raise OcrEngineError("orientation-output-invalid", str(error)) from error
        except NcnnInferenceError as error:
            raise self._stable_inference_error(error) from error
        return degrees

    def recognise(self, patch: np.ndarray) -> tuple[str, float]:
        """One rectified patch through the recognition net and the CTC decode."""
        return self.decode(self.logits(patch))

    def logits(self, patch: np.ndarray) -> np.ndarray:
        """One patch's raw CTC logits, for callers that decode segments themselves."""
        self._validated_patch(patch)
        if self._rec is None:
            raise OcrEngineError(
                "net-unloaded", "this engine was built without the recognition net"
            )
        try:
            return patch_logits(
                self._runtime,
                self._rec,
                patch,
                self._models.recognizer_blobs,
            )
        except RecognitionOutputError as error:
            raise OcrEngineError("recognition-output-invalid", str(error)) from error
        except NcnnInferenceError as error:
            raise self._stable_inference_error(error) from error

    def decode(self, logits: np.ndarray) -> tuple[str, float]:
        """Greedy-decode a logits slice with this engine's dictionary and offset."""
        try:
            return decode_ctc(logits, self._characters, self._models.ctc_offset)
        except RecognitionOutputError as error:
            raise OcrEngineError("recognition-output-invalid", str(error)) from error
        except CtcDictionaryMismatchError as error:
            raise OcrEngineError("dictionary-mismatch", str(error)) from error

    @staticmethod
    def _stable_inference_error(error: NcnnInferenceError) -> OcrEngineError:
        """Translate native details without exposing an internal exception type."""
        return OcrEngineError(f"{error.stage}-inference-failed", str(error))

    @staticmethod
    def _resolved_nets(models: OcrModels, nets: tuple[str, ...] | None) -> tuple[str, ...]:
        if nets is None:
            nets = ("det", "ori", "rec") if models.orientation_param is not None else ("det", "rec")
        return OcrEngine._validated_nets(nets)

    @staticmethod
    def _validated_nets(nets: tuple[str, ...]) -> tuple[str, ...]:
        if not nets or any(name not in ("det", "ori", "rec") for name in nets):
            raise OcrEngineError("nets-invalid", "nets must contain only 'det', 'ori', and 'rec'")
        return nets

    @staticmethod
    def _validated(rgb: np.ndarray) -> None:
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise OcrEngineError("image-invalid", "expected an RGB HxWx3 array")
        if rgb.dtype != np.uint8:
            raise OcrEngineError("image-invalid", "expected uint8 pixels")
        if rgb.shape[0] < 1 or rgb.shape[1] < 1:
            raise OcrEngineError("image-invalid", "expected non-empty image dimensions")

    @staticmethod
    def _validated_patch(patch: np.ndarray) -> None:
        if (
            not isinstance(patch, np.ndarray)
            or patch.ndim != 3
            or patch.shape[2] != 3
            or patch.shape[0] != 48
        ):
            raise OcrEngineError("patch-invalid", "expected an RGB 48xWx3 recognition patch")
        if patch.dtype != np.uint8:
            raise OcrEngineError("patch-invalid", "expected uint8 patch pixels")
        if patch.shape[1] < 1:
            raise OcrEngineError("patch-invalid", "expected a non-empty recognition patch")

    @staticmethod
    def _validated_target_size(target_size: Any) -> int:
        try:
            if isinstance(target_size, (bool, np.bool_)):
                raise TypeError("boolean size")
            value = index(target_size)
        except (TypeError, ValueError) as error:
            raise OcrEngineError(
                "target-size-invalid", "target_size must be a positive integer"
            ) from error
        if value <= 0:
            raise OcrEngineError("target-size-invalid", "target_size must be a positive integer")
        return value

    def read(self, rgb: np.ndarray) -> OcrResult:
        """Recognise every text line in an RGB uint8 array."""
        return assemble_result(
            self._device.name,
            ((region, self.recognise(patch)) for region, patch in self.crops(rgb)),
            false_positive_policy=self._false_positive_policy,
            recognition_context=self._recognition_context,
        )

    def _resolve_device(self, runtime, device):
        if device is None:
            return select_hardware_device(runtime)
        if self._options.use_vulkan_compute:
            return pinned_hardware_device(runtime, device)
        return device

    def _check_precision(self, nets: tuple[str, ...]) -> None:
        requirements = {
            "det": self._models.detector_required_precision,
            "rec": self._models.recognizer_required_precision,
        }
        for name in nets:
            precision = requirements.get(name)
            if precision is None:
                continue
            expected = options_for_precision(precision)
            if self._options != replace(
                expected, use_vulkan_compute=self._options.use_vulkan_compute
            ):
                raise OcrEngineError("precision-mismatch", f"{name} requires {precision}")

    def _load_net(self, param: Path):
        net = self._runtime.Net()
        loaded = False
        for name in InferenceOptions.__dataclass_fields__:
            setattr(net.opt, name, getattr(self._options, name))
        if self._options.use_vulkan_compute:
            net.set_vulkan_device(self._device.index)
        try:
            if net.load_param(str(param)) != 0:
                raise OcrEngineError("model-invalid", f"cannot parse ncnn param: {param}")
            if net.load_model(str(param.with_suffix(".bin"))) != 0:
                raise OcrEngineError("model-invalid", f"cannot load ncnn weights for: {param}")
            loaded = True
        finally:
            if not loaded:
                net.clear()
        return net

    @staticmethod
    def _load_dictionary(path: Path, includes_blank: bool = False) -> tuple[str, ...]:
        """One class per line — including the final literal-space class.

        Not ``splitlines()`` and not ``strip()``: every keys file ends with a
        line holding a single ASCII space, and both would eat it, shifting
        every decoded character by one. A trailing newline, though, is a file
        convention rather than a class — the Avafly clone's ``ppocr_keys_v5``
        has one and the packaged copy does not — so exactly one final empty
        entry is dropped when present.
        """
        try:
            contents = Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise OcrEngineError("dictionary-invalid", f"{path}: {error}") from error
        characters = contents.split("\n")
        if characters and characters[-1] == "":
            characters.pop()
        if not all(characters[int(includes_blank) :]) or len(characters) <= int(includes_blank):
            raise OcrEngineError(
                "dictionary-invalid", f"{path}: empty character class list or entry"
            )
        return tuple(characters)


def assemble_result(
    device_name: str,
    recognised,
    *,
    false_positive_policy: FalsePositivePolicy | None = None,
    recognition_context: RecognitionContext | None = None,
) -> OcrResult:
    """One `OcrResult` from `(region, (text, confidence))` pairs.

    The single assembly both engines share: `OcrEngine.read` feeds it
    straight off its own recognitions and `ParallelOcr` from replies that
    arrive out of order. It existed twice, line for line, and a change to
    the sort key or a new `OcrLine` field in one silently diverged the
    other (VOCR-0041).
    """
    lines = []
    undecoded = 0
    filtered = 0
    for region, (text, confidence) in recognised:
        if not text:
            undecoded += 1
            continue
        if (
            false_positive_policy is not None
            and not false_positive_policy.decide(text, confidence, recognition_context).accepted
        ):
            filtered += 1
            continue
        lines.append(
            OcrLine(
                text=text,
                confidence=confidence,
                box_score=region.score,
                center_x=region.center_x,
                center_y=region.center_y,
                thickness=region.width,
                length=region.height,
                angle=region.angle,
                vertical=region.vertical,
                reverse_axis=region.reverse_axis,
            )
        )
    lines.sort(key=lambda line: (line.center_y, line.center_x))
    lines = list(reconstruct_whitespace(lines))
    return OcrResult(
        device_name=device_name,
        lines=tuple(lines),
        undecoded_regions=undecoded,
        filtered_regions=filtered,
    )
