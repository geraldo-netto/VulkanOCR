"""Text recognition: oriented crop, CTC head, greedy decode.

Constants follow nihui/ncnn-android-ppocrv5 ``ppocrv5.cpp`` (BSD 3-Clause,
Tencent). The dictionary is injected as a plain sequence: CTC class 0 is the
blank, class ``i`` maps to ``characters[i - 1]``.
"""

from __future__ import annotations

import cv2
import numpy as np

from .inference import extract_output

MEAN = (127.5, 127.5, 127.5)
NORM = (1 / 127.5, 1 / 127.5, 1 / 127.5)
TARGET_HEIGHT = 48


class CtcDictionaryMismatchError(ValueError):
    """Recognition output classes disagree with the selected dictionary."""


class RecognitionOutputError(ValueError):
    """The recognizer returned a tensor that is not a finite CTC logit matrix."""


def crop_region(rgb: np.ndarray, region) -> np.ndarray:
    """Affine-rectify one oriented region to a horizontal 48-high patch."""
    target_width = max(int(region.height * TARGET_HEIGHT / max(region.width, 1e-6)), 1)
    corners = cv2.boxPoints(region.rotated_rect())
    order = (0, 1, 3) if not region.vertical else (2, 3, 1)
    source = np.array([corners[index] for index in order], dtype=np.float32)
    destination = np.array([[0, 0], [target_width, 0], [0, TARGET_HEIGHT]], dtype=np.float32)
    matrix = cv2.getAffineTransform(source, destination)
    return cv2.warpAffine(
        rgb,
        matrix,
        (target_width, TARGET_HEIGHT),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def patch_logits(
    runtime,
    net,
    patch: np.ndarray,
    blobs: tuple[str, str] = ("in0", "out0"),
) -> np.ndarray:
    """One 48-high strip through the recognition net, as raw CTC logits.

    Split from :func:`recognise_patch` because the logits are a result in
    their own right: the batching experiments in ``benchmarks/`` need to
    decode *segments* of a packed strip, and while this half was fused to the
    decode they each carried a byte-for-byte copy of it instead.
    """
    height, width = patch.shape[:2]
    mat = runtime.Mat.from_pixels(
        np.ascontiguousarray(patch), runtime.Mat.PixelType.PIXEL_RGB2BGR, width, height
    )
    mat.substract_mean_normalize(MEAN, NORM)
    output = extract_output(net, mat, blobs, stage="recognition")
    return _logit_matrix(output)


def _logit_matrix(output) -> np.ndarray:
    """Validate and unwrap a recognizer output to ``timesteps x classes``."""
    tensor = np.asarray(output)
    if tensor.ndim == 3:
        if tensor.shape[0] != 1:
            raise RecognitionOutputError(
                f"recognition output has shape {tensor.shape}; expected singleton batch"
            )
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise RecognitionOutputError(
            f"recognition output has rank {tensor.ndim}; expected rank 2 or 3"
        )
    timesteps, classes = tensor.shape
    if timesteps < 1 or classes < 2:
        raise RecognitionOutputError(
            f"recognition output has shape {tensor.shape}; "
            "expected at least 1 timestep and 2 classes"
        )
    _validate_finite_logits(tensor)
    return tensor


def _validate_finite_logits(logits: np.ndarray) -> None:
    if not np.isfinite(logits).all():
        raise RecognitionOutputError("recognition output contains non-finite values")


def recognise_patch(
    runtime,
    net,
    patch: np.ndarray,
    characters,
    blobs: tuple[str, str] = ("in0", "out0"),
    offset: int = 1,
) -> tuple[str, float]:
    """Run the recognition net on one patch and greedy-decode the CTC output."""
    return decode_ctc(patch_logits(runtime, net, patch, blobs), characters, offset)


def decode_ctc(logits: np.ndarray, characters, offset: int = 1) -> tuple[str, float]:
    """Greedy CTC decode: argmax per step, collapse repeats, skip blanks.

    ``offset`` reconciles the two dictionary conventions in circulation. The
    nihui PP-OCRv5 dictionary lists only real characters, so class ``i`` is
    ``characters[i - 1]`` (offset 1). The Avafly PP-OCRv6 keys files carry the
    CTC blank as their own first line, so class ``i`` is ``characters[i]``
    (offset 0). Getting this wrong shifts every character by one and produces
    fluent-looking nonsense, so it is stated per model rather than guessed.
    """
    if logits.ndim != 2 or logits.shape[0] == 0:
        raise RecognitionOutputError(f"expected nonempty CTC matrix, got {logits.shape}")
    expected_classes = len(characters) + offset
    actual_classes = logits.shape[-1]
    if actual_classes != expected_classes:
        raise CtcDictionaryMismatchError(
            f"recognition output has {actual_classes} classes; "
            f"the selected dictionary expects {expected_classes}"
        )
    _validate_finite_logits(logits)
    indices = logits.argmax(axis=1)
    scores = logits.max(axis=1)
    pieces: list[str] = []
    confidences: list[float] = []
    last = 0
    for index, score in zip(indices, scores, strict=True):
        index = int(index)
        if index == last:
            continue
        last = index
        if index <= 0:
            continue
        position = index - offset
        if position < len(characters):
            pieces.append(characters[position])
            confidences.append(float(score))
    confidence = float(np.mean(confidences)) if confidences else 0.0
    return "".join(pieces), confidence
