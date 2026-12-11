"""Render a ground-truth OCR corpus: known text, known degradations.

Synthetic on purpose. A comparison needs identical inputs and exact ground
truth for every engine; a hand-transcribed scan corpus is the honest ideal and
is days of work, so this trades realism for exactness and says so. The
degradations are the ones that actually separate OCR engines in practice:
size, font, contrast, blur, noise, JPEG, skew, and dense UI text.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import unicodedata
from collections.abc import Sequence

import cv2
import numpy as np
from corpus_schema import SCHEMA_VERSION, write_manifest
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps

FONTS = {
    "sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "serif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
}
FONT_FACTS = {
    "sans": ("DejaVu Sans", "DejaVuSans.ttf"),
    "serif": ("DejaVu Serif", "DejaVuSerif.ttf"),
    "mono": ("DejaVu Sans Mono", "DejaVuSansMono.ttf"),
}
FONT_LICENSE = "Bitstream Vera Fonts Copyright"
NOTO_LICENSE = "SIL Open Font License 1.1"
FONT_SOURCES = {
    FONT_LICENSE: "https://dejavu-fonts.github.io/",
    NOTO_LICENSE: "https://github.com/notofonts",
}

DOCUMENTS = [
    {
        "script": "Latn",
        "language": "en",
        "lines": [
            "The quick brown fox jumps over the lazy dog.",
            "Pack my box with five dozen liquor jugs.",
            "How vexingly quick daft zebras jump!",
        ],
    },
    {
        "script": "Latn",
        "language": "en",
        "lines": [
            "Invoice 2026-08-441",
            "Subtotal: 1,284.50 EUR",
            "VAT (23%): 295.44 EUR",
            "Total due: 1,579.94 EUR",
        ],
    },
    {
        "script": "Latn",
        "language": "pt",
        "lines": [
            "O gato subiu no telhado e ficou",
            "olhando a lua durante a noite fria.",
            "Ação, coração, informação.",
        ],
    },
    {
        "script": "Latn",
        "language": "en",
        "lines": [
            "def read(self, rgb: np.ndarray) -> OcrResult:",
            "    regions = detect_regions(self._det, rgb)",
            "    return OcrResult(self.device_name, lines)",
        ],
    },
    {
        "script": "Latn",
        "language": "en",
        "lines": [
            "Hardware health 98%",
            "Queue depth: 0 jobs",
            "Radeon RX 6600 XT - gpu 41 C",
            "Media transcription idle",
        ],
    },
]

SCRIPT_DOCUMENTS = [
    {
        "id": "russian-cyrillic-clean",
        "script": "Cyrl",
        "language": "ru",
        "direction": "ltr",
        "lines": [
            "Съешь ещё этих мягких французских булок, да выпей чаю.",
            "Ёж, подъём и щука: № 42 — всё хорошо!",
        ],
        "font_path": "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "font": {
            "family": "Noto Sans",
            "file": "NotoSans-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
    {
        "id": "greek-clean",
        "script": "Grek",
        "language": "el",
        "direction": "ltr",
        "lines": [
            "Η γρήγορη αλεπού πηδά πάνω από τον τεμπέλη σκύλο.",
            "ΐ, ΰ, ά, έ, ή, ί, ό, ύ, ώ — Μαΐου και ΑΪΔΙΟΪΚΟΪ!",
        ],
        "font_path": "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "font": {
            "family": "Noto Sans",
            "file": "NotoSans-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
    {
        "id": "japanese-clean",
        "script": "Jpan",
        "language": "ja",
        "direction": "ltr",
        "lines": [
            "ひらがな、カタカナ、漢字を一緒に読みます。",
            "東京でコンピューターとOCRを試験中！「日本語」",
        ],
        "font_path": "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "font_index": 0,
        "font": {
            "family": "Noto Sans CJK JP",
            "file": "NotoSansCJK-Regular.ttc#0",
            "license": NOTO_LICENSE,
        },
    },
    {
        "id": "mandarin-han-clean",
        "script": "Hani",
        "language": "zh",
        "direction": "ltr",
        "lines": [
            "简体中文：快速的棕色狐狸跳过懒狗。",
            "繁體中文：臺灣、龍門與學習；測試成功！",
        ],
        "font_path": "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "font_index": 2,
        "font": {
            "family": "Noto Sans CJK SC",
            "file": "NotoSansCJK-Regular.ttc#2",
            "license": NOTO_LICENSE,
        },
    },
    {
        "id": "arabic-rtl-clean",
        "script": "Arab",
        "language": "ar",
        "direction": "rtl",
        "lines": [
            "الثعلب البني السريع يقفز فوق الكلب الكسول.",
            "اختبار التشكيل: سَأَقْرَأُ نَصًّا واضحًا، رقم ٤٢!",
        ],
        "font_path": "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "font": {
            "family": "Noto Sans Arabic",
            "file": "NotoSansArabic-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
    {
        "id": "hebrew-rtl-clean",
        "script": "Hebr",
        "language": "he",
        "direction": "rtl",
        "lines": [
            "השועל החום המהיר קופץ מעל הכלב העצל.",
            "בדיקת OCR בעברית: שלום, עולם! מספר 42.",
        ],
        "font_path": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "font": {
            "family": "DejaVu Sans",
            "file": "DejaVuSans.ttf",
            "license": FONT_LICENSE,
        },
    },
    {
        "id": "georgian-mkhedruli-clean",
        "script": "Geor",
        "language": "ka",
        "direction": "ltr",
        "lines": [
            "სწრაფი ყავისფერი მელა ზარმაც ძაღლს გადაახტა.",
            "ქართული ტექსტი: თბილისი, № 42 — ყველაფერი კარგადაა!",
        ],
        "font_path": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "font": {
            "family": "DejaVu Sans",
            "file": "DejaVuSans.ttf",
            "license": FONT_LICENSE,
        },
    },
    {
        "id": "azerbaijani-latin-clean",
        "script": "Latn",
        "language": "az",
        "direction": "ltr",
        "lines": [
            "Ə, Ğ, İ, Ö, Ş, Ü, Ç — Azərbaycan əlifbasının hərfləri.",
            "Azərbaycan dili: ə, ğ, ı, ö, ş, ü, ç — Bakı, № 42!",
        ],
        "font_path": "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "font": {
            "family": "Noto Sans",
            "file": "NotoSans-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
]

ALTERNATE_FONTS = {
    "ru": {
        "font_path": "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
        "font": {
            "family": "Noto Serif",
            "file": "NotoSerif-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
    "el": {
        "font_path": "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
        "font": {
            "family": "Noto Serif",
            "file": "NotoSerif-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
    "ja": {
        "font_path": "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "font_index": 0,
        "font": {
            "family": "Noto Serif CJK JP",
            "file": "NotoSerifCJK-Regular.ttc#0",
            "license": NOTO_LICENSE,
        },
    },
    "zh": {
        "font_path": "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "font_index": 2,
        "font": {
            "family": "Noto Serif CJK SC",
            "file": "NotoSerifCJK-Regular.ttc#2",
            "license": NOTO_LICENSE,
        },
    },
    "ar": {
        "font_path": "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "font": {
            "family": "Noto Naskh Arabic",
            "file": "NotoNaskhArabic-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
    "az": {
        "font_path": "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
        "font": {
            "family": "Noto Serif",
            "file": "NotoSerif-Regular.ttf",
            "license": NOTO_LICENSE,
        },
    },
}

SAMPLE_VARIANTS = (
    {
        "suffix": "clean",
        "name": "clean-36px",
        "font_px": 36,
        "pad": 36,
        "font_role": "primary",
        "palette": {"foreground": "#000000", "background": "#FFFFFF"},
        "objects": (),
    },
    {
        "suffix": "warm-small",
        "name": "warm-28px-serif-objects",
        "font_px": 28,
        "pad": 42,
        "font_role": "alternate",
        "palette": {"foreground": "#54290E", "background": "#FFF4D6"},
        "objects": ("circle", "rectangle"),
    },
    {
        "suffix": "night-large",
        "name": "night-44px-objects",
        "font_px": 44,
        "pad": 48,
        "font_role": "primary",
        "palette": {"foreground": "#F5F7FF", "background": "#14213D"},
        "objects": ("circle", "polygon"),
    },
)

SCRIPT_RECOGNITION = {
    "ru": {
        "vulkanocr": None,
        "paddleocr": {"language": "ru", "model": "PP-OCRv5"},
        "tesseract": {"language": "rus"},
    },
    "el": {
        "vulkanocr": None,
        "paddleocr": {"language": "el", "model": "PP-OCRv5"},
        "tesseract": {"language": "ell"},
    },
    "ja": {
        "vulkanocr": {"model": "v6-medium"},
        "paddleocr": {"language": "japan", "model": "PP-OCRv6"},
        "tesseract": {"language": "jpn"},
    },
    "zh": {
        "vulkanocr": {"model": "v6-medium"},
        "paddleocr": {"language": "ch", "model": "PP-OCRv6"},
        "tesseract": {"language": "chi_sim+chi_tra"},
    },
    "ar": {
        "vulkanocr": None,
        "paddleocr": {"language": "ar", "model": "PP-OCRv5"},
        "tesseract": {"language": "ara"},
    },
    "he": {
        "vulkanocr": None,
        "paddleocr": None,
        "tesseract": {"language": "heb"},
    },
    "ka": {
        "vulkanocr": None,
        "paddleocr": {"language": "ka", "model": "PP-OCRv3"},
        "tesseract": {"language": "kat"},
    },
    "az": {
        "vulkanocr": {"model": "v6-medium"},
        "paddleocr": {"language": "az", "model": "PP-OCRv6"},
        "tesseract": {"language": "aze"},
    },
}

BENCHMARK_RECOGNITION = {
    "en": {
        "vulkanocr": {"model": "v6-medium"},
        "paddleocr": {"language": "en", "model": "PP-OCRv6"},
        "tesseract": {"language": "eng"},
    },
    "pt": {
        "vulkanocr": {"model": "v6-medium"},
        "paddleocr": {"language": "pt", "model": "PP-OCRv6"},
        "tesseract": {"language": "por"},
    },
}

ORIENTATION_DOCUMENT = {
    "script": "Latn",
    "language": "en",
    "direction": "ltr",
    "lines": ["Vulkan rotate 1234"],
    "font_path": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "font": {
        "family": "DejaVu Sans",
        "file": "DejaVuSans.ttf",
        "license": FONT_LICENSE,
    },
}


class CorpusWriter:
    """Write one corpus without ever reporting a missing image as success."""

    def __init__(self, output: pathlib.Path):
        self.output = output
        self.cases: list[dict] = []
        output.mkdir(parents=True, exist_ok=True)

    def add(self, case: dict, rgb: np.ndarray) -> None:
        case = {"content_label": "text", "known_false_readings": [], **case}
        path = self.output / case["image"]
        if not cv2.imwrite(str(path), rgb[:, :, ::-1]):
            raise OSError(f"cannot write corpus image: {path}")
        self.cases.append(case)

    def finish(self) -> None:
        write_manifest(
            self.output / "ground-truth.json",
            {"schema_version": SCHEMA_VERSION, "cases": self.cases},
        )


class FontResolver:
    """Find configured fonts and prove they cover every rendered character."""

    def __init__(self, roots: Sequence[pathlib.Path] = ()):
        self.roots = tuple(roots)
        self._facts: dict[tuple[pathlib.Path, int], tuple[str, frozenset[int]]] = {}

    def document(self, document: dict) -> dict:
        path = self._find(pathlib.Path(document["font_path"]))
        index = document.get("font_index", 0)
        version, codepoints = self._font_facts(path, index)
        missing = sorted(
            {
                character
                for line in document["lines"]
                for character in line
                if not character.isspace()
                and unicodedata.category(character) != "Cf"
                and ord(character) not in codepoints
            }
        )
        if missing:
            rendered = " ".join(f"U+{ord(character):04X}" for character in missing)
            raise ValueError(f"font {path} lacks required characters: {rendered}")
        metadata = {
            **document["font"],
            "source": FONT_SOURCES[document["font"]["license"]],
            "version": version,
        }
        return {**document, "font_path": str(path), "font": metadata}

    def _find(self, configured: pathlib.Path) -> pathlib.Path:
        for root in self.roots:
            direct = root / configured.name
            if direct.is_file():
                return direct
            found = next(root.rglob(configured.name), None) if root.is_dir() else None
            if found is not None:
                return found
        if configured.is_file():
            return configured
        raise FileNotFoundError(f"configured corpus font not found: {configured}")

    def _font_facts(self, path: pathlib.Path, index: int) -> tuple[str, frozenset[int]]:
        key = (path, index)
        if key not in self._facts:
            from fontTools.ttLib import TTFont  # noqa: PLC0415

            font = TTFont(path, fontNumber=index, lazy=True)
            try:
                name = font["name"]
                record = name.getName(5, 3, 1) or name.getName(5, 1, 0)
                version = record.toUnicode() if record is not None else "unknown"
                codepoints = frozenset((font.getBestCmap() or {}).keys())
            finally:
                font.close()
            self._facts[key] = version, codepoints
        return self._facts[key]


def render(lines, font_path, size, width=900, pad=24):
    font = ImageFont.truetype(font_path, size)
    height = pad * 2 + int(size * 1.6) * len(lines)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    y = pad
    for line in lines:
        draw.text((pad, y), line, font=font, fill="black")
        y += int(size * 1.6)
    return np.array(image)


def render_script_document(document: dict, font_px: int = 36, pad: int = 36) -> np.ndarray:
    font = ImageFont.truetype(document["font_path"], font_px, index=document.get("font_index", 0))
    direction = document["direction"]
    language = document["language"]
    probe = Image.new("RGB", (1, 1), "white")
    probe_draw = ImageDraw.Draw(probe)
    boxes = [
        probe_draw.textbbox((0, 0), line, font=font, direction=direction, language=language)
        for line in document["lines"]
    ]
    gap = max(8, font_px // 3)
    width = max(
        640,
        math.ceil(max(right - left for left, _top, right, _bottom in boxes) + 2 * pad),
    )
    height = math.ceil(
        sum(bottom - top for _left, top, _right, bottom in boxes) + gap * (len(boxes) - 1) + 2 * pad
    )
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    y = pad
    for line, (left, top, _right, bottom) in zip(document["lines"], boxes, strict=True):
        draw.text(
            (pad - left, y - top),
            line,
            font=font,
            fill="black",
            direction=direction,
            language=language,
        )
        y += bottom - top + gap
    return np.array(image)


def _font_document(document: dict, role: str) -> dict:
    if role != "alternate" or document["language"] not in ALTERNATE_FONTS:
        return document
    return {**document, **ALTERNATE_FONTS[document["language"]]}


def _object_records(width: int, height: int, kinds: tuple[str, ...]) -> list[dict]:
    records = []
    for kind in kinds:
        if kind == "circle":
            records.append({"kind": kind, "bounds": [10, 10, 18, 18], "fill": "#FCA311"})
        elif kind == "rectangle":
            records.append({"kind": kind, "bounds": [width - 82, 12, 70, 14], "fill": "#8EC5D1"})
        elif kind == "polygon":
            records.append({"kind": kind, "bounds": [12, height - 30, 24, 18], "fill": "#5BC0BE"})
    return records


def _decorate_sample(
    array: np.ndarray,
    palette: dict[str, str],
    kinds: tuple[str, ...],
) -> tuple[np.ndarray, list[dict]]:
    height, width = array.shape[:2]
    records = _object_records(width, height, kinds)
    canvas = Image.new("RGB", (width, height), ImageColor.getrgb(palette["background"]))
    draw = ImageDraw.Draw(canvas)
    for record in records:
        x, y, object_width, object_height = record["bounds"]
        bounds = (x, y, x + object_width, y + object_height)
        fill = ImageColor.getrgb(record["fill"])
        if record["kind"] == "circle":
            draw.ellipse(bounds, fill=fill)
        elif record["kind"] == "rectangle":
            draw.rectangle(bounds, fill=fill)
        else:
            draw.polygon(
                [
                    (x, y + object_height),
                    (x + object_width // 2, y),
                    (x + object_width, y + object_height),
                ],
                fill=fill,
            )
    text_mask = ImageOps.invert(Image.fromarray(array).convert("L"))
    text_layer = Image.new("RGB", (width, height), ImageColor.getrgb(palette["foreground"]))
    canvas.paste(text_layer, mask=text_mask)
    return np.array(canvas), records


def _negative_glyph_icons() -> tuple[np.ndarray, list[dict]]:
    canvas = Image.new("RGB", (360, 180), "white")
    draw = ImageDraw.Draw(canvas)
    ink = "#17212B"
    records = []
    for center_x, center_y in ((100, 90),):
        for left, top, right, bottom in (
            (center_x - 12, center_y - 48, center_x + 12, center_y - 6),
            (center_x - 12, center_y + 6, center_x + 12, center_y + 48),
            (center_x - 48, center_y - 12, center_x - 6, center_y + 12),
            (center_x + 6, center_y - 12, center_x + 48, center_y + 12),
        ):
            draw.ellipse((left, top, right, bottom), outline=ink, width=7)
        draw.ellipse((center_x - 18, center_y - 18, center_x + 18, center_y + 18), fill=ink)
        records.append({"kind": "circle", "bounds": [52, 42, 96, 96], "fill": ink})
    draw.rectangle((222, 42, 318, 138), outline=ink, width=8)
    draw.rectangle((246, 66, 294, 114), outline=ink, width=8)
    records.append({"kind": "rectangle", "bounds": [222, 42, 96, 96], "fill": ink})
    return np.array(canvas), records


def _add_false_positive_samples(writer: CorpusWriter, resolver: FontResolver) -> None:
    mandarin = next(document for document in SCRIPT_DOCUMENTS if document["language"] == "zh")
    positive = resolver.document(
        {**mandarin, "id": "positive-cjk-flower-enclosure", "lines": ["花", "回"]}
    )
    array = render_script_document(positive, font_px=52, pad=52)
    height, width = array.shape[:2]
    writer.add(
        {
            "id": positive["id"],
            "script": positive["script"],
            "language": positive["language"],
            "direction": positive["direction"],
            "lines": positive["lines"],
            "font": positive["font"],
            "palette": {"foreground": "#000000", "background": "#FFFFFF"},
            "size": {"font_px": 52, "width_px": width, "height_px": height},
            "background_objects": [],
            "content_label": "positive-cjk",
            "recognition": SCRIPT_RECOGNITION["zh"],
            "variant": "positive-cjk-confusables",
            "image": "positive-cjk-flower-enclosure.png",
        },
        array,
    )

    icons, objects = _negative_glyph_icons()
    height, width = icons.shape[:2]
    writer.add(
        {
            "id": "negative-glyph-icons-flower-enclosure",
            "script": "Zyyy",
            "language": "und",
            "direction": "ltr",
            "lines": [],
            "font": None,
            "palette": {"foreground": "#17212B", "background": "#FFFFFF"},
            "size": {"font_px": None, "width_px": width, "height_px": height},
            "background_objects": objects,
            "content_label": "negative-glyph-icon",
            "known_false_readings": ["花", "回"],
            "recognition": SCRIPT_RECOGNITION["zh"],
            "variant": "glyph-icons-only",
            "image": "negative-glyph-icons-flower-enclosure.png",
        },
        icons,
    )

    blank = np.full((180, 360, 3), 255, dtype=np.uint8)
    objects_image, objects = _decorate_sample(
        blank,
        {"foreground": "#000000", "background": "#F4F0E8"},
        ("circle", "rectangle", "polygon"),
    )
    writer.add(
        {
            "id": "negative-background-objects",
            "script": "Zyyy",
            "language": "und",
            "direction": "ltr",
            "lines": [],
            "font": None,
            "palette": {"foreground": "#000000", "background": "#F4F0E8"},
            "size": {"font_px": None, "width_px": 360, "height_px": 180},
            "background_objects": objects,
            "content_label": "negative-background-object",
            "known_false_readings": ["花", "回"],
            "recognition": SCRIPT_RECOGNITION["zh"],
            "variant": "background-objects-only",
            "image": "negative-background-objects.png",
        },
        objects_image,
    )


def make_script_samples(
    output: pathlib.Path, font_roots: Sequence[pathlib.Path] = ()
) -> int:
    resolver = FontResolver(font_roots)
    resolved_documents = {
        (document["language"], variant["font_role"]): resolver.document(
            _font_document(document, variant["font_role"])
        )
        for document in SCRIPT_DOCUMENTS
        for variant in SAMPLE_VARIANTS
    }
    writer = CorpusWriter(output)
    for document in SCRIPT_DOCUMENTS:
        for variant in SAMPLE_VARIANTS:
            font_document = resolved_documents[(document["language"], variant["font_role"])]
            array = render_script_document(font_document, variant["font_px"], variant["pad"])
            if variant["objects"]:
                array, objects = _decorate_sample(array, variant["palette"], variant["objects"])
            else:
                objects = []
            case_id = document["id"]
            if variant["suffix"] != "clean":
                case_id = f"{case_id.removesuffix('-clean')}-{variant['suffix']}"
            image = f"{case_id}.png"
            height, width = array.shape[:2]
            writer.add(
                {
                    "id": case_id,
                    "script": document["script"],
                    "language": document["language"],
                    "direction": document["direction"],
                    "lines": document["lines"],
                    "font": font_document["font"],
                    "palette": variant["palette"],
                    "size": {
                        "font_px": variant["font_px"],
                        "width_px": width,
                        "height_px": height,
                    },
                    "background_objects": objects,
                    "recognition": SCRIPT_RECOGNITION[document["language"]],
                    "variant": variant["name"],
                    "image": image,
                },
                array,
            )
    _add_false_positive_samples(writer, resolver)
    writer.finish()
    print(f"{len(writer.cases)} committed script samples -> {output}")
    return 0


def make_orientation_samples(
    output: pathlib.Path, font_roots: Sequence[pathlib.Path] = ()
) -> int:
    """Four cardinal page rotations for end-to-end orientation acceptance."""
    document = FontResolver(font_roots).document(ORIENTATION_DOCUMENT)
    writer = CorpusWriter(output)
    base = render_script_document(document, font_px=36, pad=48)
    for degrees, quarter_turns in ((0, 0), (90, 3), (180, 2), (270, 1)):
        array = np.rot90(base, quarter_turns).copy()
        case_id = f"orientation-{degrees:03d}deg"
        image = f"{case_id}.png"
        height, width = array.shape[:2]
        writer.add(
            {
                "id": case_id,
                "script": document["script"],
                "language": document["language"],
                "direction": document["direction"],
                "lines": document["lines"],
                "font": document["font"],
                "palette": {"foreground": "#000000", "background": "#FFFFFF"},
                "size": {"font_px": 36, "width_px": width, "height_px": height},
                "background_objects": [],
                "recognition": BENCHMARK_RECOGNITION["en"],
                "variant": f"orientation-{degrees}deg",
                "image": image,
            },
            array,
        )
    writer.finish()
    print(f"{len(writer.cases)} orientation samples -> {output}")
    return 0


def skew(array, degrees):
    height, width = array.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    rotated_width = math.ceil(width * cosine + height * sine) + 2
    rotated_height = math.ceil(width * sine + height * cosine) + 2
    matrix[0, 2] += (rotated_width - width) // 2
    matrix[1, 2] += (rotated_height - height) // 2
    return cv2.warpAffine(
        array,
        matrix,
        (rotated_width, rotated_height),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def blur(array, radius):
    return cv2.GaussianBlur(array, (radius, radius), 0)


def noisy(array, sigma):
    noise = np.random.default_rng(7).normal(0, sigma, array.shape)
    return np.clip(array.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg(array, quality):
    """Round-trip through JPEG, so the corpus carries real compression noise."""
    encoded, buffer = cv2.imencode(".jpg", array[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not encoded:
        raise RuntimeError("the JPEG encoder refused this image")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("the JPEG decoder refused what the encoder produced")
    return decoded[:, :, ::-1]


def faded(array, factor):
    return np.clip(255 - (255 - array.astype(np.float32)) * factor, 0, 255).astype(np.uint8)


def make_benchmark_samples(
    output: pathlib.Path, font_roots: Sequence[pathlib.Path] = ()
) -> int:
    resolver = FontResolver(font_roots)
    resolved_fonts = {}
    for key, path in FONTS.items():
        family, font_file = FONT_FACTS[key]
        document = resolver.document(
            {
                "font_path": path,
                "font": {"family": family, "file": font_file, "license": FONT_LICENSE},
                "lines": [line for item in DOCUMENTS for line in item["lines"]],
            }
        )
        resolved_fonts[key] = document
    writer = CorpusWriter(output)

    for index, document in enumerate(DOCUMENTS):
        lines = document["lines"]
        base = render(lines, resolved_fonts["sans"]["font_path"], 28)
        variants = {
            "clean-28px-sans": (base, "sans", 28),
            "clean-16px-sans": (
                render(lines, resolved_fonts["sans"]["font_path"], 16),
                "sans",
                16,
            ),
            "clean-12px-sans": (
                render(lines, resolved_fonts["sans"]["font_path"], 12, width=700),
                "sans",
                12,
            ),
            "clean-28px-serif": (
                render(lines, resolved_fonts["serif"]["font_path"], 28),
                "serif",
                28,
            ),
            "clean-28px-mono": (
                render(lines, resolved_fonts["mono"]["font_path"], 28),
                "mono",
                28,
            ),
            "skew-5deg": (skew(base, 5), "sans", 28),
            "skew-12deg": (skew(base, 12), "sans", 28),
            "blur-5px": (blur(base, 5), "sans", 28),
            "noise-sigma25": (noisy(base, 25), "sans", 28),
            "jpeg-q30": (jpeg(base, 30), "sans", 28),
            "faded-40pc": (faded(base, 0.4), "sans", 28),
        }
        for name, (array, font_key, font_px) in variants.items():
            stem = f"case{index:02d}-{name}"
            image = f"{stem}.png"
            height, width = array.shape[:2]
            writer.add(
                {
                    "id": stem,
                    "script": document["script"],
                    "language": document["language"],
                    "direction": "ltr",
                    "lines": lines,
                    "font": resolved_fonts[font_key]["font"],
                    "palette": {"foreground": "#000000", "background": "#FFFFFF"},
                    "size": {"font_px": font_px, "width_px": width, "height_px": height},
                    "background_objects": [],
                    "recognition": BENCHMARK_RECOGNITION[document["language"]],
                    "variant": name,
                    "image": image,
                },
                array,
            )

    writer.finish()
    print(f"{len(writer.cases)} images, {len(DOCUMENTS)} texts x 11 variants -> {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=pathlib.Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--script-samples", type=pathlib.Path, metavar="OUTPUT")
    modes.add_argument("--orientation-samples", type=pathlib.Path, metavar="OUTPUT")
    parser.add_argument(
        "--font-root",
        action="append",
        default=[],
        type=pathlib.Path,
        help="search this directory before system font paths (repeatable)",
    )
    arguments = parser.parse_args(argv)
    selected = [
        output
        for output in (arguments.output, arguments.script_samples, arguments.orientation_samples)
        if output is not None
    ]
    if len(selected) != 1:
        parser.error("provide exactly one output path or sample mode")
    if arguments.script_samples is not None:
        return make_script_samples(arguments.script_samples, arguments.font_root)
    if arguments.orientation_samples is not None:
        return make_orientation_samples(arguments.orientation_samples, arguments.font_root)
    return make_benchmark_samples(arguments.output, arguments.font_root)


if __name__ == "__main__":
    sys.exit(main())
