# TODO

## Open

| id | status | severity | effort | description |
| --- | --- | --- | --- | --- |
| VOCR-0130 | open | medium | s | Reject non-finite inference output before decoding or contour extraction, and surface a stable `OcrEngineError`. `recognition.py:74-94,112-135` checks shape/class count but accepts a NaN winning score as text with NaN confidence; `detection.py:102-111,126-127` accepts an all-NaN map and returns a successful empty page. Reproduced with NumPy tensors without GPU execution; cover detection, recognition, and orientation output validation. |

## Blocked / Deferred

| id | status | severity | effort | description |
| --- | --- | --- | --- | --- |
| VOCR-0083 | blocked | high | xs | Select and approve a compatible Hebrew recognition model, licence, and provenance route; current catalog dictionaries contain no Hebrew glyphs. Hebrew sample generation remains open. |
| VOCR-0098 | blocked | high | s | Validate int8 inference end to end and record accuracy/performance after an owner supplies or approves a quantized OCR model artifact and matching dictionary. |
| VOCR-0126 | blocked | high | s | Convert or acquire and checksum-pin the approved Hebrew recognition graph after its model and provenance route are selected. |
| VOCR-0127 | blocked | high | s | Add the approved Hebrew recognizer and dictionary as a catalog profile after compatible model artifacts exist. |
| VOCR-0128 | blocked | high | s | Run Hebrew corpus acceptance and publish accuracy limitations after the approved Hebrew catalog profile is runnable. |
| VOCR-0129 | blocked | medium | m | Replace whole-upstream model downloads with a checksum-pinned component model store and explicit installer for detector, recognizer, dictionary, and orientation artifacts; blocked on approving selective extraction, upstream split assets, or VulkanOCR-hosted per-profile assets for Avafly's monolithic release archive. |

## Rejected / Won't fix

| id | status | severity | effort | description |
| --- | --- | --- | --- | --- |
