# PIPELINE_SETUP.md

## 1. Scope and prerequisites

This document retains a standalone reference scaffold and also documents the
production integration in sections 10–11. For the Hackathon app, use the integrated
`backend/` service; do not replace its camera APIs, database, or browser UI with the
separate scaffold blocks. Its deterministic CPU tests do not require a camera,
trained weights or cloud keys. Real recognition uses the repository's supplied
vehicle/plate checkpoints and its existing local/cloud OCR models.

The target is one camera on an RTX 3050/4050 laptop, 4–6 GB VRAM, 16 GB RAM.
Python 3.10.1–3.12, Windows 11 or Ubuntu 22.04, and an NVIDIA driver supporting the
installed CUDA 12 runtime are the reference platform. This is a reproducible older
package baseline, not a claim that these are the newest releases. Qualify newer
versions together rather than upgrading GPU libraries independently.

For `onnxruntime-gpu==1.20.1`, use CUDA **12.x** and cuDNN **9.x**. CUDA 12.4 and
cuDNN 9 are a suitable baseline. cuDNN 8 is incompatible with this wheel. On Windows,
install the Microsoft Visual C++ runtime and add CUDA/cuDNN DLL directories to
PATH before starting Python. On Linux configure the dynamic loader using the
vendor installation instructions. Do not install CPU `onnxruntime` alongside
`onnxruntime-gpu` in the same environment: both provide the same Python package.
Do not assume the newer `onnxruntime.preload_dlls()` API exists in 1.20.1.

Primary sources:

- [ORT CUDA EP compatibility and allocator options](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
- [ORT I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html).
- [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx/).
- [Supervision 0.25.0 ByteTrack implementation](https://github.com/roboflow/supervision/blob/0.25.0/supervision/tracker/byte_tracker/core.py).
- [ByteTrack paper](https://arxiv.org/abs/2110.06864).
- [TensorRT EP requirements](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html).
- [TensorRT quantization](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html).

A finite live queue intentionally discards stale frames. It cannot guarantee a
read of every visible vehicle, a sharp frame during a fast flyby, or recognition
of an occluded plate. Exhaustive file mode preserves decoded frames by applying
backpressure; it does not recover information absent from those frames.

## 2. Installation

### File: requirements.txt

```text
numpy==1.26.4
opencv-python==4.10.0.84
onnxruntime-gpu==1.20.1
supervision==0.25.0
scipy==1.14.1
PyYAML==6.0.2
nvidia-ml-py==12.560.30
matplotlib==3.9.3
pytest==8.3.4
ruff==0.9.10
```

These are direct-dependency pins, not a transitive lockfile. Resolve and archive
`pip freeze` on each qualified OS; transitive wheels and drivers remain part of
the deployment manifest. `opencv-python` supports the optional desktop overlay.
This pinned Supervision release explicitly depends on `opencv-python`.
Do not additionally install `opencv-python-headless`: both install the `cv2`
namespace. For a headless server keep display disabled and supply OpenCV's OS
runtime libraries, or build and qualify a separate dependency resolution that
uses only the headless wheel. Python 3.10.0 itself is excluded because this
Supervision release's NumPy version marker conflicts with the chosen NumPy pin.

Run in PowerShell from the assembled `anpr_pipeline` directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import onnxruntime as o; print(o.get_available_providers())"
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m ruff check main.py src scripts tests --select E,W,F,I
```

On Ubuntu use `python3.10 -m venv .venv` and the environment's Python executable
for the same `-m pip`, `-m pytest`, and `-m ruff` commands. Install system CUDA and
cuDNN from NVIDIA's repositories for that OS. A listed CUDA provider alone is not
proof it loaded: the implementation also checks each created session.

Keep export tools out of the inference environment to avoid loading PyTorch and
its CUDA allocations in the 4 GB production process:

```powershell
py -3.12 -m venv .export
.\.export\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.export\Scripts\python.exe -m pip install ultralytics==8.3.40 onnx==1.17.0 onnxruntime==1.20.1 onnxconverter-common==1.16.0 numpy==1.26.4
.\.export\Scripts\python.exe -m pip check
```

### Model artifacts and contracts

| Artifact | Required contract | Acquisition |
|---|---|---|
| Vehicle | YOLOv8 detect, NCHW RGB /255, raw `[1,84,8400]`, 640 square, no NMS in graph | Official YOLOv8n weights, export below |
| Plate | YOLOv8 single-class detect, raw `[1,5,N]`, 320 square | Supply trained plate-specific weights; generic COCO weights do not detect plates |
| OCR | Input `[1,3,48,320]`, RGB scaled to `[-1,1]`; output `[1,T,C]` logits or probabilities | Supply a recognizer exported with this preprocessing contract |
| Alphabet | UTF-8, one nonblank character per line; CTC blank is class 0 | Exact training dictionary in class order, no guessed mapping |

All exported graphs have **FP32 inputs and outputs with FP16 internal operations**
(`keep_io_types=True`). This makes CPU preprocessing explicit; `FP16` does not
mean casting an FP32 input to half at runtime. The decoder deliberately rejects
other graph layouts. YOLOv5 objectness heads, end-to-end NMS exports, multi-class
plate models, and OCR `[N,C,T]` heads require different adapters.

PaddleOCR recognition is an alternative model source, not a drop-in promise.
Export its inference recognition graph using the exact PaddleOCR release's
`tools/export_model.py`, convert it with that release's supported `paddle2onnx`,
and inspect input normalization, dictionary, blank index, output layout, and
maximum width. Some recognizers use dynamic widths, grayscale input, space tokens,
or different output names. Either train/export the fixed contract above or change
`OCREngine` and its decoder tests to match. Never silently feed an incompatible
PaddleOCR model to this generic CTC adapter. EasyOCR also needs its own adapter.

The following downloader requires an explicit HTTPS URL and independently obtained
SHA-256. It neither scrapes a dataset nor uploads camera data. Record the license
and provenance of every weight file. Do not put private URL tokens in shell history.

### File: scripts/download_model.py

```python
"""Download a model only when its independently verified digest matches."""

import argparse
import hashlib
import os
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path


def main() -> None:
    """Download atomically into a user-selected artifact path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if urllib.parse.urlparse(args.url).scheme != "https":
        raise ValueError("HTTPS is required")
    if len(args.sha256) != 64:
        raise ValueError("Expected a SHA-256 hex digest")
    int(args.sha256, 16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent, delete=False
        ) as target:
            name = Path(target.name)
            with urllib.request.urlopen(args.url, timeout=30) as source:
                if urllib.parse.urlparse(source.url).scheme != "https":
                    raise ValueError("Redirect downgraded HTTPS")
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    target.write(block)
        if digest.hexdigest() != args.sha256.lower():
            raise ValueError("Model digest mismatch")
        os.replace(name, args.output)
    finally:
        if name is not None:
            name.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
```

Obtain vehicle weights from the official Ultralytics release assets or use
`YOLO("yolov8n.pt")` in the export environment, which performs its documented
public-weight download. Plate and OCR artifacts must be supplied; inventing a
universal download URL would make this guide non-reproducible.

## 3. Export, optimization, and optional INT8

### File: scripts/export_onnx.py

```python
"""Export a trusted YOLOv8 checkpoint with a fixed inference contract."""

import argparse
from pathlib import Path

import onnx
from onnxconverter_common import float16
from ultralytics import YOLO


def main() -> None:
    """Export opset 17, validate, and convert internal tensors to FP16."""
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, choices=(320, 640), required=True)
    args = parser.parse_args()
    source = YOLO(args.weights).export(
        format="onnx",
        imgsz=args.size,
        batch=1,
        dynamic=False,
        half=False,
        opset=17,
        simplify=False,
        device="cpu",
    )
    model = onnx.load(str(source))
    onnx.checker.check_model(model)
    model = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    print(f"exported={args.output} size={args.size} batch=1 opset=17")


if __name__ == "__main__":
    main()
```

```powershell
.\.export\Scripts\python.exe scripts\export_onnx.py yolov8n.pt models\vehicle_detector.onnx --size 640
.\.export\Scripts\python.exe scripts\export_onnx.py plate_trained.pt models\plate_localizer.onnx --size 320
```

`plate_trained.pt` is an explicitly user-supplied trained checkpoint. Load only
trusted checkpoints because PyTorch serialization can execute code.
For the explicit PyTorch → ONNX → Polygraphy → deployment path, optionally
constant-fold the **FP32** export before FP16 conversion:

```powershell
.\.export\Scripts\python.exe -m pip install polygraphy==0.49.9 onnx-graphsurgeon==0.5.5
.\.export\Scripts\polygraphy.exe surgeon sanitize vehicle_fp32.onnx --fold-constants --cleanup -o vehicle_optimized_fp32.onnx
```

Feed the sanitized graph through the same `onnx.load`, `convert_float_to_float16`
and `onnx.save` calls in the export script. Polygraphy's constant folding uses
ONNX Runtime in the export environment. Verify constant-folded outputs against
the unsanitized FP32 graph before conversion.

Runtime graph optimization is also performed by ORT's `ORT_ENABLE_ALL` below;
an ORT offline optimized graph may be hardware/provider-specific and should not
replace the portable ONNX artifact in the model registry. Transformer-specific
optimizers do not universally optimize convolutional YOLO graphs. Compare FP32 and FP16 outputs on
held-out local validation frames before promoting either graph. Test bounding-box
IoU, plate recall, character error rate, and exact-string accuracy, not just graph
validity. Small FP16 output differences near NMS thresholds can change tracking.

### TensorRT stretch path

The runnable baseline uses CUDA EP, not TensorRT. ORT 1.20's TensorRT EP must use
its documented compatible TensorRT release (10.4 baseline), not an arbitrary
latest wheel. Create a separate environment and install the pinned Python package
where NVIDIA publishes compatible platform wheels:

```powershell
py -3.12 -m venv .trt
.\.trt\Scripts\python.exe -m pip install --upgrade pip
.\.trt\Scripts\python.exe -m pip install tensorrt-cu12==10.4.0
.\.trt\Scripts\python.exe -c "import tensorrt; print(tensorrt.__version__)"
```

Also install the matching NVIDIA SDK, CUDA libraries and Windows DLLs or Linux
shared libraries. The Python package does not by itself provide the `trtexec`
SDK executable or establish ORT's library search path. If that platform's wheel
is unavailable, install the Python wheel supplied in NVIDIA's TensorRT 10.4 SDK
archive according to its official platform instructions. Do not substitute an
unqualified newer TensorRT release simply to make the package resolver succeed.

For a TensorRT-enabled ORT session, the provider order is TensorRT, CUDA, CPU;
set `trt_fp16_enable=True`, `trt_engine_cache_enable=True`,
`trt_engine_cache_path` to a local writable directory, and
`trt_max_workspace_size=268435456`. Cache keys must include graph hash, input
profile, GPU architecture and TensorRT version. Workspace is not total VRAM.
Engine building can exceed laptop budgets; build on a qualified machine and
verify architecture/version compatibility before copying an engine.

INT8 must use representative, licensed **unlabeled calibration images** drawn
from all relevant cameras, lighting, rain, glare, plate sizes and perspective
angles. Use at least 500 crops for the plate model, and a separate 500-frame set
for the vehicle model; evaluate with a disjoint labeled test set. Do not calibrate
on random noise or treat a pre-generated calibration cache as portable between
models. Retain OCR in FP16 unless exact-string validation demonstrates no unacceptable
regression. The following explicit Q/DQ export uses ORT calibration and can be
consumed by TensorRT; operator support must be verified on the target SDK.

### File: scripts/calibrate_int8.py

```python
"""Create a calibrated Q/DQ graph from an FP32, fixed-batch YOLO export."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


class Reader(CalibrationDataReader):
    """Stream preprocessed calibration inputs without retaining the dataset."""

    def __init__(self, files: list[Path], name: str, size: int) -> None:
        self.files = files
        self.name = name
        self.size = size
        self.rewind()

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return one RGB letterboxed tensor, identical to detection input."""
        path = next(self.items, None)
        if path is None:
            return None
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable calibration image: {path.name}")
        h, w = image.shape[:2]
        scale = min(self.size / w, self.size / h)
        nw, nh = round(w * scale), round(h * scale)
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        x, y = (self.size - nw) // 2, (self.size - nh) // 2
        canvas[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh))
        tensor = (
            np.ascontiguousarray(
                canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
            )
            / 255.0
        )
        return {self.name: tensor}

    def rewind(self) -> None:
        """Restart the calibration iterator."""
        self.items = iter(self.files)


def main() -> None:
    """Calibrate convolution activations and weights with symmetric INT8."""
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("images", type=Path)
    parser.add_argument("output")
    parser.add_argument("--size", type=int, required=True)
    args = parser.parse_args()
    files = sorted(
        p
        for p in args.images.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(files) < 500:
        raise ValueError("Supply at least 500 representative calibration images")
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    reader = Reader(files, session.get_inputs()[0].name, args.size)
    quantize_static(
        args.model,
        args.output,
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv"],
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )


if __name__ == "__main__":
    main()
```

Export a separate FP32 graph by retaining the `YOLO.export` output **before** FP16
conversion. In an export environment with OpenCV installed, run:

```powershell
.\.export\Scripts\python.exe scripts\calibrate_int8.py vehicle_fp32.onnx calibration_frames vehicle_qdq.onnx --size 640
trtexec.exe --onnx=vehicle_qdq.onnx --saveEngine=vehicle_int8.engine --memPoolSize=workspace:256
```

An explicit-Q/DQ graph carries quantization scales; do not add uncalibrated
`--int8` to a floating-point graph and claim a calibrated engine. Inspect
`trtexec` layer precision and accuracy. This fixed-batch graph supports batch 1
only. Plate batches up to 8 require a **separate dynamic export** and min/opt/max
profiles of 1/4/8 at 320 square, peak-memory measurements, and a batch-aware
localizer implementation. The reference deliberately keeps batch 1 for bounded
4 GB behavior; it does not quietly send eight crops into a batch-1 graph.

## 4. Configuration and directory layout

Save this complete YAML as `config.yaml`. Relative paths resolve against the
configuration directory, not the process working directory. Queue depths and
memory caps are fixed invariants in this reference, not undocumented knobs.

### File: config.yaml

```yaml
vehicle_model: models/vehicle_detector.onnx # COCO YOLOv8n, FP32 I/O
plate_model: models/plate_localizer.onnx # Single-class YOLOv8 plate model
ocr_model: models/ocr_model.onnx # Fixed-width CTC recognizer
alphabet: models/alphabet.txt # One character per line; blank is index 0
provider: CUDAExecutionProvider # Explicit CPUExecutionProvider for CPU graphs
device_id: 0 # NVIDIA device index; no CUDA_VISIBLE_DEVICES remapping
vehicle_size: 640 # Must match exported graph
plate_size: 320 # Must match exported graph
ocr_height: 48 # Must match exported graph
ocr_width: 320 # Must match exported graph
ocr_logits: true # false only when output already contains probabilities
ocr_binary: false # true only for recognizers trained on thresholded crops
vehicle_confidence: 0.1 # Preserve low-score boxes for ByteTrack second pass
plate_confidence: 0.25 # Plate candidate confidence
nms_iou: 0.45 # Class-aware NMS overlap threshold
max_detections: 100 # Above the 30-vehicle design scenario; capped admission
track_threshold: 0.5 # ByteTrack activation threshold
track_buffer: 30 # Missing inference updates, not camera frame count
match_threshold: 0.8 # ByteTrack matching threshold
quality_enabled: true # Debug bypass still validates crop shape and dtype
vol_threshold: 100.0 # Raw crop variance of Laplacian
fft_threshold: 0.15 # Magnitude-sum high-frequency ratio
min_width: 80 # Raw crop width; never upscale to pass this gate
min_height: 20 # Raw crop height
stable_frames: 5 # Consecutive observed tracking updates
final_confidence: 0.8 # Best OCR confidence must exceed this for early emission
max_ocr_attempts: 3 # Includes the first attempt
retry_gap: 5 # Minimum inference updates between OCR attempts
sharpness_gain: 1.1 # Candidate VoL must improve by this multiplier
plate_pattern: '[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}' # Strict full match
realtime_file: false # false preserves frames; true paces and drops like live
reconnect_attempts: 10 # Consecutive live read/open failures before fatal error
open_timeout_ms: 5000 # FFmpeg open timeout, in milliseconds
read_timeout_ms: 5000 # FFmpeg read timeout, in milliseconds
thermal_enabled: true # Unavailable sensor is logged; conservative stride 2
thermal_poll_seconds: 2.0 # NVML/subprocess polling interval
thermal_warm: 82 # Celsius: stride 2
thermal_hot: 86 # Celsius: stride 4
thermal_recover: 78 # Celsius: hysteresis recovery
thermal_cooldown_seconds: 0.1 # File mode waits instead of dropping frames
csv_path: output/plates.csv # Durable local CSV append
sqlite_path: output/plates.db # Local SQLite with event_id primary key
webhook_url: '' # Optional trusted HTTPS endpoint; default sends no data
webhook_timeout_seconds: 2.0 # One attempt; failures retained in local output
display: false # Optional local OpenCV overlay; q stops gracefully
watchdog_seconds: 60.0 # Maximum worker stage stall before raising an error
shutdown_timeout_seconds: 15.0 # Bounded joins; external supervisor for hung drivers
```

Save the YAML block verbatim; no secret belongs in this file. Supply credentials through the capture backend's secure configuration and
avoid logging the source URL. Do not expose a credential-bearing source argument
on a shared machine without understanding process-list visibility.

```text
anpr_pipeline/
├── main.py
├── config.yaml
├── requirements.txt
├── models/
│   ├── vehicle_detector.onnx
│   ├── plate_localizer.onnx
│   ├── ocr_model.onnx
│   └── alphabet.txt
├── src/
│   ├── __init__.py
│   ├── frame_grabber.py
│   ├── detector.py
│   ├── tracker.py
│   ├── plate_localizer.py
│   ├── quality_gate.py
│   ├── ocr_engine.py
│   ├── deduplicator.py
│   ├── output_emitter.py
│   ├── thermal_monitor.py
│   └── utils/
│       ├── __init__.py
│       ├── preprocessing.py
│       ├── visualization.py
│       └── logger.py
├── scripts/
│   ├── download_model.py
│   ├── export_onnx.py
│   ├── benchmark.py
│   └── calibrate_int8.py
└── tests/
    ├── test_quality_gate.py
    └── test_pipeline_e2e.py
```

The alphabet and downloader are necessary additions to the requested tree.
Model files are artifacts, not Python-generated placeholders.

## 5. Runnable source

The implementation uses stdlib threads because OpenCV and ORT perform expensive
native operations outside Python's interpreter lock. Capture owns `VideoCapture`;
main owns tracking and detector sessions; the OCR worker owns dedup and output.
A single GPU mutex serializes all model calls, reducing simultaneous workspace
peaks. CPU image preprocessing can overlap GPU inference. Work queue depth is 4,
with at most 16 MiB copied crop data per packet; capture queue depth is 2, with
input capped at 3840×2160. Both file and live capture replace stale inference work
rather than wait on AI, so MJPEG delivery stays smooth. An asynchronous, bounded
archive queue stores the first detected vehicle per track before OCR admission.
Skipped inference frames do not falsely age the tracker.

### File: src/__init__.py

```python
"""Bounded, single-source ANPR reference pipeline."""
```

### File: src/utils/__init__.py

```python
"""CPU preprocessing, structured logging, and optional local visualization."""
```

### File: src/utils/logger.py

```python
"""Minimal structured logging without source URLs or crop contents."""

import json
import logging

logger = logging.getLogger("anpr")


def event(name: str, **fields: object) -> None:
    """Emit a machine-readable event with explicitly selected metadata."""
    logger.info(json.dumps({"event": name, **fields}, allow_nan=False))
```

### File: src/frame_grabber.py

```python
"""Bounded ingestion with live reconnection and explicit file EOF."""

import queue
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.utils.logger import event, logger


@dataclass(frozen=True)
class FramePacket:
    """Owned BGR image, wall timestamp, source sequence, and connection epoch."""

    frame: np.ndarray
    timestamp: float
    frame_id: int
    epoch: int = 0
    source_id: str = "default"


class FrameGrabber(threading.Thread):
    """Capture owner; drops oldest live frame but preserves offline frames."""

    def __init__(self, source: str | int, config: dict) -> None:
        super().__init__(name="capture", daemon=True)
        self.source = source
        self.config = config
        self.live = isinstance(source, int) or str(source).lower().startswith(
            ("rtsp://", "rtsps://", "http://", "https://")
        )
        self.lossless = not self.live and not config["realtime_file"]
        self.frames: queue.Queue[FramePacket] = queue.Queue(maxsize=2)
        self.done = threading.Event()
        self.stopping = threading.Event()
        self.error: BaseException | None = None
        self.dropped = 0
        self.heartbeat = time.monotonic()

    def _open(self) -> cv2.VideoCapture:
        if isinstance(self.source, int):
            return cv2.VideoCapture(self.source)
        return cv2.VideoCapture(
            self.source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                self.config["open_timeout_ms"],
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                self.config["read_timeout_ms"],
            ],
        )

    def _put(self, packet: FramePacket) -> None:
        while not self.stopping.is_set():
            try:
                self.frames.put(packet, timeout=0.1 if self.lossless else 0)
                return
            except queue.Full:
                if not self.lossless:
                    try:
                        self.frames.get_nowait()
                        self.dropped += 1
                    except queue.Empty:
                        pass

    def run(self) -> None:
        """Read until EOF, cancellation, or exhausted live retries."""
        cap = None
        failures, frame_id, epoch = 0, 0, 0
        try:
            while not self.stopping.is_set():
                try:
                    cap = self._open()
                except cv2.error:
                    if not self.live:
                        raise OSError("Cannot open video file") from None
                    cap = None
                if cap is not None and cap.isOpened():
                    epoch += 1
                    fps = float(cap.get(cv2.CAP_PROP_FPS))
                    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
                    deadline = time.monotonic()
                    while not self.stopping.is_set():
                        try:
                            ok, frame = cap.read()
                        except cv2.error:
                            if not self.live:
                                raise OSError("Video decoder failed") from None
                            ok, frame = False, None
                        self.heartbeat = time.monotonic()
                        if not ok:
                            break
                        failures = 0
                        h, w = frame.shape[:2]
                        if h > 2160 or w > 3840:
                            raise ValueError("Input exceeds 3840x2160 limit")
                        frame_id += 1
                        self._put(FramePacket(frame, time.time(), frame_id, epoch))
                        if not self.live and not self.lossless:
                            deadline += 1.0 / fps
                            self.stopping.wait(max(0.0, deadline - time.monotonic()))
                elif not self.live:
                    raise OSError("Cannot open video file")
                if cap is not None:
                    cap.release()
                    cap = None
                if not self.live:
                    return
                failures += 1
                if failures >= self.config["reconnect_attempts"]:
                    logger.critical('{"event": "capture_retry_exhausted"}')
                    raise OSError("Live source retry limit reached")
                delay = min(30.0, 2.0 ** (failures - 1))
                event("capture_reconnect", attempt=failures, delay=delay)
                self.stopping.wait(delay)
        except BaseException as exc:
            self.error = exc
        finally:
            if cap is not None:
                cap.release()
            self.done.set()

    def get_frame(self, timeout: float = 0.2) -> FramePacket | None:
        """Return None for a timeout; inspect done separately for EOF."""
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Request stop without racing VideoCapture.release against read."""
        self.stopping.set()
```

USB driver calls do not universally honor FFmpeg timeout properties. A blocked
native read cannot be safely killed by Python threads. The join is bounded and
reports failure; a production supervisor should isolate capture in a process for
hard termination. Non-openable files fail; a decoder read failure after opening
is treated as EOF by OpenCV and may also represent a corrupt/truncated file.
Check decoded counts/duration against metadata when exhaustive coverage matters.
Wall timestamps describe ingestion; add source PTS to the record schema if media
time is required. Reconnection increments the epoch and resets tracker association.

### File: src/quality_gate.py

```python
"""CPU-only raw-crop validation; FFT ratio uses magnitudes, not squared power."""

import cv2
import numpy as np


def quality_gate(
    crop: np.ndarray,
    vol_thresh: float = 100.0,
    fft_thresh: float = 0.15,
    min_w: int = 80,
    min_h: int = 20,
    enabled: bool = True,
) -> tuple[bool, dict]:
    """Reject invalid, undersized, or blurred crops before any upscaling."""
    if not isinstance(crop, np.ndarray) or crop.dtype != np.uint8:
        return False, {"reason": "invalid_dtype"}
    if crop.ndim not in (2, 3) or crop.size == 0:
        return False, {"reason": "invalid_shape"}
    if crop.ndim == 3 and crop.shape[2] not in (3, 4):
        return False, {"reason": "invalid_channels"}
    h, w = crop.shape[:2]
    if enabled and (w < min_w or h < min_h):
        return False, {"reason": "too_small", "w": w, "h": h}
    if crop.ndim == 2:
        gray = crop
    else:
        code = cv2.COLOR_BGR2GRAY if crop.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        gray = cv2.cvtColor(crop, code)
    vol = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    y, x = np.ogrid[:h, :w]
    radius = int(0.2 * min(h, w))
    high = (y - h // 2) ** 2 + (x - w // 2) ** 2 > radius**2
    ratio = float(magnitude[high].sum() / (magnitude.sum() + 1e-8))
    metadata = {"vol": vol, "hf_ratio": ratio, "w": w, "h": h}
    reason = "pass"
    if enabled and vol < vol_thresh:
        reason = "blurry_vol"
    elif enabled and ratio < fft_thresh:
        reason = "blurry_fft"
    metadata["reason"] = reason
    return reason == "pass", metadata
```

The FFT definition matches the supplied magnitude-ratio scaffold, including DC
in its denominator. It is not Parseval spectral energy. `<1 ms` per crop is a
measurement target, not a proven upper bound: large crops, FFT dimensions, logging,
and contention can violate it. Tune both thresholds using labeled raw crops.

### File: src/utils/preprocessing.py

```python
"""OCR preprocessing and perspective rectification with observed corners."""

import cv2
import numpy as np


def prepare_ocr(crop: np.ndarray, height: int, width: int, binary: bool) -> np.ndarray:
    """Produce fixed NCHW input; model training must match these operations."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.bilateralFilter(gray, 5, 50, 50)
    if binary:
        gray = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            5,
        )
    scaled_width = min(width, max(1, round(gray.shape[1] * height / gray.shape[0])))
    resized = cv2.resize(gray, (scaled_width, height))
    canvas = np.full((height, width), 255, dtype=np.uint8)
    canvas[:, :scaled_width] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    return (
        np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 127.5
        - 1.0
    )


def rectify(crop: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Warp four measured TL, TR, BR, BL points; never infer them from a box."""
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite observed corners")
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 4:
        raise ValueError("Degenerate or unordered quadrilateral")
    width = round(
        max(
            np.linalg.norm(points[1] - points[0]),
            np.linalg.norm(points[2] - points[3]),
        )
    )
    height = round(
        max(
            np.linalg.norm(points[3] - points[0]),
            np.linalg.norm(points[2] - points[1]),
        )
    )
    if not 2 <= width <= 4096 or not 2 <= height <= 4096:
        raise ValueError("Rectified geometry exceeds limits")
    target = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    matrix = cv2.getPerspectiveTransform(points, target)
    return cv2.warpPerspective(crop, matrix, (width, height))
```

Quality gating is performed on the native crop **before** this preprocessing.
A corner detector is not included in an axis-aligned YOLO box model; the rectifier
is available only when four real keypoints are supplied. For extreme angles the
baseline may yield `no_read`; it does not fabricate perspective corrections.
Gamma, IR halo morphology and glare masking need camera-specific validation;
CLAHE cannot reconstruct saturated pixels or characters hidden by rain/occlusion.

### File: src/detector.py

```python
"""Fixed-shape YOLOv8 CUDA inference with CPU decoding and class-aware NMS."""

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class Detection:
    """Pixel XYXY box and calibrated-by-validation detector score."""

    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int


class Session:
    """One serialized GPU session with reusable input/output bindings."""

    def __init__(
        self,
        path: str,
        config: dict,
        lock: threading.Lock,
        arena_gib: float,
        input_shape: tuple[int, ...],
    ) -> None:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing model: {Path(path).name}")
        self.lock = lock
        self.cuda = config["provider"] == "CUDAExecutionProvider"
        if config["provider"] not in ort.get_available_providers():
            raise RuntimeError("Requested execution provider is unavailable")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [config["provider"]]
        if self.cuda:
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": config["device_id"],
                        "gpu_mem_limit": int(arena_gib * 1024**3),
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "cudnn_conv_use_max_workspace": "0",
                        "do_copy_in_default_stream": "1",
                    },
                ),
                "CPUExecutionProvider",
            ]
        self.session = ort.InferenceSession(
            path, sess_options=options, providers=providers
        )
        self.session.disable_fallback()
        if self.cuda and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA initialization failed; refusing silent fallback")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one input and one output")
        self.input, self.output = inputs[0], outputs[0]
        if self.input.type != "tensor(float)" or self.output.type != "tensor(float)":
            raise ValueError("Export with keep_io_types=True (FP32 I/O)")
        if tuple(self.input.shape) != input_shape:
            raise ValueError(f"Input shape must be {input_shape}")
        self.binding = None
        self.input_value = None
        self.output_value = None
        if self.cuda:
            if not all(isinstance(d, int) and d > 0 for d in self.output.shape):
                raise ValueError("Reference requires a fixed-shape output")
            device = config["device_id"]
            self.input_value = ort.OrtValue.ortvalue_from_shape_and_type(
                input_shape, np.float32, "cuda", device
            )
            self.output_value = ort.OrtValue.ortvalue_from_shape_and_type(
                self.output.shape, np.float32, "cuda", device
            )
            self.binding = self.session.io_binding()
            self.binding.bind_ortvalue_input(self.input.name, self.input_value)
            self.binding.bind_ortvalue_output(self.output.name, self.output_value)

    def run(self, tensor: np.ndarray) -> np.ndarray:
        """Keep copy, GPU execution and result ownership inside the GPU lock."""
        with self.lock:
            if self.cuda:
                self.input_value.update_inplace(np.ascontiguousarray(tensor))
                self.binding.synchronize_inputs()
                self.session.run_with_iobinding(self.binding)
                self.binding.synchronize_outputs()
                return self.binding.copy_outputs_to_cpu()[0]
            return self.session.run([self.output.name], {self.input.name: tensor})[0]


class Detector:
    """Decode raw YOLOv8 detect heads without objectness or embedded NMS."""

    def __init__(
        self,
        path: str,
        size: int,
        classes: int,
        allowed: set[int],
        threshold: float,
        config: dict,
        lock: threading.Lock,
        arena: float,
    ) -> None:
        self.session = Session(path, config, lock, arena, (1, 3, size, size))
        self.size, self.classes, self.allowed = size, classes, allowed
        self.threshold, self.config = threshold, config

    def predict(self, image: np.ndarray) -> list[Detection]:
        """Letterbox, infer, suppress per class, and map boxes to input pixels."""
        h, w = image.shape[:2]
        scale = min(self.size / w, self.size / h)
        nw, nh = round(w * scale), round(h * scale)
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(image, (nw, nh))
        tensor = (
            np.ascontiguousarray(
                canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
            )
            / 255.0
        )
        output = self.session.run(tensor)
        if output.ndim != 3 or output.shape[:2] != (1, 4 + self.classes):
            raise ValueError("Unexpected YOLOv8 output contract")
        rows = output[0].T
        ids = rows[:, 4:].argmax(axis=1)
        scores = rows[np.arange(len(rows)), ids + 4]
        valid = np.isfinite(rows).all(axis=1) & (scores >= self.threshold)
        valid &= np.isin(ids, list(self.allowed))
        rows, ids, scores = rows[valid], ids[valid], scores[valid]
        result = []
        for class_id in sorted(self.allowed):
            selected = np.flatnonzero(ids == class_id)
            boxes = []
            for row in rows[selected]:
                x, y, bw, bh = row[:4]
                boxes.append(
                    [float(x - bw / 2), float(y - bh / 2), float(bw), float(bh)]
                )
            if not boxes:
                continue
            kept = cv2.dnn.NMSBoxes(
                boxes,
                scores[selected].tolist(),
                self.threshold,
                self.config["nms_iou"],
            )
            for local in np.asarray(kept).reshape(-1):
                index = selected[int(local)]
                x, y, bw, bh = boxes[int(local)]
                x1 = max(0, min(w, int((x - left) / scale)))
                y1 = max(0, min(h, int((y - top) / scale)))
                x2 = max(0, min(w, int(np.ceil((x + bw - left) / scale))))
                y2 = max(0, min(h, int(np.ceil((y + bh - top) / scale))))
                if x2 > x1 and y2 > y1:
                    result.append(
                        Detection((x1, y1, x2, y2), float(scores[index]), class_id)
                    )
        result.sort(key=lambda item: item.confidence, reverse=True)
        return result[: self.config["max_detections"]]
```

Arena limits do **not** cap all process VRAM. CUDA context, kernels, I/O OrtValues,
cuDNN workspaces and driver allocations sit partly outside these arenas. Measure
peak device usage after warmup and at maximum admitted load. An allocation failure
propagates to fail-stop shutdown; blindly replaying a failed call or calling
`torch.cuda.empty_cache()` on an ORT allocation is not a valid recovery strategy.
CPU mode requires a separately validated CPU-compatible graph; FP16 CPU kernels
are not universally available.

### File: src/tracker.py

```python
"""ByteTrack adapter; external IDs never repeat during this process run."""

from dataclasses import dataclass

import numpy as np
import supervision as sv

from src.detector import Detection


@dataclass(frozen=True)
class TrackedObject:
    """An observed, matched vehicle; missing predictions are not OCR crops."""

    track_id: int
    bbox: tuple[int, int, int, int]
    age: int
    state: str = "tracked"


class Tracker:
    """Expire only after the configured number of inference updates."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.next_id = 1
        self.step = 0
        self.ids: dict[int, int] = {}
        self.seen: dict[int, int] = {}
        self.birth: dict[int, int] = {}
        self._new_tracker()

    def _new_tracker(self) -> None:
        self.engine = sv.ByteTrack(
            track_activation_threshold=self.config["track_threshold"],
            lost_track_buffer=self.config["track_buffer"],
            minimum_matching_threshold=self.config["match_threshold"],
            frame_rate=30,
        )

    def reset(self) -> set[int]:
        """End the prior connection epoch without reusing output IDs."""
        lost = set(self.seen)
        self.ids.clear()
        self.seen.clear()
        self.birth.clear()
        self._new_tracker()
        return lost

    def update(
        self, detections: list[Detection]
    ) -> tuple[list[TrackedObject], set[int]]:
        """Use low-score boxes for association, but only emit observed tracks."""
        self.step += 1
        raw = sv.Detections(
            xyxy=np.asarray([d.bbox for d in detections], dtype=np.float32).reshape(
                -1, 4
            ),
            confidence=np.asarray([d.confidence for d in detections], dtype=np.float32),
            class_id=np.asarray([d.class_id for d in detections], dtype=int),
        )
        tracked = self.engine.update_with_detections(raw)
        result = []
        for box, internal in zip(tracked.xyxy, tracked.tracker_id):
            internal = int(internal)
            if internal not in self.ids:
                self.ids[internal] = self.next_id
                self.birth[self.next_id] = self.step
                self.next_id += 1
            external = self.ids[internal]
            self.seen[external] = self.step
            result.append(
                TrackedObject(
                    external,
                    tuple(int(v) for v in box),
                    self.step - self.birth[external] + 1,
                )
            )
        lost = {
            key
            for key, last in self.seen.items()
            if self.step - last > self.config["track_buffer"]
        }
        for key in lost:
            del self.seen[key]
            del self.birth[key]
        self.ids = {key: value for key, value in self.ids.items() if value not in lost}
        return result, lost
```

ByteTrack's `lost_track_buffer` is scaled internally using `frame_rate / 30` in
this pinned implementation. Passing 30 intentionally makes it **30 processed
updates**. This is not a 1-second promise under thermal throttling. The wrapper
tracks last observation itself; no nonexistent `lost_track_ids` API is assumed.
Persistent means the association lifetime, not perfect re-identification through
arbitrary occlusion, crossings, restart, or leaving and returning.

### File: src/plate_localizer.py

```python
"""Single-crop plate localization with native-coordinate output."""

import threading

import numpy as np

from src.detector import Detector
from src.tracker import TrackedObject


class PlateLocalizer:
    """One plate per vehicle; batch 1 is the qualified baseline contract."""

    def __init__(self, config: dict, lock: threading.Lock) -> None:
        self.detector = Detector(
            config["plate_model"],
            config["plate_size"],
            1,
            {0},
            config["plate_confidence"],
            config,
            lock,
            0.4,
        )

    def locate(
        self,
        image: np.ndarray,
        track: TrackedObject,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """Return an unresized view; caller copies only admitted crops."""
        h, w = image.shape[:2]
        a, b, c, d = track.bbox
        a, b, c, d = max(a, 0), max(b, 0), min(c, w), min(d, h)
        if c <= a or d <= b:
            return None
        vehicle = image[b:d, a:c]
        plates = self.detector.predict(vehicle)
        if not plates:
            return None
        x1, y1, x2, y2 = plates[0].bbox
        return vehicle[y1:y2, x1:x2], (a + x1, b + y1, a + x2, b + y2)
```

### File: src/ocr_engine.py

```python
"""Fixed-width CTC recognizer with a strict, explicitly supplied alphabet."""

import threading
from pathlib import Path

import numpy as np

from src.detector import Session
from src.utils.preprocessing import prepare_ocr


class OCREngine:
    """Decode repeated labels and blanks without hallucinating replacements."""

    def __init__(self, config: dict, lock: threading.Lock) -> None:
        self.config = config
        self.alphabet = (
            Path(config["alphabet"]).read_text(encoding="utf-8").splitlines()
        )
        if not self.alphabet or any(len(c) != 1 for c in self.alphabet):
            raise ValueError("Alphabet must contain one character per line")
        if len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("Alphabet must not contain duplicate characters")
        self.session = Session(
            config["ocr_model"],
            config,
            lock,
            0.6,
            (1, 3, config["ocr_height"], config["ocr_width"]),
        )

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """Return greedy text and mean emitted-character probability."""
        tensor = prepare_ocr(
            crop,
            self.config["ocr_height"],
            self.config["ocr_width"],
            self.config["ocr_binary"],
        )
        output = self.session.run(tensor)
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Expected OCR output [1,T,C]")
        values = output[0].astype(np.float64)
        if values.shape[1] != len(self.alphabet) + 1 or not np.isfinite(values).all():
            raise ValueError("OCR class count or values do not match alphabet")
        if self.config["ocr_logits"]:
            values = np.exp(values - values.max(axis=1, keepdims=True))
            values /= values.sum(axis=1, keepdims=True)
        elif (values < 0).any() or not np.allclose(values.sum(axis=1), 1, atol=1e-3):
            raise ValueError("OCR probabilities must sum to one")
        tokens, scores, previous = [], [], -1
        for index in range(len(values)):
            label = int(values[index].argmax())
            if label != 0 and label != previous:
                tokens.append(self.alphabet[label - 1])
                scores.append(float(values[index, label]))
            previous = label
        return "".join(tokens), float(np.mean(scores)) if scores else 0.0
```

A mean CTC character probability is a ranking score, not calibrated probability
that the whole plate is correct. Validate reliability on the camera domain before
using 0.80 as a business decision threshold. Regex validation never substitutes
characters such as O/0 or I/1. The default Indian-pattern example excludes BH,
diplomatic and other legitimate formats; add alternations for supported formats
and evaluate false acceptance. Unmatched text is not emitted as a confirmed plate.

### File: src/deduplicator.py

```python
"""Single-owner per-track best reads, bounded retries, and finalization."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class BestPlateRead:
    """Highest confidence-times-sharpness read retained for one track."""

    text: str
    confidence: float
    sharpness: float
    timestamp: float


@dataclass
class TrackState:
    """Mutable state owned exclusively by the OCR worker."""

    first_seen: float
    last_seen: float
    last_step: int = -1
    consecutive: int = 0
    attempts: int = 0
    attempted_step: int = -1000000
    attempted_sharpness: float = 0.0
    best: BestPlateRead | None = None
    emitted: bool = False


class Deduplicator:
    """Retain only active/lost-buffer states; suppress reads after emission."""

    def __init__(self, config: dict, run_id: str) -> None:
        self.config, self.run_id = config, run_id
        self.states: dict[int, TrackState] = {}
        self.pattern = re.compile(config["plate_pattern"])

    def observe(self, ids: set[int], step: int, timestamp: float) -> None:
        """Count consecutive detection observations, not repeated OCR text."""
        for key in ids:
            state = self.states.setdefault(key, TrackState(timestamp, timestamp))
            state.consecutive = (
                state.consecutive + 1 if state.last_step == step - 1 else 1
            )
            state.last_step, state.last_seen = step, timestamp

    def should_read(self, key: int, sharpness: float, step: int) -> bool:
        """Allow a first attempt, then only spaced and sharper bounded retries."""
        state = self.states[key]
        if state.emitted or state.attempts >= self.config["max_ocr_attempts"]:
            return False
        if state.attempts == 0:
            return True
        return (
            step - state.attempted_step >= self.config["retry_gap"]
            and sharpness >= state.attempted_sharpness * self.config["sharpness_gain"]
        )

    def attempted(self, key: int, sharpness: float, step: int) -> None:
        """Record an actual admitted OCR call, not a queue submission."""
        state = self.states[key]
        state.attempts += 1
        state.attempted_step, state.attempted_sharpness = step, sharpness

    def offer(self, key: int, read: BestPlateRead) -> None:
        """Retain a format-valid score winner; never normalize characters."""
        state = self.states[key]
        if state.emitted or not self.pattern.fullmatch(read.text):
            return
        if not 0 <= read.confidence <= 1 or read.sharpness < 0:
            return
        old = state.best
        if (
            old is None
            or read.confidence * read.sharpness > old.confidence * old.sharpness
        ):
            state.best = read

    def finalize(self, lost: set[int], ending: bool = False) -> list[dict]:
        """Emit once when stable/high-confidence, lost, or orderly EOF."""
        output = []
        remove = set(self.states) if ending else lost
        for key, state in list(self.states.items()):
            read = state.best
            stable = (
                state.consecutive >= self.config["stable_frames"]
                and read is not None
                and read.confidence > self.config["final_confidence"]
            )
            if not state.emitted and (stable or key in remove):
                reason = "eof" if ending else "lost" if key in lost else "stable"
                output.append(
                    {
                        "event_id": f"{self.run_id}:{key}",
                        "track_id": key,
                        "first_seen": state.first_seen,
                        "last_seen": state.last_seen,
                        "timestamp": read.timestamp if read else state.last_seen,
                        "text": read.text if read else "",
                        "confidence": read.confidence if read else 0.0,
                        "sharpness": read.sharpness if read else 0.0,
                        "status": "read" if read else "no_read",
                        "reason": reason,
                    }
                )
                state.emitted = True
            if key in remove:
                del self.states[key]
        return output
```

Stable means consecutive matched observations. Stability does not reset when an
OCR retry fails. On loss, a format-valid low-confidence best read is emitted with
its actual score, not promoted to high confidence. A `no_read` event retains
vehicle coverage evidence when no acceptable text was obtained. The requested
`confidence × sharpness` ranking can prefer a sharper, lower-confidence crop over
a high-confidence result; this is explicit rather than claiming both orderings
are equivalent. Only one OCR worker owns the state, so there is no pending-job race.

### File: src/output_emitter.py

```python
"""Local persistence first; optional best-effort webhook second."""

import csv
import json
import os
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

from src.utils.logger import event


class OutputEmitter:
    """Use SQLite event IDs for local idempotence, not exactly-once networking."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.database = Path(config["sqlite_path"])
        self.csv = Path(config["csv_path"])
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        if config["webhook_url"] and not config["webhook_url"].startswith("https://"):
            raise ValueError("Webhook requires HTTPS")
        self.connection = sqlite3.connect(self.database)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS plates "
            "(event_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self.connection.commit()

    def emit(self, record: dict) -> None:
        """Commit local truth before CSV projection and external delivery."""
        payload = json.dumps(record, allow_nan=False)
        with self.connection:
            inserted = self.connection.execute(
                "INSERT OR IGNORE INTO plates VALUES (?, ?)",
                (record["event_id"], payload),
            ).rowcount
        if not inserted:
            return
        header = not self.csv.exists() or self.csv.stat().st_size == 0
        with self.csv.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            if header:
                writer.writeheader()
            writer.writerow(record)
            stream.flush()
            os.fsync(stream.fileno())
        event(
            "plate_finalized",
            event_id=record["event_id"],
            status=record["status"],
            confidence=record["confidence"],
        )
        if self.config["webhook_url"]:
            request = urllib.request.Request(
                self.config["webhook_url"],
                payload.encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Idempotency-Key": record["event_id"],
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=self.config["webhook_timeout_seconds"]
                ) as response:
                    if response.status >= 300:
                        raise OSError("Webhook did not acknowledge event")
            except (urllib.error.URLError, OSError):
                event("webhook_failed", event_id=record["event_id"])

    def close(self) -> None:
        """Close the connection from its owning output worker."""
        self.connection.close()
```

SQLite is authoritative. A crash between its commit and CSV append can leave CSV
behind; regenerate CSV from SQLite rather than claiming atomic multi-sink writes.
The webhook sends actual plate text only to an explicitly configured endpoint.
It makes one timed attempt; replay failed deliveries from SQLite with server-side
idempotency. A transactional outbox with persisted delivery status is a production
extension, not an implemented exactly-once promise. Use one writer per output file,
protect plate records, restrict filesystem access, and define retention policies.

### File: src/thermal_monitor.py

```python
"""Bounded-rate sensor reads and hysteretic thermal inference throttling."""

import math
import subprocess
import threading
import time

from src.utils.logger import event


class ThermalMonitor(threading.Thread):
    """Read temperature by NVML, then bounded nvidia-smi fallback."""

    def __init__(self, config: dict) -> None:
        super().__init__(name="thermal", daemon=True)
        self.config = config
        self.stopping = threading.Event()
        self.stride = 2 if config["thermal_enabled"] else 1
        self.temperature: float | None = None
        self.last_poll = time.monotonic()

    def run(self) -> None:
        """Publish stride 1/2/4; sensor failure conservatively retains >=2."""
        if not self.config["thermal_enabled"]:
            return
        nvml, handle = None, None
        try:
            try:
                import pynvml

                pynvml.nvmlInit()
                nvml = pynvml
                handle = nvml.nvmlDeviceGetHandleByIndex(self.config["device_id"])
            except Exception:
                event("thermal_nvml_unavailable")
            while not self.stopping.is_set():
                temperature = None
                try:
                    if handle is not None:
                        temperature = float(
                            nvml.nvmlDeviceGetTemperature(
                                handle, nvml.NVML_TEMPERATURE_GPU
                            )
                        )
                    else:
                        result = subprocess.run(
                            [
                                "nvidia-smi",
                                f"--id={self.config['device_id']}",
                                "--query-gpu=temperature.gpu",
                                "--format=csv,noheader,nounits",
                            ],
                            capture_output=True,
                            text=True,
                            check=True,
                            timeout=1,
                        )
                        temperature = float(result.stdout.strip())
                    if not math.isfinite(temperature) or not 0 <= temperature <= 150:
                        raise ValueError("Invalid temperature reading")
                except Exception:
                    temperature, handle = None, None
                    event("thermal_sensor_unavailable")
                if temperature is None:
                    self.stride = max(2, self.stride)
                elif temperature >= self.config["thermal_hot"]:
                    self.stride = 4
                elif temperature >= self.config["thermal_warm"]:
                    self.stride = max(2, self.stride)
                elif temperature <= self.config["thermal_recover"]:
                    self.stride = 1
                self.temperature, self.last_poll = temperature, time.monotonic()
                event("thermal", celsius=temperature, stride=self.stride)
                self.stopping.wait(self.config["thermal_poll_seconds"])
        finally:
            if nvml is not None:
                nvml.nvmlShutdown()

    def stop(self) -> None:
        """Interrupt polling sleep; subprocess timeout bounds fallback calls."""
        self.stopping.set()
```

Hysteresis intentionally retains stride 4 until recovery to 78°C. Files delay
instead of skipping. Throttling reduces inference duty cycle; it is not a hardware
power limit or a safety controller, and background applications may keep the GPU
hot. A process supervisor can pause/restart at a deployment-specific emergency
temperature. Match NVML physical indices to ORT device selection when using
`CUDA_VISIBLE_DEVICES`; this reference assumes no remapping.

### File: src/utils/visualization.py

```python
"""Local-only vehicle overlay with nonblocking key polling."""

import cv2
import numpy as np

from src.tracker import TrackedObject


def show(frame: np.ndarray, tracks: list[TrackedObject], reads: dict) -> bool:
    """Display track IDs and most recent OCR/quality status; q requests stop."""
    canvas = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        text = f"id={track.track_id} {reads.get(track.track_id, 'pending')}"
        cv2.putText(
            canvas,
            text,
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 0),
            1,
        )
    cv2.imshow("ANPR - q to quit", canvas)
    return cv2.waitKey(1) & 0xFF != ord("q")
```

### File: main.py

```python
"""One-source bounded ANPR orchestration with ordered OCR/output work."""

import argparse
import logging
import queue
import threading
import time
import uuid
from pathlib import Path

import cv2
import yaml

from src.deduplicator import BestPlateRead, Deduplicator
from src.detector import Detector
from src.frame_grabber import FrameGrabber, FramePacket
from src.ocr_engine import OCREngine
from src.output_emitter import OutputEmitter
from src.plate_localizer import PlateLocalizer
from src.quality_gate import quality_gate
from src.thermal_monitor import ThermalMonitor
from src.tracker import Tracker
from src.utils.logger import event
from src.utils.visualization import show


class InferencePipeline:
    """Own tracking on main, and serially consume copied crops on OCR worker."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.gpu_lock = threading.Lock()
        self.detector = Detector(
            config["vehicle_model"],
            config["vehicle_size"],
            80,
            {2, 3, 5, 7},
            config["vehicle_confidence"],
            config,
            self.gpu_lock,
            1.2,
        )
        self.localizer = PlateLocalizer(config, self.gpu_lock)
        self.ocr = OCREngine(config, self.gpu_lock)
        self.tracker = Tracker(config)
        self.dedup = Deduplicator(config, uuid.uuid4().hex)
        self.work: queue.Queue[dict | None] = queue.Queue(maxsize=4)
        self.errors: queue.Queue[BaseException] = queue.Queue(maxsize=1)
        self.state_lock = threading.Lock()
        self.finalized: set[int] = set()
        self.overlay: dict[int, str] = {}
        self.worker_heartbeat = time.monotonic()
        self.worker = threading.Thread(target=self._consume, daemon=True, name="ocr")
        self.thermal = ThermalMonitor(config)
        self.epoch = 0

    def _check_worker(self) -> None:
        if not self.errors.empty():
            raise RuntimeError("OCR/output worker failed") from self.errors.get_nowait()
        if time.monotonic() - self.worker_heartbeat > self.config["watchdog_seconds"]:
            raise TimeoutError("OCR/output heartbeat expired")

    def _enqueue(self, job: dict | None) -> None:
        while True:
            self._check_worker()
            try:
                self.work.put(job, timeout=0.2)
                return
            except queue.Full:
                pass

    def _emit(
        self, emitter: OutputEmitter, lost: set[int], ending: bool = False
    ) -> None:
        for record in self.dedup.finalize(lost, ending):
            emitter.emit(record)
            with self.state_lock:
                self.finalized.add(record["track_id"])
        with self.state_lock:
            self.finalized.difference_update(lost)
            for key in lost:
                self.overlay.pop(key, None)

    def _consume(self) -> None:
        emitter = None
        try:
            emitter = OutputEmitter(self.config)
            while True:
                self.worker_heartbeat = time.monotonic()
                try:
                    job = self.work.get(timeout=0.2)
                except queue.Empty:
                    continue
                if job is None:
                    self._emit(emitter, set(), ending=True)
                    return
                self.dedup.observe(job["observed"], job["step"], job["timestamp"])
                self._emit(emitter, set())
                for key, crop in job["crops"]:
                    self.worker_heartbeat = time.monotonic()
                    state = self.dedup.states.get(key)
                    if state is None or state.emitted:
                        continue
                    ok, meta = quality_gate(
                        crop,
                        self.config["vol_threshold"],
                        self.config["fft_threshold"],
                        self.config["min_width"],
                        self.config["min_height"],
                        self.config["quality_enabled"],
                    )
                    if not ok:
                        event("quality_rejected", track_id=key, **meta)
                        with self.state_lock:
                            self.overlay[key] = meta["reason"]
                        continue
                    if not self.dedup.should_read(key, meta["vol"], job["step"]):
                        continue
                    self.dedup.attempted(key, meta["vol"], job["step"])
                    text, confidence = self.ocr.read(crop)
                    self.dedup.offer(
                        key,
                        BestPlateRead(text, confidence, meta["vol"], job["timestamp"]),
                    )
                    with self.state_lock:
                        self.overlay[key] = (
                            f"{text} c={confidence:.2f} VoL={meta['vol']:.0f} "
                            f"FFT={meta['hf_ratio']:.2f}"
                        )
                self._emit(emitter, job["lost"])
        except BaseException as exc:
            self.errors.put_nowait(exc)
        finally:
            if emitter is not None:
                emitter.close()

    def process_frame(self, packet: FramePacket) -> list:
        """Detect, track, localize, and admit one ordered frame work packet."""
        lost = set()
        if packet.epoch != self.epoch:
            lost = self.tracker.reset()
            self.epoch = packet.epoch
        tracks, newly_lost = self.tracker.update(self.detector.predict(packet.frame))
        lost.update(newly_lost)
        with self.state_lock:
            finalized = self.finalized.copy()
        crops, byte_count = [], 0
        ordered = sorted(tracks, key=lambda track: track.track_id)
        if ordered:
            offset = self.tracker.step % len(ordered)
            ordered = ordered[offset:] + ordered[:offset]
        for track in ordered:
            if track.track_id in finalized:
                continue
            located = self.localizer.locate(packet.frame, track)
            if located is None:
                continue
            crop, _ = located
            if byte_count + crop.nbytes > 16 * 1024**2:
                event("crop_budget_exceeded", track_id=track.track_id)
                continue
            crops.append((track.track_id, crop.copy()))
            byte_count += crop.nbytes
        self._enqueue(
            {
                "step": self.tracker.step,
                "timestamp": packet.timestamp,
                "observed": {track.track_id for track in tracks},
                "lost": lost,
                "crops": crops,
            }
        )
        return tracks

    def run(self, grabber: FrameGrabber) -> None:
        """Run to EOF or cancellation, draining accepted work on orderly stop."""
        self.worker.start()
        self.thermal.start()
        grabber.start()
        count = 0
        try:
            while True:
                self._check_worker()
                packet = grabber.get_frame()
                if packet is None:
                    if grabber.done.is_set():
                        if grabber.error:
                            raise RuntimeError("Capture failed") from grabber.error
                        break
                    continue
                count += 1
                stride = self.thermal.stride
                if not grabber.lossless and count % stride:
                    event("thermal_skipped", frame_id=packet.frame_id, stride=stride)
                    continue
                if grabber.lossless and stride > 1:
                    time.sleep(self.config["thermal_cooldown_seconds"] * (stride - 1))
                tracks = self.process_frame(packet)
                if self.config["display"]:
                    with self.state_lock:
                        reads = self.overlay.copy()
                    if not show(packet.frame, tracks, reads):
                        break
        except KeyboardInterrupt:
            event("shutdown_requested")
        finally:
            grabber.stop()
            self.thermal.stop()
            try:
                if self.worker.is_alive() and self.errors.empty():
                    self._enqueue(None)
            finally:
                timeout = self.config["shutdown_timeout_seconds"]
                grabber.join(timeout)
                self.thermal.join(timeout)
                self.worker.join(timeout)
                cv2.destroyAllWindows()
                if any(t.is_alive() for t in (grabber, self.thermal, self.worker)):
                    raise TimeoutError("Worker did not stop; supervisor must terminate")
                self._check_worker()
                event("stopped", captured_drops=grabber.dropped, consumed=count)


def load_config(path: Path) -> dict:
    """Resolve paths and reject the most dangerous invalid runtime settings."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    for key in (
        "vehicle_model",
        "plate_model",
        "ocr_model",
        "alphabet",
        "csv_path",
        "sqlite_path",
    ):
        config[key] = str((path.parent / config[key]).resolve())
    for key in (
        "track_buffer",
        "stable_frames",
        "max_ocr_attempts",
        "retry_gap",
        "max_detections",
        "min_width",
        "min_height",
        "reconnect_attempts",
        "open_timeout_ms",
        "read_timeout_ms",
        "watchdog_seconds",
        "shutdown_timeout_seconds",
        "thermal_poll_seconds",
    ):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if config["max_detections"] > 100:
        raise ValueError("Reference admission cap is 100 detections")
    if not config["thermal_recover"] < config["thermal_warm"] < config["thermal_hot"]:
        raise ValueError("Thermal thresholds must be ordered")
    if config["sharpness_gain"] < 1:
        raise ValueError("Sharpness gain must be >=1")
    for key in (
        "final_confidence",
        "vehicle_confidence",
        "plate_confidence",
        "nms_iou",
        "fft_threshold",
    ):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be within [0,1]")
    if config["provider"] not in {"CUDAExecutionProvider", "CPUExecutionProvider"}:
        raise ValueError("Reference supports CUDA or CPU provider only")
    return config


def main() -> None:
    """CLI entry point with explicit source type and validated model startup."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config(args.config.resolve())
    source = int(args.source) if args.source.isdecimal() else args.source
    pipeline = InferencePipeline(config)
    pipeline.run(FrameGrabber(source, config))


if __name__ == "__main__":
    main()
```

The worker queue preserves frame order, including observation and loss events.
No loss event overtakes an OCR crop for the same track. One copied packet waiting
for admission may exist in main in addition to the four queued packets and one
being processed; account for that in RAM budgets. A finalized-ID snapshot may lag
one main-loop iteration, causing extra localization but **not extra OCR**.
Round-robin crop priority avoids always discarding the highest track IDs when the
16 MiB packet limit is reached. Detector confidence capping may still miss vehicles
beyond 100 admitted detections; the cap is deliberately observable and bounded.

The heartbeat detects a stuck OCR/output stage when main regains control. It
cannot interrupt an indefinitely blocked main-thread CUDA kernel. Production
hard watchdogs must live outside this process, monitor a published progress
counter, and restart with a new run ID. Windows driver TDR, model corruption and
GPU OOM are not recoverable merely by catching an exception in a thread.

## 6. Tests and benchmarks

### File: tests/test_quality_gate.py

```python
"""Regression checks for raw-size boundaries, constants, and invalid inputs."""

import cv2
import numpy as np

from src.quality_gate import quality_gate


def test_size_boundary() -> None:
    """Native 80x20 qualifies; a 79-pixel crop cannot be rescued by texture."""
    rng = np.random.default_rng(7)
    crop = rng.integers(0, 256, (20, 80, 3), dtype=np.uint8)
    assert quality_gate(crop)[0]
    assert quality_gate(crop[:, :79])[1]["reason"] == "too_small"


def test_blur_and_constant() -> None:
    """Blur degrades scores; a constant image is not considered readable."""
    rng = np.random.default_rng(3)
    crop = rng.integers(0, 256, (32, 128, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(crop, (15, 15), 4)
    _, sharp = quality_gate(crop)
    _, soft = quality_gate(blurred)
    assert sharp["vol"] > soft["vol"]
    assert not quality_gate(np.full_like(crop, 127))[0]


def test_safe_bypass() -> None:
    """Bypass scoring thresholds, never malformed input validation."""
    assert not quality_gate(np.empty((0, 0, 3), dtype=np.uint8), enabled=False)[0]
    assert not quality_gate(np.zeros((20, 80), dtype=np.float32))[0]
    assert quality_gate(np.zeros((20, 80, 4), dtype=np.uint8), enabled=False)[0]
```

### File: tests/test_pipeline_e2e.py

```python
"""Deterministic orchestration contracts without trained models or CUDA."""

import csv
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest

from src.deduplicator import BestPlateRead, Deduplicator
from src.frame_grabber import FrameGrabber
from src.output_emitter import OutputEmitter

CONFIG = {
    "stable_frames": 5,
    "final_confidence": 0.8,
    "max_ocr_attempts": 3,
    "retry_gap": 5,
    "sharpness_gain": 1.1,
    "plate_pattern": r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}",
}


def test_stable_once_and_bounded_retry() -> None:
    """Repeated frames do not repeat OCR or emit a parked vehicle twice."""
    dedup = Deduplicator(CONFIG, "test")
    dedup.observe({1}, 1, 1.0)
    assert dedup.should_read(1, 100, 1)
    dedup.attempted(1, 100, 1)
    dedup.offer(1, BestPlateRead("MH12AB1234", 0.9, 100, 1.0))
    assert not dedup.should_read(1, 100, 2)
    assert dedup.finalize(set()) == []
    for step in range(2, 6):
        dedup.observe({1}, step, float(step))
    records = dedup.finalize(set())
    assert len(records) == 1
    assert records[0]["reason"] == "stable"
    assert not dedup.should_read(1, 200, 8)
    assert dedup.finalize({1}) == []
    assert not dedup.states


def test_lost_no_read_and_rank() -> None:
    """Use the specified product ranking and preserve failed-read evidence."""
    dedup = Deduplicator(CONFIG, "test")
    dedup.observe({1, 2}, 1, 1.0)
    dedup.offer(1, BestPlateRead("MH12AB1234", 0.9, 100, 1.0))
    dedup.offer(1, BestPlateRead("MH12AB5678", 0.7, 200, 1.0))
    records = dedup.finalize({1, 2})
    assert records[0]["text"] == "MH12AB5678"
    assert records[1]["status"] == "no_read"
    assert len({row["event_id"] for row in records}) == 2


def test_file_capture_to_durable_event(monkeypatch, tmp_path) -> None:
    """Fake capture exercises file backpressure, EOF, finalization and sinks."""

    class Capture:
        def __init__(self, *args: object) -> None:
            self.index = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            return 30.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            self.index += 1
            if self.index > 12:
                return False, None
            return True, np.full((20, 80, 3), self.index, dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr("src.frame_grabber.cv2.VideoCapture", Capture)
    capture_config = {
        "realtime_file": False,
        "open_timeout_ms": 5000,
        "read_timeout_ms": 5000,
        "reconnect_attempts": 10,
    }
    grabber = FrameGrabber("fixture.mp4", capture_config)
    grabber.start()
    dedup = Deduplicator(CONFIG, "run")
    frames = []
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        packet = grabber.get_frame(0.1)
        if packet is not None:
            frames.append(packet.frame_id)
            dedup.observe({1}, packet.frame_id, packet.timestamp)
        elif grabber.done.is_set():
            break
    grabber.stop()
    grabber.join(1)
    assert not grabber.is_alive()
    assert grabber.error is None
    assert frames == list(range(1, 13))
    assert grabber.dropped == 0
    emitter = OutputEmitter(
        {
            "sqlite_path": str(tmp_path / "plates.db"),
            "csv_path": str(tmp_path / "plates.csv"),
            "webhook_url": "",
            "webhook_timeout_seconds": 2,
        }
    )
    record = dedup.finalize(set(), ending=True)[0]
    emitter.emit(record)
    emitter.emit(record)
    emitter.close()
    with sqlite3.connect(tmp_path / "plates.db") as db:
        assert db.execute("SELECT count(*) FROM plates").fetchone()[0] == 1
    with (tmp_path / "plates.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 1


@pytest.mark.parametrize(
    "confidence, reason, fail",
    [(0.95, "stable", False), (0.5, "eof", False), (0.9, "", True)],
)
def test_threaded_pipeline_with_real_tracker(
    monkeypatch,
    tmp_path,
    confidence: float,
    reason: str,
    fail: bool,
) -> None:
    """Exercise all orchestration stages; only capture/model calls are fakes."""
    import main
    from src.detector import Detection

    config = main.load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    config.update(
        {
            "thermal_enabled": False,
            "display": False,
            "csv_path": str(tmp_path / "threaded.csv"),
            "sqlite_path": str(tmp_path / "threaded.db"),
        }
    )
    image = np.random.default_rng(11).integers(0, 256, (40, 160, 3), dtype=np.uint8)

    class Capture:
        def __init__(self, *args: object) -> None:
            self.index = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            return 30.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            self.index += 1
            return (True, image.copy()) if self.index <= 12 else (False, None)

        def release(self) -> None:
            pass

    class FakeDetector:
        def __init__(self, *args: object) -> None:
            pass

        def predict(self, frame: np.ndarray) -> list[Detection]:
            return [Detection((0, 0, 160, 40), 0.95, 2)]

    class FakeLocalizer:
        def __init__(self, *args: object) -> None:
            pass

        def locate(self, frame: np.ndarray, track: object) -> tuple:
            return frame, (0, 0, 160, 40)

    class FakeOCR:
        def __init__(self, *args: object) -> None:
            self.calls = 0

        def read(self, crop: np.ndarray) -> tuple[str, float]:
            self.calls += 1
            if fail:
                raise MemoryError("Simulated inference allocation failure")
            return "MH12AB1234", confidence

    monkeypatch.setattr("src.frame_grabber.cv2.VideoCapture", Capture)
    monkeypatch.setattr(main, "Detector", FakeDetector)
    monkeypatch.setattr(main, "PlateLocalizer", FakeLocalizer)
    monkeypatch.setattr(main, "OCREngine", FakeOCR)
    pipeline = main.InferencePipeline(config)
    capture = FrameGrabber("fixture.mp4", config)
    if fail:
        with pytest.raises(RuntimeError, match="OCR/output worker failed"):
            pipeline.run(capture)
        assert not capture.is_alive()
        assert not pipeline.worker.is_alive()
        return
    pipeline.run(capture)
    assert pipeline.ocr.calls == 1
    assert pipeline.tracker.step == 12
    assert capture.dropped == 0
    assert not pipeline.worker.is_alive()
    with sqlite3.connect(config["sqlite_path"]) as db:
        records = db.execute("SELECT payload FROM plates").fetchall()
    assert len(records) == 1
    record = json.loads(records[0][0])
    assert record["text"] == "MH12AB1234"
    assert record["reason"] == reason


def test_real_tracker_expiry_and_epoch_ids() -> None:
    """Lost events and reconnect resets never collide with earlier IDs."""
    from src.detector import Detection
    from src.tracker import Tracker

    tracker = Tracker(
        {"track_threshold": 0.5, "track_buffer": 30, "match_threshold": 0.8}
    )
    tracks, _ = tracker.update([Detection((0, 0, 80, 30), 0.9, 2)])
    original = tracks[0].track_id
    for _ in range(30):
        _, lost = tracker.update([])
        assert not lost
    _, lost = tracker.update([])
    assert lost == {original}
    tracker.reset()
    tracks, _ = tracker.update([Detection((0, 0, 80, 30), 0.9, 2)])
    assert tracks[0].track_id > original


def test_live_overflow_is_bounded() -> None:
    """A live producer never waits for a slow consumer."""
    from src.frame_grabber import FramePacket

    grabber = FrameGrabber(0, {"realtime_file": False})
    frame = np.zeros((20, 80, 3), dtype=np.uint8)
    for index in range(10):
        grabber._put(FramePacket(frame, 0, index))
    assert grabber.frames.qsize() == 2
    assert grabber.dropped == 8
    assert grabber.get_frame().frame_id == 8
    assert grabber.get_frame().frame_id == 9


def test_retry_limit_and_stability_gap() -> None:
    """Read retries require sharpness and spacing, and stop at the cap."""
    dedup = Deduplicator(CONFIG, "bounded")
    dedup.observe({1}, 1, 0)
    for step, sharpness in [(1, 100), (6, 120), (11, 150)]:
        assert dedup.should_read(1, sharpness, step)
        dedup.attempted(1, sharpness, step)
    assert not dedup.should_read(1, 1000, 100)
    dedup.observe({1}, 10, 10)
    assert dedup.states[1].consecutive == 1


def test_reconnection_exceptions_have_bounded_backoff(monkeypatch) -> None:
    """Backend exceptions use the same retry budget as unsuccessful opens."""
    import cv2

    grabber = FrameGrabber(
        "rtsp://example.invalid/live",
        {
            "realtime_file": False,
            "reconnect_attempts": 10,
        },
    )
    delays = []

    def unavailable() -> None:
        raise cv2.error("mock backend failure")

    monkeypatch.setattr(grabber, "_open", unavailable)
    monkeypatch.setattr(grabber.stopping, "wait", delays.append)
    grabber.run()
    assert isinstance(grabber.error, OSError)
    assert grabber.done.is_set()
    assert delays == [1, 2, 4, 8, 16, 30, 30, 30, 30]


def test_thermal_hysteresis_and_sensor_failure(monkeypatch) -> None:
    """Thermal state changes are deterministic without NVIDIA hardware."""
    import sys
    from types import SimpleNamespace

    from src.thermal_monitor import ThermalMonitor

    temperatures = iter([77, 83, 87, 80, 78, float("nan")])
    monitor = ThermalMonitor(
        {
            "thermal_enabled": True,
            "device_id": 0,
            "thermal_hot": 86,
            "thermal_warm": 82,
            "thermal_recover": 78,
            "thermal_poll_seconds": 2,
        }
    )
    observed = []

    def wait(delay: float) -> None:
        observed.append(monitor.stride)
        if len(observed) == 6:
            monitor.stop()

    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByIndex=lambda index: index,
            NVML_TEMPERATURE_GPU=0,
            nvmlDeviceGetTemperature=lambda handle, sensor: next(temperatures),
        ),
    )
    monkeypatch.setattr(monitor.stopping, "wait", wait)
    monitor.run()
    assert observed == [1, 2, 4, 4, 1, 2]
    assert monitor.temperature is None


def test_yolo_decoding_letterbox_and_class_aware_nms() -> None:
    """Filter nonvehicles without suppressing a different vehicle class."""
    from types import SimpleNamespace

    from src.detector import Detector

    detector = Detector.__new__(Detector)
    detector.size, detector.classes = 640, 80
    detector.allowed, detector.threshold = {2, 3, 5, 7}, 0.1
    detector.config = {"nms_iou": 0.45, "max_detections": 100}
    output = np.zeros((1, 84, 3), dtype=np.float32)
    output[0, :4, :] = np.array([[320], [320], [320], [80]])
    output[0, 6, 0], output[0, 7, 1], output[0, 4, 2] = 0.9, 0.8, 0.99
    detector.session = SimpleNamespace(run=lambda tensor: output)
    result = detector.predict(np.zeros((320, 640, 3), dtype=np.uint8))
    assert [d.class_id for d in result] == [2, 3]
    assert all(d.bbox == (160, 120, 480, 200) for d in result)


def test_ctc_decoder_blank_and_repeat_semantics() -> None:
    """Collapse repeats only when no blank separates matching characters."""
    from types import SimpleNamespace

    from src.ocr_engine import OCREngine

    engine = OCREngine.__new__(OCREngine)
    engine.config = {
        "ocr_height": 48,
        "ocr_width": 320,
        "ocr_binary": False,
        "ocr_logits": True,
    }
    engine.alphabet = ["A", "B"]
    output = np.full((1, 5, 3), -10, dtype=np.float32)
    for timestep, label in enumerate([1, 1, 0, 1, 2]):
        output[0, timestep, label] = 10
    engine.session = SimpleNamespace(run=lambda tensor: output)
    text, confidence = engine.read(np.full((20, 80, 3), 127, dtype=np.uint8))
    assert text == "AAB"
    assert confidence > 0.99
```

These tests exercise deterministic pipeline **contracts**, not detector recall or
OCR quality. The threaded tests use the real pinned ByteTrack implementation and
fake model outputs; decoder tests use known synthetic tensors. They cover file
backpressure/EOF, live queue overflow, stable/lost finalization, retry budgets,
connection epochs, reconnect exceptions, thermal hysteresis, inference failure
shutdown, local persistence, YOLO coordinate decoding and CTC repeat handling.
They must not be reported as camera-to-text trained-model validation.

### File: scripts/benchmark.py

```python
"""Measure the CPU gate on local crops without inventing inference throughput."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.quality_gate import quality_gate  # noqa: E402


def main() -> None:
    """Report warm p50/p95/p99 gate time, including both quality metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("crop", type=Path)
    parser.add_argument("--runs", type=int, default=1000)
    args = parser.parse_args()
    if args.runs < 1:
        raise ValueError("runs must be positive")
    image = cv2.imread(str(args.crop))
    if image is None:
        raise ValueError("Cannot read crop")
    for _ in range(20):
        quality_gate(image)
    samples = []
    for _ in range(args.runs):
        start = time.perf_counter_ns()
        quality_gate(image)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    p95, p99 = np.percentile(samples, [95, 99])
    print(
        f"shape={image.shape} n={args.runs} p50_ms={statistics.median(samples):.3f} "
        f"p95_ms={p95:.3f} p99_ms={p99:.3f}"
    )


if __name__ == "__main__":
    main()
```

## 7. Running and interpreting output

```powershell
.\.venv\Scripts\python.exe main.py --source 'rtsp://camera.example/live' --config config.yaml
.\.venv\Scripts\python.exe main.py --source '.\video.mp4' --config config.yaml
.\.venv\Scripts\python.exe main.py --source 0 --config config.yaml
.\.venv\Scripts\python.exe scripts\benchmark.py '.\calibration\sharp_plate.png'
```

Example event **format**, not captured performance data:

```json
{"event":"quality_rejected","track_id":8,"reason":"blurry_vol","vol":34.8,"hf_ratio":0.08,"w":102,"h":24}
{"event":"thermal","celsius":83.0,"stride":2}
{"event":"plate_finalized","event_id":"run-id:8","status":"read","confidence":0.92}
{"event":"stopped","captured_drops":17,"consumed":400}
```

With `display: true`, green boxes identify matched vehicles, `id=` is the
run-scoped integer track ID, `pending` means no OCR result yet, and a text label
contains candidate text, `c` confidence, `VoL`, and `FFT`. Rejection labels explain
which gate failed. This is an asynchronous candidate overlay, **not** proof that
text was finalized or format-accepted. No image is sent to a cloud OCR service.
The display is local OpenCV, not the existing application's browser stream.

## 8. Acceptance, failure handling, and migration

- **Empty road:** empty detections age existing tracks; no OCR work is invented.
- **30 vehicles:** detector handles one frame, localizer iterates admitted tracks;
  queue sizes remain fixed, latency rises, and live capture drops stale frames.
- **Fast flyby:** preserve low-score associations and best sharp crops; short
  exposure, sufficient plate pixels and camera positioning are prerequisites.
- **Parked vehicle:** one confident read is finalized after five observations;
  subsequent OCR is suppressed until the track expires.
- **Occlusion:** ByteTrack retains association for 30 inference updates; it cannot
  reconstruct unreadable characters. Expiry yields a best read or `no_read`.
- **Night/rain/IR/glare:** raw quality gates may reject all crops. Calibrate by
  camera/domain, use illumination/exposure improvements, and report no-read rate.
- **RTSP disconnect:** 1/2/4/8/16/30-second bounded retry schedule, ten consecutive
  failures cause failure; successful reads reset the failure count.
- **Missing/corrupt weights:** session construction fails before capture starts.
- **GPU OOM:** stop the pipeline, drain if workers remain healthy, retain committed
  SQLite events. Restart in a new process with a separately qualified CPU graph
  or reduced model/resolution profile. Do not hot-loop retries on the same arena.
- **Thermal overload:** stride 2 at 82°C and stride 4 at 86°C for live feeds;
  exhaustive file mode waits instead of discarding decoded frames.
- **Worker/output failure:** propagate error, stop ingestion, and exit nonzero;
  uncommitted accepted work can be lost after a fatal sink/model failure.
- **Shutdown:** EOF and Ctrl+C drain admitted OCR jobs and finalize active tracks.
  Stopping does not promise processing every frame still in the capture queue.
- **Privacy:** local images and plate records need access control and retention;
  no default webhook, credential-bearing logging, or third-party OCR upload.

Before replacing the existing service, record baseline and candidate measurements
on exactly the same locally authorized videos, grouped by vehicle and camera:
vehicle recall, readable-plate recall, exact-string accuracy, false accepts,
`no_read` rate, duplicate finalized events per true passage, p50/p95 end-to-end
latency, quality rejection reasons, dropped frames, queue occupancy, and peak
VRAM/RSS after 30 minutes of 30-vehicle stress. Capture stage timing and NVML
per-process/device memory in that test harness; a CPU gate benchmark does not
certify total pipeline performance. The proposed 3.5 GiB peak is a deployment
acceptance target, not a guarantee imposed by ORT's arena parameters.

Run fault injection for missing models, malformed OCR outputs, disk full, network
loss, sensor unavailability, EOF with pending OCR, an output timeout, and a
simulated allocation error. Add recorded-model integration tests only after the
weight/dictionary contracts are supplied. Preserve current service behavior until
this qualification and its camera/event adapter tests pass.

## 9. Validation performed for this deliverable

The 21 complete Python files were extracted from this document, parsed, formatted,
and checked with Ruff 0.9.10 using `E,W,F,I`; all checks passed. The 16 included
CPU regression tests passed on the available Python 3.12 environment, including
real Supervision 0.25.0 tracking. The architecture and setup YAML templates were
parsed and compared: all 47 keys and values agree. Validation tools were installed
only into temporary isolated storage, not the application's environment.

The entire pinned dependency stack was not rebuilt in a clean deployment image.
Trained detector/plate/OCR weights, CUDA/TensorRT execution, actual camera streams,
recognition accuracy, peak VRAM, thermal behavior and export/calibration commands
still require target-hardware qualification. Synthetic passing tests do not remove
those explicit prerequisites.

## 10. Integration in the existing Hackathon service

The independent reference tree above was adapted into the running service without
replacing its camera API, browser video wall, persistence schema or provider
selection:

| Service component | Implementation |
|---|---|
| Vehicle model | `backend/utils/video_streamer.py` loads `backend/assets/yolov8n.onnx` first, then the existing `yolov8n.pt` fallback. |
| Plate model | Loads `backend/assets/license_plate_detector.onnx` first, then existing trained `backend/assets/license_plate_detector.pt`. |
| Tracking | Per-camera ByteTrack adapter at `backend/utils/anpr_tracking.py`; stable process-unique track IDs are returned through the existing `/api/cameras/{id}/detect` response. |
| Crop quality | CPU-only VoL/FFT/minimum-size gate in `backend/utils/anpr_runtime.py`, before cloud or local OCR. |
| Read lifecycle | Bounded best-crop, one-pending-read, retry and stable/lost finalization in `backend/utils/anpr_reads.py`; the best vehicle crop is archived before OCR admission so a no-read is still visible in Captures. |
| Local/cloud policy | `ANPR_ENGINE_MODE=hybrid` uses the selected provider, explicitly listed `ANPR_CLOUD_FALLBACK_PROVIDERS`, then local OCR. Leave cloud fallback empty to reduce rate-limit/API usage; `local` sends no cloud OCR request. |
| Runtime interface | Existing `/detect` and `/ocr-crop` routes retain their response fields; `/api/anpr/runtime` exposes queue/thermal state. |
| Bounds | Detector and OCR executors each admit at most 2 active + 4 queued jobs; each tracker accepts at most 100 detections per frame; each camera retains bounded crops and track state. |
| Higher-recall profile | `ANPR_ENGINE_MODE=hybrid`, `ANPR_TRACK_THRESHOLD=0.0`, `ANPR_PLATE_CONFIDENCE=0.10`, `ANPR_PLATE_IMGSZ=640`, native crop minimum 50×10 px; OCR retries up to 5 times after 0.5 seconds with a 0.90 sharpness tolerance. A missed full-vehicle plate detection gets one lower-vehicle zoom pass. |

OCR controls in `backend/.env` and the root `.env` are read at backend startup:

| Variable | Current/default | Effect when increased or decreased |
|---|---:|---|
| `ANPR_OCR_MAX_CANDIDATES` | 3 (max 3) | More crops/variants cost more CPU/GPU time; normally leave at 3. |
| `ANPR_OCR_VARIANT_COUNT` | 0 (0–3) | Enables CLAHE/thresholded crop variants after the raw crop fails. Try 1–2 for night/low-contrast scenes; disable if variants add false reads. |
| `ANPR_OCR_MIN_CONFIDENCE` | 0.50 | Lower accepts uncertain OCR; higher reduces false reads but rejects more candidates. |
| `ANPR_OCR_SINGLE_READ_CONFIDENCE` | 0.70 | Lower finalizes a one-frame recognition sooner; raise to require stronger OCR evidence. Lower bound is 0.50. |
| `ANPR_OCR_STABLE_FRAMES` / `ANPR_OCR_FINAL_CONFIDENCE` | 5 / 0.80 | Lower values finalize sooner; higher values need longer/more confident tracks. |
| `ANPR_OCR_MAX_ATTEMPTS` | 5 | Additional retries improve opportunities but consume OCR/provider quota. Frontend custom-feed crop submission is capped at 5 per track. |
| `ANPR_OCR_RETRY_GAP_SECONDS` | 0.5 | Shorter retries improve flyby chances but add load and repeated API calls. |
| `ANPR_OCR_RETRY_SHARPNESS_GAIN` | 0.90 | Lower allows similar/slightly softer distinct frames to corroborate; higher retries only when the crop is sharper. |
| `ANPR_CAPTURE_POLICY` / `ANPR_CUSTOM_CAPTURE_POLICY` | `read` / `read` | `read` writes only successful OCR results, preventing vehicle-only or unreadable-plate cards from entering Captures. Use `all` only when forensic review requires every detected vehicle. |
| `ANPR_CENTER_ROI_CENTER` / `ANPR_CENTER_ROI_WIDTH` | 0.50 / 1.00 | Live/browser-independent submissions use this horizontal band. Narrow it only when a constrained deployment needs a trigger lane. |
| `STREAM_OUTPUT_WIDTH` / `_HEIGHT` / `_JPEG_QUALITY` / `_FPS` | 1280 / 720 / 88 / 30 | Live MJPEG output bounds CPU and bandwidth use. Increase only when the host can encode the higher resolution without lag. |
| `VITE_ANPR_CUSTOM_OCR_REQUIRED_HITS`, `_MIN_CONFIDENCE`, `_MIN_VEHICLE_WIDTH`, `_MIN_VEHICLE_HEIGHT` | 1 / 0 / 16 / 12 | Browser custom feed submits crops immediately for the same first eight vehicles shown in the inspector. OCR quality checks decide whether a small crop is readable. |
| `VITE_ANPR_CUSTOM_OCR_CAPTURE_BUDGET` / `_MAX_SUBMITS_PER_TRACK` | 8 / 5 | Bound custom-feed OCR uploads per second and crop updates per track; subsequent sharper frames may improve the selected candidate. Vehicle and plate crops use the native video frame without upscaling. |
| `ANPR_CAPTURE_MIN_PLATE_CONFIDENCE` | 0.14 | Minimum plate-detector confidence for an early localized capture. Lower captures more candidate regions. |
| `ANPR_CAPTURE_ALLOW_CV2` / `ANPR_CAPTURE_ALLOW_BROWSER_ROI` | true / false | Allow morphology-based or browser fallback ROIs to qualify without a plate-detector box. Browser ROI is broad, so keep false unless validated. |
| `ANPR_PLATE_CONFIDENCE` | 0.10 | Weak full-crop boxes below this threshold no longer suppress the lower-vehicle zoom fallback; very low thresholds admit noisy plate boxes. |
| `ANPR_PLATE_IMGSZ` | 640 | Larger input helps the PyTorch plate detector resolve small plates; the active fixed-shape ONNX detector remains at its exported 320-pixel input. One lower-vehicle zoom pass is also attempted when the full-vehicle detector finds no plate. |
| `ANPR_PLATE_BOX_PAD_X` / `_Y` | 0.10 / 0.15 | Increase padding if the detector clips characters; excessive padding adds grille/background and can hurt OCR. |
| `ANPR_PLATE_CROP_PRIORITY` / `ANPR_CUSTOM_PLATE_CROP_PRIORITY` | `detector,cv2,browser` / `browser,detector,cv2` | Reorders only quality-approved ROI candidates. The calibrated custom-feed profile tries the same high-resolution browser plate crop shown in the inspector first; detector and CV2 localization remain fallbacks. |
| `ANPR_CLOUD_FALLBACK_PROVIDERS` | empty | Optional comma-separated `groq,gemini,gpt` fallbacks. Empty means selected provider then local, avoiding bursty cross-provider retries. |
| `ANPR_GROQ_MIN_INTERVAL_SECONDS` | 8 | Increase to reduce quota/429 errors; decrease only if the account quota supports it. Gemini/OpenAI have their own interval controls. |
| `ANPR_QUALITY_ENABLED`, `ANPR_VOL_THRESHOLD`, `ANPR_FFT_THRESHOLD`, `ANPR_MIN_PLATE_WIDTH`, `ANPR_MIN_PLATE_HEIGHT` | true / 75 / 0.15 / 50 / 10 | Relax thresholds/size for more OCR attempts; expect more blur/false reads. Use the quality settings only after saving a baseline. |

The bundled sample smoke test found enhanced variants did not add supported-format
local reads, so the default is `ANPR_OCR_VARIANT_COUNT=0`; test locally before
increasing it. Duplicate `ANPR_` entries have been removed from both environment
files. Restart after edits: `start_local.bat` loads backend controls from
`backend/.env`; Vite loads `VITE_` browser controls from root `.env` because
`frontend/vite.config.js` sets `envDir: '..'`. Docker Compose uses root `.env` for
backend settings as well.

The browser grid also exposes request/capture controls as root `.env` `VITE_` keys:

| Variable | Current | Tuning effect |
|---|---:|---|
| `VITE_ANPR_GRID_MAX_IN_FLIGHT` | 8 (hard cap 8) | Matches the backend's bounded detector worker count; raising further can increase queue latency. |
| `VITE_ANPR_GRID_FAST_DELAY_MS` / `IDLE_DELAY_MS` | 58 / 95 ms | Lower samples more often but can keep all eight slots saturated. |
| `VITE_ANPR_GRID_FAST_MOTION_THRESHOLD` | 0.008 normalized displacement | Lower marks more tracks as fast and uses the faster polling delay. In two bundled clips, p50 displacement was 0.0085–0.0094 per 200-ms sample. |
| `VITE_ANPR_GRID_OCR_REQUIRED_HITS` / `HIT_RESET_MS` | 2 / 5000 ms | Lower hit count captures flybys sooner; raise reset window if frame scheduling is sparse. |
| `VITE_ANPR_GRID_FAST_SINGLE_HIT_CONFIDENCE` | 75/100 | Allows a single frame for large, high-confidence/tentative or fast-moving vehicles; lower for more flybys, with more false triggers. |
| `VITE_ANPR_GRID_FAST_SINGLE_HIT_WIDTH` / `_HEIGHT` | 64 / 32 px | Lowers these to save smaller one-frame flybys; expect more unreadable crops. |
| `VITE_ANPR_GRID_OCR_MIN_CONFIDENCE` | 15/100 | Lower admits weaker vehicle boxes and more false positives. |
| `VITE_ANPR_GRID_OCR_MIN_VEHICLE_WIDTH` / `HEIGHT` | 32 / 20 native pixels | Lower admits smaller vehicles but their plate may not contain enough pixels to read. |
| `VITE_ANPR_GRID_OCR_CAPTURE_BUDGET` | 2 per camera/sec | Keeps OCR from competing excessively with live detection; backend admission also remains bounded. |
| `VITE_ANPR_GRID_OCR_MAX_SUBMITS_PER_TRACK` | 2 | Keeps only a couple of high-resolution samples per vehicle; the fast/high-confidence single-frame path still applies. |
| `VITE_ANPR_GRID_OCR_SOURCE_WIDTH` | 960 px | Raise toward source width for smaller plates; increases browser encoding and network work. |

On the bundled 720p and 1080p clips, 50 frames sampled at 200-ms intervals
produced averages of 35.8 and 36.6 raw vehicle boxes, 19.3 and 19.2 ByteTrack
outputs, and 29.6–43.0 ms vehicle inference p50–p95. For the top eight detections
per sample, local plate OCR produced format-valid outputs on 73/95 and 75/93
quality-passing crops, respectively. These are **unlabeled synthetic-video smoke
counts**, not exact-plate accuracy, live-camera speed guarantees, or complete recall.

From the repository root, install the optional export tools and regenerate both
static batch-one ONNX graphs from the checkpoints already in this workspace:

```powershell
.\venv\Scripts\python.exe -m pip install -r backend\requirements-anpr-export.txt
.\venv\Scripts\python.exe backend\scripts\export_anpr_models.py
```

The existing root `requirements.txt` pins `onnxruntime-gpu==1.19.2` and
`torch==2.5.1+cu121`; the `1.20.1` CUDA notes above describe only the standalone
reference scaffold, not this service environment. Do not replace the app's
installed runtime with the reference pins without re-qualifying CUDA/cuDNN.

The generated vehicle graph has `[1,3,640,640]` FP32 I/O and the trained single-class
plate graph `[1,3,320,320]` FP32 I/O; both use FP16 internals and opset 17. Export
requires the project checkpoints. If a graph fails provider/shape validation, the
service logs the reason and falls back to those local PyTorch checkpoints. CUDA
OOM during inference attempts a permanent-in-process CPU switch. Verify
`GET /api/anpr/runtime` and logs on the target laptop after restart. A checked
GPU provider or an ONNX export is not a field accuracy guarantee. The surrounding
reference prototype above remains separate documentation; the Hackathon runtime
integration below is the implementation to run for this repository.

## 11. Service integration verification

The OCR selector now ranks quality-approved plate-detector ROIs ahead of
high-texture browser context crops, then tries CV2 and browser candidates as
fallbacks. Local OCR receives up to three source-diverse candidates instead of
only the highest-VoL crop. On the bundled custom clip, cached local FastPlateOCR
returned syntax-valid candidates for 18 of 80 sampled vehicle crops with no cloud
requests; this is an OCR smoke result, not a labeled exact-match accuracy score.
`ANPR_OCR_RETRY_SHARPNESS_GAIN=0.90` now permits bounded rereads from distinct
frames at similar sharpness, allowing temporal votes when a parked plate crop does
not become artificially sharper.

The focused service tests use the actual per-camera ByteTrack implementation and
cover live/file frame contracts, bounded admission, thermal hysteresis, track
finalization, archive-before-OCR and local/cloud selection. On the bundled custom
plate-test clip, an ONNX vehicle smoke sampled 20 frames and measured 29–41 raw
vehicle boxes/frame. After exposing ByteTrack's tentative detections, the
integrated 0.0-threshold pipeline returned 28–37 visible vehicle boxes/frame
(32.2 mean) on 20 adjacent samples; tentative boxes keep IDs across confirmation. A 10-frame
localization sample produced 57 plate-detector boxes; lowering the native crop gate
from 80×20 to 64×16 raised quality-passing crops from 5 to 21. These are reproducible sample measurements, **not labeled
recall or exact-read accuracy**; low thresholds can add false detections and
small plate crops can remain unreadable. The hardware smoke test runs the bundled
vehicle and plate ONNX graphs on the CUDA EP when artifacts and GPU are available.
A successful vehicle detection is not evidence that a plate is localizable/readable;
collect domain-labeled camera data and tune the quality gate and OCR model before
deploying alerts. The model checkpoints and generated ONNX files remain local
artifacts and must be distributed with the service deployment.

In this workspace, `python -m pytest -q tests` passes **130 tests and 12
subtests**, including an ONNX CUDA smoke test on the RTX 3050 Laptop GPU. Ruff
`E,W,F,I` and formatter checks pass for the added runtime, tracking, coordinator,
exporter and tests. A root-wide `pytest -q` collection also encounters two
pre-existing backend tests importing unavailable modules (`utils.agents` and
`utils.yolov9_detector`); those unrelated tests were not changed.
