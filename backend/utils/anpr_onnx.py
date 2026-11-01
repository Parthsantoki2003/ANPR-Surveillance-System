"""Fixed-shape YOLOv8 ONNX inference, with original weights for CPU recovery."""

import logging
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

logger = logging.getLogger("sentinel.anpr")


class OnnxYolo:
    """Expose the small YOLO prediction interface used by the streaming service.

    CUDA calls are serialized by the caller's shared inference lock. Graphs must
    have FP32 I/O, raw YOLOv8 outputs and fixed batch-one input shapes. The arena
    limit does not include driver allocations or every CUDA workspace.
    """

    def __init__(
        self, path: Path, weights: Path, size: int, classes: int, arena_bytes: int
    ):
        import onnxruntime as ort
        import torch  # Preload the CUDA/cuDNN libraries used by this environment.

        if (
            not torch.cuda.is_available()
            or "CUDAExecutionProvider" not in ort.get_available_providers()
        ):
            raise RuntimeError("CUDA ONNX provider unavailable")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "gpu_mem_limit": arena_bytes,
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "cudnn_conv_use_max_workspace": "0",
                    },
                ),
                "CPUExecutionProvider",
            ],
        )
        self.session.disable_fallback()
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX CUDA initialization failed")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one model input and output")
        inp, out = inputs[0], outputs[0]
        if tuple(inp.shape) != (1, 3, size, size):
            raise ValueError("Unexpected ONNX input shape")
        if inp.type != "tensor(float)" or out.type != "tensor(float)":
            raise ValueError("Export with FP32 I/O and optional FP16 internals")
        if len(out.shape) != 3 or out.shape[:2] != [1, classes + 4]:
            raise ValueError("Expected raw YOLOv8 detection output")
        if not all(isinstance(d, int) and d > 0 for d in out.shape):
            raise ValueError("Static output shape required")
        self.input_value = ort.OrtValue.ortvalue_from_shape_and_type(
            inp.shape, np.float32, "cuda", 0
        )
        self.output_value = ort.OrtValue.ortvalue_from_shape_and_type(
            out.shape, np.float32, "cuda", 0
        )
        self.binding = self.session.io_binding()
        self.binding.bind_ortvalue_input(inp.name, self.input_value)
        self.binding.bind_ortvalue_output(out.name, self.output_value)
        self.size, self.classes, self.weights = size, classes, weights
        self.cpu_model = None

    def to(self, device: str):
        """Release this ORT session before loading the CPU recovery model."""
        if str(device) != "cpu":
            return self
        self.binding = self.input_value = self.output_value = self.session = None
        if self.cpu_model is None:
            from ultralytics import YOLO

            self.cpu_model = YOLO(str(self.weights)).to("cpu")
        return self

    def predict(self, image: np.ndarray, **kwargs) -> list:
        """Return CPU boxes compatible with the existing YOLO result consumers."""
        if kwargs.get("device") == "cpu" or self.cpu_model is not None:
            self.to("cpu")
            kwargs.update(device="cpu", quantize=32)
            return self.cpu_model.predict(image, **kwargs)
        size = self.size
        height, width = image.shape[:2]
        scale = min(size / width, size / height)
        new_width, new_height = round(width * scale), round(height * scale)
        left, top = (size - new_width) // 2, (size - new_height) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[top : top + new_height, left : left + new_width] = cv2.resize(
            image, (new_width, new_height)
        )
        tensor = (
            np.ascontiguousarray(
                canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
            )
            / 255
        )
        self.input_value.update_inplace(tensor)
        self.binding.synchronize_inputs()
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        output = self.binding.copy_outputs_to_cpu()[0][0].T
        return [
            SimpleNamespace(
                boxes=self._decode(output, width, height, scale, left, top, kwargs)
            )
        ]

    def _decode(self, rows, width, height, scale, left, top, options) -> list:
        threshold, overlap = options.get("conf", 0.25), options.get("iou", 0.45)
        labels = rows[:, 4:].argmax(axis=1)
        scores = rows[np.arange(len(rows)), labels + 4]
        valid = np.isfinite(rows).all(axis=1) & (scores >= threshold)
        allowed = options.get("classes")
        if allowed is not None:
            valid &= np.isin(labels, allowed)
        rows, labels, scores = rows[valid], labels[valid], scores[valid]
        selected = []
        if options.get("agnostic_nms") and len(rows):
            boxes = rows[:, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            keep = cv2.dnn.NMSBoxes(
                boxes.tolist(), scores.tolist(), threshold, overlap
            )
            for index in np.asarray(keep).reshape(-1):
                source = int(index)
                x, y, bw, bh = boxes[source]
                x1, y1 = max(0, (x - left) / scale), max(0, (y - top) / scale)
                x2, y2 = (
                    min(width, (x + bw - left) / scale),
                    min(height, (y + bh - top) / scale),
                )
                if x2 > x1 and y2 > y1:
                    selected.append(
                        SimpleNamespace(
                            xyxy=np.asarray([[x1, y1, x2, y2]], np.float32),
                            conf=np.asarray([scores[source]], np.float32),
                            cls=np.asarray([labels[source]], dtype=int),
                        )
                    )
        else:
            for label in np.unique(labels):
                indices = np.flatnonzero(labels == label)
                boxes = rows[indices, :4].copy()
                boxes[:, :2] -= boxes[:, 2:] / 2
                keep = cv2.dnn.NMSBoxes(
                    boxes.tolist(), scores[indices].tolist(), threshold, overlap
                )
                for index in np.asarray(keep).reshape(-1):
                    source = indices[int(index)]
                    x, y, bw, bh = boxes[int(index)]
                    x1, y1 = max(0, (x - left) / scale), max(0, (y - top) / scale)
                    x2, y2 = (
                        min(width, (x + bw - left) / scale),
                        min(height, (y + bh - top) / scale),
                    )
                    if x2 > x1 and y2 > y1:
                        selected.append(
                            SimpleNamespace(
                                xyxy=np.asarray([[x1, y1, x2, y2]], np.float32),
                                conf=np.asarray([scores[source]], np.float32),
                                cls=np.asarray([label], dtype=int),
                            )
                        )
        selected.sort(key=lambda box: float(box.conf[0]), reverse=True)
        return selected[: options.get("max_det", 100)]


def load_detector(
    weights: Path, onnx_path: Path, size: int, classes: int, arena_bytes: int
):
    """Prefer an exported ONNX graph; preserve an explicit weights fallback."""
    if not weights.is_file():
        raise FileNotFoundError(f"Missing detector weights: {weights.name}")
    if onnx_path.is_file():
        try:
            model = OnnxYolo(onnx_path, weights, size, classes, arena_bytes)
            logger.info("ANPR detector backend=onnx model=%s", onnx_path.name)
            return model
        except Exception as exc:
            logger.warning(
                "ANPR ONNX unavailable model=%s error=%s; using original weights",
                onnx_path.name,
                type(exc).__name__,
            )
    from ultralytics import YOLO

    return YOLO(str(weights))
