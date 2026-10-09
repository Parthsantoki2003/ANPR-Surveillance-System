"""Export vehicle and plate YOLOv8 checkpoints to static ONNX/FP16 graphs.

Install backend/requirements-anpr-export.txt in the same environment as the
application, then run from the repository root:

    python backend/scripts/export_anpr_models.py
"""

import argparse
import os
import tempfile
from pathlib import Path

import onnx
from onnxconverter_common import float16
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


def export_model(weights: Path, destination: Path, size: int) -> None:
    """Create a fixed batch-one FP32-I/O graph with FP16 internal tensors."""
    if not weights.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint: {weights}")
    exported = Path(
        YOLO(str(weights)).export(
            format="onnx",
            imgsz=size,
            batch=1,
            dynamic=False,
            simplify=False,
            opset=17,
            nms=False,
            device="cpu",
        )
    )
    model = onnx.load(str(exported))
    onnx.checker.check_model(model)
    model = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".onnx", delete=False
        ) as stream:
            temporary = Path(stream.name)
        onnx.save(model, str(temporary))
        verified = onnx.load(str(temporary))
        onnx.checker.check_model(verified)
        inputs = verified.graph.input
        if len(inputs) != 1:
            raise ValueError(f"Expected one input in {weights.name}")
        shape = [dim.dim_value for dim in inputs[0].type.tensor_type.shape.dim]
        if shape != [1, 3, size, size]:
            raise ValueError(f"Expected [1,3,{size},{size}], got {shape}")
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if exported.resolve() != destination.resolve():
            exported.unlink(missing_ok=True)
    print(f"exported={destination} input={shape} opset=17 internal=FP16 io=FP32")


def main() -> None:
    """Export the repository's provided vehicle and plate checkpoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicle", type=Path, default=ROOT / "yolov8n.pt")
    parser.add_argument(
        "--plate",
        type=Path,
        default=ROOT / "backend" / "assets" / "license_plate_detector.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "backend" / "assets")
    args = parser.parse_args()
    export_model(args.vehicle.resolve(), args.output_dir / "yolov8n.onnx", 640)
    export_model(
        args.plate.resolve(), args.output_dir / "license_plate_detector.onnx", 320
    )


if __name__ == "__main__":
    main()
