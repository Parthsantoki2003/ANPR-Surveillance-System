# ANPR blur and resolution filter guide

## Scope and operating contract

This document implements **STAGE 5: QUALITY GATE**, between **STAGE 4:
PLATE LOCALIZATION** and **STAGE 6: OCR INFERENCE**. Score the **original,
raw-resolution plate crop from the decoded frame**, not a detector thumbnail,
resized crop, rectified crop, denoised image, sharpened image, or binary image.
Mapping detector coordinates back to the original frame is the caller's job.
Grayscale conversion is the only intensity conversion used for scoring.

The CPU-only gate avoids spending scarce GPU OCR capacity on rejected crops;
it does not allocate CUDA memory. NumPy FFT uses CPU memory, including complex
arrays, so crop size and concurrency must remain bounded on a 16 GB laptop.
Rejection means “do not OCR this crop,” not “discard this vehicle.” Retain the
track and allow a later, better crop, subject to bounded scheduling and track
expiry. No filter can guarantee reading every vehicle or recover lost detail.

| Setting | Initial value | Contract |
| --- | --- | --- |
| Minimum width, height | 80, 20 pixels | Exactly 80×20 passes the size check |
| VoL threshold | 100.0 | Accept equality; camera-dependent starting point |
| FFT magnitude ratio threshold | 0.15 | Accept equality; not a power ratio |
| Excluded FFT disk radius | `int(0.2 * min(h, w))` | 40% diameter, not 40% radius |
| Maximum crop area | 2,073,600 pixels | Safety limit, including bypass mode |
| Filter enabled | `True` | `False` bypasses quality, never input safety |
| Per-crop logging | Off | Aggregate reasons by default; opt in deliberately |

Save the six Python blocks below under their heading filenames in one working
directory. They require Python 3.10+, NumPy and OpenCV; visualization/calibration
also require Matplotlib. Tests use stdlib `unittest`; no GPU or scikit-learn is
required. Run each command described in prose using your configured interpreter.
Only this Markdown document is the delivered file; scripts are embedded sources.
For a fresh environment, dependencies can be installed with
`python -m pip install numpy opencv-python matplotlib`; no separate setup guide
or canonical pipeline modules are needed to run these standalone scripts.

The standalone API names differ from the canonical pipeline's flat configuration:
`quality_enabled` maps to `enabled`, `vol_threshold` to `vol_thresh`,
`fft_threshold` to `fft_thresh`, `min_width` to `min_w`, and `min_height` to
`min_h`. Translate these keys explicitly when integrating; do not pass the
canonical configuration dictionary unchanged. Both use defaults 100.0/0.15,
80×20, strict AND, and the DC-included FFT magnitude ratio. This standalone
module adds safety limits and rejects nonopaque BGRA rather than silently
ignoring transparency; opaque BGRA, BGR, and grayscale are accepted.

## Theory, interpretation, and evidence

Blur spreads character strokes, merges nearby edges, and removes discriminating
high-frequency detail. Noise, compression, glare, skew, and insufficient character
height also hurt OCR. Tesseract's quality guidance [1] documents sensitivity to
noise, resolution, binarization, and skew, but is **not** a controlled ANPR blur
error-rate study. There is no defensible universal percentage reduction in OCR
errors from these thresholds. Measure your OCR model on representative vehicles.
Report character error rate $\mathrm{CER}=(S+D+I)/N$, exact-plate error rate,
and vehicle read coverage, with and without gating on the same held-out tracks.
A lower error rate among accepted crops alone can hide lost vehicle coverage.
Do not present synthetic test results or the targets below as measured accuracy.

### Variance of Laplacian (VoL)

For grayscale intensity $I$, the continuous Laplacian is
$$
\nabla^2 I=\frac{\partial^2 I}{\partial x^2}
            +\frac{\partial^2 I}{\partial y^2}.
$$
The default OpenCV `ksize=1` discrete approximation uses a center coefficient
of $-4$ and four axial neighbors of $+1$. At the image boundary this guide uses
`BORDER_REFLECT_101`. With $L=\nabla^2 I$ and $N=hw$ pixels,
$$
\mu_L=\frac{1}{N}\sum_{x,y}L(x,y),\qquad
\mathrm{VoL}=\frac{1}{N}\sum_{x,y}(L(x,y)-\mu_L)^2.
$$
Second differences emphasize abrupt transitions; smoothing usually reduces their
variance. Use `CV_64F` so negative derivatives are preserved; NumPy's `var()`
uses population variance (`ddof=0`). OpenCV documents the operator [2], not a
universal blur threshold. Its tutorial's preliminary Gaussian smoothing is
intentionally **not** copied here: that would change the raw-crop metric.

VoL is sensitive to contrast, sensor noise, crop borders, resampling, and scale.
For an unclipped intensity scaling $a$, VoL scales by $a^2$. Sharp low-contrast
or nearly uniform plates can fail; noisy or strongly bordered blurry crops can
pass. Pixel dimensions do not guarantee readable character height.

### FFT complement and exact semantics

The two-dimensional discrete Fourier transform is [3, 4]
$$
F(u,v)=\sum_{y=0}^{h-1}\sum_{x=0}^{w-1}I(y,x)
       e^{-2\pi i(uy/h+vx/w)}.
$$
After `fftshift`, let $M=|F|$, center $(c_y,c_x)=(\lfloor h/2\rfloor,
\lfloor w/2\rfloor)$, and $r=\lfloor0.2\min(h,w)\rfloor$. Define
$$
H(y,x)=\mathbf{1}[(y-c_y)^2+(x-c_x)^2>r^2],\qquad
R_M=\frac{\sum H M}{\sum M+10^{-8}}.
$$
This preserves the requested example's **magnitude-sum ratio** and includes DC
in the denominator. It is often loosely called “high-frequency energy,” but
**true squared-magnitude energy** would use $R_E=\sum H|F|^2/\sum|F|^2$.
NumPy explicitly distinguishes amplitude from power [3]. Their thresholds are
not interchangeable. Do not subtract the mean, window, square the spectrum, or
resize without defining a new metric and recalibrating. DC makes this ratio
brightness-sensitive. The disk is in FFT-bin coordinates, not an isotropic
cycles-per-pixel cutoff for rectangular crops. Keep that convention consistent.

Blur often suppresses high frequencies relative to low frequencies. FFT can
reject some false positives from VoL but is not an independent proof of legibility.
Constant/no-texture images are explicitly rejected, including all-zero images;
zero thresholds must not accidentally accept them. A **strict AND** gate means
FFT **cannot rescue low VoL**. A separately calibrated alternative could use
`VoL passes OR (FFT passes AND edge density passes)` after safety/size checks;
that is a different classifier and can admit noise. It is not enabled here.

## Standalone script: `quality_gate.py`

This module is usable without other scripts. `full_metrics=True` computes FFT
for low-VoL crops for calibration; normal production calls short-circuit. Invalid
configuration raises `ValueError`; malformed images produce structured rejection
metadata. Only nonempty `uint8` gray, one-channel, BGR, or opaque BGRA arrays are
accepted. Float/16-bit images require an explicit, calibrated upstream conversion;
there is no silent clipping or NaN conversion. Nonopaque BGRA is rejected rather
than scoring hidden RGB content. Noncontiguous arrays are safely made contiguous.

```python
from __future__ import annotations

import math
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

Gray: TypeAlias = NDArray[np.uint8]
Metadata: TypeAlias = dict[str, str | int | float | bool | None]
MAX_PIXELS = 2_073_600


def safe_gray(crop: object, max_pixels: int = MAX_PIXELS) -> Gray:
    if not isinstance(crop, np.ndarray):
        raise ValueError("invalid_type")
    if crop.size == 0:
        raise ValueError("empty_image")
    if crop.dtype != np.uint8:
        raise ValueError("unsupported_dtype")
    if crop.ndim not in (2, 3):
        raise ValueError("invalid_shape")
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("empty_image")
    if h * w > max_pixels:
        raise ValueError("too_large")
    if crop.ndim == 3 and crop.shape[2] not in (1, 3, 4):
        raise ValueError("unsupported_channels")
    image = np.ascontiguousarray(crop)
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    if image.shape[2] == 4:
        if not np.all(image[:, :, 3] == 255):
            raise ValueError("nonopaque_alpha")
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def fft_magnitude_ratio(gray: Gray) -> float:
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    radius = int(0.2 * min(h, w))
    outside = (y - h // 2) ** 2 + (x - w // 2) ** 2 > radius**2
    return float(magnitude[outside].sum() / (magnitude.sum() + 1e-8))


def quality_gate(
    plate_crop: object,
    vol_thresh: float = 100.0,
    fft_thresh: float = 0.15,
    min_w: int = 80,
    min_h: int = 20,
    *,
    enabled: bool = True,
    full_metrics: bool = False,
    max_pixels: int = MAX_PIXELS,
) -> tuple[bool, Metadata]:
    limits = (min_w, min_h, max_pixels)
    if any(type(value) is not int or value < 1 for value in limits):
        raise ValueError("size limits must be positive integers")
    if not math.isfinite(vol_thresh) or vol_thresh < 0:
        raise ValueError("vol_thresh must be finite and nonnegative")
    if not math.isfinite(fft_thresh) or not 0 <= fft_thresh <= 1:
        raise ValueError("fft_thresh must be finite and in [0, 1]")
    meta: Metadata = {"vol": None, "hf_ratio": None, "enabled": enabled}
    try:
        gray = safe_gray(plate_crop, max_pixels)
    except (ValueError, cv2.error) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "decode_error"
        return False, {**meta, "reason": reason}
    h, w = gray.shape
    meta.update(w=w, h=h)
    if not enabled:
        return True, {**meta, "reason": "bypassed"}
    if w < min_w or h < min_h:
        return False, {**meta, "reason": "too_small"}
    if int(gray.max()) == int(gray.min()):
        return False, {**meta, "reason": "no_texture", "vol": 0.0, "hf_ratio": 0.0}
    vol = float(
        cv2.Laplacian(
            gray, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101
        ).var()
    )
    meta["vol"] = vol
    if vol < vol_thresh and not full_metrics:
        return False, {**meta, "reason": "blurry_vol"}
    ratio = fft_magnitude_ratio(gray)
    meta["hf_ratio"] = ratio
    if not math.isfinite(vol) or not math.isfinite(ratio):
        return False, {**meta, "reason": "nonfinite_score"}
    if vol < vol_thresh:
        return False, {**meta, "reason": "blurry_vol"}
    if ratio < fft_thresh:
        return False, {**meta, "reason": "blurry_fft"}
    return True, {**meta, "reason": "accepted"}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Score a raw plate crop")
    parser.add_argument("image")
    parser.add_argument("--disable", action="store_true")
    args = parser.parse_args()
    crop = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
    passed, metadata = quality_gate(crop, enabled=not args.disable)
    print(json.dumps({"passed": passed, **metadata}, allow_nan=False))
```

Run `python quality_gate.py raw_plate.png`; `--disable` is a debugging bypass.
No plate text, file paths, camera URLs, or credentials are included in its JSON.
Only safety validation still applies in bypass mode, so even a 1×1 constant safe
image can pass; label and isolate such runs rather than using them as production.

## Standalone script: `visualize_blur.py`

Run `python visualize_blur.py sharp.png --blurry blurry.png --output fft.png`.
Without `--blurry`, a Gaussian-blurred derivative is generated for illustration,
**not** treated as independent calibration data. Spectra share the same log
magnitude color scale. The exclusion disk is drawn in red; it includes DC.
This opt-in plot contains plate imagery: use authorized examples and protect output.

```python
import argparse

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from quality_gate import quality_gate, safe_gray  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sharp")
    parser.add_argument("--blurry")
    parser.add_argument("--output", default="fft.png")
    args = parser.parse_args()
    sharp = safe_gray(cv2.imread(args.sharp, cv2.IMREAD_UNCHANGED))
    blurry = (
        safe_gray(cv2.imread(args.blurry, cv2.IMREAD_UNCHANGED))
        if args.blurry
        else cv2.GaussianBlur(sharp, (15, 15), 4)
    )
    images = (sharp, blurry)
    spectra = [np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g)))) for g in images]
    vmax = max(float(s.max()) for s in spectra)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    names = (
        "Sharp candidate",
        "Blur candidate" if args.blurry else "Synthetic Gaussian blur",
    )
    for col, (gray, spectrum, name) in enumerate(zip(images, spectra, names)):
        passed, meta = quality_gate(gray, full_metrics=True)
        axes[0, col].imshow(gray, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(
            f"{name}: {gray.shape[1]}x{gray.shape[0]}\n"
            f"VoL={meta['vol']}, R={meta['hf_ratio']}\n"
            f"pass={passed}, reason={meta['reason']}"
        )
        axes[1, col].imshow(spectrum, cmap="magma", vmin=0, vmax=vmax)
        h, w = gray.shape
        axes[1, col].add_patch(
            Circle((w // 2, h // 2), int(0.2 * min(h, w)), fill=False, color="red")
        )
        axes[1, col].set_title("log(1 + |FFT|), common color scale")
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
```

## Calibration protocol and leakage prevention

1. Collect **at least 200 manually labeled raw plate crops**, preferably many
   more across independent vehicles and cameras. Include day/night/IR, glare,
   motion/defocus, compression, low contrast, perspective, and sizes near 80×20.
   Do not resize or enhance crops. Save losslessly when possible; the original
   stream's compression is part of the deployment distribution.
2. Label `sharp` or `blurry` based on original detail, blind to metric values.
   Use two reviewers and resolve ambiguity; do not equate OCR failure with blur.
   Retain sharp-but-too-small examples so resolution losses remain visible.
   Separately annotate conditions for later subgroup reporting.
3. Create UTF-8 CSV columns `path,label,vehicle_id,camera_id,split`. Paths are
   local, relative to the CSV's directory or absolute; never RTSP credentials.
   IDs are opaque study IDs, not recognized plate text. `split` is `tune` or
   `test`, assigned **before scoring**. An example row is
   `crops\p0001.png,sharp,v001,cam01,tune` (with the header above).
4. Put every appearance of a physical vehicle and all data from one camera in
   the same partition. If a vehicle crosses cameras, group those cameras and
   vehicles into one connected component before splitting. A composite
   `(camera_id, vehicle_id)` key alone does **not** prevent camera leakage.
   Use approximately 70% of independent groups for tuning, 30% for test.
   Both splits need both labels. One connected component cannot support this
   evaluation: acquire independent cameras/vehicles, do not split nearby frames.
5. The script checks disjoint vehicle IDs, camera IDs, repeated paths, and
   identical decoded images across splits. Near-duplicates still require study
   curation; hashes do not detect resized/compressed copies or mislabeled IDs.
6. Sweep **both** thresholds on tuning data. Define sharp as positive:
   $\mathrm{recall}=TP/(TP+FN)$, $\mathrm{precision}=TP/(TP+FP)$,
   $\mathrm{blurry\ rejection}=TN/(TN+FP)$. Safety/size/texture rejections count
   in the denominators; missing/corrupt inputs abort calibration, not vanish.
7. Select a tuning point only if sharp recall ≥95% **and** blurry rejection
   ≥80%. Prefer higher rejection, then recall, then precision. Freeze it before
   evaluating test data once. Test failure means the target is not demonstrated;
   do not retune on test. No feasible tuning point means no selected threshold.
8. Record counts, subgroup outcomes, versions, and uncertainty. Two hundred
   correlated crops are not 200 independent observations. Bootstrap confidence
   intervals by independent camera/vehicle connected components for a formal
   study. Targets here are empirical selection criteria, not confidence bounds.

## Standalone script: `calibrate_gate.py`

Run `python calibrate_gate.py labels.csv --out calibration`. Output is a complete
2-D tuning sweep CSV, a tuning precision-recall family plot, and a JSON selection
report. No test curve is used for selection. The grid includes every unique
observed tuning VoL/ratio boundary plus endpoints and defaults; predictions
change only at these boundaries, so it searches the empirical operating points.
Quadratic grid growth is suitable for the initial 200-crop study; for very large
studies use a preregistered coarser grid or optimized cumulative counts, and label
that search as approximate. The script never silently relaxes recall targets.

```python
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from quality_gate import quality_gate, safe_gray  # noqa: E402


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    tn = int(np.sum(~y & ~pred))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "rejection": tn / (tn + fp),
        "accepted": tp + fp,
    }


def load_data(path: Path) -> tuple[list[dict[str, str]], np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label", "vehicle_id", "camera_id", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("missing CSV columns")
        rows = list(reader)
    if len(rows) < 200:
        raise ValueError("at least 200 labeled crops are required")
    for row in rows:
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in required):
            raise ValueError("missing CSV value")
        for key in required:
            row[key] = row[key].strip()
        if row["label"] not in {"sharp", "blurry"}:
            raise ValueError("label must be sharp or blurry")
        if row["split"] not in {"tune", "test"}:
            raise ValueError("split must be tune or test")
    for split in ("tune", "test"):
        labels = {r["label"] for r in rows if r["split"] == split}
        if labels != {"sharp", "blurry"}:
            raise ValueError("each split must contain both labels")
    for key in ("vehicle_id", "camera_id"):
        tune = {r[key] for r in rows if r["split"] == "tune"}
        test = {r[key] for r in rows if r["split"] == "test"}
        if tune & test:
            raise ValueError(f"cross-split {key} leakage")
    seen_paths: set[Path] = set()
    seen_images: dict[str, str] = {}
    features = []
    for index, row in enumerate(rows):
        image_path = (path.parent / row["path"]).resolve()
        if image_path in seen_paths:
            raise ValueError("duplicate crop path")
        seen_paths.add(image_path)
        crop = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        try:
            gray = safe_gray(crop)
        except (ValueError, cv2.error) as exc:
            raise ValueError(f"invalid image at row {index + 2}") from exc
        digest = hashlib.sha256(str(gray.shape).encode() + gray.tobytes()).hexdigest()
        if digest in seen_images and seen_images[digest] != row["split"]:
            raise ValueError("identical image across splits")
        seen_images[digest] = row["split"]
        _, meta = quality_gate(gray, full_metrics=True)
        eligible = meta["reason"] in {"accepted", "blurry_vol", "blurry_fft"}
        features.append((eligible, meta["vol"] or 0, meta["hf_ratio"] or 0))
    return rows, np.asarray(features, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("calibration"))
    args = parser.parse_args()
    rows, features = load_data(args.csv)
    y = np.array([r["label"] == "sharp" for r in rows])
    tune = np.array([r["split"] == "tune" for r in rows])
    valid = features[:, 0].astype(bool)
    vol, ratio = features[:, 1], features[:, 2]
    tune_vol = vol[tune & valid]
    tune_ratio = ratio[tune & valid]
    highest = float(tune_vol.max()) if tune_vol.size else 0.0
    vol_grid = np.unique(np.r_[0.0, 100.0, tune_vol, np.nextafter(highest, np.inf)])
    fft_grid = np.unique(np.r_[0.0, 0.15, tune_ratio, 1.0])
    args.out.mkdir(parents=True, exist_ok=True)
    best = None
    best_key = None
    fig, ax = plt.subplots(figsize=(7, 5))
    columns = [
        "vol_thresh",
        "fft_thresh",
        "tp",
        "fp",
        "fn",
        "tn",
        "recall",
        "precision",
        "rejection",
        "accepted",
    ]
    with (args.out / "sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for vf in vol_grid:
            points = []
            for ff in fft_grid:
                pred = valid & (vol >= vf) & (ratio >= ff)
                result = metrics(y[tune], pred[tune])
                candidate = {"vol_thresh": float(vf), "fft_thresh": float(ff), **result}
                writer.writerow(candidate)
                points.append((result["recall"], result["precision"]))
                if result["recall"] >= 0.95 and result["rejection"] >= 0.80:
                    key = (
                        result["rejection"],
                        result["recall"],
                        result["precision"],
                        -float(vf),
                        -float(ff),
                    )
                    if best_key is None or key > best_key:
                        best, best_key = candidate, key
            ax.plot(*zip(*points), color="steelblue", alpha=0.15)
    report = {
        "status": "infeasible_on_tune" if best is None else "selected_on_tune",
        "selected": best,
        "counts": {s: sum(r["split"] == s for r in rows) for s in ("tune", "test")},
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "test": None,
        "test_target_met": None,
        "precision_at_zero_acceptance": "defined as 1 for plotting only",
    }
    if best is not None:
        pred = valid & (vol >= best["vol_thresh"]) & (ratio >= best["fft_thresh"])
        heldout = metrics(y[~tune], pred[~tune])
        report["test"] = heldout
        report["test_target_met"] = (
            heldout["recall"] >= 0.95 and heldout["rejection"] >= 0.80
        )
        ax.scatter(
            best["recall"], best["precision"], color="red", label="Selected on tune"
        )
        ax.legend()
    ax.set(
        xlabel="Sharp recall",
        ylabel="Sharp precision",
        title="Tune PR family: FFT sweep for each VoL threshold",
        xlim=(0, 1.01),
        ylim=(0, 1.01),
    )
    fig.tight_layout()
    fig.savefig(args.out / "precision_recall.png", dpi=160)
    plt.close(fig)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "selection.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
```

## Integration, nighttime processing, and perspective

- Score **before** preprocessing and before OCR queue submission; preserve the
  original crop for both metrics. Do not gate an upscaled sub-80×20 crop.
- Apply selected thresholds as a versioned configuration; log that version and
  aggregate rejection counts. A crop can fail multiple checks; the returned
  reason is the first failing stage. `None` means “not computed,” not zero.
- Leave per-crop events off unless required. If enabled, use only the returned
  metadata and an ephemeral event ID; avoid plate strings, source addresses,
  credentials, crop bytes, persistent vehicle IDs, and exception dumps.
  Bound logging queues, restrict retention/access, and avoid logging in timed
  regions. Raw crops and spectrum images themselves are sensitive study data.
- Night/IR enhancement is not deblurring. Only apply the CLAHE → bilateral →
  adaptive Gaussian sequence below **after passing**, and only when the OCR
  model was trained/validated on that input convention. Otherwise keep the
  model's native preprocessing. CLAHE uses clip limit 2.0 and an 8×8 tile grid;
  bilateral uses `d=5`, `sigmaColor=50`, `sigmaSpace=50`; adaptive threshold
  uses block size 31, `C=5` [5–7]. Validate both accuracy and added CPU cost.
- Perspective correction requires measured four corners of the plate in crop
  coordinates (TL, TR, BR, BL). A detector bounding box does not determine yaw
  or a projective transform. Reject degenerate/out-of-bounds points; skip
  correction when corners are unavailable. Measure corner uncertainty and
  verify ordering upstream; convexity alone cannot prove correct ordering.

## Standalone script: `prepare_ocr.py`

Run `python prepare_ocr.py raw.png ready.png`; use `--vol-thresh` and `--fft-thresh`
for frozen calibration values; add `--night-trained` only for a compatible OCR
model. Optional `--corners` takes eight measured x/y coordinates
in TL, TR, BR, BL order. Output width 160 and height 48 are example OCR dimensions,
not inferred plate geometry; set these to the actual model contract. All geometry,
resizing, and enhancement happen after the gate. No image is written on rejection.

```python
import argparse
import json

import cv2
import numpy as np
from quality_gate import quality_gate, safe_gray


def prepare_ocr(
    crop: object,
    *,
    night_trained: bool = False,
    corners: np.ndarray | None = None,
    size: tuple[int, int] = (160, 48),
    vol_thresh: float = 100.0,
    fft_thresh: float = 0.15,
) -> tuple[np.ndarray | None, dict]:
    passed, meta = quality_gate(crop, vol_thresh, fft_thresh)
    if not passed:
        return None, meta
    if any(type(v) is not int or not 2 <= v <= 2048 for v in size):
        raise ValueError("invalid OCR output dimensions")
    gray = safe_gray(crop)
    width, height = size
    if corners is not None:
        points = np.asarray(corners, dtype=np.float32)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("four finite measured corners required")
        h, w = gray.shape
        if (
            np.any(points < 0)
            or np.any(points[:, 0] > w - 1)
            or np.any(points[:, 1] > h - 1)
        ):
            raise ValueError("corners outside crop")
        if not cv2.isContourConvex(points) or cv2.contourArea(points) < 4:
            raise ValueError("degenerate or incorrectly ordered corners")
        target = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        )
        matrix = cv2.getPerspectiveTransform(points, target)
        gray = cv2.warpPerspective(gray, matrix, size)
    else:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_LINEAR)
    if night_trained:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)
        gray = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=5,
        )
    return gray, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--night-trained", action="store_true")
    parser.add_argument("--vol-thresh", type=float, default=100.0)
    parser.add_argument("--fft-thresh", type=float, default=0.15)
    parser.add_argument("--corners", type=float, nargs=8)
    args = parser.parse_args()
    measured = (
        np.array(args.corners).reshape(4, 2) if args.corners is not None else None
    )
    image, metadata = prepare_ocr(
        cv2.imread(args.input, cv2.IMREAD_UNCHANGED),
        night_trained=args.night_trained,
        corners=measured,
        vol_thresh=args.vol_thresh,
        fft_thresh=args.fft_thresh,
    )
    print(json.dumps(metadata, allow_nan=False))
    if image is not None and not cv2.imwrite(args.output, image):
        raise OSError("could not write OCR image")
```

## Standalone script: `test_quality_gate.py`

Run `python -m unittest -v test_quality_gate`. Synthetic arrays validate numerical
and safety contracts, not field accuracy. Calibration also validates its CSV and
partition invariants at runtime; execute it on an authorized held-out dataset
before deploying. These tests need only NumPy, OpenCV, and the two core modules.

```python
import unittest

import cv2
import numpy as np
from prepare_ocr import prepare_ocr
from quality_gate import fft_magnitude_ratio, quality_gate, safe_gray


def pattern(h: int = 20, w: int = 80) -> np.ndarray:
    return ((np.indices((h, w)).sum(axis=0) % 2) * 255).astype(np.uint8)


class GateTests(unittest.TestCase):
    def test_exact_size_and_strict_boundaries(self) -> None:
        self.assertTrue(quality_gate(pattern())[0])
        for crop in (pattern(19, 80), pattern(20, 79)):
            self.assertEqual(quality_gate(crop)[1]["reason"], "too_small")
        _, meta = quality_gate(pattern(), full_metrics=True)
        vol, ratio = meta["vol"], meta["hf_ratio"]
        self.assertTrue(quality_gate(pattern(), vol, ratio)[0])
        self.assertFalse(quality_gate(pattern(), np.nextafter(vol, np.inf), 0)[0])
        self.assertFalse(quality_gate(pattern(), 0, np.nextafter(ratio, 1))[0])

    def test_gray_bgr_bgra_and_views(self) -> None:
        gray = pattern()
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        for image in (gray, gray[:, :, None], bgr, bgra, gray[:, ::-1]):
            self.assertTrue(quality_gate(image)[0])
            np.testing.assert_array_equal(
                safe_gray(image), image if image.ndim == 2 else gray
            )
        bgra[:, :, 3] = 0
        self.assertEqual(quality_gate(bgra)[1]["reason"], "nonopaque_alpha")

    def test_invalid_images_and_safe_bypass(self) -> None:
        invalid = (
            None,
            [],
            np.empty((0, 80), np.uint8),
            np.zeros((20, 80, 2), np.uint8),
            np.zeros(80, np.uint8),
            np.zeros((1, 2, 3, 4), np.uint8),
            np.zeros((20, 80), np.uint16),
            np.full((20, 80), np.nan),
            np.full((20, 80), np.inf),
        )
        for image in invalid:
            for enabled in (True, False):
                self.assertFalse(quality_gate(image, enabled=enabled)[0])
        self.assertTrue(quality_gate(np.zeros((1, 1), np.uint8), enabled=False)[0])
        self.assertFalse(quality_gate(pattern(), max_pixels=100, enabled=False)[0])

    def test_constant_fft_and_and_logic(self) -> None:
        for value in (0, 127, 255):
            image = np.full((20, 80), value, np.uint8)
            self.assertAlmostEqual(fft_magnitude_ratio(image), 0)
            self.assertEqual(quality_gate(image, 0, 0)[1]["reason"], "no_texture")
        _, meta = quality_gate(pattern(), 1e20, 0, full_metrics=True)
        self.assertGreater(meta["hf_ratio"], 0.15)
        self.assertEqual(meta["reason"], "blurry_vol")
        _, fast = quality_gate(pattern(), 1e20, 0)
        self.assertIsNone(fast["hf_ratio"])

    def test_fft_matches_dc_included_reference(self) -> None:
        gray = pattern(21, 81)
        mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
        mask = np.ones(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (40, 10), int(0.2 * 21), 0, -1)
        expected = mag[mask.astype(bool)].sum() / (mag.sum() + 1e-8)
        self.assertAlmostEqual(fft_magnitude_ratio(gray), expected)

    def test_blur_and_unchanged_input(self) -> None:
        sharp = pattern(40, 160)
        before = sharp.copy()
        self.assertTrue(quality_gate(sharp)[0])
        blurry = cv2.GaussianBlur(sharp, (15, 15), 4)
        self.assertFalse(quality_gate(blurry)[0])
        np.testing.assert_array_equal(sharp, before)

    def test_configuration_and_post_gate_preprocessing(self) -> None:
        for kwargs in (
            {"vol_thresh": -1},
            {"vol_thresh": float("nan")},
            {"fft_thresh": 1.1},
            {"min_w": 0},
            {"min_h": 2.5},
        ):
            with self.assertRaises(ValueError):
                quality_gate(pattern(), **kwargs)
        output, _ = prepare_ocr(pattern(19, 79), night_trained=True)
        self.assertIsNone(output)
        image, _ = prepare_ocr(pattern(40, 160), night_trained=True)
        self.assertEqual(image.shape, (48, 160))
        self.assertTrue(set(np.unique(image)).issubset({0, 255}))
        corners = np.float32([[0, 0], [159, 0], [159, 39], [0, 39]])
        self.assertEqual(
            prepare_ocr(pattern(40, 160), corners=corners)[0].shape, (48, 160)
        )
        with self.assertRaises(ValueError):
            prepare_ocr(pattern(), corners=np.zeros((4, 2)))


if __name__ == "__main__":
    unittest.main()
```

## Standalone script: `benchmark_gate.py`

Run `python benchmark_gate.py crop1.png crop2.png --iterations 1000` on actual
raw crops, including accepted, low-VoL, and FFT-rejected examples. Timing includes
validation, grayscale conversion, metrics, allocation, and metadata; it excludes
file decoding, OCR, preprocessing, logging, and queue delays. It prints each
crop's real dimensions, acceptance/reason, p50/p95/p99, and empty timing-bracket
overhead. Percentiles are not overhead-subtracted; subtracting a median overhead
from tail percentiles would be misleading. Warm-up is excluded. `--full-metrics`
benchmarks the calibration path, which is not production short-circuit behavior.

```python
import argparse
import json
import platform
from time import perf_counter_ns

import cv2
import numpy as np
from quality_gate import quality_gate, safe_gray


def percentiles(samples: list[int]) -> dict[str, float]:
    values = np.percentile(np.asarray(samples) / 1_000_000, [50, 95, 99])
    return {f"p{p}_ms": float(value) for p, value in zip((50, 95, 99), values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--full-metrics", action="store_true")
    args = parser.parse_args()
    if args.iterations < 100 or args.warmup < 0 or args.threads < 1:
        parser.error("need iterations >=100, warmup >=0, threads >=1")
    cv2.setNumThreads(args.threads)
    overhead = []
    for _ in range(args.iterations):
        start = perf_counter_ns()
        end = perf_counter_ns()
        overhead.append(end - start)
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "numpy": np.__version__,
                "opencv": cv2.__version__,
                "opencv_threads": cv2.getNumThreads(),
                "iterations": args.iterations,
                "full_metrics": args.full_metrics,
                "clock_overhead": percentiles(overhead),
            }
        )
    )
    for index, path in enumerate(args.images):
        crop = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        safe_gray(crop)
        for _ in range(args.warmup):
            quality_gate(crop, full_metrics=args.full_metrics)
        durations = []
        for _ in range(args.iterations):
            start = perf_counter_ns()
            passed, meta = quality_gate(crop, full_metrics=args.full_metrics)
            end = perf_counter_ns()
            durations.append(end - start)
        print(
            json.dumps(
                {
                    "crop_index": index,
                    "shape": list(crop.shape),
                    "passed": passed,
                    "reason": meta["reason"],
                    **percentiles(durations),
                }
            )
        )


if __name__ == "__main__":
    main()
```

**The sub-1 ms budget is a target, not a guarantee.** FFT is approximately
$O(hw\log(hw))$ with multiple $O(hw)$ allocations. Large or awkward dimensions,
CPU thermal throttling, other inference workers, OS scheduling, and thread counts
change latency. Record CPU model, power mode, temperature, versions, and load;
repeat at sustained operating temperature alongside the real pipeline. Benchmark
all decision paths and camera size strata, not only cheap early rejections.
Do not resize before scoring merely to meet a budget. Limit concurrent crops and
profile allocations; test any cache/FFT implementation change for metric parity.

## Limitations, mitigations, and deployment checklist

| Failure mode | Mitigation without changing raw-score semantics |
| --- | --- |
| Uniform or low-contrast plate | Improve exposure; calibrate per domain; evaluate an alternative classifier separately |
| Noise, JPEG ringing, plate border | Include hard negatives; inspect FFT/VoL false positives; adjust crop margins consistently |
| Motion blur direction | Sample sharper frames; shorten exposure when feasible; a radial ratio can miss anisotropy |
| Tiny or oblique characters | Enforce raw size; seek a later/larger view; no upscaling can recreate missing strokes |
| Night IR halos or saturation | Adjust illumination/exposure; use post-gate OCR-compatible processing; inspect clipping |
| Perspective/yaw | Use measured corners after gating; never invent corners from an axis-aligned box |
| Dataset drift | Monitor aggregate reasons and sampled authorized audits; recalibrate on new disjoint groups |

Morphology before scoring, sometimes suggested for IR halos, would redefine VoL
and FFT and can manufacture/remove edges. This guide deliberately does **not** do
that. If a processed-image gate is experimentally introduced, give it a new metric
version, paired raw scores, independent calibration, and a fresh held-out test.
Neither a morphology filter nor the night pipeline recovers genuinely lost detail.

Before deployment: verify raw-coordinate cropping; run tests; collect representative
labels; freeze group-disjoint partitions; review feasibility and held-out metrics;
measure real CPU tails; verify the OCR preprocessing contract; validate optional
corner measurements; keep track-level retries bounded; disable sensitive per-crop
logging by default; document bypass usage and rollback. No production accuracy or
latency claims are established merely by copying this guide.

## Verified sources

Fetched and reviewed on 2026-10-07. These references support operations and
methodology, not the starting thresholds or a measured ANPR accuracy/latency claim.

1. Tesseract, input quality, noise, skew, and binarization:
   https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html
2. OpenCV, Laplacian definition and operator:
   https://docs.opencv.org/4.x/d5/db5/tutorial_laplace_operator.html
3. NumPy, DFT definition, DC, shifting, amplitude versus power, promotion:
   https://numpy.org/doc/stable/reference/routines.fft.html
4. NumPy, two-dimensional FFT interface:
   https://numpy.org/doc/stable/reference/generated/numpy.fft.fft2.html
5. OpenCV, CLAHE and contrast limiting:
   https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
6. OpenCV, bilateral filtering:
   https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html
7. OpenCV, adaptive Gaussian thresholding:
   https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
8. OpenCV, four-point perspective transforms:
   https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html
9. Scikit-learn, group-aware validation rationale (not a runtime dependency):
   https://scikit-learn.org/stable/modules/cross_validation.html

## Service integration

The live Hackathon pipeline calls `backend.utils.anpr_runtime.quality_gate`
after plate localization and before either local OCR or the selected cloud provider.
Set `ANPR_QUALITY_ENABLED`, `ANPR_VOL_THRESHOLD`, `ANPR_FFT_THRESHOLD`,
`ANPR_MIN_PLATE_WIDTH`, and `ANPR_MIN_PLATE_HEIGHT` in the backend environment;
the defaults match this guide. Every rejection includes its reason and the computed
scores in backend logs. `ANPR_QUALITY_ENABLED=false` bypasses quality thresholds
for debugging while still rejecting malformed/empty images. The threaded service
uses the bounded admission and per-track lifecycle from `anpr_reads.py`, so a
rejected crop can be retried on a later sharper frame without queuing duplicate
OCR for every frame. These runtime safeguards do not guarantee correct recognition.
