"""
Illegal Billboard Detection — YOLOv8
-------------------------------------
Local (VS Code) version of the original Google Colab project.

This replaces the Colab-only calls (drive.mount, files.upload) with normal
command-line arguments so the script can run on any machine with Python.

Usage examples
--------------
Detect on a single image and view the result:
    python src/detect.py --source sample_images/billboard1.jpg --show

Detect on a whole folder of images:
    python src/detect.py --source sample_images/

Detect on a video file:
    python src/detect.py --source path/to/video.mp4

Detect using your webcam (press 'q' to quit the preview window):
    python src/detect.py --source 0 --show
"""

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

# --------------------------------------------------------------------------
# Project paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_model(model_path: Path) -> YOLO:
    """Load the custom-trained YOLOv8 billboard-detection model."""
    if not model_path.exists():
        sys.exit(
            f"❌ Model file not found at: {model_path}\n"
            f"   Make sure 'best.pt' is inside the 'models' folder."
        )
    print(f"📦 Loading model from {model_path} ...")
    try:
        model = YOLO(str(model_path))
    except Exception as e:
        sys.exit(f"❌ Error loading model: {e}")
    print("✅ Model loaded successfully!")
    return model


def run_detection(model: YOLO, source, conf: float, save: bool, show: bool):
    """Run YOLOv8 prediction on an image / folder / video / webcam source."""
    print(f"🔍 Running detection on: {source}  (conf={conf})")
    results = model.predict(
        source=source,
        conf=conf,
        save=save,
        show=show,
        project=str(DEFAULT_OUTPUT_DIR),
        name="predict",
        exist_ok=True,
    )

    total_detections = 0
    for r in results:
        n = len(r.boxes) if r.boxes is not None else 0
        total_detections += n
        print(f"   ➜ {n} illegal billboard(s) detected")

    if save:
        print(f"✅ Annotated results saved to: {DEFAULT_OUTPUT_DIR / 'predict'}")

    print(f"🏁 Done. Total detections: {total_detections}")
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Illegal Billboard Detection using a custom YOLOv8 model."
    )
    parser.add_argument(
        "--source", "-s", required=True,
        help="Path to an image, a folder of images, a video file, "
             "or '0' to use your webcam.",
    )
    parser.add_argument(
        "--model", "-m", default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained .pt model (default: models/best.pt)",
    )
    parser.add_argument(
        "--conf", "-c", type=float, default=0.25,
        help="Confidence threshold for detections (default: 0.25)",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Do not save annotated output images/videos to disk.",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Open a window showing the annotated result live.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(Path(args.model))

    # Allow "0" to mean webcam, matching common YOLO/OpenCV convention
    source = 0 if args.source == "0" else args.source

    run_detection(
        model=model,
        source=source,
        conf=args.conf,
        save=not args.no_save,
        show=args.show,
    )


if __name__ == "__main__":
    main()
