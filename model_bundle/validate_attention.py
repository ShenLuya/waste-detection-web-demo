"""Load the delivered SPPF-CBAM model and run a CPU prediction check."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
import ultralytics
from ultralytics import YOLO

# The checkpoint stores these classes under their original module name.
from train_cbam import CBAM, CBAMSPPF

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "best.pt"
NAMES = ("BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC")


def load_model(version: str = "cbam") -> YOLO:
    if version != "cbam":
        raise ValueError("This UI bundle contains the delivered CBAM checkpoint.")
    if ultralytics.__version__ != "8.4.215":
        raise RuntimeError("Install ultralytics==8.4.215")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    model = YOLO(str(WEIGHTS), task="detect")
    blocks = [module for module in model.model.modules() if isinstance(module, CBAM)]
    if len(blocks) != 1 or not isinstance(model.model.model[9], CBAMSPPF):
        raise ValueError("Expected the single SPPF-CBAM checkpoint")
    if tuple(model.names[i] for i in range(len(model.names))) != NAMES:
        raise ValueError("Unexpected class mapping")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", default=HERE / "sample.jpg")
    parser.add_argument("--output", type=Path, default=HERE / "ui_preview.png")
    args = parser.parse_args()
    model = load_model()
    result = model.predict(str(args.image), imgsz=416, conf=0.25, iou=0.7, device="cpu",
                           save=False, verbose=False)[0]
    Image.fromarray(result.plot()[..., ::-1]).save(args.output)
    print(f"CPU prediction OK | boxes={len(result.boxes)} | preview={args.output}")


if __name__ == "__main__":
    main()
