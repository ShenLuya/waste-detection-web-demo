"""YOLOv8s + CBAM after SPPF. Run from the team's existing Python environment.

Check only: python train_cbam.py
One-epoch trial on 2% of training images: python -u train_cbam.py --smoke
GPU training: python -u train_cbam.py --train
Keep this file alongside checkpoints when loading them in another project.
CBAM reference: https://arxiv.org/abs/1807.06521
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import torch
from torch import nn
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import SPPF
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import init_seeds

ROOT = Path(__file__).resolve().parent
BASELINE_ARGS = ROOT / "runs2/optimizer_lr_compare_img416/SGD_lr00010/args.yaml"
NAMES = ["BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC"]


class CBAM(nn.Module):
    """Channel attention followed by spatial attention; preserves input shape."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, max(1, channels // reduction), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, channels // reduction), channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each image generates its own channel weights, using a shared MLP.
        avg = x.mean((2, 3), keepdim=True)
        maximum = x.amax((2, 3), keepdim=True)
        x = x * torch.sigmoid(self.mlp(avg) + self.mlp(maximum))
        # Each image then generates its own spatial weights.
        pooled = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), dim=1)
        return x * torch.sigmoid(self.spatial(pooled))


class CBAMSPPF(SPPF):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cbam(super().forward(x))


def build_model(cfg: dict, names: dict, weights: nn.Module) -> DetectionModel:
    """Keep original layer numbers and parameter names, then use the standard loader."""
    model = DetectionModel(deepcopy(cfg), nc=len(names), ch=3, verbose=False)
    if len(model.model) != 23 or type(model.model[9]) is not SPPF:
        raise ValueError("Expected standard YOLOv8s with SPPF at layer 9")
    block = model.model[9]
    block.__class__ = CBAMSPPF
    block.cbam = CBAM(block.cv2.conv.out_channels)
    block.type = "SPPF + CBAM"
    block.np = sum(p.numel() for p in block.parameters())
    model.names = names  # Same class-name initialization as the baseline trainer.
    model.yaml["cbam_after_sppf"] = True
    model.load(weights)
    source, target = weights.float().state_dict(), model.state_dict()
    matched = 0
    for key, value in source.items():
        if key in target and value.shape == target[key].shape:
            if not torch.equal(value.cpu(), target[key].detach().float().cpu()):
                raise RuntimeError(f"Pretrained weight did not transfer: {key}")
            matched += 1
        elif not key.startswith("model.22."):
            raise RuntimeError(f"Unexpected non-head weight mismatch: {key}")
    print(f"Pretrained tensors verified: {matched}; CBAM parameters: "
          f"{sum(p.numel() for p in block.cbam.parameters())}")
    return model


class CBAMTrainer(DetectionTrainer):
    """Use Ultralytics' existing loss, optimizer, data loading and training loop."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("Initialize from the original yolov8s.pt")
        return build_model(cfg, self.data["names"], weights)


def training_options() -> dict:
    if ultralytics.__version__ != "8.4.215":
        raise RuntimeError("Use the baseline's Ultralytics 8.4.215 environment")
    baseline = yaml.safe_load(BASELINE_ARGS.read_text(encoding="utf-8-sig"))
    expected = dict(imgsz=416, batch=16, optimizer="SGD", lr0=0.001,
                    freeze=0, seed=42, epochs=100, patience=15)
    if any(baseline.get(k) != v for k, v in expected.items()):
        raise ValueError("The selected args.yaml does not match A0")
    # Reuse A0's actual data config; output/data.yaml still contains a stale path.
    data = Path(baseline["data"])
    if not data.is_absolute():
        data = ROOT / data
    config = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    names = config["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    if names != NAMES or config.get("nc") != 6:
        raise ValueError("Dataset class IDs differ from A0")
    data_root = Path(config.get("path", "."))
    if not data_root.is_absolute():
        data_root = data.parent / data_root
    if data_root.resolve() != (ROOT / "output").resolve():
        raise ValueError("A0 data config must point to this project's output directory")
    for split, count in (("train", 7944), ("val", 1757), ("test", 763)):
        folder = data_root / config[split]
        if folder.resolve() != (ROOT / "output/images" / split).resolve():
            raise ValueError(f"Unexpected {split} data path")
        if sum(p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
               for p in folder.iterdir()) != count:
            raise ValueError(f"Unexpected {split} image count")
    excluded = {"save_dir", "model", "data", "project", "name", "device", "resume", "cfg"}
    options = {k: v for k, v in baseline.items() if k not in excluded}
    weights = ROOT / "yolov8s.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    options.update(model=str(weights), data=str(data), device="0", resume=False,
                   project=str(ROOT / "runs_attention/cbam"), name="cbam_seed42", exist_ok=False)
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Start formal GPU training")
    mode.add_argument("--smoke", action="store_true", help="Trial: 1 epoch, 2 percent of training images")
    args = parser.parse_args()
    options = training_options()
    if args.train or args.smoke:
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU available; training was not started")
        if args.smoke:
            options.update(epochs=1, fraction=0.02, plots=False, name="smoke_check")
            print("TRIAL ONLY: 2% of train images; full validation split; no test evaluation. "
                  "This checks the training pipeline, not model accuracy. "
                  "Formal training starts again from yolov8s.pt.")
        if (Path(options["project"]) / options["name"]).exists():
            raise FileExistsError("CBAM experiment already exists; refusing to overwrite it")
        CBAMTrainer(overrides=options).train()
    else:
        # No dataset training, optimizer steps or extra report files.
        torch.set_num_threads(1)
        source = YOLO(options["model"], task="detect").model.cpu().float()
        init_seeds(options["seed"], deterministic=True)
        model = build_model(source.yaml, dict(enumerate(NAMES)), source).eval()
        with torch.no_grad():
            prediction = model(torch.zeros(1, 3, 416, 416))[0]
        assert prediction.shape == (1, 10, 3549) and torch.isfinite(prediction).all()
        print("CHECK PASSED: CBAM, pretrained loading, data paths and 416 forward. No training started.")


if __name__ == "__main__":
    # Import under a stable name so saved checkpoints refer to train_cbam.CBAM,
    # not __main__.CBAM. No separate model file is needed.
    from train_cbam import main as run
    run()
