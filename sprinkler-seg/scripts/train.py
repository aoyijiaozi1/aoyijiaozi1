import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO11 segmentation for sprinkler states")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "yolo11-seg.yaml"), help="Training YAML config path")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO()
    results = model.train(cfg=args.config)  # config contains model, data, and hparams
    print(results)


if __name__ == "__main__":
    main()
