import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Validate YOLO11 segmentation model")
    parser.add_argument("--weights", type=str, required=False, help="Path to trained weights .pt; if omitted, validate current config model")
    parser.add_argument("--config", type=str, required=False, help="Optional training config to reuse data/hparams")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.weights:
        model = YOLO(args.weights)
        model.val(task="segment")
    else:
        model = YOLO()
        model.val(cfg=args.config, task="segment")


if __name__ == "__main__":
    main()
