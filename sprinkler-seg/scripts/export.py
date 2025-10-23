import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLO11 segmentation model")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights .pt")
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "torchscript", "engine", "openvino"], help="Export format")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    model.export(format=args.format)


if __name__ == "__main__":
    main()
