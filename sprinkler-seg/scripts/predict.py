import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Predict sprinkler state with YOLO11 segmentation")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights .pt")
    parser.add_argument("--source", type=str, required=True, help="Image/dir/video/webcam source")
    parser.add_argument("--save", action="store_true", help="Save visualized results")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    results = model.predict(source=args.source, task="segment", save=args.save)
    for r in results:
        print(r.names, r.boxes.cls if hasattr(r, "boxes") else None)


if __name__ == "__main__":
    main()
