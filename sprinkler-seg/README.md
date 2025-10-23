# Sprinkler Segmentation with YOLO11

This project trains a YOLO11 segmentation model to detect outdoor sprinkler heads and classify their state as `sprinkler_open` or `sprinkler_closed`.

## Quickstart

1. Create and activate a Python environment (Python 3.10+ recommended).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Prepare dataset in YOLO segmentation format:

```
sprinkler-seg/
  configs/
    data.yaml           # already points to datasets/sprinkler
  datasets/
    sprinkler/
      images/
        train/         # .jpg/.png frames
        val/
        test/
      labels/
        train/         # .txt masks as polygons (YOLO seg format)
        val/
        test/
```

- Each label file corresponds to an image file with the same stem.
- For segmentation, each line is: `class cx cy w h p1x p1y p2x p2y ...` where polygon points are normalized [0,1]. You can use [Roboflow](https://roboflow.com) or Ultralytics Label Studio to annotate.

3. Configure classes

By default, `configs/data.yaml` uses two classes: `sprinkler_open`, `sprinkler_closed`. Change `names` if needed.

4. Train

```bash
python scripts/train.py
```

For GPUs and different batch sizes, edit `configs/yolo11-seg.yaml`.

5. Inference

```bash
python scripts/predict.py --weights runs/train/y11n-seg-sprinkler/weights/best.pt --source /path/to/image_or_video --save
```

6. Export

```bash
python scripts/export.py --weights runs/train/y11n-seg-sprinkler/weights/best.pt --format onnx
```

## Tips
- Start with `yolo11n-seg.pt` then scale up (`s/m/l`) if underfitting.
- Ensure enough examples of both open/closed states and varied lighting/rain.
- For videos, extract frames every N ms and label a subset.
- If masks are hard to draw, you can switch to detection (boxes) by using `yolo11n.pt` and `task: detect` in `data.yaml`.
