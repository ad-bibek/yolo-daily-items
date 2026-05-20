# YOLO Detection & Segmentation — Self Dataset Project

A complete YOLOv8 project covering **object detection** and **instance segmentation**
using a custom-built dataset. Includes data collection, annotation, training, evaluation,
and a Streamlit inference app.

---

## Project Structure

```
yolo_project/
├── dataset/
│   ├── images/
│   │   ├── train/        # ~70% of images
│   │   ├── val/          # ~20% of images
│   │   └── test/         # ~10% of images
│   └── labels/
│       ├── train/        # .txt label files
│       ├── val/
│       └── test/
├── scripts/
│   ├── 01_capture_frames.py      # Collect images from webcam/video
│   ├── 02_split_dataset.py       # Train/val/test split
│   ├── 03_train_detection.py     # YOLOv8 detection training
│   ├── 04_train_segmentation.py  # YOLOv8-seg training
│   ├── 05_evaluate.py            # mAP, precision, recall
│   └── 06_inference.py           # Run predictions
├── app/
│   └── streamlit_app.py          # Web app for inference
├── data_detection.yaml           # Detection dataset config
├── data_segmentation.yaml        # Segmentation dataset config
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Collect images
```bash
python scripts/01_capture_frames.py --source webcam --frames 500
```

### 3. Annotate
- **Detection**: Use [LabelImg](https://github.com/HumanSignal/labelImg) → YOLO format
- **Segmentation**: Use [Roboflow](https://roboflow.com) or [CVAT](https://cvat.org) → polygon masks

### 4. Split dataset
```bash
python scripts/02_split_dataset.py --images dataset/raw_images
```

### 5. Train
```bash
# Detection
python scripts/03_train_detection.py

# Segmentation
python scripts/04_train_segmentation.py
```

### 6. Evaluate
```bash
python scripts/05_evaluate.py --task detect
python scripts/05_evaluate.py --task segment
```

### 7. Run Streamlit app
```bash
streamlit run app/streamlit_app.py
```

---

## Label Formats

### Detection (bounding box)
Each `.txt` file: one line per object
```
<class_id> <x_center> <y_center> <width> <height>
```
All values normalized 0-1 relative to image size.

### Segmentation (polygon mask)
Each `.txt` file: one line per object
```
<class_id> <x1> <y1> <x2> <y2> ... <xN> <yN>
```
Polygon vertices, normalized 0-1.

---

## Models Used

| Task | Model | Input | Output |
|------|-------|-------|--------|
| Detection | `yolov8n.pt` | Image | Bounding boxes + class + confidence |
| Segmentation | `yolov8n-seg.pt` | Image | Bounding boxes + polygon masks |

Start with `yolov8n` (nano) for fast training; upgrade to `yolov8s` or `yolov8m` for accuracy.

---

## Metrics

| Metric | Description |
|--------|-------------|
| mAP50 | Mean Average Precision at IoU 0.50 |
| mAP50-95 | mAP averaged over IoU 0.50–0.95 |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| Mask mAP | Same as above but for predicted masks (seg only) |
