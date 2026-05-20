"""
Script 03 — Train YOLOv8 Detection Model
=========================================
Trains a YOLOv8 object detection model on your custom dataset.
Detection output: bounding boxes + class labels + confidence scores.

Model options (size vs speed tradeoff):
    yolov8n.pt  →  Nano    (fastest, lowest accuracy)
    yolov8s.pt  →  Small
    yolov8m.pt  →  Medium
    yolov8l.pt  →  Large
    yolov8x.pt  →  XLarge  (slowest, highest accuracy)

Usage:
    python scripts/03_train_detection.py
    python scripts/03_train_detection.py --model yolov8s.pt --epochs 100 --batch 16
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train_detection(
    model_name: str = "yolov8n.pt",
    data_yaml: str = "data_detection.yaml",
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",       # GPU id; use "cpu" if no GPU
    project: str = "runs/detect",
    name: str = "exp",
    resume: bool = False,
    patience: int = 20,       # Early stopping patience
):
    """
    Train a YOLOv8 detection model.

    Key training arguments:
        epochs:   Number of training epochs.
        batch:    Batch size. Reduce if GPU OOM.
        imgsz:    Input image size (square). 640 is standard.
        device:   '0' for GPU 0, 'cpu' for CPU, '0,1' for multi-GPU.
        patience: Stop training if no improvement for N epochs.
    """
    print(f"[INFO] Loading model: {model_name}")
    print(f"[INFO] Dataset config: {data_yaml}")
    print(f"[INFO] Epochs: {epochs}  |  Batch: {batch}  |  ImgSz: {imgsz}")
    print(f"[INFO] Device: {device}")
    print()

    model = YOLO(model_name)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        resume=resume,
        patience=patience,

        # Augmentation — adjust if dataset is small
        flipud=0.0,       # Vertical flip probability
        fliplr=0.5,       # Horizontal flip probability
        mosaic=1.0,       # Mosaic augmentation (4 images merged)
        mixup=0.1,        # MixUp augmentation
        copy_paste=0.1,   # Copy-paste augmentation

        # Optimizer
        optimizer="AdamW",
        lr0=0.001,        # Initial learning rate
        lrf=0.01,         # Final LR as fraction of lr0
        weight_decay=0.0005,
        warmup_epochs=3,

        # Logging
        save=True,
        save_period=10,   # Save checkpoint every N epochs
        plots=True,       # Save training plots
        verbose=True,
    )

    # Best weights are at: runs/detect/<name>/weights/best.pt
    best_weights = Path(project) / name / "weights" / "best.pt"
    print(f"\n[DONE] Training complete!")
    print(f"       Best weights: {best_weights}")
    print(f"       To evaluate:  python scripts/05_evaluate.py --model {best_weights} --task detect")
    print(f"       To infer:     python scripts/06_inference.py --model {best_weights} --source your_image.jpg")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Detection")
    parser.add_argument("--model",   default="yolov8n.pt",         help="Base model")
    parser.add_argument("--data",    default="data_detection.yaml", help="Data YAML")
    parser.add_argument("--epochs",  type=int, default=50)
    parser.add_argument("--batch",   type=int, default=16)
    parser.add_argument("--imgsz",   type=int, default=640)
    parser.add_argument("--device",  default="0",                   help="'0' or 'cpu'")
    parser.add_argument("--name",    default="detection_exp1")
    parser.add_argument("--resume",  action="store_true")
    args = parser.parse_args()

    train_detection(
        model_name=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        name=args.name,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
