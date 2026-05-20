"""
Script 05 — Evaluate Trained Models
=====================================
Runs validation on the test set and prints metrics:
  - mAP50, mAP50-95
  - Precision, Recall
  - F1 Score
  - (Segmentation) Mask mAP

Also saves:
  - Confusion matrix
  - Precision-Recall curve
  - F1-Confidence curve

Usage:
    python scripts/05_evaluate.py --model runs/detect/detection_exp1/weights/best.pt --task detect
    python scripts/05_evaluate.py --model runs/segment/segmentation_exp1/weights/best.pt --task segment
"""

import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def evaluate_model(
    model_path: str,
    data_yaml: str,
    task: str = "detect",
    split: str = "test",
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    conf: float = 0.25,
    iou: float = 0.50,
    save_json: bool = True,
):
    """
    Run validation and print a full metrics summary.

    Args:
        model_path: Path to trained .pt weights.
        data_yaml:  Dataset YAML used during training.
        task:       'detect' or 'segment'.
        split:      Which split to evaluate: 'val' or 'test'.
        conf:       Confidence threshold for predictions.
        iou:        IoU threshold for NMS.
        save_json:  Whether to export metrics to JSON.
    """
    model = YOLO(model_path)

    print(f"\n{'='*55}")
    print(f"  Evaluating: {model_path}")
    print(f"  Task:  {task}  |  Split: {split}")
    print(f"  Conf:  {conf}  |  IoU:  {iou}")
    print(f"{'='*55}\n")

    metrics = model.val(
        data=data_yaml,
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        conf=conf,
        iou=iou,
        plots=True,
        save_json=False,
        verbose=True,
        task=task,
    )

    # Print summary table
    print(f"\n{'─'*55}")
    print(f"  {'Metric':<30} {'Value':>10}")
    print(f"{'─'*55}")

    if task == "detect":
        print(f"  {'mAP50 (box)':<30} {metrics.box.map50:>10.4f}")
        print(f"  {'mAP50-95 (box)':<30} {metrics.box.map:>10.4f}")
        print(f"  {'Precision (box)':<30} {metrics.box.mp:>10.4f}")
        print(f"  {'Recall (box)':<30} {metrics.box.mr:>10.4f}")

        summary = {
            "task": "detect",
            "mAP50":       metrics.box.map50,
            "mAP50_95":    metrics.box.map,
            "precision":   metrics.box.mp,
            "recall":      metrics.box.mr,
        }

    elif task == "segment":
        print(f"  {'mAP50 (box)':<30} {metrics.box.map50:>10.4f}")
        print(f"  {'mAP50-95 (box)':<30} {metrics.box.map:>10.4f}")
        print(f"  {'mAP50 (mask)':<30} {metrics.seg.map50:>10.4f}")
        print(f"  {'mAP50-95 (mask)':<30} {metrics.seg.map:>10.4f}")
        print(f"  {'Precision (mask)':<30} {metrics.seg.mp:>10.4f}")
        print(f"  {'Recall (mask)':<30} {metrics.seg.mr:>10.4f}")

        summary = {
            "task": "segment",
            "box_mAP50":     metrics.box.map50,
            "box_mAP50_95":  metrics.box.map,
            "mask_mAP50":    metrics.seg.map50,
            "mask_mAP50_95": metrics.seg.map,
            "precision":     metrics.seg.mp,
            "recall":        metrics.seg.mr,
        }

    print(f"{'─'*55}\n")

    if save_json:
        out_path = Path(model_path).parent / "eval_metrics.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[INFO] Metrics saved to: {out_path}")

    return metrics


def compare_models(det_path: str, seg_path: str,
                   det_yaml: str, seg_yaml: str):
    """Run evaluation on both models and print a side-by-side summary."""
    print("\n[INFO] Evaluating detection model...")
    det_metrics = evaluate_model(det_path, det_yaml, task="detect")

    print("\n[INFO] Evaluating segmentation model...")
    seg_metrics = evaluate_model(seg_path, seg_yaml, task="segment")

    print(f"\n{'='*55}")
    print(f"  Comparison Summary")
    print(f"{'='*55}")
    print(f"  {'Metric':<25} {'Detection':>12} {'Segmentation':>12}")
    print(f"  {'─'*25} {'─'*12} {'─'*12}")
    print(f"  {'Box mAP50':<25} {det_metrics.box.map50:>12.4f} {seg_metrics.box.map50:>12.4f}")
    print(f"  {'Box mAP50-95':<25} {det_metrics.box.map:>12.4f} {seg_metrics.box.map:>12.4f}")
    print(f"  {'Precision':<25} {det_metrics.box.mp:>12.4f} {seg_metrics.box.mp:>12.4f}")
    print(f"  {'Recall':<25} {det_metrics.box.mr:>12.4f} {seg_metrics.box.mr:>12.4f}")
    print(f"  {'Mask mAP50':<25} {'N/A':>12} {seg_metrics.seg.map50:>12.4f}")
    print(f"{'='*55}\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO model")
    parser.add_argument("--model",  required=True, help="Path to best.pt weights")
    parser.add_argument("--data",   default=None,
                        help="Data YAML (auto-detected from task if not given)")
    parser.add_argument("--task",   default="detect", choices=["detect", "segment"])
    parser.add_argument("--split",  default="test",   choices=["val", "test"])
    parser.add_argument("--conf",   type=float, default=0.25)
    parser.add_argument("--iou",    type=float, default=0.50)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    if args.data is None:
        args.data = "data_detection.yaml" if args.task == "detect" else "data_segmentation.yaml"

    evaluate_model(
        model_path=args.model,
        data_yaml=args.data,
        task=args.task,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )


if __name__ == "__main__":
    main()
