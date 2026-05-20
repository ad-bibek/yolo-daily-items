"""
Script 06 — Run Inference (Detection + Segmentation)
======================================================
Runs your trained YOLO model on:
  - A single image
  - A folder of images
  - A video file
  - Live webcam feed

Detection draws bounding boxes.
Segmentation draws bounding boxes + colored polygon masks.

Usage:
    # Single image
    python scripts/06_inference.py --model runs/detect/detection_exp1/weights/best.pt \
                                   --source my_image.jpg

    # Folder of images
    python scripts/06_inference.py --model best.pt --source dataset/images/test/

    # Video
    python scripts/06_inference.py --model best.pt --source video.mp4 --save

    # Webcam (real-time)
    python scripts/06_inference.py --model best.pt --source webcam --task detect

    # Segmentation
    python scripts/06_inference.py --model runs/segment/seg_exp1/weights/best.pt \
                                   --source my_image.jpg --task segment
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# Colours for up to 20 classes (BGR)
CLASS_COLORS = [
    (86, 180, 233),  (230, 159, 0),   (0, 158, 115),   (213, 94, 0),
    (0, 114, 178),   (204, 121, 167), (240, 228, 66),   (0, 0, 0),
    (145, 30, 180),  (70, 240, 240),  (210, 245, 60),   (250, 190, 212),
    (0, 128, 128),   (220, 190, 255), (170, 110, 40),   (255, 250, 200),
    (128, 0, 0),     (170, 255, 195), (128, 128, 0),    (255, 215, 180),
]


def draw_detection(image: np.ndarray, results, conf_thresh: float = 0.25) -> np.ndarray:
    """Draw bounding boxes and labels for detection results."""
    for r in results:
        for box in r.boxes:
            conf = float(box.conf)
            if conf < conf_thresh:
                continue
            cls_id = int(box.cls)
            label = f"{r.names[cls_id]}  {conf:.2f}"
            color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(image, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def draw_segmentation(image: np.ndarray, results, conf_thresh: float = 0.25,
                       alpha: float = 0.45) -> np.ndarray:
    """Draw bounding boxes + semi-transparent polygon masks for segmentation results."""
    overlay = image.copy()

    for r in results:
        if r.masks is None:
            return draw_detection(image, results, conf_thresh)  # Fallback

        masks = r.masks.data.cpu().numpy()
        for i, mask in enumerate(masks):
            if i >= len(r.boxes):
                break
            conf = float(r.boxes[i].conf)
            if conf < conf_thresh:
                continue
            cls_id = int(r.boxes[i].cls)
            color   = CLASS_COLORS[cls_id % len(CLASS_COLORS)]

            # Resize mask to image dimensions
            h, w = image.shape[:2]
            mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_bool    = mask_resized > 0.5

            # Fill mask area on overlay
            overlay[mask_bool] = color

            # Draw contour
            contours, _ = cv2.findContours(
                mask_resized.astype(np.uint8),
                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(image, contours, -1, color, 2)

            # Bounding box label
            x1, y1, x2, y2 = map(int, r.boxes[i].xyxy[0].tolist())
            label = f"{r.names[cls_id]}  {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(image, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Blend mask overlay with original
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    return image


def infer_image(model: YOLO, image_path: str, task: str, conf: float,
                save: bool, output_dir: Path):
    """Run inference on a single image."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"[WARN] Cannot read: {image_path}")
        return

    results = model.predict(source=image_path, conf=conf, verbose=False)

    if task == "detect":
        out = draw_detection(image.copy(), results, conf)
    else:
        out = draw_segmentation(image.copy(), results, conf)

    cv2.imshow("YOLO Inference", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / Path(image_path).name
        cv2.imwrite(str(out_path), out)
        print(f"[INFO] Saved: {out_path}")


def infer_video_or_webcam(model: YOLO, source, task: str, conf: float,
                           save: bool, output_dir: Path):
    """Run inference on a video file or live webcam."""
    cap_src = 0 if str(source) == "webcam" else str(source)
    cap     = cv2.VideoCapture(cap_src)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_name = "output_inference.mp4" if cap_src == 0 else Path(source).stem + "_infer.mp4"
        writer = cv2.VideoWriter(
            str(output_dir / out_name),
            cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )

    frame_count = 0
    print("[INFO] Press 'q' to stop.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, conf=conf, verbose=False)

        if task == "detect":
            vis = draw_detection(frame.copy(), results, conf)
        else:
            vis = draw_segmentation(frame.copy(), results, conf)

        # FPS counter overlay
        frame_count += 1
        cv2.putText(vis, f"Frame {frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("YOLO Inference", vis)
        if writer:
            writer.write(vis)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[DONE] Processed {frame_count} frames.")


def main():
    parser = argparse.ArgumentParser(description="YOLO Inference")
    parser.add_argument("--model",  required=True,   help="Path to best.pt")
    parser.add_argument("--source", required=True,
                        help="Image/folder/video path, or 'webcam'")
    parser.add_argument("--task",   default="detect", choices=["detect", "segment"])
    parser.add_argument("--conf",   type=float, default=0.25)
    parser.add_argument("--save",   action="store_true", help="Save output images/video")
    parser.add_argument("--output", default="runs/inference", help="Output directory")
    args = parser.parse_args()

    model      = YOLO(args.model)
    output_dir = Path(args.output)
    source     = args.source

    # Determine source type
    if source == "webcam":
        infer_video_or_webcam(model, source, args.task, args.conf, args.save, output_dir)
    else:
        source_path = Path(source)
        if not source_path.exists():
            print(f"[ERROR] Source not found: {source}")
            return

        if source_path.is_dir():
            # Process all images in folder
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            images = [f for f in source_path.iterdir() if f.suffix.lower() in exts]
            print(f"[INFO] Found {len(images)} images in {source_path}")
            for img in images:
                infer_image(model, str(img), args.task, args.conf, args.save, output_dir)
        elif source_path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
            infer_video_or_webcam(model, source_path, args.task, args.conf, args.save, output_dir)
        else:
            infer_image(model, str(source_path), args.task, args.conf, args.save, output_dir)


if __name__ == "__main__":
    main()
