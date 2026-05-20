"""
Script 01 — Capture Frames for Dataset Collection
===================================================
Captures images from a webcam or video file and saves them to a raw_images/
folder. Use these images as input to your annotation tool.

Usage:
    python scripts/01_capture_frames.py --source webcam --frames 300
    python scripts/01_capture_frames.py --source path/to/video.mp4 --interval 10
"""

import cv2
import os
import argparse
import time
from pathlib import Path


def capture_from_webcam(output_dir: Path, total_frames: int, interval_ms: int = 500):
    """Capture frames from webcam with keyboard control."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check if it is connected.")

    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    last_capture = 0

    print(f"[INFO] Webcam open. Press SPACE to capture, 'q' to quit.")
    print(f"[INFO] Auto-capture every {interval_ms}ms is OFF. Press SPACE manually.")
    print(f"[INFO] Saving to: {output_dir}")

    while count < total_frames:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame.")
            break

        # Show live preview with counter
        preview = frame.copy()
        cv2.putText(preview, f"Captured: {count}/{total_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(preview, "SPACE=capture  q=quit  a=auto-capture", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        cv2.imshow("Capture Frames", preview)

        key = cv2.waitKey(1) & 0xFF
        now = time.time() * 1000

        if key == ord('q'):
            print("[INFO] Quit by user.")
            break
        elif key == ord(' '):
            fname = output_dir / f"frame_{count:05d}.jpg"
            cv2.imwrite(str(fname), frame)
            count += 1
            print(f"  Saved {fname.name}  ({count}/{total_frames})")
        elif key == ord('a'):
            # Toggle auto-capture
            if now - last_capture > interval_ms:
                fname = output_dir / f"frame_{count:05d}.jpg"
                cv2.imwrite(str(fname), frame)
                count += 1
                last_capture = now
                print(f"  Auto-saved {fname.name}  ({count}/{total_frames})")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Captured {count} frames → {output_dir}")


def capture_from_video(video_path: str, output_dir: Path, every_n_frames: int = 10):
    """Extract every Nth frame from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] Video: {total_video_frames} frames @ {fps:.1f} FPS")
    print(f"[INFO] Extracting every {every_n_frames} frames → {output_dir}")

    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % every_n_frames == 0:
            fname = output_dir / f"frame_{saved:05d}.jpg"
            cv2.imwrite(str(fname), frame)
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"[DONE] Extracted {saved} frames from {total_video_frames} total frames.")


def main():
    parser = argparse.ArgumentParser(description="Capture frames for YOLO dataset")
    parser.add_argument("--source", default="webcam",
                        help="'webcam' or path to a video file")
    parser.add_argument("--output", default="dataset/raw_images",
                        help="Output directory for captured frames")
    parser.add_argument("--frames", type=int, default=300,
                        help="Number of frames to capture (webcam mode)")
    parser.add_argument("--interval", type=int, default=10,
                        help="Extract every N frames (video mode)")
    args = parser.parse_args()

    output_dir = Path(args.output)

    if args.source == "webcam":
        capture_from_webcam(output_dir, args.frames)
    else:
        capture_from_video(args.source, output_dir, args.interval)


if __name__ == "__main__":
    main()
