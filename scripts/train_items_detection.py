"""
Train Detection — Day-to-Day Items (Small Dataset Config)
==========================================================
Optimized for ~50-100 images per class with phone camera photos.
Uses heavy augmentation and conservative hyperparameters to avoid overfitting.

Run:
    python scripts/train_items_detection.py
"""

from ultralytics import YOLO

if __name__ == '__main__':
model = YOLO("yolov8s.pt")   # Small — good balance for RTX 5060

model.train(
    data="data_detection.yaml",
    epochs=100,               # More epochs since dataset is small
    batch=8,                  # Lower batch for small dataset — 9 classes
    imgsz=640,
    device="0",               # RTX 5060
    project="runs/detect",
    name="items_detect_v1",
    patience=30,              # Wait longer before early stopping

    # ── Heavy augmentation for small dataset ──────────────
    hsv_h=0.02,               # Hue shift (phone cameras vary)
    hsv_s=0.7,                # Saturation shift
    hsv_v=0.4,                # Value/brightness shift (indoor lighting varies a lot)
    degrees=15.0,             # Rotation — items can be at angles
    translate=0.1,
    scale=0.5,                # Scale variation — items at different distances
    shear=5.0,
    perspective=0.0005,
    flipud=0.0,               # Don't flip vertically (bottles upside down = unrealistic)
    fliplr=0.5,               # Horizontal flip is fine
    mosaic=1.0,               # Mosaic: combines 4 images — great for small datasets
    mixup=0.15,               # MixUp augmentation
    copy_paste=0.1,           # Copy-paste instances across images
    erasing=0.4,              # Random erasing (simulates partial occlusion)
    auto_augment="randaugment",

    # ── Optimizer ─────────────────────────────────────────
    optimizer="AdamW",
    lr0=0.0005,               # Lower LR for small dataset
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=5,
    cos_lr=True,              # Cosine LR schedule

    # ── Regularization ────────────────────────────────────
    dropout=0.0,
    label_smoothing=0.1,      # Helps with small datasets

    # ── Output ────────────────────────────────────────────
    save=True,
    save_period=20,
    plots=True,
    verbose=True,
    workers=0,
    cache=True,               # Cache images in RAM — speeds up training
)

print("\n✓ Detection training complete.")
print("  Best weights: runs/detect/items_detect_v1/weights/best.pt")
