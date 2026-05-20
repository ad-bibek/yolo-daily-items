"""
Train Segmentation — Day-to-Day Items (Small Dataset Config)
"""
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8s-seg.pt")

    model.train(
        data="data_segmentation.yaml",
        task="segment",
        epochs=100,
        batch=8,
        imgsz=640,
        device="0",
        project="runs/segment",
        name="items_seg_v1",
        patience=30,
        workers=0,

        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        shear=5.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.15,
        erasing=0.4,

        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        cos_lr=True,
        label_smoothing=0.1,

        mask_ratio=4,
        overlap_mask=True,

        save=True,
        save_period=20,
        plots=True,
        verbose=True,
        cache=True,
    )

    print("\n✓ Segmentation training complete.")
    print("  Best weights: runs/segment/items_seg_v1/weights/best.pt")
