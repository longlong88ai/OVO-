"""Run YOLO instance segmentation on sampled Replica office2 RGB frames."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO, __version__


WORKSPACE = Path(__file__).resolve().parent.parent
REPLICA = WORKSPACE / "external/OVO/data/input/Datasets/Replica/office2/results"
FURNITURE = {"chair", "couch", "dining table"}


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Couldn't write {path}")


def write_preview(path, examples):
    width, height = 520, 295
    sheet = Image.new("RGB", (2 * width, ((len(examples) + 1) // 2) * (height + 32)), "#171c25")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for index, (image_path, caption) in enumerate(examples):
        x = index % 2 * width
        y = index // 2 * (height + 32)
        with Image.open(image_path) as image:
            sheet.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 9, y + height + 7), caption, fill="white", font=font)
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=REPLICA)
    parser.add_argument("--weights", type=Path, default=WORKSPACE / "models/yolo11n-seg.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    if not args.weights.is_file():
        parser.error(f"Missing weights: {args.weights}")
    frames = sorted(args.images.glob("frame[0-9]*.jpg"))[::args.stride]
    if not frames:
        parser.error(f"No RGB frames in {args.images}")
    args.output.mkdir(parents=True, exist_ok=False)
    overlays = args.output / "overlays"
    masks = args.output / "masks"
    overlays.mkdir()
    masks.mkdir()

    model = YOLO(str(args.weights))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    counts = Counter()
    frame_records = []
    candidates = []
    start = time.perf_counter()
    for result in model.predict(
        source=[str(frame) for frame in frames], stream=True, batch=8,
        device=device, imgsz=960, conf=args.confidence, retina_masks=True,
        verbose=False,
    ):
        frame = Path(result.path)
        overlay = overlays / f"{frame.stem}.jpg"
        write_image(overlay, result.plot(labels=True, conf=True))
        instances = []
        if result.masks is not None:
            mask_array = result.masks.data.detach().cpu().numpy()
            boxes = result.boxes.data.detach().cpu().numpy()
            if mask_array.shape[1:] != result.orig_shape or len(mask_array) != len(boxes):
                raise ValueError(f"Mask alignment mismatch for {frame}")
            mask_folder = masks / frame.stem
            mask_folder.mkdir()
            for index, (mask, box) in enumerate(zip(mask_array, boxes)):
                category_id = int(box[5])
                category = result.names[category_id]
                mask_path = mask_folder / f"{index:03d}_{category.replace(' ', '_')}.png"
                binary_mask = mask > 0.5
                write_image(mask_path, binary_mask.astype(np.uint8) * 255)
                instances.append({
                    "instance_in_frame": index,
                    "class_id": category_id,
                    "class": category,
                    "confidence": float(box[4]),
                    "bbox_xyxy_pixels": box[:4].tolist(),
                    "mask_pixels": int(np.count_nonzero(binary_mask)),
                    "mask": str(mask_path.relative_to(args.output)),
                })
                counts[category] += 1
        frame_id = int(frame.stem.removeprefix("frame"))
        frame_records.append({
            "frame_id": frame_id, "image": str(frame.resolve()),
            "height": result.orig_shape[0], "width": result.orig_shape[1],
            "overlay": str(overlay.relative_to(args.output)), "instances": instances,
        })
        furniture = [item for item in instances if item["class"] in FURNITURE]
        if furniture:
            candidates.append((frame_id, overlay, furniture))

    examples = []
    # Select the strongest furniture examples across the sampled trajectory.
    if candidates:
        first, last = frame_records[0]["frame_id"], frame_records[-1]["frame_id"]
        for part in np.array_split(np.arange(first, last + 1), 6):
            if not len(part):
                continue
            eligible = [row for row in candidates if part[0] <= row[0] <= part[-1]]
            if eligible:
                number, overlay, furniture = max(
                    eligible, key=lambda row: sum(item["confidence"] for item in row[2])
                )
                classes = ", ".join(sorted({item["class"] for item in furniture}))
                examples.append((overlay, f"Frame {number:06d}   |   {classes}"))
        write_preview(args.output / "preview.jpg", examples)

    summary = {
        "model": args.weights.name, "ultralytics_version": __version__,
        "device": device, "image_size_argument": 960, "stride": args.stride,
        "confidence_threshold": args.confidence, "frames_processed": len(frame_records),
        "frames_with_instances": sum(bool(row["instances"]) for row in frame_records),
        "frames_with_furniture": len(candidates), "instances_per_class": dict(counts.most_common()),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "preview_frames": [path.stem for path, _ in examples],
    }
    for filename, data in (("instances.json", frame_records), ("summary.json", summary)):
        (args.output / filename).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
