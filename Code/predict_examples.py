"""Run the trained YOLOv8 model on a folder of PCB images.

Saves annotated copies (bounding boxes with class and confidence) and a CSV of every detection.

Usage:
    python Code/predict_examples.py --source path/to/pcb_images
    python Code/predict_examples.py --source path/to/pcb_images --conf 0.4 --out results/predictions
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "detect" / "train" / "weights" / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="path to best.pt")
    parser.add_argument("--source", required=True, help="folder or image file to analyse")
    parser.add_argument("--out", default="results/predictions", help="output folder")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to show a box")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source, conf=args.conf, save=True,
        project=str(out_dir), name="annotated", exist_ok=True, verbose=False,
    )

    csv_path = out_dir / "detections.csv"
    count = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "defect_class", "confidence", "x1", "y1", "x2", "y2"])
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0])
                writer.writerow([
                    Path(r.path).name, r.names[int(box.cls)], round(float(box.conf), 3), x1, y1, x2, y2,
                ])
                count += 1

    print(f"Processed {len(results)} images, {count} detections above confidence {args.conf}.")
    print(f"Annotated images: {out_dir / 'annotated'}")
    print(f"Detections CSV:   {csv_path}")


if __name__ == "__main__":
    main()
