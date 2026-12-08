# PCB defect inspection with YOLOv8

Automatic detection of six defect types on printed circuit boards (PCBs) using YOLOv8, with a Streamlit interface for
image analysis and for training on a user's own dataset.

Team project (2024–2025) by Fatima Ezzahra Errogui and Hamza Samih. The full write-up is in French in `docs/`.

## Defect classes

Missing_hole, Spur, Short, Mouse_bite, Open_circuit, Spurious_copper.

## Data and preparation

- About 800 annotated PCB images. Annotations were originally Pascal VOC XML, converted to YOLO `.txt` format.
- Scripts in `Code/Data_Prep/`:
  - `xml_to_txt.py`: XML to YOLO conversion
  - `resize.py`: resize to 640×640
  - `augment_images.py`: rotation, zoom, contrast and brightness, flips
  - `visualisation.py`: draw boxes to check annotations
- Split: 80% train, 10% validation, 10% test.
- The sample images are not included in this repository (`AI_Project_Data/` is excluded).

## Training

- Model: `yolov8n.pt`, 50 epochs, image size 640, batch size 16 (see `detect/train/args.yaml`).
- Training outputs are in `detect/train/`: loss and metric curves (`results.csv`, `results.png`), the confusion matrix,
  validation prediction images, and the weights in `weights/` (`best.pt`, `last.pt`).

## Results (validation set, from `detect/train/results.csv`)

| Metric | Best epoch (47) | Last epoch (50) |
|---|---|---|
| Precision | 0.803 | 0.797 |
| Recall | 0.697 | 0.701 |
| mAP@0.5 | 0.736 | 0.721 |
| mAP@0.5:0.95 | 0.362 | 0.366 |

These are the values the training run recorded. The written report gives different figures (85% precision, 75% recall,
82% mAP@0.5, 69% mAP@0.5:0.95). That discrepancy is unresolved, so the numbers above are the ones to rely on.

## Limitations

- Mouse_bite is often confused with Spurious_copper (see the confusion matrix).
- Some classes are under-represented.
- Metrics above are on the validation split, not on a held-out test set.

## Running the interface

```bash
pip install ultralytics streamlit opencv-python pillow numpy
```

1. In `Code/model_last_last.py`, change `model_path_inspection` to the path of `detect/train/weights/best.pt` in this
   repository. The current value is a Windows path from the original machine.
2. Run:
   ```bash
   streamlit run Code/model_last_last.py
   ```

The interface supports uploading an image for analysis, uploading a ZIP dataset for training, and downloading the
trained weights.

## Repository layout

```
Code/                  Streamlit app and data-preparation scripts
detect/train/          training run: args, metrics, plots, weights
docs/                  project report (French) and slides
Note.txt               setup note from the original project
```
