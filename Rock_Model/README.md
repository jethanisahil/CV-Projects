# Rock Detection with YOLOv11

This repository contains a full, reproducible training run for a YOLOv11-based rock detector, including the training notebook, run artifacts, metrics, and final weights.

## Contents
- `rock.ipynb`: Google Colab-style training notebook
- `Rock Detection using YOLOv11.docx`: Project notes and documentation
- `content/runs/detect/rock_model/`: Training run artifacts and metrics
- `content/runs/detect/rock_model/weights/best.pt`: Best checkpoint
- `content/runs/detect/rock_model/weights/last.pt`: Last checkpoint

## Project Developer
- Name: Sahil Jethani
- Role: Computer Vision / Machine Learning 
- Email: [sahiljethani7@gmail.com](mailto:sahiljethani7@gmail.com)  
- WhatsApp: [Chat on WhatsApp](https://wa.me/923365094682)

## API Key Configuration
> **Important:** Do **not** include your API key in the code. Use environment variables instead.

1. Create an environment variable called `ROBOFLOW_API_KEY` and set it with your personal API key:

- Windows CMD / PowerShell:
```powershell
setx ROBOFLOW_API_KEY "YOUR_API_KEY_HERE"
```

* Mac / Linux terminal:

```bash
export ROBOFLOW_API_KEY="YOUR_API_KEY_HERE"
```

2. In your code (`rock.ipynb` or Python scripts), use:

```python
import os
from roboflow import Roboflow

api_key = os.getenv("ROBOFLOW_API_KEY")
rf = Roboflow(api_key=api_key)
```

This ensures your API key is **secure** and never uploaded to GitHub.

---

## Training Summary

Source: `content/runs/detect/rock_model/args.yaml`

* Model: `yolo11n.pt` (YOLOv11 nano)
* Dataset: Local `Rock_DataSet/` (YOLOv11 format)
* Epochs: 20
* Image size: 640
* Batch size: 16
* Optimizer: auto
* LR (`lr0`/`lrf`): 0.01 / 0.01
* Weight decay: 0.0005
* Warmup epochs: 3
* Seed: 0

## Evaluation Metrics (Final Epoch)

Source: `content/runs/detect/rock_model/results.csv` (epoch 20)

| Metric        | Value   |
| ------------- | ------- |
| Precision (B) | 0.99545 |
| Recall (B)    | 0.99476 |
| mAP50 (B)     | 0.99473 |
| mAP50-95 (B)  | 0.82867 |

## Artifacts

Located in `content/runs/detect/rock_model/`:

* `results.csv`: Per-epoch metrics
* `results.png`: Training curves summary
* `confusion_matrix.png`: Confusion matrix
* `confusion_matrix_normalized.png`: Normalized confusion matrix
* `BoxP_curve.png`, `BoxR_curve.png`, `BoxPR_curve.png`, `BoxF1_curve.png`
* `train_batch*.jpg`, `val_batch*_labels.jpg`, `val_batch*_pred.jpg`: Sample batches
* `args.yaml`: Full training configuration

## How to Run (Colab)

1. Upload `Rock_DataSet/` to Colab (so it lives at `/content/Rock_DataSet`).
2. Open `rock.ipynb` in Google Colab.
3. Run cells in order to train and export artifacts.
4. The notebook zips the run folder for download.

## Inference (Ultralytics)

If you have `ultralytics` installed locally, you can run inference with:

```bash
yolo predict model=content/runs/detect/rock_model/weights/best.pt source=path/to/images
```


