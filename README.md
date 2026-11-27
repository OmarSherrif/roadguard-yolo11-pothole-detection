# RoadGuard AI — Pothole Detection using YOLO11n

**Author:** Omar Sherif Fouad  
**Training:** NTI — Computer Vision & LLM Engineering  
**Task:** One-class object detection of road potholes

## Project overview

Train a pretrained Ultralytics **YOLO11n** detector on a public Roboflow pothole dataset and deploy the resulting checkpoint in a simple **Streamlit** app that predicts bounding boxes on uploaded photos.

## Dataset and attribution

- **Title:** Pothole detection YOLOv8 — version 1
- **Publisher:** GeraPotHole, Roboflow Universe
- **URL:** https://universe.roboflow.com/gerapothole/pothole-detection-yolov8/dataset/1
- **License:** CC BY 4.0 (see dataset's Roboflow license information)
- **Version:** 1; **1,434 images:** 1,251 train, 121 validation, 62 test.

The dataset name includes "YOLOv8", but the exported YOLO bounding-box label format is usable with Ultralytics YOLO11. Labels are not included in this repository; the Colab notebook downloads them from Roboflow.

## Architecture selection

YOLO11n was selected as a lightweight pretrained one-stage detector suitable for Colab T4 training and CPU-based web inference. Training uses transfer learning and a 640x640 image size.

## Evaluation

The Colab notebook evaluates **precision, recall, mAP@0.5, and mAP@0.5:0.95** on the validation and held-out test splits. Replace the lines below with YOUR measured test results after training (do not invent scores):

| Test metric | Your result |
|---|---|
| Precision | Run notebook |
| Recall | Run notebook |
| mAP50 | Run notebook |
| mAP50-95 | Run notebook |

**Limitations:** Test set contains only 62 images, so the resulting metrics have uncertainty. Performance may vary on roads, countries, lighting, camera angles and conditions not represented by this dataset.

## Run the notebook

1. Open `RoadGuard_YOLO11_NTI_Colab.ipynb` in Google Colab.
2. Set Runtime > Change runtime type > T4 GPU.
3. Run the cells from top to bottom.
4. Enter your Roboflow API key through the hidden prompt when asked. Do not publish your API key.
5. Train, validate and test the model.
6. Copy the saved weights `best.pt` into the `model/` folder of the GitHub repository.

## Run the app locally

```bash
python -m venv .venv
# Activate your virtual environment if you use one
pip install -r requirements.txt
streamlit run app.py
```

## Deployment on Streamlit Community Cloud

1. Create a public GitHub repository containing `app.py`, `requirements.txt`, `README.md`, the Colab notebook and `model/best.pt`.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create app > select repository > branch `main` > main file path `app.py`.
4. Select a supported Python version (3.11/3.12 are reasonable choices) and deploy.
5. Upload a test road image and confirm boxes appear.

The app uses CPU inference, so the first load may take longer than predictions in Colab's T4 environment.

## License and acknowledgments

- Dataset: GeraPotHole, Roboflow Universe, CC BY 4.0.
- Ultralytics YOLO: review its AGPL-3.0 / enterprise licensing terms for your intended use.
- This repository is an educational project, not a safety-certified road assessment system.
