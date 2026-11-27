## Model Evaluation

The YOLO11n model was fine-tuned on a Roboflow
pothole detection dataset using Google Colab
with an NVIDIA Tesla T4 GPU.

### Evaluation Results

| Metric | Validation | Test |
|--------|------------|------|
| Precision | 66.1% | 63.3% |
| Recall | 54.9% | 57.7% |
| mAP@50 | 59.1% | 60.6% |
| mAP@50:95 | 24.4% | 23.7% |

The model was evaluated on a separate test set
containing 62 images and 279 annotated objects.

### Key Findings

- The model achieved 60.6% mAP@50 on the test set.
- Validation and test results were relatively consistent.
- The model can identify potholes but still misses some objects.
- Bounding-box localization requires further improvement.

### Future Improvements

- Expand the dataset with more road conditions.
- Experiment with larger YOLO architectures.
- Improve detection of small and irregular potholes.
- Optimize the model for real-time deployment.
