from ultralytics import YOLO
import os

MODEL_PATH = "/Users/rekha/PyCharmMiscProject/runs/detect/train2/weights/best.pt"
DATA_YAML = "/Users/rekha/PyCharmMiscProject/dataset/data.yaml"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(DATA_YAML):
    raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")

model = YOLO(MODEL_PATH)

metrics = model.val(
    data=DATA_YAML,
    imgsz=1024,
    conf=0.1,
    iou=0.5,
    device="cpu"
)

precision = metrics.box.mp
recall = metrics.box.mr
f1_score = (2 * precision * recall) / (precision + recall + 1e-6)

print("\nYOLO MODEL EVALUATION RESULTS\n")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1_score:.4f}")
print(f"mAP@0.5:   {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print("\nEvaluation completed successfully")


import pandas as pd

y_true = ["apple", "apple", "banana", "orange", "orange"]
y_pred = ["apple", "banana", "banana", "orange", "apple"]

conf_matrix = pd.crosstab(
    pd.Series(y_true, name="Actual"),
    pd.Series(y_pred, name="Predicted")
)

print(conf_matrix)
