
import sys
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from prediction.distress_text_detector import detect_distress

# Load manually labelled test data
input_file = (
    PROJECT_ROOT / "data" / "transcriptions"
    / "manual_distress_test.csv"
)

df = pd.read_csv(input_file)

# Run detector
df["predicted_label"] = df["text"].apply(
    lambda text: int(detect_distress(text)["distress_detected"])
)
# Display incorrect predictions
errors = df[df["expected_label"] != df["predicted_label"]]

print("\nINCORRECT PREDICTIONS:")
print(errors[["text", "expected_label", "predicted_label"]])

# Calculate evaluation metrics
y_true = df["expected_label"]
y_pred = df["predicted_label"]

print("\nMANUAL DISTRESS DETECTOR EVALUATION")
print("-----------------------------------")
print("Total test sentences:", len(df))
print("Correct predictions:", (y_true == y_pred).sum())

print("\nAccuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred, zero_division=0))
print("Recall:", recall_score(y_true, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_true, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, zero_division=0))

# Save results
output_file = (
    PROJECT_ROOT / "data" / "transcriptions"
    / "manual_distress_evaluation_results.csv"
)

df.to_csv(output_file, index=False)

print("\nResults saved to:", output_file)
