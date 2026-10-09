# scripts/extract_features.py
import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root directory to path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from audio.preprocessing import extract_features

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "features")

os.makedirs(FEATURES_DIR, exist_ok=True)

splits = ["train", "val", "test"]

for split in splits:
    csv_path = os.path.join(PROCESSED_DIR, f"{split}.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping {split}: File not found at {csv_path}")
        continue

    df = pd.read_csv(csv_path)
    X_list, y_list = [], []

    print(f"\nExtracting features for '{split}' set ({len(df)} samples)...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        try:
            feat = extract_features(row['filepath'], is_file=True)
            X_list.append(feat)
            y_list.append(row['emotion'])
        except Exception as e:
            continue

    X_arr = np.array(X_list)
    y_arr = np.array(y_list)

    np.save(os.path.join(FEATURES_DIR, f"X_{split}.npy"), X_arr)
    np.save(os.path.join(FEATURES_DIR, f"y_{split}.npy"), y_arr)

    print(f"Saved X_{split}.npy shape: {X_arr.shape} | y_{split}.npy shape: {y_arr.shape}")

print("\n✅ Part 8 Complete: All feature arrays saved in data/features/")