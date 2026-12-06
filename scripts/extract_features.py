
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from audio.preprocessing import extract_features

PROCESSED_DIR = BASE_DIR / "data" / "processed"
FEATURES_DIR = BASE_DIR / "data" / "features"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    for split in ("train", "val", "test"):
        csv_path = PROCESSED_DIR / f"{split}.csv"

        if not csv_path.exists():
            print(f"ERROR: Missing {csv_path}")
            print("Run scripts/split_dataset.py first.")
            continue

        df = pd.read_csv(csv_path)
        features_list = []
        labels_list = []
        failures = []

        print(f"\nExtracting {split}: {len(df)} files")

        for row in tqdm(df.itertuples(index=False), total=len(df)):
            try:
                feature = extract_features(row.filepath, is_file=True)

                if feature.shape != (80, 130):
                    raise ValueError(f"Unexpected shape {feature.shape}")

                features_list.append(feature)
                labels_list.append(str(row.emotion))

            except Exception as exc:
                failures.append((row.filepath, str(exc)))

        if not features_list:
            raise RuntimeError(f"No features extracted for {split}.")

        X = np.stack(features_list).astype(np.float32)
        y = np.asarray(labels_list, dtype=str)

        np.save(FEATURES_DIR / f"X_{split}.npy", X)
        np.save(FEATURES_DIR / f"y_{split}.npy", y)

        print(f"Saved X_{split}.npy: {X.shape}")
        print(f"Saved y_{split}.npy: {y.shape}")
        print(f"Failed files: {len(failures)}")

        if failures:
            log_path = FEATURES_DIR / f"{split}_errors.txt"
            with log_path.open("w", encoding="utf-8") as file:
                for path, error in failures:
                    file.write(f"{path}\t{error}\n")
            print(f"Error details: {log_path}")


if __name__ == "__main__":
    main()
