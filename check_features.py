
import numpy as np
from pathlib import Path

folder = Path("data/features")

for split in ["train", "val", "test"]:
    X = np.load(folder / f"X_{split}.npy", mmap_mode="r")
    y = np.load(folder / f"y_{split}.npy", allow_pickle=False)

    print(f"\n{split.upper()}")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Emotions:", np.unique(y).tolist())
