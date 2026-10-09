# scripts/split_dataset.py
import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Project root directory setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METADATA_CSV = os.path.join(BASE_DIR, "data", "metadata", "all_metadata.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load metadata CSV
if not os.path.exists(METADATA_CSV):
    raise FileNotFoundError(f"Metadata file not found at {METADATA_CSV}. Please ensure all_metadata.csv exists.")

df = pd.read_csv(METADATA_CSV)
print(f"Loaded metadata with {len(df)} total audio samples across {df['speaker_id'].nunique()} unique speakers.")

# 2. First Split: Train+Val (80%) vs Test (20%) based on speaker groups
gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_val_idx, test_idx = next(gss_test.split(df, groups=df['speaker_id']))

train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

# 3. Second Split: Train (80% of Train+Val) vs Val (20% of Train+Val) based on speaker groups
gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df['speaker_id']))

train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

# 4. Save splits to data/processed/
train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)

# 5. Output Verification
print("\n--- Dataset Split Summary ---")
print(f"Train Set : {len(train_df)} samples ({train_df['speaker_id'].nunique()} speakers)")
print(f"Val Set   : {len(val_df)} samples ({val_df['speaker_id'].nunique()} speakers)")
print(f"Test Set  : {len(test_df)} samples ({test_df['speaker_id'].nunique()} speakers)")

# Verify speaker independence
train_speakers = set(train_df['speaker_id'])
val_speakers = set(val_df['speaker_id'])
test_speakers = set(test_df['speaker_id'])

assert len(train_speakers.intersection(test_speakers)) == 0, "Leakage detected between Train and Test!"
assert len(train_speakers.intersection(val_speakers)) == 0, "Leakage detected between Train and Val!"
print("\n✅ Verification Successful: Zero speaker overlap between splits!")