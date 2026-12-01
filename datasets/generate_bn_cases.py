from pathlib import Path

import pandas as pd

from automatic_reasoning_simple import run_evaluation, load_bn
from config.settings import *


# ============================================================
# Environment settings
# ============================================================

DATASET_DIR = Path("datasets") / BENCHMARK
CSV_DIR = DATASET_DIR / "csv"
CSV_FILES = sorted(CSV_DIR.glob(f"{BENCHMARK}.*.csv"))

if not CSV_FILES:
    raise FileNotFoundError(f"No CSV files found in {CSV_DIR}")


# ============================================================
# Load and combine benchmark CSV files
# ============================================================

dfs = []

for csv_file in CSV_FILES:
    df_i = pd.read_csv(csv_file, dtype=str)
    dfs.append(df_i)

df = pd.concat(dfs, ignore_index=True)

print(f"BENCHMARK = {BENCHMARK!r}")
print(f"Number of CSVs: {len(CSV_FILES)}")
print(f"Combined raw shape: {df.shape}")


# ============================================================
# Apply configured state mappings
# ============================================================

for node_name, mapping in STATE_MAPPING.items():
    if node_name not in df.columns:
        raise ValueError(
            f"Mapped node {node_name!r} not found in raw CSVs"
        )

    df[node_name] = df[node_name].replace(mapping)


# ============================================================
# Select target and evidence columns
# ============================================================

df = df[sorted(EVIDENCE_NODES) + [TARGET_NODE]].copy()

df[TARGET_NODE] = df[TARGET_NODE].astype(str)

df = df.rename(columns={TARGET_NODE: "Ground Truth"})


# ============================================================
# Remove duplicate scenarios and assign scenario IDs
# ============================================================

df = df.drop_duplicates().reset_index(drop=True)

df.insert(0, "Scenario #", range(1, len(df) + 1))

df.to_csv(GENERATION_CSV, index=False)

print(f"Number of unique scenarios: {len(df)}")


# ============================================================
# Load and evaluate the ground-truth BN
# ============================================================

bn_json = load_bn(GROUND_TRUTH_BN_FILE)

failures, successes, accuracy, results = run_evaluation(
    bn_json,
    GENERATION_CSV
)


# ============================================================
# Retain only successfully inferred scenarios
# ============================================================

success_ids = successes["Scenario"]

df = df[df["Scenario #"].isin(success_ids)].copy()

df = df.reset_index(drop=True)

df["Scenario #"] = range(1, len(df) + 1)

if df.empty:
    raise ValueError("No successful generation scenarios found.")

df.to_csv(GENERATION_CSV, index=False)


# ============================================================
# Summary
# ============================================================

print("\nGeneration scenario summary:")
print(f"Original cases : {len(results)}")
print(f"Success cases  : {len(successes)}")
print(f"Failure cases  : {len(failures)}")
print(f"Kept           : {len(df)}")

print("\nGround Truth distribution:")
print(df["Ground Truth"].value_counts())

print(f"\nSaved: {GENERATION_CSV}")
