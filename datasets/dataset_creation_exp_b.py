import pandas as pd
import random
import json
import math
from pathlib import Path
from math import comb

from automatic_reasoning_simple import run_evaluation, load_bn
from config.settings import *


# ============================================================
# Environment Settings
# ============================================================

print(f"BENCHMARK = {BENCHMARK!r}")

DATASET_DIR = Path("datasets") / BENCHMARK
CSV_DIR = DATASET_DIR / "csv"
CSV_FILES = sorted(CSV_DIR.glob(f"{BENCHMARK}.*.csv"))

if not CSV_FILES:
    raise FileNotFoundError(f"No CSV files found in {CSV_DIR}")


# ============================================================
# State Normalization
# ============================================================

def normalize_states(df, bn_json):
    df = df.copy()

    for node in bn_json["nodes"]:
        node_name = node["name"]

        if node_name not in df.columns:
            continue

        valid_states = node["states"]

        # Case-insensitive mapping to exact BN state labels
        state_mapping = {
            str(state).strip().casefold(): str(state)
            for state in valid_states
        }

        normalized = (
            df[node_name]
            .astype("string")
            .str.strip()
            .str.casefold()
            .map(state_mapping)
        )

        # Detect unrecognized states rather than silently accepting them
        invalid = normalized.isna()

        if invalid.any():
            unknown_values = (
                df.loc[invalid, node_name]
                .drop_duplicates()
                .tolist()
            )

            raise ValueError(
                f"Unknown states for node '{node_name}': "
                f"{unknown_values}. Expected: {valid_states}"
            )

        df[node_name] = normalized.astype(str)

    return df


# Load BNs
bn_json = load_bn(GROUND_TRUTH_BN_FILE)
flawed_bn_json = load_bn(FLAWED_BN_FILE)

# Load CSV samples
all_samples = pd.concat(
    [pd.read_csv(f, dtype=str) for f in CSV_FILES],
    ignore_index=True
)

# Apply benchmark-specific state renaming before normalization
for node_name, mapping in STATE_MAPPING.items():
    if node_name not in all_samples.columns:
        raise ValueError(
            f"Mapped node {node_name!r} not found in raw CSVs"
        )

    all_samples[node_name] = all_samples[node_name].replace(mapping)

# Normalize using exact state labels from the ground-truth BN
all_samples = normalize_states(all_samples, bn_json)

print(f"Combined raw shape: {all_samples.shape}")

# ============================================================
# Experiment B: Multiple Random Evidence Sets (Primary Target Only)
# ============================================================

NUM_EVIDENCE_SETS_B = 5
NUM_EVIDENCE_B = len(EVIDENCE_NODES)
MIN_SCENARIOS_B = 100
MAX_ATTEMPTS_B = 500
RANDOM_SEED_B = 42

candidate_evidence_nodes = sorted(
    (set(EVIDENCE_NODES) | set(CROSS_TARGET_NODES))
    & set(all_samples.columns)
    - {TARGET_NODE}
)

original_set = frozenset(EVIDENCE_NODES)
if not original_set.issubset(candidate_evidence_nodes):
    raise ValueError("Original evidence nodes missing from candidate pool")
if comb(len(candidate_evidence_nodes), NUM_EVIDENCE_B) - 1 < NUM_EVIDENCE_SETS_B:
    raise ValueError("Not enough distinct alternative evidence sets")

rng = random.Random(RANDOM_SEED_B)
seen = {original_set}

records = []
rejected_records = []
attempt = 0

while (
    len(records) < NUM_EVIDENCE_SETS_B
    and attempt < MAX_ATTEMPTS_B
):
    attempt += 1

    evidence_nodes = sorted(
        rng.sample(candidate_evidence_nodes, NUM_EVIDENCE_B)
    )

    key = frozenset(evidence_nodes)

    if key in seen:
        continue

    seen.add(key)

    print(f"\nAttempt {attempt}: {evidence_nodes}")

    primary_df_b = all_samples[
        evidence_nodes + [TARGET_NODE]
    ].copy()

    primary_df_b = primary_df_b.rename(
        columns={TARGET_NODE: "Ground Truth"}
    )

    primary_df_b["Ground Truth"] = (
        primary_df_b["Ground Truth"].astype(str)
    )

    primary_df_b = (
        primary_df_b.drop_duplicates().reset_index(drop=True)
    )

    primary_df_b.insert(
        0, "Scenario #", range(1, len(primary_df_b) + 1)
    )

    num_unique = len(primary_df_b)

    # Evaluate both BNs on identical scenarios before resetting IDs.
    _, gt_successes, gt_accuracy, _ = run_evaluation(
        bn_json, primary_df_b, target_node=TARGET_NODE
    )
    _, deployed_successes, deployed_accuracy, _ = run_evaluation(
        flawed_bn_json, primary_df_b, target_node=TARGET_NODE
    )

    gt_ids = set(pd.to_numeric(gt_successes["Scenario"]).astype(int))
    deployed_ids = set(pd.to_numeric(deployed_successes["Scenario"]).astype(int))
    success_ids = gt_ids & deployed_ids

    print(f"GT-successful scenarios: {len(gt_ids)} / {num_unique}")
    print(f"Jointly successful scenarios: {len(success_ids)} / {num_unique}")

    primary_df_b = primary_df_b[
        primary_df_b["Scenario #"].isin(success_ids)
    ].copy()

    primary_df_b = primary_df_b.reset_index(drop=True)

    primary_df_b["Scenario #"] = range(
        1, len(primary_df_b) + 1
    )

    # Reject evidence sets with insufficient successful scenarios
    if len(primary_df_b) < MIN_SCENARIOS_B:

        print(
            f"Rejected: {len(primary_df_b)} jointly successful scenarios "
            f"(minimum: {MIN_SCENARIOS_B})"
        )

        rejected_records.append({
            "attempt": attempt,
            "evidence_nodes": evidence_nodes,
            "num_unique_scenarios": num_unique,
            "num_scenarios": len(primary_df_b),
            "gt_accuracy": float(gt_accuracy),
            "deployed_accuracy": float(deployed_accuracy),
            "num_gt_successful_scenarios": len(gt_ids),
            "num_deployed_successful_scenarios": len(deployed_ids),
        })

        continue

    # Require at least two-thirds of the target states
    target_states = set(
        next(
            node["states"]
            for node in bn_json["nodes"]
            if node["name"] == TARGET_NODE
        )
    )

    observed_states = set(primary_df_b["Ground Truth"])
    min_target_states = math.ceil(2 * len(target_states) / 3)

    if len(observed_states) < min_target_states:
        print(
            f"Rejected: only {len(observed_states)} target states "
            f"(minimum: {min_target_states})"
        )

        rejected_records.append({
            "attempt": attempt,
            "evidence_nodes": evidence_nodes,
            "num_unique_scenarios": num_unique,
            "num_scenarios": len(primary_df_b),
            "gt_accuracy": float(gt_accuracy),
            "deployed_accuracy": float(deployed_accuracy),
            "num_gt_successful_scenarios": len(gt_ids),
            "num_deployed_successful_scenarios": len(deployed_ids),
            "observed_target_states": sorted(observed_states),
            "rejection_reason": "insufficient_target_state_diversity",
        })

        continue

    # Assign consecutive IDs only to accepted evidence sets
    set_id = len(records) + 1

    primary_csv_b = (
        DATASET_DIR
        / f"combined_test_scenarios_exp_b_{set_id}.csv"
    )

    primary_df_b.to_csv(primary_csv_b, index=False)

    target_distribution = {
        str(state): int(count)
        for state, count in
        primary_df_b["Ground Truth"].value_counts().items()
    }

    print(f"Accepted evidence set {set_id}: {evidence_nodes}")

    print(
        f"{primary_csv_b.name}: "
        f"{len(primary_df_b)} / {num_unique} scenarios retained"
    )

    print("Ground Truth distribution:")
    print(primary_df_b["Ground Truth"].value_counts())

    records.append({
        "set_id": set_id,
        "attempt": attempt,
        "evidence_nodes": evidence_nodes,
        "csv_file": primary_csv_b.name,
        "num_unique_scenarios": num_unique,
        "num_scenarios": len(primary_df_b),
        "gt_accuracy": float(gt_accuracy),
        "deployed_accuracy": float(deployed_accuracy),
        "num_gt_successful_scenarios": len(gt_ids),
        "num_deployed_successful_scenarios": len(deployed_ids),
        "initial_isr": 1.0,
        "target_distribution": target_distribution,
    })

if len(records) < NUM_EVIDENCE_SETS_B:
    raise RuntimeError(
        f"Only {len(records)} eligible evidence sets obtained "
        f"after {attempt} attempts. "
        f"Required: {NUM_EVIDENCE_SETS_B}"
    )


# ============================================================
# Save Experiment B Evidence Configurations
# ============================================================

manifest = DATASET_DIR / "evidence_sets_exp_b.json"

with manifest.open("w", encoding="utf-8") as f:
    json.dump({
        "benchmark": BENCHMARK,
        "target_node": TARGET_NODE,
        "random_seed": RANDOM_SEED_B,
        "num_evidence_nodes": NUM_EVIDENCE_B,
        "num_evidence_sets": NUM_EVIDENCE_SETS_B,
        "min_scenarios": MIN_SCENARIOS_B,
        "min_target_state_fraction": 2 / 3,
        "min_target_states": min_target_states,
        "filtering": "ground_truth_and_original_deployed_bn_success",
        "max_attempts": MAX_ATTEMPTS_B,
        "total_attempts": attempt,
        "evidence_sets": records,
        "rejected_evidence_sets": rejected_records,
    }, f, indent=2)

print("\nExperiment B completed.")

for record in records:
    print(
        f"Set {record['set_id']}: "
        f"{record['num_scenarios']} scenarios"
    )

print(f"Saved evidence configurations: {manifest}")
