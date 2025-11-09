import os
import json
import random
import pandas as pd
from pathlib import Path

# Make paths relative to the script's location
SCRIPT_DIR = Path(__file__).parent
BASE = SCRIPT_DIR / "dataset"
CONTRACTS_DIR = BASE / "contracts"
LABELS_DIR = BASE / "labels"

data_rows = []

print("🔍 Collecting contracts and labels...")
for category in os.listdir(CONTRACTS_DIR):
    contract_folder = CONTRACTS_DIR / category
    label_folder = LABELS_DIR / category
    if not contract_folder.is_dir():
        continue

    for f in contract_folder.glob("*.sol"):
        label_path = label_folder / f.with_suffix(".json").name
        if not label_path.exists():
            continue

        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
            with open(label_path, "r", encoding="utf-8") as lj:
                label_data = json.load(lj)
            vuln = label_data.get("vulnerability_type", category)
            data_rows.append({"text": text, "label": vuln})
        except Exception as e:
            print(f"⚠️ Error reading {f}: {e}")

print(f"✅ Loaded {len(data_rows)} contracts")

# Shuffle and split
random.shuffle(data_rows)
train_size = int(0.8 * len(data_rows))
train = data_rows[:train_size]
val = data_rows[train_size:]

os.makedirs(BASE, exist_ok=True)
pd.DataFrame(train).to_csv(BASE / "train.csv", index=False)
pd.DataFrame(val).to_csv(BASE / "val.csv", index=False)

print("📁 train.csv and val.csv saved inside /dataset")
